"""
Regression tests: persistent DataLoader workers must read each epoch's file list.

mlcommons/storage#475 (the half that was still open on v3.0.5).

Background
==========
``main.py`` calls ``reconfigure(epoch + 1)`` after every epoch, which
redistributes the training files across the MPI ranks, then
``refresh_args()`` on the loader, then a pre-warm ``iter()`` so that worker
start-up stays outside the timed epoch.

``refresh_args()`` re-pickles the arguments into ``dataset.serial_args``.
That reaches a worker only when the worker starts, because ``worker_init``
(which unpickles ``serial_args`` and builds the reader) runs once per worker
process. The map-style path starts new workers on every ``iter()``. The two
iterable dataset paths (``TorchIterableDatasetSimple`` for NPZ / NPY / JPEG /
PNG on object storage and ``direct_fs``, ``TorchIterableDataset`` for
Parquet) use ``persistent_workers=True``, so their workers kept the reader -
and the file list - of the first epoch for the whole run: every epoch read
the files the rank was given for epoch 1.

Fix
===
``refresh_args()`` now also retires the DataLoader's persistent workers. The
pre-warm that follows starts new ones from the refreshed ``serial_args``
(still outside the timed epoch), and the epoch reuses them.

Test strategy
=============
The tests drive the real ``TorchDataLoader.refresh_args()`` and a real
``torch.utils.data.DataLoader`` with real worker processes, in the order
``main.py`` uses (pre-warm, epoch, reconfigure, refresh_args, pre-warm,
epoch). The dataset is a small stand-in that keeps the same contract with
the DataLoader as the two iterable datasets (``serial_args`` pickled in the
main process, ``worker_init`` unpickling it once per worker, ``__iter__``
sharding the loaded list across workers) and reports what its workers hold,
so neither MPI, the ConfigArguments singleton nor a storage backend is
needed.

1. ``test_workers_read_the_redistributed_list`` - fails without the fix:
   the second epoch still yields the first epoch's files.
2. ``test_one_worker_generation_per_epoch`` - the epoch reuses the workers
   the pre-warm started, so no worker starts inside the timed epoch.
3. ``test_retired_workers_have_exited`` - the old workers are gone when
   ``refresh_args()`` returns; none are left running next to the new ones.
4. ``test_refresh_args_is_a_noop_without_live_persistent_workers`` - loaders
   without workers, without persistence, or not iterated yet behave as
   before.
"""

import os
import pickle

import pytest
import torch
from torch.utils.data import DataLoader, IterableDataset

from dlio_benchmark.data_loader.torch_data_loader import TorchDataLoader

EPOCH_1 = [f"img_{i:02d}_of_12.npz" for i in (0, 2, 4, 6, 8, 10)]
EPOCH_2 = [f"img_{i:02d}_of_12.npz" for i in (1, 2, 5, 6, 9, 11)]
EPOCH_3 = [f"img_{i:02d}_of_12.npz" for i in (0, 3, 4, 7, 8, 11)]


class _FileListDataset(IterableDataset):
    """Stand-in for TorchIterableDatasetSimple / TorchIterableDataset.

    Yields ``(worker pid, file name)`` for every file of this worker's share
    of the list it loaded in ``worker_init``. Each ``worker_init`` call is
    appended to ``init_log`` so the tests can count worker start-ups.
    """

    def __init__(self, files, init_log, num_workers):
        self.serial_args = pickle.dumps({"file_list_train": list(files)})
        self.init_log = str(init_log)
        self._files = None
        if num_workers == 0:
            self.worker_init(-1)

    def worker_init(self, worker_id):
        self._files = pickle.loads(self.serial_args)["file_list_train"]
        with open(self.init_log, "a") as fh:
            fh.write(f"{os.getpid()}\n")

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        files = self._files if info is None else self._files[info.id::info.num_workers]
        for name in files:
            yield os.getpid(), name


def _make_loader(files, init_log, ctx="fork", num_workers=2, persistent=True):
    """A TorchDataLoader wrapping a DataLoader built like the iterable paths."""
    dataset = _FileListDataset(files, init_log, num_workers)
    kwargs = {}
    if num_workers > 0:
        kwargs = {"multiprocessing_context": ctx, "persistent_workers": persistent}
    # __init__ needs MPI and the ConfigArguments singleton; refresh_args()
    # only uses _args (pickled as a whole) and _dataset.
    loader = TorchDataLoader.__new__(TorchDataLoader)
    loader._args = {"file_list_train": list(files)}
    loader._dataset = DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        worker_init_fn=dataset.worker_init,
        **kwargs,
    )
    return loader


def _reconfigure(loader, files):
    """What reconfigure() + refresh_args() do at the end of an epoch."""
    loader._args["file_list_train"] = list(files)
    loader.refresh_args()


def _prewarm(loader):
    """main.py's pre-warm: start an iteration, take one item, drop it."""
    warmup_iter = iter(loader._dataset)
    try:
        next(warmup_iter)
    except StopIteration:
        pass
    del warmup_iter


def _epoch(loader):
    items = [(int(pid), str(name)) for pid, name in loader._dataset]
    return {pid for pid, _ in items}, sorted(name for _, name in items)


def _started(init_log):
    with open(init_log) as fh:
        return [int(line) for line in fh.read().split()]


def _is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("ctx", ["fork", "spawn"])
def test_workers_read_the_redistributed_list(tmp_path, ctx):
    loader = _make_loader(EPOCH_1, tmp_path / "init.log", ctx=ctx)

    _prewarm(loader)
    assert _epoch(loader)[1] == sorted(EPOCH_1)

    _reconfigure(loader, EPOCH_2)
    _prewarm(loader)
    assert _epoch(loader)[1] == sorted(EPOCH_2)

    _reconfigure(loader, EPOCH_3)
    _prewarm(loader)
    assert _epoch(loader)[1] == sorted(EPOCH_3)


def test_one_worker_generation_per_epoch(tmp_path):
    init_log = tmp_path / "init.log"
    loader = _make_loader(EPOCH_1, init_log)

    _prewarm(loader)
    pids, _ = _epoch(loader)
    # Pre-warm and epoch together started each of the two workers once: the
    # epoch ran on the workers the pre-warm had started.
    first_generation = _started(init_log)
    assert len(first_generation) == 2
    assert pids == set(first_generation)

    _reconfigure(loader, EPOCH_2)
    _prewarm(loader)
    pids, _ = _epoch(loader)
    started = _started(init_log)
    assert len(started) == 4
    second_generation = started[2:]
    assert not set(second_generation) & set(first_generation)
    assert pids == set(second_generation)


def test_retired_workers_have_exited(tmp_path):
    init_log = tmp_path / "init.log"
    loader = _make_loader(EPOCH_1, init_log)
    _prewarm(loader)
    _epoch(loader)
    first_generation = _started(init_log)
    assert all(_is_running(pid) for pid in first_generation)

    _reconfigure(loader, EPOCH_2)

    assert not any(_is_running(pid) for pid in first_generation)


@pytest.mark.parametrize(
    "num_workers, persistent, iterate_first",
    [
        (0, False, True),    # in-process loading: no workers at all
        (2, False, True),    # workers that already restart on every iter()
        (2, True, False),    # persistent, but no iteration has started yet
    ],
)
def test_refresh_args_is_a_noop_without_live_persistent_workers(
        tmp_path, num_workers, persistent, iterate_first):
    loader = _make_loader(EPOCH_1, tmp_path / "init.log",
                          num_workers=num_workers, persistent=persistent)
    if iterate_first:
        assert _epoch(loader)[1] == sorted(EPOCH_1)

    _reconfigure(loader, EPOCH_2)

    assert getattr(loader._dataset, "_iterator", None) is None
    if num_workers > 0:
        # New workers start on the next iter() and load the refreshed list.
        assert _epoch(loader)[1] == sorted(EPOCH_2)
