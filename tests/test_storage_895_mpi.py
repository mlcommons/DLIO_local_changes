"""Regression coverage for mlcommons/storage#895."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest


class RecordingReader:
    """Read small physical files while recording their assignments."""

    def __init__(self, thread_index):
        from dlio_benchmark.utils.config import ConfigArguments

        self._file_list = list(
            ConfigArguments.get_instance().file_list_train
        )
        self.thread_index = thread_index
        self.file_map = {}
        self.seen = []

    def consume(self, filename):
        self.seen.append(filename)
        return Path(filename).read_text()

    def read_index(self, index, step):
        return self.consume(self._file_list[index])

    def iter_epoch(self, files, batch_size):
        for filename in files:
            yield self.consume(filename)

    def next(self):
        for _, filename, _ in self.file_map[self.thread_index]:
            yield self.consume(filename)


def make_reader(**kwargs):
    return RecordingReader(kwargs["thread_index"])


def initialize_worker(worker_id):
    from torch.utils.data import get_worker_info
    from dlio_benchmark.common.enumerations import MPIState
    from dlio_benchmark.utils.utility import DLIOMPI
    from dlio_benchmark.reader.reader_factory import ReaderFactory
    from mpi4py import MPI

    dataset = get_worker_info().dataset

    with patch.object(
        ReaderFactory, "get_reader", side_effect=make_reader
    ):
        dataset.worker_init(worker_id)

    assert DLIOMPI.get_instance().mpi_state == MPIState.CHILD_INITIALIZED
    assert not MPI.Is_initialized()


def run_case(mode):
    from dlio_benchmark.utils.utility import DLIOMPI
    from dlio_benchmark.utils.config import ConfigArguments
    from dlio_benchmark.common.enumerations import (
        MPIState, FormatType, DatasetType,
    )
    from dlio_benchmark.data_loader.torch_data_loader import (
        TorchDataset,
        TorchIterableDataset,
        TorchIterableDatasetSimple,
        TorchDataLoader,
    )
    from dlio_benchmark.reader.reader_factory import ReaderFactory
    from torch.utils.data import DataLoader
    from mpi4py import MPI

    mpi = DLIOMPI.get_instance()
    mpi.initialize()
    comm = MPI.COMM_WORLD
    rank = comm.rank

    try:
        with tempfile.TemporaryDirectory() as tmp:
            args = ConfigArguments.get_instance()
            args.logfile_path = str(Path(tmp) / "dlio.log")
            args.storage_options = {}
            args.resized_image = 0
            args.file_list_eval = []
            args.num_samples_per_file = 1
            args.batch_size = 2
            args.seed = 42
            args.seed_change_epoch = True

            def make_files(prefix):
                files = []
                for i in range(8):
                    path = Path(tmp) / f"{prefix}-{rank}-{i}"
                    path.write_text(str(path))
                    files.append(str(path))
                return files

            args.file_list_train = make_files("initial")
            initial = list(args.file_list_train)
            original = comm.allgather(initial)

            workers = 2 if mode == "workers" else 0

            with patch.object(
                ReaderFactory, "get_reader", side_effect=make_reader
            ):
                if mode in ("map", "workers"):
                    dataset = TorchDataset(
                        FormatType.NPZ, DatasetType.TRAIN,
                        1, 8, workers, 2,
                    )
                elif mode == "parquet":
                    dataset = TorchIterableDataset(
                        FormatType.PARQUET, DatasetType.TRAIN,
                        1, 2, 0,
                    )
                else:
                    dataset = TorchIterableDatasetSimple(
                        FormatType.NPZ, DatasetType.TRAIN,
                        1, 2, 0,
                    )

                kwargs = {}
                if workers:
                    kwargs["multiprocessing_context"] = "spawn"
                    kwargs["worker_init_fn"] = initialize_worker

                loader = TorchDataLoader.__new__(TorchDataLoader)
                loader._args = args
                loader.epoch_number = 2
                loader._dataset = DataLoader(
                    dataset,
                    num_workers=workers,
                    batch_size=None,
                    **kwargs,
                )

                if workers:
                    assert list(loader._dataset) == initial
                    args.file_list_train = make_files("second")
                else:
                    args._reshard_files(2)
                    gathered = comm.allgather(args.file_list_train)

                    assert set(args.file_list_train) != set(initial)
                    assert sorted(sum(gathered, [])) == sorted(
                        sum(original, [])
                    )

                assert DLIOMPI.get_instance() is mpi
                assert ConfigArguments.get_instance() is args
                assert mpi.mpi_state == MPIState.MPI_INITIALIZED

                loader.refresh_args()
                output = list(loader._dataset)

                if workers:
                    assert output == args.file_list_train
                else:
                    assert dataset.reader.seen == args.file_list_train

                if not workers:
                    assert dataset.epoch_number == 2

                print(f"PASS: {mode}, rank={rank}", flush=True)

        DLIOMPI.get_instance().finalize()
        assert MPI.Is_finalized()

    finally:
        if not MPI.Is_finalized():
            MPI.Finalize()


@pytest.mark.parametrize(
    "mode,ranks",
    [
        ("map", 2),
        ("parquet", 2),
        ("simple", 2),
        ("workers", 1),
    ],
)
def test_storage_895(mode, ranks):
    launcher = shutil.which("mpirun")
    if launcher is None:
        pytest.skip("MPI launcher unavailable")

    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)

    result = subprocess.run(
        [
            launcher, "-np", str(ranks),
            sys.executable,
            str(Path(__file__).resolve()),
            mode,
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert result.returncode == 0, (
        result.stdout + "\n" + result.stderr
    )
    assert result.stdout.count(f"PASS: {mode}") == ranks


if __name__ == "__main__":
    run_case(sys.argv[1])
