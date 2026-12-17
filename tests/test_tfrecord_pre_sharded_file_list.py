"""
Regression tests: TFReader must not shard a pre-sharded file list again.

TFRecord training in file mode (resnet50, cosmoflow) read only 1/N of the
dataset files with N MPI ranks.

Background
==========
``main.py`` gives every rank its own round-robin shard of the training files
and sets ``files_pre_sharded``. ``TFReader.next()`` still treated the list it
received as the global one: it kept every ``comm_size``-th file of it
(``filenames.shard(comm_size, my_rank)``) and divided the number of batches by
``comm_size`` once more. With N ranks a rank read 1/N of its own files. The
dataset repeats, so a run with ``epochs >= N`` still delivered every step, by
reading those files again, and nothing in the output showed it.

Fix
===
With ``files_pre_sharded`` the reader uses the whole list it was given and
counts one epoch as the batches of that list, the way
``derive_configurations()`` counts ``training_steps``. Without the flag the
list is the global one and nothing changes.

Test strategy
=============
The tests call the real ``TFReader.next()`` on small TFRecord files that they
write themselves, once for every rank of a job. No MPI job is needed: the
rank and the number of ranks are set on the ``ConfigArguments`` singleton, and
the per-rank list is built the way ``main.py`` builds it. Every record holds
the number of its file and its position in it, and ``_parse_image`` is
replaced by a function that keeps the records of each batch, so the tests see
which records a rank reads.

1. ``test_rank_reads_all_of_its_own_files`` - fails without the fix: a rank
   reads every ``comm_size``-th file of its list.
2. ``test_one_epoch_reads_every_record_once`` - fails without the fix.
3. ``test_reader_supplies_the_steps_of_every_epoch`` - fails without the
   fix: the reader supplies 1/``comm_size`` of the batches.
4. ``test_partial_last_batch_is_counted`` - fails without the fix.
5. ``test_sample_shuffle_keeps_the_files_of_a_rank`` - fails without the fix.
6. ``test_global_file_list_is_still_sharded`` - without ``files_pre_sharded``
   the reader shards the list as before.
"""

import math

import numpy as np
import pytest
import tensorflow as tf

from dlio_benchmark.common.enumerations import DatasetType, Shuffle
from dlio_benchmark.reader.tf_reader import TFReader
from dlio_benchmark.utils.config import ConfigArguments
from dlio_benchmark.utils.utility import DLIOMPI

NUM_FILES = 16
SAMPLES_PER_FILE = 4
BATCH_SIZE = 2


@pytest.fixture(scope="module")
def tfrecord_files(tmp_path_factory):
    """NUM_FILES TFRecord files; record k of file i holds ``"i:k"``."""
    folder = tmp_path_factory.mktemp("train")
    files = []
    for i in range(NUM_FILES):
        path = str(folder / f"img_{i:02d}_of_{NUM_FILES}.tfrecord")
        with tf.io.TFRecordWriter(path) as writer:
            for k in range(SAMPLES_PER_FILE):
                writer.write(f"{i}:{k}".encode())
        files.append(path)
    return files


@pytest.fixture(autouse=True)
def _fresh_singletons():
    DLIOMPI.reset()
    ConfigArguments.reset()
    yield
    DLIOMPI.reset()
    ConfigArguments.reset()


class _RecordingTFReader(TFReader):
    """A TFReader that keeps the records of every batch it parses."""

    def __init__(self):
        super().__init__(DatasetType.TRAIN, -1, 1)
        self.batches = []

    def _parse_image(self, serialized):
        self.batches.append([record.decode() for record in serialized.numpy()])
        return self._resized_image


def _pre_sharded(all_files, comm_size, my_rank):
    """The list main.py hands to a rank: round-robin, trimmed to the same
    number of files on every rank."""
    return all_files[my_rank::comm_size][:len(all_files) // comm_size]


def _read(files, comm_size, my_rank, pre_sharded, epochs=1, batch_size=BATCH_SIZE,
          sample_shuffle=Shuffle.OFF):
    """Run TFReader.next() for one rank and return the records of its batches
    and the number of batches the dataset supplied."""
    DLIOMPI.reset()
    ConfigArguments.reset()
    DLIOMPI.get_instance().initialize()
    args = ConfigArguments.get_instance()
    args.comm_size = comm_size
    args.my_rank = my_rank
    args.files_pre_sharded = pre_sharded
    args.file_list_train = list(files)
    args.file_list_eval = []
    args.num_samples_per_file = SAMPLES_PER_FILE
    args.batch_size = batch_size
    args.epochs = epochs
    args.sample_shuffle = sample_shuffle
    args.read_threads = 1
    args.computation_threads = 1
    args.resized_image = np.zeros((2, 2), dtype=np.uint8)
    args.train_global_index_map = args.val_global_index_map = {}
    args.train_file_map = args.val_file_map = {}
    reader = _RecordingTFReader()
    supplied = sum(1 for _ in reader.next())
    return reader.batches, supplied


def _records(batches):
    return [record for batch in batches for record in batch]


def _file_numbers(batches):
    """The numbers of the files the records come from, in order of first use."""
    return list(dict.fromkeys(int(record.split(":")[0]) for record in _records(batches)))


def _numbers(files):
    return [int(name.rsplit("img_", 1)[1].split("_")[0]) for name in files]


def _all_records(files):
    return sorted(f"{i}:{k}" for i in _numbers(files) for k in range(SAMPLES_PER_FILE))


@pytest.mark.parametrize("comm_size", [2, 4])
def test_rank_reads_all_of_its_own_files(tfrecord_files, comm_size):
    read_by = {}
    for rank in range(comm_size):
        mine = _pre_sharded(tfrecord_files, comm_size, rank)
        batches, _ = _read(mine, comm_size, rank, pre_sharded=True)
        # Regression: the rank kept every comm_size-th file of its own list.
        assert sorted(_file_numbers(batches)) == sorted(_numbers(mine)), \
            f"rank {rank} of {comm_size} did not read its own files"
        read_by[rank] = _file_numbers(batches)
    # Together the ranks read every file, and no file is read by two ranks.
    everything = [number for numbers in read_by.values() for number in numbers]
    assert sorted(everything) == list(range(NUM_FILES))


@pytest.mark.parametrize("comm_size", [2, 4])
def test_one_epoch_reads_every_record_once(tfrecord_files, comm_size):
    for rank in range(comm_size):
        mine = _pre_sharded(tfrecord_files, comm_size, rank)
        batches, _ = _read(mine, comm_size, rank, pre_sharded=True)
        assert sorted(_records(batches)) == _all_records(mine)


@pytest.mark.parametrize("comm_size, epochs", [(2, 1), (2, 3), (4, 1), (4, 5)])
def test_reader_supplies_the_steps_of_every_epoch(tfrecord_files, comm_size, epochs):
    mine = _pre_sharded(tfrecord_files, comm_size, 0)
    # derive_configurations(): training_steps is ceil(local samples / batch size)
    training_steps = math.ceil(len(mine) * SAMPLES_PER_FILE / BATCH_SIZE)
    _, supplied = _read(mine, comm_size, 0, pre_sharded=True, epochs=epochs)
    # Regression: 1/comm_size of this, so an epoch ended early when
    # epochs < comm_size.
    assert supplied == training_steps * epochs


def test_partial_last_batch_is_counted(tfrecord_files):
    # 8 files of 4 samples and a batch size of 3: 10 whole batches and 2
    # samples left over. The training loop runs ceil(32 / 3) = 11 steps, and
    # the repeating dataset supplies the 11th.
    mine = _pre_sharded(tfrecord_files, 2, 0)
    _, supplied = _read(mine, 2, 0, pre_sharded=True, batch_size=3)
    assert supplied == 11


def test_sample_shuffle_keeps_the_files_of_a_rank(tfrecord_files):
    mine = _pre_sharded(tfrecord_files, 2, 1)
    batches, _ = _read(mine, 2, 1, pre_sharded=True, sample_shuffle=Shuffle.SEED)
    assert sorted(_records(batches)) == _all_records(mine)


@pytest.mark.parametrize("comm_size", [2, 4])
def test_global_file_list_is_still_sharded(tfrecord_files, comm_size):
    # Without files_pre_sharded the reader is given the global list and keeps
    # every comm_size-th file of it, as before.
    for rank in range(comm_size):
        batches, supplied = _read(tfrecord_files, comm_size, rank, pre_sharded=False)
        assert sorted(_file_numbers(batches)) == _numbers(tfrecord_files[rank::comm_size])
        assert supplied == NUM_FILES * SAMPLES_PER_FILE // comm_size // BATCH_SIZE
