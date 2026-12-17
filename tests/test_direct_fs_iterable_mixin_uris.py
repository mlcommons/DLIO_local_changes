"""
Regression tests for the URIs ``_LocalFSIterableMixin`` hands to s3dlio on
the O_DIRECT prefetch path.

Background — follow-up to mlcommons/storage#567
===============================================
storage#567 fixed the *gate*: configs produced by ``storage_type=direct_fs``
(mlpstorage's ``--o-direct``: ``storage_library=s3dlio`` + ``uri_scheme=direct``)
now select ``_prefetch_direct``. ``tests/test_direct_fs_iterable_mixin_gate.py``
locks that.

The read behind the gate still failed. With ``direct_fs`` the file names the
reader receives come from ``ObjStoreLibStorage.get_uri()`` and are already full
``direct://<storage_root>/<data_folder>/...`` URIs, but ``_direct_uri_for_path``
treated every name as a plain local path::

    f"direct://{os.path.abspath('direct:///data/unet3d/train/img_0.npz')}"
    -> 'direct://<cwd>/direct:/data/unet3d/train/img_0.npz'

so every local NPZ / NPY / JPEG ``--o-direct`` training run died in the
warm-up batch with ``RuntimeError: File not found: <cwd>/direct:/...``.

The fix leaves names that are already ``direct://`` URIs alone — the same rule
``ObjStoreLibStorage.get_uri()`` applies to full URIs — and keeps building a
URI from plain paths for the legacy ``storage_library: direct`` form.

These tests cover what the gate tests do not: which URIs are asked of s3dlio,
and an actual read of files through ``_prefetch_direct``.
"""
import os
import sys
import types
from unittest.mock import MagicMock

import pytest

from dlio_benchmark.reader._local_fs_iterable_mixin import _LocalFSIterableMixin


def _make_instance():
    """Bare mixin instance. ``_direct_uri_for_path`` and ``_prefetch_direct``
    read no instance state, so ``__init__`` is bypassed for the same reason as
    in the gate tests (no mpi4py / torch / hydra needed)."""
    return _LocalFSIterableMixin.__new__(_LocalFSIterableMixin)


def _direct_fs_name(storage_root, relative_path):
    """Build a file name exactly the way ``storage_type=direct_fs`` does:
    through ``ObjStoreLibStorage.get_uri()`` with ``uri_scheme=direct``.

    The storage object is partially constructed, as in
    ``tests/test_odirect_preflight.py`` — ``get_uri`` only reads
    ``uri_scheme`` and ``namespace.name``.
    """
    from dlio_benchmark.storage.obj_store_lib import ObjStoreLibStorage

    storage = object.__new__(ObjStoreLibStorage)
    storage.uri_scheme = "direct"
    storage.namespace = MagicMock()
    storage.namespace.name = str(storage_root)
    return storage.get_uri(relative_path)


class TestDirectUriForPath:
    """``_direct_uri_for_path`` must not rewrite a name that is already a
    ``direct://`` URI, and must keep converting plain paths."""

    def test_direct_uri_is_returned_unchanged(self):
        """The shape ``direct_fs`` hands to the reader. Before the fix this
        came back as ``direct://<cwd>/direct:/data/...``."""
        name = "direct:///data/unet3d/train/img_0_of_8.npz"
        assert _make_instance()._direct_uri_for_path(name) == name

    def test_direct_uri_does_not_pick_up_the_working_directory(self, tmp_path, monkeypatch):
        """The broken URI embedded the directory the run was started from, so
        the failure message changed with the launch directory."""
        monkeypatch.chdir(tmp_path)
        name = "direct:///data/retinanet/train/img_3_of_8.jpeg"
        uri = _make_instance()._direct_uri_for_path(name)
        assert uri == name
        assert str(tmp_path) not in uri

    def test_name_from_storage_layer_is_returned_unchanged(self, tmp_path):
        """Lock the contract with the storage layer: whatever
        ``ObjStoreLibStorage.get_uri()`` produces for ``uri_scheme=direct``
        is passed through as is."""
        name = _direct_fs_name(tmp_path, "unet3d/train/img_0_of_8.npz")
        assert name == f"direct://{tmp_path}/unet3d/train/img_0_of_8.npz"
        assert _make_instance()._direct_uri_for_path(name) == name

    def test_absolute_path_gets_direct_scheme(self):
        """Legacy ``storage_library: direct`` form — names are plain paths."""
        uri = _make_instance()._direct_uri_for_path("/data/unet3d/train/img_0_of_8.npz")
        assert uri == "direct:///data/unet3d/train/img_0_of_8.npz"

    def test_relative_path_is_resolved_against_working_directory(self, tmp_path, monkeypatch):
        """Legacy form with a relative data folder keeps resolving against
        the working directory, as before."""
        monkeypatch.chdir(tmp_path)
        uri = _make_instance()._direct_uri_for_path("data/train/img_0_of_8.npz")
        assert uri == f"direct://{os.path.abspath('data/train/img_0_of_8.npz')}"


class TestPrefetchDirectRequestedUris:
    """What ``_prefetch_direct`` asks of s3dlio, with s3dlio replaced by a
    recorder so the test needs neither the package nor an O_DIRECT-capable
    filesystem."""

    @pytest.fixture
    def recorded(self, monkeypatch):
        calls = []

        def get_many(uris, max_in_flight=None):
            calls.append((list(uris), max_in_flight))
            return [(uri, b"x" * 512) for uri in uris]

        fake = types.ModuleType("s3dlio")
        fake.get_many = get_many
        monkeypatch.setitem(sys.modules, "s3dlio", fake)
        return calls

    def test_direct_fs_names_are_requested_as_given(self, recorded):
        names = [
            "direct:///data/unet3d/train/img_0_of_2.npz",
            "direct:///data/unet3d/train/img_1_of_2.npz",
        ]
        cache = _make_instance()._prefetch_direct(names)
        requested, max_in_flight = recorded[0]
        assert requested == names, (
            "storage#567 follow-up: names that are already direct:// URIs must "
            "reach s3dlio unchanged, not as direct://<cwd>/direct:/..."
        )
        assert max_in_flight == 2
        # The cache is keyed by the names the reader iterates over.
        assert cache == {name: 512 for name in names}

    def test_legacy_plain_paths_are_requested_as_direct_uris(self, recorded):
        paths = ["/data/train/img_0_of_2.npz", "/data/train/img_1_of_2.npz"]
        cache = _make_instance()._prefetch_direct(paths)
        requested, _ = recorded[0]
        assert requested == [f"direct://{p}" for p in paths]
        # Keyed by the original plain paths, not by the URIs.
        assert cache == {path: 512 for path in paths}


def _o_direct_supported(directory):
    """True when files in ``directory`` can be opened with O_DIRECT (tmpfs on
    older kernels and some sandboxes reject it)."""
    flag = getattr(os, "O_DIRECT", None)
    if flag is None:
        return False
    probe = os.path.join(str(directory), ".o_direct_probe")
    with open(probe, "wb") as fh:
        fh.write(b"\0" * 4096)
    try:
        os.close(os.open(probe, os.O_RDONLY | flag))
        return True
    except OSError:
        return False
    finally:
        os.unlink(probe)


class TestPrefetchDirectReadsFiles:
    """An actual read through s3dlio. This is the step that failed for every
    ``direct_fs`` run, and the one the gate tests stop short of."""

    # One block-aligned file, one smaller than the 4 KiB O_DIRECT block, and
    # one larger file that is not block-aligned.
    SIZES = {
        "unet3d/train/img_0_of_3.npz": 4096,
        "unet3d/train/img_1_of_3.npz": 1000,
        "unet3d/train/img_2_of_3.npz": 70_001,
    }

    @pytest.fixture
    def dataset(self, tmp_path):
        pytest.importorskip("s3dlio")
        if not _o_direct_supported(tmp_path):
            pytest.skip("temporary directory does not support O_DIRECT")
        root = tmp_path / "storage_root"
        for relative_path, size in self.SIZES.items():
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(os.urandom(size))
        return root

    def test_direct_fs_names_are_read(self, dataset, tmp_path, monkeypatch):
        """Names as ``direct_fs`` produces them, read from a working directory
        that is neither the storage root nor its parent."""
        elsewhere = tmp_path / "launch_dir"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        expected = {
            _direct_fs_name(dataset, relative_path): size
            for relative_path, size in self.SIZES.items()
        }
        cache = _make_instance()._prefetch_direct(list(expected))
        assert cache == expected

    def test_legacy_plain_paths_are_read(self, dataset):
        """Non-regression for ``storage_library: direct`` with plain paths."""
        expected = {
            str(dataset / relative_path): size
            for relative_path, size in self.SIZES.items()
        }
        cache = _make_instance()._prefetch_direct(list(expected))
        assert cache == expected
