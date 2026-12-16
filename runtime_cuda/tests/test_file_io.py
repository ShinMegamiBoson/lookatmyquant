"""Exercise disk-backed inference without POSIX positional reads."""
import ctypes
import mmap
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from runtime_cuda.file_io import READ_ONLY, pread
from runtime_cuda.qwen4 import unified_lru
from runtime_cuda.qwen4.codec import _pread_exact


def test_parallel_binary_reads_without_pread(tmp_path, monkeypatch):
    data = bytes(range(256)) * (mmap.ALLOCATIONGRANULARITY // 128) + b"\r\n\x1a"
    path = tmp_path / "weights.bin"
    path.write_bytes(data)
    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.delattr(os, "preadv", raising=False)
    monkeypatch.setattr(unified_lru, "_native_library", lambda: None)
    fd = os.open(path, READ_ONLY)
    try:
        os.lseek(fd, 7, os.SEEK_SET)
        offsets = [0, 1, mmap.ALLOCATIONGRANULARITY - 1, len(data) - 260] * 8
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda pos: _pread_exact(fd, 260, pos), offsets))
        assert rows == [data[pos : pos + 260] for pos in offsets]
        assert os.lseek(fd, 0, os.SEEK_CUR) == 7
        assert pread(fd, 64, len(data) - 3) == b"\r\n\x1a"
        assert pread(fd, 1, len(data) + 1) == b""
        with pytest.raises(EOFError):
            _pread_exact(fd, 4, len(data) - 3)
        cache = unified_lru.UnifiedCrossLayerLRUPool(1024)
        assert cache.read(fd, 1, 256, bytes) == data[1:257]
    finally:
        os.close(fd)


def test_stacked_reads_without_libc_pread(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from runtime_cuda.inkling.stacked import tiered_store

    monkeypatch.delattr(os, "pread", raising=False)
    monkeypatch.setattr(tiered_store, "_pread", None)
    path = tmp_path / "expert.bin"
    data = b"\r\n\x1a" * 400000
    path.write_bytes(data)
    buf = ctypes.create_string_buffer(len(data))
    with path.open("rb") as fh:
        tiered_store._read_into(fh.fileno(), ctypes.addressof(buf), len(data), 0)
        assert buf.raw == data
        with pytest.raises(EOFError):
            tiered_store._read_into(fh.fileno(), ctypes.addressof(buf), 2, len(data) - 1)
