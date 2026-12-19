"""Shared byte-bounded expert cache. No dependency on a tensor runtime.

A loader must consume its borrowed memoryview synchronously. Only the loader's
result survives the next read. Epoch zero gives ordinary, unpinned LRU access.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from threading import RLock
from typing import Any

from ..file_io import pread

_I32, _U32, _U64, _PTR = ct.c_int32, ct.c_uint32, ct.c_uint64, ct.c_void_p
_IDS = ct.POINTER(_I32)


@lru_cache(maxsize=1)
def _native_library() -> ct.CDLL | None:
    if not hasattr(os, "pread"):
        return None
    src = Path(__file__).with_name("_unified_lru.c")
    try:
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        cache = Path.home() / ".cache/lookatmyquant/native"
        cache.mkdir(parents=True, exist_ok=True)
        suffix = "dylib" if sys.platform == "darwin" else "so"
        path = cache / f"lru-{platform.machine()}-{digest}.{suffix}"
        if not path.exists():
            cc = shutil.which("cc") or shutil.which("clang")
            if not cc:
                return None
            # A second process can be loading this library during compilation.
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                out = Path(tmp) / path.name
                subprocess.run(
                    [cc, "-std=c11", "-O3", "-fPIC", "-shared", str(src), "-o", str(out)],
                    check=True,
                    capture_output=True,
                )
                os.replace(out, path)
        lib = ct.CDLL(str(path), use_errno=True)
    except (OSError, subprocess.CalledProcessError):
        return None

    for name, result, args in (
        ("create", _PTR, [_U64, _U32]),
        ("destroy", None, [_PTR]),
        ("clear", None, [_PTR]),
        ("bytes", _U64, [_PTR]),
        ("lookup", _I32, [_PTR, _U32, _U32, _U64]),
        ("prepare_insert", _I32, [_PTR, _U32, _U32, _U64, _U64, _IDS, _I32, _IDS]),
        ("pread_exact", ct.c_int, [ct.c_int, _PTR, _U64, _U64]),
        ("set_nocache", ct.c_int, [ct.c_int, ct.c_int]),
    ):
        fn = getattr(lib, "lru_" + name)
        fn.restype, fn.argtypes = result, args
    return lib


class _PythonIndex:
    """Same slot allocation, promotion, and pin semantics as the C index."""

    def __init__(self, limit: int, capacity: int):
        self.limit, self.capacity = limit, capacity
        self.entries: OrderedDict[tuple[int, int], tuple[int, int, int]] = OrderedDict()
        self.clear()

    def clear(self):
        self.entries.clear()
        self.free = list(reversed(range(self.capacity)))
        self.nbytes = 0

    def lookup(self, key, epoch):
        if key not in self.entries:
            return -1
        slot, size, _ = self.entries.pop(key)
        self.entries[key] = slot, size, epoch
        return slot

    def prepare_insert(self, key, size, epoch, evicted):
        if size > self.limit:
            return -1, 0
        if key in self.entries:
            return self.lookup(key, epoch), 0
        count = 0
        while not self.free or self.nbytes + size > self.limit:
            oldest = next(iter(self.entries))
            slot, length, pin = self.entries[oldest]
            if epoch and epoch == pin:
                return -1, count
            del self.entries[oldest]
            self.nbytes -= length
            self.free.append(slot)
            evicted[count] = slot
            count += 1
        slot = self.free.pop()
        self.entries[key] = slot, size, epoch
        self.nbytes += size
        return slot, count


class UnifiedCrossLayerLRUPool:
    """One cache per model, keyed by (layer, expert) across all routed layers.

    Optional source(layer, expert) returns (fd, offset, nbytes) on a miss.
    Without a source, pass these arguments directly to get_or_load, or use
    lookup and insert separately for runtimes that schedule their own reads.
    """

    def __init__(
        self,
        max_bytes: int,
        max_slots: int = 4096,
        *,
        source: Callable[[int, int], tuple[int, int, int]] | None = None,
    ):
        if not 0 <= max_bytes < 2**64 or not 1 <= max_slots < 2**31:
            raise ValueError("invalid cache limits")
        self.max_bytes, self.max_slots = int(max_bytes), int(max_slots)
        self._source = source
        self._lock = RLock()
        self._lib = _native_library()
        self.using_native_c = self._lib is not None
        if self.using_native_c:
            self._pool = self._lib.lru_create(self.max_bytes, self.max_slots)
            if not self._pool:
                raise MemoryError("could not allocate expert cache index")
            self._count = _I32()
        else:
            self._py = _PythonIndex(self.max_bytes, self.max_slots)
        self._evicted = (_I32 * self.max_slots)()
        self._slots: list[Any] = [None] * self.max_slots
        self._keys: list[tuple[int, int] | None] = [None] * self.max_slots
        self._scratch = memoryview(bytearray())
        self.pin_epoch = self.cur_bytes = 0
        self.reset_stats()

    def __del__(self):
        if getattr(self, "_pool", None):
            self._lib.lru_destroy(self._pool)

    def stats_dict(self) -> dict[str, int | float]:
        with self._lock:
            return {
                k: getattr(self, k)
                for k in (
                    "calls",
                    "hits",
                    "misses",
                    "evictions",
                    "bytes_read",
                    "read_seconds",
                    "cur_bytes",
                    "peak_bytes",
                    "max_bytes",
                )
            }

    def reset_stats(self) -> None:
        with self._lock:
            self.calls = self.hits = self.misses = self.evictions = self.bytes_read = 0
            self.read_seconds = 0.0
            self.peak_bytes = self.cur_bytes

    def clear(self) -> None:
        with self._lock:
            if self.using_native_c:
                self._lib.lru_clear(self._pool)
            else:
                self._py.clear()
            self._slots[:] = [None] * self.max_slots
            self._keys[:] = [None] * self.max_slots
            self.cur_bytes = self.pin_epoch = 0
            self._scratch = memoryview(bytearray())

    clear_cache = clear

    def resize(self, max_bytes: int) -> None:
        """Reset residency on a budget change, retaining cumulative read statistics."""
        if not 0 <= max_bytes < 2**64:
            raise ValueError("invalid cache size")
        with self._lock:
            if max_bytes == self.max_bytes:
                return
            if self.using_native_c:
                pool = self._lib.lru_create(max_bytes, self.max_slots)
                if not pool:
                    raise MemoryError("could not allocate expert cache index")
                self._lib.lru_destroy(self._pool)
                self._pool = pool
            else:
                self._py.limit = max_bytes
            self.max_bytes = max_bytes
            self.clear()

    def snapshot(self) -> dict[tuple[int, int], Any]:
        with self._lock:
            return {k: self._slots[i] for i, k in enumerate(self._keys) if k is not None}

    def begin_token_layer(self) -> int:
        with self._lock:
            self.pin_epoch += 1
            return self.pin_epoch

    def _lookup(self, layer: int, expert: int) -> int:
        if not (0 <= layer < 2**32 and 0 <= expert < 2**32):
            raise ValueError("layer and expert must be unsigned 32-bit integers")
        if self.using_native_c:
            return self._lib.lru_lookup(self._pool, layer, expert, self.pin_epoch)
        return self._py.lookup((layer, expert), self.pin_epoch)

    def pin(self, layer: int, expert: int) -> None:
        """Protect an already resident sibling without counting a demand access."""
        with self._lock:
            self._lookup(layer, expert)

    def lookup(self, layer: int, expert: int) -> Any:
        with self._lock:
            slot = self._lookup(layer, expert)
            self.calls += 1
            if slot < 0:
                self.misses += 1
                return None
            self.hits += 1
            return self._slots[slot]

    def insert(self, layer: int, expert: int, payload: Any, nbytes: int) -> bool:
        """Admit a miss if it fits without evicting current-epoch siblings."""
        with self._lock:
            if not (0 <= layer < 2**32 and 0 <= expert < 2**32 and 0 <= nbytes < 2**64):
                raise ValueError("invalid expert key or byte count")
            if self.using_native_c:
                slot = self._lib.lru_prepare_insert(
                    self._pool,
                    layer,
                    expert,
                    nbytes,
                    self.pin_epoch,
                    self._evicted,
                    self.max_slots,
                    ct.byref(self._count),
                )
                count = self._count.value
                self.cur_bytes = self._lib.lru_bytes(self._pool)
            else:
                slot, count = self._py.prepare_insert((layer, expert), nbytes, self.pin_epoch, self._evicted)
                self.cur_bytes = self._py.nbytes
            self.evictions += count
            for i in range(count):
                victim = self._evicted[i]
                self._slots[victim] = self._keys[victim] = None
            if slot < 0:
                return False
            if self._keys[slot] is None:
                self._keys[slot] = (layer, expert)
                self._slots[slot] = payload
            self.peak_bytes = max(self.peak_bytes, self.cur_bytes)
            return True

    def record_read(self, nbytes: int, seconds: float) -> None:
        """Count a read a runtime scheduled itself (lookup, its own pread, then insert)."""
        with self._lock:
            self.bytes_read += nbytes
            self.read_seconds += seconds

    def set_nocache(self, fd: int, enable: bool = True) -> None:
        if self.using_native_c:
            self._lib.lru_set_nocache(fd, enable)
        elif sys.platform == "darwin":
            import fcntl

            try:
                fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), int(enable))
                fcntl.fcntl(fd, getattr(fcntl, "F_RDAHEAD", 45), int(not enable))
            except OSError:
                pass  # Some filesystems do not support these hints.

    def read(self, fd: int, offset: int, nbytes: int, loader_fn: Callable[[memoryview], Any]) -> Any:
        """Borrow one page-aligned buffer through the end of loader_fn."""
        with self._lock:
            if offset < 0 or nbytes < 0 or offset + nbytes >= 2**63:
                raise ValueError("invalid file range")
            if nbytes > len(self._scratch):
                alignment = 16384
                buf = bytearray(nbytes + alignment - 1)
                start = -ct.addressof(ct.c_char.from_buffer(buf)) % alignment
                self._scratch = memoryview(buf)[start : start + nbytes]
            data = self._scratch[:nbytes]
            started = time.perf_counter()
            if self.using_native_c and nbytes:
                ptr = ct.addressof(ct.c_char.from_buffer(data))
                if self._lib.lru_pread_exact(fd, ptr, nbytes, offset) < 0:
                    err = ct.get_errno()
                    raise OSError(err, f"pread of {nbytes} bytes at {offset}: {os.strerror(err)}")
            else:
                done = 0
                while done < nbytes:
                    if hasattr(os, "preadv"):
                        got = os.preadv(fd, [data[done:]], offset + done)
                    else:
                        part = pread(fd, nbytes - done, offset + done)
                        got = len(part)
                        data[done : done + got] = part
                    if not got:
                        raise OSError(f"short pread at {offset}: {done} of {nbytes} bytes")
                    done += got
            self.read_seconds += time.perf_counter() - started
            self.bytes_read += nbytes
            return loader_fn(data)

    def get_or_load(
        self,
        layer: int,
        expert: int,
        loader_fn: Callable[[memoryview], Any],
        *,
        fd: int | None = None,
        offset: int = 0,
        nbytes: int | None = None,
        payload_size: Callable[[Any], int] | None = None,
    ) -> Any:
        with self._lock:
            hit = self.lookup(layer, expert)
            if hit is not None:
                return hit
            if self._source is not None:
                fd, offset, nbytes = self._source(layer, expert)
            if fd is None:
                payload = loader_fn(memoryview(b""))
            else:
                if nbytes is None:
                    raise ValueError("nbytes required for a file read")
                payload = self.read(fd, offset, nbytes, loader_fn)
            size = payload_size(payload) if payload_size else nbytes
            if size is None:
                size = payload.nbytes if hasattr(payload, "nbytes") else len(payload)
            self.insert(layer, expert, payload, int(size))
            return payload


def copy_split_assets(src: Path, dst: Path, replaced: set[str]) -> None:
    """Copy the untouched model assets, never duplicating the old expert shards."""
    if dst.resolve() == src.resolve() or (dst.exists() and any(dst.iterdir())):
        raise FileExistsError(f"expected a new or empty destination: {dst}")
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.iterdir():
        if path.name in replaced or path.name in (".git", ".cache") or path.resolve() == dst.resolve():
            continue
        if path.is_file():
            shutil.copy2(path, dst / path.name)
        elif path.is_dir() and not dst.resolve().is_relative_to(path.resolve()):
            shutil.copytree(path, dst / path.name)
