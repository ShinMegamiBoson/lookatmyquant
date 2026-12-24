"""Packed Mistral 5 Nano inference on Apple silicon."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import io
import json
import math
import os
import pickle
import resource
import struct
import sys
import time
import weakref
import zipfile
from collections import Counter, OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import mlx.core as mx
import numpy as np

from . import FORMAT, MAC_CACHE_BYTES, MAC_PRESET, MIXED_RATES
from . import metal_kernels as metal
from .cache import MIXER_CHUNK, GenerationStats, Prefix, expert_window, prompt_spans
from .layout import validate_affine, validate_books, validate_layers


def _json(path):
    return json.loads(Path(path).read_bytes())


def _config(params):
    g, a, m = params["gdp"], params["dsa"], params["moe"]
    w, draft = params["residual"]["wide_residual"], params["mtp"]
    pattern = params["hybrid_layer_pattern"]
    if (
        g["num_householder"] != 3
        or params["n_kv_heads"] != 1
        or params["nope"] != "nope"
        or params["squared_relu_tanh_clamp_scale"] != 16
        or not m["shortcut_moe_pos1"]
        or len(pattern) != params["n_layers"]
    ):
        raise ValueError("unsupported architecture")
    blocks = [
        (i, ch, pattern[i + 1 : i + 2]) for i, ch in enumerate(pattern) if ch in "M*"
    ]
    return SimpleNamespace(
        image_token_id=params.get("vision_encoder", {}).get("image_token_id"),
        dim=params["dim"],
        vocab_size=params["vocab_size"],
        blocks=blocks,
        heads=params["n_heads"],
        head_dim=params["head_dim"],
        norm_eps=params["norm_eps"],
        sharing=a["sharing"].split(",")
        if a.get("sharing")
        else ["full"] * len(pattern),
        index_heads=a["n_heads"],
        index_dim=a["head_dim"],
        index_topk=a["topk"],
        index_eps=a["norm_eps"],
        fp8_index=a["fp8_indexer"],
        fp8_kv=a["fp8_kv_cache"],
        linear_heads=g["n_qk_heads"],
        key_dim=g["qk_head_dim"],
        value_dim=g["v_head_dim"],
        kernel=g["conv_kernel_size"],
        decay_floor=g["decay"]["lower_bound"],
        experts=m["num_experts"],
        top_k=m["num_experts_per_tok"],
        latent=m["expert_latent_dim"],
        expert_hidden=m["expert_hidden_dim"],
        routed_scale=m["routed_scale"],
        streams=w["num_residuals"],
        max_forget=w["retention"]["max_forget"],
        max_position_embeddings=params["max_position_embeddings"],
        mtp_layers=draft["n_layers"],
        mtp_depth=draft["depth"],
        mtp_fp8_kv=draft["dsa"]["fp8_kv_cache"],
    )


_lib = ctypes.CDLL(None, use_errno=True)
_pread = _lib.pread
_pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
_pread.restype = ctypes.c_ssize_t


def _read_into(fd, offset, buf):
    """CDLL releases the GIL. buf owns this shared Metal allocation until return."""
    address = ctypes.addressof(ctypes.c_char.from_buffer(memoryview(buf)))
    pos = 0
    while pos < buf.nbytes:
        n = _pread(fd, address + pos, min(64 << 20, buf.nbytes - pos), offset + pos)
        if n < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if not n:
            raise EOFError(f"short read at {offset + pos}")
        pos += n


def _open(stack, path, nocache=False):
    fd = os.open(path, os.O_RDONLY)
    stack.callback(os.close, fd)
    if nocache:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    return fd


def memory_report():
    # TASK_VM_INFO revision 1, 18 eight-byte fields precede phys_footprint
    # (region_count and page_size occupy one field together).
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {
        "mlx_active_bytes": mx.get_active_memory(),
        "mlx_peak_bytes": mx.get_peak_memory(),
        "ru_maxrss_bytes": usage if sys.platform == "darwin" else usage * 1024,
    }
    if sys.platform == "darwin":
        info = (ctypes.c_uint64 * 64)()
        length = ctypes.c_uint32(ctypes.sizeof(info) // 4)
        task = ctypes.c_uint32.in_dll(_lib, "mach_task_self_")
        status = _lib.task_info(task, 22, ctypes.byref(info), ctypes.byref(length))
        if status or length.value < 38:
            raise RuntimeError(f"TASK_VM_INFO failed ({status})")
        result["phys_footprint_bytes"] = info[18]
        if length.value >= 44:
            result["peak_footprint_bytes"] = info[21]
    return result


class _Books(pickle.Unpickler):
    """Only contiguous CPU HalfStorage vectors in the packer's ZIP archive."""

    def __init__(self, archive):
        self.archive = archive
        (name,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        self.prefix = name.removesuffix("data.pkl")
        super().__init__(io.BytesIO(archive.read(name)))

    def persistent_load(self, key):
        kind, storage, index, device, size = key
        if (
            kind != "storage"
            or storage != "F16"
            or device != "cpu"
            or not index.isdecimal()
        ):
            raise ValueError("invalid codebook storage")
        raw = self.archive.read(self.prefix + "data/" + index)
        if len(raw) != 2 * size:
            raise ValueError("invalid codebook bytes")
        return np.frombuffer(raw, "<f2")

    @staticmethod
    def _tensor(storage, offset, shape, stride, *_):
        if (
            stride != (1,)
            or len(shape) != 1
            or offset < 0
            or offset + shape[0] > len(storage)
        ):
            raise ValueError("invalid codebook layout")
        return mx.array(storage[offset : offset + shape[0]])

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "HalfStorage"): "F16",
            ("torch._utils", "_rebuild_tensor_v2"): self._tensor,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError("unsupported codebook type")
        return allowed[module, name]


def _tables(root):
    with zipfile.ZipFile(root / "codebooks.pt") as archive:
        return _Books(archive).load()


class _Safe:
    """Lazy named tensor reads. No persistent mapping of a streamed encoder."""

    _types: ClassVar = {
        "BF16": mx.bfloat16,
        "F16": mx.float16,
        "F32": mx.float32,
        "U8": mx.uint8,
        "I32": mx.int32,
        "U32": mx.uint32,
    }

    def __init__(self, stack, path):
        self.fd = _open(stack, path)
        (length,) = struct.unpack("<Q", os.pread(self.fd, 8, 0))
        self.base = 8 + length
        size = os.fstat(self.fd).st_size
        if self.base > size:
            raise EOFError("truncated safetensors header")
        self.header = json.loads(os.pread(self.fd, length, 8))
        self.header.pop("__metadata__", None)
        for item in self.header.values():
            start, end = item["data_offsets"]
            dtype = self._types[item["dtype"]]
            if (
                start < 0
                or self.base + end > size
                or end - start != math.prod(item["shape"]) * dtype.size
            ):
                raise ValueError("invalid safetensors offsets")

    def __getitem__(self, key):
        item = self.header[key]
        start, end = item["data_offsets"]
        buf = mx.zeros((end - start,), mx.uint8)
        mx.eval(buf)
        _read_into(self.fd, self.base + start, buf)
        return buf.view(self._types[item["dtype"]]).reshape(item["shape"])


class _Linears:
    def __init__(self, root, info, path):
        self.tables = _tables(root)
        with ExitStack() as files:
            src = _Safe(files, root / path)
            self.weights = {
                k: src[k]
                for k in src.header
                if not k.endswith((".codes", ".scales", ".biases", ".qscale_weight"))
            }
            self.packed = {}
            for k, meta in info["matrices"].items():
                codes, scales = src[k + ".codes"], src[k + ".scales"]
                packed = dict(meta, codes=codes, scales=scales)
                if meta["rate"] == "q4_g64":
                    biases = src[k + ".biases"]
                    validate_affine(
                        k, meta, codes, scales, biases, mx.int32, mx.bfloat16
                    )
                    packed.update(codes=codes.view(mx.uint32), biases=biases)
                self.packed[k] = packed
        mx.eval(
            self.weights,
            self.tables,
            [
                v
                for p in self.packed.values()
                for v in p.values()
                if isinstance(v, mx.array)
            ],
        )

    def linear(self, x, name):
        key = name + ".weight"
        if key in self.packed:
            p = self.packed[key]
            if p["rate"] == "q4_g64":
                return mx.quantized_matmul(
                    x,
                    p["codes"],
                    scales=p["scales"],
                    biases=p["biases"],
                    transpose=True,
                    group_size=p["group_size"],
                    bits=p["bits"],
                )
            return metal.dense(x, p, self.tables[p["rate"]])
        return metal.plain(x, self.weights[key])


class _Arena:
    """Byte-bounded global LRU in one shared Metal allocation.

    Each page holds records of a single size. A free slot is just a word
    offset, so hits, evictions and reads don't create or evaluate MLX arrays.
    A layer's routed IDs fence the previous layer before we reuse its slots.
    """

    def __init__(self, stack, capacity, slots, *, workers=4):
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
        self.capacity, self.slots = capacity, slots
        self.hot = OrderedDict()
        self.staged = OrderedDict()
        self.jobs = []
        self.used = self.hits = self.misses = self.transferred = self.reads = 0
        self.slab = None
        self.offsets = {}
        self.owners = {}
        self.transient = {}
        self.moves = 0

    def reserve(self, sizes, experts, max_routes=0, *, min_bytes=0):
        sizes = tuple(sizes)
        budget = min(self.capacity, sum(sizes) * experts)
        if self.slots is not None:
            budget = min(budget, self.slots * max(sizes))
        sizes = set(sizes)
        # A very small (even zero) cache still needs the current verification
        # batch. Those slots are never admitted above the user's LRU limit.
        self.working_bytes = max(
            budget, min_bytes, min(experts, max_routes) * max(sizes)
        )

        # Every full page accounts for at least 'usable' bytes of records.
        # One partial page per size suffices, even if the mix changes entirely.
        # Choose the least padding among page sizes ending on a record boundary.
        def layout(page):
            usable = min(page // s * s for s in sizes)
            count = max(1, (self.working_bytes + usable - 1) // usable + len(sizes) - 1)
            return page * count, page, count

        _, page, count = min(
            layout(n * size)
            for size in sizes
            for n in range(1, 65)
            if n * size >= max(sizes)
        )
        self.width = page // 4
        self.slab = mx.empty((count, self.width), mx.uint32)
        mx.eval(self.slab)
        self.host = np.asarray(self.slab).reshape(-1)
        self.pages = list(range(count))
        self.free = {s: set() for s in sizes}

    def _reclaim(self):
        # Only another rate can have free slots when this rate needs a page.
        # Move at most one page. Reserve the whole batch before starting I/O.
        for size, free in self.free.items():
            words = size // 4
            count = self.width // words
            if len(free) < count:
                continue
            page = Counter(pos // self.width for pos in free).most_common(1)[0][0]
            start = page * self.width
            slots = range(start, start + count * words, words)
            free.difference_update(slots)
            for old in slots:
                key = self.owners.pop(old, None)
                if key is not None:
                    pos = free.pop()
                    dst = self.host[pos : pos + words]
                    dst[:] = self.host[old : old + words]
                    if key in self.hot:
                        self.hot[key] = dst
                    elif key in self.staged:
                        self.staged[key] = dst
                    self.owners[pos] = key
                    self.offsets[key] = pos
                    self.moves += 1
            return page
        raise RuntimeError("expert arena exhausted")

    def _take(self, key, size):
        free = self.free[size]
        words = size // 4
        if not free:
            page = self.pages.pop() if self.pages else self._reclaim()
            start = page * self.width
            free.update(range(start, start + self.width // words * words, words))
        pos = free.pop()
        self.offsets[key] = pos
        self.owners[pos] = key
        return self.host[pos : pos + words]

    def _release(self, key, size):
        pos = self.offsets.pop(key)
        del self.owners[pos]
        self.free[size].add(pos)

    def _unpin(self):
        for key, size in self.transient.items():
            self._release(key, size)
        self.transient.clear()

    def _reserve_tail(self, required):
        # Gemma reserves its largest tail at load time. A lazily allocated
        # arena may have only the LRU slots. Extend it before submitting any
        # reads, keeping every existing word offset and all recency ordering.
        page = self.width * 4
        usable = min(page // size * size for size in self.free)
        extra = (required - self.working_bytes + usable - 1) // usable
        count = self.slab.shape[0]
        slab = mx.empty((count + extra, self.width), mx.uint32)
        host = np.asarray(slab).reshape(-1)
        host[: self.host.size] = self.host
        self.slab, self.host = slab, host
        self.pages.extend(range(count, count + extra))
        self.working_bytes += extra * usable
        for records in (self.hot, self.staged):
            for key, buf in records.items():
                if buf is not None:
                    pos = self.offsets[key]
                    records[key] = host[pos : pos + buf.size]

    def prefetch(
        self,
        layer,
        fd,
        size,
        sequence,
        file_offsets=None,
        *,
        admit_prefix: int | None = None,
    ):
        """Only the first admit_prefix routes may evict cached records, if set."""
        if self.slab is None:
            self.reserve([size], max(1, self.capacity // size))
        if self.jobs:
            self.join()
        if self.transient:
            self._unpin()
        active = {}
        staged = self.staged
        all_hits = True
        staged_bytes = 0
        mixed = file_offsets is not None
        for index, e in enumerate(sequence):
            key = layer, e
            if key in staged:
                self.hits += 1
                staged.move_to_end(key)
                continue
            n = size[e] if mixed else size
            if key in self.hot:
                self.hits += 1
                if staged:
                    active[e] = staged[key] = self.hot.pop(key)
                    self.used -= n
                    staged_bytes += n
                else:
                    self.hot.move_to_end(key)
                    active[e] = self.hot[key]
                continue
            speculative = admit_prefix is not None and index >= admit_prefix
            if speculative and e in active:
                # A repeated tail route shares its first transient read.
                self.hits += 1
                continue
            all_hits = False
            self.misses += 1
            can_cache = self.capacity >= n and self.slots != 0
            while can_cache and (
                self.used + staged_bytes + n > self.capacity
                or (
                    self.slots is not None and len(self.hot) + len(staged) >= self.slots
                )
            ):
                if speculative:
                    # Keep the slot pinned through this dispatch without
                    # displacing any hot or newly admitted verified route.
                    can_cache = False
                    break
                if not self.hot:
                    victim, _ = staged.popitem(last=False)
                    staged_bytes -= size[victim[1]] if mixed else size
                    continue
                victim, buf = self.hot.popitem(last=False)
                self.used -= buf.nbytes
                if victim[0] != layer or victim[1] not in active:
                    self._release(victim, buf.nbytes)
            active.setdefault(e, None)
            if can_cache:
                staged[key] = active[e]
                staged_bytes += n

        # Don't submit, join, or evaluate anything on an all-hit layer.
        if all_hits:
            return active, self.jobs
        pending = []
        moves = self.moves
        required = self.used + staged_bytes
        try:
            for e, buf in active.items():
                key = layer, e
                n = size[e] if mixed else size
                if buf is None:
                    pending.append(e)
                if key not in staged and key not in self.hot:
                    if (
                        admit_prefix is not None
                        or mixed
                        or len(active) * n <= self.working_bytes
                    ):
                        required += n
                        if buf is not None:
                            self.transient[key] = n
                    elif buf is not None:
                        # Oversized uniform prefill only. Copy a pinned hit before
                        # reusing its slot, without issuing a second read.
                        active[e] = mx.array(buf)
                        self._release(key, n)
                    else:
                        active[e] = mx.array(np.empty(n // 4, np.uint32))
            grew = admit_prefix is not None and required > self.working_bytes
            if grew:
                self._reserve_tail(required)
            for e in pending:
                key = layer, e
                n = size[e] if mixed else size
                if active[e] is None:
                    active[e] = self._take(key, n)
                    if key in staged:
                        staged[key] = active[e]
                    else:
                        self.transient[key] = n
            if grew or (mixed and moves != self.moves):
                # A later reservation can reclaim a page of a different rate.
                # Refresh all views before a worker pins a destination address.
                for e in active:
                    pos = self.offsets[layer, e]
                    n = size[e] if mixed else size
                    active[e] = self.host[pos : pos + n // 4]
            for e in pending:
                start = file_offsets[e] if mixed else e * size
                self.jobs.append(self.pool.submit(_read_into, fd, start, active[e]))
                self.reads += 1
                self.transferred += active[e].nbytes
        except BaseException:
            self.abort()
            raise
        return active, self.jobs

    def abort(self):
        if self.jobs:
            wait(self.jobs)
            self.jobs.clear()
        for key, buf in self.staged.items():
            if buf is not None:
                self._release(key, buf.nbytes)
        self.staged.clear()
        self._unpin()

    def join(self):
        try:
            for job in self.jobs:
                job.result()
        except BaseException:
            self.abort()
            raise
        self.jobs.clear()
        self.hot.update(self.staged)
        self.used += sum(buf.nbytes for buf in self.staged.values())
        self.staged.clear()

    def records(self, layer, active):
        result = {}
        for e, buf in active.items():
            if isinstance(buf, mx.array):
                result[e] = buf
            else:
                page, word = divmod(self.offsets[layer, e], self.width)
                result[e] = self.slab[page, word : word + buf.size]
        return result

    def stats(self):
        return {
            "hits": self.hits,
            "misses": self.misses,
            "prefetch_reads": self.reads,
            "bytes_transferred": self.transferred,
            "resident_bytes": self.used,
            "capacity_bytes": self.capacity,
            "slab_bytes": self.slab.nbytes if self.slab is not None else 0,
            "relocated_records": self.moves,
        }


def _blocks(words):
    """Arena addresses are word offsets. Narrow only after dividing by four."""
    if words % 4 or not 0 <= words < 1 << 34:
        raise ValueError("unaligned or out-of-range expert address")
    return words // 4


class _Bank:
    def __init__(
        self, stack, root, info, c, cache, nocache, *, draft=False, sizes=None
    ):
        self.rates, self.sizes, self.slabs, self.fds = {}, {}, {}, {}
        self.file_offsets = {}
        self.experts = c.experts
        self.mixed = sizes is not None
        self.cache = cache
        for key, layer in info.items():
            i = int(key)
            if self.mixed:
                ids = self.rates[i] = layer["expert_rate_ids"]
                offsets = self.file_offsets[i] = layer["expert_offsets"]
                self.sizes[i] = tuple(sizes[r] for r in ids)
                length = sum(self.sizes[i])
            else:
                rate = self.rates[i] = layer["rate"]
                size = self.sizes[i] = metal.expert_bytes(
                    c.latent, c.expert_hidden, rate
                )
                if size % 4 or layer.get("record_bytes", size) != size:
                    raise ValueError("invalid expert record size")
                length = c.experts * size
            path = root / ("experts.bin" if draft else f"experts_layer_{i:02d}.bin")
            if path.stat().st_size != length:
                raise ValueError(f"invalid expert bank {path.name}")
            fd = _open(stack, path, nocache)
            if cache is not None:
                self.fds[i] = fd
                continue
            slab = mx.empty(length // 4, mx.uint32)
            mx.eval(slab)
            _read_into(fd, 0, slab)
            if self.mixed:
                blocks = mx.array([off // 16 for off in offsets], mx.uint32)
                self.slabs[i] = (slab, blocks, mx.array(ids, mx.uint8))
                mx.eval(self.slabs[i])
            else:
                self.slabs[i] = slab.reshape(c.experts, -1)
        if cache is not None:
            if self.mixed:
                # Even a zero-byte LRU needs the active records of one prefill.
                # Oversize records bypass admission, leaving earlier hits intact.
                records = [n for layer in self.sizes.values() for n in layer]
                scratch = max(map(sum, self.sizes.values()))
                if cache.capacity < max(records):
                    scratch += cache.capacity
                cache.reserve(records, 1, min_bytes=scratch)
            else:
                cache.reserve(self.sizes.values(), c.experts, 4 * c.top_k)

    def prefill(self, layer, experts, counts):
        """Serve hits in place and stream misses in file order without eviction."""
        cache = self.cache
        if cache.jobs:
            cache.join()
        cache._unpin()
        sizes = self.sizes[layer]
        starts = self.file_offsets.get(layer)
        rates = self.rates[layer]

        def describe(subset, slab, words):
            if not self.mixed:
                return subset, slab, np.asarray(words)
            blocks = mx.array([_blocks(pos) for pos in words], mx.uint32)
            rate_ids = mx.array([rates[experts[j]] for j in subset], mx.uint8)
            return subset, (slab, blocks, rate_ids), np.arange(len(subset))

        hits, misses = [], []
        for j, e in enumerate(experts.tolist()):
            if (layer, e) in cache.hot:
                hits.append(j)
            else:
                misses.append(j)
        # For sparse reads that fit, the four reader threads can fill the
        # final slots directly. No staging copy or eviction is needed.
        missing_bytes = sum(sizes[experts[j]] if self.mixed else sizes for j in misses)
        if (
            misses
            and len(misses) < 0.6 * self.experts
            and cache.used + missing_bytes <= cache.capacity
            and (cache.slots is None or len(cache.hot) + len(misses) <= cache.slots)
        ):
            cache.prefetch(layer, self.fds[layer], sizes, experts.tolist(), starts)
            cache.join()
            cache.hits += int(counts.sum()) - len(experts)
            hits = list(range(len(experts)))
            misses = []
        else:
            cache.hits += int(counts.sum()) - len(misses)
            cache.misses += len(misses)
        if hits:
            words = [cache.offsets[layer, int(experts[j])] for j in hits]
            yield describe(np.asarray(hits), cache.slab, words)
        if not misses:
            return

        # Double-buffer sequential runs. Never read a cached record to fill
        # a gap. The next read overlaps execution of the previous projection.
        limit = 64 << 20
        batches = []
        batch, used = [], 0
        for j in misses:
            e = int(experts[j])
            n = sizes[e] if self.mixed else sizes
            pos = starts[e] if self.mixed else e * n
            if used and used + n > limit:
                batches.append((batch, used))
                batch, used = [], 0
            batch.append((j, pos, used, n))
            used += n
        batches.append((batch, used))
        width = max(n for _, n in batches) // 4
        buffers = [mx.empty(width, mx.uint32) for _ in batches[:2]]
        mx.eval(buffers)

        def submit(batch, buf):
            host = np.asarray(buf)
            start = 0
            jobs = []
            for k, (_, pos, dst, n) in enumerate(batch):
                if k + 1 == len(batch) or batch[k + 1][1] != pos + n:
                    _, origin, first, _ = batch[start]
                    view = host[first // 4 : (dst + n) // 4]
                    jobs.append(
                        cache.pool.submit(_read_into, self.fds[layer], origin, view)
                    )
                    start = k + 1
            return jobs

        pending = [submit(batches[0][0], buffers[0])]
        try:
            for k, (batch, n) in enumerate(batches):
                if k + 1 < len(batches):
                    pending.append(submit(batches[k + 1][0], buffers[(k + 1) % 2]))
                for job in pending[0]:
                    job.result()
                pending.pop(0)
                buf = buffers[k % 2]
                cache.transferred += n
                cache.reads += len(batch)
                # Fill only unused capacity. The hot set survives every
                # subsequent window, even when the entire layer is active.
                host = np.asarray(buf)
                for j, _, dst, size in batch:
                    if cache.used + size > cache.capacity or (
                        cache.slots is not None and len(cache.hot) >= cache.slots
                    ):
                        continue
                    key = layer, int(experts[j])
                    view = cache._take(key, size)
                    view[:] = host[dst // 4 : (dst + size) // 4]
                    cache.hot[key] = view
                    cache.used += size
                subset = np.asarray([row[0] for row in batch])
                yield describe(subset, buf, [row[2] // 4 for row in batch])
        finally:
            wait([job for batch in pending for job in batch])

    def prefetch(self, i, ids, *, offsets=False):
        if self.cache is None:
            return self.slabs[i], []
        sequence = memoryview(ids).cast("B").cast("I")
        active, jobs = self.cache.prefetch(
            i, self.fds[i], self.sizes[i], sequence, self.file_offsets.get(i)
        )
        # Give MLX the final descriptor shape directly. A lazy reshape
        # here would add another operation between the ID fence and mix.
        if self.mixed:
            # Per-route descriptors point into one stable allocation, including
            # duplicate routes. No packed gather or per-record Metal allocations.
            positions = [_blocks(self.cache.offsets[i, e]) for e in sequence]
            rates = [self.rates[i][e] for e in sequence]
            return (
                mx.array(np.asarray(positions, np.uint32).reshape(ids.shape)),
                mx.array(rates, mx.uint8),
            ), jobs
        if offsets:
            positions = [self.cache.offsets[i, e] for e in sequence]
            return mx.array(np.asarray(positions, np.uint64).reshape(ids.shape)), jobs
        return self.cache.records(i, active), jobs


@dataclass
class ModelState:
    position: int = 0
    cache: dict = field(default_factory=dict)
    journal: dict | None = None
    cursor: mx.array | None = None
    mixer_chunk: int = MIXER_CHUNK
    _bindings: object | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _frames: list | None = field(default=None, init=False, repr=False, compare=False)

    def check_batch(self, batch):
        if self.cache and next(iter(self.cache.values())).shape[0] != batch:
            raise ValueError("batch size does not match decoder state")

    def snapshot(self):
        # Neither fork can append to a shared DSA allocation. A subsequent
        # native write detaches the live prefix once. GDP stays immutable.
        self._bindings = None
        return ModelState(self.position, self.cache.copy())

    fork_for_cache = snapshot
    __copy__ = snapshot

    def append(self, name, x, fp8=False, block=128):
        def store(key, data):
            b, t, d = data.shape
            old = self.cache.get(key)
            end = self.position + t
            if old is None or old.shape[1] < end:
                cap = max(64, 1 << (end - 1).bit_length())
                if old is None:
                    old = mx.zeros((b, cap, d), data.dtype)
                else:
                    old = mx.pad(old, [(0, 0), (0, cap - old.shape[1]), (0, 0)])
            self.cache[key] = mx.slice_update(
                old,
                data,
                mx.array([self.position]) if self.cursor is None else self.cursor,
                [1],
            )
            return self.cache[key]

        if fp8:
            codes, scale = metal.pack_fp8(x, block)
            return store(name, codes), store(name + ".scale", scale)
        return store(name, x)


def _norm(x, weight, eps):
    return mx.fast.rms_norm(
        x.astype(mx.float32), weight.astype(mx.float32), eps
    ).astype(x.dtype)


def _silu(x):
    return x * mx.sigmoid(x)


class _Decoder(_Linears):
    def __init__(
        self, stack, root, meta, c, cache, nocache, draft=False, *, sizes=None
    ):
        self.c, self.draft = c, draft
        if draft:
            info, banks, path = (
                meta["dense"],
                {"0": meta["experts"]},
                "dense.safetensors",
            )
        else:
            info, banks, path = meta["spine"], meta["layers"], "spine.safetensors"
        super().__init__(root, info, path)
        self.bank = _Bank(
            stack, root, banks, c, cache, nocache, draft=draft, sizes=sizes
        )

        # Evaluate immutable transforms once. Each stream uses the same
        # sigmoid weights at every position.
        self.pairs = {}
        if self.bank.mixed:
            validate_books(self.tables)
            self.books = mx.stack([self.tables[r] for r in MIXED_RATES])
            mx.eval(self.books, metal.mixed_shifts())
        else:
            for rate in set(self.bank.rates.values()):
                pair = metal.paired_table(rate, self.tables.get(rate))
                if pair is not None:
                    self.pairs[rate] = pair
        self.readers = {}
        self.writers = {}
        self.conv = {}
        for name, w in list(self.weights.items()):
            if name.endswith(".read_logit"):
                self.readers[name.removesuffix(".read_logit")] = mx.sigmoid(
                    w.astype(mx.float32)
                ).astype(mx.bfloat16)
            if name.endswith(".write_logit"):
                p = name.removesuffix("write_logit")
                self.writers[p] = (
                    2 * mx.sigmoid(w.astype(mx.float32)),
                    1
                    - c.max_forget
                    * mx.sigmoid(
                        -self.weights[p + "discount.retention_logit"].astype(mx.float32)
                    ),
                )
            if name.endswith(".q_conv1d.weight"):
                p = name.removesuffix("q_conv1d.weight")
                self.conv[p] = mx.concatenate(
                    [self.weights[p + a + "_conv1d.weight"] for a in "qkv"]
                )
        mx.eval(self.readers, self.writers, self.conv, self.pairs)
        self.graphs = {}

    def norm(self, x, name):
        return _norm(x, self.weights[name + ".weight"], self.c.norm_eps)

    def _read(self, streams, key):
        factors = self.readers.get(key)
        if factors is None:
            factors = mx.sigmoid(self.weights[key + ".read_logit"].astype(mx.float32))
        factors = factors.astype(streams.dtype).astype(mx.float32)
        return mx.sum(streams.astype(mx.float32) * factors[:, None], axis=-2).astype(
            streams.dtype
        )

    def _branch(self, streams, p):
        return self._read_norm(streams, p + "_connection.reader", p + "_norm")

    def _read_norm(self, streams, key, norm):
        if (
            streams.shape[-2] == 3
            and streams.shape[-1] % 256 == 0
            and self.c.norm_eps == 1e-5
        ):
            return metal.read_norm(
                streams, self.readers[key], self.weights[norm + ".weight"]
            )
        return self.norm(self._read(streams, key), norm)

    def _write(self, streams, update, p):
        p += "_connection.writer."
        return metal.residual_write(streams, update, *self.writers[p])

    def _gdp(self, x, p, state):
        c, w, linear = self.c, self.weights, self.linear
        b, t, _ = x.shape
        h, k, v = c.linear_heads, c.key_dim, c.value_dim
        q, kproj, vproj = (linear(x, p + "w" + a) for a in "qkv")
        conv = self.conv[p]
        key = p + "window"
        window = state.cache.get(key)
        if window is None:
            window = mx.zeros((b, c.kernel - 1, conv.shape[0]), x.dtype)
        acc = state.cache.get(p)
        if acc is None:
            acc = mx.zeros((b, h, k, v), mx.float32)
        if (k, v, c.kernel, c.norm_eps, c.decay_floor) == (
            128,
            64,
            4,
            1e-5,
            None,
        ) and t <= 4:
            save = state.journal is not None
            z, new_window, new_state = metal.gdp_step(
                q,
                kproj,
                vproj,
                window,
                conv,
                linear(x, p + "w_decay"),
                w[p + "decay.A_log"],
                w[p + "decay.dt_bias"],
                linear(x, p + "w_beta"),
                linear(x, p + "wo_gate"),
                w[p + "o_norm.weight"],
                acc,
                save,
            )
            if save:
                state.journal[key], state.journal[p] = new_window, new_state
                new_window, new_state = new_window[-1], new_state[-1]
            state.cache[key], state.cache[p] = new_window, new_state
            return linear(z, p + "wo")
        decay = linear(x, p + "w_decay").astype(mx.float32) + w[
            p + "decay.dt_bias"
        ].astype(mx.float32)
        g = -mx.exp(w[p + "decay.A_log"].astype(mx.float32)) * mx.logaddexp(decay, 0.0)
        if c.decay_floor is not None:
            g = mx.maximum(g, c.decay_floor)
        beta = mx.sigmoid(linear(x, p + "w_beta").astype(mx.float32)).reshape(
            b, t, h, 3
        )
        # Project a wide block once, but advance convolution and the
        # recurrent state in the same bounded slices as a short prefill.
        width = max(4, state.mixer_chunk)
        parts = []
        for start in range(0, t, width):
            sl = slice(start, start + width)
            size = min(width, t - start)
            inputs = mx.concatenate(
                [window, mx.concatenate([q[:, sl], kproj[:, sl], vproj[:, sl]], -1)], 1
            )
            window = mx.contiguous(inputs[:, size:])
            mixed = metal.causal_conv(inputs, conv)
            query, keys, vals = mx.split(mixed, [h * k, 4 * h * k], axis=-1)
            y, acc = metal.delta_product(
                query.reshape(b, size, h, k),
                keys.reshape(b, size, h, 3, k),
                vals.reshape(b, size, h, 3, v),
                g[:, sl],
                beta[:, sl],
                acc,
            )
            parts.append(y)
        state.cache[key], state.cache[p] = window, acc
        y = parts[0] if len(parts) == 1 else mx.concatenate(parts, 1)
        gate = _silu(linear(x, p + "wo_gate").astype(mx.float32)).reshape(y.shape)
        z = y.astype(mx.float32) * gate
        z = mx.fast.rms_norm(z, None, c.norm_eps).reshape(b, t, h * v) * w[
            p + "o_norm.weight"
        ].astype(mx.float32)
        return linear(z.astype(x.dtype), p + "wo")

    def _index(self, x, p, state):
        c = self.c

        def norm(a, name):
            return mx.fast.layer_norm(
                a.astype(mx.float32),
                self.weights[p + name + ".weight"].astype(mx.float32),
                self.weights[p + name + ".bias"].astype(mx.float32),
                c.index_eps,
            ).astype(x.dtype)

        k = norm(self.linear(x, p + "wk"), "k_norm")
        keys = state.append(p, k, c.fp8_index, c.index_dim)
        if state.position + x.shape[1] <= c.index_topk:
            return None
        q = self.linear(norm(x, "q_input_norm"), p + "wq_b").reshape(
            *x.shape[:2], c.index_heads, c.index_dim
        )
        if c.fp8_index:
            q = metal.fp8_round(q, c.index_dim)
        weights = (
            self.linear(x, p + "weights_proj").astype(mx.float32)
            * (c.index_dim * c.index_heads) ** -0.5
        )
        return metal.index_topk(q, keys, weights, state.position, c.index_topk)

    def _dsa(self, x, p, state, mode="full", previous=None):
        b, t, _ = x.shape
        c = self.c
        q = self.linear(x, p + "wq").reshape(b, t, c.heads, c.head_dim)
        fp8 = c.mtp_fp8_kv if self.draft else c.fp8_kv
        k, v = (state.append(p + a, self.linear(x, p + "w" + a), fp8) for a in "kv")
        indices = self._index(x, p + "indexer.", state) if mode == "full" else previous
        width = max(4, state.mixer_chunk)
        selected = None if mode == "off" else indices
        if t <= width:
            y = metal.sparse_mqa(q, k, v, state.position, selected, state.cursor)
        else:
            parts = []
            for start in range(0, t, width):
                end = min(start + width, t)
                rows = None
                if selected is not None and state.position + end > c.index_topk:
                    rows = selected[:, start:end]
                parts.append(
                    metal.sparse_mqa(
                        q[:, start:end], k, v, state.position + start, rows
                    )
                )
            y = mx.concatenate(parts, 1)
        return self.linear(y.reshape(b, t, -1), p + "wo"), indices

    def _ffn(self, x, p):
        return self.linear(metal.clamped_relu2(self.linear(x, p + "w1")), p + "w2")

    def _gate(self, x, p):
        c = self.c
        logits = metal.plain(x, self.weights[p + "gate.weight"], router=True)
        return metal.routing(
            logits, self.weights[p + "router_biases"], c.top_k, c.routed_scale
        )

    def _route(self, x, p, i):
        ids, weights = self._gate(x, p)
        if x.size // x.shape[-1] >= 5:
            # The shortcut is independent of the mixer. Start the small
            # route readback now; consume it after submitting the mixer.
            mx.async_eval(ids, weights)
            records, jobs = self.bank.slabs.get(i), None
        else:
            records, jobs = self.bank.prefetch(i, ids)
        latent = self.linear(x, p + "routed_expert_down_proj")
        return latent, ids, weights, records, jobs

    def _moe(self, x, p, i, route):
        latent, ids, weights, records, jobs = route
        shared = self._ffn(x, p + "shared_experts.")
        # Commit the independent mixer and shared branch before joining I/O.
        if jobs is None or jobs:
            mx.async_eval(shared, latent, weights)
            if jobs:
                self.bank.cache.join()
        return self._routed(p, i, latent, ids, weights, records), shared

    def _routed(self, p, i, latent, ids, weights, records, *, offsets=False):
        if records is None and not offsets:
            mixed = self.bank.mixed
            rate = "mixed" if mixed else self.bank.rates[i]
            outputs = metal._prefill(
                latent,
                None,
                ids,
                rate,
                self.books if mixed else self.tables.get(rate),
                self.c.expert_hidden,
                True,
                offsets=not mixed,
                load=lambda experts, counts: self.bank.prefill(i, experts, counts),
            )
        elif self.bank.mixed:
            if self.bank.cache is not None:
                blocks, rates = ids if offsets else records
                records, ids = (self.bank.cache.slab, blocks, rates), None
            outputs = metal.mixed_moe(
                latent, records, ids, self.books, self.c.expert_hidden
            )
        else:
            rate = self.bank.rates[i]
            outputs = metal.moe(
                latent,
                records,
                ids,
                rate,
                self.tables.get(rate),
                self.c.expert_hidden,
                pairs=self.pairs.get(rate),
                offsets=offsets,
            )
        value = mx.sum(outputs.astype(mx.float32) * weights[..., None], axis=-2).astype(
            latent.dtype
        )
        z = self.norm(value, p + "routed_expert_norm")
        return self.linear(z, p + "routed_expert_up_proj")

    def _can_compile(self, t, state):
        # Sparse indexing and capacity growth still need the host position.
        end = state.position + t
        return (
            t <= 4
            and bool(state.cache)
            and end <= self.c.index_topk
            and all(
                a.shape[1] >= end
                for k, a in state.cache.items()
                if k.endswith(".attention.k")
            )
        )

    def run(self, x, state):
        state._bindings = state._frames = None
        t = x.shape[1]
        if self.bank.cache is not None:
            try:
                if x.shape[0] == 1 and self._can_compile(t, state):
                    return self._stream_layers(x, state)
                return self._layers(x, state)
            except BaseException:
                # The mixer can fail between route submission and the I/O join.
                self.bank.cache.abort()
                raise
        if x.shape[0] * t > 4 or not self._can_compile(t, state):
            return self._layers(x, state)
        # Capacity changes retrace the graph. Within a capacity bucket the
        # only varying scalar is a device cursor used by both K/V and masking.
        save = state.journal is not None
        if save not in self.graphs:
            decoder = weakref.proxy(self)

            def walk(embeddings, cache, cursor):
                work = ModelState(0, cache.copy(), {} if save else None, cursor)
                h = decoder._layers(embeddings, work)
                return h, work.cache, work.journal or {}

            self.graphs[save] = mx.compile(walk)
        cursor = mx.array([state.position], mx.uint32)
        h, state.cache, history = self.graphs[save](x, state.cache, cursor)
        if save:
            state.journal = history
        state.position += t
        return h

    def _shortcut(self, streams, p):
        return self._read_norm(
            streams, p + "shortcut_moe_reader", p + "shortcut_moe_pre_norm"
        )

    def _mixer(self, streams, i, kind, ffn, state, indices=None):
        p = f"layers.{i}.attention"
        x = self._branch(streams, p)
        if kind == "M":
            update = self._gdp(x, p + ".", state)
        else:
            update, indices = self._dsa(x, p + ".", state, self.c.sharing[i], indices)
        streams = self._write(streams, update, p)
        if ffn == "-":
            fp = f"layers.{i + 1}.ffn"
            update = self._ffn(self._branch(streams, fp), fp + ".ffn.")
            streams = self._write(streams, update, fp)
        return streams, indices

    def _combine(self, streams, routed, shared, p):
        update = routed.astype(mx.float32) + shared.astype(mx.float32)
        return self._write(streams, update, p + "ffn")

    def _stream_graph(self, i, kind, ffn, state):
        # Trace only this layer's cache entries. Passing the whole decoder
        # state through each graph would cost quadratic Python tree walks.
        p = f"layers.{i}."
        keys = tuple(k for k in state.cache if k.startswith(p))
        save = state.journal is not None
        decoder = weakref.proxy(self)

        def gate(streams):
            shortcut = decoder._shortcut(streams, p)
            ids, weights = decoder._gate(shortcut, p)
            return shortcut, ids, weights

        def mix(streams, cache, cursor, shortcut):
            work = ModelState(0, cache.copy(), {} if save else None, cursor)
            streams, _ = decoder._mixer(streams, i, kind, ffn, work)
            values = ()
            if ffn == "E":
                x = decoder._branch(streams, p + "ffn")
                shared = decoder._ffn(x, p + "shared_experts.")
                latent = decoder.linear(shortcut, p + "routed_expert_down_proj")
                values = (shared, latent)
            return streams, work.cache, work.journal or {}, values

        def finish(streams, shared, latent, weights, offsets):
            routed = decoder._routed(
                p, i, latent, offsets, weights, decoder.bank.cache.slab, offsets=True
            )
            return decoder._combine(streams, routed, shared, p)

        return keys, mx.compile(gate), mx.compile(mix), mx.compile(finish)

    def _stream_layers(self, x, state):
        c = self.c
        save = state.journal is not None
        if save not in self.graphs:
            self.graphs[save] = [
                (i, ffn, *self._stream_graph(i, kind, ffn, state))
                for i, kind, ffn in c.blocks
            ]
        cursor = mx.array([state.position], mx.uint32)
        streams = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], c.streams, c.dim))
        for i, ffn, keys, gate, mix, finish in self.graphs[save]:
            shortcut = ()
            if ffn == "E":
                shortcut, ids, weights = gate(streams)
                offsets, jobs = self.bank.prefetch(i, ids, offsets=True)
            cache = {k: state.cache[k] for k in keys}
            streams, updates, history, values = mix(streams, cache, cursor, shortcut)
            state.cache.update(updates)
            if save:
                state.journal.update(history)
            if ffn == "E":
                if jobs:
                    mx.async_eval(values, weights)
                    self.bank.cache.join()
                streams = finish(streams, *values, weights, offsets)
        state.position += x.shape[1]
        return self._read_norm(streams, "wide_residual_readout", "norm")

    def _layers(self, x, state):
        c = self.c
        streams = mx.broadcast_to(x[..., None, :], (*x.shape[:-1], c.streams, c.dim))
        t = x.shape[1]
        base = state.position
        micro = max(4, state.mixer_chunk)
        width = micro * max(1, 2048 // micro)
        indices = [None] * ((t + width - 1) // width)
        for i, kind, ffn in c.blocks:
            p = f"layers.{i}."
            if ffn == "E":
                route = self._route(self._shortcut(streams, p), p, i)
            parts = []
            for j, start in enumerate(range(0, t, width)):
                state.position = base + start
                part = streams if t <= width else streams[:, start : start + width]
                part, indices[j] = self._mixer(part, i, kind, ffn, state, indices[j])
                if t > width:
                    mx.async_eval(part, state.cache)
                parts.append(part)
            streams = parts[0] if len(parts) == 1 else mx.concatenate(parts, 1)
            if ffn == "E":
                routed, shared = self._moe(
                    self._branch(streams, p + "ffn"), p, i, route
                )
                streams = self._combine(streams, routed, shared, p)
                del route
            if t >= 5:
                mx.eval(streams, state.cache)
        state.position = base + t
        return self._read_norm(streams, "wide_residual_readout", "norm")

    def draft_step(self, embeddings, hidden, state):
        state._bindings = state._frames = None
        state.check_batch(embeddings.shape[0])
        t = embeddings.shape[1]
        if embeddings.shape[0] * t > 4 or not self._can_compile(t, state):
            return self._draft(embeddings, hidden, state)
        if "draft" not in self.graphs:
            decoder = weakref.proxy(self)

            def draft(x, h, cache, cursor):
                work = ModelState(0, cache.copy(), cursor=cursor)
                out = decoder._draft(x, h, work)
                return out, work.cache

            self.graphs["draft"] = mx.compile(draft)
        cursor = mx.array([state.position], mx.uint32)
        result, state.cache = self.graphs["draft"](
            embeddings, hidden, state.cache, cursor
        )
        state.position += t
        return result

    def _draft(self, embeddings, hidden, state):
        pair = mx.concatenate(
            [self.norm(embeddings, "mtp_norm_e"), self.norm(hidden, "mtp_norm_h")],
            axis=-1,
        )
        x = self.linear(pair, "mtp_linear")
        for i in range(self.c.mtp_layers):
            p = f"mtp_layers.{i}."
            route = self._route(self.norm(x, p + "shortcut_moe_pre_norm"), p, i)
            update, _ = self._dsa(
                self.norm(x, p + "attention_norm"), p + "attention.", state
            )
            x = x + update
            routed, shared = self._moe(self.norm(x, p + "ffn_norm"), p, i, route)
            x = x + (routed + shared)
            if x.shape[1] >= 16:
                mx.eval(x, state.cache)
        state.position += x.shape[1]
        return self.norm(x, "mtp_norm")


def _gelu(x, approximate=False):
    z = x.astype(mx.float32)
    phi = (
        mx.tanh(math.sqrt(2 / math.pi) * (z + 0.044715 * z**3))
        if approximate
        else mx.erf(z / math.sqrt(2))
    )
    return (0.5 * z * (1 + phi)).astype(x.dtype)


def _rope(x, h, w, base):
    d = x.shape[-1]
    freq = base ** (-mx.arange(0, d, 2, dtype=mx.float32) / d)
    pos = mx.arange(h * w)
    theta = mx.concatenate(
        [(pos // w)[:, None] * freq[::2], (pos % w)[:, None] * freq[1::2]], axis=1
    )
    z = x.astype(mx.float32)
    re, im = z[..., ::2], z[..., 1::2]
    a, b = mx.cos(theta), mx.sin(theta)
    return (
        mx.stack([re * a - im * b, re * b + im * a], axis=-1)
        .reshape(x.shape)
        .astype(x.dtype)
    )


class VisionEncoder:
    """NCHW image to language embeddings. offload releases weights after each call."""

    def __init__(self, root, mode="offload"):
        if mode not in ("resident", "stream", "offload"):
            raise ValueError("invalid vision mode")
        self.root, self.mode = Path(root), mode
        self.info = _json(self.root / "manifest.json")
        self.cache = {}
        if mode == "resident":
            with ExitStack() as stack:
                self._load(stack, self.cache)

    def _read(self, src, key):
        info = self.info.get("linears", {}).get(key, {"rate": "bf16"})
        if info["rate"] == "bf16":
            return src[key]
        p = dict(info, codes=src[key + ".codes"], scales=src[key + ".scales"])
        return metal.decode_dense_matrix(p, src["lut." + info["rate"]])

    def _load(self, stack, cache):
        src = _Safe(stack, self.root / "vision.safetensors")
        names = (
            list(src.header)
            if self.info["variant"] == "bf16"
            else self.info["kept"] + list(self.info["linears"])
        )
        for key in names:
            cache[key] = self._read(src, key)
            mx.eval(cache[key])

    def __call__(self, image):
        with ExitStack() as stack:
            if self.mode == "stream":
                src = _Safe(stack, self.root / "vision.safetensors")

                def weight(name):
                    return self._read(src, name + ".weight")
            else:
                cache = self.cache if self.mode == "resident" else {}
                if not cache:
                    self._load(stack, cache)

                def weight(name):
                    return cache[name + ".weight"]

            return self._encode(image, weight)

    def _encode(self, image, weight):
        from .vision import validate_image

        c = self.info["config"]
        validate_image(image, c)

        def norm(x, name):
            return _norm(x, weight(name), c.get("norm_eps", 1e-5))

        def linear(x, name):
            return x @ weight(name).T

        pixels = mx.array(image, dtype=mx.bfloat16).transpose(0, 2, 3, 1)
        kernel = weight("vision_encoder.patch_conv").transpose(0, 2, 3, 1)
        grid = mx.conv2d(pixels, kernel, stride=c["patch_size"])
        batch, h, w, d = grid.shape
        heads = c["num_attention_heads"]
        x = norm(grid.reshape(batch, h * w, d), "vision_encoder.ln_pre")
        for i in range(c["num_hidden_layers"]):
            p = f"vision_encoder.transformer.layers.{i}."
            z = norm(x, p + "attention_norm")
            q, k, v = (
                linear(z, p + "attention.w" + a)
                .reshape(batch, h * w, heads, -1)
                .swapaxes(1, 2)
                for a in "qkv"
            )
            q, k = (_rope(a, h, w, c.get("rope_theta", 10000.0)) for a in (q, k))
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
            x = x + linear(y.swapaxes(1, 2).reshape(x.shape), p + "attention.wo")
            y = norm(x, p + "ffn_norm")
            p += "feed_forward."
            x = x + linear(_silu(linear(y, p + "w1")) * linear(y, p + "w3"), p + "w2")
            mx.eval(x)
        grid = norm(x, "pre_mm_projector_norm").reshape(batch, h, w, d)
        s = c["spatial_merge_size"]
        nh, nw = h // s, w // s
        grid = grid.reshape(batch, nh, s, nw, s, d)
        x = grid.transpose(0, 1, 3, 5, 2, 4).reshape(batch, nh * nw, d * s * s)
        x = linear(x, "patch_merger.merging_layer")
        x = linear(x, "vision_language_adapter.w_in")
        x = linear(
            _gelu(x, c.get("projector_gelu_tanh_approximate", True)),
            "vision_language_adapter.w_out",
        )
        mx.eval(x)
        return x


def probabilities(logits, temp, min_p, top_p=1.0, top_k=0):
    """Restrict the vocabulary, then apply nucleus and relative cutoffs."""
    if temp <= 0 or not 0 <= min_p <= 1 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("invalid sampling parameters")
    z = (logits.astype(mx.float32) - mx.max(logits, axis=-1, keepdims=True)) / temp
    indices = None
    if 0 < top_k < z.shape[-1]:
        indices = mx.argpartition(-z, top_k - 1, axis=-1)[..., :top_k]
        z = mx.take_along_axis(z, indices, axis=-1)
    if top_p < 1:
        order = mx.argsort(-z, axis=-1)
        z = mx.take_along_axis(z, order, axis=-1)
        indices = (
            order if indices is None else mx.take_along_axis(indices, order, axis=-1)
        )
        prior = mx.cumsum(
            mx.softmax(z, axis=-1, precise=True), axis=-1, inclusive=False
        )
        z = mx.where(prior < top_p, z, -mx.inf)
    if min_p:
        z = mx.where(z >= math.log(min_p), z, -mx.inf)
    probs = mx.softmax(z, axis=-1, precise=True)
    if indices is None:
        return probs
    return mx.put_along_axis(
        mx.zeros(logits.shape, dtype=probs.dtype), indices, probs, axis=-1
    )


def _pick(logits, temp, min_p, top_p=1.0, top_k=0):
    if not temp:
        return mx.argmax(logits, axis=-1), None
    probs = probabilities(logits, temp, min_p, top_p, top_k)
    return mx.random.categorical(mx.log(probs)), probs


def verify_proposals(target, proposal, drafts, uniforms):
    """Speculative acceptance. Include the target bonus after a full match.

    Target has one extra row. After the first rejection sample from the
    normalized positive part of p-q. The correction token belongs to the next
    block and is never inserted into either speculative cache.
    """
    n = len(drafts)
    rows = mx.arange(n)
    idx = mx.array(drafts, mx.int32)
    q = proposal[rows, idx]
    p = target[rows, idx]
    rejected = uniforms * q >= p
    count = mx.min(mx.where(rejected, rows, n))
    diff = mx.maximum(target[count] - proposal[mx.minimum(count, n - 1)], 0)
    weights = mx.where(count == n, target[count], diff)
    return count, mx.random.categorical(mx.log(weights))


class M5RuntimeMLX:
    """One inference stream per runtime. Resident decode stays on the device."""

    def __init__(
        self,
        tier_dir,
        *,
        preset="all",
        cache_bytes=None,
        cache_gb=None,
        cache_slots=None,
        nocache=None,
        mtp=None,
        vision=None,
        vision_mode="offload",
    ):
        root = Path(tier_dir)
        self.meta = meta = _json(root / "manifest.json")
        if meta.get("smoke"):
            raise ValueError(
                "expected an assembled Nano tier, not a partial stock overlay"
            )
        self.config = c = _config(_json(root / "params.json"))
        sizes = validate_layers(
            meta, c, (i for i, _, f in c.blocks if f == "E"), metal.expert_bytes
        )
        if preset == "32gb" and preset not in meta["presets"]:
            preset = "32gb_5090"
        if cache_gb is not None:
            if cache_bytes is not None:
                raise ValueError("specify only one of cache_gb and cache_bytes")
            if not math.isfinite(cache_gb) or cache_gb < 0:
                raise ValueError("cache_gb must be finite and nonnegative")
            cache_bytes = round(cache_gb * 1_000_000_000)
        limit = cache_bytes
        if limit is None:
            if preset in meta["presets"]:
                limit = meta["presets"][preset]["expert_cache_bytes"]
            elif preset == MAC_PRESET and meta["format"] == FORMAT:
                limit = MAC_CACHE_BYTES
            else:
                raise ValueError(f"unknown preset {preset}")
        if limit < 0 or (cache_slots is not None and cache_slots < 0):
            raise ValueError("negative cache capacity")
        resident = preset == "all" and cache_bytes is None and cache_slots is None
        if nocache is None:
            nocache = sys.platform == "darwin" and not resident

        def companion(kind, name):
            path = Path(name)
            if path.is_dir():
                return path
            return (root / meta["companions"][kind]).parent / name

        with ExitStack() as stack:
            previous = mx.set_cache_limit(256 << 20)
            stack.callback(mx.set_cache_limit, previous)
            self.cache_paths = [root]
            self._embeddings = OrderedDict()
            self.embed_gpu = None
            self._native_m4 = self._native_m4_error = None
            self.fd = _open(stack, root / "embed_bf16/embed.bin")
            if os.fstat(self.fd).st_size != c.vocab_size * c.dim * 2:
                raise ValueError("wrong BF16 embedding table size")
            self.cache = None if resident else _Arena(stack, limit, cache_slots)
            self.target = _Decoder(
                stack, root, meta, c, self.cache, nocache, sizes=sizes
            )
            self.mtp = None
            if mtp is not None:
                path = companion("mtp", mtp)
                self.cache_paths.append(path)
                self.mtp = _Decoder(
                    stack, path, _json(path / "manifest.json"), c, None, nocache, True
                )
            self.vision = (
                VisionEncoder(companion("vision", vision), vision_mode)
                if vision
                else None
            )
            self._resources = stack.pop_all()

    def _read_rows(self, tokens):
        width = self.config.dim * 2
        rows = {}
        start = 0
        for i, token in enumerate(tokens):
            if i + 1 < len(tokens) and tokens[i + 1] <= token + 2:
                continue
            first = tokens[start]
            size = (token + 1 - first) * width
            raw = os.pread(self.fd, size, first * width)
            if len(raw) != size:
                raise EOFError(f"incomplete embedding row {first + len(raw) // width}")
            for j in tokens[start : i + 1]:
                pos = (j - first) * width
                rows[j] = raw[pos : pos + width]
            start = i + 1
        return rows

    def _embedding_rows(self, ids, tokens=None):
        cache = self._embeddings
        if tokens is None:
            tokens = sorted(set(ids.ravel().tolist()))
        if not tokens or tokens[0] < 0 or tokens[-1] >= self.config.vocab_size:
            raise ValueError("invalid token IDs")
        rows = {i: cache[i] for i in tokens if i in cache}
        misses = [i for i in tokens if i not in rows]
        if self.cache is not None and len(misses) >= 64:
            batch = (len(misses) + 3) // 4
            runs = [misses[i : i + batch] for i in range(0, len(misses), batch)]
            for result in self.cache.pool.map(self._read_rows, runs):
                rows.update(result)
        else:
            rows.update(self._read_rows(misses))
        # Recency follows the prompt, independent of disk order or reader timing.
        for i in ids.ravel().tolist():
            cache[i] = rows[i]
            cache.move_to_end(i)
            if len(cache) > 4096:
                cache.popitem(last=False)
        return rows

    def _embedding_bytes(self, ids):
        rows = self._embedding_rows(ids)
        return b"".join(rows[i] for i in ids.flat)

    def embed(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size <= 4:
            raw = self._embedding_bytes(ids)
            row = np.frombuffer(raw, np.uint16).reshape(*ids.shape, self.config.dim)
            return mx.view(mx.array(row), mx.bfloat16, stream=mx.cpu)
        unique, inverse = np.unique(ids, return_inverse=True)
        tokens = unique.tolist()
        rows = self._embedding_rows(ids, tokens)
        raw = b"".join(rows[i] for i in tokens)
        data = (
            mx.array(np.frombuffer(raw, np.uint16))
            .view(mx.bfloat16)
            .reshape(len(unique), -1)
        )
        return data[mx.array(inverse.reshape(ids.shape), mx.int32)]

    def _gpu_embeddings(self):
        """Load directly into one shared allocation, only for resident drafting."""
        if self.cache is not None or mx.default_device() != mx.gpu:
            return None
        if self.embed_gpu is None:
            c = self.config
            budget = mx.device_info().get("max_recommended_working_set_size", 0)
            spare = budget - mx.get_active_memory() - mx.get_cache_memory()
            if spare < c.vocab_size * c.dim * 2 + (2 << 30):
                return None
            try:
                table = mx.empty((c.vocab_size, c.dim), mx.uint16)
                mx.eval(table)
                _read_into(self.fd, 0, table)
                self.embed_gpu = mx.view(table, mx.bfloat16, stream=mx.cpu)
            except (MemoryError, RuntimeError, OSError, EOFError):
                return None
        return self.embed_gpu

    def _forward(self, ids, state, *, greedy=False):
        from . import native_m4

        ids = np.asarray(ids, dtype=np.int64)
        result = native_m4.try_step(self, ids, state, greedy=greedy)
        if result is not None:
            return result
        h = self.target.run(self.embed(ids), state)
        logits = self.logits(h)
        return h, mx.argmax(logits, axis=-1) if greedy else logits

    def logits(self, hidden):
        return self.target.linear(hidden.astype(mx.float32), "output")

    def image_prompt(self, ids, image):
        """Replace image placeholder IDs with the encoder's projected patches."""
        if self.vision is None or self.config.image_token_id is None:
            raise ValueError("a vision companion and image token ID are required")
        ids = np.asarray(ids).reshape(1, -1)
        positions = np.flatnonzero(ids[0] == self.config.image_token_id)
        features = (
            mx.concatenate([self.vision(item) for item in image], axis=1)
            if isinstance(image, (list, Iterator))
            else self.vision(image)
        )
        if features.shape != (1, len(positions), self.config.dim):
            raise ValueError("expected one image placeholder per projected patch")
        x = self.embed(ids)
        x[0, mx.array(positions, mx.int32)] = features[0]
        return x

    def prefill(
        self, ids, state=None, *, hidden_only=False, last_only=False, chunk_size=512
    ):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or not ids.size or chunk_size <= 0:
            raise ValueError("expected nonempty batch of token sequences")
        micro = min(chunk_size, MIXER_CHUNK)
        chunk_size = expert_window(chunk_size, self.cache)
        spans = (
            prompt_spans(ids[0], chunk_size=chunk_size)
            if len(ids) == 1
            else (
                (j, min(ids.shape[1], j + chunk_size))
                for j in range(0, ids.shape[1], chunk_size)
            )
        )
        state = state or ModelState()
        state.check_batch(len(ids))
        state.mixer_chunk = micro
        if state.position + ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("context capacity exceeded")
        chunks = []
        for start, end in spans:
            if (
                not hidden_only
                and end - start <= 4
                and (not last_only or (end == ids.shape[1] and end - start == 1))
            ):
                _, out = self._forward(ids[:, start:end], state)
                mx.eval(out, state.cache)
                chunks.append(out)
                continue
            h = self.target.run(self.embed(ids[:, start:end]), state)
            if last_only and end < ids.shape[1]:
                continue
            if last_only:
                h = h[:, -1:]
            out = h if hidden_only else self.logits(h)
            mx.eval(out, state.cache)
            chunks.append(out)
        return (
            chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=1)
        ), state

    def decode(self, ids, state, *, hidden_only=False):
        return self.prefill(
            np.asarray(ids).reshape(-1, 1), state, hidden_only=hidden_only
        )

    def draft(self, hidden, first_token, state=None, depth=None):
        """Predict up to three continuations with the same MTP block and head."""
        if self.mtp is None:
            raise ValueError("load a draft companion first")
        state = state or ModelState()
        steps = self.config.mtp_depth if depth is None else depth
        if steps <= 0:
            return [], state
        tokens, _, _ = self._draft_block(
            hidden, int(first_token), state, steps, 0.0, 0.0, 1.0, 0, None
        )
        return tokens, state

    def _draft_block(
        self, h, token, state, depth, temp, min_p, top_p, top_k, eos_id, repair=None
    ):
        from . import native_m4

        if not 0 <= token < self.config.vocab_size:
            raise ValueError("invalid token IDs")
        table = self._gpu_embeddings()
        start = state.position + (len(repair[0]) if repair else 0)
        if table is not None and not temp:
            result = native_m4.try_draft(self, h, token, state, depth, repair)
            if result is not None:
                guesses, logits = result
                if eos_id in guesses:
                    count = guesses.index(eos_id) + 1
                    state.position = start + count
                    return guesses[:count], [], logits[:, :count]
                return guesses, [], logits

        if repair:
            ids = [repair[0]]
            x = self.embed(ids) if table is None else table[mx.array(ids, mx.int32)]
            self.mtp.draft_step(x, repair[1], state)
        choices, proposals, rows, keys = [], [], [], []
        if table is not None:
            token = mx.array(token, mx.int32)
        for _ in range(depth):
            x = self.embed([[token]]) if table is None else table[token.reshape(1, 1)]
            h = self.mtp.draft_step(x, h, state)
            logits = self.logits(h)
            choice, dist = _pick(logits[0, 0], temp, min_p, top_p, top_k)
            rows.append(logits)
            if temp:
                proposals.append(dist)
                if eos_id is not None:
                    keys.append(mx.random.state[0])
            if table is None:
                mx.eval(choice, state.cache)
                token = int(choice.item())
                choices.append(token)
                if token == eos_id:
                    break
            else:
                token = choice
                choices.append(choice)
        if table is not None:
            tokens = mx.stack(choices)
            mx.eval(tokens, state.cache)
            choices = tokens.tolist()
            if eos_id in choices:
                count = choices.index(eos_id) + 1
                if temp and count < len(choices):
                    # Discard random draws beyond the first end token.
                    mx.random.state[0][:] = keys[count - 1]
                state.position = start + count
                choices, proposals, rows = (
                    choices[:count],
                    proposals[:count],
                    rows[:count],
                )
        return choices, proposals, mx.concatenate(rows, axis=1)

    def _verify(self, ids, state, *, with_logits=False, greedy=False, consume=False):
        c = self.config
        save = (c.key_dim, c.value_dim, c.kernel, c.norm_eps, c.decay_floor) == (
            128,
            64,
            4,
            1e-5,
            None,
        )
        # Generation owns the working state and commits at least one row.
        # Do not force a copy-on-write detach on every verification block.
        work = state if consume and save else state.snapshot()
        if save:
            work.journal = {}
        if with_logits or greedy:
            h, scores = self._forward([ids], work, greedy=greedy)
            return h, work, scores
        return self.target.run(self.embed([ids]), work), work

    def _commit(self, state, work, candidates, count, h):
        if count != len(candidates):
            if work.journal is None:
                h = self.target.run(self.embed([candidates[:count]]), state)
                return h, state
            # The DSA caches are append-only. Rewind their logical end,
            # and choose the GDP state and convolution window from that step.
            work.position -= len(candidates) - count
            if work._frames is None or work._bindings is None:
                for name, history in work.journal.items():
                    work.cache[name] = history[count - 1]
            else:
                frame = work._frames[count - 1]
                # A partial commit selects different addresses from those
                # staged for a full-width continuation.
                work._bindings = work._bindings._replace(
                    views=work._bindings.views | frame, ticket=None
                )
                for name, binding in frame.items():
                    work.cache[name] = binding.value
        work._frames = None
        work.journal = None
        return h[:, :count], work

    @staticmethod
    def save_prefix(path, snapshot):
        mx.save_safetensors(path, snapshot.tensors())

    @staticmethod
    def load_prefix(path, length, speculative):
        data = mx.load(path)
        mx.eval(data)
        return Prefix(
            ModelState(length, Prefix.unpack(data, "target")),
            data["hidden"],
            ModelState(length - 1 if speculative else 0, Prefix.unpack(data, "draft")),
        )

    def prefill_prompt(
        self,
        prompt,
        *,
        prompt_cache=None,
        image=None,
        speculative=None,
        chunk_size=512,
        checkpoint_prefix: int | None = None,
    ):
        """Return the last hidden row and independent target and draft cursors."""
        use_mtp = self.mtp is not None if speculative is None else speculative
        if not len(prompt) or len(prompt) > self.config.max_position_embeddings:
            raise ValueError("invalid prompt length")
        if use_mtp and self.mtp is None:
            raise ValueError("no MTP companion loaded")
        # Image token IDs alone do not identify their projected embeddings.
        if image is not None:
            prompt_cache = None
        cached, snapshot = 0, None
        if prompt_cache is not None:
            cached, snapshot = prompt_cache.match(prompt, (self, use_mtp, chunk_size))
        if snapshot is None:
            state, draft, last = ModelState(), ModelState(), None
        else:
            state, draft = snapshot.target, snapshot.draft
            last = snapshot.hidden
        features = self.image_prompt(prompt, image) if image is not None else None
        state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
        checkpoint = checkpoint_prefix if prompt_cache is not None else None
        window = expert_window(chunk_size, self.cache)
        for start, end in prompt_spans(prompt, cached, window, checkpoint=checkpoint):
            x = (
                self.embed([prompt[start:end]])
                if features is None
                else features[:, start:end]
            )
            h = self.target.run(x, state)
            if use_mtp:
                # The first unseen token follows the final *cached* target row.
                if last is not None:
                    self.mtp.draft_step(
                        x, mx.concatenate([last, h[:, :-1]], axis=1), draft
                    )
                elif end > 1:
                    self.mtp.draft_step(x[:, 1:], h[:, :-1], draft)
            last = mx.array(h[:, -1:])
            mx.eval(last, state.cache, draft.cache)
            if prompt_cache is not None and end in (checkpoint, len(prompt)):
                prompt_cache.store(prompt[:end], Prefix(state, last, draft))
        return last, state, draft, cached

    def generate(
        self,
        prompt,
        max_tokens,
        *,
        eos_id=None,
        image=None,
        temp=0.0,
        min_p=0.005,
        top_p=1.0,
        top_k=0,
        speculative=None,
        seed=None,
        prompt_cache=None,
        checkpoint_prefix: int | None = None,
        chunk_size=512,
    ):
        """Yield generated IDs. Greedy and sampled verification share the same state cursor."""
        if temp < 0 or not math.isfinite(temp) or not 0 <= min_p <= 1:
            raise ValueError("expected finite temperature >= 0 and 0 <= min_p <= 1")
        if not 0 < top_p <= 1 or type(top_k) is not int or top_k < 0:
            raise ValueError("expected 0 < top_p <= 1 and nonnegative integer top_k")
        use_mtp = self.mtp is not None if speculative is None else speculative
        if use_mtp and self.mtp is None:
            raise ValueError("no MTP companion loaded")
        prompt = np.asarray(prompt, dtype=np.int64).reshape(-1)
        if len(prompt) > self.config.max_position_embeddings:
            raise ValueError("prompt exceeds context capacity")
        self.stats = stats = GenerationStats(prompt_tokens=len(prompt))
        remaining = min(max_tokens, self.config.max_position_embeddings - len(prompt))
        if remaining <= 0:
            return
        start = time.perf_counter()
        if temp and seed is not None:
            mx.random.seed(seed % (1 << 64))
        h, state, draft_state, stats.cached_tokens = self.prefill_prompt(
            prompt,
            prompt_cache=prompt_cache,
            checkpoint_prefix=checkpoint_prefix,
            speculative=use_mtp,
            image=image,
            chunk_size=chunk_size,
        )
        root, _ = _pick(self.logits(h), temp, min_p, top_p, top_k)
        mx.eval(root, draft_state.cache)
        token = int(root.item())
        stats.prefill_seconds = time.perf_counter() - start
        stats.generated = 1
        remaining -= 1
        yield token
        repair = None
        while remaining and token != eos_id:
            start = time.perf_counter()
            if not use_mtp or remaining == 1:
                # Single fence after the selected token AND the updated cache.
                h, choice = self._forward([[token]], state, greedy=not temp)
                if temp:
                    choice, _ = _pick(choice, temp, min_p, top_p, top_k)
                if not isinstance(choice, np.ndarray):
                    mx.eval(choice, state.cache)
                produced = [int(choice.item())]
            else:
                depth = min(remaining - 1, self.config.mtp_depth)
                mark = draft_state.position + (len(repair[0]) if repair else 0)
                guesses, proposal, _ = self._draft_block(
                    h,
                    token,
                    draft_state,
                    depth,
                    temp,
                    min_p,
                    top_p,
                    top_k,
                    eos_id,
                    repair,
                )
                depth = len(guesses)
                candidates = [token, *guesses]
                check, work, scores = self._verify(
                    candidates,
                    state,
                    with_logits=bool(temp),
                    greedy=not temp,
                    consume=True,
                )
                if not temp:
                    if not isinstance(scores, np.ndarray):
                        mx.eval(scores, work.cache)
                    predictions = scores.tolist()[0]
                    accepted = next(
                        (i for i, g in enumerate(guesses) if g != predictions[i]), depth
                    )
                    bonus = predictions[accepted]
                else:
                    count, choice = verify_proposals(
                        probabilities(scores[0], temp, min_p, top_p, top_k),
                        mx.stack(proposal),
                        guesses,
                        mx.random.uniform(shape=(depth,)),
                    )
                    mx.eval(count, choice, work.cache)
                    accepted, bonus = int(count.item()), int(choice.item())
                stats.blocks += 1
                stats.proposed += depth
                stats.accepted += accepted
                check, state = self._commit(
                    state, work, candidates, accepted + 1, check
                )
                # Root used the true preceding hidden state. Replace later
                # draft entries with accepted tokens and true target states.
                draft_state.position = mark + 1
                # Defer correction until there is a next block. Metal 4
                # encodes it with the next proposals in one submission.
                repair = (guesses[:accepted], check[:, :accepted]) if accepted else None
                h = check[:, -1:]
                produced = guesses[:accepted] + [bonus]
            stats.decode_seconds += time.perf_counter() - start
            for token in produced:
                stats.generated += 1
                remaining -= 1
                yield token
                if token == eos_id or not remaining:
                    return

    def telemetry(self):
        info = memory_report()
        if self.cache is not None:
            info["prefetch"] = self.cache.stats()
        return info

    def close(self):
        if self._native_m4 is not None:
            self._native_m4.close()
            self._native_m4 = None
        self.embed_gpu = None
        self._resources.close()
        self._embeddings.clear()
        metal.clear_constants()
        self.target = self.mtp = self.vision = self.cache = self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def load_tier(tier_dir, *, mtp=None, mtp_variant="mtp_rtr2", **kwargs):
    if mtp and Path(mtp).is_dir() and not (Path(mtp) / "dense.safetensors").is_file():
        from .bundle import resolve_mtp

        mtp = resolve_mtp(mtp, mtp_variant)
    return M5RuntimeMLX(tier_dir, mtp=mtp, **kwargs)
