"""Prefix checkpoints shared by MLX and CUDA. Device imports stay inside the MLX cache."""

from dataclasses import dataclass
from mmap import PAGESIZE
from pathlib import Path
from types import SimpleNamespace

from ..mistral5.cache import GenerationStats as _GenerationStats
from ..mistral5.cache import Prefix, _signature
from ..mistral5.cache import PromptCache as _Cache
from . import FULL, VERIFY_K

__all__ = ["GenerationStats", "KVCache", "PromptCache"]
CHUNK = 512


@dataclass
class GenerationStats(_GenerationStats):
    """Expert counters cover this request, including its uncached prompt."""

    memory_preset: str | None = None
    expert_hits: int = 0
    expert_misses: int = 0
    expert_read_bytes: int = 0

    def streaming_stats(self):
        if self.memory_preset is None:
            return {}
        return {
            "memory_preset": self.memory_preset,
            "expert_hits": self.expert_hits,
            "expert_misses": self.expert_misses,
            "expert_read_bytes": self.expert_read_bytes,
            "ssd_mb_per_tok": self.expert_read_bytes / 1e6 / max(1, self.generated),
            "l1_hit_rate": self.expert_hits
            / max(1, self.expert_hits + self.expert_misses),
        }


def _allocation(nbytes):
    # MLX Metal rounds allocations larger than a VM page up to whole pages.
    if nbytes <= PAGESIZE:
        return nbytes
    return (nbytes + PAGESIZE - 1) // PAGESIZE * PAGESIZE


class _MLXPrefix(Prefix):
    @property
    def nbytes(self):
        return sum(_allocation(t.nbytes) for t in self.tensors().values())


class _DiskCache(_Cache):
    """Use Nano's checksummed file format without a second in-memory LRU."""

    def _remember(self, key, snapshot):
        return True

    def lookup(self, ids, scope, hit):
        if self.scope != scope:
            # Final-row elision and CUDA precision both affect rounding.
            model = scope[0]
            mode = (
                f"mlx-elide-{model.elide}"
                if hasattr(model, "elide")
                else str(model.dtype)
            )
            self.signature = b"gemma4-v3" + mode.encode() + _signature(*scope)
            self.scope = scope
        return self._load(tuple(ids), hit)


class PromptCache(_Cache):
    """Bound resident snapshots and optional on-disk checkpoints independently."""

    def __init__(
        self,
        max_entries=4,
        max_bytes=1 << 30,
        *,
        directory=None,
        max_disk_bytes=20 << 30,
    ):
        self.disk = (
            _DiskCache(
                max_entries, max_disk_bytes, directory=Path(directory) / "gemma4"
            )
            if directory and max_disk_bytes
            else None
        )
        super().__init__(max_entries, max_bytes)

    def clear(self):
        super().clear()
        if self.disk:
            self.disk.clear()

    def match(self, ids, scope=None):
        hit, prefix = super().match(ids, scope)
        if self.disk and self.max_entries and scope is not None and hit < len(ids):
            result = self.disk.lookup(ids, scope, hit)
            if result:
                hit, prefix = result
                self._remember(tuple(ids[:hit]), prefix)
        return hit, prefix

    def checkpoint(self, length, nbytes):
        """Return the storage tier before we split prefill or copy any buffers."""
        if self.max_entries:
            if nbytes + 8 * length <= self.max_bytes:
                return "memory"
            if self.disk and self.disk.signature and nbytes <= self.disk.max_bytes:
                return "disk"
        return None

    def store(self, ids, snapshot):
        super().store(ids, snapshot)
        if self.disk and self.disk.signature and snapshot.nbytes <= self.disk.max_bytes:
            self.disk.store(ids, snapshot)


def snapshot(tensors, hidden):
    cls = _MLXPrefix if type(hidden).__module__ == "mlx.core" else Prefix
    return cls(SimpleNamespace(cache=tensors), hidden)


class KVCache:
    """Token-major buffers with enough history to undo the longest verification."""

    def __init__(self, c, capacity):
        import mlx.core as mx

        if not 0 < capacity <= c.max_position_embeddings:
            raise ValueError("invalid context capacity")
        self.c = c
        self.capacity = capacity
        self.length = 0
        self.last = {}
        self.cache = {}
        self.borrowed = set()
        for i, kind in enumerate(c.layer_types):
            self.last[kind] = i
            for field in ("k", "v"):
                self.cache[i, field] = mx.zeros(self.shape(i), mx.bfloat16)
        mx.eval(list(self.cache.values()))

    def ring_size(self, i):
        # A shorter request ends before the modulus can be reached. Keeping
        # the modulus independent of capacity makes native plans reusable.
        if self.c.layer_types[i] == FULL:
            return self.c.max_position_embeddings
        return self.c.sliding_window + CHUNK + VERIFY_K + 1

    def shape(self, i):
        c = self.c
        kind = c.layer_types[i]
        size = min(self.capacity, self.ring_size(i))
        heads = c.num_global_key_value_heads if kind == FULL else c.num_key_value_heads
        return size, heads, c.dim(kind)

    def seek(self, n):
        if not 0 <= n <= self.capacity:
            raise ValueError("KV capacity exceeded")
        self.length = n

    def writable(self):
        import mlx.core as mx

        for key in self.borrowed:
            self.cache[key] = mx.array(self.cache[key])
        if self.borrowed:
            mx.eval(list(self.cache.values()))
            self.borrowed.clear()

    def append(self, i, k, v, t, offset=0):
        size = self.shape(i)[0]
        start = (self.length + offset) % size
        first = min(size - start, t)
        for name, data in (("k", k), ("v", v)):
            buf = self.cache[i, name]
            data = data.reshape(t, *buf.shape[1:])
            buf[start : start + first] = data[:first]
            if t > first:
                buf[: t - first] = data[first:]
        return self.cache[i, "k"], self.cache[i, "v"]

    def fork_for_cache(self):
        other = object.__new__(type(self))
        other.__dict__ = vars(self).copy()
        other.cache = self.cache.copy()
        self.borrowed = set(self.cache)
        other.borrowed = set(self.cache)
        return other

    def prefix_nbytes(self, length):
        # One final BF16 hidden row plus the valid rows of each physical ring.
        return _allocation(self.c.hidden_size * 2) + sum(
            _allocation(min(length, len(buf)) * (buf.nbytes // len(buf)))
            for buf in self.cache.values()
        )

    def prefix(self, hidden, *, compact=True):
        # A contiguous slice can still pin a multi-GiB allocation. Disk-only
        # writes consume views synchronously and never hand them to the LRU.
        import mlx.core as mx

        data = {}
        for (i, field), buf in self.cache.items():
            size = buf.shape[0]
            j = self.length % size if self.length > size else 0
            if j:
                value = mx.concatenate([buf[j:], buf[:j]])
            else:
                value = buf[: self.length]
                if compact:
                    value = mx.array(value)
            data[f"{i}.{field}"] = value
        if compact:
            hidden = mx.array(hidden)
        mx.eval(list(data.values()), hidden)
        return snapshot(data, hidden)

    def restore(self, prefix, length):
        import mlx.core as mx

        self.seek(length)
        self.writable()
        for key, buf in self.cache.items():
            i, field = key
            value = prefix.target.cache[f"{i}.{field}"]
            n = min(len(value), len(buf))
            start = (length - n) % len(buf)
            first = min(n, len(buf) - start)
            buf[start : start + first] = value[-n:][:first]
            if n > first:
                buf[: n - first] = value[-n:][first:]
        mx.eval(list(self.cache.values()))
        return prefix.hidden
