"""In-memory, per-model prompt snapshots shared by both Nano runtimes."""

from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class Prefix:
    target: object
    hidden: object
    draft: object = None

    @property
    def nbytes(self):
        return self.hidden.nbytes + sum(
            tensor.nbytes
            for state in (self.target, self.draft)
            if state is not None
            for tensor in state.cache.values()
        )


class PromptCache:
    """LRU of exact token prefixes. A snapshot also owns the last target hidden row."""

    def __init__(self, max_entries=4, max_bytes=1 << 30):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("negative prompt cache budget")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.clear()

    def clear(self):
        self.entries = OrderedDict()
        self.nbytes = 0
        self.scope = None

    def match(self, ids, scope=None):
        if self.scope != scope:
            self.clear()
            self.scope = scope
        tokens = tuple(ids)
        key = max(
            (k for k in self.entries if tokens[: len(k)] == k), key=len, default=None
        )
        if key is None:
            return 0, None
        self.entries.move_to_end(key)
        return len(key), self.entries[key]

    def store(self, ids, snapshot):
        key = tuple(map(int, ids))
        size = snapshot.nbytes + 8 * len(key)
        if not self.max_entries or size > self.max_bytes:
            return
        if key in self.entries:
            self.nbytes -= self.entries.pop(key).nbytes + 8 * len(key)
        self.entries[key] = snapshot
        self.nbytes += size
        while len(self.entries) > self.max_entries or self.nbytes > self.max_bytes:
            old, entry = self.entries.popitem(last=False)
            self.nbytes -= entry.nbytes + 8 * len(old)


# Keep the expert working set local to one layer for four 512-token mixer
# passes. Small explicit chunk sizes still bound activation scratch and the
# single-token setting retains the reproducible reference path.
MIXER_CHUNK = 512


def prefill_window(chunk_size):
    if chunk_size <= 4:
        return chunk_size
    micro = min(chunk_size, MIXER_CHUNK)
    return (2048 // micro) * micro


def prompt_spans(ids, start=0, chunk_size=512):
    """Keep matrix shapes identical on cold and resumed V15 chat prefills.

    Each user or tool turn ends in Tekken [/INST] (4) or [/TOOL_RESULTS] (8).
    A cold prefill traverses the same boundaries even without a cache.
    """
    if chunk_size < 1:
        raise ValueError("invalid prefill chunk size")
    for end in range(start + 1, len(ids) + 1):
        if ids[end - 1] in (4, 8) or end - start == chunk_size or end == len(ids):
            yield start, end
            start = end


@dataclass
class GenerationStats:
    prompt_tokens: int = 0
    cached_tokens: int = 0
    generated: int = 0
    prefill_seconds: float = 0
    decode_seconds: float = 0
    proposed: int = 0
    accepted: int = 0
    blocks: int = 0
