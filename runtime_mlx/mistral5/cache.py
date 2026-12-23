"""Exact prompt snapshots shared by both Nano runtimes."""

import hashlib
import os
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Prefix:
    target: object
    hidden: object
    draft: object = None

    def fork(self):
        """Detach live decoder cursors on both sides of the cache boundary."""
        # Only copy-on-write states need to revoke write access. Other
        # runtimes already pass independent copies on store and restore.
        if not hasattr(self.target, "fork_for_cache"):
            return self
        return Prefix(
            self.target.fork_for_cache(),
            self.hidden,
            self.draft.fork_for_cache() if self.draft is not None else None,
        )

    @property
    def nbytes(self):
        return self.hidden.nbytes + sum(
            tensor.nbytes
            for state in (self.target, self.draft)
            if state is not None
            for tensor in state.cache.values()
        )

    def tensors(self):
        data = {"hidden": self.hidden}
        for name, state in (("target", self.target), ("draft", self.draft)):
            if state is not None:
                data.update({name + "." + k: v for k, v in state.cache.items()})
        return data

    @staticmethod
    def unpack(data, name):
        prefix = name + "."
        return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}


def _signature(model, draft, chunk):
    # Include local file identities as well as the architecture. Two tiers
    # can have identical dimensions and token IDs but different weights.
    files = []
    for root in model.cache_paths:
        for path in sorted(root.glob("*")) + [root / "embed_bf16/embed.bin"]:
            if path.name.startswith("nano-") or not path.is_file():
                continue
            if path.suffix in (".json", ".bin", ".safetensors", ".pt"):
                stat = path.stat()
                files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    device = str(getattr(model, "device", "mlx"))
    scope = ("nano-v1", type(model).__name__, device, draft, chunk, files)
    return hashlib.sha256(repr(scope).encode()).digest()


def _digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        while block := stream.read(1 << 20):
            digest.update(block)
        return digest.hexdigest()


class PromptCache:
    """LRU of exact token prefixes with an optional bounded disk cache."""

    def __init__(self, max_entries=4, max_bytes=1 << 30, *, directory=None):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("negative prompt cache budget")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.directory = Path(directory).expanduser() if directory else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            self._trim()
        self.clear()

    def clear(self):
        self.entries = OrderedDict()
        self.nbytes = 0
        self.scope = None
        self.signature = None

    def _files(self):
        for path in self.directory.glob("nano-*-*-*.safetensors"):
            _, length, key, checksum, *extra = path.stem.split("-")
            if extra or not length.isdecimal() or len(length) > 10:
                continue
            if (
                len(key) == len(checksum) == 64
                and all(c in "0123456789abcdef" for c in key + checksum)
                and not path.is_symlink()
                and path.is_file()
            ):
                yield int(length), key, checksum, path

    def _trim(self):
        files = []
        for _, _, _, path in self._files():
            try:
                stat = path.stat()
                files.append((stat.st_mtime_ns, path, stat.st_size))
            except FileNotFoundError:
                pass
        total = sum(size for _, _, size in files)
        for _, path, size in sorted(files):
            if total <= self.max_bytes:
                break
            path.unlink(missing_ok=True)
            total -= size

    def _key(self, tokens):
        return hashlib.sha256(
            self.signature + np.asarray(tokens, "<i8").tobytes()
        ).hexdigest()

    def _load(self, tokens, hit):
        candidates = (f for f in self._files() if hit < f[0] <= len(tokens))
        for n, key, checksum, path in sorted(candidates, reverse=True):
            prefix = tokens[:n]
            if self._key(prefix) != key:
                continue
            try:
                if path.stat().st_size > self.max_bytes or _digest(path) != checksum:
                    raise ValueError("damaged prompt snapshot")
                snapshot = self.scope[0].load_prefix(path, n, self.scope[1])
                os.utime(path, None)
                self._remember(prefix, snapshot)
                return n, snapshot.fork()
            except (OSError, ValueError, RuntimeError, KeyError):
                path.unlink(missing_ok=True)
        return None

    def _save(self, tokens, snapshot):
        # No pickle, token text, or mutable sidecar index. Rename only after
        # serialization and checksum have both succeeded.
        with tempfile.NamedTemporaryFile(
            dir=self.directory, suffix=".safetensors", delete=False
        ) as tmp:
            path = Path(tmp.name)
        try:
            self.scope[0].save_prefix(path, snapshot)
            if path.stat().st_size <= self.max_bytes:
                key = self._key(tokens)
                dest = (
                    self.directory
                    / f"nano-{len(tokens)}-{key}-{_digest(path)}.safetensors"
                )
                os.replace(path, dest)
                self._trim()
        finally:
            path.unlink(missing_ok=True)

    def match(self, ids, scope=None):
        if self.scope != scope:
            self.clear()
            self.scope = scope
            if self.directory and scope is not None:
                self.signature = _signature(*scope)
        tokens = tuple(map(int, ids))
        key = max(
            (k for k in self.entries if tokens[: len(k)] == k), key=len, default=None
        )
        if self.signature and self.max_entries and key != tokens:
            result = self._load(tokens, len(key) if key else 0)
            if result:
                return result
        if key is None:
            return 0, None
        self.entries.move_to_end(key)
        return len(key), self.entries[key].fork()

    def store(self, ids, snapshot):
        snapshot = snapshot.fork()
        key = tuple(map(int, ids))
        if self._remember(key, snapshot) and self.signature:
            self._save(key, snapshot)

    def _remember(self, key, snapshot):
        size = snapshot.nbytes + 8 * len(key)
        if not self.max_entries or size > self.max_bytes:
            return False
        if key in self.entries:
            self.nbytes -= self.entries.pop(key).nbytes + 8 * len(key)
        self.entries[key] = snapshot
        self.nbytes += size
        while len(self.entries) > self.max_entries or self.nbytes > self.max_bytes:
            old, entry = self.entries.popitem(last=False)
            self.nbytes -= entry.nbytes + 8 * len(old)
        return True


MIXER_CHUNK = 512
PREFILL_WINDOW = 8192


def prefill_window(chunk_size, *, max_window=PREFILL_WINDOW):
    if max_window < 1:
        raise ValueError("invalid prefill window")
    if chunk_size <= 4:
        return chunk_size
    micro = min(chunk_size, MIXER_CHUNK, max_window)
    return (max_window // micro) * micro


def expert_window(chunk_size, cache):
    limit = (
        4096
        if cache is not None and cache.capacity < 10_000_000_000
        else PREFILL_WINDOW
    )
    return prefill_window(chunk_size, max_window=limit)


def prompt_spans(ids, start=0, chunk_size=512, *, checkpoint=None):
    """Stream experts once per window, splitting only at a requested snapshot."""
    if chunk_size < 1:
        raise ValueError("invalid prefill chunk size")
    while start < len(ids):
        end = min(start + chunk_size, len(ids))
        if checkpoint is not None and start < checkpoint < end:
            end = checkpoint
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
