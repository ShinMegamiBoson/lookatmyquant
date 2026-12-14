"""Shared archive layout, retrieval policy and session lifecycle."""

from __future__ import annotations

import math
import time
from array import array
from dataclasses import dataclass

import numpy as np

from .bounded_kv_config import (
    BoundedKVConfig,
    format_replay_tokens,
    split_prompt_for_recall,
)

BLOCK = 16384


def residual_layers(n):
    return min(2, n - 1), n // 2


def query_input(tokenizer, ids, config):
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is None:
        bos = getattr(config, "bos_token_id", None)
    if bos is None:
        return ids, 0
    return (ids if ids[0] == bos else [bos, *ids]), 1


@dataclass(frozen=True)
class Projection:
    layer: int
    mean: object
    matrix: object


class BinaryIndex:
    """Keep completed pages immutable. Only the current page grows during archiving."""

    def __init__(self, cfg=None, projections=None, *, taps=(0, 1)):
        self.cfg = cfg or BoundedKVConfig()
        self.projections = projections
        self.taps = taps if projections is None else tuple(p.layer for p in projections)
        self.span_size = self.cfg.span_size
        self.page_size = max(1, BLOCK // self.span_size) * self.span_size
        self._ids = array("i")
        self._pages = []
        self._pending = [[], []]
        self._buffered = 0
        self.zca_fit_ms = 0.0

    @property
    def cold_ids(self):
        return np.frombuffer(self._ids, dtype=np.int32)

    @property
    def codes(self):
        return tuple(self._cat([page[i] for page in self._pages]) for i in range(2))

    @property
    def spans(self):
        return math.ceil(len(self._ids) / self.span_size)

    def memory_bytes(self):
        return {
            "binary_index_bytes": sum(x.nbytes for page in self._pages for x in page),
            "cold_token_bytes": self.cold_ids.nbytes,
            "projection_bytes": sum(p.mean.nbytes + p.matrix.nbytes for p in self.projections or ()),
        }

    def _encode(self, residuals):
        codes = tuple(self._pack(p, h) for p, h in zip(self.projections, residuals, strict=True))
        start = 0
        while start < len(codes[0]):
            if not self._pages or len(self._pages[-1][0]) == self.page_size:
                self._pages.append([x[:0] for x in codes])
            page = self._pages[-1]
            end = min(len(codes[0]), start + self.page_size - len(page[0]))
            for i, x in enumerate(codes):
                page[i] = self._cat([page[i], x[start:end]])
            self._realize(*page)
            start = end

    def append(self, token_ids, residuals):
        if len(residuals) != 2 or any(len(x) != len(token_ids) for x in residuals):
            raise ValueError("Expected two residual vectors per token")
        self._ids.frombytes(np.asarray(token_ids, np.int32).tobytes())
        if self.projections is None:
            n = min(len(token_ids), self.cfg.calibration_tokens - self._buffered)
            for queue, x in zip(self._pending, residuals, strict=True):
                queue.append(self._buffer(x[:n]))
            self._buffered += n
            if self._buffered < self.cfg.calibration_tokens:
                return
            self.finalize_calibration()
            residuals = tuple(x[n:] for x in residuals)
        if len(residuals[0]):
            self._encode(residuals)

    def finalize_calibration(self):
        if self.projections is not None or not self._buffered:
            return
        samples = [self._cat(xs) for xs in self._pending]
        self._sync(*samples)
        start = time.perf_counter()
        self.projections = tuple(
            self._fit(x, layer=self.taps[i], bits=self.cfg.bits, ridge=self.cfg.ridge, seed=42 + i)
            for i, x in enumerate(samples)
        )
        self._encode(samples)
        self._pending.clear()
        self._buffered = 0
        self._sync(*self._pages[-1])
        self.zca_fit_ms = 1000 * (time.perf_counter() - start)

    def project(self, residuals):
        self.finalize_calibration()
        return tuple(p(h) for p, h in zip(self.projections, residuals, strict=True))

    def _seed_codes(self, seeds, scale):
        samples = []
        for seed in seeds:
            page, start = divmod(seed * self.span_size, self.page_size)
            samples.append(self._pages[page][scale][start : start + self.span_size])
        return self._cat(samples)

    def chain(self, queries, exact_recent_len=0):
        self.finalize_calibration()
        spans = np.arange(self.spans)
        starts = spans * self.span_size
        eligible = (starts < len(self._ids) - exact_recent_len) | (starts + self.span_size > len(self._ids))
        if not eligible.any():
            eligible[:] = True
        hops = []
        for count in self.cfg.hops:
            if hops:
                seeds = hops[-1][: self.cfg.seeds]
                for seed in seeds:
                    eligible &= np.abs(spans - seed) > 1
                if not eligible.any():
                    break
                queries = tuple(self._seed_codes(seeds, i) for i in range(2))
            if not eligible.any():
                break
            winners = self._rank(queries, eligible, min(count, int(eligible.sum())))
            hops.append(winners)
            eligible[winners] = False
        return hops

    def retrieve(self, queries, exact_recent_len=0):
        return sorted(i for hop in self.chain(queries, exact_recent_len) for i in hop)


class RecallSession:
    """Archive only the reusable body. Replay and generation belong to a private branch."""

    def can_reuse_prefix(self, body_ids):
        return self.archived_ids == body_ids[: len(self.archived_ids)]

    def _field(self, cache):
        return next(iter(self._fields(cache)))

    def _chunks(self, ids, size, position=0, field=None):
        # Never rotate the end of a trained prefix in the extrapolation frame.
        size = size if size and size > 0 else self.cfg.prefill_chunk
        start = 0
        while start < len(ids):
            count = min(len(ids) - start, size)
            if position < self.trained:
                count = min(count, self.trained - position)
            if field is not None and field.merge:
                count = min(count, max(0, self.cfg.anchor - position) + field.capacity - field.n)
            yield ids[start : start + count]
            start += count
            position += count

    def _prepare(self, ids, stats, explicit_query_start, prefill_chunk, max_tokens):
        start = time.perf_counter()
        cfg = self.cfg
        stats.update(
            global_kv_mode=cfg.mode,
            bounded_base=cfg.base,
            recall_triggered=False,
            recall_spans=[],
            recall_tokens=0,
            search_ms=0.0,
            scan_ms=0.0,
            zca_fit_ms=0.0,
            replay_ms=0.0,
            index_bytes=0,
            cold_token_bytes=0,
            prompt_cached_tokens=0,
        )
        if cfg.enable_recall:
            body, query, suffix = split_prompt_for_recall(
                ids, self.tokenizer, explicit_query_start=explicit_query_start, tail_tokens=cfg.query_tail_tokens
            )
        if not cfg.enable_recall or len(body) <= cfg.exact_recall_threshold or not query:
            branch = self._fresh_cache()
            prompt = ids
            position = 0
        else:
            if not self.can_reuse_prefix(body):
                self.reset()
            reused = len(self.archived_ids)
            fitted = self.index.zca_fit_ms
            try:
                self.archive(body[reused:], chunk_size=prefill_chunk)
                self.index.finalize_calibration()
            except Exception:
                # A failed layer can leave only part of the prefix advanced.
                self.reset()
                raise
            self._sync()
            search = time.perf_counter()
            dense = self.index.project(self._query(query))
            self._sync(*dense)
            scan = time.perf_counter()
            spans = self.index.retrieve(dense, exact_recent_len=self._field(self.cache).n)
            end = time.perf_counter()
            newline = self.tokenizer.encode("\n", add_special_tokens=False)
            replay = format_replay_tokens(self.index.cold_ids, cfg.span_size, spans, newline)
            prompt = replay + query + suffix
            memory = self.index.memory_bytes()
            stats.update(
                recall_triggered=True,
                recall_spans=spans,
                recall_tokens=len(replay),
                search_ms=1000 * (end - search),
                scan_ms=1000 * (end - scan),
                zca_fit_ms=self.index.zca_fit_ms - fitted,
                prompt_cached_tokens=reused,
                index_bytes=memory["binary_index_bytes"],
                cold_token_bytes=memory["cold_token_bytes"],
            )
            branch = self._fork()
            position = len(body)
            for field in self._fields(branch):
                field.decode_limit = position + len(prompt) + max(64, max_tokens)
        before = time.perf_counter()
        remaining = len(prompt)
        for part in self._chunks(prompt, prefill_chunk, position, self._field(branch)):
            remaining -= len(part)
            logits = self._step(branch, part, last=remaining == 0)
        self._sync(logits)
        now = time.perf_counter()
        if stats["recall_triggered"]:
            stats["replay_ms"] = 1000 * (now - before)
        stats.update(prompt_s=now - start, kv_bytes=self._memory(branch))
        return branch, logits


@dataclass
class Centroids:
    k: object
    v: object
    mass: object
    pos: object
    stale: object = None

    @property
    def n(self):
        return self.k.shape[-2]


@dataclass
class DecodeTape:
    k_rot: object
    v: object
    bias: object
    length: int
    cursor: int


class BoundedField:
    """One owning layer. Raw storage survives tape invalidation and readout forks."""

    def __init__(self, cfg, trained, rope):
        self.cfg = cfg
        self.trained = trained
        self.rope = rope
        self.merge = cfg.base == "emeans"
        self.window = cfg.recent_window
        self.decode_limit = None
        self.length = self.n = self.first = 0
        self.anchor = self.tail = self.gist = self.tape = None

    @property
    def capacity(self):
        return self.window + (self.cfg.bridge if self.merge else 0)

    @property
    def offset(self):
        if self.length < self.trained or self.length < self.cfg.anchor:
            return self.length
        if self.merge:
            return self.cfg.anchor + self.cfg.span + self.n
        return self.cfg.anchor + min(self.n, self.window - 1)

    @property
    def state(self):
        tensors = list(self.anchor or ()) + list(self.tail or ())
        if self.gist is not None:
            tensors.extend(t for t in vars(self.gist).values() if t is not None)
        if self.tape is not None:
            tensors.extend((self.tape.k_rot, self.tape.v, self.tape.bias))
        return tensors

    def memory_bytes(self):
        return sum(t.nbytes for t in self.state)

    def _ordered(self, x):
        if not self.first:
            return x[..., : self.n, :]
        return self._join([x[..., self.first :, :], x[..., : self.first, :]])

    def _copy_into(self, branch, window):
        branch.window = max(window, self.n)
        branch.length, branch.n = self.length, self.n
        if self.anchor is not None:
            branch.anchor = tuple(self._clone(x) for x in self.anchor)
            branch.tail = tuple(self._alloc(x, branch.capacity) for x in self.tail)
            for x, out in zip(self.tail, branch.tail, strict=True):
                out[..., : self.n, :] = self._ordered(x)
            if self.gist is not None:
                branch.gist = Centroids(*(self._clone(x) if x is not None else None for x in vars(self.gist).values()))
        return branch

    def _prefix(self, bounded):
        keys, values = [], []
        a = min(self.length, self.cfg.anchor)
        if a:
            keys.append(self._rotate(self.anchor[0][..., :a, :], 0))
            values.append(self.anchor[1][..., :a, :])
        if self.gist is not None:
            pos = self._gist_positions() if bounded else self.gist.pos
            keys.append(self._rotate(self.gist.k, pos))
            values.append(self.gist.v)
        start = self.length - self.n
        if bounded and self.length >= self.cfg.anchor:
            start = a + (self.cfg.span if self.merge else 0)
        if self.n:
            keys.append(self._rotate(self._ordered(self.tail[0]), start))
            values.append(self._ordered(self.tail[1]))
        return keys, values, start + self.n

    def _store(self, k, v):
        count = k.shape[-2]
        pair = (k, v)
        if self.anchor is None:
            self.anchor = tuple(self._alloc(x, self.cfg.anchor) for x in pair)
            self.tail = tuple(self._alloc(x, self.capacity) for x in pair)
        take = min(count, max(0, self.cfg.anchor - self.length))
        if take:
            for x, buf in zip(pair, self.anchor, strict=True):
                buf[..., self.length : self.length + take, :] = x[..., :take, :]
        if count > take:
            if not self.merge and count == 1:
                slot = (self.first + self.n) % self.window
                for x, buf in zip(pair, self.tail, strict=True):
                    buf[..., slot : slot + 1, :] = x
                if self.n == self.window:
                    self.first = (self.first + 1) % self.window
                else:
                    self.n += 1
            elif self.n + count - take < self.capacity or (
                not self.merge and self.n + count - take == self.capacity and not self.first
            ):
                for x, buf in zip(pair, self.tail, strict=True):
                    buf[..., self.n : self.n + count - take, :] = x[..., take:, :]
                self.n += count - take
            else:
                remaining = [
                    self._join([self._ordered(buf), x[..., take:, :]]) for buf, x in zip(self.tail, pair, strict=True)
                ]
                self.n += count - take
                if self.merge:
                    while self.n >= self.capacity:
                        self._flush(*[x[..., : self.cfg.bridge, :] for x in remaining], self.length + count - self.n)
                        remaining = [x[..., self.cfg.bridge :, :] for x in remaining]
                        self.n -= self.cfg.bridge
                    self.tape = None
                else:
                    self.n = self.window
                self.first = 0
                for x, buf in zip(remaining, self.tail, strict=True):
                    buf[..., : self.n, :] = x[..., -self.n :, :]
        self.length += count
        if self.length == self.trained:
            self.tape = None

    def _prepare_tape(self, k, v):
        if self.first:
            self.tail = tuple(self._ordered(x) for x in self.tail)
            self.first = 0
        keys, values, cursor = self._prefix(self.length >= self.trained)
        size = self.cfg.anchor + self.capacity + (self.cfg.gist if self.merge else 0)
        if self.decode_limit is not None:
            size = min(size, sum(key.shape[-2] for key in keys) + (self.decode_limit - self.length))
        kr, vs = self._alloc(k, size), self._alloc(v, size)
        n = 0
        for key, value in zip(keys, values, strict=True):
            end = n + key.shape[-2]
            kr[..., n:end, :], vs[..., n:end, :] = key, value
            n = end
        self.tape = DecodeTape(kr, vs, self._bias(k, size), n, cursor)

    def update(self, k, v, *, rotated=None):
        """Return rotated keys, values, mask and the query offset for this chunk."""
        t = k.shape[-2]
        if t == 1:
            if self.tape is None:
                self._prepare_tape(k, v)
            tape = self.tape
            cursor = tape.cursor
            slot = tape.length
            if not self.merge and self.n == self.window:
                slot = self.cfg.anchor + self.first
            else:
                tape.length += 1
            if rotated is None or self.offset != cursor:
                rotated = self._rotate(k, cursor)
            tape.k_rot[..., slot : slot + 1, :] = rotated
            tape.v[..., slot : slot + 1, :] = v
            tape.cursor += 1
            read = (
                tape.k_rot[..., : tape.length, :],
                tape.v[..., : tape.length, :],
                tape.bias[..., : tape.length] if self.gist is not None else None,
            )
            self._store(k, v)
            # Rebase a translated stream periodically to keep angles small.
            if not self.merge and self.length > self.trained and not self.first and self.n == self.window:
                self.tape = None
        else:
            self.tape = None
            keys, values, cursor = self._prefix(self.length + t > self.trained)
            keys.append(self._rotate(k, cursor) if rotated is None else rotated)
            values.append(v)
            read = (self._join(keys), self._join(values), self.make_mask(t))
            self._store(k, v)
        return (*read, cursor)
