"""Shared archive layout, retrieval policy and session lifecycle."""

from __future__ import annotations

import math
import time
from array import array
from dataclasses import dataclass

import numpy as np

from .bounded_kv_config import (
    BoundedKVConfig,
    depth_layer_groups,
    format_replay_tokens,
    interleave_rankings,
    orthogonal_rotation_np,
    split_prompt_for_recall,
    split_prompt_for_top_query,
)

BLOCK = 16384


def dimension_selector(mask, concatenate):
    """Use views for contiguous coordinates and join only the runs that are needed."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    runs = [slice(int(a), int(b)) for a, b in edges.reshape(-1, 2)]
    if not runs:
        return lambda x: x[..., :0]
    if len(runs) == 1:
        return lambda x: x[..., runs[0]]
    return lambda x: concatenate([x[..., run] for run in runs], -1)


def residual_layers(n):
    return min(2, n - 1), n // 2


def bos_token(tokenizer, config):
    bos = getattr(tokenizer, "bos_token_id", None)
    return getattr(config, "bos_token_id", None) if bos is None else bos


def query_input(tokenizer, ids, config):
    bos = bos_token(tokenizer, config)
    if bos is None:
        return ids, 0
    return (ids if ids[0] == bos else [bos, *ids]), 1


@dataclass(frozen=True)
class Projection:
    layer: int
    mean: object
    matrix: object


def _orthonormal(x):
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    if not len(s):
        return u
    return u[:, s > max(1.0, float(s[0])) * max(x.shape) * np.finfo(x.dtype).eps]


def _remove_basis(v, basis):
    return v - (v @ basis) @ basis.T


class Complements:
    """Track the directions left after removing the query and selected blocks at each tap."""

    def __init__(self, centers, query):
        self.topic, self.values, self.chosen = [], [], []
        for blocks, q in zip(centers, query, strict=True):
            basis = _orthonormal(np.asarray(q, np.float32).T)
            v = _remove_basis(np.asarray(blocks, np.float32), basis)
            norm = np.linalg.norm(v, axis=(-2, -1), keepdims=True)
            self.topic.append(basis)
            self.values.append(np.divide(v, norm, out=np.zeros_like(v), where=norm > 1e-5))
            self.chosen.append(np.empty((v.shape[-1], 0), np.float32))

    def novelty(self):
        return np.sqrt(sum(np.square(v).sum((-2, -1)) for v in self.values) / len(self.values))

    def add(self, b):
        for i, v in enumerate(self.values):
            old = self.chosen[i]
            basis = np.concatenate([self.topic[i], old], axis=1)
            new = _orthonormal(_remove_basis(v[b], basis).T)
            self.chosen[i] = np.concatenate([old, new], axis=1)
            self.values[i] = _remove_basis(_remove_basis(v, new), new)


def gate_pool(rank, gate="relative", minimum=5):
    rank = np.asarray(rank)
    order = np.argsort(-rank, kind="stable")
    if gate == "relative":
        eligible = (rank > 0) & (rank >= 0.20 * rank.max(initial=0))
    elif gate == "top12":
        eligible = np.zeros(len(rank), bool)
        eligible[order[:12]] = True
    else:
        raise ValueError(f"Unknown relevance gate {gate}")
    eligible[order[:minimum]] = True
    return eligible


def _best(gain, rank, mask):
    best = mask & (gain == gain[mask].max())
    return int(np.argmax(np.where(best, rank, -np.inf)))


def _coverage(p, w, rank, chosen):
    if not chosen:
        return rank
    p = p.reshape(-1, len(rank))
    return (w.reshape(-1) * (1 - p[:, chosen]).prod(-1)) @ p


def select_diverse_blocks(block_p, block_w, block_rank, centers, query, *, count=4, gate="relative") -> list[int]:
    """Greedily cover query demands using the unrepresented part of each block."""
    mask = gate_pool(block_rank, gate, count + 1)
    space = Complements(centers, query)
    chosen = []
    for _ in range(min(count, len(block_rank))):
        gain = _coverage(block_p, block_w, block_rank, chosen) * space.novelty()
        b = _best(gain, block_rank, mask)
        chosen.append(b)
        mask[b] = False
        space.add(b)
    return chosen


def select_diverse_spans(
    span_scores_np, block_p, block_w, block_rank, centers, query, *, span_size, block_size, count, eligible
) -> list[int]:
    """Prefer new evidence, retaining a relevance floor for further hits in the same block."""
    scores = np.asarray(span_scores_np)
    mask = np.asarray(eligible, bool).copy()
    parent = np.arange(len(scores)) // (block_size // span_size)
    space = Complements(centers, query)
    visits = np.zeros(len(block_rank), int)
    chosen, seen = [], []
    for _ in range(min(count, int(mask.sum()))):
        relevance = _coverage(block_p, block_w, block_rank, seen)
        remaining = np.divide(
            relevance, block_rank, out=np.ones_like(relevance, dtype=np.float32), where=block_rank > 0
        )
        # A duplicate retains some weight. Weak distractors cannot force a block quota.
        weight = np.maximum(0.20, space.novelty() * np.sqrt(remaining))
        if (mask & (visits[parent] == 0)).any():
            weight = weight / np.sqrt(1 + visits)
        i = _best(scores * weight[parent], scores, mask)
        b = int(parent[i])
        if not visits[b]:
            space.add(b)
            seen.append(b)
        visits[b] += 1
        chosen.append(i)
        mask[i] = False
    return chosen


def _block_demand(maxima, eligible, spans_per_block, tau):
    """Pool token matches before normalizing. Short final blocks have no padded votes."""
    x = np.where(eligible, maxima, -np.inf)
    x = np.pad(x, ((0, 0), (0, -x.shape[1] % spans_per_block)), constant_values=-np.inf)
    x = x.reshape(len(x), -1, spans_per_block).max(-1)
    valid = np.isfinite(x[0])
    p = np.zeros_like(x)
    x = x[:, valid]
    if x.shape[1] == 0:
        return p, np.zeros(len(p), np.float32), np.zeros(p.shape[1], np.float32)
    center = x - x.mean(-1, keepdims=True)
    logits = tau * center / (np.sqrt(np.square(center).mean(-1, keepdims=True)) + 1e-6)
    logits -= logits.max(-1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    p[:, valid] = np.exp(logp)
    w = np.maximum((p[:, valid] * (logp + math.log(x.shape[1]))).sum(-1), 0)
    w[x.max(-1) == x.min(-1)] = 0
    return p, w, w @ p


class _SpanIndex:
    """Backend primitives keep token-sized matrices on the device."""

    def _pool(self, sim, size, *, skip=0, offset=0):
        n = sim.shape[-1]
        end = -(offset + n) % size
        if skip or end or offset:
            sim = self._pad(sim[..., skip:], offset + min(skip, n), end, -math.inf)
        return self._max(sim.reshape(-1, (offset + n + end) // size, size), -1)

    def _scores(self, maxima, eligible):
        # A very short span can consist entirely of masked opening positions.
        mask = self._array(eligible, maxima) & (maxima[0] > -math.inf)
        scores = self._span_scores(self._float(maxima), mask, self.cfg.tau)
        return self._where(mask, scores, 0)


class BinaryIndex(_SpanIndex):
    """Keep completed pages immutable. Only the current page grows during archiving."""

    def __init__(self, cfg=None, projections=None, *, taps=(0, 1), document_start=0):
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
        self.sink_skip = 0 if document_start else self.cfg.sink_skip
        if self.cfg.diverse_blocks:
            self._centers = []
            self._partial = self._partial_centers = None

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
        centers = 0
        if self.cfg.diverse_blocks:
            centers = sum(x.nbytes for x in self._centers)
            if self._partial_centers is not None:
                centers += self._partial_centers.nbytes
        return {
            "binary_index_bytes": sum(x.nbytes for page in self._pages for x in page),
            "diverse_centroid_bytes": centers,
            "cold_token_bytes": self.cold_ids.nbytes,
            "projection_bytes": sum(p.mean.nbytes + p.matrix.nbytes for p in self.projections or ()),
        }

    def _encode(self, residuals):
        if self.cfg.diverse_blocks:
            dense = self._stack([p(h) for p, h in zip(self.projections, residuals, strict=True)])
            codes = tuple(self._pack_signs(x) for x in dense)
            self._append_centers(dense)
        else:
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

    def _append_centers(self, dense):
        size = self.cfg.block_size
        self._partial_centers = None
        # Give complete and partial chunks the same precision, independent of their boundaries.
        dense = self._half(dense)
        if self._partial is not None:
            dense = self._cat([self._partial, dense], 1)
        while dense.shape[1] >= size:
            self._centers.append(self._fit_centers(dense[:, :size], len(self._centers)))
            dense = dense[:, size:]
        self._partial = self._buffer(dense) if dense.shape[1] else None

    def _fit_centers(self, dense, block):
        skip = self.sink_skip if block == 0 else 0
        return self._numpy(self._fit_block_centroids(dense, self.cfg.block_centroids, skip))

    @property
    def centers(self):
        """The unfinished block stays extendible. Completed blocks are never refit."""
        if self.cfg.diverse_blocks:
            blocks = self._centers
            if self._partial is not None:
                if self._partial_centers is None:
                    self._partial_centers = self._fit_centers(self._partial, len(blocks))
                blocks = [*blocks, self._partial_centers]
        else:
            # Explicit block retrieval also works on a plain binary archive.
            codes = self.codes
            blocks = []
            for start in range(0, len(self._ids), self.cfg.block_size):
                part = slice(start, start + self.cfg.block_size)
                dense = self._stack([self._dense(x[part]) for x in codes])
                blocks.append(self._fit_centers(dense, len(blocks)))
        return np.stack(blocks, axis=1)

    def demand(self, queries, eligible):
        maxima = self._cat([self._maxima(q, i, self.sink_skip) for i, q in enumerate(queries)])
        scores = self._scores(maxima, eligible)
        self._realize(maxima, scores)
        block = _block_demand(
            self._numpy(self._float(maxima)), eligible, self.cfg.block_size // self.span_size, self.cfg.tau
        )
        query = tuple(self._numpy(self._dense(q)) for q in queries)
        return block, self._numpy(scores), query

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

    def chain(self, queries, exact_recent_len=0, *, rank=None):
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
            winners = (rank or self._rank)(queries, eligible, min(count, int(eligible.sum())))
            hops.append(winners)
            eligible[winners] = False
        return hops

    def retrieve(self, queries, exact_recent_len=0):
        return sorted(i for hop in self.chain(queries, exact_recent_len) for i in hop)


def _heads(xs, i):
    """Index a mapping or stack of (heads, tokens, coordinates) tensors."""
    return xs if getattr(xs, "ndim", None) == 3 else xs[i]


class NoPEKeyIndex(_SpanIndex):
    """Causally centered, rotated key pages, one payload per distinct key owner."""

    def __init__(self, cfg, owners=(0,), *, document_start=0):
        if not cfg.qk_bits:
            raise ValueError("The key index requires one or two bits")
        self.cfg = cfg
        self.groups = depth_layer_groups(owners, cfg.qk_depth)
        self.sink_skip = 0 if document_start else cfg.sink_skip
        self.page_size = max(1, 4096 // cfg.span_size) * cfg.span_size
        self.means, self.rotations = {}, {}
        self._pages = {owner: [] for owner in self.groups}
        self._pending = {owner: [] for owner in self.groups}
        self._buffered = 0

    def append(self, keys):
        keys = {i: _heads(keys, i) for i in self.groups}
        length = next(iter(keys.values())).shape[-2]
        if not self.means:
            n = min(length, self.cfg.calibration_tokens - self._buffered)
            for i, k in keys.items():
                self._pending[i].append(self._buffer(k[:, :n]))
            self._buffered += n
            if self._buffered < self.cfg.calibration_tokens:
                return
            self.finalize_calibration()
            keys = {i: k[:, n:] for i, k in keys.items()}
            length -= n
        if length:
            for i, k in keys.items():
                self._encode(i, k)

    def finalize_calibration(self):
        if not self._buffered:
            return
        for i, chunks in self._pending.items():
            k = self._cat(chunks, 1)
            heads, n, d = k.shape
            valid = self._float(k[:, self.sink_skip :])
            self.means[i] = valid.sum(1)[:, None] / max(1, n - self.sink_skip)
            matrix = np.stack([orthogonal_rotation_np(d, 1000 * i + h) for h in range(heads)])
            self.rotations[i] = self._array(matrix, k)
            self._encode(i, k)
        self._pending.clear()
        self._buffered = 0

    def _encode(self, owner, keys):
        x = self._rotate(self._float(keys) - self.means[owner], self.rotations[owner])
        codes, scales = self._quantize(x, self.cfg.qk_bits)
        pages = self._pages[owner]
        start = 0
        while start < keys.shape[1]:
            tail = pages.pop() if pages and pages[-1][0].shape[1] < self.page_size else None
            end = min(keys.shape[1], start + self.page_size - (tail[0].shape[1] if tail else 0))
            page = (codes[:, start:end], scales[:, start:end])
            if tail:
                page = tuple(self._cat([a, b], 1) for a, b in zip(tail, page, strict=True))
            self._schedule(*page)
            pages.append(page)
            start = end

    def memory_bytes(self):
        return {"qk_index_bytes": sum(x.nbytes for pages in self._pages.values() for page in pages for x in page)}

    def _span_maxima(self, query_nope_heads):
        self.finalize_calibration()
        rows = []
        for owner, layers in self.groups.items():
            g, d, _ = self.rotations[owner].shape
            # Group all query layers sharing this owner into a single matmul per page.
            q = self._cat([_heads(query_nope_heads, i).reshape(g, -1, d) for i in layers], 1)
            q = self._half(self._rotate(q, self.rotations[owner]))
            reduced = []
            for j, (codes, scales) in enumerate(self._pages[owner]):
                k = self._unpack(codes, scales, self.cfg.qk_bits, d)
                sim = q @ k.swapaxes(-1, -2)
                skip = max(0, self.sink_skip - j * self.page_size)
                maxima = self._pool(sim, self.cfg.span_size, skip=skip)
                self._schedule(maxima)
                reduced.append(maxima)
            rows.append(self._cat(reduced, -1))
        return self._cat(rows)

    def score_spans(self, query_nope_heads, eligible, *, block_size=None):
        maxima = self._span_maxima(query_nope_heads)
        if block_size:
            maxima = self._pool(maxima, block_size // self.cfg.span_size)
        return self._scores(maxima, eligible)

    def demand(self, query_nope_heads, eligible):
        maxima = self._span_maxima(query_nope_heads)
        scores = self._numpy(self._scores(maxima, eligible))
        blocks = _block_demand(
            self._numpy(maxima), eligible, self.cfg.block_size // self.cfg.span_size, self.cfg.tau
        )
        return blocks, scores


class ReverseAnchorIndex(_SpanIndex):
    """Reduce document queries against fixed opening keys during the original prefill."""

    def __init__(self, cfg, owners=(0,), *, scales=None):
        self.cfg = cfg
        self.groups = depth_layer_groups(owners, cfg.qk_depth)
        self.scales = scales if scales is not None else [1.0] * len(owners)
        self.anchors = {}
        self._pages = []
        self._partial = None
        self.length = 0

    def set_anchors(self, keys, *, query_prefix_skip=0):
        skip = max(self.cfg.sink_skip, query_prefix_skip)
        for i in self.groups:
            k = _heads(keys, i)
            if k.shape[1] > skip and k.shape[-1]:
                self.anchors[i] = self._buffer(k[:, skip:])

    def append(self, query_nope_heads):
        if not self.anchors:
            return
        size = self.cfg.span_size
        offset = self.length % size
        rows = []
        for owner, k in self.anchors.items():
            g, _, d = k.shape
            for i in self.groups[owner]:
                q = _heads(query_nope_heads, i)
                h, t, _ = q.shape
                dots = self._half(q).reshape(g, -1, d) @ k.swapaxes(-1, -2)
                maxima = self._pool(dots.reshape(h, t, -1).swapaxes(-1, -2), size, offset=offset)
                rows.append(self._half(self._float(maxima) * self.scales[i]))
        page = self._cat(rows)
        if self._partial is not None:
            merged = self._maximum(self._partial, page[:, :1])
            page = self._cat([merged, page[:, 1:]], 1)
        self._schedule(page)
        self.length += t
        # Never recopy completed spans when the next chunk starts mid-span.
        self._partial = page[:, -1:] if self.length % size else None
        full = (offset + t) // size
        if full:
            self._pages.append(page[:, :full])

    def _maxima(self):
        return self._pages if self._partial is None else [*self._pages, self._partial]

    def score_spans(self, eligible):
        if self.length:
            return self._scores(self._cat(self._maxima(), 1), eligible)
        return None

    def memory_bytes(self):
        return {"reverse_anchor_bytes": sum(x.nbytes for x in (*self.anchors.values(), *self._maxima()))}


class _Observation:
    """Map physical layer indices to global query slots and distinct key slots."""

    def __init__(self, layout, groups, concatenate, *, queries, keys):
        self._queries, self._keys = {}, {}
        self._cat = concatenate
        self.select = {}
        needed = set(groups) if keys else set()
        for i, (layer, owner, select, _) in enumerate(layout):
            take_query = queries and i in groups.get(owner, ())
            # The first occurrence owns the keys even when only a later layer queries them.
            if take_query or owner in needed:
                self.select[layer] = (i if take_query else None, owner if owner in needed else None, select)
                needed.discard(owner)

    def __call__(self, layer, q, k=None):
        if layer in self.select:
            i, owner, select = self.select[layer]
            if i is not None:
                self._queries.setdefault(i, []).append(select(q[0]))
            if owner is not None:
                self._keys.setdefault(owner, []).append(select(k[0]))

    def _join(self, parts):
        # A native cache can split a prefill chunk at internal flush boundaries.
        return {i: xs[0] if len(xs) == 1 else self._cat(xs, 1) for i, xs in parts.items()}

    @property
    def q(self):
        return self._join(self._queries)

    @property
    def k(self):
        return self._join(self._keys)


class RecallSession:
    """Archive only the reusable body. Replay and generation belong to a private branch."""

    def reset(self, *, opening=(), query_prefix_skip=0):
        self.cache = self._fresh_cache()
        self.archived_ids = []
        self.opening = list(opening)
        self.query_prefix_skip = query_prefix_skip
        self._opening_query = None
        self.index = self._binary_class(self.cfg, self.projections, taps=self.taps, document_start=len(opening))
        self.qk_index = self.reverse_index = None
        if self.cfg.qk_bits or opening:
            self.layout = self._layout()
            owners = [owner for _, owner, _, _ in self.layout]
            if owners and self.cfg.qk_bits:
                self.qk_index = self._key_class(self.cfg, owners, document_start=len(opening))
            if owners and len(opening) > max(self.cfg.sink_skip, query_prefix_skip):
                self.reverse_index = self._reverse_class(
                    self.cfg, owners, scales=[scale for _, _, _, scale in self.layout]
                )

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

    def _observe(self, *, queries, keys):
        index = self.qk_index or self.reverse_index
        if index is not None and (queries or keys):
            return _Observation(self.layout, index.groups, self.index._cat, queries=queries, keys=keys)

    def _query(self, ids):
        obs = self._observe(queries=self.qk_index is not None, keys=False)
        hidden = self._query_hidden(ids, obs)
        if obs is None:
            return hidden, None
        skip = int(self._bos is not None)
        return hidden, {i: q[:, skip:] for i, q in obs.q.items()}

    def _prefill_opening(self, chunk_size):
        hidden, queries, keys = [], {}, {}
        for part in self._archive_chunks(self.opening, chunk_size):
            obs = self._observe(queries=self.qk_index is not None, keys=self.reverse_index is not None)
            hidden.append(self._archive_step(part, obs))
            if obs is not None:
                for target, values in ((queries, obs.q), (keys, obs.k)):
                    for i, x in values.items():
                        target.setdefault(i, []).append(x)
            self.archived_ids.extend(part)
        cat = self.index._cat
        skip = self.query_prefix_skip
        if self.reverse_index is not None:
            self.reverse_index.set_anchors({i: cat(xs, 1) for i, xs in keys.items()}, query_prefix_skip=skip)
        self._opening_query = (
            tuple(cat(list(xs))[skip:] for xs in zip(*hidden, strict=True)),
            {i: cat(xs, 1)[:, skip:] for i, xs in queries.items()},
        )

    def _archive_chunks(self, ids, size):
        return self._chunks(ids, size, len(self.archived_ids), self._field(self.cache))

    def archive(self, token_ids, chunk_size=512):
        for part in self._archive_chunks(token_ids, chunk_size):
            obs = self._observe(queries=self.reverse_index is not None, keys=self.qk_index is not None)
            residuals = self._archive_step(part, obs)
            self.index.append(part, residuals)
            if self.qk_index is not None:
                self.qk_index.append(obs.k)
            if self.reverse_index is not None:
                self.reverse_index.append(obs.q)
            self.archived_ids.extend(part)

    def _finalize(self):
        self.index.finalize_calibration()
        if self.qk_index is not None:
            self.qk_index.finalize_calibration()

    def _retrieve(self, dense, heads):
        recent = self._field(self.cache).n
        if not self.cfg.diverse_blocks and self.qk_index is None and self.reverse_index is None:
            return self.index.retrieve(dense, exact_recent_len=recent)

        def order(scores, mask, count):
            values = self.index._numpy(scores)
            return np.argsort(np.where(mask, -values, np.inf), kind="stable")[:count]

        def rank(queries, eligible, count):
            rankings = []
            if self.reverse_index is not None:
                rankings.append(order(self.reverse_index.score_spans(eligible), eligible, count))
            if self.cfg.diverse_blocks:
                demand, scores, query = self.index.demand(queries, eligible)
                rankings.append(
                    select_diverse_spans(
                        scores,
                        *demand,
                        self.index.centers,
                        query,
                        span_size=self.cfg.span_size,
                        block_size=self.cfg.block_size,
                        count=count,
                        eligible=eligible,
                    )
                )
            else:
                rankings.append(self.index._rank(queries, eligible, count))
            if self.qk_index is not None:
                if self.cfg.diverse_blocks:
                    qk_demand, qk_scores = self.qk_index.demand(heads, eligible)
                    rankings.append(
                        select_diverse_spans(
                            qk_scores,
                            *qk_demand,
                            self.index.centers,
                            query,
                            span_size=self.cfg.span_size,
                            block_size=self.cfg.block_size,
                            count=count,
                            eligible=eligible,
                        )
                    )
                else:
                    rankings.append(order(self.qk_index.score_spans(heads, eligible), eligible, count))
            return interleave_rankings(*rankings, limit=count)

        hops = self.index.chain(dense, exact_recent_len=recent, rank=rank)
        return sorted(i for hop in hops for i in hop)

    def _feedback(self, ids, summary, previous):
        prefix = int(ids[0] == self._bos)
        h = self._query_hidden(ids[:prefix] + summary + ids[prefix:])
        raw, dense = [], []
        for x, old, p in zip(h, previous, self.index.projections, strict=True):
            x = self.index._float(x[-len(old) :])
            direction = self.index._normalize((x - self.index._float(old)) @ p.matrix)
            raw.append(x)
            dense.append(self.index._cat([p(x), direction]))
        return raw, dense

    def retrieve_blocks(self, query_ids, *, count=4, feedback=False) -> list[tuple[int, int]]:
        """Return ranked half-open intervals relative to the archived document."""
        ids = list(query_ids)
        if not ids or ids == [self._bos] or not self.index.spans or count <= 0:
            return []
        self._finalize()
        size, span = self.cfg.block_size, self.cfg.span_size
        n = len(self.index.cold_ids)
        nblocks = math.ceil(n / size)
        count = min(count, nblocks)
        previous, heads = self._query(ids)
        dense = self.index.project(previous)
        centers = self.index.centers
        eligible = np.ones(self.index.spans, bool)
        demand, scores, query = self.index.demand(dense, eligible)
        qk_order = []
        if self.qk_index is not None:
            other = self.qk_index.score_spans(heads, np.ones(nblocks, bool), block_size=size)
            qk_order = np.argsort(-self.index._numpy(other), kind="stable").tolist()
        if not feedback:
            order = select_diverse_blocks(*demand, centers, query, count=count)
            chosen = interleave_rankings(order, qk_order, limit=count)
        else:
            mask = gate_pool(demand[2], minimum=count + 1)
            chosen, summary = [], []
            for step in range(count):
                if step:
                    previous, dense = self._feedback(ids, summary, previous)
                    demand, scores, query = self.index.demand(dense, eligible)
                if step % 2 and qk_order:
                    b = next(i for i in qk_order if i not in chosen)
                else:
                    space = Complements(centers, query)
                    for i in chosen:
                        space.add(i)
                    gain = _coverage(*demand, chosen) * space.novelty()
                    b = _best(gain, demand[2], mask)
                chosen.append(b)
                mask[b] = False
                start = b * (size // span)
                best = start + int(scores[start : start + size // span].argmax())
                summary.extend(self.index.cold_ids[best * span : (best + 1) * span].tolist())
        return [(b * size, min(n, (b + 1) * size)) for b in chosen]

    def _prepare(
        self,
        ids,
        stats,
        explicit_query_start: int | None = None,
        prefill_chunk=None,
        max_tokens=0,
        explicit_query_end: int | None = None,
        query_prefix_skip=0,
    ):
        start = time.perf_counter()
        cfg = self.cfg
        if explicit_query_start is not None and explicit_query_end is not None:
            raise ValueError("Specify only one of explicit_query_start and explicit_query_end")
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
            qk_index_bytes=0,
            reverse_anchor_bytes=0,
            diverse_centroid_bytes=0,
            cold_token_bytes=0,
            prompt_cached_tokens=0,
        )
        opening = []
        if explicit_query_end is not None:
            if not cfg.enable_recall:
                raise ValueError("An opening question requires a recall mode")
            opening, body, suffix = split_prompt_for_top_query(ids, self.tokenizer, anchor_end=explicit_query_end)
            query_prefix_skip = max(query_prefix_skip, int(opening[0] == self._bos))
            query = opening[query_prefix_skip:]
        elif cfg.enable_recall:
            body, query, suffix = split_prompt_for_recall(
                ids, self.tokenizer, explicit_query_start=explicit_query_start, tail_tokens=cfg.query_tail_tokens
            )
        if not cfg.enable_recall or len(body) <= cfg.exact_recall_threshold or not query or query == [self._bos]:
            branch = self._fresh_cache()
            prompt = ids
            position = 0
        else:
            prefix = opening + body if opening else body
            if (
                opening != self.opening
                or query_prefix_skip != self.query_prefix_skip
                or not self.can_reuse_prefix(prefix)
            ):
                self.reset(opening=opening, query_prefix_skip=query_prefix_skip)
            reused = len(self.archived_ids)
            fitted = self.index.zca_fit_ms
            try:
                if opening and not reused:
                    self._prefill_opening(prefill_chunk)
                self.archive(prefix[len(self.archived_ids) :], chunk_size=prefill_chunk)
                self._finalize()
            except Exception:
                # A failed layer can leave only part of the prefix advanced.
                self.reset()
                raise
            self._sync()
            search = time.perf_counter()
            hidden, heads = self._opening_query if opening else self._query(query)
            dense = self.index.project(hidden)
            self._sync(*dense)
            scan = time.perf_counter()
            spans = self._retrieve(dense, heads)
            end = time.perf_counter()
            newline = self.tokenizer.encode("\n", add_special_tokens=False)
            replay = format_replay_tokens(self.index.cold_ids, cfg.span_size, spans, newline)
            prompt = (list(newline) if opening else []) + replay + query + suffix
            memory = self.index.memory_bytes()
            for index in (self.qk_index, self.reverse_index):
                if index is not None:
                    stats.update(index.memory_bytes())
            stats["diverse_centroid_bytes"] = memory["diverse_centroid_bytes"]
            stats.update(
                recall_triggered=True,
                recall_spans=spans,
                recall_tokens=len(replay),
                search_ms=1000 * (end - search),
                scan_ms=1000 * (end - scan),
                zca_fit_ms=self.index.zca_fit_ms - fitted,
                prompt_cached_tokens=reused,
                index_bytes=memory["binary_index_bytes"]
                + stats["qk_index_bytes"]
                + stats["reverse_anchor_bytes"]
                + stats["diverse_centroid_bytes"],
                cold_token_bytes=memory["cold_token_bytes"],
            )
            branch = self._fork()
            position = len(prefix)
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
