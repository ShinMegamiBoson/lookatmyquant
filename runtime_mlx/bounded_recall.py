"""Bounded attention and two-scale residual recall for Apple Silicon."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import replace

import mlx.core as mx
import numpy as np
from mlx import nn

from ._bounded_common import (
    BinaryIndex,
    BoundedField,
    Centroids,
    CompactNoPEKeyIndex,
    DeviceVotes,
    NoPEKeyIndex,
    RecallSession,
    ReverseAnchorIndex,
    bos_token,
    dimension_selector,
    fork_native_layer,
    pq_schedule,
    query_input,
    residual_layers,
)
from ._bounded_common import (
    Projection as BaseProjection,
)
from .bounded_kv_config import (
    LEVELS_2BIT,
    RHT_C1,
    RHT_C2,
    THRESHOLD_2BIT,
    double_hadamard_basis_np,
    resolve_base_kind,
)


def nope_mask_for_rope(rope, head_dim):
    """Coordinates unaffected by position, including infinite-period rotary pairs."""
    d = rope.dims
    if not 0 <= d <= head_dim or d % 2:
        raise ValueError("Invalid rotary dimension")
    mask = np.arange(head_dim) >= d
    freqs = getattr(rope, "_freqs", None)
    if freqs is not None:
        frozen = ~np.isfinite(np.asarray(freqs).reshape(-1))
        if len(frozen) != d // 2:
            raise ValueError("Expected one period per rotary pair")
        mask[:d] = np.repeat(frozen, 2) if rope.traditional else np.tile(frozen, 2)
    return mask


def _select_dims(mask):
    return dimension_selector(mask, mx.concatenate)


def _normalize(x):
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Projection(BaseProjection):
    def __call__(self, h):
        return _normalize(self.whiten(h.astype(mx.float32)))


def fit_projection(x, *, layer=0, bits=128, ridge=0.01, seed=42):
    """Fit on the smaller of the sample Gram matrix and feature covariance."""
    # Some GPU matmuls round float32 operands internally. Evaluate the whole
    # one-time solve on the CPU to keep the ridge correction in float32.
    with mx.stream(mx.cpu):
        return _fit(x, layer, bits, ridge, seed)


def _fit(x, layer, bits, ridge, seed):
    x = (x[1:] if len(x) > 2 else x).astype(mx.float32)
    n, d = x.shape
    mean = x.mean(0)
    h = mx.array(double_hadamard_basis_np(d, bits, seed))
    if n < 32:
        return Projection(layer, mean, h)
    x = x - mean
    cov = (x @ x.T if n < d else x.T @ x) / (n - 1)
    lam = mx.maximum(ridge * mx.diag(cov).sum() / d, 1e-12)
    vals, u = mx.linalg.eigh(cov, stream=mx.cpu)
    vals = mx.maximum(vals, 0)
    scale = mx.rsqrt(vals + lam)
    if n < d:
        base = mx.rsqrt(lam)
        coeff = mx.where(vals > 1e-8, (scale - base) / mx.maximum((n - 1) * vals, 1e-12), 0)
        matrix = base * h + x.T @ (u @ (coeff[:, None] * (u.T @ (x @ h))))
    else:
        matrix = u @ (scale[:, None] * (u.T @ h))
    return Projection(layer, mean, matrix)


def pack_signs(x):
    bits = (x >= 0).astype(mx.uint8).reshape(*x.shape[:-1], -1, 8)
    return (bits << mx.arange(8, dtype=mx.uint8)).sum(-1).astype(mx.uint8)


def unpack_signs(x):
    bits = (x[..., None] >> mx.arange(8, dtype=mx.uint8)) & 1
    return bits.reshape(*x.shape[:-1], -1).astype(mx.float32) * 2 - 1


def span_scores(maxima, eligible, tau=2.5):
    count = eligible.astype(mx.float32).sum()
    mean = mx.where(eligible, maxima, 0).sum(-1, keepdims=True) / count
    center = mx.where(eligible, maxima - mean, 0)
    std = mx.sqrt(mx.square(center).sum(-1, keepdims=True) / count)
    logits = mx.where(eligible, tau * (center / (std + 1e-6)), -mx.inf)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    p = mx.exp(logp)
    weight = mx.maximum((p * (mx.where(eligible, logp, 0) + mx.log(count))).sum(-1), 0)
    return (p * weight[:, None]).sum(0)


class _MLXOps(DeviceVotes):
    _int32 = mx.int32
    _float32 = mx.float32
    _sqrt = staticmethod(mx.sqrt)
    _round = staticmethod(mx.round)
    _clip = staticmethod(mx.clip)
    _cat = staticmethod(mx.concatenate)
    _stack = staticmethod(mx.stack)
    _max = staticmethod(mx.max)
    _maximum = staticmethod(mx.maximum)
    _where = staticmethod(mx.where)
    _realize = staticmethod(mx.eval)
    _schedule = staticmethod(mx.async_eval)
    _span_scores = staticmethod(span_scores)
    _numpy = staticmethod(np.asarray)

    @staticmethod
    def _array(x, like):
        return x if isinstance(x, mx.array) else mx.array(x)

    @staticmethod
    def _half(x):
        return x.astype(mx.float16)

    @staticmethod
    def _float(x):
        return x.astype(mx.float32)

    @staticmethod
    def _top_indices(scores, count):
        return mx.sort(mx.argpartition(-scores, count - 1)[:count]).astype(mx.int32)

    @staticmethod
    def _center_votes(maxima, active):
        x = mx.take(maxima, active, axis=1).astype(mx.float32)
        mid = (len(active) - 1) // 2
        d = x - mx.sort(x, axis=-1)[:, mid : mid + 1]
        mad = mx.sort(mx.abs(d), axis=-1)[:, mid : mid + 1]
        flat = (x.max(-1) - x.min(-1) <= 1e-6)[:, None]
        # Release the sort workspace before building the softmax graph.
        mx.eval(d, mad, flat)
        return d, mad, flat

    @staticmethod
    def _pad(x, left, right, value):
        return mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(left, right)], constant_values=value)

    @staticmethod
    def _buffer(x):
        out = mx.contiguous(x.astype(mx.float16))
        mx.eval(out)
        return out

    @staticmethod
    def _rotate(x, matrix):
        # Preserve quantization decisions on devices with reduced-precision products.
        hi = matrix.astype(mx.float16).astype(mx.float32)
        main = x.astype(mx.float16).astype(mx.float32)
        out = mx.addmm(main @ hi, main, matrix - hi)
        if x.dtype == mx.float16:
            return out
        return mx.addmm(out, x.astype(mx.float32) - main, matrix)


class NoPEKeyIndexMLX(_MLXOps, NoPEKeyIndex):
    def _quantize(self, x, bits):
        rms = mx.sqrt(mx.square(x).mean(-1, keepdims=True))
        if bits == 1:
            if x.shape[-1] % 8:
                x = self._pad(x, 0, -x.shape[-1] % 8, -1)
            return pack_signs(x), (rms / RHT_C1).astype(mx.float16)
        z = x / mx.maximum(rms, 1e-12)
        symbols = (z >= -THRESHOLD_2BIT).astype(mx.uint8) + (z >= 0) + (z >= THRESHOLD_2BIT)
        if z.shape[-1] % 4:
            symbols = self._pad(symbols, 0, -z.shape[-1] % 4, 0)
        fields = symbols.reshape(*symbols.shape[:-1], -1, 4)
        codes = (fields << mx.arange(0, 8, 2, dtype=mx.uint8)).sum(-1).astype(mx.uint8)
        return codes, (rms / RHT_C2).astype(mx.float16)

    @staticmethod
    def _unpack(codes, scales, bits, d):
        fields = (codes[..., None] >> mx.arange(0, 8, bits, dtype=mx.uint8)) & ((1 << bits) - 1)
        symbols = fields.reshape(*codes.shape[:-1], -1)[..., :d]
        values = mx.array(LEVELS_2BIT, mx.float16)[symbols] if bits == 2 else symbols.astype(mx.float16) * 2 - 1
        return values * scales


def _pq_nearest(points, centers):
    # The point norm is constant across a codebook.
    scores = centers.square().sum(-1)[:, None, :] - 2 * (points @ centers.swapaxes(1, 2))
    return mx.argmin(scores, axis=-1)


def emeans_pq_fit_mlx(x, num_subspaces, num_centroids=256, *, steps=8, seed=42):
    """Fit Euclidean e-means independently in each subspace of a normalized key."""
    m = num_subspaces
    k, batch, rates = pq_schedule(x.shape, m, num_centroids, steps)
    n, d = x.shape[-2], x.shape[-1] // m
    batch_shape = x.shape[:-2]
    x = x.astype(mx.float32).reshape(-1, n, m, d).swapaxes(1, 2).reshape(-1, n, d)
    rng = np.random.default_rng(seed)
    draws = mx.array(rng.random((len(x), k), dtype=np.float32))
    centers = _gather(x, _sample_seeds(x, draws, unit=False))
    mass = mx.full((len(x), k, 1), 1e-10)
    sums = centers * mass

    def assign(points):
        labels = _pq_nearest(points, centers)
        members = (labels[:, None] == mx.arange(k)[:, None]).astype(mx.float32)
        return members.sum(2, True), members @ points

    def revive(centers, dead):
        error = (x - _gather(centers, _pq_nearest(x, centers))).square().sum(-1)
        worst = mx.argsort(-error, axis=1)
        rank = mx.maximum(dead[..., 0].astype(mx.int32).cumsum(1) - 1, 0)
        ids = mx.take_along_axis(worst, rank, axis=1)
        return mx.where(dead, _gather(x, ids), centers)

    for epoch in rates:
        hits = mx.zeros_like(mass)
        order = mx.array(rng.permutation(n).astype(np.int32))
        for step, eta in enumerate(epoch):
            ids = order[step * batch : (step + 1) * batch]
            counts, vectors = assign(x[:, ids])
            hits = hits + counts
            mass = mass + eta * (counts - mass)
            sums = sums + eta * (vectors - sums)
            centers = sums / mx.maximum(mass, 1e-30)
        dead = hits == 0
        centers = revive(centers, dead)
        mass = mx.where(dead, 1, mass)
        sums = mx.where(dead, centers, sums)
        mx.eval(centers, mass, sums)

    # The last epoch replaces moving averages with full-data assignments.
    counts, vectors = assign(x)
    centers = mx.where(counts > 0, vectors / mx.maximum(counts, 1), centers)
    centers = revive(centers, counts == 0)
    if k < num_centroids:
        centers = centers[:, mx.arange(num_centroids) % k]
    return centers.reshape(*batch_shape, m, num_centroids, d)


class CompactNoPEKeyIndexMLX(_MLXOps, CompactNoPEKeyIndex):
    _float16 = mx.float16
    _empty = staticmethod(mx.empty)
    _min = staticmethod(mx.min)
    _minimum = staticmethod(mx.minimum)
    _arange = staticmethod(mx.arange)

    @staticmethod
    def _sample(x):
        x = mx.contiguous(x)
        mx.eval(x)
        return x

    @staticmethod
    def _log_softmax(x):
        return x - mx.logsumexp(x, axis=-1, keepdims=True)

    @staticmethod
    def _repeat_pages(scores, count):
        return mx.repeat(scores, count, axis=1)

    @staticmethod
    def _bound_product(q, endpoints):
        # Some GPUs round float32 operands internally. Keep the query's low bits
        # so the dot product stays admissible even on a single-token page.
        hi = q.astype(mx.float16).astype(mx.float32)
        return mx.addmm(hi @ endpoints, q - hi, endpoints)

    @staticmethod
    def _svd_basis(centered, rank):
        _, _, vt = np.linalg.svd(np.asarray(centered), full_matrices=centered.shape[1] < rank)
        return mx.array(vt[:, :rank].swapaxes(1, 2).copy())

    @staticmethod
    def _fit_books(training, m, k):
        return emeans_pq_fit_mlx(_normalize(training), m, k)

    @staticmethod
    def _outward(x, upper):
        # Step one FP16 value toward the exterior, including signed zero.
        half = x.astype(mx.float16)
        inward = half < x if upper else half > x
        bits = half.view(mx.uint16)
        increase = x > 0 if upper else x < 0
        adjacent = mx.where(increase, bits + 1, bits - 1).view(mx.float16)
        return mx.where(inward, adjacent, half)

    def _allocate(self, size):
        # Both storage tiers use the same unified memory on Apple Silicon.
        shape = (size, self.active_kv_heads)
        codes = mx.empty((*shape, self.pq_subspaces), mx.uint8)
        scales = mx.empty(shape, mx.float16)
        if self.n_tokens:
            codes[: self.n_tokens] = self.codes[: self.n_tokens]
            scales[: self.n_tokens] = self.scales[: self.n_tokens]
        self.codes, self.scales = codes, scales

    def _write_codes(self, low, start, end):
        h, m, k, d = self.codebooks.shape
        norm = mx.linalg.norm(low, axis=-1, keepdims=True)
        unit = low / mx.maximum(norm, 1e-12)
        points = unit.reshape(h, -1, m, d).swapaxes(1, 2).reshape(h * m, -1, d)
        labels = _pq_nearest(points, self.codebooks.reshape(h * m, k, d))
        self.codes[start:end] = labels.reshape(h, m, -1).transpose(2, 0, 1).astype(mx.uint8)
        self.scales[start:end] = norm[..., 0].T.astype(mx.float16)

    def _fetch(self, pages):
        p = self.page_tokens
        ids = mx.minimum((pages[:, None] * p + mx.arange(p)).reshape(-1), self.n_tokens - 1)
        codes, scales = self.codes[ids].swapaxes(0, 1), self.scales[ids].T
        mx.eval(codes, scales)
        return codes, scales

    @staticmethod
    def _lut_maxima(q, books, codes, scales, invalid, page, width):
        h, m, _, d = books.shape
        rows = q.shape[1]
        lut = q.reshape(h, rows, m, d).swapaxes(1, 2) @ books.swapaxes(-1, -2)
        lut = lut.swapaxes(1, 2)
        block = max(1, (1 << 21) // (h * rows * m * page)) * page
        maxima = []
        for start in range(0, len(invalid), block):
            part = slice(start, start + block)
            ids = codes[:, None, part].swapaxes(-1, -2)
            values = mx.take_along_axis(lut, ids, axis=-1)
            scores = values.sum(2) * scales[:, None, part]
            scores = mx.where(invalid[part], -mx.inf, scores)
            pooled = scores.reshape(h * rows, -1, width).max(-1)
            mx.eval(pooled)
            maxima.append(pooled)
        return mx.concatenate(maxima, axis=-1)


class ReverseAnchorIndexMLX(_MLXOps, ReverseAnchorIndex):
    pass


class ResidualBinaryIndexMLX(_MLXOps, BinaryIndex):
    _sync = staticmethod(mx.eval)
    _fit = staticmethod(fit_projection)
    _pack_signs = staticmethod(pack_signs)
    _normalize = staticmethod(_normalize)

    @staticmethod
    def _dense(q):
        return unpack_signs(q) / math.sqrt(q.shape[-1] * 8) if q.dtype == mx.uint8 else q

    @staticmethod
    def _fit_block_centroids(x, cap, sink_skip):
        x = x[:, sink_skip:]
        n = x.shape[1]
        if n <= cap:
            return mx.pad(x.astype(mx.float16), [(0, 0), (0, cap - n), (0, 0)])
        old = None
        batch = min(n, 256)
        decay = math.exp(-1 / math.sqrt(math.ceil(n / batch)))
        for start in range(0, n, batch):
            k = x[None, :, start : start + batch].astype(mx.float32)
            zeros = mx.zeros(k.shape[:-1])
            if old is not None:
                old.mass = old.mass * decay
            old = emeans(old, Centroids(k, zeros[..., None], mx.ones_like(zeros), zeros), cap)
        return old.k[0].astype(mx.float16)

    @staticmethod
    def _pack(proj, x):
        return pack_signs(proj.whiten(x.astype(mx.float32)))

    def _maxima(self, query, i, sink_skip=0):
        binary = query.dtype == mx.uint8
        q = unpack_signs(query) if binary else query.astype(mx.float32)
        divisor = self.cfg.bits if binary else math.sqrt(self.cfg.bits)
        reduced = []
        for j, page in enumerate(self._pages):
            signs = unpack_signs(page[i]).T
            if binary:
                sim = q @ signs
            else:
                # Split the dense operand to retain its low bits on reduced-precision GPUs.
                hi = q.astype(mx.bfloat16).astype(mx.float32)
                sim = hi @ signs + (q - hi) @ signs
            maxima = self._pool(sim / divisor, self.span_size, skip=max(0, sink_skip - j * self.page_size))
            self._schedule(maxima)
            reduced.append(maxima)
        return mx.concatenate(reduced, -1)

    def score_spans(self, queries, eligible):
        return sum(span_scores(self._maxima(q, i), eligible, self.cfg.tau) for i, q in enumerate(queries))

    def _rank(self, queries, eligible, count):
        mask = mx.array(eligible)
        scores = self.score_spans(queries, mask)
        return mx.argsort(mx.where(mask, -scores, mx.inf))[:count].tolist()


def _gather(x, idx):
    return mx.take_along_axis(x, idx[..., None], axis=-2)


def _plusplus(keys, cap):
    unit = _normalize(keys.astype(mx.float32))
    draws = mx.random.uniform(shape=(*keys.shape[:-2], cap), key=mx.random.key(42))
    return _sample_seeds(unit, draws, unit=True)


def _sample_seeds(points, draws, *, unit):
    free = mx.ones(points.shape[:-1], dtype=mx.bool_)
    dist = mx.full(free.shape, 4.0, dtype=mx.float32)
    seeds = []
    for step in range(draws.shape[-1]):
        weights = mx.where(dist.max(-1, keepdims=True) > 0, dist, free.astype(mx.float32))
        cdf = mx.cumsum(weights, axis=-1)
        top = cdf[..., -1:]
        threshold = mx.minimum(draws[..., step : step + 1] * top, (top.view(mx.uint32) - 1).view(mx.float32))
        idx = (cdf <= threshold).sum(-1, keepdims=True)
        seeds.append(idx)
        free = mx.put_along_axis(free, idx, mx.array(False), -1)
        error = mx.square(points - _gather(points, idx)).sum(-1)
        dist = mx.where(free, mx.minimum(dist, error) if unit or step else error, 0)
        if step % 32 == 31:
            mx.eval(dist, free, seeds[-32:])
    return mx.concatenate(seeds, -1)


def _scatter_sum(values, dest, cap):
    b, heads, _, width = values.shape
    result = mx.zeros((b * heads, cap, width), dtype=mx.float32)
    rows = mx.arange(b * heads)[:, None]
    result = result.at[rows, dest.reshape(b * heads, -1)].add(values.reshape(b * heads, -1, width))
    return result.reshape(b, heads, cap, width)


def emeans(old, incoming, cap, stale_after=8):
    """A centroid carries independent averages of direction, norm, value and position."""
    seeds = None
    if old is None or old.stale is None:
        if old is not None:
            incoming = Centroids(
                *(
                    mx.concatenate([getattr(old, name), getattr(incoming, name)], axis)
                    for name, axis in (("k", -2), ("v", -2), ("mass", -1), ("pos", -1))
                )
            )
        if incoming.n <= cap:
            return incoming
        seeds = _plusplus(incoming.k, cap)
        zeros = mx.zeros(seeds.shape, mx.float32)
        old = Centroids(_gather(incoming.k, seeds), _gather(incoming.v, seeds), zeros, zeros, mx.zeros_like(seeds))
    centers = _normalize(old.k.astype(mx.float32))
    unit = _normalize(incoming.k.astype(mx.float32))
    similarities = unit @ centers.swapaxes(-1, -2)
    sim, buckets = similarities.max(-1), similarities.argmax(-1)
    slots = mx.arange(cap, dtype=mx.uint32)
    if seeds is not None:
        buckets = mx.put_along_axis(buckets, seeds, mx.broadcast_to(slots, seeds.shape), -1)
    count = _scatter_sum(incoming.mass[..., None], buckets, cap)[..., 0]
    stale = mx.where(count > 0, 0, old.stale + 1)
    dead = (stale >= stale_after) & (count == 0)
    rank = mx.argsort(mx.argsort(mx.where(dead, old.mass, mx.inf)))
    revive = dead & (rank < incoming.n)
    nearest = mx.where(revive[..., None, :], -mx.inf, centers @ centers.swapaxes(-1, -2)).argmax(-1)
    dest = mx.where(revive, nearest, slots)
    order = mx.argsort(mx.argsort(sim))
    dead_ids = mx.take_along_axis(mx.argsort(rank), mx.minimum(order, cap - 1), -1)
    buckets = mx.where(order < revive.sum(-1, keepdims=True), dead_ids, buckets)
    dest = mx.concatenate([dest, buckets], -1)
    weights = mx.concatenate([old.mass, incoming.mass], -1)
    mass = _scatter_sum(weights[..., None], dest, cap)[..., 0]

    def update(x, y):
        both = mx.concatenate([x, y], -2).astype(mx.float32)
        return _scatter_sum(both * weights[..., None], dest, cap) / mx.maximum(mass, 1)[..., None]

    direction = _normalize(update(centers, unit))
    norm = update(
        mx.linalg.norm(old.k.astype(mx.float32), axis=-1, keepdims=True),
        mx.linalg.norm(incoming.k.astype(mx.float32), axis=-1, keepdims=True),
    )
    k = (direction * norm).astype(old.k.dtype)
    v = update(old.v, incoming.v).astype(old.v.dtype)
    pos = update(old.pos[..., None], incoming.pos[..., None])[..., 0]
    src = mx.take_along_axis(mx.argsort(sim), mx.minimum(rank, incoming.n - 1), -1)
    k = mx.where(revive[..., None], _gather(incoming.k, src), k)
    return Centroids(k, v, mass, pos, mx.where(revive, 0, stale))


class BoundedAttnCacheMLX(BoundedField):
    observer = None

    def __init__(self, cfg, rope, *, max_position_embeddings, num_heads=1):
        super().__init__(cfg, max_position_embeddings, rope)
        self.num_heads = num_heads

    def fork(self, readout_window=4096, **options):
        branch = type(self)(self.cfg, self.rope, max_position_embeddings=self.trained, num_heads=self.num_heads)
        return self._copy_into(branch, readout_window, **options)

    @staticmethod
    def _alloc(x, n):
        return mx.zeros((*x.shape[:-2], n, x.shape[-1]), x.dtype)

    @staticmethod
    def _join(xs):
        return xs[0] if len(xs) == 1 else mx.concatenate(xs, -2)

    _clone = staticmethod(mx.array)

    def _flush(self, k, v, start):
        pos = mx.arange(start, start + k.shape[-2], dtype=mx.float32)
        batch = Centroids(mx.contiguous(k), mx.contiguous(v), mx.ones(k.shape[:-1]), mx.broadcast_to(pos, k.shape[:-1]))
        self.gist = emeans(self.gist, batch, self.cfg.gist, self.cfg.stale_after)

    def _gist_positions(self):
        p = self.gist.pos
        n, low, high = self.gist.n, self.cfg.anchor, self.cfg.anchor + self.cfg.span - 1
        recent = self.window + self.cfg.bridge
        frac = (self.length - p - recent) / mx.maximum(self.length - p.min(-1, keepdims=True) - recent, 1)
        x = high - mx.clip(frac, 0, 1) * (high - low)
        gap = min(1.0, (high - low) / max(1, n - 1))
        offset = mx.arange(n) * gap
        prime = mx.clip(mx.sort(x), low + offset, high - (n - 1) * gap + offset)
        spaced = mx.cummax(prime - offset, -1) + offset
        return mx.put_along_axis(mx.zeros_like(spaced), mx.argsort(x), spaced, -1)

    def _rotate(self, x, pos):
        if isinstance(pos, int):
            return self.rope(x, offset=pos)
        # Centroid timestamps can be fractional and independent for every head.
        rope = self.rope
        d = rope.dims
        freqs = getattr(rope, "_freqs", None)
        if freqs is None:
            freqs = rope.base ** (mx.arange(0, d, 2, dtype=mx.float32) / d)
        phase = (pos[..., None] * getattr(rope, "scale", 1.0)) / freqs
        cos, sin = mx.cos(phase), mx.sin(phase)
        raw = x[..., :d].astype(mx.float32)
        if rope.traditional:
            a, b = raw[..., ::2], raw[..., 1::2]
            out = mx.stack([a * cos - b * sin, b * cos + a * sin], -1).reshape(raw.shape)
        else:
            a, b = mx.split(raw, 2, -1)
            out = mx.concatenate([a * cos - b * sin, b * cos + a * sin], -1)
        out = out.astype(x.dtype)
        return out if d == x.shape[-1] else mx.concatenate([out, x[..., d:]], -1)

    def _bias(self, k, size):
        bias = mx.zeros((*k.shape[:2], 1, size), k.dtype)
        if self.gist is not None:
            a = self.cfg.anchor
            bias[..., 0, a : a + self.gist.n] = mx.log(mx.maximum(self.gist.mass, 1))
        return bias

    def _prepare_tape(self, k, v):
        super()._prepare_tape(k, v)
        if self.gist is not None and self.num_heads > k.shape[1]:
            # A single head-sized bias per query head keeps single-token decode
            # on the vector attention kernel. Expand once per tape, never the KV.
            self.tape.bias = mx.repeat(self.tape.bias, self.num_heads // k.shape[1], axis=1)

    def make_mask(self, N, **kwargs):
        a = self.cfg.anchor
        prefix = min(a, self.length) + self.n + (self.gist.n if self.gist else 0)
        if N == 1:
            if self.gist is None:
                return None
            if self.tape is not None:
                return self.tape.bias[..., : prefix + 1]
            return self._bias(self.tail[0], prefix + 1)
        if self.gist is None and (self.local_readout or self.merge or prefix + N <= a + self.window):
            return "causal"
        j = mx.arange(prefix + N)
        i = j[-N:, None]
        valid = j <= i
        if not self.merge:
            valid &= (j < a) | (j > i - self.window)
            return valid
        return mx.where(valid, self._bias(self.tail[0], prefix + N), -mx.inf)

    def update_and_fetch(self, keys, values, *, raw=None):
        """Accept already rotated keys from the fused Gemma decoder."""
        if raw is None:
            pos = -mx.arange(self.offset, self.offset + keys.shape[-2], dtype=mx.float32)
            raw = self._rotate(keys, pos)
        k, v, _, _ = self.update(raw, values, rotated=keys)
        return k, v

    def shared_layer(self, layer, offset, t, observe=None):
        """Use the owner's anchor correction for a translated shared query."""
        if observe is None and not self._needs_anchor_correction(offset, t):
            return layer
        a = layer.self_attn

        def shared(x, mask=None, cache=None, shared_kv=None, offset=None):
            b, t, _ = x.shape
            q = a.q_norm(a.q_proj(x).reshape(b, t, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3)
            if observe is not None:
                observe(q)
            out = self.attend(q, (*shared_kv, mask, offset), a.scale)
            return a.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, -1)), shared_kv, offset

        # Leave the model's shared layers untouched, including their projections.
        view = copy.copy(layer)
        view.self_attn = shared
        return view

    def attend(self, q, read, scale):
        k, v, mask, offset = read
        rotated = self._rotate(q, offset)
        a = self.cfg.anchor
        b, heads, t, d = q.shape
        groups = heads // k.shape[1]
        if self._needs_anchor_correction(offset, t):
            fixed = mx.minimum(mx.arange(offset, offset + t), a + self.window - 1)
            delta = (self._rotate(q, fixed) - rotated).astype(mx.float32).reshape(b, k.shape[1], groups, t, d)
            correction = (delta @ k[:, :, None, :a, :].astype(mx.float32).swapaxes(-1, -2)) * scale
            corr = mx.pad(correction.reshape(b, heads, t, a), [(0, 0)] * 3 + [(0, k.shape[2] - a)])
            mask = (mx.where(mask, corr, -mx.inf) if mask is not None else corr).astype(q.dtype)
        if isinstance(mask, mx.array) and mask.ndim == 4 and mask.shape[1] != heads:
            mask = mx.repeat(mask, groups, axis=1)
        return mx.fast.scaled_dot_product_attention(rotated, k, v, scale=scale, mask=mask).reshape(q.shape)


class _BoundedAttention(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner" or "inner" not in self:
                raise
            return getattr(self["inner"], name)


class BoundedQwen35Attention(_BoundedAttention):
    def __call__(self, x, mask=None, cache=None):
        a = self.inner
        if not isinstance(cache, BoundedAttnCacheMLX):
            return a(x, mask=mask, cache=cache)
        b, t, _ = x.shape
        q, gate = mx.split(a.q_proj(x).reshape(b, t, a.num_attention_heads, -1), 2, -1)
        q = a.q_norm(q).transpose(0, 2, 1, 3)
        k = a.k_norm(a.k_proj(x).reshape(b, t, a.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        if cache.observer is not None:
            cache.observer(q, k)
        v = a.v_proj(x).reshape(b, t, a.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        out = cache.attend(q, cache.update(k, v), a.scale)
        return a.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, -1) * mx.sigmoid(gate.reshape(b, t, -1)))


class BoundedGemma4Attention(_BoundedAttention):
    def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=None):
        a = self.inner
        if not isinstance(cache, BoundedAttnCacheMLX):
            return a(x, mask=mask, cache=cache, shared_kv=shared_kv, offset=offset)
        b, t, _ = x.shape
        q = a.q_norm(a.q_proj(x).reshape(b, t, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3)
        shape = (b, t, a.n_kv_heads, a.head_dim)
        raw = a.k_proj(x).reshape(shape)
        k = a.k_norm(raw).transpose(0, 2, 1, 3)
        if cache.observer is not None:
            cache.observer(q, k)
        v = a.v_norm(raw if a.use_k_eq_v else a.v_proj(x).reshape(shape)).transpose(0, 2, 1, 3)
        read = cache.update(k, v)
        out = cache.attend(q, read, a.scale)
        return a.o_proj(out.transpose(0, 2, 1, 3).reshape(b, t, -1)), read[:2], read[3]


def _text(model):
    return getattr(model, "language_model", model)


def install_bounded_kv_mlx(model, cfg):
    text = _text(model)
    tm = text.model
    owners = {}
    gemma = hasattr(tm, "previous_kvs")
    for i, block in enumerate(tm.layers):
        layer = getattr(block, "inner", block)
        a = getattr(layer, "self_attn", None)
        if a is None or getattr(layer, "is_linear", False):
            continue
        if gemma:
            if not a.has_kv or getattr(layer, "is_sliding", False) or getattr(a, "is_sliding", False):
                continue
            layer.self_attn = BoundedGemma4Attention(a)
        else:
            layer.self_attn = BoundedQwen35Attention(a)
        owners[i] = a
    if not owners:
        raise ValueError("Bounded attention requires global Qwen3.5 or Gemma 4 layers")
    owner = next(iter(owners.values()))
    heads = owner.n_kv_heads if gemma else owner.num_key_value_heads
    cfg = replace(cfg, base=resolve_base_kind(cfg, num_kv_heads=heads, use_k_eq_v=getattr(owner, "use_k_eq_v", False)))
    trained = text.args.max_position_embeddings
    original = text.make_cache
    model._native_make_cache = text._native_make_cache = original

    def make_cache():
        caches = original()
        for i, attn in owners.items():
            caches[i] = BoundedAttnCacheMLX(
                cfg,
                attn.rope,
                max_position_embeddings=trained,
                num_heads=attn.n_heads if gemma else attn.num_attention_heads,
            )
        return caches

    if gemma and cfg.base == "emeans":
        if not cfg.exact_fit:
            tm._lamq_on = False
        original_masks = tm._make_masks

        def masks(h, cache):
            result = original_masks(h, cache)
            for i, prev in enumerate(tm.previous_kvs):
                if i != prev and isinstance(cache[prev], BoundedAttnCacheMLX):
                    bias = cache[prev].make_mask(h.shape[1])
                    if isinstance(bias, mx.array) and bias.ndim == 4:
                        bias = mx.repeat(bias, owners[prev].n_heads // bias.shape[1], axis=1)
                    result[i] = bias
            return result

        tm._make_masks = masks
    model.make_cache = text.make_cache = make_cache
    model._bounded_cfg = cfg
    return cfg


def _residuals(model, ids, taps, cache=None, *, observe=None, stop=None):
    """Read post-layer states and skip the final norm and vocabulary projection."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    tm = _text(model).model
    h = tm.embed_tokens(mx.array([ids]))
    if stop is None:
        stop = len(tm.layers) if cache is not None else max(taps) + 1
    caches = list(cache or ())
    caches.extend([None] * (len(tm.layers) - len(caches)))
    tapped = {}
    if hasattr(tm, "previous_kvs"):
        emb = h
        h = h * tm.embed_scale
        pli = None
        if tm.hidden_size_per_layer_input:
            pli = tm._project_per_layer_inputs(h, tm._get_per_layer_inputs(mx.array([ids]), emb))
        masks = tm._make_masks(h, caches)
        states = [(None, None)] * len(tm.layers)
        for i in range(stop):
            prev = tm.previous_kvs[i]
            kv, offset = states[prev]
            layer = tm.layers[i]
            if i != prev and isinstance(caches[prev], BoundedAttnCacheMLX):
                callback = None
                if observe is not None and i in observe.select:
                    callback = lambda q, i=i: observe(i, q)
                layer = caches[prev].shared_layer(layer, offset, len(ids), callback)
            h, kv, offset = layer(
                h,
                masks[i],
                caches[i],
                shared_kv=kv,
                offset=offset,
                per_layer_input=pli[:, :, i, :] if pli is not None else None,
            )
            states[i] = (kv, offset)
            if i in taps:
                tapped[i] = h[0]
    else:
        full = create_attention_mask(h, caches[tm.fa_idx]) if tm.fa_idx is not None else None
        linear = create_ssm_mask(h, caches[tm.ssm_idx]) if tm.ssm_idx is not None else None
        for i in range(stop):
            layer = tm.layers[i]
            h = layer(h, mask=linear if layer.is_linear else full, cache=caches[i])
            if i in taps:
                tapped[i] = h[0]
    return tuple(tapped[i] for i in taps)


def extract_query_residuals_mlx(model, query_ids, tokenizer=None, taps=None):
    taps = taps or residual_layers(len(_text(model).model.layers))
    ids, skip = query_input(tokenizer, query_ids, _text(model).args)
    return tuple(h[skip:] for h in _residuals(model, ids, taps))


def _fork_cache(cache, readout_window, **options):
    out = []
    for layer in cache:
        if isinstance(layer, BoundedAttnCacheMLX):
            out.append(layer.fork(readout_window, **options))
            continue
        out.append(fork_native_layer(layer, mx.array, mx.array))
    return out


def _states(cache):
    return [x for c in cache for x in c.state if isinstance(x, mx.array)]


class BoundedRecallSessionMLX(RecallSession):
    _binary_class = ResidualBinaryIndexMLX
    _key_class = NoPEKeyIndexMLX
    _compact_key_class = CompactNoPEKeyIndexMLX
    _reverse_class = ReverseAnchorIndexMLX

    def __init__(self, model, tokenizer, cfg, projections=None):
        self.model, self.tokenizer = model, tokenizer
        self.cfg = getattr(model, "_bounded_cfg", None) or install_bounded_kv_mlx(model, cfg)
        self.projections = projections
        self.trained = _text(model).args.max_position_embeddings
        self._bos = bos_token(tokenizer, _text(model).args)
        self.taps = residual_layers(len(_text(model).model.layers))
        self.reset()

    def _layout(self):
        tm = _text(self.model).model
        prev = getattr(tm, "previous_kvs", range(len(tm.layers)))
        owners, layout = {}, []
        for i, layer in enumerate(tm.layers):
            if not isinstance(self.cache[prev[i]], BoundedAttnCacheMLX):
                continue
            a = getattr(layer, "inner", layer).self_attn
            mask = nope_mask_for_rope(a.rope, a.head_dim)
            if mask.any():
                owner = owners.setdefault(prev[i], len(owners))
                layout.append((i, owner, _select_dims(mask), a.scale))
        return layout

    def _fresh_cache(self):
        return self.model.make_cache()

    def _fresh_exact_cache(self):
        return self.model._native_make_cache()

    def _fork(self, **options):
        branch = _fork_cache(self.cache, self.cfg.readout_window, **options)
        field = self._field(branch)
        if field.local_readout:
            # Gemma's native sliding layers store rotated keys in a ring. Keep
            # them chronological and translate each key by the same angle.
            from mlx_lm.models.cache import RotatingKVCache

            for i, layer in enumerate(branch):
                if not isinstance(layer, RotatingKVCache) or layer.keys is None:
                    continue
                count = min(field.offset, layer.max_size, layer.offset)
                keys = layer._temporal_order(layer.keys)
                start = keys.shape[2] - count
                keys = keys[:, :, start:]
                layer.values = layer._temporal_order(layer.values)[:, :, start:]
                if count:
                    block = _text(self.model).model.layers[i]
                    rope = getattr(block, "inner", block).self_attn.rope
                    flat = keys.reshape(1, -1, 1, keys.shape[-1])
                    keys = rope(flat, offset=field.offset - layer.offset).reshape(keys.shape)
                layer.keys = keys
                layer.offset, layer._idx = field.offset, count
        return branch

    @staticmethod
    def _fields(cache):
        return (c for c in cache if isinstance(c, BoundedAttnCacheMLX))

    @staticmethod
    def _sync(*xs):
        if xs:
            mx.eval(*xs)
        else:
            mx.synchronize()

    def _capture(self, ids, cache, observe, stop=None):
        from functools import partial

        if observe is None:
            return _residuals(self.model, ids, self.taps, cache)
        try:
            for i in observe.select:
                if i < len(cache) and isinstance(cache[i], BoundedAttnCacheMLX):
                    cache[i].observer = partial(observe, i)
            return _residuals(self.model, ids, self.taps, cache, observe=observe, stop=stop)
        finally:
            for field in self._fields(cache):
                field.observer = None

    def _query_hidden(self, ids, observe=None):
        if observe is None:
            return extract_query_residuals_mlx(self.model, ids, self.tokenizer, self.taps)
        ids, skip = query_input(self.tokenizer, ids, _text(self.model).args)
        stop = max(*self.taps, *observe.select) + 1
        hidden = self._capture(ids, self._fresh_cache(), observe, stop)
        return tuple(x[skip:] for x in hidden)

    @staticmethod
    def _memory(cache):
        return sum(x.nbytes for x in _states(cache))

    def _step_exact(self, cache, ids, *, last=True):
        logits = self.model(mx.array([ids]), cache=cache)
        return logits[0, -1] if last else None

    def _step(self, cache, ids, *, last=True):
        if not last:
            _residuals(self.model, ids, (), cache)
            mx.eval(_states(cache))
            return None
        text = _text(self.model)
        tm = text.model
        if len(ids) == 1 and (
            not hasattr(tm, "previous_kvs") or (getattr(tm, "_lamq_fast", None) and getattr(tm, "_lamq_on", True))
        ):
            logits = self.model(mx.array([ids]), cache=cache)[0, -1]
        else:
            # Only the final prompt position needs a vocabulary projection.
            (hidden,) = _residuals(self.model, ids, (len(tm.layers) - 1,), cache)
            last = tm.norm(hidden[None, -1:, :])
            head = tm.embed_tokens.as_linear if text.args.tie_word_embeddings else text.lm_head
            logits = head(last)[0, -1]
            cap = getattr(text, "final_logit_softcapping", None)
            if cap is not None:
                logits = mx.tanh(logits / cap) * cap
        return logits

    def _capture_chunk(self, cache, part, observe):
        residuals = self._capture(part, cache, observe)
        mx.eval(residuals, _states(cache))
        return residuals

    def stream_answer(
        self,
        prompt_ids,
        *,
        max_tokens,
        temp=0.0,
        top_p=1.0,
        eos_ids=(),
        stats_out=None,
        explicit_query_start=None,
        explicit_query_end: int | None = None,
        query_prefix_skip=0,
        prefill_chunk=None,
    ):
        from mlx_lm.sample_utils import make_sampler

        sample = make_sampler(temp=temp, top_p=top_p)
        stats = {} if stats_out is None else stats_out
        if max_tokens <= 0:
            return
        branch, logits = self._prepare(
            prompt_ids, stats, explicit_query_start, prefill_chunk, max_tokens, explicit_query_end, query_prefix_skip
        )
        step = self._step_exact if stats["exact_fit"] else self._step
        token = None
        start = time.perf_counter()
        try:
            for i in range(max_tokens):
                if i:
                    logits = step(branch, [token])
                choice = sample((logits - mx.logsumexp(logits))[None])
                mx.eval(choice, _states(branch))
                token = int(choice.item())
                yield [token]
                if token in eos_ids:
                    break
        finally:
            stats.update(decode_tokens=i, rounds_s=time.perf_counter() - start, kv_bytes=self._memory(branch))
