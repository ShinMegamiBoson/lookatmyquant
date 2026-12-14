"""Bounded attention and two-scale residual recall for Apple Silicon."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import replace

import mlx.core as mx
from mlx import nn

from ._bounded_common import (
    BinaryIndex,
    BoundedField,
    Centroids,
    RecallSession,
    query_input,
    residual_layers,
)
from ._bounded_common import (
    Projection as BaseProjection,
)
from .bounded_kv_config import double_hadamard_basis_np, resolve_base_kind


def _normalize(x):
    return x / mx.maximum(mx.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Projection(BaseProjection):
    def __call__(self, h):
        return _normalize((h.astype(mx.float32) - self.mean) @ self.matrix)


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


class ResidualBinaryIndexMLX(BinaryIndex):
    _cat = staticmethod(mx.concatenate)
    _sync = staticmethod(mx.eval)
    _realize = staticmethod(mx.eval)
    _fit = staticmethod(fit_projection)

    @staticmethod
    def _buffer(x):
        out = x.astype(mx.float16)
        mx.eval(out)
        return out

    @staticmethod
    def _pack(proj, x):
        return pack_signs((x.astype(mx.float32) - proj.mean) @ proj.matrix)

    def score_spans(self, queries, eligible):
        scores = 0
        for i, query in enumerate(queries):
            binary = query.dtype == mx.uint8
            q = unpack_signs(query) if binary else query.astype(mx.float32)
            divisor = self.cfg.bits if binary else math.sqrt(self.cfg.bits)
            reduced = []
            for page in self._pages:
                signs = unpack_signs(page[i]).T
                if binary:
                    sim = q @ signs
                else:
                    # The document signs are exact. Split the dense operand to
                    # retain its low bits on GPUs with reduced-precision products.
                    hi = q.astype(mx.bfloat16).astype(mx.float32)
                    sim = hi @ signs + (q - hi) @ signs
                sim = sim / divisor
                if sim.shape[-1] % self.span_size:
                    sim = mx.pad(sim, [(0, 0), (0, -sim.shape[-1] % self.span_size)], constant_values=-mx.inf)
                maxima = sim.reshape(len(q), -1, self.span_size).max(-1)
                mx.async_eval(maxima)
                reduced.append(maxima)
            scores = scores + span_scores(mx.concatenate(reduced, -1), eligible, self.cfg.tau)
        return scores

    def _rank(self, queries, eligible, count):
        mask = mx.array(eligible)
        scores = self.score_spans(queries, mask)
        return mx.argsort(mx.where(mask, -scores, mx.inf))[:count].tolist()


def _gather(x, idx):
    return mx.take_along_axis(x, idx[..., None], axis=-2)


def _plusplus(keys, cap):
    unit = _normalize(keys.astype(mx.float32))
    draws = mx.random.uniform(shape=(*keys.shape[:-2], cap), key=mx.random.key(42))
    free = mx.ones(keys.shape[:-1], dtype=mx.bool_)
    dist = mx.full(free.shape, 4.0, dtype=mx.float32)
    seeds = []
    for step in range(cap):
        weights = mx.where(dist.max(-1, keepdims=True) > 0, dist, free.astype(mx.float32))
        cdf = mx.cumsum(weights, axis=-1)
        top = cdf[..., -1:]
        threshold = mx.minimum(draws[..., step : step + 1] * top, (top.view(mx.uint32) - 1).view(mx.float32))
        idx = (cdf <= threshold).sum(-1, keepdims=True)
        seeds.append(idx)
        free = mx.put_along_axis(free, idx, mx.array(False), -1)
        error = mx.square(unit - _gather(unit, idx)).sum(-1)
        dist = mx.where(free, mx.minimum(dist, error), 0)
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
    def __init__(self, cfg, rope, *, max_position_embeddings, num_heads=1):
        super().__init__(cfg, max_position_embeddings, rope)
        self.num_heads = num_heads

    def fork(self, readout_window=4096):
        branch = type(self)(self.cfg, self.rope, max_position_embeddings=self.trained, num_heads=self.num_heads)
        return self._copy_into(branch, readout_window)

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
        if self.gist is None and (self.merge or prefix + N <= a + self.window):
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

    def shared_layer(self, layer, offset, t):
        """Use the owner's anchor correction for a translated shared query."""
        if (
            self.merge
            or not self.cfg.anchor
            or self.length <= self.trained
            or offset + t <= self.cfg.anchor + self.window
        ):
            return layer
        a = layer.self_attn

        def shared(x, mask=None, cache=None, shared_kv=None, offset=None):
            b, t, _ = x.shape
            q = a.q_norm(a.q_proj(x).reshape(b, t, a.n_heads, a.head_dim)).transpose(0, 2, 1, 3)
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
        if not self.merge and a and self.length > self.trained and offset + t > a + self.window:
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


def _residuals(model, ids, taps, cache=None):
    """Read post-layer states and skip the final norm and vocabulary projection."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    tm = _text(model).model
    h = tm.embed_tokens(mx.array([ids]))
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
                layer = caches[prev].shared_layer(layer, offset, len(ids))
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


def _fork_cache(cache, readout_window):
    out = []
    for layer in cache:
        if isinstance(layer, BoundedAttnCacheMLX):
            out.append(layer.fork(readout_window))
            continue
        clone = copy.copy(layer)
        for key, value in vars(layer).items():
            if isinstance(value, mx.array):
                setattr(clone, key, mx.array(value))
            elif isinstance(value, list):
                setattr(clone, key, [mx.array(x) if isinstance(x, mx.array) else x for x in value])
        out.append(clone)
    return out


def _states(cache):
    return [x for c in cache for x in c.state if isinstance(x, mx.array)]


class BoundedRecallSessionMLX(RecallSession):
    def __init__(self, model, tokenizer, cfg, projections=None):
        self.model, self.tokenizer = model, tokenizer
        self.cfg = getattr(model, "_bounded_cfg", None) or install_bounded_kv_mlx(model, cfg)
        self.projections = projections
        self.trained = _text(model).args.max_position_embeddings
        self.taps = residual_layers(len(_text(model).model.layers))
        self.reset()

    def reset(self):
        self.cache = self._fresh_cache()
        self.index = ResidualBinaryIndexMLX(self.cfg, self.projections, taps=self.taps)
        self.archived_ids = []

    def _fresh_cache(self):
        return self.model.make_cache()

    def _fork(self):
        return _fork_cache(self.cache, self.cfg.readout_window)

    @staticmethod
    def _fields(cache):
        return (c for c in cache if isinstance(c, BoundedAttnCacheMLX))

    @staticmethod
    def _sync(*xs):
        if xs:
            mx.eval(*xs)
        else:
            mx.synchronize()

    def _query(self, ids):
        return extract_query_residuals_mlx(self.model, ids, self.tokenizer, self.taps)

    @staticmethod
    def _memory(cache):
        return sum(x.nbytes for x in _states(cache))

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

    def archive(self, token_ids, chunk_size=512):
        for part in self._chunks(token_ids, chunk_size, len(self.archived_ids), self._field(self.cache)):
            residuals = _residuals(self.model, part, self.taps, self.cache)
            mx.eval(residuals, _states(self.cache))
            self.index.append(part, residuals)
            self.archived_ids.extend(part)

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
        prefill_chunk=None,
    ):
        from mlx_lm.sample_utils import make_sampler

        sample = make_sampler(temp=temp, top_p=top_p)
        stats = {} if stats_out is None else stats_out
        if max_tokens <= 0:
            return
        branch, logits = self._prepare(prompt_ids, stats, explicit_query_start, prefill_chunk, max_tokens)
        token = None
        start = time.perf_counter()
        try:
            for i in range(max_tokens):
                if i:
                    logits = self._step(branch, [token])
                choice = sample((logits - mx.logsumexp(logits))[None])
                mx.eval(choice, _states(branch))
                token = int(choice.item())
                yield [token]
                if token in eos_ids:
                    break
        finally:
            stats.update(decode_tokens=i, rounds_s=time.perf_counter() - start, kv_bytes=self._memory(branch))
