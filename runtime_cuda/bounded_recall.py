"""Bounded global attention and residual retrieval for hybrid text decoders."""

from __future__ import annotations

import copy
import inspect
import math
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import partial

import torch
import torch.nn.functional as F

from runtime_mlx._bounded_common import (
    BinaryIndex,
    BoundedField,
    Centroids,
    RecallSession,
    query_input,
    residual_layers,
)
from runtime_mlx._bounded_common import (
    Projection as BaseProjection,
)
from runtime_mlx.bounded_kv_config import (
    double_hadamard_basis_np,
    parse_bounded_kv_config,
    resolve_base_kind,
)


class Projection(BaseProjection):
    def __call__(self, h):
        return F.normalize((h.float() - self.mean) @ self.matrix, dim=-1)


def fit_projection(x, *, layer=0, bits=128, ridge=0.01, seed=42):
    """Fold the inverse covariance square root into the binary projection."""
    x = (x[1:] if len(x) > 2 else x).float()
    n, d = x.shape
    mean = x.mean(0)
    h = torch.as_tensor(double_hadamard_basis_np(d, bits, seed), device=x.device)
    if n < 32:
        return Projection(layer, mean, h)
    x = x - mean
    cov = (x @ x.T if n < d else x.T @ x) / (n - 1)
    lam = (ridge * cov.trace() / d).clamp_min(1e-12)
    vals, u = torch.linalg.eigh(cov)
    vals = vals.clamp_min(0)
    scale = (vals + lam).rsqrt()
    if n < d:
        base = lam.rsqrt()
        coeff = torch.where(vals > 1e-8, (scale - base) / ((n - 1) * vals).clamp_min(1e-12), 0)
        matrix = base * h + x.T @ (u @ (coeff[:, None] * (u.T @ (x @ h))))
    else:
        matrix = u @ (scale[:, None] * (u.T @ h))
    return Projection(layer, mean, matrix)


def pack_signs(x):
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((x >= 0).to(torch.uint8).unflatten(-1, (-1, 8)) << shifts).sum(-1, dtype=torch.uint8)


def unpack_signs(x, dtype=torch.float32):
    shifts = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((x[..., None] >> shifts) & 1).flatten(-2).to(dtype).mul_(2).sub_(1)


def span_scores(maxima, eligible, tau=2.5):
    count = eligible.sum(dtype=torch.float32)
    center = (maxima - maxima.masked_fill(~eligible, 0).sum(-1, keepdim=True) / count).masked_fill(~eligible, 0)
    std = (center.square().sum(-1, keepdim=True) / count).sqrt()
    logp = (tau * (center / (std + 1e-6))).masked_fill(~eligible, -torch.inf).log_softmax(-1)
    p = logp.exp()
    weight = (p * (logp.masked_fill(~eligible, 0) + count.log())).sum(-1).clamp_min(0)
    return (p * weight[:, None]).sum(0)


def _sync(*xs):
    if xs and xs[0].is_cuda:
        torch.cuda.synchronize(xs[0].device)


class ResidualBinaryIndexTorch(BinaryIndex):
    _fit = staticmethod(fit_projection)
    _cat = staticmethod(torch.cat)
    _sync = staticmethod(_sync)

    @staticmethod
    def _buffer(x):
        return x.detach().to(dtype=torch.float16, copy=True)

    @staticmethod
    def _realize(*xs):
        pass

    @staticmethod
    def _pack(proj, x):
        return pack_signs((x.float() - proj.mean) @ proj.matrix)

    def score_spans(self, queries, eligible):
        scores = 0
        for i, query in enumerate(queries):
            binary = query.dtype == torch.uint8
            q = unpack_signs(query, torch.bfloat16 if query.is_cuda else torch.float32) if binary else query.float()
            divisor = self.cfg.bits if binary else math.sqrt(self.cfg.bits)
            reduced = []
            for page in self._pages:
                sim = (q @ unpack_signs(page[i], q.dtype).T) / divisor
                if sim.size(-1) % self.span_size:
                    sim = F.pad(sim, (0, -sim.size(-1) % self.span_size), value=-torch.inf)
                reduced.append(sim.unflatten(-1, (-1, self.span_size)).amax(-1))
            scores = scores + span_scores(torch.cat(reduced, -1).float(), eligible, self.cfg.tau)
        return scores

    def _rank(self, queries, eligible, count):
        mask = torch.as_tensor(eligible, device=queries[0].device)
        scores = self.score_spans(queries, mask)
        return scores.masked_fill(~mask, -torch.inf).argsort(descending=True, stable=True)[:count].tolist()


def _gather(x, idx):
    return x.gather(-2, idx[..., None].expand(*idx.shape, x.size(-1)))


def _plusplus(keys, cap):
    unit = F.normalize(keys.float(), dim=-1)
    rng = torch.Generator(device=keys.device).manual_seed(42)
    draws = torch.rand((*keys.shape[:-2], cap), device=keys.device, generator=rng)
    free = torch.ones(keys.shape[:-1], device=keys.device, dtype=torch.bool)
    dist = torch.full_like(free, 4, dtype=torch.float32)
    seeds = []
    for draw in draws.split(1, -1):
        cdf = torch.where(dist.amax(-1, keepdim=True) > 0, dist, free.float()).cumsum(-1)
        top = cdf[..., -1:]
        threshold = torch.minimum(draw * top, torch.nextafter(top, torch.zeros_like(top)))
        idx = (cdf <= threshold).sum(-1, keepdim=True)
        seeds.append(idx)
        free.scatter_(-1, idx, False)
        dist = torch.minimum(dist, (unit - _gather(unit, idx)).square().sum(-1)).masked_fill_(~free, 0)
    return torch.cat(seeds, -1)


def emeans(old, incoming, cap, stale_after=8):
    """Group unit directions, key lengths, values and timestamps by historical mass."""
    seeds = None
    if old is None or old.stale is None:
        if old is not None:
            incoming = Centroids(
                *(
                    torch.cat((getattr(old, name), getattr(incoming, name)), axis)
                    for name, axis in (("k", -2), ("v", -2), ("mass", -1), ("pos", -1))
                )
            )
        if incoming.n <= cap:
            return incoming
        seeds = _plusplus(incoming.k, cap)
        zeros = torch.zeros_like(seeds, dtype=torch.float32)
        old = Centroids(_gather(incoming.k, seeds), _gather(incoming.v, seeds), zeros, zeros, torch.zeros_like(seeds))
    centers = F.normalize(old.k.float(), dim=-1)
    unit = F.normalize(incoming.k.float(), dim=-1)
    sim, buckets = (unit @ centers.transpose(-1, -2)).max(-1)
    slots = torch.arange(cap, device=unit.device)
    if seeds is not None:
        buckets.scatter_(-1, seeds, slots.expand_as(seeds))
    count = torch.zeros_like(old.mass).scatter_add_(-1, buckets, incoming.mass)
    stale = torch.where(count > 0, 0, old.stale + 1)
    dead = (stale >= stale_after) & (count == 0)
    rank = old.mass.masked_fill(~dead, torch.inf).argsort(stable=True).argsort()
    revive = dead & (rank < incoming.n)
    nearest = (centers @ centers.transpose(-1, -2)).masked_fill(revive.unsqueeze(-2), -torch.inf).argmax(-1)
    dest = torch.where(revive, nearest, slots)
    order = sim.argsort(stable=True).argsort()
    dead_ids = rank.argsort().gather(-1, order.clamp_max(cap - 1))
    buckets = torch.where(order < revive.sum(-1, keepdim=True), dead_ids, buckets)
    dest = torch.cat((dest, buckets), -1)
    weights = torch.cat((old.mass, incoming.mass), -1)
    mass = torch.zeros_like(old.mass).scatter_add_(-1, dest, weights)

    def update(x, y):
        both = torch.cat((x.float(), y.float()), -2)
        out = torch.zeros_like(x, dtype=torch.float32)
        out.scatter_add_(-2, dest[..., None].expand_as(both), both * weights[..., None])
        return out / mass.clamp_min(1)[..., None]

    direction = F.normalize(update(centers, unit), dim=-1)
    norm = update(old.k.float().norm(dim=-1, keepdim=True), incoming.k.float().norm(dim=-1, keepdim=True))
    k = (direction * norm).to(old.k.dtype)
    v = update(old.v, incoming.v).to(old.v.dtype)
    pos = update(old.pos[..., None], incoming.pos[..., None]).squeeze(-1)
    src = sim.argsort(stable=True).gather(-1, rank.clamp_max(incoming.n - 1))
    k = torch.where(revive[..., None], _gather(incoming.k, src), k)
    return Centroids(k, v, mass, pos, stale.masked_fill(revive, 0))


def _rotate(x, cos, sin):
    d = cos.shape[-1]
    a, b = x[..., :d].chunk(2, -1)
    rotated = x[..., :d] * cos + torch.cat((-b, a), -1) * sin
    return rotated if d == x.shape[-1] else torch.cat((rotated, x[..., d:]), -1)


class _GlobalField(BoundedField):
    @staticmethod
    def _alloc(x, n):
        return x.new_empty((*x.shape[:-2], n, x.shape[-1]))

    @staticmethod
    def _join(xs):
        return xs[0] if len(xs) == 1 else torch.cat(xs, -2)

    _clone = staticmethod(torch.clone)

    def _flush(self, k, v, start):
        pos = torch.arange(start, start + k.size(-2), device=k.device, dtype=torch.float32).expand(k.shape[:-1])
        batch = Centroids(k.clone(), v.clone(), torch.ones_like(pos), pos.clone())
        self.gist = emeans(self.gist, batch, self.cfg.gist, self.cfg.stale_after)

    def _gist_positions(self):
        p = self.gist.pos
        n, low, high = self.gist.n, self.cfg.anchor, self.cfg.anchor + self.cfg.span - 1
        recent = self.window + self.cfg.bridge
        fraction = (self.length - p - recent) / (self.length - p.amin(-1, keepdim=True) - recent).clamp_min(1)
        x, order = (high - fraction.clamp(0, 1) * (high - low)).sort(-1)
        gap = min(1.0, (high - low) / max(1, n - 1))
        offset = torch.arange(n, device=p.device) * gap
        prime = x.clamp(low + offset, high - (n - 1) * gap + offset)
        spaced = torch.cummax(prime - offset, -1).values + offset
        return torch.empty_like(spaced).scatter_(-1, order, spaced)

    def _rotate(self, x, pos):
        if isinstance(pos, int):
            pos = torch.arange(pos, pos + x.size(-2), device=x.device)
        prefix = "full_attention_" if hasattr(self.rope, "full_attention_inv_freq") else ""
        inv = getattr(self.rope, prefix + "inv_freq")
        scale = getattr(self.rope, prefix + "attention_scaling", 1.0)
        phase = pos[..., None].float() * inv.float()
        phase = torch.cat((phase, phase), -1)
        return _rotate(x, (phase.cos() * scale).to(x.dtype), (phase.sin() * scale).to(x.dtype))

    def _bias(self, k, size):
        bias = k.new_zeros((*k.shape[:2], 1, size))
        if self.gist is not None:
            a = self.cfg.anchor
            bias[..., 0, a : a + self.gist.n] = self.gist.mass.clamp_min(1).log()
        return bias

    def make_mask(self, t):
        a = self.cfg.anchor
        prefix = min(a, self.length) + self.n + (self.gist.n if self.gist else 0)
        if not prefix and (self.merge or t <= a + self.window):
            return None
        device = self.tail[0].device if self.tail is not None else next(self.rope.buffers()).device
        j = torch.arange(prefix + t, device=device)
        i = j[-t:, None]
        valid = j <= i
        if not self.merge:
            valid &= (j < a) | (j > i - self.window)
        if self.gist is None:
            return valid
        return self._bias(self.tail[0], prefix + t).masked_fill(~valid, -torch.inf)

    def attend(self, q, read, scale):
        k, v, bias, cursor = read
        shape = q.shape
        rotated = self._rotate(q, cursor)
        # Relative angles in a rolling window are translation invariant. Only
        # the fixed anchor needs a correction as the virtual cursor advances.
        a = self.cfg.anchor
        if not self.merge and a and self.length > self.trained and cursor + q.size(-2) > a + self.window:
            fixed = torch.arange(cursor, cursor + q.size(-2), device=q.device).clamp_max(a + self.window - 1)
            delta = (self._rotate(q, fixed).float() - rotated.float()).unflatten(1, (k.size(1), -1))
            correction = (delta @ k[..., :a, :].float().unsqueeze(2).transpose(-1, -2)).flatten(1, 2) * scale
            corr = F.pad(correction, (0, k.size(-2) - a))
            bias = corr.masked_fill(~bias, -torch.inf) if bias is not None else corr
        groups = q.size(1) // k.size(1)
        if bias is not None and bias.is_floating_point():
            bias = bias.to(q.dtype)
            if groups > 1 and q.size(-2) == 1:
                rotated = rotated.reshape(q.size(0), k.size(1), groups, q.size(-1))
                if bias.size(1) == q.size(1):
                    bias = bias.reshape(q.size(0), k.size(1), groups, -1)
                groups = 1
            elif bias.size(1) != q.size(1):
                bias = bias.repeat_interleave(groups, 1)
        out = F.scaled_dot_product_attention(
            rotated, k, v, attn_mask=bias, scale=scale, is_causal=bias is None and q.size(-2) > 1, enable_gqa=groups > 1
        )
        return out.reshape(shape)


def _backbone(model):
    inner = getattr(model, "model", None)
    for base in (getattr(inner, "language_model", None), inner, model):
        if hasattr(base, "layers"):
            return base
    raise ValueError("Bounded attention requires a Qwen3.5 or Gemma 4 text decoder")


def _cache_key(module):
    return "cache" if "cache" in inspect.signature(module.forward).parameters else "past_key_values"


@torch.no_grad()
def extract_query_residuals_torch(model, query_ids, tokenizer=None, taps=None):
    """Run the stateless prefix of the text decoder without a cache or output head."""
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    base = _backbone(model)
    taps = taps or residual_layers(len(base.layers))
    ids, skip = query_input(tokenizer, query_ids, base.config)
    tokens = torch.as_tensor(ids, device=next(base.parameters()).device).view(1, -1).long()
    h = base.embed_tokens(tokens)
    pos = torch.arange(h.size(1), device=h.device)[None]
    args = {
        "config": base.config,
        "inputs_embeds": h,
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": pos,
    }
    masks = {"full_attention": create_causal_mask(**args), "linear_attention": None}
    gemma = hasattr(base, "unique_layer_types")
    shared, tapped, pli = {}, {}, None
    if gemma:
        if base.hidden_size_per_layer_input:
            pli = base.project_per_layer_inputs(h, base.get_per_layer_inputs(tokens, h))
        if "sliding_attention" in base.unique_layer_types:
            masks["sliding_attention"] = create_sliding_window_causal_mask(**args)
        angles = {kind: base.rotary_emb(h, pos, kind) for kind in base.unique_layer_types}
    else:
        angles = base.rotary_emb(h, pos[None].expand(3, -1, -1))
    for i in range(max(taps) + 1):
        kind = base.config.layer_types[i]
        kwargs = {}
        if gemma:
            kwargs.update(shared_kv_states=shared, per_layer_input=pli[:, :, i, :] if pli is not None else None)
        h = base.layers[i](
            h,
            position_embeddings=angles[kind] if gemma else angles,
            attention_mask=masks[kind],
            position_ids=pos,
            use_cache=False,
            **kwargs,
        )
        if i in taps:
            tapped[i] = h[0, skip:]
    return tuple(tapped[i] for i in taps)


class BoundedCacheTorch:
    """Keep the native recurrent and sliding layers, replacing only global attention."""

    def __init__(self, model, cfg):
        from transformers import DynamicCache

        self.model = model
        self.base = base = _backbone(model)
        config = base.config
        if getattr(config, "model_type", "") not in ("qwen3_5_text", "qwen3_5_moe_text", "gemma4_text"):
            raise ValueError("Bounded attention requires a Qwen3.5 or Gemma 4 text decoder")
        config._attn_implementation = "sdpa"
        heads = getattr(config, "num_global_key_value_heads", None) or config.num_key_value_heads
        kind = resolve_base_kind(cfg, num_kv_heads=heads, use_k_eq_v=getattr(config, "attention_k_eq_v", False))
        self.cfg = replace(cfg, base=kind)
        self.trained = config.max_position_embeddings
        self.device = next(base.parameters()).device
        self.position = 0
        self.cache = DynamicCache(config=config)
        self.cache_arg = _cache_key(base)
        self.fields, self.owners = {}, {}
        owner = None
        for i, layer in enumerate(base.layers):
            if config.layer_types[i] != "full_attention":
                continue
            if not getattr(layer.self_attn, "is_kv_shared_layer", False):
                self.fields[i] = _GlobalField(self.cfg, self.trained, base.rotary_emb)
                owner = i
            self.owners[i] = owner

    def memory_bytes(self):
        native = sum(t.nbytes for layer in self.cache.layers for t in vars(layer).values() if torch.is_tensor(t))
        return native + sum(field.memory_bytes() for field in self.fields.values())

    def fork_for_readout(self, readout_window=4096):
        branch = copy.copy(self)
        branch.cache = copy.copy(self.cache)
        branch.cache.layers = []
        for layer in self.cache.layers:
            clone = copy.copy(layer)
            for key, value in vars(layer).items():
                if torch.is_tensor(value):
                    setattr(clone, key, value.clone())
            branch.cache.layers.append(clone)
        branch.fields = {
            i: field._copy_into(_GlobalField(self.cfg, self.trained, field.rope), readout_window)
            for i, field in self.fields.items()
        }
        return branch

    @contextmanager
    def attached(self):
        originals = {}
        try:
            for i in self.owners:
                module = self.base.layers[i].self_attn
                originals[module] = vars(module).get("forward")
                module.forward = partial(self._attention, i)
            yield
        finally:
            for module, original in originals.items():
                if original is None:
                    del module.forward
                else:
                    module.forward = original

    def _attention(
        self, i, hidden_states, position_embeddings=None, attention_mask=None, shared_kv_states=None, **kwargs
    ):
        a = self.base.layers[i].self_attn
        field = self.fields[self.owners[i]]
        b, t, _ = hidden_states.shape
        shape = (b, t, -1, a.head_dim)
        q = a.q_proj(hidden_states)
        gate = None
        if not hasattr(a, "is_kv_shared_layer"):
            q, gate = q.view(b, t, -1, 2 * a.head_dim).chunk(2, -1)
        q = a.q_norm(q.reshape(shape)).transpose(1, 2)
        if i in self.fields:
            raw = a.k_proj(hidden_states).view(shape)
            v = raw if a.v_proj is None else a.v_proj(hidden_states).view(shape)
            if hasattr(a, "v_norm"):
                v = a.v_norm(v)
            read = field.update(a.k_norm(raw).transpose(1, 2), v.transpose(1, 2))
            if getattr(a, "store_full_length_kv", False):
                shared_kv_states["full_attention"] = read
        else:
            read = shared_kv_states["full_attention"]
        out = field.attend(q, read, a.scaling).transpose(1, 2).reshape(b, t, -1)
        if gate is not None:
            out = out * gate.reshape(b, t, -1).sigmoid()
        return a.o_proj(out), None

    def _chunk(self, ids):
        t = ids.size(-1)
        masks = {"full_attention": None, "linear_attention": None}
        if "sliding_attention" in self.base.config.layer_types:
            window = self.base.config.sliding_window
            prev = min(self.position, window - 1)
            j = torch.arange(prev + t, device=ids.device)
            i = j[-t:, None]
            masks["sliding_attention"] = ((j <= i) & (j > i - window)) if t > 1 else None
        pos = torch.arange(self.position, self.position + t, device=self.device)[None]
        result = self.base(
            input_ids=ids, use_cache=True, position_ids=pos, attention_mask=masks, **{self.cache_arg: self.cache}
        )
        self.position += t
        return result.last_hidden_state

    @torch.no_grad()
    def step(self, ids, keep=0):
        tokens = torch.as_tensor(ids, device=self.device, dtype=torch.long).view(1, -1)
        outputs = []
        with self.attached():
            start = 0
            while start < tokens.size(1):
                size = min(tokens.size(1) - start, self.cfg.prefill_chunk)
                if self.position < self.trained:
                    size = min(size, self.trained - self.position)
                if self.cfg.base == "emeans":
                    field = next(iter(self.fields.values()))
                    size = min(size, max(0, self.cfg.anchor - self.position) + field.capacity - field.n)
                states = self._chunk(tokens[:, start : start + size])
                start += size
                take = min(size, keep - (tokens.size(1) - start))
                if take > 0:
                    outputs.append(states[:, -take:])
        if outputs:
            logits = self.model.lm_head(torch.cat(outputs, 1))
            cap = getattr(self.base.config, "final_logit_softcapping", None)
            return logits if cap is None else (logits / cap).tanh() * cap


class BoundedRecallSessionTorch(RecallSession):
    def __init__(self, model, tokenizer, cfg, projections=None):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        self.projections = projections
        self.taps = residual_layers(len(_backbone(model).layers))
        self.reset()

    def reset(self):
        self.cache = self._fresh_cache()
        self.cfg, self.trained = self.cache.cfg, self.cache.trained
        self.index = ResidualBinaryIndexTorch(self.cfg, self.projections, taps=self.taps)
        self.archived_ids = []

    def _fresh_cache(self):
        return BoundedCacheTorch(self.model, self.cfg)

    def _fork(self):
        return self.cache.fork_for_readout(self.cfg.readout_window)

    @staticmethod
    def _fields(cache):
        return cache.fields.values()

    def _sync(self, *xs):
        if self.cache.device.type == "cuda":
            torch.cuda.synchronize(self.cache.device)

    def _query(self, ids):
        return extract_query_residuals_torch(self.model, ids, self.tokenizer, self.taps)

    @staticmethod
    def _memory(cache):
        return cache.memory_bytes()

    @staticmethod
    def _step(cache, ids, *, last=True):
        if not last:
            return cache.step(ids)
        return cache.step(ids, keep=1)[0, -1]

    @torch.no_grad()
    def archive(self, token_ids, chunk_size=512):
        collected = {i: [] for i in self.taps}

        def tap(i, module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            collected[i].append(h[0].detach())

        with ExitStack() as hooks:
            for i in collected:
                hooks.enter_context(self.cache.base.layers[i].register_forward_hook(partial(tap, i)))
            for part in self._chunks(token_ids, chunk_size, self.cache.position):
                self.cache.step(part)
                self.index.append(part, tuple(torch.cat(collected[i]) for i in self.taps))
                for values in collected.values():
                    values.clear()
                self.archived_ids.extend(part)

    def stream_answer(
        self,
        prompt_ids,
        *,
        max_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        seed=None,
        blocked_token=None,
        eos_ids=(),
        stats_out=None,
        explicit_query_start=None,
        prefill_chunk=None,
    ):
        from .qwen4.model import _sample_next

        stats = {} if stats_out is None else stats_out
        rng = None
        if temperature and seed is not None:
            rng = torch.Generator(device=self.cache.device).manual_seed(seed)
        if max_tokens <= 0:
            return
        branch, logits = self._prepare(prompt_ids, stats, explicit_query_start, prefill_chunk, max_tokens)
        token = None
        start = time.perf_counter()
        try:
            for i in range(max_tokens):
                if i:
                    logits = self._step(branch, [token])
                if blocked_token is not None:
                    logits[blocked_token] = -torch.inf
                token = _sample_next(logits, temperature, top_p, top_k, generator=rng)
                yield token
                if token in eos_ids:
                    break
        finally:
            stats.update(decode_tokens=i, rounds_s=time.perf_counter() - start, kv_bytes=branch.memory_bytes())


def stream_tokens_bounded(model, ids, **kwargs):
    if model.bounded_session is None:
        cfg = model.bounded_cfg or parse_bounded_kv_config(model.global_kv)
        model.bounded_session = BoundedRecallSessionTorch(model.target, model.tokenizer, cfg)
    return model.bounded_session.stream_answer(ids, **kwargs)
