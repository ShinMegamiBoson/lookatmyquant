"""Gemma 4 text inference and fixed-position cross-attention."""

from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn import functional as F

from runtime_mlx.gemma4 import FULL, SLIDING, VERIFY_K
from runtime_mlx.gemma4.layout import TextConfig


def cast(x, dtype):
    if dtype == torch.float16:
        x = x.float().clamp(-65504, 65504)
    return x.to(dtype)


def residual(x, update, scale=None):
    # A finite FP16 sum can overflow before a layer scalar brings it back
    # into range. Round only after both operations on older GPUs.
    y = x.float() + update.float() if x.dtype == torch.float16 else x + update
    if scale is not None:
        y = y * scale
    return cast(y, x.dtype) if x.dtype == torch.float16 else y


def rms(x, weight=None, eps=1e-6, *, serial=False):
    z = x.float()
    squares = z.square()
    if serial:
        # Match the one-token reduction tree for both head and residual norms.
        dim = 0 if z.ndim == 2 else 1
        mean = torch.cat([v.mean(-1, True) for v in squares.split(1, dim)], dim)
    else:
        mean = squares.mean(-1, True)
    z = z * torch.pow(mean + eps, -0.5)
    if weight is not None:
        z = z * weight.float()
    return cast(z, x.dtype)


@lru_cache(None)
def inv_freq(dim, theta, fraction, device):
    n = int(fraction * dim // 2)
    freq = 1.0 / (theta ** (torch.arange(0, 2 * n, 2, dtype=torch.float32) / dim))
    return F.pad(freq, (0, dim // 2 - n)).to(device)


def rotary(pos, dim, theta, fraction, dtype):
    freq = inv_freq(dim, theta, fraction, pos.device)
    angles = pos.float()[..., None] * freq
    both = torch.cat((angles, angles), -1).unsqueeze(-2)
    return both.cos().to(dtype), both.sin().to(dtype)


def apply_rope(x, trig):
    dtype = x.dtype
    if dtype == torch.float16:
        x = x.float()
    a, b = x.chunk(2, -1)
    return cast(x * trig[0] + torch.cat((-b, a), -1) * trig[1], dtype)


def attention(q, k, v, mask):
    # Gemma normalizes queries and keys and uses unit attention scaling.
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=1.0, enable_gqa=q.size(1) != k.size(1)
    )
    return out.transpose(1, 2).contiguous().flatten(-2)


def geglu(gate, up):
    return F.gelu(gate, approximate="tanh") * up


@dataclass
class Output:
    logits: torch.Tensor | None
    hidden: torch.Tensor
    shared: dict


class Weights:
    def __init__(self, state):
        self.data = {
            k.removeprefix("model.").removeprefix("language_model."): v
            for k, v in state.items()
        }
        if "embed_tokens.weight" in self.data:
            self.data.setdefault("lm_head.weight", self.data["embed_tokens.weight"])

    def __getitem__(self, name):
        return self.data[name]

    def linear(self, name, x):
        return F.linear(x, self[name])

    def embedding(self, ids):
        return F.embedding(ids, self["embed_tokens.weight"])

    def experts(self, i, x, ids, weights, observer):
        prefix = f"layers.{i}.experts."
        out = torch.zeros_like(x)
        for expert in ids.unique(sorted=True).tolist():
            # Match Transformers' order within a route and rounding before accumulation.
            slot, tok = torch.where(ids.T == expert)
            gate, up = F.linear(x[tok], self[prefix + "gate_up_proj"][expert]).chunk(
                2, -1
            )
            act = geglu(gate, up)
            mix = weights[tok, slot]
            if observer is not None:
                observer.down(i, expert, tok, act, mix)
            y = F.linear(act, self[prefix + "down_proj"][expert])
            out.index_add_(0, tok, (y * mix[:, None]).to(out.dtype))
        return out


class TextModel:
    def __init__(self, config, weights):
        self.config = (
            config if isinstance(config, TextConfig) else TextConfig.from_dict(config)
        )
        self.w = weights if hasattr(weights, "linear") else Weights(weights)

    def embed(self, ids):
        x = self.w.embedding(ids)
        if x.dtype == torch.float16:
            return cast(x.float() * self.config.hidden_size**0.5, x.dtype)
        return x * x.new_full((), self.config.hidden_size**0.5)

    def layer(
        self,
        i,
        x,
        pos,
        trig,
        shared,
        *,
        assistant=False,
        serial=False,
        cache=None,
        observer=None,
        image_blocks=None,
    ):
        c, w = self.config, self.w
        p = f"layers.{i}."
        kind = c.layer_types[i]
        dim = c.dim(kind)
        shape = (*x.shape[:2], -1, dim)

        def norm(name, z):
            return rms(z, w[p + name + ".weight"], c.rms_norm_eps, serial=serial)

        def linear(name, z):
            return w.linear(p + name + ".weight", z)

        def observe(name, z):
            if observer is not None:
                observer.add(i, name, z)

        h = norm("input_layernorm", x)
        observe("attn_in", h)
        q = linear("self_attn.q_proj", h).view(shape)
        q = apply_rope(norm("self_attn.q_norm", q), trig).transpose(1, 2)
        if assistant and callable(shared):
            h = shared(kind, q)
        elif assistant:
            k, v = shared[kind]
            if kind == SLIDING and k.size(2) > c.sliding_window + 1:
                mask = (
                    torch.arange(k.shape[2], device=k.device)[None, :]
                    >= k.shape[2] - c.sliding_window - 1
                )
            else:
                mask = None
            h = attention(q, k, v, mask)
        else:
            raw = linear("self_attn.k_proj", h).view(shape)
            val = raw if kind == FULL else linear("self_attn.v_proj", h).view(shape)
            k = apply_rope(norm("self_attn.k_norm", raw), trig).transpose(1, 2)
            v = rms(val, eps=c.rms_norm_eps, serial=serial).transpose(1, 2)
            if cache is None:
                key_pos = pos
            else:
                k, v, key_pos = cache.update(i, pos, k, v)
            shared[kind] = (k, v)
            query, key = pos[:, :, None], key_pos[:, None, :]
            mask = key <= query
            if kind == SLIDING:
                if image_blocks is not None:
                    group = image_blocks[:, pos[0], None]
                    key_group = image_blocks[:, key_pos[0].clamp_min(0)]
                    mask = mask | ((group >= 0) & (group == key_group[:, None, :]))
                # The window bounds the past, including within an image. All
                # later patches in the same image remain visible.
                mask = mask & (key > query - c.sliding_window)
            mask = (mask & (key >= 0))[:, None]
            if serial:
                # Multi-query SDPA rounds differently on H100. Keep projections
                # batched and give each query the decode reduction and its mask.
                h = torch.cat(
                    [
                        attention(qi.contiguous(), k, v, mi)
                        for qi, mi in zip(q.split(1, 2), mask.split(1, 2), strict=True)
                    ],
                    1,
                )
            else:
                h = attention(q, k, v, mask)
        observe("attn_out", h)
        x = residual(x, norm("post_attention_layernorm", linear("self_attn.o_proj", h)))
        h = norm("pre_feedforward_layernorm", x)
        observe("mlp_in", h)
        act = geglu(linear("mlp.gate_proj", h), linear("mlp.up_proj", h))
        observe("mlp_down", act)
        h = linear("mlp.down_proj", act)
        if not assistant:
            h = norm("post_feedforward_layernorm_1", h)
            flat = x.flatten(0, 1)
            r = (
                rms(flat, eps=c.rms_norm_eps, serial=serial)
                * w[p + "router.scale"]
                * (c.hidden_size**-0.5)
            )
            # Keep the unpacked router's reduction independent of verification width.
            scores = (
                torch.cat([linear("router.proj", row) for row in r.split(1)])
                if serial
                else linear("router.proj", r)
            )
            prob = scores.softmax(-1, dtype=torch.float32)
            weights, ids = prob.topk(c.top_k_experts, -1)
            weights = (weights / weights.sum(-1, True)) * w[
                p + "router.per_expert_scale"
            ][ids]
            e = norm("pre_feedforward_layernorm_2", flat)
            observe("moe_in", e)
            y = w.experts(i, e, ids, weights, observer)
            h = residual(h, norm("post_feedforward_layernorm_2", y.view_as(x)))
        return residual(x, norm("post_feedforward_layernorm", h), w[p + "layer_scalar"])

    def head(self, h):
        logits = self.w.linear("lm_head.weight", h)
        cap = self.config.final_logit_softcapping
        if cap is not None and logits.dtype == torch.float16:
            return cast(torch.tanh(logits.float() / cap) * cap, logits.dtype)
        return logits if cap is None else torch.tanh(logits / cap) * cap

    def forward(
        self,
        ids=None,
        *,
        embeds=None,
        cache=None,
        shared=None,
        position=None,
        observer=None,
        hidden_only=False,
        image_blocks=None,
        layers=None,
    ):
        assistant = shared is not None
        if assistant:
            x = self.w.linear("pre_projection.weight", embeds)
        else:
            x = self.embed(ids) if embeds is None else embeds
            shared = {}
        if position is None:
            position = torch.arange(x.shape[1], device=x.device)[None]
            if cache is not None:
                position = position + cache.start
        c = self.config
        serial = (
            cache is not None
            and x.is_cuda
            and not hidden_only
            and x.size(0) == 1
            and 1 < x.size(1) <= VERIFY_K + 1
        )
        angles = {
            k: rotary(position, c.dim(k), *c.rope(k), x.dtype)
            for k in set(c.layer_types)
        }
        for i, k in enumerate(c.layer_types):
            if layers is not None and i not in layers:
                continue
            x = self.layer(
                i,
                x,
                position,
                angles[k],
                shared,
                assistant=assistant,
                serial=serial,
                cache=cache,
                observer=observer,
                image_blocks=image_blocks,
            )
        x = rms(x, self.w["norm.weight"], c.rms_norm_eps, serial=serial)
        if observer is not None:
            observer.add(None, "head", x)
        h = self.w.linear("post_projection.weight", x) if assistant else x
        return Output(None if hidden_only else self.head(x), h, shared)

    def draft(
        self,
        target,
        last_id,
        hidden,
        shared,
        position,
        steps,
        *,
        sample=False,
        generator=None,
        eos=(),
    ):
        """The Gemma generator reuses one target position for the whole draft."""
        pos = torch.full((1, 1), position, device=hidden.device, dtype=torch.long)
        tokens, logits = [], []
        for _ in range(steps):
            pair = torch.cat((target.embed(last_id), hidden), -1)
            out = self.forward(embeds=pair, shared=shared, position=pos)
            hidden = out.hidden
            scores = out.logits[:, 0]
            last_id = (
                torch.multinomial(scores.float().softmax(-1), 1, generator=generator)
                if sample
                else scores.argmax(-1, keepdim=True)
            )
            logits.append(out.logits)
            tokens.append(last_id)
            if eos and int(last_id.item()) in eos:
                break
        return torch.cat(tokens, 1), torch.cat(logits, 1), hidden
