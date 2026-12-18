"""Inference-only Mistral 5 Nano. All names are original consolidated tensor names.

Streams are [batch,time,streams,width]. GDP stores the transpose of vLLM's
[value,key] state, so a column of values can be advanced independently.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from runtime_mlx.mistral5.cache import MIXER_CHUNK, prefill_window, prompt_spans


@dataclass(frozen=True)
class Mistral5NanoConfig:
    dim: int
    vocab_size: int
    pattern: str
    hidden_dim: int
    heads: int
    head_dim: int
    index_heads: int
    index_dim: int
    index_topk: int
    linear_heads: int
    key_dim: int
    value_dim: int
    experts: int
    top_k: int
    latent: int
    expert_hidden: int
    sharing: tuple[str, ...] = ()
    norm_eps: float = 1e-5
    index_eps: float = 1e-6
    streams: int = 3
    max_forget: float = 0.1
    kernel: int = 4
    steps: int = 3
    decay_floor: float | None = None
    clamp: float = 16.0
    routed_scale: float = 3.16
    fp8_index: bool = False
    fp8_kv: bool = False
    mx_activations: bool = False
    mtp_layers: int = 1
    mtp_depth: int = 3
    mtp_fp8_kv: bool = False
    max_position_embeddings: int = 1048576

    def __post_init__(self):
        if not self.pattern or any(
            ch not in "M*-E"
            or (ch in "-E" and (not i or self.pattern[i - 1] not in "M*"))
            for i, ch in enumerate(self.pattern)
        ):
            raise ValueError("invalid hybrid layer pattern")
        if self.sharing and len(self.sharing) != len(self.pattern):
            raise ValueError("expected one indexer mode per sublayer")
        if not 0 < self.top_k <= self.experts or self.index_topk <= 0:
            raise ValueError("invalid top-k")

    @classmethod
    def from_params_json(cls, path):
        p = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
        g, a, m = p["gdp"], p["dsa"], p["moe"]
        w, mtp = p["residual"]["wide_residual"], p["mtp"]
        pattern = p["hybrid_layer_pattern"]
        if not (
            len(pattern) == p["n_layers"]
            and p["n_kv_heads"] == 1
            and p["nope"] == "nope"
            and p["ffn_type"] == "squared_relu"
            and not w["wide_embedding"]
            and g["n_qk_heads"] == g["n_v_heads"]
            and g["output_gate"] == "mamba2"
            and g["decay"]["activation"] == "softplus"
            and m["shortcut_moe_pos1"]
            and m["expert_latent_rms_norm"]
            and m["num_shared_experts"] == 1
            and m["renorm_strategy"] == "NORMALIZED_SIGMOID"
            and m["router_bias_space"] == "score"
            and mtp["shortcut_moe"]
            and mtp["norm_strategy"] == "megatron"
        ):
            raise ValueError("unsupported variant of the Nano architecture")
        sharing = tuple(a["sharing"].split(",")) if a.get("sharing") else ()
        return cls(
            dim=p["dim"],
            vocab_size=p["vocab_size"],
            pattern=pattern,
            hidden_dim=p["hidden_dim"],
            heads=p["n_heads"],
            head_dim=p["head_dim"],
            index_heads=a["n_heads"],
            index_dim=a["head_dim"],
            index_topk=a["topk"],
            sharing=sharing,
            linear_heads=g["n_qk_heads"],
            key_dim=g["qk_head_dim"],
            value_dim=g["v_head_dim"],
            kernel=g["conv_kernel_size"],
            steps=g["num_householder"],
            decay_floor=g["decay"]["lower_bound"],
            experts=m["num_experts"],
            top_k=m["num_experts_per_tok"],
            latent=m["expert_latent_dim"],
            expert_hidden=m["expert_hidden_dim"],
            routed_scale=m["routed_scale"],
            norm_eps=p["norm_eps"],
            index_eps=a["norm_eps"],
            streams=w["num_residuals"],
            max_forget=w["retention"]["max_forget"],
            clamp=p["squared_relu_tanh_clamp_scale"],
            fp8_index=a["fp8_indexer"],
            fp8_kv=a["fp8_kv_cache"],
            mx_activations=True,
            mtp_layers=mtp["n_layers"],
            mtp_depth=mtp["depth"],
            mtp_fp8_kv=mtp["dsa"]["fp8_kv_cache"],
            max_position_embeddings=p["max_position_embeddings"],
        )

    @property
    def blocks(self):
        # A dense FFN has its own index. E's tensors live at the preceding mixer.
        return tuple(
            (
                i,
                ch,
                self.pattern[i + 1 : i + 2]
                if self.pattern[i + 1 : i + 2] in ("-", "E")
                else "",
            )
            for i, ch in enumerate(self.pattern)
            if ch in "M*"
        )

    def index_mode(self, i):
        return self.sharing[i] if self.sharing else "full"

    @property
    def moe_indices(self):
        return tuple(i for i, _, f in self.blocks if f == "E")

    @property
    def gdp_indices(self):
        return tuple(i for i, a, _ in self.blocks if a == "M")


def rms_norm(x, weight, eps):
    z = x.float()
    return (z * torch.rsqrt(z.square().mean(-1, True) + eps) * weight.float()).to(
        x.dtype
    )


def clamped_relu2(x, scale=16.0, *, routed=False):
    # ref_m5/moe.py rounds the clamp, ref_m5/mlp.py rounds the square.
    z = torch.tanh(x.float() / scale) * scale
    if routed:
        z = z.to(x.dtype)
    return z.relu().square().to(x.dtype)


def routing(logits, bias, top_k, scale):
    scores = logits.float().sigmoid()
    # Ties favor lower expert ids in the CUDA router. Bias only affects selection.
    ids = (
        (scores + bias.float())
        .argsort(dim=-1, descending=True, stable=True)[..., :top_k]
        .contiguous()
    )
    top = scores.gather(-1, ids)
    return ids, top / top.sum(-1, True) * scale


FP4 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def dequant_mxfp4(weight, scale):
    if (
        weight.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or weight.shape != (*scale.shape[:-1], scale.size(-1) * 16)
    ):
        raise ValueError("MXFP4 needs 16 packed bytes per linear E8M0 scale")
    codes = torch.stack((weight & 15, weight >> 4), -1).reshape(*scale.shape, 32)
    values = torch.tensor(FP4, device=weight.device)[codes.long()]
    # E8M0 byte 0 is 2**-127. 255 is NaN.
    return (values * scale.view(torch.float8_e8m0fnu).float().unsqueeze(-1)).flatten(-2)


def fp8_round(x, block, scales=None):
    """E4M3 with upward power-of-two scales, or the original qscale_weight."""
    z = x.float().unflatten(-1, (-1, block))
    if scales is None:
        ratio = z.abs().amax(-1, True) / 448.0
        s = ((ratio.view(torch.int32) + 0x7FFFFF) & 0x7F800000).view(torch.float32)
        s = torch.where(s == 0, 1.0, s)
    else:
        s = scales.float().unsqueeze(-1)
    return (
        ((z / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s)
        .flatten(-2)
        .to(x.dtype)
    )


class WideResidual:
    @staticmethod
    def read(x, logit):
        factors = logit.float().sigmoid().to(x.dtype)
        # Match the fused kernel's fixed stream order. A generic batched
        # matmul can change reduction order with the prefix length or stride.
        mix = x[..., 0, :].float() * factors[0].float()
        for i in range(1, x.size(-2)):
            mix = torch.addcmul(mix, x[..., i, :].float(), factors[i].float())
        return mix.to(x.dtype)

    @staticmethod
    def write(x, update, write_logit, retention_logit, max_forget, *, fused=False):
        write = 2 * write_logit.float().sigmoid()
        keep = 1 - max_forget * (-retention_logit.float()).sigmoid()
        # The fused CUDA write accumulates both branches in float before the store.
        dtype = torch.float32 if fused else x.dtype
        return torch.addcmul(
            x.to(dtype) * keep.to(dtype)[:, None],
            update.to(dtype).unsqueeze(-2),
            write.to(dtype)[:, None],
        ).to(x.dtype)


@dataclass
class ModelState:
    position: int = 0
    cache: dict = field(default_factory=dict)
    # During CUDA graph replay, cache updates and masking use a device cursor.
    capacity: int = 0
    cursor: torch.Tensor | None = None

    def snapshot(self):
        return replace(
            self,
            cache={k: v.clone() for k, v in self.cache.items()},
            cursor=None if self.cursor is None else self.cursor.clone(),
        )

    def append(self, key, x):
        if self.capacity:
            if key not in self.cache:
                self.cache[key] = x.new_zeros(x.size(0), self.capacity, x.size(-1))
            dst = self.cache[key]
            dst.index_copy_(
                1, self.cursor + torch.arange(x.size(1), device=x.device), x
            )
            return dst
        if key in self.cache:
            x = torch.cat((self.cache[key], x), 1)
        self.cache[key] = x
        return x

    def columns(self, t, device):
        pos = self.cursor if self.capacity else self.position
        return (torch.arange(t, device=device) + pos)[None, :]

    def causal(self, t, n, device):
        return torch.arange(n, device=device) <= self.columns(t, device)[0, :, None]


class Weights:
    """Checkpoint tensors are immutable. Hooks see checkpoint names and linear inputs."""

    def __init__(self, tensors, config, *, experts=None, recurrence=None, mxfp8=False):
        self.base, self.c = tensors, config
        self.experts, self.recurrence = experts, recurrence or delta_product
        self.overrides = {}
        self.mxfp8 = mxfp8
        self.scaled = {
            k.removesuffix(".qscale_weight")
            for k in tensors
            if k.endswith(".qscale_weight")
        }
        self.on_linear = self.on_route = self.on_mixer = None

    def __getitem__(self, name):
        return self.overrides[name] if name in self.overrides else self.base[name]

    def linear(self, x, name):
        if self.on_linear is not None:
            self.on_linear(name, x)
        if self.mxfp8 and name in self.scaled:
            x = fp8_round(x, 32)
        return F.linear(x, self[name + ".weight"].to(x.dtype))

    def norm(self, x, name):
        return rms_norm(x, self[name + ".weight"], self.c.norm_eps)

    def read(self, streams, prefix, branch):
        return self.norm(
            WideResidual.read(
                streams, self[prefix + branch + "_connection.reader.read_logit"]
            ),
            prefix + branch + "_norm",
        )

    def write(self, streams, update, prefix, branch):
        writer = prefix + branch + "_connection.writer."
        return WideResidual.write(
            streams,
            update,
            self[writer + "write_logit"],
            self[writer + "discount.retention_logit"],
            self.c.max_forget,
            fused=True,
        )


def compute_log_decay(a_log, decay, dt_bias, lower_bound=None):
    g = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
    return g if lower_bound is None else g.clamp_min(lower_bound)


def delta_product(q, k, v, g, beta, state):
    """Direct FP32 recurrence. Decay once, update in order, then read once."""

    def unit(x):
        x = x.float()
        return x / (x.square().sum(-1, True) + 1e-6).sqrt()

    q = unit(q) * q.shape[-1] ** -0.5
    k = unit(k)
    out = []
    for t in range(q.size(1)):
        state = state * g[:, t, :, None, None].exp()
        for j in range(k.size(3)):
            key = k[:, t, :, j, :, None]
            error = v[:, t, :, j].float() - (state * key).sum(-2)
            state = state + key * (error * beta[:, t, :, j, None]).unsqueeze(-2)
        out.append((state * q[:, t, :, :, None]).sum(-2))
    return torch.stack(out, 1).to(v.dtype), state


class GDP(nn.Module):
    def __init__(self, w, prefix):
        super().__init__()
        self.w, self.p = w, prefix + "attention."

    def forward(self, x, state):
        w, p, c = self.w, self.p, self.w.c
        b, t, _ = x.shape
        h, k, v, r = c.linear_heads, c.key_dim, c.value_dim, c.steps
        qkv = torch.cat([w.linear(x, p + "w" + a) for a in "qkv"], -1)
        conv = torch.cat([w[p + a + "_conv1d.weight"] for a in "qkv"])
        key = p + "window"
        if key not in state.cache:
            state.cache[key] = qkv.new_zeros(b, c.kernel - 1, qkv.size(-1))
        window = state.cache[key]
        all_x = torch.cat((window, qkv), 1)
        window.copy_(all_x[:, t:])
        y = F.silu((all_x.unfold(1, c.kernel, 1).float() * conv.float()).sum(-1)).to(
            x.dtype
        )
        q, keys, vals = y.split((h * k, h * r * k, h * r * v), -1)
        g = compute_log_decay(
            w[p + "decay.A_log"],
            w.linear(x, p + "w_decay"),
            w[p + "decay.dt_bias"],
            c.decay_floor,
        )
        beta = w.linear(x, p + "w_beta").view(b, t, h, r).float().sigmoid()
        if p not in state.cache:
            state.cache[p] = x.new_zeros(b, h, k, v, dtype=torch.float32)
        acc = state.cache[p]
        y, new = w.recurrence(
            q.reshape(b, t, h, k),
            keys.reshape(b, t, h, r, k),
            vals.reshape(b, t, h, r, v),
            g,
            beta,
            acc,
        )
        if new is not acc:
            acc.copy_(new)
        # RMSNormGated(norm_before_gate=False, group_size=head_v_dim).
        z = y.float() * F.silu(w.linear(x, p + "wo_gate").float().reshape_as(y))
        z = rms_norm(z, w[p + "o_norm.weight"].view(h, v), c.norm_eps)
        return w.linear(z.flatten(-2).to(x.dtype), p + "wo")


# Size tiles from tensor shapes only, so graph capture never queries the host
# for free memory. Budget query scratch separately from the shared key cast.
_ATTENTION_WORKSPACE = 64 << 20


def _attention_tiles(b, t, per_query, per_batch=0):
    batches = max(1, _ATTENTION_WORKSPACE // max(per_batch, per_query))
    width = max(1, _ATTENTION_WORKSPACE // (min(b, batches) * per_query))
    for i in range(0, b, batches):
        yield slice(i, i + batches), (slice(j, j + width) for j in range(0, t, width))


def _index_topk(q, keys, weights, columns, topk):
    b, t, heads, d = q.shape
    n = keys.size(1)
    positions = torch.arange(n, device=q.device)
    columns = columns.expand(b, t)
    rows = []
    # Dot products, reduced scores and stable sort (values and int64 indices).
    for batch, chunks in _attention_tiles(b, t, n * (4 * heads + 16), n * d * 4):
        bank = keys[batch].float().transpose(1, 2)
        parts = []
        for chunk in chunks:
            w = weights[batch, chunk]
            dots = torch.bmm(q[batch, chunk].float().flatten(1, 2), bank)
            scores = dots.view(*w.shape, n).relu_().mul_(w[..., None]).sum(2)
            del dots
            scores.masked_fill_(positions > columns[batch, chunk, None], -torch.inf)
            # Break ties chronologically. A padded graph or a chunk crossing
            # topk must still traverse unpruned rows in their original order.
            order = scores.argsort(dim=-1, descending=True, stable=True)
            parts.append(
                torch.where(
                    columns[batch, chunk, None] < topk,
                    positions[:topk],
                    order[..., :topk],
                )
            )
            del scores, order
        rows.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=1))
    return rows[0] if len(rows) == 1 else torch.cat(rows)


def _attention(q, k, v, columns, indices):
    b, t, heads, d = q.shape
    columns = columns.expand(b, t)
    sparse = indices is not None
    n = indices.size(-1) if sparse else k.size(1)
    # Gather one selected bank at a time, shared across all query heads.
    scratch = n * (8 * heads + 1 + (d * (4 + k.element_size()) if sparse else 0))
    shared = 0 if sparse else n * d * 8
    rows = []
    for batch, chunks in _attention_tiles(b, t, scratch, shared):
        if not sparse:
            keys, values = k[batch].float(), v[batch].float()
            positions = torch.arange(n, device=q.device)
        parts = []
        for chunk in chunks:
            query = q[batch, chunk].float()
            size, width = query.shape[:2]
            end = columns[batch, chunk, None]
            if sparse:
                selected = indices[batch, chunk]
                gather = selected.reshape(size, -1, 1).expand(-1, -1, d)
                keys = k[batch].gather(1, gather).view(-1, n, d).float()
                query = query.flatten(0, 1)
                mask = selected > end
            else:
                query = query.flatten(1, 2)
                mask = positions > end
            scores = torch.bmm(query, keys.transpose(1, 2)).mul_(d**-0.5)
            scores.view(size, width, heads, n).masked_fill_(
                mask[:, :, None], -torch.inf
            )
            probs = scores.softmax(-1)
            del scores
            if sparse:
                del keys
                values = v[batch].gather(1, gather).view(-1, n, d).float()
            parts.append(torch.bmm(probs, values).view(size, width, heads * d))
            del probs
            if sparse:
                del values
        rows.append(parts[0] if len(parts) == 1 else torch.cat(parts, dim=1))
    return rows[0] if len(rows) == 1 else torch.cat(rows)


class Indexer(nn.Module):
    def __init__(self, w, prefix, config):
        super().__init__()
        self.w, self.p, self.c = w, prefix + "indexer.", config

    def norm(self, x, branch):
        p = self.p + branch
        return F.layer_norm(
            x.float(),
            (x.size(-1),),
            self.w[p + ".weight"].float(),
            self.w[p + ".bias"].float(),
            self.c.index_eps,
        ).to(x.dtype)

    def forward(self, x, state):
        c, w, p = self.c, self.w, self.p
        k = self.norm(w.linear(x, p + "wk"), "k_norm")
        if c.fp8_index:
            k = fp8_round(k, c.index_dim)
        keys = state.append(p, k)
        n = keys.size(1)
        # Every causal row is selected until the first overflow. Keep the keys.
        if n <= c.index_topk:
            return None
        q = w.linear(self.norm(x, "q_input_norm"), p + "wq_b").unflatten(
            -1, (c.index_heads, c.index_dim)
        )
        if c.fp8_index:
            q = fp8_round(q, c.index_dim)
        weights = (
            w.linear(x, p + "weights_proj").float()
            * (c.index_dim * c.index_heads) ** -0.5
        )
        return _index_topk(
            q, keys, weights, state.columns(x.size(1), x.device), c.index_topk
        )


class DSA(nn.Module):
    def __init__(self, w, prefix, mode="full", config=None):
        super().__init__()
        self.p, self.c, self.w = prefix + "attention.", config or w.c, w
        if mode not in ("full", "shared", "off"):
            raise ValueError(mode)
        self.mode = mode
        self.indexer = Indexer(w, self.p, self.c) if mode == "full" else None

    def forward(self, x, state, previous=None):
        w, p, c = self.w, self.p, self.c
        b, t, _ = x.shape
        q = w.linear(x, p + "wq").reshape(b, t, c.heads, c.head_dim)
        k, v = (w.linear(x, p + name) for name in ("wk", "wv"))
        if c.fp8_kv:
            k, v = fp8_round(k, 128), fp8_round(v, 128)
        k, v = state.append(p + "k", k), state.append(p + "v", v)
        indices = self.indexer(x, state) if self.indexer is not None else previous
        out = _attention(
            q, k, v, state.columns(t, x.device), None if self.mode == "off" else indices
        )
        return w.linear(out.to(x.dtype), p + "wo"), indices


class DenseFFN(nn.Module):
    def __init__(self, w, prefix):
        super().__init__()
        self.w, self.p = w, prefix

    def forward(self, x):
        y = clamped_relu2(self.w.linear(x, self.p + "w1"), self.w.c.clamp)
        return self.w.linear(y, self.p + "w2")


def eager_experts(w, prefix, x, ids):
    """Independent small-batch path, also accepts a single stacked float bank."""
    c = w.c

    def project(inputs, name):
        if c.mx_activations:
            inputs = fp8_round(inputs, 32)
        p = prefix + "experts."
        key = p + name + ".weight"
        if key in w.base:
            weight = w[key][ids]
        else:

            def get(i):
                n = p + str(i) + "." + name + ".weight"
                a = w[n]
                return (
                    dequant_mxfp4(a, w[n + "_scale"]) if a.dtype == torch.uint8 else a
                )

            weight = torch.stack([get(i) for i in ids.flatten().tolist()]).view(
                *ids.shape, -1, inputs.size(-1)
            )
        return (
            (weight.to(inputs.dtype).float() * inputs.float().unsqueeze(-2))
            .sum(-1)
            .to(inputs.dtype)
        )

    first = project(x.unsqueeze(-2), "w1")
    return project(clamped_relu2(first, c.clamp, routed=True), "w2")


class ShortcutMoE(nn.Module):
    def __init__(self, w, prefix):
        super().__init__()
        self.w, self.p = w, prefix
        self.shared = DenseFFN(w, prefix + "shared_experts.")

    def route(self, x):
        w, p, c = self.w, self.p, self.w.c
        logits = F.linear(x.float(), w[p + "gate.weight"].float())
        ids, weights = routing(logits, w[p + "router_biases"], c.top_k, c.routed_scale)
        if w.on_route is not None:
            w.on_route(p, ids, weights)
        return w.linear(x, p + "routed_expert_down_proj"), ids, weights

    def forward(self, shared_input, route):
        x, ids, weights = route
        w, p = self.w, self.p
        if w.experts is None:
            outputs = eager_experts(w, p, x, ids)
        else:
            outputs = w.experts(p, x, ids)
        latent = (outputs.float() * weights[..., None]).sum(-2).to(x.dtype)
        routed = w.linear(
            w.norm(latent, p + "routed_expert_norm"), p + "routed_expert_up_proj"
        )
        return routed, self.shared(shared_input)


class DecoderBlock(nn.Module):
    def __init__(self, w, i, kind, ffn):
        super().__init__()
        self.w, self.i, self.p, self.ffn = w, i, f"layers.{i}.", ffn
        self.mixer = (
            GDP(w, self.p) if kind == "M" else DSA(w, self.p, w.c.index_mode(i))
        )
        self.fp = f"layers.{i + 1}." if ffn == "-" else self.p
        if ffn == "-":
            self.mlp = DenseFFN(w, self.fp + "ffn.ffn.")
        elif ffn == "E":
            self.mlp = ShortcutMoE(w, self.p)

    def forward(self, streams, state, indices):
        w, p = self.w, self.p
        x = w.read(streams, p, "attention")
        if self.ffn == "E":
            shortcut = WideResidual.read(
                streams, w[p + "shortcut_moe_reader.read_logit"]
            )
            route = self.mlp.route(w.norm(shortcut, p + "shortcut_moe_pre_norm"))
            if w.on_mixer is not None:
                w.on_mixer(self.i, "start")
        width = getattr(state, "mixer_chunk", MIXER_CHUNK)
        if x.size(1) > max(4, width):
            # The shortcut sees the whole window. Only the mixer advances
            # through it in temporal order, using the same cache per layer.
            updates = []
            chunks = list(x.split(width, dim=1))
            if indices is None:
                indices = [None] * len(chunks)
            work = copy(state)
            for j, part in enumerate(chunks):
                start = j * width
                work.position = state.position + start
                if state.cursor is not None:
                    work.cursor = state.cursor + start
                if getattr(state, "visible", None) is not None:
                    work.visible = work.position + part.size(1)
                if isinstance(self.mixer, GDP):
                    updates.append(self.mixer(part, work))
                else:
                    result, indices[j] = self.mixer(part, work, indices[j])
                    updates.append(result)
            update = torch.cat(updates, 1)
        elif isinstance(self.mixer, GDP):
            update = self.mixer(x, state)
        else:
            update, indices = self.mixer(x, state, indices)
        if self.ffn == "E" and w.on_mixer is not None:
            w.on_mixer(self.i, "end")
        streams = w.write(streams, update, p, "attention")
        if self.ffn:
            x = w.read(streams, self.fp, "ffn")
            if self.ffn == "E":
                routed, shared = self.mlp(x, route)
                update = routed.float() + shared.float()
            else:
                update = self.mlp(x)
            streams = w.write(streams, update, self.fp, "ffn")
        return streams, indices


class MTP(nn.Module):
    """One draft step. The same draft layer is reused at each of the three depths."""

    def __init__(self, w):
        super().__init__()
        self.w = w
        c = replace(w.c, fp8_kv=w.c.mtp_fp8_kv)
        prefixes = [f"mtp_layers.{i}." for i in range(c.mtp_layers)]
        self.mixers = nn.ModuleList(DSA(w, p, config=c) for p in prefixes)
        self.moes = nn.ModuleList(ShortcutMoE(w, p) for p in prefixes)

    def forward(self, embeddings, target_hidden, state=None):
        state = state or ModelState()
        w = self.w
        pair = torch.cat(
            (w.norm(embeddings, "mtp_norm_e"), w.norm(target_hidden, "mtp_norm_h")), -1
        )
        x = w.linear(pair, "mtp_linear")
        for mixer, moe in zip(self.mixers, self.moes, strict=True):
            p = moe.p
            shortcut = w.norm(x, p + "shortcut_moe_pre_norm")
            attn, _ = mixer(w.norm(x, p + "attention_norm"), state)
            x = x + attn
            routed, shared = moe(w.norm(x, p + "ffn_norm"), moe.route(shortcut))
            x = x + (routed + shared)
        state.position += x.size(1)
        if state.cursor is not None:
            state.cursor.add_(x.size(1))
        return w.norm(x, "mtp_norm"), state


class Mistral5NanoModel(nn.Module):
    def __init__(
        self,
        config,
        weights,
        *,
        embed_store=None,
        experts=None,
        recurrence=None,
        dtype=None,
        reproducible=False,
        mxfp8=False,
    ):
        super().__init__()
        self.config = config
        self.w = Weights(
            weights, config, experts=experts, recurrence=recurrence, mxfp8=mxfp8
        )
        self.embed_store = embed_store
        self.dtype = dtype or weights["norm.weight"].dtype
        self.device = weights["norm.weight"].device
        self.reproducible = reproducible
        self.blocks = nn.ModuleList(
            DecoderBlock(self.w, *block) for block in config.blocks
        )
        self.mtp = MTP(self.w) if "mtp_linear.weight" in weights else None

    @contextmanager
    def override_weights(self, changes, *, mxfp8=None):
        old, mode = self.w.overrides, self.w.mxfp8
        for k, v in changes.items():
            if self.w[k].shape != v.shape:
                raise ValueError(f"wrong shape for {k}")
        self.w.overrides = {**old, **changes}
        if mxfp8 is not None:
            self.w.mxfp8 = mxfp8
        try:
            yield self
        finally:
            self.w.overrides, self.w.mxfp8 = old, mode

    def embed(self, ids):
        if self.embed_store is not None:
            x = self.embed_store.lookup(ids)
        else:
            x = F.embedding(ids.to(self.device), self.w["tok_embeddings.weight"])
        return x.to(device=self.device, dtype=self.dtype)

    def run_embeddings(self, x, state):
        streams = x.unsqueeze(-2).repeat(1, 1, self.config.streams, 1)
        indices = None
        for block in self.blocks:
            streams, indices = block(streams, state, indices)
        final = WideResidual.read(streams, self.w["wide_residual_readout.read_logit"])
        state.position += x.size(1)
        if state.cursor is not None:
            state.cursor.add_(x.size(1))
        return self.w.norm(final, "norm")

    def logits(self, hidden):
        # unemb_logits_in_fp32. Keep the head in FP32 at load time.
        return F.linear(hidden.float(), self.w["output.weight"].float())

    @torch.inference_mode()
    def prefill(
        self, ids, state=None, *, hidden_only=False, last_only=False, chunk_size=512
    ):
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError("expected nonempty [batch,time] tokens")
        state = state or ModelState()
        if state.position + ids.size(1) > (
            state.capacity or self.config.max_position_embeddings
        ):
            raise ValueError("context capacity exceeded")
        if state.capacity and state.cursor is None:
            state.cursor = torch.tensor(
                [state.position], device=self.device, dtype=torch.long
            )
        # Keep single-row geometry for explicit reproducibility checks.
        state.mixer_chunk = min(chunk_size, MIXER_CHUNK)
        width = 1 if self.reproducible else prefill_window(chunk_size)
        chunks = []
        embeddings = self.embed(ids)
        spans = (
            prompt_spans(ids[0].tolist(), chunk_size=width)
            if len(ids) == 1
            else (
                (j, min(ids.size(1), j + width)) for j in range(0, ids.size(1), width)
            )
        )
        for start, end in spans:
            x = embeddings[:, start:end]
            h = self.run_embeddings(x, state)
            if last_only:
                h = h[:, -1:]
            if not last_only:
                chunks.append(h if hidden_only else self.logits(h))
        if last_only:
            return (h if hidden_only else self.logits(h)), state
        return torch.cat(chunks, 1), state

    def decode(self, ids, state, *, hidden_only=False):
        return self.prefill(
            torch.as_tensor(ids).reshape(-1, 1), state, hidden_only=hidden_only
        )

    def forward(self, ids, state=None, **kwargs):
        return self.prefill(ids, state, **kwargs)
