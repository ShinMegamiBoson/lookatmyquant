"""DeepSeek V4.1 Flash. The same layer equations drive PyTorch and native MLX."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class DeepSeekV41Config:
    dim: int = 5120
    vocab_size: int = 129280
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_heads: int = 64
    head_dim: int = 512
    qk_rope_head_dim: int = 64
    q_lora_rank: int = 1280
    o_lora_rank: int = 1024
    o_groups: int = 8
    norm_eps: float = 1e-20
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    n_activated_experts: int = 6
    score_func: str = "sqrtsoftplus"
    topk_method: str = "noaux_tc"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    window_size: int = 128
    compress_ratios: tuple = (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * 3
    kv_source_layer_ids: tuple = (2, 8, 14, 20)
    index_source_layer_ids: tuple = (2, 8, 14, 20, 24, 28, 32, 36)
    candidate_source_layer_id: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    rope_theta: float = 10000
    compress_rope_theta: float = 160000
    original_seq_len: int = 65536
    rope_factor: float = 16
    beta_fast: int = 32
    beta_slow: int = 1
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1.0e-6
    engram_layer_ids: tuple = ()
    engram_num_embeddings: tuple = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    n_mtp_layers: int = 0
    dspark_block_size: int = 0
    dspark_target_layer_ids: tuple = ()
    dspark_noise_token_id: int = 0
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0
    max_batch_size: int = 8
    max_seq_len: int = 4096
    temperature: float = 0.0
    dtype: str = "bf16"
    expert_dtype: str | None = "fp4"
    image_token_id: int = 129264
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    vision_max_wh_ratio: int | None = None

    def __post_init__(self):
        for f in fields(self):
            if isinstance(getattr(self, f.name), list):
                setattr(self, f.name, tuple(getattr(self, f.name)))
        if self.dspark_block_size and not self.n_mtp_layers:
            self.n_mtp_layers = len(self.compress_ratios) - self.n_layers
        if self.n_shared_experts != 1 or self.n_heads % self.o_groups:
            raise ValueError("expected one shared expert and equal output groups")
        if self.score_func != "sqrtsoftplus" or self.topk_method != "noaux_tc":
            raise ValueError("unsupported router")
        last = None
        for i in range(self.n_layers):
            r = self.compress_ratios[i]
            if i in self.kv_source_layer_ids:
                if not r or i not in self.index_source_layer_ids:
                    raise ValueError("compressed KV owners must also publish an index")
                last = r
            if r and last != r:
                raise ValueError(f"no matching compressed source at layer {i}")

    @classmethod
    def from_hf_config(cls, path_or_dict):
        d = path_or_dict
        if isinstance(d, (str, Path)):
            d = json.loads(Path(d).read_text())
        aliases = {
            "hidden_size": "dim",
            "moe_intermediate_size": "moe_inter_dim",
            "num_hidden_layers": "n_layers",
            "num_attention_heads": "n_heads",
            "rms_norm_eps": "norm_eps",
            "rope_head_dim": "qk_rope_head_dim",
            "num_experts_per_tok": "n_activated_experts",
            "routed_scaling_factor": "route_scale",
            "scoring_func": "score_func",
            "sliding_window": "window_size",
            "engram_pad_token_id": "engram_pad_id",
            "kv_source_layers": "kv_source_layer_ids",
            "index_source_layers": "index_source_layer_ids",
            "candidate_source_layer": "candidate_source_layer_id",
            "max_position_embeddings": "max_seq_len",
            "num_nextn_predict_layers": "n_mtp_layers",
            "dspark_num_experts_per_tok": "dspark_n_activated_experts",
        }
        t = d.get("text_config", d)
        opts = {aliases.get(k, k): v for k, v in t.items()}
        for k, v in t.get("rope_scaling", {}).items():
            opts[
                {
                    "factor": "rope_factor",
                    "original_max_position_embeddings": "original_seq_len",
                }.get(k, k)
            ] = v
        for k, v in d.get("vision_config", {}).items():
            name = {
                "intermediate_size": "inter_dim",
                "max_image_tokens": "max_n_token",
            }.get(k, aliases.get(k, k))
            opts["vision_" + name] = v
        if "quantization_config" in d:
            q = d["quantization_config"]
            opts.update(dtype=q["quant_method"], expert_dtype=q["expert_dtype"])
        if "image_token_id" in d:
            opts["image_token_id"] = d["image_token_id"]
        return cls(**{k: v for k, v in opts.items() if k in cls.__dataclass_fields__})

    rope_head_dim = property(lambda self: self.qk_rope_head_dim)
    kv_source_layers = property(lambda self: self.kv_source_layer_ids)
    index_source_layers = property(lambda self: self.index_source_layer_ids)
    candidate_source_layer = property(lambda self: self.candidate_source_layer_id)
    vision_enabled = property(lambda self: self.vision_n_layers > 0)

    def get_moe_config(self, i):
        if i < self.n_layers:
            return self.n_routed_experts, self.n_activated_experts
        return (
            self.dspark_n_routed_experts or self.n_routed_experts,
            self.dspark_n_activated_experts or self.n_activated_experts,
        )


FP4 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


class TensorOps:
    """Backend-independent reductions. Reproducible mode uses a fixed addition tree.

    In this mode exp is range-reduced to [-1/32, 1/32] before evaluating
    its polynomial. It avoids backend-specific fast transcendental functions.
    """

    multi_device = False
    triton = fast_bf16 = False

    def sum(self, x, axis=-1, keep=False):
        if not self.repro:
            return x.sum(axis=axis, keepdims=keep)
        x = x.swapaxes(axis, -1)
        if x.shape[-1] == 0:
            return (
                x.sum(axis=-1, keepdims=keep).swapaxes(axis, -1)
                if keep
                else x.sum(axis=-1)
            )
        while x.shape[-1] > 1:
            half = x.shape[-1] // 2
            z = x[..., :half] + x[..., half : 2 * half]
            x = self.cat((z, x[..., -1:]), -1) if x.shape[-1] % 2 else z
        return x.swapaxes(axis, -1) if keep else x.swapaxes(axis, -1).squeeze(axis)

    def dot(self, a, b):
        """...mk times ...nk transposed."""
        if not self.repro:
            return a @ b.swapaxes(-1, -2)
        # Bound temporaries for both vocabulary and sparse attention projections.
        width = max(1, (1 << 23) // max(1, math.prod(a.shape)))
        if b.shape[-2] > width:
            return self.cat(
                [
                    self.dot(a, b[..., i : i + width, :])
                    for i in range(0, b.shape[-2], width)
                ],
                -1,
            )
        return self.sum(a[..., :, None, :] * b[..., None, :, :])

    def exp_neg(self, x):
        if not self.repro:
            return self.xp.exp(x)
        # Integer multiples of 1/16 are exact in FP32.
        i = self.cast(self.xp.round(self.clip(-x, 0, 88) * 16), self.int)
        r = x + self.float(i) * 0.0625
        r = self.xp.where(x < -88, 0.0, r)
        p = 1 + r * (1 + r * (0.5 + r * (1 / 6 + r * (1 / 24 + r / 120))))
        return self.xp.where(x < -88, 0.0, self.exp_table[i] * p)

    def sigmoid(self, x):
        if not self.repro:
            return self.xp.sigmoid(x)
        e = self.exp_neg(-self.xp.abs(x))
        return self.xp.where(x < 0, e, 1.0) / (1 + e)

    def softplus(self, x):
        if not self.repro:
            return self.native_softplus(x)
        # log1p(e) = 2 atanh(e / (2+e)), e in [0,1].
        e = self.exp_neg(-self.xp.abs(x))
        v = e / (2 + e)
        y = v * v
        p = 1 / 17
        for j in range(15, 0, -2):
            p = 1 / j + y * p
        return self.clip(x, 0, None) + 2 * v * p

    def softmax(self, x, axis=-1):
        if not self.repro:
            return self.xp.softmax(x, axis=axis)
        y = self.exp_neg(x - self.amax(x, axis, True))
        return y / self.sum(y, axis, True)

    def rsqrt(self, x):
        return 1 / self.xp.sqrt(x) if self.repro else self.xp.rsqrt(x)

    def norm(self, x, w, eps):
        y = self.float(x)
        return self.cast(
            y * self.rsqrt(self.sum(y * y, -1, True) / x.shape[-1] + eps) * w, x.dtype
        )

    def sinkhorn(self, mix, scale, base, h, iters, eps):
        pre = self.sigmoid(mix[..., :h] * scale[0] + base[:h]) + eps
        post = 2 * self.sigmoid(mix[..., h : 2 * h] * scale[1] + base[h : 2 * h])
        a = mix[..., 2 * h :] * scale[2] + base[2 * h :]
        comb = self.softmax(a.reshape(*a.shape[:-1], h, h)) + eps
        comb = comb / (self.sum(comb, -2, True) + eps)
        for _ in range(iters - 1):
            comb = comb / (self.sum(comb, -1, True) + eps)
            comb = comb / (self.sum(comb, -2, True) + eps)
        return pre, post, comb

    def candidate_blocks(self, scores, lens, count, size):
        width = scores.shape[-1]
        if width <= size * count:
            return self.broadcast(
                self.arange(width) // size <= (lens - 1) // size, scores.shape
            )
        pad = -width % size
        if pad:
            scores = self.cat(
                (scores, self.full((*scores.shape[:-1], pad), -math.inf, scores.dtype)),
                -1,
            )
        s = self.amax(scores.reshape(*scores.shape[:-1], -1, size), -1, False)
        s = self.xp.where(self.arange(s.shape[-1]) == (lens - 1) // size, math.inf, s)
        idx = self.topk(s, count)
        keep = self.scatter_mask(s, idx)
        return keep[..., self.arange(width) // size]

    def sparse(self, q, selected, valid, sink):
        # selected is the gathered sparse subset [batch, length, positions, width].
        score = self.dot(self.float(q), self.float(selected)) * q.shape[-1] ** -0.5
        score = self.xp.where(valid[..., None, :], score, -math.inf)
        den = self.cat(
            (score, self.broadcast(sink[None, None, :, None], (*score.shape[:-1], 1))),
            -1,
        )
        p = self.softmax(den)[..., :-1]
        return self.cast(self.dot(p, self.float(selected).swapaxes(-1, -2)), q.dtype)


class ExpertBank:
    """Override get to return the active expert's three projections, in w1,w2,w3 order."""

    threshold = None
    stock = False
    routed = expanded = 0

    def get(self, layer_id, expert_id, expand=False):
        raise NotImplementedError


class _Cache:
    """Append-only blocks with logical offsets. Rejected speculative tails can be overwritten."""

    def __init__(self, ops, limit):
        self.ops, self.limit = ops, limit
        self.data = None

    def append(self, start, x):
        end = start + x.shape[1]
        if self.data is None or self.data.shape[1] < end:
            cap = min(self.limit, max(16, 1 << (end - 1).bit_length()))
            data = self.ops.full((len(x), cap, x.shape[-1]), 0, x.dtype)
            if start:
                data[:, :start] = self.data[:, :start]
            self.data = data
        self.data[:, start:end] = x


class DeepSeekCore:
    """All state belongs to one request stream. No global attention buffers."""

    def setup(
        self,
        config,
        ops,
        weights,
        devices,
        expert_bank,
        embed,
        engrams,
        token_map,
        tokenizer,
        kv_dtype,
    ):
        self.config, self.ops, self.weights = config, ops, weights
        self.devices, self.expert_bank = devices, expert_bank
        self.embed_store, self.engram_stores = embed, engrams or {}
        if kv_dtype not in ("fp4", "bf16"):
            raise ValueError("kv_dtype must be fp4 or bf16")
        self.kv_dtype = kv_dtype
        self.engram_hash = (
            ops.hash_state(config, tokenizer=tokenizer, token_map=token_map)
            if config.engram_layer_ids
            else None
        )
        self.angles = {}
        self.reset_cache()

    def reset_cache(self):
        self._verify_tail = None
        self.cache = {}
        self.position = 0
        self.batch = None

    def _weight(self, name):
        if name in getattr(self, "dense", {}):
            return self.decode_dense(name, slice(None))
        w = self.weights[name + ".weight"]
        s = self.weights.get(name + ".scale")
        if s is not None:
            return (
                self.ops.fp4decode(w, s)
                if w.shape[-1] == s.shape[-1] * 16
                else self.ops.fp8decode(w, s)
            )
        return w

    def _linear(self, name, x):
        o = self.ops
        if (
            name == "head"
            and o.fast_bf16
            and "head.weight" in self.weights
            and self.weights["head.weight"].dtype == o.bf16
        ):
            return o.linear(x.bfloat16(), self.weights["head.weight"]).float()
        if (
            ".ffn.experts." in name
            and name.startswith("layers.")
            and name + ".weight" not in self.weights
        ):
            _, layer, _, _, expert, proj = name.split(".")
            pair = self.expert_bank.mxfp4[int(layer)][int(proj[1]) - 1]
            w, s = (part[int(expert)] for part in pair)
            return o.cast(o.dot(o.float(o.fp8(x)), o.fp4decode(w, s)), x.dtype)
        if name + ".scale" in self.weights and not name.endswith(".wo_a"):
            if (
                o.triton
                and x.dtype == o.bf16
                and self.weights[name + ".weight"].shape[-1] == x.shape[-1]
            ):
                return o.fast.triton_fp8_linear(
                    x,
                    self.weights[name + ".weight"],
                    self.weights[name + ".scale"],
                    quantize_input=True,
                )
            x = o.fp8(x)
        if name in getattr(self, "dense", {}):
            m, n = self.dense[name]["shape"]
            chunk = max(1, (1 << 22) // n)
            out = []
            for start in range(0, m, chunk):
                w = self.decode_dense(name, slice(start, start + chunk))
                out.append(o.dot(o.float(x), w))
                if m > chunk:
                    o.materialize(out[-1])
            return o.cast(o.cat(out, -1), x.dtype)
        w = self._weight(name)
        if o.fast_bf16 and x.dtype == w.dtype == o.bf16 and w.ndim == 2:
            return o.linear(x, w)
        return o.cast(o.dot(o.float(x), o.float(w)), x.dtype)

    def _norm(self, name, x):
        return self.ops.norm(x, self.weights[name + ".weight"], self.config.norm_eps)

    def _embed(self, tokens):
        o = self.ops
        if self.embed_store is not None:
            return o.array(self.embed_store(tokens), o.dtype)
        return o.cast(self.weights["embed.weight"][o.array(tokens, o.int)], o.dtype)

    def _engram(self, name, x, ids, rows, mask):
        o, c = self.ops, self.config
        if rows is None:
            idx = o.array(ids, o.int)
            w = self.weights[name + ".embed.weight"][idx]
            if name + ".embed.scale" in self.weights:
                s = self.weights[name + ".embed.scale"][idx]
                w = o.engram_decode(w, s, c.engram_head_dim)
        else:
            w = o.array(rows.result(), o.dtype)
        kv = self._linear(name + ".wkv", o.cast(w.reshape(*x.shape[:2], -1), o.dtype))
        k = o.float(kv[..., : -c.dim]).reshape(x.shape)
        v = o.float(kv[..., -c.dim :])
        w = o.float(self.weights[name + ".q_weight"]) * o.float(
            self.weights[name + ".k_weight"]
        )
        h = o.float(x)
        inv = o.rsqrt(o.sum(h * h) / c.dim + c.norm_eps) * o.rsqrt(
            o.sum(k * k) / c.dim + c.norm_eps
        )
        dot = o.sum(h * w * k) * inv * c.dim**-0.5
        mag = o.xp.sqrt(o.clip(o.xp.abs(dot), 1.0e-6, None))
        gate = o.sigmoid(o.xp.where(dot < 0, -mag, mag))
        if mask is not None:
            gate = o.xp.where(mask[..., None], gate, 0.0)
        return o.cast(h + gate[..., None] * v[..., None, :], x.dtype)

    def _rope(self, x, pos, compressed, stride=1, inverse=False):
        c, o = self.config, self.ops
        rd = c.rope_head_dim
        key = (o.device, compressed, pos, x.shape[1], stride)
        if key not in self.angles:
            # Shared positions are computed once in FP32, including on Metal.
            freq = o.freqs(
                rd,
                c.compress_rope_theta if compressed else c.rope_theta,
                c.original_seq_len if compressed else 0,
                c.rope_factor,
                c.beta_fast,
                c.beta_slow,
            )
            angle = (pos + stride * o.xp.arange(x.shape[1]))[:, None] * freq
            self.angles[key] = (o.array(o.xp.cos(angle)), o.array(o.xp.sin(angle)))
        cos, sin = self.angles[key]
        if x.ndim == 4:
            cos, sin = cos[:, None], sin[:, None]
        if inverse:
            sin = -sin
        a, b = o.float(x[..., -rd::2]), o.float(x[..., -rd + 1 :: 2])
        z = o.stack((a * cos - b * sin, a * sin + b * cos), -1).reshape(
            *x.shape[:-1], rd
        )
        return o.cat((x[..., :-rd], o.cast(z, x.dtype)), -1)

    def _append(self, key, start, vals):
        if key not in self.cache:
            self.cache[key] = _Cache(self.ops, self.config.max_seq_len)
        self.cache[key].append(start, vals)

    def _compress(self, name, x, pos, ratio):
        o = self.ops
        if ratio == 1:
            z = self._linear(name + ".wkv", x)
        else:
            a = self._linear(name + ".wkv", o.float(x))
            b = self._linear(name + ".wgate", o.float(x))
            if pos % ratio:
                u, v = self.cache[name]
                a, b = o.cat((u, a), 1), o.cat((v, b), 1)
            if self._verify_tail is not None:
                self._verify_tail[name] = (a, b)
            end = a.shape[1] // ratio * ratio
            self.cache[name] = (a[:, end:], b[:, end:])
            if not end:
                return None
            shape = (len(x), -1, ratio, a.shape[-1])
            z = o.sum(
                a[:, :end].reshape(shape) * o.softmax(b[:, :end].reshape(shape), 2), 2
            )
        return self._norm(name + ".norm", o.cast(z, x.dtype))

    def _index(self, name, x, qr, latent, pos, ratio, i, shared):
        c, o = self.config, self.ops
        end = (pos + x.shape[1]) // ratio
        if not end:
            shared["idx"] = o.full((*x.shape[:2], 0), -1, o.int)
            return
        if latent is not None:
            k = self._norm(name + ".k_norm", self._linear(name + ".wk", latent))
            k = self._rope(k, pos // ratio * ratio, True, ratio)
            k = o.cast(o.fp4decode(*o.fp4pack(k, 32)), x.dtype)
            self._append(name, pos // ratio, k)
        if i in c.kv_source_layer_ids:
            shared["keys"] = self.cache[name].data[:, :end]
        q = self._linear(name + ".wq_b", qr).reshape(
            *x.shape[:2], c.index_n_heads, c.index_head_dim
        )
        q = self._rope(q, pos, True)
        q = o.cast(o.fp4decode(*o.fp4pack(q, 32)), x.dtype)
        w = self._linear(name + ".weights_proj", x) * (
            c.index_head_dim**-0.5 * c.index_n_heads**-0.5
        )
        dots = o.dot(o.float(q), o.float(shared["keys"][:, None, :, :]))
        scores = o.sum(o.clip(o.cast(dots, x.dtype), 0, None) * w[..., None], 2)
        lens = ((o.arange(x.shape[1]) + pos + 1) // ratio)[:, None]
        if self._verify_tail is not None and o.multi_device and x.device.type == "cpu":
            return self._prefix_index_cpu(scores, lens, i, shared)
        scores = o.xp.where(o.arange(end) < lens, scores, -math.inf)
        if i == c.candidate_source_layer_id:
            shared["candidates"] = o.candidate_blocks(
                scores, lens, c.candidate_topk_blocks, c.candidate_block_size
            )
        elif 0 <= c.candidate_source_layer_id < i:
            scores = o.xp.where(shared["candidates"], scores, -math.inf)
        idx = o.sort(o.topk(scores, min(c.index_topk, end)))
        shared["idx"] = o.cast(o.xp.where(idx < lens, idx, -1), o.int)

    def _compressed_kv(self, name, x, qr, pos, i, shared):
        c, o = self.config, self.ops
        ratio = c.compress_ratios[i]
        source = i in c.kv_source_layer_ids
        latent = self._compress(name + ".compressor", x, pos, ratio) if source else None
        if i in c.index_source_layer_ids:
            self._index(name + ".indexer", x, qr, latent, pos, ratio, i, shared)
        if source:
            if latent is not None:
                start = pos // ratio
                kv = self._rope(latent, start * ratio, True, ratio)
                if self.kv_dtype == "fp4":
                    bits, s = o.fp4pack(kv, 16)
                    self._append(name + ".compressed", start, bits)
                    self._append(name + ".compressed.scales", start, s)
                else:
                    self._append(name + ".compressed", start, o.cast(kv, o.bf16))
            shared["kv"] = name + ".compressed"
        idx = shared["idx"]
        if not idx.shape[-1]:
            return None, idx
        # Decompress only selected rows, never the whole long-context cache.
        key = shared["kv"]
        at = o.arange(len(x))[:, None, None], o.clip(idx, 0, None)
        source_data = self.cache[key].data
        if o.triton and source_data.device == o.device:
            scales = (
                self.cache[key + ".scales"].data if self.kv_dtype == "fp4" else None
            )
            return (source_data, scales), idx
        if o.multi_device and source_data.device != o.device:
            at = tuple(t.to(source_data.device) for t in at)
        vals = o.move(source_data[at], o.device)
        if self.kv_dtype == "fp4":
            scales = o.move(self.cache[key + ".scales"].data[at], o.device)
            vals = o.fp4decode(vals, scales, 16)
        return o.cast(vals, x.dtype), idx

    def _window(self, name, x, pos, compressed):
        c, o = self.config, self.ops
        kv = self._norm(name + ".kv_norm", self._linear(name + ".wkv", x))
        kv = self._rope(kv, pos, compressed)
        kv = o.fp8(kv) if self.kv_dtype == "fp4" else o.cast(kv, o.bf16)
        if pos:
            kv = o.cat((self.cache[name], kv), 1)
        if self._verify_tail is not None:
            self._verify_tail[name] = kv
        self.cache[name] = o.compact(kv[:, -c.window_size :])
        return o.cast(kv, x.dtype)

    def _attention(self, name, x, pos, i, shared, main_x=None):
        o, c = self.ops, self.config
        batch, length = x.shape[:2]
        draft = main_x is not None
        compressed = not draft and c.compress_ratios[i] > 0
        if draft:
            hist = self._window(name, main_x, pos, False)[:, -c.window_size :]
            if pos == 0:
                return x
            pos += main_x.shape[1]
        qr = self._norm(name + ".q_norm", self._linear(name + ".wq_a", x))
        q = self._linear(name + ".wq_b", qr).reshape(
            batch, length, c.n_heads, c.head_dim
        )
        q = self._rope(q, pos, compressed)
        sink = self.weights[name + ".attn_sink"]
        if draft:
            k = self._norm(name + ".kv_norm", self._linear(name + ".wkv", x))
            k = self._rope(k, pos, False)
            kv = o.cat((hist, o.fp8(k) if self.kv_dtype == "fp4" else k), 1)
            idx = o.broadcast(o.arange(kv.shape[1]), (batch, length, kv.shape[1]))
            y = o.attend(q, kv, idx, sink)
        else:
            kv = self._window(name, x, pos, compressed)
            end = o.arange(length)[:, None] + kv.shape[1] - length
            idx = o.clip(end + 1 - c.window_size, 0, None) + o.arange(
                min(c.window_size, kv.shape[1])
            )
            idx = o.broadcast(o.xp.where(idx <= end, idx, -1), (batch, *idx.shape))
            extra = None
            if compressed:
                extra, ci = self._compressed_kv(name, x, qr, pos, i, shared)
            if extra is None:
                y = o.attend(q, kv, idx, sink)
            elif isinstance(extra, tuple):
                y = o.fast.triton_sparse_attn(q, kv, idx, sink, extra[0], ci, extra[1])
            else:
                window = kv[o.arange(batch)[:, None, None], o.clip(idx, 0, None)]
                y = o.sparse(
                    q, o.cat((window, extra), 2), o.cat((idx >= 0, ci >= 0), 2), sink
                )
        y = self._rope(y, pos, compressed, inverse=True).reshape(
            batch, length, c.o_groups, -1
        )
        y = o.fp8(y)
        if hasattr(self, "observe_wo"):
            self.observe_wo(name + ".wo_a", y)
        y = self._grouped_projection(name + ".wo_a", y)
        return self._linear(
            name + ".wo_b", o.cast(y.reshape(batch, length, -1), x.dtype)
        )

    def _grouped_projection(self, name, x):
        c, o = self.config, self.ops
        w = self._weight(name).reshape(c.o_groups, c.o_lora_rank, -1)
        if o.fast_bf16 and x.dtype == o.bf16:
            return o.xp.einsum("blgd,grd->blgr", x, w.bfloat16())
        return o.dot(o.float(x).swapaxes(1, 2), o.float(w)).swapaxes(1, 2)

    def _expert(self, prefix, x, weights=None, matrices=None):
        o, c = self.ops, self.config

        def linear(j, v):
            if matrices is None:
                return self._linear(prefix + f".w{j + 1}", v)
            if self.expert_bank.stock:
                v = o.fp8(v)
            return o.cast(
                o.dot(o.float(v), o.float(o.cast(matrices[j], v.dtype))), v.dtype
            )

        gate = o.float(linear(0, x))
        up = o.float(linear(2, x))
        if c.swiglu_limit > 0:
            gate = o.clip(gate, None, c.swiglu_limit)
            up = o.clip(up, -c.swiglu_limit, c.swiglu_limit)
        v = (gate * o.sigmoid(gate)) * up
        if weights is not None:
            v = v * weights
        return linear(1, o.cast(v, x.dtype))

    def _moe(self, prefix, x, i, image_mask):
        c, o = self.config, self.ops
        shape = x.shape
        x = x.reshape(-1, c.dim)
        gate = prefix + ".gate"
        topk = c.get_moe_config(i)[1]
        z = self._linear(gate, o.float(x)) / c.gate_temp
        scores = o.xp.sqrt(o.softplus(z))
        bias = self.weights[gate + ".bias"]
        if image_mask is not None and gate + ".bias_vl" in self.weights:
            bias = o.xp.where(
                image_mask.reshape(-1, 1), self.weights[gate + ".bias_vl"], bias
            )
        if o.triton and o.fast.serial_rows.get():
            routes = [o.topk(row + bias, topk) for row in scores.split(1)]
            indices = o.cat(routes)
        else:
            indices = o.topk(scores + bias, topk)
        weights = o.take(scores, indices)
        if c.norm_topk_prob and topk > 1:
            denom = (
                o.cat([o.sum(row, -1, True) for row in weights.split(1)])
                if o.triton and o.fast.serial_rows.get()
                else o.sum(weights, -1, True)
            )
            weights = weights / (denom + 1.0e-20)
        weights = weights * c.route_scale
        bank = self.expert_bank if i < c.n_layers else None
        if i >= c.n_layers and o.triton and hasattr(self, "draft_experts"):
            y = self.draft_experts(i - c.n_layers, x, indices, weights)
            y = y + o.float(self._expert(prefix + ".shared_experts", x))
            return o.cast(y.reshape(shape), x.dtype)
        # Group by expert *and* threshold decision. A prefill may use the
        # same expert in both forms. Transfer only the small dispatch list.
        flags = (
            (weights > bank.threshold) if bank and bank.threshold is not None else None
        )
        if o.triton and x.dtype == o.bf16 and bank is not None:
            y = None
            if hasattr(bank, "train_routed") and o.xp.is_grad_enabled():
                y = bank.train_routed(i, x, indices, weights, flags)
            elif i in getattr(bank, "mxfp4", {}):
                w1, w2, w3 = bank.mxfp4[i]
                y = o.fast.triton_mxfp4_moe_forward(
                    x,
                    *w1,
                    *w3,
                    *w2,
                    indices,
                    weights,
                    c.swiglu_limit,
                    observe=(lambda v, w: self.observe_down(i, v, w))
                    if hasattr(self, "observe_down")
                    else None,
                )
            elif hasattr(bank, "forward_routed"):
                y = bank.forward_routed(i, x, indices, weights, flags)
            if y is not None:
                bank.routed += indices.numel()
                y = y + o.float(self._expert(prefix + ".shared_experts", x))
                return o.cast(y.reshape(shape), x.dtype)
        route = o.cast(indices, o.int) * 2
        if flags is not None:
            route = route + o.cast(flags, o.int)
        groups = {}
        for row, ids in enumerate(o.host(route).tolist()):
            for col, key in enumerate(ids):
                groups.setdefault(key, ([], []))
                groups[key][0].append(row)
                groups[key][1].append(col)
        y = o.full(x.shape, 0.0, o.fp32)
        for key, (rows, cols) in sorted(groups.items()):
            e, expanded = divmod(key, 2)
            r, t = o.array(rows, o.int), o.array(cols, o.int)
            mats = None
            if bank is not None:
                bank.routed += len(rows)
                bank.expanded += expanded * len(rows)
                mats = bank.get(i, e, bool(expanded))
            out = self._expert(f"{prefix}.experts.{e}", x[r], weights[r, t, None], mats)
            y[r] = y[r] + o.float(out)
            # Evaluate before fetching the next record. Otherwise lazy Metal
            # execution keeps every expanded expert of a long prefill alive.
            if bank and len(groups) > topk:
                o.materialize(y)
        y = y + o.float(self._expert(prefix + ".shared_experts", x))
        return o.cast(y.reshape(shape), x.dtype)

    def _collapse(self, x, pre):
        o = self.ops
        return o.cast(o.sum(pre[..., None] * o.float(x), 2), x.dtype)

    def _block(self, prefix, x, pre, pos, i, shared, image_mask=None, main_x=None):
        o, c = self.ops, self.config
        if main_x is not None and pos == 0:
            self._attention(prefix + ".attn", x, pos, i, shared, main_x)
            return x, pre
        for kind in ("attn", "ffn"):
            hc = prefix + ".hc_" + kind
            z = o.float(x.reshape(*x.shape[:2], -1))
            inv = o.rsqrt(o.sum(z * z, -1, True) / z.shape[-1] + c.norm_eps)
            mix = o.dot(z, self.weights[hc + "_fn"]) * inv
            nxt, post, comb = o.sinkhorn(
                mix,
                self.weights[hc + "_scale"],
                self.weights[hc + "_base"],
                c.hc_mult,
                c.hc_sinkhorn_iters,
                c.hc_eps,
            )
            v = self._norm(prefix + "." + kind + "_norm", self._collapse(x, pre))
            if kind == "attn":
                v = self._attention(prefix + ".attn", v, pos, i, shared, main_x)
            else:
                v = self._moe(prefix + ".ffn", v, i, image_mask)
            x = o.cast(
                post[..., None] * v[..., None, :]
                + o.sum(comb[..., None] * x[..., None, :], 2),
                x.dtype,
            )
            pre = nxt
        return x, pre

    def _expand(self, h):
        o, c = self.ops, self.config
        x = o.broadcast(h[..., None, :], (*h.shape[:2], c.hc_mult, c.dim))
        pre = o.cast(o.arange(c.hc_mult) == 0, o.fp32)
        return x, o.broadcast(pre, x.shape[:-1])

    def verify_block(self, ids, *, strict_parity=False):
        """Keep bounded, untrimmed window and pair views until the decision."""
        if self._verify_tail is not None:
            raise RuntimeError("commit the previous verification first")
        self._verify_start = self.position
        self._verify_tail = {}
        try:
            return self(ids, self.position, return_hidden=True, full_logits=True)
        except BaseException:
            self._verify_tail = None
            raise

    def commit_verified(self, count):
        start = self._verify_start
        length = self.position - start
        if self._verify_tail is None or not 1 <= count <= length:
            raise ValueError("invalid verified prefix")
        if count < length:
            for name, data in self._verify_tail.items():
                if isinstance(data, tuple):
                    # Include the unmatched row from before this block, if any.
                    end = start % 2 + count
                    self.cache[name] = tuple(t[:, end - end % 2 : end] for t in data)
                else:
                    end = data.shape[1] - length + count
                    self.cache[name] = data[
                        :, max(0, end - self.config.window_size) : end
                    ]
            self._rewind_tail(start + count)
        self._verify_tail = None

    def _run(
        self,
        input_ids,
        start_pos=0,
        *,
        full_logits=False,
        return_hidden=False,
        images=None,
        token_types=None,
    ):
        c, o = self.config, self.ops
        ids = o.host_ids(input_ids)
        if ids.ndim == 1:
            ids = ids[None]
        batch, length = ids.shape
        if not length or batch > c.max_batch_size or start_pos + length > c.max_seq_len:
            raise ValueError("request outside model batch/context bounds")
        if not start_pos:
            self.reset_cache()
            self.batch = batch
        if self.position != start_pos or self.batch != batch:
            raise ValueError(
                f"expected position {self.position} and batch {self.batch}"
            )
        if images is not None and start_pos:
            raise ValueError("images must be in prefill")
        self.angles.clear()
        o.device = self.devices[0]
        image_mask = None if token_types is None else o.host_ids(token_types) >= 0
        text_mask = None if image_mask is None else ~image_mask
        futures = {}
        if self.engram_hash is not None:
            hashes = self.engram_hash(ids, start_pos, text_mask)
            for j, i in enumerate(c.engram_layer_ids):
                if i in self.engram_stores:
                    futures[i] = self.engram_stores[i].prefetch(hashes[:, :, j])
        h = self._embed(ids)
        if images is not None:
            self.merge_image_embeddings(images, h)
        x, pre = self._expand(h)
        shared, hidden = {}, []
        for i, dev in enumerate(self.devices):
            if o.device != dev:
                o.device = dev
                x, pre = o.move(x, dev), o.move(pre, dev)
                # Production layer 20 starts its own memory. A custom cut in
                # a reuse group must bring its latest source along too.
                if i in c.kv_source_layer_ids:
                    shared.clear()
                else:
                    shared = {
                        k: (v if isinstance(v, str) else o.move(v, dev))
                        for k, v in shared.items()
                    }
            prefix = f"layers.{i}"
            if i in c.engram_layer_ids:
                idx = hashes[:, :, c.engram_layer_ids.index(i)]
                x = self._engram(
                    prefix + ".engram",
                    x,
                    idx,
                    futures.get(i),
                    None if text_mask is None else o.array(text_mask),
                )
            if return_hidden and i in c.dspark_target_layer_ids:
                hidden.append(o.sum(x, 2) / c.hc_mult)
            x, pre = self._block(
                prefix,
                x,
                pre,
                start_pos,
                i,
                shared,
                None if image_mask is None else o.array(image_mask),
            )
        h = self._norm("norm", self._collapse(x, pre))
        last = h if full_logits else h[:, -1]
        logits = self._linear(
            "head",
            last if o.fast_bf16 and "head.weight" in self.weights else o.float(last),
        )
        self.position = start_pos + length
        if hasattr(self.expert_bank, "lru"):
            self.expert_bank.lru.tokens += batch * length
        if return_hidden:
            return logits, o.cat(
                [o.move(h, o.device) for h in hidden], -1
            ) if hidden else None
        return logits


def normalize_checkpoint(state):
    """Translate unsharded HF names to runtime names."""
    result = {}
    for name, x in state.items():
        name = name.removeprefix("model.").replace("self_attn", "attn")
        if not name.startswith("vision."):
            name = name.replace("mlp", "ffn")
        name = name.replace("weight_scale_inv", "scale").replace(
            "e_score_correction_bias", "bias"
        )
        if name.startswith("mtp.") and name.split(".", 2)[-1] in (
            "embed.weight",
            "head.weight",
        ):
            continue
        result[name] = x
    return result
