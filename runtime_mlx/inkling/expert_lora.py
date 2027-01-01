"""Inference for Inkling PEFT adapters with shared and expert-specific factors."""

import re
from dataclasses import replace

import mlx.core as mx
import numpy as np

from ..lora import _match_adapters
from ..lora_io import match_module_name

_ATTENTION = {
    "wq_du": "q_proj.linear",
    "wk_dv": "k_proj.linear",
    "wv_dv": "v_proj.linear",
    "wo_ud": "o_proj.linear",
    "wr_du": "relative_position_bias.linear",
    "gate_attn": "o_proj.gate_proj",
}


def _pack(x, q8):
    if not q8:
        return mx.array(x)
    # Scale up small LoRA values before rounding to FP16. Rank is the
    # contiguous dimension even in the down projection (stored transposed).
    codes, scales, bias = mx.quantize(mx.array(x * 1024.0), group_size=32, bits=8)
    return codes, scales.astype(mx.float16), bias.astype(mx.float16)


def _gather(x, ids, weight, transpose, k):
    ids = ids.reshape(-1).astype(mx.uint32)
    rows = mx.arange(ids.size, dtype=mx.uint32) // k
    # MLX promotes the gather output from x. Keep scaled Q8 products in FP32 until unscaled.
    x = x[:, None, :].astype(mx.float32)
    if isinstance(weight, tuple):
        y = mx.gather_qmm(
            x,
            *weight,
            lhs_indices=rows,
            rhs_indices=ids,
            transpose=transpose,
            group_size=32,
            bits=8,
        )
        return y[:, 0, :] / 1024.0
    rhs = weight.swapaxes(-2, -1) if transpose else weight
    return mx.gather_mm(x, rhs, lhs_indices=rows, rhs_indices=ids)[:, 0, :]


class ExpertLoRA:
    """One input projection per distinct gate/up A and one shared down output."""

    def __init__(self, pairs, cfg, q8):
        if set(pairs) != {"w1", "w2", "w3"}:
            raise ValueError("Expected w1, w2 and w3 in each adapted Inkling expert layer")
        h, d, e = cfg.hidden_size, cfg.intermediate_size, cfg.n_routed_experts
        self.k = cfg.num_experts_per_tok
        if cfg.moe_k_max < self.k or cfg.moe_ratio_thr > 0:
            raise ValueError("Expert LoRA requires static routing")
        a, gate, sg = pairs["w1"]
        up_a, up, su = pairs["w3"]
        down, b, sd = pairs["w2"]
        r = a.shape[1]
        if (
            r <= 0
            or a.shape != (1, r, h)
            or up_a.shape != a.shape
            or gate.shape != (e, d, r)
            or up.shape != gate.shape
            or down.shape != (e, r, d)
            or b.shape != (1, h, r)
        ):
            raise ValueError("Expected shared w1/w3 A and w2 B with matching Inkling expert dimensions")
        if q8 and r % 32:
            raise ValueError("Quantised expert LoRA requires rank divisible by 32")
        if any(not np.isfinite(x).all() for aa, bb, _ in pairs.values() for x in (aa, bb)):
            raise ValueError("Non-finite Inkling expert factor")
        if q8 and (
            max(np.abs(x).max() for x in (a, up_a, b)) > 65504
            or max(np.abs(x).max() for x in (gate, up, down)) > 65504 / 1024
        ):
            raise ValueError("Inkling expert factor exceeds the FP16 packing range")
        dtype = mx.float16 if q8 else mx.float32
        self.a = mx.array(a[0], dtype=dtype)
        self.bt = mx.array(np.ascontiguousarray(b[0].T), dtype=dtype)
        # A single projection and gather suffice only when the input factors
        # really are tied. Other PEFT fine-tunes may train them independently.
        self.up = None
        if np.array_equal(a, up_a):
            self.gu = _pack(np.concatenate((gate, up), axis=1), q8)
        else:
            self.gu = _pack(gate, q8)
            self.up = (mx.array(up_a[0], dtype=dtype), _pack(up, q8))
            mx.eval(self.up)
        self.dn = _pack(np.ascontiguousarray(down.transpose(0, 2, 1)), q8)
        self.gu_scale = sg if sg == su else mx.repeat(mx.array([sg, su]), d)
        self.dn_scale = sd
        mx.eval(self.a, self.bt, self.gu, self.dn)

    def gate_up(self, x, ids):
        x = x.reshape(-1, self.a.shape[1]).astype(self.a.dtype)
        y = _gather(x @ self.a.T, ids, self.gu, True, self.k)
        if self.up is not None:
            a, b = self.up
            y = mx.concatenate([y, _gather(x @ a.T, ids, b, True, self.k)], axis=-1)
        return self.gu_scale * y

    def down(self, act, ids, weights):
        # Sum in rank space before multiplying by the shared B.
        z = _gather(act.reshape(ids.size, -1), ids, self.dn, False, 1)
        w = weights.reshape(-1, self.k, 1).astype(mx.float32)
        small = (z.reshape(-1, self.k, z.shape[-1]) * w).sum(axis=1)
        return self.dn_scale * (small @ self.bt.astype(mx.float32))


def prepare(adapters, shapes, cfg, split, q8):
    """Prepare the full stack before replacing any live adapters."""
    attention, experts = [], {}
    count = 0
    for adapter in adapters:
        dense, by_layer = {}, {}
        for name, pair in adapter.weights.items():
            match = re.fullmatch(r"layers\.(\d+)\.mlp\.experts\.(w[123])", name)
            if match:
                layer = int(match[1])
                if split or not 0 <= layer < cfg.num_hidden_layers:
                    raise ValueError(f"Invalid or split Inkling expert target: {name}")
                if match[2] in by_layer.setdefault(layer, {}):
                    raise ValueError(f"Duplicate Inkling expert: {name}")
                by_layer[layer][match[2]] = pair
                continue
            match = re.fullmatch(r"layers\.(\d+)\.attn\.(\w+)", name)
            if match and match[2] in _ATTENTION:
                name = f"layers.{match[1]}.self_attn.{_ATTENTION[match[2]]}"
            name = match_module_name(name, shapes) or name
            if name in dense:
                raise ValueError(f"Duplicate Inkling projection: {name}")
            dense[name] = pair
        if dense or not by_layer:
            attention.append(replace(adapter, weights=dense))
        for i, pairs in by_layer.items():
            expert = ExpertLoRA(pairs, cfg, q8)
            if any(scale for _, _, scale in pairs.values()):
                experts.setdefault(i, []).append(expert)
            count += len(pairs)
    grouped, stats = _match_adapters(attention, shapes)
    if count:
        if stats["unmatched_matrices"]:
            raise ValueError("Unmatched projections in Inkling expert adapter stack")
        stats.update(
            adapters=len(adapters), expert_matrices=count, matched_matrices=stats["matched_matrices"] + count
        )
    return grouped, experts, stats
