"""Vision encoder with two-axis rotary positions and spatial pooling."""

from pathlib import Path

import torch
from torch.nn import functional as F

from .arch import Weights, apply_rope, attention, cast, geglu, residual, rms, rotary
from .kernels import compute_dtype


def vision_forward(weights, config, pixels, positions):
    """Packed or ordinary tensors, returning a tuple of unpadded image features."""
    w = weights if hasattr(weights, "linear") else Weights(weights)
    c = config.get("vision_config", config)
    if c.get("use_clipped_linears"):
        raise ValueError("26B vision uses unclipped projections")
    dim, eps = c["head_dim"], c.get("rms_norm_eps", 1e-6)
    k = c["pooling_kernel_size"]
    p = "vision_tower.patch_embedder."
    padding = (positions == -1).all(-1)
    xy = positions.clamp_min(0)
    table = w[p + "position_embedding_table"]
    position = table[0, xy[..., 0]] + table[1, xy[..., 1]]
    x = w.linear(p + "input_proj.weight", (2 * (pixels - 0.5)).to(table.dtype))
    x = residual(x, position.masked_fill(padding[..., None], 0))
    trig = [
        rotary(pos, dim // 2, c["rope_parameters"]["rope_theta"], 1.0, x.dtype)
        for pos in positions.unbind(-1)
    ]
    mask = (~padding)[:, None, None, :]
    for i in range(c["num_hidden_layers"]):
        p = f"vision_tower.encoder.layers.{i}."

        def norm(name, z, p=p):
            return rms(z, w[p + name + ".weight"], eps)

        def proj(name, z, p=p):
            return w.linear(p + name + ".linear.weight", z)

        def qk(name, z):
            z = proj("self_attn." + name + "_proj", z).view(*z.shape[:2], -1, dim)
            parts = norm("self_attn." + name + "_norm", z).chunk(2, -1)
            return torch.cat(
                [apply_rope(a, b) for a, b in zip(parts, trig, strict=True)], -1
            ).transpose(1, 2)

        h = norm("input_layernorm", x)
        v = proj("self_attn.v_proj", h).view(*h.shape[:2], -1, dim)
        att = attention(qk("q", h), qk("k", h), rms(v, eps=eps).transpose(1, 2), mask)
        x = residual(x, norm("post_attention_layernorm", proj("self_attn.o_proj", att)))
        h = norm("pre_feedforward_layernorm", x)
        act = geglu(proj("mlp.gate_proj", h), proj("mlp.up_proj", h))
        x = residual(x, norm("post_feedforward_layernorm", proj("mlp.down_proj", act)))
    length = x.size(1) // (k * k)
    if length * k * k != x.size(1):
        raise ValueError("incomplete pool")
    x = x.masked_fill(padding[..., None], 0)
    if k > 1:
        width = (xy[..., 0].amax(1, True) + 1) // k
        idx = xy[..., 0] // k + width * (xy[..., 1] // k)
        pools = F.one_hot(idx.long(), length).float() / (k * k)
        x = (pools.transpose(1, 2) @ x.float()).to(x.dtype)
        valid = pools.any(1)
    else:
        valid = ~padding
    z = (x.float() * c["hidden_size"] ** 0.5)[valid]
    if c.get("standardize"):
        z = (z - w["vision_tower.std_bias"].float()) * w[
            "vision_tower.std_scale"
        ].float()
    y = w.linear(
        "embed_vision.embedding_projection.weight", rms(cast(z, x.dtype), eps=eps)
    )
    return y.split(((~padding).sum(-1) // (k * k)).tolist())


class Vision:
    def __init__(self, folder, device, mode, *, dtype=None):
        from .model import PackedWeights

        if mode == "cpu":
            device, mode = "cpu", "offload"
        if mode not in ("resident", "stream", "offload"):
            raise ValueError(mode)
        self.folder = Path(folder)
        self.device, self.mode = device, mode
        self.dtype = dtype or compute_dtype(device)
        self.weights = (
            None
            if mode == "offload"
            else PackedWeights(
                folder, device, stream=mode == "stream", dtype=self.dtype
            )
        )

    @torch.inference_mode()
    def __call__(self, pixels, positions):
        from .model import PackedWeights

        w = self.weights or PackedWeights(self.folder, self.device, dtype=self.dtype)
        return vision_forward(
            w, w.meta["config"], pixels.to(self.device), positions.to(self.device)
        )
