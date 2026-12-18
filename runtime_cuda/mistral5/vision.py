"""Pixtral image encoder and packed companion reader."""

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from runtime_mlx.mistral5.vision import validate_image

from . import codecs as codec
from .arch import rms_norm
from .pack_layers import read_json

WEIGHTS = "vision.safetensors"


def _rope(q, k, h, w, base):
    # Native consolidated Pixtral projections use adjacent real/imaginary pairs.
    width = q.size(-1)
    freq = base ** (-torch.arange(0, width, 2, device=q.device).float() / width)
    rows = torch.arange(h, device=q.device).repeat_interleave(w)
    cols = torch.arange(w, device=q.device).repeat(h)
    theta = torch.cat((torch.outer(rows, freq[::2]), torch.outer(cols, freq[1::2])), 1)
    phase = torch.polar(torch.ones_like(theta), theta)

    def rotate(x):
        z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        return torch.view_as_real(z * phase).flatten(-2).to(x.dtype)

    return rotate(q), rotate(k)


def vision_forward(tensors, c, image, observe=None):
    """Patch convolution, full 2D attention, gated FFNs, merge, and language adapter."""
    validate_image(image, c)

    def norm(x, name):
        return rms_norm(x, tensors[name + ".weight"], c.get("norm_eps", 1e-5))

    def linear(x, name):
        name += ".weight"
        if observe is not None:
            observe[name] = x.flatten(0, -2)
        return F.linear(x, tensors[name])

    grid = F.conv2d(
        image, tensors["vision_encoder.patch_conv.weight"], stride=c["patch_size"]
    )
    batch, dim, h, w = grid.shape
    heads = c["num_attention_heads"]
    x = norm(grid.flatten(2).transpose(1, 2), "vision_encoder.ln_pre")
    for i in range(c["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{i}."
        y = norm(x, p + "attention_norm")
        q, k, v = (
            linear(y, p + "attention.w" + s)
            .reshape(batch, h * w, heads, -1)
            .transpose(1, 2)
            for s in "qkv"
        )
        q, k = _rope(q, k, h, w, c.get("rope_theta", 10000.0))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + linear(y, p + "attention.wo")
        y = norm(x, p + "ffn_norm")
        p += "feed_forward."
        y = F.silu(linear(y, p + "w1")) * linear(y, p + "w3")
        x = x + linear(y, p + "w2")
    x = norm(x, "pre_mm_projector_norm").transpose(1, 2).reshape(batch, dim, h, w)
    merge = c["spatial_merge_size"]
    x = F.unfold(x, kernel_size=merge, stride=merge).transpose(1, 2)
    x = linear(x, "patch_merger.merging_layer")
    x = linear(x, "vision_language_adapter.w_in")
    approx = "tanh" if c.get("projector_gelu_tanh_approximate", True) else "none"
    return linear(F.gelu(x, approximate=approx), "vision_language_adapter.w_out")


def _decode(fields, key, meta, device):
    if meta["rate"] == "bf16":
        return fields[key].to(device)
    packed = dict(
        meta, **{k: fields[key + "." + k].to(device) for k in ("codes", "scales")}
    )
    return codec.decode_dense_matrix(
        packed, table=fields["lut." + meta["rate"]], dtype=torch.bfloat16
    )


def load_vision(variant_dir, device="cpu"):
    root = Path(variant_dir)
    meta = read_json(root / "manifest.json")
    fields = load_file(root / WEIGHTS)
    if meta["variant"] == "bf16":
        return {k: t.to(device) for k, t in fields.items()}
    weights = {k: fields[k].to(device) for k in meta["kept"]}
    weights.update(
        {k: _decode(fields, k, v, device) for k, v in meta["linears"].items()}
    )
    return weights
