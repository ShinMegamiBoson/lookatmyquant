"""Patch encoder and pixel-unshuffle aligner for the optional vision tower."""

import mlx.core as mx
from mlx.nn import gelu, silu


def encode_image(weights, config, image):
    def linear(name, x):
        y = x @ weights[name + ".weight"].T
        if name + ".bias" in weights:
            y = y + weights[name + ".bias"]
        return y

    def norm(name, x):
        return mx.fast.rms_norm(x, weights[name + ".weight"], 1e-6).astype(x.dtype)

    h, w = image.n_vit_h, image.n_vit_w
    heads = config.vision_n_heads
    dim = config.vision_dim // heads
    freq = config.vision_rope_theta ** (
        -mx.arange(0, dim // 2, 2, dtype=mx.float32) / (dim // 2)
    )
    indices = mx.arange(h * w)
    angle = (mx.stack([indices // w, indices % w], axis=-1)[..., None] * freq).reshape(
        h * w, 1, -1
    )
    cos, sin = mx.cos(angle), mx.sin(angle)

    def rotary(x):
        a, b = mx.split(x.astype(mx.float32), 2, axis=-1)
        return mx.concatenate([a * cos - b * sin, b * cos + a * sin], -1).astype(
            x.dtype
        )

    patches = mx.array(image.patches, mx.bfloat16).reshape(h * w, -1)
    x = linear("vision.patch_embed.proj", patches)
    for i in range(config.vision_n_layers):
        p = f"vision.blocks.{i}."
        qkv = linear(p + "attn.wqkv", norm(p + "norm1", x))
        q, k, v = (t.reshape(h * w, heads, dim) for t in mx.split(qkv, 3, -1))
        args = [t.swapaxes(0, 1)[None] for t in (rotary(q), rotary(k), v)]
        attn = mx.fast.scaled_dot_product_attention(*args, scale=dim**-0.5)
        x = x + linear(p + "attn.wo", attn[0].swapaxes(0, 1).reshape(h * w, -1))
        gate, up = mx.split(linear(p + "mlp.w1", norm(p + "norm2", x)), 2, -1)
        x = x + linear(p + "mlp.w2", silu(gate) * up)
    r = config.vision_downsample_ratio
    x = norm("vision.norm", x).reshape(h, w, -1)
    x = mx.pad(x, [(0, -h % r), (0, -w % r), (0, 0)])
    x = x.reshape(x.shape[0] // r, r, x.shape[1] // r, r, -1).transpose(0, 2, 4, 1, 3)
    return linear(
        "aligner.w2",
        gelu(linear("aligner.w1", x.reshape(-1, r * r * config.vision_dim))),
    )
