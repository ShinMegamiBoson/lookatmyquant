"""Gemma 4 image patch preparation and the two-axis MLX vision tower."""

import json
import math
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .cache import CHUNK
from .layout import packed_matrix, read_manifest


def prepare_image(source, config, *, public_only=False):
    from PIL import Image

    from ..vision_common import load_image

    image = load_image(source, public_only=public_only).convert("RGB")
    patch, pool = config["patch_size"], config["pooling_kernel_size"]
    limit = min(config.get("max_soft_tokens", 280), CHUNK)
    scale = math.sqrt(limit / (image.height * image.width))
    h, w = int(image.height * scale), int(image.width * scale)
    if h == 0:
        h, w = 1, min(image.width // image.height, limit)
    if w == 0:
        h, w = min(image.height // image.width, limit), 1
    side = config.get("position_embedding_size", limit * pool) // pool
    h, w = min(h, side) * pool, min(w, side) * pool
    image = image.resize((w * patch, h * patch), Image.Resampling.BICUBIC)
    data = np.asarray(image, dtype=np.float32) / 255.0
    pixels = (
        data.reshape(h, patch, w, patch, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(1, h * w, -1)
    )
    positions = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).reshape(
        1, -1, 2
    )
    return h * w // (pool * pool), pixels, positions.astype(np.int32)


def encode_images(model, length, image, gone=None):
    import mlx.core as mx

    from .generation import check_cancelled

    spans = []
    ends = np.zeros(length, np.int32)
    for left, right, pixels, positions in image:
        check_cancelled(gone)
        if (
            not 0 <= left < right <= length
            or right - left > CHUNK
            or (spans and left < spans[-1][1])
        ):
            raise ValueError("invalid image span")
        (features,) = model.image_features(pixels, positions, model.vision)
        if right - left != len(features):
            raise ValueError("image token count mismatch")
        spans.append((left, right, features))
        ends[left:right] = right
    return spans, mx.array(ends)


def insert_images(model, ids, start, spans):
    x = model.embed(ids)
    for left, right, features in spans:
        if start <= left < start + len(ids):
            x[left - start : right - start] = features
    return x


class _Stream:
    """Read one matrix at a time, preserving BF16 bits without a NumPy extension."""

    def __init__(self, path):
        self.f = path.open("rb")
        size = int.from_bytes(self.f.read(8), "little")
        self.entries = json.loads(self.f.read(size))
        self.start = 8 + size

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.f.close()

    def __getitem__(self, name):
        import mlx.core as mx

        d = self.entries[name]
        start, stop = d["data_offsets"]
        data = os.pread(self.f.fileno(), stop - start, self.start + start)
        dt = {
            "F32": "f4",
            "F16": "f2",
            "BF16": "u2",
            "I32": "i4",
            "U32": "u4",
            "U8": "u1",
        }[d["dtype"]]
        x = mx.array(np.frombuffer(data, dt)).reshape(d["shape"])
        return x.view(mx.bfloat16) if dt == "u2" else x


class Vision:
    def __init__(self, folder, mode="auto"):
        import mlx.core as mx

        self.mode = "offload" if mode == "auto" else mode
        if self.mode not in ("stream", "offload", "resident", "cpu"):
            raise ValueError("invalid vision mode")
        self.meta = read_manifest(folder)
        self.path = Path(folder) / "weights.safetensors"
        self.weights = mx.load(self.path) if mode == "resident" else None
        if self.weights:
            mx.eval(self.weights)

    def __call__(self, pixels, positions):
        import mlx.core as mx

        from .metal_kernels import decode_dense_matrix

        with mx.stream(mx.cpu if self.mode == "cpu" else mx.default_device()):
            stream = self.mode == "stream"
            with (
                _Stream(self.path)
                if stream
                else nullcontext(self.weights or mx.load(self.path)) as data
            ):

                def weight(name):
                    p = self.meta["packed"].get(name)
                    if p is None:
                        return data[name]
                    mat = packed_matrix(data, name, p)
                    table = (
                        None if p["rate"] == "q4_g64" else data["table." + p["rate"]]
                    )
                    x = decode_dense_matrix(mat, table)
                    return x.reshape(p.get("original_shape", p["shape"]))

                result = vision_forward(
                    weight,
                    self.meta["config"],
                    mx.array(pixels),
                    mx.array(positions, mx.int32),
                    stream,
                )
                mx.eval(list(result))
                return result


def vision_forward(weight, c, pixels, positions, stream=False):
    import mlx.core as mx

    if c.get("use_clipped_linears"):
        raise ValueError("unsupported clipped vision tower")
    eps = c.get("rms_norm_eps", 1e-6)
    d, pool = c["head_dim"], c["pooling_kernel_size"]
    batch, length = pixels.shape[:2]
    real = mx.all(positions >= 0, axis=-1)
    xy = mx.maximum(positions, 0)
    p = "vision_tower.patch_embedder."
    table = weight(p + "position_embedding_table")
    position = table[0, xy[..., 0]] + table[1, xy[..., 1]]
    x = (2 * (pixels - 0.5)).astype(table.dtype) @ weight(p + "input_proj.weight").T
    x = x + mx.where(real[..., None], position, 0)
    freq = 1 / (
        c["rope_parameters"]["rope_theta"]
        ** (mx.arange(d // 4, dtype=mx.float32) * 4 / d)
    )
    angles = positions.astype(mx.float32)[:, :, None, :, None] * freq
    cos = mx.cos(angles).astype(x.dtype)
    sin = mx.sin(angles).astype(x.dtype)

    def rms(z, w=None):
        v = z.astype(mx.float32)
        v = v * mx.rsqrt(mx.mean(v * v, axis=-1, keepdims=True) + eps)
        if w is not None:
            v = v * w.astype(mx.float32)
        return v.astype(z.dtype)

    for layer in range(c["num_hidden_layers"]):
        p = f"vision_tower.encoder.layers.{layer}."

        def norm(name, z, p=p):
            return rms(z, weight(p + name + ".weight"))

        def proj(name, z, p=p):
            return z @ weight(p + name + ".linear.weight").T

        def qk(name, z):
            v = proj("self_attn." + name + "_proj", z).reshape(batch, length, -1, d)
            v = norm("self_attn." + name + "_norm", v).reshape(
                batch, length, -1, 2, d // 2
            )
            a, b = mx.split(v, 2, axis=-1)
            y = mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)
            return y.reshape(batch, length, -1, d).transpose(0, 2, 1, 3)

        z = norm("input_layernorm", x)
        v = rms(proj("self_attn.v_proj", z).reshape(batch, length, -1, d)).transpose(
            0, 2, 1, 3
        )
        a = mx.fast.scaled_dot_product_attention(
            qk("q", z), qk("k", z), v, scale=1.0, mask=real[:, None, None, :]
        )
        x = x + norm(
            "post_attention_layernorm",
            proj(
                "self_attn.o_proj", a.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            ),
        )
        z = norm("pre_feedforward_layernorm", x)
        gate = proj("mlp.gate_proj", z).astype(mx.float32)
        act = (
            0.5
            * gate
            * (1 + mx.tanh(0.7978845608028654 * gate * (1 + 0.044715 * gate * gate)))
        ).astype(x.dtype) * proj("mlp.up_proj", z)
        x = x + norm("post_feedforward_layernorm", proj("mlp.down_proj", act))
        if stream:
            mx.eval(x)
    if length % (pool * pool):
        raise ValueError("incomplete vision pool")
    results = []
    for i, count in enumerate(mx.sum(real, axis=1).tolist()):
        width = (int(mx.max(xy[i, :, 0]).item()) + 1) // pool
        idx = xy[i, :, 0] // pool + width * (xy[i, :, 1] // pool)
        total = count // (pool * pool)
        z = mx.zeros((total, x.shape[-1]), mx.float32)
        z = z.at[idx].add(mx.where(real[i, :, None], x[i], 0).astype(mx.float32)) / (
            pool * pool
        )
        z = z.astype(x.dtype).astype(mx.float32) * math.sqrt(c["hidden_size"])
        if c.get("standardize"):
            z = (z - weight("vision_tower.std_bias").astype(mx.float32)) * weight(
                "vision_tower.std_scale"
            ).astype(mx.float32)
        results.append(
            rms(z.astype(x.dtype))
            @ weight("embed_vision.embedding_projection.weight").T
        )
    return tuple(results)
