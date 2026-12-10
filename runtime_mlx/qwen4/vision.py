"""Apple Silicon Qwen4 vision encoder with layer-by-layer safetensors streaming."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from itertools import accumulate
from math import prod

import mlx.core as mx
import numpy as np
from mlx import nn

from runtime_cuda.qwen4.vision import _Qwen4VisionTower, _ranges
from runtime_mlx.vision_common import vision_code_bits, vision_code_offsets, vision_hadamard


def _unpack_plan(fmt, k):
    offsets = vision_code_offsets(fmt, k)
    bits, index_bits = vision_code_bits(fmt, k)
    # Early trellis states are zero-extended even if unused tail bits are set.
    widths = np.minimum(bits - offsets, index_bits)
    half = mx.array(offsets // 16)
    shift = mx.array(offsets % 16, dtype=mx.uint32)
    mask = mx.array((1 << widths) - 1, dtype=mx.uint32)
    following = half + 1
    return (bits + 31) // 32, half, following, shift, mask


def _unpack_vision_indices(codes, fmt, k, *, plan=None):
    if fmt == "lm8":
        if codes.dtype != mx.uint8 or codes.shape[-1] != k:
            raise ValueError("lm8 vision codes must contain one unsigned byte per column")
        return codes.astype(mx.int32)
    words, half, following, shift, mask = plan if plan is not None else _unpack_plan(fmt, k)
    if codes.dtype not in (mx.int32, mx.uint32) or codes.shape[-1] != words:
        raise ValueError(f"{fmt} vision codes must contain {words} 32-bit words per row")
    # A 12-bit window always fits in two adjacent 16-bit lanes. This also
    # avoids 64-bit Metal arithmetic and the undefined 32-bit shift by 32.
    lanes = mx.pad(codes.view(mx.uint16), [(0, 0)] * (codes.ndim - 1) + [(0, 1)])
    lo = mx.take(lanes, half, axis=-1).astype(mx.uint32)
    hi = mx.take(lanes, following, axis=-1).astype(mx.uint32)
    return (((lo | (hi << 16)) >> shift) & mask).astype(mx.int32)


class Qwen4VisionMLX(_Qwen4VisionTower):
    _inference = staticmethod(nullcontext)
    _evaluate = staticmethod(mx.eval)
    _concat = staticmethod(mx.concatenate)
    _host_grid = staticmethod(np.asarray)
    _oom_error = ()
    _amax = staticmethod(mx.max)
    _maximum = staticmethod(mx.maximum)
    _exp = staticmethod(mx.exp)

    @staticmethod
    def _as_float(x):
        return x.astype(mx.float32)

    @staticmethod
    def _as_bf16(x):
        return x.astype(mx.bfloat16)

    @staticmethod
    def _from_bits(bits, mode):
        return mx.array(np.ascontiguousarray(bits)).view(mx.bfloat16)

    @staticmethod
    def _to_bits(x):
        return np.asarray(x.view(mx.uint16))

    def _sdpa(self, q, k, v):
        if mx.default_device() == mx.cpu:
            scores = (q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)) * (self.head_dim**-0.5)
            return (mx.softmax(scores, axis=-1) @ v.astype(mx.float32)).astype(q.dtype)
        return mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=self.head_dim**-0.5)[0]

    def _native_attention(self, q, k, v):
        if mx.default_device() == mx.cpu:
            return super()._native_attention(q, k, v)
        try:
            return mx.fast.scaled_dot_product_attention(
                q[None], k[None], v[None], scale=self.head_dim**-0.5, force_fused=True
            )[0]
        except (TypeError, ValueError):
            # Older MLX versions and unsupported head shapes use bounded score tiles.
            return super()._native_attention(q, k, v)

    def __init__(self, bundle_dir, *, mode="auto", is_split=False):
        super().__init__(bundle_dir, mode, is_split)

    def _resolve_mode(self):
        if self.mode == "cpu" and not self.manifest.get("quantized"):
            return "stream"
        if self.mode != "auto":
            return self.mode
        if self.is_split:
            return "stream"
        if mx.default_device() == mx.cpu:
            return "cpu" if self.manifest.get("quantized") else "stream"
        limit = mx.device_info().get("max_recommended_working_set_size", 0)
        available = limit - mx.get_active_memory()
        decoded = 2 * sum(prod(desc["shape"]) for desc in self.linears.values())
        # Offload can materialize all reconstructed weights. Leave room for
        # these alongside the file payload, activations, and decode scratch.
        return "offload" if available >= self._weight_bytes + decoded + (256 << 20) else "stream"

    def _run(self, mode, pixels, geometry, baseline):
        with mx.stream(mx.cpu) if mode == "cpu" else nullcontext():
            return super()._run(mode, pixels, geometry, baseline)

    @contextmanager
    def _open_weights(self, path, mode):
        with mx.stream(mx.cpu) if mode == "cpu" else nullcontext():
            # Loading a path creates lazy file reads. The index must release
            # each array after handing it to the stage's consumer.
            arrays = mx.load(str(path))

            def get_tensor(key):
                if key not in arrays:  # A caller requested a stage a second time.
                    arrays.update(mx.load(str(path)))
                return arrays.pop(key)

            try:
                yield tuple(arrays), get_tensor
            finally:
                arrays.clear()

    def _dequantize_linear(self, desc, codes, scales, sign_bits, lut):
        m, k = desc["shape"]
        b = desc["block_size"]
        if k <= 0 or k % 16 or b != min(128, k & -k):
            raise ValueError(f"Invalid vision rotation block size {b} for width {k}")
        if codes.ndim != 2 or codes.shape[0] != m or scales.shape != (m,) or sign_bits.shape != (k // 8,):
            raise ValueError("Packed vision tensor dimensions differ from the linear descriptor")
        signs = ((sign_bits[:, None] >> mx.arange(8, dtype=mx.uint8)) & 1).reshape(k)
        signs = signs.astype(mx.float32) * 2 - 1
        device = mx.default_device()
        if (b, device) not in self._decode_constants:
            self._decode_constants[b, device] = mx.array(vision_hadamard(b))
        h = self._decode_constants[b, device]
        fmt = desc["fmt"]
        plan = None
        if fmt != "lm8":
            if (fmt, k, device) not in self._decode_constants:
                self._decode_constants[fmt, k, device] = _unpack_plan(fmt, k)
            plan = self._decode_constants[fmt, k, device]
        table = lut.astype(mx.float32)
        scales = scales.astype(mx.float32)

        def decode(rows):
            indices = _unpack_vision_indices(codes[rows], fmt, k, plan=plan)
            q = table[indices] * scales[rows, None]
            blocks = q.reshape(-1, b)
            if device == mx.cpu:
                w = blocks @ h
            else:
                # The M5 Metal GEMM reduces FP32 input precision. Native
                # butterflies apply the same Sylvester signs in full FP32.
                w = mx.hadamard_transform(blocks, scale=1.0) * h[0, 0]
            return (w.reshape(-1, k) * signs).astype(mx.bfloat16)

        # Keep the merger's large FP32 gather/rotation scratch bounded. Filling
        # a single evaluated BF16 buffer also avoids a second full-size concat.
        tile_rows = max(1, (1 << 18) // k)
        if m <= tile_rows:
            result = decode(slice(None))
            mx.eval(result)
            return result
        result = mx.zeros((m, k), dtype=mx.bfloat16)
        for rows in _ranges(m, tile_rows):
            result[rows] = decode(rows)
            mx.eval(result)
            # Retire the write before the next slice update so Metal can reuse
            # this buffer even when the host schedules tiles faster than the GPU.
            mx.synchronize()
        return result

    @staticmethod
    def _clear_cache(mode):
        mx.synchronize(mx.cpu if mode == "cpu" else None)
        mx.clear_cache()

    @staticmethod
    def _begin_memory_measurement():
        mx.reset_peak_memory()
        return mx.get_active_memory()

    @staticmethod
    def _end_memory_measurement(baseline, mode):
        if mode == "resident":
            mx.synchronize()
        return max(0, mx.get_peak_memory() - baseline)

    @staticmethod
    def _output(x):
        return x

    def _rotary(self, positions, mode):
        dim = self.head_dim // 2
        inv = 1.0 / self.theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim)
        angles = (mx.array(positions).astype(mx.float32)[..., None] * inv).reshape(-1, dim)
        angles = mx.concatenate((angles, angles), axis=-1)[:, None, :]
        return mx.cos(angles), mx.sin(angles)

    def _patch(self, pixels, w, indices, coefficients):
        kernel = w["patch_embed.proj.weight"]
        # The Conv3d kernel and stride cover exactly one C,T,H,W patch. Its
        # flattened dot product preserves the bundle's channel-major order.
        def project(rows):
            patches = mx.array(pixels[rows]).astype(kernel.dtype)
            x = self._project(patches, kernel.reshape(kernel.shape[0], -1), w["patch_embed.proj.bias"])
            taps = w["pos_embed.weight"][mx.array(indices[rows], dtype=mx.int32)]
            pos = (taps * mx.array(coefficients[rows], dtype=mx.float32)[..., None]).sum(axis=1)
            return x + pos.astype(x.dtype)

        return self._tiles(len(indices), self._patch_rows, project)

    @staticmethod
    def _project(x, weight, bias):
        if mx.default_device() == mx.cpu:
            # Use a single BF16 rounding after the CPU dot product and bias.
            return mx.addmm(bias.astype(mx.float32), x.astype(mx.float32),
                            weight.T.astype(mx.float32)).astype(x.dtype)
        return mx.addmm(bias, x, weight.T)

    def _linear(self, x, w, name):
        return self._project(x, w[name + ".weight"], w[name + ".bias"])

    @staticmethod
    def _norm(x, w, name):
        # Keep the affine transform in FP32, as in the reference layer norm.
        # BF16 inputs to MLX's kernel round before applying weight and bias.
        return mx.fast.layer_norm(
            x.astype(mx.float32), w[name + ".weight"].astype(mx.float32), w[name + ".bias"].astype(mx.float32), 1e-6
        ).astype(x.dtype)

    @staticmethod
    def _rotate(x, cos, sin):
        xf = x.astype(mx.float32)
        left, right = mx.split(xf, 2, axis=-1)
        return (xf * cos + mx.concatenate((-right, left), axis=-1) * sin).astype(x.dtype)

    def _attention(self, x, w, cos, sin, lengths):
        qkv = self._linear(self._norm(x, w, "norm1"), w, "attn.qkv")
        q, k, v = qkv.reshape(x.shape[0], 3, self.heads, self.head_dim).transpose(1, 0, 2, 3)
        splits = list(accumulate(lengths[:-1]))

        def attend(heads):
            queries = self._rotate(q[:, heads], cos, sin)
            keys = self._rotate(k[:, heads], cos, sin)
            frames = [mx.split(t.swapaxes(0, 1), splits, axis=1) for t in (queries, keys, v[:, heads])]
            attended = [self._native_attention(qf, kf, vf).swapaxes(0, 1) for qf, kf, vf in zip(*frames)]
            return mx.concatenate(attended, axis=0)

        values = self._tiles(self.heads, self._heads_per_tile(len(x)), attend, axis=1)
        return self._linear(values.reshape(x.shape), w, "attn.proj")

    def _feed_forward(self, residual, w):
        activation = nn.gelu_approx if self.block_activation == "gelu_pytorch_tanh" else nn.gelu
        y = self._linear(self._norm(residual, w, "norm2"), w, "mlp.linear_fc1")
        y = activation(y.astype(mx.float32)).astype(y.dtype)
        mx.eval(y)
        return residual + self._linear(y, w, "mlp.linear_fc2")

    def _block(self, x, w, cos, sin, lengths):
        x = x + self._attention(x, w, cos, sin, lengths)
        mx.eval(x)  # Release attention intermediates before allocating the expanded MLP.
        return self._tiles(x.shape[0], self._patch_rows, lambda rows: self._feed_forward(x[rows], w))

    def _merger(self, x, w):
        # Normalize each patch before joining the merge_size**2 neighbors.
        groups = x.reshape(-1, self.merge**2, x.shape[-1])

        def merge(rows):
            patches = self._norm(groups[rows], w, "norm").reshape(-1, x.shape[-1] * self.merge**2)
            y = self._linear(patches, w, "linear_fc1")
            y = nn.gelu(y.astype(mx.float32)).astype(y.dtype)
            mx.eval(y)
            return self._linear(y, w, "linear_fc2")

        return self._tiles(groups.shape[0], max(1, self._patch_rows // self.merge**2), merge)
