"""Qwen4 vision encoder and staged weight loading shared with the MLX backend."""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from itertools import pairwise
from threading import Lock
from time import perf_counter
from traceback import clear_frames

import numpy as np

from runtime_mlx.vision_common import (
    VISION_MODES, compute_vision_interp_and_pos, read_vision_bundle, read_vision_linears,
    vision_code_bits, vision_code_offsets, vision_hadamard,
)


_PACKED_FIELDS = ("codes", "scales", "in_sign_bits")


def _vision_index_plan(fmt, k, device):
    import torch

    offsets = torch.tensor(vision_code_offsets(fmt, k), device=device)
    bits, index_bits = vision_code_bits(fmt, k)
    return offsets.long() >> 5, offsets & 31, bits, (1 << index_bits) - 1


def _unpack_vision_indices(codes, fmt, k, *, plan=None):
    """Extract LSB-first scalar indices or 12-bit states from adjacent words."""
    import torch
    from torch.nn.functional import pad

    if fmt == "lm8":
        if codes.dtype != torch.uint8 or codes.shape[-1] != k:
            raise ValueError("lm8 vision codes must contain one unsigned byte per column")
        return codes.int()
    word, shift, bits, mask = plan if plan is not None else _vision_index_plan(fmt, k, codes.device)
    if codes.dtype not in (torch.int32, torch.uint32) or codes.shape[-1] != (bits + 31) // 32:
        raise ValueError(f"Invalid packed word dtype or row length for {fmt} vision codes")
    words = pad(codes.long().bitwise_and_(0xffffffff), (0, 1))
    if bits % 32:
        words[..., -2].bitwise_and_((1 << (bits % 32)) - 1)
    # Form each word pair once. Windows at the start of the trellis see zero
    # above the payload, including any padding bits in its final partial word.
    pairs = (words[..., 1:] << 32).bitwise_or_(words[..., :-1])
    return pairs.index_select(-1, word).bitwise_right_shift_(shift).bitwise_and_(mask).int()


def _ranges(count, size):
    for start in range(0, count, size):
        yield slice(start, min(start + size, count))


class _Qwen4VisionTower:
    """Only resident mode keeps weight arrays on the instance between encodes."""

    # Bound expanded MLP and interpolation temporaries for the released 1152-wide tower.
    _patch_rows = 512
    # Above this many patches, keep activations in host BF16 and upload bounded tiles.
    _device_patch_limit = 2048
    _attention_elements = 1 << 20

    def __init__(self, bundle_dir, mode, is_split):
        if mode not in VISION_MODES:
            raise ValueError(f"Unknown Qwen4 vision mode {mode!r}")
        self.mode = mode
        self.is_split = is_split
        self.manifest, cfg, self.preprocessor_config, self.weight_path = read_vision_bundle(bundle_dir)
        self.vision_config = cfg
        self.heads = cfg["num_heads"]
        self.head_dim = cfg["hidden_size"] // self.heads
        self.merge = cfg["spatial_merge_size"]
        self.grid_side = math.isqrt(cfg["num_position_embeddings"])
        self.theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
        if self.grid_side**2 != cfg["num_position_embeddings"] or cfg["hidden_size"] % (4 * self.heads):
            raise ValueError("Vision requires a square position table and equally sized heads divisible by four")
        self.block_activation = cfg.get("hidden_act", "gelu_pytorch_tanh")
        if self.block_activation not in ("gelu_pytorch_tanh", "gelu"):
            raise ValueError(f"Unsupported Qwen4 vision hidden_act {self.block_activation!r}")
        self.stages = ("patch", *(f"blocks.{i}" for i in range(cfg["depth"])), "merger")
        self.linears = read_vision_linears(self.weight_path.parent, self.manifest)
        self._linear_groups = self._group_keys(self.linears)
        self._packed_fields = {f"{key}.{field}" for key in self.linears for field in _PACKED_FIELDS}
        self._weight_bytes = self.manifest.get("weight_bytes") or self.weight_path.stat().st_size
        self._decode_constants = {}
        self._lock = Lock()
        self.weights = None
        self.vision_stats = {
            "resolved_mode": None if mode == "auto" else self._resolve_mode(),
            "variant": self.manifest.get("variant", "bf16"), "avg_bpw": self.manifest.get("avg_bpw", 16.0),
            "resident_bytes": 0, "peak_weight_bytes": 0, "peak_transient_bytes": 0,
            "peak_workspace_bytes": None, "output_bytes": 0, "host_staged": False,
            "encode_ms": 0.0, "visual_tokens": 0,
        }
        if mode == "resident":
            try:
                self.weights = self._load_resident()
            except Exception as exc:
                clear_frames(exc.__traceback__)
                self._clear_cache(mode)
                raise
            self.vision_stats["resident_bytes"] = self._all_bytes(self.weights)

    @staticmethod
    def _group_keys(keys):
        groups = {}
        for raw in keys:
            name = raw.removeprefix("model.visual.")
            if name.startswith("blocks."):
                block, number, name = name.split(".", 2)
                stage = f"{block}.{number}"
            elif name.startswith("merger."):
                stage, name = name.split(".", 1)
            elif name.startswith(("patch_embed.", "pos_embed.")):
                stage = "patch"
            else:
                continue
            group = groups.setdefault(stage, {})
            if name in group:
                raise ValueError(f"Duplicate vision weight {raw!r}")
            group[name] = raw
        return groups

    def _load_luts(self, mode):
        if not self.linears:
            return {}
        path = self.weight_path.parent / self.manifest["luts_file"]
        with self._open_weights(path, mode) as (keys, get_tensor):
            keys = set(keys)
            if keys != {desc["lut_key"] for desc in self.linears.values()}:
                raise ValueError("Packed vision lookup-table inventory differs from metadata")
            luts = {key: get_tensor(key) for key in keys}
            self._evaluate(luts)
            return luts

    def _load_resident(self):
        if not self.linears:
            with self._reader("resident") as read:
                return self._load_all(read)
        with self._open_weights(self.weight_path, "resident") as (keys, get_tensor):
            packed = {key: get_tensor(key) for key in tuple(keys)}
        luts = self._load_luts("resident")
        self._evaluate(packed)
        return {"packed": packed, "luts": luts}

    def _stage_reader(self, keys, get_tensor, luts):
        keys = set(keys)
        if not self._packed_fields <= keys or any(key + ".weight" in keys for key in self.linears):
            raise ValueError("Packed vision tensor inventory differs from metadata")
        kept = self._group_keys(sorted(keys - self._packed_fields))

        def read(stage):
            if stage not in kept and stage not in self._linear_groups:
                raise KeyError(stage)
            group = {name: get_tensor(raw) for name, raw in kept.get(stage, {}).items()}
            for name, raw in self._linear_groups.get(stage, {}).items():
                desc = self.linears[raw]
                parts = [get_tensor(f"{raw}.{field}") for field in _PACKED_FIELDS]
                weight = self._dequantize_linear(desc, *parts, luts[desc["lut_key"]])
                self._evaluate(weight)
                group[name + ".weight"] = weight
                del parts
            return group

        return read

    @contextmanager
    def _reader(self, mode):
        try:
            if mode == "resident" and self.weights is not None:
                if self.linears:
                    packed = self.weights["packed"]
                    yield self._stage_reader(packed.keys(), packed.__getitem__, self.weights["luts"])
                else:
                    yield self.weights.__getitem__
            else:
                luts = self._load_luts(mode)
                try:
                    with self._open_weights(self.weight_path, mode) as (keys, get_tensor):
                        yield self._stage_reader(keys, get_tensor, luts)
                finally:
                    luts.clear()
        finally:
            self._decode_constants.clear()

    def _load_all(self, read):
        weights = {stage: read(stage) for stage in self.stages}
        try:
            self._evaluate(weights)
        except BaseException:
            weights.clear()
            raise
        return weights

    @staticmethod
    def _all_bytes(weights):
        return sum(w.nbytes for group in weights.values() for w in group.values())

    def _tiles(self, count, size, compute, axis=0):
        """Evaluate independent row or head ranges before allocating the next range."""
        if count <= size:
            return compute(slice(None))
        parts = []
        for start in range(0, count, size):
            part = compute(slice(start, start + size))
            self._evaluate(part)
            parts.append(part)
        return self._concat(parts, axis)

    def _heads_per_tile(self, patches):
        # Bound FP32 rotary intermediates to roughly one million elements.
        return max(1, self._attention_elements // (patches * self.head_dim))

    def _staged_patch(self, pixels, w, indices, coefficients):
        x = np.empty((len(indices), self.vision_config["hidden_size"]), np.uint16)
        for rows in _ranges(len(x), self._patch_rows):
            x[rows] = self._to_bits(self._patch(pixels[rows], w, indices[rows], coefficients[rows]))
        return x

    def _staged_merger(self, x, w, mode):
        unit = self.merge**2
        out = np.empty((len(x) // unit, self.vision_config["out_hidden_size"]), np.uint16)
        for rows in _ranges(len(out), max(1, self._patch_rows // unit)):
            patches = self._from_bits(x[rows.start * unit:rows.stop * unit], mode)
            out[rows] = self._to_bits(self._merger(patches, w))
        return out

    def _online_attention(self, queries, key_bits, value_bits, key_rows, mode):
        """Combine exact softmax numerators and denominators across bounded key tiles."""
        queries = self._as_float(queries)
        running_max = denominator = numerator = None
        for rows in _ranges(key_bits.shape[1], key_rows):
            keys = self._as_float(self._from_bits(key_bits[:, rows], mode))
            values = self._as_float(self._from_bits(value_bits[:, rows], mode))
            scores = (queries @ keys.swapaxes(-1, -2)) * (self.head_dim**-0.5)
            tile_max = self._amax(scores, -1, True)
            new_max = tile_max if running_max is None else self._maximum(running_max, tile_max)
            probabilities = self._exp(scores - new_max)
            mass = probabilities.sum(-1, True)
            weighted = probabilities @ values
            if running_max is not None:
                correction = self._exp(running_max - new_max)
                mass = mass + correction * denominator
                weighted = weighted + correction * numerator
            running_max, denominator, numerator = new_max, mass, weighted
            self._evaluate((running_max, denominator, numerator))
        return self._as_bf16(numerator / denominator)

    def _native_attention(self, q, k, v):
        # A non-fused backend can materialize query-by-key scores. Limit those
        # even if a device lacks a flash kernel for this head shape or dtype.
        score_rows = max(1, self._attention_elements // (k.shape[0] * k.shape[1]))
        return self._tiles(q.shape[1], score_rows, lambda rows: self._sdpa(q[:, rows], k, v), axis=1)

    def _attend_host_heads(self, query_bits, key_bits, value_bits, mode):
        # Host buffers are (heads, frame patches, head dimension). Each query
        # sees every key in its frame, even when one full head exceeds the budget.
        heads, frame, dim = key_bits.shape
        # Up to 4 MiB each of BF16 keys and values fit alongside a block's
        # weights. Above that size, bound both FP32 key casts and score tiles.
        key_rows = frame if heads * frame * dim <= 2 * self._attention_elements else max(
            1, self._attention_elements // (heads * dim)
        )
        query_rows = self._patch_rows
        if key_rows == frame:
            keys = self._from_bits(key_bits, mode)
            values = self._from_bits(value_bits, mode)
        else:
            query_rows = min(query_rows, max(1, self._attention_elements // (heads * key_rows)))
        for rows in _ranges(frame, query_rows):
            q = self._from_bits(query_bits[:, rows], mode)
            if key_rows == frame:
                result = self._native_attention(q, keys, values)
            else:
                result = self._online_attention(q, key_bits, value_bits, key_rows, mode)
            # Queries are consumed exactly once, so their host storage can hold the output.
            query_bits[:, rows] = self._to_bits(result)

    def _staged_frame(self, x, w, positions, mode):
        n = len(x)
        qkv = np.empty((3, self.heads, n, self.head_dim), np.uint16)
        for rows in _ranges(n, self._patch_rows):
            tile = self._from_bits(x[rows], mode)
            projected = self._linear(self._norm(tile, w, "norm1"), w, "attn.qkv")
            q, k, v = projected.reshape(len(tile), 3, self.heads, self.head_dim).swapaxes(0, 1)
            cos, sin = self._rotary(positions[rows], mode)
            qkv[0, :, rows] = self._to_bits(self._rotate(q, cos, sin).swapaxes(0, 1))
            qkv[1, :, rows] = self._to_bits(self._rotate(k, cos, sin).swapaxes(0, 1))
            qkv[2, :, rows] = self._to_bits(v.swapaxes(0, 1))
        del tile, projected, q, k, v, cos, sin

        for heads in _ranges(self.heads, self._heads_per_tile(n)):
            self._attend_host_heads(qkv[0, heads], qkv[1, heads], qkv[2, heads], mode)

        for rows in _ranges(n, self._patch_rows):
            values = qkv[0, :, rows].swapaxes(0, 1).reshape(-1, self.heads * self.head_dim)
            residual = self._from_bits(x[rows], mode)
            residual = residual + self._linear(self._from_bits(values, mode), w, "attn.proj")
            x[rows] = self._to_bits(self._feed_forward(residual, w))

    def _run(self, mode, pixels, geometry, baseline):
        stream = mode == "stream" or (bool(self.linears) and mode in ("resident", "cpu"))
        decoded_resident = mode == "resident" and not self.linears
        indices, coefficients, positions, boundaries = geometry
        lengths = (boundaries[1:] - boundaries[:-1]).tolist()
        staged = len(indices) > self._device_patch_limit
        self.vision_stats["host_staged"] = staged
        if not staged:
            cos, sin = self._rotary(positions, mode)
        with (nullcontext(None) if decoded_resident else self._reader(mode)) as read:
            weights = self.weights if decoded_resident else None
            if not stream and weights is None:
                weights = self._load_all(read)
            if weights is not None:
                self.vision_stats["peak_weight_bytes"] = self._all_bytes(weights)
            try:
                x = pixels
                for stage in self.stages:
                    group = read(stage) if stream else weights[stage]
                    try:
                        if stream:
                            if mode == "resident":
                                # Kept tensors already live in the compact cache. Count
                                # only this stage's reconstructed matrices a second time.
                                nbytes = self.vision_stats["resident_bytes"] + sum(
                                    group[name + ".weight"].nbytes for name in self._linear_groups.get(stage, {})
                                )
                            else:
                                nbytes = sum(w.nbytes for w in group.values())
                            self.vision_stats["peak_weight_bytes"] = max(self.vision_stats["peak_weight_bytes"], nbytes)
                        if staged and stage == "patch":
                            x = self._staged_patch(x, group, indices, coefficients)
                        elif staged and stage == "merger":
                            x = self._staged_merger(x, group, mode)
                        elif staged:
                            for start, end in pairwise(boundaries):
                                self._staged_frame(x[start:end], group, positions[start:end], mode)
                        elif stage == "patch":
                            x = self._patch(x, group, indices, coefficients)
                        elif stage == "merger":
                            x = self._merger(x, group)
                        else:
                            x = self._block(x, group, cos, sin, lengths)
                        if stream and not staged:
                            self._evaluate(x)
                    finally:
                        if stream:
                            group.clear()
                    if stream and mode != "resident":
                        self._clear_cache(mode)
                if not staged:
                    self._evaluate(x)
            finally:
                if weights is not None and weights is not self.weights:
                    for group in weights.values():
                        group.clear()
                    weights.clear()
        if staged:
            # The output is on the host. Release transient weights before the
            # single contiguous upload, which itself may be larger than 100 MB.
            if mode != "resident":
                self._clear_cache(mode)
            self.vision_stats["peak_workspace_bytes"] = self._end_memory_measurement(baseline, mode)
            x = self._from_bits(x, mode)
            self._evaluate(x)
        return self._output(x)

    def encode(self, pixel_values, grid_thw):
        """Encode flattened patches in merger order, returning BF16 visual token embeddings.

        peak_weight_bytes counts resident weight payload plus additional decoded execution
        weights, including host weights in CPU mode. peak_transient_bytes measures the device allocator increase
        above its starting allocation, including activations and output. For a CPU-only torch
        device, the allocator metric is unavailable and counts temporary execution weights instead.
        For host-staged calls, peak_workspace_bytes measures the peak before the final
        upload. output_bytes is the contiguous BF16 result size for either path.
        """
        with self._lock, self._inference():
            start = perf_counter()
            mode = self._resolve_mode()
            self.vision_stats.update(resolved_mode=mode, visual_tokens=0, peak_weight_bytes=0, peak_transient_bytes=0,
                                     peak_workspace_bytes=None, output_bytes=0, host_staged=False)
            baseline = self._begin_memory_measurement()
            try:
                geometry = compute_vision_interp_and_pos(self._host_grid(grid_thw), self.grid_side, self.merge)
                total = int(geometry[-1][-1])
                cfg = self.vision_config
                width = cfg["in_channels"] * cfg["temporal_patch_size"] * cfg["patch_size"] ** 2
                if tuple(pixel_values.shape) != (total, width) or not total:
                    raise ValueError(f"Expected nonempty pixel_values with shape ({total}, {width})")
                while True:
                    try:
                        embeddings = self._run(mode, pixel_values, geometry, baseline)
                        break
                    except Exception as exc:
                        # A retained traceback can otherwise keep lazy MLX graphs
                        # or intermediate GPU tensors alive even after unloading.
                        clear_frames(exc.__traceback__)
                        if not (isinstance(exc, self._oom_error) and self.mode == "auto" and mode != "cpu"):
                            raise
                    # Release the failed call's traceback and tensors before retrying.
                    self._clear_cache(mode)
                    mode = "stream" if mode == "offload" else "cpu"
                    self.vision_stats["resolved_mode"] = mode
                self.vision_stats["visual_tokens"] = int(embeddings.shape[0])
                self.vision_stats["output_bytes"] = embeddings.nbytes
                return embeddings
            finally:
                if mode != "resident":
                    self._clear_cache(mode)
                self.vision_stats["peak_transient_bytes"] = self._end_memory_measurement(baseline, mode)
                self.vision_stats["encode_ms"] = (perf_counter() - start) * 1000


class Qwen4VisionCUDA(_Qwen4VisionTower):
    def __init__(self, bundle_dir, *, mode="auto", device="cuda", is_split=False):
        import torch

        self.device = torch.device(device)
        self._oom_error = torch.cuda.OutOfMemoryError if self.device.type == "cuda" else ()
        self._inference = torch.inference_mode
        self._concat = torch.cat
        self._as_float = torch.Tensor.float
        self._as_bf16 = torch.Tensor.bfloat16
        self._amax = torch.amax
        self._maximum = torch.maximum
        self._exp = torch.exp
        super().__init__(bundle_dir, mode, is_split)

    def _resolve_mode(self):
        if self.mode != "auto":
            return self.mode
        if self.device.type == "cuda":
            import torch

            free, _ = torch.cuda.mem_get_info(self.device)
            if free < 0.25 * 2**30:
                return "cpu"
            if self.linears:
                # Offload holds the decoded tower for one encode. Include the
                # source size and space for reconstruction before choosing it.
                if "param_count" in self.manifest:
                    decoded = 2 * self.manifest["param_count"]
                else:
                    # The packed file size bounds the size of its kept tensors.
                    decoded = self._weight_bytes + 2 * sum(math.prod(d["shape"]) for d in self.linears.values())
                offload_min = max(self._weight_bytes, decoded) + (256 << 20)
            else:
                offload_min = max(1.5 * 2**30, self._weight_bytes + (256 << 20))
            if free < offload_min:
                return "stream"
        return "stream" if self.is_split else "offload"

    def _compute_device(self, mode):
        return "cpu" if mode == "cpu" else str(self.device)

    def _from_bits(self, bits, mode):
        import torch

        return torch.from_numpy(np.ascontiguousarray(bits)).view(torch.bfloat16).to(self._compute_device(mode))

    @staticmethod
    def _to_bits(x):
        import torch

        return x.view(torch.uint16).cpu().numpy()

    @staticmethod
    def _sdpa(q, k, v):
        from torch.nn.functional import scaled_dot_product_attention

        return scaled_dot_product_attention(q[None], k[None], v[None])[0]

    def _native_attention(self, q, k, v):
        if q.is_cuda:
            from torch.backends.cuda import SDPAParams, can_use_flash_attention
            from torch.nn.attention import SDPBackend, sdpa_kernel

            params = SDPAParams(q[None], k[None], v[None], None, 0.0, False, False)
            if can_use_flash_attention(params):
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    return self._sdpa(q, k, v)
        return super()._native_attention(q, k, v)

    @contextmanager
    def _open_weights(self, path, mode):
        from safetensors import safe_open

        device = self._compute_device(mode)
        with safe_open(path, framework="pt", device=device) as file:
            if mode == "resident" and self.linears and self.device.type == "cpu":
                # Own the bytes on CPU as well. A safetensors mmap can still
                # fault in pages from disk after its file handle has closed.
                yield file.keys(), lambda key: file.get_tensor(key).clone()
            else:
                yield file.keys(), file.get_tensor

    def _dequantize_linear(self, desc, codes, scales, sign_bits, lut):
        import torch

        m, k = desc["shape"]
        b, fmt = desc["block_size"], desc["fmt"]
        device = codes.device
        if k <= 0 or k % 16 or b != min(128, k & -k):
            raise ValueError(f"Invalid vision rotation block size {b} for width {k}")
        if codes.ndim != 2 or codes.shape[0] != m or scales.shape != (m,) or sign_bits.shape != ((k + 7) // 8,):
            raise ValueError(f"Packed vision fields do not match {fmt} matrix shape {(m, k)}")
        # Cache small device constants only while the stage reader is open.
        if (b, device) not in self._decode_constants:
            self._decode_constants[b, device] = torch.tensor(vision_hadamard(b), device=device)
        h = self._decode_constants[b, device]
        plan = None
        if fmt != "lm8":
            if (fmt, k, device) not in self._decode_constants:
                self._decode_constants[fmt, k, device] = _vision_index_plan(fmt, k, device)
            plan = self._decode_constants[fmt, k, device]
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        signs = ((sign_bits[:, None] >> shifts) & 1).flatten()[:k].float().mul_(2).sub_(1)
        table = lut.float()
        scales = scales.float()
        result = torch.empty((m, k), device=device, dtype=torch.bfloat16)
        # The 4608-square merger alone would require 162 MiB of int64
        # indices. Bound each slab to 2 MiB of indices and 1 MiB per FP32 tile.
        with torch.autocast(device_type=device.type, enabled=False):
            for rows in _ranges(m, max(1, (1 << 18) // k)):
                indices = _unpack_vision_indices(codes[rows], fmt, k, plan=plan)
                q = table.index_select(0, indices.reshape(-1)).view(-1, k).mul_(scales[rows, None])
                rotated = (q.view(-1, b) @ h).view(-1, k)
                result[rows].copy_(rotated.mul_(signs))
                del indices, q, rotated
        return result

    @staticmethod
    def _host_grid(grid):
        return grid.detach().cpu().numpy() if hasattr(grid, "detach") else grid

    @staticmethod
    def _evaluate(value):
        pass  # PyTorch operations enqueue eagerly on the current stream.

    def _output(self, x):
        import torch

        x = x.to(self.device)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        return x

    def _clear_cache(self, mode):
        import torch

        if self.device.type == "cuda" and mode != "cpu":
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()

    def _begin_memory_measurement(self):
        import torch

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            return torch.cuda.memory_allocated(self.device)
        return None

    def _end_memory_measurement(self, baseline, mode):
        import torch

        if baseline is None:
            return max(0, self.vision_stats["peak_weight_bytes"] - self.vision_stats["resident_bytes"])
        return max(0, torch.cuda.max_memory_allocated(self.device) - baseline)

    def _rotary(self, positions, mode):
        import torch

        device = self._compute_device(mode)
        dim = self.head_dim // 2
        inv = 1.0 / self.theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        angles = (torch.as_tensor(positions, device=device).float()[..., None] * inv).flatten(1)
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return angles.cos(), angles.sin()

    def _patch(self, pixels, w, indices, coefficients):
        import torch
        import torch.nn.functional as F

        kernel = w["patch_embed.proj.weight"]

        def project(rows):
            x = torch.as_tensor(pixels[rows], device=kernel.device, dtype=kernel.dtype).reshape(-1, *kernel.shape[1:])
            x = F.conv3d(x, kernel, w["patch_embed.proj.bias"], stride=kernel.shape[2:]).flatten(1)
            idx = torch.as_tensor(indices[rows], device=x.device)
            coeff = torch.as_tensor(coefficients[rows], dtype=torch.float32, device=x.device)
            pos = (w["pos_embed.weight"][idx] * coeff[..., None]).sum(dim=1)
            return x + pos.to(x.dtype)

        return self._tiles(len(indices), self._patch_rows, project)

    @staticmethod
    def _linear(x, w, name):
        from torch.nn.functional import linear

        return linear(x, w[name + ".weight"], w[name + ".bias"])

    @staticmethod
    def _norm(x, w, name):
        from torch.nn.functional import layer_norm

        return layer_norm(x, (x.shape[-1],), w[name + ".weight"], w[name + ".bias"], 1e-6)

    @staticmethod
    def _rotate(x, cos, sin):
        import torch

        xf = x.float()
        left, right = xf.chunk(2, dim=-1)
        return (xf * cos + torch.cat((-right, left), dim=-1) * sin).to(x.dtype)

    def _attention(self, x, w, cos, sin, lengths):
        import torch
        import torch.nn.functional as F

        from .. import _backend

        qkv = self._linear(self._norm(x, w, "norm1"), w, "attn.qkv")
        q, k, v = qkv.reshape(len(x), 3, self.heads, self.head_dim).unbind(dim=1)

        def attend(heads):
            queries = self._rotate(q[:, heads], cos, sin)
            keys = self._rotate(k[:, heads], cos, sin)
            frames = [t.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for t in (queries, keys, v[:, heads])]
            if _backend.IS_HIP and x.is_cuda:  # without a flash kernel, bound the score matrix
                attended = [self._native_attention(*(t[0] for t in f))[None].transpose(1, 2) for f in zip(*frames)]
            else:
                attended = [F.scaled_dot_product_attention(qf, kf, vf).transpose(1, 2) for qf, kf, vf in zip(*frames)]
            return torch.cat(attended, dim=1)[0]

        values = self._tiles(self.heads, self._heads_per_tile(len(x)), attend, axis=1)
        return self._linear(values.reshape_as(x), w, "attn.proj")

    def _feed_forward(self, residual, w):
        import torch.nn.functional as F

        approximation = "tanh" if self.block_activation == "gelu_pytorch_tanh" else "none"
        y = self._linear(self._norm(residual, w, "norm2"), w, "mlp.linear_fc1")
        return residual + self._linear(F.gelu(y, approximate=approximation), w, "mlp.linear_fc2")

    def _block(self, x, w, cos, sin, lengths):
        x = x + self._attention(x, w, cos, sin, lengths)
        return self._tiles(len(x), self._patch_rows, lambda rows: self._feed_forward(x[rows], w))

    def _merger(self, x, w):
        import torch.nn.functional as F

        groups = x.reshape(-1, self.merge**2, x.shape[-1])

        def merge(rows):
            patches = self._norm(groups[rows], w, "norm").reshape(-1, x.shape[-1] * self.merge**2)
            return self._linear(F.gelu(self._linear(patches, w, "linear_fc1")), w, "linear_fc2")

        return self._tiles(len(groups), max(1, self._patch_rows // self.merge**2), merge)
