"""The v1 disk contract. Validate offsets and projection shapes before device loads."""

import hashlib
import json
import math
import struct
from dataclasses import dataclass, fields
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

from . import FORMAT, FULL, GLOBAL_LAYERS, PERIODS, PRESETS, SLIDING


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 2816
    intermediate_size: int = 2112
    moe_intermediate_size: int = 704
    num_experts: int = 128
    top_k_experts: int = 8
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    num_global_key_value_heads: int = 2
    head_dim: int = 256
    global_head_dim: int = 512
    sliding_window: int = 1024
    vocab_size: int = 262144
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    final_logit_softcapping: float | None = 30.0
    layer_types: tuple = tuple(
        FULL if i in GLOBAL_LAYERS else SLIDING for i in range(30)
    )
    rope_parameters: dict | None = None

    @classmethod
    def from_dict(cls, data):
        data = data.get("text_config", data)
        values = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        values["layer_types"] = tuple(data["layer_types"])
        # Transformers 5.16 moves the legacy global fields into per_layer_config.
        for index, overrides in (data.get("per_layer_config") or {}).items():
            if values["layer_types"][int(index)] == FULL:
                for key in ("head_dim", "num_key_value_heads"):
                    if key in overrides:
                        values[
                            (
                                "global_head_dim"
                                if key == "head_dim"
                                else "num_global_key_value_heads"
                            )
                        ] = overrides[key]
                break
        if data.get("hidden_size_per_layer_input") or data.get("attention_bias"):
            raise ValueError("unsupported Gemma variant")
        return cls(**values)

    def dim(self, kind):
        return self.global_head_dim if kind == FULL else self.head_dim

    def rope(self, kind):
        if self.rope_parameters:
            params = self.rope_parameters[kind]
            return params["rope_theta"], params.get("partial_rotary_factor", 1.0)
        return (1e6, 0.25) if kind == FULL else (1e4, 1.0)


def block_size(cols):
    if cols <= 0:
        raise ValueError("empty row")
    return min(256, cols & -cols)


def offsets(k, rate):
    seq = PERIODS[rate]
    width = row_bits(k, rate)
    return [width - end for end in accumulate(seq * (k // len(seq)))]


def row_bits(cols, rate):
    seq = PERIODS[rate]
    if cols % len(seq):
        raise ValueError("incomplete trellis period")
    return cols // len(seq) * sum(seq)


def row_words(cols, rate):
    return (row_bits(cols, rate) + 31) // 32


@lru_cache(None)
def layout(dim, inter, rate):
    """Four aligned sections. Per-row word padding matters for 704 columns."""
    parts = []
    offset = 0
    for rows, cols in ((2 * inter, dim), (dim, inter)):
        for shape, dtype in (
            ((rows, row_words(cols, rate)), "I32"),
            ((rows,), "F16"),
        ):
            size = math.prod(shape) * (4 if dtype == "I32" else 2)
            parts.append((offset, size, dtype, shape))
            offset = (offset + size + 15) & ~15
    return tuple(parts), offset


def expert_bytes(dim, inter, rate):
    return layout(dim, inter, rate)[1]


def packed_matrix(tensors, name, desc):
    names = (
        ("codes", "scales", "biases")
        if desc["rate"] == "q4_g64"
        else ("codes", "scales")
    )
    return {**desc, **{k: tensors[name + "." + k] for k in names}}


def _header(path):
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        if not 0 < length <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError("invalid safetensors header length")
        header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        end = 0
        sizes = {"F32": 4, "BF16": 2, "F16": 2, "I32": 4, "U32": 4, "U8": 1}
        for name, entry in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"]):
            start, stop = entry["data_offsets"]
            shape = entry["shape"]
            if (
                any(type(n) is not int or n <= 0 for n in shape)
                or start != end
                or stop - start != math.prod(shape) * sizes.get(entry["dtype"], -1)
            ):
                raise ValueError(f"invalid tensor layout for {name}")
            if name.startswith("table."):
                rate = name[6:]
                count = (
                    4096
                    if rate in PERIODS
                    else {"lm4": 16, "lm6": 64, "lm8": 256}.get(rate)
                )
                if entry["dtype"] != "F32" or shape != [count]:
                    raise ValueError(f"invalid codebook {rate}")
                f.seek(8 + length + start)
                if not all(
                    map(
                        math.isfinite, struct.unpack(f"<{count}f", f.read(stop - start))
                    )
                ):
                    raise ValueError(f"nonfinite codebook {rate}")
            end = stop
        if end + 8 + length != path.stat().st_size:
            raise ValueError("truncated or oversized weights")
        return header


def validate_header(meta, header):
    def expect(name, shape, *types):
        t = header.get(name, {})
        if t.get("shape") != list(shape) or t.get("dtype") not in types:
            raise ValueError(
                f"wrong shape or dtype for {name}, expected {types} {shape}"
            )

    matrices = meta["packed"]
    for name, p in matrices.items():
        m, n = p["shape"]
        rate = p["rate"]
        if (
            name in header
            or m <= 0
            or n <= 0
            or n % 4
            or math.prod(p.get("original_shape", (m, n))) != m * n
        ):
            raise ValueError(f"invalid shape for {name}")
        if rate == "q4_g64":
            if n % 64:
                raise ValueError("invalid affine group size")
            expect(name + ".codes", (m, n // 8), "U32")
            for field in ("scales", "biases"):
                expect(name + "." + field, (m, n // 64), "BF16")
            continue
        if type(p.get("seed")) is not int or "table." + rate not in header:
            raise ValueError(f"missing seed or codebook for {name}")
        if rate in PERIODS:
            expect(name + ".codes", (m, row_words(n, rate)), "I32", "U32")
        elif rate in ("lm4", "lm6", "lm8"):
            expect(name + ".codes", (m, n * int(rate[-1]) // 8), "U8")
        else:
            raise ValueError(f"unknown rate {rate}")
        expect(name + ".scales", (m,), "F16")
    if "layer_types" not in meta["config"]:
        return
    c = TextConfig.from_dict(meta["config"])
    target = "experts" in meta
    d, ff = c.hidden_size, c.intermediate_size
    if (
        not c.layer_types
        or c.num_attention_heads < 1
        or c.rms_norm_eps <= 0
        or c.hidden_size < 1
        or c.vocab_size < 1
        or c.sliding_window < 1
        or (target and not 0 < c.top_k_experts <= c.num_experts)
    ):
        raise ValueError("invalid text configuration")

    def matrix(name, rows, cols):
        if name in matrices:
            p = matrices[name]
            if p["shape"] != [rows, cols] or p["rate"] not in ("lm6", "lm8", "q4_g64"):
                raise ValueError(f"invalid projection {name}")
        else:
            expect(name, (rows, cols), "BF16")

    matrix("lm_head.weight", c.vocab_size, d)
    expect("norm.weight", (d,), "BF16")
    if not target:
        name = "post_projection.weight"
        width = (matrices.get(name) or header[name])["shape"][0]
        matrix(name, width, d)
        matrix("pre_projection.weight", d, 2 * width)
    for i, kind in enumerate(c.layer_types):
        p = f"layers.{i}."
        h = c.dim(kind)
        heads = c.num_global_key_value_heads if kind == FULL else c.num_key_value_heads
        theta, frac = c.rope(kind)
        if (
            kind not in (FULL, SLIDING)
            or h <= 0
            or theta <= 0
            or not 0 < frac <= 1
            or h % 2
            or heads <= 0
            or c.num_attention_heads % heads
        ):
            raise ValueError("invalid attention layout")
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            expect(p + name + "_layernorm.weight", (d,), "BF16")
        if header.get(p + "layer_scalar", {}).get("shape") == []:
            expect(p + "layer_scalar", (), "BF16")
        else:
            expect(p + "layer_scalar", (1,), "BF16")
        a = p + "self_attn."
        expect(a + "q_norm.weight", (h,), "BF16")
        matrix(a + "q_proj.weight", h * c.num_attention_heads, d)
        matrix(a + "o_proj.weight", d, h * c.num_attention_heads)
        matrix(p + "mlp.up_proj.weight", ff, d)
        matrix(p + "mlp.gate_proj.weight", ff, d)
        matrix(p + "mlp.down_proj.weight", d, ff)
        if target:
            expect(a + "k_norm.weight", (h,), "BF16")
            matrix(a + "k_proj.weight", h * heads, d)
            if kind == SLIDING:
                matrix(a + "v_proj.weight", h * heads, d)
            for key in (
                "post_feedforward_layernorm_1",
                "pre_feedforward_layernorm_2",
                "post_feedforward_layernorm_2",
            ):
                expect(p + key + ".weight", (d,), "BF16")
            expect(p + "router.proj.weight", (c.num_experts, d), "BF16")
            expect(p + "router.scale", (d,), "BF16")
            expect(p + "router.per_expert_scale", (c.num_experts,), "BF16")


def validate_layers(root, meta, header):
    c = TextConfig.from_dict(meta["config"])
    if (
        c.moe_intermediate_size <= 0
        or len(meta["experts"]) != len(c.layer_types)
        or c.hidden_size % 4
        or c.moe_intermediate_size % 4
    ):
        raise ValueError("invalid expert dimensions")
    if (
        root / "embed_bf16/embed.bin"
    ).stat().st_size != c.vocab_size * c.hidden_size * 2:
        raise ValueError("invalid embedding size")
    if any("table." + r not in header for r in PERIODS):
        raise ValueError("missing expert codebook")
    total = 0
    for i, layer in enumerate(meta["experts"]):
        end = 0
        for rec in layer:
            rate = rec["rate"]
            if (
                rate not in PERIODS
                or rec["offset"] != end
                or rec["bytes"]
                != expert_bytes(c.hidden_size, c.moe_intermediate_size, rate)
            ):
                raise ValueError(f"invalid expert record in layer {i}")
            end += rec["bytes"]
        if (
            len(layer) != c.num_experts
            or end != (root / f"experts/{i}.bin").stat().st_size
        ):
            raise ValueError(f"invalid layer size {i}")
        total += end
    if total != meta.get("expert_bytes", total) or total > meta.get("budget", total):
        raise ValueError("inconsistent expert budget")


def read_manifest(root, verify=False, *, assistant_for=None):
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_bytes())
    if meta.get("format") != FORMAT or "variants" in meta:
        raise ValueError("expected a Gemma 4 checkpoint variant")
    try:
        for name, desc in meta.get("files", {}).items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("invalid checkpoint filename")
            path = root / name
            if path.stat().st_size != desc["bytes"]:
                raise ValueError(f"invalid file length for {name}")
            if verify:
                digest = hashlib.sha256()
                with path.open("rb") as f:
                    while chunk := f.read(1 << 20):
                        digest.update(chunk)
                if digest.hexdigest() != desc["sha256"]:
                    raise ValueError(f"checksum mismatch for {name}")
        header = _header(root / "weights.safetensors")
        validate_header(meta, header)
        if assistant_for is not None:
            validate_assistant(assistant_for, meta, header)
        if "experts" in meta:
            validate_layers(root, meta, header)
    except (KeyError, IndexError, TypeError, struct.error) as exc:
        raise ValueError(f"invalid Gemma 4 checkpoint: {exc}") from exc
    return meta


def resident_sizes(meta):
    """Return dense and total resident bytes. Embeddings stay on disk."""
    files = meta.get("files", {})
    weights = files.get("weights.safetensors", {}).get("bytes", 0)
    total = sum(
        f["bytes"] for name, f in files.items() if name != "embed_bf16/embed.bin"
    )
    return weights, max(total, weights + meta.get("expert_bytes", 0))


def cache_limit(meta, preset, limit):
    if preset not in PRESETS:
        raise ValueError(f"unknown Gemma 4 preset {preset!r}")
    if limit is None:
        limit = meta["presets"][preset]["expert_cache_bytes"]
    if type(limit) is not int or limit < 0:
        raise ValueError("invalid expert cache size")
    return limit


def validate_assistant(target, meta, tensors):
    c = TextConfig.from_dict(meta["config"])
    post = "post_projection.weight"
    projection = meta["packed"].get(post) or tensors[post]
    width = (projection["shape"] if isinstance(projection, dict) else projection.shape)[
        0
    ]
    if width != target.hidden_size:
        raise ValueError("incompatible assistant projection width")
    if c.vocab_size != target.vocab_size or not set(c.layer_types) <= set(
        target.layer_types
    ):
        raise ValueError("incompatible assistant vocabulary or layer types")
    for kind in set(c.layer_types):
        key = "num_global_key_value_heads" if kind == FULL else "num_key_value_heads"
        heads = getattr(target, key)
        if (
            c.dim(kind) != target.dim(kind)
            or getattr(c, key) != heads
            or c.num_attention_heads % heads
        ):
            raise ValueError("incompatible assistant attention heads")
        if kind == SLIDING and c.sliding_window > target.sliding_window:
            raise ValueError("assistant window exceeds target history")
    return c
