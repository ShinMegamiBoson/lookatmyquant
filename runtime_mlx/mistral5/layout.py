"""Checkpoint invariants shared by both runtimes. No device imports."""

from . import FORMAT, FORMATS, MENUS, MIXED_FORMAT, MIXED_RATES


def validate_layers(meta, c, indices, expert_bytes):
    """Validate before any unchecked device loads. Return mixed record sizes by ID."""
    if (
        meta.get("format") not in FORMATS
        or "variants" in meta
        or (meta["format"] == FORMAT and meta.get("tier") not in MENUS)
    ):
        raise ValueError("unknown Nano tier")
    layers = meta["layers"]
    if set(layers) != {str(i) for i in indices}:
        raise ValueError("missing or unexpected layer")
    if meta["format"] != MIXED_FORMAT:
        if any(
            layer.get("rate") not in MENUS[meta["tier"]] for layer in layers.values()
        ):
            raise ValueError("invalid layer rate")
        return None

    sizes = {r: expert_bytes(c.latent, c.expert_hidden, r) for r in MIXED_RATES}
    expected = {
        "expert_rate_table": list(MIXED_RATES),
        "expert_record_bytes": sizes,
        "expert_offset_unit": "bytes",
        "expert_offset_dtype": "uint32",
        "expert_rate_id_dtype": "uint8",
        "expert_alignment": 16,
    }
    for field, value in expected.items():
        if meta.get(field) != value:
            raise ValueError(f"invalid mixed {field}")
    index_size = 5 * c.experts * len(layers)
    if meta.get("expert_index_bytes", index_size) != index_size:
        raise ValueError("incorrect expert index size")
    sizes = tuple(sizes.values())
    if c.latent % 32 or c.expert_hidden % 32 or any(s % 16 for s in sizes):
        raise ValueError("invalid mixed expert dimensions")
    for i, layer in layers.items():
        offsets, ids = layer.get("expert_offsets"), layer.get("expert_rate_ids")
        if not (
            isinstance(offsets, list)
            and isinstance(ids, list)
            and len(offsets) == len(ids) == c.experts
        ):
            raise ValueError(f"invalid expert index length for layer {i}")
        end = 0
        for offset, rate in zip(offsets, ids, strict=True):
            if type(rate) is not int or not 0 <= rate < len(sizes):
                raise ValueError(f"invalid expert rate ID for layer {i}")
            if type(offset) is not int or offset != end:
                raise ValueError(f"invalid expert offset for layer {i}")
            end += sizes[rate]
        if end >= 1 << 32:
            raise ValueError("mixed layer exceeds uint32 byte offsets")
    return sizes


def validate_books(tables):
    for rate in (*MIXED_RATES, "lm6"):
        if rate not in tables or tuple(tables[rate].shape) != (
            64 if rate == "lm6" else 4096,
        ):
            raise ValueError(f"invalid mixed codebook for {rate}")


def validate_affine(name, meta, codes, scales, biases, int32, bf16):
    rows, cols = meta["shape"]
    if (
        meta.get("bits") != 4
        or meta.get("group_size") != 64
        or cols % 64
        or tuple(codes.shape) != (rows, cols // 8)
        or tuple(scales.shape) != (rows, cols // 64)
        or scales.shape != biases.shape
        or codes.dtype != int32
        or scales.dtype != bf16
        or biases.dtype != bf16
    ):
        raise ValueError(f"invalid q4_g64 matrix {name}")
