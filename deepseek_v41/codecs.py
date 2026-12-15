"""On-disk layout, manifest validation and shared rotation math."""

import json
import math
from pathlib import Path

FORMAT = "deepseek-v41-lamq-v1"
RATES = {f"rtr{k // 2}" + ("p5" if k % 2 else ""): k / 2 for k in range(1, 9)}
RATES.update(lm6=6, lm8=8)
TIERS = {"mxfp4", "single_rate", "stacked_cond", "pure_lru"}
NAMES = ("w1", "w2", "w3")


def _schedule(rate):
    if rate == "rtr0p5":
        return (1,), 10, 2
    k = RATES[rate]
    return ((int(k), math.ceil(k)) if k % 1 else (int(k),)), 12, 1


def inverse_rows(x, b, scale, *, stack, cat, evaluate=None, fast_dtype=None):
    """Invert (Sylvester x Paley) using the same FP32 tree on CPU, Metal and CUDA.

    Generic batched matrix products can silently select reduced precision.
    Sum the Sylvester dimension with butterflies and the small signed Paley
    dot products by balanced pairs. Bound the latter's temporary storage.
    """
    shape, n = x.shape, x.shape[-1]
    width = 1 if n.bit_count() == 1 else len(b)
    h = width
    z = x.reshape(-1, n)
    while h < n:
        pair = z.reshape(len(z), -1, 2, h)
        u, v = pair[:, :, 0], pair[:, :, 1]
        z = stack((u + v, u - v), 2).reshape(-1, n)
        h *= 2
    if width > 1:
        rows = z.reshape(-1, width)
        if fast_dtype is not None:
            # The Paley order comes from the stored rotation. In particular,
            # the odd factors of dim/inter need not be the actual matrix sizes.
            z = rows.to(fast_dtype) @ b.to(fast_dtype)
            return (z.reshape(shape) * scale).to(fast_dtype)
        parts = []
        chunk = (1 << 23) // (width * width)
        for j in range(0, len(rows), chunk):
            p = rows[j : j + chunk, None, :] * b.T
            while p.shape[-1] > 1:
                half = p.shape[-1] // 2
                y = p[..., :half] + p[..., half : 2 * half]
                p = cat((y, p[..., -1:]), -1) if p.shape[-1] % 2 else y
            parts.append(p[..., 0])
            if evaluate is not None and len(rows) > chunk:
                evaluate(parts[-1])
        z = cat(parts, 0)
    return z.reshape(shape) * scale


def rotation_keys(n, seed):
    return f"paley.{n}", f"sign_scale.{n}.{seed}"


def expert_layout(dim, inter, rate):
    """(rows, columns, code bytes, scale bytes) in w1, w2, w3 order."""
    for m, n in ((inter, dim), (dim, inter), (inter, dim)):
        if rate == "mxfp4":
            if n % 32:
                raise ValueError("MXFP4 requires groups of 32")
            yield m, n, m * n // 2, m * n // 32
        else:
            yield m, n, m * 4 * math.ceil(n * RATES[rate] / 32), 2 * m


def expert_bytes(dim, inter, rate):
    return sum(a + b for _, _, a, b in expert_layout(dim, inter, rate))


def read_manifest(directory):
    root = Path(directory)
    m = json.loads((root / "manifest.json").read_text())
    if m["format"] != FORMAT or m["tier"] not in TIERS:
        raise ValueError("unsupported bundle")
    total = 0
    for files in (m["files"], m["companion_bytes"]):
        for path, size in files.items():
            if (root / path).stat().st_size != size:
                raise ValueError(f"wrong size for {path}")
            total += size
    if total != m["total_bytes"]:
        raise ValueError("manifest byte total mismatch")
    c = m["config"]
    if len(m["layers"]) != c["n_layers"]:
        raise ValueError("layer count mismatch")
    for i, layer in enumerate(m["layers"]):
        if layer["layer_id"] != i:
            raise ValueError("layer order mismatch")
        if layer.get("source") == "hf" and "hf_dir" in m:
            if not (root / m["hf_dir"] / "model.safetensors.index.json").is_file():
                raise ValueError("missing partial bundle checkpoint")
            continue
        for k in ("base", "res") if m["tier"] == "stacked_cond" else ("single",):
            info = layer[k]
            size = expert_bytes(c["dim"], c["moe_inter_dim"], info["rate"])
            if (
                size != info["stride"]
                or m["files"][info["path"]] != size * c["n_routed_experts"]
            ):
                raise ValueError("expert layout mismatch")
    return m
