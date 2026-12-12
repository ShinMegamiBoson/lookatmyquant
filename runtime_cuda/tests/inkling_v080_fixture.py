"""Small Inkling archives with pack-time dense weights as an independent decoding oracle."""
from dataclasses import dataclass
import json

import numpy as np

from runtime_cuda.inkling_cuda.packed import rotate


# Wire-format constants, deliberately independent of the runtime's dispatch tables.
WIDTHS = {
    "ht1": (1,), "ht2": (2,), "ht3": (3,), "rtr1": (1,), "rtr2": (2,),
    "rtr3": (3,), "rtr4": (4,), "rtr1p5": (1, 2), "rtr2p25": (2, 2, 2, 3),
    "rtr2p5": (2, 3), "rtr2p75": (2, 3, 3, 3), "rtr3p5": (3, 4), "rtr5": (5,),
}
WIRE_ID = dict(zip(("ht1", "ht2", "ht3", "rtr1", "rtr2", "rtr3", "rtr4", "nvfp4",
                    "rtr1p5", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3p5", "rtr5"), range(14)))
DENSE_FORMATS = (*WIDTHS, "lm4", "lm5", "lm6", "lm8")
GU_FORMATS = ("nvfp4", "rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4")
DN_FORMATS = ("ht2", "nvfp4", "rtr1", "ht3", "rtr5", "rtr3p5", "ht1", "rtr2p25", "rtr4")


def _layout(fmt):
    if fmt.startswith("lm"):
        return {"k": int(fmt[2:])}
    group = {"ht1": 4, "ht2": 4, "ht3": 2}.get(fmt, 1)
    count = 2048 // group if group > 1 else 4096
    widths = WIDTHS[fmt]
    return {"k": sum(widths) / len(widths), "g": group, "K": count,
            "hash_mult": 0x9E3779B1 if group > 1 else 0}


def _table(rng, fmt):
    spec = _layout(fmt)
    if fmt.startswith("lm"):
        return np.sort(rng.standard_normal(1 << spec["k"]).astype(np.float16)).astype(np.float32)
    return rng.standard_normal((spec["K"], spec["g"])).astype(np.float16).squeeze()


def _signs(rng, n):
    return rng.choice(np.array([-1, 1], np.int8), size=n)


def _codes_and_values(rng, fmt, n, rows, table):
    """Pack known symbols. The dense oracle walks the encoder's 12-bit state forward."""
    lloyd = fmt.startswith("lm")
    spec = _layout(fmt)
    widths = np.resize([spec["k"]] if lloyd else WIDTHS[fmt], n)
    symbols = rng.integers(1 << widths, size=(rows, n), dtype=np.uint32)
    ends = np.cumsum(widths)
    starts = ends - widths if lloyd else ends[-1] - ends
    bits = np.empty((rows, ends[-1]), np.uint8)
    for bit in range(max(widths)):
        cols = widths > bit
        bits[:, starts[cols] + bit] = (symbols[:, cols] >> bit) & 1
    packed = np.packbits(bits, axis=-1, bitorder="little")
    if lloyd:
        return packed, table[symbols]
    group, count = spec["g"], spec["K"]
    table = table.reshape(count, group)
    values = np.empty((rows, n), np.float32)
    state = np.zeros(rows, np.uint32)
    for col in range(n):
        state = ((state << int(widths[col])) | symbols[:, col]) & 4095
        if (col + 1) % group == 0:
            idx = state if group == 1 else (state * np.uint32(0x9E3779B1)) >> (32 - (count - 1).bit_length())
            values[:, col + 1 - group:col + 1] = table[idx]
    return packed.view("<u4"), values


@dataclass
class _Matrix:
    arrays: dict
    basis: np.ndarray
    pattern: np.ndarray
    gains: np.ndarray

    def project(self, x):
        # Sharing a small dictionary of rows keeps the full 2304-wide fixture inexpensive.
        return (x @ self.basis.T)[:, self.pattern] * self.gains

    def dense(self):
        return self.basis[self.pattern] * self.gains[:, None]


def _matrix(rng, fmt, m, n, table=None):
    rows = min(m, 31)
    pattern = rng.integers(rows, size=m)
    if fmt == "nvfp4":
        mags = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
        e2m1 = np.concatenate((mags, -mags))
        q = rng.integers(16, size=(rows, n), dtype=np.uint8)
        codes = q[:, ::2] | (q[:, 1::2] << 4)
        scale_bytes = rng.integers(40, 56, size=(rows, n // 16), dtype=np.uint8)
        scales = (1 + (scale_bytes & 7) / 8) * 2.0 ** ((scale_bytes >> 3).astype(int) - 7)
        outer = np.float32(.4 / np.sqrt(n))
        basis = (e2m1[q] * np.repeat(scales, 16, axis=1)).astype(np.float32)
        arrays = {"codes": codes[pattern], "scales": scale_bytes[pattern], "outer": outer}
        return _Matrix(arrays, basis, pattern, np.full(m, outer, np.float32))
    codes, basis = _codes_and_values(rng, fmt, n, rows, table)
    scales = (rng.uniform(.4, .8, m) / np.sqrt(n)).astype(np.float16)
    arrays = {"codes": codes[pattern], "scales": scales}
    if fmt.startswith("lm"):
        # The v4 five-bit packer stores 32-bit words. Other LM streams use bytes.
        packed = arrays["codes"].view(np.int32) if fmt == "lm5" else arrays["codes"].ravel()
        arrays.update(codes=packed, levels=table)
    return _Matrix(arrays, basis, pattern, scales.astype(np.float32))


def linear_case(fmt, *, n=128, m=32, out_rot=True, seed=41):
    rng = np.random.default_rng(seed)
    table = _table(rng, fmt)
    matrix = _matrix(rng, fmt, m, n, table)
    signs = _signs(rng, n)
    arrays = {f"lin_test_{k}": v for k, v in matrix.arrays.items()}
    arrays["lin_test_signs_in"] = signs
    meta = dict(fmt=fmt, n=n, m=m, safe="test", out_rot=out_rot, **_layout(fmt))
    x = rng.normal(0, .5, (33, n)).astype(np.float32)
    y = matrix.project(rotate(x, signs))
    if out_rot:
        arrays["lin_test_signs_out"] = _signs(rng, m)
        y = rotate(y, arrays["lin_test_signs_out"], inverse=True)
    return meta, arrays, {} if fmt.startswith("lm") else {fmt: table}, x, y


class LatinTokenizer:
    """Every third token is excluded. Distribute them across every bucket."""
    def decode(self, ids, **kwargs):
        return "水" if ids[0] % 3 == 0 else "A"


def vocab_case(directory, n, extension="npz", *, formats=DENSE_FORMATS):
    rng = np.random.default_rng(216)
    rows = 8
    vocab = rows * len(formats)
    # Mix the bucket order, while keeping exactly 2 or 3 Latin exclusions per bucket.
    order = np.arange(vocab, dtype=np.int32)[::-1].copy()
    arrays, meta, luts = {"order": order}, [], {}
    weights = np.empty((vocab, n), np.float32)
    for kb, fmt in enumerate(formats):
        table = _table(rng, fmt)
        matrix = _matrix(rng, fmt, rows, n, table)
        signs = _signs(rng, n)
        arrays.update({f"b{kb}_{k}": v for k, v in matrix.arrays.items()})
        if fmt == "lm5" and extension == "npz":
            arrays[f"b{kb}_codes"] = matrix.arrays["codes"].view(np.uint8).ravel()
        arrays[f"b{kb}_signs_in"] = signs
        meta.append(dict(kb=kb, opt=fmt, rows=rows, **_layout(fmt)))
        weights[order[kb * rows:(kb + 1) * rows]] = rotate(matrix.dense(), signs, inverse=True)
        if not fmt.startswith("lm"):
            luts[fmt] = table
    for name in ("head", "embed"):
        (directory / f"{name}_meta.json").write_text(json.dumps(meta))
        path = directory / f"{name}_packed.{extension}"
        if extension == "npz":
            np.savez(path, **arrays)
        else:
            from safetensors.numpy import save_file
            save_file(arrays, str(path))
    norm = rng.uniform(.7, 1.2, n).astype(np.float32)
    return luts, norm, weights, np.arange(vocab) % 3 != 0


@dataclass
class _MoECase:
    arrays: dict
    luts: dict
    router: np.ndarray
    bias: np.ndarray
    x: np.ndarray
    top_k: int
    expert_weights: dict

    def reference(self, tokens):
        x = self.x[:tokens]
        scores = 1 / (1 + np.exp(-(x @ self.router.T)))
        chosen = np.argsort(-(scores + self.bias), axis=1)[:, :self.top_k]
        w = np.take_along_axis(scores, chosen, axis=1)
        w /= w.sum(axis=1, keepdims=True)
        result = np.zeros_like(x)
        for expert in np.unique(chosen):
            idx, slots = np.where(chosen == expert)
            hidden = x[idx]
            for side in ("gu", "dn"):
                fmt, matrix = self.expert_weights[side][expert]
                y = matrix.project(hidden if fmt == "nvfp4" else rotate(hidden, self.arrays[f"{side}_signs_in"]))
                if fmt != "nvfp4" and f"{side}_signs_out" in self.arrays:
                    y = rotate(y, self.arrays[f"{side}_signs_out"], inverse=True)
                if side == "gu":
                    gate, up = np.split(y, 2, axis=1)
                    hidden = (4 * np.tanh(gate / 4)) / (1 + np.exp(-gate)) * (25 * np.tanh(up / 25))
            result[idx] += w[idx, slots, None] * y
        return result


def moe_case(*, h=128, i=128, experts=18, top_k=8, out_rot=True, legacy=False, seed=71):
    rng = np.random.default_rng(seed)
    legacy_fmts = tuple(WIRE_ID)[:8]
    gu = legacy_fmts if legacy else GU_FORMATS
    dn = legacy_fmts[1:] + legacy_fmts[:1] if legacy else DN_FORMATS
    luts = {fmt: _table(rng, fmt) for fmt in dict.fromkeys(gu + dn) if fmt != "nvfp4"}
    arrays, weights = {}, {}
    for side, formats, m, n in (("gu", gu, 2 * i, h), ("dn", dn, h, i)):
        arrays[f"{side}_signs_in"] = _signs(rng, n)
        if out_rot:
            arrays[f"{side}_signs_out"] = _signs(rng, m)
        by_fmt = {}
        for fmt in formats:
            slots = 2 if h <= 256 and experts > len(formats) else 1
            by_fmt[fmt] = [_matrix(rng, fmt, m, n, luts.get(fmt)) for _ in range(slots)]
            for key in by_fmt[fmt][0].arrays:
                arrays[f"{side}_{fmt}_{key}"] = np.stack([matrix.arrays[key] for matrix in by_fmt[fmt]])
        side_map, weights[side] = [], []
        for e in range(experts):
            fmt = formats[e % len(formats)]
            loc = (e // len(formats)) % len(by_fmt[fmt])
            side_map.append((WIRE_ID[fmt], loc))
            weights[side].append((fmt, by_fmt[fmt][loc]))
        arrays[f"{side}_map"] = np.asarray(side_map, np.int16)
    # A rotating window of eight independent routes covers all formats, with a large
    # selection margin so rounding of the fast router never changes expert identity.
    active = min(18, experts)
    router = np.zeros((experts, h), np.float32)
    router[np.arange(active), np.arange(active)] = 1
    bias = np.zeros(experts, np.float32)
    bias[active:] = -2
    x = rng.normal(0, .6, size=(33, h)).astype(np.float16).astype(np.float32)
    x[:, :active] = -1
    for t in range(33):
        x[t, (t + np.arange(top_k)) % active] = .5 + np.arange(top_k) * .125
    return _MoECase(arrays, luts, router, bias, x, top_k, weights)
