"""Decode the codebooks and rotations stored with the release."""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import torch

from deepseek_v41.codecs import (
    NAMES,
    RATES,
    _schedule,
    expert_bytes,
    expert_layout,
    inverse_rows,
    read_manifest,
    rotation_keys,
)

from . import arch


@lru_cache(None)
def _layout(rate, n, device):
    seq, bits, g = _schedule(rate)
    if n % (g * len(seq)):
        raise ValueError("trellis row must hold whole periods")
    widths = torch.tensor(seq, device=device, dtype=torch.int32).repeat(
        n // g // len(seq)
    )
    ends = widths.cumsum(0, dtype=torch.int32)
    return widths, ((ends - 1) // 32).long(), (-ends) % 32, (1 << bits) - 1


def unpack_states(words, rate, n):
    _, word, shift, mask = _layout(rate, n, words.device)
    data = torch.nn.functional.pad(words, (1, 0))
    # Only the bottom 12 bits of this unsigned right shift are needed.
    low = (data[..., word + 1].long() & 0xFFFFFFFF) >> shift
    return (low | (data[..., word].long() << (32 - shift))) & mask


def _unpack_lm6(data):
    a, b, c = data.int().unflatten(-1, (-1, 3)).unbind(-1)
    v = a | b << 8 | c << 16
    return (torch.stack((v, v >> 6, v >> 12, v >> 18), -1) & 63).flatten(-2)


def _decode_rows(
    data,
    scales,
    n,
    rate,
    seed,
    table=None,
    tables=None,
    *,
    reproducible=True,
    dtype=torch.float32,
):
    table = table.to(data.device)
    if rate.startswith("rtr"):
        idx = unpack_states(data, rate, n)
    else:
        idx = _unpack_lm6(data) if rate == "lm6" else data
    q = table[idx.long()].reshape(*data.shape[:-1], n)
    z = q * scales.float()[..., None]
    b, scale = [tables[k].to(data.device) for k in rotation_keys(n, seed)]
    return inverse_rows(
        z,
        b,
        scale,
        stack=torch.stack,
        cat=torch.cat,
        fast_dtype=None if reproducible else dtype,
    ).to(dtype)


class Weights(NamedTuple):
    w1: torch.Tensor
    w2: torch.Tensor
    w3: torch.Tensor


@dataclass
class ExpertBlob:
    data: torch.Tensor
    dim: int
    inter: int
    rate: str
    seed: int = 0

    def __post_init__(self):
        if self.data.dtype != torch.uint8 or self.data.size(-1) != expert_bytes(
            self.dim, self.inter, self.rate
        ):
            raise ValueError("invalid expert stride")

    @property
    def nbytes(self):
        return self.data.numel()

    def __bytes__(self):
        return self.data.detach().cpu().numpy().tobytes()

    def parts(self):
        offset = 0
        for m, n, a, b in expert_layout(self.dim, self.inter, self.rate):
            data = self.data[..., offset : offset + a]
            scales = self.data[..., offset + a : offset + a + b]
            offset += a + b
            if self.rate == "mxfp4":
                yield (
                    data.unflatten(-1, (m, n // 2)),
                    scales.unflatten(-1, (m, n // 32)),
                    n,
                )
            else:
                yield (
                    data.view(torch.int32).unflatten(-1, (m, -1)),
                    scales.view(torch.float16),
                    n,
                )

    def _scale(self, i):
        return list(self.parts())[i][1]

    row_scale_w1 = property(lambda self: self._scale(0))
    row_scale_w2 = property(lambda self: self._scale(1))
    row_scale_w3 = property(lambda self: self._scale(2))


def decode_expert_single_rate(
    blob, *, tables=None, dtype=torch.float32, reproducible=True, row_scales=None
):
    out = []
    for j, (data, s, n) in enumerate(blob.parts()):
        if row_scales is not None:
            s = row_scales[j]
        if blob.rate == "mxfp4":
            w = arch.dequant_mxfp4(data, s)
        else:
            w = _decode_rows(
                data,
                s,
                n,
                blob.rate,
                blob.seed,
                tables[blob.rate] if tables else None,
                tables,
                reproducible=reproducible,
                dtype=dtype,
            )
        out.append(w.to(dtype))
    return Weights(*out)


def decode_dense_matrix(p, table=None, tables=None, *, reproducible=True):
    if p["rate"] == "bf16_passthrough":
        return p["weight"]
    if p["rate"] == "fp8_passthrough":
        return arch.dequant_fp8_block(p["weight"], p["scale"])
    return _decode_rows(
        p["codes"],
        p["scales"],
        p["shape"][-1],
        p["rate"],
        0,
        table,
        tables,
        reproducible=reproducible,
    )


__all__ = [
    "NAMES",
    "RATES",
    "ExpertBlob",
    "expert_bytes",
    "expert_layout",
    "read_manifest",
    "rotation_keys",
]
