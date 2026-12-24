"""Decoder for little-endian mixed-rate records and the affine spine."""

from functools import lru_cache

import torch

from runtime_mlx.gemma4.layout import (
    block_size,
    expert_bytes,
    layout,
    offsets,
    row_bits,
    row_words,
)

__all__ = [
    "block_size",
    "decode_dense_matrix",
    "expert_bytes",
    "indices",
    "layout",
    "rotate",
    "row_words",
    "signs",
    "unpack_record",
]


@lru_cache(None)
def signs(cols, seed, device):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(2, (cols,), generator=g).float().mul_(2).sub_(1).to(device)


def rotate(x, seed=0, inverse=False):
    n = x.size(-1)
    b = block_size(n)
    sign = signs(n, seed, x.device)
    z = x.float() if inverse else x.float() * sign
    stride = 1
    while stride < b:
        a, c = z.reshape(-1, 2, stride).unbind(1)
        z = torch.stack((a + c, a - c), 1)
        stride *= 2
    z = z.reshape_as(x) * (b**-0.5)
    return z * sign if inverse else z


@lru_cache(None)
def _windows(n, rate, device):
    bits = torch.tensor(offsets(n, rate), dtype=torch.long, device=device)
    return bits // 32, bits % 32


def indices(data, rate, n):
    if rate == "lm8":
        return data.long()
    if rate == "lm6":
        a, b, c = data.int().unflatten(-1, (-1, 3)).unbind(-1)
        v = a | (b << 8) | (c << 16)
        return (torch.stack((v, v >> 6, v >> 12, v >> 18), -1) & 63).flatten(-2).long()
    if rate in ("lm4", "q4_g64"):
        x = data.view(torch.uint8)
        return torch.stack((x & 15, x >> 4), -1).flatten(-2).long()
    # Keep the deployed decoder independent of the compiler and its HF cache.
    if data.dtype not in (torch.int32, torch.uint32) or data.shape[-1] != row_words(
        n, rate
    ):
        raise ValueError("invalid trellis row")
    index, shift = _windows(n, rate, data.device)
    words = torch.nn.functional.pad(data.long() & 0xFFFFFFFF, (0, 1))
    tail = row_bits(n, rate) % 32
    if tail:
        words[..., -2] &= (1 << tail) - 1
    return (
        (words[..., index] >> shift) | (words[..., index + 1] << (32 - shift))
    ) & 4095


def decode_dense_matrix(p, *, dtype=torch.float32, table=None):
    rate = p["rate"]
    idx = indices(p["codes"], rate, p["shape"][1])
    s = p["scales"]
    if rate == "q4_g64":
        out = (
            idx.view(*s.shape, 64) * s.float()[..., None]
            + p["biases"].float()[..., None]
        )
        return out.to(s.dtype).flatten(-2).to(dtype)
    if table is None:
        raise ValueError(f"missing packed table for {rate}")
    return rotate(table[idx] * s.float()[:, None], p["seed"], inverse=True).to(dtype)


def unpack_record(blob, dim, inter, rate):
    parts, size = layout(dim, inter, rate)
    if blob.dtype != torch.uint8 or blob.shape != (size,) or not blob.is_contiguous():
        raise ValueError("invalid expert record")
    data = [
        blob[off : off + n]
        .view(torch.int32 if dt == "I32" else torch.float16)
        .view(shape)
        for off, n, dt, shape in parts
    ]
    return tuple(
        {
            "codes": data[i],
            "scales": data[i + 1],
            "rate": rate,
            "seed": 0,
            "shape": shape,
        }
        for i, shape in ((0, (2 * inter, dim)), (2, (dim, inter)))
    )
