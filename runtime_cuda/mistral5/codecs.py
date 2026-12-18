"""Two-matrix Row Trellis and Lloyd-Max formats for the Nano checkpoint.

The blob has four contiguous sections: W1 codes, W1 scales, W2 codes, W2
scales. Dimensions, rotation seed and rate belong to the layer manifest.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import accumulate

import torch

from runtime_mlx.mistral5 import PERIODS

from .arch import dequant_mxfp4

TRELLIS_RATES = tuple(PERIODS)
RATES = {rate: sum(widths) / len(widths) for rate, widths in PERIODS.items()}
RATES.update(lm4=4, lm6=6, lm8=8, mxfp4=4)


def periodic_k_seq(spec) -> tuple[int, ...]:
    """Resolve a rate tag, numeric rate, or explicit sequence of shift widths."""
    if isinstance(spec, (int, float)):
        spec = format(spec, "g").replace(".", "p")
    if isinstance(spec, str):
        try:
            return PERIODS["rtr" + spec.removeprefix("rtr")]
        except KeyError:
            raise ValueError(f"unknown periodic trellis rate {spec!r}") from None
    widths = tuple(spec)
    if not widths or any(type(k) is not int or k < 1 for k in widths):
        raise ValueError("a trellis period needs positive integer shift widths")
    return widths


def _is_prime(q: int) -> bool:
    return q > 1 and all(q % d for d in range(2, math.isqrt(q) + 1))


def _paley(q: int) -> torch.Tensor:
    """Paley's first construction: a ±1 Hadamard matrix of order q + 1, for a prime q ≡ 3 (mod 4)."""
    squares = {(x * x) % q for x in range(1, q)}
    chi = torch.tensor(
        [0.0] + [1.0 if a in squares else -1.0 for a in range(1, q)],
        dtype=torch.float64,
    )
    Q = chi[(torch.arange(q)[None, :] - torch.arange(q)[:, None]) % q]
    S = torch.zeros(q + 1, q + 1, dtype=torch.float64)
    S[0, 1:], S[1:, 0], S[1:, 1:] = 1, -1, Q
    return S + torch.eye(q + 1, dtype=torch.float64)


@lru_cache(maxsize=128)
def hadamard_order(n: int) -> tuple[int, int]:
    """Exponent a and base p in the native Sylvester ⊗ Paley construction, n = 2^a p."""
    for a in range(n.bit_length() - 1, -1, -1):
        if n % 2**a:
            continue
        p = n // 2**a
        if p in (1, 2) or (_is_prime(p - 1) and (p - 1) % 4 == 3):
            return a, p
    raise ValueError(f"no Hadamard construction here for order {n}")


def hadamard_factors(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A and B with hadamard(n) = (A ⊗ B) / √n. Split a pure power of two before allocating either factor."""
    a, p = hadamard_order(n)
    if p == 1:
        left = a if a <= 1 else a // 2
        return _sylvester(left), _sylvester(a - left)
    return _sylvester(a), (_sylvester(1) if p == 2 else _paley(p - 1))


def _sylvester(a: int) -> torch.Tensor:
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < 2**a:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def _rht_signs(n: int, seed: int) -> torch.Tensor:
    return torch.where(
        torch.rand(
            n, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
        )
        < 0.5,
        -1.0,
        1.0,
    )


def _fp32_rht_factors(n, seed, device):
    a, b = hadamard_factors(n)
    return (
        a.to(device, torch.float32) / math.sqrt(n),
        b.to(device, torch.float32),
        _rht_signs(n, seed).to(device, torch.float32),
    )


def _rotate_rows(x, factors, inverse=False):
    a, b, signs = factors
    z = (x if inverse else x * signs).reshape(-1, len(a), len(b))
    with torch.autocast(x.device.type, enabled=False):
        if inverse:
            return (a.T @ z @ b).reshape_as(x) * signs
        return (a @ z @ b.T).reshape_as(x)


def periodic_bit_offsets(n: int, k_seq: tuple[int, ...]) -> list[int]:
    """Bit position of each chronological symbol, counting from the row's least significant bit."""
    k_seq = periodic_k_seq(k_seq)
    if n < 0 or n % len(k_seq):
        raise ValueError("the row must contain a whole number of trellis periods")
    periods = n // len(k_seq)
    total = periods * sum(k_seq)
    return [total - end for end in accumulate(k_seq * periods)]


def unpack_periodic_trellis_u32(
    packed_i32: torch.Tensor, n: int, k_seq: tuple[int, ...], L: int = 12
) -> torch.Tensor:
    """Read each state directly from its L-bit window, zero-extending above the row's payload."""
    k_seq = periodic_k_seq(k_seq)
    offsets = torch.tensor(
        periodic_bit_offsets(n, k_seq), device=packed_i32.device, dtype=torch.long
    )
    total = n // len(k_seq) * sum(k_seq)
    if (
        not max(k_seq) <= L <= 32
        or packed_i32.ndim == 0
        or packed_i32.shape[-1] != (total + 31) // 32
    ):
        raise ValueError("invalid periodic trellis state width or packed row length")
    if packed_i32.dtype not in (torch.int32, torch.uint32):
        raise ValueError("expected 32-bit packed words")
    words = torch.nn.functional.pad(packed_i32.long() & 0xFFFFFFFF, (0, 1))
    if total % 32:
        words[..., -2] &= (1 << (total % 32)) - 1
    word, shift = offsets // 32, offsets % 32
    return ((words[..., word] >> shift) | (words[..., word + 1] << (32 - shift))) & (
        (1 << L) - 1
    )


@lru_cache(None)
def _factors(n, seed, device):
    return _fp32_rht_factors(n, seed, device)


def rotate(x, seed=0, inverse=False):
    return _rotate_rows(
        x.float(), _factors(x.size(-1), seed, x.device), inverse=inverse
    )


def _lm6_unpack(data):
    a, b, c = data.int().unflatten(-1, (-1, 3)).unbind(-1)
    v = a | (b << 8) | (c << 16)
    return (torch.stack((v, v >> 6, v >> 12, v >> 18), -1) & 63).flatten(-2)


def _indices(data, rate, n):
    if rate == "lm4":
        return torch.stack((data & 15, data >> 4), -1).flatten(-2).long()
    if rate == "lm6":
        return _lm6_unpack(data).long()
    if rate == "lm8":
        return data.long()
    return unpack_periodic_trellis_u32(data, n, periodic_k_seq(rate))


def block_rotate(x, seed, block, inverse=False):
    if not block:
        return rotate(x, seed, inverse)
    # Reuse the full-width random sign vector, repeating only the orthogonal block.
    signs = _factors(x.size(-1), seed, x.device)[2]
    a, b, _ = _factors(block, 0, x.device)
    y = (x.float() if inverse else x.float() * signs).reshape(-1, len(a), len(b))
    return (
        (a.T @ y @ b).reshape_as(x) * signs if inverse else (a @ y @ b.T).reshape_as(x)
    )


def _reconstruct(table, idx, scale, seed, block=0):
    return block_rotate(table[idx] * scale.float()[:, None], seed, block, inverse=True)


def decode_dense_matrix(p, *, dtype=torch.float32, table=None):
    data, s, rate = p["codes"], p["scales"], p["rate"]
    if rate == "q4_g64":
        # MLX packs the earliest column in the low nibble of each byte.
        raw = data.view(torch.uint8)
        q = torch.stack((raw & 15, raw >> 4), -1).reshape(*s.shape, 64)
        w = q * s.float()[..., None] + p["biases"].float()[..., None]
        return w.flatten(-2).to(s.dtype).to(dtype)
    if rate == "mxfp4":
        return dequant_mxfp4(data, s).to(dtype)
    m, n = p["shape"]
    if table is None:
        raise ValueError(f"missing bundled codebook for {rate}")
    table = table.to(data.device, torch.float32)
    result = torch.empty((m, n), device=data.device, dtype=dtype)
    for j in range(0, m, max(1, (1 << 22) // n)):
        sl = slice(j, j + max(1, (1 << 22) // n))
        result[sl] = _reconstruct(
            table, _indices(data[sl], rate, n), s[sl], p["seed"], p.get("block", 0)
        )
    return result


def _layout(dim, inter, rate):
    for m, n in ((inter, dim), (dim, inter)):
        if rate == "mxfp4":
            yield (m, n // 2), torch.uint8
            yield (m, n // 32), torch.uint8
        else:
            if rate.startswith("lm"):
                yield (m, n * RATES[rate] // 8), torch.uint8
            else:
                yield (m, math.ceil(n * RATES[rate] / 32)), torch.int32
            yield (m,), torch.float16


def expert_bytes(dim=768, inter=4096, rate="rtr2p5"):
    return sum(
        math.prod(shape) * dtype.itemsize for shape, dtype in _layout(dim, inter, rate)
    )


def batch_parts(records, dim, inter, rate):
    offset = 0
    for shape, dtype in _layout(dim, inter, rate):
        size = math.prod(shape) * dtype.itemsize
        yield records[:, offset : offset + size].view(dtype).view(len(records), *shape)
        offset += size
    if offset != records.size(1):
        raise ValueError("unexpected record stride")


def decode_batch(records, dim, inter, rate, *, table=None, dtype=torch.float32):
    parts = iter(batch_parts(records, dim, inter, rate))
    for rows, cols in ((inter, dim), (dim, inter)):
        p = {
            "rate": rate,
            "shape": (len(records) * rows, cols),
            "seed": 0,
            "codes": next(parts).flatten(0, 1),
            "scales": next(parts).flatten(0, 1),
        }
        yield decode_dense_matrix(p, dtype=dtype, table=table).view(
            len(records), rows, cols
        )
