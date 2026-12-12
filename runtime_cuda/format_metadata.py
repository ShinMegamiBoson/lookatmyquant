"""Packed Inkling formats shared by the CUDA engines and pack validator."""
from functools import lru_cache

import numpy as np

HASH_MULT_U32 = 0x9E3779B1
# These slots are shared by the CUDA and Metal MoE kernels, independent of on-disk format IDs.
_CANONICAL_PERIODIC_SLABS = ("rtr1p5", "rtr2", "rtr2p25", "rtr2p5", "rtr2p75", "rtr3", "rtr3p5", "rtr4")

# The widths run in column order. The last column's bits occupy the low end of the row.
PERIODIC_RTR_KSEQ: dict[str, tuple[int, ...]] = {
    "rtr1": (1,), "rtr2": (2,), "rtr3": (3,), "rtr4": (4,),
    "rtr1p5": (1, 2), "rtr2p25": (2, 2, 2, 3), "rtr2p5": (2, 3),
    "rtr2p75": (2, 3, 3, 3), "rtr3p5": (3, 4), "rtr5": (5,),
}
CUSTOM_RTR_FORMATS = frozenset(fmt for fmt, steps in PERIODIC_RTR_KSEQ.items()
                               if len(steps) > 1 or steps[0] > 4)


def is_rtr_fmt(fmt: str) -> bool:
    return fmt in PERIODIC_RTR_KSEQ


def rtr_wpr(n: int, fmt: str) -> int:
    """Number of 32-bit words in an unpadded scalar trellis row."""
    steps = PERIODIC_RTR_KSEQ[fmt]
    periods, partial = divmod(n, len(steps))
    words, tail_bits = divmod(periods * sum(steps), 32)
    if n < 0 or partial or tail_bits:
        raise ValueError(f"{fmt} row of {n} columns must span whole periods and whole 32-bit words")
    return words


def rtr_period_offsets(steps: tuple[int, ...]) -> tuple[int, ...]:
    """Bit offset of each state relative to the low bit of its period."""
    return tuple(sum(steps[i + 1:]) for i in range(len(steps)))


def rtr_bit_offsets(n: int, steps: tuple[int, ...]) -> np.ndarray:
    """Bit position of each 12-bit state in a last-column-first trellis row."""
    periods = np.arange(n // len(steps) - 1, -1, -1, dtype=np.int32) * sum(steps)
    if len(steps) == 1:
        return periods
    return (periods[:, None] + np.array(rtr_period_offsets(steps), dtype=np.int32)).reshape(n)


@lru_cache(maxsize=8)
def normalized_hadamard(size: int) -> np.ndarray:
    """Normalized Sylvester matrix for an inverse block rotation."""
    if size < 1 or size & (size - 1):
        raise ValueError("Hadamard block size must be a positive power of two")
    matrix = np.ones((1, 1), dtype=np.float32)
    while len(matrix) < size:
        matrix = np.block([[matrix, matrix], [matrix, -matrix]])
    return matrix / np.float32(np.sqrt(size))


# Inkling's on-disk IDs. Qwen4 packs have a separate numbering in qwen4/codec.py.
ID_TO_FMT = {
    0: "ht1", 1: "ht2", 2: "ht3", 3: "rtr1", 4: "rtr2", 5: "rtr3", 6: "rtr4",
    8: "rtr1p5", 9: "rtr2p25", 10: "rtr2p5", 11: "rtr2p75", 12: "rtr3p5", 13: "rtr5",
}
NVFP4_FID = 7  # experts only; not a trellis format, so not in ID_TO_FMT / FMT_PARAMS
EXPERT_FIDS = {**ID_TO_FMT, NVFP4_FID: "nvfp4"}
# Lloyd-Max matrices use named buckets on disk and distinct dispatch IDs in the dense kernels.
FMT_ID = {fmt: fid for fid, fmt in EXPERT_FIDS.items()}
FMT_ID.update(lm4=14, lm5=15, lm6=16, lm8=17)
# fmt -> (average bits per weight, weights per state, table entries, hash multiplier)
FMT_PARAMS = {
    "ht1": (1, 4, 512, HASH_MULT_U32),
    "ht2": (2, 4, 512, HASH_MULT_U32),
    "ht3": (3, 2, 1024, HASH_MULT_U32),
    **{fmt: (steps[0] if len(steps) == 1 else sum(steps) / len(steps), 1, 4096, 0)
       for fmt, steps in PERIODIC_RTR_KSEQ.items()},
}


def embedded_lut_format(key: str) -> str | None:
    """Resolve a layer tensor named lut_<format> or luts.<format>."""
    for prefix in ("lut_", "luts."):
        if key.startswith(prefix):
            fmt = key[len(prefix):]
            return fmt if fmt in FMT_PARAMS else None
    return None

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@lru_cache(maxsize=1)
def e4m3_table_np() -> np.ndarray:
    """float32[256], the same table as runtime_mlx's `nvfp4_luts_mx` (the NaN code 0x7F / 0xFF reads as 0)."""
    t = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp, mant = (b >> 3) & 0xF, b & 0x7
        if exp == 15 and mant == 7:
            t[b] = 0.0
        elif exp == 0:
            t[b] = sign * (mant / 8.0) * 2.0**-6
        else:
            t[b] = sign * (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
    return t
