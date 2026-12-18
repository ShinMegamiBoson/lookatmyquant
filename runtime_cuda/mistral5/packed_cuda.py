"""Fused bit-window decode and routed matrix multiplication for Nano."""

from functools import lru_cache

import torch

from . import codecs as codec
from .kernels import _group_ids

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _project(
        X,
        W,
        Sc,
        LUT,
        Offsets,
        Ids,
        Order,
        Bounds,
        Tile,
        Ends,
        Out,
        K: tl.constexpr,
        N: tl.constexpr,
        E,
        REPEAT: tl.constexpr,
        WS: tl.constexpr,
        SS: tl.constexpr,
        ROW: tl.constexpr,
        LM: tl.constexpr,
        HEAD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        tile = tl.program_id(0)
        rows = tl.program_id(1) * BN + tl.arange(0, BN)
        lanes = tl.arange(0, BM)
        if LM != 0:
            expert = 0
            slots = tile * BM + lanes
            live = slots < E
        elif BM == 1:
            expert = tl.load(Ids + tile)
            slots = tile + lanes
            live = lanes == 0
        else:
            expert = tl.load(Tile + tile)
            if expert >= E:
                return
            positions = (
                tl.load(Bounds + expert) + (tile - tl.load(Ends + expert)) * BM + lanes
            )
            live = positions < tl.load(Bounds + expert + 1)
            slots = tl.load(Order + positions, mask=live, other=0)
        base = W + expert * WS + rows[:, None] * ROW
        if BM == 1:
            acc = tl.full((BN, BK), 0.0, tl.float32)
        else:
            acc = tl.full((BM, BN), 0.0, tl.float32)
        for start in range(0, K, BK):
            j = start + tl.arange(0, BK)
            if LM == 8:
                idx = tl.load(base + j[None, :]).to(tl.int32)
            elif LM == 6:
                off = (j * 6) // 8
                a = tl.load(base + off[None, :]).to(tl.int32)
                b = tl.load(base + tl.minimum(off + 1, ROW - 1)[None, :]).to(tl.int32)
                idx = ((a | (b << 8)) >> ((j * 6) % 8)[None, :]) & 63
            else:
                pos = tl.load(Offsets + j)
                word = pos // 32
                shift = (pos % 32).to(tl.uint32)
                lo = tl.load(base + word[None, :]).to(tl.uint32)
                hi = tl.load(
                    base + (word + 1)[None, :], mask=(word + 1 < ROW)[None, :], other=0
                ).to(tl.uint32)
                carry = tl.where(
                    shift[None, :] > 20, hi << ((32 - shift[None, :]) & 31), 0
                )
                idx = ((lo >> shift[None, :]) | carry).to(tl.int32) & 4095
            weight = tl.load(LUT + idx).to(tl.float32)
            x = tl.load(
                X + (slots[:, None] // REPEAT) * K + j[None, :],
                mask=live[:, None],
                other=0.0,
            )
            if BM == 1:
                acc += weight * x.to(tl.float32)
            elif HEAD:
                acc = tl.dot(
                    x.to(tl.float32), tl.trans(weight), acc, input_precision="ieee"
                )
            else:
                acc = tl.dot(x.to(tl.bfloat16), tl.trans(weight.to(tl.bfloat16)), acc)
        scale = tl.load(Sc + expert * SS + rows).to(tl.float32)
        if BM == 1:
            tl.store(Out + tile * N + rows, tl.sum(acc, 1) * scale)
        else:
            tl.store(
                Out + slots[:, None] * N + rows[None, :],
                acc * scale[None, :],
                mask=live[:, None],
            )


@lru_cache(None)
def _offsets(rate, n, device):
    return torch.tensor(
        codec.periodic_bit_offsets(n, codec.periodic_k_seq(rate)),
        dtype=torch.int32,
        device=device,
    )


def _run(x, codes, scales, table, rate, ids=None, *, repeat=1, head=False):
    # Inputs are rotated instead of materializing inverse-rotated weight banks.
    n, k = codes.size(-2), x.size(-1)
    if n % 32 or k % 64:
        raise ValueError("expected native Nano projection dimensions")
    grouped = (None,) * 4
    if ids is None:
        bits = int(codec.RATES[rate])
        e = x.numel() // k
        shape = (*x.shape[:-1], n)
        bm = 1 if e == 1 else 32
        blocks = triton.cdiv(e, bm)
        ws = ss = 0
        offsets = None
    else:
        bits = 0
        offsets = _offsets(rate, k, x.device)
        e = len(codes)
        ws, ss = codes.stride(0), scales.stride(0)
        shape = (*ids.shape, n)
        bm = 32 if ids.numel() > 128 else 1
        if bm == 1:
            blocks = ids.numel()
        else:
            grouped = _group_ids(ids, e, bm)
            blocks = grouped[2].numel()
    y = torch.empty(
        shape, device=x.device, dtype=torch.float32 if head else torch.bfloat16
    )
    bn = 8 if bm == 1 else 32
    _project[(blocks, n // bn)](
        x.contiguous(),
        codes,
        scales,
        table,
        offsets,
        ids,
        *grouped,
        y,
        k,
        n,
        e,
        repeat,
        ws,
        ss,
        codes.size(-1),
        bits,
        head,
        bm,
        bn,
        64,
        num_warps=4,
    )
    return y


def dense(x, p, table, head=False):
    return _run(
        codec.rotate(x, p["seed"]), p["codes"], p["scales"], table, p["rate"], head=head
    )


def routed(x, codes, scales, table, rate, ids, repeat):
    return _run(codec.rotate(x), codes, scales, table, rate, ids, repeat=repeat)
