"""Nano packed projections. One launch can read all seven expert rates.

Decode and verification rotate activations, then read packed tiles into registers.
Prefill can amortize unpacking one rotated matrix across many activation rows.
"""

from contextvars import ContextVar
from functools import lru_cache
from itertools import pairwise
from math import prod

import torch
import torch.nn.functional as F

from runtime_mlx.mistral5 import MIXED_RATES

from . import codecs as codec
from .arch import clamped_relu2, dequant_mxfp4, fp8_round
from .kernels import _group_ids

serial_rows = ContextVar("serial_rows", default=False)
PREFILL_ROWS = 16
_CUDA_RATES = frozenset((*codec.TRELLIS_RATES, "lm6", "lm8", "mxfp4"))


def rotate(x, seed=0, block=0):
    """Apply A @ (x * signs) @ B.T in the packing basis, including the MTP pair."""
    if not x.is_cuda or block:
        return codec.block_rotate(x, seed, block)
    a, b, signs = codec._factors(x.size(-1), seed, x.device)
    h, p = len(a), len(b)
    z = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _sylvester[(x.numel() // h,)](
        x.contiguous(),
        signs,
        z,
        h,
        p,
        h.bit_length() - 1,
        num_warps=1 if h <= 128 else 4,
    )
    return torch.mm(z.view(-1, p), b.T).view_as(x)


if torch.cuda.is_available():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    from .kernels import _unpack

    @triton.jit
    def _sylvester(X, Signs, Y, H: tl.constexpr, P: tl.constexpr, STAGES: tl.constexpr):
        lane = tl.program_id(0).to(tl.int64)
        col = lane % P + tl.arange(0, H) * P
        off = lane // P * (H * P) + col
        z = tl.load(X + off).to(tl.float32) * tl.load(Signs + col)
        for j in tl.static_range(STAGES):
            pair = tl.reshape(z, (H // (2 << j), 2, 1 << j))
            a, b = tl.split(tl.permute(pair, (0, 2, 1)))
            z = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (H,))
        tl.store(Y + off, z * ((H * P) ** -0.5))

    @triton.jit
    def _affine_tile(W, S, B, rows, start, K: tl.constexpr, BK: tl.constexpr):
        # One word holds eight low-to-high nibbles. Reconstruct in FP32,
        # rounding the weight exactly once, as in the builder's decoder.
        col = start // 8 + tl.arange(0, BK // 8)
        word = tl.load(W + rows[:, None] * (K // 8) + col[None, :]).to(tl.uint32)
        group = rows[:, None] * (K // 64) + col[None, :] // 8
        scale = tl.load(S + group).to(tl.float32)
        bias = tl.load(B + group).to(tl.float32)
        shift = (4 * tl.arange(0, 8)).to(tl.uint32)
        q = ((word[:, :, None] >> shift[None, None, :]) & 15).to(tl.float32)
        value = q * scale[:, :, None] + bias[:, :, None]
        return tl.reshape(value, (rows.shape[0], BK)).to(tl.bfloat16)

    @triton.jit
    def _affine(
        X,
        W,
        S,
        B,
        Y,
        K: tl.constexpr,
        N: tl.constexpr,
        M: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        safe = tl.minimum(rows, N - 1)
        if X is None:
            start = tl.program_id(1) * BK
            weight = _affine_tile(W, S, B, safe, start, K, BK)
            dest = Y + rows[:, None] * K + start + tl.arange(0, BK)[None, :]
            tl.store(dest, weight, mask=(rows < N)[:, None])
        else:
            m = tl.arange(0, BM)
            acc = tl.full((BM, BN, BK), 0.0, tl.float32)
            for start in range(0, K, BK):
                weight = _affine_tile(W, S, B, safe, start, K, BK)
                x = tl.load(
                    X + m[:, None] * K + start + tl.arange(0, BK)[None, :],
                    mask=(m < M)[:, None],
                    other=0.0,
                )
                acc += x[:, None, :].to(tl.float32) * weight[None, :, :].to(tl.float32)
            tl.store(
                Y + m[:, None] * N + rows[None, :],
                tl.sum(acc, 2),
                mask=(m < M)[:, None] & (rows < N)[None, :],
            )

    @triton.jit
    def _weights(
        W,
        Sc,
        Table,
        Bits,
        rows,
        start,
        K: tl.constexpr,
        ROW,
        FMT: tl.constexpr,
        BK: tl.constexpr,
    ):
        if FMT == 4:
            return _unpack(W, Sc, rows, start, K, BK)
        else:
            base = W + rows[:, None] * ROW
            col = start + tl.arange(0, BK)
            if FMT == 8:
                idx = tl.load(base + col[None, :]).to(tl.int32)
            elif FMT == 6:
                byte = col * 6 // 8
                lo = tl.load(base + byte[None, :]).to(tl.int32)
                hi = tl.load(base + tl.minimum(byte + 1, ROW - 1)[None, :]).to(tl.int32)
                idx = ((lo | (hi << 8)) >> ((col * 6) % 8)[None, :]) & 63
            else:
                pos = tl.load(Bits + col)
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
                if K % 128 != 0:
                    # A partial high word may have arbitrary padding. The final
                    # four symbols give the bit count of one complete period.
                    total = (tl.load(Bits + K - 5) * K) // 4
                    valid = tl.minimum(12, total - pos)
                    idx &= ((1 << valid) - 1)[None, :]
            return tl.load(Table + idx).to(tl.float32)

    @triton.jit
    def _unpack_once(
        W,
        Sc,
        Table,
        Bits,
        Y,
        K: tl.constexpr,
        ROW: tl.constexpr,
        FMT: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        start = tl.program_id(1) * BK
        tile = _weights(W, Sc, Table, Bits, rows, start, K, ROW, FMT, BK)
        tl.store(Y + rows[:, None] * K + start + tl.arange(0, BK)[None, :], tile)

    @triton.jit
    def _project(
        X,
        W,
        Sc,
        Table,
        Bits,
        Ids,
        Order,
        Bounds,
        Tiles,
        Ends,
        Addr,
        Offsets,
        Rates,
        Y,
        DOWN: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        M,
        E,
        REPEAT: tl.constexpr,
        WS: tl.constexpr,
        SS: tl.constexpr,
        ROW: tl.constexpr,
        FMT: tl.constexpr,
        ACT: tl.constexpr,
        LIMIT: tl.constexpr,
        HEAD: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # Widen before multiplying by matrix, record or activation strides.
        tile = tl.program_id(0).to(tl.int64)
        lanes = tl.arange(0, BM)
        rows = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
        if Ids is None:
            expert = 0
            slots = tile * BM + lanes
            live = slots < M
        elif BM == 1:
            expert = tl.load(Ids + tile).to(tl.int64)
            slots = tile + lanes
            live = lanes == 0
        else:
            expert = tl.load(Tiles + tile).to(tl.int64)
            if expert >= E:
                return
            start = tl.load(Bounds + expert)
            first = tl.load(Ends + expert)
            pos = start + (tile - first) * BM + lanes
            live = pos < tl.load(Bounds + expert + 1)
            slots = tl.load(Order + pos, mask=live, other=0).to(tl.int64)
        dest = Y + slots[:, None] * N + rows[None, :]
        if Addr is not None:
            ptr = tl.load(Addr + expert).to(tl.int64)
            if ptr == 0:
                # Warmup may have cold slots. A real launch follows the fill fence.
                tl.store(dest, 0.0, mask=live[:, None])
                return
        if Rates is not None:
            r = tl.load(Rates + expert).to(tl.int32)
            if Addr is None:
                base = W + tl.load(Offsets + expert).to(tl.int64)
            else:
                base = ptr.to(tl.pointer_type(tl.uint8))
            # Both shipped widths are multiples of 128. Small fixtures can
            # have partial words at the high end of a packed row.
            stride = (K * (4 + r) + 127) // 128
            if DOWN:
                base = base + K * ((N * (4 + r) + 127) // 128) * 4 + 2 * K
            w = base.to(tl.pointer_type(tl.int32))
            scale = (base + N * stride * 4).to(tl.pointer_type(tl.float16))
            lut = Table + r * 4096
            shifts = Bits + r * K
        else:
            stride = ROW
            lut, shifts = Table, Bits
            if Addr is not None:
                # WS and SS are byte offsets for streaming. Only trellis codes
                # use word indices, and only MXFP4 stores byte exponents.
                if FMT == 0:
                    w = (ptr + WS).to(tl.pointer_type(tl.int32))
                else:
                    w = (ptr + WS).to(tl.pointer_type(tl.uint8))
                if FMT == 4:
                    scale = (ptr + SS).to(tl.pointer_type(tl.uint8))
                else:
                    scale = (ptr + SS).to(tl.pointer_type(tl.float16))
            else:
                w = W + expert * WS
                scale = Sc + expert * SS
        if BM <= 4:
            acc = tl.full((BM, BN, BK), 0.0, tl.float32)
        else:
            acc = tl.full((BM, BN), 0.0, tl.float32)
        for k in range(0, K, BK):
            weight = _weights(w, scale, lut, shifts, rows, k, K, stride, FMT, BK)
            x = tl.load(
                X + (slots[:, None] // REPEAT) * K + k + tl.arange(0, BK)[None, :],
                mask=live[:, None],
                other=0.0,
            )
            if BM <= 4:
                acc += x[:, None, :].to(tl.float32) * weight[None, :, :]
            elif HEAD:
                acc = tl.dot(
                    x.to(tl.float32), tl.trans(weight), acc, input_precision="ieee"
                )
            else:
                acc = tl.dot(x.to(tl.bfloat16), tl.trans(weight.to(tl.bfloat16)), acc)
        if BM <= 4:
            result = tl.sum(acc, 2)
        else:
            result = acc
        if FMT != 4:
            result *= tl.load(scale + rows)[None, :].to(tl.float32)
        if ACT:
            # The reference rounds both the linear and the clamp before squaring.
            u = result.to(tl.bfloat16).to(tl.float32)
            z = (libdevice.tanh(u / LIMIT) * LIMIT).to(tl.bfloat16).to(tl.float32)
            z = tl.maximum(z, 0.0)
            result = z * z
        tl.store(dest, result, mask=live[:, None])


@lru_cache(None)
def _sections(dim, inter, rate):
    result, offset = [], 0
    for shape, dtype in codec._layout(dim, inter, rate):
        result.append((offset, shape[-1]))
        offset += prod(shape) * dtype.itemsize
    return result


@lru_cache(None)
def _offsets(rate, n, device):
    return torch.tensor(
        codec.periodic_bit_offsets(n, codec.periodic_k_seq(rate)),
        dtype=torch.int32,
        device=device,
    )


def _format(rate, k, device):
    if rate in codec.TRELLIS_RATES:
        return 0, _offsets(rate, k, device)
    if rate not in _CUDA_RATES:
        raise ValueError(f"unsupported packed format {rate!r}")
    return int(codec.RATES[rate]), None


def _gemm(x, w, scales, table, rate):
    """One short-lived FP16 tile bank per prefill projection, never per decode."""
    n, row = w.shape
    k = x.size(-1)
    fmt, bits = _format(rate, k, x.device)
    packed = torch.empty((n, k), device=x.device, dtype=torch.float16)
    _unpack_once[(n // 8, k // 64)](w, scales, table, bits, packed, k, row, fmt, 8, 64)
    y = torch.mm(x.reshape(-1, k).half(), packed.T, out_dtype=torch.float32)
    if fmt != 4:
        y = y.float() * scales.float()
    return y.to(torch.bfloat16).view(*x.shape[:-1], n)


def _shape(m):
    if serial_rows.get() or m == 1:
        return 1
    return 2 if m == 2 else 4 if m <= 4 else 16


def _groups(ids, experts, bm):
    if ids is None or bm == 1:
        return (None,) * 4
    # Same static upper bound even if every token chooses the same experts.
    order, bounds, tiles, ends = _group_ids(ids, experts, bm)
    return (
        order,
        bounds,
        tiles[: min(ids.numel(), experts + (ids.numel() - 1) // bm)],
        ends,
    )


def _launch(
    x,
    w,
    scales,
    table,
    rate,
    n,
    bm,
    *,
    head=False,
    ids=None,
    repeat=1,
    groups=(None,) * 4,
    addr=None,
    sections=None,
    clamp=None,
    mixed=None,
    down=False,
):
    k = x.size(-1)
    if n % 8 or k % (32 if mixed is not None else 64):
        raise ValueError("unsupported Nano tile dimensions")
    if mixed is not None:
        offsets, rates, bits = mixed
        fmt = row = ws = ss = 0
    else:
        offsets = rates = None
        fmt, bits = _format(rate, k, x.device)
        if addr is None:
            row = w.size(-1)
            ws, ss = (0, 0) if ids is None else (w.stride(0), scales.stride(0))
        else:
            (ws, row), (ss, _) = sections
    if ids is None:
        m, e = x.numel() // k, 0
        shape, blocks = x.shape[:-1], triton.cdiv(m, bm)
    else:
        m = ids.numel()
        bank = addr if addr is not None else w
        e = len(rates) if mixed is not None else len(bank)
        shape, blocks = ids.shape, m if bm == 1 else groups[2].numel()
    out = torch.empty(
        (*shape, n), device=x.device, dtype=torch.float32 if head else torch.bfloat16
    )
    bn = 8 if bm <= 4 else 32 if n % 32 == 0 else 16
    if n % bn:
        raise ValueError("batched projection must contain whole row tiles")
    _project[(blocks, n // bn)](
        x.contiguous(),
        w,
        scales,
        table,
        bits,
        ids,
        *groups,
        addr,
        offsets,
        rates,
        out,
        down,
        k,
        n,
        m,
        e,
        repeat,
        ws,
        ss,
        row,
        fmt,
        clamp is not None,
        float(clamp or 16),
        head,
        bm,
        bn,
        64 if k % 64 == 0 else 32,
        num_warps=4,
    )
    return out


def _affine_linear(x, p, head):
    n, k = p["shape"]
    if x.size(-1) != k:
        raise ValueError("q4_g64 projection shape mismatch")
    dtype = torch.float32 if head else x.dtype
    if not x.is_cuda:
        return F.linear(x.to(dtype), codec.decode_dense_matrix(p, dtype=dtype))
    m = x.numel() // k
    w, s, b = p["codes"], p["scales"], p["biases"]
    bk = 128 if k % 128 == 0 else 64
    if m <= 8:
        out = torch.empty((*x.shape[:-1], n), dtype=dtype, device=x.device)
        _affine[(triton.cdiv(n, 8),)](
            x.contiguous(), w, s, b, out, k, n, m, triton.next_power_of_2(m), 8, bk
        )
        return out
    # Bound the lifetime and size of the prefill workspace to 16 MiB.
    block = max(1, (1 << 23) // k)
    parts = []
    for start in range(0, n, block):
        rows = min(n - start, block)
        tile = torch.empty((rows, k), device=x.device, dtype=torch.bfloat16)
        _affine[(triton.cdiv(rows, 16), k // bk)](
            None, w[start:], s[start:], b[start:], tile, k, rows, 0, 1, 16, bk
        )
        parts.append(F.linear(x.to(dtype), tile.to(dtype)))
        del tile
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


def dense(x, packed, table, head=False):
    rate = packed["rate"]
    if rate == "q4_g64":
        return _affine_linear(x, packed, head)
    if rate not in (_CUDA_RATES if x.is_cuda else codec.RATES):
        raise ValueError(f"unsupported packed format {rate!r}")
    if rate != "mxfp4" and table is None:
        raise ValueError(f"missing bundled codebook for {rate}")
    if not x.is_cuda:
        dtype = torch.float32 if head else x.dtype
        return F.linear(
            x.to(dtype), codec.decode_dense_matrix(packed, dtype=dtype, table=table)
        )
    z = x if rate == "mxfp4" else rotate(x, packed["seed"], packed.get("block", 0))
    w, scales = packed["codes"], packed["scales"]
    if not head and x.size(-2) >= PREFILL_ROWS:
        return _gemm(z, w, scales, table, rate)
    return _launch(
        z, w, scales, table, rate, w.size(0), _shape(z.numel() // z.size(-1)), head=head
    )


def _reference(x, ids, c, parts, records, rate, table):
    unique, inverse = ids.unique(sorted=True, return_inverse=True)
    if records is not None:
        matrices = codec.decode_batch(
            records[unique], c.latent, c.expert_hidden, rate, table=table, dtype=x.dtype
        )
    else:
        matrices = (dequant_mxfp4(w[unique], s[unique]) for w, s in parts)
    z = x.unsqueeze(-2)
    for i, w in enumerate(matrices):
        if c.mx_activations:
            z = fp8_round(z, 32)
        z = (w[inverse].float() * z.float().unsqueeze(-2)).sum(-1).to(x.dtype)
        if i == 0:
            z = clamped_relu2(z, c.clamp, routed=True)
    return z


def expert_input(x, c, rate):
    if c.mx_activations:
        x = fp8_round(x, 32)
    return x if rate == "mxfp4" else rotate(x)


def _prefill_experts(
    x, ids, c, parts, table, rate, groups, addr, live, sections, prepared
):
    """Amortize explicit unpacking only for experts with >=16 routed rows.

    All shorter runs share one fixed-grid kernel per projection. Removing hot
    experts from its tile vector avoids doing any of their multiplies twice.
    """
    order, bounds, tiles, ends = groups
    offsets = bounds.tolist()
    hot = [
        (e, a, b) for e, (a, b) in enumerate(pairwise(offsets)) if b - a >= PREFILL_ROWS
    ]
    if hot:
        tiles = torch.where(
            bounds.diff()[tiles.clamp_max(len(offsets) - 2)] >= PREFILL_ROWS,
            len(offsets) - 1,
            tiles,
        )
    # Keep the same tile geometry and the same FP16 path on a cache miss.
    # Each view aliases a live record, without stacking an entire expert bank.
    views = {}
    if addr is not None:
        for e, _, _ in hot:
            views[e] = tuple(
                codec.batch_parts(live[e][None], c.latent, c.expert_hidden, rate)
            )
    z = x
    for i, (w, s) in enumerate(parts):
        repeat = 1 if i else c.top_k
        if i or not prepared:
            z = expert_input(z, c, rate)
        y = _launch(
            z,
            w,
            s,
            table,
            rate,
            c.latent if i else c.expert_hidden,
            16,
            addr=addr,
            sections=sections[2 * i : 2 * i + 2],
            ids=ids,
            repeat=repeat,
            groups=(order, bounds, tiles, ends),
            clamp=None if i else c.clamp,
        )
        for e, a, b in hot:
            slots = order[a:b]
            rows = z.reshape(-1, z.size(-1)).index_select(0, slots // repeat)
            weight, scale = (
                (w[e], s[e])
                if addr is None
                else (views[e][2 * i][0], views[e][2 * i + 1][0])
            )
            values = _gemm(rows, weight, scale, table, rate)
            if i == 0:
                values = clamped_relu2(values, c.clamp, routed=True)
            y.view(-1, y.size(-1)).index_copy_(0, slots, values)
        z = y
    return z


def moe(
    x,
    ids,
    c,
    rate,
    *,
    records=None,
    table=None,
    pairs=None,
    slot_addr=None,
    live=None,
    block=None,
    prepared=False,
):
    """Return unreduced [B,T,top_k,latent] in router order. One format per layer."""
    if sum(v is not None for v in (records, pairs, slot_addr)) != 1:
        raise ValueError("supply exactly one bank")
    if x.shape[:-1] != ids.shape[:-1] or ids.size(-1) != c.top_k:
        raise ValueError("route and activation shapes disagree")
    if pairs is not None and rate != "mxfp4":
        raise ValueError("separate pairs require stock MXFP4")
    ids = ids.contiguous()
    if not x.is_cuda:
        if slot_addr is not None:
            raise ValueError("device pointers require CUDA")
        return _reference(x, ids, c, pairs, records, rate, table)
    sections = _sections(c.latent, c.expert_hidden, rate)
    if records is not None:
        w1, s1, w2, s2 = codec.batch_parts(records, c.latent, c.expert_hidden, rate)
        pairs = ((w1, s1), (w2, s2))
    elif slot_addr is not None:
        pairs = ((None, None),) * 2
    bm = block if block and not serial_rows.get() else _shape(ids.numel() // c.top_k)
    experts = len(slot_addr) if slot_addr is not None else len(pairs[0][0])
    groups = _groups(ids, experts, bm)
    if (
        x.size(-2) >= PREFILL_ROWS
        and bm == 16
        and (slot_addr is None or live is not None)
    ):
        return _prefill_experts(
            x, ids, c, pairs, table, rate, groups, slot_addr, live, sections, prepared
        )
    z = x
    for i, (w, s) in enumerate(pairs):
        if i or not prepared:
            z = expert_input(z, c, rate)
        z = _launch(
            z,
            w,
            s,
            table,
            rate,
            c.latent if i else c.expert_hidden,
            bm,
            ids=ids,
            repeat=1 if i else c.top_k,
            groups=groups,
            addr=slot_addr,
            sections=sections[2 * i : 2 * i + 2],
            clamp=None if i else c.clamp,
        )
    return z


class MixedBank:
    """A single set of lookup tables for resident, compacted and replayed routes."""

    def __init__(self, c, tables):
        self.c = c
        self.tables = torch.stack([tables[r] for r in MIXED_RATES])
        self.bits = {
            k: torch.stack([_offsets(r, k, "cpu") for r in MIXED_RATES]).to(
                self.tables.device
            )
            for k in {c.latent, c.expert_hidden}
        }

    def _reference(self, x, ids, slab, offsets, rates):
        c = self.c
        result = x.new_empty(ids.numel(), c.latent)
        for e in ids.unique().tolist():
            r = int(rates[e])
            start = int(offsets[e])
            rate = MIXED_RATES[r]
            size = codec.expert_bytes(c.latent, c.expert_hidden, rate)
            matrices = codec.decode_batch(
                slab[None, start : start + size],
                c.latent,
                c.expert_hidden,
                rate,
                table=self.tables[r],
                dtype=x.dtype,
            )
            slots = (ids.flatten() == e).nonzero().flatten()
            z = x.reshape(-1, c.latent)[slots // ids.size(-1)]
            for down, w in enumerate(matrices):
                if c.mx_activations:
                    z = fp8_round(z, 32)
                z = F.linear(z.float(), w[0].float()).to(x.dtype)
                if not down:
                    z = clamped_relu2(z, c.clamp, routed=True)
            result[slots] = z
        return result.view(*ids.shape, c.latent)

    def run(self, layer, x, ids, *, slot_addr=None, block=None, prepared=False):
        slab, offsets, rates = layer
        if not x.is_cuda:
            return self._reference(x, ids, slab, offsets, rates)
        c = self.c
        ids = ids.contiguous()
        bm = 1 if serial_rows.get() else block or (1 if ids.numel() <= 128 else 16)
        groups = _groups(ids, len(rates), bm)
        for down, rows in enumerate((c.expert_hidden, c.latent)):
            if down or not prepared:
                x = expert_input(x, c, None)
            x = _launch(
                x,
                slab,
                None,
                self.tables,
                None,
                rows,
                bm,
                ids=ids,
                repeat=1 if down else ids.size(-1),
                groups=groups,
                addr=slot_addr,
                mixed=(offsets, rates, self.bits[x.size(-1)]),
                down=bool(down),
                clamp=None if down else c.clamp,
            )
        return x
