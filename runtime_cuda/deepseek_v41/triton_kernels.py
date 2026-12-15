"""Inference kernels for the 1214 checkpoint. Importable without Triton or CUDA.

The CPU implementations are small-input numerical oracles. Device launches never
look at a route, a threshold result, or a variable-size group count on the host.
"""

import math
from contextvars import ContextVar
from typing import NamedTuple

import torch
import torch.nn.functional as F

from . import codecs as codes

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = tl = None


def available(device):
    return (
        triton is not None
        and torch.device(device).type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


# A speculative block has one independent decode row per position. Match the
# single-token reduction trees even though all rows share one kernel launch.
serial_rows = ContextVar("serial_rows", default=False)
fast_verify = ContextVar("fast_verify", default=False)
route_counter = ContextVar("route_counter", default=None)


def _split_k(m, k):
    # Use a fixed reduction order so repeated validation and reload agree bit for bit.
    if fast_verify.get() or (m > 4 and not serial_rows.get()) or k < 2048:
        return 1
    return 8 if k >= 4096 else 4


def _arch():
    from . import arch

    return arch


def fp4_reference(w, scales, group=32):
    """Arithmetic E2M1 decode, low nibble first, including the two zeros."""
    bits = w.view(torch.uint8)
    bits = torch.stack((bits & 15, bits >> 4), -1).flatten(-2)
    mag = (bits & 7).float()
    mag = torch.where(mag <= 4, mag * 0.5, torch.where(mag <= 6, mag - 2, 6))
    values = torch.where(bits > 8, -mag, mag)
    fmt = torch.float8_e4m3fn if group == 16 else torch.float8_e8m0fnu
    return (
        values.unflatten(-1, (-1, group)) * scales.view(fmt).float()[..., None]
    ).flatten(-2)


def _mx_reference(x, pairs, ids, weights, limit, observe):
    def project(pair, a):
        w, s = pair
        matrix = fp4_reference(w.view(torch.uint8)[ids], s.view(torch.uint8)[ids])
        return (
            (matrix * _arch().fp8_activation(a).float().unsqueeze(-2))
            .sum(-1)
            .bfloat16()
        )

    w1, w3, w2 = pairs
    gate, up = (project(pair, x[:, None]).float() for pair in (w1, w3))
    if limit > 0:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    v = (gate * gate.sigmoid() * up * weights[..., None]).bfloat16()
    if observe is not None:
        observe(v.flatten(0, 1), weights)
    return project(w2, v).float().sum(1)


class _Routes(NamedTuple):
    order: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    tiles: int
    rows: int


def _routes(ids, experts):
    """Pack slots for each expert into 16-row tiles, without padding the slot list."""
    if ids.shape[0] <= 16:
        return _Routes(ids, ids, ids, ids.numel(), 1)
    keys, order = ids.flatten().sort()
    starts = torch.searchsorted(
        keys,
        torch.arange(experts + 1, dtype=keys.dtype, device=ids.device),
        out_int32=True,
    )
    ends = ((starts.diff() + 15) // 16).cumsum(0, dtype=torch.int32)
    # Sum of ceil(count/16) is bounded by E + floor((slots-1)/16).
    return _Routes(
        order, starts, ends, min(ids.numel(), experts + (ids.numel() - 1) // 16), 16
    )


if triton is not None:

    @triton.jit
    def _e8(s):
        raw = s.to(tl.int32)
        bits = tl.where(raw == 0, 0x400000, tl.where(raw == 255, 0x7FC00000, raw << 23))
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _e2(packed, col):
        nibble = (packed.to(tl.int32) >> ((col & 1) * 4)) & 15
        return _nibble(nibble)

    @triton.jit
    def _nibble(nibble):
        mag = (nibble & 7).to(tl.float32)
        val = tl.where(mag <= 4, 0.5 * mag, tl.where(mag <= 6, mag - 2, 6.0))
        return tl.where(nibble > 8, -val, val)

    @triton.jit
    def _act(a, M: tl.constexpr, K: tl.constexpr):
        # Match the official per-32 UE8M0 activation scale, including exact powers of two.
        z = tl.reshape(a.to(tl.float32), (M * (K // 32), 32))
        peak = tl.maximum(tl.max(tl.abs(z), 1), 1.0e-4) / 448.0
        bits = peak.to(tl.int32, bitcast=True)
        scale = (((bits + 0x7FFFFF) >> 23) << 23).to(tl.float32, bitcast=True)
        v = tl.maximum(-448.0, tl.minimum(448.0, z / scale[:, None]))
        q = v.to(tl.float8e4nv).to(tl.float32) * scale[:, None]
        return tl.reshape(q, (M, K)).to(tl.bfloat16)

    @triton.jit
    def _product(a, w, BM: tl.constexpr):
        if BM == 1:
            return tl.sum(a.to(tl.float32) * w.to(tl.float32), 1)[None, :]
        else:
            return tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)))

    @triton.jit
    def _fp8_project(
        X,
        W,
        S,
        Y,
        m,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        QUANTIZE: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        row = tl.program_id(1) * BM + tl.arange(0, BM)
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        split = tl.program_id(2)
        for j in range(split, tl.cdiv(K, BK), SPLIT_K):
            col = j * BK + tl.arange(0, BK)
            a = tl.load(
                X + row[:, None] * K + col[None, :],
                (row[:, None] < m) & (col[None, :] < K),
                0,
            )
            if QUANTIZE:
                a = _act(a, BM, BK)
            valid = (out[:, None] < N) & (col[None, :] < K)
            w = tl.load(W + out[:, None] * K + col[None, :], valid, 0.0)
            # BN and BK are multiples of 32. Broadcast the small grid of scales
            # inside this program, rather than gathering one byte per weight.
            sr = tl.program_id(0) * (BN // 32) + tl.arange(0, BN // 32)
            sc = j * (BK // 32) + tl.arange(0, BK // 32)
            s = tl.load(
                S + sr[:, None] * tl.cdiv(K, 32) + sc[None, :],
                (sr[:, None] * 32 < N) & (sc[None, :] * 32 < K),
                127,
            )
            tile = tl.reshape(w.to(tl.float32), (BN // 32, 32, BK // 32, 32))
            w32 = tl.reshape(tile * _e8(s)[:, None, :, None], (BN, BK))
            acc += _product(a, w32, BM)
        pos = (row[:, None] * SPLIT_K + split) * N + out[None, :]
        tl.store(Y + pos, acc, (row[:, None] < m) & (out[None, :] < N))

    @triton.jit
    def _reduce_project(
        Partial,
        Y,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        TOP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # TOP == 0 is a single FP8 projection. Otherwise round each down
        # projection to BF16 before summing the routed experts in FP32.
        row = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        splits = tl.arange(0, SPLIT_K)
        y = tl.full((BLOCK,), 0.0, tl.float32)
        for r in tl.static_range(TOP if TOP else 1):
            slot = row * TOP + r if TOP else row
            pos = (slot * SPLIT_K + splits[:, None]) * N + col[None, :]
            dot = tl.sum(tl.load(Partial + pos, col[None, :] < N, 0.0), 0)
            if TOP:
                y += dot.to(tl.bfloat16).to(tl.float32)
            else:
                y = dot
        tl.store(Y + row * N + col, y, col < N)

    @triton.jit
    def _group(Ids, Order, Starts, Ends, E: tl.constexpr, BM: tl.constexpr):
        tile = tl.program_id(1)
        if BM == 1:
            expert = tl.load(Ids + tile).to(tl.int32)
            slots = tile + tl.arange(0, BM)
        else:
            # Locate a group via its inclusive tile prefix. Excess blocks exit
            # before touching the weight slab. Empty groups have repeated ends.
            ix = tl.arange(0, triton.next_power_of_2(E))
            ends = tl.load(Ends + ix, ix < E, 0x7FFFFFFF)
            expert = tl.sum((ends <= tile).to(tl.int32), 0)
            base = tl.load(Ends + expert - 1, expert > 0, 0)
            pos = tl.load(Starts + expert) + (tile - base) * BM + tl.arange(0, BM)
            stop = tl.load(Starts + expert + 1, expert < E, 0)
            slots = tl.load(Order + pos, pos < stop, -1).to(tl.int32)
        return expert.to(tl.int64), slots

    @triton.jit
    def _mx_load(
        W,
        S,
        e,
        out,
        j,
        N: tl.constexpr,
        K: tl.constexpr,
        WS: tl.constexpr,
        SS: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        BK_BYTES: tl.constexpr = BK // 2
        BK_SCALES: tl.constexpr = BK // 32
        byte = j * BK_BYTES + tl.arange(0, BK_BYTES)
        group = j * BK_SCALES + tl.arange(0, BK_SCALES)
        b = tl.load(
            W + e * WS + out[:, None] * (K // 2) + byte[None, :],
            (out[:, None] < N) & (byte[None, :] < K // 2),
            0,
        ).to(tl.int32)
        scale = tl.load(
            S + e * SS + out[:, None] * (K // 32) + group[None, :],
            (out[:, None] < N) & (group[None, :] < K // 32),
            127,
        )
        low, high = b & 15, b >> 4
        pairs = tl.join(_nibble(low), _nibble(high))
        z = tl.reshape(pairs, (BN, BK_SCALES, 32)) * _e8(scale)[:, :, None]
        return tl.reshape(z, (BN, BK))

    @triton.jit
    def _swiglu(gate, up, limit: tl.constexpr):
        g = gate.to(tl.bfloat16).to(tl.float32)
        u = up.to(tl.bfloat16).to(tl.float32)
        if limit > 0:
            g = tl.minimum(g, limit)
            u = tl.maximum(-limit, tl.minimum(u, limit))
        return g * tl.sigmoid(g) * u

    @triton.jit
    def _reduce_gate(
        Partial,
        V,
        N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        limit: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        slot = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        split = tl.arange(0, SPLIT_K)
        pos = (slot * (2 * SPLIT_K) + split[:, None]) * N + col[None, :]
        gate = tl.sum(tl.load(Partial + pos, col[None, :] < N, 0.0), 0)
        up = tl.sum(tl.load(Partial + pos + SPLIT_K * N, col[None, :] < N, 0.0), 0)
        tl.store(V + slot * N + col, _swiglu(gate, up, limit), col < N)

    @triton.jit
    def _mx_gate(
        X,
        W1,
        S1,
        W3,
        S3,
        Ids,
        Order,
        Starts,
        Ends,
        V,
        limit: tl.constexpr,
        E: tl.constexpr,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        WS: tl.constexpr,
        SS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        e, slots = _group(Ids, Order, Starts, Ends, E, BM)
        if e >= E:
            return
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        gate = tl.full((BM, BN), 0.0, tl.float32)
        up = tl.full((BM, BN), 0.0, tl.float32)
        split = tl.program_id(2)
        for j in range(split, tl.cdiv(K, BK), SPLIT_K):
            col = j * BK + tl.arange(0, BK)
            x = tl.load(
                X + (slots[:, None] // TOP) * K + col[None, :],
                (slots[:, None] >= 0) & (col[None, :] < K),
                0.0,
            )
            a = _act(x, BM, BK)
            gate += _product(a, _mx_load(W1, S1, e, out, j, N, K, WS, SS, BN, BK), BM)
            up += _product(a, _mx_load(W3, S3, e, out, j, N, K, WS, SS, BN, BK), BM)
        mask = (slots[:, None] >= 0) & (out[None, :] < N)
        if SPLIT_K > 1:
            pos = (slots[:, None] * (2 * SPLIT_K) + split) * N + out[None, :]
            tl.store(V + pos, gate, mask)
            tl.store(V + pos + SPLIT_K * N, up, mask)
        else:
            tl.store(
                V + slots[:, None] * N + out[None, :], _swiglu(gate, up, limit), mask
            )

    @triton.jit
    def _mx_down(
        V,
        W,
        S,
        Ids,
        Weights,
        Order,
        Starts,
        Ends,
        Y,
        E: tl.constexpr,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        WS: tl.constexpr,
        SS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # Split programs write one partial per routed slot. The final
        # reduction combines K and the entire top-k in a single launch.
        split = tl.program_id(2)
        if BM == 1 and SPLIT_K == 1:
            row = tl.program_id(1) + tl.arange(0, BM)
        else:
            expert, row = _group(Ids, Order, Starts, Ends, E, BM)
            if expert >= E:
                return
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        y = tl.full((BM, BN), 0.0, tl.float32)
        for r in range(TOP if BM == 1 and SPLIT_K == 1 else 1):
            if BM == 1 and SPLIT_K == 1:
                slot = row * TOP + r
                e = tl.load(Ids + tl.program_id(1) * TOP + r).to(tl.int64)
            else:
                slot = row
                e = expert
            weight = tl.load(Weights + slot, slot >= 0, 0.0).to(tl.float32)
            acc = tl.full((BM, BN), 0.0, tl.float32)
            for j in range(split, tl.cdiv(K, BK), SPLIT_K):
                col = j * BK + tl.arange(0, BK)
                v = tl.load(
                    V + slot[:, None] * K + col[None, :],
                    (slot[:, None] >= 0) & (col[None, :] < K),
                    0.0,
                )
                a = _act((v * weight[:, None]).to(tl.bfloat16), BM, BK)
                acc += _product(a, _mx_load(W, S, e, out, j, N, K, WS, SS, BN, BK), BM)
            if SPLIT_K > 1:
                y = acc
            else:
                y += acc.to(tl.bfloat16).to(tl.float32)
        pos = (row[:, None] * SPLIT_K + split) * N + out[None, :]
        tl.store(Y + pos, y, (row[:, None] >= 0) & (out[None, :] < N))

    @triton.jit
    def _sparse(
        Q,
        Window,
        WinIds,
        Extra,
        ExtraIds,
        Scales,
        Sink,
        Y,
        length,
        win_len,
        nwin,
        nextra,
        extra_stride,
        scale_stride,
        H: tl.constexpr,
        D: tl.constexpr,
        BH: tl.constexpr,
        BS: tl.constexpr,
        COMPRESSED: tl.constexpr,
        PACKED: tl.constexpr,
    ):
        token = tl.program_id(1)
        # Decode passes a position scalar instead of an explicit window index.
        # Keep chronological order (including the partial first tile) so the
        # online softmax has the same reduction order as prefill.
        batch = token if length is None else token // length
        h = tl.program_id(0) * BH + tl.arange(0, BH)
        d = tl.arange(0, D)
        off = (token * H + h[:, None]) * D + d[None, :]
        q = tl.load(Q + off, h[:, None] < H, 0.0)
        # Treat the sink as a real initial logit with a zero value vector.
        maximum = tl.maximum(tl.load(Sink + h, h < H, 0.0).to(tl.float32), -1.0e30)
        denom = tl.full((BH,), 1.0, tl.float32)
        acc = tl.full((BH, D), 0.0, tl.float32)
        for side in tl.static_range(2 if COMPRESSED else 1):
            count = nwin if side == 0 else nextra
            for block in range(tl.cdiv(count, BS)):
                j = block * BS + tl.arange(0, BS)
                if side == 0:
                    if length is None:
                        last = tl.load(WinIds)
                        t = tl.maximum(0, last + 1 - win_len) + j
                        idx = tl.where((j < win_len) & (t <= last), t % win_len, -1)
                    else:
                        idx = tl.load(WinIds + token * nwin + j, j < nwin, -1)
                    at = (batch * win_len + idx[:, None]) * D + d[None, :]
                    kv = tl.load(Window + at, idx[:, None] >= 0, 0.0)
                else:
                    idx = tl.load(ExtraIds + token * nextra + j, j < nextra, -1)
                    if PACKED:
                        bits = tl.load(
                            Extra
                            + batch * extra_stride
                            + idx[:, None] * (D // 2)
                            + d[None, :] // 2,
                            idx[:, None] >= 0,
                            0,
                        )
                        s = tl.load(
                            Scales
                            + batch * scale_stride
                            + idx[:, None] * (D // 16)
                            + d[None, :] // 16,
                            idx[:, None] >= 0,
                            0.0,
                        )
                        if length is None:
                            # E2M1 times E4M3 fits exactly in BF16. Shrink
                            # live values before the multiply on the ring path.
                            n = (bits >> ((d[None, :] & 1) * 4)) & 15
                            mag = (n & 7).to(tl.uint16)
                            # The two subnormals are 0 and 0.5. Other
                            # magnitudes differ from BF16 by the exponent bias.
                            value = tl.where(mag < 2, mag * 0x3F00, (mag + 252) << 6)
                            value = tl.where(n > 8, value | 0x8000, value)
                            kv = (
                                value.to(tl.uint16).to(tl.bfloat16, bitcast=True)
                                * s.to(tl.bfloat16)
                            ).to(tl.bfloat16)
                        else:
                            kv = (_e2(bits, d[None, :]) * s.to(tl.float32)).to(
                                tl.bfloat16
                            )
                    else:
                        kv = tl.load(
                            Extra
                            + batch * extra_stride
                            + idx[:, None] * D
                            + d[None, :],
                            idx[:, None] >= 0,
                            0.0,
                        )
                logits = tl.dot(q, tl.trans(kv)) * (D**-0.5)
                logits = tl.where(idx[None, :] >= 0, logits, -float("inf"))
                new_max = tl.maximum(maximum, tl.max(logits, 1))
                alpha = tl.exp(maximum - new_max)
                p = tl.exp(logits - new_max[:, None])
                # A single BF16 rounding of softmax weights can flip the next
                # FP8 activation bin. Keep the residual in a second tensor-core
                # product, reusing the same KV tile without a second gather.
                hi = p.to(tl.bfloat16)
                lo = (p - hi.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(hi, kv, acc * alpha[:, None])
                acc = tl.dot(lo, kv, acc)
                denom = denom * alpha + tl.sum(p, 1)
                maximum = new_max
        tl.store(Y + off, acc / denom[:, None], h[:, None] < H)

    @triton.jit
    def _sinkhorn(
        Mix,
        Scale,
        Bias,
        Pre,
        Post,
        Comb,
        H: tl.constexpr,
        ITERS: tl.constexpr,
        EPS: tl.constexpr,
    ):
        token = tl.program_id(0)
        j = tl.arange(0, H)
        base = Mix + token * (2 + H) * H
        a = tl.load(base + j) * tl.load(Scale) + tl.load(Bias + j)
        b = tl.load(base + H + j) * tl.load(Scale + 1) + tl.load(Bias + H + j)
        tl.store(Pre + token * H + j, tl.sigmoid(a) + EPS)
        tl.store(Post + token * H + j, 2.0 * tl.sigmoid(b))
        ij = j[:, None] * H + j[None, :]
        z = tl.load(base + 2 * H + ij) * tl.load(Scale + 2) + tl.load(Bias + 2 * H + ij)
        p = tl.exp(z - tl.max(z, 1)[:, None])
        p = p / tl.sum(p, 1)[:, None] + EPS
        p = p / (tl.sum(p, 0)[None, :] + EPS)
        for _ in range(ITERS - 1):
            p = p / (tl.sum(p, 1)[:, None] + EPS)
            p = p / (tl.sum(p, 0)[None, :] + EPS)
        tl.store(Comb + token * H * H + ij, p)

    @triton.jit
    def _butterfly(X, Y, H: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
        # A program handles one column of the small Paley product. All stages
        # are compile-time operations on registers, not eager PyTorch launches.
        lane = tl.program_id(0)
        idx = tl.arange(0, H)
        offset = (lane // P) * (H * P) + lane % P + idx * P
        z = tl.load(X + offset).to(tl.float32)
        for j in tl.static_range(BLOCK):
            pair = tl.reshape(z, (H // (2 << j), 2, 1 << j))
            a, b = tl.split(tl.permute(pair, (0, 2, 1)))
            z = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (H,))
        tl.store(Y + offset, z)

    @triton.jit
    def _decode_words(
        words,
        Table,
        out,
        j,
        N: tl.constexpr,
        WORDS: tl.constexpr,
        RATE2: tl.constexpr,
        BK: tl.constexpr,
    ):
        # Consecutive lanes access the same 32-bit word. Let the load unit
        # coalesce them for both prefill and decode. A register gather on
        # the two-word half-bit tile fails Triton 3.8 warp-local lowering.
        col = j * BK + tl.arange(0, BK)
        end = col // 2 + 1 if RATE2 == 1 else (col + 1) * RATE2 // 2
        word = (end - 1) // 32
        shift = (-end) & 31
        ptr = words + out[:, None] * WORDS + word[None, :]
        mask = (out[:, None] < N) & (word[None, :] < WORDS)
        lo = tl.load(ptr, mask, 0)
        hi = tl.load(ptr - 1, mask & (word[None, :] > 0), 0)
        state = (
            (lo >> shift[None, :].to(tl.uint32))
            | tl.where(
                shift[None, :] == 0, 0, hi << ((32 - shift[None, :]) & 31).to(tl.uint32)
            )
        ).to(tl.int32)
        if RATE2 == 1:
            index = (state & 1023) * 2 + (col[None, :] & 1)
        else:
            index = state & 4095
        return tl.load(Table + index).to(tl.bfloat16)

    @triton.jit
    def _lm6_load(
        W,
        Table,
        out,
        j,
        R: tl.constexpr,
        K: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        quartet = j * (BK // 4) + tl.arange(0, BK // 4)
        offset = out[:, None] * (K * 3 // 4) + 3 * quartet[None, :]
        valid = (out[:, None] < R) & (quartet[None, :] < K // 4)
        v = tl.load(W + offset, valid, 0).to(tl.int32)
        v |= tl.load(W + offset + 1, valid, 0).to(tl.int32) << 8
        v |= tl.load(W + offset + 2, valid, 0).to(tl.int32) << 16
        # join appends the innermost axis, so interleave even and odd columns last.
        even = tl.join(v & 63, (v >> 12) & 63)
        odd = tl.join((v >> 6) & 63, v >> 18)
        index = tl.reshape(tl.join(even, odd), (BN, BK))
        return tl.load(Table + index).to(tl.bfloat16)

    @triton.jit
    def _dense_scale(acc, scale):
        # Match the BF16 unit projection followed by the FP32 row gain, even
        # when the caller requests FP32 logits from the vocabulary head.
        return acc.to(tl.bfloat16).to(tl.float32) * scale.to(tl.float32)

    @triton.jit
    def _dense_project(
        X,
        W,
        Scales,
        Table,
        Y,
        m,
        G: tl.constexpr,
        R: tl.constexpr,
        K: tl.constexpr,
        RATE2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        # Each program belongs to one group, including a partial last tile.
        # Ordinary linear is G=1, R=number of output rows.
        vector: tl.constexpr = m is None
        rows = tl.num_programs(1) // G if vector else m
        group = tl.program_id(1) % G
        row = tl.program_id(1) // G * BM + tl.arange(0, BM)
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        split = tl.program_id(2)
        xrow = row * G + group
        acc = tl.full((BM, BN), 0.0, tl.float32)
        # Pipelining the 32-row trellis tile spills registers on both GPU targets.
        stages: tl.constexpr = 1 if BM == 32 and RATE2 <= 8 else None
        for j in tl.range(split, tl.cdiv(K, BK), SPLIT_K, num_stages=stages):
            col = j * BK + tl.arange(0, BK)
            a = tl.load(
                X + xrow[:, None] * K + col[None, :],
                (row[:, None] < rows) & (col[None, :] < K),
                0,
            )
            if RATE2 == 12:
                q = _lm6_load(W + group * R * (K * 3 // 4), Table, out, j, R, K, BN, BK)
            elif RATE2 == 16:
                pos = (group * R + out[:, None]) * K + col[None, :]
                valid = (out[:, None] < R) & (col[None, :] < K)
                index = tl.load(W + pos, valid, 0).to(tl.int32)
                q = tl.load(Table + index).to(tl.bfloat16)
            else:
                WORDS: tl.constexpr = tl.cdiv(K * RATE2, 64)
                words = W + group * R * WORDS
                q = _decode_words(words, Table, out, j, R, WORDS, RATE2, BK)
            acc += _product(a, q, BM)
        dst = group * R + out
        if SPLIT_K == 1:
            scale = tl.load(Scales + dst, out < R, 0.0)
            acc = _dense_scale(acc, scale[None, :])
        base = (row.to(tl.int64) * SPLIT_K + split) * (G * R)
        tl.store(
            Y + base[:, None] + dst[None, :],
            acc,
            (row[:, None] < rows) & (out[None, :] < R),
        )

    @triton.jit
    def _reduce_dense(
        Partial, Scales, Y, N: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(1)
        out = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        split = tl.arange(0, SPLIT_K)
        pos = (row * SPLIT_K + split[:, None]) * N + out[None, :]
        acc = tl.sum(tl.load(Partial + pos, out[None, :] < N, 0.0), 0)
        scale = tl.load(Scales + out, out < N, 0.0)
        tl.store(Y + row * N + out, _dense_scale(acc, scale), out < N)

    @triton.jit
    def _rtr_store(
        Y,
        Scales,
        acc,
        e,
        addr,
        slots,
        active,
        out,
        scale_offset,
        N: tl.constexpr,
        ADD: tl.constexpr,
    ):
        if Scales is None:
            scales = (addr + scale_offset).to(tl.pointer_type(tl.float16))
        else:
            scales = Scales + e * N
        scale = tl.load(scales + out, out < N, 0.0).to(tl.float32)
        pos = slots[:, None] * N + out[None, :]
        mask = active[:, None] & (out[None, :] < N)
        result = acc * scale[None, :]
        if ADD:
            result += tl.load(Y + pos, mask, 0.0).to(tl.float32)
        tl.store(Y + pos, result, mask)

    @triton.jit
    def _rtr(
        X,
        Addresses,
        Table,
        Ids,
        Order,
        Starts,
        Ends,
        Flags,
        Y,
        Scales,
        code_offset,
        scale_offset,
        E: tl.constexpr,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        WORDS: tl.constexpr,
        RATE2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        ADD: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        e, slots = _group(Ids, Order, Starts, Ends, E, BM)
        if e >= E:
            return
        active = slots >= 0
        if ADD:
            active = active & tl.load(Flags + slots, active, 0).to(tl.int1)
            if tl.sum(active.to(tl.int32), 0) == 0:
                return
        addr = tl.load(Addresses + e)
        if addr == 0:
            return
        words = (addr + code_offset).to(tl.pointer_type(tl.uint32))
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        split = tl.program_id(2)
        for j in range(split, tl.cdiv(K, BK), SPLIT_K):
            col = j * BK + tl.arange(0, BK)
            a = tl.load(
                X + (slots[:, None] // TOP) * K + col[None, :],
                active[:, None] & (col[None, :] < K),
                0.0,
            )
            q = _decode_words(words, Table, out, j, N, WORDS, RATE2, BK)
            acc += _product(a, q, BM)
        if SPLIT_K > 1:
            pos = (slots[:, None] * SPLIT_K + split) * N + out[None, :]
            tl.store(Y + pos, acc, active[:, None] & (out[None, :] < N))
        else:
            _rtr_store(
                Y, Scales, acc, e, addr, slots, active, out, scale_offset, N, ADD
            )

    @triton.jit
    def _reduce_rtr(
        Partial,
        Addresses,
        Ids,
        Flags,
        Y,
        Scales,
        scale_offset,
        N: tl.constexpr,
        ADD: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        slot = tl.program_id(1)
        if ADD and tl.load(Flags + slot) == 0:
            return
        e = tl.load(Ids + slot).to(tl.int64)
        addr = tl.load(Addresses + e)
        if addr == 0:
            return
        out = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        split = tl.arange(0, SPLIT_K)
        pos = (slot * SPLIT_K + split[:, None]) * N + out[None, :]
        acc = tl.sum(tl.load(Partial + pos, out[None, :] < N, 0.0), 0)
        slots = slot + tl.arange(0, 1)
        _rtr_store(
            Y,
            Scales,
            acc[None, :],
            e,
            addr,
            slots,
            slots >= 0,
            out,
            scale_offset,
            N,
            ADD,
        )

    @triton.jit
    def _routed_unit(
        X,
        W,
        S,
        Ids,
        Order,
        Starts,
        Ends,
        Flags,
        Y,
        offset,
        E: tl.constexpr,
        TOP: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        WS: tl.constexpr,
        SS: tl.constexpr,
        RATE2: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        TRANSPOSE: tl.constexpr,
    ):
        # QAD differentiates only the small routed projections. Decode one
        # tile in registers for either direction, never materialize an expert.
        e, slots = _group(Ids, Order, Starts, Ends, E, BM)
        if e >= E:
            return
        active = slots >= 0
        if Flags is not None:
            active = active & tl.load(Flags + slots, active, 0).to(tl.int1)
            if tl.sum(active.to(tl.int32), 0) == 0:
                return
        if RATE2:
            words = (tl.load(W + e) + offset).to(tl.pointer_type(tl.uint32))
        width: tl.constexpr = BK if TRANSPOSE else BN
        size: tl.constexpr = K if TRANSPOSE else N
        steps: tl.constexpr = tl.cdiv(N, BN) if TRANSPOSE else tl.cdiv(K, BK)
        tile = tl.program_id(0)
        acc = tl.full((BM, width), 0.0, tl.float32)
        for i in range(steps):
            j = tile if TRANSPOSE else i
            out = (i if TRANSPOSE else tile) * BN + tl.arange(0, BN)
            col = j * BK + tl.arange(0, BK)
            if RATE2:
                w = _decode_words(
                    words, S, out, j, N, tl.cdiv(K * RATE2, 64), RATE2, BK
                )
            else:
                w = _mx_load(W, S, e, out, j, N, K, WS, SS, BN, BK)
            if TRANSPOSE:
                a = tl.load(
                    X + slots[:, None] * N + out[None, :],
                    active[:, None] & (out[None, :] < N),
                    0.0,
                )
                acc += _product(a, tl.trans(w), BM)
            else:
                a = tl.load(
                    X + (slots[:, None] // TOP) * K + col[None, :],
                    active[:, None] & (col[None, :] < K),
                    0.0,
                )
                if not RATE2:
                    a = _act(a, BM, BK)
                acc += _product(a, w, BM)
        ix = tile * width + tl.arange(0, width)
        tl.store(
            Y + slots[:, None] * size + ix[None, :],
            acc,
            active[:, None] & (ix[None, :] < size),
        )


def triton_fp8_linear(x, w_fp8, s_e8m0, *, quantize_input=False, decode=False):
    """FP8 block linear with a vector tile for decode and tensor cores for prefill."""
    n, k = w_fp8.shape
    m = x.numel() // k
    if x.shape[-1] != k or s_e8m0.shape != (math.ceil(n / 32), math.ceil(k / 32)):
        raise ValueError("invalid FP8 block layout")
    if not available(x.device):
        a = _arch().fp8_activation(x) if quantize_input else x
        return F.linear(a.float(), _arch().dequant_fp8_block(w_fp8, s_e8m0)).bfloat16()
    y = x.new_empty((*x.shape[:-1], n), dtype=torch.bfloat16)
    bm = 1 if m <= 8 else min(64, triton.next_power_of_2(max(16, m)))
    bn, bk = (32, 128) if bm == 1 else (64, 64)
    if fast_verify.get() and 2 <= m <= 8:
        # Share the FP8 weight tile across candidate rows. Both B200 and H100
        # prefer 32 output columns and a single 128-wide reduction here.
        bm, bn, bk = 16, 32, 128
    # Hopper's wide output projections amortize the activation quantization
    # across 64 rows. Narrow outputs and Blackwell favor more independent tiles.
    if (
        decode
        and bm == 1
        and n >= 5120
        and torch.cuda.get_device_capability(x.device)[0] == 9
    ):
        bn = 64
    split = _split_k(m, k)
    partial = x.new_empty((m, split, n), dtype=torch.float32) if split > 1 else y
    with torch.cuda.device(x.device):
        _fp8_project[(triton.cdiv(n, bn), triton.cdiv(m, bm), split)](
            x.contiguous(),
            w_fp8.contiguous().view(torch.float8_e4m3fn),
            s_e8m0.contiguous().view(torch.uint8),
            partial,
            m,
            n,
            k,
            bm,
            bn,
            bk,
            quantize_input,
            split,
            num_warps=4,
        )
        if split > 1:
            _reduce_project[(triton.cdiv(n, 128), m)](partial, y, n, split, 0, 128)
    return y


def triton_fp8_gemv(x, w_fp8, s_e8m0):
    return triton_fp8_linear(x, w_fp8, s_e8m0)


def triton_mxfp4_moe_forward(
    x,
    w1_u8,
    s1_u8,
    w3_u8,
    s3_u8,
    w2_u8,
    s2_u8,
    topk_ids,
    topk_weights,
    swiglu_limit=10.0,
    *,
    observe=None,
):
    """Route in place, preserving weight-before-down-quantization from the checkpoint."""
    ids, weights = topk_ids.contiguous(), topk_weights.contiguous()
    t, top = ids.shape
    experts, inter = w1_u8.shape[:2]
    dim = x.shape[-1]
    pairs = ((w1_u8, s1_u8), (w3_u8, s3_u8), (w2_u8, s2_u8))
    if not available(x.device):
        return _mx_reference(x, pairs, ids, weights, swiglu_limit, observe)
    if w1_u8.stride() != w3_u8.stride() or s1_u8.stride() != s3_u8.stride():
        raise ValueError("gate/up slab strides differ")
    if 2 <= t <= 16 and not serial_rows.get():
        bank = tuple(
            (w.view(torch.uint8), s.view(torch.uint8))
            for w, s in (pairs[0], pairs[2], pairs[1])
        )
        return _small_moe(
            x, bank, None, ids, weights, None, swiglu_limit, inter, observe
        )
    order, starts, ends, tiles, bm = _routes(ids, experts)
    bn, bk = (8, 128) if bm == 1 else (32, 64)
    v = x.new_empty((ids.numel(), inter), dtype=torch.float32)
    gate_split, down_split = _split_k(t, dim), _split_k(t, inter)
    combined = bm == 1 or down_split > 1
    y = x.new_empty((t if combined else ids.numel(), dim), dtype=torch.float32)
    with torch.cuda.device(x.device):
        gate = v.new_empty((ids.numel(), 2, gate_split, inter)) if gate_split > 1 else v
        _mx_gate[(triton.cdiv(inter, bn), tiles, gate_split)](
            x.contiguous(),
            w1_u8.view(torch.uint8),
            s1_u8.view(torch.uint8),
            w3_u8.view(torch.uint8),
            s3_u8.view(torch.uint8),
            ids,
            order,
            starts,
            ends,
            gate,
            swiglu_limit,
            experts,
            top,
            inter,
            dim,
            w1_u8.stride(0),
            s1_u8.stride(0),
            bm,
            bn,
            bk,
            gate_split,
            num_warps=2 if bm == 1 else 4,
        )
        if gate_split > 1:
            _reduce_gate[(triton.cdiv(inter, 128), ids.numel())](
                gate, v, inter, gate_split, swiglu_limit, 128
            )
        if observe is not None:
            observe((v * weights.reshape(-1, 1)).bfloat16(), weights)
        down = y.new_empty((ids.numel(), down_split, dim)) if down_split > 1 else y
        grid_y = t if bm == 1 and down_split == 1 else tiles
        _mx_down[(triton.cdiv(dim, bn), grid_y, down_split)](
            v,
            w2_u8.view(torch.uint8),
            s2_u8.view(torch.uint8),
            ids,
            weights,
            order,
            starts,
            ends,
            down,
            experts,
            top,
            dim,
            inter,
            w2_u8.stride(0),
            s2_u8.stride(0),
            bm,
            bn,
            bk,
            down_split,
            num_warps=2 if bm == 1 else 4,
        )
        if down_split > 1:
            _reduce_project[(triton.cdiv(dim, 128), t)](
                down, y, dim, down_split, top, 128
            )
    return y if combined else y.view(t, top, dim).sum(1)


class _FrozenOp(torch.autograd.Function):
    """Keep the production forward. Recompute only the activation derivative in PyTorch."""

    @staticmethod
    def forward(ctx, kernel, reference, *args):
        ctx.reference = reference
        ctx.save_for_backward(*args)
        return kernel(*args)

    @staticmethod
    def backward(ctx, *grad):
        needs = ctx.needs_input_grad[2:]
        args = [
            t.detach().requires_grad_() if need else t
            for t, need in zip(ctx.saved_tensors, needs, strict=True)
        ]
        inputs = [t for t, need in zip(args, needs, strict=True) if need]
        with torch.enable_grad():
            result = ctx.reference(*args)
        grads = iter(torch.autograd.grad(result, inputs, grad))
        return None, None, *(next(grads) if need else None for need in needs)


def _sparse_reference(q, kv, idx, sink, extra, extra_idx, scales):
    b = q.shape[0]
    batch = torch.arange(b, device=q.device)[:, None, None]
    rows, valid = kv[batch, idx.clamp_min(0)], idx >= 0
    if extra is not None:
        at = batch, extra_idx.clamp_min(0)
        vals = extra[at]
        if scales is not None:
            vals = fp4_reference(vals, scales.view(torch.uint8)[at], 16).to(q.dtype)
        rows = torch.cat((rows, vals), 2)
        valid = torch.cat((valid, extra_idx >= 0), 2)
    return _arch().TorchOps(q.device).sparse(q, rows, valid, sink)


def triton_sparse_attn(q, kv, idx, sink, extra=None, extra_idx=None, scales=None):
    """Multi-query online softmax over the causal window and optional compressed cache."""
    b, length, h, d = q.shape
    args = q, kv, idx, sink, extra, extra_idx, scales
    if not available(q.device):
        return _sparse_reference(*args)
    if torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad):
        return _FrozenOp.apply(triton_sparse_attn, _sparse_reference, *args)
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    has_extra = extra is not None
    compressed = extra if has_extra else kv
    with torch.cuda.device(q.device):
        _sparse[(triton.cdiv(h, 16), b * length)](
            q.contiguous(),
            kv.contiguous(),
            idx.contiguous(),
            compressed,
            extra_idx.contiguous() if has_extra else idx,
            scales.view(torch.float8_e4m3fn) if scales is not None else kv,
            sink.contiguous(),
            y,
            length,
            kv.shape[1],
            idx.shape[-1],
            extra_idx.shape[-1] if has_extra else 0,
            compressed.stride(0),
            scales.stride(0) if scales is not None else 0,
            h,
            d,
            16,
            32,
            has_extra,
            scales is not None,
            num_warps=8 if serial_rows.get() else 4,
            num_stages=1,
        )
    return y


def rtr_values_reference(words, table, rate2, n):
    """Direct end-bit formula, including symbols spanning two 32-bit words."""
    col = torch.arange(n, device=words.device)
    end = col // 2 + 1 if rate2 == 1 else (col + 1) * rate2 // 2
    word = (end - 1) // 32
    shift = (-end) % 32
    raw = words.long() & 0xFFFFFFFF
    joined = (F.pad(raw, (1, 0))[..., word] << 32) | raw[..., word]
    state = joined >> shift
    index = (state & 1023) * 2 + (col & 1) if rate2 == 1 else state & 4095
    return table.flatten()[index]


def rotate_activations(x, paley, sign_scale):
    """Apply the transpose of the stored inverse rotation to the short operand.

    If decoded weights are (H q B) * sign_scale, their inner product with x
    equals the inner product of q with H ((x * sign_scale) B.T). This avoids
    both a reconstructed expert matrix and a butterfly for every output row.
    """
    p = paley.shape[0]
    h, rem = divmod(x.shape[-1], p)
    if rem or h.bit_count() != 1:
        raise ValueError("rotation must be Sylvester times Paley")
    z = (x.float() * sign_scale).reshape(-1, p)
    if p > 1:
        z = torch.matmul(z.to(paley.dtype), paley.T)
    z = z.reshape_as(x)
    if not available(x.device):
        # CPU oracle for the transpose, using the canonical reduction tree.
        return _arch_butterfly_reference(z, p)
    return _Butterfly.apply(z, h, p)


class _Butterfly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, h, p):
        ctx.h, ctx.p = h, p
        y = torch.empty_like(z, dtype=torch.bfloat16)
        with torch.cuda.device(z.device):
            _butterfly[(z.numel() // h,)](z.contiguous(), y, h, p, h.bit_length() - 1)
        return y

    @staticmethod
    def backward(ctx, dy):
        # The unnormalized Sylvester transform is symmetric.
        return _Butterfly.forward(ctx, dy, ctx.h, ctx.p), None, None


def _arch_butterfly_reference(z, p):
    h = p
    while h < z.shape[-1]:
        a, b = z.reshape(-1, 2, h).unbind(1)
        z = torch.stack((a + b, a - b), 1).reshape_as(z)
        h *= 2
    return z


def _dense_tiles(m, groups, rank, k):
    if m > 8:
        return min(64, 1 << (max(16, m) - 1).bit_length()), 64, 64, 1
    # Count actual output tiles, including each group's tail. The head and
    # wide query projections already have enough work without partial sums.
    bn = 32
    tiles = (1 if serial_rows.get() else m) * groups * math.ceil(rank / bn)
    return 1, bn, 128, _split_k(m, k) if tiles < 256 else 1


def _dense_packed(
    x, packed_codes, scales, table, rate, paley, sign_scale, groups, rank, decode
):
    k, n = x.shape[-1], groups * rank
    m = x.numel() // (groups * k)
    rate2 = int(2 * codes.RATES[rate])
    trellis = rate.startswith("rtr")
    width = math.ceil(k * rate2 / 64) if trellis else k * rate2 // 16
    if (
        packed_codes.shape != (n, width)
        or scales.numel() != n
        or (rate == "lm6" and k % 4)
    ):
        raise ValueError("invalid packed dense dimensions")
    if trellis:
        if packed_codes.dtype not in (torch.int32, torch.uint32):
            raise ValueError("trellis codes must be 32-bit words")
        packed_codes = packed_codes.view(torch.uint32)
    elif packed_codes.dtype != torch.uint8:
        raise ValueError("Lloyd-Max codes must be bytes")
    shape = (*x.shape[:-1], rank)
    if not m or not rank:
        return x.new_empty(shape)
    a = rotate_activations(x.reshape(-1, k), paley, sign_scale)
    if not available(x.device):
        if trellis:
            q = rtr_values_reference(packed_codes, table, rate2, k)
        else:
            idx = codes._unpack_lm6(packed_codes) if rate == "lm6" else packed_codes
            q = table[idx.long()]
        y = torch.einsum(
            "mgk,grk->mgr",
            a.float().view(m, groups, k),
            q.float().view(groups, rank, k),
        )
        return (
            (y.to(x.dtype).float() * scales.float().view(groups, rank))
            .to(x.dtype)
            .reshape(shape)
        )

    bm, bn, bk, split = _dense_tiles(m, groups, rank, k)
    scales = scales.contiguous()
    y = x.new_empty(shape)
    partial = x.new_empty((m, split, n), dtype=torch.float32) if split > 1 else y
    grid = (triton.cdiv(rank, bn), groups * triton.cdiv(m, bm), split)
    with torch.cuda.device(x.device):
        _dense_project[grid](
            a,
            packed_codes.contiguous(),
            scales,
            table.contiguous(),
            partial,
            None if decode and trellis and bm == 1 else m,
            groups,
            rank,
            k,
            rate2,
            bm,
            bn,
            bk,
            split,
            num_warps=4,
        )
        if split > 1:
            _reduce_dense[(triton.cdiv(n, 128), m)](partial, scales, y, n, split, 128)
    return y


def triton_dense_packed_linear(
    x, packed_codes, scales, table, rate, paley, sign_scale, *, decode=False
):
    """Project arbitrary leading dimensions against packed, independently scaled rows."""
    return _dense_packed(
        x,
        packed_codes,
        scales,
        table,
        rate,
        paley,
        sign_scale,
        1,
        len(packed_codes),
        decode,
    )


def triton_dense_packed_grouped(
    x,
    packed_codes,
    scales,
    table,
    rate,
    paley,
    sign_scale,
    groups,
    rank,
    *,
    decode=False,
):
    """Project each activation group against its own consecutive block of rows."""
    if x.shape[-2] != groups:
        raise ValueError("group count does not match activations")
    return _dense_packed(
        x, packed_codes, scales, table, rate, paley, sign_scale, groups, rank, decode
    )


class PackedBank(NamedTuple):
    addresses: torch.Tensor
    table: torch.Tensor
    rate2: int
    projections: tuple
    rotations: tuple
    # Keep streamed records alive even when a prefill exceeds the LRU capacity.
    records: tuple = ()
    # Live snapped scales when a streamed bank is being polished in memory.
    scales: tuple = ()


def triton_rtr_dequant_gemv(x, bank, j, ids, routes, *, flags=None, out=None):
    """Direct packed row projection. The activation has already been rotated."""
    n, k, offset, scales = bank.projections[j]
    order, starts, ends, tiles, bm = routes
    bn, bk = (8, 128) if bm == 1 else (32, 64)
    add = out is not None
    if not add:
        out = x.new_empty((ids.numel(), n), dtype=torch.bfloat16)
    top = 1 if j == 1 else ids.shape[1]
    split = _split_k(len(ids), k)
    partial = (
        x.new_empty((ids.numel(), split, n), dtype=torch.float32) if split > 1 else out
    )
    live = bank.scales[j] if bank.scales else None
    with torch.cuda.device(x.device):
        _rtr[(triton.cdiv(n, bn), tiles, split)](
            x,
            bank.addresses,
            bank.table,
            ids,
            order,
            starts,
            ends,
            flags,
            partial,
            live,
            offset,
            scales,
            bank.addresses.numel(),
            top,
            n,
            k,
            math.ceil(k * bank.rate2 / 64),
            bank.rate2,
            bm,
            bn,
            bk,
            add,
            split,
            num_warps=2 if bm == 1 else 4,
        )
        if split > 1:
            _reduce_rtr[(triton.cdiv(n, 128), ids.numel())](
                partial,
                bank.addresses,
                ids,
                flags,
                out,
                live,
                scales,
                n,
                add,
                split,
                128,
            )
    return out


class _RoutedUnit(torch.autograd.Function):
    """Frozen packed matrix with a straight-through activation derivative."""

    @staticmethod
    def _project(x, bank, j, ids, routes, flags, transpose):
        if isinstance(bank, PackedBank):
            n, k, offset, _ = bank.projections[j]
            w, s, rate2 = bank.addresses, bank.table, bank.rate2
            ws = ss = 0
        else:
            w, s = bank[j]
            n, k, offset, rate2 = w.shape[1], w.shape[-1] * 2, 0, 0
            ws, ss = w.stride(0), s.stride(0)
        top = 1 if j == 1 else ids.shape[1]
        order, starts, ends, tiles, bm = routes
        bn, bk = 32, 64
        size, width = (k, bk) if transpose else (n, bn)
        allocate = x.new_empty if flags is None else x.new_zeros
        result = allocate((ids.numel(), size), dtype=torch.float32)
        with torch.cuda.device(x.device):
            _routed_unit[(triton.cdiv(size, width), tiles)](
                x.contiguous(),
                w,
                s,
                ids,
                order,
                starts,
                ends,
                flags,
                result,
                offset,
                len(w),
                top,
                n,
                k,
                ws,
                ss,
                rate2,
                bm,
                bn,
                bk,
                transpose,
            )
        if transpose:
            return result.view(-1, top, k).sum(1).bfloat16()
        return result

    @staticmethod
    def forward(ctx, x, bank, j, ids, routes, flags):
        # Retain the packed records through backward, including LRU evictions.
        ctx.args = bank, j, ids, routes, flags
        return _RoutedUnit._project(x, *ctx.args, False)

    @staticmethod
    def backward(ctx, dy):
        dx = _RoutedUnit._project(dy.bfloat16(), *ctx.args, True)
        return dx, None, None, None, None, None


def _weighted_swiglu(gate, up, weights, limit):
    gate, up = gate.float(), up.float()
    if limit > 0:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    return (gate * gate.sigmoid() * up * weights.reshape(-1, 1)).bfloat16()


def train_routed(x, base, residual, ids, weights, flags, limit, scales=None):
    """Run QAD in the rotated basis. Row gains are the only trainable weights."""
    ids = ids.contiguous()
    routes = _routes(ids, len(base.addresses) if scales else len(base[0][0]))
    indices = ids.flatten()

    def project(inputs, j):
        out = None
        for part, (activation, bank, mask) in enumerate(inputs):
            z = _RoutedUnit.apply(activation, bank, j, ids, routes, mask)
            if scales:
                z = z * scales[part][j].index_select(0, indices)
            out = (z if out is None else out.float() + z).bfloat16()
        return out

    def inputs(a, j):
        if not scales:
            return ((a, base, None),)
        pairs = [(rotate_activations(a, *base.rotations[j]), base, None)]
        if residual is not None:
            pairs.append(
                (rotate_activations(a, *residual.rotations[j]), residual, flags)
            )
        return pairs

    first = inputs(x, 0)
    v = _weighted_swiglu(project(first, 0), project(first, 2), weights, limit)
    y = project(inputs(v, 1), 1)
    return y.view(*ids.shape, x.shape[-1]).sum(1, dtype=torch.float32)


def triton_rtr_moe_forward(x, base, residual, ids, weights, flags, limit):
    ids = ids.contiguous()
    routes = _routes(ids, base.addresses.numel())

    def project(v, bank, j, out=None):
        return triton_rtr_dequant_gemv(v, bank, j, ids, routes, flags=flags, out=out)

    def gate_up(bank, gate=None, up=None):
        a = rotate_activations(x, *bank.rotations[0])
        return project(a, bank, 0, gate), project(a, bank, 2, up)

    gate, up = gate_up(base)
    if residual is not None:
        gate, up = gate_up(residual, gate, up)
    v = _weighted_swiglu(gate, up, weights, limit)
    y = project(rotate_activations(v, *base.rotations[1]), base, 1)
    if residual is not None:
        y = project(rotate_activations(v, *residual.rotations[1]), residual, 1, y)
    return y.view(*ids.shape, x.shape[-1]).sum(1, dtype=torch.float32)


def triton_sinkhorn(mix, scale, base, h, iters, eps):
    if torch.is_grad_enabled() and mix.requires_grad:

        def kernel(z, s, b):
            return triton_sinkhorn(z, s, b, h, iters, eps)

        def reference(z, s, b):
            return _arch().TorchOps(z.device).sinkhorn(z, s, b, h, iters, eps)

        return _FrozenOp.apply(kernel, reference, mix, scale, base)
    shape = (*mix.shape[:-1], h)
    pre = mix.new_empty(shape)
    post = mix.new_empty(shape)
    comb = mix.new_empty((*shape, h))
    with torch.cuda.device(mix.device):
        _sinkhorn[(pre.numel() // h,)](
            mix.contiguous(), scale, base, pre, post, comb, h, iters, eps, num_warps=1
        )
    return pre, post, comb


# Single-token inference only. None of these kernels participates in QAD.
if triton is not None:
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _decode_rms(
        X, W, Y, eps, D: tl.constexpr, BLOCK: tl.constexpr, LOG: tl.constexpr
    ):
        col = tl.arange(0, BLOCK)
        off = tl.program_id(0) * D + col
        v = tl.load(X + off, col < D, 0.0).to(tl.float32)
        w = tl.load(W + col, col < D, 0.0).to(tl.float32)
        if D >= 128:
            # Match the vectorized float32 reduction in ATen's Reduce.cuh:
            # four independent lanes per thread, then descending offsets.
            lanes: tl.constexpr = 1 << LOG
            sums = tl.full((lanes, 4), 0.0, tl.float32)
            for j in tl.static_range(tl.cdiv(D, lanes * 4)):
                k = j * lanes * 4 + tl.arange(0, lanes * 4)
                a = tl.load(X + tl.program_id(0) * D + k, k < D, 0.0).to(tl.float32)
                sums += tl.reshape(a * a, (lanes, 4))
            even, odd = tl.split(tl.reshape(sums, (lanes, 2, 2)))
            a0, a2 = tl.split(even)
            a1, a3 = tl.split(odd)
            partial = a0 + a1 + a2 + a3
            for level in tl.static_range(LOG - 1, 4, -1):
                lo, hi = tl.split(tl.trans(tl.reshape(partial, (2, 1 << level))))
                partial = lo + hi
            total = tl.sum(partial, 0)
        else:
            total = tl.sum(v * v, 0)
        inv = tl.rsqrt(total * (1.0 / D) + eps)
        tl.store(Y + off, v * inv * w, col < D)

    @triton.jit
    def _decode_rope(
        X,
        Cos,
        Sin,
        Pos,
        Y,
        D: tl.constexpr,
        RD: tl.constexpr,
        STRIDE: tl.constexpr,
        INVERSE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # Load adjacent pairs, including the untouched prefix, just once.
        pair = tl.arange(0, BLOCK)
        off = tl.program_id(0) * D + pair * 2
        a = tl.load(X + off, pair < D // 2, 0.0).to(tl.float32)
        b = tl.load(X + off + 1, pair < D // 2, 0.0).to(tl.float32)
        pos = tl.load(Pos) // STRIDE * STRIDE
        j = pair - (D - RD) // 2
        freq = pos * (RD // 2) + j
        rotate = (j >= 0) & (j < RD // 2)
        c = tl.load(Cos + freq, rotate, 1.0)
        s = tl.load(Sin + freq, rotate, 0.0)
        if INVERSE:
            s = -s
        tl.store(Y + off, tl.where(rotate, a * c - b * s, a), pair < D // 2)
        tl.store(Y + off + 1, tl.where(rotate, a * s + b * c, b), pair < D // 2)

    @triton.jit
    def _decode_hc(
        X,
        Mix,
        Post,
        V,
        Y,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        b = tl.program_id(1)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        dst = tl.program_id(2)
        acc = tl.full((BLOCK,), 0.0, tl.float32)
        for src in tl.static_range(H):
            v = tl.load(X + (b * H + src) * D + col, col < D, 0.0).to(tl.float32)
            if Post is None:
                scale = tl.load(Mix + b * H + src)
            else:
                scale = tl.load(Mix + (b * H + src) * H + dst)
            acc += v * scale
        if Post is None:
            tl.store(Y + b * D + col, acc, col < D)
        else:
            value = tl.load(V + b * D + col, col < D, 0.0).to(tl.float32)
            acc += value * tl.load(Post + b * H + dst)
            tl.store(Y + (b * H + dst) * D + col, acc, col < D)

    @triton.jit
    def _check_lru_misses(
        Ids,
        Flags,
        Addresses,
        layer,
        Layers,
        Experts,
        Count,
        Miss,
        Hits,
        MissSlots,
        Touched,
        Pos,
        N: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        slot = tl.arange(0, BLOCK)
        active = tl.load(Flags + slot, slot < N, 0).to(tl.int1)
        expert = tl.load(Ids + slot, active, 0).to(tl.int32)
        addr = tl.load(Addresses + expert, active, 0)
        cold = active & (addr == 0)
        hot = active & (addr != 0)
        n = tl.sum(cold.to(tl.int32), 0)
        tl.atomic_add(Hits, tl.sum(hot.to(tl.int32), 0))
        tl.atomic_max(Touched + expert, tl.load(Pos) + 1, hot)
        if n > 0:
            start = tl.atomic_add(Count, n)
            tl.atomic_add(MissSlots, n)
            tl.atomic_xchg(Miss, 1)
            ix = start + tl.cumsum(cold.to(tl.int32), axis=0) - 1
            tl.store(Layers + ix, layer, cold)
            tl.store(Experts + ix, expert, cold)

    @triton.jit
    def _plan_groups(
        Ids, Flags, Order, Starts, Unique, R: tl.constexpr, BLOCK: tl.constexpr
    ):
        # The low bits retain the original route slot. The expansion bit
        # subdivides one expert into at most two homogeneous groups.
        ix = tl.arange(0, BLOCK)
        e = tl.load(Ids + ix, ix < R, 0).to(tl.int32)
        key = e * 2
        if Flags is not None:
            key += tl.load(Flags + ix, ix < R, 0).to(tl.int32)
        ordered = tl.sort(tl.where(ix < R, key * BLOCK + ix, 0x7FFFFFFF))
        key = ordered // BLOCK
        prev = tl.gather(key, tl.maximum(0, ix - 1), axis=0)
        first = ((ix == 0) | (key != prev)) & (ix < R)
        group = tl.cumsum(first.to(tl.int32), axis=0) - 1
        tl.store(Order + ix, ordered % BLOCK, ix < R)
        tl.store(Starts + group, ix, first)
        tl.store(Starts + tl.sum(first.to(tl.int32), 0), R)
        if Unique is not None:
            distinct = ((ix == 0) | (key // 2 != prev // 2)) & (ix < R)
            tl.store(Unique, tl.sum(distinct.to(tl.int32), 0))

    @triton.jit
    def _pair_product(a, w):
        x0, x1 = tl.split(tl.trans(a))
        p0 = tl.sum(x0[None, :] * w, 1)
        p1 = tl.sum(x1[None, :] * w, 1)
        return tl.trans(tl.join(p0, p1))

    @triton.jit
    def _four_product(a, w, BN: tl.constexpr, BK: tl.constexpr):
        left, right = tl.split(tl.permute(tl.reshape(a, (2, 2, BK)), (1, 2, 0)))
        merged = tl.join(_pair_product(left, w), _pair_product(right, w))
        return tl.reshape(tl.permute(merged, (2, 0, 1)), (4, BN))

    @triton.jit
    def _group_product(
        X,
        W,
        S,
        U,
        US,
        addr,
        expert,
        row,
        out,
        SPEC: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        DOWN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        # SPEC is (code1, scale1, code3, scale3, twice_the_rate) for RTR
        # and (weight_stride, scale_stride, 0, 0, 0) for MXFP4.
        RATE: tl.constexpr = SPEC[4]
        if RATE != 0:
            words = (addr + SPEC[0]).to(tl.pointer_type(tl.uint32))
            width: tl.constexpr = tl.cdiv(K * RATE, 64)
            if not DOWN:
                words3 = (addr + SPEC[2]).to(tl.pointer_type(tl.uint32))
        first = tl.full((BM, BN), 0.0, tl.float32)
        third = tl.full((BM, BN), 0.0, tl.float32)
        for j in range(tl.cdiv(K, BK)):
            col = j * BK + tl.arange(0, BK)
            a = tl.load(
                X + row[:, None] * K + col[None, :],
                (row[:, None] >= 0) & (col[None, :] < K),
                0.0,
            ).to(tl.float32)
            if RATE == 0:
                q = _mx_load(W, S, expert, out, j, N, K, SPEC[0], SPEC[1], BN, BK)
            else:
                q = _decode_words(words, S, out, j, N, width, RATE, BK).to(tl.float32)
            if BM == 16:
                first = tl.dot(a.to(tl.bfloat16), tl.trans(q.to(tl.bfloat16)), first)
            elif BM == 4:
                first += _four_product(a, q, BN, BK)
            else:
                first += _pair_product(a, q)
            if not DOWN:
                if RATE == 0:
                    r = _mx_load(U, US, expert, out, j, N, K, SPEC[0], SPEC[1], BN, BK)
                else:
                    r = _decode_words(words3, S, out, j, N, width, RATE, BK).to(
                        tl.float32
                    )
                if BM == 16:
                    third = tl.dot(
                        a.to(tl.bfloat16), tl.trans(r.to(tl.bfloat16)), third
                    )
                elif BM == 4:
                    third += _four_product(a, r, BN, BK)
                else:
                    third += _pair_product(a, r)
        if RATE != 0:
            scale = (addr + SPEC[1]).to(tl.pointer_type(tl.float16))
            first *= tl.load(scale + out, out < N, 0.0).to(tl.float32)[None, :]
            if not DOWN:
                scale3 = (addr + SPEC[3]).to(tl.pointer_type(tl.float16))
                third *= tl.load(scale3 + out, out < N, 0.0).to(tl.float32)[None, :]
        return first, third

    @triton.jit
    def _group_tile(
        X,
        W,
        S,
        U,
        US,
        RX,
        RW,
        RS,
        Ids,
        Flags,
        Weights,
        Order,
        Y,
        start,
        end,
        BASE: tl.constexpr,
        RES: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP: tl.constexpr,
        LIMIT: tl.constexpr,
        DOWN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pos = start + tl.arange(0, BM)
        slot = tl.load(Order + pos, pos < end, -1).to(tl.int32)
        leader = tl.load(Order + start).to(tl.int32)
        e = tl.load(Ids + leader).to(tl.int64)
        row = slot if DOWN else tl.where(slot >= 0, slot // TOP, -1)
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        addr = tl.load(W + e) if BASE[4] != 0 else e
        first, third = _group_product(
            X, W, S, U, US, addr, e, row, out, BASE, N, K, DOWN, BM, BN, BK
        )
        first = first.to(tl.bfloat16).to(tl.float32)
        third = third.to(tl.bfloat16).to(tl.float32)
        if RW is not None:
            extra = tl.load(RW + e)
            if (extra != 0) & (tl.load(Flags + leader) != 0):
                v, z = _group_product(
                    RX,
                    RW,
                    RS,
                    None,
                    None,
                    extra,
                    e,
                    row,
                    out,
                    RES,
                    N,
                    K,
                    DOWN,
                    BM,
                    BN,
                    BK,
                )
                first = (first + v).to(tl.bfloat16).to(tl.float32)
                third = (third + z).to(tl.bfloat16).to(tl.float32)
        if DOWN:
            value = first
        else:
            if LIMIT > 0:
                first = tl.minimum(first, LIMIT)
                third = tl.maximum(-LIMIT, tl.minimum(third, LIMIT))
            if BASE[4] == 0:
                sigmoid = tl.sigmoid(first)
            else:
                sigmoid = tl.div_rn(
                    tl.full((BM, BN), 1.0, tl.float32), 1.0 + libdevice.exp(-first)
                )
            value = first * sigmoid * third
            if BASE[4] != 0:
                value *= tl.load(Weights + slot, slot >= 0, 0.0)[:, None]
        tl.store(
            Y + slot[:, None] * N + out[None, :],
            value,
            (slot[:, None] >= 0) & (out[None, :] < N),
        )

    @triton.jit
    def _grouped_project(
        X,
        W,
        S,
        U,
        US,
        RX,
        RW,
        RS,
        Ids,
        Flags,
        Weights,
        Order,
        Starts,
        Y,
        BASE: tl.constexpr,
        RES: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP: tl.constexpr,
        LIMIT: tl.constexpr,
        DOWN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        g = tl.program_id(1)
        start = tl.load(Starts + g)
        end = tl.load(Starts + g + 1)
        if end <= start:
            return
        if (end - start <= 2) & (BM == 4):
            _group_tile(
                X,
                W,
                S,
                U,
                US,
                RX,
                RW,
                RS,
                Ids,
                Flags,
                Weights,
                Order,
                Y,
                start,
                end,
                BASE,
                RES,
                N,
                K,
                TOP,
                LIMIT,
                DOWN,
                2,
                BN,
                BK,
            )
        else:
            for offset in range(start, end, BM):
                _group_tile(
                    X,
                    W,
                    S,
                    U,
                    US,
                    RX,
                    RW,
                    RS,
                    Ids,
                    Flags,
                    Weights,
                    Order,
                    Y,
                    offset,
                    end,
                    BASE,
                    RES,
                    N,
                    K,
                    TOP,
                    LIMIT,
                    DOWN,
                    BM,
                    BN,
                    BK,
                )

    @triton.jit
    def _quantize_mx_rows(X, Weights, Y, K: tl.constexpr, BK: tl.constexpr):
        i = tl.program_id(1)
        col = tl.program_id(0) * BK + tl.arange(0, BK)
        x = tl.load(X + i * K + col, col < K, 0.0)
        if Weights is not None:
            x = x.to(tl.float32) * tl.load(Weights + i)
        v = _act(tl.reshape(x.to(tl.bfloat16), (1, BK)), 1, BK)
        tl.store(Y + i * K + col, tl.reshape(v, (BK,)), col < K)

    @triton.jit
    def _decode_rtr_rows(
        X,
        addr,
        Table,
        row,
        out,
        C1: tl.constexpr,
        S1: tl.constexpr,
        C3: tl.constexpr,
        S3: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        RATE: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT: tl.constexpr,
    ):
        # Match _rtr's strided split-K summation in registers. Each lane owns
        # one output row across all splits, avoiding a global partial tensor.
        words = (addr + C1).to(tl.pointer_type(tl.uint32))
        scale = (addr + S1).to(tl.pointer_type(tl.float16))
        width: tl.constexpr = tl.cdiv(K * RATE, 64)
        g = tl.full((SPLIT, BN), 0.0, tl.float32)
        u = tl.full((SPLIT, BN), 0.0, tl.float32)
        for part in range(SPLIT):
            gate = tl.full((BN,), 0.0, tl.float32)
            up = tl.full((BN,), 0.0, tl.float32)
            for j in range(part, tl.cdiv(K, BK), SPLIT):
                col = j * BK + tl.arange(0, BK)
                a = tl.load(X + row * K + col, col < K, 0.0).to(tl.float32)
                q = _decode_words(words, Table, out, j, N, width, RATE, BK)
                gate += tl.sum(a[None, :] * q.to(tl.float32), 1)
                if C3 >= 0:
                    words3 = (addr + C3).to(tl.pointer_type(tl.uint32))
                    r = _decode_words(words3, Table, out, j, N, width, RATE, BK)
                    up += tl.sum(a[None, :] * r.to(tl.float32), 1)
            lane = tl.arange(0, SPLIT)[:, None] == part
            g = tl.where(lane, gate[None, :], g)
            if C3 >= 0:
                u = tl.where(lane, up[None, :], u)
        first = tl.sum(g, 0) * tl.load(scale + out, out < N, 0.0).to(tl.float32)
        third = tl.full((BN,), 0.0, tl.float32)
        if C3 >= 0:
            scale3 = (addr + S3).to(tl.pointer_type(tl.float16))
            third = tl.sum(u, 0) * tl.load(scale3 + out, out < N, 0.0).to(tl.float32)
        return first, third

    @triton.jit
    def _decode_rtr(
        X,
        Addresses,
        Table,
        RX,
        Residual,
        RTable,
        Ids,
        Flags,
        Weights,
        Y,
        BASE: tl.constexpr,
        RES: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        TOP: tl.constexpr,
        LIMIT: tl.constexpr,
        DOWN: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        SPLIT: tl.constexpr,
    ):
        tile = tl.program_id(1)
        out = tl.program_id(0) * BN + tl.arange(0, BN)
        y = tl.full((BN,), 0.0, tl.float32)
        y1 = tl.full((BN,), 0.0, tl.float32)
        y2 = tl.full((BN,), 0.0, tl.float32)
        y3 = tl.full((BN,), 0.0, tl.float32)
        for r in range(TOP if DOWN else 1):
            slot = tile * TOP + r if DOWN else tile
            row = slot if DOWN else slot // TOP
            e = tl.load(Ids + slot)
            addr = tl.load(Addresses + e)
            first, third = _decode_rtr_rows(
                X,
                addr,
                Table,
                row,
                out,
                BASE[0],
                BASE[1],
                BASE[2],
                BASE[3],
                N,
                K,
                BASE[4],
                BN,
                BK,
                SPLIT,
            )
            first = first.to(tl.bfloat16).to(tl.float32)
            third = third.to(tl.bfloat16).to(tl.float32)
            if Residual is not None:
                extra = tl.load(Residual + e)
                if (extra != 0) & (tl.load(Flags + slot) != 0):
                    a, b = _decode_rtr_rows(
                        RX,
                        extra,
                        RTable,
                        row,
                        out,
                        RES[0],
                        RES[1],
                        RES[2],
                        RES[3],
                        N,
                        K,
                        RES[4],
                        BN,
                        BK,
                        SPLIT,
                    )
                    first = (first + a).to(tl.bfloat16).to(tl.float32)
                    third = (third + b).to(tl.bfloat16).to(tl.float32)
            if DOWN:
                # ATen's strided float sum uses four independent accumulators.
                y += tl.where(r % 4 == 0, first, 0.0)
                y1 += tl.where(r % 4 == 1, first, 0.0)
                y2 += tl.where(r % 4 == 2, first, 0.0)
                y3 += tl.where(r % 4 == 3, first, 0.0)
            else:
                if LIMIT > 0:
                    first = tl.minimum(first, LIMIT)
                    third = tl.maximum(-LIMIT, tl.minimum(third, LIMIT))
                # Match the reference aten::sigmoid, including precise division.
                exp = libdevice.exp(-first)
                sigmoid = tl.div_rn(tl.full((BN,), 1.0, tl.float32), 1.0 + exp)
                y = first * sigmoid * third * tl.load(Weights + slot)
        if DOWN:
            y = y + y1 + y2 + y3
        tl.store(Y + tile * N + out, y, out < N)


def _rms_lanes(d, rows):
    return min((d // 4).bit_length() - 1, max(5, 10 - rows.bit_length()))


def triton_rmsnorm_decode(x, weight, eps):
    if not available(x.device):
        v = x.float()
        return (v * torch.rsqrt((v * v).sum(-1, True) / v.size(-1) + eps) * weight).to(
            x.dtype
        )
    d = x.size(-1)
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    _decode_rms[(x.numel() // d,)](
        x.contiguous(),
        weight,
        y,
        eps,
        d,
        triton.next_power_of_2(d),
        _rms_lanes(d, 1 if serial_rows.get() else x.numel() // d),
        num_warps=8 if d >= 2048 else 4,
        enable_fp_fusion=False,
    )
    return y


def triton_rope_decode(x, cos, sin, pos, stride=1, inverse=False):
    d, rd = x.size(-1), 2 * cos.size(-1)
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    if not available(x.device):
        t = int(pos) // stride * stride
        c, s = cos[t], -sin[t] if inverse else sin[t]
        a, b = x[..., -rd::2].float(), x[..., -rd + 1 :: 2].float()
        y[..., :-rd] = x[..., :-rd]
        y[..., -rd::2] = a * c - b * s
        y[..., -rd + 1 :: 2] = a * s + b * c
    else:
        _decode_rope[(x.numel() // d,)](
            x.contiguous(),
            cos,
            sin,
            pos,
            y,
            d,
            rd,
            stride,
            inverse,
            triton.next_power_of_2(d // 2),
            num_warps=2,
            enable_fp_fusion=False,
        )
    return y


def triton_hc_decode(x, mix, post=None, v=None):
    """Collapse H residual streams or combine them with the new block output."""
    if not available(x.device):
        if post is None:
            z = (mix[..., None] * x.float()).sum(2)
        else:
            z = post[..., None] * v[..., None, :] + (
                mix[..., None] * x[..., None, :]
            ).sum(2)
        return z.to(x.dtype)
    b, length, h, d = x.shape
    y = x.new_empty((b, length, d) if post is None else x.shape)
    _decode_hc[(triton.cdiv(d, 256), b * length, 1 if post is None else h)](
        x.contiguous(),
        mix.contiguous(),
        post,
        v,
        y,
        h,
        d,
        256,
        enable_fp_fusion=False,
    )
    return y


def triton_sparse_attn_decode(
    q, ring, pos, sink, extra=None, extra_idx=None, scales=None
):
    b, length, h, d = q.shape
    w = ring.size(1)
    if length != 1 or not ring.is_contiguous():
        raise ValueError("decode requires one token and a contiguous window ring")
    if not available(q.device):
        end = int(pos) + 1
        idx = torch.arange(max(end - w, 0), end).remainder(w).expand(b, 1, -1)
        return _sparse_reference(q, ring, idx, sink, extra, extra_idx, scales)
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    source = ring if extra is None else extra
    _sparse[(triton.cdiv(h, 16), b)](
        q.contiguous(),
        ring,
        pos,
        source,
        pos if extra is None else extra_idx.contiguous(),
        ring if scales is None else scales.view(torch.float8_e4m3fn),
        sink.contiguous(),
        y,
        None,
        w,
        w,
        0 if extra is None else extra_idx.size(-1),
        source.stride(0),
        0 if scales is None else scales.stride(0),
        h,
        d,
        16,
        32,
        extra is not None,
        scales is not None,
        num_warps=8,
        num_stages=1,
    )
    return y


def triton_check_lru_misses(ids, flags, layer, state):
    """Append at most one miss per active route. All buffers belong to this stage."""
    addr = state.slot_addr[layer]
    if available(ids.device):
        _check_lru_misses[(1,)](
            ids,
            flags,
            addr,
            layer,
            state.miss_layers,
            state.miss_experts,
            state.miss_count,
            state.had_miss,
            state.hit_count,
            state.miss_slot_count,
            state.touched[layer],
            state.pos,
            ids.numel(),
            triton.next_power_of_2(ids.numel()),
            num_warps=1,
        )
        return
    active = ids[flags].long()
    cold = addr[active] == 0
    state.touched[layer, active[~cold]] = int(state.pos) + 1
    state.hit_count += (~cold).sum()
    misses = active[cold]
    if misses.numel():
        start = int(state.miss_count)
        end = start + len(misses)
        state.miss_layers[start:end] = layer
        state.miss_experts[start:end] = misses
        state.miss_count.fill_(end)
        state.miss_slot_count += len(misses)
        state.had_miss.fill_(1)


def _rtr_decode_reference(x, base, residual, ids, weights, flags, limit):
    # The CPU oracle resolves actual record references, never arbitrary pointers.
    def project(a, j):
        result = None
        for bank in (base, residual):
            if bank is None:
                continue
            inp = rotate_activations(a, *bank.rotations[int(j == 1)]).float()
            records = {t.data_ptr(): t for t in bank.records}
            n, k, offset, scale = bank.projections[j]
            if result is None:
                result = torch.zeros(ids.numel(), n, dtype=torch.bfloat16)
            for slot, expert in enumerate(ids.flatten()):
                addr = int(bank.addresses[expert])
                if bank is residual and (not flags.flatten()[slot] or not addr):
                    continue
                raw = records[addr]
                words = raw[offset:scale].view(torch.int32).reshape(n, -1)
                w = rtr_values_reference(words, bank.table, bank.rate2, k).bfloat16()
                gain = raw[scale : scale + 2 * n].view(torch.float16).float()
                row = slot if j == 1 else slot // ids.size(1)
                result[slot] = result[slot].float() + (w.float() @ inp[row]) * gain
        return result

    v = _weighted_swiglu(project(x, 0), project(x, 2), weights, limit)
    return project(v, 1).view(*ids.shape, -1).sum(1, dtype=torch.float32)


def _small_groups(ids, flags=None, unique=None):
    """Sorted route slots and fixed-size group offsets. Unused spans are empty."""
    size = ids.numel()
    starts = torch.zeros(size + 1, dtype=torch.int32, device=ids.device)
    if available(ids.device):
        order = torch.empty_like(starts[:-1])
        _plan_groups[(1,)](
            ids.contiguous(),
            flags,
            order,
            starts,
            unique,
            size,
            triton.next_power_of_2(size),
            num_warps=1,
        )
        return order, starts
    keys = ids.flatten() * 2
    if flags is not None:
        keys = keys + flags.flatten().int()
    sorted_keys, order = keys.sort(stable=True)
    changes = 1 + torch.nonzero(sorted_keys[1:] != sorted_keys[:-1]).flatten()
    starts[1 : 1 + len(changes)] = changes
    starts[1 + len(changes)] = size
    if unique is not None:
        unique.fill_(ids.unique().numel())
    return order.int(), starts


# MXFP4 pairs retain the vector reduction order and share one unpack.
# RTR has enough unpack work per weight for a full tensor-core tile.
_SMALL_TILE = {"mxfp4": (4, 8, 128, 2), "rtr": (16, 32, 64, 4)}


def _small_project(x, bank, residual, ids, weights, flags, plan, limit, down, y):
    mx = not isinstance(bank, PackedBank)
    n, k = y.size(1), x.size(1)
    if mx:
        w, s = bank[int(down)]
        u, us = (None, None) if down else bank[2]
        spec = (w.stride(0), s.stride(0), 0, 0, 0)
        x = _mx_input(x, weights if down else None)
    else:
        w, s = bank.addresses, bank.table
        u = us = None
        spec = _bank_spec(bank, down)
        original = x
        x = rotate_activations(x, *bank.rotations[int(down)])
    correction = (None, None, None)
    if residual is not None:
        correction = (
            rotate_activations(original, *residual.rotations[int(down)]),
            residual.addresses,
            residual.table,
        )
    bm, bn, bk, warps = _SMALL_TILE["mxfp4" if mx else "rtr"]
    _grouped_project[(triton.cdiv(n, bn), ids.numel())](
        x.contiguous(),
        w,
        s,
        u,
        us,
        *correction,
        ids,
        flags,
        weights,
        *plan,
        y,
        spec,
        _bank_spec(residual, down),
        n,
        k,
        ids.size(1),
        limit,
        down,
        bm,
        bn,
        bk,
        num_warps=warps,
        num_stages=1,
    )
    return y


def _bank_spec(bank, down):
    if bank is None:
        return (0, 0, -1, 0, 0)
    p = bank.projections
    return (*p[int(down)][2:], *((-1, 0) if down else p[2][2:]), bank.rate2)


def _mx_input(x, weights):
    rows, k = x.shape
    y = torch.empty_like(x, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
    _quantize_mx_rows[(triton.cdiv(k, 256), rows)](x.contiguous(), weights, y, k, 256)
    return y


def _small_moe(x, bank, residual, ids, weights, flags, limit, inter, observe=None):
    mx = not isinstance(bank, PackedBank)
    ids, weights = ids.contiguous(), weights.contiguous()
    flags = flags.contiguous() if residual is not None else None
    with torch.cuda.device(x.device):
        plan = _small_groups(ids, flags, route_counter.get())
        v = x.new_empty(
            (ids.numel(), inter), dtype=torch.float32 if mx else torch.bfloat16
        )
        _small_project(x, bank, residual, ids, weights, flags, plan, limit, False, v)
        if observe is not None:
            observe((v * weights.reshape(-1, 1)).bfloat16(), weights)
        y = x.new_empty((ids.numel(), x.size(1)), dtype=torch.bfloat16)
        _small_project(v, bank, residual, ids, weights, flags, plan, limit, True, y)
        return y.view(*ids.shape, -1).sum(1, dtype=torch.float32)


def _decode_rtr_tiles(m, k):
    split = _split_k(m, k)
    # Two warps preserve _rtr's K-reduction tree. Use four rows for the
    # eight-way gate so its split sums reduce in the same order as _reduce_rtr.
    return (4 if split == 8 else 8), 128, split


def triton_rtr_moe_decode(x, base, residual, ids, weights, flags, limit):
    """One fused gate/up program per route, one down program per output tile."""
    if not available(x.device):
        return _rtr_decode_reference(x, base, residual, ids, weights, flags, limit)

    if 2 <= len(ids) <= 16 and not serial_rows.get():
        return _small_moe(
            x, base, residual, ids, weights, flags, limit, base.projections[0][0]
        )

    def project(a, down):
        n, k = base.projections[int(down)][:2]
        rows = len(ids) if down else ids.numel()
        y = x.new_empty((rows, n), dtype=torch.float32 if down else torch.bfloat16)
        rot = rotate_activations(a, *base.rotations[int(down)])
        res = (
            (None, None, None)
            if residual is None
            else (
                rotate_activations(a, *residual.rotations[int(down)]),
                residual.addresses,
                residual.table,
            )
        )
        bn, bk, split = _decode_rtr_tiles(len(ids), k)
        _decode_rtr[(triton.cdiv(n, bn), rows)](
            rot,
            base.addresses,
            base.table,
            *res,
            ids,
            flags,
            weights,
            y,
            _bank_spec(base, down),
            _bank_spec(residual, down),
            n,
            k,
            ids.size(1),
            limit,
            down,
            bn,
            bk,
            split,
            num_warps=2,
            num_stages=1,
        )
        return y

    return project(project(x, False), True)
