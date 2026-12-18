"""GDP, MXFP4 and expert routing primitives shared by the Triton kernels."""

import torch

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _delta(
        Q,
        K,
        V,
        G,
        Beta,
        S,
        Y,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        E: tl.constexpr,
        R: tl.constexpr,
        VE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        d = tl.arange(0, D)
        e = tl.program_id(1) * VE + tl.arange(0, VE)
        offset = (bh * D + d[:, None]) * E + e[None, :]
        s = tl.load(S + offset).to(tl.float32)
        for t in range(T):
            i = (bh // H * T + t) * H + bh % H
            s *= tl.exp(tl.load(G + i))
            for j in tl.static_range(R):
                pos = i * R + j
                k = tl.load(K + pos * D + d).to(tl.float32)
                k = k / tl.sqrt(tl.sum(k * k, 0) + 1.0e-6)
                v = tl.load(V + pos * E + e).to(tl.float32)
                err = (v - tl.sum(s * k[:, None], 0)) * tl.load(Beta + pos)
                s += k[:, None] * err[None, :]
            q = tl.load(Q + i * D + d).to(tl.float32)
            q = q / tl.sqrt(tl.sum(q * q, 0) + 1.0e-6) * (D**-0.5)
            tl.store(Y + i * E + e, tl.sum(s * q[:, None], 0))
        tl.store(S + offset, s)

    @triton.jit
    def _fp4(code):
        # E2M1 -> binary32 using a shared exponent bias. Handle the two
        # subnormal encodings (0 and 0.5) separately.
        m = (code & 7).to(tl.int32)
        normal = ((m + 252) << 22).to(tl.float32, bitcast=True)
        mag = tl.where(m < 2, m.to(tl.float32) * 0.5, normal)
        return tl.where((code & 8) != 0, -mag, mag)

    @triton.jit
    def _unpack(W, Sc, rows, off, K: tl.constexpr, BK: tl.constexpr):
        j = tl.arange(0, BK // 2)
        raw = tl.load(W + rows[:, None] * (K // 2) + off // 2 + j[None, :])
        exp = tl.load(
            Sc + rows[:, None] * (K // 32) + off // 32 + tl.arange(0, BK // 32)[None, :]
        ).to(tl.int32)
        scale = (exp << 23).to(tl.float32, bitcast=True)
        scale = tl.where(exp == 0, 5.877471754111438e-39, scale)
        values = tl.interleave(_fp4(raw), _fp4(raw >> 4))
        return tl.reshape(
            tl.reshape(values, (rows.shape[0], BK // 32, 32)) * scale[:, :, None],
            (rows.shape[0], BK),
        )


def cuda_delta(q, k, v, g, beta, state):
    b, t, h, d = q.shape
    e, r = v.size(-1), k.size(-2)
    out = q.new_empty(b, t, h, e)
    _delta[(b * h, e // 8)](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        state,
        out,
        t,
        h,
        d,
        e,
        r,
        8,
        num_warps=1,
    )
    return out, state


def _group_ids(ids, experts, block=32):
    """Fixed upper bound on the number of tiles. No host read of CUDA counts."""
    sorted_ids, order = ids.flatten().sort()
    bounds = torch.searchsorted(
        sorted_ids, torch.arange(experts + 1, device=ids.device)
    )
    counts = bounds.diff()
    ends = torch.nn.functional.pad(((counts + block - 1) // block).cumsum(0), (1, 0))
    tiles = torch.arange(ids.numel() // block + experts, device=ids.device)
    return order, bounds, torch.searchsorted(ends[1:], tiles, right=True), ends
