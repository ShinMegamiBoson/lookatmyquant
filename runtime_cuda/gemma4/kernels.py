"""Packed CUDA projections. No dense expert bank or rate-dependent host dispatch."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from runtime_mlx.gemma4 import TRELLIS_RATES
from runtime_mlx.gemma4.layout import row_bits

from . import codecs as codec


@lru_cache(None)
def _cuda_info(index):
    cc = torch.cuda.get_device_capability(index)
    props = torch.cuda.get_device_properties(index)
    smem = getattr(props, "shared_memory_per_block_optin", 0) or getattr(
        props, "max_shared_memory_per_block", 0
    )
    return cc, smem


def _device_info(device):
    device = torch.device(device)
    if device.type != "cuda":
        return (0, 0), 0
    return _cuda_info(
        device.index if device.index is not None else torch.cuda.current_device()
    )


def compute_dtype(device):
    if torch.device(device).type == "cuda" and _device_info(device)[0] < (8, 0):
        return torch.float16
    return torch.bfloat16


def _kernel_tile_config(device, m):
    """Return rows, columns, warps and pipeline stages for one projection."""
    cc, smem = _device_info(device)
    # Consumer Ampere and Ada report 99 KiB of opt-in shared memory.
    large = smem >= 160 << 10 or (cc >= (9, 0) and not smem)
    medium = large or smem >= 99 << 10
    stages = 3 if large else 2 if medium else 1
    if m < 16:
        return 1, 8 if m == 1 else 16, 4, stages
    if m >= 512 and large:
        return 64, 64, 8, stages
    if m >= 64 and medium:
        return 32, 32, 4, stages
    return 16, 32, 4, stages


if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def _fwht(X, S, Y, K: tl.constexpr, B: tl.constexpr, STAGES: tl.constexpr):
        row = tl.program_id(0)
        off = row * B + tl.arange(0, B)
        z = tl.load(X + off).to(tl.float32) * tl.load(S + (off % K))
        for j in tl.static_range(STAGES):
            pair = tl.reshape(z, (B // (2 << j), 2, 1 << j))
            a, b = tl.split(tl.permute(pair, (0, 2, 1)))
            z = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (B,))
        tl.store(Y + off, z * (B**-0.5))

    @triton.jit
    def _dense_tile(
        W,
        S,
        Bias,
        Table,
        rows,
        col,
        K: tl.constexpr,
        BITS: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        if BITS == 4:
            word = tl.load(W + rows[:, None] * (K // 8) + col[None, :] // 8)
            q = ((word >> ((col[None, :] % 8) * 4).to(tl.uint32)) & 15).to(tl.float32)
            group = rows[:, None] * (K // 64) + col[None, :] // 64
            w = (
                q * tl.load(S + group).to(tl.float32)
                + tl.load(Bias + group).to(tl.float32)
            ).to(tl.bfloat16 if USE_BF16 else tl.float16)
        else:
            if BITS == 6:
                addr = W + rows[:, None] * (K // 4 * 3) + (col[None, :] // 4) * 3
                word = (
                    tl.load(addr).to(tl.int32)
                    | (tl.load(addr + 1).to(tl.int32) << 8)
                    | (tl.load(addr + 2).to(tl.int32) << 16)
                )
                idx = (word >> ((col[None, :] % 4) * 6)) & 63
            else:
                idx = tl.load(W + rows[:, None] * K + col[None, :]).to(tl.int32)
            w = tl.load(Table + idx)
        return w

    @triton.jit
    def _unpack_once(
        W,
        S,
        Bias,
        Table,
        Y,
        K: tl.constexpr,
        BITS: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        rows = tl.program_id(0) * 16 + tl.arange(0, 16)
        col = tl.program_id(1) * 64 + tl.arange(0, 64)
        tile = _dense_tile(W, S, Bias, Table, rows, col, K, BITS, USE_BF16)
        tl.store(Y + rows[:, None] * K + col[None, :], tile.to(Y.dtype.element_ty))

    @triton.jit
    def _verify_lm8(
        X, W, S, Table, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr
    ):
        # A 3-D accumulator changes the reduction tree for byte-wide codes.
        # Keep one decode-shaped accumulator per query and share the weight load.
        rows = tl.program_id(0) * 8 + tl.arange(0, 8)
        accum = ()
        for j in tl.static_range(M):
            accum += (tl.full((8, 64), 0.0, tl.float32),)
        for start in range(0, K, 64):
            col = start + tl.arange(0, 64)
            w = _dense_tile(W, S, None, Table, rows, col, K, 8, False)
            updated = ()
            for j in tl.static_range(M):
                x = tl.load(X + j * K + col)
                updated += (accum[j] + x[None, :].to(tl.float32) * w.to(tl.float32),)
            accum = updated
        scale = tl.load(S + rows).to(tl.float32)
        for j in tl.static_range(M):
            tl.store(Y + j * N + rows, tl.sum(accum[j], 1) * scale)

    @triton.jit
    def _dense(
        X,
        W,
        S,
        Bias,
        Table,
        Y,
        M: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BITS: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        USE_BF16: tl.constexpr,
        USE_DOT: tl.constexpr,
    ):
        tl.static_assert(USE_DOT or BM == 1)
        tok = tl.program_id(0) * BM + tl.arange(0, BM)
        rows = tl.program_id(1) * BN + tl.arange(0, BN)
        if BM == 1:
            acc = tl.full((BN, BK), 0.0, tl.float32)
        elif BM < 16:
            # Reuse the unpacked tile across draft tokens without switching
            # from the decode reduction to a BF16 tensor-core dot product.
            acc = tl.full((BM, BN, BK), 0.0, tl.float32)
        else:
            acc = tl.full((BM, BN), 0.0, tl.float32)
        for start in range(0, K, BK):
            col = start + tl.arange(0, BK)
            w = _dense_tile(W, S, Bias, Table, rows, col, K, BITS, USE_BF16)
            if BM == 1:
                x = tl.load(X + tl.program_id(0) * K + col)
                acc += x[None, :].to(tl.float32) * w.to(tl.float32)
            else:
                x = tl.load(
                    X + tok[:, None] * K + col[None, :],
                    mask=tok[:, None] < M,
                    other=0.0,
                )
                if BM < 16:
                    acc += x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32)
                else:
                    dot_ty = tl.bfloat16 if USE_BF16 else tl.float16
                    acc = tl.dot(x.to(dot_ty), tl.trans(w.to(dot_ty)), acc)
        if BM == 1:
            out = tl.sum(acc, 1)[None, :]
        elif BM < 16:
            out = tl.sum(acc, 2)
        else:
            out = acc
        if BITS != 4:
            out = out * tl.load(S + rows)[None, :].to(tl.float32)
        tl.store(Y + tok[:, None] * N + rows[None, :], out, mask=tok[:, None] < M)

    @triton.jit
    def _project(
        X,
        Ptrs,
        Rates,
        Layout,
        Tables,
        Bits,
        Ids,
        Order,
        Bounds,
        Tiles,
        Ends,
        Y,
        K: tl.constexpr,
        N: tl.constexpr,
        E: tl.constexpr,
        REPEAT: tl.constexpr,
        DOWN: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        USE_BF16: tl.constexpr,
        USE_DOT: tl.constexpr,
    ):
        tl.static_assert(USE_DOT or BM == 1)
        tile = tl.program_id(0)
        rows = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
        lanes = tl.arange(0, BM)
        if BM == 1:
            eid = tl.load(Ids + tile)
            slots = (tile + lanes).to(tl.int64)
            live = lanes == 0
        else:
            eid = tl.load(Tiles + tile)
            if eid >= E:
                return
            pos = tl.load(Bounds + eid) + (tile - tl.load(Ends + eid)) * BM + lanes
            live = pos < tl.load(Bounds + eid + 1)
            slots = tl.load(Order + pos, mask=live, other=0)
        r = tl.load(Rates + eid).to(tl.int32)
        base = tl.load(Ptrs + eid).to(tl.pointer_type(tl.uint8))
        desc = Layout + r * 8 + DOWN * 4
        total_bits = tl.load(desc + 3)
        stride = tl.load(desc + 2).to(tl.int64)
        words = (base + tl.load(desc).to(tl.int64)).to(
            tl.pointer_type(tl.int32)
        ) + rows[:, None] * stride
        scales = (base + tl.load(desc + 1).to(tl.int64)).to(tl.pointer_type(tl.float16))
        if BM == 1:
            acc = tl.full((BM, BN, BK), 0.0, tl.float32)
        else:
            acc = tl.full((BM, BN), 0.0, tl.float32)
        for start in range(0, K, BK):
            col = start + tl.arange(0, BK)
            bit = tl.load(Bits + r * K + col)
            word = bit // 32
            shift = (bit % 32).to(tl.uint32)
            lo = tl.load(words + word[None, :]).to(tl.uint32)
            hi = tl.load(
                words + word[None, :] + 1, mask=word[None, :] + 1 < stride, other=0
            ).to(tl.uint32)
            carry = tl.where(shift[None, :] > 20, hi << ((32 - shift[None, :]) & 31), 0)
            valid = (1 << tl.minimum(12, total_bits - bit)) - 1
            idx = ((lo >> shift[None, :]) | carry).to(tl.int32) & valid[None, :]
            w = tl.load(Tables + r * 4096 + idx)
            x = tl.load(
                X + (slots[:, None] // REPEAT) * K + col[None, :],
                mask=live[:, None],
                other=0.0,
            )
            if BM == 1:
                acc += x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32)
            else:
                dot_ty = tl.bfloat16 if USE_BF16 else tl.float16
                acc = tl.dot(x.to(dot_ty), tl.trans(w.to(dot_ty)), acc)
        if BM == 1:
            out = tl.sum(acc, 2)
        else:
            out = acc
        out = out * tl.load(scales + rows)[None, :].to(tl.float32)
        tl.store(Y + slots[:, None] * N + rows[None, :], out, mask=live[:, None])


def rotate(x, seed=0):
    if not x.is_cuda:
        return codec.rotate(x, seed)
    k = x.size(-1)
    b = codec.block_size(k)
    out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _fwht[(x.numel() // b,)](
        x.contiguous(),
        codec.signs(k, seed, x.device),
        out,
        k,
        b,
        b.bit_length() - 1,
        num_warps=1 if b <= 64 else 4,
    )
    return out


def dense(x, p, table=None):
    n, k = p["shape"]
    # Vision packs also contain trellis and LM4 matrices without a dense kernel.
    bits = {"lm6": 6, "lm8": 8, "q4_g64": 4}.get(p["rate"])
    if not x.is_cuda or not bits or n % 32 or k % 64:
        return F.linear(x, codec.decode_dense_matrix(p, dtype=x.dtype, table=table))
    z = x.contiguous() if bits == 4 else rotate(x, p["seed"])
    m = x.numel() // k
    use_bf16 = x.dtype == torch.bfloat16
    if m >= 64:
        # Decode each weight once across the whole prompt chunk. LM scales
        # apply after accumulation, just as in the fused small-M kernel.
        w = torch.empty((n, k), device=x.device, dtype=x.dtype)
        _unpack_once[(n // 16, k // 64)](
            p["codes"], p["scales"], p.get("biases"), table, w, k, bits, use_bf16
        )
        z = z.reshape(m, k).to(x.dtype)
        if use_bf16:
            try:
                y = torch.mm(z, w.T, out_dtype=torch.float32)
            except TypeError:  # PyTorch before mm(out_dtype=...)
                y = torch.mm(z, w.T).float()
        else:
            y = torch.mm(z, w.T).float()
        if bits != 4:
            y.mul_(p["scales"].float())
        return y.to(x.dtype).view(*x.shape[:-1], n)
    y = x.new_empty((*x.shape[:-1], n))
    use_dot = _device_info(x.device)[0] >= (7, 0)
    bm, bn, warps, stages = _kernel_tile_config(x.device, m)
    if m < 16 or not use_dot:
        bm, bn = 1, 8
    if use_dot and 1 < m <= 8:
        if bits == 8:
            _verify_lm8[(n // 8,)](z, p["codes"], p["scales"], table, y, m, n, k)
            return y
        bm = triton.next_power_of_2(m)
        if bits == 4:
            bn = 4
    _dense[(triton.cdiv(m, bm), n // bn)](
        z,
        p["codes"],
        p["scales"],
        p.get("biases"),
        table,
        y,
        m,
        n,
        k,
        bits,
        bm,
        bn,
        64,
        use_bf16,
        use_dot,
        num_warps=2 if bn == 4 else warps,
        num_stages=stages,
    )
    return y


def groups(ids, experts, block):
    # Static upper bound. Empty tiles exit in the kernel.
    if block == 1:
        return (None,) * 4
    ordered, order = ids.flatten().sort()
    bounds = torch.searchsorted(ordered, torch.arange(experts + 1, device=ids.device))
    ends = F.pad(((bounds.diff() + block - 1) // block).cumsum(0), (1, 0))
    tiles = torch.arange(
        min(ids.numel(), experts + (ids.numel() - 1) // block), device=ids.device
    )
    return order, bounds, torch.searchsorted(ends[1:], tiles, right=True), ends


@lru_cache(None)
def metadata(dim, inter, device):
    desc = []
    for rate in TRELLIS_RATES:
        parts, _ = codec.layout(dim, inter, rate)
        desc.append(
            [
                value
                for j in (0, 2)
                for value in (
                    parts[j][0],
                    parts[j + 1][0],
                    parts[j][3][1],
                    row_bits(dim if j == 0 else inter, rate),
                )
            ]
        )
    return (
        torch.tensor(desc, dtype=torch.int32, device=device),
        {
            k: torch.tensor(
                [codec.offsets(k, r) for r in TRELLIS_RATES],
                device=device,
                dtype=torch.int32,
            )
            for k in (dim, inter)
        },
    )


def moe(x, ids, weights, ptrs, rates, tables, inter):
    """Run the two projections from the same aligned records, including grouped prefill."""
    dim = x.shape[-1]
    layout, bits = metadata(dim, inter, x.device)
    # Verify one route per tile with the decode reduction. At prefill
    # widths, share each unpacked tile across tokens routed to the expert.
    use_dot = _device_info(x.device)[0] >= (7, 0)
    bm, bn, warps, stages = _kernel_tile_config(x.device, len(x))
    if not use_dot:
        # Pascal has no tensor cores. Reuse the single-route FP32 reduction.
        bm, bn = 1, 8
    ids = ids.contiguous()
    group = groups(ids, len(rates), bm)
    blocks = ids.numel() if bm == 1 else group[2].numel()
    for down, n in enumerate((2 * inter, dim)):
        k = x.size(-1)
        z = rotate(x)
        y = x.new_empty((*ids.shape, n))
        _project[(blocks, n // bn)](
            z,
            ptrs,
            rates,
            layout,
            tables,
            bits[k],
            ids,
            *group,
            y,
            k,
            n,
            len(rates),
            1 if down else ids.size(-1),
            down,
            bm,
            bn,
            64,
            x.dtype == torch.bfloat16,
            use_dot,
            num_warps=warps,
            num_stages=stages,
        )
        if not down:
            gate, up = y.chunk(2, -1)
            x = F.gelu(gate, approximate="tanh") * up
    return (y * weights[..., None]).sum(1).to(y.dtype)
