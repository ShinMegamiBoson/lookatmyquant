"""Short, resident Qwen4 projection kernels for Apple Silicon."""
from __future__ import annotations

import mlx.core as mx

from .. import lamq
from ..inkling.fast_kernels import _make_unified_moe_kernel, _moe_row_blocks, _u32

_plan = mx.fast.metal_kernel(
    name="qwen4_verify_plan", input_names=["ids"], output_names=["plan"],
    source="""
        // One SIMD group sees all top-8 choices from up to four tokens.
        // A leader packs up to four original slots in their original order.
        // Both projections use the same leaders, even across different slabs.
        uint lane = thread_index_in_simdgroup;
        uint id = lane < SLOTS ? ids[lane] : 0xffffffffu;
        uint prior = 0, count = 0, packed = 0;
        for (uint i = 0; i < SLOTS; ++i) {
            uint other = simd_shuffle(id, ushort(i));
            if (id == other) {
                if (i < lane) ++prior;
                else if (count < 4) packed |= i << (8 * count++);
            }
        }
        uint leader = (lane < SLOTS && prior % 4 == 0);
        uint index = simd_prefix_exclusive_sum(leader);
        uint n = simd_sum(leader);
        if (!lane) plan[0] = n;
        if (leader) {
            plan[1 + index] = id | (count << 8);
            plan[1 + SLOTS + index] = packed;
        }
    """,
)


def verify_plan(ids):
    return _plan(
        inputs=[ids], template=[("SLOTS", ids.size)],
        grid=(32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1 + 2 * ids.size,)], output_dtypes=[mx.uint32],
    )[0]


def project(side, x, ids, divisor, plan):
    """Tune independent rows per group without reassociating a single dot product."""
    n, m = side.n_cols, side.m_rows
    # Preserve the original 16-lane serial and 8-lane verification reductions.
    # Gate/up has longer rows. Down amortizes the shared lookup table over more rows.
    grouped = plan is not None
    sg, rows = ((8, 2) if n == 2048 else (16, 4)) if grouped else (8, 4)
    lanes = 8 if grouped else 16
    groups = _moe_row_blocks(m, n, sg, rows, lanes)
    kernel = _make_unified_moe_kernel(
        n, side.fids, "grouped" if grouped else "t1", rps=rows, sg=sg, lpr=lanes,
        n_rg=1, stage_rtr=False, per_expert=True,
    )
    meta = _u32(m, divisor, groups, 1 + ids.size) if grouped else _u32(m, ids.size, divisor, groups)
    return kernel(
        inputs=[x.reshape(-1), side.codes, side.scales, side._kern_fid, side.exp_code_off,
                side.exp_scale_off, *side._lut_args, plan if grouped else ids, meta],
        grid=(groups * sg * 32, ids.size, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[(ids.size, m)], output_dtypes=[mx.float32],
    )[0]


_swiglu = mx.fast.metal_kernel(
    name="qwen4_routed_swiglu", input_names=["gu", "signs", "ids"], output_names=["y"],
    header=lamq._ROT_POW2_HEADER,
    source="""
        // Fuse the projection cast and expert-indexed sign gather into the
        // existing SwiGLU + rotation. Keep each BF16 rounding boundary.
        uint row = threadgroup_position_in_grid.x, lane = thread_index_in_simdgroup;
        uint sb = ids[row] * 512;
        float a[16];
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            uint col = lane + 32*j, idx = row * 1024 + col;
            bfloat g = bfloat(gu[idx]);
            const auto z = 1 / (1 + metal::precise::exp(metal::abs(g)));
            bfloat sig = g < 0 ? z : 1 - z;
            bfloat silu = g * sig;
            a[j] = float(silu * bfloat(gu[idx + 512])) * float(signs[sb + col]);
        }
        #pragma unroll
        for (uint h = 1; h < 32; h *= 2) {
            #pragma unroll
            for (uint j = 0; j < 16; ++j) {
                float other = simd_shuffle_xor(a[j], ushort(h));
                a[j] = (lane & h) ? other - a[j] : a[j] + other;
            }
        }
        rot_butterflies(a);
        #pragma unroll
        for (uint j = 0; j < 16; ++j)
            y[row * 512 + lane + 32*j] = half((0.f + a[j]) * rsqrt(512.f));
    """,
)


def routed_swiglu(gu, signs, ids):
    return _swiglu(
        inputs=[gu, signs, ids], grid=(ids.size * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(ids.size, 512)], output_dtypes=[mx.float16],
    )[0]


_rotate_inputs = mx.fast.metal_kernel(
    name="qwen4_project_inputs", input_names=["x", "signs"], output_names=["out"],
    header=lamq._ROT_POW2_HEADER,
    source="""
        // Write [projection, token, column] directly. Each group reads
        // the same token but applies the sign vector for its own matrix.
        uint m = threadgroup_position_in_grid.y, t = threadgroup_position_in_grid.x;
        uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        uint base = simdgroup_index_in_threadgroup * 256 + lane;
        threadgroup float tmp[2048];
        float a[8];
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint i = base + 32*j;
            a[j] = float(x[t*2048+i]) * float(signs[m*2048+i]);
        }
        #pragma unroll
        for (uint h = 1; h < 32; h *= 2) {
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                float other = simd_shuffle_xor(a[j], ushort(h));
                a[j] = (lane & h) ? other - a[j] : a[j] + other;
            }
        }
        rot_butterflies(a);
        for (uint j = 0; j < 8; ++j) tmp[base+32*j] = a[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < 8; ++j) a[j] = tmp[tid+256*j];
        rot_butterflies(a);
        for (uint j = 0; j < 8; ++j)
            out[(m*x_shape[0]+t)*2048+tid+256*j] = half((0.f + a[j]) * rsqrt(2048.f));
    """,
)


def rotate_inputs(x, signs):
    rows, matrices = x.shape[0], signs.shape[0]
    return _rotate_inputs(
        inputs=[x, signs], grid=(rows * 256, matrices, 1), threadgroup=(256, 1, 1),
        output_shapes=[(matrices, rows, 2048)], output_dtypes=[mx.float16],
    )[0]
