"""Direct Metal projections from DeepSeek bundle bytes. No decoded weight buffers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx

from deepseek_v41 import arch
from deepseek_v41 import codecs as codes


@lru_cache(None)
def _paley_kernel():
    # On g17s even a float32 MLX matmul can round the Paley operand to
    # reduced precision. Keep the small signed products in FP32 registers.
    return mx.fast.metal_kernel(
        name="ds_paley",
        input_names=["x", "paley", "sign_scale"],
        output_names=["z"],
        source="""
        uint i = thread_position_in_grid.x;
        uint base = (i / P) * P;
        uint col = base % K;
        uint row = (i % P) * P;
        float sum = 0;
        for (uint j=0; j<P; j++)
            sum += float(x[base+j]) * sign_scale[col+j] * paley[row+j];
        z[i] = sum;
        """,
    )


@mx.compile
def rotate_activations_mlx(x, paley, sign_scale):
    """Transpose of inverse_rows. Only the Sylvester factor is symmetric."""
    n = x.shape[-1]
    p = 1 if n.bit_count() == 1 else paley.shape[0]
    h, rem = divmod(n, p)
    if (
        rem
        or h.bit_count() != 1
        or (p > 1 and paley.shape != (p, p))
        or sign_scale.size != n
    ):
        raise ValueError("invalid Sylvester-Paley factors")
    if p == 1:
        return mx.hadamard_transform(x.astype(mx.float32) * sign_scale, scale=1.0)
    z = _paley_kernel()(
        inputs=[x, paley, sign_scale],
        template=[("P", p), ("K", n)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(x.size // n, h, p)],
        output_dtypes=[mx.float32],
    )[0]
    # MLX's Metal butterfly works on the last axis. The stored sign_scale
    # already includes 1/sqrt(n), including for non-power-of-two widths.
    z = mx.hadamard_transform(z.swapaxes(1, 2), scale=1.0)
    return z.swapaxes(1, 2).reshape(x.shape)


def _rotate(x, tables, seed):
    return rotate_activations_mlx(
        x, *(tables[k] for k in codes.rotation_keys(x.shape[-1], seed))
    )


@mx.compile
def quantize_fp8(x):
    """Group-32 activation rounding used before stock projections."""
    z = x.astype(mx.float32).reshape(-1, 32)
    peak = mx.maximum(mx.max(mx.abs(z), -1, True), 1.0e-4)
    exponent = mx.ceil(mx.log2(peak / 448)).astype(mx.int32)
    scale = ((exponent + 127) << 23).view(mx.float32)
    q = mx.from_fp8(mx.to_fp8(mx.clip(z / scale, -448, 448)), mx.float32)
    return (q * scale).reshape(x.shape).astype(x.dtype)


@lru_cache(None)
def _stock_lut(rate):
    if rate == "fp8":
        return mx.from_fp8(mx.arange(256).astype(mx.uint8), mx.float16)
    return mx.array(arch.FP4, dtype=mx.float16)


def _lut(rate, tables):
    if rate in ("mxfp4", "fp8"):
        return _stock_lut(rate)
    return tables[rate].astype(mx.float16)


def _row_bytes(k, rate):
    if rate.startswith("rtr"):
        return 4 * ((k * int(2 * codes.RATES[rate]) + 63) // 64)
    return {"lm6": k * 3 // 4, "lm8": k, "fp8": k, "mxfp4": k // 2}[rate]


def _entries(rate):
    if rate.startswith("rtr"):
        return 2048 if rate == "rtr0p5" else 4096
    return {"lm6": 64, "lm8": 256, "fp8": 256, "mxfp4": 16}[rate]


# Decode eight consecutive columns per lane. Align the next 32 stream bits
# at the MSB of lo. hi holds the preceding state, zero at the row boundary.
# A fractional format alternates floor(rate), ceil(rate) within each pair.
def _rtr_unpack(rate):
    r2 = int(2 * codes.RATES[rate])
    body = f"""
        uint bit = (col >> 1) * {r2}u;
        uint j = bit >> 5, off = bit & 31u;
        auto words = reinterpret_cast<const device uint*>(row_data);
        uint lo = words[j], hi = j ? words[j-1] : 0u;
        if (off) {{
            hi = (hi << off) | (lo >> (32u-off));
            uint tail = off + {4 * r2}u > 32u ? words[j+1] : 0u;
            lo = (lo << off) | (tail >> (32u-off));
        }}
    """
    vals = []
    for i in range(8):
        end = i // 2 + 1 if r2 == 1 else (i + 1) * r2 // 2
        bits = 10 if r2 == 1 else 12
        v = f"(lo >> {32 - end}u)"
        if end < bits:
            v = f"({v} | (hi << {end}u))"
        idx = f"({v} & {(1 << bits) - 1}u)"
        if r2 == 1:
            idx = f"({idx} * 2u + {i % 2}u)"
        vals.append(f"lut[{idx}]")
    return body, vals


def _unpack(rate):
    if rate.startswith("rtr"):
        return _rtr_unpack(rate)
    if rate == "lm6":
        # Two little-endian triples, read as three aligned halfwords.
        return (
            """
            auto trip = reinterpret_cast<const device ushort*>(row_data + col/4*3);
            uint a0 = uint(trip[0]) | (uint(trip[1]) << 16);
            uint a1 = (uint(trip[1]) >> 8) | (uint(trip[2]) << 8);
        """,
            [f"lut[(a{i // 4} >> {i % 4 * 6}) & 63u]" for i in range(8)],
        )
    if rate == "mxfp4":
        return (
            """
            uint packed4 = *reinterpret_cast<const device uint*>(row_data + col/2);
        """,
            [f"lut[(packed4 >> {4 * i}) & 15u]" for i in range(8)],
        )
    return "", [f"lut[row_data[col + {i}]]" for i in range(8)]


def _dot_header(rate):
    body, values = _unpack(rate)
    return f"""
    inline float dot_{rate}(const device uchar* row_data, uint col,
                            const threadgroup half* lut, float4 a, float4 b) {{
        {body}
        return dot(a, float4({", ".join(values[:4])}))
             + dot(b, float4({", ".join(values[4:])}));
    }}
    """


_SCALE_HEADER = """
inline float decode_scale(uchar v) {
    return v == 255 ? NAN : as_type<float>(v ? uint(v) << 23 : 0x00400000u);
}
inline float decode_scale(char v) { return decode_scale(uchar(v)); }
template <typename T> inline float decode_scale(T v) { return float(v); }
"""


class _Format(NamedTuple):
    rate: str
    stride: int = 0  # zero means separate dense data and scale buffers
    offsets: tuple = ()
    records: int = 0  # nonzero for separately bound, unmodified LRU records


@dataclass(frozen=True)
class PackedBank:
    """Resident [experts, stride] slab or device records with route-local slots."""

    data: mx.array | tuple
    dim: int
    inter: int
    rate: str
    tables: dict
    seed: int = 0
    slots: mx.array | None = None

    def projection(self, gate):
        offset, offsets = 0, []
        for _, _, size, scale_size in codes.expert_layout(
            self.dim, self.inter, self.rate
        ):
            offsets.append((offset, offset + size))
            offset += size + scale_size
        offsets = (offsets[0], offsets[2]) if gate else (offsets[1],)
        if self.slots is None:
            if self.data.ndim != 2 or self.data.shape[1] != offset:
                raise ValueError("invalid resident expert stride")
            return _Format(self.rate, offset, offsets), [self.data]
        if not self.data or any(v.nbytes != offset for v in self.data):
            raise ValueError("invalid streamed expert record")
        return _Format(self.rate, offset, offsets, len(self.data)), [
            self.slots,
            *self.data,
        ]


def _part_source(fmt, k, paired, suffix):
    """Bind row pointers once, outside the hot loop. One SIMD group owns a row."""
    rate = fmt.rate
    names = ["x" + suffix, "book" + suffix]
    stock = rate in ("fp8", "mxfp4")
    row_bytes, entries = _row_bytes(k, rate), _entries(rate)
    scalar = rate == "fp8" and k % 8 != 0
    bindings = []
    if fmt.stride:
        if fmt.records:
            names.append("slots" + suffix)
            records = [f"rec{j}{suffix}" for j in range(fmt.records)]
            names.extend(records)
            ptr = records[-1]
            for j in reversed(range(fmt.records - 1)):
                ptr = f"(slots{suffix}[route] == {j} ? {records[j]} : {ptr})"
        else:
            names.append("slab" + suffix)
            # A stock production layer exceeds 4 GiB.
            ptr = f"slab{suffix} + size_t(ids[route]) * {fmt.stride}ul"
        bindings.append(f"const device uchar* record = {ptr};")
    loops, sums = [], []
    for j in range(2 if paired else 1):
        if fmt.stride:
            w, s = fmt.offsets[j]
            raw = f"(record + {w}u)"
            scales = f"(record + {s}u)"
            if not stock:
                scales = f"reinterpret_cast<const device half*>({scales})"
        else:
            raw, scales = f"data{j}{suffix}", f"scales{j}{suffix}"
            names.extend([raw, scales])
            raw = f"reinterpret_cast<const device uchar*>({raw})"
        bindings.append(f"auto w{j} = {raw} + row * {row_bytes}u;")
        val = f"dot_{rate}(w{j}, col, lut{suffix}, a, b)"
        if scalar:
            val = f"v[col] * float(lut{suffix}[w{j}[col]])"
        if stock:
            sr = "row/32" if rate == "fp8" else "row"
            scale = f"decode_scale({scales}[({sr}) * {(k + 31) // 32}u + col/32])"
            val += " * " + scale
        loops.append(f"acc[{j}] += {val};")
        result = f"simd_sum(acc[{j}])"
        if not stock:
            result += f" * float({scales}[row])"
        sums.append(f"result[{j}] += {result};")
    active = "enabled" if suffix == "R" else "true"
    stage = f"""
        threadgroup half lut{suffix}[{entries}];
        if ({active}) {{
            for (uint j=tid; j<{entries}u; j+=NT)
                lut{suffix}[j] = book{suffix}[j];
        }}
    """
    loads = (
        ""
        if scalar
        else """
        float4 a = *reinterpret_cast<const device float4*>(v + col);
        float4 b = *reinterpret_cast<const device float4*>(v + col + 4);
    """
    )
    step = 1 if scalar else 8
    compute = f"""
        if ({active}) {{
            {" ".join(bindings)}
            auto v = x{suffix} + input_row * {k}u;
            float2 acc = 0.0f;
            for (uint col=lane*{step}; col<{k}u; col+={32 * step}) {{
                {loads}
                {" ".join(loops)}
            }}
            {" ".join(sums)}
        }}
    """
    return names, stage, compute


# Sixteen 32-lane SIMD groups amortize the 8 KiB table across 16 rows.
# Doubling the group again gave no consistent win on the M5 Max.
_SIMDS = 16


@lru_cache(None)
def _projection_kernel(formats, k, rows, topk, paired, limit, simds):
    routed = bool(formats[0].stride)
    names = ["ids"] if routed else []
    if routed and paired:
        names.append("weights")
    if len(formats) > 1:
        names.append("flags")
    stages, loops = [], []
    for fmt, suffix in zip(formats, ("B", "R")):
        args, stage, loop = _part_source(fmt, k, paired, suffix)
        names.extend(args)
        stages.append(stage)
        loops.append(loop)
    finish = "out[route * ROWS + row] = T(result.x);"
    if paired:
        clamp = ""
        if limit > 0:
            clamp = f"""
                gate = min(gate, {float(limit)}f);
                up = clamp(up, -{float(limit)}f, {float(limit)}f);
            """
        finish = f"""
            float gate = float(T(result.x)), up = float(T(result.y));
            {clamp}
            float y = (gate / (1.0f + exp(-gate))) * up;
            out[route * ROWS + row] = T(y {"* weights[route]" if routed else ""});
        """
    source = f"""
        constexpr uint NT = {simds * 32}, ROWS = {rows};
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31;
        uint route = threadgroup_position_in_grid.y;
        uint input_row = route / {topk}u;
        uint row = threadgroup_position_in_grid.x * {simds}u + tid / 32;
        {"bool enabled = flags[route];" if len(formats) > 1 else ""}
        {"".join(stages)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row >= ROWS) return;
        {"row += (route % GROUPS) * ROWS;" if not routed else ""}
        float2 result = 0.0f;
        {"".join(loops)}
        if (lane == 0) {{
            {"row %= ROWS;" if not routed else ""}
            {finish}
        }}
    """
    rates = list(dict.fromkeys(f.rate for f in formats))
    return mx.fast.metal_kernel(
        name="ds_dot_" + "_".join(rates),
        input_names=names,
        output_names=["out"],
        header=_SCALE_HEADER + "".join(map(_dot_header, rates)),
        source=source,
    )


def _project(
    parts,
    rows,
    dtype,
    *,
    groups=1,
    ids=None,
    weights=None,
    flags=None,
    paired=False,
    limit=0.0,
):
    x = parts[0][1]
    k = x.shape[-1]
    if (k % 8 and parts[0][0].rate != "fp8") or rows % groups:
        raise ValueError("expected eight-column packs and equal output groups")
    topk = ids.shape[-1] if ids is not None and paired else 1
    routes = x.size // k * topk
    rows //= groups
    formats = tuple(p[0] for p in parts)
    inputs = [] if ids is None else [ids]
    if weights is not None:
        inputs.append(weights)
    if len(parts) > 1:
        if flags is None or flags.shape != ids.shape:
            raise ValueError("residual experts require one flag per route")
        inputs.append(flags)
    for fmt, activation, tables, data in parts:
        lut = _lut(fmt.rate, tables)
        if lut.size != _entries(fmt.rate):
            raise ValueError(f"invalid {fmt.rate} lookup table")
        inputs.extend([activation.astype(mx.float32), lut, *data])
    kernel = _projection_kernel(formats, k, rows, topk, paired, limit, _SIMDS)
    return kernel(
        inputs=inputs,
        template=[("T", dtype), ("GROUPS", groups)],
        grid=(((rows + _SIMDS - 1) // _SIMDS) * _SIMDS * 32, routes, 1),
        threadgroup=(_SIMDS * 32, 1, 1),
        output_shapes=[(routes, rows)],
        output_dtypes=[dtype],
    )[0]


def _dense(x, data, scales, rate, tables, seed, groups, up=None, limit=0.0):
    n, k = data.shape[0], x.shape[-1]
    count = n
    if rate == "fp8":
        count = ((n + 31) // 32) * ((k + 31) // 32)
    elif rate == "mxfp4":
        count = n * (k // 32)
    if data.nbytes != n * _row_bytes(k, rate) or scales.size != count:
        raise ValueError(f"invalid {rate} projection layout for {(n, k)}")
    if up is not None and (up[0].nbytes != data.nbytes or up[1].size != scales.size):
        raise ValueError("gate and up projections must have the same layout")
    if rate not in ("fp8", "mxfp4"):
        x_rot = _rotate(x, tables, seed)
    else:
        x_rot = x
    buffers = [data, scales]
    if up is not None:
        buffers.extend(up)
    y = _project(
        [(_Format(rate), x_rot, tables, buffers)],
        n,
        mx.float32 if groups > 1 else x.dtype,
        groups=groups,
        paired=up is not None,
        limit=limit,
    )
    return y.reshape(*x.shape[:-1], n // groups)


def metal_rtr_gemv(x, data, scales, rate, tables, seed=0):
    return _dense(x, data, scales, rate, tables, seed, 1)


def metal_lm_gemv(x, data, scales, rate, tables, seed=0):
    return _dense(x, data, scales, rate, tables, seed, 1)


def metal_rtr_grouped(x, data, scales, rate, tables, seed=0):
    return _dense(x, data, scales, rate, tables, seed, x.shape[-2])


def metal_fp8_linear(x, data, scales, *, quantize_input=False, groups=1):
    if quantize_input:
        x = quantize_fp8(x)
    rate = "fp8" if data.shape[-1] == x.shape[-1] else "mxfp4"
    return _dense(x, data, scales, rate, None, 0, groups)


def metal_gate_up(x, gate, up, rate, tables, limit):
    if rate in ("fp8", "mxfp4"):
        x = quantize_fp8(x)
    return _dense(x, *gate, rate, tables, 0, 1, up, limit)


def _expert_project(x, banks, ids, weights=None, flags=None, limit=0.0):
    gate = weights is not None
    parts = []
    for bank in banks:
        fmt, buffers = bank.projection(gate)
        v = (
            quantize_fp8(x)
            if bank.rate == "mxfp4"
            else _rotate(x, bank.tables, bank.seed)
        )
        parts.append((fmt, v, bank.tables, buffers))
    rows = banks[0].inter if gate else banks[0].dim
    return _project(
        parts,
        rows,
        x.dtype,
        ids=ids,
        weights=weights,
        flags=flags,
        paired=gate,
        limit=limit,
    )


def metal_rtr_moe_forward(x, base, residual, ids, weights, flags=None, limit=10.0):
    if ids.shape != weights.shape or ids.size != x.size // base.dim * ids.shape[-1]:
        raise ValueError("invalid route dimensions")
    if x.shape[-1] != base.dim or (
        residual and (residual.dim, residual.inter) != (base.dim, base.inter)
    ):
        raise ValueError("incompatible expert dimensions")
    banks = (base,) if residual is None else (base, residual)
    h = _expert_project(x, banks, ids, weights, flags, limit)
    y = _expert_project(h, banks, ids, flags=flags)
    return y.reshape(*ids.shape, base.dim).astype(mx.float32).sum(axis=-2)


def metal_mxfp4_moe_forward(x, bank, ids, weights, limit=10.0):
    return metal_rtr_moe_forward(x, bank, None, ids, weights, limit=limit)


@lru_cache(None)
def _rope_kernel(eps):
    norm = ""
    if eps is not None:
        norm = f"""
            threadgroup float partial[32];
            float sq = 0.0f;
            for (uint j=tid; j<K; j+=NT) {{
                float a = float(x[start+j]);
                sq += a * a;
            }}
            float subtotal = simd_sum(sq);
            if ((tid & 31) == 0) partial[tid >> 5] = subtotal;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float total = simd_sum((tid & 31) < NT/32 ? partial[tid & 31] : 0.0f);
            float inv = rsqrt(total / float(K) + {float(eps)}f);
        """
    return mx.fast.metal_kernel(
        name="ds_rope" if eps is None else "ds_norm_rope",
        input_names=["x", "angles"] + (["w"] if norm else []),
        output_names=["out"],
        source=f"""
            uint tid = thread_position_in_threadgroup.x;
            uint r = threadgroup_position_in_grid.x;
            uint start = r*K;
            {norm}
            for (uint j=tid*2; j<K; j+=2*NT) {{
                uint i = start + j;
                float a = float(x[i]), b = float(x[i+1]);
                {"a = float(T(a * inv * w[j])); b = float(T(b * inv * w[j+1]));" if norm else ""}
                if (j >= K-RD) {{
                    uint index = ((r / HEADS) % LEN) * RD + j - (K-RD);
                    float c = angles[index], s = angles[index+1] * (INV ? -1.f : 1.f);
                    float u = a*c - b*s;
                    b = a*s + b*c;
                    a = u;
                }}
                out[i] = T(a);
                out[i+1] = T(b);
            }}
        """,
    )


def metal_rope(x, angles, *, inverse=False, weight=None, eps=None):
    """Angles are [length, rotary_dim / 2, 2], ordered cosine then sine."""
    k, rd = x.shape[-1], angles.shape[-2] * 2
    nt = min(256, ((k + 63) // 64) * 32)
    return _rope_kernel(eps)(
        inputs=[x, angles] + ([] if weight is None else [weight]),
        template=[
            ("K", k),
            ("RD", rd),
            ("T", x.dtype),
            ("NT", nt),
            ("HEADS", x.shape[2] if x.ndim == 4 else 1),
            ("LEN", x.shape[1]),
            ("INV", inverse),
        ],
        grid=(x.size // k * nt, 1, 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@lru_cache(None)
def _dot_kernel():
    return mx.fast.metal_kernel(
        name="ds_float_dot",
        input_names=["a", "b"],
        output_names=["out"],
        ensure_row_contiguous=False,
        source="""
            uint i = thread_position_in_grid.x / 32;
            uint lane = thread_position_in_grid.x & 31;
            uint batch = i / (M*N);
            size_t ai = (i/N % M) * a_strides[D-2];
            size_t bi = (i % N) * b_strides[D-2];
            for (int j=D-3; j>=0; --j) {
                uint at = batch % a_shape[j];
                ai += at * a_strides[j];
                bi += at * b_strides[j];
                batch /= a_shape[j];
            }
            // Follow the reference's outermost pairs first. Cap register
            // usage at one 32x32 tile per SIMD group on wider reductions.
            float y = 0.0f;
            for (uint base=lane; base<K/NV; base+=32) {
                float partial[NV];
                #pragma clang loop unroll(full)
                for (uint t=0; t<NV; ++t) {
                    uint j = base + t*(K/NV);
                    partial[t] = float(a[ai + j*a_strides[D-1]]) *
                                 float(b[bi + j*b_strides[D-1]]);
                }
                #pragma clang loop unroll(full)
                for (uint step=NV/2; step>0; step/=2) {
                    #pragma clang loop unroll(full)
                    for (uint t=0; t<step; ++t) partial[t] += partial[t+step];
                }
                y += partial[0];
            }
            for (uint step=16; step>0; step/=2)
                y += simd_shuffle_xor(y, step);
            if (!lane) out[i] = y;
        """,
    )


def metal_dot(a, b):
    """FP32 A @ B.T, including broadcast keys and transposed sparse values.

    The native batched matmul can silently round float32 inputs on g17s.
    Small score differences then cross FP8 bins or flip top-k routing.
    """
    m, k = a.shape[-2:]
    n = b.shape[-2]
    batch = mx.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    shape = (*batch, m, n)
    a = mx.broadcast_to(a, (*batch, m, k))
    b = mx.broadcast_to(b, (*batch, n, k))
    # Pair the entire width whenever it fits the registers of one SIMD group.
    nv = max(1, min(32, (k & -k) // 32))
    return _dot_kernel()(
        inputs=[a, b],
        template=[("K", k), ("M", m), ("N", n), ("D", len(shape)), ("NV", nv)],
        grid=(a.size // k * n * 32, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )[0]


@lru_cache(None)
def _sinkhorn_kernel(iters, eps):
    # The production mixing matrix is only 4x4. Keep all 20 alternating
    # normalizations in the same SIMD group instead of dispatching reductions.
    return mx.fast.metal_kernel(
        name="ds_sinkhorn4",
        input_names=["mix", "scale", "bias"],
        output_names=["pre", "post", "comb"],
        source=f"""
            uint r = thread_position_in_grid.x >> 5;
            uint lane = thread_position_in_grid.x & 31;
            uint i = lane & 15;
            float v = mix[r*24+8+i] * scale[2] + bias[8+i];
            float m = max(v, simd_shuffle_xor(v, 2));
            m = max(m, simd_shuffle_xor(m, 1));
            v = exp(v - m);
            constexpr float eps = {float(eps)}f;
            for (uint step=0; step<{iters}; step++) {{
                float row = v + simd_shuffle_xor(v, 2);
                row += simd_shuffle_xor(row, 1);
                v = step ? v/(row+eps) : v/row+eps;
                float col = v + simd_shuffle_xor(v, 8);
                col += simd_shuffle_xor(col, 4);
                v /= col + eps;
            }}
            if (lane < 16) comb[r*16+lane] = v;
            if (lane < 4) {{
                float a = mix[r*24+lane] * scale[0] + bias[lane];
                float b = mix[r*24+4+lane] * scale[1] + bias[4+lane];
                pre[r*4+lane] = 1.0f/(1.0f+exp(-a)) + eps;
                post[r*4+lane] = 2.0f/(1.0f+exp(-b));
            }}
        """,
    )


def metal_sinkhorn4(mix, scale, bias, iters, eps):
    shape = (*mix.shape[:-1], 4)
    return _sinkhorn_kernel(iters, eps)(
        inputs=[mix, scale, bias],
        grid=(mix.size // 24 * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[shape, shape, (*shape, 4)],
        output_dtypes=[mx.float32] * 3,
    )
