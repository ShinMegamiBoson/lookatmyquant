"""Metal kernels for the little-endian Nano bundles. All reductions use FP32."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx
import numpy as np

from . import MIXED_RATES
from . import PERIODS as _PERIODS

_FP4 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


@lru_cache(None)
def _paley(n):
    if n.bit_count() == 1:
        return None
    for a in reversed(range(n.bit_length())):
        p, rem = divmod(n, 1 << a)
        q = p - 1
        if rem or q % 4 != 3 or any(q % d == 0 for d in range(2, math.isqrt(q) + 1)):
            continue
        residues = np.arange(1, q) ** 2 % q
        chi = -np.ones(q, np.float32)
        chi[residues] = 1
        chi[0] = 1
        b = np.ones((p, p), np.float32)
        b[1:, 0] = -1
        b[1:, 1:] = chi[(np.arange(q)[None, :] - np.arange(q)[:, None]) % q]
        return mx.array(b)
    raise ValueError(f"unsupported Hadamard order {n}")


@lru_cache(1024)
def _signs(n, seed):
    # The packer draws a double from the low 53 bits of two MT19937 words.
    # Its comparison with 0.5 thus tests bit 20 of the first word.
    rng = np.random.RandomState(seed & 0xFFFFFFFF)
    words = rng.randint(0, 1 << 32, (n, 2), dtype=np.uint32)
    return mx.array(np.where(words[:, 0] & (1 << 20), 1.0, -1.0), mx.float32)


@lru_cache(None)
def _paley_kernel(*, factory=None):
    return (factory or mx.fast.metal_kernel)(
        name="nano_paley",
        input_names=["x", "b"],
        output_names=["y"],
        source="""
        uint i = thread_position_in_grid.x;
        uint base = i - i%P;
        float sum = 0;
        for (uint j=0; j<P; ++j) sum += x[base+j] * b[(i%P)*P+j];
        y[i] = sum;
        """,
    )


@lru_cache(None)
def _rotate12_kernel(*, factory=None):
    # 64 to 512 lanes handle all 12 Paley columns together. The first five
    # Sylvester levels stay in registers and only the last levels use SRAM.
    return (factory or mx.fast.metal_kernel)(
        name="nano_rotate12",
        input_names=["x", "signs", "paley"],
        output_names=["out"],
        source="""
        uint row=threadgroup_position_in_grid.x;
        uint tid=thread_position_in_threadgroup.x;
        uint start=row*H*12+tid*12;
        float val[12];
        #pragma unroll
        for (uint j=0;j<12;j++) val[j]=float(x[start+j])*signs[tid*12+j];
        #pragma unroll
        for (uint step=1;step<32;step*=2) {
            #pragma unroll
            for (uint j=0;j<12;j++) {
                float other=simd_shuffle_xor(val[j],ushort(step));
                val[j]=other+((tid&step)?-val[j]:val[j]);
            }
        }
        threadgroup float buf[12][H];
        #pragma unroll
        for (uint step=32;step<H;step*=2) {
            for(uint j=0;j<12;j++) buf[j][tid]=val[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=0;j<12;j++) val[j]=buf[j][tid^step]+((tid&step)?-val[j]:val[j]);
            if(step*2<H) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for(uint j=0;j<12;j++) val[j]*=rsqrt(float(12*H));
        #pragma unroll
        for (uint i=0;i<12;i++) {
            float dot=0;
            #pragma unroll
            for(uint j=0;j<12;j++) dot+=paley[12*i+j]*val[j];
            out[start+i]=dot;
        }
        """,
    )


def rotate(x, seed=0, block=0, *, inverse=False):
    """Sylvester times Paley, with full-width signs even for vision blocks."""
    n = x.shape[-1]
    size = block or n
    if n % size:
        raise ValueError("incomplete rotation block")
    signs = _signs(n, seed)
    b = _paley(size)
    if (
        not inverse
        and not block
        and b is not None
        and b.shape[0] == 12
        and 768 <= n <= 6144
    ):
        h = n // 12
        return _rotate12_kernel()(
            inputs=[x, signs, b],
            template=[("H", h)],
            grid=(x.size // 12, 1, 1),
            threadgroup=(h, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
        )[0]
    z = x.astype(mx.float32)
    if not inverse:
        z = z * signs
    scale = 1 / math.sqrt(size)
    if b is None:
        z = mx.hadamard_transform(z.reshape(-1, size), scale=scale).reshape(x.shape)
    else:
        p = b.shape[0]
        z = z.reshape(-1, size // p, p).swapaxes(1, 2)
        z = mx.hadamard_transform(z, scale=scale).swapaxes(1, 2)
        z = _paley_kernel()(
            inputs=[z, b.T if inverse else b],
            template=[("P", p)],
            grid=(z.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float32],
        )[0]
    return z * signs if inverse else z


def pack_fp8(x, block):
    """E4M3FN codes and one upward-rounded power of two per group."""
    z = x.astype(mx.float32).reshape(*x.shape[:-1], -1, block)
    peak = mx.max(mx.abs(z), -1) / 448
    s = ((peak.view(mx.uint32) + 0x7FFFFF) & 0x7F800000).view(mx.float32)
    s = mx.where(s == 0, 1.0, s)
    return mx.to_fp8(mx.clip(z / s[..., None], -448, 448)).reshape(x.shape), s


def fp8_round(x, block=32):
    data, s = pack_fp8(x, block)
    z = mx.from_fp8(data, mx.float32).reshape(*s.shape, block)
    return (z * s[..., None]).reshape(x.shape).astype(x.dtype)


def _row_bytes(rate, n):
    if rate in _PERIODS:
        period = _PERIODS[rate]
        return 4 * ((n // len(period) * sum(period) + 31) // 32)
    return n * {"lm4": 4, "lm6": 6, "lm8": 8, "mxfp4": 4}[rate] // 8


def _matrix_bytes(rate, rows, n):
    return rows * (_row_bytes(rate, n) + (n // 32 if rate == "mxfp4" else 2))


def expert_bytes(dim, inter, rate):
    return _matrix_bytes(rate, inter, dim) + _matrix_bytes(rate, dim, inter)


def _unpack(rate, n):
    """Generate eight lookup indices per lane from consecutive packed columns."""
    if rate in _PERIODS:
        period = _PERIODS[rate]
        ends = list(accumulate(period * (8 // len(period))))
        total = n // 8 * ends[-1]
        words = (total + 31) // 32
        # An eight-symbol window at <=2.75 bpw fits into one aligned
        # register, including the initial state. Higher rates need a carry.
        body = f"""
            auto w = reinterpret_cast<const device uint*>(row_data);
            uint bit = {total - ends[-1]}u - (col / 8u) * {ends[-1]}u;
            uint j = bit >> 5, off = bit & 31u;
            uint lo = w[j], hi = j+1u < {words}u ? w[j+1] : 0u;
            uint bits = (lo >> off) | (off ? hi << (32u-off) : 0u);
        """
        if total % 32:
            body += f"if (!col) bits &= {(1 << ends[-1]) - 1}u;\n"
        if ends[-1] + 12 - ends[0] > 32:
            body += "uint carry = hi >> off;"
            if rate == "rtr3p5":
                body += f"if (off==28 && j+2u < {words}u) carry |= w[j+2]<<4;"
        indices = []
        for end in ends:
            shift = ends[-1] - end
            idx = f"(bits >> {shift}u)"
            if shift + 12 > 32:
                idx = f"({idx} | (carry << {32 - shift}u))"
            indices.append(f"{idx} & 4095u")
        return body, indices
    if rate == "lm6":
        return (
            """
            auto v = reinterpret_cast<const device ushort*>(row_data + col/4*3);
            uint a0 = uint(v[0]) | (uint(v[1])<<16);
            uint a1 = (uint(v[1])>>8) | (uint(v[2])<<8);
        """,
            [f"(a{i // 4} >> {6 * (i % 4)}) & 63u" for i in range(8)],
        )
    if rate == "lm8":
        return "", [f"row_data[col+{i}]" for i in range(8)]
    return (
        """
        uint codes4 = *reinterpret_cast<const device uint*>(row_data + col/2);
    """,
        [f"(codes4 >> {i * 4}) & 15u" for i in range(8)],
    )


def _bindings(count, offset, rows, n, rate):
    if not count:
        return (
            ["data", "scales"],
            """
            auto raw = reinterpret_cast<const device uchar*>(data);
            auto scale = scales;
        """,
        )
    # Each active record is a view of one resident slab or a directly filled
    # arena buffer. Binding pointers avoids a packed gather in both cases.
    if count < 0:
        # A resident bank has fixed-stride records. The shared streaming
        # slab mixes rates, so its route table already holds word offsets.
        names = ["bank", "ids"]
        stride = 1 if count == -2 else expert_bytes(n, rows, rate) // 4
        ptr = f"(bank + size_t(ids[route]) * {stride}ul)"
    else:
        names = [f"rec{i}" for i in range(count)]
        ptr = names[-1]
        for j in reversed(range(count - 1)):
            ptr = f"(route == {j} ? {names[j]} : {ptr})"
    scale_type = "uchar" if rate == "mxfp4" else "half"
    return (
        names,
        f"""
        auto raw = reinterpret_cast<const device uchar*>({ptr}) + {offset}u;
        auto scale = reinterpret_cast<const device {scale_type}*>(raw + {rows * _row_bytes(rate, n)}u);
    """,
    )


def _fits_simd(rate, n):
    return rate != "mxfp4" and n.bit_count() == 1 and n <= 32 * 8


def _register_rotation(decode, vals, n):
    """Invert the row in one SIMD group before the sensitive BF16 -> FP8 boundary.

    For 768 inputs each lane owns two 12-column Paley rows. The first
    Sylvester stage stays local and the next five use lane shuffles.
    """
    p = 1 if n.bit_count() == 1 else _paley(n).shape[0]
    step = max(8, n // 32)
    body = f"""
        float a[{step}];
        #pragma unroll
        for (uint u=0; u<{step}; u+=8) {{
            uint basecol = col+u;
            {{
                uint col = basecol;
                {decode}
                {" ".join(f"a[u+{i}] = float({v});" for i, v in enumerate(vals))}
            }}
        }}
        #pragma unroll
        for (uint step={p}; step<{step}; step*=2) {{
            #pragma unroll
            for (uint j=0; j<{step}; ++j) if (!((j/{p})&(step/{p}))) {{
                float t = a[j];
                a[j] += a[j+step];
                a[j+step] = t-a[j+step];
            }}
        }}
        #pragma unroll
        for (uint step=1; step<N/{step}; step*=2) {{
            #pragma unroll
            for (uint j=0; j<{step}; ++j) {{
                float other = simd_shuffle_xor(a[j],ushort(step));
                a[j] = other + (lane&step ? -a[j] : a[j]);
            }}
        }}
        float gain = float(scale[row])*rsqrt(float(N));
    """
    if p > 1:
        b = np.asarray(_paley(n))
        body += f"float rotated[{step}];"
        for j in range(step):
            i = j // p * p
            signed = "".join(
                ("+" if b[r, j % p] > 0 else "-") + f"a[{i + r}]" for r in range(p)
            )
            body += f"rotated[{j}] = {signed};\n"
    name = "rotated" if p > 1 else "a"
    return body, [f"float(T({name}[{i}]*gain))" for i in range(step)], step


def paired_table(rate, table):
    """Two adjacent trellis values share an overlapping 12-bit history."""
    # Two-bit pairs fit in 64 KiB. Three-bit suffixes double the table
    # and cost more cache misses on M5 than the saved scalar lookups.
    if rate != "rtr2":
        return None
    k = _PERIODS[rate][-1]
    states = mx.arange(1 << (12 + k))
    return mx.stack([table[states >> k], table[states & 4095]], axis=-1)


def _pairs(rate, body):
    # The earlier index is the later window extended by k previous bits.
    # W2 benefits from half2 loads. The expanded table hurts W1 locality
    # while that projection holds the inverse transform in registers.
    period = _PERIODS[rate]
    pair_bits = sum((period * 2)[:2])
    width = 12 + period[-1]
    vals = []
    for i in range(4):
        shift = (3 - i) * pair_bits
        idx = f"(bits>>{shift})"
        if shift + width > 32:
            idx = f"({idx}|(carry<<{32 - shift}))"
        body += f"auto pair{i}=reinterpret_cast<const device half2*>(book)[{idx}&{(1 << width) - 1}u];\n"
        vals.extend((f"pair{i}.x", f"pair{i}.y"))
    return body, vals


@lru_cache(None)
def mixed_shifts():
    shifts = []
    for rate in MIXED_RATES:
        period = _PERIODS[rate]
        ends = list(accumulate(period * (8 // len(period))))
        shifts.append([ends[-1] - end for end in ends])
    return mx.array(shifts, mx.uint8)


_BLOCK_WORDS = "ulong(blocks[e])*4ul"


def _mixed_bindings(rows, n, down, streaming):
    # Resident indices are per expert. Streaming indices are already in route
    # order. Widen the block number *before* converting to a uint pointer offset.
    args = ["slab", "blocks", "rates", "shifts"]
    if not streaming:
        args.append("ids")
    start = f"{n}u * (({rows}u * width + 255u) / 256u) + {n // 2}u" if down else "0u"
    bind = f"""
        uint e = {"route" if streaming else "ids[route]"};
        uint r = rates[e], width = 8u + 2u*r;
        uint stride = ({n}u * width + 255u) / 256u;
        auto lut = book + 4096u*r;
        auto delta = shifts + 8u*r;
        auto raw = slab + {_BLOCK_WORDS} + {start};
        auto scale = reinterpret_cast<const device half*>(raw + {rows}u*stride);
    """
    body = """
        uint bit = (N/8u - 1u - col/8u)*width;
        uint j = bit>>5u, off = bit&31u;
        uint lo = row_data[j], hi = j+1u<stride ? row_data[j+1] : 0u;
        uint bits = (lo>>off) | (off ? hi<<(32u-off) : 0u);
    """
    if n % 128:
        body += "if (!col) bits &= (1u<<width)-1u;"
    vals = [f"lut[(bits >> delta[{i}]) & 4095u]" for i in range(8)]
    return args, bind, body, vals


def _projection_threads(rate, n, *, unpack=False):
    # On M5, four SIMD groups per workgroup keep more independent long
    # rows in flight. Unpacking uses the original 512-thread tile.
    if unpack or n < 768 or rate == "mxfp4":
        return 512
    return 256 if rate == "lm8" else 128


def _row_tile(rate, rows, n, batch):
    # Two rows share each 16-column activation load. Keep the original
    # lane stride and accumulator order for bitwise parity at every width.
    return (
        2
        if rate in ("lm6", "lm8")
        and n in (1536, 3072, 4096, 6144, 12288)
        and rows % (_projection_threads(rate, n) // 16) == 0
        and 1 <= batch <= 4
        else 1
    )


@lru_cache(None)
def _projection(
    rate,
    rows,
    n,
    count,
    offset,
    unpack,
    activate,
    short,
    paired,
    grouped,
    *,
    tile=1,
    factory=None,
):
    """One SIMD group per row tile in GEMV, or one lane per eight weights in GEMM prep."""
    if n % 8:
        raise ValueError("packed rows must contain complete eight-column groups")
    stock = rate == "mxfp4"
    threads = _projection_threads(rate, n, unpack=unpack)
    if rate == "mixed":
        args, bind, body, vals = _mixed_bindings(rows, n, offset, count == -2)
        stage, stride = "", "stride"
    else:
        stride = _row_bytes(rate, n)
        args, bind = _bindings(count, offset, rows, n, rate)
        body, indices = _unpack(rate, n)
        entries = (
            4096 if rate in _PERIODS else 16 if rate == "mxfp4" else 1 << int(rate[2:])
        )
        vals = [f"tg_scalar_lut[{idx}]" for idx in indices]
        if paired:
            body, vals = _pairs(rate, body)
        # MXFP4 scales are E8M0. They apply to 32 columns, not an entire row.
        if stock:
            body += f"""
                uint e = scale[row * {n // 32}u + col/32];
                float factor = e == 255 ? NAN : as_type<float>(e ? e << 23 : 0x00400000u);
            """
        # W1 has fewer packed bytes per 16 rows than the 8 KiB codebook.
        # Reuse the device cache across all ten experts instead of reloading it
        # per group. Unpacking for GEMM and dense GEMV use the staged table.
        stage = (
            "auto tg_scalar_lut = book;"
            if count and not unpack
            else f"""
            threadgroup half tg_scalar_lut[{entries}];
            for (uint j=tid; j<{entries}u; j+={threads}u) tg_scalar_lut[j] = book[j];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        )
    if grouped:
        args.append("groups")
    setup = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint route = threadgroup_position_in_grid.y;
        {"uint group = groups[route]; if (!group) return;" if grouped else ""}
        {stage}
        {bind}
        constexpr uint N = {n}, M = {rows};
        const uint STRIDE = {stride};
    """
    if unpack:
        # The short GEMV rounds the inverse transform *before* its dot
        # product. Reuse that exact register transform for the BF16 tile.
        if short:
            body, vals, step = _register_rotation(body, vals, n)
            index = f"""
                uint lane = tid & 31u;
                uint row = thread_position_in_grid.x / 32, col = lane*{step};
                if (row >= M || col >= N) return;
            """
        else:
            index = """
                uint i = thread_position_in_grid.x;
                uint row = i / (N/8), col = (i % (N/8))*8;
                if (row >= M) return;
            """
        store = " ".join(
            f"dst[{j}] = T({v}{' * factor' if stock else ''});"
            for j, v in enumerate(vals)
        )
        finish = f"""
            {index}
            auto row_data = raw + row * STRIDE;
            {body}
            auto dst = out + (route*M+row)*N + col;
            {store}
            if (!col) gains[route*M+row] = {"1.0f" if stock or short else "float(scale[row])"};
        """
        inputs, outputs = args + ["book"], ["out", "gains"]
    else:
        # For a row that fits in one SIMD group, invert the Sylvester
        # factor in registers. This saves a separate rotation launch and
        # preserves the CPU decoder's per-weight BF16 rounding.
        step = 8
        if short:
            body, vals, step = _register_rotation(body, vals, n)
        if not short and rate == "lm6" and n % 16 == 0:
            # Sixteen 6-bit codes span three aligned words. Only two
            # codewords straddle a word boundary.
            step = 16
            body = """
                auto words = reinterpret_cast<const device uint*>(row_data+col/4*3);
                uint a=words[0], b=words[1], c=words[2];
            """
            vals = []
            for i in range(step):
                j, shift = divmod(6 * i, 32)
                z = f"({'abc'[j]} >> {shift}u)"
                if shift > 26:
                    z = f"({z} | ({'abc'[j + 1]} << {32 - shift}u))"
                vals.append(f"tg_scalar_lut[{z} & 63u]")
        clamp = (
            """
            // Fast Metal tanh overflows internally for large arguments.
            // tanh(10) already rounds to 1 in FP32.
            float z = float(T(16.0f * tanh(clamp(float(T(sum))/16.f, -10.f, 10.f))));
            sum = max(z,0.0f) * max(z,0.0f);
        """
            if activate
            else ""
        )
        # Speculative verification reuses the packed row for all candidate
        # tokens. Preserve the lane order of a single-token projection.
        index = "route*B+token"
        if grouped:
            index = "((group >> (8*token)) & 255u) - 1u"
        mk = f"({index}) / REPEAT"
        weight_decl = " ".join(
            f"float4 w{j // 4} = float4({','.join(vals[j : j + 4])});"
            for j in range(0, step, 4)
        )
        products = " + ".join(f"dot(vec4[{j}],w{j})" for j in range(step // 4))
        if tile == 2:
            # Hold both partial sums in registers, with one unpacked row
            # live at a time. The compiler hoists x across the unrolled pair.
            finish = f"""
                constexpr uint B=BATCH;
                uint lane=tid & 31u;
                uint first=thread_position_in_grid.x/32*2;
                float acc[2][B]={{0}};
                for (uint col=lane*{step}; col<N; col+={step * 32}) {{
                    #pragma unroll
                    for (uint r=0; r<2; ++r) {{
                        auto row_data=raw+(first+r)*STRIDE;
                        {body}
                        {weight_decl}
                        #pragma unroll
                        for (uint token=0;token<B;++token) {{
                            auto vec4=reinterpret_cast<const device float4*>(x+token*N+col);
                            acc[r][token]+={products};
                        }}
                    }}
                }}
                #pragma unroll
                for (uint r=0; r<2; ++r) {{
                    #pragma unroll
                    for (uint token=0;token<B;++token) {{
                        float sum=simd_sum(acc[r][token])*float(scale[first+r]);
                        if (!lane) out[token*M+first+r]=T(sum);
                    }}
                }}
            """
        else:
            finish = f"""
            constexpr uint B=BATCH;
            uint lane = tid & 31u;
            uint row = thread_position_in_grid.x / 32;
            if (row >= M) return;
            auto row_data = raw + row * STRIDE;
            float acc[B] = {{0}};
            for (uint col=lane*{step}; col<N; col+={step * 32}) {{
                {body}
                {weight_decl}
                #pragma unroll
                for (uint token=0;token<B;token++) {{
                    {"if (!(group >> (8*token))) break;" if grouped else ""}
                    auto vec4 = reinterpret_cast<const device float4*>(x+({mk})*N+col);
                    float value = {products};
                    acc[token] += value {"* factor" if stock else ""};
                }}
            }}
            #pragma unroll
            for(uint token=0;token<B;token++) {{
                {"if (!(group >> (8*token))) break;" if grouped else ""}
                float sum = simd_sum(acc[token]) {" " if stock or short else "* float(scale[row])"};
                if (!lane) {{
                    {clamp}
                    out[({index})*M+row] = T(sum);
                }}
            }}
        """
        inputs, outputs = ["x"] + args + ["book"], ["out"]
    return (factory or mx.fast.metal_kernel)(
        name=f"nano_{rate}_{'unpack' if unpack else 'gemv'}",
        input_names=inputs,
        output_names=outputs,
        source=setup + finish,
        compile_options={"math_mode": "fast"},
    )


def _unpack_grid(rows, n, short):
    threads = rows * (32 if short else n // 8)
    return (threads + 511) // 512 * 512


def _apply(
    data,
    table,
    rate,
    rows,
    n,
    *,
    x=None,
    repeat=1,
    offset=0,
    activate=False,
    dtype=None,
    short=False,
    ids=None,
    paired=False,
    groups=None,
    offsets=False,
):
    dense = isinstance(data, dict)
    count = -2 if offsets else -1 if ids is not None else 0 if dense else len(data)
    inputs = (
        [data, ids]
        if ids is not None
        else [data["codes"], data["scales"]]
        if dense
        else list(data)
    )
    if rate == "mxfp4":
        table = mx.array(_FP4, mx.float16)
    expected = (
        4096 if rate in _PERIODS else 16 if rate == "mxfp4" else 1 << int(rate[2:])
    )
    if ids is not None:
        if data.dtype != mx.uint32 or (
            not offsets and data.shape[1] * 4 != expert_bytes(rows, n, rate)
        ):
            raise ValueError("bad resident bank")
    elif not dense:
        end = offset + _matrix_bytes(rate, rows, n)
        if not count or any(buf.nbytes < end for buf in inputs):
            raise ValueError("truncated expert record")
    elif inputs[0].nbytes != rows * _row_bytes(rate, n) or inputs[1].size != rows:
        raise ValueError("packed projection shape mismatch")
    if paired:
        expected *= 2 << _PERIODS[rate][-1]
    if table.size != expected:
        raise ValueError("incorrect codebook length")
    if groups is not None:
        inputs.append(groups)
    inputs.append(table.astype(mx.float16))
    tile = (
        _row_tile(rate, rows, n, x.size // n)
        if dense
        and x is not None
        and not (activate or short or groups is not None)
        and repeat == 1
        else 1
    )
    kernel = _projection(
        rate,
        rows,
        n,
        count,
        offset,
        x is None,
        activate,
        short,
        paired,
        groups is not None,
        tile=tile,
    )
    if x is None:
        return kernel(
            inputs=inputs,
            template=[("T", dtype or mx.float16)],
            grid=(_unpack_grid(rows, n, short), count or 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(count or 1, rows, n), (count or 1, rows)],
            output_dtypes=[dtype or mx.float16, mx.float32],
        )
    routes = ids.size if ids is not None else count or x.size // n
    batch = routes if dense and routes <= 4 else 1
    grid_y = routes // batch
    if groups is not None:
        batch = 4
        if ids is None:
            routes = x.size // n
    return kernel(
        inputs=[x] + inputs,
        template=[("REPEAT", repeat), ("T", dtype), ("BATCH", batch)],
        grid=(rows * 16 if tile == 2 else (rows + 15) // 16 * 512, grid_y, 1),
        threadgroup=(_projection_threads(rate, n), 1, 1),
        output_shapes=[(routes, rows)],
        output_dtypes=[dtype],
    )[0]


def decode_dense_matrix(p, table, dtype=mx.bfloat16):
    """Reconstruct a bounded matrix for vision, including block rotations."""
    w, gain = _apply(p, table, p["rate"], *p["shape"])
    z = w[0].astype(mx.float32) * gain[0, :, None]
    return rotate(z, p["seed"], p.get("block", 0), inverse=True).astype(dtype)


def dense(x, p, table):
    rows, n = p["shape"]
    if x.shape[-1] != n:
        raise ValueError("packed projection shape mismatch")
    short = _fits_simd(p["rate"], n) and not p.get("block")
    z = x * _signs(n, p["seed"]) if short else rotate(x, p["seed"], p.get("block", 0))
    # Keep the FP32 vocabulary projection on Metal. Large FP32 MLX
    # matmuls can reduce the precision of the rotated input on this GPU.
    if x.dtype != mx.float32 and x.size // n >= 8:
        # BF16 preserves the exponent range needed by squared-ReLU W2.
        # The GDP projections fit in one 54 MiB tile. Avoiding the
        # concatenation also lowers the peak of the concurrent Q/K/V pass.
        z = z.astype(mx.bfloat16)
        blocks = []
        tile = max(1, (1 << 23) // n)
        if p["rate"] == "lm6" and n in (1536, 3072) and rows <= 9216:
            tile = rows
        for start in range(0, rows, tile):
            end = min(start + tile, rows)
            part = {key: p[key][start:end] for key in ("codes", "scales")}
            w, scale = _apply(
                part, table, p["rate"], end - start, n, dtype=mx.bfloat16, short=short
            )
            prod = mx.matmul(z, w[0].T)
            out = (prod.astype(mx.float32) * scale[0]).astype(x.dtype)
            blocks.append(out)
        return blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=-1)
    y = _apply(p, table, p["rate"], rows, n, x=z, dtype=x.dtype, short=short)
    return y.reshape(*x.shape[:-1], rows)


def clamped_relu2(x, *, routed=False):
    z = 16 * mx.tanh(x.astype(mx.float32) / 16)
    if routed:
        z = z.astype(x.dtype).astype(mx.float32)
    return mx.square(mx.maximum(z, 0)).astype(x.dtype)


@lru_cache(None)
def _input_kernel(*, factory=None):
    # A SIMD group spans one 32-element E4M3 block. The clamp to 448
    # is implicit in the upward-rounded scale. rint uses ties-to-even.
    return (factory or mx.fast.metal_kernel)(
        name="nano_expert_input",
        input_names=["x", "signs"],
        output_names=["z"],
        source="""
            uint i = thread_position_in_grid.x;
            float a = float(x[i]);
            float peak = simd_max(abs(a))/448.0f;
            float s = as_type<float>((as_type<uint>(peak)+0x7fffffu)&0x7f800000u);
            float step = max(as_type<float>(as_type<uint>(abs(a))&0x7f800000u)/8.f,
                             s==0 ? 1.f : s/512.f);
            z[i] = (rint(a/step)*step) * signs[i%N];
        """,
    )


def _quant_signed(x):
    n = x.shape[-1]
    return _input_kernel()(
        inputs=[x, _signs(n, 0)],
        template=[("N", n)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )[0]


def _inputs(x, rate, quantize, short=False):
    if quantize and rate != "mxfp4" and (short or x.shape[-1].bit_count() == 1):
        z = _quant_signed(x)
        return z if short else mx.hadamard_transform(z)
    if quantize:
        x = fp8_round(x)
    if short:
        return x * _signs(x.shape[-1], 0)
    return x.astype(mx.float32) if rate == "mxfp4" else rotate(x)


@lru_cache(None)
def _trellis_gemm(rate, down, offsets):
    """Packed Nano experts. Only activations and final projections leave the tile."""
    n, rows = (4096, 768) if down else (768, 4096)
    if rate == "mixed":
        names, bind, body, vals = _mixed_bindings(rows, n, down, False)
        stride = "stride"
    else:
        offset = _matrix_bytes(rate, n, rows) if down else 0
        names, bind = _bindings(-2 if offsets else -1, offset, rows, n, rate)
        body, indices = _unpack(rate, n)
        vals = [f"book[{idx}]" for idx in indices]
        stride = _row_bytes(rate, n)
    setup = f"""
        constexpr uint N = {n}, M = {rows};
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid%32, sg = tid/32;
        uint route = threadgroup_position_in_grid.y;
        uint first = threadgroup_position_in_grid.z * B;
        uint r0 = ((lane>>2)&4) + ((lane>>1)&3);
        uint c0 = ((lane>>2)&2)*2 + (lane&1)*2;
        {bind}
        auto z = x + route*x_shape[1]*N;
        auto dst = out + route*x_shape[1]*M;
    """
    if not down:
        # One SIMD group per packed row. Invert the signed Paley transform
        # before BF16 rounding, exactly as for the decode projection.
        body, vals, step = _register_rotation(body, vals, n)
        store = "".join(f"tile[sg*N+col+{j}] = T({v});" for j, v in enumerate(vals))
        source = f"""
            uint base = threadgroup_position_in_grid.x*8;
            uint row = base+sg, col = lane*{step};
            auto row_data = raw + row*{stride};
            {body}
            threadgroup T tile[8*N];
            {store}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u=sg*8; u<B; u+=64) {{
                uint token = first+u;
                if (token>=x_shape[1]) break;
                auto acc = make_filled_simdgroup_matrix<float,8,8>(0.f);
                #pragma clang loop unroll_count(4)
                for (uint k=0; k<N; k+=8) {{
                    simdgroup_matrix<T,8,8> A, W;
                    simdgroup_load(A,z+token*N+k,N);
                    simdgroup_load(W,tile+k,N,ulong2(0),true);
                    simdgroup_multiply_accumulate(acc,A,W,acc);
                }}
                #pragma unroll
                for (uint j=0; j<2; ++j) {{
                    float a = float(T(acc.thread_elements()[j]));
                    float v = float(T(16.f*tanh(a*(1.f/16.f))));
                    dst[(token+r0)*M+base+c0+j] = T(v>0 ? v*v : 0.f);
                }}
            }}
        """
    else:
        # Four SIMD groups each own eight output rows. Decode a 32x32
        # trellis tile cooperatively and reuse it for the full token block.
        store = "".join(f"tile[tid*8+{j}] = T({v});" for j, v in enumerate(vals))
        source = f"""
            uint base = threadgroup_position_in_grid.x*32;
            uint row = base+tid/4;
            auto row_data = raw + row*{stride};
            threadgroup T tile[32*32];
            simdgroup_float8x8 acc[B/8];
            #pragma unroll
            for (uint i=0; i<B/8; ++i)
                acc[i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
            #pragma clang loop unroll(disable)
            for (uint k=0; k<N; k+=32) {{
                uint col = k+(tid%4)*8;
                {body}
                {store}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j=0; j<32; j+=8) {{
                    simdgroup_matrix<T,8,8> W;
                    simdgroup_load(W,tile+sg*8*32+j,32,ulong2(0),true);
                    #pragma unroll
                    for (uint i=0; i<B/8; ++i) {{
                        simdgroup_matrix<T,8,8> A;
                        uint token = min(first+i*8,uint(x_shape[1])-8);
                        simdgroup_load(A,z+token*N+k+j,N);
                        simdgroup_multiply_accumulate(acc[i],A,W,acc[i]);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
            #pragma unroll
            for (uint i=0; i<B/8; ++i) {{
                uint token = first+i*8+r0;
                #pragma unroll
                for (uint j=0; j<2; ++j) {{
                    uint outcol = base+sg*8+c0+j;
                    if (token<x_shape[1])
                        dst[token*M+outcol] = T(float(T(acc[i].thread_elements()[j])) * float(scale[outcol]));
                }}
            }}
        """
    return mx.fast.metal_kernel(
        name=f"nano_gemm_{rate}_{int(down)}",
        input_names=["x", *names, "book"],
        output_names=["out"],
        source=setup + source,
        compile_options={"math_mode": "fast"},
    )


def _fused_projection(z, args, table, rate, down, offsets):
    batch, hits, _ = z.shape
    rows, threads, tile = (768, 128, 32) if down else (4096, 256, 8)
    # Balance W2 blocks so the final block does not repeat up to 56
    # token rows. W1 can reuse its complete on-chip row for all 256.
    groups = (hits + 63) // 64
    block = ((hits + 8 * groups - 1) // (8 * groups)) * 8 if down else 256
    return _trellis_gemm(rate, down, offsets)(
        inputs=[z.astype(mx.bfloat16), *args, table],
        template=[("T", mx.bfloat16), ("B", block)],
        grid=(rows // tile * threads, batch, (hits + block - 1) // block),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, hits, rows)],
        output_dtypes=[mx.bfloat16],
    )[0]


def _expert_tile(
    x, bank, refs, rate, table, inter, quantize, offsets, gemv, *, fused=False
):
    """One packed row per expert. x is [experts, padded hits, dim]."""
    dim = x.shape[-1]
    valid = x.shape[1]
    if fused and valid % 8:
        x = mx.pad(x, [(0, 0), (0, -valid % 8), (0, 0)])
    mixed = rate == "mixed"
    if mixed:
        args = [*bank, mixed_shifts(), refs]
    elif refs is None:
        args = list(bank)
    else:
        args = [bank, refs]
    count = len(bank) if refs is None else -2 if offsets else -1
    if rate == "mxfp4":
        table = mx.array(_FP4, mx.float16)
    else:
        table = table.astype(mx.float16)
    for down, rows in enumerate((inter, dim)):
        batch, hits, n = x.shape
        short = _fits_simd(rate, n) or (
            not down
            and n == 768
            and (mixed or rate in _PERIODS)
            and quantize
            and x.dtype == mx.bfloat16
        )
        offset = down if mixed or not down else _matrix_bytes(rate, inter, dim)
        z = _inputs(x, rate, quantize, short)
        if fused:
            x = _fused_projection(z, args, table, rate, down, offsets)
            continue
        kernel = _projection(
            rate,
            rows,
            n,
            count,
            offset,
            not gemv,
            not down,
            short,
            False,
            False,
        )
        if gemv:
            x = kernel(
                inputs=[z, *args, table],
                template=[("REPEAT", 1), ("T", x.dtype), ("BATCH", hits)],
                grid=((rows + 15) // 16 * 512, batch, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(batch, hits, rows)],
                output_dtypes=[x.dtype],
            )[0]
        else:
            # Keep unpacking behind the previous projection. Without this
            # dependency MLX can schedule every weight tile in the layer at once.
            # MLX selects a different reduction for a single matrix.
            # Keep singleton tails on the same batched path across arbitrary
            # I/O splits. The padding matrix is zero, never a second decode.
            matrices = max(2, batch)
            w, gains = kernel(
                inputs=[*args, mx.depends(table, z)],
                template=[("T", mx.bfloat16)],
                grid=(_unpack_grid(rows, n, short), batch, 1),
                threadgroup=(512, 1, 1),
                output_shapes=[(matrices, rows, n), (matrices, rows)],
                output_dtypes=[mx.bfloat16, mx.float32],
                init_value=0 if batch == 1 else None,
            )
            prod = mx.matmul(z.astype(mx.bfloat16), w.swapaxes(-1, -2))
            x = (prod[:batch].astype(mx.float32) * gains[:batch, None]).astype(x.dtype)
            if not down:
                x = clamped_relu2(x, routed=True)
    return x if x.shape[1] == valid else x[:, :valid]


def _use_fused(hits, streaming):
    # M5 Max crossover on resident weights. With two live SSD buffers
    # the 112-224 row unpack batches also exceed the scratch budget.
    return hits <= (224 if streaming else 96)


def _prefill(
    x, records, ids, rate, table, inter, quantize, *, offsets=False, load=None
):
    """Bucket whole experts by occupancy, then restore token and router order.

    A loaded group can alias a reusable I/O buffer. Finish each bounded
    batch before requesting another one. The next read runs concurrently.
    """
    dim, top = x.shape[-1], ids.shape[-1]
    flat = np.asarray(ids).reshape(-1)
    experts, counts = np.unique(flat, return_counts=True)
    order = np.argsort(flat, kind="stable")
    bases = counts.cumsum() - counts
    x = x.reshape(-1, dim)
    if load is None:
        sources = [(np.arange(len(experts)), records, experts)]
    else:
        sources = load(experts, counts)
    outputs, restore = [], []
    for subset, bank, refs in sources:
        trellis = (
            (dim, inter) == (768, 4096)
            and quantize
            and x.dtype == mx.bfloat16
            and (rate in _PERIODS or rate == "mixed")
            and not isinstance(bank, (dict, list))
        )
        # Split very hot experts within their already-loaded buffer. A
        # Zipf head can otherwise allocate an entire window of activations.
        sizes = counts[subset]
        indices = np.arange(len(subset))
        starts = bases[subset]
        if trellis and sizes.max() > 256:
            repeat = (sizes + 255) // 256
            indices = np.repeat(indices, repeat)
            offset = 256 * (
                np.arange(len(indices)) - (repeat.cumsum() - repeat)[indices]
            )
            starts = starts[indices] + offset
            sizes = np.minimum(sizes[indices] - offset, 256)
        by_count = np.argsort(-sizes)
        start = 0
        while start < len(indices):
            high = int(sizes[by_count[start]])
            step = 8 if high <= 64 else 16 if high <= 256 else 32
            hits = (high + step - 1) // step * step
            fused = trellis and _use_fused(hits, load is not None)
            gemv = not trellis and high <= 8
            if gemv and high <= 4:
                hits = 4
            # Bound live intermediate activations and both decoded matrices.
            # On SSD the two 64 MiB input buffers remain live while
            # the hottest experts run. Reserve room for both of them.
            budget = 40 if fused else 12 if load is not None else 16
            limit = max(1, (budget << 20) // (hits * inter * 4))
            if not fused and not gemv:
                limit = min(limit, max(1, (96 << 20) // (4 * dim * inter)))
            if isinstance(bank, (dict, list)):
                limit = min(limit, 16)
            end = min(start + limit, len(indices))
            floor = max(1, hits - step + 1)
            while sizes[by_count[end - 1]] < floor:
                end -= 1
            group = by_count[start:end]
            pick = indices[group]
            pos = np.arange(hits)[None, :]
            valid = pos < sizes[group, None]
            slots = order[starts[group, None] + np.where(valid, pos, 0)].astype(
                np.int32
            )
            data = bank
            if isinstance(bank, (dict, list)):
                data = [bank[int(e)] for e in refs[pick]]
                lookup = None
            else:
                lookup = mx.array(refs[pick], mx.uint64 if offsets else mx.uint32)
            tokens = mx.array(slots // top)
            out = _expert_tile(
                x[tokens],
                data,
                lookup,
                rate,
                table,
                inter,
                quantize,
                offsets,
                gemv,
                fused=fused,
            )
            valid_rows = mx.array(np.flatnonzero(valid), mx.int32)
            packed = out.reshape(-1, dim)[valid_rows]
            mx.eval(packed)
            outputs.append(packed)
            restore.append(slots[valid])
            start = end
        # Release the last streaming slab before allocating the unsorted output.
        del bank, data
    index = mx.array(np.argsort(np.concatenate(restore)), mx.int32)
    return mx.concatenate(outputs)[index].reshape(*ids.shape, dim)


@lru_cache(None)
def _route_groups(*, factory=None):
    # Four one-based route indices fit in one word. Only the first route
    # for an expert runs the two projections. No readback during mx.compile.
    return (factory or mx.fast.metal_kernel)(
        name="nano_route_groups",
        input_names=["ids"],
        output_names=["groups"],
        source="""
            uint i = thread_position_in_grid.x;
            uint id = ids[i], earlier = 0;
            for (uint j=0; j<i; ++j) earlier += id == ids[j];
            uint word = 0;
            if (!(earlier % 4)) {
                uint shift = 0;
                for (uint j=i; j<R && shift<32; ++j) {
                    if (id == ids[j]) {
                        word |= (j+1) << shift;
                        shift += 8;
                    }
                }
            }
            groups[i] = word;
        """,
    )


def _groups(ids):
    return _route_groups()(
        inputs=[ids],
        template=[("R", ids.size)],
        grid=(ids.size, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(ids.size,)],
        output_dtypes=[mx.uint32],
    )[0]


def mixed_moe(x, records, ids, books, inter):
    """Decode packed rows with one grid per projection and no per-rate dispatch."""
    slab, blocks, rates = records
    routes = blocks if ids is None else ids
    dim, top = x.shape[-1], routes.shape[-1]
    if routes.shape[:-1] != x.shape[:-1] or not 0 < top <= 16:
        raise ValueError("invalid mixed expert routing shape")
    if x.size // dim >= 5:
        if ids is None:
            _, first, ids = np.unique(
                np.asarray(blocks), return_index=True, return_inverse=True
            )
            ids = ids.reshape(blocks.shape)
            locations = mx.array(first, mx.int32)
            records = slab, blocks.reshape(-1)[locations], rates.reshape(-1)[locations]
        return _prefill(x, records, ids, "mixed", books, inter, True)
    args = [slab, blocks, rates, mixed_shifts()]
    if ids is not None:
        args.append(ids)
    grouped = 2 <= x.size // dim <= 4
    if grouped:
        args.append(_groups(routes))
    for down, rows in enumerate((inter, dim)):
        n = x.shape[-1]
        short = _fits_simd(MIXED_RATES[0], n) or (not down and n == 768)
        z = _inputs(x, MIXED_RATES[0], True, short)
        kernel = _projection(
            "mixed",
            rows,
            n,
            -2 if ids is None else -1,
            down,
            False,
            not down,
            short,
            False,
            grouped,
        )
        x = kernel(
            inputs=[z, *args, books],
            template=[
                ("REPEAT", 1 if down else top),
                ("T", x.dtype),
                ("BATCH", 4 if grouped else 1),
            ],
            grid=(rows * 32, routes.size, 1),
            threadgroup=(_projection_threads("mixed", n), 1, 1),
            output_shapes=[(*routes.shape, rows)],
            output_dtypes=[x.dtype],
        )[0]
    return x


def _record_groups(z, records, ids):
    # Standalone record lists have a Metal binding limit. Group *experts*,
    # not tokens, then undo the permutation before the routing reduction.
    routes = {}
    for i, expert in enumerate(ids.flat):
        routes.setdefault(int(expert), []).append(i)
    groups = [
        (e, row[j : j + 4]) for e, row in routes.items() for j in range(0, len(row), 4)
    ]
    for start in range(0, len(groups), 16):
        order, batch, words = [], [], []
        for e, positions in groups[start : start + 16]:
            batch.append(records[e])
            words.append(
                sum((len(order) + k + 1) << (8 * k) for k in range(len(positions)))
            )
            order.extend(positions)
        inputs = z[mx.array([p // ids.shape[-1] for p in order])]
        yield inputs, batch, mx.array(words, mx.uint32), order


def moe(
    x, records, ids, rate, table, inter, *, quantize=True, pairs=None, offsets=False
):
    """Return one row per route, grouped by expert during prefill."""
    resident = isinstance(records, mx.array)
    if not resident:
        ids = np.asarray(ids, dtype=np.int32)
    dim, top = x.shape[-1], ids.shape[-1]
    if ids.shape[:-1] != x.shape[:-1] or not 0 < top <= 16:
        raise ValueError("invalid expert routing shape")
    if not ids.size or not dim or not inter:
        raise ValueError("empty expert input")
    if x.size // dim >= 5:
        return _prefill(x, records, ids, rate, table, inter, quantize, offsets=offsets)
    up = _fits_simd(rate, dim) or (
        dim == 768 and rate in _PERIODS and quantize and x.dtype == mx.bfloat16
    )
    down = _fits_simd(rate, inter)
    z = _inputs(x, rate, quantize, up).reshape(-1, dim)

    def project(inputs, batch, repeat, groups=None):
        routes = ids if resident else None
        first = _apply(
            batch,
            table,
            rate,
            inter,
            dim,
            x=inputs,
            repeat=repeat,
            activate=True,
            dtype=x.dtype,
            short=up,
            ids=routes,
            groups=groups,
            offsets=offsets,
        )
        hidden = _inputs(first, rate, quantize, down)
        return _apply(
            batch,
            table if pairs is None else pairs,
            rate,
            dim,
            inter,
            x=hidden,
            offset=_matrix_bytes(rate, inter, dim),
            dtype=x.dtype,
            short=down,
            paired=pairs is not None,
            ids=routes,
            groups=groups,
            offsets=offsets,
        )

    grouped = 2 <= len(z) <= 4
    if resident:
        groups = None
        if grouped:
            groups = _groups(ids)
        out = project(z, records, top, groups)
    elif grouped:
        parts, order = [], []
        for inputs, batch, groups, positions in _record_groups(z, records, ids):
            parts.append(project(inputs, batch, 1, groups))
            order.extend(positions)
        out = mx.concatenate(parts)[mx.array(np.argsort(order), mx.int32)]
    else:
        out = project(z, [records[int(e)] for e in ids.flat], top)
    return out.reshape(*ids.shape, dim)


@lru_cache(None)
def _plain_kernel(*, factory=None):
    # MLX may select a different matrix multiply when verifying four
    # tokens. Match the dot product order even for FP32 router logits.
    return (factory or mx.fast.metal_kernel)(
        name="nano_plain",
        input_names=["x", "w"],
        output_names=["out"],
        source="""
        uint row=thread_position_in_grid.x/32;
        uint lane=thread_position_in_grid.x%32;
        float sum[B]={0};
        for(uint j=lane*4;j<N;j+=128){
            float4 weight=float4(reinterpret_cast<const device vec<W,4>*>(w+row*N+j)[0]);
            #pragma unroll
            for(uint t=0;t<B;t++){
                auto a=reinterpret_cast<const device vec<X,4>*>(x+t*N+j);
                sum[t]+=dot(weight,float4(a[0]));
            }
        }
        #pragma unroll
        for(uint t=0;t<B;t++){
            float y=simd_sum(sum[t]);
            if(!lane) out[t*M+row]=T(y);
        }
     """,
    )


def plain(x, w, *, router=False):
    m, n = w.shape
    dtype = mx.float32 if router else x.dtype
    if x.size // n <= 4 and n % 4 == 0:
        return _plain_kernel()(
            inputs=[x, w],
            template=[
                ("M", m),
                ("N", n),
                ("B", x.size // n),
                ("T", dtype),
                ("X", x.dtype),
                ("W", w.dtype),
            ],
            grid=(32 * m, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*x.shape[:-1], m)],
            output_dtypes=[dtype],
        )[0]
    return x.astype(dtype) @ w.astype(dtype).T


@lru_cache(None)
def _route_kernel(*, factory=None):
    return (factory or mx.fast.metal_kernel)(
        name="nano_route",
        input_names=["logits", "bias"],
        output_names=["ids", "weights"],
        source="""
        uint lane = thread_index_in_simdgroup;
        uint row = threadgroup_position_in_grid.x;
        float scores[16], ranks[16], selected[10], total=0;
        #pragma unroll
        for (uint i=0; i<16; ++i) {
            uint id=i*32+lane;
            scores[i]=1.f/(1.f+exp(-logits[row*512+id]));
            ranks[i]=scores[i]+float(bias[id]);
        }
        for (uint k=0;k<10;++k) {
            float best=ranks[0]; uint pos=0;
            #pragma unroll
            for (uint i=1;i<16;++i) {
                if (ranks[i]>best) {best=ranks[i];pos=i;}
            }
            uint id=pos*32+lane;
            uint winner=simd_min(best==simd_max(best) ? id : 512u);
            selected[k]=simd_broadcast(scores[pos],winner%32);
            total+=selected[k];
            if (id==winner) ranks[pos]=-INFINITY;
            if (lane==0) ids[row*10+k]=winner;
        }
        if (lane<10) weights[row*10+lane]=selected[lane]/total*3.16f;
        """,
    )


def routing(logits, bias, top, scale):
    if logits.shape[-1] == 512 and top == 10 and scale == 3.16:
        shape = (*logits.shape[:-1], top)
        return _route_kernel()(
            inputs=[logits, bias],
            grid=(logits.size // 512 * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[shape, shape],
            output_dtypes=[mx.uint32, mx.float32],
        )
    scores = mx.sigmoid(logits)
    ids = mx.contiguous(
        mx.argsort(-(scores + bias.astype(mx.float32)), axis=-1)[..., :top]
    )
    selected = mx.take_along_axis(scores, ids, axis=-1)
    return ids, selected / mx.sum(selected, axis=-1, keepdims=True) * scale


@lru_cache(None)
def _read_kernel(*, factory=None):
    return (factory or mx.fast.metal_kernel)(
        name="nano_residual_read",
        input_names=["streams", "factors", "norm"],
        output_names=["out"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        uint row = threadgroup_position_in_grid.x;
        auto x=streams+row*3*N;
        threadgroup float block[8];
        float sum=0, a[N/256];
        #pragma unroll
        for (uint j=0; j<N/256; j++) {
            uint i=tid+256*j;
            float f=float(x[i])*float(factors[0])+float(x[i+N])*float(factors[1])
                    +float(x[i+2*N])*float(factors[2]);
            a[j]=float(bfloat(f));
            sum+=a[j]*a[j];
        }
        sum=simd_sum(sum);
        if (!(tid%32)) block[tid/32]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv=rsqrt(simd_sum(tid%32<8?block[tid%32]:0.f)/N+1e-5f);
        #pragma unroll
        for (uint j=0; j<N/256; j++) {
            uint i=tid+256*j;
            out[row*N+i]=bfloat(a[j]*inv*float(norm[i]));
        }
        """,
    )


def read_norm(streams, factors, norm):
    n = streams.shape[-1]
    return _read_kernel()(
        inputs=[streams, factors, norm],
        template=[("N", n)],
        grid=(streams.size // (3 * n) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*streams.shape[:-2], n)],
        output_dtypes=[streams.dtype],
    )[0]


@mx.compile
def residual_write(streams, update, write, keep):
    return (
        streams.astype(mx.float32) * keep[:, None]
        + update.astype(mx.float32)[..., None, :] * write[:, None]
    ).astype(streams.dtype)


@lru_cache(None)
def _gdp_fused_kernel(*, factory=None):
    # Each group advances one head. Each SIMD group retains four value
    # columns for the entire chunk. Convolution, updates, gate and RMS
    # normalization never write temporary activations to device memory.
    return (factory or mx.fast.metal_kernel)(
        name="nano_gdp_step",
        input_names=[
            "q",
            "k",
            "v",
            "window",
            "conv",
            "decay",
            "a_log",
            "dt",
            "beta",
            "gate",
            "weight",
            "state",
        ],
        output_names=["out", "new_window", "new_state"],
        source="""
        constexpr uint K=128,V=64,W=4*K+3*V,D=H*W;
        uint tid=thread_position_in_threadgroup.x,lane=tid%32,group=tid/32;
        uint bh=threadgroup_position_in_grid.x,b=bh/H,h=bh%H;
        threadgroup float work[W],z[V];
        float4 s[4];
        #pragma unroll
        for (uint r=0;r<4;r++)
            s[r]=reinterpret_cast<const device float4*>(state)[(bh*K+r*32+lane)*16+group];
        // Keep three previous inputs per channel in registers.
        float hist[2][3];
        uint columns[2];
        #pragma unroll
        for (uint u=0;u<2;u++) {
            uint j=tid+512*u;
            uint col=j<K ? h*K+j : (j<4*K ? H*K+h*3*K+j-K : 4*H*K+h*3*V+j-4*K);
            columns[u]=col;
            if(j<W) for(uint l=0;l<3;l++) hist[u][l]=float(window[(3*b+l)*D+col]);
        }
        #pragma unroll 1
        for (uint t=0;t<L;t++) {
            uint tok=b*L+t,pos=tok*H+h;
            #pragma unroll
            for(uint u=0;u<2;u++) {
                uint j=tid+512*u, col=columns[u];
                if (j<W) {
                    float x=j<K ? float(q[tok*H*K+col]) :
                         (j<4*K ? float(k[tok*3*H*K+col-H*K]) : float(v[tok*3*H*V+col-4*H*K]));
                    float sum=0;
                    #pragma unroll
                    for (uint l=0;l<3;l++) sum+=hist[u][l]*float(conv[col*4+l]);
                    sum+=x*float(conv[col*4+3]);
                    work[j]=float(bfloat(sum/(1.f+exp(-sum))));
                    hist[u][0]=hist[u][1]; hist[u][1]=hist[u][2]; hist[u][2]=x;
                }
            }
            float d=float(decay[pos])+float(dt[h]);
            float forget=exp(-exp(float(a_log[h]))*(max(d,0.f)+log1p(exp(-abs(d)))));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r=0;r<4;r++) for (uint c=0;c<4;c++) s[r][c]*=forget;
            #pragma unroll
            for(uint step=0;step<3;step++) {
                float key[4],norm=0;
                for(uint r=0;r<4;r++) {
                    key[r]=work[(1+step)*K+32*r+lane];
                    norm+=key[r]*key[r];
                }
                float inv=rsqrt(simd_sum(norm)+1e-6f);
                for(uint r=0;r<4;r++) key[r]*=inv;
                float coef=1.f/(1.f+exp(-float(beta[pos*3+step])));
                #pragma unroll
                for(uint c=0;c<4;c++) {
                    float sum=0;
                    for(uint r=0;r<4;r++) sum+=s[r][c]*key[r];
                    float err=(work[4*K+step*V+group*4+c]-simd_sum(sum))*coef;
                    for(uint r=0;r<4;r++) s[r][c]+=key[r]*err;
                }
            }
            float norm=0;
            for(uint r=0;r<4;r++) norm+=work[32*r+lane]*work[32*r+lane];
            float inv=rsqrt(simd_sum(norm)+1e-6f)*rsqrt(float(K));
            #pragma unroll
            for(uint c=0;c<4;c++) {
                float sum=0;
                for(uint r=0;r<4;r++) sum+=work[32*r+lane]*s[r][c];
                uint i=group*4+c;
                float y=float(bfloat(simd_sum(sum)*inv));
                float g=float(gate[pos*V+i]);
                if(!lane) z[i]=y*(g/(1.f+exp(-g)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(group==0) {
                float scale=rsqrt(simd_sum(z[lane]*z[lane]+z[32+lane]*z[32+lane])/V+1e-5f);
                for(uint i=lane;i<V;i+=32) out[pos*V+i]=bfloat(z[i]*scale*float(weight[h*V+i]));
            }
            if (SAVE || t+1==L) {
                uint dst = SAVE ? t*state_shape[0]+b : b;
                #pragma unroll
                for(uint u=0;u<2;u++) if(tid+512*u<W)
                    for(uint l=0;l<3;l++) new_window[(3*dst+l)*D+columns[u]]=bfloat(hist[u][l]);
                #pragma unroll
                for (uint r=0;r<4;r++)
                    reinterpret_cast<device float4*>(new_state)[((dst*H+h)*K+r*32+lane)*16+group]=s[r];
            }
            if(L>1) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """,
    )


def gdp_step(
    q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state, save=False
):
    b, t, h = decay.shape
    channels = h * (4 * 128 + 3 * 64)
    if (
        min(b, t, h) < 1
        or state.shape != (b, h, 128, 64)
        or window.shape != (b, 3, channels)
        or conv.shape != (channels, 4)
        or q.shape != (b, t, h * 128)
        or k.shape != (b, t, h * 3 * 128)
        or v.shape != (b, t, h * 3 * 64)
        or beta.shape != (b, t, h * 3)
        or gate.shape != (b, t, h * 64)
        or a_log.shape != (h,)
        or dt.shape != (h,)
        or weight.shape != (h * 64,)
    ):
        raise ValueError("incompatible fused GDP input or batch state shape")
    lead = (t,) if save else ()
    return _gdp_fused_kernel()(
        inputs=[q, k, v, window, conv, decay, a_log, dt, beta, gate, weight, state],
        template=[("H", h), ("L", t), ("SAVE", save)],
        grid=(b * h * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[gate.shape, lead + window.shape, lead + state.shape],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
    )


@lru_cache(None)
def _delta_kernel():
    # A SIMD group owns one value column. Its 32 lanes retain the entire
    # 128-element key axis in four registers per lane throughout the chunk.
    return mx.fast.metal_kernel(
        name="nano_delta_product",
        input_names=["q", "keys", "values", "g", "beta", "state"],
        output_names=["out", "next_state"],
        source="""
            constexpr uint R = (K+31)/32;
            uint tlen = q_shape[1];
            uint lane = thread_position_in_grid.x % 32;
            uint col = thread_position_in_grid.x / 32;
            uint vh = col / V, v = col % V;
            uint batch = vh / H, head = vh % H;
            float s[R];
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint i = r*32+lane;
                s[r] = i<K ? state[(vh*K+i)*V+v] : 0.f;
            }
            for (uint t=0; t<tlen; ++t) {
                uint pos = (batch*tlen+t)*H+head;
                float decay = exp(g[pos]);
                #pragma unroll
                for (uint r=0; r<R; ++r) s[r] *= decay;
                #pragma unroll
                for (uint step=0; step<3; ++step) {
                    uint j = pos*3+step;
                    float k[R], norm = 0;
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        uint i = r*32+lane;
                        k[r] = i<K ? float(keys[j*K+i]) : 0.f;
                        norm += k[r]*k[r];
                    }
                    float inv = rsqrt(simd_sum(norm)+1e-6f);
                    float dot = 0;
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        k[r] *= inv;
                        dot += s[r]*k[r];
                    }
                    float err = (float(values[j*V+v])-simd_sum(dot))*beta[j];
                    #pragma unroll
                    for (uint r=0; r<R; ++r) s[r] += k[r]*err;
                }
                float sum = 0, norm = 0;
                #pragma unroll
                for (uint r=0; r<R; ++r) {
                    uint i = r*32+lane;
                    float a = i<K ? float(q[pos*K+i]) : 0.f;
                    sum += a*s[r];
                    norm += a*a;
                }
                float y = simd_sum(sum)*rsqrt(simd_sum(norm)+1e-6f)*rsqrt(float(K));
                if (!lane) out[pos*V+v] = T(y);
            }
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint i = r*32+lane;
                if (i<K) next_state[(vh*K+i)*V+v] = s[r];
            }
        """,
    )


@lru_cache(None)
def _conv_kernel():
    return mx.fast.metal_kernel(
        name="nano_causal_conv",
        input_names=["inputs", "filters"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            uint d = i % D, batch = i / (D * T);
            uint start = i + batch * (K - 1) * D;
            float sum = 0;
            #pragma unroll
            for (uint j=0; j<K; ++j)
                sum += float(inputs[start+j*D]) * float(filters[d*K+j]);
            out[i] = Out(sum / (1.f + exp(-sum)));
        """,
    )


def causal_conv(inputs, conv):
    b, n, d = inputs.shape
    t = n - conv.shape[1] + 1
    return _conv_kernel()(
        inputs=[inputs, conv],
        template=[("D", d), ("T", t), ("K", conv.shape[1]), ("Out", inputs.dtype)],
        grid=(b * t * d, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, d)],
        output_dtypes=[inputs.dtype],
    )[0]


@lru_cache(None)
def _wy_factors():
    # One SIMD group constructs a row of the strictly lower UT system.
    # Interleave a read-only query after each triple of reflections. The
    # fourth row reads the updated state and never contributes to an update.
    return mx.fast.metal_kernel(
        name="nano_wy_factors",
        input_names=["gram", "g", "beta"],
        output_names=["lower", "factors"],
        source="""
            uint batch = thread_position_in_grid.z, head = thread_position_in_grid.y;
            uint local = thread_position_in_grid.x;
            uint index = (batch*H+head)*C*1024 + local;
            uint chunk = index / 1024, i = local / 32 % 32, j = local % 32;
            uint t = (local/1024) * 8 + j/4;
            uint pos = (batch*T + t)*H + head;
            // A severe decay can erase later small terms in a prefix
            // sum. Multiply only the factors inside each causal interval.
            float decay = t < T ? exp(float(g[pos])) : 1.f;
            float incoming=1.f, pair=1.f, outgoing=1.f;
            #pragma unroll
            for (uint u=0; u<8; ++u) {
                float d=simd_broadcast(decay, ushort(4*u));
                if (u<=j/4) incoming*=d;
                if (j/4<u && u<=i/4) pair*=d;
                if (u>j/4) outgoing*=d;
            }
            float inv = rsqrt(gram[chunk*1024 + j*33]+1.e-6f);
            bool read = j%4==3;
            float gain = t>=T ? 0.f : read ? rsqrt(float(D)) : -float(beta[pos*3+j%4]);
            float a = simd_broadcast(gain*inv, ushort(i));
            lower[index] = j<i && !read ? a * inv * gram[index] * pair : 0.f;
            if (i==0) {
                float last = simd_broadcast(incoming, 31);
                uint offset = (chunk*32+j)*4;
                factors[offset] = read ? 0.f : -gain;
                factors[offset+1] = gain * inv * incoming;
                factors[offset+2] = read ? 0.f : inv * outgoing;
                factors[offset+3] = last;
            }
        """,
    )


@lru_cache(None)
def _wy_kernel():
    # Map an eight-token chunk (24 updates + 8 reads) to the 32 lanes.
    # Solve all RHS columns in parallel with the state held in registers.
    return mx.fast.metal_kernel(
        name="nano_wy_apply",
        input_names=["rows", "values", "lower", "factors", "state"],
        output_names=["out", "final"],
        source="""
            uint lane = thread_index_in_simdgroup;
            uint batch = thread_position_in_grid.z, head = thread_position_in_grid.y;
            uint bh = batch*H+head, v = thread_position_in_grid.x / 32;
            constexpr uint R = (D+31)/32;
            float s[R];
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint d = r*32+lane;
                s[r] = d<D ? state[(bh*D+d)*V+v] : 0.f;
            }
            for (uint c=0; c<C; ++c) {
                uint start = (bh*C+c)*32;
                auto f = factors+(start+lane)*4;
                uint t = c*8+lane/4, pos = (batch*T+t)*H+head;
                float u = 0;
                #pragma unroll
                for (uint j=0; j<32; ++j) {
                    float p = 0;
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        uint d = r*32+lane;
                        if (d<D) p += float(rows[(start+j)*D+d])*s[r];
                    }
                    float dot = simd_sum(p);
                    if (lane==j) u = dot*f[1];
                }
                if (lane%4!=3 && t<T)
                    u += f[0]*float(values[(pos*3+lane%4)*V+v]);
                // u = (I - lower)^-1 rhs, with query rows interleaved.
                #pragma unroll
                for (uint j=0; j<32; ++j)
                    if (j%4!=3)
                        u += lower[(start+lane)*32+j]*simd_broadcast(u, ushort(j));
                if (lane%4==3 && t<T) out[pos*V+v] = Out(u);
                float a = u*f[2];
                #pragma unroll
                for (uint r=0; r<R; ++r) s[r] *= f[3];
                #pragma unroll
                for (uint j=0; j<32; ++j) if (j%4!=3) {
                    float weight = simd_broadcast(a, ushort(j));
                    #pragma unroll
                    for (uint r=0; r<R; ++r) {
                        uint d = r*32+lane;
                        if (d<D) s[r] += weight*float(rows[(start+j)*D+d]);
                    }
                }
            }
            #pragma unroll
            for (uint r=0; r<R; ++r) {
                uint d = r*32+lane;
                if (d<D) final[(bh*D+d)*V+v] = s[r];
            }
        """,
    )


def _chunk_delta(q, k, v, g, beta, state):
    b, t, h, d = q.shape
    width, chunks = v.shape[-1], (t + 7) // 8
    rows = mx.concatenate([k, q[..., None, :]], -2).swapaxes(1, 2)
    if t % 8:
        rows = mx.pad(rows, [(0, 0), (0, 0), (0, 8 - t % 8), (0, 0), (0, 0)])
    rows = mx.contiguous(rows.reshape(b * h * chunks, 32, d))
    # The model's BF16 operands are exactly representable in TF32. Normalize
    # *after* the Gram product. Split arbitrary FP32 inputs into high and
    # residual parts to avoid reduced-precision products on M5.
    z = rows.astype(mx.float32)
    if rows.dtype == mx.float32:
        hi = (z.view(mx.uint32) & 0xFFFFE000).view(mx.float32)
        lo = z - hi
        correction = mx.matmul(lo, hi.swapaxes(-1, -2))
        gram = (
            mx.matmul(hi, hi.swapaxes(-1, -2))
            + correction
            + correction.swapaxes(-1, -2)
        )
    else:
        gram = mx.matmul(z, z.swapaxes(-1, -2))
    dims = [("C", chunks), ("T", t), ("H", h), ("D", d)]
    lower, factors = _wy_factors()(
        inputs=[gram, g, beta],
        template=dims,
        grid=(chunks * 1024, h, b),
        threadgroup=(256, 1, 1),
        output_shapes=[gram.shape, (len(rows), 32, 4)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return _wy_kernel()(
        inputs=[rows, v, lower, factors, state],
        template=[*dims, ("V", width), ("Out", v.dtype)],
        grid=(width * 32, h, b),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, h, width), state.shape],
        output_dtypes=[v.dtype, mx.float32],
    )


def delta_product(q, k, v, g, beta, state):
    b, t, h, d = q.shape
    width = v.shape[-1]
    if (
        k.shape != (b, t, h, 3, d)
        or v.shape != (b, t, h, 3, width)
        or g.shape != (b, t, h)
        or beta.shape != (b, t, h, 3)
        or state.shape != (b, h, d, width)
    ):
        raise ValueError("invalid three-step delta product shapes")
    if t >= 16:
        return _chunk_delta(q, k, v, g, beta, state)
    return _delta_kernel()(
        inputs=[q, k, v, g, beta, state],
        template=[("K", d), ("H", h), ("V", width), ("T", v.dtype)],
        grid=(b * h * width * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(b, t, h, width), state.shape],
        output_dtypes=[v.dtype, mx.float32],
    )


@lru_cache(None)
def _fp8_book():
    return mx.from_fp8(mx.arange(256).astype(mx.uint8), mx.float32)


def clear_constants():
    # Cached arrays retain their creating MLX stream (notably in the server).
    for constant in (_paley, _signs, _fp8_book, mixed_shifts):
        constant.cache_clear()


def _cache_args(x):
    if isinstance(x, tuple):
        return list(x)
    return [x, mx.ones((1,))]


def _read_cache(name, width):
    return f"""(FP8 ? lut[uint({name}[key*D+d])] * {name}_scale[key*(D/{width})+d/{width}]
                   : float({name}[key*D+d]))"""


@lru_cache(None)
def _index_kernel():
    return mx.fast.metal_kernel(
        name="nano_index_scores",
        input_names=["q", "k", "k_scale", "lut", "weights", "cursor"],
        output_names=["scores"],
        source=f"""
            uint lane = thread_position_in_grid.x % 32;
            uint j = thread_position_in_grid.x / 32;
            uint row = thread_position_in_grid.y;
            uint key = (row / q_shape[1]) * k_shape[1] + j;
            uint count = cursor[0] + q_shape[1];
            if (j > cursor[0] + row%q_shape[1]) {{
                if (!lane) scores[row*count+j] = -INFINITY;
                return;
            }}
            float dot[H] = {{0}};
            for (uint d=lane; d<D; d+=32) {{
                float val = {_read_cache("k", "D")};
                #pragma unroll
                for (uint h=0; h<H; ++h)
                    dot[h] += val * float(q[(row*H+h)*D+d]);
            }}
            float sum = 0;
            #pragma unroll
            for (uint h=0; h<H; ++h)
                sum += max(0.f,simd_sum(dot[h])) * weights[row*H+h];
            if (!lane) scores[row*count+j] = sum;
        """,
    )


def _prefix(cache, start, end):
    if not isinstance(cache, tuple):
        return cache[:, start:end].astype(mx.float32)
    codes, scales = (v[:, start:end] for v in cache)
    values = mx.from_fp8(codes, mx.float32).reshape(*scales.shape, -1)
    return (values * scales[..., None]).reshape(codes.shape)


@lru_cache(None)
def _reduce_scores():
    return mx.fast.metal_kernel(
        name="nano_index_reduce",
        input_names=["dots", "weights", "offset"],
        output_names=["scores"],
        source="""
            uint i = thread_position_in_grid.x;
            uint n = dots_shape[3], t = dots_shape[1];
            uint key = i%n, row = i/n;
            float sum = 0;
            #pragma unroll
            for (uint h=0; h<H; ++h)
                sum += max(0.f, dots[(row*H+h)*n+key])*weights[row*H+h];
            scores[i] = key + offset[0] <= offset[1] + row%t ? sum : -INFINITY;
        """,
    )


def _index_scores(q, keys, weights, position):
    b, t, h, d = q.shape
    n = position + t
    if t <= 4:
        return _index_kernel()(
            inputs=[
                q,
                *_cache_args(keys),
                _fp8_book(),
                weights,
                mx.array([position], mx.uint32),
            ],
            template=[("D", d), ("H", h), ("FP8", isinstance(keys, tuple))],
            grid=(32 * n, b * t, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, t, n)],
            output_dtypes=[mx.float32],
        )[0]
    query = q.astype(mx.float32).reshape(b, t * h, d)
    # Bound both the expanded FP8 keys and the per-head dot products.
    # Mask against absolute positions, including the last ragged key tile.
    width = max(1, min(8192, (1 << 20) // (b * d), (3 << 18) // (b * t * h)))
    parts = []
    for start in range(0, n, width):
        end = min(n, start + width)
        bank = _prefix(keys, start, end)
        dots = mx.matmul(query, bank.swapaxes(1, 2)).reshape(b, t, h, end - start)
        scores = _reduce_scores()(
            inputs=[dots, weights, mx.array([start, position], mx.uint32)],
            template=[("H", h)],
            grid=(b * t * (end - start), 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b, t, end - start)],
            output_dtypes=[mx.float32],
        )[0]
        parts.append(scores)
        if n > width:
            # A ready score tensor does not guarantee MLX has retired its
            # expanded keys and dot products. Drain groups of three tiles
            # before reusing their workspace or allocating partition indices.
            mx.async_eval(scores)
            if len(parts) % 3 == 0 or end == n:
                mx.synchronize()
    if len(parts) == 1:
        return parts[0]
    return mx.concatenate(parts, -1)


def index_topk(q, keys, weights, position, topk):
    """Partition only visible scores. Bound scratch across query and key axes."""
    b, t, h, d = q.shape
    n = position + t
    if n <= topk:
        return None
    data = _cache_args(keys)[0]
    if data.shape[1] < n or data.shape[-1] != d or weights.shape != (b, t, h):
        raise ValueError("invalid index cache shape")
    # Leave room for partition indices, key tiles and FP32 reductions.
    chunk = max(1, min(128 if n <= 4096 else 64, (3 << 18) // (b * n)))
    parts = []
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        if position + end <= topk:
            winners = mx.broadcast_to(
                mx.arange(topk, dtype=mx.uint32), (b, end - start, topk)
            )
        else:
            scores = _index_scores(
                q[:, start:end], keys, weights[:, start:end], position + start
            )
            order = mx.argpartition(-scores, kth=topk, axis=-1)
            winners = mx.contiguous(order[..., :topk])
            del scores, order
        if t > chunk:
            # Retire the partition workspace before the next query chunk.
            mx.async_eval(winners)
            mx.synchronize()
        parts.append(winners)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


@lru_cache(None)
def _shared_attention_kernel():
    """One token per threadgroup. Reuse the selected rows across all 16 heads."""

    def load(name):
        # Align E4M3 bits with binary16 and fold the exponent bias into
        # the block scale. This avoids a dependent table load per element.
        return f"""(FP8 ? float(as_type<half>(ushort(((ushort({name}[key*D+d])&127)<<7) | ((ushort({name}[key*D+d])&128)<<8)))) *
                (256.f * {name}_scale[key*(D/BLOCK)+d/BLOCK]) : float({name}[key*D+d]))"""

    return mx.fast.metal_kernel(
        name="nano_shared_sparse_mqa",
        compile_options={"math_mode": "fast"},
        input_names=["q", "k", "k_scale", "v", "v_scale", "lut", "ids", "cursor"],
        output_names=["out"],
        source=f"""
        constexpr uint BK = G*8, W = D/G, R = W/8, HEADS = 16/G;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid%32, group = tid/32;
        uint row = threadgroup_position_in_grid.x;
        uint batch = row/q_shape[1], end = cursor[0] + row%q_shape[1] + 1;
        bool ranked = end > ids_shape[2];
        uint count = ranked ? ids_shape[2] : end;
        // Lane coordinates of two adjacent elements in an 8x8 fragment.
        uint r = ((lane>>2)&4) + ((lane>>1)&3);
        uint c = ((lane>>2)&2)*2 + (lane&1)*2;
        uint offset = (row*16+r)*D + group*W+c;
        threadgroup float query[16*D], prob[16][BK], scale[16];
        for (uint i=tid; i<16*D; i+=G*32)
            query[i] = float(q[row*16*D+i])*rsqrt(float(D));
        simdgroup_float8x8 O[2][R];
        float peak[HEADS], mass[HEADS];
        #pragma unroll
        for (uint h=0; h<HEADS; ++h) {{
            peak[h] = -1.e30f;
            mass[h] = 0;
        }}
        #pragma unroll
        for (uint h=0; h<2; ++h) {{
            #pragma unroll
            for (uint i=0; i<R; ++i)
                O[h][i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base=0; base<count; base+=BK) {{
            // Each SIMD group gathers eight complete keys and multiplies
            // them by both eight-head query blocks before the next load.
            uint p = base + group*8+r;
            uint idx = p<count ? (ranked ? ids[row*count+p] : p) : end;
            uint key = batch*k_shape[1]+idx;
            simdgroup_float8x8 S[2];
            S[0] = S[1] = make_filled_simdgroup_matrix<float,8,8>(0.f);
            #pragma clang loop unroll_count(16)
            for (uint i=0; i<D; i+=8) {{
                simdgroup_float8x8 K;
                #pragma unroll
                for (uint j=0; j<2; ++j) {{
                    uint d = i+c+j;
                    K.thread_elements()[j] = idx<end ? {load("k")} : 0.f;
                }}
                #pragma unroll
                for (uint h=0; h<2; ++h) {{
                    simdgroup_float8x8 Q;
                    simdgroup_load(Q, query+h*8*D+i, D, ulong2(0), true);
                    simdgroup_multiply_accumulate(S[h],K,Q,S[h]);
                }}
            }}
            #pragma unroll
            for (uint h=0; h<2; ++h) {{
                #pragma unroll
                for (uint j=0; j<2; ++j)
                    prob[h*8+c+j][group*8+r] = idx<end ? S[h].thread_elements()[j] : -1.e30f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Reassign whole softmax rows to SIMD groups. Keep one peak
            // and denominator per head across all selected key blocks.
            #pragma unroll
            for (uint h=0; h<HEADS; ++h) {{
                uint head = group*HEADS+h;
                float scores[BK/32], next = peak[h];
                #pragma unroll
                for (uint j=0; j<BK/32; ++j) {{
                    scores[j] = prob[head][lane+32*j];
                    next = max(next,scores[j]);
                }}
                next = simd_max(next);
                float a = exp(peak[h]-next), sum = 0;
                #pragma unroll
                for (uint j=0; j<BK/32; ++j) {{
                    float value = scores[j] > -1.e30f ? exp(scores[j]-next) : 0.f;
                    prob[head][lane+32*j] = value;
                    sum += value;
                }}
                mass[h] = mass[h]*a + simd_sum(sum);
                peak[h] = next;
                if (!lane) scale[head] = a;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint h=0; h<2; ++h) {{
                float a = scale[h*8+r];
                #pragma unroll
                for (uint i=0; i<R; ++i) {{
                    O[h][i].thread_elements()[0] *= a;
                    O[h][i].thread_elements()[1] *= a;
                }}
            }}
            // Shard the value dimension across groups. Every selected
            // value is loaded once and contributes to all sixteen heads.
            #pragma clang loop unroll_count(2)
            for (uint s=0; s<BK/8; ++s) {{
                uint p = base+s*8+r;
                uint idx = p<count ? (ranked ? ids[row*count+p] : p) : end;
                uint key = batch*k_shape[1]+idx;
                simdgroup_float8x8 P[2];
                simdgroup_load(P[0],&prob[0][s*8],BK);
                simdgroup_load(P[1],&prob[8][s*8],BK);
                #pragma unroll
                for (uint i=0; i<R; ++i) {{
                    simdgroup_float8x8 V;
                    #pragma unroll
                    for (uint j=0; j<2; ++j) {{
                        uint d = group*W+i*8+c+j;
                        V.thread_elements()[j] = idx<end ? {load("v")} : 0.f;
                    }}
                    #pragma unroll
                    for (uint h=0; h<2; ++h)
                        simdgroup_multiply_accumulate(O[h][i],P[h],V,O[h][i]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
        if (!lane) {{
            #pragma unroll
            for (uint h=0; h<HEADS; ++h) scale[group*HEADS+h] = 1.f/mass[h];
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint h=0; h<2; ++h) {{
            float inv = scale[h*8+r];
            #pragma unroll
            for (uint i=0; i<R; ++i) {{
                out[offset+h*8*D+i*8] = T(O[h][i].thread_elements()[0]*inv);
                out[offset+h*8*D+i*8+1] = T(O[h][i].thread_elements()[1]*inv);
            }}
        }}
        """,
    )


@lru_cache(None)
def _attention_kernel(*, factory=None):
    # One threadgroup per query head. Each SIMD group computes an online
    # partial softmax, then group zero combines the partials in shared memory.
    return (factory or mx.fast.metal_kernel)(
        name="nano_sparse_mqa",
        input_names=["q", "k", "k_scale", "v", "v_scale", "lut", "ids", "cursor"],
        output_names=["out"],
        source=f"""
            constexpr uint R = (D+31)/32;
            uint tid = thread_position_in_threadgroup.x;
            uint lane = tid%32, group = tid/32;
            uint head = threadgroup_position_in_grid.x, row = head/H;
            uint batch = row/q_shape[1], end = cursor[0] + row%q_shape[1] + 1;
            bool ranked = SPARSE && end > ids_shape[2];
            uint count = ranked ? ids_shape[2] : end;
            float query[R], acc[R] = {{0}};
            #pragma unroll
            for (uint r=0; r<R; ++r) {{
                uint d = r*32+lane;
                query[r] = d<D ? float(q[head*D+d])*rsqrt(float(D)) : 0;
            }}
            float peak = -INFINITY, mass = 0;
            for (uint p=group; p<count; p+=G) {{
                uint j = ranked ? ids[row*count+p] : p;
                if (j>=end) continue;
                uint key = batch*k_shape[1]+j;
                float dot = 0;
                #pragma unroll
                for (uint r=0; r<R; ++r) {{
                    uint d = r*32+lane;
                    if (d<D) dot += query[r] * {_read_cache("k", "BLOCK")};
                }}
                float score = simd_sum(dot), next = max(peak,score);
                float a = exp(peak-next), b = exp(score-next);
                mass = mass*a+b;
                peak = next;
                #pragma unroll
                for (uint r=0; r<R; ++r) {{
                    uint d = r*32+lane;
                    if (d<D) acc[r] = a*acc[r] + b*{_read_cache("v", "BLOCK")};
                }}
            }}
            threadgroup float partial[G][R][32];
            threadgroup float2 stats[G];
            if (!lane) stats[group] = float2(peak,mass);
            #pragma unroll
            for (uint r=0; r<R; ++r) partial[group][r][lane] = acc[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (group) return;
            float maxval = stats[0].x;
            for (uint i=1; i<G; ++i) maxval = max(maxval,stats[i].x);
            float denom = 0, sum[R] = {{0}};
            for (uint i=0; i<G; ++i) {{
                float a = exp(stats[i].x-maxval);
                denom += a * stats[i].y;
                #pragma unroll
                for (uint r=0; r<R; ++r) sum[r] += a*partial[i][r][lane];
            }}
            #pragma unroll
            for (uint r=0; r<R; ++r) {{
                uint d = r*32+lane;
                if (d<D) out[head*D+d] = T(sum[r]/denom);
            }}
        """,
    )


def sparse_mqa(q, keys, values, position=0, indices=None, cursor=None):
    """Single K/V head, no rotary encoding. Read selected cache rows in place."""
    b, t, h, d = q.shape
    k, v = _cache_args(keys), _cache_args(values)
    fp8 = isinstance(keys, tuple)
    if (
        k[0].shape != v[0].shape
        or k[0].shape[0] != b
        or k[0].shape[-1] != d
        or k[0].shape[1] < position + t
        or fp8 != isinstance(values, tuple)
    ):
        raise ValueError("incompatible K/V cache")
    if indices is not None and indices.shape[:2] != (b, t):
        raise ValueError("incompatible sparse attention indices")
    if indices is None and t > 1 and cursor is None:
        # MLX aligns the last query with the last key for "causal". Slice
        # away unused cache capacity, including on a resumed prompt.
        end = position + t
        query = q.swapaxes(1, 2).astype(mx.float32)
        k_t = _prefix(keys, 0, end)[:, None]
        v_t = _prefix(values, 0, end)[:, None]
        # The M5 tensor path can round FP32 operands to TF32. For FP32
        # callers request the full-precision vector path (<=32 queries per
        # KV head). The model's BF16 prefill uses the full FlashAttention tile.
        vector = q.dtype == mx.float32 and d in (64, 96, 128, 192, 256, 512)
        step = max(1, 32 // h) if vector else t
        parts = []
        for start in range(0, t, step):
            stop = min(t, start + step)
            parts.append(
                mx.fast.scaled_dot_product_attention(
                    query[:, :, start:stop],
                    k_t[:, :, : position + stop],
                    v_t[:, :, : position + stop],
                    scale=d**-0.5,
                    mask="causal",
                )
            )
        return mx.concatenate(parts, 2).swapaxes(1, 2).astype(q.dtype)
    ids = (
        mx.zeros((1, 1, 1), mx.uint32) if indices is None else indices.astype(mx.uint32)
    )
    groups = 8 if d == 256 or position + t >= 64 else 1
    block = d // k[1].shape[-1] if fp8 else d
    shared = indices is not None and t > 1 and h == 16 and d in (128, 256)
    fn = _shared_attention_kernel() if shared else _attention_kernel()
    if shared:
        groups = 16
    threads = groups * 32 * (1 if shared else h)
    return fn(
        inputs=[
            q,
            *k,
            *v,
            _fp8_book(),
            ids,
            mx.array([position], mx.uint32) if cursor is None else cursor,
        ],
        template=[
            ("D", d),
            ("H", h),
            ("G", groups),
            ("SPARSE", indices is not None),
            ("FP8", fp8),
            ("BLOCK", block),
            ("T", q.dtype),
        ],
        grid=(b * t * threads, 1, 1),
        threadgroup=(groups * 32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
