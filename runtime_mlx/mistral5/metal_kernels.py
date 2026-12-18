"""Metal kernels for the little-endian Nano bundles. All reductions use FP32."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx
import numpy as np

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
def _paley_kernel():
    return mx.fast.metal_kernel(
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
def _rotate12_kernel():
    # 64 to 512 lanes handle all 12 Paley columns together. The first five
    # Sylvester levels stay in registers and only the last levels use SRAM.
    return mx.fast.metal_kernel(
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
def _projection(rate, rows, n, count, offset, unpack, activate, short, paired, grouped):
    """One SIMD group per row in GEMV, or one lane per eight weights in GEMM prep."""
    if n % 8:
        raise ValueError("packed rows must contain complete eight-column groups")
    args, bind = _bindings(count, offset, rows, n, rate)
    body, indices = _unpack(rate, n)
    entries = (
        4096 if rate in _PERIODS else 16 if rate == "mxfp4" else 1 << int(rate[2:])
    )
    vals = [f"tg_scalar_lut[{idx}]" for idx in indices]
    if paired:
        body, vals = _pairs(rate, body)
    stock = rate == "mxfp4"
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
        threadgroup half tg_scalar_lut[4096];
        for (uint j=tid; j<{entries}u; j+=512u) tg_scalar_lut[j] = book[j];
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
        constexpr uint N = {n}, M = {rows}, STRIDE = {_row_bytes(rate, n)};
    """
    if unpack:
        # Keep the codebook values in half. Output scales are applied after
        # matmul to avoid rounding each scaled weight a second time.
        finish = f"""
            uint i = thread_position_in_grid.x;
            uint row = i / (N/8), col = (i % (N/8))*8;
            if (row >= M) return;
            auto row_data = raw + row * STRIDE;
            {body}
            auto dst = reinterpret_cast<device half4*>(out + (route*M+row)*N + col);
            dst[0] = half4({",".join(vals[:4])}) {"* half(factor)" if stock else ""};
            dst[1] = half4({",".join(vals[4:])}) {"* half(factor)" if stock else ""};
            if (!col) gain[route*M+row] = {"1.0f" if stock else "float(scale[row])"};
        """
        inputs, outputs = args + ["book"], ["out", "gain"]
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
            float z = float(T(16.0f * tanh(float(T(sum)) / 16.0f)));
            sum = max(z,0.0f) * max(z,0.0f);
        """
            if activate
            else ""
        )
        # Speculative verification reuses the packed row for all candidate
        # tokens. Preserve the lane order of a single-token projection.
        vectors = "1" if count and not grouped else "BATCH"
        index = "route*B+token"
        if grouped:
            index = "((group >> (8*token)) & 255u) - 1u"
        mk = f"({index}) / REPEAT"
        weight_decl = " ".join(
            f"float4 w{j // 4} = float4({','.join(vals[j : j + 4])});"
            for j in range(0, step, 4)
        )
        products = " + ".join(f"dot(vec4[{j}],w{j})" for j in range(step // 4))
        finish = f"""
            constexpr uint B={vectors};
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
    return mx.fast.metal_kernel(
        name=f"nano_{rate}_{'unpack' if unpack else 'gemv'}",
        input_names=inputs,
        output_names=outputs,
        source=setup + finish,
        compile_options={"math_mode": "fast"},
    )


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
    )
    if x is None:
        return kernel(
            inputs=inputs,
            grid=((rows * n // 8 + 511) // 512 * 512, count or 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(count or 1, rows, n), (count or 1, rows)],
            output_dtypes=[mx.float16, mx.float32],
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
        grid=((rows + 15) // 16 * 512, grid_y, 1),
        threadgroup=(512, 1, 1),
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
    if x.dtype != mx.float32 and x.size // n >= 16 and not short:
        # Bound the unpacked tiles. Accumulate before the per-row scale in
        # FP32: squared-ReLU outliers at the start of the prompt can exceed
        # 65504 in W2 and poison the draft attention cache.
        blocks = []
        tile = max(1, (1 << 23) // n)
        for start in range(0, rows, tile):
            end = min(start + tile, rows)
            part = {key: p[key][start:end] for key in ("codes", "scales")}
            w, scale = _apply(part, table, p["rate"], end - start, n)
            prod = mx.matmul(z, w[0].astype(mx.float32).T)
            out = (prod.astype(mx.float32) * scale[0]).astype(x.dtype)
            blocks.append(out)
        return mx.concatenate(blocks, axis=-1)
    y = _apply(p, table, p["rate"], rows, n, x=z, dtype=x.dtype, short=short)
    return y.reshape(*x.shape[:-1], rows)


def clamped_relu2(x, *, routed=False):
    z = 16 * mx.tanh(x.astype(mx.float32) / 16)
    if routed:
        z = z.astype(x.dtype).astype(mx.float32)
    return mx.square(mx.maximum(z, 0)).astype(x.dtype)


@lru_cache(None)
def _input_kernel():
    # A SIMD group spans one 32-element E4M3 block. The clamp to 448
    # is implicit in the upward-rounded scale. rint uses ties-to-even.
    return mx.fast.metal_kernel(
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


def _prefill(x, records, ids, rate, table, inter, quantize):
    """Group by expert. Decode each active matrix once, never once per hit.

    Sort by occupancy to bound padding. Materialize at most eight experts'
    weights at once, even on a 512-token prefill touching the whole bank.
    """
    dim, k = x.shape[-1], ids.shape[-1]
    # Round W1 after inversion before the routed BF16/FP8 boundary.
    fold = quantize and x.dtype == mx.bfloat16 and rate in _PERIODS
    z = (fp8_round(x) if fold else _inputs(x, rate, quantize)).reshape(-1, dim)
    order = np.argsort(ids.ravel(), kind="stable")
    experts, counts = np.unique(ids, return_counts=True)
    starts = counts.cumsum() - counts
    groups = np.argsort(-counts)
    outputs, restore = [], []
    for start in range(0, len(groups), 8):
        group = groups[start : start + 8]
        batch = [records[int(experts[j])] for j in group]
        slots = np.full((len(group), counts[group[0]]), -1, np.int32)
        for row, j in enumerate(group):
            slots[row, : counts[j]] = order[starts[j] : starts[j] + counts[j]]

        def matmul(a, m, n, offset, batch=batch):
            w, gain = _apply(batch, table, rate, m, n, offset=offset)
            if fold:
                w = rotate(w.astype(mx.float32) * gain[..., None], inverse=True)
                w = w.astype(mx.bfloat16)
            # W2 can exceed the FP16 range even before applying the gain.
            prod = mx.matmul(
                a.astype(mx.float32), w.astype(mx.float32).swapaxes(-1, -2)
            )
            if not fold:
                prod = prod * gain[:, None, :]
            return prod.astype(x.dtype)

        first = matmul(z[mx.array(slots.clip(min=0) // k)], inter, dim, 0)
        active = clamped_relu2(first, routed=True)
        hidden = fp8_round(active) if fold else _inputs(active, rate, quantize)
        out = matmul(hidden, dim, inter, _matrix_bytes(rate, inter, dim))
        valid = np.flatnonzero(slots.ravel() >= 0)
        out = out.reshape(-1, dim)[mx.array(valid, mx.int32)]
        mx.eval(out)
        outputs.append(out)
        restore.append(slots.ravel()[valid])
    return mx.concatenate(outputs)[
        mx.array(np.argsort(np.concatenate(restore)), mx.int32)
    ]


@lru_cache(None)
def _two_matrix(rate, count):
    """One group per active expert. Keep all 4096 intermediate values in SRAM."""
    dim, inter = 768, 4096
    args, bind = _bindings(count, 0, inter, dim, rate)
    up, indices = _unpack(rate, dim)
    up, vals, step = _register_rotation(
        up, [f"tg_scalar_lut[{idx}]" for idx in indices], dim
    )
    down, indices = _unpack(rate, inter)
    vals2 = [f"float(tg_scalar_lut[{idx}])" for idx in indices]
    dot1 = "+".join(
        f"dot(vec4[{i // 4}],float4({','.join(vals[i : i + 4])}))"
        for i in range(0, step, 4)
    )
    dot2 = "+".join(
        f"dot(vec4[{i // 4}],float4({','.join(vals2[i : i + 4])}))" for i in (0, 4)
    )
    return mx.fast.metal_kernel(
        name=f"nano_pair_{rate}",
        input_names=["x", "book", "signs"] + args,
        output_names=["out"],
        source=f"""
            constexpr uint N = {dim}, M = {inter};
            uint tid = thread_position_in_threadgroup.x;
            uint route = threadgroup_position_in_grid.y;
            uint lane = tid%32;
            threadgroup half tg_scalar_lut[4096];
            threadgroup float hidden[M];
            for (uint i=tid; i<4096; i+=NT) tg_scalar_lut[i] = book[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {bind}
            auto vec4 = reinterpret_cast<const device float4*>(x+(route/REPEAT)*N+lane*{step});
            for (uint row=tid/32; row<M; row+=NT/32) {{
                auto row_data = raw + row*{_row_bytes(rate, dim)}u;
                uint col = lane*{step};
                {up}
                float sum = simd_sum({dot1});
                if (!lane) {{
                    float z = max(0.f,float(T(16.f*tanh(float(T(sum))/16.f))));
                    hidden[row] = float(T(z*z));
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i=tid; i<M; i+=NT) {{
                float z = hidden[i];
                float peak = simd_max(z)/448.0f;
                float s = as_type<float>((as_type<uint>(peak)+0x7fffffu)&0x7f800000u);
                float step = max(as_type<float>(as_type<uint>(z)&0x7f800000u)/8.f,
                                 s==0 ? 1.f : s/512.f);
                hidden[i] = rint(z/step)*step * signs[i];
            }}
            for (uint step=1; step<M; step*=2) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i=tid; i<M/2; i+=NT) {{
                    uint j = (i/step)*(step*2) + i%step;
                    float a=hidden[j], b=hidden[j+step];
                    hidden[j]=a+b;
                    hidden[j+step]=a-b;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto w2 = raw + {_matrix_bytes(rate, inter, dim)}u;
            auto scale2 = reinterpret_cast<const device half*>(w2+{dim * _row_bytes(rate, inter)}u);
            for (uint row=tid/32; row<N; row+=NT/32) {{
                auto row_data = w2+row*{_row_bytes(rate, inter)}u;
                float acc = 0;
                for (uint col=lane*8; col<M; col+=256) {{
                    {down}
                    auto vec4 = reinterpret_cast<const threadgroup float4*>(hidden+col);
                    acc += {dot2};
                }}
                float sum = simd_sum(acc)*float(scale2[row])/64.f;
                if (!lane) out[route*N+row] = T(sum);
            }}
        """,
    )


def _pair(x, batch, table, rate, repeat):
    nt = 1024
    return _two_matrix(rate, len(batch))(
        inputs=[x, table.astype(mx.float16), _signs(4096, 0), *batch],
        template=[("T", mx.bfloat16), ("NT", nt), ("REPEAT", repeat)],
        grid=(nt, len(batch), 1),
        threadgroup=(nt, 1, 1),
        output_shapes=[(len(batch), 768)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(None)
def _route_groups():
    # Four one-based route indices fit in one word. Only the first route
    # for an expert runs the two projections. No readback during mx.compile.
    return mx.fast.metal_kernel(
        name="nano_route_groups",
        input_names=["ids"],
        output_names=["groups"],
        source="""
            uint i = thread_position_in_grid.x;
            uint earlier = 0;
            for (uint j=0; j<i; ++j) earlier += ids[i] == ids[j];
            uint word = 0;
            if (!(earlier % 4)) {
                uint shift = 0;
                for (uint j=i; j<R && shift<32; ++j) {
                    if (ids[i] == ids[j]) {
                        word |= (j+1) << shift;
                        shift += 8;
                    }
                }
            }
            groups[i] = word;
        """,
    )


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
    """One output per route. Reuse each decoded row across up to four tokens."""
    resident = isinstance(records, mx.array)
    if not resident:
        ids = np.asarray(ids, dtype=np.int32)
    dim, top = x.shape[-1], ids.shape[-1]
    if ids.shape[:-1] != x.shape[:-1] or not 0 < top <= 16:
        raise ValueError("invalid expert routing shape")
    if not ids.size or not dim or not inter:
        raise ValueError("empty expert input")
    # For sparsely routed prompts, materializing both 3M-weight matrices per
    # hit costs more than reading the packed rows directly. Use GEMM only
    # once the batch offers meaningful reuse of each expert.
    if x.size // dim >= 16 and ids.size >= 16 * len(np.unique(np.asarray(ids))):
        out = _prefill(x, records, np.asarray(ids), rate, table, inter, quantize)
        return out.reshape(*ids.shape, dim)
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
            groups = _route_groups()(
                inputs=[ids],
                template=[("R", ids.size)],
                grid=(ids.size, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(ids.size,)],
                output_dtypes=[mx.uint32],
            )[0]
        out = project(z, records, top, groups)
    elif grouped:
        parts, order = [], []
        for inputs, batch, groups, positions in _record_groups(z, records, ids):
            parts.append(project(inputs, batch, 1, groups))
            order.extend(positions)
        out = mx.concatenate(parts)[mx.array(np.argsort(order), mx.int32)]
    else:
        parts = []
        step = 16 // top
        for i in range(0, len(z), step):
            batch = [records[int(e)] for e in ids.reshape(-1, top)[i : i + step].flat]
            if step > 1 and len(z) > 1 and up and dim == 768 and inter == 4096:
                parts.append(_pair(z[i : i + step], batch, table, rate, top))
            else:
                parts.append(project(z[i : i + step], batch, top))
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts)
    return out.reshape(*ids.shape, dim)


@lru_cache(None)
def _plain_kernel():
    # MLX may select a different matrix multiply when verifying four
    # tokens. Match the dot product order even for FP32 router logits.
    return mx.fast.metal_kernel(
        name="nano_plain",
        input_names=["x", "w"],
        output_names=["out"],
        source="""
        uint row=thread_position_in_grid.x/32;
        uint lane=thread_position_in_grid.x%32;
        float sum[B]={0};
        for(uint j=lane*4;j<N;j+=128){
            auto p=w+row*N+j;
            float4 weight=float4(p[0],p[1],p[2],p[3]);
            #pragma unroll
            for(uint t=0;t<B;t++){
                auto a=x+t*N+j;
                sum[t]+=dot(weight,float4(a[0],a[1],a[2],a[3]));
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
            template=[("M", m), ("N", n), ("B", x.size // n), ("T", dtype)],
            grid=(32 * m, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*x.shape[:-1], m)],
            output_dtypes=[dtype],
        )[0]
    return x.astype(dtype) @ w.astype(dtype).T


@lru_cache(None)
def _route_kernel():
    return mx.fast.metal_kernel(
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
def _read_kernel():
    return mx.fast.metal_kernel(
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
def _gdp_fused_kernel():
    # Each group advances one head. Each SIMD group retains four value
    # columns for the entire chunk. Convolution, updates, gate and RMS
    # normalization never write temporary activations to device memory.
    return mx.fast.metal_kernel(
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
        float s[4][4];
        #pragma unroll
        for (uint r=0;r<4;r++)
            for (uint c=0;c<4;c++)
                s[r][c]=state[(bh*K+r*32+lane)*V+group+16*c];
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
                    float err=(work[4*K+step*V+group+16*c]-simd_sum(sum))*coef;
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
                uint i=group+16*c;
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
                for (uint r=0;r<4;r++) for(uint c=0;c<4;c++)
                    new_state[((dst*H+h)*K+r*32+lane)*V+group+16*c]=s[r][c];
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


def index_topk(q, keys, weights, position, topk):
    """Weighted ReLU scores, with chronological tie breaking even at zero."""
    b, t, h, d = q.shape
    n = position + t
    if n <= topk:
        return None
    args = _cache_args(keys)
    fp8 = isinstance(keys, tuple)
    if args[0].shape[1] < n or args[0].shape[-1] != d or weights.shape != (b, t, h):
        raise ValueError("invalid index cache shape")
    # At million-token contexts a full [512, length] sort alone consumes
    # gigabytes. Limit each score matrix to 32 MiB and keep only the winners.
    chunk = max(1, (8 << 20) // (b * n))
    if t > chunk:
        parts = []
        for start in range(0, t, chunk):
            end = min(start + chunk, t)
            winners = index_topk(
                q[:, start:end], keys, weights[:, start:end], position + start, topk
            )
            if winners is None:
                winners = mx.broadcast_to(
                    mx.arange(topk, dtype=mx.uint32), (b, end - start, topk)
                )
            mx.eval(winners)
            parts.append(winners)
        return mx.concatenate(parts, axis=1)
    scores = _index_kernel()(
        inputs=[q, *args, _fp8_book(), weights, mx.array([position], mx.uint32)],
        template=[("D", d), ("H", h), ("FP8", fp8)],
        grid=(32 * n, b * t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, t, n)],
        output_dtypes=[mx.float32],
    )[0]
    return mx.contiguous(mx.argsort(-scores, axis=-1)[..., :topk])


@lru_cache(None)
def _attention_kernel():
    # One threadgroup per query head. Each SIMD group computes an online
    # partial softmax, then group zero combines the partials in shared memory.
    return mx.fast.metal_kernel(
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
    ids = (
        mx.zeros((1, 1, 1), mx.uint32) if indices is None else indices.astype(mx.uint32)
    )
    groups = 8 if d == 256 or position + t >= 64 else 1
    block = d // k[1].shape[-1] if fp8 else d
    return _attention_kernel()(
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
        grid=(b * t * h * groups * 32, 1, 1),
        threadgroup=(groups * 32, 1, 1),
        output_shapes=[q.shape],
        output_dtypes=[q.dtype],
    )[0]
