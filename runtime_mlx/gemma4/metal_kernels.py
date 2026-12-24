"""Shared dispatches for MLX and the single-encoder Metal 4 execution plan."""

from functools import lru_cache
from math import prod

import mlx.core as mx
import numpy as np

from . import PERIODS, TRELLIS_RATES, VERIFY_K
from .layout import block_size, layout, offsets, row_bits

BF, F, U = mx.bfloat16, mx.float32, mx.uint32


@lru_cache(256)
def _compiled(name, inputs, outputs, source):
    return mx.fast.metal_kernel(
        name=name, input_names=list(inputs), output_names=list(outputs), source=source
    )


class Ops:
    """Every dispatch has the same sources, grid and numeric types in both modes."""

    def __init__(self, plan=None):
        self.plan = plan

    def call(
        self,
        name,
        inputs,
        source,
        shape,
        dtype=BF,
        *,
        grid=None,
        threads=256,
        dest=None,
        extra=(),
        **params,
    ):
        names = tuple(f"a{i}" for i in range(len(inputs)))
        outputs = ("out",) + tuple(f"out{i + 1}" for i in range(len(extra)))
        specs = [(shape, dtype), *extra]
        grid = grid or prod(shape)
        grid = (grid, 1, 1) if isinstance(grid, int) else grid
        name = "g4_" + name
        source = "uint i=thread_position_in_grid.x;\n" + source
        if self.plan is not None:
            result = [
                dest if j == 0 and dest is not None else self.plan.tmp(prod(s), d)
                for j, (s, d) in enumerate(specs)
            ]
            self.plan.kernel(
                {
                    "name": name,
                    "input_names": names,
                    "output_names": outputs,
                    "source": source,
                },
                [*inputs, *result],
                grid,
                threads,
                **params,
            )
        else:
            result = _compiled(name, names, outputs, source)(
                inputs=inputs,
                template=list(params.items()),
                grid=grid,
                threadgroup=(threads, 1, 1),
                output_shapes=[s for s, _ in specs],
                output_dtypes=[d for _, d in specs],
            )
        return result if extra else result[0]

    def rotate(self, x, n, t, signs):
        b = block_size(n)
        return self.call(
            "fwht",
            [x, signs],
            """
            uint lane=i%B;
            float v=float(a0[i])*a1[i%N];
            #pragma unroll
            for(uint s=1;s<min(32,B);s*=2)
                v=simd_shuffle_xor(v,ushort(s))+((lane&s)?-v:v);
            if constexpr (B>32) {
                threadgroup float stage[B];
                stage[lane]=v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float z[(B+31)/32];
                #pragma unroll
                for(uint k=0;k<B/32;k++) z[k]=stage[lane%32+k*32];
                #pragma unroll
                for(uint s=1;s<B/32;s*=2)
                    for(uint k=0;k<B/32;k+=2*s)
                        z[k]=z[k]+((lane&(s*32))?-z[k+s]:z[k+s]);
                v=z[0];
            }
            out[i]=v*rsqrt(float(B));
        """,
            (t, n),
            F,
            threads=b,
            B=b,
            N=n,
        )

    def linear(self, w, name, x, t):
        p = w.packed.get(name)
        if p is None:
            weight = w.tensors[name]
            if self.plan is None and t > VERIFY_K + 1:
                return mx.matmul(x, weight.T).astype(BF)
            m, n = weight.shape
            return self.call(
                "plain",
                [x, weight],
                """
                uint lane=i%32,r=i/32%M,b=i/32/M;
                float z=0.f;
                for(uint j=lane;j<N;j+=32) z+=float(a0[b*N+j])*float(a1[r*N+j]);
                z=simd_sum(z);
                if(!lane)out[b*M+r]=bfloat(z);
            """,
                (t, m),
                grid=t * m * 32,
                N=n,
                M=m,
            )
        m, n = p["shape"]
        rate = p["rate"]
        if rate == "q4_g64":
            if self.plan is not None:
                return self.plan.affine(x, p, t)

            if t > VERIFY_K + 1:
                return mx.quantized_matmul(
                    x,
                    p["codes"],
                    p["scales_bf16"],
                    p["biases_bf16"],
                    transpose=True,
                    group_size=64,
                    bits=4,
                ).astype(BF)
            # One vector per batch keeps verification on the decode reduction.
            args = [p[k] for k in ("codes", "scales", "biases")]
            if t > 1:
                args = [mx.broadcast_to(a, (t, *a.shape)) for a in args]
                x = x[:, None]
            return (
                mx.quantized_matmul(
                    x.astype(F), *args, transpose=True, group_size=64, bits=4
                )
                .reshape(t, m)
                .astype(BF)
            )
        z = self.rotate(x, n, t, w.sign(n, p["seed"]))
        if self.plan is None and t >= 16:
            # Decode each group of four symbols once for the whole prompt.
            # Limit the temporary BF16 matrix to about 16 MiB even for the head.
            z = z.astype(BF)
            tile = max(64, (1 << 23) // n)
            blocks = []
            for start in range(0, m, tile):
                end = min(start + tile, m)
                weight = self.call(
                    "unpack_lm",
                    [p["codes"][start:end], w.tensors["table." + rate]],
                    """
                    auto ptr = a0 + i * (BITS/2);
                    uint word = uint(ptr[0]) | (uint(ptr[1])<<8) | (uint(ptr[2])<<16);
                    if constexpr (BITS==8) word |= uint(ptr[3])<<24;
                    #pragma unroll
                    for (uint j=0;j<4;j++)
                        out[4*i+j] = bfloat(a1[(word>>(j*BITS)) & ((1u<<BITS)-1)]);
                    """,
                    (end - start, n),
                    grid=(end - start) * n // 4,
                    BITS=int(rate[-1]),
                )
                product = mx.matmul(z, weight.T)
                blocks.append(
                    (product.astype(F) * p["scales"][start:end].astype(F)).astype(BF)
                )
            return blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=-1)
        # Cover the bonus token and all drafts in one read of the packed
        # weights. Keep the four-row tile for longer prefill batches.
        tile = t if t <= VERIFY_K + 1 else 4
        return self.call(
            "lm",
            [z, p["codes"], p["scales"], w.tensors["table." + rate]],
            """
            uint lane=i%32,r=2*(i/32),first=thread_position_in_grid.y*B;
            float sums[B][2]={};
            for(uint j=lane*4;j<N;j+=128){
                float4 v[B];
                #pragma unroll
                for(uint b=0;b<B;b++)
                    v[b]=*reinterpret_cast<const device float4*>(a0+min(first+b,uint(ROWS-1))*N+j);
                #pragma unroll
                for(uint u=0;u<2;u++){
                    if(r+u>=M)continue;
                    auto ptr=a1+((r+u)*N+j)/4*(BITS/2);
                    uint bits=uint(ptr[0])|(uint(ptr[1])<<8)|(uint(ptr[2])<<16);
                    if constexpr(BITS==8) bits|=uint(ptr[3])<<24;
                    #pragma unroll
                    for(uint k=0;k<4;k++){
                        float w=a3[(bits>>(k*BITS))&((1u<<BITS)-1)];
                        #pragma unroll
                        for(uint b=0;b<B;b++)sums[b][u]+=v[b][k]*w;
                    }
                }
            }
            #pragma unroll
            for(uint b=0;b<B;b++)for(uint u=0;u<2;u++){
                float v=simd_sum(sums[b][u]);
                if(!lane && r+u<M && first+b<ROWS)
                    out[(first+b)*M+r+u]=bfloat(v*float(a2[r+u]));
            }
        """,
            (t, m),
            grid=(((m + 1) // 2) * 32, (t + tile - 1) // tile, 1),
            N=n,
            M=m,
            BITS=int(rate[-1]),
            B=tile,
            ROWS=t,
        )

    def geglu(self, gate, up, t, n):
        return self.call(
            "geglu",
            [gate, up],
            """
            float g=float(a0[i]);
            out[i]=bfloat(0.5f*g*(1.f+precise::tanh(0.7978845608028654f*g*(1.f+0.044715f*g*g))))*a1[i];
        """,
            (t, n),
        )

    def route(self, logits, scales, t, e, k):
        return self.call(
            "route",
            [logits, scales],
            """
            uint lane=i%32,b=i/32;
            float p[(E+31)/32];
            for(uint j=0;j<(E+31)/32;j++)p[j]=(lane+32*j<E)?float(a0[b*E+lane+32*j]):-INFINITY;
            float sum=0.f,high=0.f,values[K];
            uint ids[K];
            for(uint u=0;u<K;u++){
                float best=-INFINITY;
                uint pos=0;
                for(uint j=0;j<(E+31)/32;j++) if(p[j]>best){best=p[j];pos=j;}
                float top=simd_max(best);
                uint id=simd_min(best==top?lane+pos*32:UINT_MAX);
                if(!u)high=top;
                sum+=(values[u]=exp(top-high));
                ids[u]=id;
                if(lane==id%32)p[id/32]=-INFINITY;
            }
            for(uint j=lane;j<K;j+=32){
                out[b*K+j]=ids[j];
                out1[b*K+j]=values[j]/sum*float(a1[ids[j]]);
            }
        """,
            (t, k),
            U,
            grid=32 * t,
            extra=(((t, k), F),),
            E=e,
            K=k,
        )

    def group(self, ids, e, s, rows=8):
        order = self.call(
            "group",
            [ids],
            """
            uint lane=i%32,e=i/32,n=0;
            for(uint j=lane;j<S+31;j+=32){
                uint hit=uint(j<S && a0[j]==e);
                uint slot=simd_prefix_exclusive_sum(hit);
                if(hit)out[e*(S+1)+1+n+slot]=j;
                n+=simd_sum(hit);
            }
            if(!lane)out[e*(S+1)]=n;
        """,
            (e, s + 1),
            U,
            grid=e * 32,
            E=e,
            S=s,
        )
        count = e + s // rows
        tiles = self.call(
            "tiles",
            [order],
            f"""
            uint tile=i;
            for(uint e=0;e<E;e++){{
                uint size=(a0[e*(S+1)]+{rows - 1})/{rows};
                if(tile<size){{out[i]=e+tile*E;return;}}
                tile-=size;
            }}
            out[i]=UINT_MAX;
        """,
            (count,),
            U,
            E=e,
            S=s,
        )
        # Native plans use buffer references without shape metadata.
        return order, tiles, count

    def moe(self, bank, layer, x, ids, weights, t, *, selection=None):
        c = bank.c
        d, h, k, e = (
            c.hidden_size,
            c.moe_intermediate_size,
            c.top_k_experts,
            c.num_experts,
        )
        s = t * k
        slab, records = selection if selection is not None else bank.select(layer, ids)
        # Share decoded weights across more rows as routes per expert grow.
        rows = 8
        if self.plan is None and t >= 16:
            rows = 40 if s >= 16 * e else 24 if s >= 4 * e else 8
        group = (
            self.group(ids, e, s, rows)
            if t > 1 and min(d, h) >= 8 and d % 8 == h % 8 == 0
            else None
        )
        for down, n, m in ((0, d, 2 * h), (1, h, d)):
            z = self.rotate(x, n, s if down else t, bank.signs[n])
            args = [z, slab, records, bank.desc, bank.bits[n], bank.tables, ids]
            opts = {"M": m, "N": n, "DOWN": down, "R": 1 if down else k}
            if group:
                order, tiles, count = group
                if rows != 8:
                    opts["ROWS"] = rows
                y = self.call(
                    "grouped",
                    [*args, order, tiles],
                    _GROUPED if rows == 8 else _PREFILL_GROUPED,
                    (s, m),
                    grid=(m // 8 * 32, count, 1),
                    threads=32,
                    E=e,
                    S=s,
                    **opts,
                )
            elif n % 8 == 0 and m % 8 == 0:
                y = self.call(
                    "expert_tile",
                    args,
                    _SINGLE,
                    (s, m),
                    grid=(m // 8 * 32, s, 1),
                    threads=32,
                    **opts,
                )
            else:
                y = self.call("expert", args, _DECODE, (s, m), grid=s * m * 32, **opts)
            if not down:
                x = self.call(
                    "expert_gate",
                    [y],
                    """
                    uint j=i/H*2*H+i%H;
                    float g=float(a0[j]);
                    out[i]=bfloat(0.5f*g*(1.f+precise::tanh(0.7978845608028654f*g*(1.f+0.044715f*g*g))))*a0[j+H];
                """,
                    (s, h),
                    H=h,
                )
        return self.call(
            "mix",
            [y, weights],
            """
            uint b=i/D;
            float v=0.f;
            for(uint j=0;j<K;j++)v+=float(a0[(b*K+j)*D+i%D])*a1[b*K+j];
            out[i]=bfloat(v);
        """,
            (t, d),
            K=k,
            D=d,
        )


_BIND = """
    uint rate=a2[2*eid+1];
    auto raw=a1+ulong(a2[2*eid])*4ul;
    auto desc=a3+rate*8+DOWN*4;
    auto codes=raw+desc[0];
    auto scales=reinterpret_cast<const device half*>(raw+desc[1]);
    uint stride=desc[2];
"""
_READ = """
    uint bit=a4[rate*N+col], shift=bit%32, idx=bit/32;
    auto data=codes+row*stride;
    uint word=data[idx]>>shift;
    if(shift>20 && idx+1<stride)word|=data[idx+1]<<(32-shift);
    // Above the first symbol the trellis history is zero, even in a padded word.
    uint mask=(1u<<min(12u,desc[3]-bit))-1;
    float w=a5[rate*4096+(word&mask)];
"""
_DECODE = (
    """
    uint lane=i%32,row=i/32%M,slot=i/32/M,eid=a6[slot];
"""
    + _BIND
    + """
    float v=0.f;
    for(uint col=lane;col<N;col+=32){
"""
    + _READ
    + """
        v+=a0[slot/R*N+col]*w;
    }
    v=simd_sum(v);
    if(!lane)out[slot*M+row]=bfloat(v*float(scales[row]));
"""
)
# Each lane owns two adjacent elements of an 8 x 8 Metal SIMD matrix.
# Both dispatches use exactly the same accumulation order. At decode time
# the activation is broadcast across all eight rows and only row zero writes.
_LANES = """
    uint lane=i%32,base=i/32*8;
    uint rr=((lane>>2)&4)+((lane>>1)&3);
    uint cc=((lane>>2)&2)*2+(lane&1)*2;
"""
_TILE = (
    _BIND
    + """
    auto acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    #pragma clang loop unroll_count(4)
    for(uint start=0;start<N;start+=8){
        simdgroup_float8x8 a,b;
        #pragma unroll
        for(uint j=0;j<2;j++){
            uint row=base+cc+j,col=start+rr;
"""
    + _READ
    + """
            b.thread_elements()[j]=w;
            a.thread_elements()[j]=a0[slot/R*N+start+cc+j];
        }
        simdgroup_multiply_accumulate(acc,a,b,acc);
    }
    if(rr<count){
        for(uint j=0;j<2;j++){
            uint row=base+cc+j;
            out[slot*M+row]=bfloat(acc.thread_elements()[j]*float(scales[row]));
        }
    }
"""
)
_GROUPED = (
    _LANES
    + """
    uint tile=a8[thread_position_in_grid.y];
    if(tile==UINT_MAX)return;
    uint eid=tile%E,first=tile/E*8;
    auto order=a7+eid*(S+1);
    uint count=min(8u,order[0]-first);
    uint slot=order[1+first+min(rr,count-1)];
"""
    + _TILE
)

# For large batches, reuse each decoded weight across several eight-row
# products. Each output keeps the same FP32 accumulation order as decode.
_PREFILL_GROUPED = (
    _LANES
    + """
    uint tile=a8[thread_position_in_grid.y];
    if(tile==UINT_MAX)return;
    uint eid=tile%E,first=tile/E*ROWS;
    auto order=a7+eid*(S+1);
    uint count=min(uint(ROWS),order[0]-first);
    """
    + _BIND
    + """
    simdgroup_float8x8 acc[ROWS/8];
    uint slots[ROWS/8];
    #pragma unroll
    for(uint u=0;u<ROWS/8;u++){
        slots[u]=order[1+first+min(rr+8*u,count-1)];
        acc[u]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    auto table=a5+rate*4096;
    #pragma clang loop unroll_count(4)
    for(uint start=0;start<N;start+=8){
        uint bit=a4[rate*N+start+rr],shift=bit%32,idx=bit/32;
        uint mask=(1u<<min(12u,desc[3]-bit))-1;
        simdgroup_float8x8 b;
        #pragma unroll
        for(uint j=0;j<2;j++){
            auto data=codes+(base+cc+j)*stride;
            // Read both words without divergent lanes. At the row boundary
            // the mask drops the repeated word. Split the shift to avoid <<32.
            uint lo=data[idx],hi=data[min(idx+1,stride-1)];
            uint word=(lo>>shift)|((hi<<1)<<(31-shift));
            b.thread_elements()[j]=table[word&mask];
        }
        #pragma unroll
        for(uint u=0;u<ROWS/8;u++){
            simdgroup_float8x8 a;
            float2 x=*reinterpret_cast<const device float2*>(a0+slots[u]/R*N+start+cc);
            a.thread_elements()[0]=x.x;
            a.thread_elements()[1]=x.y;
            simdgroup_multiply_accumulate(acc[u],a,b,acc[u]);
        }
    }
    #pragma unroll
    for(uint u=0;u<ROWS/8;u++){
        if(rr+8*u<count){
            for(uint j=0;j<2;j++){
                uint row=base+cc+j;
                out[slots[u]*M+row]=bfloat(acc[u].thread_elements()[j]*float(scales[row]));
            }
        }
    }
    """
)

_SINGLE = (
    _LANES
    + """
    uint slot=thread_position_in_grid.y,eid=a6[slot],count=1;
"""
    + _TILE
)


def signs(n, seed=0):
    # torch.randint(2) consumes one low bit per MT19937 word.
    rng = np.random.RandomState(seed & 0xFFFFFFFF)
    return mx.array(rng.randint(0, 2, n) * 2 - 1, F)


def metadata(d, h):
    info = []
    for rate in TRELLIS_RATES:
        parts, _ = layout(d, h, rate)
        info.append(
            [
                v
                for j in (0, 2)
                for v in (
                    parts[j][0] // 4,
                    parts[j + 1][0] // 4,
                    parts[j][3][1],
                    row_bits(d if j == 0 else h, rate),
                )
            ]
        )
    return mx.array(info, U), {
        n: mx.array([offsets(n, r) for r in PERIODS], U) for n in (d, h)
    }


def rotate(x, seed=0, inverse=False):
    n = x.shape[-1]
    b = block_size(n)
    s = signs(n, seed)
    if not inverse and mx.default_device().type == mx.gpu:
        return Ops().rotate(x, n, x.size // n, s).reshape(x.shape)
    z = x.astype(F) if inverse else x.astype(F) * s
    j = 1
    while j < b:
        a, c = mx.split(z.reshape(-1, 2, j), 2, axis=1)
        z = mx.concatenate([a + c, a - c], axis=1)
        j *= 2
    z = z.reshape(x.shape) * (b**-0.5)
    return z * s if inverse else z


def decode_dense_matrix(p, table=None, dtype=BF):
    _, n = p["shape"]
    rate = p["rate"]
    data = p["codes"]
    if rate == "q4_g64":
        return mx.dequantize(
            data, p["scales"], p["biases"], group_size=64, bits=4
        ).astype(dtype)
    if rate in PERIODS:
        bit = mx.array(offsets(n, rate), U)
        pos, shift = bit // 32, bit % 32
        words = mx.pad(data.astype(U), ((0, 0), (0, 1)))
        idx = (
            (words[:, pos] >> shift)
            | mx.where(shift > 20, words[:, pos + 1] << ((32 - shift) % 32), 0)
        ) & ((mx.array(1, U) << mx.minimum(12, row_bits(n, rate) - bit)) - 1)
    else:
        width = int(rate[-1])
        bit = mx.arange(n, dtype=U) * width
        pos, shift = bit // 8, bit % 8
        words = mx.pad(data.astype(U), ((0, 0), (0, 1)))
        idx = ((words[:, pos] | (words[:, pos + 1] << 8)) >> shift) & ((1 << width) - 1)
    return rotate(
        table[idx] * p["scales"][:, None].astype(F), inverse=True, seed=p["seed"]
    ).astype(dtype)


def attention_parts(position):
    """A small set of reusable native plans, independent of allocation capacity."""
    return 1 if position < 512 else 32 if position < 16384 else 128


# Each partial stores the unnormalized value sum, maximum and denominator.
# The one-part path writes BF16 directly. All strides use the target cache.
_ATTENTION = """
    uint lane=i%32, part=i/32%PARTS, h=i/32/PARTS%H, b=i/32/PARTS/H;
    int pos=int(a3[0])+OFFSET+int(b);
    int stop=pos+1-DRAFT;
    int start=WINDOW?max(0,pos-WINDOW+1-2*DRAFT):0;
    IMAGE_STOP
    int width=(stop-start+PARTS-1)/PARTS;
    start+=part*width;
    stop=min(stop,start+width);
    constexpr int L=(D+31)/32;
    float x[L],outv[L];
    #pragma unroll
    for(uint j=0;j<L;j++){
        uint col=lane+32*j;
        x[j]=col<D?float(a0[(b*H+h)*D+col]):0.f;
        outv[j]=0.f;
    }
    float peak=-INFINITY,den=0.f;
    for(int p=start;p<stop;p++){
        uint base=((p%SIZE)*KV+h/(H/KV))*D;
        float dotp=0.f;
        #pragma unroll
        for(uint j=0;j<L;j++){
            uint col=lane+32*j;
            if(col<D)dotp+=x[j]*float(a1[base+col]);
        }
        float score=float(bfloat(simd_sum(dotp)));
        float high=max(peak,score),old=exp(peak-high),weight=exp(score-high);
        peak=high;den=den*old+weight;
        #pragma unroll
        for(uint j=0;j<L;j++){
            uint col=lane+32*j;
            if(col<D)outv[j]=outv[j]*old+weight*float(a2[base+col]);
        }
    }
    uint dest=i/32*(PARTS==1?D:D+2);
    if constexpr(PARTS>1){
        if(!lane){out[dest+D]=Result(peak);out[dest+D+1]=Result(den);}
    }
    #pragma unroll
    for(uint j=0;j<L;j++){
        uint col=lane+32*j;
        if(col<D){
            out[dest+col]=Result(PARTS==1?outv[j]/den:outv[j]);
        }
    }
"""

# One SIMD group owns eight queries. Each 8x8 score tile is consumed
# immediately, so prefill never materializes a prompt-by-history matrix.
_TILED_ATTENTION = (
    _LANES
    + """
    uint part=i/32%PARTS,h=i/32/PARTS%H,b=i/32/PARTS/H*8;
    uint row=min(b+rr,uint(TOKENS-1));
    int pos=int(a3[0])+int(row);
    int stop=pos+1;
    int start=WINDOW?max(0,pos-WINDOW+1):0;
    IMAGE_STOP
    int first=simd_min(start), last=simd_max(stop);
    int span=8*((last-first+8*PARTS-1)/(8*PARTS));
    first+=part*span;
    int end=min(last,first+span);
    uint kh=h/(H/KV);
    simdgroup_float8x8 acc[D/8];
    #pragma unroll
    for(uint j=0;j<D/8;j++) acc[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    float peak=-INFINITY,den=0.f;
    for(int p=first;p<end;p+=8){
        auto scores=make_filled_simdgroup_matrix<float,8,8>(0.f);
        uint key=((min(p+int(rr),end-1)%SIZE)*KV+kh)*D;
        uint query=(row*H+h)*D;
        #pragma clang loop unroll_count(4)
        for(uint j=0;j<D;j+=8){
            simdgroup_float8x8 a,kt;
            for(uint l=0;l<2;l++){
                a.thread_elements()[l]=float(a0[query+j+cc+l]);
                uint col=((min(p+int(cc+l),end-1)%SIZE)*KV+kh)*D;
                kt.thread_elements()[l]=float(a1[col+j+rr]);
            }
            simdgroup_multiply_accumulate(scores,a,kt,scores);
        }
        float s[2];
        for(int l=0;l<2;l++){
            int col=p+int(cc)+l;
            s[l]=(col>=start && col<stop && col<end)?
                float(bfloat(scores.thread_elements()[l])):-INFINITY;
        }
        float high=max(peak,max(s[0],s[1]));
        high=max(high,simd_shuffle_xor(high,1));
        high=max(high,simd_shuffle_xor(high,8));
        // A tile may be entirely masked for this row.
        float old=isfinite(peak)?exp(peak-high):0.f;
        for(int l=0;l<2;l++)
            scores.thread_elements()[l]=isfinite(s[l])?exp(s[l]-high):0.f;
        float sum=scores.thread_elements()[0]+scores.thread_elements()[1];
        sum+=simd_shuffle_xor(sum,1);
        sum+=simd_shuffle_xor(sum,8);
        den=den*old+sum;
        peak=high;
        #pragma unroll
        for(uint j=0;j<D/8;j++){
            simdgroup_float8x8 v;
            for(int l=0;l<2;l++){
                v.thread_elements()[l]=float(a2[key+j*8+cc+l]);
                acc[j].thread_elements()[l]*=old;
            }
            simdgroup_multiply_accumulate(acc[j],scores,v,acc[j]);
        }
    }
    if(b+rr<TOKENS){
        uint dest=((row*H+h)*PARTS+part)*(PARTS==1?D:D+2);
        if constexpr(PARTS>1){
            if(!cc){out[dest+D]=Result(peak);out[dest+D+1]=Result(den);}
        }
        #pragma unroll
        for(uint j=0;j<D/8;j++){
            for(int l=0;l<2;l++){
                float val=acc[j].thread_elements()[l];
                out[dest+j*8+cc+l]=Result(PARTS==1?val/den:val);
            }
        }
    }
"""
)

_MERGE_ATTENTION = """
    uint lane=i%32, row=i/32;
    auto partial=a0+row*PARTS*(D+2);
    float peak=-INFINITY;
    for(uint part=lane;part<PARTS;part+=32)
        peak=max(peak,partial[part*(D+2)+D]);
    peak=simd_max(peak);
    constexpr int L=(D+31)/32;
    float sums[L]={}, den=0.f;
    for(uint part=0;part<PARTS;part++){
        auto v=partial+part*(D+2);
        float w=v[D+1]>0.f?exp(v[D]-peak):0.f;
        den+=v[D+1]*w;
        #pragma unroll
        for(uint j=0;j<L;j++){
            uint col=lane+32*j;
            if(col<D)sums[j]+=w*v[col];
        }
    }
    #pragma unroll
    for(uint j=0;j<L;j++){
        uint col=lane+32*j;
        if(col<D)out[row*D+col]=bfloat(sums[j]/den);
    }
"""


def _prefill_attention(q, k, v, start, window, size, images, t, heads, kv, dim):
    """Read a chronological window, including any future patches in the same image."""
    first = max(0, start - window + 1) if window else 0
    end = start + t
    stops = None
    if window and images is not None:
        stops = images[start:end]
        end = max(end, mx.max(stops).item())

    def history(buf):
        left = first % size
        right = left + end - first
        rows = (
            buf[left:right]
            if right <= size
            else mx.concatenate([buf[left:], buf[: right - size]])
        )
        return rows.reshape(1, -1, kv, dim).transpose(0, 2, 1, 3)

    q = q.reshape(1, t, heads, dim).transpose(0, 2, 1, 3)
    k, v = history(k), history(v)
    # Some MLX versions materialize the scores for 512-wide heads. Bound
    # those allocations as well as the mask when the global history is long.
    step = min(t, max(1, (1 << 22) // (end - first)))
    keys = mx.arange(first, end)[None, :]
    blocks = []
    for a in range(0, t, step):
        b = min(t, a + step)
        if not window and start == 0 and step == t:
            mask = "causal"
        else:
            pos = mx.arange(start + a, start + b)[:, None]
            stop = pos + 1
            if stops is not None:
                stop = mx.maximum(stop, stops[a:b, None])
            mask = keys < stop
            if window:
                mask = mask & (keys > pos - window)
            mask = mask[None, None]
        blocks.append(
            mx.fast.scaled_dot_product_attention(
                q[:, :, a:b], k, v, scale=1.0, mask=mask
            )
        )
    out = blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=2)
    return out.transpose(0, 2, 1, 3).reshape(t, heads * dim)


class Transformer(Ops):
    def norm(self, x, t, n, eps, w=None, scale=1.0):
        product = ""
        if w is not None:
            # The router rounds RMS normalization, learned scaling and
            # inverse-width scaling separately in the reference model.
            product = (
                "z=float(bfloat(float(bfloat(z))*float(a1[j])));"
                if scale != 1.0
                else "z*=float(a1[j]);"
            )
        return self.call(
            "rms",
            [x] if w is None else [x, w],
            """
            uint lane=i%32,b=i/32;
            float sq=0.f;
            for(uint j=lane;j<N;j+=32){
                float v=float(a0[b*N+j]);
                sq+=v*v;
            }
            float r=rsqrt(simd_sum(sq)/float(N)+"""
            + repr(float(eps))
            + """f);
            for(uint j=lane;j<N;j+=32){
                float z=float(a0[b*N+j])*r;
                """
            + product
            + """
                out[b*N+j]=bfloat(z*"""
            + repr(float(scale))
            + """f);
            }
        """,
            (t, n),
            grid=t * 32,
            N=n,
        )

    def rope(self, x, freq, pos, t, heads, dim, offset):
        return self.call(
            "rope",
            [x, freq, pos],
            """
            uint col=i%(D/2),j=i/(D/2)*D+col;
            float a=float(a2[0]+OFFSET+i/(H*(D/2)))*a1[col];
            bfloat c=bfloat(cos(a)),s=bfloat(sin(a));
            bfloat u=a0[j],v=a0[j+D/2];
            float uc=float(bfloat(float(u)*float(c))), vs=float(bfloat(float(v)*float(s)));
            float vc=float(bfloat(float(v)*float(c))), us=float(bfloat(float(u)*float(s)));
            out[j]=bfloat(uc-vs);out[j+D/2]=bfloat(vc+us);
        """,
            (t, heads * dim),
            grid=t * heads * (dim // 2),
            H=heads,
            D=dim,
            OFFSET=offset,
        )

    def attend(
        self,
        q,
        k,
        v,
        ctrl,
        c,
        kind,
        t,
        size,
        offset,
        draft,
        images=None,
        *,
        kv,
        position,
    ):
        from . import FULL

        heads, dim = c.num_attention_heads, c.dim(kind)
        window = 0 if kind == FULL else c.sliding_window
        if self.plan is None and not draft and t >= 16 and dim >= 128:
            return _prefill_attention(
                q, k, v, position + offset, window, size, images, t, heads, kv, dim
            )
        args = [q, k, v, ctrl]
        image_stop = ""
        if images is not None and window:
            args.append(images)
            image_stop = "stop=max(stop,int(a4[pos]));"
        tiled = t >= 8 and dim % 8 == 0
        rows = (t + 7) // 8 if tiled else t
        # Cap temporary storage for a full prefill chunk. Short local windows
        # are already parallel across prompt rows.
        parts = min(attention_parts(position + offset), max(1, 2048 // t))
        if window:
            parts = 1 if tiled or window < 512 else min(parts, 32)
        shape = (t, heads * dim)
        result = self.call(
            "attention_tile" if tiled else "attention",
            args,
            ("using Result=bfloat;\n" if parts == 1 else "using Result=float;\n")
            + (_TILED_ATTENTION if tiled else _ATTENTION).replace(
                "IMAGE_STOP", image_stop
            ),
            shape if parts == 1 else (t * heads, parts, dim + 2),
            BF if parts == 1 else F,
            grid=rows * heads * parts * 32,
            threads=32,
            H=heads,
            D=dim,
            KV=kv,
            WINDOW=window,
            DRAFT=int(draft),
            SIZE=size,
            OFFSET=offset,
            PARTS=parts,
            TOKENS=t,
        )
        if parts == 1:
            return result
        return self.call(
            "attention_merge",
            [result],
            _MERGE_ATTENTION,
            shape,
            grid=t * heads * 32,
            D=dim,
            PARTS=parts,
        )

    def _attention(self, w, x, batch, cache, i, draft, last_only, skip, images, start):
        from . import FULL

        c = w.config
        d = c.hidden_size
        kind = c.layer_types[i]
        p = f"layers.{i}."
        layer = cache.last[kind] if draft else i
        _, kv, dim = cache.shape(layer)
        size = cache.ring_size(layer)
        if dim != c.dim(kind) or c.num_attention_heads % kv:
            raise ValueError("incompatible shared attention layout")
        position = cache.length + start
        ctrl = self.plan.control if self.plan else mx.array([position], U)
        t = 1 if last_only else batch

        def norm(z, key, n=d, rows=t):
            weight = w.tensors[p + key + ".weight"] if key else None
            return self.norm(z, rows, n, c.rms_norm_eps, weight)

        def project(key, z, rows=t):
            return self.linear(w, p + "self_attn." + key + "_proj.weight", z, rows)

        z = norm(x, "input_layernorm", rows=batch)
        if draft:
            k, v = (
                self.plan.shared(layer)
                if self.plan
                else (cache.cache[layer, "k"], cache.cache[layer, "v"])
            )
        else:
            raw = project("k", z, batch)
            val = raw if kind == FULL else project("v", z, batch)
            k = self.rope(
                norm(raw, "self_attn.k_norm", dim, batch * kv),
                w.freq[kind],
                ctrl,
                batch,
                kv,
                dim,
                0,
            )
            v = norm(val, None, dim, batch * kv)
            if self.plan:
                k, v = self.plan.append(layer, k, v, batch, size, kv * dim)
            else:
                k, v = cache.append(layer, k, v, batch, start)
        offset = 0
        if last_only:
            if skip:
                return None
            offset = batch - 1
            x, z = x[-1:], z[-1:]
        q = self.rope(
            norm(project("q", z), "self_attn.q_norm", dim, t * c.num_attention_heads),
            w.freq[kind],
            ctrl,
            t,
            c.num_attention_heads,
            dim,
            offset,
        )
        a = self.attend(
            q,
            k,
            v,
            ctrl,
            c,
            kind,
            t,
            size,
            offset,
            draft,
            images,
            kv=kv,
            position=position,
        )
        h = norm(project("o", a), "post_attention_layernorm")
        return self.call("residual", [x, h], "out[i]=a0[i]+a1[i];", (t, d))

    def forward(
        self,
        w,
        x,
        t,
        cache,
        *,
        bank=None,
        elide=False,
        skip=False,
        images=None,
        chunks=None,
        gone=None,
        speculative=False,
    ):
        from .generation import check_cancelled

        draft = bank is None
        streaming = not draft and self.plan is None and not bank.resident
        c = w.config
        d = c.hidden_size
        if draft:
            x = self.linear(w, "pre_projection.weight", x, t)
        for i in range(len(c.layer_types)):
            if self.plan:
                self.plan.scratch.clear()
                self.plan.live = x.slot
            p = f"layers.{i}."
            last_only = i == len(c.layer_types) - 1 and elide
            if chunks is None:
                x = self._attention(
                    w, x, t, cache, i, draft, last_only, skip, images, 0
                )
            else:
                # Advance only this layer's ring. Materialize each attention
                # chunk before reusing slots, then route the entire window once.
                rows = []
                for left, right in chunks:
                    check_cancelled(gone)
                    part = self._attention(
                        w,
                        x[left:right],
                        right - left,
                        cache,
                        i,
                        False,
                        last_only,
                        skip or right < t,
                        images,
                        left,
                    )
                    if part is not None:
                        rows.append(part)
                    mx.eval(
                        cache.cache[i, "k"],
                        cache.cache[i, "v"],
                        [] if part is None else part,
                    )
                check_cancelled(gone)
                x = mx.concatenate(rows) if rows else None
            if x is None:
                return None, None
            if last_only:
                t = 1

            def norm(z, key, p=p, t=t):
                return self.norm(
                    z, t, d, c.rms_norm_eps, w.tensors[p + key + ".weight"]
                )

            def project(key, z, p=p, t=t):
                return self.linear(w, p + key + ".weight", z, t)

            def add(a, b, t=t):
                return self.call("residual", [a, b], "out[i]=a0[i]+a1[i];", (t, d))

            def route(x, p=p, t=t):
                router = self.norm(
                    x, t, d, c.rms_norm_eps, w.tensors[p + "router.scale"], d**-0.5
                )
                return self.route(
                    project("router.proj", router),
                    w.tensors[p + "router.per_expert_scale"],
                    t,
                    c.num_experts,
                    c.top_k_experts,
                )

            if streaming:
                ids, weights = route(x)
                mx.async_eval(ids, weights)

            h = norm(x, "pre_feedforward_layernorm")
            a = self.geglu(
                project("mlp.gate_proj", h),
                project("mlp.up_proj", h),
                t,
                c.intermediate_size,
            )
            h = project("mlp.down_proj", a)
            if not draft:
                h = norm(h, "post_feedforward_layernorm_1")
                if not streaming:
                    ids, weights = route(x)
                moe_in = norm(x, "pre_feedforward_layernorm_2")
                selection = None
                if streaming:
                    # Both paths read the post-attention residual. Queue the
                    # dense work before the host waits for routes and disk.
                    mx.async_eval(h, moe_in)
                    # Only the first row of a verifier block is guaranteed.
                    selection = bank.select(
                        i, ids, admit_prefix=c.top_k_experts if speculative else None
                    )
                experts = self.moe(
                    bank, i, moe_in, ids, weights, t, selection=selection
                )
                h = add(h, norm(experts, "post_feedforward_layernorm_2"))
            x = self.call(
                "layer",
                [
                    x,
                    norm(h, "post_feedforward_layernorm"),
                    w.tensors[p + "layer_scalar"],
                ],
                "out[i]=(a0[i]+a1[i])*a2[0];",
                (t, d),
            )
        x = self.norm(x, t, d, c.rms_norm_eps, w.tensors["norm.weight"])
        h = self.linear(w, "post_projection.weight", x, t) if draft else x
        return h, x

    def head(self, w, x, t, dest=None):
        logits = self.linear(w, "lm_head.weight", x, t)
        cap = w.config.final_logit_softcapping
        if cap:
            return self.call(
                "cap",
                [logits],
                "constexpr float cap="
                + repr(float(cap))
                + "f; out[i]=float(bfloat(bfloat(precise::tanh(float(bfloat(float(a0[i])/cap))))*cap));",
                (t, w.config.vocab_size),
                F,
                dest=dest,
            )
        return self.call(
            "logits",
            [logits],
            "out[i]=float(a0[i]);",
            (t, w.config.vocab_size),
            F,
            dest=dest,
        )
