"""Qwen4-specific Metal epilogues. Preserve the BF16 boundaries of the MLX path."""

from functools import cache

SOURCE = r"""
#pragma clang fp contract(off)
#define ARG(T, name, i) device T* name [[buffer(i)]]
#define IN(T, name, i) const device T* name [[buffer(i)]]
#define CONST(T, name, i) constant T& name [[buffer(i)]]
#define IDX uint i [[thread_position_in_grid]]
#define GROUP uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

struct Step { uint start, end, cap, length; ulong stride; uint shape[4], shift; };

inline bfloat sigmoid_bf(bfloat g) {
    const auto z = 1 / (1 + precise::exp(abs(g)));
    return g < 0 ? z : 1 - z;
}
inline float sigmoid_f(float v) {
    float z = 1.f / (1.f + precise::exp(abs(v)));
    return v < 0 ? z : 1.f - z;
}
inline float reduce2048(float v, threadgroup float* buf, uint tid, uint lane) {
    v = simd_sum(v);
    if (!lane) buf[tid/32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < 16 ? buf[lane] : 0.f);
}

kernel void four_streams(IN(bfloat,x,0), ARG(bfloat,h,1), IDX) {
    h[i] = x[(i/8192)*2048 + i%2048];
}
kernel void cast_bf(IN(float,x,0), ARG(bfloat,y,1), IDX) {
    y[i] = bfloat(x[i]);
}
kernel void router_input(IN(bfloat,x,0), ARG(float,y,1), CONST(uint,count,2), IDX) {
    y[i] = i<count ? float(x[i]) : 0.f;
}
kernel void norm(IN(bfloat,x,0), IN(bfloat,w,1), ARG(bfloat,y,2), GROUP) {
    threadgroup float sums[16];
    uint j = row*2048 + 4*tid;
    float v = 0.f;
    for (uint k = 0; k < 4; ++k) {
        float a = float(x[j+k]);
        v += a*a;
    }
    float scale = precise::rsqrt(reduce2048(v,sums,tid,lane) / 2048.f + 1e-6f);
    for (uint k = 0; k < 4; ++k)
        y[j+k] = bfloat((float(x[j+k])*scale) * (1.f + float(w[(j+k)%8192])));
}

// With Q8 the last four rows of the mixer down projection are the injection
// logits. Other encodings use a separate, full precision projection.
kernel void hc_gate(IN(bfloat,down,0), IN(bfloat,raw,1), ARG(bfloat,up,2),
                    ARG(bfloat,inj,3), CONST(uint,stride,4), IDX) {
    uint row = i/256, col = i%256;
    bfloat d = stride==256 ? bfloat(reinterpret_cast<const device float*>(down)[i])
                          : down[row*max(stride,256u)+col];
    bfloat x = d * bfloat(0.25f);
    up[i] = x * sigmoid_bf(x);
    if (col < 4 && stride) {
        bfloat r = stride == 260 ? down[row*260+256+col] : raw[row*4+col];
        inj[row*4+col] = bfloat(2.f) * sigmoid_bf(r * bfloat(0.25f));
    }
}
kernel void hc_mix(IN(bfloat,x,0), IN(float,logits,1), ARG(bfloat,y,2), IDX) {
    bfloat v=bfloat(0.f);
    for (uint a=0; a<4; ++a) {
        uint j=(i/2048)*8192+a*2048+i%2048;
        v+=sigmoid_bf(bfloat(logits[j]))*x[j];
    }
    y[i]=v*bfloat(0.25f);
}
// Materialize the rounded residual for the skip branch while it is still
// in registers for the next mixer's RMS reduction.
kernel void residual_norm(IN(bfloat,h,0), IN(float,delta,1), IN(bfloat,inj,2),
                          IN(bfloat,w,3), ARG(bfloat,y,4), ARG(bfloat,norm,5), GROUP) {
    threadgroup float sums[16];
    uint i=row*2048+4*tid;
    float a[4], ss=0.f;
    for (uint j=0; j<4; ++j) {
        bfloat d=bfloat(delta[(row/4)*2048+4*tid+j])*inj[row];
        bfloat v=h[i+j]+d;
        y[i+j]=v;
        a[j]=float(v);
        ss+=a[j]*a[j];
    }
    float r=precise::rsqrt(reduce2048(ss,sums,tid,lane)/2048.f+1e-6f);
    for (uint j=0; j<4; ++j)
        norm[i+j]=bfloat((a[j]*r)*(1.f+float(w[(i+j)%8192])));
}
kernel void expert_sum(IN(float,x,0), IN(float,weights,1), IN(float,shared,2),
                       IN(bfloat,gate,3), IN(bfloat,h,4), IN(bfloat,inj,5), ARG(bfloat,y,6), IDX) {
    uint row = i / 2048;
    float sum = 0.f;
    for (uint k=0;k<8;++k) sum += x[(8*row+k)*2048+i%2048] * weights[8*row+k];
    bfloat sh = bfloat(shared[i]) * sigmoid_bf(gate[row]);
    bfloat delta=bfloat(sum)+sh;
    for (uint a=0; a<4; ++a) {
        uint j=(row*4+a)*2048+i%2048;
        y[j]=h[j]+delta*inj[row*4+a];
    }
}
kernel void qkvz(IN(float,x,0), ARG(bfloat,qkv,1), ARG(bfloat,z,2), IDX) {
    uint col = i%12288, t = i/12288;
    if (col < 8192) qkv[t*8192+col] = bfloat(x[i]);
    else z[t*4096+col-8192] = bfloat(x[i]);
}
kernel void ple_gate(IN(bfloat,q,0), IN(bfloat,k,1), IN(bfloat,v,2), ARG(bfloat,y,3), GROUP) {
    threadgroup float sums[16];
    uint j=row*2048+4*tid;
    float s=0.f;
    for (uint a=0;a<4;++a) s+=float(q[j+a])*float(k[j+a]);
    float g=reduce2048(s,sums,tid,lane)/precise::sqrt(2048.f);
    float gate=sigmoid_f(precise::sqrt(max(abs(g),1e-6f))*sign(g));
    for (uint a=0;a<4;++a) y[j+a]=bfloat(gate*float(v[(row/4)*2048+4*tid+a]));
}
kernel void ple_conv(IN(bfloat,old,0), IN(bfloat,x,1), IN(float,w,2), IN(bfloat,gv,3),
                     IN(bfloat,h,4), ARG(bfloat,y,5), ARG(bfloat,history,6), IDX) {
    uint c=i%8192;
    if (i<8192) for (uint a=i;a<9*8192;a+=8192) history[a]=old[a];
    history[9*8192+i]=x[i];
    float sum=0.f;
    for (uint a=0;a<4;++a) {
        uint j=i+3*8192*a;
        sum+=float(j<9*8192 ? old[j] : x[j-9*8192])*w[a*8192+c];
    }
    bfloat conv=bfloat(sum*sigmoid_f(sum));
    y[i]=h[i]+(gv[i]+conv);
}

// Each SIMD group normalizes one head. Keep the two BF16 products in RoPE
// separate, as in the original partial rotary embedding.
kernel void qk_norm(IN(bfloat,q,0), IN(bfloat,kv,1), IN(bfloat,qw,2), IN(bfloat,kw,3),
                    IN(bfloat,cs,4), IN(bfloat,sn,5), CONST(Step,p,6),
                    ARG(bfloat,qn,7), ARG(bfloat,keys,8), ARG(bfloat,values,9), GROUP) {
    threadgroup bfloat normed[256];
    uint t=row/18, head=row%18, pos=p.start+t;
    bool is_q=head<16;
    auto x=is_q ? q+t*8192+head*512 : kv+t*1024+(head-16)*256;
    auto w=is_q ? qw : kw;
    uint offset=is_q ? (head*p.length+t)*256 : ((head-16)*p.cap+pos)*256;
    float sum=0.f;
    for (uint j=0;j<8;++j) {
        float v=float(x[4*lane+128*(j/4)+j%4]);
        sum+=v*v;
    }
    float r=precise::rsqrt(simd_sum(sum)/256.f+1e-6f);
    for (uint i=lane;i<256;i+=32) normed[i]=bfloat(float(x[i])*r*(1.f+float(w[i])));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<256;i+=32) {
        bfloat v=normed[i];
        if (i<64) {
            bfloat other=i<32 ? -normed[i+32] : normed[i-32];
            v=v*cs[(pos+p.shift)*64+i]+other*sn[(pos+p.shift)*64+i];
        }
        if (is_q) qn[offset+i]=v;
        else {
            keys[offset+i]=v;
            values[offset+i]=x[512+i];
        }
    }
}
kernel void indexer(IN(bfloat,x,0), IN(bfloat,old,1), IN(bfloat,qw,2), IN(bfloat,kw,3),
                    IN(bfloat,cs,4), IN(bfloat,sn,5), CONST(Step,p,6),
                    ARG(bfloat,ring,7), ARG(bfloat,raw,8), ARG(bfloat,cmp,9),
                    ARG(float,iq,10), GROUP) {
    // The first group handles the ring and the single possible group closure.
    threadgroup bfloat values[128];
    uint t = row ? (row-1)/4 : 0;
    float sum=0.f;
    uint width=p.shift ? 256 : 128;
    if (!row) {
        for (uint i=lane;i<8*width;i+=32) {
            uint j=(i/width+8-p.start%8)%8;
            bfloat a=old[i];
            if (j<p.length) {
                uint c=i%width, r=(p.start+j+p.shift)*64+c%64;
                a=c<128 ? x[j*640+512+c] : (c<192 ? cs[r] : sn[r]);
                raw[(p.shift ? p.start*width : 0)+j*width+c]=a;
            }
            ring[i]=a;
        }
        if (p.start/4==p.end/4) return;
    }
    uint pos=row ? p.start+t : (p.start/4)*4;
    for (uint j=0;j<4;++j) {
        uint i=4*lane+j;
        bfloat v;
        if (row) v=x[t*640+((row-1)%4)*128+i];
        else {
            float avg=0.f;
            for (uint k=pos;k<pos+4;++k)
                avg+=float(k<p.start ? old[(k%8)*width+i] : x[(k-p.start)*640+512+i]);
            v=bfloat(avg*0.25f);
        }
        values[i]=v;
        sum+=float(v)*float(v);
    }
    float r=precise::rsqrt(simd_sum(sum)/128.f+1e-6f);
    for (uint j=0;j<4;++j) {
        uint i=4*lane+j;
        values[i]=bfloat(float(values[i])*r*(1.f+float(row?qw[i]:kw[i])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<128;i+=32) {
        bfloat v=values[i];
        if (i<64) {
            bfloat other=i<32 ? -values[i+32] : values[i-32];
            if (p.shift && pos<p.start) {
                uint off=(pos%8)*width+128+i;
                v=v*old[off]+other*old[off+64];
            } else {
                v=v*cs[(pos+p.shift)*64+i]+other*sn[(pos+p.shift)*64+i];
            }
        }
        if (row) iq[(row-1)*128+i]=float(v);
        else cmp[(pos/4)*128+i]=v;
    }
}
kernel void attn_gate(IN(bfloat,x,0), IN(bfloat,q,1), ARG(bfloat,y,2), CONST(Step,p,3), IDX) {
    uint t=i/4096, head=(i/256)%16;
    y[i]=x[(head*p.length+t)*256+i%256]*sigmoid_bf(q[t*8192+head*512+256+i%256]);
}
kernel void logits(IN(bfloat,special,0), IN(float,x,1), IN(int,inv,2), ARG(float,out,3),
                   CONST(uint,vocab,4), CONST(uint,n,5), IDX) {
    uint j=inv[i%vocab], t=i/vocab;
    out[i]=j<n ? float(special[t*n+j]) : x[t*(vocab-n)+j-n];
}

kernel void pad(IN(bfloat,x,0), ARG(bfloat,out,1), CONST(uint,count,2), IDX) {
    out[i] = i<count ? x[i] : bfloat(0.f);
}

kernel void all_groups(ARG(uint,sel,0), IDX) {
    sel[i]=i%512;
}
kernel void group_keys(IN(bfloat,k,0), CONST(Step,p,1), ARG(float,y,2), IDX) {
    y[i]=i/128<p.end/4 ? float(k[i]) : 0.f;
}
// Keep the best 512 complete groups. The index breaks ties, matching stable
// argsort even if many heads have zero score. Tail tokens are handled by QSA.
kernel void select_groups(IN(float,x,0), CONST(Step,p,1), CONST(uint,n,2),
                          IN(uint,prev,3), CONST(uint,remaining,4), ARG(uint,sel,5), GROUP) {
    threadgroup float scores[1024];
    threadgroup uint ids[1024];
    uint q=row/(remaining/1024), count=(p.start+q+1)/4;
    // Sort disjoint blocks in parallel. Later levels combine two already
    // ranked lists. Reverse the second half for a single bitonic merge.
    bool first=remaining==n;
    uint j=first ? (row*1024+tid)%n
                 : prev[row*1024+(tid<512 ? tid : 1535-tid)];
    float v=0.f;
    if (j<count) for (uint h=0; h<4; ++h) v+=max(x[(4*q+h)*n+j],0.f);
    scores[tid]=j<count ? v : -INFINITY;
    ids[tid]=j;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint size=first ? 2 : 1024;size<=1024;size*=2) {
        for (uint stride=size/2;stride>0;stride/=2) {
            uint a=tid^stride;
            float s=scores[tid], other=scores[a];
            uint id=ids[tid], k=ids[a];
            bool before=other>s || (other==s && k<id);
            bool swap=before==(((tid&size)!=0)==((tid&stride)!=0));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (swap) { scores[tid]=other; ids[tid]=k; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid<512) sel[row*512+tid]=ids[tid];
}

kernel void embedding(IN(bfloat,table,0), IN(uint,order,1), IN(uint,ids,2), CONST(uint,remap,3),
                      ARG(bfloat,x,4), IDX) {
    uint token=ids[0];
    x[i]=table[(remap ? order[token] : token)*2048+i];
}
kernel void fc_sum(IN(bfloat,e,0), IN(bfloat,h,1), ARG(bfloat,y,2), IDX) {
    y[i]=e[i%2048]+h[i];
}
// A greedy proposal stays on the device until the final draft. Resolve ties
// in vocabulary order, including those across different SIMD groups.
kernel void proposal(IN(float,x,0), CONST(uint,n,1), ARG(uint,token,2), GROUP) {
    threadgroup float vals[32];
    threadgroup uint ids[32];
    float best=-INFINITY;
    uint id=tid;
    for (uint j=tid;j<n;j+=1024) {
        if (x[j]>best) { best=x[j]; id=j; }
    }
    float m=simd_max(best);
    uint j=simd_min(best==m ? id : UINT_MAX);
    if (!lane) { vals[tid/32]=m; ids[tid/32]=j; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<32) {
        m=simd_max(vals[lane]);
        j=simd_min(vals[lane]==m ? ids[lane] : UINT_MAX);
        if (!lane) token[0]=j;
    }
}
"""


@cache
def down_kernel(fmt):
    """Parallelize the 8192-column mixer without reordering any FP32 sum.

    Each 16-column chunk produces one half dot sum for LM or four float
    dots for the trellis. The last half warp replays the original additions.
    """
    from ..inkling.fast_kernels import FMT_ID, _emit_decode_ch16, _TrellisWindow

    threads = 256
    lines = []
    if fmt == "rtr5":
        window = _TrellisWindow(fmt, 8192, 16)
        window.emit_base(lines.append, "c")
        states = window.emit_states(lines.append, "p")
        for q in range(4):
            vec = ", ".join(f"lv[{v}]" for v in states[q * 4 : q * 4 + 4])
            lines.append(f"terms[(c/16*4+{q})*16+c%16]=dot(float4({vec}),float4(x[4*c+{q}]));")
        count = 128
        size = 4096
        w = 1280
    else:
        lines.append("float sum=0.f;")
        _emit_decode_ch16(
            lines.append,
            FMT_ID[fmt],
            8192,
            ptr_expr="base",
            wpr_expr=None,
            item_lut="lv",
            dense_lut=True,
            mode="dot",
            t_or_c=1,
            x_expr_fn=lambda b, q: f"x[c*4+{q}]",
            acc_expr_fn=lambda b: "sum",
        )
        lines.append("terms[c]=sum;")
        count = 32
        size = 64 if fmt == "lm6" else 256
        w = 1536 if size == 64 else 2048
    name = f"down_{fmt}_{threads}"
    src = f"""kernel void {name}(const device half4* inputs [[buffer(0)]],const device uint* codes [[buffer(1)]],
 const device half* scales [[buffer(2)]],const device half* levels [[buffer(3)]],device float *out [[buffer(4)]],
 uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){{
 const device half4* x=inputs+group.y*2048;
 const device uint* base=codes+group.x*{w};
 const device uint* p=base;
 threadgroup half lv[{size}];
 threadgroup float terms[{count}*16];
 for(uint j=tid;j<{size};j+={threads}) lv[j]=levels[j];
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint c=tid;c<512;c+={threads}){{
 {chr(10).join(lines)}
 }}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if (tid<32) {{
 float s=0;
 #pragma unroll
 for(uint i=0;i<{count};++i)s+=terms[16*i+(tid&15)];
 s+=simd_shuffle_xor(s,8);s+=simd_shuffle_xor(s,4);s+=simd_shuffle_xor(s,2);s+=simd_shuffle_xor(s,1);
 if(!tid)out[group.y*256+group.x]=s*float(scales[group.x]);
 }}
 }}"""
    return name, src


SOURCE += r"""
// Low-to-high Hadamard butterflies, one value per lane. The second set
// of shuffles addresses the transposed tile, preserving the reduction tree.
inline float butterflies(float v, uint lane, uint count) {
    for (uint h=1;h<count;h*=2) {
        float other=simd_shuffle_xor(v,ushort(h));
        v=(lane&h) ? other-v : v+other;
    }
    return v;
}
kernel void swiglu512(IN(float,gu,0), IN(char,signs,1), IN(uint,ids,2), ARG(half,y,3), GROUP) {
    threadgroup float a[512];
    uint i=row*1024+tid;
    bfloat g=bfloat(gu[i]);
    bfloat silu=g*sigmoid_bf(g);
    float v=float(silu*bfloat(gu[i+512]))*float(signs[ids[row]*512+tid]);
    a[tid]=butterflies(v,lane,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint j=32*(tid%16)+tid/16;
    v=butterflies(a[j],lane,16);
    y[row*512+j]=half((0.f+v)*rsqrt(512.f));
}
kernel void rot_tiles(IN(bfloat,x,0), IN(char,signs,1), ARG(float,tmp,2), CONST(uint,n,3), IDX) {
    uint j=(i/32)*128+i%32;
    float a[4];
    #pragma unroll
    for (uint k=0; k<4; ++k) {
        uint c=j+32*k;
        a[k]=butterflies(float(x[c])*float(signs[c%n]),i%32,32);
    }
    float b=a[0]+a[1], c=a[0]-a[1], d=a[2]+a[3], e=a[2]-a[3];
    tmp[j]=b+d; tmp[j+32]=c+e; tmp[j+64]=b-d; tmp[j+96]=c-e;
}
kernel void rot_finish(IN(float,tmp,0), ARG(half,y,1), CONST(uint,n,2), IDX) {
    uint j=(i/4096)*n+(i/32)%128+128*(i%32);
    float a=butterflies(tmp[j],i%32,32);
    if (n==8192) {
        float b=butterflies(tmp[j+4096],i%32,32);
        y[j]=half((0.f+(a+b))*rsqrt(8192.f));
        y[j+4096]=half((0.f+(a-b))*rsqrt(8192.f));
    } else y[j]=half((0.f+a)*rsqrt(4096.f));
}
"""

ROUTER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// MLX uses two independent 1024-column products with relaxed_precision
// enabled. Use 8x16 tiles for short queries. The top-8 kernel adds the two
// FP32 partials before it normalizes or compares any scores.
kernel void route(device float* x [[buffer(0)]], device float* w [[buffer(1)]],
                  device float* out [[buffer(2)]], constant uint& t [[buffer(3)]],
                  uint2 group [[threadgroup_position_in_grid]]) {
    constexpr auto desc=matmul2d_descriptor(8,16,1024,false,true,true,matmul2d_descriptor::mode::multiply);
    matmul2d<desc,execution_simdgroups<1>> op;
    using X=extents<int,2048,8>;
    using W=extents<int,2048,16>;
    int k=group.y*1024;
    auto a=tensor<device float,X,tensor_inline>(x,X()).template slice<1024,8>(k,0);
    auto b=tensor<device float,W,tensor_inline>(w+group.x*16*2048,W()).template slice<1024,16>(k,0);
    auto c=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    op.run(a,b,c);
    #pragma unroll
    for (ushort i=0;i<c.get_capacity();++i) if(c.is_valid_element(i)) {
        auto idx=c.get_multidimensional_index(i);
        if (idx[1]<t) out[(group.y*t+uint(idx[1]))*256+group.x*16+uint(idx[0])]=c[i];
    }
}
"""
