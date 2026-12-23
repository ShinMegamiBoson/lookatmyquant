"""Fused convolution, DeltaNet recurrence and gated normalization for short Qwen4 steps."""
from functools import cache

import mlx.core as mx


@cache
def _kernel(t):
    states = [f"state_{i}" for i in range(t)]
    conv = [f"conv_{i}" for i in range(t)]
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_verify_{t}",
        input_names=["qkv", "cs", "w", "ab", "decay", "bias", "state", "z", "gain"],
        output_names=["out", *conv, *states],
        source="""
        constexpr uint D = 128, CD = D*(2*HK + HV), R = D/SG;
        const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint simd = simdgroup_index_in_threadgroup;
        const uint hv = threadgroup_position_in_grid.x, hk = hv / (HV / HK);
        device float* hist[] = {STATES};
        device ACT* history[] = {CONV};
        threadgroup float x[T][3*D], sums[T][2][4], gates[T][2];
        // A threadgroup owns one value head. Replicate the small Q/K
        // convolution for its sibling heads, but write each history row once.
        for (uint i = tid; i < T*3*D; i += SG * 32) {
            const uint t = i / (3*D), f = (i / D) % 3, j = i % D;
            const uint c = ((f == 2 ? 2*HK + hv : f*HK + hk) * D) + j;
            const uint o = t * CD + c;
            const float s0 = t >= 3 ? float(qkv[o-3*CD]) : float(cs[o]);
            const float s1 = t >= 2 ? float(qkv[o-2*CD]) : float(cs[o+CD]);
            const float s2 = t >= 1 ? float(qkv[o-CD]) : float(cs[o+2*CD]);
            const float s3 = float(qkv[o]);
            if (f == 2 || hv % (HV/HK) == 0) {
                history[t][c] = ACT(s1);
                history[t][c+CD] = ACT(s2);
                history[t][c+2*CD] = ACT(s3);
            }
            float v = s0*w[c] + s1*w[CD+c] + s2*w[2*CD+c] + s3*w[3*CD+c];
            v = float(ACT(v / (1.f + metal::precise::exp(-v))));
            x[t][f*D+j] = v;
            if (f < 2) {
                float ss = simd_sum(v*v);
                if (!lane) sums[t][f][j/32] = ss;
            }
        }
        if (tid < T) {
            const uint a = tid*2*HV+hv;
            float sp = float(ab[a]) + bias[hv];
            float soft = sp > 20.f ? sp : metal::precise::log(1.f+metal::precise::exp(sp));
            gates[tid][0] = metal::precise::exp(decay[hv]*soft);
            gates[tid][1] = 1.f/(1.f+metal::precise::exp(-float(ab[a+HV])));
        }
        // A SIMD group updates R rows. Each lane keeps four consecutive
        // keys per row, preserving the prefill dot product and shuffle order.
        uint off = (hv*D+simd*R)*D + lane*4;
        float st[R][4];
        for (uint r=0;r<R;++r) for (uint j=0;j<4;++j) st[r][j] = state[off+r*D+j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Keep the activation cast before the final RMS reduction.
        threadgroup float y[T][D], norm[T][4];
        for (uint t=0;t<T;++t) {
            float sq=0.f, sk=0.f;
            for (uint j=0;j<4;++j) {sq+=sums[t][0][j];sk+=sums[t][1][j];}
            sq=metal::precise::rsqrt(sq+1e-6f)*metal::precise::rsqrt(float(D));
            sk=metal::precise::rsqrt(sk+1e-6f);
            float q[4], k[4];
            for (uint j=0;j<4;++j) {
                q[j]=x[t][4*lane+j]*sq; k[j]=x[t][D+4*lane+j]*sk;
            }
            for (uint r=0;r<R;++r) {
                const uint dv=simd*R+r;
                float kv=0.f;
                for (uint j=0;j<4;++j) {
                    st[r][j]*=gates[t][0];
                    kv+=st[r][j]*k[j];
                }
                const float delta=(x[t][2*D+dv]-simd_sum(kv))*gates[t][1];
                float o=0.f;
                for (uint j=0;j<4;++j) {
                    st[r][j]+=k[j]*delta;
                    o+=st[r][j]*q[j];
                    hist[t][off+r*D+j]=st[r][j];
                }
                o=simd_sum(o);
                if (!lane) y[t][dv]=float(ACT(o));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<T*D;i+=SG*32) {
            float v=y[i/D][i%D]; float ss=simd_sum(v*v);
            if(!lane) norm[i/D][(i%D)/32]=ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<T*D;i+=SG*32) {
            uint t=i/D, j=i%D, idx=(t*HV+hv)*D+j;
            float ss=0.f;
            for (uint r=0;r<4;++r) ss+=norm[t][r];
            float g=1.f/(1.f+metal::precise::exp(-float(z[idx])));
            ACT v=ACT(y[t][j]*metal::precise::rsqrt(ss/float(D)+1e-6f));
            out[idx]=ACT(float(ACT(float(v)*float(gain[j])))*g);
        }
        """.replace("STATES", ", ".join(states)).replace("CONV", ", ".join(conv)),
    )


def can_fuse(cfg, x, history):
    """The short kernel shares a 128-wide head across 32 SIMD groups."""
    batch, length, _ = x.shape
    return (batch == 1 and (length == 1 or (history and 2 <= length <= 4))
            and cfg.linear_key_head_dim == cfg.linear_value_head_dim == 128
            and cfg.linear_num_key_heads == 16 and cfg.linear_num_value_heads == 32
            and cfg.linear_conv_kernel_dim == 4 and cfg.output_gate_type == "sigmoid"
            and cfg.rms_norm_eps == 1e-6 and x.dtype == mx.bfloat16)


def short_gdn(layer, qkv, z, ab, cs, state):
    sg = 32
    _, t, _ = qkv.shape
    hv = layer.cfg.linear_num_value_heads
    hk = layer.cfg.linear_num_key_heads
    core, *history = _kernel(t)(
        inputs=[qkv, cs, layer.conv_w, ab, layer.A_exp_neg, layer.dt_bias, state, z, layer.gdn_norm_w],
        template=[("T", t), ("HK", hk), ("HV", hv), ("SG", sg), ("ACT", qkv.dtype)],
        grid=(hv * sg * 32, 1, 1), threadgroup=(sg * 32, 1, 1),
        output_shapes=[z.shape] + [cs.shape] * t + [state.shape] * t,
        output_dtypes=[qkv.dtype] * (t + 1) + [mx.float32] * t,
    )
    return core, history[:t], history[t:]
