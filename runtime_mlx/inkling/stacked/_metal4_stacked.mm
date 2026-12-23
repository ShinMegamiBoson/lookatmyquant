// Persistent Metal 4 resources for the stacked Inkling decode and verify plans.
// All pointers in a plan are resolved once. Only shared inputs, the accepted
// path and the live cache change between submissions.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int kBindings = 16;
struct Dispatch {
    uint64_t pipeline, threads, x, y, z, count;
    std::array<uint64_t, kBindings> addresses;
    uint64_t barrier;
};
static_assert(sizeof(Dispatch) == 23 * sizeof(uint64_t));
static thread_local std::string lastError;
static void check(bool success, const char *what, NSError *error = nil) {
    if (!success)
        throw std::runtime_error(std::string(what) + (error ? ": " + std::string(error.localizedDescription.UTF8String) : ""));
}

// The projection, routing, attention and expert bodies are shared with MLX.
// These kernels replace the array operations between them.
static const char *support = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float inv_rms(float4 v, threadgroup float *s, uint tid) {
    float ss = 0;
    for (uint i = 0; i < 4; ++i) ss += v[i]*v[i];
    float part = simd_sum(ss);
    if ((tid & 31) == 0) s[tid >> 5] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float total = simd_sum(tid < 18 ? s[tid] : 0.f);
        if (!tid) s[0] = precise::rsqrt(total / 2304.f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s[0];
}

kernel void embed(const device uint *tokens, const device uchar2 *bytes,
                  const device half *scales, const device float4 *norm, device float4 *out,
                  uint i [[thread_index_in_threadgroup]], uint t [[threadgroup_position_in_grid]]) {
    uint row = tokens[t];
    uchar2 b = bytes[row*576+i];
    float4 v = (float4(b.x&15, b.x>>4, b.y&15, b.y>>4)-8.f) * float(scales[row*36+i/16]);
    threadgroup float sums[32];
    out[t*576+i] = v * inv_rms(v, sums, i) * norm[i];
}

kernel void normalize(const device float4 *x, const device float4 *w, device float4 *y,
                      uint i [[thread_index_in_threadgroup]], uint t [[threadgroup_position_in_grid]]) {
    threadgroup float sums[32];
    float4 v = x[t*576+i];
    y[t*576+i] = v * inv_rms(v, sums, i) * w[i];
}

// Normalize both inputs to the cross-pass gate. The first input can be
// shared between Q/K/V, the second always has one row per projection.
kernel void msg_norm(const device float4 *h, const device float4 *m, const device uint *meta,
                     device bfloat4 *y, uint i [[thread_index_in_threadgroup]],
                     uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup float sums[32];
    uint t = g.x % meta[0], q = g.x / meta[0];
    float4 v = g.y ? m[g.x*576+i] : h[(meta[1] ? t : g.x)*576+i];
    y[((q*2+g.y)*meta[0]+t)*576+i] = bfloat4(v * inv_rms(v, sums, i));
}

// MLX's GEMV for 2304 columns and 64/128 rows reduces four adjacent
// columns per lane, then 32 lanes, then eight partials in order.
template<typename X, typename W>
inline float dot2304(const device X *x, const device W *w, uint i, threadgroup float *s) {
    float v = 0.f;
    for (uint j = 4*i; j < 2304; j += 1024)
        for (uint k = 0; k < 4; ++k) v += float(x[j+k])*float(w[j+k]);
    for (ushort n = 16; n; n >>= 1) v += simd_shuffle_down(v, n);
    if (!(i & 31)) s[i >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) for (uint j = 1; j < 8; ++j) v += s[j];
    return v;
}
kernel void router(const device half *x, const device float *w, device float *logits, device float *full,
                   uint i [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup float s[8];
    float v = dot2304(x + g.y*2304, w + g.x*2304, i, s);
    if (!i) logits[g.y*128+g.x] = v;
    if (g.x < 9) {
        uint j = g.y*2304+g.x*256+i;
        full[j] = x[j];
    }
}
kernel void msg_down(const device bfloat *x, const device bfloat *dh, const device bfloat *dm,
                     device bfloat *y, uint i [[thread_index_in_threadgroup]],
                     uint3 g [[threadgroup_position_in_grid]], uint3 dim [[threadgroups_per_grid]]) {
    threadgroup float left[8], right[8];
    x += (g.z*2*dim.y+g.y)*2304;
    uint row = (g.z*64+g.x)*2304;
    bfloat a = bfloat(dot2304(x, dh+row, i, left));
    bfloat b = bfloat(dot2304(x+dim.y*2304, dm+row, i, right));
    if (!i) y[(g.z*dim.y+g.y)*64+g.x] = a + b;
}
kernel void msg_up(const device bfloat *x, const device bfloat *fm, device bfloat *y,
                   uint i [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                   uint3 dim [[threadgroups_per_grid]]) {
    uint row = g.x*64 + (i>>2), t = g.z*dim.y+g.y;
    float v = 0.f;
    for (uint j = (i&3)*4; j < 64; j += 16)
        for (uint k = 0; k < 4; ++k) v += float(x[t*64+j+k])*float(fm[(g.z*4608+row)*64+j+k]);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    if (!(i&3)) y[t*4608+row] = bfloat(v);
}
kernel void copy_rows(const device float4 *x, device float4 *y, uint i [[thread_position_in_grid]]) {
    y[i] = x[i];
}
kernel void unpack_qkv(const device float *x, device float *q, device float *k, device float *v,
                       device float *rel, device float *gate, uint2 p [[thread_position_in_grid]]) {
    uint i = p.x, t = p.y;
    x += t*8576;
    if (i < 1024) { k[t*1024+i] = x[3072+i]; v[t*1024+i] = x[4096+i]; }
    if (i < 384) rel[t*384+i] = x[5120+i];
    q[t*3072+i] = x[i];
    gate[t*3072+i] = x[5504+i];
}
kernel void append_kv(const device half *x, const device uint *meta, device half *kv,
                      uint2 p [[thread_position_in_grid]]) {
    uint h = p.x/128, c = p.x%128, t = p.y;
    kv[(h*meta[4]+meta[1]-meta[0]+t)*128+c] = x[(h*meta[0]+t)*128+c];
}

// One thread owns each cache channel. The destination index never exceeds
// the source on a causal path, so compaction can proceed in place.
kernel void commit_path(const device uint *path, const device uint *meta,
                        const device float *raw, device float *conv, device half *kv,
                        uint2 p [[thread_position_in_grid]]) {
    uint n = path[0], slot = p.y, i = p.x;
    if (!n) return;
    meta += 8*slot;
    if (i < 2048) {
        uint base = meta[1]-meta[0];
        device half *channel = kv + meta[7] + (i/128*meta[4])*128 + i%128;
        for (uint j=0; j<n; ++j)
            if (path[j+1] != j) channel[(base+j)*128] = channel[(base+path[j+1])*128];
        if (meta[5] && base+n > 1280)
            for (uint j=0; j<1024; ++j) channel[j*128] = channel[(base+n-1024+j)*128];
    }
    uint width = i < 2048 ? 1024 : 2304;
    uint offset = i < 2048 ? (i/1024)*1024 : 2048+((i-2048)/2304)*2304;
    conv += (slot*6656+offset)*3 + i-offset;
    raw += (slot*6656+offset)*16 + i-offset;
    for (uint j=0; j<3; ++j) {
        int r = int(n+j)-3;
        conv[j*width] = r < 0 ? conv[(r+3)*width] : raw[path[r+1]*width];
    }
}

// Select the coarse shortlist by descending float radix. A block retains
// the number of strictly greater scores on every pass. The last pass also
// assigns equal-score slots in ascending vocabulary order, like argpartition.
inline uint ordered(float x) {
    uint u = as_type<uint>(x == 0.f ? 0.f : x);
    return u ^ (int(u) < 0 ? 0xffffffffu : 0x80000000u);
}
kernel void histogram(const device float *x, const device uint *cfg,
                      const device uint *state, device uint *hist,
                      uint i [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint bins[256];
    atomic_store_explicit(bins+i, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint width = cfg[0], shift = cfg[3];
    uint prefix = shift == 24 ? 0 : state[g.y*3];
    uint mask = 0xffffff00u << shift;
    for (uint j=g.x*2048+i; j<min((g.x+1)*2048,width); j+=256) {
        uint u = ordered(x[g.y*width+j]);
        if ((u & mask) == prefix)
            atomic_fetch_add_explicit(bins+((u>>shift)&255), 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist[(g.y*cfg[2]+g.x)*256+i] = atomic_load_explicit(bins+i, memory_order_relaxed);
}
kernel void cutoff(const device uint *hist, const device uint *cfg, device uint *state,
                   device uint2 *offsets, uint i [[thread_index_in_threadgroup]],
                   uint t [[threadgroup_position_in_grid]]) {
    uint blocks = cfg[2], shift = cfg[3];
    state += t*3;
    offsets += t*blocks;
    hist += t*blocks*256;
    threadgroup uint bins[256], digit;
    uint sum = 0;
    for (uint j=0; j<blocks; ++j) sum += hist[j*256+i];
    bins[i] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!i) {
        uint rank = shift == 24 ? cfg[1] : state[1];
        uint d = 255;
        while (d && rank > bins[d]) rank -= bins[d--];
        digit = d;
        state[0] = (shift == 24 ? 0 : state[0]) | (d<<shift);
        state[1] = rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < blocks) {
        uint above = shift == 24 ? 0 : offsets[i].x;
        for (uint j=digit+1; j<256; ++j) above += hist[i*256+j];
        offsets[i] = uint2(above, hist[i*256+digit]);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (!i && !shift) {
        uint first = 0, equal = cfg[1]-state[1];
        for (uint j=0; j<blocks; ++j) {
            uint2 counts = offsets[j];
            offsets[j] = uint2(first,equal);
            first += counts.x;
            equal += counts.y;
        }
    }
}
kernel void shortlist(const device float *x, const device uint *cfg, const device uint *state,
                      const device uint2 *offsets, device uint *ids,
                      uint i [[thread_index_in_threadgroup]], uint2 g [[threadgroup_position_in_grid]]) {
    threadgroup atomic_uint allocated;
    uint2 pos = offsets[g.y*cfg[2]+g.x];
    if (!i) atomic_store_explicit(&allocated, pos.x, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cutoff = state[g.y*3], end = min((g.x+1)*2048,cfg[0]);
    x += g.y*cfg[0];
    ids += g.y*cfg[1];
    for (uint j=g.x*2048+i; j<end; j+=256) {
        uint v = ordered(x[j]);
        if (v > cutoff)
            ids[atomic_fetch_add_explicit(&allocated, 1u, memory_order_relaxed)] = j;
        if (v == cutoff && pos.y < cfg[1]) {
            uint rank = pos.y;
            for (uint k=g.x*2048; k<j && rank<cfg[1]; ++k) rank += ordered(x[k]) == cutoff;
            if (rank < cfg[1]) ids[rank] = j;
        }
    }
}
kernel void refine(const device uint *ids, const device float *delta, const device uint *cfg,
                   device float *scores, uint2 p [[thread_position_in_grid]]) {
    if (p.x < cfg[1]) {
        uint j = p.y*cfg[1]+p.x;
        scores[p.y*cfg[0]+ids[j]] += delta[j];
    }
}
kernel void softcap(const device uint *cfg, device float *scores, uint2 p [[thread_position_in_grid]]) {
    if (p.x < cfg[0]) {
        uint j = p.y*cfg[0]+p.x;
        scores[j] = precise::tanh(scores[j]/30.f)*30.f;
    }
}
kernel void choose(const device float *scores, const device uint *cfg, device uint *ids,
                   uint i [[thread_index_in_threadgroup]], uint t [[threadgroup_position_in_grid]]) {
    threadgroup float best[8];
    threadgroup uint index[8];
    float v = -INFINITY;
    uint id = 0;
    for (uint j=i; j<cfg[0]; j+=256) {
        float x = scores[t*cfg[0]+j];
        if (x > v) { v=x; id=j; }
    }
    float top = simd_max(v);
    uint first = simd_min(v == top ? id : UINT_MAX);
    if (!(i&31)) { best[i>>5] = top; index[i>>5] = first; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < 32) {
        top = simd_max(i < 8 ? best[i] : -INFINITY);
        first = simd_min(i < 8 && best[i] == top ? index[i] : UINT_MAX);
        if (!i) ids[t] = first;
    }
}
kernel void walk(const device uint *ids, const device uint *tokens, const device int *parents,
                 const device uint *meta, device uint *path) {
    uint n=1, node=0;
    path[1]=0;
    for (uint j=1; j<meta[0]; ++j)
        if (parents[j] == int(node) && tokens[j] == ids[node]) { node=j; path[++n]=node; }
    path[0]=n;
}
)MSL";

struct BoundDispatch {
    id<MTLComputePipelineState> pipeline;
    id<MTL4ArgumentTable> args;
    MTLSize groups, threads;
    bool barrier;
};

struct Runner {
    id<MTLLibrary> shared;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTL4CommandQueue> queue = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> allocator = [dev newCommandAllocator];
    id<MTL4CommandBuffer> commands = [dev newCommandBuffer];

    std::vector<std::vector<BoundDispatch>> plans;
    id<MTLResidencySet> resident;
    std::vector<id<MTLBuffer>> buffers;
    std::vector<id<MTLComputePipelineState>> pipelines;
    double gpuSeconds = 0;
    bool dirty = true;

    Runner() {
        check(dev && queue && allocator && commands, "Metal 4 unavailable");
        NSError *err = nil;
        auto rs = [MTLResidencySetDescriptor new];
        rs.initialCapacity = 1024;
        resident = [dev newResidencySetWithDescriptor:rs error:&err];
        check(resident != nil, "residency set", err);
        [queue addResidencySet:resident];
    }
    ~Runner() {
        [queue removeResidencySet:resident];
        [resident removeAllAllocations];
        [resident commit];
    }

    // A no-copy binding is only used for immutable, page-aligned weights.
    // Python holds the source arrays until after the residency set is removed.
    void *allocate(size_t size, void *source, uint64_t *address) {
        id<MTLBuffer> buf = nil;
        if (source && size >= 1024*1024 && (uintptr_t(source) | size) % NSPageSize() == 0)
            buf = [dev newBufferWithBytesNoCopy:source length:size options:MTLResourceStorageModeShared deallocator:nil];
        if (!buf) {
            buf = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
            check(buf != nil, "Metal buffer allocation");
            if (source) memcpy(buf.contents, source, size);
        }
        buffers.push_back(buf);
        [resident addAllocation:buf];
        dirty = true;
        *address = buf.gpuAddress;
        return buf.contents;
    }

    int pipeline(const char *source, const char *name) {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSError *err = nil;
        if (!source && !shared) shared = [dev newLibraryWithSource:@(support) options:opts error:&err];
        auto lib = source ? [dev newLibraryWithSource:@(source) options:opts error:&err] : shared;
        check(lib != nil, name, err);
        auto fn = [lib newFunctionWithName:@(name)];
        check(fn != nil, name);
        auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        check(pso != nil, name, err);
        pipelines.push_back(pso);
        return int(pipelines.size()) - 1;
    }

    // Each width has stable bindings, even when the active cache changes.
    // Avoid thousands of Objective-C argument updates per token.
    int prepare(const Dispatch *ops, size_t count) {
        std::vector<BoundDispatch> plan;
        plan.reserve(count);
        auto desc = [MTL4ArgumentTableDescriptor new];
        for (size_t i = 0; i < count; ++i) {
            const auto &op = ops[i];
            check(op.pipeline < pipelines.size() && op.count <= kBindings, "invalid Metal plan");
            auto pipeline = pipelines[op.pipeline];
            check(op.threads <= pipeline.maxTotalThreadsPerThreadgroup, "unsupported threadgroup");
            desc.maxBufferBindCount = op.count;
            NSError *err = nil;
            auto table = [dev newArgumentTableWithDescriptor:desc error:&err];
            check(table != nil, "argument table", err);
            for (NSUInteger j = 0; j < op.count; ++j)
                [table setAddress:op.addresses[j] atIndex:j];
            plan.push_back({pipeline, table, MTLSizeMake(op.x, op.y, op.z),
                            MTLSizeMake(op.threads, 1, 1), bool(op.barrier)});
        }
        plans.emplace_back(std::move(plan));
        return int(plans.size()) - 1;
    }

    void run(int index, bool skipFirst, bool skipLast) {
        const auto &plan = plans.at(index);
        if (dirty) {
            [resident commit];
            dirty = false;
        }
        [allocator reset];
        [commands beginCommandBufferWithAllocator:allocator];
        id<MTL4ComputeCommandEncoder> enc = [commands computeCommandEncoder];
        check(enc != nil, "compute encoder");
        for (size_t i = skipFirst; i < plan.size() - skipLast; ++i) {
            const auto &op = plan[i];
            if (i != skipFirst && op.barrier) {
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                             visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [enc setComputePipelineState:op.pipeline];
            [enc setArgumentTable:op.args];
            [enc dispatchThreadgroups:op.groups threadsPerThreadgroup:op.threads];
        }
        [enc endEncoding];
        [commands endCommandBuffer];
        id<MTL4CommandBuffer> batch[] = {commands};
        // Completion also reports GPU faults. A queue signal alone cannot
        // distinguish a completed dispatch from a failed command buffer.
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        __block NSError *error = nil;
        __block double seconds = 0;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
            error = info.error;
            seconds = info.GPUEndTime - info.GPUStartTime;
            dispatch_semaphore_signal(done);
        }];
        [queue commit:batch count:1 options:options];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        check(!error, "Metal 4 submission failed", error);
        gpuSeconds += seconds;
    }
};

template <class F, class T> T protect(F f, T failure) {
    @autoreleasepool {
        try {
            @try { return f(); }
            @catch (NSException *ex) { lastError = ex.description.UTF8String; }
        } catch (const std::exception &e) { lastError = e.what(); }
        return failure;
    }
}
} // namespace

extern "C" {
const char *ink_error() { return lastError.c_str(); }
Runner *ink_new() { return protect([] { return new Runner(); }, (Runner *)nullptr); }
double ink_gpu_seconds(Runner *r) { return r->gpuSeconds; }
void ink_delete(Runner *r) { @autoreleasepool { delete r; } }
void *ink_buffer(Runner *r, size_t size, void *source, uint64_t *address) {
    return protect([&] { return r->allocate(size, source, address); }, (void *)nullptr);
}
int ink_pipeline(Runner *r, const char *source, const char *name) {
    return protect([&] { return r->pipeline(source, name); }, -1);
}
int ink_prepare(Runner *r, const Dispatch *ops, size_t count) {
    return protect([&] { return r->prepare(ops, count); }, -1);
}
int ink_run(Runner *r, int plan, int skipFirst, int skipLast) {
    return protect([&] { r->run(plan, skipFirst, skipLast); return 0; }, -1);
}
}
