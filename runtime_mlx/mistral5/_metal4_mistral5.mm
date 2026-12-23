// Resident Mistral 5 dispatch plans, following the Qwen4 bridge. Each invocation uses a single Metal 4 compute
// encoder. Weight storage is borrowed from MLX, never copied into another pack.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

namespace {
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Address = MTLGPUAddress;

// DLPack's unversioned DLManagedTensor ABI. MLX uses the Metal device type
// with id<MTLBuffer> in data and the view offset in bytes.
struct Tensor {
    void *data;
    int32_t deviceType, deviceId, ndim;
    uint8_t code, bits;
    uint16_t lanes;
    int64_t *shape, *strides;
    uint64_t offset;
};

struct Managed {
    Tensor tensor;
    void *context;
    void (*release)(Managed *);
};

// A snapshot can outlive both the model and its cache. A leased output is
// reusable only when MLX releases the very last view into the allocation.
struct Pool {
    std::mutex lock;
    std::deque<Buffer> free;
    std::vector<Buffer> retired;
    // Only the encoder thread changes this set or Metal residency. DLPack
    // deleters can run on arbitrary threads and only queue retirements.
    std::unordered_set<const void *> owned;
    size_t bytes = 0;
    Buffer take(size_t n) {
        std::lock_guard guard(lock);
        for (auto it = free.end(); it != free.begin();) {
            --it;
            if ((*it).length == n) {
                Buffer b = *it;
                free.erase(it);
                bytes -= n;
                return b;
            }
        }
        return nil;
    }
    void put(Buffer b) {
        std::lock_guard guard(lock);
        // Prefer the active width. Permanently keeping older, smaller
        // frames would force a new allocation for every four-token pass.
        bytes += b.length;
        free.push_back(b);
        while (bytes > (256u << 20)) {
            bytes -= free.front().length;
            retired.push_back(free.front());
            free.pop_front();
        }
    }
};
struct Allocation {
    Buffer buffer;
    std::weak_ptr<Pool> pool;
    ~Allocation() {
        if (auto p = pool.lock()) p->put(buffer);
    }
};
struct Lease {
    Managed dl;
    std::shared_ptr<Allocation> storage;
    int64_t shape[5], strides[5];
};

struct Binding {
    int32_t slot;  // Negative slots are per-call inputs and outputs.
    uint32_t offset;
};
struct Op {
    Pipeline pipeline;
    MTLSize grid, threads;
    bool groups, barrier;
    id<MTL4ArgumentTable> arguments;
};
struct Runner {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTL4CommandQueue> queue;
    id<MTL4CommandAllocator> spare;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    NSError *failure = nil;
    std::vector<Buffer> cachedTransient;
    std::unordered_set<const void *> external;
    uint64_t transientCommits = 0, residentCommits = 0;
    id<MTLResidencySet> resident, transient;
    id<MTLLibrary> mlx;
    std::vector<Buffer> buffers;
    std::vector<Address> addresses;
    std::vector<Pipeline> pipelines;
    struct Plan {
        uint32_t inputCount = 0;
        Buffer addresses;
        std::vector<Address> staged;
        id<MTL4CommandAllocator> allocator;
        id<MTL4CommandBuffer> commands;
        bool ready = false;
        std::vector<Op> ops;
    };
    std::vector<Plan> plans;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    std::string error;
    double gpuSeconds = 0;
    uint64_t submissions = 0;
    bool dirty = false;

    ~Runner() {
        if (queue && resident) [queue removeResidencySet:resident];
        [resident removeAllAllocations];
        [resident commit];
        if (queue && transient) [queue removeResidencySet:transient];
        [transient removeAllAllocations];
        [transient commit];
    }

    int fail(NSString *message) {
        error = (message ?: @"Metal 4 operation failed").UTF8String;
        return -1;
    }
    // DLPack provides a buffer plus a byte offset. Never assume a view
    // starts at the allocation base or that an expanded array is dense.
    Buffer view(const Tensor *t) const {
        if (!t || t->deviceType != 8 || t->deviceId || !t->data ||
            t->ndim < 0 || !t->bits || (t->bits % 8) || t->lanes != 1) return nil;
        Buffer b = (__bridge Buffer)t->data;
        if (b.device != device || t->offset >= b.length) return nil;
        size_t limit = (b.length - t->offset) / (t->bits / 8);
        size_t elements = 1;
        for (int i = t->ndim - 1; i >= 0; --i) {
            if (t->shape[i] <= 0 || uint64_t(t->shape[i]) > limit / elements) return nil;
            if (t->strides && t->shape[i] > 1 && t->strides[i] != int64_t(elements)) return nil;
            elements *= t->shape[i];
        }
        return elements <= limit ? b : nil;
    }

    int bind(Buffer b, size_t offset) {
        if (!b || offset >= b.length || b.device != device)
            return fail(@"Invalid Metal buffer or view offset");
        [resident addAllocation:b];
        buffers.push_back(b);
        addresses.push_back(b.gpuAddress + offset);
        dirty = true;
        return int(buffers.size()) - 1;
    }

    void registerOutput(Buffer b) {
        pool->owned.insert((__bridge const void *)b);
        [resident addAllocation:b];
        dirty = true;
    }

    void flushResident() {
        std::vector<Buffer> retired;
        {
            std::lock_guard guard(pool->lock);
            retired.swap(pool->retired);
        }
        for (Buffer b : retired) {
            pool->owned.erase((__bridge const void *)b);
            [resident removeAllocation:b];
            dirty = true;
        }
        if (dirty) {
            [resident commit];
            ++residentCommits;
            dirty = false;
        }
    }

    int bindInputs(Plan& plan, Tensor **tensors, size_t n, bool stage = false) {
        if (n != plan.inputCount) return fail(@"Invalid Metal input count");
        auto args = static_cast<Address *>(plan.addresses.contents);
        // Stage only private allocations. Never overwrite the shared address
        // table while an earlier dispatch can still be reading it.
        if (stage) {
            plan.staged.resize(n);
            args = plan.staged.data();
        } else if (!tensors) {
            if (plan.staged.size() != n) return fail(@"No prepared Metal bindings");
            memcpy(args, plan.staged.data(), n * sizeof(Address));
        }
        bool changed = false;
        std::vector<Buffer> current;
        for (size_t i = 0; tensors && i < n; ++i) {
            auto t = tensors[i];
            Buffer b = view(t);
            if (!b) return fail(@"Expected a contiguous Metal input");
            args[i] = b.gpuAddress + t->offset;
            if (!pool->owned.contains(t->data)) {
                if (std::find(current.begin(), current.end(), b) == current.end()) {
                    current.push_back(b);
                    changed |= !external.contains(t->data);
                }
            }
        }
        if (stage) return current.empty();
        // Cache the most recent external set. A set shrinking without
        // additions (for instance, leaving prefill) must also release MLX.
        if (changed || current.size() != cachedTransient.size()) {
            [transient removeAllAllocations];
            external.clear();
            cachedTransient = std::move(current);
            for (Buffer b : cachedTransient) {
                if (external.insert((__bridge const void *)b).second)
                    [transient addAllocation:b];
            }
            [transient commit];
            ++transientCommits;
        }
        return 0;
    }

    // Interleave CPU encoding with the previous GPU execution. The buffer
    // and its argument tables contain only stable bindings. Per-call GPU
    // addresses live in a shared table read by the kernels at execution.
    int encode(Plan& plan) {
        [plan.allocator reset];
        [plan.commands beginCommandBufferWithAllocator:plan.allocator];
        id<MTL4ComputeCommandEncoder> enc = [plan.commands computeCommandEncoder];
        if (!enc) return fail(@"Could not start a Metal 4 compute encoder");
        for (auto& op : plan.ops) {
            if (op.barrier) {
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                            visibilityOptions:MTL4VisibilityOptionDevice];
            }
            [enc setComputePipelineState:op.pipeline];
            [enc setArgumentTable:op.arguments];
            if (op.groups) [enc dispatchThreadgroups:op.grid threadsPerThreadgroup:op.threads];
            else [enc dispatchThreads:op.grid threadsPerThreadgroup:op.threads];
        }
        [enc endEncoding];
        [plan.commands endCommandBuffer];
        plan.ready = true;
        return 0;
    }

    int submit(uint32_t index, Tensor **tensors, size_t n) {
        if (index >= plans.size() || plans[index].ops.empty()) return fail(@"Missing Mistral 5 plan");
        auto& plan = plans[index];
        flushResident();
        if (bindInputs(plan, tensors, n) < 0) return -1;
        if (!plan.ready && encode(plan) < 0) return -1;
        plan.ready = false;
        MTL4CommitOptions *options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            this->failure = feedback.error;
            this->gpuSeconds = feedback.GPUEndTime - feedback.GPUStartTime;
            dispatch_semaphore_signal(this->done);
        }];
        id<MTL4CommandBuffer> list[] = {plan.commands};
        [queue commit:list count:1 options:options];
        return 0;
    }

    int finish(uint32_t index) {
        auto& plan = plans[index];
        // The GPU still owns the submitted allocator. It becomes the spare
        // and cannot be reset until this method has waited for completion.
        std::swap(spare, plan.allocator);
        int status = 0;
        @try { status = encode(plan); }
        @catch (NSException *e) { status = fail(e.reason); }
        @finally { dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER); }
        if (failure) return fail(failure.localizedDescription);
        ++submissions;
        return status;
    }
};
} // namespace

extern "C" {
Runner *m5_create(const char *metallib) {
    @autoreleasepool {
        auto r = std::make_unique<Runner>();
        if (![r->device respondsToSelector:@selector(newMTL4CommandQueue)]) return nullptr;
        NSError *e = nil;
        r->queue = [r->device newMTL4CommandQueue];
        r->spare = [r->device newCommandAllocator];
        auto rd = [MTLResidencySetDescriptor new];
        r->resident = [r->device newResidencySetWithDescriptor:rd error:&e];
        r->transient = [r->device newResidencySetWithDescriptor:rd error:&e];
        r->mlx = [r->device newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&e];
        if (!r->queue || !r->spare ||
            !r->resident || !r->transient || !r->mlx) return nullptr;
        [r->queue addResidencySet:r->resident];
        [r->queue addResidencySet:r->transient];
        return r.release();
    }
}
void m5_destroy(Runner *r) { @autoreleasepool { delete r; } }
const char *m5_error(Runner *r) { return r->error.c_str(); }
double m5_gpu_ms(Runner *r) { return 1000 * r->gpuSeconds; }
uint64_t m5_submissions(Runner *r) { return r->submissions; }

uint64_t m5_resident_commits(Runner *r) { return r->residentCommits; }
uint64_t m5_transient_commits(Runner *r) { return r->transientCommits; }
uint64_t m5_pooled(Runner *r) { return r->pool->owned.size(); }
uint64_t m5_external(Runner *r) { return r->external.size(); }

int m5_weight(Runner *r, Tensor *t) {
    Buffer b = r->view(t);
    if (!b) return r->fail(@"Expected a contiguous Metal weight");
    return r->bind(b, t->offset);
}
int m5_buffer(Runner *r, size_t n, const void *src) {
    @autoreleasepool {
        auto b = [r->device newBufferWithLength:std::max(n, size_t(64)) options:MTLResourceStorageModeShared];
        if (src && b) memcpy(b.contents, src, n);
        return r->bind(b, 0);
    }
}
// All frame views and the whole rollback journal share one allocation.
// Each has its own shape, strides and lifetime, including after close().
static Managed *leaseView(const std::shared_ptr<Allocation>& storage, int ndim,
                          const int64_t *shape, int bits, size_t offset) {
    auto lease = std::make_unique<Lease>();
    lease->storage = storage;
    int64_t stride = 1;
    for (int j = ndim - 1; j >= 0; --j) {
        lease->shape[j] = shape[j];
        lease->strides[j] = stride;
        stride *= shape[j];
    }
    lease->dl.tensor = {(__bridge void *)storage->buffer, 8, 0, ndim, uint8_t(bits == 8 ? 1 : bits == 16 ? 4 : 2),
                        uint8_t(bits), 1, lease->shape, lease->strides, offset};
    lease->dl.context = lease.get();
    lease->dl.release = [](Managed *dl) { delete static_cast<Lease *>(dl->context); };
    return &lease.release()->dl;
}

Managed *m5_output(Runner *r, int ndim, const int64_t *shape, int bits, Tensor *source,
                   size_t prefix, Managed **frames) {
    @autoreleasepool {
        if (ndim < (frames ? 2 : 1) || ndim > 5 || (bits != 8 && bits != 16 && bits != 32)) return nullptr;
        size_t size = bits / 8;
        for (int j = ndim - 1; j >= 0; --j) {
            if (shape[j] < 1 || uint64_t(shape[j]) > r->device.maxBufferLength / size) return nullptr;
            size *= shape[j];
        }
        auto storage = std::make_shared<Allocation>();
        storage->buffer = r->pool->take(size);
        if (!storage->buffer) {
            storage->buffer = [r->device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!storage->buffer) return nullptr;
            r->registerOutput(storage->buffer);
        }
        storage->pool = r->pool;
        if (prefix != SIZE_MAX) {
            auto dst = static_cast<char *>(storage->buffer.contents);
            if (prefix) {
                Buffer old = r->view(source);
                if (!old || prefix > size || prefix > old.length - source->offset) return nullptr;
                memcpy(dst, static_cast<const char *>(old.contents) + source->offset, prefix);
            }
            memset(dst + prefix, 0, size - prefix);
        }
        if (frames) {
            size_t frame = size / shape[0];
            for (int j = 0; j < shape[0]; ++j)
                frames[j] = leaseView(storage, ndim - 1, shape + 1, bits, frame * j);
        }
        return leaseView(storage, ndim, shape, bits, 0);
    }
}
void m5_release(Managed *dl) { dl->release(dl); }

int m5_pipeline(Runner *r, const char *name, const char *src, int fast) {
    @autoreleasepool {
        NSError *error = nil;
        id<MTLLibrary> library = r->mlx;
        if (src) {
            auto opt = [MTLCompileOptions new];
            opt.languageVersion = MTLLanguageVersion4_0;
            opt.mathMode = fast ? MTLMathModeFast : MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsFast;
            library = [r->device newLibraryWithSource:@(src) options:opt error:&error];
            if (!library) return r->fail(error.localizedDescription);
        }
        auto function = [library newFunctionWithName:@(name)];
        if (!function) return r->fail(error.localizedDescription ?: @(name));
        auto pso = [r->device newComputePipelineStateWithFunction:function error:&error];
        if (!pso) return r->fail(error.localizedDescription);
        r->pipelines.push_back(pso);
        return int(r->pipelines.size()) - 1;
    }
}
int m5_plan(Runner *r, uint32_t count) {
    @autoreleasepool {
        Runner::Plan plan;
        plan.inputCount = count;
        plan.commands = [r->device newCommandBuffer];
        plan.allocator = [r->device newCommandAllocator];
        plan.addresses = [r->device newBufferWithLength:std::max(size_t(64), sizeof(Address) * count)
                                               options:MTLResourceStorageModeShared];
        if (!plan.commands || !plan.allocator || !plan.addresses)
            return r->fail(@"Failed to allocate a Metal 4 plan");
        [r->resident addAllocation:plan.addresses];
        r->dirty = true;
        r->plans.push_back(std::move(plan));
        return int(r->plans.size()) - 1;
    }
}
int m5_op(Runner *r, uint32_t plan, uint32_t kernel, const uint32_t *s,
          const Binding *bindings, uint32_t n) {
    if (plan >= r->plans.size() || kernel >= r->pipelines.size() || n > 31)
        return r->fail(@"Invalid Mistral 5 dispatch");
    auto p = r->pipelines[kernel];
    if (s[3] * s[4] * s[5] > p.maxTotalThreadsPerThreadgroup)
        return r->fail(@"Mistral 5 threadgroup exceeds the pipeline limit");
    // Pre-bind immutable weights, constants and scratch. Replay only needs
    // to patch the small set of cache and activation addresses that changed.
    @autoreleasepool {
        auto desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = n;
        NSError *error = nil;
        auto table = [r->device newArgumentTableWithDescriptor:desc error:&error];
        if (!table) return r->fail(error.localizedDescription);
        Op op {p, MTLSizeMake(s[0],s[1],s[2]), MTLSizeMake(s[3],s[4],s[5]),
               bool(s[6]), bool(s[7]), table};
        for (uint32_t i = 0; i < n; ++i) {
            auto [slot, offset] = bindings[i];
            if (slot >= int(r->buffers.size()) || slot < -int(r->plans[plan].inputCount))
                return r->fail(@"Invalid Mistral 5 argument index");
            if (slot < 0) {
                if (offset) return r->fail(@"Indirect offsets belong to the shader");
                [table setAddress:r->plans[plan].addresses.gpuAddress + sizeof(Address) * (-slot - 1) atIndex:i];
            }
            else {
                if (r->addresses[slot] - r->buffers[slot].gpuAddress + offset >= r->buffers[slot].length)
                    return r->fail(@"Mistral 5 binding outside allocation");
                [table setAddress:r->addresses[slot] + offset atIndex:i];
            }
        }
        r->plans[plan].ops.push_back(std::move(op));
        return 0;
    }
}
int m5_stage(Runner *r, uint32_t plan, Tensor **args, uint32_t count) {
    if (plan >= r->plans.size() || !args) return r->fail(@"Missing Metal plan or bindings");
    return r->bindInputs(r->plans[plan], args, count, true);
}
int m5_run(Runner *r, uint32_t plan, Tensor **args, uint32_t count) {
    @autoreleasepool {
        @try { return r->submit(plan, args, count); }
        @catch (NSException *e) { return r->fail(e.reason); }
    }
}
int m5_wait(Runner *r, uint32_t plan) {
    @autoreleasepool { return r->finish(plan); }
}
}
