// Resident Qwen4 dispatch plans. Each invocation uses a single Metal 4 compute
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
        while (bytes > (512u << 20)) {
            bytes -= free.front().length;
            retired.push_back(free.front());
            free.pop_front();
        }
    }
};
struct Lease {
    Managed dl;
    Buffer buffer;
    std::weak_ptr<Pool> pool;
    int64_t shape[5], strides[5];
};

struct Binding {
    int32_t slot;  // Negative slots are per-call inputs and outputs.
    uint32_t offset;
};
struct Dynamic {
    id<MTL4ArgumentTable> table;
    uint32_t argument, input, offset;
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
    // Target and draft alternate on the same queue. Keep only the most
    // recent external allocations of each, even across changes of width.
    std::vector<Buffer> cachedTransient[2];
    std::unordered_set<const void *> external;
    uint64_t transientCommits = 0, residentCommits = 0;
    id<MTLResidencySet> resident, transient;
    id<MTLLibrary> mlx;
    std::vector<Buffer> buffers;
    std::vector<Address> addresses;
    std::vector<Pipeline> pipelines;
    struct Plan {
        bool draft = false;
        uint32_t inputCount = 0;
        Buffer addresses;
        std::vector<Dynamic> indirect, direct;
        std::vector<Address> inputs, staged;
        id<MTL4CommandAllocator> allocator;
        id<MTL4CommandBuffer> commands;
        bool ready = false, prepared = false;
        std::vector<Op> ops;
    };
    std::vector<Plan> plans;
    std::shared_ptr<Pool> pool = std::make_shared<Pool>();
    std::string error;
    double gpuSeconds = 0;
    uint64_t submissions = 0;
    bool dirty = false;

    ~Runner() {
        if (residentCommits) [resident endResidency];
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
            if (!residentCommits) [resident requestResidency];
            ++residentCommits;
            dirty = false;
        }
    }

    int bindInputs(Plan& plan, Tensor **tensors, size_t n, bool stage = false) {
        if (n != plan.inputCount) return fail(@"Invalid Qwen4 input count");
        if (!plan.addresses) {
            size_t count = plan.indirect.size();
            plan.addresses = [device newBufferWithLength:std::max(size_t(64), count * sizeof(Address))
                                                  options:MTLResourceStorageModeShared];
            if (!plan.addresses) return fail(@"Failed to allocate Metal address table");
            [resident addAllocation:plan.addresses];
            dirty = true;
            plan.inputs.resize(n);
            plan.staged.resize(count);
            for (size_t i = 0; i < count; ++i) {
                const auto& b = plan.indirect[i];
                [b.table setAddress:plan.addresses.gpuAddress + i * sizeof(Address) atIndex:b.argument];
            }
        }
        std::vector<Buffer> current;
        for (size_t i = 0; i < n; ++i) {
            auto t = tensors[i];
            Buffer b = view(t);
            // Return a one-based index for MLX to materialize a strided
            // input. Dense views, including nonzero offsets, need no copy.
            if (!b) return stage ? 0 : int(i + 1);
            Address address = b.gpuAddress + t->offset;
            // MLX's precompiled attention kernels take direct K/V pointers.
            // Refresh those bindings only on cache replacement or growth.
            if (plan.inputs[i] != address) {
                for (const auto& ref : plan.direct) {
                    if (ref.input != i) continue;
                    if (stage) return 0;
                    [ref.table setAddress:address + ref.offset atIndex:ref.argument];
                    plan.ready = false;
                }
                plan.inputs[i] = address;
            }
            if (!pool->owned.contains(t->data) &&
                std::find(current.begin(), current.end(), b) == current.end()) {
                current.push_back(b);
            }
        }
        for (size_t i = 0; i < plan.indirect.size(); ++i) {
            const auto& b = plan.indirect[i];
            plan.staged[i] = plan.inputs[b.input] + b.offset;
        }
        auto& cached = cachedTransient[plan.draft];
        // The GPU can still be reading the current address table. Only
        // prepare the next CPU copy when the external resources match.
        if (stage) return current == cached;
        if (current != cached) {
            [transient removeAllAllocations];
            external.clear();
            cached = std::move(current);
            for (const auto& list : cachedTransient) {
                for (Buffer b : list) {
                    if (external.insert((__bridge const void *)b).second)
                        [transient addAllocation:b];
                }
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
        if (index >= plans.size() || plans[index].ops.empty()) return fail(@"Missing Qwen4 plan");
        auto& plan = plans[index];
        if (tensors) {
            int status = bindInputs(plan, tensors, n);
            if (status) return status;
        } else if (!plan.prepared || n != plan.inputCount) {
            return fail(@"Missing prepared Qwen4 bindings");
        }
        plan.prepared = false;
        if (!plan.staged.empty())
            memcpy(plan.addresses.contents, plan.staged.data(), plan.staged.size() * sizeof(Address));
        flushResident();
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
Runner *q4_create(const char *metallib) {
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
void q4_destroy(Runner *r) { @autoreleasepool { delete r; } }
const char *q4_error(Runner *r) { return r->error.c_str(); }
double q4_gpu_ms(Runner *r) { return 1000 * r->gpuSeconds; }
uint64_t q4_submissions(Runner *r) { return r->submissions; }

uint64_t q4_resident_commits(Runner *r) { return r->residentCommits; }
uint64_t q4_transient_commits(Runner *r) { return r->transientCommits; }
uint64_t q4_pooled(Runner *r) { return r->pool->owned.size(); }
uint64_t q4_external(Runner *r) { return r->external.size(); }

int q4_is_slice(const Tensor *view, const Tensor *base, size_t byteOffset) {
    return view->data == base->data && view->offset == base->offset + byteOffset;
}

int q4_weight(Runner *r, Tensor *t) {
    Buffer b = r->view(t);
    if (!b) return r->fail(@"Expected a contiguous Metal weight");
    return r->bind(b, t->offset);
}
int q4_buffer(Runner *r, size_t n, const void *src) {
    @autoreleasepool {
        auto b = [r->device newBufferWithLength:std::max(n, size_t(64)) options:MTLResourceStorageModeShared];
        if (src && b) memcpy(b.contents, src, n);
        return r->bind(b, 0);
    }
}
int q4_upload(Runner *r, uint32_t slot, Tensor *t, size_t size) {
    Buffer b = r->view(t);
    if (!b || slot >= r->buffers.size() || size > b.length - t->offset || size > r->buffers[slot].length)
        return r->fail(@"Invalid Qwen4 upload");
    memcpy(r->buffers[slot].contents, static_cast<const char *>(b.contents) + t->offset, size);
    return 0;
}
Managed *q4_output(Runner *r, int ndim, const int64_t *shape, int bits) {
    @autoreleasepool {
        if (ndim < 1 || ndim > 5 || (bits != 16 && bits != 32)) return nullptr;
        auto lease = std::make_unique<Lease>();
        size_t count = 1;
        for (int j = ndim - 1; j >= 0; --j) {
            if (shape[j] < 1 || uint64_t(shape[j]) > r->device.maxBufferLength / count) return nullptr;
            lease->shape[j] = shape[j];
            lease->strides[j] = count;
            count *= shape[j];
        }
        size_t size = count * (bits / 8);
        if (size > r->device.maxBufferLength) return nullptr;
        lease->pool = r->pool;
        lease->buffer = r->pool->take(size);
        if (!lease->buffer) {
            lease->buffer = [r->device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (!lease->buffer) return nullptr;
            r->registerOutput(lease->buffer);
        }
        lease->dl.tensor = {(__bridge void *)lease->buffer, 8, 0, ndim, uint8_t(bits == 16 ? 4 : 2),
                            uint8_t(bits), 1, lease->shape, lease->strides, 0};
        lease->dl.context = lease.get();
        lease->dl.release = [](Managed *dl) {
            std::unique_ptr<Lease> l(static_cast<Lease *>(dl->context));
            if (auto p = l->pool.lock()) p->put(l->buffer);
        };
        return &lease.release()->dl;
    }
}
void q4_release(Managed *dl) { dl->release(dl); }

int q4_pipeline(Runner *r, const char *name, const char *src, const int32_t *fc, int count) {
    @autoreleasepool {
        NSError *error = nil;
        id<MTLLibrary> library = r->mlx;
        if (src) {
            auto opt = [MTLCompileOptions new];
            opt.languageVersion = MTLLanguageVersion4_0;
            opt.mathMode = MTLMathModeSafe;
            opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            library = [r->device newLibraryWithSource:@(src) options:opt error:&error];
            if (!library) return r->fail(error.localizedDescription);
        }
        id<MTLFunction> function;
        if (count) {
            auto c = [MTLFunctionConstantValues new];
            for (int i = 0; i < count; ++i) {
                int k = fc[2*i], val = fc[2*i+1];
                bool flag = val != 0;
                if (k == 26) [c setConstantValue:&val type:MTLDataTypeInt atIndex:k];
                else [c setConstantValue:&flag type:MTLDataTypeBool atIndex:k];
            }
            function = [library newFunctionWithName:@(name) constantValues:c error:&error];
        } else {
            function = [library newFunctionWithName:@(name)];
        }
        if (!function) return r->fail(error.localizedDescription ?: @(name));
        auto pso = [r->device newComputePipelineStateWithFunction:function error:&error];
        if (!pso) return r->fail(error.localizedDescription);
        r->pipelines.push_back(pso);
        return int(r->pipelines.size()) - 1;
    }
}
int q4_plan(Runner *r, int draft) {
    @autoreleasepool {
        Runner::Plan plan;
        plan.draft = draft;
        plan.commands = [r->device newCommandBuffer];
        plan.allocator = [r->device newCommandAllocator];
        if (!plan.commands || !plan.allocator) return r->fail(@"Failed to allocate a Metal 4 plan");
        r->plans.push_back(std::move(plan));
        return int(r->plans.size()) - 1;
    }
}
int q4_op(Runner *r, uint32_t plan, uint32_t kernel, const uint32_t *s,
          const Binding *bindings, uint32_t n, uint32_t dynamicCount) {
    if (plan >= r->plans.size() || kernel >= r->pipelines.size() || n > 31)
        return r->fail(@"Invalid Qwen4 dispatch");
    auto p = r->pipelines[kernel];
    if (s[3] * s[4] * s[5] > p.maxTotalThreadsPerThreadgroup)
        return r->fail(@"Qwen4 threadgroup exceeds the pipeline limit");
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
        auto& dynamic = s[8] ? r->plans[plan].indirect : r->plans[plan].direct;
        for (uint32_t i = 0; i < n; ++i) {
            auto [slot, offset] = bindings[i];
            if (slot >= int(r->buffers.size()) || slot < -int(dynamicCount))
                return r->fail(@"Invalid Qwen4 argument index");
            if (slot < 0) dynamic.push_back({table, i, uint32_t(-slot - 1), offset});
            else {
                if (r->addresses[slot] - r->buffers[slot].gpuAddress + offset >= r->buffers[slot].length)
                    return r->fail(@"Qwen4 binding outside allocation");
                [table setAddress:r->addresses[slot] + offset atIndex:i];
            }
        }
        r->plans[plan].inputCount = dynamicCount;
        r->plans[plan].ops.push_back(std::move(op));
        return 0;
    }
}
int q4_stage(Runner *r, uint32_t index, Tensor **args, uint32_t count) {
    @autoreleasepool {
        if (index >= r->plans.size() || !args) return r->fail(@"Missing Qwen4 plan or bindings");
        auto& plan = r->plans[index];
        int status = r->bindInputs(plan, args, count, true);
        plan.prepared = status > 0;
        return status;
    }
}
int q4_run(Runner *r, uint32_t plan, Tensor **args, uint32_t count) {
    @autoreleasepool {
        @try { return r->submit(plan, args, count); }
        @catch (NSException *e) { return r->fail(e.reason); }
    }
}
int q4_wait(Runner *r, uint32_t plan) {
    @autoreleasepool { return r->finish(plan); }
}
}
