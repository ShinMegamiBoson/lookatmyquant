// Share the packaged MTL4CommandBuffer, DLPack leases and persistent resident
// and cachedTransient sets. All operations in a plan use one compute encoder.
#include "../mistral5/_metal4_mistral5.mm"

// g4_replay waits for completion. Retire the last bindings before growing KV,
// keeping the compiled plans and their indirect address tables reusable.
extern "C" void g4_retire(Runner *r) {
    @autoreleasepool {
        [r->transient removeAllAllocations];
        [r->transient commit];
        ++r->transientCommits;
        r->cachedTransient.clear();
        r->external.clear();
    }
}

// A Gemma plan includes the complete verifier or all assistant iterations.
// Re-encode the next invocation while waiting for this submission's feedback.
extern "C" int g4_replay(Runner *r, uint32_t plan, Tensor **views, uint32_t count) {
    @autoreleasepool {
        @try {
            int status = r->submit(plan, views, count);
            if (status < 0) return status;
            return r->finish(plan);
        } @catch (NSException *e) {
            return r->fail(e.reason);
        }
    }
}
