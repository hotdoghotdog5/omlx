// SPDX-License-Identifier: MIT
// T1-3: Pure-CPU Objective-C++ ASan/UBSan Lifecycle Harness for v41::ResidencyArena
//
// Zero GPU touch: supplies pure-CPU mock MTLDevice / MTL4CommandQueue / MTLResidencySet /
// MTLBuffer / MTLHeap objects implementing the exact minimal selectors called by
// runtime/residency_arena.mm.
//
// Build & run (pure CPU):
//   clang++ -std=c++20 -fobjc-arc -O1 -g -Wall -Wextra -Werror \
//     -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -Iomlx/native/deepseek_v41_metal41/include \
//     -Iomlx/native/deepseek_v41_metal41/runtime \
//     omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm \
//     tests/cpp/test_residency_lifecycle_asan.mm \
//     -framework Foundation -framework Metal -o /tmp/test_residency_asan && /tmp/test_residency_asan

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "residency_arena.h"
#include "residency_lock_core.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

std::atomic<int64_t> g_live_buffers{0};
std::atomic<int64_t> g_live_sets{0};
std::atomic<int64_t> g_live_heaps{0};
std::atomic<uint64_t> g_next_gpu_addr{0x100000000ULL};

std::atomic<uint64_t> g_total_add_residency_set{0};
std::atomic<uint64_t> g_total_remove_residency_set{0};
std::atomic<uint64_t> g_total_request_residency{0};
std::atomic<uint64_t> g_total_end_residency{0};
std::atomic<uint64_t> g_total_rs_commits{0};
std::atomic<uint64_t> g_total_remove_alloc{0};
std::atomic<uint64_t> g_total_remove_all_alloc{0};

void reset_counters() {
    g_total_add_residency_set.store(0);
    g_total_remove_residency_set.store(0);
    g_total_request_residency.store(0);
    g_total_end_residency.store(0);
    g_total_rs_commits.store(0);
    g_total_remove_alloc.store(0);
    g_total_remove_all_alloc.store(0);
}

} // namespace

// ============================================================================
// Pure-CPU Mock Metal Objects (zero GPU / IOGPU driver calls)
// ============================================================================

@interface MockMTLBuffer : NSObject {
@public
    NSUInteger _length;
    uint64_t _gpuAddr;
    NSString* _label;
    uint64_t _tag;
}
- (instancetype)initWithLength:(NSUInteger)len label:(NSString*)label tag:(uint64_t)tag;
- (NSUInteger)length;
- (uint64_t)gpuAddress;
- (NSString*)label;
- (void)setLabel:(NSString*)label;
@end

@implementation MockMTLBuffer
- (instancetype)initWithLength:(NSUInteger)len label:(NSString*)label tag:(uint64_t)tag {
    if ((self = [super init])) {
        _length = len;
        _gpuAddr = g_next_gpu_addr.fetch_add(0x10000ULL);
        _label = [label copy];
        _tag = tag;
        g_live_buffers.fetch_add(1);
    }
    return self;
}
- (void)dealloc {
    g_live_buffers.fetch_sub(1);
}
- (NSUInteger)length { return _length; }
- (uint64_t)gpuAddress { return _gpuAddr; }
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
@end

@interface MockMTLHeap : NSObject {
@public
    NSUInteger _size;
}
- (instancetype)initWithSize:(NSUInteger)sz;
- (NSUInteger)size;
@end

@implementation MockMTLHeap
- (instancetype)initWithSize:(NSUInteger)sz {
    if ((self = [super init])) {
        _size = sz;
        g_live_heaps.fetch_add(1);
    }
    return self;
}
- (void)dealloc {
    g_live_heaps.fetch_sub(1);
}
- (NSUInteger)size { return _size; }
@end

@interface MockMTLResidencySet : NSObject {
@public
    NSMutableSet<id>* _allocs;
    NSString* _label;
    BOOL _resident;
    uint64_t _commitCount;
    uint64_t _requestCount;
    uint64_t _endCount;
}
- (instancetype)initWithLabel:(NSString*)label;
- (void)addAllocation:(id)alloc;
- (void)removeAllocation:(id)alloc;
- (void)removeAllAllocations;
- (void)commit;
- (void)requestResidency;
- (void)endResidency;
- (NSUInteger)allocationCount;
- (BOOL)containsAllocation:(id)alloc;
@end

@implementation MockMTLResidencySet
- (instancetype)initWithLabel:(NSString*)label {
    if ((self = [super init])) {
        _allocs = [NSMutableSet new];
        _label = [label copy];
        _resident = NO;
        _commitCount = 0;
        _requestCount = 0;
        _endCount = 0;
        g_live_sets.fetch_add(1);
    }
    return self;
}
- (void)dealloc {
    g_live_sets.fetch_sub(1);
}
- (void)addAllocation:(id)alloc {
    if (alloc != nil) [_allocs addObject:alloc];
}
- (void)removeAllocation:(id)alloc {
    if (alloc != nil) {
        [_allocs removeObject:alloc];
        g_total_remove_alloc.fetch_add(1);
    }
}
- (void)removeAllAllocations {
    [_allocs removeAllObjects];
    g_total_remove_all_alloc.fetch_add(1);
}
- (void)commit {
    _commitCount++;
    g_total_rs_commits.fetch_add(1);
}
- (void)requestResidency {
    _resident = YES;
    _requestCount++;
    g_total_request_residency.fetch_add(1);
}
- (void)endResidency {
    _resident = NO;
    _endCount++;
    g_total_end_residency.fetch_add(1);
}
- (NSUInteger)allocationCount { return [_allocs count]; }
- (BOOL)containsAllocation:(id)alloc { return [_allocs containsObject:alloc]; }
@end

@interface MockMTL4CommandQueue : NSObject {
@public
    NSMutableSet<id>* _attachedSets;
}
- (void)addResidencySet:(id)rs;
- (void)removeResidencySet:(id)rs;
- (void)removeResidencySets:(const id __unsafe_unretained *)sets count:(NSUInteger)count;
- (NSUInteger)attachedCount;
@end

@implementation MockMTL4CommandQueue
- (instancetype)init {
    if ((self = [super init])) {
        _attachedSets = [NSMutableSet new];
    }
    return self;
}
- (void)addResidencySet:(id)rs {
    if (rs != nil) {
        [_attachedSets addObject:rs];
        g_total_add_residency_set.fetch_add(1);
    }
}
- (void)removeResidencySet:(id)rs {
    if (rs != nil) {
        [_attachedSets removeObject:rs];
        g_total_remove_residency_set.fetch_add(1);
    }
}
- (void)removeResidencySets:(const id __unsafe_unretained *)sets count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) {
        if (sets[i] != nil) {
            [_attachedSets removeObject:sets[i]];
            g_total_remove_residency_set.fetch_add(1);
        }
    }
}
- (NSUInteger)attachedCount { return [_attachedSets count]; }
@end

@interface MockMTLDevice : NSObject {
@public
    uint64_t _workingSetBytes;
    BOOL _failNextResidencySet;
}
- (instancetype)initWithWorkingSetBytes:(uint64_t)ws;
- (uint64_t)recommendedMaxWorkingSetSize;
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
- (id)newResidencySetWithDescriptor:(MTLResidencySetDescriptor*)desc error:(NSError**)error;
@end

@implementation MockMTLDevice
- (instancetype)initWithWorkingSetBytes:(uint64_t)ws {
    if ((self = [super init])) {
        _workingSetBytes = ws;
        _failNextResidencySet = NO;
    }
    return self;
}
- (uint64_t)recommendedMaxWorkingSetSize { return _workingSetBytes; }
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    return [[MockMTLBuffer alloc] initWithLength:length label:@"mock_alloc" tag:0];
}
- (id)newResidencySetWithDescriptor:(MTLResidencySetDescriptor*)desc error:(NSError**)error {
    if (_failNextResidencySet) {
        _failNextResidencySet = NO;
        if (error) {
            *error = [NSError errorWithDomain:@"MockMTL" code:1
                                     userInfo:@{NSLocalizedDescriptionKey: @"injected set failure"}];
        }
        return nil;
    }
    return [[MockMTLResidencySet alloc] initWithLabel:desc ? desc.label : @"mock_rs"];
}
@end

namespace {

constexpr uint64_t kMiB = 1ULL << 20;
constexpr uint64_t kGiB = 1ULL << 30;

id<MTLBuffer> as_buf(MockMTLBuffer* b) { return (id<MTLBuffer>)b; }
id<MTLDevice> as_dev(MockMTLDevice* d) { return (id<MTLDevice>)d; }
id<MTL4CommandQueue> as_q(MockMTL4CommandQueue* q) { return (id<MTL4CommandQueue>)q; }
id<MTLResidencySet> as_rs(MockMTLResidencySet* rs) { return (id<MTLResidencySet>)rs; }
id<MTLHeap> as_heap(MockMTLHeap* h) { return (id<MTLHeap>)h; }

// Test 1: Set 24 registration -> re-registration preserves ALL live scratch buffers
// (buf_zero_page_ids[0..2], buf_freed_pages_hdrs[0..2], buf_freed_pages_entries_slots[0..2], etc.)
// AND releases all mock objects cleanly on close() (zero leak!).
void test_set24_reregister_and_leak_free_close() {
    reset_counters();
    {
        @autoreleasepool {
            MockMTLDevice* dev = [[MockMTLDevice alloc] initWithWorkingSetBytes:486ULL * kGiB];
            MockMTL4CommandQueue* q4 = [MockMTL4CommandQueue new];
            v41::ResidencyArena arena(as_dev(dev), as_q(q4));

            std::vector<id<MTLBuffer>> buf_zero_page_ids;
            std::vector<id<MTLBuffer>> buf_freed_pages_hdrs;
            std::vector<id<MTLBuffer>> buf_freed_pages_entries;
            for (uint32_t i = 0; i < kNumDescriptorSlots; ++i) {
                buf_zero_page_ids.push_back(as_buf([[MockMTLBuffer alloc]
                    initWithLength:128u * 1024u label:@"zero_page_ids" tag:100u + i]));
                buf_freed_pages_hdrs.push_back(as_buf([[MockMTLBuffer alloc]
                    initWithLength:4096u label:@"freed_pages_hdr" tag:200u + i]));
                buf_freed_pages_entries.push_back(as_buf([[MockMTLBuffer alloc]
                    initWithLength:64u * 1024u label:@"freed_pages_entries" tag:300u + i]));
            }
            id<MTLBuffer> p2_scratch_0 = as_buf([[MockMTLBuffer alloc]
                initWithLength:4ULL * kMiB label:@"p2_scratch_0" tag:400u]);
            id<MTLBuffer> p2_scratch_grown = as_buf([[MockMTLBuffer alloc]
                initWithLength:8ULL * kMiB label:@"p2_scratch_grown" tag:401u]);

            // Initial Set 24 registration with full live scratch set
            std::vector<id<MTLBuffer>> initial_set24;
            initial_set24.push_back(p2_scratch_0);
            for (auto b : buf_zero_page_ids) initial_set24.push_back(b);
            for (auto b : buf_freed_pages_hdrs) initial_set24.push_back(b);
            for (auto b : buf_freed_pages_entries) initial_set24.push_back(b);

            std::string err;
            const bool ok1 = arena.register_slab_buffers(
                v41::ResidencyArena::kScratchSetId,
                kSlabRoleRuntimeScratch,
                kStorageSharedUntracked,
                0u, kNumLayers,
                initial_set24,
                /*attach_immediately=*/true,
                err);
            assert(ok1 && err.empty());
            assert(arena.is_slab_attached(v41::ResidencyArena::kScratchSetId));
            assert([q4 attachedCount] == 1u);

            // Re-register Set 24 with grown scratch buffer + ALL live scratch buffers preserved
            std::vector<id<MTLBuffer>> grown_set24;
            grown_set24.push_back(p2_scratch_grown);
            for (auto b : buf_zero_page_ids) grown_set24.push_back(b);
            for (auto b : buf_freed_pages_hdrs) grown_set24.push_back(b);
            for (auto b : buf_freed_pages_entries) grown_set24.push_back(b);

            const bool ok2 = arena.register_slab_buffers(
                v41::ResidencyArena::kScratchSetId,
                kSlabRoleRuntimeScratch,
                kStorageSharedUntracked,
                0u, kNumLayers,
                grown_set24,
                /*attach_immediately=*/true,
                err);
            assert(ok2 && err.empty());

            MockMTLResidencySet* rs24 = (MockMTLResidencySet*)arena.get_residency_set(
                v41::ResidencyArena::kScratchSetId);
            assert(rs24 != nil);
            assert([rs24 allocationCount] == grown_set24.size());
            // Verify EVERY buf_zero_page_ids[0..2], buf_freed_pages_hdrs[0..2], entries[0..2] survived!
            for (uint32_t i = 0; i < kNumDescriptorSlots; ++i) {
                assert([rs24 containsAllocation:buf_zero_page_ids[i]]);
                assert([rs24 containsAllocation:buf_freed_pages_hdrs[i]]);
                assert([rs24 containsAllocation:buf_freed_pages_entries[i]]);
            }
            assert([rs24 containsAllocation:p2_scratch_grown]);
            assert(![rs24 containsAllocation:p2_scratch_0]);

            // Close and verify residency set detached & cleared cleanly
            arena.close();
            assert([q4 attachedCount] == 0u);
            assert(!arena.is_slab_attached(v41::ResidencyArena::kScratchSetId));
            assert(arena.get_residency_set(v41::ResidencyArena::kScratchSetId) == nil);
            // Calling close() twice must be idempotent
            arena.close();
            // After close(), new registrations must fail closed
            assert(!arena.register_slab_buffers(
                v41::ResidencyArena::kScratchSetId,
                kSlabRoleRuntimeScratch,
                kStorageSharedUntracked,
                0u, kNumLayers,
                grown_set24,
                true,
                err));
        }
    }
    assert(g_live_buffers.load() == 0);
    assert(g_live_sets.load() == 0);
    assert(g_live_heaps.load() == 0);
    std::printf("[PASS] test_set24_reregister_and_leak_free_close (live_buf=%lld live_set=%lld)\n",
                (long long)g_live_buffers.load(), (long long)g_live_sets.load());
}

// Test 2: Caller-owned dv_shadow_detach_callback lifecycle across auto-detach & close()!
// Verifies:
//   (a) Auto-detach at >= 4 KV slabs removes shadow buffer from Set 12 and updates total_bytes.
//   (b) After arena.close(), firing a caller-owned callback referencing a heap-allocated
//       caller-owned shadow state object causes ZERO UAF under ASan.
//   (c) Zero leaked MockMTLBuffer / MockMTLResidencySet objects after teardown.
void test_dv_shadow_detach_callback_post_close_no_uaf() {
    struct CallerShadowState {
        std::atomic<uint32_t> detach_calls{0};
        std::atomic<uint32_t> sync_calls{0};
        uint64_t last_removed_bytes = 0;
        uint64_t last_new_total = 0;
        id<MTLBuffer> shadow_buf = nil;
    };

    reset_counters();
    {
        @autoreleasepool {
            auto caller_state = std::make_unique<CallerShadowState>();
            MockMTLDevice* dev = [[MockMTLDevice alloc] initWithWorkingSetBytes:486ULL * kGiB];
            MockMTL4CommandQueue* q4 = [MockMTL4CommandQueue new];
            v41::ResidencyArena arena(as_dev(dev), as_q(q4));

            id<MTLBuffer> dense_base = as_buf([[MockMTLBuffer alloc]
                initWithLength:16ULL * kMiB label:@"set12_dense" tag:1]);
            id<MTLBuffer> dv_shadow = as_buf([[MockMTLBuffer alloc]
                initWithLength:8ULL * kMiB label:@"set12_dv_shadow" tag:2]);
            caller_state->shadow_buf = dv_shadow;

            std::string err;
            assert(arena.register_slab_buffers(
                v41::ResidencyArena::kDenseSetId,
                kSlabRoleDenseHeadEmb,
                kStorageSharedUntracked,
                0u, kNumLayers,
                {dense_base, dv_shadow},
                true, err));
            assert(arena.get_buffer_length(v41::ResidencyArena::kDenseSetId, 0) == 16ULL * kMiB);
            assert(arena.get_buffer_length(v41::ResidencyArena::kDenseSetId, 1) == 8ULL * kMiB);

            // Capture caller_state by raw pointer (valid for caller lifetime, NOT arena lifetime!)
            CallerShadowState* raw_state = caller_state.get();
            std::atomic<uint32_t> drain_calls{0};
            arena.set_gpu_drain_callback([&drain_calls](std::string&) {
                drain_calls.fetch_add(1);
                return true;
            });

            v41::ResidencyArena::DvShadowDetachCallback detach_cb =
                [raw_state](id<MTLResidencySet> set12_rs) -> std::vector<id<MTLBuffer>> {
                    raw_state->detach_calls.fetch_add(1);
                    std::vector<id<MTLBuffer>> detached;
                    if (raw_state->shadow_buf != nil) {
                        if (set12_rs != nil) {
                            [set12_rs removeAllocation:raw_state->shadow_buf];
                        }
                        detached.push_back(raw_state->shadow_buf);
                        raw_state->shadow_buf = nil;
                    }
                    return detached;
                };
            v41::ResidencyArena::DvShadowPostDetachSyncCallback sync_cb =
                [raw_state](uint64_t removed_bytes, uint64_t new_total) {
                    raw_state->sync_calls.fetch_add(1);
                    raw_state->last_removed_bytes = removed_bytes;
                    raw_state->last_new_total = new_total;
                };
            arena.set_dv_shadow_detach_callback(detach_cb, sync_cb);

            // Register 4 KV slabs (each 4.5 GiB) -> triggers Set 21 attachment & DV shadow auto-detach!
            std::vector<id<MTLBuffer>> kv_slabs;
            for (int i = 0; i < 4; ++i) {
                kv_slabs.push_back(as_buf([[MockMTLBuffer alloc]
                    initWithLength:static_cast<NSUInteger>(4.5 * double(kGiB))
                             label:@"kv_slab" tag:10 + i]));
            }
            std::vector<id<MTLBuffer>> idx_slabs = {
                as_buf([[MockMTLBuffer alloc] initWithLength:4ULL * kMiB label:@"idx_0" tag:20])
            };
            assert(arena.register_design_b_kv_slabs(kv_slabs, idx_slabs, err));
            assert(raw_state->detach_calls.load() == 1u);
            assert(raw_state->sync_calls.load() == 1u);
            assert(raw_state->last_removed_bytes == 8ULL * kMiB);
            assert(raw_state->last_new_total == 16ULL * kMiB);
            assert(drain_calls.load() >= 1u);
            assert(arena.plan().entries[v41::ResidencyArena::kDenseSetId].total_bytes == 16ULL * kMiB);
            assert(arena.plan().entries[v41::ResidencyArena::kDenseSetId].num_buffers == 1u);

            // Drop caller's local strong ref to dv_shadow, then close arena
            dv_shadow = nil;
            arena.close();
            // Now invoke caller-owned detach_cb & sync_cb AFTER arena.close() (must not UAF!)
            // Also clear arena's stored callback via a fresh arena-less invocation path.
            auto post_close_out = detach_cb(nil);
            assert(post_close_out.empty());
            sync_cb(0ULL, 0ULL);
            assert(raw_state->detach_calls.load() == 2u);
            assert(raw_state->sync_calls.load() == 2u);
            // Release caller state explicitly
            caller_state.reset();
        }
    }
    assert(g_live_buffers.load() == 0);
    assert(g_live_sets.load() == 0);
    std::printf("[PASS] test_dv_shadow_detach_callback_post_close_no_uaf (live_buf=%lld live_set=%lld)\n",
                (long long)g_live_buffers.load(), (long long)g_live_sets.load());
}

// Test 3: External set slot accounting, 32-set hard cap, kMaxSetBytes (23 GiB) guard,
// ExternalSetLease RAII, and duplicate rejection.
void test_external_sets_and_hard_guards() {
    reset_counters();
    {
        @autoreleasepool {
            MockMTLDevice* dev = [[MockMTLDevice alloc] initWithWorkingSetBytes:486ULL * kGiB];
            MockMTL4CommandQueue* q4 = [MockMTL4CommandQueue new];
            v41::ResidencyArena arena(as_dev(dev), as_q(q4));
            std::string err;

            // Reject > kMaxSetBytes (23 GiB) on external set
            MockMTLResidencySet* huge_rs = [[MockMTLResidencySet alloc] initWithLabel:@"huge"];
            assert(!arena.reserve_external_set_slot(as_rs(huge_rs), kMaxSetBytes + 1ULL, true, err));
            huge_rs = nil;

            // Fill all 32 slots with external sets
            std::vector<MockMTLResidencySet*> ext_sets;
            for (uint32_t i = 0; i < kMaxResidencySets; ++i) {
                MockMTLResidencySet* rs = [[MockMTLResidencySet alloc]
                    initWithLabel:[NSString stringWithFormat:@"ext_%u", i]];
                assert(arena.reserve_external_set_slot(as_rs(rs), 1ULL * kMiB, true, err));
                ext_sets.push_back(rs);
            }
            assert(arena.stats().active_sets_on_queue == kMaxResidencySets);
            assert(arena.stats().external_active_sets == kMaxResidencySets);
            assert(arena.stats().runtime_commit_count == kMaxResidencySets);

            // Duplicate rejection
            assert(!arena.reserve_external_set_slot(as_rs(ext_sets[0]), 1ULL * kMiB, true, err));

            // 33rd set MUST be rejected (prevents Metal 4.1 SIGABRT!)
            MockMTLResidencySet* rs33 = [[MockMTLResidencySet alloc] initWithLabel:@"ext_33"];
            assert(!arena.reserve_external_set_slot(as_rs(rs33), 1ULL * kMiB, true, err));
            rs33 = nil;

            // Release one and test ExternalSetLease RAII
            assert(arena.release_external_set_slot(as_rs(ext_sets.back()), 1ULL * kMiB));
            ext_sets.pop_back();
            assert(arena.stats().active_sets_on_queue == kMaxResidencySets - 1u);

            {
                MockMTLResidencySet* lease_rs = [[MockMTLResidencySet alloc] initWithLabel:@"lease"];
                assert(arena.reserve_external_set_slot(as_rs(lease_rs), 2ULL * kMiB, true, err));
                v41::ExternalSetLease lease(&arena, as_rs(lease_rs), 2ULL * kMiB);
                assert(lease.valid());
                assert(arena.stats().active_sets_on_queue == kMaxResidencySets);
                lease_rs = nil;
            }
            assert(arena.stats().active_sets_on_queue == kMaxResidencySets - 1u);

            // Release unowned set returns false cleanly
            MockMTLResidencySet* unowned = [[MockMTLResidencySet alloc] initWithLabel:@"unowned"];
            assert(!arena.release_external_set_slot(as_rs(unowned), 0));
            unowned = nil;

            // Release remaining via close()
            ext_sets.clear();
            arena.close();
            assert(arena.stats().active_sets_on_queue == 0u);
            assert([q4 attachedCount] == 0u);
        }
    }
    assert(g_live_buffers.load() == 0);
    assert(g_live_sets.load() == 0);
    std::printf("[PASS] test_external_sets_and_hard_guards (live_buf=%lld live_set=%lld)\n",
                (long long)g_live_buffers.load(), (long long)g_live_sets.load());
}

// Test 4: Bidirectional Un-map-Before-Grow transition + mid-loop rollback (Sets 13..19 & 25..30)
void test_hybrid_ssd_transition_and_rollbacks() {
    reset_counters();
    {
        @autoreleasepool {
            MockMTLDevice* dev = [[MockMTLDevice alloc] initWithWorkingSetBytes:486ULL * kGiB];
            MockMTL4CommandQueue* q4 = [MockMTL4CommandQueue new];
            v41::ResidencyArena arena(as_dev(dev), as_q(q4));
            std::string err;

            // Attach synthetic 24-set canonical NP-10 arena (small 1 MiB mock buffers)
            assert(arena.test_attach_synthetic_25_set_arena(1ULL * kMiB, err));
            const uint32_t init_active = arena.stats().active_sets_on_queue;
            assert(init_active == kV3ResidencyActiveSets);
            assert(arena.stats().engram_active_sets == 7u);

            // Protect Slot 31 (drafter) across synthetic re-attach
            id<MTLBuffer> drafter_buf = as_buf([[MockMTLBuffer alloc]
                initWithLength:1ULL * kMiB label:@"drafter" tag:99]);
            assert(arena.register_slab_buffers(
                v41::ResidencyArena::kDrafterSetId,
                kSlabRoleDrafter, kStorageSharedUntracked, 0u, 3u, {drafter_buf}, true, err));
            assert(arena.is_slab_attached(v41::ResidencyArena::kDrafterSetId));

            // Inject mid-loop Hybrid KV failure -> MUST roll back cleanly to full RAM (7 Engram sets!)
            arena.test_inject_hybrid_kv_failure_at_index(2);
            std::vector<uint64_t> extra_kv(6, 2ULL * kMiB);
            assert(!arena.transition_to_hybrid_ssd(extra_kv, err));
            assert(arena.stats().unmap_before_grow_state == 0u);
            assert(arena.stats().engram_active_sets == 7u);
            assert(arena.is_slab_attached(v41::ResidencyArena::kDrafterSetId));

            // Now succeed Hybrid SSD transition (detaches Engram 14..19, keeps pinned Set 13!)
            assert(arena.transition_to_hybrid_ssd(extra_kv, err));
            assert(arena.stats().unmap_before_grow_state == 2u);
            assert(arena.stats().engram_active_sets == 1u);
            assert(arena.is_slab_attached(v41::ResidencyArena::kEngramPinnedSetId));
            assert(arena.stats().detach_preceded_grow);
            assert(arena.stats().active_sets_on_queue <= kMaxResidencySets);

            // Inject mid-loop Full-RAM failure -> MUST roll back cleanly to Hybrid SSD (state==2!)
            arena.test_inject_full_ram_failure_at_index(3);
            assert(!arena.transition_to_full_ram(err));
            assert(arena.stats().unmap_before_grow_state == 2u);
            assert(arena.stats().engram_active_sets == 1u);

            // Now succeed Full-RAM promotion -> ALL 7 Engram sets 13..19 re-attached!
            assert(arena.transition_to_full_ram(err));
            assert(arena.stats().unmap_before_grow_state == 0u);
            assert(arena.stats().engram_active_sets == 7u);
            for (uint32_t id = v41::ResidencyArena::kEngramSetStart;
                 id < v41::ResidencyArena::kEngramSetStart + v41::ResidencyArena::kEngramSetCount; ++id) {
                assert(arena.is_slab_attached(id));
            }
            assert(arena.is_slab_attached(v41::ResidencyArena::kDrafterSetId));

            // Heap consolidation onto Set 12
            MockMTLHeap* heap = [[MockMTLHeap alloc] initWithSize:4ULL * kMiB];
            const uint64_t before_s12 = arena.plan().entries[v41::ResidencyArena::kDenseSetId].total_bytes;
            assert(arena.attach_heap_to_slab(v41::ResidencyArena::kDenseSetId, as_heap(heap), err));
            assert(arena.plan().entries[v41::ResidencyArena::kDenseSetId].total_bytes == before_s12 + 4ULL * kMiB);
            heap = nil;

            // Heartbeat memory-pressure critical skip gate
            arena.test_set_memory_pressure_critical(true);
            assert(!arena.run_heartbeat_tick_once());
            assert(arena.stats().heartbeat_skipped_pressure_count == 1u);
            arena.test_set_memory_pressure_critical(false);
            assert(arena.run_heartbeat_tick_once());
            assert(arena.stats().heartbeat_refresh_count == 1u);

            drafter_buf = nil;
            arena.close();
        }
    }
    assert(g_live_buffers.load() == 0);
    assert(g_live_sets.load() == 0);
    assert(g_live_heaps.load() == 0);
    std::printf("[PASS] test_hybrid_ssd_transition_and_rollbacks (live_buf=%lld live_set=%lld live_heap=%lld)\n",
                (long long)g_live_buffers.load(), (long long)g_live_sets.load(), (long long)g_live_heaps.load());
}

// Test 5: Pure-C++20 residency_lock_core.h primitives (RefreshFenceCore, WarnBackoffPolicy, ExternalSetRegistry)
void test_residency_lock_core() {
    v41::RefreshFenceCore fence;
    {
        v41::RefreshFenceCore::TickGuard tg(fence);
        assert(bool(tg));
        assert(fence.in_flight_count() == 1u);
    }
    assert(fence.in_flight_count() == 0u);
    fence.pause_and_wait();
    assert(fence.pause_depth() == 1u);
    assert(!fence.try_enter_tick());
    fence.resume();
    assert(fence.pause_depth() == 0u);
    fence.begin_drain_and_wait();
    assert(!fence.is_accepting());
    assert(!fence.try_enter_tick());

    v41::WarnBackoffPolicy bp;
    assert(bp.record_tick(v41::kVmPressureWarn, 300'000'000ULL) == 2u);
    assert(bp.record_tick(v41::kVmPressureWarn, 300'000'000ULL) == 4u);
    assert(bp.record_tick(v41::kVmPressureWarn, 300'000'000ULL) == 8u);
    assert(bp.record_tick(v41::kVmPressureWarn, 300'000'000ULL) == 8u);
    assert(bp.record_tick(v41::kVmPressureNormal, 300'000'000ULL) == 0u);
    assert(bp.record_tick(v41::kVmPressureWarn, 300'000'000ULL) == 2u);
    assert(bp.record_tick(v41::kVmPressureWarn, 10'000'000ULL) == 0u);

    v41::ExternalSetRegistry<uint64_t> reg;
    auto e1 = reg.insert(101ULL, 4096ULL);
    auto e2 = reg.insert(202ULL, 8192ULL);
    assert(reg.size_relaxed() == 2u);
    assert(reg.total_bytes() == 12288ULL);
    assert(reg.max_entry_bytes() == 8192ULL);
    uint64_t visited = 0;
    assert(reg.for_each_live_try_lock([&](uint64_t) { visited++; }) == 0u);
    assert(visited == 2u);
    auto ex = reg.extract(101ULL);
    assert(ex == e1);
    assert(reg.size_relaxed() == 1u);
    auto all = reg.extract_all();
    assert(all.size() == 1u && all[0] == e2);
    assert(reg.size_relaxed() == 0u);
    std::printf("[PASS] test_residency_lock_core\n");
}

} // namespace

int main() {
    test_set24_reregister_and_leak_free_close();
    test_dv_shadow_detach_callback_post_close_no_uaf();
    test_external_sets_and_hard_guards();
    test_hybrid_ssd_transition_and_rollbacks();
    test_residency_lock_core();
    std::printf("ALL_RESIDENCY_LIFECYCLE_ASAN_TESTS_PASS live_buf=%lld live_set=%lld live_heap=%lld\n",
                (long long)g_live_buffers.load(),
                (long long)g_live_sets.load(),
                (long long)g_live_heaps.load());
    return 0;
}
