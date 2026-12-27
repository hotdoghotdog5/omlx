// SPDX-License-Identifier: MIT
// T1-3 Pass 3 (S-0236): Pure-CPU Objective-C++ ASan/UBSan Invariant Suite for StatePoolManager
//
// ZERO GPU touch: uses pure-CPU mock MTLDevice / MTLBuffer (backed by std::vector<uint8_t>)
// passed into StatePoolManager::init_with_device(..., create_private_residency_sets=false).
//
// Covers all 5 S-0236 bug classes:
//   1. NP-7 layered_dirty guard across restore_preempted_slot, fork_slot_cow, preempt_slot_to_host
//   2. Refcount conservation (sum(page_refcounts) == live_pt_bindings + external_pins) under
//      fault-injected restore_preempted_slot with OOB pinned_pages & duplicate (kv_src_idx, lp)
//   3. Transactional ensure_slot_tokens_range rollback (mid-range exhaustion -> zero orphaned PT entries)
//   4. Cross-codec / malformed PreemptedSlotSnapshot byte-size test (FP4 36,864 B into TQ3 24,832 B
//      pool + truncated win_ring_rows under ASan -> fail closed, zero overflow)
//   5. Drain-callback re-entrancy TOCTOU (set_slot_layered_state(..., 10, true) inside gpu_drain_cb
//      during fork_slot_cow & preempt_slot_to_host -> fail closed after relocking mu)
//
// Build & run (pure CPU):
//   /usr/bin/clang++ -std=c++20 -fobjc-arc -O1 -g -Wall -Wextra -Werror \
//     -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -Iomlx/native/deepseek_v41_metal41/include \
//     -Iomlx/native/deepseek_v41_metal41/statepool \
//     omlx/native/deepseek_v41_metal41/statepool/state_pool.mm \
//     tests/cpp/test_state_pool_invariants_asan.mm \
//     -framework Foundation -framework Metal -o /tmp/test_state_pool_invariants_asan

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "state_pool.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::atomic<int64_t> g_live_bufs{0};
std::atomic<uint64_t> g_next_gpu{0x200000000ULL};

constexpr uint64_t kGiB = 1ULL << 30;

} // namespace

// ============================================================================
// Minimal Pure-CPU Mock Metal Device / Buffer (backed by heap memory)
// ============================================================================

@interface SPMockBuffer : NSObject {
@public
    void* _data;
    NSUInteger _length;
    uint64_t _gpuAddr;
    NSString* _label;
}
- (instancetype)initWithLength:(NSUInteger)len;
- (void*)contents;
- (NSUInteger)length;
- (uint64_t)gpuAddress;
- (NSString*)label;
- (void)setLabel:(NSString*)label;
@end

@implementation SPMockBuffer
- (instancetype)initWithLength:(NSUInteger)len {
    if ((self = [super init])) {
        const NSUInteger alloc_len = (len > 0) ? len : 16;
        _data = std::calloc(1, static_cast<size_t>(alloc_len));
        _length = len;
        _gpuAddr = g_next_gpu.fetch_add(((uint64_t(alloc_len) + 0xFFFFULL) & ~0xFFFFULL));
        _label = @"sp_mock_buf";
        g_live_bufs.fetch_add(1);
    }
    return self;
}
- (void)dealloc {
    if (_data != nullptr) {
        std::free(_data);
        _data = nullptr;
    }
    g_live_bufs.fetch_sub(1);
}
- (void*)contents { return _data; }
- (NSUInteger)length { return _length; }
- (uint64_t)gpuAddress { return _gpuAddr; }
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)label { _label = [label copy]; }
@end

@interface SPMockDevice : NSObject
- (uint64_t)recommendedMaxWorkingSetSize;
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options;
@end

@implementation SPMockDevice
- (uint64_t)recommendedMaxWorkingSetSize { return 486ULL * kGiB; }
- (id)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    return [[SPMockBuffer alloc] initWithLength:length];
}
@end

namespace {

using omlx::v41::CowForkResult;
using omlx::v41::PinnedPageRef;
using omlx::v41::PreemptedPageBlob;
using omlx::v41::PreemptedSlotSnapshot;
using omlx::v41::StatePoolConfig;
using omlx::v41::StatePoolManager;

struct PoolHarness {
    SPMockDevice* dev = nil;
    StatePoolManager pool;

    bool init(uint32_t max_slots = 4u,
              uint32_t n_pages = 16u,
              uint32_t slab_shift = 4u,
              uint8_t kv_codec = kKvCodecNativeFp4,
              uint8_t idx_codec = kIdxCodecNativeFp4) {
        dev = [SPMockDevice new];
        StatePoolConfig cfg{};
        cfg.max_slots = max_slots;
        cfg.n_kv_pages_cap = n_pages;
        cfg.n_idx_pages_cap = n_pages;
        cfg.kv_slab_shift = slab_shift;
        cfg.idx_slab_shift = slab_shift;
        cfg.max_batch = max_slots;
        cfg.max_kv_slabs = 1u;
        cfg.max_ref_pages = n_pages;
        cfg.kv_codec_mode = kv_codec;
        cfg.idx_codec_mode = idx_codec;
        cfg.create_private_residency_sets = false;
        std::string err;
        const bool ok = pool.init_with_device(cfg, (id<MTLDevice>)dev, &err);
        if (!ok) {
            std::fprintf(stderr, "StatePoolManager init failed: %s\n", err.c_str());
        }
        return ok;
    }

    // Conservation checker: sum(page_refcounts) == live_pt_bindings + external_pins
    void assert_refcount_conservation(const char* label, uint32_t external_pins = 0u) {
        const uint32_t cap = pool.abi().n_kv_pages_cap;
        const uint32_t ms = pool.max_slots();
        uint64_t sum_rc = 0ULL;
        uint64_t nonzero_rc_pages = 0ULL;
        for (uint32_t p = 0; p < cap; ++p) {
            const uint32_t rc = pool.kv_page_refcount(static_cast<int32_t>(p));
            sum_rc += rc;
            if (rc > 0u) nonzero_rc_pages++;
        }
        uint64_t live_pt = 0ULL;
        for (uint32_t s = 0; s < kNumKvSrcLayers; ++s) {
            for (uint16_t slot = 0; slot < ms; ++slot) {
                for (uint32_t lp = 0; lp < kMaxPagesPerSeq; ++lp) {
                    const int32_t p = pool.get_page_table_entry(s, slot, lp);
                    if (p >= 0) live_pt++;
                }
            }
        }
        if (sum_rc != live_pt + external_pins) {
            std::fprintf(stderr,
                         "[FAIL] %s: refcount conservation violated! sum_rc=%llu live_pt=%llu ext_pins=%u\n",
                         label,
                         static_cast<unsigned long long>(sum_rc),
                         static_cast<unsigned long long>(live_pt),
                         external_pins);
            std::abort();
        }
        const uint32_t alloc_cnt = pool.metrics().allocated_kv_pages;
        if (nonzero_rc_pages != alloc_cnt) {
            std::fprintf(stderr,
                         "[FAIL] %s: allocated_kv_pages mismatch! metrics=%u nonzero_rc=%llu\n",
                         label, alloc_cnt, static_cast<unsigned long long>(nonzero_rc_pages));
            std::abort();
        }
    }
};

// Populate a slot with seq_len tokens across all 4 KV sources and valid win_ring rows.
void populate_slot(StatePoolManager& pool, uint16_t slot, uint32_t seq_len) {
    assert(pool.ensure_slot_tokens_range(slot, 0u, seq_len));
    pool.slot_pos_data()[slot] = static_cast<int32_t>(seq_len) - 1;
}

// ----------------------------------------------------------------------------
// Test 1: NP-7 layered_dirty guard across ALL slot-mutating entrypoints
// ----------------------------------------------------------------------------
void test_np7_layered_dirty_guards() {
    @autoreleasepool {
        PoolHarness h;
        assert(h.init(4u, 32u, 5u));

        const int32_t s0 = h.pool.allocate_slot();
        const int32_t s1 = h.pool.allocate_slot();
        assert(s0 >= 0 && s1 >= 0);
        populate_slot(h.pool, static_cast<uint16_t>(s0), 256u);

        // First capture a valid clean snapshot from s0
        PreemptedSlotSnapshot valid_snap;
        std::string err;
        assert(h.pool.preempt_slot_to_host(static_cast<uint16_t>(s0), valid_snap, &err));
        assert(valid_snap.valid);

        // Restore cleanly to s0 so s0 is active again
        assert(h.pool.restore_preempted_slot(static_cast<uint16_t>(s0), valid_snap, &err));

        // Now mark s0 layered_dirty=true (cursor=12)
        h.pool.set_slot_layered_state(static_cast<uint16_t>(s0), 12u, true);
        assert(h.pool.is_slot_layered_dirty(static_cast<uint16_t>(s0)));
        assert(h.pool.slot_in_flight_layer_cursor(static_cast<uint16_t>(s0)) == 12u);

        // (a) fork_slot_cow with dirty src_slot MUST fail closed
        CowForkResult fk_src = h.pool.fork_slot_cow(static_cast<uint16_t>(s0), static_cast<uint16_t>(s1), 256u);
        assert(!fk_src.ok);

        // (b) preempt_slot_to_host with dirty src_slot MUST fail closed
        PreemptedSlotSnapshot dirty_snap;
        err.clear();
        const bool pm_ok = h.pool.preempt_slot_to_host(static_cast<uint16_t>(s0), dirty_snap, &err);
        assert(!pm_ok && !dirty_snap.valid);

        // (c) restore_preempted_slot with dirty dst_slot MUST fail closed (S-0236 #1!)
        err.clear();
        const bool rs_ok = h.pool.restore_preempted_slot(static_cast<uint16_t>(s0), valid_snap, &err);
        if (rs_ok) {
            std::fprintf(stderr, "[BUG][S-0236 #1] restore_preempted_slot allowed overwriting layered_dirty dst_slot=%d!\n", s0);
            std::abort();
        }

        // Clear dirty state and verify fork_slot_cow with dirty dst_slot
        h.pool.clear_slot_layered_state(static_cast<uint16_t>(s0));
        h.pool.set_slot_layered_state(static_cast<uint16_t>(s1), 12u, true);
        CowForkResult fk_dst = h.pool.fork_slot_cow(static_cast<uint16_t>(s0), static_cast<uint16_t>(s1), 256u);
        if (fk_dst.ok) {
            std::fprintf(stderr, "[BUG][S-0236 #1] fork_slot_cow allowed overwriting layered_dirty dst_slot=%d!\n", s1);
            std::abort();
        }
        h.pool.clear_slot_layered_state(static_cast<uint16_t>(s1));

        valid_snap.release_pins();
        h.pool.shutdown();
    }
    std::printf("[PASS] test_np7_layered_dirty_guards\n");
}

// ----------------------------------------------------------------------------
// Test 2: Refcount conservation on fault-injected restore_preempted_slot (S-0236 #2)
// ----------------------------------------------------------------------------
void test_refcount_conservation_malformed_restore() {
    @autoreleasepool {
        PoolHarness h;
        assert(h.init(4u, 32u, 5u));

        const int32_t s0 = h.pool.allocate_slot();
        assert(s0 >= 0);
        populate_slot(h.pool, static_cast<uint16_t>(s0), 256u);
        h.assert_refcount_conservation("after_populate");

        // Allocate one real page to test duplicate (kv_src_idx, logical_page) binding
        const int32_t dup_phys = h.pool.alloc_kv_page();
        assert(dup_phys >= 0);
        h.assert_refcount_conservation("after_alloc_dup", 1u);

        // Case A: Snapshot containing an out-of-range phys_page MUST fail closed & conserve refcounts!
        PreemptedSlotSnapshot oob_snap;
        oob_snap.valid = true;
        oob_snap.slot_pos = 127;
        oob_snap.pinned_pages.push_back(PinnedPageRef{0u, 0u, dup_phys});
        oob_snap.pinned_pages.push_back(PinnedPageRef{1u, 0u, 999999}); // OOB!
        std::string err;
        const bool oob_ok = h.pool.restore_preempted_slot(static_cast<uint16_t>(s0), oob_snap, &err);
        assert(!oob_ok);
        h.assert_refcount_conservation("after_oob_restore", 1u);

        // Case B: Snapshot containing duplicate (kv_src_idx, logical_page) entries!
        PreemptedSlotSnapshot dup_snap;
        dup_snap.valid = true;
        dup_snap.slot_pos = 127;
        dup_snap.pinned_pages.push_back(PinnedPageRef{0u, 0u, dup_phys});
        dup_snap.pinned_pages.push_back(PinnedPageRef{0u, 0u, dup_phys}); // DUPLICATE!
        err.clear();
        const bool dup_ok = h.pool.restore_preempted_slot(static_cast<uint16_t>(s0), dup_snap, &err);
        (void)dup_ok;
        // Release our external pin (only if still held — check conservation cleanly!)
        // If restore bound dup_phys twice while retaining only once, or retained twice and
        // overwrote without releasing, sum_rc != live_pt + external_pins catches it immediately!
        h.assert_refcount_conservation("after_dup_restore", 1u);

        assert(h.pool.release_kv_page(dup_phys));
        h.assert_refcount_conservation("after_release_dup");
        h.pool.shutdown();
    }
    std::printf("[PASS] test_refcount_conservation_malformed_restore\n");
}

// ----------------------------------------------------------------------------
// Test 3: Transactional ensure_slot_tokens_range rollback (S-0236 #3)
// ----------------------------------------------------------------------------
void test_transactional_ensure_slot_tokens_range_rollback() {
    @autoreleasepool {
        PoolHarness h;
        // Tiny pool with 3 pages total: src=0 takes 1, src=1 takes 1, src=2 takes 1 -> src=3 fails!
        assert(h.init(2u, 3u, 2u));

        const int32_t s0 = h.pool.allocate_slot();
        assert(s0 >= 0);
        const uint32_t alloc_before = h.pool.metrics().allocated_kv_pages;
        assert(alloc_before == 0u);

        // Request 2 tokens across all 4 sources -> needs 4 pages (kSrcRatios={2,2,2,1}), only 3 available!
        const bool ok = h.pool.ensure_slot_tokens_range(static_cast<uint16_t>(s0), 0u, 2u);
        assert(!ok);

        // Assert ZERO orphaned page_table entries past slot_pos (-1) and exact page conservation!
        uint32_t orphans = 0u;
        for (uint32_t src = 0; src < kNumKvSrcLayers; ++src) {
            if (h.pool.get_page_table_entry(src, static_cast<uint16_t>(s0), 0u) >= 0) {
                orphans++;
            }
        }
        const uint32_t alloc_after = h.pool.metrics().allocated_kv_pages;
        if (orphans > 0u || alloc_after != alloc_before) {
            std::fprintf(stderr,
                         "[BUG][S-0236 #3] ensure_slot_tokens_range leaked %u orphaned PT entries (alloc %u -> %u)!\n",
                         orphans, alloc_before, alloc_after);
            std::abort();
        }
        h.assert_refcount_conservation("after_ensure_rollback");
        h.pool.shutdown();
    }
    std::printf("[PASS] test_transactional_ensure_slot_tokens_range_rollback\n");
}

// ----------------------------------------------------------------------------
// Test 4: Cross-codec & truncated PreemptedSlotSnapshot under ASan (S-0236 #4)
// ----------------------------------------------------------------------------
void test_cross_codec_and_truncated_snapshot_asan() {
    @autoreleasepool {
        PoolHarness h;
        // Initialize TB-2 TQ3 pool (24,832 B/page KV, 8,704 B/page Idx)
        assert(h.init(4u, 16u, 4u, kKvCodecTurboLloyd3Bit, kIdxCodecNativeFp4));
        const int32_t s0 = h.pool.allocate_slot();
        assert(s0 >= 0);

        // (a) Feed native-FP4 (36,864 B) KV blob into TQ3 (24,832 B) pool -> MUST fail closed!
        PreemptedSlotSnapshot fp4_snap;
        fp4_snap.valid = true;
        fp4_snap.slot_pos = 127;
        PreemptedPageBlob blob;
        blob.kv_src_idx = 0u;
        blob.logical_page = 0u;
        blob.kv_bytes.assign(size_t(kPageRows) * kCompRowBytes, 0xABu); // 36,864 B != 24,832 B!
        blob.idx_bytes.assign(size_t(kPageRows) * kIdxRowBytes, 0xCDu);
        fp4_snap.pages.push_back(std::move(blob));

        std::string err;
        const bool fp4_ok = h.pool.restore_preempted_slot(static_cast<uint16_t>(s0), fp4_snap, &err);
        if (fp4_ok) {
            std::fprintf(stderr, "[BUG][S-0236 #4] restore_preempted_slot accepted FP4 (36,864 B) blob into TQ3 (24,832 B) pool!\n");
            std::abort();
        }
        h.assert_refcount_conservation("after_cross_codec_reject");

        // (b) Truncated win_ring_rows (only 17 B instead of kNumLayers * win_len * kWinRowBytes) -> MUST fail closed!
        PreemptedSlotSnapshot trunc_snap;
        trunc_snap.valid = true;
        trunc_snap.slot_pos = 15;
        trunc_snap.win_ring_rows.assign(17u, 0x55u);
        err.clear();
        const bool trunc_ok = h.pool.restore_preempted_slot(static_cast<uint16_t>(s0), trunc_snap, &err);
        if (trunc_ok) {
            std::fprintf(stderr, "[BUG][S-0236 #4] restore_preempted_slot accepted truncated win_ring_rows (17 B)!\n");
            std::abort();
        }
        h.assert_refcount_conservation("after_truncated_win_ring_reject");
        h.pool.shutdown();
    }
    std::printf("[PASS] test_cross_codec_and_truncated_snapshot_asan\n");
}

// ----------------------------------------------------------------------------
// Test 5: Drain-callback re-entrancy TOCTOU (S-0236 #5)
// ----------------------------------------------------------------------------
void test_drain_callback_reentrancy_toctou() {
    @autoreleasepool {
        PoolHarness h;
        assert(h.init(4u, 32u, 5u));
        const int32_t s0 = h.pool.allocate_slot();
        const int32_t s1 = h.pool.allocate_slot();
        assert(s0 >= 0 && s1 >= 0);
        populate_slot(h.pool, static_cast<uint16_t>(s0), 256u);

        std::atomic<bool> inject_dirty_on_drain{false};
        std::atomic<uint32_t> drain_hits{0};
        StatePoolManager* raw_pool = &h.pool;
        h.pool.set_gpu_drain_callback([&](std::string&) -> bool {
            drain_hits.fetch_add(1u);
            if (inject_dirty_on_drain.load()) {
                raw_pool->set_slot_layered_state(static_cast<uint16_t>(s0), 10u, true);
            }
            return true;
        });

        // (a) Trigger TOCTOU during fork_slot_cow
        inject_dirty_on_drain.store(true);
        CowForkResult fk = h.pool.fork_slot_cow(static_cast<uint16_t>(s0), static_cast<uint16_t>(s1), 256u);
        if (drain_hits.load() > 0u && fk.ok) {
            std::fprintf(stderr, "[BUG][S-0236 #5] fork_slot_cow succeeded despite layered_dirty set inside gpu_drain_cb!\n");
            std::abort();
        }
        h.pool.clear_slot_layered_state(static_cast<uint16_t>(s0));

        // (b) Trigger TOCTOU during preempt_slot_to_host
        drain_hits.store(0u);
        PreemptedSlotSnapshot snap;
        std::string err;
        const bool pm = h.pool.preempt_slot_to_host(static_cast<uint16_t>(s0), snap, &err);
        if (drain_hits.load() > 0u && pm) {
            std::fprintf(stderr, "[BUG][S-0236 #5] preempt_slot_to_host succeeded despite layered_dirty set inside gpu_drain_cb!\n");
            std::abort();
        }
        inject_dirty_on_drain.store(false);
        h.pool.clear_slot_layered_state(static_cast<uint16_t>(s0));

        snap.release_pins();
        h.pool.shutdown();
    }
    std::printf("[PASS] test_drain_callback_reentrancy_toctou\n");
}

} // namespace

int main() {
    test_np7_layered_dirty_guards();
    test_refcount_conservation_malformed_restore();
    test_transactional_ensure_slot_tokens_range_rollback();
    test_cross_codec_and_truncated_snapshot_asan();
    test_drain_callback_reentrancy_toctou();
    assert(g_live_bufs.load() == 0);
    std::printf("ALL_STATE_POOL_INVARIANTS_ASAN_PASS live_bufs=%lld\n", (long long)g_live_bufs.load());
    return 0;
}
