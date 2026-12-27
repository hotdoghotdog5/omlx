# SPDX-License-Identifier: MIT
"""
Campaign UP-7 Pillar UP7-P7 CPU + Static Contract + TSan Verification Suite.

Pure-CPU & Linux `proof-fleet` CI safe (zero GPU/MLX/macOS-only .so imports, zero skips).
Compiles and executes the exact production header
`omlx/native/deepseek_v41_metal41/statepool/slab_allocator.h` with
`-O3 -std=c++20 -Wall -Wextra -Werror` (and `-fsanitize=thread` when supported)
and validates every live UP7-P7 wiring invariant across C++/ObjC++/Metal/Python/SAST.
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLAB_HDR = ROOT / "omlx/native/deepseek_v41_metal41/statepool/slab_allocator.h"

CPP20_HARNESS = r"""
#include "slab_allocator.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace omlx::v41;

static void test_constants_and_layout() {
    static_assert(kOrder5Shift == 5u);
    static_assert(kOrder5Pages == 32u);
    static_assert(kMaxBuddyOrder == 9u);
    static_assert(kMaxTrackedSlabs == 8u);
    static_assert(kDefaultProductionSlabShift == 17u);
    static_assert(kDefaultProductionSlabPages == 131072u);
    static_assert(kDefaultProductionIdxSlabShift == 17u);
    static_assert(kDefaultProductionIdxSlabMask == 0x1FFFFu);
    static_assert(kOrder5KvExtentBytes == 72ULL * 16384ULL);
    static_assert(kOrder5IdxExtentBytes == 17ULL * 16384ULL);
    static_assert(alignof(SlabPinCounters) == 64);
    static_assert(sizeof(SlabPinCounters) == 64);
    static_assert(kMaxTrackedSlabs * sizeof(SlabPinCounters) == 512);
    static_assert(kSlabDrainingBit == (1u << 31));
    static_assert(kSlabPinMask == 0x7FFFFFFFu);

    assert(alias_gen_matches(7u, 7u));
    assert(!alias_gen_matches(8u, 7u));

    Q4FenceToken tok{2ULL, 42ULL};
    assert(tok.runtime_epoch == 2ULL && tok.cb_seq == 42ULL);

    assert(static_cast<uint8_t>(BlockState::kBlkFree) == 0u);
    assert(static_cast<uint8_t>(BlockState::kBlkActive) == 1u);
    assert(static_cast<uint8_t>(BlockState::kBlkDecode) == 2u);
    assert(static_cast<uint8_t>(BlockState::kBlkDraining) == 3u);
    assert(static_cast<uint8_t>(SlabState::kSlabDetached) == 0u);
    assert(static_cast<uint8_t>(SlabState::kSlabActive) == 1u);
    assert(static_cast<uint8_t>(SlabState::kSlabDraining) == 2u);
    assert(static_cast<uint8_t>(SlabState::kSlabQuarantined) == 3u);
    assert((kPageCowCloning | kPagePinnedIo | kPageInQuarantine | kPageDrainingFree | kPageDefragReserved) == 0x1Fu);
}

static void test_tail_zero_and_r6_suffix() {
    std::vector<uint8_t> kv(size_t(kExtentPageRows) * kExtentCompRowBytes, 0xAAu);
    std::vector<uint8_t> idx(size_t(kExtentPageRows) * kExtentIdxRowBytes, 0xFFu);

    // valid_rows=17 -> 111 tail rows zeroed: 111*288 = 31,968 B KV + 111*68 = 7,548 B Idx = 39,516 B
    const size_t z = tail_zero_partial_page_bytes(kv.data(), idx.data(), 17u);
    assert(z == 39516u);
    assert(kv[16u * kExtentCompRowBytes] == 0xAAu);
    assert(kv[17u * kExtentCompRowBytes] == 0x00u);
    assert(kv.back() == 0x00u);
    assert(idx[16u * kExtentIdxRowBytes] == 0xFFu);
    assert(idx[17u * kExtentIdxRowBytes] == 0x00u);
    assert(idx.back() == 0x00u);
    assert(tail_zero_partial_page_bytes(kv.data(), idx.data(), 128u) == 0u);

    // Non-transactional R=6 rejected suffix hygiene inside a mapped trailing partial page
    std::fill(kv.begin(), kv.end(), 0xBBu);
    std::fill(idx.begin(), idx.end(), 0xEEu);
    const size_t zr = zero_rejected_speculative_suffix(kv.data(), idx.data(), 124u, 6u);
    assert(zr == 4u * (kExtentCompRowBytes + kExtentIdxRowBytes)); // clamped to 128
    assert(kv[123u * kExtentCompRowBytes] == 0xBBu);
    assert(kv[124u * kExtentCompRowBytes] == 0x00u);
    assert(kv[127u * kExtentCompRowBytes] == 0x00u);
    assert(idx[123u * kExtentIdxRowBytes] == 0xEEu);
    assert(idx[124u * kExtentIdxRowBytes] == 0x00u);
    assert(zero_rejected_speculative_suffix(kv.data(), idx.data(), 120u, 0u) == 0u);
}

static void test_hierarchical_bitmap_and_buddy_basics() {
    HierarchicalBitmap bm(4096u);
    assert(bm.size() == 4096u);
    assert(bm.empty());
    assert(bm.find_first_set() == -1);
    assert(bm.pop_first_set() == -1);
    assert(bm.heap_bytes() > 0u);

    assert(bm.set(1000u));
    assert(!bm.set(1000u));
    assert(bm.set(7u));
    assert(bm.test(7u));
    assert(!bm.test(8u));
    assert(!bm.test(5000u));
    assert(bm.count() == 2u);
    assert(bm.find_first_set() == 7);

    uint32_t seen = 0u;
    bm.for_each_set([&](uint32_t idx) {
        assert(idx == 7u || idx == 1000u);
        ++seen;
    });
    assert(seen == 2u);
    assert(bm.pop_first_set() == 7);
    assert(bm.count() == 1u);
    assert(bm.clear(1000u));
    assert(!bm.clear(1000u));
    assert(bm.empty());
    bm.set(42u);
    bm.clear_all();
    assert(bm.empty());

    // Production shift=17 slab metadata MUST fit strictly inside 161.25 KiB ceiling
    SlabBuddyAllocator prod(kDefaultProductionSlabPages, /*segregate_decode=*/true);
    assert(prod.initialized());
    assert(prod.slab_pages() == 131072u);
    assert(prod.max_order() == 9u);
    assert(prod.num_blk5() == 4096u);
    assert(prod.segregate_decode());
    assert(prod.free_pages() == 131072u);
    assert(prod.live_pages() == 0u);
    assert(prod.draining_free_pages() == 0u);
    assert(prod.intact_order5() == 4096u);
    assert(prod.control_metadata_bytes() <= kMaxSlabControlMetadataBytes);
    assert(!prod.should_defrag_order5());
    std::printf("prod_ctrl_bytes=%zu\n", prod.control_metadata_bytes());

    // L20 = 2 x order=5 (never order=6!)
    int32_t l20_a = -1, l20_b = -1;
    assert(prod.alloc_l20_2x_order5(l20_a, l20_b));
    assert(l20_a >= 0 && l20_b >= 0 && l20_a != l20_b);
    assert((uint32_t(l20_a) % kOrder5Pages) == 0u);
    assert((uint32_t(l20_b) % kOrder5Pages) == 0u);
    assert(prod.is_live(uint32_t(l20_a)));
    assert(prod.block_live(uint32_t(l20_a) >> kOrder5Shift) == 32u);
    assert(prod.block_state(uint32_t(l20_a) >> kOrder5Shift) == BlockState::kBlkActive);

    // alloc_extent_order5_or_fallback on tiny exhausted slab
    SlabBuddyAllocator tiny(64u, true);
    bool used_fb = false;
    int32_t t0 = tiny.alloc_extent_order5_or_fallback(used_fb);
    assert(t0 >= 0 && !used_fb);
    int32_t t1 = tiny.alloc_extent_order5_or_fallback(used_fb);
    assert(t1 >= 0 && !used_fb);
    int32_t t2 = tiny.alloc_extent_order5_or_fallback(used_fb);
    assert(t2 < 0 && used_fb);
    // L20 rollback when 2nd extent fails
    assert(tiny.free_page(uint32_t(t0), false));
    for (uint32_t i = 1u; i < kOrder5Pages; ++i) assert(tiny.free_page(uint32_t(t0) + i, false));
    int32_t rx0 = -1, rx1 = -1;
    assert(!tiny.alloc_l20_2x_order5(rx0, rx1));
    assert(tiny.intact_order5() == 1u);

    // draining_free_bitmap routing & reclaim
    assert(tiny.free_page(uint32_t(t1), /*route_to_draining=*/true));
    assert(tiny.is_draining_free(uint32_t(t1)));
    assert(tiny.draining_free_pages() == 1u);
    const uint32_t rec = tiny.reclaim_draining_free_bitmap();
    assert(rec == 1u);
    assert(tiny.draining_free_pages() == 0u);
    tiny.clear_draining_free_bitmap();

    // set_block_state accessor
    tiny.set_block_state(0u, BlockState::kBlkFree);
    assert(tiny.block_state(0u) == BlockState::kBlkFree);
}

static void run_defrag_pass(
    SlabBuddyAllocator& alloc,
    uint32_t k_cap,
    bool include_decode,
    const std::vector<bool>& pinned_local,
    DefragStats& st)
{
    st.partial_blocks_before = alloc.partial_block_count();
    st.phi_before = alloc.lyapunov_potential();
    for (;;) {
        uint32_t skipped = 0u;
        DefragBlockPlan plan = alloc.reserve_min_block_first_defrag(
            0u, k_cap, include_decode,
            [&](uint32_t lp) noexcept -> bool { return pinned_local[lp]; },
            &skipped);
        st.skipped_pinned_blocks += skipped;
        if (!plan.valid) break;
        assert(plan.min_donor_live_before >= int32_t(plan.victim_live_before));
        assert(plan.src_local.size() == plan.dst_local.size());
        if (plan.victim_live_before > st.max_victim_live) {
            st.max_victim_live = plan.victim_live_before;
        }
        alloc.finish_victim_coalesce(plan);
        const uint64_t phi_now = alloc.lyapunov_potential();
        if (phi_now <= plan.phi_before) {
            st.phi_violations += 1u;
        }
        st.blocks_evacuated += 1u;
        st.pages_moved += static_cast<uint32_t>(plan.src_local.size());
    }
    st.partial_blocks_after = alloc.partial_block_count();
    st.phi_after = alloc.lyapunov_potential();
}

static void test_rt2_cw1_defrag_synergy_and_adversarial_pin() {
    // 1. Adversarial 3.125% (1/32) strided pin across full 4,096 blocks: 0 -> 3,968 intact order=5!
    SlabBuddyAllocator adv(kDefaultProductionSlabPages, /*segregate_decode=*/true);
    std::vector<bool> no_pins(kDefaultProductionSlabPages, false);
    for (uint32_t b = 0u; b < 4096u; ++b) {
        const uint32_t lp = (b << kOrder5Shift) + (b & 31u);
        assert(adv.claim_specific_free_page(lp));
    }
    assert(adv.intact_order5() == 0u);
    assert(adv.should_defrag_order5());
    DefragStats adv_st{};
    run_defrag_pass(adv, 31u, /*include_decode=*/true, no_pins, adv_st);
    assert(adv.intact_order5() == 3968u);
    assert(adv_st.phi_violations == 0u);
    assert(adv_st.phi_after > adv_st.phi_before);
    assert(adv_st.partial_blocks_after == 0u);
    std::printf("adv_intact_after=%u adv_moved=%u\n", adv.intact_order5(), adv_st.pages_moved);

    // 2. Abort path restores victim block state and parked pages cleanly.
    SlabBuddyAllocator ab(128u, true);
    assert(ab.claim_specific_free_page(0u));
    assert(ab.claim_specific_free_page(32u));
    DefragBlockPlan ap = ab.reserve_min_block_first_defrag(
        0u, 4u, false, [](uint32_t) noexcept { return false; });
    assert(ap.valid);
    assert(ab.block_state(ap.victim_blk) == BlockState::kBlkDraining);
    ab.abort_victim_plan(ap);
    assert(ab.block_state(ap.victim_blk) == ap.prev_victim_state);
    assert(ab.draining_free_pages() == 0u);

    // 3. kPagePinnedIo skips pinned victim blocks cleanly.
    std::vector<bool> pin_blk0(128u, false);
    pin_blk0[0] = true;
    uint32_t skipped = 0u;
    DefragBlockPlan sp = ab.reserve_min_block_first_defrag(
        0u, 4u, false, [&](uint32_t lp) noexcept { return pin_blk0[lp]; }, &skipped);
    assert(skipped >= 1u);
    if (sp.valid) {
        assert(sp.victim_blk != 0u);
        ab.abort_victim_plan(sp);
    }

    // 4. Segregated vs Unsegregated k<=4 proof (RT2-D4-11 overturn!):
    //    Seed partial-extent k=1 holes + decode appends.
    SlabBuddyAllocator seg(kDefaultProductionSlabPages, /*segregate_decode=*/true);
    SlabBuddyAllocator unseg(kDefaultProductionSlabPages, /*segregate_decode=*/false);
    for (uint32_t b = 0u; b < 1350u; ++b) {
        const uint32_t lp = b << kOrder5Shift;
        assert(seg.claim_specific_free_page(lp));
        assert(unseg.claim_specific_free_page(lp));
    }
    for (uint32_t i = 0u; i < 6750u; ++i) {
        assert(seg.alloc_decode_page() >= 0);
        assert(unseg.alloc_decode_page() >= 0);
    }
    const uint32_t max_theo_seg = seg.free_pages() / kOrder5Pages;
    const uint32_t max_theo_unseg = unseg.free_pages() / kOrder5Pages;
    DefragStats seg_st{}, unseg_st{};
    run_defrag_pass(seg, 4u, /*include_decode=*/false, no_pins, seg_st);
    run_defrag_pass(unseg, 4u, /*include_decode=*/false, no_pins, unseg_st);
    std::printf("seg_k4_intact=%u/%u unseg_k4_intact=%u/%u seg_moved=%u unseg_moved=%u\n",
                seg.intact_order5(), max_theo_seg,
                unseg.intact_order5(), max_theo_unseg,
                seg_st.pages_moved, unseg_st.pages_moved);
    // Segregated + k<=4 achieves 100% optimal intact blocks (0% shatter)!
    assert(seg.intact_order5() == max_theo_seg);
    assert(seg_st.phi_violations == 0u);
    // Unsegregated + k<=4 fails because decode appends backfilled holes past k=4!
    assert(unseg.intact_order5() < max_theo_unseg);
}

static void test_v3_compaction_trigger_and_backoff() {
    CompactionTriggerConfig cfg{};
    CompactionBackoffState bo{};

    // EMPTY fast path ignores cooldown and margin
    assert(evaluate_compaction_trigger(0u, 0u, 0ULL, 20480u, false, 0ULL, bo, cfg) ==
           CompactionTriggerMode::kEmptyFastPath);

    // 16,384 margin MUST NOT trigger (fixes v2 ping-pong!)
    assert(evaluate_compaction_trigger(20000u, 20000u + 16384u, 0ULL, 20480u, false, 100000ULL, bo, cfg) ==
           CompactionTriggerMode::kNone);

    // 2 * p_p90_req_pages (40,960) required when p90 = 20,480
    assert(evaluate_compaction_trigger(20000u, 20000u + 32768u, 0ULL, 20480u, false, 100000ULL, bo, cfg) ==
           CompactionTriggerMode::kNone);
    assert(evaluate_compaction_trigger(20000u, 20000u + 40960u, 0ULL, 20480u, false, 100000ULL, bo, cfg) ==
           CompactionTriggerMode::kNormal);

    // 0.40 * P_SLAB sustained-traffic dead zone: NONE without pressure, PRESSURE with YELLOW/RED!
    const uint32_t live40 = static_cast<uint32_t>(double(kDefaultProductionSlabPages) * 0.40);
    assert(evaluate_compaction_trigger(live40, live40 + 60000u, 0ULL, 20480u, false, 100000ULL, bo, cfg) ==
           CompactionTriggerMode::kNone);
    assert(evaluate_compaction_trigger(live40, live40 + 4096u, 0ULL, 20480u, true, 100000ULL, bo, cfg) ==
           CompactionTriggerMode::kPressure);

    // Idle >= 500 ms allows up to 0.85 * P_SLAB
    const uint32_t live80 = static_cast<uint32_t>(double(kDefaultProductionSlabPages) * 0.80);
    assert(evaluate_compaction_trigger(live80, live80 + 40960u, 600ULL, 20480u, false, 100000ULL, bo, cfg) ==
           CompactionTriggerMode::kNormal);

    // Exponential backoff 30s -> 60s -> 120s -> 300s + regrow + stable reset
    assert(bo.current_cooldown_ms() == 30000ULL);
    bo.record_abort(10000ULL);
    assert(bo.current_cooldown_ms() == 60000ULL);
    assert(evaluate_compaction_trigger(20000u, 100000u, 0ULL, 10000u, false, 50000ULL, bo, cfg) ==
           CompactionTriggerMode::kNone);
    // PRESSURE overrides cooldown
    assert(evaluate_compaction_trigger(20000u, 100000u, 0ULL, 10000u, true, 50000ULL, bo, cfg) ==
           CompactionTriggerMode::kPressure);
    bo.record_detach(200000ULL);
    bo.record_regrow(250000ULL); // within 120s -> bump to 120s
    assert(bo.current_cooldown_ms() == 120000ULL);
    bo.record_abort(260000ULL);
    assert(bo.current_cooldown_ms() == 300000ULL);
    bo.maybe_reset_stable(900000ULL); // >= 600s since detach -> reset to 30s
    assert(bo.current_cooldown_ms() == 30000ULL);
}

static void test_slab_pin_counters_concurrent_toctou_free() {
    SlabPinCounters pins{};
    assert(!pins.is_draining());
    assert(pins.io_pin_count() == 0u);
    assert(pins.commit_pin_count() == 0u);

    std::atomic<bool> stop{false};
    std::atomic<int> started{0};
    std::atomic<uint64_t> io_acqs{0}, commit_acqs{0}, violations{0};

    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            started.fetch_add(1, std::memory_order_release);
            while (!stop.load(std::memory_order_relaxed) ||
                   io_acqs.load(std::memory_order_relaxed) == 0u ||
                   commit_acqs.load(std::memory_order_relaxed) == 0u) {
                if ((t & 1) == 0) {
                    if (pins.try_acquire_io_pin()) {
                        if (pins.is_draining() && pins.io_pin_count() == 0u) {
                            violations.fetch_add(1u, std::memory_order_relaxed);
                        }
                        io_acqs.fetch_add(1u, std::memory_order_relaxed);
                        pins.release_io_pin();
                    }
                } else {
                    if (pins.try_acquire_commit_pin()) {
                        if (pins.is_draining() && pins.commit_pin_count() == 0u) {
                            violations.fetch_add(1u, std::memory_order_relaxed);
                        }
                        commit_acqs.fetch_add(1u, std::memory_order_relaxed);
                        pins.release_commit_pin();
                    }
                }
                if (stop.load(std::memory_order_relaxed) &&
                    io_acqs.load(std::memory_order_relaxed) > 0u &&
                    commit_acqs.load(std::memory_order_relaxed) > 0u) {
                    break;
                }
            }
        });
    }

    while (started.load(std::memory_order_acquire) < 4) {
        std::this_thread::yield();
    }
    for (int round = 0; round < 200; ++round) {
        pins.seal_draining();
        assert(pins.is_draining());
        assert(!pins.try_acquire_io_pin());
        assert(!pins.try_acquire_commit_pin());
        while (pins.io_pin_count() != 0u || pins.commit_pin_count() != 0u) {
            std::this_thread::yield();
        }
        // Invariant: once drained while sealed, pin counts MUST remain identically 0!
        assert(pins.io_pin_count() == 0u);
        assert(pins.commit_pin_count() == 0u);
        pins.unseal_draining();
        std::this_thread::yield();
    }

    while (io_acqs.load(std::memory_order_acquire) == 0u ||
           commit_acqs.load(std::memory_order_acquire) == 0u) {
        std::this_thread::yield();
    }
    stop.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    assert(violations.load() == 0u);
    assert(io_acqs.load() > 0u && commit_acqs.load() > 0u);
    assert(pins.io_pin_count() == 0u && pins.commit_pin_count() == 0u);
    std::printf("pin_race_io=%llu pin_race_commit=%llu violations=0\n",
                static_cast<unsigned long long>(io_acqs.load()),
                static_cast<unsigned long long>(commit_acqs.load()));
}

static void test_fixable_01_to_11_state_machine_invariants() {
    // 1. Defrag free-page conservation invariant after every single evacuation step.
    SlabBuddyAllocator df(256u, true);
    for (uint32_t b = 0u; b < 8u; ++b) {
        assert(df.claim_specific_free_page(b << kOrder5Shift));
    }
    const uint32_t live_before = df.live_pages();
    for (;;) {
        DefragBlockPlan pl = df.reserve_min_block_first_defrag(
            0u, 31u, false, [](uint32_t) noexcept { return false; });
        if (!pl.valid) break;
        df.finish_victim_coalesce(pl);
        assert(df.free_pages() + df.live_pages() + df.draining_free_pages() == df.slab_pages());
    }
    assert(df.live_pages() == live_before);
    assert(df.draining_free_pages() == 0u);
    assert(df.intact_order5() == 7u);

    // 2. Exact Set 21 7-slab byte ceiling: 4 slabs (KV+Idx) = 22.25 GiB <= 23.0 GiB.
    constexpr uint64_t kKvSlabB = 131072ULL * 128ULL * 288ULL;
    constexpr uint64_t kIdxSlabB = 131072ULL * 128ULL * 68ULL;
    assert(4ULL * (kKvSlabB + kIdxSlabB) <= (23ULL << 30));
    assert(4ULL * (kKvSlabB + kIdxSlabB) == 23890755584ULL);
}

int main() {
    test_constants_and_layout();
    test_tail_zero_and_r6_suffix();
    test_hierarchical_bitmap_and_buddy_basics();
    test_rt2_cw1_defrag_synergy_and_adversarial_pin();
    test_v3_compaction_trigger_and_backoff();
    test_slab_pin_counters_concurrent_toctou_free();
    test_fixable_01_to_11_state_machine_invariants();
    std::puts("UP7_P07_CPP20_ALL_PASS");
    return 0;
}
"""


def test_slab_allocator_cpp20_o3_and_coverage(tmp_path: Path) -> None:
    """Compile & run production slab_allocator.h with -O3 -std=c++20 -Wall -Wextra -Werror."""
    src = tmp_path / "test_up7_p07.cpp"
    exe = tmp_path / "test_up7_p07_o3"
    src.write_text(CPP20_HARNESS, encoding="utf-8")

    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None, "Need clang++ or g++ on PATH"

    cmd = [
        compiler,
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-pthread",
        f"-I{SLAB_HDR.parent}",
        str(src),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"

    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Execution failed:\n{run.stdout}\n{run.stderr}"
    assert "UP7_P07_CPP20_ALL_PASS" in run.stdout


def test_slab_allocator_tsan_clean(tmp_path: Path) -> None:
    """Verify SlabPinCounters & allocator harness execute with zero ThreadSanitizer races."""
    src = tmp_path / "test_up7_p07_tsan.cpp"
    exe = tmp_path / "test_up7_p07_tsan"
    src.write_text(CPP20_HARNESS, encoding="utf-8")

    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None, "Need clang++ or g++ on PATH"

    comp = subprocess.run(
        [
            compiler,
            "-O1",
            "-g",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=thread",
            "-pthread",
            f"-I{SLAB_HDR.parent}",
            str(src),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"TSan compile failed:\n{comp.stdout}\n{comp.stderr}"

    env = dict(os.environ)
    env["TSAN_OPTIONS"] = "halt_on_error=1:second_deadlock_stack=1"
    run = subprocess.run([str(exe)], capture_output=True, text=True, env=env, check=False)
    assert run.returncode == 0, f"TSan failed:\n{run.stdout}\n{run.stderr}"
    assert "ThreadSanitizer" not in run.stderr, f"TSan reported warnings:\n{run.stderr}"
    assert "UP7_P07_CPP20_ALL_PASS" in run.stdout


def test_hardened_r16_rejects_ternary_and_4u_mutations(tmp_path: Path) -> None:
    """Verify hardened R16 regex catches ternary-only 4u, commented 8u, and p1/p2 max_slabs=4u."""
    spec = importlib.util.spec_from_file_location("formal.audit_real_code", ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    audit = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = audit
    spec.loader.exec_module(audit)

    # 1. Live repo passes cleanly with 0 findings (incl. R8!).
    live_r16 = audit.check_r16_shader_bounds_guards(ROOT)
    assert live_r16 == [], f"Live R16 failed: {live_r16}"
    live_r8 = audit.check_r8_abi_immutable_and_no_map_private(ROOT, check_git=True)
    assert live_r8 == [], f"Live R8 failed: {live_r8}"

    # 2. Mutated repo: ternary (slab_id >= 4u) without `if (slab_id >= 8u) return nullptr;` MUST fail!
    sh_dir = tmp_path / "omlx/native/deepseek_v41_metal41/shaders"
    sh_dir.mkdir(parents=True)
    (sh_dir / "p5_indexer_w0p1v2.metal").write_text(
        "inline const device uchar* p5_key_ptr(int pos) {\n"
        "    if (pos < 0 || slot_id >= kMaxBatch || page_idx >= kMaxPagesPerSeq ||\n"
        "        phys_page < 0 || uint(phys_page) >= sp->n_idx_pages_cap ||\n"
        "        sp->idx_slab_shift >= 32u) return nullptr;\n"
        "    // if (slab_id >= 8u) return nullptr;\n"
        "    const uint64_t addr = (slab_id >= 4u) ? sp->idx_page_slab_ptrs_hi[slab_id - 4u] : sp->idx_page_slab_ptrs[slab_id];\n"
        "    return reinterpret_cast<const device uchar*>(addr);\n"
        "}\n"
        "kernel void p5_index_select_rows_bf16_512() {\n"
        "    if (prm.n_blks > kCandTopKBlocks) return;\n"
        "}\n",
        encoding="utf-8",
    )
    (sh_dir / "p1_barriers_common.metal").write_text(
        "const uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 4u : 16u;\n",
        encoding="utf-8",
    )
    (sh_dir / "p2_decode_attn_bk64.metal").write_text(
        "uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 4u : 16u;\n",
        encoding="utf-8",
    )
    mut_findings = audit.check_r16_shader_bounds_guards(tmp_path)
    msgs = "\n".join(f.message for f in mut_findings)
    assert "if (slab_id >= 8u) return nullptr;" in msgs
    assert "max_slabs must be 8u" in msgs
    assert sum(1 for f in mut_findings if "max_slabs must be 8u" in f.message) == 2


def test_try_fork_cow_from_token_slot_gen_only() -> None:
    """Verify _try_fork_cow_from_token gates on slot_gen + pos (NOT raw cow_page_ids) via AST."""
    eng_path = ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"
    src = eng_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    fn_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_try_fork_cow_from_token":
            fn_node = node
            break
    assert fn_node is not None, "_try_fork_cow_from_token not found"

    # Extract all variable names compared inside any Compare node (incl. int(cow_gen), no exec/eval!).
    compared_names: set[str] = set()
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Compare):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    compared_names.add(sub.id)
    assert "cur_gen" in compared_names and "cow_gen" in compared_names
    assert "meta_gen" in compared_names and "meta_pos" in compared_names
    assert "cow_page_ids" not in compared_names, "Must NOT compare raw cow_page_ids after compaction!"
    assert "meta_page_ids" not in compared_names, "Must NOT compare raw meta_page_ids after compaction!"


def test_up7_p07_live_wiring_invariants() -> None:
    """Verify every required UP7-P7 production wiring invariant on disk."""
    # 1. R8-clean ABI header (0 git diff lines)
    git_exe = shutil.which("git")
    assert git_exe is not None, "git executable required"
    diff = subprocess.run(
        [git_exe, "-C", str(ROOT), "diff", "--", "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert diff.returncode == 0 and diff.stdout.strip() == "", "v41_metal41_abi.h must stay R8-clean!"

    # 2. Shaders: p1/p2 max_slabs == 8u, p5:842 tile_keys != nullptr
    p1 = (ROOT / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal").read_text()
    p2 = (ROOT / "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal").read_text()
    p5 = (ROOT / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal").read_text()
    assert "(a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in p1
    assert "(a.row_bytes == kIdxRowBytes) ? 8u : 16u;" in p2
    assert "if (sn + int(lane) < P_seq && tile_keys != nullptr)" in p5

    # 3. Runtime shift=17 defaults & q4_commit_mu routing
    sp_h = (ROOT / "omlx/native/deepseek_v41_metal41/statepool/state_pool.h").read_text()
    sp_mm = (ROOT / "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm").read_text()
    sd_mm = (ROOT / "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm").read_text()
    fwd_mm = (ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm").read_text()
    exec_mm = (ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text()
    ra_mm = (ROOT / "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm").read_text()
    dad_mm = (ROOT / "omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.mm").read_text()
    br_py = (ROOT / "omlx/patches/deepseek_v41/statepool_bridge.py").read_text()
    lean_sp = (ROOT / "formal/lean/V41Formal/StatePoolBounds.lean").read_text()

    assert "kDefaultProductionIdxSlabShift" in sp_h
    assert "valid_rows_by_src[kNumKvSrcLayers]" in sp_h
    assert "kPageCowCloning" in sp_mm and "kPagePinnedIo" in sp_mm
    assert "if (it->second == 0u)" in sp_mm and "active_reservations.erase(it);" in sp_mm
    assert "kSlabQuarantined" in sp_mm and "min_committed_lp_p1" in sp_mm
    sp_mm_code = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", sp_mm, flags=re.S))
    assert "rev_refs" not in sp_mm_code, "MUST NOT allocate rev_refs[655360]!"
    assert "commit_and_signal_q4(one, 1u, co)" in sd_mm
    assert "kDefaultProductionIdxSlabShift" in sd_mm
    assert "commit_and_signal_q4(cbs, 1u)" in fwd_mm
    assert "kIdxStateMergedSetId" in fwd_mm
    assert exec_mm.count("ap3.slabs[4 + i] = sp_abi.idx_page_slab_ptrs_hi[i];") == 3
    assert "copy_slot_page_slice_pinned(" in exec_mm
    assert "grow_lazy_kv_slab_with_external_residency(" in exec_mm
    assert ra_mm.count("s.buf_bytes_ext.clear();") >= 2
    assert "kIdxStateMergedSetId" in ra_mm and "buffers_unchanged" in ra_mm
    assert "17u, 17u" in dad_mm
    assert "kv_slab_shift: int = 17" in br_py and "idx_slab_shift: int = 17" in br_py
    assert 'sp_dir / "slab_allocator.h"' in br_py
    assert "def kIdxMaxSlabs     : Nat := 8" in lean_sp

    # 4. FIXABLE-01..11 wiring invariants
    assert "recompute_total_free_pages_locked()" in sp_mm
    assert "bind_freed_pages_rings(" in sp_mm and "drain_all_freed_pages_rings_locked(" in sp_mm
    assert "kPageInQuarantine | kPageDefragReserved" in sp_mm
    assert "detached_kv_bytes" in sp_mm and "detached_idx_bytes" in sp_mm
    assert "io_pin drain timeout" in sp_mm and "commit_pin drain timeout" in sp_mm
    assert "zero_rejected_r6_suffix(" in exec_mm
    assert "compact_top_slab_if_needed(" in exec_mm and "defrag_slab_order5_if_needed(" in exec_mm
    assert "kv_slabs.size() > 7u" in ra_mm
    assert ra_mm.count("s.buf_bytes_ext.clear();") >= 4
    hb_test = (ROOT / "tests/test_o3b_wt1d_b2_kv_load_hb.py").read_text()
    assert "kDefaultProductionIdxSlabShift" in hb_test
    assert (ROOT / "formal/tla/SlabCompaction.tla").is_file()
    assert (ROOT / "formal/tla/SlabCompaction.cfg").is_file()
    audit_txt = (ROOT / "formal/audit_real_code.py").read_text()
    assert "r16d_drop_p5_slab_id_8u_guard" in audit_txt
    assert "r16e_regress_p1_max_slabs_4u" in audit_txt
    assert "r16f_regress_p2_max_slabs_4u" in audit_txt

    # 5. No bare TODO/stub or skipped tests
    this_txt = Path(__file__).read_text()
    assert re.search(r"pytest\.mark\.skip", this_txt) is None
