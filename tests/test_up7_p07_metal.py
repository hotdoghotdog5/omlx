# SPDX-License-Identifier: MIT
"""
Campaign UP-7 Pillar UP7-P7 live Metal runtime tests (strictly GPU/FIFO gated).

Compiles and executes an Objective-C++20 harness against the real
`StatePoolManager` (`state_pool.mm`) and `ResidencyArena` (`residency_arena.mm`)
on Apple Silicon Metal 4.1 hardware via `.fifo_queue/pending/`.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

ROOT = Path(__file__).resolve().parents[1]

OBJCXX_METAL_HARNESS = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "state_pool.h"
#include "residency_arena.h"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace omlx::v41;

static int test_p2_oom_rollback_with_matched_p1(id<MTLDevice> dev) {
    StatePoolManager pool;
    StatePoolConfig cfg{};
    cfg.kv_slab_shift = 6u;   // 64 pg/slab
    cfg.idx_slab_shift = 6u;  // 64 pg/slab (tests hi[] parity too)
    cfg.n_kv_pages_cap = 64u;
    cfg.n_idx_pages_cap = 64u;
    cfg.max_kv_slabs = 4u;
    cfg.max_ref_pages = 256u;
    cfg.create_private_residency_sets = false;
    std::string err;
    if (!pool.init_with_device(cfg, dev, &err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    const int32_t s0 = pool.allocate_slot();
    if (s0 < 0) return 2;

    // Fill all 64 pages of slab 0 (lp=0..63), then grow slab 1.
    for (uint32_t i = 0u; i < 64u; ++i) {
        const int32_t p = pool.alloc_kv_page();
        if (p < 0 || !pool.set_page_table_entry(0u, static_cast<uint16_t>(s0), i, p)) return 3;
    }
    if (!pool.grow_lazy_kv_slab(&err)) return 5;

    // Allocate 2 pages in slab 1; bind lp=0 (frees 1 page in slab 0) and release lp=1..5 (5 more -> 6 free in slab 0).
    // With live_u=2 and pressure_margin=64/16=4, free_lower=6 >= 2+4 triggers CompactionTriggerMode::kPressure!
    const int32_t p_slab1_a = pool.alloc_kv_page(); // slab 1
    const int32_t p_slab1_b = pool.alloc_kv_page(); // slab 1
    if (p_slab1_a < 64 || p_slab1_b < 64) return 6;
    if (!pool.set_page_table_entry(0u, static_cast<uint16_t>(s0), 0u, p_slab1_a)) return 7;
    for (uint32_t i = 1u; i <= 5u; ++i) {
        if (!pool.set_page_table_entry(0u, static_cast<uint16_t>(s0), i, -1)) return 7;
    }
    if (!pool.set_page_table_entry(0u, static_cast<uint16_t>(s0), 128u, p_slab1_b)) return 8;
    pool.slot_pos_data()[s0] = 256 * 2 - 1; // min_committed_lp_p1[0][s0] = 2 -> lp=0 copied in P1, lp=128 in P2!

    const uint32_t alloc_before = pool.metrics().allocated_kv_pages;
    const uint32_t free_before = pool.free_kv_pages_count();
    const int32_t pt0_before = pool.get_page_table_entry(0u, static_cast<uint16_t>(s0), 0u);
    const int32_t pt128_before = pool.get_page_table_entry(0u, static_cast<uint16_t>(s0), 128u);

    // During P2 fence wait (after P1 copied lp=0 taking 1 of 6 free slab-0 pages), exhaust the remaining 5 slab-0 pages.
    std::vector<int32_t> exhaust_pages;
    pool.set_q4_fence_callbacks(
        []() { return Q4FenceToken{1ULL, 11ULL}; },
        [&](const Q4FenceToken&, uint64_t, std::string&) {
            for (int k = 0; k < 5; ++k) {
                const int32_t ep = pool.alloc_kv_page();
                if (ep >= 0) exhaust_pages.push_back(ep);
            }
            return true;
        });

    auto cr = pool.compact_top_slab(/*now_ms=*/100000ULL, /*pressure=*/true, 0ULL, 0u);
    if (cr.trigger != CompactionTriggerMode::kPressure || cr.pages_migrated_p1 != 1u ||
        cr.ok || cr.detached || cr.error.find("P2 OOM") == std::string::npos) {
        std::fprintf(stderr, "expected P2 OOM abort with 1 P1 copy (trig=%u p1=%u err=%s)\n",
                     static_cast<unsigned>(cr.trigger), cr.pages_migrated_p1, cr.error.c_str());
        return 9;
    }
    if (exhaust_pages.size() != 5u) return 9;
    if (pool.metrics().allocated_kv_pages != alloc_before + 5u) {
        std::fprintf(stderr, "allocated_kv_pages leaked: %u != %u\n",
                     pool.metrics().allocated_kv_pages, alloc_before + 5u);
        return 10;
    }
    if (pool.free_kv_pages_count() != free_before - 5u) {
        std::fprintf(stderr, "free_kv_pages_count leaked: %u != %u\n",
                     pool.free_kv_pages_count(), free_before - 5u);
        return 11;
    }
    if (pool.get_page_table_entry(0u, static_cast<uint16_t>(s0), 0u) != pt0_before ||
        pool.get_page_table_entry(0u, static_cast<uint16_t>(s0), 128u) != pt128_before) {
        std::fprintf(stderr, "page_table mutated on P2 OOM!\n");
        return 12;
    }
    for (int32_t ep : exhaust_pages) {
        (void)pool.release_kv_page(ep);
    }
    return 0;
}

static int test_defrag_timeout_and_concurrent_free_metrics(id<MTLDevice> dev) {
    StatePoolManager pool;
    StatePoolConfig cfg{};
    cfg.kv_slab_shift = 7u;  // 128 pg = 4 order=5 blocks
    cfg.idx_slab_shift = 7u;
    cfg.n_kv_pages_cap = 128u;
    cfg.n_idx_pages_cap = 128u;
    cfg.max_kv_slabs = 1u;
    cfg.max_ref_pages = 128u;
    cfg.create_private_residency_sets = false;
    std::string err;
    if (!pool.init_with_device(cfg, dev, &err)) return 20;

    const int32_t s0 = pool.allocate_slot();
    if (s0 < 0) return 21;
    // Create 2 sparse active blocks by allocating 2 extents and freeing 31 pages from each.
    const int32_t e0 = pool.alloc_extent_order5();
    const int32_t e1 = pool.alloc_extent_order5();
    if (e0 < 0 || e1 < 0) return 22;
    for (int32_t i = 1; i < 32; ++i) {
        (void)pool.release_kv_page(e0 + i);
        (void)pool.release_kv_page(e1 + i);
    }
    (void)pool.set_page_table_entry(0u, static_cast<uint16_t>(s0), 0u, e0);
    (void)pool.set_page_table_entry(0u, static_cast<uint16_t>(s0), 1u, e1);

    const uint32_t alloc0 = pool.metrics().allocated_kv_pages;
    const uint32_t free0 = pool.free_kv_pages_count();

    // 1. Force timeout abort in wait_cb -> MUST preserve allocated & free counts identically!
    pool.set_pin_wait_timeout_ms(5ULL);
    std::atomic<uint64_t> seen_timeout{0ULL};
    pool.set_q4_fence_callbacks(
        []() { return Q4FenceToken{1ULL, 99ULL}; },
        [&](const Q4FenceToken&, uint64_t tmo, std::string& e) {
            seen_timeout.store(tmo, std::memory_order_relaxed);
            e = "injected timeout";
            return false;
        });
    std::string derr;
    (void)pool.defrag_slab_order5(0u, 4u, 4u, false, &derr);
    if (seen_timeout.load() != 5ULL) return 23;
    if (pool.metrics().allocated_kv_pages != alloc0) return 24;
    if (pool.free_kv_pages_count() != free0) return 25;

    // 2. Normal defrag completion -> MUST preserve allocated & free counts identically!
    pool.set_q4_fence_callbacks(
        []() { return Q4FenceToken{1ULL, 100ULL}; },
        [](const Q4FenceToken&, uint64_t, std::string&) { return true; });
    auto ds = pool.defrag_slab_order5(0u, 4u, 4u, false, &derr);
    if (ds.blocks_evacuated == 0u) return 26;
    if (pool.metrics().allocated_kv_pages != alloc0) return 27;
    if (pool.free_kv_pages_count() != free0) return 28;
    return 0;
}

static int test_p2_timeout_quarantine_and_3ring_overflow(id<MTLDevice> dev) {
    StatePoolManager pool;
    StatePoolConfig cfg{};
    cfg.kv_slab_shift = 6u;
    cfg.idx_slab_shift = 6u;
    cfg.n_kv_pages_cap = 128u;
    cfg.n_idx_pages_cap = 128u;
    cfg.max_kv_slabs = 2u;
    cfg.max_ref_pages = 128u;
    cfg.create_private_residency_sets = false;
    std::string err;
    if (!pool.init_with_device(cfg, dev, &err)) return 40;

    // Bind 3 rings: ring 0 has 1 valid free, ring 1 has overflow_count=1 -> drain MUST account ring 0!
    std::vector<V41FreedPageEntry> e0(4), e1(4), e2(4);
    V41GpuFreedPagesRingHeader h0{}, h1{}, h2{};
    h0.capacity = 4u; h0.mask = 3u;
    h1.capacity = 4u; h1.mask = 3u; h1.overflow_count = 1u;
    h2.capacity = 4u; h2.mask = 3u;
    const int32_t pf = pool.alloc_kv_page();
    if (pf < 0) return 41;
    e0[0].phys_page = pf;
    h0.gpu_write_head = 1u;
    V41GpuFreedPagesRingHeader* hdrs[3] = {&h0, &h1, &h2};
    uint64_t addrs[3] = {0x1000ULL, 0x2000ULL, 0x3000ULL};
    V41FreedPageEntry* ents[3] = {e0.data(), e1.data(), e2.data()};
    if (!pool.bind_freed_pages_rings(hdrs, addrs, ents, 3u)) return 42;
    std::string rerr;
    const uint32_t drained = pool.drain_gpu_freed_pages_ring(&rerr);
    if (drained != 1u || pool.metrics().gpu_freed_pages_drained != 1u || rerr.empty()) return 43;

    // P2 fence timeout MUST quarantine top slab (never detach!).
    pool.set_pin_wait_timeout_ms(7ULL);
    pool.set_q4_fence_callbacks(
        []() { return Q4FenceToken{1ULL, 5ULL}; },
        [](const Q4FenceToken&, uint64_t, std::string& e) {
            e = "p2 timeout";
            return false;
        });
    auto cr = pool.compact_top_slab(100000ULL, true, 0ULL, 0u);
    if (!cr.quarantined || cr.detached || pool.slab_state(1u) != SlabState::kSlabQuarantined) {
        return 44;
    }
    return 0;
}

static int test_set21_5_to_4_to_3_and_7slab_cap(id<MTLDevice> dev) {
    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    if (!q4) return 60;
    v41::ResidencyArena arena(dev, q4);
    MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    std::vector<id<MTLBuffer>> kvs, idxs, st;
    for (int i = 0; i < 7; ++i) {
        kvs.push_back([dev newBufferWithLength:65536 options:opts]);
        idxs.push_back([dev newBufferWithLength:65536 options:opts]);
    }
    st.push_back([dev newBufferWithLength:65536 options:opts]);
    std::string err;

    auto slice = [](const std::vector<id<MTLBuffer>>& v, size_t n) {
        return std::vector<id<MTLBuffer>>(v.begin(), v.begin() + static_cast<ptrdiff_t>(n));
    };
    if (!arena.register_design_b_kv_slabs(slice(kvs, 7), slice(idxs, 7), st, err)) return 61;
    if (!arena.is_slab_attached(20u) || !arena.is_slab_attached(21u) || !arena.is_slab_attached(22u)) return 62;
    if (!arena.register_design_b_kv_slabs(slice(kvs, 5), slice(idxs, 5), err)) return 63;
    if (arena.stats().active_sets_on_queue != 3u) return 64;
    if (!arena.register_design_b_kv_slabs(slice(kvs, 4), slice(idxs, 4), err)) return 65;
    if (!arena.is_slab_attached(21u) || arena.stats().active_sets_on_queue != 3u) return 66;
    if (!arena.register_design_b_kv_slabs(slice(kvs, 3), slice(idxs, 3), err)) return 67;
    if (arena.is_slab_attached(21u) || arena.stats().active_sets_on_queue != 2u) return 68;
    arena.close();
    return 0;
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "No Metal device\n");
            return 99;
        }
        int rc = test_p2_oom_rollback_with_matched_p1(dev);
        if (rc != 0) return rc;
        rc = test_defrag_timeout_and_concurrent_free_metrics(dev);
        if (rc != 0) return rc;
        rc = test_p2_timeout_quarantine_and_3ring_overflow(dev);
        if (rc != 0) return rc;
        rc = test_set21_5_to_4_to_3_and_7slab_cap(dev);
        if (rc != 0) return rc;
        std::puts("UP7_P07_METAL_ALL_PASS");
        return 0;
    }
}
"""


def test_up7_p07_live_metal_compaction_defrag_and_set21(tmp_path: Path) -> None:
    """Compile and run live Metal 4.1 StatePoolManager + ResidencyArena tests."""
    src = tmp_path / "test_up7_p07_metal.mm"
    exe = tmp_path / "test_up7_p07_metal"
    src.write_text(OBJCXX_METAL_HARNESS, encoding="utf-8")

    xcrun = shutil.which("xcrun")
    assert xcrun is not None, "xcrun required on macOS Metal runner"
    base = ROOT / "omlx/native/deepseek_v41_metal41"
    comp = subprocess.run(
        [
            xcrun,
            "clang++",
            "-O2",
            "-std=c++20",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{base / 'include'}",
            f"-I{base / 'statepool'}",
            f"-I{base / 'runtime'}",
            str(src),
            str(base / "statepool/state_pool.mm"),
            str(base / "runtime/residency_arena.mm"),
            "-framework",
            "Foundation",
            "-framework",
            "Metal",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"Compile failed:\n{comp.stdout}\n{comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Metal test failed (rc={run.returncode}):\n{run.stdout}\n{run.stderr}"
    assert "UP7_P07_METAL_ALL_PASS" in run.stdout
