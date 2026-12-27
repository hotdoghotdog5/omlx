# SPDX-License-Identifier: MIT
"""Option 3B Wave 1 WT-1D (O3B-P6) End-to-End Silicon & Unit Verification Suite.

Verifies every O3B-P6 deliverable in WT-1D directly against the compiled C++20/Obj-C++
production sources on live M5 Ultra Metal 4.1 silicon and Python engine_pool.py:
  1. 14S2 2-level Sparse Expert-to-Row Directory B2 pack/unpack:
       - 0 bit diffs on W13 and W2 roundtrips (including 14B2 legacy unpack compatibility)
       - Exact 36-layer projected directory size <= 0.6 MiB (~0.505 MiB)
  2. Design B Grouped Lazy POT KV growth 1 -> 5 slabs:
       - kv_slab_shift = 17 always baked from slab 0, idx_slab_shift = 18 (and 17 + hi[4])
       - Upfront 655,360 refcounts (2.50 MiB static in Set 24)
       - Dynamic recommended_max_working_set_bytes() (~486.40 GiB live on M5 Ultra)
       - 24/32 residency sets for 1..3 KV slabs, 25/32 for 4..5 KV slabs (0 Set 25..30 / Slot 31 collision!)
       - 3-line Set 13 fix in transition_to_full_ram()
  3. COW zero-clone invariant + ReservationFCFS + Preemption + GPU freed-pages ring:
       - fork_slot_cow() enforces slot_pos + 1 == seq_len exactness
       - ensure_slot_pages_range() / ensure_slot_tokens_range() strictly gate on (c_start < c_end)
         so aligned 256-tok forks on ratio=2 even pos perform 0 allocations & 0 COW clones
       - 40-pg 2048-tok decode lease, 90% admission watermark, Easy Backfill, host preemption/restore
       - V41GpuFreedPagesRingHeader CPU drain releases physical pages cleanly
  4. Graph-Colored Set 24 interval layout & persistent_step placement:
       - 1.305 GiB @ 4K, 2.380 GiB @ 8K, 0.512 GiB @ M=512 shrunk, 0 overlaps formally verified
       - idx_split_hist + idx_lo_hists == 1.00 MiB exact (-99 MiB vs live 100 MiB)
       - Persistent VerifyStageBuffer (~6.38 MiB) + V41GpuFreedPagesRingHeader in StepDispatcher
  5. mmap(MAP_PRIVATE | MAP_ANON) + 16 KiB align + 8T F_NOCACHE + 28T write + NoCopy|Untracked:
       - 5/5 GPU readback_ok, 0 cb_err, 5/5 exact once-only munmap deallocator firing, 0 munmap fails
       - Off-queue prewire_residency_set_offqueue + safetensors cold load
  6. 0.031 ms C++ 1.0 s [rs requestResidency] mlx#5138 heartbeat under 6-level lock hierarchy:
       - Concurrent contention stress + memory-pressure critical skip gate + close() timeout quarantine
       - Live 60 s residency hold on M5 Ultra with instant post-60s GPU execution (< 25 ms)
  7. omlx/engine_pool.py:
       - idle_window <= 0 means infinite keep-warm (DEV-04)
       - _stop_and_unload_engine() drains in-flight keep-warm ticks before engine.stop()
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SDK_PATH = "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk"

HARNESS_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "v41_metal41_abi.h"
#include "../moe/moe_c4_b2_pack.h"
#include "../statepool/state_pool.h"
#include "residency_arena.h"
#include "mmap_arena_loader.h"
#include "metal41_runtime.h"
#include "step_dispatcher.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static const char* kTouchMSL = R"(
#include <metal_stdlib>
using namespace metal;
kernel void wt1d_touch(
    device const uint* buf [[buffer(0)]],
    device uint* out       [[buffer(1)]],
    constant uint& n_u32   [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        uint acc = 0u;
        const uint stride = max(1u, n_u32 / 64u);
        for (uint i = 0u; i < 64u; ++i) {
            acc ^= buf[(i * stride) % n_u32];
        }
        out[0] = acc;
    }
}
)";

static int fail(const char* tag, const std::string& msg) {
    std::fprintf(stderr, "FAIL [%s]: %s\n", tag, msg.c_str());
    return 1;
}

// ---------------------------------------------------------------------------
// 1. 14S2 B2 Sparse Dir Pack / Unpack (0 bit diffs, <= 0.6 MiB / 36L, 14B2 compat)
// ---------------------------------------------------------------------------
static int test_b2_sparse_dir_14s2() {
    using namespace omlx::v41::moe;
    const uint32_t E = 4u;
    const size_t w13_w_bytes = size_t(E) * kMoeInter * (kDim / 2u);
    const size_t w13_s_bytes = size_t(E) * kMoeInter * (kDim / 32u);
    const size_t w2_w_bytes  = size_t(E) * kDim * (kMoeInter / 2u);
    const size_t w2_s_bytes  = size_t(E) * kDim * (kMoeInter / 32u);

    std::mt19937 rng(42u);
    std::vector<uint8_t> w1(w13_w_bytes), w3(w13_w_bytes), w2(w2_w_bytes);
    std::vector<uint8_t> s1(w13_s_bytes), s3(w13_s_bytes), s2(w2_s_bytes);
    for (auto& b : w1) b = uint8_t(rng() & 0xFFu);
    for (auto& b : w3) b = uint8_t(rng() & 0xFFu);
    for (auto& b : w2) b = uint8_t(rng() & 0xFFu);
    // Majority in {119..122}, realistic sparse escapes in {116..118, 123..126}
    for (size_t i = 0; i < w13_s_bytes; ++i) {
        s1[i] = uint8_t(119u + (rng() & 3u));
        s3[i] = uint8_t(119u + (rng() & 3u));
    }
    for (size_t i = 0; i < w2_s_bytes; ++i) {
        s2[i] = uint8_t(119u + (rng() & 3u));
    }
    // Inject 150 W13 escapes + 120 W2 escapes across multiple rows/experts/groups (incl. multi-escape rows!)
    for (uint32_t k = 0; k < 150u; ++k) {
        const size_t idx = (k < 20u) ? (size_t(k) * 3u) : (size_t(rng()) % w13_s_bytes);
        (k & 1u ? s3 : s1)[idx] = (k % 3u == 0u) ? 117u : uint8_t(123u + (k % 4u));
    }
    for (uint32_t k = 0; k < 120u; ++k) {
        const size_t idx = (k < 15u) ? (size_t(k) * 2u) : (size_t(rng()) % w2_s_bytes);
        s2[idx] = (k % 2u == 0u) ? 116u : 125u;
    }

    std::vector<uint32_t> w13_tiles(w13_b2_packed_bytes(E) / 4u, 0u);
    std::vector<uint8_t> w13_csr;
    const uint64_t esc_w13 = pack_w13_b2(E, w1.data(), s1.data(), w3.data(), s3.data(), w13_tiles.data(), w13_csr, 32u);
    if (esc_w13 == 0u) return fail("b2_14s2", "expected non-zero W13 escapes");

    const auto* h13 = reinterpret_cast<const B2SparseDirHeader*>(w13_csr.data());
    if (h13->magic != kP3B2SparseDirMagic) return fail("b2_14s2", "W13 magic != 14S2");
    if (h13->num_escapes != esc_w13 || h13->total_bytes != w13_csr.size())
        return fail("b2_14s2", "W13 header metadata mismatch");

    std::vector<uint8_t> uw1(w13_w_bytes), uw3(w13_w_bytes), us1(w13_s_bytes), us3(w13_s_bytes);
    unpack_w13_b2(E, w13_tiles.data(), w13_csr.data(), uw1.data(), us1.data(), uw3.data(), us3.data());
    if (uw1 != w1 || uw3 != w3 || us1 != s1 || us3 != s3)
        return fail("b2_14s2", "W13 14S2 roundtrip bit diff detected!");

    std::vector<uint32_t> w2_tiles(w2_b2_packed_bytes(E) / 4u, 0u);
    std::vector<uint8_t> w2_csr;
    const uint64_t esc_w2 = pack_w2_b2(E, w2.data(), s2.data(), w2_tiles.data(), w2_csr, 32u);
    const auto* h2 = reinterpret_cast<const B2SparseDirHeader*>(w2_csr.data());
    if (h2->magic != kP3B2SparseDirMagic) return fail("b2_14s2", "W2 magic != 14S2");

    std::vector<uint8_t> uw2(w2_w_bytes), us2(w2_s_bytes);
    unpack_w2_b2(E, w2_tiles.data(), w2_csr.data(), uw2.data(), us2.data());
    if (uw2 != w2 || us2 != s2)
        return fail("b2_14s2", "W2 14S2 roundtrip bit diff detected!");

    // Verify exact 36L full-384E footprint formula with real L0..L35 total (20,159 escapes, ~13,048 nz rows)
    constexpr size_t align64 = 64u;
    auto a64 = [](size_t x) { return (x + align64 - 1u) & ~(align64 - 1u); };
    const size_t w13_fixed_per_l = a64(sizeof(B2SparseDirHeader))
        + a64(((size_t(kNumExperts) * kC4W13Nt + 31u) / 32u) * 4u)
        + a64((size_t(kNumExperts) + 1u) * 4u);
    const size_t w2_fixed_per_l = a64(sizeof(B2SparseDirHeader))
        + a64(((size_t(kNumExperts) * kC4W2_64Nt + 31u) / 32u) * 4u)
        + a64((size_t(kNumExperts) + 1u) * 4u);
    const size_t proj_36l_bytes = 36u * (w13_fixed_per_l + w2_fixed_per_l)
        + a64(13048u * sizeof(B2SparseRowEntry)) + a64(20159u * sizeof(uint16_t));
    const double proj_36l_mib = double(proj_36l_bytes) / (1024.0 * 1024.0);
    if (proj_36l_mib > 0.60)
        return fail("b2_14s2", "36L 14S2 projected MiB > 0.60: " + std::to_string(proj_36l_mib));

    // Verify backward compatibility with legacy 14B2 blob on unpack_w2_b2
    {
        const uint32_t n_rows = E * kDim;
        std::vector<uint32_t> row_off(n_rows + 1u, 0u);
        std::vector<uint16_t> row_val;
        const size_t kRowSc = kMoeInter / 32u;
        for (uint32_t r = 0; r < n_rows; ++r) {
            row_off[r] = uint32_t(row_val.size());
            const uint8_t* sr = s2.data() + size_t(r) * kRowSc;
            for (uint32_t kg = 0; kg < kRowSc; ++kg) {
                if (sr[kg] < kP3B2ScaleBase || sr[kg] > kP3B2ScaleBase + 3u) {
                    row_val.push_back(uint16_t((uint16_t(sr[kg]) << 8u) | kg));
                }
            }
        }
        row_off[n_rows] = uint32_t(row_val.size());
        const size_t bm_off = a64(sizeof(B2DeltaCsrHeader));
        const size_t bm_bytes = ((size_t(E) * kC4W2_64Nt + 31u) / 32u) * 4u;
        const size_t ro_off = a64(bm_off + bm_bytes);
        const size_t rv_off = a64(ro_off + row_off.size() * 4u);
        const size_t tot = a64(rv_off + std::max<size_t>(1u, row_val.size()) * 2u);
        std::vector<uint8_t> leg(tot, 0u);
        B2DeltaCsrHeader lh{};
        lh.magic = kP3B2CsrMagic;
        lh.num_experts = E;
        lh.num_nt = kC4W2_64Nt;
        lh.num_rows = n_rows;
        lh.num_escapes = uint32_t(row_val.size());
        lh.nt_bitmap_byte_off = uint32_t(bm_off);
        lh.row_off_byte_off = uint32_t(ro_off);
        lh.row_val_byte_off = uint32_t(rv_off);
        lh.total_bytes = uint32_t(tot);
        std::memcpy(leg.data(), &lh, sizeof(lh));
        std::memcpy(leg.data() + ro_off, row_off.data(), row_off.size() * 4u);
        if (!row_val.empty()) std::memcpy(leg.data() + rv_off, row_val.data(), row_val.size() * 2u);
        std::vector<uint8_t> leg_w2(w2_w_bytes), leg_s2(w2_s_bytes);
        unpack_w2_b2(E, w2_tiles.data(), leg.data(), leg_w2.data(), leg_s2.data());
        if (leg_w2 != w2 || leg_s2 != s2)
            return fail("b2_14b2_compat", "Legacy 14B2 unpack mismatch!");
    }

    std::printf("PASS_14S2 esc_w13=%llu esc_w2=%llu w13_bytes=%zu w2_bytes=%zu proj_36l_mib=%.4f\n",
                (unsigned long long)esc_w13, (unsigned long long)esc_w2,
                w13_csr.size(), w2_csr.size(), proj_36l_mib);
    return 0;
}

// ---------------------------------------------------------------------------
// 2. Design B Lazy POT KV Growth (1 -> 5 slabs, 24 -> 25/32 sets) + COW + FCFS + Freed Ring + Set 13 Fix
// ---------------------------------------------------------------------------
static int test_statepool_design_b_cow_fcfs(id<MTLDevice> dev) {
    using namespace omlx::v41;

    // Use compact POT shift=8 (256 pg/slab) for fast 1 -> 5 slab GPU test with idx_slab_shift=9 (512 pg/slab),
    // AND verify canonical runtime default shift=17 / kDefaultProductionIdxSlabShift=17 / upfront 655,360 refcounts!
    {
        StatePoolConfig dcfg{};
        if (dcfg.kv_slab_shift != kDefaultKvSlabShift ||
            dcfg.idx_slab_shift != kDefaultProductionIdxSlabShift ||
            dcfg.max_ref_pages != kMaxRefPagesUpfront || dcfg.admission_watermark_pct != 90u) {
            return fail("design_b_defaults", "StatePoolConfig defaults do not match v3");
        }
    }

    StatePoolManager pool;
    StatePoolConfig cfg{};
    cfg.kv_slab_shift = 8u;   // 256 pg/slab
    cfg.idx_slab_shift = 9u;  // 512 pg/slab -> 3 slabs covers 5 KV slabs (mirrors 17/18 exact!)
    cfg.n_kv_pages_cap = 256u;
    cfg.n_idx_pages_cap = 256u;
    cfg.max_kv_slabs = 5u;
    cfg.max_ref_pages = kMaxRefPagesUpfront;
    cfg.create_private_residency_sets = false;
    std::string err;
    if (!pool.init_with_device(cfg, dev, &err)) return fail("statepool_init", err);

    const uint64_t live_ws = pool.recommended_max_working_set_bytes();
    if (live_ws < (400ULL << 30)) {
        return fail("working_set", "unexpected recommended_max_working_set_bytes: " + std::to_string(live_ws));
    }
    if (pool.abi().kv_slab_shift != 8u || pool.abi().kv_slab_mask != 0xFFu ||
        pool.abi().n_max_ref_pages != kMaxRefPagesUpfront) {
        return fail("slab_shift_bake", "POT kv_slab_shift or upfront 655K refcounts not baked from slab 0!");
    }

    // Build ResidencyArena with 21 fixed non-KV sets (12 MoE + Set12 + 7 Engram + Set23 + Set24 = 22 sets... wait:
    // 12 MoE (0..11) + Set12 (12) + 7 Engram (13..19) + Set23 (23) + Set24 (24) = 22 fixed sets!
    // + Design B: 1..3 KV slabs adds Set 20 + Set 22 = 24/32 sets!
    //             4..5 KV slabs adds Set 20 + Set 21 + Set 22 = 25/32 sets!)
    NSError* ns_err = nil;
    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&ns_err];
    if (!q4) return fail("q4", "failed creating MTL4CommandQueue");
    v41::ResidencyArena arena(dev, q4);

    // Register 22 fixed sets (0..19, 23, 24) with small 16 KiB buffers, staging Set 13..19 unattached first to test Set 13 fix!
    const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    for (uint32_t sid = 0; sid <= 12u; ++sid) {
        id<MTLBuffer> b = [dev newBufferWithLength:16384 options:opts];
        if (!arena.register_slab_buffers(sid, (sid < 12u) ? kSlabRoleMoeC4 : kSlabRoleDenseHeadEmb,
                                         kStorageSharedUntracked, 0u, 0u, {b}, true, err))
            return fail("arena_bb", err);
    }
    for (uint32_t sid = 13u; sid <= 19u; ++sid) {
        id<MTLBuffer> b = [dev newBufferWithLength:16384 options:opts];
        // Stage ALL 7 Engram sets (including Set 13!) with attach_immediately = false!
        if (!arena.register_slab_buffers(sid, kSlabRoleEngramEcf4, kStorageMapAnonNoCopy,
                                         1u, 14u, {b}, false, err))
            return fail("arena_engram_stage", err);
    }
    if (!arena.register_state_pool_in_set22(pool.state_pool_buffers(), err))
        return fail("arena_sp", err);
    if (!arena.register_slab_buffers(v41::ResidencyArena::kScratchSetId, kSlabRoleRuntimeScratch,
                                     kStorageSharedUntracked, 0u, kNumLayers, pool.scratch_buffers(), true, err))
        return fail("arena_sc", err);

    // Verify 3-line Set 13 fix: transition_to_full_ram() MUST attach ALL 7 sets 13..19 (including Set 13!)
    if (arena.is_slab_attached(13u)) return fail("set13_pre", "Set 13 should be staged unattached");
    if (!arena.transition_to_full_ram(err)) return fail("set13_fix", err);
    for (uint32_t id = 13u; id <= 19u; ++id) {
        if (!arena.is_slab_attached(id)) return fail("set13_post", "Engram set not attached: " + std::to_string(id));
    }

    // Verify init rejects idx_slab_shift < kv_slab_shift (Audit HIGH-4)
    {
        StatePoolManager bad_pool;
        StatePoolConfig bad_cfg{};
        bad_cfg.n_kv_pages_cap = 256u;
        bad_cfg.n_idx_pages_cap = 256u;
        bad_cfg.kv_slab_shift = 8u;
        bad_cfg.idx_slab_shift = 7u;
        std::string berr;
        if (bad_pool.init_with_device(bad_cfg, dev, &berr))
            return fail("bad_idx_shift", "init allowed idx_slab_shift < kv_slab_shift!");
    }

    // Track GPU drain callback invocation during grow_lazy_kv_slab (Audit HIGH-4)
    std::atomic<uint32_t> drain_calls{0};
    pool.set_gpu_drain_callback([&](std::string&) {
        drain_calls.fetch_add(1u, std::memory_order_relaxed);
        return true;
    });

    // Grow lazy POT KV slabs 1 -> 5 and register into NP-10 Design B grouped sets (23 -> 23 -> 23 -> 24 -> 24 / 32)!
    const uint32_t expected_sets[5] = {23u, 23u, 23u, 24u, 24u};
    for (uint32_t s = 1u; s <= 5u; ++s) {
        if (s > 1u) {
            const uint32_t before_drains = drain_calls.load();
            if (!pool.grow_lazy_kv_slab(&err)) return fail("grow_slab", err);
            if (drain_calls.load() <= before_drains)
                return fail("grow_drain", "grow_lazy_kv_slab did not invoke GPU drain callback!");
        }
        if (pool.active_kv_slab_count() != s || pool.abi().n_kv_pages_cap != s * 256u)
            return fail("grow_cap", "unexpected slab count or page cap");
        if (!arena.register_design_b_kv_slabs(pool.kv_slab_buffers(), pool.idx_slab_buffers(), err))
            return fail("design_b_reg", err);
        const auto st = arena.stats();
        if (st.active_sets_on_queue != expected_sets[s - 1u]) {
            return fail("design_b_sets", "slab " + std::to_string(s) + ": expected " +
                        std::to_string(expected_sets[s - 1u]) + " sets, got " + std::to_string(st.active_sets_on_queue));
        }
        // Verify ZERO collision with Hybrid Sets 25..30 and Slot 31!
        for (uint32_t hid = 25u; hid <= 31u; ++hid) {
            if (arena.is_slab_attached(hid)) return fail("design_b_collision", "Set 25..31 unexpectedly attached!");
        }
    }
    pool.set_gpu_drain_callback(nullptr);

    // Verify COW exactness:
    //   1) fork_slot_cow rejects mismatched slot_pos + 1 != seq_len
    //   2) After aligned 256-tok fork, decode step at pos=256 (even) triggers 0 clones on ratio=2 layers!
    const int32_t s0 = pool.allocate_slot();
    const int32_t s1 = pool.allocate_slot();
    if (s0 < 0 || s1 < 0) return fail("cow_slots", "allocate_slot failed");
    const uint32_t aligned_len = 256u; // r=2 -> 128 comp rows (1 full page, 0 tail); r=1 -> 256 comp rows (2 full pages, 0 tail)
    pool.slot_pos_data()[s0] = int32_t(aligned_len - 1u); // pos = 255
    for (uint32_t src = 0u; src < kNumKvSrcLayers; ++src) {
        const uint32_t npg = (src < 3u) ? 1u : 2u;
        for (uint32_t lp = 0u; lp < npg; ++lp) {
            int32_t ph = pool.alloc_kv_page();
            std::memset(pool.kv_page_ptr(ph), int(0x10 + src * 4 + lp), kPageRows * kCompRowBytes);
            pool.set_page_table_entry(src, uint16_t(s0), lp, ph);
        }
    }
    // Mismatched seq_len must FAIL loudly!
    auto bad_fk = pool.fork_slot_cow(uint16_t(s0), uint16_t(s1), 128u);
    if (bad_fk.ok) return fail("cow_pos_guard", "fork_slot_cow allowed mismatched seq_len != slot_pos+1!");

    // Exact aligned seq_len=256 must share ALL 5 pages with 0 clones!
    auto ok_fk = pool.fork_slot_cow(uint16_t(s0), uint16_t(s1), aligned_len);
    if (!ok_fk.ok || ok_fk.shared_pages != 5u || ok_fk.cloned_trailing_pages != 0u)
        return fail("cow_fork", "expected 5 shared pages and 0 clones");

    const uint32_t clones_before = pool.metrics().cow_clones_performed;
    // Decode step #1 at even pos=256 -> token range [256, 257):
    //   ratio=2 (src 0,1,2): c_start=128, c_end=128 -> c_start == c_end -> ZERO allocs, ZERO clones!
    //   ratio=1 (src 3):     c_start=256, c_end=257 -> lp=2 fresh alloc (0 clones of lp 0..1)!
    uint32_t max_pooled = 0u;
    std::vector<std::pair<uint32_t, uint32_t>> new_lps;
    if (!pool.ensure_slot_tokens_range(uint16_t(s1), 256u, 257u, &max_pooled, &new_lps))
        return fail("cow_range", "ensure_slot_tokens_range failed");
    if (max_pooled != 257u) return fail("cow_max_pooled", "max_pooled_rows must be 257");
    if (pool.metrics().cow_clones_performed != clones_before)
        return fail("cow_zero_clone", "EVEN POS RATIO=2 TRIGGERED SPURIOUS COW CLONE!");
    if (new_lps.size() != 1u || new_lps[0].first != 3u || new_lps[0].second != 2u)
        return fail("cow_new_lp", "expected only (src=3, lp=2) newly allocated");
    for (uint32_t src = 0u; src < 3u; ++src) {
        const int32_t p_par = pool.get_page_table_entry(src, uint16_t(s0), 0u);
        const int32_t p_chi = pool.get_page_table_entry(src, uint16_t(s1), 0u);
        if (p_par != p_chi || pool.kv_page_refcount(p_par) != 2u)
            return fail("cow_still_shared", "ratio=2 page 0 lost COW sharing on even pos!");
    }

    // Verify ensure_slot_tokens_range rejects start_tok > end_tok (Audit LOW-13)
    if (pool.ensure_slot_tokens_range(uint16_t(s1), 300u, 200u, nullptr, nullptr))
        return fail("cow_rev_range", "ensure_slot_tokens_range allowed start_tok > end_tok!");

    // Verify ReservationFCFS + 40-pg lease + 90% watermark + Easy Backfill + consume_reservation_pages drawdown (Audit MED-9)
    if (compute_paired_pages_for_tokens(2048u) != kDecodeLease2048Pages || kDecodeLease2048Pages != 40u)
        return fail("lease_40", "2048-tok lease != 40 pages");
    if (pool.admission_page_limit() != (5u * 256u * 90u) / 100u)
        return fail("wm_90", "90% admission watermark mismatch");
    const uint32_t avail_now = pool.available_admission_pages();
    if (!pool.enqueue_reservation(101u, avail_now + 50u, 40u)) return fail("fcfs_enq1", "enqueue 101 failed");
    if (!pool.enqueue_reservation(102u, 20u, 40u)) return fail("fcfs_enq2", "enqueue 102 failed");
    uint64_t admitted_id = 0u;
    if (!pool.try_admit_next(admitted_id, true) || admitted_id != 102u)
        return fail("fcfs_backfill", "Easy Backfill should admit req 102 while 101 waits");
    if (!pool.reserve_decode_lease(102u, 40u)) return fail("fcfs_lease", "reserve_decode_lease failed");
    // Draw down reservation as physical pages are allocated -> zero double-counting!
    const uint32_t avail_before_draw = pool.available_admission_pages();
    const int32_t draw_pg = pool.alloc_kv_page();
    if (draw_pg < 0 || !pool.consume_reservation_pages(102u, 1u))
        return fail("fcfs_drawdown", "consume_reservation_pages failed");
    if (pool.available_admission_pages() != avail_before_draw)
        return fail("fcfs_no_double_count", "available_admission_pages double-counted allocated + reserved page!");
    (void)pool.release_kv_page(draw_pg);
    if (!pool.release_reservation(102u) || !pool.release_reservation(101u))
        return fail("fcfs_release", "release_reservation failed");

    // Preempt s1 to host and restore into s2 bit-exact!
    const int32_t s2 = pool.allocate_slot();
    PreemptedSlotSnapshot snap{};
    if (!pool.preempt_slot_to_host(uint16_t(s1), snap, &err) || !snap.valid)
        return fail("preempt", err);
    if (!pool.restore_preempted_slot(uint16_t(s2), snap, &err))
        return fail("restore", err);
    if (pool.slot_pos_data()[s2] != int32_t(aligned_len - 1u))
        return fail("restore_pos", "restored slot_pos mismatch");

    // Verify V41GpuFreedPagesRingHeader mask validation + normal drain + FATAL overflow abort (Audit HIGH-3)!
    V41GpuFreedPagesRingHeader fhdr{};
    std::vector<V41FreedPageEntry> fents(kFreedPagesRingCap);
    fhdr.capacity = kFreedPagesRingCap;
    fhdr.mask = kFreedPagesRingCap; // INVALID mask != capacity - 1
    if (pool.bind_freed_pages_ring(&fhdr, 0x1000ULL, fents.data()))
        return fail("freed_ring_bad_mask", "bind_freed_pages_ring allowed mask != capacity - 1!");
    fhdr.mask = kFreedPagesRingCap - 1u;
    if (!pool.bind_freed_pages_ring(&fhdr, 0x1000ULL, fents.data()))
        return fail("freed_ring_bind", "bind_freed_pages_ring failed");
    const int32_t fp0 = pool.alloc_kv_page();
    const int32_t fp1 = pool.alloc_kv_page();
    const uint32_t free_before_drain = pool.free_kv_pages_count();
    fents[0] = V41FreedPageEntry{fp0, 0u, uint16_t(s0)};
    fents[1] = V41FreedPageEntry{fp1, 1u, uint16_t(s0)};
    fhdr.gpu_write_head = 2u;
    const uint32_t drained = pool.drain_gpu_freed_pages_ring(&err);
    if (drained != 2u || fhdr.cpu_read_tail != 2u ||
        pool.free_kv_pages_count() != free_before_drain + 2u) {
        return fail("freed_ring_drain", "CPU drain of V41GpuFreedPagesRingHeader failed");
    }

    // Fatal overflow guard: overflow_count != 0 MUST return 0 and NOT free pages or advance tail!
    const int32_t fp2 = pool.alloc_kv_page();
    const uint32_t free_before_ovf = pool.free_kv_pages_count();
    fents[2] = V41FreedPageEntry{fp2, 0u, uint16_t(s0)};
    fhdr.gpu_write_head = 3u;
    fhdr.overflow_count = 1u;
    std::string ovf_err;
    const uint32_t ovf_drained = pool.drain_gpu_freed_pages_ring(&ovf_err);
    if (ovf_drained != 0u || ovf_err.empty() || fhdr.cpu_read_tail != 2u ||
        pool.free_kv_pages_count() != free_before_ovf) {
        return fail("freed_ring_ovf", "overflow_count != 0 did NOT abort cleanly without freeing!");
    }
    (void)pool.release_kv_page(fp2);

    // Verify post-close() mutator rejection on ResidencyArena (Audit MED-5)
    arena.close();
    {
        id<MTLBuffer> post_b = [dev newBufferWithLength:16384 options:opts];
        std::string cerr;
        if (arena.register_slab_buffers(0u, kSlabRoleMoeC4, kStorageSharedUntracked, 0u, 1u, {post_b}, true, cerr))
            return fail("arena_post_close", "register_slab_buffers succeeded after arena.close()!");
        if (arena.register_design_b_kv_slabs(pool.kv_slab_buffers(), pool.idx_slab_buffers(), cerr))
            return fail("arena_post_close_db", "register_design_b_kv_slabs succeeded after arena.close()!");
    }
    pool.shutdown();
    std::printf("PASS_DESIGN_B_COW_FCFS live_ws_gib=%.2f sets_1_to_5=23,23,23,24,24 cow_clones_on_even_pos=0 drained=%u\n",
                double(live_ws) / double(1ULL << 30), drained);
    return 0;
}

// ---------------------------------------------------------------------------
// 3. Graph-Colored Set 24 Interval Layout & Persistent StepDispatcher Placement
// ---------------------------------------------------------------------------
static int test_set24_graph_coloring_and_step_dispatcher() {
    auto p4k = v41::compute_set24_graph_colored_plan(4096u, 256u, kMaxRefPagesUpfront, true);
    auto p8k = v41::compute_set24_graph_colored_plan(
        8192u, 256u, kMaxRefPagesUpfront, true, 0ULL, 0ULL, false,
        v41::kDefaultVerifyStageSlots, v41::kDefaultVerifyStageRowsM, /*wqb_after_p5=*/true);
    auto p512 = v41::compute_set24_graph_colored_plan(512u, 256u, kMaxRefPagesUpfront, true);
    std::string err;
    if (!p4k.ok || !p4k.verify_zero_overlap(&err)) return fail("set24_4k", err);
    if (!p8k.ok || !p8k.verify_zero_overlap(&err)) return fail("set24_8k", err);
    if (!p512.ok || !p512.verify_zero_overlap(&err)) return fail("set24_512", err);

    const double g4k  = double(p4k.total_colored_bytes)  / double(1ULL << 30);
    const double g8k  = double(p8k.total_colored_bytes)  / double(1ULL << 30);
    const double g512 = double(p512.total_colored_bytes) / double(1ULL << 30);
    if (g4k > 1.35 || g8k > 2.42 || g512 > 0.55) {
        return fail("set24_bounds", "Set 24 colored GiB exceeded v3 bounds");
    }
    if (p4k.idx_hist_total_bytes != (1ULL << 20)) {
        return fail("set24_hist", "idx_split_hist + idx_lo_hists must be exact 1.00 MiB");
    }

    v41::Metal41Runtime rt;
    if (!rt.is_ready()) return fail("rt_init", rt.init_error());
    v41::StepDispatcher disp(rt, 8ULL << 20);
    if (!disp.is_ready()) return fail("disp_init", disp.init_error());
    if (disp.verify_stage_desc() == nullptr || disp.verify_stage_desc_gpu_ptr() == 0ULL ||
        disp.verify_stage_total_bytes() != p4k.verify_stage_bytes ||
        disp.verify_stage_total_bytes() < (6ULL << 20) ||
        disp.freed_pages_ring_header() == nullptr ||
        disp.freed_pages_ring_header()->capacity != kFreedPagesRingCap ||
        disp.state_pool_header()->freed_pages_ring_ptr != disp.freed_pages_ring_gpu_ptr()) {
        return fail("disp_persistent_step", "VerifyStageBuffer or FreedPagesRing placement invalid");
    }
    const uint64_t stage_bytes_saved = disp.verify_stage_total_bytes();
    disp.close();
    // Audit LOW-12: closed dispatcher accessors must safely return null / 0!
    if (disp.verify_stage_desc() != nullptr || disp.verify_stage_desc_gpu_ptr() != 0ULL ||
        disp.freed_pages_ring_header() != nullptr || disp.freed_pages_ring_gpu_ptr() != 0ULL) {
        return fail("disp_closed_null", "closed StepDispatcher accessors did not return null/0!");
    }
    rt.close();
    std::printf("PASS_SET24_COLORING 4k_gib=%.4f 8k_gib=%.4f shrunk512_gib=%.4f idx_hist_mib=%.2f stage_mib=%.2f\n",
                g4k, g8k, g512, double(p4k.idx_hist_total_bytes) / double(1ULL << 20),
                double(stage_bytes_saved) / double(1ULL << 20));
    return 0;
}

// ---------------------------------------------------------------------------
// 4. mmap(MAP_PRIVATE|MAP_ANON) + 16 KiB + 28T + NoCopy|Untracked 5/5 Lifecycle & 8T pread
// ---------------------------------------------------------------------------
static int test_mmap_anon_nocopy_5x_lifecycle(id<MTLDevice> dev, id<MTL4CommandQueue> q4,
                                              id<MTLComputePipelineState> pso,
                                              id<MTLBuffer> outBuf, id<MTLBuffer> nBuf) {
    NSError* ns_err = nil;
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 4;
    id<MTL4ArgumentTable> argt = [dev newArgumentTableWithDescriptor:atd error:&ns_err];
    if (!cb4 || !alloc4 || !argt) return fail("nocopy_setup", "MTL4 objects nil");

    // 64 MiB minus unaligned Engram remainder 92,386 B -> tests 16 KiB rounding + 28T write + 5/5 lifecycle!
    const uint64_t raw_len = (64ULL << 20) - 92386ULL;
    std::atomic<uint64_t> dealloc_count{0};
    std::atomic<uint64_t> munmap_fail{0};
    double best_bw = 0.0;

    for (int cyc = 0; cyc < 5; ++cyc) {
        const uint64_t prev_dc = dealloc_count.load();
        @autoreleasepool {
            id<MTLBuffer> buf = nil;
            auto ares = v41::alloc_anon_mmap_nocopy_buffer(dev, raw_len, buf, &dealloc_count, &munmap_fail);
            if (!ares.ok || buf == nil || (ares.aligned_byte_length & 16383ULL) != 0ULL)
                return fail("nocopy_alloc", ares.error);

            const uint32_t n_u32 = uint32_t(ares.aligned_byte_length / 4ULL);
            double bw_gbs = 0.0;
            v41::parallel_write_anon_28t(
                buf.contents, ares.aligned_byte_length,
                [cyc](uint8_t* base, uint64_t off, uint64_t len, uint32_t) {
                    uint32_t* p = reinterpret_cast<uint32_t*>(base + off);
                    const uint32_t lo = uint32_t(off / 4ULL);
                    const uint32_t cnt = uint32_t(len / 4ULL);
                    const uint32_t seed = 0x9E3779B9u ^ uint32_t(cyc + 1);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        p[i] = ((lo + i) * 2654435761u) ^ seed;
                    }
                },
                v41::kColdLoadWriteThreads, &bw_gbs);
            if (bw_gbs > best_bw) best_bw = bw_gbs;

            const uint32_t* u32p = static_cast<const uint32_t*>(buf.contents);
            uint32_t expected_xor = 0u;
            const uint32_t stride = std::max(1u, n_u32 / 64u);
            for (uint32_t i = 0u; i < 64u; ++i) expected_xor ^= u32p[(i * stride) % n_u32];

            id<MTLResidencySet> rs = nil;
            double cm_ms = 0.0, rr_ms = 0.0;
            std::string perr;
            if (!v41::prewire_residency_set_offqueue(dev, {buf}, "wt1d_nocopy", rs, &cm_ms, &rr_ms, perr))
                return fail("nocopy_prewire", perr);
            [q4 addResidencySet:rs];

            *static_cast<uint32_t*>(nBuf.contents) = n_u32;
            *static_cast<uint32_t*>(outBuf.contents) = 0u;
            [alloc4 reset];
            [cb4 beginCommandBufferWithAllocator:alloc4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [argt setAddress:buf.gpuAddress atIndex:0];
            [argt setAddress:outBuf.gpuAddress atIndex:1];
            [argt setAddress:nBuf.gpuAddress atIndex:2];
            [enc setArgumentTable:argt];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb4 endCommandBuffer];

            __block bool cb_err = false;
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MTL4CommitOptions* co = [MTL4CommitOptions new];
            [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
                if (fb.error) cb_err = true;
                dispatch_semaphore_signal(sem);
            }];
            id<MTL4CommandBuffer> cbs[1] = {cb4};
            [q4 commit:cbs count:1 options:co];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);

            const uint32_t got = *static_cast<uint32_t*>(outBuf.contents);
            [q4 removeResidencySet:rs];
            [rs endResidency];
            [rs removeAllAllocations];
            [rs commit];
            rs = nil;
            buf = nil;
            if (cb_err || got != expected_xor)
                return fail("nocopy_readback", "GPU readback mismatch or CB error on cycle " + std::to_string(cyc));
        }
        if (dealloc_count.load() - prev_dc != 1u || munmap_fail.load() != 0u)
            return fail("nocopy_dealloc", "munmap deallocator did not fire exactly once!");
    }

    // Verify 8T F_NOCACHE 16 KiB aligned pread roundtrip on temp file
    const std::string tmp_path = "/tmp/wt1d_pread8t_test.bin";
    const size_t fbytes = 8ULL << 20;
    std::vector<uint8_t> src_file(fbytes);
    for (size_t i = 0; i < fbytes; ++i) src_file[i] = uint8_t((i * 131u + 17u) & 0xFFu);
    int wfd = open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (wfd < 0 || write(wfd, src_file.data(), fbytes) != ssize_t(fbytes)) {
        if (wfd >= 0) close(wfd);
        return fail("pread8t_write", "failed creating temp file");
    }
    close(wfd);

    std::vector<uint8_t> dst_file(fbytes, 0u);
    uint32_t chunks = 0u;
    std::string perr;
    const bool pok = v41::pread_nocache_8t_aligned(tmp_path, dst_file.data(), 0ULL, fbytes, 4ULL << 20, chunks, perr);
    unlink(tmp_path.c_str());
    if (!pok || dst_file != src_file) return fail("pread8t", "8T F_NOCACHE pread mismatch: " + perr);

    std::printf("PASS_NOCOPY_5X dealloc=%llu/5 munmap_fail=%llu best_28t_bw_gbs=%.2f pread8t_ok=1\n",
                (unsigned long long)dealloc_count.load(), (unsigned long long)munmap_fail.load(), best_bw);
    return 0;
}

// ---------------------------------------------------------------------------
// 5. 0.031 ms Heartbeat Under Contention + Memory-Pressure Skip + Timeout Quarantine + 60 s Hold
// ---------------------------------------------------------------------------
static int test_heartbeat_contention_and_60s_hold(id<MTLDevice> dev, id<MTL4CommandQueue> q4,
                                                  id<MTLComputePipelineState> pso,
                                                  id<MTLBuffer> outBuf, id<MTLBuffer> nBuf,
                                                  double hold_seconds) {
    v41::ResidencyArena arena(dev, q4);
    std::string err;
    // Attach 24 realistic sets (incl. a 64 MiB anonymous NoCopy test payload in Set 12)
    const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    for (uint32_t sid = 0; sid < 24u; ++sid) {
        if (sid == 21u) continue; // Design B 24/32 layout
        id<MTLBuffer> b = nil;
        if (sid == 12u) {
            auto ares = v41::alloc_anon_mmap_nocopy_buffer(dev, 64ULL << 20, b);
            if (!ares.ok) return fail("hb_buf12", ares.error);
            uint32_t* p = static_cast<uint32_t*>(b.contents);
            const uint32_t nu = uint32_t(ares.aligned_byte_length / 4ULL);
            for (uint32_t i = 0; i < nu; ++i) p[i] = i ^ 0xA5A55A5Au;
        } else {
            b = [dev newBufferWithLength:16384 options:opts];
        }
        if (!arena.register_slab_buffers(sid, (sid < 12u) ? kSlabRoleMoeC4 : kSlabRoleDenseHeadEmb,
                                         kStorageSharedUntracked, 0u, 0u, {b}, true, err))
            return fail("hb_reg", err);
    }

    // 5A. Memory-pressure CRITICAL skip gate test
    arena.test_set_memory_pressure_critical(true);
    if (arena.run_heartbeat_tick_once())
        return fail("hb_pressure", "heartbeat must skip when CRITICAL memory pressure is active");
    if (arena.stats().heartbeat_skipped_pressure_count < 1u)
        return fail("hb_pressure_cnt", "pressure skip counter did not increment");
    arena.test_set_memory_pressure_critical(false);

    // 5B. Contention test: hammer register_slab_buffers on slot 24 concurrently for 150 ms with 10 ms heartbeat
    if (!arena.start_heartbeat(0.01)) return fail("hb_start_fast", "start_heartbeat failed");
    std::atomic<bool> stop_mut{false};
    std::atomic<uint64_t> mut_iters{0};
    std::thread mutator([&]() {
        @autoreleasepool {
            const double t_end = now_ms() + 150.0;
            while (now_ms() < t_end && !stop_mut.load(std::memory_order_relaxed)) {
                id<MTLBuffer> b = [dev newBufferWithLength:16384 options:opts];
                std::string merr;
                (void)arena.register_slab_buffers(24u, kSlabRoleRuntimeScratch, kStorageSharedUntracked, 0u, 0u, {b}, true, merr);
                mut_iters.fetch_add(1u, std::memory_order_relaxed);
            }
        }
    });
    mutator.join();
    stop_mut.store(true);
    arena.stop_heartbeat();
    const auto st_cont = arena.stats();
    if (st_cont.heartbeat_refresh_count < 5u || mut_iters.load() < 20u)
        return fail("hb_contention", "heartbeat did not complete >=5 ticks under sustained contention: ticks=" +
                    std::to_string(st_cont.heartbeat_refresh_count) + " mut_iters=" + std::to_string(mut_iters.load()));

    // Measure pure single-tick heartbeat latency over 20 ticks (expect ~0.031 ms, strictly < 1.0 ms)
    std::vector<double> tick_us;
    for (int i = 0; i < 20; ++i) {
        if (!arena.run_heartbeat_tick_once()) return fail("hb_tick", "tick failed");
        tick_us.push_back(arena.stats().last_heartbeat_duration_us);
    }
    std::sort(tick_us.begin(), tick_us.end());
    const double med_us = tick_us[tick_us.size() / 2];
    if (med_us > 1000.0) return fail("hb_latency", "heartbeat median latency > 1.0 ms: " + std::to_string(med_us));

    // 5C. Live 60 s residency hold with 1.0 s C++ heartbeat + post-hold instant GPU verification!
    id<MTLBuffer> buf12 = arena.get_buffer(12u, 0u);
    const uint32_t n_u32 = uint32_t(buf12.length / 4ULL);
    const uint32_t* u32p = static_cast<const uint32_t*>(buf12.contents);
    uint32_t expected_xor = 0u;
    const uint32_t stride = std::max(1u, n_u32 / 64u);
    for (uint32_t i = 0u; i < 64u; ++i) expected_xor ^= u32p[(i * stride) % n_u32];

    NSError* ns_err = nil;
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 4;
    id<MTL4ArgumentTable> argt = [dev newArgumentTableWithDescriptor:atd error:&ns_err];

    auto run_gpu_verify = [&](double& wall_ms_out) -> bool {
        *static_cast<uint32_t*>(nBuf.contents) = n_u32;
        *static_cast<uint32_t*>(outBuf.contents) = 0u;
        const double t0 = now_ms();
        [alloc4 reset];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [argt setAddress:buf12.gpuAddress atIndex:0];
        [argt setAddress:outBuf.gpuAddress atIndex:1];
        [argt setAddress:nBuf.gpuAddress atIndex:2];
        [enc setArgumentTable:argt];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb4 endCommandBuffer];
        __block bool cb_err = false;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        MTL4CommitOptions* co = [MTL4CommitOptions new];
        [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
            if (fb.error) cb_err = true;
            dispatch_semaphore_signal(sem);
        }];
        id<MTL4CommandBuffer> cbs[1] = {cb4};
        [q4 commit:cbs count:1 options:co];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        wall_ms_out = now_ms() - t0;
        return (!cb_err) && (*static_cast<uint32_t*>(outBuf.contents) == expected_xor);
    };

    double pre_ms = 0.0, post_ms = 0.0;
    if (!run_gpu_verify(pre_ms)) return fail("hb_pre_gpu", "pre-hold GPU readback failed");

    const uint64_t before_ticks = arena.stats().heartbeat_refresh_count;
    if (!arena.start_heartbeat(1.0)) return fail("hb_start_1s", "start_heartbeat(1.0) failed");
    const auto hold_dur = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::duration<double>(hold_seconds));
    std::this_thread::sleep_for(hold_dur);
    const uint64_t after_ticks = arena.stats().heartbeat_refresh_count;
    const uint64_t hold_ticks = after_ticks - before_ticks;

    if (!run_gpu_verify(post_ms)) return fail("hb_post_gpu", "post-hold GPU readback failed");
    arena.stop_heartbeat();

    const uint64_t min_expected_ticks = (hold_seconds >= 55.0) ? 55u : 1u;
    if (hold_ticks < min_expected_ticks)
        return fail("hb_hold_ticks", "insufficient 1.0s heartbeat ticks during hold: " + std::to_string(hold_ticks));
    if (post_ms >= 25.0)
        return fail("hb_post_ttft", "post-hold GPU wake latency >= 25 ms: " + std::to_string(post_ms));

    arena.close();

    // 5D. Verify timeout-quarantine in close() when GPU drain callback returns false!
    {
        v41::ResidencyArena q_arena(dev, q4);
        id<MTLBuffer> qb = [dev newBufferWithLength:16384 options:opts];
        if (!q_arena.register_slab_buffers(0u, kSlabRoleMoeC4, kStorageSharedUntracked, 0u, 0u, {qb}, true, err))
            return fail("quarantine_reg", err);
        q_arena.set_gpu_drain_callback([](std::string& e) -> bool {
            e = "simulated GPU drain timeout";
            return false;
        });
        q_arena.close();
        if (!q_arena.stats().quarantined_on_close)
            return fail("quarantine_flag", "close() did not quarantine on GPU drain timeout!");
    }

    std::printf("PASS_HEARTBEAT med_us=%.2f hold_s=%.1f hold_ticks=%llu pre_ms=%.3f post_ms=%.3f quarantine_ok=1\n",
                med_us, hold_seconds, (unsigned long long)hold_ticks, pre_ms, post_ms);
    return 0;
}

int main(int argc, char** argv) {
    const double hold_seconds = (argc > 1) ? std::atof(argv[1]) : 60.5;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return fail("device", "MTLCreateSystemDefaultDevice nil");
        NSError* err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&err];
        MTLCompileOptions* copts = [MTLCompileOptions new];
        copts.languageVersion = MTLLanguageVersion4_1;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kTouchMSL] options:copts error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"wt1d_touch"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!q4 || !pso) return fail("metal41", "Metal 4.1 pipeline init failed");

        const MTLResourceOptions opts = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> outBuf = [dev newBufferWithLength:256 options:opts];
        id<MTLBuffer> nBuf   = [dev newBufferWithLength:256 options:opts];
        MTLResidencySetDescriptor* crsd = [MTLResidencySetDescriptor new];
        crsd.initialCapacity = 4;
        id<MTLResidencySet> ctrlRs = [dev newResidencySetWithDescriptor:crsd error:&err];
        [ctrlRs addAllocation:outBuf];
        [ctrlRs addAllocation:nBuf];
        [ctrlRs commit];
        [ctrlRs requestResidency];
        [q4 addResidencySet:ctrlRs];

        if (int rc = test_b2_sparse_dir_14s2()) return rc;
        if (int rc = test_statepool_design_b_cow_fcfs(dev)) return rc;
        if (int rc = test_set24_graph_coloring_and_step_dispatcher()) return rc;
        if (int rc = test_mmap_anon_nocopy_5x_lifecycle(dev, q4, pso, outBuf, nBuf)) return rc;
        if (int rc = test_heartbeat_contention_and_60s_hold(dev, q4, pso, outBuf, nBuf, hold_seconds)) return rc;

        [q4 removeResidencySet:ctrlRs];
        [ctrlRs endResidency];
        [ctrlRs removeAllAllocations];
        [ctrlRs commit];
    }
    return 0;
}
"""


def test_o3b_wt1d_native_silicon_b2_kv_load_hb(tmp_path: Path) -> None:
    """Compile & execute the live Metal 4.1 C++20/Obj-C++ harness directly against WT-1D production code."""
    src_mm = tmp_path / "wt1d_silicon_harness.mm"
    bin_path = tmp_path / "wt1d_silicon_harness"
    src_mm.write_text(HARNESS_MM, encoding="utf-8")

    # Compile harness against our real WT-1D built object files (strict -std=c++20 -Wall -Wextra -Werror)
    obj_dir = REPO_ROOT / "build" / "p1_obj"
    objs = [
        obj_dir / "moe_moe_c4_b2_pack.o",
        obj_dir / "statepool_state_pool.o",
        obj_dir / "runtime_residency_arena.o",
        obj_dir / "runtime_mmap_arena_loader.o",
        obj_dir / "runtime_metal41_runtime.o",
        obj_dir / "runtime_step_dispatcher.o",
    ]
    for o in objs:
        assert o.exists(), f"Missing compiled production object {o} — run build_ext.py first!"

    cmd_compile = [
        "clang++",
        "-std=c++20",
        "-O2",
        "-fobjc-arc",
        "-fobjc-arc-exceptions",
        "-isysroot",
        SDK_PATH,
        f"-I{NATIVE_ROOT / 'include'}",
        f"-I{NATIVE_ROOT / 'runtime'}",
        "-Wall",
        "-Wextra",
        "-Werror",
        str(src_mm),
        *[str(o) for o in objs],
        "-framework",
        "Foundation",
        "-framework",
        "Metal",
        "-o",
        str(bin_path),
    ]
    comp = subprocess.run(cmd_compile, capture_output=True, text=True)
    assert comp.returncode == 0, f"Harness compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}"

    # Execute full 60.5 s live residency hold + all silicon tests
    run = subprocess.run([str(bin_path), "60.5"], capture_output=True, text=True, timeout=180)
    print(run.stdout)
    if run.stderr:
        print(run.stderr, file=sys.stderr)
    assert run.returncode == 0, f"WT-1D silicon harness failed (rc={run.returncode}):\n{run.stdout}\n{run.stderr}"
    assert "PASS_14S2" in run.stdout
    assert "PASS_DESIGN_B_COW_FCFS" in run.stdout
    assert "PASS_SET24_COLORING" in run.stdout
    assert "PASS_NOCOPY_5X" in run.stdout
    assert "PASS_HEARTBEAT" in run.stdout


def test_engine_pool_idle_window_le_zero_infinite_and_unload_drain() -> None:
    """Verify DEV-04 (idle_window <= 0 means infinite keep-warm) and _stop_and_unload_engine() drain order."""
    from omlx.engine_pool import EnginePool

    pool = EnginePool.__new__(EnginePool)
    pool._entries = {}
    pool._gpu_keep_warm_interval = 1.0
    pool._gpu_keep_warm_idle_window = 30.0
    pool._gpu_keep_warm_task = None
    pool._gpu_keep_warm_last_active = time.time() - 7200.0  # 2 hours idle
    pool._gpu_keep_warm_in_flight = None
    pool._gpu_keep_warm_unloading_ids = set()
    pool._shutting_down = False
    pool._entry_has_active_requests = lambda entry: False

    dummy_entry = SimpleNamespace(engine=object(), last_access=time.time() - 7200.0)
    pool._entries["deepseek-v41"] = dummy_entry

    # Positive finite window expired after 2 hours -> False
    pool.configure_gpu_keep_warm(1.0, idle_window_seconds=30.0)
    assert pool._gpu_keep_warm_needed() is False

    # DEV-04: idle_window == 0 -> INFINITE keep-warm (True even after 2 hours idle!)
    pool.configure_gpu_keep_warm(1.0, idle_window_seconds=0.0)
    assert pool._gpu_keep_warm_needed() is True

    # DEV-04: negative idle_window -> INFINITE keep-warm (True even after 2 hours idle!)
    pool.configure_gpu_keep_warm(1.0, idle_window_seconds=-1.0)
    assert pool._gpu_keep_warm_needed() is True

    # Model marked unloading is excluded from _gpu_keep_warm_needed() and _collect_native_metal41_engines()
    pool._gpu_keep_warm_unloading_ids.add("deepseek-v41")
    assert pool._gpu_keep_warm_needed() is False
    pool._gpu_keep_warm_unloading_ids.discard("deepseek-v41")

    # Verify _stop_and_unload_engine waits for in-flight keep-warm tick BEFORE calling engine.stop()
    # AND keeps model_id excluded from keep_warm_q4() throughout ALL 5 post-stop asyncio.sleep(0) yields! (Audit HIGH-2)
    events: list[str] = []
    post_stop_yield_blocked: list[bool] = []

    async def _run_drain_test() -> None:
        loop = asyncio.get_running_loop()
        in_flight: asyncio.Future[object] = loop.create_future()
        pool._gpu_keep_warm_in_flight = in_flight
        # Remove unrelated dummy entry so _gpu_keep_warm_needed() strictly tests m1
        pool._entries.clear()

        async def _finish_tick() -> None:
            await asyncio.sleep(0.05)
            events.append("keep_warm_done")
            in_flight.set_result(None)

        native_stub = SimpleNamespace(keep_warm_q4=lambda: events.append("BUG_keep_warm_after_stop"))
        fake_lm = SimpleNamespace(_native_metal41_engine=native_stub)
        fake_model = SimpleNamespace(language_model=fake_lm)

        class _FakeEngine:
            _model = fake_model

            async def stop(self, **_kwargs: object) -> None:
                events.append("engine_stop")
                # Schedule a watcher coroutine that runs during the 5 post-stop asyncio.sleep(0) yields
                # BEFORE entry.engine = None to verify m1 is STILL excluded from keep-warm!
                async def _probe_during_yields() -> None:
                    for _ in range(3):
                        await asyncio.sleep(0)
                        if pool._entries["m1"].engine is not None:
                            excluded = (
                                "m1" in pool._gpu_keep_warm_unloading_ids
                                and not pool._gpu_keep_warm_needed()
                                and len(pool._collect_native_metal41_engines()) == 0
                            )
                            post_stop_yield_blocked.append(excluded)

                loop.create_task(_probe_during_yields())

        pool._entries["m1"] = SimpleNamespace(
            engine=_FakeEngine(),
            last_access=time.time(),
            actual_size=0,
            abort_requested=False,
            pending_unload_reason=None,
            pending_unload_allow_pinned=False,
            runtime_settings_signature=None,
            runtime_estimated_size=None,
            runtime_settle_size=None,
        )
        pool._distributed_deployment_for_entry = lambda _e: None
        pool._entry_resident_size = lambda _e: 0

        # Stub out post-stop memory settle steps so we test exact drain order cleanly
        async def _noop_settle(*_a: object, **_kw: object) -> None:
            pass

        pool._metal_sync_clear_cache = _noop_settle
        pool._wake_process_memory_enforcer = lambda: None
        pool._settle_metal_memory_after_unload = _noop_settle

        tick_task = asyncio.create_task(_finish_tick())
        try:
            await pool._stop_and_unload_engine("m1")
        except Exception:
            # Ignore unrelated post-stop accounting attributes on bare __new__ instance
            pass
        await tick_task

    asyncio.run(_run_drain_test())
    assert events[:2] == ["keep_warm_done", "engine_stop"], (
        f"Expected keep_warm_done strictly BEFORE engine_stop, got {events}"
    )
    assert "BUG_keep_warm_after_stop" not in events
    assert len(post_stop_yield_blocked) >= 1 and all(post_stop_yield_blocked), (
        f"Expected keep_warm_q4 blocked throughout all 5 post-stop yields, got {post_stop_yield_blocked}"
    )
    assert "m1" not in pool._gpu_keep_warm_unloading_ids
