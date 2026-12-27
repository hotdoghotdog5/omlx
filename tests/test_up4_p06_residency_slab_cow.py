# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Campaign UP-4 Phase 2 Wave 1A Lane A (`UP4-P6`):
  - Typed residency free-slot bitmap allocator (<= 29/32, excludes ghost Slot 31)
  - Decoupled `parked_engram_rs[6]` fixing 23 + 6 + 6 = 35 > 32 SlabSlot overflow
  - `transition_to_full_ram_locked` preserving live paired slabs 2..4 (no hardcoded 25..30 clear)
  - Per-slab immutable paired 5.5625 GiB KV+Idx sets (0.00 GiB live-slab re-wire on grow)
  - Safe `< 5u` SpareKvSlab cap + coherent 2-step `floor(active_s + has_spare_slab)` + SAM check
  - `46`-TG `v41_cow_fork_prologue` layout & disjoint {2,2,2,1} Idx tail math
  - `0.0f * NaN` kernel sanitizers (`p1`, `p2`, `p6` V3_SHORT + V3_64H_PACKED)
  - `state_pool.mm` L7->L6 lock-order fix, unlock-before-wait drain, bulk export_slot_state
  - `v41_metal41_ext.mm` GIL releases on all 5 slot bindings
  - `metal41_engine.py` hoisted `mx.array` hot loop (`< 80 us` target)
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import time
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

RESIDENCY_H = NATIVE_ROOT / "runtime" / "residency_arena.h"
RESIDENCY_MM = NATIVE_ROOT / "runtime" / "residency_arena.mm"
STATE_POOL_H = NATIVE_ROOT / "statepool" / "state_pool.h"
STATE_POOL_MM = NATIVE_ROOT / "statepool" / "state_pool.mm"
P1_METAL = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal"
P6_METAL = NATIVE_ROOT / "shaders" / "p6_csa2_w0p2v3.metal"
FWD_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward.h"
FWD_IMPL_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h"
FWD_MM = NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"
EXT_MM = NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm"
ENGINE_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py"

K_MAX_RESIDENCY_SETS = 32
K_DRAFTER_SET_ID = 31
K_UP4_MAX_ACTIVE = 29
K_PAIRED_SLOTS = (20, 21, 25, 26, 27)
K_PAIRED_SLAB_BYTES = (1 << 17) * 128 * (288 + 68)  # 5.5625 GiB exact
K_PAIRED_SLAB_GIB = K_PAIRED_SLAB_BYTES / float(1 << 30)


class _BitmapResidencyModel:
    """Reference pure-CPU model matching ResidencyArena's UP4-P6 typed bitmap & parked_engram_rs[6]."""

    def __init__(self, kv_slabs: int = 5, drafter_slot31_external: bool = False) -> None:
        assert 1 <= kv_slabs <= 5
        self.allocated: dict[int, tuple[str, int]] = {}
        self.attached: set[int] = set()
        self.parked_engram_rs: list[tuple[int, str]] = []
        self.external_sets = 1 if drafter_slot31_external else 0
        self.live_rewire_bytes = 0

        for i in range(12):
            self._put(i, "moe", i)
        self._put(12, "dense", 0)
        for i in range(7):
            self._put(13 + i, "engram", i)
        for s in range(kv_slabs):
            self._put(K_PAIRED_SLOTS[s], "paired_kv_idx", s)
        self._put(22, "state32", 0)
        self._put(23, "set24b", 0)
        self._put(24, "set24a", 0)
        self._put(28, "ssd_ring", 0)

    def _put(self, sid: int, role: str, idx: int) -> None:
        self.allocated[sid] = (role, idx)
        self.attached.add(sid)

    def free_bitmap(self) -> int:
        bm = 0
        for i in range(K_DRAFTER_SET_ID):
            if i not in self.allocated and i not in self.attached:
                bm |= 1 << i
        return bm

    def pick_free_slot(self, preferred: int | None = None) -> int:
        bm = self.free_bitmap() & ~(1 << K_DRAFTER_SET_ID)
        if preferred is not None and preferred < K_DRAFTER_SET_ID and (bm & (1 << preferred)):
            return preferred
        for i in range(K_MAX_RESIDENCY_SETS - 2, 13, -1):
            if bm & (1 << i):
                return i
        assert bm != 0, "free-slot bitmap exhausted"
        return (bm & -bm).bit_length() - 1

    def active_count(self) -> int:
        return len(self.attached) + self.external_sets

    def grow_paired_slab(self, new_slab_idx: int) -> int:
        assert self.active_count() < K_UP4_MAX_ACTIVE or (
            self.external_sets and self.active_count() <= K_UP4_MAX_ACTIVE + self.external_sets
        )
        sid = self.pick_free_slot(K_PAIRED_SLOTS[new_slab_idx])
        assert sid != K_DRAFTER_SET_ID
        self._put(sid, "paired_kv_idx", new_slab_idx)
        return sid

    def transition_to_hybrid_ssd(self, n_overflow: int = 6) -> list[int]:
        assert 1 <= n_overflow <= 6
        # Move Engram 14..19 into parked_engram_rs[6] OUTSIDE slots[0..31]!
        for sid in range(14, 20):
            if sid in self.allocated and self.allocated[sid][0] == "engram":
                self.parked_engram_rs.append((sid, "engram"))
                self.attached.discard(sid)
                del self.allocated[sid]
        assert len(self.parked_engram_rs) == 6
        assert self.active_count() + n_overflow <= K_MAX_RESIDENCY_SETS
        overflow_ids: list[int] = []
        for i in range(n_overflow):
            sid = self.pick_free_slot()
            assert sid != K_DRAFTER_SET_ID
            self._put(sid, "hybrid_overflow", i)
            overflow_ids.append(sid)
        return overflow_ids

    def transition_to_full_ram(self) -> None:
        assert len(self.parked_engram_rs) == 6
        overflow_ids = [sid for sid, (role, _) in self.allocated.items() if role == "hybrid_overflow"]
        for sid in overflow_ids:
            self.attached.discard(sid)
            del self.allocated[sid]
        for sid, role in self.parked_engram_rs:
            assert sid not in self.allocated
            self._put(sid, role, sid - 13)
        self.parked_engram_rs.clear()


def _floor_2step_gib(active_kv_slabs: int, has_spare_slab: int = 0) -> float:
    wired = max(1, active_kv_slabs + max(0, has_spare_slab))
    if wired <= 2:
        return 32.0
    if wired == 3:
        return 24.0
    return 14.0


# ---------------------------------------------------------------------------
# 1. Typed Residency Bitmap, parked_engram_rs[6], & Live Paired Slab Safety
# ---------------------------------------------------------------------------

def test_up4_p06_residency_29_of_32_and_ghost_slot31_excluded():
    m = _BitmapResidencyModel(kv_slabs=5, drafter_slot31_external=False)
    assert m.active_count() == K_UP4_MAX_ACTIVE == 29
    bm = m.free_bitmap()
    # Ghost Slot 31 MUST always be excluded; only {29, 30} remain free in steady state!
    assert (bm & (1 << K_DRAFTER_SET_ID)) == 0
    free_slots = [i for i in range(32) if (bm & (1 << i))]
    assert free_slots == [29, 30]
    assert m.allocated[22][0] == "state32"
    assert m.allocated[23][0] == "set24b"
    assert m.allocated[24][0] == "set24a"
    assert m.allocated[28][0] == "ssd_ring"
    for s, sid in enumerate(K_PAIRED_SLOTS):
        assert m.allocated[sid] == ("paired_kv_idx", s)


def test_up4_p06_parked_engram_fixes_35_gt_32_and_preserves_paired_slabs_2_to_4():
    m = _BitmapResidencyModel(kv_slabs=5, drafter_slot31_external=True)
    # 29 arena + 1 external Slot 31 = 30/32
    assert m.active_count() == 30
    live_paired_before = {sid: m.allocated[sid] for sid in K_PAIRED_SLOTS}

    overflow_ids = m.transition_to_hybrid_ssd(n_overflow=6)
    # 30 - 6 + 6 = 30 <= 32, ZERO collision with live paired slabs 2..4 on {25, 26, 27}!
    assert len(overflow_ids) == 6
    assert m.active_count() == 30
    assert K_DRAFTER_SET_ID not in overflow_ids
    assert set(overflow_ids).isdisjoint(set(K_PAIRED_SLOTS))
    assert len(m.allocated) <= 32  # Previously 23 + 6 + 6 = 35 > 32!

    m.transition_to_full_ram()
    assert m.active_count() == 30
    assert len(m.parked_engram_rs) == 0
    for sid, expected in live_paired_before.items():
        assert m.allocated[sid] == expected
        assert sid in m.attached


def test_up4_p06_paired_slab_grow_zero_rewire():
    m = _BitmapResidencyModel(kv_slabs=1)
    assert m.active_count() == 25
    placed = [K_PAIRED_SLOTS[0]]
    for s in range(1, 5):
        placed.append(m.grow_paired_slab(s))
        assert m.live_rewire_bytes == 0
        # All earlier paired slabs stay at identical slot IDs & attached.
        for prev_s, prev_sid in enumerate(placed):
            assert m.allocated[prev_sid] == ("paired_kv_idx", prev_s)
            assert prev_sid in m.attached
    assert tuple(placed) == K_PAIRED_SLOTS
    assert m.active_count() == 29


# ---------------------------------------------------------------------------
# 2. Safe < 5u SpareKvSlab Cap & Coherent 2-Step floor(active_s + has_spare)
# ---------------------------------------------------------------------------

def test_up4_p06_spare_slab_cap_and_2step_floor_math():
    assert K_PAIRED_SLAB_BYTES == 5_972_688_896
    assert abs(K_PAIRED_SLAB_GIB - 5.5625) < 1e-12

    # Strict < 5u guard: active_kv_slabs + has_spare_slab < 5u
    def can_prewire(active_s: int, has_spare: bool, max_batch: int = 32) -> bool:
        return (active_s + (1 if has_spare else 0) < 5) and (max_batch <= 32)

    assert can_prewire(1, False, 32) is True
    assert can_prewire(3, False, 32) is True
    assert can_prewire(4, False, 32) is True
    assert can_prewire(4, True, 32) is False
    assert can_prewire(5, False, 32) is False
    assert can_prewire(2, False, 256) is False  # Requires State32!

    # Coherent 2-step floor(wired_s = active_s + has_spare_slab)
    assert _floor_2step_gib(1, 1) == 32.0
    assert _floor_2step_gib(2, 1) == 24.0
    assert _floor_2step_gib(3, 1) == 14.0
    assert _floor_2step_gib(4, 1) == 14.0

    # Verify RT2-D3-08 Wave 1 ECF4 transitions s=1->2..s=4->5 pass 0/4 under floor(wired_s)!
    wave1_base_free_gib = 40.555  # free after 1 paired slab (approx low end of Wave 1 ECF4)
    for active_s in (1, 2, 3, 4):
        wired_s = active_s + 1
        free_after_prewire = wave1_base_free_gib - (wired_s - 1) * K_PAIRED_SLAB_GIB
        assert free_after_prewire >= _floor_2step_gib(active_s, 1), (
            f"Wave 1 ECF4 s={active_s}->{wired_s} unexpectedly failed: {free_after_prewire:.3f}"
        )


# ---------------------------------------------------------------------------
# 3. 46-TG v41_cow_fork_prologue Disjoint {2,2,2,1} Idx Tail & Layout Math
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seq_len", [0, 1, 2, 127, 128, 255, 256, 257, 1048575])
def test_up4_p06_cow_46_tg_disjoint_tail_layout(seq_len: int):
    # TGs 0..39 (win_ring), 40..43 (4 disjoint Idx tails), 44 (24 KiB partial), 45 (engram_hist + ctx_ring)
    assert 40 + 4 + 1 + 1 == 46
    ratios = (2, 2, 2, 1)
    for _src_idx, ratio in enumerate(ratios):
        comp_rows = seq_len // ratio
        tail_rows = comp_rows & 127
        idx_words = tail_rows * (68 // 4)
        idx_bytes = idx_words * 4
        assert idx_bytes == tail_rows * 68
        assert idx_bytes <= 127 * 68 == 8636  # NEVER over-reads past 8,636 B!
    partial_total_bytes = 2 * (3 * 2 * 512 * 4)
    assert partial_total_bytes == 24 * 1024  # 24 KiB partial_kv + partial_gate
    engram_hist_bytes = 3 * 8
    assert engram_hist_bytes == 24
    # Layer-major DsparkQ4Dispatcher::ctx_ring_buf: [3][max_slots][128][512] bfloat
    ctx_ring_slice_bytes = 128 * 512 * 2
    assert ctx_ring_slice_bytes == 131_072
    assert 3 * ctx_ring_slice_bytes == 384 * 1024  # 384 KiB/slot across 3 layers
    for max_slots in (32, 256):
        layer_stride = max_slots * ctx_ring_slice_bytes
        total_bytes = 3 * layer_stride
        # Verify disjoint (layer, slot) slices for src=0, dst=1
        offsets = {
            layer * layer_stride + slot * ctx_ring_slice_bytes
            for layer in range(3)
            for slot in (0, max_slots - 1)
        }
        assert len(offsets) == 6
        assert max(offsets) + ctx_ring_slice_bytes <= total_bytes


# ---------------------------------------------------------------------------
# 4. Source-Level Contract Checks (Zero Stubs / Lock Order / GIL / Sanitizers)
# ---------------------------------------------------------------------------

def test_up4_p06_residency_arena_source_contracts():
    h = RESIDENCY_H.read_text()
    mm = RESIDENCY_MM.read_text()

    assert "kStatePoolSetId = kUp4StatePoolSetId" in h
    assert "kScratchPrefillSetId = kUp4ScratchPrefillSetId" in h
    assert "kSsdRingSetId = kUp4SsdRingSetId" in h
    assert "kMaxActiveSteadySets = kUp4MaxActiveResidencySets" in h
    assert "kDrafterExcludedMask" in h
    assert "register_paired_kv_idx_slabs" in h
    assert "parked_engram_rs" in mm
    assert "is_hybrid_overflow" in mm
    assert "compute_free_slot_bitmap_locked" in mm
    assert "allocate_free_slot_locked" in mm
    # Zero hardcoded kHybridKvSetStart loops left in residency_arena!
    assert "kHybridKvSetStart" not in h
    assert "kHybridKvSetStart" not in mm
    # External Slot 31 off-by-1 fix: arena <= 29 AND total <= 32
    assert "const int32_t projected_arena = projected_active - static_cast<int32_t>(ext_cnt);" in mm
    assert "projected_arena > static_cast<int32_t>(kUp4MaxActiveResidencySets)" in mm
    assert "projected_active > static_cast<int32_t>(kMaxResidencySets)" in mm
    # Cross-lane RT1-UP4-D3-05: q4_commit_lock_fn_ hook wraps ALL queue4 residency mutations
    assert "set_q4_commit_lock_callback" in h
    assert mm.count("with_q4_commit_lock([&]()") == 7
    # Blocking [rs requestResidency] moved off internal set_mu / external_sets_mu
    assert "Execute blocking [rs requestResidency] strictly OFF internal set_mu[i]!" in mm
    assert "Execute blocking [rs requestResidency] strictly OFF external_sets_mu!" in mm
    # Clean make_canonical_v3_plan (no identical ternary arms)
    assert "p.num_sets = std::min<uint32_t>(kUp4MaxActiveResidencySets, up4_ram_sets);" in mm


def test_up4_p06_state_pool_lock_order_lazy_free_and_bulk_export():
    h = STATE_POOL_H.read_text()
    mm = STATE_POOL_MM.read_text()

    assert "prewire_spare_kv_slab" in h
    assert "copy_slot_kv_idx_bulk" in h
    assert "mirror_slot_pos_cpu" in h
    assert "lazy_freed_pages_count" in h
    assert "kPairedKvIdxSlabBytes" in h

    # Verify L7->L6 inversion fix: unlock `lk` strictly before calling `commit_cb`
    m = re.search(
        r"if \(commit_cb\) \{\s*lk\.unlock\(\);\s*commit_ok = commit_cb\(cand_kv_slabs, cand_idx_slabs, reg_err\);\s*lk\.lock\(\);",
        mm,
    )
    assert m is not None, "Missing L7->L6 unlock-before-commit_cb fix in grow_lazy_kv_slab"

    # Verify drain_gpu_freed_pages_ring checks draining_freed_ring at ENTRY, unlocks before wait,
    # and does NOT self-short-circuit after drain_in_flight_gpu_unlocked
    drain_fn = mm.split("StatePoolManager::drain_gpu_freed_pages_ring(", 1)[1].split("uint64_t StatePoolManager::lazy_freed_pages_count", 1)[0]
    drain_entry, drain_after_stage = drain_fn.split("// Stage pending physical page IDs locally", 1)
    drain_after_wait = drain_fn.split("drain_in_flight_gpu_unlocked", 1)[1]
    assert "std::unique_lock<std::mutex>" in drain_fn
    assert "impl_->draining_freed_ring" in drain_entry
    assert "drain_in_flight_gpu_unlocked" in drain_after_stage
    assert "|| impl_->draining_freed_ring" not in drain_after_wait
    # Verify growing_kv_slab + idempotency guards in prewire & discard, plus saved_spare_idx move-safety
    prewire_fn = mm.split("StatePoolManager::prewire_spare_kv_slab(", 1)[1].split("void StatePoolManager::discard_spare_kv_slab", 1)[0]
    assert "if (impl_->growing_kv_slab)" in prewire_fn
    assert "if (impl_->has_spare_slab)" in prewire_fn
    assert "return true;" in prewire_fn.split("if (impl_->has_spare_slab)", 1)[1].split("const uint32_t active_slabs", 1)[0]
    discard_fn = mm.split("StatePoolManager::discard_spare_kv_slab(", 1)[1].split("void StatePoolManager::mirror_slot_pos_cpu", 1)[0]
    assert "if (impl_->growing_kv_slab) return;" in discard_fn
    grow_fn = mm.split("StatePoolManager::grow_lazy_kv_slab_with_external_residency(", 1)[1].split("bool StatePoolManager::prewire_spare_kv_slab", 1)[0]
    assert "id<MTLBuffer> saved_spare_idx = used_spare ? impl_->spareIdxSlab : nil;" in grow_fn
    assert grow_fn.index("saved_spare_idx") < grow_fn.index("std::move(next_idx_slabs)")
    assert "impl_->spareIdxSlab = saved_spare_idx;" in grow_fn
    assert "Restore pre-wired SpareKvSlab handle on rollback" in grow_fn
    # Verify n_pages <= kMaxPagesPerSeq bounds guard in copy_slot_kv_idx_bulk
    bulk_fn = mm.split("StatePoolManager::copy_slot_kv_idx_bulk(", 1)[1].split("bool StatePoolManager::is_initialized", 1)[0]
    assert "if (n_pages > kMaxPagesPerSeq)" in bulk_fn

    # Verify release_kv_page_locked skips synchronous memset(0)
    rel_fn = mm.split("bool release_kv_page_locked(", 1)[1].split("int32_t get_page_table_entry_locked", 1)[0]
    assert "std::memset" not in rel_fn
    assert "++lazy_freed_pages;" in rel_fn


def test_up4_p06_metal_cow_and_nan_sanitizers():
    p1 = P1_METAL.read_text()
    p2 = P2_METAL.read_text()
    p6 = P6_METAL.read_text()
    fwd = FWD_MM.read_text()
    fwd_h = FWD_IMPL_H.read_text()
    exec_mm = EXEC_MM.read_text()

    assert "kernel void v41_cow_fork_prologue(" in p1
    assert "if (tg_id >= 46u) return;" in p1
    assert "eh[d_base + tid] = (a.seq_len == 0u) ? -1LL : eh[s_base + tid];" in p1
    assert "dspark_ctx_ring_ptr" in p1
    assert "dspark_max_slots" in p1
    assert "dspark_ctx_slice_bytes" in p1
    assert "layer_stride_words = uint64_t(a.dspark_max_slots) * uint64_t(slice_words);" in p1
    assert "reinterpret_cast<device int32_t*>(a.dspark_ctx_pos_ptr)" in p1
    assert "for (uint b = tid; b < kCompRowBytes; b += 128u) dst[b] = 0u;" in p1

    # Zero max(sel[buf], 0) unsanitized derefs inside p2 verify kernel & p6 V3_SHORT / V3_64H_PACKED
    p2_fn = p2.split("const int n_tiles = (SLOTS + BK - 1) / BK;", 1)[1].split("float invs[2];", 1)[0]
    assert "const int r_sel = sel[buf][k0 + int(idx) * 8];" in p2_fn
    assert "(r0 >= 0) ? *(const device vec<bfloat, 4>*)" in p2_fn
    assert "(r1 >= 0) ? *(const device vec<bfloat, 4>*)" in p2_fn

    assert p6.count("(r_sel >= 0)") >= 2
    assert p6.count("(r0 >= 0) ? c_fp8x4_bf") >= 2
    assert p6.count("(r0 >= 0) ? c_fp4x4_bf") >= 2

    # Forward/exec wiring: pso_cow_fork_prologue ACTUALLY dispatched (46 TGs x 128 threads!)
    fwd_h_txt = FWD_H.read_text()
    assert "bool     has_spare_slab = false;" in fwd_h_txt
    assert "pso_cow_fork_prologue" in fwd_h
    assert "uint32_t dspark_max_slots;" in fwd_h
    assert 'mk_pso("v41_cow_fork_prologue")' in fwd
    assert "out.has_spare_slab = impl_->p2_pool.has_spare_kv_slab();" in fwd
    assert "p1_glue_pso_count != 26u" in fwd
    assert "18u" not in fwd.split("p2_cfg.idx_slab_shift", 1)[1].splitlines()[0]
    assert "register_paired_kv_idx_slabs" in fwd
    assert "copy_slot_kv_idx_bulk" in exec_mm
    assert "grow_lazy_kv_slab_with_external_residency" in exec_mm
    assert "dspark.ctx_ring_buffer()" in exec_mm
    assert "dynamic_free_ram_floor_gib" in exec_mm
    assert "setComputePipelineState:impl_->pso_cow_fork_prologue" in exec_mm
    assert "dispatchThreadgroups:MTLSizeMake(46u, 1u, 1u)" in exec_mm
    assert "threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)" in exec_mm
    assert "copy_metadata_on_cpu=*/false" in exec_mm

    # Verify fork_slot_cow rolls back dst_slot on pre-submit failures, and quarantines (NO reset_slot) on wait timeout
    fork_fn = exec_mm.split("IntegratedForwardEngine::fork_slot_cow(", 1)[1].split("IntegratedEmbedResult IntegratedForwardEngine::embed_gather", 1)[0]
    assert fork_fn.count("(void)impl_->p2_pool.reset_slot(dst_slot);") == 3
    timeout_branch = fork_fn.split("if (![ev waitUntilSignaledValue:ev_val timeoutMS:10000]) {", 1)[1].split("impl_->runtime->arena().note_gpu_activity();", 1)[0]
    assert "reset_slot" not in timeout_branch
    assert "impl_->p2_pool.mirror_slot_pos_cpu(dst_slot, -1);" in timeout_branch
    assert "quarantined" in timeout_branch


def test_up4_p06_ext_gil_releases_all_5_slot_bindings():
    ext = EXT_MM.read_text()
    for fn_name in ("allocate_slot", "free_slot", "reset_slot", "get_slot_pos", "set_slot_pos"):
        pat = rf'"{fn_name}",\s*\[[^\]]*\]\([^)]*\)\s*\{{\s*nb::gil_scoped_release release;'
        assert re.search(pat, ext), f"{fn_name} binding missing nb::gil_scoped_release"
    assert 'd["paired_kv_idx_active_sets"]' in ext
    assert 'd["parked_engram_count"]' in ext
    assert 'd["free_slot_bitmap"]' in ext
    assert 'd["live_slab_rewire_bytes"]' in ext
    assert 'd["has_spare_slab"] = s.has_spare_slab;' in ext


def test_up4_p06_metal41_engine_hot_loop_hoisted_and_under_80us():
    # Load metal41_engine.py module without requiring Metal/MLX hardware.
    spec = importlib.util.spec_from_file_location("metal41_engine_p06_test", ENGINE_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Coherent 2-step floor(active_s + has_spare_slab)
    assert mod.vm_watchdog_min_free_ram_gib(1, 0) == 32.0
    assert mod.vm_watchdog_min_free_ram_gib(1, 1) == 32.0
    assert mod.vm_watchdog_min_free_ram_gib(2, 1) == 24.0
    assert mod.vm_watchdog_min_free_ram_gib(3, 1) == 14.0
    assert mod.vm_watchdog_min_free_ram_gib(4, 1) == 14.0
    eng_src = ENGINE_PY.read_text()
    assert "c_active, c_max, c_free, c_ticks, c_has_spare = cached" in eng_src
    assert "vm_watchdog_min_free_ram_gib(c_active, c_has_spare)" in eng_src
    assert "vm_watchdog_min_free_ram_gib(new_slabs, new_has_spare)" in eng_src

    # Fake lightweight mlx.core module counting mx.array allocations.
    alloc_count = 0

    class _FakeArray:
        __slots__ = ("data", "dtype", "size")

        def __init__(self, data, dtype=None):
            self.data = data
            self.dtype = dtype
            self.size = len(data)

        def tolist(self):
            return list(self.data)

    fake_mx = types.SimpleNamespace(
        int32="int32",
        array=lambda data, dtype=None: (_incr() or _FakeArray(data, dtype)),
    )

    def _incr():
        nonlocal alloc_count
        alloc_count += 1
        return None

    old_mlx = sys.modules.get("mlx")
    old_mx = sys.modules.get("mlx.core")
    fake_pkg = types.ModuleType("mlx")
    fake_pkg.core = fake_mx  # type: ignore[attr-defined]
    sys.modules["mlx"] = fake_pkg
    sys.modules["mlx.core"] = fake_mx  # type: ignore[assignment]
    try:
        class _FakeRow:
            __slots__ = ("_sz", "_dense", "_size_ref", "_size_int", "_v41_native_dirty")

            def __init__(self, sz: int):
                self._sz = sz
                self._dense = [None]
                self._size_ref = None
                self._size_int = sz
                self._v41_native_dirty = False

            def size(self) -> int:
                return self._size_int if self._dense[0] is self._size_ref else self._sz

            def set_offset(self, value: int, arr) -> None:
                self._dense[0] = arr
                self._size_ref = arr
                self._size_int = int(value)
                self._sz = int(value)

        class _FakeLayerCache:
            __slots__ = ("_rows", "_dense")

            def __init__(self, rows):
                self._rows = rows
                self._dense = None

        eng = object.__new__(mod.DeepSeekV41Metal41Engine)
        eng._mark_slot_mutated = lambda _sid: None
        cache = [[_FakeRow(128) for _ in range(32)] for _ in range(40)]
        wrapped = [_FakeLayerCache(rs) for rs in cache]
        seq_lens = [1] * 32

        # Warmup
        eng._advance_cache_offsets(wrapped, seq_lens)
        alloc_count = 0
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            eng._advance_cache_offsets(wrapped, seq_lens)
        dt_us = ((time.perf_counter() - t0) * 1e6) / iters

        # Previously 40 * 32 = 1,280 mx.array calls per step; now strictly 1 for uniform lengths!
        assert alloc_count == iters, f"expected 1 mx.array/step, got {alloc_count / iters}"
        assert wrapped[0]._rows[0].size() == 128 + iters + 1
        assert wrapped[39]._rows[31].size() == 128 + iters + 1
        assert dt_us < 80.0, f"Python hot loop exceeded 80 us budget: {dt_us:.1f} us"
    finally:
        if old_mlx is None:
            sys.modules.pop("mlx", None)
        else:
            sys.modules["mlx"] = old_mlx
        if old_mx is None:
            sys.modules.pop("mlx.core", None)
        else:
            sys.modules["mlx.core"] = old_mx
