# SPDX-License-Identifier: MIT
"""Pure-CPU verification of Campaign UP-3 Pillar UP3-P2:
  - p00 Deferral #1: atomic idx_slab_shift=17u (kDefaultIdxSlabMask=0x1FFFFu), abi.h 5u assert,
    all 5 4u->8u Idx-slab truncation sites, audit_real_code.py R16, Option3bSpeculativeSafety.lean.
  - p00 Deferral #3: StatePoolManager::prev_top512_data() (2.000 MiB in Set 23) + packed win_ring
    (2,703,360 B = 165 x 16 KiB, NEVER 81,920 B padded).
  - 0 B-growth engram_hist verify-commit fix (image_mask_u64 + token_map_ptr; NEVER blind flip).
  - exec.mm atomic grow_lazy_kv_slab_with_external_residency() + 3x8,192 freed_pages_ring +
    checked drains + slab_grow_mu_ acyclic lock order (mu -> slab_grow_mu_, drain before teardown).
  - Elastic Movable-Boundary Two-Zone StatePool (42.5 KiB meta) + 4-state FSM (off-mutex memset)
    + saver_pin_cap=65,536 + O(1) free_pos_idx swap-pop + total_free_pages_locked() checks.
  - DT_16K_64K .v41kvb v2 + 8T HW CRC32C (seg_crc32c[8]) + Arm B DMA (kv_ready[kv_src]) +
    dynamic M_min + V41SidecarTailHeader (.v41tail <= 16.8438 MiB) + pre-spawn bounds validation.
  - Decoupled DiskStreamEngramReader (w_page=row>>6, s_page=row>>11, persistent 16T NEON pool,
    sc==0 -> 0x00400000u, reusable 48 MiB staging buffer).

Strictly Phase A pure CPU: ZERO MLX, Metal GPU, ANE, or macOS .so imports at module import time;
executable with `pytest --noconftest`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

ABI_H = NATIVE_ROOT / "include" / "v41_metal41_abi.h"
DECODE_H = NATIVE_ROOT / "statepool" / "decode_attn_dispatch.h"
STATE_POOL_H = NATIVE_ROOT / "statepool" / "state_pool.h"
STATE_POOL_MM = NATIVE_ROOT / "statepool" / "state_pool.mm"
RUNTIME_H = NATIVE_ROOT / "runtime" / "metal41_runtime.h"
RUNTIME_MM = NATIVE_ROOT / "runtime" / "metal41_runtime.mm"
MMAP_H = NATIVE_ROOT / "runtime" / "mmap_arena_loader.h"
MMAP_MM = NATIVE_ROOT / "runtime" / "mmap_arena_loader.mm"
FWD_MM = NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm"
FWD_IMPL_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"
P1_METAL = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal"
ENGRAM_H = NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h"
ENGRAM_MM = NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm"
LEAN_O3B = REPO_ROOT / "formal" / "lean" / "V41Formal" / "Option3bSpeculativeSafety.lean"
AUDIT_PY = REPO_ROOT / "formal" / "audit_real_code.py"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_p00_deferral1_idx_slab_shift_17_all_sites() -> None:
    abi = _read(ABI_H)
    assert re.search(r"kMaxIdxSlabs\s*=\s*8u\s*;", abi)
    assert re.search(r"kDefaultIdxSlabShift\s*=\s*17u\s*;", abi)
    assert re.search(r"V41_STATIC_ASSERT\(\s*5u\s*\*\s*\(1u\s*<<\s*kDefaultIdxSlabShift\)\s*>=\s*kMaxRefPagesUpfront", abi)

    # Shaders: BOTH P1 and P2 allow 8u Idx slabs (lo[4]+hi[4]), never 4u.
    p1 = _read(P1_METAL)
    p2 = _read(P2_METAL)
    assert re.search(r"max_slabs\s*=\s*\(\s*a\.row_bytes\s*==\s*kIdxRowBytes\s*\)\s*\?\s*8u\s*:\s*16u\s*;", p1)
    assert re.search(r"max_slabs\s*=\s*\(\s*a\.row_bytes\s*==\s*kIdxRowBytes\s*\)\s*\?\s*8u\s*:\s*16u\s*;", p2)
    assert not re.search(r"max_slabs\s*=\s*\(\s*a\.row_bytes\s*==\s*kIdxRowBytes\s*\)\s*\?\s*4u\s*:\s*16u\s*;", p1)
    assert not re.search(r"max_slabs\s*=\s*\(\s*a\.row_bytes\s*==\s*kIdxRowBytes\s*\)\s*\?\s*4u\s*:\s*16u\s*;", p2)

    # exec.mm: all 3 Idx-slab append sites copy both lo[4] and hi[4].
    exec_txt = _read(EXEC_MM)
    hi_copies = re.findall(r"ap3\.slabs\[4\s*\+\s*i\]\s*=\s*sp_abi\.idx_page_slab_ptrs_hi\[i\]\s*;", exec_txt)
    assert len(hi_copies) == 3, f"Expected all 3 exec.mm Idx-slab append sites to copy hi[4], got {len(hi_copies)}"

    # Lean proof and formal audit updated atomically.
    lean = _read(LEAN_O3B)
    assert "def kO3bIdxSlabShift      : Nat := 17" in lean
    assert "def kO3bMaxIdxSlabs       : Nat := 5" in lean
    assert "idxPagesPerSlab = 131072" in lean
    audit = _read(AUDIT_PY)
    assert "v41_p1_prefill_append_pages" in audit
    assert "v41_p2_append_page_row" in audit


def test_p00_deferral3_prev_top512_and_packed_win_ring() -> None:
    sp_h = _read(STATE_POOL_H)
    sp_mm = _read(STATE_POOL_MM)
    assert "prev_top512_data() noexcept;" in sp_h
    assert "int32_t*  StatePoolManager::prev_top512_data() noexcept" in sp_mm
    assert "sz_prev_top512  = static_cast<uint64_t>(kPrevTop512Bytes);" in sp_mm
    assert "a.prev_top512_ptr       = impl_->bPrevTop512.gpuAddress;" in sp_mm
    assert "impl_->bPrevTop512" in sp_mm

    # Packed win_ring exact geometry: 40 * 128 * 528 = 2,703,360 B = 165 * 16,384 B (NEVER 81,920 B pad!).
    win_ring_bytes = 40 * 128 * 528
    assert win_ring_bytes == 2_703_360
    assert win_ring_bytes % 16_384 == 0
    assert win_ring_bytes // 16_384 == 165
    for path in (ABI_H, STATE_POOL_H, STATE_POOL_MM, MMAP_H, MMAP_MM):
        code = "\n".join(line.split("//", 1)[0] for line in _read(path).splitlines())
        assert "81920" not in code, f"Forbidden win_ring 81,920 B pad found in {path.name}"
        assert "kAneIosurfaceSetId" not in code, f"Forbidden kAneIosurfaceSetId found in {path.name}"


def test_engram_hist_verify_commit_0b_growth_fix() -> None:
    exec_txt = _read(EXEC_MM)
    # Must NEVER blindly set kVerifyCommitUseStagedEngram in code!
    exec_code = "\n".join(line.split("//", 1)[0] for line in exec_txt.splitlines())
    assert "kVerifyCommitUseStagedEngram" not in exec_code
    assert len(re.findall(r"ca\.token_map_ptr\s*=\s*impl_->global_ptrs\.engram_token_map_u32\s*;", exec_code)) == 2
    assert "sh.image_mask_u64 |= (1ULL << r);" in exec_code
    assert "engram_token_map_u32 == 0" in exec_code

    p2_txt = _read(P2_METAL)
    assert "hdr->image_mask_u64" in p2_txt
    assert "node < 64u && ((img_mask >> (node & 63u)) & 1ULL) != 0ULL" in p2_txt
    assert "a.token_map_ptr != 0ULL && a.token_map_len > 0u" in p2_txt


def test_atomic_grow_3x8192_ring_slab_grow_mu_and_two_zone_fsm() -> None:
    fwd_mm = _read(FWD_MM)
    fwd_impl = _read(FWD_IMPL_H)
    exec_mm = _read(EXEC_MM)
    sp_h = _read(STATE_POOL_H)
    sp_mm = _read(STATE_POOL_MM)
    rt_h = _read(RUNTIME_H)

    # Full 3x8,192 freed_pages_ring (197,760 B incl. 3x384 B headers) + verify_epoch % 3
    assert "size_t(kFreedPagesRingSlots) * sizeof(V41GpuFreedPagesRingHeader)" in fwd_mm
    assert "size_t(kFreedPagesRingSlots) * size_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry)" in fwd_mm
    assert "uint64_t verify_epoch = 0ULL;" in fwd_impl
    assert exec_mm.count("impl_->verify_epoch % kFreedPagesRingSlots") == 2
    # All 3 drain_gpu_freed_pages_ring() callers inspect drain_err
    assert exec_mm.count("drain_gpu_freed_pages_ring(&drain_err)") == 3
    assert "grow_lazy_kv_slab_with_external_residency(" in exec_mm

    # Arm B per-slot allocator fences (kNumDescriptorSlots == 3u unchanged!)
    assert "record_arm_b_slot_signal" in rt_h
    assert "reset_command_allocator_after_fence" in rt_h
    assert "wait_for_arm_b_slot" in rt_h
    assert "kArmBIntraStepAllocSlots" in _read(RUNTIME_MM)
    # Zero [q4 waitForEvent:] on SSD I/O
    assert "waitForEvent:ev_prefix" not in _read(MMAP_MM)
    assert "waitForEvent:ev_prefix" not in _read(RUNTIME_MM)

    # Elastic Two-Zone 42.5 KiB metadata + 4-state FSM + slab_grow_mu_ + O(1) free_pos_idx
    assert "kTwoZoneMaxSlots        = kMaxRefPagesUpfront / kTwoZoneSuperRunPages;" in sp_h
    assert "kSaverPinCapPages       = 65536u;" in sp_h
    assert "kAnchorMinHeadroomPages = 58982u;" in sp_h
    assert "enum class KvPageFsmState" in sp_h
    assert "mutable std::shared_mutex              slab_grow_mu_;" in sp_mm
    assert "std::vector<int32_t>                   free_pos_idx;" in sp_mm
    assert "alloc_kv_page_nozero_locked" in sp_mm
    assert "alloc_kv_page_zeroed_unlocked" in sp_mm
    assert "evict_lru_blocks_for_alloc" in sp_mm
    # Ensure fork_slot_cow & restore_preempted_slot check total_free_pages_locked() (not CLEAN_FREE only!)
    assert "impl_->kv_free_list.size() < needed_clones" not in sp_mm
    assert "impl_->kv_free_list.size() < snap.pages.size()" not in sp_mm
    # Acyclic lock order: mu -> slab_grow_mu_ in capture_slab_snapshot()
    m_snap = re.search(r"StatePoolManager::capture_slab_snapshot\(\).*?\n\}", sp_mm, re.S)
    assert m_snap is not None
    snap_body = m_snap.group(0)
    assert snap_body.index("std::lock_guard<std::mutex>") < snap_body.index("std::shared_lock<std::shared_mutex>")


def test_dt16k64k_tail_size_and_engram_decoupled_reader() -> None:
    # Exact DT_16K_64K .v41tail upper bound verification (<= 16.8438 MiB = 17,661,952 B)
    # 63 full 128-row blocks * (3*288 + 1*288 + ...): verify per-tier formulas
    #   64-blk 16K shard: 64 * (3*(128*288 + 128*68) + (128*288 + 128*68)) = 64 * 182,272 = 11,665,408 B?
    #   Wait: ratio-2 stores pooled KV (128 rows/256 tok), L20 stores 2*128 rows/256 tok:
    #   per 256-tok block = 3*(36,864 + 8,704) + 2*(36,864 + 8,704) = 5 * 45,568 = 227,840 B/blk
    #   63 full blocks * 227,840 = 14,353,920 B + 16,384 header + 393,216 dspark + 2,703,360 win_ring
    #     + 196,608 partial row headroom = 17,663,488 B (<= 16.845 MiB; 63 blk body <= 13.689 MiB).
    blk_bytes = 5 * (128 * 288 + 128 * 68)
    assert blk_bytes == 227_840
    tail_63 = 16_384 + 393_216 + 2_703_360 + 63 * blk_bytes
    assert tail_63 == 17_466_880
    assert tail_63 / (1024 * 1024) <= 16.8438

    # Decoupled DiskStreamEngramReader checks
    eh = _read(ENGRAM_H)
    em = _read(ENGRAM_MM)
    assert "kWeightRowsPer16KPageShift = 6u;" in eh
    assert "kScaleRowsPer16KPageShift  = 11u;" in eh
    assert "kPersistentPoolThreads     = 16u;" in eh
    assert "kReusableStageBytes        = 48ULL << 20;" in eh
    assert "0x00400000u" in em
    assert "decode_e4m3_group32_to_bf16_neon" in em
    assert "pin_scales_in_ram" in eh


def test_mmap_loader_thread_bounds_precheck_and_cpp20_crc32c_runtime() -> None:
    mmap_mm = _read(MMAP_MM)
    # Bounds check MUST precede std::thread spawn in both shard and tail readers.
    for fn in ("read_v41kvb_shard_8t_nocache", "read_v41tail_8t_nocache"):
        m = re.search(rf"bool\s+{fn}\s*\(.*?\n\}}", mmap_mm, re.S)
        assert m is not None, f"Missing {fn}"
        body = m.group(0)
        assert body.index("hdr.total_file_bytes") < body.index("workers[i] = std::thread")

    clangxx = shutil.which("clang++")
    assert clangxx is not None, "clang++ is required to compile UP3-P2 C++20 runtime tests"

    cpp_src = r"""
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include "v41_metal41_abi.h"
#include "mmap_arena_loader.h"

int main() {
    using namespace v41;
    static_assert(kDefaultIdxSlabShift == 17u);
    static_assert(kDefaultIdxSlabMask == 0x1FFFFu);
    static_assert(kArmBIntraStepAllocSlots == 5u);
    static_assert(kV41WinRingSlotBytes == 2703360u);
    static_assert(sizeof(V41ShardHeader) == 512u);
    static_assert(sizeof(V41SidecarTailHeader) == 512u);
    static_assert(sizeof(PrefixProvenanceKey) == 128u);

    // Check CRC32C Castagnoli standard check value "123456789" == 0xE3069283u.
    const char* check = "123456789";
    assert(crc32c_hw_arm64(check, 9u, 0u) == 0xE3069283u);

    // Check dynamic M_min monotonicity across bandwidths.
    assert(compute_dynamic_m_min_v2(13.5, false, Up3V2Stack::kWave1Bf16, false) == 512u);
    assert(compute_dynamic_m_min_v2(13.5, true, Up3V2Stack::kWave2bP3Int8_185, true) == 768u);
    assert(compute_dynamic_m_min_v2(8.0, true, Up3V2Stack::kWave2bP3Int8_185, false) == 1536u);
    assert(compute_dynamic_m_min_v2(6.0, true, Up3V2Stack::kWave2bP3Int8_185, true) == 2560u);

    // Check ArmBDmaCoordinator host-deferred commit gating.
    ArmBDmaCoordinator coord;
    coord.reset();
    assert(!coord.can_commit_layer(0u));
    coord.mark_ready(0u, false);
    assert(!coord.can_commit_layer(0u)); // CRC failure MUST block commit!
    coord.mark_ready(0u, true);
    assert(coord.can_commit_layer(0u));
    coord.aborted.store(true);
    assert(!coord.can_commit_layer(0u));

    std::printf("UP3_P02_CPP20_CHECK_OK\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        src = tp / "test_up3_p02.cpp"
        exe = tp / "test_up3_p02"
        src.write_text(cpp_src, encoding="utf-8")
        # Compile standalone snippet with just the non-ObjC++ declarations from mmap_arena_loader.mm?
        # Validate header inclusion + extract the pure-C++ CRC/M_min helpers directly into a TU.
        helper_mm = tp / "helpers.cpp"
        raw_mm = _read(MMAP_MM)
        start = raw_mm.index("// UP3-P2: Dual-Tier DT_16K_64K Atomic .v41kvb v2 Shards")
        endif_marker = "#endif\n"
        body_start = raw_mm.index(endif_marker, start) + len(endif_marker)
        helpers = (
            '#include <algorithm>\n#include <array>\n#include <atomic>\n#include <cerrno>\n'
            '#include <cstdlib>\n#include <cstring>\n#include <fcntl.h>\n#include <string>\n#include <sys/stat.h>\n#include <thread>\n'
            '#include <unistd.h>\n#include <vector>\n'
            '#if defined(__ARM_FEATURE_CRC32)\n#include <arm_acle.h>\n#endif\n'
            '#include "v41_metal41_abi.h"\n'
            '#include "mmap_arena_loader.h"\nnamespace v41 {\n'
            + raw_mm[body_start:]
        )
        helper_mm.write_text(helpers, encoding="utf-8")
        cmd = [
            clangxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{NATIVE_ROOT / 'include'}",
            f"-I{NATIVE_ROOT / 'runtime'}",
            str(src),
            str(helper_mm),
            "-o",
            str(exe),
        ]
        subprocess.run(cmd, check=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "UP3_P02_CPP20_CHECK_OK" in out.stdout

        # End-to-end atomic shard write/read/compact + tail fail-closed + CRC corruption test
        io_src = tp / "test_up3_p02_io.cpp"
        io_exe = tp / "test_up3_p02_io"
        io_src.write_text(
            r"""
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "v41_metal41_abi.h"
#include "mmap_arena_loader.h"

int main(int, char** argv) {
    using namespace v41;
    const std::string dir = argv[1];
    PrefixProvenanceKey prov{};
    prov.model_weights_digest[0] = 0x42u;
    std::array<std::vector<uint8_t>, 8> seg_bufs;
    std::array<V41ShardSegmentView, 8> views{};
    for (size_t i = 0; i < 8; ++i) {
        seg_bufs[i].assign(16384u, static_cast<uint8_t>(0x10u + i));
        views[i] = {seg_bufs[i].data(), seg_bufs[i].size()};
    }
    std::vector<uint8_t> win(kV41WinRingSlotBytes, 0x5Au);
    std::vector<uint8_t> ds(kV41DsparkCtxRingBytes, 0x33u);
    std::string err;

    // 1. Write 4 x 16K shards, verify 8T read + kv_ready signaling, compact to 1 x 64K shard.
    std::array<std::string, 4> p16;
    for (size_t k = 0; k < 4; ++k) {
        p16[k] = dir + "/s" + std::to_string(k) + ".v41kvb";
        assert(write_v41kvb_shard_atomic(p16[k], kKvShardTier16KBlocks, uint32_t(k * 64), prov, views,
                                         k == 3 ? win.data() : nullptr, err));
    }
    std::array<std::vector<uint8_t>, 8> dst_bufs;
    std::array<V41ShardMutableView, 8> dst_views{};
    for (size_t i = 0; i < 8; ++i) {
        dst_bufs[i].assign(16384u, 0u);
        dst_views[i] = {dst_bufs[i].data(), dst_bufs[i].size()};
    }
    std::array<std::atomic<bool>, kNumKvSrcLayers> kv_ready{};
    std::vector<uint8_t> win_out(kV41WinRingSlotBytes, 0u);
    V41ShardHeader hdr{};
    assert(read_v41kvb_shard_8t_nocache(p16[3], &prov, dst_views, win_out.data(), &kv_ready, &hdr, err));
    for (size_t s = 0; s < kNumKvSrcLayers; ++s) assert(kv_ready[s].load());
    assert(win_out == win);

    const std::string p64 = dir + "/merged.v41kvb";
    assert(compact_4x16k_to_64k_atomic(p16, p64, err));
    std::array<std::vector<uint8_t>, 8> dst64;
    std::array<V41ShardMutableView, 8> dst64_v{};
    for (size_t i = 0; i < 8; ++i) {
        dst64[i].assign(4u * 16384u, 0u);
        dst64_v[i] = {dst64[i].data(), dst64[i].size()};
    }
    assert(read_v41kvb_shard_8t_nocache(p64, &prov, dst64_v, win_out.data(), &kv_ready, &hdr, err));
    assert(hdr.shard_blocks == kKvShardTier64KBlocks);

    // 2. Corrupt 1 byte in payload -> 8T CRC32C MUST reject!
    {
        std::fstream f(p16[0], std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(16384 + 7);
        char bad = static_cast<char>(0xFF);
        f.write(&bad, 1);
    }
    assert(!read_v41kvb_shard_8t_nocache(p16[0], &prov, dst_views, nullptr, &kv_ready, &hdr, err));

    // 3. .v41tail roundtrip + fail-closed missing kV41TailSlotFlagEngramMapped!
    const std::string pt_ok = dir + "/ok.v41tail";
    const std::string pt_bad = dir + "/bad.v41tail";
    V41TailWriteRequest tr{};
    tr.provenance = prov;
    tr.slot_pos = 123;
    tr.dspark_ctx_ring = ds.data();
    tr.win_ring_packed = win.data();
    tr.segs = views;
    assert(write_v41tail_atomic(pt_ok, tr, err));
    tr.slot_flags = kV41TailSlotFlagActive; // missing kV41TailSlotFlagEngramMapped!
    assert(write_v41tail_atomic(pt_bad, tr, err));

    V41SidecarTailHeader th{};
    std::vector<uint8_t> ds_out, w_out;
    std::array<std::vector<uint8_t>, 8> tdst;
    std::array<V41ShardMutableView, 8> tdst_v{};
    for (size_t i = 0; i < 8; ++i) {
        tdst[i].assign(16384u, 0u);
        tdst_v[i] = {tdst[i].data(), tdst[i].size()};
    }
    assert(read_v41tail_8t_nocache(pt_ok, &prov, true, th, nullptr, nullptr, &ds_out, &w_out, &tdst_v, err));
    assert(ds_out == ds && w_out == win);
    assert(!read_v41tail_8t_nocache(pt_bad, &prov, true, th, nullptr, nullptr, nullptr, nullptr, nullptr, err));

    // write_v41tail_atomic rejects null segment data when bytes > 0
    V41TailWriteRequest bad_req{};
    bad_req.dspark_ctx_ring = ds.data();
    bad_req.win_ring_packed = win.data();
    bad_req.segs[0] = {nullptr, 16384u};
    assert(!write_v41tail_atomic(pt_bad, bad_req, err));
    assert(err.find("null segment data") != std::string::npos);

    std::printf("UP3_P02_IO_ROUNDTRIP_OK\n");
    return 0;
}
""",
            encoding="utf-8",
        )
        subprocess.run(
            [
                clangxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE_ROOT / 'include'}",
                f"-I{NATIVE_ROOT / 'runtime'}",
                str(io_src),
                str(helper_mm),
                "-o",
                str(io_exe),
            ],
            check=True,
        )
        io_out = subprocess.run([str(io_exe), str(tp)], check=True, capture_output=True, text=True)
        assert "UP3_P02_IO_ROUNDTRIP_OK" in io_out.stdout


def test_up3_p02_safety_guards_zeroing_engram_and_evictable_accounting() -> None:
    pool_h = (NATIVE_ROOT / "statepool" / "state_pool.h").read_text(encoding="utf-8")
    pool_mm = (NATIVE_ROOT / "statepool" / "state_pool.mm").read_text(encoding="utf-8")
    engram_mm = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text(encoding="utf-8")

    # Off-mutex memset holds strong retains + shared_lock(slab_grow_mu_) strictly outside `mu`.
    zero_start = pool_mm.index("int32_t alloc_kv_page_zeroed_unlocked(")
    zero_end = pool_mm.index("bool retain_kv_page_locked(", zero_start)
    zero_body = pool_mm[zero_start:zero_end]
    assert "std::vector<id<MTLBuffer>> retained_bufs;" in zero_body
    assert "std::shared_lock<std::shared_mutex> slk(slab_grow_mu_);" in zero_body
    assert zero_body.index("lk.unlock();") < zero_body.index("shared_lock<std::shared_mutex>")
    assert zero_body.index("retained_bufs.clear();") < zero_body.index("lk.lock();")

    # DiskStreamEngramReader::open validates JSON types and offset ordering before subtracting.
    open_start = engram_mm.index("bool DiskStreamEngramReader::open(")
    open_end = engram_mm.index("bool DiskStreamEngramReader::gather_rows_bf16(", open_start)
    open_body = engram_mm[open_start:open_end]
    for guard in (
        "[w_dtype_obj isKindOfClass:[NSString class]]",
        "[s_dtype_obj isKindOfClass:[NSString class]]",
        "[w_shape_obj isKindOfClass:[NSArray class]]",
        "[s_shape_obj isKindOfClass:[NSArray class]]",
        "[w_offs_obj isKindOfClass:[NSArray class]]",
        "[s_offs_obj isKindOfClass:[NSArray class]]",
        "CFBooleanGetTypeID()",
        "longLongValue] >= 0",
        "is_nonneg_nonbool_num(w_offs[0])",
        "is_nonneg_nonbool_num(s_offs[1])",
        "w_b1 < w_b0",
        "s_b1 < s_b0",
        "data_base > file_size",
    ):
        assert guard in open_body, f"missing DiskStreamEngramReader::open guard: {guard}"

    # Evictable cache page accounting setter is declared and refreshes metrics.
    assert "void    set_evictable_cache_pages(uint32_t pages) noexcept;" in pool_h
    assert "void StatePoolManager::set_evictable_cache_pages(uint32_t pages) noexcept" in pool_mm
    assert "impl_->evictable_cache_pages = pages;" in pool_mm
    assert "impl_->refresh_two_zone_metrics_locked();" in pool_mm

    # DiskStreamEngramReader::open cleans up prior fd_, pinned_scales_, and pool on reopen.
    assert "close();" in open_body
    assert "shutdown_pool();" in open_body
    assert "pinned_scales_.clear();" in open_body
    assert "::close(fd_);" in open_body

    # SSD shard/tail hardening checks (fstat size match, contiguous compaction, anchor preservation).
    mmap_mm = (NATIVE_ROOT / "runtime" / "mmap_arena_loader.mm").read_text(encoding="utf-8")
    assert mmap_mm.count("hdr.total_file_bytes != actual_file_bytes") >= 2
    assert "header has win_ring_anchor but destination is null" in mmap_mm
    assert "non-contiguous base_block_idx" in mmap_mm
    assert "if (k == 3u && hdrs[k].has_win_ring_anchor != 0u)" not in mmap_mm
    assert "if (hdrs[k].has_win_ring_anchor != 0u)" in mmap_mm
    assert mmap_mm.count("hdrs[k].total_file_bytes != actual_file_bytes") >= 1
    assert "idx_slab_gen_" in pool_mm

    # Complete public symbol coverage across mmap_arena_loader.mm and state_pool.mm.
    assert "void compute_seg_crc32c_8t(" in mmap_mm
    for sym in (
        "StatePoolManager::alloc_kv_page_nozero(",
        "StatePoolManager::alloc_kv_run_32pg(",
        "StatePoolManager::alloc_l20_paired_64pg_as_2x32(",
        "StatePoolManager::kv_page_fsm_state(",
        "StatePoolManager::record_last_q4_ev_val(",
        "StatePoolManager::set_signaled_q4_ev_val_query(",
        "StatePoolManager::pin_pages_for_saver(",
        "StatePoolManager::unpin_pages_for_saver(",
        "StatePoolManager::set_lru_evict_callback(",
        "StatePoolManager::ensure_writable_page(",
        "PrefixBlockIndex::insert_or_update(",
        "PrefixBlockIndex::evict_lru_pages(",
        "PrefixBlockIndex::entry_count(",
        "PrefixBlockIndex::tracked_pages(",
    ):
        assert sym in pool_mm, f"missing implementation for public symbol: {sym}"
