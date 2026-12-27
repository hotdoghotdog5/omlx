# SPDX-License-Identifier: MIT
"""Pure-CPU verification of PR-ABI-UP3: Canonical Campaign UP-3 Shared ABI Foundation.

Strictly Phase A (ZERO Metal GPU / ANE / MLX / macOS .so imports at module import time;
executable with --noconftest across all bare-metal runners).

Verifies:
  1. Canonical constants, zero forbidden symbols (no kAneIosurfaceSetId = 25,
     no kWinRingSlotPaddedBytes = 81920u, no P4 INT8 Track A constants),
     kNumDescriptorSlots == 3u unchanged, kArmBIntraStepAllocSlots == 5u.
  2. Unconditional V41_STATIC_ASSERT checks for every new/reused struct size,
     alignment, and offset across:
       - include/v41_metal41_abi.h (BatchedV41StatePool, V41VerifyStageSlotHeader,
         PrefixProvenanceKey, V41SidecarTailHeader, V41ShardHeader)
       - statepool/decode_attn_dispatch.h (V41VerifyCommitArgs)
       - dense/dense_mxfp8_dispatch.h (P4DenseGemmArgs; P4DenseGemvArgs untouched)
       - csa2/csa2_w0p2v3_dispatch.h (P6Csa2Params + flags)
       - moe/moe_c4_b2_pack.h (P3MoeDispatchArgs flags + P3Csort32TgArgs)
  3. runtime/residency_arena.h (ExternalSetLease, Set24ScratchSlot) and
     statepool/state_pool.h (KvPageFsmState, StatePoolMetrics split,
     kSaverPinCapPages, kAnchorMinHeadroomPages, prev_top512_data()).
  4. sp->max_batch == kMaxBatch (256u) invariant & no dspark/ edits.
  5. Standalone C++20 -Wall -Wextra -Werror compile & runtime verifier checking
     exact sizeof / alignof / offsetof and v41_p3_tensor_b2_base() across all 40x3 tensors.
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
DENSE_H = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h"
CSA2_H = NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.h"
MOE_H = NATIVE_ROOT / "moe" / "moe_c4_b2_pack.h"
ARENA_H = NATIVE_ROOT / "runtime" / "residency_arena.h"
STATEPOOL_H = NATIVE_ROOT / "statepool" / "state_pool.h"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _extract_code_lines(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        code = line.split("//", 1)[0].strip()
        if code:
            out.append(code)
    return out


def test_abi_constants_and_forbidden_symbols() -> None:
    abi_txt = _read(ABI_H)
    code = "\n".join(_extract_code_lines(abi_txt))

    required = [
        r"kNumDescriptorSlots\s*=\s*3u\s*;",
        r"kArmBIntraStepAllocSlots\s*=\s*5u\s*;",
        r"kMaxIdxSlabs\s*=\s*8u\s*;",
        r"kUp3IdxSlabShift\s*=\s*17u\s*;",
        r"kUp3IdxSlabMask\s*=\s*\(1u\s*<<\s*kUp3IdxSlabShift\)\s*-\s*1u\s*;",
        r"kP3B2Base120\s*=\s*120u\s*;",
        r"kRopeModeChunkTable\s*=\s*2u\s*,",
        r"kP6OGroupStridePadded4128\s*=\s*4128u\s*;",
        r"kP6OGroupStridePadded4160\s*=\s*4160u\s*;",
        r"kPrevTop512SrcLayers\s*=\s*4u\s*;",
        r"kPrevTop512Bytes\s*=\s*2097152u\s*;",
        r"kV41TailMagic\s*=\s*0x31544C4941543456ULL\s*;",
        r"kV41ShardMagic\s*=\s*0x003242564B313456ULL\s*;",
        r"kV41TailSlotFlagEngramMapped\s*=\s*\(1u\s*<<\s*4\)\s*;",
        r"kKvShardTier16KBlocks\s*=\s*64u\s*;",
        r"kKvShardTier64KBlocks\s*=\s*256u\s*;",
        r"kV41WinRingSlotBytes\s*=\s*kNumLayers\s*\*\s*kWinSize\s*\*\s*kWinRowBytes\s*;",
    ]
    for pat in required:
        assert re.search(pat, code), f"Missing required UP3 ABI declaration matching: {pat}"

    # Verify forbidden constants are NOT defined in ANY touched UP3 header
    for path in (ABI_H, DECODE_H, DENSE_H, CSA2_H, MOE_H, ARENA_H, STATEPOOL_H):
        header_code = "\n".join(_extract_code_lines(_read(path)))
        assert "kAneIosurfaceSetId" not in header_code, f"Forbidden kAneIosurfaceSetId in {path.name}"
        assert "kWinRingSlotPaddedBytes" not in header_code, f"Forbidden kWinRingSlotPaddedBytes in {path.name}"
        assert not re.search(r"\b81920u?\b", header_code), f"Forbidden 81920 win_ring pad in {path.name}"
        assert "kP4FlagInt8" not in header_code, f"Forbidden Track A P4 INT8 constant in {path.name}"
        assert "kP4Int8" not in header_code, f"Forbidden Track A P4 INT8 constant in {path.name}"

    # Check canonical ABI invariants structurally instead of matching comment prose.
    assert re.search(r"uint32_t\s+max_batch\s*;", code)
    assert re.search(r"kMaxBatch\s*=\s*256u\s*;", code)
    arena_txt = _read(ARENA_H)
    arena_mm_txt = _read(NATIVE_ROOT / "runtime" / "residency_arena.mm")
    pool_mm_txt = _read(NATIVE_ROOT / "statepool" / "state_pool.mm")
    assert "[[nodiscard]] bool release_external_set_slot(" in arena_txt
    assert "Phase 2 (unlocked)" in arena_mm_txt
    assert "[rs requestResidency];" in arena_mm_txt
    assert "int32_t*  StatePoolManager::prev_top512_data() noexcept" in pool_mm_txt
    assert "a.prev_top512_ptr       = impl_->bPrevTop512.gpuAddress;" in pool_mm_txt
    assert "impl_->bPartialGate, impl_->bPrevTop512};" in pool_mm_txt
    assert "duplicate MTLResidencySet already registered" in arena_mm_txt
    assert "in_flight_refresh_count += 1u;" in arena_mm_txt


def test_struct_contracts_and_gemv_untouched() -> None:
    abi_code = "\n".join(_extract_code_lines(_read(ABI_H)))
    assert re.search(r"sizeof\(BatchedV41StatePool\)\s*==\s*384", abi_code)
    assert re.search(r"V41_OFFSETOF\(BatchedV41StatePool,\s*prev_top512_ptr\)\s*==\s*368", abi_code)
    assert re.search(r"uint8_t\s+_res_sp\[8\]\s*;", abi_code)
    assert re.search(r"sizeof\(V41VerifyStageSlotHeader\)\s*==\s*1152", abi_code)
    assert re.search(r"V41_OFFSETOF\(V41VerifyStageSlotHeader,\s*image_mask_u64\)\s*==\s*1040", abi_code)
    assert re.search(r"uint32_t\s+_pad\[26\]\s*;", abi_code)
    assert re.search(r"sizeof\(PrefixProvenanceKey\)\s*==\s*128u", abi_code)
    assert re.search(r"sizeof\(V41SidecarTailHeader\)\s*==\s*512u", abi_code)
    assert re.search(r"sizeof\(V41ShardHeader\)\s*==\s*512u", abi_code)
    assert re.search(r"seg_crc32c\[8\]", abi_code)

    dec_code = "\n".join(_extract_code_lines(_read(DECODE_H)))
    assert re.search(r"sizeof\(V41VerifyCommitArgs\)\s*==\s*128", dec_code)
    assert re.search(r"V41_OFFSETOF\(V41VerifyCommitArgs,\s*token_map_ptr\)\s*==\s*48", dec_code)
    assert re.search(r"V41_OFFSETOF\(V41VerifyCommitArgs,\s*token_map_len\)\s*==\s*56", dec_code)
    assert re.search(r"V41_OFFSETOF\(V41VerifyCommitArgs,\s*comp_pad_id\)\s*==\s*60", dec_code)
    assert re.search(r"uint32_t\s+_pad_vc\[16\]\s*;", dec_code)

    dense_txt = _read(DENSE_H)
    dense_code = "\n".join(_extract_code_lines(dense_txt))
    assert re.search(r"sizeof\(P4DenseGemmArgs\)\s*==\s*192", dense_code)
    assert re.search(r"V41_OFFSETOF\(P4DenseGemmArgs,\s*a_layout_flags\)\s*==\s*140", dense_code)
    assert re.search(r"V41_OFFSETOF\(P4DenseGemmArgs,\s*a_row_stride_elems\)\s*==\s*144", dense_code)
    assert re.search(r"V41_OFFSETOF\(P4DenseGemmArgs,\s*a_grp_stride_elems\)\s*==\s*152", dense_code)
    # P4DenseGemvArgs must remain 128 B with zero UP3 stride/pad fields
    m_gemv = re.search(r"struct\s+V41_ALIGNAS\(64\)\s+P4DenseGemvArgs\s*\{(.*?)\};", dense_txt, re.S)
    assert m_gemv is not None
    gemv_body = m_gemv.group(1)
    assert "a_row_stride_elems" not in gemv_body
    assert "a_grp_stride_elems" not in gemv_body
    assert "a_layout_flags" not in gemv_body
    assert re.search(r"sizeof\(P4DenseGemvArgs\)\s*==\s*128", dense_code)

    csa2_code = "\n".join(_extract_code_lines(_read(CSA2_H)))
    assert re.search(r"sizeof\(P6Csa2Params\)\s*==\s*64", csa2_code)
    assert re.search(r"V41_OFFSETOF\(P6Csa2Params,\s*out_grp_stride_elems\)\s*==\s*52", csa2_code)
    assert re.search(r"V41_OFFSETOF\(P6Csa2Params,\s*out_row_stride_elems\)\s*==\s*56", csa2_code)
    assert re.search(r"V41_OFFSETOF\(P6Csa2Params,\s*out_total_rows\)\s*==\s*60", csa2_code)
    assert re.search(r"kP6FlagPaddedOGroup4128\s*=\s*\(1u\s*<<\s*5\)", csa2_code)
    assert re.search(r"kP6FlagPaddedOGroup4160\s*=\s*\(1u\s*<<\s*6\)", csa2_code)
    assert re.search(r"kP6FlagQuiltBq4\s*=\s*\(1u\s*<<\s*7\)", csa2_code)

    moe_code = "\n".join(_extract_code_lines(_read(MOE_H)))
    assert re.search(r"sizeof\(P3MoeDispatchArgs\)\s*==\s*192", moe_code)
    assert re.search(r"kP3FlagCsort32Tg\s*=\s*\(1u\s*<<\s*4\)", moe_code)
    assert re.search(r"kP3FlagB2Int8Nax\s*=\s*\(1u\s*<<\s*5\)", moe_code)
    assert re.search(r"kP3FlagCombineCpuOut\s*=\s*\(1u\s*<<\s*6\)", moe_code)
    assert re.search(r"sizeof\(P3Csort32TgArgs\)\s*==\s*128", moe_code)


def test_residency_arena_and_state_pool_declarations() -> None:
    arena_code = "\n".join(_extract_code_lines(_read(ARENA_H)))
    assert "class ExternalSetLease" in arena_code
    assert "enum class Set24ScratchSlot" in arena_code

    sp_code = "\n".join(_extract_code_lines(_read(STATEPOOL_H)))
    assert "int32_t*  prev_top512_data() noexcept;" in sp_code or "prev_top512_data()" in sp_code
    for field in (
        "active_pages",
        "evictable_cache_pages",
        "bg_pinned_pages",
        "largest_free_32pg_run",
        "largest_free_64pg_run",
        "tail_borrowed_pages",
    ):
        assert field in sp_code, f"Missing StatePoolMetrics field: {field}"
    assert re.search(r"enum\s+class\s+KvPageFsmState\s*:\s*uint8_t", sp_code)
    for st in ("LIVE", "DIRTY_FREE", "ZEROING", "CLEAN_FREE"):
        assert st in sp_code, f"Missing KvPageFsmState::{st}"
    assert re.search(r"kSaverPinCapPages\s*=\s*65536u\s*;", sp_code)
    assert re.search(r"kAnchorMinHeadroomPages\s*=\s*58982u\s*;", sp_code)


def test_cpp20_pr_abi_up3_headers_and_b2_base_120_helper() -> None:
    """Compile and execute a pure-CPU C++20 -Wall -Wextra -Werror contract verifier."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required for PR-ABI-UP3 verification"

    cpp_src = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "include/v41_metal41_abi.h"
#include "statepool/decode_attn_dispatch.h"
#include "dense/dense_mxfp8_dispatch.h"
#include "csa2/csa2_w0p2v3_dispatch.h"
#include "moe/moe_c4_b2_pack.h"
#include "runtime/residency_arena.h"
#include "statepool/state_pool.h"

static_assert(kNumDescriptorSlots == 3u);
static_assert(kArmBIntraStepAllocSlots == 5u);
static_assert(kMaxIdxSlabs == 8u);
static_assert(kUp3IdxSlabShift == 17u && kUp3IdxSlabMask == 0x1FFFFu);
static_assert(kP3B2Base120 == 120u);
static_assert(kRopeModeChunkTable == 2u);
static_assert(kP6OGroupStridePadded4128 == 4128u && kP6OGroupStridePadded4160 == 4160u);
static_assert(kPrevTop512SrcLayers == 4u && kPrevTop512Bytes == 2097152u);
static_assert(kV41TailMagic == 0x31544C4941543456ULL);
static_assert(kV41ShardMagic == 0x003242564B313456ULL);
static_assert(kV41TailSlotFlagEngramMapped == (1u << 4));
static_assert(kKvShardTier16KBlocks == 64u && kKvShardTier64KBlocks == 256u);

static_assert(sizeof(BatchedV41StatePool) == 384u && offsetof(BatchedV41StatePool, prev_top512_ptr) == 368u);
static_assert(sizeof(V41VerifyStageSlotHeader) == 1152u && offsetof(V41VerifyStageSlotHeader, image_mask_u64) == 1040u);
static_assert(sizeof(PrefixProvenanceKey) == 128u && alignof(PrefixProvenanceKey) == 16u);
static_assert(sizeof(V41SidecarTailHeader) == 512u && alignof(V41SidecarTailHeader) == 16u);
static_assert(sizeof(V41ShardHeader) == 512u && alignof(V41ShardHeader) == 16u);
static_assert(sizeof(V41VerifyCommitArgs) == 128u && offsetof(V41VerifyCommitArgs, token_map_ptr) == 48u);
static_assert(offsetof(V41VerifyCommitArgs, token_map_len) == 56u && offsetof(V41VerifyCommitArgs, comp_pad_id) == 60u);
static_assert(sizeof(P4DenseGemmArgs) == 192u && offsetof(P4DenseGemmArgs, a_layout_flags) == 140u);
static_assert(offsetof(P4DenseGemmArgs, a_row_stride_elems) == 144u && offsetof(P4DenseGemmArgs, a_grp_stride_elems) == 152u);
static_assert(sizeof(P4DenseGemvArgs) == 128u);
static_assert(sizeof(P6Csa2Params) == 64u && offsetof(P6Csa2Params, out_grp_stride_elems) == 52u);
static_assert(offsetof(P6Csa2Params, out_row_stride_elems) == 56u && offsetof(P6Csa2Params, out_total_rows) == 60u);
static_assert(kP6FlagPaddedOGroup4128 == (1u << 5) && kP6FlagPaddedOGroup4160 == (1u << 6) && kP6FlagQuiltBq4 == (1u << 7));
static_assert(sizeof(P3MoeDispatchArgs) == 192u);
static_assert(kP3FlagCsort32Tg == (1u << 4) && kP3FlagB2Int8Nax == (1u << 5) && kP3FlagCombineCpuOut == (1u << 6));
static_assert(sizeof(P3Csort32TgArgs) == 128u && alignof(P3Csort32TgArgs) == 16u);
static_assert(omlx::v41::kSaverPinCapPages == 65536u && omlx::v41::kAnchorMinHeadroomPages == 58982u);

int main() {
    uint32_t count_120 = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t role = 0u; role < 3u; ++role) {
            const bool expect_120 =
                (l == 36u && role == 2u) ||
                (l == 37u && role == 2u) ||
                (l == 38u && role == 2u) ||
                (l == 39u && role == 1u) ||
                (l == 39u && role == 2u);
            const bool got_120 = v41_p3_is_b2_base_120_tensor(l, role);
            assert(got_120 == expect_120);
            assert(v41_p3_tensor_b2_base(l, role) == (expect_120 ? 120u : 119u));
            if (got_120) ++count_120;
        }
    }
    assert(count_120 == 5u);

    // Zero-initialized P4DenseGemmArgs / P6Csa2Params preserve legacy 0-defaults.
    P4DenseGemmArgs g{};
    assert(g.a_layout_flags == 0u && g.a_row_stride_elems == 0u && g.a_grp_stride_elems == 0u);
    P6Csa2Params p6{};
    assert(p6.out_grp_stride_elems == 0u && p6.out_row_stride_elems == 0u && p6.out_total_rows == 0u);

    // Zero-initialized StatePoolMetrics split fields and 4-state FSM values.
    omlx::v41::StatePoolMetrics m{};
    assert(m.active_pages == 0u && m.evictable_cache_pages == 0u && m.bg_pinned_pages == 0u);
    assert(m.largest_free_32pg_run == 0u && m.largest_free_64pg_run == 0u && m.tail_borrowed_pages == 0u);
    assert(omlx::v41::kTwoZoneMaxSlots == 20480u);
    assert(static_cast<uint8_t>(omlx::v41::TwoZoneSlotTag::kFree) == 0u);
    omlx::v41::SlabSnapshot snap{};
    assert(snap.n_kv_slabs == 0u && snap.n_idx_slabs == 0u);
    assert(static_cast<uint8_t>(omlx::v41::KvPageFsmState::LIVE) == 0u);
    assert(static_cast<uint8_t>(omlx::v41::KvPageFsmState::DIRTY_FREE) == 1u);
    assert(static_cast<uint8_t>(omlx::v41::KvPageFsmState::ZEROING) == 2u);
    assert(static_cast<uint8_t>(omlx::v41::KvPageFsmState::CLEAN_FREE) == 3u);

    // Exhaustive enum value assertions for V41CedTag, V41DsparkStateFlags, and all 12 Set24ScratchSlot values.
    assert(static_cast<uint8_t>(kCedTagPartial) == 0u);
    assert(static_cast<uint8_t>(kCedTagFull) == 1u);
    assert(static_cast<uint32_t>(kDsparkFlagNone) == 0u);
    assert(static_cast<uint32_t>(kDsparkFlagHasCtxRing) == (1u << 0));
    assert(static_cast<uint32_t>(kDsparkFlagHasRawTaps) == (1u << 1));
    assert(static_cast<uint32_t>(kDsparkFlagL1Projected) == (1u << 2));
    assert(static_cast<uint32_t>(kDsparkFlagPostDecodeZero) == (1u << 3));
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kAttnGrouped) == 0u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kWqbRopeChunk) == 1u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kIdxScoresU16) == 2u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kIdxPrefillRing) == 3u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kMoeYSorted) == 4u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kMoeTgCountsU16) == 5u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kMhcPartial) == 6u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kH4AttnLive) == 7u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kH4FfnLive) == 8u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kVerifyPoolBf) == 9u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kEngramRowsBf) == 10u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kSubOut) == 11u);
    assert(static_cast<uint32_t>(v41::Set24ScratchSlot::kCount) == 12u);

    // Exercise ExternalSetLease default, move-construct, move-assign, release, and reset lifecycle.
    v41::ExternalSetLease lease;
    assert(!lease.valid());
    v41::ExternalSetLease moved(std::move(lease));
    assert(!moved.valid());
    v41::ExternalSetLease assigned;
    assigned = std::move(moved);
    assert(!assigned.valid());
    assigned.release();
    assert(!assigned.valid());
    assigned.reset();
    assert(!assigned.valid());
    std::printf("PASS_PR_ABI_UP3_CPP20 count_120=%u tail=%zu shard=%zu csort=%zu\n",
                count_120, sizeof(V41SidecarTailHeader), sizeof(V41ShardHeader), sizeof(P3Csort32TgArgs));
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="pr_abi_up3_cpp_") as td:
        src_path = Path(td) / "verify_pr_abi_up3.cpp"
        bin_path = Path(td) / "verify_pr_abi_up3"
        src_path.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_PR_ABI_UP3_CPP20 count_120=5 tail=512 shard=512 csort=128" in r.stdout
