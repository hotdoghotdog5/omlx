# SPDX-License-Identifier: MIT
"""Pure-CPU Linux proof-fleet-safe verification of PR-ABI-UP6 (UP-6 v3 Foundation Prerequisite).

ZERO macOS-only .so, Metal GPU, ANE, or MLX imports:
  1. Verifies Python EXPECTED_ABI_CONSTANTS additions for PR-ABI-UP6.
  2. Compiles and runs a standalone C++20 -Wall -Wextra -Werror ABI verifier checking
     every new/updated struct size, alignment, offsetof, magic constant, and helper.
  3. Verifies 0 remaining hardcoded kMaxBatch page_table strides across p1/p2/p5/p8 & state_pool.h,
     no w3_row_norms_fp8 in MoeSparsePtrs, Set 22' sync in residency_arena.{h,mm} + abi.h,
     and 256 B ArgRingBump slot coverage for P3MoeDispatchArgs / P3B1DispatchArgs.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from omlx.patches.deepseek_v41 import metal41_engine

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def test_python_expected_abi_constants_up6() -> None:
    exp = metal41_engine.EXPECTED_ABI_CONSTANTS
    assert exp["sizeof_P3MoeDispatchArgs"] == 256
    assert exp["sizeof_P3B1DispatchArgs"] == 256
    assert exp["sizeof_MoeSparsePtrs"] == 128
    assert exp["sizeof_B2KOuterDirHeader"] == 64
    assert exp["sizeof_P5Bw1Params"] == 64
    assert exp["sizeof_P5MergePairParams"] == 32
    assert exp["kDenseBf16GateW"] == (1 << 4)
    assert exp["kP3B2KOuterDirMagic"] == 0x324B3431


def test_cpp20_pr_abi_up6_structs_offsets_and_helpers() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler (clang++ or g++) is required for ABI contract test"

    cpp_src = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "include/v41_metal41_abi.h"
#include "moe/moe_c4_b2_pack.h"
#include "statepool/state_pool.h"
#include "statepool/decode_attn_dispatch.h"
#include "indexer/indexer_w0p1v2_dispatch.h"
#include "mhc/mhc_gate_multiseq_dispatch.h"
#include "runtime/v41_integrated_forward.h"

// LayerWeightPtrs & kDenseBf16GateW
static_assert(kDenseBf16GateW == (1u << 4), "kDenseBf16GateW must be bit 4");
static_assert(sizeof(LayerWeightPtrs) == 512u && alignof(LayerWeightPtrs) == 128u, "LayerWeightPtrs 512 B");
static_assert(offsetof(LayerWeightPtrs, c4_exp_base_w2) == 452u, "c4_exp_base_w2 @ 452");
static_assert(offsetof(LayerWeightPtrs, moe_scale_mode_w2) == 453u, "moe_scale_mode_w2 @ 453");
static_assert(offsetof(LayerWeightPtrs, _reserved) == 456u, "_reserved @ 456");
static_assert(offsetof(LayerWeightPtrs, _reserved[0]) == 456u, "MoeSparsePtrs* @ _reserved[0] (456)");
static_assert(offsetof(LayerWeightPtrs, _reserved[4]) == 488u, "dv_dense_slab_ptr @ _reserved[4] (488)");

// Extended V41MoeScaleMode
static_assert(kMoeScaleB2BaseNt == 4u && kMoeScaleB2BaseRow2Bit == 5u && kMoeScaleB2KOuter14K2 == 6u, "UP-6 Track A modes");
static_assert(kMoeScaleP11_7b_TB2 == 7u && kMoeScaleP12_11b_TB2 == 8u, "UP-6 Track B modes");
static_assert(kMoeScaleC4ExplicitNibble == 0x0Fu, "nibble sentinel 0x0F");

// B2KOuterDirHeader ("14K2") & MoeSparsePtrs (128 B)
static_assert(kP3B2KOuterDirMagic == 0x324B3431u, "14K2 magic");
static_assert(sizeof(B2KOuterKgEntry) == 8u && alignof(B2KOuterKgEntry) == 8u, "B2KOuterKgEntry 8 B");
static_assert(sizeof(B2KOuterDirHeader) == 64u && alignof(B2KOuterDirHeader) == 64u, "B2KOuterDirHeader 64 B");
static_assert(sizeof(MoeSparsePtrs) == 128u && alignof(MoeSparsePtrs) == 64u, "MoeSparsePtrs 128 B");
static_assert(offsetof(MoeSparsePtrs, w2_col_norms_fp8) == 64u, "w2_col_norms_fp8 @ 64");
static_assert(offsetof(MoeSparsePtrs, tau_layer) == 96u, "tau_layer @ 96");
static_assert(offsetof(MoeSparsePtrs, sparse_flags) == 100u, "sparse_flags @ 100");
static_assert(offsetof(MoeSparsePtrs, k_split_n) == 104u, "k_split_n @ 104");

// DsparkWeightPtrs::dspark_num_experts_per_layer[4]
static_assert(sizeof(DsparkWeightPtrs) == 512u && alignof(DsparkWeightPtrs) == 128u, "DsparkWeightPtrs 512 B");
static_assert(offsetof(DsparkWeightPtrs, dspark_num_experts_per_layer) == 168u, "dspark_num_experts_per_layer @ 168");

// P3MoeDispatchArgs & P3B1DispatchArgs bumped 192 -> 256 B
static_assert(sizeof(P3MoeDispatchArgs) == 256u && alignof(P3MoeDispatchArgs) == 64u, "P3MoeDispatchArgs 256 B");
static_assert(offsetof(P3MoeDispatchArgs, c4_exp_base) == 176u, "P3MoeDispatchArgs::c4_exp_base @ 176");
static_assert(offsetof(P3MoeDispatchArgs, flags) == 184u, "P3MoeDispatchArgs::flags @ 184");
static_assert(offsetof(P3MoeDispatchArgs, w13_base_tbl_ptr) == 192u, "P3MoeDispatchArgs::w13_base_tbl_ptr @ 192");
static_assert(offsetof(P3MoeDispatchArgs, w2_base_tbl_ptr) == 200u, "P3MoeDispatchArgs::w2_base_tbl_ptr @ 200");
static_assert(offsetof(P3MoeDispatchArgs, hq_scales_ptr) == 208u, "P3MoeDispatchArgs::hq_scales_ptr @ 208");
static_assert(offsetof(P3MoeDispatchArgs, hq_active_mask_ptr) == 216u, "P3MoeDispatchArgs::hq_active_mask_ptr @ 216");
static_assert(offsetof(P3MoeDispatchArgs, moe_sparse_ptrs) == 224u, "P3MoeDispatchArgs::moe_sparse_ptrs @ 224");
static_assert(offsetof(P3MoeDispatchArgs, scale_mode_w13) == 232u, "P3MoeDispatchArgs::scale_mode_w13 @ 232");
static_assert(offsetof(P3MoeDispatchArgs, scale_mode_w2) == 236u, "P3MoeDispatchArgs::scale_mode_w2 @ 236");
static_assert(offsetof(P3MoeDispatchArgs, hq_sc_stride) == 240u, "P3MoeDispatchArgs::hq_sc_stride @ 240");
static_assert(offsetof(P3MoeDispatchArgs, pad_bk_w) == 244u, "P3MoeDispatchArgs::pad_bk_w @ 244");

static_assert(sizeof(P3B1DispatchArgs) == 256u && alignof(P3B1DispatchArgs) == 64u, "P3B1DispatchArgs 256 B");
static_assert(offsetof(P3B1DispatchArgs, c4_exp_base) == 152u, "P3B1DispatchArgs::c4_exp_base @ 152");
static_assert(offsetof(P3B1DispatchArgs, num_experts) == 164u, "P3B1DispatchArgs::num_experts @ 164");
static_assert(offsetof(P3B1DispatchArgs, flags) == 168u, "P3B1DispatchArgs::flags @ 168");
static_assert(offsetof(P3B1DispatchArgs, scale_mode_w13) == 172u, "P3B1DispatchArgs::scale_mode_w13 @ 172");
static_assert(offsetof(P3B1DispatchArgs, scale_mode_w2) == 176u, "P3B1DispatchArgs::scale_mode_w2 @ 176");
static_assert(offsetof(P3B1DispatchArgs, hq_sc_stride) == 180u, "P3B1DispatchArgs::hq_sc_stride @ 180");
static_assert(offsetof(P3B1DispatchArgs, k_split_b1) == 184u, "P3B1DispatchArgs::k_split_b1 @ 184");
static_assert(offsetof(P3B1DispatchArgs, w13_base_tbl_ptr) == 192u, "P3B1DispatchArgs::w13_base_tbl_ptr @ 192");
static_assert(offsetof(P3B1DispatchArgs, moe_sparse_ptrs) == 224u, "P3B1DispatchArgs::moe_sparse_ptrs @ 224");

// SplitZip-12b tile_esc_off count matches 64x64 tile grid
static_assert(kHeadSz12TileEscOffCount == (kVocabSize / 64u) * (kDim / 64u) + 1u, "tile_esc_off 64x64 grid");

// P5 BW1 & MergePair structs
static_assert(sizeof(P5Bw1Params) == 64u && alignof(P5Bw1Params) == 16u, "P5Bw1Params 64 B");
static_assert(sizeof(P5MergePairParams) == 32u && alignof(P5MergePairParams) == 16u, "P5MergePairParams 32 B");

// Zero-growth max_batch reuse checks
static_assert(sizeof(V41DecodeAttnArgs) == 384u, "V41DecodeAttnArgs 384 B");
static_assert(sizeof(V41VerifyFusedUnpackArgs) == 384u, "V41VerifyFusedUnpackArgs 384 B");
static_assert(sizeof(V41PageAppendArgs) == 256u, "V41PageAppendArgs 256 B");
static_assert(sizeof(P8MultiSeqSwaParams) == 32u, "P8MultiSeqSwaParams 32 B");

int main() {
    // 1. v41_decode_moe_scale_mode_w2_ext exhaustive check
    for (uint32_t w13 = 0u; w13 <= 8u; ++w13) {
        assert(v41_decode_moe_scale_mode_w2_ext(uint8_t(w13), 0u) == uint8_t(w13));
        for (uint32_t w2 = 0u; w2 < 255u; ++w2) {
            assert(v41_decode_moe_scale_mode_w2_ext(uint8_t(w13), uint8_t(1u + w2)) == uint8_t(w2));
        }
    }

    // 2. ModelTopologyConfig per-layer MTP expert defaults
    v41::ModelTopologyConfig topo{};
    for (uint32_t m = 0u; m < kDsparkNumLayers; ++m) {
        assert(topo.dspark_num_experts_per_layer[m] == kDsparkNumExperts);
    }

    // 3. page_table_offset / win_ring_byte_offset respect max_batch and default to kMaxBatch
    const size_t pt_default = omlx::v41::page_table_offset(2u, 5u, 17u);
    const size_t pt_256     = omlx::v41::page_table_offset(2u, 5u, 17u, 256u);
    const size_t pt_0       = omlx::v41::page_table_offset(2u, 5u, 17u, 0u);
    const size_t pt_32      = omlx::v41::page_table_offset(2u, 5u, 17u, 32u);
    assert(pt_default == pt_256 && pt_0 == pt_256);
    assert(pt_32 == ((size_t(2u) * 32u + 5u) * size_t(kMaxPagesPerSeq)) + 17u);

    const size_t wr_default = omlx::v41::win_ring_byte_offset(3u, 7u, 9u);
    const size_t wr_32      = omlx::v41::win_ring_byte_offset(3u, 7u, 9u, 32u);
    assert(wr_default == omlx::v41::win_ring_byte_offset(3u, 7u, 9u, 256u));
    assert(wr_32 == (((size_t(3u) * 32u + 7u) * size_t(kWinSize)) + 9u) * size_t(kWinRowBytes));

    // 4. P5VerifySharedArgs host struct usable and default-constructible
    omlx::v41::p5::P5VerifySharedArgs vsa{};
    assert(vsa.P_shared_rows == 0u);

    std::printf("PASS_PR_ABI_UP6_CPP20\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="pr_abi_up6_cpp_") as td:
        src_path = Path(td) / "verify_pr_abi_up6.cpp"
        bin_path = Path(td) / "verify_pr_abi_up6"
        src_path.write_text(cpp_src, encoding="utf-8")
        c = subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE_ROOT}", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        assert c.returncode == 0, f"C++20 compile failed:\n{c.stderr}\n{c.stdout}"
        r = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert r.returncode == 0, f"C++20 verifier failed:\n{r.stderr}\n{r.stdout}"
        assert "PASS_PR_ABI_UP6_CPP20" in r.stdout


def test_zero_hardcoded_kmaxbatch_page_table_strides() -> None:
    """Verify ZERO hardcoded kMaxBatch page_table or win_ring strides remain across p1/p2/p5/p8/state_pool.h."""
    targets = [
        NATIVE_ROOT / "statepool" / "state_pool.h",
        NATIVE_ROOT / "shaders" / "p1_barriers_common.metal",
        NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal",
        NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal",
        NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal",
    ]
    bad_hits: list[str] = []
    stride_pat = re.compile(
        r"(kv_src_idx|ks\b|pt_all|pt_slot|page_table|layer_idx).*kMaxBatch|kMaxBatch.*(kMaxPagesPerSeq|kWinSize)"
    )
    for path in targets:
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.split("//", 1)[0]
            if stride_pat.search(stripped):
                bad_hits.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not bad_hits, "Hardcoded kMaxBatch page_table/win_ring strides remain:\n" + "\n".join(bad_hits)


def _extract_kernel_body(src: str, kernel_name: str) -> str:
    m = re.search(rf"kernel\s+void\s+{re.escape(kernel_name)}\s*\(", src)
    assert m is not None, f"Metal kernel '{kernel_name}' not found"
    brace_start = src.find("{", m.end())
    assert brace_start != -1, f"Opening brace not found for '{kernel_name}'"
    depth = 0
    for i in range(brace_start, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[brace_start : i + 1]
    raise AssertionError(f"Unclosed brace for '{kernel_name}'")


def test_all_modified_metal_kernels_use_max_batch_and_bounds_guards() -> None:
    """Gate 1b parity contract: every touched p1/p2/p8 kernel strides & bounds-checks by mb (not kMaxBatch)."""
    p1 = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p8 = (NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")

    # p1 kernels
    for kname in (
        "v41_p1_attn_mid_norm_rope_pack",
        "v41_p1_prefill_append_pages",
        "v41_p1_prefill_gather_seq_kv",
        "v41_p1_prefill_gather_topk_compact",
        "v41_p1_verify_merge_staged_idx",
    ):
        body = _extract_kernel_body(p1, kname)
        assert "mb" in body, f"{kname} missing max_batch 'mb' stride variable"
        assert "slot_id < mb" in body or "slot >= mb" in body or "slot_id >= mb" in body or "sl < mb" in body, (
            f"{kname} missing slot < mb bounds guard"
        )

    # p2 kernels (decode, append, win_ring writers, fused unpack, commit)
    p2_decode_7 = (
        "v41_p2_reg_alu_sk",
        "v41_p2_reg_alu_b1_sk1_8sg",
        "v41_p2_reg_alu_b1_sk4_fused",
        "v41_p2_bk16_hg4_swa",
        "v41_p2_nax_h64_bk64",
        "v41_p2_bk128_vec_sk1",
        "v41_p2_a1_bk64_8sg_sk1",
    )
    for kname in (
        *p2_decode_7,
        "v41_p2_decode_write_win_ring",
        "v41_p2_prefill_write_win_ring_guarded",
        "v41_p2_append_page_row",
        "rt2_fused_paged_dedup_unpack_bf16",
        "v41_p2_commit_verify_accepted",
    ):
        body = _extract_kernel_body(p2, kname)
        assert "mb" in body, f"{kname} missing max_batch 'mb' stride variable"
        assert "size_t(kMaxBatch)" not in body and "(size_t)kMaxBatch" not in body, (
            f"{kname} still casts kMaxBatch for indexing"
        )
    for kname in p2_decode_7:
        body = _extract_kernel_body(p2, kname)
        assert "slot_id >= mb" in body, f"{kname} missing slot_id >= mb bounds guard"
        assert "slot_id >= kMaxBatch" not in body, f"{kname} still guards against kMaxBatch instead of mb"
        guard_idx = body.index("slot_id >= mb")
        slot_pos_idx = body.index("a.slot_pos[slot_id]")
        assert guard_idx < slot_pos_idx, f"{kname} indexes a.slot_pos[slot_id] before slot_id >= mb guard"
    unpack_body = _extract_kernel_body(p2, "rt2_fused_paged_dedup_unpack_bf16")
    assert "if (slot_id >= mb) return;" in unpack_body
    wr_dec_body = _extract_kernel_body(p2, "v41_p2_decode_write_win_ring")
    assert "if (slot_id >= mb) return;" in wr_dec_body
    wr_pre_body = _extract_kernel_body(p2, "v41_p2_prefill_write_win_ring_guarded")
    assert "if (slot_id >= mb) return;" in wr_pre_body

    # p8 kernels + helper
    swa_helper_idx = p8.index("static inline float p8_swa_load_kv(")
    swa_helper_body = p8[swa_helper_idx : p8.index("kernel void p8_multiseq_swa128_winring(", swa_helper_idx)]
    assert "if (slot >= mb) return 0.0f;" in swa_helper_body
    assert "size_t(mb)" in swa_helper_body
    p8_swa_body = _extract_kernel_body(p8, "p8_multiseq_swa128_winring")
    assert "if (sl < mb && sp_raw >= 0)" in p8_swa_body
    p8_wr_body = _extract_kernel_body(p8, "p8_multiseq_write_winring")
    assert "if (slot >= mb || sp_raw < 0) return;" in p8_wr_body
    assert "size_t(mb)" in p8_wr_body


def test_abi_up6_invariants_and_set22_prime_sync() -> None:
    abi_h = (NATIVE_ROOT / "include" / "v41_metal41_abi.h").read_text(encoding="utf-8")
    m_msp = re.search(r"struct V41_ALIGNAS\(64\) MoeSparsePtrs \{.*?\};", abi_h, flags=re.S)
    assert m_msp is not None
    msp_code = "\n".join(line.split("//", 1)[0] for line in m_msp.group(0).splitlines())
    assert "w3_row_norms_fp8" not in msp_code

    assert "(kVocabSize / 64u) * (kDim / 64u) + 1u" in abi_h
    assert "Set  22'" in abi_h
    assert "Spare Set 23" in abi_h

    ra_h = (NATIVE_ROOT / "runtime" / "residency_arena.h").read_text(encoding="utf-8")
    ra_mm = (NATIVE_ROOT / "runtime" / "residency_arena.mm").read_text(encoding="utf-8")
    assert "kIdxStateMergedSetId = ::kIdxStateMergedSetId" in ra_h
    assert "kIdxSetId = ::kIdxStateMergedSetId" in ra_h
    assert "make_canonical_v3_plan" in ra_h
    assert "ResidencySlabPlan ResidencyArena::make_canonical_v3_plan(" in ra_mm
    assert "p.entries[kIdxStateMergedSetId]" in ra_mm
    assert "validate_group(idx_slabs, kIdxStateMergedSetId)" in ra_mm

    da_h = (NATIVE_ROOT / "statepool" / "decode_attn_dispatch.h").read_text(encoding="utf-8")
    da_mm = (NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm").read_text(encoding="utf-8")
    assert "uint32_t max_batch;" in da_h
    assert "run_prefill_win_ring_guarded_sync" in da_mm
    assert "run_decode_win_ring_write_sync" in da_mm
    assert da_mm.count("args.max_batch    = impl_->pool->abi().max_batch;") == 2
    assert "a.max_batch      = sp_abi.max_batch;" in da_mm

    moe_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "size_t(args_slots) * 256u" in moe_mm
    assert "uint64_t(l) * 256ull" in moe_mm

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert exec_mm.count("ring.push_raw(nullptr, 256u, 64u)") >= 7
    assert exec_mm.count("da.max_batch = sp_abi.max_batch;") >= 2
    assert "pwa.max_batch = sp_abi.max_batch;" in exec_mm
    assert "profile_b1_stages" in exec_mm
    assert "dspark_n_routed_experts_per_layer" in exec_mm
    assert "dspark_num_experts_per_layer" in exec_mm


def test_audit_real_code_r22_coverage(tmp_path: Path) -> None:
    """Exercise every branch of check_r22_pr_abi_up6_max_batch_and_structs (clean + synthetic violations)."""
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    audit = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = audit
    spec.loader.exec_module(audit)

    # 1. Clean repo -> 0 findings
    assert audit.check_r22_pr_abi_up6_max_batch_and_structs(REPO_ROOT) == []

    # 2. Missing files -> 0 findings safely
    assert audit.check_r22_pr_abi_up6_max_batch_and_structs(tmp_path) == []

    # 3. Synthetic violations across all 3 sections (shader stride, abi.h, moe_c4_b2_pack.h)
    sh_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "shaders"
    inc_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "include"
    moe_dir = tmp_path / "omlx" / "native" / "deepseek_v41_metal41" / "moe"
    sh_dir.mkdir(parents=True)
    inc_dir.mkdir(parents=True)
    moe_dir.mkdir(parents=True)

    (sh_dir / "p2_decode_attn_bk64.metal").write_text(
        "size_t off = (size_t)a.layer_idx * (size_t)kMaxBatch * (size_t)kWinSize;\n",
        encoding="utf-8",
    )
    (inc_dir / "v41_metal41_abi.h").write_text(
        "struct V41_ALIGNAS(64) MoeSparsePtrs {\n"
        "    uint64_t w3_row_norms_fp8;\n"
        "};\n",
        encoding="utf-8",
    )
    (moe_dir / "moe_c4_b2_pack.h").write_text(
        "static_assert(sizeof(P3MoeDispatchArgs) == 192);\n",
        encoding="utf-8",
    )

    findings = audit.check_r22_pr_abi_up6_max_batch_and_structs(tmp_path)
    # 1 stride + 6 missing abi.h + 1 w3_row_norms_fp8 + 2 missing moe_c4_b2_pack.h == 10
    assert len(findings) == 10
    assert all(f.rule == "R22_PR_ABI_UP6_MAX_BATCH_AND_STRUCTS" for f in findings)
