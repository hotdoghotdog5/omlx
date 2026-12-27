#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Pillar NP-3 (ZERO GPU/Metal/ANE execution)."""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
SDK_PATH = pathlib.Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")


def test_np3_cpp_headers_and_routing() -> None:
    """Compile and execute pure-C++20 tests against real NP-3 shared headers (-Wall -Wextra -Werror)."""
    src = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <set>
#include "v41_metal41_abi.h"
#include "../statepool/decode_attn_dispatch.h"
#include "../csa2/csa2_w0p2v3_dispatch.h"
#include "../runtime/step_dispatcher.h"

// Exact C++20 mirror of p2_decode_attn_bk64.metal rt2_compute_union_base + H5 -(r_cand+2)
struct ZkcSimOut {
    bool all_fit = false;
    uint32_t total_u = 0;
    std::vector<uint32_t> full_base;
    std::vector<std::vector<uint32_t>> mb_bases;
    uint32_t ind[kVerifyZkcIndSlots][3]{};
};

static ZkcSimOut run_union_base_sim(
    const std::vector<uint32_t>& union_cnt,
    const std::vector<uint32_t>& mb_starts,
    const std::vector<uint32_t>& mb_lens,
    const std::vector<uint32_t>& mb_qs,
    uint32_t pool_cap,
    uint32_t max_u_per_seq,
    bool zkc_c_enabled = true)
{
    ZkcSimOut out;
    const uint32_t B = static_cast<uint32_t>(union_cnt.size());
    out.full_base.assign(B + 1u, 0u);
    uint32_t acc = 0u, max_u_all = 0u, total_q = 0u;
    for (uint32_t i = 0u; i < B; ++i) {
        out.full_base[i] = acc;
        uint32_t c = union_cnt[i];
        if (max_u_per_seq > 0u) c = std::min(c, max_u_per_seq);
        max_u_all = std::max(max_u_all, c);
        acc += c;
    }
    out.full_base[B] = acc;
    out.total_u = acc;
    const size_t n_mb = mb_starts.size();
    assert(n_mb <= kVerifyZkcMaxMicrobatches);
    const bool cap_fits = (pool_cap == 0u) || (acc <= pool_cap);
    out.all_fit = (zkc_c_enabled || n_mb == 0u) ? cap_fits : false;
    for (uint32_t q : mb_qs) total_q += q;

    out.ind[kVerifyZkcIndFastUnpack][0] = (out.all_fit && max_u_all > 0u && B > 0u) ? ((max_u_all + 3u) >> 2) : 0u;
    out.ind[kVerifyZkcIndFastUnpack][1] = (out.all_fit && max_u_all > 0u && B > 0u) ? B : 0u;
    out.ind[kVerifyZkcIndFastUnpack][2] = (out.all_fit && max_u_all > 0u && B > 0u) ? 1u : 0u;
    out.ind[kVerifyZkcIndFastAttn][0]   = (out.all_fit && total_q > 0u) ? 2u : 0u;
    out.ind[kVerifyZkcIndFastAttn][1]   = (out.all_fit && total_q > 0u) ? total_q : 0u;
    out.ind[kVerifyZkcIndFastAttn][2]   = (out.all_fit && total_q > 0u) ? 1u : 0u;

    out.mb_bases.resize(n_mb);
    for (size_t g = 0; g < n_mb; ++g) {
        const uint32_t b0 = mb_starts[g], bl = mb_lens[g];
        out.mb_bases[g].assign(bl + 1u, 0u);
        uint32_t m_acc = 0u, max_u_g = 0u;
        for (uint32_t i = 0u; i < bl; ++i) {
            out.mb_bases[g][i] = m_acc;
            uint32_t c = union_cnt[b0 + i];
            if (max_u_per_seq > 0u) c = std::min(c, max_u_per_seq);
            max_u_g = std::max(max_u_g, c);
            m_acc += c;
        }
        out.mb_bases[g][bl] = m_acc;
        const bool active_u = (!out.all_fit && max_u_g > 0u && bl > 0u);
        const bool active_a = (!out.all_fit && mb_qs[g] > 0u);
        out.ind[kVerifyZkcIndMbUnpackBase + g][0] = active_u ? ((max_u_g + 3u) >> 2) : 0u;
        out.ind[kVerifyZkcIndMbUnpackBase + g][1] = active_u ? bl : 0u;
        out.ind[kVerifyZkcIndMbUnpackBase + g][2] = active_u ? 1u : 0u;
        out.ind[kVerifyZkcIndMbAttnBase + g][0]   = active_a ? 2u : 0u;
        out.ind[kVerifyZkcIndMbAttnBase + g][1]   = active_a ? mb_qs[g] : 0u;
        out.ind[kVerifyZkcIndMbAttnBase + g][2]   = active_a ? 1u : 0u;
    }
    return out;
}

static void check_h5_sentinel_and_edge_cases() {
    // Verify -(r_cand + 2) disjoint from -1 across all r_cand in [0..63] and injective
    std::set<int32_t> seen;
    for (uint32_t r = 0u; r < 64u; ++r) {
        const int32_t s = -static_cast<int32_t>(r + 2u);
        assert(s <= -2 && s >= -65);
        assert(s != -1);
        assert(seen.insert(s).second);
        const uint32_t dec = static_cast<uint32_t>(-(s + 2));
        assert(dec == r);
    }
    // Verify legacy -(0 + 1) collides with -1
    assert(-static_cast<int32_t>(0u + 1u) == -1);
}

static void check_mode1_branch_selection() {
    using namespace omlx::v41::csa2;
    // L0..L1 (ratio==0) stay on V3_SHORT even with ced_exact_invariance=true
    assert(select_csa2_branch_v25(0, 0, 0, false) == kP6BranchShortUnpacked);
    assert(select_csa2_branch_v25(0, 0, 0, true) == kP6BranchShortUnpacked);
    assert(select_csa2_branch_v25(1, 0, 512, true) == kP6BranchShortUnpacked);
    // Normal P <= 256K uses V3_SHORT (1.06x-1.76x faster than MODE1 per W0-S2-MODE1!)
    assert(select_csa2_branch_v25(1, 1024, 512, false) == kP6BranchShortUnpacked);
    assert(select_csa2_branch_v25(1, 262144, 512, false) == kP6BranchShortUnpacked);
    // P > 256K OR ced_exact_invariance=true uses MODE1 (V3_64H_PACKED)
    assert(select_csa2_branch_v25(1, 262145, 512, false) == kP6Branch64HPacked);
    assert(select_csa2_branch_v25(2, 524288, 512, false) == kP6Branch64HPacked);
    assert(select_csa2_branch_v25(1, 1024, 512, true) == kP6Branch64HPacked);
    assert(select_csa2_branch_v25(2, 128, 512, true) == kP6Branch64HPacked);
    // Cross-pillar RT1-D3-18 / RT1-D2-12 invariant
    assert(p6_compact_topk_invariant_holds(kP6BranchShortUnpacked, false));
    assert(p6_compact_topk_invariant_holds(kP6BranchShortUnpacked, true));
    assert(p6_compact_topk_invariant_holds(kP6Branch64HPacked, false));
    assert(!p6_compact_topk_invariant_holds(kP6Branch64HPacked, true));
}

static void check_verify_sk_router() {
    assert(omlx::v41::select_verify_v3_short_sk(1u, 1u, 512u) == 1u);
    assert(omlx::v41::select_verify_v3_short_sk(41u, 1u, 512u) == 1u);
    assert(omlx::v41::select_verify_v3_short_sk(192u, 1u, 512u) == 1u);
    assert(omlx::v41::select_verify_v3_short_sk(512u, 1u, 512u) == 1u);
    for (uint32_t m = 2u; m <= 40u; ++m) {
        const uint32_t sk0 = omlx::v41::select_verify_v3_short_sk(m, 0u, 0u);
        const uint32_t sk1 = omlx::v41::select_verify_v3_short_sk(m, 1u, 512u);
        const uint32_t sk2 = omlx::v41::select_verify_v3_short_sk(m, 2u, 512u);
        assert(sk0 == 2u && m * sk0 <= 128u);
        assert(sk1 >= 3u && sk1 <= 10u && m * sk1 <= 128u);
        assert(sk2 == sk1);
    }
}

static void check_zkc_indirect_microbatching() {
    // 1) B=32 R=6 realistic U_b=1500 (sum=48,000 <= 65,536): all_fit=true -> fast_attn active, MBs all {0,0,0}!
    auto s1 = run_union_base_sim(std::vector<uint32_t>(32, 1500u), {0u, 21u}, {21u, 11u}, {126u, 66u}, 65536u, 3072u);
    assert(s1.all_fit && s1.total_u == 48000u);
    assert(s1.ind[kVerifyZkcIndFastUnpack][1] == 32u);
    assert(s1.ind[kVerifyZkcIndFastAttn][1] == 192u);
    for (int g = 0; g < 2; ++g) {
        assert(s1.ind[kVerifyZkcIndMbUnpackBase + g][0] == 0u);
        assert(s1.ind[kVerifyZkcIndMbAttnBase + g][0] == 0u);
    }
    // 2) B=32 R=6 worst-case disjoint U_b=3072 (sum=98,304 > 65,536): all_fit=false -> zero clobber 2-MB fallback!
    auto s2 = run_union_base_sim(std::vector<uint32_t>(32, 3072u), {0u, 21u}, {21u, 11u}, {126u, 66u}, 65536u, 3072u);
    assert(!s2.all_fit && s2.total_u == 98304u);
    assert(s2.ind[kVerifyZkcIndFastUnpack][0] == 0u);
    assert(s2.ind[kVerifyZkcIndFastAttn][0] == 0u);
    assert(s2.ind[kVerifyZkcIndMbUnpackBase + 0][1] == 21u && s2.mb_bases[0].back() == 64512u);
    assert(s2.ind[kVerifyZkcIndMbUnpackBase + 1][1] == 11u && s2.mb_bases[1].back() == 33792u);
    assert(s2.mb_bases[0].back() <= 65536u && s2.mb_bases[1].back() <= 65536u);
    assert(s2.ind[kVerifyZkcIndMbAttnBase + 0][1] == 126u);
    assert(s2.ind[kVerifyZkcIndMbAttnBase + 1][1] == 66u);
    // 3) All U_b == 0: skip unpack completely, keep fast_attn active for window!
    auto s3 = run_union_base_sim(std::vector<uint32_t>(32, 0u), {0u, 21u}, {21u, 11u}, {126u, 66u}, 65536u, 3072u);
    assert(s3.all_fit && s3.ind[kVerifyZkcIndFastUnpack][0] == 0u && s3.ind[kVerifyZkcIndFastAttn][1] == 192u);
    // 4) 32 MiB Option C override on B=32 R=6 U_b=1500 (sum=48,000 > 32,768): 4 MBs fit cleanly!
    auto s4 = run_union_base_sim(std::vector<uint32_t>(32, 1500u), {0u, 10u, 20u, 30u}, {10u, 10u, 10u, 2u}, {60u, 60u, 60u, 12u}, 32768u, 3072u);
    assert(!s4.all_fit);
    for (int g = 0; g < 4; ++g) assert(s4.mb_bases[g].back() <= 32768u);
    // 5) 96 MiB R=12 B=32 U_b=2500 (sum=80,000 <= 98,304): single pass!
    auto s5 = run_union_base_sim(std::vector<uint32_t>(32, 2500u), {0u, 16u}, {16u, 16u}, {192u, 192u}, 98304u, 6144u);
    assert(s5.all_fit && s5.total_u == 80000u && s5.ind[kVerifyZkcIndFastAttn][1] == 384u);
    // 6) zkc_c_enabled == false with num_mb > 0 forces all_fit = false & activates multi-MB even when cap fits!
    auto s6 = run_union_base_sim(std::vector<uint32_t>(32, 1500u), {0u, 21u}, {21u, 11u}, {126u, 66u}, 65536u, 3072u, false);
    assert(!s6.all_fit);
    assert(s6.ind[kVerifyZkcIndFastUnpack][0] == 0u && s6.ind[kVerifyZkcIndFastAttn][0] == 0u);
    assert(s6.ind[kVerifyZkcIndMbUnpackBase + 0][1] == 21u && s6.ind[kVerifyZkcIndMbUnpackBase + 1][1] == 11u);
    assert(s6.ind[kVerifyZkcIndMbAttnBase + 0][1] == 126u && s6.ind[kVerifyZkcIndMbAttnBase + 1][1] == 66u);
}

int main() {
    static_assert(kVerifyStageCapM == 512u && kVerifyMetaCapM == 512u);
    static_assert(sizeof(V41VerifyUnionArgs) == 128u);
    static_assert(sizeof(V41VerifyUnionBaseArgs) == 128u);
    static_assert(sizeof(V41VerifyFusedUnpackArgs) == 384u);
    static_assert(sizeof(V41VerifyV3ShortParams) == 128u);
    static_assert(sizeof(V41VerifyV3ShortSkParams) == 128u);
    static_assert(sizeof(P6Mode1DirectPagedDesc) == 208u);
    static_assert(v41::kDefaultVerifyPoolRows == 65536u);
    static_assert(v41::kDefaultVerifyUnionIdxRows == 131072u);
    static_assert(omlx::v41::verify_all_verify_sk_bounds());
    assert(omlx::v41::csa2::select_csa2_branch(4, 128, 512) == kP6BranchShortUnpacked);
    assert(omlx::v41::csa2::select_csa2_branch(4, 300000, 512) == kP6Branch64HPacked);
    check_h5_sentinel_and_edge_cases();
    check_mode1_branch_selection();
    check_verify_sk_router();
    check_zkc_indirect_microbatching();
    std::printf("NP3_CPP_UNIT_TESTS_PASS\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp_path = pathlib.Path(td) / "np3_test.cpp"
        bin_path = pathlib.Path(td) / "np3_test"
        cpp_path.write_text(src)
        cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        assert cxx, "No C++20 compiler found (clang++/g++/c++)"
        cmd = [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
        if SDK_PATH.is_dir():
            cmd.extend(["-isysroot", str(SDK_PATH)])
        cmd.extend([f"-I{NATIVE_ROOT / 'include'}", str(cpp_path), "-o", str(bin_path)])
        subprocess.run(cmd, check=True)
        out = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        assert "NP3_CPP_UNIT_TESTS_PASS" in out.stdout


def test_step_dispatcher_41_buf_sync_and_sizes() -> None:
    """Verify step_dispatcher.mm contains all 41 omitted exec.mm buffers + union_base + zkc_ind + 3 size fixes."""
    sd_text = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text()
    required_bufs = [
        "verify_raw_kv", "verify_raw_gate",
        "verify_union_idx", "verify_union_qmask", "verify_union_cnt",
        "verify_scratch_k", "verify_scratch_m", "verify_win_bf", "verify_pool_bf",
        "verify_topk_u32", "verify_tree_mask_u64", "verify_tree_depth_u16",
        "verify_seq_offsets", "verify_seq_lens", "verify_vis_per_q",
        "verify_union_base", "verify_zkc_ind",
        "head_blk_max_val", "head_blk_max_idx", "head_blk_sum_exp",
        "head_out_tok", "head_out_max", "head_out_lse",
        "dspark_seed_toks", "dspark_draft_toks", "dspark_draft_lse", "dspark_draft_logp",
        "dspark_mk_embed_hist", "dspark_conf_logits", "dspark_conf_probs", "dspark_base_logits",
        "dspark_draft_kv", "dspark_main_in", "dspark_main_x", "dspark_main_kv",
        "dspark_row_offsets", "dspark_acc_src_mrow", "dspark_draft_tok_ids",
        "dspark_draft_row_offs", "dspark_tok_to_batch", "dspark_tok_pos",
        "dspark_h_pre_bf", "dspark_h_norm_bf",
    ]
    missing = [b for b in required_bufs if f'add("{b}"' not in sd_text]
    assert not missing, f"step_dispatcher.mm missing buffers: {missing}"
    # Check partial_kv/gate fixed to [max_rows_m, kNumRatio2SrcLayers, kHeadDim] FP32 (NOT max_slots * 2)
    assert "max_slots) * kNumRatio2SrcLayers * 2ULL" not in sd_text
    assert "kStageMaxSlots) * kNumRatio2SrcLayers * 2ULL" not in sd_text
    assert "max_rows_m) * kNumRatio2SrcLayers * kHeadDim * sizeof(float)" in sd_text
    # Check ZKC-A decoupled unshrunk verify_union_idx
    assert "kDefaultVerifyUnionIdxRows" in sd_text


def test_python_mcap512_blockers_cleared() -> None:
    """Verify mtp.py and head.py clear all M_cap=512 blockers (#2, #8, #9)."""
    mtp_text = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py").read_text()
    head_text = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "head.py").read_text()
    ast.parse(mtp_text)
    ast.parse(head_text)
    assert "return 1 <= int(rows) <= 512" in mtp_text
    assert "return 1 <= int(rows) <= 256" not in mtp_text
    assert "b_n >= 16 and b_n * w > 192" not in mtp_text
    assert "b_n >= 16 and tot_n > 192" not in mtp_text
    assert "and 1 <= nq <= 512" in head_text
    assert "and 1 <= nq <= 256" not in head_text
    # Check mtp_verify_rows_ok allows B=32, w=16 (512 rows) logically via source AST method check
    assert re.search(r"def _omlx_mtp_max_verify_rows\(self\):[\s\S]*?return 512", mtp_text)


def test_no_skp_reintroduced_and_no_bfloat_pluseq() -> None:
    """Verify SK-P stays permanently pruned and zero bfloat += bugs exist in P2/P6."""
    for rel in (
        "shaders/p2_decode_attn_bk64.metal",
        "shaders/p6_csa2_w0p2v3.metal",
    ):
        txt = (NATIVE_ROOT / rel).read_text()
        assert "packed_paged_sk_sd2" not in txt, f"Pruned SK-P found in {rel}"
        assert not re.search(r"\bbfloat\b[^\n;]*\+=", txt), f"bfloat += found in {rel}"


def test_exec_wiring_invariants() -> None:
    """Verify all NP-3 runtime wires are present in exec.mm and v41_metal41_ext.mm."""
    exec_text = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    ext_text = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text()
    assert "int32_t prev_verify_kv_src = -1;" in exec_text
    assert "if (has_verify_tree && req.tree_depths.size() != M)" in exec_text
    assert "requires tree_depths.size() == M (H5 invariant)" in exec_text
    head_text = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    assert "ranges_overlap(params_chunk0_gpu_addr, params_chunk1_gpu_addr, plen)" in head_text
    assert "ranges_overlap(params_chunk0_gpu_addr, params_gpu_addr, plen)" in head_text
    assert "ranges_overlap(params_chunk1_gpu_addr, params_gpu_addr, plen)" in head_text
    csa2_text = (NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm").read_text()
    assert "addrs.window_packed == 0ULL" in csa2_text
    assert "scratch.all_buffers = std::move(next_all_buffers);" in exec_text
    assert "kVerifyUnionPartitioned" in exec_text
    assert "kVerifyUnpackPartitioned" in exec_text
    assert "encode_verify_bf16_sk_sd2" in exec_text
    assert "encode_verify_compute_union_base" in exec_text
    assert "encode_p7_lm_head_fused_argmax_lse_mtl4" in exec_text
    assert "encode_unpack_only_mtl4" in exec_text
    assert "encode_attn_only_mtl4" in exec_text
    assert "select_csa2_branch_v25" in exec_text
    assert "p6_compact_topk_invariant_holds" in exec_text
    assert "shrink_p6_pool_if_hwm" in exec_text
    assert "shrink_verify_pool_if_hwm" in exec_text
    assert "if (impl.verify_stage_pending)" in exec_text
    assert exec_text.count("select_csa2_branch_v25(") >= 3
    assert "M_out <= kVerifyStageCapM" in exec_text
    assert "get_scratch_capacities" in exec_text
    assert "get_scratch_capacities" in ext_text
    assert "ced_exact_invariance" in ext_text
    assert "zkc_c_enabled" in ext_text
    assert "verify_pool_bf_rows_override" in ext_text
    p2_metal = (NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text()
    assert "a.zkc_c_enabled != 0u" in p2_metal
    assert "tg.tg_u[7] = pool_lim;" in p2_metal
    p6_metal = (NATIVE_ROOT / "shaders" / "p6_csa2_w0p2v3.metal").read_text()
    assert "prm.window % int(kP6PackedBK)" in p6_metal
    csa2_mm = (NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm").read_text()
    assert "validate_mode1_dispatch_contract" in csa2_mm
    sd_mm = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text()
    assert "compute_verify_stage_buffer_bytes" in sd_mm
    for rel, sym in (
        ("codecs/head_embed_engram_dispatch.mm", "encode_p7_lm_head_fused_argmax_lse_mtl4"),
        ("csa2/csa2_w0p2v3_dispatch.mm", "encode_unpack_only_mtl4"),
        ("csa2/csa2_w0p2v3_dispatch.mm", "encode_attn_only_mtl4"),
        ("statepool/decode_attn_dispatch.mm", "encode_verify_compute_union_base"),
    ):
        assert sym in (NATIVE_ROOT / rel).read_text(), f"Missing {sym} in {rel}"


def test_audit_real_code_r22_passes() -> None:
    """Exercise formal/audit_real_code.py R22 NP-3 checker directly for Gate 1b coverage."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = mod
    spec.loader.exec_module(mod)
    findings = mod.check_r22_np3_v3short_zkc_mode1(REPO_ROOT)
    assert findings == [], f"R22 NP-3 audit findings: {findings}"
    all_findings = mod.run_all_checks(REPO_ROOT, check_git=False)
    r22_all = [f for f in all_findings if f.rule == "R22_NP3_INVARIANTS"]
    assert r22_all == [], f"run_all_checks R22 NP-3 findings: {r22_all}"

    # Verify R22 catches missing files, missing required tokens, and forbidden tokens (and strips comments)
    with tempfile.TemporaryDirectory() as td:
        tmp_root = pathlib.Path(td)
        missing_findings = mod.check_r22_np3_v3short_zkc_mode1(tmp_root)
        assert any("Missing NP-3 file:" in f.message for f in missing_findings)

        p2_rel = pathlib.Path("omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal")
        p2_fp = tmp_root / p2_rel
        p2_fp.parent.mkdir(parents=True, exist_ok=True)
        p2_fp.write_text("packed_paged_sk_sd2\n", encoding="utf-8")
        bad_findings = mod.check_r22_np3_v3short_zkc_mode1(tmp_root)
        p2_msgs = [f.message for f in bad_findings if f.path == str(p2_rel)]
        assert any("Missing required NP-3 invariant token" in m for m in p2_msgs)
        assert any("Forbidden NP-3 token `packed_paged_sk_sd2` present" in m for m in p2_msgs)

        p2_fp.write_text(
            "// packed_paged_sk_sd2\n"
            "-int32_t(r_cand + 2u) rt2_compute_union_base ind_args_ptr rt2_v3s_bf16_sk_sd2\n",
            encoding="utf-8",
        )
        clean_findings = mod.check_r22_np3_v3short_zkc_mode1(tmp_root)
        assert not [f for f in clean_findings if f.path == str(p2_rel)]

        # Structural behavioral invariants: missing ratio<=0 or compact_topk abort, and missing pairwise overlap check
        csa2_rel = pathlib.Path("omlx/native/deepseek_v41_metal41/csa2/csa2_w0p2v3_dispatch.mm")
        csa2_fp = tmp_root / csa2_rel
        csa2_fp.parent.mkdir(parents=True, exist_ok=True)
        csa2_fp.write_text(
            "if (params.ratio <= 0) { /* missing abort */ }\n"
            "if ((params.flags & kP6FlagCompactTopk) != 0u) { /* missing abort */ }\n",
            encoding="utf-8",
        )
        head_rel = pathlib.Path("omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm")
        head_fp = tmp_root / head_rel
        head_fp.parent.mkdir(parents=True, exist_ok=True)
        head_fp.write_text(
            "if (params_chunk0_gpu_addr == params_chunk1_gpu_addr) return false;\n",
            encoding="utf-8",
        )
        struct_findings = mod.check_r22_np3_v3short_zkc_mode1(tmp_root)
        csa2_msgs = [f.message for f in struct_findings if f.path == str(csa2_rel)]
        head_msgs = [f.message for f in struct_findings if f.path == str(head_rel)]
        assert len(csa2_msgs) == 2
        assert any("params\\.ratio" in m for m in csa2_msgs)
        assert any("kP6FlagCompactTopk" in m for m in csa2_msgs)
        assert any("ranges_overlap(params_chunk0_gpu_addr, params_chunk1_gpu_addr, plen)" in m for m in head_msgs)
        assert any("UINT64_MAX - len" in m for m in head_msgs)
        assert any("static_assert(kVerifyStageCapM <= 512u" in m for m in head_msgs)

        csa2_fp.write_text(
            "if (params.ratio <= 0) { std::abort(); }\n"
            "if ((params.flags & kP6FlagCompactTopk) != 0u) { std::abort(); }\n",
            encoding="utf-8",
        )
        assert not [f for f in mod.check_r22_np3_v3short_zkc_mode1(tmp_root) if f.path == str(csa2_rel)]

        # Strengthened step_dispatcher.mm persistence & exact-size checks
        sd_rel = pathlib.Path("omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm")
        sd_fp = tmp_root / sd_rel
        sd_fp.parent.mkdir(parents=True, exist_ok=True)
        sd_fp.write_text(
            'add("verify_pool_bf", v_pool_rows * kHeadDim * sizeof(uint16_t), all_phases, false);\n'
            'add("verify_union_base", uint64_t(kVerifyZkcMaxMicrobatches + 0u) * uint64_t(kVerifyZkcBaseStride) * sizeof(uint32_t), all_phases, true);\n'
            'add("verify_zkc_ind", 256ULL, all_phases, true);\n',
            encoding="utf-8",
        )
        sd_msgs = [f.message for f in mod.check_r22_np3_v3short_zkc_mode1(tmp_root) if f.path == str(sd_rel)]
        assert len(sd_msgs) == 3
        assert any("verify_pool_bf" in m for m in sd_msgs)
        assert any("verify_union_base" in m for m in sd_msgs)
        assert any("verify_zkc_ind" in m for m in sd_msgs)


def test_dspark_mixin_mcap512_runtime_branches_cpu() -> None:
    """Execute real DSparkMixin M_cap=512 branches in mtp.py on pure CPU (zero mlx/numpy/GPU)."""
    from types import ModuleType, SimpleNamespace
    from typing import Any

    mtp_path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py"
    pkg_name = "omlx.patches.deepseek_v41"
    mod_name = f"{pkg_name}._np3_mtp_under_test"

    stub_names = [
        "mlx",
        "mlx.core",
        "numpy",
        f"{pkg_name}.decode_fused",
        f"{pkg_name}.growth",
        f"{pkg_name}.head",
    ]
    sentinel = object()
    saved_modules: dict[str, Any] = {name: sys.modules.get(name, sentinel) for name in [*stub_names, mod_name]}
    try:
        mlx_mod: Any = ModuleType("mlx")
        mlx_core: Any = ModuleType("mlx.core")
        mlx_mod.core = mlx_core
        np_mod: Any = ModuleType("numpy")

        decode_fused_mod: Any = ModuleType(f"{pkg_name}.decode_fused")
        decode_fused_mod.MAX_BATCH = 16
        decode_fused_mod.max_verify_rows = lambda: 64

        growth_mod: Any = ModuleType(f"{pkg_name}.growth")
        head_mod: Any = ModuleType(f"{pkg_name}.head")
        head_mod.project_logits = lambda *_a, **_kw: None
        head_mod.project_logits_coarse_q4 = lambda *_a, **_kw: None

        sys.modules["mlx"] = mlx_mod
        sys.modules["mlx.core"] = mlx_core
        sys.modules["numpy"] = np_mod
        sys.modules[f"{pkg_name}.decode_fused"] = decode_fused_mod
        sys.modules[f"{pkg_name}.growth"] = growth_mod
        sys.modules[f"{pkg_name}.head"] = head_mod

        spec = importlib.util.spec_from_file_location(mod_name, mtp_path)
        assert spec and spec.loader
        mtp_mod: Any = importlib.util.module_from_spec(spec)
        mtp_mod.__package__ = pkg_name
        sys.modules[mod_name] = mtp_mod
        spec.loader.exec_module(mtp_mod)

        class _FakeCache:
            def __init__(self, sz: int = 8) -> None:
                self._sz = sz

            def make_mask(self, _n: int) -> None:
                return None

            def has_pending(self) -> bool:
                return False

            def empty(self) -> bool:
                return False

            def size(self) -> int:
                return self._sz

        def _make_mixin(*, native: bool, pipeline_size: int = 1, fused: bool = True) -> Any:
            obj: Any = object.__new__(mtp_mod.DSparkMixin)
            obj.pipeline_size = pipeline_size
            obj._config = SimpleNamespace(window_size=64)
            obj._native_m41_loaded = lambda: (object() if native else None)
            obj._batched_decode_ok = lambda *_a, **_kw: "fallback"
            obj._stage = lambda: [(0, SimpleNamespace(_tensor_group=None))]
            obj._stages_decode_fused = lambda: fused
            return obj

        # 1. mtp_batch_activation_ok (line 480: True & False branches)
        m_nat = _make_mixin(native=True, pipeline_size=1)
        assert m_nat.mtp_batch_activation_ok([_FakeCache()], 1) is True
        assert m_nat.mtp_batch_activation_ok([_FakeCache()], 512) is True
        assert m_nat.mtp_batch_activation_ok([_FakeCache()], 513) is False
        assert m_nat.mtp_batch_activation_ok([_FakeCache()], 0) is False

        m_fb = _make_mixin(native=False, pipeline_size=1)
        assert m_fb.mtp_batch_activation_ok([_FakeCache()], 4) == "fallback"
        m_pp = _make_mixin(native=True, pipeline_size=2)
        assert m_pp.mtp_batch_activation_ok([_FakeCache()], 4) == "fallback"

        # 2. _omlx_mtp_max_verify_rows (line 492: True & False branches)
        assert m_nat._omlx_mtp_max_verify_rows == 512
        assert m_fb._omlx_mtp_max_verify_rows == 16
        assert m_pp._omlx_mtp_max_verify_rows is None

        # 3. mtp_verify_rows_ok (lines 518-521: stale B>=16 192 cap cleared; unified M_cap=512)
        rc_32 = [[_FakeCache()] for _ in range(32)]
        rc_16 = [[_FakeCache()] for _ in range(16)]
        assert m_nat.mtp_verify_rows_ok(rc_16, 16) is True  # 256 > 192!
        assert m_nat.mtp_verify_rows_ok(rc_32, 16) is True  # 512 == M_cap
        assert m_nat.mtp_verify_rows_ok(rc_32, 17) is False  # 544 > 512
        assert m_nat.mtp_verify_rows_ok(rc_16, 65) is False

        # 4. mtp_verify_trees_ok (line 631: tot_n > 512 True & False branches, stale 192 cap cleared)
        assert m_nat.mtp_verify_trees_ok(rc_16, 16) is True  # 256 > 192!
        assert m_nat.mtp_verify_trees_ok(rc_32, 16) is True  # 512 == M_cap
        assert m_nat.mtp_verify_trees_ok(rc_32, 17) is False  # 544 > 512
        assert m_nat.mtp_verify_trees_ok(rc_32, [16] * 32) is True
        assert m_nat.mtp_verify_trees_ok(rc_32, [17] * 31 + [1]) is False
    finally:
        for name, old in saved_modules.items():
            if old is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def test_np3_gate3_new_cpp_guards_cpu() -> None:
    """Extract and execute real ranges_overlap & MODE1 ratio<=0 / compact_topk guards on pure CPU."""
    head_mm = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text(encoding="utf-8")
    m_ro = re.search(r"auto ranges_overlap = \[.*?\]\(uint64_t a, uint64_t b, uint64_t len\) -> bool \{.*?\};", head_mm, flags=re.S)
    assert m_ro is not None, "Missing ranges_overlap lambda in head_embed_engram_dispatch.mm"
    assert "static_assert(kVerifyStageCapM <= 512u" in head_mm
    assert "B > 512u || B > kVerifyStageCapM" in head_mm

    csa2_mm = (NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm").read_text(encoding="utf-8")
    assert "#include <cassert>" not in csa2_mm
    m_val = re.search(r"static bool validate_mode1_dispatch_contract\(.*?\n\}", csa2_mm, flags=re.S)
    assert m_val is not None
    assert "params.ratio <= 0" in m_val.group(0)
    assert "kP6FlagCompactTopk" in m_val.group(0)

    # Check the corrected comments & single-source-of-truth verify_zkc_ind sizing
    head_h = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h").read_text(encoding="utf-8")
    assert "4-regime" not in head_h
    assert "5-regime" in head_h
    assert "M=17..256" not in head_h
    assert "1 <= B <= 512;" in head_h
    sd_h = (NATIVE_ROOT / "runtime" / "step_dispatcher.h").read_text(encoding="utf-8")
    assert "histfix 1.00 MiB" not in sd_h
    assert sd_h.count("histfix 2.00 MiB") >= 2
    assert "~1.489 GiB" in sd_h
    assert "~2.569 GiB" in sd_h
    assert "~0.698 GiB" in sd_h
    sd_mm = (NATIVE_ROOT / "runtime" / "step_dispatcher.mm").read_text(encoding="utf-8")
    assert 'add("verify_zkc_ind",         align_up_256(uint64_t(kVerifyZkcIndSlots) * 3ULL * sizeof(uint32_t)), all_phases, true);' in sd_mm
    fi_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    assert "[512, cap_capture_taps, 5120]" in fi_h

    # Compile & run extracted ranges_overlap lambda directly under clang++ -std=c++20 -Wall -Wextra -Werror
    src = f"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
int main() {{
    {m_ro.group(0)}
    constexpr uint64_t plen = 64ULL;
    if (ranges_overlap(0x1000ULL, 0x1040ULL, plen)) return 1;      // adjacent non-overlapping
    if (!ranges_overlap(0x1000ULL, 0x103FULL, plen)) return 2;     // 1-byte overlap
    if (!ranges_overlap(0x1000ULL, 0x1000ULL, plen)) return 3;     // identical
    if (!ranges_overlap(UINT64_MAX - 10ULL, 0x1000ULL, plen)) return 4; // overflow fail-closed
    if (!ranges_overlap(0x1000ULL, UINT64_MAX - 10ULL, plen)) return 5; // overflow fail-closed
    if (ranges_overlap(0x1000ULL, 0x1000ULL, 0ULL)) return 6;      // zero length
    std::printf("NP3_RANGES_OVERLAP_OK\\n");
    return 0;
}}
"""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is not None:
        with tempfile.TemporaryDirectory(prefix="np3_ro_") as td:
            cpp = pathlib.Path(td) / "t.cpp"
            exe = pathlib.Path(td) / "t"
            cpp.write_text(src, encoding="utf-8")
            subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
            out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            assert "NP3_RANGES_OVERLAP_OK" in out.stdout


def test_p6_mode1_stage_null_ptr_masks_sel_and_live() -> None:
    """Verify p6_csa2_w0p2v3_64h_mode1_paged_impl masks unmapped paged rows before tg.sel & any_live."""
    p6_metal = (NATIVE_ROOT / "shaders" / "p6_csa2_w0p2v3.metal").read_text(encoding="utf-8")
    m_impl = re.search(
        r"static inline void p6_csa2_w0p2v3_64h_mode1_paged_impl\(.*?auto stage = \[&\]\(int t, int b\) \{(.*?)\n    \};",
        p6_metal,
        flags=re.S,
    )
    assert m_impl is not None, "Missing stage() lambda in p6_csa2_w0p2v3_64h_mode1_paged_impl"
    stage_body = m_impl.group(1)

    m_resolve = re.search(
        r"uint64_t rp_addr = 0ULL;.*?const bool any_live = simd_any\(row >= 0\);",
        stage_body,
        flags=re.S,
    )
    assert m_resolve is not None, "Missing rp_addr/null-masking block before any_live in stage()"
    block = m_resolve.group(0)

    pos_resolve = block.find("p6_mode1_resolve_paged_comp_row(pg, row)")
    pos_null_reset = block.find("row = -1;")
    pos_sel_write = block.find("tg.sel[b][tid] = row;")
    pos_ptr_write = block.find("tg.row_ptr[b][tid] = rp_addr;")
    pos_any_live = block.find("simd_any(row >= 0)")

    assert pos_resolve >= 0
    assert pos_null_reset > pos_resolve
    assert pos_sel_write > pos_null_reset
    assert pos_ptr_write > pos_sel_write
    assert pos_any_live > pos_sel_write

    # Confirm stale B=17..256 docstring in head.py is updated to B=17..512
    head_py = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "head.py").read_text(encoding="utf-8")
    assert "B=17..256" not in head_py
    assert "B=17..512" in head_py

    # Extract and execute the exact stage() masking block under clang++ -std=c++20 -Wall -Wextra -Werror
    src = f"""
#include <cstdint>
#include <cstdio>
#define device
using uchar = unsigned char;
using ulong = unsigned long;
struct Pg {{ const uchar* ret; }};
static inline const uchar* p6_mode1_resolve_paged_comp_row(const Pg& pg, int) {{ return pg.ret; }}
static inline bool simd_any(bool v) {{ return v; }}
struct Tg {{ int sel[2][64]; uint64_t row_ptr[2][64]; int live[2][2]; }};
static int run_case(int slot, int W, int row, const uchar* win, const uchar* paged_ret, int& out_sel, uint64_t& out_ptr) {{
    constexpr int kWinRowBytes = 528;
    const uchar* window = win;
    Pg pg{{paged_ret}};
    Tg tg{{}};
    int b = 0, tid = 0, sg = 0, lane = 0;
    {block}
    if (lane == 0) tg.live[b][sg] = any_live ? 1 : 0;
    out_sel = tg.sel[b][tid];
    out_ptr = tg.row_ptr[b][tid];
    return tg.live[b][sg];
}}
int main() {{
    uchar win_mem[1056]{{}};
    uchar page_mem[288]{{}};
    int sel = -99; uint64_t ptr = 99;
    // Unmapped paged row: MUST mask sel=-1, row_ptr=0, live=0
    int live = run_case(128, 128, 7, win_mem, nullptr, sel, ptr);
    if (sel != -1 || ptr != 0ULL || live != 0) return 1;
    // Mapped paged row: MUST keep sel=7, non-zero row_ptr, live=1
    live = run_case(128, 128, 7, win_mem, page_mem, sel, ptr);
    if (sel != 7 || ptr != reinterpret_cast<uint64_t>(page_mem) || live != 1) return 2;
    // Window row: MUST keep sel=3, valid window ptr, live=1
    live = run_case(3, 128, 3, win_mem, nullptr, sel, ptr);
    if (sel != 3 || ptr != reinterpret_cast<uint64_t>(win_mem + 3 * 528) || live != 1) return 3;
    std::printf("NP3_P6_STAGE_NULL_MASK_OK\\n");
    return 0;
}}
"""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "Need clang++ or g++ to verify extracted stage() block"
    with tempfile.TemporaryDirectory(prefix="np3_p6_mask_") as td:
        cpp = pathlib.Path(td) / "t.cpp"
        exe = pathlib.Path(td) / "t"
        cpp.write_text(src, encoding="utf-8")
        subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "NP3_P6_STAGE_NULL_MASK_OK" in out.stdout


def test_p2_gate3_r3_invariants_cpu() -> None:
    """Verify all 5 Gate 3 #4493 P2/dispatch invariants with real extracted C++20 checks."""
    p2_metal = (NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    disp_h = (NATIVE_ROOT / "statepool" / "decode_attn_dispatch.h").read_text(encoding="utf-8")
    disp_mm = (NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm").read_text(encoding="utf-8")
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    # Fix 1 & 2: rt1_union_pairwise_merge_tree preserves staged_masks[0..R-1], writes true qm, and writes U_comm even when ratio==0
    assert "staged_masks[0] = union_staged;" not in p2_metal
    m_h5 = re.search(
        r"if \(\(a\.flags & kVerifyUnionPartitioned\) != 0u\) \{\s*if \(is_partitioned\) \{(.*?)\}\s*a\.union_cnt_ptr\[a\.B \+ b\] = u_comm;\s*\}",
        p2_metal,
        flags=re.S,
    )
    assert m_h5 is not None, "Missing outer kVerifyUnionPartitioned U_comm + qm block"
    h5_loop = m_h5.group(1)
    assert "dst_m[u_tot] = qm;" in h5_loop
    assert "staged_masks[q] & cand_bit" in h5_loop

    # Fix 3: indirect unpack returns bool and rejects kVerifyUnpackWin fail-closed
    assert "bool encode_verify_fused_dedup_unpack_indirect(" in disp_h
    assert "if ((flags & kVerifyUnpackWin) != 0u)" in disp_mm
    assert exec_mm.count("encode_verify_fused_dedup_unpack_indirect(") == 2
    assert "fu_pool.flags))" in exec_mm
    assert "fu_g.flags))" in exec_mm

    # Fix 4 & 5: union_cnt_ptr bound on slot_pos_ptr==0 + pool_bf_cap_rows on MB/V3_SHORT/V3_SHORT_SK
    assert "const uint rem = (m_acc < a.pool_bf_cap_rows) ? (a.pool_bf_cap_rows - m_acc) : 0u;" in p2_metal
    assert p2_metal.count("row = (idx < pool_lim_cap) ? int(idx) : -1;") == 2
    assert "min(prm.max_u, prm.union_cnt_ptr[b])" in p2_metal
    assert "const uint pool_lim = min(pool_lim_base, pool_rem);" in p2_metal
    assert exec_mm.count(".pool_bf_cap_rows = pool_cap;") == 10
    assert len(re.findall(r"\bv3(?:sk|p|g)\.pool_bf_cap_rows = pool_cap;", exec_mm)) == 5
    assert "v3sk.union_cnt_ptr = has_pooled ? sc.verify_union_cnt.gpuAddress : 0ULL;" in exec_mm

    # Compile & run exact extracted Fix 1 qm loop under clang++ -std=c++20 -Wall -Wextra -Werror
    src = f"""
#include <bit>
#include <cstdint>
#include <cstdio>
using uint = uint32_t;
static inline int ctz(uint64_t x) {{ return std::countr_zero(x); }}
int main() {{
    constexpr uint32_t R = 4u, max_u = 16u;
    uint64_t staged_masks[64]{{}};
    // Query 0 selected staged candidate 2; query 2 selected candidate 2; query 3 selected candidates 1 and 2
    staged_masks[0] = (1ULL << 2);
    staged_masks[2] = (1ULL << 2);
    staged_masks[3] = (1ULL << 1) | (1ULL << 2);
    int32_t dst_i[16]{{}};
    uint64_t dst_m[16]{{}};
    uint32_t u_tot = 0u;
    {h5_loop}
    if (u_tot != 2u) return 1;
    // Candidate 1 -> -(1+2)=-3, qm = bit 3
    if (dst_i[0] != -3 || dst_m[0] != (1ULL << 3)) return 2;
    // Candidate 2 -> -(2+2)=-4, qm = bits 0, 2, 3
    if (dst_i[1] != -4 || dst_m[1] != ((1ULL << 0) | (1ULL << 2) | (1ULL << 3))) return 3;
    std::printf("NP3_P2_R3_QM_OK\\n");
    return 0;
}}
"""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None
    with tempfile.TemporaryDirectory(prefix="np3_p2_r3_") as td:
        cpp = pathlib.Path(td) / "t.cpp"
        exe = pathlib.Path(td) / "t"
        cpp.write_text(src, encoding="utf-8")
        subprocess.run([cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)], check=True)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert "NP3_P2_R3_QM_OK" in out.stdout


if __name__ == "__main__":
    for fn in (
        test_np3_cpp_headers_and_routing,
        test_step_dispatcher_41_buf_sync_and_sizes,
        test_python_mcap512_blockers_cleared,
        test_no_skp_reintroduced_and_no_bfloat_pluseq,
        test_exec_wiring_invariants,
        test_audit_real_code_r22_passes,
        test_dspark_mixin_mcap512_runtime_branches_cpu,
        test_np3_gate3_new_cpp_guards_cpu,
        test_p6_mode1_stage_null_ptr_masks_sel_and_live,
        test_p2_gate3_r3_invariants_cpu,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL NP-3 CPU CHECKS PASSED")
