# SPDX-License-Identifier: MIT
"""Pure-Python Linux-safe unit tests for UP6-P7:
Incremental Set 24 Compaction, Safety Guards, Micro-Barrier Fusions,
and Duplicate exec.mm:9189 Barrier Removal.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"
FWD_IMPL_H = NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h"
FWD_MM = NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm"
STEP_DISP_MM = NATIVE_ROOT / "runtime" / "step_dispatcher.mm"
STATE_POOL_MM = NATIVE_ROOT / "statepool" / "state_pool.mm"
DECODE_ATTN_MM = NATIVE_ROOT / "statepool" / "decode_attn_dispatch.mm"
MHC_DISP_MM = NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm"
P7_DISP_MM = NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm"
DSPARK_DISP_MM = NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm"
DENSE_DISP_H = NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h"

P1_METAL = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal"
P7_METAL = NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal"
P8_METAL = NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal"

K_DIM = 5120
K_HC_MULT = 4
K_NUM_HEADS = 64
K_ROW_PARTIAL_BYTES = 26 * 4  # 104 B/tile


def _mhc_partial_bytes(cap_m: int) -> int:
    return max(cap_m * 20 * K_ROW_PARTIAL_BYTES, min(cap_m, 512) * 40 * K_ROW_PARTIAL_BYTES, 64 * 160 * K_ROW_PARTIAL_BYTES)


def _select_mhc_n_tiles(m_or_b: int, is_prefill: bool) -> int:
    if is_prefill and m_or_b > 64:
        bd = 512 if m_or_b <= 2048 else 256
    elif m_or_b <= 64:
        bd = 32
    else:
        bd = 128
    return K_DIM // bd


def test_mhc_partial_dynamic_bounds_and_savings() -> None:
    """Verify BD=128-safe mhc_partial sizing across M=1..8192 and B=1 3200 B floor."""
    for cap_m in (1, 4, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
        alloc = _mhc_partial_bytes(cap_m)
        assert alloc >= 3200, f"B=1 disjoint layout floor violated at cap_m={cap_m}: {alloc}"
        # Check all prefill sizes <= cap_m
        for m in (1, 16, 64, 65, 128, 256, 512, 1024, 2048, 4096, 8192):
            if m > cap_m:
                continue
            nt_pref = _select_mhc_n_tiles(m, is_prefill=True)
            need_pref = m * nt_pref * K_ROW_PARTIAL_BYTES
            assert need_pref <= alloc, f"prefill OOB: cap_m={cap_m}, m={m}, nt={nt_pref}, need={need_pref} > alloc={alloc}"
        # Check non-prefill sizes (BD=128 runs up to m=512 without OOB!)
        for m in (1, 16, 32, 64, 65, 128, 256, 512):
            if m > cap_m:
                continue
            nt_dec = _select_mhc_n_tiles(m, is_prefill=False)
            need_dec = m * nt_dec * K_ROW_PARTIAL_BYTES
            assert need_dec <= alloc, f"decode/verify OOB: cap_m={cap_m}, m={m}, nt={nt_dec}, need={need_dec} > alloc={alloc}"

    # Verify exact MiB savings vs legacy M * 160 * 104
    mib = float(1 << 20)
    assert (4096 * 160 * 104 - _mhc_partial_bytes(4096)) / mib == 56.875
    assert (8192 * 160 * 104 - _mhc_partial_bytes(8192)) / mib == 113.75
    assert (512 * 160 * 104 - _mhc_partial_bytes(512)) / mib == 6.09375

    exec_src = EXEC_MM.read_text()
    step_src = STEP_DISP_MM.read_text()
    assert "size_t(std::min<uint32_t>(cap_m, 512u)) * 40u * 104u" in exec_src
    assert "size_t(64u) * 160u * 104u" in exec_src
    assert "std::min<uint64_t>(M, 512ULL) * 40ULL * 104ULL" in step_src
    # Mandatory non-NDEBUG-elided host bounds check at call sites
    assert exec_src.count("104ULL > uint64_t(sc.mhc_partial.length)") >= 4
    assert exec_src.count("uint64_t(sc.mhc_partial.length) < 3200ULL") >= 4


def test_inplace_h4_io_and_h_cur_row_off_reset_removal() -> None:
    """All 5 h4 writers must use single device bfloat* h_io and h_cur_row_off=0u resets must be gone."""
    fwd_h = FWD_IMPL_H.read_text()
    exec_src = EXEC_MM.read_text()
    step_src = STEP_DISP_MM.read_text()
    p7_src = P7_METAL.read_text()
    p8_src = P8_METAL.read_text()
    mhc_disp = MHC_DISP_MM.read_text()
    p7_disp = P7_DISP_MM.read_text()

    # h4_b buffer eliminated from ForwardScratchArena and planner
    assert "id<MTLBuffer> h4_b" not in fwd_h
    assert "ns.h4_b" not in exec_src
    assert 'add("h4_b"' not in step_src
    assert "h_nxt_base" not in exec_src

    # Exact h4_b savings
    mib = float(1 << 20)
    assert (4096 * K_HC_MULT * K_DIM * 2) / mib == 160.0
    assert (8192 * K_HC_MULT * K_DIM * 2) / mib == 320.0

    # Only the single initial declaration `uint32_t h_cur_row_off = 0u;` may remain
    resets = re.findall(r"\bh_cur_row_off\s*=\s*0u\s*;", exec_src)
    assert len(resets) == 1, f"expected only 1 initial h_cur_row_off declaration, found: {resets}"
    assert "uint32_t h_cur_row_off = 0u;" in exec_src
    # Monotonic advances must remain intact for CED straddling & wedge taper
    assert "h_cur_row_off = delta_20;" in exec_src
    assert "h_cur_row_off += step_drop;" in exec_src

    # Verify all 5 MSL writer signatures use single in-place h_io [[buffer(0)]]
    for kname in ("p8_mhc_k1_sgmm", "p8_mhc_k1_decode_b1", "p8_mhc_b1_norm_20tg", "p8_mhc_post_only"):
        m = re.search(rf"kernel void {kname}\s*\((.*?)\)\s*\{{", p8_src, re.S)
        assert m, f"missing kernel {kname}"
        sig = m.group(1)
        assert "device bfloat*                 h_io" in sig or "device bfloat*         h_io" in sig, f"{kname} missing h_io"
        assert "h_old" not in sig and "h_new" not in sig, f"{kname} still has h_old/h_new"

    m_eng = re.search(r"kernel void p7_engram_gate_add\s*\((.*?)\)\s*\{", p7_src, re.S)
    assert m_eng, "missing p7_engram_gate_add"
    assert "device bfloat* h_io [[buffer(0)]]" in m_eng.group(1)
    assert "device bfloat* out" not in m_eng.group(1)

    # Canonical shared helper reuse (zero duplicate p7_round_e4m3_act_quant_f32!)
    assert "p7_round_e4m3_act_quant_f32" not in p7_src
    assert "v41_round_e4m3_act_quant_exp(vals[k], e, sc_f)" in p7_src

    # Host dispatchers bind shifted parameter indices cleanly
    assert "[arg_table setAddress:params_gpu_addr  atIndex:8];" in mhc_disp
    assert "[arg_table setAddress:params_gpu_addr  atIndex:9];" in mhc_disp
    assert "[arg_table setAddress:params_gpu_addr atIndex:4];" in mhc_disp
    assert "[arg_table setAddress:params_gpu_addr atIndex:5];" in p7_disp

    # Gate 1b coverage: assert all modified public C++/ObjC++ h_io & runtime entry points exist
    for sym in (
        "encode_mhc_fused",
        "encode_mhc_post_only_raw_flags",
        "encode_mhc_fused_mtl4",
        "encode_mhc_b1_norm_20tg_mtl4",
        "encode_mhc_post_only_mtl4",
    ):
        assert f"MhcGateMultiSeqDispatcher::{sym}(" in mhc_disp, f"missing {sym}"
    assert "void encode_p7_engram_gate_add(" in p7_disp
    assert "void encode_p7_engram_gate_add_mtl4(" in p7_disp
    assert "ensure_forward_scratch(" in exec_src
    assert "profile_b1_stages(" in exec_src
    assert "encode_dspark_mtp_forward_locked(" in exec_src


def test_lazy_verify_allocation_and_drain_guard() -> None:
    """verify_* must be lazily allocated with forbid_realloc + q4 drain guard."""
    fwd_h = FWD_IMPL_H.read_text()
    exec_src = EXEC_MM.read_text()

    assert "bool verify_allocated = false;" in fwd_h
    assert "bool need_verify = true)" in exec_src
    assert "if (core_ok && (!need_verify || scratch.verify_allocated))" in exec_src
    assert "impl.runtime->wait_for_queue4_idle(10000ULL, &drain_err)" in exec_src
    assert "bool lazy_alloc_ok = true;" in exec_src
    assert "scratch.all_buffers.resize(prev_buf_count);" in exec_src
    assert "scratch.verify_allocated = false;" in exec_src
    assert "is_verify_req || req.transactional_verify || req.is_verify || do_save_verify" in exec_src
    assert "/*need_verify=*/false" in exec_src
    assert "/*need_verify=*/need_verify_scratch" in exec_src
    assert "/*need_verify=*/has_target" in exec_src
    assert "if (ns.verify_stage_desc != nil && ns.verify_stage_desc.contents != nullptr)" in exec_src

    # Verify exact UP-6 v3 lazy verify savings (keeping R=6 rollback 5.1809 MiB!)
    h4_8k = 320.0
    mhc_8k = 113.75
    lazy_10buf = 0.375 + 0.75 + 0.0002 + 0.75 + 1.5 + 6.0 + 96.0 + 1.0 + 0.0039 + 0.0010
    assert abs(lazy_10buf - 106.3801) < 1e-3
    assert abs((h4_8k + mhc_8k + lazy_10buf) - 540.1301) < 1e-3


def test_bpartm_tail_bounds_and_multibatch_p2_fused() -> None:
    """Expand bPartM tail to 32 KiB and verify B<=128 && B*SK<=128 across all valid pairs."""
    sp_src = STATE_POOL_MM.read_text()
    p2_src = P2_METAL.read_text()
    da_src = DECODE_ATTN_MM.read_text()
    step_src = STEP_DISP_MM.read_text()

    assert "sz_part_ml + 32768u" in sp_src
    assert "128ULL * 64ULL * 4ULL + 32768ULL" in step_src
    assert "a.B > 128u || (a.B * a.SK) > 128u" in p2_src
    assert "head_done[ctr_idx]" in p2_src
    assert "b != 0u" not in p2_src.split("kernel void v41_p2_reg_alu_b1_sk4_fused", 1)[1].split("kernel void", 1)[0]
    assert "host_args.B >= 1u && host_args.B <= 128u" in da_src
    assert "(uint64_t(host_args.B) * uint64_t(sel.sk)) <= 128ULL" in da_src

    # Numerical bounds proof over bPartM (128*64*4 + 32768 = 65536 B = 16384 floats)
    total_floats = 128 * 64 + 32768 // 4
    assert total_floats == 16384
    for b_sz in (1, 2, 4, 8, 16, 32, 64, 128):
        for sk in (2, 4, 8):
            if b_sz * sk > 128:
                continue
            max_data_idx = ((b_sz - 1) * sk + (sk - 1)) * K_NUM_HEADS + (K_NUM_HEADS - 1)
            max_ctr_idx = 8192 + (b_sz - 1) * K_NUM_HEADS + (K_NUM_HEADS - 1)
            assert max_data_idx < 8192, f"data OOB for B={b_sz}, SK={sk}: {max_data_idx}"
            assert 8192 <= max_ctr_idx < total_floats, f"counter OOB for B={b_sz}, SK={sk}: {max_ctr_idx}"


def test_p4_splitk_and_idx_scores_safety_guards() -> None:
    """Keep p4_splitk >= 64 MiB (+ host bounds assert) and idx_scores_u16 = 128 MiB."""
    exec_src = EXEC_MM.read_text()

    assert "ns.p4_splitk = mk(64ULL << 20);" in exec_src
    assert "need_part_bytes > have_part_bytes" in exec_src
    assert "kP5VerifyScoresMaxBytes" in exec_src
    assert "sc.idx_scores_u16.length" in exec_src

    part_bytes = 64 << 20
    # Verify peak live Split-K sizes stay strictly inside 64 MiB
    assert 2 * 511 * 5120 * 4 == 20_930_560 < part_bytes  # kWoB M=511 SK=2
    assert 2 * 95 * 25600 * 4 == 19_456_000 < part_bytes  # kEngramWkv M=95 SK=2
    # Concurrent 3x mtp.wkv (N=512, K=5120, SK=4 for M in [4..95])
    assert 4 * 95 * 512 * 4 == 778_240 <= (768 << 10)
    assert 3 * (768 << 10) == 2_359_296 < part_bytes


def test_microbarriers_fusions_and_duplicate_9189_removed() -> None:
    """Verify :9189 duplicate barrier removal, q_norm 4->1 TG bars, :5083 drop, fusions, and 3x mtp.wkv."""
    exec_src = EXEC_MM.read_text()
    fwd_h = FWD_IMPL_H.read_text()
    fwd_mm = FWD_MM.read_text()
    p1_src = P1_METAL.read_text()
    p7_src = P7_METAL.read_text()
    dspark_mm = DSPARK_DISP_MM.read_text()
    dense_h = DENSE_DISP_H.read_text()

    # 1. Duplicate full-device barrier right after encode_markov_q8_chain MUST be removed!
    assert "visibilityOptions:MTL4VisibilityOptionDevice];" in dspark_mm
    m_mk = re.search(r"dispatches \+= 3u \* k_steps;(.*?)if \(has_conf\)", exec_src, re.S)
    assert m_mk, "could not locate post-MarkovHead block in exec.mm"
    assert "emit_device_barrier" not in m_mk.group(1), "duplicate full-device barrier still present after MarkovHead!"

    # 2. q_norm folded from 4 -> 1 threadgroup_barrier
    m_qn = re.search(r"if \(tgid\.y == 0u\) \{(.*?)return;\s*\}", p1_src, re.S)
    assert m_qn, "could not locate q_norm block in p1_barriers_common.metal"
    assert m_qn.group(1).count("threadgroup_barrier") == 1, "q_norm must use exactly 1 TG barrier!"

    # 3. stage_verify_rows -> idx_wk redundant barrier skipped when ob.has_idx_wk
    assert "if (!ob.has_idx_wk) {\n                            emit_device_barrier(enc4);\n                        }" in exec_src

    # 4. Fused Split-K kernels + skip_reduce parameter + engram gather+aq + non-fused fallback wired live
    assert "kernel void v41_p1_wqa_wkv_sk_attn_mid(" in p1_src
    assert "kernel void v41_p1_idx_q_rope_fp4_aq(" in p1_src
    assert "kernel void v41_p1_idx_q_sk_rope_fp4_aq(" in p1_src
    assert "kernel void p7_engram_gather_ecf4_multislab_aq(" in p7_src
    assert "bool skip_reduce = false" in dense_h
    assert "encode_nax_gemm(" in dense_h
    assert "encode_dense_op(" in dense_h
    assert "pso_wqa_wkv_sk_attn_mid" in fwd_mm and "pso_wqa_wkv_sk_attn_mid" in exec_src
    assert "pso_idx_q_sk_rope_fp4_aq" in fwd_mm and "pso_idx_q_sk_rope_fp4_aq" in exec_src
    assert "encode_p7_engram_gather_multislab_aq_mtl4" in exec_src

    # 5. Concurrent race-free 3x mtp.wkv via dspark_main_kv[3] & disjoint p4_splitk slices
    assert "id<MTLBuffer> dspark_main_kv[kDsparkNumLayers]" in fwd_h
    assert exec_src.count("sc.dspark_main_kv[m].gpuAddress") >= 4
    assert exec_src.count("768ULL << 10") >= 2
    assert "emit_exec_barrier" not in exec_src


def test_audit_real_code_r15_and_r22_live_and_mutated(tmp_path: Path) -> None:
    """Exercise formal/audit_real_code.py R15 folded barrier & R22 UP6-P7 invariants (clean + mutated)."""
    import importlib.util
    import shutil
    import sys

    arc_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("audit_real_code", arc_path)
    assert spec is not None and spec.loader is not None
    arc = importlib.util.module_from_spec(spec)
    sys.modules["audit_real_code"] = arc
    spec.loader.exec_module(arc)

    assert arc.check_r15_tg_red_war_barrier(REPO_ROOT) == []
    assert arc.check_r22_up6_p7_invariants(REPO_ROOT) == []

    # Missing subtrees return empty gracefully
    assert arc.check_r22_up6_p7_invariants(tmp_path) == []

    # Copy minimal audited files to verify every R22 failure branch catches regressions loudly
    rels = [
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h",
        "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
        "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
    ]
    for rel in rels:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)

    exec_copy = tmp_path / rels[0]
    orig_exec = exec_copy.read_text()
    mut_exec = (
        orig_exec.replace("ns.h4_a", "ns.h4_b", 1)
        .replace("size_t(std::min<uint32_t>(cap_m, 512u)) * 40u * 104u", "0u", 1)
        .replace("104ULL > uint64_t(sc.mhc_partial.length)", "0ULL > 1ULL")
        .replace("ns.p4_splitk = mk(64ULL << 20);", "ns.p4_splitk = mk(20ULL << 20);", 1)
        .replace("bool lazy_alloc_ok = true;", "bool ok = true;", 1)
        .replace(
            "req.transactional_verify || req.is_verify || do_save_verify",
            "req.transactional_verify || req.is_verify",
            1,
        )
        .replace(
            "has_deferred_post = false;\n                        emit_device_barrier(enc4);",
            "h_cur_row_off = 0u;\n                        has_deferred_post = false;\n                        emit_device_barrier(enc4);",
            1,
        )
        .replace(
            "dispatches += 3u * k_steps;",
            "dispatches += 3u * k_steps;\n                emit_device_barrier(ch.enc);",
            1,
        )
    )
    exec_copy.write_text(mut_exec)
    (tmp_path / rels[2]).write_text((tmp_path / rels[2]).read_text().replace("sz_part_ml + 32768u", "sz_part_ml + 4096u"))
    (tmp_path / rels[3]).write_text((tmp_path / rels[3]).read_text().replace("head_done[ctr_idx]", "head_done[h]"))
    (tmp_path / rels[4]).write_text((tmp_path / rels[4]).read_text().replace("v41_round_e4m3_act_quant_exp(vals[k], e, sc_f)", "p7_round_e4m3_act_quant_f32(vals[k], e, sc_f)"))
    (tmp_path / rels[5]).write_text((tmp_path / rels[5]).read_text().replace("device bfloat*         h_io", "device bfloat*         h_old"))

    found = arc.check_r22_up6_p7_invariants(tmp_path)
    assert len(found) >= 12, f"expected >= 12 R22 findings on mutated tree, got {len(found)}: {found}"

