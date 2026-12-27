# SPDX-License-Identifier: MIT
"""UP2-P11 Linux-portable pure-CPU unit & contract tests.

Covers:
  1. 2D (B, M, ctx) roofline planner contracts (r_max_neural=6 vs r_max_mode_a=12,
     cycle_ms <= 1.15 * cycle_ms_r6 + explicit low_p_itl ceiling, is_m_tile_snap(512)).
  2. 1-CB C++ TreeSpark contracts (next_tree_plans wiring, sparse FP32 support,
     ZERO 530 MB FP64 cast, hoisted default_rng(), linear O(|P|+|Q|) HSD at BOTH
     o3b_spec_host.cpp:645 and :818, async 8K SAM rebuild).
  3. Per-slot Python _v41_stoch_cache_sigs paired with per-slot C++ dspark_prev_draft_by_slot.
  4. G11 draft_q4_ms T=0 vs T>0 & B=1 (+82.4% fix) calibration.
  5. W0-D5-TRACE-gated EcoSpec + net-win inequality + ALL 5 sub-prob q' site fixes +
     explicit BAN on mixed L>=2 sub-prob Block-Verification HSD (max TVD = 0.1580).
  6. Delegation hygiene: CoDec/EXSPEC/HiSparse NOT implemented inside UP2-P11.

Strictly Linux-portable: ZERO macOS .so, ZERO MLX, ZERO Metal GPU imports!
"""

from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_H = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec" / "o3b_spec_host.h"
SPEC_CPP = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec" / "o3b_spec_host.cpp"
ABI_H = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "include" / "v41_metal41_abi.h"
IMPL_H = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_forward_impl.h"
EXEC_MM = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
SCHED_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "spec_scheduler.py"
ENGINE_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py"
MTP_PY = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py"


def _extract_ecospec_module():
    """Import pure-Python EcoSpec constants/evaluator without loading macOS .so or MLX."""
    import sys
    import types

    src = SCHED_PY.read_text(encoding="utf-8")
    mod = types.ModuleType("up2_p11_sched_pure")
    sys.modules[mod.__name__] = mod
    # Execute only pure-Python constants and EcoSpec gate definitions
    stub = """
import math
from dataclasses import dataclass
"""
    m_consts = re.search(
        r"(# UP2-P11 binding roofline & EcoSpec constants.*?)(\n\ndef load_o3b_spec_host|\n\nclass )",
        src,
        flags=re.S,
    )
    m_gate = re.search(
        r"(@dataclass\(frozen=True\)\nclass EcoSpecGateResult:.*?)(?=\n\n@dataclass\nclass SpecDecodeStepPlan:)",
        src,
        flags=re.S,
    )
    assert m_consts is not None, "UP2-P11 constants block missing from spec_scheduler.py"
    assert m_gate is not None, "EcoSpecGateResult / evaluate_ecospec_gate_py missing"
    exec(stub + "\n" + m_consts.group(1) + "\n\n" + m_gate.group(1), mod.__dict__)
    return mod


class TestUP2P11RooflineAndABISurface:
    def test_abi_k_draft_max_neural_locked_to_5(self) -> None:
        abi = ABI_H.read_text(encoding="utf-8")
        assert "kDraftMaxNeural           = 5u;" in abi

    def test_cpp_roofline_constants_and_tile_snap_512(self) -> None:
        sh = SPEC_H.read_text(encoding="utf-8")
        sc = SPEC_CPP.read_text(encoding="utf-8")
        assert "kDraftMaxNeural = 5;" in sh
        assert "kRMaxNeural = kDraftMaxNeural + 1;" in sh
        assert "kRMaxModeA = kModeAWideMaxK + 1;" in sh
        assert "kDefaultCycleMsSloRatio = 1.15;" in sh
        assert "kDefaultLowPItlSloRatio = 1.15;" in sh
        assert "kEcoSpecStdDu40LMin = 0.60;" in sh
        assert "kEcoSpecRPredMin = 0.45;" in sh
        assert "kEcoSpecFilteredMaxTopK = 64;" in sh
        assert "kEcoSpecGateTopKSnapshotBytes = 40u * 32u * 48u;" in sh
        assert "kEcoSpecTier1DeferredToTrack2 = true;" in sh
        assert "m == 192 || m == 512;" in sc
        assert "plan_batch_2d" in sh and "plan_batch_2d" in sc
        assert "cycle_ms_slo_ratio" in sc and "low_p_itl_cap_ms" in sc

    def test_g11_draft_q4_ms_calibration_anchors(self) -> None:
        sc = SPEC_CPP.read_text(encoding="utf-8")
        # Stale B=1 3.21 ms (+82.4% bias) MUST be replaced by live_roof_unif 1.760 ms (1.410 + 5*0.070)
        assert "1.410, 3.527, 4.932, 5.859, 6.556, 7.816, 8.717" in sc
        assert "0.070, 0.120, 0.160, 0.180, 0.200, 0.220, 0.250" in sc
        # T>0 filtered anchors (p9_filter_logits_row) must be explicitly separated
        assert "6.900, 8.080, 9.430, 10.200, 10.900, 12.460, 13.970" in sc
        assert "is_stochastic && has_sampling_filters" in sc
        assert "2.71, 3.80, 4.97, 5.65, 6.25, 7.20, 8.04" not in sc

    def test_up7_delegation_no_codec_exspec_hisparse(self) -> None:
        for path in (SPEC_H, SPEC_CPP, SCHED_PY):
            txt = path.read_text(encoding="utf-8")
            assert "CoDec" not in txt
            assert "EXSPEC" not in txt
            assert "HiSparse" not in txt


class TestUP2P11TreeSparkLinearHSDAndAsyncSAM:
    def test_linear_hsd_both_sites_no_quadratic_q_prob_of(self) -> None:
        sc = SPEC_CPP.read_text(encoding="utf-8")
        # Must use TokProbTable O(|P|+|Q|) in BOTH align_residual (:645) and backward loop (:818)
        align_m = re.search(
            r"static SparseDist align_residual\(.*?\n\}", sc, flags=re.S
        )
        assert align_m is not None
        align_body = align_m.group(0)
        assert "TokProbTable q_tbl(Q);" in align_body
        assert "Q.prob_of(" not in align_body

        back_m = re.search(
            r"const int32_t d_start = spine_trunc_qp \? \(L - 1\) : \(L - 2\);.*?const double denom = 1\.0 - M_next;",
            sc,
            flags=re.S,
        )
        assert back_m is not None
        back_body = back_m.group(0)
        assert "TokProbTable q_tbl_d(Q_d);" in back_body
        assert "Q_d.prob_of(" not in back_body

    def test_treespark_zero_530mb_fp64_cast_and_hoisted_rng(self) -> None:
        eng = ENGINE_PY.read_text(encoding="utf-8")
        m_fn = re.search(
            r"def step_treespark_verify_and_commit\(.*?(?=\n    @property\n    def has_loaded_weights)",
            eng,
            flags=re.S,
        )
        assert m_fn is not None
        body = m_fn.group(0)
        assert "dtype=np.float64" not in body, "530 MB FP64 cast MUST be eliminated!"
        assert "np.random.default_rng().uniform" not in body, "default_rng() MUST be hoisted!"
        assert "self._v41_treespark_rng" in body
        assert "treespark_verify_batch_fp32" in body
        assert "extract_sparse_target_support_fp32" in body

    def test_async_8k_sam_rebuild_present(self) -> None:
        sh = SPEC_H.read_text(encoding="utf-8")
        sc = SPEC_CPP.read_text(encoding="utf-8")
        assert "kSamAsyncRebuildTrigger = kSamMaxLen - 1024" in sh
        assert "start_async_rebuild" in sh and "finish_async_rebuild" in sh
        assert "std::launch::async" in sc
        assert "delta_tokens.push_back(tok)" in sc
        assert "std::vector<int32_t> keep(tokens_.end() - 4096, tokens_.end());" not in sc

    def test_per_slot_stoch_cache_paired_cpp_and_python(self) -> None:
        impl = IMPL_H.read_text(encoding="utf-8")
        ex = EXEC_MM.read_text(encoding="utf-8")
        eng = ENGINE_PY.read_text(encoding="utf-8")
        mtp = MTP_PY.read_text(encoding="utf-8")

        assert "struct DsparkPrevDraftSlotSig" in impl
        assert "dspark_prev_draft_by_slot" in impl
        assert "clear_dspark_prev_draft_slot" in impl
        assert "impl_->dspark_prev_draft_by_slot[sl]" in ex
        assert "ps.batch_row == b" in ex
        assert "ps.cycle_id == ref_cycle_id" in ex

        assert "self._v41_stoch_cache_sigs" in eng
        assert "def _clear_stoch_cache_sig" in eng
        assert "def _set_stoch_cache_sig" in eng
        assert "def _match_stoch_cache_sig" in eng
        assert "_match_stoch_cache_sig" in mtp
        assert "_set_stoch_cache_sig" in mtp
        assert "_clear_stoch_cache_sig" in mtp

    def test_mtp_next_tree_plans_wired(self) -> None:
        mtp = MTP_PY.read_text(encoding="utf-8")
        assert "build_fixed_m_swap_plan" in mtp
        assert "next_alt_root_tokens" in mtp
        assert "tp_p2" in mtp
        assert "alt_tok >= 0 and alt_tok != spine[1]" in mtp

        # End-to-end pure-Python check of mtp.py's next_tree_plans Fixed-M swap builder
        from omlx.patches.mlx_lm_mtp import pctree as _pctree

        spine = [10, 20, 30, 40, 50, 60]
        alt_tok = 99
        tplan = _pctree.build_fixed_m_swap_plan(spine, alt_tok, is_stochastic=False, swap=True)
        tp_i = (list(tplan.token_ids), list(tplan.parents))
        assert len(tp_i[0]) == 6 and len(tp_i[1]) == 6
        assert tp_i[0][-1] == alt_tok and tp_i[1][-1] == 0
        # Verify branching detection matches mtp.py:has_branching_tree
        assert any(int(tp_i[1][u]) != u - 1 for u in range(1, len(tp_i[1])))

    def test_fixable1_2_3_5_contract_guards(self) -> None:
        sc = SPEC_CPP.read_text(encoding="utf-8")
        assert "#include <nanobind/ndarray.h>" in sc
        assert "nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>" in sc
        # FIXABLE-2: empty draft_probs treated as has_subprob = true, dropped_flag gated
        assert "if (draft_probs[u].empty()) {\n                // Empty draft distribution represents m_drop == 1.0 (pure sub-probability!)\n                has_subprob = true;\n                break;\n            }" in sc
        assert "const bool dropped_flag = allow_subprob_q_prime" in sc
        # FIXABLE-3: ALL rows clamped to kkt_ma.r_per_req[i]
        sched = SCHED_PY.read_text(encoding="utf-8")
        assert "for i in range(b):\n                    r_per_req[i] = min(r_per_req[i], int(kkt_ma.r_per_req[i]))" in sched
        # FIXABLE-5: preempt/restore defense-in-depth + next_alt_root_tokens wired end-to-end
        fwd_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_forward.mm").read_text(encoding="utf-8")
        assert fwd_mm.count("clear_dspark_prev_draft_slot") >= 2
        ex = EXEC_MM.read_text(encoding="utf-8")
        ext_mm = (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
        dspark_py = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "dspark.py").read_text(encoding="utf-8")
        eng = ENGINE_PY.read_text(encoding="utf-8")
        assert "out.next_alt_root_tokens[b] = best_id;" in ex
        assert 'd["next_alt_root_tokens"] = r.next_alt_root_tokens;' in ext_mm
        assert "alt_root_tokens: _Optional[_Any] = None" in dspark_py
        assert "alt_root_tokens=alt_root" in eng


class TestUP2P11EcoSpecAndSubProbSites:
    def test_all_5_subprob_sites_and_mixed_l2_ban_in_cpp(self) -> None:
        sc = SPEC_CPP.read_text(encoding="utf-8")
        # Site 1 & 2: build_draft_dist allows 0<=z<=1+1e-6 without 1/z renorm when z < 1
        assert "allow_subprob_q_prime" in sc
        assert "0 <= sum <= 1 + 1e-6" in sc
        # Site 3: dropped root samples R'_0, not P_cur
        assert "dropped_root_qp" in sc
        assert "out.dropped_root_qprime = true;" in sc
        # Site 4: truncated spine starts backward loop at d = L - 1
        assert "const int32_t d_start = spine_trunc_qp ? (L - 1) : (L - 2);" in sc
        assert "out.spine_truncated_qprime = true;" in sc
        # Site 5: Q'_rem divides by (1 - Q_0(c1)) preserving m_0
        assert "remove_token_and_renorm_subprob" in sc
        assert "const double denom = 1.0 - q_removed;" in sc
        # Explicit ban on mixed L >= 2 sub-probability Block-Verification HSD
        assert "UP2-P11 BAN: mixed L >= 2 sub-probability Block-Verification HSD is forbidden" in sc

    def test_ecospec_gate_contract_and_budgets(self) -> None:
        mod = _extract_ecospec_module()
        assert mod.ECOSPEC_GATE_TOPK_SNAPSHOT_BYTES == 40 * 32 * 48 == 61440
        assert mod.ECOSPEC_TIER1_DEFERRED_TO_TRACK2 is True
        assert mod.R_MAX_NEURAL == 6
        assert mod.R_MAX_MODE_A == 12
        assert mod.DRAFT_MAX_NEURAL == 5

        # Fail-closed when W0-D5-TRACE missing
        d_miss = mod.evaluate_ecospec_gate_py(
            temperature=0.0, top_k=0, has_w0_trace=False, std_du_40l=0.90, r_pred=0.80,
            delta_t_verify_ms=10.0, t_cycle_ms=100.0, delta_e_tau=-0.05, e_tau=3.4, t_keep_ms=0.1,
        )
        assert not d_miss.enabled and d_miss.mode == "disabled"

        # Fails when std(dU_40L) < 0.60 or r_pred < 0.45
        d_std = mod.evaluate_ecospec_gate_py(
            temperature=0.0, top_k=0, has_w0_trace=True, std_du_40l=0.59, r_pred=0.50,
            delta_t_verify_ms=10.0, t_cycle_ms=100.0, delta_e_tau=-0.05, e_tau=3.4, t_keep_ms=0.1,
        )
        assert not d_std.enabled and not d_std.w0_trace_passed
        d_rp = mod.evaluate_ecospec_gate_py(
            temperature=0.0, top_k=0, has_w0_trace=True, std_du_40l=0.62, r_pred=0.44,
            delta_t_verify_ms=10.0, t_cycle_ms=100.0, delta_e_tau=-0.05, e_tau=3.4, t_keep_ms=0.1,
        )
        assert not d_rp.enabled and not d_rp.w0_trace_passed

        # Fails net-win inequality when dT_verify/T_cycle <= |dE[tau]|/E[tau] + T_Keep/T_cycle
        d_net = mod.evaluate_ecospec_gate_py(
            temperature=0.0, top_k=0, has_w0_trace=True, std_du_40l=0.65, r_pred=0.55,
            delta_t_verify_ms=3.0, t_cycle_ms=100.0, delta_e_tau=-0.20, e_tau=3.4, t_keep_ms=0.5,
        )
        assert not d_net.enabled and d_net.w0_trace_passed and not d_net.net_win_passed

        # Passes with correct mode selection across all 3 legal regimes
        d_t0 = mod.evaluate_ecospec_gate_py(
            temperature=0.0, top_k=0, has_w0_trace=True, std_du_40l=0.65, r_pred=0.55,
            delta_t_verify_ms=15.0, t_cycle_ms=100.0, delta_e_tau=-0.10, e_tau=3.4, t_keep_ms=0.15,
        )
        assert d_t0.enabled and d_t0.mode == "t0_post_draw"

        d_unfilt = mod.evaluate_ecospec_gate_py(
            temperature=0.7, top_k=0, has_w0_trace=True, std_du_40l=0.65, r_pred=0.55,
            delta_t_verify_ms=15.0, t_cycle_ms=100.0, delta_e_tau=-0.10, e_tau=3.4, t_keep_ms=0.15,
        )
        assert d_unfilt.enabled and d_unfilt.mode == "unfiltered_predraw_dcut"

        d_filt = mod.evaluate_ecospec_gate_py(
            temperature=0.7, top_k=64, has_w0_trace=True, std_du_40l=0.65, r_pred=0.55,
            delta_t_verify_ms=15.0, t_cycle_ms=100.0, delta_e_tau=-0.10, e_tau=3.4, t_keep_ms=0.15,
        )
        assert d_filt.enabled and d_filt.mode == "filtered_zero_z_qprime"

        d_filt_big = mod.evaluate_ecospec_gate_py(
            temperature=0.7, top_k=65, has_w0_trace=True, std_du_40l=0.65, r_pred=0.55,
            delta_t_verify_ms=15.0, t_cycle_ms=100.0, delta_e_tau=-0.10, e_tau=3.4, t_keep_ms=0.15,
        )
        assert d_filt_big.enabled and d_filt_big.mode == "unfiltered_predraw_dcut"

    def test_zero_z_subprob_q_prime_math_exact_and_site5_m0_preservation(self) -> None:
        rng = np.random.default_rng(20261225)
        for _ in range(50):
            p = rng.dirichlet(np.ones(16))
            q = rng.dirichlet(np.ones(16))
            keep = rng.random(16) > 0.30
            qp = np.where(keep, q, 0.0)
            res = np.maximum(0.0, p - qp)
            z = float(res.sum())
            r_p = res / z if z > 0.0 else p.copy()
            p_acc = np.minimum(p, qp)
            p_out = p_acc + (1.0 - float(p_acc.sum())) * r_p
            tvd = 0.5 * float(np.abs(p - p_out).sum())
            assert tvd < 1e-14

            # Site 5: Q'_rem preserves missing mass m_0 when dividing by (1 - Q_0(c1))
            nz = np.where(qp > 0)[0]
            if len(nz) >= 2:
                c1 = int(nz[0])
                m0 = 1.0 - float(qp.sum())
                q_rem_fixed = np.where(np.arange(16) == c1, 0.0, qp) / (1.0 - qp[c1])
                expected_sum = (float(qp.sum()) - qp[c1]) / (1.0 - qp[c1])
                assert math.isclose(float(q_rem_fixed.sum()), expected_sum, abs_tol=1e-14)
                assert expected_sum <= 1.0 + 1e-14
                # Missing mass ratio after removing c1 is strictly m0 / (1 - qp[c1])
                assert math.isclose(1.0 - float(q_rem_fixed.sum()), m0 / (1.0 - qp[c1]), abs_tol=1e-14)

    def test_trap3_fallback_to_p_biased(self) -> None:
        p = np.array([0.5, 0.3, 0.15, 0.05])
        q = np.array([0.2, 0.4, 0.25, 0.15])
        keep = np.array([True, False, True, True])
        r0 = np.maximum(0.0, p - q)
        r0 /= r0.sum()
        p_acc = np.where(keep, np.minimum(p, q), 0.0)
        rej_kept = float(np.sum(np.where(keep, np.maximum(0.0, q - p), 0.0)))
        m_drop = float(np.sum(np.where(~keep, q, 0.0)))
        p_trap3 = p_acc + rej_kept * r0 + m_drop * p
        tvd = 0.5 * float(np.abs(p - p_trap3).sum())
        assert tvd > 0.05

    def test_per_slot_stoch_cache_sig_helper_semantics(self) -> None:
        eng_src = ENGINE_PY.read_text(encoding="utf-8")
        m_helpers = re.search(
            r"(    def _clear_stoch_cache_sig\(.*?)(?=\n    def preempt_slot_to_host)",
            eng_src,
            flags=re.S,
        )
        assert m_helpers is not None
        ns: dict[str, object] = {}
        exec(
            "from typing import Any, Sequence\nclass _Fake:\n"
            "    def __init__(self):\n"
            "        self._v41_stoch_cache_sig = None\n"
            "        self._v41_stoch_cache_sigs = {}\n"
            + m_helpers.group(1),
            ns,
        )
        eng = ns["_Fake"]()
        sig = ((3, 7), 0.7, 0.95, 40, 0.0, 1, 5, True)
        eng._set_stoch_cache_sig([3, 7], sig)
        assert eng._match_stoch_cache_sig([3, 7], sig) is True
        # Swapped row order MUST fail closed (no cross-slot buffer aliasing!)
        assert eng._match_stoch_cache_sig([7, 3], sig) is False
        # Resetting unrelated idle slot 9 MUST NOT wipe active slots [3, 7]
        eng._clear_stoch_cache_sig(9)
        assert eng._match_stoch_cache_sig([3, 7], sig) is True
        # Resetting active slot 3 MUST invalidate [3, 7]
        eng._clear_stoch_cache_sig(3)
        assert eng._match_stoch_cache_sig([3, 7], sig) is False
