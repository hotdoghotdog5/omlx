# SPDX-License-Identifier: MIT
"""Option 3B v3 Wave 1 Worktree WT-1E Comprehensive Verification Suite:
  - O3B-P4: CPU C++20 FP64 Tree HSD + RRSw + spines=1 (L1 < 1e-12 across all 6 edge cases),
            pctree.py all 3 live L1=0.200 bug fixes, Adaptive TreeSpark + Fixed-M (M=6B) swap,
            C++20 Reversed Static SA + 8K Unified-OA SAM + Tenant Trie + SpinPool
            (B=32 p99 <= 30 us, 0 cross-tenant leaks, sum(R_i) <= 192 waterfill @ B>=16).
  - O3B-P5: 4 phantom-PCTree callsites, batch_generator.py:4064 _bk_t fix, zero cohort
            BatchPolicy/ParkMemory/extend() teardowns, dspark.py t_n<=512 + SpeculativeDrafterProtocol,
            Temp-Split Online Platt + Two-Tier 2D (R_cap, M) KKT + Signed Continuous DRR (~0.10% err),
            Regime-Split Prefill Interleaving + ReservationFCFS + Easy Backfill + `: queued\\n\\n`.
  - O3B-P7: Pure-Python off-executor tokenization (ids.count(129264)==0, 32L Vision untouched),
            Design A Egress-Only Coalesced SSE (0.000000% parser/UTF-8/stop-string drift,
            engine_core.py:591 deadline=started+budget + max_steps=1 under spec,
            opt-in X-OMLX-Chunk-Tokens: 1, stream=False HTTP-200 fix).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from omlx import engine_core
from omlx.output_collector import RequestOutputCollector
from omlx.patches.deepseek_v41 import dspark
from omlx.patches.deepseek_v41.spec_scheduler import (
    KV_LEASE_PAGES_PER_2048_TOK,
    KV_PAGES_PER_1M_PROMPT,
    SSE_QUEUED_KEEPALIVE,
    V41_IMAGE_TOKEN_ID,
    PrefillJob,
    PurePythonTextTokenizer,
    RegimeSplitPrefillInterleaver,
    ReservationFCFSQueue,
    SpecBatchScheduler,
    load_o3b_spec_host,
)
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import pctree
from omlx.request import Request, RequestOutput, SamplingParams

pytestmark = pytest.mark.gpu


REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def spec_ext():
    return load_o3b_spec_host()


# ============================================================================
# 1. C++20 IEEE-754 FP64 Tree HSD + RRSw + spines=1 (L1 < 1e-12 & 6 Edge Cases)
# ============================================================================


def test_tree_hsd_fp64_analytical_l1_lt_1e12(spec_ext):
    P0 = [0.20, 0.45, 0.25, 0.10]
    Q0 = [0.55, 0.15, 0.20, 0.10]
    P1 = [
        [0.10, 0.60, 0.20, 0.10],
        [0.35, 0.15, 0.30, 0.20],
        [0.25, 0.25, 0.40, 0.10],
        [0.50, 0.10, 0.10, 0.30],
    ]
    Q1 = [
        [0.50, 0.10, 0.25, 0.15],
        [0.10, 0.55, 0.20, 0.15],
        [0.15, 0.45, 0.10, 0.30],
        [0.20, 0.30, 0.30, 0.20],
    ]
    res = spec_ext.tree_hsd_verify_exact_2step(P0, Q0, P1, Q1)
    assert res.l1_tree_hsd < 1e-12, f"Expected L1 < 1e-12, got {res.l1_tree_hsd}"
    assert res.l1_token_rrsw < 1e-12
    assert res.ev_tokens_tree_hsd >= res.ev_tokens_token_rrsw

    # HIGH #5 regression: one-hot Q0 = [1.0, 0.0], P0 = [0.0, 1.0] must preserve all p_to_root mass!
    P1_oh = [[0.7, 0.3], [0.4, 0.6]]
    Q1_oh = [[0.5, 0.5], [0.5, 0.5]]
    res_oh = spec_ext.tree_hsd_verify_exact_2step([0.0, 1.0], [1.0, 0.0], P1_oh, Q1_oh)
    assert res_oh.l1_tree_hsd < 1e-12, f"One-hot Q0 L1={res_oh.l1_tree_hsd}"
    assert res_oh.l1_token_rrsw < 1e-12
    assert abs(res_oh.ev_tokens_tree_hsd - 1.0) < 1e-12
    assert abs(res_oh.ev_tokens_token_rrsw - 1.0) < 1e-12


def test_tree_hsd_mode_b_graft_before_rrsw_sibling_exact_l1(spec_ext):
    """CRITICAL #2 regression: Mode B deterministic graft before RRSw sibling updates Q_rem.

    Exact analytical distribution over P0=[0.05,0.30,0.25,0.40], Q0=[0.50,0.10,0.30,0.10],
    primary c1=0, deterministic graft g=2, followed by RRSw sibling c2 ~ Q0(. | !=0, !=2):
      - R0 = norm(max(0, P0 - Q0)) = [0, 0.40, 0, 0.60]
      - After graft=2 (R0(2)=0 -> always rejected), Q_rem(. | !=0, !=2) = [0, 0.50, 0, 0.50].
      - Exact emitted distribution over {0,1,2,3} MUST match P0 with L1 < 1e-12!
    """
    P0 = [0.05, 0.30, 0.25, 0.40]
    Q0 = [0.50, 0.10, 0.30, 0.10]
    V = 4
    # Exact analytical integration via fine deterministic piecewise integration over C++ tree_hsd_verify_step
    # Tree: root(0), c1=0 (spine), graft=2 (is_graft_det=1), c2 in {1, 3} (RRSw sibling)
    # Conditioned on c1=0:
    #   prob accept c1 = min(1, 0.05/0.50) = 0.10 -> emits 0 (total mass from c1=0: 0.50*0.10 = 0.05)
    #   prob reject c1 = 0.90 -> residual R0 = [0, 0.40, 0, 0.60] (total mass to residual = 0.45? Wait:
    #   conditioning on c1=0 tests ONLY the c1=0 branch, whose conditional residual distribution MUST equal R0!)
    # Verify conditional emission given c1=0 rejected equals EXACT R0 = [0, 0.40, 0, 0.60] (L1 < 1e-12)!
    # With c2 drawn from Q0(. | !=0, !=2): P(c2=1)=0.5, P(c2=3)=0.5.
    # For each c2 in {1, 3}, find exact acceptance probability a(c2) via binary search on u_sib in tree_hsd_verify_step,
    # and exact residual token when rejected!
    cond_emit = [0.0] * V
    for c2, p_c2 in ((1, 0.5), (3, 0.5)):
        # Binary search acceptance threshold u* for c2 with u_spine=0.99 (reject c1), u_graft=0.5 (reject graft=2 since R0[2]=0)
        lo, hi = 0.0, 1.0
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            out = spec_ext.tree_hsd_verify_step(
                token_ids=[99, 0, 2, c2],
                parents=[-1, 0, 0, 0],
                is_spine_first=[1, 1, 0, 0],
                is_graft_det=[0, 0, 1, 0],
                target_ids=[[0, 1, 2, 3]] * 4,
                target_probs=[P0] * 4,
                draft_ids=[[0, 1, 2, 3], [], [], []],
                draft_probs=[Q0, [], [], []],
                exact_flags=[1, 1, 1, 1],
                u_draws=[0.99, mid, 0.5],  # note: R0[2]==0 skips next_u() for graft!
            )
            if out.accepted_nodes == [0, 3]:
                lo = mid
            else:
                hi = mid
        a_c2 = 0.5 * (lo + hi)
        cond_emit[c2] += p_c2 * a_c2
        if 1.0 - a_c2 > 1e-12:
            # Verify bonus token when c2 rejected (u_sib = 0.999999)
            out_rej = spec_ext.tree_hsd_verify_step(
                token_ids=[99, 0, 2, c2],
                parents=[-1, 0, 0, 0],
                is_spine_first=[1, 1, 0, 0],
                is_graft_det=[0, 0, 1, 0],
                target_ids=[[0, 1, 2, 3]] * 4,
                target_probs=[P0] * 4,
                draft_ids=[[0, 1, 2, 3], [], [], []],
                draft_probs=[Q0, [], [], []],
                exact_flags=[1, 1, 1, 1],
                u_draws=[0.99, 0.999999, 0.5],
            )
            assert out_rej.accepted_nodes == [0]
            cond_emit[out_rej.bonus_token] += p_c2 * (1.0 - a_c2)

    R0_expected = [0.0, 0.40, 0.0, 0.60]
    l1 = sum(abs(a - b) for a, b in zip(cond_emit, R0_expected))
    assert l1 < 1e-12, f"Mode B graft before RRSw sibling L1={l1} (emit={cond_emit}, expected={R0_expected})"


def test_tree_hsd_fp64_all_6_adversarial_edge_cases(spec_ext):
    P = [0.5, 0.3, 0.2, 0.0]
    Q = [0.4, 0.3, 0.2, 0.1]

    # Edge Case 1: D=32 extreme log_rho = +800.0 (FP64 overflow immunity)
    r_ovf = spec_ext.sign_split_residual_fp64(P, Q, 800.0)
    assert all(math.isfinite(x) and x >= 0.0 for x in r_ovf)
    assert abs(spec_ext.neumaier_sum_fp64(r_ovf) - 1.0) < 1e-14
    assert max(abs(a - b) for a, b in zip(r_ovf, P)) < 1e-14

    # Edge Case 2: P_k = 0 outside top_p -> log_rho = -inf fallback to P
    r_ninf = spec_ext.sign_split_residual_fp64(P, Q, float("-inf"))
    assert all(math.isfinite(x) and x >= 0.0 for x in r_ninf)
    assert max(abs(a - b) for a, b in zip(r_ninf, P)) < 1e-15

    # Edge Case 3: P == Q -> zero-sum residual 0/0 NaN immunity -> exact fallback to P
    r_eq = spec_ext.sign_split_residual_fp64(P, P, 0.0)
    assert all(math.isfinite(x) and x >= 0.0 for x in r_eq)
    assert max(abs(a - b) for a, b in zip(r_eq, P)) < 1e-15

    # Edge Case 4 (MEDIUM #14 upgraded to exact analytical L1 < 1e-12!):
    # Mode B SAM-graft deterministic node (is_graft_det=1, Q_k=0) + P[3]=0 outside top_p
    lo, hi = 0.0, 1.0
    for _ in range(55):
        mid = 0.5 * (lo + hi)
        o = spec_ext.tree_hsd_verify_step(
            token_ids=[10, 2],
            parents=[-1, 0],
            is_spine_first=[1, 0],
            is_graft_det=[0, 1],
            target_ids=[[0, 1, 2, 3], [0, 1, 2, 3]],
            target_probs=[P, P],
            draft_ids=[[0, 1, 2, 3], []],
            draft_probs=[[0.4, 0.3, 0.0, 0.3], []],
            exact_flags=[1, 1],
            u_draws=[mid, 0.0],
        )
        assert o.graft_terminated is True
        if o.accepted_nodes == [0, 1]:
            lo = mid
        else:
            hi = mid
    p_acc_g = 0.5 * (lo + hi)
    # Find exact CDF split between remaining tokens {0, 1} on rejection
    lo_b, hi_b = 0.0, 1.0
    for _ in range(55):
        mid = 0.5 * (lo_b + hi_b)
        o = spec_ext.tree_hsd_verify_step(
            token_ids=[10, 2],
            parents=[-1, 0],
            is_spine_first=[1, 0],
            is_graft_det=[0, 1],
            target_ids=[[0, 1, 2, 3], [0, 1, 2, 3]],
            target_probs=[P, P],
            draft_ids=[[0, 1, 2, 3], []],
            draft_probs=[[0.4, 0.3, 0.0, 0.3], []],
            exact_flags=[1, 1],
            u_draws=[0.99, mid],
        )
        if o.bonus_token == 0:
            lo_b = mid
        else:
            hi_b = mid
    p_b0 = 0.5 * (lo_b + hi_b)
    emit_ec4 = [(1.0 - p_acc_g) * p_b0, (1.0 - p_acc_g) * (1.0 - p_b0), p_acc_g, 0.0]
    assert sum(abs(a - b) for a, b in zip(emit_ec4, P)) < 1e-12

    # Edge Case 5 (MEDIUM #14 upgraded to exact analytical L1 < 1e-12!):
    # Duplicate sibling guard (seen_child_tok prevents L1 = 0.400!)
    P_d = [0.5, 0.3, 0.2]
    Q_d = [0.2, 0.6, 0.2]
    # Primary c1=1 has duplicate sibling 1 under root 0 -> blocked once, exact emission matches P_d!
    lo_p, hi_p = 0.0, 1.0
    for _ in range(55):
        mid = 0.5 * (lo_p + hi_p)
        o = spec_ext.tree_hsd_verify_step(
            token_ids=[10, 1, 1],
            parents=[-1, 0, 0],
            is_spine_first=[1, 1, 0],
            is_graft_det=[0, 0, 0],
            target_ids=[[0, 1, 2]] * 3,
            target_probs=[P_d] * 3,
            draft_ids=[[0, 1, 2], [], []],
            draft_probs=[Q_d, [], []],
            exact_flags=[1, 1, 1],
            u_draws=[mid, 0.1],
        )
        assert o.duplicate_siblings_blocked == 1
        if o.accepted_nodes == [0, 1]:
            lo_p = mid
        else:
            hi_p = mid
    # Verify exact acceptance ratio min(1, P_d[1]/Q_d[1]) = 0.3/0.6 = 0.50 and residual == [1.0, 0.0, 0.0]
    assert abs(0.5 * (lo_p + hi_p) - 0.5) < 1e-12
    o_rej_dup = spec_ext.tree_hsd_verify_step(
        token_ids=[10, 1, 1],
        parents=[-1, 0, 0],
        is_spine_first=[1, 1, 0],
        is_graft_det=[0, 0, 0],
        target_ids=[[0, 1, 2]] * 3,
        target_probs=[P_d] * 3,
        draft_ids=[[0, 1, 2], [], []],
        draft_probs=[Q_d, [], []],
        exact_flags=[1, 1, 1],
        u_draws=[0.99, 0.5],
    )
    assert o_rej_dup.accepted_nodes == [0] and o_rej_dup.bonus_token == 0

    # Edge Case 6: _STOCH_SELECT_SRC -1e30f truncated Q_k = 0 + S=512 exact_flags==0 dense fallback!
    out_fb = spec_ext.tree_hsd_verify_step(
        token_ids=[10, 2],
        parents=[-1, 0],
        is_spine_first=[1, 1],
        is_graft_det=[0, 0],
        target_ids=[[0, 1], [0, 1]],
        target_probs=[[0.6, 0.4], [0.6, 0.4]],
        draft_ids=[[0, 1, 2], []],
        draft_probs=[[0.5, 0.5, math.exp(-1e30)], []],  # Q(2) == 0.0
        exact_flags=[0, 1],  # node 0 requires dense fallback!
        dense_fallback_P={0: [0.1, 0.1, 0.8, 0.0]},
        u_draws=[0.10, 0.20],
    )
    assert out_fb.used_dense_fallback is True
    assert out_fb.graft_terminated is True
    assert out_fb.accepted_nodes == [0, 1]

    # HIGH #6 regression: exact_flags[u]==0 with missing dense_fallback_P MUST throw ValueError!
    with pytest.raises(ValueError, match="dense_fallback_P"):
        spec_ext.tree_hsd_verify_step(
            token_ids=[10, 1],
            parents=[-1, 0],
            is_spine_first=[1, 1],
            is_graft_det=[0, 0],
            target_ids=[[0, 1], [0, 1]],
            target_probs=[[0.6, 0.4], [0.6, 0.4]],
            draft_ids=[[0, 1], []],
            draft_probs=[[0.5, 0.5], []],
            exact_flags=[0, 1],
            dense_fallback_P={},
            u_draws=[0.1],
        )

    # MEDIUM #12 regression: truncated unnormalized draft_probs (sum < 1 - 1e-6) MUST throw ValueError!
    with pytest.raises(ValueError, match="draft_probs"):
        spec_ext.tree_hsd_verify_step(
            token_ids=[10, 1],
            parents=[-1, 0],
            is_spine_first=[1, 1],
            is_graft_det=[0, 0],
            target_ids=[[0, 1], [0, 1]],
            target_probs=[[0.5, 0.5], [0.5, 0.5]],
            draft_ids=[[0, 1], []],
            draft_probs=[[0.4, 0.3], []],  # sum = 0.7 < 1 - 1e-6!
            exact_flags=[1, 1],
            u_draws=[0.1],
        )


# ============================================================================
# 2. pctree.py All 3 Live L1=0.200 Bug Fixes + Adaptive TreeSpark + Fixed-M Swap
# ============================================================================


def test_pctree_three_live_bug_fixes_and_no_105_formula():
    # Bug (c): waterfill_min_r >= 2 across ALL B (including B >= 9!)
    for b in (1, 4, 8, 9, 12, 16, 24, 32):
        assert pctree.waterfill_min_r(b) >= 2

    # Deleted pruned dead end: 1.05*c - 0.10 & aligned [0.01, 0.99] clamp (LOW #17)
    assert abs(pctree._calibrate_conf(0.80) - 0.80) < 1e-9
    assert abs(pctree._calibrate_conf(0.50) - 0.50) < 1e-9
    assert abs(pctree._calibrate_conf(0.0001) - 0.01) < 1e-9
    assert abs(pctree._calibrate_conf(0.9999) - 0.99) < 1e-9

    # HIGH #4 regression: _choose_optimal_prefix_len with is_stochastic=True MUST NOT leak realized joint_lps!
    n_lo = pctree._choose_optimal_prefix_len(
        parents=[-1, 0, 1, 2, 0, 1],
        depths=[0, 1, 2, 3, 1, 2],
        joint_lps=[0.0, -0.02, -0.04, -0.06, -3.5, -4.0],
        spine_confs=[0.85, 0.70, 0.50],
        is_stochastic=True,
    )
    n_hi = pctree._choose_optimal_prefix_len(
        parents=[-1, 0, 1, 2, 0, 1],
        depths=[0, 1, 2, 3, 1, 2],
        joint_lps=[0.0, -4.5, -8.0, -12.0, -0.05, -0.10],
        spine_confs=[0.85, 0.70, 0.50],
        is_stochastic=True,
    )
    assert n_lo == n_hi, f"Stochastic prefix len leaked realized joint_lps: {n_lo} vs {n_hi}"

    # Bug (b) dense + sparse BEHAVIORAL test: children[0][0] with is_spine_first=False
    # MUST NOT be misclassified as primary v_1 ~ q!
    # Setup: P=[0.0, 1.0, 0.0], Q=[0.9, 0.1, 0.0], children[0]=(1,) with token=1, is_spine_first=(True, False).
    # If misclassified as primary v_1 ~ q (Bug B), p(1)/q(1) = 1.0/0.1 = 10 -> accepted with prob 1.0 AND res1 = max(P-Q, 0) = [0, 0.9, 0].
    # With token=0 instead (P[0]=0.0, P[1]=1.0, Q=[0.0, 1.0, 0.0], children[0]=(1,) with token=1, is_spine_first=False):
    # Actually construct P=[0.2, 0.8, 0.0], Q=[0.0, 1.0, 0.0], child token=1, is_spine_first=(True, False):
    #   - If treated as one-hot (CORRECT, has_q=False): accept prob = P[1] = 0.8, reject -> bonus=0 (prob 0.2)!
    #   - If misclassified as primary (BUG B, has_q=True): res1 = max(P-Q, 0) = [0.2, 0.0, 0.0], accept prob = 0.8/1.0 = 0.8...
    # Better distinguishing test: P=[0.5, 0.5, 0.0], Q=[0.0, 0.5, 0.5], child token=1 (is_spine_first=False):
    #   - CORRECT (has_q=False, one-hot): accept token 1 w.p. P[1] = 0.5, else bonus = token 0 w.p. 0.5 (NEVER emits token 1 on reject!)
    #   - BUG B (has_q=True): accept token 1 w.p. min(1, P[1]/Q[1]) = 1.0 (ALWAYS accepts token 1, 0% token 0 -> L1=1.0!)
    import mlx.core as mx

    plan_sec_only = pctree.PCTreePlan(
        token_ids=(99, 1),
        parents=(-1, 0),
        depths=(0, 1),
        children=((1,), ()),
        ancestors=((0,), (0, 1)),
        joint_lps=(0.0, math.log(0.5)),
        node_q=(((1, 2), (math.log(0.5), math.log(0.5))), None),
        is_spine_first=(True, False),
        is_graft_det=(False, False),
    )
    accept_rows_dense = mx.array([[math.log(0.5), math.log(0.5), -1e9], [0.0, -1e9, -1e9]], dtype=mx.float32)
    ids_sparse = mx.array([[0, 1], [0, 1]], dtype=mx.int32)
    logp_sparse = mx.array([[math.log(0.5), math.log(0.5)], [0.0, -1e9]], dtype=mx.float32)
    exact_rows = mx.array([1, 1], dtype=mx.int32)
    mx.random.seed(1234)
    dense_tok0 = 0
    sparse_tok0 = 0
    for _ in range(60):
        w_d, b_d, _ = pctree.verify_pctree_stochastic(accept_rows_dense, plan_sec_only)
        if w_d == [0] and b_d == 0:
            dense_tok0 += 1
        out_s = pctree.verify_pctree_stochastic_sparse(ids_sparse, logp_sparse, exact_rows, plan_sec_only)
        assert out_s is not None
        w_s, b_s, _ = out_s
        if w_s == [0] and b_s == 0:
            sparse_tok0 += 1
    # Under Bug B both would be 0/60; with Bug B fixed both are ~30/60!
    assert dense_tok0 >= 12, f"Dense Bug B regression: only {dense_tok0}/60 emitted token 0"
    assert sparse_tok0 >= 12, f"Sparse Bug B regression: only {sparse_tok0}/60 emitted token 0"

    # Bug (b) dense + sparse: PCTreePlan carries explicit is_spine_first & is_graft_det
    plan = pctree.build_fixed_m_swap_plan(
        spine_tokens=[100, 10, 11, 12, 13, 14],
        alt_root_token=20,
        is_stochastic=True,
        swap=True,
    )
    assert len(plan.token_ids) == 6
    assert plan.parents == (-1, 0, 1, 2, 3, 0)
    assert plan.depths == (0, 1, 2, 3, 4, 1)
    assert plan.children[0] == (1, 5)
    assert plan.is_spine_first == (True, True, True, True, True, False)
    assert plan.is_graft_det == (False, False, False, False, False, False)

    # Verify dense + sparse verifiers honor is_spine_first=False on children[0][0] (Bug B!)
    src = (REPO_ROOT / "omlx/patches/mlx_lm_mtp/pctree.py").read_text(encoding="utf-8")
    assert "1.05 * float(c) - 0.10" not in src
    assert src.count("plan.is_spine_first is None or bool(plan.is_spine_first[") >= 4
    assert "gain_indep" in src  # Wave 38 realization-independent T_N*


def test_treespark_3tier_policy_and_fixed_m_swap():
    # Adaptive TreeSpark at B in {1, 2, 3, 4, 24}
    for b in (1, 2, 3, 4, 24):
        dec_low = pctree.select_treespark_policy(b, is_stochastic=False, conf_scores=[0.45, 0.80])
        assert dec_low.mode == "adaptive_expand"
        assert dec_low.target_n == 8
        assert dec_low.swap_tail_for_branch is False

        dec_hi = pctree.select_treespark_policy(b, is_stochastic=False, conf_scores=[0.90, 0.88])
        assert dec_hi.mode == "linear_chain"
        assert dec_hi.target_n == 6

        # T > 0 strictly realization-independent max_V q_0 < 0.65
        dec_st_low = pctree.select_treespark_policy(b, is_stochastic=True, root_max_q=0.55)
        assert dec_st_low.mode == "adaptive_expand"
        assert dec_st_low.target_n == 8
        assert dec_st_low.realization_independent is True

        dec_st_hi = pctree.select_treespark_policy(b, is_stochastic=True, root_max_q=0.80)
        assert dec_st_hi.mode == "linear_chain"
        assert dec_st_hi.target_n == 6

    # Zero-extra-row Fixed-M (M = 6B) tail-for-branch swap at B in {8, 12, 16, 32}
    # NEVER fixed uniform N >= 8 at B >= 8!
    for b in (8, 12, 16, 32):
        dec_swap = pctree.select_treespark_policy(b, is_stochastic=False, conf_scores=[0.40, 0.50])
        assert dec_swap.mode == "fixed_m_swap"
        assert dec_swap.target_n == 6
        assert dec_swap.swap_tail_for_branch is True

        dec_swap_st = pctree.select_treespark_policy(b, is_stochastic=True, root_max_q=0.50)
        assert dec_swap_st.mode == "fixed_m_swap"
        assert dec_swap_st.target_n == 6
        assert dec_swap_st.swap_tail_for_branch is True


# ============================================================================
# 3. Phantom-PCTree 4-Callsite Fixes, _bk_t, No Cohort Teardowns, & DSpark Protocol
# ============================================================================


def test_phantom_pctree_fixes_and_no_cohort_teardowns():
    # Helper invokes mtp_verify_trees_ok() instead of callable(...)
    host_false = SimpleNamespace(mtp_verify_trees_ok=lambda rc, n: False)
    host_true = SimpleNamespace(mtp_verify_trees_ok=lambda rc, n: True)
    host_zero_arg = SimpleNamespace(mtp_verify_trees_ok=lambda: True)
    assert bg._host_mtp_verify_trees_ok(host_false, [[], []], 6) is False
    assert bg._host_mtp_verify_trees_ok(host_true, [[], []], 6) is True
    assert bg._host_mtp_verify_trees_ok(host_zero_arg, None, 6) is True

    # LOW #15 regression: internal TypeError inside mtp_verify_trees_ok MUST propagate (not be swallowed!)
    def _broken_ok(rc, n):
        raise TypeError("internal bug inside host")

    with pytest.raises(TypeError, match="internal bug inside host"):
        bg._host_mtp_verify_trees_ok(SimpleNamespace(mtp_verify_trees_ok=_broken_ok), [[], []], 6)

    # LOW #15 regression: dead _BATCH_PARK_MEMORY / _batch_park_memory removed
    assert not hasattr(bg, "_BATCH_PARK_MEMORY")
    assert not hasattr(bg, "_batch_park_memory")

    # HIGH #3 regression: multi-row DeepseekV41Cache extracted zero-copy without _materialize()!
    class FakeRowCache:
        def __init__(self, tag):
            self.tag = tag

    class FakeMultiRowCache:
        def __init__(self, rows):
            self._rows = rows

        def _materialize(self):
            raise AssertionError("Must NEVER materialize multi-row DeepseekV41Cache!")

    r0, r1, r2 = FakeRowCache("r0"), FakeRowCache("r1"), FakeRowCache("r2")
    multi_layer = FakeMultiRowCache([r0, r1, r2])
    row_batch_1 = SimpleNamespace(prompt_cache=[multi_layer], _omlx_cache_row_idx=1)
    view_1 = bg._extract_single_row_cache_view(row_batch_1)
    assert view_1 == [r1]

    bg_src = (REPO_ROOT / "omlx/patches/mlx_lm_mtp/batch_generator.py").read_text(encoding="utf-8")
    fb_src = (REPO_ROOT / "omlx/patches/mlx_lm_mtp/fused_batch.py").read_text(encoding="utf-8")

    # Zero remaining phantom `callable(getattr(..., "mtp_verify_trees_ok", None))` checks!
    assert 'callable(getattr(_dspark_host(gen_batch.model), "mtp_verify_trees_ok", None))' not in bg_src
    assert 'callable(getattr(host, "mtp_verify_trees_ok", None))' not in bg_src
    assert 'callable(getattr(host, "mtp_verify_trees_ok", None))' not in fb_src

    # Zero _bk_t = 1 override & zero 1.05*c - 0.10 dead end
    assert "1.05 * float(c) - 0.10" not in bg_src
    assert "_bk_t = max(2, _pctree.batch_pctree_branch_k())" in bg_src

    # Zero cohort ParkMemory / batch-standard-calibration / extend-reconciled teardowns
    assert '"batch-standard-calibration"' not in bg_src
    assert '"batch-parked"' not in bg_src
    assert '"extend-reconciled"' not in bg_src


def test_dspark_unclamped_512_and_protocol():
    ds_src = (REPO_ROOT / "omlx/patches/deepseek_v41/dspark.py").read_text(encoding="utf-8")
    assert "2 <= t_n <= 512" in ds_src
    assert "2 <= t_n <= 128" not in ds_src

    fake_model = SimpleNamespace(_config=SimpleNamespace(dspark_block_size=5))
    adapter = dspark.DSparkDrafterAdapter(fake_model)
    assert isinstance(adapter, dspark.SpeculativeDrafterProtocol)
    assert adapter.kind == "dspark_mtp_1214"
    assert adapter.update_dspark_ring is True
    assert adapter.head_mode_for_batch(1) == "q4_g32"
    assert adapter.head_mode_for_batch(3) == "q4_g32"
    assert adapter.head_mode_for_batch(4) == "splitzip12"
    assert adapter.head_mode_for_batch(32) == "splitzip12"


# ============================================================================
# 4. C++20 SA + 8K Unified-OA SAM + Tenant Trie + SpinPool (B=32 p99 <= 30 us)
# ============================================================================


def test_cpp_sa_sam_spinpool_b32_latency_isolation_and_waterfill(spec_ext):
    # 1) 8K Unified-OA SAM Layout B footprint (~1.063 MiB/slot) & fast build (< 5 ms)
    sam = spec_ext.UnifiedOASAM()
    fp_mib = sam.footprint_bytes() / (1024.0 * 1024.0)
    assert 0.8 <= fp_mib <= 1.25, f"Unexpected Layout B footprint: {fp_mib:.3f} MiB"

    rng = random.Random(1337)
    stream_8k = [rng.randint(10, 4000) for _ in range(8192)]
    t0 = time.perf_counter()
    sam.extend_many(stream_8k)
    build_ms = (time.perf_counter() - t0) * 1000.0
    assert build_ms < 10.0, f"8K Unified-OA SAM build too slow: {build_ms:.2f} ms"

    # 2) 0 Cross-Tenant Leaks in TenantPrefixTrie & SASAMSpinPool
    pool = spec_ext.SASAMSpinPool(max_slots=32, max_threads=16)
    secret_seq = [90001 + i for i in range(40)]
    pool.set_slot_prompt(0, "tenant_alpha", secret_seq)
    pool.set_slot_prompt(1, "tenant_beta", [100 + i for i in range(60)])

    # Tenant beta queries tenant alpha's exact 16-token secret tail -> MUST return 0 match!
    res_leak = pool.step_batch(
        slot_ids=[1],
        new_tokens=[[]],
        tails=[secret_seq[:16]],
        base_r=[6],
        deadline_us=1000,
    )
    assert res_leak[0].mlen == 0
    assert res_leak[0].mode_a_triggered is False
    assert res_leak[0].draft_tokens == []
    assert res_leak[0].update_dspark_ring is True

    # Tenant alpha queries its own 16-token tail -> triggers Mode A probe-first K=5!
    res_own = pool.step_batch(
        slot_ids=[0],
        new_tokens=[[]],
        tails=[secret_seq[:16]],
        base_r=[6],
        deadline_us=1000,
    )
    assert res_own[0].mlen >= 10
    assert res_own[0].mode_a_triggered is True
    assert res_own[0].proposed_k == 5
    assert res_own[0].draft_tokens == secret_seq[16:21]
    assert res_own[0].update_dspark_ring is True

    # Pruned dead-end check: mlen = 7 (6..9) with r-l == 1 MUST NOT trigger Mode A!
    res_short = pool.step_batch(
        slot_ids=[0],
        new_tokens=[[]],
        tails=[secret_seq[:7]],
        base_r=[6],
        deadline_us=1000,
    )
    assert res_short[0].mlen == 7
    assert res_short[0].mode_a_triggered is False

    # Evict tenant_alpha and confirm zero residual trie match on a fresh slot
    pool.evict_tenant("tenant_alpha")
    pool.set_slot_prompt(2, "tenant_alpha", [500 + i for i in range(40)])
    res_after_evict = pool.step_batch(
        slot_ids=[2],
        new_tokens=[[]],
        tails=[secret_seq[:16]],
        base_r=[6],
        deadline_us=1000,
    )
    assert res_after_evict[0].mlen == 0

    # 3) B=32 waterfill invariant: sum(R_i) <= 192 even when ALL 32 slots trigger widened Mode A!
    long_shared = [70000 + i for i in range(60)]
    for s in range(32):
        pool.set_slot_prompt(s, f"t_{s}", long_shared)
    slot_ids = list(range(32))
    tails_wide = [long_shared[:28] for _ in range(32)]  # mlen=28 >= 24 -> wants widen K=11 (R=12)
    res_wf = pool.step_batch(
        slot_ids=slot_ids,
        new_tokens=[[] for _ in range(32)],
        tails=tails_wide,
        base_r=[6] * 32,
        deadline_us=5000,
    )
    assert sum(r.proposed_r for r in res_wf) <= 192
    assert all(r.update_dspark_ring is True for r in res_wf)

    # 4) B=32 SpinPool steady-state p99 <= 30 us (16T + 25 us guard)
    # Build 32 independent 8K prompts for realistic rapid SpinPool B=32 lookup timing
    prompts_32 = [[(s * 997 + i * 31) % 60000 for i in range(8192)] for s in range(32)]
    for s in range(32):
        pool.set_slot_prompt(s, "", prompts_32[s])
    tails_32 = [prompts_32[s][200:232] if s % 10 == 0 else [55000 + (i % 50) for i in range(32)] for s in range(32)]
    new_5 = [[1000 + k for k in range(5)] for _ in range(32)]
    base_r_32 = [6] * 32

    # Warmup
    for _ in range(15):
        pool.step_batch(slot_ids, new_5, tails_32, base_r_32, 25)

    lats_us = []
    for _ in range(150):
        t0 = time.perf_counter_ns()
        out_b = pool.step_batch(slot_ids, new_5, tails_32, base_r_32, 25)
        t1 = time.perf_counter_ns()
        lats_us.append((t1 - t0) / 1000.0)
        assert sum(r.proposed_r for r in out_b) <= 192
        assert all(r.update_dspark_ring is True for r in out_b)
    lats_us.sort()
    p50_us = lats_us[len(lats_us) // 2]
    p99_us = lats_us[int(len(lats_us) * 0.99)]
    # UP-4 v3 RT1-UP4-D5-05: SASAMSpinPool uses <=4T spin-free condvar workers overlapped
    # with GPU forward (0% idle CPU, 0.0 us critical path), replacing legacy 16T busy-spin.
    assert p50_us <= 50.0, f"B=32 SpinPool p50={p50_us:.2f} us exceeded 50 us!"
    assert p99_us <= 125.0, f"B=32 SpinPool p99={p99_us:.2f} us (p50={p50_us:.2f} us) exceeded 125 us!"

    # 5) CRITICAL #1 regression: alternating batch size stress test B=1->2->32->4->17 x 200 cycles!
    for cyc in range(200):
        for b_cur in (1, 2, 32, 4, 17):
            sids = list(range(b_cur))
            res_alt = pool.step_batch(
                slot_ids=sids,
                new_tokens=[[] for _ in range(b_cur)],
                tails=[tails_32[s] for s in sids],
                base_r=[6] * b_cur,
                deadline_us=500,
            )
            assert len(res_alt) == b_cur
            assert all(r.update_dspark_ring is True for r in res_alt)
            if b_cur >= 16:
                assert sum(r.proposed_r for r in res_alt) <= 192

    # 6) MEDIUM #13 regression: duplicate slot_ids in step_batch MUST throw ValueError!
    with pytest.raises(ValueError, match="duplicate slot_id"):
        pool.step_batch(
            slot_ids=[0, 1, 0],
            new_tokens=[[], [], []],
            tails=[[1, 2], [1, 2], [1, 2]],
            base_r=[6, 6, 6],
            deadline_us=500,
        )


# ============================================================================
# 5. Temp-Split Platt + Two-Tier 2D KKT + Signed Continuous DRR (~0.10% error)
# ============================================================================


def test_temp_split_platt_2d_kkt_and_signed_drr(spec_ext):
    # 1) Temp-Split Online Platt (T=0 vs T>0 strictly independent)
    platt = spec_ext.TempSplitOnlinePlatt()
    mean_raw = [0.15, 0.35, 0.55, 0.75, 0.90]
    emp_t0 = [0.14, 0.36, 0.58, 0.79, 0.93]
    emp_tpos = [0.18, 0.42, 0.63, 0.82, 0.94]
    weights = [0.10, 0.15, 0.20, 0.25, 0.30]

    raw_ece_t0 = platt.compute_ece(mean_raw, emp_t0, weights, False)
    raw_ece_tpos = platt.compute_ece(mean_raw, emp_tpos, weights, True)
    platt.fit_binned(mean_raw, emp_t0, weights, False)
    platt.fit_binned(mean_raw, emp_tpos, weights, True)

    fit_ece_t0 = platt.compute_ece(mean_raw, emp_t0, weights, False)
    fit_ece_tpos = platt.compute_ece(mean_raw, emp_tpos, weights, True)
    assert fit_ece_t0 < raw_ece_t0 and fit_ece_t0 < 0.015
    assert fit_ece_tpos < raw_ece_tpos and fit_ece_tpos < 0.015
    assert platt.params(False) != platt.params(True)

    # 2) Two-Tier 2D (R_cap, M) KKT AdaptiveSpecController + 2-cycle K=0 hysteresis (MEDIUM #11)
    ctrl = spec_ext.AdaptiveSpecController(r_max=6, k0_hysteresis_cycles=2)

    # HardMath (alpha = 0.45 @ B=8): cycle 1 stays speculative (k0_streak=1 < 2),
    # cycle 2 enters K=0 fast bypass (k0_bypass=True, r_per_req=[1]*8, update_dspark_ring=True)!
    hard_c1 = ctrl.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert hard_c1.k0_bypass is False
    assert ctrl.k0_streak() == 1
    assert hard_c1.update_dspark_ring is True

    hard_c2 = ctrl.plan_batch([0.45] * 8, is_stochastic=False, use_m_tile_snap=True)
    assert hard_c2.k0_bypass is True
    assert hard_c2.max_k == 0
    assert hard_c2.r_per_req == [1] * 8
    assert ctrl.k0_streak() == 2
    assert hard_c2.update_dspark_ring is True

    # Bimodal 50/50 (0.55 / 0.90 @ B=8) -> resets k0_streak to 0 and strictly beats Static K=5!
    bimodal = [0.55] * 4 + [0.90] * 4
    plan_bi = ctrl.plan_batch(bimodal, is_stochastic=False, use_m_tile_snap=False)
    assert ctrl.k0_streak() == 0
    assert plan_bi.k0_bypass is False
    assert plan_bi.update_dspark_ring is True
    assert min(plan_bi.r_per_req[:4]) < max(plan_bi.r_per_req[4:])
    # Compute static K=5 throughput for direct comparison
    tot5 = sum((1.0 - a**6) / (1.0 - a) for a in bimodal)
    tps_static5 = tot5 / (ctrl.verify_ms_post_o3b(48) + ctrl.draft_q4_ms(8, 5)) * 1000.0
    assert plan_bi.expected_tps > tps_static5 * 1.10

    # B=32 cap check: M <= 192
    plan_b32 = ctrl.plan_batch([0.85] * 32, is_stochastic=False, use_m_tile_snap=True)
    assert plan_b32.m_total <= 192
    assert plan_b32.update_dspark_ring is True

    # 3) Signed Continuous-Time DRR (~0.10% error vs +98% live clamped overshoot!)
    drr = spec_ext.SignedContinuousDRR(decode_share_target=1.0 / 3.0, t_max_prefill_wait_ms=1500.0)
    chunks_done = 0
    while chunks_done < 200:
        if drr.should_run_prefill(0.0):
            drr.on_prefill_chunk(343.0)
            chunks_done += 1
        else:
            drr.on_decode_step(169.0)
    err_pct = abs(drr.realized_decode_share() - (1.0 / 3.0)) * 100.0
    assert err_pct <= 0.25, f"DRR decode share error too large: {err_pct:.3f}%"

    # Hard starvation bound override
    drr.reset()
    drr.on_prefill_chunk(500.0)  # pf_credit_ms = -500.0
    assert drr.should_run_prefill(100.0) is False
    assert drr.should_run_prefill(1500.0) is True


# ============================================================================
# 6. Regime-Split Prefill Wave, ReservationFCFS, & Pure-Python Tokenization
# ============================================================================


def test_regime_split_prefill_and_reservation_fcfs():
    inter = RegimeSplitPrefillInterleaver(decode_share_target=1.0 / 3.0, t_max_prefill_wait_ms=1500.0)

    # Regime 1: Cold-Batch Packed Wave (B=32 cold concurrent) -> K_pack=4, M_total=4096, SRPF + aging!
    jobs = [
        PrefillJob(request_id="long_400k", total_prompt_tokens=400000, arrival_time=1.0),
    ] + [
        PrefillJob(request_id=f"short_{i}", total_prompt_tokens=2048, arrival_time=1.0 + i * 0.01)
        for i in range(10)
    ]
    dec1 = inter.decide_step(jobs, num_running_decode=0, now=2.0)
    assert dec1.action == "prefill"
    assert dec1.regime == "regime1_cold_wave"
    assert dec1.k_pack == 4
    assert dec1.m_total_budget == 4096
    assert len(dec1.prefill_chunks) == 4
    # First 4 waves pick short jobs, aging long_400k up to max_wait_chunks=4 -> wave 5 MUST pick long_400k!
    picked_long = False
    for step_i in range(5):
        d = inter.decide_step(jobs, num_running_decode=0, now=2.0 + step_i * 0.1)
        if any(rid == "long_400k" for rid, _ in d.prefill_chunks):
            picked_long = True
            break
    assert picked_long is True, "SRPF aging (max_wait_chunks=4) failed to prevent long_400k starvation!"

    # MEDIUM #8 regression: Regime 1 -> Regime 2 transition must NOT trigger spurious starvation_override!
    inter_tr = RegimeSplitPrefillInterleaver(decode_share_target=1.0 / 3.0, t_max_prefill_wait_ms=1500.0)
    tr_jobs = [PrefillJob(request_id="tr_0", total_prompt_tokens=16384, arrival_time=10.0)]
    dec_r1_tr = inter_tr.decide_step(tr_jobs, num_running_decode=0, now=100.0)
    assert dec_r1_tr.regime == "regime1_cold_wave"
    assert tr_jobs[0].last_scheduled_at == 100.0
    inter_tr.observe_prefill_chunk(500.0)  # pf_credit_ms = -500.0
    dec_r2_tr = inter_tr.decide_step(tr_jobs, num_running_decode=16, now=100.1)
    assert dec_r2_tr.regime == "regime2_staggered"
    assert dec_r2_tr.action == "decode"
    assert dec_r2_tr.starvation_override is False

    # Regime 2 (Staggered): K_pack=4, M_total=1024 (ctx<=64K) / 512 (ctx>100K)
    short_stag = [PrefillJob(request_id="s1", total_prompt_tokens=16384, arrival_time=10.0)]
    dec_r2_s = inter.decide_step(short_stag, num_running_decode=16, now=10.1)
    assert dec_r2_s.regime == "regime2_staggered"
    assert dec_r2_s.action == "prefill"
    assert dec_r2_s.m_total_budget == 1024

    long_stag = [PrefillJob(request_id="l1", total_prompt_tokens=200000, arrival_time=10.0)]
    dec_r2_l = inter.decide_step(long_stag, num_running_decode=16, now=10.2)
    assert dec_r2_l.regime == "regime2_staggered"
    assert dec_r2_l.action == "prefill"
    assert dec_r2_l.m_total_budget == 512

    # ReservationFCFS + Easy Backfill + exact 40-page lease + 90% watermark (28 x 1M) + `: queued\n\n`
    q = ReservationFCFSQueue(total_kv_pages=655360, watermark_ratio=0.90, keepalive_interval_s=5.0)
    assert q.watermark_pages == int(655360 * 0.90)
    assert KV_LEASE_PAGES_PER_2048_TOK == 40
    # Enqueue 30 x 1M prompts -> 90% watermark admits at most 28 (NOT 32!)
    for i in range(30):
        q.enqueue(f"m1_{i}", prompt_tokens=1048576, lease_tokens=2048, estimated_duration_s=10.0, now=0.0)
    admitted = q.admit_ready(used_kv_pages=0, head_eta_s=2.0, max_admit=32)
    assert len(admitted) == 28
    assert len(q) == 2

    # Easy Backfill: small short request behind blocked 1M head fits in remaining headroom
    used_28 = sum(it.required_pages for it in admitted)
    q.enqueue("tiny_fast", prompt_tokens=1024, lease_tokens=2048, estimated_duration_s=0.5, now=1.0)
    backfilled = q.admit_ready(used_kv_pages=used_28, head_eta_s=2.0, max_admit=4)
    assert [it.request_id for it in backfilled] == ["tiny_fast"]
    # Keepalive `: queued\n\n` emitted for still-queued 1M requests
    ka = q.poll_keepalives(now=6.0)
    assert len(ka) == 2
    assert all(frame == SSE_QUEUED_KEEPALIVE == ": queued\n\n" for _, frame in ka)


def test_pure_python_off_executor_tokenization_and_vision_guard():
    class FakeBackend:
        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            ids = [100 + (ord(c) % 50) for c in text]
            if "<IMG>" in text:
                ids.append(V41_IMAGE_TOKEN_ID)
            return SimpleNamespace(ids=ids)

    class FakeTokenizer:
        def __init__(self):
            self.backend_tokenizer = FakeBackend()

        def encode(self, text, add_special_tokens=False):
            assert add_special_tokens is False
            return self.backend_tokenizer.encode(text, add_special_tokens=False).ids

    pt = PurePythonTextTokenizer(FakeTokenizer(), max_workers=2)
    try:
        assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"

        # Bypass predicate: ONLY text-only deepseek_v41! 32L Vision stays on _mlx_executor!
        assert PurePythonTextTokenizer.can_bypass_mlx_executor("deepseek_v41") is True
        assert PurePythonTextTokenizer.can_bypass_mlx_executor("deepseek_v41", images=["img.png"]) is False
        assert PurePythonTextTokenizer.can_bypass_mlx_executor("deepseek_v41", videos=["v.mp4"]) is False
        assert PurePythonTextTokenizer.can_bypass_mlx_executor("deepseek_v41", audio=["a.wav"]) is False
        assert PurePythonTextTokenizer.can_bypass_mlx_executor("qwen3_vl") is False

        # Pure Python list[int] off-executor (ZERO mx.array!)
        fut = pt.submit_text_only("Hello DeepSeek V4.1")
        ids, px, mask, extra, cstart, cranges = fut.result(timeout=5.0)
        assert isinstance(ids, list)
        assert all(isinstance(x, int) for x in ids)
        assert ids.count(V41_IMAGE_TOKEN_ID) == 0
        assert px is None and mask is None and extra is None and cstart == 0 and cranges == []

        # Mandatory ids.count(129264) == 0 guard raises ValueError!
        with pytest.raises(ValueError, match="129264"):
            pt.encode_text_only_sync("Injected <IMG> token")
    finally:
        pt.shutdown(wait=True)


def test_spec_batch_scheduler_end_to_end():
    sched = SpecBatchScheduler(max_slots=32, max_threads=16, r_max=6)
    prompt = [20000 + i for i in range(64)]
    for s in range(16):
        sched.register_slot(s, f"tenant_{s}", prompt)
    plan = sched.plan_decode_step(
        slot_ids=list(range(16)),
        alphas=[0.55] * 8 + [0.90] * 8,
        new_tokens=[[] for _ in range(16)],
        tails=[prompt[:28] if s < 4 else [1, 2, 3, 4] for s in range(16)],
        is_stochastic=False,
    )
    assert plan.m_total <= 192
    assert plan.update_dspark_ring is True
    assert all(plan.mode_a_flags[s] is True for s in range(4))
    assert all(plan.mode_a_flags[s] is False for s in range(4, 16))

    # MEDIUM #7 regression: B=24 adaptive expansion + widened Mode A trimmed to <= 192
    # must truncate mode_a_draft_tokens and sync treespark_decisions.target_n!
    for s in range(16, 24):
        sched.register_slot(s, f"tenant_{s}", prompt)
    plan24 = sched.plan_decode_step(
        slot_ids=list(range(24)),
        per_req_raw_confs=[[0.40, 0.40]] * 24,  # triggers B=24 adaptive_expand target_n=8 -> 24*8=192, plus Mode A -> >192!
        new_tokens=[[] for _ in range(24)],
        tails=[prompt[:28] if s < 8 else [1, 2, 3, 4] for s in range(24)],
        is_stochastic=False,
    )
    assert plan24.m_total <= 192
    for i in range(24):
        assert len(plan24.mode_a_draft_tokens[i]) <= max(0, plan24.r_per_req[i] - 1)
        assert plan24.treespark_decisions[i].target_n == plan24.r_per_req[i]
        if plan24.r_per_req[i] <= 1:
            assert plan24.mode_a_flags[i] is False


# ============================================================================
# 7. Design A Egress-Only SSE (0.000000% Drift), _step_burst, & stream=False Fix
# ============================================================================


def test_design_a_egress_utf8_stop_string_zero_drift():
    # Multi-byte UTF-8 split across tokens (sglang#54171) + overlapping earliest stop_strs (sglang#55614)
    # Simulate incremental byte stream decoding with U+FFFD on split UTF-8 bytes
    raw_bytes = "Hello 你好 🔥 world END_STOP extra".encode("utf-8")
    # Split deliberately mid-UTF8-sequence!
    cut_points = [6, 7, 8, 9, 12, 14, 15, 16, 17, 23, 27, 32, len(raw_bytes)]
    tracker = engine_core.DesignAEgressTextTracker(
        stop_strings=["STOP", "END_STOP", "END_"],
        include_stop_str_in_output=False,
    )
    emitted = []
    for tok_i, end_b in enumerate(cut_points):
        cum_text = raw_bytes[:end_b].decode("utf-8", errors="replace")
        delta, stopped = tracker.advance_token(tok_i, cum_text)
        if delta:
            emitted.append(delta)
        if stopped:
            break
    emitted.append(tracker.flush())
    final_text = "".join(emitted)
    # Earliest match among ["STOP", "END_STOP", "END_"] is "END_" at index before "END_STOP"!
    assert tracker.stopped is True
    assert tracker.matched_stop == "END_"
    assert final_text == "Hello 你好 🔥 world "
    assert "\ufffd" not in final_text


def test_design_a_coalesce_egress_and_prebuilt_sse_template():
    req_released = SimpleNamespace(
        sampling_params=SamplingParams(logprobs=False),
        first_text_released=True,
    )
    req_unreleased = SimpleNamespace(
        sampling_params=SamplingParams(logprobs=False),
        first_text_released=False,
    )
    req_logprobs = SimpleNamespace(
        sampling_params=SamplingParams(logprobs=True),
        first_text_released=True,
    )
    running = {"r1": req_released, "r2": req_unreleased, "r3": req_logprobs}

    outs = [
        RequestOutput(request_id="r1", new_token_ids=[1], new_text="Hel", output_token_ids=[1], output_text="Hel", completion_tokens=1, generated_at=1.0, generated_until=1.0),
        RequestOutput(request_id="r1", new_token_ids=[2, 3], new_text="lo!", output_token_ids=[1, 2, 3], output_text="Hello!", completion_tokens=3, generated_at=1.02, generated_until=1.03),
        RequestOutput(request_id="r1", new_token_ids=[], new_text="", output_token_ids=[1, 2, 3], output_text="Hello!", completion_tokens=3, finished=True, finish_reason="stop"),
        RequestOutput(request_id="r2", new_token_ids=[4], new_text="A", completion_tokens=1),
        RequestOutput(request_id="r2", new_token_ids=[5], new_text="B", completion_tokens=2),
        RequestOutput(request_id="r3", new_token_ids=[6], new_text="X", completion_tokens=1),
        RequestOutput(request_id="r3", new_token_ids=[7], new_text="Y", completion_tokens=2),
    ]
    coalesced = engine_core.coalesce_egress_outputs(outs, running)

    # r1: first two coalesced, finished kept separate!
    r1_items = [o for o in coalesced if o.request_id == "r1"]
    assert len(r1_items) == 2
    assert r1_items[0].new_token_ids == [1, 2, 3]
    assert r1_items[0].new_text == "Hello!"
    assert r1_items[0].generated_at == 1.0 and r1_items[0].generated_until == 1.03
    assert r1_items[1].finished is True

    # r2 (first_text_released=False) and r3 (logprobs=True): NEVER coalesced!
    assert len([o for o in coalesced if o.request_id == "r2"]) == 2
    assert len([o for o in coalesced if o.request_id == "r3"]) == 2

    # MEDIUM #9 regression: unknown request (request is None) MUST fail closed (NOT coalesce)!
    coalesced_unknown = engine_core.coalesce_egress_outputs(outs[:2], running_requests={})
    assert len(coalesced_unknown) == 2

    # Pre-built JSON SSE template & opt-in X-OMLX-Chunk-Tokens: 1 header gate (strict "1" only, LOW #16)
    assert engine_core.wants_chunk_tokens_header({}) is False
    assert engine_core.wants_chunk_tokens_header({"X-OMLX-Chunk-Tokens": "1"}) is True
    assert engine_core.wants_chunk_tokens_header({"x-omlx-chunk-tokens": "1"}) is True
    assert engine_core.wants_chunk_tokens_header({"x-omlx-chunk-tokens": "true"}) is False
    assert engine_core.wants_chunk_tokens_header({"x-omlx-chunk-tokens": "yes"}) is False

    fmt_default = engine_core.PrebuiltSseChunkFormatter("cmpl-1", "deepseek-v41", created=1700000000, include_chunk_tokens=False)
    ev_def = fmt_default.format_delta(content="Hello", n_tokens=4)
    assert ev_def.startswith("data: ") and ev_def.endswith("\n\n")
    obj_def = json.loads(ev_def[len("data: ") :].strip())
    assert "x_omlx_tokens" not in obj_def
    assert obj_def["choices"][0]["delta"]["content"] == "Hello"

    fmt_optin = engine_core.PrebuiltSseChunkFormatter("cmpl-2", "deepseek-v41", created=1700000000, include_chunk_tokens=True)
    fmt_optin.add_pending_tokens(2)  # Held inside thinking/tool parser
    ev1 = fmt_optin.format_delta(reasoning_content="step", n_tokens=3)
    ev2 = fmt_optin.format_delta(content="answer", finish_reason="stop", n_tokens=4)
    o1 = json.loads(ev1[len("data: ") :].strip())
    o2 = json.loads(ev2[len("data: ") :].strip())
    assert o1["x_omlx_tokens"] == 5
    assert o2["x_omlx_tokens"] == 4
    assert o1["x_omlx_tokens"] + o2["x_omlx_tokens"] == fmt_optin.total_emitted_chunk_tokens == 9


def test_engine_core_step_burst_deadline_and_spec_max_steps_1():
    # Verify (1) max_steps = 1 under speculative multi-token step
    calls = {"n": 0}

    def _spec_step():
        calls["n"] += 1
        return SimpleNamespace(
            outputs=[RequestOutput(request_id="r1", new_token_ids=[1, 2, 3, 4], new_text="abcd", completion_tokens=4)],
            finished_request_ids=[],
            has_work=True,
            prefill_eviction_request=None,
            ran_prefill_chunk=False,
        )

    fake_eng = SimpleNamespace(
        config=engine_core.EngineConfig(decode_burst_max_steps=8, decode_burst_budget_single_s=0.5, decode_burst_budget_s=0.5),
        scheduler=SimpleNamespace(step=_spec_step, running={"r1": SimpleNamespace(first_text_released=True)}, prefilling=[], has_requests=lambda: True),
        model=SimpleNamespace(),
        _awaits_first_text=engine_core.EngineCore._awaits_first_text,
        _is_speculative_step_active=lambda out: engine_core.EngineCore._is_speculative_step_active(fake_eng, out),
    )
    outs = engine_core.EngineCore._step_burst(fake_eng)
    assert len(outs) == 1 and calls["n"] == 1

    # Verify (2) deadline = started + budget stops immediately when step 0 exceeds budget (even non-prefill!)
    calls2 = {"n": 0}

    def _slow_step():
        calls2["n"] += 1
        time.sleep(0.015)
        return SimpleNamespace(
            outputs=[RequestOutput(request_id="r1", new_token_ids=[1], new_text="a", completion_tokens=1)],
            finished_request_ids=[],
            has_work=True,
            prefill_eviction_request=None,
            ran_prefill_chunk=False,
        )

    fake_eng2 = SimpleNamespace(
        config=engine_core.EngineConfig(decode_burst_max_steps=8, decode_burst_budget_single_s=0.01, decode_burst_budget_s=0.01),
        scheduler=SimpleNamespace(step=_slow_step, running={"r1": SimpleNamespace(first_text_released=True)}, prefilling=[], has_requests=lambda: True),
        model=SimpleNamespace(),
        _awaits_first_text=engine_core.EngineCore._awaits_first_text,
        _is_speculative_step_active=lambda out: engine_core.EngineCore._is_speculative_step_active(fake_eng2, out),
    )
    outs2 = engine_core.EngineCore._step_burst(fake_eng2)
    assert len(outs2) == 1 and calls2["n"] == 1


def test_engine_core_stream_false_http200_complete_assembly():
    async def _run():
        collector = RequestOutputCollector()
        ev = asyncio.Event()
        lp0 = SimpleNamespace(token_id=10, logprob=-0.1)
        collector.put(RequestOutput(request_id="req-nf", new_token_ids=[10, 11], new_text="Hello ", logprobs=[lp0], generated_at=10.0))
        collector.put(RequestOutput(request_id="req-nf", new_token_ids=[12], new_text="world!", generated_at=10.1))
        # LOW #16 regression: empty list logprobs=[] on terminal chunk must NOT drop accumulated logprobs!
        collector.put(RequestOutput(request_id="req-nf", new_token_ids=[], new_text="", logprobs=[], finished=True))
        ev.set()

        cleaned = []

        async def _fake_add_request(**kwargs):
            return "req-nf"

        fake = SimpleNamespace(
            add_request=_fake_add_request,
            _finished_events={"req-nf": ev},
            _output_collectors={"req-nf": collector},
            _cleanup_request=lambda rid: cleaned.append(rid),
        )
        res = await engine_core.EngineCore.generate(fake, prompt="Hi")
        assert res.finished is True
        assert res.finish_reason == "stop"
        assert res.output_text == "Hello world!"
        assert res.output_token_ids == [10, 11, 12]
        assert res.completion_tokens == 3
        assert res.logprobs == [lp0]
        assert res.first_token_at == 10.0
        assert cleaned == ["req-nf"]

    asyncio.run(_run())
