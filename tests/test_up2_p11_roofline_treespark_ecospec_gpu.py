# SPDX-License-Identifier: MIT
"""UP2-P11 native macOS / GPU verification suite (executed strictly via global FIFO queue)."""

from __future__ import annotations

import math
import time
from pathlib import Path
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_BUILD = REPO_ROOT / "build" / "o3b_spec_host"
if str(SPEC_BUILD) not in sys.path:
    sys.path.insert(0, str(SPEC_BUILD))


def _load_spec():
    import _o3b_spec_host  # type: ignore[import-not-found]

    return _o3b_spec_host


def test_up2_p11_native_constants_and_tile_snap() -> None:
    ext = _load_spec()
    assert ext.DRAFT_MAX_NEURAL == 5
    assert ext.R_MAX_NEURAL == 6
    assert ext.R_MAX_MODE_A == 12
    assert math.isclose(ext.DEFAULT_CYCLE_MS_SLO_RATIO, 1.15, abs_tol=1e-9)
    assert ext.ECOSPEC_GATE_TOPK_SNAPSHOT_BYTES == 61440
    assert ext.ECOSPEC_TIER1_DEFERRED_TO_TRACK2 is True
    assert ext.AdaptiveSpecController.is_m_tile_snap(512, 1024) is True
    assert ext.AdaptiveSpecController.is_m_tile_snap(192, 1024) is True


def test_up2_p11_g11_draft_q4_ms_calibration() -> None:
    ext = _load_spec()
    assert math.isclose(ext.AdaptiveSpecController.draft_q4_ms(1, 5, False, False), 1.760, abs_tol=1e-3)
    assert math.isclose(ext.AdaptiveSpecController.draft_q4_ms(32, 5, False, False), 9.967, abs_tol=1e-3)
    assert math.isclose(ext.AdaptiveSpecController.draft_q4_ms(1, 5, True, True), 6.900, abs_tol=1e-3)
    assert math.isclose(ext.AdaptiveSpecController.draft_q4_ms(32, 5, True, True), 13.970, abs_tol=1e-3)


def test_up2_p11_plan_batch_2d_enforces_neural_vs_mode_a_and_slo() -> None:
    ext = _load_spec()
    ctrl = ext.AdaptiveSpecController()
    # Neural-only batch MUST stay <= r_max_neural = 6
    p_neural = ctrl.plan_batch_2d([0.92] * 16, 128, [0] * 16, False, False, True, 1.15, 0.0, 1.15)
    assert max(p_neural.r_per_req) <= 6

    # Mode A batch with SLO enabled MUST satisfy cycle_ms <= 1.15 * cycle_ms_r6
    p_ma = ctrl.plan_batch_2d([0.95] * 16, 128, [1] * 16, False, False, True, 1.15, 0.0, 1.15)
    assert p_ma.predicted_cycle_ms <= 1.15 * p_ma.predicted_cycle_ms_r6 + 1e-6


def test_up2_p11_mixed_l2_subprob_bv_hsd_banned() -> None:
    ext = _load_spec()
    with pytest.raises(ValueError, match="UP2-P11 BAN"):
        ext.tree_hsd_verify_step(
            token_ids=[0, 1, 2],
            parents=[-1, 0, 1],
            is_spine_first=[1, 1, 1],
            is_graft_det=[0, 0, 0],
            target_ids=[[0, 1, 2], [0, 1, 2], [0, 1, 2]],
            target_probs=[[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.6, 0.2, 0.2]],
            draft_ids=[[0, 1, 2], [0, 1, 2], [0, 1, 2]],
            draft_probs=[[0.3, 0.2, 0.0], [0.4, 0.4, 0.2], [0.6, 0.2, 0.2]],
            exact_flags=[1, 1, 1],
            allow_subprob_q_prime=True,
            is_block_verification=True,
        )


def test_up2_p11_subprob_qprime_all_5_sites_exact_marginal() -> None:
    ext = _load_spec()
    p0 = [0.40, 0.30, 0.20, 0.10]
    q0_sub = [0.0, 0.25, 0.15, 0.0]  # sum=0.40 < 1, root child tok 0 dropped!
    counts = [0, 0, 0, 0]
    n_draws = 40000
    rng = np.random.default_rng(1234)
    for i in range(n_draws):
        u0 = float(rng.random())
        # Draw from q0_sub: dropped mass (0.60) sets dropped_root_qprime=True
        if u0 < 0.25:
            tok = 1
            dropped = False
        elif u0 < 0.40:
            tok = 2
            dropped = False
        else:
            tok = 0
            dropped = True
        out = ext.tree_hsd_verify_step(
            token_ids=[0, tok],
            parents=[-1, 0],
            is_spine_first=[1, 1],
            is_graft_det=[0, 0],
            target_ids=[[0, 1, 2, 3], [0, 1, 2, 3]],
            target_probs=[p0, p0],
            draft_ids=[[0, 1, 2, 3], [0, 1, 2, 3]],
            draft_probs=[q0_sub, q0_sub],
            exact_flags=[1, 1],
            u_draws=[float(rng.random()), float(rng.random()), float(rng.random())],
            seed=i + 1,
            allow_subprob_q_prime=True,
            is_block_verification=False,
            is_dropped_qprime=[0, 1 if dropped else 0],
            truncated_after_node=[0, 1],
        )
        tok_out = out.bonus_token if len(out.accepted_nodes) == 1 else tok
        counts[tok_out] += 1
    emp = np.array(counts, dtype=np.float64) / float(n_draws)
    tvd = 0.5 * float(np.abs(emp - np.array(p0)).sum())
    assert tvd < 0.015


def test_up2_p11_empty_draft_probs_triggers_mixed_l2_ban() -> None:
    ext = _load_spec()
    with pytest.raises(ValueError, match="UP2-P11 BAN"):
        ext.tree_hsd_verify_step(
            token_ids=[0, 1, 2],
            parents=[-1, 0, 1],
            is_spine_first=[1, 1, 1],
            is_graft_det=[0, 0, 0],
            target_ids=[[0, 1, 2], [0, 1, 2], [0, 1, 2]],
            target_probs=[[0.5, 0.3, 0.2], [0.4, 0.4, 0.2], [0.6, 0.2, 0.2]],
            draft_ids=[[0, 1, 2], [], [0, 1, 2]],
            draft_probs=[[0.5, 0.3, 0.2], [], [0.6, 0.2, 0.2]],
            exact_flags=[1, 1, 1],
            allow_subprob_q_prime=True,
            is_block_verification=True,
        )


def test_up2_p11_site4_truncated_spine_wd_lt_1_exact_marginal() -> None:
    ext = _load_spec()
    # q0_sub[1] = 0.50 > p0[1] = 0.20 => w_d = p0[1]/q0_sub[1] = 0.40 < 1.0!
    p0 = [0.50, 0.20, 0.20, 0.10]
    q0_sub = [0.0, 0.50, 0.10, 0.0]  # sum = 0.60 < 1.0 (tok 0 & 3 dropped)
    p1_given_1 = [0.10, 0.60, 0.20, 0.10]
    q1_sub = [0.0, 0.40, 0.0, 0.0]  # sum = 0.40 < 1.0 (child kept w.p. 0.40, dropped w.p. 0.60)
    rng = np.random.default_rng(2026)
    counts_tok0 = np.zeros(4, dtype=np.float64)
    counts_joint_1 = np.zeros(4, dtype=np.float64)
    n_draws = 50000
    for i in range(n_draws):
        u0 = float(rng.random())
        if u0 < 0.50:
            u1 = float(rng.random())
            if u1 < 0.40:
                out = ext.tree_hsd_verify_step(
                    token_ids=[0, 1, 1],
                    parents=[-1, 0, 1],
                    is_spine_first=[1, 1, 1],
                    is_graft_det=[0, 0, 0],
                    target_ids=[[0, 1, 2, 3]] * 3,
                    target_probs=[p0, p1_given_1, p1_given_1],
                    draft_ids=[[0, 1, 2, 3]] * 3,
                    draft_probs=[q0_sub, q1_sub, [0.25] * 4],
                    exact_flags=[1, 1, 1],
                    u_draws=[float(rng.random()) for _ in range(4)],
                    seed=i + 100,
                    allow_subprob_q_prime=True,
                    is_block_verification=False,
                )
                if len(out.accepted_nodes) == 1:
                    counts_tok0[out.bonus_token] += 1.0
                elif len(out.accepted_nodes) == 2:
                    counts_tok0[1] += 1.0
                    counts_joint_1[out.bonus_token] += 1.0
                else:
                    counts_tok0[1] += 1.0
                    counts_joint_1[1] += 1.0
            else:
                out = ext.tree_hsd_verify_step(
                    token_ids=[0, 1],
                    parents=[-1, 0],
                    is_spine_first=[1, 1],
                    is_graft_det=[0, 0],
                    target_ids=[[0, 1, 2, 3]] * 2,
                    target_probs=[p0, p1_given_1],
                    draft_ids=[[0, 1, 2, 3]] * 2,
                    draft_probs=[q0_sub, q1_sub],
                    exact_flags=[1, 1],
                    u_draws=[float(rng.random()) for _ in range(3)],
                    seed=i + 100,
                    allow_subprob_q_prime=True,
                    truncated_after_node=[0, 1],
                )
                if len(out.accepted_nodes) == 1:
                    counts_tok0[out.bonus_token] += 1.0
                else:
                    counts_tok0[1] += 1.0
                    counts_joint_1[out.bonus_token] += 1.0
        elif u0 < 0.60:
            out = ext.tree_hsd_verify_step(
                token_ids=[0, 2],
                parents=[-1, 0],
                is_spine_first=[1, 1],
                is_graft_det=[0, 0],
                target_ids=[[0, 1, 2, 3]] * 2,
                target_probs=[p0, p0],
                draft_ids=[[0, 1, 2, 3]] * 2,
                draft_probs=[q0_sub, [0.0] * 4],
                exact_flags=[1, 1],
                u_draws=[float(rng.random()) for _ in range(3)],
                seed=i + 100,
                allow_subprob_q_prime=True,
                truncated_after_node=[0, 1],
            )
            counts_tok0[out.bonus_token if len(out.accepted_nodes) == 1 else 2] += 1.0
        else:
            out = ext.tree_hsd_verify_step(
                token_ids=[0, 0],
                parents=[-1, 0],
                is_spine_first=[1, 1],
                is_graft_det=[0, 0],
                target_ids=[[0, 1, 2, 3]] * 2,
                target_probs=[p0, p0],
                draft_ids=[[0, 1, 2, 3]] * 2,
                draft_probs=[q0_sub, q0_sub],
                exact_flags=[1, 1],
                u_draws=[float(rng.random()) for _ in range(3)],
                seed=i + 100,
                allow_subprob_q_prime=True,
                is_dropped_qprime=[0, 1],
            )
            counts_tok0[out.bonus_token] += 1.0
    emp_tok0 = counts_tok0 / float(n_draws)
    emp_p1 = counts_joint_1 / counts_joint_1.sum()
    assert 0.5 * float(np.abs(emp_tok0 - np.array(p0)).sum()) < 0.015
    assert 0.5 * float(np.abs(emp_p1 - np.array(p1_given_1)).sum()) < 0.015


def test_up2_p11_site5_secondary_sibling_subprob_qrem_exact_marginal() -> None:
    ext = _load_spec()
    # Full exact Site 5 RRSw marginal preserving m_0 = 0.50 via Q'_rem = Q'_0 / (1 - Q_0(c1))
    p0 = np.array([0.40, 0.15, 0.30, 0.15])
    q0 = np.array([0.0, 0.30, 0.20, 0.0])  # sum=0.50, m_0=0.50
    rng = np.random.default_rng(777)
    counts = np.zeros(4, dtype=np.float64)
    n_draws = 50000
    for i in range(n_draws):
        u0 = float(rng.random())
        if u0 < 0.30:
            c1, other_tok = 1, 2
        elif u0 < 0.50:
            c1, other_tok = 2, 1
        else:
            out = ext.tree_hsd_verify_step(
                token_ids=[0, 0],
                parents=[-1, 0],
                is_spine_first=[1, 1],
                is_graft_det=[0, 0],
                target_ids=[[0, 1, 2, 3]] * 2,
                target_probs=[p0.tolist()] * 2,
                draft_ids=[[0, 1, 2, 3]] * 2,
                draft_probs=[q0.tolist()] * 2,
                exact_flags=[1, 1],
                u_draws=[float(rng.random()), float(rng.random())],
                seed=i + 1,
                allow_subprob_q_prime=True,
                is_dropped_qprime=[0, 1],
            )
            counts[out.bonus_token] += 1.0
            continue
        q1_other = q0[other_tok] / (1.0 - q0[c1])
        u_sib = float(rng.random())
        out = ext.tree_hsd_verify_step(
            token_ids=[0, c1, other_tok],
            parents=[-1, 0, 0],
            is_spine_first=[1, 1, 0],
            is_graft_det=[0, 0, 0],
            target_ids=[[0, 1, 2, 3]] * 3,
            target_probs=[p0.tolist()] * 3,
            draft_ids=[[0, 1, 2, 3]] * 3,
            draft_probs=[q0.tolist()] * 3,
            exact_flags=[1, 1, 1],
            u_draws=[float(rng.random()) for _ in range(4)],
            seed=i + 1,
            allow_subprob_q_prime=True,
            is_dropped_qprime=[0, 0, 0 if u_sib < q1_other else 1],
        )
        tok_em = (
            out.bonus_token
            if len(out.accepted_nodes) == 1
            else (c1 if out.accepted_nodes[1] == 1 else other_tok)
        )
        counts[tok_em] += 1.0
    emp = counts / float(n_draws)
    assert 0.5 * float(np.abs(emp - p0).sum()) < 0.015


def test_up2_p11_site5_three_child_dropped_sibling_breaks_to_r_sib() -> None:
    ext = _load_spec()
    # chs = [c1=1, s1=2 (dropped), s2=3 (MUST NOT be tested after s1 dropped!)]
    p0 = np.array([0.40, 0.15, 0.25, 0.20])
    q0 = np.array([0.0, 0.30, 0.20, 0.15])  # sum=0.65, m_0=0.35
    r0 = np.maximum(0.0, p0 - q0)
    r0 /= r0.sum()
    q_rem = np.array([0.0, 0.0, 0.20, 0.15]) / (1.0 - 0.30)
    r_sib = np.maximum(0.0, r0 - q_rem)
    r_sib /= r_sib.sum()
    p_acc_c1 = min(1.0, p0[1] / q0[1])  # 0.50
    expected = np.zeros(4, dtype=np.float64)
    expected[1] = p_acc_c1
    expected += (1.0 - p_acc_c1) * r_sib

    counts = np.zeros(4, dtype=np.float64)
    rng = np.random.default_rng(999)
    n_draws = 50000
    for i in range(n_draws):
        out = ext.tree_hsd_verify_step(
            token_ids=[0, 1, 2, 3],
            parents=[-1, 0, 0, 0],
            is_spine_first=[1, 1, 0, 0],
            is_graft_det=[0, 0, 0, 0],
            target_ids=[[0, 1, 2, 3]] * 4,
            target_probs=[p0.tolist()] * 4,
            draft_ids=[[0, 1, 2, 3]] * 4,
            draft_probs=[q0.tolist()] * 4,
            exact_flags=[1, 1, 1, 1],
            u_draws=[float(rng.random()) for _ in range(5)],
            seed=i + 1,
            allow_subprob_q_prime=True,
            is_dropped_qprime=[0, 0, 1, 0],
        )
        # s2 (node 3) MUST NEVER be accepted after s1 (node 2) is dropped!
        assert 3 not in out.accepted_nodes
        tok_em = out.bonus_token if len(out.accepted_nodes) == 1 else out.accepted_nodes[1]
        counts[tok_em] += 1.0
    emp = counts / float(n_draws)
    assert 0.5 * float(np.abs(emp - expected).sum()) < 0.015


def test_up2_p11_treespark_batch_fp32_zero_fp64_cast() -> None:
    ext = _load_spec()
    rng = np.random.default_rng(7)
    vocab = 1024
    logits = rng.normal(0.0, 2.0, size=(6, vocab)).astype(np.float32)
    logits[0, 5] = 8.0
    logits[1, 9] = 8.0
    # Zero-copy nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> check
    sup = ext.extract_sparse_target_support_fp32(logits[0], 0.8, 64)
    assert len(sup.ids) >= 64
    out = ext.treespark_verify_batch_fp32(
        logits_flat_fp32=logits.reshape(-1),
        num_rows=6,
        vocab_v=vocab,
        temperature=0.8,
        sparse_top_s=64,
        tree_token_ids=[[0, 5, 9], [0, 3, 7]],
        tree_parents=[[-1, 0, 1], [-1, 0, 0]],
        draft_ids=[
            [[5, 9], [9, 1], [1, 2]],
            [[3, 7], [7, 2], [2, 4]],
        ],
        draft_probs=[
            [[0.7, 0.3], [0.6, 0.4], [0.5, 0.5]],
            [[0.5, 0.5], [0.8, 0.2], [0.5, 0.5]],
        ],
        exact_flags=[[1, 1, 1], [1, 1, 1]],
        seed=42,
    )
    assert len(out.accepted_counts) == 2
    assert all(c >= 1 for c in out.accepted_counts)


def test_up2_p11_async_8k_sam_rebuild() -> None:
    ext = _load_spec()
    sam = ext.UnifiedOASAM()
    # Push beyond trigger (7168) and cap (8192) -> async rebuild must complete without overflow
    for i in range(8500):
        sam.extend((i * 13 + 7) % 1000)
    # Give background rebuild a tiny chance to finalize on poll
    deadline = time.monotonic() + 2.0
    while sam.async_rebuild_in_flight() and time.monotonic() < deadline:
        sam.poll_async_rebuild()
        time.sleep(0.005)
    assert sam.async_rebuild_count() >= 1
    assert 0 < sam.num_tokens() <= ext.SAM_MAX_LEN
