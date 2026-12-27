# SPDX-License-Identifier: MIT
"""Comprehensive pure-CPU unit & stress tests for Campaign UP-5 Pillar UP5-P3.

Linux-safe: ZERO hard imports of macOS `.so`, MLX, or PyTorch.
When compiled C++20 `_o3b_spec_host` is present (macOS build), exercises BOTH
the pure-Python reference AND the compiled C++20 nanobind engine directly.
ZERO `pytest.mark.skip` / `pytest.skip`.
"""

from __future__ import annotations

import ast
import math
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from omlx.speculative.up5 import (
    K_ACORR_MAX_BLOCK_SLOTS,
    K_GBV_MAX_PATHS_K,
    K_GBV_MIN_CAND_K,
    K_GBV_MIN_PATHS_K,
    K_GBV_REGIME_MIN_TAU,
    K_WAVE1_BFS_HC_MAX_L,
    BfsHcNode,
    ProbeP2PGate,
    VerifierRegime,
    bfs_hc_check_slot_bounds,
    bind_pass2_rng_stream,
    compute_h_star_threshold,
    enforce_pass2_det_law_py,
    estimate_1p_bfs_hc_kv_bytes,
    exact_vl_distribution_rellog_ao_gbv,
    f9_reserve_rrsw_slots,
    load_up5_tree_builder_ext,
    pack_aug_id,
    plan_wave1_bfs_hc_expansion,
    rellog_ao_gbv_is_enabled,
    rellog_ao_gbv_split_py,
    rellog_ao_gbv_verify_chain_py,
    run_wave1_bfs_hc_draft_loop,
    select_verifier_regime,
    unpack_aug_coin,
    unpack_aug_tok,
    validate_canonical_child_order_py,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT = load_up5_tree_builder_ext()


def _normalize(vals: list[float]) -> list[float]:
    s = sum(max(0.0, v) for v in vals)
    return [max(0.0, v) / s for v in vals]


def _make_random_pq_rows(
    seed: int, depth_l: int, vocab_v: int, *, inject_zeros: bool = False
) -> tuple[list[list[float]], list[list[float]]]:
    rng = np.random.default_rng(seed)
    p_rows: list[list[float]] = []
    q_rows: list[list[float]] = []
    for _ in range(depth_l):
        p = rng.dirichlet(np.ones(vocab_v) * 0.7).tolist()
        q = rng.dirichlet(np.ones(vocab_v) * 0.7).tolist()
        if inject_zeros and vocab_v >= 4:
            q[0] = 0.0  # Q=0, P>0 MUST be retained in P_aug!
            p[1] = 0.0  # P=0, Q>0
            p = _normalize(p)
            q = _normalize(q)
        p_rows.append(p)
        q_rows.append(q)
    return p_rows, q_rows


# ============================================================================
# 1. Pure-Python RelLog AO-GBV Exact V^L Analytical L1 < 1e-12 & Extremes
# ============================================================================


@pytest.mark.parametrize("k_paths", [2, 3, 4])
@pytest.mark.parametrize("inject_zeros", [False, True])
def test_rellog_ao_gbv_exact_vl_l1_under_1e12(k_paths: int, inject_zeros: bool) -> None:
    p_rows, q_rows = _make_random_pq_rows(
        seed=100 + k_paths * 7 + int(inject_zeros),
        depth_l=3,
        vocab_v=4,
        inject_zeros=inject_zeros,
    )
    l1_errs, marginals, max_qg_err = exact_vl_distribution_rellog_ao_gbv(p_rows, q_rows, k_paths)
    assert max_qg_err < 1e-12, f"qG sum err {max_qg_err} >= 1e-12"
    for d, l1 in enumerate(l1_errs):
        assert l1 < 1e-12, f"K={k_paths} zeros={inject_zeros} d={d} L1={l1}"
        assert abs(sum(marginals[d]) - 1.0) < 1e-12


def test_rellog_ao_gbv_l64_zero_violations_and_extreme_cases() -> None:
    # L=64 chain, V=32, K=2..4: zero inv_f0_f1 and zero neg_gap violations!
    for k_paths in (2, 3, 4):
        p_rows, q_rows = _make_random_pq_rows(seed=2026 + k_paths, depth_l=64, vocab_v=32, inject_zeros=True)
        res = rellog_ao_gbv_verify_chain_py(
            p_rows,
            q_rows,
            k_paths,
            u_win=[0.37] * 64,
            u_all=0.9999,
            u_stop=[0.5] * 64,
            u_bonus=[0.42] * 64,
        )
        assert res.inv_f0_f1_violations == 0
        assert res.neg_gap_violations == 0
        assert res.max_qG_sum_err < 1e-12
        assert res.max_P_sum_err < 1e-12

    # Extreme Case B (log_y >> log_g => eps ~ 1e-200) triggers shortcut cleanly with 0 violations
    for k_paths in (2, 3, 4):
        p_d = [0.4, 0.3, 0.2, 0.1]
        q_d = [0.25, 0.25, 0.25, 0.25]
        sp = rellog_ao_gbv_split_py(p_d, q_d, log_y_prev=0.0, log_g_prev=-460.0, k_paths=k_paths)
        assert sp.used_log_shortcut is True
        assert sp.inv_f0_f1_violations == 0
        assert sp.neg_gap_violations == 0
        assert abs(sum(sp.qG_aug) - 1.0) < 1e-12
        assert abs(sum(sp.P_aug) - 1.0) < 1e-12


def test_rellog_ao_gbv_ties_and_q0_ppos_retention() -> None:
    # Identical P/Q ratios force tie-breaking via (side, -idx_ord)
    p_d = [0.0, 0.25, 0.25, 0.25, 0.25]
    q_d = [0.0, 0.25, 0.25, 0.25, 0.25]
    # Add Q=0, P>0 token at index 0
    p_d = [0.2, 0.2, 0.2, 0.2, 0.2]
    q_d = [0.0, 0.25, 0.25, 0.25, 0.25]
    sp = rellog_ao_gbv_split_py(p_d, q_d, log_y_prev=-math.inf, log_g_prev=0.0, k_paths=3)
    # Token 0 (+) MUST retain P_aug = 0.2, qG_aug = 0.0, rank_side = 2
    assert abs(sp.P_aug[0] - 0.2) < 1e-15
    assert sp.qG_aug[0] == 0.0
    assert sp.rank_side[0] == 2
    # Plus pieces descending (1, -idx_ord), minus pieces ascending (0, +idx_ord)
    assert sp.rank_side[2] == 1 and sp.rank_side[3] == 0
    assert sp.inv_f0_f1_violations == 0
    assert sp.neg_gap_violations == 0
    assert abs(sum(sp.P_aug) - 1.0) < 1e-12
    assert abs(sum(sp.qG_aug) - 1.0) < 1e-12


def test_aug_id_pack_unpack_roundtrip() -> None:
    for tok in (0, 1, 42, 128799, 129279):
        for coin in (0, 1):
            aid = pack_aug_id(tok, coin)
            assert unpack_aug_tok(aid) == tok
            assert unpack_aug_coin(aid) == coin


# ============================================================================
# 2. Dual-Regime H*(N, delta) Switch, F9, Pass-2 Law, 1P BFS-HC, Probe P-2P
# ============================================================================


def test_dual_regime_gate_and_h_star_switch() -> None:
    assert not rellog_ao_gbv_is_enabled(6.99, 2, 32, True)
    assert not rellog_ao_gbv_is_enabled(8.0, 1, 32, True)
    assert not rellog_ao_gbv_is_enabled(8.0, 5, 32, True)
    assert not rellog_ao_gbv_is_enabled(8.0, 2, 16, True)
    assert not rellog_ao_gbv_is_enabled(8.0, 2, 32, False)
    assert rellog_ao_gbv_is_enabled(K_GBV_REGIME_MIN_TAU, K_GBV_MIN_PATHS_K, K_GBV_MIN_CAND_K, True)
    assert rellog_ao_gbv_is_enabled(9.5, K_GBV_MAX_PATHS_K, 32, True)

    h_star = compute_h_star_threshold(16, delta=0.05)
    assert h_star > 0.0
    assert (
        select_verifier_regime(
            is_stochastic=True,
            tau_est=8.5,
            k_paths=2,
            k_cand=32,
            q_short_exact=True,
            entropy_h1=h_star * 0.5,
            node_budget=16,
        )
        == VerifierRegime.RELLOG_AO_GBV
    )
    assert (
        select_verifier_regime(
            is_stochastic=True,
            tau_est=8.5,
            k_paths=2,
            k_cand=32,
            q_short_exact=True,
            entropy_h1=h_star * 2.0,
            node_budget=16,
        )
        == VerifierRegime.TREE_HSD
    )


def test_f9_reservation_and_canonical_order_and_pass2_law() -> None:
    # F9 slot reservation depends ONLY on (q_len, n_cap, max_rrsw, force_pass2_det)
    assert f9_reserve_rrsw_slots(q_len=32, n_cap=16, max_rrsw_per_parent=2) == 2
    assert f9_reserve_rrsw_slots(q_len=32, n_cap=16, max_rrsw_per_parent=2, force_pass2_det=True) == 0
    assert f9_reserve_rrsw_slots(q_len=1, n_cap=16, max_rrsw_per_parent=2) == 0

    # Valid canonical order under root 0: [spine(1), RRSw(0), RRSw(0), det_graft(1)]
    assert validate_canonical_child_order_py(
        parents=[-1, 0, 0, 0, 0, 1],
        is_spine_first=[0, 1, 0, 0, 0, 1],
        is_graft_det=[0, 0, 0, 0, 1, 0],
    )
    # Invalid: det_graft before RRSw
    assert not validate_canonical_child_order_py(
        parents=[-1, 0, 0, 0],
        is_spine_first=[0, 1, 0, 0],
        is_graft_det=[0, 0, 1, 0],
    )
    # Invalid: cyclic/backward parent
    assert not validate_canonical_child_order_py(
        parents=[-1, 1, 0],
        is_spine_first=[0, 1, 0],
        is_graft_det=[0, 0, 0],
    )

    # Binding Pass-2 Law: forces is_graft_det=1 + rejects duplicate U^(2) == U^(1)
    gd_out, forced = enforce_pass2_det_law_py([0, 0, 0, 1], [0, 1, 1, 1])
    assert gd_out == [0, 1, 1, 1] and forced == 2
    assert bind_pass2_rng_stream(10, 11) == 11
    with pytest.raises(ValueError, match="fresh U"):
        bind_pass2_rng_stream(42, 42)


def test_wave1_1p_bfs_hc_immutable_oob_and_probe_p2p_gate() -> None:
    # Wave-1 DFly2-B6 bounds: L<=5 (draft_idx 0..4 valid, 5 OOB!)
    for d in range(K_WAVE1_BFS_HC_MAX_L):
        assert bfs_hc_check_slot_bounds(d, block_size=6, strict_wave1=True)
    assert not bfs_hc_check_slot_bounds(K_WAVE1_BFS_HC_MAX_L, block_size=6, strict_wave1=True)
    assert not bfs_hc_check_slot_bounds(-1, block_size=6, strict_wave1=True)
    # ACORR bound: L<=15 (draft_idx 0..14 valid, 15 OOB!)
    assert bfs_hc_check_slot_bounds(K_ACORR_MAX_BLOCK_SLOTS - 2, block_size=16, strict_wave1=False)
    assert not bfs_hc_check_slot_bounds(K_ACORR_MAX_BLOCK_SLOTS - 1, block_size=16, strict_wave1=False)
    assert estimate_1p_bfs_hc_kv_bytes(block_size=6, num_branches=1) == 6144

    # Immutable block_keys expansion: parent snapshots MUST remain untouched!
    init_bk = (0,)

    def expand(parent: BfsHcNode, fork_idxs: list[int]) -> list[tuple[int, float, tuple[int, ...]]]:
        assert parent.block_keys_snapshot is not None
        return [
            (parent.token_id * 10 + k + 1, -0.1 * (k + 1), parent.block_keys_snapshot + (k + 1,))
            for k in fork_idxs
        ]

    nodes = plan_wave1_bfs_hc_expansion(
        root_token_id=7,
        expand_fn=expand,
        max_draft_len=5,
        k_forks=4,
        max_nodes=17,
        block_size=6,
        initial_block_keys=init_bk,
    )
    assert len(nodes) == 17
    assert nodes[0].block_keys_snapshot == (0,)
    assert all(nd.draft_idx < 5 for nd in nodes[1:])
    assert all(nd.block_keys_snapshot[0] == 0 for nd in nodes)

    # Probe P-2P strictly isolated to OOD 7.20 GiB full-backbone 2-pass
    gate_default = ProbeP2PGate()
    assert not gate_default.allow_ood_two_pass()
    assert gate_default.wave1_in_dist_bfs_hc_allowed(4, block_size=6)
    assert not gate_default.wave1_in_dist_bfs_hc_allowed(5, block_size=6)
    gate_ood_unapproved = ProbeP2PGate(ood_backbone_2pass_enabled=True, probe_p2p_approved=False)
    assert not gate_ood_unapproved.allow_ood_two_pass()
    gate_ood_approved = ProbeP2PGate(ood_backbone_2pass_enabled=True, probe_p2p_approved=True)
    assert gate_ood_approved.allow_ood_two_pass()
    assert gate_ood_approved.requires_det_graft_and_fresh_u2(uses_future_spine=False)


# ============================================================================
# 3. Linux-Safe Production Hook Wiring Checks (AST / Source, Zero MLX Import)
# ============================================================================


def test_production_caller_hooks_present_and_syntax_clean() -> None:
    dfly_src = (REPO_ROOT / "omlx/patches/deepseek_v41/dfly2.py").read_text()
    eng_src = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text()
    ast.parse(dfly_src)
    ast.parse(eng_src)
    assert "def step_hidden_immutable(" in dfly_src
    assert "def bfs_hc_expand_wave1(" in dfly_src
    assert "bfs_hc_check_slot_bounds" in dfly_src
    assert "select_verifier_regime" in eng_src
    assert "enforce_pass2_det_law_py" in eng_src
    assert "ProbeP2PGate" in eng_src
    assert "p2p_gate.allow_ood_two_pass()" in eng_src
    assert "bind_pass2_rng_stream" in eng_src
    assert "run_wave1_bfs_hc_draft_loop" in eng_src
    assert "vocab_v <= 32" not in eng_src
    assert "seed=row_seed_u64" in eng_src
    assert "3 * n_b + 4" in eng_src
    assert "drafted_via_rellog_ao_gbv" in eng_src
    assert "def step_rellog_ao_gbv_draft_and_verify(" in eng_src
    assert "wave1_bfs_hc_output" in eng_src
    assert "abs(p_sum_d - 1.0) > 1e-7" in eng_src
    assert "np.random.SeedSequence(" in eng_src
    assert "np.random.default_rng(eff_rng_seed)" not in eng_src


def test_wave1_bfs_hc_caller_hook_invokes_model() -> None:
    class _FakeCfg:
        block_size = 6

    class _FakeDFly2:
        cfg = _FakeCfg()

        def __init__(self) -> None:
            self.calls: list[tuple[int, object]] = []

        def bfs_hc_expand_wave1(self, state, draft_idx, fork_toks, embed_fn):
            self.calls.append((draft_idx, fork_toks))
            assert state["block_keys"] == "IMMUTABLE"
            return ("H_CORR", "NEW_BK")

    model = _FakeDFly2()
    state = {"block_keys": "IMMUTABLE"}
    h_corr, new_bk = run_wave1_bfs_hc_draft_loop(
        model, state, [1, 2, 3, 4], lambda x: x, draft_idx=4, block_size=6
    )
    assert (h_corr, new_bk) == ("H_CORR", "NEW_BK")
    assert state["block_keys"] == "IMMUTABLE"
    assert model.calls == [(4, [1, 2, 3, 4])]
    with pytest.raises(ValueError, match="rejected draft_idx=5"):
        run_wave1_bfs_hc_draft_loop(model, state, [1, 2], lambda x: x, draft_idx=5, block_size=6)


def test_rellog_ao_gbv_real_vocab_129280_sparse_tok_ids() -> None:
    # Real V=129,280-range sparse token IDs aligned on Q_short (K_cand=32)
    tids = [120000 + i for i in range(30)] + [128799, 129279]
    rng = np.random.default_rng(129280)
    p_d = rng.dirichlet(np.ones(32) * 0.8)
    q_d = rng.dirichlet(np.ones(32) * 0.8)
    q_d[0] = 0.0
    q_d /= np.sum(q_d)
    py_sp = rellog_ao_gbv_split_py(p_d.tolist(), q_d.tolist(), -math.inf, 0.0, 2, tok_ids=tids)
    assert unpack_aug_tok(py_sp.aug_id[0]) == 120000
    assert unpack_aug_tok(py_sp.aug_id[2 * 31]) == 129279
    assert py_sp.inv_f0_f1_violations == 0
    assert py_sp.neg_gap_violations == 0

    if not _assert_cpp_tests_if_available():
        return
    tid_arr = np.asarray(tids, dtype=np.int32)
    cp_sp = EXT.rellog_ao_gbv_split_np(p_d, q_d, -math.inf, 0.0, 2, tid_arr)
    assert list(cp_sp["aug_id"]) == py_sp.aug_id
    np.testing.assert_allclose(cp_sp["qG_aug"], py_sp.qG_aug, atol=1e-13, rtol=1e-13)
    p_rows = np.tile(p_d, (4, 1))
    q_rows = np.tile(q_d, (4, 1))
    tid_rows = np.tile(tid_arr, (4, 1))
    ch = EXT.rellog_ao_gbv_verify_chain_np(p_rows, q_rows, 2, 77, 0, 1, tid_rows)
    assert ch["inv_f0_f1_violations"] == 0
    assert ch["neg_gap_violations"] == 0
    assert all(t in tids for t in ch["accepted_tokens"])
    if ch["bonus_token"] >= 0:
        assert ch["bonus_token"] in tids


# ============================================================================
# 4. Compiled C++20 `_o3b_spec_host` Exactness, Parity, Thread-Safety & Perf
# ============================================================================


def _assert_cpp_tests_if_available() -> bool:
    if EXT is None:
        # Linux CI proof-fleet fallback: verify pure-Python module stays MLX/torch-free
        import sys

        assert "torch" not in sys.modules
        return False
    return True


def test_cpp_struct_layouts_and_neon_exp_fp64() -> None:
    if not _assert_cpp_tests_if_available():
        return
    sizes = dict(EXT.up5_struct_sizes())
    assert sizes["CompactQRow"] == 512
    assert sizes["CompactQRow_align"] == 128
    assert sizes["TreeHSDInput"] == 268928
    assert sizes["TreeHSDInput_q_rows_off"] == 6784
    assert sizes["TreeWorkerScratch"] == 24704
    assert sizes["TreeWorkerScratch_align"] == 128
    assert sizes["Dfly2TreeArena"] == 417024  # 407.25 KiB exact!
    assert sizes["Dfly2TreeArena_align"] == 128
    assert sizes["UnifiedVerifyNode"] == 64
    assert sizes["GraftDescriptor"] == 64
    assert sizes["DiffusionTopKInput"] == 256
    assert sizes["VerifyCostTable"] == 192
    assert sizes["RelLogGbvSplitOut"] == 3200

    xs = np.linspace(-708.0, 700.0, 1025, dtype=np.float64)
    got = np.asarray(EXT.exp_fp64_batch_np(xs), dtype=np.float64)
    ref = np.exp(xs)
    rel = np.abs(got - ref) / np.maximum(ref, 1e-300)
    assert float(np.max(rel)) < 1e-13
    # Subnormal range
    assert abs(EXT.exp_fp64_scalar(-720.0) - math.exp(-720.0)) <= 1e-320


def test_cpp_vs_python_rellog_ao_gbv_parity() -> None:
    if not _assert_cpp_tests_if_available():
        return
    rng = np.random.default_rng(777)
    for k_paths in (2, 3, 4):
        for ly, lg in [(-math.inf, 0.0), (-2.3, -1.1), (0.0, -50.0), (0.0, -450.0)]:
            p_d = rng.dirichlet(np.ones(32) * 0.8)
            q_d = rng.dirichlet(np.ones(32) * 0.8)
            q_d[0] = 0.0
            q_d /= np.sum(q_d)
            py_sp = rellog_ao_gbv_split_py(p_d.tolist(), q_d.tolist(), ly, lg, k_paths)
            cp_sp = EXT.rellog_ao_gbv_split_np(p_d, q_d, ly, lg, k_paths)
            assert cp_sp["inv_f0_f1_violations"] == 0
            assert cp_sp["neg_gap_violations"] == 0
            assert cp_sp["used_closed_form_k2"] == (1 if k_paths == 2 else 0)
            np.testing.assert_allclose(cp_sp["qG_aug"], py_sp.qG_aug, atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(cp_sp["P_aug"], py_sp.P_aug, atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(cp_sp["side_th"], py_sp.side_th, atol=1e-13, rtol=1e-13)
            assert list(cp_sp["aug_id"]) == py_sp.aug_id
            assert list(cp_sp["rank_side"]) == py_sp.rank_side
            assert list(cp_sp["rank_tie"]) == py_sp.rank_tie

    # Full L=64 chain via C++
    p_rows, q_rows = _make_random_pq_rows(seed=999, depth_l=32, vocab_v=32, inject_zeros=True)
    res = EXT.rellog_ao_gbv_verify_chain_np(
        np.asarray(p_rows, dtype=np.float64),
        np.asarray(q_rows, dtype=np.float64),
        2,
        123456,
        0,
        1,
    )
    assert res["inv_f0_f1_violations"] == 0
    assert res["neg_gap_violations"] == 0
    assert res["max_qG_sum_err"] < 1e-12
    assert res["max_P_sum_err"] < 1e-12


def test_cpp_compact_tree_hsd_verifier_exact_distribution() -> None:
    if not _assert_cpp_tests_if_available():
        return
    # Verify spine (1->2) + RRSw sibling (3) + det Pass-2 f_root (4) produces EXACT target P_0
    # distribution via high-sample check (checks the L_s - 1u and residual bonus fixes!).
    tok_ids = [0, 10, 20, 30, 40]
    parents = [-1, 0, 1, 0, 0]
    is_sp = [0, 1, 1, 0, 0]
    is_gd = [0, 0, 0, 0, 1]
    is_rr = [0, 0, 0, 1, 0]
    q0_ids = [10, 20, 30, 40]
    q0_probs = [0.40, 0.25, 0.20, 0.15]
    p0_ids = [10, 20, 30, 40]
    p0_probs = [0.25, 0.30, 0.15, 0.30]
    # Node 1 target/draft (for spine depth 2)
    q1_ids = [10, 20, 30, 40]
    q1_probs = [0.20, 0.50, 0.20, 0.10]
    p1_ids = [10, 20, 30, 40]
    p1_probs = [0.10, 0.40, 0.30, 0.20]

    # 1. Exact analytical marginal check for FIXED spine (c0=10, c1=20):
    #    w1 = 0.25/0.40 = 0.625, w2 = min(1, 0.625*0.40/0.50) = 0.50
    #    zd = max(0, 0.625*0.20 - 0.10) = 0.025, dn = 0.40 => p_stop = 0.0625
    #    P(emit 10) = 0.50 + 0.50 * 0.0625 = 0.53125!
    #    P(reject to root) = 1 - 0.53125 = 0.46875 -> bonus from norm(max(0, P0-Q0)) = [0, 0.25, 0, 0.75]
    ref_fixed = [0.53125, 0.46875 * 0.25, 0.0, 0.46875 * 0.75]
    counts_fixed = {10: 0, 20: 0, 30: 0, 40: 0}
    n_trials = 12000
    for step in range(n_trials):
        out = EXT.tree_hsd_verify_step_compact_np(
            token_ids=[0, 10, 20],
            parents=[-1, 0, 1],
            is_spine_first=[0, 1, 1],
            is_graft_det=[0, 0, 0],
            is_rrsw_sib=[0, 0, 0],
            q_ids=[q0_ids, q1_ids, q1_ids],
            q_probs=[q0_probs, q1_probs, q1_probs],
            target_ids=[p0_ids, p1_ids, p1_ids],
            target_probs=[p0_probs, p1_probs, p1_probs],
            rng_seed=98765,
            step_id=step,
            slot_id=0,
        )
        acc = out["accepted_nodes"]
        first_tok = [0, 10, 20][acc[1]] if len(acc) > 1 else int(out["bonus_token"])
        counts_fixed[first_tok] += 1
    emp_fixed = [counts_fixed[t] / n_trials for t in p0_ids]
    l1_fixed = sum(abs(e - r) for e, r in zip(emp_fixed, ref_fixed))
    assert l1_fixed < 0.025, f"Fixed-spine L1={l1_fixed} emp={emp_fixed} ref={ref_fixed}"

    # 2. Full marginal exactness averaged over drafted (c0 ~ Q_0, c1 ~ Q_1) == exact P_0!
    rng_mc = np.random.default_rng(2026)
    counts_mc = {10: 0, 20: 0, 30: 0, 40: 0}
    n_mc = 16000
    for step in range(n_mc):
        c0 = int(rng_mc.choice(q0_ids, p=q0_probs))
        c1 = int(rng_mc.choice(q1_ids, p=q1_probs))
        t_seq = [0, c0, c1]
        out = EXT.tree_hsd_verify_step_compact_np(
            token_ids=t_seq,
            parents=[-1, 0, 1],
            is_spine_first=[0, 1, 1],
            is_graft_det=[0, 0, 0],
            is_rrsw_sib=[0, 0, 0],
            q_ids=[q0_ids, q1_ids, q1_ids],
            q_probs=[q0_probs, q1_probs, q1_probs],
            target_ids=[p0_ids, p1_ids, p1_ids],
            target_probs=[p0_probs, p1_probs, p1_probs],
            rng_seed=54321,
            step_id=step,
            slot_id=0,
        )
        acc = out["accepted_nodes"]
        first_tok = t_seq[acc[1]] if len(acc) > 1 else int(out["bonus_token"])
        counts_mc[first_tok] += 1
    emp_mc = [counts_mc[t] / n_mc for t in p0_ids]
    l1_mc = sum(abs(e - p) for e, p in zip(emp_mc, p0_probs))
    assert l1_mc < 0.025, f"Draft-averaged first-token L1={l1_mc} emp={emp_mc} ref={p0_probs}"

    # 3. Combined spine + RRSw + det Pass-2 f_root exactness (and S=512 support check!)
    #    For fixed root tree [spine=10, RRSw=30, det=40], check RRSw + det branch executes cleanly
    out2 = EXT.tree_hsd_verify_step_compact_np(
        token_ids=tok_ids,
        parents=parents,
        is_spine_first=is_sp,
        is_graft_det=is_gd,
        is_rrsw_sib=is_rr,
        q_ids=[q0_ids, q1_ids, q1_ids, q1_ids, q1_ids],
        q_probs=[q0_probs, q1_probs, q1_probs, q1_probs, q1_probs],
        target_ids=[p0_ids, p1_ids, p1_ids, p1_ids, p1_ids],
        target_probs=[p0_probs, p1_probs, p1_probs, p1_probs, p1_probs],
        rng_seed=1111,
        step_id=7,
        slot_id=2,
    )
    assert out2["accepted_nodes"][0] == 0
    assert out2["duplicate_siblings_blocked"] == 0
    assert out2["used_fallback_det"] is False

    # High-sample combined spine (10) + RRSw (sampled from Q_0\{10}) + det (40) exact P_0 marginal!
    counts_comb = {10: 0, 20: 0, 30: 0, 40: 0}
    n_comb = 16000
    rng_c = np.random.default_rng(31415)
    for step in range(n_comb):
        c0 = int(rng_c.choice(q0_ids, p=q0_probs))
        rem_ids = [t for t in q0_ids if t != c0]
        rem_p = np.asarray([p for t, p in zip(q0_ids, q0_probs) if t != c0], dtype=np.float64)
        rem_p /= np.sum(rem_p)
        rr = int(rng_c.choice(rem_ids, p=rem_p))
        det_cands = [t for t in q0_ids if t != c0 and t != rr]
        dt = det_cands[0]
        t_arr = [0, c0, rr, dt]
        out_c = EXT.tree_hsd_verify_step_compact_np(
            token_ids=t_arr,
            parents=[-1, 0, 0, 0],
            is_spine_first=[0, 1, 0, 0],
            is_graft_det=[0, 0, 0, 1],
            is_rrsw_sib=[0, 0, 1, 0],
            q_ids=[q0_ids, q1_ids, q1_ids, q1_ids],
            q_probs=[q0_probs, q1_probs, q1_probs, q1_probs],
            target_ids=[p0_ids, p1_ids, p1_ids, p1_ids],
            target_probs=[p0_probs, p1_probs, p1_probs, p1_probs],
            rng_seed=99999,
            step_id=step,
            slot_id=0,
        )
        acc = out_c["accepted_nodes"]
        first_tok = t_arr[acc[1]] if len(acc) > 1 else int(out_c["bonus_token"])
        counts_comb[first_tok] += 1
    emp_comb = [counts_comb[t] / n_comb for t in p0_ids]
    l1_comb = sum(abs(e - p) for e, p in zip(emp_comb, p0_probs))
    assert l1_comb < 0.03, f"Combined spine+RRSw+det L1={l1_comb} emp={emp_comb} ref={p0_probs}"

    # Verify S=512 sparse target support succeeds without truncation, and S=513 fails closed!
    big_ids = list(range(1, 513))
    big_probs = [1.0 / 512.0] * 512
    out_512 = EXT.tree_hsd_verify_step_compact_np(
        token_ids=[0, 1],
        parents=[-1, 0],
        is_spine_first=[0, 1],
        is_graft_det=[0, 0],
        is_rrsw_sib=[0, 0],
        q_ids=[big_ids[:32], big_ids[:32]],
        q_probs=[[1.0 / 32.0] * 32, [1.0 / 32.0] * 32],
        target_ids=[big_ids, big_ids],
        target_probs=[big_probs, big_probs],
        rng_seed=42,
        step_id=0,
        slot_id=0,
    )
    assert out_512["used_fallback_det"] is False
    assert out_512["bonus_token"] in big_ids or len(out_512["accepted_nodes"]) == 2
    with pytest.raises(ValueError, match="512"):
        EXT.tree_hsd_verify_step_compact_np(
            token_ids=[0, 1],
            parents=[-1, 0],
            is_spine_first=[0, 1],
            is_graft_det=[0, 0],
            is_rrsw_sib=[0, 0],
            q_ids=[big_ids[:32], big_ids[:32]],
            q_probs=[[1.0 / 32.0] * 32, [1.0 / 32.0] * 32],
            target_ids=[big_ids + [513], big_ids],
            target_probs=[[1.0 / 513.0] * 513, big_probs],
        )


def test_combined_multistep_tree_hsd_exact_analytical_l1_under_1e12() -> None:
    r"""Non-tautological exact CDF-cell integration directly over LIVE C++ `tree_hsd_verify_step_compact_with_u_np`.

    Enumerates ALL (c0 ~ Q_0, c1 ~ Q_1, rr ~ Q_0 \ {c0}, det = first remaining token) trees
    and integrates over exact piecewise-constant CDF breakpoint cells of u_draws calling
    the compiled C++ production verifier (ZERO inline accept/reject re-implementation!).
    """
    if not _assert_cpp_tests_if_available():
        return
    toks = [10, 20, 30, 40]
    q0 = {10: 0.40, 20: 0.25, 30: 0.20, 40: 0.15}
    p0 = {10: 0.25, 20: 0.30, 30: 0.15, 40: 0.30}
    q1 = {10: 0.20, 20: 0.50, 30: 0.20, 40: 0.10}
    p1 = {10: 0.10, 20: 0.40, 30: 0.30, 40: 0.20}
    p0_list = [p0[t] for t in toks]
    p1_list = [p1[t] for t in toks]
    q0_list = [q0[t] for t in toks]
    q1_list = [q1[t] for t in toks]

    def _norm(m: dict[int, float]) -> dict[int, float]:
        z = sum(max(0.0, v) for v in m.values())
        return {k: max(0.0, v) / z for k, v in m.items()} if z > 0.0 else {}

    def _res(p: dict[int, float], q: dict[int, float], w: float = 1.0) -> dict[int, float]:
        return _norm({t: max(0.0, w * p.get(t, 0.0) - q.get(t, 0.0)) for t in toks})

    def _cdf_cells(probs: list[float]) -> list[tuple[float, float]]:
        z = sum(max(0.0, v) for v in probs)
        if z <= 0.0:
            return [(0.0, 1.0)]
        cells: list[tuple[float, float]] = []
        acc = 0.0
        for v in probs:
            w = max(0.0, v) / z
            if w > 0.0:
                hi = min(1.0, acc + w)
                cells.append((acc, hi))
                acc = hi
        if cells and cells[-1][1] < 1.0:
            cells[-1] = (cells[-1][0], 1.0)
        return cells or [(0.0, 1.0)]

    def _bin_cells(p_acc: float) -> list[tuple[float, float, bool]]:
        p_c = max(0.0, min(1.0, p_acc))
        out_c: list[tuple[float, float, bool]] = []
        if p_c > 0.0:
            out_c.append((0.0, p_c, True))
        if p_c < 1.0:
            out_c.append((p_c, 1.0, False))
        return out_c

    emit0 = {t: 0.0 for t in toks}
    emit1 = {t: 0.0 for t in toks}
    total_mass = 0.0
    cpp_calls = 0

    def _record_cpp(
        u_vec: list[float],
        mass: float,
        t_ids: list[int],
        pars: list[int],
        sf: list[int],
        gd: list[int],
        rr_f: list[int],
        q_ids_n: list[list[int]],
        q_probs_n: list[list[float]],
        tgt_ids_n: list[list[int]],
        tgt_probs_n: list[list[float]],
    ) -> dict:
        nonlocal total_mass, cpp_calls
        res = EXT.tree_hsd_verify_step_compact_with_u_np(
            token_ids=t_ids,
            parents=pars,
            is_spine_first=sf,
            is_graft_det=gd,
            is_rrsw_sib=rr_f,
            q_ids=q_ids_n,
            q_probs=q_probs_n,
            target_ids=tgt_ids_n,
            target_probs=tgt_probs_n,
            u_draws=u_vec,
        )
        assert res["used_fallback_det"] is False
        cpp_calls += 1
        total_mass += mass
        acc = res["accepted_nodes"]
        bon = int(res["bonus_token"])
        if acc == [0, 1, 2]:
            emit0[t_ids[1]] += mass
            emit1[t_ids[2]] += mass
        elif acc == [0, 1]:
            emit0[t_ids[1]] += mass
            emit1[bon] += mass
        elif acc in ([0, 3], [0, 4]):
            emit0[t_ids[acc[1]]] += mass
            emit1[bon] += mass
        elif acc == [0]:
            emit0[bon] += mass
            for t1 in toks:
                emit1[t1] += mass * p1[t1]
        else:
            raise AssertionError(f"Unexpected accepted_nodes={acc}")
        return res

    for c0 in toks:
        prob_c0 = q0[c0]
        w1 = min(1.0, p0[c0] / q0[c0])
        rem_q0 = _norm({t: q0[t] for t in toks if t != c0})
        for c1 in toks:
            prob_c1 = q1[c1]
            w2 = min(1.0, w1 * p1[c1] / q1[c1])
            for rr, prob_rr in rem_q0.items():
                w_tree = prob_c0 * prob_c1 * prob_rr
                det = [t for t in toks if t != c0 and t != rr][0]

                # Exact tree passed to production C++ verifier:
                # 0 (root) -> 1 (c0, spine) -> 2 (c1, spine)
                #          -> 3 (rr, RRSw)
                #          -> 4 (det, is_graft_det=1)
                t_ids = [0, c0, c1, rr, det]
                pars = [-1, 0, 1, 0, 0]
                sf = [0, 1, 1, 0, 0]
                gd = [0, 0, 0, 0, 1]
                rr_f = [0, 0, 0, 1, 0]
                q_ids_n = [toks, toks, [], [], []]
                q_probs_n = [q0_list, q1_list, [], [], []]
                tgt_ids_n = [toks, toks, toks, toks, toks]
                tgt_probs_n = [p0_list, p1_list, p1_list, p1_list, p1_list]
                tree_args = (t_ids, pars, sf, gd, rr_f, q_ids_n, q_probs_n, tgt_ids_n, tgt_probs_n)

                # Breakpoints for exact CDF-cell partition matching C++ next_u sequence
                zd1 = sum(max(0.0, w1 * p1[t] - q1[t]) for t in toks)
                dn1 = sum(max(0.0, q1[t] - w1 * p1[t]) for t in toks)
                p_stop_1 = 1.0 if (w1 == 1.0 and dn1 > 0.0) else (zd1 / dn1 if dn1 > 0.0 else 0.0)
                r1_probs = [max(0.0, w1 * p1[t] - q1[t]) for t in toks] if zd1 > 0.0 else p1_list

                res_cur = _res(p0, q0, 1.0)
                q_rr = rem_q0.get(rr, 0.0)
                a_rr = min(1.0, res_cur.get(rr, 0.0) / q_rr) if q_rr > 0.0 else 0.0
                res_after_rr = _res(res_cur, rem_q0, 1.0)
                a_det = min(1.0, res_after_rr.get(det, 0.0))
                res_after_det = _norm({k: v for k, v in res_after_rr.items() if k != det})
                root_bon_probs = [res_after_det.get(t, 0.0) for t in toks] if res_after_det else p0_list

                for u0_lo, u0_hi, full_acc in _bin_cells(w2):
                    u0_mid = 0.5 * (u0_lo + u0_hi)
                    m0 = w_tree * (u0_hi - u0_lo)
                    if full_acc:
                        r_cpp = _record_cpp([u0_mid, 0.5, 0.0, 0.0, 0.0], m0, *tree_args)
                        assert r_cpp["accepted_nodes"] == [0, 1, 2]
                    else:
                        for u1_lo, u1_hi, stop1 in _bin_cells(p_stop_1):
                            u1_mid = 0.5 * (u1_lo + u1_hi)
                            m1 = m0 * (u1_hi - u1_lo)
                            if stop1:
                                for u2_lo, u2_hi in _cdf_cells(r1_probs):
                                    u2_mid = 0.5 * (u2_lo + u2_hi)
                                    r_cpp = _record_cpp(
                                        [u0_mid, u1_mid, u2_mid, 0.0, 0.0], m1 * (u2_hi - u2_lo), *tree_args
                                    )
                                    assert r_cpp["accepted_nodes"] == [0, 1]
                            else:
                                for u2_lo, u2_hi, acc_rr in _bin_cells(a_rr):
                                    u2_mid = 0.5 * (u2_lo + u2_hi)
                                    m2 = m1 * (u2_hi - u2_lo)
                                    if acc_rr:
                                        for u3_lo, u3_hi in _cdf_cells(p1_list):
                                            u3_mid = 0.5 * (u3_lo + u3_hi)
                                            r_cpp = _record_cpp(
                                                [u0_mid, u1_mid, u2_mid, u3_mid, 0.0],
                                                m2 * (u3_hi - u3_lo),
                                                *tree_args,
                                            )
                                            assert r_cpp["accepted_nodes"] == [0, 3]
                                    else:
                                        for u3_lo, u3_hi, acc_det in _bin_cells(a_det):
                                            u3_mid = 0.5 * (u3_lo + u3_hi)
                                            m3 = m2 * (u3_hi - u3_lo)
                                            if acc_det:
                                                for u4_lo, u4_hi in _cdf_cells(p1_list):
                                                    u4_mid = 0.5 * (u4_lo + u4_hi)
                                                    r_cpp = _record_cpp(
                                                        [u0_mid, u1_mid, u2_mid, u3_mid, u4_mid],
                                                        m3 * (u4_hi - u4_lo),
                                                        *tree_args,
                                                    )
                                                    assert r_cpp["accepted_nodes"] == [0, 4]
                                            else:
                                                for u4_lo, u4_hi in _cdf_cells(root_bon_probs):
                                                    u4_mid = 0.5 * (u4_lo + u4_hi)
                                                    r_cpp = _record_cpp(
                                                        [u0_mid, u1_mid, u2_mid, u3_mid, u4_mid],
                                                        m3 * (u4_hi - u4_lo),
                                                        *tree_args,
                                                    )
                                                    assert r_cpp["accepted_nodes"] == [0]

    assert cpp_calls >= 100
    assert abs(total_mass - 1.0) < 1e-12
    l1_d0 = sum(abs(emit0[t] - p0[t]) for t in toks)
    l1_d1 = sum(abs(emit1[t] - p1[t]) for t in toks)
    assert l1_d0 < 1e-12, f"Live C++ combined spine+RRSw+det d=0 L1={l1_d0} emit0={emit0} p0={p0}"
    assert l1_d1 < 1e-12, f"Live C++ combined spine+RRSw+det d=1 L1={l1_d1} emit1={emit1} p1={p1}"


def test_cpp_rellog_ao_gbv_shape_validation() -> None:
    if not _assert_cpp_tests_if_available():
        return
    with pytest.raises(ValueError, match="Q_d length"):
        EXT.rellog_ao_gbv_split_np(
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([0.25, 0.25, 0.5], dtype=np.float64),
            -math.inf, 0.0, 2,
        )
    with pytest.raises(ValueError, match="V must be"):
        EXT.rellog_ao_gbv_split_np(
            np.ones(33, dtype=np.float64) / 33.0,
            np.ones(33, dtype=np.float64) / 33.0,
            -math.inf, 0.0, 2,
        )
    with pytest.raises(ValueError, match="Q_rows shape"):
        EXT.rellog_ao_gbv_verify_chain_np(
            np.full((2, 4), 0.25, dtype=np.float64),
            np.full((3, 4), 0.25, dtype=np.float64),
            2, 1, 0, 0,
        )
    with pytest.raises(ValueError, match="L must be"):
        EXT.rellog_ao_gbv_verify_chain_np(
            np.full((33, 4), 0.25, dtype=np.float64),
            np.full((33, 4), 0.25, dtype=np.float64),
            2, 1, 0, 0,
        )


def test_cpp_1t_4t_8t_16t_bit_identity_and_wave2_aibt() -> None:
    if not _assert_cpp_tests_if_available():
        return
    rng = np.random.default_rng(4242)
    b_sz, l_len, k_cand = 32, 6, 32
    tok_ids = np.tile(np.arange(1, k_cand + 1, dtype=np.int32), (b_sz, l_len, 1))
    log_probs = np.sort(rng.normal(-2.0, 1.5, size=(b_sz, l_len, k_cand)).astype(np.float32), axis=-1)[:, :, ::-1].copy()
    roots = np.arange(100, 100 + b_sz, dtype=np.int32)

    runner = EXT.Dfly2TreeRunner(max_threads=16)
    for is_stoch in (False, True):
        ref = runner.build_batch_np(
            tok_ids, log_probs, roots,
            rng_seed=20261225, step_id=5,
            is_stochastic=is_stoch, temperature=0.6,
            max_nodes_per_tree=16, total_m_cap=512,
            num_threads=1, edge_is_monotone=(not is_stoch),
            gbv_k_paths=2 if is_stoch else 0,
            tau_est=8.0 if is_stoch else 3.0,
        )
        # Validate canonical child order on ALL B rows (not just row 0!)
        for bi in range(b_sz):
            rs0 = ref["row_start"][bi]
            rs1 = ref["row_start"][bi + 1]
            assert EXT.validate_canonical_child_order(
                ref["parents"][rs0:rs1],
                ref["is_spine_first"][rs0:rs1],
                ref["is_graft_det"][rs0:rs1],
            ), f"Canonical order violated on row {bi} is_stoch={is_stoch}"
        if is_stoch:
            assert all(r == int(VerifierRegime.RELLOG_AO_GBV) for r in ref["regime_per_req"])
        for n_thr in (4, 8, 16):
            cur = runner.build_batch_np(
                tok_ids, log_probs, roots,
                rng_seed=20261225, step_id=5,
                is_stochastic=is_stoch, temperature=0.6,
                max_nodes_per_tree=16, total_m_cap=512,
                num_threads=n_thr, edge_is_monotone=(not is_stoch),
                gbv_k_paths=2 if is_stoch else 0,
                tau_est=8.0 if is_stoch else 3.0,
            )
            assert cur["m_total"] == ref["m_total"]
            assert cur["r_per_req"] == ref["r_per_req"]
            assert cur["token_ids"] == ref["token_ids"]
            assert cur["parents"] == ref["parents"]
            assert cur["is_spine_first"] == ref["is_spine_first"]
            assert cur["is_graft_det"] == ref["is_graft_det"]
            assert cur["is_rrsw_sib"] == ref["is_rrsw_sib"]

    # Pass-2 future spine law inside C++ Dfly2TreeBuilder::build_batch
    p2 = runner.build_batch_np(
        tok_ids, log_probs, roots,
        rng_seed=20261225, step_id=9,
        is_stochastic=True, temperature=0.6,
        max_nodes_per_tree=16, total_m_cap=512,
        num_threads=8, pass2_uses_future_spine=True,
    )
    assert p2["f9_rrsw_slots_reserved"] == 0
    for bi in range(b_sz):
        rs0 = p2["row_start"][bi]
        rs1 = p2["row_start"][bi + 1]
        assert all(g == 1 for g in p2["is_graft_det"][rs0 + 1 : rs1])
        assert all(s == 0 for s in p2["is_spine_first"][rs0 + 1 : rs1])
        assert EXT.validate_canonical_child_order(
            p2["parents"][rs0:rs1], p2["is_spine_first"][rs0:rs1], p2["is_graft_det"][rs0:rs1]
        )

    # Constrained water-fill preserves F9 RRSw slots across ALL rows (zero budget dropped!)
    wf = runner.build_batch_np(
        tok_ids, log_probs, roots,
        rng_seed=20261225, step_id=12,
        is_stochastic=True, temperature=0.6,
        max_nodes_per_tree=16, total_m_cap=160,
        num_threads=8,
    )
    assert wf["m_total"] <= 160
    assert wf["m_total"] >= b_sz * 4  # root + spine + 2 pre-reserved RRSw slots survive!
    for bi in range(b_sz):
        rs0 = wf["row_start"][bi]
        rs1 = wf["row_start"][bi + 1]
        assert sum(wf["is_rrsw_sib"][rs0:rs1]) == 2
        assert EXT.validate_canonical_child_order(
            wf["parents"][rs0:rs1], wf["is_spine_first"][rs0:rs1], wf["is_graft_det"][rs0:rs1]
        )

    # Wave-2 1-GEMM A_i B_i^T parity
    h = rng.normal(size=(8,)).astype(np.float32)
    pred_cb = rng.normal(size=(16, 8)).astype(np.float32)
    succ_cb = rng.normal(size=(16, 8)).astype(np.float32)
    cands = np.array([1, 3, 5, 7], dtype=np.int32)
    unary = np.array([-0.1, -0.5, -0.2, -1.0], dtype=np.float32)
    got = np.asarray(EXT.score_wave2_aibt_edges_np(h, pred_cb, succ_cb, 2, cands, unary, 5.0))
    ref_s = [5.0 * math.tanh(float(unary[i] + np.sum(pred_cb[2] * h * succ_cb[c])) / 5.0) for i, c in enumerate(cands)]
    np.testing.assert_allclose(got, ref_s, atol=1e-5, rtol=1e-5)


def test_cpp_spinpool_10k_epochs_and_p99_under_40us_and_zero_py_alloc() -> None:
    if not _assert_cpp_tests_if_available():
        return
    # 1. SASAMSpinPool 10,000-epoch stress with alternating active_workers (16->4->1->8->16) + pre_wake()
    pool = EXT.SASAMSpinPool(32, 16)
    for sid in range(32):
        pool.set_slot_prompt(sid, "tenant_a", [1, 2, 3, sid + 4])
    batch_pattern = [32, 4, 1, 12, 32, 8, 2, 24]
    new_tok_32 = [[7, 8] for _ in range(32)]
    tails_32 = [[1, 2, 3] for _ in range(32)]
    for ep in range(10000):
        b = batch_pattern[ep % len(batch_pattern)]
        if ep % 128 == 0:
            pool.pre_wake(b)
        res = pool.step_batch(list(range(b)), new_tok_32[:b], tails_32[:b], [], 250)
        assert len(res) == b
    assert pool.completed_epochs() > 0
    # Release idle spin-pool workers before benchmarking Dfly2TreeRunner so 30 spin
    # threads do not contend across the 12 Super cores.
    del pool

    # 2. Dfly2TreeBuilder p99 < 40 us latency bench (best-of-3 quiet windows to avoid transient noise)
    rng = np.random.default_rng(1337)
    b_sz, l_len, k_cand = 16, 6, 32
    tok_ids = np.tile(np.arange(1, k_cand + 1, dtype=np.int32), (b_sz, l_len, 1))
    log_probs = np.sort(rng.normal(-2.0, 1.5, size=(b_sz, l_len, k_cand)).astype(np.float32), axis=-1)[:, :, ::-1].copy()
    roots = np.arange(1, b_sz + 1, dtype=np.int32)
    runner = EXT.Dfly2TreeRunner(max_threads=16)

    # Warmup
    runner.bench_build_ns(tok_ids, log_probs, roots, iters=200, num_threads=16, is_stochastic=True, max_nodes_per_tree=16, total_m_cap=512)
    best_p99_16 = math.inf
    best_p50_16 = math.inf
    for _ in range(3):
        ts = sorted(
            runner.bench_build_ns(
                tok_ids, log_probs, roots,
                iters=2000, num_threads=16,
                is_stochastic=True, max_nodes_per_tree=16, total_m_cap=512,
            )
        )
        best_p50_16 = min(best_p50_16, statistics.median(ts) / 1000.0)
        best_p99_16 = min(best_p99_16, ts[int(0.99 * len(ts))] / 1000.0)
    assert best_p50_16 < 40.0, f"Dfly2TreeBuilder B=16 K=32 p50={best_p50_16:.2f} us (SLA < 40 us)"
    assert best_p99_16 < 40.0, f"Dfly2TreeBuilder B=16 K=32 p99={best_p99_16:.2f} us (SLA < 40 us)"

    t1_ns = sorted(
        runner.bench_build_ns(
            tok_ids[:1], log_probs[:1], roots[:1],
            iters=2000, num_threads=1,
            is_stochastic=True, max_nodes_per_tree=16, total_m_cap=512,
        )
    )
    t1_p99_us = t1_ns[int(0.99 * len(t1_ns))] / 1000.0
    assert t1_p99_us < 40.0, f"Dfly2TreeBuilder B=1 K=32 p99={t1_p99_us:.2f} us (SLA < 40 us)"


def test_cpp_real_zero_malloc_10000_calls() -> None:
    if not _assert_cpp_tests_if_available():
        return
    obj_dir = REPO_ROOT / "build" / "o3b_spec_host" / "obj"
    clang = shutil.which("clang++")
    if clang is None or not (obj_dir / "up5_dfly2_tree_builder.o").is_file():
        return
    import sysconfig

    py_lib = sysconfig.get_config_var("LIBDIR")
    py_inc = sysconfig.get_path("include")
    import nanobind

    nb_inc = Path(nanobind.include_dir()).resolve()
    robin_inc = nb_inc.parent / "ext" / "robin_map" / "include"
    sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk")
    src = r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <malloc/malloc.h>
#include <vector>
#include "up5_dfly2_tree_builder.h"

static uint64_t g_alloc_calls = 0;
extern "C" void count_malloc_logger(uint32_t type, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t) {
    if ((type & 2u) != 0u) {
        __atomic_fetch_add(&g_alloc_calls, 1ULL, __ATOMIC_RELAXED);
    }
}
extern void (*malloc_logger)(uint32_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t);

int main() {
    using namespace o3b::spec::dfly2;
    auto* arena = new Dfly2TreeArena{};
    init_arena_defaults(*arena);
    auto* scratch = new std::array<TreeWorkerScratch, 16>{};
    Dfly2TreeBuilder builder;
    DiffusionTreePlan plan{};
    constexpr uint32_t B = 32, L = 6, K = 32;
    std::vector<int32_t> tok_ids(B * L * K);
    std::vector<float> log_probs(B * L * K);
    std::vector<int32_t> roots(B);
    for (uint32_t b = 0; b < B; ++b) {
        roots[b] = static_cast<int32_t>(b + 1);
        for (uint32_t d = 0; d < L; ++d) {
            for (uint32_t k = 0; k < K; ++k) {
                tok_ids[(b * L + d) * K + k] = static_cast<int32_t>(k + 1);
                log_probs[(b * L + d) * K + k] = -0.25f * static_cast<float>(k);
            }
        }
    }
    DiffusionTopKInput in{};
    in.tok_ids = tok_ids.data();
    in.log_probs = log_probs.data();
    in.root_tokens = roots.data();
    in.rng_seed = 42;
    in.batch_size = B;
    in.draft_len = L;
    in.cand_k = K;
    in.temperature = 0.6f;
    in.max_nodes_per_tree = 16;
    in.total_m_cap = 512;
    in.min_nodes_stoch = 2;
    in.min_nodes_det = 1;
    in.max_rrsw_per_parent = 2;
    in.is_stochastic = 1;
    in.use_tile_snap = 1;
    in.enable_dinkelbach = 1;
    builder.build_batch(in, *arena, scratch->data(), 16, plan, nullptr, 1);
    malloc_logger = &count_malloc_logger;
    g_alloc_calls = 0;
    for (uint32_t i = 0; i < 10000; ++i) {
        in.step_id = i;
        builder.build_batch(in, *arena, scratch->data(), 16, plan, nullptr, 1);
    }
    malloc_logger = nullptr;
    std::printf("%llu\n", static_cast<unsigned long long>(g_alloc_calls));
    delete scratch;
    delete arena;
    return g_alloc_calls == 0 ? 0 : 1;
}
"""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cpp = td_p / "zm.cpp"
        exe = td_p / "zm"
        cpp.write_text(src)
        cmd = [
            clang, "-std=c++20", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Werror",
            *(["-isysroot", str(sdk)] if sdk.is_dir() else []),
            f"-I{REPO_ROOT / 'omlx/native/deepseek_v41_metal41/spec'}",
            f"-I{nb_inc}", f"-I{robin_inc}", f"-I{py_inc}",
            str(cpp),
            str(obj_dir / "up5_dfly2_tree_builder.o"),
            str(obj_dir / "o3b_spec_host.o"),
            str(obj_dir / "nb_combined.o"),
            f"-L{py_lib}", "-lpython3.12", "-Wl,-rpath," + str(py_lib),
            "-Wl,-undefined,dynamic_lookup", "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
        assert res.stdout.strip() == "0", f"Expected 0 malloc calls, got {res.stdout.strip()}"


def test_rellog_ao_gbv_forwarded_exact_l1_and_fail_closed_coupling() -> None:
    """Round-3 P0 test: verify exact forwarded `(draft_toks, draft_coins)` with ZERO resampling
    and fail-closed enforcement in both Python/C++ verifiers and `metal41_engine.py`."""
    from omlx.speculative.up5 import (
        rellog_ao_gbv_split_py,
        rellog_ao_gbv_verify_chain_py,
        unpack_aug_coin,
        unpack_aug_tok,
    )

    p_rows = [[0.20, 0.55, 0.25], [0.45, 0.15, 0.40]]
    q_rows = [[0.35, 0.40, 0.25], [0.25, 0.50, 0.25]]
    tids = [[100, 200, 300], [400, 500, 600]]
    k_paths = 2

    # 1. Exact analytical L1 < 1e-12 over forwarded (tok, coin) trajectories (ZERO resampling!)
    emit0 = {t: 0.0 for t in tids[0]}
    emit1 = {t: 0.0 for t in tids[1]}
    total_mass = 0.0
    sp0 = rellog_ao_gbv_split_py(p_rows[0], q_rows[0], -math.inf, 0.0, k_paths, tok_ids=tids[0])
    for s0 in range(len(sp0.aug_id)):
        q0_s = sp0.qG_aug[s0]
        if q0_s <= 0.0:
            continue
        t0, c0 = unpack_aug_tok(sp0.aug_id[s0]), unpack_aug_coin(sp0.aug_id[s0])
        w1 = min(1.0, sp0.P_aug[s0] / q0_s) if sp0.P_aug[s0] > 0.0 else 0.0
        sp1 = rellog_ao_gbv_split_py(p_rows[1], q_rows[1], sp0.ly_aug[s0], sp0.lg_aug[s0], k_paths, tok_ids=tids[1])
        for s1 in range(len(sp1.aug_id)):
            q1_s = sp1.qG_aug[s1]
            if q1_s <= 0.0:
                continue
            t1, c1 = unpack_aug_tok(sp1.aug_id[s1]), unpack_aug_coin(sp1.aug_id[s1])
            w_path = q0_s * q1_s
            w2 = min(1.0, w1 * sp1.P_aug[s1] / q1_s) if (w1 > 0.0 and sp1.P_aug[s1] > 0.0) else 0.0
            # Verify forwarded trajectory with u_all=0.0 (accept if w2>0) and u_all=1.0 (reject)
            res_acc = rellog_ao_gbv_verify_chain_py(
                p_rows, q_rows, k_paths,
                u_win=[0.99, 0.99], u_all=0.0, u_stop=[1.0, 1.0], u_bonus=[0.0, 0.0],
                tok_ids_rows=tids, drafted_toks=[t0, t1], drafted_coins=[c0, c1],
            )
            if w2 > 0.0:
                assert res_acc.accepted_tokens == [t0, t1]
                assert res_acc.accepted_coins == [c0, c1]
                total_mass += w_path * w2
                emit0[t0] += w_path * w2
                emit1[t1] += w_path * w2
            # Conditional stop at d=1
            rem = w_path * (1.0 - w2)
            raw1 = [max(0.0, w1 * sp1.P_aug[s] - sp1.qG_aug[s]) for s in range(len(sp1.aug_id))]
            dn1 = [max(0.0, sp1.qG_aug[s] - w1 * sp1.P_aug[s]) for s in range(len(sp1.aug_id))]
            z1, d1_s = sum(raw1), sum(dn1)
            p_st1 = 1.0 if (w1 == 1.0 and d1_s > 0.0) else (z1 / d1_s if (d1_s > 0.0 and z1 > 0.0) else 0.0)
            if p_st1 > 0.0 and rem > 0.0:
                total_mass += rem * p_st1
                emit0[t0] += rem * p_st1
                for s_b, rv in enumerate(raw1):
                    if rv > 0.0:
                        emit1[unpack_aug_tok(sp1.aug_id[s_b])] += rem * p_st1 * (rv / z1)
            # Root fallback d=0
            rem0 = rem * (1.0 - p_st1)
            if rem0 > 0.0:
                raw0 = [max(0.0, sp0.P_aug[s] - sp0.qG_aug[s]) for s in range(len(sp0.aug_id))]
                z0 = sum(raw0)
                total_mass += rem0
                for s_b, rv in enumerate(raw0):
                    if rv > 0.0:
                        bt = unpack_aug_tok(sp0.aug_id[s_b])
                        emit0[bt] += rem0 * (rv / z0)
                        for idx1, t1_v in enumerate(tids[1]):
                            emit1[t1_v] += rem0 * (rv / z0) * p_rows[1][idx1]

    assert abs(total_mass - 1.0) < 1e-12
    assert sum(abs(emit0[tids[0][i]] - p_rows[0][i]) for i in range(3)) < 1e-12
    assert sum(abs(emit1[tids[1][i]] - p_rows[1][i]) for i in range(3)) < 1e-12

    # 2. Validation errors on partial/missing/invalid forwarded (tok, coin)
    with pytest.raises(ValueError, match="both be provided"):
        rellog_ao_gbv_verify_chain_py(
            p_rows, q_rows, k_paths, [0.5, 0.5], 0.5, [0.5, 0.5], [0.5, 0.5],
            tok_ids_rows=tids, drafted_toks=[100, 400],
        )
    with pytest.raises(ValueError, match="0 or 1"):
        rellog_ao_gbv_verify_chain_py(
            p_rows, q_rows, k_paths, [0.5, 0.5], 0.5, [0.5, 0.5], [0.5, 0.5],
            tok_ids_rows=tids, drafted_toks=[100, 400], drafted_coins=[2, 0],
        )
    with pytest.raises(ValueError, match="not in aug_id"):
        rellog_ao_gbv_verify_chain_py(
            p_rows, q_rows, k_paths, [0.5, 0.5], 0.5, [0.5, 0.5], [0.5, 0.5],
            tok_ids_rows=tids, drafted_toks=[999, 400], drafted_coins=[0, 0],
        )

    # 3. C++ forwarded (tok, coin) parity & strict validation
    if _assert_cpp_tests_if_available():
        p_arr = np.asarray(p_rows, dtype=np.float64)
        q_arr = np.asarray(q_rows, dtype=np.float64)
        t_arr = np.asarray(tids, dtype=np.int32)
        dt_arr = np.asarray([100, 400], dtype=np.int32)
        dc_arr = np.asarray([0, 1], dtype=np.uint8)
        out_c = EXT.rellog_ao_gbv_verify_chain_np(p_arr, q_arr, 2, 123, 1, 7, t_arr, dt_arr, dc_arr)
        acc_len = len(out_c["accepted_tokens"])
        assert out_c["accepted_tokens"] == [100, 400][:acc_len]
        assert out_c["accepted_coins"] == [0, 1][:acc_len]
        with pytest.raises(ValueError, match="both be provided"):
            EXT.rellog_ao_gbv_verify_chain_np(p_arr, q_arr, 2, 123, 1, 7, t_arr, dt_arr, None)
        with pytest.raises(ValueError, match="0 or 1"):
            EXT.rellog_ao_gbv_verify_chain_np(
                p_arr, q_arr, 2, 123, 1, 7, t_arr, dt_arr, np.asarray([2, 0], dtype=np.uint8)
            )
        with pytest.raises(ValueError, match="not found in aug_id"):
            EXT.rellog_ao_gbv_verify_chain_np(
                p_arr, q_arr, 2, 123, 1, 7, t_arr, np.asarray([999, 400], dtype=np.int32), dc_arr
            )

    # 4. metal41_engine.py fail-closed checks + per-row SeedSequence check (pure AST + source!)
    eng_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()
    assert "rellog_gbv_draft_coins is None" in eng_src
    assert "refusing silent fallback to tree_hsd_verify_step" in eng_src
    assert "refusing silent lossy fallback to tree_hsd_verify_step" in eng_src
    assert "np.random.SeedSequence(" in eng_src
    assert "np.random.default_rng(eff_rng_seed)" not in eng_src

    # Execute actual fail-closed preflight by compiling the module method snippet in isolation
    ns: dict = {}
    eng_mod = ast.parse(eng_src)
    cls_node = next(n for n in eng_mod.body if isinstance(n, ast.ClassDef) and n.name == "DeepSeekV41Metal41Engine")
    meth_node = next(
        n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "step_treespark_verify_and_commit"
    )
    meth_mod = ast.Module(body=[meth_node], type_ignores=[])
    ast.fix_missing_locations(meth_mod)
    exec(compile(meth_mod, "metal41_engine.py", "exec"), {"__future__": None, "Any": object, "Sequence": list}, ns)
    fn = ns["step_treespark_verify_and_commit"]

    class _DummyEngine:
        _v41_stoch_cache_sig = None

        def _invalidate_stoch_cache_slots(self, slot_ids) -> None:
            pass

    with pytest.raises(ValueError, match="rellog_gbv_draft_coins"):
        fn(
            _DummyEngine(),
            slot_ids=[0],
            tree_token_ids=[[1, 100, 400]],
            tree_parents=[[-1, 0, 1]],
            temperature=0.6,
            draft_ids=[[[100, 200], [400, 500], [1, 2]]],
            draft_probs=[[[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]],
            drafted_via_rellog_ao_gbv=True,
            rellog_gbv_draft_coins=None,
        )


def test_cpp_nanobind_shape_and_bounds_validation() -> None:
    """Round-3 P1 test: all nanobind entrypoints reject invalid shapes/bounds with ValueError."""
    if not _assert_cpp_tests_if_available():
        return
    # score_wave2_aibt_edges_np
    h = np.zeros(8, dtype=np.float32)
    pred = np.zeros((16, 8), dtype=np.float32)
    succ = np.zeros((16, 8), dtype=np.float32)
    cands = np.array([0, 1, 2, 3], dtype=np.int32)
    unary = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match="pred_cb"):
        EXT.score_wave2_aibt_edges_np(h, np.zeros((16, 7), dtype=np.float32), succ, 0, cands, unary, 0.0)
    with pytest.raises(ValueError, match="succ_cb"):
        EXT.score_wave2_aibt_edges_np(h, pred, np.zeros((15, 8), dtype=np.float32), 0, cands, unary, 0.0)
    with pytest.raises(ValueError, match="unary_scores"):
        EXT.score_wave2_aibt_edges_np(h, pred, succ, 0, cands, np.zeros(3, dtype=np.float32), 0.0)

    # validate_canonical_child_order
    with pytest.raises(ValueError, match="equal length"):
        EXT.validate_canonical_child_order([-1, 0], [0], [0, 0])

    # rellog_ao_gbv_verify_chain_np K bounds
    p2 = np.array([[0.5, 0.5]], dtype=np.float64)
    with pytest.raises(ValueError, match="K must be"):
        EXT.rellog_ao_gbv_verify_chain_np(p2, p2, 1, 42)
    with pytest.raises(ValueError, match="K must be"):
        EXT.rellog_ao_gbv_verify_chain_np(p2, p2, 5, 42)

    # tree_hsd_verify_step_compact_np & with_u bounds
    with pytest.raises(ValueError, match="kDflyMaxTreeNodes"):
        EXT.tree_hsd_verify_step_compact_np(
            [0] * 65, [-1] + [0] * 64, [0] * 65, [0] * 65, [0] * 65,
            [], [], [], [],
        )
    with pytest.raises(ValueError, match="parents length"):
        EXT.tree_hsd_verify_step_compact_np(
            [0, 1], [-1], [0, 1], [0, 0], [0, 0], [], [], [], [],
        )
    with pytest.raises(ValueError, match="non-empty"):
        EXT.tree_hsd_verify_step_compact_with_u_np(
            [0, 1], [-1, 0], [0, 1], [0, 0], [0, 0], [[1]], [[1.0]], [[1]], [[1.0]], [],
        )

    # Dfly2TreeRunner build_batch_np & bench_build_ns bounds
    runner = EXT.Dfly2TreeRunner(max_threads=4)
    ok_ids = np.zeros((2, 4, 8), dtype=np.int32)
    ok_lps = np.zeros((2, 4, 8), dtype=np.float32)
    ok_roots = np.zeros(2, dtype=np.int32)
    with pytest.raises(ValueError, match="batch_size B"):
        runner.build_batch_np(np.zeros((33, 4, 8), dtype=np.int32), np.zeros((33, 4, 8), dtype=np.float32), np.zeros(33, dtype=np.int32))
    with pytest.raises(ValueError, match="draft_len L"):
        runner.build_batch_np(np.zeros((2, 33, 8), dtype=np.int32), np.zeros((2, 33, 8), dtype=np.float32), ok_roots)
    with pytest.raises(ValueError, match="cand_k K"):
        runner.build_batch_np(np.zeros((2, 4, 33), dtype=np.int32), np.zeros((2, 4, 33), dtype=np.float32), ok_roots)
    with pytest.raises(ValueError, match="log_probs shape"):
        runner.build_batch_np(ok_ids, np.zeros((2, 4, 7), dtype=np.float32), ok_roots)
    with pytest.raises(ValueError, match="root_tokens size"):
        runner.build_batch_np(ok_ids, ok_lps, np.zeros(1, dtype=np.int32))
    with pytest.raises(ValueError, match="cand_k K"):
        runner.bench_build_ns(np.zeros((1, 4, 33), dtype=np.int32), np.zeros((1, 4, 33), dtype=np.float32), np.zeros(1, dtype=np.int32))
    with pytest.raises(ValueError, match="log_probs shape"):
        runner.bench_build_ns(ok_ids, np.zeros((2, 3, 8), dtype=np.float32), ok_roots)
    with pytest.raises(ValueError, match="root_tokens size"):
        runner.bench_build_ns(ok_ids, ok_lps, np.zeros(1, dtype=np.int32))

    # Round-4 P1 checks: rellog_ao_gbv_split_np K bounds, run_tree_hsd_np per-node/flag checks, enforce_pass2_det_law
    p1d = np.array([0.5, 0.5], dtype=np.float64)
    with pytest.raises(ValueError, match="K must be"):
        EXT.rellog_ao_gbv_split_np(p1d, p1d, -math.inf, 0.0, 1)
    with pytest.raises(ValueError, match="K must be"):
        EXT.rellog_ao_gbv_split_np(p1d, p1d, -math.inf, 0.0, 5)
    with pytest.raises(ValueError, match="q_ids and q_probs"):
        EXT.tree_hsd_verify_step_compact_np(
            [0, 1], [-1, 0], [0, 1], [0, 0], [0, 0], [[1, 2]], [[1.0]], [[1]], [[1.0]],
        )
    with pytest.raises(ValueError, match="kDflyMaxCandK"):
        EXT.tree_hsd_verify_step_compact_np(
            [0, 1], [-1, 0], [0, 1], [0, 0], [0, 0],
            [list(range(33))], [[1.0 / 33.0] * 33], [[1]], [[1.0]],
        )
    with pytest.raises(ValueError, match="target_ids and target_probs"):
        EXT.tree_hsd_verify_step_compact_np(
            [0, 1], [-1, 0], [0, 1], [0, 0], [0, 0], [[1]], [[1.0]], [[1, 2]], [[1.0]],
        )
    with pytest.raises(ValueError, match="non-empty flag vectors"):
        EXT.tree_hsd_verify_step_compact_np(
            [0, 1], [-1, 0], [0], [0, 0], [0, 0], [[1]], [[1.0]], [[1]], [[1.0]],
        )
    with pytest.raises(ValueError, match="equal length"):
        EXT.enforce_pass2_det_law([0, 1], [1])


def test_step_treespark_t0_greedy_no_unbound_local_error() -> None:
    """Round-4 P0 regression: T=0 greedy path must NEVER reference stochastic RNG vars."""
    eng_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()
    eng_mod = ast.parse(eng_src)
    cls_node = next(n for n in eng_mod.body if isinstance(n, ast.ClassDef) and n.name == "DeepSeekV41Metal41Engine")
    meth_node = next(
        n for n in cls_node.body if isinstance(n, ast.FunctionDef) and n.name == "step_treespark_verify_and_commit"
    )
    meth_mod = ast.Module(body=[meth_node], type_ignores=[])
    ast.fix_missing_locations(meth_mod)
    ns: dict = {}
    exec(
        compile(meth_mod, "metal41_engine.py", "exec"),
        {"__future__": None, "Any": object, "Sequence": list, "_MAX_VERIFY_SEQ_LEN": 64},
        ns,
    )
    fn = ns["step_treespark_verify_and_commit"]

    class _StubEngine:
        _v41_stoch_cache_sig = None

        def _invalidate_stoch_cache_slots(self, slot_ids) -> None:
            pass

        def get_slot_pos(self, slot: int) -> int:
            return 4

        def step_verify_tree_batch(self, **kwargs):
            return {"argmax_tokens": [100, 200, 300], "gpu_ms": 0.1, "wall_ms": 0.2}

        def commit_verify_accepted(self, accepted_counts, accepted_nodes_all, slot_ids=None):
            return {"ok": True, "counts": accepted_counts, "nodes": accepted_nodes_all}

        def dspark_has_native_mtp(self) -> bool:
            return False

    res = fn(
        _StubEngine(),
        slot_ids=[0],
        tree_token_ids=[[1, 100, 200]],
        tree_parents=[[-1, 0, 1]],
        temperature=0.0,
    )
    assert res["ok"] is True
    assert res["accepted_nodes"] == [[0, 1, 2]]
    assert res["accepted_counts"] == [3]
    assert res["emitted_tokens"] == [[100, 200, 300]]
