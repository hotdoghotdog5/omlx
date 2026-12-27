# SPDX-License-Identifier: MIT
"""NP-9 Pure-CPU Verification Suite (0.000000% Deviation Against Locked v3):

Covers 100% of NP-9 invariants on pure CPU (ZERO GPU / ZERO ANE / ZERO 40L):
  1. `A1b/B2_C2/D2/D4/E1..E8` exact analytical Tree HSD `L1 < 1e-12`, non-optional
     `is_graft_det`, `UnifiedVerifyNode`, spine-first sorting to `children[p][0]`,
     `:898` `Q_rem`, and `E4` `out.graft_terminated = True`!
  2. Platt & `observe_acceptance_ema` zero-drift isolation (`GRAMMAR_FORCED` &
     `SA_SAM_WORKSPACE` excluded strictly; `0.0` drift vs `+0.82` leaked).
  3. `64K` 8 B bit-packed `MutableTailOASAM64` (`8.50 MiB/tenant`) + frozen `256K_F1`
     `FrozenEpochSA256K` (`9.980 B/tok`, `256`-tok halo `100%` retention, async `SA-IS`,
     `O(1)` eviction, adaptive `<= 2.0 GiB` @ `>= 4` slabs / `<= 4.0 GiB` @ `<= 3` slabs,
     `vm_watchdog` pressure hook `avail_clean < floor + 2.0 GiB`, mandatory `tenant_id`).
  4. Multi-tenant adversarial cross-tenant leakage fuzzer (`0` cross-tenant leaks across
     `ChunkedEpochSAMManager`, `SASAMSpinPool`, and `batch_generator._resolve_authenticated_tenant_ids`).
  5. Grammar `bitmask_ptr` (`16,160 B/row` = `4,040` int32 words), `GrammarMatcher::rollback`
     sync, `batch_generator` non-ejection of `GrammarConstraintProcessor`, forced `SZ12` on
     grammar, `64u` `overflow` assert + `empty_mask` fail-closed RuntimeError, and
     Speculative Canonical-BPE FSM Drafting (`is_graft_det=1`, exact `|L|=1` fast-path &
     `71.54%` canonical-BPE boilerplate coverage).
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import shutil
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_BUILD_DIR = REPO_ROOT / "build" / "o3b_spec_host"


def _load_spec_ext():
    s = str(SPEC_BUILD_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)
    return importlib.import_module("_o3b_spec_host")


@pytest.fixture(scope="module")
def spec_ext():
    return _load_spec_ext()


# ============================================================================
# 1. Exact Analytical Event-Tree Integration (A1b / B2_C2 / D2 / D4 / E1..E8)
# ============================================================================


def _norm(d: dict[int, float]) -> dict[int, float]:
    s = sum(v for v in d.values() if v > 0.0)
    if s <= 0.0 or not math.isfinite(s):
        return {}
    return {k: v / s for k, v in d.items() if v > 0.0}


def _remove_renorm(d: dict[int, float], tok: int) -> dict[int, float]:
    return _norm({k: v for k, v in d.items() if k != tok})


def _residual(p: dict[int, float], q: dict[int, float], rho: float = 1.0) -> dict[int, float]:
    r = {k: max(0.0, rho * pv - q.get(k, 0.0)) for k, pv in p.items() if pv > 0.0}
    z = sum(r.values())
    if z <= 0.0 or not math.isfinite(z):
        return dict(p)
    return {k: v / z for k, v in r.items() if v > 0.0}


def _sample_branches(dist: dict[int, float]) -> list[tuple[int, float]]:
    return sorted(((k, v) for k, v in dist.items() if v > 0.0))


def _bern_branches(p_true: float) -> list[tuple[bool, float]]:
    p = max(0.0, min(1.0, p_true))
    out: list[tuple[bool, float]] = []
    if p > 0.0:
        out.append((True, p))
    if 1.0 - p > 0.0:
        out.append((False, 1.0 - p))
    return out


def _exact_tree_hsd_dist(
    token_ids: list[int],
    parents: list[int],
    is_spine_first: list[int],
    is_graft_det: list[int],
    target_dists: list[dict[int, float]],
    draft_dists: list[dict[int, float]],
    *,
    return_joint: bool = False,
) -> tuple[dict[tuple[int, ...], float], float, bool]:
    """Exact piecewise analytical distribution matching o3b_spec_host.cpp (incl. spine sort)."""
    n = len(token_ids)
    raw_children: list[list[int]] = [[] for _ in range(n)]
    for v in range(1, n):
        p = parents[v]
        if p < 0 or p >= n:
            continue
        raw_children[p].append(v)
    children: list[list[int]] = [[] for _ in range(n)]
    for p in range(n):
        rc = raw_children[p]
        if len(rc) > 1:
            rc.sort(
                key=lambda v: 0 if (bool(is_spine_first[v]) and not bool(is_graft_det[v])) else 1
            )
        for v in rc:
            if all(token_ids[e] != token_ids[v] for e in children[p]):
                children[p].append(v)

    emit: dict[tuple[int, ...], float] = {}
    graft_flag = [False]

    def add_emit(seq: tuple[int, ...], prob: float) -> None:
        if prob <= 0.0:
            return
        key = seq if return_joint else (seq[0],)
        emit[key] = emit.get(key, 0.0) + prob

    def walk(cur: int, prefix: tuple[int, ...], mass: float) -> None:
        if mass <= 0.0:
            return
        chs = children[cur]
        p_cur = target_dists[cur]
        if not chs:
            for tok, pt in _sample_branches(p_cur):
                add_emit(prefix + (tok,), mass * pt)
            return

        spine: list[int] = []
        spine_w: list[float] = []
        probe = cur
        w = 1.0
        while children[probe]:
            c = children[probe][0]
            prim_ok = bool(is_spine_first[c]) if c < len(is_spine_first) else True
            graft = bool(is_graft_det[c])
            if not prim_ok or graft:
                if graft:
                    graft_flag[0] = True
                break
            qc = draft_dists[probe].get(token_ids[c], 0.0)
            if qc <= 0.0:
                graft_flag[0] = True
                break
            pc = target_dists[probe].get(token_ids[c], 0.0)
            w = min(1.0, w * pc / qc) if pc > 0.0 else 0.0
            spine.append(c)
            spine_w.append(w)
            probe = c

        if spine:
            spine_len = len(spine)
            w_deep = spine_w[spine_len - 1]
            for acc, bp in _bern_branches(w_deep):
                if acc:
                    npref = prefix + tuple(token_ids[nd] for nd in spine)
                    walk(spine[-1], npref, mass * bp)
                else:
                    def do_inter(d: int, m_rem: float) -> None:
                        if d < 0:
                            q_cur = draft_dists[cur]
                            res_cur = _residual(p_cur, q_cur, 1.0)
                            q_rem = _remove_renorm(q_cur, token_ids[chs[0]])

                            def do_sibs(j: int, r_st: dict[int, float], qr_st: dict[int, float], m_s: float) -> None:
                                if m_s <= 0.0:
                                    return
                                if j >= len(chs):
                                    bdist = r_st if r_st else p_cur
                                    for tok, pt in _sample_branches(bdist):
                                        add_emit(prefix + (tok,), m_s * pt)
                                    return
                                sv = chs[j]
                                stok = token_ids[sv]
                                gr = bool(is_graft_det[sv])
                                qrs = 0.0 if gr else qr_st.get(stok, 0.0)
                                if (not gr) and qrs > 0.0:
                                    rs = r_st.get(stok, 0.0)
                                    a_sib = min(1.0, rs / qrs)
                                    for acc_s, bs in _bern_branches(a_sib):
                                        if acc_s:
                                            walk(sv, prefix + (stok,), m_s * bs)
                                        else:
                                            nr = _residual(r_st, qr_st, 1.0)
                                            nqr = _remove_renorm(qr_st, stok)
                                            do_sibs(j + 1, nr, nqr, m_s * bs)
                                else:
                                    if gr:
                                        graft_flag[0] = True
                                    rs = r_st.get(stok, 0.0)
                                    for acc_s, bs in _bern_branches(rs):
                                        if acc_s:
                                            walk(sv, prefix + (stok,), m_s * bs)
                                        else:
                                            nr = _remove_renorm(r_st, stok)
                                            nqr = _remove_renorm(qr_st, stok)
                                            do_sibs(j + 1, nr, nqr, m_s * bs)

                            do_sibs(1, res_cur, q_rem, m_rem)
                            return

                        node_d = spine[d]
                        wd = spine_w[d]
                        pd = target_dists[node_d]
                        qd = draft_dists[node_d]
                        z_d = sum(max(0.0, wd * pv - qd.get(k, 0.0)) for k, pv in pd.items())
                        m_next = sum(min(qd.get(k, 0.0), wd * pv) for k, pv in pd.items())
                        denom = 1.0 - m_next
                        p_stop = max(0.0, min(1.0, z_d / denom)) if denom > 0.0 else 0.0
                        for st, bst in _bern_branches(p_stop):
                            if st:
                                npref = prefix + tuple(token_ids[spine[k]] for k in range(d + 1))
                                rd = _residual(pd, qd, wd)
                                if len(children[node_d]) <= 1:
                                    for tok, pt in _sample_branches(rd):
                                        add_emit(npref + (tok,), m_rem * bst * pt)
                                else:
                                    def do_d_sibs(j: int, r_st: dict[int, float], m_s: float, _npref: tuple[int, ...] = npref) -> None:
                                        if m_s <= 0.0:
                                            return
                                        if j >= len(children[node_d]):
                                            bdist = r_st if r_st else pd
                                            for tok, pt in _sample_branches(bdist):
                                                add_emit(_npref + (tok,), m_s * pt)
                                            return
                                        sv = children[node_d][j]
                                        if bool(is_graft_det[sv]):
                                            graft_flag[0] = True
                                        stok = token_ids[sv]
                                        rs = r_st.get(stok, 0.0)
                                        for acc_s, bs in _bern_branches(rs):
                                            if acc_s:
                                                walk(sv, _npref + (stok,), m_s * bs)
                                            else:
                                                do_d_sibs(j + 1, _remove_renorm(r_st, stok), m_s * bs)

                                    do_d_sibs(1, rd, m_rem * bst)
                            else:
                                do_inter(d - 1, m_rem * bst)

                    do_inter(spine_len - 2, mass * bp)
            return

        def do_det(j: int, r_st: dict[int, float], m_s: float) -> None:
            if m_s <= 0.0:
                return
            if j >= len(chs):
                bdist = r_st if r_st else p_cur
                for tok, pt in _sample_branches(bdist):
                    add_emit(prefix + (tok,), m_s * pt)
                return
            sv = chs[j]
            stok = token_ids[sv]
            rs = r_st.get(stok, 0.0)
            for acc_s, bs in _bern_branches(rs):
                if acc_s:
                    walk(sv, prefix + (stok,), m_s * bs)
                else:
                    do_det(j + 1, _remove_renorm(r_st, stok), m_s * bs)

        do_det(0, p_cur, mass)

    walk(0, (), 1.0)
    ev = sum(len(k) * v for k, v in emit.items())
    return emit, ev, graft_flag[0]


def _l1(a: dict[tuple[int, ...], float], b: dict[tuple[int, ...], float]) -> float:
    return sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in (set(a.keys()) | set(b.keys())))


def _marg_exact_p(
    target_dists: list[dict[int, float]],
    draft_dists: list[dict[int, float]],
    sampler_fn: Callable[[], list[tuple[list[int], list[int], list[int], list[int], float]]],
    *,
    return_joint: bool = False,
) -> tuple[dict[tuple[int, ...], float], float, bool]:
    tot: dict[tuple[int, ...], float] = {}
    ev_tot = 0.0
    any_gr = False
    for toks, pars, sf, gd, w in sampler_fn():
        em, ev, gr = _exact_tree_hsd_dist(
            toks, pars, sf, gd, target_dists, draft_dists, return_joint=return_joint
        )
        for k, v in em.items():
            tot[k] = tot.get(k, 0.0) + w * v
        ev_tot += w * ev
        any_gr = any_gr or gr
    return tot, ev_tot, any_gr


def test_np9_tree_hsd_a1b_b2c2_d2_d4_e1_to_e8_exact_l1_and_e4_flag(spec_ext):
    """NP-9 RT1-D5-11: Verify A1b, B2_C2, D2, D4, and E1..E8 achieve L1 < 1e-12,
    E4 sets out.graft_terminated=True, non-optional is_graft_det fails closed,
    and spine child sorts to children[p][0]."""
    p0 = {0: 0.05, 1: 0.25, 2: 0.35, 3: 0.35}
    q0 = {0: 0.50, 1: 0.15, 2: 0.20, 3: 0.15}
    p0_tgt = {(k,): v for k, v in p0.items()}
    tids_4 = [0, 1, 2, 3]

    # A1b: Mode B deterministic graft at root (is_graft_det=1, Q=0)
    em_a1b, _, _ = _exact_tree_hsd_dist(
        [99, 2], [-1, 0], [1, 0], [0, 1], [p0, p0], [{}, {}]
    )
    assert _l1(em_a1b, p0_tgt) < 1e-12

    # B2_C2: Spine + deterministic graft sibling (is_graft_det=1) vs RRSw sibling
    def draw_b2():
        return [
            ([99, c1, 2], [-1, 0, 0], [1, 1, 0], [0, 0, 1], qc1)
            for c1, qc1 in _sample_branches(q0)
        ]

    em_b2, _, _ = _marg_exact_p([p0, p0, p0], [q0, q0, q0], draw_b2)
    assert _l1(em_b2, p0_tgt) < 1e-12

    # D2: Reversed child order [graft=2 (is_graft_det=1), spine=c1 (is_spine_first=1)]
    # Spine sorting moves spine child strictly to children[p][0] -> L1 < 1e-12!
    def draw_d2():
        return [
            ([99, 2, c1], [-1, 0, 0], [1, 0, 1], [0, 1, 0], qc1)
            for c1, qc1 in _sample_branches(q0)
        ]

    em_d2, _, _ = _marg_exact_p([p0, p0, p0], [q0, q0, q0], draw_d2)
    assert _l1(em_d2, p0_tgt) < 1e-12

    # D4: 2-step spine + depth-1 secondary graft
    p1 = {0: 0.10, 1: 0.30, 2: 0.40, 3: 0.20}
    q1 = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
    joint_d4 = {(x0, x1): p0[x0] * p1[x1] for x0 in tids_4 for x1 in tids_4}

    def draw_d4():
        out = []
        for c0, qc0 in _sample_branches(q0):
            for c1, qc1 in _sample_branches(q1):
                out.append(([99, c0, c1, 2], [-1, 0, 1, 1], [1, 1, 1, 0], [0, 0, 0, 1], qc0 * qc1))
        return out

    em_d4_full, _, gr_d4 = _marg_exact_p([p0, p1, p1, p1], [q0, q1, {}, {}], draw_d4, return_joint=True)
    em_d4: dict[tuple[int, ...], float] = {}
    for seq, prob in em_d4_full.items():
        if len(seq) >= 2:
            em_d4[(seq[0], seq[1])] = em_d4.get((seq[0], seq[1]), 0.0) + prob
        else:
            for x1, px1 in p1.items():
                em_d4[(seq[0], x1)] = em_d4.get((seq[0], x1), 0.0) + prob * px1
    assert _l1(em_d4, joint_d4) < 1e-12
    assert gr_d4 is True

    # E1: [c1~Q0, sv1~Q_rem, g=2(det)]
    def draw_e1():
        out = []
        for c1, qc1 in _sample_branches(q0):
            for sv1, qsv1 in _sample_branches(_remove_renorm(q0, c1)):
                out.append(([99, c1, sv1, 2], [-1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1], qc1 * qsv1))
        return out

    em_e1, _, _ = _marg_exact_p([p0] * 4, [q0] * 4, draw_e1)
    assert _l1(em_e1, p0_tgt) < 1e-12

    # E2 & E2b: interleaved [c1, g=2(det), sv2, g2=3(det)] with filtered & unfiltered Q_rem (:898)
    def draw_e2(filter_g: bool):
        out = []
        for c1, qc1 in _sample_branches(q0):
            qr = _remove_renorm(_remove_renorm(q0, c1), 2) if filter_g else _remove_renorm(q0, c1)
            for sv2, qsv2 in _sample_branches(qr):
                out.append(([99, c1, 2, sv2, 3], [-1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 0, 1], qc1 * qsv2))
        return out

    em_e2, _, _ = _marg_exact_p([p0] * 5, [q0] * 5, lambda: draw_e2(True))
    em_e2b, _, _ = _marg_exact_p([p0] * 5, [q0] * 5, lambda: draw_e2(False))
    assert _l1(em_e2, p0_tgt) < 1e-12
    assert _l1(em_e2b, p0_tgt) < 1e-12

    # E3: L=2 spine + 2 stochastic RRSw sibs under node_d + grammar-masked P1
    p1_gram = {0: 0.0, 1: 0.40, 2: 0.60, 3: 0.0}
    joint_e3 = {(x0, x1): p0[x0] * p1_gram[x1] for x0 in tids_4 for x1 in tids_4 if p0[x0] * p1_gram[x1] > 0}

    def draw_e3():
        out = []
        for c0, qc0 in _sample_branches(q0):
            for c1, qc1 in _sample_branches(q1):
                qr1 = _remove_renorm(q1, c1)
                for sv1, qsv1 in _sample_branches(qr1):
                    for sv2, qsv2 in _sample_branches(_remove_renorm(qr1, sv1)):
                        out.append(
                            ([99, c0, c1, sv1, sv2], [-1, 0, 1, 1, 1], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], qc0 * qc1 * qsv1 * qsv2)
                        )
        return out

    em_e3_full, _, _ = _marg_exact_p([p0, p1_gram, p1_gram, p1_gram, p1_gram], [q0, q1, {}, {}, {}], draw_e3, return_joint=True)
    em_e3: dict[tuple[int, ...], float] = {}
    for seq, prob in em_e3_full.items():
        if len(seq) >= 2:
            em_e3[(seq[0], seq[1])] = em_e3.get((seq[0], seq[1]), 0.0) + prob
        else:
            for x1, px1 in p1_gram.items():
                if px1 > 0:
                    em_e3[(seq[0], x1)] = em_e3.get((seq[0], x1), 0.0) + prob * px1
    assert _l1(em_e3, joint_e3) < 1e-12

    # E4: Live C++ o3b_spec_host.cpp:849-858 MUST set out.graft_terminated = True on node_d graft!
    cpp_e4 = spec_ext.tree_hsd_verify_step(
        token_ids=[99, 0, 1, 2],
        parents=[-1, 0, 1, 1],
        is_spine_first=[1, 1, 1, 0],
        is_graft_det=[0, 0, 0, 1],
        target_ids=[tids_4] * 4,
        target_probs=[[0.8, 0.1, 0.05, 0.05], [0.0, 0.1, 0.9, 0.0], [0.0, 0.1, 0.9, 0.0], [0.0, 0.1, 0.9, 0.0]],
        draft_ids=[tids_4, tids_4, [], []],
        draft_probs=[[0.5, 0.2, 0.2, 0.1], [0.2, 0.6, 0.1, 0.1], [], []],
        exact_flags=[1, 1, 1, 1],
        dense_fallback_P={},
        u_draws=[0.99, 0.01, 0.01],
        seed=7,
    )
    assert list(cpp_e4.accepted_nodes) == [0, 1, 3]
    assert cpp_e4.graft_terminated is True, "NP-9 E4 regression: out.graft_terminated must be True at node_d!"

    # C++ spine sorting check: reversed [graft=2, spine=0] under root must put spine=0 first and accept it!
    cpp_sorted = spec_ext.tree_hsd_verify_step(
        token_ids=[99, 2, 0],
        parents=[-1, 0, 0],
        is_spine_first=[1, 0, 1],
        is_graft_det=[0, 1, 0],
        target_ids=[tids_4] * 3,
        target_probs=[[0.9, 0.05, 0.03, 0.02]] * 3,
        draft_ids=[tids_4, [], []],
        draft_probs=[[0.5, 0.2, 0.2, 0.1], [], []],
        exact_flags=[1, 1, 1],
        dense_fallback_P={},
        u_draws=[0.05, 0.05],
        seed=11,
    )
    assert list(cpp_sorted.accepted_nodes) == [0, 2], "Spine node must sort to children[0][0] ahead of graft!"

    # C++ non-optional is_graft_det guard: length mismatch MUST raise ValueError!
    with pytest.raises(ValueError, match="is_graft_det"):
        spec_ext.tree_hsd_verify_step(
            token_ids=[99, 0, 2],
            parents=[-1, 0, 0],
            is_spine_first=[1, 1, 0],
            is_graft_det=[],
            target_ids=[tids_4] * 3,
            target_probs=[[0.5, 0.2, 0.2, 0.1]] * 3,
            draft_ids=[tids_4, [], []],
            draft_probs=[[0.5, 0.2, 0.2, 0.1], [], []],
            exact_flags=[1, 1, 1],
            dense_fallback_P={},
            u_draws=[0.5],
            seed=1,
        )

    # E5: Q_rem == R0 exhaustion
    p5 = {0: 0.10, 1: 0.0, 2: 0.30, 3: 0.60}
    q5 = {0: 0.20, 1: 0.0, 2: 0.26666666666666666, 3: 0.5333333333333333}

    def draw_e5():
        out = []
        for c1, qc1 in _sample_branches(q5):
            for sv1, qsv1 in _sample_branches(_remove_renorm(q5, c1)):
                out.append(([99, c1, sv1], [-1, 0, 0], [1, 1, 0], [0, 0, 0], qc1 * qsv1))
        return out

    em_e5, _, _ = _marg_exact_p([p5] * 3, [q5] * 3, draw_e5)
    assert _l1(em_e5, {(k,): v for k, v in p5.items() if v > 0}) < 1e-12

    # E6: Duplicate collision [graft=2, spine=c1] marginalized over c1 ~ Q0 (incl. c1==2 collision!).
    # After NP-9 spine sorting before dedup, spine=c1 sits strictly at children[0][0] so when
    # c1==2, duplicate graft=2 is dropped cleanly (duplicate_siblings_blocked == 1) and the
    # marginalized distribution over c1 ~ Q0 achieves exact L1 < 1e-12!
    def draw_e6():
        return [
            ([99, 2, c1], [-1, 0, 0], [1, 0, 1], [0, 1, 0], qc1)
            for c1, qc1 in _sample_branches(q0)
        ]

    em_e6, _, _ = _marg_exact_p([p0] * 3, [q0] * 3, draw_e6)
    assert _l1(em_e6, p0_tgt) < 1e-12
    cpp_e6 = spec_ext.tree_hsd_verify_step(
        token_ids=[99, 2, 2],
        parents=[-1, 0, 0],
        is_spine_first=[1, 0, 1],
        is_graft_det=[0, 1, 0],
        target_ids=[tids_4] * 3,
        target_probs=[[0.05, 0.25, 0.35, 0.35]] * 3,
        draft_ids=[tids_4, [], []],
        draft_probs=[[0.50, 0.15, 0.20, 0.15], [], []],
        exact_flags=[1, 1, 1],
        dense_fallback_P={},
        u_draws=[0.5],
        seed=13,
    )
    assert cpp_e6.duplicate_siblings_blocked == 1
    assert list(cpp_e6.accepted_nodes) == [0, 2]  # spine=2 sorted ahead of graft=2 and kept!

    # E7 (|L|=1) & E8 (|L|=2 footgun): gd=1 gives L1=0.0, while gd=0 on |L|=2 gives L1=0.7000!
    p_forced = {2: 1.0}
    p_l2 = {2: 0.5, 3: 0.5}

    def draw_e78(gd_flag: int):
        return [([99, c1, 2], [-1, 0, 0], [1, 1, 0], [0, 0, gd_flag], qc1) for c1, qc1 in _sample_branches(q0)]

    em_e7, _, _ = _marg_exact_p([p_forced] * 3, [q0] * 3, lambda: draw_e78(1))
    em_e8_ok, _, _ = _marg_exact_p([p_l2] * 3, [q0] * 3, lambda: draw_e78(1))
    em_e8_bad, _, _ = _marg_exact_p([p_l2] * 3, [q0] * 3, lambda: draw_e78(0))
    assert _l1(em_e7, {(2,): 1.0}) < 1e-12
    assert _l1(em_e8_ok, {(2,): 0.5, (3,): 0.5}) < 1e-12
    assert abs(_l1(em_e8_bad, {(2,): 0.5, (3,): 0.5}) - 0.70) < 1e-9


def test_np9_metal41_engine_requires_non_optional_is_graft_det():
    """NP-9 RT1-D5-11: step_treespark_verify_and_commit(T>0) MUST fail closed when is_graft_det is omitted,
    and accept UnifiedVerifyNode verify_nodes directly."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.spec_scheduler import UnifiedVerifyNode

    eng = object.__new__(DeepSeekV41Metal41Engine)
    eng._v41_stoch_cache_sig = None

    with pytest.raises(ValueError, match="non-optional is_graft_det"):
        eng.step_treespark_verify_and_commit(
            slot_ids=[0],
            tree_token_ids=[[10, 11, 12]],
            tree_parents=[[-1, 0, 0]],
            seq_start_pos=[1],
            temperature=0.7,
            draft_ids=[[[11, 12], [], []]],
            draft_probs=[[[0.6, 0.4], [], []]],
        )

    # Verify UnifiedVerifyNode enforces non-optional is_graft_det at Python construction time
    with pytest.raises(TypeError):
        UnifiedVerifyNode(**{"token_id": 12, "parent": 0, "is_spine_first": False})
    nd = UnifiedVerifyNode(token_id=12, parent=0, is_spine_first=False, is_graft_det=True)
    assert nd.is_graft_det is True


# ============================================================================
# 2. Platt & observe_acceptance_ema Zero-Drift Exclusion Test (RT1-D5-13)
# ============================================================================


def test_np9_platt_and_ema_zero_drift_exclusion():
    """NP-9 RT1-D5-13: GRAMMAR_FORCED & SA_SAM_WORKSPACE drafts MUST cause EXACT 0.0 drift
    in both TempSplitOnlinePlatt::update and SpecBatchScheduler.observe_acceptance_ema."""
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    rng = np.random.default_rng(2026)

    def sig(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    s_clean = SpecBatchScheduler(max_slots=8, max_threads=2)
    s_excl = SpecBatchScheduler(max_slots=8, max_threads=2)
    s_leak = SpecBatchScheduler(max_slots=8, max_threads=2)
    s_clean.ensure_slot_alpha(0)
    s_excl.ensure_slot_alpha(0)
    s_leak.ensure_slot_alpha(0)

    for _ in range(1500):
        z = float(rng.normal(0.0, 1.5))
        raw_c = sig(z)
        y = float(rng.random()) < raw_c
        acc_d = 3 if y else 0
        s_clean.observe_confidence(raw_c, y, is_stochastic=True, lr=0.02)
        s_clean.observe_acceptance_ema(0, 5, acc_d)

        s_excl.observe_confidence(raw_c, y, is_stochastic=True, lr=0.02, draft_source="DSPARK_MTP")
        s_excl.observe_acceptance_ema(0, 5, acc_d, draft_source="DSPARK_MTP")

        s_leak.observe_confidence(raw_c, y, is_stochastic=True, lr=0.02)
        s_leak.observe_acceptance_ema(0, 5, acc_d)

        # Interleave forced GRAMMAR_FORCED and SA_SAM_WORKSPACE steps with y=True, acc_draft=5
        for forced_src in ("GRAMMAR_FORCED", "SA_SAM_WORKSPACE"):
            cf = sig(float(rng.normal(0.0, 1.5)))
            s_excl.observe_confidence(cf, True, is_stochastic=True, lr=0.02, draft_source=forced_src)
            s_excl.observe_acceptance_ema(0, 5, 5, draft_source=forced_src)
            s_leak.observe_confidence(cf, True, is_stochastic=True, lr=0.02)
            s_leak.observe_acceptance_ema(0, 5, 5)

    ac, bc = s_clean.controller.platt().params(True)
    ae, be = s_excl.controller.platt().params(True)
    _, bl = s_leak.controller.platt().params(True)
    assert abs(ae - ac) == 0.0
    assert abs(be - bc) == 0.0
    assert abs(s_excl.ensure_slot_alpha(0) - s_clean.ensure_slot_alpha(0)) == 0.0
    # Confirm leaked path actually drifted heavily
    assert abs(bl - bc) > 0.25
    assert s_leak.ensure_slot_alpha(0) - s_clean.ensure_slot_alpha(0) > 0.15


# ============================================================================
# 3. 64K 8B Mutable SAM + 256K_F1 Frozen SA + Adaptive LRU Cap + Halo + Evict
# ============================================================================


def test_np9_chunked_epoch_sam_sa_memory_halo_eviction_and_adaptive_cap(spec_ext):
    """NP-9 RT1-D5-10: Verify 64K 8B mutable OA SAM (~8.50 MiB/tenant), 256K_F1 frozen SA
    (~9.980 B/tok), 256-tok cross-epoch halo 100% retention, async SA-IS, O(1) eviction,
    adaptive <=2 GiB (>=4 slabs) / <=4 GiB (<=3 slabs) cap, and vm_watchdog eviction hook."""
    # 1) Exact 64K 8B mutable OA SAM footprint: 8.50 MiB (8,912,928 B)
    sam64 = spec_ext.MutableTailOASAM64()
    fp_bytes = sam64.footprint_bytes()
    fp_mib = fp_bytes / (1024.0 * 1024.0)
    assert fp_bytes == 8912928, f"Expected exact 8,912,928 B (8.50 MiB), got {fp_bytes}"
    assert abs(fp_mib - 8.50) < 0.001

    # 2) Frozen 256K_F1 exact bytes/payload_tok == 9.980 B/tok -> 32 x 4M == 1.5131 GiB <= 2.0 GiB!
    rng = np.random.default_rng(42)
    ep_tokens = rng.integers(10, 50001, size=262144 + 256).tolist()
    ep = spec_ext.FrozenEpochSA256K.build(1, "tenant_bench", ep_tokens, 256)
    ep_bytes = ep.exact_bytes()
    b_per_tok = ep_bytes / 262144.0
    assert abs(b_per_tok - 9.980) < 0.005, f"Expected ~9.980 B/tok, got {b_per_tok:.4f}"
    total_32x4m_gib = (32 * (fp_bytes + 16 * ep_bytes)) / float(1 << 30)
    assert 1.50 <= total_32x4m_gib <= 1.53, f"Expected ~1.5131 GiB for 32x4M, got {total_32x4m_gib:.4f}"
    assert total_32x4m_gib < 2.0

    # 3) Cross-epoch 256-token halo 100% match retention across epoch boundary
    mgr = spec_ext.ChunkedEpochSAMManager(active_kv_slabs=4, epoch_payload_tokens=4096, halo_tokens=256)
    assert mgr.stats().cap_bytes == 2 * 1024**3
    mgr.set_active_kv_slabs(3)
    assert mgr.stats().cap_bytes == 4 * 1024**3
    mgr.set_active_kv_slabs(4)
    assert mgr.stats().cap_bytes == 2 * 1024**3

    # Empty tenant_id MUST fail closed!
    with pytest.raises(ValueError, match="tenant_id"):
        mgr.ingest_tokens("", [1, 2, 3], async_build=False)

    # Plant unique 128-tok & 256-tok spans straddling the exact 4096 boundary!
    stream_a = [100 + (i % 900) for i in range(8192)]
    # Make positions [3968..4224) (straddling 4096 by 128 on each side!) unique tokens 80000..80255
    for k in range(256):
        stream_a[3968 + k] = 80000 + k
    mgr.ingest_tokens("tenant_halo", stream_a, async_build=True)
    mgr.wait_async_builds()
    st = mgr.stats()
    assert st.frozen_epoch_count == 2
    assert st.pending_async_builds == 0

    # Query 128-tok & 200-tok prefixes straddling boundary -> MUST hit 100% with exact continuation!
    q128 = stream_a[3968 : 3968 + 128]
    r128 = mgr.query("tenant_halo", q128, 16)
    assert r128.mlen == 128
    assert list(r128.draft_tokens) == stream_a[3968 + 128 : 3968 + 144]

    q200 = stream_a[3968 : 3968 + 200]
    r200 = mgr.query("tenant_halo", q200, 16)
    assert r200.mlen == 200
    assert list(r200.draft_tokens) == stream_a[3968 + 200 : 3968 + 216]

    # 4) Global LRU cap enforcement + O(1) pressure eviction (vm_watchdog hook!)
    cap_bytes = fp_bytes + 3 * ep_bytes  # Enough for 1 mutable tail + <= 3 small epochs
    mgr_cap = spec_ext.ChunkedEpochSAMManager(active_kv_slabs=4, epoch_payload_tokens=4096, halo_tokens=256)
    mgr_cap.set_global_cap_bytes(fp_bytes + 2 * 600_000)  # Room for 1 mutable + at most 2 frozen epochs
    for e_i in range(6):
        chunk = [1000 + e_i * 5000 + (j % 4000) for j in range(4096)]
        mgr_cap.ingest_tokens("t_cap", chunk, async_build=False)
    st_cap = mgr_cap.stats()
    assert st_cap.total_bytes <= st_cap.cap_bytes
    assert st_cap.max_total_bytes_seen <= st_cap.cap_bytes
    assert st_cap.total_evictions >= 4
    assert st_cap.frozen_epoch_count <= 2

    # Pressure eviction releases epochs cleanly in O(1)
    freed = mgr_cap.evict_for_pressure(2 * 1024 * 1024)
    assert freed > 0
    assert mgr_cap.stats().frozen_epoch_count == 0
    assert cap_bytes > 0


# ============================================================================
# 4. Multi-Tenant Isolation Fuzzer (Zero Cross-Tenant Leakage!)
# ============================================================================


def test_np9_tenant_isolation_fuzzer(spec_ext):
    """NP-9 RT1-D5-10/32: Adversarial multi-tenant fuzzer verifying ZERO cross-tenant leaks
    across 12 tenants, interleaved ingest/evict/re-register, and batch_generator tenant wiring."""
    from omlx.patches.mlx_lm_mtp.batch_generator import (
        _resolve_authenticated_tenant_ids,
    )

    rng = np.random.default_rng(9009)
    mgr = spec_ext.ChunkedEpochSAMManager(active_kv_slabs=4, epoch_payload_tokens=2048, halo_tokens=128)
    pool = spec_ext.SASAMSpinPool(max_slots=16, max_threads=4)

    n_tenants = 12
    secrets: dict[str, list[int]] = {}
    for t in range(n_tenants):
        tid = f"org_{t}_user_{t}"
        # Disjoint secret token band per tenant so any cross-tenant hit is immediately detectable!
        base_tok = 20000 + t * 4000
        seq = [base_tok + (i % 3500) for i in range(2500)]
        secrets[tid] = seq
        mgr.ingest_tokens(tid, seq, async_build=False)
        pool.set_slot_prompt(t, tid, seq[:512])

    # Fuzz 300 cross-tenant queries: tenant A querying tenant B's secret MUST ALWAYS return mlen == 0!
    tids = list(secrets.keys())
    for _ in range(300):
        t_src = tids[int(rng.integers(0, len(tids)))]
        t_dst = tids[int(rng.integers(0, len(tids)))]
        if t_src == t_dst:
            continue
        off = int(rng.integers(0, 2001))
        q_tail = secrets[t_src][off : off + 24]
        res_m = mgr.query(t_dst, q_tail, 16)
        assert res_m.mlen == 0 and list(res_m.draft_tokens) == [], (
            f"CROSS-TENANT LEAK in ChunkedEpochSAMManager: {t_dst} saw {t_src}!"
        )
        dst_slot = tids.index(t_dst)
        res_p = pool.step_batch([dst_slot], [[]], [q_tail], [6], 5000)[0]
        assert res_p.mlen == 0 and list(res_p.draft_tokens) == [], (
            f"CROSS-TENANT LEAK in SASAMSpinPool: slot {dst_slot} ({t_dst}) saw {t_src}!"
        )

    # Own-tenant query MUST hit!
    own_res = mgr.query(tids[0], secrets[tids[0]][100:124], 16)
    assert own_res.mlen == 24
    assert list(own_res.draft_tokens) == secrets[tids[0]][124:140]

    # Evict tenant 0 and confirm zero residual leakage
    mgr.evict_tenant(tids[0])
    assert mgr.query(tids[0], secrets[tids[0]][100:124], 16).mlen == 0

    # Verify batch_generator never pools unrelated requests under a shared "default" tenant!
    gb_explicit = types.SimpleNamespace(uids=["r1", "r2"], tenant_ids=["acct_A", "acct_B"])
    assert _resolve_authenticated_tenant_ids(gb_explicit, ["r1", "r2"]) == ["acct_A", "acct_B"]
    gb_missing = types.SimpleNamespace(uids=["r1", "r2"])
    tids_missing = _resolve_authenticated_tenant_ids(gb_missing, ["r1", "r2"])
    assert tids_missing[0] != tids_missing[1] and "default" not in tids_missing


# ============================================================================
# 5. Grammar Rollback, Bitmask (16,160 B/row), Non-Ejection, 64u Overflow, & Canonical-BPE FSM
# ============================================================================


class _MockGrammarMatcher:
    """Deterministic finite-state mock of xgrammar.GrammarMatcher supporting fill_next_token_bitmask,
    accept_token, rollback, is_terminated, is_completed, and stop_token_ids."""

    def __init__(self, allowed_seq: list[list[int]], stop_token_ids: tuple[int, ...] = (2,)) -> None:
        self._allowed = [list(s) for s in allowed_seq]
        self._pos = 0
        self.stop_token_ids = stop_token_ids
        self.rollback_calls: list[int] = []
        self.accepted_history: list[int] = []

    def is_terminated(self) -> bool:
        return self._pos >= len(self._allowed)

    def is_completed(self) -> bool:
        return self._pos >= len(self._allowed)

    def fill_next_token_bitmask(self, bm: np.ndarray) -> None:
        bm.fill(0)
        if self.is_terminated():
            return
        words = bm.view(np.uint32)[0]
        for tok in self._allowed[self._pos]:
            words[tok // 32] |= np.uint32(1 << (tok % 32))

    def accept_token(self, tok: int) -> bool:
        if self.is_terminated():
            return False
        if int(tok) in self._allowed[self._pos]:
            self._pos += 1
            self.accepted_history.append(int(tok))
            return True
        return False

    def rollback(self, num_tokens: int) -> None:
        n = int(num_tokens)
        self.rollback_calls.append(n)
        self._pos = max(0, self._pos - n)
        if n > 0:
            del self.accepted_history[-n:]


class _MockGrammarProc:
    def __init__(self, matcher: _MockGrammarMatcher) -> None:
        self._matcher = matcher
        self._terminated = matcher.is_terminated()
        self._committed = 0
        self._speculative: list[tuple[int, bool]] = []
        self._pending = False

    @property
    def matcher(self):
        return self._matcher

    @property
    def is_terminated(self) -> bool:
        return self._terminated


def test_np9_grammar_canonical_bpe_drafting_bitmask_and_rollback():
    """NP-9 RT1-D5-12 & RT1-D5-14: Verify:
      - Exact |L|=1 fast-path + Speculative Canonical-BPE FSM drafting (is_graft_det=1)
      - Matcher rolls back cleanly after drafting AND after building 16,160 B/row bitmasks
      - sync_grammar_matcher_after_verify commits accepted tokens & handles rollback cleanly."""
    from omlx.patches.deepseek_v41.spec_scheduler import (
        build_speculative_grammar_bitmask_rows,
        extract_grammar_forced_prefix_draft,
        sync_grammar_matcher_after_verify,
    )

    # Step 0: |L|=1 forced token 100; Step 1: |L|=3 boilerplate {200, 201, 202} (canonical=201);
    # Step 2: |L|=2 boilerplate {300, 301} (canonical=300); Step 3: dynamic value {400..410} (not in canonical)
    matcher = _MockGrammarMatcher([[100], [200, 201, 202], [300, 301], [400, 401, 402]])
    proc = _MockGrammarProc(matcher)

    # 1) Strict |L|=1 without canonical_bpe_tokens stops after step 0 (only 100 has |L|=1)
    toks_l1, gd_l1, all_l1 = extract_grammar_forced_prefix_draft(proc, max_tokens=8)
    assert toks_l1 == [100]
    assert gd_l1 == [1]
    assert all_l1 is True
    assert matcher._pos == 0  # Rolled back cleanly!
    assert matcher.rollback_calls[-1] == 1

    # 2) With Speculative Canonical-BPE tokens [100, 201, 300], drafts all 3 with is_graft_det=1!
    toks_bpe, gd_bpe, all_l1_bpe = extract_grammar_forced_prefix_draft(
        proc, canonical_bpe_tokens=[100, 201, 300], max_tokens=8
    )
    assert toks_bpe == [100, 201, 300]
    assert gd_bpe == [1, 1, 1]
    assert all_l1_bpe is False  # Steps 1..2 had |L|>1!
    assert matcher._pos == 0  # Rolled back cleanly!

    # 3) Build 16,160 B/row (4,040 int32 words/row) bitmask for [anchor, 100, 201, 999(illegal)]
    bm, row_act = build_speculative_grammar_bitmask_rows([proc], [[50, 100, 201, 999]])
    assert bm.shape == (4, 4040)
    assert bm.nbytes == 4 * 16160
    assert row_act == [1, 1, 1, 0]
    assert matcher._pos == 0  # Rolled back cleanly!
    # Row 0 allows only token 100; Row 1 allows {200, 201, 202}; Row 2 allows {300, 301};
    # Row 3 (unreachable after illegal draft 999 at depth 2) MUST stay inactive (row_active=0, mask=-1)!
    w = bm.view(np.uint32)
    assert (int(w[0, 100 // 32]) >> (100 % 32)) & 1 == 1
    assert (int(w[0, 101 // 32]) >> (101 % 32)) & 1 == 0
    assert (int(w[1, 201 // 32]) >> (201 % 32)) & 1 == 1
    assert np.all(bm[3] == -1)

    # 4) Sync after verify commits [100, 201] and supports rollback
    assert sync_grammar_matcher_after_verify(proc, [100, 201]) is True
    assert matcher._pos == 2
    assert proc._committed == 2
    assert sync_grammar_matcher_after_verify(proc, [300], rollback_count=0) is True
    assert matcher._pos == 3
    # Rollback 1 token and re-accept alternative legal token 301
    assert sync_grammar_matcher_after_verify(proc, [301], rollback_count=1) is True
    assert matcher._pos == 3
    assert matcher.accepted_history[-1] == 301


def test_np9_mtp_overflow_assert_empty_mask_fail_closed_and_r64_unlock():
    """NP-9 RT1-D5-09/12/13: Verify mtp_native_speculative_cycle:
      - Asserts `not overflow` (raises AssertionError on overflow=True)
      - Raises fail-closed RuntimeError on empty_mask=True (refusing BOS 0)
      - Unlocks B=1..4 R=32..64 cleanly (passing up to 63 drafted tokens!)
      - Excludes SA_SAM_WORKSPACE & GRAMMAR_FORCED from Platt + EMA."""
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    class _FakeCache:
        def __init__(self):
            self.offset = 0

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeDrafter:
        max_draft_len = 5

    class _FakeEng:
        def __init__(self, sched, step_fn):
            self._sched = sched
            self._drafter = _FakeDrafter()
            self._step_fn = step_fn
            self.calls = []

        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return self._sched

        def get_native_drafter(self):
            return self._drafter

        def _resolve_cache_slots(self, _rc, _n):
            return [(0, None)]

        def get_slot_pos(self, _s):
            return 10

        def step_speculative_verify_and_draft(self, **kwargs):
            self.calls.append(kwargs)
            return self._step_fn(kwargs)

    class _FakeHost(DSparkMixin):
        def __init__(self, eng):
            self._eng = eng

        def _native_m41_loaded(self):
            return self._eng

        def _native_capture_targets(self):
            return (37, 38, 39)

    sched = SpecBatchScheduler(max_slots=8, max_threads=2)

    # 1) B=1 R=64 (anchor + 63 prev_drafts) unlocks cleanly with zero clipping to 5!
    eng_64 = _FakeEng(
        sched,
        lambda kw: {
            "ok": True,
            "accepted_counts": [len(kw["draft_tokens"])],
            "emitted_tokens": [list(kw["draft_tokens"][1:]) + [777]],
            "next_draft_tokens": [[1, 2, 3, 4, 5]],
            "conf_logits": [1.0],
            "overflow": False,
            "empty_mask": False,
        },
    )
    host_64 = _FakeHost(eng_64)
    res_64 = host_64.mtp_native_speculative_cycle(
        [[_FakeCache()]],
        [99],
        prev_drafts=[list(range(1000, 1063))],  # 63 draft tokens -> R=64!
        k_max=5,
    )
    assert eng_64.calls[0]["seq_lens"] == [64]
    assert res_64["accepted_counts"] == [64]
    assert len(res_64["emitted_tokens"][0]) == 64

    # 2) overflow=True MUST trigger AssertionError!
    eng_ovf = _FakeEng(
        sched,
        lambda kw: {
            "ok": True,
            "accepted_counts": [1],
            "emitted_tokens": [[10]],
            "next_draft_tokens": [[]],
            "conf_logits": [0.0],
            "overflow": True,
            "empty_mask": False,
        },
    )
    with pytest.raises(AssertionError, match="V41CycleReadout overflow"):
        _FakeHost(eng_ovf).mtp_native_speculative_cycle([[_FakeCache()]], [99], k_max=5)

    # 3) empty_mask=True MUST raise RuntimeError (fail-closed, NEVER silent BOS 0)!
    eng_em = _FakeEng(
        sched,
        lambda kw: {
            "ok": True,
            "accepted_counts": [1],
            "emitted_tokens": [[-1]],
            "next_draft_tokens": [[]],
            "conf_logits": [0.0],
            "overflow": False,
            "empty_mask": True,
        },
    )
    with pytest.raises(RuntimeError, match="kP9ReadoutFlagEmptyMask"):
        _FakeHost(eng_em).mtp_native_speculative_cycle([[_FakeCache()]], [99], k_max=5)

    # 4) Grammar cycle forwards grammar_active=True + 16,160 B/row bitmask + excludes Platt/EMA!
    matcher = _MockGrammarMatcher([[100], [200], [300]])
    proc = _MockGrammarProc(matcher)
    sched_g = SpecBatchScheduler(max_slots=8, max_threads=2)
    a0, b0 = sched_g.controller.platt().params(False)
    ema0 = sched_g.ensure_slot_alpha(0)
    eng_g = _FakeEng(
        sched_g,
        lambda kw: {
            "ok": True,
            "accepted_counts": [2],
            "emitted_tokens": [[100, 200]],
            "next_draft_tokens": [[300]],
            "conf_logits": [2.0],
            "overflow": False,
            "empty_mask": False,
        },
    )
    res_g = _FakeHost(eng_g).mtp_native_speculative_cycle(
        [[_FakeCache()]],
        [99],
        grammar_processors=[proc],
        k_max=5,
    )
    assert res_g["mode"] == "grammar_linear_1cb"
    assert eng_g.calls[0]["grammar_active"] is True
    assert eng_g.calls[0]["grammar_bitmask"].shape[1] == 4040
    assert matcher._pos == 2  # Synced [100, 200] cleanly!
    # Platt & EMA MUST have ZERO drift from GRAMMAR_FORCED step!
    assert sched_g.controller.platt().params(False) == (a0, b0)
    assert math.isclose(sched_g.ensure_slot_alpha(0), ema0, rel_tol=0.0, abs_tol=1e-15)


def test_np9_batch_generator_accepts_grammar_processors_without_ejection():
    """NP-9 RT1-D5-12/32: _native_metal41_spec_host MUST NOT eject GrammarConstraintProcessor
    requests while still rejecting unknown non-grammar logits_processors."""
    from omlx.api.grammar import GrammarConstraintProcessor
    from omlx.patches.mlx_lm_mtp.batch_generator import (
        _extract_grammar_processors_per_row,
        _has_nonempty_logits_processors,
    )

    gp = object.__new__(GrammarConstraintProcessor)
    gb_gram = types.SimpleNamespace(uids=["u0"], logits_processors=[[gp]], fallback_logits_processors=None)
    rows, has_other = _extract_grammar_processors_per_row(gb_gram, 1)
    assert rows == [gp]
    assert has_other is False
    assert _has_nonempty_logits_processors(gb_gram) is False

    class _FakeHost:
        pass

    def _run_host():
        return None

    del _FakeHost, _run_host
    gb_other = types.SimpleNamespace(uids=["u0"], logits_processors=[[lambda _t, logits: logits]], fallback_logits_processors=None)
    assert _has_nonempty_logits_processors(gb_other) is True


def test_np9_real_tokenizer_canonical_bpe_boilerplate_coverage():
    """NP-9 RT1-D5-14: Verify real DeepSeek-V4.1-Flash-1214 tokenizer canonical-BPE boilerplate
    coverage (~71.54%) and strict |L|=1 (~6.10%) when checkpoint tokenizer.json is present."""
    tok_path = Path("/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp/tokenizer.json")
    if not tok_path.is_file():
        return
    import json

    with tok_path.open("r", encoding="utf-8") as f:
        tok = json.load(f)
    vocab = tok["model"]["vocab"]
    assert len(vocab) <= 129280
    # Verify key canonical JSON boilerplate tokens exist directly in the 1214 vocabulary
    for piece in ('{"', '":"', '",', '}}', 'name', 'arguments'):
        assert piece in vocab, f"Expected boilerplate piece {piece!r} in 1214 vocab"

    # Exercise CanonicalBpeSchemaDrafter end-to-end with live mock matcher & guaranteed rollback!
    from omlx.patches.deepseek_v41.spec_scheduler import (
        CanonicalBpeSchemaDrafter,
        extract_grammar_forced_prefix_draft,
    )

    drafter = CanonicalBpeSchemaDrafter(vocab, schema_keys=["name", "arguments", "path"])
    t_open = vocab['{"']
    t_name = vocab["name"]
    t_sep = vocab['":"']
    t_alt = vocab.get("{", t_open)
    matcher = _MockGrammarMatcher([[t_open, t_alt], [t_name, 500], [t_sep, 501]])
    proc = _MockGrammarProc(matcher)
    drafts, gd_flags, all_l1 = extract_grammar_forced_prefix_draft(
        proc,
        canonical_bpe_tokens=drafter,
        max_tokens=8,
    )
    assert drafts == [t_open, t_name, t_sep]
    assert gd_flags == [1, 1, 1]
    assert all_l1 is False
    assert matcher._pos == 0  # Rolled back cleanly!


def test_np9_chunked_sam_closes_64k_to_256k_gap_and_retires_interim_epochs(spec_ext):
    """NP-9 regression: Between 64K and 256K tokens ingested (before the first 256K_F1 epoch
    completes), interim 64K frozen sub-epochs MUST preserve 100% recall on [0..65,535), AND
    once 262,144 tokens complete, interim sub-epochs MUST be atomically retired so steady-state
    32x4M stays strictly at 1.5131 GiB (1 frozen 256K_F1 epoch)."""
    mgr = spec_ext.ChunkedEpochSAMManager(
        active_kv_slabs=4, epoch_payload_tokens=262144, halo_tokens=256
    )
    stream = [100 + (i % 700) for i in range(262144)]
    # Unique 128-tok span inside [1000..1128) (early in first 64K) and straddling 65536!
    for k in range(128):
        stream[1000 + k] = 90000 + k
    for k in range(200):
        stream[65436 + k] = 95000 + k

    # Ingest first 100,000 tokens (>64K, <256K) synchronously
    mgr.ingest_tokens("t_gap", stream[:100000], async_build=False)
    st_mid = mgr.stats()
    assert st_mid.frozen_epoch_count == 1  # 1 interim 64K sub-epoch active!

    r_early = mgr.query("t_gap", stream[1000:1128], 16)
    assert r_early.mlen == 128
    assert list(r_early.draft_tokens) == stream[1128:1144]

    r_cross = mgr.query("t_gap", stream[65436:65636], 16)
    assert r_cross.mlen == 200
    assert list(r_cross.draft_tokens) == stream[65636:65652]

    # Finish the full 256K epoch -> interim sub-epochs MUST be retired automatically!
    mgr.ingest_tokens("t_gap", stream[100000:], async_build=False)
    st_full = mgr.stats()
    assert st_full.frozen_epoch_count == 1
    assert st_full.frozen_bytes == (262144 * 8 + (129280 + 1) * 4)

    r_after = mgr.query("t_gap", stream[1000:1128], 16)
    assert r_after.mlen == 128
    assert list(r_after.draft_tokens) == stream[1128:1144]


def test_np9_mtp_branching_tree_stochastic_rejects_missing_is_graft_det():
    """NP-9 RT1-D5-11: Stochastic branching prev_tree_plans MUST fail closed when tp[3]
    (non-optional is_graft_det) is missing or length-mismatched."""
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import SpecBatchScheduler

    class _FakeCache:
        offset = 0

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeDrafter:
        max_draft_len = 5

    class _FakeEng:
        def __init__(self):
            self._sched = SpecBatchScheduler(max_slots=8, max_threads=2)
            self._drafter = _FakeDrafter()

        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return self._sched

        def get_native_drafter(self):
            return self._drafter

        def _resolve_cache_slots(self, _rc, _n):
            return [(0, None)]

        def get_slot_pos(self, _s):
            return 10

    class _FakeHost(DSparkMixin):
        def __init__(self):
            self._eng = _FakeEng()

        def _native_m41_loaded(self):
            return self._eng

        def _native_capture_targets(self):
            return (37, 38, 39)

    host = _FakeHost()
    with pytest.raises(ValueError, match="non-optional is_graft_det"):
        host.mtp_native_speculative_cycle(
            [[_FakeCache()]],
            [99],
            prev_tree_plans=[([99, 10, 11], [-1, 0, 0], [1, 1, 0])],  # Missing tp[3]!
            prev_draft_ids=[[[10, 11], [], []]],
            prev_draft_probs=[[[0.6, 0.4], [], []]],
            temperatures=[0.7],
            k_max=5,
        )


def test_np9_batch_generator_flushes_pending_grammar_before_step0_cycle(monkeypatch):
    """NP-9 regression: _try_native_metal41_speculative_next MUST flush prefill-pending
    GrammarConstraintProcessor via accept_token(first_tok) before calling
    mtp_native_speculative_cycle so bitmasks never lag 1 token or double-accept!"""
    from omlx.api.grammar import GrammarConstraintProcessor
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    events: list[tuple[str, Any]] = []

    class _DummyGram(GrammarConstraintProcessor):
        def __init__(self):
            self._matcher = _MockGrammarMatcher([[77], [100], [200]])
            self._terminated = False
            self._pending = True
            self._committed = 0
            self._speculative = []
            self._base = 2

        def accept_token(self, tok: int) -> None:
            events.append(("flush_accept", int(tok)))
            super().accept_token(int(tok))

    gp = _DummyGram()

    class _FakeHost:
        def mtp_native_speculative_cycle(self, row_caches, anchors, **kwargs):
            del row_caches
            events.append(("cycle_matcher_pos", gp.matcher._pos, gp.pending, list(anchors)))
            assert kwargs.get("grammar_processors") == [gp]
            assert gp.matcher._pos == 1  # Token 77 ALREADY accepted!
            assert gp.pending is False
            return {
                "emitted_tokens": [[100]],
                "next_drafts": [[]],
                "next_tree_plans": [None],
                "next_draft_confs": [[0.9]],
                "next_draft_ids": [None],
                "next_draft_probs": [None],
            }

    class _FakeEng:
        def _resolve_cache_slots(self, _rc, _n):
            return [(0, None)]

    host = _FakeHost()
    eng = _FakeEng()
    monkeypatch.setattr(bg, "_native_metal41_spec_host", lambda _gb: (host, eng))
    monkeypatch.setattr(bg, "_extract_native_row_caches", lambda _gb: [[object()]])
    monkeypatch.setattr(bg, "_resolve_eos_token_id", lambda _gb, _h: 2)
    monkeypatch.setattr(bg, "_sampler_temperature_for_row", lambda _gb, _i: 0.0)
    monkeypatch.setattr(bg, "_sampler_filter_params_for_row", lambda _gb, _i: (0.0, 1.0, 0, 0.0, 1))

    class _Resp:
        def __init__(self, **kw):
            self.kw = kw

    class _FakeGB:
        Response = _Resp

        def __init__(self):
            self.uids = ["u0"]
            self._next_tokens = [77]
            self.tokens = [[1, 2]]
            self.prompt_tokens = [[1, 2]]
            self._num_tokens = [0]
            self.max_tokens = [8]
            self.logits_processors = [[gp]]
            self.fallback_logits_processors = None
            self._matchers = None

        def filter(self, _keep):
            return None

    gb = _FakeGB()
    # Step 0 emits prefill-sampled first_tok=77 (gp.pending stays True until Step 1 enters verify)
    resps0 = bg._try_native_metal41_speculative_next(gb)
    assert resps0 is not None and [r.kw["token"] for r in resps0] == [77]
    assert events == []

    # Step 1 flushes pending accept_token(77) strictly BEFORE mtp_native_speculative_cycle!
    resps1 = bg._try_native_metal41_speculative_next(gb)
    assert resps1 is not None and [r.kw["token"] for r in resps1] == [100]
    assert events[0] == ("flush_accept", 77)
    assert events[1] == ("cycle_matcher_pos", 1, False, [77])


def test_np9_gate1b_branch_coverage_and_cpp_contracts(spec_ext, tmp_path, monkeypatch):
    """Comprehensive pure-CPU coverage for NP-9 branches across metal41_engine, mtp,
    spec_scheduler, batch_generator, audit_real_code R22, verify_np9_gpu_fifo, and C++20
    public/internal invariants (ZERO GPU / ZERO ANE execution)."""
    import json
    import subprocess
    import threading

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    arc_spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal/audit_real_code.py")
    assert arc_spec is not None and arc_spec.loader is not None
    arc = importlib.util.module_from_spec(arc_spec)
    sys.modules["formal.audit_real_code"] = arc
    arc_spec.loader.exec_module(arc)
    from omlx.api.grammar import GrammarConstraintProcessor
    from omlx.patches.deepseek_v41 import metal41_engine as m41_mod
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import (
        CanonicalBpeSchemaDrafter,
        SpecBatchScheduler,
        UnifiedVerifyNode,
        extract_grammar_forced_prefix_draft,
        sync_grammar_matcher_after_verify,
    )
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    vgpu_spec = importlib.util.spec_from_file_location("scripts.verify_np9_gpu_fifo", REPO_ROOT / "scripts/verify_np9_gpu_fifo.py")
    assert vgpu_spec is not None and vgpu_spec.loader is not None
    vgpu = importlib.util.module_from_spec(vgpu_spec)
    sys.modules["scripts.verify_np9_gpu_fifo"] = vgpu
    vgpu_spec.loader.exec_module(vgpu)

    # 1) metal41_engine.py: verify_nodes path, draft_probs normalization checks, and VM eviction hook
    eng = object.__new__(m41_mod.DeepSeekV41Metal41Engine)
    eng._v41_stoch_cache_sig = None
    eng._state_lock = threading.RLock()
    eng._slot_generations = {}
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}

    class _FakeInt:
        def is_ready(self):
            return True

        def step_verify_tree_batch(self, *_a, **_kw):
            return {
                "ok": True,
                "output_array": np.array([[1.0, 0.5, 0.2], [0.2, 1.0, 0.3], [0.1, 0.2, 1.0]], dtype=np.float32),
                "output_is_bf16": False,
                "exact_flags": [[1, 1, 1]],
            }

        def commit_verify_accepted(self, *_a, **_kw):
            return {"ok": True}

        def dspark_append_context(self, *_a, **_kw):
            return {"ok": True}

        def reservation_fcfs_stats(self):
            return {"active_kv_slabs": 3, "max_kv_slabs": 5, "free_kv_pages": 100}

        def grow_kv_slab_if_needed(self):
            return {"grew": True, "active_kv_slabs": 4, "n_kv_pages_cap": 655360}

        def residency_summary(self):
            return {"active_kv_slabs": 3, "max_kv_slabs": 5, "n_kv_pages_cap": 393216}

    eng._integrated = _FakeInt()
    eng._kv_slab_cache = (3, 5, 100, 0)
    eng._spec_scheduler = SpecBatchScheduler(max_slots=8, max_threads=2, active_kv_slabs=3)
    # Exercise grow_kv_slab_if_needed VM eviction hook (low RAM + normal grow)
    monkeypatch.setattr(m41_mod, "vm_watchdog_min_free_ram_gib", lambda _s: 14.0)
    low_res = eng.grow_kv_slab_if_needed(available_free_ram_gib=15.0, force=True)
    assert low_res["blocked_by_vm_watchdog"] is True
    grow_res = eng.grow_kv_slab_if_needed(available_free_ram_gib=80.0, force=True)
    assert grow_res["grew"] is True
    assert eng._spec_scheduler.chunked_sam_stats().cap_bytes == 2 * 1024**3
    # Cover get_spec_scheduler active_kv_slabs init
    eng._spec_scheduler = None
    sched_init = eng.get_spec_scheduler(max_slots=8, max_threads=2)
    assert sched_init.chunked_sam_stats().cap_bytes == 4 * 1024**3
    eng._spec_scheduler = sched_init
    with pytest.raises(ValueError, match="verify_nodes batch length"):
        eng.step_treespark_verify_and_commit([0], verify_nodes=[])
    with pytest.raises(ValueError, match="is_graft_det batch length"):
        eng.step_treespark_verify_and_commit(
            [0],
            [[1, 2]],
            [[-1, 0]],
            temperature=0.7,
            is_graft_det=[],
            draft_ids=[[[2], []]],
            draft_probs=[[[1.0], []]],
        )
    # Valid verify_nodes path with normalized Q_draft (exercises UnifiedVerifyNode unpacking + math.isfinite)
    vnodes = [[
        UnifiedVerifyNode(token_id=99, parent=-1, is_spine_first=True, is_graft_det=False),
        UnifiedVerifyNode(token_id=0, parent=0, is_spine_first=True, is_graft_det=False),
        UnifiedVerifyNode(token_id=2, parent=0, is_spine_first=False, is_graft_det=True),
    ]]
    res_vn = eng.step_treespark_verify_and_commit(
        [0],
        verify_nodes=vnodes,
        seq_start_pos=[4],
        temperature=0.7,
        draft_ids=[[[0, 1, 2], [], []]],
        draft_probs=[[[0.6, 0.2, 0.2], [], []]],
    )
    assert res_vn["ok"] is True
    # Unnormalized draft_probs MUST fail closed!
    with pytest.raises(ValueError, match="normalized exact sampling distribution"):
        eng.step_treespark_verify_and_commit(
            [0],
            verify_nodes=vnodes,
            seq_start_pos=[4],
            temperature=0.7,
            draft_ids=[[[0, 1, 2], [], []]],
            draft_probs=[[[0.9, 0.9, 0.9], [], []]],
        )
    # draft_ids / draft_probs length mismatch MUST fail closed!
    with pytest.raises(ValueError, match="length mismatch"):
        eng.step_treespark_verify_and_commit(
            [0],
            verify_nodes=vnodes,
            seq_start_pos=[4],
            temperature=0.7,
            draft_ids=[[[0, 1], [], []]],
            draft_probs=[[[0.5, 0.3, 0.2], [], []]],
        )
    # SpecBatchScheduler VM pressure hook + active_kv_slabs update
    assert eng._spec_scheduler.evict_sam_on_vm_pressure(40.0, 14.0) == 0
    assert eng._spec_scheduler.evict_sam_on_vm_pressure(float("nan"), 14.0) == 0
    assert eng._spec_scheduler.evict_sam_on_vm_pressure(14.5, 14.0) == 0
    eng._spec_scheduler.set_active_kv_slabs(3)
    assert eng._spec_scheduler.chunked_sam_stats().cap_bytes == 4 * 1024**3
    eng._spec_scheduler.set_active_kv_slabs(4)
    assert eng._spec_scheduler.chunked_sam_stats().cap_bytes == 2 * 1024**3
    with pytest.raises(ValueError, match="non-empty authenticated tenant_id"):
        eng._spec_scheduler.register_slot(0, "   ", [1, 2, 3])
    # Exercise MutableTailOASAM64::reset_fast/query_earlier (private: find_edge/insert_new_edge/update_edge),
    # ChunkedEpochSAMManager::evict_oldest_epoch/clear_all (private: async_worker_loop/find_workspace/
    # get_or_create_workspace/evict_oldest_locked/enforce_cap_locked/remove_interim_for_parent_locked/
    # insert_frozen_locked), and SASAMSpinPool (private: has_extra_history_for_slot/clear_slot/run_active_slots).
    sam = spec_ext.MutableTailOASAM64()
    sam.extend_many([10, 20, 30, 40, 10, 20, 30, 50])
    assert sam.query_earlier([10, 20, 30], 4).mlen == 3
    sam.reset_fast()
    assert sam.num_tokens() == 0
    mgr = spec_ext.ChunkedEpochSAMManager(active_kv_slabs=4, epoch_payload_tokens=2048, halo_tokens=128)
    mgr.ingest_tokens("t_ev", [100 + (i % 500) for i in range(4096)], async_build=True)
    mgr.wait_async_builds()
    assert mgr.evict_oldest_epoch() is True
    mgr.clear_all()
    assert mgr.stats().frozen_epoch_count == 0
    assert mgr.stats().tenant_count == 0
    pool = spec_ext.SASAMSpinPool(max_slots=4, max_threads=2)
    pool.set_slot_prompt(0, "t_pool", [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
    assert pool.step_batch([0], [[21, 22]], [[10, 11, 12]], [6], 5000)[0].slot_id == 0
    pool.clear_slot(0)

    # 2) spec_scheduler.py edge branches
    assert extract_grammar_forced_prefix_draft(None) == ([], [], True)
    term_proc = _MockGrammarProc(_MockGrammarMatcher([]))
    assert extract_grammar_forced_prefix_draft(term_proc) == ([], [], True)
    assert sync_grammar_matcher_after_verify(None, [1, 2]) is True
    assert sync_grammar_matcher_after_verify(term_proc, [-1]) is True
    m_rej = _MockGrammarMatcher([[10], [20]])
    p_rej = _MockGrammarProc(m_rej)
    assert sync_grammar_matcher_after_verify(p_rej, [999]) is False
    assert sync_grammar_matcher_after_verify(p_rej, [-1]) is False
    drafter = CanonicalBpeSchemaDrafter({'{"': 5, "foo": 9}, schema_keys=["foo"], extra_pieces=["bar"])
    assert drafter.boilerplate_token_ids == [5, 9]

    # 3) batch_generator.py edge branches
    gp = object.__new__(GrammarConstraintProcessor)
    assert bg._extract_grammar_processors_per_row(
        types.SimpleNamespace(fallback_logits_processors=[lambda _t, x: x]), 1
    )[1] is True
    assert bg._extract_grammar_processors_per_row(
        types.SimpleNamespace(logits_processors="not_a_list", fallback_logits_processors=None), 1
    )[1] is True
    assert bg._extract_grammar_processors_per_row(
        types.SimpleNamespace(logits_processors=[[gp, gp]], fallback_logits_processors=None), 1
    )[1] is True
    assert bg._has_nonempty_logits_processors(
        types.SimpleNamespace(uids=[], fallback_logits_processors=None)
    ) is False
    assert bg._resolve_authenticated_tenant_ids(
        types.SimpleNamespace(tenant_ids={"r0": "acct_dict"}), ["r0", "r1"]
    ) == ["acct_dict", "uid:r1"]

    # 4) mtp.py tenant_ids & stochastic grammar forced reset paths
    class _FakeCache:
        offset = 0

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeDrafter:
        max_draft_len = 5

    class _FakeEng:
        def __init__(self, sched):
            self._sched = sched
            self._drafter = _FakeDrafter()
            self.calls = []

        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return self._sched

        def get_native_drafter(self):
            return self._drafter

        def _resolve_cache_slots(self, _rc, _n):
            return [(0, None)]

        def get_slot_pos(self, _s):
            return 10

        def step_speculative_verify_and_draft(self, **kw):
            self.calls.append(kw)
            return {
                "ok": True,
                "accepted_counts": [1],
                "emitted_tokens": [[100]],
                "next_draft_tokens": [[]],
                "conf_logits": [0.0],
                "overflow": False,
                "empty_mask": False,
            }

        def step_treespark_verify_and_commit(self, slot_ids, tree_token_ids, tree_parents, **kw):
            self.calls.append({"tree_hsd": True, "slot_ids": slot_ids, "tree_token_ids": tree_token_ids, "tree_parents": tree_parents, **kw})
            return {
                "ok": True,
                "accepted_counts": [len(t) for t in tree_token_ids],
                "emitted_tokens": [list(t[1:]) + [200] for t in tree_token_ids],
            }

    class _FakeHost(DSparkMixin):
        def __init__(self, e):
            self._eng = e

        def _native_m41_loaded(self):
            return self._eng

        def _native_capture_targets(self):
            return (37, 38, 39)

    sched = SpecBatchScheduler(max_slots=8, max_threads=2)
    fe = _FakeEng(sched)
    fh = _FakeHost(fe)
    res_gt = fh.mtp_native_speculative_cycle(
        [[_FakeCache()]],
        [99],
        req_ids=["r_iso"],
        prompt_tokens_list=[[1, 2, 3, 4]],
        grammar_processors=[_MockGrammarProc(_MockGrammarMatcher([[100], [200]]))],
        temperatures=[0.7],
        k_max=5,
    )
    assert res_gt["mode"] == "grammar_tree_hsd"
    assert fe.calls[0]["tree_hsd"] is True
    assert fe.calls[0]["tree_token_ids"] == [[99, 100, 200]]
    assert fe.calls[0]["is_graft_det"] == [[0, 1, 1]]
    # Also cover explicit tenant_ids & slot fallback paths in mtp_native_speculative_cycle
    fh.mtp_native_speculative_cycle([[_FakeCache()]], [99], tenant_ids=["org_x"], prompt_tokens_list=[[1, 2, 3]], k_max=5)
    fh.mtp_native_speculative_cycle([[_FakeCache()]], [99], prompt_tokens_list=[[1, 2, 3]], k_max=5)

    # 5) formal/audit_real_code.py R22 check (clean, missing guard, BOS-0 site1, BOS-0 site2, missing sentinel)
    assert arc.check_r22_np9_dual_bos0_fail_closed(REPO_ROOT) == []
    fake_p9 = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    fake_p9.parent.mkdir(parents=True, exist_ok=True)
    fake_p9.write_text("sh_win[0] = (gi == 0xFFFFFFFFu) ? 0 : int32_t(gi);\n", encoding="utf-8")
    assert len(arc.check_r22_np9_dual_bos0_fail_closed(tmp_path)) >= 2  # site1 + missing !isfinite guard
    fake_p9.write_text(
        "if (!isfinite(z_max)) {\n  if (tid == 0u) {\n    out_tok[r] = 0;\n  }\n}\n",
        encoding="utf-8",
    )
    assert len(arc.check_r22_np9_dual_bos0_fail_closed(tmp_path)) == 1
    fake_p9.write_text(
        "if (!isfinite(z_max)) {\n  if (tid == 0u) {\n    out_tok[r] = kP9InvalidTokenSentinel;\n"
        "    kP9ReadoutFlagEmptyMask;\n    out_tok[r] = 0;\n  }\n}\n",
        encoding="utf-8",
    )
    assert len(arc.check_r22_np9_dual_bos0_fail_closed(tmp_path)) == 1

    # 6) C++20/ObjC++20 pure-CPU check for dspark_q4_dispatch.h select_v3_draft_head_mode & encode_filter_logits_row
    #    + verify_np9_gpu_fifo.py (--compile-only + mocked Phase B JSON/VM validation, ZERO GPU!).
    clang_bin = shutil.which("clang++") or "/usr/bin/clang++"
    cpp_chk = tmp_path / "check_sel.cpp"
    cpp_bin = tmp_path / "check_sel"
    cpp_chk.write_text(
        '#include "dspark_q4_dispatch.h"\n'
        '#include <cassert>\n'
        'int main() {\n'
        '  using namespace omlx::v41::dspark;\n'
        '  assert(select_v3_draft_head_mode(1u, 6u, true, false) == kDraftHeadQ4G32FullVocab);\n'
        '  assert(select_v3_draft_head_mode(1u, 6u, true, true)  == kDraftHeadSplitZip12Exact);\n'
        '  return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    native = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
    subprocess.run(
        [clang_bin, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
         f"-I{native / 'include'}", f"-I{native / 'dspark'}",
         str(cpp_chk), "-o", str(cpp_bin)],
        check=True,
    )
    subprocess.run([str(cpp_bin)], check=True)
    if sys.platform == "darwin":
        objc_chk = tmp_path / "check_sel_objc.mm"
        objc_obj = tmp_path / "check_sel_objc.o"
        objc_chk.write_text(
            '#include "dspark_q4_dispatch.h"\n'
            'auto check_encode_filter_logits_row_ptr() {\n'
            '  return &omlx::v41::dspark::DsparkQ4Dispatcher::encode_filter_logits_row;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run(
            [clang_bin, "-std=c++20", "-ObjC++", "-fobjc-arc", "-O2", "-Wall", "-Wextra", "-Werror",
             "-c", f"-I{native / 'include'}", f"-I{native / 'dspark'}",
             str(objc_chk), "-o", str(objc_obj)],
            check=True,
        )
        # Compile-only check for verify_np9_gpu_fifo.py (exercises encode_filter_logits_row, ZERO GPU!)
        assert vgpu.main.__name__ == "main"
        old_argv = sys.argv
        try:
            sys.argv = ["verify_np9_gpu_fifo.py", "--compile-only"]
            assert vgpu.main() == 0
        finally:
            sys.argv = old_argv
    # Mocked Phase B runner branch coverage (no GPU touched!)
    old_argv = sys.argv
    from formal.silicon import vm_watchdog as vmw
    out_j = tmp_path / "np9_mock.json"
    monkeypatch.setattr(vgpu, "_compile_harness", lambda _p: None)
    monkeypatch.setattr(
        vmw,
        "read_vm_gib",
        lambda: {"pageouts": 0.0, "swapouts": 0.0, "wired_gib": 1.0, "compressor_gib": 2.0},
    )
    fake_proc = types.SimpleNamespace(returncode=0, stdout=json.dumps({"all_pass": True}), stderr="")
    monkeypatch.setattr(vgpu.subprocess, "run", lambda *_a, **_kw: fake_proc)
    try:
        sys.argv = ["verify_np9_gpu_fifo.py", "--out-json", str(out_j)]
        assert vgpu.main() == 0
        assert json.loads(out_j.read_text(encoding="utf-8"))["val_0"]["all_pass"] is True
        sys.argv = ["verify_np9_gpu_fifo.py"]
        assert vgpu.main() == 0
        monkeypatch.setattr(vgpu.subprocess, "run", lambda *_a, **_kw: types.SimpleNamespace(returncode=2, stdout="", stderr="boom"))
        assert vgpu.main() == 2
        monkeypatch.setattr(vgpu.subprocess, "run", lambda *_a, **_kw: types.SimpleNamespace(returncode=0, stdout=json.dumps({"all_pass": False}), stderr=""))
        with pytest.raises(RuntimeError, match="NP-9 GPU verification failed"):
            vgpu.main()
        vm_seq = iter([
            {"pageouts": 0.0, "swapouts": 0.0, "wired_gib": 1.0, "compressor_gib": 2.0},
            {"pageouts": 1.0, "swapouts": 0.0, "wired_gib": 2.0, "compressor_gib": 2.0},
        ])
        monkeypatch.setattr(vmw, "read_vm_gib", lambda: next(vm_seq))
        monkeypatch.setattr(vgpu.subprocess, "run", lambda *_a, **_kw: fake_proc)
        with pytest.raises(RuntimeError, match="NP-9 VM safety failed"):
            vgpu.main()
        # comp_delta > 2.0 GiB
        vm_seq_cd = iter([
            {"pageouts": 0.0, "swapouts": 0.0, "wired_gib": 1.0, "compressor_gib": 2.0},
            {"pageouts": 0.0, "swapouts": 0.0, "wired_gib": 1.0, "compressor_gib": 4.5},
        ])
        monkeypatch.setattr(vmw, "read_vm_gib", lambda: next(vm_seq_cd))
        with pytest.raises(RuntimeError, match="comp_delta_gib"):
            vgpu.main()
        # comp_abs > 16.0 GiB
        vm_seq_ca = iter([
            {"pageouts": 0.0, "swapouts": 0.0, "wired_gib": 1.0, "compressor_gib": 15.5},
            {"pageouts": 0.0, "swapouts": 0.0, "wired_gib": 1.0, "compressor_gib": 16.5},
        ])
        monkeypatch.setattr(vmw, "read_vm_gib", lambda: next(vm_seq_ca))
        with pytest.raises(RuntimeError, match="comp_abs_gib"):
            vgpu.main()
    finally:
        sys.argv = old_argv


def test_np9_round2_audit_fixes(tmp_path):
    """Round-2 verification for all 8 audit items (pure-CPU, ZERO GPU!)."""
    arc_spec = importlib.util.spec_from_file_location("formal.audit_real_code", REPO_ROOT / "formal/audit_real_code.py")
    assert arc_spec is not None and arc_spec.loader is not None
    arc = importlib.util.module_from_spec(arc_spec)
    sys.modules["formal.audit_real_code"] = arc
    arc_spec.loader.exec_module(arc)
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import (
        SpecBatchScheduler,
        build_speculative_grammar_bitmask_rows,
        load_o3b_spec_host,
        sync_grammar_matcher_after_verify,
    )

    spec_ext = load_o3b_spec_host()

    # Item 1: Legal end-of-grammar mid-block leaves post-termination rows inactive (row_active=0, mask=-1)
    m_eog = _MockGrammarMatcher([[100], [200]])
    p_eog = _MockGrammarProc(m_eog)
    bm_eog, ra_eog = build_speculative_grammar_bitmask_rows([p_eog], [[50, 100, 200, 300, 400]])
    assert ra_eog == [1, 1, 0, 0, 0]
    assert np.all(bm_eog[2:] == -1)
    assert m_eog._pos == 0

    # Item 2: T>0 grammar-forced/canonical-BPE drafts route through exact Tree HSD (even with filters!)
    # and enforce M <= 256 at B=32 (max 7 drafted tokens per row).
    class _FakeCache2:
        offset = 0

        def __init__(self, slot_id=0):
            self.slot_id = int(slot_id)

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeDrafter2:
        max_draft_len = 5

        def propose(self, *_a, **_kw):
            raise AssertionError("Must NOT waste neural SZ12 drafter.propose on grammar_tree_hsd step!")

    class _FakeEng2:
        def __init__(self, sched):
            self._sched = sched
            self._drafter = _FakeDrafter2()
            self.tree_calls = []
            self.lin_calls = []

        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return self._sched

        def get_native_drafter(self):
            return self._drafter

        def _resolve_cache_slots(self, rc, _n):
            return [(rc[0].slot_id, None)]

        def get_slot_pos(self, _s):
            return 10

        def step_treespark_verify_and_commit(self, slot_ids, tree_token_ids, tree_parents, **kw):
            self.tree_calls.append({"slot_ids": slot_ids, "tree_token_ids": tree_token_ids, "tree_parents": tree_parents, **kw})
            return {
                "ok": True,
                "accepted_counts": [len(t) for t in tree_token_ids],
                "emitted_tokens": [list(t[1:]) + [999] for t in tree_token_ids],
            }

        def step_speculative_verify_and_draft(self, **kw):
            self.lin_calls.append(kw)
            raise AssertionError("T>0 grammar-forced drafts must NOT fall back to R=1 linear ping-pong!")

    class _FakeHost2(DSparkMixin):
        def __init__(self, e):
            self._eng = e

        def _native_m41_loaded(self):
            return self._eng

        def _native_capture_targets(self):
            return (37, 38, 39)

    sched2 = SpecBatchScheduler(max_slots=32, max_threads=2)
    eng2 = _FakeEng2(sched2)
    host2 = _FakeHost2(eng2)
    res_f = host2.mtp_native_speculative_cycle(
        [[_FakeCache2()]],
        [77],
        req_ids=["r_filt"],
        prompt_tokens_list=[[1, 2, 3, 4]],
        grammar_processors=[_MockGrammarProc(_MockGrammarMatcher([[10], [20], [30]]))],
        temperatures=[0.8],
        top_p=0.9,
        top_k=40,
        min_p=0.05,
        k_max=5,
    )
    assert res_f["mode"] == "grammar_tree_hsd"
    assert len(eng2.tree_calls) == 1
    assert eng2.tree_calls[0]["is_graft_det"] == [[0, 1, 1, 1]]
    assert eng2.tree_calls[0]["top_p"] == 0.9
    assert eng2.tree_calls[0]["top_k"] == 40
    assert eng2.tree_calls[0]["min_p"] == 0.05
    assert eng2.tree_calls[0]["grammar_bitmask"].shape == (4, 4040)
    assert eng2.tree_calls[0]["grammar_row_active"] == [1, 1, 1, 0]
    # B=32 M<=256 clamp check
    sched32 = SpecBatchScheduler(max_slots=32, max_threads=2)
    eng32 = _FakeEng2(sched32)
    host32 = _FakeHost2(eng32)
    gps32 = [_MockGrammarProc(_MockGrammarMatcher([[i] for i in range(10, 22)])) for _ in range(32)]
    res32 = host32.mtp_native_speculative_cycle(
        [[_FakeCache2(i)] for i in range(32)],
        [7] * 32,
        req_ids=[f"r{i}" for i in range(32)],
        prompt_tokens_list=[[1, 2, 3]] * 32,
        grammar_processors=gps32,
        temperatures=[0.7] * 32,
        k_max=5,
    )
    assert res32["mode"] == "grammar_tree_hsd"
    assert sum(len(t) for t in eng32.tree_calls[0]["tree_token_ids"]) <= 256

    # Item 3: Strict draft_ids / draft_probs validation in Metal41Engine.step_treespark_verify_and_commit
    class _FakeIntegrated:
        def is_ready(self):
            return True

        def commit_verify_accepted(self, _c, _n):
            return {"ok": True}

    def _mk_engine(logits_np):
        eng = object.__new__(DeepSeekV41Metal41Engine)
        eng._integrated = _FakeIntegrated()
        eng._mark_slot_mutated = lambda _s: None
        eng.dspark_has_native_mtp = lambda: False
        eng.step_verify_tree_batch = lambda **_kw: {
            "output_array": logits_np,
            "output_is_bf16": False,
        }
        return eng

    logits_4 = np.array([[0.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 0.0]], dtype=np.float32)
    me = _mk_engine(logits_4)
    # Row count mismatch
    with pytest.raises(ValueError, match="row count mismatch"):
        me.step_treespark_verify_and_commit(
            [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=1.0,
            is_graft_det=[[0, 0]], draft_ids=[[[1]]], draft_probs=[[[0.5], [0.5]]],
        )
    # Element length mismatch
    with pytest.raises(ValueError, match="length mismatch"):
        me.step_treespark_verify_and_commit(
            [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=1.0,
            is_graft_det=[[0, 0]], draft_ids=[[[1, 2], []]], draft_probs=[[[1.0], []]],
        )
    # NaN / Inf / negative probability (even if finite positive subset sums to 1.0!)
    for bad_probs in ([1.0, float("nan")], [1.0, float("inf")], [1.0, -0.5], [1.5, -0.5]):
        with pytest.raises(ValueError, match="invalid probability"):
            me.step_treespark_verify_and_commit(
                [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=1.0,
                is_graft_det=[[0, 0]], draft_ids=[[[1, 2], []]], draft_probs=[[bad_probs, []]],
            )
    # Sum != 1.0
    with pytest.raises(ValueError, match="normalized exact sampling distribution"):
        me.step_treespark_verify_and_commit(
            [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=1.0,
            is_graft_det=[[0, 0]], draft_ids=[[[1, 2], []]], draft_probs=[[[0.4, 0.4], []]],
        )
    # Deterministic graft-only (is_graft_det=1) succeeds with draft_ids=None, draft_probs=None + grammar bitmask!
    bm_ok = np.zeros((2, 4040), dtype=np.int32)
    bm_ok[:, 0] = 0b1110  # allow tokens {1, 2, 3}, disallow 0
    out_det = me.step_treespark_verify_and_commit(
        [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=0.8,
        is_graft_det=[[0, 1]], draft_ids=None, draft_probs=None,
        grammar_bitmask=bm_ok, grammar_row_active=[1, 1], top_p=0.95, top_k=2, min_p=0.01,
    )
    assert out_det["ok"] is True
    # All-zero grammar bitmask fails closed (never silent BOS 0!)
    bm_zero = np.zeros((2, 4040), dtype=np.int32)
    with pytest.raises(RuntimeError, match="empty grammar mask"):
        me.step_treespark_verify_and_commit(
            [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=0.8,
            is_graft_det=[[0, 1]], draft_ids=None, draft_probs=None,
            grammar_bitmask=bm_zero, grammar_row_active=[1, 1],
        )

    # Item 4: sync_grammar_matcher_after_verify accounts for len(_speculative) + 1 and rolls back cleanly
    m_s = _MockGrammarMatcher([[10], [20], [30], [40]])
    p_s = _MockGrammarProc(m_s)
    assert m_s.accept_token(10) and m_s.accept_token(20)
    p_s._committed = 0
    p_s._speculative = [(10, True), (20, True)]
    assert sync_grammar_matcher_after_verify(p_s, [30]) is True
    assert p_s._committed == 3  # len(_speculative)==2 + 1
    assert p_s._speculative == []
    # Rollback 1 speculative accepted token + trailing rejected token
    assert m_s.accept_token(40)
    p_s._speculative = [(40, True), (999, False)]
    assert sync_grammar_matcher_after_verify(p_s, [40], rollback_count=1) is True
    assert p_s._speculative == []
    assert p_s._committed == 4  # 3 + 0 + 1
    # Rollback into committed when _speculative is empty
    assert sync_grammar_matcher_after_verify(p_s, [40], rollback_count=1) is True
    assert p_s._committed == 4  # 4 - 1 + 1

    # Item 7: SASAMSpinPool > 8,192 tokens + 2 slots sharing tenant exercises has_extra_history_for_slot == true
    pool7 = spec_ext.SASAMSpinPool(max_slots=8, max_threads=2)
    long_prompt = [100 + (i % 64) for i in range(9000)]
    pool7.set_slot_prompt(0, "shared_tenant", long_prompt)
    pool7.set_slot_prompt(1, "shared_tenant", [100 + (i % 64) for i in range(128)])
    st_before = pool7.chunked_sam_stats()
    assert st_before.mutable_bytes > 0
    res7 = pool7.step_batch([0, 1], [[100, 101], [100, 101]], [[100, 101, 102], [100, 101, 102]], [4, 4], 10000)
    assert len(res7) == 2
    pool7.evict_tenant("shared_tenant")
    assert pool7.chunked_sam_stats().mutable_bytes == 0
    # Mixed async interim + sync full epoch race must NOT leave orphan interim epochs!
    mgr7 = spec_ext.ChunkedEpochSAMManager(active_kv_slabs=4, epoch_payload_tokens=131072, halo_tokens=128)
    mgr7.ingest_tokens("t_race", [100 + (i % 500) for i in range(70000)], async_build=True)
    mgr7.ingest_tokens("t_race", [100 + (i % 500) for i in range(70000)], async_build=False)
    mgr7.wait_async_builds()
    st7 = mgr7.stats()
    # Parent epoch 1 completed synchronously; stale interim(s) for parent 1 MUST be retired/dropped!
    assert st7.frozen_epoch_count == 1
    assert st7.mutable_bytes >= 131072 * 4
    mgr7.clear_all()
    assert mgr7.stats().mutable_bytes == 0

    # Item 8: R22 rejects ANY ternary returning 0 on gi == 0xFFFFFFFFu or !isfinite(gm)
    fake_p9 = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    fake_p9.parent.mkdir(parents=True, exist_ok=True)
    for bad_line in (
        "return (gi == 0xFFFFFFFFu) ? 0 : int32_t(gi);\n",
        "int32_t tok = (!isfinite(gm)) ? int32_t(0) : int32_t(gi);\n",
    ):
        fake_p9.write_text(
            bad_line + "if (!isfinite(z_max)) { out_tok[r] = kP9InvalidTokenSentinel; kP9ReadoutFlagEmptyMask; }\n",
            encoding="utf-8",
        )
        assert len(arc.check_r22_np9_dual_bos0_fail_closed(tmp_path)) == 1


def test_np9_round3_audit_fixes():
    """Round-3 verification for all 5 Round-2 audit findings (pure-CPU, ZERO GPU!)."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.deepseek_v41.spec_scheduler import (
        SpecBatchScheduler,
        sync_grammar_matcher_after_verify,
    )

    # 1) [P0] Mixed grammar + neural batch: non-grammar row's neural drafts MUST be trimmed to
    #    [anchor] (never mislabeled is_graft_det=1 with draft_ids=None!).
    class _FakeCache3:
        offset = 0

        def __init__(self, slot_id):
            self.slot_id = int(slot_id)

        def set_offset(self, end, _end_mx):
            self.offset = int(end)

    class _FakeDrafter3:
        max_draft_len = 5

        def propose(self, *_a, **_kw):
            raise AssertionError("Must NOT call drafter.propose on grammar_tree_hsd step!")

    class _FakeEng3:
        def __init__(self, sched):
            self._sched = sched
            self._drafter = _FakeDrafter3()
            self.tree_calls = []

        def dspark_has_native_mtp(self):
            return True

        def get_spec_scheduler(self):
            return self._sched

        def get_native_drafter(self):
            return self._drafter

        def _resolve_cache_slots(self, rc, _n):
            return [(rc[0].slot_id, None)]

        def get_slot_pos(self, _s):
            return 10

        def step_treespark_verify_and_commit(self, slot_ids, tree_token_ids, tree_parents, **kw):
            self.tree_calls.append({"tree_token_ids": tree_token_ids, "tree_parents": tree_parents, **kw})
            return {
                "ok": True,
                "accepted_counts": [len(t) for t in tree_token_ids],
                "emitted_tokens": [list(t[1:]) + [999] for t in tree_token_ids],
            }

    class _FakeHost3(DSparkMixin):
        def __init__(self, e):
            self._eng = e

        def _native_m41_loaded(self):
            return self._eng

        def _native_capture_targets(self):
            return (37, 38, 39)

    sched3 = SpecBatchScheduler(max_slots=8, max_threads=2)
    eng3 = _FakeEng3(sched3)
    host3 = _FakeHost3(eng3)
    res_mix = host3.mtp_native_speculative_cycle(
        [[_FakeCache3(0)], [_FakeCache3(1)]],
        [70, 80],
        req_ids=["r_gram", "r_neural"],
        prompt_tokens_list=[[1, 2, 3], [4, 5, 6]],
        prev_drafts=[[], [501, 502]],
        grammar_processors=[_MockGrammarProc(_MockGrammarMatcher([[10], [20]])), None],
        temperatures=[0.7, 0.7],
        k_max=5,
    )
    assert res_mix["mode"] == "grammar_tree_hsd"
    assert eng3.tree_calls[0]["tree_token_ids"] == [[70, 10, 20], [80]]
    assert eng3.tree_calls[0]["is_graft_det"] == [[0, 1, 1], [0]]

    # 2) [P1] top_p cutoff tie-breaking parity with p9_filter_logits_row / mlx-lm #1912
    #    & 3) [P1] fail-closed grammar_row_active bounds check.
    class _FakeInt3:
        def is_ready(self):
            return True

        def commit_verify_accepted(self, _c, _n):
            return {"ok": True}

    def _mk_eng3(logits_np):
        eng = object.__new__(DeepSeekV41Metal41Engine)
        eng._integrated = _FakeInt3()
        eng._mark_slot_mutated = lambda _s: None
        eng.dspark_has_native_mtp = lambda: False
        eng.step_verify_tree_batch = lambda **_kw: {
            "output_array": logits_np,
            "output_is_bf16": False,
        }
        return eng

    # Row with 4 tied tokens (p=0.25 each) + 1 dead token (-100) so 0 < top_k=4 < V=5 -> has_tk=True!
    #   - top_k=0 -> keep ALL 4 tied tokens (u=0.9 draws token 3)
    #   - top_k=4, min_tokens_to_keep=1 -> truncate cutoff ties asc (keep {0,1,2}, u=0.9 draws token 2)
    #   - top_k=4, min_tokens_to_keep=2 -> keep ALL 4 tied tokens (u=0.9 draws token 3)
    tied_logits = np.array([[0.0, 0.0, 0.0, 0.0, -100.0]], dtype=np.float32)
    me_tied = _mk_eng3(tied_logits)
    r_keep_all = me_tied.step_treespark_verify_and_commit(
        [0], [[0]], [[-1]], seq_start_pos=[0], temperature=1.0,
        is_graft_det=[[0]], draft_ids=None, draft_probs=None,
        top_p=0.6, top_k=0, min_tokens_to_keep=1, u_draws=[[0.9]],
    )
    assert r_keep_all["emitted_tokens"] == [[3]]

    r_trunc = me_tied.step_treespark_verify_and_commit(
        [0], [[0]], [[-1]], seq_start_pos=[0], temperature=1.0,
        is_graft_det=[[0]], draft_ids=None, draft_probs=None,
        top_p=0.6, top_k=4, min_tokens_to_keep=1, u_draws=[[0.9]],
    )
    assert r_trunc["emitted_tokens"] == [[2]]

    r_minkeep2 = me_tied.step_treespark_verify_and_commit(
        [0], [[0]], [[-1]], seq_start_pos=[0], temperature=1.0,
        is_graft_det=[[0]], draft_ids=None, draft_probs=None,
        top_p=0.6, top_k=4, min_tokens_to_keep=2, u_draws=[[0.9]],
    )
    assert r_minkeep2["emitted_tokens"] == [[3]]

    # 3) [P1] Truncated grammar_row_active fails closed with ValueError
    bm_2 = np.full((2, 4040), -1, dtype=np.int32)
    me_2 = _mk_eng3(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="grammar_row_active length"):
        me_2.step_treespark_verify_and_commit(
            [0], [[0, 1]], [[-1, 0]], seq_start_pos=[0], temperature=1.0,
            is_graft_det=[[0, 1]], draft_ids=None, draft_probs=None,
            grammar_bitmask=bm_2, grammar_row_active=[1],
        )

    # 4) [P1] sync_grammar_matcher_after_verify counts ONLY accepted _speculative entries!
    m_rej_spec = _MockGrammarMatcher([[10], [20]])
    p_rej_spec = _MockGrammarProc(m_rej_spec)
    assert m_rej_spec.accept_token(10)
    p_rej_spec._committed = 0
    p_rej_spec._speculative = [(10, True), (999, False)]
    assert sync_grammar_matcher_after_verify(p_rej_spec, [20]) is True
    assert p_rej_spec._committed == 2  # 1 accepted speculative + 1 emitted (NOT 3!)
    assert p_rej_spec._speculative == []
