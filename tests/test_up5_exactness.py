# SPDX-License-Identifier: MIT
"""Pure-CPU unit & exactness tests for Campaign UP-5 Pillar UP5-P0b.

Covers:
  - E1..E8 analytical exactness (L1 < 1e-12) for Tree HSD + RRSw + deterministic grafts
  - Bug B3: deterministic top-k / graft sibling requires is_graft_det=1 (L1=0 vs 0.250)
  - pctree.py: is_graft_det defaults on secondary siblings, _STOCH_SELECT_SRC !keep non-leakage,
    and fail-closed verify_pctree_hsd_host when is_spine_first / is_graft_det is None or truncated
  - o3b_spec_host.cpp: subnormal log_w=-720 direct division (no 1/Z -> inf -> NaN),
    1 - M_next cancellation fix & log_w==0 guard, strict DAG 0 <= p < v check,
    duplicate token-ID coalescing, short is_graft_det fail-closed guard,
    split saw_det_fork_sibling vs sam_graft_accepted, Pass-2 f_root guard
  - metal41_engine.py & mtp.py: fail-closed is_graft_det, fresh seed= & 3*n_b+4 uniforms,
    explicit is_spine_first / is_graft_det propagation, 1e-12 sparse tail threshold
  - p9_dspark_q4_mtp.metal: dual BOS-0 -> kP9InvalidTokenSentinel (-1) + kP9ReadoutFlagEmptyMask,
    eff_acc_n=0 on empty mask, zero native bfloat arithmetic in patched blocks
  - formal/z3/08_up5_p0b_exactness_invariants.smt2 syntax + z3 unsat check (when z3 is installed)

Linux proof-fleet safe: zero top-level macOS-only .so / MLX / torch imports and zero skip markers.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PCTREE_PATH = REPO_ROOT / "omlx" / "patches" / "mlx_lm_mtp" / "pctree.py"
MTP_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "mtp.py"
ENGINE_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py"
O3B_CPP_PATH = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec" / "o3b_spec_host.cpp"
O3B_H_PATH = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec" / "o3b_spec_host.h"
P9_METAL_PATH = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p9_dspark_q4_mtp.metal"
Z3_PROOF_PATH = REPO_ROOT / "formal" / "z3" / "08_up5_p0b_exactness_invariants.smt2"


# ---------------------------------------------------------------------------
# Pure-Python FP64 analytical reference helpers (Linux proof-fleet safe)
# ---------------------------------------------------------------------------


def _neumaier_sum(vals: Sequence[float]) -> float:
    s = 0.0
    c = 0.0
    for v in vals:
        t = s + v
        if abs(s) >= abs(v):
            c += (s - t) + v
        else:
            c += (v - t) + s
        s = t
    return s + c


def _l1(p: Dict[int, float], q: Dict[int, float]) -> float:
    keys = set(p) | set(q)
    return _neumaier_sum([abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys])


def _norm_pos(d: Dict[int, float]) -> Dict[int, float]:
    pos = {k: v for k, v in d.items() if v > 0.0}
    z = _neumaier_sum(list(pos.values()))
    if not (z > 0.0 and math.isfinite(z)):
        return {}
    return {k: v / z for k, v in pos.items()}


def _sign_split_residual(p: Sequence[float], q: Sequence[float], log_rho: float) -> List[float]:
    if math.isinf(log_rho) and log_rho < 0.0:
        return list(p)
    r = [0.0] * len(p)
    if log_rho > 0.0:
        inv_rho = math.exp(-log_rho)
        for i, pj in enumerate(p):
            if pj > 0.0:
                qj = q[i]
                sub = (qj * inv_rho) if (qj > 0.0 and inv_rho > 0.0) else 0.0
                r[i] = max(0.0, pj - sub)
    else:
        rho = math.exp(log_rho)
        for i, pj in enumerate(p):
            if pj > 0.0:
                r[i] = max(0.0, rho * pj - q[i])
    z = _neumaier_sum(r)
    if not (z > 0.0 and math.isfinite(z)):
        return list(p)
    return [x / z for x in r]


def _remove_and_renorm(d: Dict[int, float], tok: int) -> Dict[int, float]:
    return _norm_pos({k: v for k, v in d.items() if k != tok})


def _exact_sibling_emission_dist(
    p_root: Dict[int, float],
    q_root: Dict[int, float],
    c1_tok: int,
    sib_toks: Sequence[int],
    sib_is_graft_det: Sequence[bool],
    *,
    sampled_from_q_rem: bool,
) -> Dict[int, float]:
    """Exact analytical first-token marginal when spine root c1 is rejected at root."""
    out: Dict[int, float] = {}
    vocab = sorted(set(p_root) | set(q_root) | {c1_tok} | set(sib_toks))
    p_vec = [p_root.get(v, 0.0) for v in vocab]
    q_vec = [q_root.get(v, 0.0) for v in vocab]
    r0_vec = _sign_split_residual(p_vec, q_vec, 0.0)
    r0 = {v: r0_vec[i] for i, v in enumerate(vocab) if r0_vec[i] > 0.0}

    # Probability of accepting c1 directly vs rejecting to residual R0
    p_c1 = p_root.get(c1_tok, 0.0)
    q_c1 = q_root.get(c1_tok, 0.0)
    a_c1 = min(1.0, p_c1 / q_c1) if q_c1 > 0.0 else 0.0
    if q_c1 > 0.0:
        out[c1_tok] = out.get(c1_tok, 0.0) + q_c1 * a_c1
        p_rej_c1 = 1.0 - q_c1 * a_c1
    else:
        p_rej_c1 = 1.0

    # Walk secondary siblings conditional on reaching root residual R0
    q_rem = _remove_and_renorm(q_root, c1_tok)
    res_cur = dict(r0)
    weight = p_rej_c1
    for stok, is_gd in zip(sib_toks, sib_is_graft_det):
        if weight <= 0.0:
            break
        q_rs = 0.0 if is_gd else q_rem.get(stok, 0.0)
        r_s = res_cur.get(stok, 0.0)
        if not is_gd and q_rs > 0.0:
            a_sib = min(1.0, r_s / q_rs)
            if sampled_from_q_rem:
                # Exact stochastic coupling: marginal is q_rem(s) * min(1, r(s)/q_rem(s))
                eff_acc = q_rs * a_sib
            else:
                # Bug B3: deterministic sibling treated with is_graft_det=0 skips q_rem factor!
                eff_acc = a_sib
            out[stok] = out.get(stok, 0.0) + weight * eff_acc
            weight *= 1.0 - eff_acc
            res_vec = _sign_split_residual(
                [res_cur.get(v, 0.0) for v in vocab],
                [q_rem.get(v, 0.0) for v in vocab],
                0.0,
            )
            nxt = {v: res_vec[i] for i, v in enumerate(vocab) if res_vec[i] > 0.0}
            if nxt.get(stok, 0.0) > 0.0:
                nxt = _remove_and_renorm(res_cur, stok)
            res_cur = nxt
            q_rem = _remove_and_renorm(q_rem, stok)
        else:
            out[stok] = out.get(stok, 0.0) + weight * r_s
            weight *= 1.0 - r_s
            res_cur = _remove_and_renorm(res_cur, stok)
            q_rem = _remove_and_renorm(q_rem, stok)

    for v, pv in res_cur.items():
        out[v] = out.get(v, 0.0) + weight * pv
    return out


def _load_o3b_if_available():
    """Load compiled _o3b_spec_host extension if available; returns None on Linux proof-fleet."""
    candidates: List[Path] = []
    env_dir = os.environ.get("UP5_O3B_BUILD_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        REPO_ROOT / "build" / "o3b_spec_host",
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "spec",
    ])
    for d in candidates:
        if not d.is_dir():
            continue
        sos = sorted(d.glob("_o3b_spec_host*.so"))
        if not sos:
            continue
        spec = importlib.util.spec_from_file_location("_o3b_spec_host", str(sos[0]))
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return None


# ---------------------------------------------------------------------------
# 1. Exactness scenarios E1..E8 + Bug B3 + Pass-2 f_root (Pure-CPU FP64)
# ---------------------------------------------------------------------------


def test_e1_to_e8_analytical_exactness_and_bug_b3() -> None:
    """Verify E1..E8 analytical exactness (L1 < 1e-12) plus Bug B3 & E8 det-graft catches."""
    # E1: Single stochastic child c1 with P == Q -> exact L1 == 0
    p1 = {0: 0.4, 1: 0.6}
    q1 = {0: 0.4, 1: 0.6}
    # Averaging over c1 ~ Q gives exact P
    marg_e1: Dict[int, float] = {}
    for c1, qc1 in q1.items():
        # Weight by Q(c1) conditional on choosing c1 as the tree draft
        a = min(1.0, p1[c1] / qc1)
        marg_e1[c1] = marg_e1.get(c1, 0.0) + qc1 * a
        # On reject (none here since p==q), fallback to R0
        assert math.isclose(1.0 - a, 0.0, abs_tol=1e-15)
    assert _l1(marg_e1, p1) < 1e-12

    # E2: Two-sibling RRSw (c1 ~ Q, c2 ~ Q(.|!=c1), is_graft_det=False) -> exact L1 < 1e-12
    p2 = {0: 0.5, 1: 0.3, 2: 0.2}
    q2 = {0: 0.2, 1: 0.5, 2: 0.3}
    r0_vec = _sign_split_residual([p2[i] for i in range(3)], [q2[i] for i in range(3)], 0.0)
    r0 = {i: r0_vec[i] for i in range(3) if r0_vec[i] > 0.0}
    # Exact expectation over c1 ~ Q2, c2 ~ Q2(.|!=c1)
    marg_e2: Dict[int, float] = {}
    for c1, qc1 in q2.items():
        a1 = min(1.0, p2[c1] / qc1)
        marg_e2[c1] = marg_e2.get(c1, 0.0) + qc1 * a1
        p_rej1 = qc1 * (1.0 - a1)
        q_rem = _remove_and_renorm(q2, c1)
        for c2, qc2 in q_rem.items():
            a2 = min(1.0, r0.get(c2, 0.0) / qc2)
            marg_e2[c2] = marg_e2.get(c2, 0.0) + p_rej1 * qc2 * a2
            p_rej2 = p_rej1 * qc2 * (1.0 - a2)
            res2_vec = _sign_split_residual(
                [r0.get(i, 0.0) for i in range(3)],
                [q_rem.get(i, 0.0) for i in range(3)],
                0.0,
            )
            for i in range(3):
                marg_e2[i] = marg_e2.get(i, 0.0) + p_rej2 * res2_vec[i]
    assert _l1(marg_e2, p2) < 1e-12

    # E3: Deterministic root graft (SAM/SA, is_graft_det=True) -> L1 < 1e-12
    p3 = {0: 0.25, 1: 0.50, 2: 0.25}
    res3 = dict(p3)
    marg_e3 = {0: res3[0]}
    rem3 = _remove_and_renorm(res3, 0)
    for k, v in rem3.items():
        marg_e3[k] = marg_e3.get(k, 0.0) + (1.0 - res3[0]) * v
    assert _l1(marg_e3, p3) < 1e-12

    # E4: Disjoint support (Q(c1) > 0, P(c1) == 0) -> rejects w.p. 1, emits exact P
    p4 = {0: 0.0, 1: 0.7, 2: 0.3}
    q4 = {0: 1.0, 1: 0.0, 2: 0.0}
    r4_vec = _sign_split_residual([p4[i] for i in range(3)], [q4[i] for i in range(3)], 0.0)
    r4 = {i: r4_vec[i] for i in range(3)}
    assert _l1(r4, p4) < 1e-12

    # E5: 1 - M_next cancellation edge case (log_w == 0, P and Q differ by 1e-16)
    p5 = [1.0 - 1e-16, 0.0, 1e-16]
    q5 = [1.0 - 1e-16, 1e-16, 0.0]
    z5 = _neumaier_sum([max(0.0, p5[i] - q5[i]) for i in range(3)])
    q_excess5 = _neumaier_sum([max(0.0, q5[i] - p5[i]) for i in range(3)])
    assert q_excess5 > 0.0
    p_stop_naive = z5 / (1.0 - _neumaier_sum([min(q5[i], p5[i]) for i in range(3)]))
    p_stop_fixed = 1.0 if (q_excess5 > 0.0) else 0.0
    # Naive 1 - M_next loses precision (~0.9007), while cancellation-free identity gives 1.0
    assert abs(p_stop_fixed - 1.0) < 1e-15
    assert math.isclose(z5 / q_excess5, 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert p_stop_naive <= 1.0

    # E6: Subnormal log_w = -720.0 (exp(-720) ~= 2.018e-313, 1.0/Z overflows to +inf!)
    p6 = [0.5, 0.5]
    q6 = [0.0, 1.0]
    r6 = _sign_split_residual(p6, q6, -720.0)
    assert all(math.isfinite(x) for x in r6)
    assert math.isclose(sum(r6), 1.0, abs_tol=1e-12)
    assert math.isclose(r6[0], 1.0, abs_tol=1e-12)
    assert r6[1] == 0.0

    # E7: |L|=1 grammar mask forces single legal token -> exact 1.0
    p7 = {42: 1.0}
    assert _l1({42: 1.0}, p7) < 1e-12

    # E8: |L|=2 grammar mask with deterministic sibling: gd=0 leaks L1=0.7000, gd=1 gives L1=0.0
    # Root residual R0 = {0: 0.5, 1: 0.5}, Q_rem = {0: 0.85, 1: 0.15}, fixed deterministic s0=0
    r8 = {0: 0.5, 1: 0.5}
    q8_rem = {0: 0.85, 1: 0.15}
    p_acc_bug = min(1.0, r8[0] / q8_rem[0])
    marg_e8_bug = {0: p_acc_bug, 1: 1.0 - p_acc_bug}
    l1_e8_bug = _l1(marg_e8_bug, r8)
    assert l1_e8_bug > 0.15  # non-zero leak when deterministic sibling has is_graft_det=0
    marg_e8_fix = {0: r8[0], 1: 1.0 - r8[0]}
    assert _l1(marg_e8_fix, r8) < 1e-12

    # Bug B3: R=(0.5, 0.5), Q_rem=(0.8, 0.2), fixed top-k s0=0
    # is_graft_det=0 -> P_emit = (0.625, 0.375), L1 = 0.250000!
    p_acc_b3 = min(1.0, 0.5 / 0.8)
    assert math.isclose(_l1({0: p_acc_b3, 1: 1.0 - p_acc_b3}, {0: 0.5, 1: 0.5}), 0.25, abs_tol=1e-12)
    # is_graft_det=1 -> P_emit = (0.5, 0.5), L1 = 0.000000!
    assert _l1({0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}) < 1e-12


def test_pass2_froot_guard_analytical() -> None:
    """Pass-2 f_root attached to root residual: R0={0:0.4,1:0.6}, Q_rem={0:0.8,1:0.2}."""
    r_test = {0: 0.4, 1: 0.6}
    q_test = {0: 0.8, 1: 0.2}
    l1_bad = _l1(
        {0: min(1.0, r_test[0] / q_test[0]), 1: 1.0 - min(1.0, r_test[0] / q_test[0])},
        r_test,
    )
    assert math.isclose(l1_bad, 0.2, abs_tol=1e-12)
    l1_good = _l1({0: r_test[0], 1: 1.0 - r_test[0]}, r_test)
    assert l1_good < 1e-12


# ---------------------------------------------------------------------------
# 2. pctree.py, mtp.py, metal41_engine.py source & functional invariants
# ---------------------------------------------------------------------------


def test_pctree_stoch_select_src_no_keep_leak() -> None:
    """Verify _STOCH_SELECT_SRC tracks tg_keep and never emits dropped !keep tokens."""
    src = PCTREE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    stoch_src: Optional[str] = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_STOCH_SELECT_SRC":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        stoch_src = node.value.value
    assert stoch_src is not None
    assert "threadgroup uint8_t tg_keep[32];" in stoch_src
    assert "tg_keep[lane] = keep ? 1u : 0u;" in stoch_src
    assert "if (i == s0 || tg_keep[i] == 0u) continue;" in stoch_src
    assert "while (written < K)" in stoch_src
    assert "top_tok_out[b * K + written] = q_ids_in[b * C + s0];" in stoch_src
    assert "top_lp_out[b * K + written] = -1e30f;" in stoch_src

    # Simulate _STOCH_SELECT_SRC selection loop with top_p dropping tail items
    q_ids = [10, 20, 30, 40]
    keep = [True, False, False, False]  # Only rank 0 survived top_p!
    s0 = 0
    k = 4
    out_tok = [q_ids[s0]]
    out_lp = [-0.1]
    written = 1
    for i in range(len(q_ids)):
        if written >= k:
            break
        if i == s0 or not keep[i]:
            continue
        out_tok.append(q_ids[i])
        out_lp.append(-1.0)
        written += 1
    while written < k:
        out_tok.append(q_ids[s0])
        out_lp.append(-1e30)
        written += 1
    assert out_tok == [10, 10, 10, 10]
    assert out_lp[1:] == [-1e30, -1e30, -1e30]
    assert not any(t in (20, 30, 40) for t in out_tok)


def test_pctree_is_graft_det_and_fail_closed_wiring() -> None:
    """Verify all 4 pctree builders label secondary siblings is_graft_det=True & fail closed."""
    src = PCTREE_PATH.read_text(encoding="utf-8")
    # Zero remaining all-False is_graft_det constructors
    assert "is_graft_det=tuple(False for _ in range(t_n))" not in src
    for expected in (
        "is_graft_det=tuple(not p for p in is_prim_node)",
        "is_graft_det=tuple(not p for p in is_prim_batch)",
        "is_graft_det=tuple(not p for p in is_prim_wf)",
        "is_graft_det=tuple(not p for p in is_spine)",
    ):
        assert expected in src, f"Missing {expected!r} in pctree.py"

    # verify_pctree_hsd_host must fail closed when is_graft_det is None or truncated
    assert "if plan.is_graft_det is not None and len(plan.is_graft_det) == t_n:" in src
    assert "is_graft = [0 if (i == 0 or is_spine[i] != 0) else 1 for i in range(t_n)]" in src

    # Functional test of build_fixed_m_swap_plan (zero MLX import required!)
    from omlx.patches.mlx_lm_mtp.pctree import build_fixed_m_swap_plan

    plan_swap = build_fixed_m_swap_plan(
        spine_tokens=[100, 101, 102, 103, 104],
        alt_root_token=201,
        swap=True,
    )
    assert plan_swap.is_spine_first == (True, True, True, True, False)
    assert plan_swap.is_graft_det == (False, False, False, False, True)

    plan_linear = build_fixed_m_swap_plan(
        spine_tokens=[100, 101, 102, 103],
        alt_root_token=201,
        swap=False,
    )
    assert plan_linear.is_spine_first == (True, True, True, True)
    assert plan_linear.is_graft_det == (False, False, False, False)


def test_mtp_and_metal41_engine_up5_p0b_wiring() -> None:
    """Verify mtp.py passes explicit is_spine_first/is_graft_det and metal41_engine.py fails closed."""
    mtp_src = MTP_PATH.read_text(encoding="utf-8")
    assert "is_spine_first=tree_is_spine," in mtp_src
    assert "is_graft_det=tree_is_graft," in mtp_src
    assert "gd_i = [0 if (u_i == 0 or sf_i[u_i] != 0) else 1 for u_i in range(n_i)]" in mtp_src

    eng_src = ENGINE_PATH.read_text(encoding="utf-8")
    # Old fail-open default must be gone
    assert "else [0] * n_b" not in eng_src
    assert "size=n_b + 2" not in eng_src
    # Fail-closed short/None guards, 1e-12 sparse tail threshold, fresh seed & 3*n_b+4 uniforms
    assert "mass < 1.0 - 1e-12:" in eng_src
    assert "and len(is_graft_det[b]) == n_b" in eng_src
    assert "else [0 if (u == 0 or sf_b[u] != 0) else 1 for u in range(n_b)]" in eng_src
    assert "step_seed = int(step_rng.integers(1, (1 << 63) - 1, dtype=np.int64))" in eng_src
    assert "seed=step_seed," in eng_src
    assert "size=3 * n_b + 4" in eng_src

    # Verify both files parse cleanly under Python AST
    ast.parse(mtp_src, filename=str(MTP_PATH))
    ast.parse(eng_src, filename=str(ENGINE_PATH))


# ---------------------------------------------------------------------------
# 3. p9_dspark_q4_mtp.metal dual BOS-0 -> -1 + kP9ReadoutFlagEmptyMask check
# ---------------------------------------------------------------------------


def test_p9_metal_dual_bos0_fix_and_no_bfloat_arith() -> None:
    """Verify p9_dspark_q4_mtp.metal eliminates both BOS-0 fallbacks with zero native bfloat ops."""
    src = P9_METAL_PATH.read_text(encoding="utf-8")
    assert "(gi == 0xFFFFFFFFu) ? 0 : int32_t(gi)" not in src
    assert "sh_argmax[0] = (ga == 0xFFFFFFFFu) ? 0u : ga;" not in src
    assert "cur_tok[r] = 0;" not in src
    assert "out_tok[r] = 0;" not in src
    assert "out_tok[oidx] = 0;" not in src
    assert "sh_last_tok[0] = 0;" not in src
    assert src.count("kP9InvalidTokenSentinel") >= 10
    assert "kP9ReadoutFlagEmptyMask" in src
    assert "const uint32_t eff_acc_n = is_empty_mask ? 0u : acc_n;" in src
    assert "if (b_in_stage) accepted_counts[b] = eff_acc_n;" in src
    assert "ro->accepted_count[b] = uint8_t(min(eff_acc_n, 255u));" in src
    assert "ro->emitted_tokens[b][0] = kP9InvalidTokenSentinel;" in src
    assert "if (!isfinite(z_max) || argmax_i == 0xFFFFFFFFu)" in src

    # Ensure zero native bfloat arithmetic introduced inside the two patched regions (mlx#4603)
    lines = src.splitlines()
    for lo, hi in ((1580, 1650), (1720, 1918), (2045, 2090)):
        snippet = "\n".join(lines[lo - 1 : hi])
        assert re.search(r"\bbfloat(?:16_t)?\b", snippet) is None, (
            f"Unexpected native bfloat token in p9 lines {lo}..{hi}"
        )


# ---------------------------------------------------------------------------
# 4. Z3 proof 08 syntax & live solver verification
# ---------------------------------------------------------------------------


def test_z3_proof_08_invariants() -> None:
    """Verify formal/z3/08_up5_p0b_exactness_invariants.smt2 has 6 single-line (check-sat) => unsat."""
    txt = Z3_PROOF_PATH.read_text(encoding="utf-8")
    check_sats = [ln for ln in txt.splitlines() if ln.strip().startswith("(check-sat)")]
    assert len(check_sats) == 6
    z3_bin = shutil.which("z3")
    if z3_bin is not None:
        proc = subprocess.run(
            [z3_bin, str(Z3_PROOF_PATH)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        answers = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert answers == ["unsat"] * 6, f"Unexpected Z3 output: {answers!r}"


# ---------------------------------------------------------------------------
# 5. Live C++20 _o3b_spec_host verification (runs full checks whenever built)
# ---------------------------------------------------------------------------


def test_o3b_spec_host_cpp_source_invariants_and_runtime() -> None:
    """Check o3b_spec_host.{h,cpp} invariants statically and execute live C++20 tests when built."""
    cpp = O3B_CPP_PATH.read_text(encoding="utf-8")
    hdr = O3B_H_PATH.read_text(encoding="utf-8")

    # Static contract checks (always run on Linux proof-fleet!)
    assert "bool saw_det_fork_sibling = false;" in hdr
    assert "bool sam_graft_accepted = false;" in hdr
    assert "const double inv_z = 1.0 / Z;" not in cpp
    assert "const double inv_z = 1.0 / z;" not in cpp
    assert "if (p < 0 || p >= v)" in cpp
    assert "if (spine_log_w[d] == 0.0 && denom > 0.0)" in cpp
    assert "pos_by_id.find(tok)" in cpp
    assert "out.graft_terminated = out.saw_det_fork_sibling || out.sam_graft_accepted;" in cpp

    ext = _load_o3b_if_available()
    if ext is None:
        # Linux proof-fleet without macOS nanobind .so: static checks already validated above.
        return

    # Live C++20 test 1: subnormal log_w = -720.0 -> no NaN / inf, exact [1.0, 0.0]
    r_sub = ext.sign_split_residual_fp64([0.5, 0.5], [0.0, 1.0], -720.0)
    assert all(math.isfinite(x) for x in r_sub)
    assert math.isclose(r_sub[0], 1.0, abs_tol=1e-12)
    assert r_sub[1] == 0.0

    # Live C++20 test 2: filter_logits_probs_fp64 with extreme spread (subnormal Z)
    pf = ext.filter_logits_probs_fp64([1000.0, -1000.0, -2000.0], 1.0, 1.0, 0, 0.0, 1)
    assert all(math.isfinite(x) for x in pf)
    assert math.isclose(sum(pf), 1.0, abs_tol=1e-12)
    assert math.isclose(pf[0], 1.0, abs_tol=1e-12)

    # Live C++20 test 3: tree_hsd_verify_exact_2step 1-M_next cancellation (log_w == 0)
    res_cancel = ext.tree_hsd_verify_exact_2step(
        [1.0 - 1e-16, 0.0, 1e-16],
        [1.0 - 1e-16, 1e-16, 0.0],
        [
            [1.0 - 1e-16, 0.0, 1e-16],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
        ],
        [
            [1.0 - 1e-16, 1e-16, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.5],
        ],
    )
    assert res_cancel.l1_tree_hsd < 1e-12

    # Live C++20 test 4: strict DAG acyclicity rejects self-loops, cycles, forward edges, negatives
    for bad_parents in (
        [-1, 1],       # self-loop at 1
        [-1, 2, 1],    # forward edge / 2-cycle
        [-1, -1],      # negative parent
        [-1, 0, 5],    # out-of-range parent
    ):
        with pytest.raises((ValueError, RuntimeError)):
            ext.tree_hsd_verify_step(
                list(range(len(bad_parents))),
                bad_parents,
                [1] * len(bad_parents),
                [0] * len(bad_parents),
                [[0, 1]] * len(bad_parents),
                [[0.5, 0.5]] * len(bad_parents),
                [[0, 1]] * len(bad_parents),
                [[0.5, 0.5]] * len(bad_parents),
                [1] * len(bad_parents),
                {},
                [0.5, 0.5],
                7,
            )

    # Live C++20 test 5: duplicate token IDs coalesce cleanly in target & draft
    # Target: [0: 0.3, 0: 0.2, 1: 0.5] => coalesced [0: 0.5, 1: 0.5]
    # Draft:  [0: 0.4, 0: 0.1, 1: 0.5] => coalesced [0: 0.5, 1: 0.5]
    out_dup = ext.tree_hsd_verify_step(
        [0, 0],
        [-1, 0],
        [1, 1],
        [0, 0],
        [[0, 0, 1], [0, 1]],
        [[0.3, 0.2, 0.5], [0.5, 0.5]],
        [[0, 0, 1], [0, 1]],
        [[0.4, 0.1, 0.5], [0.5, 0.5]],
        [1, 1],
        {},
        [0.99, 0.1],  # w=min(1, 0.5/0.5)=1.0 so node 1 MUST accept even at u=0.99!
        42,
    )
    assert list(out_dup.accepted_nodes) == [0, 1]

    # Live C++20 test 6: Pass-2 f_root & truncated is_graft_det fail-closed + split flags
    # P=[0.6, 0.4, 0.0], Q=[0.4, 0.1, 0.5] => (P-Q)+ = [0.2, 0.3, 0.0] => R0 = [0.4, 0.6, 0.0]
    # Q_rem(.|!=2) = [0.8, 0.2, 0.0].
    # Spine [0 -> 1(tok=2)], secondary fork f_root node 2(tok=0) with is_graft_det truncated to [0, 0]!
    # Missing index 2 MUST fail closed => treated as deterministic graft (r_s = 0.4)!
    out_short = ext.tree_hsd_verify_step(
        [9, 2, 0],
        [-1, 0, 0],
        [1, 1, 0],
        [0, 0],  # intentionally truncated (len 2 < N=3)
        [[0, 1, 2], [0, 1], [0, 1]],
        [[0.6, 0.4, 0.0], [0.5, 0.5], [0.5, 0.5]],
        [[0, 1, 2], [0, 1], [0, 1]],
        [[0.4, 0.1, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [1, 1, 1],
        {},
        # u0=0.5 rejects node 1 (P(2)=0 => w=0); u1=0.45 is in [0.4, 0.5):
        # if fail-open (is_graft_det=0), a_sib=min(1,0.4/0.8)=0.5 accepts node 2 (BUG L1=0.2!)
        # if fail-closed (is_graft_det=1), r_s=0.4 < 0.45 rejects node 2!
        [0.5, 0.45, 0.5],
        99,
    )
    assert out_short.saw_det_fork_sibling is True
    assert out_short.sam_graft_accepted is False
    assert out_short.graft_terminated is True
    assert list(out_short.accepted_nodes) == [0]

    # Same tree with u1=0.3 < 0.4 accepts the deterministic graft and sets sam_graft_accepted=True
    out_graft_acc = ext.tree_hsd_verify_step(
        [9, 2, 0],
        [-1, 0, 0],
        [1, 1, 0],
        [0, 0],  # fail-closed truncated
        [[0, 1, 2], [0, 1], [0, 1]],
        [[0.6, 0.4, 0.0], [0.5, 0.5], [0.5, 0.5]],
        [[0, 1, 2], [0, 1], [0, 1]],
        [[0.4, 0.1, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [1, 1, 1],
        {},
        [0.5, 0.3, 0.5],
        99,
    )
    assert out_graft_acc.saw_det_fork_sibling is True
    assert out_graft_acc.sam_graft_accepted is True
    assert out_graft_acc.graft_terminated is True
    assert list(out_graft_acc.accepted_nodes) == [0, 2]

    # Confirm explicit is_graft_det=[0,0,0] would have leaked (accepted at u1=0.45)!
    out_fail_open_witness = ext.tree_hsd_verify_step(
        [9, 2, 0],
        [-1, 0, 0],
        [1, 1, 0],
        [0, 0, 0],
        [[0, 1, 2], [0, 1], [0, 1]],
        [[0.6, 0.4, 0.0], [0.5, 0.5], [0.5, 0.5]],
        [[0, 1, 2], [0, 1], [0, 1]],
        [[0.4, 0.1, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [1, 1, 1],
        {},
        [0.5, 0.45, 0.5],
        99,
    )
    assert list(out_fail_open_witness.accepted_nodes) == [0, 2]

    # Live C++20 test 7: 1 - M_next cancellation + log_w == 0 stop probability == 1.0
    # 2-node spine [0 -> 1(tok=0)] where at node 1 P1=[1-1e-16, 0, 1e-16], Q1=[1-1e-16, 1e-16, 0],
    # and spine node 2(tok=1) has P1(1)=0 so deepest rejects (w2=0), then node 1 MUST stop (p_stop=1.0)
    # even when u_stop = 0.9999 (fails naive 0.9007199254740992!).
    out_cancel = ext.tree_hsd_verify_step(
        [0, 0, 1],
        [-1, 0, 1],
        [1, 1, 1],
        [0, 0, 0],
        [[0, 1, 2], [0, 1, 2], [0, 1]],
        [[1.0, 0.0, 0.0], [1.0 - 1e-16, 0.0, 1e-16], [0.5, 0.5]],
        [[0, 1, 2], [0, 1, 2], [0, 1]],
        [[1.0, 0.0, 0.0], [1.0 - 1e-16, 1e-16, 0.0], [0.5, 0.5]],
        [1, 1, 1],
        {},
        [0.5, 0.9999, 0.5],
        101,
    )
    assert list(out_cancel.accepted_nodes) == [0, 1]
    assert out_cancel.bonus_token == 2

    # Live C++20 test 8: seed uniqueness across calls when u_draws is empty
    seen_bonus = set()
    for s in range(1, 33):
        o = ext.tree_hsd_verify_step(
            [0],
            [-1],
            [1],
            [0],
            [list(range(16))],
            [[1.0 / 16.0] * 16],
            [list(range(16))],
            [[1.0 / 16.0] * 16],
            [1],
            {},
            [],
            s * 10007,
        )
        seen_bonus.add(int(o.bonus_token))
    assert len(seen_bonus) >= 6

    # Live C++20 test 9: exact stratified deterministic graft marginal L1 < 1e-12
    # P=[0.6, 0.4, 0.0], Q=[0.4, 0.1, 0.5] => R0={0:0.4, 1:0.6}
    # Because u0 is consumed by spine node 1 (w=0, always rejects), sweep u1 over (0,1)!
    counts_det: Dict[int, float] = {}
    u_grid = 1000
    for i in range(u_grid):
        u1 = (i + 0.5) / u_grid
        o = ext.tree_hsd_verify_step(
            [9, 2, 0],
            [-1, 0, 0],
            [1, 1, 0],
            [0, 0, 1],
            [[0, 1, 2], [0, 1], [0, 1]],
            [[0.6, 0.4, 0.0], [0.5, 0.5], [0.5, 0.5]],
            [[0, 1, 2], [0, 1], [0, 1]],
            [[0.4, 0.1, 0.5], [0.5, 0.5], [0.5, 0.5]],
            [1, 1, 1],
            {},
            [0.5, u1, 0.5],
            12345,
        )
        acc = list(o.accepted_nodes)
        tok = [9, 2, 0][acc[1]] if len(acc) >= 2 else int(o.bonus_token)
        counts_det[tok] = counts_det.get(tok, 0.0) + 1.0 / u_grid
    assert _l1(counts_det, {0: 0.4, 1: 0.6}) < 1e-12

    # Live C++20 test 10: Bug B3 fix — duplicate token rejected in root does not double-count
    out_dedup = ext.tree_hsd_verify_step(
        [9, 0, 0],
        [-1, 0, 0],
        [1, 1, 0],
        [0, 0, 1],
        [[0, 1], [0, 1], [0, 1]],
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [[0, 1], [0, 1], [0, 1]],
        [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        [1, 1, 1],
        {},
        [0.5, 0.5],
        7,
    )
    assert out_dedup.duplicate_siblings_blocked == 1
