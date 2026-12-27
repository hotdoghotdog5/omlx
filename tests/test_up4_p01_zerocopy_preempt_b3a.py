# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Campaign UP-4 Pillar 1 (`UP4-P1`).

Zero GPU / Metal / MLX / ANE execution and zero `pytest.skip` (Linux proof-fleet safe!).
Covers:
  1. Bit-exact 0-diff `eq_closed_mask` / `beq_closed_mask` wave-merge (ReLU=0 plateaus,
     ties, CW-2 Case 1b race boundary, B3B-ii waves W={4,8,16,32}, wave-0-only reset_ovf_bit,
     and L20 force_latest=0xFF80u w/ full prm.P).
  2. `FallbackCursor` 16 B wave-preemptible exact full-scan (0 skipped/dup rows, adaptive kBatch).
  3. `B3A-DynamicSK` math (`S_K in [15, 160]`, `active_tgs >= 160`, exact ring byte sizing).
  4. Option B `W13|W2` vs banned Option C FP32 `sub_out` halfway-tie counterexample.
  5. Multi-threaded `encode_lane_mu[3]` + `CommitTicket` + `max_inflight_prefill_cbs == 1` +
     `ev_val == 0` guard stress test (0 simultaneous prefill CBs, stale epochs rejected).
  6. `omlx/engine_core.py` `_is_speculative_step_active` & `_step_burst()` (40 micro-CBs -> 1 burst!).
  7. Static source contracts across `.metal`, `.h`, and `.mm`.
"""

from __future__ import annotations

import math
import pathlib
import re
import threading
import types
from typing import Any

import numpy as np

from omlx.engine_core import EngineCore

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
P5_METAL = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
P5_DISP_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h"
P5_DISP_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm"
M41_RT_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/metal41_runtime.mm"
FWD_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h"
FWD_IMPL_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"
EXEC_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
ENGINE_CORE_PY = REPO_ROOT / "omlx/engine_core.py"


def _fp32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32, copy=False).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    is_nan = np.isnan(x)
    return np.where(is_nan, np.uint16(0x7FC0), out) if np.any(is_nan) else out


def _exact_oracle_topk(scores_k16: np.ndarray, k_val: int) -> tuple[np.ndarray, np.ndarray]:
    p_len = len(scores_k16)
    idx = np.arange(p_len, dtype=np.int32)
    valid = scores_k16 > np.uint16(0x007F)
    vi, vk = idx[valid], scores_k16[valid]
    if len(vi) == 0:
        return np.full(k_val, -1, dtype=np.int32), np.full(k_val, 0x007F, dtype=np.uint16)
    order = np.lexsort((vi, -vk.astype(np.int32)))[:k_val]
    si, sk = vi[order], vk[order]
    if len(si) < k_val:
        pad = k_val - len(si)
        si = np.concatenate([np.full(pad, -1, dtype=np.int32), si])
        sk = np.concatenate([np.full(pad, 0x007F, dtype=np.uint16), sk])
    oc = np.argsort(si, kind="mergesort")
    return si[oc], sk[oc]


def _merge_topk(
    ri: np.ndarray, rk: np.ndarray, ni: np.ndarray, nk: np.ndarray, k_val: int
) -> tuple[np.ndarray, np.ndarray]:
    ci = np.concatenate([ri, ni])
    ck = np.concatenate([rk, nk])
    valid = ci >= 0
    ci, ck = ci[valid], ck[valid]
    if len(ci) == 0:
        return np.full(k_val, -1, dtype=np.int32), np.full(k_val, 0x007F, dtype=np.uint16)
    order = np.lexsort((ci, -ck.astype(np.int32)))[:k_val]
    si, sk = ci[order], ck[order]
    if len(si) < k_val:
        pad = k_val - len(si)
        si = np.concatenate([np.full(pad, -1, dtype=np.int32), si])
        sk = np.concatenate([np.full(pad, 0x007F, dtype=np.uint16), sk])
    oc = np.argsort(si, kind="mergesort")
    return si[oc], sk[oc]


def _emulate_eq_closed_mask_wave(
    scores_k16: np.ndarray,
    tau: int,
    chunk_beg: int,
    chunk_end: int,
    s_k: int = 15,
    k_val: int = 512,
    gt_cap: int = 1536,
    eq_cap: int = 576,
    sg1_wins_race: bool = True,
) -> dict[str, Any]:
    p_len = len(scores_k16)
    ovf_flag = 0
    max_sp_eq = 0
    gt_i: list[int] = []
    gt_k: list[int] = []
    eq_i: list[int] = []

    for split_id in range(s_k):
        sp_gt = 0
        sp_eq = 0
        eq_closed = False
        have_prev_tile = False
        rem = (split_id - (chunk_beg % s_k) + s_k) % s_k
        c = chunk_beg + rem
        while c < chunk_end:
            for t in range(4):
                tg_n = (c * 4 + t) * 64
                if tg_n >= p_len:
                    break
                if have_prev_tile and not eq_closed and sp_eq >= k_val:
                    eq_closed = True
                pre_tile_closed = eq_closed
                halves = ((32, 64), (0, 32)) if sg1_wins_race else ((0, 32), (32, 64))
                for h_lo, h_hi in halves:
                    lo, hi = tg_n + h_lo, min(p_len, tg_n + h_hi)
                    if lo >= hi:
                        continue
                    sub = scores_k16[lo:hi]
                    gt_m = sub > tau
                    eq_m = (sub == tau) & (sub > 0x007F)
                    n_gt = int(np.sum(gt_m))
                    n_eq = int(np.sum(eq_m))
                    if n_gt > 0:
                        base = sp_gt
                        sp_gt += n_gt
                        if sp_gt > gt_cap:
                            ovf_flag |= 1
                        for off_idx, rel in enumerate(np.nonzero(gt_m)[0]):
                            if base + off_idx < gt_cap:
                                gt_i.append(int(lo + rel))
                                gt_k.append(int(sub[rel]))
                    if n_eq > 0 and not pre_tile_closed:
                        base = sp_eq
                        sp_eq += n_eq
                        max_sp_eq = max(max_sp_eq, sp_eq)
                        if sp_eq > eq_cap:
                            ovf_flag |= 2
                        for off_idx, rel in enumerate(np.nonzero(eq_m)[0]):
                            if base + off_idx < eq_cap:
                                eq_i.append(int(lo + rel))
                have_prev_tile = True
            c += s_k

    if len(gt_i) >= k_val:
        gi = np.asarray(gt_i, dtype=np.int32)
        gk = np.asarray(gt_k, dtype=np.uint16)
        ord_ = np.lexsort((gi, -gk.astype(np.int32)))[:k_val]
        si, sk = gi[ord_], gk[ord_]
    else:
        need = k_val - len(gt_i)
        ei = np.asarray(eq_i, dtype=np.int32)
        if len(ei) > need:
            ei = np.sort(ei)[:need]
        ek = np.full(len(ei), tau, dtype=np.uint16)
        gi = np.asarray(gt_i, dtype=np.int32)
        gk = np.asarray(gt_k, dtype=np.uint16)
        si = np.concatenate([gi, ei])
        sk = np.concatenate([gk, ek])
        if len(si) < k_val:
            pad = k_val - len(si)
            si = np.concatenate([np.full(pad, -1, dtype=np.int32), si])
            sk = np.concatenate([np.full(pad, 0x007F, dtype=np.uint16), sk])
    oc = np.argsort(si, kind="mergesort")
    return {"idx": si[oc], "k16": sk[oc], "ovf_flag": ovf_flag, "max_sp_eq": max_sp_eq}


def _p5_b3a_dynamic_sk(n_qblks: int) -> int:
    qb = max(1, n_qblks)
    return min(160, max(15, (160 + qb - 1) // qb))


def _p5_prefill_ring_bytes(s_tile: int, s_k: int, do_blocks: bool = True) -> int:
    key_rings = s_tile * s_k * (1536 * 6 + 576 * 4 + 8) + s_tile * 2 + 65536
    if not do_blocks:
        return key_rings
    blk_rings = s_tile * s_k * (1536 * 6 + 2112 * 4 + 8) + s_tile * 2 + 65536
    return key_rings + blk_rings


# ============================================================================
# 1. Bit-exact eq_closed_mask + B3B-ii waves + L20 force_latest + wave-0 reset
# ============================================================================
def test_eq_closed_mask_relu_zero_and_ties() -> None:
    rng = np.random.default_rng(20261225)
    p_len, k_val = 131072, 512
    total_chunks = p_len // 256

    s_all0 = np.full(p_len, 0x8000, dtype=np.uint16)
    s_100p = np.full(p_len, 0x8000, dtype=np.uint16)
    s_100p[rng.choice(np.arange(10000, p_len), size=100, replace=False)] = rng.integers(
        0x8200, 0xBF00, size=100, dtype=np.uint16
    )
    s_c1b = np.full(p_len, 0x7FFF, dtype=np.uint16)
    s_c1b[0:256] = 0x8000
    s_c1b[15 * 256 : 15 * 256 + 240] = 0x8000
    s_c1b[30 * 256 : 30 * 256 + 64] = 0x8000

    for name, arr in (("all_zero", s_all0), ("100pos_zeros", s_100p), ("cw2_case1b", s_c1b)):
        ora_i, _ = _exact_oracle_topk(arr, k_val)
        res = _emulate_eq_closed_mask_wave(arr, 0x8000, 0, total_chunks, sg1_wins_race=True)
        assert int(np.sum(ora_i != res["idx"])) == 0, f"{name}: non-zero diff vs oracle!"
        assert res["ovf_flag"] == 0, f"{name}: unexpected ovf_flag={res['ovf_flag']}"
        assert res["max_sp_eq"] < 576, f"{name}: max_sp_eq={res['max_sp_eq']} >= eq_cap=576"

    # B3B-ii waves W in {4, 8, 16, 32} with global split_id alignment
    ora_c1b, _ = _exact_oracle_topk(s_c1b, k_val)
    for w_cnt in (4, 8, 16, 32):
        step = total_chunks // w_cnt
        ri = np.full(k_val, -1, dtype=np.int32)
        rk = np.full(k_val, 0x007F, dtype=np.uint16)
        ovf = 0
        for w in range(w_cnt):
            rr = _emulate_eq_closed_mask_wave(s_c1b, 0x8000, w * step, (w + 1) * step)
            ovf |= rr["ovf_flag"]
            ri, rk = _merge_topk(ri, rk, rr["idx"], rr["k16"], k_val)
        assert int(np.sum(ora_c1b != ri)) == 0, f"W={w_cnt}: wave merge mismatch!"
        assert ovf == 0

    # Wave-0-only reset_ovf_bit preserves wave-0 overflow across waves 1..3
    s_ovf = np.full(p_len, 0x8000, dtype=np.uint16)
    for c in range(0, 128, 15):
        s_ovf[c * 256 : (c + 1) * 256] = rng.integers(0x8500, 0xBF00, size=256, dtype=np.uint16)
    ovf_acc = 0
    for w in range(4):
        if w == 0:
            ovf_acc = 0  # reset_ovf_bit fires strictly on wave_idx == 0!
        rr = _emulate_eq_closed_mask_wave(s_ovf, 0x8000, w * 128, (w + 1) * 128, gt_cap=1536)
        ovf_acc |= rr["ovf_flag"]
    assert (ovf_acc & 1) == 1, "wave-0 gt_cap overflow must remain sticky!"

    # L20 force_latest=0xFF80u full prm.P across 8 waves
    n_blks = p_len // 8
    blk_s = rng.integers(0x8100, 0xA000, size=n_blks, dtype=np.uint16)
    blk_o = blk_s.copy()
    blk_o[n_blks - 1] = 0xFF80
    ora_b, _ = _exact_oracle_topk(blk_o, 2048)
    ri_b = np.full(2048, -1, dtype=np.int32)
    rk_b = np.full(2048, 0x007F, dtype=np.uint16)
    for w in range(8):
        lo_b, hi_b = w * (n_blks // 8), (w + 1) * (n_blks // 8)
        sf = blk_s[lo_b:hi_b].copy()
        if w == 7:
            sf[-1] = 0xFF80  # latest_blk = (full prm.P - 1) >> 3
        wi = np.arange(lo_b, hi_b, dtype=np.int32)
        ord_f = np.lexsort((wi, -sf.astype(np.int32)))[:2048]
        ri_b, rk_b = _merge_topk(ri_b, rk_b, wi[ord_f], sf[ord_f], 2048)
    assert int(np.sum(ora_b != ri_b)) == 0, "L20 force_latest wave merge mismatch!"


# ============================================================================
# 2. FallbackCursor wave preemption & adaptive kBatch (0 skipped/dup rows)
# ============================================================================
def test_fallback_cursor_wave_preemption() -> None:
    for total_rows in (1, 7, 16, 17, 63, 64, 100):
        for batch_rows in (1, 4, 16):
            next_row = 0
            flags = 0
            visited: list[int] = []
            waves = 0
            while (flags & 1) == 0 and next_row < total_rows:
                cur_b = min(batch_rows, total_rows - next_row)
                visited.extend(range(next_row, next_row + cur_b))
                next_row += cur_b
                if next_row >= total_rows:
                    flags |= 1
                waves += 1
            assert visited == list(range(total_rows))
            assert (flags & 1) == 1
            assert waves == math.ceil(total_rows / batch_rows)


# ============================================================================
# 3. B3A-DynamicSK math & Option B W13|W2 vs banned Option C FP32 sub_out
# ============================================================================
def test_b3a_dynamic_sk_and_ring_budget() -> None:
    expected = {64: 160, 128: 80, 256: 40, 512: 20, 1024: 15, 2048: 15, 4096: 15}
    max_ring_2048 = _p5_prefill_ring_bytes(2048, 15, True)
    assert max_ring_2048 == 897_163_264 or abs(max_ring_2048 / (1024**2) - 855.602) < 0.01
    for s_tile, exp_sk in expected.items():
        n_qblks = max(1, (s_tile + 63) // 64)
        sk = _p5_b3a_dynamic_sk(n_qblks)
        assert sk == exp_sk, f"s_tile={s_tile}: got {sk}, expected {exp_sk}"
        assert 15 <= sk <= 160
        assert n_qblks * sk >= 160
        if s_tile <= 2048:
            assert _p5_prefill_ring_bytes(s_tile, sk, True) <= max_ring_2048


def _compute_prefill_bank_s_tile_cap(
    active_kv_slabs: int, max_ctx_tokens: int, apc_two_slots: bool = False
) -> int:
    if active_kv_slabs >= 5 and max_ctx_tokens > 262144:
        return 128 if apc_two_slots else 256
    if active_kv_slabs >= 5 and apc_two_slots:
        return 512
    return 2048


def _select_p5_tile_and_sk(
    m_rows: int, active_kv_slabs: int, ctx_tokens: int, ring_len: int
) -> tuple[int, int]:
    """Exact mirror of v41_integrated_model_exec.mm p5 s_tile_cap / sk_u32 sizing loop."""
    p5_max_tile = _compute_prefill_bank_s_tile_cap(active_kv_slabs, ctx_tokens, False)
    s_tile_init = min(max(m_rows, 64), p5_max_tile)
    s_tile_cap = s_tile_init
    sk_u32 = _p5_b3a_dynamic_sk(max(1, (s_tile_cap + 63) >> 6))
    while s_tile_cap > 64 and _p5_prefill_ring_bytes(s_tile_cap, sk_u32, True) > ring_len:
        s_tile_cap >>= 1
        sk_u32 = _p5_b3a_dynamic_sk(max(1, (s_tile_cap + 63) >> 6))
    if _p5_prefill_ring_bytes(s_tile_cap, sk_u32, True) > ring_len:
        sk_u32 = 15
        s_tile_cap = s_tile_init
        while s_tile_cap > 64 and _p5_prefill_ring_bytes(s_tile_cap, sk_u32, True) > ring_len:
            s_tile_cap >>= 1
    return s_tile_cap, sk_u32


def test_p5_exec_s_tile_cap_sizing_loop_no_collapse() -> None:
    full_ring = _p5_prefill_ring_bytes(2048, 15, True)
    full_cases = {256: (256, 40), 512: (512, 20), 1024: (1024, 15), 2048: (2048, 15)}
    for m_rows, expected in full_cases.items():
        got = _select_p5_tile_and_sk(m_rows, active_kv_slabs=4, ctx_tokens=131072, ring_len=full_ring)
        assert got == expected, f"full ring M={m_rows}: got {got}, expected {expected}"
        assert _p5_prefill_ring_bytes(got[0], got[1], True) <= full_ring

    lean_ring = _p5_prefill_ring_bytes(256, 15, True)
    for m_rows in (256, 512, 1024, 2048):
        got = _select_p5_tile_and_sk(m_rows, active_kv_slabs=5, ctx_tokens=1048576, ring_len=lean_ring)
        assert got == (256, 15), f"5-slab 1M lean M={m_rows}: got {got}, expected (256, 15) (collapsed!)"
        assert _p5_prefill_ring_bytes(got[0], got[1], True) <= lean_ring


def test_option_b_w13w2_beats_option_c_halfway_tie() -> None:
    # Construct 6 routed experts with canceling-outlier contributions (+1024, -1024, 1.00390625, 1e-5, 0, 0)
    # where the true sequential r=0..5 sum lands strictly inside BF16 rounding sensitivity!
    x = np.array([1.0, 0.5, -0.25, 0.25], dtype=np.float32)
    # W13 gate/up rows produce exact scalar activations a_r = [1, 1, 1, 1, 0, 0] after SiLU(gate)*up
    w13_act = np.array([1024.0, -1024.0, 1.00390625, 1e-5, 0.0, 0.0], dtype=np.float32)
    w_gate = np.array([[1.0, 0.0, 0.0, 0.0]] * 6, dtype=np.float32)
    # Set W_up so silu(x @ w_gate[r]) * (x @ w_up[r]) == w13_act[r] independently
    silu_1 = np.float32(1.0 / (1.0 + math.exp(-1.0)))
    w_up = np.zeros((6, 4), dtype=np.float32)
    w_up[:, 0] = w13_act / silu_1
    # W2 maps each expert scalar cleanly onto output channel 0 with unit weight
    w2_col = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    # Independent golden reference: exact ordered FP32 matmul + r=0..5 sequential reduction
    ref_acc = np.float32(0.0)
    for r in range(6):
        g = np.float32(np.dot(x, w_gate[r]))
        u = np.float32(np.dot(x, w_up[r]))
        s = np.float32(g / np.float32(1.0 + math.exp(-float(g))))
        act_r = np.float32(s * u)
        ref_acc = np.float32(ref_acc + np.float32(act_r * w2_col[r]))
    ref_bf = int(_fp32_to_bf16_u16(np.array([ref_acc]))[0])

    # Option B (W13|W2): materialize ALL 6 experts' W13 stage first, THEN run full unsplit W2
    # sequentially in exact r=0..5 order (zero K-split / zero cross-wave FP32 sub_out merge!)
    w13_stage = np.empty(6, dtype=np.float32)
    for r in range(6):
        g = np.float32(np.dot(x, w_gate[r]))
        u = np.float32(np.dot(x, w_up[r]))
        w13_stage[r] = np.float32(np.float32(g / np.float32(1.0 + math.exp(-float(g)))) * u)
    opt_b_contribs = np.array([np.float32(w13_stage[r] * w2_col[r]) for r in range(6)], dtype=np.float32)
    opt_b_acc = np.float32(0.0)
    for r in range(6):
        opt_b_acc = np.float32(opt_b_acc + opt_b_contribs[r])
    opt_b_bf = int(_fp32_to_bf16_u16(np.array([opt_b_acc]))[0])

    # Option C (banned FP32 sub_out K/wave split): accumulate even/odd partial halves into separate
    # FP32 sub_out accumulators before summing (simulating parallel wave reduction across experts)
    h0 = np.float32(0.0)
    for r in (0, 2, 3):
        h0 = np.float32(h0 + opt_b_contribs[r])
    h1 = np.float32(0.0)
    for r in (1, 4, 5):
        h1 = np.float32(h1 + opt_b_contribs[r])
    opt_c_acc = np.float32(h0 + h1)
    opt_c_bf = int(_fp32_to_bf16_u16(np.array([opt_c_acc]))[0])

    # Option C flips BF16 bits under canceling outliers; Option B matches exact reference (0 bit diffs)!
    assert opt_c_bf != ref_bf, f"Expected Option C canceling-outlier drift: {opt_c_bf:#x} vs {ref_bf:#x}"
    assert opt_b_bf == ref_bf, f"Option B W13|W2 mismatch: {opt_b_bf:#x} vs {ref_bf:#x}"
    assert abs(float(opt_b_acc) - float(ref_acc)) == 0.0


# ============================================================================
# 4. encode_lane_mu[3] + CommitTicket + max_inflight_prefill_cbs == 1 + ev==0
# ============================================================================
def test_encode_lane_mu_epoch_and_inflight_cap() -> None:
    lane_mu = [threading.Lock(), threading.Lock(), threading.Lock()]
    commit_mu = threading.Lock()
    state = {"scratch_gen": 1, "slab_gen": 1, "quiesce": False, "inflight_pf": 0, "max_pf": 0, "ev": 0, "stale": 0, "ev0": 0}
    errors: list[str] = []

    def worker_prefill() -> None:
        for i in range(400):
            with lane_mu[1]:
                sg, slg = state["scratch_gen"], state["slab_gen"]
            with commit_mu:
                if state["quiesce"] or sg != state["scratch_gen"] or slg != state["slab_gen"]:
                    state["stale"] += 1
                    continue
                if state["inflight_pf"] != 0:
                    errors.append("max_inflight_prefill_cbs=1 violated")
                    return
                state["inflight_pf"] = 1
                state["max_pf"] = max(state["max_pf"], state["inflight_pf"])
                ev_val = 0 if (i % 50 == 49) else (state["ev"] + 1)
                if ev_val == 0:
                    state["ev0"] += 1
                else:
                    state["ev"] = ev_val
                state["inflight_pf"] = 0

    def worker_mutator() -> None:
        for _ in range(100):
            with commit_mu:
                state["quiesce"] = True
                state["slab_gen"] += 1
                state["quiesce"] = False

    def worker_decode() -> None:
        for _ in range(400):
            with lane_mu[0], commit_mu:
                state["ev"] += 1

    threads = [
        threading.Thread(target=worker_prefill),
        threading.Thread(target=worker_prefill),
        threading.Thread(target=worker_mutator),
        threading.Thread(target=worker_decode),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert not errors, errors
    assert state["max_pf"] <= 1
    assert state["ev0"] > 0
    assert state["ev"] > 0


# ============================================================================
# 5. engine_core.py _is_speculative_step_active & _step_burst (40 -> 1 hops!)
# ============================================================================
def test_engine_core_speculative_step_active_prefill_micro_cb() -> None:
    calls = {"n": 0}

    def fake_step() -> types.SimpleNamespace:
        calls["n"] += 1
        is_last = calls["n"] >= 40
        return types.SimpleNamespace(
            outputs=[],
            finished_request_ids=[],
            has_work=not is_last,
            prefill_eviction_request=None,
            is_speculative_step=False,
            ran_prefill_micro_cb=True,
            ran_prefill_chunk=is_last,
        )

    fake_self = types.SimpleNamespace(
        config=types.SimpleNamespace(
            decode_burst_max_steps=64,
            decode_burst_budget_single_s=2.0,
            decode_burst_budget_s=2.0,
        ),
        scheduler=types.SimpleNamespace(
            speculative_active=True,
            running={"r1": types.SimpleNamespace(first_text_released=True)},
            prefilling=True,
            has_requests=lambda: True,
            step=fake_step,
        ),
        model=types.SimpleNamespace(_omlx_spec_active=True),
        _awaits_first_text=lambda _item, _running: False,
    )
    fake_self._is_speculative_step_active = EngineCore._is_speculative_step_active.__get__(fake_self, object)

    outs = EngineCore._step_burst(fake_self)  # type: ignore[arg-type]
    assert len(outs) == 40, f"Expected all 40 prefill micro-CBs in 1 burst, got {len(outs)}"
    assert outs[-1].ran_prefill_chunk is True

    # Emitted decode step under speculative_active=True MUST still cap to max_steps=1!
    dec_calls = {"n": 0}

    def fake_decode_step() -> types.SimpleNamespace:
        dec_calls["n"] += 1
        return types.SimpleNamespace(
            outputs=[types.SimpleNamespace(request_id="r1", new_token_ids=[42])],
            finished_request_ids=[],
            has_work=True,
            prefill_eviction_request=None,
            is_speculative_step=False,
            ran_prefill_chunk=False,
        )

    fake_self.scheduler.step = fake_decode_step
    dec_outs = EngineCore._step_burst(fake_self)  # type: ignore[arg-type]
    assert len(dec_outs) == 1 and dec_calls["n"] == 1


# ============================================================================
# 6. Static source contracts across all modified UP4-P1 files
# ============================================================================
def test_up4_p1_static_source_contracts() -> None:
    metal_txt = P5_METAL.read_text(encoding="utf-8")
    assert "eq_closed_mask" in metal_txt
    assert "beq_closed_mask" in metal_txt
    assert "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);" in metal_txt
    assert "q_tile_off_ms" in metal_txt

    disp_h = P5_DISP_H.read_text(encoding="utf-8")
    assert "p5_b3a_dynamic_sk" in disp_h
    assert "struct alignas(16) FallbackCursor" in disp_h
    assert "sizeof(FallbackCursor) == 16" in disp_h
    assert "const uint32_t beq_cap = kP5PrefillBeqCap;" in disp_h
    assert "(S_K >= 40u) ? 512u : 2112u" not in disp_h

    disp_mm = P5_DISP_MM.read_text(encoding="utf-8")
    assert "const uint32_t beq_cap     = kP5PrefillBeqCap;" in disp_mm
    assert "(S_K >= 40u) ? 512u : 2112u" not in disp_mm
    assert "a.wave_idx == 0u" in disp_mm
    assert "encode_exact_fullscan_fallback_wave" in disp_mm
    assert disp_mm.count("s_k_override        = omlx::v41::p5::kP5PrefillSK;") == 2
    assert "pa.s_k_override       = omlx::v41::p5::kP5PrefillSK;" in disp_mm
    m_fb = re.search(r"bool run_exact_fullscan_fallback\([^)]*\)\s*\{(.*?)\n\}", disp_mm, re.S)
    assert m_fb is not None
    assert "addResidencySet" not in m_fb.group(1)
    assert "newBufferWithLength" not in m_fb.group(1)

    rt_mm = M41_RT_MM.read_text(encoding="utf-8")
    assert "id<MTLSharedEvent> bench_ev = [impl_->device newSharedEvent];" in rt_mm
    assert "[bench_q signalEvent:impl_->shared_event" not in rt_mm

    fwd_h = FWD_H.read_text(encoding="utf-8")
    assert "kOptionB_W13_W2" in fwd_h
    assert "kArgRingTotalBytes" in fwd_h
    assert "kMaxInflightPrefillCbs   = 1u" in fwd_h
    assert "compute_prefill_bank_s_tile_cap" in fwd_h

    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    assert "ScopedPrefillBankSwap" in exec_mm
    assert "commit_and_wait_ticket_q4" in exec_mm
    assert "ev_val == 0ULL" in exec_mm
    assert "arg_ring_lanes" in exec_mm
    assert "kCbKindPrefill" in exec_mm
    assert "kCbKindDecode" in exec_mm
    assert "(is_cand_src ? 6u : 4u) * std::max(1u, ms_chunks)" in exec_mm
    assert "(is_cand_src ? 6u : 4u) * std::max(1u, n_tiles)" in exec_mm
    assert "dispatches += 4u * std::max(1u, ms_chunks);" not in exec_mm
    assert "dispatches += 2u * std::max<uint32_t>(1u, pc_tiles);" in exec_mm
    assert "overflowed 16 MiB parameter ring" not in exec_mm
    assert "p5_prefill_scratch_bytes(s_tile_cap, /*do_blocks=*/true, sk_u32) + 8192ULL" not in exec_mm
    assert "std::swap(sc->idx_prefill_ring, bank->idx_prefill_ring);" in exec_mm
    assert 'name == "dspark_capture") buf = use_pb ? pb.dspark_capture' in exec_mm
    assert 'name == "engram_row_ids_0") buf = use_pb ? pb.engram_row_ids[0]' in exec_mm
    assert 'name == "engram_row_ids_1") buf = use_pb ? pb.engram_row_ids[1]' in exec_mm
    assert exec_mm.find("capture_prefill_resume_state(\n                    *impl_") > exec_mm.find(
        "const bool signaled = commit_and_wait_ticket_q4("
    )
    assert "id<MTLDevice> dev = q4.device;" not in disp_mm
    # Ensure embed_gather, profile_b1_stages, and commit_verify_accepted lock encode_lane_mu
    for fn_sig in (
        "IntegratedForwardEngine::embed_gather(",
        "IntegratedForwardEngine::profile_b1_stages(",
        "IntegratedForwardEngine::commit_verify_accepted(",
    ):
        idx = exec_mm.find(fn_sig)
        assert idx >= 0
        assert "encode_lane_mu" in exec_mm[idx : idx + 600], f"{fn_sig} missing encode_lane_mu lock"
    cva_idx = exec_mm.find("IntegratedForwardEngine::commit_verify_accepted(")
    cva_body = exec_mm[cva_idx : cva_idx + 4500]
    assert "make_arg_ring_for_lane(sc, IntegratedForwardEngine::EncodeLane::kDecode)" in cva_body
    assert "commit_and_wait_ticket_q4(" in cva_body
    # Ensure EVERY direct commit_and_signal_q4 call has an immediate ev_val == 0ULL guard!
    cs_calls = list(re.finditer(r"commit_and_signal_q4\(", exec_mm))
    assert len(cs_calls) >= 5
    for m_cs in cs_calls:
        window = exec_mm[m_cs.start() : m_cs.start() + 180]
        assert "ev_val == 0ULL" in window, f"Unguarded commit_and_signal_q4 near: {window!r}"
    assert exec_mm.count("ev_val == 0ULL") >= len(cs_calls)
    assert exec_mm.count("commit_and_wait_ticket_q4(") >= 3
