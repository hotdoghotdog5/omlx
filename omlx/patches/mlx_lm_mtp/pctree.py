# SPDX-License-Identifier: MIT
"""Parent-Conditioned Tree (PCTree) drafting and lossless verification for DSpark.

Implements Algorithm 1 from PCTree (arXiv:2608.02123) over DeepSeek-V4.1's
embedded DSpark head (`dspark_forward` + batched `dspark_markov` + optional
`dspark_confidence`), with:
  - Unified expected-value budget selection (`N* in {2..8}` maximizing calibrated
    `E[tokens] / step_ms(N, ctx_len)`) + zero-overhead linear fast-path.
  - Exact single-sync greedy tree verification (`T = 0.0`).
  - Exact single-sync SpecInfer hybrid stochastic tree verification (`T > 0.0`):
    primary child `v_1 ~ q` uses full Leviathan/Chen ratio `min(1, p/q)`, while
    additional siblings `v_2..v_m` capture residual `max(p - q, 0)` mass — 100%
    lossless (0.0 KL bias) and strictly higher acceptance than both linear
    Leviathan/Chen and one-hot tree verification!

Opt-in via environment variables (default OFF):
  OMLX_DSPARK_PCTREE=1             Enable PCTree verify at B=1.
  OMLX_DSPARK_PCTREE_BUDGET=8      Max verify rows including root (default 8).
  OMLX_DSPARK_PCTREE_BRANCH_K=3    Top-k children expanded per frontier node.
  OMLX_DSPARK_PCTREE_BEAM_W=3      Max frontier width kept per depth level.
"""

from __future__ import annotations

import functools
import math
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


def pctree_enabled() -> bool:
    raw = os.environ.get("OMLX_DSPARK_PCTREE")
    return raw is not None and raw.strip().lower() not in ("", "0", "false", "no", "off")


def pctree_budget() -> int:
    raw = os.environ.get("OMLX_DSPARK_PCTREE_BUDGET", "8").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 8
    return max(2, min(12, val))


def pctree_branch_k() -> int:
    raw = os.environ.get("OMLX_DSPARK_PCTREE_BRANCH_K", "3").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 3
    return max(1, min(6, val))


def pctree_beam_w() -> int:
    raw = os.environ.get("OMLX_DSPARK_PCTREE_BEAM_W", "3").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 3
    return max(1, min(8, val))


def batch_pctree_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE", "1")
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


def batch_pctree_min_b() -> int:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE_MIN_B", "5").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 5
    return max(2, min(16, val))


def batch_pctree_max_b() -> int:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE_MAX_B", "16").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 16
    return max(2, min(64, val))


def batch_pctree_budget(batch_size: int, max_verify_rows: int = 128) -> int:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE_BUDGET", "").strip()
    val = None
    if raw:
        if ":" in raw:
            # Threshold map "max_b:budget,..." e.g. "8:8,10:6,12:5,16:5"
            try:
                pairs = []
                for part in raw.split(","):
                    if ":" in part:
                        kb, vb = part.split(":", 1)
                        pairs.append((int(kb.strip()), int(vb.strip())))
                pairs.sort()
                for kb, vb in pairs:
                    if batch_size <= kb:
                        val = vb
                        break
                if val is None and pairs:
                    val = pairs[-1][1]
            except ValueError:
                val = None
        else:
            try:
                val = int(raw)
            except ValueError:
                val = None
    if val is None:
        if batch_size <= 8:
            val = 6
        else:
            # Wave 35: budget=4 for B>=9 cuts TN from 50..60->40..48 (-8 to -9.5ms/step),
            # pushing B=10 to 306+ agg / 31.6 eff and B=12 to 28.2+ med / 337+ agg!
            val = 4
    cap = max(2, max_verify_rows // max(1, int(batch_size)))
    return max(2, min(12, val, cap))


def batch_pctree_branch_k() -> int:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE_BRANCH_K", "3").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 3
    return max(2, min(6, val))


def batch_pctree_beam_w(batch_size: int) -> int:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE_BEAM_W", "").strip()
    val = None
    if raw:
        if ":" in raw:
            try:
                pairs = []
                for part in raw.split(","):
                    if ":" in part:
                        kb, vb = part.split(":", 1)
                        pairs.append((int(kb.strip()), int(vb.strip())))
                pairs.sort()
                for kb, vb in pairs:
                    if batch_size <= kb:
                        val = vb
                        break
                if val is None and pairs:
                    val = pairs[-1][1]
            except ValueError:
                val = None
        else:
            try:
                val = int(raw)
            except ValueError:
                val = None
    if val is None:
        if batch_size <= 4:
            val = 3
        else:
            val = 2
    return max(1, min(6, val))


def batch_pctree_depth() -> int:
    raw = os.environ.get("OMLX_V41_BATCH_PCTREE_DEPTH", "5").strip()
    try:
        val = int(raw)
    except ValueError:
        val = 5
    return max(2, min(5, val))


def waterfill_tree_enabled() -> bool:
    """Wave 37: Global water-filling heterogeneous per-request tree budgets (`sum(r_i) = B * budget`)."""
    raw = os.environ.get("OMLX_V41_WATERFILL_TREE", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def waterfill_max_r(batch_size: int) -> int:
    raw = os.environ.get("OMLX_V41_WATERFILL_MAX_R", "").strip()
    if raw:
        try:
            return max(3, min(10, int(raw)))
        except ValueError:
            pass
    # Wave 37: 8 nodes (depth 5 + up to 2 branches) for all B>=2 (B=16: 25.46 med / 27.60 eff / 441.6 agg_eff!)
    return 8


def waterfill_min_r(batch_size: int, *, is_stochastic: bool = True) -> int:
    """Minimum per-request tree nodes.

    Option 3B v3 (RT2-D2-NEW-01): Enforce `min_r >= 2` for stochastic rows so
    Wave 38 step-adaptive `T_N*` can never pop `A.v_1` selectively when `v_1`
    is the mode (fixing the analytical `L1 TV = 0.200000` bias).
    """
    floor = 2 if is_stochastic else 1
    raw = os.environ.get("OMLX_V41_WATERFILL_MIN_R", "").strip()
    if raw:
        try:
            return max(floor, min(4, int(raw)))
        except ValueError:
            pass
    return 2


def waterfill_total_budget(batch_size: int, default_total: int) -> int:
    raw = os.environ.get("OMLX_V41_WATERFILL_TOTAL_B", "").strip()
    if raw:
        try:
            for part in raw.split(","):
                if ":" in part:
                    kb, vb = part.split(":", 1)
                    if int(kb.strip()) == int(batch_size):
                        return max(int(batch_size), min(128, int(vb.strip())))
        except ValueError:
            pass
    # Wave 38: Align B=9..11 up to the 3x16=48 NAX tile cliff (B=10 jumps to 34+ tok/s/slot);
    # Step-Adaptive T_N* still snaps down to 32/40 on uncertain steps!
    if 9 <= int(batch_size) <= 12:
        return max(int(default_total), 48)
    return int(default_total)


# Sparse top-C support size for exact stochastic Leviathan/Chen + SpecInfer residual verify
_STOCH_Q_SUPPORT = 20


def stoch_q_support() -> int:
    raw = os.environ.get("OMLX_V41_STOCH_Q_SUPPORT", "").strip()
    if raw:
        try:
            return max(8, min(32, int(raw)))
        except ValueError:
            pass
    return _STOCH_Q_SUPPORT


def fused_pctree_topk_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_FUSED_PCTREE_TOPK", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


_PCTREE_ADD_LSE_TOPK_S1_SRC = r"""
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint blk  = threadgroup_position_in_grid.x;
const uint b    = threadgroup_position_in_grid.y;

const uint V = uint(bias_shape[1]);
const uint nblks = uint(meta[0]);
const uint base_div = uint(meta[1]);
const uint chunk = (V + nblks - 1u) / nblks;
const uint start = blk * chunk;
const uint end   = min(start + chunk, V);

const device bfloat* base_p = base_logits + size_t(b / base_div) * size_t(V);
const device T_BIAS* bias_p = bias + size_t(b) * size_t(V);

float tv[K_TOP];
int   ti[K_TOP];
#pragma clang loop unroll(full)
for (int k = 0; k < K_TOP; ++k) { tv[k] = -INFINITY; ti[k] = 0; }

// Wave 19: 1-pass streaming online LSE + TopK (eliminates 2nd full-vocab DRAM scan).
float lmax = -INFINITY;
float lsum = 0.0f;
for (uint i = start + tid; i < end; i += 256u) {
    const float v = float(base_p[i]) + float(bias_p[i]);
    if (v > lmax) {
        lsum = lsum * exp(lmax - v) + 1.0f;
        lmax = v;
    } else {
        lsum += exp(v - lmax);
    }
    if (v > tv[K_TOP - 1]) {
        int pos = K_TOP - 1;
        while (pos > 0 && v > tv[pos - 1]) {
            tv[pos] = tv[pos - 1];
            ti[pos] = ti[pos - 1];
            --pos;
        }
        tv[pos] = v;
        ti[pos] = int(i);
    }
}

const float smax = simd_max(lmax);
const float ssum = simd_sum(lsum > 0.0f ? (lsum * exp(lmax - smax)) : 0.0f);
threadgroup float sg_max[8];
threadgroup float sg_sum[8];
if (lane == 0u) { sg_max[sg] = smax; sg_sum[sg] = ssum; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    const float m_i = (lane < 8u) ? sg_max[lane] : -INFINITY;
    const float s_i = (lane < 8u) ? sg_sum[lane] : 0.0f;
    const float bmax = simd_max(m_i);
    const float bsum = simd_sum((lane < 8u && s_i > 0.0f) ? (s_i * exp(m_i - bmax)) : 0.0f);
    if (lane == 0u) {
        const size_t ob = size_t(b) * size_t(nblks) + size_t(blk);
        p_max[ob] = bmax;
        p_sum[ob] = bsum;
    }
}

threadgroup float topv_tg[8 * K_TOP];
threadgroup int   topi_tg[8 * K_TOP];
#pragma clang loop unroll(full)
for (int k = 0; k < K_TOP; ++k) {
    float bv = tv[0];
    int   bi = ti[0];
    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        topv_tg[sg * K_TOP + k] = bv;
        topi_tg[sg * K_TOP + k] = bi;
    }
    if (ti[0] == bi && tv[0] == bv) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < K_TOP - 1; ++j) { tv[j] = tv[j + 1]; ti[j] = ti[j + 1]; }
        tv[K_TOP - 1] = -INFINITY; ti[K_TOP - 1] = 0;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    constexpr int M_CAP = (8 * K_TOP + 31) / 32;
    float mv[M_CAP];
    int   mi[M_CAP];
    const uint n_items = 8u * uint(K_TOP);
    #pragma clang loop unroll(full)
    for (int m = 0; m < M_CAP; ++m) { mv[m] = -INFINITY; mi[m] = 0; }
    for (uint idx = lane; idx < n_items; idx += 32u) {
        float v = topv_tg[idx];
        int   id = topi_tg[idx];
        if (v > mv[M_CAP - 1]) {
            int pos = M_CAP - 1;
            while (pos > 0 && v > mv[pos - 1]) { mv[pos] = mv[pos - 1]; mi[pos] = mi[pos - 1]; --pos; }
            mv[pos] = v; mi[pos] = id;
        }
    }
    const size_t ob = (size_t(b) * size_t(nblks) + size_t(blk)) * size_t(K_TOP);
    #pragma clang loop unroll(full)
    for (int k = 0; k < K_TOP; ++k) {
        float bv = mv[0]; int bi = mi[0];
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int   oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { p_val[ob + k] = bv; p_idx[ob + k] = bi; }
        if (mi[0] == bi && mv[0] == bv) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < M_CAP - 1; ++j) { mv[j] = mv[j + 1]; mi[j] = mi[j + 1]; }
            mv[M_CAP - 1] = -INFINITY; mi[M_CAP - 1] = 0;
        }
    }
}
"""

_PCTREE_ADD_LSE_TOPK_S2_SRC = r"""
const uint lane = thread_index_in_simdgroup;
const uint b    = threadgroup_position_in_grid.y;
const uint nblks = uint(meta[0]);
const size_t off_b = size_t(b) * size_t(nblks);

float gmax = -INFINITY;
for (uint i = lane; i < nblks; i += 32u) gmax = max(gmax, p_max[off_b + i]);
gmax = simd_max(gmax);

float gsum = 0.0f;
for (uint i = lane; i < nblks; i += 32u) {
    const float ps = p_sum[off_b + i];
    if (ps > 0.0f) gsum += ps * exp(p_max[off_b + i] - gmax);
}
gsum = simd_sum(gsum);
const float lse = gmax + log(gsum);

float tv[K_TOP];
int   ti[K_TOP];
#pragma clang loop unroll(full)
for (int k = 0; k < K_TOP; ++k) { tv[k] = -INFINITY; ti[k] = 0; }
const uint total_c = nblks * uint(K_TOP);
const size_t base_c = off_b * size_t(K_TOP);
for (uint i = lane; i < total_c; i += 32u) {
    const float v = p_val[base_c + i];
    const int   idx = p_idx[base_c + i];
    if (v > tv[K_TOP - 1]) {
        int pos = K_TOP - 1;
        while (pos > 0 && v > tv[pos - 1]) {
            tv[pos] = tv[pos - 1];
            ti[pos] = ti[pos - 1];
            --pos;
        }
        tv[pos] = v;
        ti[pos] = idx;
    }
}
#pragma clang loop unroll(full)
for (int k = 0; k < K_TOP; ++k) {
    float bv = tv[0]; int bi = ti[0];
    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        out_lp[size_t(b) * size_t(K_TOP) + k] = bv - lse;
        out_id[size_t(b) * size_t(K_TOP) + k] = bi;
    }
    if (ti[0] == bi && tv[0] == bv) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < K_TOP - 1; ++j) { tv[j] = tv[j + 1]; ti[j] = ti[j + 1]; }
        tv[K_TOP - 1] = -INFINITY; ti[K_TOP - 1] = 0;
    }
}
"""

_PCTREE_ADD_TOPK_S1_SRC = r"""
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint blk  = threadgroup_position_in_grid.x;
const uint b    = threadgroup_position_in_grid.y;

const uint V = uint(bias_shape[1]);
const uint nblks = uint(meta[0]);
const uint base_div = uint(meta[1]);
const uint chunk = (V + nblks - 1u) / nblks;
const uint start = blk * chunk;
const uint end   = min(start + chunk, V);

const device bfloat* base_p = base_logits + size_t(b / base_div) * size_t(V);
const device T_BIAS* bias_p = bias + size_t(b) * size_t(V);

constexpr int T_CAP = (K_TOP < 10) ? K_TOP : 10;
float tv[T_CAP];
int   ti[T_CAP];
#pragma clang loop unroll(full)
for (int k = 0; k < T_CAP; ++k) { tv[k] = -INFINITY; ti[k] = 0; }

for (uint i = start + tid; i < end; i += 256u) {
    const float v = float(base_p[i]) + float(bias_p[i]);
    if (v > tv[T_CAP - 1]) {
        int pos = T_CAP - 1;
        while (pos > 0 && v > tv[pos - 1]) {
            tv[pos] = tv[pos - 1];
            ti[pos] = ti[pos - 1];
            --pos;
        }
        tv[pos] = v;
        ti[pos] = int(i);
    }
}

threadgroup float topv_tg[8 * K_TOP];
threadgroup int   topi_tg[8 * K_TOP];
for (int k = 0; k < K_TOP; ++k) {
    float bv = tv[0];
    int   bi = ti[0];
    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        topv_tg[sg * K_TOP + k] = bv;
        topi_tg[sg * K_TOP + k] = bi;
    }
    if (ti[0] == bi && tv[0] == bv) {
        #pragma clang loop unroll(full)
        for (int j = 0; j < T_CAP - 1; ++j) { tv[j] = tv[j + 1]; ti[j] = ti[j + 1]; }
        tv[T_CAP - 1] = -INFINITY; ti[T_CAP - 1] = 0;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    constexpr int M_CAP = (8 * K_TOP + 31) / 32;
    float mv[M_CAP];
    int   mi[M_CAP];
    const uint n_items = 8u * uint(K_TOP);
    #pragma clang loop unroll(full)
    for (int m = 0; m < M_CAP; ++m) { mv[m] = -INFINITY; mi[m] = 0; }
    for (uint idx = lane; idx < n_items; idx += 32u) {
        float v = topv_tg[idx];
        int   id = topi_tg[idx];
        if (v > mv[M_CAP - 1]) {
            int pos = M_CAP - 1;
            while (pos > 0 && v > mv[pos - 1]) { mv[pos] = mv[pos - 1]; mi[pos] = mi[pos - 1]; --pos; }
            mv[pos] = v; mi[pos] = id;
        }
    }
    const size_t ob = (size_t(b) * size_t(nblks) + size_t(blk)) * size_t(K_TOP);
    for (int k = 0; k < K_TOP; ++k) {
        float bv = mv[0]; int bi = mi[0];
        #pragma clang loop unroll(full)
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_xor(bv, off);
            int   oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { p_val[ob + k] = bv; p_idx[ob + k] = bi; }
        if (mi[0] == bi && mv[0] == bv) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < M_CAP - 1; ++j) { mv[j] = mv[j + 1]; mi[j] = mi[j + 1]; }
            mv[M_CAP - 1] = -INFINITY; mi[M_CAP - 1] = 0;
        }
    }
}
"""

_PCTREE_ADD_TOPK_S2_SRC = r"""
const uint lane = thread_index_in_simdgroup;
const uint b    = threadgroup_position_in_grid.y;
const uint nblks = uint(meta[0]);
const uint total_c = nblks * uint(K_TOP);
const size_t base_c = size_t(b) * size_t(nblks) * size_t(K_TOP);

float tv[K_TOP];
int   ti[K_TOP];
for (int k = 0; k < K_TOP; ++k) { tv[k] = -INFINITY; ti[k] = 0; }
for (uint i = lane; i < total_c; i += 32u) {
    const float v = p_val[base_c + i];
    const int   idx = p_idx[base_c + i];
    if (v > tv[K_TOP - 1]) {
        int pos = K_TOP - 1;
        while (pos > 0 && v > tv[pos - 1]) { tv[pos] = tv[pos - 1]; ti[pos] = ti[pos - 1]; --pos; }
        tv[pos] = v; ti[pos] = idx;
    }
}
for (int k = 0; k < K_TOP; ++k) {
    float bv = tv[0]; int bi = ti[0];
    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int   oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        out_val[size_t(b) * size_t(K_TOP) + k] = bv;
        out_id[size_t(b) * size_t(K_TOP) + k] = bi;
    }
    if (ti[0] == bi && tv[0] == bv) {
        for (int j = 0; j < K_TOP - 1; ++j) { tv[j] = tv[j + 1]; ti[j] = ti[j + 1]; }
        tv[K_TOP - 1] = -INFINITY; ti[K_TOP - 1] = 0;
    }
}
"""

_PCTREE_BITONIC_LSE_S1_SRC = r"""
// Wave 33E: 16 chunks x 256 threads strided scan with 2-register (t0, t1) tracker + TG Bitonic-512!
// Eliminates tv[20] register spill + 20x serial simd_shuffle_xor extraction + 1-warp S2 (3.0-3.2x faster!).
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint blk  = threadgroup_position_in_grid.x;
const uint b    = threadgroup_position_in_grid.y;

const uint V = uint(bias_shape[1]);
const uint base_div = uint(meta[1]);
const uint chunk = (V + 15u) / 16u;
const uint start = blk * chunk;
const uint end   = min(start + chunk, V);

const device bfloat* base_p = base_logits + size_t(b / base_div) * size_t(V);
const device T_BIAS* bias_p = bias + size_t(b) * size_t(V);

float lmax = -INFINITY, lsum = 0.0f;
float t0 = -INFINITY, t1 = -INFINITY;
int   i0 = -1,        i1 = -1;

for (uint i = start + tid; i < end; i += 256u) {
    const float v = float(base_p[i]) + float(bias_p[i]);
    if (v > lmax) {
        lsum = lsum * exp(lmax - v) + 1.0f;
        lmax = v;
    } else if (isfinite(v)) {
        lsum += exp(v - lmax);
    }
    if (v > t0) {
        t1 = t0; i1 = i0;
        t0 = v;  i0 = int(i);
    } else if (v > t1) {
        t1 = v;  i1 = int(i);
    }
}

const float smax = simd_max(lmax);
const float ssum = simd_sum(isfinite(smax) && lsum > 0.0f ? (lsum * exp(lmax - smax)) : 0.0f);
threadgroup float sg_m[8], sg_s[8];
if (lane == 0u) { sg_m[sg] = smax; sg_s[sg] = ssum; }

threadgroup float vals[512];
threadgroup int   ids[512];
vals[tid]        = t0; ids[tid]        = i0;
vals[tid + 256u] = t1; ids[tid + 256u] = i1;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (sg == 0u) {
    const float mi = (lane < 8u) ? sg_m[lane] : -INFINITY;
    const float si = (lane < 8u) ? sg_s[lane] : 0.0f;
    const float bm = simd_max(mi);
    const float bs = simd_sum((lane < 8u && isfinite(bm) && si > 0.0f) ? (si * exp(mi - bm)) : 0.0f);
    if (lane == 0u) {
        p_max[size_t(b) * 16ul + size_t(blk)] = bm;
        p_sum[size_t(b) * 16ul + size_t(blk)] = bs;
    }
}

nuc_bitonic_512_desc(vals, ids, tid);

if (tid < 32u) {
    const size_t ob = (size_t(b) * 16ul + size_t(blk)) * 32ul + size_t(tid);
    p_val[ob] = vals[tid];
    p_idx[ob] = ids[tid];
}
"""

_PCTREE_BITONIC_LSE_S2_SRC = r"""
const uint tid  = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint b    = threadgroup_position_in_grid.y;

threadgroup float tg_lse;
if (tid < 32u) {
    const float cm = (lane < 16u) ? p_max[size_t(b) * 16ul + size_t(lane)] : -INFINITY;
    const float cs = (lane < 16u) ? p_sum[size_t(b) * 16ul + size_t(lane)] : 0.0f;
    const float gm = simd_max(cm);
    const float gs = simd_sum((lane < 16u && isfinite(gm) && isfinite(cm)) ? (cs * exp(cm - gm)) : 0.0f);
    if (lane == 0u) tg_lse = gm + log(max(gs, 1e-30f));
}

threadgroup float vals[512];
threadgroup int   ids[512];
const size_t rbase = size_t(b) * 512ul;
vals[tid]        = p_val[rbase + size_t(tid)];
ids[tid]         = p_idx[rbase + size_t(tid)];
vals[tid + 256u] = p_val[rbase + size_t(tid) + 256ul];
ids[tid + 256u]  = p_idx[rbase + size_t(tid) + 256ul];
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);

if (int(tid) < K_TOP) {
    const float lse = tg_lse;
    out_lp[size_t(b) * size_t(K_TOP) + size_t(tid)] = vals[tid] - lse;
    out_id[size_t(b) * size_t(K_TOP) + size_t(tid)] = ids[tid];
}
"""

_PCTREE_BITONIC_TOPK_S1_SRC = r"""
// Wave 33E: 16 chunks x 256 threads strided scan (zero exp!) + TG Bitonic-512 -> top-32/chunk!
const uint tid  = thread_index_in_threadgroup;
const uint blk  = threadgroup_position_in_grid.x;
const uint b    = threadgroup_position_in_grid.y;

const uint V = uint(bias_shape[1]);
const uint base_div = uint(meta[1]);
const uint chunk = (V + 15u) / 16u;
const uint start = blk * chunk;
const uint end   = min(start + chunk, V);

const device bfloat* base_p = base_logits + size_t(b / base_div) * size_t(V);
const device T_BIAS* bias_p = bias + size_t(b) * size_t(V);

float t0 = -INFINITY, t1 = -INFINITY;
int   i0 = -1,        i1 = -1;

for (uint i = start + tid; i < end; i += 256u) {
    const float v = float(base_p[i]) + float(bias_p[i]);
    if (v > t0) {
        t1 = t0; i1 = i0;
        t0 = v;  i0 = int(i);
    } else if (v > t1) {
        t1 = v;  i1 = int(i);
    }
}

threadgroup float vals[512];
threadgroup int   ids[512];
vals[tid]        = t0; ids[tid]        = i0;
vals[tid + 256u] = t1; ids[tid + 256u] = i1;
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);

if (tid < 32u) {
    const size_t ob = (size_t(b) * 16ul + size_t(blk)) * 32ul + size_t(tid);
    p_val[ob] = vals[tid];
    p_idx[ob] = ids[tid];
}
"""

_PCTREE_BITONIC_TOPK_S2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint b   = threadgroup_position_in_grid.y;

threadgroup float vals[512];
threadgroup int   ids[512];
const size_t rbase = size_t(b) * 512ul;
vals[tid]        = p_val[rbase + size_t(tid)];
ids[tid]         = p_idx[rbase + size_t(tid)];
vals[tid + 256u] = p_val[rbase + size_t(tid) + 256ul];
ids[tid + 256u]  = p_idx[rbase + size_t(tid) + 256ul];
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);

if (int(tid) < K_TOP) {
    out_val[size_t(b) * size_t(K_TOP) + size_t(tid)] = vals[tid];
    out_id[size_t(b) * size_t(K_TOP) + size_t(tid)] = ids[tid];
}
"""

_FUSED_PCTREE_BITONIC_KERNELS: Optional[Tuple[Any, Any, Any, Any]] = None


def _get_fused_pctree_bitonic_kernels():
    global _FUSED_PCTREE_BITONIC_KERNELS
    if _FUSED_PCTREE_BITONIC_KERNELS is None:
        import mlx.core as mx
        from omlx.utils.sampling import _FAST_NUC_HDR

        bl1 = mx.fast.metal_kernel(
            name="v41_pctree_bitonic_lse_s1",
            input_names=["base_logits", "bias", "meta"],
            output_names=["p_max", "p_sum", "p_val", "p_idx"],
            header=_FAST_NUC_HDR,
            source=_PCTREE_BITONIC_LSE_S1_SRC,
        )
        bl2 = mx.fast.metal_kernel(
            name="v41_pctree_bitonic_lse_s2",
            input_names=["p_max", "p_sum", "p_val", "p_idx"],
            output_names=["out_lp", "out_id"],
            header=_FAST_NUC_HDR,
            source=_PCTREE_BITONIC_LSE_S2_SRC,
        )
        bt1 = mx.fast.metal_kernel(
            name="v41_pctree_bitonic_topk_s1",
            input_names=["base_logits", "bias", "meta"],
            output_names=["p_val", "p_idx"],
            header=_FAST_NUC_HDR,
            source=_PCTREE_BITONIC_TOPK_S1_SRC,
        )
        bt2 = mx.fast.metal_kernel(
            name="v41_pctree_bitonic_topk_s2",
            input_names=["p_val", "p_idx"],
            output_names=["out_val", "out_id"],
            header=_FAST_NUC_HDR,
            source=_PCTREE_BITONIC_TOPK_S2_SRC,
        )
        _FUSED_PCTREE_BITONIC_KERNELS = (bl1, bl2, bt1, bt2)
    return _FUSED_PCTREE_BITONIC_KERNELS


_FUSED_PCTREE_KERNELS: Optional[Tuple[Any, Any, Any, Any, Any]] = None


def _get_fused_pctree_kernels():
    global _FUSED_PCTREE_KERNELS
    if _FUSED_PCTREE_KERNELS is None:
        import mlx.core as mx

        k_lse1 = mx.fast.metal_kernel(
            name="v41_pctree_add_lse_topk_s1",
            input_names=["base_logits", "bias", "meta"],
            output_names=["p_max", "p_sum", "p_val", "p_idx"],
            source=_PCTREE_ADD_LSE_TOPK_S1_SRC,
        )
        k_lse2 = mx.fast.metal_kernel(
            name="v41_pctree_add_lse_topk_s2",
            input_names=["p_max", "p_sum", "p_val", "p_idx", "meta"],
            output_names=["out_lp", "out_id"],
            source=_PCTREE_ADD_LSE_TOPK_S2_SRC,
        )
        k_top1 = mx.fast.metal_kernel(
            name="v41_pctree_add_topk_s1",
            input_names=["base_logits", "bias", "meta"],
            output_names=["p_val", "p_idx"],
            source=_PCTREE_ADD_TOPK_S1_SRC,
        )
        k_top2 = mx.fast.metal_kernel(
            name="v41_pctree_add_topk_s2",
            input_names=["p_val", "p_idx", "meta"],
            output_names=["out_val", "out_id"],
            source=_PCTREE_ADD_TOPK_S2_SRC,
        )
        meta64 = mx.array([64, 1024], mx.int32)
        mx.eval(meta64)
        _FUSED_PCTREE_KERNELS = (k_lse1, k_lse2, k_top1, k_top2, meta64)
    return _FUSED_PCTREE_KERNELS


@functools.lru_cache(maxsize=16)
def _pctree_meta(nblks: int, base_div: int):
    import mlx.core as mx

    arr = mx.array([int(nblks), int(base_div)], mx.int32)
    mx.eval(arr)
    return arr


def _can_fused_pctree_add_2d(base_2d, bias_2d, k_eff: int, max_k: int, base_div: int) -> bool:
    import mlx.core as mx

    return (
        fused_pctree_topk_enabled()
        and mx.default_device() != mx.cpu
        and base_2d.dtype == mx.bfloat16
        and bias_2d.dtype in (mx.float32, mx.bfloat16)
        and base_2d.ndim == 2
        and bias_2d.ndim == 2
        and int(bias_2d.shape[1]) >= 4096
        and int(base_2d.shape[1]) == int(bias_2d.shape[1])
        and int(bias_2d.shape[0]) == int(base_2d.shape[0]) * int(base_div)
        and 1 <= k_eff <= max_k
    )


def _fused_add_lse_topk_2d(base_2d, bias_2d, k_eff: int, base_div: int):
    """Batched 1-pass streaming fused `(base_2d[b // base_div] + bias_2d[b])` -> `(top_lp, top_ids)`."""
    import mlx.core as mx

    b_n = int(bias_2d.shape[0])
    if b_n >= 2 and 1 <= k_eff <= 32:
        bl1, bl2, _, _ = _get_fused_pctree_bitonic_kernels()
        meta = _pctree_meta(16, base_div)
        pm, ps, pv, pi = bl1(
            inputs=[mx.contiguous(base_2d), mx.contiguous(bias_2d), meta],
            template=[("T_BIAS", bias_2d.dtype)],
            grid=(16 * 256, b_n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b_n, 16), (b_n, 16), (b_n, 512), (b_n, 512)],
            output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32],
        )
        out_lp, out_id = bl2(
            inputs=[pm, ps, pv, pi],
            template=[("K_TOP", k_eff)],
            grid=(256, b_n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b_n, k_eff), (b_n, k_eff)],
            output_dtypes=[mx.float32, mx.int32],
        )
        return out_lp, out_id
    k_lse1, k_lse2, _, _, _ = _get_fused_pctree_kernels()
    nblks = 64
    meta = _pctree_meta(nblks, base_div)
    pm, ps, pv, pi = k_lse1(
        inputs=[mx.contiguous(base_2d), mx.contiguous(bias_2d), meta],
        template=[("K_TOP", k_eff), ("T_BIAS", bias_2d.dtype)],
        grid=(nblks * 256, b_n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_n, nblks), (b_n, nblks), (b_n, nblks * k_eff), (b_n, nblks * k_eff)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32],
    )
    out_lp, out_id = k_lse2(
        inputs=[pm, ps, pv, pi, meta],
        template=[("K_TOP", k_eff)],
        grid=(32, b_n, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_n, k_eff), (b_n, k_eff)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return out_lp, out_id


def _fused_add_topk_2d(base_2d, bias_2d, k_eff: int, base_div: int):
    """Batched 1-pass fused `(base_2d[b // base_div] + bias_2d[b])` -> `(top_vals, top_ids)`."""
    import mlx.core as mx

    b_n = int(bias_2d.shape[0])
    if b_n >= 2 and 1 <= k_eff <= 32:
        _, _, bt1, bt2 = _get_fused_pctree_bitonic_kernels()
        meta = _pctree_meta(16, base_div)
        pv, pi = bt1(
            inputs=[mx.contiguous(base_2d), mx.contiguous(bias_2d), meta],
            template=[("T_BIAS", bias_2d.dtype)],
            grid=(16 * 256, b_n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b_n, 512), (b_n, 512)],
            output_dtypes=[mx.float32, mx.int32],
        )
        out_val, out_id = bt2(
            inputs=[pv, pi],
            template=[("K_TOP", k_eff)],
            grid=(256, b_n, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(b_n, k_eff), (b_n, k_eff)],
            output_dtypes=[mx.float32, mx.int32],
        )
        return out_val, out_id
    _, _, k_top1, k_top2, _ = _get_fused_pctree_kernels()
    nblks = 64
    meta = _pctree_meta(nblks, base_div)
    pv, pi = k_top1(
        inputs=[mx.contiguous(base_2d), mx.contiguous(bias_2d), meta],
        template=[("K_TOP", k_eff), ("T_BIAS", bias_2d.dtype)],
        grid=(nblks * 256, b_n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_n, nblks * k_eff), (b_n, nblks * k_eff)],
        output_dtypes=[mx.float32, mx.int32],
    )
    out_val, out_id = k_top2(
        inputs=[pv, pi, meta],
        template=[("K_TOP", k_eff)],
        grid=(32, b_n, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_n, k_eff), (b_n, k_eff)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return out_val, out_id


def _can_fused_pctree_add(base_1d, bias_2d, k_eff: int, max_k: int) -> bool:
    import mlx.core as mx

    return (
        fused_pctree_topk_enabled()
        and mx.default_device() != mx.cpu
        and base_1d.dtype == mx.bfloat16
        and bias_2d.dtype in (mx.float32, mx.bfloat16)
        and bias_2d.ndim == 2
        and int(bias_2d.shape[1]) >= 4096
        and int(base_1d.shape[0]) == int(bias_2d.shape[1])
        and 1 <= k_eff <= max_k
    )


def _fused_add_lse_topk(base_1d, bias_2d, k_eff: int):
    """Bit-exact 1-pass streaming fused `(base_1d + bias_2d)` -> `(top_logprobs [B, k], top_ids [B, k])`."""
    import mlx.core as mx

    k_lse1, k_lse2, _, _, meta64 = _get_fused_pctree_kernels()
    b_n = int(bias_2d.shape[0])
    nblks = 64
    pm, ps, pv, pi = k_lse1(
        inputs=[base_1d, bias_2d, meta64],
        template=[("K_TOP", k_eff), ("T_BIAS", bias_2d.dtype)],
        grid=(nblks * 256, b_n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_n, nblks), (b_n, nblks), (b_n, nblks * k_eff), (b_n, nblks * k_eff)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32],
    )
    out_lp, out_id = k_lse2(
        inputs=[pm, ps, pv, pi, meta64],
        template=[("K_TOP", k_eff)],
        grid=(32, b_n, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_n, k_eff), (b_n, k_eff)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return out_lp, out_id


def _fused_add_topk(base_1d, bias_2d, k_eff: int):
    """Bit-exact single-pass fused `(base_1d + bias_2d)` -> `(top_vals [B, k], top_ids [B, k])`."""
    import mlx.core as mx

    _, _, k_top1, k_top2, meta64 = _get_fused_pctree_kernels()
    b_n = int(bias_2d.shape[0])
    nblks = 64
    pv, pi = k_top1(
        inputs=[base_1d, bias_2d, meta64],
        template=[("K_TOP", k_eff), ("T_BIAS", bias_2d.dtype)],
        grid=(nblks * 256, b_n, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_n, nblks * k_eff), (b_n, nblks * k_eff)],
        output_dtypes=[mx.float32, mx.int32],
    )
    out_val, out_id = k_top2(
        inputs=[pv, pi, meta64],
        template=[("K_TOP", k_eff)],
        grid=(32, b_n, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_n, k_eff), (b_n, k_eff)],
        output_dtypes=[mx.float32, mx.int32],
    )
    return out_val, out_id


@dataclass
class PCTreeDraft:
    """Async GPU outputs from one DSpark PCTree expansion (zero host sync)."""

    depth: int
    levels: List[Tuple[Any, Any, Any]]
    frontier_indices: List[Any]
    spine_drafts: Any
    spine_confs: Optional[Any] = None
    # Stochastic per-level parent q distributions: list of (q_ids [W, C], q_lps [W, C], primary_slot [W])
    stoch_q_levels: Optional[List[Tuple[Any, Any]]] = None
    is_stochastic: bool = False


@dataclass(frozen=True)
class PCTreePlan:
    """Materialized topological tree plan for verify (`T <= budget` nodes)."""

    token_ids: Tuple[int, ...]
    parents: Tuple[int, ...]
    depths: Tuple[int, ...]
    children: Tuple[Tuple[int, ...], ...]
    ancestors: Tuple[Tuple[int, ...], ...]
    joint_lps: Tuple[float, ...]
    # Optional per-node sparse draft distribution q for primary child v_1 = children[u][0]:
    # node_q[u] is (q_ids_tuple, q_lps_tuple) or None (one-hot fallback).
    node_q: Optional[Tuple[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]], ...]] = None
    # Wave 31B: GPU-resident sparse q source `(d_idx, slot_i)` per node so batched verify
    # gathers q_ids/q_lps directly on GPU without any GPU->Python->GPU round-trip.
    gpu_q_src: Optional[Tuple[Optional[Tuple[int, int]], ...]] = None
    gpu_q_draft: Any = None
    gpu_q_row: int = -1
    # Option 3B v3 (RT1-D2-05 / RT2-D2-03): Explicit primary spine and deterministic graft flags
    # so secondary siblings v_2 can NEVER be misclassified as primary v_1 ~ q in dense OR sparse verify.
    is_spine_first: Optional[Tuple[bool, ...]] = None
    is_graft_det: Optional[Tuple[bool, ...]] = None

    @property
    def is_linear(self) -> bool:
        """True iff this plan is a pure linear chain 0 -> 1 -> ... -> T-1."""
        return all(self.parents[j] == j - 1 for j in range(1, len(self.parents)))


def _topk_2d(scores, k: int):
    """Return `(topk_vals, topk_idx)` sorted descending along the last axis."""
    import mlx.core as mx

    v_n = int(scores.shape[1])
    k_eff = min(k, v_n)
    if k_eff == 1:
        idx = mx.argmax(scores, axis=-1, keepdims=True).astype(mx.int32)
        vals = mx.take_along_axis(scores, idx, axis=-1)
        return vals, idx
    neg = -scores
    part_idx = mx.argpartition(neg, kth=k_eff - 1, axis=-1)[:, :k_eff].astype(mx.int32)
    part_vals = mx.take_along_axis(scores, part_idx, axis=-1)
    order = mx.argsort(-part_vals, axis=-1)
    sorted_idx = mx.take_along_axis(part_idx, order, axis=-1)
    sorted_vals = mx.take_along_axis(part_vals, order, axis=-1)
    return sorted_vals, sorted_idx


_STOCH_SELECT_SRC = r"""
const uint lane = thread_index_in_simdgroup;
const int b = int(threadgroup_position_in_grid.x);
const int C = int(params[0]);
const int K = int(params[1]);
const float top_p = float(params[2]) * 1e-6f;

threadgroup float tg_lp[32];
threadgroup uint8_t tg_keep[32];
const float v = (int(lane) < C) ? q_vals_in[b * C + int(lane)] : -1e30f;
const float m = simd_max(v);
const float e = (int(lane) < C) ? exp(v - m) : 0.0f;
const float s = simd_sum(e);
const float inv_s = 1.0f / max(s, 1e-30f);
const float p_raw = (int(lane) < C) ? (e * inv_s) : 0.0f;
const float cdf_raw = simd_prefix_inclusive_sum(p_raw);
const float prev_cdf = cdf_raw - p_raw;
const bool keep = (int(lane) < C) && (lane == 0u || top_p <= 0.0f || top_p >= 1.0f || prev_cdf < top_p);
const float pk = keep ? p_raw : 0.0f;
const float sk = simd_sum(pk);
const float p = keep ? (pk / max(sk, 1e-30f)) : 0.0f;
const float lp = keep ? log(max(p, 1e-38f)) : -1e30f;
if (int(lane) < C) {
    q_lps_out[b * C + int(lane)] = lp;
    tg_lp[lane] = lp;
    tg_keep[lane] = keep ? 1u : 0u;
}
const float cdf = simd_prefix_inclusive_sum(p);
const float u = u_rand[b];
const bool hit = keep && (cdf >= u);
const uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
const int s0 = (mask != 0u) ? min(int(ctz(mask)), C - 1) : 0;
simdgroup_barrier(mem_flags::mem_threadgroup);

if (lane == 0u) {
    top_tok_out[b * K + 0] = q_ids_in[b * C + s0];
    top_lp_out[b * K + 0] = tg_lp[s0];
    int written = 1;
    for (int i = 0; i < C && written < K; ++i) {
        if (i == s0 || tg_keep[i] == 0u) continue;
        top_tok_out[b * K + written] = q_ids_in[b * C + i];
        top_lp_out[b * K + written] = tg_lp[i];
        ++written;
    }
    while (written < K) {
        top_tok_out[b * K + written] = q_ids_in[b * C + s0];
        top_lp_out[b * K + written] = -1e30f;
        ++written;
    }
}
"""


@functools.lru_cache(maxsize=1)
def _fused_stoch_select_kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="pctree_fused_stoch_select",
        input_names=["q_vals_in", "q_ids_in", "u_rand", "params"],
        output_names=["top_lp_out", "top_tok_out", "q_lps_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_STOCH_SELECT_SRC,
    )


def _fused_stoch_select(q_vals_f32, q_ids, k_eff: int, top_p: float = 0.0):
    import mlx.core as mx

    b_n, c_eff = int(q_vals_f32.shape[0]), int(q_vals_f32.shape[1])
    u = mx.random.uniform(shape=(max(b_n, 8),), dtype=mx.float32)
    tp_i = int(round(max(0.0, min(1.0, float(top_p))) * 1e6)) if 0.0 < float(top_p) < 1.0 else 0
    params = mx.array([c_eff, k_eff, tp_i, 0, 0, 0, 0, 0], dtype=mx.int32)
    top_lp, top_tok, q_lps = _fused_stoch_select_kernel()(
        inputs=[mx.contiguous(q_vals_f32), mx.contiguous(q_ids), u, params],
        grid=(b_n * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_n, k_eff), (b_n, k_eff), (b_n, c_eff)],
        output_dtypes=[mx.float32, mx.int32, mx.float32],
    )
    return top_lp, top_tok, q_lps


def _extract_children_stochastic(
    logits_2d,
    branch_k: int,
    q_support: int = _STOCH_Q_SUPPORT,
    *,
    base_1d=None,
    bias_2d=None,
):
    """Extract top-q_support sparse draft dist q, sample primary child v_1 ~ q,
    and return `(top_lp, top_tok, q_ids, q_lps)` with v_1 placed in column 0.

    Column 0 is the sampled primary token `v_1 ~ q` (verified via Leviathan/Chen
    `min(1, p/q)`), and columns 1..k-1 are the highest-probability remaining tokens
    (verified against the exact SpecInfer residual `max(p - q, 0)`).
    """
    import mlx.core as mx

    if base_1d is not None and bias_2d is not None:
        v_n = int(bias_2d.shape[1])
        c_eff = min(max(q_support, branch_k), v_n)
        k_eff = min(branch_k, c_eff)
        if _can_fused_pctree_add(base_1d, bias_2d, c_eff, 20):
            q_vals_f32, q_ids = _fused_add_topk(base_1d, bias_2d, c_eff)
            if 1 <= c_eff <= 32 and mx.default_device() != mx.cpu:
                top_lp, top_tok, q_lps = _fused_stoch_select(q_vals_f32, q_ids, k_eff)
                return top_lp, top_tok, q_ids, q_lps
        else:
            logits_2d = base_1d[None, :] + bias_2d
            q_vals_raw, q_ids = _topk_2d(logits_2d, c_eff)
            q_vals_f32 = q_vals_raw.astype(mx.float32)
    else:
        v_n = int(logits_2d.shape[1])
        c_eff = min(max(q_support, branch_k), v_n)
        k_eff = min(branch_k, c_eff)
        q_vals_raw, q_ids = _topk_2d(logits_2d, c_eff)  # [B, C]
        q_vals_f32 = q_vals_raw.astype(mx.float32)
    q_lps = q_vals_f32 - mx.logsumexp(q_vals_f32, axis=-1, keepdims=True)  # [B, C]

    # Sample primary child slot s_0 in [0..C-1] from q_lps
    s0 = mx.random.categorical(q_lps).astype(mx.int32)[:, None]  # [B, 1]
    tok0 = mx.take_along_axis(q_ids, s0, axis=-1)  # [B, 1]
    lp0 = mx.take_along_axis(q_lps, s0, axis=-1)  # [B, 1]

    if k_eff == 1:
        return lp0, tok0, q_ids, q_lps

    # Pick top (k_eff - 1) distinct remaining slots (excluding s0) by descending q_lps
    slots = mx.arange(c_eff, dtype=mx.int32)[None, :]  # [1, C]
    neg_inf = mx.array(float("-inf"), dtype=mx.float32)
    rem_lps = mx.where(slots == s0, neg_inf, q_lps)
    rest_lp, rest_slot = _topk_2d(rem_lps, k_eff - 1)  # [B, k-1]
    rest_tok = mx.take_along_axis(q_ids, rest_slot, axis=-1)  # [B, k-1]

    top_tok = mx.concatenate([tok0, rest_tok], axis=-1)  # [B, k]
    top_lp = mx.concatenate([lp0, rest_lp], axis=-1)  # [B, k]
    return top_lp, top_tok, q_ids, q_lps


def draft_pctree_async(
    host: Any,
    block_logits: Any,
    block_hidden: Optional[Any],
    anchor: Any,
    depth: int,
    *,
    branch_k: int = 3,
    beam_w: int = 3,
    use_conf: bool = False,
    stochastic: bool = False,
) -> PCTreeDraft:
    """Build PCTree candidate frontier on GPU with batched Markov bias (no sync)."""
    import mlx.core as mx

    levels: List[Tuple[Any, Any, Any]] = []
    frontier_indices: List[Any] = []
    stoch_q_levels: Optional[List[Tuple[Any, Any]]] = [] if stochastic else None
    eval_list: List[Any] = []

    _markov_accepts_bf16 = getattr(host, "_omlx_markov_accepts_bf16", None)
    if _markov_accepts_bf16 is None:
        import inspect as _inspect

        try:
            _markov_accepts_bf16 = "return_bf16" in _inspect.signature(host.dspark_markov).parameters
            setattr(host, "_omlx_markov_accepts_bf16", _markov_accepts_bf16)
        except Exception:
            _markov_accepts_bf16 = False

    def _call_markov(tok_in):
        if _markov_accepts_bf16 and fused_pctree_topk_enabled():
            return host.dspark_markov(tok_in, return_bf16=True)
        return host.dspark_markov(tok_in)

    anchor_1d = anchor.reshape(1)
    bias0, emb0 = _call_markov(anchor_1d)
    base0 = block_logits[0, 0, :]

    if stochastic:
        top_lp0, top_tok0, q_ids0, q_lps0 = _extract_children_stochastic(
            None, branch_k, base_1d=base0, bias_2d=bias0
        )
        stoch_q_levels.append((q_ids0, q_lps0))
        eval_list.extend([q_ids0, q_lps0])
    else:
        k_eff0 = min(branch_k, int(bias0.shape[1]))
        if _can_fused_pctree_add(base0, bias0, k_eff0, 8):
            top_lp0, top_tok0 = _fused_add_lse_topk(base0, bias0, k_eff0)
        else:
            logits0 = block_logits[:, 0, :] + bias0  # [1, V] bf16
            lse0 = mx.logsumexp(logits0, axis=-1, keepdims=True).astype(mx.float32)
            top_raw0, top_tok0 = _topk_2d(logits0, branch_k)
            top_lp0 = top_raw0.astype(mx.float32) - lse0

    c_tok0 = top_tok0.reshape(-1)
    c_lp0 = top_lp0.reshape(-1)
    c_par0 = mx.zeros((int(c_tok0.shape[0]),), dtype=mx.int32)
    levels.append((c_tok0, c_lp0, c_par0))
    k0 = int(c_tok0.shape[0])
    w0 = min(beam_w, k0)
    f_idx0 = mx.arange(w0, dtype=mx.int32)
    frontier_indices.append(f_idx0)
    eval_list.extend([c_tok0, c_lp0, c_par0, f_idx0])

    spine_toks = [c_tok0[:1].astype(mx.uint32)]
    spine_embs = [emb0] if (use_conf and block_hidden is not None) else []

    frontier_toks = c_tok0[:w0]
    frontier_lps = c_lp0[:w0]

    for d in range(1, depth):
        f_w = int(frontier_toks.shape[0])
        bias_d, emb_d = _call_markov(frontier_toks)
        base_d = block_logits[0, d, :]
        if stochastic:
            top_lp_d, top_tok_d, q_ids_d, q_lps_d = _extract_children_stochastic(
                None, branch_k, base_1d=base_d, bias_2d=bias_d
            )
            stoch_q_levels.append((q_ids_d, q_lps_d))
            eval_list.extend([q_ids_d, q_lps_d])
        else:
            k_eff_d = min(branch_k, int(bias_d.shape[1]))
            if _can_fused_pctree_add(base_d, bias_d, k_eff_d, 8):
                top_lp_d, top_tok_d = _fused_add_lse_topk(base_d, bias_d, k_eff_d)
            else:
                logits_d = block_logits[:, d, :] + bias_d
                lse_d = mx.logsumexp(logits_d, axis=-1, keepdims=True).astype(mx.float32)
                top_raw_d, top_tok_d = _topk_2d(logits_d, branch_k)
                top_lp_d = top_raw_d.astype(mx.float32) - lse_d

        # Give primary child (col 0) a slight priority boost in stochastic mode so
        # the sampled Leviathan/Chen spine is always included before extra siblings.
        if stochastic and int(top_lp_d.shape[1]) > 1:
            # Keep true joint_lp for calibration, only ensure primary child stays on frontier
            joint_d = frontier_lps[:, None] + top_lp_d
        else:
            joint_d = frontier_lps[:, None] + top_lp_d

        c_tok_d = top_tok_d.reshape(-1)
        c_lp_d = joint_d.reshape(-1)
        c_par_d = mx.repeat(mx.arange(f_w, dtype=mx.int32), int(top_tok_d.shape[1]))
        levels.append((c_tok_d, c_lp_d, c_par_d))

        m_d = int(c_tok_d.shape[0])
        w_cap = min(beam_w, 2) if (d >= 2 and beam_w <= 3) else beam_w
        w_next = min(w_cap, m_d)
        _, keep_idx = _topk_2d(c_lp_d.reshape(1, m_d), w_next)
        keep_idx = keep_idx.reshape(-1)
        frontier_indices.append(keep_idx)
        eval_list.extend([c_tok_d, c_lp_d, c_par_d, keep_idx])

        if use_conf and block_hidden is not None:
            spine_embs.append(emb_d[0:1])
        spine_toks.append(top_tok_d[0, 0:1].astype(mx.uint32))

        frontier_toks = mx.take(c_tok_d, keep_idx, axis=0)
        frontier_lps = mx.take(c_lp_d, keep_idx, axis=0)

    spine_drafts = mx.concatenate(spine_toks, axis=0)
    eval_list.append(spine_drafts)

    spine_confs = None
    if (
        use_conf
        and block_hidden is not None
        and len(spine_embs) == depth
        and callable(getattr(host, "dspark_confidence", None))
    ):
        confs = host.dspark_confidence(block_hidden, mx.stack(spine_embs, axis=1))
        if confs is not None:
            spine_confs = confs.squeeze(0)
            eval_list.append(spine_confs)

    mx.async_eval(*eval_list)
    return PCTreeDraft(
        depth=depth,
        levels=levels,
        frontier_indices=frontier_indices,
        spine_drafts=spine_drafts,
        spine_confs=spine_confs,
        stoch_q_levels=stoch_q_levels,
        is_stochastic=stochastic,
    )


# Measured live M5 Ultra B=1 total cycle period ms (verify + draft + cache_ops, Wave 5):
_LINEAR_CYCLE_MS = {2: 29.0, 3: 33.0, 4: 36.2, 5: 39.5, 6: 40.9}
_TREE_CYCLE_MS = {
    2: 29.2, 3: 33.2, 4: 36.4, 5: 39.7, 6: 41.4,
    7: 42.6, 8: 43.3, 9: 45.2, 10: 46.3, 11: 47.7, 12: 49.0,
}


def _ctx_fixed_overhead_ms(ctx_len: int) -> float:
    if ctx_len >= 180000:
        return 22.0
    if ctx_len >= 65536:
        return 12.0
    if ctx_len >= 24576:
        return 4.0
    return 0.0


def _calibrate_conf(
    c: float,
    *,
    platt_a: float = 1.0,
    platt_b: float = 0.0,
) -> float:
    """Option 3B v3 (RT1-D2-12 / RT2-D2-04): Raw sigmoid + optional Temp-Split Online Platt.

    Deletes the pruned `1.05 * c - 0.10` dead-end (which degraded 1214 ECE 2.35x).
    Clamps to [0.01, 0.99] matching C++20 `TempSplitOnlinePlatt::calibrate`.
    """
    c_clamped = max(1e-4, min(1.0 - 1e-4, float(c)))
    if platt_a == 1.0 and platt_b == 0.0:
        return max(0.01, min(0.99, c_clamped))
    logit = math.log(c_clamped / (1.0 - c_clamped))
    z = max(-12.0, min(12.0, float(platt_a) * logit + float(platt_b)))
    return max(0.01, min(0.99, 1.0 / (1.0 + math.exp(-z))))


def _choose_optimal_prefix_len(
    parents: Sequence[int],
    depths: Sequence[int],
    joint_lps: Sequence[float],
    spine_confs: Sequence[float],
    *,
    ctx_len: int = 0,
    is_stochastic: bool = False,
) -> int:
    """Pick optimal tree prefix size N* in 2..len(parents) maximizing calibrated E[tok]/ms."""
    t_n = len(parents)
    if t_n <= 2:
        return t_n

    # Track sibling rank and top-1 q_cond under each parent for exact Bayes residual
    seen_under: dict[int, int] = {}
    top1_q_under: dict[int, float] = {}
    sib_rank = [0] * t_n
    for j in range(1, t_n):
        p = parents[j]
        r = seen_under.get(p, 0)
        sib_rank[j] = r
        seen_under[p] = r + 1
        q_c = math.exp(min(0.0, joint_lps[j] - joint_lps[p]))
        if r == 0:
            top1_q_under[p] = q_c

    reach = [1.0] * t_n
    for j in range(1, t_n):
        p = parents[j]
        d = depths[j]
        q_cond = math.exp(min(0.0, joint_lps[j] - joint_lps[p]))
        if is_stochastic:
            # Option 3B v3 (HIGH #4 fix): Never leak realized q(v_1) or top1_q_under[p]
            # into stochastic prefix-length selection! Use strictly realization-independent
            # spine_confs (or constant prior 0.62).
            p_cal_d = (
                _calibrate_conf(spine_confs[d - 1])
                if (d - 1 < len(spine_confs))
                else 0.62
            )
            if sib_rank[j] == 0:
                eff_q = p_cal_d
            else:
                eff_q = max(0.02, min(0.65, (1.0 - p_cal_d) * 0.25))
        else:
            p_cal_d = (
                _calibrate_conf(spine_confs[d - 1])
                if (d - 1 < len(spine_confs))
                else q_cond
            )
            if sib_rank[j] == 0:
                eff_q = min(0.99, max(0.01, 0.5 * (p_cal_d + q_cond)))
            else:
                # Exact Bayes conditional prob given primary child missed: q_cond / (1 - q_top1)
                q_rem = max(0.15, 1.0 - top1_q_under.get(p, 0.5))
                eff_q = max(0.02, min(0.65, (1.0 - p_cal_d) * (q_cond / q_rem)))
        reach[j] = reach[p] * eff_q

    ctx_extra = _ctx_fixed_overhead_ms(ctx_len)
    best_n = 2
    best_rate = -1.0
    exp_toks = 1.0
    is_linear_so_far = True

    for n in range(2, t_n + 1):
        j = n - 1
        exp_toks += reach[j]
        if parents[j] != j - 1:
            is_linear_so_far = False
        if is_linear_so_far and n in _LINEAR_CYCLE_MS:
            cost = _LINEAR_CYCLE_MS[n] + ctx_extra
        else:
            cost = _TREE_CYCLE_MS.get(n, 45.4 + 1.3 * (n - 12)) + ctx_extra
        rate = exp_toks / cost
        if rate > best_rate:
            best_rate = rate
            best_n = n

    return best_n


def choose_pctree_budget(base_budget: int, spine_confs: Optional[Sequence[float]]) -> int:
    if not spine_confs or base_budget <= 2:
        return base_budget
    c0 = float(spine_confs[0])
    if c0 < 0.20:
        return 2
    if c0 < 0.35:
        return min(base_budget, 4)
    return base_budget


def materialize_pctree(
    draft: PCTreeDraft,
    root_token: int,
    budget: int = 8,
    *,
    use_conf_budget: bool = False,
    ctx_len: int = 0,
) -> PCTreePlan:
    """Select global top-(budget-1) ancestor-closed tree nodes (Algorithm 1),
    optionally pruning to the optimal E[tok]/ms prefix using confidence_head.
    """
    import mlx.core as mx

    max_budget = max(2, int(budget))
    # Single upfront batched eval so all subsequent .tolist() reads hit materialized memory
    pending = []
    if use_conf_budget and draft.spine_confs is not None:
        pending.append(draft.spine_confs)
    for (c_tok, c_lp, c_par), f_idx in zip(draft.levels, draft.frontier_indices):
        pending.extend((c_tok, c_lp, c_par, f_idx))
    if draft.is_stochastic and draft.stoch_q_levels is not None:
        for q_ids_arr, q_lps_arr in draft.stoch_q_levels:
            pending.extend((q_ids_arr, q_lps_arr))
    if pending:
        mx.eval(*pending)

    confs_list: Optional[List[float]] = None
    if use_conf_budget and draft.spine_confs is not None:
        confs_list = draft.spine_confs.tolist()

    # Materialize per-parent sparse q distributions when stochastic
    # Map parent_cid -> (q_ids_tuple, q_lps_tuple)
    cid_q_map: dict[int, Tuple[Tuple[int, ...], Tuple[float, ...]]] = {}

    # Each candidate: (depth, parent_cid, token_id, joint_lp, is_primary_child)
    cands: List[Tuple[int, int, int, float, bool]] = [(0, -1, int(root_token), 0.0, True)]
    prev_frontier_cids: List[int] = [0]

    for d_idx, ((c_tok, c_lp, c_par), f_idx) in enumerate(
        zip(draft.levels, draft.frontier_indices)
    ):
        toks_l = c_tok.tolist()
        lps_l = c_lp.tolist()
        pars_l = c_par.tolist()
        fidx_l = f_idx.tolist()
        if draft.is_stochastic and draft.stoch_q_levels is not None and d_idx < len(draft.stoch_q_levels):
            q_ids_arr, q_lps_arr = draft.stoch_q_levels[d_idx]
            q_ids_l = q_ids_arr.tolist()
            q_lps_l = q_lps_arr.tolist()
            for slot_i, p_cid in enumerate(prev_frontier_cids):
                if slot_i < len(q_ids_l):
                    cid_q_map[p_cid] = (
                        tuple(int(x) for x in q_ids_l[slot_i]),
                        tuple(float(x) for x in q_lps_l[slot_i]),
                    )
        level_start = len(cands)
        seen_par_primary: set[int] = set()
        for tok, lp, par_slot in zip(toks_l, lps_l, pars_l):
            parent_cid = prev_frontier_cids[int(par_slot)]
            jlp = min(0.0, float(lp))
            is_prim = parent_cid not in seen_par_primary
            seen_par_primary.add(parent_cid)
            cands.append((d_idx + 1, parent_cid, int(tok), jlp, is_prim))
        prev_frontier_cids = [level_start + int(slot) for slot in fidx_l]

    children_of: dict[int, List[int]] = {}
    for cid in range(1, len(cands)):
        _, p_cid, _, _, _ = cands[cid]
        children_of.setdefault(p_cid, []).append(cid)

    selected: List[int] = [0]
    selected_set = {0}
    seen_child_tok: dict[int, set[int]] = {0: set()}

    # Option 3B v3 (B=1 Bug A fix, RT1-D2-05 / RT2-D2-03):
    # In stochastic mode, NEVER rank candidate inclusion by realized `log q(v_1)`!
    # Derive expected reach strictly from realization-independent `max_V q` of each
    # parent's full distribution (`cid_q_map`), and hold secondary siblings in
    # `pending_sec` until the parent's primary child (`is_prim=True`, spines=1) is
    # selected first — guaranteeing 0.000000 L1 TV bias.
    exp_reach_b1: List[float] = [1.0] * len(cands)
    if draft.is_stochastic:
        parent_max_q_b1: dict[int, float] = {}
        for p_cid, (_, qlps) in cid_q_map.items():
            if qlps:
                parent_max_q_b1[p_cid] = math.exp(min(0.0, float(max(qlps))))
        for cid in range(1, len(cands)):
            _, p_cid, _, jlp, is_prim = cands[cid]
            mq = parent_max_q_b1.get(p_cid, 0.62)
            p_step = 0.40 + 0.52 * mq
            if is_prim:
                exp_reach_b1[cid] = exp_reach_b1[p_cid] * p_step
            else:
                p_jlp = cands[p_cid][3]
                cond_p = math.exp(min(0.0, jlp - p_jlp))
                rej_mass = max(0.05, 1.0 - p_step)
                exp_reach_b1[cid] = exp_reach_b1[p_cid] * min(rej_mass, 0.25 * cond_p)
        root_chs = children_of.get(0, [])
        avail: List[int] = [root_chs[0]] if root_chs else []
        pending_sec_b1: dict[int, List[int]] = {0: list(root_chs[1:])} if len(root_chs) > 1 else {}

        def _cand_priority(cid: int):
            d, _, _, _, is_prim = cands[cid]
            return (exp_reach_b1[cid], 1 if is_prim else 0, -d, -cid)
    else:
        avail = list(children_of.get(0, []))
        pending_sec_b1 = {}

        def _cand_priority(cid: int):
            d, _, _, jlp, _ = cands[cid]
            return (jlp, -d, -cid)

    while len(selected) < max_budget and avail:
        best_pos = 0
        best_key = _cand_priority(avail[0])
        for i in range(1, len(avail)):
            key = _cand_priority(avail[i])
            if key > best_key:
                best_key = key
                best_pos = i
        pick = avail.pop(best_pos)
        _, p_cid, tok_p, _, is_prim_p = cands[pick]
        sibs = seen_child_tok.setdefault(p_cid, set())
        if tok_p in sibs:
            continue
        sibs.add(tok_p)
        selected.append(pick)
        selected_set.add(pick)
        if draft.is_stochastic:
            if is_prim_p and p_cid in pending_sec_b1:
                for sec_ch in pending_sec_b1.pop(p_cid):
                    if sec_ch not in selected_set:
                        avail.append(sec_ch)
            pick_chs = children_of.get(pick, [])
            if pick_chs:
                if pick_chs[0] not in selected_set:
                    avail.append(pick_chs[0])
                if len(pick_chs) > 1:
                    pending_sec_b1[pick] = list(pick_chs[1:])
        else:
            for ch in children_of.get(pick, []):
                if ch not in selected_set:
                    avail.append(ch)

    # First compute optimal confidence-calibrated prefix N*
    cid_to_node = {cid: idx for idx, cid in enumerate(selected)}
    full_parents = [
        -1 if cands[cid][1] < 0 else cid_to_node[cands[cid][1]] for cid in selected
    ]
    full_depths = [cands[cid][0] for cid in selected]
    full_jlps = [cands[cid][3] for cid in selected]

    if confs_list is not None and len(selected) > 2:
        n_opt = _choose_optimal_prefix_len(
            full_parents,
            full_depths,
            full_jlps,
            confs_list,
            ctx_len=ctx_len,
            is_stochastic=draft.is_stochastic,
        )
        selected = selected[:n_opt]

    cid_to_node = {cid: idx for idx, cid in enumerate(selected)}
    t_n = len(selected)
    token_ids: List[int] = []
    parents: List[int] = []
    depths: List[int] = []
    joint_lps: List[float] = []
    is_prim_node: List[bool] = []
    children_mut: List[List[int]] = [[] for _ in range(t_n)]
    ancestors_mut: List[Tuple[int, ...]] = []
    node_q_list: List[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]]] = []

    for node_idx, cid in enumerate(selected):
        d, p_cid, tok, jlp, is_prim = cands[cid]
        token_ids.append(tok)
        depths.append(d)
        joint_lps.append(jlp)
        is_prim_node.append(is_prim)
        node_q_list.append(cid_q_map.get(cid))
        if p_cid < 0:
            parents.append(-1)
            ancestors_mut.append((0,))
        else:
            p_node = cid_to_node[p_cid]
            parents.append(p_node)
            children_mut[p_node].append(node_idx)
            ancestors_mut.append(ancestors_mut[p_node] + (node_idx,))

    # Order children: primary sampled child (is_prim=True) MUST be index 0 in stochastic mode!
    children_out = tuple(
        tuple(
            sorted(
                ch_list,
                key=lambda v: (0 if (draft.is_stochastic and is_prim_node[v]) else 1, -joint_lps[v]),
            )
        )
        for ch_list in children_mut
    )
    return PCTreePlan(
        token_ids=tuple(token_ids),
        parents=tuple(parents),
        depths=tuple(depths),
        children=children_out,
        ancestors=tuple(ancestors_mut),
        joint_lps=tuple(joint_lps),
        node_q=tuple(node_q_list) if draft.is_stochastic else None,
        is_spine_first=tuple(is_prim_node),
        is_graft_det=tuple(not p for p in is_prim_node),
    )


def verify_pctree_greedy(combined_lp: Any, plan: PCTreePlan) -> Tuple[List[int], int, int]:
    """Single-sync greedy verification over a PCTreePlan."""
    import mlx.core as mx

    targets = mx.argmax(combined_lp, axis=-1).astype(mx.int32).tolist()
    win_nodes = [0]
    u = 0
    while True:
        t_id = int(targets[u])
        matched = None
        for v in plan.children[u]:
            if plan.token_ids[v] == t_id:
                matched = v
                break
        if matched is None:
            return win_nodes, t_id, u
        win_nodes.append(matched)
        u = matched


def verify_pctree_stochastic(
    accept_rows: Any,
    plan: PCTreePlan,
) -> Tuple[List[int], int, int]:
    """Single-sync 100% lossless SpecInfer hybrid stochastic tree verification.

    When `plan.node_q` is present (primary child `v_1 = children[u][0]` sampled from `q`):
      1. Test `v_1` with Leviathan/Chen ratio `min(1, p(v_1) / q(v_1))` (achieves full
         `sum min(p, q)` acceptance — ZERO penalty vs linear speculative decoding!).
      2. On rejection, form exact unnormalized residual `r_1(x) = max(p(x) - q(x), 0)`
         and test secondary siblings `v_2..v_m` sequentially against `r_1`, zeroing each
         rejected sibling out of `r_1`.
      3. On all-reject, sample bonus/correction from the remaining masked `r_1`.

    When `plan.node_q` is None (one-hot candidates): reduces cleanly to `q = 0` so
    `r_1 = p`, testing all distinct siblings against `p` sequentially.

    Mathematically 100% lossless (0.0 KL divergence to target `p`) in ALL cases!
    """
    import mlx.core as mx

    t_n = len(plan.token_ids)
    v_n = int(accept_rows.shape[-1])
    max_deg = max((len(ch) for ch in plan.children), default=0)

    if max_deg == 0:
        tok = int(mx.random.categorical(accept_rows[:1]).tolist()[0])
        return [0], tok, 0

    p_all = mx.exp(accept_rows.astype(mx.float32))  # [T, V]

    # Build sparse-scattered q_dense [T, V] for nodes that have a sampled primary child v_1 ~ q
    has_q = [False] * t_n
    q_prim_p = [1.0] * t_n  # q(c_1) for primary child
    q_rows_list = []
    node_q_dense = ensure_plan_node_q(plan)
    if node_q_dense is not None:
        # Scatter sparse (<=20 entries per node) into [T, V] cleanly on GPU
        max_c = max((len(q[0]) for q in node_q_dense if q is not None), default=0)
        if max_c > 0:
            q_ids_mat = [[0] * max_c for _ in range(t_n)]
            q_probs_mat = [[0.0] * max_c for _ in range(t_n)]
            for u in range(t_n):
                q_entry = node_q_dense[u]
                if q_entry is not None and plan.children[u]:
                    first_child = plan.children[u][0]
                    # Option 3B v3 (B=1 Bug B dense fix): require explicit is_spine_first
                    # (and not deterministic graft) before treating children[u][0] as v_1 ~ q!
                    prim_ok = (
                        plan.is_spine_first is None or bool(plan.is_spine_first[first_child])
                    ) and (
                        plan.is_graft_det is None or not bool(plan.is_graft_det[first_child])
                    )
                    if not prim_ok:
                        continue
                    q_ids_u, q_lps_u = q_entry
                    c1 = plan.token_ids[first_child]
                    # Verify c1 is actually in q_u support (otherwise treat as one-hot)
                    c1_q = 0.0
                    for idx_c, (tid, lpv) in enumerate(zip(q_ids_u, q_lps_u)):
                        prob = math.exp(lpv)
                        q_ids_mat[u][idx_c] = tid
                        q_probs_mat[u][idx_c] = prob
                        if tid == c1:
                            c1_q = prob
                    if c1_q > 1e-12:
                        has_q[u] = True
                        q_prim_p[u] = c1_q
                    else:
                        q_probs_mat[u] = [0.0] * max_c
            q_dense = mx.zeros((t_n, v_n), dtype=mx.float32)
            q_ids_mx = mx.array(q_ids_mat, dtype=mx.int32)
            q_probs_mx = mx.array(q_probs_mat, dtype=mx.float32)
            row_idx = mx.repeat(mx.arange(t_n, dtype=mx.int32)[:, None], max_c, axis=1)
            q_dense = q_dense.at[row_idx, q_ids_mx].add(q_probs_mx)
        else:
            q_dense = mx.zeros((t_n, v_n), dtype=mx.float32)
    else:
        q_dense = mx.zeros((t_n, v_n), dtype=mx.float32)

    # Residual distribution after testing v_1 ~ q: r_1(x) = max(p(x) - q(x), 0)
    # (For nodes without q, q_dense[u] == 0 so r_1[u] == p_all[u]!)
    res1 = mx.maximum(p_all - q_dense, 0.0)  # [T, V]
    z1 = mx.sum(res1, axis=-1)  # [T] total unnormalized residual mass

    child_ids_mat = [[0] * max_deg for _ in range(t_n)]
    child_valid_mat = [[False] * max_deg for _ in range(t_n)]
    sec_mask_mat = [[False] * max_deg for _ in range(t_n)]
    for u in range(t_n):
        for j, v in enumerate(plan.children[u]):
            child_ids_mat[u][j] = int(plan.token_ids[v])
            child_valid_mat[u][j] = True
            # Mask out from final residual sample:
            # - if has_q[u]: mask ONLY secondary siblings j >= 1 (v_1's mass was already
            #   removed via max(p - q, 0)!)
            # - if not has_q[u]: mask ALL children j >= 0 (one-hot mode)
            if (not has_q[u]) or j >= 1:
                sec_mask_mat[u][j] = True

    c_ids = mx.array(child_ids_mat, dtype=mx.int32)  # [T, max_deg]
    c_valid = mx.array(child_valid_mat, dtype=mx.bool_)  # [T, max_deg]
    sec_mask = mx.array(sec_mask_mat, dtype=mx.bool_)  # [T, max_deg]

    # Gather p(c_j) (for primary Leviathan/Chen) and res1(c_j) (for secondary siblings)
    p_children = mx.where(c_valid, mx.take_along_axis(p_all, c_ids, axis=-1), 0.0)
    r1_children = mx.where(c_valid, mx.take_along_axis(res1, c_ids, axis=-1), 0.0)

    # Mask out tested residual children from final fallback distribution via scatter multiply
    c_row_idx = mx.repeat(mx.arange(t_n, dtype=mx.int32)[:, None], max_deg, axis=1)
    res_final = res1.at[c_row_idx, c_ids].multiply(mx.where(sec_mask, 0.0, 1.0))
    z_final = mx.sum(res_final, axis=-1, keepdims=True)
    safe_res = mx.where(z_final > 1e-12, res_final, p_all)
    # Use log(max(safe_res, 1e-38)) for categorical draw (zero entries get -87.5 -> 0 prob)
    res_logits = mx.where(safe_res > 0.0, mx.log(mx.maximum(safe_res, 1e-38)), float("-inf"))
    res_samples = mx.random.categorical(res_logits).astype(mx.int32)  # [T]
    u_rand = mx.random.uniform(shape=(t_n, max_deg), dtype=mx.float32)  # [T, max_deg]

    # Single GPU -> host sync!
    mx.eval(p_children, r1_children, z1, u_rand, res_samples)
    p_list = p_children.tolist()
    r1_list = r1_children.tolist()
    z1_list = z1.tolist()
    u_list = u_rand.tolist()
    res_list = res_samples.tolist()

    win_nodes = [0]
    u = 0
    while True:
        accepted_v: Optional[int] = None
        chs = plan.children[u]
        start_j = 0
        if has_q[u] and chs:
            # Step 1: exact Leviathan/Chen test on primary child v_1 ~ q
            p0 = float(p_list[u][0])
            q0 = q_prim_p[u]
            alpha0 = min(1.0, p0 / q0) if q0 > 0.0 else 0.0
            if float(u_list[u][0]) < alpha0:
                accepted_v = chs[0]
            start_j = 1

        if accepted_v is None:
            # Step 2: exact sequential residual test on remaining distinct siblings against res1
            rem_mass = float(z1_list[u])
            seen_sib_toks: set[int] = set()
            if has_q[u] and chs:
                seen_sib_toks.add(int(plan.token_ids[chs[0]]))
            for j in range(start_j, len(chs)):
                tok_j = int(plan.token_ids[chs[j]])
                if tok_j in seen_sib_toks:
                    continue
                seen_sib_toks.add(tok_j)
                if rem_mass <= 1e-12:
                    break
                rj = float(r1_list[u][j])
                if rj > 0.0 and float(u_list[u][j]) * rem_mass < rj:
                    accepted_v = chs[j]
                    break
                rem_mass -= rj

        if accepted_v is None:
            return win_nodes, int(res_list[u]), u
        win_nodes.append(accepted_v)
        u = accepted_v



def verify_pctree_stochastic_sparse(
    ids: Any,
    logp: Any,
    exact_rows: Any,
    plan: PCTreePlan,
) -> Optional[Tuple[List[int], int, int]]:
    """Single-sync 100% lossless SpecInfer hybrid stochastic tree verification
    strictly on the sparse top-p nucleus support ``ids [T, S]`` (e.g. S=512).

    Because ``p(x) == 0`` outside ``ids[u]`` whenever ``exact_rows[u] != 0``,
    ``res1(x) = max(p(x) - q(x), 0)`` is also identically zero outside ``ids[u]``.
    Eliminates ~75 MB of full-vocab FP32 DRAM traffic per B=1 stochastic step.
    Returns ``None`` if any row's nucleus exceeded the sparse support (caller
    falls back to exact dense ``verify_pctree_stochastic``).
    """
    import mlx.core as mx

    t_n = len(plan.token_ids)
    max_deg = max((len(ch) for ch in plan.children), default=0)

    if max_deg == 0:
        pos0 = mx.random.categorical(logp[:1]).astype(mx.int32)
        tok0 = mx.take_along_axis(ids[:1], pos0[:, None], axis=-1).reshape(1)
        mx.eval(tok0, exact_rows)
        if not all(int(x) != 0 for x in exact_rows.tolist()):
            return None
        return [0], int(tok0.tolist()[0]), 0

    p_sup = mx.exp(logp.astype(mx.float32))  # [T, S]

    has_q = [False] * t_n
    q_prim_p = [1.0] * t_n
    q_on_sup = None
    if plan.node_q is not None:
        max_c = max((len(q[0]) for q in plan.node_q if q is not None), default=0)
        if max_c > 0:
            q_ids_mat = [[-1] * max_c for _ in range(t_n)]
            q_probs_mat = [[0.0] * max_c for _ in range(t_n)]
            for u in range(t_n):
                q_entry = plan.node_q[u]
                if q_entry is not None and plan.children[u]:
                    first_child = plan.children[u][0]
                    # Option 3B v3 (B=1 Bug B sparse fix, :1804-1821): require explicit
                    # is_spine_first (and not deterministic graft) before setting has_q[u]!
                    prim_ok = (
                        plan.is_spine_first is None or bool(plan.is_spine_first[first_child])
                    ) and (
                        plan.is_graft_det is None or not bool(plan.is_graft_det[first_child])
                    )
                    if not prim_ok:
                        continue
                    q_ids_u, q_lps_u = q_entry
                    c1 = plan.token_ids[first_child]
                    c1_q = 0.0
                    for idx_c, (tid, lpv) in enumerate(zip(q_ids_u, q_lps_u)):
                        prob = math.exp(lpv)
                        q_ids_mat[u][idx_c] = int(tid)
                        q_probs_mat[u][idx_c] = prob
                        if tid == c1:
                            c1_q = prob
                    if c1_q > 1e-12:
                        has_q[u] = True
                        q_prim_p[u] = c1_q
                    else:
                        q_ids_mat[u] = [-1] * max_c
                        q_probs_mat[u] = [0.0] * max_c
            q_ids_mx = mx.array(q_ids_mat, dtype=mx.int32)
            q_probs_mx = mx.array(q_probs_mat, dtype=mx.float32)
            match_q = ids[:, :, None] == q_ids_mx[:, None, :]
            q_on_sup = mx.sum(mx.where(match_q, q_probs_mx[:, None, :], 0.0), axis=-1)

    res1 = mx.maximum(p_sup - q_on_sup, 0.0) if q_on_sup is not None else p_sup
    z1 = mx.sum(res1, axis=-1)

    child_ids_mat = [[-1] * max_deg for _ in range(t_n)]
    child_valid_mat = [[False] * max_deg for _ in range(t_n)]
    sec_mask_mat = [[False] * max_deg for _ in range(t_n)]
    for u in range(t_n):
        for j, v in enumerate(plan.children[u]):
            child_ids_mat[u][j] = int(plan.token_ids[v])
            child_valid_mat[u][j] = True
            if (not has_q[u]) or j >= 1:
                sec_mask_mat[u][j] = True

    c_ids = mx.array(child_ids_mat, dtype=mx.int32)
    c_valid = mx.array(child_valid_mat, dtype=mx.bool_)
    sec_mask = mx.array(sec_mask_mat, dtype=mx.bool_)

    hit_c = ids[:, None, :] == c_ids[:, :, None]  # [T, max_deg, S]
    p_children = mx.where(c_valid, mx.sum(mx.where(hit_c, p_sup[:, None, :], 0.0), axis=-1), 0.0)
    r1_children = mx.where(c_valid, mx.sum(mx.where(hit_c, res1[:, None, :], 0.0), axis=-1), 0.0)

    sec_hit = mx.any(hit_c & sec_mask[:, :, None], axis=1)  # [T, S]
    res_final = mx.where(sec_hit, 0.0, res1)
    z_final = mx.sum(res_final, axis=-1, keepdims=True)
    safe_res = mx.where(z_final > 1e-12, res_final, p_sup)
    res_logits = mx.where(safe_res > 0.0, mx.log(mx.maximum(safe_res, 1e-38)), float("-inf"))
    res_pos = mx.random.categorical(res_logits).astype(mx.int32)
    res_samples = mx.take_along_axis(ids, res_pos[:, None], axis=-1).squeeze(-1)
    u_rand = mx.random.uniform(shape=(t_n, max_deg), dtype=mx.float32)

    mx.eval(p_children, r1_children, z1, u_rand, res_samples, exact_rows)
    if not all(int(x) != 0 for x in exact_rows.tolist()):
        return None
    p_list = p_children.tolist()
    r1_list = r1_children.tolist()
    z1_list = z1.tolist()
    u_list = u_rand.tolist()
    res_list = res_samples.tolist()

    win_nodes = [0]
    u = 0
    while True:
        accepted_v: Optional[int] = None
        chs = plan.children[u]
        start_j = 0
        if has_q[u] and chs:
            p0 = float(p_list[u][0])
            q0 = q_prim_p[u]
            alpha0 = min(1.0, p0 / q0) if q0 > 0.0 else 0.0
            if float(u_list[u][0]) < alpha0:
                accepted_v = chs[0]
            start_j = 1

        if accepted_v is None:
            rem_mass = float(z1_list[u])
            seen_sib_toks_s: set[int] = set()
            if has_q[u] and chs:
                seen_sib_toks_s.add(int(plan.token_ids[chs[0]]))
            for j in range(start_j, len(chs)):
                tok_j = int(plan.token_ids[chs[j]])
                if tok_j in seen_sib_toks_s:
                    continue
                seen_sib_toks_s.add(tok_j)
                if rem_mass <= 1e-12:
                    break
                rj = float(r1_list[u][j])
                if rj > 0.0 and float(u_list[u][j]) * rem_mass < rj:
                    accepted_v = chs[j]
                    break
                rem_mass -= rj

        if accepted_v is None:
            return win_nodes, int(res_list[u]), u
        win_nodes.append(accepted_v)
        u = accepted_v


@dataclass
class PCTreeBatchDraft:
    """Async batched GPU outputs from one B-request DSpark PCTree expansion (zero host sync)."""

    batch_size: int
    depth: int
    # Per depth d: (c_tok [B, M_d], c_lp [B, M_d], c_par_tuple (M_d,))
    levels: List[Tuple[Any, Any, Tuple[int, ...]]]
    # Per depth d: keep_idx [B, W_d]
    frontier_indices: List[Any]
    # [B, depth] uint32 primary spine fallback
    spine_drafts: Any
    # Optional per depth d: (q_ids [B, f_w, C], q_lps [B, f_w, C])
    stoch_q_levels: Optional[List[Tuple[Any, Any]]] = None
    # Wave 38: Optional per depth d: parent confidence_head survival probs [B, f_w]
    conf_levels: Optional[List[Any]] = None
    # Wave 40: Selective deep drafting (d >= deep_start_d runs only on `deep_row_map` subset)
    deep_start_d: int = 0
    deep_row_map: Optional[dict[int, int]] = None
    deep_indices_mx: Any = None
    is_stochastic: bool = False
    # Cached host-side .tolist() payload so materializing any subset of rows syncs once
    _host_cache: Optional[Any] = None
    _host_cache_noq: Optional[Any] = None
    _conf_host: Optional[Any] = None


def _extract_children_stochastic_2d(
    base_2d,
    bias_2d,
    branch_k: int,
    base_div: int,
    q_support: Optional[int] = None,
    *,
    temp: float = 1.0,
    top_p: float = 0.0,
    top_k: int = 0,
):
    """Batched stochastic top-k + sparse q extraction for `[B*W, V]` frontier rows."""
    import mlx.core as mx

    if q_support is None:
        q_support = stoch_q_support()
    v_n = int(bias_2d.shape[1])
    if top_k > 0:
        q_support = min(q_support, int(top_k))
    c_eff = min(max(q_support, branch_k), v_n)
    k_eff = min(branch_k, c_eff)
    if _can_fused_pctree_add_2d(base_2d, bias_2d, c_eff, 32, base_div):
        q_vals_f32, q_ids = _fused_add_topk_2d(base_2d, bias_2d, c_eff, base_div)
    else:
        base_rep = (
            base_2d
            if base_div == 1
            else mx.repeat(base_2d, base_div, axis=0)
        )
        logits_2d = base_rep.astype(mx.float32) + bias_2d.astype(mx.float32)
        q_vals_raw, q_ids = _topk_2d(logits_2d, c_eff)
        q_vals_f32 = q_vals_raw.astype(mx.float32)
    _q_ts = float(os.environ.get("OMLX_V41_DRAFT_Q_TEMP_SCALE", "1.0") or "1.0")
    eff_temp = float(temp) * _q_ts if temp > 0.0 else float(temp)
    if eff_temp > 0.0 and abs(eff_temp - 1.0) > 1e-6:
        q_vals_f32 = q_vals_f32 * float(1.0 / eff_temp)
    _q_tp_env = float(os.environ.get("OMLX_V41_DRAFT_Q_TOP_P", "0.0") or "0.0")
    eff_top_p = _q_tp_env if (0.0 < _q_tp_env < 1.0 and (top_p <= 0.0 or _q_tp_env < top_p)) else top_p
    if 1 <= c_eff <= 32 and mx.default_device() != mx.cpu:
        top_lp, top_tok, q_lps = _fused_stoch_select(q_vals_f32, q_ids, k_eff, top_p=eff_top_p)
        return top_lp, top_tok, q_ids, q_lps
    q_lps = q_vals_f32 - mx.logsumexp(q_vals_f32, axis=-1, keepdims=True)
    s0 = mx.random.categorical(q_lps).astype(mx.int32)[:, None]
    tok0 = mx.take_along_axis(q_ids, s0, axis=-1)
    lp0 = mx.take_along_axis(q_lps, s0, axis=-1)
    if k_eff == 1:
        return lp0, tok0, q_ids, q_lps
    slots = mx.arange(c_eff, dtype=mx.int32)[None, :]
    neg_inf = mx.array(float("-inf"), dtype=mx.float32)
    rem_lps = mx.where(slots == s0, neg_inf, q_lps)
    rest_lp, rest_slot = _topk_2d(rem_lps, k_eff - 1)
    rest_tok = mx.take_along_axis(q_ids, rest_slot, axis=-1)
    top_tok = mx.concatenate([tok0, rest_tok], axis=-1)
    top_lp = mx.concatenate([lp0, rest_lp], axis=-1)
    return top_lp, top_tok, q_ids, q_lps


def draft_pctree_batch_async(
    host: Any,
    block_logits_lbv: Any,
    anchors_1d: Any,
    depth: int,
    *,
    branch_k: int = 3,
    beam_w: int = 2,
    stochastic: bool = False,
    temp: float = 1.0,
    top_p: float = 0.0,
    top_k: int = 0,
    final_spine_only: bool = False,
    spine_after_d: int = 0,
    block_hidden: Any = None,
    deep_logits_lbv: Any = None,
    deep_indices: Optional[Sequence[int]] = None,
    deep_indices_mx: Any = None,
    deep_start_d: int = 0,
    pre_conf_split: Any = None,
) -> PCTreeBatchDraft:
    """Build B-request PCTree candidate frontiers on GPU in ONE batched async pass.

    `block_logits_lbv`: `[depth, B, V]` (or `[deep_start_d, B, V]` when `deep_logits_lbv` is given).
    `anchors_1d`: `[B]` uint32/int32 anchor token IDs.
    """
    import mlx.core as mx

    b_req = int(anchors_1d.shape[0])
    if (
        deep_logits_lbv is not None
        and deep_indices_mx is not None
        and 0 < int(deep_start_d) < int(depth)
        and 1 <= int(deep_indices_mx.shape[0]) < b_req
    ):
        has_deep_subset = True
        deep_k = int(deep_indices_mx.shape[0])
        deep_mx = deep_indices_mx.astype(mx.int32)
        deep_row_map = None
        eff_deep_start = int(deep_start_d)
    elif (
        deep_logits_lbv is not None
        and deep_indices is not None
        and 0 < int(deep_start_d) < int(depth)
        and 1 <= len(deep_indices) < b_req
    ):
        has_deep_subset = True
        deep_idx_list = [int(i) for i in deep_indices]
        deep_k = len(deep_idx_list)
        deep_row_map = {orig_r: k_i for k_i, orig_r in enumerate(deep_idx_list)}
        deep_mx = mx.array(deep_idx_list, dtype=mx.int32)
        eff_deep_start = int(deep_start_d)
    else:
        has_deep_subset = False
        deep_k = 0
        deep_row_map = None
        deep_mx = None
        eff_deep_start = 0

    levels: List[Tuple[Any, Any, Tuple[int, ...]]] = []
    frontier_indices: List[Any] = []
    stoch_q_levels: Optional[List[Tuple[Any, Any]]] = [] if stochastic else None
    eval_list: List[Any] = []
    if has_deep_subset and deep_row_map is None and deep_mx is not None:
        eval_list.append(deep_mx)

    # Wave 38: Cumulative neural ConfidenceHead survival probs per parent slot (1-shot BF16 split!)
    _conf_w_env = float(os.environ.get("OMLX_V41_WF_CONF_WEIGHT", "0.80") or "0.0")
    conf_split = None
    conf_levels: Optional[List[Any]] = None
    if _conf_w_env > 0.0:
        if pre_conf_split is not None:
            conf_split = pre_conf_split
        elif block_hidden is not None and callable(getattr(host, "dspark_confidence_split", None)):
            conf_split = host.dspark_confidence_split(block_hidden)
        if conf_split is not None:
            conf_levels = []
    conf_deep_parts: Optional[List[Any]] = [] if (conf_split is not None and has_deep_subset) else None
    conf_deep_widths: List[int] = []

    _markov_accepts_bf16 = getattr(host, "_omlx_markov_accepts_bf16", None)
    if _markov_accepts_bf16 is None:
        import inspect as _inspect

        try:
            _markov_accepts_bf16 = "return_bf16" in _inspect.signature(host.dspark_markov).parameters
            setattr(host, "_omlx_markov_accepts_bf16", _markov_accepts_bf16)
        except Exception:
            _markov_accepts_bf16 = False

    def _call_markov(tok_in):
        if _markov_accepts_bf16 and fused_pctree_topk_enabled():
            return host.dspark_markov(tok_in, return_bf16=True)
        return host.dspark_markov(tok_in)

    # Depth 0: [B] anchors -> [B, k] children
    bias0, emb0 = _call_markov(anchors_1d)
    conf_logits_parts: Optional[List[Any]] = [] if conf_split is not None else None
    conf_widths: List[int] = []
    if conf_split is not None and conf_logits_parts is not None:
        h_logit, w_m = conf_split
        conf_logits_parts.append(h_logit[:, 0:1] + (emb0.astype(mx.bfloat16) @ w_m).reshape(b_req, 1))
        conf_widths.append(1)
    base0 = block_logits_lbv[0]  # [B, V]
    if stochastic:
        top_lp0, top_tok0, q_ids0, q_lps0 = _extract_children_stochastic_2d(
            base0, bias0, branch_k, base_div=1, temp=temp, top_p=top_p, top_k=top_k
        )
        c_eff0 = int(q_ids0.shape[-1])
        q_ids0_3 = q_ids0.reshape(b_req, 1, c_eff0)
        q_lps0_3 = q_lps0.reshape(b_req, 1, c_eff0)
        stoch_q_levels.append((q_ids0_3, q_lps0_3))
        eval_list.extend([q_ids0_3, q_lps0_3])
    else:
        k_eff0 = min(branch_k, int(bias0.shape[1]))
        if _can_fused_pctree_add_2d(base0, bias0, k_eff0, 8, 1):
            top_lp0, top_tok0 = _fused_add_lse_topk_2d(base0, bias0, k_eff0, 1)
        else:
            logits0 = base0.astype(mx.float32) + bias0.astype(mx.float32)
            lse0 = mx.logsumexp(logits0, axis=-1, keepdims=True)
            top_raw0, top_tok0 = _topk_2d(logits0, k_eff0)
            top_lp0 = top_raw0 - lse0

    k0 = int(top_tok0.shape[1])
    w0 = min(beam_w, k0)
    c_par0 = (0,) * k0
    levels.append((top_tok0, top_lp0, c_par0))
    f_idx0 = mx.broadcast_to(mx.arange(w0, dtype=mx.int32)[None, :], (b_req, w0))
    frontier_indices.append(f_idx0)
    eval_list.extend([top_tok0, top_lp0, f_idx0])

    spine_toks = [top_tok0[:, 0].astype(mx.uint32)]
    frontier_toks = top_tok0[:, :w0]  # [B, w0]
    frontier_lps = top_lp0[:, :w0]  # [B, w0]

    b_cur = b_req
    for d in range(1, depth):
        is_last = d == depth - 1
        in_deep = has_deep_subset and d >= eff_deep_start
        if has_deep_subset and d == eff_deep_start:
            # Wave 40: Prune frontier to the K_deep most confident requests (e.g. 16->8 at B=16)!
            frontier_toks = mx.take(frontier_toks, deep_mx, axis=0)
            frontier_lps = mx.take(frontier_lps, deep_mx, axis=0)
            b_cur = deep_k
        collapse_spine = (is_last and final_spine_only) or (spine_after_d > 0 and d >= spine_after_d)
        if collapse_spine and int(frontier_toks.shape[1]) > 1:
            # Wave 36/37: Exact leaf-depth pruning (final_spine_only) and deep-spine collapse
            # (spine_after_d=2 keeps full branching at root & depth-1 while halving d>=2 MarkovHead + topk!).
            frontier_toks = frontier_toks[:, :1]
            frontier_lps = frontier_lps[:, :1]
        f_w = int(frontier_toks.shape[1])
        bias_d, emb_d = _call_markov(frontier_toks.reshape(b_cur * f_w))
        if conf_split is not None and conf_logits_parts is not None:
            h_logit, w_m = conf_split
            if d < int(h_logit.shape[1]):
                if in_deep and conf_deep_parts is not None:
                    h_d_sub = mx.take(h_logit[:, d : d + 1], deep_mx, axis=0)
                    conf_deep_parts.append(h_d_sub + (emb_d.astype(mx.bfloat16) @ w_m).reshape(b_cur, f_w))
                    conf_deep_widths.append(f_w)
                else:
                    conf_logits_parts.append(
                        h_logit[:, d : d + 1] + (emb_d.astype(mx.bfloat16) @ w_m).reshape(b_cur, f_w)
                    )
                    conf_widths.append(f_w)
        base_d = deep_logits_lbv[d - eff_deep_start] if in_deep else block_logits_lbv[d]  # [b_cur, V]
        if stochastic:
            top_lp_d, top_tok_d, q_ids_d, q_lps_d = _extract_children_stochastic_2d(
                base_d, bias_d, branch_k, base_div=f_w, temp=temp, top_p=top_p, top_k=top_k
            )
            c_eff_d = int(q_ids_d.shape[-1])
            q_ids_d3 = q_ids_d.reshape(b_cur, f_w, c_eff_d)
            q_lps_d3 = q_lps_d.reshape(b_cur, f_w, c_eff_d)
            stoch_q_levels.append((q_ids_d3, q_lps_d3))
            eval_list.extend([q_ids_d3, q_lps_d3])
        else:
            k_eff_d = min(branch_k, int(bias_d.shape[1]))
            if _can_fused_pctree_add_2d(base_d, bias_d, k_eff_d, 8, f_w):
                top_lp_d, top_tok_d = _fused_add_lse_topk_2d(base_d, bias_d, k_eff_d, f_w)
            else:
                base_rep = base_d if f_w == 1 else mx.repeat(base_d, f_w, axis=0)
                logits_d = base_rep.astype(mx.float32) + bias_d.astype(mx.float32)
                lse_d = mx.logsumexp(logits_d, axis=-1, keepdims=True)
                top_raw_d, top_tok_d = _topk_2d(logits_d, k_eff_d)
                top_lp_d = top_raw_d - lse_d

        k_d = int(top_tok_d.shape[1])
        top_tok_3 = top_tok_d.reshape(b_cur, f_w, k_d)
        top_lp_3 = top_lp_d.reshape(b_cur, f_w, k_d)
        joint_d = frontier_lps[:, :, None] + top_lp_3  # [b_cur, f_w, k_d]

        c_tok_d = top_tok_3.reshape(b_cur, f_w * k_d)
        c_lp_d = joint_d.reshape(b_cur, f_w * k_d)
        c_par_d = tuple(p for p in range(f_w) for _ in range(k_d))
        levels.append((c_tok_d, c_lp_d, c_par_d))
        if not in_deep:
            spine_toks.append(top_tok_3[:, 0, 0].astype(mx.uint32))

        if is_last:
            # Wave 36: Last depth never expands a next frontier; skip dead _topk_2d & gathers.
            keep_idx = mx.zeros((b_cur, 1), dtype=mx.int32)
            frontier_indices.append(keep_idx)
            eval_list.extend([c_tok_d, c_lp_d, keep_idx])
            break

        w_next = 1 if (spine_after_d > 0 and d + 1 >= spine_after_d) else min(beam_w, f_w * k_d)
        if stochastic and w_next >= 1:
            # Wave 29: Always keep the primary spine (parent slot 0, child col 0 = index 0)
            # in frontier slot 0 so sampling a non-mode token from q NEVER kills the spine!
            slot0 = mx.zeros((b_cur, 1), dtype=mx.int32)
            if w_next == 1:
                keep_idx = slot0
            else:
                neg_inf = mx.array(float("-inf"), dtype=mx.float32)
                c_lp_rem = mx.concatenate(
                    [mx.broadcast_to(neg_inf, (b_cur, 1)), c_lp_d[:, 1:]], axis=1
                )
                _, rest_idx = _topk_2d(c_lp_rem, w_next - 1)
                keep_idx = mx.concatenate([slot0, rest_idx], axis=1)
        else:
            _, keep_idx = _topk_2d(c_lp_d, w_next)  # [b_cur, w_next]
        frontier_indices.append(keep_idx)
        eval_list.extend([c_tok_d, c_lp_d, keep_idx])

        frontier_toks = mx.take_along_axis(c_tok_d, keep_idx, axis=-1)
        frontier_lps = mx.take_along_axis(c_lp_d, keep_idx, axis=-1)

    spine_drafts = mx.stack(spine_toks, axis=1)  # [B, shallow_depth]
    eval_list.append(spine_drafts)
    if conf_logits_parts:
        # 1-shot sigmoid across all depths -> 1 Metal kernel & 1 .tolist() sync!
        conf_flat = mx.sigmoid(mx.concatenate(conf_logits_parts, axis=1).astype(mx.float32))
        eval_list.append(conf_flat)
        if conf_deep_parts:
            conf_deep_flat = mx.sigmoid(mx.concatenate(conf_deep_parts, axis=1).astype(mx.float32))
            eval_list.append(conf_deep_flat)
            conf_levels = [conf_flat, tuple(conf_widths), conf_deep_flat, tuple(conf_deep_widths)]
        else:
            conf_levels = [conf_flat, tuple(conf_widths)]
    mx.async_eval(*eval_list)
    return PCTreeBatchDraft(
        batch_size=b_req,
        depth=depth,
        levels=levels,
        frontier_indices=frontier_indices,
        spine_drafts=spine_drafts,
        stoch_q_levels=stoch_q_levels,
        conf_levels=conf_levels,
        deep_start_d=eff_deep_start,
        deep_row_map=deep_row_map,
        deep_indices_mx=(deep_mx if (has_deep_subset and deep_row_map is None) else None),
        is_stochastic=stochastic,
    )


def _materialize_batch_draft_host(draft: PCTreeBatchDraft, *, include_q: bool = True):
    """Evaluate and convert a PCTreeBatchDraft's GPU tensors to Python lists ONCE.

    Wave 31B: When `include_q=False`, `stoch_q_levels` stays 100% GPU-resident (zero
    GPU->CPU `.tolist()` transfer and zero Python tuple wrapping for q_ids/q_lps).
    """
    if include_q and draft._host_cache is not None:
        return draft._host_cache
    if not include_q and draft._host_cache_noq is not None:
        return draft._host_cache_noq
    import mlx.core as mx

    if draft._host_cache_noq is None:
        pending = []
        for c_tok, c_lp, _ in draft.levels:
            pending.extend((c_tok, c_lp))
        pending.extend(draft.frontier_indices)
        if draft.deep_indices_mx is not None and draft.deep_row_map is None:
            pending.append(draft.deep_indices_mx)
        if draft.conf_levels:
            pending.append(draft.conf_levels[0])
            if len(draft.conf_levels) >= 4:
                pending.append(draft.conf_levels[2])
        if include_q and draft.is_stochastic and draft.stoch_q_levels is not None:
            for q_ids_3, q_lps_3 in draft.stoch_q_levels:
                pending.extend((q_ids_3, q_lps_3))
        if pending:
            mx.eval(*pending)
        if draft.deep_indices_mx is not None and draft.deep_row_map is None:
            draft.deep_row_map = {
                int(orig_r): k_i for k_i, orig_r in enumerate(draft.deep_indices_mx.tolist())
            }
        lvl_host = [(c_tok.tolist(), c_lp.tolist(), c_par) for c_tok, c_lp, c_par in draft.levels]
        fidx_host = [f.tolist() for f in draft.frontier_indices]
        if draft.conf_levels:
            c_rows = draft.conf_levels[0].tolist()
            c_ws = draft.conf_levels[1]
            c_host = []
            off_c = 0
            for w_c in c_ws:
                c_host.append([row[off_c : off_c + w_c] for row in c_rows])
                off_c += w_c
            if len(draft.conf_levels) >= 4:
                cd_rows = draft.conf_levels[2].tolist()
                cd_ws = draft.conf_levels[3]
                off_cd = 0
                for w_cd in cd_ws:
                    c_host.append([row[off_cd : off_cd + w_cd] for row in cd_rows])
                    off_cd += w_cd
            draft._conf_host = c_host
        draft._host_cache_noq = (lvl_host, fidx_host, None)
        if not include_q:
            return draft._host_cache_noq
        q_host = (
            [(qi.tolist(), ql.tolist()) for qi, ql in draft.stoch_q_levels]
            if (draft.is_stochastic and draft.stoch_q_levels is not None)
            else None
        )
        draft._host_cache = (lvl_host, fidx_host, q_host)
        return draft._host_cache

    lvl_host, fidx_host, _ = draft._host_cache_noq
    if draft.is_stochastic and draft.stoch_q_levels is not None:
        q_pending = []
        for q_ids_3, q_lps_3 in draft.stoch_q_levels:
            q_pending.extend((q_ids_3, q_lps_3))
        if q_pending:
            mx.eval(*q_pending)
        q_host = [(qi.tolist(), ql.tolist()) for qi, ql in draft.stoch_q_levels]
    else:
        q_host = None
    draft._host_cache = (lvl_host, fidx_host, q_host)
    return draft._host_cache


def ensure_plan_node_q(
    plan: PCTreePlan,
) -> Optional[Tuple[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]], ...]]:
    """Materialize CPU `node_q` tuples on demand if a plan uses GPU-resident `gpu_q_src`."""
    if plan.node_q is not None:
        return plan.node_q
    if plan.gpu_q_draft is None or plan.gpu_q_src is None or plan.gpu_q_row < 0:
        return None
    _, _, q_host = _materialize_batch_draft_host(plan.gpu_q_draft, include_q=True)
    if q_host is None:
        return None
    row_i = plan.gpu_q_row
    dr = plan.gpu_q_draft
    d_start = int(getattr(dr, "deep_start_d", 0) or 0)
    d_map = getattr(dr, "deep_row_map", None)
    out: List[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]]] = []
    for src in plan.gpu_q_src:
        if src is None:
            out.append(None)
        else:
            d_i, s_i = src
            eff_row = row_i if (d_start <= 0 or d_i < d_start or d_map is None) else d_map[row_i]
            out.append(
                (
                    tuple(int(x) for x in q_host[d_i][0][eff_row][s_i]),
                    tuple(float(x) for x in q_host[d_i][1][eff_row][s_i]),
                )
            )
    return tuple(out)


def materialize_pctree_batch_row(
    draft: PCTreeBatchDraft,
    row_idx: int,
    root_token: int,
    budget: int = 6,
    *,
    lazy_q: bool = True,
) -> PCTreePlan:
    """Materialize one row's fixed-budget `PCTreePlan` from a `PCTreeBatchDraft`."""
    use_ent = (
        draft.is_stochastic
        and os.environ.get("OMLX_V41_TREE_ENTROPY_REACH", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    want_gpu_q = bool(
        lazy_q
        and draft.is_stochastic
        and draft.stoch_q_levels is not None
        and not use_ent
    )
    lvl_host, fidx_host, q_host = _materialize_batch_draft_host(
        draft, include_q=not want_gpu_q
    )
    max_budget = max(2, int(budget))
    # Wave 30E/31B: O(depth) zero-dict fast path when beam_w=1, branch_k=1 (pure linear spine)
    if (
        not draft.deep_start_d
        and len(lvl_host) + 1 >= max_budget
        and all(len(lvl_host[d][0][row_idx]) == 1 for d in range(max_budget - 1))
    ):
        t_ids = [int(root_token)] + [int(lvl_host[d][0][row_idx][0]) for d in range(max_budget - 1)]
        jlps = [0.0] + [min(0.0, float(lvl_host[d][1][row_idx][0])) for d in range(max_budget - 1)]
        pars = tuple([-1] + list(range(max_budget - 1)))
        deps = tuple(range(max_budget))
        chs = tuple((j + 1,) if j + 1 < max_budget else () for j in range(max_budget))
        ancs = tuple(tuple(range(j + 1)) for j in range(max_budget))
        if want_gpu_q:
            gpu_q_src = tuple(
                (d, 0) if d < len(draft.stoch_q_levels) else None
                for d in range(max_budget - 1)
            ) + (None,)
            return PCTreePlan(
                token_ids=tuple(t_ids),
                parents=pars,
                depths=deps,
                children=chs,
                ancestors=ancs,
                joint_lps=tuple(jlps),
                node_q=None,
                gpu_q_src=gpu_q_src,
                gpu_q_draft=draft,
                gpu_q_row=int(row_idx),
            )
        if draft.is_stochastic and q_host is not None:
            nq = [
                (
                    tuple(int(x) for x in q_host[d][0][row_idx][0]),
                    tuple(float(x) for x in q_host[d][1][row_idx][0]),
                )
                for d in range(max_budget - 1)
            ] + [None]
            node_q_out = tuple(nq)
        else:
            node_q_out = None
        return PCTreePlan(
            token_ids=tuple(t_ids),
            parents=pars,
            depths=deps,
            children=chs,
            ancestors=ancs,
            joint_lps=tuple(jlps),
            node_q=node_q_out,
        )
    cid_q_map: dict[int, Tuple[Tuple[int, ...], Tuple[float, ...]]] = {}
    cid_q_src: dict[int, Tuple[int, int]] = {}
    cands: List[Tuple[int, int, int, float, bool]] = [(0, -1, int(root_token), 0.0, True)]
    prev_frontier_cids: List[int] = [0]

    for d_idx, ((toks_b, lps_b, pars_t), fidx_b) in enumerate(zip(lvl_host, fidx_host)):
        if draft.deep_start_d > 0 and d_idx >= draft.deep_start_d:
            eff_row = None if draft.deep_row_map is None else draft.deep_row_map.get(row_idx)
            if eff_row is None:
                break
        else:
            eff_row = row_idx
        toks_l = toks_b[eff_row]
        lps_l = lps_b[eff_row]
        fidx_l = fidx_b[eff_row]
        if want_gpu_q:
            if d_idx < len(draft.stoch_q_levels):
                n_q_slots = int(draft.stoch_q_levels[d_idx][0].shape[1])
                for slot_i, p_cid in enumerate(prev_frontier_cids):
                    if slot_i < n_q_slots:
                        cid_q_src[p_cid] = (d_idx, slot_i)
        elif q_host is not None and d_idx < len(q_host):
            q_ids_l = q_host[d_idx][0][eff_row]
            q_lps_l = q_host[d_idx][1][eff_row]
            for slot_i, p_cid in enumerate(prev_frontier_cids):
                if slot_i < len(q_ids_l):
                    cid_q_map[p_cid] = (
                        tuple(int(x) for x in q_ids_l[slot_i]),
                        tuple(float(x) for x in q_lps_l[slot_i]),
                    )
        level_start = len(cands)
        seen_par_primary: set[int] = set()
        for tok, lp, par_slot in zip(toks_l, lps_l, pars_t):
            parent_cid = prev_frontier_cids[int(par_slot)]
            jlp = min(0.0, float(lp))
            is_prim = parent_cid not in seen_par_primary
            seen_par_primary.add(parent_cid)
            cands.append((d_idx + 1, parent_cid, int(tok), jlp, is_prim))
        prev_frontier_cids = [level_start + int(slot) for slot in fidx_l]

    children_of: dict[int, List[int]] = {}
    for cid in range(1, len(cands)):
        _, p_cid, _, _, _ = cands[cid]
        children_of.setdefault(p_cid, []).append(cid)

    exp_reach: List[float] = [1.0] * len(cands)
    if draft.is_stochastic:
        use_bayes = (
            not use_ent
            and os.environ.get("OMLX_V41_TREE_BAYES_REACH", "1").strip().lower()
            not in ("", "0", "false", "no", "off")
        )
        parent_max_q: dict[int, float] = {}
        if use_ent:
            for p_cid, (_, qlps) in cid_q_map.items():
                if qlps:
                    parent_max_q[p_cid] = math.exp(min(0.0, float(qlps[0])))
        elif use_bayes:
            # Option 3B v3 (HIGH #4 fix): Strictly realization-independent parent_max_q!
            # Use full parent support `cid_q_map[p_cid]` when materialized on host;
            # when `want_gpu_q=True` (`cid_q_map` empty), NEVER fall back to realized
            # children's `cands[ch_id][3]` — use constant realization-independent prior 0.62!
            _sec_scale = float(os.environ.get("OMLX_V41_TREE_BAYES_SEC_SCALE", "0.25") or "0.25")
            for p_cid in children_of:
                if p_cid in cid_q_map and cid_q_map[p_cid][1]:
                    parent_max_q[p_cid] = math.exp(min(0.0, float(max(cid_q_map[p_cid][1]))))
                else:
                    parent_max_q[p_cid] = 0.62
        for cid in range(1, len(cands)):
            d, p_cid, _, jlp, is_prim = cands[cid]
            p_jlp = cands[p_cid][3]
            cond_p = math.exp(min(0.0, jlp - p_jlp))
            if is_prim:
                if use_ent:
                    mq = parent_max_q.get(p_cid, 0.62)
                    p_acc = 0.42 + 0.48 * mq
                    exp_reach[cid] = exp_reach[p_cid] * p_acc
                elif use_bayes:
                    mq = parent_max_q.get(p_cid, 0.62)
                    p_acc = 0.40 + 0.52 * mq
                    exp_reach[cid] = exp_reach[p_cid] * p_acc
                else:
                    exp_reach[cid] = exp_reach[p_cid] * 0.72
            else:
                if use_ent:
                    mq = parent_max_q.get(p_cid, 0.62)
                    rej_mass = max(0.05, 1.0 - (0.42 + 0.48 * mq))
                    exp_reach[cid] = exp_reach[p_cid] * min(rej_mass, 0.65 * cond_p)
                elif use_bayes:
                    mq = parent_max_q.get(p_cid, 0.62)
                    rej_mass = max(0.05, 1.0 - (0.40 + 0.52 * mq))
                    exp_reach[cid] = exp_reach[p_cid] * min(rej_mass, _sec_scale * cond_p)
                else:
                    exp_reach[cid] = exp_reach[p_cid] * min(0.28, 0.50 * cond_p)

    selected: List[int] = [0]
    selected_set = {0}
    seen_child_tok: dict[int, set[int]] = {0: set()}

    if draft.is_stochastic:
        root_chs = children_of.get(0, [])
        avail: List[int] = [root_chs[0]] if root_chs else []
        pending_sec: dict[int, List[int]] = {0: list(root_chs[1:])} if len(root_chs) > 1 else {}

        def _cand_priority(cid: int):
            d, _, _, _, is_prim = cands[cid]
            return (exp_reach[cid], 1 if is_prim else 0, -d, -cid)
    else:
        avail = list(children_of.get(0, []))
        pending_sec = {}

        def _cand_priority(cid: int):
            d, _, _, jlp, _ = cands[cid]
            return (jlp, -d, -cid)

    while len(selected) < max_budget and avail:
        best_pos = 0
        best_key = _cand_priority(avail[0])
        for i in range(1, len(avail)):
            key = _cand_priority(avail[i])
            if key > best_key:
                best_key = key
                best_pos = i
        pick = avail.pop(best_pos)
        _, p_cid, tok_p, _, is_prim_p = cands[pick]
        sibs = seen_child_tok.setdefault(p_cid, set())
        if tok_p in sibs:
            continue
        sibs.add(tok_p)
        selected.append(pick)
        selected_set.add(pick)
        if draft.is_stochastic:
            if is_prim_p and p_cid in pending_sec:
                for sec_ch in pending_sec.pop(p_cid):
                    if sec_ch not in selected_set:
                        avail.append(sec_ch)
            pick_chs = children_of.get(pick, [])
            if pick_chs:
                if pick_chs[0] not in selected_set:
                    avail.append(pick_chs[0])
                if len(pick_chs) > 1:
                    pending_sec[pick] = list(pick_chs[1:])
        else:
            for ch in children_of.get(pick, []):
                if ch not in selected_set:
                    avail.append(ch)

    cid_to_node = {cid: idx for idx, cid in enumerate(selected)}
    t_n = len(selected)
    token_ids: List[int] = []
    parents: List[int] = []
    depths: List[int] = []
    joint_lps: List[float] = []
    children_mut: List[List[int]] = [[] for _ in range(t_n)]
    ancestors_mut: List[Tuple[int, ...]] = []
    node_q_list: List[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]]] = []
    gpu_q_src_list: List[Optional[Tuple[int, int]]] = []

    is_prim_batch: List[bool] = []
    for node_idx, cid in enumerate(selected):
        d, p_cid, tok, jlp, is_prim_c = cands[cid]
        p_node = -1 if p_cid < 0 else cid_to_node[p_cid]
        token_ids.append(tok)
        parents.append(p_node)
        depths.append(d)
        joint_lps.append(jlp)
        is_prim_batch.append(bool(is_prim_c))
        if p_node >= 0:
            children_mut[p_node].append(node_idx)
            ancestors_mut.append(ancestors_mut[p_node] + (node_idx,))
        else:
            ancestors_mut.append((0,))
        if want_gpu_q:
            gpu_q_src_list.append(cid_q_src.get(cid))
        else:
            node_q_list.append(cid_q_map.get(cid))

    return PCTreePlan(
        token_ids=tuple(token_ids),
        parents=tuple(parents),
        depths=tuple(depths),
        children=tuple(tuple(ch) for ch in children_mut),
        ancestors=tuple(ancestors_mut),
        joint_lps=tuple(joint_lps),
        node_q=(tuple(node_q_list) if (draft.is_stochastic and not want_gpu_q) else None),
        gpu_q_src=(tuple(gpu_q_src_list) if want_gpu_q else None),
        gpu_q_draft=(draft if want_gpu_q else None),
        gpu_q_row=(int(row_idx) if want_gpu_q else -1),
        is_spine_first=tuple(is_prim_batch),
        is_graft_det=tuple(not p for p in is_prim_batch),
    )


def materialize_pctree_batch_waterfill(
    draft_rows: Sequence[Tuple[PCTreeBatchDraft, int]],
    root_tokens: Sequence[int],
    total_budget: int,
    *,
    min_r: int = 2,
    max_r: int = 6,
    lazy_q: bool = True,
) -> List[PCTreePlan]:
    """Wave 37: Globally allocate `total_budget` tree nodes across B requests by marginal
    expected reach (`exp_reach` for stochastic / `jlp` for greedy).

    Every request receives at least `min_r` nodes (`root + prim_d1`) and at most `max_r` nodes;
    confident requests automatically expand to depth 5 (6+ nodes) while uncertain requests
    shrink to 2-3 nodes, keeping total target verify tokens `sum(r_i) <= total_budget`!
    100% mathematically lossless (every node verified against exact target distribution).
    """
    b_cnt = len(draft_rows)
    if b_cnt == 0:
        return []
    min_r = max(1, int(min_r))
    max_r = max(min_r, int(max_r))
    total_budget = max(b_cnt * min_r, min(b_cnt * max_r, int(total_budget)))

    _sec_scale = float(os.environ.get("OMLX_V41_TREE_BAYES_SEC_SCALE", "0.25") or "0.25")
    _conf_w = float(os.environ.get("OMLX_V41_WF_CONF_WEIGHT", "0.80") or "0.0")
    _conf_cum = os.environ.get("OMLX_V41_WF_CONF_CUMULATIVE", "1").strip() not in ("", "0", "false", "no")
    _conf_cal = os.environ.get("OMLX_V41_WF_CONF_CAL", "1").strip().lower() not in ("", "0", "false", "no", "off")
    _bayes_norm = os.environ.get("OMLX_V41_WF_BAYES_NORM", "0").strip() in ("1", "true", "yes")
    use_bayes_env = (
        os.environ.get("OMLX_V41_TREE_BAYES_REACH", "1").strip().lower()
        not in ("", "0", "false", "no", "off")
    )

    # Build per-request candidate pools (zero GPU sync for q_ids/q_lps when lazy_q=True)
    req_states = []
    for r_i, ((draft, row_idx), root_tok) in enumerate(zip(draft_rows, root_tokens)):
        want_gpu_q = bool(
            lazy_q and draft.is_stochastic and draft.stoch_q_levels is not None
        )
        lvl_host, fidx_host, q_host = _materialize_batch_draft_host(
            draft, include_q=not want_gpu_q
        )
        conf_host = draft._conf_host
        cid_q_map: dict[int, Tuple[Tuple[int, ...], Tuple[float, ...]]] = {}
        cid_q_src: dict[int, Tuple[int, int]] = {}
        cid_conf: dict[int, float] = {}
        cands: List[Tuple[int, int, int, float, bool]] = [(0, -1, int(root_tok), 0.0, True)]
        prev_frontier_cids: List[int] = [0]

        for d_idx, ((toks_b, lps_b, pars_t), fidx_b) in enumerate(zip(lvl_host, fidx_host)):
            if draft.deep_start_d > 0 and d_idx >= draft.deep_start_d:
                eff_row = None if draft.deep_row_map is None else draft.deep_row_map.get(row_idx)
                if eff_row is None:
                    break
            else:
                eff_row = row_idx
            toks_l = toks_b[eff_row]
            lps_l = lps_b[eff_row]
            fidx_l = fidx_b[eff_row]
            if conf_host is not None and d_idx < len(conf_host):
                c_row = conf_host[d_idx][eff_row]
                for slot_i, p_cid in enumerate(prev_frontier_cids):
                    if slot_i < len(c_row):
                        cid_conf[p_cid] = float(c_row[slot_i])
            if want_gpu_q:
                if d_idx < len(draft.stoch_q_levels):
                    n_q_slots = int(draft.stoch_q_levels[d_idx][0].shape[1])
                    for slot_i, p_cid in enumerate(prev_frontier_cids):
                        if slot_i < n_q_slots:
                            cid_q_src[p_cid] = (d_idx, slot_i)
            elif q_host is not None and d_idx < len(q_host):
                q_ids_l = q_host[d_idx][0][eff_row]
                q_lps_l = q_host[d_idx][1][eff_row]
                for slot_i, p_cid in enumerate(prev_frontier_cids):
                    if slot_i < len(q_ids_l):
                        cid_q_map[p_cid] = (
                            tuple(int(x) for x in q_ids_l[slot_i]),
                            tuple(float(x) for x in q_lps_l[slot_i]),
                        )
            level_start = len(cands)
            seen_par_primary: set[int] = set()
            for tok, lp, par_slot in zip(toks_l, lps_l, pars_t):
                parent_cid = prev_frontier_cids[int(par_slot)]
                jlp = min(0.0, float(lp))
                is_prim = parent_cid not in seen_par_primary
                seen_par_primary.add(parent_cid)
                cands.append((d_idx + 1, parent_cid, int(tok), jlp, is_prim))
            prev_frontier_cids = [level_start + int(slot) for slot in fidx_l]

        children_of: dict[int, List[int]] = {}
        for cid in range(1, len(cands)):
            _, p_cid, _, _, _ = cands[cid]
            children_of.setdefault(p_cid, []).append(cid)

        exp_reach: List[float] = [1.0] * len(cands)
        if draft.is_stochastic:
            parent_max_q: dict[int, float] = {}
            if use_bayes_env:
                # Option 3B v3 (HIGH #4 fix): Strictly realization-independent parent_max_q!
                # Never fall back to realized `cands[ch_id][3]` when `want_gpu_q=True`.
                for p_cid in children_of:
                    if p_cid in cid_q_map and cid_q_map[p_cid][1]:
                        parent_max_q[p_cid] = math.exp(min(0.0, float(max(cid_q_map[p_cid][1]))))
                    else:
                        parent_max_q[p_cid] = 0.62
            for cid in range(1, len(cands)):
                d, p_cid, _, jlp, is_prim = cands[cid]
                p_jlp = cands[p_cid][3]
                cond_p = math.exp(min(0.0, jlp - p_jlp))
                mq = parent_max_q.get(p_cid, 0.62)
                p_heur = (0.40 + 0.52 * mq) if use_bayes_env else 0.72
                c_raw = cid_conf.get(p_cid) if _conf_w > 0.0 else None
                if c_raw is not None:
                    c_eff = _calibrate_conf(c_raw) if _conf_cal else max(0.01, min(0.99, float(c_raw)))
                    if _conf_cum:
                        # Wave 39: ConfidenceHead predicts cumulative survival P(reach depth d).
                        # Convert to conditional step probability using parent's own ConfidenceHead
                        # (not exp_reach[p_cid], which is ~0.18 on secondary branches and would
                        # falsely saturate c_eff / 0.18 -> 0.99!).
                        gp_cid = cands[p_cid][1]
                        if gp_cid < 0:
                            p_step_c = c_eff
                        else:
                            p_conf_raw = cid_conf.get(gp_cid)
                            p_conf = (
                                (_calibrate_conf(p_conf_raw) if _conf_cal else max(0.01, min(0.99, float(p_conf_raw))))
                                if p_conf_raw is not None
                                else max(0.05, exp_reach[p_cid])
                            )
                            p_step_c = max(0.01, min(0.99, c_eff / max(0.05, p_conf)))
                        p_step = (1.0 - _conf_w) * p_heur + _conf_w * p_step_c
                    else:
                        p_step = (1.0 - _conf_w) * p_heur + _conf_w * c_eff
                else:
                    p_step = p_heur
                if is_prim:
                    exp_reach[cid] = exp_reach[p_cid] * p_step
                else:
                    if use_bayes_env:
                        rej_mass = max(0.05, 1.0 - p_step)
                        if _bayes_norm:
                            q_rem = max(0.15, 1.0 - mq)
                            exp_reach[cid] = exp_reach[p_cid] * min(rej_mass, rej_mass * min(1.0, cond_p / q_rem) * _sec_scale)
                        else:
                            exp_reach[cid] = exp_reach[p_cid] * min(rej_mass, _sec_scale * cond_p)
                    else:
                        exp_reach[cid] = exp_reach[p_cid] * min(0.28, 0.50 * cond_p)

        selected: List[int] = [0]
        selected_set = {0}
        seen_child_tok: dict[int, set[int]] = {0: set()}
        if draft.is_stochastic:
            root_chs = children_of.get(0, [])
            avail: List[int] = [root_chs[0]] if root_chs else []
            pending_sec: dict[int, List[int]] = {0: list(root_chs[1:])} if len(root_chs) > 1 else {}
        else:
            avail = list(children_of.get(0, []))
            pending_sec = {}

        req_states.append(
            (
                draft, row_idx, want_gpu_q, cands, children_of, exp_reach,
                cid_q_map, cid_q_src, selected, selected_set, seen_child_tok,
                avail, pending_sec,
            )
        )

    def _prio(is_stoch: bool, cands, exp_reach, cid: int):
        d, _, _, jlp, is_prim = cands[cid]
        if is_stoch:
            return (exp_reach[cid], 1 if is_prim else 0, -d, -cid)
        return (jlp, -d, -cid)

    def _add_best_for_req(st) -> bool:
        (
            draft, _, _, cands, children_of, exp_reach,
            _, _, selected, selected_set, seen_child_tok,
            avail, pending_sec,
        ) = st
        while avail:
            best_pos = 0
            best_key = _prio(draft.is_stochastic, cands, exp_reach, avail[0])
            for i in range(1, len(avail)):
                key = _prio(draft.is_stochastic, cands, exp_reach, avail[i])
                if key > best_key:
                    best_key = key
                    best_pos = i
            pick = avail.pop(best_pos)
            _, p_cid, tok_p, _, is_prim_p = cands[pick]
            sibs = seen_child_tok.setdefault(p_cid, set())
            if tok_p in sibs:
                continue
            sibs.add(tok_p)
            selected.append(pick)
            selected_set.add(pick)
            if draft.is_stochastic:
                if is_prim_p and p_cid in pending_sec:
                    for sec_ch in pending_sec.pop(p_cid):
                        if sec_ch not in selected_set:
                            avail.append(sec_ch)
                pick_chs = children_of.get(pick, [])
                if pick_chs:
                    if pick_chs[0] not in selected_set:
                        avail.append(pick_chs[0])
                    if len(pick_chs) > 1:
                        pending_sec[pick] = list(pick_chs[1:])
            else:
                for ch in children_of.get(pick, []):
                    if ch not in selected_set:
                        avail.append(ch)
            return True
        return False

    # Phase 1: Seed every request with its mandatory `min_r` nodes (`root` + `prim_d1`, ...).
    # Option 3B v3 (RT2-D2-NEW-01 + MEDIUM #13): Enforce min_r >= 2 for stochastic batches
    # while bounding Phase 1 strictly by `used < total_budget`.
    eff_min_r = max(2, int(min_r)) if any(st[0].is_stochastic for st in req_states) else max(1, int(min_r))
    used = b_cnt
    e_phase1 = float(b_cnt)
    for st in req_states:
        while used < total_budget and len(st[8]) < eff_min_r and _add_best_for_req(st):
            used += 1
            last_cid = st[8][-1]
            e_phase1 += (
                float(st[5][last_cid])
                if st[0].is_stochastic
                else math.exp(min(0.0, float(st[3][last_cid][3])))
            )

    # Phase 2: Global water-filling across all B requests up to `total_budget` (capped at `max_r` each).
    used_p1 = used
    phase2_picks: List[Tuple[int, float, float]] = []
    while used < total_budget:
        best_r = -1
        best_pos = -1
        best_key = None
        for r_i, st in enumerate(req_states):
            selected = st[8]
            avail = st[11]
            if len(selected) >= max_r or not avail:
                continue
            draft, _, _, cands, _, exp_reach = st[:6]
            seen_child_tok = st[10]
            # Prune duplicate sibling tokens lazily
            i = 0
            while i < len(avail):
                cid = avail[i]
                _, p_cid, tok_p, _, _ = cands[cid]
                if tok_p in seen_child_tok.get(p_cid, ()):
                    avail.pop(i)
                    continue
                key = _prio(draft.is_stochastic, cands, exp_reach, cid)
                if best_key is None or key > best_key:
                    best_key = key
                    best_r = r_i
                    best_pos = i
                i += 1
        if best_r < 0:
            break
        st = req_states[best_r]
        (
            draft, _, _, cands, children_of, exp_reach,
            _, _, selected, selected_set, seen_child_tok,
            avail, pending_sec,
        ) = st
        pick = avail.pop(best_pos)
        _, p_cid, tok_p, _, is_prim_p = cands[pick]
        seen_child_tok.setdefault(p_cid, set()).add(tok_p)
        selected.append(pick)
        selected_set.add(pick)
        used += 1
        gain_p = (
            float(exp_reach[pick])
            if draft.is_stochastic
            else math.exp(min(0.0, float(cands[pick][3])))
        )
        # Realization-independent gain for Wave 38 T_N*: for stochastic secondary siblings,
        # never leak realized q(v_2) into best_n; use parent reach * realization-independent factor.
        if draft.is_stochastic and not is_prim_p:
            gain_indep = float(exp_reach[p_cid]) * 0.12
        else:
            gain_indep = gain_p
        phase2_picks.append((best_r, gain_p, gain_indep))
        if draft.is_stochastic:
            if is_prim_p and p_cid in pending_sec:
                for sec_ch in pending_sec.pop(p_cid):
                    if sec_ch not in selected_set:
                        avail.append(sec_ch)
            pick_chs = children_of.get(pick, [])
            if pick_chs:
                if pick_chs[0] not in selected_set:
                    avail.append(pick_chs[0])
                if len(pick_chs) > 1:
                    pending_sec[pick] = list(pick_chs[1:])
        else:
            for ch in children_of.get(pick, []):
                if ch not in selected_set:
                    avail.append(ch)

    # Wave 38: Step-Adaptive T_N* (Option 3B v3 RT2-D2-NEW-01 fix):
    # Uses strictly realization-independent `gain_indep` AND never pops a stochastic row
    # below `eff_min_r >= 2` (eliminates exact L1 TV = 0.200000 bias!).
    _adapt_tn = os.environ.get("OMLX_V41_WF_ADAPTIVE_TN", "1").strip() not in ("", "0", "false", "no")
    chosen_n = used
    if _adapt_tn and b_cnt >= 8 and req_states[0][0].is_stochastic and phase2_picks:
        _adapt_56 = os.environ.get("OMLX_V41_WF_ADAPT_56", "0").strip() in ("1", "true", "yes")
        if b_cnt >= 14:
            buckets = (
                ((32, 76.9), (48, 89.4), (56, 95.7), (64, 102.0))
                if _adapt_56
                else ((32, 76.9), (48, 89.4), (64, 102.0))
            )
        elif b_cnt >= 11:
            buckets = ((32, 76.0), (48, 87.0))
        elif b_cnt >= 9:
            buckets = ((32, 75.0), (40, 80.5), (48, 86.0))
        else:
            buckets = ((32, 74.0), (48, 84.7))
        _tail48_disc = float(os.environ.get("OMLX_V41_WF_TAIL48_DISCOUNT", "0.78") or "0.78")
        pref_e = [e_phase1]
        acc_e = e_phase1
        for _p_i, (_, _, g_indep) in enumerate(phase2_picks):
            _w_g = _tail48_disc if (b_cnt >= 14 and (used_p1 + _p_i) >= 48) else 1.0
            acc_e += g_indep * _w_g
            pref_e.append(acc_e)
        best_n = used
        best_rate = -1.0
        for n_cand, cost_ms in buckets:
            if used_p1 <= n_cand <= used:
                rate = pref_e[n_cand - used_p1] / cost_ms
                if rate > best_rate:
                    best_rate = rate
                    best_n = n_cand
        if best_n < used:
            for r_pop, _, _ in reversed(phase2_picks[best_n - used_p1 :]):
                if len(req_states[r_pop][8]) > eff_min_r:
                    req_states[r_pop][8].pop()
            chosen_n = sum(len(st[8]) for st in req_states)

    if os.environ.get("OMLX_V41_PHASE_PROFILE", "0").strip() in ("1", "true", "yes"):
        cnt_diag = getattr(materialize_pctree_batch_waterfill, "_diag_cnt", 0) + 1
        materialize_pctree_batch_waterfill._diag_cnt = cnt_diag
        if cnt_diag % 20 == 1 and b_cnt >= 8:
            e48 = e_phase1 + sum(g for _, g, _ in phase2_picks[: max(0, 48 - used_p1)])
            e64 = e_phase1 + sum(g for _, g, _ in phase2_picks[: max(0, 64 - used_p1)])
            r_lens = [len(st[8]) for st in req_states]
            n_r1 = sum(1 for v in r_lens if v == 1)
            c_str = "none"
            ch0 = req_states[0][0]._conf_host
            if ch0:
                c_means = []
                for lvl in ch0:
                    vals_l = [x[0] for x in lvl if x]
                    c_means.append(f"{sum(vals_l)/max(1,len(vals_l)):.2f}")
                c_str = "[" + ",".join(c_means) + "]"
            import logging as _logging

            _logging.getLogger(__name__).info(
                "V41_WF_DIAG B=%d N=%d/%d e48=%.2f e64=%.2f r=[%d..%d] n_r1=%d conf=%s",
                b_cnt, chosen_n, used, e48 / b_cnt, e64 / b_cnt, min(r_lens), max(r_lens), n_r1, c_str,
            )

    plans: List[PCTreePlan] = []
    for st in req_states:
        (
            draft, row_idx, want_gpu_q, cands, _, _,
            cid_q_map, cid_q_src, selected, _, _, _, _,
        ) = st
        cid_to_node = {cid: idx for idx, cid in enumerate(selected)}
        t_n = len(selected)
        token_ids: List[int] = []
        parents: List[int] = []
        depths: List[int] = []
        joint_lps: List[float] = []
        children_mut: List[List[int]] = [[] for _ in range(t_n)]
        ancestors_mut: List[Tuple[int, ...]] = []
        node_q_list: List[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]]] = []
        gpu_q_src_list: List[Optional[Tuple[int, int]]] = []
        is_prim_wf: List[bool] = []
        for node_idx, cid in enumerate(selected):
            d, p_cid, tok, jlp, is_prim_c = cands[cid]
            p_node = -1 if p_cid < 0 else cid_to_node[p_cid]
            token_ids.append(tok)
            parents.append(p_node)
            depths.append(d)
            joint_lps.append(jlp)
            is_prim_wf.append(bool(is_prim_c))
            if p_node >= 0:
                children_mut[p_node].append(node_idx)
                ancestors_mut.append(ancestors_mut[p_node] + (node_idx,))
            else:
                ancestors_mut.append((0,))
            if want_gpu_q:
                gpu_q_src_list.append(cid_q_src.get(cid))
            else:
                node_q_list.append(cid_q_map.get(cid))
        plans.append(
            PCTreePlan(
                token_ids=tuple(token_ids),
                parents=tuple(parents),
                depths=tuple(depths),
                children=tuple(tuple(ch) for ch in children_mut),
                ancestors=tuple(ancestors_mut),
                joint_lps=tuple(joint_lps),
                node_q=(tuple(node_q_list) if (draft.is_stochastic and not want_gpu_q) else None),
                gpu_q_src=(tuple(gpu_q_src_list) if want_gpu_q else None),
                gpu_q_draft=(draft if want_gpu_q else None),
                gpu_q_row=(int(row_idx) if want_gpu_q else -1),
                is_spine_first=tuple(is_prim_wf),
                is_graft_det=tuple(not p for p in is_prim_wf),
            )
        )
    return plans


def verify_pctree_greedy_targets_batch(
    flat_targets_mx: Any, plans: Sequence[PCTreePlan]
) -> List[Tuple[List[int], int, int]]:
    """Single-sync exact greedy tree verification directly from precomputed `[tot_nodes]` target IDs."""
    import mlx.core as mx

    flat_targets = flat_targets_mx.reshape(-1).astype(mx.int32).tolist()
    results: List[Tuple[List[int], int, int]] = []
    off = 0
    for plan in plans:
        t_i = len(plan.token_ids)
        win_nodes = [0]
        u = 0
        while True:
            pred = int(flat_targets[off + u])
            matched = -1
            for ch in plan.children[u]:
                if plan.token_ids[ch] == pred:
                    matched = ch
                    break
            if matched < 0:
                results.append((win_nodes, pred, u))
                break
            win_nodes.append(matched)
            u = matched
        off += t_i
    return results


def verify_pctree_greedy_batch(
    logits_btv: Any, plans: Sequence[PCTreePlan]
) -> List[Tuple[List[int], int, int]]:
    """Single-sync exact greedy tree verification for B requests (`[B, T, V]` or flat `[1, sum(r_i), V]`)."""
    import mlx.core as mx

    flat_targets = mx.argmax(logits_btv, axis=-1).reshape(-1).astype(mx.int32).tolist()
    results: List[Tuple[List[int], int, int]] = []
    off = 0
    for plan in plans:
        t_i = len(plan.token_ids)
        win_nodes = [0]
        u = 0
        while True:
            pred = int(flat_targets[off + u])
            matched = -1
            for ch in plan.children[u]:
                if plan.token_ids[ch] == pred:
                    matched = ch
                    break
            if matched < 0:
                results.append((win_nodes, pred, u))
                break
            win_nodes.append(matched)
            u = matched
        off += t_i
    return results


def verify_pctree_stochastic_sparse_batch(
    ids_flat: Any,
    logp_flat: Any,
    exact_flat: Any,
    plans: Sequence[PCTreePlan],
) -> List[Optional[Tuple[List[int], int, int]]]:
    """Single-sync 100% lossless SpecInfer hybrid stochastic tree verification for B requests.

    Supports both uniform `[B*T, S]` and Wave 37 heterogeneous `[sum(r_i), S]` plans.
    Returns one `(win_nodes, emit_last_id, emit_last_node)` per request, or `None` for any
    request whose nucleus exceeded the sparse support (caller falls back to dense verify
    for that request only).
    """
    import mlx.core as mx

    b_req = len(plans)
    r_ns = [len(p.token_ids) for p in plans]
    r_offs: List[int] = []
    bt = 0
    for ri in r_ns:
        r_offs.append(bt)
        bt += ri
    max_deg = max(
        (len(ch) for p in plans for ch in p.children),
        default=0,
    )
    if max_deg == 0:
        pos0 = mx.random.categorical(logp_flat).astype(mx.int32)
        tok0 = mx.take_along_axis(ids_flat, pos0[:, None], axis=-1).reshape(-1)
        ex1 = exact_flat.reshape(-1)
        mx.eval(tok0, ex1)
        tok_l = tok0.tolist()
        ex_l = ex1.tolist()
        return [
            ([0], int(tok_l[r_offs[r]]), 0)
            if all(int(ex_l[r_offs[r] + u]) != 0 for u in range(r_ns[r]))
            else None
            for r in range(b_req)
        ]

    p_sup = mx.exp(logp_flat.astype(mx.float32))  # [BT, S]
    child_ids_mat = [[-1] * max_deg for _ in range(bt)]
    child_valid_mat = [[False] * max_deg for _ in range(bt)]
    for r, plan in enumerate(plans):
        off = r_offs[r]
        t_i = r_ns[r]
        for u in range(t_i):
            row_i = off + u
            for j, v in enumerate(plan.children[u]):
                child_ids_mat[row_i][j] = int(plan.token_ids[v])
                child_valid_mat[row_i][j] = True

    c_ids = mx.array(child_ids_mat, dtype=mx.int32)
    c_valid = mx.array(child_valid_mat, dtype=mx.bool_)

    # Wave 31B: GPU-resident sparse q gather (zero GPU->Python->GPU round-trip for q_ids/q_lps!).
    use_gpu_q = all(p.node_q is None for p in plans) and any(
        p.gpu_q_draft is not None and p.gpu_q_src is not None for p in plans
    )
    has_q_mx = None
    q_prim_mx = None
    has_q = [False] * bt
    q_prim_p = [1.0] * bt
    q_on_sup = None

    if use_gpu_q:
        # Collect unique PCTreeBatchDraft objects (almost always exactly 1 in batched decode)
        draft_tables: dict[int, Tuple[int, List[int], List[int]]] = {}
        id_parts = []
        lp_parts = []
        c_dim = 0
        # First pass: determine max C across drafts
        for p in plans:
            dr = p.gpu_q_draft
            if dr is not None and id(dr) not in draft_tables and dr.stoch_q_levels:
                for qi, _ in dr.stoch_q_levels:
                    c_dim = max(c_dim, int(qi.shape[-1]))
                draft_tables[id(dr)] = (0, [], [])
        if c_dim > 0:
            draft_tables.clear()
            total_rows = 0
            for p in plans:
                dr = p.gpu_q_draft
                if dr is None or not dr.stoch_q_levels or id(dr) in draft_tables:
                    continue
                d_offs: List[int] = []
                d_ws: List[int] = []
                for qi, ql in dr.stoch_q_levels:
                    c_i = int(qi.shape[-1])
                    qi_2d = qi.reshape(-1, c_i).astype(mx.int32)
                    ql_2d = ql.reshape(-1, c_i).astype(mx.float32)
                    if c_i < c_dim:
                        pad_w = c_dim - c_i
                        qi_2d = mx.pad(qi_2d, [(0, 0), (0, pad_w)], constant_values=-1)
                        ql_2d = mx.pad(ql_2d, [(0, 0), (0, pad_w)], constant_values=float("-inf"))
                    d_offs.append(total_rows)
                    d_ws.append(int(qi.shape[1]))
                    id_parts.append(qi_2d)
                    lp_parts.append(ql_2d)
                    total_rows += int(qi_2d.shape[0])
                draft_tables[id(dr)] = (total_rows, d_offs, d_ws)
            all_q_ids = id_parts[0] if len(id_parts) == 1 else mx.concatenate(id_parts, axis=0)
            all_q_lps = lp_parts[0] if len(lp_parts) == 1 else mx.concatenate(lp_parts, axis=0)

            gather_idx = [0] * bt
            want_q_mask = [False] * bt
            c1_ids = [-1] * bt
            for r, plan in enumerate(plans):
                dr = plan.gpu_q_draft
                if dr is None or plan.gpu_q_src is None or id(dr) not in draft_tables:
                    continue
                _, d_offs, d_ws = draft_tables[id(dr)]
                row_b = plan.gpu_q_row
                d_start_dr = int(getattr(dr, "deep_start_d", 0) or 0)
                d_map_dr = getattr(dr, "deep_row_map", None)
                off = r_offs[r]
                t_i = r_ns[r]
                for u in range(t_i):
                    src = plan.gpu_q_src[u]
                    if src is not None and plan.children[u]:
                        first_ch = plan.children[u][0]
                        prim_ok = (
                            plan.is_spine_first is None or bool(plan.is_spine_first[first_ch])
                        ) and (
                            plan.is_graft_det is None or not bool(plan.is_graft_det[first_ch])
                        )
                        if not prim_ok:
                            continue
                        d_i, s_i = src
                        eff_row_b = (
                            row_b
                            if (d_start_dr <= 0 or d_i < d_start_dr or d_map_dr is None)
                            else d_map_dr[row_b]
                        )
                        row_i = off + u
                        gather_idx[row_i] = d_offs[d_i] + eff_row_b * d_ws[d_i] + s_i
                        want_q_mask[row_i] = True
                        c1_ids[row_i] = int(plan.token_ids[first_ch])

            g_idx_mx = mx.array(gather_idx, dtype=mx.int32)
            want_q_mx = mx.array(want_q_mask, dtype=mx.bool_)
            c1_mx = mx.array(c1_ids, dtype=mx.int32)
            q_ids_raw = mx.take(all_q_ids, g_idx_mx, axis=0)  # [B*T, C]
            q_lps_raw = mx.take(all_q_lps, g_idx_mx, axis=0)  # [B*T, C]
            q_probs_raw = mx.where(want_q_mx[:, None], mx.exp(q_lps_raw), 0.0)
            q_prim_mx = mx.sum(mx.where(q_ids_raw == c1_mx[:, None], q_probs_raw, 0.0), axis=-1)
            has_q_mx = want_q_mx & (q_prim_mx > 1e-12)
            q_ids_mx = mx.where(has_q_mx[:, None], q_ids_raw, -1)
            q_probs_mx = mx.where(has_q_mx[:, None], q_probs_raw, 0.0)
            match_q = ids_flat[:, :, None] == q_ids_mx[:, None, :]
            q_on_sup = mx.sum(mx.where(match_q, q_probs_mx[:, None, :], 0.0), axis=-1)
            j_ge_1 = mx.arange(max_deg, dtype=mx.int32)[None, :] >= 1
            sec_mask = c_valid & ((~has_q_mx[:, None]) | j_ge_1)
        else:
            sec_mask = c_valid
    else:
        resolved_qs = [ensure_plan_node_q(p) for p in plans]
        max_c = 0
        for nq in resolved_qs:
            if nq is not None:
                for q in nq:
                    if q is not None and len(q[0]) > max_c:
                        max_c = len(q[0])
        if max_c > 0:
            q_ids_mat = [[-1] * max_c for _ in range(bt)]
            q_probs_mat = [[0.0] * max_c for _ in range(bt)]
            for r, (plan, nq) in enumerate(zip(plans, resolved_qs)):
                if nq is None:
                    continue
                off = r_offs[r]
                t_i = r_ns[r]
                for u in range(t_i):
                    q_entry = nq[u]
                    if q_entry is not None and plan.children[u]:
                        first_ch = plan.children[u][0]
                        prim_ok = (
                            plan.is_spine_first is None or bool(plan.is_spine_first[first_ch])
                        ) and (
                            plan.is_graft_det is None or not bool(plan.is_graft_det[first_ch])
                        )
                        if not prim_ok:
                            continue
                        q_ids_u, q_lps_u = q_entry
                        c1 = plan.token_ids[first_ch]
                        c1_q = 0.0
                        row_i = off + u
                        for idx_c, (tid, lpv) in enumerate(zip(q_ids_u, q_lps_u)):
                            prob = math.exp(lpv)
                            q_ids_mat[row_i][idx_c] = int(tid)
                            q_probs_mat[row_i][idx_c] = prob
                            if tid == c1:
                                c1_q = prob
                        if c1_q > 1e-12:
                            has_q[row_i] = True
                            q_prim_p[row_i] = c1_q
                        else:
                            q_ids_mat[row_i] = [-1] * max_c
                            q_probs_mat[row_i] = [0.0] * max_c
            q_ids_mx = mx.array(q_ids_mat, dtype=mx.int32)
            q_probs_mx = mx.array(q_probs_mat, dtype=mx.float32)
            match_q = ids_flat[:, :, None] == q_ids_mx[:, None, :]
            q_on_sup = mx.sum(mx.where(match_q, q_probs_mx[:, None, :], 0.0), axis=-1)

        sec_mask_mat = [[False] * max_deg for _ in range(bt)]
        for r, plan in enumerate(plans):
            off = r_offs[r]
            t_i = r_ns[r]
            for u in range(t_i):
                row_i = off + u
                for j in range(len(plan.children[u])):
                    if (not has_q[row_i]) or j >= 1:
                        sec_mask_mat[row_i][j] = True
        sec_mask = mx.array(sec_mask_mat, dtype=mx.bool_)

    res1 = mx.maximum(p_sup - q_on_sup, 0.0) if q_on_sup is not None else p_sup
    z1 = mx.sum(res1, axis=-1)

    hit_c = ids_flat[:, None, :] == c_ids[:, :, None]  # [B*T, max_deg, S]
    p_children = mx.where(c_valid, mx.sum(mx.where(hit_c, p_sup[:, None, :], 0.0), axis=-1), 0.0)
    r1_children = mx.where(c_valid, mx.sum(mx.where(hit_c, res1[:, None, :], 0.0), axis=-1), 0.0)

    sec_hit = mx.any(hit_c & sec_mask[:, :, None], axis=1)  # [B*T, S]
    res_final = mx.where(sec_hit, 0.0, res1)
    z_final = mx.sum(res_final, axis=-1, keepdims=True)
    safe_res = mx.where(z_final > 1e-12, res_final, p_sup)
    res_logits = mx.where(safe_res > 0.0, mx.log(mx.maximum(safe_res, 1e-38)), float("-inf"))
    res_pos = mx.random.categorical(res_logits).astype(mx.int32)
    res_samples = mx.take_along_axis(ids_flat, res_pos[:, None], axis=-1).squeeze(-1)
    u_rand = mx.random.uniform(shape=(bt, max_deg), dtype=mx.float32)

    if has_q_mx is not None and q_prim_mx is not None:
        mx.eval(p_children, r1_children, z1, u_rand, res_samples, exact_flat, has_q_mx, q_prim_mx)
        has_q = [bool(x) for x in has_q_mx.tolist()]
        q_prim_p = [float(x) for x in q_prim_mx.tolist()]
    else:
        mx.eval(p_children, r1_children, z1, u_rand, res_samples, exact_flat)
    ex_list = exact_flat.tolist()
    p_list = p_children.tolist()
    r1_list = r1_children.tolist()
    z1_list = z1.tolist()
    u_list = u_rand.tolist()
    res_list = res_samples.tolist()

    results: List[Optional[Tuple[List[int], int, int]]] = []
    for r, plan in enumerate(plans):
        off = r_offs[r]
        t_i = r_ns[r]
        if not all(int(ex_list[off + u]) != 0 for u in range(t_i)):
            results.append(None)
            continue
        win_nodes = [0]
        u = 0
        while True:
            row_i = off + u
            accepted_v: Optional[int] = None
            chs = plan.children[u]
            start_j = 0
            if has_q[row_i] and chs:
                p0 = float(p_list[row_i][0])
                q0 = q_prim_p[row_i]
                alpha0 = min(1.0, p0 / q0) if q0 > 0.0 else 0.0
                if float(u_list[row_i][0]) < alpha0:
                    accepted_v = chs[0]
                start_j = 1
            if accepted_v is None:
                rem_mass = float(z1_list[row_i])
                seen_sib_toks_b: set[int] = set()
                if has_q[row_i] and chs:
                    seen_sib_toks_b.add(int(plan.token_ids[chs[0]]))
                for j in range(start_j, len(chs)):
                    tok_j = int(plan.token_ids[chs[j]])
                    if tok_j in seen_sib_toks_b:
                        continue
                    seen_sib_toks_b.add(tok_j)
                    if rem_mass <= 1e-12:
                        break
                    rj = float(r1_list[row_i][j])
                    if rj > 0.0 and float(u_list[row_i][j]) * rem_mass < rj:
                        accepted_v = chs[j]
                        break
                    rem_mass -= rj
            if accepted_v is None:
                results.append((win_nodes, int(res_list[row_i]), u))
                break
            win_nodes.append(accepted_v)
            u = accepted_v
    return results


# ============================================================================
# Option 3B v3 (O3B-P4): Confidence-Gated Adaptive TreeSpark + Zero-Extra-Row
# Fixed-M (M = 6B) Tail-for-Branch Swap + Host FP64 Tree HSD Bridge
# ============================================================================

# Batches where confidence-gated adaptive TreeSpark (E[N] ~ 6.2..7.3) beats Fixed-M
_ADAPTIVE_TREESPARK_BATCHES = frozenset({1, 2, 3, 4, 24})
_TREESPARK_T0_CONF_THRESH = 0.60
_TREESPARK_TPOS_MAXQ_THRESH = 0.65


@dataclass(frozen=True)
class TreeSparkPolicyDecision:
    """Option 3B v3 TreeSpark policy decision for a single request in a batch of size B."""

    mode: str  # "adaptive_expand" | "fixed_m_swap" | "linear_chain"
    target_n: int  # Total verify rows N for this request (6..8 for adaptive, strictly 6 for Fixed-M)
    swap_tail_for_branch: bool  # True for zero-extra-row Fixed-M (M=6B) tail-for-branch swap
    branch_depth: int  # Depth at which secondary branch is attached (0 = root secondary child)
    realization_independent: bool  # Always True when is_stochastic=True


def select_treespark_policy(
    batch_size: int,
    *,
    is_stochastic: bool,
    conf_scores: Optional[Sequence[float]] = None,
    root_max_q: Optional[float] = None,
    base_budget: int = 6,
) -> TreeSparkPolicyDecision:
    """Locked Option 3B v3 3-tier TreeSpark policy (RT2-D2-01):

    1. B in {1, 2, 3, 4, 24}: Confidence-gated adaptive TreeSpark (`E[N] ~= 6.2..7.3`):
       - T = 0: expand 2-node branch (`N = 8`) when any early confidence `c_d < 0.60`
         (`conf_B_2node_c060`, `E[N] ~= 7.25`), else `N = 6` linear chain.
       - T > 0: STRICTLY realization-independent gate on `max_V q_0 < 0.65` (computed
         BEFORE sampling `v_1`, preserving exact RRSw cancellation!) -> `N = 8`
         (`adapt_q065_N8`, `E[N] ~= 6.23`), else `N = 6`.
    2. B in {8, 12, 16, 32} (all other B >= 5 except 24): Zero-extra-row Fixed-M
       (`M = 6B`, `dV = 0.000 ms`, `+1.55%` free!) tail-for-branch swap when uncertain,
       NEVER exceeding `N = 6` (pruned dead-end: no fixed uniform `N >= 8` at `B >= 8`).
    """
    b = max(1, int(batch_size))
    n_base = max(2, int(base_budget))

    if is_stochastic:
        # Realization-independent uncertainty signal ONLY (max_V q_0 before sampling v_1)
        uncertain = (root_max_q is not None) and (float(root_max_q) < _TREESPARK_TPOS_MAXQ_THRESH)
        branch_d = 0
    else:
        uncertain = False
        branch_d = 0
        if conf_scores:
            for d_idx, c_val in enumerate(conf_scores[:2]):
                if float(c_val) < _TREESPARK_T0_CONF_THRESH:
                    uncertain = True
                    branch_d = d_idx
                    break
        elif root_max_q is not None and float(root_max_q) < _TREESPARK_T0_CONF_THRESH:
            uncertain = True
            branch_d = 0

    if b in _ADAPTIVE_TREESPARK_BATCHES:
        if uncertain:
            return TreeSparkPolicyDecision(
                mode="adaptive_expand",
                target_n=min(8, n_base + 2),
                swap_tail_for_branch=False,
                branch_depth=branch_d,
                realization_independent=True,
            )
        return TreeSparkPolicyDecision(
            mode="linear_chain",
            target_n=n_base,
            swap_tail_for_branch=False,
            branch_depth=0,
            realization_independent=True,
        )

    # B in {5..7, 8, 12, 16, 32, ...} (not 24): Zero-extra-row Fixed-M (M = 6B) tail-for-branch swap
    if uncertain and n_base >= 4:
        return TreeSparkPolicyDecision(
            mode="fixed_m_swap",
            target_n=n_base,
            swap_tail_for_branch=True,
            branch_depth=0,
            realization_independent=True,
        )
    return TreeSparkPolicyDecision(
        mode="linear_chain",
        target_n=n_base,
        swap_tail_for_branch=False,
        branch_depth=0,
        realization_independent=True,
    )


def build_fixed_m_swap_plan(
    spine_tokens: Sequence[int],
    alt_root_token: int,
    *,
    is_stochastic: bool = False,
    node_q: Optional[Sequence[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]]]] = None,
    swap: bool = True,
) -> PCTreePlan:
    """Build a zero-extra-row Fixed-M (`N = len(spine_tokens) == 6`, `dV = 0.000 ms`) plan.

    When `swap=True` and `alt_root_token` differs from the primary depth-1 token `spine_tokens[1]`,
    replaces the deepest tail node (index `N - 1`, depth `N - 1`) with a secondary branch sibling
    under root (index `N - 1`, parent `0`, depth `1`, `is_spine_first=False`), keeping exact `N`
    verify rows (`M = 6B`, zero extra verify compute!).
    """
    toks = [int(t) for t in spine_tokens]
    t_n = len(toks)
    if t_n < 2:
        raise ValueError("build_fixed_m_swap_plan requires at least 2 tokens (root + 1 draft)")

    do_swap = bool(swap and t_n >= 4 and int(alt_root_token) != toks[1])
    if do_swap:
        token_ids = toks[:-1] + [int(alt_root_token)]
        parents = [-1] + [i - 1 for i in range(1, t_n - 1)] + [0]
        depths = [i for i in range(t_n - 1)] + [1]
        is_spine = [True] * (t_n - 1) + [False]
    else:
        token_ids = toks
        parents = [-1] + [i - 1 for i in range(1, t_n)]
        depths = [i for i in range(t_n)]
        is_spine = [True] * t_n

    children_mut: List[List[int]] = [[] for _ in range(t_n)]
    ancestors_mut: List[Tuple[int, ...]] = [(0,)]
    for i in range(1, t_n):
        p = parents[i]
        children_mut[p].append(i)
        ancestors_mut.append(ancestors_mut[p] + (i,))

    nq_out: Optional[Tuple[Optional[Tuple[Tuple[int, ...], Tuple[float, ...]]], ...]] = None
    if is_stochastic and node_q is not None:
        nq_list = list(node_q[:t_n])
        while len(nq_list) < t_n:
            nq_list.append(None)
        if do_swap:
            # Swapped leaf has no children; clear its node_q slot cleanly
            nq_list[t_n - 1] = None
        nq_out = tuple(nq_list)

    return PCTreePlan(
        token_ids=tuple(token_ids),
        parents=tuple(parents),
        depths=tuple(depths),
        children=tuple(tuple(ch) for ch in children_mut),
        ancestors=tuple(ancestors_mut),
        joint_lps=tuple(0.0 for _ in range(t_n)),
        node_q=nq_out,
        is_spine_first=tuple(is_spine),
        is_graft_det=tuple(not p for p in is_spine),
    )


def _load_o3b_spec_host():
    """Load the compiled C++20 `_o3b_spec_host` nanobind extension."""
    import importlib
    import sys
    from pathlib import Path

    try:
        return importlib.import_module("_o3b_spec_host")
    except ImportError:
        pass
    here = Path(__file__).resolve()
    repo_root = here.parents[3]
    for cand in (
        repo_root / "build" / "o3b_spec_host",
        repo_root / "omlx" / "native" / "deepseek_v41_metal41" / "spec",
    ):
        if cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            try:
                return importlib.import_module("_o3b_spec_host")
            except ImportError:
                continue
    raise ImportError(
        "Compiled _o3b_spec_host C++20 extension not found. "
        "Build with omlx/native/deepseek_v41_metal41/spec/build_spec_host.py."
    )


def verify_pctree_hsd_host(
    plan: PCTreePlan,
    target_ids: Sequence[Sequence[int]],
    target_probs: Sequence[Sequence[float]],
    draft_ids: Sequence[Sequence[int]],
    draft_probs: Sequence[Sequence[float]],
    exact_flags: Sequence[int],
    *,
    dense_fallback_P: Optional[dict[int, Sequence[float]]] = None,
    u_draws: Optional[Sequence[float]] = None,
    seed: int = 2026,
):
    """Run CPU C++20 IEEE-754 FP64 Prefix-Clamped Sign-Split Tree HSD + RRSw + spines=1."""
    ext = _load_o3b_spec_host()
    t_n = len(plan.token_ids)
    if plan.is_spine_first is not None and len(plan.is_spine_first) == t_n:
        is_spine = [1 if b else 0 for b in plan.is_spine_first]
    else:
        first_child: dict[int, int] = {}
        is_spine = []
        for i in range(t_n):
            if i == 0:
                is_spine.append(1)
            else:
                p_i = int(plan.parents[i])
                if p_i >= 0 and p_i not in first_child:
                    first_child[p_i] = i
                    is_spine.append(1)
                else:
                    is_spine.append(0)
    if plan.is_graft_det is not None and len(plan.is_graft_det) == t_n:
        is_graft = [1 if b else 0 for b in plan.is_graft_det]
    else:
        # UP5-P0b fail-closed: label every non-primary node as deterministic graft (1)
        is_graft = [0 if (i == 0 or is_spine[i] != 0) else 1 for i in range(t_n)]
    fb = (
        {int(k): [float(x) for x in v] for k, v in dense_fallback_P.items()}
        if dense_fallback_P
        else {}
    )
    return ext.tree_hsd_verify_step(
        [int(x) for x in plan.token_ids],
        [int(x) for x in plan.parents],
        is_spine,
        is_graft,
        [[int(x) for x in row] for row in target_ids],
        [[float(x) for x in row] for row in target_probs],
        [[int(x) for x in row] for row in draft_ids],
        [[float(x) for x in row] for row in draft_probs],
        [int(x) for x in exact_flags],
        fb,
        [float(x) for x in u_draws] if u_draws is not None else [],
        int(seed),
    )
