# SPDX-License-Identifier: Apache-2.0
"""omlx sampling utilities — mx.compile-free re-implementation of mlx-lm samplers.

mlx-lm decorates ``categorical_sampling`` and the apply_* helpers with
``@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)``.
Before mlx 0.32.1 (mlx#3828) that decorator froze the RNG state when called
from a thread other than the one that imported mlx-lm, so identical prompts
produced character-identical output even at temperature > 1.

This module mirrors the mlx-lm implementation without the ``mx.compile``
wrappers and adds the fused top-p/top-k, chunked top-k and MTP acceptance
helpers the server paths use. ``make_sampler`` matches
``mlx_lm.sample_utils.make_sampler`` so it can replace the import in scheduler
without further changes.
"""

from __future__ import annotations

import functools
import math
import os
import secrets
from typing import Callable, List, Optional, Sequence

import mlx.core as mx
import numpy as np


def seed_request_stream(seed: int | None) -> None:
    mx.random.seed(secrets.randbits(64) if seed is None else seed)


_FAST_TOPP_HDR = r"""
#include <metal_stdlib>
using namespace metal;

inline uint topp_float_to_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

inline float topp_key_to_float(uint k) {
    uint u = (k & 0x80000000u) ? (k ^ 0x80000000u) : (~k);
    return as_type<float>(u);
}

inline void topp_bitonic_512_desc(threadgroup float* arr, uint tid) {
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint block = tid / j;
            uint pos = tid % j;
            uint i0 = block * (2u * j) + pos;
            uint i1 = i0 + j;
            bool desc = ((i0 & k) == 0u);
            float a = arr[i0];
            float b = arr[i1];
            if ((desc && a < b) || (!desc && a > b)) {
                arr[i0] = b;
                arr[i1] = a;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""

_FAST_TOPP_P1_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T* row_ptr = lp_in + ulong(row) * ulong(V);

float sum_p = 0.0f;
float top0 = -INFINITY;
float top1 = -INFINITY;
for (int i = start + int(tid); i < end; i += 256) {
    const float v = float(row_ptr[i]);
    sum_p += exp(v);
    if (v > top0) {
        top1 = top0;
        top0 = v;
    } else if (v > top1) {
        top1 = v;
    }
}

threadgroup float sg_sum[8];
const float s_sg = simd_sum(sum_p);
if (lane == 0u) sg_sum[sg] = s_sg;

threadgroup float vals[512];
vals[tid] = top0;
vals[tid + 256u] = top1;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += sg_sum[i];
    chunk_sums[row * 16 + chunk] = tot;
}

topp_bitonic_512_desc(vals, tid);
if (tid < 32u) {
    chunk_tops[(row * 16 + chunk) * 32 + int(tid)] = vals[tid];
}
"""

_FAST_TOPP_P2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);
const float top_p = top_p_buf[0];

threadgroup float vals[512];
threadgroup float tg_mass[512];
vals[tid] = chunk_tops[row * 512 + int(tid)];
vals[tid + 256u] = chunk_tops[row * 512 + int(tid) + 256];

threadgroup float tg_tot;
if (tid == 0u) {
    float tot = 0.0f;
    for (int c = 0; c < 16; ++c) tot += chunk_sums[row * 16 + c];
    tg_tot = tot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

topp_bitonic_512_desc(vals, tid);
tg_mass[tid] = isfinite(vals[tid]) ? exp(vals[tid]) : 0.0f;
tg_mass[tid + 256u] = isfinite(vals[tid + 256u]) ? exp(vals[tid + 256u]) : 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float found_thr;
threadgroup int need_radix;
if (tid == 0u) {
    const float target = top_p * tg_tot;
    float mass_above = 0.0f;
    int hit = -1;
    for (int d = 0; d < 512; ++d) {
        if (mass_above >= target) {
            hit = d - 1;
            break;
        }
        mass_above += tg_mass[d];
    }
    if (hit >= 0) {
        found_thr = vals[hit];
        need_radix = 0;
    } else if (mass_above >= target) {
        found_thr = vals[511];
        need_radix = 0;
    } else {
        need_radix = 1;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (need_radix == 0) {
    if (tid == 0u) thr_out[row] = found_thr;
    return;
}

const device T* row_ptr = lp_in + ulong(row) * ulong(V);
threadgroup atomic_uint bin_cnt_a[256];
threadgroup atomic_uint bin_mass_a[256];
threadgroup uint prefix_key;
threadgroup float rem_target;
if (tid == 0u) {
    prefix_key = 0u;
    rem_target = top_p * tg_tot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float m_scale = float(1u << 28) / max(tg_tot, 1e-30f);

for (int round = 0; round < 4; ++round) {
    const uint shift = uint(24 - round * 8);
    const uint mask = (round == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
    atomic_store_explicit(&bin_cnt_a[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&bin_mass_a[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cur_pref = prefix_key;
    for (int i = int(tid); i < V; i += 256) {
        const float v = float(row_ptr[i]);
        const uint k = topp_float_to_key(v);
        if ((k & mask) == cur_pref) {
            const uint b = (k >> shift) & 0xFFu;
            const uint pm = uint(clamp(rint(exp(v) * m_scale), 0.0f, float(1u << 28)));
            atomic_fetch_add_explicit(&bin_mass_a[b], pm, memory_order_relaxed);
            atomic_fetch_add_explicit(&bin_cnt_a[b], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const float targ_f = rem_target;
        float acc_f = 0.0f;
        uint chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            const float bm = float(atomic_load_explicit(&bin_mass_a[b], memory_order_relaxed)) / m_scale;
            const uint bc = atomic_load_explicit(&bin_cnt_a[b], memory_order_relaxed);
            if (bc > 0u) {
                if (acc_f + bm >= targ_f) {
                    chosen = uint(b);
                    rem_target = max(0.0f, targ_f - acc_f);
                    break;
                }
                acc_f += bm;
                chosen = uint(b);
            }
        }
        prefix_key = cur_pref | (chosen << shift);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
if (tid == 0u) {
    thr_out[row] = topp_key_to_float(prefix_key);
}
"""


@functools.lru_cache(maxsize=1)
def _fast_top_p_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_fast_topp_p1",
        input_names=["lp_in", "params"],
        output_names=["chunk_sums", "chunk_tops"],
        header=_FAST_TOPP_HDR,
        source=_FAST_TOPP_P1_SRC,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_fast_topp_p2",
        input_names=["lp_in", "chunk_sums", "chunk_tops", "params", "top_p_buf"],
        output_names=["thr_out"],
        header=_FAST_TOPP_HDR,
        source=_FAST_TOPP_P2_SRC,
    )
    return p1, p2


def _fast_top_p_enabled() -> bool:
    raw = os.environ.get("OMLX_FAST_TOP_P", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def apply_top_p(logprobs: mx.array, top_p: float) -> mx.array:
    """Top-p (nucleus) filtering — keep the smallest set of tokens whose
    cumulative probability mass is at least ``top_p``.

    Matches mlx-lm #1912: the mass is summed in float32 from the top, the most
    likely token always survives, and tokens tied at the cutoff are kept.
    """
    v = int(logprobs.shape[-1]) if logprobs.ndim >= 1 else 0
    if (
        _fast_top_p_enabled()
        and mx.default_device() != mx.cpu
        and v >= 4096
        and 0.0 < top_p < 1.0
        and logprobs.dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        orig_shape = logprobs.shape
        rows = logprobs.size // v
        if rows >= 1:
            lp_2d = mx.contiguous(logprobs.reshape(rows, v))
            p1, p2 = _fast_top_p_kernels()
            params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
            tp = mx.array([float(top_p)], dtype=mx.float32)
            cs, ct = p1(
                inputs=[lp_2d, params],
                template=[("T", lp_2d.dtype)],
                grid=(16 * 256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, 16), (rows, 512)],
                output_dtypes=[mx.float32, mx.float32],
            )
            (thr,) = p2(
                inputs=[lp_2d, cs, ct, params, tp],
                template=[("T", lp_2d.dtype)],
                grid=(256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, 1)],
                output_dtypes=[mx.float32],
            )
            thr_t = thr.astype(lp_2d.dtype)
            return mx.where(lp_2d < thr_t, -float("inf"), lp_2d).reshape(orig_shape)
    sorted_logprobs = mx.sort(logprobs, axis=-1)
    sorted_probs = mx.exp(sorted_logprobs.astype(mx.float32))
    mass_above = mx.cumsum(sorted_probs, axis=-1, reverse=True, inclusive=False)
    total_mass = mass_above[..., :1] + sorted_probs[..., :1]
    num_dropped = (mass_above >= top_p * total_mass).sum(axis=-1, keepdims=True)
    threshold = mx.take_along_axis(sorted_logprobs, num_dropped, axis=-1)
    return mx.where(logprobs < threshold, -float("inf"), logprobs)


_FAST_TOPP_RENORM_P2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);
const float top_p = top_p_buf[0];
const float inv_t = top_p_buf[1];

threadgroup float vals[512];
threadgroup float tg_mass[512];
vals[tid] = chunk_tops[row * 512 + int(tid)];
vals[tid + 256u] = chunk_tops[row * 512 + int(tid) + 256];

threadgroup float tg_tot;
if (tid == 0u) {
    float tot = 0.0f;
    for (int c = 0; c < 16; ++c) tot += chunk_sums[row * 16 + c];
    tg_tot = tot;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

topp_bitonic_512_desc(vals, tid);
tg_mass[tid] = isfinite(vals[tid]) ? exp(vals[tid]) : 0.0f;
tg_mass[tid + 256u] = isfinite(vals[tid + 256u]) ? exp(vals[tid + 256u]) : 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float found_thr;
threadgroup float found_lse;
threadgroup int need_radix;
if (tid == 0u) {
    const float target = top_p * tg_tot;
    float mass_above = 0.0f;
    int hit = -1;
    for (int d = 0; d < 512; ++d) {
        if (mass_above >= target) {
            hit = d - 1;
            break;
        }
        mass_above += tg_mass[d];
    }
    if (hit >= 0) {
        found_thr = vals[hit];
        int last = hit;
        while (last + 1 < 512 && vals[last + 1] == found_thr) ++last;
        if (last < 511) {
            const float m0 = float(T(vals[0]) * T(inv_t));
            float z = 0.0f;
            for (int d = 0; d <= last; ++d) {
                if (isfinite(vals[d])) z += exp(float(T(vals[d]) * T(inv_t)) - m0);
            }
            found_lse = m0 + log(max(z, 1e-30f));
            need_radix = 0;
        } else {
            need_radix = 2;
        }
    } else if (mass_above >= target) {
        found_thr = vals[511];
        need_radix = 2;
    } else {
        need_radix = 1;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (need_radix == 0) {
    if (tid == 0u) {
        thr_out[row] = found_thr;
        lse_out[row] = found_lse;
    }
    return;
}

const device T* row_ptr = lp_in + ulong(row) * ulong(V);
if (need_radix == 1) {
    threadgroup atomic_uint bin_cnt_a[256];
    threadgroup atomic_uint bin_mass_a[256];
    threadgroup uint prefix_key;
    threadgroup float rem_target;
    if (tid == 0u) {
        prefix_key = 0u;
        rem_target = top_p * tg_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_scale = float(1u << 28) / max(tg_tot, 1e-30f);

    for (int round = 0; round < 4; ++round) {
        const uint shift = uint(24 - round * 8);
        const uint mask = (round == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&bin_cnt_a[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_mass_a[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cur_pref = prefix_key;
        for (int i = int(tid); i < V; i += 256) {
            const float v = float(row_ptr[i]);
            const uint k = topp_float_to_key(v);
            if ((k & mask) == cur_pref) {
                const uint b = (k >> shift) & 0xFFu;
                const uint pm = uint(clamp(rint(exp(v) * m_scale), 0.0f, float(1u << 28)));
                atomic_fetch_add_explicit(&bin_mass_a[b], pm, memory_order_relaxed);
                atomic_fetch_add_explicit(&bin_cnt_a[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const float targ_f = rem_target;
            float acc_f = 0.0f;
            uint chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const float bm = float(atomic_load_explicit(&bin_mass_a[b], memory_order_relaxed)) / m_scale;
                const uint bc = atomic_load_explicit(&bin_cnt_a[b], memory_order_relaxed);
                if (bc > 0u) {
                    if (acc_f + bm >= targ_f) {
                        chosen = uint(b);
                        rem_target = max(0.0f, targ_f - acc_f);
                        break;
                    }
                    acc_f += bm;
                    chosen = uint(b);
                }
            }
            prefix_key = cur_pref | (chosen << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) found_thr = topp_key_to_float(prefix_key);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

const float thr = found_thr;
const float m0 = float(T(vals[0]) * T(inv_t));
float loc_z = 0.0f;
for (int i = int(tid); i < V; i += 256) {
    const float v = float(row_ptr[i]);
    if (v >= thr) loc_z += exp(float(T(v) * T(inv_t)) - m0);
}
threadgroup float sg_z[8];
const float sz = simd_sum(loc_z);
if (thread_index_in_simdgroup == 0u) sg_z[simdgroup_index_in_threadgroup] = sz;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    float z = 0.0f;
    for (int s = 0; s < 8; ++s) z += sg_z[s];
    thr_out[row] = thr;
    lse_out[row] = m0 + log(max(z, 1e-30f));
}
"""

_FAST_NUC_HDR = r"""
#include <metal_stdlib>
using namespace metal;

inline void nuc_bitonic_512_desc(threadgroup float* vals, threadgroup int* ids, uint tid) {
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint block = tid / j;
            uint pos = tid % j;
            uint i0 = block * (2u * j) + pos;
            uint i1 = i0 + j;
            bool desc = ((i0 & k) == 0u);
            float a = vals[i0], b = vals[i1];
            int ia = ids[i0], ib = ids[i1];
            bool swap = desc ? (a < b || (a == b && ia > ib)) : (a > b || (a == b && ia < ib));
            if (swap) {
                vals[i0] = b; vals[i1] = a;
                ids[i0] = ib; ids[i1] = ia;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""

_FAST_NUC_P1_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T* row_ptr = lp_in + ulong(row) * ulong(V);

float sum_p = 0.0f;
float top0 = -INFINITY, top1 = -INFINITY, drop_max = -INFINITY;
int id0 = 0, id1 = 0;
for (int i = start + int(tid); i < end; i += 256) {
    const float v = float(row_ptr[i]);
    sum_p += exp(v);
    if (v > top0) {
        if (top1 > drop_max) drop_max = top1;
        top1 = top0; id1 = id0;
        top0 = v; id0 = i;
    } else if (v > top1) {
        if (top1 > drop_max) drop_max = top1;
        top1 = v; id1 = i;
    } else if (v > drop_max) {
        drop_max = v;
    }
}

threadgroup float sg_sum[8];
threadgroup float sg_drop[8];
const float s_sg = simd_sum(sum_p);
const float d_sg = simd_max(drop_max);
if (lane == 0u) { sg_sum[sg] = s_sg; sg_drop[sg] = d_sg; }

threadgroup float vals[512];
threadgroup int ids[512];
vals[tid] = top0; ids[tid] = id0;
vals[tid + 256u] = top1; ids[tid + 256u] = id1;
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);
if (tid == 0u) {
    float tot = 0.0f;
    float dm = vals[32];
    for (int i = 0; i < 8; ++i) {
        tot += sg_sum[i];
        dm = max(dm, sg_drop[i]);
    }
    chunk_sums[row * 16 + chunk] = tot;
    chunk_drops[row * 16 + chunk] = dm;
}
if (tid < 32u) {
    const int base = (row * 16 + chunk) * 32 + int(tid);
    chunk_vals[base] = vals[tid];
    chunk_ids[base] = ids[tid];
}
"""

_FAST_NUC_P2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const float top_p = cfg[0];
const float inv_t = cfg[1];

threadgroup float vals[512];
threadgroup int ids[512];
threadgroup float tg_mass[512];
const int rbase = row * 512;
vals[tid] = chunk_vals[rbase + int(tid)];
ids[tid] = chunk_ids[rbase + int(tid)];
vals[tid + 256u] = chunk_vals[rbase + int(tid) + 256];
ids[tid + 256u] = chunk_ids[rbase + int(tid) + 256];

threadgroup float tg_tot;
threadgroup float tg_max_drop;
if (tid == 0u) {
    float tot = 0.0f, md = -INFINITY;
    for (int c = 0; c < 16; ++c) {
        tot += chunk_sums[row * 16 + c];
        md = max(md, chunk_drops[row * 16 + c]);
    }
    tg_tot = tot;
    tg_max_drop = md;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);
tg_mass[tid] = isfinite(vals[tid]) ? exp(vals[tid]) : 0.0f;
tg_mass[tid + 256u] = isfinite(vals[tid + 256u]) ? exp(vals[tid + 256u]) : 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float tg_cut;
threadgroup float tg_lse;
threadgroup int tg_exact;
threadgroup int tg_keep_n;
const int top_k_cfg = int(cfg[2] + 0.5f);
if (tid == 0u) {
    if (top_k_cfg > 0) {
        const int k_lim = min(top_k_cfg, 512);
        const bool ok = (vals[k_lim - 1] > tg_max_drop) && (k_lim == 512 || vals[k_lim - 1] > vals[k_lim]);
        int kn = k_lim;
        if (top_p > 0.0f && top_p < 1.0f) {
            const float target = top_p * tg_tot;
            float mass_above = 0.0f;
            kn = 0;
            for (int d = 0; d < k_lim; ++d) {
                if (mass_above >= target) break;
                kn = d + 1;
                mass_above += tg_mass[d];
            }
            if (kn < 1) kn = 1;
        }
        tg_keep_n = kn;
        tg_cut = vals[kn - 1];
        tg_exact = ok ? 1 : 0;
        const float m0 = float(T(vals[0]) * T(inv_t));
        float z = 0.0f;
        for (int d = 0; d < kn; ++d) {
            if (isfinite(vals[d])) z += exp(float(T(vals[d]) * T(inv_t)) - m0);
        }
        tg_lse = m0 + log(max(z, 1e-30f));
    } else {
        const float target = top_p * tg_tot;
        float mass_above = 0.0f;
        int hit = -1;
        for (int d = 0; d < 512; ++d) {
            if (mass_above >= target) { hit = d - 1; break; }
            mass_above += tg_mass[d];
        }
        tg_keep_n = 512;
        if (hit >= 0) {
            const float cut = vals[hit];
            int last = hit;
            while (last + 1 < 512 && vals[last + 1] == cut) ++last;
            const bool ok = (cut > tg_max_drop) && (last < 511);
            tg_cut = cut;
            tg_exact = ok ? 1 : 0;
            const float m0 = float(T(vals[0]) * T(inv_t));
            float z = 0.0f;
            for (int d = 0; d <= last; ++d) {
                if (isfinite(vals[d])) z += exp(float(T(vals[d]) * T(inv_t)) - m0);
            }
            tg_lse = m0 + log(max(z, 1e-30f));
        } else {
            tg_cut = vals[511];
            tg_exact = 0;
            tg_lse = 0.0f;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float cut = tg_cut;
const float lse = tg_lse;
const int keep_n = tg_keep_n;
const float v0 = vals[tid];
const float v1 = vals[tid + 256u];
const bool k0 = (top_k_cfg > 0) ? (int(tid) < keep_n) : (v0 >= cut);
const bool k1 = (top_k_cfg > 0) ? (int(tid) + 256 < keep_n) : (v1 >= cut);
out_ids[rbase + int(tid)] = ids[tid];
out_ids[rbase + int(tid) + 256] = ids[tid + 256u];
out_lp[rbase + int(tid)] = (k0 && isfinite(v0)) ? (float(T(v0) * T(inv_t)) - lse) : -INFINITY;
out_lp[rbase + int(tid) + 256] = (k1 && isfinite(v1)) ? (float(T(v1) * T(inv_t)) - lse) : -INFINITY;
if (tid == 0u) out_exact[row] = tg_exact;
"""

_FUSED_RESIDUAL_LOGITS_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);

const device float* pp = p_lp + ulong(row) * ulong(V);
const device float* qp = q_lp + ulong(row) * ulong(V);
device float* op = out_lp + ulong(row) * ulong(V);

int loc_pos = 0;
for (int i = int(tid); i < V; i += 1024) {
    const float pv = pp[i];
    const float qv = qp[i];
    if (pv > qv) {
        const float diff = exp(pv) - exp(qv);
        if (diff > 0.0f) {
            op[i] = log(diff);
            loc_pos = 1;
        } else {
            op[i] = -INFINITY;
        }
    } else {
        op[i] = -INFINITY;
    }
}
threadgroup int sg_pos[32];
const int sp = simd_max(loc_pos);
if (lane == 0u) sg_pos[sg] = sp;
threadgroup_barrier(mem_flags::mem_threadgroup);
threadgroup int any_pos;
if (tid == 0u) {
    int a = 0;
    for (int s = 0; s < 32; ++s) a |= sg_pos[s];
    any_pos = a;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (any_pos == 0) {
    for (int i = int(tid); i < V; i += 1024) {
        op[i] = pp[i];
    }
}
"""


@functools.lru_cache(maxsize=1)
def _fast_top_p_renorm_p2_kernel():
    return mx.fast.metal_kernel(
        name="omlx_fast_topp_renorm_p2",
        input_names=["lp_in", "chunk_sums", "chunk_tops", "params", "top_p_buf"],
        output_names=["thr_out", "lse_out"],
        header=_FAST_TOPP_HDR,
        source=_FAST_TOPP_RENORM_P2_SRC,
    )


@functools.lru_cache(maxsize=1)
def _fast_nucleus_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_fast_nuc_p1",
        input_names=["lp_in", "params"],
        output_names=["chunk_sums", "chunk_drops", "chunk_vals", "chunk_ids"],
        header=_FAST_NUC_HDR,
        source=_FAST_NUC_P1_SRC,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_fast_nuc_p2",
        input_names=["chunk_sums", "chunk_drops", "chunk_vals", "chunk_ids", "cfg"],
        output_names=["out_ids", "out_lp", "out_exact"],
        header=_FAST_NUC_HDR,
        source=_FAST_NUC_P2_SRC,
    )
    return p1, p2


_FAST_NUC_LOGITS_P1_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T* row_ptr = logits_in + ulong(row) * ulong(V);

float m_loc = -INFINITY;
float s_loc = 0.0f;
float top0 = -INFINITY, top1 = -INFINITY, drop_max = -INFINITY;
int id0 = 0, id1 = 0;

for (int i = start + int(tid); i < end; i += 256) {
    const float v = float(row_ptr[i]);
    if (v > m_loc) {
        s_loc = s_loc * exp(m_loc - v) + 1.0f;
        m_loc = v;
    } else if (isfinite(v)) {
        s_loc += exp(v - m_loc);
    }
    if (v > top0) {
        if (top1 > drop_max) drop_max = top1;
        top1 = top0; id1 = id0;
        top0 = v; id0 = i;
    } else if (v > top1) {
        if (top1 > drop_max) drop_max = top1;
        top1 = v; id1 = i;
    } else if (v > drop_max) {
        drop_max = v;
    }
}

threadgroup float sg_m[8];
threadgroup float sg_s[8];
threadgroup float sg_d[8];
const float m_sg = simd_max(m_loc);
const float s_adj = isfinite(m_sg) ? (s_loc * exp(m_loc - m_sg)) : 0.0f;
const float s_sg = simd_sum(s_adj);
const float d_sg = simd_max(drop_max);
if (lane == 0u) {
    sg_m[sg] = m_sg;
    sg_s[sg] = s_sg;
    sg_d[sg] = d_sg;
}

threadgroup float vals[512];
threadgroup int ids[512];
vals[tid] = top0; ids[tid] = id0;
vals[tid + 256u] = top1; ids[tid + 256u] = id1;
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);
if (tid == 0u) {
    float cm = -INFINITY;
    float dm = vals[32];
    for (int i = 0; i < 8; ++i) {
        cm = max(cm, sg_m[i]);
        dm = max(dm, sg_d[i]);
    }
    float cs = 0.0f;
    if (isfinite(cm)) {
        for (int i = 0; i < 8; ++i) {
            if (isfinite(sg_m[i])) cs += sg_s[i] * exp(sg_m[i] - cm);
        }
    }
    chunk_max[row * 16 + chunk] = cm;
    chunk_sums[row * 16 + chunk] = cs;
    chunk_drops[row * 16 + chunk] = dm;
}
if (tid < 32u) {
    const int base = (row * 16 + chunk) * 32 + int(tid);
    chunk_vals[base] = vals[tid];
    chunk_ids[base] = ids[tid];
}
"""

_FAST_NUC_LOGITS_P2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const float top_p = cfg[0];
const float inv_t = cfg[1];

threadgroup float tg_lse_in;
threadgroup float tg_drop_max;
if (tid == 0u) {
    float gm = -INFINITY;
    float dm = -INFINITY;
    for (int c = 0; c < 16; ++c) {
        gm = max(gm, chunk_max[row * 16 + c]);
        dm = max(dm, chunk_drops[row * 16 + c]);
    }
    float gs = 0.0f;
    if (isfinite(gm)) {
        for (int c = 0; c < 16; ++c) {
            const float cm = chunk_max[row * 16 + c];
            if (isfinite(cm)) gs += chunk_sums[row * 16 + c] * exp(cm - gm);
        }
    }
    tg_lse_in = gm + log(max(gs, 1e-30f));
    tg_drop_max = dm - tg_lse_in;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float lse_in = tg_lse_in;
const float drop_lp = tg_drop_max;

threadgroup float raw_f32[512];
threadgroup float vals[512];
threadgroup int ids[512];
threadgroup float tg_mass[512];
const int rbase = row * 512;
raw_f32[tid] = chunk_vals[rbase + int(tid)] - lse_in;
ids[tid] = chunk_ids[rbase + int(tid)];
raw_f32[tid + 256u] = chunk_vals[rbase + int(tid) + 256] - lse_in;
ids[tid + 256u] = chunk_ids[rbase + int(tid) + 256];
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(raw_f32, ids, tid);
vals[tid] = float(T(raw_f32[tid]));
vals[tid + 256u] = float(T(raw_f32[tid + 256u]));
tg_mass[tid] = isfinite(vals[tid]) ? exp(vals[tid]) : 0.0f;
tg_mass[tid + 256u] = isfinite(vals[tid + 256u]) ? exp(vals[tid + 256u]) : 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float tg_cutoff;
threadgroup float tg_lse;
threadgroup int tg_exact;
threadgroup int tg_keep_n;
const int top_k_cfg = int(cfg[2] + 0.5f);
if (tid == 0u) {
    if (top_k_cfg > 0) {
        const int k_lim = min(top_k_cfg, 512);
        const int is_exact = ((raw_f32[k_lim - 1] > drop_lp) && (k_lim == 512 || raw_f32[k_lim - 1] > raw_f32[k_lim])) ? 1 : 0;
        int kn = k_lim;
        if (top_p > 0.0f && top_p < 1.0f) {
            float mass_above = 0.0f;
            kn = 0;
            for (int d = 0; d < k_lim; ++d) {
                if (mass_above >= top_p) break;
                kn = d + 1;
                mass_above += tg_mass[d];
            }
            if (kn < 1) kn = 1;
        }
        tg_keep_n = kn;
        tg_cutoff = vals[kn - 1];
        const float m0 = float(T(vals[0]) * T(inv_t));
        float z = 0.0f;
        for (int d = 0; d < kn; ++d) {
            if (isfinite(vals[d])) {
                z += exp(float(T(vals[d]) * T(inv_t)) - m0);
            }
        }
        tg_lse = m0 + log(max(z, 1e-30f));
        tg_exact = is_exact;
        out_exact[row] = is_exact;
    } else {
        const float target = top_p;
        float mass_above = 0.0f;
        int hit = -1;
        for (int d = 0; d < 512; ++d) {
            if (mass_above >= target) {
                hit = d - 1;
                break;
            }
            mass_above += tg_mass[d];
        }
        int is_exact = 0;
        float cutoff = vals[511];
        if (hit >= 0) {
            cutoff = vals[hit];
            int last = hit;
            while (last + 1 < 512 && vals[last + 1] == cutoff) ++last;
            if (last < 511 && cutoff > drop_lp) {
                is_exact = 1;
            }
        }
        const float m0 = float(T(vals[0]) * T(inv_t));
        float z = 0.0f;
        for (int d = 0; d < 512; ++d) {
            if (vals[d] >= cutoff && isfinite(vals[d])) {
                z += exp(float(T(vals[d]) * T(inv_t)) - m0);
            }
        }
        tg_keep_n = 512;
        tg_cutoff = cutoff;
        tg_lse = m0 + log(max(z, 1e-30f));
        tg_exact = is_exact;
        out_exact[row] = is_exact;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float cutoff = tg_cutoff;
const float lse = tg_lse;
const int keep_n = tg_keep_n;
const float v0 = vals[tid];
const float v1 = vals[tid + 256u];
const bool k0 = (top_k_cfg > 0) ? (int(tid) < keep_n) : (v0 >= cutoff);
const bool k1 = (top_k_cfg > 0) ? (int(tid) + 256 < keep_n) : (v1 >= cutoff);
out_ids[rbase + int(tid)] = ids[tid];
out_ids[rbase + int(tid) + 256] = ids[tid + 256u];
out_lp[rbase + int(tid)] = (k0 && isfinite(v0)) ? (float(T(v0) * T(inv_t)) - lse) : -INFINITY;
out_lp[rbase + int(tid) + 256] = (k1 && isfinite(v1)) ? (float(T(v1) * T(inv_t)) - lse) : -INFINITY;
"""


@functools.lru_cache(maxsize=1)
def _fast_nucleus_from_logits_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_fast_nuc_logits_p1",
        input_names=["logits_in", "params"],
        output_names=["chunk_max", "chunk_sums", "chunk_drops", "chunk_vals", "chunk_ids"],
        header=_FAST_NUC_HDR,
        source=_FAST_NUC_LOGITS_P1_SRC,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_fast_nuc_logits_p2",
        input_names=["chunk_max", "chunk_sums", "chunk_drops", "chunk_vals", "chunk_ids", "cfg"],
        output_names=["out_ids", "out_lp", "out_exact"],
        header=_FAST_NUC_HDR,
        source=_FAST_NUC_LOGITS_P2_SRC,
    )
    return p1, p2


@functools.lru_cache(maxsize=1)
def _fused_residual_logits_kernel():
    return mx.fast.metal_kernel(
        name="omlx_fused_residual_logits",
        input_names=["p_lp", "q_lp", "params"],
        output_names=["out_lp"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_FUSED_RESIDUAL_LOGITS_SRC,
    )


def apply_top_p_renorm(logprobs: mx.array, top_p: float, temp: float) -> mx.array:
    """Fused top-p + temperature scale + logsumexp renormalization in 2 passes (no sort, no extra lse)."""
    v = int(logprobs.shape[-1]) if logprobs.ndim >= 1 else 0
    if (
        _fast_top_p_enabled()
        and mx.default_device() != mx.cpu
        and v >= 4096
        and 0.0 < top_p < 1.0
        and temp > 0.0
        and logprobs.dtype in (mx.float32, mx.bfloat16, mx.float16)
    ):
        orig_shape = logprobs.shape
        rows = logprobs.size // v
        if rows >= 1:
            lp_2d = mx.contiguous(logprobs.reshape(rows, v))
            p1, _ = _fast_top_p_kernels()
            p2 = _fast_top_p_renorm_p2_kernel()
            params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
            cfg = mx.array([float(top_p), float(1.0 / temp), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
            cs, ct = p1(
                inputs=[lp_2d, params],
                template=[("T", lp_2d.dtype)],
                grid=(16 * 256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, 16), (rows, 512)],
                output_dtypes=[mx.float32, mx.float32],
            )
            thr, lse = p2(
                inputs=[lp_2d, cs, ct, params, cfg],
                template=[("T", lp_2d.dtype)],
                grid=(256, rows, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, 1), (rows, 1)],
                output_dtypes=[mx.float32, mx.float32],
            )
            scaled = (lp_2d * (1.0 / temp)).astype(mx.float32) - lse
            out = mx.where(lp_2d < thr.astype(lp_2d.dtype), mx.array(-float("inf"), mx.float32), scaled)
            return out.reshape(orig_shape)
    filtered = apply_top_p(logprobs, top_p)
    scaled = (filtered * (1.0 / temp)).astype(mx.float32)
    return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)


def fast_nucleus_support(logprobs: mx.array, top_p: float, temp: float, *, top_k: int = 0):
    """Exact 2-pass Metal top-512 nucleus (+ optional top-k) support with exactness certificate.

    Returns ``(ids [rows, 512] int32, logp [rows, 512] float32, exact [rows] int32)``
    where ``exact[r] == 1`` guarantees every surviving token in the entire vocabulary
    is present inside the 512 candidates (0.0 KL bias).
    """
    rows, v = int(logprobs.shape[0]), int(logprobs.shape[1])
    lp_c = mx.contiguous(logprobs)
    p1, p2 = _fast_nucleus_kernels()
    params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    cfg = mx.array([float(top_p), float(1.0 / temp), float(int(top_k or 0)), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    cs, cd, cv, ci = p1(
        inputs=[lp_c, params],
        template=[("T", lp_c.dtype)],
        grid=(16 * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 16), (rows, 16), (rows, 512), (rows, 512)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32],
    )
    return p2(
        inputs=[cs, cd, cv, ci, cfg],
        template=[("T", lp_c.dtype)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 512), (rows, 512), (rows,)],
        output_dtypes=[mx.int32, mx.float32, mx.int32],
    )


def fast_nucleus_support_from_logits(logits: mx.array, top_p: float, temp: float, *, top_k: int = 0):
    """Exact 2-pass Metal top-512 nucleus (+ optional top-k) support directly from unnormalized logits.

    Fuses streaming logsumexp into P1 so callers never materialize ``logits - lse``
    (saving up to 74.4 MB FP32 DRAM traffic per verify step at B=8, R=6). Bit-exact
    to ``fast_nucleus_support(logits - logsumexp(logits), top_p, temp, top_k=top_k)``.
    """
    rows, v = int(logits.shape[0]), int(logits.shape[1])
    lg_c = mx.contiguous(logits)
    p1, p2 = _fast_nucleus_from_logits_kernels()
    params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    cfg = mx.array([float(top_p), float(1.0 / temp), float(int(top_k or 0)), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    cm, cs, cd, cv, ci = p1(
        inputs=[lg_c, params],
        template=[("T", lg_c.dtype)],
        grid=(16 * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 16), (rows, 16), (rows, 16), (rows, 512), (rows, 512)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.int32],
    )
    return p2(
        inputs=[cm, cs, cd, cv, ci, cfg],
        template=[("T", lg_c.dtype)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 512), (rows, 512), (rows,)],
        output_dtypes=[mx.int32, mx.float32, mx.int32],
    )


_ADD_TOPP_RENORM_P1_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T1* p_base = base_in + ulong(row) * ulong(V);
const device T2* p_bias = bias_in + ulong(row) * ulong(V);

float m_loc = -INFINITY;
float s_loc = 0.0f;
float top0 = -INFINITY;
float top1 = -INFINITY;
for (int i = start + int(tid); i < end; i += 256) {
    const float v = float(p_base[i]) + float(p_bias[i]);
    if (v > m_loc) {
        s_loc = s_loc * exp(m_loc - v) + 1.0f;
        m_loc = v;
    } else if (isfinite(v)) {
        s_loc += exp(v - m_loc);
    }
    if (v > top0) {
        top1 = top0;
        top0 = v;
    } else if (v > top1) {
        top1 = v;
    }
}

threadgroup float sg_m[8];
threadgroup float sg_s[8];
const float m_sg = simd_max(m_loc);
const float s_adj = isfinite(m_sg) ? (s_loc * exp(m_loc - m_sg)) : 0.0f;
const float s_sg = simd_sum(s_adj);
if (lane == 0u) {
    sg_m[sg] = m_sg;
    sg_s[sg] = s_sg;
}

threadgroup float vals[512];
vals[tid] = top0;
vals[tid + 256u] = top1;
threadgroup_barrier(mem_flags::mem_threadgroup);

if (tid == 0u) {
    float cm = -INFINITY;
    for (int i = 0; i < 8; ++i) cm = max(cm, sg_m[i]);
    float cs = 0.0f;
    if (isfinite(cm)) {
        for (int i = 0; i < 8; ++i) {
            if (isfinite(sg_m[i])) cs += sg_s[i] * exp(sg_m[i] - cm);
        }
    }
    chunk_max[row * 16 + chunk] = cm;
    chunk_sums[row * 16 + chunk] = cs;
}

topp_bitonic_512_desc(vals, tid);
if (tid < 32u) {
    chunk_tops[(row * 16 + chunk) * 32 + int(tid)] = vals[tid];
}
"""

_ADD_TOPP_RENORM_P2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);
const float top_p = cfg_buf[0];
const float inv_t = cfg_buf[1];

threadgroup float tg_lse_in;
if (tid == 0u) {
    float gm = -INFINITY;
    for (int c = 0; c < 16; ++c) gm = max(gm, chunk_max[row * 16 + c]);
    float gs = 0.0f;
    if (isfinite(gm)) {
        for (int c = 0; c < 16; ++c) {
            const float cm = chunk_max[row * 16 + c];
            if (isfinite(cm)) gs += chunk_sums[row * 16 + c] * exp(cm - gm);
        }
    }
    tg_lse_in = gm + log(max(gs, 1e-30f));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float lse_in = tg_lse_in;

threadgroup float vals[512];
threadgroup float tg_mass[512];
vals[tid] = chunk_tops[row * 512 + int(tid)] - lse_in;
vals[tid + 256u] = chunk_tops[row * 512 + int(tid) + 256] - lse_in;
threadgroup_barrier(mem_flags::mem_threadgroup);

topp_bitonic_512_desc(vals, tid);
tg_mass[tid] = isfinite(vals[tid]) ? exp(vals[tid]) : 0.0f;
tg_mass[tid + 256u] = isfinite(vals[tid + 256u]) ? exp(vals[tid + 256u]) : 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float found_thr;
threadgroup float found_lse;
threadgroup int need_radix;
if (tid == 0u) {
    const float target = top_p;
    float mass_above = 0.0f;
    int hit = -1;
    for (int d = 0; d < 512; ++d) {
        if (mass_above >= target) {
            hit = d - 1;
            break;
        }
        mass_above += tg_mass[d];
    }
    if (hit >= 0) {
        found_thr = vals[hit];
        int last = hit;
        while (last + 1 < 512 && vals[last + 1] == found_thr) ++last;
        if (last < 511) {
            const float m0 = vals[0] * inv_t;
            float z = 0.0f;
            for (int d = 0; d <= last; ++d) {
                if (isfinite(vals[d])) z += exp(vals[d] * inv_t - m0);
            }
            found_lse = m0 + log(max(z, 1e-30f));
            need_radix = 0;
        } else {
            need_radix = 2;
        }
    } else if (mass_above >= target) {
        found_thr = vals[511];
        need_radix = 2;
    } else {
        need_radix = 1;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (need_radix == 0) {
    if (tid == 0u) {
        meta_out[row * 3 + 0] = lse_in;
        meta_out[row * 3 + 1] = found_thr;
        meta_out[row * 3 + 2] = found_lse;
    }
    return;
}

const device T1* p_base = base_in + ulong(row) * ulong(V);
const device T2* p_bias = bias_in + ulong(row) * ulong(V);
if (need_radix == 1) {
    threadgroup atomic_uint bin_cnt_a[256];
    threadgroup atomic_uint bin_mass_a[256];
    threadgroup uint prefix_key;
    threadgroup float rem_target;
    if (tid == 0u) {
        prefix_key = 0u;
        rem_target = top_p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m_scale = float(1u << 28);

    for (int round = 0; round < 4; ++round) {
        const uint shift = uint(24 - round * 8);
        const uint mask = (round == 0) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&bin_cnt_a[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_mass_a[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cur_pref = prefix_key;
        for (int i = int(tid); i < V; i += 256) {
            const float v = (float(p_base[i]) + float(p_bias[i])) - lse_in;
            const uint k = topp_float_to_key(v);
            if ((k & mask) == cur_pref) {
                const uint b = (k >> shift) & 0xFFu;
                const uint pm = uint(clamp(rint(exp(v) * m_scale), 0.0f, float(1u << 28)));
                atomic_fetch_add_explicit(&bin_mass_a[b], pm, memory_order_relaxed);
                atomic_fetch_add_explicit(&bin_cnt_a[b], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const float targ_f = rem_target;
            float acc_f = 0.0f;
            uint chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const float bm = float(atomic_load_explicit(&bin_mass_a[b], memory_order_relaxed)) / m_scale;
                const uint bc = atomic_load_explicit(&bin_cnt_a[b], memory_order_relaxed);
                if (bc > 0u) {
                    if (acc_f + bm >= targ_f) {
                        chosen = uint(b);
                        rem_target = max(0.0f, targ_f - acc_f);
                        break;
                    }
                    acc_f += bm;
                    chosen = uint(b);
                }
            }
            prefix_key = cur_pref | (chosen << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) found_thr = topp_key_to_float(prefix_key);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

const float thr = found_thr;
const float m0 = vals[0] * inv_t;
float loc_z = 0.0f;
for (int i = int(tid); i < V; i += 256) {
    const float v = (float(p_base[i]) + float(p_bias[i])) - lse_in;
    if (v >= thr) loc_z += exp(v * inv_t - m0);
}
threadgroup float sg_z[8];
const float sz = simd_sum(loc_z);
if (thread_index_in_simdgroup == 0u) sg_z[simdgroup_index_in_threadgroup] = sz;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    float z = 0.0f;
    for (int s = 0; s < 8; ++s) z += sg_z[s];
    meta_out[row * 3 + 0] = lse_in;
    meta_out[row * 3 + 1] = thr;
    meta_out[row * 3 + 2] = m0 + log(max(z, 1e-30f));
}
"""

_ADD_TOPP_RENORM_P3_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);
const float inv_t = cfg_buf[1];
const float lse_in = meta_in[row * 3 + 0];
const float thr = meta_in[row * 3 + 1];
const float lse_renorm = meta_in[row * 3 + 2];

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T1* p_base = base_in + ulong(row) * ulong(V);
const device T2* p_bias = bias_in + ulong(row) * ulong(V);
device float* p_out = out_lp + ulong(row) * ulong(V);

for (int i = start + int(tid); i < end; i += 256) {
    const float lp = (float(p_base[i]) + float(p_bias[i])) - lse_in;
    p_out[i] = (lp >= thr) ? (lp * inv_t - lse_renorm) : -INFINITY;
}
"""

_ADD_TOPP_RENORM_P3_SAMPLE_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);
const float inv_t = cfg_buf[1];
const float lse_in = meta_in[row * 3 + 0];
const float thr = meta_in[row * 3 + 1];
const float lse_renorm = meta_in[row * 3 + 2];
const uint row_seed = seeds[row];

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T1* p_base = base_in + ulong(row) * ulong(V);
const device T2* p_bias = bias_in + ulong(row) * ulong(V);
device float* p_out = out_lp + ulong(row) * ulong(V);

float best_g = -INFINITY;
int best_i = 0;
for (int i = start + int(tid); i < end; i += 256) {
    const float lp = (float(p_base[i]) + float(p_bias[i])) - lse_in;
    const float out_v = (lp >= thr) ? (lp * inv_t - lse_renorm) : -INFINITY;
    p_out[i] = out_v;
    if (isfinite(out_v)) {
        uint h = row_seed ^ (uint(i) * 0x9E3779B9u);
        h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
        h = (h ^ (h >> 13)) * 0xC2B2AE35u;
        h ^= (h >> 16);
        const float u = (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
        const float g = out_v - log(-log(u));
        if (g > best_g) {
            best_g = g;
            best_i = i;
        }
    }
}

#pragma clang loop unroll(full)
for (uint off = 16u; off > 0u; off >>= 1) {
    const float og = simd_shuffle_xor(best_g, off);
    const int oi = simd_shuffle_xor(best_i, off);
    if (og > best_g || (og == best_g && oi < best_i)) {
        best_g = og;
        best_i = oi;
    }
}
threadgroup float sg_g[8];
threadgroup int sg_i[8];
if (lane == 0u) {
    sg_g[sg] = best_g;
    sg_i[sg] = best_i;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    float bg = sg_g[0];
    int bi = sg_i[0];
    for (int s = 1; s < 8; ++s) {
        if (sg_g[s] > bg || (sg_g[s] == bg && sg_i[s] < bi)) {
            bg = sg_g[s];
            bi = sg_i[s];
        }
    }
    chunk_g[row * 16 + chunk] = bg;
    chunk_i[row * 16 + chunk] = bi;
}
"""


@functools.cache
def _add_topp_renorm_sample_p3_kernel():
    return mx.fast.metal_kernel(
        name="omlx_add_topp_renorm_p3_sample",
        input_names=["base_in", "bias_in", "meta_in", "params", "cfg_buf", "seeds"],
        output_names=["out_lp", "chunk_g", "chunk_i"],
        header=_FAST_TOPP_HDR,
        source=_ADD_TOPP_RENORM_P3_SAMPLE_SRC,
    )


@functools.cache
def _add_topp_renorm_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_add_topp_renorm_p1",
        input_names=["base_in", "bias_in", "params"],
        output_names=["chunk_max", "chunk_sums", "chunk_tops"],
        header=_FAST_TOPP_HDR,
        source=_ADD_TOPP_RENORM_P1_SRC,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_add_topp_renorm_p2",
        input_names=["base_in", "bias_in", "chunk_max", "chunk_sums", "chunk_tops", "params", "cfg_buf"],
        output_names=["meta_out"],
        header=_FAST_TOPP_HDR,
        source=_ADD_TOPP_RENORM_P2_SRC,
    )
    p3 = mx.fast.metal_kernel(
        name="omlx_add_topp_renorm_p3",
        input_names=["base_in", "bias_in", "meta_in", "params", "cfg_buf"],
        output_names=["out_lp"],
        header=_FAST_TOPP_HDR,
        source=_ADD_TOPP_RENORM_P3_SRC,
    )
    return p1, p2, p3


def apply_add_logprobs_top_p_renorm(
    base: mx.array, bias: mx.array, top_p: float, temp: float
) -> mx.array:
    """Fused ``apply_top_p_renorm(log_softmax(base + bias), top_p, temp)`` -> float32.

    Eliminates intermediate ``bias.astype(fp32)``, ``base + bias``, ``logsumexp``,
    and ``sub`` full-vocab DRAM passes in DSpark's 5-step autoregressive draft loop.
    """
    if (
        _fast_top_p_enabled()
        and mx.default_device() != mx.cpu
        and temp > 0
        and 0 < top_p < 1
        and base.ndim == 2
        and bias.shape == base.shape
        and int(base.shape[1]) >= 4096
        and int(base.shape[0]) >= 1
        and base.dtype in (mx.float32, mx.bfloat16)
        and bias.dtype in (mx.float32, mx.bfloat16)
    ):
        rows, v = int(base.shape[0]), int(base.shape[1])
        b1 = mx.contiguous(base)
        b2 = mx.contiguous(bias)
        p1, p2, p3 = _add_topp_renorm_kernels()
        params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
        cfg = mx.array([float(top_p), float(1.0 / temp), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
        cm, cs, ct = p1(
            inputs=[b1, b2, params],
            template=[("T1", b1.dtype), ("T2", b2.dtype)],
            grid=(16 * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, 16), (rows, 16), (rows, 512)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        (meta,) = p2(
            inputs=[b1, b2, cm, cs, ct, params, cfg],
            template=[("T1", b1.dtype), ("T2", b2.dtype)],
            grid=(256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * 3,)],
            output_dtypes=[mx.float32],
        )
        (out,) = p3(
            inputs=[b1, b2, meta, params, cfg],
            template=[("T1", b1.dtype), ("T2", b2.dtype)],
            grid=(16 * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, v)],
            output_dtypes=[mx.float32],
        )
        return out
    sl = base.astype(mx.float32) + bias.astype(mx.float32)
    lp = sl - mx.logsumexp(sl, axis=-1, keepdims=True)
    return apply_top_p_renorm(lp, top_p, temp)


def apply_add_logprobs_top_p_renorm_sample(
    base: mx.array, bias: mx.array, top_p: float, temp: float
) -> tuple[mx.array, mx.array]:
    """Fused ``apply_add_logprobs_top_p_renorm`` + exact Gumbel-max categorical sampling.

    Returns ``(acc_lp [rows, V] float32, tokens [rows] uint32)``, eliminating the
    full-vocab DRAM read-back of ``mx.random.categorical(acc_lp)`` in DSpark's
    5-step autoregressive draft loop (~1.06ms saved at B=8).
    """
    if (
        _fast_top_p_enabled()
        and mx.default_device() != mx.cpu
        and temp > 0
        and 0 < top_p < 1
        and base.ndim == 2
        and bias.shape == base.shape
        and int(base.shape[1]) >= 4096
        and int(base.shape[0]) >= 1
        and base.dtype in (mx.float32, mx.bfloat16)
        and bias.dtype in (mx.float32, mx.bfloat16)
    ):
        rows, v = int(base.shape[0]), int(base.shape[1])
        b1 = mx.contiguous(base)
        b2 = mx.contiguous(bias)
        p1, p2, _ = _add_topp_renorm_kernels()
        p3s = _add_topp_renorm_sample_p3_kernel()
        params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
        cfg = mx.array([float(top_p), float(1.0 / temp), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
        # Pad seeds to >= 8 uint32s so Metal always binds `device` address space.
        seeds = mx.random.randint(1, 0x7FFFFFFF, shape=(max(8, rows),), dtype=mx.uint32)
        cm, cs, ct = p1(
            inputs=[b1, b2, params],
            template=[("T1", b1.dtype), ("T2", b2.dtype)],
            grid=(16 * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, 16), (rows, 16), (rows, 512)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        (meta,) = p2(
            inputs=[b1, b2, cm, cs, ct, params, cfg],
            template=[("T1", b1.dtype), ("T2", b2.dtype)],
            grid=(256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows * 3,)],
            output_dtypes=[mx.float32],
        )
        out, cg, ci = p3s(
            inputs=[b1, b2, meta, params, cfg, seeds],
            template=[("T1", b1.dtype), ("T2", b2.dtype)],
            grid=(16 * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, v), (rows, 16), (rows, 16)],
            output_dtypes=[mx.float32, mx.float32, mx.int32],
        )
        best_c = mx.argmax(cg, axis=-1, keepdims=True)
        tok = mx.take_along_axis(ci, best_c, axis=-1).squeeze(-1).astype(mx.uint32)
        return out, tok
    out = apply_add_logprobs_top_p_renorm(base, bias, top_p, temp)
    tok = mx.random.categorical(out).astype(mx.uint32).reshape(int(base.shape[0]))
    return out, tok


# Wave 20: 1-Pass Add + Streaming LSE + Top-512 Sparse Nucleus + Gumbel Sample, plus
# TG-SRAM open-addressing sparse lookup for batched rejection verify.
# Cuts 5-step DSpark sampling at B=2..8 from 1.44-1.77ms -> 0.37-0.40ms (-1.06 to -1.39ms)
# and eliminates 20.7MB of full-vocab FP32 accept_lps writes (128x smaller, 0.0 KL lossless).
_ADD_SPARSE_NUC_P1_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int chunk = int(threadgroup_position_in_grid.x);
const int row = int(threadgroup_position_in_grid.y);
const int V = int(params[0]);

const int chunk_sz = (V + 15) / 16;
const int start = chunk * chunk_sz;
const int end = min(V, start + chunk_sz);
const device T1* p_base = base_in + ulong(row) * ulong(V);
const device T2* p_bias = bias_in + ulong(row) * ulong(V);

float m_loc = -INFINITY;
float s_loc = 0.0f;
float top0 = -INFINITY, top1 = -INFINITY, drop_loc = -INFINITY;
int id0 = -1, id1 = -1;
for (int i = start + int(tid); i < end; i += 256) {
    const float v = float(p_base[i]) + float(p_bias[i]);
    if (v > m_loc) {
        s_loc = s_loc * exp(m_loc - v) + 1.0f;
        m_loc = v;
    } else if (isfinite(v)) {
        s_loc += exp(v - m_loc);
    }
    if (v > top0) {
        drop_loc = max(drop_loc, top1);
        top1 = top0; id1 = id0;
        top0 = v; id0 = i;
    } else if (v > top1) {
        drop_loc = max(drop_loc, top1);
        top1 = v; id1 = i;
    } else if (v > drop_loc) {
        drop_loc = v;
    }
}

threadgroup float sg_m[8], sg_s[8], sg_d[8];
const float m_sg = simd_max(m_loc);
const float s_sg = simd_sum(isfinite(m_sg) ? (s_loc * exp(m_loc - m_sg)) : 0.0f);
const float d_sg = simd_max(drop_loc);
if (lane == 0u) { sg_m[sg] = m_sg; sg_s[sg] = s_sg; sg_d[sg] = d_sg; }

threadgroup float vals[512];
threadgroup int ids[512];
vals[tid] = top0; ids[tid] = id0;
vals[tid + 256u] = top1; ids[tid + 256u] = id1;
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);
if (tid == 0u) {
    float cm = -INFINITY;
    float dm = vals[32];
    for (int i = 0; i < 8; ++i) { cm = max(cm, sg_m[i]); dm = max(dm, sg_d[i]); }
    float cs = 0.0f;
    if (isfinite(cm)) {
        for (int i = 0; i < 8; ++i) if (isfinite(sg_m[i])) cs += sg_s[i] * exp(sg_m[i] - cm);
    }
    chunk_max[row * 16 + chunk] = cm;
    chunk_sums[row * 16 + chunk] = cs;
    chunk_drops[row * 16 + chunk] = dm;
}
if (tid < 32u) {
    const int base = (row * 16 + chunk) * 32 + int(tid);
    chunk_vals[base] = vals[tid];
    chunk_ids[base] = ids[tid];
}
"""

_ADD_SPARSE_NUC_P2_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int row = int(threadgroup_position_in_grid.y);
const float top_p = cfg[0];
const float inv_t = cfg[1];
const uint seed = seeds[row];

threadgroup float tg_lse_in;
if (tid == 0u) {
    float gm = -INFINITY;
    for (int c = 0; c < 16; ++c) gm = max(gm, chunk_max[row * 16 + c]);
    float gs = 0.0f;
    if (isfinite(gm)) {
        for (int c = 0; c < 16; ++c) {
            const float cm = chunk_max[row * 16 + c];
            if (isfinite(cm)) gs += chunk_sums[row * 16 + c] * exp(cm - gm);
        }
    }
    tg_lse_in = gm + log(max(gs, 1e-30f));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const float lse_in = tg_lse_in;

threadgroup float vals[512];
threadgroup int ids[512];
threadgroup float tg_mass[512];
const int rbase = row * 512;
vals[tid] = chunk_vals[rbase + int(tid)] - lse_in;
ids[tid] = chunk_ids[rbase + int(tid)];
vals[tid + 256u] = chunk_vals[rbase + int(tid) + 256] - lse_in;
ids[tid + 256u] = chunk_ids[rbase + int(tid) + 256];
threadgroup_barrier(mem_flags::mem_threadgroup);

nuc_bitonic_512_desc(vals, ids, tid);
tg_mass[tid] = isfinite(vals[tid]) ? exp(vals[tid]) : 0.0f;
tg_mass[tid + 256u] = isfinite(vals[tid + 256u]) ? exp(vals[tid + 256u]) : 0.0f;
threadgroup_barrier(mem_flags::mem_threadgroup);

threadgroup float tg_cutoff, tg_lse;
threadgroup int tg_keep_n;
const int top_k_cfg = int(cfg[2] + 0.5f);
if (tid == 0u) {
    if (top_k_cfg > 0) {
        const int k_lim = min(top_k_cfg, 512);
        int kn = k_lim;
        if (top_p > 0.0f && top_p < 1.0f) {
            float mass_above = 0.0f;
            kn = 0;
            for (int d = 0; d < k_lim; ++d) {
                if (mass_above >= top_p) break;
                kn = d + 1;
                mass_above += tg_mass[d];
            }
            if (kn < 1) kn = 1;
        }
        tg_keep_n = kn;
        tg_cutoff = vals[kn - 1];
        const float m0 = vals[0] * inv_t;
        float z = 0.0f;
        for (int d = 0; d < kn; ++d) {
            if (isfinite(vals[d])) {
                z += exp(vals[d] * inv_t - m0);
            }
        }
        tg_lse = m0 + log(max(z, 1e-30f));
    } else {
        float mass_above = 0.0f;
        int hit = -1;
        for (int d = 0; d < 512; ++d) {
            if (mass_above >= top_p) { hit = d - 1; break; }
            mass_above += tg_mass[d];
        }
        float cutoff = (hit >= 0) ? vals[hit] : vals[511];
        const float m0 = vals[0] * inv_t;
        float z = 0.0f;
        for (int d = 0; d < 512; ++d) {
            if (vals[d] >= cutoff && isfinite(vals[d])) {
                z += exp(vals[d] * inv_t - m0);
            }
        }
        tg_keep_n = 512;
        tg_cutoff = cutoff;
        tg_lse = m0 + log(max(z, 1e-30f));
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float cutoff = tg_cutoff;
const float lse = tg_lse;
const int keep_n = tg_keep_n;
const float v0 = vals[tid];
const float v1 = vals[tid + 256u];
const int id0 = ids[tid];
const int id1 = ids[tid + 256u];
const bool k0 = (top_k_cfg > 0) ? (int(tid) < keep_n) : (v0 >= cutoff);
const bool k1 = (top_k_cfg > 0) ? (int(tid) + 256 < keep_n) : (v1 >= cutoff);
const float lp0 = (k0 && isfinite(v0)) ? (v0 * inv_t - lse) : -INFINITY;
const float lp1 = (k1 && isfinite(v1)) ? (v1 * inv_t - lse) : -INFINITY;

out_ids[rbase + int(tid)] = id0;
out_ids[rbase + int(tid) + 256] = id1;
out_lp[rbase + int(tid)] = lp0;
out_lp[rbase + int(tid) + 256] = lp1;

auto gumbel_of = [&](uint idx_u) -> float {
    uint h = (seed ^ (idx_u * 0x9E3779B9u + 0x85EBCA6Bu));
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    const float u = clamp(float(h >> 8) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
    return -log(-log(u));
};
const float g0 = isfinite(lp0) ? (lp0 + gumbel_of(tid)) : -INFINITY;
const float g1 = isfinite(lp1) ? (lp1 + gumbel_of(tid + 256u)) : -INFINITY;
float best_g = (g0 >= g1) ? g0 : g1;
int   best_id = (g0 >= g1) ? id0 : id1;

#pragma clang loop unroll(full)
for (uint off = 16u; off > 0u; off >>= 1) {
    const float og = simd_shuffle_xor(best_g, off);
    const int   oi = simd_shuffle_xor(best_id, off);
    if (og > best_g || (og == best_g && oi < best_id)) { best_g = og; best_id = oi; }
}
threadgroup float sg_g[8];
threadgroup int   sg_id[8];
if (lane == 0u) { sg_g[sg] = best_g; sg_id[sg] = best_id; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0u) {
    float bg = (lane < 8u) ? sg_g[lane] : -INFINITY;
    int   bi = (lane < 8u) ? sg_id[lane] : ids[0];
    #pragma clang loop unroll(full)
    for (uint off = 4u; off > 0u; off >>= 1) {
        const float og = simd_shuffle_xor(bg, off);
        const int   oi = simd_shuffle_xor(bi, off);
        if (og > bg || (og == bg && oi < bi)) { bg = og; bi = oi; }
    }
    if (lane == 0u) out_tok[row] = uint(max(bi, 0));
}
"""

_SPARSE_Q_LOOKUP_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int j = int(threadgroup_position_in_grid.x);
const int b = int(threadgroup_position_in_grid.y);
const int K = int(d_2d_shape[1]);

const ulong q_row = ulong(b) * ulong(K) + ulong(j);
const ulong base512 = q_row * 512ul;

threadgroup atomic_int ht_key[1024];
threadgroup float      ht_val[1024];

#pragma clang loop unroll(full)
for (int i = 0; i < 4; ++i) {
    const uint s = tid + uint(i) * 256u;
    atomic_store_explicit(&ht_key[s], -1, memory_order_relaxed);
    ht_val[s] = -INFINITY;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int pass = 0; pass < 2; ++pass) {
    const int idx = int(tid) + pass * 256;
    const float lp = q_lps[base512 + ulong(idx)];
    const int tok = q_ids[base512 + ulong(idx)];
    if (tok >= 0 && isfinite(lp)) {
        uint slot = (uint(tok) * 2654435761u) & 1023u;
        for (int probe = 0; probe < 1024; ++probe) {
            int expected = -1;
            if (atomic_compare_exchange_weak_explicit(&ht_key[slot], &expected, tok, memory_order_relaxed, memory_order_relaxed)) {
                ht_val[slot] = lp;
                break;
            }
            if (expected == tok) {
                ht_val[slot] = lp;
                break;
            }
            slot = (slot + 1u) & 1023u;
        }
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

auto lookup = [&](int tok) -> float {
    if (tok < 0) return -INFINITY;
    uint slot = (uint(tok) * 2654435761u) & 1023u;
    for (int probe = 0; probe < 1024; ++probe) {
        const int k = atomic_load_explicit(&ht_key[slot], memory_order_relaxed);
        if (k == tok) return ht_val[slot];
        if (k == -1) return -INFINITY;
        slot = (slot + 1u) & 1023u;
    }
    return -INFINITY;
};

q_sup_out[base512 + ulong(tid)]        = lookup(t_ids[base512 + ulong(tid)]);
q_sup_out[base512 + ulong(tid) + 256u] = lookup(t_ids[base512 + ulong(tid) + 256u]);
if (tid == 0u) {
    q_at_out[q_row] = lookup(d_2d[q_row]);
}
"""


@functools.lru_cache(maxsize=1)
def _add_sparse_nuc_kernels():
    p1 = mx.fast.metal_kernel(
        name="omlx_add_sparse_nuc_p1",
        input_names=["base_in", "bias_in", "params"],
        output_names=["chunk_max", "chunk_sums", "chunk_drops", "chunk_vals", "chunk_ids"],
        header=_FAST_NUC_HDR,
        source=_ADD_SPARSE_NUC_P1_SRC,
    )
    p2 = mx.fast.metal_kernel(
        name="omlx_add_sparse_nuc_p2",
        input_names=["chunk_max", "chunk_sums", "chunk_drops", "chunk_vals", "chunk_ids", "cfg", "seeds"],
        output_names=["out_ids", "out_lp", "out_tok"],
        header=_FAST_NUC_HDR,
        source=_ADD_SPARSE_NUC_P2_SRC,
    )
    lkp = mx.fast.metal_kernel(
        name="omlx_sparse_q_lookup",
        input_names=["t_ids", "d_2d", "q_ids", "q_lps"],
        output_names=["q_at_out", "q_sup_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SPARSE_Q_LOOKUP_SRC,
    )
    return p1, p2, lkp


def fast_add_nucleus_sample_sparse(
    base: mx.array, bias: mx.array, top_p: float, temp: float, *, top_k: int = 0
) -> tuple[mx.array, mx.array, mx.array] | None:
    """1-pass fused add + streaming LSE + top-512 normalized sparse nucleus (+ optional top-k) + Gumbel sample.

    Returns ``(q_ids [rows, 512] int32, q_lps [rows, 512] float32, tok [rows] uint32)``
    where ``sum(exp(q_lps[r])) == 1.0`` and ``tok[r] ~ exp(q_lps[r])`` (0.0 KL lossless
    under Leviathan/Chen rejection sampling), or ``None`` if unsupported.
    """
    tk = int(top_k or 0)
    if not (
        _fast_top_p_enabled()
        and mx.default_device() != mx.cpu
        and temp > 0
        and 0 <= tk <= 512
        and (0 < top_p < 1 or tk > 0)
        and base.ndim == 2
        and bias.shape == base.shape
        and int(base.shape[1]) >= 4096
        and int(base.shape[0]) >= 1
        and base.dtype in (mx.float32, mx.bfloat16)
        and bias.dtype in (mx.float32, mx.bfloat16)
    ):
        return None
    rows, v = int(base.shape[0]), int(base.shape[1])
    b1 = mx.contiguous(base)
    b2 = mx.contiguous(bias)
    p1, p2, _ = _add_sparse_nuc_kernels()
    params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
    cfg = mx.array([float(top_p), float(1.0 / temp), float(tk), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    seeds = mx.random.randint(1, 0x7FFFFFFF, shape=(max(8, rows),), dtype=mx.uint32)
    cm, cs, cd, cv, ci = p1(
        inputs=[b1, b2, params],
        template=[("T1", b1.dtype), ("T2", b2.dtype)],
        grid=(16 * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 16), (rows, 16), (rows, 16), (rows, 512), (rows, 512)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.float32, mx.int32],
    )
    q_ids, q_lps, tok = p2(
        inputs=[cm, cs, cd, cv, ci, cfg, seeds],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, 512), (rows, 512), (rows,)],
        output_dtypes=[mx.int32, mx.float32, mx.uint32],
    )
    return q_ids, q_lps, tok


def sparse_q_lookup(
    t_ids: mx.array, d_2d: mx.array, q_ids: mx.array, q_lps: mx.array
) -> tuple[mx.array, mx.array]:
    """TG-SRAM hash-table lookup of ``q_at [B, K]`` and ``q_sup [B, K, 512]`` in 1 kernel."""
    b_cnt, k_cnt = int(d_2d.shape[0]), int(d_2d.shape[1])
    _, _, lkp = _add_sparse_nuc_kernels()
    return lkp(
        inputs=[
            mx.contiguous(t_ids.astype(mx.int32)),
            mx.contiguous(d_2d.astype(mx.int32)),
            mx.contiguous(q_ids.astype(mx.int32)),
            mx.contiguous(q_lps.astype(mx.float32)),
        ],
        grid=(k_cnt * 256, b_cnt, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b_cnt, k_cnt), (b_cnt, k_cnt, 512)],
        output_dtypes=[mx.float32, mx.float32],
    )


def fused_residual_logits(p_lp: mx.array, q_lp: mx.array) -> mx.array:
    """Single-pass Metal log(max(exp(p) - exp(q), 0)) with fallback to p_lp if sum == 0."""
    if (
        _fast_top_p_enabled()
        and mx.default_device() != mx.cpu
        and p_lp.ndim == 2
        and q_lp.shape == p_lp.shape
        and int(p_lp.shape[1]) >= 4096
        and int(p_lp.shape[0]) >= 1
    ):
        rows, v = int(p_lp.shape[0]), int(p_lp.shape[1])
        params = mx.array([v, 0, 0, 0, 0, 0, 0, 0], dtype=mx.int32)
        return _fused_residual_logits_kernel()(
            inputs=[
                mx.contiguous(p_lp.astype(mx.float32)),
                mx.contiguous(q_lp.astype(mx.float32)),
                params,
            ],
            grid=(1024, rows, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(rows, v)],
            output_dtypes=[mx.float32],
        )[0]
    p_all = mx.exp(p_lp.astype(mx.float32))
    res = mx.maximum(p_all - mx.exp(q_lp.astype(mx.float32)), 0.0)
    z = res.sum(axis=-1, keepdims=True)
    return mx.log(mx.where(z > 0, res, p_all))


def apply_min_p(
    logprobs: mx.array,
    min_p: float,
    min_tokens_to_keep: int = 1,
) -> mx.array:
    """Min-p filtering — drop tokens with probability below
    ``max(p) * min_p``, while always keeping ``min_tokens_to_keep`` tokens."""
    if not (0 <= min_p <= 1.0):
        raise ValueError(
            f"`min_p` has to be a float in the [0, 1] interval, but is {min_p}"
        )
    if not isinstance(min_tokens_to_keep, int) or (min_tokens_to_keep < 1):
        raise ValueError(
            f"`min_tokens_to_keep` has to be a positive integer, but is {min_tokens_to_keep}"
        )

    top_logprobs = mx.max(logprobs, axis=-1, keepdims=True)
    scaled_min_p = top_logprobs + math.log(min_p)
    tokens_to_remove = logprobs < scaled_min_p

    if min_tokens_to_keep > 1:
        top_indices = mx.argpartition(logprobs, kth=-min_tokens_to_keep, axis=-1)
        top_indices = top_indices[..., -min_tokens_to_keep:]
        tokens_to_remove = mx.put_along_axis(
            tokens_to_remove,
            top_indices,
            mx.array(False),
            axis=-1,
        )

    return mx.where(tokens_to_remove, -float("inf"), logprobs)


# The k largest entries of a row lie in the k chunks with the largest maxima,
# so ranking V / chunk maxima and k * chunk candidates finds them exactly.
# MLX argpartition sorts the whole row, which costs more at vocab scale.
_TOP_K_CHUNK = 128
_TOPK_METAL_MIN_VOCAB = 256
_TOPK_METAL_MAX_VOCAB = 262144
_TOPK_METAL_MAX_K = 64

_TOPK_STAGE1_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint blk = threadgroup_position_in_grid.x * 8u + sg;
    uint row = threadgroup_position_in_grid.y;
    uint n_blk = (uint(V) + 127u) >> 7;
    if (blk >= n_blk) return;

    uint base = row * uint(V) + blk * 128u;
    uint rem = uint(V) - blk * 128u;
    uint lim = rem < 128u ? rem : 128u;

    float v0 = (lane < lim) ? float(logits[base + lane]) : -INFINITY;
    float v1 = (lane + 32u < lim) ? float(logits[base + lane + 32u]) : -INFINITY;
    float v2 = (lane + 64u < lim) ? float(logits[base + lane + 64u]) : -INFINITY;
    float v3 = (lane + 96u < lim) ? float(logits[base + lane + 96u]) : -INFINITY;

    float bm = simd_max(max(max(v0, v1), max(v2, v3)));

    float bs = 0.0f;
    if (COMPUTE_LSE != 0) {
        float s = 0.0f;
        if (bm > -INFINITY) {
            if (v0 > -INFINITY) s += exp(v0 - bm);
            if (v1 > -INFINITY) s += exp(v1 - bm);
            if (v2 > -INFINITY) s += exp(v2 - bm);
            if (v3 > -INFINITY) s += exp(v3 - bm);
        }
        bs = simd_sum(s);
    }

    if (lane == 0u) {
        uint out_idx = row * n_blk + blk;
        bmax[out_idx] = bm;
        if (COMPUTE_LSE != 0) {
            blse[out_idx] = (bm > -INFINITY && bs > 0.0f) ? (bm + log(bs)) : -INFINITY;
        }
    }
"""

_TOPK_STAGE2_SOURCE = """
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    uint row = threadgroup_position_in_grid.y;
    uint n_blk = (uint(V) + 127u) >> 7;
    uint row_blk_base = row * n_blk;

    threadgroup float tg_val[2][8];
    threadgroup int tg_idx[2][8];
    threadgroup float tg_sum[8];
    threadgroup int sel_blks[64];

    float log_z = 0.0f;
    int n_sel = min(K, int(n_blk));

    {
        float bm_reg[8];
        int bi_reg[8];
        float local_lse_max = -INFINITY;
        float local_lse_sum = 0.0f;
        float best_bm = -INFINITY;
        int best_bi = -1;
        int best_slot = -1;

        for (int i = 0; i < 8; ++i) {
            uint b = tid + uint(i) * 256u;
            if (b < n_blk) {
                float m = bmax[row_blk_base + b];
                bm_reg[i] = m;
                bi_reg[i] = int(b);
                if (best_bi < 0 || m > best_bm || (m == best_bm && int(b) < best_bi)) {
                    best_bm = m;
                    best_bi = int(b);
                    best_slot = i;
                }
                if (NORMALIZE != 0) {
                    float l = blse[row_blk_base + b];
                    if (l > -INFINITY) {
                        if (local_lse_max == -INFINITY) {
                            local_lse_max = l;
                            local_lse_sum = 1.0f;
                        } else if (l > local_lse_max) {
                            local_lse_sum = local_lse_sum * exp(local_lse_max - l) + 1.0f;
                            local_lse_max = l;
                        } else {
                            local_lse_sum += exp(l - local_lse_max);
                        }
                    }
                }
            } else {
                bm_reg[i] = -INFINITY;
                bi_reg[i] = -1;
            }
        }

        if (NORMALIZE != 0) {
            float sg_m = simd_max(local_lse_max);
            float adj = (local_lse_max > -INFINITY && sg_m > -INFINITY)
                            ? local_lse_sum * exp(local_lse_max - sg_m)
                            : 0.0f;
            float sg_s = simd_sum(adj);
            if (lane == 0u) {
                tg_val[0][sg] = sg_m;
                tg_sum[sg] = sg_s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[0][0];
            for (int w = 1; w < 8; ++w) gm = max(gm, tg_val[0][w]);
            float gs = 0.0f;
            if (gm > -INFINITY) {
                for (int w = 0; w < 8; ++w) {
                    if (tg_val[0][w] > -INFINITY) gs += tg_sum[w] * exp(tg_val[0][w] - gm);
                }
            }
            log_z = (gm > -INFINITY && gs > 0.0f) ? (gm + log(gs)) : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int r = 0; r < n_sel; ++r) {
            int buf = r & 1;
            float sm = simd_max(best_bm);
            int cand_i = (best_bi >= 0 && best_bm == sm) ? best_bi : 0x7fffffff;
            int si = simd_min(cand_i);
            if (lane == 0u) {
                tg_val[buf][sg] = sm;
                tg_idx[buf][sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[buf][0];
            int gi = tg_idx[buf][0];
            for (int w = 1; w < 8; ++w) {
                if (tg_idx[buf][w] < 0x7fffffff &&
                    (gi == 0x7fffffff || tg_val[buf][w] > gm ||
                     (tg_val[buf][w] == gm && tg_idx[buf][w] < gi))) {
                    gm = tg_val[buf][w];
                    gi = tg_idx[buf][w];
                }
            }
            if (tid == 0u) sel_blks[r] = gi;
            if (best_bi == gi && best_slot >= 0) {
                bm_reg[best_slot] = -INFINITY;
                bi_reg[best_slot] = -1;
                best_bm = -INFINITY;
                best_bi = -1;
                best_slot = -1;
                for (int i = 0; i < 8; ++i) {
                    if (bi_reg[i] >= 0 &&
                        (best_bi < 0 || bm_reg[i] > best_bm ||
                         (bm_reg[i] == best_bm && bi_reg[i] < best_bi))) {
                        best_bm = bm_reg[i];
                        best_bi = bi_reg[i];
                        best_slot = i;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        constexpr int MAX_IT = (K + 1) >> 1;
        float ev_reg[MAX_IT];
        int ei_reg[MAX_IT];
        float best_ev = -INFINITY;
        int best_ei = -1;
        int best_eslot = -1;
        uint half_id = tid >> 7;
        uint in_blk = tid & 127u;
        uint row_base = row * uint(V);

        for (int it = 0; it < MAX_IT; ++it) {
            int sel_pos = it * 2 + int(half_id);
            if (sel_pos < n_sel) {
                int blk = sel_blks[sel_pos];
                uint col = uint(blk) * 128u + in_blk;
                if (col < uint(V)) {
                    float val = float(logits[row_base + col]);
                    ev_reg[it] = val;
                    ei_reg[it] = int(col);
                    if (best_ei < 0 || val > best_ev ||
                        (val == best_ev && int(col) < best_ei)) {
                        best_ev = val;
                        best_ei = int(col);
                        best_eslot = it;
                    }
                } else {
                    ev_reg[it] = -INFINITY;
                    ei_reg[it] = -1;
                }
            } else {
                ev_reg[it] = -INFINITY;
                ei_reg[it] = -1;
            }
        }

        for (int r = 0; r < K; ++r) {
            int buf = r & 1;
            float sm = simd_max(best_ev);
            int cand_i = (best_ei >= 0 && best_ev == sm) ? best_ei : 0x7fffffff;
            int si = simd_min(cand_i);
            if (lane == 0u) {
                tg_val[buf][sg] = sm;
                tg_idx[buf][sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = tg_val[buf][0];
            int gi = tg_idx[buf][0];
            for (int w = 1; w < 8; ++w) {
                if (tg_idx[buf][w] < 0x7fffffff &&
                    (gi == 0x7fffffff || tg_val[buf][w] > gm ||
                     (tg_val[buf][w] == gm && tg_idx[buf][w] < gi))) {
                    gm = tg_val[buf][w];
                    gi = tg_idx[buf][w];
                }
            }
            if (tid == 0u) {
                out_ids[row * uint(K) + uint(r)] = gi;
                out_vals[row * uint(K) + uint(r)] = (gm > -INFINITY) ? (gm - log_z) : -INFINITY;
            }
            if (best_ei == gi && best_eslot >= 0) {
                ev_reg[best_eslot] = -INFINITY;
                ei_reg[best_eslot] = -1;
                best_ev = -INFINITY;
                best_ei = -1;
                best_eslot = -1;
                for (int it = 0; it < MAX_IT; ++it) {
                    if (ei_reg[it] >= 0 &&
                        (best_ei < 0 || ev_reg[it] > best_ev ||
                         (ev_reg[it] == best_ev && ei_reg[it] < best_ei))) {
                        best_ev = ev_reg[it];
                        best_ei = ei_reg[it];
                        best_eslot = it;
                    }
                }
            }
        }
    }
"""

_TOPK_STAGE1_KERNEL = None
_TOPK_STAGE2_KERNEL = None


def _get_topk_kernels():
    global _TOPK_STAGE1_KERNEL, _TOPK_STAGE2_KERNEL
    if _TOPK_STAGE1_KERNEL is None:
        _TOPK_STAGE1_KERNEL = mx.fast.metal_kernel(
            name="omlx_topk_block_max_lse",
            input_names=["logits"],
            output_names=["bmax", "blse"],
            source=_TOPK_STAGE1_SOURCE,
        )
        _TOPK_STAGE2_KERNEL = mx.fast.metal_kernel(
            name="omlx_topk_merge_sorted",
            input_names=["logits", "bmax", "blse"],
            output_names=["out_ids", "out_vals"],
            source=_TOPK_STAGE2_SOURCE,
        )
    return _TOPK_STAGE1_KERNEL, _TOPK_STAGE2_KERNEL


def _can_use_metal_topk(values: mx.array, k: int) -> bool:
    vocab = int(values.shape[-1])
    return (
        1 <= k <= _TOPK_METAL_MAX_K
        and _TOPK_METAL_MIN_VOCAB <= vocab <= _TOPK_METAL_MAX_VOCAB
        and values.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and values.size > 0
    )


def _chunked_top_k(values: mx.array, k: int, chunk: int) -> mx.array:
    vocab = values.shape[-1]
    lead = values.shape[:-1]
    blocks = values.reshape(-1, vocab // chunk, chunk)
    best = mx.argpartition(-blocks.max(axis=-1), kth=k - 1, axis=-1)[:, :k]
    cand = mx.take_along_axis(blocks, best[:, :, None], axis=1)
    pick = mx.argpartition(-cand.reshape(-1, k * chunk), kth=k - 1, axis=-1)[:, :k]
    picked = mx.take_along_axis(best, pick // chunk, axis=-1)
    return (picked * chunk + pick % chunk).reshape(*lead, k)


def fused_topk_logprobs(
    values: mx.array, k: int, *, normalize: bool = True
) -> tuple[mx.array, mx.array]:
    """Return descending top-``k`` ``(ids, vals)`` in float32.

    When ``normalize`` is True, ``values`` are raw logits and ``vals`` are
    exact float32 log-probabilities without materializing a vocab-wide buffer.
    """
    if _can_use_metal_topk(values, k):
        lead = values.shape[:-1]
        vocab = int(values.shape[-1])
        rows = int(values.size // vocab)
        flat = values.reshape(rows, vocab)
        n_blk = (vocab + _TOP_K_CHUNK - 1) // _TOP_K_CHUNK
        n_tg_x = (n_blk + 7) // 8
        k1, k2 = _get_topk_kernels()
        flag = 1 if normalize else 0
        bmax, blse = k1(
            inputs=[flat],
            template=[("V", vocab), ("COMPUTE_LSE", flag)],
            grid=(n_tg_x * 256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, n_blk), (rows, n_blk)],
            output_dtypes=[mx.float32, mx.float32],
        )
        out_ids, out_vals = k2(
            inputs=[flat, bmax, blse],
            template=[("V", vocab), ("K", k), ("NORMALIZE", flag)],
            grid=(256, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, k), (rows, k)],
            output_dtypes=[mx.int32, mx.float32],
        )
        return out_ids.reshape(*lead, k), out_vals.reshape(*lead, k)

    source = (
        values.astype(mx.float32) - mx.logsumexp(values.astype(mx.float32), axis=-1, keepdims=True)
        if normalize
        else values
    )
    idx = top_k_indices(source, k).astype(mx.int32)
    vals = mx.take_along_axis(source, idx, axis=-1).astype(mx.float32)
    order = mx.argsort(-vals, axis=-1)
    return (
        mx.take_along_axis(idx, order, axis=-1),
        mx.take_along_axis(vals, order, axis=-1),
    )


def top_k_indices(values: mx.array, k: int) -> mx.array:
    """Indices of the ``k`` largest entries along the last axis."""
    if _can_use_metal_topk(values, k):
        return fused_topk_logprobs(values, k, normalize=False)[0].astype(mx.uint32)
    vocab = values.shape[-1]
    if k > 64 or vocab % _TOP_K_CHUNK or vocab < 64 * _TOP_K_CHUNK:
        return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k]
    return _chunked_top_k(values, k, _TOP_K_CHUNK)


def top_k_indices_wide(values: mx.array, k: int) -> mx.array:
    """``top_k_indices`` for ``k`` up to a few hundred, with 64-wide chunks."""
    vocab = values.shape[-1]
    if vocab % 64 or vocab // 64 <= k:
        return mx.argpartition(-values, kth=k - 1, axis=-1)[..., :k]
    return _chunked_top_k(values, k, 64)


def apply_top_k(logprobs: mx.array, top_k: int) -> mx.array:
    """Top-k filtering — keep only the ``top_k`` highest-probability tokens."""
    vocab_size = logprobs.shape[-1]
    if not isinstance(top_k, int) or not (0 < top_k < vocab_size):
        raise ValueError(
            f"`top_k` has to be an integer in the (0, {vocab_size}] interval,"
            f" but is {top_k}."
        )
    keep = top_k_indices(logprobs, top_k)
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(
        out, keep, mx.take_along_axis(logprobs, keep, axis=-1), axis=-1
    )


def apply_top_p_top_k(logprobs: mx.array, top_p: float, top_k: int) -> mx.array:
    """``apply_top_k(apply_top_p(logprobs, top_p), top_k)`` without a vocab sort.

    Top-p keeps a prefix of the descending order and top-k keeps the first k
    survivors, so only the k highest tokens can remain. For those, the top-p
    test needs the mass of higher-ranked tokens, which are also among the k.
    ``logprobs`` must be normalized over the vocabulary.
    """
    vocab_size = logprobs.shape[-1]
    if top_k >= vocab_size:
        return apply_top_p(logprobs, top_p)
    idx, vals = fused_topk_logprobs(logprobs, top_k, normalize=False)
    probs = mx.exp(vals)
    mass_above = mx.cumsum(probs, axis=-1) - probs
    vals = mx.where(mass_above < top_p, vals, -float("inf"))
    out = mx.full(logprobs.shape, -float("inf"), dtype=logprobs.dtype)
    return mx.put_along_axis(out, idx, vals.astype(logprobs.dtype), axis=-1)


def apply_xtc(
    logits: mx.array,
    xtc_probability: float,
    xtc_threshold: float,
    xtc_special_tokens: List[int],
) -> mx.array:
    """XTC sampling — with ``xtc_probability``, mask out all but the lowest
    above-threshold token to encourage diversity."""
    if not (0 <= xtc_threshold <= 0.5):
        raise ValueError(
            f"`threshold` has to be a float in the [0, 0.5] interval, but is {xtc_threshold}"
        )
    if not (0 <= xtc_probability <= 1.0):
        raise ValueError(
            f"`probability` has to be a float in the [0, 1] interval, but is {xtc_probability}"
        )

    probs = mx.softmax(logits, -1)
    mask = probs > mx.where(probs > xtc_threshold, probs, mx.inf).min(
        axis=-1, keepdims=True
    )
    if xtc_special_tokens:
        mask[..., xtc_special_tokens] = False

    return mx.where(
        mx.random.uniform(0, 1) > xtc_probability,
        logits,
        mx.where(mask, -mx.inf, logits),
    )


def make_no_repeat_ngram_processor(
    ngram_size: int, window: int = 0
) -> Callable[[mx.array, mx.array], mx.array]:
    """Ban tokens that would repeat an n-gram already in ``tokens``.

    A nonzero ``window`` searches only the last ``window`` tokens.
    Lazy ops only, so the decode step does not wait on the host.
    """

    def no_repeat_ngram_processor(tokens: mx.array, logits: mx.array) -> mx.array:
        start = max(0, len(tokens) - window) if window else 0
        recent = tokens[start:]
        count = len(recent) - ngram_size + 1
        if count <= 0:
            return logits
        # Row i is the prefix of the n-gram starting at i; compare it to the tail.
        prefixes = mx.as_strided(recent, (count, ngram_size - 1), (1, 1))
        matches = (prefixes == recent[count:]).all(axis=1)
        last = recent[ngram_size - 1 :]
        # Unmatched n-grams, and ids past the vocab, go to a spare slot.
        vocab = logits.shape[-1]
        target = mx.where(matches & (last < vocab), last, vocab)
        banned = mx.zeros((vocab + 1,), dtype=mx.bool_)
        banned[target] = True
        return mx.where(banned[:vocab], -mx.inf, logits)

    return no_repeat_ngram_processor


_FUSED_TOPK_SAMPLE_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.y;
    float temp = params[0];
    float top_p = params[1];
    float min_p = params[2];
    threadgroup float sv[64];
    threadgroup int si[64];
    for (int i = int(lane); i < K; i += 32) {
        sv[i] = float(vals[row * K + i]);
        si[i] = int(idx[row * K + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (K <= 32) {
        bool live = int(lane) < K;
        float lp = live ? sv[lane] : -INFINITY;
        int id = live ? si[lane] : 0;
        if (top_p > 0.0f && top_p < 1.0f) {
            float mass_above = 0.0f;
            for (int j = 0; j < K; ++j) {
                float o = simd_shuffle(lp, ushort(j));
                if (o > lp || (o == lp && j < int(lane)))
                    mass_above += exp(o);
            }
            if (!(mass_above < top_p))
                lp = -INFINITY;
        }
        if (min_p > 0.0f) {
            float floor_ = simd_max(lp) + log(min_p);
            if (lp < floor_)
                lp = -INFINITY;
        }
        float scaled = lp == -INFINITY ? -INFINITY : lp / temp;
        float sm = simd_max(scaled);
        float e = scaled == -INFINITY ? 0.0f : exp(scaled - sm);
        float total = simd_sum(e);
        float log_z = total > 0.0f ? (sm + log(total)) : sm;
        if (int(lane) < K)
            out_density[row * uint(K) + lane] = scaled == -INFINITY ? -INFINITY : (scaled - log_z);
        float cdf = total > 0.0f ? simd_prefix_inclusive_sum(e) / total : 0.0f;
        float u = uniforms[row];
        int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : K);
        int last = simd_max(e > 0.0f ? int(lane) : -1);
        int pick = first < K ? first : (last >= 0 ? last : 0);
        int chosen = simd_shuffle(id, ushort(pick));
        if (lane == 0)
            out[row] = chosen;
    } else {
        float lp0 = sv[lane];
        float lp1 = (int(lane) + 32 < K) ? sv[lane + 32] : -INFINITY;
        if (top_p > 0.0f && top_p < 1.0f) {
            float m0 = 0.0f, m1 = 0.0f;
            for (int j = 0; j < K; ++j) {
                float o = sv[j];
                float eo = exp(o);
                if (o > lp0 || (o == lp0 && j < int(lane)))
                    m0 += eo;
                if (int(lane) + 32 < K && (o > lp1 || (o == lp1 && j < int(lane) + 32)))
                    m1 += eo;
            }
            if (!(m0 < top_p))
                lp0 = -INFINITY;
            if (!(m1 < top_p))
                lp1 = -INFINITY;
        }
        if (min_p > 0.0f) {
            float mx = simd_max(max(lp0, lp1));
            float floor_ = mx + log(min_p);
            if (lp0 < floor_) lp0 = -INFINITY;
            if (lp1 < floor_) lp1 = -INFINITY;
        }
        float s0 = lp0 == -INFINITY ? -INFINITY : lp0 / temp;
        float s1 = lp1 == -INFINITY ? -INFINITY : lp1 / temp;
        float sm = simd_max(max(s0, s1));
        float e0 = s0 == -INFINITY ? 0.0f : exp(s0 - sm);
        float e1 = s1 == -INFINITY ? 0.0f : exp(s1 - sm);
        float sum0 = simd_sum(e0);
        float total = sum0 + simd_sum(e1);
        float log_z = total > 0.0f ? (sm + log(total)) : sm;
        out_density[row * uint(K) + lane] = s0 == -INFINITY ? -INFINITY : (s0 - log_z);
        if (int(lane) + 32 < K)
            out_density[row * uint(K) + lane + 32] = s1 == -INFINITY ? -INFINITY : (s1 - log_z);
        float u = uniforms[row] * total;
        if (u < sum0) {
            float cdf = simd_prefix_inclusive_sum(e0);
            int first = simd_min((e0 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e0 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0)
                out[row] = si[pick];
        } else {
            float cdf = sum0 + simd_prefix_inclusive_sum(e1);
            int first = simd_min((e1 > 0.0f && cdf > u) ? int(lane) : 32);
            int last = simd_max(e1 > 0.0f ? int(lane) : -1);
            int pick = first < 32 ? first : (last >= 0 ? last : 0);
            if (lane == 0)
                out[row] = si[pick + 32];
        }
    }
"""

_FUSED_TOPK_KERNEL = None


def _get_fused_topk_kernel():
    global _FUSED_TOPK_KERNEL
    if _FUSED_TOPK_KERNEL is None:
        _FUSED_TOPK_KERNEL = mx.fast.metal_kernel(
            name="omlx_fused_topk_sample",
            input_names=["vals", "idx", "params", "uniforms"],
            output_names=["out", "out_density"],
            source=_FUSED_TOPK_SAMPLE_SOURCE,
        )
    return _FUSED_TOPK_KERNEL


def _fused_topk(
    logprobs: mx.array, top_k: int, params: mx.array, uniforms: mx.array
) -> tuple[mx.array, mx.array]:
    idx = top_k_indices(logprobs, top_k).astype(mx.int32)
    vals = mx.take_along_axis(logprobs, idx, axis=-1)
    lead = vals.shape[:-1]
    rows = int(uniforms.size)
    out, density_k = _get_fused_topk_kernel()(
        inputs=[vals.reshape(rows, top_k), idx.reshape(rows, top_k), params, uniforms],
        template=[("K", top_k)],
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows,), (rows, top_k)],
        output_dtypes=[mx.uint32, mx.float32],
    )
    density = mx.full(logprobs.shape, -float("inf"), dtype=mx.float32)
    density = mx.put_along_axis(
        density, idx, density_k.reshape(*lead, top_k), axis=-1
    )
    return out.reshape(lead), density


def categorical_sampling(logits: mx.array, temp: float) -> mx.array:
    """Sample a token id from the categorical distribution defined by
    ``logits / temp``. RNG state is advanced through ``mx.random.categorical``."""
    return mx.random.categorical(logits * (1 / temp))


def make_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
    xtc_special_tokens: Optional[List[int]] = None,
) -> Callable[[mx.array], mx.array]:
    """Build a sampler callable matching ``mlx_lm.sample_utils.make_sampler``.

    Returns ``argmax`` when ``temp == 0``; otherwise composes optional
    top-p / min-p / xtc / top-k filters and finishes with categorical sampling.
    """
    if xtc_special_tokens is None:
        xtc_special_tokens = []
    if temp == 0:
        sampler = lambda x: mx.argmax(x, axis=-1)
    else:
        sampling_methods = []
        if 0 < top_p < 1.0 and top_k > 0 and min_p == 0.0 and xtc_probability <= 0.0:
            sampling_methods.append(lambda x: apply_top_p_top_k(x, top_p, top_k))
        else:
            if top_p > 0 and top_p < 1.0:
                sampling_methods.append(lambda x: apply_top_p(x, top_p))
            if min_p != 0.0:
                sampling_methods.append(
                    lambda x: apply_min_p(x, min_p, min_tokens_to_keep)
                )
            if xtc_probability > 0.0:
                sampling_methods.append(
                    lambda x: apply_xtc(
                        x, xtc_probability, xtc_threshold, xtc_special_tokens
                    )
                )
            if top_k > 0:
                sampling_methods.append(lambda x: apply_top_k(x, top_k))

        use_fused_topk = (
            0 < top_k <= 64
            and xtc_probability <= 0.0
            and min_tokens_to_keep == 1
        )
        fused_params = mx.array(
            [float(temp), float(top_p), float(min_p)], dtype=mx.float32
        )

        def sampler(logprobs: mx.array) -> mx.array:
            if use_fused_topk and top_k < logprobs.shape[-1]:
                rows = logprobs.size // logprobs.shape[-1]
                uniforms = mx.random.uniform(shape=(rows,))
                return _fused_topk(logprobs, top_k, fused_params, uniforms)[0]
            for method in sampling_methods:
                logprobs = method(logprobs)
            return categorical_sampling(logprobs, temp)

    if temp > 0 and xtc_probability == 0:
        _top_p_only = (0 < top_p < 1.0) and min_p == 0.0 and top_k == 0

        def sampling_logits(logprobs: mx.array):
            if use_fused_topk and top_k < logprobs.shape[-1]:
                rows = logprobs.size // logprobs.shape[-1]
                uniforms = mx.zeros((rows,), dtype=mx.float32)
                return _fused_topk(logprobs, top_k, fused_params, uniforms)[1]
            for method in sampling_methods:
                logprobs = method(logprobs)
            return logprobs * (1 / temp)

        def accept_lp(logprobs: mx.array):
            if _top_p_only:
                return apply_top_p_renorm(logprobs, top_p, temp)
            scaled = sampling_logits(logprobs).astype(mx.float32)
            return scaled - mx.logsumexp(scaled, axis=-1, keepdims=True)

        def sample_with_logprobs(logprobs: mx.array, *, rowwise: bool = False):
            # Draft sampling and its acceptance density share the same filters.
            if use_fused_topk and top_k < logprobs.shape[-1]:
                rows = logprobs.size // logprobs.shape[-1]
                if rowwise:
                    uniforms = mx.concatenate(
                        [mx.random.uniform(shape=(1,)) for _ in range(rows)]
                    )
                else:
                    uniforms = mx.random.uniform(shape=(rows,))
                return _fused_topk(logprobs, top_k, fused_params, uniforms)
            if _top_p_only:
                density = apply_top_p_renorm(logprobs, top_p, temp)
                if rowwise:
                    token = mx.concatenate(
                        [
                            mx.random.categorical(density[row : row + 1])
                            for row in range(density.shape[0])
                        ]
                    )
                else:
                    token = mx.random.categorical(density)
                return token, density
            scaled = sampling_logits(logprobs)
            if rowwise:
                token = mx.concatenate(
                    [
                        mx.random.categorical(scaled[row : row + 1])
                        for row in range(scaled.shape[0])
                    ]
                )
            else:
                token = mx.random.categorical(scaled)
            density = scaled.astype(mx.float32)
            density = density - mx.logsumexp(density, axis=-1, keepdims=True)
            return token, density

        sampler._mtp_sampling_logits = sampling_logits
        if use_fused_topk:
            sampler._mtp_sampling_density = sampling_logits
        sampler._mtp_accept_lp = accept_lp
        sampler.sample_with_logprobs = sample_with_logprobs
        if 0 < top_p < 1 or min_p > 0 or top_k > 0:
            sampler._mtp_batch_sampling_key = (
                temp,
                top_p,
                min_p,
                min_tokens_to_keep,
                top_k,
            )

    # Expose sampling params on the returned callable so downstream code
    # (e.g. MTP acceptance check) can rebuild the filtered distribution
    # without re-plumbing the params through the BatchGenerator contract.
    # Lambda functions accept attribute assignment in CPython.
    sampler.temp = temp
    sampler.top_p = top_p
    sampler.min_p = min_p
    sampler.top_k = top_k
    sampler.min_tokens_to_keep = min_tokens_to_keep
    sampler.xtc_probability = xtc_probability
    return sampler


# mlx-lm samples a decode batch in one call only when every row holds the same
# sampler object, so equal parameters reuse one. XTC flips one coin per call.
@functools.lru_cache(maxsize=256)
def _shared_sampler(
    temp: float, top_p: float, min_p: float, min_tokens_to_keep: int, top_k: int
) -> Callable[[mx.array], mx.array]:
    return make_sampler(
        temp=temp,
        top_p=top_p,
        min_p=min_p,
        min_tokens_to_keep=min_tokens_to_keep,
        top_k=top_k,
    )


def make_shared_sampler(
    temp: float = 0.0,
    top_p: float = 0.0,
    min_p: float = 0.0,
    min_tokens_to_keep: int = 1,
    top_k: int = 0,
    xtc_probability: float = 0.0,
    xtc_threshold: float = 0.0,
    xtc_special_tokens: Sequence[int] = (),
) -> Callable[[mx.array], mx.array]:
    """``make_sampler`` that hands equal parameters the same sampler object."""
    if xtc_probability > 0.0:
        return make_sampler(
            temp=temp,
            top_p=top_p,
            min_p=min_p,
            min_tokens_to_keep=min_tokens_to_keep,
            top_k=top_k,
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,
            xtc_special_tokens=list(xtc_special_tokens or ()),
        )
    return _shared_sampler(
        float(temp),
        float(top_p),
        float(min_p),
        int(min_tokens_to_keep),
        int(top_k or 0),
    )


def select_logprobs(
    logprobs: mx.array, token_id: int, top_n: int
) -> tuple[float, list[tuple[int, float]]]:
    """Return the logprob of ``token_id`` and the ``top_n`` most likely tokens.

    The row is read on the host: an MLX op here would wait behind the decode
    step BatchGenerator has already queued. The row is in the model dtype, so
    it is renormalized in float32.
    """
    if logprobs.dtype == mx.bfloat16:
        raw = np.frombuffer(memoryview(logprobs), dtype=np.uint16)
        values = (raw.astype(np.uint32) << 16).view(np.float32)
    else:
        values = np.asarray(memoryview(logprobs)).astype(np.float32)
    peak = values.max()
    values = values - (peak + np.log(np.exp(values - peak).sum()))
    chosen = float(values[token_id])
    top_n = min(top_n, values.size)
    if top_n <= 0:
        return chosen, []
    top_ids = np.argpartition(-values, top_n - 1)[:top_n]
    top_ids = top_ids[np.argsort(-values[top_ids], kind="stable")]
    # Tokens masked by a logits processor are not alternatives.
    top_ids = top_ids[np.isfinite(values[top_ids])]
    return chosen, [(int(i), float(values[i])) for i in top_ids]
