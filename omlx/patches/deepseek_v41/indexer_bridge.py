# SPDX-License-Identifier: MIT
"""Pillar 5: Live-Proven W0-P1v2 Metal 4.1 NAX Streaming Sparse Indexer Bridge.

Binds the canonical Metal 4.1 W0-P1v2 indexer architecture (PILLARS_LOCKED v3 Pillar 5)
into oMLX DeepSeek-V4.1-Flash inference AND provides direct verification hooks into the
native C++20/ObjC++ Metal 4.1 library (`libomlx_v41_p5_indexer.dylib` + `p5_indexer_w0p1v2.metal`).

Architecture summary (0.000000% deviation from v3 Pillar 5):
  1. Prefill Source Layers (L2, L8, L14, L20):
     - Exact 16.000 KiB `k_bf[64][128]` (2 TGs/core guaranteed on M5 Ultra G17D)
     - `K_STEP=32` `matmul2d<16, 32, 32>` (`mode::multiply_accumulate`, FP32 accumulators)
     - `S_K=15` (`960` TGs = `6.00` exact waves at `M=4096`), `tau` in lane registers
     - Pass 1 `Prof-K` `1/64` uniform-stratified hash-jittered sample -> exact `tau`
     - Pass 2 strict `k16 > tau` + split-private `gt_ring[S_K][cap]` + bounded ascending `eq_ring`
     - Pass 3 exact split radix merge + deterministic `(k16 desc, idx asc)` tie-fill + chronological sort
     - Exact `L20` `[M, 2048]` block-max output (`block_size=8`, `force_latest=0xFF80`, partial 8-key tail)
  2. Prefill Post-Candidate Layers (L24, L28, L32, L36):
     - Direct `[M, 2048]` `block_idx` (`544 B` coalesced bursts, ZERO `candidate_rows`, ZERO `BQ=16` union)
     - 512-thread 2-pass 256-bin register-cached `_index_select_rows_bf16_512`
  3. Decode (B=1..256, ctx=0..1M+):
     - `B=1`: `SK=320`, `8.50 KiB` per-SG union (`4` TGs/core), `K=32` NAX, `17`-`uint` coalesced bursts
       + `80`-TG deterministic tie-prefix radix merge + chronological sort
     - `B>=16`: `K=16` `12.50 KiB` Indep-KV (`S_K = max(1, 160 // B)`) OR Shared-KV `BQ=64`
  4. Exact Key Sanitization:
     - `bf16_ordered_exact`: `-0.0 -> 0x8000`, true `0xFFC0 -NaN` & `(bits & 0x7FFF) > 0x7F80 -> 0x007F`,
       `force_latest = 0xFF80`, unpadded `vis < K`, partial 8-key tail, per-req `s == 0` skip, `bf16_scores=True`.
"""

from __future__ import annotations

import ctypes
import subprocess
from functools import cache
from pathlib import Path
from typing import Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

# Canonical paths inside this repository
_REPO_ROOT = Path(__file__).resolve().parents[3]
_NATIVE_DIR = _REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
_SHADER_PATH = _NATIVE_DIR / "shaders" / "p5_indexer_w0p1v2.metal"
_DYLIB_PATH = _NATIVE_DIR / "indexer" / "libomlx_v41_p5_indexer.dylib"

# Locked W0-P1v2 scheduling constants (matching indexer_w0p1v2_dispatch.h & v41_metal41_abi.h)
P5_PREFILL_STRATA = 256
P5_PREFILL_P1_SPLITS = 16
P5_PREFILL_SK = 15
P5_PREFILL_GT_CAP = 2048
P5_PREFILL_EQ_CAP = 576
P5_PREFILL_BGT_CAP = 2048
P5_PREFILL_BEQ_CAP = 2112
P5_DECODE_B1_SK = 320
P5_DECODE_B1_MERGE_TGS = 80
P5_IDX_HEADS = 32
P5_IDX_HEAD_DIM = 128
P5_IDX_TOPK = 512
P5_CAND_TOPK_BLOCKS = 2048
P5_CAND_BLOCK_SIZE = 8
P5_CAND_SRC_LAYER = 20


# ============================================================================
# Shared MSL 4.1 Header & Exact Sanitization Helpers (Matches p5_indexer_w0p1v2.metal)
# ============================================================================
_P5_HEADER = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

inline float p5_relu_nan_safe(float x) {
    return (x < 0.0f) ? 0.0f : x;
}
inline float p5_e8m0(uchar s) {
    const uint u = (s == 0xFFu) ? 0x7FC00000u : ((s == 0u) ? 0x00400000u : (uint(s) << 23));
    return as_type<float>(u);
}
inline uint p5_load_u32_at(const device uchar* p, ulong byte_off, uint idx) {
    return ((const device uint*)(p + byte_off))[idx];
}
inline uint p5_load_u32_at(const constant uchar* p, ulong byte_off, uint idx) {
    return ((const constant uint*)(p + byte_off))[idx];
}
template <bool DEC_K32>
struct P5DecodeSgMem;

template <>
struct P5DecodeSgMem<true> {
    union {
        uint       raw[32 * 17];  // 2,176 B
        bfloat16_t bf32[32 * 32]; // 2,048 B
    } u;
};
static_assert(sizeof(P5DecodeSgMem<true>) == 2176u, "4x P5DecodeSgMem<true> MUST be exact 8,704 B (8.50 KiB)");

template <>
struct P5DecodeSgMem<false> {
    uint       raw[32 * 17];  // 2,176 B
    bfloat16_t bf16[32 * 16]; // 1,024 B
};
static_assert(sizeof(P5DecodeSgMem<false>) == 3200u, "4x P5DecodeSgMem<false> MUST be exact 12,800 B (12.50 KiB)");
inline float4 p5_fp4x4_scaled(ushort p2, float sc) {
    const uint p  = uint(p2);
    const uint lo = (p & 0x000Fu) | ((p & 0x00F0u) << 12);
    const uint hi = ((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4);
    const float2 f01 = float2(as_type<half2>(((lo & 0x00080008u) << 12) | ((lo & 0x00070007u) << 9)));
    const float2 f23 = float2(as_type<half2>(((hi & 0x00080008u) << 12) | ((hi & 0x00070007u) << 9)));
    return (float4(f01.x, f01.y, f23.x, f23.y) * 16384.0f) * sc;
}
inline ushort bf16_ordered_exact(bfloat16_t bf) {
    const ushort bits = as_type<ushort>(bf);
    if ((bits & 0x7FFFu) > 0x7F80u) return 0x007Fu;
    if ((bits & 0x7FFFu) == 0u)     return 0x8000u;
    return (bits & 0x8000u) ? ushort(~bits) : ushort(bits ^ 0x8000u);
}
inline void p5_tg_bitonic_sort_asc(threadgroup int* buf, uint N_pow2, uint tid, uint TPG) {
    for (uint k = 2u; k <= N_pow2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < N_pow2; i += TPG) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const int a = buf[i];
                    const int b = buf[ixj];
                    const bool asc = ((i & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        buf[i]   = b;
                        buf[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""

# ----------------------------------------------------------------------------
# 1. Prefill Pass 1 Sample (EXACT 16.000 KiB k_bf[64][128], K_STEP=32)
# ----------------------------------------------------------------------------
_P5_PREFILL_P1_SAMPLE_SRC = r"""
    constexpr int D = 128;
    constexpr int H = 32;
    const int S            = params[0];
    const int P            = params[1];
    const int before       = params[2];
    const int ratio        = params[3];
    const int n_strata     = params[4];
    const int n_splits     = params[5];
    const int force_latest = params[6];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int split_id = int(threadgroup_position_in_grid.x);
    const int tg_m     = int(threadgroup_position_in_grid.y) * 64;
    const int sm       = tg_m + int(sg >> 1) * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16.000 KiB -> 2 TGs/core!

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i)
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, max(0, S - 1));

    const int k_off = int(sg & 1) * 32;

    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int total_tiles      = max(1, (P + 63) / 64);
    const int strata_per_split = (n_strata + n_splits - 1) / n_splits;
    const int st_beg           = split_id * strata_per_split;
    const int st_end           = min(n_strata, st_beg + strata_per_split);
    const int stride           = max(1, total_tiles / max(1, n_strata));
    const int samp_len         = n_strata * 64;
    const int samp_blks        = n_strata * 8;

    for (int st = st_beg; st < st_end; ++st) {
        const uint h_val = (stride > 1)
            ? ((uint(st) * 2654435761u ^ uint(tg_m) * 40503u) % uint(stride))
            : 0u;
        const int tile = min(total_tiles - 1, st * stride + int(h_val));
        const int tg_n = tile * 64;

        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        if (key_global < P) {
            const device uchar* kp = keys + ulong(key_global) * 68ul;
            const float sc0 = p5_e8m0(kp[64 + half_d * 2 + 0]);
            const float sc1 = p5_e8m0(kp[64 + half_d * 2 + 1]);
            const device ushort* p2 = (const device ushort*)(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
            }
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g) {
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
            }
        } else {
            for (int g = 0; g < 16; ++g) *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm < S) {
            const int sn = tg_n + k_off;
            float acc[2][16];
            #pragma clang loop unroll(full)
            for (short a = 0; a < 2; ++a)
                for (short e = 0; e < 16; ++e) acc[a][e] = 0.0f;

            for (int h = 0; h < H; ++h) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * (H * D) + h * D + fn;
                const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * (H * D) + h * D + fn;
                const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * (H * D) + h * D + fn;
                const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * (H * D) + h * D + fn;
                #pragma clang loop unroll(full)
                for (short kk = 0; kk < D; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short k_off_d = kk + kh * 16;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_a0[kh * 8 + j]     = a00[k_off_d + j];
                            ct_a0[kh * 8 + 4 + j] = a01[k_off_d + j];
                            ct_a1[kh * 8 + j]     = a10[k_off_d + j];
                            ct_a1[kh * 8 + 4 + j] = a11[k_off_d + j];
                        }
                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn)
                            for (short i = 0; i < 2; ++i) {
                                const vec<bfloat16_t, 4> vb = *(const threadgroup vec<bfloat16_t, 4>*)(&k_bf[k_off + tn * 16 + fm + i * 8][fn + k_off_d]);
                                #pragma clang loop unroll(full)
                                for (short j = 0; j < 4; ++j)
                                    ct_b[kh * 16 + tn * 8 + i * 4 + j] = vb[j];
                            }
                    }
                    op.run(ct_a0, ct_b, c0);
                    op.run(ct_a1, ct_b, c1);
                }
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const float w0 = w[ulong(qrow[0][i]) * H + h];
                    const float w1 = w[ulong(qrow[1][i]) * H + h];
                    #pragma clang loop unroll(full)
                    for (short tn = 0; tn < 2; ++tn)
                        for (short j = 0; j < 4; ++j) {
                            const short e = tn * 8 + i * 4 + j;
                            acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                            acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                        }
                }
            }

            #pragma clang loop unroll(full)
            for (short tm = 0; tm < 2; ++tm)
                for (short i = 0; i < 2; ++i) {
                    const int s = sm + tm * 16 + fm + i * 8;
                    if (s >= S) continue;
                    const int q_pos = before + s;
                    const int vis_s = (q_pos >= 0 && ratio > 0) ? min(P, (q_pos + 1) / ratio) : 0;
                    const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                    device ushort* dst = samp_scores + ulong(s) * ulong(samp_len) + ulong(st * 64 + k_off);
                    device ushort* bdst = DO_BLOCKS
                        ? (samp_bmax + ulong(s) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3)))
                        : nullptr;
                    #pragma clang loop unroll(full)
                    for (short tn = 0; tn < 2; ++tn) {
                        ushort bmax4 = 0x007Fu;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const int loc_k = tn * 16 + fn + j;
                            const int p = sn + loc_k;
                            const ushort k16 = (p < vis_s) ? bf16_ordered_exact(bfloat16_t(acc[tm][tn * 8 + i * 4 + j])) : 0x007Fu;
                            dst[loc_k] = k16;
                            if (DO_BLOCKS) bmax4 = max(bmax4, k16);
                        }
                        if (DO_BLOCKS) {
                            const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                            if ((fn & 4) == 0) {
                                const int blk_loc = (tn * 16 + fn) >> 3;
                                const int blk_g   = (sn + tn * 16 + fn) >> 3;
                                const bool blk_valid = (blk_g <= latest_blk);
                                bdst[blk_loc] = (force_latest && blk_g == latest_blk) ? 0xFF80u : (blk_valid ? bmax8 : 0x007Fu);
                            }
                        }
                    }
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# ----------------------------------------------------------------------------
# 1B. Prefill Pass 1 Tau Extractor
# ----------------------------------------------------------------------------
_P5_PREFILL_P1_TAU_SRC = r"""
    const uint tid  = thread_index_in_threadgroup;
    const uint q_id = threadgroup_position_in_grid.x;
    const uint S    = uint(params[0]);
    const uint N    = uint(params[1]);
    const uint K_val = min(uint(params[2]), N);
    if (q_id >= S) return;
    if (N == 0u || K_val == 0u) {
        if (tid == 0u) tau_out[q_id] = 0x007Fu;
        return;
    }
    const device ushort* row = samp_scores + ulong(q_id) * ulong(N);
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[4];
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += 256u) atomic_fetch_add_explicit(&hist[uint(row[i]) >> 8], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, target_hi = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= K_val) { target_hi = uint(b); break; }
            acc += c;
        }
        sh[0] = target_hi; sh[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];
    const uint rem = K_val - sh[1];
    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += 256u) {
        const uint v = uint(row[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, target_lo = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + c >= rem) { target_lo = uint(b); break; }
            acc += c;
        }
        tau_out[q_id] = ushort((hi_bin << 8) | target_lo);
    }
"""

# ----------------------------------------------------------------------------
# 1C. Prefill Pass 2 Stream (EXACT 16.000 KiB k_bf[64][128], K_STEP=32, S_K=15)
#     Zero block-tracking VGPRs & zero runtime integer division on hot path!
# ----------------------------------------------------------------------------
_P5_PREFILL_P2_STREAM_NOBLOCKS_SRC = r"""
    constexpr int D = 128;
    constexpr int H = 32;
    const int S      = params[0];
    const int P      = params[1];
    const int before = params[2];
    const int ratio  = params[3];
    const int S_K    = params[4];
    const int gt_cap = params[5];
    const int eq_cap = params[6];
    const int K_val  = params[7];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int split_id = int(threadgroup_position_in_grid.x);
    const int q_blk    = int(threadgroup_position_in_grid.y);
    const int tg_m     = q_blk * 64;
    const int sm       = tg_m + int(sg >> 1) * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16.000 KiB -> 2 TGs/core!

    const int n_qblks = (S + 63) / 64;
    device atomic_uint* sp_gt_cnt = (device atomic_uint*)(gt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_eq_cnt = (device atomic_uint*)(eq_cnt + ulong(split_id) * ulong(S));
    if (tid < 64u) {
        const int gs = tg_m + int(tid);
        if (gs < S) {
            atomic_store_explicit(&sp_gt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_eq_cnt[gs], 0u, memory_order_relaxed);
        }
        if (tid == 0u) ovf_flag[split_id * n_qblks + q_blk] = 0u;
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    ushort tau_reg[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i) {
            const int sr = sm + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(sr, max(0, S - 1));
            tau_reg[tm][i] = (sr < S) ? tau_in[sr] : 0xFFFFu;
        }

    const int k_off = int(sg & 1) * 32;

    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int tg_s_last    = min(tg_m + 63, max(0, S - 1));
    const int s_last       = min(sm + 31, max(0, S - 1));
    const int total_tiles  = (P + 63) / 64;
    const int total_chunks = (total_tiles + 3) / 4;

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int chunk = split_id; chunk < total_chunks; chunk += S_K) {
        const int t0 = chunk * 4;
        const int t1 = min(total_tiles, t0 + 4);
        if ((t0 * 64 + 1) * ratio - 1 > before + tg_s_last) break;

        for (int tile = t0; tile < t1; ++tile) {
            const int tg_n = tile * 64;
            if ((tg_n + 1) * ratio - 1 > before + tg_s_last) break;

            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P) {
                const device uchar* kp = keys + ulong(key_global) * 68ul;
                const float sc0 = p5_e8m0(kp[64 + half_d * 2 + 0]);
                const float sc1 = p5_e8m0(kp[64 + half_d * 2 + 1]);
                const device ushort* p2 = (const device ushort*)(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
                }
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
                }
            } else {
                for (int g = 0; g < 16; ++g) *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + k_off;
            if (sm < S && sn < P && ((sn + 1) * ratio - 1 <= before + s_last)) {
                float acc[2][16];
                #pragma clang loop unroll(full)
                for (short a = 0; a < 2; ++a)
                    for (short e = 0; e < 16; ++e) acc[a][e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                    const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * (H * D) + h * D + fn;
                    #pragma clang loop unroll(full)
                    for (short kk = 0; kk < D; kk += 32) {
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const vec<bfloat16_t, 4> va00 = *(const device vec<bfloat16_t, 4>*)(a00 + kd);
                            const vec<bfloat16_t, 4> va01 = *(const device vec<bfloat16_t, 4>*)(a01 + kd);
                            const vec<bfloat16_t, 4> va10 = *(const device vec<bfloat16_t, 4>*)(a10 + kd);
                            const vec<bfloat16_t, 4> va11 = *(const device vec<bfloat16_t, 4>*)(a11 + kd);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_a0[kh * 8 + j]     = va00[j];
                                ct_a0[kh * 8 + 4 + j] = va01[j];
                                ct_a1[kh * 8 + j]     = va10[j];
                                ct_a1[kh * 8 + 4 + j] = va11[j];
                            }
                            #pragma clang loop unroll(full)
                            for (short tn = 0; tn < 2; ++tn)
                                for (short i = 0; i < 2; ++i) {
                                    const vec<bfloat16_t, 4> vb = *(const threadgroup vec<bfloat16_t, 4>*)(&k_bf[k_off + tn * 16 + fm + i * 8][fn + kd]);
                                    #pragma clang loop unroll(full)
                                    for (short j = 0; j < 4; ++j)
                                        ct_b[kh * 16 + tn * 8 + i * 4 + j] = vb[j];
                                }
                        }
                        op.run(ct_a0, ct_b, c0);
                        op.run(ct_a1, ct_b, c1);
                    }
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float w0 = w[ulong(qrow[0][i]) * H + h];
                        const float w1 = w[ulong(qrow[1][i]) * H + h];
                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn)
                            for (short j = 0; j < 4; ++j) {
                                const short e = tn * 8 + i * 4 + j;
                                acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                                acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                            }
                    }
                }

                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm) {
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const int s = sm + tm * 16 + fm + i * 8;
                        if (s >= S) continue;
                        const ushort tau = tau_reg[tm][i];
                        const bool need_eq = (atomic_load_explicit(&sp_eq_cnt[s], memory_order_relaxed) < uint(K_val));

                        ushort loc_gt_k[8];
                        int    loc_gt_i[8];
                        int    loc_eq_i[8];
                        uint n_gt = 0u, n_eq = 0u;

                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn) {
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                const int p = sn + tn * 16 + fn + j;
                                if (p < P && ((p + 1) * ratio - 1 <= before + s)) {
                                    const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[tm][tn * 8 + i * 4 + j]));
                                    if (k16 > tau) {
                                        loc_gt_k[n_gt] = k16;
                                        loc_gt_i[n_gt] = p;
                                        n_gt++;
                                    } else if (need_eq && k16 == tau && k16 > 0x007Fu) {
                                        loc_eq_i[n_eq++] = p;
                                    }
                                }
                            }
                        }

                        const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
                        const uint g_pair = n_gt + g_off1;
                        const uint g_off8 = simd_shuffle_xor(g_pair, 8u);
                        const uint g_tot  = g_pair + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(&sp_gt_cnt[s], g_tot, memory_order_relaxed);
                                if (int(g_base + g_tot) > gt_cap) ovf_flag[split_id * n_qblks + q_blk] = 1u;
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            const uint my_off = ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong row_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                            for (uint u = 0u; u < n_gt; ++u) {
                                const uint dst_slot = g_base + my_off + u;
                                if (int(dst_slot) < gt_cap) {
                                    gt_ring_k[row_base + dst_slot] = loc_gt_k[u];
                                    gt_ring_i[row_base + dst_slot] = loc_gt_i[u];
                                }
                            }
                        }

                        if (need_eq) {
                            const uint e_off1 = simd_shuffle_xor(n_eq, 1u);
                            const uint e_pair = n_eq + e_off1;
                            const uint e_off8 = simd_shuffle_xor(e_pair, 8u);
                            const uint e_tot  = e_pair + e_off8;
                            if (e_tot > 0u) {
                                uint e_base = 0u;
                                if (fn == 0) e_base = atomic_fetch_add_explicit(&sp_eq_cnt[s], e_tot, memory_order_relaxed);
                                e_base = simd_shuffle(e_base, (lane & ~9u));
                                const uint my_off = ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                                const ulong erow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                                for (uint u = 0u; u < n_eq; ++u) {
                                    const uint dst_slot = e_base + my_off + u;
                                    if (int(dst_slot) < eq_cap) eq_ring_i[erow_base + dst_slot] = loc_eq_i[u];
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_P5_PREFILL_P2_STREAM_BLOCKS_SRC = r"""
    constexpr int D = 128;
    constexpr int H = 32;
    const int S            = params[0];
    const int P            = params[1];
    const int before       = params[2];
    const int ratio        = params[3];
    const int S_K          = params[4];
    const int gt_cap       = params[5];
    const int eq_cap       = params[6];
    const int K_val        = params[7];
    const int K_blk        = params[8];
    const int bgt_cap      = params[9];
    const int beq_cap      = params[10];
    const int force_latest = params[11];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int split_id = int(threadgroup_position_in_grid.x);
    const int q_blk    = int(threadgroup_position_in_grid.y);
    const int tg_m     = q_blk * 64;
    const int sm       = tg_m + int(sg >> 1) * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16.000 KiB -> 2 TGs/core!

    const int n_qblks = (S + 63) / 64;
    device atomic_uint* sp_gt_cnt  = (device atomic_uint*)(gt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_eq_cnt  = (device atomic_uint*)(eq_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_bgt_cnt = (device atomic_uint*)(bgt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_beq_cnt = (device atomic_uint*)(beq_cnt + ulong(split_id) * ulong(S));

    if (tid < 64u) {
        const int gs = tg_m + int(tid);
        if (gs < S) {
            atomic_store_explicit(&sp_gt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_eq_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_bgt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_beq_cnt[gs], 0u, memory_order_relaxed);
        }
        if (tid == 0u) ovf_flag[split_id * n_qblks + q_blk] = 0u;
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    ushort tau_reg[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i) {
            const int sr = sm + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(sr, max(0, S - 1));
            tau_reg[tm][i] = (sr < S) ? tau_in[sr] : 0xFFFFu;
        }

    const int k_off = int(sg & 1) * 32;

    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int tg_s_last    = min(tg_m + 63, max(0, S - 1));
    const int s_last       = min(sm + 31, max(0, S - 1));
    const int total_tiles  = (P + 63) / 64;
    const int total_chunks = (total_tiles + 3) / 4;

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int chunk = split_id; chunk < total_chunks; chunk += S_K) {
        const int t0 = chunk * 4;
        const int t1 = min(total_tiles, t0 + 4);
        if ((t0 * 64 + 1) * ratio - 1 > before + tg_s_last) break;

        for (int tile = t0; tile < t1; ++tile) {
            const int tg_n = tile * 64;
            if ((tg_n + 1) * ratio - 1 > before + tg_s_last) break;

            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P) {
                const device uchar* kp = keys + ulong(key_global) * 68ul;
                const float sc0 = p5_e8m0(kp[64 + half_d * 2 + 0]);
                const float sc1 = p5_e8m0(kp[64 + half_d * 2 + 1]);
                const device ushort* p2 = (const device ushort*)(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
                }
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
                }
            } else {
                for (int g = 0; g < 16; ++g) *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + k_off;
            if (sm < S && sn < P && ((sn + 1) * ratio - 1 <= before + s_last)) {
                float acc[2][16];
                #pragma clang loop unroll(full)
                for (short a = 0; a < 2; ++a)
                    for (short e = 0; e < 16; ++e) acc[a][e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                    const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * (H * D) + h * D + fn;
                    #pragma clang loop unroll(full)
                    for (short kk = 0; kk < D; kk += 32) {
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            const vec<bfloat16_t, 4> va00 = *(const device vec<bfloat16_t, 4>*)(a00 + kd);
                            const vec<bfloat16_t, 4> va01 = *(const device vec<bfloat16_t, 4>*)(a01 + kd);
                            const vec<bfloat16_t, 4> va10 = *(const device vec<bfloat16_t, 4>*)(a10 + kd);
                            const vec<bfloat16_t, 4> va11 = *(const device vec<bfloat16_t, 4>*)(a11 + kd);
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_a0[kh * 8 + j]     = va00[j];
                                ct_a0[kh * 8 + 4 + j] = va01[j];
                                ct_a1[kh * 8 + j]     = va10[j];
                                ct_a1[kh * 8 + 4 + j] = va11[j];
                            }
                            #pragma clang loop unroll(full)
                            for (short tn = 0; tn < 2; ++tn)
                                for (short i = 0; i < 2; ++i) {
                                    const vec<bfloat16_t, 4> vb = *(const threadgroup vec<bfloat16_t, 4>*)(&k_bf[k_off + tn * 16 + fm + i * 8][fn + kd]);
                                    #pragma clang loop unroll(full)
                                    for (short j = 0; j < 4; ++j)
                                        ct_b[kh * 16 + tn * 8 + i * 4 + j] = vb[j];
                                }
                        }
                        op.run(ct_a0, ct_b, c0);
                        op.run(ct_a1, ct_b, c1);
                    }
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float w0 = w[ulong(qrow[0][i]) * H + h];
                        const float w1 = w[ulong(qrow[1][i]) * H + h];
                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn)
                            for (short j = 0; j < 4; ++j) {
                                const short e = tn * 8 + i * 4 + j;
                                acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                                acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                            }
                    }
                }

                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm) {
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const int s = sm + tm * 16 + fm + i * 8;
                        if (s >= S) continue;
                        const int vis_s = (ratio == 1) ? min(P, before + s + 1) : ((before + s >= 0) ? min(P, (before + s + 1) / ratio) : 0);
                        const ushort tau = tau_reg[tm][i];
                        const bool need_eq = (atomic_load_explicit(&sp_eq_cnt[s], memory_order_relaxed) < uint(K_val));

                        ushort loc_gt_k[8];
                        int    loc_gt_i[8];
                        int    loc_eq_i[8];
                        uint n_gt = 0u, n_eq = 0u;

                        const ushort tau_blk = tau_blk_in[s];
                        const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                        const bool need_beq = (atomic_load_explicit(&sp_beq_cnt[s], memory_order_relaxed) < uint(K_blk));
                        ushort loc_bgt_k[2];
                        int    loc_bgt_i[2];
                        int    loc_beq_i[2];
                        uint n_bgt = 0u, n_beq = 0u;

                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn) {
                            ushort bmax4 = 0x007Fu;
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                const int p = sn + tn * 16 + fn + j;
                                if (p < vis_s) {
                                    const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[tm][tn * 8 + i * 4 + j]));
                                    if (k16 > tau) {
                                        loc_gt_k[n_gt] = k16;
                                        loc_gt_i[n_gt] = p;
                                        n_gt++;
                                    } else if (need_eq && k16 == tau && k16 > 0x007Fu) {
                                        loc_eq_i[n_eq++] = p;
                                    }
                                    bmax4 = max(bmax4, k16);
                                }
                            }
                            ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                            if ((fn & 4) == 0) {
                                const int blk = (sn + tn * 16 + fn) >> 3;
                                if (blk <= latest_blk) {
                                    if (force_latest && blk == latest_blk) bmax8 = 0xFF80u;
                                    if (bmax8 > tau_blk) {
                                        loc_bgt_k[n_bgt] = bmax8;
                                        loc_bgt_i[n_bgt] = blk;
                                        n_bgt++;
                                    } else if (need_beq && bmax8 == tau_blk && bmax8 > 0x007Fu) {
                                        loc_beq_i[n_beq++] = blk;
                                    }
                                }
                            }
                        }

                        const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
                        const uint g_pair = n_gt + g_off1;
                        const uint g_off8 = simd_shuffle_xor(g_pair, 8u);
                        const uint g_tot  = g_pair + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(&sp_gt_cnt[s], g_tot, memory_order_relaxed);
                                if (int(g_base + g_tot) > gt_cap) ovf_flag[split_id * n_qblks + q_blk] = 1u;
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            const uint my_off = ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong row_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                            for (uint u = 0u; u < n_gt; ++u) {
                                const uint dst_slot = g_base + my_off + u;
                                if (int(dst_slot) < gt_cap) {
                                    gt_ring_k[row_base + dst_slot] = loc_gt_k[u];
                                    gt_ring_i[row_base + dst_slot] = loc_gt_i[u];
                                }
                            }
                        }

                        if (need_eq) {
                            const uint e_off1 = simd_shuffle_xor(n_eq, 1u);
                            const uint e_pair = n_eq + e_off1;
                            const uint e_off8 = simd_shuffle_xor(e_pair, 8u);
                            const uint e_tot  = e_pair + e_off8;
                            if (e_tot > 0u) {
                                uint e_base = 0u;
                                if (fn == 0) e_base = atomic_fetch_add_explicit(&sp_eq_cnt[s], e_tot, memory_order_relaxed);
                                e_base = simd_shuffle(e_base, (lane & ~9u));
                                const uint my_off = ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                                const ulong erow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                                for (uint u = 0u; u < n_eq; ++u) {
                                    const uint dst_slot = e_base + my_off + u;
                                    if (int(dst_slot) < eq_cap) eq_ring_i[erow_base + dst_slot] = loc_eq_i[u];
                                }
                            }
                        }

                        const uint bg_off1 = simd_shuffle_xor(n_bgt, 1u);
                        const uint bg_pair = n_bgt + bg_off1;
                        const uint bg_off8 = simd_shuffle_xor(bg_pair, 8u);
                        const uint bg_tot  = bg_pair + bg_off8;
                        if (bg_tot > 0u) {
                            uint bg_base = 0u;
                            if (fn == 0) {
                                bg_base = atomic_fetch_add_explicit(&sp_bgt_cnt[s], bg_tot, memory_order_relaxed);
                                if (int(bg_base + bg_tot) > bgt_cap) ovf_flag[split_id * n_qblks + q_blk] = 1u;
                            }
                            bg_base = simd_shuffle(bg_base, (lane & ~9u));
                            const uint my_off = ((lane & 1u) ? bg_off1 : 0u) + ((lane & 8u) ? bg_off8 : 0u);
                            const ulong brow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(bgt_cap);
                            for (uint u = 0u; u < n_bgt; ++u) {
                                const uint dst_slot = bg_base + my_off + u;
                                if (int(dst_slot) < bgt_cap) {
                                    bgt_ring_k[brow_base + dst_slot] = loc_bgt_k[u];
                                    bgt_ring_i[brow_base + dst_slot] = loc_bgt_i[u];
                                }
                            }
                        }
                        if (need_beq) {
                            const uint be_off1 = simd_shuffle_xor(n_beq, 1u);
                            const uint be_pair = n_beq + be_off1;
                            const uint be_off8 = simd_shuffle_xor(be_pair, 8u);
                            const uint be_tot  = be_pair + be_off8;
                            if (be_tot > 0u) {
                                uint be_base = 0u;
                                if (fn == 0) be_base = atomic_fetch_add_explicit(&sp_beq_cnt[s], be_tot, memory_order_relaxed);
                                be_base = simd_shuffle(be_base, (lane & ~9u));
                                const uint my_off = ((lane & 1u) ? be_off1 : 0u) + ((lane & 8u) ? be_off8 : 0u);
                                const ulong berow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(beq_cap);
                                for (uint u = 0u; u < n_beq; ++u) {
                                    const uint dst_slot = be_base + my_off + u;
                                    if (int(dst_slot) < beq_cap) beq_ring_i[berow_base + dst_slot] = loc_beq_i[u];
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

# ----------------------------------------------------------------------------
# 1D. Prefill Pass 3 Merge + Chronological Sort
# ----------------------------------------------------------------------------
_P5_PREFILL_P3_MERGE_SRC = r"""
    const uint tid      = thread_index_in_threadgroup;
    const uint q_id     = threadgroup_position_in_grid.x;
    const uint S        = uint(params[0]);
    const uint S_K      = uint(params[1]);
    const uint gt_cap   = uint(params[2]);
    const uint eq_cap   = uint(params[3]);
    const uint K_val    = uint(params[4]);
    const uint sort_out = uint(params[5]);
    if (q_id >= S || S_K == 0u || S_K > 256u || K_val == 0u || K_val > 2048u) return;

    threadgroup uint sp_g[256];
    threadgroup uint sp_g_off[257];
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[6];
    threadgroup int  out_tg[2048];
    threadgroup int  tie_buf[2048];

    if (tid < S_K) sp_g[tid] = min(gt_cap, gt_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < S_K; ++s) { sp_g_off[s] = acc; acc += sp_g[s]; }
        sp_g_off[S_K] = acc;
        sh[4] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_gt = sh[4];

    for (uint i = tid; i < K_val; i += 256u) out_tg[i] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong gt_qbase = ulong(q_id) * ulong(S_K) * ulong(gt_cap);
    const ulong eq_qbase = ulong(q_id) * ulong(S_K) * ulong(eq_cap);

    if (total_gt >= K_val) {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) atomic_fetch_add_explicit(&hist[uint(rk[i]) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, target_hi = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= K_val) { target_hi = uint(b); break; }
                acc += c;
            }
            sh[0] = target_hi; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hi_bin = sh[0];
        const uint rem_hi = K_val - sh[1];

        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint v = uint(rk[i]);
                if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, target_lo = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem_hi) { target_lo = uint(b); break; }
                acc += c;
            }
            sh[2] = (hi_bin << 8) | target_lo;
            sh[3] = sh[1] + acc;
            atomic_store_explicit(&hist[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint thresh = sh[2];
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (K_val - sh[3]);

        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
            const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) {
                const uint v = uint(rk[i]);
                if (v > thresh) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) out_tg[pos] = ri[i];
                } else if (v == thresh && max_ties > 0u) {
                    const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                    if (tp < 2048u) tie_buf[tp] = ri[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint n_ties_total = atomic_load_explicit(&hist[1], memory_order_relaxed);
        const uint n_gt_written = atomic_load_explicit(&hist[0], memory_order_relaxed);
        if (max_ties > 0u) {
            if (n_ties_total <= 2048u) {
                if (tid == 0u) {
                    uint cur = n_gt_written;
                    for (uint pick = 0u; pick < max_ties && cur < K_val && pick < n_ties_total; ++pick) {
                        uint best = pick;
                        for (uint j = pick + 1u; j < n_ties_total; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                        const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                        out_tg[cur++] = tie_buf[pick];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // Full 32-bit 3-pass 256-bin ascending index radix select (>> 24, >> 16, >> 8; tail <= 256 in tie_buf[2048])!
                if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) atomic_fetch_add_explicit(&hist[(uint(ri[i]) >> 24) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, t3 = 255u;
                    for (uint b = 0u; b < 256u; ++b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= max_ties) { t3 = b; break; }
                        acc += c;
                    }
                    sh[0] = t3; sh[1] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint b3 = sh[0];
                const uint rem2 = max_ties - sh[1];
                if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v = uint(ri[i]);
                            if ((v >> 24) == b3) atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, t2 = 255u;
                    for (uint b = 0u; b < 256u; ++b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= rem2) { t2 = b; break; }
                        acc += c;
                    }
                    sh[0] = (b3 << 8) | t2; sh[1] = sh[1] + acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint hi16 = sh[0];
                const uint rem1 = max_ties - sh[1];
                if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v = uint(ri[i]);
                            if ((v >> 16) == hi16) atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    uint acc = 0u, t1 = 255u;
                    for (uint b = 0u; b < 256u; ++b) {
                        const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= rem1) { t1 = b; break; }
                        acc += c;
                    }
                    sh[2] = (hi16 << 8) | t1;
                    sh[3] = sh[1] + acc;
                    atomic_store_explicit(&hist[0], n_gt_written, memory_order_relaxed);
                    atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint idx_hi24 = sh[2];
                const uint need_exact = max_ties - sh[3];
                for (uint s = 0u; s < S_K; ++s) {
                    const uint n = sp_g[s];
                    const device ushort* rk = gt_ring_k + gt_qbase + ulong(s) * ulong(gt_cap);
                    const device int*    ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
                    for (uint i = tid; i < n; i += 256u) {
                        if (uint(rk[i]) == thresh) {
                            const uint v = uint(ri[i]);
                            const uint hi24 = v >> 8;
                            if (hi24 < idx_hi24) {
                                const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                                if (pos < K_val) out_tg[pos] = int(v);
                            } else if (hi24 == idx_hi24) {
                                const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                                if (tp < 2048u) tie_buf[tp] = int(v);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint nt = min(2048u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                    uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                    for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                        uint best = pick;
                        for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                        const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                        out_tg[cur++] = tie_buf[pick];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const uint base_o = sp_g_off[s];
            const device int* ri = gt_ring_i + gt_qbase + ulong(s) * ulong(gt_cap);
            for (uint i = tid; i < n; i += 256u) out_tg[base_o + i] = ri[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint need_ties = K_val - total_gt;
        if (tid < S_K) sp_g[tid] = min(eq_cap, eq_cnt[ulong(tid) * ulong(S) + ulong(q_id)]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < S_K; ++s) {
            const uint n = sp_g[s];
            const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
            for (uint i = tid; i < n; i += 256u) atomic_fetch_add_explicit(&hist[(uint(ei[i]) >> 24) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u, t3 = 256u;
            for (uint b = 0u; b < 256u; ++b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= need_ties) { t3 = b; break; }
                acc += c;
            }
            sh[0] = t3; sh[1] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b3 = sh[0];
        if (b3 == 256u) {
            if (tid == 0u) atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                    if (pos < K_val) out_tg[pos] = ei[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint rem2 = need_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if ((v >> 24) == b3) atomic_fetch_add_explicit(&hist[(v >> 16) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t2 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem2) { t2 = b; break; }
                    acc += c;
                }
                sh[0] = (b3 << 8) | t2; sh[1] = sh[1] + acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint hi16 = sh[0];
            const uint rem1 = need_ties - sh[1];
            if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    if ((v >> 16) == hi16) atomic_fetch_add_explicit(&hist[(v >> 8) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u, t1 = 255u;
                for (uint b = 0u; b < 256u; ++b) {
                    const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (acc + c >= rem1) { t1 = b; break; }
                    acc += c;
                }
                sh[2] = (hi16 << 8) | t1;
                sh[3] = sh[1] + acc;
                atomic_store_explicit(&hist[0], total_gt, memory_order_relaxed);
                atomic_store_explicit(&hist[1], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint idx_hi24 = sh[2];
            const uint need_exact = need_ties - sh[3];
            for (uint s = 0u; s < S_K; ++s) {
                const uint n = sp_g[s];
                const device int* ei = eq_ring_i + eq_qbase + ulong(s) * ulong(eq_cap);
                for (uint i = tid; i < n; i += 256u) {
                    const uint v = uint(ei[i]);
                    const uint hi24 = v >> 8;
                    if (hi24 < idx_hi24) {
                        const uint pos = atomic_fetch_add_explicit(&hist[0], 1u, memory_order_relaxed);
                        if (pos < K_val) out_tg[pos] = int(v);
                    } else if (hi24 == idx_hi24) {
                        const uint tp = atomic_fetch_add_explicit(&hist[1], 1u, memory_order_relaxed);
                        if (tp < 2048u) tie_buf[tp] = int(v);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint nt = min(2048u, atomic_load_explicit(&hist[1], memory_order_relaxed));
                uint cur = atomic_load_explicit(&hist[0], memory_order_relaxed);
                for (uint pick = 0u; pick < need_exact && cur < K_val && pick < nt; ++pick) {
                    uint best = pick;
                    for (uint j = pick + 1u; j < nt; ++j) if (tie_buf[j] < tie_buf[best]) best = j;
                    const int tmp = tie_buf[pick]; tie_buf[pick] = tie_buf[best]; tie_buf[best] = tmp;
                    out_tg[cur++] = tie_buf[pick];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (sort_out != 0u) {
        uint pow2 = 1u;
        while (pow2 < K_val) pow2 <<= 1;
        for (uint i = K_val + tid; i < pow2; i += 256u) out_tg[i] = 0x7FFFFFFF;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p5_tg_bitonic_sort_asc(out_tg, pow2, tid, 256u);
    }

    device int* out_row = out_idx + ulong(q_id) * ulong(K_val);
    for (uint i = tid; i < K_val; i += 256u) out_row[i] = out_tg[i];
"""

# ----------------------------------------------------------------------------
# 2A. Post-Candidate Direct [S, n_blks] block_idx Scorer (544 B bursts, ZERO candidate_rows!)
# ----------------------------------------------------------------------------
_P5_POSTCAND_SCORE_SRC = r"""
    const uint tid  = thread_index_in_threadgroup;
    const uint lane = tid & 31u;
    const uint sg   = tid >> 5;
    const int s     = int(threadgroup_position_in_grid.y);
    const int S      = params[0];
    const int P      = params[1];
    const int n_blks = params[2];
    const int ratio  = params[3];
    if (s >= S || n_blks <= 0) return;

    constexpr int BLKS_PER_SG_STEP = 4;
    const int loops_per_tg = (S <= 4) ? 1 : 4;
    const int tg_blk_base = int(threadgroup_position_in_grid.x) * (4 * BLKS_PER_SG_STEP * loops_per_tg);
    if (tg_blk_base >= n_blks) return;

    const int q_pos = starts[s];
    const int vis_s = (q_pos >= 0 && ratio > 0) ? min(P, (q_pos + 1) / ratio) : 0;
    auto row_blks = block_idx + ulong(s) * ulong(n_blks);
    device ushort*    sc_out   = scores_u16 + ulong(s) * ulong(n_blks * 8);

    if (vis_s <= 0) {
        const int k_beg = tg_blk_base * 8;
        const int k_end = min(n_blks * 8, k_beg + 4 * BLKS_PER_SG_STEP * loops_per_tg * 8);
        for (int k = k_beg + int(tid); k < k_end; k += 128) sc_out[k] = 0x007Fu;
        return;
    }

    threadgroup union {
        uint       raw[32 * 17];
        bfloat16_t bf32[32 * 32];
    } sg_mem[4]; // 8.50 KiB -> 4 TGs/core!

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    auto qs = q + ulong(s) * ulong(32 * 128);
    auto ws = w + ulong(s) * 32ul;
    const float w0  = ws[fm];
    const float w8  = ws[fm + 8];
    const float w16 = ws[fm + 16];
    const float w24 = ws[fm + 24];

    auto qa00 = qs + fm * 128 + fn;
    auto qa01 = qs + (fm + 8) * 128 + fn;
    auto qa10 = qs + (16 + fm) * 128 + fn;
    auto qa11 = qs + (24 + fm) * 128 + fn;

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    threadgroup uint*       my_raw = sg_mem[sg].raw;
    threadgroup bfloat16_t* my_bf  = sg_mem[sg].bf32;
    const threadgroup bfloat16_t* kb00 = &my_bf[(0  + fm) * 32 + fn];
    const threadgroup bfloat16_t* kb01 = &my_bf[(8  + fm) * 32 + fn];
    const threadgroup bfloat16_t* kb10 = &my_bf[(16 + fm) * 32 + fn];
    const threadgroup bfloat16_t* kb11 = &my_bf[(24 + fm) * 32 + fn];

    for (int lp = 0; lp < loops_per_tg; ++lp) {
        const int blk_tile_base = tg_blk_base + (lp * 4 + int(sg)) * BLKS_PER_SG_STEP;
        if (blk_tile_base >= n_blks) break;

        int blk_ids[4];
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (int bi = 0; bi < 4; ++bi) {
            const int b_slot = blk_tile_base + bi;
            const int blk = (b_slot < n_blks) ? row_blks[b_slot] : -1;
            blk_ids[bi] = blk;
            threadgroup uint* dst_blk = my_raw + bi * 136; // 544 B burst
            if (blk >= 0 && blk * 8 < vis_s) {
                any_valid = true;
                const int base_key = blk * 8;
                if (base_key + 8 <= vis_s) {
                    const ulong boff = ulong(base_key) * 68ul;
                    dst_blk[0  + lane] = p5_load_u32_at(keys, boff, 0u  + lane);
                    dst_blk[32 + lane] = p5_load_u32_at(keys, boff, 32u + lane);
                    dst_blk[64 + lane] = p5_load_u32_at(keys, boff, 64u + lane);
                    dst_blk[96 + lane] = p5_load_u32_at(keys, boff, 96u + lane);
                    if (lane < 8u) dst_blk[128 + lane] = p5_load_u32_at(keys, boff, 128u + lane);
                } else {
                    for (int r = 0; r < 8; ++r) {
                        if (lane < 17u) {
                            dst_blk[r * 17 + lane] = (base_key + r < vis_s)
                                ? p5_load_u32_at(keys, ulong(base_key + r) * 68ul, lane)
                                : 0u;
                        }
                    }
                }
            } else {
                dst_blk[0  + lane] = 0u;
                dst_blk[32 + lane] = 0u;
                dst_blk[64 + lane] = 0u;
                dst_blk[96 + lane] = 0u;
                if (lane < 8u) dst_blk[128 + lane] = 0u;
            }
        }

        if (!any_valid) {
            if (fm == 0) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn)
                    for (short j = 0; j < 4; ++j) {
                        const int out_k = blk_tile_base * 8 + int(tn) * 16 + int(fn) + int(j);
                        if (out_k < n_blks * 8) sc_out[out_k] = 0x007Fu;
                    }
            }
            continue;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint sb_u = my_raw[lane * 17u + 16u];
        const float sc_k[4] = {
            p5_e8m0(uchar(sb_u & 0xFFu)),
            p5_e8m0(uchar((sb_u >> 8) & 0xFFu)),
            p5_e8m0(uchar((sb_u >> 16) & 0xFFu)),
            p5_e8m0(uchar((sb_u >> 24) & 0xFFu))
        };
        uint rk[16];
        #pragma clang loop unroll(full)
        for (int u = 0; u < 16; ++u) rk[u] = my_raw[lane * 17u + uint(u)];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }

        #pragma clang loop unroll(full)
        for (int step = 0; step < 4; ++step) {
            const int kk   = step * 32;
            const float sc = sc_k[step];
            #pragma clang loop unroll(full)
            for (int g = 0; g < 4; ++g) {
                const uint w32 = rk[step * 4 + g];
                *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8)]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc));
                *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8 + 4)]) =
                    vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short kh = 0; kh < 2; ++kh) {
                const short kd = kk + kh * 16;
                const short ko = kh * 16;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_a0[kh * 8 + j]      = qa00[kd + j];
                    ct_a0[kh * 8 + 4 + j]  = qa01[kd + j];
                    ct_a1[kh * 8 + j]      = qa10[kd + j];
                    ct_a1[kh * 8 + 4 + j]  = qa11[kd + j];
                    ct_b[kh * 16 + 0  + j] = kb00[ko + j];
                    ct_b[kh * 16 + 4  + j] = kb01[ko + j];
                    ct_b[kh * 16 + 8  + j] = kb10[ko + j];
                    ct_b[kh * 16 + 12 + j] = kb11[ko + j];
                }
            }
            op.run(ct_a0, ct_b, c0);
            op.run(ct_a1, ct_b, c1);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        float sum_k[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e0 = tn * 8 + 0 * 4 + j;
                const short e1 = tn * 8 + 1 * 4 + j;
                float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                float acc_v = a0 + a1;
                acc_v += simd_shuffle_xor(acc_v, 2u);
                acc_v += simd_shuffle_xor(acc_v, 4u);
                acc_v += simd_shuffle_xor(acc_v, 16u);
                sum_k[tn][j] = acc_v;
            }

        if (fm == 0) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) {
                    const int loc_k = int(tn) * 16 + int(fn) + int(j);
                    const int out_k = blk_tile_base * 8 + loc_k;
                    if (out_k < n_blks * 8) {
                        const int blk = blk_ids[loc_k >> 3];
                        const int pos = blk * 8 + (loc_k & 7);
                        const bool valid = (blk >= 0) && (pos < vis_s);
                        sc_out[out_k] = valid ? bf16_ordered_exact(bfloat16_t(sum_k[tn][j])) : 0x007Fu;
                    }
                }
        }
    }
"""

# ----------------------------------------------------------------------------
# 2B. _index_select_rows_bf16_512 (Direct from block_idx, ZERO candidate_rows!)
# ----------------------------------------------------------------------------
_P5_SELECT_BF16_512_SRC = r"""
    constexpr uint TPG  = 512u;
    constexpr uint BINS = 256u;
    const uint tid  = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint row  = threadgroup_position_in_grid.x;
    const uint S      = uint(params[0]);
    const uint n_blks = uint(params[1]);
    const uint K      = uint(params[2]);
    if (row >= S) return;

    const uint n = n_blks * 8u;
    const uint k = min(K, n);
    device int* out = out_idx + ulong(row) * ulong(K);
    if (k == 0u) {
        for (uint i = tid; i < K; i += TPG) out[i] = -1;
        return;
    }

    auto s        = scores_u16 + ulong(row) * ulong(n);
    auto row_blks = block_idx  + ulong(row) * ulong(n_blks);

    threadgroup atomic_uint hist[BINS];
    threadgroup uint part[16];
    threadgroup uint found_bin, found_above;
    constexpr ushort kinf16 = 0x007Fu;

    const uint first = uint((ulong(n) * tid) / TPG);
    const uint last  = uint((ulong(n) * (tid + 1u)) / TPG);
    const uint cnt   = last - first;

    ushort reg_keys[32];
    for (uint j = 0u; j < cnt; ++j) reg_keys[j] = s[first + j];

    uint prefix = 0u, above = 0u;
    #pragma clang loop unroll(full)
    for (uint p = 0u; p < 2u; ++p) {
        const uint shift = (p == 0u) ? 8u : 0u;
        if (tid < BINS) atomic_store_explicit(hist + tid, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < cnt; ++j) {
            const uint key = uint(reg_keys[j]);
            if (p == 0u || (key >> 8) == prefix)
                atomic_fetch_add_explicit(hist + ((key >> shift) & 255u), 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint bin_id = 0u, local = 0u, incl = 0u;
        if (tid < BINS) {
            bin_id = 255u - tid;
            local  = atomic_load_explicit(hist + bin_id, memory_order_relaxed);
            incl   = simd_prefix_inclusive_sum(local);
            if (lane == 31u) part[sg] = incl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BINS) {
            uint before = incl - local;
            for (uint q = 0u; q < sg; ++q) before += part[q];
            const uint want = k - above;
            if (before < want && before + local >= want) {
                found_bin   = bin_id;
                found_above = before;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8) | found_bin;
        above += found_above;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ushort thresh = ushort(prefix);
    const uint ties = (thresh == kinf16) ? 0u : (k - above);
    const uint lead = (K - k) + ((thresh == kinf16) ? (k - above) : 0u);
    uint ng = 0u, ne = 0u;
    for (uint j = 0u; j < cnt; ++j) {
        ng += (reg_keys[j] > thresh);
        ne += (reg_keys[j] == thresh);
    }
    const uint ig = simd_prefix_inclusive_sum(ng);
    const uint ie = simd_prefix_inclusive_sum(ne);
    threadgroup uint pg[16], pe[16];
    if (lane == 31u) { pg[sg] = ig; pe[sg] = ie; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gb = ig - ng, eb = ie - ne;
    for (uint q = 0u; q < sg; ++q) { gb += pg[q]; eb += pe[q]; }

    for (uint i = tid; i < lead; i += TPG) out[i] = -1;
    uint o = lead + gb + min(eb, ties);
    uint r = eb;
    for (uint j = 0u; j < cnt; ++j) {
        const ushort key = reg_keys[j];
        const bool take = (key > thresh) || (key == thresh && r < ties);
        r += (key == thresh);
        if (take) {
            const uint pos = first + j;
            out[o++] = row_blks[pos >> 3] * 8 + int(pos & 7u);
        }
    }
"""

# ----------------------------------------------------------------------------
# 3A. Decode Coalesced NAX Scorer (B=1: 8.50 KiB K=32 4 TGs/core; B>=16: 12.50 KiB K=16)
# ----------------------------------------------------------------------------
_P5_DECODE_NAX_SRC = r"""
    const uint tid      = thread_index_in_threadgroup;
    const uint lane     = tid & 31u;
    const uint sg       = tid >> 5;
    const uint split_id = threadgroup_position_in_grid.x;
    const uint b        = threadgroup_position_in_grid.y;
    const uint S_K      = threadgroups_per_grid.x;
    const int P_stride     = params[0];
    const int force_latest = params[1];
    const int shared_kv    = params[2];
    const int visible      = vis_per_req[b];

    if (visible <= 0) {
        if (FUSE_HIST) {
            const ulong sh_off = (ulong(b) * ulong(S_K) + ulong(split_id)) * 256ul;
            for (uint i = tid; i < 256u; i += 128u) {
                split_hist[sh_off + i] = 0u;
                if (DO_BLOCKS) split_bhist[sh_off + i] = 0u;
            }
        }
        return;
    }

    threadgroup union {
        P5DecodeSgMem<DEC_K32> sg_mem[4];
        atomic_uint            hist[8][256];
    } tg;
    static_assert(sizeof(tg) == (DEC_K32 ? 8704u : 12800u), "DEC_K32 TG MUST be exact 8,704 B (8.50 KiB)");

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    auto qb_in = q + ulong(b) * (32ul * 128ul);
    auto wb    = w + ulong(b) * 32ul;
    const float w0  = wb[fm];
    const float w8  = wb[fm + 8];
    const float w16 = wb[fm + 16];
    const float w24 = wb[fm + 24];

    auto qa00 = qb_in + fm * 128 + fn;
    auto qa01 = qb_in + (fm + 8) * 128 + fn;
    auto qa10 = qb_in + (16 + fm) * 128 + fn;
    auto qa11 = qb_in + (24 + fm) * 128 + fn;

    constexpr int DK = DEC_K32 ? 32 : 16;
    constexpr auto desc = matmul2d_descriptor(
        16, 32, DK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int n_tiles         = (visible + 31) / 32;
    const int tiles_per_split = (n_tiles + int(S_K) - 1) / int(S_K);
    const int t_beg           = int(split_id) * tiles_per_split;
    const int t_end           = min(n_tiles, t_beg + tiles_per_split);
    const int latest_blk      = (visible - 1) >> 3;
    const int bmax_stride     = (P_stride + 7) >> 3;

    auto req_keys = (shared_kv == 0) ? (keys + ulong(b) * ulong(P_stride) * 68ul) : keys;
    device ushort* sc_out = scores_u16 + ulong(b) * ulong(P_stride);
    device ushort* bm_out = DO_BLOCKS ? (bmax_u16 + ulong(b) * ulong(bmax_stride)) : nullptr;

    threadgroup uint*       my_raw = nullptr;
    threadgroup bfloat16_t* my_bf  = nullptr;
    if constexpr (DEC_K32) {
        my_raw = tg.sg_mem[sg].u.raw;
        my_bf  = tg.sg_mem[sg].u.bf32;
    } else {
        my_raw = tg.sg_mem[sg].raw;
        my_bf  = tg.sg_mem[sg].bf16;
    }
    const threadgroup bfloat16_t* kb00 = &my_bf[(0  + fm) * DK + fn];
    const threadgroup bfloat16_t* kb01 = &my_bf[(8  + fm) * DK + fn];
    const threadgroup bfloat16_t* kb10 = &my_bf[(16 + fm) * DK + fn];
    const threadgroup bfloat16_t* kb11 = &my_bf[(24 + fm) * DK + fn];

    for (int tile = t_beg + int(sg); tile < t_end; tile += 4) {
        const int pos_base = tile * 32;

        if (pos_base + 32 <= visible) {
            const ulong boff = ulong(pos_base) * 68ul;
            #pragma clang loop unroll(full)
            for (uint wi = 0u; wi < 17u; ++wi) my_raw[wi * 32u + lane] = p5_load_u32_at(req_keys, boff, wi * 32u + lane);
        } else {
            for (int r = 0; r < 32; ++r) {
                const int rr = pos_base + r;
                if (lane < 17u) my_raw[r * 17 + lane] = (rr < visible) ? p5_load_u32_at(req_keys, ulong(rr) * 68ul, lane) : 0u;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint sb_u = my_raw[lane * 17u + 16u];
        const float sc_k[4] = {
            p5_e8m0(uchar(sb_u & 0xFFu)),
            p5_e8m0(uchar((sb_u >> 8) & 0xFFu)),
            p5_e8m0(uchar((sb_u >> 16) & 0xFFu)),
            p5_e8m0(uchar((sb_u >> 24) & 0xFFu))
        };

        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }

        if (DEC_K32) {
            uint rk[16];
            #pragma clang loop unroll(full)
            for (int u = 0; u < 16; ++u) rk[u] = my_raw[lane * 17u + uint(u)];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (int step = 0; step < 4; ++step) {
                const int kk   = step * 32;
                const float sc = sc_k[step];
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    const uint w32 = rk[step * 4 + g];
                    *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8)]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 & 0xFFFFu), sc));
                    *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 32u + uint(g * 8 + 4)]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(ushort(w32 >> 16), sc));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const short ko = kh * 16;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        ct_a0[kh * 8 + j]      = qa00[kd + j];
                        ct_a0[kh * 8 + 4 + j]  = qa01[kd + j];
                        ct_a1[kh * 8 + j]      = qa10[kd + j];
                        ct_a1[kh * 8 + 4 + j]  = qa11[kd + j];
                        ct_b[kh * 16 + 0  + j] = kb00[ko + j];
                        ct_b[kh * 16 + 4  + j] = kb01[ko + j];
                        ct_b[kh * 16 + 8  + j] = kb10[ko + j];
                        ct_b[kh * 16 + 12 + j] = kb11[ko + j];
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            const threadgroup ushort* my_p2 = (const threadgroup ushort*)(&my_raw[lane * 17u]);
            #pragma clang loop unroll(full)
            for (int step = 0; step < 8; ++step) {
                const int kk     = step * 16;
                const float sc   = sc_k[step >> 1];
                const int p2_off = step * 4;
                #pragma clang loop unroll(full)
                for (int g = 0; g < 4; ++g) {
                    *(threadgroup vec<bfloat16_t, 4>*)(&my_bf[lane * 16u + uint(g * 4)]) =
                        vec<bfloat16_t, 4>(p5_fp4x4_scaled(my_p2[p2_off + g], sc));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    ct_a0[j]     = qa00[kk + j];
                    ct_a0[4 + j] = qa01[kk + j];
                    ct_a1[j]     = qa10[kk + j];
                    ct_a1[4 + j] = qa11[kk + j];
                    ct_b[0  + j] = kb00[j];
                    ct_b[4  + j] = kb01[j];
                    ct_b[8  + j] = kb10[j];
                    ct_b[12 + j] = kb11[j];
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float sum_k[2][4];
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e0 = tn * 8 + 0 * 4 + j;
                const short e1 = tn * 8 + 1 * 4 + j;
                float a0 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e0]))) * w0))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e0]))) * w16));
                float a1 = float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e1]))) * w8))
                         + float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e1]))) * w24));
                float acc_v = a0 + a1;
                acc_v += simd_shuffle_xor(acc_v, 2u);
                acc_v += simd_shuffle_xor(acc_v, 4u);
                acc_v += simd_shuffle_xor(acc_v, 16u);
                sum_k[tn][j] = acc_v;
            }

        if (fm == 0) {
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                ushort bmax4 = 0x007Fu;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const int pos = pos_base + int(tn) * 16 + int(fn) + int(j);
                    const bfloat16_t bf = (pos < visible) ? bfloat16_t(sum_k[tn][j]) : bfloat16_t(-INFINITY);
                    const ushort k16 = bf16_ordered_exact(bf);
                    if (pos < visible) sc_out[pos] = k16;
                    if (DO_BLOCKS) bmax4 = max(bmax4, k16);
                }
                if (DO_BLOCKS) {
                    const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                    if ((fn & 4) == 0) {
                        const int blk = (pos_base + int(tn) * 16 + int(fn)) >> 3;
                        if (blk <= latest_blk) {
                            bm_out[blk] = (force_latest && blk == latest_blk) ? 0xFF80u : bmax8;
                        }
                    }
                }
            }
        }
    }

    if (FUSE_HIST) {
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint i = tid; i < 2048u; i += 128u) atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shard  = tid & 7u;
        const int p_beg   = min(visible, t_beg * 32);
        const int p_end   = min(visible, t_end * 32);
        const int p_vec_e = p_beg + ((p_end - p_beg) & ~3);
        for (int p = p_beg + int(tid) * 4; p < p_vec_e; p += 512) {
            const ushort4 v = *(const device ushort4*)(sc_out + p);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.x) >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.y) >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.z) >> 8], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[shard][uint(v.w) >> 8], 1u, memory_order_relaxed);
        }
        for (int p = p_vec_e + int(tid); p < p_end; p += 128) {
            atomic_fetch_add_explicit(&tg.hist[shard][uint(sc_out[p]) >> 8], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong sh_off = (ulong(b) * ulong(S_K) + ulong(split_id)) * 256ul;
        for (uint i = tid; i < 256u; i += 128u) {
            uint sum_h = 0u;
            #pragma clang loop unroll(full)
            for (uint si = 0u; si < 8u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
            split_hist[sh_off + i] = sum_h;
        }

        if (DO_BLOCKS) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 2048u; i += 128u) atomic_store_explicit(&tg.hist[i >> 8][i & 255u], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int n_vis_blks = (visible + 7) >> 3;
            const int b_beg = min(n_vis_blks, t_beg * 4);
            const int b_end = min(n_vis_blks, t_end * 4);
            const int b_vec_e = b_beg + ((b_end - b_beg) & ~3);
            for (int blk = b_beg + int(tid) * 4; blk < b_vec_e; blk += 512) {
                const ushort4 bv = *(const device ushort4*)(bm_out + blk);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.x) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.y) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.z) >> 8], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bv.w) >> 8], 1u, memory_order_relaxed);
            }
            for (int blk = b_vec_e + int(tid); blk < b_end; blk += 128) {
                atomic_fetch_add_explicit(&tg.hist[shard][uint(bm_out[blk]) >> 8], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < 256u; i += 128u) {
                uint sum_h = 0u;
                #pragma clang loop unroll(full)
                for (uint si = 0u; si < 8u; ++si) sum_h += atomic_load_explicit(&tg.hist[si][i], memory_order_relaxed);
                split_bhist[sh_off + i] = sum_h;
            }
        }
    }
"""

# ----------------------------------------------------------------------------
# 3B/3C/3D. Decode Multi-TG Deterministic Tie-Prefix Radix Merge + Chronological Sort
# ----------------------------------------------------------------------------
_P5_DECODE_M1_SRC = r"""
    const uint tid   = thread_index_in_threadgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint n_tgs = threadgroups_per_grid.x;
    const uint b     = threadgroup_position_in_grid.y;
    const uint stride   = uint(params[0]);
    const uint S_K      = uint(params[1]);
    const uint K_val    = uint(params[2]);
    const uint is_block = uint(params[3]);

    const int vis_raw = vis_per_req[b];
    const uint N = (vis_raw <= 0) ? 0u : (is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint k_eff = min(K_val, N);
    if (k_eff == 0u) {
        if (tid < 256u) lo_hists[(ulong(b) * ulong(n_tgs) + ulong(tg_id)) * 256ul + tid] = 0u;
        if (tg_id == 0u && tid == 0u) {
            meta_out[b * 4u + 0u] = 0u;
            meta_out[b * 4u + 1u] = 0u;
            meta_out[b * 4u + 2u] = 0u;
            meta_out[b * 4u + 3u] = 0u;
        }
        return;
    }

    auto sc_in = scores_u16 + ulong(b) * ulong(stride);
    auto sh_in = split_hist + ulong(b) * ulong(S_K) * 256ul;

    threadgroup atomic_uint hist[256];
    threadgroup uint sh[4];

    if (tid < 256u) {
        uint s_tot = 0u;
        for (uint s = 0u; s < S_K; ++s) s_tot += sh_in[s * 256u + tid];
        atomic_store_explicit(&hist[tid], s_tot, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u, t_hi = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc + c >= k_eff) { t_hi = uint(bin); break; }
            acc += c;
        }
        sh[0] = t_hi; sh[1] = acc;
        if (tg_id == 0u) {
            meta_out[b * 4u + 0u] = t_hi;
            meta_out[b * 4u + 1u] = acc;
            meta_out[b * 4u + 2u] = 0u;
            meta_out[b * 4u + 3u] = k_eff;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hi_bin = sh[0];

    if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk = (N + n_tgs - 1u) / n_tgs;
    const uint c0    = min(N, tg_id * chunk);
    const uint c1    = min(N, c0 + chunk);
    for (uint i = c0 + tid; i < c1; i += 256u) {
        const uint v = uint(sc_in[i]);
        if ((v >> 8) == hi_bin) atomic_fetch_add_explicit(&hist[v & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        lo_hists[(ulong(b) * ulong(n_tgs) + ulong(tg_id)) * 256ul + tid] =
            atomic_load_explicit(&hist[tid], memory_order_relaxed);
    }
"""

_P5_DECODE_M2_SRC = r"""
    const uint tid   = thread_index_in_threadgroup;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint n_tgs = threadgroups_per_grid.x;
    const uint b     = threadgroup_position_in_grid.y;
    const uint stride   = uint(params[0]);
    const uint K_val    = uint(params[2]);
    const uint is_block = uint(params[3]);

    const int vis_raw = vis_per_req[b];
    const uint N = (vis_raw <= 0) ? 0u : (is_block ? uint((vis_raw + 7) >> 3) : uint(vis_raw));
    const uint k_eff = min(K_val, N);
    if (k_eff == 0u) return;

    auto sc_in = scores_u16 + ulong(b) * ulong(stride);
    auto lh_in = lo_hists   + ulong(b) * ulong(n_tgs) * 256ul;
    device int* out_row = out_idx + ulong(b) * ulong(K_val);
    device atomic_uint* g_out_cur = (device atomic_uint*)(cur_out + b * 2u + 0u);

    threadgroup uint lo_tot[256];
    threadgroup uint sh[6];
    if (tid < 256u) {
        uint s = 0u;
        for (uint t = 0u; t < n_tgs; ++t) s += lh_in[t * 256u + tid];
        lo_tot[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint hi_bin   = meta_in[b * 4u + 0u];
        const uint above_hi = meta_in[b * 4u + 1u];
        const uint rem      = k_eff - above_hi;
        uint acc = 0u, t_lo = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const uint c = lo_tot[bin];
            if (acc + c >= rem) { t_lo = uint(bin); break; }
            acc += c;
        }
        const uint thresh = (hi_bin << 8) | t_lo;
        const uint max_ties = (thresh == 0x007Fu) ? 0u : (k_eff - (above_hi + acc));
        uint tie_prefix = 0u;
        for (uint t = 0u; t < tg_id; ++t) tie_prefix += lh_in[t * 256u + t_lo];
        const uint my_ties   = lh_in[tg_id * 256u + t_lo];
        const uint take_ties = (tie_prefix < max_ties) ? min(my_ties, max_ties - tie_prefix) : 0u;
        sh[0] = thresh;
        sh[1] = take_ties;
        sh[2] = my_ties;
        sh[3] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint thresh    = sh[0];
    const uint take_ties = sh[1];
    const uint my_ties   = sh[2];

    const uint chunk = (N + n_tgs - 1u) / n_tgs;
    const uint c0    = min(N, tg_id * chunk);
    const uint c1    = min(N, c0 + chunk);

    if (take_ties == 0u || take_ties == my_ties) {
        for (uint i = c0 + tid; i < c1; i += 256u) {
            const uint v = uint(sc_in[i]);
            if (v > thresh || (take_ties > 0u && v == thresh)) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(i);
            }
        }
    } else {
        threadgroup uint sg_cnt[8];
        const uint lane = tid & 31u;
        const uint sg   = tid >> 5;
        for (uint base = c0; base < c1; base += 256u) {
            const uint idx = base + tid;
            const uint v   = (idx < c1) ? uint(sc_in[idx]) : 0u;
            if (idx < c1 && v > thresh) {
                const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                if (pos < K_val) out_row[pos] = int(idx);
            }
            const uint is_eq = (idx < c1 && v == thresh) ? 1u : 0u;
            const uint lp    = simd_prefix_exclusive_sum(is_eq);
            if (lane == 31u) sg_cnt[sg] = lp + is_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint run = sh[3];
                for (uint s = 0u; s < 8u; ++s) {
                    const uint c = sg_cnt[s];
                    sg_cnt[s] = run;
                    run += c;
                }
                sh[3] = run;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (is_eq != 0u) {
                const uint rank = sg_cnt[sg] + lp;
                if (rank < take_ties) {
                    const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                    if (pos < K_val) out_row[pos] = int(idx);
                }
            }
            if (sh[3] >= take_ties) {
                for (uint i = base + 256u + tid; i < c1; i += 256u) {
                    if (uint(sc_in[i]) > thresh) {
                        const uint pos = atomic_fetch_add_explicit(g_out_cur, 1u, memory_order_relaxed);
                        if (pos < K_val) out_row[pos] = int(i);
                    }
                }
                break;
            }
            // DEV-09: Prevent WAR race on sg_cnt[] / sh[3] across loop iterations!
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_P5_SORT_CHRON_SRC = r"""
    const uint tid   = thread_index_in_threadgroup;
    const uint b     = threadgroup_position_in_grid.x;
    const uint K_val = uint(params[0]);
    const uint cur   = min(K_val, cur_in[b * 2u + 0u]);
    auto in_row = raw_idx + ulong(b) * ulong(K_val);
    device int* out_row      = out_idx + ulong(b) * ulong(K_val);

    threadgroup int buf[2048];
    uint pow2 = 1u;
    while (pow2 < K_val) pow2 <<= 1;

    for (uint i = tid; i < K_val; i += 256u) buf[i] = (i < cur) ? in_row[i] : -1;
    for (uint i = K_val + tid; i < pow2; i += 256u) buf[i] = 0x7FFFFFFF;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p5_tg_bitonic_sort_asc(buf, pow2, tid, 256u);
    for (uint i = tid; i < K_val; i += 256u) out_row[i] = buf[i];
"""


@cache
def _k_p1_sample():
    return mx.fast.metal_kernel(
        name="v41_p5_prefill_p1_sample",
        input_names=["q", "keys", "w", "params"],
        output_names=["samp_scores", "samp_bmax"],
        source=_P5_PREFILL_P1_SAMPLE_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_p1_tau():
    return mx.fast.metal_kernel(
        name="v41_p5_prefill_p1_tau",
        input_names=["samp_scores", "params"],
        output_names=["tau_out"],
        source=_P5_PREFILL_P1_TAU_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_p2_stream_noblocks():
    return mx.fast.metal_kernel(
        name="v41_p5_prefill_p2_stream_noblocks",
        input_names=["q", "keys", "w", "tau_in", "params"],
        output_names=["gt_ring_k", "gt_ring_i", "eq_ring_i", "gt_cnt", "eq_cnt", "ovf_flag"],
        source=_P5_PREFILL_P2_STREAM_NOBLOCKS_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_p2_stream_blocks():
    return mx.fast.metal_kernel(
        name="v41_p5_prefill_p2_stream_blocks",
        input_names=["q", "keys", "w", "tau_in", "tau_blk_in", "params"],
        output_names=[
            "gt_ring_k", "gt_ring_i", "eq_ring_i", "gt_cnt", "eq_cnt", "ovf_flag",
            "bgt_ring_k", "bgt_ring_i", "beq_ring_i", "bgt_cnt", "beq_cnt",
        ],
        source=_P5_PREFILL_P2_STREAM_BLOCKS_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_p3_merge():
    return mx.fast.metal_kernel(
        name="v41_p5_prefill_p3_merge",
        input_names=["gt_ring_k", "gt_ring_i", "eq_ring_i", "gt_cnt", "eq_cnt", "params"],
        output_names=["out_idx"],
        source=_P5_PREFILL_P3_MERGE_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_postcand_score():
    return mx.fast.metal_kernel(
        name="v41_p5_postcand_score_direct_nax",
        input_names=["q", "keys", "w", "block_idx", "starts", "params"],
        output_names=["scores_u16"],
        source=_P5_POSTCAND_SCORE_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_select_bf16_512():
    return mx.fast.metal_kernel(
        name="v41_p5_index_select_rows_bf16_512",
        input_names=["scores_u16", "block_idx", "params"],
        output_names=["out_idx"],
        source=_P5_SELECT_BF16_512_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_decode_nax():
    return mx.fast.metal_kernel(
        name="v41_p5_decode_coalesced_nax",
        input_names=["q", "keys", "w", "vis_per_req", "params"],
        output_names=["scores_u16", "bmax_u16", "split_hist", "split_bhist"],
        source=_P5_DECODE_NAX_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_decode_m1():
    return mx.fast.metal_kernel(
        name="v41_p5_decode_multitg_m1",
        input_names=["scores_u16", "split_hist", "vis_per_req", "params"],
        output_names=["lo_hists", "meta_out"],
        source=_P5_DECODE_M1_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_decode_m2():
    return mx.fast.metal_kernel(
        name="v41_p5_decode_multitg_m2",
        input_names=["scores_u16", "lo_hists", "meta_in", "vis_per_req", "params"],
        output_names=["out_idx", "cur_out"],
        source=_P5_DECODE_M2_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_sort_chron():
    return mx.fast.metal_kernel(
        name="v41_p5_sort_chronological",
        input_names=["raw_idx", "cur_in", "params"],
        output_names=["out_idx"],
        source=_P5_SORT_CHRON_SRC,
        header=_P5_HEADER,
    )


_P5_SH_P1_BQ32_SRC = r"""
    constexpr int D = 128;
    constexpr int H = 32;
    const int S            = params[0];
    const int P            = params[1];
    const int before       = params[2];
    const int ratio        = params[3];
    const int n_strata     = params[4];
    const int n_splits     = params[5];
    const int force_latest = params[6];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int split_id = int(threadgroup_position_in_grid.x);
    const int tg_m     = int(threadgroup_position_in_grid.y) * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16.000 KiB -> 2 TGs/core!

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i)
            qrow[tm][i] = min(tg_m + tm * 16 + fm + i * 8, max(0, S - 1));

    const int k_off = int(sg) * 16;
    const threadgroup bfloat16_t* kbase[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i)
        kbase[i] = &k_bf[k_off + fm + i * 8][fn];

    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int total_tiles      = max(1, (P + 63) / 64);
    const int strata_per_split = (n_strata + n_splits - 1) / n_splits;
    const int st_beg           = split_id * strata_per_split;
    const int st_end           = min(n_strata, st_beg + strata_per_split);
    const int stride           = max(1, total_tiles / max(1, n_strata));
    const int samp_len         = n_strata * 64;
    const int samp_blks        = n_strata * 8;

    for (int st = st_beg; st < st_end; ++st) {
        const uint h_val = (stride > 1)
            ? ((uint(st) * 2654435761u ^ uint(tg_m) * 40503u) % uint(stride))
            : 0u;
        const int tile = min(total_tiles - 1, st * stride + int(h_val));
        const int tg_n = tile * 64;

        const int key_local  = int(tid >> 1);
        const int half_d     = int(tid & 1);
        const int key_global = tg_n + key_local;
        if (key_global < P) {
            const device uchar* kp = keys + ulong(key_global) * 68ul;
            const float sc0 = p5_e8m0(kp[64 + half_d * 2 + 0]);
            const float sc1 = p5_e8m0(kp[64 + half_d * 2 + 1]);
            const device ushort* p2 = (const device ushort*)(kp + half_d * 32);
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
            #pragma clang loop unroll(full)
            for (int g = 0; g < 8; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
        } else {
            for (int g = 0; g < 16; ++g)
                *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tg_m < S) {
            const int sn = tg_n + k_off;
            float acc[2][8];
            #pragma clang loop unroll(full)
            for (short a = 0; a < 2; ++a)
                for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

            for (int h = 0; h < H; ++h) {
                #pragma clang loop unroll(full)
                for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * (H * D) + h * D + fn;
                const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * (H * D) + h * D + fn;
                const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * (H * D) + h * D + fn;
                const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * (H * D) + h * D + fn;
                #pragma clang loop unroll(full)
                for (short kk = 0; kk < D; kk += 32) {
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const short kd = kk + kh * 16;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            ct_a0[kh * 8 + j]     = a00[kd + j];
                            ct_a0[kh * 8 + 4 + j] = a01[kd + j];
                            ct_a1[kh * 8 + j]     = a10[kd + j];
                            ct_a1[kh * 8 + 4 + j] = a11[kd + j];
                            ct_b[kh * 8 + j]      = kbase[0][kd + j];
                            ct_b[kh * 8 + 4 + j]  = kbase[1][kd + j];
                        }
                    }
                    op.run(ct_a0, ct_b, c0);
                    op.run(ct_a1, ct_b, c1);
                }
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const float w0 = w[ulong(qrow[0][i]) * H + h];
                    const float w1 = w[ulong(qrow[1][i]) * H + h];
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const short e = i * 4 + j;
                        acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                        acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (short tm = 0; tm < 2; ++tm)
                for (short i = 0; i < 2; ++i) {
                    const int s = tg_m + tm * 16 + fm + i * 8;
                    if (s >= S) continue;
                    const int q_pos = before + s;
                    const int vis_s = (q_pos >= 0 && ratio > 0) ? min(P, (q_pos + 1) / ratio) : 0;
                    const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                    device ushort* dst = samp_scores + ulong(s) * ulong(samp_len) + ulong(st * 64 + k_off);
                    device ushort* bdst = DO_BLOCKS
                        ? (samp_bmax + ulong(s) * ulong(samp_blks) + ulong(st * 8 + (k_off >> 3)))
                        : nullptr;
                    ushort bmax4 = 0x007Fu;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const int loc_k = fn + j;
                        const int p = sn + loc_k;
                        const ushort k16 = (p < vis_s) ? bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j])) : 0x007Fu;
                        dst[loc_k] = k16;
                        if (DO_BLOCKS) bmax4 = max(bmax4, k16);
                    }
                    if (DO_BLOCKS) {
                        const ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                        if ((fn & 4) == 0) {
                            const int blk_loc = fn >> 3;
                            const int blk_g   = (sn + fn) >> 3;
                            const bool blk_valid = (blk_g <= latest_blk);
                            bdst[blk_loc] = (force_latest && blk_g == latest_blk) ? 0xFF80u : (blk_valid ? bmax8 : 0x007Fu);
                        }
                    }
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_P5_SH_P2_BQ32_NOBLOCKS_SRC = r"""
    constexpr int D = 128;
    constexpr int H = 32;
    const int S      = params[0];
    const int P      = params[1];
    const int before = params[2];
    const int ratio  = params[3];
    const int S_K    = params[4];
    const int gt_cap = params[5];
    const int eq_cap = params[6];
    const int K_val  = params[7];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int split_id = int(threadgroup_position_in_grid.x);
    const int q_blk    = int(threadgroup_position_in_grid.y);
    const int tg_m     = q_blk * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128]; // EXACT 16.000 KiB -> 2 TGs/core!

    const int n_qblks = (S + 31) / 32;
    device atomic_uint* sp_gt_cnt = (device atomic_uint*)(gt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_eq_cnt = (device atomic_uint*)(eq_cnt + ulong(split_id) * ulong(S));
    if (tid < 32u) {
        const int gs = tg_m + int(tid);
        if (gs < S) {
            atomic_store_explicit(&sp_gt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_eq_cnt[gs], 0u, memory_order_relaxed);
        }
        if (tid == 0u) ovf_flag[split_id * n_qblks + q_blk] = 0u;
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    ushort tau_reg[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i) {
            const int sr = tg_m + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(sr, max(0, S - 1));
            tau_reg[tm][i] = (sr < S) ? tau_in[sr] : 0xFFFFu;
        }

    const int k_off = int(sg) * 16;
    const threadgroup bfloat16_t* kbase[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i)
        kbase[i] = &k_bf[k_off + fm + i * 8][fn];

    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int total_tiles  = (P + 63) / 64;
    const int total_chunks = (total_tiles + 3) / 4;

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int chunk = split_id; chunk < total_chunks; chunk += S_K) {
        const int t0 = chunk * 4;
        const int t1 = min(total_tiles, t0 + 4);
        for (int tile = t0; tile < t1; ++tile) {
            const int tg_n = tile * 64;
            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P) {
                const device uchar* kp = keys + ulong(key_global) * 68ul;
                const float sc0 = p5_e8m0(kp[64 + half_d * 2 + 0]);
                const float sc1 = p5_e8m0(kp[64 + half_d * 2 + 1]);
                const device ushort* p2 = (const device ushort*)(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
            } else {
                for (int g = 0; g < 16; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + k_off;
            if (tg_m < S && sn < P) {
                float acc[2][8];
                #pragma clang loop unroll(full)
                for (short a = 0; a < 2; ++a)
                    for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                    const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * (H * D) + h * D + fn;
                    #pragma clang loop unroll(full)
                    for (short kk = 0; kk < D; kk += 32) {
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_a0[kh * 8 + j]     = a00[kd + j];
                                ct_a0[kh * 8 + 4 + j] = a01[kd + j];
                                ct_a1[kh * 8 + j]     = a10[kd + j];
                                ct_a1[kh * 8 + 4 + j] = a11[kd + j];
                                ct_b[kh * 8 + j]      = kbase[0][kd + j];
                                ct_b[kh * 8 + 4 + j]  = kbase[1][kd + j];
                            }
                        }
                        op.run(ct_a0, ct_b, c0);
                        op.run(ct_a1, ct_b, c1);
                    }
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float w0 = w[ulong(qrow[0][i]) * H + h];
                        const float w1 = w[ulong(qrow[1][i]) * H + h];
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const short e = i * 4 + j;
                            acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                            acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                        }
                    }
                }

                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm)
                    for (short i = 0; i < 2; ++i) {
                        const int s = tg_m + tm * 16 + fm + i * 8;
                        if (s >= S) continue;
                        const ushort tau = tau_reg[tm][i];
                        const bool need_eq = (atomic_load_explicit(&sp_eq_cnt[s], memory_order_relaxed) < uint(K_val));
                        ushort loc_gt_k[4]; int loc_gt_i[4]; int loc_eq_i[4];
                        uint n_gt = 0u, n_eq = 0u;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const int p = sn + fn + j;
                            if (p < P && ((p + 1) * ratio - 1 <= before + s)) {
                                const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j]));
                                if (k16 > tau) { loc_gt_k[n_gt] = k16; loc_gt_i[n_gt] = p; n_gt++; }
                                else if (need_eq && k16 == tau && k16 > 0x007Fu) { loc_eq_i[n_eq++] = p; }
                            }
                        }
                        const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
                        const uint g_pair = n_gt + g_off1;
                        const uint g_off8 = simd_shuffle_xor(g_pair, 8u);
                        const uint g_tot  = g_pair + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(&sp_gt_cnt[s], g_tot, memory_order_relaxed);
                                if (int(g_base + g_tot) > gt_cap) ovf_flag[split_id * n_qblks + q_blk] = 1u;
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            const uint my_off = ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong row_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                            for (uint u = 0u; u < n_gt; ++u) {
                                const uint dst_slot = g_base + my_off + u;
                                if (int(dst_slot) < gt_cap) {
                                    gt_ring_k[row_base + dst_slot] = loc_gt_k[u];
                                    gt_ring_i[row_base + dst_slot] = loc_gt_i[u];
                                }
                            }
                        }
                        if (need_eq) {
                            const uint e_off1 = simd_shuffle_xor(n_eq, 1u);
                            const uint e_pair = n_eq + e_off1;
                            const uint e_off8 = simd_shuffle_xor(e_pair, 8u);
                            const uint e_tot  = e_pair + e_off8;
                            if (e_tot > 0u) {
                                uint e_base = 0u;
                                if (fn == 0) e_base = atomic_fetch_add_explicit(&sp_eq_cnt[s], e_tot, memory_order_relaxed);
                                e_base = simd_shuffle(e_base, (lane & ~9u));
                                const uint my_off = ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                                const ulong erow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                                for (uint u = 0u; u < n_eq; ++u) {
                                    const uint dst_slot = e_base + my_off + u;
                                    if (int(dst_slot) < eq_cap) eq_ring_i[erow_base + dst_slot] = loc_eq_i[u];
                                }
                            }
                        }
                    }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

_P5_SH_P2_BQ32_BLOCKS_SRC = r"""
    constexpr int D = 128;
    constexpr int H = 32;
    const int S            = params[0];
    const int P            = params[1];
    const int before       = params[2];
    const int ratio        = params[3];
    const int S_K          = params[4];
    const int gt_cap       = params[5];
    const int eq_cap       = params[6];
    const int K_val        = params[7];
    const int K_blk        = params[8];
    const int bgt_cap      = params[9];
    const int beq_cap      = params[10];
    const int force_latest = params[11];

    const uint tid  = thread_index_in_threadgroup;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const int split_id = int(threadgroup_position_in_grid.x);
    const int q_blk    = int(threadgroup_position_in_grid.y);
    const int tg_m     = q_blk * 32;

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup bfloat16_t k_bf[64][128];

    const int n_qblks = (S + 31) / 32;
    device atomic_uint* sp_gt_cnt  = (device atomic_uint*)(gt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_eq_cnt  = (device atomic_uint*)(eq_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_bgt_cnt = (device atomic_uint*)(bgt_cnt + ulong(split_id) * ulong(S));
    device atomic_uint* sp_beq_cnt = (device atomic_uint*)(beq_cnt + ulong(split_id) * ulong(S));
    if (tid < 32u) {
        const int gs = tg_m + int(tid);
        if (gs < S) {
            atomic_store_explicit(&sp_gt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_eq_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_bgt_cnt[gs], 0u, memory_order_relaxed);
            atomic_store_explicit(&sp_beq_cnt[gs], 0u, memory_order_relaxed);
        }
        if (tid == 0u) ovf_flag[split_id * n_qblks + q_blk] = 0u;
    }

    constexpr auto desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    int qrow[2][2];
    ushort tau_reg[2][2];
    #pragma clang loop unroll(full)
    for (short tm = 0; tm < 2; ++tm)
        for (short i = 0; i < 2; ++i) {
            const int sr = tg_m + tm * 16 + fm + i * 8;
            qrow[tm][i] = min(sr, max(0, S - 1));
            tau_reg[tm][i] = (sr < S) ? tau_in[sr] : 0xFFFFu;
        }

    const int k_off = int(sg) * 16;
    const threadgroup bfloat16_t* kbase[2];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i)
        kbase[i] = &k_bf[k_off + fm + i * 8][fn];

    auto ct_a0 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_a1 = op.template get_left_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto ct_b  = op.template get_right_input_cooperative_tensor<bfloat16_t, bfloat16_t, float>();
    auto c0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    auto c1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a0)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();

    const int total_tiles  = (P + 63) / 64;
    const int total_chunks = (total_tiles + 3) / 4;

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (int chunk = split_id; chunk < total_chunks; chunk += S_K) {
        const int t0 = chunk * 4;
        const int t1 = min(total_tiles, t0 + 4);
        for (int tile = t0; tile < t1; ++tile) {
            const int tg_n = tile * 64;
            const int key_local  = int(tid >> 1);
            const int half_d     = int(tid & 1);
            const int key_global = tg_n + key_local;
            if (key_global < P) {
                const device uchar* kp = keys + ulong(key_global) * 68ul;
                const float sc0 = p5_e8m0(kp[64 + half_d * 2 + 0]);
                const float sc1 = p5_e8m0(kp[64 + half_d * 2 + 1]);
                const device ushort* p2 = (const device ushort*)(kp + half_d * 32);
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[g], sc0));
                #pragma clang loop unroll(full)
                for (int g = 0; g < 8; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + 32 + g * 4]) = vec<bfloat16_t, 4>(p5_fp4x4_scaled(p2[8 + g], sc1));
            } else {
                for (int g = 0; g < 16; ++g)
                    *(threadgroup vec<bfloat16_t, 4>*)(&k_bf[key_local][half_d * 64 + g * 4]) = vec<bfloat16_t, 4>(bfloat16_t(0.0f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int sn = tg_n + k_off;
            if (tg_m < S && sn < P) {
                float acc[2][8];
                #pragma clang loop unroll(full)
                for (short a = 0; a < 2; ++a)
                    for (short e = 0; e < 8; ++e) acc[a][e] = 0.0f;

                for (int h = 0; h < H; ++h) {
                    #pragma clang loop unroll(full)
                    for (short e = 0; e < 8; ++e) { c0[e] = 0.0f; c1[e] = 0.0f; }
                    const device bfloat16_t* a00 = q + ulong(qrow[0][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a01 = q + ulong(qrow[0][1]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a10 = q + ulong(qrow[1][0]) * (H * D) + h * D + fn;
                    const device bfloat16_t* a11 = q + ulong(qrow[1][1]) * (H * D) + h * D + fn;
                    #pragma clang loop unroll(full)
                    for (short kk = 0; kk < D; kk += 32) {
                        #pragma clang loop unroll(full)
                        for (short kh = 0; kh < 2; ++kh) {
                            const short kd = kk + kh * 16;
                            #pragma clang loop unroll(full)
                            for (short j = 0; j < 4; ++j) {
                                ct_a0[kh * 8 + j]     = a00[kd + j];
                                ct_a0[kh * 8 + 4 + j] = a01[kd + j];
                                ct_a1[kh * 8 + j]     = a10[kd + j];
                                ct_a1[kh * 8 + 4 + j] = a11[kd + j];
                                ct_b[kh * 8 + j]      = kbase[0][kd + j];
                                ct_b[kh * 8 + 4 + j]  = kbase[1][kd + j];
                            }
                        }
                        op.run(ct_a0, ct_b, c0);
                        op.run(ct_a1, ct_b, c1);
                    }
                    #pragma clang loop unroll(full)
                    for (short i = 0; i < 2; ++i) {
                        const float w0 = w[ulong(qrow[0][i]) * H + h];
                        const float w1 = w[ulong(qrow[1][i]) * H + h];
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const short e = i * 4 + j;
                            acc[0][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c0[e]))) * w0));
                            acc[1][e] += float(bfloat16_t(p5_relu_nan_safe(float(bfloat16_t(c1[e]))) * w1));
                        }
                    }
                }

                #pragma clang loop unroll(full)
                for (short tm = 0; tm < 2; ++tm)
                    for (short i = 0; i < 2; ++i) {
                        const int s = tg_m + tm * 16 + fm + i * 8;
                        if (s >= S) continue;
                        const int vis_s = (ratio == 1) ? min(P, before + s + 1) : ((before + s >= 0) ? min(P, (before + s + 1) / ratio) : 0);
                        const ushort tau = tau_reg[tm][i];
                        const bool need_eq = (atomic_load_explicit(&sp_eq_cnt[s], memory_order_relaxed) < uint(K_val));
                        ushort loc_gt_k[4]; int loc_gt_i[4]; int loc_eq_i[4];
                        uint n_gt = 0u, n_eq = 0u;
                        const ushort tau_blk = tau_blk_in[s];
                        const int latest_blk = (vis_s > 0) ? ((vis_s - 1) >> 3) : -1;
                        const bool need_beq = (atomic_load_explicit(&sp_beq_cnt[s], memory_order_relaxed) < uint(K_blk));
                        ushort bmax4 = 0x007Fu;
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            const int p = sn + fn + j;
                            if (p < vis_s) {
                                const ushort k16 = bf16_ordered_exact(bfloat16_t(acc[tm][i * 4 + j]));
                                if (k16 > tau) { loc_gt_k[n_gt] = k16; loc_gt_i[n_gt] = p; n_gt++; }
                                else if (need_eq && k16 == tau && k16 > 0x007Fu) { loc_eq_i[n_eq++] = p; }
                                bmax4 = max(bmax4, k16);
                            }
                        }
                        ushort loc_bgt_k = 0u; int loc_bgt_i = 0; int loc_beq_i = 0;
                        uint n_bgt = 0u, n_beq = 0u;
                        ushort bmax8 = max(bmax4, simd_shuffle_xor(bmax4, 1u));
                        if ((fn & 4) == 0) {
                            const int blk = (sn + fn) >> 3;
                            if (blk <= latest_blk) {
                                if (force_latest && blk == latest_blk) bmax8 = 0xFF80u;
                                if (bmax8 > tau_blk) { loc_bgt_k = bmax8; loc_bgt_i = blk; n_bgt = 1u; }
                                else if (need_beq && bmax8 == tau_blk && bmax8 > 0x007Fu) { loc_beq_i = blk; n_beq = 1u; }
                            }
                        }

                        const uint g_off1 = simd_shuffle_xor(n_gt, 1u);
                        const uint g_pair = n_gt + g_off1;
                        const uint g_off8 = simd_shuffle_xor(g_pair, 8u);
                        const uint g_tot  = g_pair + g_off8;
                        if (g_tot > 0u) {
                            uint g_base = 0u;
                            if (fn == 0) {
                                g_base = atomic_fetch_add_explicit(&sp_gt_cnt[s], g_tot, memory_order_relaxed);
                                if (int(g_base + g_tot) > gt_cap) ovf_flag[split_id * n_qblks + q_blk] = 1u;
                            }
                            g_base = simd_shuffle(g_base, (lane & ~9u));
                            const uint my_off = ((lane & 1u) ? g_off1 : 0u) + ((lane & 8u) ? g_off8 : 0u);
                            const ulong row_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(gt_cap);
                            for (uint u = 0u; u < n_gt; ++u) {
                                const uint dst_slot = g_base + my_off + u;
                                if (int(dst_slot) < gt_cap) {
                                    gt_ring_k[row_base + dst_slot] = loc_gt_k[u];
                                    gt_ring_i[row_base + dst_slot] = loc_gt_i[u];
                                }
                            }
                        }
                        if (need_eq) {
                            const uint e_off1 = simd_shuffle_xor(n_eq, 1u);
                            const uint e_pair = n_eq + e_off1;
                            const uint e_off8 = simd_shuffle_xor(e_pair, 8u);
                            const uint e_tot  = e_pair + e_off8;
                            if (e_tot > 0u) {
                                uint e_base = 0u;
                                if (fn == 0) e_base = atomic_fetch_add_explicit(&sp_eq_cnt[s], e_tot, memory_order_relaxed);
                                e_base = simd_shuffle(e_base, (lane & ~9u));
                                const uint my_off = ((lane & 1u) ? e_off1 : 0u) + ((lane & 8u) ? e_off8 : 0u);
                                const ulong erow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(eq_cap);
                                for (uint u = 0u; u < n_eq; ++u) {
                                    const uint dst_slot = e_base + my_off + u;
                                    if (int(dst_slot) < eq_cap) eq_ring_i[erow_base + dst_slot] = loc_eq_i[u];
                                }
                            }
                        }
                        const uint bg_off1 = simd_shuffle_xor(n_bgt, 1u);
                        const uint bg_pair = n_bgt + bg_off1;
                        const uint bg_off8 = simd_shuffle_xor(bg_pair, 8u);
                        const uint bg_tot  = bg_pair + bg_off8;
                        if (bg_tot > 0u) {
                            uint bg_base = 0u;
                            if (fn == 0) {
                                bg_base = atomic_fetch_add_explicit(&sp_bgt_cnt[s], bg_tot, memory_order_relaxed);
                                if (int(bg_base + bg_tot) > bgt_cap) ovf_flag[split_id * n_qblks + q_blk] = 1u;
                            }
                            bg_base = simd_shuffle(bg_base, (lane & ~9u));
                            const uint my_off = ((lane & 1u) ? bg_off1 : 0u) + ((lane & 8u) ? bg_off8 : 0u);
                            const ulong brow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(bgt_cap);
                            if (n_bgt > 0u) {
                                const uint dst_slot = bg_base + my_off;
                                if (int(dst_slot) < bgt_cap) {
                                    bgt_ring_k[brow_base + dst_slot] = loc_bgt_k;
                                    bgt_ring_i[brow_base + dst_slot] = loc_bgt_i;
                                }
                            }
                        }
                        if (need_beq) {
                            const uint be_off1 = simd_shuffle_xor(n_beq, 1u);
                            const uint be_pair = n_beq + be_off1;
                            const uint be_off8 = simd_shuffle_xor(be_pair, 8u);
                            const uint be_tot  = be_pair + be_off8;
                            if (be_tot > 0u) {
                                uint be_base = 0u;
                                if (fn == 0) be_base = atomic_fetch_add_explicit(&sp_beq_cnt[s], be_tot, memory_order_relaxed);
                                be_base = simd_shuffle(be_base, (lane & ~9u));
                                const uint my_off = ((lane & 1u) ? be_off1 : 0u) + ((lane & 8u) ? be_off8 : 0u);
                                const ulong berow_base = (ulong(s) * ulong(S_K) + ulong(split_id)) * ulong(beq_cap);
                                if (n_beq > 0u) {
                                    const uint dst_slot = be_base + my_off;
                                    if (int(dst_slot) < beq_cap) beq_ring_i[berow_base + dst_slot] = loc_beq_i;
                                }
                            }
                        }
                    }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""


@cache
def _k_sh_p1_bq32():
    return mx.fast.metal_kernel(
        name="v41_p5_sh_p1_bq32",
        input_names=["q", "keys", "w", "params"],
        output_names=["samp_scores", "samp_bmax"],
        source=_P5_SH_P1_BQ32_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_sh_p2_bq32_noblocks():
    return mx.fast.metal_kernel(
        name="v41_p5_sh_p2_bq32_noblocks",
        input_names=["q", "keys", "w", "tau_in", "params"],
        output_names=["gt_ring_k", "gt_ring_i", "eq_ring_i", "gt_cnt", "eq_cnt", "ovf_flag"],
        source=_P5_SH_P2_BQ32_NOBLOCKS_SRC,
        header=_P5_HEADER,
    )


@cache
def _k_sh_p2_bq32_blocks():
    return mx.fast.metal_kernel(
        name="v41_p5_sh_p2_bq32_blocks",
        input_names=["q", "keys", "w", "tau_in", "tau_blk_in", "params"],
        output_names=[
            "gt_ring_k", "gt_ring_i", "eq_ring_i", "gt_cnt", "eq_cnt", "ovf_flag",
            "bgt_ring_k", "bgt_ring_i", "beq_ring_i", "bgt_cnt", "beq_cnt",
        ],
        source=_P5_SH_P2_BQ32_BLOCKS_SRC,
        header=_P5_HEADER,
    )


def _compute_prefill_key_sample_rank(total_keys: int, samp_len: int, k_val: int) -> int:
    if samp_len <= 0 or total_keys <= 0 or k_val <= 0:
        return 1
    if total_keys <= samp_len:
        return min(k_val, samp_len)
    scaled = (16384 * samp_len + total_keys - 1) // total_keys
    return min(samp_len, min(k_val, max(64, scaled)))


def _compute_l20_block_sample_rank(total_blocks: int, samp_blocks: int, k_blk: int) -> int:
    if samp_blocks <= 0 or total_blocks <= 0 or k_blk <= 0:
        return 1
    if samp_blocks >= total_blocks:
        return min(k_blk, samp_blocks)
    scaled = (k_blk * samp_blocks * 5 + (2 * total_blocks - 1)) // (2 * total_blocks)
    return min(samp_blocks, max(256, scaled))


# ============================================================================
# Public Production Entry Points
# ============================================================================
def w0p1v2_prefill_source_topk(
    q: mx.array,
    keys: mx.array,
    weights: mx.array,
    start: int,
    ratio: int,
    count: int = P5_IDX_TOPK,
    *,
    block_count: int = 0,
    block_size: int = P5_CAND_BLOCK_SIZE,
    n_strata: int = P5_PREFILL_STRATA,
    n_p1_splits: int = P5_PREFILL_P1_SPLITS,
    s_k: int = P5_PREFILL_SK,
    gt_cap: int = P5_PREFILL_GT_CAP,
    eq_cap: int = P5_PREFILL_EQ_CAP,
    bgt_cap: int = P5_PREFILL_BGT_CAP,
    beq_cap: int = P5_PREFILL_BEQ_CAP,
    use_bq32: bool = False,
    sort_output: bool = True,
    return_diagnostics: bool = False,
):
    """W0-P1v2 Prefill Source Layer Top-K (L2, L8, L14, L20).

    Args:
        q: [1, S, 32, 128] bfloat16 queries.
        keys: [1, P, 68] uint8 packed FP4+UE8M0 keys.
        weights: [1, S, 32] float32 head weights.
        start: pre-chunk token position (`before`).
        ratio: compression ratio (2 on L2/8/14, 1 on L20).
        count: top-K compressed keys to select (default 512).
        block_count: top-K 8-key blocks to select (2048 on L20, 0 on L2/8/14).
        block_size: block size (8 on L20).
    Returns:
        (ids [1, S, count_eff], blocks [1, S, blk_eff]) with chronological ascending IDs & leading -1.
    """
    S = int(q.shape[1])
    P = int(keys.shape[1])
    k_eff = min(int(count), P)
    n_blks_total = (P + block_size - 1) // block_size if block_size > 0 else 0
    b_eff = min(int(block_count), n_blks_total) if block_count > 0 else 0

    if S == 0 or P == 0 or k_eff == 0:
        ids = mx.full((1, S, k_eff), -1, dtype=mx.int32)
        blks = mx.full((1, S, b_eff), -1, dtype=mx.int32)
        if return_diagnostics:
            return ids, blks, {"overflow_flag": 0, "gt_max_per_split": 0}
        return ids, blks

    do_blocks = b_eff > 0
    q2 = q[0]
    k2 = keys[0]
    w2 = weights[0].astype(mx.float32)

    total_tiles = max(1, (P + 63) // 64)
    n_st = min(n_strata, total_tiles)
    n_p1_sp = min(n_p1_splits, n_st)
    n_qblks = (S + 31) // 32 if use_bq32 else (S + 63) // 64
    samp_len = n_st * 64
    samp_blks = n_st * 8

    # Pass 1A: Prof-K 1/64 Uniform-Stratified Sample
    p1_kernel = _k_sh_p1_bq32() if use_bq32 else _k_p1_sample()
    samp_sc, samp_bm = p1_kernel(
        inputs=[
            q2, k2, w2,
            mx.array([S, P, int(start), int(ratio), n_st, n_p1_sp, 1 if do_blocks else 0], mx.int32),
        ],
        template=[("DO_BLOCKS", do_blocks)],
        grid=(n_p1_sp * 128, n_qblks, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(S, samp_len), (S, samp_blks) if do_blocks else (1,)],
        output_dtypes=[mx.uint16, mx.uint16],
    )

    # Pass 1B: Exact Sample Tau Extraction
    key_rank = _compute_prefill_key_sample_rank(P, samp_len, k_eff) if gt_cap <= 2048 else min(k_eff, samp_len)
    tau = _k_p1_tau()(
        inputs=[samp_sc, mx.array([S, samp_len, key_rank], mx.int32)],
        grid=(S * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S,)],
        output_dtypes=[mx.uint16],
    )[0]

    if do_blocks:
        blk_rank = _compute_l20_block_sample_rank(n_blks_total, samp_blks, b_eff)
        tau_blk = _k_p1_tau()(
            inputs=[samp_bm, mx.array([S, samp_blks, blk_rank], mx.int32)],
            grid=(S * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(S,)],
            output_dtypes=[mx.uint16],
        )[0]
    else:
        tau_blk = mx.zeros((1,), dtype=mx.uint16)

    # Pass 2: Streaming Strict > tau + Split-Private gt_ring + Bounded Ascending eq_ring
    if not do_blocks:
        p2_nb_kernel = _k_sh_p2_bq32_noblocks() if use_bq32 else _k_p2_stream_noblocks()
        gt_k, gt_i, eq_i, gt_cnt, eq_cnt, ovf_flag = p2_nb_kernel(
            inputs=[
                q2, k2, w2, tau,
                mx.array([S, P, int(start), int(ratio), s_k, gt_cap, eq_cap, k_eff], mx.int32),
            ],
            grid=(s_k * 128, n_qblks, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (S, s_k, gt_cap),
                (S, s_k, gt_cap),
                (S, s_k, eq_cap),
                (s_k, S),
                (s_k, S),
                (s_k * n_qblks,),
            ],
            output_dtypes=[mx.uint16, mx.int32, mx.int32, mx.uint32, mx.uint32, mx.uint32],
        )
        bgt_k = bgt_i = beq_i = bgt_cnt = beq_cnt = None
    else:
        p2_b_kernel = _k_sh_p2_bq32_blocks() if use_bq32 else _k_p2_stream_blocks()
        (
            gt_k, gt_i, eq_i, gt_cnt, eq_cnt, ovf_flag,
            bgt_k, bgt_i, beq_i, bgt_cnt, beq_cnt,
        ) = p2_b_kernel(
            inputs=[
                q2, k2, w2, tau, tau_blk,
                mx.array([
                    S, P, int(start), int(ratio), s_k, gt_cap, eq_cap, k_eff,
                    b_eff, bgt_cap, beq_cap, 1,
                ], mx.int32),
            ],
            grid=(s_k * 128, n_qblks, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                (S, s_k, gt_cap),
                (S, s_k, gt_cap),
                (S, s_k, eq_cap),
                (s_k, S),
                (s_k, S),
                (s_k * n_qblks,),
                (S, s_k, bgt_cap),
                (S, s_k, bgt_cap),
                (S, s_k, beq_cap),
                (s_k, S),
                (s_k, S),
            ],
            output_dtypes=[
                mx.uint16, mx.int32, mx.int32, mx.uint32, mx.uint32, mx.uint32,
                mx.uint16, mx.int32, mx.int32, mx.uint32, mx.uint32,
            ],
        )

    # Pass 3: Exact Split Radix Merge + Chronological Sort
    out_idx = _k_p3_merge()(
        inputs=[
            gt_k, gt_i, eq_i, gt_cnt, eq_cnt,
            mx.array([S, s_k, gt_cap, eq_cap, k_eff, 1 if sort_output else 0], mx.int32),
        ],
        grid=(S * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S, k_eff)],
        output_dtypes=[mx.int32],
    )[0]

    if do_blocks:
        out_blks = _k_p3_merge()(
            inputs=[
                bgt_k, bgt_i, beq_i, bgt_cnt, beq_cnt,
                mx.array([S, s_k, bgt_cap, beq_cap, b_eff, 1 if sort_output else 0], mx.int32),
            ],
            grid=(S * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(S, b_eff)],
            output_dtypes=[mx.int32],
        )[0]
        blks_out = out_blks[None, :, :]
    else:
        blks_out = mx.zeros((1, S, 0), dtype=mx.int32)

    ids_out = out_idx[None, :, :]
    if return_diagnostics:
        return ids_out, blks_out, {
            "ovf_flag": ovf_flag,
            "gt_cnt": gt_cnt,
            "eq_cnt": eq_cnt,
            "tau": tau,
            "bgt_cnt": bgt_cnt if do_blocks else None,
        }
    return ids_out, blks_out


def w0p1v2_prefill_postcand_topk(
    q: mx.array,
    keys: mx.array,
    weights: mx.array,
    block_idx: mx.array,
    start: int | Sequence[int],
    ratio: int = 1,
    count: int = P5_IDX_TOPK,
) -> mx.array:
    """W0-P1v2 Post-Candidate Layer Top-K (L24, L28, L32, L36).

    Direct `[1, S, n_blks]` `block_idx` (`544 B` coalesced bursts, ZERO `candidate_rows`,
    ZERO `BQ=16` union) + 512-thread register-cached `_index_select_rows_bf16_512`.
    """
    S = int(q.shape[1])
    P = int(keys.shape[1])
    n_blks = int(block_idx.shape[-1])
    n_keys = n_blks * 8
    k_eff = min(int(count), n_keys)
    if S == 0 or n_blks == 0 or k_eff == 0:
        return mx.full((1, S, k_eff), -1, dtype=mx.int32)

    if isinstance(start, (int, np.integer)):
        starts_arr = mx.arange(int(start), int(start) + S, dtype=mx.int32)
    else:
        starts_arr = mx.array([int(x) for x in start], dtype=mx.int32)

    blks_per_tg = 16 if S <= 4 else 64
    n_blk_tgs = max(1, (n_blks + blks_per_tg - 1) // blks_per_tg)
    scores_u16 = _k_postcand_score()(
        inputs=[
            q[0],
            keys[0],
            weights[0].astype(mx.float32),
            block_idx[0].astype(mx.int32),
            starts_arr,
            mx.array([S, P, n_blks, int(ratio)], mx.int32),
        ],
        grid=(n_blk_tgs * 128, S, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(S, n_keys)],
        output_dtypes=[mx.uint16],
    )[0]

    out_idx = _k_select_bf16_512()(
        inputs=[
            scores_u16,
            block_idx[0].astype(mx.int32),
            mx.array([S, n_blks, k_eff], mx.int32),
        ],
        grid=(S * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(S, k_eff)],
        output_dtypes=[mx.int32],
    )[0]
    return out_idx[None, :, :]


def w0p1v2_decode_topk(
    q: mx.array,
    keys: mx.array,
    weights: mx.array,
    starts: int | Sequence[int],
    ratio: int,
    count: int = P5_IDX_TOPK,
    *,
    block_count: int = 0,
    block_size: int = P5_CAND_BLOCK_SIZE,
    shared_kv: bool = False,
    s_k: Optional[int] = None,
    m_tgs: Optional[int] = None,
    sort_output: bool = True,
) -> Tuple[mx.array, mx.array]:
    """W0-P1v2 Decode Top-K (B=1..256, ctx=0..1M+).

    - B=1: SK=320, 8.50 KiB per-SG union (4 TGs/core), K=32 NAX, 17-uint bursts + 80-TG radix merge.
    - B=2..15: K=32 NAX, 8.50 KiB, S_K = max(1, 160 // B).
    - B>=16 Indep-KV: K=16 NAX, 12.50 KiB, S_K = max(1, 160 // B).
    - B>=16 Shared-KV: BQ=64 16.000 KiB K_STEP=32 NAX streaming (7.62 ms B=32, 37.40 ms B=256).
    - Per-request `s == 0` skip (`vis == 0` -> all `-1`), unpadded `vis < K`, partial 8-key tail,
      `force_latest = 0xFF80`.
    """
    # Accept q as [1, B, 32, 128] or [B, 32, 128]
    q_in = q[0] if q.ndim == 4 else q
    w_in = (weights[0] if weights.ndim == 3 else weights).astype(mx.float32)
    B = int(q_in.shape[0])

    # Accept keys as [1, P, 68] (shared) or [B, P, 68] (independent)
    if keys.ndim == 3:
        P_stride = int(keys.shape[1])
        is_shared = shared_kv or (int(keys.shape[0]) == 1)
        k_in = keys[0] if is_shared else keys
    else:
        P_stride = int(keys.shape[0])
        is_shared = True
        k_in = keys

    if isinstance(starts, (int, np.integer)):
        starts_list = [int(starts)] * B
    else:
        starts_list = [int(x) for x in starts]

    vis_list = [
        min(P_stride, (st + 1) // int(ratio)) if (st >= 0 and ratio > 0) else 0
        for st in starts_list
    ]
    k_eff = min(int(count), P_stride)
    n_blks_max = (P_stride + block_size - 1) // block_size if block_size > 0 else 0
    b_eff = min(int(block_count), n_blks_max) if block_count > 0 else 0

    if B == 0 or P_stride == 0 or k_eff == 0:
        return (
            mx.full((1, B, k_eff), -1, dtype=mx.int32),
            mx.full((1, B, b_eff), -1, dtype=mx.int32),
        )

    # Shared-KV BQ=32 (B=16..32, 100% active SGs) / BQ=64 (B=33..256) fast path
    if is_shared and B >= 16 and len(set(vis_list)) == 1 and vis_list[0] >= 16384:
        vis_common = vis_list[0]
        use_bq32 = B <= 32
        n_qb = 1 if use_bq32 else ((B + 63) // 64)
        sk_sh = min(160, max(80 if not use_bq32 else 16, 160 // max(1, n_qb)))
        n_st_sh = 128
        n_p1_sh = min(n_st_sh, max(16, 160 // max(1, n_qb)))
        # Pass start such that every query row sees vis_common keys:
        # In prefill kernel, vis(s) = (before + s + 1) // ratio. For identical visibility across B
        # requests sharing KV at P = vis_common, before = vis_common * ratio - 1 clamps via min(P, ...).
        ids_sh, blks_sh = w0p1v2_prefill_source_topk(
            q_in[None, :, :, :],
            k_in[None, :vis_common, :],
            w_in[None, :, :],
            start=vis_common * int(ratio) - 1,
            ratio=int(ratio),
            count=k_eff,
            block_count=b_eff,
            block_size=block_size,
            n_strata=n_st_sh,
            n_p1_splits=n_p1_sh,
            s_k=sk_sh,
            gt_cap=max(768, (131072 + sk_sh - 1) // sk_sh),
            eq_cap=576,
            bgt_cap=max(512, (65536 + sk_sh - 1) // sk_sh),
            beq_cap=512 if sk_sh >= 40 else 2112,
            use_bq32=use_bq32,
            sort_output=sort_output,
        )
        return ids_sh, blks_sh

    do_blocks = b_eff > 0
    use_k32 = B < 16
    sk_eff = int(s_k) if s_k is not None else (P5_DECODE_B1_SK if B == 1 else max(1, 160 // B))
    mt_eff = int(m_tgs) if m_tgs is not None else (
        P5_DECODE_B1_MERGE_TGS if B == 1 else (1 if B >= 128 else max(1, 128 // B))
    )

    vis_arr = mx.array(vis_list, dtype=mx.int32)
    bmax_stride = max(1, (P_stride + 7) >> 3)

    sc_u16, bm_u16, sh, sbh = _k_decode_nax()(
        inputs=[
            q_in, k_in, w_in, vis_arr,
            mx.array([P_stride, 1 if do_blocks else 0, 1 if is_shared else 0], mx.int32),
        ],
        template=[
            ("FUSE_HIST", True),
            ("DEC_K32", use_k32),
            ("DO_BLOCKS", do_blocks),
        ],
        grid=(sk_eff * 128, B, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[
            (B, P_stride),
            (B, bmax_stride) if do_blocks else (1,),
            (B, sk_eff, 256),
            (B, sk_eff, 256) if do_blocks else (1,),
        ],
        output_dtypes=[mx.uint16, mx.uint16, mx.uint32, mx.uint32],
    )

    def _run_merge(scores_buf, hist_buf, stride_val, k_val, is_blk_flag):
        lh, meta_o = _k_decode_m1()(
            inputs=[
                scores_buf, hist_buf, vis_arr,
                mx.array([stride_val, sk_eff, k_val, is_blk_flag], mx.int32),
            ],
            grid=(mt_eff * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, mt_eff, 256), (B * 4,)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        raw_i, cur_o = _k_decode_m2()(
            inputs=[
                scores_buf, lh, meta_o, vis_arr,
                mx.array([stride_val, sk_eff, k_val, is_blk_flag], mx.int32),
            ],
            grid=(mt_eff * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, k_val), (B * 2,)],
            output_dtypes=[mx.int32, mx.uint32],
            init_value=0,
        )
        if not sort_output:
            return raw_i
        return _k_sort_chron()(
            inputs=[raw_i, cur_o, mx.array([k_val], mx.int32)],
            grid=(B * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, k_val)],
            output_dtypes=[mx.int32],
        )[0]

    ids_out = _run_merge(sc_u16, sh, P_stride, k_eff, 0)[None, :, :]
    if do_blocks:
        blks_out = _run_merge(bm_u16, sbh, bmax_stride, b_eff, 1)[None, :, :]
    else:
        blks_out = mx.zeros((1, B, 0), dtype=mx.int32)
    return ids_out, blks_out


def w0p1v2_decode_postcand_topk(
    q: mx.array,
    keys: mx.array,
    weights: mx.array,
    block_idx: mx.array,
    starts: int | Sequence[int],
    ratio: int = 1,
    count: int = P5_IDX_TOPK,
) -> mx.array:
    """W0-P1v2 Decode Post-Candidate Top-K (L24, L28, L32, L36)."""
    return w0p1v2_prefill_postcand_topk(q, keys, weights, block_idx, starts, ratio, count=count)


# ============================================================================
# Native Metal 4.1 C++20/ObjC++ Library Verification Helpers
# ============================================================================
@cache
def _load_native_lib() -> ctypes.CDLL:
    src_mm = _NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.mm"
    src_h = _NATIVE_DIR / "indexer" / "indexer_w0p1v2_dispatch.h"
    abi_h = _NATIVE_DIR / "include" / "v41_metal41_abi.h"
    cache_dir = Path.home() / ".cache" / "omlx_v41_metal41"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_dylib = _DYLIB_PATH if _DYLIB_PATH.exists() else (cache_dir / "libomlx_v41_p5_indexer.dylib")
    needs_build = not target_dylib.exists()
    if not needs_build:
        dylib_mtime = target_dylib.stat().st_mtime
        for dep in (src_mm, src_h, abi_h):
            if dep.exists() and dep.stat().st_mtime > dylib_mtime:
                needs_build = True
                break
    if needs_build:
        target_dylib = cache_dir / "libomlx_v41_p5_indexer.dylib"
        cmd = [
            "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
            "-fobjc-arc", "-O3", "-shared", "-fPIC",
            f"-I{_NATIVE_DIR / 'include'}",
            str(src_mm),
            "-framework", "Metal", "-framework", "Foundation",
            "-o", str(target_dylib),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to compile native Metal 4.1 P5 library:\n{res.stderr}"
            )
    lib = ctypes.CDLL(str(target_dylib))
    lib.v41_p5_compile_verify.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.v41_p5_compile_verify.restype = ctypes.c_int32

    lib.v41_p5_gpu_bf16_ordered_exact.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_bf16_ordered_exact.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_paged_decode.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_paged_decode.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_postcand.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_postcand.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_prefill_source.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_prefill_source.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_multiseq_prefill.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_multiseq_prefill.restype = ctypes.c_int32

    lib.v41_p5_gpu_bench_decode_8l_1m.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_bench_decode_8l_1m.restype = ctypes.c_int32

    lib.v41_p5_gpu_bench_prefill_8l_4k_1m.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_bench_prefill_8l_4k_1m.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_shared_kv_decode.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_shared_kv_decode.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_indep_kv_decode.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_indep_kv_decode.restype = ctypes.c_int32

    lib.v41_p5_gpu_verify_tie_overflow.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.v41_p5_gpu_verify_tie_overflow.restype = ctypes.c_int32
    return lib


def native_compile_verify() -> int:
    """Compiles p5_indexer_w0p1v2.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe."""
    lib = _load_native_lib()
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_compile_verify(str(_SHADER_PATH).encode("utf-8"), err, 4096)
    if rc < 0:
        raise RuntimeError(f"Metal 4.1 compile failed: {err.value.decode('utf-8', 'replace')}")
    return int(rc)


def native_gpu_bf16_ordered_exact(raw_u16: np.ndarray) -> np.ndarray:
    """Runs p5_verify_bf16_ordered_exact on live M5 Ultra Metal 4.1 GPU hardware."""
    lib = _load_native_lib()
    arr = np.ascontiguousarray(raw_u16, dtype=np.uint16)
    out = np.empty_like(arr)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_bf16_ordered_exact(
        str(_SHADER_PATH).encode("utf-8"),
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_uint32(arr.size),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_bf16_ordered_exact failed: {err.value.decode('utf-8', 'replace')}")
    return out


def native_gpu_paged_decode(
    q_u16: np.ndarray,
    keys_u8: np.ndarray,
    w_f32: np.ndarray,
    vis_i32: np.ndarray,
    kv_src_idx: int,
    layer_idx: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Runs live Metal 4.1 paged BatchedV41StatePool layer-major page_table[4][256][16384] decode."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k_c = np.ascontiguousarray(keys_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    v_c = np.ascontiguousarray(vis_i32, dtype=np.int32)
    B = int(v_c.shape[0])
    P = int(k_c.shape[0])
    do_blocks = (layer_idx == P5_CAND_SRC_LAYER)
    out_idx = np.empty((B, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((B, P5_CAND_TOPK_BLOCKS), dtype=np.int32) if do_blocks else None
    elapsed = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_paged_decode(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        B, P, int(kv_src_idx), int(layer_idx),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if do_blocks else None,
        ctypes.byref(elapsed),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_paged_decode failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx, out_blks, float(elapsed.value)


def native_gpu_postcand(
    q_u16: np.ndarray,
    keys_u8: np.ndarray,
    w_f32: np.ndarray,
    block_idx_i32: np.ndarray,
    starts_i32: np.ndarray,
    ratio: int = 1,
    paged: bool = True,
) -> Tuple[np.ndarray, float]:
    """Runs live Metal 4.1 post-candidate direct [S, n_blks] block_idx (544 B bursts) + select_512."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k_c = np.ascontiguousarray(keys_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    b_c = np.ascontiguousarray(block_idx_i32, dtype=np.int32)
    s_c = np.ascontiguousarray(starts_i32, dtype=np.int32)
    S = int(b_c.shape[0])
    P = int(k_c.shape[0])
    n_blks = int(b_c.shape[1])
    out_idx = np.empty((S, P5_IDX_TOPK), dtype=np.int32)
    elapsed = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_postcand(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        S, P, n_blks, int(ratio), 1 if paged else 0,
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(elapsed),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_postcand failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx, float(elapsed.value)


def native_gpu_verify_prefill_source(
    q_u16: np.ndarray,
    keys_u8: np.ndarray,
    w_f32: np.ndarray,
    before: int,
    ratio: int,
    layer_idx: int,
    *,
    warmup_iters: int = 1,
    bench_iters: int = 3,
) -> Tuple[np.ndarray, Optional[np.ndarray], int, int, float]:
    """Direct native p5_indexer_w0p1v2.metal prefill source execution with <= 0.77 GiB chunked scratch."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k_c = np.ascontiguousarray(keys_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    S = int(w_c.shape[0])
    P = int(k_c.shape[0])
    do_blocks = (layer_idx == P5_CAND_SRC_LAYER)
    out_idx = np.empty((S, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((S, P5_CAND_TOPK_BLOCKS), dtype=np.int32) if do_blocks else None
    ovf = ctypes.c_uint32(0)
    scratch_bytes = ctypes.c_uint64(0)
    median_ms = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_prefill_source(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        S, P, int(before), int(ratio), int(layer_idx),
        int(warmup_iters), int(bench_iters),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if do_blocks else None,
        ctypes.byref(ovf),
        ctypes.byref(scratch_bytes),
        ctypes.byref(median_ms),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_prefill_source failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx, out_blks, int(ovf.value), int(scratch_bytes.value), float(median_ms.value)


def native_gpu_verify_multiseq_prefill(
    q_u16: np.ndarray,
    per_seq_keys_u8: np.ndarray,
    w_f32: np.ndarray,
    seq_lens_i32: np.ndarray,
    seq_start_pos_i32: np.ndarray,
    slot_ids_u16: np.ndarray,
    ratio: int,
    layer_idx: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], int, int]:
    """DEV-03: Direct native p5_indexer_w0p1v2.metal kHasMultiSeq=true + kPaged=true verification."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k_c = np.ascontiguousarray(per_seq_keys_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    sl_c = np.ascontiguousarray(seq_lens_i32, dtype=np.int32)
    sp_c = np.ascontiguousarray(seq_start_pos_i32, dtype=np.int32)
    si_c = np.ascontiguousarray(slot_ids_u16, dtype=np.uint16)
    num_seqs = int(sl_c.shape[0])
    max_P_seq = int(k_c.shape[1])
    S_total = int(np.sum(sl_c))
    do_blocks = (layer_idx == P5_CAND_SRC_LAYER)
    out_idx = np.empty((S_total, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((S_total, P5_CAND_TOPK_BLOCKS), dtype=np.int32) if do_blocks else None
    ovf = ctypes.c_uint32(0)
    scratch_bytes = ctypes.c_uint64(0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_multiseq_prefill(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        si_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        num_seqs, max_P_seq, int(ratio), int(layer_idx),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if do_blocks else None,
        ctypes.byref(ovf),
        ctypes.byref(scratch_bytes),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_multiseq_prefill failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx, out_blks, int(ovf.value), int(scratch_bytes.value)


def native_gpu_bench_decode_8l_1m(
    q_8l_u16: np.ndarray,
    keys_r2_3l_u8: np.ndarray,
    keys_l20_u8: np.ndarray,
    w_8l_f32: np.ndarray,
    *,
    warmup_iters: int = 3,
    bench_iters: int = 10,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """DEV-10: Real 8-layer B=1 @ 1M native MTL4CommandBuffer execution (L2,8,14,20,24,28,32,36)."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_8l_u16, dtype=np.uint16)
    k3_c = np.ascontiguousarray(keys_r2_3l_u8, dtype=np.uint8)
    kl20_c = np.ascontiguousarray(keys_l20_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_8l_f32, dtype=np.float32)
    out_8l = np.empty((8, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((P5_CAND_TOPK_BLOCKS,), dtype=np.int32)
    med_ms = ctypes.c_double(0.0)
    min_ms = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_bench_decode_8l_1m(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k3_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        kl20_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(warmup_iters), int(bench_iters),
        out_8l.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(med_ms),
        ctypes.byref(min_ms),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_bench_decode_8l_1m failed: {err.value.decode('utf-8', 'replace')}")
    return out_8l, out_blks, float(med_ms.value), float(min_ms.value)


def native_gpu_bench_prefill_8l_4k_1m(
    q_u16: np.ndarray,
    keys_r2_3l_u8: np.ndarray,
    keys_l20_u8: np.ndarray,
    w_f32: np.ndarray,
    before_r2: int,
    before_l20: int,
    *,
    warmup_iters: int = 1,
    bench_iters: int = 3,
) -> Tuple[np.ndarray, np.ndarray, int, int, float, float]:
    """DEV-12: Real 8-layer M=4096 @ 1M native MTL4CommandBuffer execution (L2,8,14 + L20+blks + L24..36)."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k3_c = np.ascontiguousarray(keys_r2_3l_u8, dtype=np.uint8)
    kl20_c = np.ascontiguousarray(keys_l20_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    S = int(w_c.shape[0])
    P_r2 = int(k3_c.shape[1])
    P_l20 = int(kl20_c.shape[0])
    out_8l = np.empty((8, S, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((S, P5_CAND_TOPK_BLOCKS), dtype=np.int32)
    ovf = ctypes.c_uint32(0)
    scratch_bytes = ctypes.c_uint64(0)
    med_ms = ctypes.c_double(0.0)
    min_ms = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_bench_prefill_8l_4k_1m(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k3_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        kl20_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        S, P_r2, P_l20, int(before_r2), int(before_l20),
        int(warmup_iters), int(bench_iters),
        out_8l.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(ovf),
        ctypes.byref(scratch_bytes),
        ctypes.byref(med_ms),
        ctypes.byref(min_ms),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_bench_prefill_8l_4k_1m failed: {err.value.decode('utf-8', 'replace')}")
    return out_8l, out_blks, int(ovf.value), int(scratch_bytes.value), float(med_ms.value), float(min_ms.value)


def native_gpu_verify_shared_kv_decode(
    q_u16: np.ndarray,
    shared_keys_u8: np.ndarray,
    w_f32: np.ndarray,
    layer_idx: int,
    *,
    vis_per_req: Optional[np.ndarray] = None,
    warmup_iters: int = 2,
    bench_iters: int = 5,
) -> Tuple[np.ndarray, Optional[np.ndarray], int, float, float]:
    """DEV-04, DEV-09 & DEV-14: Native Shared-KV BQ=32/64 on MTL4CommandQueue with optional vis_per_req & ovf."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k_c = np.ascontiguousarray(shared_keys_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    v_c = np.ascontiguousarray(vis_per_req, dtype=np.int32) if vis_per_req is not None else None
    B = int(w_c.shape[0])
    P = int(k_c.shape[0])
    do_blocks = (layer_idx == P5_CAND_SRC_LAYER)
    out_idx = np.empty((B, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((B, P5_CAND_TOPK_BLOCKS), dtype=np.int32) if do_blocks else None
    ovf = ctypes.c_uint32(0)
    med_ms = ctypes.c_double(0.0)
    min_ms = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_shared_kv_decode(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if v_c is not None else None,
        B, P, int(layer_idx),
        int(warmup_iters), int(bench_iters),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if do_blocks else None,
        ctypes.byref(ovf),
        ctypes.byref(med_ms),
        ctypes.byref(min_ms),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_shared_kv_decode failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx, out_blks, int(ovf.value), float(med_ms.value), float(min_ms.value)


def native_gpu_verify_indep_kv_decode(
    q_u16: np.ndarray,
    indep_keys_u8: np.ndarray,
    w_f32: np.ndarray,
    vis_per_req: np.ndarray,
    layer_idx: int,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """DEV-12: Direct native Metal 4.1 p5_decode_coalesced_nax_k16 (Indep-KV, B>=16, shared_kv=False)."""
    lib = _load_native_lib()
    q_c = np.ascontiguousarray(q_u16, dtype=np.uint16)
    k_c = np.ascontiguousarray(indep_keys_u8, dtype=np.uint8)
    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    v_c = np.ascontiguousarray(vis_per_req, dtype=np.int32)
    B = int(w_c.shape[0])
    P = int(k_c.shape[1])
    do_blocks = (layer_idx == P5_CAND_SRC_LAYER)
    out_idx = np.empty((B, P5_IDX_TOPK), dtype=np.int32)
    out_blks = np.empty((B, P5_CAND_TOPK_BLOCKS), dtype=np.int32) if do_blocks else None
    elapsed = ctypes.c_double(0.0)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_indep_kv_decode(
        str(_SHADER_PATH).encode("utf-8"),
        q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        v_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        B, P, int(layer_idx),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if do_blocks else None,
        ctypes.byref(elapsed),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_indep_kv_decode failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx, out_blks, float(elapsed.value)


def native_gpu_verify_tie_overflow(n_ties_total: int = 4096, K_val: int = 512) -> np.ndarray:
    """DEV-17 #5: Verifies deterministic smallest-index tie selection when >2,048 ties exist."""
    lib = _load_native_lib()
    out_idx = np.empty((K_val,), dtype=np.int32)
    err = ctypes.create_string_buffer(4096)
    rc = lib.v41_p5_gpu_verify_tie_overflow(
        str(_SHADER_PATH).encode("utf-8"),
        int(n_ties_total), int(K_val),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        err,
        4096,
    )
    if rc != 0:
        raise RuntimeError(f"v41_p5_gpu_verify_tie_overflow failed: {err.value.decode('utf-8', 'replace')}")
    return out_idx


# ============================================================================
# Live Production Caller Wiring (oMLX DeepSeek-V4.1 Indexer.select / packed_index_topk)
# ============================================================================
_ORIG_PACKED_INDEX_TOPK = None
_ORIG_INDEXER_SELECT = None


def _bridged_packed_index_topk(
    q,
    keys,
    weights,
    start,
    ratio,
    count,
    *,
    block_count=0,
    block_size=0,
    chunk_size=None,
    query_chunk_size=None,
):
    """Production W0-P1v2 drop-in for omlx.patches.deepseek_v41.kernels.packed_index_topk."""
    if (
        q.ndim == 4
        and q.shape[0] == 1
        and q.shape[2] == P5_IDX_HEADS
        and q.shape[3] == P5_IDX_HEAD_DIM
        and q.dtype == mx.bfloat16
        and keys.dtype == mx.uint8
        and keys.shape[-1] == 68
        and (block_count == 0 or block_size == P5_CAND_BLOCK_SIZE)
    ):
        S = int(q.shape[1])
        P = int(keys.shape[1])
        if S == 1:
            return w0p1v2_decode_topk(
                q, keys, weights, int(start), int(ratio), count=int(count),
                block_count=int(block_count), block_size=int(block_size) if block_size else P5_CAND_BLOCK_SIZE,
                shared_kv=True,
            )
        if S >= 16 and P >= 16384:
            ids, blks, diag = w0p1v2_prefill_source_topk(
                q, keys, weights, int(start), int(ratio), count=int(count),
                block_count=int(block_count), block_size=int(block_size) if block_size else P5_CAND_BLOCK_SIZE,
                return_diagnostics=True,
            )
            ovf = int(mx.max(diag["ovf_flag"]).item())
            if ovf == 0:
                return ids, blks
            # Exact fallback only if ring overflow flag is ever raised
    return _ORIG_PACKED_INDEX_TOPK(
        q, keys, weights, start, ratio, count,
        block_count=block_count, block_size=block_size,
        chunk_size=chunk_size, query_chunk_size=query_chunk_size,
    )


def _bridged_indexer_select(self, q, weights, shared, start, ratio):
    """Production W0-P1v2 drop-in for omlx.patches.deepseek_v41.language.Indexer.select."""
    c, layer = self._config, self._layer
    key = shared["index_k"]
    if (
        0 <= c.candidate_source_layer < layer
        and q.ndim == 4
        and q.shape[0] == 1
        and q.shape[2] == P5_IDX_HEADS
        and q.shape[3] == P5_IDX_HEAD_DIM
        and q.dtype == mx.bfloat16
        and key.dtype == mx.uint8
        and c.candidate_block_size == P5_CAND_BLOCK_SIZE
    ):
        # Post-candidate layers L24, L28, L32, L36: Direct [1, S, 2048] block_idx (544 B bursts, ZERO candidate_rows!)
        blocks = shared["candidates"]
        return w0p1v2_prefill_postcand_topk(
            q, key, weights, blocks, start=int(start), ratio=int(ratio), count=int(c.index_topk),
        )
    return _ORIG_INDEXER_SELECT(self, q, weights, shared, start, ratio)


def install_w0p1v2_indexer_bridge() -> bool:
    """Wires live W0-P1v2 Metal 4.1 kernels into oMLX DeepSeek-V4.1 production callers."""
    global _ORIG_PACKED_INDEX_TOPK, _ORIG_INDEXER_SELECT
    from . import kernels as _K
    from . import language as _L

    if _ORIG_PACKED_INDEX_TOPK is None:
        _ORIG_PACKED_INDEX_TOPK = _K.packed_index_topk
        _K.packed_index_topk = _bridged_packed_index_topk
        _L.packed_index_topk = _bridged_packed_index_topk
    if _ORIG_INDEXER_SELECT is None:
        _ORIG_INDEXER_SELECT = _L.Indexer.select
        _L.Indexer.select = _bridged_indexer_select
    return True


def uninstall_w0p1v2_indexer_bridge() -> None:
    """Restores original oMLX indexer hooks (for clean A/B comparisons in tests)."""
    global _ORIG_PACKED_INDEX_TOPK, _ORIG_INDEXER_SELECT
    from . import kernels as _K
    from . import language as _L

    if _ORIG_PACKED_INDEX_TOPK is not None:
        _K.packed_index_topk = _ORIG_PACKED_INDEX_TOPK
        _L.packed_index_topk = _ORIG_PACKED_INDEX_TOPK
        _ORIG_PACKED_INDEX_TOPK = None
    if _ORIG_INDEXER_SELECT is not None:
        _L.Indexer.select = _ORIG_INDEXER_SELECT
        _ORIG_INDEXER_SELECT = None
