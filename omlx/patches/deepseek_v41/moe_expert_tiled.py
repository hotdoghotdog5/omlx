# SPDX-License-Identifier: MIT
"""Zero-Xcode Gate 2 Expert-Tiled MoE Kernel for DeepSeek-V4.1 (oQ2.5e).

Drop-in module designed to move verbatim into:
    omlx/patches/deepseek_v41/moe_expert_tiled.py

Eliminates MLX's hardcoded `GatherQMM::eval_gpu` `B / E >= 4` cliff
(`mlx/backend/metal/quantized.cpp:2426` in MLX 0.32.5) and `BM = 32`
roofline overshoot by dispatching expert-ordered tiles via runtime
`mx.fast.metal_kernel` (ZERO Xcode / ZERO `.metallib` rebuilds):

  - `gather_mm_offsets`: GPU-only binary search computing expert boundaries
    `offsets[0..E]` (`int32`, `offsets[E] = M`) with zero host sync.
  - Tier 2A (`simd`): Expert-ordered multi-row SIMD kernel (`BM=8, BN=8`,
    64 threads) for affine 2-bit & 3-bit `group_size=64`, decoding each
    active expert's weights once per `<= 8` tokens.
  - Tier 2B (`nax`): Runtime Metal 4 NAX `mpp::tensor_ops::matmul2d`
    register-direct cooperative-tensor kernel (`BM=16, BN=64/32, BK=64`,
    0 bytes threadgroup memory, 0 barriers, 4-lane coalesced 2b/3b loads).
  - Tier 2B-tg (`nax_tg`): Threadgroup-staged `metal::tensor<threadgroup bfloat>`
    NAX variant (`BM=8/16, BN=32/64, LD=BK+8`) retained for ablation/fallback.

Environment variable:
    OMLX_V41_MOE_TILED_MODE = off | simd | nax | nax_tg | auto  (default: auto)
"""

from __future__ import annotations

import functools
import os
from typing import Optional

import mlx.core as mx

ENV_MODE_VAR = "OMLX_V41_MOE_TILED_MODE"
VALID_MODES = ("off", "simd", "nax", "nax_tg", "auto")

# Auto-mode crossover thresholds (calibrated on M5 Pro applegpu_g17s):
# For very small batches (M < 24, i.e. N_rows < 4 at K=6), stock gather_qmv
# has minimal dispatch overhead and almost no expert reuse (E_uniq ~ M).
# At M >= 24 (N_rows >= 4) and especially M >= 48 (N_rows >= 8), register-direct
# NAX BM=16 beats stock mx.gather_qmm both below AND above the B/E>=4 cliff.
AUTO_MIN_M_FOR_NAX_2B = 48  # N_rows >= 8 at K=6
AUTO_MIN_M_FOR_NAX_3B = 24  # N_rows >= 4 at K=6


def _auto_min_m(num_experts: int, bits: int) -> int:
    """Minimum routed-slot count M = N * topk for NAX BM=16 with compact active-tile table.

    Calibrated on cold-DRAM Apple M5 Ultra (applegpu_g17d, 40L DeepSeek-V4.1 oQ2.5e):
      - 3-bit w2: NAX beats stock gather_qmm starting at N=4 (M=24, -0.63ms.. -4.84ms).
      - 2-bit w1/w3: NAX beats stock gather_qmm starting at N=10..12 (M=60, -1.46ms.. -6.45ms).
    """
    if bits == 2:
        default_min = 60 if num_experts >= 128 else AUTO_MIN_M_FOR_NAX_2B
        env_min = os.environ.get("OMLX_V41_MOE_TILED_MIN_M_2B", "").strip()
        return int(env_min) if env_min.isdigit() else default_min
    default_min = 24 if num_experts >= 128 else AUTO_MIN_M_FOR_NAX_3B
    env_min = os.environ.get("OMLX_V41_MOE_TILED_MIN_M_3B", "").strip()
    return int(env_min) if env_min.isdigit() else default_min


def will_use_tiled(M: int, num_experts: int, bits: int, mode: str = "auto") -> bool:
    """Return True iff gather_qmm_o25e will dispatch a tiled kernel (needs offsets/tile_table)."""
    eff_mode = _resolve_mode(mode)
    if eff_mode == "off" or mx.default_device() == mx.cpu or bits not in (2, 3):
        return False
    if eff_mode == "auto":
        return M >= _auto_min_m(num_experts, bits)
    return True


def _resolve_mode(mode: str) -> str:
    m = mode.strip().lower()
    if m == "auto":
        env_m = os.environ.get(ENV_MODE_VAR, "auto").strip().lower()
        if env_m in VALID_MODES:
            m = env_m
    if m not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
    return m


# ---------------------------------------------------------------------------
# 1. GPU-only expert boundary offsets: gather_mm_offsets(s_idx, num_experts)
# ---------------------------------------------------------------------------

_OFFSETS_SOURCE = r"""
uint g = thread_position_in_grid.x;
int M = int(s_idx_shape[0]);
if (g >= uint(E)) {
    offsets[g] = M;
    return;
}
int lo = 0;
int hi = M;
while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (uint(s_idx[mid]) < g) {
        lo = mid + 1;
    } else {
        hi = mid;
    }
}
offsets[g] = lo;
"""


@functools.cache
def _offsets_kernel():
    return mx.fast.metal_kernel(
        name="o25e_gather_mm_offsets",
        input_names=["s_idx"],
        output_names=["offsets"],
        source=_OFFSETS_SOURCE,
    )


def gather_mm_offsets(s_idx: mx.array, num_experts: int) -> mx.array:
    """Compute sorted expert boundary offsets[0..num_experts] on GPU (zero host sync).

    For each expert g in [0, num_experts):
      offsets[g]     = first index in s_idx with s_idx[i] >= g
      offsets[g + 1] - offsets[g] = number of tokens routed to expert g
      offsets[num_experts] = M = s_idx.shape[0]
    """
    if s_idx.ndim != 1:
        raise ValueError(f"s_idx must be 1D, got shape {s_idx.shape}")
    if num_experts <= 0:
        raise ValueError(f"num_experts must be > 0, got {num_experts}")
    s_idx_c = mx.contiguous(s_idx)
    n_threads = num_experts + 1
    tg = min(256, ((n_threads + 31) // 32) * 32)
    (offsets,) = _offsets_kernel()(
        inputs=[s_idx_c],
        template=[("E", int(num_experts))],
        grid=(n_threads, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n_threads,)],
        output_dtypes=[mx.int32],
    )
    return offsets


_ACTIVE_TILES_SOURCE = r"""
const uint lane = thread_index_in_simdgroup;
int acc_tiles = 0;
for (int g_base = 0; g_base < E; g_base += 32) {
    const int g = g_base + int(lane);
    const int start = (g < E) ? offsets[g] : 0;
    const int end = (g < E) ? offsets[g + 1] : 0;
    const int cnt = end - start;
    const int nt = (cnt > 0) ? ((cnt + BM - 1) / BM) : 0;
    const int pref = simd_prefix_exclusive_sum(nt);
    const int total_chunk = simd_broadcast(pref + nt, 31);
    if (nt > 0) {
        const int base_idx = acc_tiles + pref;
        for (int k = 0; k < nt; ++k) {
            const int r = start + k * BM;
            const int bm_rows = min(BM, end - r);
            const int pos = 1 + (base_idx + k) * 3;
            tile_table[pos + 0] = g;
            tile_table[pos + 1] = r;
            tile_table[pos + 2] = bm_rows;
        }
    }
    acc_tiles += total_chunk;
}
if (lane == 0) {
    tile_table[0] = acc_tiles;
}
"""


@functools.cache
def _active_tiles_kernel():
    return mx.fast.metal_kernel(
        name="o25e_gather_mm_active_tiles",
        input_names=["offsets"],
        output_names=["tile_table"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_ACTIVE_TILES_SOURCE,
    )


def gather_mm_active_tiles(
    offsets: mx.array,
    num_experts: int,
    M: int,
    bm: int = 16,
) -> mx.array:
    """Build compact active-tile table on GPU (1-TG prefix sum, zero host sync).

    Layout of returned 1D int32 tensor (length 1 + max_tiles_m * 3):
      tile_table[0] = total_active_tiles
      tile_table[1 + t*3 + 0] = expert group id
      tile_table[1 + t*3 + 1] = starting row in sorted activations
      tile_table[1 + t*3 + 2] = row count in tile (1..bm)
    """
    max_tiles_m = max(1, min(int(M), (int(M) + int(num_experts) * (int(bm) - 1)) // int(bm)))
    (tile_table,) = _active_tiles_kernel()(
        inputs=[offsets],
        template=[("E", int(num_experts)), ("BM", int(bm))],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1 + max_tiles_m * 3,)],
        output_dtypes=[mx.int32],
    )
    return tile_table


# ---------------------------------------------------------------------------
# Shared Metal helper: SIMD-parallel schedule_row_tile<BM>
# ---------------------------------------------------------------------------

_SCHEDULE_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <int BM>
inline bool schedule_row_tile(
    const device int* offsets,
    int E,
    int tile_m,
    uint lane,
    thread int& out_group,
    thread int& out_y_row,
    thread int& out_tgp_bm) {
    int acc_tiles = 0;
    for (int g_base = 0; g_base < E; g_base += 32) {
        int g = g_base + int(lane);
        int cnt = (g < E) ? (offsets[g + 1] - offsets[g]) : 0;
        int tg = (cnt > 0) ? ((cnt + BM - 1) / BM) : 0;
        int pref = simd_prefix_inclusive_sum(tg);
        int total_in_chunk = simd_broadcast(pref, 31);
        if (tile_m < acc_tiles + total_in_chunk) {
            int local_target = tile_m - acc_tiles;
            bool ge = (pref > local_target) && (tg > 0);
            uint mask = uint(simd_vote::vote_t(simd_ballot(ge)));
            int win_lane = ctz(mask);
            int win_g = g_base + win_lane;
            int prev_tiles = (win_lane == 0) ? 0 : simd_broadcast(pref, win_lane - 1);
            int tile_within_expert = local_target - prev_tiles;
            int start = offsets[win_g];
            int end = offsets[win_g + 1];
            out_group = win_g;
            out_y_row = start + tile_within_expert * BM;
            out_tgp_bm = min(BM, end - out_y_row);
            return true;
        }
        acc_tiles += total_in_chunk;
    }
    return false;
}
"""


# ---------------------------------------------------------------------------
# 2. Tier 2A: Expert-Ordered Multi-Row SIMD Kernel (BM=8, BN=8, 64 threads)
#    Direct FMA dequantization (no dynamic thread-local LUT array -> zero spills)
# ---------------------------------------------------------------------------

_SIMD_SOURCE = r"""
constexpr int BM = 8;
constexpr int BN = 8;
constexpr int NR = 4; // output rows per simdgroup (2 simdgroups * 4 = 8)
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = (K * BITS) / 8;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);

if (tile_m >= tile_table[0]) {
    return;
}
const int _tpos = 1 + tile_m * 3;
const int group = tile_table[_tpos + 0];
const int y_row = tile_table[_tpos + 1];
const int tgp_bm = tile_table[_tpos + 2];

const int n0 = tile_n * BN + int(sg) * NR;

const device uchar* w_exp = (const device uchar*)w + ulong(group) * ulong(N_OUT) * ulong(K_BYTES);
const device bfloat* s_exp = scales + ulong(group) * ulong(N_OUT) * ulong(GROUPS);
const device bfloat* b_exp = biases + ulong(group) * ulong(N_OUT) * ulong(GROUPS);

float acc[NR][BM];
#pragma clang loop unroll(full)
for (int nr = 0; nr < NR; ++nr) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < BM; ++r) {
        acc[nr][r] = 0.0f;
    }
}

for (int k_base = 0; k_base < K; k_base += 256) {
    const int k_lane = k_base + int(lane) * 8;
    if (k_lane >= K) {
        break;
    }
    const int g = k_lane >> 6;

    float xv[BM][8];
    for (int r = 0; r < tgp_bm; ++r) {
        const device bfloat* xp = x + ulong(y_row + r) * ulong(K) + ulong(k_lane);
        const uint4 raw = *(const device uint4*)xp;
        const thread bfloat* bp = (const thread bfloat*)&raw;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            xv[r][i] = float(bp[i]);
        }
    }

    #pragma clang loop unroll(full)
    for (int nr = 0; nr < NR; ++nr) {
        const int n = n0 + nr;
        if (n >= N_OUT) {
            continue;
        }
        const float sc = float(s_exp[ulong(n) * ulong(GROUPS) + ulong(g)]);
        const float bi = float(b_exp[ulong(n) * ulong(GROUPS) + ulong(g)]);

        float wv[8];
        if (BITS == 2) {
            const device ushort* wp = (const device ushort*)(w_exp + ulong(n) * ulong(K_BYTES) + ulong(k_lane >> 2));
            const uint w16 = uint(*wp);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                wv[i] = float(bfloat(fma(sc, float((w16 >> (2 * i)) & 3u), bi)));
            }
        } else {
            const device uchar* bp = w_exp + ulong(n) * ulong(K_BYTES) + ulong(k_lane >> 3) * 3ul;
            const uint w24 = uint(bp[0]) | (uint(bp[1]) << 8) | (uint(bp[2]) << 16);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                wv[i] = float(bfloat(fma(sc, float((w24 >> (3 * i)) & 7u), bi)));
            }
        }

        for (int r = 0; r < tgp_bm; ++r) {
            float dot = acc[nr][r];
            dot = fma(xv[r][0], wv[0], dot);
            dot = fma(xv[r][1], wv[1], dot);
            dot = fma(xv[r][2], wv[2], dot);
            dot = fma(xv[r][3], wv[3], dot);
            dot = fma(xv[r][4], wv[4], dot);
            dot = fma(xv[r][5], wv[5], dot);
            dot = fma(xv[r][6], wv[6], dot);
            dot = fma(xv[r][7], wv[7], dot);
            acc[nr][r] = dot;
        }
    }
}

#pragma clang loop unroll(full)
for (int nr = 0; nr < NR; ++nr) {
    const int n = n0 + nr;
    if (n >= N_OUT) {
        continue;
    }
    for (int r = 0; r < tgp_bm; ++r) {
        float sum = simd_sum(acc[nr][r]);
        if (lane == 0) {
            y[ulong(y_row + r) * ulong(N_OUT) + ulong(n)] = bfloat(sum);
        }
    }
}
"""


@functools.cache
def _simd_kernel():
    return mx.fast.metal_kernel(
        name="o25e_moe_tiled_simd",
        input_names=["x", "w", "scales", "biases", "tile_table"],
        output_names=["y"],
        header=_SCHEDULE_HEADER,
        source=_SIMD_SOURCE,
    )


def _run_simd(
    s_x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    tile_table: mx.array,
    *,
    bits: int,
    E: int,
    N_out: int,
    K_in: int,
) -> mx.array:
    M = int(s_x_2d.shape[0])
    bm = 8
    bn = 8
    tiles_m = min(M, (M + E * (bm - 1)) // bm)
    tiles_n = (N_out + bn - 1) // bn
    (y_2d,) = _simd_kernel()(
        inputs=[s_x_2d, w, scales, biases, tile_table],
        template=[
            ("BITS", int(bits)),
            ("E", int(E)),
            ("N_OUT", int(N_out)),
            ("K", int(K_in)),
        ],
        grid=(tiles_n * 32, tiles_m * 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(M, N_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_2d


# ---------------------------------------------------------------------------
# 3. Tier 2B (Primary): Register-Direct Metal 4 NAX matmul2d Kernel
#    BM = 16, BN in {32, 64}, BK = 64 == group_size
#    ZERO threadgroup memory, ZERO barriers, 4-lane coalesced weight loads!
# ---------------------------------------------------------------------------

_NAX_REG_HEADER = (
    r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""
    + _SCHEDULE_HEADER.replace("#include <metal_stdlib>\n", "")
    + r"""
inline short2 nax_coord(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = ((qid & 4) | (short(lane >> 1) & 3));
    const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
    return short2{fn, fm};
}

inline void nax_mma_16x32x16(
    thread vec<float, 8>& Cn0,
    thread vec<float, 8>& Cn1,
    const thread vec<bfloat, 8>& A,
    const thread vec<bfloat, 8>& Bn0,
    const thread vec<bfloat, 8>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ct_a[i] = A[i];
        ct_b[i] = Bn0[i];
        ct_b[8 + i] = Bn1[i];
        ct_c[i] = Cn0[i];
        ct_c[8 + i] = Cn1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        Cn0[i] = ct_c[i];
        Cn1[i] = ct_c[8 + i];
    }
}
"""
)

_NAX_REG_SOURCE = r"""
constexpr int BM = 16;
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = (K * BITS) / 8;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int num_active_tiles = tile_table[0];
const int tile_m_stride = int(threadgroups_per_grid.y);
const short2 coord = nax_coord(lane);
const int fm = coord.y; // 0..7
const int fn = coord.x; // 0, 4, 8, 12
const int q4 = fn >> 2; // 0..3 (16-elem chunk within the 64-elem group)
const int n0 = tile_n * BN + int(sg) * 32;

for (int tile_m = int(threadgroup_position_in_grid.y); tile_m < num_active_tiles; tile_m += tile_m_stride) {
const int _tpos = 1 + tile_m * 3;
const int group = tile_table[_tpos + 0];
const int y_row = tile_table[_tpos + 1];
const int tgp_bm = tile_table[_tpos + 2];

const device uchar* w_exp = (const device uchar*)w + ulong(group) * ulong(N_OUT) * ulong(K_BYTES);
const device bfloat* s_exp = scales + ulong(group) * ulong(N_OUT) * ulong(GROUPS);
const device bfloat* b_exp = biases + ulong(group) * ulong(N_OUT) * ulong(GROUPS);

const device uchar* wrow[2][2];
const device bfloat* srow[2][2];
const device bfloat* brow[2][2];
#pragma clang loop unroll(full)
for (int f = 0; f < 2; ++f) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int n = min(n0 + 16 * f + fm + 8 * i, N_OUT - 1);
        wrow[f][i] = w_exp + ulong(n) * ulong(K_BYTES) + ulong(2 * BITS * q4);
        srow[f][i] = s_exp + ulong(n) * ulong(GROUPS);
        brow[f][i] = b_exp + ulong(n) * ulong(GROUPS);
    }
}

const device bfloat* xrow[2];
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
    const int r = min(fm + 8 * i, tgp_bm - 1);
    xrow[i] = x + ulong(y_row + r) * ulong(K) + ulong(16 * q4);
}

vec<float, 8> acc0 = vec<float, 8>(0.0f);
vec<float, 8> acc1 = vec<float, 8>(0.0f);

for (int g = 0; g < GROUPS; ++g) {
    uint wv0[2][2];
    uint wv1[2][2];
    float sc[2][2];
    float bi[2][2];
    #pragma clang loop unroll(full)
    for (int f = 0; f < 2; ++f) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const device uchar* p = wrow[f][i] + ulong(g) * ulong(8 * BITS);
            if (BITS == 2) {
                wv0[f][i] = *(const device uint*)p;
                wv1[f][i] = 0u;
            } else {
                const device ushort* hp = (const device ushort*)p;
                wv0[f][i] = uint(hp[0]) | (uint(hp[1]) << 16);
                wv1[f][i] = uint(hp[2]);
            }
            sc[f][i] = float(srow[f][i][g]);
            bi[f][i] = float(brow[f][i][g]);
        }
    }

    const device bfloat* xp0 = xrow[0] + ulong(g) * 64ul;
    const device bfloat* xp1 = xrow[1] + ulong(g) * 64ul;

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        vec<bfloat, 8> A;
        const device bfloat* p0 = xp0 + 4 * j;
        const device bfloat* p1 = xp1 + 4 * j;
        A[0] = p0[0]; A[1] = p0[1]; A[2] = p0[2]; A[3] = p0[3];
        A[4] = p1[0]; A[5] = p1[1]; A[6] = p1[2]; A[7] = p1[3];

        vec<bfloat, 8> B[2];
        #pragma clang loop unroll(full)
        for (int f = 0; f < 2; ++f) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    const int bit = BITS * (4 * j + c);
                    uint v;
                    if (BITS == 2) {
                        v = (wv0[f][i] >> bit) & 3u;
                    } else {
                        if (bit < 32) {
                            v = wv0[f][i] >> bit;
                            if (bit + 3 > 32) {
                                v |= wv1[f][i] << (32 - bit);
                            }
                        } else {
                            v = wv1[f][i] >> (bit - 32);
                        }
                        v &= 7u;
                    }
                    B[f][4 * i + c] = bfloat(fma(sc[f][i], float(v), bi[f][i]));
                }
            }
        }
        nax_mma_16x32x16(acc0, acc1, A, B[0], B[1]);
    }
}

#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
    const int r = fm + 8 * i;
    if (r < tgp_bm) {
        device bfloat* yp = y + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            if (n0 + fn + c < N_OUT) {
                yp[c] = bfloat(acc0[4 * i + c]);
            }
            if (n0 + 16 + fn + c < N_OUT) {
                yp[16 + c] = bfloat(acc1[4 * i + c]);
            }
        }
    }
}
}
"""


@functools.cache
def _nax_reg_kernel():
    return mx.fast.metal_kernel(
        name="o25e_moe_tiled_nax_reg",
        input_names=["x", "w", "scales", "biases", "tile_table"],
        output_names=["y"],
        header=_NAX_REG_HEADER,
        source=_NAX_REG_SOURCE,
    )


def _run_nax_reg(
    s_x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    tile_table: mx.array,
    *,
    bits: int,
    E: int,
    N_out: int,
    K_in: int,
    bn: int = 64,
) -> mx.array:
    if bn not in (32, 64):
        raise ValueError(f"nax_bn must be 32 or 64, got {bn}")
    M = int(s_x_2d.shape[0])
    bm = 16
    max_tiles_m = min(M, (M + E * (bm - 1)) // bm)
    tiles_m = min(max_tiles_m, max(32, (M + 2) // 3))
    tiles_n = (N_out + bn - 1) // bn
    (y_2d,) = _nax_reg_kernel()(
        inputs=[s_x_2d, w, scales, biases, tile_table],
        template=[
            ("BITS", int(bits)),
            ("BN", int(bn)),
            ("E", int(E)),
            ("N_OUT", int(N_out)),
            ("K", int(K_in)),
        ],
        grid=(tiles_n * bn, tiles_m, 1),
        threadgroup=(bn, 1, 1),
        output_shapes=[(M, N_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_2d


# ---------------------------------------------------------------------------
# 4. Tier 2B-tg (Ablation/Fallback): Threadgroup-Staged Metal 4 NAX matmul2d
#    Supports BM in {8, 16}, BN in {32, 64}, BK = 64, LD = BK + 8 (no LUT spill)
# ---------------------------------------------------------------------------

_NAX_TG_HEADER = (
    r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""
    + _SCHEDULE_HEADER.replace("#include <metal_stdlib>\n", "")
)

_NAX_TG_SOURCE = r"""
constexpr int BK = 64;
constexpr int LD = BK + 8;
constexpr int GROUPS = K / 64;
constexpr int K_WORDS = (K * BITS) / 32;

const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);

if (tile_m >= tile_table[0]) {
    return;
}
const int _tpos = 1 + tile_m * 3;
const int group = tile_table[_tpos + 0];
const int y_row = tile_table[_tpos + 1];
const int tgp_bm = tile_table[_tpos + 2];

const int n0 = tile_n * BN;
const int n_thr = n0 + int(tid);

threadgroup bfloat Xs[BM * LD];
threadgroup bfloat Ws[BN * LD];

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    BM, 32, BK, false, true, false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

auto tA = metal::tensor<threadgroup bfloat, metal::dextents<int, 2>, metal::tensor_inline>(
    Xs, metal::dextents<int, 2>(LD, BM));
auto tB = metal::tensor<threadgroup bfloat, metal::dextents<int, 2>, metal::tensor_inline>(
    Ws + sg * 32 * LD, metal::dextents<int, 2>(LD, 32));
auto sA = tA.slice<BK, BM>(0, 0);
auto sB = tB.slice<BK, 32>(0, 0);

auto ct_c = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
for (uint i = 0; i < ct_c.get_capacity(); ++i) {
    if (ct_c.is_valid_element(i)) {
        ct_c[i] = 0.0f;
    }
}

const device uint* w_row = w + (ulong(group) * ulong(N_OUT) + ulong(min(n_thr, N_OUT - 1))) * ulong(K_WORDS);
const device bfloat* s_row = scales + (ulong(group) * ulong(N_OUT) + ulong(min(n_thr, N_OUT - 1))) * ulong(GROUPS);
const device bfloat* b_row = biases + (ulong(group) * ulong(N_OUT) + ulong(min(n_thr, N_OUT - 1))) * ulong(GROUPS);
threadgroup bfloat* ws_dst = Ws + tid * LD;

for (int g = 0; g < GROUPS; ++g) {
    const int k_off = g * BK;
    for (uint idx = tid; idx < uint(BM * 8); idx += uint(BN)) {
        const int r = int(idx >> 3);
        const int c8 = int((idx & 7u) << 3);
        uint4 val = uint4(0u);
        if (r < tgp_bm) {
            val = *(const device uint4*)(x + ulong(y_row + r) * ulong(K) + ulong(k_off + c8));
        }
        *(threadgroup uint4*)(Xs + r * LD + c8) = val;
    }

    if (n_thr < N_OUT) {
        const float sc = float(s_row[g]);
        const float bi = float(b_row[g]);
        if (BITS == 2) {
            const uint4 w4 = *(const device uint4*)(w_row + ulong(g) * 4ul);
            const uint words[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma clang loop unroll(full)
            for (int wi = 0; wi < 4; ++wi) {
                const uint word = words[wi];
                const int base = wi * 16;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 16; ++i) {
                    ws_dst[base + i] = bfloat(fma(sc, float((word >> (2 * i)) & 3u), bi));
                }
            }
        } else {
            const device uint* wp = w_row + ulong(g) * 6ul;
            #pragma clang loop unroll(full)
            for (int hi = 0; hi < 2; ++hi) {
                const uint u0 = wp[hi * 3 + 0];
                const uint u1 = wp[hi * 3 + 1];
                const uint u2 = wp[hi * 3 + 2];
                const uint v[4] = {u0, (u0 >> 24) | (u1 << 8), (u1 >> 16) | (u2 << 16), u2 >> 8};
                const int hbase = hi * 32;
                #pragma clang loop unroll(full)
                for (int q = 0; q < 4; ++q) {
                    const uint w24 = v[q];
                    const int base = hbase + q * 8;
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) {
                        ws_dst[base + j] = bfloat(fma(sc, float((w24 >> (3 * j)) & 7u), bi));
                    }
                }
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            *(threadgroup uint4*)(ws_dst + i * 8) = uint4(0u);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(sA, sB, ct_c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

for (uint i = 0; i < ct_c.get_capacity(); ++i) {
    if (ct_c.is_valid_element(i)) {
        auto coord = ct_c.get_multidimensional_index(i);
        const int col = n0 + int(sg) * 32 + int(coord[0]);
        const int row = int(coord[1]);
        if (row < tgp_bm && col < N_OUT) {
            y[ulong(y_row + row) * ulong(N_OUT) + ulong(col)] = bfloat(ct_c[i]);
        }
    }
}
"""


@functools.cache
def _nax_tg_kernel():
    return mx.fast.metal_kernel(
        name="o25e_moe_tiled_nax_tg",
        input_names=["x", "w", "scales", "biases", "tile_table"],
        output_names=["y"],
        header=_NAX_TG_HEADER,
        source=_NAX_TG_SOURCE,
    )


def _run_nax_tg(
    s_x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    tile_table: mx.array,
    *,
    bits: int,
    E: int,
    N_out: int,
    K_in: int,
    bm: int = 16,
    bn: int = 64,
) -> mx.array:
    if bm not in (8, 16):
        raise ValueError(f"nax_bm must be 8 or 16, got {bm}")
    if bn not in (32, 64):
        raise ValueError(f"nax_bn must be 32 or 64, got {bn}")
    M = int(s_x_2d.shape[0])
    tiles_m = min(M, (M + E * (bm - 1)) // bm)
    tiles_n = (N_out + bn - 1) // bn
    (y_2d,) = _nax_tg_kernel()(
        inputs=[s_x_2d, w, scales, biases, tile_table],
        template=[
            ("BITS", int(bits)),
            ("BM", int(bm)),
            ("BN", int(bn)),
            ("E", int(E)),
            ("N_OUT", int(N_out)),
            ("K", int(K_in)),
        ],
        grid=(tiles_n * bn, tiles_m, 1),
        threadgroup=(bn, 1, 1),
        output_shapes=[(M, N_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_2d


# ---------------------------------------------------------------------------
# 5. Public drop-in API: gather_qmm_o25e
# ---------------------------------------------------------------------------

def gather_qmm_o25e(
    s_x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    s_idx: mx.array,
    *,
    bits: int,
    group_size: int = 64,
    mode: str = "auto",
    offsets: Optional[mx.array] = None,
    tile_table: Optional[mx.array] = None,
    nax_bm: Optional[int] = None,
    nax_bn: Optional[int] = None,
) -> mx.array:
    """Drop-in replacement for `mx.gather_qmm(s_x, w, scales, biases, rhs_indices=s_idx,
    transpose=True, group_size=64, bits=bits, sorted_indices=True)`.

    Args:
        s_x: Sorted activations of exact 3D shape `(M, 1, K_in)` (bfloat16).
        w: Packed affine expert weights `(E, N_out, K_in * bits // 32)` (uint32).
        scales: Affine scales `(E, N_out, K_in // 64)` (bfloat16).
        biases: Affine biases `(E, N_out, K_in // 64)` (bfloat16).
        s_idx: Sorted 1D expert indices `(M,)` (uint32 or int32).
        bits: Affine quantization bit-width (2 or 3).
        group_size: Affine group size (must be 64 for tiled kernels).
        mode: One of 'off', 'simd', 'nax', 'nax_tg', 'auto'
              (env OMLX_V41_MOE_TILED_MODE overrides 'auto').
        offsets: Optional precomputed `gather_mm_offsets(s_idx, E)` to reuse across w1/w3/w2.
        nax_bm: Optional NAX M-tile size override (8 routes to nax_tg; 16 uses register-direct nax).
        nax_bn: Optional NAX N-tile size override (32 or 64; default 64).

    Returns:
        Output tensor of exact shape `(M, 1, N_out)` and dtype `s_x.dtype`.
    """
    if s_x.ndim != 3 or s_x.shape[1] != 1:
        raise ValueError(
            f"s_x must have exact 3D shape (M, 1, K_in) to prevent broadcast bugs; got {s_x.shape}"
        )
    if s_idx.ndim != 1 or s_idx.shape[0] != s_x.shape[0]:
        raise ValueError(
            f"s_idx must be 1D of length M={s_x.shape[0]}; got {s_idx.shape}"
        )
    if w.ndim != 3:
        raise ValueError(f"w must be 3D (E, N_out, K_words); got {w.shape}")

    M = int(s_x.shape[0])
    K_in = int(s_x.shape[2])
    E = int(w.shape[0])
    N_out = int(w.shape[1])

    eff_mode = _resolve_mode(mode)

    supported = (
        eff_mode != "off"
        and M > 0
        and bits in (2, 3)
        and group_size == 64
        and K_in % 64 == 0
        and s_x.dtype == mx.bfloat16
        and scales.dtype == mx.bfloat16
        and biases.dtype == mx.bfloat16
    )
    if not supported:
        return mx.gather_qmm(
            s_x,
            w,
            scales,
            biases,
            rhs_indices=s_idx,
            transpose=True,
            group_size=group_size,
            bits=bits,
            sorted_indices=True,
        )

    if eff_mode == "auto":
        min_m = _auto_min_m(E, bits)
        if M < min_m:
            return mx.gather_qmm(
                s_x,
                w,
                scales,
                biases,
                rhs_indices=s_idx,
                transpose=True,
                group_size=group_size,
                bits=bits,
                sorted_indices=True,
            )
        eff_mode = "nax"

    bm_eff = 8 if (eff_mode == "simd" or nax_bm == 8) else 16
    if tile_table is None or bm_eff != 16:
        if offsets is None:
            offsets = gather_mm_offsets(s_idx, E)
        tile_table_eff = gather_mm_active_tiles(offsets, E, M, bm=bm_eff)
    else:
        tile_table_eff = tile_table

    s_x_2d = mx.contiguous(s_x.reshape(M, K_in))
    w_c = mx.contiguous(w)
    s_c = mx.contiguous(scales)
    b_c = mx.contiguous(biases)

    if eff_mode == "simd":
        y_2d = _run_simd(
            s_x_2d, w_c, s_c, b_c, tile_table_eff, bits=bits, E=E, N_out=N_out, K_in=K_in
        )
    elif eff_mode == "nax_tg" or nax_bm == 8:
        bn = nax_bn if nax_bn is not None else 64
        y_2d = _run_nax_tg(
            s_x_2d, w_c, s_c, b_c, tile_table_eff, bits=bits, E=E, N_out=N_out, K_in=K_in, bm=bm_eff, bn=bn
        )
    else:
        bn = nax_bn if nax_bn is not None else 64
        y_2d = _run_nax_reg(
            s_x_2d, w_c, s_c, b_c, tile_table_eff, bits=bits, E=E, N_out=N_out, K_in=K_in, bn=bn
        )

    return y_2d.reshape(M, 1, N_out)


# ---------------------------------------------------------------------------
# 6. Fused NAX w1+w3+SwiGLU+w_sorted+act_quant (direct tok_idx, 2-bit & 3-bit)
#    and Split-K Lean NAX 3-bit w2 (BN=32, KS=2 -> 856-872 GB/s on M5 Ultra)
# ---------------------------------------------------------------------------

_FUSED_NAX_HDR = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline short2 v41_nax_coord(uint lane) {
    const short qid = short(lane >> 2);
    const short fm = ((qid & 4) | (short(lane >> 1) & 3));
    const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
    return short2{fn, fm};
}

inline void v41_nax_mma_16x32x16(
    thread vec<float, 8>& Cn0,
    thread vec<float, 8>& Cn1,
    const thread vec<bfloat, 8>& A,
    const thread vec<bfloat, 8>& Bn0,
    const thread vec<bfloat, 8>& Bn1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ct_a[i] = A[i];
        ct_b[i] = Bn0[i];
        ct_b[8 + i] = Bn1[i];
        ct_c[i] = Cn0[i];
        ct_c[8 + i] = Cn1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        Cn0[i] = ct_c[i];
        Cn1[i] = ct_c[8 + i];
    }
}

inline uint v41_ext3_safe(uint lo, uint hi, int bit) {
    if (bit <= 29) {
        return (lo >> uint(bit)) & 7u;
    } else if (bit == 30) {
        return ((lo >> 30u) | (hi << 2u)) & 7u;
    } else if (bit == 31) {
        return ((lo >> 31u) | (hi << 1u)) & 7u;
    } else {
        return (hi >> uint(bit - 32)) & 7u;
    }
}

inline float v41_act_scale_f(float amax) {
    const uint b = as_type<uint>(amax * (1.0f / 448.0f));
    const int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    return as_type<float>(uint(e + 127) << 23);
}

inline float v41_round_e4m3_f(float v) {
    const float a = abs(v);
    const int step_e = max(int((as_type<uint>(a) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step = as_type<float>(uint(step_e + 127) << 23);
    const float q = min(rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}

inline bfloat v41_act_quant_bf16(float x, float s) {
    return bfloat(v41_round_e4m3_f(clamp(x / s, -448.0f, 448.0f)) * s);
}
"""

_FUSED_W13_DIRECT_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = (K * BITS) / 8;
constexpr int N_TILES = N_OUT / 32;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint is_w3 = (KS == 1) ? sg : (sg >> 1);
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);
const int num_active = tile_table[0];
const int total_work = num_active * N_TILES;
const int wid_stride = int(threadgroups_per_grid.x);

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;

threadgroup float tg_g[16 * 32];
threadgroup float tg_u[16 * 32];

const int g_start = (KS == 1) ? 0 : int(ks_id) * (GROUPS / 2);
const int g_end   = (KS == 1) ? GROUPS : ((ks_id == 0) ? (GROUPS / 2) : GROUPS);
const float lim = swiglu_lim[0];

for (int wid = int(threadgroup_position_in_grid.x); wid < total_work; wid += wid_stride) {
    const int tile_m = wid / N_TILES;
    const int tile_n = wid - tile_m * N_TILES;
    const int n0 = tile_n * 32;
    const int n_00 = n0 + fm;
    const int n_01 = n0 + fm + 8;
    const int n_10 = n0 + 16 + fm;
    const int n_11 = n0 + 16 + fm + 8;
    const int tpos = 1 + tile_m * 3;
    const int group = tile_table[tpos + 0];
    const int y_row = tile_table[tpos + 1];
    const int tgp_bm = tile_table[tpos + 2];
    const bool has_hi = (tgp_bm > 8);

    const ulong exp_w_off = ulong(group) * ulong(N_OUT) * ulong(K_BYTES);
    const ulong exp_s_off = ulong(group) * ulong(N_OUT) * ulong(GROUPS);
    const device uchar* w_exp = ((is_w3 == 0) ? (const device uchar*)w1 : (const device uchar*)w3) + exp_w_off;
    const device bfloat* s_exp = ((is_w3 == 0) ? s1 : s3) + exp_s_off;
    const device bfloat* b_exp = ((is_w3 == 0) ? b1 : b3) + exp_s_off;

    const int r0 = min(fm, tgp_bm - 1);
    const int r1 = min(fm + 8, tgp_bm - 1);
    const device bfloat* xrow0 = x + ulong(tok_idx[y_row + r0]) * ulong(K) + ulong(16 * q4);
    const device bfloat* xrow1 = has_hi ? (x + ulong(tok_idx[y_row + r1]) * ulong(K) + ulong(16 * q4)) : xrow0;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    const ulong w_off_q = ulong(2 * BITS * q4);
    const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
    const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
    const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
    const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

    if (BITS == 2 && (GROUPS % (2 * KS) == 0)) {
        for (int g = g_start; g < g_end; g += 2) {
            const ulong g_w0 = ulong(g) * 16ul;
            const ulong g_w1 = g_w0 + 16ul;
            const uint w00a = *(const device uint*)(w_exp + w_off00 + g_w0);
            const uint w01a = *(const device uint*)(w_exp + w_off01 + g_w0);
            const uint w10a = *(const device uint*)(w_exp + w_off10 + g_w0);
            const uint w11a = *(const device uint*)(w_exp + w_off11 + g_w0);
            const uint w00b = *(const device uint*)(w_exp + w_off00 + g_w1);
            const uint w01b = *(const device uint*)(w_exp + w_off01 + g_w1);
            const uint w10b = *(const device uint*)(w_exp + w_off10 + g_w1);
            const uint w11b = *(const device uint*)(w_exp + w_off11 + g_w1);

            const packed_bfloat2 s00 = *(const device packed_bfloat2*)(s_exp + ulong(n_00) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i00 = *(const device packed_bfloat2*)(b_exp + ulong(n_00) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s01 = *(const device packed_bfloat2*)(s_exp + ulong(n_01) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i01 = *(const device packed_bfloat2*)(b_exp + ulong(n_01) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s10 = *(const device packed_bfloat2*)(s_exp + ulong(n_10) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i10 = *(const device packed_bfloat2*)(b_exp + ulong(n_10) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s11 = *(const device packed_bfloat2*)(s_exp + ulong(n_11) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i11 = *(const device packed_bfloat2*)(b_exp + ulong(n_11) * ulong(GROUPS) + ulong(g));

            #pragma clang loop unroll(full)
            for (int sub = 0; sub < 2; ++sub) {
                const uint w00_0 = (sub == 0) ? w00a : w00b;
                const uint w01_0 = (sub == 0) ? w01a : w01b;
                const uint w10_0 = (sub == 0) ? w10a : w10b;
                const uint w11_0 = (sub == 0) ? w11a : w11b;
                const float sc00 = float(s00[sub]), bi00 = float(i00[sub]);
                const float sc01 = float(s01[sub]), bi01 = float(i01[sub]);
                const float sc10 = float(s10[sub]), bi10 = float(i10[sub]);
                const float sc11 = float(s11[sub]), bi11 = float(i11[sub]);

                const device bfloat* xp0 = xrow0 + ulong(g + sub) * 64ul;
                const device bfloat* xp1 = xrow1 + ulong(g + sub) * 64ul;
                const uint4 x0_01 = *(const device uint4*)(xp0);
                const uint4 x0_23 = *(const device uint4*)(xp0 + 8);
                const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
                const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
                const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
                const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};

                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    vec<bfloat, 8> A, B0, B1;
                    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                    const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                    A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                    A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) {
                        const int bit = 2 * (4 * j + c);
                        B0[c]     = bfloat(fma(sc00, float((w00_0 >> bit) & 3u), bi00));
                        B0[4 + c] = bfloat(fma(sc01, float((w01_0 >> bit) & 3u), bi01));
                        B1[c]     = bfloat(fma(sc10, float((w10_0 >> bit) & 3u), bi10));
                        B1[4 + c] = bfloat(fma(sc11, float((w11_0 >> bit) & 3u), bi11));
                    }
                    v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
                }
            }
        }
    } else {
        for (int g = g_start; g < g_end; ++g) {
            const ulong g_w = ulong(g) * ulong(8 * BITS);
            uint w00_0, w01_0, w10_0, w11_0;
            uint w00_1 = 0u, w01_1 = 0u, w10_1 = 0u, w11_1 = 0u;
            if (BITS == 2) {
                w00_0 = *(const device uint*)(w_exp + w_off00 + g_w);
                w01_0 = *(const device uint*)(w_exp + w_off01 + g_w);
                w10_0 = *(const device uint*)(w_exp + w_off10 + g_w);
                w11_0 = *(const device uint*)(w_exp + w_off11 + g_w);
            } else {
                const device ushort* h00 = (const device ushort*)(w_exp + w_off00 + g_w);
                const device ushort* h01 = (const device ushort*)(w_exp + w_off01 + g_w);
                const device ushort* h10 = (const device ushort*)(w_exp + w_off10 + g_w);
                const device ushort* h11 = (const device ushort*)(w_exp + w_off11 + g_w);
                w00_0 = uint(h00[0]) | (uint(h00[1]) << 16); w00_1 = uint(h00[2]);
                w01_0 = uint(h01[0]) | (uint(h01[1]) << 16); w01_1 = uint(h01[2]);
                w10_0 = uint(h10[0]) | (uint(h10[1]) << 16); w10_1 = uint(h10[2]);
                w11_0 = uint(h11[0]) | (uint(h11[1]) << 16); w11_1 = uint(h11[2]);
            }

            const float sc00 = float(s_exp[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
            const float bi00 = float(b_exp[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
            const float sc01 = float(s_exp[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
            const float bi01 = float(b_exp[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
            const float sc10 = float(s_exp[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
            const float bi10 = float(b_exp[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
            const float sc11 = float(s_exp[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
            const float bi11 = float(b_exp[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

            const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
            const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
            const uint4 x0_01 = *(const device uint4*)(xp0);
            const uint4 x0_23 = *(const device uint4*)(xp0 + 8);
            const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
            const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
            const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
            const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};

            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                vec<bfloat, 8> A, B0, B1;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    const int bit = BITS * (4 * j + c);
                    uint v00, v01, v10, v11;
                    if (BITS == 2) {
                        v00 = (w00_0 >> bit) & 3u;
                        v01 = (w01_0 >> bit) & 3u;
                        v10 = (w10_0 >> bit) & 3u;
                        v11 = (w11_0 >> bit) & 3u;
                    } else {
                        v00 = v41_ext3_safe(w00_0, w00_1, bit);
                        v01 = v41_ext3_safe(w01_0, w01_1, bit);
                        v10 = v41_ext3_safe(w10_0, w10_1, bit);
                        v11 = v41_ext3_safe(w11_0, w11_1, bit);
                    }
                    B0[c]     = bfloat(fma(sc00, float(v00), bi00));
                    B0[4 + c] = bfloat(fma(sc01, float(v01), bi01));
                    B1[c]     = bfloat(fma(sc10, float(v10), bi10));
                    B1[4 + c] = bfloat(fma(sc11, float(v11), bi11));
                }
                v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
            }
        }
    }

    threadgroup float* dst = (is_w3 == 0) ? tg_g : tg_u;
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < tgp_bm) {
                threadgroup float* rp = dst + r * 32 + fn;
                rp[0]  = float(bfloat(acc0[4*i+0])); rp[1]  = float(bfloat(acc0[4*i+1]));
                rp[2]  = float(bfloat(acc0[4*i+2])); rp[3]  = float(bfloat(acc0[4*i+3]));
                rp[16] = float(bfloat(acc1[4*i+0])); rp[17] = float(bfloat(acc1[4*i+1]));
                rp[18] = float(bfloat(acc1[4*i+2])); rp[19] = float(bfloat(acc1[4*i+3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (ks_id == 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = acc0[4*i+0]; rp[1]  = acc0[4*i+1];
                    rp[2]  = acc0[4*i+2]; rp[3]  = acc0[4*i+3];
                    rp[16] = acc1[4*i+0]; rp[17] = acc1[4*i+1];
                    rp[18] = acc1[4*i+2]; rp[19] = acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = float(bfloat(acc0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(acc0[4*i+1] + rp[1]));
                    rp[2]  = float(bfloat(acc0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(acc0[4*i+3] + rp[3]));
                    rp[16] = float(bfloat(acc1[4*i+0] + rp[16])); rp[17] = float(bfloat(acc1[4*i+1] + rp[17]));
                    rp[18] = float(bfloat(acc1[4*i+2] + rp[18])); rp[19] = float(bfloat(acc1[4*i+3] + rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sgs = (KS == 1) ? 2 : 4;
    for (int r = int(sg); r < tgp_bm; r += n_sgs) {
        float gv = tg_g[r * 32 + int(lane)];
        float uv = tg_u[r * 32 + int(lane)];
        if (lim > 0.0f) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        const float sw = (gv / (1.0f + exp(-gv))) * uv;
        const float wt = float(w_sorted[y_row + r]);
        const float v = float(bfloat(sw * wt));
        const float sc = v41_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        out[ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(v, sc);
    }
    if (wid + wid_stride < total_work) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_LEAN_W2_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = (K * BITS) / 8;
constexpr int N_TILES = N_OUT / BN;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int num_active = tile_table[0];
const int total_work = num_active * N_TILES;
const int wid_stride = int(threadgroups_per_grid.x);

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const uint n_sg = (KS == 1) ? sg : (sg >> 1);
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);

threadgroup float red[2 * 16 * 32];

const int g_start = (KS == 1) ? 0 : (int(ks_id) * (GROUPS / 2));
const int g_end   = (KS == 1) ? GROUPS : ((ks_id == 0) ? (GROUPS / 2) : GROUPS);

for (int wid = int(threadgroup_position_in_grid.x); wid < total_work; wid += wid_stride) {
    const int tile_m = wid / N_TILES;
    const int tile_n = wid - tile_m * N_TILES;
    const int n0 = tile_n * BN + int(n_sg) * 32;
    const int n_00 = n0 + fm;
    const int n_01 = n0 + fm + 8;
    const int n_10 = n0 + 16 + fm;
    const int n_11 = n0 + 16 + fm + 8;

    const int tpos = 1 + tile_m * 3;
    const int group = tile_table[tpos + 0];
    const int y_row = tile_table[tpos + 1];
    const int tgp_bm = tile_table[tpos + 2];
    const bool has_hi = (tgp_bm > 8);

    const device uchar* w_exp = (const device uchar*)w + ulong(group) * ulong(N_OUT) * ulong(K_BYTES);
    const device bfloat* s_exp = scales + ulong(group) * ulong(N_OUT) * ulong(GROUPS);
    const device bfloat* b_exp = biases + ulong(group) * ulong(N_OUT) * ulong(GROUPS);

    const int r0 = min(fm, tgp_bm - 1);
    const int r1 = min(fm + 8, tgp_bm - 1);
    const device bfloat* xrow0 = x + ulong(y_row + r0) * ulong(K) + ulong(16 * q4);
    const device bfloat* xrow1 = has_hi ? (x + ulong(y_row + r1) * ulong(K) + ulong(16 * q4)) : xrow0;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    const ulong w_off_q = ulong(2 * BITS * q4);
    const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
    const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
    const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
    const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

    if (BITS == 3 && (GROUPS % (2 * KS) == 0)) {
        for (int g = g_start; g < g_end; g += 2) {
            const ulong g_w0 = ulong(g) * 24ul;
            const ulong g_w1 = g_w0 + 24ul;
            const device ushort* h00a = (const device ushort*)(w_exp + w_off00 + g_w0);
            const device ushort* h01a = (const device ushort*)(w_exp + w_off01 + g_w0);
            const device ushort* h10a = (const device ushort*)(w_exp + w_off10 + g_w0);
            const device ushort* h11a = (const device ushort*)(w_exp + w_off11 + g_w0);
            const uint w00a = uint(h00a[0]) | (uint(h00a[1]) << 16), w00a1 = uint(h00a[2]);
            const uint w01a = uint(h01a[0]) | (uint(h01a[1]) << 16), w01a1 = uint(h01a[2]);
            const uint w10a = uint(h10a[0]) | (uint(h10a[1]) << 16), w10a1 = uint(h10a[2]);
            const uint w11a = uint(h11a[0]) | (uint(h11a[1]) << 16), w11a1 = uint(h11a[2]);

            const device ushort* h00b = (const device ushort*)(w_exp + w_off00 + g_w1);
            const device ushort* h01b = (const device ushort*)(w_exp + w_off01 + g_w1);
            const device ushort* h10b = (const device ushort*)(w_exp + w_off10 + g_w1);
            const device ushort* h11b = (const device ushort*)(w_exp + w_off11 + g_w1);
            const uint w00b = uint(h00b[0]) | (uint(h00b[1]) << 16), w00b1 = uint(h00b[2]);
            const uint w01b = uint(h01b[0]) | (uint(h01b[1]) << 16), w01b1 = uint(h01b[2]);
            const uint w10b = uint(h10b[0]) | (uint(h10b[1]) << 16), w10b1 = uint(h10b[2]);
            const uint w11b = uint(h11b[0]) | (uint(h11b[1]) << 16), w11b1 = uint(h11b[2]);

            const packed_bfloat2 s00 = *(const device packed_bfloat2*)(s_exp + ulong(n_00) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i00 = *(const device packed_bfloat2*)(b_exp + ulong(n_00) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s01 = *(const device packed_bfloat2*)(s_exp + ulong(n_01) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i01 = *(const device packed_bfloat2*)(b_exp + ulong(n_01) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s10 = *(const device packed_bfloat2*)(s_exp + ulong(n_10) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i10 = *(const device packed_bfloat2*)(b_exp + ulong(n_10) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s11 = *(const device packed_bfloat2*)(s_exp + ulong(n_11) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i11 = *(const device packed_bfloat2*)(b_exp + ulong(n_11) * ulong(GROUPS) + ulong(g));

            #pragma clang loop unroll(full)
            for (int sub = 0; sub < 2; ++sub) {
                const uint w00_0 = (sub == 0) ? w00a : w00b, w00_1 = (sub == 0) ? w00a1 : w00b1;
                const uint w01_0 = (sub == 0) ? w01a : w01b, w01_1 = (sub == 0) ? w01a1 : w01b1;
                const uint w10_0 = (sub == 0) ? w10a : w10b, w10_1 = (sub == 0) ? w10a1 : w10b1;
                const uint w11_0 = (sub == 0) ? w11a : w11b, w11_1 = (sub == 0) ? w11a1 : w11b1;
                const float sc00 = float(s00[sub]), bi00 = float(i00[sub]);
                const float sc01 = float(s01[sub]), bi01 = float(i01[sub]);
                const float sc10 = float(s10[sub]), bi10 = float(i10[sub]);
                const float sc11 = float(s11[sub]), bi11 = float(i11[sub]);

                const device bfloat* xp0 = xrow0 + ulong(g + sub) * 64ul;
                const device bfloat* xp1 = xrow1 + ulong(g + sub) * 64ul;
                const uint4 x0_01 = *(const device uint4*)(xp0);
                const uint4 x0_23 = *(const device uint4*)(xp0 + 8);
                const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
                const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
                const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
                const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};

                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    vec<bfloat, 8> A, B0, B1;
                    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                    const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                    A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                    A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) {
                        const int bit = 3 * (4 * j + c);
                        B0[c]     = bfloat(fma(sc00, float(v41_ext3_safe(w00_0, w00_1, bit)), bi00));
                        B0[4 + c] = bfloat(fma(sc01, float(v41_ext3_safe(w01_0, w01_1, bit)), bi01));
                        B1[c]     = bfloat(fma(sc10, float(v41_ext3_safe(w10_0, w10_1, bit)), bi10));
                        B1[4 + c] = bfloat(fma(sc11, float(v41_ext3_safe(w11_0, w11_1, bit)), bi11));
                    }
                    v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
                }
            }
        }
    } else if (BITS == 2 && (GROUPS % (2 * KS) == 0)) {
        for (int g = g_start; g < g_end; g += 2) {
            const ulong g_w0 = ulong(g) * 16ul;
            const ulong g_w1 = g_w0 + 16ul;
            const uint w00a = *(const device uint*)(w_exp + w_off00 + g_w0);
            const uint w01a = *(const device uint*)(w_exp + w_off01 + g_w0);
            const uint w10a = *(const device uint*)(w_exp + w_off10 + g_w0);
            const uint w11a = *(const device uint*)(w_exp + w_off11 + g_w0);
            const uint w00b = *(const device uint*)(w_exp + w_off00 + g_w1);
            const uint w01b = *(const device uint*)(w_exp + w_off01 + g_w1);
            const uint w10b = *(const device uint*)(w_exp + w_off10 + g_w1);
            const uint w11b = *(const device uint*)(w_exp + w_off11 + g_w1);

            const packed_bfloat2 s00 = *(const device packed_bfloat2*)(s_exp + ulong(n_00) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i00 = *(const device packed_bfloat2*)(b_exp + ulong(n_00) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s01 = *(const device packed_bfloat2*)(s_exp + ulong(n_01) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i01 = *(const device packed_bfloat2*)(b_exp + ulong(n_01) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s10 = *(const device packed_bfloat2*)(s_exp + ulong(n_10) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i10 = *(const device packed_bfloat2*)(b_exp + ulong(n_10) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 s11 = *(const device packed_bfloat2*)(s_exp + ulong(n_11) * ulong(GROUPS) + ulong(g));
            const packed_bfloat2 i11 = *(const device packed_bfloat2*)(b_exp + ulong(n_11) * ulong(GROUPS) + ulong(g));

            #pragma clang loop unroll(full)
            for (int sub = 0; sub < 2; ++sub) {
                const uint p00 = (sub == 0) ? w00a : w00b;
                const uint p01 = (sub == 0) ? w01a : w01b;
                const uint p10 = (sub == 0) ? w10a : w10b;
                const uint p11 = (sub == 0) ? w11a : w11b;
                const float sc00 = float(s00[sub]), bi00 = float(i00[sub]);
                const float sc01 = float(s01[sub]), bi01 = float(i01[sub]);
                const float sc10 = float(s10[sub]), bi10 = float(i10[sub]);
                const float sc11 = float(s11[sub]), bi11 = float(i11[sub]);

                const device bfloat* xp0 = xrow0 + ulong(g + sub) * 64ul;
                const device bfloat* xp1 = xrow1 + ulong(g + sub) * 64ul;
                const uint4 x0_01 = *(const device uint4*)(xp0);
                const uint4 x0_23 = *(const device uint4*)(xp0 + 8);
                const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
                const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
                const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
                const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};

                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    vec<bfloat, 8> A, B0, B1;
                    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                    const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                    A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                    A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) {
                        const int bit = 2 * (4 * j + c);
                        B0[c]     = bfloat(fma(sc00, float((p00 >> bit) & 3u), bi00));
                        B0[4 + c] = bfloat(fma(sc01, float((p01 >> bit) & 3u), bi01));
                        B1[c]     = bfloat(fma(sc10, float((p10 >> bit) & 3u), bi10));
                        B1[4 + c] = bfloat(fma(sc11, float((p11 >> bit) & 3u), bi11));
                    }
                    v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
                }
            }
        }
    } else {
        for (int g = g_start; g < g_end; ++g) {
            const ulong g_w = ulong(g) * ulong(8 * BITS);
            uint w00_0, w01_0, w10_0, w11_0;
            uint w00_1 = 0u, w01_1 = 0u, w10_1 = 0u, w11_1 = 0u;
            if (BITS == 2) {
                w00_0 = *(const device uint*)(w_exp + w_off00 + g_w);
                w01_0 = *(const device uint*)(w_exp + w_off01 + g_w);
                w10_0 = *(const device uint*)(w_exp + w_off10 + g_w);
                w11_0 = *(const device uint*)(w_exp + w_off11 + g_w);
            } else {
                const device ushort* h00 = (const device ushort*)(w_exp + w_off00 + g_w);
                const device ushort* h01 = (const device ushort*)(w_exp + w_off01 + g_w);
                const device ushort* h10 = (const device ushort*)(w_exp + w_off10 + g_w);
                const device ushort* h11 = (const device ushort*)(w_exp + w_off11 + g_w);
                w00_0 = uint(h00[0]) | (uint(h00[1]) << 16); w00_1 = uint(h00[2]);
                w01_0 = uint(h01[0]) | (uint(h01[1]) << 16); w01_1 = uint(h01[2]);
                w10_0 = uint(h10[0]) | (uint(h10[1]) << 16); w10_1 = uint(h10[2]);
                w11_0 = uint(h11[0]) | (uint(h11[1]) << 16); w11_1 = uint(h11[2]);
            }

            const float sc00 = float(s_exp[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
            const float bi00 = float(b_exp[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
            const float sc01 = float(s_exp[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
            const float bi01 = float(b_exp[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
            const float sc10 = float(s_exp[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
            const float bi10 = float(b_exp[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
            const float sc11 = float(s_exp[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
            const float bi11 = float(b_exp[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

            const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
            const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
            const uint4 x0_01 = *(const device uint4*)(xp0);
            const uint4 x0_23 = *(const device uint4*)(xp0 + 8);
            const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
            const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
            const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
            const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};

            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                vec<bfloat, 8> A, B0, B1;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    const int bit = BITS * (4 * j + c);
                    uint v00, v01, v10, v11;
                    if (BITS == 2) {
                        v00 = (w00_0 >> bit) & 3u;
                        v01 = (w01_0 >> bit) & 3u;
                        v10 = (w10_0 >> bit) & 3u;
                        v11 = (w11_0 >> bit) & 3u;
                    } else {
                        v00 = v41_ext3_safe(w00_0, w00_1, bit);
                        v01 = v41_ext3_safe(w01_0, w01_1, bit);
                        v10 = v41_ext3_safe(w10_0, w10_1, bit);
                        v11 = v41_ext3_safe(w11_0, w11_1, bit);
                    }
                    B0[c]     = bfloat(fma(sc00, float(v00), bi00));
                    B0[4 + c] = bfloat(fma(sc01, float(v01), bi01));
                    B1[c]     = bfloat(fma(sc10, float(v10), bi10));
                    B1[4 + c] = bfloat(fma(sc11, float(v11), bi11));
                }
                v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
            }
        }
    }

    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < tgp_bm) {
                device bfloat* yp = y + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = bfloat(acc0[4*i+0]); yp[1]  = bfloat(acc0[4*i+1]);
                yp[2]  = bfloat(acc0[4*i+2]); yp[3]  = bfloat(acc0[4*i+3]);
                yp[16] = bfloat(acc1[4*i+0]); yp[17] = bfloat(acc1[4*i+1]);
                yp[18] = bfloat(acc1[4*i+2]); yp[19] = bfloat(acc1[4*i+3]);
            }
        }
    } else {
        threadgroup float* rbase = red + n_sg * 16 * 32;
        if (ks_id == 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = rbase + r * 32 + fn;
                    rp[0]  = acc0[4*i+0]; rp[1]  = acc0[4*i+1];
                    rp[2]  = acc0[4*i+2]; rp[3]  = acc0[4*i+3];
                    rp[16] = acc1[4*i+0]; rp[17] = acc1[4*i+1];
                    rp[18] = acc1[4*i+2]; rp[19] = acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    const threadgroup float* rp = rbase + r * 32 + fn;
                    device bfloat* yp = y + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
                    yp[0]  = bfloat(acc0[4*i+0] + rp[0]);  yp[1]  = bfloat(acc0[4*i+1] + rp[1]);
                    yp[2]  = bfloat(acc0[4*i+2] + rp[2]);  yp[3]  = bfloat(acc0[4*i+3] + rp[3]);
                    yp[16] = bfloat(acc1[4*i+0] + rp[16]); yp[17] = bfloat(acc1[4*i+1] + rp[17]);
                    yp[18] = bfloat(acc1[4*i+2] + rp[18]); yp[19] = bfloat(acc1[4*i+3] + rp[19]);
                }
            }
        }
        if (wid + wid_stride < total_work) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""

@functools.cache
def _fused_w13_direct_kernel():
    return mx.fast.metal_kernel(
        name="v41_nax_fused_w13_direct",
        input_names=["x", "w1", "s1", "b1", "w3", "s3", "b3", "w_sorted", "tok_idx", "tile_table", "swiglu_lim"],
        output_names=["out"],
        header=_FUSED_NAX_HDR,
        source=_FUSED_W13_DIRECT_SRC,
    )


@functools.cache
def _lean_w2_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_nax_lean_w2",
        input_names=["x", "w", "scales", "biases", "tile_table"],
        output_names=["y"],
        header=_FUSED_NAX_HDR,
        source=_LEAN_W2_NAX_SRC,
    )


@functools.cache
def _lim_scalar(val: float) -> mx.array:
    a = mx.array([float(val)], dtype=mx.float32)
    mx.eval(a)
    return a


def gather_qmm_fused_w13_nax(
    x_2d: mx.array,
    w1: mx.array,
    s1: mx.array,
    b1: mx.array,
    w3: mx.array,
    s3: mx.array,
    b3: mx.array,
    w_sorted: mx.array,
    tok_idx: mx.array,
    tile_table: mx.array,
    *,
    bits: int,
    swiglu_limit: float = 0.0,
    ks: int = 1,
) -> mx.array:
    """Fused Metal 4 NAX w1 + w3 + SwiGLU + router-weight + FP8 act_quant with direct tok_idx gather.

    Replaces x_sorted gather + w1 + w3 + quantize_swiglu_activation (4 kernels -> 1 kernel).
    """
    M = int(tok_idx.shape[0])
    K_in = int(x_2d.shape[1])
    N_out = int(w1.shape[1])
    n_tgs = max(1, min(M * (N_out // 32), 2560))
    tpg = 64 if ks == 1 else 128
    (out,) = _fused_w13_direct_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            mx.contiguous(w1),
            mx.contiguous(s1),
            mx.contiguous(b1),
            mx.contiguous(w3),
            mx.contiguous(s3),
            mx.contiguous(b3),
            mx.contiguous(w_sorted.astype(mx.float32)),
            mx.contiguous(tok_idx.astype(mx.int32)),
            tile_table,
            _lim_scalar(float(swiglu_limit or 0.0)),
        ],
        template=[("N_OUT", N_out), ("K", K_in), ("BITS", int(bits)), ("KS", int(ks))],
        grid=(n_tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(M, N_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(M, 1, N_out)


def gather_qmm_w2_lean_nax(
    h_sorted: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    tile_table: mx.array,
    *,
    bits: int,
    bn: int = 32,
    ks: int = 2,
) -> mx.array:
    """Split-K Lean Metal 4 NAX MoE w2 projection with 1D linearized persistent dispatch (847+ GB/s)."""
    M = int(h_sorted.shape[0])
    K_in = int(h_sorted.shape[-1])
    N_out = int(w.shape[1])
    n_tgs = max(1, min(M * (N_out // bn), 2560))
    tpg = 32 * (bn // 32) * ks
    (y_2d,) = _lean_w2_nax_kernel()(
        inputs=[
            mx.contiguous(h_sorted.reshape(M, K_in)),
            mx.contiguous(w),
            mx.contiguous(scales),
            mx.contiguous(biases),
            tile_table,
        ],
        template=[("N_OUT", N_out), ("K", K_in), ("BITS", int(bits)), ("BN", int(bn)), ("KS", int(ks))],
        grid=(n_tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(M, N_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_2d.reshape(M, 1, N_out)


# ---------------------------------------------------------------------------
# 5. Wave 7 Register-Direct Metal 4 NAX Kernels (0 bytes weight TG SRAM!):
#    - shared_w13_swiglu_nax: fused 8-bit affine w1 + w3 + SwiGLU + FP8 act_quant
#    - shared_w2_combine_nax: fused 8-bit affine w2 + 6-expert combine_sorted_experts
#    - aff8_regdirect_nax:    8-bit affine dense projection (wq_b N=7..48, wo_b N=17..32)
#    - q4_head_regdirect_nax: 4-bit affine Q4 lm_head projection (M=3..32)
# ---------------------------------------------------------------------------

@functools.cache
def _nb_i32(nb: int) -> mx.array:
    a = mx.array([int(nb)], dtype=mx.int32)
    mx.eval(a)
    return a


_SHARED_W13_SWIGLU_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = K;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint is_w3 = (KS == 1) ? sg : (sg / uint(KS));
const uint ks_id = (KS == 1) ? 0u : (sg % uint(KS));
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = tile_m * 16 * MT;
if (m0 >= nb) return;
const int rem_m = min(16 * MT, nb - m0);

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int n0 = tile_n * 32;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (is_w3 == 0u) ? (const device uchar*)w1 : (const device uchar*)w3;
const device bfloat* s_base = (is_w3 == 0u) ? s1 : s3;
const device bfloat* b_base = (is_w3 == 0u) ? b1 : b3;

const int gps = GROUPS / KS;
const int g_start = int(ks_id) * gps;
const int g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const bool hi0 = (rem_m > 8);
const bool lo1 = (MT >= 2) && (rem_m > 16);
const bool hi1 = (MT >= 2) && (rem_m > 24);
const device bfloat* x00 = x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x01 = hi0 ? (x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x10 = lo1 ? (x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x11 = hi1 ? (x + ulong(m0 + min(24 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

if (UNROLL == 2 && MT == 1 && (gps % 2 == 0)) {
    for (int g = g_start; g < g_end; g += 2) {
        const ulong gw0 = ulong(g) * 64ul, gw1 = gw0 + 64ul;
        const uint4 w00a = *(const device uint4*)(w_base + w_off00 + gw0);
        const uint4 w01a = *(const device uint4*)(w_base + w_off01 + gw0);
        const uint4 w10a = *(const device uint4*)(w_base + w_off10 + gw0);
        const uint4 w11a = *(const device uint4*)(w_base + w_off11 + gw0);
        const uint4 w00b = *(const device uint4*)(w_base + w_off00 + gw1);
        const uint4 w01b = *(const device uint4*)(w_base + w_off01 + gw1);
        const uint4 w10b = *(const device uint4*)(w_base + w_off10 + gw1);
        const uint4 w11b = *(const device uint4*)(w_base + w_off11 + gw1);
        const packed_bfloat2 s00 = *(const device packed_bfloat2*)(s_base + ulong(n_00) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i00 = *(const device packed_bfloat2*)(b_base + ulong(n_00) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s01 = *(const device packed_bfloat2*)(s_base + ulong(n_01) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i01 = *(const device packed_bfloat2*)(b_base + ulong(n_01) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s10 = *(const device packed_bfloat2*)(s_base + ulong(n_10) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i10 = *(const device packed_bfloat2*)(b_base + ulong(n_10) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s11 = *(const device packed_bfloat2*)(s_base + ulong(n_11) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i11 = *(const device packed_bfloat2*)(b_base + ulong(n_11) * ulong(GROUPS) + ulong(g));
        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 p00 = (sub == 0) ? w00a : w00b, p01 = (sub == 0) ? w01a : w01b;
            const uint4 p10 = (sub == 0) ? w10a : w10b, p11 = (sub == 0) ? w11a : w11b;
            const float sc00 = float(s00[sub]), bi00 = float(i00[sub]);
            const float sc01 = float(s01[sub]), bi01 = float(i01[sub]);
            const float sc10 = float(s10[sub]), bi10 = float(i10[sub]);
            const float sc11 = float(s11[sub]), bi11 = float(i11[sub]);
            const ulong xoff = ulong(g + sub) * 64ul;
            const uint4 x0_01 = *(const device uint4*)(x00 + xoff), x0_23 = *(const device uint4*)(x00 + xoff + 8);
            const uint4 x1_01 = hi0 ? *(const device uint4*)(x01 + xoff) : uint4(0u);
            const uint4 x1_23 = hi0 ? *(const device uint4*)(x01 + xoff + 8) : uint4(0u);
            const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
            const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
            const uint u00[4] = {p00.x, p00.y, p00.z, p00.w};
            const uint u01[4] = {p01.x, p01.y, p01.z, p01.w};
            const uint u10[4] = {p10.x, p10.y, p10.z, p10.w};
            const uint u11[4] = {p11.x, p11.y, p11.z, p11.w};
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
                const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
                const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
                const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
                vec<bfloat, 8> B0, B1;
                B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
                B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
                B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
                B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);
                vec<bfloat, 8> A;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
        }
    }
} else {
    for (int g = g_start; g < g_end; ++g) {
        const ulong g_w = ulong(g) * 64ul;
        const uint4 w00 = *(const device uint4*)(w_base + w_off00 + g_w);
        const uint4 w01 = *(const device uint4*)(w_base + w_off01 + g_w);
        const uint4 w10 = *(const device uint4*)(w_base + w_off10 + g_w);
        const uint4 w11 = *(const device uint4*)(w_base + w_off11 + g_w);

        const float sc00 = float(s_base[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
        const float bi00 = float(b_base[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
        const float sc01 = float(s_base[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
        const float bi01 = float(b_base[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
        const float sc10 = float(s_base[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
        const float bi10 = float(b_base[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
        const float sc11 = float(s_base[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
        const float bi11 = float(b_base[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

        const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
        const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
        const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
        const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
            const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
            const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
            const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
            vec<bfloat, 8> B0, B1;
            B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
            B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
            B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
            B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);

            const ulong xo = ulong(g) * 64ul + ulong(4 * j);
            {
                const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x00 + xo);
                const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x01 + xo);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
            if (MT >= 2 && lo1) {
                const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x10 + xo);
                const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x11 + xo);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
            }
        }
    }
}

threadgroup float tg_g[16 * 32];
threadgroup float tg_u[16 * 32];
const float lim = limit_buf[0];
const int n_sgs = 2 * KS;

for (int mt = 0; mt < MT; ++mt) {
    const int base_r = mt * 16;
    if (base_r >= rem_m) break;
    const int chunk_m = min(16, rem_m - base_r);
    const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
    const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
    threadgroup float* dst = (is_w3 == 0u) ? tg_g : tg_u;
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < chunk_m) {
                threadgroup float* rp = dst + r * 32 + fn;
                rp[0]  = float(bfloat(a0[4*i+0])); rp[1]  = float(bfloat(a0[4*i+1]));
                rp[2]  = float(bfloat(a0[4*i+2])); rp[3]  = float(bfloat(a0[4*i+3]));
                rp[16] = float(bfloat(a1[4*i+0])); rp[17] = float(bfloat(a1[4*i+1]));
                rp[18] = float(bfloat(a1[4*i+2])); rp[19] = float(bfloat(a1[4*i+3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (ks_id == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = a0[4*i+0]; rp[1]  = a0[4*i+1]; rp[2]  = a0[4*i+2]; rp[3]  = a0[4*i+3];
                    rp[16] = a1[4*i+0]; rp[17] = a1[4*i+1]; rp[18] = a1[4*i+2]; rp[19] = a1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = float(bfloat(a0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(a0[4*i+1] + rp[1]));
                    rp[2]  = float(bfloat(a0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(a0[4*i+3] + rp[3]));
                    rp[16] = float(bfloat(a1[4*i+0] + rp[16])); rp[17] = float(bfloat(a1[4*i+1] + rp[17]));
                    rp[18] = float(bfloat(a1[4*i+2] + rp[18])); rp[19] = float(bfloat(a1[4*i+3] + rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = int(sg); r < chunk_m; r += n_sgs) {
        float gv = tg_g[r * 32 + int(lane)];
        float uv = tg_u[r * 32 + int(lane)];
        if (lim > 0.0f) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        const float sw = (gv / (1.0f + exp(-gv))) * uv;
        const float amax = max(simd_max(abs(sw)), 1e-4f);
        const float qscale = v41_act_scale_f(amax);
        h_out[ulong(m0 + base_r + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(sw, qscale);
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_SHARED_W2_COMBINE_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = K;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = tile_m * 16 * MT;
if (m0 >= nb) return;
const int rem_m = min(16 * MT, nb - m0);

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int n0 = tile_n * 32;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (const device uchar*)w2;
const int gps = GROUPS / KS;
const int g_start = int(sg) * gps;
const int g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const bool hi0 = (rem_m > 8);
const bool lo1 = (MT >= 2) && (rem_m > 16);
const bool hi1 = (MT >= 2) && (rem_m > 24);
const device bfloat* x00 = h_in + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x01 = hi0 ? (h_in + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x10 = lo1 ? (h_in + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x11 = hi1 ? (h_in + ulong(m0 + min(24 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

if (UNROLL == 2 && MT == 1 && (gps % 2 == 0)) {
    for (int g = g_start; g < g_end; g += 2) {
        const ulong gw0 = ulong(g) * 64ul, gw1 = gw0 + 64ul;
        const uint4 w00a = *(const device uint4*)(w_base + w_off00 + gw0);
        const uint4 w01a = *(const device uint4*)(w_base + w_off01 + gw0);
        const uint4 w10a = *(const device uint4*)(w_base + w_off10 + gw0);
        const uint4 w11a = *(const device uint4*)(w_base + w_off11 + gw0);
        const uint4 w00b = *(const device uint4*)(w_base + w_off00 + gw1);
        const uint4 w01b = *(const device uint4*)(w_base + w_off01 + gw1);
        const uint4 w10b = *(const device uint4*)(w_base + w_off10 + gw1);
        const uint4 w11b = *(const device uint4*)(w_base + w_off11 + gw1);
        const packed_bfloat2 s00 = *(const device packed_bfloat2*)(s2 + ulong(n_00) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i00 = *(const device packed_bfloat2*)(b2 + ulong(n_00) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s01 = *(const device packed_bfloat2*)(s2 + ulong(n_01) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i01 = *(const device packed_bfloat2*)(b2 + ulong(n_01) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s10 = *(const device packed_bfloat2*)(s2 + ulong(n_10) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i10 = *(const device packed_bfloat2*)(b2 + ulong(n_10) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s11 = *(const device packed_bfloat2*)(s2 + ulong(n_11) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i11 = *(const device packed_bfloat2*)(b2 + ulong(n_11) * ulong(GROUPS) + ulong(g));
        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 p00 = (sub == 0) ? w00a : w00b, p01 = (sub == 0) ? w01a : w01b;
            const uint4 p10 = (sub == 0) ? w10a : w10b, p11 = (sub == 0) ? w11a : w11b;
            const float sc00 = float(s00[sub]), bi00 = float(i00[sub]);
            const float sc01 = float(s01[sub]), bi01 = float(i01[sub]);
            const float sc10 = float(s10[sub]), bi10 = float(i10[sub]);
            const float sc11 = float(s11[sub]), bi11 = float(i11[sub]);
            const ulong xoff = ulong(g + sub) * 64ul;
            const uint4 x0_01 = *(const device uint4*)(x00 + xoff), x0_23 = *(const device uint4*)(x00 + xoff + 8);
            const uint4 x1_01 = hi0 ? *(const device uint4*)(x01 + xoff) : uint4(0u);
            const uint4 x1_23 = hi0 ? *(const device uint4*)(x01 + xoff + 8) : uint4(0u);
            const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
            const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
            const uint u00[4] = {p00.x, p00.y, p00.z, p00.w};
            const uint u01[4] = {p01.x, p01.y, p01.z, p01.w};
            const uint u10[4] = {p10.x, p10.y, p10.z, p10.w};
            const uint u11[4] = {p11.x, p11.y, p11.z, p11.w};
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
                const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
                const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
                const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
                vec<bfloat, 8> B0, B1;
                B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
                B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
                B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
                B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);
                vec<bfloat, 8> A;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
        }
    }
} else {
    for (int g = g_start; g < g_end; ++g) {
        const ulong g_w = ulong(g) * 64ul;
        const uint4 w00 = *(const device uint4*)(w_base + w_off00 + g_w);
        const uint4 w01 = *(const device uint4*)(w_base + w_off01 + g_w);
        const uint4 w10 = *(const device uint4*)(w_base + w_off10 + g_w);
        const uint4 w11 = *(const device uint4*)(w_base + w_off11 + g_w);

        const float sc00 = float(s2[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
        const float bi00 = float(b2[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
        const float sc01 = float(s2[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
        const float bi01 = float(b2[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
        const float sc10 = float(s2[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
        const float bi10 = float(b2[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
        const float sc11 = float(s2[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
        const float bi11 = float(b2[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

        const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
        const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
        const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
        const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
            const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
            const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
            const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
            vec<bfloat, 8> B0, B1;
            B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
            B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
            B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
            B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);

            const ulong xo = ulong(g) * 64ul + ulong(4 * j);
            {
                const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x00 + xo);
                const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x01 + xo);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
            if (MT >= 2 && lo1) {
                const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x10 + xo);
                const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x11 + xo);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
            }
        }
    }
}

threadgroup float tg_y[16 * 32];
const int d_col = n0 + int(lane);

for (int mt = 0; mt < MT; ++mt) {
    const int base_r = mt * 16;
    if (base_r >= rem_m) break;
    const int chunk_m = min(16, rem_m - base_r);
    const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
    const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < chunk_m) {
                threadgroup float* rp = tg_y + r * 32 + fn;
                rp[0]  = float(bfloat(a0[4*i+0])); rp[1]  = float(bfloat(a0[4*i+1]));
                rp[2]  = float(bfloat(a0[4*i+2])); rp[3]  = float(bfloat(a0[4*i+3]));
                rp[16] = float(bfloat(a1[4*i+0])); rp[17] = float(bfloat(a1[4*i+1]));
                rp[18] = float(bfloat(a1[4*i+2])); rp[19] = float(bfloat(a1[4*i+3]));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (sg == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_y + r * 32 + fn;
                    rp[0]  = a0[4*i+0]; rp[1]  = a0[4*i+1]; rp[2]  = a0[4*i+2]; rp[3]  = a0[4*i+3];
                    rp[16] = a1[4*i+0]; rp[17] = a1[4*i+1]; rp[18] = a1[4*i+2]; rp[19] = a1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_y + r * 32 + fn;
                    rp[0]  = float(bfloat(a0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(a0[4*i+1] + rp[1]));
                    rp[2]  = float(bfloat(a0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(a0[4*i+3] + rp[3]));
                    rp[16] = float(bfloat(a1[4*i+0] + rp[16])); rp[17] = float(bfloat(a1[4*i+1] + rp[17]));
                    rp[18] = float(bfloat(a1[4*i+2] + rp[18])); rp[19] = float(bfloat(a1[4*i+3] + rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = int(sg); r < chunk_m; r += KS) {
        const int row = m0 + base_r + r;
        float total = tg_y[r * 32 + int(lane)];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 6; ++j) {
            const uint slot = inverse[row * 6 + j];
            total += float(routed[ulong(slot) * ulong(N_OUT) + ulong(d_col)]);
        }
        y_out[ulong(row) * ulong(N_OUT) + ulong(d_col)] = bfloat(total);
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_AFF8_REGDIRECT_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = K;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int n_sg = int(sg / uint(KS));
const int ks_id = (KS == 1) ? 0 : int(sg % uint(KS));
const int tile_n = int(threadgroup_position_in_grid.x) * SG_N + n_sg;
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = tile_m * 16 * MT;
if (m0 >= nb) return;
const int rem_m = min(16 * MT, nb - m0);
const int n0 = tile_n * 32;
if (n0 >= N_OUT) return;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (const device uchar*)w;
const int gps = GROUPS / KS;
const int g_start = ks_id * gps;
const int g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const bool hi0 = (rem_m > 8);
const bool lo1 = (MT >= 2) && (rem_m > 16);
const bool hi1 = (MT >= 2) && (rem_m > 24);
const device bfloat* x00 = x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x01 = hi0 ? (x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x10 = lo1 ? (x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x11 = hi1 ? (x + ulong(m0 + min(24 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

if (UNROLL == 2 && MT == 1 && (gps % 2 == 0)) {
    for (int g = g_start; g < g_end; g += 2) {
        const ulong gw0 = ulong(g) * 64ul, gw1 = gw0 + 64ul;
        const uint4 w00a = *(const device uint4*)(w_base + w_off00 + gw0);
        const uint4 w01a = *(const device uint4*)(w_base + w_off01 + gw0);
        const uint4 w10a = *(const device uint4*)(w_base + w_off10 + gw0);
        const uint4 w11a = *(const device uint4*)(w_base + w_off11 + gw0);
        const uint4 w00b = *(const device uint4*)(w_base + w_off00 + gw1);
        const uint4 w01b = *(const device uint4*)(w_base + w_off01 + gw1);
        const uint4 w10b = *(const device uint4*)(w_base + w_off10 + gw1);
        const uint4 w11b = *(const device uint4*)(w_base + w_off11 + gw1);
        const packed_bfloat2 s00 = *(const device packed_bfloat2*)(s + ulong(n_00) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i00 = *(const device packed_bfloat2*)(b + ulong(n_00) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s01 = *(const device packed_bfloat2*)(s + ulong(n_01) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i01 = *(const device packed_bfloat2*)(b + ulong(n_01) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s10 = *(const device packed_bfloat2*)(s + ulong(n_10) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i10 = *(const device packed_bfloat2*)(b + ulong(n_10) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 s11 = *(const device packed_bfloat2*)(s + ulong(n_11) * ulong(GROUPS) + ulong(g));
        const packed_bfloat2 i11 = *(const device packed_bfloat2*)(b + ulong(n_11) * ulong(GROUPS) + ulong(g));
        #pragma clang loop unroll(full)
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 p00 = (sub == 0) ? w00a : w00b, p01 = (sub == 0) ? w01a : w01b;
            const uint4 p10 = (sub == 0) ? w10a : w10b, p11 = (sub == 0) ? w11a : w11b;
            const float sc00 = float(s00[sub]), bi00 = float(i00[sub]);
            const float sc01 = float(s01[sub]), bi01 = float(i01[sub]);
            const float sc10 = float(s10[sub]), bi10 = float(i10[sub]);
            const float sc11 = float(s11[sub]), bi11 = float(i11[sub]);
            const ulong xoff = ulong(g + sub) * 64ul;
            const uint4 x0_01 = *(const device uint4*)(x00 + xoff), x0_23 = *(const device uint4*)(x00 + xoff + 8);
            const uint4 x1_01 = hi0 ? *(const device uint4*)(x01 + xoff) : uint4(0u);
            const uint4 x1_23 = hi0 ? *(const device uint4*)(x01 + xoff + 8) : uint4(0u);
            const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
            const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
            const uint u00[4] = {p00.x, p00.y, p00.z, p00.w};
            const uint u01[4] = {p01.x, p01.y, p01.z, p01.w};
            const uint u10[4] = {p10.x, p10.y, p10.z, p10.w};
            const uint u11[4] = {p11.x, p11.y, p11.z, p11.w};
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
                const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
                const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
                const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
                vec<bfloat, 8> B0, B1;
                B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
                B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
                B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
                B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);
                vec<bfloat, 8> A;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
        }
    }
} else {
    for (int g = g_start; g < g_end; ++g) {
        const ulong g_w = ulong(g) * 64ul;
        const uint4 w00 = *(const device uint4*)(w_base + w_off00 + g_w);
        const uint4 w01 = *(const device uint4*)(w_base + w_off01 + g_w);
        const uint4 w10 = *(const device uint4*)(w_base + w_off10 + g_w);
        const uint4 w11 = *(const device uint4*)(w_base + w_off11 + g_w);

        const float sc00 = float(s[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
        const float bi00 = float(b[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
        const float sc01 = float(s[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
        const float bi01 = float(b[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
        const float sc10 = float(s[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
        const float bi10 = float(b[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
        const float sc11 = float(s[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
        const float bi11 = float(b[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

        const ulong xoff = ulong(g) * 64ul;
        const uint4 x0_01 = *(const device uint4*)(x00 + xoff), x0_23 = *(const device uint4*)(x00 + xoff + 8);
        const uint4 x1_01 = hi0 ? *(const device uint4*)(x01 + xoff) : uint4(0u);
        const uint4 x1_23 = hi0 ? *(const device uint4*)(x01 + xoff + 8) : uint4(0u);
        const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
        const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
        uint2 ya[4], yb[4];
        if (MT >= 2 && lo1) {
            const uint4 y0_01 = *(const device uint4*)(x10 + xoff), y0_23 = *(const device uint4*)(x10 + xoff + 8);
            const uint4 y1_01 = hi1 ? *(const device uint4*)(x11 + xoff) : uint4(0u);
            const uint4 y1_23 = hi1 ? *(const device uint4*)(x11 + xoff + 8) : uint4(0u);
            ya[0] = y0_01.xy; ya[1] = y0_01.zw; ya[2] = y0_23.xy; ya[3] = y0_23.zw;
            yb[0] = y1_01.xy; yb[1] = y1_01.zw; yb[2] = y1_23.xy; yb[3] = y1_23.zw;
        }

        const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
        const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
        const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
        const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
            const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
            const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
            const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
            vec<bfloat, 8> B0, B1;
            B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
            B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
            B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
            B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);
            {
                vec<bfloat, 8> A;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
            if (MT >= 2 && lo1) {
                vec<bfloat, 8> A;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(ya[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(yb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
            }
        }
    }
}

if (KS == 1) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < rem_m) {
            device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
            yp[0]  = bfloat(acc0_0[4*i+0]); yp[1]  = bfloat(acc0_0[4*i+1]); yp[2]  = bfloat(acc0_0[4*i+2]); yp[3]  = bfloat(acc0_0[4*i+3]);
            yp[16] = bfloat(acc1_0[4*i+0]); yp[17] = bfloat(acc1_0[4*i+1]); yp[18] = bfloat(acc1_0[4*i+2]); yp[19] = bfloat(acc1_0[4*i+3]);
        }
    }
    if (MT >= 2) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = 16 + fm + 8 * i;
            if (r < rem_m) {
                device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = bfloat(acc0_1[4*i+0]); yp[1]  = bfloat(acc0_1[4*i+1]); yp[2]  = bfloat(acc0_1[4*i+2]); yp[3]  = bfloat(acc0_1[4*i+3]);
                yp[16] = bfloat(acc1_1[4*i+0]); yp[17] = bfloat(acc1_1[4*i+1]); yp[18] = bfloat(acc1_1[4*i+2]); yp[19] = bfloat(acc1_1[4*i+3]);
            }
        }
    }
} else {
    threadgroup float red[(KS > 1) ? (SG_N * KS * 16 * 32) : 1];
    for (int mt = 0; mt < MT; ++mt) {
        const int base_r = mt * 16;
        if (base_r >= rem_m) break;
        const int chunk_m = min(16, rem_m - base_r);
        const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
        const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < chunk_m) {
                threadgroup float* rp = red + (n_sg * KS + ks_id) * 512 + r * 32 + fn;
                rp[0]  = a0[4*i+0]; rp[1]  = a0[4*i+1]; rp[2]  = a0[4*i+2]; rp[3]  = a0[4*i+3];
                rp[16] = a1[4*i+0]; rp[17] = a1[4*i+1]; rp[18] = a1[4*i+2]; rp[19] = a1[4*i+3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = ks_id; r < chunk_m; r += KS) {
            float tot = 0.0f;
            #pragma clang loop unroll(full)
            for (int s_i = 0; s_i < KS; ++s_i) {
                tot += red[(n_sg * KS + s_i) * 512 + r * 32 + int(lane)];
            }
            y_out[ulong(m0 + base_r + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = bfloat(tot);
        }
        if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_Q4_HEAD_REGDIRECT_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = K / 2;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x) * SG_N + int(sg);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = tile_m * 16 * MT;
if (m0 >= nb) return;
const int rem_m = min(16 * MT, nb - m0);
const int n0 = tile_n * 32;
if (n0 >= N_OUT) return;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (const device uchar*)w;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const bool has_hi0 = (rem_m > 8);
const bool has_hi1 = (rem_m > 24);
const device bfloat* x00 = x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x01 = has_hi0 ? (x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x10 = (MT >= 2) ? (x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x11 = (MT >= 2 && has_hi1) ? (x + ulong(m0 + min(16 + fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x10;

const ulong w_off_q = ulong(8 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

for (int g = 0; g < GROUPS; ++g) {
    const ulong g_w = ulong(g) * 32ul;
    const uint2 w00 = *(const device uint2*)(w_base + w_off00 + g_w);
    const uint2 w01 = *(const device uint2*)(w_base + w_off01 + g_w);
    const uint2 w10 = *(const device uint2*)(w_base + w_off10 + g_w);
    const uint2 w11 = *(const device uint2*)(w_base + w_off11 + g_w);

    const float sc00 = float(s[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
    const float bi00 = float(b[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
    const float sc01 = float(s[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
    const float bi01 = float(b[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
    const float sc10 = float(s[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
    const float bi10 = float(b[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
    const float sc11 = float(s[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
    const float bi11 = float(b[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        vec<bfloat, 8> B0, B1;
        const uint p00 = (j < 2) ? (w00.x >> uint(j * 16)) : (w00.y >> uint((j - 2) * 16));
        const uint p01 = (j < 2) ? (w01.x >> uint(j * 16)) : (w01.y >> uint((j - 2) * 16));
        const uint p10 = (j < 2) ? (w10.x >> uint(j * 16)) : (w10.y >> uint((j - 2) * 16));
        const uint p11 = (j < 2) ? (w11.x >> uint(j * 16)) : (w11.y >> uint((j - 2) * 16));
        #pragma clang loop unroll(full)
        for (int c = 0; c < 4; ++c) {
            const uint sh = uint(c * 4);
            B0[c]     = bfloat(fma(sc00, float((p00 >> sh) & 0xFu), bi00));
            B0[4 + c] = bfloat(fma(sc01, float((p01 >> sh) & 0xFu), bi01));
            B1[c]     = bfloat(fma(sc10, float((p10 >> sh) & 0xFu), bi10));
            B1[4 + c] = bfloat(fma(sc11, float((p11 >> sh) & 0xFu), bi11));
        }
        const ulong xo = ulong(g) * 64ul + ulong(4 * j);
        {
            const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x00 + xo);
            const packed_bfloat4 a1 = has_hi0 ? *(const device packed_bfloat4*)(x01 + xo) : a0;
            vec<bfloat, 8> A;
            A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
            A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
            v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
        }
        if (MT >= 2) {
            const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x10 + xo);
            const packed_bfloat4 a1 = has_hi1 ? *(const device packed_bfloat4*)(x11 + xo) : a0;
            vec<bfloat, 8> A;
            A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
            A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
            v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
        }
    }
}

#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i) {
    const int r = fm + 8 * i;
    if (r < rem_m) {
        device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
        *(device packed_bfloat4*)(yp)      = packed_bfloat4(bfloat(acc0_0[4*i+0]), bfloat(acc0_0[4*i+1]), bfloat(acc0_0[4*i+2]), bfloat(acc0_0[4*i+3]));
        *(device packed_bfloat4*)(yp + 16) = packed_bfloat4(bfloat(acc1_0[4*i+0]), bfloat(acc1_0[4*i+1]), bfloat(acc1_0[4*i+2]), bfloat(acc1_0[4*i+3]));
    }
}
if (MT >= 2) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = 16 + fm + 8 * i;
        if (r < rem_m) {
            device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
            *(device packed_bfloat4*)(yp)      = packed_bfloat4(bfloat(acc0_1[4*i+0]), bfloat(acc0_1[4*i+1]), bfloat(acc0_1[4*i+2]), bfloat(acc0_1[4*i+3]));
            *(device packed_bfloat4*)(yp + 16) = packed_bfloat4(bfloat(acc1_1[4*i+0]), bfloat(acc1_1[4*i+1]), bfloat(acc1_1[4*i+2]), bfloat(acc1_1[4*i+3]));
        }
    }
}
"""

# Wave 18: Single-SG Metal 4 NAX-32 (+HAS_TAIL16) Affine-8 Dense Projection
# Supports direct BF16 output (SPLIT_K==1, e.g. wq_b) and Grid Split-K FP32 partials + P2 reduce
# (SPLIT_K==4, e.g. fused wq_a+wkv and wo_b). Closes all 40L stock QMM cliffs across nb=10..48.
_AFF8_NAX32_P1_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = K;
constexpr int BM_TILE = USE_32 ? 32 : 16;

const uint lane = thread_index_in_simdgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int sk_id = int(threadgroup_position_in_grid.y);
const int tile_m = int(threadgroup_position_in_grid.z);
const int nb = int(nb_buf[0]);
const int m0 = tile_m * BM_TILE;
const int m_rem = min(HAS_TAIL16 ? 48 : BM_TILE, nb - m0);
if (m_rem <= 0) return;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int n0 = tile_n * 32;
if (n0 >= N_OUT) return;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const int g_per = GROUPS / SPLIT_K;
const int g_start = sk_id * g_per;
const int g_end = (sk_id == SPLIT_K - 1) ? GROUPS : (g_start + g_per);

const device uchar* wb = (const device uchar*)w;
const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

const bool has_hi = (m_rem > 8);
const device bfloat* x0 = x + ulong(m0 + min(fm, m_rem - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x1 = has_hi ? (x + ulong(m0 + min(fm + 8, m_rem - 1)) * ulong(K) + ulong(16 * q4)) : x0;
const device bfloat* x2 = USE_32 ? (x + ulong(m0 + min(fm + 16, m_rem - 1)) * ulong(K) + ulong(16 * q4)) : x0;
const device bfloat* x3 = USE_32 ? (x + ulong(m0 + min(fm + 24, m_rem - 1)) * ulong(K) + ulong(16 * q4)) : x1;
const device bfloat* x4 = HAS_TAIL16 ? (x + ulong(m0 + min(32 + fm, m_rem - 1)) * ulong(K) + ulong(16 * q4)) : x0;
const device bfloat* x5 = HAS_TAIL16 ? (x + ulong(m0 + min(32 + fm + 8, m_rem - 1)) * ulong(K) + ulong(16 * q4)) : x1;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    BM_TILE, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>,
    float>();
#pragma clang loop unroll(full)
for (short i = 0; i < (USE_32 ? 32 : 16); ++i) ct_c[i] = 0.0f;

constexpr auto desc16 = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc16, metal::execution_simdgroup> op16;
auto ct_a16 = op16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b16 = op16.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c16 = op16.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a16)>,
    metal::remove_addrspace_t<decltype(ct_b16)>,
    float>();
if (HAS_TAIL16) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) ct_c16[i] = 0.0f;
}

for (int g = g_start; g < g_end; ++g) {
    const ulong g_w = ulong(g) * 64ul;
    const uint4 w00 = *(const device uint4*)(wb + w_off00 + g_w);
    const uint4 w01 = *(const device uint4*)(wb + w_off01 + g_w);
    const uint4 w10 = *(const device uint4*)(wb + w_off10 + g_w);
    const uint4 w11 = *(const device uint4*)(wb + w_off11 + g_w);

    const float sc00 = float(s[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
    const float bi00 = float(b[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
    const float sc01 = float(s[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
    const float bi01 = float(b[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
    const float sc10 = float(s[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
    const float bi10 = float(b[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
    const float sc11 = float(s[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
    const float bi11 = float(b[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

    const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
    const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
    const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
    const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
        const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
        const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
        const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
        ct_b[0] = bfloat(f00.x); ct_b[1] = bfloat(f00.y); ct_b[2] = bfloat(f00.z); ct_b[3] = bfloat(f00.w);
        ct_b[4] = bfloat(f01.x); ct_b[5] = bfloat(f01.y); ct_b[6] = bfloat(f01.z); ct_b[7] = bfloat(f01.w);
        ct_b[8] = bfloat(f10.x); ct_b[9] = bfloat(f10.y); ct_b[10] = bfloat(f10.z); ct_b[11] = bfloat(f10.w);
        ct_b[12] = bfloat(f11.x); ct_b[13] = bfloat(f11.y); ct_b[14] = bfloat(f11.z); ct_b[15] = bfloat(f11.w);

        const ulong xo = ulong(g) * 64ul + ulong(4 * j);
        const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x0 + xo);
        const packed_bfloat4 a1 = has_hi ? *(const device packed_bfloat4*)(x1 + xo) : a0;
        ct_a[0] = a0[0]; ct_a[1] = a0[1]; ct_a[2] = a0[2]; ct_a[3] = a0[3];
        ct_a[4] = a1[0]; ct_a[5] = a1[1]; ct_a[6] = a1[2]; ct_a[7] = a1[3];
        if (USE_32) {
            const packed_bfloat4 a2 = *(const device packed_bfloat4*)(x2 + xo);
            const packed_bfloat4 a3 = *(const device packed_bfloat4*)(x3 + xo);
            ct_a[8]  = a2[0]; ct_a[9]  = a2[1]; ct_a[10] = a2[2]; ct_a[11] = a2[3];
            ct_a[12] = a3[0]; ct_a[13] = a3[1]; ct_a[14] = a3[2]; ct_a[15] = a3[3];
        }
        op.run(ct_a, ct_b, ct_c);
        if (HAS_TAIL16) {
            const packed_bfloat4 a4 = *(const device packed_bfloat4*)(x4 + xo);
            const packed_bfloat4 a5 = *(const device packed_bfloat4*)(x5 + xo);
            ct_a16[0] = a4[0]; ct_a16[1] = a4[1]; ct_a16[2] = a4[2]; ct_a16[3] = a4[3];
            ct_a16[4] = a5[0]; ct_a16[5] = a5[1]; ct_a16[6] = a5[2]; ct_a16[7] = a5[3];
            #pragma clang loop unroll(full)
            for (short bi_i = 0; bi_i < 16; ++bi_i) ct_b16[bi_i] = ct_b[bi_i];
            op16.run(ct_a16, ct_b16, ct_c16);
        }
    }
}

const ulong base = ulong(sk_id) * ulong(nb) * ulong(N_OUT);
if (!USE_32) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < m_rem) {
            device OUT_T* yp = y_out + base + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
            yp[0]  = OUT_T(ct_c[4*i+0]);   yp[1]  = OUT_T(ct_c[4*i+1]);
            yp[2]  = OUT_T(ct_c[4*i+2]);   yp[3]  = OUT_T(ct_c[4*i+3]);
            yp[16] = OUT_T(ct_c[8+4*i+0]); yp[17] = OUT_T(ct_c[8+4*i+1]);
            yp[18] = OUT_T(ct_c[8+4*i+2]); yp[19] = OUT_T(ct_c[8+4*i+3]);
        }
    }
} else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
        auto idx = ct_c.get_multidimensional_index(i);
        const int r = int(idx[1]);
        if (r < m_rem) {
            y_out[base + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + int(idx[0]))] = OUT_T(ct_c[i]);
        }
    }
    if (HAS_TAIL16) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = 32 + fm + 8 * i;
            if (r < m_rem) {
                device OUT_T* yp = y_out + base + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = OUT_T(ct_c16[4*i+0]);   yp[1]  = OUT_T(ct_c16[4*i+1]);
                yp[2]  = OUT_T(ct_c16[4*i+2]);   yp[3]  = OUT_T(ct_c16[4*i+3]);
                yp[16] = OUT_T(ct_c16[8+4*i+0]); yp[17] = OUT_T(ct_c16[8+4*i+1]);
                yp[18] = OUT_T(ct_c16[8+4*i+2]); yp[19] = OUT_T(ct_c16[8+4*i+3]);
            }
        }
    }
}
"""

_AFF8_SPLITK_P2_SRC = r"""
const int col4 = int(thread_position_in_grid.x);
const int r    = int(threadgroup_position_in_grid.y);
const int nb   = int(nb_buf[0]);
if (r >= nb || col4 * 4 >= N_OUT) return;
const ulong stride = ulong(nb) * ulong(N_OUT);
const ulong off = ulong(r) * ulong(N_OUT) + ulong(col4 * 4);
float4 acc = float4(0.0f);
#pragma clang loop unroll(full)
for (int k = 0; k < SPLIT_K; ++k) {
    acc += *(const device float4*)(y_part + ulong(k) * stride + off);
}
*(device packed_bfloat4*)(y_out + off) = packed_bfloat4(bfloat(acc.x), bfloat(acc.y), bfloat(acc.z), bfloat(acc.w));
"""


@functools.cache
def _shared_w13_swiglu_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_shared_w13_swiglu_nax",
        input_names=["x", "w1", "s1", "b1", "w3", "s3", "b3", "nb_buf", "limit_buf"],
        output_names=["h_out"],
        header=_FUSED_NAX_HDR,
        source=_SHARED_W13_SWIGLU_NAX_SRC,
    )


@functools.cache
def _shared_w2_combine_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_shared_w2_combine_nax",
        input_names=["h_in", "w2", "s2", "b2", "routed", "inverse", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_SHARED_W2_COMBINE_NAX_SRC,
    )


@functools.cache
def _aff8_regdirect_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_aff8_regdirect_nax",
        input_names=["x", "w", "s", "b", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_AFF8_REGDIRECT_NAX_SRC,
    )


@functools.cache
def _q4_head_regdirect_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_q4_head_regdirect_nax",
        input_names=["x", "w", "s", "b", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_Q4_HEAD_REGDIRECT_NAX_SRC,
    )


@functools.cache
def _aff8_nax32_p1_kernel():
    return mx.fast.metal_kernel(
        name="v41_aff8_nax32_p1",
        input_names=["x", "w", "s", "b", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_AFF8_NAX32_P1_SRC,
    )


@functools.cache
def _aff8_splitk_p2_kernel():
    return mx.fast.metal_kernel(
        name="v41_aff8_splitk_p2",
        input_names=["y_part", "nb_buf"],
        output_names=["y_out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_AFF8_SPLITK_P2_SRC,
    )


_WOA_REGDIRECT_NAX_HDR = _FUSED_NAX_HDR + r"""
inline float4 v41_fp8x4_unpack(uint p, uint sc_u8) {
    // Overflow-safe *256-first + metal::ldexp: immune to sc>=247 +Inf/0*Inf=NaN,
    // sc>=248 bit-31 sign-wrap, and sc==0 GPU FTZ (v3 Pillar 3/4).
    const int2 exp_shift = int2(int(sc_u8) - 127);
    const float2 f02 = metal::ldexp(float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7))) * 256.0f, exp_shift);
    const uint q = p >> 8;
    const float2 f13 = metal::ldexp(float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7))) * 256.0f, exp_shift);
    return float4(f02.x, f13.x, f02.y, f13.y);
}
"""

# Register-direct zero-TG-SRAM Metal 4 NAX grouped MXFP8 wo_a + fused bfloat round + group-32 act_quant.
# G groups, R out rows/group (R % 32 == 0), K in cols/group (K % 256 == 0).
# Total output tiles = G * (R / 32) = 256 TGs on DeepSeek-V4.1 (3.2 TGs per GPU core on M5 Ultra).
_WOA_REGDIRECT_NAX_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
constexpr int K_BYTES = K;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint m_sg = sg / uint(KS);
const uint ks_id = sg % uint(KS);
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = (tile_m * SG_M + int(m_sg)) * (16 * MT);
const bool active_m = (m0 < nb);
const int rem_m = active_m ? min(16 * MT, nb - m0) : 0;

const int n0 = tile_n * 32;
const int grp_idx = n0 / R;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (const device uchar*)w;
const int gps = GROUPS64 / KS;
const int g_start = int(ks_id) * gps;
const int g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);
vec<float, 8> acc0_2 = vec<float, 8>(0.0f), acc1_2 = vec<float, 8>(0.0f);

const ulong x_grp_off = ulong(grp_idx) * ulong(K) + ulong(16 * q4);
const ulong x_stride = ulong(G) * ulong(K);
const int rm1 = max(rem_m - 1, 0);
const int m0_safe = active_m ? m0 : 0;
const device bfloat* x00 = x + ulong(m0_safe + min(fm, rm1)) * x_stride + x_grp_off;
const device bfloat* x01 = x + ulong(m0_safe + min(fm + 8, rm1)) * x_stride + x_grp_off;
const device bfloat* x10 = x + ulong(m0_safe + min(16 + fm, rm1)) * x_stride + x_grp_off;
const device bfloat* x11 = x + ulong(m0_safe + min(16 + fm + 8, rm1)) * x_stride + x_grp_off;
const device bfloat* x20 = x + ulong(m0_safe + min(32 + fm, rm1)) * x_stride + x_grp_off;
const device bfloat* x21 = x + ulong(m0_safe + min(32 + fm + 8, rm1)) * x_stride + x_grp_off;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

if (active_m) {
    for (int g = g_start; g < g_end; ++g) {
        const ulong g_w = ulong(g) * 64ul;
        const uint4 w00 = *(const device uint4*)(w_base + w_off00 + g_w);
        const uint4 w01 = *(const device uint4*)(w_base + w_off01 + g_w);
        const uint4 w10 = *(const device uint4*)(w_base + w_off10 + g_w);
        const uint4 w11 = *(const device uint4*)(w_base + w_off11 + g_w);

        const ulong g32 = ulong(g * 2 + sg_sub);
        const uint sc00 = uint(ws[ulong(SCALE_2D ? (n_00 >> 5) : n_00) * ulong(GROUPS32) + g32]);
        const uint sc01 = uint(ws[ulong(SCALE_2D ? (n_01 >> 5) : n_01) * ulong(GROUPS32) + g32]);
        const uint sc10 = uint(ws[ulong(SCALE_2D ? (n_10 >> 5) : n_10) * ulong(GROUPS32) + g32]);
        const uint sc11 = uint(ws[ulong(SCALE_2D ? (n_11 >> 5) : n_11) * ulong(GROUPS32) + g32]);

        const ulong xo = ulong(g) * 64ul;
        const ulong2 ax00_0 = *(const device ulong2*)(x00 + xo);
        const ulong2 ax00_1 = *(const device ulong2*)(x00 + xo + 8);
        const ulong2 ax01_0 = *(const device ulong2*)(x01 + xo);
        const ulong2 ax01_1 = *(const device ulong2*)(x01 + xo + 8);
        ulong2 ax10_0 = ulong2(0), ax10_1 = ulong2(0), ax11_0 = ulong2(0), ax11_1 = ulong2(0);
        if (MT >= 2) {
            ax10_0 = *(const device ulong2*)(x10 + xo);
            ax10_1 = *(const device ulong2*)(x10 + xo + 8);
            ax11_0 = *(const device ulong2*)(x11 + xo);
            ax11_1 = *(const device ulong2*)(x11 + xo + 8);
        }

        const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
        const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
        const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
        const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = v41_fp8x4_unpack(u00[j], sc00);
            const float4 f01 = v41_fp8x4_unpack(u01[j], sc01);
            const float4 f10 = v41_fp8x4_unpack(u10[j], sc10);
            const float4 f11 = v41_fp8x4_unpack(u11[j], sc11);
            vec<bfloat, 8> B0, B1;
            B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
            B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
            B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
            B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);

            {
                const ulong r00 = (j == 0) ? ax00_0.x : ((j == 1) ? ax00_0.y : ((j == 2) ? ax00_1.x : ax00_1.y));
                const ulong r01 = (j == 0) ? ax01_0.x : ((j == 1) ? ax01_0.y : ((j == 2) ? ax01_1.x : ax01_1.y));
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(r00);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(r01);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
            if (MT >= 2) {
                const ulong r10 = (j == 0) ? ax10_0.x : ((j == 1) ? ax10_0.y : ((j == 2) ? ax10_1.x : ax10_1.y));
                const ulong r11 = (j == 0) ? ax11_0.x : ((j == 1) ? ax11_0.y : ((j == 2) ? ax11_1.x : ax11_1.y));
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(r10);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(r11);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
            }
            if (MT >= 3) {
                const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x20 + xo + ulong(4 * j));
                const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x21 + xo + ulong(4 * j));
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_2, acc1_2, A, B0, B1);
            }
        }
    }
}

constexpr int RED_SLOTS = (KS <= 2) ? 1 : KS;
constexpr int PAR_SLOTS = (SG_M <= 2) ? SG_M : 1;
threadgroup float tg_y[PAR_SLOTS * RED_SLOTS * 16 * 32];
const ulong out_stride = ulong(G) * ulong(R);

for (int pass = 0; pass < ((SG_M <= 2) ? 1 : SG_M); ++pass) {
    const bool my_turn = (SG_M <= 2) ? true : (int(m_sg) == pass);
    const int slot = (SG_M <= 2) ? int(m_sg) : 0;
    threadgroup float* tg_base = tg_y + slot * (RED_SLOTS * 512);
    for (int mt = 0; mt < MT; ++mt) {
        const int base_r = mt * 16;
        const bool do_mt = my_turn && active_m && (base_r < rem_m);
        const int chunk_m = do_mt ? min(16, rem_m - base_r) : 0;
        const vec<float, 8> a0 = (mt == 0) ? acc0_0 : ((mt == 1) ? acc0_1 : acc0_2);
        const vec<float, 8> a1 = (mt == 0) ? acc1_0 : ((mt == 1) ? acc1_1 : acc1_2);
        if (KS == 1) {
            if (do_mt) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const int r = fm + 8 * i;
                    if (r < chunk_m) {
                        threadgroup float* rp = tg_base + r * 32 + fn;
                        rp[0]  = float(bfloat(a0[4*i+0])); rp[1]  = float(bfloat(a0[4*i+1]));
                        rp[2]  = float(bfloat(a0[4*i+2])); rp[3]  = float(bfloat(a0[4*i+3]));
                        rp[16] = float(bfloat(a1[4*i+0])); rp[17] = float(bfloat(a1[4*i+1]));
                        rp[18] = float(bfloat(a1[4*i+2])); rp[19] = float(bfloat(a1[4*i+3]));
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else if (KS == 2) {
            if (do_mt && ks_id == 1u) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const int r = fm + 8 * i;
                    if (r < chunk_m) {
                        threadgroup float* rp = tg_base + r * 32 + fn;
                        rp[0]  = a0[4*i+0]; rp[1]  = a0[4*i+1]; rp[2]  = a0[4*i+2]; rp[3]  = a0[4*i+3];
                        rp[16] = a1[4*i+0]; rp[17] = a1[4*i+1]; rp[18] = a1[4*i+2]; rp[19] = a1[4*i+3];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (do_mt && ks_id == 0u) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const int r = fm + 8 * i;
                    if (r < chunk_m) {
                        threadgroup float* rp = tg_base + r * 32 + fn;
                        rp[0]  = float(bfloat(a0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(a0[4*i+1] + rp[1]));
                        rp[2]  = float(bfloat(a0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(a0[4*i+3] + rp[3]));
                        rp[16] = float(bfloat(a1[4*i+0] + rp[16])); rp[17] = float(bfloat(a1[4*i+1] + rp[17]));
                        rp[18] = float(bfloat(a1[4*i+2] + rp[18])); rp[19] = float(bfloat(a1[4*i+3] + rp[19]));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (do_mt) {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const int r = fm + 8 * i;
                    if (r < chunk_m) {
                        threadgroup float* rp = tg_base + ks_id * 512u + r * 32 + fn;
                        rp[0]  = a0[4*i+0]; rp[1]  = a0[4*i+1]; rp[2]  = a0[4*i+2]; rp[3]  = a0[4*i+3];
                        rp[16] = a1[4*i+0]; rp[17] = a1[4*i+1]; rp[18] = a1[4*i+2]; rp[19] = a1[4*i+3];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (do_mt && ks_id == 0u) {
                for (int r = 0; r < chunk_m; ++r) {
                    float s = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < KS; ++k) s += tg_base[k * 512 + r * 32 + int(lane)];
                    tg_base[r * 32 + int(lane)] = float(bfloat(s));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (do_mt) {
            for (int r = int(ks_id); r < chunk_m; r += KS) {
                const float y = tg_base[r * 32 + int(lane)];
                const float qscale = v41_act_scale_f(max(simd_max(abs(y)), 1e-4f));
                yq[ulong(m0 + base_r + r) * out_stride + ulong(n0 + int(lane))] = v41_act_quant_bf16(y, qscale);
            }
        }
        if (mt + 1 < MT || (SG_M > 2 && pass + 1 < SG_M)) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


@functools.cache
def _woa_regdirect_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_woa_regdirect_nax_bf16",
        input_names=["x", "w", "ws", "nb_buf"],
        output_names=["yq"],
        header=_WOA_REGDIRECT_NAX_HDR,
        source=_WOA_REGDIRECT_NAX_SRC,
    )


def shared_w13_swiglu_nax(
    x_2d: mx.array,
    w1: mx.array,
    s1: mx.array,
    b1: mx.array,
    w3: mx.array,
    s3: mx.array,
    b3: mx.array,
    *,
    swiglu_limit: float = 0.0,
    ks: int = 2,
) -> mx.array:
    """Single-pass register-direct NAX 8-bit shared_experts w1 + w3 + SwiGLU + FP8 act_quant."""
    nb = int(x_2d.shape[0])
    k_in = int(x_2d.shape[1])
    n_out = int(w1.shape[0])
    # Wave 20/24: mt=1 + U2 (packed_bfloat2 + hoisted uint4 x) for nb<=32 beats U1 by -0.10 to -0.30ms
    # (0.0000 bit-exact); mt=2 + U1 for nb>32 avoids register spills.
    mt = 1 if nb <= 32 else 2
    unroll = 2 if (mt == 1 and ((k_in // 64) // ks) % 2 == 0) else 1
    tm = (nb + 16 * mt - 1) // (16 * mt)
    tpg = 2 * ks * 32
    (h_out,) = _shared_w13_swiglu_nax_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            mx.contiguous(w1), mx.contiguous(s1), mx.contiguous(b1),
            mx.contiguous(w3), mx.contiguous(s3), mx.contiguous(b3),
            _nb_i32(nb),
            _lim_scalar(float(swiglu_limit or 0.0)),
        ],
        template=[("K", k_in), ("N_OUT", n_out), ("MT", mt), ("KS", ks), ("UNROLL", unroll)],
        grid=((n_out // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return h_out


def shared_w2_combine_nax(
    h_2d: mx.array,
    w2: mx.array,
    s2: mx.array,
    b2: mx.array,
    routed_sorted: mx.array,
    inverse: mx.array,
    *,
    ks: int = 2,
) -> mx.array:
    """Single-pass register-direct NAX 8-bit shared_experts w2 + 6-expert combine_sorted_experts."""
    nb = int(h_2d.shape[0])
    k_in = int(h_2d.shape[1])
    n_out = int(w2.shape[0])
    # Wave 20/24: mt=1 + U2 for nb<=24 beats U1 by -0.08 to -0.39ms (0.0000 bit-exact);
    # mt=1 + U1 for 25<=nb<=32 and mt=2 + U1 for nb>32 avoid register spills.
    mt = 1 if nb <= 32 else 2
    unroll = 2 if (mt == 1 and nb <= 24 and ((k_in // 64) // ks) % 2 == 0) else 1
    tm = (nb + 16 * mt - 1) // (16 * mt)
    tpg = ks * 32
    (y_out,) = _shared_w2_combine_nax_kernel()(
        inputs=[
            mx.contiguous(h_2d),
            mx.contiguous(w2), mx.contiguous(s2), mx.contiguous(b2),
            mx.contiguous(routed_sorted),
            mx.contiguous(inverse),
            _nb_i32(nb),
        ],
        template=[("K", k_in), ("N_OUT", n_out), ("MT", mt), ("KS", ks), ("UNROLL", unroll)],
        grid=((n_out // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_out


def aff8_regdirect_nax(
    x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    ks: int = 1,
    sg_n: int = 2,
    mt: Optional[int] = None,
    unroll: Optional[int] = None,
) -> mx.array:
    """Register-direct Metal 4 NAX 8-bit affine dense projection (0 bytes weight TG SRAM)."""
    nb = int(x_2d.shape[0])
    k_in = int(x_2d.shape[1])
    n_out = int(w.shape[0])
    if mt is None:
        mt = 1 if (nb <= 16 or nb > 32) else 2
    mt = min(2, max(1, int(mt)))
    if unroll is None:
        unroll = 2 if (mt == 1 and ((k_in // 64) // ks) % 2 == 0) else 1
    tm = (nb + 16 * mt - 1) // (16 * mt)
    nt = ((n_out // 32) + sg_n - 1) // sg_n
    tpg = sg_n * ks * 32
    (y_out,) = _aff8_regdirect_nax_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            mx.contiguous(w), mx.contiguous(scales), mx.contiguous(biases),
            _nb_i32(nb),
        ],
        template=[("K", k_in), ("N_OUT", n_out), ("MT", mt), ("KS", ks), ("SG_N", sg_n), ("UNROLL", unroll)],
        grid=(nt * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_out


def aff8_nax32_dense(
    x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    sk: int = 1,
    use_32: Optional[bool] = None,
) -> mx.array:
    """Single-SG Metal 4 NAX-16/32 affine-8 dense projection (nb <= 64).

    Uses direct BF16 write when ``sk == 1`` and Grid Split-K FP32 partials + P2
    reduce when ``sk > 1`` (wq_a+wkv, wo_b). When ``use_32=False``, dispatches
    BM=16 tiles across ``grid.z`` (zero HAS_TAIL16 spill, faster on wo_b nb=17..48).
    """
    nb = int(x_2d.shape[0])
    k_in = int(x_2d.shape[1])
    n_out = int(w.shape[0])
    if use_32 is False:
        u32 = 0
        has_tail16 = 0
        mt = (nb + 15) // 16
    else:
        u32 = 1 if nb > 16 else 0
        has_tail16 = 1 if nb > 32 else 0
        mt = 1
    n_tiles = n_out // 32
    nb_buf = _nb_i32(nb)
    if sk <= 1:
        (y_out,) = _aff8_nax32_p1_kernel()(
            inputs=[
                mx.contiguous(x_2d),
                mx.contiguous(w),
                mx.contiguous(scales),
                mx.contiguous(biases),
                nb_buf,
            ],
            template=[
                ("K", k_in),
                ("N_OUT", n_out),
                ("SPLIT_K", 1),
                ("USE_32", u32),
                ("HAS_TAIL16", has_tail16),
                ("OUT_T", mx.bfloat16),
            ],
            grid=(n_tiles * 32, 1, mt),
            threadgroup=(32, 1, 1),
            output_shapes=[(nb, n_out)],
            output_dtypes=[mx.bfloat16],
        )
        return y_out
    (y_part,) = _aff8_nax32_p1_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            mx.contiguous(w),
            mx.contiguous(scales),
            mx.contiguous(biases),
            nb_buf,
        ],
        template=[
            ("K", k_in),
            ("N_OUT", n_out),
            ("SPLIT_K", sk),
            ("USE_32", u32),
            ("HAS_TAIL16", has_tail16),
            ("OUT_T", mx.float32),
        ],
        grid=(n_tiles * 32, sk, mt),
        threadgroup=(32, 1, 1),
        output_shapes=[(sk, nb, n_out)],
        output_dtypes=[mx.float32],
    )
    (y_out,) = _aff8_splitk_p2_kernel()(
        inputs=[y_part, nb_buf],
        template=[("N_OUT", n_out), ("SPLIT_K", sk)],
        grid=(n_out // 4, nb, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_out


def q4_head_regdirect_nax(
    x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    sg_n: int = 2,
) -> mx.array:
    """Register-direct Metal 4 NAX 4-bit affine Q4 lm_head projection (0 bytes weight TG SRAM)."""
    nb = int(x_2d.shape[0])
    k_in = int(x_2d.shape[1])
    n_out = int(w.shape[0])
    mt = 1 if nb <= 16 else 2
    tm = (nb + 16 * mt - 1) // (16 * mt)
    nt = ((n_out // 32) + sg_n - 1) // sg_n
    tpg = sg_n * 32
    (y_out,) = _q4_head_regdirect_nax_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            mx.contiguous(w), mx.contiguous(scales), mx.contiguous(biases),
            _nb_i32(nb),
        ],
        template=[("K", k_in), ("N_OUT", n_out), ("MT", mt), ("SG_N", sg_n)],
        grid=(nt * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_out


def woa_regdirect_nax_bf16(
    x_2d: mx.array,
    wq: mx.array,
    ws: mx.array,
    *,
    g: int,
    r: int,
    k_grp: int,
    mt: Optional[int] = None,
    ks: Optional[int] = None,
    sg_m: Optional[int] = None,
) -> mx.array:
    """Register-direct Metal 4 NAX grouped MXFP8 wo_a + fused group-32 act_quant."""
    nb = int(x_2d.shape[0])
    if ks is None:
        # Wave 35: ks=2 beats ks=4 on 40L cold-DRAM wo_a for nb > 24 (-0.29 to -0.41ms/step).
        ks = 2 if nb > 24 else 4
    if mt is None and sg_m is None:
        if nb <= 16:
            mt, sg_m = 1, 1
        elif nb <= 24:
            mt, sg_m = 2, 1
        else:
            # Wave 32B: SG_M=2, MT=2 (bm=64, 1x DRAM weight read across nb=25..64,
            # 0.000000 bit-exact, -0.38 to -1.13ms/40L on 671MB cold DRAM).
            mt, sg_m = 2, 2
    else:
        if mt is None:
            mt = 1 if nb <= 16 else 2
        if sg_m is None:
            sg_m = 1
    sgm_eff = max(1, min(4, int(sg_m)))
    tm = (nb + 16 * int(mt) * sgm_eff - 1) // (16 * int(mt) * sgm_eff)
    tpg = int(ks) * sgm_eff * 32
    from .convert import is_mxfp8_2d_scale_tensor

    scale_2d = is_mxfp8_2d_scale_tensor(ws, g * r, k_grp)
    (yq,) = _woa_regdirect_nax_kernel()(
        inputs=[mx.contiguous(x_2d), mx.contiguous(wq), mx.contiguous(ws), _nb_i32(nb)],
        template=[
            ("R", r), ("G", g), ("K", k_grp),
            ("MT", int(mt)), ("KS", int(ks)), ("SG_M", sgm_eff), ("SCALE_2D", scale_2d),
        ],
        grid=((g * r // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, g * r)],
        output_dtypes=[mx.bfloat16],
    )
    return yq


_REPACK_WOA_MXFP8_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
const uint lane = thread_index_in_simdgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int n0 = tile_n * 32;
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;
const int n_00 = n0 + fm, n_01 = n0 + fm + 8, n_10 = n0 + 16 + fm, n_11 = n0 + 16 + fm + 8;
const device uchar* w_base = (const device uchar*)w;
device uint* dst_tile = w_packed + ulong(tile_n) * ulong(GROUPS64) * 528ul;

for (int g = 0; g < GROUPS64; ++g) {
    device uint* dst_g = dst_tile + ulong(g) * 528ul;
    const ulong g_w = ulong(g) * 64ul + ulong(16 * q4);
    const uint4 w00 = *(const device uint4*)(w_base + ulong(n_00) * ulong(K) + g_w);
    const uint4 w01 = *(const device uint4*)(w_base + ulong(n_01) * ulong(K) + g_w);
    const uint4 w10 = *(const device uint4*)(w_base + ulong(n_10) * ulong(K) + g_w);
    const uint4 w11 = *(const device uint4*)(w_base + ulong(n_11) * ulong(K) + g_w);
    *(device uint4*)(dst_g + 0u   + lane * 4u) = w00;
    *(device uint4*)(dst_g + 128u + lane * 4u) = w01;
    *(device uint4*)(dst_g + 256u + lane * 4u) = w10;
    *(device uint4*)(dst_g + 384u + lane * 4u) = w11;
    if ((q4 & 1) == 0) {
        const ulong g32 = ulong(g * 2 + sg_sub);
        const uint s0 = uint(ws[ulong(n_00) * ulong(GROUPS32) + g32]);
        const uint s1 = uint(ws[ulong(n_01) * ulong(GROUPS32) + g32]);
        const uint s2 = uint(ws[ulong(n_10) * ulong(GROUPS32) + g32]);
        const uint s3 = uint(ws[ulong(n_11) * ulong(GROUPS32) + g32]);
        dst_g[512u + uint(fm) * 2u + uint(sg_sub)] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}
"""

_WOA_TILED_NAX_SRC = (
    r"""
constexpr int GROUPS64 = K / 64;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint m_sg = sg / uint(KS);
const uint ks_id = sg % uint(KS);
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = (tile_m * SG_M + int(m_sg)) * (16 * MT);
const bool active_m = (m0 < nb);
const int rem_m = active_m ? min(16 * MT, nb - m0) : 0;

const int n0 = tile_n * 32;
const int grp_idx = n0 / R;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;

const int gps = GROUPS64 / KS;
const int g_start = int(ks_id) * gps;
const int g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const ulong x_grp_off = ulong(grp_idx) * ulong(K) + ulong(16 * q4);
const ulong x_stride = ulong(G) * ulong(K);
const int rm1 = max(rem_m - 1, 0);
const int m0_safe = active_m ? m0 : 0;
const device bfloat* x00 = x + ulong(m0_safe + min(fm, rm1)) * x_stride + x_grp_off;
const device bfloat* x01 = x + ulong(m0_safe + min(fm + 8, rm1)) * x_stride + x_grp_off;
const device bfloat* x10 = x + ulong(m0_safe + min(16 + fm, rm1)) * x_stride + x_grp_off;
const device bfloat* x11 = x + ulong(m0_safe + min(16 + fm + 8, rm1)) * x_stride + x_grp_off;

const device uint* tp_base = w_packed + ulong(tile_n) * ulong(GROUPS64) * 528ul;

if (active_m) {
    for (int g = g_start; g < g_end; ++g) {
        const device uint* gp = tp_base + ulong(g) * 528ul;
        const uint4 w00 = *(const device uint4*)(gp + 0u   + lane * 4u);
        const uint4 w01 = *(const device uint4*)(gp + 128u + lane * 4u);
        const uint4 w10 = *(const device uint4*)(gp + 256u + lane * 4u);
        const uint4 w11 = *(const device uint4*)(gp + 384u + lane * 4u);
        const uint sc_pk = gp[512u + uint(fm) * 2u + uint(sg_sub)];
        const uint sc00 = sc_pk & 0xFFu;
        const uint sc01 = (sc_pk >> 8) & 0xFFu;
        const uint sc10 = (sc_pk >> 16) & 0xFFu;
        const uint sc11 = (sc_pk >> 24) & 0xFFu;

        const ulong xo = ulong(g) * 64ul;
        const ulong2 ax00_0 = *(const device ulong2*)(x00 + xo);
        const ulong2 ax00_1 = *(const device ulong2*)(x00 + xo + 8);
        const ulong2 ax01_0 = *(const device ulong2*)(x01 + xo);
        const ulong2 ax01_1 = *(const device ulong2*)(x01 + xo + 8);
        ulong2 ax10_0 = ulong2(0), ax10_1 = ulong2(0), ax11_0 = ulong2(0), ax11_1 = ulong2(0);
        if (MT >= 2) {
            ax10_0 = *(const device ulong2*)(x10 + xo);
            ax10_1 = *(const device ulong2*)(x10 + xo + 8);
            ax11_0 = *(const device ulong2*)(x11 + xo);
            ax11_1 = *(const device ulong2*)(x11 + xo + 8);
        }

        const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
        const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
        const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
        const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = v41_fp8x4_unpack(u00[j], sc00);
            const float4 f01 = v41_fp8x4_unpack(u01[j], sc01);
            const float4 f10 = v41_fp8x4_unpack(u10[j], sc10);
            const float4 f11 = v41_fp8x4_unpack(u11[j], sc11);
            vec<bfloat, 8> B0, B1;
            B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
            B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
            B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
            B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);

            {
                const ulong r00 = (j == 0) ? ax00_0.x : ((j == 1) ? ax00_0.y : ((j == 2) ? ax00_1.x : ax00_1.y));
                const ulong r01 = (j == 0) ? ax01_0.x : ((j == 1) ? ax01_0.y : ((j == 2) ? ax01_1.x : ax01_1.y));
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(r00);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(r01);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            }
            if (MT >= 2) {
                const ulong r10 = (j == 0) ? ax10_0.x : ((j == 1) ? ax10_0.y : ((j == 2) ? ax10_1.x : ax10_1.y));
                const ulong r11 = (j == 0) ? ax11_0.x : ((j == 1) ? ax11_0.y : ((j == 2) ? ax11_1.x : ax11_1.y));
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(r10);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(r11);
                vec<bfloat, 8> A;
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
            }
        }
    }
}
constexpr int RED_SLOTS = (KS <= 2) ? 1 : KS;
"""
    + _WOA_REGDIRECT_NAX_SRC.split("constexpr int RED_SLOTS = (KS <= 2) ? 1 : KS;")[1]
    .replace(
        "const vec<float, 8> a0 = (mt == 0) ? acc0_0 : ((mt == 1) ? acc0_1 : acc0_2);",
        "const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;",
    )
    .replace(
        "const vec<float, 8> a1 = (mt == 0) ? acc1_0 : ((mt == 1) ? acc1_1 : acc1_2);",
        "const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;",
    )
)


@functools.cache
def _repack_woa_mxfp8_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_woa_mxfp8",
        input_names=["w", "ws"],
        output_names=["w_packed"],
        header=_WOA_REGDIRECT_NAX_HDR,
        source=_REPACK_WOA_MXFP8_SRC,
    )


@functools.cache
def _woa_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_woa_tiled_nax_bf16",
        input_names=["x", "w_packed", "nb_buf"],
        output_names=["yq"],
        header=_WOA_REGDIRECT_NAX_HDR,
        source=_WOA_TILED_NAX_SRC,
    )


def woa_tiled_nax_bf16(
    x_2d: mx.array,
    w_packed: mx.array,
    *,
    g: int,
    r: int,
    k_grp: int,
    mt: Optional[int] = None,
    ks: Optional[int] = None,
    sg_m: Optional[int] = None,
) -> mx.array:
    """Wave 38: Contiguous NAX tile-major grouped MXFP8 wo_a + fused group-32 act_quant.
    0.00e+00 bit-exact vs woa_regdirect_nax_bf16, -0.18 to -0.24ms across 40L at T_N=6..64."""
    nb = int(x_2d.shape[0])
    if ks is None:
        # Preserve exact ks=4 reduction order for nb<=16 (bit-exact B=1 greedy SHAs);
        # ks=2 for nb>=17 (-0.18..-0.24ms/40L across B=4..16!).
        ks = 4 if nb <= 16 else 2
    if mt is None and sg_m is None:
        if nb <= 16:
            mt, sg_m = 1, 1
        elif nb <= 24:
            mt, sg_m = 2, 2
        elif nb <= 32:
            mt, sg_m = 1, 2
        else:
            mt, sg_m = 2, 2
    else:
        if mt is None:
            mt = 1 if nb <= 16 else 2
        if sg_m is None:
            sg_m = 1
    sgm_eff = max(1, min(4, int(sg_m)))
    tm = (nb + 16 * int(mt) * sgm_eff - 1) // (16 * int(mt) * sgm_eff)
    tpg = int(ks) * sgm_eff * 32
    (yq,) = _woa_tiled_nax_kernel()(
        inputs=[mx.contiguous(x_2d), w_packed, _nb_i32(nb)],
        template=[("R", r), ("G", g), ("K", k_grp), ("MT", int(mt)), ("KS", int(ks)), ("SG_M", sgm_eff)],
        grid=((g * r // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, g * r)],
        output_dtypes=[mx.bfloat16],
    )
    return yq


# ---------------------------------------------------------------------------
# Wave 22: Register-direct Metal 4 NAX dense MXFP8 U2 projection for Engram wkv
# (25600 x 6144 MXFP8, 3 <= nb <= 16: 1.92 -> 0.49ms at nb=8, 1.16 -> 0.49ms at nb=16).
# ---------------------------------------------------------------------------
_ENGRAM_WKV_MXFP8_NAX_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
constexpr int K_BYTES = K;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint n_sg = sg / uint(KS);
const uint ks_id = sg % uint(KS);
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = tile_m * 16;
if (m0 >= nb) return;
const int rem_m = min(16, nb - m0);
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int sg_sub = q4 >> 1;
const int n0 = tile_n * (32 * SG_N) + int(n_sg) * 32;
const int n_00 = n0 + fm, n_01 = n0 + fm + 8, n_10 = n0 + 16 + fm, n_11 = n0 + 16 + fm + 8;
const int gps = GROUPS64 / KS;
const int g_start = int(ks_id) * gps, g_end = g_start + gps;

vec<float, 8> acc0 = vec<float, 8>(0.0f);
vec<float, 8> acc1 = vec<float, 8>(0.0f);
const int r0 = min(fm, rem_m - 1), r1 = min(fm + 8, rem_m - 1);
const bool has_hi = (rem_m > 8);
const device bfloat* xr0 = x + ulong(m0 + r0) * ulong(K) + ulong(16 * q4);
const device bfloat* xr1 = has_hi ? (x + ulong(m0 + r1) * ulong(K) + ulong(16 * q4)) : xr0;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;
const ulong s_off00 = ulong(SCALE_2D ? (n_00 >> 5) : n_00) * ulong(GROUPS32);
const ulong s_off01 = ulong(SCALE_2D ? (n_01 >> 5) : n_01) * ulong(GROUPS32);
const ulong s_off10 = ulong(SCALE_2D ? (n_10 >> 5) : n_10) * ulong(GROUPS32);
const ulong s_off11 = ulong(SCALE_2D ? (n_11 >> 5) : n_11) * ulong(GROUPS32);
const device uchar* wb = (const device uchar*)w;

for (int g = g_start; g < g_end; g += 2) {
    const ulong gw0 = ulong(g) * 64ul, gw1 = gw0 + 64ul;
    const uint4 w00a = *(const device uint4*)(wb + w_off00 + gw0);
    const uint4 w01a = *(const device uint4*)(wb + w_off01 + gw0);
    const uint4 w10a = *(const device uint4*)(wb + w_off10 + gw0);
    const uint4 w11a = *(const device uint4*)(wb + w_off11 + gw0);
    const uint4 w00b = *(const device uint4*)(wb + w_off00 + gw1);
    const uint4 w01b = *(const device uint4*)(wb + w_off01 + gw1);
    const uint4 w10b = *(const device uint4*)(wb + w_off10 + gw1);
    const uint4 w11b = *(const device uint4*)(wb + w_off11 + gw1);
    const ulong g32a = ulong(g * 2 + sg_sub);
    const uint sc00a = uint(scales[s_off00 + g32a]);
    const uint sc01a = uint(scales[s_off01 + g32a]);
    const uint sc10a = uint(scales[s_off10 + g32a]);
    const uint sc11a = uint(scales[s_off11 + g32a]);
    const ulong g32b = g32a + 2ul;
    const uint sc00b = uint(scales[s_off00 + g32b]);
    const uint sc01b = uint(scales[s_off01 + g32b]);
    const uint sc10b = uint(scales[s_off10 + g32b]);
    const uint sc11b = uint(scales[s_off11 + g32b]);

    #pragma clang loop unroll(full)
    for (int sub = 0; sub < 2; ++sub) {
        const uint4 p00 = (sub == 0) ? w00a : w00b, p01 = (sub == 0) ? w01a : w01b;
        const uint4 p10 = (sub == 0) ? w10a : w10b, p11 = (sub == 0) ? w11a : w11b;
        const uint sc00 = (sub == 0) ? sc00a : sc00b;
        const uint sc01 = (sub == 0) ? sc01a : sc01b;
        const uint sc10 = (sub == 0) ? sc10a : sc10b;
        const uint sc11 = (sub == 0) ? sc11a : sc11b;
        const ulong xoff = ulong(g + sub) * 64ul;
        const uint4 x0_01 = *(const device uint4*)(xr0 + xoff);
        const uint4 x0_23 = *(const device uint4*)(xr0 + xoff + 8);
        const uint4 x1_01 = has_hi ? *(const device uint4*)(xr1 + xoff) : uint4(0u);
        const uint4 x1_23 = has_hi ? *(const device uint4*)(xr1 + xoff + 8) : uint4(0u);
        const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
        const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
        const uint u00[4] = {p00.x, p00.y, p00.z, p00.w};
        const uint u01[4] = {p01.x, p01.y, p01.z, p01.w};
        const uint u10[4] = {p10.x, p10.y, p10.z, p10.w};
        const uint u11[4] = {p11.x, p11.y, p11.z, p11.w};
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = v41_fp8x4_unpack(u00[j], sc00);
            const float4 f01 = v41_fp8x4_unpack(u01[j], sc01);
            const float4 f10 = v41_fp8x4_unpack(u10[j], sc10);
            const float4 f11 = v41_fp8x4_unpack(u11[j], sc11);
            vec<bfloat, 8> A, B0, B1;
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
            A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
            A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
            B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
            B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
            B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
            B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);
            v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
        }
    }
}

threadgroup float red[SG_N * 16 * 32];
if (KS == 1) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < rem_m) {
            device bfloat* yp = y + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
            yp[0]  = bfloat(acc0[4 * i + 0]); yp[1]  = bfloat(acc0[4 * i + 1]);
            yp[2]  = bfloat(acc0[4 * i + 2]); yp[3]  = bfloat(acc0[4 * i + 3]);
            yp[16] = bfloat(acc1[4 * i + 0]); yp[17] = bfloat(acc1[4 * i + 1]);
            yp[18] = bfloat(acc1[4 * i + 2]); yp[19] = bfloat(acc1[4 * i + 3]);
        }
    }
} else {
    for (int p = 1; p < KS; ++p) {
        if (int(ks_id) == p) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < rem_m) {
                    threadgroup float* rp = red + n_sg * 512u + r * 32 + fn;
                    if (p == 1) {
                        rp[0]  = acc0[4 * i + 0]; rp[1]  = acc0[4 * i + 1];
                        rp[2]  = acc0[4 * i + 2]; rp[3]  = acc0[4 * i + 3];
                        rp[16] = acc1[4 * i + 0]; rp[17] = acc1[4 * i + 1];
                        rp[18] = acc1[4 * i + 2]; rp[19] = acc1[4 * i + 3];
                    } else {
                        rp[0]  += acc0[4 * i + 0]; rp[1]  += acc0[4 * i + 1];
                        rp[2]  += acc0[4 * i + 2]; rp[3]  += acc0[4 * i + 3];
                        rp[16] += acc1[4 * i + 0]; rp[17] += acc1[4 * i + 1];
                        rp[18] += acc1[4 * i + 2]; rp[19] += acc1[4 * i + 3];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (ks_id == 0u) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < rem_m) {
                threadgroup float* rp = red + n_sg * 512u + r * 32 + fn;
                device bfloat* yp = y + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = bfloat(acc0[4 * i + 0] + rp[0]);  yp[1]  = bfloat(acc0[4 * i + 1] + rp[1]);
                yp[2]  = bfloat(acc0[4 * i + 2] + rp[2]);  yp[3]  = bfloat(acc0[4 * i + 3] + rp[3]);
                yp[16] = bfloat(acc1[4 * i + 0] + rp[16]); yp[17] = bfloat(acc1[4 * i + 1] + rp[17]);
                yp[18] = bfloat(acc1[4 * i + 2] + rp[18]); yp[19] = bfloat(acc1[4 * i + 3] + rp[19]);
            }
        }
    }
}
"""


@functools.cache
def _engram_wkv_mxfp8_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_engram_wkv_mxfp8_nax",
        input_names=["x", "w", "scales", "nb_buf"],
        output_names=["y"],
        header=_WOA_REGDIRECT_NAX_HDR,
        source=_ENGRAM_WKV_MXFP8_NAX_SRC,
    )


def engram_wkv_mxfp8_nax(
    x_2d: mx.array,
    w: mx.array,
    scales: mx.array,
    *,
    ks: int = 2,
    sg_n: int = 1,
) -> mx.array:
    """Register-direct Metal 4 NAX dense MXFP8 U2 projection (row-independent, 3 <= nb <= 16)."""
    from .convert import is_mxfp8_2d_scale_tensor

    nb = int(x_2d.shape[0])
    k_in = int(x_2d.shape[1])
    n_out = int(w.shape[0])
    scale_2d = is_mxfp8_2d_scale_tensor(scales, n_out, k_in)
    tm = (nb + 15) // 16
    tpg = 32 * sg_n * ks
    nt = n_out // (32 * sg_n)
    (y_out,) = _engram_wkv_mxfp8_nax_kernel()(
        inputs=[mx.contiguous(x_2d), mx.contiguous(w), mx.contiguous(scales), _nb_i32(nb)],
        template=[("N_OUT", n_out), ("K", k_in), ("KS", int(ks)), ("SG_N", int(sg_n)), ("SCALE_2D", scale_2d)],
        grid=(nt * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_out


# ---------------------------------------------------------------------------
# Wave 12: Register-direct Metal 4 NAX MXFP4 Fused w13+SwiGLU & Lean w2
# for DSparkBlock (128 experts, topk=3, group_size=32, E2M1 + E8M0).
# Measured 812-834 GB/s (94% of M5 Ultra silicon), -0.9 to -1.9 ms vs stock gather_qmm.
# ---------------------------------------------------------------------------

_MXFP4_NAX_HDR = _FUSED_NAX_HDR + r"""
constant float c_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
// Exact IEEE-754 bfloat16 bit patterns for e==0 (2^-127) and e==1 (2^-126) so subnormals
// (0.5/1.0/1.5 * 2^-127 and 0.5 * 2^-126) NEVER flush to zero even under GPU fast_math!
constant ushort c_e2m1_e0_bf16[8] = {
    0x0000u, 0x0020u, 0x0040u, 0x0060u, 0x0080u, 0x00C0u, 0x0100u, 0x0140u
};
constant ushort c_e2m1_e1_bf16[8] = {
    0x0000u, 0x0040u, 0x0080u, 0x00C0u, 0x0100u, 0x0140u, 0x0180u, 0x01C0u
};
inline bfloat v41_mxfp4_unpack_bf16(uint nib, uchar e) {
    if (e < 2u) {
        const ushort mag = (e == 0u) ? c_e2m1_e0_bf16[nib & 7u] : c_e2m1_e1_bf16[nib & 7u];
        return as_type<bfloat>(ushort(((nib & 8u) << 12) | mag));
    }
    return bfloat(c_e2m1_lut[nib] * as_type<float>(uint(e) << 23));
}
"""

_FUSED_W13_MXFP4_NAX_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
constexpr int K_BYTES  = K / 2;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint is_w3 = (KS == 1) ? sg : (sg >> 1);
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);
const int tile_n = int(threadgroup_position_in_grid.x);
const int num_active = tile_table[0];
const int tile_m_stride = int(threadgroups_per_grid.y);

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int g32_sub = q4 >> 1;
const int n0 = tile_n * 32;

threadgroup float tg_g[16 * 32];
threadgroup float tg_u[16 * 32];

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const int g_start = (KS == 1) ? 0 : int(ks_id) * (GROUPS64 / 2);
const int g_end   = (KS == 1) ? GROUPS64 : ((ks_id == 0) ? (GROUPS64 / 2) : GROUPS64);
const float lim = swiglu_lim[0];

for (int tile_m = int(threadgroup_position_in_grid.y); tile_m < num_active; tile_m += tile_m_stride) {
    const int tpos = 1 + tile_m * 3;
    const int group = tile_table[tpos + 0];
    const int y_row = tile_table[tpos + 1];
    const int tgp_bm = tile_table[tpos + 2];

    const ulong exp_w_off = ulong(group) * ulong(N_OUT) * ulong(K_BYTES);
    const ulong exp_s_off = ulong(group) * ulong(N_OUT) * ulong(GROUPS32);
    const device uchar* w_exp = ((is_w3 == 0) ? (const device uchar*)w1 : (const device uchar*)w3) + exp_w_off;
    const device uchar* s_exp = ((is_w3 == 0) ? s1 : s3) + exp_s_off;

    const int r0 = min(fm, tgp_bm - 1);
    const bool has_hi = (tgp_bm > 8);
    const int r1 = has_hi ? min(fm + 8, tgp_bm - 1) : r0;
    const device bfloat* xrow0 = x + ulong(tok_idx[y_row + r0]) * ulong(K) + ulong(16 * q4);
    const device bfloat* xrow1 = has_hi ? (x + ulong(tok_idx[y_row + r1]) * ulong(K) + ulong(16 * q4)) : xrow0;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    const ulong w_off_q = ulong(8 * q4);
    const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
    const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
    const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
    const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

    for (int g = g_start; g < g_end; ++g) {
        const ulong g_w = ulong(g) * 32ul;
        const uint2 w00 = *(const device uint2*)(w_exp + w_off00 + g_w);
        const uint2 w01 = *(const device uint2*)(w_exp + w_off01 + g_w);
        const uint2 w10 = *(const device uint2*)(w_exp + w_off10 + g_w);
        const uint2 w11 = *(const device uint2*)(w_exp + w_off11 + g_w);

        const ulong sg_idx = ulong(2 * g + g32_sub);
        const uchar e00 = s_exp[ulong(n_00) * ulong(GROUPS32) + sg_idx];
        const uchar e01 = s_exp[ulong(n_01) * ulong(GROUPS32) + sg_idx];
        const uchar e10 = s_exp[ulong(n_10) * ulong(GROUPS32) + sg_idx];
        const uchar e11 = s_exp[ulong(n_11) * ulong(GROUPS32) + sg_idx];

        const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
        const uint4 x0a = *(const device uint4*)(xp0);
        const uint4 x0b = *(const device uint4*)(xp0 + 8);
        uint4 x1a = x0a, x1b = x0b;
        if (has_hi) {
            const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
            x1a = *(const device uint4*)(xp1);
            x1b = *(const device uint4*)(xp1 + 8);
        }
        const bfloat4 xv0[4] = {
            as_type<bfloat4>(uint2(x0a.x, x0a.y)), as_type<bfloat4>(uint2(x0a.z, x0a.w)),
            as_type<bfloat4>(uint2(x0b.x, x0b.y)), as_type<bfloat4>(uint2(x0b.z, x0b.w))
        };
        const bfloat4 xv1[4] = {
            as_type<bfloat4>(uint2(x1a.x, x1a.y)), as_type<bfloat4>(uint2(x1a.z, x1a.w)),
            as_type<bfloat4>(uint2(x1b.x, x1b.y)), as_type<bfloat4>(uint2(x1b.z, x1b.w))
        };

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> A, B0, B1;
            A[0] = xv0[j].x; A[1] = xv0[j].y; A[2] = xv0[j].z; A[3] = xv0[j].w;
            A[4] = xv1[j].x; A[5] = xv1[j].y; A[6] = xv1[j].z; A[7] = xv1[j].w;
            const uint u00 = (j < 2) ? (w00.x >> (16 * j)) : (w00.y >> (16 * (j - 2)));
            const uint u01 = (j < 2) ? (w01.x >> (16 * j)) : (w01.y >> (16 * (j - 2)));
            const uint u10 = (j < 2) ? (w10.x >> (16 * j)) : (w10.y >> (16 * (j - 2)));
            const uint u11 = (j < 2) ? (w11.x >> (16 * j)) : (w11.y >> (16 * (j - 2)));
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                B0[c]     = v41_mxfp4_unpack_bf16((u00 >> (4 * c)) & 15u, e00);
                B0[4 + c] = v41_mxfp4_unpack_bf16((u01 >> (4 * c)) & 15u, e01);
                B1[c]     = v41_mxfp4_unpack_bf16((u10 >> (4 * c)) & 15u, e10);
                B1[4 + c] = v41_mxfp4_unpack_bf16((u11 >> (4 * c)) & 15u, e11);
            }
            v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
        }
    }

    threadgroup float* dst = (is_w3 == 0) ? tg_g : tg_u;
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < tgp_bm) {
                threadgroup float* rp = dst + r * 32 + fn;
                rp[0]  = float(bfloat(acc0[4*i+0])); rp[1]  = float(bfloat(acc0[4*i+1]));
                rp[2]  = float(bfloat(acc0[4*i+2])); rp[3]  = float(bfloat(acc0[4*i+3]));
                rp[16] = float(bfloat(acc1[4*i+0])); rp[17] = float(bfloat(acc1[4*i+1]));
                rp[18] = float(bfloat(acc1[4*i+2])); rp[19] = float(bfloat(acc1[4*i+3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (ks_id == 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = acc0[4*i+0]; rp[1]  = acc0[4*i+1];
                    rp[2]  = acc0[4*i+2]; rp[3]  = acc0[4*i+3];
                    rp[16] = acc1[4*i+0]; rp[17] = acc1[4*i+1];
                    rp[18] = acc1[4*i+2]; rp[19] = acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = float(bfloat(acc0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(acc0[4*i+1] + rp[1]));
                    rp[2]  = float(bfloat(acc0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(acc0[4*i+3] + rp[3]));
                    rp[16] = float(bfloat(acc1[4*i+0] + rp[16])); rp[17] = float(bfloat(acc1[4*i+1] + rp[17]));
                    rp[18] = float(bfloat(acc1[4*i+2] + rp[18])); rp[19] = float(bfloat(acc1[4*i+3] + rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sgs = (KS == 1) ? 2 : 4;
    for (int r = int(sg); r < tgp_bm; r += n_sgs) {
        float gv = tg_g[r * 32 + int(lane)];
        float uv = tg_u[r * 32 + int(lane)];
        if (lim > 0.0f) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        const float sw = (gv / (1.0f + exp(-gv))) * uv;
        const float wt = float(w_sorted[y_row + r]);
        const float v = float(bfloat(sw * wt));
        const float sc = v41_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        out[ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(v, sc);
    }
    if (tile_m + tile_m_stride < num_active) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_LEAN_W2_MXFP4_NAX_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
constexpr int K_BYTES  = K / 2;

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int num_active = tile_table[0];
const int tile_m_stride = int(threadgroups_per_grid.y);

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int g32_sub = q4 >> 1;
const uint n_sg = (KS == 1) ? sg : (sg >> 1);
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);
const int n0 = tile_n * BN + int(n_sg) * 32;

threadgroup float red[2 * 16 * 32];

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const int g_start = (KS == 1) ? 0 : (int(ks_id) * (GROUPS64 / 2));
const int g_end   = (KS == 1) ? GROUPS64 : ((ks_id == 0) ? (GROUPS64 / 2) : GROUPS64);

for (int tile_m = int(threadgroup_position_in_grid.y); tile_m < num_active; tile_m += tile_m_stride) {
    const int tpos = 1 + tile_m * 3;
    const int group = tile_table[tpos + 0];
    const int y_row = tile_table[tpos + 1];
    const int tgp_bm = tile_table[tpos + 2];

    const device uchar* w_exp = (const device uchar*)w + ulong(group) * ulong(N_OUT) * ulong(K_BYTES);
    const device uchar* s_exp = scales + ulong(group) * ulong(N_OUT) * ulong(GROUPS32);

    const int r0 = min(fm, tgp_bm - 1);
    const bool has_hi = (tgp_bm > 8);
    const int r1 = has_hi ? min(fm + 8, tgp_bm - 1) : r0;
    const device bfloat* xrow0 = x + ulong(y_row + r0) * ulong(K) + ulong(16 * q4);
    const device bfloat* xrow1 = has_hi ? (x + ulong(y_row + r1) * ulong(K) + ulong(16 * q4)) : xrow0;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    const ulong w_off_q = ulong(8 * q4);
    const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
    const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
    const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
    const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

    for (int g = g_start; g < g_end; ++g) {
        const ulong g_w = ulong(g) * 32ul;
        const uint2 w00 = *(const device uint2*)(w_exp + w_off00 + g_w);
        const uint2 w01 = *(const device uint2*)(w_exp + w_off01 + g_w);
        const uint2 w10 = *(const device uint2*)(w_exp + w_off10 + g_w);
        const uint2 w11 = *(const device uint2*)(w_exp + w_off11 + g_w);

        const ulong sg_idx = ulong(2 * g + g32_sub);
        const uchar e00 = s_exp[ulong(n_00) * ulong(GROUPS32) + sg_idx];
        const uchar e01 = s_exp[ulong(n_01) * ulong(GROUPS32) + sg_idx];
        const uchar e10 = s_exp[ulong(n_10) * ulong(GROUPS32) + sg_idx];
        const uchar e11 = s_exp[ulong(n_11) * ulong(GROUPS32) + sg_idx];

        const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
        const uint4 x0a = *(const device uint4*)(xp0);
        const uint4 x0b = *(const device uint4*)(xp0 + 8);
        uint4 x1a = x0a, x1b = x0b;
        if (has_hi) {
            const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
            x1a = *(const device uint4*)(xp1);
            x1b = *(const device uint4*)(xp1 + 8);
        }
        const bfloat4 xv0[4] = {
            as_type<bfloat4>(uint2(x0a.x, x0a.y)), as_type<bfloat4>(uint2(x0a.z, x0a.w)),
            as_type<bfloat4>(uint2(x0b.x, x0b.y)), as_type<bfloat4>(uint2(x0b.z, x0b.w))
        };
        const bfloat4 xv1[4] = {
            as_type<bfloat4>(uint2(x1a.x, x1a.y)), as_type<bfloat4>(uint2(x1a.z, x1a.w)),
            as_type<bfloat4>(uint2(x1b.x, x1b.y)), as_type<bfloat4>(uint2(x1b.z, x1b.w))
        };

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> A, B0, B1;
            A[0] = xv0[j].x; A[1] = xv0[j].y; A[2] = xv0[j].z; A[3] = xv0[j].w;
            A[4] = xv1[j].x; A[5] = xv1[j].y; A[6] = xv1[j].z; A[7] = xv1[j].w;
            const uint u00 = (j < 2) ? (w00.x >> (16 * j)) : (w00.y >> (16 * (j - 2)));
            const uint u01 = (j < 2) ? (w01.x >> (16 * j)) : (w01.y >> (16 * (j - 2)));
            const uint u10 = (j < 2) ? (w10.x >> (16 * j)) : (w10.y >> (16 * (j - 2)));
            const uint u11 = (j < 2) ? (w11.x >> (16 * j)) : (w11.y >> (16 * (j - 2)));
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                B0[c]     = v41_mxfp4_unpack_bf16((u00 >> (4 * c)) & 15u, e00);
                B0[4 + c] = v41_mxfp4_unpack_bf16((u01 >> (4 * c)) & 15u, e01);
                B1[c]     = v41_mxfp4_unpack_bf16((u10 >> (4 * c)) & 15u, e10);
                B1[4 + c] = v41_mxfp4_unpack_bf16((u11 >> (4 * c)) & 15u, e11);
            }
            v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
        }
    }

    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < tgp_bm) {
                device bfloat* yp = y + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = bfloat(acc0[4*i+0]); yp[1]  = bfloat(acc0[4*i+1]);
                yp[2]  = bfloat(acc0[4*i+2]); yp[3]  = bfloat(acc0[4*i+3]);
                yp[16] = bfloat(acc1[4*i+0]); yp[17] = bfloat(acc1[4*i+1]);
                yp[18] = bfloat(acc1[4*i+2]); yp[19] = bfloat(acc1[4*i+3]);
            }
        }
    } else {
        threadgroup float* rbase = red + n_sg * 16 * 32;
        if (ks_id == 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = rbase + r * 32 + fn;
                    rp[0]  = acc0[4*i+0]; rp[1]  = acc0[4*i+1];
                    rp[2]  = acc0[4*i+2]; rp[3]  = acc0[4*i+3];
                    rp[16] = acc1[4*i+0]; rp[17] = acc1[4*i+1];
                    rp[18] = acc1[4*i+2]; rp[19] = acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    const threadgroup float* rp = rbase + r * 32 + fn;
                    device bfloat* yp = y + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
                    yp[0]  = bfloat(acc0[4*i+0] + rp[0]);  yp[1]  = bfloat(acc0[4*i+1] + rp[1]);
                    yp[2]  = bfloat(acc0[4*i+2] + rp[2]);  yp[3]  = bfloat(acc0[4*i+3] + rp[3]);
                    yp[16] = bfloat(acc1[4*i+0] + rp[16]); yp[17] = bfloat(acc1[4*i+1] + rp[17]);
                    yp[18] = bfloat(acc1[4*i+2] + rp[18]); yp[19] = bfloat(acc1[4*i+3] + rp[19]);
                }
            }
        }
        if (tile_m + tile_m_stride < num_active) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"""


@functools.cache
def _fused_w13_mxfp4_nax_kernel():
    return mx.fast.metal_kernel(
        name="o25e_fused_w13_mxfp4_nax",
        input_names=["x", "w1", "s1", "w3", "s3", "w_sorted", "tok_idx", "tile_table", "swiglu_lim"],
        output_names=["out"],
        header=_MXFP4_NAX_HDR,
        source=_FUSED_W13_MXFP4_NAX_SRC,
    )


@functools.cache
def _lean_w2_mxfp4_nax_kernel():
    return mx.fast.metal_kernel(
        name="o25e_lean_w2_mxfp4_nax",
        input_names=["x", "w", "scales", "tile_table"],
        output_names=["y"],
        header=_MXFP4_NAX_HDR,
        source=_LEAN_W2_MXFP4_NAX_SRC,
    )


def gather_qmm_fused_w13_mxfp4_nax(
    x: mx.array,
    w1: mx.array,
    s1: mx.array,
    w3: mx.array,
    s3: mx.array,
    w_sorted: mx.array,
    tok_idx: mx.array,
    tile_table: mx.array,
    *,
    swiglu_limit: Optional[float] = None,
    ks: int = 1,
) -> mx.array:
    """Register-direct Metal 4 NAX fused MXFP4 w1+w3+SwiGLU+act_quant (group_size=32)."""
    m_slots = int(tok_idx.shape[0])
    num_experts = int(w1.shape[0])
    n_out = int(w1.shape[1])
    k_in = int(x.shape[-1])
    max_tiles_m = max(1, min(m_slots, (m_slots + num_experts * 15) // 16))
    tiles_m = min(max_tiles_m, 48)
    tpg = 64 if ks == 1 else 128
    (out,) = _fused_w13_mxfp4_nax_kernel()(
        inputs=[
            mx.contiguous(x),
            mx.contiguous(w1), mx.contiguous(s1),
            mx.contiguous(w3), mx.contiguous(s3),
            mx.contiguous(w_sorted.astype(mx.float32)),
            mx.contiguous(tok_idx.astype(mx.int32)),
            mx.contiguous(tile_table.astype(mx.int32)),
            _lim_scalar(float(swiglu_limit or 0.0)),
        ],
        template=[("N_OUT", n_out), ("K", k_in), ("KS", int(ks))],
        grid=((n_out // 32) * tpg, tiles_m, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(m_slots, 1, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def gather_qmm_w2_mxfp4_nax(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    tile_table: mx.array,
    *,
    bn: int = 32,
    ks: int = 2,
) -> mx.array:
    """Register-direct Metal 4 NAX lean MXFP4 w2 (group_size=32)."""
    m_slots = int(x.shape[0])
    num_experts = int(w.shape[0])
    n_out = int(w.shape[1])
    k_in = int(x.shape[-1])
    max_tiles_m = max(1, min(m_slots, (m_slots + num_experts * 15) // 16))
    tiles_m = min(max_tiles_m, 48)
    tpg = (bn // 32) * ks * 32
    (y,) = _lean_w2_mxfp4_nax_kernel()(
        inputs=[
            mx.contiguous(x),
            mx.contiguous(w), mx.contiguous(scales),
            mx.contiguous(tile_table.astype(mx.int32)),
        ],
        template=[("N_OUT", n_out), ("K", k_in), ("BN", int(bn)), ("KS", int(ks))],
        grid=((n_out // bn) * tpg, tiles_m, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(m_slots, 1, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y


_MXFP8_SH_W13_NAX_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
constexpr int K_BYTES  = K;

const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint is_w3 = sg / uint(KS);
const uint ks_id = sg % uint(KS);
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb     = nb_buf[0];

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;
const int n0 = tile_n * 32;
const int m0 = tile_m * (16 * MT);
if (m0 >= nb) return;
const int rem_m = min(16 * MT, nb - m0);

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (is_w3 == 0u) ? (const device uchar*)w1 : (const device uchar*)w3;
const device uchar* s_base = (is_w3 == 0u) ? s1 : s3;
const int gps = GROUPS64 / KS;
const int g_start = int(ks_id) * gps;
const int g_end   = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);
vec<float, 8> acc0_2 = vec<float, 8>(0.0f), acc1_2 = vec<float, 8>(0.0f);

const ulong x_qoff = ulong(16 * q4);
const device bfloat* x00 = x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x01 = x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x10 = x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x11 = x + ulong(m0 + min(16 + fm + 8, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x20 = x + ulong(m0 + min(32 + fm, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x21 = x + ulong(m0 + min(32 + fm + 8, rem_m - 1)) * ulong(K) + x_qoff;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

for (int g = g_start; g < g_end; ++g) {
    const ulong g_w = ulong(g) * 64ul;
    const uint4 w00 = *(const device uint4*)(w_base + w_off00 + g_w);
    const uint4 w01 = *(const device uint4*)(w_base + w_off01 + g_w);
    const uint4 w10 = *(const device uint4*)(w_base + w_off10 + g_w);
    const uint4 w11 = *(const device uint4*)(w_base + w_off11 + g_w);

    const ulong g32 = ulong(g * 2 + sg_sub);
    const uint sc00 = uint(s_base[ulong(SCALE_2D ? tile_n : n_00) * ulong(GROUPS32) + g32]);
    const uint sc01 = SCALE_2D ? sc00 : uint(s_base[ulong(n_01) * ulong(GROUPS32) + g32]);
    const uint sc10 = SCALE_2D ? sc00 : uint(s_base[ulong(n_10) * ulong(GROUPS32) + g32]);
    const uint sc11 = SCALE_2D ? sc00 : uint(s_base[ulong(n_11) * ulong(GROUPS32) + g32]);

    const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
    const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
    const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
    const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

    const ulong xo_g = ulong(g) * 64ul;
    const uint4 a00a = *(const device uint4*)(x00 + xo_g);
    const uint4 a00b = *(const device uint4*)(x00 + xo_g + 8);
    const uint4 a01a = *(const device uint4*)(x01 + xo_g);
    const uint4 a01b = *(const device uint4*)(x01 + xo_g + 8);

    const bfloat4 v00[4] = {as_type<bfloat4>(uint2(a00a.x,a00a.y)), as_type<bfloat4>(uint2(a00a.z,a00a.w)), as_type<bfloat4>(uint2(a00b.x,a00b.y)), as_type<bfloat4>(uint2(a00b.z,a00b.w))};
    const bfloat4 v01[4] = {as_type<bfloat4>(uint2(a01a.x,a01a.y)), as_type<bfloat4>(uint2(a01a.z,a01a.w)), as_type<bfloat4>(uint2(a01b.x,a01b.y)), as_type<bfloat4>(uint2(a01b.z,a01b.w))};

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float4 f00 = v41_fp8x4_unpack(u00[j], sc00);
        const float4 f01 = v41_fp8x4_unpack(u01[j], sc01);
        const float4 f10 = v41_fp8x4_unpack(u10[j], sc10);
        const float4 f11 = v41_fp8x4_unpack(u11[j], sc11);
        vec<bfloat, 8> B0, B1, A;
        B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
        B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
        B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
        B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);

        A[0] = v00[j].x; A[1] = v00[j].y; A[2] = v00[j].z; A[3] = v00[j].w;
        A[4] = v01[j].x; A[5] = v01[j].y; A[6] = v01[j].z; A[7] = v01[j].w;
        v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);

        if (MT >= 2) {
            const device bfloat* p0 = x10 + xo_g + 4 * j;
            const device bfloat* p1 = x11 + xo_g + 4 * j;
            A[0] = p0[0]; A[1] = p0[1]; A[2] = p0[2]; A[3] = p0[3];
            A[4] = p1[0]; A[5] = p1[1]; A[6] = p1[2]; A[7] = p1[3];
            v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
        }
        if (MT >= 3) {
            const device bfloat* p0 = x20 + xo_g + 4 * j;
            const device bfloat* p1 = x21 + xo_g + 4 * j;
            A[0] = p0[0]; A[1] = p0[1]; A[2] = p0[2]; A[3] = p0[3];
            A[4] = p1[0]; A[5] = p1[1]; A[6] = p1[2]; A[7] = p1[3];
            v41_nax_mma_16x32x16(acc0_2, acc1_2, A, B0, B1);
        }
    }
}

threadgroup float tg_g[16 * 32];
threadgroup float tg_u[16 * 32];
const float lim = swiglu_lim[0];
const int n_sgs = 2 * KS;

for (int mt = 0; mt < MT; ++mt) {
    const int base_r = mt * 16;
    if (base_r >= rem_m) break;
    const int chunk_m = min(16, rem_m - base_r);
    const vec<float, 8> a0 = (mt == 0) ? acc0_0 : ((mt == 1) ? acc0_1 : acc0_2);
    const vec<float, 8> a1 = (mt == 0) ? acc1_0 : ((mt == 1) ? acc1_1 : acc1_2);
    threadgroup float* dst = (is_w3 == 0u) ? tg_g : tg_u;
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < chunk_m) {
                threadgroup float* rp = dst + r * 32 + fn;
                rp[0]  = float(bfloat(a0[4*i+0])); rp[1]  = float(bfloat(a0[4*i+1]));
                rp[2]  = float(bfloat(a0[4*i+2])); rp[3]  = float(bfloat(a0[4*i+3]));
                rp[16] = float(bfloat(a1[4*i+0])); rp[17] = float(bfloat(a1[4*i+1]));
                rp[18] = float(bfloat(a1[4*i+2])); rp[19] = float(bfloat(a1[4*i+3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (ks_id == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = a0[4*i+0]; rp[1]  = a0[4*i+1]; rp[2]  = a0[4*i+2]; rp[3]  = a0[4*i+3];
                    rp[16] = a1[4*i+0]; rp[17] = a1[4*i+1]; rp[18] = a1[4*i+2]; rp[19] = a1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = float(bfloat(a0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(a0[4*i+1] + rp[1]));
                    rp[2]  = float(bfloat(a0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(a0[4*i+3] + rp[3]));
                    rp[16] = float(bfloat(a1[4*i+0] + rp[16])); rp[17] = float(bfloat(a1[4*i+1] + rp[17]));
                    rp[18] = float(bfloat(a1[4*i+2] + rp[18])); rp[19] = float(bfloat(a1[4*i+3] + rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = int(sg); r < chunk_m; r += n_sgs) {
        float gv = tg_g[r * 32 + int(lane)];
        float uv = tg_u[r * 32 + int(lane)];
        if (lim > 0.0f) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        const float sw = (gv / (1.0f + exp(-gv))) * uv;
        const float v = float(bfloat(sw));
        const float sc = v41_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        out[ulong(m0 + base_r + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(v, sc);
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_MXFP8_SH_W2_COMB_NAX_SRC = r"""
constexpr int GROUPS64 = K / 64;
constexpr int GROUPS32 = K / 32;
constexpr int K_BYTES  = K;

const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb     = nb_buf[0];

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;
const int n0 = tile_n * 32;
const int m0 = tile_m * (16 * MT);
if (m0 >= nb) return;
const int rem_m = min(16 * MT, nb - m0);

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (const device uchar*)w2;
const int gps = GROUPS64 / KS;
const int g_start = int(sg) * gps;
const int g_end   = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);
vec<float, 8> acc0_2 = vec<float, 8>(0.0f), acc1_2 = vec<float, 8>(0.0f);

const ulong x_qoff = ulong(16 * q4);
const device bfloat* x00 = h + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x01 = h + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x10 = h + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x11 = h + ulong(m0 + min(16 + fm + 8, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x20 = h + ulong(m0 + min(32 + fm, rem_m - 1)) * ulong(K) + x_qoff;
const device bfloat* x21 = h + ulong(m0 + min(32 + fm + 8, rem_m - 1)) * ulong(K) + x_qoff;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

for (int g = g_start; g < g_end; ++g) {
    const ulong g_w = ulong(g) * 64ul;
    const uint4 w00 = *(const device uint4*)(w_base + w_off00 + g_w);
    const uint4 w01 = *(const device uint4*)(w_base + w_off01 + g_w);
    const uint4 w10 = *(const device uint4*)(w_base + w_off10 + g_w);
    const uint4 w11 = *(const device uint4*)(w_base + w_off11 + g_w);

    const ulong g32 = ulong(g * 2 + sg_sub);
    const uint sc00 = uint(s2[ulong(SCALE_2D ? tile_n : n_00) * ulong(GROUPS32) + g32]);
    const uint sc01 = SCALE_2D ? sc00 : uint(s2[ulong(n_01) * ulong(GROUPS32) + g32]);
    const uint sc10 = SCALE_2D ? sc00 : uint(s2[ulong(n_10) * ulong(GROUPS32) + g32]);
    const uint sc11 = SCALE_2D ? sc00 : uint(s2[ulong(n_11) * ulong(GROUPS32) + g32]);

    const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
    const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
    const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
    const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

    const ulong xo_g = ulong(g) * 64ul;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float4 f00 = v41_fp8x4_unpack(u00[j], sc00);
        const float4 f01 = v41_fp8x4_unpack(u01[j], sc01);
        const float4 f10 = v41_fp8x4_unpack(u10[j], sc10);
        const float4 f11 = v41_fp8x4_unpack(u11[j], sc11);
        vec<bfloat, 8> B0, B1, A;
        B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
        B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
        B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
        B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);

        const ulong xo = xo_g + ulong(4 * j);
        {
            const device bfloat* p0 = x00 + xo; const device bfloat* p1 = x01 + xo;
            A[0]=p0[0]; A[1]=p0[1]; A[2]=p0[2]; A[3]=p0[3]; A[4]=p1[0]; A[5]=p1[1]; A[6]=p1[2]; A[7]=p1[3];
            v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
        }
        if (MT >= 2) {
            const device bfloat* p0 = x10 + xo; const device bfloat* p1 = x11 + xo;
            A[0]=p0[0]; A[1]=p0[1]; A[2]=p0[2]; A[3]=p0[3]; A[4]=p1[0]; A[5]=p1[1]; A[6]=p1[2]; A[7]=p1[3];
            v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
        }
        if (MT >= 3) {
            const device bfloat* p0 = x20 + xo; const device bfloat* p1 = x21 + xo;
            A[0]=p0[0]; A[1]=p0[1]; A[2]=p0[2]; A[3]=p0[3]; A[4]=p1[0]; A[5]=p1[1]; A[6]=p1[2]; A[7]=p1[3];
            v41_nax_mma_16x32x16(acc0_2, acc1_2, A, B0, B1);
        }
    }
}

threadgroup float tg_y[16 * 32];
for (int mt = 0; mt < MT; ++mt) {
    const int base_r = mt * 16;
    if (base_r >= rem_m) break;
    const int chunk_m = min(16, rem_m - base_r);
    const vec<float, 8> a0 = (mt == 0) ? acc0_0 : ((mt == 1) ? acc0_1 : acc0_2);
    const vec<float, 8> a1 = (mt == 0) ? acc1_0 : ((mt == 1) ? acc1_1 : acc1_2);
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < chunk_m) {
                threadgroup float* rp = tg_y + r * 32 + fn;
                rp[0]=float(bfloat(a0[4*i+0])); rp[1]=float(bfloat(a0[4*i+1])); rp[2]=float(bfloat(a0[4*i+2])); rp[3]=float(bfloat(a0[4*i+3]));
                rp[16]=float(bfloat(a1[4*i+0])); rp[17]=float(bfloat(a1[4*i+1])); rp[18]=float(bfloat(a1[4*i+2])); rp[19]=float(bfloat(a1[4*i+3]));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (sg == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_y + r * 32 + fn;
                    rp[0]=a0[4*i+0]; rp[1]=a0[4*i+1]; rp[2]=a0[4*i+2]; rp[3]=a0[4*i+3];
                    rp[16]=a1[4*i+0]; rp[17]=a1[4*i+1]; rp[18]=a1[4*i+2]; rp[19]=a1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_y + r * 32 + fn;
                    rp[0]=float(bfloat(a0[4*i+0]+rp[0])); rp[1]=float(bfloat(a0[4*i+1]+rp[1])); rp[2]=float(bfloat(a0[4*i+2]+rp[2])); rp[3]=float(bfloat(a0[4*i+3]+rp[3]));
                    rp[16]=float(bfloat(a1[4*i+0]+rp[16])); rp[17]=float(bfloat(a1[4*i+1]+rp[17])); rp[18]=float(bfloat(a1[4*i+2]+rp[18])); rp[19]=float(bfloat(a1[4*i+3]+rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int col = n0 + int(lane);
    for (int r = int(sg); r < chunk_m; r += KS) {
        const int tok = m0 + base_r + r;
        float acc = tg_y[r * 32 + int(lane)];
        #pragma clang loop unroll(full)
        for (int e = 0; e < TOPK; ++e) {
            const uint slot = inverse[tok * TOPK + e];
            acc += float(routed_sorted[ulong(slot) * ulong(N_OUT) + ulong(col)]);
        }
        y_out[ulong(tok) * ulong(N_OUT) + ulong(col)] = bfloat(acc);
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@functools.cache
def _mxfp8_sh_w13_nax_kernel():
    return mx.fast.metal_kernel(
        name="o25e_mxfp8_sh_w13_nax",
        input_names=["x", "w1", "s1", "w3", "s3", "nb_buf", "swiglu_lim"],
        output_names=["out"],
        header=_WOA_REGDIRECT_NAX_HDR,
        source=_MXFP8_SH_W13_NAX_SRC,
    )


@functools.cache
def _mxfp8_sh_w2_comb_nax_kernel():
    return mx.fast.metal_kernel(
        name="o25e_mxfp8_sh_w2_comb_nax",
        input_names=["h", "w2", "s2", "routed_sorted", "inverse", "nb_buf"],
        output_names=["y_out"],
        header=_WOA_REGDIRECT_NAX_HDR,
        source=_MXFP8_SH_W2_COMB_NAX_SRC,
    )


def shared_w13_mxfp8_nax(
    x_2d: mx.array,
    w1: mx.array,
    s1: mx.array,
    w3: mx.array,
    s3: mx.array,
    *,
    swiglu_limit: float = 0.0,
    ks: int = 2,
) -> mx.array:
    """Single-pass register-direct NAX MXFP8 shared_experts w1 + w3 + SwiGLU + FP8 act_quant."""
    nb = int(x_2d.shape[0])
    k_in = int(x_2d.shape[1])
    n_out = int(w1.shape[0])
    assert int(s1.shape[0]) == int(s3.shape[0]), (
        f"Mismatched s1/s3 scale shapes: {s1.shape} vs {s3.shape}"
    )
    scale_2d = int(int(s1.shape[0]) != n_out)
    # Wave 20: mt=1 (16-row tile, grid.y=tm) for nb<=32 & mt=2 for nb>32 avoids register
    # pressure spills and beats mt=2/3 by -0.22 to -0.27 ms across 40L (100% bit-exact).
    mt = 1 if nb <= 32 else 2
    tm = (nb + 16 * mt - 1) // (16 * mt)
    tpg = 2 * ks * 32
    (h_out,) = _mxfp8_sh_w13_nax_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            mx.contiguous(w1), mx.contiguous(s1),
            mx.contiguous(w3), mx.contiguous(s3),
            _nb_i32(nb),
            _lim_scalar(float(swiglu_limit or 0.0)),
        ],
        template=[("K", k_in), ("N_OUT", n_out), ("MT", mt), ("KS", ks), ("SCALE_2D", scale_2d)],
        grid=((n_out // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return h_out


def shared_w2_combine_mxfp8_nax(
    h_2d: mx.array,
    w2: mx.array,
    s2: mx.array,
    routed_sorted: mx.array,
    inverse: mx.array,
    *,
    topk: int = 3,
    ks: int = 2,
) -> mx.array:
    """Single-pass register-direct NAX MXFP8 shared_experts w2 + topk-expert combine."""
    nb = int(h_2d.shape[0])
    k_in = int(h_2d.shape[1])
    n_out = int(w2.shape[0])
    scale_2d = int(int(s2.shape[0]) != n_out)
    # Wave 20: mt=1 for nb<=32 & mt=2 for nb>32 avoids register spills (100% bit-exact).
    mt = 1 if nb <= 32 else 2
    tm = (nb + 16 * mt - 1) // (16 * mt)
    tpg = ks * 32
    (y_out,) = _mxfp8_sh_w2_comb_nax_kernel()(
        inputs=[
            mx.contiguous(h_2d),
            mx.contiguous(w2), mx.contiguous(s2),
            mx.contiguous(routed_sorted),
            mx.contiguous(inverse),
            _nb_i32(nb),
        ],
        template=[("K", k_in), ("N_OUT", n_out), ("MT", mt), ("KS", ks), ("TOPK", int(topk)), ("SCALE_2D", scale_2d)],
        grid=((n_out // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return y_out


# ---------------------------------------------------------------------------
# 10. Wave 14B: Grid Split-K Register-Direct Metal 4 NAX Shared Experts
#     Uses (16,32,16) for nb<=16, (32,32,16) (177.4 TFLOP/s!) for 17<=nb<=32,
#     and single-weight-pass (32,32,16)+(16,32,16) for 33<=nb<=48.
#     Grid Split-K eliminates the 72-TG/80-core under-occupancy bottleneck on
#     shared_w13 (576 TGs) and shared_w2_combine (320 TGs).
# ---------------------------------------------------------------------------

_SH_W13_SPLITK_P1_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = K;
constexpr int BM_TILE = USE_32 ? 32 : 16;

const uint lane = thread_index_in_simdgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int sk_id = int(threadgroup_position_in_grid.y);
const int is_w3 = int(threadgroup_position_in_grid.z);
const int nb = nb_buf[0];

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int n0 = tile_n * 32;

const int n_00 = n0 + fm;
const int n_01 = n0 + fm + 8;
const int n_10 = n0 + 16 + fm;
const int n_11 = n0 + 16 + fm + 8;

const int g_per = GROUPS / SPLIT_K;
const int g_start = sk_id * g_per;
const int g_end = (sk_id == SPLIT_K - 1) ? GROUPS : (g_start + g_per);

const device uchar* wb = (is_w3 == 0) ? (const device uchar*)w1 : (const device uchar*)w3;
const device bfloat* sb = (is_w3 == 0) ? s1 : s3;
const device bfloat* bb = (is_w3 == 0) ? b1 : b3;

const ulong w_off_q = ulong(16 * q4);
const ulong w_off00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong w_off01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong w_off10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong w_off11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

const device bfloat* x0 = x + ulong(min(fm, nb - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x1 = x + ulong(min(fm + 8, nb - 1)) * ulong(K) + ulong(16 * q4);
const device bfloat* x2 = USE_32 ? (x + ulong(min(fm + 16, nb - 1)) * ulong(K) + ulong(16 * q4)) : x0;
const device bfloat* x3 = USE_32 ? (x + ulong(min(fm + 24, nb - 1)) * ulong(K) + ulong(16 * q4)) : x1;
const device bfloat* x4 = HAS_TAIL16 ? (x + ulong(min(32 + fm, nb - 1)) * ulong(K) + ulong(16 * q4)) : x0;
const device bfloat* x5 = HAS_TAIL16 ? (x + ulong(min(32 + fm + 8, nb - 1)) * ulong(K) + ulong(16 * q4)) : x1;

constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    BM_TILE, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c = op.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a)>,
    metal::remove_addrspace_t<decltype(ct_b)>,
    float>();
#pragma clang loop unroll(full)
for (short i = 0; i < (USE_32 ? 32 : 16); ++i) ct_c[i] = 0.0f;

constexpr auto desc16 = mpp::tensor_ops::matmul2d_descriptor(
    16, 32, 16, false, true, true,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc16, metal::execution_simdgroup> op16;
auto ct_a16 = op16.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_b16 = op16.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto ct_c16 = op16.template get_destination_cooperative_tensor<
    metal::remove_addrspace_t<decltype(ct_a16)>,
    metal::remove_addrspace_t<decltype(ct_b16)>,
    float>();
if (HAS_TAIL16) {
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; ++i) ct_c16[i] = 0.0f;
}

for (int g = g_start; g < g_end; ++g) {
    const ulong g_w = ulong(g) * 64ul;
    const uint4 w00 = *(const device uint4*)(wb + w_off00 + g_w);
    const uint4 w01 = *(const device uint4*)(wb + w_off01 + g_w);
    const uint4 w10 = *(const device uint4*)(wb + w_off10 + g_w);
    const uint4 w11 = *(const device uint4*)(wb + w_off11 + g_w);

    const float sc00 = float(sb[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
    const float bi00 = float(bb[ulong(n_00) * ulong(GROUPS) + ulong(g)]);
    const float sc01 = float(sb[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
    const float bi01 = float(bb[ulong(n_01) * ulong(GROUPS) + ulong(g)]);
    const float sc10 = float(sb[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
    const float bi10 = float(bb[ulong(n_10) * ulong(GROUPS) + ulong(g)]);
    const float sc11 = float(sb[ulong(n_11) * ulong(GROUPS) + ulong(g)]);
    const float bi11 = float(bb[ulong(n_11) * ulong(GROUPS) + ulong(g)]);

    const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
    const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
    const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
    const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
        const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
        const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
        const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
        ct_b[0] = bfloat(f00.x); ct_b[1] = bfloat(f00.y); ct_b[2] = bfloat(f00.z); ct_b[3] = bfloat(f00.w);
        ct_b[4] = bfloat(f01.x); ct_b[5] = bfloat(f01.y); ct_b[6] = bfloat(f01.z); ct_b[7] = bfloat(f01.w);
        ct_b[8] = bfloat(f10.x); ct_b[9] = bfloat(f10.y); ct_b[10] = bfloat(f10.z); ct_b[11] = bfloat(f10.w);
        ct_b[12] = bfloat(f11.x); ct_b[13] = bfloat(f11.y); ct_b[14] = bfloat(f11.z); ct_b[15] = bfloat(f11.w);

        const ulong xo = ulong(g) * 64ul + ulong(4 * j);
        const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x0 + xo);
        const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x1 + xo);
        ct_a[0] = a0[0]; ct_a[1] = a0[1]; ct_a[2] = a0[2]; ct_a[3] = a0[3];
        ct_a[4] = a1[0]; ct_a[5] = a1[1]; ct_a[6] = a1[2]; ct_a[7] = a1[3];
        if (USE_32) {
            const packed_bfloat4 a2 = *(const device packed_bfloat4*)(x2 + xo);
            const packed_bfloat4 a3 = *(const device packed_bfloat4*)(x3 + xo);
            ct_a[8]  = a2[0]; ct_a[9]  = a2[1]; ct_a[10] = a2[2]; ct_a[11] = a2[3];
            ct_a[12] = a3[0]; ct_a[13] = a3[1]; ct_a[14] = a3[2]; ct_a[15] = a3[3];
        }
        op.run(ct_a, ct_b, ct_c);
        if (HAS_TAIL16) {
            const packed_bfloat4 a4 = *(const device packed_bfloat4*)(x4 + xo);
            const packed_bfloat4 a5 = *(const device packed_bfloat4*)(x5 + xo);
            ct_a16[0] = a4[0]; ct_a16[1] = a4[1]; ct_a16[2] = a4[2]; ct_a16[3] = a4[3];
            ct_a16[4] = a5[0]; ct_a16[5] = a5[1]; ct_a16[6] = a5[2]; ct_a16[7] = a5[3];
            #pragma clang loop unroll(full)
            for (short bi_i = 0; bi_i < 16; ++bi_i) ct_b16[bi_i] = ct_b[bi_i];
            op16.run(ct_a16, ct_b16, ct_c16);
        }
    }
}

const ulong base = ulong(is_w3 * SPLIT_K + sk_id) * ulong(nb) * ulong(N_OUT);
if (!USE_32) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < nb) {
            device float* yp = y_part + base + ulong(r) * ulong(N_OUT) + ulong(n0 + fn);
            yp[0]  = ct_c[4*i+0];   yp[1]  = ct_c[4*i+1];
            yp[2]  = ct_c[4*i+2];   yp[3]  = ct_c[4*i+3];
            yp[16] = ct_c[8+4*i+0]; yp[17] = ct_c[8+4*i+1];
            yp[18] = ct_c[8+4*i+2]; yp[19] = ct_c[8+4*i+3];
        }
    }
} else {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
        auto idx = ct_c.get_multidimensional_index(i);
        const int r = int(idx[1]);
        if (r < nb) {
            y_part[base + ulong(r) * ulong(N_OUT) + ulong(n0 + int(idx[0]))] = ct_c[i];
        }
    }
    if (HAS_TAIL16) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = 32 + fm + 8 * i;
            if (r < nb) {
                device float* yp = y_part + base + ulong(r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = ct_c16[4*i+0];   yp[1]  = ct_c16[4*i+1];
                yp[2]  = ct_c16[4*i+2];   yp[3]  = ct_c16[4*i+3];
                yp[16] = ct_c16[8+4*i+0]; yp[17] = ct_c16[8+4*i+1];
                yp[18] = ct_c16[8+4*i+2]; yp[19] = ct_c16[8+4*i+3];
            }
        }
    }
}
"""

_SH_W13_SPLITK_P2_SRC = r"""
const uint lane = thread_index_in_simdgroup;
const int grp = int(thread_position_in_grid.x) / 32;
const int r = int(threadgroup_position_in_grid.y);
const int nb = nb_buf[0];
if (r >= nb) return;
const int col = grp * 32 + int(lane);
const ulong stride = ulong(nb) * ulong(N_OUT);
const ulong off = ulong(r) * ulong(N_OUT) + ulong(col);
float gv = 0.0f, uv = 0.0f;
#pragma clang loop unroll(full)
for (int sk = 0; sk < SPLIT_K; ++sk) {
    gv += y_part[ulong(sk) * stride + off];
    uv += y_part[ulong(SPLIT_K + sk) * stride + off];
}
gv = float(bfloat(gv));
uv = float(bfloat(uv));
const float lim = limit_buf[0];
if (lim > 0.0f) { gv = min(gv, lim); uv = clamp(uv, -lim, lim); }
const float sw = float(bfloat((gv / (1.0f + exp(-gv))) * uv));
const float sc = v41_act_scale_f(max(simd_max(abs(sw)), 1e-4f));
out[off] = v41_act_quant_bf16(sw, sc);
"""

_SH_W2_SPLITK_P1_SRC = (
    _SH_W13_SPLITK_P1_SRC
    .replace("const int is_w3 = int(threadgroup_position_in_grid.z);", "const int is_w3 = 0;")
    .replace("const device uchar* wb = (is_w3 == 0) ? (const device uchar*)w1 : (const device uchar*)w3;", "const device uchar* wb = (const device uchar*)w2;")
    .replace("const device bfloat* sb = (is_w3 == 0) ? s1 : s3;", "const device bfloat* sb = s2;")
    .replace("const device bfloat* bb = (is_w3 == 0) ? b1 : b3;", "const device bfloat* bb = b2;")
)

_SH_W2_SPLITK_P2_SRC = r"""
const uint col4 = thread_position_in_grid.x;
const uint r = thread_position_in_grid.y;
const uint nb = uint(nb_buf[0]);
if (r >= nb || col4 * 4u >= uint(N_OUT)) return;
const ulong stride = ulong(nb) * ulong(N_OUT);
const ulong off = ulong(r) * ulong(N_OUT) + ulong(col4 * 4u);
float4 s = float4(0.0f);
#pragma clang loop unroll(full)
for (int sk = 0; sk < SPLIT_K; ++sk) {
    s += *(const device float4*)(y_part + ulong(sk) * stride + off);
}
s = float4(bfloat4(s));
const ulong inv_base = ulong(r) * 6ul;
#pragma clang loop unroll(full)
for (uint k = 0u; k < 6u; ++k) {
    const uint src_row = inverse[inv_base + k];
    s += float4(*(const device packed_bfloat4*)(routed_sorted + ulong(src_row) * ulong(N_OUT) + ulong(col4 * 4u)));
}
*(device packed_bfloat4*)(out + off) = packed_bfloat4(bfloat4(s));
"""


@functools.cache
def _shared_w13_splitk_p1_kernel():
    return mx.fast.metal_kernel(
        name="v41_shared_w13_splitk_p1",
        input_names=["x", "w1", "s1", "b1", "w3", "s3", "b3", "nb_buf"],
        output_names=["y_part"],
        header=_FUSED_NAX_HDR,
        source=_SH_W13_SPLITK_P1_SRC,
    )


@functools.cache
def _shared_w13_splitk_p2_kernel():
    return mx.fast.metal_kernel(
        name="v41_shared_w13_splitk_p2",
        input_names=["y_part", "nb_buf", "limit_buf"],
        output_names=["out"],
        header=_FUSED_NAX_HDR,
        source=_SH_W13_SPLITK_P2_SRC,
    )


@functools.cache
def _shared_w2_splitk_p1_kernel():
    return mx.fast.metal_kernel(
        name="v41_shared_w2_splitk_p1",
        input_names=["x", "w2", "s2", "b2", "nb_buf"],
        output_names=["y_part"],
        header=_FUSED_NAX_HDR,
        source=_SH_W2_SPLITK_P1_SRC,
    )


@functools.cache
def _shared_w2_splitk_p2_kernel():
    return mx.fast.metal_kernel(
        name="v41_shared_w2_splitk_p2",
        input_names=["y_part", "routed_sorted", "inverse", "nb_buf"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SH_W2_SPLITK_P2_SRC,
    )


def shared_w13_splitk_nax(
    x: mx.array,
    w1: mx.array,
    s1: mx.array,
    b1: mx.array,
    w3: mx.array,
    s3: mx.array,
    b3: mx.array,
    *,
    swiglu_limit: float = 0.0,
    split_k: int = 4,
) -> mx.array:
    """Grid Split-K Metal 4 NAX shared w1+w3 + fused SwiGLU + FP8 act_quant (nb in 1..48)."""
    nb, k_in = int(x.shape[0]), int(x.shape[1])
    n_out = int(w1.shape[0])
    nb_a = _nb_i32(nb)
    u32 = 1 if nb >= 17 else 0
    ht16 = 1 if nb > 32 else 0
    (y_part,) = _shared_w13_splitk_p1_kernel()(
        inputs=[
            mx.contiguous(x),
            mx.contiguous(w1), mx.contiguous(s1), mx.contiguous(b1),
            mx.contiguous(w3), mx.contiguous(s3), mx.contiguous(b3),
            nb_a,
        ],
        template=[
            ("N_OUT", n_out), ("K", k_in), ("SPLIT_K", int(split_k)),
            ("USE_32", u32), ("HAS_TAIL16", ht16),
        ],
        grid=((n_out // 32) * 32, int(split_k), 2),
        threadgroup=(32, 1, 1),
        output_shapes=[(2 * int(split_k), nb, n_out)],
        output_dtypes=[mx.float32],
    )
    (out,) = _shared_w13_splitk_p2_kernel()(
        inputs=[y_part, nb_a, _lim_scalar(float(swiglu_limit or 0.0))],
        template=[("N_OUT", n_out), ("SPLIT_K", int(split_k))],
        grid=(n_out, nb, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out


def shared_w2_combine_splitk_nax(
    x: mx.array,
    w2: mx.array,
    s2: mx.array,
    b2: mx.array,
    routed_sorted: mx.array,
    inverse: mx.array,
    *,
    split_k: int = 2,
) -> mx.array:
    """Grid Split-K Metal 4 NAX shared w2 + fused 6-expert combine_sorted_experts (nb in 1..48)."""
    nb, k_in = int(x.shape[0]), int(x.shape[1])
    n_out = int(w2.shape[0])
    nb_a = _nb_i32(nb)
    u32 = 1 if nb >= 17 else 0
    ht16 = 1 if nb > 32 else 0
    (y_part,) = _shared_w2_splitk_p1_kernel()(
        inputs=[
            mx.contiguous(x),
            mx.contiguous(w2), mx.contiguous(s2), mx.contiguous(b2),
            nb_a,
        ],
        template=[
            ("N_OUT", n_out), ("K", k_in), ("SPLIT_K", int(split_k)),
            ("USE_32", u32), ("HAS_TAIL16", ht16),
        ],
        grid=((n_out // 32) * 32, int(split_k), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(int(split_k), nb, n_out)],
        output_dtypes=[mx.float32],
    )
    (out,) = _shared_w2_splitk_p2_kernel()(
        inputs=[
            y_part,
            mx.contiguous(routed_sorted.reshape(-1, n_out)),
            mx.contiguous(inverse.astype(mx.uint32)),
            nb_a,
        ],
        template=[("N_OUT", n_out), ("SPLIT_K", int(split_k))],
        grid=(n_out // 4, nb, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(nb, n_out)],
        output_dtypes=[mx.bfloat16],
    )
    return out


# ---------------------------------------------------------------------------
# 10. Wave 26B: Hardware-Native Contiguous NAX Tile-Major Weight Repacking
#     (0.00 GiB extra RAM for routed MoE, 0.000000 bit-exact parity,
#      808+ GB/s on M5 Ultra, 1.7-1.9x faster prefill, zero tail imbalance)
# ---------------------------------------------------------------------------

def tiled_weights_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_TILED_WEIGHTS", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


def tiled_dense_enabled() -> bool:
    raw = os.environ.get("OMLX_V41_TILED_DENSE", "1").strip().lower()
    return raw not in ("", "0", "false", "no", "off")


_REPACK_W13_2B_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = (K * 2) / 8;
constexpr int N_TILES = N_OUT / 32;
const uint lane = thread_index_in_simdgroup;
const uint is_w3 = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int e_id   = int(threadgroup_position_in_grid.y);
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int n0 = tile_n * 32;
const int n_00 = n0 + fm, n_01 = n0 + fm + 8, n_10 = n0 + 16 + fm, n_11 = n0 + 16 + fm + 8;

const ulong exp_w_off = ulong(e_id) * ulong(N_OUT) * ulong(K_BYTES);
const ulong exp_s_off = ulong(e_id) * ulong(N_OUT) * ulong(GROUPS);
const device uchar* w_exp = ((is_w3 == 0) ? (const device uchar*)w1 : (const device uchar*)w3) + exp_w_off;
const device bfloat* s_exp = ((is_w3 == 0) ? s1 : s3) + exp_s_off;
const device bfloat* b_exp = ((is_w3 == 0) ? b1 : b3) + exp_s_off;

const ulong w_off_q = ulong(4 * q4);
const ulong o00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong o01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong o10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong o11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

const ulong base = ((ulong(e_id) * ulong(N_TILES) + ulong(tile_n)) * 2ul + ulong(is_w3)) * ulong(GROUPS) * 160ul;
device uint* dst_base = w_packed + base;

for (int g = 0; g < GROUPS; ++g) {
    const ulong gw = ulong(g) * 16ul;
    uint4 wv;
    wv.x = *(const device uint*)(w_exp + o00 + gw);
    wv.y = *(const device uint*)(w_exp + o01 + gw);
    wv.z = *(const device uint*)(w_exp + o10 + gw);
    wv.w = *(const device uint*)(w_exp + o11 + gw);
    device uint* gp = dst_base + ulong(g) * 160ul;
    *(device uint4*)(gp + lane * 4u) = wv;
    if (q4 == 0) {
        uint4 sb;
        sb.x = as_type<uint>(packed_bfloat2(s_exp[ulong(n_00)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_00)*ulong(GROUPS)+ulong(g)]));
        sb.y = as_type<uint>(packed_bfloat2(s_exp[ulong(n_01)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_01)*ulong(GROUPS)+ulong(g)]));
        sb.z = as_type<uint>(packed_bfloat2(s_exp[ulong(n_10)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_10)*ulong(GROUPS)+ulong(g)]));
        sb.w = as_type<uint>(packed_bfloat2(s_exp[ulong(n_11)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_11)*ulong(GROUPS)+ulong(g)]));
        *(device uint4*)(gp + 128u + uint(fm) * 4u) = sb;
    }
}
"""

_REPACK_3B_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_BYTES = (K * 3) / 8;
constexpr int N_TILES = N_OUT / 32;
const uint lane = thread_index_in_simdgroup;
const uint is_w3 = IS_PAIR ? simdgroup_index_in_threadgroup : 0u;
const int tile_n = int(threadgroup_position_in_grid.x);
const int e_id   = int(threadgroup_position_in_grid.y);
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int n0 = tile_n * 32;
const int n_00 = n0 + fm, n_01 = n0 + fm + 8, n_10 = n0 + 16 + fm, n_11 = n0 + 16 + fm + 8;

const ulong exp_w_off = ulong(e_id) * ulong(N_OUT) * ulong(K_BYTES);
const ulong exp_s_off = ulong(e_id) * ulong(N_OUT) * ulong(GROUPS);
const device uchar* w_exp = ((is_w3 == 0) ? (const device uchar*)w1 : (const device uchar*)w3) + exp_w_off;
const device bfloat* s_exp = ((is_w3 == 0) ? s1 : s3) + exp_s_off;
const device bfloat* b_exp = ((is_w3 == 0) ? b1 : b3) + exp_s_off;

const ulong w_off_q = ulong(6 * q4);
const ulong o00 = ulong(n_00) * ulong(K_BYTES) + w_off_q;
const ulong o01 = ulong(n_01) * ulong(K_BYTES) + w_off_q;
const ulong o10 = ulong(n_10) * ulong(K_BYTES) + w_off_q;
const ulong o11 = ulong(n_11) * ulong(K_BYTES) + w_off_q;

const ulong base = IS_PAIR
    ? (((ulong(e_id) * ulong(N_TILES) + ulong(tile_n)) * 2ul + ulong(is_w3)) * ulong(GROUPS) * 224ul)
    : ((ulong(e_id) * ulong(N_TILES) + ulong(tile_n)) * ulong(GROUPS) * 224ul);
device uint* dst_base = w_packed + base;

for (int g = 0; g < GROUPS; ++g) {
    const ulong gw = ulong(g) * 24ul;
    const device ushort* h00 = (const device ushort*)(w_exp + o00 + gw);
    const device ushort* h01 = (const device ushort*)(w_exp + o01 + gw);
    const device ushort* h10 = (const device ushort*)(w_exp + o10 + gw);
    const device ushort* h11 = (const device ushort*)(w_exp + o11 + gw);
    uint2 p0 = uint2(uint(h00[0]) | (uint(h00[1]) << 16), uint(h00[2]) | (uint(h01[0]) << 16));
    uint2 p1 = uint2(uint(h01[1]) | (uint(h01[2]) << 16), uint(h10[0]) | (uint(h10[1]) << 16));
    uint2 p2 = uint2(uint(h10[2]) | (uint(h11[0]) << 16), uint(h11[1]) | (uint(h11[2]) << 16));
    device uint* gp = dst_base + ulong(g) * 224ul;
    *(device uint2*)(gp + lane * 2u) = p0;
    *(device uint2*)(gp + 64u + lane * 2u) = p1;
    *(device uint2*)(gp + 128u + lane * 2u) = p2;
    if (q4 == 0) {
        uint4 sb;
        sb.x = as_type<uint>(packed_bfloat2(s_exp[ulong(n_00)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_00)*ulong(GROUPS)+ulong(g)]));
        sb.y = as_type<uint>(packed_bfloat2(s_exp[ulong(n_01)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_01)*ulong(GROUPS)+ulong(g)]));
        sb.z = as_type<uint>(packed_bfloat2(s_exp[ulong(n_10)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_10)*ulong(GROUPS)+ulong(g)]));
        sb.w = as_type<uint>(packed_bfloat2(s_exp[ulong(n_11)*ulong(GROUPS)+ulong(g)], b_exp[ulong(n_11)*ulong(GROUPS)+ulong(g)]));
        *(device uint4*)(gp + 192u + uint(fm) * 4u) = sb;
    }
}
"""

_REPACK_DENSE_AFF8_SRC = r"""
constexpr int GROUPS = K / 64;
const uint lane = thread_index_in_simdgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int n0 = tile_n * 32;
const int n_00 = n0 + fm, n_01 = n0 + fm + 8, n_10 = n0 + 16 + fm, n_11 = n0 + 16 + fm + 8;

const device uchar* w_base = (const device uchar*)w;
const ulong w_off_q = ulong(16 * q4);
const ulong o00 = ulong(n_00) * ulong(K) + w_off_q;
const ulong o01 = ulong(n_01) * ulong(K) + w_off_q;
const ulong o10 = ulong(n_10) * ulong(K) + w_off_q;
const ulong o11 = ulong(n_11) * ulong(K) + w_off_q;

device uint* dst_base = w_packed + ulong(tile_n) * ulong(GROUPS) * 544ul;

for (int g = 0; g < GROUPS; ++g) {
    const ulong gw = ulong(g) * 64ul;
    device uint* gp = dst_base + ulong(g) * 544ul;
    *(device uint4*)(gp + lane * 4u)        = *(const device uint4*)(w_base + o00 + gw);
    *(device uint4*)(gp + 128u + lane * 4u) = *(const device uint4*)(w_base + o01 + gw);
    *(device uint4*)(gp + 256u + lane * 4u) = *(const device uint4*)(w_base + o10 + gw);
    *(device uint4*)(gp + 384u + lane * 4u) = *(const device uint4*)(w_base + o11 + gw);
    if (q4 == 0) {
        uint4 sb;
        sb.x = as_type<uint>(packed_bfloat2(s[ulong(n_00)*ulong(GROUPS)+ulong(g)], b[ulong(n_00)*ulong(GROUPS)+ulong(g)]));
        sb.y = as_type<uint>(packed_bfloat2(s[ulong(n_01)*ulong(GROUPS)+ulong(g)], b[ulong(n_01)*ulong(GROUPS)+ulong(g)]));
        sb.z = as_type<uint>(packed_bfloat2(s[ulong(n_10)*ulong(GROUPS)+ulong(g)], b[ulong(n_10)*ulong(GROUPS)+ulong(g)]));
        sb.w = as_type<uint>(packed_bfloat2(s[ulong(n_11)*ulong(GROUPS)+ulong(g)], b[ulong(n_11)*ulong(GROUPS)+ulong(g)]));
        *(device uint4*)(gp + 512u + uint(fm) * 4u) = sb;
    }
}
"""

_SORTED_TILE_TABLE_SRC = r"""
const uint tid = thread_index_in_threadgroup;
const int M = int(indices_shape[0]);
threadgroup atomic_int cnt[NE];
threadgroup int off_tg[NE + 1];
threadgroup int tile_off[NE + 1];

for (uint e = tid; e < uint(NE); e += 256u) atomic_store_explicit(&cnt[e], 0, memory_order_relaxed);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int i = int(tid); i < M; i += 256) {
    const int e = int(indices[i]);
    if (e >= 0 && e < NE) atomic_fetch_add_explicit(&cnt[e], 1, memory_order_relaxed);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (tid == 0u) {
    int sum = 0, tsum = 0;
    for (int e = 0; e < NE; ++e) {
        const int c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
        off_tg[e] = sum;
        tile_off[e] = tsum;
        sum += c;
        tsum += (c + BM - 1) / BM;
    }
    off_tg[NE] = sum;
    tile_off[NE] = tsum;
    tile_table[0] = tsum;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (uint e = tid; e < uint(NE); e += 256u) {
    const int c = off_tg[e + 1] - off_tg[e];
    if (c > 0) {
        const int y0 = off_tg[e];
        int t = tile_off[e];
        for (int s = 0; s < c; s += BM) {
            const int bm = min(BM, c - s);
            const int p = 1 + t * 3;
            tile_table[p + 0] = int(e);
            tile_table[p + 1] = y0 + s;
            tile_table[p + 2] = bm;
            ++t;
        }
    }
}
"""

_FUSED_W13_TILED_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int N_TILES = N_OUT / 32;
constexpr int G_STRIDE = (BITS == 2) ? 160 : 224;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const uint is_w3 = (KS == 1) ? sg : (sg >> 1);
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);
const int num_active = tile_table[0];
const int total_work = num_active * N_TILES;
const int wid_stride = int(threadgroups_per_grid.x);
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
threadgroup float tg_g[16 * 32];
threadgroup float tg_u[16 * 32];
threadgroup int tg_wid;
const int g_start = (KS == 1) ? 0 : int(ks_id) * (GROUPS / 2);
const int g_end   = (KS == 1) ? GROUPS : ((ks_id == 0) ? (GROUPS / 2) : GROUPS);
const float lim = swiglu_lim[0];

int static_wid = int(threadgroup_position_in_grid.x);
while (true) {
    int wid;
    if (DYN_QUEUE) {
        if (tid == 0u) tg_wid = atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(const_cast<device int*>(work_ctr)), 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wid = tg_wid;
    } else {
        wid = static_wid;
        static_wid += wid_stride;
    }
    if (wid >= total_work) break;

    const int tile_m = wid / N_TILES;
    const int tile_n = wid - tile_m * N_TILES;
    const int n0 = tile_n * 32;
    const int tpos = 1 + tile_m * 3;
    const int group = tile_table[tpos + 0];
    const int y_row = tile_table[tpos + 1];
    const int tgp_bm = tile_table[tpos + 2];
    const bool has_hi = (tgp_bm > 8);

    const int r0 = min(fm, tgp_bm - 1);
    const int r1 = min(fm + 8, tgp_bm - 1);
    const ulong xr0 = DIRECT_X ? ulong(y_row + r0) : ulong(tok_idx[y_row + r0]);
    const ulong xr1 = DIRECT_X ? ulong(y_row + r1) : ulong(tok_idx[y_row + r1]);
    const device bfloat* xrow0 = x + xr0 * ulong(K) + ulong(16 * q4);
    const device bfloat* xrow1 = has_hi ? (x + xr1 * ulong(K) + ulong(16 * q4)) : xrow0;

    const ulong base = ((ulong(group) * ulong(N_TILES) + ulong(tile_n)) * 2ul + ulong(is_w3)) * ulong(GROUPS) * ulong(G_STRIDE);
    const device uint* tp_base = w_packed + base;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    if (BITS == 2) {
        if (UNROLL == 2 && (GROUPS % (2 * KS) == 0)) {
            for (int g = g_start; g < g_end; g += 2) {
                const device uint* gp0 = tp_base + ulong(g) * 160ul;
                const device uint* gp1 = gp0 + 160ul;
                const uint4 wa = *(const device uint4*)(gp0 + lane * 4u);
                const uint4 sba = *(const device uint4*)(gp0 + 128u + uint(fm) * 4u);
                const uint4 wb = *(const device uint4*)(gp1 + lane * 4u);
                const uint4 sbb = *(const device uint4*)(gp1 + 128u + uint(fm) * 4u);
                #pragma clang loop unroll(full)
                for (int sub = 0; sub < 2; ++sub) {
                    const uint4 wv = (sub == 0) ? wa : wb;
                    const uint4 sb = (sub == 0) ? sba : sbb;
                    const bfloat2 sb00 = as_type<bfloat2>(sb.x), sb01 = as_type<bfloat2>(sb.y);
                    const bfloat2 sb10 = as_type<bfloat2>(sb.z), sb11 = as_type<bfloat2>(sb.w);
                    const float sc00 = float(sb00.x), bi00 = float(sb00.y);
                    const float sc01 = float(sb01.x), bi01 = float(sb01.y);
                    const float sc10 = float(sb10.x), bi10 = float(sb10.y);
                    const float sc11 = float(sb11.x), bi11 = float(sb11.y);
                    const device bfloat* xp0 = xrow0 + ulong(g + sub) * 64ul;
                    const device bfloat* xp1 = xrow1 + ulong(g + sub) * 64ul;
                    const uint4 x0_01 = *(const device uint4*)(xp0), x0_23 = *(const device uint4*)(xp0 + 8);
                    const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
                    const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
                    const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
                    const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        vec<bfloat, 8> A, B0, B1;
                        const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                        const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                        A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                        A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                        #pragma clang loop unroll(full)
                        for (int c = 0; c < 4; ++c) {
                            const int bit = 2 * (4 * j + c);
                            B0[c]     = bfloat(fma(sc00, float((wv.x >> bit) & 3u), bi00));
                            B0[4 + c] = bfloat(fma(sc01, float((wv.y >> bit) & 3u), bi01));
                            B1[c]     = bfloat(fma(sc10, float((wv.z >> bit) & 3u), bi10));
                            B1[4 + c] = bfloat(fma(sc11, float((wv.w >> bit) & 3u), bi11));
                        }
                        v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
                    }
                }
            }
        } else if (UNROLL == 3 && g_start < g_end) {
            // Wave 30: Software-pipelined 2-bit w13 (overlaps next group DRAM load with current MMA)
            const device uint* gp_cur = tp_base + ulong(g_start) * 160ul;
            uint4 wv_cur = *(const device uint4*)(gp_cur + lane * 4u);
            uint4 sb_cur = *(const device uint4*)(gp_cur + 128u + uint(fm) * 4u);
            for (int g = g_start; g < g_end; ++g) {
                uint4 wv_nxt, sb_nxt;
                if (g + 1 < g_end) {
                    const device uint* gp_nxt = tp_base + ulong(g + 1) * 160ul;
                    wv_nxt = *(const device uint4*)(gp_nxt + lane * 4u);
                    sb_nxt = *(const device uint4*)(gp_nxt + 128u + uint(fm) * 4u);
                }
                const bfloat2 sb00 = as_type<bfloat2>(sb_cur.x), sb01 = as_type<bfloat2>(sb_cur.y);
                const bfloat2 sb10 = as_type<bfloat2>(sb_cur.z), sb11 = as_type<bfloat2>(sb_cur.w);
                const float sc00 = float(sb00.x), bi00 = float(sb00.y);
                const float sc01 = float(sb01.x), bi01 = float(sb01.y);
                const float sc10 = float(sb10.x), bi10 = float(sb10.y);
                const float sc11 = float(sb11.x), bi11 = float(sb11.y);
                const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
                const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
                const uint4 x0_01 = *(const device uint4*)(xp0), x0_23 = *(const device uint4*)(xp0 + 8);
                const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
                const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
                const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
                const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    vec<bfloat, 8> A, B0, B1;
                    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                    const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                    A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                    A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) {
                        const int bit = 2 * (4 * j + c);
                        B0[c]     = bfloat(fma(sc00, float((wv_cur.x >> bit) & 3u), bi00));
                        B0[4 + c] = bfloat(fma(sc01, float((wv_cur.y >> bit) & 3u), bi01));
                        B1[c]     = bfloat(fma(sc10, float((wv_cur.z >> bit) & 3u), bi10));
                        B1[4 + c] = bfloat(fma(sc11, float((wv_cur.w >> bit) & 3u), bi11));
                    }
                    v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
                }
                wv_cur = wv_nxt;
                sb_cur = sb_nxt;
            }
        } else {
            for (int g = g_start; g < g_end; ++g) {
                const device uint* gp0 = tp_base + ulong(g) * 160ul;
                const uint4 wv = *(const device uint4*)(gp0 + lane * 4u);
                const uint4 sb = *(const device uint4*)(gp0 + 128u + uint(fm) * 4u);
                const bfloat2 sb00 = as_type<bfloat2>(sb.x), sb01 = as_type<bfloat2>(sb.y);
                const bfloat2 sb10 = as_type<bfloat2>(sb.z), sb11 = as_type<bfloat2>(sb.w);
                const float sc00 = float(sb00.x), bi00 = float(sb00.y);
                const float sc01 = float(sb01.x), bi01 = float(sb01.y);
                const float sc10 = float(sb10.x), bi10 = float(sb10.y);
                const float sc11 = float(sb11.x), bi11 = float(sb11.y);
                const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
                const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
                const uint4 x0_01 = *(const device uint4*)(xp0), x0_23 = *(const device uint4*)(xp0 + 8);
                const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
                const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
                const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
                const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) {
                    vec<bfloat, 8> A, B0, B1;
                    const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                    const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                    A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                    A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < 4; ++c) {
                        const int bit = 2 * (4 * j + c);
                        B0[c]     = bfloat(fma(sc00, float((wv.x >> bit) & 3u), bi00));
                        B0[4 + c] = bfloat(fma(sc01, float((wv.y >> bit) & 3u), bi01));
                        B1[c]     = bfloat(fma(sc10, float((wv.z >> bit) & 3u), bi10));
                        B1[4 + c] = bfloat(fma(sc11, float((wv.w >> bit) & 3u), bi11));
                    }
                    v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
                }
            }
        }
    } else {
        for (int g = g_start; g < g_end; ++g) {
            const device uint* gp = tp_base + ulong(g) * 224ul;
            const uint2 p0 = *(const device uint2*)(gp + lane * 2u);
            const uint2 p1 = *(const device uint2*)(gp + 64u + lane * 2u);
            const uint2 p2 = *(const device uint2*)(gp + 128u + lane * 2u);
            const uint4 sb = *(const device uint4*)(gp + 192u + uint(fm) * 4u);
            const uint w00_0 = p0.x, w00_1 = p0.y & 0xFFFFu;
            const uint w01_0 = (p0.y >> 16) | (p1.x << 16), w01_1 = p1.x >> 16;
            const uint w10_0 = p1.y, w10_1 = p2.x & 0xFFFFu;
            const uint w11_0 = (p2.x >> 16) | (p2.y << 16), w11_1 = p2.y >> 16;
            const bfloat2 sb00 = as_type<bfloat2>(sb.x), sb01 = as_type<bfloat2>(sb.y);
            const bfloat2 sb10 = as_type<bfloat2>(sb.z), sb11 = as_type<bfloat2>(sb.w);
            const float sc00 = float(sb00.x), bi00 = float(sb00.y);
            const float sc01 = float(sb01.x), bi01 = float(sb01.y);
            const float sc10 = float(sb10.x), bi10 = float(sb10.y);
            const float sc11 = float(sb11.x), bi11 = float(sb11.y);
            const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
            const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
            const uint4 x0_01 = *(const device uint4*)(xp0), x0_23 = *(const device uint4*)(xp0 + 8);
            const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
            const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
            const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
            const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                vec<bfloat, 8> A, B0, B1;
                const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
                const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
                A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
                A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    const int bit = 3 * (4 * j + c);
                    B0[c]     = bfloat(fma(sc00, float(v41_ext3_safe(w00_0, w00_1, bit)), bi00));
                    B0[4 + c] = bfloat(fma(sc01, float(v41_ext3_safe(w01_0, w01_1, bit)), bi01));
                    B1[c]     = bfloat(fma(sc10, float(v41_ext3_safe(w10_0, w10_1, bit)), bi10));
                    B1[4 + c] = bfloat(fma(sc11, float(v41_ext3_safe(w11_0, w11_1, bit)), bi11));
                }
                v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
            }
        }
    }

    if (KS == 1) {
        threadgroup float* dst = (is_w3 == 0) ? tg_g : tg_u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < tgp_bm) {
                threadgroup float* rp = dst + r * 32 + fn;
                rp[0]  = float(bfloat(acc0[4*i+0])); rp[1]  = float(bfloat(acc0[4*i+1]));
                rp[2]  = float(bfloat(acc0[4*i+2])); rp[3]  = float(bfloat(acc0[4*i+3]));
                rp[16] = float(bfloat(acc1[4*i+0])); rp[17] = float(bfloat(acc1[4*i+1]));
                rp[18] = float(bfloat(acc1[4*i+2])); rp[19] = float(bfloat(acc1[4*i+3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        threadgroup float* dst = (is_w3 == 0) ? tg_g : tg_u;
        if (ks_id == 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = acc0[4*i+0]; rp[1]  = acc0[4*i+1];
                    rp[2]  = acc0[4*i+2]; rp[3]  = acc0[4*i+3];
                    rp[16] = acc1[4*i+0]; rp[17] = acc1[4*i+1];
                    rp[18] = acc1[4*i+2]; rp[19] = acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]  = float(bfloat(acc0[4*i+0] + rp[0]));  rp[1]  = float(bfloat(acc0[4*i+1] + rp[1]));
                    rp[2]  = float(bfloat(acc0[4*i+2] + rp[2]));  rp[3]  = float(bfloat(acc0[4*i+3] + rp[3]));
                    rp[16] = float(bfloat(acc1[4*i+0] + rp[16])); rp[17] = float(bfloat(acc1[4*i+1] + rp[17]));
                    rp[18] = float(bfloat(acc1[4*i+2] + rp[18])); rp[19] = float(bfloat(acc1[4*i+3] + rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_sgs = (KS == 1) ? 2 : 4;
    for (int r = int(sg); r < tgp_bm; r += n_sgs) {
        float gv = tg_g[r * 32 + int(lane)];
        float uv = tg_u[r * 32 + int(lane)];
        if (lim > 0.0f) { gv = min(gv, lim); uv = clamp(uv, -lim, lim); }
        const float sw = (gv / (1.0f + exp(-gv))) * uv;
        const float wt = float(w_sorted[y_row + r]);
        const float v = float(bfloat(sw * wt));
        const float sc = v41_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        y_out[ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(v, sc);
    }
    if (DYN_QUEUE || (static_wid < total_work)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_LEAN_W2_TILED_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int N_TILES = N_OUT / 32;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = thread_index_in_threadgroup;
const int num_active = tile_table[0];
const int total_work = num_active * N_TILES;
const int wid_stride = int(threadgroups_per_grid.x);
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);
const int g_start = (KS == 1) ? 0 : int(ks_id) * (GROUPS / 2);
const int g_end   = (KS == 1) ? GROUPS : ((ks_id == 0) ? (GROUPS / 2) : GROUPS);
threadgroup float red[16 * 32];
threadgroup int tg_wid;

int static_wid = int(threadgroup_position_in_grid.x);
while (true) {
    int wid;
    if (DYN_QUEUE) {
        if (tid == 0u) tg_wid = atomic_fetch_add_explicit(reinterpret_cast<device atomic_int*>(const_cast<device int*>(work_ctr)), 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wid = tg_wid;
    } else {
        wid = static_wid;
        static_wid += wid_stride;
    }
    if (wid >= total_work) break;

    const int tile_m = wid / N_TILES, tile_n = wid - tile_m * N_TILES;
    const int n0 = tile_n * 32;
    const int tpos = 1 + tile_m * 3;
    const int group = tile_table[tpos + 0];
    const int y_row = tile_table[tpos + 1];
    const int tgp_bm = tile_table[tpos + 2];
    const bool has_hi = (tgp_bm > 8);

    const int r0 = min(fm, tgp_bm - 1);
    const int r1 = min(fm + 8, tgp_bm - 1);
    const device bfloat* xrow0 = x + ulong(y_row + r0) * ulong(K) + ulong(16 * q4);
    const device bfloat* xrow1 = has_hi ? (x + ulong(y_row + r1) * ulong(K) + ulong(16 * q4)) : xrow0;

    const device uint* tp_base = w_packed + (ulong(group) * ulong(N_TILES) + ulong(tile_n)) * ulong(GROUPS) * 224ul;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    for (int g = g_start; g < g_end; ++g) {
        const device uint* gp = tp_base + ulong(g) * 224ul;
        const uint2 p0 = *(const device uint2*)(gp + lane * 2u);
        const uint2 p1 = *(const device uint2*)(gp + 64u + lane * 2u);
        const uint2 p2 = *(const device uint2*)(gp + 128u + lane * 2u);
        const uint4 sb = *(const device uint4*)(gp + 192u + uint(fm) * 4u);
        const uint w00_0 = p0.x, w00_1 = p0.y & 0xFFFFu;
        const uint w01_0 = (p0.y >> 16) | (p1.x << 16), w01_1 = p1.x >> 16;
        const uint w10_0 = p1.y, w10_1 = p2.x & 0xFFFFu;
        const uint w11_0 = (p2.x >> 16) | (p2.y << 16), w11_1 = p2.y >> 16;
        const bfloat2 sb00 = as_type<bfloat2>(sb.x), sb01 = as_type<bfloat2>(sb.y);
        const bfloat2 sb10 = as_type<bfloat2>(sb.z), sb11 = as_type<bfloat2>(sb.w);
        const float sc00 = float(sb00.x), bi00 = float(sb00.y);
        const float sc01 = float(sb01.x), bi01 = float(sb01.y);
        const float sc10 = float(sb10.x), bi10 = float(sb10.y);
        const float sc11 = float(sb11.x), bi11 = float(sb11.y);
        const device bfloat* xp0 = xrow0 + ulong(g) * 64ul;
        const device bfloat* xp1 = xrow1 + ulong(g) * 64ul;
        const uint4 x0_01 = *(const device uint4*)(xp0), x0_23 = *(const device uint4*)(xp0 + 8);
        const uint4 x1_01 = has_hi ? *(const device uint4*)(xp1) : uint4(0u);
        const uint4 x1_23 = has_hi ? *(const device uint4*)(xp1 + 8) : uint4(0u);
        const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
        const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> A, B0, B1;
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
            A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
            A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                const int bit = 3 * (4 * j + c);
                B0[c]     = bfloat(fma(sc00, float(v41_ext3_safe(w00_0, w00_1, bit)), bi00));
                B0[4 + c] = bfloat(fma(sc01, float(v41_ext3_safe(w01_0, w01_1, bit)), bi01));
                B1[c]     = bfloat(fma(sc10, float(v41_ext3_safe(w10_0, w10_1, bit)), bi10));
                B1[4 + c] = bfloat(fma(sc11, float(v41_ext3_safe(w11_0, w11_1, bit)), bi11));
            }
            v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
        }
    }
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < tgp_bm) {
                device bfloat* yp = y_out + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = bfloat(acc0[4*i+0]); yp[1]  = bfloat(acc0[4*i+1]); yp[2]  = bfloat(acc0[4*i+2]); yp[3]  = bfloat(acc0[4*i+3]);
                yp[16] = bfloat(acc1[4*i+0]); yp[17] = bfloat(acc1[4*i+1]); yp[18] = bfloat(acc1[4*i+2]); yp[19] = bfloat(acc1[4*i+3]);
            }
        }
    } else {
        if (ks_id == 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    red[r * 32 + fn + 0]  = acc0[4*i+0]; red[r * 32 + fn + 1]  = acc0[4*i+1];
                    red[r * 32 + fn + 2]  = acc0[4*i+2]; red[r * 32 + fn + 3]  = acc0[4*i+3];
                    red[r * 32 + fn + 16] = acc1[4*i+0]; red[r * 32 + fn + 17] = acc1[4*i+1];
                    red[r * 32 + fn + 18] = acc1[4*i+2]; red[r * 32 + fn + 19] = acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < tgp_bm) {
                    device bfloat* yp = y_out + ulong(y_row + r) * ulong(N_OUT) + ulong(n0 + fn);
                    yp[0]  = bfloat(acc0[4*i+0] + red[r * 32 + fn + 0]);
                    yp[1]  = bfloat(acc0[4*i+1] + red[r * 32 + fn + 1]);
                    yp[2]  = bfloat(acc0[4*i+2] + red[r * 32 + fn + 2]);
                    yp[3]  = bfloat(acc0[4*i+3] + red[r * 32 + fn + 3]);
                    yp[16] = bfloat(acc1[4*i+0] + red[r * 32 + fn + 16]);
                    yp[17] = bfloat(acc1[4*i+1] + red[r * 32 + fn + 17]);
                    yp[18] = bfloat(acc1[4*i+2] + red[r * 32 + fn + 18]);
                    yp[19] = bfloat(acc1[4*i+3] + red[r * 32 + fn + 19]);
                }
            }
        }
    }
    if (DYN_QUEUE || (static_wid < total_work)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_DENSE_AFF8_TILED_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int m_sg = (SG_M == 1) ? 0 : int(sg % uint(SG_M));
const int rem_sg = (SG_M == 1) ? int(sg) : int(sg / uint(SG_M));
const int n_sg = rem_sg / KS;
const int ks_id = (KS == 1) ? 0 : (rem_sg % KS);
const int tile_n = int(threadgroup_position_in_grid.x) * SG_N + n_sg;
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = (tile_m * SG_M + m_sg) * 16 * MT;
const bool active_m = (m0 < nb);
const int rem_m = active_m ? min(16 * MT, nb - m0) : 0;
const int n0 = tile_n * 32;
const bool active = active_m && (n0 < N_OUT);
if (KS == 1 && !active) return;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int gps = GROUPS / KS;
const int g_start = ks_id * gps, g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const bool hi0 = active && (rem_m > 8);
const bool lo1 = active && (MT >= 2) && (rem_m > 16);
const bool hi1 = active && (MT >= 2) && (rem_m > 24);
const device bfloat* x00 = active ? (x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x;
const device bfloat* x01 = hi0 ? (x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x10 = lo1 ? (x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x11 = hi1 ? (x + ulong(m0 + min(24 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;

const device uint* tp_base = w_packed + ulong(min(tile_n, (N_OUT / 32) - 1)) * ulong(GROUPS) * 544ul;

if (active) {
for (int g = g_start; g < g_end; ++g) {
    const device uint* gp = tp_base + ulong(g) * 544ul;
    const uint4 w00 = *(const device uint4*)(gp + lane * 4u);
    const uint4 w01 = *(const device uint4*)(gp + 128u + lane * 4u);
    const uint4 w10 = *(const device uint4*)(gp + 256u + lane * 4u);
    const uint4 w11 = *(const device uint4*)(gp + 384u + lane * 4u);
    const uint4 sb  = *(const device uint4*)(gp + 512u + uint(fm) * 4u);

    const bfloat2 sb00 = as_type<bfloat2>(sb.x), sb01 = as_type<bfloat2>(sb.y);
    const bfloat2 sb10 = as_type<bfloat2>(sb.z), sb11 = as_type<bfloat2>(sb.w);
    const float sc00 = float(sb00.x), bi00 = float(sb00.y);
    const float sc01 = float(sb01.x), bi01 = float(sb01.y);
    const float sc10 = float(sb10.x), bi10 = float(sb10.y);
    const float sc11 = float(sb11.x), bi11 = float(sb11.y);

    const ulong xoff = ulong(g) * 64ul;
    const uint4 x0_01 = *(const device uint4*)(x00 + xoff), x0_23 = *(const device uint4*)(x00 + xoff + 8);
    const uint4 x1_01 = hi0 ? *(const device uint4*)(x01 + xoff) : uint4(0u);
    const uint4 x1_23 = hi0 ? *(const device uint4*)(x01 + xoff + 8) : uint4(0u);
    const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
    const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
    uint2 ya[4], yb[4];
    if (MT >= 2 && lo1) {
        const uint4 y0_01 = *(const device uint4*)(x10 + xoff), y0_23 = *(const device uint4*)(x10 + xoff + 8);
        const uint4 y1_01 = hi1 ? *(const device uint4*)(x11 + xoff) : uint4(0u);
        const uint4 y1_23 = hi1 ? *(const device uint4*)(x11 + xoff + 8) : uint4(0u);
        ya[0] = y0_01.xy; ya[1] = y0_01.zw; ya[2] = y0_23.xy; ya[3] = y0_23.zw;
        yb[0] = y1_01.xy; yb[1] = y1_01.zw; yb[2] = y1_23.xy; yb[3] = y1_23.zw;
    }
    const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
    const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
    const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
    const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
        const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
        const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
        const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
        vec<bfloat, 8> B0, B1;
        B0[0] = bfloat(f00.x); B0[1] = bfloat(f00.y); B0[2] = bfloat(f00.z); B0[3] = bfloat(f00.w);
        B0[4] = bfloat(f01.x); B0[5] = bfloat(f01.y); B0[6] = bfloat(f01.z); B0[7] = bfloat(f01.w);
        B1[0] = bfloat(f10.x); B1[1] = bfloat(f10.y); B1[2] = bfloat(f10.z); B1[3] = bfloat(f10.w);
        B1[4] = bfloat(f11.x); B1[5] = bfloat(f11.y); B1[6] = bfloat(f11.z); B1[7] = bfloat(f11.w);
        {
            vec<bfloat, 8> A;
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
            A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
            A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
            v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
        }
        if (MT >= 2 && lo1) {
            vec<bfloat, 8> A;
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(ya[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(yb[j]);
            A[0] = a0[0]; A[1] = a0[1]; A[2] = a0[2]; A[3] = a0[3];
            A[4] = a1[0]; A[5] = a1[1]; A[6] = a1[2]; A[7] = a1[3];
            v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
        }
    }
}
}

if (KS == 1) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < rem_m) {
            device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
            yp[0]  = bfloat(acc0_0[4*i+0]); yp[1]  = bfloat(acc0_0[4*i+1]); yp[2]  = bfloat(acc0_0[4*i+2]); yp[3]  = bfloat(acc0_0[4*i+3]);
            yp[16] = bfloat(acc1_0[4*i+0]); yp[17] = bfloat(acc1_0[4*i+1]); yp[18] = bfloat(acc1_0[4*i+2]); yp[19] = bfloat(acc1_0[4*i+3]);
        }
    }
    if (MT >= 2 && lo1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = 16 + fm + 8 * i;
            if (r < rem_m) {
                device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]  = bfloat(acc0_1[4*i+0]); yp[1]  = bfloat(acc0_1[4*i+1]); yp[2]  = bfloat(acc0_1[4*i+2]); yp[3]  = bfloat(acc0_1[4*i+3]);
                yp[16] = bfloat(acc1_1[4*i+0]); yp[17] = bfloat(acc1_1[4*i+1]); yp[18] = bfloat(acc1_1[4*i+2]); yp[19] = bfloat(acc1_1[4*i+3]);
            }
        }
    }
} else {
    threadgroup float tg_y[SG_N * SG_M * KS * 16 * 32];
    const uint base_sg = (uint(n_sg) * uint(SG_M) + uint(m_sg)) * uint(KS) * 512u;
    for (int mt = 0; mt < MT; ++mt) {
        const int base_r = mt * 16;
        const bool valid_m = active && (base_r < rem_m);
        const int chunk_m = valid_m ? min(16, rem_m - base_r) : 0;
        const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
        const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
        threadgroup float* dst = tg_y + base_sg + uint(ks_id) * 512u;
        if (valid_m) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                dst[r * 32 + fn + 0]  = a0[4*i+0]; dst[r * 32 + fn + 1]  = a0[4*i+1];
                dst[r * 32 + fn + 2]  = a0[4*i+2]; dst[r * 32 + fn + 3]  = a0[4*i+3];
                dst[r * 32 + fn + 16] = a1[4*i+0]; dst[r * 32 + fn + 17] = a1[4*i+1];
                dst[r * 32 + fn + 18] = a1[4*i+2]; dst[r * 32 + fn + 19] = a1[4*i+3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0 && valid_m) {
            for (int elem = int(lane); elem < chunk_m * 32; elem += 32) {
                const int r = elem >> 5, col = elem & 31;
                float sum = 0.0f;
                #pragma clang loop unroll(full)
                for (int k = 0; k < KS; ++k) sum += tg_y[base_sg + uint(k) * 512u + uint(elem)];
                y_out[ulong(m0 + base_r + r) * ulong(N_OUT) + ulong(n0 + col)] = bfloat(sum);
            }
        }
        if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


@functools.cache
def _repack_w13_2b_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_w13_2b_tiled",
        input_names=["w1", "s1", "b1", "w3", "s3", "b3"],
        output_names=["w_packed"],
        header=_FUSED_NAX_HDR,
        source=_REPACK_W13_2B_SRC,
    )


@functools.cache
def _repack_3b_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_3b_tiled",
        input_names=["w1", "s1", "b1", "w3", "s3", "b3"],
        output_names=["w_packed"],
        header=_FUSED_NAX_HDR,
        source=_REPACK_3B_SRC,
    )


@functools.cache
def _repack_dense_aff8_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_dense_aff8_tiled",
        input_names=["w", "s", "b"],
        output_names=["w_packed"],
        header=_FUSED_NAX_HDR,
        source=_REPACK_DENSE_AFF8_SRC,
    )


@functools.cache
def _build_tile_table_sorted_kernel():
    return mx.fast.metal_kernel(
        name="v41_build_tile_table_sorted",
        input_names=["indices"],
        output_names=["tile_table"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_SORTED_TILE_TABLE_SRC,
    )


@functools.cache
def _fused_w13_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_fused_w13_tiled_nax",
        input_names=["x", "w_packed", "w_sorted", "tok_idx", "tile_table", "swiglu_lim", "work_ctr"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_FUSED_W13_TILED_NAX_SRC,
    )


@functools.cache
def _lean_w2_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_lean_w2_tiled_nax",
        input_names=["x", "w_packed", "tile_table", "work_ctr"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_LEAN_W2_TILED_NAX_SRC,
    )


@functools.cache
def _dense_aff8_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_dense_aff8_tiled_nax",
        input_names=["x", "w_packed", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_DENSE_AFF8_TILED_NAX_SRC,
    )


def build_tile_table_sorted(indices: mx.array, ne: int, bm: int = 16) -> mx.array:
    """Build BM=16 tile_table directly from sorted expert indices [M]."""
    m = int(indices.shape[0])
    max_tiles = max(1, min(m, (m + ne * (bm - 1)) // bm))
    (tt,) = _build_tile_table_sorted_kernel()(
        inputs=[mx.contiguous(indices.astype(mx.int32))],
        template=[("NE", int(ne)), ("BM", int(bm))],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1 + max_tiles * 3,)],
        output_dtypes=[mx.int32],
    )
    return tt


def gather_qmm_fused_w13_tiled_nax(
    x_2d: mx.array,
    w_packed: mx.array,
    w_sorted: mx.array,
    tok_idx: mx.array,
    tile_table: mx.array,
    *,
    n_out: int,
    k_in: int,
    bits: int,
    swiglu_limit: float = 0.0,
    direct_x: bool = False,
    ks: Optional[int] = None,
) -> mx.array:
    """Hardware-native contiguous tile-major fused w1+w3+SwiGLU+act_quant Metal 4 NAX."""
    M = int(w_sorted.shape[0])
    use_2b_pipe = (
        bits == 2
        and 240 <= M <= 1024
        and ks is None
        and os.environ.get("OMLX_V41_W13_2B_PIPE", "0").strip().lower() in ("1", "true", "yes", "on")
    )
    if use_2b_pipe:
        ks = 1
        unroll = 3
    else:
        if ks is None:
            if bits == 2:
                # KS=1 U2 for M<=128 preserves 0.000000 bit-exactness on B=1/B=4; KS=2 U1 hits 808 GB/s at B=8..16 & prefill!
                ks = 1 if M <= 128 else 2
            else:
                ks = 2
        unroll = 2 if (bits == 2 and ks == 1) else 1
    dyn = 1 if M > 10 else 0
    dyn_tgs = 960 if use_2b_pipe else (1280 if (bits == 2 and ks == 2 and M >= 320) else 640)
    n_tgs = min(max(1, M * (n_out // 32)), dyn_tgs if dyn else 2560)
    tpg = 64 if ks == 1 else 128
    ctr = mx.zeros((8,), mx.int32)
    (out,) = _fused_w13_tiled_nax_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            w_packed,
            mx.contiguous(w_sorted.astype(mx.float32)),
            mx.contiguous(tok_idx.astype(mx.int32)),
            tile_table,
            _lim_scalar(float(swiglu_limit or 0.0)),
            ctr,
        ],
        template=[
            ("N_OUT", int(n_out)),
            ("K", int(k_in)),
            ("BITS", int(bits)),
            ("KS", int(ks)),
            ("UNROLL", int(unroll)),
            ("DIRECT_X", 1 if direct_x else 0),
            ("DYN_QUEUE", dyn),
        ],
        grid=(n_tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(M, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(M, 1, int(n_out))


def gather_qmm_w2_tiled_nax(
    h_sorted: mx.array,
    w_packed: mx.array,
    tile_table: mx.array,
    *,
    n_out: int,
    k_in: int,
    ks: int = 2,
) -> mx.array:
    """Hardware-native contiguous tile-major 3-bit MoE w2 Metal 4 NAX (808+ GB/s)."""
    M = int(h_sorted.shape[0])
    dyn = 1 if M > 10 else 0
    dyn_tgs = 1600 if M >= 320 else 960
    n_tgs = min(max(1, M * (n_out // 32)), dyn_tgs if dyn else 2560)
    tpg = 32 * int(ks)
    ctr = mx.zeros((8,), mx.int32)
    (y_2d,) = _lean_w2_tiled_nax_kernel()(
        inputs=[
            mx.contiguous(h_sorted.reshape(M, int(k_in))),
            w_packed,
            tile_table,
            ctr,
        ],
        template=[
            ("N_OUT", int(n_out)),
            ("K", int(k_in)),
            ("KS", int(ks)),
            ("DYN_QUEUE", dyn),
        ],
        grid=(n_tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(M, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return y_2d.reshape(M, 1, int(n_out))


def aff8_tiled_nax(
    x_2d: mx.array,
    w_packed: mx.array,
    *,
    n_out: int,
    k_in: int,
    ks: int = 1,
    sg_n: int = 4,
    mt: int = 1,
    sg_m: int = 1,
) -> mx.array:
    """Hardware-native contiguous tile-major 8-bit affine dense Metal 4 NAX."""
    nb = int(x_2d.shape[0])
    mt_eff = max(1, min(2, int(mt)))
    sgm_eff = max(1, min(8, int(sg_m)))
    ntg_n = (int(n_out) // 32 + int(sg_n) - 1) // int(sg_n)
    ntg_m = (nb + 16 * mt_eff * sgm_eff - 1) // (16 * mt_eff * sgm_eff)
    tpg = int(ks) * int(sg_n) * sgm_eff * 32
    (y,) = _dense_aff8_tiled_nax_kernel()(
        inputs=[mx.contiguous(x_2d), w_packed, _nb_i32(nb)],
        template=[
            ("K", int(k_in)),
            ("N_OUT", int(n_out)),
            ("MT", mt_eff),
            ("KS", int(ks)),
            ("SG_N", int(sg_n)),
            ("SG_M", sgm_eff),
        ],
        grid=(ntg_n * tpg, ntg_m, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return y


# ---------------------------------------------------------------------------
# Wave 34: Hardware-Native Contiguous NAX Tile-Major 4-bit Affine Dense
#          (lm_head & dspark_logits [129280 x 5120] for 1 <= m <= 32: 1.20-1.73x faster!)
# ---------------------------------------------------------------------------

_REPACK_DENSE_AFF4_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_U32  = K / 8;
const uint lane = thread_index_in_simdgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int n0 = tile_n * 32;
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int rows[4] = {n0 + fm, n0 + fm + 8, n0 + 16 + fm, n0 + 24 + fm};
device uint* dst_tile = w_packed + ulong(tile_n) * ulong(GROUPS) * 288ul;

for (int g = 0; g < GROUPS; ++g) {
    device uint* dst_g = dst_tile + ulong(g) * 288ul;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const ulong w_off = ulong(rows[r]) * ulong(K_U32) + ulong(g * 8 + q4 * 2);
        const uint2 wv = *(const device uint2*)(w + w_off);
        dst_g[r * 64 + int(lane) * 2 + 0] = wv.x;
        dst_g[r * 64 + int(lane) * 2 + 1] = wv.y;
    }
    if (fn == 0) {
        const uint p0 = as_type<uint>(bfloat2(s[ulong(rows[0]) * ulong(GROUPS) + ulong(g)], b[ulong(rows[0]) * ulong(GROUPS) + ulong(g)]));
        const uint p1 = as_type<uint>(bfloat2(s[ulong(rows[1]) * ulong(GROUPS) + ulong(g)], b[ulong(rows[1]) * ulong(GROUPS) + ulong(g)]));
        const uint p2 = as_type<uint>(bfloat2(s[ulong(rows[2]) * ulong(GROUPS) + ulong(g)], b[ulong(rows[2]) * ulong(GROUPS) + ulong(g)]));
        const uint p3 = as_type<uint>(bfloat2(s[ulong(rows[3]) * ulong(GROUPS) + ulong(g)], b[ulong(rows[3]) * ulong(GROUPS) + ulong(g)]));
        *(device uint4*)(dst_g + 256 + fm * 4) = uint4(p0, p1, p2, p3);
    }
}
"""

_DENSE_AFF4_TILED_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int m_sg = (SG_M == 1) ? 0 : int(sg % uint(SG_M));
const int rem_sg = (SG_M == 1) ? int(sg) : int(sg / uint(SG_M));
const int n_sg = rem_sg / KS;
const int ks_id = (KS == 1) ? 0 : (rem_sg % KS);
const int tile_n = int(threadgroup_position_in_grid.x) * SG_N + n_sg;
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = (tile_m * SG_M + m_sg) * 16 * MT;
const bool active_m = (m0 < nb);
const int rem_m = active_m ? min(16 * MT, nb - m0) : 0;
const int n0 = tile_n * 32;
const bool active = active_m && (n0 < N_OUT);
if (KS == 1 && !active) return;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y, fn = coord.x, q4 = fn >> 2;
const int gps = GROUPS / KS;
const int g_start = ks_id * gps, g_end = g_start + gps;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const bool hi0 = active && (rem_m > 8);
const bool lo1 = active && (MT >= 2) && (rem_m > 16);
const bool hi1 = active && (MT >= 2) && (rem_m > 24);
const device bfloat* x00 = active ? (x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x;
const device bfloat* x01 = hi0 ? (x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x10 = lo1 ? (x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;
const device bfloat* x11 = hi1 ? (x + ulong(m0 + min(24 + fm, rem_m - 1)) * ulong(K) + ulong(16 * q4)) : x00;

const device uint* tp_base = w_packed + ulong(min(tile_n, (N_OUT / 32) - 1)) * ulong(GROUPS) * 288ul;

if (active) {
for (int g = g_start; g < g_end; ++g) {
    const device uint* gp = tp_base + ulong(g) * 288ul;
    const uint2 w00 = *(const device uint2*)(gp + lane * 2u);
    const uint2 w01 = *(const device uint2*)(gp + 64u + lane * 2u);
    const uint2 w10 = *(const device uint2*)(gp + 128u + lane * 2u);
    const uint2 w11 = *(const device uint2*)(gp + 192u + lane * 2u);
    const uint4 sb  = *(const device uint4*)(gp + 256u + uint(fm) * 4u);

    const bfloat2 sb00 = as_type<bfloat2>(sb.x), sb01 = as_type<bfloat2>(sb.y);
    const bfloat2 sb10 = as_type<bfloat2>(sb.z), sb11 = as_type<bfloat2>(sb.w);
    const float sc00 = float(sb00.x), bi00 = float(sb00.y);
    const float sc01 = float(sb01.x), bi01 = float(sb01.y);
    const float sc10 = float(sb10.x), bi10 = float(sb10.y);
    const float sc11 = float(sb11.x), bi11 = float(sb11.y);

    const ulong xoff = ulong(g) * 64ul;
    const uint4 x0_01 = *(const device uint4*)(x00 + xoff), x0_23 = *(const device uint4*)(x00 + xoff + 8);
    const uint4 x1_01 = hi0 ? *(const device uint4*)(x01 + xoff) : uint4(0u);
    const uint4 x1_23 = hi0 ? *(const device uint4*)(x01 + xoff + 8) : uint4(0u);
    const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
    const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
    uint2 ya[4], yb[4];
    if (MT >= 2 && lo1) {
        const uint4 y0_01 = *(const device uint4*)(x10 + xoff), y0_23 = *(const device uint4*)(x10 + xoff + 8);
        const uint4 y1_01 = hi1 ? *(const device uint4*)(x11 + xoff) : uint4(0u);
        const uint4 y1_23 = hi1 ? *(const device uint4*)(x11 + xoff + 8) : uint4(0u);
        ya[0] = y0_01.xy; ya[1] = y0_01.zw; ya[2] = y0_23.xy; ya[3] = y0_23.zw;
        yb[0] = y1_01.xy; yb[1] = y1_01.zw; yb[2] = y1_23.xy; yb[3] = y1_23.zw;
    }

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const uint p00 = (j < 2) ? (w00.x >> (16 * j)) : (w00.y >> (16 * (j - 2)));
        const uint p01 = (j < 2) ? (w01.x >> (16 * j)) : (w01.y >> (16 * (j - 2)));
        const uint p10 = (j < 2) ? (w10.x >> (16 * j)) : (w10.y >> (16 * (j - 2)));
        const uint p11 = (j < 2) ? (w11.x >> (16 * j)) : (w11.y >> (16 * (j - 2)));
        vec<bfloat, 8> B0, B1;
        B0[0]=bfloat(fma(sc00, float(p00 & 15u), bi00)); B0[1]=bfloat(fma(sc00, float((p00>>4)&15u), bi00));
        B0[2]=bfloat(fma(sc00, float((p00>>8)&15u), bi00)); B0[3]=bfloat(fma(sc00, float((p00>>12)&15u), bi00));
        B0[4]=bfloat(fma(sc01, float(p01 & 15u), bi01)); B0[5]=bfloat(fma(sc01, float((p01>>4)&15u), bi01));
        B0[6]=bfloat(fma(sc01, float((p01>>8)&15u), bi01)); B0[7]=bfloat(fma(sc01, float((p01>>12)&15u), bi01));
        B1[0]=bfloat(fma(sc10, float(p10 & 15u), bi10)); B1[1]=bfloat(fma(sc10, float((p10>>4)&15u), bi10));
        B1[2]=bfloat(fma(sc10, float((p10>>8)&15u), bi10)); B1[3]=bfloat(fma(sc10, float((p10>>12)&15u), bi10));
        B1[4]=bfloat(fma(sc11, float(p11 & 15u), bi11)); B1[5]=bfloat(fma(sc11, float((p11>>4)&15u), bi11));
        B1[6]=bfloat(fma(sc11, float((p11>>8)&15u), bi11)); B1[7]=bfloat(fma(sc11, float((p11>>12)&15u), bi11));
        {
            vec<bfloat, 8> A;
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
        }
        if (MT >= 2 && lo1) {
            vec<bfloat, 8> A;
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(ya[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(yb[j]);
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
        }
    }
}
}

if (KS == 1) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        const int r = fm + 8 * i;
        if (r < rem_m) {
            device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
            yp[0]=bfloat(acc0_0[4*i+0]); yp[1]=bfloat(acc0_0[4*i+1]); yp[2]=bfloat(acc0_0[4*i+2]); yp[3]=bfloat(acc0_0[4*i+3]);
            yp[16]=bfloat(acc1_0[4*i+0]); yp[17]=bfloat(acc1_0[4*i+1]); yp[18]=bfloat(acc1_0[4*i+2]); yp[19]=bfloat(acc1_0[4*i+3]);
        }
    }
    if (MT >= 2 && lo1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = 16 + fm + 8 * i;
            if (r < rem_m) {
                device bfloat* yp = y_out + ulong(m0 + r) * ulong(N_OUT) + ulong(n0 + fn);
                yp[0]=bfloat(acc0_1[4*i+0]); yp[1]=bfloat(acc0_1[4*i+1]); yp[2]=bfloat(acc0_1[4*i+2]); yp[3]=bfloat(acc0_1[4*i+3]);
                yp[16]=bfloat(acc1_1[4*i+0]); yp[17]=bfloat(acc1_1[4*i+1]); yp[18]=bfloat(acc1_1[4*i+2]); yp[19]=bfloat(acc1_1[4*i+3]);
            }
        }
    }
} else {
    threadgroup float tg_y[SG_N * SG_M * KS * 16 * 32];
    const uint base_sg = (uint(n_sg) * uint(SG_M) + uint(m_sg)) * uint(KS) * 512u;
    for (int mt = 0; mt < MT; ++mt) {
        const int base_r = mt * 16;
        const bool valid_m = active && (base_r < rem_m);
        const int chunk_m = valid_m ? min(16, rem_m - base_r) : 0;
        const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
        const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
        threadgroup float* dst = tg_y + base_sg + uint(ks_id) * 512u;
        if (valid_m) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                dst[r * 32 + fn + 0]=a0[4*i+0]; dst[r * 32 + fn + 1]=a0[4*i+1];
                dst[r * 32 + fn + 2]=a0[4*i+2]; dst[r * 32 + fn + 3]=a0[4*i+3];
                dst[r * 32 + fn + 16]=a1[4*i+0]; dst[r * 32 + fn + 17]=a1[4*i+1];
                dst[r * 32 + fn + 18]=a1[4*i+2]; dst[r * 32 + fn + 19]=a1[4*i+3];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0 && valid_m) {
            for (int elem = int(lane); elem < chunk_m * 32; elem += 32) {
                const int r = elem >> 5, col = elem & 31;
                float sum = 0.0f;
                #pragma clang loop unroll(full)
                for (int k = 0; k < KS; ++k) sum += tg_y[base_sg + uint(k) * 512u + uint(elem)];
                y_out[ulong(m0 + base_r + r) * ulong(N_OUT) + ulong(n0 + col)] = bfloat(sum);
            }
        }
        if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


@functools.cache
def _repack_dense_aff4_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_dense_aff4_tiled",
        input_names=["w", "s", "b"],
        output_names=["w_packed"],
        header=_FUSED_NAX_HDR,
        source=_REPACK_DENSE_AFF4_SRC,
    )


@functools.cache
def _dense_aff4_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_dense_aff4_tiled_nax",
        input_names=["x", "w_packed", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_DENSE_AFF4_TILED_NAX_SRC,
    )


def repack_dense_aff4_tiled(w: mx.array, s: mx.array, b: mx.array) -> mx.array:
    """Repack row-major 4-bit affine weight [N, K/8] into contiguous NAX tile-major [N/32, K/64, 288]."""
    n_out = int(w.shape[0])
    k_in = int(w.shape[1]) * 8
    (wp,) = _repack_dense_aff4_kernel()(
        inputs=[mx.contiguous(w), mx.contiguous(s.astype(mx.bfloat16)), mx.contiguous(b.astype(mx.bfloat16))],
        template=[("K", k_in), ("N_OUT", n_out)],
        grid=((n_out // 32) * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_out // 32, k_in // 64, 288)],
        output_dtypes=[mx.uint32],
    )
    mx.eval(wp)
    return wp


def aff4_tiled_nax(
    x_2d: mx.array,
    w_packed: mx.array,
    *,
    n_out: int,
    k_in: int,
    ks: int = 1,
    sg_n: int = 2,
    mt: int = 1,
    sg_m: int = 1,
) -> mx.array:
    """Hardware-native contiguous tile-major 4-bit affine dense Metal 4 NAX."""
    nb = int(x_2d.shape[0])
    mt_eff = max(1, min(2, int(mt)))
    sgm_eff = max(1, min(8, int(sg_m)))
    ntg_n = (int(n_out) // 32 + int(sg_n) - 1) // int(sg_n)
    ntg_m = (nb + 16 * mt_eff * sgm_eff - 1) // (16 * mt_eff * sgm_eff)
    tpg = int(ks) * int(sg_n) * sgm_eff * 32
    (y,) = _dense_aff4_tiled_nax_kernel()(
        inputs=[mx.contiguous(x_2d), w_packed, _nb_i32(nb)],
        template=[
            ("K", int(k_in)),
            ("N_OUT", int(n_out)),
            ("MT", mt_eff),
            ("KS", int(ks)),
            ("SG_N", int(sg_n)),
            ("SG_M", sgm_eff),
        ],
        grid=(ntg_n * tpg, ntg_m, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return y


# ---------------------------------------------------------------------------
# 12. Wave 27: Hardware-Native Contiguous NAX Tile-Major Shared Experts (Q8)
#     & DSpark Routed MoE (MXFP4) — 0.000000 bit-exact!
# ---------------------------------------------------------------------------

_REPACK_SH_W13_AFF8_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_U32  = K / 4;
const uint lane = thread_index_in_simdgroup;
const uint is_w3 = simdgroup_index_in_threadgroup;
const int tile_n = int(threadgroup_position_in_grid.x);
const int n0 = tile_n * 32;
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int rows[4] = {n0 + fm, n0 + fm + 8, n0 + 16 + fm, n0 + 16 + fm + 8};
const device uint* w_src = (is_w3 == 0u) ? w1 : w3;
const device bfloat* s_src = (is_w3 == 0u) ? s1 : s3;
const device bfloat* b_src = (is_w3 == 0u) ? b1 : b3;
device uint* dst_tile = w_packed + (ulong(tile_n) * 2ul + ulong(is_w3)) * ulong(GROUPS) * 544ul;

for (int g = 0; g < GROUPS; ++g) {
    device uint* dst_g = dst_tile + ulong(g) * 544ul;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const ulong w_off = ulong(rows[r]) * ulong(K_U32) + ulong(g * 16 + q4 * 4);
        const uint4 wv = *(const device uint4*)(w_src + w_off);
        const ulong base_out = ulong(r) * 128ul + ulong(lane) * 4ul;
        dst_g[base_out + 0ul] = wv.x;
        dst_g[base_out + 1ul] = wv.y;
        dst_g[base_out + 2ul] = wv.z;
        dst_g[base_out + 3ul] = wv.w;
    }
    if (q4 == 0) {
        uint4 sb;
        sb.x = as_type<uint>(packed_bfloat2(s_src[ulong(rows[0])*ulong(GROUPS)+ulong(g)], b_src[ulong(rows[0])*ulong(GROUPS)+ulong(g)]));
        sb.y = as_type<uint>(packed_bfloat2(s_src[ulong(rows[1])*ulong(GROUPS)+ulong(g)], b_src[ulong(rows[1])*ulong(GROUPS)+ulong(g)]));
        sb.z = as_type<uint>(packed_bfloat2(s_src[ulong(rows[2])*ulong(GROUPS)+ulong(g)], b_src[ulong(rows[2])*ulong(GROUPS)+ulong(g)]));
        sb.w = as_type<uint>(packed_bfloat2(s_src[ulong(rows[3])*ulong(GROUPS)+ulong(g)], b_src[ulong(rows[3])*ulong(GROUPS)+ulong(g)]));
        *(device uint4*)(dst_g + 512ul + ulong(fm) * 4ul) = sb;
    }
}
"""

_SH_W13_TILED_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint m_sg = (SG_M == 1) ? 0u : (sg % uint(SG_M));
const uint rem_sg = (SG_M == 1) ? sg : (sg / uint(SG_M));
const uint is_w3 = rem_sg / uint(KS);
const uint ks_id = (KS == 1) ? 0u : (rem_sg % uint(KS));
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = (tile_m * SG_M + int(m_sg)) * (16 * MT);
const bool active_m = (m0 < nb);
const int rem_m = active_m ? min(16 * MT, nb - m0) : 0;
const int n0 = tile_n * 32;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;

const int gps = GROUPS / KS;
const int g_start = int(ks_id) * gps;
const int g_end   = (int(ks_id) == KS - 1) ? GROUPS : (g_start + gps);

const device uint* w_tile = w_packed + (ulong(tile_n) * 2ul + ulong(is_w3)) * ulong(GROUPS) * 544ul;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const ulong x_qoff = ulong(16 * q4);
const device bfloat* x00 = active_m ? (x + ulong(m0 + min(fm, rem_m - 1)) * ulong(K) + x_qoff) : x;
const device bfloat* x01 = active_m ? (x + ulong(m0 + min(fm + 8, rem_m - 1)) * ulong(K) + x_qoff) : x;
const device bfloat* x10 = active_m ? (x + ulong(m0 + min(16 + fm, rem_m - 1)) * ulong(K) + x_qoff) : x;
const device bfloat* x11 = active_m ? (x + ulong(m0 + min(16 + fm + 8, rem_m - 1)) * ulong(K) + x_qoff) : x;

if (active_m) {
for (int g = g_start; g < g_end; ++g) {
    const device uint* wp = w_tile + ulong(g) * 544ul;
    const uint4 w00 = *(const device uint4*)(wp + 0ul   + ulong(lane) * 4ul);
    const uint4 w01 = *(const device uint4*)(wp + 128ul + ulong(lane) * 4ul);
    const uint4 w10 = *(const device uint4*)(wp + 256ul + ulong(lane) * 4ul);
    const uint4 w11 = *(const device uint4*)(wp + 384ul + ulong(lane) * 4ul);

    const uint4 sb = *(const device uint4*)(wp + 512ul + ulong(fm) * 4ul);
    const packed_bfloat2 sb0 = as_type<packed_bfloat2>(sb.x);
    const packed_bfloat2 sb1 = as_type<packed_bfloat2>(sb.y);
    const packed_bfloat2 sb2 = as_type<packed_bfloat2>(sb.z);
    const packed_bfloat2 sb3 = as_type<packed_bfloat2>(sb.w);
    const float sc00 = float(sb0[0]), bi00 = float(sb0[1]);
    const float sc01 = float(sb1[0]), bi01 = float(sb1[1]);
    const float sc10 = float(sb2[0]), bi10 = float(sb2[1]);
    const float sc11 = float(sb3[0]), bi11 = float(sb3[1]);

    const ulong xo_g = ulong(g) * 64ul;
    const uint4 x0_01 = *(const device uint4*)(x00 + xo_g), x0_23 = *(const device uint4*)(x00 + xo_g + 8);
    const uint4 x1_01 = *(const device uint4*)(x01 + xo_g), x1_23 = *(const device uint4*)(x01 + xo_g + 8);
    const uint2 xa[4] = {x0_01.xy, x0_01.zw, x0_23.xy, x0_23.zw};
    const uint2 xb[4] = {x1_01.xy, x1_01.zw, x1_23.xy, x1_23.zw};
    uint2 ya[4], yb[4];
    if (MT >= 2) {
        const uint4 y0_01 = *(const device uint4*)(x10 + xo_g), y0_23 = *(const device uint4*)(x10 + xo_g + 8);
        const uint4 y1_01 = *(const device uint4*)(x11 + xo_g), y1_23 = *(const device uint4*)(x11 + xo_g + 8);
        ya[0] = y0_01.xy; ya[1] = y0_01.zw; ya[2] = y0_23.xy; ya[3] = y0_23.zw;
        yb[0] = y1_01.xy; yb[1] = y1_01.zw; yb[2] = y1_23.xy; yb[3] = y1_23.zw;
    }

    const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
    const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
    const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
    const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
        const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
        const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
        const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
        vec<bfloat, 8> B0, B1, A;
        B0[0]=bfloat(f00.x); B0[1]=bfloat(f00.y); B0[2]=bfloat(f00.z); B0[3]=bfloat(f00.w);
        B0[4]=bfloat(f01.x); B0[5]=bfloat(f01.y); B0[6]=bfloat(f01.z); B0[7]=bfloat(f01.w);
        B1[0]=bfloat(f10.x); B1[1]=bfloat(f10.y); B1[2]=bfloat(f10.z); B1[3]=bfloat(f10.w);
        B1[4]=bfloat(f11.x); B1[5]=bfloat(f11.y); B1[6]=bfloat(f11.z); B1[7]=bfloat(f11.w);
        {
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(xa[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(xb[j]);
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
        }
        if (MT >= 2) {
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(ya[j]);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(yb[j]);
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0_1, acc1_1, A, B0, B1);
        }
    }
}
}

threadgroup float tg_g[SG_M * 16 * 32];
threadgroup float tg_u[SG_M * 16 * 32];
const float lim = swiglu_lim[0];
const uint m_off = m_sg * 512u;

for (int mt = 0; mt < MT; ++mt) {
    const int base_r = mt * 16;
    const bool valid_m = active_m && (base_r < rem_m);
    const int chunk_m = valid_m ? min(16, rem_m - base_r) : 0;
    const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
    const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
    threadgroup float* dst = ((is_w3 == 0u) ? tg_g : tg_u) + m_off;
    if (KS == 1) {
        if (valid_m) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]=float(bfloat(a0[4*i+0])); rp[1]=float(bfloat(a0[4*i+1])); rp[2]=float(bfloat(a0[4*i+2])); rp[3]=float(bfloat(a0[4*i+3]));
                    rp[16]=float(bfloat(a1[4*i+0])); rp[17]=float(bfloat(a1[4*i+1])); rp[18]=float(bfloat(a1[4*i+2])); rp[19]=float(bfloat(a1[4*i+3]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (ks_id == 1u && valid_m) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]=a0[4*i+0]; rp[1]=a0[4*i+1]; rp[2]=a0[4*i+2]; rp[3]=a0[4*i+3];
                    rp[16]=a1[4*i+0]; rp[17]=a1[4*i+1]; rp[18]=a1[4*i+2]; rp[19]=a1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0u && valid_m) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]=float(bfloat(a0[4*i+0]+rp[0])); rp[1]=float(bfloat(a0[4*i+1]+rp[1]));
                    rp[2]=float(bfloat(a0[4*i+2]+rp[2])); rp[3]=float(bfloat(a0[4*i+3]+rp[3]));
                    rp[16]=float(bfloat(a1[4*i+0]+rp[16])); rp[17]=float(bfloat(a1[4*i+1]+rp[17]));
                    rp[18]=float(bfloat(a1[4*i+2]+rp[18])); rp[19]=float(bfloat(a1[4*i+3]+rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_m) {
        const int n_loc = 2 * KS;
        const int loc_sg = int(rem_sg);
        for (int r = loc_sg; r < chunk_m; r += n_loc) {
            float gv = tg_g[m_off + uint(r * 32) + lane];
            float uv = tg_u[m_off + uint(r * 32) + lane];
            if (lim > 0.0f) { gv = min(gv, lim); uv = clamp(uv, -lim, lim); }
            const float sw = (gv / (1.0f + exp(-gv))) * uv;
            const float sc = v41_act_scale_f(max(simd_max(abs(sw)), 1e-4f));
            out[ulong(m0 + base_r + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(sw, sc);
        }
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_SH_W2_COMB_TILED_NAX_SRC = r"""
constexpr int GROUPS = K / 64;
const uint lane = thread_index_in_simdgroup;
const uint sg   = simdgroup_index_in_threadgroup;
const uint m_sg = sg / uint(KS);
const uint ks_id = sg % uint(KS);
const int tile_n = int(threadgroup_position_in_grid.x);
const int tile_m = int(threadgroup_position_in_grid.y);
const int nb = int(nb_buf[0]);
const int m0 = (tile_m * SG_M + int(m_sg)) * (16 * MT);
const bool active_m = (m0 < nb);
const int rem_m = active_m ? min(16 * MT, nb - m0) : 0;
const int n0 = tile_n * 32;

const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;

const int gps = GROUPS / KS;
const int g_start = int(ks_id) * gps;
const int g_end   = (int(ks_id) == KS - 1) ? GROUPS : (g_start + gps);

const device uint* w_tile = w_packed + ulong(tile_n) * ulong(GROUPS) * 544ul;

vec<float, 8> acc0_0 = vec<float, 8>(0.0f), acc1_0 = vec<float, 8>(0.0f);
vec<float, 8> acc0_1 = vec<float, 8>(0.0f), acc1_1 = vec<float, 8>(0.0f);

const ulong x_qoff = ulong(16 * q4);
const int rm1 = max(rem_m - 1, 0);
const int m0_safe = active_m ? m0 : 0;
const device bfloat* x00 = h + ulong(m0_safe + min(fm, rm1)) * ulong(K) + x_qoff;
const device bfloat* x01 = h + ulong(m0_safe + min(fm + 8, rm1)) * ulong(K) + x_qoff;
const device bfloat* x10 = h + ulong(m0_safe + min(16 + fm, rm1)) * ulong(K) + x_qoff;
const device bfloat* x11 = h + ulong(m0_safe + min(16 + fm + 8, rm1)) * ulong(K) + x_qoff;

if (active_m) {
    for (int g = g_start; g < g_end; ++g) {
        const device uint* wp = w_tile + ulong(g) * 544ul;
        const uint4 w00 = *(const device uint4*)(wp + 0ul   + ulong(lane) * 4ul);
        const uint4 w01 = *(const device uint4*)(wp + 128ul + ulong(lane) * 4ul);
        const uint4 w10 = *(const device uint4*)(wp + 256ul + ulong(lane) * 4ul);
        const uint4 w11 = *(const device uint4*)(wp + 384ul + ulong(lane) * 4ul);

        const uint4 sb = *(const device uint4*)(wp + 512ul + ulong(fm) * 4ul);
        const packed_bfloat2 sb0 = as_type<packed_bfloat2>(sb.x);
        const packed_bfloat2 sb1 = as_type<packed_bfloat2>(sb.y);
        const packed_bfloat2 sb2 = as_type<packed_bfloat2>(sb.z);
        const packed_bfloat2 sb3 = as_type<packed_bfloat2>(sb.w);
        const float sc00 = float(sb0[0]), bi00 = float(sb0[1]);
        const float sc01 = float(sb1[0]), bi01 = float(sb1[1]);
        const float sc10 = float(sb2[0]), bi10 = float(sb2[1]);
        const float sc11 = float(sb3[0]), bi11 = float(sb3[1]);

        const ulong xo_g = ulong(g) * 64ul;
        const ulong2 ax00_0 = *(const device ulong2*)(x00 + xo_g);
        const ulong2 ax00_1 = *(const device ulong2*)(x00 + xo_g + 8);
        const ulong2 ax01_0 = *(const device ulong2*)(x01 + xo_g);
        const ulong2 ax01_1 = *(const device ulong2*)(x01 + xo_g + 8);
        ulong2 ax10_0 = ulong2(0), ax10_1 = ulong2(0), ax11_0 = ulong2(0), ax11_1 = ulong2(0);
        if (MT >= 2) {
            ax10_0 = *(const device ulong2*)(x10 + xo_g);
            ax10_1 = *(const device ulong2*)(x10 + xo_g + 8);
            ax11_0 = *(const device ulong2*)(x11 + xo_g);
            ax11_1 = *(const device ulong2*)(x11 + xo_g + 8);
        }

        const uint u00[4] = {w00.x, w00.y, w00.z, w00.w};
        const uint u01[4] = {w01.x, w01.y, w01.z, w01.w};
        const uint u10[4] = {w10.x, w10.y, w10.z, w10.w};
        const uint u11[4] = {w11.x, w11.y, w11.z, w11.w};

        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const float4 f00 = fma(float4(as_type<uchar4>(u00[j])), sc00, bi00);
            const float4 f01 = fma(float4(as_type<uchar4>(u01[j])), sc01, bi01);
            const float4 f10 = fma(float4(as_type<uchar4>(u10[j])), sc10, bi10);
            const float4 f11 = fma(float4(as_type<uchar4>(u11[j])), sc11, bi11);
            vec<bfloat, 8> B0, B1;
            B0[0]=bfloat(f00.x); B0[1]=bfloat(f00.y); B0[2]=bfloat(f00.z); B0[3]=bfloat(f00.w);
            B0[4]=bfloat(f01.x); B0[5]=bfloat(f01.y); B0[6]=bfloat(f01.z); B0[7]=bfloat(f01.w);
            B1[0]=bfloat(f10.x); B1[1]=bfloat(f10.y); B1[2]=bfloat(f10.z); B1[3]=bfloat(f10.w);
            B1[4]=bfloat(f11.x); B1[5]=bfloat(f11.y); B1[6]=bfloat(f11.z); B1[7]=bfloat(f11.w);

            const ulong r00 = (j == 0) ? ax00_0.x : ((j == 1) ? ax00_0.y : ((j == 2) ? ax00_1.x : ax00_1.y));
            const ulong r01 = (j == 0) ? ax01_0.x : ((j == 1) ? ax01_0.y : ((j == 2) ? ax01_1.x : ax01_1.y));
            const vec<bfloat, 4> a0 = as_type<vec<bfloat, 4>>(r00);
            const vec<bfloat, 4> a1 = as_type<vec<bfloat, 4>>(r01);
            vec<bfloat, 8> A;
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0_0, acc1_0, A, B0, B1);
            if (MT >= 2) {
                const ulong r10 = (j == 0) ? ax10_0.x : ((j == 1) ? ax10_0.y : ((j == 2) ? ax10_1.x : ax10_1.y));
                const ulong r11 = (j == 0) ? ax11_0.x : ((j == 1) ? ax11_0.y : ((j == 2) ? ax11_1.x : ax11_1.y));
                const vec<bfloat, 4> b0 = as_type<vec<bfloat, 4>>(r10);
                const vec<bfloat, 4> b1 = as_type<vec<bfloat, 4>>(r11);
                vec<bfloat, 8> A1;
                A1[0]=b0[0]; A1[1]=b0[1]; A1[2]=b0[2]; A1[3]=b0[3]; A1[4]=b1[0]; A1[5]=b1[1]; A1[6]=b1[2]; A1[7]=b1[3];
                v41_nax_mma_16x32x16(acc0_1, acc1_1, A1, B0, B1);
            }
        }
    }
}

threadgroup float tg_y[SG_M * 16 * 32];
threadgroup float* tg_m = tg_y + int(m_sg) * 512;
for (int mt = 0; mt < MT; ++mt) {
    const int base_r = mt * 16;
    const bool valid_m = active_m && (base_r < rem_m);
    const int chunk_m = valid_m ? min(16, rem_m - base_r) : 0;
    const vec<float, 8> a0 = (mt == 0) ? acc0_0 : acc0_1;
    const vec<float, 8> a1 = (mt == 0) ? acc1_0 : acc1_1;
    if (KS == 1) {
        if (valid_m) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_m + r * 32 + fn;
                    rp[0]=float(bfloat(a0[4*i+0])); rp[1]=float(bfloat(a0[4*i+1])); rp[2]=float(bfloat(a0[4*i+2])); rp[3]=float(bfloat(a0[4*i+3]));
                    rp[16]=float(bfloat(a1[4*i+0])); rp[17]=float(bfloat(a1[4*i+1])); rp[18]=float(bfloat(a1[4*i+2])); rp[19]=float(bfloat(a1[4*i+3]));
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (valid_m && ks_id == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_m + r * 32 + fn;
                    rp[0]=a0[4*i+0]; rp[1]=a0[4*i+1]; rp[2]=a0[4*i+2]; rp[3]=a0[4*i+3];
                    rp[16]=a1[4*i+0]; rp[17]=a1[4*i+1]; rp[18]=a1[4*i+2]; rp[19]=a1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_m && ks_id == 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < chunk_m) {
                    threadgroup float* rp = tg_m + r * 32 + fn;
                    rp[0]=float(bfloat(a0[4*i+0]+rp[0])); rp[1]=float(bfloat(a0[4*i+1]+rp[1]));
                    rp[2]=float(bfloat(a0[4*i+2]+rp[2])); rp[3]=float(bfloat(a0[4*i+3]+rp[3]));
                    rp[16]=float(bfloat(a1[4*i+0]+rp[16])); rp[17]=float(bfloat(a1[4*i+1]+rp[17]));
                    rp[18]=float(bfloat(a1[4*i+2]+rp[18])); rp[19]=float(bfloat(a1[4*i+3]+rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (valid_m) {
        const int col = n0 + int(lane);
        for (int r = int(ks_id); r < chunk_m; r += KS) {
            const int tok = m0 + base_r + r;
            float acc = tg_m[r * 32 + int(lane)];
            #pragma clang loop unroll(full)
            for (int e = 0; e < 6; ++e) {
                const uint slot = inverse[tok * 6 + e];
                acc += float(routed_sorted[ulong(slot) * ulong(N_OUT) + ulong(col)]);
            }
            y_out[ulong(tok) * ulong(N_OUT) + ulong(col)] = bfloat(acc);
        }
    }
    if (mt + 1 < MT) threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_REPACK_MXFP4_TILED_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int K_U32  = K / 8;
constexpr int S_GRP  = K / 32;
const uint lane = thread_index_in_simdgroup;
const uint is_w3 = (IS_PAIR) ? simdgroup_index_in_threadgroup : 0u;
const int tile_n = int(threadgroup_position_in_grid.x);
const int e_id   = int(threadgroup_position_in_grid.y);
const int n0 = tile_n * 32;
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int rows[4] = {n0 + fm, n0 + fm + 8, n0 + 16 + fm, n0 + 16 + fm + 8};
const device uint* w_src = (is_w3 == 0u) ? w1 : w3;
const device uchar* s_src = (is_w3 == 0u) ? s1 : s3;
const ulong e_wbase = ulong(e_id) * ulong(N_OUT) * ulong(K_U32);
const ulong e_sbase = ulong(e_id) * ulong(N_OUT) * ulong(S_GRP);
const ulong dst_tile_off = IS_PAIR
    ? ((ulong(e_id) * ulong(N_OUT / 32) + ulong(tile_n)) * 2ul + ulong(is_w3)) * ulong(GROUPS) * 272ul
    : (ulong(e_id) * ulong(N_OUT / 32) + ulong(tile_n)) * ulong(GROUPS) * 272ul;
device uint* dst_tile = w_packed + dst_tile_off;

for (int g = 0; g < GROUPS; ++g) {
    device uint* dst_g = dst_tile + ulong(g) * 272ul;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
        const ulong w_off = e_wbase + ulong(rows[r]) * ulong(K_U32) + ulong(g * 8 + q4 * 2);
        const uint2 wv = *(const device uint2*)(w_src + w_off);
        const ulong base_out = ulong(r) * 64ul + ulong(lane) * 2ul;
        dst_g[base_out + 0ul] = wv.x;
        dst_g[base_out + 1ul] = wv.y;
    }
    if (lane < 16u) {
        const int r0 = n0 + int(lane) * 2;
        const int r1 = r0 + 1;
        const uchar s00 = s_src[e_sbase + ulong(r0) * ulong(S_GRP) + ulong(g * 2 + 0)];
        const uchar s01 = s_src[e_sbase + ulong(r0) * ulong(S_GRP) + ulong(g * 2 + 1)];
        const uchar s10 = s_src[e_sbase + ulong(r1) * ulong(S_GRP) + ulong(g * 2 + 0)];
        const uchar s11 = s_src[e_sbase + ulong(r1) * ulong(S_GRP) + ulong(g * 2 + 1)];
        dst_g[256ul + ulong(lane)] = uint(s00) | (uint(s01) << 8) | (uint(s10) << 16) | (uint(s11) << 24);
    }
}
"""

_DSPARK_W13_MXFP4_TILED_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int N_TILES = N_OUT / 32;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint is_w3 = (KS == 1) ? sg : (sg >> 1);
const uint ks_id = (KS == 1) ? 0u : (sg & 1u);
const int n_tiles_m = tile_table[0];
const int total_work = n_tiles_m * N_TILES;
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;
const int r_idx[4] = {fm, fm + 8, 16 + fm, 16 + fm + 8};
const int gps = GROUPS / KS;
const int g_start = int(ks_id) * gps;
const int g_end   = (int(ks_id) == KS - 1) ? GROUPS : (g_start + gps);

threadgroup float tg_g[16 * 32];
threadgroup float tg_u[16 * 32];
threadgroup int tg_wid;
const float lim = swiglu_lim[0];
const int n_sgs = 2 * KS;

for (;;) {
    if (sg == 0u && lane == 0u) tg_wid = atomic_fetch_add_explicit((device atomic_int*)work_ctr, 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int wid = tg_wid;
    if (wid >= total_work) break;
    const int tile_m = wid / N_TILES;
    const int tile_n = wid - tile_m * N_TILES;
    const int n0 = tile_n * 32;
    const int e_id   = tile_table[1 + tile_m * 3 + 0];
    const int m_off  = tile_table[1 + tile_m * 3 + 1];
    const int m_cnt  = tile_table[1 + tile_m * 3 + 2];

    const int slot0 = m_off + min(fm, m_cnt - 1);
    const int slot1 = m_off + min(fm + 8, m_cnt - 1);
    const device bfloat* x0 = x + ulong(tok_idx[slot0]) * ulong(K) + ulong(16 * q4);
    const device bfloat* x1 = x + ulong(tok_idx[slot1]) * ulong(K) + ulong(16 * q4);

    const device uint* w_tile = w_packed + ((ulong(e_id) * ulong(N_TILES) + ulong(tile_n)) * 2ul + ulong(is_w3)) * ulong(GROUPS) * 272ul;
    vec<float, 8> acc0 = vec<float, 8>(0.0f), acc1 = vec<float, 8>(0.0f);

    for (int g = g_start; g < g_end; ++g) {
        const device uint* wp = w_tile + ulong(g) * 272ul;
        const uint2 w00 = *(const device uint2*)(wp + 0ul   + ulong(lane) * 2ul);
        const uint2 w01 = *(const device uint2*)(wp + 64ul  + ulong(lane) * 2ul);
        const uint2 w10 = *(const device uint2*)(wp + 128ul + ulong(lane) * 2ul);
        const uint2 w11 = *(const device uint2*)(wp + 192ul + ulong(lane) * 2ul);

        const device uchar* sb = (const device uchar*)(wp + 256ul);
        const uchar e00 = sb[r_idx[0] * 2 + sg_sub];
        const uchar e01 = sb[r_idx[1] * 2 + sg_sub];
        const uchar e10 = sb[r_idx[2] * 2 + sg_sub];
        const uchar e11 = sb[r_idx[3] * 2 + sg_sub];

        const ulong xo_g = ulong(g) * 64ul;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint p00 = (j < 2) ? (w00.x >> (16 * j)) : (w00.y >> (16 * (j - 2)));
            const uint p01 = (j < 2) ? (w01.x >> (16 * j)) : (w01.y >> (16 * (j - 2)));
            const uint p10 = (j < 2) ? (w10.x >> (16 * j)) : (w10.y >> (16 * (j - 2)));
            const uint p11 = (j < 2) ? (w11.x >> (16 * j)) : (w11.y >> (16 * (j - 2)));
            vec<bfloat, 8> B0, B1, A;
            B0[0]=v41_mxfp4_unpack_bf16(p00 & 15u, e00); B0[1]=v41_mxfp4_unpack_bf16((p00 >> 4) & 15u, e00);
            B0[2]=v41_mxfp4_unpack_bf16((p00 >> 8) & 15u, e00); B0[3]=v41_mxfp4_unpack_bf16((p00 >> 12) & 15u, e00);
            B0[4]=v41_mxfp4_unpack_bf16(p01 & 15u, e01); B0[5]=v41_mxfp4_unpack_bf16((p01 >> 4) & 15u, e01);
            B0[6]=v41_mxfp4_unpack_bf16((p01 >> 8) & 15u, e01); B0[7]=v41_mxfp4_unpack_bf16((p01 >> 12) & 15u, e01);
            B1[0]=v41_mxfp4_unpack_bf16(p10 & 15u, e10); B1[1]=v41_mxfp4_unpack_bf16((p10 >> 4) & 15u, e10);
            B1[2]=v41_mxfp4_unpack_bf16((p10 >> 8) & 15u, e10); B1[3]=v41_mxfp4_unpack_bf16((p10 >> 12) & 15u, e10);
            B1[4]=v41_mxfp4_unpack_bf16(p11 & 15u, e11); B1[5]=v41_mxfp4_unpack_bf16((p11 >> 4) & 15u, e11);
            B1[6]=v41_mxfp4_unpack_bf16((p11 >> 8) & 15u, e11); B1[7]=v41_mxfp4_unpack_bf16((p11 >> 12) & 15u, e11);

            const ulong xo = xo_g + ulong(4 * j);
            const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x0 + xo);
            const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x1 + xo);
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
        }
    }

    threadgroup float* dst = (is_w3 == 0u) ? tg_g : tg_u;
    if (KS == 1) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < m_cnt) {
                threadgroup float* rp = dst + r * 32 + fn;
                rp[0]=float(bfloat(acc0[4*i+0])); rp[1]=float(bfloat(acc0[4*i+1])); rp[2]=float(bfloat(acc0[4*i+2])); rp[3]=float(bfloat(acc0[4*i+3]));
                rp[16]=float(bfloat(acc1[4*i+0])); rp[17]=float(bfloat(acc1[4*i+1])); rp[18]=float(bfloat(acc1[4*i+2])); rp[19]=float(bfloat(acc1[4*i+3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (ks_id == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < m_cnt) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]=acc0[4*i+0]; rp[1]=acc0[4*i+1]; rp[2]=acc0[4*i+2]; rp[3]=acc0[4*i+3];
                    rp[16]=acc1[4*i+0]; rp[17]=acc1[4*i+1]; rp[18]=acc1[4*i+2]; rp[19]=acc1[4*i+3];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_id == 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const int r = fm + 8 * i;
                if (r < m_cnt) {
                    threadgroup float* rp = dst + r * 32 + fn;
                    rp[0]=float(bfloat(acc0[4*i+0]+rp[0])); rp[1]=float(bfloat(acc0[4*i+1]+rp[1]));
                    rp[2]=float(bfloat(acc0[4*i+2]+rp[2])); rp[3]=float(bfloat(acc0[4*i+3]+rp[3]));
                    rp[16]=float(bfloat(acc1[4*i+0]+rp[16])); rp[17]=float(bfloat(acc1[4*i+1]+rp[17]));
                    rp[18]=float(bfloat(acc1[4*i+2]+rp[18])); rp[19]=float(bfloat(acc1[4*i+3]+rp[19]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int r = int(sg); r < m_cnt; r += n_sgs) {
        const float rw = w_sorted[m_off + r];
        float gv = tg_g[r * 32 + int(lane)];
        float uv = tg_u[r * 32 + int(lane)];
        if (lim > 0.0f) { gv = min(gv, lim); uv = clamp(uv, -lim, lim); }
        const float sw = (gv / (1.0f + exp(-gv))) * uv;
        const float v = float(bfloat(sw * rw));
        const float sc = v41_act_scale_f(max(simd_max(abs(v)), 1e-4f));
        y_out[ulong(m_off + r) * ulong(N_OUT) + ulong(n0 + int(lane))] = v41_act_quant_bf16(v, sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

_DSPARK_W2_MXFP4_TILED_SRC = r"""
constexpr int GROUPS = K / 64;
constexpr int N_TILES = N_OUT / 32;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int n_tiles_m = tile_table[0];
const int total_work = n_tiles_m * N_TILES;
const short2 coord = v41_nax_coord(lane);
const int fm = coord.y;
const int fn = coord.x;
const int q4 = fn >> 2;
const int sg_sub = q4 >> 1;
const int r_idx[4] = {fm, fm + 8, 16 + fm, 16 + fm + 8};
const int gps = GROUPS / KS;
const int g_start = int(sg) * gps;
const int g_end   = (int(sg) == KS - 1) ? GROUPS : (g_start + gps);

threadgroup float tg_y[16 * 32];
threadgroup int tg_wid;

for (;;) {
    if (sg == 0u && lane == 0u) tg_wid = atomic_fetch_add_explicit((device atomic_int*)work_ctr, 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int wid = tg_wid;
    if (wid >= total_work) break;
    const int tile_m = wid / N_TILES;
    const int tile_n = wid - tile_m * N_TILES;
    const int n0 = tile_n * 32;
    const int e_id   = tile_table[1 + tile_m * 3 + 0];
    const int m_off  = tile_table[1 + tile_m * 3 + 1];
    const int m_cnt  = tile_table[1 + tile_m * 3 + 2];

    const device bfloat* x0 = x + ulong(m_off + min(fm, m_cnt - 1)) * ulong(K) + ulong(16 * q4);
    const device bfloat* x1 = x + ulong(m_off + min(fm + 8, m_cnt - 1)) * ulong(K) + ulong(16 * q4);
    const device uint* w_tile = w_packed + (ulong(e_id) * ulong(N_TILES) + ulong(tile_n)) * ulong(GROUPS) * 272ul;
    vec<float, 8> acc0 = vec<float, 8>(0.0f), acc1 = vec<float, 8>(0.0f);

    for (int g = g_start; g < g_end; ++g) {
        const device uint* wp = w_tile + ulong(g) * 272ul;
        const uint2 w00 = *(const device uint2*)(wp + 0ul   + ulong(lane) * 2ul);
        const uint2 w01 = *(const device uint2*)(wp + 64ul  + ulong(lane) * 2ul);
        const uint2 w10 = *(const device uint2*)(wp + 128ul + ulong(lane) * 2ul);
        const uint2 w11 = *(const device uint2*)(wp + 192ul + ulong(lane) * 2ul);

        const device uchar* sb = (const device uchar*)(wp + 256ul);
        const uchar e00 = sb[r_idx[0] * 2 + sg_sub];
        const uchar e01 = sb[r_idx[1] * 2 + sg_sub];
        const uchar e10 = sb[r_idx[2] * 2 + sg_sub];
        const uchar e11 = sb[r_idx[3] * 2 + sg_sub];

        const ulong xo_g = ulong(g) * 64ul;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const uint p00 = (j < 2) ? (w00.x >> (16 * j)) : (w00.y >> (16 * (j - 2)));
            const uint p01 = (j < 2) ? (w01.x >> (16 * j)) : (w01.y >> (16 * (j - 2)));
            const uint p10 = (j < 2) ? (w10.x >> (16 * j)) : (w10.y >> (16 * (j - 2)));
            const uint p11 = (j < 2) ? (w11.x >> (16 * j)) : (w11.y >> (16 * (j - 2)));
            vec<bfloat, 8> B0, B1, A;
            B0[0]=v41_mxfp4_unpack_bf16(p00 & 15u, e00); B0[1]=v41_mxfp4_unpack_bf16((p00 >> 4) & 15u, e00);
            B0[2]=v41_mxfp4_unpack_bf16((p00 >> 8) & 15u, e00); B0[3]=v41_mxfp4_unpack_bf16((p00 >> 12) & 15u, e00);
            B0[4]=v41_mxfp4_unpack_bf16(p01 & 15u, e01); B0[5]=v41_mxfp4_unpack_bf16((p01 >> 4) & 15u, e01);
            B0[6]=v41_mxfp4_unpack_bf16((p01 >> 8) & 15u, e01); B0[7]=v41_mxfp4_unpack_bf16((p01 >> 12) & 15u, e01);
            B1[0]=v41_mxfp4_unpack_bf16(p10 & 15u, e10); B1[1]=v41_mxfp4_unpack_bf16((p10 >> 4) & 15u, e10);
            B1[2]=v41_mxfp4_unpack_bf16((p10 >> 8) & 15u, e10); B1[3]=v41_mxfp4_unpack_bf16((p10 >> 12) & 15u, e10);
            B1[4]=v41_mxfp4_unpack_bf16(p11 & 15u, e11); B1[5]=v41_mxfp4_unpack_bf16((p11 >> 4) & 15u, e11);
            B1[6]=v41_mxfp4_unpack_bf16((p11 >> 8) & 15u, e11); B1[7]=v41_mxfp4_unpack_bf16((p11 >> 12) & 15u, e11);

            const ulong xo = xo_g + ulong(4 * j);
            const packed_bfloat4 a0 = *(const device packed_bfloat4*)(x0 + xo);
            const packed_bfloat4 a1 = *(const device packed_bfloat4*)(x1 + xo);
            A[0]=a0[0]; A[1]=a0[1]; A[2]=a0[2]; A[3]=a0[3]; A[4]=a1[0]; A[5]=a1[1]; A[6]=a1[2]; A[7]=a1[3];
            v41_nax_mma_16x32x16(acc0, acc1, A, B0, B1);
        }
    }
    if (sg == 1u) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < m_cnt) {
                threadgroup float* rp = tg_y + r * 32 + fn;
                rp[0]=acc0[4*i+0]; rp[1]=acc0[4*i+1]; rp[2]=acc0[4*i+2]; rp[3]=acc0[4*i+3];
                rp[16]=acc1[4*i+0]; rp[17]=acc1[4*i+1]; rp[18]=acc1[4*i+2]; rp[19]=acc1[4*i+3];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < m_cnt) {
                const threadgroup float* rp = tg_y + r * 32 + fn;
                device bfloat* op = y_out + ulong(m_off + r) * ulong(N_OUT) + ulong(n0 + fn);
                op[0]=bfloat(acc0[4*i+0]+rp[0]); op[1]=bfloat(acc0[4*i+1]+rp[1]);
                op[2]=bfloat(acc0[4*i+2]+rp[2]); op[3]=bfloat(acc0[4*i+3]+rp[3]);
                op[16]=bfloat(acc1[4*i+0]+rp[16]); op[17]=bfloat(acc1[4*i+1]+rp[17]);
                op[18]=bfloat(acc1[4*i+2]+rp[18]); op[19]=bfloat(acc1[4*i+3]+rp[19]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""


@functools.cache
def _repack_sh_w13_aff8_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_sh_w13_aff8_tiled",
        input_names=["w1", "s1", "b1", "w3", "s3", "b3"],
        output_names=["w_packed"],
        header=_FUSED_NAX_HDR,
        source=_REPACK_SH_W13_AFF8_SRC,
    )


@functools.cache
def _sh_w13_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_sh_w13_tiled_nax",
        input_names=["x", "w_packed", "nb_buf", "swiglu_lim"],
        output_names=["out"],
        header=_FUSED_NAX_HDR,
        source=_SH_W13_TILED_NAX_SRC,
    )


@functools.cache
def _sh_w2_comb_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_sh_w2_comb_tiled_nax",
        input_names=["h", "w_packed", "routed_sorted", "inverse", "nb_buf"],
        output_names=["y_out"],
        header=_FUSED_NAX_HDR,
        source=_SH_W2_COMB_TILED_NAX_SRC,
    )


@functools.cache
def _repack_mxfp4_tiled_kernel():
    return mx.fast.metal_kernel(
        name="v41_repack_mxfp4_tiled",
        input_names=["w1", "s1", "w3", "s3"],
        output_names=["w_packed"],
        header=_FUSED_NAX_HDR,
        source=_REPACK_MXFP4_TILED_SRC,
    )


@functools.cache
def _dspark_w13_mxfp4_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_w13_mxfp4_tiled_nax",
        input_names=["x", "w_packed", "w_sorted", "tok_idx", "tile_table", "swiglu_lim", "work_ctr"],
        output_names=["y_out"],
        header=_MXFP4_NAX_HDR,
        source=_DSPARK_W13_MXFP4_TILED_SRC,
    )


@functools.cache
def _dspark_w2_mxfp4_tiled_nax_kernel():
    return mx.fast.metal_kernel(
        name="v41_dspark_w2_mxfp4_tiled_nax",
        input_names=["x", "w_packed", "tile_table", "work_ctr"],
        output_names=["y_out"],
        header=_MXFP4_NAX_HDR,
        source=_DSPARK_W2_MXFP4_TILED_SRC,
    )


def shared_w13_tiled_nax(
    x_2d: mx.array,
    w13_packed: mx.array,
    *,
    n_out: int,
    k_in: int,
    swiglu_limit: float = 0.0,
    ks: int = 2,
    mt: Optional[int] = None,
    sg_m: Optional[int] = None,
) -> mx.array:
    """Hardware-native contiguous tile-major 8-bit affine shared w1+w3+SwiGLU+act_quant."""
    nb = int(x_2d.shape[0])
    if mt is None and sg_m is None:
        if nb <= 19:
            mt, sg_m = 1, 1
        elif nb <= 24 and int(ks) == 2:
            mt, sg_m = 1, 4
        elif nb <= 32 and int(ks) == 2:
            mt, sg_m = 1, 2
        elif nb <= 48 and int(ks) == 2:
            # Wave 41E: exact 3x16=48 fit (no idle 4th SG!)
            mt, sg_m = 1, 3
        elif nb >= 49 and int(ks) == 2:
            mt, sg_m = 1, 4
        elif nb <= 24 or nb >= 48:
            mt, sg_m = 2, 1
        else:
            mt, sg_m = 1, 1
    else:
        if mt is None:
            mt = 1 if (nb <= 24 or 33 <= nb <= 48) else 2
        if sg_m is None:
            sg_m = 1
    sgm_eff = max(1, min(4, int(sg_m)))
    tm = (nb + 16 * int(mt) * sgm_eff - 1) // (16 * int(mt) * sgm_eff)
    tpg = 2 * int(ks) * sgm_eff * 32
    (out,) = _sh_w13_tiled_nax_kernel()(
        inputs=[mx.contiguous(x_2d), w13_packed, _nb_i32(nb), _lim_scalar(float(swiglu_limit or 0.0))],
        template=[("K", int(k_in)), ("N_OUT", int(n_out)), ("MT", int(mt)), ("KS", int(ks)), ("SG_M", sgm_eff)],
        grid=((int(n_out) // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return out


def shared_w2_combine_tiled_nax(
    h_2d: mx.array,
    w2_packed: mx.array,
    routed_sorted: mx.array,
    inverse: mx.array,
    *,
    n_out: int,
    k_in: int,
    ks: int = 2,
    mt: Optional[int] = None,
    sg_m: Optional[int] = None,
) -> mx.array:
    """Hardware-native contiguous tile-major 8-bit affine shared w2 + 6-expert combine."""
    nb = int(h_2d.shape[0])
    if mt is None and sg_m is None:
        if nb <= 16:
            mt, sg_m = 1, 1
        elif nb <= 24:
            # Wave 35 cold-DRAM (40L): MT=1, SG_M=3 beats MT=2, SG_M=2 by -0.20ms at nb=24 (0.00e+00).
            mt, sg_m = 1, 3
        elif nb <= 32:
            mt, sg_m = 2, 1
        elif nb <= 48:
            mt, sg_m = 1, 3
        else:
            # Wave 41E cold-DRAM (40L): MT=1, SG_M=4 fits all 64 rows in tm=1 (1x DRAM weight read vs tm=2!).
            mt, sg_m = 1, 4
    else:
        if mt is None:
            mt = 1 if (nb <= 24 or 33 <= nb <= 48) else 2
        if sg_m is None:
            sg_m = 1
    sgm_eff = max(1, min(4, int(sg_m)))
    tm = (nb + 16 * int(mt) * sgm_eff - 1) // (16 * int(mt) * sgm_eff)
    tpg = int(ks) * sgm_eff * 32
    (out,) = _sh_w2_comb_tiled_nax_kernel()(
        inputs=[mx.contiguous(h_2d), w2_packed, mx.contiguous(routed_sorted), mx.contiguous(inverse), _nb_i32(nb)],
        template=[("K", int(k_in)), ("N_OUT", int(n_out)), ("MT", int(mt)), ("KS", int(ks)), ("SG_M", sgm_eff)],
        grid=((int(n_out) // 32) * tpg, tm, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(nb, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return out


def gather_qmm_fused_w13_mxfp4_tiled_nax(
    x_2d: mx.array,
    w13_packed: mx.array,
    w_sorted: mx.array,
    tok_idx: mx.array,
    tile_table: mx.array,
    *,
    n_out: int,
    k_in: int,
    swiglu_limit: float = 0.0,
    ks: int = 2,
) -> mx.array:
    """Hardware-native contiguous tile-major DSpark MXFP4 fused w1+w3+SwiGLU+act_quant."""
    M = int(w_sorted.shape[0])
    n_tgs = min(max(1, M * (int(n_out) // 32)), 640)
    tpg = 2 * int(ks) * 32
    ctr = mx.zeros((8,), mx.int32)
    (out,) = _dspark_w13_mxfp4_tiled_nax_kernel()(
        inputs=[
            mx.contiguous(x_2d),
            w13_packed,
            mx.contiguous(w_sorted.astype(mx.float32)),
            mx.contiguous(tok_idx.astype(mx.int32)),
            tile_table,
            _lim_scalar(float(swiglu_limit or 0.0)),
            ctr,
        ],
        template=[("N_OUT", int(n_out)), ("K", int(k_in)), ("KS", int(ks))],
        grid=(n_tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(M, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return out.reshape(M, 1, int(n_out))


def gather_qmm_w2_mxfp4_tiled_nax(
    h_sorted: mx.array,
    w2_packed: mx.array,
    tile_table: mx.array,
    *,
    n_out: int,
    k_in: int,
    ks: int = 2,
) -> mx.array:
    """Hardware-native contiguous tile-major DSpark MXFP4 w2."""
    M = int(h_sorted.shape[0])
    n_tgs = min(max(1, M * (int(n_out) // 32)), 960)
    tpg = int(ks) * 32
    ctr = mx.zeros((8,), mx.int32)
    (y_2d,) = _dspark_w2_mxfp4_tiled_nax_kernel()(
        inputs=[mx.contiguous(h_sorted.reshape(M, int(k_in))), w2_packed, tile_table, ctr],
        template=[("N_OUT", int(n_out)), ("K", int(k_in)), ("KS", int(ks))],
        grid=(n_tgs * tpg, 1, 1),
        threadgroup=(tpg, 1, 1),
        output_shapes=[(M, int(n_out))],
        output_dtypes=[mx.bfloat16],
    )
    return y_2d.reshape(M, 1, int(n_out))


def repack_v41_weights_tiled(lang_model) -> tuple[int, int]:
    """One-time load-time GPU repack of DeepSeek-V4.1 weights into hardware-native NAX tile-major layout.

    - Routed MoE (w1+w3 and w2): repacked in-place layer-by-layer (0.00 GiB extra RAM, 0.000000 bit-exact).
    - Dense Q8 (wq_b, wo_b): cached side-by-side (~3.6 GiB total) so prefill L>64 retains original mx.quantized_matmul.
    """
    import logging as _logging
    import time as _time

    if mx.default_device() == mx.cpu or not tiled_weights_enabled():
        return (0, 0)
    _log = _logging.getLogger(__name__)
    t0 = _time.perf_counter()
    c = getattr(lang_model, "_config", None)
    if c is None:
        return (0, 0)
    layers = getattr(lang_model, "pipeline_layers", None) or getattr(lang_model, "layers", [])
    n_moe, n_dense = 0, 0
    do_dense = tiled_dense_enabled()

    for idx, layer in enumerate(layers):
        if layer is None:
            continue
        # 1. Routed MoE in-place repack (0 extra bytes!)
        # D-0115#2: Preserve original routed MoE weights when a8_prefill=True (a8_prefill reads e.w1/w2/w3 directly).
        ffn = getattr(layer, "ffn", None)
        e = getattr(ffn, "experts", None) if ffn is not None else None
        if (
            not getattr(c, "a8_prefill", False)
            and e is not None
            and not hasattr(e, "slots")
            and hasattr(e, "w1")
            and hasattr(e, "w3")
            and hasattr(e, "w2")
            and getattr(e.w1, "mode", None) == "affine"
            and getattr(e.w3, "mode", None) == "affine"
            and getattr(e.w2, "mode", None) == "affine"
            and getattr(e.w1, "group_size", 0) == 64
            and getattr(e.w3, "group_size", 0) == 64
            and getattr(e.w2, "group_size", 0) == 64
            and getattr(e.w1, "bits", 0) == getattr(e.w3, "bits", 0)
            and getattr(e.w1, "bits", 0) in (2, 3)
            and getattr(e.w2, "bits", 0) == 3
            and getattr(e.w1, "scales", None) is not None
            and getattr(e.w1, "biases", None) is not None
            and e.w1.scales.dtype == mx.bfloat16
            and e.w2.scales.dtype == mx.bfloat16
            and e.w1.weight.ndim == 3
            and e.w2.weight.ndim == 3
        ):
            ne, n_inter, _ = (int(v) for v in e.w1.weight.shape)
            _, n_dim, _ = (int(v) for v in e.w2.weight.shape)
            b13 = int(e.w1.bits)
            if n_inter % 128 == 0 and n_dim % 128 == 0:
                if b13 == 2:
                    (w13_pk,) = _repack_w13_2b_kernel()(
                        inputs=[e.w1.weight, e.w1.scales, e.w1.biases, e.w3.weight, e.w3.scales, e.w3.biases],
                        template=[("N_OUT", n_inter), ("K", n_dim)],
                        grid=((n_inter // 32) * 64, ne, 1),
                        threadgroup=(64, 1, 1),
                        output_shapes=[(ne, n_inter // 32, 2, n_dim // 64, 160)],
                        output_dtypes=[mx.uint32],
                    )
                else:
                    (w13_pk,) = _repack_3b_kernel()(
                        inputs=[e.w1.weight, e.w1.scales, e.w1.biases, e.w3.weight, e.w3.scales, e.w3.biases],
                        template=[("N_OUT", n_inter), ("K", n_dim), ("IS_PAIR", 1)],
                        grid=((n_inter // 32) * 64, ne, 1),
                        threadgroup=(64, 1, 1),
                        output_shapes=[(ne, n_inter // 32, 2, n_dim // 64, 224)],
                        output_dtypes=[mx.uint32],
                    )
                mx.eval(w13_pk)
                object.__setattr__(e, "_omlx_tiled_w13", (w13_pk, b13, n_inter, n_dim, ne))
                # D-0115#2: Preserve num_experts metadata before freeing original w1/w2/w3 buffers.
                setattr(e, "num_experts", ne)
                # Free original w1/w3 buffers immediately while preserving dtype metadata
                e.w1.weight = mx.zeros((0,), mx.uint32)
                e.w1.scales = mx.zeros((0,), mx.bfloat16)
                e.w1.biases = mx.zeros((0,), mx.bfloat16)
                e.w3.weight = mx.zeros((0,), mx.uint32)
                e.w3.scales = mx.zeros((0,), mx.bfloat16)
                e.w3.biases = mx.zeros((0,), mx.bfloat16)

                (w2_pk,) = _repack_3b_kernel()(
                    inputs=[e.w2.weight, e.w2.scales, e.w2.biases, e.w2.weight, e.w2.scales, e.w2.biases],
                    template=[("N_OUT", n_dim), ("K", n_inter), ("IS_PAIR", 0)],
                    grid=((n_dim // 32) * 32, ne, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(ne, n_dim // 32, n_inter // 64, 224)],
                    output_dtypes=[mx.uint32],
                )
                mx.eval(w2_pk)
                object.__setattr__(e, "_omlx_tiled_w2", (w2_pk, 3, n_dim, n_inter, ne))
                e.w2.weight = mx.zeros((0,), mx.uint32)
                e.w2.scales = mx.zeros((0,), mx.bfloat16)
                e.w2.biases = mx.zeros((0,), mx.bfloat16)
                n_moe += 1
                if n_moe % 4 == 0:
                    mx.clear_cache()

        # 2. Dense Q8 side-by-side repack for wq_b & wo_b (~3.6 GiB total across 40L)
        if do_dense:
            att = getattr(layer, "attn", None)
            if att is not None:
                for proj_name in ("wq_b", "wo_b"):
                    p = getattr(att, proj_name, None)
                    if (
                        p is not None
                        and getattr(p, "mode", None) == "affine"
                        and getattr(p, "bits", 0) == 8
                        and getattr(p, "group_size", 0) == 64
                        and getattr(p, "scales", None) is not None
                        and getattr(p, "biases", None) is not None
                        and p.scales.dtype == mx.bfloat16
                        and p.weight.ndim == 2
                    ):
                        n_o = int(p.weight.shape[0])
                        k_i = int(p.weight.shape[1]) * 4
                        if n_o % 128 == 0 and k_i % 64 == 0:
                            (wp,) = _repack_dense_aff8_kernel()(
                                inputs=[p.weight, p.scales, p.biases],
                                template=[("N_OUT", n_o), ("K", k_i)],
                                grid=((n_o // 32) * 32, 1, 1),
                                threadgroup=(32, 1, 1),
                                output_shapes=[(n_o // 32, k_i // 64, 544)],
                                output_dtypes=[mx.uint32],
                            )
                            mx.eval(wp)
                            object.__setattr__(p, "_omlx_tiled_w", (wp, n_o, k_i))
                            n_dense += 1
                qa_p = getattr(att, "wq_a", None)
                kv_p = getattr(att, "wkv", None)
                if (
                    qa_p is not None
                    and kv_p is not None
                    and getattr(qa_p, "mode", None) == "affine"
                    and getattr(kv_p, "mode", None) == "affine"
                    and getattr(qa_p, "bits", 0) == 8
                    and getattr(kv_p, "bits", 0) == 8
                    and getattr(qa_p, "group_size", 0) == 64
                    and getattr(kv_p, "group_size", 0) == 64
                    and getattr(qa_p, "scales", None) is not None
                    and getattr(qa_p, "biases", None) is not None
                    and getattr(kv_p, "scales", None) is not None
                    and getattr(kv_p, "biases", None) is not None
                    and qa_p.scales.dtype == mx.bfloat16
                    and kv_p.scales.dtype == mx.bfloat16
                    and qa_p.weight.ndim == 2
                    and kv_p.weight.ndim == 2
                ):
                    na_f = int(qa_p.weight.shape[0])
                    n_tot = na_f + int(kv_p.weight.shape[0])
                    k_i = int(qa_p.weight.shape[1]) * 4
                    if n_tot % 64 == 0 and k_i % 512 == 0:
                        wab = mx.concatenate([qa_p.weight, kv_p.weight], axis=0)
                        sab = mx.concatenate([qa_p.scales, kv_p.scales], axis=0)
                        bab = mx.concatenate([qa_p.biases, kv_p.biases], axis=0)
                        (wp_ab,) = _repack_dense_aff8_kernel()(
                            inputs=[wab, sab, bab],
                            template=[("N_OUT", n_tot), ("K", k_i)],
                            grid=((n_tot // 32) * 32, 1, 1),
                            threadgroup=(32, 1, 1),
                            output_shapes=[(n_tot // 32, k_i // 64, 544)],
                            output_dtypes=[mx.uint32],
                        )
                        mx.eval(wp_ab)
                        del wab, sab, bab
                        object.__setattr__(qa_p, "_omlx_tiled_ab", (qa_p.weight, kv_p.weight, (wp_ab, n_tot, k_i, na_f)))
                        n_dense += 1
                # v3 Pillar 3/4: Removed dead _omlx_tiled_woa allocation leak (previously packed
                # k_oa = wq_oa.shape[1] = 1024 != 4096, leaking 0.3223 GiB across 40 layers).
                # decode_fused.py uses woa_regdirect_nax_bf16 directly on MXFP8 wo_a with zero copy.
            s = getattr(ffn, "shared_experts", None) if ffn is not None else None
            if (
                s is not None
                and getattr(s, "w1", None) is not None
                and getattr(s, "w3", None) is not None
                and getattr(s, "w2", None) is not None
                and getattr(s.w1, "mode", None) == "affine"
                and getattr(s.w3, "mode", None) == "affine"
                and getattr(s.w2, "mode", None) == "affine"
                and getattr(s.w1, "bits", 0) == 8
                and getattr(s.w3, "bits", 0) == 8
                and getattr(s.w2, "bits", 0) == 8
                and getattr(s.w1, "group_size", 0) == 64
                and getattr(s.w3, "group_size", 0) == 64
                and getattr(s.w2, "group_size", 0) == 64
                and getattr(s.w1, "biases", None) is not None
                and getattr(s.w3, "biases", None) is not None
                and getattr(s.w2, "biases", None) is not None
                and s.w1.scales.dtype == mx.bfloat16
                and s.w2.scales.dtype == mx.bfloat16
                and s.w1.weight.ndim == 2
            ):
                n_inter = int(s.w1.weight.shape[0])
                n_dim = int(s.w2.weight.shape[0])
                if n_inter % 64 == 0 and n_dim % 128 == 0 and int(s.w1.weight.shape[1]) * 4 == n_dim:
                    (sw13_pk,) = _repack_sh_w13_aff8_kernel()(
                        inputs=[s.w1.weight, s.w1.scales, s.w1.biases, s.w3.weight, s.w3.scales, s.w3.biases],
                        template=[("K", n_dim)],
                        grid=((n_inter // 32) * 64, 1, 1),
                        threadgroup=(64, 1, 1),
                        output_shapes=[(n_inter // 32, 2, n_dim // 64, 544)],
                        output_dtypes=[mx.uint32],
                    )
                    (sw2_pk,) = _repack_dense_aff8_kernel()(
                        inputs=[s.w2.weight, s.w2.scales, s.w2.biases],
                        template=[("N_OUT", n_dim), ("K", n_inter)],
                        grid=((n_dim // 32) * 32, 1, 1),
                        threadgroup=(32, 1, 1),
                        output_shapes=[(n_dim // 32, n_inter // 64, 544)],
                        output_dtypes=[mx.uint32],
                    )
                    mx.eval(sw13_pk, sw2_pk)
                    object.__setattr__(s, "_omlx_tiled_w13", (sw13_pk, n_inter, n_dim))
                    object.__setattr__(s, "_omlx_tiled_w2", (sw2_pk, n_dim, n_inter))
                    n_dense += 2
            if (idx + 1) % 4 == 0:
                mx.clear_cache()

    # 3. DSpark 3L MXFP4 routed MoE side-by-side repack (~0.72 GiB total, preserves B=1..4 GEMV path)
    n_dspark = 0
    mtp_layers = getattr(lang_model, "mtp", None) or ()
    for stage in mtp_layers:
        ffn = getattr(stage, "ffn", None)
        e = getattr(ffn, "experts", None) if ffn is not None else None
        if (
            e is not None
            and getattr(e, "w1", None) is not None
            and getattr(e, "w3", None) is not None
            and getattr(e, "w2", None) is not None
            and getattr(e.w1, "mode", None) == "mxfp4"
            and getattr(e.w3, "mode", None) == "mxfp4"
            and getattr(e.w2, "mode", None) == "mxfp4"
            and getattr(e.w1, "group_size", 0) == 32
            and getattr(e.w3, "group_size", 0) == 32
            and getattr(e.w2, "group_size", 0) == 32
            and e.w1.weight.ndim == 3
        ):
            ne = int(e.w1.weight.shape[0])
            n_inter = int(e.w1.weight.shape[1])
            n_dim = int(e.w2.weight.shape[1])
            if n_inter % 64 == 0 and n_dim % 128 == 0:
                # Wave 39: Default DSpark 3L routed MoE (B>=4) to 3-bit affine tile-major ("q3"):
                # -0.30 to -0.35ms/step, -1.2 GiB wired RAM, zero acc drop, B=1 MXFP4 untouched!
                ds_q = os.environ.get("OMLX_V41_DSPARK_EXPERT_QUANT", "q3").strip().lower()
                if ds_q in ("q3", "q2.5", "q25") and n_inter % 128 == 0:
                    b13_ds = 2 if ds_q in ("q2.5", "q25") else 3
                    w1_f = mx.dequantize(e.w1.weight, e.w1.scales, None, group_size=32, bits=4, mode="mxfp4")
                    w1q, w1s, w1b = mx.quantize(w1_f, group_size=64, bits=b13_ds, mode="affine")
                    mx.eval(w1q, w1s, w1b)
                    del w1_f
                    w3_f = mx.dequantize(e.w3.weight, e.w3.scales, None, group_size=32, bits=4, mode="mxfp4")
                    w3q, w3s, w3b = mx.quantize(w3_f, group_size=64, bits=b13_ds, mode="affine")
                    mx.eval(w3q, w3s, w3b)
                    del w3_f
                    if b13_ds == 2:
                        (dw13_pk,) = _repack_w13_2b_kernel()(
                            inputs=[w1q, w1s.astype(mx.bfloat16), w1b.astype(mx.bfloat16), w3q, w3s.astype(mx.bfloat16), w3b.astype(mx.bfloat16)],
                            template=[("N_OUT", n_inter), ("K", n_dim)],
                            grid=((n_inter // 32) * 64, ne, 1),
                            threadgroup=(64, 1, 1),
                            output_shapes=[(ne, n_inter // 32, 2, n_dim // 64, 160)],
                            output_dtypes=[mx.uint32],
                        )
                    else:
                        (dw13_pk,) = _repack_3b_kernel()(
                            inputs=[w1q, w1s.astype(mx.bfloat16), w1b.astype(mx.bfloat16), w3q, w3s.astype(mx.bfloat16), w3b.astype(mx.bfloat16)],
                            template=[("N_OUT", n_inter), ("K", n_dim), ("IS_PAIR", 1)],
                            grid=((n_inter // 32) * 64, ne, 1),
                            threadgroup=(64, 1, 1),
                            output_shapes=[(ne, n_inter // 32, 2, n_dim // 64, 224)],
                            output_dtypes=[mx.uint32],
                        )
                    mx.eval(dw13_pk)
                    del w1q, w1s, w1b, w3q, w3s, w3b
                    w2_f = mx.dequantize(e.w2.weight, e.w2.scales, None, group_size=32, bits=4, mode="mxfp4")
                    w2q, w2s, w2b = mx.quantize(w2_f, group_size=64, bits=3, mode="affine")
                    mx.eval(w2q, w2s, w2b)
                    del w2_f
                    (dw2_pk,) = _repack_3b_kernel()(
                        inputs=[w2q, w2s.astype(mx.bfloat16), w2b.astype(mx.bfloat16), w2q, w2s.astype(mx.bfloat16), w2b.astype(mx.bfloat16)],
                        template=[("N_OUT", n_dim), ("K", n_inter), ("IS_PAIR", 0)],
                        grid=((n_dim // 32) * 32, ne, 1),
                        threadgroup=(32, 1, 1),
                        output_shapes=[(ne, n_dim // 32, n_inter // 64, 224)],
                        output_dtypes=[mx.uint32],
                    )
                    mx.eval(dw2_pk)
                    del w2q, w2s, w2b
                    object.__setattr__(e, "_omlx_tiled_aff_w13", (dw13_pk, b13_ds, n_inter, n_dim, ne))
                    object.__setattr__(e, "_omlx_tiled_aff_w2", (dw2_pk, 3, n_dim, n_inter, ne))
                    n_dspark += 1
                else:
                    (dw13_pk,) = _repack_mxfp4_tiled_kernel()(
                        inputs=[e.w1.weight, e.w1.scales, e.w3.weight, e.w3.scales],
                        template=[("N_OUT", n_inter), ("K", n_dim), ("IS_PAIR", 1)],
                        grid=((n_inter // 32) * 64, ne, 1),
                        threadgroup=(64, 1, 1),
                        output_shapes=[(ne, n_inter // 32, 2, n_dim // 64, 272)],
                        output_dtypes=[mx.uint32],
                    )
                    (dw2_pk,) = _repack_mxfp4_tiled_kernel()(
                        inputs=[e.w2.weight, e.w2.scales, e.w2.weight, e.w2.scales],
                        template=[("N_OUT", n_dim), ("K", n_inter), ("IS_PAIR", 0)],
                        grid=((n_dim // 32) * 32, ne, 1),
                        threadgroup=(32, 1, 1),
                        output_shapes=[(ne, n_dim // 32, n_inter // 64, 272)],
                        output_dtypes=[mx.uint32],
                    )
                    mx.eval(dw13_pk, dw2_pk)
                    object.__setattr__(e, "_omlx_tiled_mxfp4_w13", (dw13_pk, n_inter, n_dim, ne))
                    object.__setattr__(e, "_omlx_tiled_mxfp4_w2", (dw2_pk, n_dim, n_inter, ne))
                    n_dspark += 1
        # v3 Pillar 3/4: Removed 2nd dead _omlx_tiled_woa allocation leak on DSpark mtp_layers
        # (previously packed k_oa = wq_oa.shape[1] = 1024 != 4096, never matched at runtime).
        ds_att = getattr(stage, "attn", None)
        # Wave 40D: Quantize DSpark MXFP8 main_proj, wq_b, wo_b to Q4 affine shadow for B>=4
        # (-0.20ms/step on 3L DSpark, 100% lossless since target model is untouched; B=1 stays MXFP8).
        _ds_dq4 = os.environ.get("OMLX_V41_DSPARK_DENSE_Q4", "1").strip().lower() not in (
            "", "0", "false", "no", "off"
        )
        if _ds_dq4 and do_dense:
            for _proj_ds in (
                getattr(stage, "main_proj", None),
                getattr(ds_att, "wq_b", None) if ds_att is not None else None,
                getattr(ds_att, "wo_b", None) if ds_att is not None else None,
            ):
                if (
                    _proj_ds is not None
                    and getattr(_proj_ds, "mode", None) == "mxfp8"
                    and getattr(_proj_ds, "bits", 0) == 8
                    and getattr(_proj_ds, "group_size", 0) == 32
                    and getattr(_proj_ds, "weight", None) is not None
                    and getattr(_proj_ds, "scales", None) is not None
                    and int(_proj_ds.weight.shape[1]) % 64 == 0
                ):
                    _ds_scales_1d = (
                        _proj_ds.ephemeral_1d_scales()
                        if hasattr(_proj_ds, "ephemeral_1d_scales")
                        else _proj_ds.scales
                    )
                    _wf_ds = mx.dequantize(
                        _proj_ds.weight, _ds_scales_1d, None,
                        group_size=32, bits=8, mode="mxfp8",
                    ).astype(mx.bfloat16)
                    _q4_w, _q4_s, _q4_b = mx.quantize(_wf_ds, group_size=64, bits=4, mode="affine")
                    mx.eval(_q4_w, _q4_s, _q4_b)
                    del _wf_ds
                    object.__setattr__(_proj_ds, "_omlx_q4_shadow", (_q4_w, _q4_s, _q4_b))
                    n_dense += 1
        mh = getattr(stage, "markov_head", None)
        if mh is not None and do_dense and hasattr(mh, "_get_q8_head"):
            mw = getattr(getattr(mh, "head", None), "weight", None)
            if (
                mw is not None
                and mw.ndim == 2
                and mw.dtype == mx.bfloat16
                and int(mw.shape[0]) % 128 == 0
                and int(mw.shape[1]) % 64 == 0
            ):
                wq_m, sc_m, bi_m = mh._get_q8_head()
                n_o_m, k_i_m = int(mw.shape[0]), int(mw.shape[1])
                (wp_m,) = _repack_dense_aff8_kernel()(
                    inputs=[wq_m, sc_m, bi_m],
                    template=[("N_OUT", n_o_m), ("K", k_i_m)],
                    grid=((n_o_m // 32) * 32, 1, 1),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(n_o_m // 32, k_i_m // 64, 544)],
                    output_dtypes=[mx.uint32],
                )
                mx.eval(wp_m)
                object.__setattr__(mh, "_omlx_tiled_markov", (mw, wp_m, n_o_m, k_i_m))
                n_dense += 1

    mx.clear_cache()
    _log.info(
        "Repacked V4.1 weights to NAX tile-major layout: %d MoE layers (0 extra GiB), %d dense/shared projections, %d DSpark MXFP4 stages in %.2fs",
        n_moe, n_dense, n_dspark, _time.perf_counter() - t0,
    )
    return (n_moe, n_dense)
