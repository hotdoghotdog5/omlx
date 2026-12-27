// SPDX-License-Identifier: MIT
// W0-UP4-D2 v3 Redesigned 5-Arm Single-CB Bracketed Overlap & RT2-D2-15/17 Probe Shaders (MSL 4.1)
//
// Strictly matches production Metal 4.1 NAX kernels:
//   - Real `mpp::tensor_ops::matmul2d` + unevaluated `using SA0_t = decltype(tA.template slice<BK, BM>(0, 0));`
//     (zero UB for any M >= 1, float accumulation, non-const device bfloat NAX operands per :4385).
//   - Full OCP MX FP4 E2M1 + UE8M0 scale decoding via `v41_fp4_e2m1_to_f32` / `v41_ue8m0_to_f32`
//     (ZERO raw-byte-to-bfloat cast!) and real NAX-vs-NAX full Q*K + online softmax + P*V attention
//     across ALL 512 dims (kHeadDim == 512).
//   - Real NAX MoE P3 proxy (`BM=16, BK=32/64` 1-buf) + `MR4` scalar-4row comparison kernel.
//   - GPU `E_uniq` + `M_e,i` histogram kernel for `RT2-D2-15/17`.
//   - Explicit `threadgroup_barrier(mem_flags::mem_threadgroup)` between phases (zero TGMem WAR races).
//   - Designed strictly for compile verification (-Werror) under DEV-03; executed ONLY inside an
//     exclusive FIFO hardware slot.

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "../../include/v41_metal41_abi.h"
#include "../../include/v41_ocp_mx_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

struct W0ProbeFlushArgs {
    uint64_t dst_ptr;
    uint32_t count_u4;
    uint32_t seed;
};

struct W0ProbeDecodeAttnArgs {
    uint64_t q_ptr;      // [num_heads, 512] bfloat (non-const NAX operand!)
    uint64_t kv_ptr;     // [num_keys, 288] packed FP4 E2M1 (256 B) + UE8M0 scales (16 B) + pad (16 B)
    uint64_t out_ptr;    // [num_heads, 512] float
    uint32_t num_heads;
    uint32_t num_keys;
    uint32_t head_dim;   // kHeadDim == 512
    uint32_t _pad;
};

struct W0ProbePrefillGemmArgs {
    uint64_t a_ptr;      // [m_dim, k_dim] bfloat (non-const NAX operand!)
    uint64_t b_ptr;      // [n_dim, k_dim] bfloat (row-major K contiguous, transpose_right=true)
    uint64_t c_ptr;      // [m_dim, n_dim] float
    uint32_t m_dim;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t _pad;
};

struct W0ProbeMoeArgs {
    uint64_t x_ptr;      // [m_rows, k_dim] bfloat
    uint64_t w_ptr;      // [experts_touched, n_dim, k_dim] bfloat
    uint64_t out_ptr;    // [experts_touched, m_rows, n_dim] float
    uint32_t m_rows;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t experts_touched;
};

struct W0ProbeEUniqArgs {
    uint64_t topk_ids_ptr;      // [m_slots] uint32_t expert ids
    uint64_t expert_counts_ptr; // [num_experts] uint32_t M_e,i counts
    uint64_t e_uniq_out_ptr;    // [1] uint32_t unique active expert count
    uint32_t m_slots;
    uint32_t num_experts;
    uint32_t _pad0;
    uint32_t _pad1;
};

// Decode 512 packed OCP MX FP4 E2M1 nibbles (256 B) + 16 UE8M0 group-32 scales into bfloat[512].
// ZERO raw-byte-to-bfloat cast: strictly uses v41_fp4_e2m1_to_f32() and v41_ue8m0_to_f32().
static inline void w0_decode_fp4_row_512_to_tg(
    const device uchar* row_288,
    threadgroup bfloat* dst_512,
    uint tid,
    uint num_threads)
{
    for (uint g = tid; g < 16u; g += num_threads) {
        const float sc = v41_ue8m0_to_f32(row_288[256u + g]);
        const uint byte_base = g * 16u;
        const uint d_base = g * 32u;
        #pragma clang loop unroll(full)
        for (uint bi = 0u; bi < 16u; ++bi) {
            const uchar pk = row_288[byte_base + bi];
            const float v0 = v41_fp4_e2m1_to_f32(pk & 0x0Fu) * sc;
            const float v1 = v41_fp4_e2m1_to_f32((pk >> 4u) & 0x0Fu) * sc;
            dst_512[d_base + bi * 2u]      = bfloat(v0);
            dst_512[d_base + bi * 2u + 1u] = bfloat(v1);
        }
    }
}

kernel void w0_up4_d2_v3_null_kernel(
    constant uint32_t& stamp [[buffer(0)]],
    device uint32_t* out [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        out[0] = stamp;
    }
}

// Cold-SLC flush kernel: streams >= 128 MiB disjoint buffer to eliminate warm-SLC bias between arms.
kernel void w0_up4_d2_v3_cold_slc_flush(
    constant W0ProbeFlushArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]],
    uint grid [[threads_per_grid]])
{
    device uint4* dst = reinterpret_cast<device uint4*>(a.dst_ptr);
    const uint4 val = uint4(a.seed ^ tid, a.seed + tid, ~tid, a.seed * 2654435761u + tid);
    for (uint i = tid; i < a.count_u4; i += grid) {
        dst[i] = val;
    }
}

// Real NAX-vs-NAX full Q*K + online softmax + P*V decode attention across ALL 512 dims (kHeadDim == 512).
// Each threadgroup processes 32 query heads x all num_keys in KV tiles of BT = 16.
// Decodes packed OCP MX FP4 E2M1 + UE8M0 scales (zero raw-byte-to-bfloat cast!) into tg_kv[16][512],
// computes scores S[32][16] via NAX matmul2d(Q, K^T), updates exact online softmax in FP32, and
// accumulates O[32][512] += P[32][16] * V[16][512] via NAX matmul2d across all 512 dims!
kernel void w0_up4_d2_v3_decode_attn_full_pv(
    constant W0ProbeDecodeAttnArgs& a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32;  // 32 query heads per TG
    constexpr int BN = 16;  // 16 keys per KV tile
    constexpr int BK = 64;  // K-slice for 512-dim Q*K
    constexpr int DV = 64;  // V-slice per pass across all 512 dims

    const uint h0 = tgid * uint(BM);
    if (h0 >= a.num_heads || a.head_dim != 512u) return;

    // 16 KB BF16 KV tile [16, 512] + small softmax state buffers (total ~19 KiB <= 32 KiB SRAM)
    threadgroup bfloat tg_kv[BN * 512];
    threadgroup bfloat tg_p[BM * BN];
    threadgroup float  tg_s[BM * BN];
    threadgroup float  tg_m[BM];
    threadgroup float  tg_l[BM];
    threadgroup float  tg_alpha[BM];

    if (tid < uint(BM)) {
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }

    device bfloat* Q_dev = reinterpret_cast<device bfloat*>(a.q_ptr);
    device const uchar* KV_dev = reinterpret_cast<device const uchar*>(a.kv_ptr);
    device float* O_dev = reinterpret_cast<device float*>(a.out_ptr);

    auto tQ  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Q_dev, dextents<int, 2>(512, int(a.num_heads)));
    auto tKV = tensor<threadgroup bfloat, extents<int, 512, BN>, tensor_inline>(tg_kv, extents<int, 512, BN>());
    auto tP  = tensor<threadgroup bfloat, extents<int, BN, BM>, tensor_inline>(tg_p, extents<int, BN, BM>());
    auto tS  = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_s, extents<int, BN, BM>());

    constexpr auto qk_desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> op_qk;
    using SQ0_t = decltype(tQ.template slice<BK, BM>(0, 0));
    using SK0_t = decltype(tKV.template slice<BK, BN>(0, 0));

    // P[BM, BN] * V[BN, DV] with V stored row-major [BN, 512] -> transpose_right=false
    constexpr auto pv_desc = matmul2d_descriptor(
        BM, DV, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> op_pv;
    using SV0_t = decltype(tKV.template slice<DV, BN>(0, 0));

    auto tO = tensor<device float, dextents<int, 2>, tensor_inline>(O_dev, dextents<int, 2>(512, int(a.num_heads)));

    // Keep 8 output slices [BM, 64] = full 512 dims in device O accumulator scaled each tile (exact online softmax).
    if (tid < uint(BM) * 512u) {
        // Zero output rows once before KV loop
        for (uint idx = tid; idx < uint(BM) * 512u; idx += 128u) {
            const uint hr = h0 + (idx >> 9u);
            const uint d  = idx & 511u;
            if (hr < a.num_heads) {
                O_dev[ulong(hr) * 512ul + ulong(d)] = 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = rsqrt(512.0f);
    const bool full_m = (h0 + uint(BM) <= a.num_heads);

    for (uint k0 = 0u; k0 < a.num_keys; k0 += uint(BN)) {
        const uint k_cnt = min(uint(BN), a.num_keys - k0);
        // Decode BN FP4 E2M1 + UE8M0 rows into tg_kv[BN][512]
        for (uint ki = 0u; ki < uint(BN); ++ki) {
            threadgroup bfloat* dst = tg_kv + ki * 512u;
            if (ki < k_cnt) {
                w0_decode_fp4_row_512_to_tg(KV_dev + ulong(k0 + ki) * ulong(kCompRowBytes), dst, tid, 128u);
            } else {
                for (uint d = tid; d < 512u; d += 128u) {
                    dst[d] = bfloat(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 1: NAX S = Q * K^T across all 512 dims (8 x BK=64)
        auto cS = op_qk.template get_destination_cooperative_tensor<SQ0_t, SK0_t, float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) cS[i] = 0.0f;
        for (int dk = 0; dk < 512; dk += BK) {
            auto sK = tKV.template slice<BK, BN>(dk, 0);
            if (full_m) {
                auto sQ = tQ.template slice<BK, BM>(dk, int(h0));
                op_qk.run(sQ, sK, cS);
            } else {
                auto sQ = tQ.slice(dk, int(h0));
                op_qk.run(sQ, sK, cS);
            }
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: Exact FP32 online softmax over BN keys (1 thread per head)
        if (tid < uint(BM)) {
            const uint hr = tid;
            float m_old = tg_m[hr];
            float m_new = m_old;
            for (uint ki = 0u; ki < k_cnt; ++ki) {
                const float sc = tg_s[hr * uint(BN) + ki] * scale;
                tg_s[hr * uint(BN) + ki] = sc;
                m_new = max(m_new, sc);
            }
            const float alpha = isfinite(m_old) ? metal::precise::exp(m_old - m_new) : 0.0f;
            float l_new = tg_l[hr] * alpha;
            for (uint ki = 0u; ki < uint(BN); ++ki) {
                const float p = (ki < k_cnt) ? metal::precise::exp(tg_s[hr * uint(BN) + ki] - m_new) : 0.0f;
                tg_p[hr * uint(BN) + ki] = bfloat(p);
                l_new += p;
            }
            tg_m[hr] = m_new;
            tg_l[hr] = l_new;
            tg_alpha[hr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Rescale running O[BM, 512] by alpha and accumulate NAX P * V across ALL 512 dims (8 x DV=64)
        for (uint idx = tid; idx < uint(BM) * 512u; idx += 128u) {
            const uint hr_l = idx >> 9u;
            const uint hr_g = h0 + hr_l;
            const uint d = idx & 511u;
            if (hr_g < a.num_heads) {
                O_dev[ulong(hr_g) * 512ul + ulong(d)] *= tg_alpha[hr_l];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (int dv = 0; dv < 512; dv += DV) {
            auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), SV0_t, float>();
            if (full_m) {
                cO.load(tO.template slice<DV, BM>(dv, int(h0)));
                auto sV = tKV.template slice<DV, BN>(dv, 0);
                op_pv.run(tP, sV, cO);
                cO.store(tO.template slice<DV, BM>(dv, int(h0)));
            } else {
                cO.load(tO.slice(dv, int(h0)));
                auto sV = tKV.template slice<DV, BN>(dv, 0);
                op_pv.run(tP, sV, cO);
                cO.store(tO.slice(dv, int(h0)));
            }
        }
        // Mandatory barrier BEFORE next tile overwrites tg_kv / tg_s / tg_p!
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    // Final exact 1 / l_run normalization across all 512 dims
    for (uint idx = tid; idx < uint(BM) * 512u; idx += 128u) {
        const uint hr_l = idx >> 9u;
        const uint hr_g = h0 + hr_l;
        const uint d = idx & 511u;
        if (hr_g < a.num_heads) {
            const float inv_l = (tg_l[hr_l] > 0.0f) ? (1.0f / tg_l[hr_l]) : 0.0f;
            O_dev[ulong(hr_g) * 512ul + ulong(d)] *= inv_l;
        }
    }
}

// Real NAX BF16 prefill dense GEMM arm (matches p4_dense_mxfp8_nax.metal: BM=64, BN=64, BK=32, SA0_t!).
kernel void w0_up4_d2_v3_prefill_gemm_nax(
    constant W0ProbePrefillGemmArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (m0 >= a.m_dim || n0 >= a.n_dim) return;
    const bool full_m = (m0 + uint(BM) <= a.m_dim);
    const bool full_n = (n0 + uint(BN) <= a.n_dim);

    threadgroup bfloat tg_b[BN * BK];
    device bfloat* A_dev = reinterpret_cast<device bfloat*>(a.a_ptr);
    device bfloat* B_dev = reinterpret_cast<device bfloat*>(a.b_ptr);
    device float*  C_dev = reinterpret_cast<device float*>(a.c_ptr);

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(a.k_dim), int(a.m_dim)));
    auto tB = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tg_b, extents<int, BK, BN>());
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C_dev, dextents<int, 2>(int(a.n_dim), int(a.m_dim)));

    // Unevaluated operand: ZERO runtime bounds check, ZERO OOB UB even when M < BM (RT2-D2-14).
    using SA0_t = decltype(tA.template slice<BK, BM>(0, 0));
    auto cT = op.template get_destination_cooperative_tensor<SA0_t, decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    for (uint k0 = 0u; k0 < a.k_dim; k0 += uint(BK)) {
        for (uint idx = tid; idx < uint(BN * BK); idx += 128u) {
            const uint r = idx / uint(BK);
            const uint c = idx % uint(BK);
            const uint gn = n0 + r;
            const uint gk = k0 + c;
            tg_b[idx] = (gn < a.n_dim && gk < a.k_dim) ? B_dev[ulong(gn) * ulong(a.k_dim) + gk] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full_m) {
            auto sA = tA.template slice<BK, BM>(int(k0), int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(int(k0), int(m0));
            op.run(sA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n) {
        cT.store(tC.template slice<BN, BM>(int(n0), int(m0)));
    } else {
        cT.store(tC.slice(int(n0), int(m0)));
    }
}

// Templated real NAX MoE P3 proxy (supports BM=16, BK=32/64 1-buf comparison for RT2-D2-15/17!).
template <int BM, int BN, int BK>
static inline void w0_run_moe_p3_nax_1buf(
    constant W0ProbeMoeArgs& a,
    uint2 tgid,
    uint tid,
    threadgroup bfloat* tg_b)
{
    const uint e = tgid.y;
    const uint n0 = tgid.x * uint(BN);
    if (e >= a.experts_touched || n0 >= a.n_dim) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    device bfloat* X_dev = reinterpret_cast<device bfloat*>(a.x_ptr);
    device bfloat* W_dev = reinterpret_cast<device bfloat*>(a.w_ptr)
                         + ulong(e) * ulong(a.n_dim) * ulong(a.k_dim);
    device float*  O_dev = reinterpret_cast<device float*>(a.out_ptr)
                         + ulong(e) * ulong(a.m_rows) * ulong(a.n_dim);

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_dev, dextents<int, 2>(int(a.k_dim), int(a.m_rows)));
    auto tB = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tg_b, extents<int, BK, BN>());
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(O_dev, dextents<int, 2>(int(a.n_dim), int(a.m_rows)));

    using SA0_t = decltype(tA.template slice<BK, BM>(0, 0));
    auto cT = op.template get_destination_cooperative_tensor<SA0_t, decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const bool full_m = (uint(BM) <= a.m_rows);
    const bool full_n = (n0 + uint(BN) <= a.n_dim);
    for (uint k0 = 0u; k0 < a.k_dim; k0 += uint(BK)) {
        for (uint idx = tid; idx < uint(BN * BK); idx += 128u) {
            const uint r = idx / uint(BK);
            const uint c = idx % uint(BK);
            const uint gn = n0 + r;
            const uint gk = k0 + c;
            tg_b[idx] = (gn < a.n_dim && gk < a.k_dim) ? W_dev[ulong(gn) * ulong(a.k_dim) + gk] : bfloat(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (full_m) {
            auto sA = tA.template slice<BK, BM>(int(k0), 0);
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(int(k0), 0);
            op.run(sA, tB, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n) {
        cT.store(tC.template slice<BN, BM>(int(n0), 0));
    } else {
        cT.store(tC.slice(int(n0), 0));
    }
}

kernel void w0_up4_d2_v3_moe_p3_bm16_bk32(
    constant W0ProbeMoeArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_b[64 * 32];
    w0_run_moe_p3_nax_1buf<16, 64, 32>(a, tgid, tid, tg_b);
}

kernel void w0_up4_d2_v3_moe_p3_bm16_bk64(
    constant W0ProbeMoeArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup bfloat tg_b[64 * 64];
    w0_run_moe_p3_nax_1buf<16, 64, 64>(a, tgid, tid, tg_b);
}

// MR4 (<=4-row) comparison kernel for RT2-D2-15/17 `MR4 vs BM16 BK=32/64 1-buf`.
kernel void w0_up4_d2_v3_moe_p3_mr4(
    constant W0ProbeMoeArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint e = tgid.y;
    const uint n = tgid.x * 128u + tid;
    if (e >= a.experts_touched || n >= a.n_dim) return;
    const uint mr = min(a.m_rows, 4u);
    device const bfloat* X = reinterpret_cast<device const bfloat*>(a.x_ptr);
    device const bfloat* W = reinterpret_cast<device const bfloat*>(a.w_ptr)
                           + (ulong(e) * ulong(a.n_dim) + ulong(n)) * ulong(a.k_dim);
    device float* O = reinterpret_cast<device float*>(a.out_ptr)
                    + ulong(e) * ulong(a.m_rows) * ulong(a.n_dim) + ulong(n);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < a.k_dim; ++k) {
        const float wv = float(W[k]);
        for (uint r = 0u; r < mr; ++r) {
            acc[r] = fma(float(X[ulong(r) * ulong(a.k_dim) + k]), wv, acc[r]);
        }
    }
    for (uint r = 0u; r < mr; ++r) {
        O[ulong(r) * ulong(a.n_dim)] = acc[r];
    }
}

// GPU E_uniq(M) & M_e,i histogram measurement kernel for RT2-D2-15/17.
kernel void w0_up4_d2_v3_e_uniq_hist(
    constant W0ProbeEUniqArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_cnt[384];
    for (uint i = tid; i < 384u; i += 256u) {
        atomic_store_explicit(&tg_cnt[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ne = min(a.num_experts, 384u);
    device const uint* topk = reinterpret_cast<device const uint*>(a.topk_ids_ptr);
    for (uint i = tid; i < a.m_slots; i += 256u) {
        const uint e = topk[i];
        if (e < ne) {
            atomic_fetch_add_explicit(&tg_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* out_cnt = reinterpret_cast<device uint*>(a.expert_counts_ptr);
    uint local_uniq = 0u;
    for (uint e = tid; e < ne; e += 256u) {
        const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
        out_cnt[e] = c;
        if (c > 0u) ++local_uniq;
    }
    const uint total_uniq = simd_sum(local_uniq);
    threadgroup uint tg_uniq_part[8];
    if ((tid & 31u) == 0u) {
        tg_uniq_part[tid >> 5u] = total_uniq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint s = 0u;
        for (uint w = 0u; w < 8u; ++w) s += tg_uniq_part[w];
        *reinterpret_cast<device uint*>(a.e_uniq_out_ptr) = s;
    }
}
