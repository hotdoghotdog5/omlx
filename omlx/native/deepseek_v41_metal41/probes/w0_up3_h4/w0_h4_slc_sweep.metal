// SPDX-License-Identifier: MIT
// Campaign UP-3 RT2-D4 (w05) — Rebuilt W0-UP3-H4 Metal 4.0/4.1 Shader Blueprint
// File: w0_h4_slc_sweep.metal
//
// Fixes RT1-D4 / w04 slc_read_sweep DCE vulnerability:
//   Stage 1 gated `sink[tid]` on `if (tid < 256u)`, leaving 639/640 TGs (99.84%) dead
//   to backend AGX LLVM DCE (even though AIR FE -O2 retained the load loop %22).
//   Here, ALL 256 threads per TG flow through simd_sum() -> threadgroup reduction ->
//   TG-leader sink[tgid], making every thread and every TG architecturally live.

#include <metal_stdlib>
using namespace metal;

kernel void stamp_lines(
    device uint64_t* buf [[buffer(0)]],
    constant uint64_t& gen [[buffer(1)]],
    constant uint32_t& n_lines [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid >= n_lines) return;
    // Full 64 B cache line = 8 x uint64_t (all 8 words verified by P2 CPU oracle)
    const uint64_t base = uint64_t(tid) * 8ULL;
    const uint64_t tag = (gen << 32) ^ uint64_t(tid) ^ 0xA5A55A5AF00D1234ULL;
    for (uint i = 0u; i < 8u; ++i) {
        buf[base + i] = tag + uint64_t(i);
    }
}

// Per-TG reduction guarantees ZERO backend AGX DCE across all (grid_tgs * 256) threads!
kernel void slc_read_sweep(
    const device float4* buf [[buffer(0)]],
    device float* sink [[buffer(1)]],
    constant uint32_t& n_vec4 [[buffer(2)]],
    constant uint32_t& passes [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_sums[8]; // 256 threads / 32 lanes = 8 SIMD groups

    float4 acc = float4(0.0f);
    for (uint p = 0u; p < passes; ++p) {
        for (uint i = tid; i < n_vec4; i += gsz) {
            acc += buf[i];
        }
    }
    const float local_sum = acc.x + acc.y + acc.z + acc.w;
    const float sg_sum = simd_sum(local_sum);
    if (simd_lane == 0u && simd_id < 8u) {
        tg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            total += tg_sums[s];
        }
        sink[tgid] = total;
    }
}

// Configurable DRAM-BW + FMA kernel for P3_UMA_DROOP_MATRIX (35% P3-like vs 85% P8-like BW)
// Also uses full per-TG SIMD + shared-memory reduction (zero DCE!).
kernel void uma_p3_bw_kernel(
    const device float4* buf [[buffer(0)]],
    device float* sink [[buffer(1)]],
    constant uint32_t& n_vec4 [[buffer(2)]],
    constant uint32_t& passes [[buffer(3)]],
    constant uint32_t& fma_iters [[buffer(4)]],
    uint tid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_sums[8];

    float4 acc = float4(0.0f);
    const float4 c_mul = float4(1.00012207f, 0.99987793f, 1.00006104f, 0.99993896f);
    const float4 c_add = float4(1e-5f, -1e-5f, 2e-5f, -2e-5f);
    for (uint p = 0u; p < passes; ++p) {
        for (uint i = tid; i < n_vec4; i += gsz) {
            float4 v = buf[i];
            for (uint k = 0u; k < fma_iters; ++k) {
                v = fma(v, c_mul, c_add);
            }
            acc += v;
        }
    }
    const float local_sum = acc.x + acc.y + acc.z + acc.w;
    const float sg_sum = simd_sum(local_sum);
    if (simd_lane == 0u && simd_id < 8u) {
        tg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            total += tg_sums[s];
        }
        sink[tgid] = total;
    }
}
