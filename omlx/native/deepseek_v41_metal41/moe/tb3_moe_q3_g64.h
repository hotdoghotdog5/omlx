// SPDX-License-Identifier: MIT
// Track B (TB-3) Strictly Opt-In MoE 3-Bit Affine g64 Codec (--opt-in-moe-q3-g64, OFF by default):
//   - 3.500000 b/wt exact: 64-weight group = 24 B (6 u32) 3-bit codes + 4 B (scale_bf16, bias_bf16) = 28 B
//   - Swizzled (BN=64, BK=128) tile = 512 B scales/biases (128 u32) + 3,072 B 3-bit codes (768 u32) = 3,584 B (896 u32)
//   - Exact 40-layer MoE footprint (384 experts, W13+W2):
//       W13: 384 * 72 * 40 * 3584 = 3,963,617,280 B / layer
//       W2:  384 * 80 * 18 * 3584 = 1,981,808,640 B / layer
//       40L: 40 * 5,945,425,920   = 237,817,036,800 B = 221.484375 GiB (221.4844 GiB exact!)
//     Exact RT1-D2-24 incremental deltas:
//       -47.4609 GiB vs raw mxfp4_g32 (268.9453 GiB)
//       -35.9917 GiB vs live 36B2+4C4 (257.4761 GiB)
//       -35.5987 GiB (-35.60 GiB) vs Track A 2c default (257.0831 GiB)
//       -34.1720 GiB vs Track A 36B1+4B2 (255.6564 GiB)
//       -34.0159 GiB vs Track A 40L B1 tight (255.5003 GiB)
//
// Dual-compiled by C++20 Host and Metal 4.1 (MTLLanguageVersion4_1).

#pragma once

#include "../include/v41_metal41_abi.h"

// ============================================================================
// 1. SHARED C++20 / MSL 4.1 CONSTANTS & DISPATCH STRUCTS
// ============================================================================
V41_CONSTEXPR uint32_t kTb3Q3G64GroupSize      = 64u;
V41_CONSTEXPR uint32_t kTb3Q3G64TileRows       = 64u;   // BN=64 (W13: 32 W1 + 32 W3; W2: 64 W2)
V41_CONSTEXPR uint32_t kTb3Q3G64TileCols       = 128u;  // BK=128 = 2 groups of 64
V41_CONSTEXPR uint32_t kTb3Q3G64SbU32s         = 128u;  // 64 rows * 2 groups * 1 u32 (lo16=scale, hi16=bias)
V41_CONSTEXPR uint32_t kTb3Q3G64CodeU32s       = 768u;  // 64 rows * 2 groups * 6 u32 (3-bit packed)
V41_CONSTEXPR uint32_t kTb3Q3G64TileU32s       = 896u;  // 128 + 768 = 896 u32
V41_CONSTEXPR uint32_t kTb3Q3G64TileBytes      = 3584u; // 896 * 4 B = 512 + 3072 = 3,584 B (exact 3.50 b/wt)
V41_CONSTEXPR uint64_t kTb3Q3G64W13LayerBytes  = uint64_t(kNumExperts) * kC4W13Nt * kC4W13Kt * kTb3Q3G64TileBytes;
V41_CONSTEXPR uint64_t kTb3Q3G64W2LayerBytes   = uint64_t(kNumExperts) * kC4W2_64Nt * kC4W2_64Kt * kTb3Q3G64TileBytes;
V41_CONSTEXPR uint64_t kTb3Q3G64Total40LBytes  = uint64_t(kNumLayers) * (kTb3Q3G64W13LayerBytes + kTb3Q3G64W2LayerBytes);

V41_STATIC_ASSERT(kTb3Q3G64SbU32s + kTb3Q3G64CodeU32s == kTb3Q3G64TileU32s, "q3_g64 tile u32 count mismatch");
V41_STATIC_ASSERT(kTb3Q3G64TileU32s * 4u == kTb3Q3G64TileBytes, "q3_g64 tile byte count mismatch");
V41_STATIC_ASSERT(kTb3Q3G64TileBytes == 3584u, "q3_g64 tile must be 3,584 B");
V41_STATIC_ASSERT(kTb3Q3G64W13LayerBytes == 3963617280ULL, "q3_g64 W13 layer bytes must be 3,963,617,280 B");
V41_STATIC_ASSERT(kTb3Q3G64W2LayerBytes == 1981808640ULL, "q3_g64 W2 layer bytes must be 1,981,808,640 B");
V41_STATIC_ASSERT(kTb3Q3G64Total40LBytes == 237817036800ULL, "q3_g64 40L total must be 237,817,036,800 B (221.484375 GiB)");

struct V41_ALIGNAS(64) P3Tb3Q3G64DispatchArgs {
    uint64_t x_ptr;        // device bfloat* [M_pad, K] (K=5120 for W13, K=2304 for W2)
    uint64_t w_tiles_ptr;  // const device uint* [E, Nt, Kt, 896]
    uint64_t out_ptr;      // device bfloat* (unpack: [E, N_rows, K]; W13: [M_pad, 2304]; W2: [M_pad, 5120])
    uint64_t rw_ptr;       // const device float* [M] routing weights (W13 SwiGLU) or 0
    uint32_t expert_id;    // expert index e in [0..num_experts)
    uint32_t num_experts;  // total experts E
    uint32_t M;            // active rows (1..64)
    uint32_t M_pad;        // padded rows (multiple of 16)
    uint32_t Nt;           // 72 for W13, 80 for W2
    uint32_t Kt;           // 40 for W13, 18 for W2
    uint32_t is_w2;        // 0 = W13 (2*2304 rows, fused SwiGLU), 1 = W2 (5120 rows)
    float    swiglu_limit; // 10.0f
    uint32_t _pad[16];
};
V41_STATIC_ASSERT(sizeof(P3Tb3Q3G64DispatchArgs) == 128, "P3Tb3Q3G64DispatchArgs must be 128 B");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3Tb3Q3G64DispatchArgs>, "P3Tb3Q3G64DispatchArgs standard-layout");

// Grouped counting-sort GPU-indirect dispatch args for full 40L opt-in q3_g64 routed MoE.
struct V41_ALIGNAS(64) P3Tb3Q3G64GroupedArgs {
    uint64_t x_sorted_ptr;       // device bfloat* [M_slots, 5120]
    uint64_t w13_tiles_ptr;      // const device uint* [E, 72, 40, 896]
    uint64_t w2_tiles_ptr;       // const device uint* [E, 80, 18, 896]
    uint64_t expert_counts_ptr;  // const device uint* [E]
    uint64_t expert_offsets_ptr; // const device uint* [E]
    uint64_t rw_sorted_ptr;      // const device float* [M_slots]
    uint64_t hq_ptr;             // device bfloat* [M_slots, 2304]
    uint64_t y_sorted_ptr;       // device bfloat* [M_slots, 5120]
    uint64_t tile_meta_ptr;      // device uint4* [max_tiles]: {expert_id, row_start, row_end, 0}
    uint64_t indirect_args_ptr;  // device uint* [2 * 3]: slot 0 = W13, slot 1 = W2
    uint32_t num_experts;        // E (384 target)
    uint32_t M_slots;            // B * topk
    uint32_t max_tiles;          // capacity of tile_meta_ptr (in uint4 entries)
    float    swiglu_limit;       // 10.0f
    uint32_t _pad[8];
};
V41_STATIC_ASSERT(sizeof(P3Tb3Q3G64GroupedArgs) == 128, "P3Tb3Q3G64GroupedArgs must be 128 B");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3Tb3Q3G64GroupedArgs>, "P3Tb3Q3G64GroupedArgs standard-layout");

// ============================================================================
// 2. HOST-ONLY C++20 PACKER / UNPACKER / REFERENCE MATMUL API
// ============================================================================
#ifndef __METAL_VERSION__

#include <cstddef>
#include <cstdint>
#include <vector>

namespace omlx::v41::moe {

inline uint64_t w13_q3_g64_packed_bytes(uint32_t num_experts) {
    return uint64_t(num_experts) * kC4W13Nt * kC4W13Kt * kTb3Q3G64TileBytes;
}

inline uint64_t w2_q3_g64_packed_bytes(uint32_t num_experts) {
    return uint64_t(num_experts) * kC4W2_64Nt * kC4W2_64Kt * kTb3Q3G64TileBytes;
}

inline uint64_t moe_q3_g64_total_40l_bytes() {
    return kTb3Q3G64Total40LBytes;
}

// Pack BF16 W1 [E, 2304, 5120] & W3 [E, 2304, 5120] into swizzled q3_g64 tiles [E, 72, 40, 896 u32].
void pack_w13_q3_g64_bf16(
    uint32_t num_experts,
    const uint16_t* w1_bf16,
    const uint16_t* w3_bf16,
    uint32_t* out_tiles);

// Pack BF16 W2 [E, 5120, 2304] into swizzled q3_g64 tiles [E, 80, 18, 896 u32].
void pack_w2_q3_g64_bf16(
    uint32_t num_experts,
    const uint16_t* w2_bf16,
    uint32_t* out_tiles);

// Direct OCP MXFP4 E2M1 + UE8M0 -> swizzled q3_g64 packers (0 full-layer BF16 expansion!).
void pack_w13_q3_g64_mxfp4(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint32_t num_threads = 16u);

void pack_w2_q3_g64_mxfp4(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint32_t num_threads = 16u);

// Pure-CPU mirror of p3_tb3_q3_g64_build_m16_tiles for unit tests & verification.
uint32_t cpu_ref_tb3_q3_g64_build_m16_tiles(
    const uint32_t* expert_counts,
    const uint32_t* expert_offsets,
    uint32_t num_experts,
    uint32_t max_tiles,
    uint32_t* out_tile_meta_u4);

// Unpack swizzled q3_g64 W13 tiles back to BF16 W1 [E, 2304, 5120] and W3 [E, 2304, 5120].
void unpack_w13_q3_g64_bf16(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint16_t* out_w1_bf16,
    uint16_t* out_w3_bf16);

// Unpack swizzled q3_g64 W2 tiles back to BF16 W2 [E, 5120, 2304].
void unpack_w2_q3_g64_bf16(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint16_t* out_w2_bf16);

// CPU FP64/FP32 reference matmuls matching p3_tb3_q3_g64_nax_w13 and p3_tb3_q3_g64_nax_w2.
void cpu_ref_q3_g64_w13_swiglu(
    const uint32_t* w13_tiles,
    uint32_t expert_id,
    const uint16_t* x_bf16,
    const float* rw,
    uint32_t M,
    float swiglu_limit,
    uint16_t* out_hq_bf16);

void cpu_ref_q3_g64_w2(
    const uint32_t* w2_tiles,
    uint32_t expert_id,
    const uint16_t* hq_bf16,
    uint32_t M,
    uint16_t* out_y_bf16);

} // namespace omlx::v41::moe

#endif // !__METAL_VERSION__
