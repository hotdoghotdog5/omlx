// SPDX-License-Identifier: MIT
// Campaign UP-3 Pillar UP3-P10a & Track B UP3-TB5:
//   - UP3-P10a: Public pthread 18T_flat_strip SME2p1 BFMOPA (320/144 KiB L2-hot strip,
//     NEON vqtbl1q_u8 + 4x4 u32 transpose, ZERO private SPI, dedicated TU with NO global
//     -march=armv9.2-a!). Gated OFF at M=4K under UP3-P8 (GPU_P3_BW > 700 GB/s),
//     ON at M >= 8K or BF16 fallback.
//   - UP3-TB5 (--opt-in-sme2-smopa-splite, OFF by default): upgraded Hybrid
//     W1/W3 B2-SMOPA (K_acc=512 / full-K + dynamic alpha=6.0 outlier fallback) + W2 BFMOPA.

#pragma once

#include "../include/v41_metal41_abi.h"

#include <cstdint>

namespace v41::up3_p10 {

inline constexpr uint32_t kFlatStripThreads = 18u;
inline constexpr uint32_t kFlatStripB2Bf16Bytes = 320u * 1024u; // 320 KiB L2-hot W13 BF16 strip
inline constexpr uint32_t kFlatStripB2I8Bytes = 144u * 1024u;   // 144 KiB L2-hot W2 INT8/BF16 strip
inline constexpr double kUmaSuppressGpuBwGbs = 700.0;           // RT2-D4-04: suppress P3 CPU offload above 700 GB/s
inline constexpr float kTb5DynamicOutlierAlpha = 6.0f;          // Dettmers LLM.int8() dynamic alpha=6.0

struct B2Tile8320 {
    uint8_t sc[128];
    uint8_t nib[8192];
};
static_assert(sizeof(B2Tile8320) == kB2TileBytes, "B2Tile8320 must match canonical kB2TileBytes (8320 B)");

struct Tb5Config {
    bool opt_in_sme2_smopa_splite = false; // Strictly OFF by default!
    uint32_t k_acc = 512u;                 // 512 or full-K
    float outlier_alpha = kTb5DynamicOutlierAlpha;
};

struct FlatStripStats {
    uint32_t threads_used = 0u;
    uint32_t strips_dispatched = 0u;
    double elapsed_ms = 0.0;
    bool used_tb5_hybrid_smopa = false;
};

// Runtime UMA saturation gate (RT2-D4-04):
//   - OFF at M=4K under UP3-P8 (GPU_P3_BW = 749.5..840.3 GB/s > 700 GB/s).
//   - ON at M >= 8K (473.3 GB/s <= 700 GB/s) or BF16 fallback.
bool should_enable_sme2p1_p3_offload(
    uint32_t m_tokens,
    double gpu_p3_bw_gbs,
    bool is_bf16_fallback) noexcept;

// Pure-register NEON B2 -> BF16 (vqtbl1q_u8 + 4x4 u32 transpose) unpacker for SME2p1.
void unpack_b2_32x256_to_bf16_neon(
    const uint8_t* sc64,
    const uint8_t* nib4096,
    uint8_t exp_base,
    uint16_t* dst_bf16) noexcept;

// Pure-register NEON B2 -> INT8 (vqtbl4q_s8 + 4x4 u32 transpose) unpacker for UP3-TB5.
void unpack_b2_32x256_to_i8_neon(
    const uint8_t* sc64,
    const uint8_t* nib4096,
    int8_t* dst_i8) noexcept;

// Apple Clang 21-safe 4x-unrolled SME2p1 BFMOPA 32-row strip kernel (0 addvl/cntd/cntw/x18).
void sme2p1_bfmopa_strip_32(
    const uint16_t* a_pack,
    const uint16_t* b_strip,
    float* c_out,
    int64_t ldc,
    int64_t k_pairs,
    int64_t m_tiles) noexcept;

// Track B UP3-TB5: single-block SMOPA 32-row strip kernel with exact K_acc + remainder tail.
void sme2p1_smopa_strip_32(
    const int8_t* a_pack,
    const int8_t* b_strip,
    const float* sx_blocks,
    float* c_out,
    int64_t ldc,
    int64_t k_dim,
    int64_t k_acc,
    int64_t m_tiles) noexcept;

// Public pthread 18T_flat_strip dispatcher for B2->BF16 (Track A) experts.
FlatStripStats dispatch_18t_flat_strip_bfmopa(
    const B2Tile8320* w_tiles,
    uint32_t n_strips,
    uint32_t super_kt,
    uint8_t exp_base,
    const uint16_t* a_pack,
    float* c_out,
    int64_t ldc,
    int64_t m_tiles,
    bool is_w2_paired_64 = false) noexcept;

// Track B UP3-TB5 dispatcher: Hybrid W1/W3 B2-SMOPA (dynamic alpha=6.0 outlier fallback) + W2 BFMOPA.
// Refuses to execute and returns stats.used_tb5_hybrid_smopa=false unless cfg.opt_in_sme2_smopa_splite==true.
FlatStripStats dispatch_tb5_hybrid_splite(
    const Tb5Config& cfg,
    const float* x_f32,
    const B2Tile8320* w13_tiles,
    const B2Tile8320* w2_tiles,
    uint8_t exp_base_w13,
    uint8_t exp_base_w2,
    float* out_f32,
    uint32_t m_rows,
    uint32_t d_dim,
    uint32_t i_dim) noexcept;

} // namespace v41::up3_p10
