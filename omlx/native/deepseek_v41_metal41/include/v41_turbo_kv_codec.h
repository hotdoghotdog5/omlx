// SPDX-License-Identifier: MIT
// Track B Pillar TB-2: Strictly Opt-In Rotated-Domain TurboQuant KV/Indexer Codec ABI & Kernels
// Default OFF (kKvCodecNativeFp4 = 0u, kIdxCodecNativeFp4 = 0u): ZERO impact on Track A!
// Target: Apple M5 Ultra (Mac17,15), C++20 (-Wall -Wextra -Werror) AND Metal 4.1 (-std=metal4.1 -fmetal-math-mode=safe)
//
// Locked v3 Binding Spec (PILLARS_LOCKED_20261225T060230Z_deepseek-v41-1214-next-pillars_v3.md, TB-2 / RT1-D3-23 / RT1-D3-26):
//   - Opt-in KV codecs: none (0), turbo_lloyd_3bit (1, 194 B/row SoA-128), turbo_lloyd_2bit_unbiased (2, 130 B/row SoA-128)
//   - Opt-in Idx codec: native FP4 (0, 68 B/row AoS), idx_turbo_lloyd_2bit (1, 34 B/row SoA-128, Lyapunov gated)
//   - Rotated-Domain Attention defeating 1.118 ms FWHT-512 wall 4.00x-7.88x:
//       (B1) Default Q+O Split-Softmax (0.279 ms, 0 extra KLD, unmodified win_ring & wo_a)
//       (B2) Optional wo_a-absorbed + rotated win_ring (0.142 ms + exact block-7 H_8 x H_64 conj-RoPE)
//     STRICTLY BANS NAX H_16 x H_32 (1.375x slower than scalar) and ZKC-C C2 (+2.78..2.94 ms DRAM)!
//   - SoA-128 page layout: 24,832 B (TQ3), 16,640 B (TQ2), 4,352 B (Idx TQ2) -- all == 0 mod 256, data rows == 0 mod 16!
//   - Capacity scaling when opt-in active: kMaxRefPagesUpfrontTurbo = 1,441,792 (11 x 131,072 >= 1.37M, >= 60 x 1Mi)
//     and full 8-slab idx_page_slab_ptrs[4] + idx_page_slab_ptrs_hi[4] support!

#pragma once

#ifndef V41_ABI_PREINCLUDED
#include "v41_metal41_abi.h"
#endif

// ============================================================================
// 1. OPT-IN CODEC & ROTATED-DOMAIN ENUMS + SoA-128 / CAPACITY CONSTANTS
// ============================================================================
enum V41KvCodecMode : uint8_t {
    kKvCodecNativeFp4              = 0u, // Default Track A: 288 B/row AoS (100% untouched!)
    kKvCodecTurboLloyd3Bit         = 1u, // Opt-in TB-2: RHT-512 + Beta(512) Lloyd-Max 3-bit + FP16 norm (SoA-128)
    kKvCodecTurboLloyd2BitUnbiased = 2u, // Opt-in TB-2: RHT-512 + Beta(512) Lloyd-Max 2-bit unbiased + FP16 norm (SoA-128)
};

enum V41KvRotAttnMode : uint8_t {
    kKvRotAttnB1SplitSoftmax = 0u, // Default TB-2: Q+O Split-Softmax (0 extra KLD, win_ring & wo_a untouched)
    kKvRotAttnB2WoaAbsorbed  = 1u, // Opt-in TB-2 B2: wo_a-absorbed + rotated win_ring (+ exact block-7 conj-RoPE)
};

enum V41IdxCodecMode : uint8_t {
    kIdxCodecNativeFp4       = 0u, // Default Track A: 68 B/row AoS (100% untouched!)
    kIdxCodecTurboLloyd2Bit  = 1u, // Opt-in --opt-in-idx-turbo2: RHT-128 + Beta(128) Lloyd-Max 2-bit (SoA-128)
};

// Deterministic Fast-TurboQuant Rademacher sign seed (matches sparse_kv_experiments.py DEFAULT_RHT_SEED)
V41_CONSTEXPR uint32_t kTurboDefaultRhtSeed       = 20261222u;

// Exact SoA-128 page layout constants (data rows 16B-aligned, pages 256B-aligned!)
V41_CONSTEXPR uint32_t kKvTurbo3DataRowBytes      = 192u;    // 512 * 3 / 8 = 192 B (48 x uint32, 0 mod 16)
V41_CONSTEXPR uint32_t kKvTurbo3NormBytes         = 2u;      // 1 x FP16 row L2 norm
V41_CONSTEXPR uint32_t kKvTurbo3RowBytes          = 194u;    // 192 + 2 = 194 B/row (3.03125 bpe)
V41_CONSTEXPR uint32_t kKvTurbo3SoaPageDataBytes  = kPageRows * kKvTurbo3DataRowBytes; // 24,576 B (0 mod 256)
V41_CONSTEXPR uint32_t kKvTurbo3SoaPageNormBytes  = kPageRows * kKvTurbo3NormBytes;    //    256 B (0 mod 256)
V41_CONSTEXPR uint32_t kKvTurbo3SoaPageBytes      = kKvTurbo3SoaPageDataBytes + kKvTurbo3SoaPageNormBytes; // 24,832 B

V41_CONSTEXPR uint32_t kKvTurbo2DataRowBytes      = 128u;    // 512 * 2 / 8 = 128 B (32 x uint32, 0 mod 16)
V41_CONSTEXPR uint32_t kKvTurbo2NormBytes         = 2u;      // 1 x FP16 row L2 norm
V41_CONSTEXPR uint32_t kKvTurbo2RowBytes          = 130u;    // 128 + 2 = 130 B/row (2.03125 bpe)
V41_CONSTEXPR uint32_t kKvTurbo2SoaPageDataBytes  = kPageRows * kKvTurbo2DataRowBytes; // 16,384 B (0 mod 256)
V41_CONSTEXPR uint32_t kKvTurbo2SoaPageNormBytes  = kPageRows * kKvTurbo2NormBytes;    //    256 B (0 mod 256)
V41_CONSTEXPR uint32_t kKvTurbo2SoaPageBytes      = kKvTurbo2SoaPageDataBytes + kKvTurbo2SoaPageNormBytes; // 16,640 B

V41_CONSTEXPR uint32_t kIdxTurbo2DataRowBytes     = 32u;     // 128 * 2 / 8 = 32 B (8 x uint32, 0 mod 16)
V41_CONSTEXPR uint32_t kIdxTurbo2NormBytes        = 2u;      // 1 x FP16 row L2 norm
V41_CONSTEXPR uint32_t kIdxTurbo2RowBytes         = 34u;     // 32 + 2 = 34 B/row (2.125 bpe)
V41_CONSTEXPR uint32_t kIdxTurbo2SoaPageDataBytes = kPageRows * kIdxTurbo2DataRowBytes; // 4,096 B (0 mod 256)
V41_CONSTEXPR uint32_t kIdxTurbo2SoaPageNormBytes = kPageRows * kIdxTurbo2NormBytes;    //   256 B (0 mod 256)
V41_CONSTEXPR uint32_t kIdxTurbo2SoaPageBytes     = kIdxTurbo2SoaPageDataBytes + kIdxTurbo2SoaPageNormBytes; // 4,352 B

// Capacity scaling when TB-2 opt-in KV codec is active (> 28 x 1Mi -> 38..60 x 1Mi):
//   60 x 1Mi = 60 * 20,480 = 1,228,800 paired pages; at 90% watermark needs >= 1,365,334 (~1.37M) pages.
//   11 x 131,072 = 1,441,792 pages (11 <= 16 KV slabs; 6 <= 8 Idx slabs via idx_page_slab_ptrs[4] + hi[4]!).
V41_CONSTEXPR uint32_t kMaxKvSlabsTurbo           = 11u;
V41_CONSTEXPR uint32_t kMaxIdxSlabsTotal          = 8u;      // lo[4] + hi[4]
V41_CONSTEXPR uint32_t kMaxRefPagesUpfrontTurbo   = kMaxKvSlabsTurbo * (1u << kDefaultKvSlabShift); // 1,441,792u

// Unconditional dual-compiler (C++20 + MSL 4.1) SoA-128 & capacity static_asserts
V41_STATIC_ASSERT(kKvTurbo3DataRowBytes % 16u == 0u && kKvTurbo3SoaPageBytes == 24832u && (kKvTurbo3SoaPageBytes % 256u) == 0u,
                  "TB-2 kv_turbo3 SoA-128 page must be 24,832 B (0 mod 256) with 16B-aligned data rows");
V41_STATIC_ASSERT(kKvTurbo2DataRowBytes % 16u == 0u && kKvTurbo2SoaPageBytes == 16640u && (kKvTurbo2SoaPageBytes % 256u) == 0u,
                  "TB-2 kv_turbo2 SoA-128 page must be 16,640 B (0 mod 256) with 16B-aligned data rows");
V41_STATIC_ASSERT(kIdxTurbo2DataRowBytes % 16u == 0u && kIdxTurbo2SoaPageBytes == 4352u && (kIdxTurbo2SoaPageBytes % 256u) == 0u,
                  "TB-2 idx_turbo2 SoA-128 page must be 4,352 B (0 mod 256) with 16B-aligned data rows");
V41_STATIC_ASSERT(kMaxRefPagesUpfrontTurbo == 1441792u && kMaxRefPagesUpfrontTurbo >= 1370000u,
                  "TB-2 kMaxRefPagesUpfrontTurbo must be 11 * 131,072 = 1,441,792 (>= 1.37M)");
V41_STATIC_ASSERT(kMaxKvSlabsTurbo <= 16u, "TB-2 KV slabs must fit kv_page_slab_ptrs[16]");
V41_STATIC_ASSERT(6u * (1u << kDefaultIdxSlabShift) >= kMaxRefPagesUpfrontTurbo && 6u <= kMaxIdxSlabsTotal,
                  "TB-2 6 Idx slabs at shift=18 must cover 1,441,792 pages via lo[4]+hi[4]");
V41_STATIC_ASSERT(uint64_t(1u << kDefaultKvSlabShift) * kKvTurbo3SoaPageBytes <= kMaxSetBytes,
                  "Single TB-2 TQ3 KV slab must fit <= 23 GiB");
V41_STATIC_ASSERT(uint64_t(1u << kDefaultKvSlabShift) * kKvTurbo2SoaPageBytes <= kMaxSetBytes,
                  "Single TB-2 TQ2 KV slab must fit <= 23 GiB");

// ============================================================================
// 2. DUAL-COMPILER SoA-128 LAYOUT & CAPACITY HELPERS
// ============================================================================
inline uint32_t v41_kv_row_bytes_for_codec(uint8_t codec) {
    if (codec == kKvCodecTurboLloyd3Bit) return kKvTurbo3RowBytes;
    if (codec == kKvCodecTurboLloyd2BitUnbiased) return kKvTurbo2RowBytes;
    return kCompRowBytes;
}

inline uint32_t v41_kv_data_row_bytes_for_codec(uint8_t codec) {
    if (codec == kKvCodecTurboLloyd3Bit) return kKvTurbo3DataRowBytes;
    if (codec == kKvCodecTurboLloyd2BitUnbiased) return kKvTurbo2DataRowBytes;
    return kCompRowBytes;
}

inline uint32_t v41_kv_page_bytes_for_codec(uint8_t codec) {
    if (codec == kKvCodecTurboLloyd3Bit) return kKvTurbo3SoaPageBytes;
    if (codec == kKvCodecTurboLloyd2BitUnbiased) return kKvTurbo2SoaPageBytes;
    return kPageRows * kCompRowBytes;
}

inline uint32_t v41_idx_row_bytes_for_codec(uint8_t idx_codec) {
    return (idx_codec == kIdxCodecTurboLloyd2Bit) ? kIdxTurbo2RowBytes : kIdxRowBytes;
}

inline uint32_t v41_idx_data_row_bytes_for_codec(uint8_t idx_codec) {
    return (idx_codec == kIdxCodecTurboLloyd2Bit) ? kIdxTurbo2DataRowBytes : kIdxRowBytes;
}

inline uint32_t v41_idx_page_bytes_for_codec(uint8_t idx_codec) {
    return (idx_codec == kIdxCodecTurboLloyd2Bit) ? kIdxTurbo2SoaPageBytes : (kPageRows * kIdxRowBytes);
}

inline uint32_t v41_max_ref_pages_for_codec(uint8_t codec) {
    return (codec == kKvCodecNativeFp4) ? kMaxRefPagesUpfront : kMaxRefPagesUpfrontTurbo;
}

inline uint32_t v41_max_kv_slabs_for_codec(uint8_t codec) {
    return (codec == kKvCodecNativeFp4) ? 5u : kMaxKvSlabsTurbo;
}

// Shared Set 20 / Set 21 dynamic byte-packer (mlx#4211: every residency set strictly <= 23 GiB).
// Keeps Track A native FP4 (<= 5 slabs @ 4.5 GiB) identical to Set 20 = 0..2, Set 21 = 3..4;
// packs TB-2 SoA-128 TQ3 (3.03125 GiB: 7+4) and TQ2 (2.03125 GiB: 11+0) cleanly <= kMaxSetBytes!
inline uint32_t v41_kv_group0_slab_count(uint32_t total_slabs, uint64_t slab_bytes) {
    if (total_slabs == 0u) return 0u;
    if (total_slabs <= 5u && slab_bytes >= (4ULL << 30)) {
        return (total_slabs < 3u) ? total_slabs : 3u;
    }
    if (slab_bytes == 0ULL || slab_bytes > kMaxSetBytes) return 1u;
    uint32_t fit = uint32_t(kMaxSetBytes / slab_bytes);
    if (fit == 0u) fit = 1u;
    return (fit < total_slabs) ? fit : total_slabs;
}

inline uint64_t v41_soa128_data_offset(uint32_t pg_in_slab, uint32_t row_in_page, uint32_t data_row_bytes) {
    const uint64_t page_bytes = uint64_t(kPageRows) * uint64_t(data_row_bytes + 2u);
    return uint64_t(pg_in_slab) * page_bytes + uint64_t(row_in_page) * uint64_t(data_row_bytes);
}

inline uint64_t v41_soa128_norm_offset(uint32_t pg_in_slab, uint32_t row_in_page, uint32_t data_row_bytes) {
    const uint64_t page_bytes = uint64_t(kPageRows) * uint64_t(data_row_bytes + 2u);
    const uint64_t norm_base  = uint64_t(kPageRows) * uint64_t(data_row_bytes);
    return uint64_t(pg_in_slab) * page_bytes + norm_base + uint64_t(row_in_page) * 2ULL;
}

// ============================================================================
// 3. EXACT BETA(512) & BETA(128) LLOYD-MAX CODEBOOKS + DETERMINISTIC RHT MASKS
//    Computed in float64 from shifted symmetric Beta((d-1)/2, (d-1)/2) law
//    (exact match to sparse_kv_experiments.py compute_lloyd_max_codebook & rht_signs_np).
// ============================================================================
V41_CONSTEXPR float kTurboInvSqrt512 = 0.04419417382415922f; // 1.0f / sqrt(512.0f)
V41_CONSTEXPR float kTurboInvSqrt128 = 0.08838834764831845f; // 1.0f / sqrt(128.0f)

// Beta(512) 3-bit Lloyd-Max (mse = 0.0344016731735722)
V41_CONSTEXPR float kTurbo3Thresh512[7] = {
    -1.744436915f, -1.048706417f, -0.500131648f, 0.000000000f,
     0.500131648f,  1.048706417f,  1.744436915f
};
// Pre-scaled by 1/sqrt(512) so rotated-domain dequant is literally 1 LUT lookup * norm_fp16!
V41_CONSTEXPR float kTurbo3Lut512[8] = {
    -0.094875930f, -0.059311966f, -0.033381461f, -0.010824349f,
     0.010824349f,  0.033381461f,  0.059311966f,  0.094875930f
};

// Beta(512) 2-bit Lloyd-Max Unbiased (mse = 0.1171107150986751, 1/(1-mse) = 1.1326448481156546)
V41_CONSTEXPR float kTurbo2Thresh512[3] = {
    -0.980904956f, 0.000000000f, 0.980904956f
};
// Pre-scaled by 1 / (sqrt(512) * (1 - mse)) for exact zero-overhead unbiased inner products!
V41_CONSTEXPR float kTurbo2UnbLut512[4] = {
    -0.075540511f, -0.022660441f, 0.022660441f, 0.075540511f
};

// Beta(128) 2-bit Lloyd-Max for --opt-in-idx-turbo2 (mse = 0.1160000704916325)
V41_CONSTEXPR float kTurbo2Thresh128[3] = {
    -0.978823114f, 0.000000000f, 0.978823114f
};
V41_CONSTEXPR float kTurbo2Lut128[4] = {
    -0.133041520f, -0.039991595f, 0.039991595f, 0.133041520f
};
V41_CONSTEXPR float kTurbo2UnbLut128[4] = {
    -0.150499469f, -0.045239365f, 0.045239365f, 0.150499469f
};

// Deterministic Rademacher sign bitmasks (bit i == 1 => s[i] == -1.0f, else +1.0f) for DEFAULT_RHT_SEED=20261222
V41_CONSTEXPR uint32_t kTurboRhtNegMask512[16] = {
    0x7337FEF5u, 0xC7C2029Cu, 0x524BFDB5u, 0x804627C1u,
    0xAB7CF2DBu, 0x7ACFD04Cu, 0x9E3BAA1Bu, 0x05491AB3u,
    0x8C800B2Au, 0x5AB442FFu, 0x372EA47Cu, 0x58F86740u,
    0x63EB2C23u, 0x7508BC22u, 0x9AA4C14Bu, 0x4C53DE84u
};

V41_CONSTEXPR uint32_t kTurboRhtNegMask128[4] = {
    0x1CD0410Bu, 0xEDAC9FF9u, 0x340125DBu, 0x77F58101u
};

// ============================================================================
// 4. SHARED C++20 / MSL 4.1 KERNEL ARGUMENT STRUCTS FOR TB-2 OPT-IN KERNELS
// ============================================================================
struct V41_ALIGNAS(64) V41TurboKvPackArgs {
    uint64_t in_ptr;          // [C, 512] fp32 or bf16
    uint64_t src_row_idx_ptr; // optional [C] uint32 indirection (0 -> identity)
    uint64_t norm_w_ptr;      // [512] bfloat comp_norm_w
    uint64_t cos_ptr;         // V41InlineRopeParams* or cos table
    uint64_t sin_ptr;         // 0 for inline YaRN
    uint64_t pos_ptr;         // [C] int32 positions
    uint64_t latent_ptr;      // [C, 512] bfloat pre-RoPE normalized latent output (for idx_wk)
    uint64_t out_data_ptr;    // [C, data_row_bytes] uint8 (192 B TQ3 or 128 B TQ2)
    uint64_t out_norm_ptr;    // [C] uint16 (FP16 row L2 norms)
    uint32_t C;
    uint32_t flags;           // bit0=in_fp32, bit1=inline_yarn, bit2=skip_norm_rope (raw bf16 input)
    uint32_t codec_mode;      // 1=kKvCodecTurboLloyd3Bit, 2=kKvCodecTurboLloyd2BitUnbiased
    float    norm_eps;
};
V41_STATIC_ASSERT(sizeof(V41TurboKvPackArgs) == 128, "V41TurboKvPackArgs must be 128 B");

struct V41_ALIGNAS(128) V41TurboAppendSoaArgs {
    uint64_t data_in_ptr;     // [C, data_row_bytes] uint8
    uint64_t norm_in_ptr;     // [C] uint16 (FP16 norms)
    uint64_t slabs[16];       // KV slabs (up to 16) or Idx slabs (up to 8: lo[4]+hi[4])
    uint64_t page_table_ptr;  // [4, 256, 16384] int32
    uint64_t dest_slot_ptr;   // [C] uint16
    uint64_t dest_cidx_ptr;   // [C] uint32
    uint32_t C;
    uint32_t kv_src_idx;
    uint32_t data_row_bytes;  // 192 (TQ3), 128 (TQ2), or 32 (Idx TQ2)
    uint32_t max_slabs;       // 16 (KV) or 8 (Idx lo[4]+hi[4])
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t max_batch;       // 0 -> kMaxBatch (256)
};
V41_STATIC_ASSERT(sizeof(V41TurboAppendSoaArgs) == 256, "V41TurboAppendSoaArgs must be 256 B");

struct V41_ALIGNAS(64) V41TurboRht512Args {
    uint64_t in_ptr;          // [num_vecs, 512] bfloat
    uint64_t out_ptr;         // [num_vecs, 512] bfloat (can alias in_ptr)
    uint32_t num_vecs;
    uint32_t inverse;         // 0 = forward R = H*D/sqrt(512), 1 = inverse R^T = D*H/sqrt(512)
    uint32_t _pad[10];
};
V41_STATIC_ASSERT(sizeof(V41TurboRht512Args) == 64, "V41TurboRht512Args must be 64 B");

struct V41_ALIGNAS(64) V41TurboIdxPackArgs {
    uint64_t k_in_ptr;        // [C, 128] bfloat
    uint64_t k_nw_ptr;        // [128] bfloat
    uint64_t cos_ptr;         // V41InlineRopeParams* or cos table
    uint64_t sin_ptr;         // 0 for inline YaRN
    uint64_t pos_ptr;         // [C] int32
    uint64_t out_data_ptr;    // [C, 32] uint8 (2-bit packed)
    uint64_t out_norm_ptr;    // [C] uint16 (FP16 row L2 norms)
    uint32_t C;
    uint32_t flags;           // bit0=skip_norm_rope
    float    norm_eps;
    uint32_t _pad;
};
V41_STATIC_ASSERT(sizeof(V41TurboIdxPackArgs) == 128, "V41TurboIdxPackArgs must be 128 B");

struct V41_ALIGNAS(128) V41TurboDecodeAttnArgs {
    uint64_t Q_ptr;           // [B, 64, 512] bfloat (unrotated, ROPE_Q = 0)
    uint64_t win_ring_ptr;    // [40, 256, 128, 528] uint8 (unrotated in B1; rotated in B2!)
    uint64_t kv_slabs[16];    // SoA-128 KV slabs [N_slab_pages, page_bytes]
    uint64_t page_table_ptr;  // [4, 256, 16384] int32
    uint64_t topk_idx_ptr;    // [B, 512] int32
    uint64_t slot_pos_ptr;    // [256] int32
    uint64_t active_slots_ptr;// [B] uint16 (0 -> identity)
    uint64_t attn_sink_ptr;   // [64] float
    uint64_t rope_cos_ptr;    // V41InlineRopeParams* or [B, 32] float
    uint64_t rope_sin_ptr;    // 0 for inline YaRN
    uint64_t out_bf_ptr;      // [B, 64, 512] bfloat (unrotated in B1; rotated in B2!)
    uint32_t B;
    uint32_t layer_idx;
    uint32_t kv_src_idx;
    uint32_t ratio;
    uint32_t do_epilogue;     // 1 = conj-RoPE(448..511) + group-32 E4M3FN act_quant
    uint32_t kv_slab_shift;
    uint32_t kv_slab_mask;
    uint32_t n_kv_pages_cap;
    uint32_t rope_mode;       // 1 = kRopeModeInlineYarn
    uint32_t force_yarn_rope;
    uint32_t kv_codec_mode;   // 1 = TQ3, 2 = TQ2 unbiased
    uint32_t kv_rot_mode;     // 0 = B1 Q+O Split-Softmax, 1 = B2 wo_a-absorbed + rotated win_ring
    uint32_t max_batch;       // 0 -> kMaxBatch (256)
    uint32_t _pad_td[27];
};
V41_STATIC_ASSERT(sizeof(V41TurboDecodeAttnArgs) == 384, "V41TurboDecodeAttnArgs must be 384 B (3x128 B)");

struct V41_ALIGNAS(128) V41TurboIdxScoreArgs {
    uint64_t q_ptr;           // [B, 32, 128] bfloat (unrotated; rotated in-kernel via 1-SG RHT-128!)
    uint64_t w_ptr;           // [B, 32] float head weights
    uint64_t idx_slabs[8];    // SoA-128 Idx slabs (lo[0..3] + hi[0..3]!)
    uint64_t page_table_ptr;  // [4, 256, 16384] int32
    uint64_t active_slots_ptr;// [B] uint16 (0 -> identity)
    uint64_t out_scores_u16;  // [B, P_stride] uint16 bf16_ordered_exact
    uint64_t vis_per_req_ptr; // optional [B] int32 per-query visible key count (0 -> P)
    uint64_t bmax_u16_ptr;    // optional [B, (P_stride+7)>>3] uint16 (used by build_hist_bmax)
    uint64_t split_hist_ptr;  // [B, 1, 256] uint32 (used by build_hist_bmax)
    uint64_t split_bhist_ptr; // optional [B, 1, 256] uint32 (used by build_hist_bmax)
    uint64_t block_idx_ptr;   // optional [B, n_blks] int32 (used by postcand_soa128)
    uint32_t B;
    uint32_t P;
    uint32_t kv_src_idx;
    uint32_t idx_slab_shift;
    uint32_t idx_slab_mask;
    uint32_t n_idx_pages_cap;
    uint32_t paged;           // 1 = paged SoA-128, 0 = contiguous SoA-128 in idx_slabs[0]
    uint32_t unbiased;        // 0 = kTurbo2Lut128, 1 = kTurbo2UnbLut128
    uint32_t P_stride;        // row stride of out_scores_u16 (0 -> P)
    uint32_t force_latest;    // 1 on L20 (forces latest visible 8-key block to 0xFF80)
    uint32_t do_blocks;       // 1 on L20 (compute bmax_u16 + split_bhist)
    uint32_t n_blks;          // candidate block count per row for postcand_soa128 (2048)
    uint32_t max_batch;       // 0 -> kMaxBatch (256)
    uint32_t _pad_ti[15];
};
V41_STATIC_ASSERT(sizeof(V41TurboIdxScoreArgs) == 256, "V41TurboIdxScoreArgs must be 256 B (2x128 B)");

struct V41_ALIGNAS(64) V41TurboB2RopeAqArgs {
    uint64_t in_out_ptr;      // [num_tokens, 64, 512] (layout_hl=0) OR [64, num_tokens, 512] input (layout_hl=1)
    uint64_t out_ptr;         // 0 -> alias in_out_ptr (requires layout_hl == 0); else [num_tokens, 64, 512] bfloat output
    uint64_t pos_ptr;         // [num_tokens] int32 positions
    uint64_t rope_cos_ptr;    // V41InlineRopeParams*
    uint32_t num_tokens;
    uint32_t use_10k_rope;    // 0 for ratio>0 (160K/40K YaRN), 1 for 10K
    uint32_t layout_hl;       // 0 = [L, H, 512] in, 1 = [H, L, 512] in (matches P6 V3_SHORT FUSE_EPI=0!)
    uint32_t _pad_br[5];
};
V41_STATIC_ASSERT(sizeof(V41TurboB2RopeAqArgs) == 64, "V41TurboB2RopeAqArgs must be 64 B");

struct V41_ALIGNAS(64) V41TurboStageVerifyArgs {
    uint64_t data_in_ptr;     // [count, data_row_bytes] uint8
    uint64_t norm_in_ptr;     // [count] uint16 (FP16 row L2 norms)
    uint64_t dst_stage_ptr;   // VerifyStageBuffer base
    uint64_t dst_row_map_ptr; // optional [count] uint32 (0 -> identity tg_id)
    uint64_t dst_base_offset_bytes;
    uint32_t count;
    uint32_t data_row_bytes;  // 192 (TQ3), 128 (TQ2), or 32 (Idx TQ2)
    uint32_t dst_stride_bytes;// 288 (kCompRowBytes) or 68 (kIdxRowBytes)
    uint32_t dst_row_cap;
    uint32_t _pad_sv[2];
};
V41_STATIC_ASSERT(sizeof(V41TurboStageVerifyArgs) == 64, "V41TurboStageVerifyArgs must be 64 B");

struct V41_ALIGNAS(64) V41TurboCompactTopkArgs {
    uint64_t topk_in_ptr;     // [seq_offset + seq_len, 512] uint32
    uint64_t out_topk_ptr;    // [seq_offset + seq_len, 512] uint32 (compacted index or 0xFFFFFFFF)
    uint64_t out_row_ids_ptr; // [seq_len * 512] int32 (logical pooled row id or -1)
    uint32_t start_pos;
    uint32_t seq_offset;
    uint32_t seq_len;
    uint32_t num_pooled;
    uint32_t ratio;
    uint32_t _pad_ct[5];
};
V41_STATIC_ASSERT(sizeof(V41TurboCompactTopkArgs) == 64, "V41TurboCompactTopkArgs must be 64 B");

struct V41_ALIGNAS(128) V41TurboVerifyAttnArgs {
    uint64_t Q_ptr;             // [total_q, 64, 512] bfloat (unrotated)
    uint64_t win_ring_ptr;      // [40, 256, 128, 528] uint8 (unrotated in B1; rotated in B2!)
    uint64_t win_new_ptr;       // [total_q, 528] uint8 (unrotated in B1; rotated in B2!)
    uint64_t kv_slabs[16];      // SoA-128 KV slabs [N_slab_pages, page_bytes]
    uint64_t comp_new_stage_ptr;// optional [kVerifyStageCapM, 288] staged [data|norm_u16] rows
    uint64_t page_table_ptr;    // [4, 256, 16384] int32
    uint64_t topk_idx_ptr;      // [total_q, 512] int32
    uint64_t slot_pos_ptr;      // [256] int32
    uint64_t active_slots_ptr;  // [B] uint16
    uint64_t seq_offsets_ptr;   // [B] uint32
    uint64_t seq_lens_ptr;      // [B] uint32
    uint64_t tree_depth_ptr;    // optional [total_q] uint16
    uint64_t tree_anc_mask_ptr; // optional [total_q] uint64
    uint64_t attn_sink_ptr;     // [64] float
    uint64_t rope_cos_ptr;      // V41InlineRopeParams*
    uint64_t out_bf_ptr;        // [total_q, 64, 512] bfloat
    uint32_t B;
    uint32_t total_q;
    uint32_t R_uniform;
    uint32_t layer_idx;
    uint32_t kv_src_idx;
    uint32_t ratio;
    uint32_t do_epilogue;
    uint32_t kv_slab_shift;
    uint32_t kv_slab_mask;
    uint32_t n_kv_pages_cap;
    uint32_t kv_codec_mode;     // 1 = TQ3, 2 = TQ2 unbiased
    uint32_t kv_rot_mode;       // 0 = B1 Q+O Split-Softmax, 1 = B2 wo_a-absorbed + rotated win_ring
    uint32_t is_tree;           // 1 = use tree_anc_mask_ptr & tree_depth_ptr
    uint32_t has_staged_kv;     // 1 = read c_pos >= c_len_prior from comp_new_stage_ptr
    uint32_t force_yarn_rope;   // 1 = force 160K/40K YaRN RoPE when has_pooled==false on ratio>0 layer
    uint32_t max_batch;         // 0 -> kMaxBatch (256)
    uint32_t _pad_tv[18];
};
V41_STATIC_ASSERT(sizeof(V41TurboVerifyAttnArgs) == 384, "V41TurboVerifyAttnArgs must be 384 B (3x128 B)");

struct V41_ALIGNAS(128) V41TurboUnpackSoaArgs {
    uint64_t kv_slabs[16];    // SoA-128 KV slabs
    uint64_t page_table_ptr;  // [4, 256, 16384] int32 (0 -> linear page_id = row >> 7)
    uint64_t row_ids_ptr;     // optional [num_rows] int32 logical row IDs (0 -> 0..num_rows-1)
    uint64_t out_bf_ptr;      // [num_rows, 512] bfloat (rotated-domain BF16, ZERO KV inv-FWHT!)
    uint32_t num_rows;
    uint32_t slot_id;
    uint32_t kv_src_idx;
    uint32_t kv_slab_shift;
    uint32_t kv_slab_mask;
    uint32_t n_kv_pages_cap;
    uint32_t kv_codec_mode;   // 1 = TQ3, 2 = TQ2 unbiased
    uint32_t max_batch;       // 0 -> kMaxBatch (256)
    uint32_t _pad_tu[4];
};
V41_STATIC_ASSERT(sizeof(V41TurboUnpackSoaArgs) == 256, "V41TurboUnpackSoaArgs must be 256 B");

#ifndef __METAL_VERSION__
// Host-side exact float64 orthonormal forward RHT-512 (R(x) = H_512(diag(s) * x) / sqrt(512))
// Used for B2 load-time wo_a * R_{512}^T absorption: (w . R^T y) == (R w . y).
inline void v41_turbo_rht512_fwd_host_f64(double x[512]) {
    constexpr double kInvSqrt512 = 0.044194173824159216;
    for (uint32_t i = 0u; i < 512u; ++i) {
        const uint32_t neg = (kTurboRhtNegMask512[i >> 5] >> (i & 31u)) & 1u;
        if (neg) x[i] = -x[i];
    }
    for (uint32_t h = 1u; h < 512u; h <<= 1) {
        for (uint32_t i = 0u; i < 512u; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 512u; ++i) x[i] *= kInvSqrt512;
}
#endif // !__METAL_VERSION__

// ============================================================================
// 5. ZERO-SPILL MSL 4.1 1-SIMDGROUP FWHT-512 / FWHT-128 / BLOCK-7 ROPE HELPERS
//    Strictly scalar/SIMD butterfly (NEVER NAX H_16 x H_32! ZERO thread-local arrays!)
// ============================================================================
#ifdef __METAL_VERSION__

static inline float v41_turbo_rht_sign512(uint idx) {
    const uint w = idx >> 5;
    const uint b = idx & 31u;
    return ((kTurboRhtNegMask512[w] >> b) & 1u) ? -1.0f : 1.0f;
}

static inline float v41_turbo_rht_sign128(uint idx) {
    const uint w = idx >> 5;
    const uint b = idx & 31u;
    return ((kTurboRhtNegMask128[w] >> b) & 1u) ? -1.0f : 1.0f;
}

static inline float v41_turbo_butterfly_lane(float x, uint lane, ushort stride) {
    const float p = simd_shuffle_xor(x, stride);
    return ((lane & uint(stride)) == 0u) ? (x + p) : (p - x);
}

static inline void v41_turbo_butterfly_pair(thread float& a, thread float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

// 1-simdgroup (32 lanes), 16 scalar float GPRs per lane -> index = r * 32 + lane (r = 0..15).
// Performs unnormalized H_512 in-place with ZERO barriers, ZERO TGMem, and 0 B AGX3 stack spill!
static inline void v41_turbo_fwht512_unnorm_sg(
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15,
    uint lane)
{
    // Stages 0..4: intra-simdgroup shuffle butterflies (bits 0..4 = lane)
    #define V41_T_SG_STAGE(STRIDE) \
        v0  = v41_turbo_butterfly_lane(v0,  lane, STRIDE); v1  = v41_turbo_butterfly_lane(v1,  lane, STRIDE); \
        v2  = v41_turbo_butterfly_lane(v2,  lane, STRIDE); v3  = v41_turbo_butterfly_lane(v3,  lane, STRIDE); \
        v4  = v41_turbo_butterfly_lane(v4,  lane, STRIDE); v5  = v41_turbo_butterfly_lane(v5,  lane, STRIDE); \
        v6  = v41_turbo_butterfly_lane(v6,  lane, STRIDE); v7  = v41_turbo_butterfly_lane(v7,  lane, STRIDE); \
        v8  = v41_turbo_butterfly_lane(v8,  lane, STRIDE); v9  = v41_turbo_butterfly_lane(v9,  lane, STRIDE); \
        v10 = v41_turbo_butterfly_lane(v10, lane, STRIDE); v11 = v41_turbo_butterfly_lane(v11, lane, STRIDE); \
        v12 = v41_turbo_butterfly_lane(v12, lane, STRIDE); v13 = v41_turbo_butterfly_lane(v13, lane, STRIDE); \
        v14 = v41_turbo_butterfly_lane(v14, lane, STRIDE); v15 = v41_turbo_butterfly_lane(v15, lane, STRIDE);
    V41_T_SG_STAGE(1u);
    V41_T_SG_STAGE(2u);
    V41_T_SG_STAGE(4u);
    V41_T_SG_STAGE(8u);
    V41_T_SG_STAGE(16u);
    #undef V41_T_SG_STAGE

    // Stage 5: r bit 0 (stride 32)
    v41_turbo_butterfly_pair(v0,  v1);  v41_turbo_butterfly_pair(v2,  v3);
    v41_turbo_butterfly_pair(v4,  v5);  v41_turbo_butterfly_pair(v6,  v7);
    v41_turbo_butterfly_pair(v8,  v9);  v41_turbo_butterfly_pair(v10, v11);
    v41_turbo_butterfly_pair(v12, v13); v41_turbo_butterfly_pair(v14, v15);
    // Stage 6: r bit 1 (stride 64)
    v41_turbo_butterfly_pair(v0,  v2);  v41_turbo_butterfly_pair(v1,  v3);
    v41_turbo_butterfly_pair(v4,  v6);  v41_turbo_butterfly_pair(v5,  v7);
    v41_turbo_butterfly_pair(v8,  v10); v41_turbo_butterfly_pair(v9,  v11);
    v41_turbo_butterfly_pair(v12, v14); v41_turbo_butterfly_pair(v13, v15);
    // Stage 7: r bit 2 (stride 128)
    v41_turbo_butterfly_pair(v0,  v4);  v41_turbo_butterfly_pair(v1,  v5);
    v41_turbo_butterfly_pair(v2,  v6);  v41_turbo_butterfly_pair(v3,  v7);
    v41_turbo_butterfly_pair(v8,  v12); v41_turbo_butterfly_pair(v9,  v13);
    v41_turbo_butterfly_pair(v10, v14); v41_turbo_butterfly_pair(v11, v15);
    // Stage 8: r bit 3 (stride 256)
    v41_turbo_butterfly_pair(v0,  v8);  v41_turbo_butterfly_pair(v1,  v9);
    v41_turbo_butterfly_pair(v2,  v10); v41_turbo_butterfly_pair(v3,  v11);
    v41_turbo_butterfly_pair(v4,  v12); v41_turbo_butterfly_pair(v5,  v13);
    v41_turbo_butterfly_pair(v6,  v14); v41_turbo_butterfly_pair(v7,  v15);
}

static inline void v41_turbo_apply_signs512_sg(
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15,
    uint lane)
{
    v0  *= v41_turbo_rht_sign512(0u  * 32u + lane); v1  *= v41_turbo_rht_sign512(1u  * 32u + lane);
    v2  *= v41_turbo_rht_sign512(2u  * 32u + lane); v3  *= v41_turbo_rht_sign512(3u  * 32u + lane);
    v4  *= v41_turbo_rht_sign512(4u  * 32u + lane); v5  *= v41_turbo_rht_sign512(5u  * 32u + lane);
    v6  *= v41_turbo_rht_sign512(6u  * 32u + lane); v7  *= v41_turbo_rht_sign512(7u  * 32u + lane);
    v8  *= v41_turbo_rht_sign512(8u  * 32u + lane); v9  *= v41_turbo_rht_sign512(9u  * 32u + lane);
    v10 *= v41_turbo_rht_sign512(10u * 32u + lane); v11 *= v41_turbo_rht_sign512(11u * 32u + lane);
    v12 *= v41_turbo_rht_sign512(12u * 32u + lane); v13 *= v41_turbo_rht_sign512(13u * 32u + lane);
    v14 *= v41_turbo_rht_sign512(14u * 32u + lane); v15 *= v41_turbo_rht_sign512(15u * 32u + lane);
}

static inline void v41_turbo_scale512_sg(
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15,
    float s)
{
    v0  *= s; v1  *= s; v2  *= s; v3  *= s;
    v4  *= s; v5  *= s; v6  *= s; v7  *= s;
    v8  *= s; v9  *= s; v10 *= s; v11 *= s;
    v12 *= s; v13 *= s; v14 *= s; v15 *= s;
}

// Orthonormal Forward RHT-512: R(x) = H_512(diag(s) * x) / sqrt(512)
static inline void v41_turbo_rht512_fwd_sg(
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15,
    uint lane)
{
    v41_turbo_apply_signs512_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
    v41_turbo_fwht512_unnorm_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
    v41_turbo_scale512_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, kTurboInvSqrt512);
}

// Orthonormal Inverse RHT-512: R^T(y) = diag(s) * (H_512(y) / sqrt(512))
static inline void v41_turbo_rht512_inv_sg(
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15,
    uint lane)
{
    v41_turbo_fwht512_unnorm_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
    v41_turbo_scale512_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, kTurboInvSqrt512);
    v41_turbo_apply_signs512_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
}

// 1-simdgroup (32 lanes), 4 scalar GPRs per lane -> index = r * 32 + lane (r = 0..3).
// Performs unnormalized H_128 in-place with ZERO barriers, ZERO TGMem, and 0 B AGX3 stack spill!
static inline void v41_turbo_fwht128_unnorm_sg(
    thread float& v0, thread float& v1, thread float& v2, thread float& v3,
    uint lane)
{
    #define V41_T128_SG_STAGE(STRIDE) \
        v0 = v41_turbo_butterfly_lane(v0, lane, STRIDE); v1 = v41_turbo_butterfly_lane(v1, lane, STRIDE); \
        v2 = v41_turbo_butterfly_lane(v2, lane, STRIDE); v3 = v41_turbo_butterfly_lane(v3, lane, STRIDE);
    V41_T128_SG_STAGE(1u);
    V41_T128_SG_STAGE(2u);
    V41_T128_SG_STAGE(4u);
    V41_T128_SG_STAGE(8u);
    V41_T128_SG_STAGE(16u);
    #undef V41_T128_SG_STAGE
    v41_turbo_butterfly_pair(v0, v1);
    v41_turbo_butterfly_pair(v2, v3);
    v41_turbo_butterfly_pair(v0, v2);
    v41_turbo_butterfly_pair(v1, v3);
}

static inline void v41_turbo_rht128_fwd_sg(
    thread float& v0, thread float& v1, thread float& v2, thread float& v3,
    uint lane)
{
    v0 *= v41_turbo_rht_sign128(0u * 32u + lane);
    v1 *= v41_turbo_rht_sign128(1u * 32u + lane);
    v2 *= v41_turbo_rht_sign128(2u * 32u + lane);
    v3 *= v41_turbo_rht_sign128(3u * 32u + lane);
    v41_turbo_fwht128_unnorm_sg(v0, v1, v2, v3, lane);
    v0 *= kTurboInvSqrt128; v1 *= kTurboInvSqrt128;
    v2 *= kTurboInvSqrt128; v3 *= kTurboInvSqrt128;
}

// 1-simdgroup exact FWHT-64 on 2 scalar GPRs (u0 at [0..31], u1 at [32..63]) for B2 block-7 conj-RoPE!
static inline void v41_turbo_fwht64_unnorm_sg(thread float& u0, thread float& u1, uint lane) {
    u0 = v41_turbo_butterfly_lane(u0, lane, 1u);  u1 = v41_turbo_butterfly_lane(u1, lane, 1u);
    u0 = v41_turbo_butterfly_lane(u0, lane, 2u);  u1 = v41_turbo_butterfly_lane(u1, lane, 2u);
    u0 = v41_turbo_butterfly_lane(u0, lane, 4u);  u1 = v41_turbo_butterfly_lane(u1, lane, 4u);
    u0 = v41_turbo_butterfly_lane(u0, lane, 8u);  u1 = v41_turbo_butterfly_lane(u1, lane, 8u);
    u0 = v41_turbo_butterfly_lane(u0, lane, 16u); u1 = v41_turbo_butterfly_lane(u1, lane, 16u);
    v41_turbo_butterfly_pair(u0, u1);
}

// Branchless Lloyd-Max quantizers returning code index in [0..7] (3-bit) or [0..3] (2-bit)
static inline uint32_t v41_turbo_quant3_512(float z) {
    return uint32_t(z > kTurbo3Thresh512[0]) + uint32_t(z > kTurbo3Thresh512[1])
         + uint32_t(z > kTurbo3Thresh512[2]) + uint32_t(z > kTurbo3Thresh512[3])
         + uint32_t(z > kTurbo3Thresh512[4]) + uint32_t(z > kTurbo3Thresh512[5])
         + uint32_t(z > kTurbo3Thresh512[6]);
}

static inline uint32_t v41_turbo_quant2_512(float z) {
    return uint32_t(z > kTurbo2Thresh512[0]) + uint32_t(z > kTurbo2Thresh512[1])
         + uint32_t(z > kTurbo2Thresh512[2]);
}

static inline uint32_t v41_turbo_quant2_128(float z) {
    return uint32_t(z > kTurbo2Thresh128[0]) + uint32_t(z > kTurbo2Thresh128[1])
         + uint32_t(z > kTurbo2Thresh128[2]);
}

// Portable simdgroup bitwise-OR reduction (ZERO TGMem, ZERO barriers, all MSL 4.1 targets)
static inline uint32_t v41_turbo_simd_or(uint32_t x) {
    x |= simd_shuffle_xor(x, ushort(1));
    x |= simd_shuffle_xor(x, ushort(2));
    x |= simd_shuffle_xor(x, ushort(4));
    x |= simd_shuffle_xor(x, ushort(8));
    x |= simd_shuffle_xor(x, ushort(16));
    return x;
}

// Exact (B2) block-7 H_8 x H_64 conjugate-RoPE(448..511) correction directly in R_512 rotated space!
// Given o_rot = R_512(o) in 1-SG registers v0..v15 (index = r*32 + lane) and inv-RoPE (cs, sn_inv) for
// pair p_lo = lane>>1 (dims 448..479) and p_hi = 16+(lane>>1) (dims 480..511), updates v0..v15 in-place
// to R_512(G(pos) * o) with ZERO full FWHT-512 and 0 B AGX3 stack spill!
static inline void v41_turbo_b2_rope_correct_sg(
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15,
    float cs_lo, float sn_inv_lo,
    float cs_hi, float sn_inv_hi,
    uint lane)
{
    // Step 1: fold 8 blocks of 64 with Walsh row-7 signs (+1,-1,-1,+1,-1,+1,+1,-1)
    float s0 = v0 - v2 - v4 + v6 - v8 + v10 + v12 - v14;
    float s1 = v1 - v3 - v5 + v7 - v9 + v11 + v13 - v15;
    // Step 2: 6-stage FWHT-64 -> exact unrotated o[448..511]
    v41_turbo_fwht64_unnorm_sg(s0, s1, lane);
    const float sg0 = v41_turbo_rht_sign512(448u + lane);
    const float sg1 = v41_turbo_rht_sign512(480u + lane);
    const float o_lo = s0 * kTurboInvSqrt512 * sg0;
    const float o_hi = s1 * kTurboInvSqrt512 * sg1;
    // Step 3: apply exact conjugate-RoPE(448..511) on adjacent pairs via simd_shuffle_xor(1)
    // With sn_inv = -sin(+pos): even (x' = x*cs - y*sn_inv = x*cs + y*sn), odd (y' = y*cs + x*sn_inv = y*cs - x*sn)
    const float p_lo = simd_shuffle_xor(o_lo, ushort(1));
    const float p_hi = simd_shuffle_xor(o_hi, ushort(1));
    const bool is_odd = ((lane & 1u) != 0u);
    float rot_lo = 0.0f;
    float rot_hi = 0.0f;
    {
        #pragma clang fp contract(off)
        rot_lo = is_odd ? (o_lo * cs_lo + p_lo * sn_inv_lo) : (o_lo * cs_lo - p_lo * sn_inv_lo);
        rot_hi = is_odd ? (o_hi * cs_hi + p_hi * sn_inv_hi) : (o_hi * cs_hi - p_hi * sn_inv_hi);
    }
    // Step 4: lift delta = (G(pos) - I) * o[448..511] back into R_512 space via FWHT-64 + Walsh col-7 signs
    float d0 = (rot_lo - o_lo) * sg0;
    float d1 = (rot_hi - o_hi) * sg1;
    v41_turbo_fwht64_unnorm_sg(d0, d1, lane);
    d0 *= kTurboInvSqrt512;
    d1 *= kTurboInvSqrt512;
    v0  += d0; v1  += d1;
    v2  -= d0; v3  -= d1;
    v4  -= d0; v5  -= d1;
    v6  += d0; v7  += d1;
    v8  -= d0; v9  -= d1;
    v10 += d0; v11 += d1;
    v12 += d0; v13 += d1;
    v14 -= d0; v15 -= d1;
}

// Pack 32 3-bit codes (1 per simdgroup lane, c in [0..7]) into 3 uint32 words (12 B = 96 bits)!
// Uses portable simd_shuffle_xor OR-reductions with ZERO threadgroup memory and 0 B stack spill!
static inline void v41_turbo_pack3_32_sg(uint32_t c, uint lane, device uint32_t* dst3) {
    const uint bit_pos = lane * 3u;
    const uint w_idx   = bit_pos >> 5;
    const uint b_off   = bit_pos & 31u;
    uint32_t m0 = (w_idx == 0u) ? (c << b_off) : 0u;
    uint32_t m1 = (w_idx == 1u) ? (c << b_off) : 0u;
    uint32_t m2 = (w_idx == 2u) ? (c << b_off) : 0u;
    // Cross-word codes: lane 10 (bit 30 -> 2 bits in w0, 1 bit in w1), lane 21 (bit 63 -> 1 bit in w1, 2 bits in w2)
    if (lane == 10u) m1 |= (c >> 2);
    if (lane == 21u) m2 |= (c >> 1);
    const uint32_t w0 = v41_turbo_simd_or(m0);
    const uint32_t w1 = v41_turbo_simd_or(m1);
    const uint32_t w2 = v41_turbo_simd_or(m2);
    if (lane == 0u) dst3[0] = w0;
    if (lane == 1u) dst3[1] = w1;
    if (lane == 2u) dst3[2] = w2;
}

// Unpack code j (0..31) from 3 uint32 words (96 bits = 32 x 3-bit codes)
static inline uint32_t v41_turbo_unpack3_at(uint32_t w0, uint32_t w1, uint32_t w2, uint j) {
    const uint bit_pos = j * 3u;
    const uint w_idx   = bit_pos >> 5;
    const uint b_off   = bit_pos & 31u;
    if (w_idx == 0u) {
        const uint32_t v = (b_off <= 29u) ? (w0 >> b_off) : ((w0 >> 30u) | (w1 << 2u));
        return v & 7u;
    } else if (w_idx == 1u) {
        const uint32_t v = (b_off <= 29u) ? (w1 >> b_off) : ((w1 >> 31u) | (w2 << 1u));
        return v & 7u;
    }
    return (w2 >> b_off) & 7u;
}

// Pack 32 2-bit codes (1 per simdgroup lane, c in [0..3]) into 2 uint32 words (8 B = 64 bits)!
static inline void v41_turbo_pack2_32_sg(uint32_t c, uint lane, device uint32_t* dst2) {
    const uint32_t m0 = (lane < 16u)  ? (c << (lane * 2u)) : 0u;
    const uint32_t m1 = (lane >= 16u) ? (c << ((lane - 16u) * 2u)) : 0u;
    const uint32_t w0 = v41_turbo_simd_or(m0);
    const uint32_t w1 = v41_turbo_simd_or(m1);
    if (lane == 0u) dst2[0] = w0;
    if (lane == 1u) dst2[1] = w1;
}

// Unpack 16 elements of a SoA-128 KV row (base_d = lane * 16, lane in 0..31) into float4 x 4!
// Zero KV inverse-FWHT: returns rotated-domain coordinates scaled by norm_fp16 directly!
static inline void v41_turbo_unpack_kv_16(
    device const uint8_t* data_row,
    float norm_f,
    uint32_t codec_mode,
    uint d0, // multiple of 16 in [0..496]
    thread float4& k0, thread float4& k1, thread float4& k2, thread float4& k3)
{
    if (codec_mode == kKvCodecTurboLloyd3Bit) {
        const uint blk32 = d0 >> 5;            // 0..15
        const uint half_off = (d0 >> 4) & 1u;  // 0 (0..15) or 1 (16..31)
        device const uint32_t* pu = reinterpret_cast<device const uint32_t*>(data_row + blk32 * 12u);
        const uint32_t w0 = pu[0];
        const uint32_t w1 = pu[1];
        const uint32_t w2 = pu[2];
        const uint j0 = half_off * 16u;
        k0 = float4(
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 0u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 1u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 2u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 3u)]) * norm_f;
        k1 = float4(
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 4u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 5u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 6u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 7u)]) * norm_f;
        k2 = float4(
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 8u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 9u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 10u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 11u)]) * norm_f;
        k3 = float4(
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 12u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 13u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 14u)],
            kTurbo3Lut512[v41_turbo_unpack3_at(w0, w1, w2, j0 + 15u)]) * norm_f;
    } else {
        // kKvCodecTurboLloyd2BitUnbiased: 16 codes = 1 uint32 (4 B) at offset d0 >> 2!
        const uint32_t w = *reinterpret_cast<device const uint32_t*>(data_row + (d0 >> 2));
        k0 = float4(
            kTurbo2UnbLut512[(w >>  0u) & 3u], kTurbo2UnbLut512[(w >>  2u) & 3u],
            kTurbo2UnbLut512[(w >>  4u) & 3u], kTurbo2UnbLut512[(w >>  6u) & 3u]) * norm_f;
        k1 = float4(
            kTurbo2UnbLut512[(w >>  8u) & 3u], kTurbo2UnbLut512[(w >> 10u) & 3u],
            kTurbo2UnbLut512[(w >> 12u) & 3u], kTurbo2UnbLut512[(w >> 14u) & 3u]) * norm_f;
        k2 = float4(
            kTurbo2UnbLut512[(w >> 16u) & 3u], kTurbo2UnbLut512[(w >> 18u) & 3u],
            kTurbo2UnbLut512[(w >> 20u) & 3u], kTurbo2UnbLut512[(w >> 22u) & 3u]) * norm_f;
        k3 = float4(
            kTurbo2UnbLut512[(w >> 24u) & 3u], kTurbo2UnbLut512[(w >> 26u) & 3u],
            kTurbo2UnbLut512[(w >> 28u) & 3u], kTurbo2UnbLut512[(w >> 30u) & 3u]) * norm_f;
    }
}

#endif // __METAL_VERSION__
