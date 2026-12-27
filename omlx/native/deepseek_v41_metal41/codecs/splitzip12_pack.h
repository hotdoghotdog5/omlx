// SPDX-License-Identifier: MIT
// Pillar 7: SplitZip-12b Lossless BF16 Codec (Unified 0.927 GiB lm_head & 0.926 GiB embed.weight)
// Canonical ABI: ../include/v41_metal41_abi.h (zero hand-mirrored structs).

#pragma once

#include "../include/v41_metal41_abi.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace omlx::v41::codecs {

struct SplitZip12Packed {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint8_t exp_base = kSplitZip12ExpBase;
    bool has_tile_index = false;

    // Coalesced SplitZip-12b payload:
    //   sm_u8   [n_rows, k_cols]     : (sign << 7) | mant7
    //   exp4_pk [n_rows, k_cols / 2] : 2x 4-bit exponent codes (0..14 -> exp_base + c, 15 -> escape)
    std::vector<uint8_t> sm_u8;
    std::vector<uint8_t> exp4_pk;

    // Row-major CSR escape table (for B=1..16 GEMV and embed.weight random-row gather):
    std::vector<uint32_t> row_esc_off; // [n_rows + 1]
    std::vector<uint16_t> esc_pos;     // [n_escapes] K column index
    std::vector<uint16_t> esc_bf;      // [n_escapes] exact BF16 bits

    // Tile-local CSR escape table for BN=64 x BK=64 inline tgmem patching BEFORE matmul2d (B=17..256):
    //   tile_esc_off [(n_rows/64) * (k_cols/64) + 1] -> 161,601 entries (0.65 MB) for [129280, 5120]
    //   tile_esc_val [n_escapes]                     -> (uint32_t(bf16) << 16) | ((r_loc << 6) | k_loc)
    std::vector<uint32_t> tile_esc_off;
    std::vector<uint32_t> tile_esc_val;
};

// Multi-threaded SplitZip-12b packer.
// Requirements: k_cols > 0 and (k_cols % 2 == 0). If build_tile_index is true,
// requires (n_rows % 64 == 0) and (k_cols % 64 == 0).
SplitZip12Packed pack_splitzip12_bf16(
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint8_t exp_base = kSplitZip12ExpBase,
    bool build_tile_index = true,
    uint32_t num_threads = 0);

// Bit-exact CPU unpack via row-major CSR escape table.
void unpack_splitzip12_bf16(const SplitZip12Packed& packed, uint16_t* out_bf16);

// Bit-exact CPU unpack via tile-local (BN=64, BK=64) CSR escape table.
void unpack_splitzip12_bf16_tiled(const SplitZip12Packed& packed, uint16_t* out_bf16);

// Verifies BOTH row-CSR and (if present) tile-CSR reconstruction against orig_bf16.
// Returns total bit mismatches (must be 0 for lossless parity).
size_t verify_splitzip12_exact(const uint16_t* orig_bf16, const SplitZip12Packed& packed);

// Total packed byte footprint across all live GPU arrays (sm_u8 + exp4_pk + escape tables).
uint64_t packed_footprint_bytes(const SplitZip12Packed& packed);

// ============================================================================
// NP-6: Signed int4b [-8..7] Affine Group-Quantized Shortlist Table (g32 / g64 / g128)
// Serves BOTH T=0 greedy K=32 NAX lm_head shortlist AND (in Options C/B/A) unified Set 12 draft head!
//   - w_int4b : [n_rows, k_cols / 2] uint8 (2x signed 4-bit two's complement nibbles [-8..7])
//   - sw_kmaj : [n_groups, n_rows]   uint16 (IEEE-754 fp16 group scales, K-major for coalesced NAX staging)
//   - bw_kmaj : [n_groups, n_rows]   uint16 (IEEE-754 fp16 group zero-point biases, K-major for M=1 GEMV & draft)
//   - bw_rmaj : [n_rows, g_pad]      uint16 (IEEE-754 fp16 group zero-point biases, row-major zero-padded to mult of 64 for end-of-K matmul2d!)
// ============================================================================
struct Int4bShortlistPacked {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint32_t group_size = 128u; // 32, 64, or 128
    uint32_t n_groups = 0;      // k_cols / group_size
    uint32_t g_pad = 0;         // align_up(n_groups, 64)

    std::vector<uint8_t>  w_int4b;
    std::vector<uint16_t> sw_kmaj;
    std::vector<uint16_t> bw_kmaj;
    std::vector<uint16_t> bw_rmaj;

    uint64_t total_bytes() const noexcept {
        return uint64_t(w_int4b.size()) +
               uint64_t(sw_kmaj.size() + bw_kmaj.size() + bw_rmaj.size()) * sizeof(uint16_t);
    }
};

// Multi-threaded signed int4b [-8..7] packer (capped at <= 16 threads per R2).
// group_size MUST be 32, 64, or 128, and k_cols MUST be divisible by group_size.
Int4bShortlistPacked pack_int4b_shortlist_bf16(
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t group_size = 128u,
    uint32_t num_threads = 0);

// Exact CPU dequantizer matching p7_t0_* and p9_draft_head_int4b_* GPU math.
void unpack_int4b_shortlist_f32(const Int4bShortlistPacked& packed, float* out_f32);

// NP-6 4-option Set 12 head configuration enum (W0-D4-4 selects C -> B -> D -> A without code changes!):
//   0 = off / exact SZ12 everywhere (legacy default when T=0 shortlist disabled)
//   1 = Option C: unified int4b_g128 (T=0 M=1..256 + unified draft head, ~351.6 MB)
//   2 = Option B: unified int4b_g64  (T=0 M=1..256 + unified draft head, ~372.3 MB)
//   3 = Option D: Dual-Head (Q4 affine g32 draft head + int4b_g128 T=0 M=1..256, 0% draft RMSE loss)
//   4 = Option A: g32-only (int4b_g32 T=0 strictly M<=64, M>=65 exact SZ12!)
enum V41Set12HeadOption : uint32_t {
    kSet12HeadExactSz12Only    = 0u,
    kSet12HeadOptionCUnifiedG128 = 1u,
    kSet12HeadOptionBUnifiedG64  = 2u,
    kSet12HeadOptionDDualG32G128 = 3u,
    kSet12HeadOptionAG32Mle64    = 4u,
};

// Pure-CPU Track A Quality Guard + Set 12 T=0 shortlist eligibility predicate (single source of truth).
// Hard-routes ALL T>0, top_p<1, min_p>0, top_k>32, prompt_logprobs, and active grammar masks to exact SZ12!
inline bool np6_allow_t0_k32_shortlist(
    uint32_t set12_option,
    uint32_t group_size,
    uint32_t batch_m,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    bool prompt_logprobs,
    bool has_active_grammar) noexcept
{
    if (set12_option == kSet12HeadExactSz12Only || batch_m == 0u || batch_m > 256u) {
        return false;
    }
    if (!std::isfinite(temperature) || temperature != 0.0f) return false;
    if (!std::isfinite(top_p) || top_p != 1.0f) return false;
    if (!std::isfinite(min_p) || min_p != 0.0f) return false;
    if (top_k > 32u) return false;
    if (prompt_logprobs || has_active_grammar) return false;
    // Pruned g32 mc2/mc3 (spilled 48/128 B & regressed at M=256): g32 is strictly M <= 64!
    if (group_size == 32u && batch_m > 64u) return false;
    return (group_size == 32u || group_size == 64u || group_size == 128u);
}

inline uint32_t np6_t0_shortlist_group_size_for_option(uint32_t set12_option) noexcept {
    switch (set12_option) {
        case kSet12HeadOptionCUnifiedG128: return 128u;
        case kSet12HeadOptionBUnifiedG64:  return 64u;
        case kSet12HeadOptionDDualG32G128: return 128u;
        case kSet12HeadOptionAG32Mle64:    return 32u;
        default:                           return 0u;
    }
}

inline uint32_t np6_streaming_gemv_n_blocks(uint32_t batch_m, uint32_t vocab_n) noexcept {
    if (batch_m == 0u || batch_m > 12u) return vocab_n / 64u;
    const uint32_t tg_rows = (batch_m <= 8u) ? 16u : 8u;
    return (vocab_n + tg_rows - 1u) / tg_rows;
}

// UP6-P10: Escape-Free INT8 T>0 lm_head Codec
//   - kLmHeadInt8Q80G32  : [N, K] int8_t + [N, K/32] FP16 scale -> 703,283,200 B for [129280, 5120]
//   - kLmHeadInt8G64Fp16 : [N, K] int8_t + [N, K/64] FP16 scale -> 682,598,400 B for [129280, 5120]
//   - kLmHeadInt8PerRow  : [N, K] int8_t + [N]       FP32 scale -> 662,430,720 B for [129280, 5120]
// ============================================================================
struct LmHeadInt8Packed {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint32_t mode = kLmHeadInt8Q80G32; // V41LmHeadInt8Mode (1=Q8_0 g32, 2=g64 FP16, 3=per-row FP32)
    uint32_t group_size = 32u;         // 32 for Q8_0, 64 for g64 FP16, k_cols for per-row

    std::vector<int8_t>   q_i8;        // [n_rows, k_cols] signed symmetric [-127, 127]
    std::vector<uint16_t> scales_f16;  // [n_rows, k_cols / group_size] when mode in {1, 2}
    std::vector<float>    scales_f32;  // [n_rows] when mode == 3
};

LmHeadInt8Packed pack_lm_head_int8_bf16(
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t mode = kLmHeadInt8Q80G32,
    uint32_t num_threads = 0);

void dequant_lm_head_int8_f32(const LmHeadInt8Packed& packed, float* out_f32);

uint64_t lm_head_int8_footprint_bytes(const LmHeadInt8Packed& packed);

// UP2-P7: Exact (BN=128, BK=32) tile-CSR escape table bijection:
//   128 * 32 == 64 * 64 == 4,096 elems/tile -> exact 161,601 entries / 646,404 B
//   for [129280, 5120] and exact 12-bit mask 0xFFFu ((r_loc128 << 5) | k_loc32).
// Preserves the canonical (64x64) tile_esc_off untouched.
struct SplitZip12TileEsc128x32 {
    std::vector<uint32_t> tile_esc_off; // [(n_rows/128) * (k_cols/32) + 1]
    std::vector<uint32_t> tile_esc_val; // (uint32_t(bf16) << 16) | ((r_loc128 << 5) | k_loc32)
};
SplitZip12TileEsc128x32 build_splitzip12_tile_esc_128x32(const SplitZip12Packed& packed);

} // namespace omlx::v41::codecs
