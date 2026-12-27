// SPDX-License-Identifier: MIT
// Track B (TB-3) Strictly Opt-In Engram Codecs (OFF by default; 0% Track A impact):
//   - fp6_e2m3_nz:             Upgraded FP6_E2M3_nz_03125_g256_s2 (pos[0]=0.03125f, 0.000% exact-zero
//                              underflow, 192.25 B/row, 137.513 GiB across 768,022,850 rows, 6 sets)
//   - l1_lossless_l14_fp6_nz:  L1(lossless ECF4/tANS) + L14(FP6_E2M3_nz_03125) hybrid (7 sets, 24/32)
//   - fp6_sc127:               Fixed-scale FP6_E2M3 (scale=1.0, 192 B/row, 0 clipping on [-7.5, 7.5])
//   - q5_g256:                 5-bit affine g256 (164 B/row, 117.306 GiB)
//   - q4_g64:                  4-bit affine g64 (144 B/row, 103.000 GiB)
//   - m5eng_pq:                Product Quantization / 2-stage RVQ-PQ (8/16/24 B/row, 5.72-17.17 GiB)
//
// Dual-compiled by C++20 Host and Metal 4.1 (MTLLanguageVersion4_1).

#pragma once

#include "../include/v41_metal41_abi.h"

// ============================================================================
// 1. SHARED C++20 / MSL 4.1 CONSTANTS, ENUMS, & UNIFORM STRUCTS
// ============================================================================
enum V41Tb3EngramCodec : uint32_t {
    kTb3EngramCodecNone                = 0u, // Default: strictly OFF (Track A untouched!)
    kTb3EngramCodecFp6E2m3Nz           = 1u, // FP6_E2M3_nz_03125_g256_s2 (pos[0]=0.03125f)
    kTb3EngramCodecL1LosslessL14Fp6Nz  = 2u, // L1 lossless + L14 FP6_E2M3_nz_03125 hybrid
    kTb3EngramCodecFp6Sc127            = 3u, // FP6_E2M3 fixed scale=1.0 (exp=127)
    kTb3EngramCodecQ5G256              = 4u, // 5-bit affine g256 (164 B/row)
    kTb3EngramCodecQ4G64               = 5u, // 4-bit affine g64 (144 B/row)
    kTb3EngramCodecM5engPq             = 6u, // Product Quantization / RVQ-PQ (8/16/24 B/row)
};

V41_CONSTEXPR uint32_t kTb3EngramRowDim         = 256u;
V41_CONSTEXPR uint32_t kTb3Fp6RowU32s           = 48u;    // 256 * 6b = 1536b = 192 B = 48 u32
V41_CONSTEXPR uint32_t kTb3Fp6RowBytes          = 192u;
V41_CONSTEXPR uint32_t kTb3Fp6ScaleBaseExp      = 125u;   // 2-bit scale index -> {125,126,127,128} = {0.25,0.5,1,2}
V41_CONSTEXPR float    kTb3Fp6NzFloor           = 0.03125f; // pos[0]=0.03125f -> 0.000% exact-zero underflow!
V41_CONSTEXPR uint32_t kTb3Q5G256CodeU32s       = 40u;    // 256 * 5b = 1280b = 160 B = 40 u32
V41_CONSTEXPR uint32_t kTb3Q5G256RowBytes       = 164u;   // 160 B codes + 4 B (scale_bf16, bias_bf16)
V41_CONSTEXPR uint32_t kTb3Q4G64CodeU32s        = 32u;    // 256 * 4b = 1024b = 128 B = 32 u32
V41_CONSTEXPR uint32_t kTb3Q4G64GroupsPerRow    = 4u;     // 256 / 64 = 4 groups
V41_CONSTEXPR uint32_t kTb3Q4G64RowBytes        = 144u;   // 128 B codes + 16 B (4 x (scale_bf16, bias_bf16))
V41_CONSTEXPR uint32_t kTb3PqCentroids          = 256u;
V41_CONSTEXPR uint32_t kTb3Fp6NzResidencySets   = 6u;     // 137.513 GiB / 6 sets = 22.919 GiB/set <= 23 GiB!
V41_CONSTEXPR uint32_t kTb3HybridResidencySets  = 7u;     // L1(lossless)+L14(FP6_nz) = 7 sets (24/32 active)
V41_CONSTEXPR uint32_t kTb3MaxEngramSlabs       = 8u;     // Upper bound on per-table slabs in P7Tb3EngramSlabDesc
V41_CONSTEXPR uint64_t kTb3EngramTotalRows      = uint64_t(kEngramL1Rows) + uint64_t(kEngramL14Rows); // 768,022,850

V41_STATIC_ASSERT(kTb3Fp6RowU32s * 4u == kTb3Fp6RowBytes, "FP6 packed row bytes mismatch");
V41_STATIC_ASSERT(kTb3Q5G256CodeU32s * 4u + 4u == kTb3Q5G256RowBytes, "Q5 g256 row bytes mismatch");
V41_STATIC_ASSERT(kTb3Q4G64CodeU32s * 4u + kTb3Q4G64GroupsPerRow * 4u == kTb3Q4G64RowBytes, "Q4 g64 row bytes mismatch");
V41_STATIC_ASSERT(kTb3EngramTotalRows == 768022850ULL, "Total L1+L14 Engram rows must be 768,022,850");
V41_STATIC_ASSERT(kTb3Fp6NzResidencySets == 6u, "FP6_E2M3_nz fits in 6 residency sets (<23 GiB/set)");

struct V41_ALIGNAS(16) P7Tb3EngramGatherParams {
    uint32_t n_total_rows;
    uint32_t num_rows_tbl;
    uint32_t codec_mode;     // enum V41Tb3EngramCodec
    uint32_t scale_base_exp; // 125u for fp6_e2m3_nz, 127u for fp6_sc127
    uint32_t pq_code_bytes;  // 8, 16, or 24 for m5eng_pq
    uint32_t pq_stage0_nsub; // 8 (for 8 B/r) or 16 (for 16/24 B/r)
    uint32_t pq_stage1_nsub; // 0 (1-stage) or 8 (24 B/r 2-stage RVQ)
    uint32_t _pad0;
};
V41_STATIC_ASSERT(sizeof(P7Tb3EngramGatherParams) == 32, "P7Tb3EngramGatherParams must be 32 B");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P7Tb3EngramGatherParams>, "P7Tb3EngramGatherParams standard-layout");

// Multi-slab GPU descriptor for full 384M-row TB-3 Engram tables (every residency set <= 23 GiB #4211!).
struct V41_ALIGNAS(16) P7Tb3EngramSlabDesc {
    uint64_t slab_data0[kTb3MaxEngramSlabs];     // fp6_pk / q5_pk / q4_pk / pq_codes
    uint64_t slab_data1[kTb3MaxEngramSlabs];     // row_sc2 / sb_bf16 / cb0_bf16 (unused for fp6_sc127)
    uint64_t slab_cb1;                           // cb1_bf16 for 24 B/row RVQ-PQ (0 otherwise)
    uint64_t _pad0;
    uint32_t slab_row_start[kTb3MaxEngramSlabs];
    uint32_t slab_row_end[kTb3MaxEngramSlabs];
    uint32_t num_slabs;
    uint32_t n_total_rows;
    uint32_t num_rows_tbl;
    uint32_t codec_mode;
    uint32_t scale_base_exp;
    uint32_t pq_code_bytes;
    uint32_t pq_stage0_nsub;
    uint32_t pq_stage1_nsub;
};
V41_STATIC_ASSERT(sizeof(P7Tb3EngramSlabDesc) == 240, "P7Tb3EngramSlabDesc must be 240 B");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P7Tb3EngramSlabDesc>, "P7Tb3EngramSlabDesc standard-layout");

// ============================================================================
// 2. HOST-ONLY C++20 PACKER / UNPACKER / METRICS API
// ============================================================================
#ifndef __METAL_VERSION__

#include "ecf4_engram_pack.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace omlx::v41::codecs {

struct Tb3Fp6EngramPacked {
    uint32_t num_rows = 0;
    uint32_t codec_mode = kTb3EngramCodecFp6E2m3Nz;
    uint32_t scale_base_exp = kTb3Fp6ScaleBaseExp;
    std::vector<uint32_t> fp6_pk;  // [num_rows * 48] uint32_t (192 B/row)
    std::vector<uint8_t>  row_sc2; // [ceil(num_rows / 4)] 2-bit scale index (empty for fp6_sc127)
};

struct Tb3Q5G256EngramPacked {
    uint32_t num_rows = 0;
    std::vector<uint32_t> q5_pk;   // [num_rows * 40] uint32_t (160 B/row)
    std::vector<uint16_t> sb_bf16; // [num_rows * 2] uint16_t {scale_bf16, bias_bf16}
};

struct Tb3Q4G64EngramPacked {
    uint32_t num_rows = 0;
    std::vector<uint32_t> q4_pk;   // [num_rows * 32] uint32_t (128 B/row)
    std::vector<uint16_t> sb_bf16; // [num_rows * 8] uint16_t (4 groups x {scale_bf16, bias_bf16})
};

struct Tb3M5engPqEngramPacked {
    uint32_t num_rows = 0;
    uint32_t code_bytes = 16u;     // 8, 16, or 24 B/row
    uint32_t stage0_nsub = 16u;    // 8 (for 8 B/r) or 16 (for 16/24 B/r)
    uint32_t stage1_nsub = 0u;     // 0 or 8 (for 24 B/r 2-stage RVQ)
    std::vector<uint8_t>  codes;   // [num_rows * code_bytes] uint8_t
    std::vector<uint16_t> cb0_bf16;// [stage0_nsub * 256 * (256 / stage0_nsub)] BF16 centroids (65536 u16 = 128 KiB)
    std::vector<uint16_t> cb1_bf16;// [stage1_nsub * 256 * (256 / stage1_nsub)] BF16 residual centroids (0 or 128 KiB)
};

struct Tb3EngramL1L14HybridPacked {
    EcfEngramPacked    l1_lossless; // Table 0 (L1): bit-exact lossless ECF4
    Tb3Fp6EngramPacked l14_fp6_nz;  // Table 1 (L14): FP6_E2M3_nz_03125_g256_s2
};

struct Tb3EngramQualityMetrics {
    double sqnr_db = 0.0;
    double max_abs_err = 0.0;
    uint64_t exact_zero_underflow_count = 0;
    uint64_t nonzero_input_count = 0;
    uint64_t packed_bytes = 0;
};

// Exact FP6_E2M3_nz_03125 (pos[0]=0.03125f, 0.000% exact-zero underflow) packer & unpacker.
Tb3Fp6EngramPacked pack_tb3_engram_fp6_e2m3_nz(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows);

void unpack_tb3_engram_fp6_e2m3_nz_row(
    const Tb3Fp6EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// Fixed-scale FP6_E2M3_sc127 (scale=1.0, zero scale array) packer & unpacker.
Tb3Fp6EngramPacked pack_tb3_engram_fp6_sc127(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows);

void unpack_tb3_engram_fp6_sc127_row(
    const Tb3Fp6EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// L1(lossless ECF4) + L14(FP6_E2M3_nz_03125) hybrid packer & per-table unpacker.
Tb3EngramL1L14HybridPacked pack_tb3_engram_l1_lossless_l14_fp6_nz(
    const uint8_t* l1_w_fp8,
    const uint8_t* l1_s8_ue8m0,
    uint32_t l1_rows,
    const uint8_t* l14_w_fp8,
    const uint8_t* l14_s8_ue8m0,
    uint32_t l14_rows);

void unpack_tb3_engram_hybrid_row(
    const Tb3EngramL1L14HybridPacked& packed,
    uint32_t table_idx,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// 5-bit affine g256 packer & unpacker (164 B/row).
Tb3Q5G256EngramPacked pack_tb3_engram_q5_g256(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows);

void unpack_tb3_engram_q5_g256_row(
    const Tb3Q5G256EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// 4-bit affine g64 packer & unpacker (144 B/row).
Tb3Q4G64EngramPacked pack_tb3_engram_q4_g64(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows);

void unpack_tb3_engram_q4_g64_row(
    const Tb3Q4G64EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// M5ENG Product Quantization / 2-stage RVQ-PQ packer & unpacker (code_bytes in {8, 16, 24}).
Tb3M5engPqEngramPacked pack_tb3_engram_m5eng_pq(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint32_t code_bytes = 16u,
    uint32_t kmeans_iters = 6u);

void unpack_tb3_engram_m5eng_pq_row(
    const Tb3M5engPqEngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// Compute SQNR, max abs err, and exact-zero underflow against exact FP8*UE8M0->BF16 oracle.
Tb3EngramQualityMetrics evaluate_tb3_engram_quality(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const uint16_t* decoded_bf16,
    uint32_t num_rows,
    uint64_t packed_bytes);

// Exact full-model (768,022,850 rows) byte accounting for every TB-3 Engram codec.
uint64_t tb3_engram_full_model_bytes(uint32_t codec_mode, uint32_t pq_code_bytes = 16u);

// Exact residency-set/slab count per table for TB-3 Engram codecs (keeps paired L1+L14 <= 23 GiB).
uint32_t tb3_engram_num_slabs_for_codec(uint32_t codec_mode);

// Partition [0, num_rows) into `num_slabs` 64-row-aligned ranges. `out_bounds` gets length `num_slabs + 1`.
void compute_tb3_engram_slab_bounds(
    uint32_t num_rows,
    uint32_t num_slabs,
    std::vector<uint32_t>& out_bounds);

// Streaming chunk packers writing directly into pre-allocated slab Metal buffers (0 duplicate RAM!).
// `dst_row_off` MUST be a multiple of 4 for FP6 2-bit packed row scales.
void pack_tb3_engram_fp6_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    bool nonzero_floor,
    uint32_t scale_base_exp,
    uint32_t* out_fp6_pk,
    uint8_t* out_row_sc2_or_null,
    uint32_t num_threads = 16u);

void pack_tb3_engram_q5_g256_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    uint32_t* out_q5_pk,
    uint16_t* out_sb_bf16,
    uint32_t num_threads = 16u);

void pack_tb3_engram_q4_g64_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    uint32_t* out_q4_pk,
    uint16_t* out_sb_bf16,
    uint32_t num_threads = 16u);

// Two-pass bounded-RAM M5ENG PQ / 2-stage RVQ-PQ helpers for 384M-row shards:
// Pass 1 fits BF16 codebooks from a deterministic strided sample; Pass 2 encodes chunks into `out_codes`.
void fit_tb3_engram_m5eng_pq_codebooks(
    const uint8_t* sample_w_fp8,
    const uint8_t* sample_s8_ue8m0,
    uint32_t sample_rows,
    uint32_t code_bytes,
    uint32_t kmeans_iters,
    std::vector<uint16_t>& out_cb0_bf16,
    std::vector<uint16_t>& out_cb1_bf16);

void encode_tb3_engram_m5eng_pq_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    uint32_t code_bytes,
    const uint16_t* cb0_bf16,
    const uint16_t* cb1_bf16_or_null,
    uint8_t* out_codes,
    uint32_t num_threads = 16u);

} // namespace omlx::v41::codecs

#endif // !__METAL_VERSION__
