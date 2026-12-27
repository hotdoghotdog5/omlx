// SPDX-License-Identifier: MIT
// Campaign UP-6 Pillar UP6-P2: Single-Copy Fail-Closed Gate-2 Candidate
// MXFP7 E3M3 Offline-Permuted 7xuint32 (Tile64 3-Subarray & Row-Major BK_stage=256)
// Pure C++20 packer, verifier, and eligibility policy (zero Metal/ObjC++ deps).
// Canonical ABI: ../include/v41_metal41_abi.h (zero struct size growth).

#pragma once

#include "../include/v41_metal41_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace omlx::v41::codecs {

// All 10 dense MXFP8 projection families (330 target tensors across 40 layers):
//   Core-5 (280 + 40*3 = 320): wq_a, wkv, wq_b, wo_a, wo_b, sh_w1, sh_w3, sh_w2
//   Sparse (10):               idx_wqb (8L), engram_wkv (2L)
enum class DenseE3m3Family : uint32_t {
    kWqA       = 0u, // 40L [1280, 5120]
    kWkv       = 1u, // 40L [512, 5120]
    kWqB       = 2u, // 40L [32768, 1280]
    kWoA       = 3u, // 40L [8192, 4096]
    kWoB       = 4u, // 40L [5120, 8192]
    kShW1      = 5u, // 40L [2304, 5120]
    kShW3      = 6u, // 40L [2304, 5120]
    kShW2      = 7u, // 40L [5120, 2304]
    kIdxWqb    = 8u, //  8L [4096, 1280] ({2,8,14,20,24,28,32,36})
    kEngramWkv = 9u, //  2L [25600, 6144] ({1,14})
};

inline constexpr uint32_t kDenseE3m3FamilyCount = 10u;

inline constexpr uint16_t dense_e3m3_family_bit(DenseE3m3Family fam) noexcept {
    return uint16_t(1u << static_cast<uint32_t>(fam));
}

// Locked UP-6 v3 P-D1-3 Gate-2 sweep subsets:
//   - kDefault295:             excludes 2 engram + 8 idx_wqb + 25 <65 dB sh_* = 295/330
//   - kGe65dB301:              excludes all 29 <65 dB tensors (keeps 6 idx_wqb) = 301/330
//   - kExclEngIdxL39ShW2_319:  excludes 2 engram + 8 idx_wqb + L39.sh_w2 = 319/330
//   - kAttnOnly200:            excludes 2 engram + 8 idx_wqb + all 120 sh_* = 200/330
//   - kAll330:                 all 330 tensors (diagnostic/audit only; never default)
enum class DenseE3m3Subset : uint32_t {
    kDefault295            = 0u,
    kGe65dB301             = 1u,
    kExclEngIdxL39ShW2_319 = 2u,
    kAttnOnly200           = 3u,
    kAll330                = 4u,
};

// Packed 7xuint32 (28 B per 32 weights) memory layouts (both achieve 28.0 sectors/SG/BK64!):
//   - kTile64:  [N/64, K/64] 3-subarray (3,584 B/tile: +0 u0..3 [2048 B], +2048 u4..5 [1024 B], +3072 u6 [512 B])
//   - kRmBk256: row-major [N, K/32, 7] uint32 (for coop-TG BK_stage=256 NAX & RM B=1..16 GEMV)
enum class DenseE3m3Layout : uint32_t {
    kTile64  = 0u,
    kRmBk256 = 1u,
};

// Unpack arithmetic mode for P-D1-2 silicon A/B shootout:
//   - kHalf2ToF32:  7xu32 -> half2 -> float2 * 2^(sc-115) -> bfloat2 (fast_ok [6..242], edge pre=4096/sc+36)
//   - kBf2Fma:      direct bfloat2 fma subnormal-corrected (fast_ok [4..250])
//   - kHalf2Hmul:   direct half2 * half2(2^(sc-115)) -> bfloat2 (fast_ok [108..130], requires non-FTZ FP16!)
enum class DenseE3m3UnpackMode : uint32_t {
    kHalf2ToF32 = 0u,
    kBf2Fma     = 1u,
    kHalf2Hmul  = 2u,
};

// Strictly fail-closed runtime policy (OFF by default until P-D1-2 & P-D1-3 pass on hardware!).
struct DenseE3m3Policy {
    bool enabled = false;
    DenseE3m3Subset subset = DenseE3m3Subset::kDefault295;
    DenseE3m3Layout layout = DenseE3m3Layout::kTile64;
    DenseE3m3UnpackMode unpack_mode = DenseE3m3UnpackMode::kHalf2ToF32;
    bool use_custom_mask = false;
    std::array<uint16_t, kNumLayers> custom_layer_family_mask{};
};

// Reads opt-in environment toggles (strictly OFF unless V41_OPT_IN_UP6_P2_DENSE_E3M3=1):
//   V41_OPT_IN_UP6_P2_DENSE_E3M3=1
//   V41_UP6_P2_SUBSET=295|301|319|200|330   (default: 295)
//   V41_UP6_P2_LAYOUT=tile64|rm_bk256       (default: tile64)
//   V41_UP6_P2_UNPACK=f32|bf2_fma|h2_hmul   (default: f32)
DenseE3m3Policy parse_dense_e3m3_policy_from_env() noexcept;

// Exact eligibility query matching locked UP-6 v3 RT1-D1 / RT2-D1 census (295/301/319/200/330).
bool is_dense_e3m3_layer_family_present(uint32_t layer_idx, DenseE3m3Family fam) noexcept;
bool is_dense_e3m3_eligible(uint32_t layer_idx, DenseE3m3Family fam, DenseE3m3Subset subset) noexcept;
bool is_dense_e3m3_eligible(const DenseE3m3Policy& policy, uint32_t layer_idx, DenseE3m3Family fam) noexcept;
uint32_t count_dense_e3m3_eligible(DenseE3m3Subset subset) noexcept;

// Offline-permuted 7xuint32 (28 B = 224 b / 32 E3M3 codes, 0 wasted bits, 84 inner / 88 total IALU):
//   codes7[0..31] in [0..127] (bit6=s, bits[5:3]=e3, bits[2:0]=m3).
//   Pair mapping matches P0 dst_u4[0..3] with ZERO extra shuffles:
//     word w in 0..6: pair_a = (w[4w+0], w[4w+2]) at [6:0]/[22:16],
//                     pair_b = (w[4w+1], w[4w+3]) at [13:7]/[29:23]
//     pair_14 = (w[28], w[30]) em across u0..u2 [15:14]/[31:30], s in u6[14,30]
//     pair_15 = (w[29], w[31]) em across u3..u5 [15:14]/[31:30], s in u6[15,31]
void pack_e3m3_32_to_7xu32(const uint8_t codes7[32], uint32_t out_u[7]) noexcept;
void unpack_e3m3_7xu32_to_half2_u32(const uint32_t in_u[7], uint32_t out_h2[16]) noexcept;
void unpack_e3m3_7xu32_to_codes(const uint32_t in_u[7], uint8_t out_codes7[32]) noexcept;

// Reference IEEE-754 E4M3FN NaN validator (MUST run on source E4M3FN bytes pre-quantization,
// and MUST be BYPASSED on packed E3M3 payloads where 0x7F is finite -30.0!).
bool e4m3fn_bytes_contain_nan(const void* data, size_t n_bytes) noexcept;

// Exact E3M3 [0..255] scale decode helpers mirroring p4_dense_mxfp8_nax.metal verbatim:
uint16_t e3m3_scale_low_to_bf16_u16_exact(float f_times_2m12, uint8_t sc) noexcept;
uint16_t e3m3_decode_code_sc_to_bf16_u16(
    uint8_t code7,
    uint8_t sc,
    DenseE3m3UnpackMode mode = DenseE3m3UnpackMode::kHalf2ToF32) noexcept;

// Quantize a single [32, 32] 2D tile of E4M3FN weights + UE8M0 tile scale to E3M3 with
// exact RNE-refitted s_e3m3 (NEVER naive s_orig + 4!).
// Returns refitted s_e3m3 in [1..254] (or 1 if tile is all zeros).
uint8_t quantize_e4m3fn_tile32_to_e3m3_rne(
    const uint8_t* tile_e4m3_1024,
    uint8_t s_e4m3,
    uint8_t* out_codes7_1024) noexcept;

struct DenseE3m3Packed {
    uint32_t n_rows = 0u;
    uint32_t k_cols = 0u;
    DenseE3m3Layout layout = DenseE3m3Layout::kTile64;
    std::vector<uint32_t> data_u32; // Tile64: (N/64)*(K/64)*896 u32; RmBk256: N*(K/32)*7 u32
    std::vector<uint8_t>  s2d_e3m3; // [N/32, K/32] RNE-refitted UE8M0 scales
    uint8_t min_sc = 255u;
    uint8_t max_sc = 0u;
    uint64_t count_0x7f_finite = 0ull; // Finite -30.0 codes (would falsely trip E4M3 NaN scan!)
    uint64_t count_sc_edge = 0ull;     // Tiles outside fast_ok [6..242]
    uint64_t count_sc_overflow = 0ull; // Tiles with sc > 250 (BF16 Inf boundary)
};

// Full-matrix packer from row-major E4M3FN [N, K] + 2D UE8M0 [N/32, K/32] scales.
// Validates source E4M3FN bytes pre-quantization (rejects 0x7F/0xFF).
// Requires N % 64 == 0 && K % 64 == 0 for kTile64; N % 32 == 0 && K % 256 == 0 for kRmBk256.
bool pack_dense_e4m3fn_to_e3m3(
    const uint8_t* w_e4m3_nk,
    const uint8_t* s2d_e4m3_nb_kb,
    uint32_t N,
    uint32_t K,
    DenseE3m3Layout layout,
    DenseE3m3Packed& out,
    std::string* err_out = nullptr,
    uint32_t num_threads = 0u);

// Unpack full DenseE3m3Packed matrix back to 7-bit E3M3 codes [N, K] (for exact round-trip verification).
bool unpack_dense_e3m3_to_codes(
    const DenseE3m3Packed& packed,
    std::vector<uint8_t>& out_codes7_nk,
    std::string* err_out = nullptr);

// Verify that packed payload unpacks bit-for-bit to expected_codes7_nk (returns total bit diffs).
size_t verify_dense_e3m3_codes_exact(
    const DenseE3m3Packed& packed,
    const uint8_t* expected_codes7_nk);

} // namespace omlx::v41::codecs

// C-ABI helpers for host tooling/tests.
extern "C" {
uint32_t v41_up6_p2_count_eligible(uint32_t subset);
int v41_up6_p2_is_eligible(uint32_t layer_idx, uint32_t family, uint32_t subset);
void v41_up6_p2_pack_32(const uint8_t codes7[32], uint32_t out_u[7]);
void v41_up6_p2_unpack_32_codes(const uint32_t in_u[7], uint8_t out_codes7[32]);
uint16_t v41_up6_p2_decode_code_sc_bf16(uint8_t code7, uint8_t sc, uint32_t unpack_mode);
}
