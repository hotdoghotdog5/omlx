// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P1: DFly2 / DFlash2 Host Packers, SWAR NaN Checks,
// Slab-Packed Metadata, 4-Condition B2_14S2 vs Dynamic C4 Selector, & Set-12 Budget Gate.
//
// Strict R2 compliance: all parallel loops cap threads at <= 16u.
// Zero edits to frozen v41_metal41_abi.h (includes additive v41_up5_dfly2_abi.h).

#pragma once

#include "../include/v41_up5_dfly2_abi.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace omlx::v41::up5 {

inline constexpr uint32_t kUp5MaxPackThreads = 16u;

inline constexpr uint32_t clamp_up5_pack_threads(uint32_t requested) noexcept {
    return (requested == 0u) ? 1u : (requested > kUp5MaxPackThreads ? kUp5MaxPackThreads : requested);
}

// ============================================================================
// 1. PACKED TENSOR CONTAINERS (2D MXFP8 & AFF8 g64 W8A16)
// ============================================================================

struct Up5MxFp82DPacked {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t tile_rows = 0u; // ceil(rows / 32)
    uint32_t tile_cols = 0u; // ceil(cols / 32)
    std::vector<uint8_t> data_e4m3;   // [rows, cols] E4M3FN bytes
    std::vector<uint8_t> scales_ue8m0;// [tile_rows, tile_cols] UE8M0 bytes (never 255!)
};

struct Up5Aff8G64Packed {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t groups_per_row = 0u;     // cols / 64
    std::vector<uint8_t>  w_u8;       // [rows, cols] uint8 affine quantized weights
    std::vector<uint16_t> s_bf16;     // [rows, groups_per_row] BF16 scales (raw bits)
    std::vector<uint16_t> b_bf16;     // [rows, groups_per_row] BF16 biases (raw bits)
};

// Slab-packed metadata for <= 1 KiB small tensors (reduces 16 KiB Metal page overhead)
struct Up5MetaSlabEntry {
    std::string name;
    uint64_t offset = 0ULL;
    uint64_t size_bytes = 0ULL;
};

struct Up5MetaSlab {
    std::vector<uint8_t> bytes;
    std::vector<Up5MetaSlabEntry> entries;
    uint64_t raw_bytes = 0ULL;
    uint64_t unslabbed_page_bytes = 0ULL; // sum(align_up(size, 16384))
    uint64_t slabbed_page_bytes = 0ULL;   // align_up(bytes.size(), 16384)
    uint64_t saved_bytes = 0ULL;
};

// ============================================================================
// 2. 4-CONDITION B2_14S2 VS DYNAMIC C4 FALLBACK SELECTOR (RT2-D3-15)
// ============================================================================

enum class Up5MoePackChoice : uint32_t {
    kDynamicC4    = 0u,
    kB2_14S2Fixed = 1u,
};

struct Up5MoePackDecision {
    Up5MoePackChoice choice = Up5MoePackChoice::kDynamicC4;
    uint32_t b2_base = 119u;
    uint32_t c4_base_w13 = 119u;
    uint32_t c4_base_w2 = 119u;
    uint32_t span = 0u;
    double   escape_pct = 0.0;
    double   break_even_pct = kUp5B2BreakEvenAdvPct;
    bool     used_fallback = false;
};

struct Up5MoeResolveNibble {
    uint8_t w13_mode = 0u;
    uint8_t w2_mode = 0u;
    bool    is_b2 = false;
};

// Unpacks dual-matrix packed mode byte (low nibble = W13, high nibble = W2).
inline Up5MoeResolveNibble resolve_mode_nibble_unpack(uint8_t packed_mode_byte) noexcept {
    Up5MoeResolveNibble out{};
    out.w13_mode = static_cast<uint8_t>(packed_mode_byte & 0x0Fu);
    out.w2_mode  = static_cast<uint8_t>((packed_mode_byte >> 4u) & 0x0Fu);
    // Bit 3 (0x8) or mode >= 2 indicates B2 path for either matrix
    out.is_b2    = (out.w13_mode >= 2u) || (out.w2_mode >= 2u);
    return out;
}

// Evaluates exact 4-condition RT2-D3-15 gate:
//   1. Prefer dynamic per-layer C4 (base_w13, base_w2) whenever span <= 16.
//   2. Allow B2_14S2 ONLY if span > 16 AND escape_pct < 0.1% AND b2_base in [2..235]
//      AND escape_pct < break_even_pct (8.9802% adv / 8.9824% iid / 12.4988% clust).
//   3. Otherwise fall back cleanly to dynamic C4.
Up5MoePackDecision select_moe_b2_or_c4(
    uint32_t min_exp_w13,
    uint32_t max_exp_w13,
    uint32_t min_exp_w2,
    uint32_t max_exp_w2,
    uint64_t num_escapes,
    uint64_t total_blocks,
    bool clustered_distribution = false,
    bool iid_distribution = false) noexcept;

// ============================================================================
// 3. SET-12 & GLOBAL 32G DUAL-WAVE BUDGET VALIDATOR (RT2-D3-02 / RT2-D3-20)
// ============================================================================

struct Up5ResidencyBudgetResult {
    bool     set12_ok = false;
    bool     global_32g_ok = false;
    bool     mutual_excl_violation = false;
    uint64_t set12_total_bytes = 0ULL;
    uint64_t projected_avail_bytes = 0ULL;
    std::string reason;
};

Up5ResidencyBudgetResult validate_up5_set12_budget(
    uint64_t base_set12_bytes,
    bool     is_wave2_huff8,
    bool     use_aff8_33_dense,
    bool     use_e_lowrank,
    bool     apply_pad_24m) noexcept;

// ============================================================================
// 4. FTZ-IMMUNE SCALAR HELPERS, SWAR NAN CHECK, & PACKING API
// ============================================================================

// Pure-bit BF16 <-> FP32 RNE helpers
float    bf16_bits_to_f32(uint16_t b) noexcept;
uint16_t f32_to_bf16_rne_bits(float x) noexcept;

// FTZ-immune UE8M0 encoder (handles subnormals, exact 0.0f, and ce == 127 without FTZ collapse).
// Always clamps result to [0, 254] (NEVER emits 255 NaN sentinel).
uint8_t ue8m0_encode_ftz_immune(float max_abs, float fmt_max = 448.0f) noexcept;
float   ue8m0_decode_exact(uint8_t sc) noexcept;

// Exact E4M3FN RNE encoder/decoder (max finite = 448.0f, NaN = 0x7F/0xFF avoided).
uint8_t f32_to_e4m3fn_rne(float x) noexcept;
float   e4m3fn_to_f32(uint8_t b) noexcept;

// Load-time SWAR 8-byte NaN scan: returns true iff any byte == 0xFF (UE8M0 NaN).
bool has_nan_ue8m0_swar(const uint8_t* scales, size_t count) noexcept;

// Pack [rows, cols] BF16 row-major matrix into 2D [32, 32] MXFP8 (lossy RNE, <= 16 threads).
// Throws std::invalid_argument on invalid dimensions or NaN/Inf inputs.
Up5MxFp82DPacked pack_bf16_to_2d_mxfp8(
    const uint16_t* bf16_src,
    uint32_t rows,
    uint32_t cols,
    uint32_t num_threads = kUp5MaxPackThreads);

// Pack [rows, cols] BF16 row-major matrix into Aff8 g64 W8A16 (NO act_quant, <= 16 threads).
// Throws std::invalid_argument if cols % 64 != 0 or inputs invalid.
Up5Aff8G64Packed pack_bf16_to_aff8_g64(
    const uint16_t* bf16_src,
    uint32_t rows,
    uint32_t cols,
    uint32_t num_threads = kUp5MaxPackThreads);

// Convert BF16 vector/matrix (e.g., gate.weight [3, 128, 5120]) to FP32.
std::vector<float> convert_bf16_to_fp32(
    const uint16_t* bf16_src,
    size_t count,
    uint32_t num_threads = kUp5MaxPackThreads);

// Computes Up5Dfly2WeightPtrsV2::has_vl_bias_mask: bit l set iff layer l has any non-zero bias_vl.
uint32_t detect_has_vl_bias_mask(
    const std::vector<const float*>& layer_bias_vl_ptrs,
    const std::vector<size_t>& layer_bias_vl_lens) noexcept;

// Pack small metadata tensors (<= 1024 B each) into one 16-B-aligned slab buffer.
Up5MetaSlab pack_tiny_metadata_slab(
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& items);

// Pack/unpack 2-bit Up5QuantMode nibbles into global_quant_modes / layer_quant_modes.
inline uint64_t set_quant_mode_2bit(uint64_t mask, uint32_t tensor_idx, Up5QuantMode mode) noexcept {
    if (tensor_idx >= 32u) return mask;
    const uint64_t shift = uint64_t(tensor_idx) * 2ULL;
    return (mask & ~(3ULL << shift)) | ((uint64_t(mode) & 3ULL) << shift);
}

inline Up5QuantMode get_quant_mode_2bit(uint64_t mask, uint32_t tensor_idx) noexcept {
    if (tensor_idx >= 32u) return kUp5Quant2DMxfp8;
    const uint64_t shift = uint64_t(tensor_idx) * 2ULL;
    return static_cast<Up5QuantMode>((mask >> shift) & 3ULL);
}

} // namespace omlx::v41::up5
