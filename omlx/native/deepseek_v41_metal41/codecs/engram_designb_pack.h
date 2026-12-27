// SPDX-License-Identifier: MIT
// UP6-P12: Engram Design B (16 KiB Self-Indexed SB-AoS)
//   - Per-layer L1/L14 Canon-Mag-tANS12_2s LUTs (top-150 canonical BF16 mags + esc_sym=150)
//   - 8 B block header (ovf_idx:u32, base_stride:u8, blk_flags:u8, reserved:u16)
//   - Per-block minimax uint8_t base_stride + int8_t dev[K] (cap=16,296 B w/ 4 B guard)
//   - Forward-read interleaved 2-stream tANS12_2s with inline 15-bit esc_sym decode
//   - Whole-block overflow pool + 64 B slab tail + 14 primary buffers + K-row slab align
//   - Verified u32 mulhi constants: K={74:1857283156u, 75:1832519380u, 76:1808407283u}
//
// Dual-compiled C++20 Host + Metal 4.1 Device single-source-of-truth definitions.

#pragma once

#ifndef V41_ABI_PRELOADED
#include "../include/v41_metal41_abi.h"
#endif

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#endif

V41_CONSTEXPR uint32_t kDesignBBlockBytes     = 16384u; // 16 KiB = 1 VM page = 128 x 128 B CL
V41_CONSTEXPR uint32_t kDesignBHeaderBytes    = 8u;     // ovf_idx(4) + base_stride(1) + blk_flags(1) + reserved(2)
V41_CONSTEXPR uint32_t kDesignBPayloadOffset  = 84u;    // align_up(8 + K, 4) for K in {74, 75, 76}
V41_CONSTEXPR uint32_t kDesignBIntraGuard     = 4u;     // Worst-case forward-read refill over-read bound
V41_CONSTEXPR uint32_t kDesignBSlabTailBytes  = 64u;    // Trailing zero guard per slab (14 x 64 = 896 B)
V41_CONSTEXPR uint32_t kDesignBMaxCapBytes    = kDesignBBlockBytes - kDesignBPayloadOffset - kDesignBIntraGuard; // 16,296 B
V41_CONSTEXPR uint32_t kDesignBLogL           = 12u;
V41_CONSTEXPR uint32_t kDesignBLutSize        = 4096u;  // 1 << 12
V41_CONSTEXPR uint32_t kDesignBMaxTopSyms     = 150u;
V41_CONSTEXPR uint32_t kDesignBEscSymDefault  = 150u;
V41_CONSTEXPR uint32_t kDesignBRowSignBytes   = 32u;    // 256 sign bits (1 bit/weight)
V41_CONSTEXPR uint32_t kDesignBRowH24Bytes    = 3u;     // st0 | (st1 << 12)
V41_CONSTEXPR uint32_t kDesignBRowMetaBytes   = kDesignBRowSignBytes + kDesignBRowH24Bytes; // 35 B
V41_CONSTEXPR uint32_t kDesignBBlkOverflow    = 1u;     // hdr.blk_flags bit 0

// Exhaustively verified u32 mulhi(r, m_u32) >> 5 constants (0 mismatches across 46.09M boundary points)
V41_CONSTEXPR uint32_t kDesignBMulhiK74 = 1857283156u; // r_max = 1,908,874,353
V41_CONSTEXPR uint32_t kDesignBMulhiK75 = 1832519380u; // r_max = 4,908,534,052
V41_CONSTEXPR uint32_t kDesignBMulhiK76 = 1808407283u; // r_max = 3,817,748,707

struct V41_ALIGNAS(4) DesignBBlockHeader {
    uint32_t ovf_idx;      // offset 0: index into ovf_blocks[] when (blk_flags & kDesignBBlkOverflow) != 0
    uint8_t  base_stride;  // offset 4: per-block minimax base stride
    uint8_t  blk_flags;    // offset 5: bit 0 = kDesignBBlkOverflow
    uint16_t reserved;     // offset 6..7: 0
};
V41_STATIC_ASSERT(sizeof(DesignBBlockHeader) == 8, "DesignBBlockHeader must be 8 B");

struct V41_ALIGNAS(16) DesignBTansLut {
    uint32_t dec_lut[kDesignBLutSize]; // sym[7:0] | nbits[11:8] | next_base[27:16]
    uint16_t mag_bf16[256];            // Canonical BF16 magnitude (bit 15 = 0) for sym < esc_sym
    uint32_t esc_sym;                  // Usually 150
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(DesignBTansLut) == 16912, "DesignBTansLut exact size");

inline bool designb_is_valid_k(uint32_t k) {
    return k == 74u || k == 75u || k == 76u;
}

inline uint32_t designb_mulhi_magic(uint32_t k) {
    if (k == 74u) return kDesignBMulhiK74;
    if (k == 75u) return kDesignBMulhiK75;
    if (k == 76u) return kDesignBMulhiK76;
    return 0u;
}

inline bool designb_is_valid_tpg(uint32_t tpg) {
    return tpg == 4u || tpg == 8u || tpg == 16u || tpg == 32u;
}

#ifndef __METAL_VERSION__

namespace omlx::v41::codecs {

struct DesignBTansModel {
    uint32_t esc_sym = kDesignBEscSymDefault;
    std::array<int32_t, 256> freq{};
    std::array<uint16_t, 256> mag_bf16{};
    std::array<uint8_t, 32768> mag_to_sym{};
    std::vector<std::vector<uint16_t>> sym_states;
    DesignBTansLut dec{};

    // Build exact per-layer Canon-Mag-tANS12_2s table (top-150 canonical magnitudes + esc_sym=150)
    // matching RT2-D5 w03 build_tans_table() verbatim.
    static DesignBTansModel build_from_hist(const uint64_t hist[32768], uint32_t top_syms = kDesignBMaxTopSyms);
};

// Exhaustive u32 mulhi fast division helper (matches Metal mulhi(uint, uint) >> 5 exactly).
inline uint32_t designb_div_k_mulhi(uint32_t r, uint32_t k) {
    const uint32_t m = designb_mulhi_magic(k);
    const uint64_t hi = (uint64_t(r) * uint64_t(m)) >> 32;
    return static_cast<uint32_t>(hi >> 5);
}

struct DesignBSlabPlan {
    uint32_t k_rows = 76u;
    uint32_t num_slabs = kEngramTotalResidencySets; // 7
    std::array<uint32_t, 8> l1_row_bounds{};         // K-row aligned
    std::array<uint32_t, 8> l14_row_bounds{};        // K-row aligned
    std::array<uint64_t, 7> l1_block_counts{};
    std::array<uint64_t, 7> l14_block_counts{};
};

DesignBSlabPlan plan_designb_7set_slabs(
    uint32_t l1_rows = kEngramL1Rows,
    uint32_t l14_rows = kEngramL14Rows,
    uint32_t k_rows = 76u);

struct DesignBEngramPacked {
    uint32_t num_rows = 0;
    uint32_t num_blocks = 0;
    uint32_t k_rows = 76u;
    uint32_t mulhi_magic = kDesignBMulhiK76;
    DesignBTansLut lut{};

    // Primary 16 KiB-per-block AoS payload + 64 B zero slab tail guard.
    std::vector<uint8_t> blocks;

    // Whole-block overflow pool:
    //   ovf_offsets[ovf_idx] gives byte offset into ovf_pool where:
    //     uint32_t row_off[K + 1]  (relative to start of spilled block's payload area)
    //     uint8_t  payload[...]    (concatenated row payloads)
    //   ovf_pool ends with 64 B zero guard tail.
    std::vector<uint64_t> ovf_offsets;
    std::vector<uint8_t> ovf_pool;

    uint64_t overflow_blocks = 0;
    uint64_t total_esc_hits = 0;
    uint32_t max_abs_dev = 0;
    uint32_t max_overread_bytes = 0;
};

// Choose minimax uint8_t base_stride minimizing max_j |cum[j] - j * bs|.
// Returns true if max_abs_dev <= 127 (fits in int8_t dev[K]).
bool compute_designb_minimax_base_stride(
    const uint32_t* row_lens,
    uint32_t k_rows,
    uint8_t& out_base_stride,
    std::vector<int8_t>& out_dev,
    uint32_t& out_max_abs_dev);

// Pack raw FP8 E4M3 [num_rows, 256] + UE8M0 [num_rows, 8] into Design B 16 KiB self-indexed blocks.
// If external_model != nullptr, uses caller-supplied per-layer LUT (recommended for L1/L14).
DesignBEngramPacked pack_designb_engram_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint32_t k_rows = 76u,
    const DesignBTansModel* external_model = nullptr,
    std::string* err_out = nullptr);

// Bit-exact forward-read CPU decoder (mirrors Metal p7_engram_gather_designb_tans12_2s).
// Optionally writes max over-read bytes (bp_touched - payload_len, proven <= 4 B).
void unpack_designb_engram_row_bf16(
    const DesignBEngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256],
    uint32_t* out_overread_bytes = nullptr);

// Exhaustive bit-exact verification against raw FP8 + UE8M0 oracle. Returns BF16 mismatches (must be 0).
size_t verify_designb_engram_exact(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const DesignBEngramPacked& packed,
    uint32_t* out_max_overread = nullptr);

} // namespace omlx::v41::codecs

#endif // !__METAL_VERSION__
