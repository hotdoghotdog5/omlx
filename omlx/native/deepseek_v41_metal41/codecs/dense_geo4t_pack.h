// SPDX-License-Identifier: MIT
// Campaign UP-6 Pillar 1 (UP6-P1): Strictly Lossless Dense MXFP8 Dual-View Codecs
//   1. PAIR-5b-256/1024 + shift_r  (default ALU co-finalist: split-plane 4b+1b, (p, sub) esc_bytes,
//      universal Core-5 32 B LUT, row_esc_off[31:29] = shift_r, 8-lane 256-wt Q-RoPE / 32-lane 1024-wt)
//   2. SplitZip-Geo-4T (u32) + shift_r (min-byte co-finalist: trimmed row-strided sm4[N,K/8] & bm[N,K/16],
//      blk_hdr 6|6|6|8|shift_r:3, +4 B zero sentinel pad, gz_load_bits32 b==0u safe)
//
// Zero separate G=4 engram.wkv PSO suite (bijective mod-16 shift_r in [0..7] dominates G=4!).
// Single-Source-of-Truth Header (Dual-Compiled in C++20 Host AND Metal 4.1 MSL Device).

#pragma once

#ifndef V41_ABI_PRELOADED
#include "../include/v41_metal41_abi.h"
#endif

// ============================================================================
// 1. SHARED DUAL-VIEW CONSTANTS, ENUMS & POD HEADERS (C++20 + MSL 4.1)
// ============================================================================
V41_CONSTEXPR uint32_t kDvLayerSlabMagic = 0x31503655u; // "U6P1"
V41_CONSTEXPR uint32_t kDvMatrixMagic    = 0x314D5644u; // "DVM1"
V41_CONSTEXPR uint32_t kDvSlotCount      = 10u;         // 8 Core-5 + idx.wq_b + engram.wkv
V41_CONSTEXPR uint32_t kDvRowOffMask     = 0x1FFFFFFFu; // row_esc_off[28:0] = byte offset (<= 512 MiB)
V41_CONSTEXPR uint32_t kDvRowShiftMask   = 0x7u;        // row_esc_off[31:29] = shift_r in [0..7]
V41_CONSTEXPR uint32_t kDvRowShiftBit    = 29u;
V41_CONSTEXPR uint32_t kDvGeo4tShiftBit  = 26u;         // blk_hdr[28:26] = shift_r in [0..7]

// Exact universal Core-5 top-31 (e0 << 4 | e1) pairs from real DeepSeek-V4.1-1214 Core-5 tensors.
// min_e = 9, max_e = 14 (0 subnormal bytes; with shift_r in [0..7], e_lut - shift_r in [2..14] is 100% normal!).
// Byte 31 = 0x00 sentinel (escape code 31 never reads LUT).
V41_CONSTEXPR uint32_t kPairCore5LutWords[8] = {
    0xCCCDDCDDu,
    0xDEEDBDDBu,
    0xCEECBCCBu,
    0xBBADDAEEu,
    0xBEEBACCAu,
    0x9DD9BAABu,
    0xAEEA9CC9u,
    0x009BB9AAu,
};

enum DvCodecKind : uint32_t {
    kDvCodecRaw      = 0u, // Live raw 2D MXFP8 only (Dual-View disabled / detached)
    kDvCodecPair5b   = 1u, // Default ALU co-finalist: split-plane 4b+1b PAIR-5b-256/1024 + shift_r
    kDvCodecGeo4tU32 = 2u, // Min-byte co-finalist: trimmed SplitZip-Geo-4T (u32) + shift_r
};

enum DvMatrixSlot : uint32_t {
    kDvSlotWqA       = 0u,
    kDvSlotWkv       = 1u,
    kDvSlotWqB       = 2u,
    kDvSlotWoA       = 3u,
    kDvSlotWoB       = 4u,
    kDvSlotSharedW1  = 5u,
    kDvSlotSharedW3  = 6u,
    kDvSlotSharedW2  = 7u,
    kDvSlotIdxWqB    = 8u,
    kDvSlotEngramWkv = 9u,
};

// 64 B (1 x 64 B cacheline) per-matrix header inside a contiguous per-layer Dual-View slab.
// All offsets are uint32_t byte offsets relative to the start of this DvMatrixHeader
// (max single matrix <= 160 MiB << 4 GiB, 0 B growth in P4DenseGemvArgs!).
struct V41_ALIGNAS(64) DvMatrixHeader {
    uint32_t magic;            // offset  0: kDvMatrixMagic
    uint32_t codec;            // offset  4: DvCodecKind (1=PAIR-5b, 2=Geo-4T u32)
    uint32_t n_rows;           // offset  8: N
    uint32_t k_cols;           // offset 12: K (multiple of 32; 256 for PAIR-5b-256, 1024 for PAIR-5b-1024)
    uint32_t lanes_per_row;    // offset 16: PAIR-5b: 8 (wq_b/idx_wqb/sh_w2) or 32; Geo-4T: 32
    uint32_t chunk_wts;        // offset 20: lanes_per_row * 32 (256 or 1024)
    uint32_t n_chunks;         // offset 24: ceil(K / chunk_wts)
    uint32_t total_bytes;      // offset 28: total aligned byte footprint incl. header & sentinel
    uint32_t sm4_off;          // offset 32: trimmed row-strided sm4[N, K/8] uint32_t
    uint32_t plane1_off;       // offset 36: PAIR-5b: lo4[N, n_chunks, lanes] uint2; Geo-4T: bm[N, K/16] uint32_t
    uint32_t plane2_off;       // offset 40: PAIR-5b: hi1[N, n_chunks, lanes] uint16_t; Geo-4T: blk_hdr[N, n_chunks] uint32_t
    uint32_t row_off_off;      // offset 44: PAIR-5b: row_esc_off[N+1] u32 (bits[31:29]=shift_r); Geo-4T: row_tail_off[N+1] u32
    uint32_t tail_off;         // offset 48: PAIR-5b: esc_bytes u8[] (+4B pad); Geo-4T: tail_u32 u32[] (+4B sentinel)
    uint32_t tail_count;       // offset 52: PAIR-5b: valid esc byte count; Geo-4T: valid tail_u32 word count (excl. sentinel)
    uint32_t flags;            // offset 56: bit0 = has_shift_r
    uint32_t _pad;             // offset 60
};
V41_STATIC_ASSERT(sizeof(DvMatrixHeader) == 64, "DvMatrixHeader must be 64 B");
V41_HOST_STATIC_ASSERT(alignof(DvMatrixHeader) == 64, "DvMatrixHeader align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<DvMatrixHeader>, "DvMatrixHeader standard-layout");

// 128 B (2 x 64 B cachelines) per-layer contiguous Dual-View slab directory stored at LayerWeightPtrs::_reserved[4].
struct V41_ALIGNAS(128) DvLayerSlabHeader {
    uint32_t magic;                  // offset  0: kDvLayerSlabMagic ("U6P1")
    uint32_t codec;                  // offset  4: DvCodecKind
    uint32_t total_bytes;            // offset  8: total slab bytes (sum of header + 128B-aligned matrices)
    uint32_t present_mask;           // offset 12: bitmask of populated DvMatrixSlot entries
    uint32_t slot_off[kDvSlotCount]; // offset 16..55: 128B-aligned byte offsets to DvMatrixHeader* (0 if absent)
    uint32_t _pad[18];               // offset 56..127
};
V41_STATIC_ASSERT(sizeof(DvLayerSlabHeader) == 128, "DvLayerSlabHeader must be 128 B");
V41_HOST_STATIC_ASSERT(alignof(DvLayerSlabHeader) == 128, "DvLayerSlabHeader align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<DvLayerSlabHeader>, "DvLayerSlabHeader standard-layout");

// Pack / unpack helpers for Geo-4T (u32) blk_hdr: s10:6 | s11:6 | s11b:6 | esc:8 | shift_r:3 | spare:3
inline uint32_t dv_pack_geo4t_hdr(uint32_t w_s10, uint32_t w_s11, uint32_t w_s11b, uint32_t w_esc, uint32_t shift_r) {
    return (w_s10 & 0x3Fu)
         | ((w_s11 & 0x3Fu) << 6)
         | ((w_s11b & 0x3Fu) << 12)
         | ((w_esc & 0xFFu) << 18)
         | ((shift_r & 0x7u) << kDvGeo4tShiftBit);
}
inline uint32_t dv_geo4t_hdr_s10(uint32_t h)     { return h & 0x3Fu; }
inline uint32_t dv_geo4t_hdr_s11(uint32_t h)     { return (h >> 6) & 0x3Fu; }
inline uint32_t dv_geo4t_hdr_s11b(uint32_t h)    { return (h >> 12) & 0x3Fu; }
inline uint32_t dv_geo4t_hdr_esc(uint32_t h)     { return (h >> 18) & 0xFFu; }
inline uint32_t dv_geo4t_hdr_shift_r(uint32_t h) { return (h >> kDvGeo4tShiftBit) & 0x7u; }

// ============================================================================
// 2. C++20 HOST PACKERS, ROUND-TRIP UNPACKERS & CONTIGUOUS SLAB BUILDER
// ============================================================================
#ifndef __METAL_VERSION__

#include <cstddef>
#include <string>
#include <vector>

namespace omlx::v41::codecs {

// Universal Core-5 31-entry LUT lookup helper (returns 0..30, or 31 on escape).
uint8_t pair5b_core5_lut_lookup(uint8_t e01_enc) noexcept;
uint8_t pair5b_core5_lut_byte(uint8_t c5) noexcept;

// Selects canonical PAIR-5b lanes_per_row: 8 (256-wt) for wq_b/idx_wqb/sh_w2, 32 (1024-wt) elsewhere.
uint32_t pair5b_lanes_for_slot(DvMatrixSlot slot, uint32_t k_cols) noexcept;

// ----------------------------------------------------------------------------
// Co-Finalist 1: PAIR-5b-256/1024 + shift_r (split-plane 4b+1b, (p,sub) esc_bytes)
// ----------------------------------------------------------------------------
struct Pair5bPacked {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint32_t lanes_per_row = 32; // 8 (256-wt) or 32 (1024-wt)
    uint32_t chunk_wts = 1024;
    uint32_t n_chunks = 0;

    std::vector<uint32_t> sm4;         // [N, K/8] trimmed row-strided (sign<<3 | mant3)
    std::vector<uint32_t> lo4;         // [N, n_chunks, lanes, 2] (uint2 per lane: 256 B/warp @ 32 lanes)
    std::vector<uint16_t> hi1;         // [N, n_chunks, lanes]    (uint16 per lane: 64 B/warp @ 32 lanes)
    std::vector<uint32_t> row_esc_off; // [N + 1]: bits[28:0]=byte offset, bits[31:29]=shift_r in [0..7]
    std::vector<uint8_t>  esc_bytes;   // (ch, p, sub) pair-step-major order + 4 B zero sentinel pad
    uint32_t valid_esc_bytes = 0;

    uint64_t payload_bytes() const noexcept;
};

// Packs raw FP8 [n_rows, k_cols] bytes into PAIR-5b-256/1024 + shift_r.
// Requires k_cols > 0, (k_cols % chunk_wts == 0), lanes_per_row in {8, 32}.
// If forced_shift_r >= 0 (in 0..7), forces that shift_r on every row (used by wraparound tests).
bool pack_dense_pair5b(
    const uint8_t* fp8_w,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t lanes_per_row,
    Pair5bPacked& out,
    int forced_shift_r = -1,
    std::string* err_out = nullptr);

// Bit-exact CPU unpack mirroring Metal 4.1 1-pass (masked) simd_ballot decode.
bool unpack_dense_pair5b(const Pair5bPacked& packed, uint8_t* out_fp8, std::string* err_out = nullptr);

// Serializes Pair5bPacked into a contiguous 128 B-aligned blob starting with DvMatrixHeader.
std::vector<uint8_t> serialize_pair5b_matrix(const Pair5bPacked& packed);

// Unpacks directly from serialized DvMatrixHeader blob (verifies offsets, magic, sentinel).
bool unpack_serialized_dv_matrix(const uint8_t* blob, size_t blob_bytes, uint8_t* out_fp8, std::string* err_out = nullptr);

// ----------------------------------------------------------------------------
// Co-Finalist 2: Trimmed SplitZip-Geo-4T (u32) + shift_r (+4 B zero sentinel)
// ----------------------------------------------------------------------------
struct Geo4tU32Packed {
    uint32_t n_rows = 0;
    uint32_t k_cols = 0;
    uint32_t n_blk = 0; // ceil(k_cols / 1024)

    std::vector<uint32_t> sm4;          // [N, K/8] trimmed row-strided (0% pad for K%32==0)
    std::vector<uint32_t> bm;           // [N, K/16] trimmed row-strided uint2(b0,b1) per 32 wts (0% pad!)
    std::vector<uint32_t> blk_hdr;      // [N, n_blk]: s10:6 | s11:6 | s11b:6 | esc:8 | shift_r:3
    std::vector<uint32_t> row_tail_off; // [N + 1] uint32_t word offsets into tail_u32
    std::vector<uint32_t> tail_u32;     // back-to-back s10|s11|s11b|esc words + 1 zero sentinel word (+4 B)
    uint32_t valid_tail_words = 0;

    uint64_t payload_bytes() const noexcept;
};

// Packs raw FP8 [n_rows, k_cols] bytes into trimmed SplitZip-Geo-4T (u32) + shift_r.
// Requires k_cols > 0 and (k_cols % 32 == 0). Handles partial final block (e.g. K=1280 -> al=8).
bool pack_dense_geo4t_u32(
    const uint8_t* fp8_w,
    uint32_t n_rows,
    uint32_t k_cols,
    Geo4tU32Packed& out,
    int forced_shift_r = -1,
    std::string* err_out = nullptr);

// Bit-exact CPU unpack mirroring Metal 4.1 gz_load_bits32 (b==0u) & esc_used==8 refill decode.
bool unpack_dense_geo4t_u32(const Geo4tU32Packed& packed, uint8_t* out_fp8, std::string* err_out = nullptr);

// Serializes Geo4tU32Packed into a contiguous 128 B-aligned blob starting with DvMatrixHeader.
std::vector<uint8_t> serialize_geo4t_u32_matrix(const Geo4tU32Packed& packed);

// ----------------------------------------------------------------------------
// Per-layer Contiguous Dual-View Slab Builder (1 ptr in LayerWeightPtrs::_reserved[4])
// ----------------------------------------------------------------------------
struct DvMatrixInput {
    DvMatrixSlot   slot = kDvSlotWqA;
    const uint8_t* fp8_w = nullptr;
    uint32_t       n_rows = 0;
    uint32_t       k_cols = 0;
};

bool build_layer_dualview_slab(
    DvCodecKind codec,
    const DvMatrixInput* inputs,
    size_t num_inputs,
    std::vector<uint8_t>& slab_out,
    std::string* err_out = nullptr);

// Returns exact byte offset of `slot` within `slab`, or 0 if absent.
uint32_t dualview_slab_slot_offset(const uint8_t* slab, size_t slab_bytes, DvMatrixSlot slot) noexcept;

// Verifies 0 bit diffs for every populated matrix inside a serialized layer Dual-View slab.
bool verify_layer_dualview_slab_exact(
    const uint8_t* slab,
    size_t slab_bytes,
    const DvMatrixInput* inputs,
    size_t num_inputs,
    size_t* out_total_diffs = nullptr,
    std::string* err_out = nullptr);

} // namespace omlx::v41::codecs

#endif // !__METAL_VERSION__
