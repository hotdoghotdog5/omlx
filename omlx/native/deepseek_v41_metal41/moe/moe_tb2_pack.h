// SPDX-License-Identifier: MIT
// Campaign UP-6 Track B Opt-In Pillar UP6-TB2 (STRICTLY OFF BY DEFAULT):
//   - P11-7b (--opt-in-moe-p11-7b): 11-level Lloyd-Max, 7 b/2 wts, BK=256 7xuint4 (112 B/row),
//     57-CL B2 super-tile (7,296 B = 128 B scales + 64 * 112 B), -31.641 GiB all-B2 (-12.308%).
//     Selectable simd_shuffle(kP11_lut, q/r) (0 ldc / 0 smem / 0 bank conflicts) vs
//     constant half2 kP11Pair[128] (512 B LUT, free spare codes 121..127).
//   - P12-11b (--opt-in-moe-p12-11b-mid): Zero-Stitch 60-CL Split-Plane (7,680 B exact, 16 B-aligned):
//     1 CL (128 B) B2 scales + 4 CLs (512 B = 32 uint4) raw exact 4-bit FP4 leftovers (2/g32) +
//     55 CLs (7,040 B = 40 * 11 uint4) 5,120 x 11-bit triplets (10/g32).
//     Odd/even sign-alternated asymmetric 12-level codebook (23.421 dB base, 25.565 dB w/ 320 spares).
//     -21.234 GB (-19.775 GiB, -7.692%) 40L / -11.325 GB (-4.103%) mid-W13 (L4..L35 W1/W3).
//   - PO-D2-5: minimal magic-mul (c * 1821u) >> 18u for /144 (NEVER buggy (c * 456u) >> 16u!),
//     (c * 683u) >> 13u minimal for /12 (alt 2731u >> 15u), (c * 187u) >> 11u for /11,
//     with mandatory spare-code OOB guards (c >= 121u, c >= 1728u) and 0 <= d2, d1, d0 <= 11.
// Dual-compiled by C++20 Host and MSL 4.1 (MTLLanguageVersion4_1).

#pragma once

#include "../include/v41_metal41_abi.h"
#include "moe_c4_b2_pack.h"

// ============================================================================
// 1. SHARED C++20 / MSL 4.1 CONSTANTS, CODEBOOKS & PO-D2-5 MAGIC-MUL HELPERS
// ============================================================================

// P11-7b geometry (BK=256 7xuint4 = 112 B/row; 57-CL B2 super-tile = 7,296 B exact)
V41_CONSTEXPR uint32_t kTb2P11Levels          = 11u;
V41_CONSTEXPR uint32_t kTb2P11ValidPairs      = 121u;   // 11 * 11
V41_CONSTEXPR uint32_t kTb2P11TotalPairs      = 128u;   // 2^7 (codes 121..127 = spare exact E2M1 pairs)
V41_CONSTEXPR uint32_t kTb2P11SpareCount      = 7u;
V41_CONSTEXPR uint32_t kTb2P11G32Bytes        = 14u;    // 16 pairs * 7 bits = 112 bits = 14 B
V41_CONSTEXPR uint32_t kTb2P11Bk256U4         = 7u;     // 7 * 16 B = 112 B = 8 g32 = 256 wts
V41_CONSTEXPR uint32_t kTb2P11Bk256Bytes      = 112u;
V41_CONSTEXPR uint32_t kTb2P11Bk256U32        = 28u;
V41_CONSTEXPR uint32_t kTb2P11SuperTileRows   = 64u;    // W13: 32 W1 + 32 W3; W2: 64 rows
V41_CONSTEXPR uint32_t kTb2P11ScaleBytes      = 128u;   // 1 CL B2 2-bit scales
V41_CONSTEXPR uint32_t kTb2P11DataBytes       = 7168u;  // 56 CLs = 64 * 112 B = 512 * 14 B
V41_CONSTEXPR uint32_t kTb2P11SuperTileBytes  = 7296u;  // 57 CLs exact
V41_CONSTEXPR uint32_t kTb2P11SuperTileU32    = 1824u;  // 7,296 / 4

// P12-11b Zero-Stitch 60-CL Split-Plane geometry (7,680 B exact, all planes 128 B & 16 B aligned)
V41_CONSTEXPR uint32_t kTb2P12Levels          = 12u;
V41_CONSTEXPR uint32_t kTb2P12ValidTriplets   = 1728u;  // 12^3
V41_CONSTEXPR uint32_t kTb2P12TotalTriplets   = 2048u;  // 2^11 (codes 1728..2047 = 320 spare triplets)
V41_CONSTEXPR uint32_t kTb2P12SpareCount      = 320u;
V41_CONSTEXPR uint32_t kTb2P12ScaleBytes      = 128u;   // Plane 0: 1 CL (128 B) B2 2-bit scales
V41_CONSTEXPR uint32_t kTb2P12LeftoverOff     = 128u;
V41_CONSTEXPR uint32_t kTb2P12LeftoverBytes   = 512u;   // Plane 1: 4 CLs = 32 uint4 (512 g32 * 2 raw FP4 nibbles)
V41_CONSTEXPR uint32_t kTb2P12TripletOff      = 640u;
V41_CONSTEXPR uint32_t kTb2P12TripletBytes    = 7040u;  // Plane 2: 55 CLs = 40 * 11 uint4 (5,120 * 11-bit triplets)
V41_CONSTEXPR uint32_t kTb2P12TripletU32      = 1760u;  // 7,040 / 4
V41_CONSTEXPR uint32_t kTb2P12TripletsPerRow  = 80u;    // 8 g32 * 10 triplets/g32 (880 b = 110 B)
V41_CONSTEXPR uint32_t kTb2P12RowTripletBits  = 880u;
V41_CONSTEXPR uint32_t kTb2P12ChunkTriplets   = 128u;   // 128 * 11 b = 1,408 b = 176 B = 11 uint4
V41_CONSTEXPR uint32_t kTb2P12ChunkCount      = 40u;    // 40 * 176 B = 7,040 B
V41_CONSTEXPR uint32_t kTb2P12ChunkBytes      = 176u;
V41_CONSTEXPR uint32_t kTb2P12SuperTileBytes  = 7680u;  // 60 CLs exact = 128 + 512 + 7,040
V41_CONSTEXPR uint32_t kTb2P12SuperTileU32    = 1920u;  // 7,680 / 4

// mid-W13 layer range (32 layers: L4..L35 W1/W3, saving -11.325 GB / -4.103%)
V41_CONSTEXPR uint32_t kTb2MidW13FirstLayer   = 4u;
V41_CONSTEXPR uint32_t kTb2MidW13LastLayer    = 35u;

// PO-D2-5 exact magic-mul division constants (RT2-D2 exhaustively verified 0/2,048 fails)
V41_CONSTEXPR uint32_t kTb2Div11Mult          = 187u;   // (c * 187u) >> 11u exact on [0..120], first_fail=230
V41_CONSTEXPR uint32_t kTb2Div11Shift         = 11u;
V41_CONSTEXPR uint32_t kTb2Div12MinMult       = 683u;   // (c * 683u) >> 13u minimal exact on [0..2047], first_fail=2051
V41_CONSTEXPR uint32_t kTb2Div12MinShift      = 13u;
V41_CONSTEXPR uint32_t kTb2Div12AltMult       = 2731u;  // (c * 2731u) >> 15u exact on [0..2047], first_fail=8195
V41_CONSTEXPR uint32_t kTb2Div12AltShift      = 15u;
V41_CONSTEXPR uint32_t kTb2Div144MinMult      = 1821u;  // (c * 1821u) >> 18u minimal exact on [0..2047], first_fail=3311
V41_CONSTEXPR uint32_t kTb2Div144MinShift     = 18u;

V41_STATIC_ASSERT(kTb2P11Bk256U4 * 16u == kTb2P11Bk256Bytes, "P11-7b BK=256 must be 7 x uint4 = 112 B");
V41_STATIC_ASSERT(kTb2P11Bk256Bytes % 16u == 0u, "P11-7b BK=256 must be 16 B aligned");
V41_STATIC_ASSERT(kTb2P11ScaleBytes + kTb2P11DataBytes == kTb2P11SuperTileBytes, "P11-7b super-tile sum mismatch");
V41_STATIC_ASSERT(kTb2P11SuperTileBytes == 57u * 128u, "P11-7b super-tile must be 57 CLs exact");
V41_STATIC_ASSERT(kTb2P11SuperTileRows * kTb2P11Bk256Bytes == kTb2P11DataBytes, "P11-7b 64 * 112 B must equal 7,168 B");
V41_STATIC_ASSERT(kTb2P12ScaleBytes + kTb2P12LeftoverBytes + kTb2P12TripletBytes == kTb2P12SuperTileBytes,
                  "P12-11b 60-CL split-plane sum mismatch");
V41_STATIC_ASSERT(kTb2P12SuperTileBytes == 60u * 128u, "P12-11b super-tile must be 60 CLs exact (7,680 B)");
V41_STATIC_ASSERT(kTb2P12LeftoverBytes == 32u * 16u, "P12-11b leftover plane must be 32 x uint4 (4 CLs)");
V41_STATIC_ASSERT(kTb2P12TripletBytes == 40u * 11u * 16u, "P12-11b triplet plane must be 40 x 11 x uint4 (55 CLs)");
V41_STATIC_ASSERT(kTb2P12ChunkCount * kTb2P12ChunkBytes == kTb2P12TripletBytes, "P12-11b chunk geometry mismatch");
V41_STATIC_ASSERT(kTb2P12SuperTileBytes % 16u == 0u && kTb2P12LeftoverOff % 16u == 0u && kTb2P12TripletOff % 16u == 0u,
                  "P12-11b all planes must be 16 B aligned");
V41_STATIC_ASSERT(kTb2P12ValidTriplets + kTb2P12SpareCount == kTb2P12TotalTriplets, "P12-11b spare triplet count mismatch");
V41_STATIC_ASSERT(kTb2P11ValidPairs + kTb2P11SpareCount == kTb2P11TotalPairs, "P11-7b spare pair count mismatch");

// ----------------------------------------------------------------------------
// PO-D2-5 Guarded Integer Magic-Mul Unpackers (single source of truth)
// ----------------------------------------------------------------------------
inline bool tb2_is_mid_w13_layer(uint32_t layer_idx) {
    return (layer_idx >= kTb2MidW13FirstLayer) && (layer_idx <= kTb2MidW13LastLayer);
}

inline bool tb2_p11_is_spare(uint32_t c) {
    return c >= kTb2P11ValidPairs;
}

inline bool tb2_p12_is_spare(uint32_t c) {
    return c >= kTb2P12ValidTriplets;
}

#ifdef __METAL_VERSION__
// Metal 4.1 versions using `thread` address-space qualifiers
inline bool tb2_p11_unpack_pair_guarded(uint c, thread uint& q, thread uint& r) {
    if (c >= kTb2P11ValidPairs) {
        q = 0u;
        r = 0u;
        return false; // OOB guard: c in [121..127] MUST route to spare-pair LUT!
    }
    q = (c * kTb2Div11Mult) >> kTb2Div11Shift;
    r = c - q * 11u;
    return true;
}

inline bool tb2_p12_unpack_triplet_guarded(uint c, thread uint& d2, thread uint& d1, thread uint& d0) {
    if (c >= kTb2P12ValidTriplets) {
        d2 = 0u;
        d1 = 0u;
        d0 = 0u;
        return false; // OOB guard: c in [1728..2047] MUST route to spare-triplet LUT!
    }
    d2 = (c * kTb2Div144MinMult) >> kTb2Div144MinShift; // PO-D2-5 minimal exact (NEVER 456u >> 16u!)
    const uint rem = c - d2 * 144u;
    d1 = (rem * kTb2Div12MinMult) >> kTb2Div12MinShift; // PO-D2-5 minimal exact /12
    d0 = rem - d1 * 12u;
    return true;
}

// Constant real-1214 Lloyd-Max codebooks & 512 B pair LUT for Metal 4.1 shaders
constant float kTb2P11ScalarLut[11] = {
    -6.0f, -4.0f, -2.426f, -1.162f, -0.5f, 0.0f, 0.5f, 1.162f, 2.426f, 4.0f, 6.0f
};

// Odd/even sign-alternated asymmetric real-1214 L15.w2 12-level codebook (23.421 dB split-plane base,
// 25.565 dB w/ 320 spare triplets; even index: +lut[d], odd index: -lut[11 - d]).
constant float kTb2P12AsymScalarLut[12] = {
    -6.0f, -4.0f, -3.0f, -1.8184f, -1.0f, -0.1865f, 0.5f, 1.0f, 1.8182f, 3.0f, 4.0f, 6.0f
};

// Exact 512 B constant half2[128] pair LUT (codes 0..120 = kTb2P11ScalarLut pairs; 121..127 = top-7 E2M1 spares)
constant uint kTb2P11PairH2Bits[128] = {
    0xc600c600u, 0xc400c600u, 0xc0dac600u, 0xbca6c600u, 0xb800c600u, 0x0000c600u, 0x3800c600u, 0x3ca6c600u,
    0x40dac600u, 0x4400c600u, 0x4600c600u, 0xc600c400u, 0xc400c400u, 0xc0dac400u, 0xbca6c400u, 0xb800c400u,
    0x0000c400u, 0x3800c400u, 0x3ca6c400u, 0x40dac400u, 0x4400c400u, 0x4600c400u, 0xc600c0dau, 0xc400c0dau,
    0xc0dac0dau, 0xbca6c0dau, 0xb800c0dau, 0x0000c0dau, 0x3800c0dau, 0x3ca6c0dau, 0x40dac0dau, 0x4400c0dau,
    0x4600c0dau, 0xc600bca6u, 0xc400bca6u, 0xc0dabca6u, 0xbca6bca6u, 0xb800bca6u, 0x0000bca6u, 0x3800bca6u,
    0x3ca6bca6u, 0x40dabca6u, 0x4400bca6u, 0x4600bca6u, 0xc600b800u, 0xc400b800u, 0xc0dab800u, 0xbca6b800u,
    0xb800b800u, 0x0000b800u, 0x3800b800u, 0x3ca6b800u, 0x40dab800u, 0x4400b800u, 0x4600b800u, 0xc6000000u,
    0xc4000000u, 0xc0da0000u, 0xbca60000u, 0xb8000000u, 0x00000000u, 0x38000000u, 0x3ca60000u, 0x40da0000u,
    0x44000000u, 0x46000000u, 0xc6003800u, 0xc4003800u, 0xc0da3800u, 0xbca63800u, 0xb8003800u, 0x00003800u,
    0x38003800u, 0x3ca63800u, 0x40da3800u, 0x44003800u, 0x46003800u, 0xc6003ca6u, 0xc4003ca6u, 0xc0da3ca6u,
    0xbca63ca6u, 0xb8003ca6u, 0x00003ca6u, 0x38003ca6u, 0x3ca63ca6u, 0x40da3ca6u, 0x44003ca6u, 0x46003ca6u,
    0xc60040dau, 0xc40040dau, 0xc0da40dau, 0xbca640dau, 0xb80040dau, 0x000040dau, 0x380040dau, 0x3ca640dau,
    0x40da40dau, 0x440040dau, 0x460040dau, 0xc6004400u, 0xc4004400u, 0xc0da4400u, 0xbca64400u, 0xb8004400u,
    0x00004400u, 0x38004400u, 0x3ca64400u, 0x40da4400u, 0x44004400u, 0x46004400u, 0xc6004600u, 0xc4004600u,
    0xc0da4600u, 0xbca64600u, 0xb8004600u, 0x00004600u, 0x38004600u, 0x3ca64600u, 0x40da4600u, 0x44004600u,
    0x46004600u, 0xc200c200u, 0x4200c200u, 0x42004200u, 0xc2004200u, 0x4000c200u, 0xc200c000u, 0x4200c000u,
};

#else // !__METAL_VERSION__

#include <cstddef>
#include <cstdint>
#include <vector>

inline bool tb2_p11_unpack_pair_guarded(uint32_t c, uint32_t& q, uint32_t& r) {
    if (c >= kTb2P11ValidPairs) {
        q = 0u;
        r = 0u;
        return false; // OOB guard: c in [121..127] MUST route to spare-pair LUT!
    }
    q = (c * kTb2Div11Mult) >> kTb2Div11Shift;
    r = c - q * 11u;
    return true;
}

inline bool tb2_p12_unpack_triplet_guarded(uint32_t c, uint32_t& d2, uint32_t& d1, uint32_t& d0) {
    if (c >= kTb2P12ValidTriplets) {
        d2 = 0u;
        d1 = 0u;
        d0 = 0u;
        return false; // OOB guard: c in [1728..2047] MUST route to spare-triplet LUT!
    }
    d2 = (c * kTb2Div144MinMult) >> kTb2Div144MinShift; // PO-D2-5 minimal exact (NEVER 456u >> 16u!)
    const uint32_t rem = c - d2 * 144u;
    d1 = (rem * kTb2Div12MinMult) >> kTb2Div12MinShift; // PO-D2-5 minimal exact /12
    d0 = rem - d1 * 12u;
    return true;
}

inline bool tb2_p12_unpack_triplet_cascaded_guarded(uint32_t c, uint32_t& d2, uint32_t& d1, uint32_t& d0) {
    if (c >= kTb2P12ValidTriplets) {
        d2 = 0u;
        d1 = 0u;
        d0 = 0u;
        return false;
    }
    const uint32_t q1 = (c * kTb2Div12MinMult) >> kTb2Div12MinShift;
    d0 = c - q1 * 12u;
    d2 = (q1 * kTb2Div12MinMult) >> kTb2Div12MinShift;
    d1 = q1 - d2 * 12u;
    return true;
}

namespace omlx::v41::moe {

// Real-1214 Lloyd-Max 11-level symmetric codebook (P11-7b)
inline constexpr float kP11ScalarLut[11] = {
    -6.0f, -4.0f, -2.426f, -1.162f, -0.5f, 0.0f, 0.5f, 1.162f, 2.426f, 4.0f, 6.0f
};

// Top-7 spare exact E2M1 pairs (codes 121..127; canonical nibble indices 0..15)
// (-3,-3), (-3,+3), (+3,+3), (+3,-3), (-3,+2), (-2,-3), (-2,+3)
inline constexpr uint8_t kP11SparePairNibbles[7][2] = {
    {13u, 13u}, {13u, 5u}, {5u, 5u}, {5u, 13u}, {13u, 4u}, {12u, 13u}, {12u, 5u}
};

// Odd/even sign-alternated asymmetric real-1214 12-level codebook (P12-11b)
// Even weight index (k & 1) == 0: +kP12AsymScalarLut[d]
// Odd  weight index (k & 1) == 1: -kP12AsymScalarLut[11 - d]
inline constexpr float kP12AsymScalarLut[12] = {
    -6.0f, -4.0f, -3.0f, -1.8184f, -1.0f, -0.1865f, 0.5f, 1.0f, 1.8182f, 3.0f, 4.0f, 6.0f
};

// Exact FP4 E2M1 decode table (matches OCP MX E2M1 nibble 0..15)
inline constexpr float kFp4E2m1Table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact 512 B packed half2[128] LUT bits (shared bit-for-bit with MSL kTb2P11PairH2Bits)
inline constexpr uint32_t kP11PairH2Bits[128] = {
    0xc600c600u, 0xc400c600u, 0xc0dac600u, 0xbca6c600u, 0xb800c600u, 0x0000c600u, 0x3800c600u, 0x3ca6c600u,
    0x40dac600u, 0x4400c600u, 0x4600c600u, 0xc600c400u, 0xc400c400u, 0xc0dac400u, 0xbca6c400u, 0xb800c400u,
    0x0000c400u, 0x3800c400u, 0x3ca6c400u, 0x40dac400u, 0x4400c400u, 0x4600c400u, 0xc600c0dau, 0xc400c0dau,
    0xc0dac0dau, 0xbca6c0dau, 0xb800c0dau, 0x0000c0dau, 0x3800c0dau, 0x3ca6c0dau, 0x40dac0dau, 0x4400c0dau,
    0x4600c0dau, 0xc600bca6u, 0xc400bca6u, 0xc0dabca6u, 0xbca6bca6u, 0xb800bca6u, 0x0000bca6u, 0x3800bca6u,
    0x3ca6bca6u, 0x40dabca6u, 0x4400bca6u, 0x4600bca6u, 0xc600b800u, 0xc400b800u, 0xc0dab800u, 0xbca6b800u,
    0xb800b800u, 0x0000b800u, 0x3800b800u, 0x3ca6b800u, 0x40dab800u, 0x4400b800u, 0x4600b800u, 0xc6000000u,
    0xc4000000u, 0xc0da0000u, 0xbca60000u, 0xb8000000u, 0x00000000u, 0x38000000u, 0x3ca60000u, 0x40da0000u,
    0x44000000u, 0x46000000u, 0xc6003800u, 0xc4003800u, 0xc0da3800u, 0xbca63800u, 0xb8003800u, 0x00003800u,
    0x38003800u, 0x3ca63800u, 0x40da3800u, 0x44003800u, 0x46003800u, 0xc6003ca6u, 0xc4003ca6u, 0xc0da3ca6u,
    0xbca63ca6u, 0xb8003ca6u, 0x00003ca6u, 0x38003ca6u, 0x3ca63ca6u, 0x40da3ca6u, 0x44003ca6u, 0x46003ca6u,
    0xc60040dau, 0xc40040dau, 0xc0da40dau, 0xbca640dau, 0xb80040dau, 0x000040dau, 0x380040dau, 0x3ca640dau,
    0x40da40dau, 0x440040dau, 0x460040dau, 0xc6004400u, 0xc4004400u, 0xc0da4400u, 0xbca64400u, 0xb8004400u,
    0x00004400u, 0x38004400u, 0x3ca64400u, 0x40da4400u, 0x44004400u, 0x46004400u, 0xc6004600u, 0xc4004600u,
    0xc0da4600u, 0xbca64600u, 0xb8004600u, 0x00004600u, 0x38004600u, 0x3ca64600u, 0x40da4600u, 0x44004600u,
    0x46004600u, 0xc200c200u, 0x4200c200u, 0x42004200u, 0xc2004200u, 0x4000c200u, 0xc200c000u, 0x4200c000u,
};

// Packed byte sizes for TB2 formats
inline size_t w13_p11_7b_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W13Nt * kP3B2W13SuperKt * kTb2P11SuperTileBytes;
}
inline size_t w2_p11_7b_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W2_64Nt * kP3B2W2SuperKt * kTb2P11SuperTileBytes;
}
inline size_t w13_p12_60cl_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W13Nt * kP3B2W13SuperKt * kTb2P12SuperTileBytes;
}
inline size_t w2_p12_60cl_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W2_64Nt * kP3B2W2SuperKt * kTb2P12SuperTileBytes;
}

// Exhaustive PO-D2-5 self-check across [0..127] (/11) and [0..2047] (/144, /12, bijections, OOB guards).
bool verify_po_d2_5_exhaustive();

// Deterministic builder for canonical 320 high-error missing E2M1 triplets (for codes 1728..2047).
// Each entry stores 3 E2M1 nibble indices (0..15) in out_nibs[i * 3 + {0, 1, 2}].
void build_default_p12_spare_triplets(uint8_t out_nibs[kTb2P12SpareCount * 3u]);

// ----------------------------------------------------------------------------
// P11-7b group-32 (14 B) & BK=256 (112 B = 7 x uint4) packers/unpackers
// ----------------------------------------------------------------------------
void pack_p11_7b_g32(
    const uint8_t fp4_16B[16],
    uint8_t out_14B[14],
    bool use_spare_codes = true);

void unpack_p11_7b_g32(
    const uint8_t in_14B[14],
    float out_32f[32],
    bool use_spare_codes = true);

void pack_p11_7b_bk256(
    const uint8_t fp4_128B[128],
    uint8_t out_112B[112],
    bool use_spare_codes = true);

void unpack_p11_7b_bk256(
    const uint8_t in_112B[112],
    float out_256f[256],
    bool use_spare_codes = true);

// Tensor-level P11-7b B2 super-tile (7,296 B = 57 CLs exact) packers & unpackers
// Returns B2 escape count written into out_csr_blob (exact 14S2 sparse directory).
uint64_t pack_w13_p11_7b(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    bool use_spare_codes = true,
    uint32_t num_threads = 0);

uint64_t pack_w2_p11_7b(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    bool use_spare_codes = true,
    uint32_t num_threads = 0);

void unpack_w13_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    bool use_spare_codes = true);

void unpack_w2_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    bool use_spare_codes = true);

// ----------------------------------------------------------------------------
// P12-11b Zero-Stitch 60-CL Split-Plane (7,680 B exact) packers & unpackers
//   Plane 0 (bytes 0..127,    1 CL) : B2 2-bit UE8M0 scales
//   Plane 1 (bytes 128..639,  4 CL) : 32 uint4 raw exact 4-bit FP4 leftovers (2/g32, w30 & w31)
//   Plane 2 (bytes 640..7679, 55 CL): 40 * 11 uint4 = 5,120 x 11-bit triplets (10/g32, w0..w29)
// ----------------------------------------------------------------------------
void pack_p12_60cl_supertile(
    const uint8_t scales_128B[128],
    const uint8_t fp4_rows_64x128B[64u * 128u],
    uint8_t out_7680B[kTb2P12SuperTileBytes],
    const uint8_t* spare_320_nibs = nullptr);

void unpack_p12_60cl_supertile_unscaled(
    const uint8_t in_7680B[kTb2P12SuperTileBytes],
    float out_64x256f[64u * 256u],
    const uint8_t* spare_320_nibs = nullptr);

uint64_t pack_w13_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    const uint8_t* spare_320_nibs = nullptr,
    uint32_t num_threads = 0);

uint64_t pack_w2_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    const uint8_t* spare_320_nibs = nullptr,
    uint32_t num_threads = 0);

void unpack_w13_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    const uint8_t* spare_320_nibs = nullptr);

void unpack_w2_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    const uint8_t* spare_320_nibs = nullptr);

} // namespace omlx::v41::moe

#endif // !__METAL_VERSION__
