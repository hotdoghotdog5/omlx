// SPDX-License-Identifier: MIT
// Canonical OCP MX (UE8M0 / E4M3FN / E2M1) & DeepSeek-V4.1 Act-Quant Common MSL 4.1 Header
// Single Source of Truth shared across ALL 8 Metal 4.1 shaders (p1..p8).
//
// Invariants enforced:
//   1. Exact OCP MX UE8M0 decoder:
//        sc == 0x00 -> 2^-127 (0x00400000, NEVER 0.0f!)
//        sc == 0xFF -> qNaN   (0x7FC00000, NEVER +Inf!)
//        else       -> 2^(sc - 127)
//   2. Exact OCP MX E4M3FN decoder:
//        (b & 0x7F) == 0x7F -> qNaN (0x7FC00000 | sign)
//        subnormals         -> exact float(m) * 2^-9 (immune to FTZ)
//        -0.0 (0x80)        -> -0.0f (0x80000000)
//   3. Clamped UE8M0 act_quant scale exponent: clamp(e, -126, 127) (safe on Inf/NaN/0).
//   4. Uniform BF16 act_quant rounding (`v41_round_e4m3_act_quant*`):
//        Exact activation.py:27 sign() (-0.0f -> +0.0f / 0x0000), honoring locked Pillars v3
//        Pillar 6 & Pillar 8 across ALL 6 BF16 act_quant shaders (p1, p2, p3, p4, p6, p8).
//   5. Packed FP8/FP4 byte/nibble encoders (`v41_f32_to_fp8_e4m3fn`, `v41_f32_to_fp4_e2m1`):
//        Sign-preserving -0.0f (0x80 / 0x8 via `as_type<uint32_t>(x) & 0x80000000u`), matching
//        formal/z3/03_fp8_fp4_negzero_and_nan.smt2 across p1 KV packing & p8 win_ring packing.

#pragma once

#ifndef V41_OCP_MX_COMMON_H
#define V41_OCP_MX_COMMON_H

#ifdef __METAL_VERSION__

#include <metal_stdlib>

// 1. Fast 1-cycle branchless OCP MX UE8M0 -> FP32 constant-cache LUT (1 KiB)
//    Bit-exact: 0x00 -> 0x00400000u (2^-127), 0x01..0xFE -> sc << 23, 0xFF -> 0x7FC00000u (+qNaN)
constant uint32_t kV41Ue8m0Bits[256] = {
    0x00400000u, 0x00800000u, 0x01000000u, 0x01800000u, 0x02000000u, 0x02800000u, 0x03000000u, 0x03800000u,
    0x04000000u, 0x04800000u, 0x05000000u, 0x05800000u, 0x06000000u, 0x06800000u, 0x07000000u, 0x07800000u,
    0x08000000u, 0x08800000u, 0x09000000u, 0x09800000u, 0x0A000000u, 0x0A800000u, 0x0B000000u, 0x0B800000u,
    0x0C000000u, 0x0C800000u, 0x0D000000u, 0x0D800000u, 0x0E000000u, 0x0E800000u, 0x0F000000u, 0x0F800000u,
    0x10000000u, 0x10800000u, 0x11000000u, 0x11800000u, 0x12000000u, 0x12800000u, 0x13000000u, 0x13800000u,
    0x14000000u, 0x14800000u, 0x15000000u, 0x15800000u, 0x16000000u, 0x16800000u, 0x17000000u, 0x17800000u,
    0x18000000u, 0x18800000u, 0x19000000u, 0x19800000u, 0x1A000000u, 0x1A800000u, 0x1B000000u, 0x1B800000u,
    0x1C000000u, 0x1C800000u, 0x1D000000u, 0x1D800000u, 0x1E000000u, 0x1E800000u, 0x1F000000u, 0x1F800000u,
    0x20000000u, 0x20800000u, 0x21000000u, 0x21800000u, 0x22000000u, 0x22800000u, 0x23000000u, 0x23800000u,
    0x24000000u, 0x24800000u, 0x25000000u, 0x25800000u, 0x26000000u, 0x26800000u, 0x27000000u, 0x27800000u,
    0x28000000u, 0x28800000u, 0x29000000u, 0x29800000u, 0x2A000000u, 0x2A800000u, 0x2B000000u, 0x2B800000u,
    0x2C000000u, 0x2C800000u, 0x2D000000u, 0x2D800000u, 0x2E000000u, 0x2E800000u, 0x2F000000u, 0x2F800000u,
    0x30000000u, 0x30800000u, 0x31000000u, 0x31800000u, 0x32000000u, 0x32800000u, 0x33000000u, 0x33800000u,
    0x34000000u, 0x34800000u, 0x35000000u, 0x35800000u, 0x36000000u, 0x36800000u, 0x37000000u, 0x37800000u,
    0x38000000u, 0x38800000u, 0x39000000u, 0x39800000u, 0x3A000000u, 0x3A800000u, 0x3B000000u, 0x3B800000u,
    0x3C000000u, 0x3C800000u, 0x3D000000u, 0x3D800000u, 0x3E000000u, 0x3E800000u, 0x3F000000u, 0x3F800000u,
    0x40000000u, 0x40800000u, 0x41000000u, 0x41800000u, 0x42000000u, 0x42800000u, 0x43000000u, 0x43800000u,
    0x44000000u, 0x44800000u, 0x45000000u, 0x45800000u, 0x46000000u, 0x46800000u, 0x47000000u, 0x47800000u,
    0x48000000u, 0x48800000u, 0x49000000u, 0x49800000u, 0x4A000000u, 0x4A800000u, 0x4B000000u, 0x4B800000u,
    0x4C000000u, 0x4C800000u, 0x4D000000u, 0x4D800000u, 0x4E000000u, 0x4E800000u, 0x4F000000u, 0x4F800000u,
    0x50000000u, 0x50800000u, 0x51000000u, 0x51800000u, 0x52000000u, 0x52800000u, 0x53000000u, 0x53800000u,
    0x54000000u, 0x54800000u, 0x55000000u, 0x55800000u, 0x56000000u, 0x56800000u, 0x57000000u, 0x57800000u,
    0x58000000u, 0x58800000u, 0x59000000u, 0x59800000u, 0x5A000000u, 0x5A800000u, 0x5B000000u, 0x5B800000u,
    0x5C000000u, 0x5C800000u, 0x5D000000u, 0x5D800000u, 0x5E000000u, 0x5E800000u, 0x5F000000u, 0x5F800000u,
    0x60000000u, 0x60800000u, 0x61000000u, 0x61800000u, 0x62000000u, 0x62800000u, 0x63000000u, 0x63800000u,
    0x64000000u, 0x64800000u, 0x65000000u, 0x65800000u, 0x66000000u, 0x66800000u, 0x67000000u, 0x67800000u,
    0x68000000u, 0x68800000u, 0x69000000u, 0x69800000u, 0x6A000000u, 0x6A800000u, 0x6B000000u, 0x6B800000u,
    0x6C000000u, 0x6C800000u, 0x6D000000u, 0x6D800000u, 0x6E000000u, 0x6E800000u, 0x6F000000u, 0x6F800000u,
    0x70000000u, 0x70800000u, 0x71000000u, 0x71800000u, 0x72000000u, 0x72800000u, 0x73000000u, 0x73800000u,
    0x74000000u, 0x74800000u, 0x75000000u, 0x75800000u, 0x76000000u, 0x76800000u, 0x77000000u, 0x77800000u,
    0x78000000u, 0x78800000u, 0x79000000u, 0x79800000u, 0x7A000000u, 0x7A800000u, 0x7B000000u, 0x7B800000u,
    0x7C000000u, 0x7C800000u, 0x7D000000u, 0x7D800000u, 0x7E000000u, 0x7E800000u, 0x7F000000u, 0x7FC00000u
};

static inline float v41_ue8m0_to_f32(uint8_t sc) {
    return as_type<float>(kV41Ue8m0Bits[sc]);
}

// 2. Fast 1-cycle branchless OCP MX E4M3FN -> FP32 constant-cache LUT (1 KiB)
//    Bit-exact: 0x00 -> +0.0f, 0x80 -> -0.0f, 0x7F -> +qNaN, 0xFF -> -qNaN, subnormals exact +-m*2^-9
constant uint32_t kV41E4m3fnBits[256] = {
    0x00000000u, 0x3B000000u, 0x3B800000u, 0x3BC00000u, 0x3C000000u, 0x3C200000u, 0x3C400000u, 0x3C600000u,
    0x3C800000u, 0x3C900000u, 0x3CA00000u, 0x3CB00000u, 0x3CC00000u, 0x3CD00000u, 0x3CE00000u, 0x3CF00000u,
    0x3D000000u, 0x3D100000u, 0x3D200000u, 0x3D300000u, 0x3D400000u, 0x3D500000u, 0x3D600000u, 0x3D700000u,
    0x3D800000u, 0x3D900000u, 0x3DA00000u, 0x3DB00000u, 0x3DC00000u, 0x3DD00000u, 0x3DE00000u, 0x3DF00000u,
    0x3E000000u, 0x3E100000u, 0x3E200000u, 0x3E300000u, 0x3E400000u, 0x3E500000u, 0x3E600000u, 0x3E700000u,
    0x3E800000u, 0x3E900000u, 0x3EA00000u, 0x3EB00000u, 0x3EC00000u, 0x3ED00000u, 0x3EE00000u, 0x3EF00000u,
    0x3F000000u, 0x3F100000u, 0x3F200000u, 0x3F300000u, 0x3F400000u, 0x3F500000u, 0x3F600000u, 0x3F700000u,
    0x3F800000u, 0x3F900000u, 0x3FA00000u, 0x3FB00000u, 0x3FC00000u, 0x3FD00000u, 0x3FE00000u, 0x3FF00000u,
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
    0x40800000u, 0x40900000u, 0x40A00000u, 0x40B00000u, 0x40C00000u, 0x40D00000u, 0x40E00000u, 0x40F00000u,
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
    0x41800000u, 0x41900000u, 0x41A00000u, 0x41B00000u, 0x41C00000u, 0x41D00000u, 0x41E00000u, 0x41F00000u,
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
    0x42800000u, 0x42900000u, 0x42A00000u, 0x42B00000u, 0x42C00000u, 0x42D00000u, 0x42E00000u, 0x42F00000u,
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
    0x43800000u, 0x43900000u, 0x43A00000u, 0x43B00000u, 0x43C00000u, 0x43D00000u, 0x43E00000u, 0x7FC00000u,
    0x80000000u, 0xBB000000u, 0xBB800000u, 0xBBC00000u, 0xBC000000u, 0xBC200000u, 0xBC400000u, 0xBC600000u,
    0xBC800000u, 0xBC900000u, 0xBCA00000u, 0xBCB00000u, 0xBCC00000u, 0xBCD00000u, 0xBCE00000u, 0xBCF00000u,
    0xBD000000u, 0xBD100000u, 0xBD200000u, 0xBD300000u, 0xBD400000u, 0xBD500000u, 0xBD600000u, 0xBD700000u,
    0xBD800000u, 0xBD900000u, 0xBDA00000u, 0xBDB00000u, 0xBDC00000u, 0xBDD00000u, 0xBDE00000u, 0xBDF00000u,
    0xBE000000u, 0xBE100000u, 0xBE200000u, 0xBE300000u, 0xBE400000u, 0xBE500000u, 0xBE600000u, 0xBE700000u,
    0xBE800000u, 0xBE900000u, 0xBEA00000u, 0xBEB00000u, 0xBEC00000u, 0xBED00000u, 0xBEE00000u, 0xBEF00000u,
    0xBF000000u, 0xBF100000u, 0xBF200000u, 0xBF300000u, 0xBF400000u, 0xBF500000u, 0xBF600000u, 0xBF700000u,
    0xBF800000u, 0xBF900000u, 0xBFA00000u, 0xBFB00000u, 0xBFC00000u, 0xBFD00000u, 0xBFE00000u, 0xBFF00000u,
    0xC0000000u, 0xC0100000u, 0xC0200000u, 0xC0300000u, 0xC0400000u, 0xC0500000u, 0xC0600000u, 0xC0700000u,
    0xC0800000u, 0xC0900000u, 0xC0A00000u, 0xC0B00000u, 0xC0C00000u, 0xC0D00000u, 0xC0E00000u, 0xC0F00000u,
    0xC1000000u, 0xC1100000u, 0xC1200000u, 0xC1300000u, 0xC1400000u, 0xC1500000u, 0xC1600000u, 0xC1700000u,
    0xC1800000u, 0xC1900000u, 0xC1A00000u, 0xC1B00000u, 0xC1C00000u, 0xC1D00000u, 0xC1E00000u, 0xC1F00000u,
    0xC2000000u, 0xC2100000u, 0xC2200000u, 0xC2300000u, 0xC2400000u, 0xC2500000u, 0xC2600000u, 0xC2700000u,
    0xC2800000u, 0xC2900000u, 0xC2A00000u, 0xC2B00000u, 0xC2C00000u, 0xC2D00000u, 0xC2E00000u, 0xC2F00000u,
    0xC3000000u, 0xC3100000u, 0xC3200000u, 0xC3300000u, 0xC3400000u, 0xC3500000u, 0xC3600000u, 0xC3700000u,
    0xC3800000u, 0xC3900000u, 0xC3A00000u, 0xC3B00000u, 0xC3C00000u, 0xC3D00000u, 0xC3E00000u, 0xFFC00000u
};

static inline float v41_e4m3fn_to_f32(uint8_t b) {
    return as_type<float>(kV41E4m3fnBits[b]);
}

// 3. Clamped UE8M0 act_quant scale exponent in [-126, 127] (safe for 0, Inf, NaN)
static inline int v41_act_scale_exp(float amax) {
    const uint32_t pb = as_type<uint32_t>(amax * (1.0f / 448.0f));
    const int e = int((pb >> 23) & 0xFFu) - 127 + int((pb & 0x7FFFFFu) != 0u);
    return metal::clamp(e, -126, 127);
}

static inline float v41_act_scale_f32(float amax) {
    return as_type<float>(uint32_t(v41_act_scale_exp(amax) + 127) << 23);
}

// 4. FTZ-immune 2-normal-factor inverse scale helper: (a * s1) * s2
//    s1 = 2^-min(ce, 126) is ALWAYS normal FP32 ([2^-126, 2^126]); s2 in {0.5f, 1.0f, 2.0f} is ALWAYS normal!
//    Eliminates both live `uint32_t(127 - 127) << 23 == 0.0f` bug AND subnormal `0x00400000u` FTZ flush!
static inline float v41_scale_inv_ftz_safe(float a, int sc_e) {
    const int ce = metal::clamp(sc_e, -127, 127);
    const float s1 = (ce >= 127)
        ? 0x1p-126f
        : as_type<float>(uint32_t(127 - metal::clamp(ce, -126, 126)) << 23);
    const float s2 = (ce >= 127) ? 0.5f : ((ce == -127) ? 2.0f : 1.0f);
    return (a * s1) * s2;
}

// 5. Uniform BF16 act_quant rounding (exact activation.py:27 sign(): -0.0f -> +0.0f / 0x0000)
static inline float v41_round_e4m3_unit_sign(float v) {
    const float b = metal::min(metal::fabs(v), 448.0f);
    const int e = metal::max(int((as_type<uint32_t>(b) >> 23) & 0xFFu) - 127 - 3, -9);
    const float step     = as_type<float>(uint32_t(e + 127) << 23);
    const float inv_step = as_type<float>(uint32_t(127 - e) << 23);
    return metal::sign(v) * metal::min(metal::rint(b * inv_step) * step, 448.0f);
}

static inline float v41_scale_inv_ue8m0(float a, int ce) {
    // UP2-P0-HOTFIX / UP6-P5: FTZ-proof ce >= 127 scaling (0x1p-126f * 0.5f == 2^-127).
    if (ce >= 127) {
        return (a * 0x1p-126f) * 0.5f;
    }
    return v41_scale_inv_ftz_safe(a, ce);
}

static inline float v41_round_e4m3_act_quant_exp(float a, int sc_e, float sc_f) {
    if (metal::isnan(a)) return NAN;
    const float sc_v = metal::clamp(v41_scale_inv_ftz_safe(a, sc_e), -448.0f, 448.0f);
    return v41_round_e4m3_unit_sign(sc_v) * sc_f;
}

static inline float v41_round_e4m3_act_quant(float a, float sc_f) {
    if (metal::isnan(a) || metal::isnan(sc_f) || sc_f <= 0.0f) return NAN;
    const uint32_t sb = as_type<uint32_t>(sc_f);
    const uint32_t s_exp = (sb >> 23) & 0xFFu;
    if (s_exp == 0xFFu) return NAN;
    // Handle exact UE8M0 2^-127 (0x00400000u) cleanly without clamping ce=-127 to -126!
    const int sc_e = (s_exp == 0u) ? -127 : metal::clamp(int(s_exp) - 127, -126, 127);
    return v41_round_e4m3_act_quant_exp(a, sc_e, sc_f);
}

// 6. Packed FP8 E4M3FN byte encoder (preserves -0.0f -> 0x80 and NaN -> sign|0x7F, FTZ-immune at ce==127)
static inline uint8_t v41_f32_to_fp8_e4m3fn(float a, int sc_e) {
    const uint32_t sign_bit = (as_type<uint32_t>(a) & 0x80000000u) ? 0x80u : 0u;
    if (metal::isnan(a) || sc_e > 127) return uint8_t(sign_bit | 0x7Fu);
    const float sc_v = metal::clamp(v41_scale_inv_ftz_safe(a, sc_e), -448.0f, 448.0f);
    const float b = metal::min(metal::fabs(sc_v), 448.0f);
    const uint32_t bb = as_type<uint32_t>(b);
    const int e = metal::max(int((bb >> 23) & 255u) - 127 - 3, -9);
    const float step = as_type<float>(uint32_t(e + 127) << 23);
    const float inv_step = as_type<float>(uint32_t(127 - e) << 23);
    const float q = metal::min(metal::rint(b * inv_step) * step, 448.0f);
    if (q == 0.0f) return uint8_t(sign_bit);
    if (q < (1.0f / 64.0f)) {
        const uint32_t man = uint32_t(metal::rint(q * 512.0f));
        return uint8_t(sign_bit | (man & 7u));
    }
    const uint32_t qb = as_type<uint32_t>(q);
    const uint32_t q_exp = ((qb >> 23) & 255u) - 120u;
    const uint32_t q_man = (qb >> 20) & 7u;
    return uint8_t(sign_bit | (q_exp << 3) | q_man);
}

// 6b. UP6-P5 / UP6-TB3: Packed FP8 E4M3FN activation encoder matching v41_round_e4m3_act_quant_exp bit-for-bit:
//     - NaN -> canonical 0x7F, +/-Inf -> 0x7E/0xFE, +/-0.0f -> 0x00, FTZ-immune at ce==127.
static inline uint8_t v41_act_f32_to_e4m3fn_poszero(float a, int sc_e) {
    if (metal::isnan(a)) return 0x7Fu;
    if (metal::isinf(a)) return (as_type<uint32_t>(a) & 0x80000000u) ? 0xFEu : 0x7Eu;
    const int ce = metal::clamp(sc_e, -126, 127);
    const float s1 = (ce >= 127)
        ? 0x1p-126f
        : as_type<float>(uint32_t(127 - metal::min(ce, 126)) << 23);
    const float s2 = (ce == 127) ? 0.5f : 1.0f;
    const float sc_v = metal::clamp((a * s1) * s2, -448.0f, 448.0f);
    const uint32_t sign_bit = (sc_v < 0.0f) ? 0x80u : 0u;
    const float b = metal::min(metal::fabs(sc_v), 448.0f);
    const uint32_t bb = as_type<uint32_t>(b);
    const int e = metal::max(int((bb >> 23) & 255u) - 127 - 3, -9);
    const float step = as_type<float>(uint32_t(e + 127) << 23);
    const float inv_step = as_type<float>(uint32_t(127 - e) << 23);
    const float q = metal::min(metal::rint(b * inv_step) * step, 448.0f);
    if (q == 0.0f) return uint8_t(sign_bit);
    if (q < (1.0f / 64.0f)) {
        const uint32_t man = uint32_t(metal::rint(q * 512.0f));
        return uint8_t(sign_bit | (man & 7u));
    }
    const uint32_t qb = as_type<uint32_t>(q);
    const uint32_t q_exp = ((qb >> 23) & 255u) - 120u;
    const uint32_t q_man = (qb >> 20) & 7u;
    if (q_exp > 15u || (q_exp == 15u && q_man > 6u)) {
        return uint8_t(sign_bit | 0x7Eu);
    }
    return uint8_t(sign_bit | (q_exp << 3) | q_man);
}

// 5b. FTZ-immune integer-bit E4M3FN encoder for ALL sc_u8 in [0..255]:
//       - Preserves ALL FP32-subnormal roundtrip pairs at sc_u8 <= 9 (immune to AGX3 input FTZ!)
//       - sc_u8 == 255 or qNaN -> 0x7Fu (or sign|0x7Fu when canon_zero == false)
//       - +-Inf or saturation >= 448.0f -> sign | 0x7Eu
//       - canon_zero == true (act_quant): -0.0f -> 0x00u (matching activation.py:27 sign())
//       - canon_zero == false (KV / win_ring): preserves -0.0f -> 0x80u
static inline uint8_t v41_f32_to_fp8_e4m3fn_u8(float val, uint8_t sc_u8, bool canon_zero) {
    const uint32_t vb = as_type<uint32_t>(val);
    const uint8_t sign_bit = (vb & 0x80000000u) ? 0x80u : 0x00u;
    const uint32_t exp = (vb >> 23) & 0xFFu;
    const uint32_t man = vb & 0x7FFFFFu;
    if (exp == 0xFFu && man != 0u) return canon_zero ? 0x7Fu : uint8_t(sign_bit | 0x7Fu);
    if (sc_u8 == 255u) return canon_zero ? 0x7Fu : uint8_t(sign_bit | 0x7Fu);
    if ((vb & 0x7FFFFFFFu) == 0u) return canon_zero ? 0x00u : sign_bit;
    if (exp == 0xFFu) return uint8_t(sign_bit | 0x7Eu);

    int true_exp;
    uint32_t sig;
    if (exp != 0u) {
        // Biased FP32 exponent of |val| * 2^(127 - sc_u8): (exp - 127) + (127 - sc_u8) + 127
        true_exp = int(exp) - int(sc_u8) + 127;
        sig = 0x800000u | man;
    } else {
        // Subnormal input: |val| = man * 2^-149 = sig * 2^(msb - 172), unbiased scaled exp = msb - 22 - sc_u8
        const int msb = 31 - int(metal::clz(man));
        sig = man << uint32_t(23 - msb);
        true_exp = 105 + msb - int(sc_u8);
    }
    if (true_exp >= 136 || (true_exp == 135 && sig > 0xE00000u)) {
        return uint8_t(sign_bit | 0x7Eu);
    }
    if (true_exp <= 120) {
        const int shift = (120 - true_exp) + 21;
        if (shift > 24) return canon_zero ? 0x00u : sign_bit;
        if (shift == 24) {
            // Exact tie-to-even at half of 2^-9: sig > 0x800000 rounds to 1 (0 is even).
            return (sig > 0x800000u) ? uint8_t(sign_bit | 0x01u) : (canon_zero ? 0x00u : sign_bit);
        }
        uint32_t q = sig >> uint32_t(shift);
        const uint32_t rem_mask = (1u << uint32_t(shift)) - 1u;
        const uint32_t rem = sig & rem_mask;
        const uint32_t half_b = 1u << uint32_t(shift - 1);
        if (rem > half_b || (rem == half_b && (q & 1u) != 0u)) q++;
        if (q == 0u) return canon_zero ? 0x00u : sign_bit;
        if (q >= 8u) return uint8_t(sign_bit | 0x08u);
        return uint8_t(sign_bit | q);
    }
    uint32_t q_exp = uint32_t(true_exp - 120);
    uint32_t q_man = (sig >> 20) & 0x7u;
    const uint32_t rem = sig & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (q_man & 1u) != 0u)) {
        q_man++;
        if (q_man == 8u) { q_man = 0u; q_exp++; }
    }
    if (q_exp > 15u || (q_exp == 15u && q_man > 6u)) {
        return uint8_t(sign_bit | 0x7Eu);
    }
    return uint8_t(sign_bit | (q_exp << 3) | q_man);
}

static inline uint8_t v41_f32_to_fp8_e4m3fn_canon_zero(float a, uint8_t sc_u8) {
    if (metal::isnan(a)) return uint8_t(0x7Fu);
    return v41_f32_to_fp8_e4m3fn_u8(a, sc_u8, true);
}

// 5c. FTZ-immune exact E4M3FN * UE8M0 -> bfloat decoder (handles sc == 0, 1..9, 10..246, 247..254, 255)
static inline bfloat v41_fp8_e4m3fn_to_bf16_scaled(uint8_t code, uint8_t sc_u8) {
    if (sc_u8 == 255u || (code & 0x7Fu) == 0x7Fu) {
        return as_type<bfloat>(ushort(0x7FC0u));
    }
    const ushort sign16 = (code & 0x80u) ? 0x8000u : 0x0000u;
    if ((code & 0x7Fu) == 0u) return as_type<bfloat>(sign16);
    if (sc_u8 >= 10u && sc_u8 <= 246u) {
        const float q = v41_e4m3fn_to_f32(code);
        const float sc_f = as_type<float>(uint32_t(sc_u8) << 23);
        return bfloat(q * sc_f);
    }
    if (sc_u8 > 246u) {
        // 2-normal-factor scaling avoids 0*Inf=NaN and overflow for sc in [247..254]
        const float q = v41_e4m3fn_to_f32(code);
        const float s1 = as_type<float>(uint32_t(sc_u8 - 1u) << 23);
        return bfloat((q * s1) * 2.0f);
    }
    // sc_u8 in [0..9]: shift into normal FP32 range before RNE to BF16 (immune to FTZ!)
    const float q_hi = v41_e4m3fn_to_f32(code) * as_type<float>(uint32_t(sc_u8 + 24u) << 23);
    const uint32_t u = as_type<uint32_t>(q_hi);
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return as_type<bfloat>(ushort(sign16 | (uint32_t(exp) << 7) | ((u >> 16) & 0x7Fu)));
    }
    const int shift = 1 - exp;
    if (shift >= 9) return as_type<bfloat>(sign16);
    const uint32_t sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint32_t qq = sig8 >> uint32_t(shift);
    const uint32_t rem = sig8 & ((1u << uint32_t(shift)) - 1u);
    const uint32_t half_b = 1u << uint32_t(shift - 1);
    const uint32_t inc = (rem > half_b || (rem == half_b && (qq & 1u) != 0u)) ? 1u : 0u;
    return as_type<bfloat>(ushort(sign16 | (qq + inc)));
}

// 6. Packed FP4 E2M1 nibble encoder (preserves -0.0f -> 0x8 via 0x80000000u sign bit, exact RNE)
static inline uint8_t v41_f32_to_fp4_e2m1(float x) {
    const uint8_t sign_nib = (as_type<uint32_t>(x) & 0x80000000u) ? 8u : 0u;
    const float ax = metal::fabs(x);
    uint8_t mag = 0u;
    if (ax >= 5.0f)      mag = 7u;
    else if (ax > 3.5f)  mag = 6u;
    else if (ax >= 2.5f) mag = 5u;
    else if (ax > 1.75f) mag = 4u;
    else if (ax >= 1.25f) mag = 3u;
    else if (ax > 0.75f) mag = 2u;
    else if (ax >= 0.25f) mag = 1u;
    else mag = 0u;
    // Exact IEEE round-to-nearest-even at midpoints:
    if (ax == 0.25f) mag = 0u;
    else if (ax == 0.75f) mag = 2u;
    else if (ax == 1.25f) mag = 2u;
    else if (ax == 1.75f) mag = 4u;
    else if (ax == 2.5f) mag = 4u;
    else if (ax == 3.5f) mag = 6u;
    else if (ax == 5.0f) mag = 6u;
    return uint8_t(sign_nib | mag);
}

// 7. Fast 1-cycle branchless FP4 E2M1 nibble -> FP32 LUT (64 B, preserves -0.0f on 0x8)
constant uint32_t kV41Fp4E2m1Bits[16] = {
    0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u, 0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
    0x80000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u, 0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u
};

static inline float v41_fp4_e2m1_to_f32(uint8_t nib) {
    return as_type<float>(kV41Fp4E2m1Bits[nib & 15u]);
}

// 8. UP6-TB3 (Track B opt-in, strictly OFF by default):
//    Causal token-local MXFP8 (per-32 along D) helpers & NaN/poszero-safe E4M3FN encoder.
//    Leaves `v41_f32_to_fp8_e4m3fn` untouched to preserve p1/p8 Z3 proofs.
//    Matches RT2-D3 (RT1-D3-05):
//      - isnan(a)  -> 0x7Fu (+qNaN)
//      - isinf(a)  -> 0xFEu (-448) / 0x7Eu (+448)
//      - ce == 127 -> FTZ-proof 2-normal-factor scaling (a * 2^-126) * 0.5f
//      - sign_bit  -> (sc_v < 0.0f) ? 0x80u : 0u  (0 bit diffs vs v41_round_e4m3_act_quant_exp
//                     across all 16,580,608 (BF16, sc_e in [-126..126]) pairs; -0.0f -> 0x00u!)
static constant uint32_t kV41Mxfp8QHeadBytes     = 528u;  // 512 B E4M3FN + 16 B UE8M0
static constant uint32_t kV41Mxfp8YSortedRowBytes = 5280u; // 5120 B E4M3FN + 160 B UE8M0

static inline uint32_t v41_mxfp8_row_bytes(uint32_t dim) {
    return dim + (dim >> 5);
}

static inline metal::vec<bfloat, 4> v41_decode_mxfp8_row_bf16_x4(
    const device uint8_t* row,
    uint32_t dim,
    uint32_t d)
{
    const float sc = v41_ue8m0_to_f32(row[dim + (d >> 5)]);
    const uchar4 q4 = *reinterpret_cast<const device uchar4*>(row + d);
    return metal::vec<bfloat, 4>(
        bfloat(v41_e4m3fn_to_f32(q4.x) * sc),
        bfloat(v41_e4m3fn_to_f32(q4.y) * sc),
        bfloat(v41_e4m3fn_to_f32(q4.z) * sc),
        bfloat(v41_e4m3fn_to_f32(q4.w) * sc));
}

// 8. Bit-exact exponent-folded SWAR FP4(E2M1)->BF16 and E4M3FN->BF16 helpers (UP1-P06)
//    Verified exhaustively: 0/4,096 FP4 pairs, 0/65,536 FP4x2 pairs, 0/65,536 E4M3FN pairs.
//    Pure integer exponent folding on fast path (ZERO FP multiply, ZERO FP16 subnormal FTZ).
static inline ushort v41_swar_fp4_to_bf16_u16_exact(uint nib, uint sc_u8) {
    if (sc_u8 == 255u) return ushort(0x7FC0u);
    const uint s   = (nib & 8u) << 12;
    const uint mag = nib & 7u;
    if (mag == 0u) return ushort(s);
    if (__builtin_expect(sc_u8 >= 2u && sc_u8 <= 252u, 1)) {
        const uint val    = s | (mag << 6);
        const uint is_sub = (mag == 1u) ? 1u : 0u;
        return ushort(val + ((sc_u8 - 1u) << 7) - (is_sub << 6));
    }
    int exp_b;
    uint sig;
    if (mag == 1u) {
        exp_b = int(sc_u8) - 1;
        sig   = 0x80u;
    } else {
        const uint e = mag >> 1;
        const uint m = mag & 1u;
        exp_b = int(sc_u8 + e) - 1;
        sig   = 0x80u | (m << 6);
    }
    if (exp_b >= 255) return ushort(s | 0x7F80u);
    if (exp_b >= 1)   return ushort(s | (uint(exp_b) << 7) | (sig & 0x7Fu));
    const int sh = 1 - exp_b;
    if (sh >= 9) return ushort(s);
    const uint q    = sig >> uint(sh);
    const uint rem  = sig & ((1u << uint(sh)) - 1u);
    const uint half_b = 1u << uint(sh - 1);
    const uint inc  = (rem > half_b || (rem == half_b && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(s | (q + inc));
}

static inline uint v41_swar_fp4_x2_to_bf16_u32(uint p_lo_hi, uint sc_u8) {
    if (__builtin_expect(sc_u8 >= 2u && sc_u8 <= 252u, 1)) {
        const uint mag    = p_lo_hi & 0x00070007u;
        const uint val    = ((p_lo_hi & 0x00080008u) << 12) | (mag << 6);
        const uint hi_nz  = (mag >> 1) | (mag >> 2);
        const uint is_nz  = (mag | hi_nz) & 0x00010001u;
        const uint is_sub = (mag & ~hi_nz) & 0x00010001u;
        return val + is_nz * ((sc_u8 - 1u) << 7) - is_sub * 0x0040u;
    }
    const uint lo = uint(v41_swar_fp4_to_bf16_u16_exact(p_lo_hi & 0xFu, sc_u8));
    const uint hi = uint(v41_swar_fp4_to_bf16_u16_exact((p_lo_hi >> 16) & 0xFu, sc_u8));
    return lo | (hi << 16);
}

static inline void v41_swar_fp4_x8_to_bfloat4(uint p, uint sc_u8, thread bfloat4& out0, thread bfloat4& out1) {
    const uint q0 = v41_swar_fp4_x2_to_bf16_u32(p, sc_u8);
    const uint q1 = v41_swar_fp4_x2_to_bf16_u32(p >> 4, sc_u8);
    const uint q2 = v41_swar_fp4_x2_to_bf16_u32(p >> 8, sc_u8);
    const uint q3 = v41_swar_fp4_x2_to_bf16_u32(p >> 12, sc_u8);
    out0 = bfloat4(as_type<bfloat>(ushort(q0)), as_type<bfloat>(ushort(q1)),
                   as_type<bfloat>(ushort(q2)), as_type<bfloat>(ushort(q3)));
    out1 = bfloat4(as_type<bfloat>(ushort(q0 >> 16)), as_type<bfloat>(ushort(q1 >> 16)),
                   as_type<bfloat>(ushort(q2 >> 16)), as_type<bfloat>(ushort(q3 >> 16)));
}

static inline ushort v41_swar_e4m3_to_bf16_u16_exact(uint b, uint sc_u8) {
    if (sc_u8 == 255u) return ushort(0x7FC0u);
    const uint s  = (b & 0x80u) << 8;
    const uint am = b & 0x7Fu;
    if (am == 0u)    return ushort(s);
    if (am == 0x7Fu) return ushort(s | 0x7FC0u);
    const uint e = am >> 3;
    const uint m = am & 7u;
    if (__builtin_expect(e != 0u && sc_u8 >= 7u && sc_u8 <= 246u, 1)) {
        return ushort((s | (am << 4)) + ((sc_u8 - 7u) << 7));
    }
    int exp_b;
    uint sig;
    if (e == 0u) {
        const uint lz = metal::clz(m) - 28u; // m in 1..7 -> 3,2,1
        exp_b = int(sc_u8) - 6 - int(lz);
        sig   = (m << (lz + 4u)) & 0xFFu;
    } else {
        exp_b = int(sc_u8 + e) - 7;
        sig   = 0x80u | (m << 4);
    }
    if (exp_b >= 255) return ushort(s | 0x7F80u);
    if (exp_b >= 1)   return ushort(s | (uint(exp_b) << 7) | (sig & 0x7Fu));
    const int sh = 1 - exp_b;
    if (sh >= 9) return ushort(s);
    const uint q      = sig >> uint(sh);
    const uint rem    = sig & ((1u << uint(sh)) - 1u);
    const uint half_b = 1u << uint(sh - 1);
    const uint inc    = (rem > half_b || (rem == half_b && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(s | (q + inc));
}

static inline uint v41_swar_e4m3_x2_to_bf16_u32(uint p_lo_hi, uint sc_u8) {
    if (__builtin_expect(sc_u8 >= 10u && sc_u8 <= 246u, 1)) {
        const uint am    = p_lo_hi & 0x007F007Fu;
        const uint e_nz  = (((am & 0x00780078u) + 0x00780078u) & 0x00800080u);
        const uint nan_m = ((am + 0x00010001u) & 0x00800080u);
        if (__builtin_expect(e_nz == 0x00800080u && nan_m == 0u, 1)) {
            const uint s = (p_lo_hi & 0x00800080u) << 8;
            return (s | (am << 4)) + ((sc_u8 - 7u) << 7) * 0x00010001u;
        }
    }
    const uint lo = uint(v41_swar_e4m3_to_bf16_u16_exact(p_lo_hi & 0xFFu, sc_u8));
    const uint hi = uint(v41_swar_e4m3_to_bf16_u16_exact((p_lo_hi >> 16) & 0xFFu, sc_u8));
    return lo | (hi << 16);
}

static inline uint2 v41_swar_e4m3_x4_to_bf16_u2(uint p, uint sc_u8) {
    const uint q02 = v41_swar_e4m3_x2_to_bf16_u32(p, sc_u8);
    const uint q13 = v41_swar_e4m3_x2_to_bf16_u32(p >> 8, sc_u8);
    return uint2((q02 & 0xFFFFu) | ((q13 & 0xFFFFu) << 16),
                 (q02 >> 16) | (q13 & 0xFFFF0000u));
}

#endif // __METAL_VERSION__

#endif // V41_OCP_MX_COMMON_H
