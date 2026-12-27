// SPDX-License-Identifier: MIT
// Pure portable C++20 math helpers for Track B TB-4 Dual-ANE T4 (zero ObjC/Metal/IOSurface deps).
// Single source of truth included by tb4_ane_late_dense.mm AND compiled directly by Linux/macOS CPU tests.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace v41::tb4 {

inline constexpr float kFp16Max = 65504.0f;
// Measured on live M5 Ultra ANE (p02_dual_ane_rowscaled): 32,000 exact, 32,768 -> Inf.
inline constexpr float kAneMaxSafeDot = 24576.0f;
inline constexpr float kMaxSafeActPeakCap = 256.0f;
inline constexpr float kMinSafeScale = 1e-30f;

inline float f32_from_bits(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint16_t f32_to_bf16_rne(float v) noexcept {
    const uint32_t u = f32_to_bits(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return 0x7FC0u;
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    return f32_from_bits(static_cast<uint32_t>(h) << 16u);
}

// Portable IEEE-754 binary16 <-> binary32 RNE conversions (no _Float16 compiler dependency).
inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t x = f32_to_bits(v);
    const uint16_t sign = static_cast<uint16_t>((x >> 16u) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
        const uint32_t round_bit = 0x00001000u;
        const uint32_t sticky = mant & 0x00000FFFu;
        const uint32_t lsb = (mant >> 13u) & 1u;
        uint32_t h_mant = mant >> 13u;
        if ((mant & round_bit) != 0u && (sticky != 0u || lsb != 0u)) {
            h_mant += 1u;
        }
        return static_cast<uint16_t>(sign | ((h_exp << 10u) + h_mant));
    }
    if (exp < -25) {
        return sign;
    }
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-1 - exp);
    uint32_t h_mant = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (h_mant & 1u) != 0u)) {
        h_mant += 1u;
    }
    return static_cast<uint16_t>(sign | h_mant);
}

inline float f16_bits_to_f32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16u;
    const uint32_t exp = (bits >> 10u) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return f32_from_bits(sign);
        const float mag = std::ldexp(static_cast<float>(mant), -24);
        return (sign != 0u) ? -mag : mag;
    }
    if (exp == 0x1Fu) {
        return f32_from_bits(sign | 0x7F800000u | (mant << 13u));
    }
    return f32_from_bits(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

// Bit-exact C++20 mirror of v41_ocp_mx_common.h::v41_act_scale_f32.
inline float act_scale_f32_host(float amax) noexcept {
    const uint32_t pb = f32_to_bits(amax * (1.0f / 448.0f));
    const int e = std::clamp(
        static_cast<int>((pb >> 23u) & 0xFFu) - 127 + static_cast<int>((pb & 0x7FFFFFu) != 0u),
        -126, 127);
    return f32_from_bits(static_cast<uint32_t>(e + 127) << 23u);
}

// FTZ-immune 2-normal-factor scaling: avoids forming subnormal 2^-127 when sc_e == 127.
inline float round_e4m3_act_quant_host(float a, float sc_f) noexcept {
    if (std::isnan(a) || std::isnan(sc_f)) return NAN;
    const int sc_e = std::clamp(static_cast<int>((f32_to_bits(sc_f) >> 23u) & 0xFFu) - 127, -126, 127);
    const float s1 = f32_from_bits(static_cast<uint32_t>(127 - std::min(sc_e, 126)) << 23u);
    const float s2 = (sc_e == 127) ? 0.5f : 1.0f;
    const float sc_v = std::clamp((a * s1) * s2, -448.0f, 448.0f);
    const float b = std::min(std::fabs(sc_v), 448.0f);
    const int e = std::max(static_cast<int>((f32_to_bits(b) >> 23u) & 0xFFu) - 127 - 3, -9);
    const float step = f32_from_bits(static_cast<uint32_t>(e + 127) << 23u);
    const float inv_step = f32_from_bits(static_cast<uint32_t>(127 - e) << 23u);
    const float sgn = (sc_v > 0.0f) ? 1.0f : ((sc_v < 0.0f) ? -1.0f : 0.0f);
    return sgn * std::min(std::rint(b * inv_step) * step, 448.0f) * sc_f;
}

inline float fp8_e4m3_to_f32_scaled(uint8_t b, uint8_t sc_u8) noexcept {
    if (sc_u8 == 0xFFu) {
        return NAN; // OCP MX UE8M0 NaN sentinel
    }
    const float sign = ((b & 0x80u) != 0u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3u) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return NAN; // OCP MX E4M3FN NaN encoding (0x7F / 0xFF)
    }
    const int sc_exp = static_cast<int>(sc_u8) - 127;
    if (exp == 0u) {
        if (mant == 0u) return sign * 0.0f;
        return std::ldexp(sign * (static_cast<float>(mant) * 0.125f), -6 + sc_exp);
    }
    return std::ldexp(sign * (1.0f + static_cast<float>(mant) * 0.125f), static_cast<int>(exp) - 7 + sc_exp);
}

inline void dequant_mxfp8_to_f32(
    const uint8_t* w_fp8,
    const uint8_t* scales_u8,
    uint32_t N,
    uint32_t K,
    bool scales_is_2d,
    float* out_f32) noexcept
{
    const uint32_t k32 = K >> 5u;
    for (uint32_t n = 0u; n < N; ++n) {
        const uint32_t s_row = scales_is_2d ? (n >> 5u) : n;
        const uint8_t* s_ptr = scales_u8 + static_cast<size_t>(s_row) * k32;
        const uint8_t* w_ptr = w_fp8 + static_cast<size_t>(n) * K;
        float* o_ptr = out_f32 + static_cast<size_t>(n) * K;
        for (uint32_t kg = 0u; kg < k32; ++kg) {
            const uint8_t sc = s_ptr[kg];
            const uint32_t base_k = kg << 5u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                o_ptr[base_k + c] = fp8_e4m3_to_f32_scaled(w_ptr[base_k + c], sc);
            }
        }
    }
}

inline float safe_target_act_peak(uint32_t K, float max_w_row_l1 = 0.0f) noexcept {
    const float k_f = static_cast<float>(std::max<uint32_t>(K, 1u));
    const float eff_l1 = (max_w_row_l1 > 0.0f) ? std::max(max_w_row_l1, 1.0f) : k_f;
    const float by_l1 = kAneMaxSafeDot / eff_l1;
    const float by_k = 2048.0f / std::sqrt(k_f);
    return std::clamp(std::min(by_l1, by_k), 1.0f, kMaxSafeActPeakCap);
}

inline void swiglu_act_quant_bf16_host(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    uint32_t M,
    uint32_t N,
    float swiglu_limit,
    uint16_t* out_mid_bf16) noexcept
{
    const uint32_t groups_per_row = N >> 5u;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t row_off = static_cast<size_t>(m) * N;
        for (uint32_t gr = 0u; gr < groups_per_row; ++gr) {
            float hvals[32];
            float amax = 1e-4f;
            const size_t gbase = row_off + static_cast<size_t>(gr) * 32u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                float g = bf16_to_f32(gate_bf16[gbase + c]);
                float u = bf16_to_f32(up_bf16[gbase + c]);
                if (swiglu_limit > 0.0f) {
                    g = std::min(g, swiglu_limit);
                    u = std::clamp(u, -swiglu_limit, swiglu_limit);
                }
                float silu_g = 0.0f;
                if (std::isnan(g)) {
                    silu_g = NAN;
                } else if (g < -80.0f) {
                    // Prevents exp(+Inf) * -Inf = NaN at g == -Inf.
                    silu_g = 0.0f;
                } else if (g > 80.0f) {
                    silu_g = g;
                } else {
                    silu_g = g / (1.0f + std::exp(-g));
                }
                const float h = bf16_to_f32(f32_to_bf16_rne(silu_g * u));
                hvals[c] = h;
                const float a = std::fabs(h);
                if (std::isfinite(a) && a > amax) amax = a;
            }
            const float sc_f = act_scale_f32_host(amax);
            for (uint32_t c = 0u; c < 32u; ++c) {
                out_mid_bf16[gbase + c] = f32_to_bf16_rne(round_e4m3_act_quant_host(hvals[c], sc_f));
            }
        }
    }
}

inline uint32_t select_ane_seq_bucket(uint32_t m_tokens) noexcept {
    if (m_tokens <= 32u) return 32u;
    if (m_tokens <= 64u) return 64u;
    if (m_tokens <= 128u) return 128u;
    if (m_tokens <= 256u) return 256u;
    if (m_tokens <= 512u) return 512u;
    if (m_tokens <= 1024u) return 1024u;
    return 2048u;
}

inline void scaled_fp16_tok_ch_linear_cpu(
    const float* x_f32,
    const float* w_f32,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float* out_f32,
    float target_act_peak = 0.0f) noexcept
{
    std::vector<float> w_scale(N, 1.0f);
    std::vector<uint16_t> w_h(static_cast<size_t>(N) * K, 0u);
    float max_w_row_l1 = 1.0f;
    for (uint32_t n = 0u; n < N; ++n) {
        const float* wr = w_f32 + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(wr[k]));
        const float ws = std::clamp((amax > 1e-6f) ? (1.0f / amax) : 1.0f, 1.0f / kFp16Max, 16384.0f);
        w_scale[n] = ws;
        double row_l1 = 0.0;
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t h = f32_to_f16_bits(std::clamp(wr[k] * ws, -kFp16Max, kFp16Max));
            w_h[static_cast<size_t>(n) * K + k] = h;
            row_l1 += std::fabs(static_cast<double>(f16_bits_to_f32(h)));
        }
        if (static_cast<float>(row_l1) > max_w_row_l1) {
            max_w_row_l1 = static_cast<float>(row_l1);
        }
    }
    const float eff_peak = (target_act_peak > 0.0f)
        ? target_act_peak
        : safe_target_act_peak(K, max_w_row_l1);
    std::vector<float> x_scale(M, 1.0f);
    std::vector<uint16_t> x_h(static_cast<size_t>(M) * K, 0u);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x_f32 + static_cast<size_t>(m) * K;
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) amax = std::max(amax, std::fabs(xr[k]));
        const float xs = std::clamp((amax > 1e-6f) ? (eff_peak / amax) : 1.0f, kMinSafeScale, 16384.0f);
        x_scale[m] = xs;
        for (uint32_t k = 0u; k < K; ++k) {
            x_h[static_cast<size_t>(m) * K + k] = f32_to_f16_bits(std::clamp(xr[k] * xs, -kFp16Max, kFp16Max));
        }
    }
    for (uint32_t m = 0u; m < M; ++m) {
        const float ixs = 1.0f / x_scale[m];
        for (uint32_t n = 0u; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += f16_bits_to_f32(x_h[static_cast<size_t>(m) * K + k])
                     * f16_bits_to_f32(w_h[static_cast<size_t>(n) * K + k]);
            }
            const float y_h = f16_bits_to_f32(f32_to_f16_bits(acc));
            out_f32[static_cast<size_t>(m) * N + n] = y_h * ixs * (1.0f / w_scale[n]);
        }
    }
}

} // namespace v41::tb4
