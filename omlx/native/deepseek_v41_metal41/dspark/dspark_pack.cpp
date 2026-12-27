// SPDX-License-Identifier: MIT
// Option 3B Pillar O3B-P3: Native Metal 4.1 q4 1214-Native DSpark MTP Host Packers
// Strict R2 compliance: all parallel packing caps threads at <= 16u (leaving >= 20 cores
// on M5 Ultra free for watchdogd / vm_pageout).

#include "dspark_pack.h"
#include "../include/v41_pack_threads.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

namespace omlx::v41::dspark {

namespace {

inline float ue8m0_to_f32_host(uint8_t sc) {
    uint32_t bits = 0u;
    if (sc == 0u) {
        bits = 0x00400000u; // 2^-127 (OCP MX exact)
    } else if (sc == 255u) {
        bits = 0x7FC00000u; // qNaN
    } else {
        bits = uint32_t(sc) << 23;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline float fp8_e4m3fn_to_f32_host(uint8_t b) {
    const uint32_t sign = uint32_t(b & 0x80u) << 24;
    const uint32_t exp = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t mant = uint32_t(b) & 0x7u;
    uint32_t bits = 0u;
    if (exp == 0xFu && mant == 0x7u) {
        bits = sign | 0x7FC00000u;
    } else if (exp == 0u && mant == 0u) {
        bits = sign;
    } else if (exp == 0u) {
        float v = float(mant) * (1.0f / 512.0f);
        std::memcpy(&bits, &v, 4);
        bits |= sign;
    } else {
        float v = std::ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
        std::memcpy(&bits, &v, 4);
        bits |= sign;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint8_t f32_to_e4m3fn_finite_host(float val, uint64_t* sat_counter = nullptr) {
    // Matches RT2-D5/w02 rt2_w02_q3_optclip.py e4m3() identically; clamps to finite max 448.0f (0x7E, never NaN 0x7F!).
    const uint8_t sgn = (val < 0.0f) ? 0x80u : 0x00u;
    float av = std::fabs(val);
    if (!std::isfinite(av)) av = 448.0f;
    if (av > 448.0f) {
        if (sat_counter) ++(*sat_counter);
        av = 448.0f;
    }
    if (av == 0.0f) return sgn;
    if (av < (1.0f / 64.0f)) {
        const uint32_t m = uint32_t(std::nearbyint(av * 512.0f));
        if (m >= 8u) return uint8_t(sgn | 0x08u); // carries to smallest normal 2^-6
        return uint8_t(sgn | (m & 7u));
    }
    const float clamped_for_bits = std::max(av, std::ldexp(1.0f, -126));
    uint32_t bits = 0u;
    std::memcpy(&bits, &clamped_for_bits, 4);
    const int e = std::max(int((bits >> 23) & 0xFFu) - 127 - 3, -9);
    const uint32_t st_b = uint32_t(e + 127) << 23;
    const uint32_t inv_step_b = uint32_t(127 - e) << 23;
    float st = 0.0f, ist = 0.0f;
    std::memcpy(&st, &st_b, 4);
    std::memcpy(&ist, &inv_step_b, 4);
    const float q = std::min(std::nearbyint(av * ist) * st, 448.0f);
    if (q < (1.0f / 64.0f)) {
        return uint8_t(sgn | (uint32_t(std::nearbyint(q * 512.0f)) & 7u));
    }
    uint32_t qb = 0u;
    std::memcpy(&qb, &q, 4);
    const uint32_t q_exp = ((qb >> 23) & 0xFFu) - 120u;
    const uint32_t q_man = (qb >> 20) & 7u;
    return uint8_t(sgn | (std::min<uint32_t>(q_exp, 15u) << 3) | (q_exp == 15u ? std::min<uint32_t>(q_man, 6u) : q_man));
}

inline float fp4_e2m1_to_f32_host(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
}

// Exact OCP MX E2M1 FP4 nibble quantization (RNE at exact midpoints, preserves -0.0f sign bit).
inline uint8_t f32_to_fp4_e2m1_host(float x) {
    uint32_t xb = 0u;
    std::memcpy(&xb, &x, 4);
    const uint8_t sign_nib = (xb & 0x80000000u) ? 8u : 0u;
    const float ax = std::fabs(x);
    uint8_t mag = 0u;
    if (ax >= 5.0f)      mag = 7u;
    else if (ax > 3.5f)  mag = 6u;
    else if (ax >= 2.5f) mag = 5u;
    else if (ax > 1.75f) mag = 4u;
    else if (ax >= 1.25f) mag = 3u;
    else if (ax > 0.75f) mag = 2u;
    else if (ax >= 0.25f) mag = 1u;
    else                 mag = 0u;
    // Exact IEEE round-to-nearest-even at midpoints
    if (ax == 0.25f)      mag = 0u;
    else if (ax == 0.75f) mag = 2u;
    else if (ax == 1.25f) mag = 2u;
    else if (ax == 1.75f) mag = 4u;
    else if (ax == 2.5f)  mag = 4u;
    else if (ax == 3.5f)  mag = 6u;
    else if (ax == 5.0f)  mag = 6u;
    return uint8_t(sign_nib | mag);
}

// Bit-exact IEEE-754 RNE BF16 conversion for low UE8M0 scales sc in [0..9] (zero subnormal FTZ).
inline uint16_t fp8_e4m3_scale_low_to_bf16_exact(uint8_t w_fp8, uint8_t sc) {
    const float ev = fp8_e4m3fn_to_f32_host(w_fp8);
    const uint32_t hi_scale_bits = uint32_t(sc + 24u) << 23;
    float hi_scale = 0.0f;
    std::memcpy(&hi_scale, &hi_scale_bits, 4);
    const float f_hi = ev * hi_scale;
    uint32_t u = 0u;
    std::memcpy(&u, &f_hi, 4);
    const uint32_t sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) {
        return uint16_t(sign16);
    }
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return uint16_t(sign16 | (uint32_t(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp;
    if (shift >= 9) {
        return uint16_t(sign16);
    }
    const uint32_t sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint32_t q = sig8 >> uint32_t(shift);
    const uint32_t rem = sig8 & ((1u << uint32_t(shift)) - 1u);
    const uint32_t half_bit = 1u << uint32_t(shift - 1);
    const uint32_t inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return uint16_t(sign16 | (q + inc));
}

} // namespace

float bf16_bits_to_f32(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7FC0u; // Canonical quiet BF16 NaN
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t m = uint32_t(h) & 0x3FFu;
    uint32_t u = 0u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            float v = std::ldexp(float(m), -24);
            std::memcpy(&u, &v, 4);
            u |= s;
        }
    } else if (e == 31u) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16_clamped_rne(float f) {
    // UP6-P11 pre-LSE clamped FP16: clamp finite/Inf to [-65504.0f, 65504.0f] before IEEE-754 RNE!
    if (std::isnan(f)) return 0x7E00u;
    f = std::clamp(f, -kP9Fp16ClampMax, kP9Fp16ClampMax);
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    const uint16_t s = uint16_t((u >> 16) & 0x8000u);
    const int e = int((u >> 23) & 0xFFu) - 127;
    const uint32_t m = u & 0x7FFFFFu;
    if (e > 15) return uint16_t(s | 0x7BFFu);
    if (e < -24) return s;
    if (e < -14) {
        const uint32_t sig = 0x800000u | m;
        const uint32_t shift = uint32_t(-e - 1);
        const uint32_t q = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half_b = 1u << (shift - 1u);
        const uint32_t inc = (rem > half_b || (rem == half_b && (q & 1u) != 0u)) ? 1u : 0u;
        return uint16_t(s | (q + inc));
    }
    const uint32_t he = uint32_t(e + 15);
    const uint32_t q = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    const uint32_t inc = (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) ? 1u : 0u;
    uint32_t out = (he << 10) + q + inc;
    if (out > 0x7BFFu) out = 0x7BFFu;
    return uint16_t(s | uint16_t(out));
}

uint8_t f32_to_e4m3fn_host(float f) {
    return f32_to_e4m3fn_finite_host(f, nullptr);
}

float e4m3fn_to_f32_host(uint8_t b) {
    return fp8_e4m3fn_to_f32_host(b);
}

uint16_t fp8_e4m3_ue8m0_to_bf16_bits(uint8_t fp8_code, uint8_t sc_ue8m0) {
    if (sc_ue8m0 == 255u || (fp8_code & 0x7Fu) == 0x7Fu) {
        return 0x7FC0u;
    }
    if ((fp8_code & 0x7Fu) == 0u) {
        return uint16_t(uint32_t(fp8_code & 0x80u) << 8);
    }
    if (sc_ue8m0 < 10u) {
        return fp8_e4m3_scale_low_to_bf16_exact(fp8_code, sc_ue8m0);
    }
    return f32_to_bf16_rne(fp8_e4m3fn_to_f32_host(fp8_code) * ue8m0_to_f32_host(sc_ue8m0));
}

std::pair<uint8_t, uint8_t> canonical_mtp_c4_split_base(uint32_t mtp_layer_idx) {
    switch (mtp_layer_idx) {
        case 0u: return {kDsparkMtp0C4BaseW13, kDsparkMtp0C4BaseW2}; // (109, 109)
        case 1u: return {kDsparkMtp1C4BaseW13, kDsparkMtp1C4BaseW2}; // (110, 110)
        case 2u: return {kDsparkMtp2C4BaseW13, kDsparkMtp2C4BaseW2}; // (109, 112)
        default:
            throw std::out_of_range("canonical_mtp_c4_split_base: mtp_layer_idx must be in [0..2]");
    }
}

uint32_t effective_pack_threads(uint32_t requested_threads, uint32_t work_items) {
    return omlx::v41::resolve_v41_pack_threads(requested_threads, work_items);
}

DsparkQ4AffineG32Packed pack_q4_affine_g32(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads)
{
    if (!w_bf16 || N == 0u || K == 0u || (K % 32u) != 0u) {
        throw std::invalid_argument("pack_q4_affine_g32: invalid dimensions or null weight pointer");
    }
    DsparkQ4AffineG32Packed out;
    out.N = N;
    out.K = K;
    out.group_size = 32u;
    const uint32_t n_groups = K / 32u;
    out.q4_w.resize(size_t(N) * size_t(K / 2u));
    out.q4_sb.resize(size_t(N) * size_t(n_groups) * 2u);

    const uint32_t n_thr = effective_pack_threads(num_threads, N);
    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(N) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(N) * (t + 1u)) / n_thr);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* src_row = w_bf16 + size_t(r) * size_t(K);
            uint8_t* dst_w = out.q4_w.data() + size_t(r) * size_t(K / 2u);
            uint16_t* dst_sb = out.q4_sb.data() + size_t(r) * size_t(n_groups) * 2u;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint16_t* grp = src_row + size_t(g) * 32u;
                float mn = std::numeric_limits<float>::infinity();
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float v = bf16_bits_to_f32(grp[j]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                if (!std::isfinite(mn) || !std::isfinite(mx)) {
                    mn = 0.0f;
                    mx = 0.0f;
                }
                const double span = double(mx) - double(mn);
                const uint16_t sc_bf = f32_to_bf16_rne(static_cast<float>(span * (1.0 / 15.0)));
                const uint16_t bi_bf = f32_to_bf16_rne(mn);
                const double sc_r = double(bf16_bits_to_f32(sc_bf));
                const double bi_r = double(bf16_bits_to_f32(bi_bf));
                const double inv_sc = (sc_r > 0.0 && std::isfinite(sc_r)) ? (1.0 / sc_r) : 0.0;
                dst_sb[size_t(g) * 2u + 0u] = sc_bf;
                dst_sb[size_t(g) * 2u + 1u] = bi_bf;
                uint8_t* dg = dst_w + size_t(g) * 16u;
                auto quant_nib = [&](uint16_t bits) -> uint32_t {
                    if (inv_sc == 0.0) return 0u;
                    const float vf = bf16_bits_to_f32(bits);
                    if (!std::isfinite(vf)) return (vf > 0.0f) ? 15u : 0u;
                    const long q = std::clamp<long>(std::lrint((double(vf) - bi_r) * inv_sc), 0L, 15L);
                    return static_cast<uint32_t>(q);
                };
                for (uint32_t j = 0u; j < 32u; j += 2u) {
                    const uint32_t q0 = quant_nib(grp[j + 0u]);
                    const uint32_t q1 = quant_nib(grp[j + 1u]);
                    dg[j >> 1] = uint8_t(q0 | (q1 << 4));
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    return out;
}

DsparkMxfp4G32Packed pack_mxfp4_g32(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads)
{
    if (!w_bf16 || N == 0u || K == 0u || (K % 32u) != 0u) {
        throw std::invalid_argument("pack_mxfp4_g32: invalid dimensions or null weight pointer");
    }
    DsparkMxfp4G32Packed out;
    out.N = N;
    out.K = K;
    out.group_size = 32u;
    const uint32_t n_groups = K / 32u;
    out.fp4_w.resize(size_t(N) * size_t(K / 2u));
    out.scales_ue8m0.resize(size_t(N) * size_t(n_groups));

    const uint32_t n_thr = effective_pack_threads(num_threads, N);
    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(N) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(N) * (t + 1u)) / n_thr);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* src_row = w_bf16 + size_t(r) * size_t(K);
            const size_t row_w = size_t(r) * size_t(K / 2u);
            const size_t row_s = size_t(r) * size_t(n_groups);
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint16_t* grp = src_row + size_t(g) * 32u;
                float amax = 0.0f;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float av = std::fabs(bf16_bits_to_f32(grp[j]));
                    if (std::isfinite(av) && av > amax) amax = av;
                }
                // OCP MXFP4 shared scale: power-of-two scale = 2^(floor(log2(amax)) - 2) rounded up
                // so amax / scale <= 6.0f (equivalent to ceil_pow2(amax / 6.0f)).
                uint8_t sc_u8 = 0u;
                float inv_s1 = 0.0f;
                float inv_s2 = 1.0f;
                if (amax > 0.0f) {
                    const float ratio = std::max(amax * (1.0f / 6.0f), 1e-38f);
                    uint32_t rb = 0u;
                    std::memcpy(&rb, &ratio, 4);
                    const int exp_val = std::clamp(
                        int((rb >> 23) & 0xFFu) - 127 + int((rb & 0x7FFFFFu) != 0u), -126, 127);
                    sc_u8 = uint8_t(exp_val + 127);
                    const uint32_t s1_bits = uint32_t(127 - std::min(exp_val, 126)) << 23;
                    std::memcpy(&inv_s1, &s1_bits, 4);
                    inv_s2 = (exp_val == 127) ? 0.5f : 1.0f;
                }
                out.scales_ue8m0[row_s + size_t(g)] = sc_u8;
                const size_t w_off = row_w + size_t(g) * 16u;
                auto quant_fp4 = [&](uint16_t bits) -> uint8_t {
                    const float v = bf16_bits_to_f32(bits);
                    const uint8_t sign_nib = (bits & 0x8000u) ? 0x8u : 0x0u;
                    if (std::isnan(v)) return sign_nib;
                    if (std::isinf(v)) return uint8_t(sign_nib | 0x7u);
                    return f32_to_fp4_e2m1_host((v * inv_s1) * inv_s2);
                };
                for (uint32_t j = 0u; j < 32u; j += 2u) {
                    const uint8_t q0 = quant_fp4(grp[j + 0u]);
                    const uint8_t q1 = quant_fp4(grp[j + 1u]);
                    out.fp4_w[w_off + size_t(j >> 1)] = uint8_t((q0 & 0xFu) | ((q1 & 0xFu) << 4));
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    return out;
}

DsparkQ8AffineG64Packed pack_q8_affine_g64_markov(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads)
{
    if (!w_bf16 || N == 0u || K == 0u || (K % 64u) != 0u) {
        throw std::invalid_argument("pack_q8_affine_g64_markov: invalid dimensions or null weight pointer");
    }
    DsparkQ8AffineG64Packed out;
    out.N = N;
    out.K = K;
    out.group_size = 64u;
    const uint32_t n_groups = K / 64u;
    out.q8_w.resize(size_t(N) * size_t(K));
    out.q8_sb.resize(size_t(N) * size_t(n_groups) * 2u);

    const uint32_t n_thr = effective_pack_threads(num_threads, N);
    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(N) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(N) * (t + 1u)) / n_thr);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* src_row = w_bf16 + size_t(r) * size_t(K);
            // Direct vector indexing avoids cppcheck --check-level=exhaustive [objectIndex] on q8_w.data().
            const size_t row_w = size_t(r) * size_t(K);
            const size_t row_sb = size_t(r) * size_t(n_groups) * 2u;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint16_t* grp = src_row + size_t(g) * 64u;
                float mn = std::numeric_limits<float>::infinity();
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const float v = bf16_bits_to_f32(grp[j]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                if (!std::isfinite(mn) || !std::isfinite(mx)) {
                    mn = 0.0f;
                    mx = 0.0f;
                }
                const double span = double(mx) - double(mn);
                const uint16_t sc_bf = f32_to_bf16_rne(static_cast<float>(span * (1.0 / 255.0)));
                const uint16_t bi_bf = f32_to_bf16_rne(mn);
                const double sc_r = double(bf16_bits_to_f32(sc_bf));
                const double bi_r = double(bf16_bits_to_f32(bi_bf));
                const double inv_sc = (sc_r > 0.0 && std::isfinite(sc_r)) ? (1.0 / sc_r) : 0.0;
                const size_t sb_off = row_sb + size_t(g) * 2u;
                out.q8_sb[sb_off + 0u] = sc_bf;
                out.q8_sb[sb_off + 1u] = bi_bf;
                const size_t w_off = row_w + size_t(g) * 64u;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    uint8_t q = 0u;
                    if (inv_sc != 0.0) {
                        const float vf = bf16_bits_to_f32(grp[j]);
                        if (!std::isfinite(vf)) {
                            q = (vf > 0.0f) ? 255u : 0u;
                        } else {
                            q = static_cast<uint8_t>(std::clamp<long>(std::lrint((double(vf) - bi_r) * inv_sc), 0L, 255L));
                        }
                    }
                    out.q8_w[w_off + size_t(j)] = q;
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    return out;
}

bool pack_bf16_woa_to_2d_mxfp8_exact(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    DsparkWoaMxfp82DPacked& out,
    uint32_t num_threads)
{
    out = DsparkWoaMxfp82DPacked{};
    if (!w_bf16 || N == 0u || K == 0u || (N % 32u) != 0u || (K % 32u) != 0u) {
        return false;
    }
    const uint32_t nb = N / 32u;
    const uint32_t kb = K / 32u;
    out.N = N;
    out.K = K;
    out.fp8_w.resize(size_t(N) * size_t(K));
    out.s2d.resize(size_t(nb) * size_t(kb));

    std::atomic<bool> exact_ok{true};
    const uint32_t n_thr = effective_pack_threads(num_threads, nb);
    auto worker = [&](uint32_t tid) {
        for (uint32_t b = tid; b < nb && exact_ok.load(std::memory_order_relaxed); b += n_thr) {
            for (uint32_t kg = 0u; kg < kb; ++kg) {
                float amax = 0.0f;
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint16_t* row = w_bf16 + size_t(b * 32u + r) * size_t(K) + size_t(kg) * 32u;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        const float v = std::fabs(bf16_bits_to_f32(row[c]));
                        if (v > amax) amax = v;
                    }
                }
                const float scaled = std::max(amax * (1.0f / 448.0f), 1e-38f);
                uint32_t u = 0u;
                std::memcpy(&u, &scaled, 4);
                const int exp_val = std::clamp(
                    int((u >> 23) & 0xFFu) - 127 + int((u & 0x7FFFFFu) != 0u), -126, 127);
                const uint8_t sc_u8 = uint8_t(exp_val + 127);
                out.s2d[size_t(b) * size_t(kb) + size_t(kg)] = sc_u8;
                const uint32_t s1_bits = uint32_t(127 - std::min(exp_val, 126)) << 23;
                float inv_s1 = 0.0f;
                std::memcpy(&inv_s1, &s1_bits, 4);
                const float inv_s2 = (exp_val == 127) ? 0.5f : 1.0f;

                for (uint32_t r = 0u; r < 32u; ++r) {
                    const size_t row_off = size_t(b * 32u + r) * size_t(K) + size_t(kg) * 32u;
                    const uint16_t* src_row = w_bf16 + row_off;
                    for (uint32_t c = 0u; c < 32u; ++c) {
                        const uint16_t orig = src_row[c];
                        const uint8_t sgn = (orig & 0x8000u) ? 0x80u : 0u;
                        const float fv = bf16_bits_to_f32(orig);
                        if (std::isnan(fv)) {
                            exact_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        const float mag = std::min((std::fabs(fv) * inv_s1) * inv_s2, 448.0f);
                        uint32_t mb = 0u;
                        std::memcpy(&mb, &mag, 4);
                        const int se = std::max(int((mb >> 23) & 0xFFu) - 127 - 3, -9);
                        const uint32_t step_b = uint32_t(se + 127) << 23;
                        const uint32_t istep_b = uint32_t(127 - se) << 23;
                        float step_f = 0.0f;
                        float istep_f = 0.0f;
                        std::memcpy(&step_f, &step_b, 4);
                        std::memcpy(&istep_f, &istep_b, 4);
                        const float q = std::min(std::nearbyint(mag * istep_f) * step_f, 448.0f);
                        uint8_t code = sgn;
                        if (q > 0.0f) {
                            if (q < (1.0f / 64.0f)) {
                                code = uint8_t(sgn | (uint32_t(std::nearbyint(q * 512.0f)) & 7u));
                            } else {
                                uint32_t qb = 0u;
                                std::memcpy(&qb, &q, 4);
                                const uint32_t q_exp = ((qb >> 23) & 0xFFu) - 120u;
                                const uint32_t q_man = (qb >> 20) & 7u;
                                code = uint8_t(sgn | (q_exp << 3) | q_man);
                            }
                        }
                        out.fp8_w[row_off + size_t(c)] = code;
                        if ((code & 0x7Fu) == 0x7Fu) {
                            exact_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                        const uint16_t rt = fp8_e4m3_ue8m0_to_bf16_bits(code, sc_u8);
                        if (rt != orig) {
                            exact_ok.store(false, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }

    if (!exact_ok.load(std::memory_order_relaxed)) {
        out = DsparkWoaMxfp82DPacked{};
        return false;
    }
    out.verified_exact = true;
    return true;
}

MtpSplitBaseValidation validate_mtp_split_base_c4_scales(
    uint32_t mtp_layer_idx,
    const uint8_t* w1_scales,
    size_t w1_count,
    const uint8_t* w3_scales,
    size_t w3_count,
    const uint8_t* w2_scales,
    size_t w2_count,
    uint8_t base_w13_override,
    uint8_t base_w2_override)
{
    MtpSplitBaseValidation res{};
    res.mtp_layer_idx = mtp_layer_idx;
    if (mtp_layer_idx >= kDsparkNumLayers) {
        res.ok = false;
        res.error = "mtp_layer_idx out of range [0..2]";
        return res;
    }
    const auto [canon_w13, canon_w2] = canonical_mtp_c4_split_base(mtp_layer_idx);
    res.base_w13 = (base_w13_override != 0u) ? base_w13_override : canon_w13;
    res.base_w2 = (base_w2_override != 0u) ? base_w2_override : canon_w2;

    if (res.base_w13 < 2u || res.base_w13 > 237u || res.base_w2 < 2u || res.base_w2 > 237u) {
        res.ok = false;
        res.error = "C4 split base out of safe tgbf16 range [2..237]";
        return res;
    }

    if ((w1_count > 0u && !w1_scales) ||
        (w3_count > 0u && !w3_scales) ||
        (w2_count > 0u && !w2_scales)) {
        res.ok = false;
        res.error = "Null scale pointer with non-zero count passed to validate_mtp_split_base_c4_scales";
        return res;
    }

    auto scan_range = [](const uint8_t* ptr, size_t cnt, uint8_t base,
                         uint8_t& mn, uint8_t& mx, uint64_t& esc) {
        if (!ptr || cnt == 0u) return;
        const uint32_t lo = uint32_t(base);
        const uint32_t hi = lo + 15u;
        for (size_t i = 0; i < cnt; ++i) {
            const uint8_t sc = ptr[i];
            if (sc < mn) mn = sc;
            if (sc > mx) mx = sc;
            if (uint32_t(sc) < lo || uint32_t(sc) > hi) {
                ++esc;
            }
        }
    };

    res.total_scales_w13 = uint64_t(w1_count) + uint64_t(w3_count);
    res.total_scales_w2 = uint64_t(w2_count);
    scan_range(w1_scales, w1_count, res.base_w13, res.min_scale_w13, res.max_scale_w13, res.escape_count_w13);
    scan_range(w3_scales, w3_count, res.base_w13, res.min_scale_w13, res.max_scale_w13, res.escape_count_w13);
    scan_range(w2_scales, w2_count, res.base_w2, res.min_scale_w2, res.max_scale_w2, res.escape_count_w2);

    res.packed_c4_moe_base = v41_pack_c4_moe_base(res.base_w13, res.base_w2, uint8_t(kDsparkTopK));
    if (res.total_scales_w13 == 0u || res.total_scales_w2 == 0u) {
        res.ok = false;
        res.error = "Empty scale array passed to validate_mtp_split_base_c4_scales";
        return res;
    }
    if (res.escape_count_w13 != 0u || res.escape_count_w2 != 0u) {
        res.ok = false;
        res.error = "Non-zero C4 scale escapes detected (w13_esc=" +
                    std::to_string(res.escape_count_w13) + ", w2_esc=" +
                    std::to_string(res.escape_count_w2) + ")";
        return res;
    }
    res.ok = true;
    return res;
}

void dequant_q4_affine_g32_row(const DsparkQ4AffineG32Packed& p, uint32_t row, float* out_f32) {
    const uint32_t n_groups = p.K / 32u;
    const uint8_t* src_w = p.q4_w.data() + size_t(row) * size_t(p.K / 2u);
    const uint16_t* src_sb = p.q4_sb.data() + size_t(row) * size_t(n_groups) * 2u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = bf16_bits_to_f32(src_sb[size_t(g) * 2u + 0u]);
        const float bi = bf16_bits_to_f32(src_sb[size_t(g) * 2u + 1u]);
        const uint8_t* gw = src_w + size_t(g) * 16u;
        float* dst = out_f32 + size_t(g) * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t pk = gw[j];
            dst[j * 2u + 0u] = bf16_bits_to_f32(f32_to_bf16_rne(std::fmaf(float(pk & 0xFu), sc, bi)));
            dst[j * 2u + 1u] = bf16_bits_to_f32(f32_to_bf16_rne(std::fmaf(float((pk >> 4) & 0xFu), sc, bi)));
        }
    }
}

void dequant_mxfp4_g32_row(const DsparkMxfp4G32Packed& p, uint32_t row, float* out_f32) {
    const uint32_t n_groups = p.K / 32u;
    const uint8_t* src_w = p.fp4_w.data() + size_t(row) * size_t(p.K / 2u);
    const uint8_t* src_s = p.scales_ue8m0.data() + size_t(row) * size_t(n_groups);
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = ue8m0_to_f32_host(src_s[g]);
        const uint8_t* gw = src_w + size_t(g) * 16u;
        float* dst = out_f32 + size_t(g) * 32u;
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint8_t pk = gw[j];
            dst[j * 2u + 0u] = fp4_e2m1_to_f32_host(pk & 0xFu) * sc;
            dst[j * 2u + 1u] = fp4_e2m1_to_f32_host((pk >> 4) & 0xFu) * sc;
        }
    }
}

void dequant_q8_affine_g64_row(const DsparkQ8AffineG64Packed& p, uint32_t row, float* out_f32) {
    const uint32_t n_groups = p.K / 64u;
    // Direct vector indexing avoids cppcheck --check-level=exhaustive [objectIndex] on q8_w.data().
    const size_t row_w = size_t(row) * size_t(p.K);
    const size_t row_sb = size_t(row) * size_t(n_groups) * 2u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const size_t sb_off = row_sb + size_t(g) * 2u;
        const float sc = bf16_bits_to_f32(p.q8_sb[sb_off + 0u]);
        const float bi = bf16_bits_to_f32(p.q8_sb[sb_off + 1u]);
        const size_t w_off = row_w + size_t(g) * 64u;
        const size_t d_off = size_t(g) * 64u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            out_f32[d_off + size_t(j)] =
                bf16_bits_to_f32(f32_to_bf16_rne(std::fmaf(float(p.q8_w[w_off + size_t(j)]), sc, bi)));
        }
    }
}

DsparkInt4bG128Packed pack_int4b_g128(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads)
{
    if (!w_bf16 || N == 0u || K == 0u || (K % 128u) != 0u) {
        throw std::invalid_argument("pack_int4b_g128: invalid dimensions or null weight pointer");
    }
    DsparkInt4bG128Packed out;
    out.N = N;
    out.K = K;
    out.group_size = 128u;
    const uint32_t n_groups = K / 128u;
    out.q4_w.resize(size_t(N) * size_t(K / 2u));
    out.q4_sb.resize(size_t(N) * size_t(n_groups) * 2u);

    const uint32_t n_thr = effective_pack_threads(num_threads, N);
    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(N) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(N) * (t + 1u)) / n_thr);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* src_row = w_bf16 + size_t(r) * size_t(K);
            uint8_t* dst_w = out.q4_w.data() + size_t(r) * size_t(K / 2u);
            uint16_t* dst_sb = out.q4_sb.data() + size_t(r) * size_t(n_groups) * 2u;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint16_t* grp = src_row + size_t(g) * 128u;
                float mn = std::numeric_limits<float>::infinity();
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0u; j < 128u; ++j) {
                    const float v = bf16_bits_to_f32(grp[j]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                if (!std::isfinite(mn) || !std::isfinite(mx)) {
                    mn = 0.0f;
                    mx = 0.0f;
                }
                const double span = double(mx) - double(mn);
                const uint16_t sc_bf = f32_to_bf16_rne(static_cast<float>(span * (1.0 / 15.0)));
                const uint16_t bi_bf = f32_to_bf16_rne(mn);
                const double sc_r = double(bf16_bits_to_f32(sc_bf));
                const double bi_r = double(bf16_bits_to_f32(bi_bf));
                const double inv_sc = (sc_r > 0.0 && std::isfinite(sc_r)) ? (1.0 / sc_r) : 0.0;
                dst_sb[size_t(g) * 2u + 0u] = sc_bf;
                dst_sb[size_t(g) * 2u + 1u] = bi_bf;
                uint8_t* dg = dst_w + size_t(g) * 64u;
                auto quant_nib = [&](uint16_t bits) -> uint32_t {
                    if (inv_sc == 0.0) return 0u;
                    const float vf = bf16_bits_to_f32(bits);
                    if (!std::isfinite(vf)) return (vf > 0.0f) ? 15u : 0u;
                    const long q = std::clamp<long>(std::lrint((double(vf) - bi_r) * inv_sc), 0L, 15L);
                    return static_cast<uint32_t>(q);
                };
                for (uint32_t j = 0u; j < 128u; j += 2u) {
                    const uint32_t q0 = quant_nib(grp[j + 0u]);
                    const uint32_t q1 = quant_nib(grp[j + 1u]);
                    dg[j >> 1] = uint8_t(q0 | (q1 << 4));
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    return out;
}

void dequant_int4b_g128_row(const DsparkInt4bG128Packed& p, uint32_t row, float* out_f32) {
    if (!out_f32 || p.K == 0u || (p.K % 128u) != 0u || row >= p.N) return;
    const uint32_t n_groups = p.K / 128u;
    const size_t row_w_bytes = size_t(p.K / 2u);
    const size_t row_sb_elems = size_t(n_groups) * 2u;
    if (p.q4_w.size() < size_t(p.N) * row_w_bytes || p.q4_sb.size() < size_t(p.N) * row_sb_elems) return;
    const size_t w_base = size_t(row) * row_w_bytes;
    const size_t sb_base = size_t(row) * row_sb_elems;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const float sc = bf16_bits_to_f32(p.q4_sb[sb_base + size_t(g) * 2u + 0u]);
        const float bi = bf16_bits_to_f32(p.q4_sb[sb_base + size_t(g) * 2u + 1u]);
        const size_t gw_off = w_base + size_t(g) * 64u;
        float* dst = out_f32 + size_t(g) * 128u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const uint8_t pk = p.q4_w[gw_off + j];
            dst[j * 2u + 0u] = bf16_bits_to_f32(f32_to_bf16_rne(std::fmaf(float(pk & 0xFu), sc, bi)));
            dst[j * 2u + 1u] = bf16_bits_to_f32(f32_to_bf16_rne(std::fmaf(float((pk >> 4) & 0xFu), sc, bi)));
        }
    }
}

float canonical_mtp_q3_scale_shift(uint32_t mtp_layer_idx) {
    switch (mtp_layer_idx) {
        case 0u: return kP9DsparkQ3ScaleShift0; // 1024.0f
        case 1u: return kP9DsparkQ3ScaleShift1; // 1024.0f
        case 2u: return kP9DsparkQ3ScaleShift2; //  256.0f
        default:
            throw std::out_of_range("canonical_mtp_q3_scale_shift: mtp_layer_idx must be in [0..2]");
    }
}

DsparkQ3G64AffineOptClipPacked pack_q3_g64_aff_u8_e4m3_optclip(
    const float* w_f32,
    uint32_t N,
    uint32_t K,
    float scale_shift,
    uint32_t num_threads,
    uint64_t* out_sat_count)
{
    if (!w_f32 || N == 0u || K == 0u || (K % 64u) != 0u || !(scale_shift > 0.0f) || !std::isfinite(scale_shift)) {
        throw std::invalid_argument("pack_q3_g64_aff_u8_e4m3_optclip: invalid args");
    }
    DsparkQ3G64AffineOptClipPacked out;
    out.N = N;
    out.K = K;
    out.group_size = 64u;
    out.scale_shift = scale_shift;
    const uint32_t n_groups = K / 64u;
    out.q3_w.resize(size_t(N) * size_t(n_groups) * 6u, 0u);
    out.q3_meta.resize(size_t(N) * size_t(n_groups) * 2u, 0u);

    std::atomic<uint64_t> sat_total{0ULL};
    const uint32_t n_thr = effective_pack_threads(num_threads, N);
    const float inv_shift = 1.0f / scale_shift;
    static constexpr float kClipRatios[5] = {1.0f, 0.94f, 0.88f, 0.82f, 0.76f};

    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(N) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(N) * (t + 1u)) / n_thr);
        uint64_t local_sat = 0ULL;
        for (uint32_t r = r0; r < r1; ++r) {
            const float* src_row = w_f32 + size_t(r) * size_t(K);
            uint32_t* dst_w_row = out.q3_w.data() + size_t(r) * size_t(n_groups) * 6u;
            uint8_t* dst_m_row = out.q3_meta.data() + size_t(r) * size_t(n_groups) * 2u;
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const float* grp = src_row + size_t(g) * 64u;
                float mn = std::numeric_limits<float>::infinity();
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const float v = std::isfinite(grp[j]) ? grp[j] : 0.0f;
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                const float mid = 0.5f * (mx + mn);
                const float half = 0.5f * (mx - mn);

                double best_err = std::numeric_limits<double>::infinity();
                uint8_t best_sc_e4m3 = 0u;
                uint8_t best_zp_u8 = 0u;
                uint8_t best_q[64]{};

                for (float ratio : kClipRatios) {
                    const float lo = mid - half * ratio;
                    const float hi = mid + half * ratio;
                    const float sc = std::max((hi - lo) * (1.0f / 7.0f), 1e-30f);
                    uint64_t try_sat = 0ULL;
                    const uint8_t sc_b = f32_to_e4m3fn_finite_host(sc * scale_shift, &try_sat);
                    const float q_sc = std::max(fp8_e4m3fn_to_f32_host(sc_b) * inv_shift, 1e-30f);
                    const float zp_f = std::clamp(std::nearbyint((-lo / q_sc) * (255.0f / 7.0f)), 0.0f, 255.0f);
                    const uint8_t zp_u8 = uint8_t(zp_f);
                    const float zp = float(zp_u8) * (7.0f / 255.0f);

                    double err = 0.0;
                    uint8_t q_tmp[64];
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        const float v = std::isfinite(grp[j]) ? grp[j] : 0.0f;
                        const int qi = std::clamp(int(std::nearbyint(v / q_sc + zp)), 0, 7);
                        q_tmp[j] = uint8_t(qi);
                        const double wq = double((float(qi) - zp) * q_sc);
                        const double diff = wq - double(v);
                        err += diff * diff;
                    }
                    if (err < best_err) {
                        best_err = err;
                        best_sc_e4m3 = sc_b;
                        best_zp_u8 = zp_u8;
                        std::memcpy(best_q, q_tmp, 64);
                    }
                }
                if ((best_sc_e4m3 & 0x7Fu) == 0x7Eu) {
                    // Check whether true unclipped sc exceeded 448/shift
                    const float sc_full = (mx - mn) * (1.0f / 7.0f);
                    if (sc_full * scale_shift > 448.0f) ++local_sat;
                }
                uint32_t pk[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const uint32_t bit = j * 3u;
                    const uint32_t wi = bit >> 5;
                    const uint32_t bo = bit & 31u;
                    const uint32_t qv = uint32_t(best_q[j] & 7u);
                    pk[wi] |= (qv << bo);
                    if (bo > 29u) {
                        pk[wi + 1u] |= (qv >> (32u - bo));
                    }
                }
                std::memcpy(dst_w_row + size_t(g) * 6u, pk, sizeof(pk));
                dst_m_row[size_t(g) * 2u + 0u] = best_sc_e4m3;
                dst_m_row[size_t(g) * 2u + 1u] = best_zp_u8;
            }
        }
        sat_total.fetch_add(local_sat, std::memory_order_relaxed);
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    if (out_sat_count) *out_sat_count = sat_total.load(std::memory_order_relaxed);
    return out;
}

void dequant_q3_g64_aff_u8_e4m3_row(const DsparkQ3G64AffineOptClipPacked& p, uint32_t row, float* out_f32) {
    const uint32_t n_groups = p.K / 64u;
    const float inv_shift = 1.0f / p.scale_shift;
    const uint32_t* src_w = p.q3_w.data() + size_t(row) * size_t(n_groups) * 6u;
    const uint8_t* src_m = p.q3_meta.data() + size_t(row) * size_t(n_groups) * 2u;
    for (uint32_t g = 0u; g < n_groups; ++g) {
        const uint32_t* pk = src_w + size_t(g) * 6u;
        const float q_sc = std::max(fp8_e4m3fn_to_f32_host(src_m[size_t(g) * 2u + 0u]) * inv_shift, 1e-30f);
        const float zp = float(src_m[size_t(g) * 2u + 1u]) * (7.0f / 255.0f);
        float* dst = out_f32 + size_t(g) * 64u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const uint32_t bit = j * 3u;
            const uint32_t wi = bit >> 5;
            const uint32_t bo = bit & 31u;
            uint32_t qv = (pk[wi] >> bo) & 7u;
            if (bo > 29u) {
                qv = ((pk[wi] >> bo) | (pk[wi + 1u] << (32u - bo))) & 7u;
            }
            dst[j] = (float(qv) - zp) * q_sc;
        }
    }
}

bool parse_mtp_prune_spec(
    const std::string& spec,
    std::array<bool, kDsparkNumLayers>& enable_out)
{
    enable_out = {false, false, false};
    if (spec.empty() || spec == "0" || spec == "false" || spec == "off") {
        return true;
    }
    if (spec == "1" || spec == "true" || spec == "on" || spec == "all") {
        enable_out = {true, true, true};
        return true;
    }
    size_t pos = 0;
    uint32_t idx = 0;
    while (idx < kDsparkNumLayers && pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        if (tok == "1" || tok == "true" || tok == "on") {
            enable_out[idx] = true;
        } else if (tok == "0" || tok == "false" || tok == "off") {
            enable_out[idx] = false;
        } else {
            return false;
        }
        ++idx;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return idx == kDsparkNumLayers;
}

std::vector<uint32_t> select_mtp_alive_experts_by_w2_zero(
    const uint8_t* w2_packed_u8,
    uint32_t num_experts,
    size_t bytes_per_expert,
    float zero_thresh)
{
    std::vector<uint32_t> kept;
    if (!w2_packed_u8 || num_experts == 0u || bytes_per_expert == 0u) return kept;
    kept.reserve(num_experts);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint8_t* row = w2_packed_u8 + size_t(e) * bytes_per_expert;
        uint64_t zero_nibs = 0ULL;
        const uint64_t total_nibs = uint64_t(bytes_per_expert) * 2ULL;
        for (size_t i = 0; i < bytes_per_expert; ++i) {
            const uint8_t b = row[i];
            if ((b & 0x07u) == 0u) ++zero_nibs; // +0.0 or -0.0 in E2M1
            if ((b & 0x70u) == 0u) ++zero_nibs;
        }
        const float frac = float(double(zero_nibs) / double(total_nibs));
        if (frac < zero_thresh) {
            kept.push_back(e);
        }
    }
    return kept;
}

std::vector<uint8_t> compact_mtp_rows_bytes(
    const uint8_t* src,
    uint32_t orig_experts,
    size_t bytes_per_expert,
    const std::vector<uint32_t>& kept_ids)
{
    std::vector<uint8_t> out(kept_ids.size() * bytes_per_expert, 0u);
    if (!src || bytes_per_expert == 0u) return out;
    for (size_t i = 0; i < kept_ids.size(); ++i) {
        const uint32_t e = kept_ids[i];
        if (e >= orig_experts) {
            throw std::out_of_range("compact_mtp_rows_bytes: kept expert id out of range");
        }
        std::memcpy(out.data() + i * bytes_per_expert, src + size_t(e) * bytes_per_expert, bytes_per_expert);
    }
    return out;
}

void roundtrip_mtp_experts_q3_stage_c(
    uint32_t mtp_layer_idx,
    uint32_t num_experts,
    uint32_t N,
    uint32_t K,
    const uint8_t* in_w_u8,
    const uint8_t* in_s_u8,
    std::vector<uint8_t>& out_w_u8,
    std::vector<uint8_t>& out_s_u8,
    uint64_t& out_q3_bytes,
    uint64_t& out_sat_count)
{
    const size_t w_stride = size_t(N) * size_t(K / 2u);
    const size_t s_stride = size_t(N) * size_t(K / 32u);
    out_w_u8.resize(size_t(num_experts) * w_stride);
    out_s_u8.resize(size_t(num_experts) * s_stride);
    out_q3_bytes = 0ULL;
    out_sat_count = 0ULL;

    const float shift = canonical_mtp_q3_scale_shift(mtp_layer_idx);
    std::vector<float> exp_f32(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<float> row_f32(static_cast<size_t>(K));
    std::vector<uint16_t> exp_bf16(static_cast<size_t>(N) * static_cast<size_t>(K));

    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint8_t* ew = in_w_u8 + size_t(e) * w_stride;
        const uint8_t* es = in_s_u8 + size_t(e) * s_stride;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* rw = ew + size_t(r) * size_t(K / 2u);
            const uint8_t* rs = es + size_t(r) * size_t(K / 32u);
            float* dst = exp_f32.data() + size_t(r) * size_t(K);
            for (uint32_t g = 0u; g < K / 32u; ++g) {
                const float sc = ue8m0_to_f32_host(rs[g]);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t pk = rw[size_t(g) * 16u + j];
                    dst[size_t(g) * 32u + j * 2u + 0u] = fp4_e2m1_to_f32_host(pk & 0xFu) * sc;
                    dst[size_t(g) * 32u + j * 2u + 1u] = fp4_e2m1_to_f32_host((pk >> 4) & 0xFu) * sc;
                }
            }
        }
        uint64_t sat_e = 0ULL;
        const auto q3 = pack_q3_g64_aff_u8_e4m3_optclip(exp_f32.data(), N, K, shift, 16u, &sat_e);
        out_q3_bytes += q3.total_bytes();
        out_sat_count += sat_e;

        for (uint32_t r = 0u; r < N; ++r) {
            dequant_q3_g64_aff_u8_e4m3_row(q3, r, row_f32.data());
            uint16_t* bd = exp_bf16.data() + size_t(r) * size_t(K);
            for (uint32_t c = 0u; c < K; ++c) {
                bd[c] = f32_to_bf16_rne(row_f32[c]);
            }
        }
        const auto rt_mx4 = pack_mxfp4_g32(exp_bf16.data(), N, K, 16u);
        std::memcpy(out_w_u8.data() + size_t(e) * w_stride, rt_mx4.fp4_w.data(), w_stride);
        std::memcpy(out_s_u8.data() + size_t(e) * s_stride, rt_mx4.scales_ue8m0.data(), s_stride);
    }
}

void roundtrip_mtp_dense_mxfp4_stage_c(
    uint32_t N,
    uint32_t K,
    const uint8_t* in_fp8_w,
    const uint8_t* in_s2d,
    std::vector<uint8_t>& out_fp8_w,
    std::vector<uint8_t>& out_s2d,
    uint64_t& out_mxfp4_bytes)
{
    const uint32_t nb = N / 32u;
    const uint32_t kb = K / 32u;
    std::vector<uint16_t> bf16(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (uint32_t r = 0u; r < N; ++r) {
        const uint32_t br = r >> 5;
        for (uint32_t c = 0u; c < K; ++c) {
            const uint8_t sc = in_s2d[static_cast<size_t>(br) * kb + (c >> 5)];
            const uint8_t code = in_fp8_w[static_cast<size_t>(r) * K + c];
            bf16[static_cast<size_t>(r) * K + c] = fp8_e4m3_ue8m0_to_bf16_bits(code, sc);
        }
    }
    const auto mx4 = pack_mxfp4_g32(bf16.data(), N, K, 16u);
    out_mxfp4_bytes = mx4.total_bytes();

    std::vector<float> row_f32(static_cast<size_t>(K));
    std::vector<float> rt_f32(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (uint32_t r = 0u; r < N; ++r) {
        dequant_mxfp4_g32_row(mx4, r, row_f32.data());
        std::memcpy(rt_f32.data() + static_cast<size_t>(r) * K, row_f32.data(), static_cast<size_t>(K) * sizeof(float));
    }

    out_fp8_w.assign(static_cast<size_t>(N) * static_cast<size_t>(K), 0u);
    out_s2d.assign(static_cast<size_t>(nb) * static_cast<size_t>(kb), 0u);
    for (uint32_t br = 0u; br < nb; ++br) {
        for (uint32_t bc = 0u; bc < kb; ++bc) {
            float amax = 0.0f;
            for (uint32_t rr = 0u; rr < 32u; ++rr) {
                const float* row = rt_f32.data() + static_cast<size_t>(br * 32u + rr) * K + bc * 32u;
                for (uint32_t cc = 0u; cc < 32u; ++cc) {
                    const float av = std::fabs(row[cc]);
                    if (std::isfinite(av) && av > amax) amax = av;
                }
            }
            uint8_t sc_u8 = 0u;
            float inv_sc = 0.0f;
            float inv_s2 = 1.0f;
            if (amax > 0.0f) {
                const float scaled = std::max(amax * (1.0f / 448.0f), 1e-38f);
                uint32_t ub = 0u;
                std::memcpy(&ub, &scaled, 4);
                const int ev = std::clamp(int((ub >> 23) & 0xFFu) - 127 + int((ub & 0x7FFFFFu) != 0u), -126, 127);
                sc_u8 = uint8_t(ev + 127);
                // FTZ-safe 2-normal-factor inverse scale so ev == 127 never shifts (127-127)<<23 == 0.0f!
                const int e1 = std::min(ev, 126);
                const uint32_t inv_b = uint32_t(127 - e1) << 23;
                std::memcpy(&inv_sc, &inv_b, 4);
                inv_s2 = (ev >= 127) ? 0.5f : 1.0f;
            }
            out_s2d[static_cast<size_t>(br) * kb + bc] = sc_u8;
            for (uint32_t rr = 0u; rr < 32u; ++rr) {
                const float* row = rt_f32.data() + static_cast<size_t>(br * 32u + rr) * K + bc * 32u;
                uint8_t* dst = out_fp8_w.data() + static_cast<size_t>(br * 32u + rr) * K + bc * 32u;
                for (uint32_t cc = 0u; cc < 32u; ++cc) {
                    dst[cc] = f32_to_e4m3fn_finite_host((row[cc] * inv_sc) * inv_s2, nullptr);
                }
            }
        }
    }
}



V41InlineRopeParams build_inline_yarn_rope_params(
    float rope_theta,
    float compress_rope_theta,
    uint32_t original_seq_len,
    float rope_factor,
    float beta_fast,
    float beta_slow)
{
    V41InlineRopeParams out{};
    out.rope_theta = rope_theta;
    out.compress_rope_theta = compress_rope_theta;
    out.rope_factor = rope_factor;
    out.beta_fast = beta_fast;
    out.beta_slow = beta_slow;
    out.original_seq_len = original_seq_len;
    out.rope_mode = kRopeModeInlineYarn;

    const double d = double(kRopeHeadDim);
    for (uint32_t i = 0u; i < kRopePairs; ++i) {
        const float exp_f = float(2u * i) / float(kRopeHeadDim);
        const float p10 = float(std::pow(double(rope_theta), double(exp_f)));
        out.inv_freq_10k[i] = 1.0f / p10;

        const float pcomp = float(std::pow(double(compress_rope_theta), double(exp_f)));
        float fcomp = 1.0f / pcomp;
        if (original_seq_len > 0u && rope_factor > 1.0f) {
            constexpr double kTwoPi = 6.28318530717958647692;
            auto corrected = [&](double rotations) -> double {
                return d * std::log(double(original_seq_len) / (rotations * kTwoPi)) /
                       (2.0 * std::log(double(compress_rope_theta)));
            };
            const double low = std::max(std::floor(corrected(double(beta_fast))), 0.0);
            const double high = std::min(std::ceil(corrected(double(beta_slow))), d - 1.0);
            const float denom = float(std::max(high - low, 1e-3));
            const float ramp = std::clamp((float(i) - float(low)) / denom, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            // Exact V4.1-1214 formula (NO mscale factor!)
            fcomp = (fcomp / rope_factor) * (1.0f - smooth) + fcomp * smooth;
        }
        out.inv_freq_comp[i] = fcomp;
    }
    return out;
}

std::array<uint32_t, 4> philox4x32_10_cpu(
    std::array<uint32_t, 4> ctr,
    std::array<uint32_t, 2> key)
{
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    for (uint32_t r = 0u; r < 10u; ++r) {
        const uint64_t p0 = uint64_t(kM0) * uint64_t(ctr[0]);
        const uint64_t p1 = uint64_t(kM1) * uint64_t(ctr[2]);
        const uint32_t hi0 = uint32_t(p0 >> 32);
        const uint32_t lo0 = uint32_t(p0 & 0xFFFFFFFFu);
        const uint32_t hi1 = uint32_t(p1 >> 32);
        const uint32_t lo1 = uint32_t(p1 & 0xFFFFFFFFu);
        ctr = {hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0};
        key[0] += kW0;
        key[1] += kW1;
    }
    return ctr;
}

float philox_u32_to_u01(uint32_t r) {
    // Exact 23-bit FP32 midpoint in [2^-24, 1 - 2^-24]: strictly in (0, 1), never rounds to 0.0f or 1.0f!
    return (float(r >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

} // namespace omlx::v41::dspark
