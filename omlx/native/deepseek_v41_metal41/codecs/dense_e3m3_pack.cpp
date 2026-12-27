// SPDX-License-Identifier: MIT
// Campaign UP-6 Pillar UP6-P2: MXFP7 E3M3 Offline-Permuted 7xuint32 Packer & Policy

#include "dense_e3m3_pack.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace omlx::v41::codecs {

namespace {

// Exact E4M3FN magnitude LUT (indices 0..127; 0x7F is NaN -> 0.0f sentinel, caller validates first).
struct E3m3Tables {
    float e4m3_mag[128]{};
    float e3m3_pos[64]{};
    uint8_t qidx_lut[31][128]{}; // ds in [-20..10] -> index = ds + 20
    static constexpr int kDsMin = -20;
    static constexpr int kDsMax = 10;

    E3m3Tables() noexcept {
        for (int b = 0; b < 128; ++b) {
            const int exp = (b >> 3) & 0xF;
            const int man = b & 0x7;
            if (exp == 15 && man == 7) {
                e4m3_mag[b] = 0.0f;
            } else if (exp == 0) {
                e4m3_mag[b] = (float(man) / 8.0f) * std::ldexp(1.0f, -6);
            } else {
                e4m3_mag[b] = (1.0f + float(man) / 8.0f) * std::ldexp(1.0f, exp - 7);
            }
        }
        // E3M3 positive magnitude grid (6-bit {e[2:0], m[2:0]} -> index 0..63, bias=3, max=30.0)
        for (int m = 0; m < 8; ++m) {
            e3m3_pos[m] = (float(m) / 8.0f) * std::ldexp(1.0f, -2);
        }
        for (int e = 1; e < 8; ++e) {
            for (int m = 0; m < 8; ++m) {
                e3m3_pos[e * 8 + m] = (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 3);
            }
        }
        // Precompute IEEE RNE quantization LUT for ds in [-20..10]
        for (int ds = kDsMin; ds <= kDsMax; ++ds) {
            const int di = ds - kDsMin;
            const double sc_inv = std::ldexp(1.0, -ds);
            for (int m = 0; m < 128; ++m) {
                if (m == 0x7F) {
                    qidx_lut[di][m] = 0u;
                    continue;
                }
                const double scaled = double(e4m3_mag[m]) * sc_inv;
                int idx = 0;
                if (scaled >= double(e3m3_pos[63])) {
                    idx = 63;
                } else if (scaled <= 0.0) {
                    idx = 0;
                } else {
                    int hi = 0;
                    while (hi < 64 && double(e3m3_pos[hi]) < scaled) {
                        ++hi;
                    }
                    if (hi == 0) {
                        idx = 0;
                    } else if (hi >= 64) {
                        idx = 63;
                    } else {
                        const int lo = hi - 1;
                        const double dl = scaled - double(e3m3_pos[lo]);
                        const double dh = double(e3m3_pos[hi]) - scaled;
                        if (dl < dh) {
                            idx = lo;
                        } else if (dh < dl) {
                            idx = hi;
                        } else {
                            // IEEE round-half-to-even (RNE)
                            idx = ((lo & 1) == 0) ? lo : hi;
                        }
                    }
                }
                qidx_lut[di][m] = static_cast<uint8_t>(idx);
            }
        }
    }
};

const E3m3Tables& tables() noexcept {
    static const E3m3Tables t;
    return t;
}

inline uint8_t quantize_single_e4m3_mag_rne(float v_mag, int ds) noexcept {
    const auto& t = tables();
    if (ds >= E3m3Tables::kDsMin && ds <= E3m3Tables::kDsMax) {
        // Not used here when caller has raw byte; fallback scalar path:
    }
    const double scaled = std::ldexp(double(v_mag), -ds);
    if (scaled >= double(t.e3m3_pos[63])) return 63u;
    if (scaled <= 0.0) return 0u;
    int hi = 0;
    while (hi < 64 && double(t.e3m3_pos[hi]) < scaled) ++hi;
    if (hi == 0) return 0u;
    if (hi >= 64) return 63u;
    const int lo = hi - 1;
    const double dl = scaled - double(t.e3m3_pos[lo]);
    const double dh = double(t.e3m3_pos[hi]) - scaled;
    if (dl < dh) return static_cast<uint8_t>(lo);
    if (dh < dl) return static_cast<uint8_t>(hi);
    return static_cast<uint8_t>(((lo & 1) == 0) ? lo : hi);
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_u16_rne(float f) noexcept {
    const uint32_t u = f32_bits(f);
    const uint32_t exp = (u >> 23) & 0xFFu;
    if (exp == 0xFFu && (u & 0x7FFFFFu) != 0u) {
        return 0x7FC0u; // canonical qNaN
    }
    if (exp == 0xFFu) {
        return static_cast<uint16_t>(u >> 16); // +-Inf
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float bf16_u16_to_f32(uint16_t b) noexcept {
    return bits_f32(uint32_t(b) << 16);
}

// IEEE-754 binary16 -> float32 (exact, preserving subnormals!)
inline float fp16_u16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t(h) >> 10) & 0x1Fu;
    const uint32_t man  = uint32_t(h) & 0x3FFu;
    if (exp == 0u) {
        if (man == 0u) return bits_f32(sign);
        const float val = std::ldexp(float(man) / 1024.0f, -14);
        return (sign != 0u) ? -val : val;
    }
    if (exp == 31u) {
        return bits_f32(sign | 0x7F800000u | (man << 13));
    }
    return bits_f32(sign | ((exp + 112u) << 23) | (man << 13));
}

// Exact IEEE-754 binary16 RNE multiply (matching non-FTZ half2 hmul)
inline uint16_t fp16_mul_rne_noftz(uint16_t a, uint16_t b) noexcept {
    const float fa = fp16_u16_to_f32(a);
    const float fb = fp16_u16_to_f32(b);
    const double prod = double(fa) * double(fb);
    const uint32_t sign = ((uint32_t(a) ^ uint32_t(b)) & 0x8000u);
    if (prod == 0.0) return static_cast<uint16_t>(sign);
    const double ap = std::fabs(prod);
    if (ap >= 65520.0) return static_cast<uint16_t>(sign | 0x7C00u);
    int e = 0;
    double sig = std::frexp(ap, &e); // ap = sig * 2^e, sig in [0.5, 1)
    sig *= 2.0; e -= 1;              // ap = sig * 2^e, sig in [1, 2)
    if (e >= -14) {
        const double scaled = (sig - 1.0) * 1024.0;
        const double fl = std::floor(scaled);
        const double rem = scaled - fl;
        uint32_t m = static_cast<uint32_t>(fl);
        if (rem > 0.5 || (rem == 0.5 && (m & 1u) != 0u)) ++m;
        int he = e + 15;
        if (m == 1024u) { m = 0u; ++he; }
        if (he >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (uint32_t(he) << 10) | m);
    }
    // Subnormal: units of 2^-24
    const double scaled = std::ldexp(ap, 24);
    const double fl = std::floor(scaled);
    const double rem = scaled - fl;
    uint32_t m = static_cast<uint32_t>(fl);
    if (rem > 0.5 || (rem == 0.5 && (m & 1u) != 0u)) ++m;
    return static_cast<uint16_t>(sign | m);
}

// Locked UP-6 v3 RT1-D1 / RT2-D1 exact < 65.0 dB tensor sets:
//   engram.wkv (2): {1, 14}
//   idx_wqb    (8): {2, 8, 14, 20, 24, 28, 32, 36} (< 65 dB: {14, 32})
//   sh_w1  (7<65):  {7, 9, 11, 14, 19, 23, 33}
//   sh_w2 (11<65):  {7, 13, 14, 16, 19, 34, 35, 36, 37, 38, 39}
//   sh_w3  (7<65):  {14, 33, 34, 35, 36, 37, 38}
inline bool is_layer_in_bitmask(uint32_t layer_idx, uint64_t mask) noexcept {
    return (layer_idx < 64u) && (((mask >> layer_idx) & 1ULL) != 0ULL);
}

constexpr uint64_t kIdxPresentMask =
    (1ULL << 2) | (1ULL << 8) | (1ULL << 14) | (1ULL << 20) |
    (1ULL << 24) | (1ULL << 28) | (1ULL << 32) | (1ULL << 36);
constexpr uint64_t kIdxLt65Mask = (1ULL << 14) | (1ULL << 32);
constexpr uint64_t kEngramPresentMask = (1ULL << 1) | (1ULL << 14);

constexpr uint64_t kShW1Lt65Mask =
    (1ULL << 7) | (1ULL << 9) | (1ULL << 11) | (1ULL << 14) |
    (1ULL << 19) | (1ULL << 23) | (1ULL << 33);
constexpr uint64_t kShW2Lt65Mask =
    (1ULL << 7) | (1ULL << 13) | (1ULL << 14) | (1ULL << 16) |
    (1ULL << 19) | (1ULL << 34) | (1ULL << 35) | (1ULL << 36) |
    (1ULL << 37) | (1ULL << 38) | (1ULL << 39);
constexpr uint64_t kShW3Lt65Mask =
    (1ULL << 14) | (1ULL << 33) | (1ULL << 34) | (1ULL << 35) |
    (1ULL << 36) | (1ULL << 37) | (1ULL << 38);

} // namespace

// ============================================================================
// 1. ELIGIBILITY POLICY & ENV PARSING (Strictly fail-closed OFF by default!)
// ============================================================================

DenseE3m3Policy parse_dense_e3m3_policy_from_env() noexcept {
    DenseE3m3Policy pol{};
    const char* en = std::getenv("V41_OPT_IN_UP6_P2_DENSE_E3M3");
    pol.enabled = (en != nullptr && std::strcmp(en, "1") == 0);

    if (const char* sub = std::getenv("V41_UP6_P2_SUBSET")) {
        if (std::strcmp(sub, "301") == 0)      pol.subset = DenseE3m3Subset::kGe65dB301;
        else if (std::strcmp(sub, "319") == 0) pol.subset = DenseE3m3Subset::kExclEngIdxL39ShW2_319;
        else if (std::strcmp(sub, "200") == 0) pol.subset = DenseE3m3Subset::kAttnOnly200;
        else if (std::strcmp(sub, "330") == 0) pol.subset = DenseE3m3Subset::kAll330;
        else                                   pol.subset = DenseE3m3Subset::kDefault295;
    }

    if (const char* lay = std::getenv("V41_UP6_P2_LAYOUT")) {
        if (std::strcmp(lay, "rm_bk256") == 0) pol.layout = DenseE3m3Layout::kRmBk256;
        else                                   pol.layout = DenseE3m3Layout::kTile64;
    }

    if (const char* unp = std::getenv("V41_UP6_P2_UNPACK")) {
        if (std::strcmp(unp, "bf2_fma") == 0)      pol.unpack_mode = DenseE3m3UnpackMode::kBf2Fma;
        else if (std::strcmp(unp, "h2_hmul") == 0) pol.unpack_mode = DenseE3m3UnpackMode::kHalf2Hmul;
        else                                       pol.unpack_mode = DenseE3m3UnpackMode::kHalf2ToF32;
    }
    return pol;
}

bool is_dense_e3m3_layer_family_present(uint32_t layer_idx, DenseE3m3Family fam) noexcept {
    if (layer_idx >= kNumLayers) return false;
    switch (fam) {
        case DenseE3m3Family::kIdxWqb:    return is_layer_in_bitmask(layer_idx, kIdxPresentMask);
        case DenseE3m3Family::kEngramWkv: return is_layer_in_bitmask(layer_idx, kEngramPresentMask);
        default:                          return true;
    }
}

bool is_dense_e3m3_eligible(uint32_t layer_idx, DenseE3m3Family fam, DenseE3m3Subset subset) noexcept {
    if (!is_dense_e3m3_layer_family_present(layer_idx, fam)) return false;
    switch (subset) {
        case DenseE3m3Subset::kAll330:
            return true;
        case DenseE3m3Subset::kAttnOnly200:
            return fam == DenseE3m3Family::kWqA || fam == DenseE3m3Family::kWkv ||
                   fam == DenseE3m3Family::kWqB || fam == DenseE3m3Family::kWoA ||
                   fam == DenseE3m3Family::kWoB;
        case DenseE3m3Subset::kExclEngIdxL39ShW2_319:
            if (fam == DenseE3m3Family::kEngramWkv || fam == DenseE3m3Family::kIdxWqb) return false;
            if (fam == DenseE3m3Family::kShW2 && layer_idx == 39u) return false;
            return true;
        case DenseE3m3Subset::kGe65dB301:
            if (fam == DenseE3m3Family::kEngramWkv) return false;
            if (fam == DenseE3m3Family::kIdxWqb)    return !is_layer_in_bitmask(layer_idx, kIdxLt65Mask);
            if (fam == DenseE3m3Family::kShW1)      return !is_layer_in_bitmask(layer_idx, kShW1Lt65Mask);
            if (fam == DenseE3m3Family::kShW2)      return !is_layer_in_bitmask(layer_idx, kShW2Lt65Mask);
            if (fam == DenseE3m3Family::kShW3)      return !is_layer_in_bitmask(layer_idx, kShW3Lt65Mask);
            return true;
        case DenseE3m3Subset::kDefault295:
        default:
            if (fam == DenseE3m3Family::kEngramWkv || fam == DenseE3m3Family::kIdxWqb) return false;
            if (fam == DenseE3m3Family::kShW1)      return !is_layer_in_bitmask(layer_idx, kShW1Lt65Mask);
            if (fam == DenseE3m3Family::kShW2)      return !is_layer_in_bitmask(layer_idx, kShW2Lt65Mask);
            if (fam == DenseE3m3Family::kShW3)      return !is_layer_in_bitmask(layer_idx, kShW3Lt65Mask);
            return true;
    }
}

bool is_dense_e3m3_eligible(const DenseE3m3Policy& policy, uint32_t layer_idx, DenseE3m3Family fam) noexcept {
    if (!policy.enabled) return false;
    if (!is_dense_e3m3_layer_family_present(layer_idx, fam)) return false;
    if (policy.use_custom_mask) {
        return (policy.custom_layer_family_mask[layer_idx] & dense_e3m3_family_bit(fam)) != 0u;
    }
    return is_dense_e3m3_eligible(layer_idx, fam, policy.subset);
}

uint32_t count_dense_e3m3_eligible(DenseE3m3Subset subset) noexcept {
    uint32_t count = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t f = 0u; f < kDenseE3m3FamilyCount; ++f) {
            if (is_dense_e3m3_eligible(l, static_cast<DenseE3m3Family>(f), subset)) {
                ++count;
            }
        }
    }
    return count;
}

// ============================================================================
// 2. OFFLINE-PERMUTED 7xuint32 PACK / UNPACK (84 INNER / 88 TOTAL IALU)
// ============================================================================

void pack_e3m3_32_to_7xu32(const uint8_t codes7[32], uint32_t out_u[7]) noexcept {
    // Pair 14 = (w[28], w[30]), Pair 15 = (w[29], w[31])
    const uint32_t p14_lo_em = uint32_t(codes7[28] & 0x3Fu);
    const uint32_t p14_hi_em = uint32_t(codes7[30] & 0x3Fu);
    const uint32_t p14_lo_s  = uint32_t((codes7[28] >> 6) & 1u);
    const uint32_t p14_hi_s  = uint32_t((codes7[30] >> 6) & 1u);

    const uint32_t p15_lo_em = uint32_t(codes7[29] & 0x3Fu);
    const uint32_t p15_hi_em = uint32_t(codes7[31] & 0x3Fu);
    const uint32_t p15_lo_s  = uint32_t((codes7[29] >> 6) & 1u);
    const uint32_t p15_hi_s  = uint32_t((codes7[31] >> 6) & 1u);

    for (uint32_t w = 0u; w < 7u; ++w) {
        const uint32_t pa_lo = uint32_t(codes7[4u * w + 0u] & 0x7Fu);
        const uint32_t pa_hi = uint32_t(codes7[4u * w + 2u] & 0x7Fu);
        const uint32_t pb_lo = uint32_t(codes7[4u * w + 1u] & 0x7Fu);
        const uint32_t pb_hi = uint32_t(codes7[4u * w + 3u] & 0x7Fu);

        uint32_t top_lo = 0u;
        uint32_t top_hi = 0u;
        if (w < 3u) {
            top_lo = (p14_lo_em >> (2u * w)) & 3u;
            top_hi = (p14_hi_em >> (2u * w)) & 3u;
        } else if (w < 6u) {
            top_lo = (p15_lo_em >> (2u * (w - 3u))) & 3u;
            top_hi = (p15_hi_em >> (2u * (w - 3u))) & 3u;
        } else {
            top_lo = p14_lo_s | (p15_lo_s << 1);
            top_hi = p14_hi_s | (p15_hi_s << 1);
        }

        const uint32_t lo16 = pa_lo | (pb_lo << 7) | (top_lo << 14);
        const uint32_t hi16 = pa_hi | (pb_hi << 7) | (top_hi << 14);
        out_u[w] = lo16 | (hi16 << 16);
    }
}

void unpack_e3m3_7xu32_to_half2_u32(const uint32_t in_u[7], uint32_t out_h2[16]) noexcept {
    constexpr uint32_t kMaskEm = 0x1F801F80u;
    constexpr uint32_t kMaskS  = 0x80008000u;
    // Exact 84 inner-loop raw MSL IALU: 7*(5+4) + 11 + 10 = 84
    for (uint32_t w = 0u; w < 7u; ++w) {
        const uint32_t uw = in_u[w];
        out_h2[2u * w + 0u] = ((uw << 7) & kMaskEm) | ((uw << 9) & kMaskS);
        out_h2[2u * w + 1u] = (uw & kMaskEm) | ((uw << 2) & kMaskS);
    }
    const uint32_t u0 = in_u[0], u1 = in_u[1], u2 = in_u[2];
    const uint32_t u3 = in_u[3], u4 = in_u[4], u5 = in_u[5], u6 = in_u[6];
    out_h2[14] = ((u0 >> 7) & 0x01800180u) | ((u1 >> 5) & 0x06000600u)
               | ((u2 >> 3) & 0x18001800u) | ((u6 << 1) & kMaskS);
    out_h2[15] = ((u3 >> 7) & 0x01800180u) | ((u4 >> 5) & 0x06000600u)
               | ((u5 >> 3) & 0x18001800u) | (u6 & kMaskS);
}

void unpack_e3m3_7xu32_to_codes(const uint32_t in_u[7], uint8_t out_codes7[32]) noexcept {
    uint32_t h2[16]{};
    unpack_e3m3_7xu32_to_half2_u32(in_u, h2);
    auto h16_to_c7 = [](uint32_t h) noexcept -> uint8_t {
        return static_cast<uint8_t>(((h >> 9) & 0x40u) | ((h >> 7) & 0x3Fu));
    };
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t a02 = h2[4u * i + 0u];
        const uint32_t a13 = h2[4u * i + 1u];
        const uint32_t b02 = h2[4u * i + 2u];
        const uint32_t b13 = h2[4u * i + 3u];
        out_codes7[8u * i + 0u] = h16_to_c7(a02 & 0xFFFFu);
        out_codes7[8u * i + 1u] = h16_to_c7(a13 & 0xFFFFu);
        out_codes7[8u * i + 2u] = h16_to_c7(a02 >> 16);
        out_codes7[8u * i + 3u] = h16_to_c7(a13 >> 16);
        out_codes7[8u * i + 4u] = h16_to_c7(b02 & 0xFFFFu);
        out_codes7[8u * i + 5u] = h16_to_c7(b13 & 0xFFFFu);
        out_codes7[8u * i + 6u] = h16_to_c7(b02 >> 16);
        out_codes7[8u * i + 7u] = h16_to_c7(b13 >> 16);
    }
}

// ============================================================================
// 3. E4M3FN NaN CHECK & EXACT E3M3 [0..255] EDGE DECODERS
// ============================================================================

bool e4m3fn_bytes_contain_nan(const void* data, size_t n_bytes) noexcept {
    if (!data || n_bytes == 0u) return false;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0u;
    constexpr uint64_t kMask7F = 0x7F7F7F7F7F7F7F7FULL;
    constexpr uint64_t kAdd01  = 0x0101010101010101ULL;
    constexpr uint64_t kBit80  = 0x8080808080808080ULL;
    while (off + 8u <= n_bytes) {
        uint64_t w64 = 0ULL;
        std::memcpy(&w64, p + off, sizeof(w64));
        if ((((w64 & kMask7F) + kAdd01) & kBit80) != 0ULL) return true;
        off += 8u;
    }
    while (off < n_bytes) {
        if ((p[off] & 0x7Fu) == 0x7Fu) return true;
        ++off;
    }
    return false;
}

uint16_t e3m3_scale_low_to_bf16_u16_exact(float f_times_2m12, uint8_t sc) noexcept {
    // 2^(sc + 36 - 127) * 2^-12 = 2^(sc - 127 + 24): guarantees normal FP32 for all sc in [0..5]
    const float f_hi = f_times_2m12 * bits_f32(uint32_t(sc + 36u) << 23);
    const uint32_t u = f32_bits(f_hi);
    const uint32_t sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) return static_cast<uint16_t>(sign16);
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return static_cast<uint16_t>(sign16 | (uint32_t(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp;
    if (shift >= 9) return static_cast<uint16_t>(sign16);
    const uint32_t sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint32_t q = sig8 >> uint32_t(shift);
    const uint32_t rem = sig8 & ((1u << uint32_t(shift)) - 1u);
    const uint32_t half_bit = 1u << uint32_t(shift - 1);
    const uint32_t inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign16 | (q + inc));
}

uint16_t e3m3_decode_code_sc_to_bf16_u16(
    uint8_t code7,
    uint8_t sc,
    DenseE3m3UnpackMode mode) noexcept
{
    if (sc == 255u) return 0x7FC0u; // qNaN
    const uint32_t c = uint32_t(code7 & 0x7Fu);
    const uint32_t s = (c >> 6) & 1u;
    const uint32_t em = c & 0x3Fu;
    const uint32_t e3 = (em >> 3) & 7u;
    const uint16_t h_raw = static_cast<uint16_t>((s << 15) | (em << 7));
    const float f_m12 = fp16_u16_to_f32(h_raw);

    if (mode == DenseE3m3UnpackMode::kBf2Fma && sc >= 4u && sc <= 250u) {
        const uint16_t bf_norm_u = static_cast<uint16_t>((s << 15) | ((em << 4) + ((uint32_t(sc) - 3u) << 7)));
        if (e3 != 0u) return bf_norm_u;
        const uint16_t sub_bias_u = static_cast<uint16_t>((s << 15) | ((uint32_t(sc) - 2u) << 7));
        const float sub_f = bf16_u16_to_f32(bf_norm_u) * 2.0f - bf16_u16_to_f32(sub_bias_u);
        return f32_to_bf16_u16_rne(sub_f);
    }

    if (mode == DenseE3m3UnpackMode::kHalf2Hmul && sc >= 108u && sc <= 130u) {
        // sc in [108..130] -> h_exp = sc - 100 in [8..30] (always normal FP16 scale factor!)
        const uint32_t h_exp = uint32_t(sc) - 100u;
        const uint16_t hs = static_cast<uint16_t>(h_exp << 10);
        const uint16_t prod_h = fp16_mul_rne_noftz(h_raw, hs);
        return f32_to_bf16_u16_rne(fp16_u16_to_f32(prod_h));
    }

    // Default fast path: sc in [6..242] -> 2^(sc-115) = (sc + 12u) << 23 (0 +Inf, 0 sign-wrap!)
    if (sc >= 6u && sc <= 242u) {
        const float scale = bits_f32(uint32_t(sc + 12u) << 23);
        return f32_to_bf16_u16_rne(f_m12 * scale);
    }
    if (sc < 6u) {
        return e3m3_scale_low_to_bf16_u16_exact(f_m12, sc);
    }
    // Cold upper edge sc in [243..254]: pre = 4096.0f (16x fix vs p4_ue8m0_edge_factors!), scale = 2^(sc-127)
    const float pre = 4096.0f;
    const float scale = bits_f32(uint32_t(sc) << 23);
    return f32_to_bf16_u16_rne((f_m12 * pre) * scale);
}

// ============================================================================
// 4. RNE-REFITTED TILE QUANTIZER & FULL-MATRIX PACKERS (Tile64 & RmBk256)
// ============================================================================

uint8_t quantize_e4m3fn_tile32_to_e3m3_rne(
    const uint8_t* tile_e4m3_1024,
    uint8_t s_e4m3,
    uint8_t* out_codes7_1024) noexcept
{
    if (s_e4m3 == 255u) {
        // Fail-closed: preserve UE8M0 NaN sentinel rather than silently clamping to 254!
        std::memset(out_codes7_1024, 0, 1024u);
        return 255u;
    }
    const auto& t = tables();
    float bmax = 0.0f;
    for (size_t i = 0u; i < 1024u; ++i) {
        const uint8_t mag = tile_e4m3_1024[i] & 0x7Fu;
        const float v = t.e4m3_mag[mag];
        if (v > bmax) bmax = v;
    }
    if (bmax <= 0.0f) {
        // Exact all-zero tile: preserve signs as +0.0, minimal valid scale 1
        std::memset(out_codes7_1024, 0, 1024u);
        return 1u;
    }
    // Exact RNE-refitted s_e3m3 = s_e4m3 + ceil(log2(bmax / 30.0)) (NEVER naive s_orig + 4!)
    const double bmax_ratio = (bmax > 0.0f) ? (double(bmax) / 30.0) : 1.0;
    const int ds_raw = static_cast<int>(std::ceil(std::log2(bmax_ratio)));
    const int s_unclamped = int(s_e4m3) + ds_raw;
    const int s_clamped = std::clamp(s_unclamped, 1, 254);
    const int ds_eff = s_clamped - int(s_e4m3);

    if (ds_eff >= E3m3Tables::kDsMin && ds_eff <= E3m3Tables::kDsMax) {
        const uint8_t* qrow = t.qidx_lut[ds_eff - E3m3Tables::kDsMin];
        for (size_t i = 0u; i < 1024u; ++i) {
            const uint8_t b = tile_e4m3_1024[i];
            const uint8_t s = (b >> 1) & 0x40u; // bit7 -> bit6
            out_codes7_1024[i] = static_cast<uint8_t>(s | qrow[b & 0x7Fu]);
        }
    } else {
        for (size_t i = 0u; i < 1024u; ++i) {
            const uint8_t b = tile_e4m3_1024[i];
            const uint8_t s = (b >> 1) & 0x40u;
            out_codes7_1024[i] = static_cast<uint8_t>(s | quantize_single_e4m3_mag_rne(t.e4m3_mag[b & 0x7Fu], ds_eff));
        }
    }
    return static_cast<uint8_t>(s_clamped);
}

bool pack_dense_e4m3fn_to_e3m3(
    const uint8_t* w_e4m3_nk,
    const uint8_t* s2d_e4m3_nb_kb,
    uint32_t N,
    uint32_t K,
    DenseE3m3Layout layout,
    DenseE3m3Packed& out,
    std::string* err_out,
    uint32_t num_threads)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (!w_e4m3_nk || !s2d_e4m3_nb_kb) return fail("UP6-P2: null input pointer");
    if (N == 0u || K == 0u) return fail("UP6-P2: zero matrix dimension");
    if (layout == DenseE3m3Layout::kTile64) {
        if ((N & 63u) != 0u || (K & 63u) != 0u) {
            return fail("UP6-P2 Tile64 requires N % 64 == 0 and K % 64 == 0");
        }
    } else {
        if ((N & 31u) != 0u || (K & 255u) != 0u) {
            return fail("UP6-P2 RmBk256 requires N % 32 == 0 and K % 256 == 0");
        }
    }

    // MANDATORY: Validate source E4M3FN bytes & UE8M0 scales pre-quantization
    // (and NEVER scan E3M3 output where 0x7F is finite -30.0!).
    const size_t total_w = size_t(N) * size_t(K);
    if (e4m3fn_bytes_contain_nan(w_e4m3_nk, total_w)) {
        return fail("UP6-P2: source E4M3FN weight contains NaN bytes (0x7F/0xFF); refusing quantize");
    }

    const uint32_t nb = N >> 5;
    const uint32_t kb = K >> 5;
    const size_t total_s = size_t(nb) * size_t(kb);
    for (size_t i = 0u; i < total_s; ++i) {
        if (s2d_e4m3_nb_kb[i] == 255u) {
            return fail("UP6-P2: source UE8M0 scale contains NaN (255u); refusing quantize");
        }
    }

    // Trigger static LUT init before parallel threads
    (void)tables();

    const uint32_t n_tiles64 = (N >> 6) * (K >> 6);

    out = DenseE3m3Packed{};
    out.n_rows = N;
    out.k_cols = K;
    out.layout = layout;
    out.s2d_e3m3.assign(size_t(nb) * size_t(kb), 0u);
    if (layout == DenseE3m3Layout::kTile64) {
        out.data_u32.assign(size_t(n_tiles64) * 896u, 0u);
    } else {
        out.data_u32.assign(size_t(N) * size_t(kb) * 7u, 0u);
    }

    std::atomic<uint8_t> g_min{255u};
    std::atomic<uint8_t> g_max{0u};
    std::atomic<uint64_t> g_0x7f{0ull};
    std::atomic<uint64_t> g_edge{0ull};
    std::atomic<uint64_t> g_ovf{0ull};

    // R2 watchdog cap: unconditionally clamp pack threads to [1u..16u] (even if caller passes >16u).
    const uint32_t nt = std::max(
        1u, std::min(16u, (num_threads > 0u) ? num_threads : std::thread::hardware_concurrency()));
    auto update_minmax = [&](uint8_t sc) noexcept {
        uint8_t cur = g_min.load(std::memory_order_relaxed);
        while (sc < cur && !g_min.compare_exchange_weak(cur, sc, std::memory_order_relaxed)) {}
        cur = g_max.load(std::memory_order_relaxed);
        while (sc > cur && !g_max.compare_exchange_weak(cur, sc, std::memory_order_relaxed)) {}
    };

    auto worker = [&](uint32_t tid) {
        uint8_t tile_in[1024];
        uint8_t tile_q[1024];
        uint64_t loc_7f = 0ull, loc_edge = 0ull, loc_ovf = 0ull;
        uint8_t loc_min = 255u, loc_max = 0u;

        for (uint32_t bi = tid; bi < nb; bi += nt) {
            const uint32_t r0 = bi << 5;
            for (uint32_t bj = 0u; bj < kb; ++bj) {
                const uint32_t c0 = bj << 5;
                for (uint32_t r = 0u; r < 32u; ++r) {
                    std::memcpy(tile_in + size_t(r) * 32u,
                                w_e4m3_nk + size_t(r0 + r) * size_t(K) + c0,
                                32u);
                }
                const uint8_t sc_e3 = quantize_e4m3fn_tile32_to_e3m3_rne(
                    tile_in, s2d_e4m3_nb_kb[size_t(bi) * size_t(kb) + bj], tile_q);
                out.s2d_e3m3[size_t(bi) * size_t(kb) + bj] = sc_e3;
                if (sc_e3 < loc_min) loc_min = sc_e3;
                if (sc_e3 > loc_max) loc_max = sc_e3;
                if (sc_e3 < 6u || sc_e3 > 242u) ++loc_edge;
                if (sc_e3 > 250u) ++loc_ovf;

                for (size_t i = 0u; i < 1024u; ++i) {
                    if (tile_q[i] == 0x7Fu) ++loc_7f;
                }

                for (uint32_t r = 0u; r < 32u; ++r) {
                    uint32_t u7[7]{};
                    pack_e3m3_32_to_7xu32(tile_q + size_t(r) * 32u, u7);
                    const uint32_t row = r0 + r;
                    if (layout == DenseE3m3Layout::kTile64) {
                        const uint32_t nt64 = row >> 6;
                        const uint32_t kt64 = bj >> 1;
                        const uint32_t r_loc = row & 63u;
                        const uint32_t h_k = bj & 1u;
                        const uint32_t g_idx = r_loc * 2u + h_k; // 0..127
                        const size_t tile_base = size_t(nt64 * (K >> 6) + kt64) * 896u;
                        // 3-subarray Tile64: +0 u0..3 (512 u32), +512 u4..5 (256 u32), +768 u6 (128 u32)
                        uint32_t* p0 = out.data_u32.data() + tile_base + size_t(g_idx) * 4u;
                        uint32_t* p1 = out.data_u32.data() + tile_base + 512u + size_t(g_idx) * 2u;
                        uint32_t* p2 = out.data_u32.data() + tile_base + 768u + size_t(g_idx);
                        p0[0] = u7[0]; p0[1] = u7[1]; p0[2] = u7[2]; p0[3] = u7[3];
                        p1[0] = u7[4]; p1[1] = u7[5];
                        p2[0] = u7[6];
                    } else {
                        uint32_t* dst = out.data_u32.data() + (size_t(row) * size_t(kb) + size_t(bj)) * 7u;
                        std::memcpy(dst, u7, sizeof(u7));
                    }
                }
            }
        }
        update_minmax(loc_min);
        if (loc_max > 0u) {
            uint8_t cur = g_max.load(std::memory_order_relaxed);
            while (loc_max > cur && !g_max.compare_exchange_weak(cur, loc_max, std::memory_order_relaxed)) {}
        }
        g_0x7f.fetch_add(loc_7f, std::memory_order_relaxed);
        g_edge.fetch_add(loc_edge, std::memory_order_relaxed);
        g_ovf.fetch_add(loc_ovf, std::memory_order_relaxed);
    };

    if (nt <= 1u || nb <= 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> pool;
        const uint32_t spawn = std::min(nt, nb);
        pool.reserve(spawn);
        for (uint32_t t = 0u; t < spawn; ++t) pool.emplace_back(worker, t);
        for (auto& th : pool) th.join();
    }

    out.min_sc = g_min.load();
    out.max_sc = g_max.load();
    out.count_0x7f_finite = g_0x7f.load();
    out.count_sc_edge = g_edge.load();
    out.count_sc_overflow = g_ovf.load();
    return true;
}

bool unpack_dense_e3m3_to_codes(
    const DenseE3m3Packed& packed,
    std::vector<uint8_t>& out_codes7_nk,
    std::string* err_out)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (packed.n_rows == 0u || packed.k_cols == 0u) return fail("Empty DenseE3m3Packed");
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t kb = K >> 5;
    out_codes7_nk.assign(size_t(N) * size_t(K), 0u);

    for (uint32_t row = 0u; row < N; ++row) {
        for (uint32_t bj = 0u; bj < kb; ++bj) {
            uint32_t u7[7]{};
            if (packed.layout == DenseE3m3Layout::kTile64) {
                const uint32_t nt64 = row >> 6;
                const uint32_t kt64 = bj >> 1;
                const uint32_t r_loc = row & 63u;
                const uint32_t h_k = bj & 1u;
                const uint32_t g_idx = r_loc * 2u + h_k;
                const size_t tile_base = size_t(nt64 * (K >> 6) + kt64) * 896u;
                const uint32_t* p0 = packed.data_u32.data() + tile_base + size_t(g_idx) * 4u;
                const uint32_t* p1 = packed.data_u32.data() + tile_base + 512u + size_t(g_idx) * 2u;
                const uint32_t* p2 = packed.data_u32.data() + tile_base + 768u + size_t(g_idx);
                u7[0] = p0[0]; u7[1] = p0[1]; u7[2] = p0[2]; u7[3] = p0[3];
                u7[4] = p1[0]; u7[5] = p1[1];
                u7[6] = p2[0];
            } else {
                const uint32_t* src = packed.data_u32.data() + (size_t(row) * size_t(kb) + size_t(bj)) * 7u;
                std::memcpy(u7, src, sizeof(u7));
            }
            unpack_e3m3_7xu32_to_codes(u7, out_codes7_nk.data() + size_t(row) * size_t(K) + size_t(bj) * 32u);
        }
    }
    return true;
}

size_t verify_dense_e3m3_codes_exact(
    const DenseE3m3Packed& packed,
    const uint8_t* expected_codes7_nk)
{
    if (!expected_codes7_nk) return size_t(-1);
    std::vector<uint8_t> got;
    if (!unpack_dense_e3m3_to_codes(packed, got, nullptr)) return size_t(-1);
    size_t diffs = 0u;
    for (size_t i = 0u; i < got.size(); ++i) {
        if (got[i] != expected_codes7_nk[i]) ++diffs;
    }
    return diffs;
}

} // namespace omlx::v41::codecs

extern "C" {

uint32_t v41_up6_p2_count_eligible(uint32_t subset) {
    return omlx::v41::codecs::count_dense_e3m3_eligible(
        static_cast<omlx::v41::codecs::DenseE3m3Subset>(subset));
}

int v41_up6_p2_is_eligible(uint32_t layer_idx, uint32_t family, uint32_t subset) {
    return omlx::v41::codecs::is_dense_e3m3_eligible(
        layer_idx,
        static_cast<omlx::v41::codecs::DenseE3m3Family>(family),
        static_cast<omlx::v41::codecs::DenseE3m3Subset>(subset)) ? 1 : 0;
}

void v41_up6_p2_pack_32(const uint8_t codes7[32], uint32_t out_u[7]) {
    omlx::v41::codecs::pack_e3m3_32_to_7xu32(codes7, out_u);
}

void v41_up6_p2_unpack_32_codes(const uint32_t in_u[7], uint8_t out_codes7[32]) {
    omlx::v41::codecs::unpack_e3m3_7xu32_to_codes(in_u, out_codes7);
}

uint16_t v41_up6_p2_decode_code_sc_bf16(uint8_t code7, uint8_t sc, uint32_t unpack_mode) {
    return omlx::v41::codecs::e3m3_decode_code_sc_to_bf16_u16(
        code7, sc, static_cast<omlx::v41::codecs::DenseE3m3UnpackMode>(unpack_mode));
}

} // extern "C"
