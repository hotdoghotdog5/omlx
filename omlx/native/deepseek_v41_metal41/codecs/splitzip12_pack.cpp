// SPDX-License-Identifier: MIT
// Pillar 7: SplitZip-12b Lossless BF16 Codec Implementation

#include "splitzip12_pack.h"
#include "../include/v41_pack_threads.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>

namespace omlx::v41::codecs {

SplitZip12Packed pack_splitzip12_bf16(
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint8_t exp_base,
    bool build_tile_index,
    uint32_t num_threads)
{
    if (!w_bf16 || n_rows == 0 || k_cols == 0 || (k_cols & 1u) != 0u) {
        throw std::invalid_argument("pack_splitzip12_bf16: invalid dimensions or null weight pointer");
    }
    if (uint32_t(exp_base) + 14u > 255u) {
        throw std::invalid_argument("pack_splitzip12_bf16: exp_base out of range");
    }
    if (build_tile_index && ((n_rows % 64u) != 0u || (k_cols % 64u) != 0u)) {
        throw std::invalid_argument("pack_splitzip12_bf16: build_tile_index requires N%64==0 and K%64==0");
    }

    SplitZip12Packed out;
    out.n_rows = n_rows;
    out.k_cols = k_cols;
    out.exp_base = exp_base;
    out.has_tile_index = build_tile_index;

    const size_t total_elems = size_t(n_rows) * size_t(k_cols);
    const size_t half_k = size_t(k_cols >> 1);
    out.sm_u8.resize(total_elems);
    out.exp4_pk.resize(size_t(n_rows) * half_k);
    out.row_esc_off.resize(size_t(n_rows) + 1u);

    const uint32_t n_thr = omlx::v41::resolve_v41_pack_threads(num_threads, n_rows);

    std::vector<uint32_t> row_esc_cnt(n_rows, 0u);
    std::vector<std::vector<std::pair<uint16_t, uint16_t>>> thr_escs(n_thr);

    const uint32_t exp_lo = uint32_t(exp_base);
    const uint32_t exp_hi = exp_lo + 15u; // exclusive: [exp_base .. exp_base + 14]

    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(n_rows) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(n_rows) * (t + 1u)) / n_thr);
        auto& el = thr_escs[t];
        el.reserve(size_t(r1 - r0) * 4u);

#if defined(__ARM_NEON) || defined(__aarch64__)
        const uint8x16_t vbase = vdupq_n_u8(exp_base);
        const uint8x16_t vmax14 = vdupq_n_u8(14u);
        const uint8x16_t v15 = vdupq_n_u8(15u);
        const uint16x8_t v7f = vdupq_n_u16(0x007Fu);
        const uint16x8_t v80 = vdupq_n_u16(0x0080u);
#endif

        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* wr = w_bf16 + size_t(r) * size_t(k_cols);
            uint8_t* sr = out.sm_u8.data() + size_t(r) * size_t(k_cols);
            uint8_t* er = out.exp4_pk.data() + size_t(r) * half_k;
            uint32_t cnt = 0u;
            uint32_t k = 0u;

#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; k + 16u <= k_cols; k += 16u) {
                const uint16x8_t b0 = vld1q_u16(wr + k);
                const uint16x8_t b1 = vld1q_u16(wr + k + 8u);

                const uint16x8_t sm0 = vorrq_u16(
                    vandq_u16(vshrq_n_u16(b0, 8), v80), vandq_u16(b0, v7f));
                const uint16x8_t sm1 = vorrq_u16(
                    vandq_u16(vshrq_n_u16(b1, 8), v80), vandq_u16(b1, v7f));
                vst1q_u8(sr + k, vcombine_u8(vmovn_u16(sm0), vmovn_u16(sm1)));

                const uint8x16_t exps = vcombine_u8(
                    vmovn_u16(vshrq_n_u16(b0, 7)), vmovn_u16(vshrq_n_u16(b1, 7)));
                const uint8x16_t delta = vsubq_u8(exps, vbase);
                const uint8x16_t is_esc = vcgtq_u8(delta, vmax14);
                const uint8x16_t code = vbslq_u8(is_esc, v15, delta);

                const uint8x8_t ev = vget_low_u8(vuzp1q_u8(code, code));
                const uint8x8_t od = vget_low_u8(vuzp2q_u8(code, code));
                vst1_u8(er + (k >> 1), vorr_u8(ev, vshl_n_u8(od, 4)));

                if (vmaxvq_u8(is_esc) != 0u) {
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint16_t bf = wr[k + j];
                        const uint8_t ex = uint8_t((bf >> 7) & 0xFFu);
                        if (uint8_t(ex - exp_base) > 14u) {
                            el.emplace_back(uint16_t(k + j), bf);
                            ++cnt;
                        }
                    }
                }
            }
#endif

            for (; k < k_cols; k += 2u) {
                const uint16_t bf0 = wr[k];
                const uint16_t bf1 = wr[k + 1u];

                const uint32_t s0 = (bf0 >> 15) & 1u;
                const uint32_t e0 = (bf0 >> 7) & 0xFFu;
                const uint32_t m0 = bf0 & 0x7Fu;
                sr[k] = uint8_t((s0 << 7) | m0);
                const bool esc0 = (e0 < exp_lo) || (e0 >= exp_hi);
                const uint8_t c0 = esc0 ? 15u : uint8_t(e0 - exp_lo);

                const uint32_t s1 = (bf1 >> 15) & 1u;
                const uint32_t e1 = (bf1 >> 7) & 0xFFu;
                const uint32_t m1 = bf1 & 0x7Fu;
                sr[k + 1u] = uint8_t((s1 << 7) | m1);
                const bool esc1 = (e1 < exp_lo) || (e1 >= exp_hi);
                const uint8_t c1 = esc1 ? 15u : uint8_t(e1 - exp_lo);

                er[k >> 1] = uint8_t(c0 | (c1 << 4));

                if (esc0) {
                    el.emplace_back(uint16_t(k), bf0);
                    ++cnt;
                }
                if (esc1) {
                    el.emplace_back(uint16_t(k + 1u), bf1);
                    ++cnt;
                }
            }
            row_esc_cnt[r] = cnt;
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0; t < n_thr; ++t) {
            threads.emplace_back(worker, t);
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    // Prefix sum row CSR offsets
    uint64_t total_esc = 0;
    for (uint32_t r = 0; r < n_rows; ++r) {
        out.row_esc_off[r] = uint32_t(total_esc);
        total_esc += row_esc_cnt[r];
    }
    out.row_esc_off[n_rows] = uint32_t(total_esc);

    out.esc_pos.resize(total_esc);
    out.esc_bf.resize(total_esc);
    uint64_t dst_idx = 0;
    for (uint32_t t = 0; t < n_thr; ++t) {
        for (const auto& kv : thr_escs[t]) {
            out.esc_pos[dst_idx] = kv.first;
            out.esc_bf[dst_idx] = kv.second;
            ++dst_idx;
        }
        thr_escs[t].clear();
        thr_escs[t].shrink_to_fit();
    }
    assert(dst_idx == total_esc);

    // Build tile-local (BN=64, BK=64) CSR escape table for inline tgmem patching BEFORE matmul2d
    if (build_tile_index) {
        const uint32_t n_ntiles = n_rows >> 6;
        const uint32_t n_ktiles = k_cols >> 6;
        const uint32_t n_tiles = n_ntiles * n_ktiles;
        out.tile_esc_off.assign(size_t(n_tiles) + 1u, 0u);

        std::vector<uint32_t> tile_cnt(n_tiles, 0u);
        for (uint32_t r = 0; r < n_rows; ++r) {
            const uint32_t nt = r >> 6;
            const uint32_t es = out.row_esc_off[r];
            const uint32_t ee = out.row_esc_off[r + 1u];
            for (uint32_t e = es; e < ee; ++e) {
                const uint32_t kt = uint32_t(out.esc_pos[e]) >> 6;
                ++tile_cnt[nt * n_ktiles + kt];
            }
        }

        uint64_t tile_tot = 0;
        for (uint32_t ti = 0; ti < n_tiles; ++ti) {
            out.tile_esc_off[ti] = uint32_t(tile_tot);
            tile_tot += tile_cnt[ti];
        }
        out.tile_esc_off[n_tiles] = uint32_t(tile_tot);
        assert(tile_tot == total_esc);

        out.tile_esc_val.resize(total_esc);
        std::vector<uint32_t> cur_off(out.tile_esc_off.begin(), out.tile_esc_off.begin() + n_tiles);
        for (uint32_t r = 0; r < n_rows; ++r) {
            const uint32_t nt = r >> 6;
            const uint32_t r_loc = r & 63u;
            const uint32_t es = out.row_esc_off[r];
            const uint32_t ee = out.row_esc_off[r + 1u];
            for (uint32_t e = es; e < ee; ++e) {
                const uint32_t kp = uint32_t(out.esc_pos[e]);
                const uint32_t kt = kp >> 6;
                const uint32_t k_loc = kp & 63u;
                const uint32_t loc = (r_loc << 6) | k_loc;
                const uint32_t packed_val = (uint32_t(out.esc_bf[e]) << 16) | loc;
                const uint32_t out_i = cur_off[nt * n_ktiles + kt]++;
                out.tile_esc_val[out_i] = packed_val;
            }
        }
    }

    return out;
}

void unpack_splitzip12_bf16(const SplitZip12Packed& packed, uint16_t* out_bf16) {
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t exp_base = uint32_t(packed.exp_base);
    const size_t half_k = size_t(K >> 1);

    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t* sr = packed.sm_u8.data() + size_t(r) * size_t(K);
        const uint8_t* er = packed.exp4_pk.data() + size_t(r) * half_k;
        uint16_t* dst = out_bf16 + size_t(r) * size_t(K);

        for (uint32_t k = 0; k < K; k += 2u) {
            const uint8_t ebyte = er[k >> 1];
            const uint32_t c0 = ebyte & 0xFu;
            const uint32_t c1 = ebyte >> 4;
            if (c0 != 15u) {
                const uint32_t s = sr[k];
                dst[k] = uint16_t(((s & 0x80u) << 8) | ((exp_base + c0) << 7) | (s & 0x7Fu));
            } else {
                dst[k] = 0u;
            }
            if (c1 != 15u) {
                const uint32_t s = sr[k + 1u];
                dst[k + 1u] = uint16_t(((s & 0x80u) << 8) | ((exp_base + c1) << 7) | (s & 0x7Fu));
            } else {
                dst[k + 1u] = 0u;
            }
        }
        const uint32_t es = packed.row_esc_off[r];
        const uint32_t ee = packed.row_esc_off[r + 1u];
        for (uint32_t e = es; e < ee; ++e) {
            dst[packed.esc_pos[e]] = packed.esc_bf[e];
        }
    }
}

void unpack_splitzip12_bf16_tiled(const SplitZip12Packed& packed, uint16_t* out_bf16) {
    if (!packed.has_tile_index) {
        throw std::invalid_argument("unpack_splitzip12_bf16_tiled: tile index not present");
    }
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t exp_base = uint32_t(packed.exp_base);
    const size_t half_k = size_t(K >> 1);
    const uint32_t n_ntiles = N >> 6;
    const uint32_t n_ktiles = K >> 6;

    for (uint32_t nt = 0; nt < n_ntiles; ++nt) {
        for (uint32_t kt = 0; kt < n_ktiles; ++kt) {
            uint16_t tile[64 * 64];
            for (uint32_t rl = 0; rl < 64u; ++rl) {
                const uint32_t r = (nt << 6) + rl;
                const size_t s_off = size_t(r) * size_t(K) + size_t(kt << 6);
                const size_t e_off = size_t(r) * half_k + size_t(kt << 5);
                for (uint32_t kl = 0; kl < 64u; kl += 2u) {
                    const uint8_t eb = packed.exp4_pk[e_off + (kl >> 1)];
                    const uint32_t c0 = eb & 0xFu;
                    const uint32_t c1 = eb >> 4;
                    if (c0 != 15u) {
                        const uint32_t s = packed.sm_u8[s_off + kl];
                        tile[(rl << 6) | kl] = uint16_t(((s & 0x80u) << 8) | ((exp_base + c0) << 7) | (s & 0x7Fu));
                    }
                    if (c1 != 15u) {
                        const uint32_t s = packed.sm_u8[s_off + kl + 1u];
                        tile[(rl << 6) | (kl + 1u)] = uint16_t(((s & 0x80u) << 8) | ((exp_base + c1) << 7) | (s & 0x7Fu));
                    }
                }
            }
            const uint32_t ti = nt * n_ktiles + kt;
            const uint32_t es = packed.tile_esc_off[ti];
            const uint32_t ee = packed.tile_esc_off[ti + 1u];
            for (uint32_t e = es; e < ee; ++e) {
                const uint32_t pv = packed.tile_esc_val[e];
                tile[pv & 0xFFFu] = uint16_t(pv >> 16);
            }
            for (uint32_t rl = 0; rl < 64u; ++rl) {
                const uint32_t r = (nt << 6) + rl;
                std::memcpy(out_bf16 + size_t(r) * size_t(K) + size_t(kt << 6), &tile[rl << 6], 64u * sizeof(uint16_t));
            }
        }
    }
}

size_t verify_splitzip12_exact(const uint16_t* orig_bf16, const SplitZip12Packed& packed) {
    const size_t total = size_t(packed.n_rows) * size_t(packed.k_cols);
    std::vector<uint16_t> decoded(total);
    unpack_splitzip12_bf16(packed, decoded.data());
    size_t mismatches = 0;
    for (size_t i = 0; i < total; ++i) {
        if (decoded[i] != orig_bf16[i]) ++mismatches;
    }
    if (packed.has_tile_index) {
        std::fill(decoded.begin(), decoded.end(), uint16_t(0xDEADu));
        unpack_splitzip12_bf16_tiled(packed, decoded.data());
        for (size_t i = 0; i < total; ++i) {
            if (decoded[i] != orig_bf16[i]) ++mismatches;
        }
    }
    return mismatches;
}

uint64_t packed_footprint_bytes(const SplitZip12Packed& packed) {
    uint64_t total = 0;
    total += packed.sm_u8.size() * sizeof(uint8_t);
    total += packed.exp4_pk.size() * sizeof(uint8_t);
    total += packed.row_esc_off.size() * sizeof(uint32_t);
    total += packed.esc_pos.size() * sizeof(uint16_t);
    total += packed.esc_bf.size() * sizeof(uint16_t);
    if (packed.has_tile_index) {
        total += packed.tile_esc_off.size() * sizeof(uint32_t);
        total += packed.tile_esc_val.size() * sizeof(uint32_t);
    }
    return total;
}

namespace {

static inline float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint16_t f32_to_fp16_bits(float f) noexcept {
    if (!std::isfinite(f)) {
        if (std::isnan(f)) return 0x7E00u;
        return std::signbit(f) ? 0xFC00u : 0x7C00u;
    }
    // Clamp to IEEE-754 binary16 finite range [-65504, 65504]
    if (f > 65504.0f) f = 65504.0f;
    if (f < -65504.0f) f = -65504.0f;
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(uint32_t));
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = uint32_t(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t half_m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (half_m & 1u) != 0u)) {
            half_m += 1u;
        }
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) {
        return uint16_t(sign | 0x7BFFu);
    }
    uint32_t half_m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u) != 0u)) {
        half_m += 1u;
        if (half_m == 0x400u) {
            half_m = 0u;
            exp += 1;
            if (exp >= 31) return uint16_t(sign | 0x7BFFu);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | half_m);
}

static inline float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            float v = std::ldexp(float(mant), -24);
            return (sign != 0u) ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

} // namespace

Int4bShortlistPacked pack_int4b_shortlist_bf16(
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t group_size,
    uint32_t num_threads)
{
    if (!w_bf16 || n_rows == 0u || k_cols == 0u) {
        throw std::invalid_argument("pack_int4b_shortlist_bf16: invalid dimensions or null weight pointer");
    }
    if (group_size != 32u && group_size != 64u && group_size != 128u) {
        throw std::invalid_argument("pack_int4b_shortlist_bf16: group_size must be 32, 64, or 128");
    }
    if ((k_cols % group_size) != 0u) {
        throw std::invalid_argument("pack_int4b_shortlist_bf16: k_cols must be divisible by group_size");
    }

    const uint32_t n_groups = k_cols / group_size;
    const uint32_t g_pad = ((n_groups + 63u) / 64u) * 64u;

    Int4bShortlistPacked out;
    out.n_rows = n_rows;
    out.k_cols = k_cols;
    out.group_size = group_size;
    out.n_groups = n_groups;
    out.g_pad = g_pad;
    out.w_int4b.assign(size_t(n_rows) * size_t(k_cols >> 1), 0u);
    out.sw_kmaj.assign(size_t(n_groups) * size_t(n_rows), 0u);
    out.bw_kmaj.assign(size_t(n_groups) * size_t(n_rows), 0u);
    out.bw_rmaj.assign(size_t(n_rows) * size_t(g_pad), 0u);

    uint32_t n_thr = num_threads;
    if (n_thr == 0u) {
        n_thr = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    } else {
        n_thr = std::max(1u, std::min(16u, n_thr));
    }
    n_thr = std::max(1u, std::min(n_thr, n_rows));

    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(n_rows) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(n_rows) * (t + 1u)) / n_thr);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* wr = w_bf16 + size_t(r) * size_t(k_cols);
            uint8_t* dst_q = out.w_int4b.data() + size_t(r) * size_t(k_cols >> 1);
            uint16_t* dst_brm = out.bw_rmaj.data() + size_t(r) * size_t(g_pad);

            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint32_t k0 = g * group_size;
                float mn = std::numeric_limits<float>::infinity();
                float mx = -std::numeric_limits<float>::infinity();
                for (uint32_t i = 0u; i < group_size; ++i) {
                    const float v = bf16_bits_to_f32(wr[k0 + i]);
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                const float span = mx - mn;
                // Map [mn, mx] -> signed 4-bit [-8, 7]:
                //   val ≈ q * s + b, with s = (mx - mn) / 15, b = mn + 8 * s
                //   (so q = -8 -> mn, q = 7 -> mx).
                const float s_raw = (span > 0.0f) ? (span / 15.0f) : 0.0f;
                const uint16_t s_h = f32_to_fp16_bits(s_raw);
                const float s_f = fp16_bits_to_f32(s_h);
                const float b_raw = mn + 8.0f * s_f;
                const uint16_t b_h = f32_to_fp16_bits(b_raw);
                const float b_f = fp16_bits_to_f32(b_h);

                out.sw_kmaj[size_t(g) * size_t(n_rows) + size_t(r)] = s_h;
                out.bw_kmaj[size_t(g) * size_t(n_rows) + size_t(r)] = b_h;
                dst_brm[g] = b_h;

                const double inv_s = (s_f > 0.0f && std::isfinite(s_f)) ? (1.0 / double(s_f)) : 0.0;
                const double b_d = double(b_f);
                auto quant_s4 = [&](uint16_t bits) -> int {
                    if (inv_s == 0.0) return 0;
                    const float vf = bf16_bits_to_f32(bits);
                    if (!std::isfinite(vf)) return (vf > 0.0f) ? 7 : -8;
                    return static_cast<int>(std::clamp<long>(std::lrint((double(vf) - b_d) * inv_s), -8L, 7L));
                };
                for (uint32_t i = 0u; i < group_size; i += 2u) {
                    const int q0 = quant_s4(wr[k0 + i]);
                    const int q1 = quant_s4(wr[k0 + i + 1u]);
                    dst_q[(k0 + i) >> 1] = uint8_t((uint8_t(q0) & 0x0Fu) | ((uint8_t(q1) & 0x0Fu) << 4));
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) {
            threads.emplace_back(worker, t);
        }
        for (auto& th : threads) {
            th.join();
        }
    }
    return out;
}

void unpack_int4b_shortlist_f32(const Int4bShortlistPacked& packed, float* out_f32) {
    if (!out_f32 || packed.n_rows == 0u || packed.k_cols == 0u || packed.group_size == 0u) {
        throw std::invalid_argument("unpack_int4b_shortlist_f32: invalid buffer or dimensions");
    }
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t GS = packed.group_size;
    const uint32_t NG = packed.n_groups;

    for (uint32_t r = 0u; r < N; ++r) {
        const uint8_t* q_row = packed.w_int4b.data() + size_t(r) * size_t(K >> 1);
        float* dst = out_f32 + size_t(r) * size_t(K);
        for (uint32_t g = 0u; g < NG; ++g) {
            const float s = fp16_bits_to_f32(packed.sw_kmaj[size_t(g) * size_t(N) + size_t(r)]);
            const float b = fp16_bits_to_f32(packed.bw_kmaj[size_t(g) * size_t(N) + size_t(r)]);
            const uint32_t k0 = g * GS;
            for (uint32_t i = 0u; i < GS; i += 2u) {
                const uint8_t pk = q_row[(k0 + i) >> 1];
                const int q0 = int(int8_t(pk << 4)) >> 4;
                const int q1 = int(int8_t(pk)) >> 4;
                dst[k0 + i]      = std::fma(float(q0), s, b);
                dst[k0 + i + 1u] = std::fma(float(q1), s, b);
            }
        }
    }
}

namespace {

inline float bf16_bits_to_f32_p10(uint16_t bf) noexcept {
    uint32_t u = uint32_t(bf) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_rne_p10(float f) noexcept {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int32_t new_exp = int32_t(exp) - 127 + 15;
    if (new_exp >= 31) {
        return uint16_t(sign | 0x7BFFu); // clamp finite max 65504.0
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return uint16_t(sign);
        const uint32_t m = (mant | 0x800000u);
        const uint32_t shift = uint32_t(14 - new_exp);
        uint32_t sub = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) ++sub;
        return uint16_t(sign | sub);
    }
    uint32_t hmant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
        ++hmant;
        if (hmant == 0x400u) {
            if (new_exp + 1 >= 31) return uint16_t(sign | 0x7BFFu);
            return uint16_t(sign | (uint32_t(new_exp + 1) << 10));
        }
    }
    return uint16_t(sign | (uint32_t(new_exp) << 10) | hmant);
}

inline float f16_bits_to_f32_p10(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

} // namespace

LmHeadInt8Packed pack_lm_head_int8_bf16(
    const uint16_t* w_bf16,
    uint32_t n_rows,
    uint32_t k_cols,
    uint32_t mode,
    uint32_t num_threads)
{
    if (!w_bf16 || n_rows == 0u || k_cols == 0u) {
        throw std::invalid_argument("pack_lm_head_int8_bf16: null pointer or zero dimension");
    }
    uint32_t group_size = 0u;
    if (mode == kLmHeadInt8Q80G32) {
        group_size = 32u;
        if ((k_cols % 32u) != 0u) {
            throw std::invalid_argument("pack_lm_head_int8_bf16: Q8_0 requires k_cols % 32 == 0");
        }
    } else if (mode == kLmHeadInt8G64Fp16) {
        group_size = 64u;
        if ((k_cols % 64u) != 0u) {
            throw std::invalid_argument("pack_lm_head_int8_bf16: g64 FP16 requires k_cols % 64 == 0");
        }
    } else if (mode == kLmHeadInt8PerRow) {
        group_size = k_cols;
        if ((k_cols % 16u) != 0u) {
            throw std::invalid_argument("pack_lm_head_int8_bf16: INT8-per-row requires k_cols % 16 == 0");
        }
    } else {
        throw std::invalid_argument("pack_lm_head_int8_bf16: unsupported mode");
    }

    LmHeadInt8Packed out;
    out.n_rows = n_rows;
    out.k_cols = k_cols;
    out.mode = mode;
    out.group_size = group_size;

    const size_t total_elems = size_t(n_rows) * size_t(k_cols);
    out.q_i8.resize(total_elems);
    const uint32_t n_groups = (mode == kLmHeadInt8PerRow) ? 1u : (k_cols / group_size);
    if (mode == kLmHeadInt8PerRow) {
        out.scales_f32.resize(size_t(n_rows));
    } else {
        out.scales_f16.resize(size_t(n_rows) * size_t(n_groups));
    }

    uint32_t n_thr = num_threads;
    if (n_thr == 0u) {
        n_thr = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    }
    n_thr = std::max(1u, std::min({16u, n_thr, n_rows}));

    auto worker = [&](uint32_t t) {
        const uint32_t r0 = uint32_t((uint64_t(n_rows) * t) / n_thr);
        const uint32_t r1 = uint32_t((uint64_t(n_rows) * (t + 1u)) / n_thr);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* wr = w_bf16 + size_t(r) * size_t(k_cols);
            int8_t* qr = out.q_i8.data() + size_t(r) * size_t(k_cols);
            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint32_t k0 = g * group_size;
                float amax = 0.0f;
                for (uint32_t j = 0u; j < group_size; ++j) {
                    const float v = std::fabs(bf16_bits_to_f32_p10(wr[k0 + j]));
                    if (v > amax) amax = v;
                }
                if (amax == 0.0f || !std::isfinite(amax)) {
                    if (mode == kLmHeadInt8PerRow) {
                        out.scales_f32[r] = 0.0f;
                    } else {
                        out.scales_f16[size_t(r) * size_t(n_groups) + g] = 0u;
                    }
                    std::memset(qr + k0, 0, group_size);
                    continue;
                }
                const float raw_sc = amax * (1.0f / 127.0f);
                float used_sc = raw_sc;
                if (mode == kLmHeadInt8PerRow) {
                    out.scales_f32[r] = raw_sc;
                } else {
                    const uint16_t h = f32_to_f16_rne_p10(raw_sc);
                    out.scales_f16[size_t(r) * size_t(n_groups) + g] = h;
                    if (h == 0u) {
                        std::memset(qr + k0, 0, group_size);
                        continue;
                    }
                    used_sc = f16_bits_to_f32_p10(h);
                    if (used_sc <= 0.0f || !std::isfinite(used_sc)) {
                        used_sc = raw_sc;
                    }
                }
                const float inv_sc = 1.0f / used_sc;
                for (uint32_t j = 0u; j < group_size; ++j) {
                    const float qf = std::nearbyintf(bf16_bits_to_f32_p10(wr[k0 + j]) * inv_sc);
                    const int qi = std::max(-127, std::min(127, int(qf)));
                    qr[k0 + j] = int8_t(qi);
                }
            }
        }
    };

    if (n_thr == 1u) {
        worker(0u);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(n_thr);
        for (uint32_t t = 0u; t < n_thr; ++t) {
            threads.emplace_back(worker, t);
        }
        for (auto& th : threads) {
            th.join();
        }
    }
    return out;
}

void dequant_lm_head_int8_f32(const LmHeadInt8Packed& packed, float* out_f32) {
    if (!out_f32) return;
    const uint32_t N = packed.n_rows;
    const uint32_t K = packed.k_cols;
    const uint32_t gs = packed.group_size;
    const uint32_t n_groups = (packed.mode == kLmHeadInt8PerRow) ? 1u : (K / gs);
    for (uint32_t r = 0u; r < N; ++r) {
        const int8_t* qr = packed.q_i8.data() + size_t(r) * size_t(K);
        float* dst = out_f32 + size_t(r) * size_t(K);
        for (uint32_t g = 0u; g < n_groups; ++g) {
            const float sc = (packed.mode == kLmHeadInt8PerRow)
                ? packed.scales_f32[r]
                : f16_bits_to_f32_p10(packed.scales_f16[size_t(r) * size_t(n_groups) + g]);
            const uint32_t k0 = g * gs;
            for (uint32_t j = 0u; j < gs; ++j) {
                dst[k0 + j] = float(qr[k0 + j]) * sc;
            }
        }
    }
}

uint64_t lm_head_int8_footprint_bytes(const LmHeadInt8Packed& packed) {
    return uint64_t(packed.q_i8.size()) * sizeof(int8_t)
         + uint64_t(packed.scales_f16.size()) * sizeof(uint16_t)
         + uint64_t(packed.scales_f32.size()) * sizeof(float);
}


SplitZip12TileEsc128x32 build_splitzip12_tile_esc_128x32(const SplitZip12Packed& packed) {
    if ((packed.n_rows & 127u) != 0u || (packed.k_cols & 31u) != 0u) {
        throw std::invalid_argument(
            "build_splitzip12_tile_esc_128x32: requires n_rows % 128 == 0 && k_cols % 32 == 0");
    }
    SplitZip12TileEsc128x32 out{};
    const uint32_t n_ntiles = packed.n_rows >> 7;
    const uint32_t n_ktiles = packed.k_cols >> 5;
    const uint32_t n_tiles = n_ntiles * n_ktiles;
    out.tile_esc_off.assign(size_t(n_tiles) + 1u, 0u);

    std::vector<uint32_t> tile_cnt(n_tiles, 0u);
    for (uint32_t r = 0u; r < packed.n_rows; ++r) {
        const uint32_t nt = r >> 7;
        const uint32_t es = packed.row_esc_off[r];
        const uint32_t ee = packed.row_esc_off[r + 1u];
        for (uint32_t e = es; e < ee; ++e) {
            const uint32_t kt = uint32_t(packed.esc_pos[e]) >> 5;
            ++tile_cnt[nt * n_ktiles + kt];
        }
    }

    uint64_t total = 0u;
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        out.tile_esc_off[ti] = uint32_t(total);
        total += tile_cnt[ti];
    }
    out.tile_esc_off[n_tiles] = uint32_t(total);
    out.tile_esc_val.resize(size_t(total));

    std::vector<uint32_t> cur_off(out.tile_esc_off.begin(), out.tile_esc_off.begin() + n_tiles);
    for (uint32_t r = 0u; r < packed.n_rows; ++r) {
        const uint32_t nt = r >> 7;
        const uint32_t r_loc = r & 127u;
        const uint32_t es = packed.row_esc_off[r];
        const uint32_t ee = packed.row_esc_off[r + 1u];
        for (uint32_t e = es; e < ee; ++e) {
            const uint32_t kp = uint32_t(packed.esc_pos[e]);
            const uint32_t kt = kp >> 5;
            const uint32_t k_loc = kp & 31u;
            const uint32_t loc = (r_loc << 5) | k_loc;
            const uint32_t packed_val = (uint32_t(packed.esc_bf[e]) << 16) | loc;
            out.tile_esc_val[cur_off[nt * n_ktiles + kt]++] = packed_val;
        }
    }
    return out;
}
} // namespace omlx::v41::codecs
