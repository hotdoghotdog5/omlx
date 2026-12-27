// SPDX-License-Identifier: MIT
// Campaign UP-6 Track B Opt-In Pillar UP6-TB1:
// Single-Copy MXFP6 E2M3_H2_zero (Primary) / E2M3_H1 / Optional nz_03125 Packer
// Pure C++20, zero Metal/MLX dependencies (Linux proof-fleet safe).

#include "dense_e2m3_pack.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace omlx::v41::codecs {

namespace {

inline constexpr uint64_t kAlign128 = 128ULL;
inline constexpr uint32_t kMaxPackThreads = 24u; // Unified with v41_metal41_abi.h (UP1-P13)

inline uint64_t align_up_128(uint64_t v) noexcept {
    return (v + (kAlign128 - 1ULL)) & ~(kAlign128 - 1ULL);
}

inline uint16_t f32_to_bf16_u16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float e4m3fn_mag_to_f32(uint8_t mag7) noexcept {
    const uint32_t exp = (mag7 >> 3) & 0xFu;
    const uint32_t man = mag7 & 0x7u;
    if (exp == 15u && man == 7u) return 0.0f; // NaN rejected upfront
    if (exp == 0u) return static_cast<float>(man) * 0.001953125f; // man / 8 * 2^-6 = man * 2^-9
    return (1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, static_cast<int>(exp) - 7);
}

inline const std::array<float, 32>& e2m3_grid(bool use_nz) noexcept {
    static const std::array<float, 32> kZero = {
        0.0f,   0.125f, 0.25f,  0.375f, 0.5f,   0.625f, 0.75f,  0.875f,
        1.0f,   1.125f, 1.25f,  1.375f, 1.5f,   1.625f, 1.75f,  1.875f,
        2.0f,   2.25f,  2.5f,   2.75f,  3.0f,   3.25f,  3.5f,   3.75f,
        4.0f,   4.5f,   5.0f,   5.5f,   6.0f,   6.5f,   7.0f,   7.5f,
    };
    static const std::array<float, 32> kNz = {
        0.03125f, 0.125f, 0.25f,  0.375f, 0.5f,   0.625f, 0.75f,  0.875f,
        1.0f,     1.125f, 1.25f,  1.375f, 1.5f,   1.625f, 1.75f,  1.875f,
        2.0f,     2.25f,  2.5f,   2.75f,  3.0f,   3.25f,  3.5f,   3.75f,
        4.0f,     4.5f,   5.0f,   5.5f,   6.0f,   6.5f,   7.0f,   7.5f,
    };
    return use_nz ? kNz : kZero;
}

inline int ue8m0_opt_exp_for_mag(float mag) noexcept {
    if (mag <= 0.0f) return -999;
    const float ratio = mag / 7.5f;
    uint32_t u = 0u;
    std::memcpy(&u, &ratio, sizeof(u));
    const int e = static_cast<int>((u >> 23) & 0xFFu) - 127 + (((u & 0x7FFFFFu) != 0u) ? 1 : 0);
    return e;
}

inline uint8_t quantize_mag_e2m3_rne(float ax, bool use_nz) noexcept {
    const auto& grid = e2m3_grid(use_nz);
    if (ax >= grid[31]) return 31u;
    if (ax <= grid[0]) return 0u;
    // Binary search upper bound in sorted 32-entry grid
    uint32_t lo = 0u, hi = 31u;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (grid[mid] <= ax) lo = mid;
        else hi = mid;
    }
    const float dl = ax - grid[lo];
    const float dr = grid[hi] - ax;
    if (dl < dr) return static_cast<uint8_t>(lo);
    if (dr < dl) return static_cast<uint8_t>(hi);
    // IEEE-754 RNE tie-break to even code index
    return static_cast<uint8_t>((lo & 1u) == 0u ? lo : hi);
}

inline float scale_pow2_ue8m0(int sc_eff) noexcept {
    return std::ldexp(1.0f, sc_eff - 127);
}

// Bit-exact IEEE-754 RNE BF16 mirror of Metal's p4_e2m3_scale_low_to_bf16_u16_exact
// for sc_eff in [0..5] (zero FTZ!).
inline uint16_t e2m3_low_scale_to_bf16_u16(float fp16_val_scaled_m14, int sc_eff) noexcept {
    // Multiply by 2^(sc_eff + 24 - 113) = 2^(sc_eff - 89): always normal FP32!
    const float f_hi = fp16_val_scaled_m14 * std::ldexp(1.0f, sc_eff - 89);
    uint32_t u = 0u;
    std::memcpy(&u, &f_hi, sizeof(u));
    const uint32_t sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) return static_cast<uint16_t>(sign16);
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return static_cast<uint16_t>(sign16 | (static_cast<uint32_t>(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp;
    if (shift >= 9) return static_cast<uint16_t>(sign16);
    const uint32_t sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint32_t q = sig8 >> static_cast<uint32_t>(shift);
    const uint32_t rem = sig8 & ((1u << static_cast<uint32_t>(shift)) - 1u);
    const uint32_t half_bit = 1u << static_cast<uint32_t>(shift - 1);
    const uint32_t inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return static_cast<uint16_t>(sign16 | (q + inc));
}

inline uint32_t swar_has_e4m3_nan_u64(uint64_t w64) noexcept {
    constexpr uint64_t kMask7F = 0x7F7F7F7F7F7F7F7FULL;
    constexpr uint64_t kAdd01  = 0x0101010101010101ULL;
    constexpr uint64_t kBit80  = 0x8080808080808080ULL;
    return ((((w64 & kMask7F) + kAdd01) & kBit80) != 0ULL) ? 1u : 0u;
}

inline bool buffer_has_e4m3_nan(const uint8_t* data, size_t n_bytes) noexcept {
    size_t off = 0u;
    while (off + 8u <= n_bytes) {
        uint64_t w = 0ULL;
        std::memcpy(&w, data + off, sizeof(w));
        if (swar_has_e4m3_nan_u64(w) != 0u) return true;
        off += 8u;
    }
    while (off < n_bytes) {
        if ((data[off] & 0x7Fu) == 0x7Fu) return true;
        ++off;
    }
    return false;
}

inline double compute_row_sse_for_scale(
    const uint8_t* row_e4m3,
    int sc_orig,
    int sc_eff,
    bool use_nz) noexcept
{
    const auto& grid = e2m3_grid(use_nz);
    const float sc_inv_f = std::ldexp(1.0f, sc_orig - sc_eff);
    const double sc_fwd = std::ldexp(1.0, sc_eff - sc_orig);
    double sse = 0.0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float v = e4m3fn_mag_to_f32(row_e4m3[i] & 0x7Fu);
        const float ax = v * sc_inv_f;
        const uint8_t c = quantize_mag_e2m3_rne(ax, use_nz);
        const double q = static_cast<double>(grid[c]) * sc_fwd;
        const double d = q - static_cast<double>(v);
        sse += d * d;
    }
    return sse;
}

} // namespace

DenseE2M3SlabLayout compute_dense_e2m3_slab_layout(
    uint32_t n_rows,
    uint32_t k_cols,
    bool is_h2) noexcept
{
    DenseE2M3SlabLayout L{};
    const uint64_t nb = (static_cast<uint64_t>(n_rows) + 31ULL) / 32ULL;
    const uint64_t k32 = static_cast<uint64_t>(k_cols) / 32ULL;

    L.lo4_off = 0ULL;
    L.lo4_bytes = static_cast<uint64_t>(n_rows) * (static_cast<uint64_t>(k_cols) / 2ULL);

    L.hi2_off = align_up_128(L.lo4_off + L.lo4_bytes);
    L.hi2_bytes = static_cast<uint64_t>(n_rows) * (static_cast<uint64_t>(k_cols) / 4ULL);

    L.s2d_off = align_up_128(L.hi2_off + L.hi2_bytes);
    L.s2d_bytes = nb * k32;

    L.delta_lo_off = align_up_128(L.s2d_off + L.s2d_bytes);
    L.delta_lo_bytes = nb * k32 * sizeof(uint32_t);

    L.delta_hi_off = align_up_128(L.delta_lo_off + L.delta_lo_bytes);
    L.delta_hi_bytes = is_h2 ? (nb * k32 * sizeof(uint32_t)) : 0ULL;

    L.total_bytes = is_h2
        ? align_up_128(L.delta_hi_off + L.delta_hi_bytes)
        : align_up_128(L.delta_lo_off + L.delta_lo_bytes);
    return L;
}

void pack_e2m3_32_codes(
    const uint8_t in_codes[32],
    uint32_t out_lo4[4],
    uint32_t out_hi2[2]) noexcept
{
    out_lo4[0] = 0u; out_lo4[1] = 0u; out_lo4[2] = 0u; out_lo4[3] = 0u;
    out_hi2[0] = 0u; out_hi2[1] = 0u;
    // Pre-permuted [k, k+16] layout:
    //   lo4 = {s:1, m3:3} packed as (sm[k] << (4*p)) | (sm[k+16] << (4*p + 16))
    //   hi2 = {e1:1, e0:1} packed as (e[k] << (2*hp)) | (e[k+16] << (2*hp + 16))
    //   where k = w_i * 4 + p, hp = (w_i & 1) * 4 + p
    for (uint32_t w_i = 0u; w_i < 4u; ++w_i) {
        uint32_t lw = 0u;
        const uint32_t hw_idx = w_i >> 1;
        uint32_t hw = out_hi2[hw_idx];
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t k = w_i * 4u + p;
            const uint32_t c_lo = static_cast<uint32_t>(in_codes[k]) & 0x3Fu;
            const uint32_t c_hi = static_cast<uint32_t>(in_codes[k + 16u]) & 0x3Fu;
            const uint32_t sm_lo = ((c_lo >> 5) << 3) | (c_lo & 7u);
            const uint32_t sm_hi = ((c_hi >> 5) << 3) | (c_hi & 7u);
            lw |= (sm_lo << (4u * p)) | (sm_hi << (4u * p + 16u));

            const uint32_t hp = (w_i & 1u) * 4u + p;
            const uint32_t e_lo = (c_lo >> 3) & 3u;
            const uint32_t e_hi = (c_hi >> 3) & 3u;
            hw |= (e_lo << (2u * hp)) | (e_hi << (2u * hp + 16u));
        }
        out_lo4[w_i] = lw;
        out_hi2[hw_idx] = hw;
    }
}

void unpack_e2m3_32_codes(
    const uint32_t lo4[4],
    const uint32_t hi2[2],
    uint8_t out_codes[32]) noexcept
{
    for (uint32_t w_i = 0u; w_i < 4u; ++w_i) {
        const uint32_t lw = lo4[w_i];
        const uint32_t hw = hi2[w_i >> 1];
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t k = w_i * 4u + p;
            const uint32_t s_part = (lw << (12u - 4u * p)) & 0x80008000u;
            const uint32_t m_part = (p <= 1u
                ? (lw << (7u - 4u * p))
                : (lw >> (4u * p - 7u))) & 0x03800380u;
            const uint32_t hp = (w_i & 1u) * 4u + p;
            const uint32_t e_part = (hp <= 5u
                ? (hw << (10u - 2u * hp))
                : (hw >> (2u * hp - 10u))) & 0x0C000C00u;
            const uint32_t p02 = s_part | m_part | e_part;
            const uint32_t h_lo = p02 & 0xFFFFu;
            const uint32_t h_hi = (p02 >> 16) & 0xFFFFu;
            out_codes[k] = static_cast<uint8_t>(
                ((h_lo >> 15) << 5) | (((h_lo >> 10) & 3u) << 3) | ((h_lo >> 7) & 7u));
            out_codes[k + 16u] = static_cast<uint8_t>(
                ((h_hi >> 15) << 5) | (((h_hi >> 10) & 3u) << 3) | ((h_hi >> 7) & 7u));
        }
    }
}

bool pack_dense_e2m3_from_e4m3fn(
    const uint8_t* src_e4m3,
    const uint8_t* src_s2d,
    uint32_t n_rows,
    uint32_t k_cols,
    DenseE2M3Mode mode,
    DenseE2M3ScaleMode scale_mode,
    DenseE2M3PackedSlab& out_slab,
    uint32_t num_threads,
    std::string* err_out)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };

    if (!src_e4m3 || !src_s2d) return fail("pack_dense_e2m3_from_e4m3fn: null input pointer");
    if (n_rows == 0u || k_cols == 0u || (k_cols % 32u) != 0u) {
        return fail("pack_dense_e2m3_from_e4m3fn: require n_rows > 0, k_cols > 0, k_cols % 32 == 0");
    }

    const size_t src_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols);
    if (buffer_has_e4m3_nan(src_e4m3, src_bytes)) {
        out_slab.count_nan_source = 1u;
        return fail("pack_dense_e2m3_from_e4m3fn: source E4M3FN contains NaN bytes (0x7F/0xFF)");
    }

    const bool is_h2 = e2m3_mode_is_h2(mode);
    const bool use_nz = e2m3_mode_is_nz(mode);
    const uint32_t max_d = is_h2 ? 3u : 1u;
    const uint32_t nb = (n_rows + 31u) / 32u;
    const uint32_t k32 = k_cols / 32u;

    DenseE2M3SlabLayout L = compute_dense_e2m3_slab_layout(n_rows, k_cols, is_h2);
    out_slab = {};
    out_slab.n_rows = n_rows;
    out_slab.k_cols = k_cols;
    out_slab.mode = mode;
    out_slab.scale_mode = scale_mode;
    out_slab.layout = L;
    out_slab.slab.assign(static_cast<size_t>(L.total_bytes), 0u);

    uint8_t* dst_lo4 = out_slab.slab.data() + L.lo4_off;
    uint8_t* dst_hi2 = out_slab.slab.data() + L.hi2_off;
    uint8_t* dst_s2d = out_slab.slab.data() + L.s2d_off;
    uint32_t* dst_dlo = reinterpret_cast<uint32_t*>(out_slab.slab.data() + L.delta_lo_off);
    uint32_t* dst_dhi = is_h2 ? reinterpret_cast<uint32_t*>(out_slab.slab.data() + L.delta_hi_off) : nullptr;

    uint32_t hw = num_threads;
    if (hw == 0u) {
        const uint32_t detected = std::thread::hardware_concurrency();
        hw = detected > 0u ? detected : 1u;
    }
    hw = std::max(1u, std::min(hw, kMaxPackThreads));
    hw = std::min(hw, nb);

    std::atomic<uint8_t> g_min_sc{255u};
    std::atomic<uint8_t> g_max_sc{0u};

    auto pack_tile_range = [&](uint32_t nb_begin, uint32_t nb_end) {
        uint8_t local_min = 255u;
        uint8_t local_max = 0u;
        uint8_t codes[32];
        uint32_t lo4_w[4];
        uint32_t hi2_w[2];

        for (uint32_t ti = nb_begin; ti < nb_end; ++ti) {
            const uint32_t r0 = ti * 32u;
            const uint32_t r_cnt = std::min(32u, n_rows - r0);

            for (uint32_t kg = 0u; kg < k32; ++kg) {
                const uint8_t sc_orig = src_s2d[static_cast<size_t>(ti) * k32 + kg];
                uint8_t sc_stored = sc_orig;
                int sc_base_eff = static_cast<int>(sc_orig);

                if (scale_mode == DenseE2M3ScaleMode::kReuseSOrigPlus6) {
                    // Keep unmodified s_orig in s2d plane; effective base scale is sc_orig + 6.
                    sc_stored = sc_orig;
                    sc_base_eff = static_cast<int>(sc_orig) + 6;
                } else {
                    // RNE-refit s_2d for this 32x32 tile: sc_2d = max_r(sc_orig + ceil_log2(amax_r / 7.5))
                    int max_sc_tile = -999;
                    for (uint32_t rl = 0u; rl < r_cnt; ++rl) {
                        const uint8_t* row_p = src_e4m3 + static_cast<size_t>(r0 + rl) * k_cols + static_cast<size_t>(kg) * 32u;
                        float row_amax = 0.0f;
                        for (uint32_t i = 0u; i < 32u; ++i) {
                            const float mag = e4m3fn_mag_to_f32(row_p[i] & 0x7Fu);
                            if (mag > row_amax) row_amax = mag;
                        }
                        if (row_amax > 0.0f) {
                            const int d_exp = ue8m0_opt_exp_for_mag(row_amax);
                            const int sc_r = static_cast<int>(sc_orig) + d_exp;
                            if (sc_r > max_sc_tile) max_sc_tile = sc_r;
                        }
                    }
                    if (max_sc_tile == -999) {
                        sc_base_eff = static_cast<int>(sc_orig);
                    } else {
                        sc_base_eff = std::clamp(max_sc_tile, 0, 254);
                    }
                    sc_stored = static_cast<uint8_t>(sc_base_eff);
                }

                dst_s2d[static_cast<size_t>(ti) * k32 + kg] = sc_stored;

                uint32_t dlo = 0u;
                uint32_t dhi = 0u;

                for (uint32_t rl = 0u; rl < r_cnt; ++rl) {
                    const uint32_t r = r0 + rl;
                    const uint8_t* row_p = src_e4m3 + static_cast<size_t>(r) * k_cols + static_cast<size_t>(kg) * 32u;

                    // Choose MSE-optimal delta d in [0..max_d] within valid sc_eff >= 0
                    // (scaled strictly relative to sc_orig: 2^(sc_orig - sc_eff) / 2^(sc_eff - sc_orig))
                    uint32_t best_d = 0u;
                    double best_sse = compute_row_sse_for_scale(row_p, static_cast<int>(sc_orig), sc_base_eff, use_nz);
                    for (uint32_t d = 1u; d <= max_d; ++d) {
                        if (sc_base_eff - static_cast<int>(d) < 0) break;
                        const double sse = compute_row_sse_for_scale(
                            row_p, static_cast<int>(sc_orig), sc_base_eff - static_cast<int>(d), use_nz);
                        if (sse < best_sse) {
                            best_sse = sse;
                            best_d = d;
                        }
                    }

                    const int sc_eff_i = std::max(0, sc_base_eff - static_cast<int>(best_d));
                    const uint8_t sc_eff_u8 = static_cast<uint8_t>(std::min(255, sc_eff_i));
                    if (sc_eff_u8 < local_min) local_min = sc_eff_u8;
                    if (sc_eff_u8 > local_max) local_max = sc_eff_u8;

                    if (is_h2) {
                        if (rl < 16u) dlo |= (best_d << (2u * rl));
                        else          dhi |= (best_d << (2u * (rl - 16u)));
                    } else {
                        dlo |= ((best_d & 1u) << rl);
                    }

                    // Quantize 32 weights to E2M3 codes at sc_eff = sc_base_eff - best_d
                    const float sc_inv = scale_pow2_ue8m0(static_cast<int>(sc_orig) - sc_eff_i + 127);
                    for (uint32_t i = 0u; i < 32u; ++i) {
                        const uint8_t b = row_p[i];
                        const uint8_t sign = (b & 0x80u) ? 32u : 0u;
                        const float mag = e4m3fn_mag_to_f32(b & 0x7Fu);
                        const uint8_t q_mag = quantize_mag_e2m3_rne(mag * sc_inv, use_nz);
                        codes[i] = static_cast<uint8_t>(sign | q_mag);
                    }

                    pack_e2m3_32_codes(codes, lo4_w, hi2_w);
                    std::memcpy(dst_lo4 + static_cast<size_t>(r) * (k_cols / 2u) + static_cast<size_t>(kg) * 16u, lo4_w, 16u);
                    std::memcpy(dst_hi2 + static_cast<size_t>(r) * (k_cols / 4u) + static_cast<size_t>(kg) * 8u, hi2_w, 8u);
                }

                dst_dlo[static_cast<size_t>(ti) * k32 + kg] = dlo;
                if (dst_dhi) dst_dhi[static_cast<size_t>(ti) * k32 + kg] = dhi;
            }
        }

        uint8_t cur_min = g_min_sc.load(std::memory_order_relaxed);
        while (local_min < cur_min && !g_min_sc.compare_exchange_weak(cur_min, local_min)) {}
        uint8_t cur_max = g_max_sc.load(std::memory_order_relaxed);
        while (local_max > cur_max && !g_max_sc.compare_exchange_weak(cur_max, local_max)) {}
    };

    if (hw == 1u) {
        pack_tile_range(0u, nb);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(hw);
        const uint32_t chunk = (nb + hw - 1u) / hw;
        for (uint32_t t = 0u; t < hw; ++t) {
            const uint32_t b = t * chunk;
            const uint32_t e = std::min(nb, b + chunk);
            if (b >= e) break;
            workers.emplace_back(pack_tile_range, b, e);
        }
        for (auto& w : workers) w.join();
    }

    out_slab.min_sc_eff = g_min_sc.load(std::memory_order_relaxed);
    out_slab.max_sc_eff = g_max_sc.load(std::memory_order_relaxed);
    return true;
}

void unpack_dense_e2m3_to_f32(
    const DenseE2M3PackedSlab& packed,
    float* out_f32)
{
    const bool is_h2 = e2m3_mode_is_h2(packed.mode);
    const bool use_nz = e2m3_mode_is_nz(packed.mode);
    const bool reuse = (packed.scale_mode == DenseE2M3ScaleMode::kReuseSOrigPlus6);
    const auto& grid = e2m3_grid(use_nz);
    const uint32_t k32 = packed.k_cols / 32u;
    const DenseE2M3SlabLayout& L = packed.layout;

    const uint8_t* src_lo4 = packed.slab.data() + L.lo4_off;
    const uint8_t* src_hi2 = packed.slab.data() + L.hi2_off;
    const uint8_t* src_s2d = packed.slab.data() + L.s2d_off;
    const uint32_t* src_dlo = reinterpret_cast<const uint32_t*>(packed.slab.data() + L.delta_lo_off);
    const uint32_t* src_dhi = is_h2 ? reinterpret_cast<const uint32_t*>(packed.slab.data() + L.delta_hi_off) : nullptr;

    uint32_t lo4_w[4];
    uint32_t hi2_w[2];
    uint8_t codes[32];

    for (uint32_t r = 0u; r < packed.n_rows; ++r) {
        const uint32_t ti = r >> 5;
        const uint32_t rl = r & 31u;
        for (uint32_t kg = 0u; kg < k32; ++kg) {
            const uint32_t sc_raw = src_s2d[static_cast<size_t>(ti) * k32 + kg];
            const uint32_t d = is_h2
                ? (((rl < 16u) ? src_dlo[static_cast<size_t>(ti) * k32 + kg]
                               : src_dhi[static_cast<size_t>(ti) * k32 + kg]) >> (2u * (rl & 15u))) & 3u
                : ((src_dlo[static_cast<size_t>(ti) * k32 + kg] >> rl) & 1u);

            const uint32_t sc_base = reuse ? (sc_raw + 6u) : sc_raw;
            const int sc_eff = (sc_base > d) ? static_cast<int>(sc_base - d) : 0;

            std::memcpy(lo4_w, src_lo4 + static_cast<size_t>(r) * (packed.k_cols / 2u) + static_cast<size_t>(kg) * 16u, 16u);
            std::memcpy(hi2_w, src_hi2 + static_cast<size_t>(r) * (packed.k_cols / 4u) + static_cast<size_t>(kg) * 8u, 8u);
            unpack_e2m3_32_codes(lo4_w, hi2_w, codes);

            float* dst = out_f32 + static_cast<size_t>(r) * packed.k_cols + static_cast<size_t>(kg) * 32u;
            if (sc_raw == 255u) {
                for (uint32_t i = 0u; i < 32u; ++i) dst[i] = std::nanf("");
                continue;
            }
            if (sc_eff > 254) {
                const double sc_d = std::ldexp(1.0, sc_eff - 127);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const double sign = (codes[i] & 32u) ? -1.0 : 1.0;
                    const double mag = static_cast<double>(grid[codes[i] & 31u]);
                    dst[i] = static_cast<float>((sign * mag) * sc_d);
                }
            } else {
                const float sc_f = std::ldexp(1.0f, sc_eff - 127);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const float sign = (codes[i] & 32u) ? -1.0f : 1.0f;
                    const float mag = grid[codes[i] & 31u];
                    dst[i] = sign * mag * sc_f;
                }
            }
        }
    }
}

void unpack_dense_e2m3_to_bf16(
    const DenseE2M3PackedSlab& packed,
    uint16_t* out_bf16)
{
    const bool is_h2 = e2m3_mode_is_h2(packed.mode);
    const bool use_nz = e2m3_mode_is_nz(packed.mode);
    const bool reuse = (packed.scale_mode == DenseE2M3ScaleMode::kReuseSOrigPlus6);
    const auto& grid = e2m3_grid(use_nz);
    const uint32_t k32 = packed.k_cols / 32u;
    const DenseE2M3SlabLayout& L = packed.layout;

    const uint8_t* src_lo4 = packed.slab.data() + L.lo4_off;
    const uint8_t* src_hi2 = packed.slab.data() + L.hi2_off;
    const uint8_t* src_s2d = packed.slab.data() + L.s2d_off;
    const uint32_t* src_dlo = reinterpret_cast<const uint32_t*>(packed.slab.data() + L.delta_lo_off);
    const uint32_t* src_dhi = is_h2 ? reinterpret_cast<const uint32_t*>(packed.slab.data() + L.delta_hi_off) : nullptr;

    uint32_t lo4_w[4];
    uint32_t hi2_w[2];
    uint8_t codes[32];

    for (uint32_t r = 0u; r < packed.n_rows; ++r) {
        const uint32_t ti = r >> 5;
        const uint32_t rl = r & 31u;
        for (uint32_t kg = 0u; kg < k32; ++kg) {
            const uint32_t sc_raw = src_s2d[static_cast<size_t>(ti) * k32 + kg];
            const uint32_t d = is_h2
                ? (((rl < 16u) ? src_dlo[static_cast<size_t>(ti) * k32 + kg]
                               : src_dhi[static_cast<size_t>(ti) * k32 + kg]) >> (2u * (rl & 15u))) & 3u
                : ((src_dlo[static_cast<size_t>(ti) * k32 + kg] >> rl) & 1u);

            const uint32_t sc_base = reuse ? (sc_raw + 6u) : sc_raw;
            const int sc_eff = (sc_base > d) ? static_cast<int>(sc_base - d) : 0;

            std::memcpy(lo4_w, src_lo4 + static_cast<size_t>(r) * (packed.k_cols / 2u) + static_cast<size_t>(kg) * 16u, 16u);
            std::memcpy(hi2_w, src_hi2 + static_cast<size_t>(r) * (packed.k_cols / 4u) + static_cast<size_t>(kg) * 8u, 8u);
            unpack_e2m3_32_codes(lo4_w, hi2_w, codes);

            uint16_t* dst = out_bf16 + static_cast<size_t>(r) * packed.k_cols + static_cast<size_t>(kg) * 32u;
            if (sc_raw == 255u) {
                for (uint32_t i = 0u; i < 32u; ++i) dst[i] = 0x7FC0u;
                continue;
            }
            if (sc_eff < 6) {
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const float sign = (codes[i] & 32u) ? -1.0f : 1.0f;
                    const float h_scaled = sign * grid[codes[i] & 31u] * 0.00006103515625f; // * 2^-14
                    dst[i] = e2m3_low_scale_to_bf16_u16(h_scaled, sc_eff);
                }
            } else if (sc_eff > 254) {
                const double sc_d = std::ldexp(1.0, sc_eff - 127);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const double sign = (codes[i] & 32u) ? -1.0 : 1.0;
                    const float val = static_cast<float>((sign * static_cast<double>(grid[codes[i] & 31u])) * sc_d);
                    dst[i] = f32_to_bf16_u16_rne(val);
                }
            } else {
                const float sc_f = std::ldexp(1.0f, sc_eff - 127);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const float sign = (codes[i] & 32u) ? -1.0f : 1.0f;
                    const float val = (sign * grid[codes[i] & 31u]) * sc_f;
                    dst[i] = f32_to_bf16_u16_rne(val);
                }
            }
        }
    }
}

} // namespace omlx::v41::codecs
