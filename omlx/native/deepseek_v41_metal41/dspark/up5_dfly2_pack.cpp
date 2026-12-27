// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P1: DFly2 / DFlash2 Host Packers Implementation.
// Strict R2 compliance: parallel packing strictly capped at <= 16u threads.

#include "up5_dfly2_pack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace omlx::v41::up5 {

namespace {

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

// Run row-parallel loop using strictly <= 16u threads.
template <typename Fn>
void run_parallel_rows(uint32_t total_rows, uint32_t requested_threads, Fn&& fn) {
    const uint32_t max_t = clamp_up5_pack_threads(requested_threads);
    const uint32_t n_threads = std::min<uint32_t>(max_t, std::max<uint32_t>(1u, total_rows));
    if (n_threads <= 1u || total_rows < 4u) {
        fn(0u, total_rows);
        return;
    }
    const uint32_t chunk = (total_rows + n_threads - 1u) / n_threads;
    std::vector<std::thread> workers;
    workers.reserve(n_threads - 1u);
    std::mutex exc_mu;
    std::exception_ptr first_exc = nullptr;
    struct JoinGuard {
        std::vector<std::thread>& ws;
        ~JoinGuard() {
            for (auto& w : ws) {
                if (w.joinable()) w.join();
            }
        }
    } join_guard{workers};
    for (uint32_t t = 1u; t < n_threads; ++t) {
        const uint32_t r0 = t * chunk;
        if (r0 >= total_rows) break;
        const uint32_t r1 = std::min<uint32_t>(total_rows, r0 + chunk);
        workers.emplace_back([&, r0, r1]() {
            try {
                fn(r0, r1);
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mu);
                if (!first_exc) first_exc = std::current_exception();
            }
        });
    }
    try {
        fn(0u, std::min<uint32_t>(total_rows, chunk));
    } catch (...) {
        std::lock_guard<std::mutex> lk(exc_mu);
        if (!first_exc) first_exc = std::current_exception();
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    if (first_exc) {
        std::rethrow_exception(first_exc);
    }
}

} // namespace

float bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t f32_to_bf16_rne_bits(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u); // canonical quiet NaN
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

// FTZ-immune UE8M0 encoding:
//   Uses integer IEEE-754 bit extraction + explicit subnormal handling so FTZ/DAZ
//   cannot collapse exponent ce==127 / subnormal magnitudes to zero!
uint8_t ue8m0_encode_ftz_immune(float max_abs, float fmt_max) noexcept {
    if (!(max_abs > 0.0f) || !std::isfinite(max_abs)) {
        return 0u; // 2^-127 safe floor (never emits 255 NaN!)
    }
    const float safe_fmt_max = (fmt_max > 0.0f && std::isfinite(fmt_max)) ? fmt_max : 448.0f;
    // Compute exact biased exponent via double-precision frexp to stay completely FTZ-immune.
    const double ratio = static_cast<double>(max_abs) / static_cast<double>(safe_fmt_max);
    if (!(ratio > 0.0) || !std::isfinite(ratio)) {
        return 0u;
    }
    int exp2_val = 0;
    const double mant = std::frexp(ratio, &exp2_val);
    // ratio = mant * 2^exp2_val with mant in [0.5, 1.0).
    // Exact power of 2: mant == 0.5 -> log2(ratio) = exp2_val - 1.
    // Otherwise ceil(log2(ratio)) = exp2_val.
    int e_ceil = (mant == 0.5) ? (exp2_val - 1) : exp2_val;
    int biased = e_ceil + 127;
    // Explicit ce==127 boundary handling: keep biased in [0, 254], preserving unit scale 1.0 (127).
    if (biased == 127 && e_ceil == 0) {
        return 127u;
    }
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

float ue8m0_decode_exact(uint8_t sc) noexcept {
    uint32_t bits = 0u;
    if (sc == 0u) {
        bits = 0x00400000u; // 2^-127
    } else if (sc == 255u) {
        bits = 0x7FC00000u; // qNaN
    } else {
        bits = uint32_t(sc) << 23u;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint8_t f32_to_e4m3fn_rne(float x) noexcept {
    uint32_t xb = 0u;
    std::memcpy(&xb, &x, sizeof(xb));
    const uint8_t sign = (xb & 0x80000000u) ? 0x80u : 0x00u;
    if (std::isnan(x)) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    const float ax = std::fabs(x);
    if (ax == 0.0f) {
        return sign;
    }
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7Eu); // clamp to max finite 448.0f
    }
    // Exhaustive fast RNE search over positive finite E4M3FN code points [0..126]
    // Subnormals: exp=0, mant=1..7 -> mant * 2^-9
    // Normals: exp=1..15, mant=0..7 (excluding exp=15,mant=7=NaN)
    if (ax < (1.0f / 64.0f)) {
        // Subnormal domain: spacing 2^-9 = 1/512
        const float scaled = ax * 512.0f;
        const float fl = std::floor(scaled);
        const float frac = scaled - fl;
        uint32_t q = static_cast<uint32_t>(fl);
        if (frac > 0.5f || (frac == 0.5f && (q & 1u) != 0u)) {
            q += 1u;
        }
        if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u); // smallest normal 2^-6
        return static_cast<uint8_t>(sign | uint8_t(q));
    }
    int exp2_v = 0;
    const float m = std::frexp(ax, &exp2_v); // m in [0.5, 1.0), ax = m * 2^exp2_v
    int e_unb = exp2_v - 1;
    int e_bias = e_unb + 7;
    if (e_bias > 15) return static_cast<uint8_t>(sign | 0x7Eu);
    // mantissa in [1.0, 2.0) -> (m * 2 - 1) * 8 in [0, 8)
    const float frac_m = (m * 2.0f - 1.0f) * 8.0f;
    const float fl = std::floor(frac_m);
    const float rem = frac_m - fl;
    uint32_t qm = static_cast<uint32_t>(fl);
    if (rem > 0.5f || (rem == 0.5f && (qm & 1u) != 0u)) {
        qm += 1u;
    }
    if (qm == 8u) {
        qm = 0u;
        e_bias += 1;
    }
    if (e_bias > 15 || (e_bias == 15 && qm == 7u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | uint8_t(e_bias << 3) | uint8_t(qm));
}

float e4m3fn_to_f32(uint8_t b) noexcept {
    const uint32_t sign = uint32_t(b & 0x80u) << 24u;
    const uint32_t exp = (uint32_t(b) >> 3u) & 0xFu;
    const uint32_t mant = uint32_t(b) & 0x7u;
    uint32_t bits = 0u;
    if (exp == 0xFu && mant == 0x7u) {
        bits = sign | 0x7FC00000u;
    } else if (exp == 0u && mant == 0u) {
        bits = sign;
    } else if (exp == 0u) {
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        std::memcpy(&bits, &v, sizeof(bits));
        bits |= sign;
    } else {
        float v = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
        std::memcpy(&bits, &v, sizeof(bits));
        bits |= sign;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// SWAR 8-byte NaN detector for UE8M0 scale arrays:
// Byte b == 0xFF iff (~b) == 0x00.
// Using classic zero-byte detection on v = ~word:
//   has_zero(v) = (v - 0x0101010101010101ULL) & (~v) & 0x8080808080808080ULL
bool has_nan_ue8m0_swar(const uint8_t* scales, size_t count) noexcept {
    if (scales == nullptr || count == 0u) return false;
    size_t i = 0u;
    constexpr uint64_t kLo = 0x0101010101010101ULL;
    constexpr uint64_t kHi = 0x8080808080808080ULL;
    for (; i + 8u <= count; i += 8u) {
        uint64_t w = 0ULL;
        std::memcpy(&w, scales + i, sizeof(w));
        const uint64_t inv = ~w;
        if (((inv - kLo) & (~inv) & kHi) != 0ULL) {
            return true;
        }
    }
    for (; i < count; ++i) {
        if (scales[i] == 0xFFu) return true;
    }
    return false;
}

Up5MxFp82DPacked pack_bf16_to_2d_mxfp8(
    const uint16_t* bf16_src,
    uint32_t rows,
    uint32_t cols,
    uint32_t num_threads)
{
    if (bf16_src == nullptr && (uint64_t(rows) * uint64_t(cols)) > 0ULL) {
        throw std::invalid_argument("pack_bf16_to_2d_mxfp8: null input");
    }
    Up5MxFp82DPacked out{};
    out.rows = rows;
    out.cols = cols;
    out.tile_rows = (rows + 31u) / 32u;
    out.tile_cols = (cols + 31u) / 32u;
    out.data_e4m3.assign(size_t(rows) * size_t(cols), 0u);
    out.scales_ue8m0.assign(size_t(out.tile_rows) * size_t(out.tile_cols), 0u);
    if (rows == 0u || cols == 0u) return out;

    run_parallel_rows(out.tile_rows, num_threads, [&](uint32_t tr0, uint32_t tr1) {
        for (uint32_t tr = tr0; tr < tr1; ++tr) {
            const uint32_t r_start = tr * 32u;
            const uint32_t r_end = std::min<uint32_t>(rows, r_start + 32u);
            for (uint32_t tc = 0u; tc < out.tile_cols; ++tc) {
                const uint32_t c_start = tc * 32u;
                const uint32_t c_end = std::min<uint32_t>(cols, c_start + 32u);
                float max_abs = 0.0f;
                for (uint32_t r = r_start; r < r_end; ++r) {
                    const uint16_t* src_row = bf16_src + size_t(r) * size_t(cols);
                    for (uint32_t c = c_start; c < c_end; ++c) {
                        const float v = bf16_bits_to_f32(src_row[c]);
                        if (!std::isfinite(v)) {
                            throw std::invalid_argument("pack_bf16_to_2d_mxfp8: non-finite BF16 weight");
                        }
                        max_abs = std::max(max_abs, std::fabs(v));
                    }
                }
                const uint8_t sc = ue8m0_encode_ftz_immune(max_abs, 448.0f);
                out.scales_ue8m0[size_t(tr) * size_t(out.tile_cols) + size_t(tc)] = sc;
                // Double-precision scaling prevents FTZ collapse at sc==0 (2^-127) and sc==254 (2^+127)
                const double inv_sc_d = std::ldexp(1.0, 127 - static_cast<int>(sc));
                for (uint32_t r = r_start; r < r_end; ++r) {
                    const uint16_t* src_row = bf16_src + size_t(r) * size_t(cols);
                    uint8_t* dst_row = out.data_e4m3.data() + size_t(r) * size_t(cols);
                    for (uint32_t c = c_start; c < c_end; ++c) {
                        const float scaled = static_cast<float>(static_cast<double>(bf16_bits_to_f32(src_row[c])) * inv_sc_d);
                        dst_row[c] = f32_to_e4m3fn_rne(scaled);
                    }
                }
            }
        }
    });

    if (has_nan_ue8m0_swar(out.scales_ue8m0.data(), out.scales_ue8m0.size())) {
        throw std::runtime_error("pack_bf16_to_2d_mxfp8: SWAR NaN check caught UE8M0 255");
    }
    return out;
}

Up5Aff8G64Packed pack_bf16_to_aff8_g64(
    const uint16_t* bf16_src,
    uint32_t rows,
    uint32_t cols,
    uint32_t num_threads)
{
    if ((cols & 63u) != 0u) {
        throw std::invalid_argument("pack_bf16_to_aff8_g64: cols must be divisible by 64");
    }
    if (bf16_src == nullptr && (uint64_t(rows) * uint64_t(cols)) > 0ULL) {
        throw std::invalid_argument("pack_bf16_to_aff8_g64: null input");
    }
    Up5Aff8G64Packed out{};
    out.rows = rows;
    out.cols = cols;
    out.groups_per_row = cols >> 6u;
    out.w_u8.assign(size_t(rows) * size_t(cols), 0u);
    out.s_bf16.assign(size_t(rows) * size_t(out.groups_per_row), 0u);
    out.b_bf16.assign(size_t(rows) * size_t(out.groups_per_row), 0u);
    if (rows == 0u || cols == 0u) return out;

    run_parallel_rows(rows, num_threads, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* src_row = bf16_src + size_t(r) * size_t(cols);
            uint8_t* w_row = out.w_u8.data() + size_t(r) * size_t(cols);
            uint16_t* s_row = out.s_bf16.data() + size_t(r) * size_t(out.groups_per_row);
            uint16_t* b_row = out.b_bf16.data() + size_t(r) * size_t(out.groups_per_row);
            for (uint32_t g = 0u; g < out.groups_per_row; ++g) {
                const uint32_t c0 = g << 6u;
                float vmin = bf16_bits_to_f32(src_row[c0]);
                float vmax = vmin;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    const float v = bf16_bits_to_f32(src_row[c0 + c]);
                    if (!std::isfinite(v)) {
                        throw std::invalid_argument("pack_bf16_to_aff8_g64: non-finite BF16 weight");
                    }
                    vmin = std::min(vmin, v);
                    vmax = std::max(vmax, v);
                }
                const float range = vmax - vmin;
                const float sc_raw = (range > 0.0f) ? (range / 255.0f) : 0.0f;
                const uint16_t s_bits = f32_to_bf16_rne_bits(sc_raw);
                const uint16_t b_bits = f32_to_bf16_rne_bits(vmin);
                s_row[g] = s_bits;
                b_row[g] = b_bits;
                const float sc_q = bf16_bits_to_f32(s_bits);
                const float b_q = bf16_bits_to_f32(b_bits);
                const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    const float v = bf16_bits_to_f32(src_row[c0 + c]);
                    const float qf = (sc_q > 0.0f) ? std::rint((v - b_q) * inv_sc) : 0.0f;
                    const float qc = std::clamp(qf, 0.0f, 255.0f);
                    w_row[c0 + c] = static_cast<uint8_t>(qc);
                }
            }
        }
    });
    return out;
}

std::vector<float> convert_bf16_to_fp32(
    const uint16_t* bf16_src,
    size_t count,
    uint32_t num_threads)
{
    std::vector<float> out(count, 0.0f);
    if (count == 0u) return out;
    if (bf16_src == nullptr) {
        throw std::invalid_argument("convert_bf16_to_fp32: null input");
    }
    const uint32_t chunk_sz = 4096u;
    const uint32_t n_chunks = static_cast<uint32_t>((count + chunk_sz - 1u) / chunk_sz);
    run_parallel_rows(n_chunks, num_threads, [&](uint32_t ch0, uint32_t ch1) {
        const size_t i0 = size_t(ch0) * size_t(chunk_sz);
        const size_t i1 = std::min<size_t>(count, size_t(ch1) * size_t(chunk_sz));
        for (size_t i = i0; i < i1; ++i) {
            out[i] = bf16_bits_to_f32(bf16_src[i]);
        }
    });
    return out;
}

uint32_t detect_has_vl_bias_mask(
    const std::vector<const float*>& layer_bias_vl_ptrs,
    const std::vector<size_t>& layer_bias_vl_lens) noexcept
{
    uint32_t mask = 0u;
    const size_t n = std::min<size_t>(std::min<size_t>(layer_bias_vl_ptrs.size(), layer_bias_vl_lens.size()), 32u);
    for (size_t l = 0u; l < n; ++l) {
        const float* p = layer_bias_vl_ptrs[l];
        const size_t len = layer_bias_vl_lens[l];
        if (p == nullptr || len == 0u) continue;
        bool any_nz = false;
        for (size_t i = 0u; i < len; ++i) {
            if (p[i] != 0.0f) {
                any_nz = true;
                break;
            }
        }
        if (any_nz) {
            mask |= (1u << static_cast<uint32_t>(l));
        }
    }
    return mask;
}

Up5MetaSlab pack_tiny_metadata_slab(
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& items)
{
    constexpr uint64_t kMetalPageSize = 16384ULL;
    Up5MetaSlab slab{};
    uint64_t cursor = 0ULL;
    for (const auto& kv : items) {
        const uint64_t sz = static_cast<uint64_t>(kv.second.size());
        cursor = align_up_u64(cursor, 16ULL);
        slab.entries.push_back(Up5MetaSlabEntry{kv.first, cursor, sz});
        slab.raw_bytes += sz;
        slab.unslabbed_page_bytes += (sz > 0ULL) ? align_up_u64(sz, kMetalPageSize) : 0ULL;
        if (sz > 0ULL) {
            slab.bytes.resize(static_cast<size_t>(cursor + sz), 0u);
            std::memcpy(slab.bytes.data() + cursor, kv.second.data(), static_cast<size_t>(sz));
            cursor += sz;
        }
    }
    slab.slabbed_page_bytes = slab.bytes.empty() ? 0ULL : align_up_u64(slab.bytes.size(), kMetalPageSize);
    slab.saved_bytes = (slab.unslabbed_page_bytes > slab.slabbed_page_bytes)
        ? (slab.unslabbed_page_bytes - slab.slabbed_page_bytes)
        : 0ULL;
    return slab;
}

Up5MoePackDecision select_moe_b2_or_c4(
    uint32_t min_exp_w13,
    uint32_t max_exp_w13,
    uint32_t min_exp_w2,
    uint32_t max_exp_w2,
    uint64_t num_escapes,
    uint64_t total_blocks,
    bool clustered_distribution,
    bool iid_distribution) noexcept
{
    Up5MoePackDecision d{};
    const uint32_t g_min = std::min(min_exp_w13, min_exp_w2);
    const uint32_t g_max = std::max(max_exp_w13, max_exp_w2);
    d.span = (g_max >= g_min) ? (g_max - g_min) : 0u;
    d.c4_base_w13 = std::clamp<uint32_t>(min_exp_w13, kUp5B2MinBase, kUp5B2MaxBase);
    d.c4_base_w2  = std::clamp<uint32_t>(min_exp_w2,  kUp5B2MinBase, kUp5B2MaxBase);
    d.b2_base     = std::clamp<uint32_t>(g_min,       kUp5B2MinBase, kUp5B2MaxBase);
    d.escape_pct  = (total_blocks > 0ULL)
        ? (100.0 * static_cast<double>(num_escapes) / static_cast<double>(total_blocks))
        : 0.0;
    d.break_even_pct = clustered_distribution
        ? kUp5B2BreakEvenClustPct
        : (iid_distribution ? kUp5B2BreakEvenIidPct : kUp5B2BreakEvenAdvPct);

    // Condition 1: Prefer dynamic per-layer C4 whenever exponent span <= 16.
    if (d.span <= kUp5C4MaxSpan) {
        d.choice = Up5MoePackChoice::kDynamicC4;
        d.used_fallback = false;
        return d;
    }
    // Conditions 2..4: B2_14S2 requires span > 16, escape_pct < 0.1%, b2_base in [2..235],
    // and escape_pct strictly below exact break-even (8.9802% / 8.9824% / 12.4988%).
    const bool base_ok = (g_min >= kUp5B2MinBase && g_min <= kUp5B2MaxBase);
    const bool esc_ok  = (d.escape_pct < kUp5B2EscapeGatePct) && (d.escape_pct < d.break_even_pct);
    if (base_ok && esc_ok) {
        d.choice = Up5MoePackChoice::kB2_14S2Fixed;
        d.used_fallback = false;
        return d;
    }
    // Fallback cleanly to dynamic C4.
    d.choice = Up5MoePackChoice::kDynamicC4;
    d.used_fallback = true;
    return d;
}

Up5ResidencyBudgetResult validate_up5_set12_budget(
    uint64_t base_set12_bytes,
    bool     is_wave2_huff8,
    bool     use_aff8_33_dense,
    bool     use_e_lowrank,
    bool     apply_pad_24m) noexcept
{
    Up5ResidencyBudgetResult r{};
    const uint64_t extra_aff8 = use_aff8_33_dense ? kUp5Wave1Aff8ExtraBytes : 0ULL;
    const uint64_t extra_elow = use_e_lowrank ? kUp5ELowrankAlignedBytes : 0ULL;
    const uint64_t extra_pad  = apply_pad_24m ? kUp5Wave2Pad24MBytes : 0ULL;

    r.set12_total_bytes = base_set12_bytes + extra_aff8 + extra_elow + extra_pad;
    r.set12_ok = (r.set12_total_bytes <= kUp5Set12MaxBytes);

    if (is_wave2_huff8) {
        const uint64_t deduct = extra_aff8 + extra_elow + extra_pad;
        r.projected_avail_bytes = (kUp5Wave2BaseAvailBytes > deduct)
            ? (kUp5Wave2BaseAvailBytes - deduct)
            : 0ULL;
        r.global_32g_ok = (r.projected_avail_bytes >= kUp5Global32GMinAvailBytes);
        if (use_aff8_33_dense && use_e_lowrank && !r.global_32g_ok) {
            r.mutual_excl_violation = true;
            r.reason = "RT2-D3-20: 33/33 Aff8 g64 (+47.25 MiB) and LiLiCorr E_lowrank (+33.55 MiB) "
                       "cannot both stack under the 32.00 GiB gate";
        } else if (!r.set12_ok) {
            r.reason = "Set 12 exceeds 23.00 GiB hard ceiling";
        } else if (!r.global_32g_ok) {
            r.reason = "Wave 2 projected available RAM drops below 32.00 GiB gate";
        }
    } else {
        // Wave 1 (SZ12 + ECF4): passes Set 12 <= 23 GiB and >= 14 GiB ECF4 gate, fails strict 32 GiB without NP-10/11.
        r.projected_avail_bytes = 0ULL;
        r.global_32g_ok = false;
        r.reason = r.set12_ok
            ? "Wave 1 fits Set 12 <= 23.00 GiB (use engram_ssd_offload or bounded max_b for 32G FIFO gate)"
            : "Set 12 exceeds 23.00 GiB hard ceiling";
    }
    return r;
}

} // namespace omlx::v41::up5
