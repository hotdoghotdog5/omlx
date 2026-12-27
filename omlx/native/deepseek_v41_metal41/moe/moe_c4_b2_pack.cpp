// SPDX-License-Identifier: MIT
// Pillar 3: C4 [113..128] Default / B2 2-Bit {119..122} Post-K-Loop Delta CSR
// Swizzled MXFP4 MoE Packer, Unpacker, & Scale Analyzer Implementation (C++20).

#include "moe_c4_b2_pack.h"
#include "../include/v41_pack_threads.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace omlx::v41::moe {

namespace {

inline size_t align_up_64(size_t v) {
    return (v + 63u) & ~size_t(63u);
}

inline uint32_t resolve_threads(uint32_t requested, uint32_t work_items) {
    if (work_items <= 1u) return 1u;
    return omlx::v41::resolve_v41_pack_threads(requested, work_items);
}

#if defined(__ARM_NEON) || defined(__aarch64__)
inline uint32_t pack16_b2_codes_neon(uint8x16_t code) {
    const uint8x8_t ev = vuzp1_u8(vget_low_u8(code), vget_high_u8(code));
    const uint8x8_t od = vuzp2_u8(vget_low_u8(code), vget_high_u8(code));
    const uint8x8_t p2 = vorr_u8(ev, vshl_n_u8(od, 2));
    const uint8x8_t p2_lo = vuzp1_u8(p2, p2);
    const uint8x8_t p2_hi = vuzp2_u8(p2, p2);
    const uint8x8_t p4 = vorr_u8(p2_lo, vshl_n_u8(p2_hi, 4));
    return vget_lane_u32(vreinterpret_u32_u8(p4), 0);
}

inline void transpose_4x16b_neon(uint8_t* dst, const uint8_t* src, uint32_t row_stride, uint32_t r) {
    vst1q_u8(dst + (0u * row_stride + r) * 16u, vld1q_u8(src + 0u));
    vst1q_u8(dst + (1u * row_stride + r) * 16u, vld1q_u8(src + 16u));
    vst1q_u8(dst + (2u * row_stride + r) * 16u, vld1q_u8(src + 32u));
    vst1q_u8(dst + (3u * row_stride + r) * 16u, vld1q_u8(src + 48u));
}
#endif

template <typename Fn>
void parallel_for_experts(uint32_t num_experts, uint32_t num_threads, Fn&& fn) {
    const uint32_t nt = resolve_threads(num_threads, num_experts);
    if (nt <= 1u) {
        for (uint32_t e = 0; e < num_experts; ++e) fn(e);
        return;
    }
    std::atomic<uint32_t> next_e{0u};
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (uint32_t t = 0; t < nt; ++t) {
        pool.emplace_back([&]() {
            for (;;) {
                const uint32_t e = next_e.fetch_add(1u, std::memory_order_relaxed);
                if (e >= num_experts) break;
                fn(e);
            }
        });
    }
    for (auto& th : pool) th.join();
}

struct RawRowEscape {
    uint32_t row_id;
    uint16_t esc_val; // lo8=kg, hi8=sc_true
};

// Build canonical Option 3B v3 2-Level Sparse Expert-to-Row Directory ("14S2")
// Exact 36L footprint ~0.505 MiB (1,016x smaller than 513.3 MiB legacy "14B2" dense row_off).
void build_b2_sparse_dir_blob(
    uint32_t num_experts,
    uint32_t num_nt,
    uint32_t num_rows,
    const std::vector<uint32_t>& nt_bm,
    std::vector<std::vector<RawRowEscape>>& exp_escapes,
    std::vector<uint8_t>& out_blob,
    uint64_t& out_esc_count)
{
    std::vector<uint32_t> exp_off(size_t(num_experts) + 1u, 0u);
    std::vector<B2SparseRowEntry> row_ents;
    std::vector<uint16_t> row_vals;

    const uint64_t total_esc = std::accumulate(
        exp_escapes.begin(),
        exp_escapes.begin() + static_cast<ptrdiff_t>(num_experts),
        uint64_t{0u},
        [](uint64_t acc, const auto& v) { return acc + v.size(); });
    row_vals.reserve(size_t(total_esc));
    row_ents.reserve(size_t(total_esc));

    for (uint32_t e = 0u; e < num_experts; ++e) {
        exp_off[e] = uint32_t(row_ents.size());
        auto& vec = exp_escapes[e];
        if (vec.empty()) continue;

        std::sort(vec.begin(), vec.end(), [](const RawRowEscape& a, const RawRowEscape& b) {
            if (a.row_id != b.row_id) return a.row_id < b.row_id;
            return (a.esc_val & 0xFFu) < (b.esc_val & 0xFFu);
        });

        size_t i = 0u;
        while (i < vec.size()) {
            const uint32_t rid = vec[i].row_id;
            const size_t esc_start_sz = row_vals.size();
            if (esc_start_sz >= (size_t(1u) << 24u)) {
                throw std::overflow_error("14S2 B2SparseDir esc_start exceeded 24-bit field limit");
            }
            const uint32_t esc_start = uint32_t(esc_start_sz);
            uint32_t cnt = 0u;
            while (i < vec.size() && vec[i].row_id == rid) {
                row_vals.push_back(vec[i].esc_val);
                ++cnt;
                ++i;
            }
            if (cnt > 255u) {
                throw std::overflow_error("14S2 B2SparseDir per-row escape count exceeded 8-bit field limit (255)");
            }
            B2SparseRowEntry ent{};
            ent.row_id = rid;
            ent.esc_off_cnt = (esc_start & 0x00FFFFFFu) | ((cnt & 0xFFu) << 24u);
            row_ents.push_back(ent);
        }
    }
    exp_off[num_experts] = uint32_t(row_ents.size());
    out_esc_count = row_vals.size();

    const uint32_t num_nonempty = uint32_t(row_ents.size());
    const size_t ent_count = std::max<size_t>(1u, size_t(num_nonempty));
    const size_t val_count = std::max<size_t>(1u, row_vals.size());

    const size_t hdr_bytes     = sizeof(B2SparseDirHeader);
    const size_t bm_off        = align_up_64(hdr_bytes);
    const size_t bm_bytes      = nt_bm.size() * sizeof(uint32_t);
    const size_t exp_off_off   = align_up_64(bm_off + bm_bytes);
    const size_t exp_off_bytes = exp_off.size() * sizeof(uint32_t);
    const size_t ent_off       = align_up_64(exp_off_off + exp_off_bytes);
    const size_t ent_bytes     = ent_count * sizeof(B2SparseRowEntry);
    const size_t val_off       = align_up_64(ent_off + ent_bytes);
    const size_t val_bytes     = val_count * sizeof(uint16_t);
    const size_t tot_bytes     = align_up_64(val_off + val_bytes);
    if (tot_bytes > size_t(std::numeric_limits<uint32_t>::max())) {
        throw std::overflow_error("14S2 B2SparseDir total_bytes exceeded uint32_t limit");
    }

    out_blob.assign(tot_bytes, 0u);

    B2SparseDirHeader hdr{};
    hdr.magic              = kP3B2SparseDirMagic;
    hdr.num_experts        = num_experts;
    hdr.num_nt             = num_nt;
    hdr.num_rows           = num_rows;
    hdr.num_nonempty_rows  = num_nonempty;
    hdr.num_escapes        = uint32_t(row_vals.size());
    hdr.nt_bitmap_byte_off = uint32_t(bm_off);
    hdr.exp_off_byte_off   = uint32_t(exp_off_off);
    hdr.row_ent_byte_off   = uint32_t(ent_off);
    hdr.row_val_byte_off   = uint32_t(val_off);
    hdr.total_bytes        = uint32_t(tot_bytes);

    std::memcpy(out_blob.data(), &hdr, sizeof(hdr));
    if (bm_bytes > 0u) {
        std::memcpy(out_blob.data() + bm_off, nt_bm.data(), bm_bytes);
    }
    std::memcpy(out_blob.data() + exp_off_off, exp_off.data(), exp_off_bytes);
    if (!row_ents.empty()) {
        std::memcpy(out_blob.data() + ent_off, row_ents.data(), row_ents.size() * sizeof(B2SparseRowEntry));
    }
    if (!row_vals.empty()) {
        std::memcpy(out_blob.data() + val_off, row_vals.data(), row_vals.size() * sizeof(uint16_t));
    }
}

} // namespace

// ============================================================================
// Scale Analyzer
// ============================================================================
MoeScaleStats analyze_moe_scales(
    const uint8_t* scales,
    size_t count,
    uint8_t c4_exp_base,
    bool high_kv_mode,
    uint8_t b2_base)
{
    MoeScaleStats st{};
    st.total_scales = count;
    if (count == 0u || scales == nullptr) {
        st.min_sc = 0;
        st.max_sc = 0;
        st.tgbf16_safe_2_252 = 1;
        st.recommended_mode = high_kv_mode ? kMoeScaleB2Inline2BitPostDelta : kMoeScaleC4Inline4Bit;
        return st;
    }

    uint64_t hist[256] = {};
    for (size_t i = 0; i < count; ++i) {
        hist[scales[i]]++;
    }

    uint8_t mn = 255u, mx = 0u, distinct = 0u;
    uint64_t c4_out = 0u, b2_esc = 0u;
    const uint32_t c4_lo = c4_exp_base;
    const uint32_t c4_hi = uint32_t(c4_exp_base) + 15u;
    const uint32_t b2_lo = b2_base;
    const uint32_t b2_hi = uint32_t(b2_base) + 3u;

    for (uint32_t v = 0; v < 256u; ++v) {
        if (hist[v] == 0u) continue;
        distinct++;
        if (v < mn) mn = uint8_t(v);
        if (v > mx) mx = uint8_t(v);
        if (v < c4_lo || v > c4_hi) c4_out += hist[v];
        if (v < b2_lo || v > b2_hi) b2_esc += hist[v];
    }

    st.min_sc            = mn;
    st.max_sc            = mx;
    st.distinct_count    = distinct;
    st.c4_outside_count  = c4_out;
    st.b2_escape_count   = b2_esc;
    st.tgbf16_safe_2_252 = (mn >= 2u && mx <= 252u) ? 1u : 0u;
    st.recommended_mode  = (c4_out == 0u && !high_kv_mode)
        ? kMoeScaleC4Inline4Bit
        : kMoeScaleB2Inline2BitPostDelta;
    return st;
}

// ============================================================================
// C4 4-Bit Escape-Free Inline 128B Packers & Unpackers
// ============================================================================
uint64_t pack_w13_c4(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base,
    uint32_t num_threads)
{
    constexpr size_t kRowWBytes = kDim / 2u;    // 2560 B
    constexpr size_t kRowSc     = kDim / 32u;   // 160 scales
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;
    const size_t total_out_bytes = w13_c4_packed_bytes(num_experts);

    // Enforce c4_exp_base in [2..237] so all 16 C4 scales stay strictly within [2..252].
    if (c4_exp_base < kP3C4MinExpBase || c4_exp_base > kP3C4MaxExpBase) {
        if (out_tiles && total_out_bytes > 0u) std::memset(out_tiles, 0, total_out_bytes);
        return kP3C4InvalidExpBase;
    }

    const uint32_t lo = c4_exp_base;
    const uint32_t hi = uint32_t(c4_exp_base) + 15u;

    // Strict pre-validation pass: NEVER silently wrap out-of-range scales into C4 nibbles!
    std::atomic<uint64_t> out_of_range{0u};
    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_s1 = s1_u8 + size_t(e) * kExpSc;
        const uint8_t* e_s3 = s3_u8 + size_t(e) * kExpSc;
        uint64_t local_oor = 0u;
        for (size_t i = 0; i < kExpSc; ++i) {
            const uint32_t sc1 = e_s1[i];
            const uint32_t sc3 = e_s3[i];
            if (sc1 < lo || sc1 > hi) local_oor++;
            if (sc3 < lo || sc3 > hi) local_oor++;
        }
        if (local_oor > 0u) out_of_range.fetch_add(local_oor, std::memory_order_relaxed);
    });
    const uint64_t total_oor = out_of_range.load(std::memory_order_relaxed);
    if (total_oor > 0u) {
        if (out_tiles && total_out_bytes > 0u) std::memset(out_tiles, 0, total_out_bytes);
        return total_oor;
    }

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w1 = w1_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s1 = s1_u8  + size_t(e) * kExpSc;
        const uint8_t* e_w3 = w3_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s3 = s3_u8  + size_t(e) * kExpSc;

        for (uint32_t nt = 0; nt < kC4W13Nt; ++nt) {
            const uint32_t r_base = nt * 32u;
            for (uint32_t kt = 0; kt < kC4W13Kt; ++kt) {
                const size_t tile_idx = (size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt;
                uint32_t* tp = out_tiles + tile_idx * kC4TileU32s;
                std::memset(tp, 0, 128u); // zero 32 uint32 scale header

                uint8_t* w1_dst = reinterpret_cast<uint8_t*>(tp + 32u);
                uint8_t* w3_dst = reinterpret_cast<uint8_t*>(tp + 544u);

                for (uint32_t r = 0; r < 32u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint8_t* s1_row = e_s1 + size_t(row) * kRowSc + kt * 4u;
                    const uint8_t* s3_row = e_s3 + size_t(row) * kRowSc + kt * 4u;
                    uint32_t nib1 = 0u, nib3 = 0u;
                    for (uint32_t g = 0; g < 4u; ++g) {
                        nib1 |= (uint32_t(s1_row[g]) - lo) << (4u * g);
                        nib3 |= (uint32_t(s3_row[g]) - lo) << (4u * g);
                    }
                    tp[r >> 1]         |= nib1 << ((r & 1u) * 16u);
                    tp[16u + (r >> 1)] |= nib3 << ((r & 1u) * 16u);

                    const uint8_t* w1_row = e_w1 + size_t(row) * kRowWBytes + kt * 64u;
                    const uint8_t* w3_row = e_w3 + size_t(row) * kRowWBytes + kt * 64u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    transpose_4x16b_neon(w1_dst, w1_row, 32u, r);
                    transpose_4x16b_neon(w3_dst, w3_row, 32u, r);
#else
                    for (uint32_t g = 0; g < 4u; ++g) {
                        std::memcpy(w1_dst + (g * 32u + r) * 16u, w1_row + g * 16u, 16u);
                        std::memcpy(w3_dst + (g * 32u + r) * 16u, w3_row + g * 16u, 16u);
                    }
#endif
                }
            }
        }
    });

    return 0u;
}

uint64_t pack_w2_c4(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base,
    uint32_t num_threads)
{
    constexpr size_t kRowWBytes = kMoeInter / 2u;   // 1152 B
    constexpr size_t kRowSc     = kMoeInter / 32u;  // 72 scales
    constexpr size_t kExpWBytes = size_t(kDim) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kDim) * kRowSc;
    const size_t total_out_bytes = w2_c4_packed_bytes(num_experts);

    // Enforce c4_exp_base in [2..237] so all 16 C4 scales stay strictly within [2..252].
    if (c4_exp_base < kP3C4MinExpBase || c4_exp_base > kP3C4MaxExpBase) {
        if (out_tiles && total_out_bytes > 0u) std::memset(out_tiles, 0, total_out_bytes);
        return kP3C4InvalidExpBase;
    }

    const uint32_t lo = c4_exp_base;
    const uint32_t hi = uint32_t(c4_exp_base) + 15u;

    // Strict pre-validation pass: NEVER silently wrap out-of-range scales into C4 nibbles!
    std::atomic<uint64_t> out_of_range{0u};
    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_s2 = s2_u8 + size_t(e) * kExpSc;
        uint64_t local_oor = 0u;
        for (size_t i = 0; i < kExpSc; ++i) {
            const uint32_t sc = e_s2[i];
            if (sc < lo || sc > hi) local_oor++;
        }
        if (local_oor > 0u) out_of_range.fetch_add(local_oor, std::memory_order_relaxed);
    });
    const uint64_t total_oor = out_of_range.load(std::memory_order_relaxed);
    if (total_oor > 0u) {
        if (out_tiles && total_out_bytes > 0u) std::memset(out_tiles, 0, total_out_bytes);
        return total_oor;
    }

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w2 = w2_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s2 = s2_u8  + size_t(e) * kExpSc;

        for (uint32_t nt = 0; nt < kC4W2_64Nt; ++nt) {
            const uint32_t r_base = nt * 64u;
            for (uint32_t kt = 0; kt < kC4W2_64Kt; ++kt) {
                const size_t tile_idx = (size_t(e) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt;
                uint32_t* tp = out_tiles + tile_idx * kC4TileU32s;
                std::memset(tp, 0, 128u);

                uint8_t* w2_dst = reinterpret_cast<uint8_t*>(tp + 32u);

                for (uint32_t r = 0; r < 64u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint8_t* s2_row = e_s2 + size_t(row) * kRowSc + kt * 4u;
                    uint32_t nib = 0u;
                    for (uint32_t g = 0; g < 4u; ++g) {
                        nib |= (uint32_t(s2_row[g]) - lo) << (4u * g);
                    }
                    tp[r >> 1] |= nib << ((r & 1u) * 16u);

                    const uint8_t* w2_row = e_w2 + size_t(row) * kRowWBytes + kt * 64u;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    transpose_4x16b_neon(w2_dst, w2_row, 64u, r);
#else
                    for (uint32_t g = 0; g < 4u; ++g) {
                        std::memcpy(w2_dst + (g * 64u + r) * 16u, w2_row + g * 16u, 16u);
                    }
#endif
                }
            }
        }
    });

    return 0u;
}

void unpack_w13_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t c4_exp_base)
{
    constexpr size_t kRowWBytes = kDim / 2u;
    constexpr size_t kRowSc     = kDim / 32u;
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;

    for (uint32_t e = 0; e < num_experts; ++e) {
        uint8_t* e_w1 = out_w1_fp4 + size_t(e) * kExpWBytes;
        uint8_t* e_s1 = out_s1_u8  + size_t(e) * kExpSc;
        uint8_t* e_w3 = out_w3_fp4 + size_t(e) * kExpWBytes;
        uint8_t* e_s3 = out_s3_u8  + size_t(e) * kExpSc;

        for (uint32_t nt = 0; nt < kC4W13Nt; ++nt) {
            const uint32_t r_base = nt * 32u;
            for (uint32_t kt = 0; kt < kC4W13Kt; ++kt) {
                const size_t tile_idx = (size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt;
                const uint32_t* tp = in_tiles + tile_idx * kC4TileU32s;
                const uint8_t* w1_src = reinterpret_cast<const uint8_t*>(tp + 32u);
                const uint8_t* w3_src = reinterpret_cast<const uint8_t*>(tp + 544u);

                for (uint32_t r = 0; r < 32u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint32_t nib1 = (tp[r >> 1] >> ((r & 1u) * 16u)) & 0xFFFFu;
                    const uint32_t nib3 = (tp[16u + (r >> 1)] >> ((r & 1u) * 16u)) & 0xFFFFu;
                    uint8_t* s1_row = e_s1 + size_t(row) * kRowSc + kt * 4u;
                    uint8_t* s3_row = e_s3 + size_t(row) * kRowSc + kt * 4u;
                    uint8_t* w1_row = e_w1 + size_t(row) * kRowWBytes + kt * 64u;
                    uint8_t* w3_row = e_w3 + size_t(row) * kRowWBytes + kt * 64u;

                    for (uint32_t g = 0; g < 4u; ++g) {
                        s1_row[g] = uint8_t(c4_exp_base + ((nib1 >> (4u * g)) & 0xFu));
                        s3_row[g] = uint8_t(c4_exp_base + ((nib3 >> (4u * g)) & 0xFu));
                        std::memcpy(w1_row + g * 16u, w1_src + (g * 32u + r) * 16u, 16u);
                        std::memcpy(w3_row + g * 16u, w3_src + (g * 32u + r) * 16u, 16u);
                    }
                }
            }
        }
    }
}

void unpack_w2_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t c4_exp_base)
{
    constexpr size_t kRowWBytes = kMoeInter / 2u;
    constexpr size_t kRowSc     = kMoeInter / 32u;
    constexpr size_t kExpWBytes = size_t(kDim) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kDim) * kRowSc;

    for (uint32_t e = 0; e < num_experts; ++e) {
        uint8_t* e_w2 = out_w2_fp4 + size_t(e) * kExpWBytes;
        uint8_t* e_s2 = out_s2_u8  + size_t(e) * kExpSc;

        for (uint32_t nt = 0; nt < kC4W2_64Nt; ++nt) {
            const uint32_t r_base = nt * 64u;
            for (uint32_t kt = 0; kt < kC4W2_64Kt; ++kt) {
                const size_t tile_idx = (size_t(e) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt;
                const uint32_t* tp = in_tiles + tile_idx * kC4TileU32s;
                const uint8_t* w2_src = reinterpret_cast<const uint8_t*>(tp + 32u);

                for (uint32_t r = 0; r < 64u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint32_t nib = (tp[r >> 1] >> ((r & 1u) * 16u)) & 0xFFFFu;
                    uint8_t* s2_row = e_s2 + size_t(row) * kRowSc + kt * 4u;
                    uint8_t* w2_row = e_w2 + size_t(row) * kRowWBytes + kt * 64u;
                    for (uint32_t g = 0; g < 4u; ++g) {
                        s2_row[g] = uint8_t(c4_exp_base + ((nib >> (4u * g)) & 0xFu));
                        std::memcpy(w2_row + g * 16u, w2_src + (g * 64u + r) * 16u, 16u);
                    }
                }
            }
        }
    }
}

// ============================================================================
// B2 2-Bit {b2_base..b2_base+3} Inline 128B (8,320 B/tile) + Post-K-Loop Delta CSR
// Plus UP6-P3 zero-branch base_nt (2 b/nt W13, 1 b/nt W2) & base_r (2 b/row)!
// ============================================================================
namespace {

inline uint8_t pick_best_base_row(const uint8_t* sc_row, size_t n, uint8_t base_floor) {
    uint32_t best_d = 0u;
    size_t best_esc = n + 1u;
    const uint32_t max_d = (base_floor <= 232u) ? 3u : 0u;
    for (uint32_t d = 0u; d <= max_d; ++d) {
        const uint32_t lo = uint32_t(base_floor) + d;
        const uint32_t hi = lo + 3u;
        if (hi > 238u) break;
        size_t esc = 0u;
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t v = sc_row[i];
            if (v < lo || v > hi) ++esc;
        }
        if (esc < best_esc) {
            best_esc = esc;
            best_d = d;
            if (esc == 0u) break;
        }
    }
    return uint8_t(best_d);
}

inline uint8_t pick_best_base_nt(const uint8_t* e_sc, uint32_t r_base, uint32_t n_rows, size_t row_sc, uint8_t base_floor) {
    uint32_t best_d = 0u;
    size_t best_esc = n_rows * row_sc + 1u;
    const uint32_t max_d = (base_floor + 4u <= 238u) ? 1u : 0u;
    for (uint32_t d = 0u; d <= max_d; ++d) {
        const uint32_t lo = uint32_t(base_floor) + d;
        const uint32_t hi = lo + 3u;
        size_t esc = 0u;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            const uint8_t* sr = e_sc + size_t(r_base + r) * row_sc;
            for (size_t kg = 0u; kg < row_sc; ++kg) {
                const uint32_t v = sr[kg];
                if (v < lo || v > hi) ++esc;
            }
        }
        if (esc < best_esc) {
            best_esc = esc;
            best_d = d;
            if (esc == 0u) break;
        }
    }
    return uint8_t(best_d);
}

uint64_t pack_w13_b2_impl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t base_mode,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    std::vector<uint8_t>* out_base_tbl,
    uint32_t num_threads,
    uint8_t b2_base)
{
    if (b2_base < kP3B2MinExpBase || b2_base > kP3B2MaxExpBase) {
        throw std::invalid_argument("pack_w13_b2_impl: b2_base must be in [2..249]");
    }
    constexpr size_t kRowWBytes = kDim / 2u;
    constexpr size_t kRowSc     = kDim / 32u;
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;
    const uint32_t n_nt_tot     = num_experts * kC4W13Nt;
    const uint32_t n_rows_tot   = num_experts * 2u * kMoeInter;

    const bool use_nt  = (base_mode == kMoeScaleB2BaseNt);
    const bool use_row = (base_mode == kMoeScaleB2BaseRow2Bit);
    if (out_base_tbl != nullptr) {
        if (use_nt)       out_base_tbl->assign(w13_b2_base_nt_bytes(num_experts), 0u);
        else if (use_row) out_base_tbl->assign(w13_b2_base_row_bytes(num_experts), 0u);
        else              out_base_tbl->clear();
    }

    std::vector<uint8_t> nt_hit(n_nt_tot, 0u);
    std::vector<std::vector<RawRowEscape>> exp_escapes(num_experts);
    std::vector<uint8_t> row_deltas;
    std::vector<uint8_t> nt_w1_deltas;
    std::vector<uint8_t> nt_w3_deltas;
    if (use_row) {
        row_deltas.assign(n_rows_tot, 0u);
    } else if (use_nt) {
        nt_w1_deltas.assign(n_nt_tot, 0u);
        nt_w3_deltas.assign(n_nt_tot, 0u);
    }

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w1 = w1_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s1 = s1_u8  + size_t(e) * kExpSc;
        const uint8_t* e_w3 = w3_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s3 = s3_u8  + size_t(e) * kExpSc;
        auto& local_esc = exp_escapes[e];

        for (uint32_t nt = 0; nt < kC4W13Nt; ++nt) {
            const uint32_t r_base = nt * 32u;
            const uint32_t nt_id = e * kC4W13Nt + nt;
            uint8_t b1_nt = b2_base;
            uint8_t b3_nt = b2_base;
            if (use_nt) {
                const uint8_t d1 = pick_best_base_nt(e_s1, r_base, 32u, kRowSc, b2_base);
                const uint8_t d3 = pick_best_base_nt(e_s3, r_base, 32u, kRowSc, b2_base);
                nt_w1_deltas[nt_id] = d1;
                nt_w3_deltas[nt_id] = d3;
                b1_nt = uint8_t(b2_base + d1);
                b3_nt = uint8_t(b2_base + d3);
            } else if (use_row) {
                for (uint32_t r = 0; r < 32u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint32_t r1g = (e * 2u + 0u) * kMoeInter + row;
                    const uint32_t r3g = (e * 2u + 1u) * kMoeInter + row;
                    row_deltas[r1g] = pick_best_base_row(e_s1 + size_t(row) * kRowSc, kRowSc, b2_base);
                    row_deltas[r3g] = pick_best_base_row(e_s3 + size_t(row) * kRowSc, kRowSc, b2_base);
                }
            }

            bool hit = false;
            for (uint32_t sup = 0; sup < kP3B2W13SuperKt; ++sup) {
                const size_t sup_idx = (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup;
                uint32_t* sp = out_tiles + sup_idx * kP3B2TileU32s;
#if defined(__ARM_NEON) || defined(__aarch64__)
                const uint8x16_t v3 = vdupq_n_u8(3u);
                const uint32_t sup_sc_off = sup * 8u;
                for (uint32_t rp = 0; rp < 16u; ++rp) {
                    const uint32_t r0 = r_base + (rp << 1);
                    const uint32_t r1 = r0 + 1u;
                    const uint32_t r1g0 = (e * 2u + 0u) * kMoeInter + r0;
                    const uint32_t r1g1 = r1g0 + 1u;
                    const uint32_t r3g0 = (e * 2u + 1u) * kMoeInter + r0;
                    const uint32_t r3g1 = r3g0 + 1u;
                    const uint8_t rb1_0 = use_row ? uint8_t(b2_base + row_deltas[r1g0]) : b1_nt;
                    const uint8_t rb1_1 = use_row ? uint8_t(b2_base + row_deltas[r1g1]) : b1_nt;
                    const uint8_t rb3_0 = use_row ? uint8_t(b2_base + row_deltas[r3g0]) : b3_nt;
                    const uint8_t rb3_1 = use_row ? uint8_t(b2_base + row_deltas[r3g1]) : b3_nt;
                    const uint8x16_t vb1 = vcombine_u8(vdup_n_u8(rb1_0), vdup_n_u8(rb1_1));
                    const uint8x16_t vb3 = vcombine_u8(vdup_n_u8(rb3_0), vdup_n_u8(rb3_1));

                    const uint8x16_t s1_vec = vcombine_u8(
                        vld1_u8(e_s1 + size_t(r0) * kRowSc + sup_sc_off),
                        vld1_u8(e_s1 + size_t(r1) * kRowSc + sup_sc_off));
                    const uint8x16_t d1 = vsubq_u8(s1_vec, vb1);
                    const uint8x16_t esc1 = vcgtq_u8(d1, v3);
                    sp[rp] = pack16_b2_codes_neon(vbicq_u8(d1, esc1));
                    if (vmaxvq_u8(esc1) != 0u) {
                        const uint8_t rbs[2] = {rb1_0, rb1_1};
                        for (uint32_t ri = 0; ri < 2u; ++ri) {
                            const uint32_t row = r0 + ri;
                            const uint32_t r1g = (e * 2u + 0u) * kMoeInter + row;
                            const uint8_t* sr = e_s1 + size_t(row) * kRowSc + sup_sc_off;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint8_t sc1 = sr[j];
                                if (uint8_t(sc1 - rbs[ri]) > 3u) {
                                    local_esc.push_back(RawRowEscape{r1g, uint16_t((uint16_t(sc1) << 8u) | (sup_sc_off + j))});
                                    hit = true;
                                }
                            }
                        }
                    }

                    const uint8x16_t s3_vec = vcombine_u8(
                        vld1_u8(e_s3 + size_t(r0) * kRowSc + sup_sc_off),
                        vld1_u8(e_s3 + size_t(r1) * kRowSc + sup_sc_off));
                    const uint8x16_t d3 = vsubq_u8(s3_vec, vb3);
                    const uint8x16_t esc3 = vcgtq_u8(d3, v3);
                    sp[16u + rp] = pack16_b2_codes_neon(vbicq_u8(d3, esc3));
                    if (vmaxvq_u8(esc3) != 0u) {
                        const uint8_t rbs[2] = {rb3_0, rb3_1};
                        for (uint32_t ri = 0; ri < 2u; ++ri) {
                            const uint32_t row = r0 + ri;
                            const uint32_t r3g = (e * 2u + 1u) * kMoeInter + row;
                            const uint8_t* sr = e_s3 + size_t(row) * kRowSc + sup_sc_off;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint8_t sc3 = sr[j];
                                if (uint8_t(sc3 - rbs[ri]) > 3u) {
                                    local_esc.push_back(RawRowEscape{r3g, uint16_t((uint16_t(sc3) << 8u) | (sup_sc_off + j))});
                                    hit = true;
                                }
                            }
                        }
                    }
                }
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t kt = sup * 2u + sub;
                    uint8_t* w1_dst = reinterpret_cast<uint8_t*>(sp + 32u + sub * 1024u);
                    uint8_t* w3_dst = reinterpret_cast<uint8_t*>(sp + 32u + sub * 1024u + 512u);
                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t row = r_base + r;
                        transpose_4x16b_neon(w1_dst, e_w1 + size_t(row) * kRowWBytes + kt * 64u, 32u, r);
                        transpose_4x16b_neon(w3_dst, e_w3 + size_t(row) * kRowWBytes + kt * 64u, 32u, r);
                    }
                }
#else
                std::memset(sp, 0, 128u);

                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t kt = sup * 2u + sub;
                    uint8_t* w1_dst = reinterpret_cast<uint8_t*>(sp + 32u + sub * 1024u);
                    uint8_t* w3_dst = reinterpret_cast<uint8_t*>(sp + 32u + sub * 1024u + 512u);

                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t row = r_base + r;
                        const uint32_t r1g = (e * 2u + 0u) * kMoeInter + row;
                        const uint32_t r3g = (e * 2u + 1u) * kMoeInter + row;
                        const uint8_t row_b1 = use_row ? uint8_t(b2_base + row_deltas[r1g]) : b1_nt;
                        const uint8_t row_b3 = use_row ? uint8_t(b2_base + row_deltas[r3g]) : b3_nt;
                        const uint8_t* s1_row = e_s1 + size_t(row) * kRowSc + kt * 4u;
                        const uint8_t* s3_row = e_s3 + size_t(row) * kRowSc + kt * 4u;

                        uint32_t b2_1 = 0u, b2_3 = 0u;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            const uint32_t kg = kt * 4u + g;
                            const uint8_t sc1 = s1_row[g];
                            const uint8_t sc3 = s3_row[g];

                            if (sc1 >= row_b1 && sc1 <= row_b1 + 3u) {
                                b2_1 |= uint32_t(sc1 - row_b1) << (2u * g);
                            } else {
                                local_esc.push_back(RawRowEscape{r1g, uint16_t((uint16_t(sc1) << 8u) | kg)});
                                hit = true;
                            }
                            if (sc3 >= row_b3 && sc3 <= row_b3 + 3u) {
                                b2_3 |= uint32_t(sc3 - row_b3) << (2u * g);
                            } else {
                                local_esc.push_back(RawRowEscape{r3g, uint16_t((uint16_t(sc3) << 8u) | kg)});
                                hit = true;
                            }
                        }
                        sp[r >> 1]         |= (b2_1 << (sub * 8u)) << ((r & 1u) * 16u);
                        sp[16u + (r >> 1)] |= (b2_3 << (sub * 8u)) << ((r & 1u) * 16u);

                        const uint8_t* w1_row = e_w1 + size_t(row) * kRowWBytes + kt * 64u;
                        const uint8_t* w3_row = e_w3 + size_t(row) * kRowWBytes + kt * 64u;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            std::memcpy(w1_dst + (g * 32u + r) * 16u, w1_row + g * 16u, 16u);
                            std::memcpy(w3_dst + (g * 32u + r) * 16u, w3_row + g * 16u, 16u);
                        }
                    }
                }
#endif
            }
            if (hit) nt_hit[nt_id] = 1u;
        }
    });

    if (out_base_tbl != nullptr) {
        if (use_nt) {
            for (uint32_t i = 0u; i < n_nt_tot; ++i) {
                const uint32_t bits = (uint32_t(nt_w1_deltas[i] & 1u)) | (uint32_t(nt_w3_deltas[i] & 1u) << 1u);
                (*out_base_tbl)[i >> 2u] |= uint8_t(bits << ((i & 3u) * 2u));
            }
        } else if (use_row) {
            for (uint32_t rg = 0u; rg < n_rows_tot; ++rg) {
                (*out_base_tbl)[rg >> 2u] |= uint8_t((row_deltas[rg] & 3u) << ((rg & 3u) * 2u));
            }
        }
    }

    std::vector<uint32_t> nt_bm((n_nt_tot + 31u) / 32u, 0u);
    for (uint32_t i = 0; i < n_nt_tot; ++i) {
        if (nt_hit[i]) nt_bm[i >> 5u] |= (1u << (i & 31u));
    }

    uint64_t esc_count = 0u;
    build_b2_sparse_dir_blob(num_experts, kC4W13Nt, n_rows_tot, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

uint64_t pack_w2_b2_impl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t base_mode,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    std::vector<uint8_t>* out_base_tbl,
    uint32_t num_threads,
    uint8_t b2_base)
{
    if (b2_base < kP3B2MinExpBase || b2_base > kP3B2MaxExpBase) {
        throw std::invalid_argument("pack_w2_b2_impl: b2_base must be in [2..249]");
    }
    constexpr size_t kRowWBytes = kMoeInter / 2u;
    constexpr size_t kRowSc     = kMoeInter / 32u;
    constexpr size_t kExpWBytes = size_t(kDim) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kDim) * kRowSc;
    const uint32_t n_nt_tot     = num_experts * kC4W2_64Nt;
    const uint32_t n_rows_tot   = num_experts * kDim;

    const bool use_nt  = (base_mode == kMoeScaleB2BaseNt);
    const bool use_row = (base_mode == kMoeScaleB2BaseRow2Bit);
    if (out_base_tbl != nullptr) {
        if (use_nt)       out_base_tbl->assign(w2_b2_base_nt_bytes(num_experts), 0u);
        else if (use_row) out_base_tbl->assign(w2_b2_base_row_bytes(num_experts), 0u);
        else              out_base_tbl->clear();
    }

    std::vector<uint8_t> nt_hit(n_nt_tot, 0u);
    std::vector<std::vector<RawRowEscape>> exp_escapes(num_experts);
    std::vector<uint8_t> row_deltas;
    std::vector<uint8_t> nt_deltas;
    if (use_row)      row_deltas.assign(n_rows_tot, 0u);
    else if (use_nt)  nt_deltas.assign(n_nt_tot, 0u);

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w2 = w2_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s2 = s2_u8  + size_t(e) * kExpSc;
        auto& local_esc = exp_escapes[e];

        for (uint32_t nt = 0; nt < kC4W2_64Nt; ++nt) {
            const uint32_t r_base = nt * 64u;
            const uint32_t nt_id = e * kC4W2_64Nt + nt;
            uint8_t b_nt = b2_base;
            if (use_nt) {
                const uint8_t d = pick_best_base_nt(e_s2, r_base, 64u, kRowSc, b2_base);
                nt_deltas[nt_id] = d;
                b_nt = uint8_t(b2_base + d);
            } else if (use_row) {
                for (uint32_t r = 0; r < 64u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint32_t rg = e * kDim + row;
                    row_deltas[rg] = pick_best_base_row(e_s2 + size_t(row) * kRowSc, kRowSc, b2_base);
                }
            }

            bool hit = false;
            for (uint32_t sup = 0; sup < kP3B2W2SuperKt; ++sup) {
                const size_t sup_idx = (size_t(e) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup;
                uint32_t* sp = out_tiles + sup_idx * kP3B2TileU32s;
#if defined(__ARM_NEON) || defined(__aarch64__)
                const uint8x16_t v3 = vdupq_n_u8(3u);
                const uint32_t sup_sc_off = sup * 8u;
                for (uint32_t rp = 0; rp < 32u; ++rp) {
                    const uint32_t r0 = r_base + (rp << 1);
                    const uint32_t r1 = r0 + 1u;
                    const uint32_t rg0 = e * kDim + r0;
                    const uint32_t rg1 = rg0 + 1u;
                    const uint8_t rb0 = use_row ? uint8_t(b2_base + row_deltas[rg0]) : b_nt;
                    const uint8_t rb1 = use_row ? uint8_t(b2_base + row_deltas[rg1]) : b_nt;
                    const uint8x16_t vb = vcombine_u8(vdup_n_u8(rb0), vdup_n_u8(rb1));

                    const uint8x16_t s2_vec = vcombine_u8(
                        vld1_u8(e_s2 + size_t(r0) * kRowSc + sup_sc_off),
                        vld1_u8(e_s2 + size_t(r1) * kRowSc + sup_sc_off));
                    const uint8x16_t d2 = vsubq_u8(s2_vec, vb);
                    const uint8x16_t esc2 = vcgtq_u8(d2, v3);
                    sp[rp] = pack16_b2_codes_neon(vbicq_u8(d2, esc2));
                    if (vmaxvq_u8(esc2) != 0u) {
                        const uint8_t rbs[2] = {rb0, rb1};
                        for (uint32_t ri = 0; ri < 2u; ++ri) {
                            const uint32_t row = r0 + ri;
                            const uint32_t rg = e * kDim + row;
                            const uint8_t* sr = e_s2 + size_t(row) * kRowSc + sup_sc_off;
                            for (uint32_t j = 0; j < 8u; ++j) {
                                const uint8_t sc = sr[j];
                                if (uint8_t(sc - rbs[ri]) > 3u) {
                                    local_esc.push_back(RawRowEscape{rg, uint16_t((uint16_t(sc) << 8u) | (sup_sc_off + j))});
                                    hit = true;
                                }
                            }
                        }
                    }
                }
                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t kt = sup * 2u + sub;
                    uint8_t* w2_dst = reinterpret_cast<uint8_t*>(sp + 32u + sub * 1024u);
                    for (uint32_t r = 0; r < 64u; ++r) {
                        const uint32_t row = r_base + r;
                        transpose_4x16b_neon(w2_dst, e_w2 + size_t(row) * kRowWBytes + kt * 64u, 64u, r);
                    }
                }
#else
                std::memset(sp, 0, 128u);

                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t kt = sup * 2u + sub;
                    uint8_t* w2_dst = reinterpret_cast<uint8_t*>(sp + 32u + sub * 1024u);

                    for (uint32_t r = 0; r < 64u; ++r) {
                        const uint32_t row = r_base + r;
                        const uint32_t rg = e * kDim + row;
                        const uint8_t row_b = use_row ? uint8_t(b2_base + row_deltas[rg]) : b_nt;
                        const uint8_t* s2_row = e_s2 + size_t(row) * kRowSc + kt * 4u;

                        uint32_t b2 = 0u;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            const uint32_t kg = kt * 4u + g;
                            const uint8_t sc = s2_row[g];
                            if (sc >= row_b && sc <= row_b + 3u) {
                                b2 |= uint32_t(sc - row_b) << (2u * g);
                            } else {
                                local_esc.push_back(RawRowEscape{rg, uint16_t((uint16_t(sc) << 8u) | kg)});
                                hit = true;
                            }
                        }
                        sp[r >> 1] |= (b2 << (sub * 8u)) << ((r & 1u) * 16u);

                        const uint8_t* w2_row = e_w2 + size_t(row) * kRowWBytes + kt * 64u;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            std::memcpy(w2_dst + (g * 64u + r) * 16u, w2_row + g * 16u, 16u);
                        }
                    }
                }
#endif
            }
            if (hit) nt_hit[nt_id] = 1u;
        }
    });

    if (out_base_tbl != nullptr) {
        if (use_nt) {
            for (uint32_t i = 0u; i < n_nt_tot; ++i) {
                (*out_base_tbl)[i >> 3u] |= uint8_t((nt_deltas[i] & 1u) << (i & 7u));
            }
        } else if (use_row) {
            for (uint32_t rg = 0u; rg < n_rows_tot; ++rg) {
                (*out_base_tbl)[rg >> 2u] |= uint8_t((row_deltas[rg] & 3u) << ((rg & 3u) * 2u));
            }
        }
    }

    std::vector<uint32_t> nt_bm((n_nt_tot + 31u) / 32u, 0u);
    for (uint32_t i = 0; i < n_nt_tot; ++i) {
        if (nt_hit[i]) nt_bm[i >> 5u] |= (1u << (i & 31u));
    }

    uint64_t esc_count = 0u;
    build_b2_sparse_dir_blob(num_experts, kC4W2_64Nt, n_rows_tot, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

} // namespace

uint8_t select_optimal_b2_base(
    const uint8_t* scales,
    size_t count,
    uint8_t min_base,
    uint8_t max_base)
{
    const uint8_t lo = std::max<uint8_t>(min_base, kP3B2MinExpBase);
    const uint8_t hi = std::min<uint8_t>(max_base, kP3B2MaxExpBase);
    if (lo > hi || count == 0u || scales == nullptr) {
        return kP3B2ScaleBase;
    }
    uint64_t hist[256] = {};
    for (size_t i = 0; i < count; ++i) {
        hist[scales[i]]++;
    }
    uint8_t best_base = lo;
    uint64_t best_in_range = 0u;
    for (uint32_t b = lo; b <= hi; ++b) {
        const uint64_t in_r = hist[b] + hist[b + 1u] + hist[b + 2u] + hist[b + 3u];
        if (b == lo || in_r > best_in_range) {
            best_in_range = in_r;
            best_base = uint8_t(b);
        }
    }
    return best_base;
}

uint8_t select_optimal_b2_base_pair(
    const uint8_t* scales_a,
    size_t count_a,
    const uint8_t* scales_b,
    size_t count_b,
    uint8_t min_base,
    uint8_t max_base)
{
    const uint8_t lo = std::max<uint8_t>(min_base, kP3B2MinExpBase);
    const uint8_t hi = std::min<uint8_t>(max_base, kP3B2MaxExpBase);
    if (lo > hi || ((count_a == 0u || scales_a == nullptr) && (count_b == 0u || scales_b == nullptr))) {
        return kP3B2ScaleBase;
    }
    uint64_t hist[256] = {};
    if (scales_a != nullptr) {
        for (size_t i = 0; i < count_a; ++i) hist[scales_a[i]]++;
    }
    if (scales_b != nullptr) {
        for (size_t i = 0; i < count_b; ++i) hist[scales_b[i]]++;
    }
    uint8_t best_base = lo;
    uint64_t best_in_range = 0u;
    for (uint32_t b = lo; b <= hi; ++b) {
        const uint64_t in_r = hist[b] + hist[b + 1u] + hist[b + 2u] + hist[b + 3u];
        if (b == lo || in_r > best_in_range) {
            best_in_range = in_r;
            best_base = uint8_t(b);
        }
    }
    return best_base;
}

uint64_t pack_w13_b2(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads,
    uint8_t b2_base)
{
    return pack_w13_b2_impl(
        num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8,
        kMoeScaleB2Inline2BitSparseDir, out_tiles, out_csr_blob, nullptr, num_threads, b2_base);
}

uint64_t pack_w2_b2(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads,
    uint8_t b2_base)
{
    return pack_w2_b2_impl(
        num_experts, w2_fp4, s2_u8,
        kMoeScaleB2Inline2BitSparseDir, out_tiles, out_csr_blob, nullptr, num_threads, b2_base);
}

uint64_t pack_w13_b2_with_base_tbl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t base_mode,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    std::vector<uint8_t>& out_base_tbl,
    uint32_t num_threads,
    uint8_t b2_base)
{
    return pack_w13_b2_impl(
        num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8,
        base_mode, out_tiles, out_csr_blob, &out_base_tbl, num_threads, b2_base);
}

uint64_t pack_w2_b2_with_base_tbl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t base_mode,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    std::vector<uint8_t>& out_base_tbl,
    uint32_t num_threads,
    uint8_t b2_base)
{
    return pack_w2_b2_impl(
        num_experts, w2_fp4, s2_u8,
        base_mode, out_tiles, out_csr_blob, &out_base_tbl, num_threads, b2_base);
}

void unpack_w13_b2_with_base_tbl(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t base_mode,
    const uint8_t* in_base_tbl,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t b2_base)
{
    if (b2_base < kP3B2MinExpBase || b2_base > kP3B2MaxExpBase) {
        throw std::invalid_argument("unpack_w13_b2_with_base_tbl: b2_base must be in [2..249]");
    }
    constexpr size_t kRowWBytes = kDim / 2u;
    constexpr size_t kRowSc     = kDim / 32u;
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;
    const bool use_nt  = (base_mode == kMoeScaleB2BaseNt) && (in_base_tbl != nullptr);
    const bool use_row = (base_mode == kMoeScaleB2BaseRow2Bit) && (in_base_tbl != nullptr);

    uint32_t magic = 0u;
    if (in_csr_blob != nullptr) {
        std::memcpy(&magic, in_csr_blob, sizeof(magic));
    }

    for (uint32_t e = 0; e < num_experts; ++e) {
        uint8_t* e_w1 = out_w1_fp4 + size_t(e) * kExpWBytes;
        uint8_t* e_s1 = out_s1_u8  + size_t(e) * kExpSc;
        uint8_t* e_w3 = out_w3_fp4 + size_t(e) * kExpWBytes;
        uint8_t* e_s3 = out_s3_u8  + size_t(e) * kExpSc;

        for (uint32_t nt = 0; nt < kC4W13Nt; ++nt) {
            const uint32_t r_base = nt * 32u;
            const uint32_t nt_id = e * kC4W13Nt + nt;
            const uint32_t b1_nt = use_nt ? p3_b2_load_base_nt_w13(in_base_tbl, nt_id, 0u, b2_base) : b2_base;
            const uint32_t b3_nt = use_nt ? p3_b2_load_base_nt_w13(in_base_tbl, nt_id, 1u, b2_base) : b2_base;
            for (uint32_t sup = 0; sup < kP3B2W13SuperKt; ++sup) {
                const size_t sup_idx = (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup;
                const uint32_t* sp = in_tiles + sup_idx * kP3B2TileU32s;

                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t kt = sup * 2u + sub;
                    const uint8_t* w1_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u);
                    const uint8_t* w3_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u + 512u);

                    for (uint32_t r = 0; r < 32u; ++r) {
                        const uint32_t row = r_base + r;
                        const uint32_t r1g = (e * 2u + 0u) * kMoeInter + row;
                        const uint32_t r3g = (e * 2u + 1u) * kMoeInter + row;
                        const uint32_t row_b1 = use_row ? p3_b2_load_base_row(in_base_tbl, r1g, b2_base) : b1_nt;
                        const uint32_t row_b3 = use_row ? p3_b2_load_base_row(in_base_tbl, r3g, b2_base) : b3_nt;
                        const uint32_t s1_16 = (sp[r >> 1] >> ((r & 1u) * 16u)) & 0xFFFFu;
                        const uint32_t s3_16 = (sp[16u + (r >> 1)] >> ((r & 1u) * 16u)) & 0xFFFFu;
                        const uint32_t s1_8  = (s1_16 >> (sub * 8u)) & 0xFFu;
                        const uint32_t s3_8  = (s3_16 >> (sub * 8u)) & 0xFFu;
                        uint8_t* s1_row = e_s1 + size_t(row) * kRowSc + kt * 4u;
                        uint8_t* s3_row = e_s3 + size_t(row) * kRowSc + kt * 4u;
                        uint8_t* w1_row = e_w1 + size_t(row) * kRowWBytes + kt * 64u;
                        uint8_t* w3_row = e_w3 + size_t(row) * kRowWBytes + kt * 64u;

                        for (uint32_t g = 0; g < 4u; ++g) {
                            s1_row[g] = uint8_t(row_b1 + ((s1_8 >> (2u * g)) & 3u));
                            s3_row[g] = uint8_t(row_b3 + ((s3_8 >> (2u * g)) & 3u));
                            std::memcpy(w1_row + g * 16u, w1_src + (g * 32u + r) * 16u, 16u);
                            std::memcpy(w3_row + g * 16u, w3_src + (g * 32u + r) * 16u, 16u);
                        }
                    }
                }
            }
        }

        // Apply Post-K-Loop escape overrides (supports BOTH 14S2 2-level sparse dir AND legacy 14B2 dense CSR!)
        if (magic == kP3B2SparseDirMagic) {
            const auto* hdr = reinterpret_cast<const B2SparseDirHeader*>(in_csr_blob);
            const size_t tot = size_t(hdr->total_bytes);
            const size_t exp_end_b = size_t(hdr->exp_off_byte_off) + (size_t(hdr->num_experts) + 1u) * sizeof(uint32_t);
            const size_t ent_end_b = size_t(hdr->row_ent_byte_off) + size_t(hdr->num_nonempty_rows) * sizeof(B2SparseRowEntry);
            const size_t val_end_b = size_t(hdr->row_val_byte_off) + size_t(hdr->num_escapes) * sizeof(uint16_t);
            if (tot < sizeof(B2SparseDirHeader) || e >= hdr->num_experts ||
                hdr->exp_off_byte_off < sizeof(B2SparseDirHeader) ||
                hdr->row_ent_byte_off < sizeof(B2SparseDirHeader) ||
                hdr->row_val_byte_off < sizeof(B2SparseDirHeader) ||
                exp_end_b > tot || ent_end_b > tot || val_end_b > tot) {
                throw std::out_of_range("unpack_w13_b2: corrupted 14S2 B2SparseDirHeader bounds");
            }
            const auto* exp_off = reinterpret_cast<const uint32_t*>(in_csr_blob + hdr->exp_off_byte_off);
            const auto* row_ent = reinterpret_cast<const B2SparseRowEntry*>(in_csr_blob + hdr->row_ent_byte_off);
            const auto* row_val = reinterpret_cast<const uint16_t*>(in_csr_blob + hdr->row_val_byte_off);
            const uint32_t base_r = e * 2u * kMoeInter;
            const uint32_t idx0 = exp_off[e];
            const uint32_t idx1 = exp_off[e + 1u];
            if (idx0 > idx1 || idx1 > hdr->num_nonempty_rows) {
                throw std::out_of_range("unpack_w13_b2: 14S2 exp_off out of bounds");
            }
            for (uint32_t idx = idx0; idx < idx1; ++idx) {
                const uint32_t rid     = row_ent[idx].row_id;
                const uint32_t esc_off = row_ent[idx].esc_off_cnt & 0x00FFFFFFu;
                const uint32_t esc_cnt = row_ent[idx].esc_off_cnt >> 24u;
                if (rid < base_r || (rid - base_r) >= 2u * kMoeInter ||
                    uint64_t(esc_off) + uint64_t(esc_cnt) > uint64_t(hdr->num_escapes)) {
                    throw std::out_of_range("unpack_w13_b2: 14S2 row_ent bounds violation");
                }
                const uint32_t rel_r   = rid - base_r;
                uint8_t* dst_s         = (rel_r < kMoeInter) ? e_s1 : e_s3;
                const uint32_t local_r = (rel_r < kMoeInter) ? rel_r : (rel_r - kMoeInter);
                for (uint32_t i = esc_off, i1 = esc_off + esc_cnt; i < i1; ++i) {
                    const uint16_t ev = row_val[i];
                    const uint32_t kg = ev & 0xFFu;
                    if (kg >= kRowSc) {
                        throw std::out_of_range("unpack_w13_b2: 14S2 escape kg >= kRowSc");
                    }
                    dst_s[size_t(local_r) * kRowSc + kg] = uint8_t(ev >> 8u);
                }
            }
        } else if (magic == kP3B2CsrMagic) {
            const auto* hdr     = reinterpret_cast<const B2DeltaCsrHeader*>(in_csr_blob);
            const auto* row_off = reinterpret_cast<const uint32_t*>(in_csr_blob + hdr->row_off_byte_off);
            const auto* row_val = reinterpret_cast<const uint16_t*>(in_csr_blob + hdr->row_val_byte_off);
            for (uint32_t row = 0; row < kMoeInter; ++row) {
                const uint32_t r1g = (e * 2u + 0u) * kMoeInter + row;
                for (uint32_t i = row_off[r1g], i1 = row_off[r1g + 1u]; i < i1; ++i) {
                    const uint16_t ev = row_val[i];
                    e_s1[size_t(row) * kRowSc + (ev & 0xFFu)] = uint8_t(ev >> 8u);
                }
                const uint32_t r3g = (e * 2u + 1u) * kMoeInter + row;
                for (uint32_t i = row_off[r3g], i1 = row_off[r3g + 1u]; i < i1; ++i) {
                    const uint16_t ev = row_val[i];
                    e_s3[size_t(row) * kRowSc + (ev & 0xFFu)] = uint8_t(ev >> 8u);
                }
            }
        }
    }
}

void unpack_w13_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t b2_base)
{
    unpack_w13_b2_with_base_tbl(
        num_experts, in_tiles, in_csr_blob,
        kMoeScaleB2Inline2BitSparseDir, nullptr,
        out_w1_fp4, out_s1_u8, out_w3_fp4, out_s3_u8, b2_base);
}

void unpack_w2_b2_with_base_tbl(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t base_mode,
    const uint8_t* in_base_tbl,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t b2_base)
{
    if (b2_base < kP3B2MinExpBase || b2_base > kP3B2MaxExpBase) {
        throw std::invalid_argument("unpack_w2_b2_with_base_tbl: b2_base must be in [2..249]");
    }
    constexpr size_t kRowWBytes = kMoeInter / 2u;
    constexpr size_t kRowSc     = kMoeInter / 32u;
    constexpr size_t kExpWBytes = size_t(kDim) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kDim) * kRowSc;
    const bool use_nt  = (base_mode == kMoeScaleB2BaseNt) && (in_base_tbl != nullptr);
    const bool use_row = (base_mode == kMoeScaleB2BaseRow2Bit) && (in_base_tbl != nullptr);

    uint32_t magic = 0u;
    if (in_csr_blob != nullptr) {
        std::memcpy(&magic, in_csr_blob, sizeof(magic));
    }

    for (uint32_t e = 0; e < num_experts; ++e) {
        uint8_t* e_w2 = out_w2_fp4 + size_t(e) * kExpWBytes;
        uint8_t* e_s2 = out_s2_u8  + size_t(e) * kExpSc;

        for (uint32_t nt = 0; nt < kC4W2_64Nt; ++nt) {
            const uint32_t r_base = nt * 64u;
            const uint32_t nt_id = e * kC4W2_64Nt + nt;
            const uint32_t b_nt = use_nt ? p3_b2_load_base_nt_w2(in_base_tbl, nt_id, b2_base) : b2_base;
            for (uint32_t sup = 0; sup < kP3B2W2SuperKt; ++sup) {
                const size_t sup_idx = (size_t(e) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup;
                const uint32_t* sp = in_tiles + sup_idx * kP3B2TileU32s;

                for (uint32_t sub = 0; sub < 2u; ++sub) {
                    const uint32_t kt = sup * 2u + sub;
                    const uint8_t* w2_src = reinterpret_cast<const uint8_t*>(sp + 32u + sub * 1024u);

                    for (uint32_t r = 0; r < 64u; ++r) {
                        const uint32_t row = r_base + r;
                        const uint32_t rg = e * kDim + row;
                        const uint32_t row_b = use_row ? p3_b2_load_base_row(in_base_tbl, rg, b2_base) : b_nt;
                        const uint32_t s_16 = (sp[r >> 1] >> ((r & 1u) * 16u)) & 0xFFFFu;
                        const uint32_t s_8  = (s_16 >> (sub * 8u)) & 0xFFu;
                        uint8_t* s2_row = e_s2 + size_t(row) * kRowSc + kt * 4u;
                        uint8_t* w2_row = e_w2 + size_t(row) * kRowWBytes + kt * 64u;
                        for (uint32_t g = 0; g < 4u; ++g) {
                            s2_row[g] = uint8_t(row_b + ((s_8 >> (2u * g)) & 3u));
                            std::memcpy(w2_row + g * 16u, w2_src + (g * 64u + r) * 16u, 16u);
                        }
                    }
                }
            }
        }

        if (magic == kP3B2SparseDirMagic) {
            const auto* hdr = reinterpret_cast<const B2SparseDirHeader*>(in_csr_blob);
            const size_t tot = size_t(hdr->total_bytes);
            const size_t exp_end_b = size_t(hdr->exp_off_byte_off) + (size_t(hdr->num_experts) + 1u) * sizeof(uint32_t);
            const size_t ent_end_b = size_t(hdr->row_ent_byte_off) + size_t(hdr->num_nonempty_rows) * sizeof(B2SparseRowEntry);
            const size_t val_end_b = size_t(hdr->row_val_byte_off) + size_t(hdr->num_escapes) * sizeof(uint16_t);
            if (tot < sizeof(B2SparseDirHeader) || e >= hdr->num_experts ||
                hdr->exp_off_byte_off < sizeof(B2SparseDirHeader) ||
                hdr->row_ent_byte_off < sizeof(B2SparseDirHeader) ||
                hdr->row_val_byte_off < sizeof(B2SparseDirHeader) ||
                exp_end_b > tot || ent_end_b > tot || val_end_b > tot) {
                throw std::out_of_range("unpack_w2_b2: corrupted 14S2 B2SparseDirHeader bounds");
            }
            const auto* exp_off = reinterpret_cast<const uint32_t*>(in_csr_blob + hdr->exp_off_byte_off);
            const auto* row_ent = reinterpret_cast<const B2SparseRowEntry*>(in_csr_blob + hdr->row_ent_byte_off);
            const auto* row_val = reinterpret_cast<const uint16_t*>(in_csr_blob + hdr->row_val_byte_off);
            const uint32_t base_r = e * kDim;
            const uint32_t idx0 = exp_off[e];
            const uint32_t idx1 = exp_off[e + 1u];
            if (idx0 > idx1 || idx1 > hdr->num_nonempty_rows) {
                throw std::out_of_range("unpack_w2_b2: 14S2 exp_off out of bounds");
            }
            for (uint32_t idx = idx0; idx < idx1; ++idx) {
                const uint32_t rid     = row_ent[idx].row_id;
                const uint32_t esc_off = row_ent[idx].esc_off_cnt & 0x00FFFFFFu;
                const uint32_t esc_cnt = row_ent[idx].esc_off_cnt >> 24u;
                if (rid < base_r || (rid - base_r) >= kDim ||
                    uint64_t(esc_off) + uint64_t(esc_cnt) > uint64_t(hdr->num_escapes)) {
                    throw std::out_of_range("unpack_w2_b2: 14S2 row_ent bounds violation");
                }
                const uint32_t local_r = rid - base_r;
                for (uint32_t i = esc_off, i1 = esc_off + esc_cnt; i < i1; ++i) {
                    const uint16_t ev = row_val[i];
                    const uint32_t kg = ev & 0xFFu;
                    if (kg >= kRowSc) {
                        throw std::out_of_range("unpack_w2_b2: 14S2 escape kg >= kRowSc");
                    }
                    e_s2[size_t(local_r) * kRowSc + kg] = uint8_t(ev >> 8u);
                }
            }
        } else if (magic == kP3B2CsrMagic) {
            const auto* hdr     = reinterpret_cast<const B2DeltaCsrHeader*>(in_csr_blob);
            const auto* row_off = reinterpret_cast<const uint32_t*>(in_csr_blob + hdr->row_off_byte_off);
            const auto* row_val = reinterpret_cast<const uint16_t*>(in_csr_blob + hdr->row_val_byte_off);
            for (uint32_t row = 0; row < kDim; ++row) {
                const uint32_t rg = e * kDim + row;
                for (uint32_t i = row_off[rg], i1 = row_off[rg + 1u]; i < i1; ++i) {
                    const uint16_t ev = row_val[i];
                    e_s2[size_t(row) * kRowSc + (ev & 0xFFu)] = uint8_t(ev >> 8u);
                }
            }
        }
    }
}

// ============================================================================
// NP-10 MoE Scale Portfolio Resolver (Default 2c + Opt-In Capacity Portfolios)
// ============================================================================
MoeLayerScaleSelection resolve_moe_portfolio_layer_modes(
    uint32_t layer_idx,
    V41MoeScalePortfolio portfolio,
    bool strict_dec1_exact_40l_c4)
{
    MoeLayerScaleSelection sel{};
    if (strict_dec1_exact_40l_c4 || portfolio == kMoePortfolioC4Exact40L) {
        sel.w13_mode = kMoeScaleC4Inline4Bit;
        sel.w2_mode  = kMoeScaleC4Inline4Bit;
        sel.w13_base = kC4ExpBaseDefault;
        sel.w2_base  = kC4ExpBaseDefault;
        return sel;
    }

    const bool is_tail_l36_38 = (layer_idx >= 36u && layer_idx <= 38u);
    const bool is_l39 = (layer_idx == 39u);

    switch (portfolio) {
        case kMoePortfolio2cDefault:
            // Locked NP-10 Track A default: 79/80 tensors on B2_14S2(119),
            // L39.W2 ONLY on B2_RegBM_M2_O1(b2_base=120) (-0.393 GiB, 0 regression!).
            sel.w13_mode = kMoeScaleB2Inline2BitSparseDir;
            sel.w13_base = kP3B2ScaleBase;
            if (is_l39) {
                sel.w2_mode = kMoeScaleB2RegBmM2O1;
                sel.w2_base = kL39W2B2Base; // 120u
            } else {
                sel.w2_mode = kMoeScaleB2Inline2BitSparseDir;
                sel.w2_base = kP3B2ScaleBase; // 119u (keeps L36..L38 W2 at 119!)
            }
            return sel;

        case kMoePortfolioB1Capacity:
            // Opt-in --moe-scales=b1-capacity: L0..35 on B1_RegBM(120),
            // L36..38 on B2_RegBM(119), L39 W13 B2_RegBM(119) / W2 B2_RegBM(120).
            if (is_l39) {
                sel.w13_mode = kMoeScaleB2RegBmM2O1;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2RegBmM2O1;
                sel.w2_base  = kL39W2B2Base;
            } else if (is_tail_l36_38) {
                sel.w13_mode = kMoeScaleB2RegBmM2O1;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2RegBmM2O1;
                sel.w2_base  = kP3B2ScaleBase;
            } else {
                sel.w13_mode = kMoeScaleB1RegBmM2O1;
                sel.w13_base = kP3B1ScaleBase;
                sel.w2_mode  = kMoeScaleB1RegBmM2O1;
                sel.w2_base  = kP3B1ScaleBase;
            }
            return sel;

        case kMoePortfolioSel7Capacity: {
            // Opt-in --moe-scales=sel7-capacity: 7 spiky W13 tensors on B2_14S2(119),
            // calm L0..35 tensors on B1_RegBM(120), L36..38 on B2_14S2(119), L39 W2 B2_RegBM(120).
            const bool is_sel7_spiky_w13 =
                (layer_idx == 0u || layer_idx == 13u || layer_idx == 14u ||
                 layer_idx == 16u || layer_idx == 17u || layer_idx == 18u || layer_idx == 35u);
            if (is_l39) {
                sel.w13_mode = kMoeScaleB2Inline2BitSparseDir;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2RegBmM2O1;
                sel.w2_base  = kL39W2B2Base;
            } else if (is_tail_l36_38) {
                sel.w13_mode = kMoeScaleB2Inline2BitSparseDir;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2Inline2BitSparseDir;
                sel.w2_base  = kP3B2ScaleBase;
            } else {
                sel.w13_mode = is_sel7_spiky_w13 ? kMoeScaleB2Inline2BitSparseDir : kMoeScaleB1RegBmM2O1;
                sel.w13_base = is_sel7_spiky_w13 ? kP3B2ScaleBase : kP3B1ScaleBase;
                sel.w2_mode  = kMoeScaleB1RegBmM2O1;
                sel.w2_base  = kP3B1ScaleBase;
            }
            return sel;
        }

        case kMoePortfolio2aFallback:
            // Opt-in --moe-scales=2a: L0..35 B2_14S2(119), L36..38 B2_RegBM(119), L39 W13 B2_RegBM(119)/W2 B2_RegBM(120).
            if (is_l39) {
                sel.w13_mode = kMoeScaleB2RegBmM2O1;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2RegBmM2O1;
                sel.w2_base  = kL39W2B2Base;
            } else if (is_tail_l36_38) {
                sel.w13_mode = kMoeScaleB2RegBmM2O1;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2RegBmM2O1;
                sel.w2_base  = kP3B2ScaleBase;
            } else {
                sel.w13_mode = kMoeScaleB2Inline2BitSparseDir;
                sel.w13_base = kP3B2ScaleBase;
                sel.w2_mode  = kMoeScaleB2Inline2BitSparseDir;
                sel.w2_base  = kP3B2ScaleBase;
            }
            return sel;

        case kMoePortfolioC4Exact40L:
        default:
            sel.w13_mode = kMoeScaleC4Inline4Bit;
            sel.w2_mode  = kMoeScaleC4Inline4Bit;
            sel.w13_base = kC4ExpBaseDefault;
            sel.w2_base  = kC4ExpBaseDefault;
            return sel;
    }
}

namespace {

static inline uint32_t cpu_popcount_u32(uint32_t x) {
    return uint32_t(__builtin_popcount(x));
}

static inline uint32_t cpu_popcount_below_128(const uint32_t* m, uint32_t idx) {
    const uint32_t word = idx >> 5u;
    const uint32_t bit  = idx & 31u;
    const uint32_t lo_mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
    uint32_t c = 0u;
    if (word > 0u) c += cpu_popcount_u32(m[0]);
    if (word > 1u) c += cpu_popcount_u32(m[1]);
    if (word > 2u) c += cpu_popcount_u32(m[2]);
    return c + cpu_popcount_u32(m[word] & lo_mask);
}

static inline uint32_t cpu_regbm_hit_rank(const uint32_t* bm, uint32_t step64) {
    const uint32_t word = step64 >> 5u;
    const uint32_t bit  = step64 & 31u;
    const uint32_t lo_mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
    if (word == 0u) return cpu_popcount_u32(bm[0] & lo_mask);
    if (word == 1u) return cpu_popcount_u32(bm[0]) + cpu_popcount_u32(bm[1] & lo_mask);
    return cpu_popcount_u32(bm[0]) + cpu_popcount_u32(bm[1]) + cpu_popcount_u32(bm[2] & lo_mask);
}

static uint64_t pack_regbm_m2_common(
    bool is_w2,
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_m2_blob,
    uint8_t scale_bits,
    uint8_t scale_base,
    uint32_t num_threads)
{
    if (scale_bits != 1u && scale_bits != 2u) {
        throw std::invalid_argument("pack_regbm_m2: scale_bits must be 1 or 2");
    }
    const bool is_b1 = (scale_bits == 1u);
    const uint32_t width = is_b1 ? 2u : 4u;
    const uint32_t num_nt = is_w2 ? kC4W2_64Nt : kC4W13Nt;
    const uint32_t num_kt = is_w2 ? kC4W2_64Kt : kC4W13Kt;
    const uint32_t n_steps64 = num_kt * 2u;
    const uint32_t K = is_w2 ? kMoeInter : kDim;
    const uint32_t rows_per_exp = is_w2 ? kDim : kMoeInter;
    const size_t row_wbytes = size_t(K) / 2u;
    const size_t row_sc     = size_t(K) / 32u;
    const uint32_t nt_stride_u32 = is_b1
        ? (is_w2 ? kP3B1W2NtStrideU32 : kP3B1W13NtStrideU32)
        : (((num_kt + 1u) >> 1u) * kP3B2TileU32s);
    const size_t tot_nt = size_t(num_experts) * size_t(num_nt);
    const size_t tile_bytes = tot_nt * size_t(nt_stride_u32) * sizeof(uint32_t);
    if (out_tiles && tile_bytes > 0u) {
        std::memset(out_tiles, 0, tile_bytes);
    }

    struct ExpM2 {
        std::vector<uint32_t> hit_tid_mask;
        std::vector<uint32_t> local_ebase;
        std::vector<uint8_t>  esc_u8;
        std::vector<std::array<uint32_t, 4>> hdrs;
        uint8_t min_sc = 255u;
        uint8_t max_sc = 0u;
    };
    std::vector<ExpM2> per_e(num_experts);

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* ew1 = w1_fp4 + size_t(e) * rows_per_exp * row_wbytes;
        const uint8_t* es1 = s1_u8  + size_t(e) * rows_per_exp * row_sc;
        const uint8_t* ew3 = is_w2 ? nullptr : (w3_fp4 + size_t(e) * rows_per_exp * row_wbytes);
        const uint8_t* es3 = is_w2 ? nullptr : (s3_u8  + size_t(e) * rows_per_exp * row_sc);
        auto& em = per_e[e];
        em.hdrs.resize(num_nt);

        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            uint32_t bm[3] = {0u, 0u, 0u};
            const uint32_t nt_hit_local = uint32_t(em.local_ebase.size());
            uint32_t* nt_base = out_tiles + (size_t(e) * num_nt + nt) * size_t(nt_stride_u32);

            for (uint32_t step64 = 0u; step64 < n_steps64; ++step64) {
                const uint32_t kt = step64 >> 1u;
                const uint32_t g_base = (step64 & 1u) * 2u;
                uint32_t* sp = is_b1
                    ? (nt_base + size_t(kt >> 2u) * size_t(kP3B1TileU32s))
                    : (nt_base + size_t(kt >> 1u) * size_t(kP3B2TileU32s));
                uint8_t* wdst = reinterpret_cast<uint8_t*>(
                    sp + 32u + size_t(is_b1 ? (kt & 3u) : (kt & 1u)) * 1024u);

                uint32_t tmask[4] = {0u, 0u, 0u, 0u};
                const uint32_t ebase_local = uint32_t(em.esc_u8.size());
                uint32_t esc_here = 0u;

                for (uint32_t tid = 0u; tid < 128u; ++tid) {
                    const uint32_t r_loc = tid >> 1u;
                    const uint32_t w_hlf = tid & 1u;
                    const uint32_t is_hi = (r_loc >= 32u) ? 1u : 0u;
                    const uint32_t r32   = r_loc & 31u;
                    const uint32_t g     = g_base + w_hlf;
                    const uint32_t row   = is_w2 ? (nt * 64u + r_loc) : (nt * 32u + r32);
                    const uint8_t* wsrc  = (!is_w2 && is_hi) ? ew3 : ew1;
                    const uint8_t* ssrc  = (!is_w2 && is_hi) ? es3 : es1;
                    const uint8_t  sc    = ssrc[size_t(row) * row_sc + size_t(kt) * 4u + g];
                    const uint8_t* wp    = wsrc + size_t(row) * row_wbytes + size_t(kt) * 64u + size_t(g) * 16u;

                    if (sc < em.min_sc) em.min_sc = sc;
                    if (sc > em.max_sc) em.max_sc = sc;

                    uint32_t code = 0u;
                    if (sc >= scale_base && sc < scale_base + width) {
                        code = uint32_t(sc - scale_base);
                    } else {
                        em.esc_u8.push_back(sc);
                        tmask[tid >> 5u] |= (1u << (tid & 31u));
                        ++esc_here;
                    }
                    const uint32_t shift = is_b1
                        ? (((kt & 3u) * 4u + g) + ((r32 & 1u) * 16u))
                        : (((kt & 1u) * 8u + g * 2u) + ((r32 & 1u) * 16u));
                    const uint32_t w_slot = is_w2
                        ? (g * 64u + r_loc)
                        : (is_hi * 128u + g * 32u + r32);
                    sp[is_hi * 16u + (r32 >> 1u)] |= (code << shift);
                    std::memcpy(wdst + size_t(w_slot) * 16u, wp, 16u);
                }

                if (esc_here > 0u) {
                    bm[step64 >> 5u] |= (1u << (step64 & 31u));
                    em.local_ebase.push_back(ebase_local);
                    for (int i = 0; i < 4; ++i) em.hit_tid_mask.push_back(tmask[i]);
                }
            }
            em.hdrs[nt] = {bm[0], bm[1], bm[2], nt_hit_local};
        }
    });

    uint64_t tot_hits = 0u, tot_esc = 0u;
    uint8_t global_min_sc = 255u, global_max_sc = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        tot_hits += per_e[e].local_ebase.size();
        tot_esc  += per_e[e].esc_u8.size();
        if (per_e[e].min_sc < global_min_sc) global_min_sc = per_e[e].min_sc;
        if (per_e[e].max_sc > global_max_sc) global_max_sc = per_e[e].max_sc;
    }
    if (num_experts == 0u) {
        global_min_sc = 0u;
        global_max_sc = 0u;
    }
    if (tot_hits > uint64_t(std::numeric_limits<uint32_t>::max()) ||
        tot_esc  > uint64_t(std::numeric_limits<uint32_t>::max())) {
        throw std::overflow_error("pack_regbm_m2: hit_steps or esc_count exceeded uint32_t limit");
    }

    const size_t hdr_bytes       = sizeof(MoeRegBmM2O1Header);
    const size_t nt_hdr_off      = align_up_64(hdr_bytes);
    const size_t nt_hdr_bytes    = std::max<size_t>(1u, tot_nt) * 4u * sizeof(uint32_t);
    const size_t hit_ebase_off   = align_up_64(nt_hdr_off + nt_hdr_bytes);
    const size_t hit_ebase_bytes = std::max<size_t>(1u, size_t(tot_hits)) * sizeof(uint32_t);
    const size_t hit_tmask_off   = align_up_64(hit_ebase_off + hit_ebase_bytes);
    const size_t hit_tmask_bytes = std::max<size_t>(1u, size_t(tot_hits)) * 4u * sizeof(uint32_t);
    const size_t esc_u8_off      = align_up_64(hit_tmask_off + hit_tmask_bytes);
    const size_t esc_u8_bytes    = std::max<size_t>(1u, size_t(tot_esc)) * sizeof(uint8_t);
    const size_t tot_bytes       = align_up_64(esc_u8_off + esc_u8_bytes);
    if (tot_bytes > size_t(std::numeric_limits<uint32_t>::max())) {
        throw std::overflow_error("pack_regbm_m2: total_bytes exceeded uint32_t limit");
    }

    out_m2_blob.assign(tot_bytes, 0u);
    MoeRegBmM2O1Header hdr{};
    hdr.magic                 = kP3RegBmM2O1Magic;
    hdr.num_experts           = num_experts;
    hdr.num_nt                = num_nt;
    hdr.num_kt                = num_kt;
    hdr.num_hit_steps         = uint32_t(tot_hits);
    hdr.num_escapes           = uint32_t(tot_esc);
    hdr.nt_step_hdr_byte_off  = uint32_t(nt_hdr_off);
    hdr.hit_esc_base_byte_off = uint32_t(hit_ebase_off);
    hdr.hit_tid_mask_byte_off = uint32_t(hit_tmask_off);
    hdr.esc_u8_byte_off       = uint32_t(esc_u8_off);
    hdr.total_bytes           = uint32_t(tot_bytes);
    hdr.nt_stride_u32         = nt_stride_u32;
    hdr.scale_base            = scale_base;
    hdr.scale_bits            = scale_bits;
    hdr.min_sc                = global_min_sc;
    hdr.max_sc                = global_max_sc;
    std::memcpy(out_m2_blob.data(), &hdr, sizeof(hdr));

    auto* dst_nt_hdr   = reinterpret_cast<uint32_t*>(out_m2_blob.data() + nt_hdr_off);
    auto* dst_ebase    = reinterpret_cast<uint32_t*>(out_m2_blob.data() + hit_ebase_off);
    auto* dst_tmask    = reinterpret_cast<uint32_t*>(out_m2_blob.data() + hit_tmask_off);
    auto* dst_esc_u8   = out_m2_blob.data() + esc_u8_off;

    uint32_t hit_cur = 0u;
    uint32_t esc_cur = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const auto& em = per_e[e];
        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            const size_t g = size_t(e) * num_nt + nt;
            dst_nt_hdr[g * 4u + 0u] = em.hdrs[nt][0];
            dst_nt_hdr[g * 4u + 1u] = em.hdrs[nt][1];
            dst_nt_hdr[g * 4u + 2u] = em.hdrs[nt][2];
            dst_nt_hdr[g * 4u + 3u] = hit_cur + em.hdrs[nt][3];
        }
        for (size_t i = 0u; i < em.local_ebase.size(); ++i) {
            dst_ebase[hit_cur + i] = esc_cur + em.local_ebase[i];
        }
        if (!em.hit_tid_mask.empty()) {
            std::memcpy(
                dst_tmask + size_t(hit_cur) * 4u,
                em.hit_tid_mask.data(),
                em.hit_tid_mask.size() * sizeof(uint32_t));
        }
        if (!em.esc_u8.empty()) {
            std::memcpy(dst_esc_u8 + esc_cur, em.esc_u8.data(), em.esc_u8.size());
        }
        hit_cur += uint32_t(em.local_ebase.size());
        esc_cur += uint32_t(em.esc_u8.size());
    }
    return tot_esc;
}

static void unpack_regbm_m2_common(
    bool is_w2,
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_m2_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8)
{
    if (in_m2_blob == nullptr) {
        throw std::invalid_argument("unpack_regbm_m2: null m2_blob");
    }
    const auto* hdr = reinterpret_cast<const MoeRegBmM2O1Header*>(in_m2_blob);
    if (hdr->magic != kP3RegBmM2O1Magic ||
        (hdr->scale_bits != 1u && hdr->scale_bits != 2u) ||
        hdr->total_bytes < sizeof(MoeRegBmM2O1Header)) {
        throw std::out_of_range("unpack_regbm_m2: invalid MoeRegBmM2O1Header");
    }
    const bool is_b1 = (hdr->scale_bits == 1u);
    const uint32_t num_nt = is_w2 ? kC4W2_64Nt : kC4W13Nt;
    const uint32_t num_kt = is_w2 ? kC4W2_64Kt : kC4W13Kt;
    const uint32_t n_steps64 = num_kt * 2u;
    const uint32_t K = is_w2 ? kMoeInter : kDim;
    const uint32_t rows_per_exp = is_w2 ? kDim : kMoeInter;
    const size_t row_wbytes = size_t(K) / 2u;
    const size_t row_sc     = size_t(K) / 32u;
    const uint32_t nt_stride_u32 = hdr->nt_stride_u32;
    const uint32_t base = hdr->scale_base;

    const size_t tot = size_t(hdr->total_bytes);
    const size_t tot_nt = size_t(num_experts) * size_t(num_nt);
    const size_t nt_hdr_end = size_t(hdr->nt_step_hdr_byte_off) + tot_nt * 4u * sizeof(uint32_t);
    const size_t ebase_end  = size_t(hdr->hit_esc_base_byte_off) + size_t(hdr->num_hit_steps) * sizeof(uint32_t);
    const size_t tmask_end  = size_t(hdr->hit_tid_mask_byte_off) + size_t(hdr->num_hit_steps) * 4u * sizeof(uint32_t);
    const size_t esc_end    = size_t(hdr->esc_u8_byte_off) + size_t(hdr->num_escapes);
    if (hdr->num_experts < num_experts || hdr->num_nt != num_nt || hdr->num_kt != num_kt ||
        nt_hdr_end > tot || ebase_end > tot || tmask_end > tot || esc_end > tot) {
        throw std::out_of_range("unpack_regbm_m2: header bounds violation");
    }

    const auto* nt_step_hdr  = reinterpret_cast<const uint32_t*>(in_m2_blob + hdr->nt_step_hdr_byte_off);
    const auto* hit_esc_base = reinterpret_cast<const uint32_t*>(in_m2_blob + hdr->hit_esc_base_byte_off);
    const auto* hit_tid_mask = reinterpret_cast<const uint32_t*>(in_m2_blob + hdr->hit_tid_mask_byte_off);
    const auto* esc_u8       = in_m2_blob + hdr->esc_u8_byte_off;

    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint8_t* ew1 = out_w1_fp4 + size_t(e) * rows_per_exp * row_wbytes;
        uint8_t* es1 = out_s1_u8  + size_t(e) * rows_per_exp * row_sc;
        uint8_t* ew3 = is_w2 ? nullptr : (out_w3_fp4 + size_t(e) * rows_per_exp * row_wbytes);
        uint8_t* es3 = is_w2 ? nullptr : (out_s3_u8  + size_t(e) * rows_per_exp * row_sc);

        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            const size_t nt_glob = size_t(e) * num_nt + nt;
            const uint32_t* h = nt_step_hdr + nt_glob * 4u;
            const uint32_t nt_hit_base = h[3];
            const uint32_t* nt_base = in_tiles + nt_glob * size_t(nt_stride_u32);

            for (uint32_t step64 = 0u; step64 < n_steps64; ++step64) {
                const uint32_t kt = step64 >> 1u;
                const uint32_t g_base = (step64 & 1u) * 2u;
                const uint32_t* sp = is_b1
                    ? (nt_base + size_t(kt >> 2u) * size_t(kP3B1TileU32s))
                    : (nt_base + size_t(kt >> 1u) * size_t(kP3B2TileU32s));
                const uint8_t* wsrc = reinterpret_cast<const uint8_t*>(
                    sp + 32u + size_t(is_b1 ? (kt & 3u) : (kt & 1u)) * 1024u);

                const bool step_hit = ((h[step64 >> 5u] >> (step64 & 31u)) & 1u) != 0u;
                const uint32_t h_idx = step_hit ? (nt_hit_base + cpu_regbm_hit_rank(h, step64)) : 0u;
                if (step_hit && h_idx >= hdr->num_hit_steps) {
                    throw std::out_of_range("unpack_regbm_m2: hit_step index out of bounds");
                }
                const uint32_t* tmask = step_hit ? (hit_tid_mask + size_t(h_idx) * 4u) : nullptr;
                const uint32_t ebase = step_hit ? hit_esc_base[h_idx] : 0u;

                for (uint32_t tid = 0u; tid < 128u; ++tid) {
                    const uint32_t r_loc = tid >> 1u;
                    const uint32_t w_hlf = tid & 1u;
                    const uint32_t is_hi = (r_loc >= 32u) ? 1u : 0u;
                    const uint32_t r32   = r_loc & 31u;
                    const uint32_t g     = g_base + w_hlf;
                    const uint32_t row   = is_w2 ? (nt * 64u + r_loc) : (nt * 32u + r32);
                    uint8_t* wdst = (!is_w2 && is_hi) ? ew3 : ew1;
                    uint8_t* sdst = (!is_w2 && is_hi) ? es3 : es1;

                    const uint32_t shift = is_b1
                        ? (((kt & 3u) * 4u + g) + ((r32 & 1u) * 16u))
                        : (((kt & 1u) * 8u + g * 2u) + ((r32 & 1u) * 16u));
                    const uint32_t mask = is_b1 ? 1u : 3u;
                    uint8_t sc = uint8_t(base + ((sp[is_hi * 16u + (r32 >> 1u)] >> shift) & mask));
                    if (step_hit && (((tmask[tid >> 5u] >> (tid & 31u)) & 1u) != 0u)) {
                        const uint32_t eidx = ebase + cpu_popcount_below_128(tmask, tid);
                        if (eidx >= hdr->num_escapes) {
                            throw std::out_of_range("unpack_regbm_m2: escape index out of bounds");
                        }
                        sc = esc_u8[eidx];
                    }
                    sdst[size_t(row) * row_sc + size_t(kt) * 4u + g] = sc;
                    const uint32_t w_slot = is_w2
                        ? (g * 64u + r_loc)
                        : (is_hi * 128u + g * 32u + r32);
                    std::memcpy(
                        wdst + size_t(row) * row_wbytes + size_t(kt) * 64u + size_t(g) * 16u,
                        wsrc + size_t(w_slot) * 16u,
                        16u);
                }
            }
        }
    }
}

} // namespace

uint64_t pack_w13_regbm_m2(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_m2_blob,
    uint8_t scale_bits,
    uint8_t scale_base,
    uint32_t num_threads)
{
    return pack_regbm_m2_common(
        false, num_experts, w1_fp4, s1_u8, w3_fp4, s3_u8,
        out_tiles, out_m2_blob, scale_bits, scale_base, num_threads);
}

uint64_t pack_w2_regbm_m2(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_m2_blob,
    uint8_t scale_bits,
    uint8_t scale_base,
    uint32_t num_threads)
{
    return pack_regbm_m2_common(
        true, num_experts, w2_fp4, s2_u8, nullptr, nullptr,
        out_tiles, out_m2_blob, scale_bits, scale_base, num_threads);
}

void unpack_w13_regbm_m2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_m2_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8)
{
    unpack_regbm_m2_common(
        false, num_experts, in_tiles, in_m2_blob,
        out_w1_fp4, out_s1_u8, out_w3_fp4, out_s3_u8);
}

void unpack_w2_regbm_m2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_m2_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8)
{
    unpack_regbm_m2_common(
        true, num_experts, in_tiles, in_m2_blob,
        out_w2_fp4, out_s2_u8, nullptr, nullptr);

}

void unpack_w2_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t b2_base)
{
    unpack_w2_b2_with_base_tbl(
        num_experts, in_tiles, in_csr_blob,
        kMoeScaleB2Inline2BitSparseDir, nullptr,
        out_w2_fp4, out_s2_u8, b2_base);
}

// ============================================================================
// UP6-P4: PO-D2-4 Exact ceil_e4m3fn & Sound Post-act_quant Upper Bound
// ============================================================================
double po_d2_4_e4m3fn_to_f64(uint8_t code) {
    const uint32_t mag = code & 0x7Fu;
    if (mag == 0x7Fu) return std::numeric_limits<double>::quiet_NaN();
    const double sign = (code & 0x80u) ? -1.0 : 1.0;
    const uint32_t exp_bits = (mag >> 3u) & 0x0Fu;
    const uint32_t mant = mag & 0x07u;
    if (exp_bits == 0u) {
        return sign * std::ldexp(double(mant), -9);
    }
    return sign * std::ldexp(1.0 + double(mant) / 8.0, int(exp_bits) - 7);
}

uint8_t po_d2_4_ceil_e4m3fn(double x) {
    if (!(x > 0.0)) return 0x00u; // 0 or negative -> +0.0 (norms are >= 0)
    // Finite positive E4M3FN codes are strictly monotonic over 0x00..0x7E (0..448.0).
    // 0x7F is NaN, so clamp overflow safely to 0x7E (448.0).
    uint32_t lo = 1u;
    uint32_t hi = 0x7Eu;
    if (x >= 448.0) return 0x7Eu;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        if (po_d2_4_e4m3fn_to_f64(uint8_t(mid)) >= x) {
            hi = mid;
        } else {
            lo = mid + 1u;
        }
    }
    return uint8_t(lo);
}

float po_d2_4_sound_salience_bound(float abs_h_pre, float sc_aq, uint8_t col_norm_fp8) {
    const double norm_ceil = po_d2_4_e4m3fn_to_f64(col_norm_fp8);
    if (!std::isfinite(norm_ceil) || norm_ceil <= 0.0) return 0.0f;
    const double a = (abs_h_pre > 0.0f) ? double(abs_h_pre) : 0.0;
    const double s = (sc_aq > 0.0f) ? double(sc_aq) : 0.0;
    // Exact RT2-D2 PO-D2-4 bound: normal E4M3FN * BF16^2 (1.0672f) + subnormal slack (2^-9 * sc_aq).
    return float((double(kP4PoD24NormalFactor) * a + double(kP4PoD24SubnormalSlack) * s) * norm_ceil);
}

// ============================================================================
// UP6-P4: K-Outer W2 ([E, 2304, 2560 B] + [E, 72, 1280 B]) + base_nt_1b + 14K2
// Sentinel kg_off[] Directory (0 cnt_10b overflow!) + PO-D2-4 W2 Column Norms
// ============================================================================
uint64_t pack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* w2_fp4,
    const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t* out_scales,
    uint8_t* out_col_norms_fp8,
    std::vector<uint8_t>& out_14k2_blob,
    std::vector<uint32_t>& out_base_nt_1b,
    uint32_t num_threads)
{
    static constexpr double kFp4E2m1Lut[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    constexpr size_t kRawRowWBytes = kMoeInter / 2u;     // 1152 B
    constexpr size_t kRawRowSc     = kMoeInter / 32u;    // 72 scales
    constexpr size_t kRawExpWBytes = size_t(kDim) * kRawRowWBytes;
    constexpr size_t kRawExpSc     = size_t(kDim) * kRawRowSc;

    constexpr size_t kOutExpWBytes = size_t(kMoeInter) * kP4KOuterW2RowBytes;
    constexpr size_t kOutExpSBytes = size_t(kP4KOuterW2Kg) * kP4KOuterW2ScaleRowBytes;
    constexpr uint32_t kScWordsPerKg = kP4KOuterW2ScaleRowBytes / uint32_t(sizeof(uint32_t)); // 320

    const size_t n_nt_tot = size_t(num_experts) * kP4KOuterW2Kg;
    const size_t base_words = (n_nt_tot + 31u) / 32u;
    out_base_nt_1b.assign(base_words, 0u);
    std::vector<uint8_t> base_bits(n_nt_tot, 0u);

    // Per-expert per-kg escape entries (row_13b | (sc_8b << 13)).
    std::vector<std::vector<std::vector<uint32_t>>> exp_kg_esc(num_experts);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        exp_kg_esc[e].resize(kP4KOuterW2Kg);
    }

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w2_raw = w2_fp4 + size_t(e) * kRawExpWBytes;
        const uint8_t* e_s2_raw = s2_u8  + size_t(e) * kRawExpSc;
        uint8_t* e_w2_dst       = out_tiles + size_t(e) * kOutExpWBytes;
        uint8_t* e_s2_dst       = out_scales + size_t(e) * kOutExpSBytes;

        std::memset(e_w2_dst, 0, kOutExpWBytes);
        std::memset(e_s2_dst, 0, kOutExpSBytes);

        // 1. Choose optimal base_nt_1b in {119u, 120u} per (e, kg) & pack 2-bit scales + 14K2 escapes.
        for (uint32_t kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            uint32_t esc_119 = 0u;
            uint32_t esc_120 = 0u;
            for (uint32_t n = 0u; n < kDim; ++n) {
                const uint8_t sc = e_s2_raw[size_t(n) * kRawRowSc + kg];
                if (sc < 119u || sc > 122u) esc_119++;
                if (sc < 120u || sc > 123u) esc_120++;
            }
            const uint8_t bit = (esc_120 < esc_119) ? 1u : 0u;
            const uint32_t sc_base = uint32_t(kP3B2ScaleBase) + uint32_t(bit);
            base_bits[size_t(e) * kP4KOuterW2Kg + kg] = bit;

            auto* sc_row_u32 = reinterpret_cast<uint32_t*>(e_s2_dst + size_t(kg) * kP4KOuterW2ScaleRowBytes);
            std::memset(sc_row_u32, 0, size_t(kScWordsPerKg) * sizeof(uint32_t));
            auto& esc_vec = exp_kg_esc[e][kg];

            for (uint32_t n = 0u; n < kDim; ++n) {
                const uint8_t sc = e_s2_raw[size_t(n) * kRawRowSc + kg];
                if (sc >= sc_base && sc <= sc_base + 3u) {
                    const uint32_t code2 = uint32_t(sc - sc_base);
                    sc_row_u32[n >> 4u] |= (code2 << ((n & 15u) * 2u));
                } else {
                    // Default inline code 0 -> sc_base; exact override in 14K2 sentinel kg_off[]!
                    esc_vec.push_back((n & 0x1FFFu) | (uint32_t(sc) << 13u));
                }
            }
        }

        // 2. Transpose raw FP4 [N=5120, K/2=1152] -> K-outer [K=2304, N/2=2560 B] (low nibble = even n).
        for (uint32_t n = 0u; n < kDim; ++n) {
            const uint8_t* src_row = e_w2_raw + size_t(n) * kRawRowWBytes;
            const size_t dst_byte_off = size_t(n >> 1u);
            const uint32_t dst_shift  = (n & 1u) * 4u;
            for (uint32_t kb = 0u; kb < kRawRowWBytes; ++kb) {
                const uint8_t packed = src_row[kb];
                const uint8_t nib0 = packed & 0x0Fu;
                const uint8_t nib1 = (packed >> 4u) & 0x0Fu;
                const uint32_t k0 = kb * 2u;
                const uint32_t k1 = k0 + 1u;
                e_w2_dst[size_t(k0) * kP4KOuterW2RowBytes + dst_byte_off] |= uint8_t(nib0 << dst_shift);
                e_w2_dst[size_t(k1) * kP4KOuterW2RowBytes + dst_byte_off] |= uint8_t(nib1 << dst_shift);
            }
        }

        // 3. Optional PO-D2-4 W2 column L2 norms ||W2[:,k]||_2 -> ceil_e4m3fn (NO w3_row_norms_fp8!).
        if (out_col_norms_fp8 != nullptr) {
            uint8_t* e_norms = out_col_norms_fp8 + size_t(e) * kMoeInter;
            for (uint32_t k = 0u; k < kMoeInter; ++k) {
                const uint32_t kg = k >> 5u;
                const uint8_t* w_row = e_w2_dst + size_t(k) * kP4KOuterW2RowBytes;
                double sum_sq = 0.0;
                for (uint32_t n = 0u; n < kDim; ++n) {
                    const uint8_t nib = (w_row[n >> 1u] >> ((n & 1u) * 4u)) & 0x0Fu;
                    const double fv = kFp4E2m1Lut[nib];
                    if (fv == 0.0) continue;
                    const uint8_t sc = e_s2_raw[size_t(n) * kRawRowSc + kg];
                    const double sv = (sc == 0xFFu) ? 0.0 : std::ldexp(fv, int(sc) - 127);
                    sum_sq += sv * sv;
                }
                e_norms[k] = po_d2_4_ceil_e4m3fn(std::sqrt(sum_sq));
            }
        }
    });

    // Pack base_nt_1b bitvector.
    for (size_t i = 0u; i < n_nt_tot; ++i) {
        if (base_bits[i]) {
            out_base_nt_1b[i >> 5u] |= (1u << (i & 31u));
        }
    }

    // Build sentinel-terminated 14K2 (e, kg)-major directory (ZERO cnt_10b overflow!).
    std::vector<uint32_t> exp_off(size_t(num_experts) + 1u, 0u);
    std::vector<uint32_t> kg_bm(size_t(num_experts) * 3u, 0u);
    std::vector<uint32_t> kg_off;
    std::vector<uint32_t> entries;

    uint64_t total_esc = 0u;
    size_t total_nonempty_kg = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        for (uint32_t kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            if (!exp_kg_esc[e][kg].empty()) {
                total_nonempty_kg++;
                total_esc += exp_kg_esc[e][kg].size();
            }
        }
    }
    kg_off.reserve(total_nonempty_kg + 1u);
    entries.reserve(size_t(total_esc));

    for (uint32_t e = 0u; e < num_experts; ++e) {
        exp_off[e] = uint32_t(kg_off.size());
        for (uint32_t kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            const auto& v = exp_kg_esc[e][kg];
            if (v.empty()) continue;
            kg_bm[size_t(e) * 3u + (kg >> 5u)] |= (1u << (kg & 31u));
            kg_off.push_back(uint32_t(entries.size()));
            entries.insert(entries.end(), v.begin(), v.end());
        }
    }
    exp_off[num_experts] = uint32_t(kg_off.size());
    kg_off.push_back(uint32_t(entries.size())); // Sentinel terminating final (e, kg) slice!

    const size_t val_count = std::max<size_t>(1u, entries.size());
    const size_t base_count = std::max<size_t>(1u, out_base_nt_1b.size());

    const size_t eo_off   = align_up_64(sizeof(B2KOuterDirHeader));
    const size_t eo_bytes = exp_off.size() * sizeof(uint32_t);
    const size_t bm_off   = align_up_64(eo_off + eo_bytes);
    const size_t bm_bytes = kg_bm.size() * sizeof(uint32_t);
    const size_t ko_off   = align_up_64(bm_off + bm_bytes);
    const size_t ko_bytes = kg_off.size() * sizeof(uint32_t);
    const size_t ev_off   = align_up_64(ko_off + ko_bytes);
    const size_t ev_bytes = val_count * sizeof(uint32_t);
    const size_t bn_off   = align_up_64(ev_off + ev_bytes);
    const size_t bn_bytes = base_count * sizeof(uint32_t);
    const size_t tot      = align_up_64(bn_off + bn_bytes);
    if (tot > size_t(std::numeric_limits<uint32_t>::max())) {
        throw std::overflow_error("14K2 B2KOuterDir total_bytes exceeded uint32_t limit");
    }

    out_14k2_blob.assign(tot, 0u);
    B2KOuterDirHeader hdr{};
    hdr.magic              = kP3B2KOuterDirMagic;
    hdr.num_experts        = num_experts;
    hdr.num_kg             = kP4KOuterW2Kg;
    hdr.num_rows           = kDim;
    hdr.num_nonempty_kg    = uint32_t(total_nonempty_kg);
    hdr.num_escapes        = uint32_t(entries.size());
    hdr.exp_off_byte_off   = uint32_t(eo_off);
    hdr.kg_bm_byte_off     = uint32_t(bm_off);
    hdr.kg_off_byte_off    = uint32_t(ko_off);
    hdr.entry_val_byte_off = uint32_t(ev_off);
    hdr.base_nt_byte_off   = uint32_t(bn_off);
    hdr.total_bytes        = uint32_t(tot);

    std::memcpy(out_14k2_blob.data(), &hdr, sizeof(hdr));
    std::memcpy(out_14k2_blob.data() + eo_off, exp_off.data(), eo_bytes);
    if (!kg_bm.empty()) {
        std::memcpy(out_14k2_blob.data() + bm_off, kg_bm.data(), bm_bytes);
    }
    std::memcpy(out_14k2_blob.data() + ko_off, kg_off.data(), ko_bytes);
    if (!entries.empty()) {
        std::memcpy(out_14k2_blob.data() + ev_off, entries.data(), entries.size() * sizeof(uint32_t));
    }
    if (!out_base_nt_1b.empty()) {
        std::memcpy(out_14k2_blob.data() + bn_off, out_base_nt_1b.data(), out_base_nt_1b.size() * sizeof(uint32_t));
    }
    return total_esc;
}

void unpack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    const uint8_t* in_scales,
    const uint8_t* in_14k2_blob,
    uint8_t* out_w2_fp4,
    uint8_t* out_s2_u8)
{
    if (in_14k2_blob == nullptr) {
        throw std::invalid_argument("unpack_w2_kouter_b2_14k2: null 14K2 blob");
    }
    B2KOuterDirHeader hdr{};
    std::memcpy(&hdr, in_14k2_blob, sizeof(hdr));
    if (hdr.magic != kP3B2KOuterDirMagic || hdr.num_kg != kP4KOuterW2Kg ||
        hdr.num_rows != kDim || num_experts > hdr.num_experts) {
        throw std::out_of_range("unpack_w2_kouter_b2_14k2: invalid 14K2 header");
    }
    const size_t tot = size_t(hdr.total_bytes);
    const size_t eo_end = size_t(hdr.exp_off_byte_off) + (size_t(hdr.num_experts) + 1u) * sizeof(uint32_t);
    const size_t bm_end = size_t(hdr.kg_bm_byte_off) + size_t(hdr.num_experts) * 3u * sizeof(uint32_t);
    const size_t ko_end = size_t(hdr.kg_off_byte_off) + (size_t(hdr.num_nonempty_kg) + 1u) * sizeof(uint32_t);
    const size_t ev_end = size_t(hdr.entry_val_byte_off) + std::max<size_t>(1u, size_t(hdr.num_escapes)) * sizeof(uint32_t);
    const size_t bn_words = (size_t(hdr.num_experts) * kP4KOuterW2Kg + 31u) / 32u;
    const size_t bn_end = size_t(hdr.base_nt_byte_off) + std::max<size_t>(1u, bn_words) * sizeof(uint32_t);
    if (tot < sizeof(B2KOuterDirHeader) || eo_end > tot || bm_end > tot ||
        ko_end > tot || ev_end > tot || bn_end > tot) {
        throw std::out_of_range("unpack_w2_kouter_b2_14k2: 14K2 section bounds overflow");
    }

    const auto* exp_off  = reinterpret_cast<const uint32_t*>(in_14k2_blob + hdr.exp_off_byte_off);
    const auto* kg_bm    = reinterpret_cast<const uint32_t*>(in_14k2_blob + hdr.kg_bm_byte_off);
    const auto* kg_off   = reinterpret_cast<const uint32_t*>(in_14k2_blob + hdr.kg_off_byte_off);
    const auto* entries  = reinterpret_cast<const uint32_t*>(in_14k2_blob + hdr.entry_val_byte_off);
    const auto* base_nt  = reinterpret_cast<const uint32_t*>(in_14k2_blob + hdr.base_nt_byte_off);

    constexpr size_t kRawRowWBytes = kMoeInter / 2u;
    constexpr size_t kRawRowSc     = kMoeInter / 32u;
    constexpr size_t kRawExpWBytes = size_t(kDim) * kRawRowWBytes;
    constexpr size_t kRawExpSc     = size_t(kDim) * kRawRowSc;
    constexpr size_t kInExpWBytes  = size_t(kMoeInter) * kP4KOuterW2RowBytes;
    constexpr size_t kInExpSBytes  = size_t(kP4KOuterW2Kg) * kP4KOuterW2ScaleRowBytes;

    std::memset(out_w2_fp4, 0, size_t(num_experts) * kRawExpWBytes);

    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint8_t* e_src_w = in_tiles + size_t(e) * kInExpWBytes;
        const uint8_t* e_src_s = in_scales + size_t(e) * kInExpSBytes;
        uint8_t* e_dst_w       = out_w2_fp4 + size_t(e) * kRawExpWBytes;
        uint8_t* e_dst_s       = out_s2_u8 + size_t(e) * kRawExpSc;

        // 1. Inverse transpose FP4 [K=2304, 2560 B] -> [N=5120, 1152 B].
        for (uint32_t k = 0u; k < kMoeInter; ++k) {
            const uint8_t* k_row = e_src_w + size_t(k) * kP4KOuterW2RowBytes;
            const size_t dst_kb = size_t(k >> 1u);
            const uint32_t dst_sh = (k & 1u) * 4u;
            for (uint32_t n = 0u; n < kDim; ++n) {
                const uint8_t nib = (k_row[n >> 1u] >> ((n & 1u) * 4u)) & 0x0Fu;
                e_dst_w[size_t(n) * kRawRowWBytes + dst_kb] |= uint8_t(nib << dst_sh);
            }
        }

        // 2. Decode 2-bit scales with base_nt_1b in {119u, 120u}, then apply sentinel 14K2 escapes.
        uint32_t local_nonempty_idx = 0u;
        const uint32_t eo0 = exp_off[e];
        const uint32_t eo1 = exp_off[e + 1u];
        if (eo0 > eo1 || eo1 > hdr.num_nonempty_kg) {
            throw std::out_of_range("unpack_w2_kouter_b2_14k2: exp_off out of bounds");
        }
        for (uint32_t kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            const uint32_t nt_id = e * kP4KOuterW2Kg + kg;
            const uint32_t bit = (base_nt[nt_id >> 5u] >> (nt_id & 31u)) & 1u;
            const uint32_t sc_base = uint32_t(kP3B2ScaleBase) + bit;
            const auto* sc_row_u32 = reinterpret_cast<const uint32_t*>(e_src_s + size_t(kg) * kP4KOuterW2ScaleRowBytes);
            for (uint32_t n = 0u; n < kDim; ++n) {
                const uint32_t code2 = (sc_row_u32[n >> 4u] >> ((n & 15u) * 2u)) & 3u;
                e_dst_s[size_t(n) * kRawRowSc + kg] = uint8_t(sc_base + code2);
            }
            const bool has_esc = (((kg_bm[size_t(e) * 3u + (kg >> 5u)] >> (kg & 31u)) & 1u) != 0u);
            if (has_esc) {
                const uint32_t slot = eo0 + local_nonempty_idx++;
                if (slot >= eo1) {
                    throw std::out_of_range("unpack_w2_kouter_b2_14k2: kg_bm/exp_off mismatch");
                }
                const uint32_t i0 = kg_off[slot];
                const uint32_t i1 = kg_off[slot + 1u];
                if (i0 > i1 || i1 > hdr.num_escapes) {
                    throw std::out_of_range("unpack_w2_kouter_b2_14k2: kg_off sentinel out of bounds");
                }
                for (uint32_t i = i0; i < i1; ++i) {
                    const uint32_t ev = entries[i];
                    const uint32_t n = ev & 0x1FFFu;
                    const uint8_t sc_true = uint8_t((ev >> 13u) & 0xFFu);
                    if (n >= kDim) {
                        throw std::out_of_range("unpack_w2_kouter_b2_14k2: escape row_n >= kDim");
                    }
                    e_dst_s[size_t(n) * kRawRowSc + kg] = sc_true;
                }
            }
        }
        if (eo0 + local_nonempty_idx != eo1) {
            throw std::out_of_range("unpack_w2_kouter_b2_14k2: leftover nonempty kg entries");
        }
    }
}

// ============================================================================
// UP6-P4: Optional Split W1 (BK=512, 8,320 B = 65 exact CLs, 0 B bloat!)
//         & Split W3 ([E, 2304, 2560 B] + [E, 2304, 40 B]) + 14S2 dirs
// ============================================================================
uint64_t pack_w1_split_bk512_b2(
    uint32_t num_experts,
    const uint8_t* w1_fp4,
    const uint8_t* s1_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads)
{
    constexpr size_t kRowWBytes = kDim / 2u;    // 2560 B
    constexpr size_t kRowSc     = kDim / 32u;   // 160 scales
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;
    constexpr uint32_t kSupU32s = kP4W1SplitSuperTileBytes / 4u; // 2080 u32 = 8,320 B = 65 exact CLs
    const uint32_t n_nt_tot     = num_experts * kC4W13Nt;
    const uint32_t n_rows_tot   = num_experts * kMoeInter;

    std::vector<uint8_t> nt_hit(n_nt_tot, 0u);
    std::vector<std::vector<RawRowEscape>> exp_escapes(num_experts);

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w1 = w1_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s1 = s1_u8  + size_t(e) * kExpSc;
        auto& local_esc = exp_escapes[e];

        for (uint32_t nt = 0u; nt < kC4W13Nt; ++nt) {
            const uint32_t r_base = nt * 32u;
            bool hit = false;
            for (uint32_t sup = 0u; sup < kP4W1SplitSuperKt; ++sup) {
                const size_t sup_idx = (size_t(e) * kC4W13Nt + nt) * kP4W1SplitSuperKt + sup;
                uint32_t* sp = out_tiles + sup_idx * kSupU32s;
                std::memset(sp, 0, 128u); // 32 rows * 16 g32 * 2b = 128 B exact header!
                uint8_t* w_dst = reinterpret_cast<uint8_t*>(sp + 32u); // 8,192 B exact payload!

                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint32_t row = r_base + r;
                    const uint32_t rg = e * kMoeInter + row;
                    const uint8_t* s_row = e_s1 + size_t(row) * kRowSc + sup * 16u;
                    uint32_t sc_word = 0u;
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        const uint32_t kg = sup * 16u + g;
                        const uint8_t sc = s_row[g];
                        if (sc >= kP3B2ScaleBase && sc <= kP3B2ScaleBase + 3u) {
                            sc_word |= uint32_t(sc - kP3B2ScaleBase) << (2u * g);
                        } else {
                            local_esc.push_back(RawRowEscape{rg, uint16_t((uint16_t(sc) << 8u) | kg)});
                            hit = true;
                        }
                    }
                    sp[r] = sc_word;
                    const uint8_t* w_row = e_w1 + size_t(row) * kRowWBytes + sup * 256u;
                    // Group-major [16 g32][32 rows][16 B] = 8,192 B exact, coalesced uint4 loads!
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        std::memcpy(w_dst + (size_t(g) * 32u + r) * 16u, w_row + size_t(g) * 16u, 16u);
                    }
                }
            }
            if (hit) nt_hit[e * kC4W13Nt + nt] = 1u;
        }
    });

    std::vector<uint32_t> nt_bm((n_nt_tot + 31u) / 32u, 0u);
    for (uint32_t i = 0u; i < n_nt_tot; ++i) {
        if (nt_hit[i]) nt_bm[i >> 5u] |= (1u << (i & 31u));
    }
    uint64_t esc_count = 0u;
    build_b2_sparse_dir_blob(num_experts, kC4W13Nt, n_rows_tot, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

uint64_t pack_w3_split_b2(
    uint32_t num_experts,
    const uint8_t* w3_fp4,
    const uint8_t* s3_u8,
    uint8_t* out_tiles,
    uint8_t* out_scales,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads)
{
    constexpr size_t kRowWBytes = kDim / 2u;    // 2560 B
    constexpr size_t kRowSc     = kDim / 32u;   // 160 scales -> 40 B at 2 b/scale
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;
    constexpr size_t kExpScOut  = size_t(kMoeInter) * kP4W3SplitScaleRowBytes;
    const uint32_t n_nt_tot     = num_experts * kC4W13Nt;
    const uint32_t n_rows_tot   = num_experts * kMoeInter;

    std::vector<uint8_t> nt_hit(n_nt_tot, 0u);
    std::vector<std::vector<RawRowEscape>> exp_escapes(num_experts);

    parallel_for_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* e_w3_src = w3_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* e_s3_src = s3_u8  + size_t(e) * kExpSc;
        uint8_t* e_w3_dst       = out_tiles + size_t(e) * kExpWBytes;
        uint8_t* e_s3_dst       = out_scales + size_t(e) * kExpScOut;
        auto& local_esc = exp_escapes[e];

        std::memcpy(e_w3_dst, e_w3_src, kExpWBytes);
        std::memset(e_s3_dst, 0, kExpScOut);

        for (uint32_t row = 0u; row < kMoeInter; ++row) {
            const uint32_t rg = e * kMoeInter + row;
            const uint32_t nt = row >> 5u;
            const uint8_t* s_src = e_s3_src + size_t(row) * kRowSc;
            uint8_t* s_dst = e_s3_dst + size_t(row) * kP4W3SplitScaleRowBytes;
            for (uint32_t kg = 0u; kg < kRowSc; ++kg) {
                const uint8_t sc = s_src[kg];
                if (sc >= kP3B2ScaleBase && sc <= kP3B2ScaleBase + 3u) {
                    const uint8_t code2 = uint8_t(sc - kP3B2ScaleBase);
                    s_dst[kg >> 2u] |= uint8_t(code2 << ((kg & 3u) * 2u));
                } else {
                    local_esc.push_back(RawRowEscape{rg, uint16_t((uint16_t(sc) << 8u) | kg)});
                    nt_hit[e * kC4W13Nt + nt] = 1u;
                }
            }
        }
    });

    std::vector<uint32_t> nt_bm((n_nt_tot + 31u) / 32u, 0u);
    for (uint32_t i = 0u; i < n_nt_tot; ++i) {
        if (nt_hit[i]) nt_bm[i >> 5u] |= (1u << (i & 31u));
    }
    uint64_t esc_count = 0u;
    build_b2_sparse_dir_blob(num_experts, kC4W13Nt, n_rows_tot, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

} // namespace omlx::v41::moe
