// SPDX-License-Identifier: MIT
// Campaign UP-6 Track B Opt-In Pillar UP6-TB2 CPU Packers & Unpackers (C++20).
// Implements:
//   - P11-7b (BK=256 7xuint4 = 112 B/row, 57-CL B2 super-tile = 7,296 B, real-1214 Lloyd-Max + spares 121..127)
//   - P12-11b Zero-Stitch 60-CL Split-Plane (7,680 B exact, 16 B-aligned, odd/even sign-alternated 12-level
//     codebook + 2/32 raw exact 4-bit FP4 leftovers + optional 320 spare triplets 1728..2047)
//   - PO-D2-5 exhaustive integer verification ((c * 1821u) >> 18u, (c * 683u) >> 13u, (c * 187u) >> 11u)

#include "moe_tb2_pack.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

namespace omlx::v41::moe {

namespace {

inline size_t align_up_64(size_t v) {
    return (v + 63u) & ~size_t(63u);
}

inline uint32_t resolve_tb2_threads(uint32_t requested, uint32_t work_items) {
    if (work_items <= 1u) return 1u;
    const unsigned hw = std::min<uint32_t>(std::thread::hardware_concurrency(), 16u);
    const uint32_t t = (requested == 0u)
        ? ((hw > 0u) ? hw : 8u)
        : std::min<uint32_t>(requested, 16u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(t, work_items));
}

template <typename Fn>
void parallel_for_experts_tb2(uint32_t num_experts, uint32_t num_threads, Fn&& fn) {
    const uint32_t nt = resolve_tb2_threads(num_threads, num_experts);
    if (nt <= 1u) {
        for (uint32_t e = 0u; e < num_experts; ++e) fn(e);
        return;
    }
    std::atomic<uint32_t> next_e{0u};
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (uint32_t t = 0u; t < nt; ++t) {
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

// Canonicalize OCP E2M1 nibble: map -0.0 (8u) -> +0.0 (0u)
inline uint8_t canon_fp4_nibble(uint8_t n) {
    const uint8_t v = uint8_t(n & 0x0Fu);
    return (v == 8u) ? 0u : v;
}

inline uint8_t quantize_scalar_p11(float x) {
    uint8_t best_i = 0u;
    float best_d = std::fabs(x - kP11ScalarLut[0]);
    for (uint8_t i = 1u; i < 11u; ++i) {
        const float d = std::fabs(x - kP11ScalarLut[i]);
        if (d < best_d) {
            best_d = d;
            best_i = i;
        }
    }
    return best_i;
}

// Sign-alternated P12-11b quantizer matching kP12AsymScalarLut:
//   is_odd == false: alphabet is +kP12AsymScalarLut[d]
//   is_odd == true : alphabet is -kP12AsymScalarLut[11 - d]
inline float p12_level_val(uint32_t d, bool is_odd) {
    return is_odd ? -kP12AsymScalarLut[11u - d] : kP12AsymScalarLut[d];
}

inline uint8_t quantize_scalar_p12(float x, bool is_odd) {
    uint8_t best_i = 0u;
    float best_d = std::fabs(x - p12_level_val(0u, is_odd));
    for (uint8_t i = 1u; i < 12u; ++i) {
        const float d = std::fabs(x - p12_level_val(i, is_odd));
        if (d < best_d) {
            best_d = d;
            best_i = i;
        }
    }
    return best_i;
}

inline int find_p11_spare_code(uint8_t n0, uint8_t n1) {
    const uint8_t c0 = canon_fp4_nibble(n0);
    const uint8_t c1 = canon_fp4_nibble(n1);
    for (uint32_t i = 0u; i < kTb2P11SpareCount; ++i) {
        if (kP11SparePairNibbles[i][0] == c0 && kP11SparePairNibbles[i][1] == c1) {
            return int(kTb2P11ValidPairs + i);
        }
    }
    return -1;
}

inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                e -= 1;
            }
            m &= 0x03FFu;
            f_bits = sign | (uint32_t(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        f_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &f_bits, sizeof(out));
    return out;
}

inline void write_bits_lsb(uint8_t* dst, size_t bit_pos, uint32_t value, uint32_t nbits) {
    uint32_t rem = nbits;
    size_t bp = bit_pos;
    uint32_t val = value;
    while (rem > 0u) {
        const size_t byte_idx = bp >> 3u;
        const uint32_t bit_off = uint32_t(bp & 7u);
        const uint32_t take = std::min<uint32_t>(rem, 8u - bit_off);
        const uint32_t mask = (1u << take) - 1u;
        dst[byte_idx] = uint8_t((dst[byte_idx] & ~(mask << bit_off)) | ((val & mask) << bit_off));
        val >>= take;
        bp += take;
        rem -= take;
    }
}

inline uint32_t read_bits_lsb(const uint8_t* src, size_t bit_pos, uint32_t nbits) {
    uint32_t out = 0u;
    uint32_t done = 0u;
    size_t bp = bit_pos;
    while (done < nbits) {
        const size_t byte_idx = bp >> 3u;
        const uint32_t bit_off = uint32_t(bp & 7u);
        const uint32_t take = std::min<uint32_t>(nbits - done, 8u - bit_off);
        const uint32_t mask = (1u << take) - 1u;
        out |= ((uint32_t(src[byte_idx]) >> bit_off) & mask) << done;
        bp += take;
        done += take;
    }
    return out;
}

inline uint8_t encode_b2_scale_delta(uint8_t sc, bool& is_esc) {
    if (sc >= kP3B2ScaleBase && sc <= uint8_t(kP3B2ScaleBase + 3u)) {
        is_esc = false;
        return uint8_t(sc - kP3B2ScaleBase);
    }
    is_esc = true;
    return 0u;
}

struct Tb2RowEscape {
    uint32_t row_id;
    uint16_t esc_val; // lo8=kg, hi8=sc_true
};

// Build exact 14S2 2-level sparse directory blob (matches moe_c4_b2_pack.cpp bit-for-bit).
void build_tb2_b2_sparse_dir(
    uint32_t num_experts,
    uint32_t num_nt,
    uint32_t num_rows,
    const std::vector<uint32_t>& nt_bm,
    std::vector<std::vector<Tb2RowEscape>>& exp_escapes,
    std::vector<uint8_t>& out_blob,
    uint64_t& out_esc_count)
{
    std::vector<uint32_t> exp_off(size_t(num_experts) + 1u, 0u);
    std::vector<B2SparseRowEntry> row_ents;
    std::vector<uint16_t> row_vals;

    const uint64_t total_esc = std::accumulate(
        exp_escapes.begin(),
        exp_escapes.end(),
        uint64_t(0u),
        [](uint64_t acc, const std::vector<Tb2RowEscape>& v) {
            return acc + static_cast<uint64_t>(v.size());
        });
    row_vals.reserve(size_t(total_esc));
    row_ents.reserve(size_t(total_esc));

    for (uint32_t e = 0u; e < num_experts; ++e) {
        exp_off[e] = static_cast<uint32_t>(row_ents.size());
        auto& vec = exp_escapes[e];
        if (vec.empty()) continue;
        std::sort(vec.begin(), vec.end(), [](const Tb2RowEscape& a, const Tb2RowEscape& b) {
            if (a.row_id != b.row_id) return a.row_id < b.row_id;
            return (a.esc_val & 0xFFu) < (b.esc_val & 0xFFu);
        });
        size_t i = 0u;
        while (i < vec.size()) {
            const uint32_t rid = vec[i].row_id;
            const uint32_t esc_start = static_cast<uint32_t>(row_vals.size());
            size_t j = i;
            while (j < vec.size() && vec[j].row_id == rid) {
                row_vals.push_back(vec[j].esc_val);
                ++j;
            }
            const uint32_t cnt = static_cast<uint32_t>(j - i);
            B2SparseRowEntry ent{};
            ent.row_id      = rid;
            ent.esc_off_cnt = ((cnt & 0xFFu) << 24u) | (esc_start & 0xFFFFFFu);
            row_ents.push_back(ent);
            i = j;
        }
    }
    exp_off[num_experts] = static_cast<uint32_t>(row_ents.size());
    const uint32_t num_nonempty_rows = static_cast<uint32_t>(row_ents.size());
    if (row_ents.empty()) {
        row_ents.push_back(B2SparseRowEntry{0u, 0u});
    }
    if (row_vals.empty()) {
        row_vals.push_back(0u);
    }

    const size_t bm_off  = align_up_64(sizeof(B2SparseDirHeader));
    const size_t eo_off  = align_up_64(bm_off + nt_bm.size() * sizeof(uint32_t));
    const size_t ent_off = align_up_64(eo_off + exp_off.size() * sizeof(uint32_t));
    const size_t val_off = align_up_64(ent_off + row_ents.size() * sizeof(B2SparseRowEntry));
    const size_t tot     = align_up_64(val_off + row_vals.size() * sizeof(uint16_t));

    out_blob.assign(tot, 0u);
    B2SparseDirHeader hdr{};
    hdr.magic             = kP3B2SparseDirMagic;
    hdr.num_experts       = num_experts;
    hdr.num_nt            = num_nt;
    hdr.num_rows          = num_rows;
    hdr.num_nonempty_rows = num_nonempty_rows;
    hdr.num_escapes       = static_cast<uint32_t>(total_esc);
    hdr.nt_bitmap_byte_off = static_cast<uint32_t>(bm_off);
    hdr.exp_off_byte_off   = static_cast<uint32_t>(eo_off);
    hdr.row_ent_byte_off   = static_cast<uint32_t>(ent_off);
    hdr.row_val_byte_off   = static_cast<uint32_t>(val_off);
    hdr.total_bytes        = static_cast<uint32_t>(tot);

    std::memcpy(out_blob.data(), &hdr, sizeof(hdr));
    std::memcpy(out_blob.data() + bm_off, nt_bm.data(), nt_bm.size() * sizeof(uint32_t));
    std::memcpy(out_blob.data() + eo_off, exp_off.data(), exp_off.size() * sizeof(uint32_t));
    std::memcpy(out_blob.data() + ent_off, row_ents.data(), row_ents.size() * sizeof(B2SparseRowEntry));
    std::memcpy(out_blob.data() + val_off, row_vals.data(), row_vals.size() * sizeof(uint16_t));
    out_esc_count = total_esc;
}

inline int find_spare_triplet(
    const uint8_t* spare_320_nibs,
    uint8_t n0,
    uint8_t n1,
    uint8_t n2)
{
    if (!spare_320_nibs) return -1;
    const uint8_t c0 = canon_fp4_nibble(n0);
    const uint8_t c1 = canon_fp4_nibble(n1);
    const uint8_t c2 = canon_fp4_nibble(n2);
    for (uint32_t i = 0u; i < kTb2P12SpareCount; ++i) {
        const uint8_t* sp = spare_320_nibs + i * 3u;
        if (sp[0] == c0 && sp[1] == c1 && sp[2] == c2) {
            return int(kTb2P12ValidTriplets + i);
        }
    }
    return -1;
}

inline void write_w13_b2_scale_word(uint32_t* sc_u32, uint32_t is_w3, uint32_t r32, uint32_t sub, uint32_t g, uint8_t d) {
    const uint32_t widx = is_w3 * 16u + (r32 >> 1u);
    const uint32_t shift = (r32 & 1u) * 16u + sub * 8u + g * 2u;
    sc_u32[widx] = (sc_u32[widx] & ~(3u << shift)) | (uint32_t(d & 3u) << shift);
}

inline void write_w2_b2_scale_word(uint32_t* sc_u32, uint32_t r64, uint32_t sub, uint32_t g, uint8_t d) {
    const uint32_t widx = r64 >> 1u;
    const uint32_t shift = (r64 & 1u) * 16u + sub * 8u + g * 2u;
    sc_u32[widx] = (sc_u32[widx] & ~(3u << shift)) | (uint32_t(d & 3u) << shift);
}

} // namespace

// ============================================================================
// 1. PO-D2-5 EXHAUSTIVE INTEGER MAGIC-MUL VERIFICATION
// ============================================================================
bool verify_po_d2_5_exhaustive() {
    // 1. /11: (c * 187u) >> 11u exact on [0..120], spare codes [121..127] trigger OOB guard!
    for (uint32_t c = 0u; c < kTb2P11ValidPairs; ++c) {
        uint32_t q = 0u, r = 0u;
        if (!tb2_p11_unpack_pair_guarded(c, q, r)) return false;
        if (q != (c / 11u) || r != (c % 11u) || q > 10u || r > 10u) return false;
        if (q * 11u + r != c) return false;
    }
    for (uint32_t c = kTb2P11ValidPairs; c < kTb2P11TotalPairs; ++c) {
        uint32_t q = 0u, r = 0u;
        if (tb2_p11_unpack_pair_guarded(c, q, r)) return false; // MUST guard spare codes!
        const uint32_t unguarded_q = (c * kTb2Div11Mult) >> kTb2Div11Shift;
        if (unguarded_q != 11u) return false;
    }

    // 2. /144 & /12: (c * 1821u) >> 18u & (c * 683u) >> 13u exact across [0..2047]
    for (uint32_t c = 0u; c < kTb2P12TotalTriplets; ++c) {
        const uint32_t raw_d2_1821 = (c * kTb2Div144MinMult) >> kTb2Div144MinShift;
        const uint32_t raw_d1_683  = (c * kTb2Div12MinMult) >> kTb2Div12MinShift;
        const uint32_t raw_d1_2731 = (c * kTb2Div12AltMult) >> kTb2Div12AltShift;
        if (raw_d2_1821 != (c / 144u)) return false;
        if (raw_d1_683 != (c / 12u)) return false;
        if (raw_d1_2731 != (c / 12u)) return false;
    }

    // 3. Guarded P12-11b bijection over all 1,728 valid triplets + OOB guard on 320 spares
    for (uint32_t c = 0u; c < kTb2P12ValidTriplets; ++c) {
        uint32_t d2 = 0u, d1 = 0u, d0 = 0u;
        if (!tb2_p12_unpack_triplet_guarded(c, d2, d1, d0)) return false;
        if (d2 > 11u || d1 > 11u || d0 > 11u) return false;
        if (d2 * 144u + d1 * 12u + d0 != c) return false;

        uint32_t c2 = 0u, c1 = 0u, c0 = 0u;
        if (!tb2_p12_unpack_triplet_cascaded_guarded(c, c2, c1, c0)) return false;
        if (c2 != d2 || c1 != d1 || c0 != d0) return false;
    }
    for (uint32_t c = kTb2P12ValidTriplets; c < kTb2P12TotalTriplets; ++c) {
        uint32_t d2 = 0u, d1 = 0u, d0 = 0u;
        if (tb2_p12_unpack_triplet_guarded(c, d2, d1, d0)) return false; // MUST guard spares!
        const uint32_t raw_d2 = (c * kTb2Div144MinMult) >> kTb2Div144MinShift;
        if (raw_d2 < 12u || raw_d2 > 14u) return false;
    }
    return true;
}

// ============================================================================
// 2. CANONICAL 320 SPARE TRIPLETS (P12-11b codes 1728..2047)
// ============================================================================
void build_default_p12_spare_triplets(uint8_t out_nibs[kTb2P12SpareCount * 3u]) {
    // Score all 15^3 = 3,375 canonical E2M1 triplets by squared quantization error under
    // the odd/even sign-alternated asymmetric 12-level codebook (prioritizing real-1214
    // high-energy E2M1 error values +/-2.0, +/-1.5, +/-0.5, 0.0) and pick top 320.
    // Canonical E2M1 indices: 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6), 9..15 (-0.5..-6).
    static constexpr uint8_t kCanon15[15] = {
        0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 9u, 10u, 11u, 12u, 13u, 14u, 15u
    };
    struct Scored {
        float score;
        uint8_t n0, n1, n2;
    };
    std::array<Scored, 3375> all{};
    size_t idx = 0u;
    for (uint8_t a : kCanon15) {
        const float va = kFp4E2m1Table[a];
        const float da = va - p12_level_val(quantize_scalar_p12(va, false), false);
        const float ea = da * da;
        // Weight slightly by inverse magnitude so common +/-1.5, +/-2.0 beat ultra-rare tails
        const float wa = 1.0f / (1.0f + 0.15f * va * va);
        for (uint8_t b : kCanon15) {
            const float vb = kFp4E2m1Table[b];
            const float db = vb - p12_level_val(quantize_scalar_p12(vb, true), true);
            const float eb = db * db;
            const float wb = 1.0f / (1.0f + 0.15f * vb * vb);
            for (uint8_t c : kCanon15) {
                const float vc = kFp4E2m1Table[c];
                const float dc = vc - p12_level_val(quantize_scalar_p12(vc, false), false);
                const float ec = dc * dc;
                const float wc = 1.0f / (1.0f + 0.15f * vc * vc);
                all[idx++] = Scored{(ea + eb + ec) * (wa * wb * wc), a, b, c};
            }
        }
    }
    std::partial_sort(
        all.begin(),
        all.begin() + kTb2P12SpareCount,
        all.end(),
        [](const Scored& x, const Scored& y) { return x.score > y.score; });
    for (uint32_t i = 0u; i < kTb2P12SpareCount; ++i) {
        out_nibs[i * 3u + 0u] = all[i].n0;
        out_nibs[i * 3u + 1u] = all[i].n1;
        out_nibs[i * 3u + 2u] = all[i].n2;
    }
}

// ============================================================================
// 3. P11-7b PACKERS & UNPACKERS (g32 = 14 B, BK=256 = 112 B, Super-Tile = 7,296 B)
// ============================================================================
void pack_p11_7b_g32(
    const uint8_t fp4_16B[16],
    uint8_t out_14B[14],
    bool use_spare_codes)
{
    std::memset(out_14B, 0, 14u);
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint8_t byte = fp4_16B[p];
        const uint8_t n0 = uint8_t(byte & 0x0Fu);
        const uint8_t n1 = uint8_t((byte >> 4u) & 0x0Fu);
        uint32_t code = 0u;
        const int sp = use_spare_codes ? find_p11_spare_code(n0, n1) : -1;
        if (sp >= 0) {
            code = uint32_t(sp);
        } else {
            const uint8_t q0 = quantize_scalar_p11(kFp4E2m1Table[n0]);
            const uint8_t q1 = quantize_scalar_p11(kFp4E2m1Table[n1]);
            code = uint32_t(q0) * 11u + uint32_t(q1);
        }
        write_bits_lsb(out_14B, size_t(p) * 7u, code, 7u);
    }
}

void unpack_p11_7b_g32(
    const uint8_t in_14B[14],
    float out_32f[32],
    bool use_spare_codes)
{
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t c = read_bits_lsb(in_14B, size_t(p) * 7u, 7u);
        uint32_t q = 0u, r = 0u;
        if (tb2_p11_unpack_pair_guarded(c, q, r)) {
            out_32f[p * 2u + 0u] = kP11ScalarLut[q];
            out_32f[p * 2u + 1u] = kP11ScalarLut[r];
        } else if (use_spare_codes && c < kTb2P11TotalPairs) {
            const uint32_t bits = kP11PairH2Bits[c];
            out_32f[p * 2u + 0u] = fp16_bits_to_f32(uint16_t(bits & 0xFFFFu));
            out_32f[p * 2u + 1u] = fp16_bits_to_f32(uint16_t(bits >> 16u));
        } else {
            out_32f[p * 2u + 0u] = 0.0f;
            out_32f[p * 2u + 1u] = 0.0f;
        }
    }
}

void pack_p11_7b_bk256(
    const uint8_t fp4_128B[128],
    uint8_t out_112B[112],
    bool use_spare_codes)
{
    for (uint32_t g = 0u; g < 8u; ++g) {
        pack_p11_7b_g32(fp4_128B + size_t(g) * 16u, out_112B + size_t(g) * 14u, use_spare_codes);
    }
}

void unpack_p11_7b_bk256(
    const uint8_t in_112B[112],
    float out_256f[256],
    bool use_spare_codes)
{
    for (uint32_t g = 0u; g < 8u; ++g) {
        unpack_p11_7b_g32(in_112B + size_t(g) * 14u, out_256f + size_t(g) * 32u, use_spare_codes);
    }
}

uint64_t pack_w13_p11_7b(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    bool use_spare_codes,
    uint32_t num_threads)
{
    const uint32_t num_nt = kC4W13Nt;
    const uint32_t num_sup = kP3B2W13SuperKt;
    const uint32_t n_bm_words = (num_experts * num_nt + 31u) / 32u;
    std::vector<std::atomic<uint32_t>> nt_bm_atom(n_bm_words);
    for (auto& w : nt_bm_atom) w.store(0u, std::memory_order_relaxed);
    std::vector<std::vector<Tb2RowEscape>> exp_escapes(num_experts);

    parallel_for_experts_tb2(num_experts, num_threads, [&](uint32_t e) {
        auto& esc = exp_escapes[e];
        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            bool nt_has = false;
            for (uint32_t sup = 0u; sup < num_sup; ++sup) {
                uint8_t* st = out_tiles +
                    ((size_t(e) * num_nt + nt) * num_sup + sup) * kTb2P11SuperTileBytes;
                std::memset(st, 0, kTb2P11ScaleBytes);
                uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(st);
                uint8_t* data = st + kTb2P11ScaleBytes;

                for (uint32_t is_w3 = 0u; is_w3 < 2u; ++is_w3) {
                    const uint8_t* w_src = is_w3 ? w3_fp4 : w1_fp4;
                    const uint8_t* s_src = is_w3 ? s3_u8  : s1_u8;
                    for (uint32_t r32 = 0u; r32 < 32u; ++r32) {
                        const uint32_t row = nt * 32u + r32;
                        const size_t row_off_fp4 = (size_t(e) * kMoeInter + row) * 2560u + size_t(sup) * 128u;
                        const size_t row_off_sc  = (size_t(e) * kMoeInter + row) * 160u + size_t(sup) * 8u;
                        const uint32_t r_slot = is_w3 * 32u + r32;
                        pack_p11_7b_bk256(w_src + row_off_fp4, data + size_t(r_slot) * kTb2P11Bk256Bytes, use_spare_codes);

                        for (uint32_t kgl = 0u; kgl < 8u; ++kgl) {
                            const uint8_t sc = s_src[row_off_sc + kgl];
                            bool is_esc = false;
                            const uint8_t d = encode_b2_scale_delta(sc, is_esc);
                            write_w13_b2_scale_word(sc_u32, is_w3, r32, kgl >> 2u, kgl & 3u, d);
                            if (is_esc) {
                                nt_has = true;
                                const uint32_t kg = sup * 8u + kgl;
                                const uint32_t rg = (e * 2u + is_w3) * kMoeInter + row;
                                esc.push_back(Tb2RowEscape{rg, uint16_t((uint32_t(sc) << 8u) | (kg & 0xFFu))});
                            }
                        }
                    }
                }
            }
            if (nt_has) {
                const uint32_t nt_id = e * num_nt + nt;
                nt_bm_atom[nt_id >> 5u].fetch_or(1u << (nt_id & 31u), std::memory_order_relaxed);
            }
        }
    });

    std::vector<uint32_t> nt_bm(n_bm_words, 0u);
    for (uint32_t i = 0u; i < n_bm_words; ++i) {
        nt_bm[i] = nt_bm_atom[i].load(std::memory_order_relaxed);
    }
    uint64_t esc_count = 0u;
    build_tb2_b2_sparse_dir(num_experts, num_nt, num_experts * 2u * kMoeInter, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

uint64_t pack_w2_p11_7b(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    bool use_spare_codes,
    uint32_t num_threads)
{
    const uint32_t num_nt = kC4W2_64Nt;
    const uint32_t num_sup = kP3B2W2SuperKt;
    const uint32_t n_bm_words = (num_experts * num_nt + 31u) / 32u;
    std::vector<std::atomic<uint32_t>> nt_bm_atom(n_bm_words);
    for (auto& w : nt_bm_atom) w.store(0u, std::memory_order_relaxed);
    std::vector<std::vector<Tb2RowEscape>> exp_escapes(num_experts);

    parallel_for_experts_tb2(num_experts, num_threads, [&](uint32_t e) {
        auto& esc = exp_escapes[e];
        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            bool nt_has = false;
            for (uint32_t sup = 0u; sup < num_sup; ++sup) {
                uint8_t* st = out_tiles +
                    ((size_t(e) * num_nt + nt) * num_sup + sup) * kTb2P11SuperTileBytes;
                std::memset(st, 0, kTb2P11ScaleBytes);
                uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(st);
                uint8_t* data = st + kTb2P11ScaleBytes;

                for (uint32_t r64 = 0u; r64 < 64u; ++r64) {
                    const uint32_t row = nt * 64u + r64;
                    const size_t row_off_fp4 = (size_t(e) * kDim + row) * 1152u + size_t(sup) * 128u;
                    const size_t row_off_sc  = (size_t(e) * kDim + row) * 72u + size_t(sup) * 8u;
                    pack_p11_7b_bk256(w2_fp4 + row_off_fp4, data + size_t(r64) * kTb2P11Bk256Bytes, use_spare_codes);

                    for (uint32_t kgl = 0u; kgl < 8u; ++kgl) {
                        const uint8_t sc = s2_u8[row_off_sc + kgl];
                        bool is_esc = false;
                        const uint8_t d = encode_b2_scale_delta(sc, is_esc);
                        write_w2_b2_scale_word(sc_u32, r64, kgl >> 2u, kgl & 3u, d);
                        if (is_esc) {
                            nt_has = true;
                            const uint32_t kg = sup * 8u + kgl;
                            const uint32_t rg = e * kDim + row;
                            esc.push_back(Tb2RowEscape{rg, uint16_t((uint32_t(sc) << 8u) | (kg & 0xFFu))});
                        }
                    }
                }
            }
            if (nt_has) {
                const uint32_t nt_id = e * num_nt + nt;
                nt_bm_atom[nt_id >> 5u].fetch_or(1u << (nt_id & 31u), std::memory_order_relaxed);
            }
        }
    });

    std::vector<uint32_t> nt_bm(n_bm_words, 0u);
    for (uint32_t i = 0u; i < n_bm_words; ++i) {
        nt_bm[i] = nt_bm_atom[i].load(std::memory_order_relaxed);
    }
    uint64_t esc_count = 0u;
    build_tb2_b2_sparse_dir(num_experts, num_nt, num_experts * kDim, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

void unpack_w13_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    bool use_spare_codes)
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        for (uint32_t nt = 0u; nt < kC4W13Nt; ++nt) {
            for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
                const uint8_t* data = in_tiles +
                    ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kTb2P11SuperTileBytes + kTb2P11ScaleBytes;
                for (uint32_t is_w3 = 0u; is_w3 < 2u; ++is_w3) {
                    float* dst_mat = is_w3 ? out_w3_unscaled : out_w1_unscaled;
                    for (uint32_t r32 = 0u; r32 < 32u; ++r32) {
                        const uint32_t row = nt * 32u + r32;
                        const uint32_t r_slot = is_w3 * 32u + r32;
                        float* dst = dst_mat + (size_t(e) * kMoeInter + row) * kDim + size_t(sup) * 256u;
                        unpack_p11_7b_bk256(data + size_t(r_slot) * kTb2P11Bk256Bytes, dst, use_spare_codes);
                    }
                }
            }
        }
    }
}

void unpack_w2_p11_7b_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    bool use_spare_codes)
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        for (uint32_t nt = 0u; nt < kC4W2_64Nt; ++nt) {
            for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
                const uint8_t* data = in_tiles +
                    ((size_t(e) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup) * kTb2P11SuperTileBytes + kTb2P11ScaleBytes;
                for (uint32_t r64 = 0u; r64 < 64u; ++r64) {
                    const uint32_t row = nt * 64u + r64;
                    float* dst = out_w2_unscaled + (size_t(e) * kDim + row) * kMoeInter + size_t(sup) * 256u;
                    unpack_p11_7b_bk256(data + size_t(r64) * kTb2P11Bk256Bytes, dst, use_spare_codes);
                }
            }
        }
    }
}

// ============================================================================
// 4. P12-11b ZERO-STITCH 60-CL SPLIT-PLANE (7,680 B EXACT, 16 B-ALIGNED)
// ============================================================================
void pack_p12_60cl_supertile(
    const uint8_t scales_128B[128],
    const uint8_t fp4_rows_64x128B[64u * 128u],
    uint8_t out_7680B[kTb2P12SuperTileBytes],
    const uint8_t* spare_320_nibs)
{
    // Plane 0: 1 CL (128 B) B2 2-bit UE8M0 scales
    std::memcpy(out_7680B, scales_128B, kTb2P12ScaleBytes);
    // Plane 1: 4 CLs (512 B = 32 uint4) raw exact 4-bit FP4 leftovers (2/g32: weights 30 & 31)
    uint8_t* leftovers = out_7680B + kTb2P12LeftoverOff;
    // Plane 2: 55 CLs (7,040 B = 40 * 11 uint4) 5,120 x 11-bit triplets (10/g32: weights 0..29)
    uint8_t* triplets = out_7680B + kTb2P12TripletOff;
    std::memset(triplets, 0, kTb2P12TripletBytes);

    for (uint32_t r_slot = 0u; r_slot < 64u; ++r_slot) {
        const uint8_t* row_fp4 = fp4_rows_64x128B + size_t(r_slot) * 128u;
        for (uint32_t kgl = 0u; kgl < 8u; ++kgl) {
            const uint8_t* g_fp4 = row_fp4 + size_t(kgl) * 16u;
            // Exact raw 4-bit FP4 leftovers: byte 15 holds w30 (lo4) and w31 (hi4) verbatim!
            leftovers[r_slot * 8u + kgl] = g_fp4[15u];

            // Extract 30 canonical nibbles for weights 0..29 -> 10 triplets
            uint8_t nibs[30];
            for (uint32_t b = 0u; b < 15u; ++b) {
                nibs[b * 2u + 0u] = uint8_t(g_fp4[b] & 0x0Fu);
                nibs[b * 2u + 1u] = uint8_t((g_fp4[b] >> 4u) & 0x0Fu);
            }
            for (uint32_t t = 0u; t < 10u; ++t) {
                const uint32_t w0_idx = t * 3u;
                const uint8_t n0 = nibs[w0_idx + 0u];
                const uint8_t n1 = nibs[w0_idx + 1u];
                const uint8_t n2 = nibs[w0_idx + 2u];
                uint32_t code = 0u;
                const int sp = find_spare_triplet(spare_320_nibs, n0, n1, n2);
                if (sp >= 0) {
                    code = uint32_t(sp);
                } else {
                    const uint32_t d2 = quantize_scalar_p12(kFp4E2m1Table[n0], ((w0_idx + 0u) & 1u) != 0u);
                    const uint32_t d1 = quantize_scalar_p12(kFp4E2m1Table[n1], ((w0_idx + 1u) & 1u) != 0u);
                    const uint32_t d0 = quantize_scalar_p12(kFp4E2m1Table[n2], ((w0_idx + 2u) & 1u) != 0u);
                    code = d2 * 144u + d1 * 12u + d0;
                }
                const size_t bit_pos = size_t(r_slot) * kTb2P12RowTripletBits + size_t(kgl * 10u + t) * 11u;
                write_bits_lsb(triplets, bit_pos, code, 11u);
            }
        }
    }
}

void unpack_p12_60cl_supertile_unscaled(
    const uint8_t in_7680B[kTb2P12SuperTileBytes],
    float out_64x256f[64u * 256u],
    const uint8_t* spare_320_nibs)
{
    const uint8_t* leftovers = in_7680B + kTb2P12LeftoverOff;
    const uint8_t* triplets  = in_7680B + kTb2P12TripletOff;

    for (uint32_t r_slot = 0u; r_slot < 64u; ++r_slot) {
        float* row_out = out_64x256f + size_t(r_slot) * 256u;
        for (uint32_t kgl = 0u; kgl < 8u; ++kgl) {
            float* g_out = row_out + size_t(kgl) * 32u;
            // Decode 10 triplets (w0..w29) using PO-D2-5 minimal (c * 1821u) >> 18u + OOB guard
            for (uint32_t t = 0u; t < 10u; ++t) {
                const size_t bit_pos = size_t(r_slot) * kTb2P12RowTripletBits + size_t(kgl * 10u + t) * 11u;
                const uint32_t c = read_bits_lsb(triplets, bit_pos, 11u);
                const uint32_t w0_idx = t * 3u;
                uint32_t d2 = 0u, d1 = 0u, d0 = 0u;
                if (tb2_p12_unpack_triplet_guarded(c, d2, d1, d0)) {
                    g_out[w0_idx + 0u] = p12_level_val(d2, ((w0_idx + 0u) & 1u) != 0u);
                    g_out[w0_idx + 1u] = p12_level_val(d1, ((w0_idx + 1u) & 1u) != 0u);
                    g_out[w0_idx + 2u] = p12_level_val(d0, ((w0_idx + 2u) & 1u) != 0u);
                } else if (spare_320_nibs && c < kTb2P12TotalTriplets) {
                    const uint8_t* sp = spare_320_nibs + size_t(c - kTb2P12ValidTriplets) * 3u;
                    g_out[w0_idx + 0u] = kFp4E2m1Table[sp[0] & 0x0Fu];
                    g_out[w0_idx + 1u] = kFp4E2m1Table[sp[1] & 0x0Fu];
                    g_out[w0_idx + 2u] = kFp4E2m1Table[sp[2] & 0x0Fu];
                } else {
                    g_out[w0_idx + 0u] = 0.0f;
                    g_out[w0_idx + 1u] = 0.0f;
                    g_out[w0_idx + 2u] = 0.0f;
                }
            }
            // Decode 2 exact raw 4-bit FP4 leftovers (w30 & w31)
            const uint8_t lv = leftovers[r_slot * 8u + kgl];
            g_out[30u] = kFp4E2m1Table[lv & 0x0Fu];
            g_out[31u] = kFp4E2m1Table[(lv >> 4u) & 0x0Fu];
        }
    }
}

uint64_t pack_w13_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    const uint8_t* spare_320_nibs,
    uint32_t num_threads)
{
    const uint32_t num_nt = kC4W13Nt;
    const uint32_t num_sup = kP3B2W13SuperKt;
    const uint32_t n_bm_words = (num_experts * num_nt + 31u) / 32u;
    std::vector<std::atomic<uint32_t>> nt_bm_atom(n_bm_words);
    for (auto& w : nt_bm_atom) w.store(0u, std::memory_order_relaxed);
    std::vector<std::vector<Tb2RowEscape>> exp_escapes(num_experts);

    parallel_for_experts_tb2(num_experts, num_threads, [&](uint32_t e) {
        auto& esc = exp_escapes[e];
        uint8_t scales[128];
        uint8_t fp4_block[64u * 128u];
        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            bool nt_has = false;
            for (uint32_t sup = 0u; sup < num_sup; ++sup) {
                std::memset(scales, 0, sizeof(scales));
                uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(scales);
                for (uint32_t is_w3 = 0u; is_w3 < 2u; ++is_w3) {
                    const uint8_t* w_src = is_w3 ? w3_fp4 : w1_fp4;
                    const uint8_t* s_src = is_w3 ? s3_u8  : s1_u8;
                    for (uint32_t r32 = 0u; r32 < 32u; ++r32) {
                        const uint32_t row = nt * 32u + r32;
                        const size_t row_off_fp4 = (size_t(e) * kMoeInter + row) * 2560u + size_t(sup) * 128u;
                        const size_t row_off_sc  = (size_t(e) * kMoeInter + row) * 160u + size_t(sup) * 8u;
                        const uint32_t r_slot = is_w3 * 32u + r32;
                        std::memcpy(fp4_block + size_t(r_slot) * 128u, w_src + row_off_fp4, 128u);
                        for (uint32_t kgl = 0u; kgl < 8u; ++kgl) {
                            const uint8_t sc = s_src[row_off_sc + kgl];
                            bool is_esc = false;
                            const uint8_t d = encode_b2_scale_delta(sc, is_esc);
                            write_w13_b2_scale_word(sc_u32, is_w3, r32, kgl >> 2u, kgl & 3u, d);
                            if (is_esc) {
                                nt_has = true;
                                const uint32_t kg = sup * 8u + kgl;
                                const uint32_t rg = (e * 2u + is_w3) * kMoeInter + row;
                                esc.push_back(Tb2RowEscape{rg, uint16_t((uint32_t(sc) << 8u) | (kg & 0xFFu))});
                            }
                        }
                    }
                }
                uint8_t* st = out_tiles +
                    ((size_t(e) * num_nt + nt) * num_sup + sup) * kTb2P12SuperTileBytes;
                pack_p12_60cl_supertile(scales, fp4_block, st, spare_320_nibs);
            }
            if (nt_has) {
                const uint32_t nt_id = e * num_nt + nt;
                nt_bm_atom[nt_id >> 5u].fetch_or(1u << (nt_id & 31u), std::memory_order_relaxed);
            }
        }
    });

    std::vector<uint32_t> nt_bm(n_bm_words, 0u);
    for (uint32_t i = 0u; i < n_bm_words; ++i) {
        nt_bm[i] = nt_bm_atom[i].load(std::memory_order_relaxed);
    }
    uint64_t esc_count = 0u;
    build_tb2_b2_sparse_dir(num_experts, num_nt, num_experts * 2u * kMoeInter, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

uint64_t pack_w2_p12_60cl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    const uint8_t* spare_320_nibs,
    uint32_t num_threads)
{
    const uint32_t num_nt = kC4W2_64Nt;
    const uint32_t num_sup = kP3B2W2SuperKt;
    const uint32_t n_bm_words = (num_experts * num_nt + 31u) / 32u;
    std::vector<std::atomic<uint32_t>> nt_bm_atom(n_bm_words);
    for (auto& w : nt_bm_atom) w.store(0u, std::memory_order_relaxed);
    std::vector<std::vector<Tb2RowEscape>> exp_escapes(num_experts);

    parallel_for_experts_tb2(num_experts, num_threads, [&](uint32_t e) {
        auto& esc = exp_escapes[e];
        uint8_t scales[128];
        uint8_t fp4_block[64u * 128u];
        for (uint32_t nt = 0u; nt < num_nt; ++nt) {
            bool nt_has = false;
            for (uint32_t sup = 0u; sup < num_sup; ++sup) {
                std::memset(scales, 0, sizeof(scales));
                uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(scales);
                for (uint32_t r64 = 0u; r64 < 64u; ++r64) {
                    const uint32_t row = nt * 64u + r64;
                    const size_t row_off_fp4 = (size_t(e) * kDim + row) * 1152u + size_t(sup) * 128u;
                    const size_t row_off_sc  = (size_t(e) * kDim + row) * 72u + size_t(sup) * 8u;
                    std::memcpy(fp4_block + size_t(r64) * 128u, w2_fp4 + row_off_fp4, 128u);
                    for (uint32_t kgl = 0u; kgl < 8u; ++kgl) {
                        const uint8_t sc = s2_u8[row_off_sc + kgl];
                        bool is_esc = false;
                        const uint8_t d = encode_b2_scale_delta(sc, is_esc);
                        write_w2_b2_scale_word(sc_u32, r64, kgl >> 2u, kgl & 3u, d);
                        if (is_esc) {
                            nt_has = true;
                            const uint32_t kg = sup * 8u + kgl;
                            const uint32_t rg = e * kDim + row;
                            esc.push_back(Tb2RowEscape{rg, uint16_t((uint32_t(sc) << 8u) | (kg & 0xFFu))});
                        }
                    }
                }
                uint8_t* st = out_tiles +
                    ((size_t(e) * num_nt + nt) * num_sup + sup) * kTb2P12SuperTileBytes;
                pack_p12_60cl_supertile(scales, fp4_block, st, spare_320_nibs);
            }
            if (nt_has) {
                const uint32_t nt_id = e * num_nt + nt;
                nt_bm_atom[nt_id >> 5u].fetch_or(1u << (nt_id & 31u), std::memory_order_relaxed);
            }
        }
    });

    std::vector<uint32_t> nt_bm(n_bm_words, 0u);
    for (uint32_t i = 0u; i < n_bm_words; ++i) {
        nt_bm[i] = nt_bm_atom[i].load(std::memory_order_relaxed);
    }
    uint64_t esc_count = 0u;
    build_tb2_b2_sparse_dir(num_experts, num_nt, num_experts * kDim, nt_bm, exp_escapes, out_csr_blob, esc_count);
    return esc_count;
}

void unpack_w13_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w1_unscaled,
    float* out_w3_unscaled,
    const uint8_t* spare_320_nibs)
{
    std::vector<float> tmp(64u * 256u, 0.0f);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        for (uint32_t nt = 0u; nt < kC4W13Nt; ++nt) {
            for (uint32_t sup = 0u; sup < kP3B2W13SuperKt; ++sup) {
                const uint8_t* st = in_tiles +
                    ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kTb2P12SuperTileBytes;
                unpack_p12_60cl_supertile_unscaled(st, tmp.data(), spare_320_nibs);
                for (uint32_t is_w3 = 0u; is_w3 < 2u; ++is_w3) {
                    float* dst_mat = is_w3 ? out_w3_unscaled : out_w1_unscaled;
                    for (uint32_t r32 = 0u; r32 < 32u; ++r32) {
                        const uint32_t row = nt * 32u + r32;
                        const uint32_t r_slot = is_w3 * 32u + r32;
                        float* dst = dst_mat + (size_t(e) * kMoeInter + row) * kDim + size_t(sup) * 256u;
                        std::memcpy(dst, tmp.data() + size_t(r_slot) * 256u, 256u * sizeof(float));
                    }
                }
            }
        }
    }
}

void unpack_w2_p12_60cl_unscaled(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    float* out_w2_unscaled,
    const uint8_t* spare_320_nibs)
{
    std::vector<float> tmp(64u * 256u, 0.0f);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        for (uint32_t nt = 0u; nt < kC4W2_64Nt; ++nt) {
            for (uint32_t sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
                const uint8_t* st = in_tiles +
                    ((size_t(e) * kC4W2_64Nt + nt) * kP3B2W2SuperKt + sup) * kTb2P12SuperTileBytes;
                unpack_p12_60cl_supertile_unscaled(st, tmp.data(), spare_320_nibs);
                for (uint32_t r64 = 0u; r64 < 64u; ++r64) {
                    const uint32_t row = nt * 64u + r64;
                    float* dst = out_w2_unscaled + (size_t(e) * kDim + row) * kMoeInter + size_t(sup) * 256u;
                    std::memcpy(dst, tmp.data() + size_t(r64) * 256u, 256u * sizeof(float));
                }
            }
        }
    }
}

} // namespace omlx::v41::moe
