// SPDX-License-Identifier: MIT
// Track B (TB-3) Strictly Opt-In Engram Codecs Implementation (C++20, -Wall -Wextra -Werror).

#include "tb3_engram_codecs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>

namespace omlx::v41::codecs {

namespace {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16u);
}

static inline std::array<float, 32> make_fp6_e2m3_pos_table(bool nonzero_floor) {
    std::array<float, 32> pos{};
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t e = (i >> 3u) & 3u;
        const uint32_t m = i & 7u;
        if (e == 0u) {
            pos[i] = (m == 0u && nonzero_floor) ? kTb3Fp6NzFloor : (float(m) * 0.125f);
        } else {
            pos[i] = std::ldexp(1.0f + float(m) * 0.125f, int(e) - 1);
        }
    }
    return pos;
}

static inline float decode_fp6_code_f32(uint32_t c6, bool nonzero_floor) {
    const uint32_t neg = (c6 >> 5u) & 1u;
    const uint32_t e = (c6 >> 3u) & 3u;
    const uint32_t m = c6 & 7u;
    float v = 0.0f;
    if (e == 0u) {
        v = (m == 0u && nonzero_floor) ? kTb3Fp6NzFloor : (float(m) * 0.125f);
    } else {
        const uint32_t u = ((e + 126u) << 23u) | (m << 20u);
        std::memcpy(&v, &u, sizeof(v));
    }
    return neg ? -v : v;
}

static inline uint32_t quantize_fp6_code(float val, const std::array<float, 32>& pos, float inv_sc) {
    const uint32_t sign_bit = std::signbit(val) ? 0x20u : 0x00u;
    const float mag = std::fabs(val) * inv_sc;
    uint32_t best = 0u;
    if (mag >= pos[31]) {
        best = 31u;
    } else {
        uint32_t lo = 0u;
        uint32_t hi = 31u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (pos[mid] < mag) {
                lo = mid + 1u;
            } else {
                hi = mid;
            }
        }
        best = lo;
        if (lo > 0u && (mag - pos[lo - 1u]) <= (pos[lo] - mag)) {
            best = lo - 1u;
        }
    }
    return sign_bit | best;
}

// Pack 16 x 6-bit codes into 3 x uint32_t (96 bits), matching p7_head_embed_engram.metal.
static inline void pack_16x6b(const uint32_t c[16], uint32_t out3[3]) {
    out3[0] = (c[0] << 0u) | (c[1] << 6u) | (c[2] << 12u) | (c[3] << 18u)
            | (c[4] << 24u) | ((c[5] & 0x3u) << 30u);
    out3[1] = ((c[5] >> 2u) & 0xFu) | (c[6] << 4u) | (c[7] << 10u) | (c[8] << 16u)
            | (c[9] << 22u) | ((c[10] & 0xFu) << 28u);
    out3[2] = ((c[10] >> 4u) & 0x3u) | (c[11] << 2u) | (c[12] << 8u) | (c[13] << 14u)
            | (c[14] << 20u) | (c[15] << 26u);
}

static inline void unpack_16x6b(const uint32_t in3[3], uint32_t c[16]) {
    const uint32_t w0 = in3[0];
    const uint32_t w1 = in3[1];
    const uint32_t w2 = in3[2];
    c[0]  = (w0 >> 0u) & 0x3Fu;
    c[1]  = (w0 >> 6u) & 0x3Fu;
    c[2]  = (w0 >> 12u) & 0x3Fu;
    c[3]  = (w0 >> 18u) & 0x3Fu;
    c[4]  = (w0 >> 24u) & 0x3Fu;
    c[5]  = ((w0 >> 30u) | ((w1 & 0xFu) << 2u)) & 0x3Fu;
    c[6]  = (w1 >> 4u) & 0x3Fu;
    c[7]  = (w1 >> 10u) & 0x3Fu;
    c[8]  = (w1 >> 16u) & 0x3Fu;
    c[9]  = (w1 >> 22u) & 0x3Fu;
    c[10] = ((w1 >> 28u) | ((w2 & 0x3u) << 4u)) & 0x3Fu;
    c[11] = (w2 >> 2u) & 0x3Fu;
    c[12] = (w2 >> 8u) & 0x3Fu;
    c[13] = (w2 >> 14u) & 0x3Fu;
    c[14] = (w2 >> 20u) & 0x3Fu;
    c[15] = (w2 >> 26u) & 0x3Fu;
}

// Pack 32 x 5-bit codes into 5 x uint32_t (160 bits).
static inline void pack_32x5b(const uint32_t c[32], uint32_t out5[5]) {
    out5[0] = 0u;
    out5[1] = 0u;
    out5[2] = 0u;
    out5[3] = 0u;
    out5[4] = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t bit_pos = i * 5u;
        const uint32_t word_idx = bit_pos >> 5u;
        const uint32_t bit_off = bit_pos & 31u;
        const uint32_t v = c[i] & 0x1Fu;
        out5[word_idx] |= (v << bit_off);
        if (bit_off > 27u) {
            out5[word_idx + 1u] |= (v >> (32u - bit_off));
        }
    }
}

static inline void unpack_32x5b(const uint32_t in5[5], uint32_t c[32]) {
    for (uint32_t i = 0u; i < 32u; ++i) {
        const uint32_t bit_pos = i * 5u;
        const uint32_t word_idx = bit_pos >> 5u;
        const uint32_t bit_off = bit_pos & 31u;
        uint32_t v = (in5[word_idx] >> bit_off);
        if (bit_off > 27u) {
            v |= (in5[word_idx + 1u] << (32u - bit_off));
        }
        c[i] = v & 0x1Fu;
    }
}

static inline void decode_oracle_row_f32(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t row_id,
    float out_f32[256])
{
    const uint8_t* wr = w_fp8 + size_t(row_id) * 256u;
    const uint8_t* sr = s8_ue8m0 + size_t(row_id) * 8u;
    for (uint32_t i = 0u; i < 256u; ++i) {
        const uint16_t bf = fp8_e4m3_scaled_to_bf16_bits(wr[i], sr[i >> 5u]);
        out_f32[i] = bf16_to_f32(bf);
    }
}

static void train_pq_stage(
    const std::vector<float>& data,
    uint32_t num_rows,
    uint32_t n_sub,
    uint32_t kmeans_iters,
    std::vector<uint16_t>& out_cb_bf16,
    std::vector<uint8_t>& out_codes_stage,
    std::vector<float>* out_residual)
{
    const uint32_t d_sub = kTb3EngramRowDim / n_sub;
    const uint32_t k_cent = std::min<uint32_t>(kTb3PqCentroids, std::max<uint32_t>(1u, num_rows));
    out_cb_bf16.assign(size_t(n_sub) * kTb3PqCentroids * d_sub, 0u);
    out_codes_stage.assign(size_t(num_rows) * n_sub, 0u);
    if (out_residual) {
        out_residual->assign(data.begin(), data.end());
    }
    if (num_rows == 0u) {
        return;
    }

    std::vector<float> cent(size_t(k_cent) * d_sub, 0.0f);
    std::vector<float> sums(size_t(k_cent) * d_sub, 0.0f);
    std::vector<uint32_t> counts(k_cent, 0u);

    for (uint32_t s = 0u; s < n_sub; ++s) {
        const uint32_t col0 = s * d_sub;
        // Deterministic strided seeding across rows so every test run is 100% reproducible.
        for (uint32_t k = 0u; k < k_cent; ++k) {
            const uint32_t src_row = static_cast<uint32_t>((uint64_t(k) * uint64_t(num_rows)) / uint64_t(k_cent));
            const float* src = data.data() + size_t(src_row) * kTb3EngramRowDim + col0;
            std::memcpy(cent.data() + size_t(k) * d_sub, src, size_t(d_sub) * sizeof(float));
        }

        const uint32_t iters = std::max<uint32_t>(1u, kmeans_iters);
        for (uint32_t it = 0u; it < iters; ++it) {
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0u);
            for (uint32_t r = 0u; r < num_rows; ++r) {
                const float* x = data.data() + size_t(r) * kTb3EngramRowDim + col0;
                uint32_t best_k = 0u;
                float best_d = std::numeric_limits<float>::infinity();
                for (uint32_t k = 0u; k < k_cent; ++k) {
                    const float* c = cent.data() + size_t(k) * d_sub;
                    float dist = 0.0f;
                    for (uint32_t d = 0u; d < d_sub; ++d) {
                        const float diff = x[d] - c[d];
                        dist += diff * diff;
                    }
                    if (dist < best_d) {
                        best_d = dist;
                        best_k = k;
                    }
                }
                counts[best_k]++;
                float* dst_sum = sums.data() + size_t(best_k) * d_sub;
                for (uint32_t d = 0u; d < d_sub; ++d) {
                    dst_sum[d] += x[d];
                }
            }
            for (uint32_t k = 0u; k < k_cent; ++k) {
                if (counts[k] > 0u) {
                    const float inv_n = 1.0f / float(counts[k]);
                    float* c = cent.data() + size_t(k) * d_sub;
                    const float* sm = sums.data() + size_t(k) * d_sub;
                    for (uint32_t d = 0u; d < d_sub; ++d) {
                        c[d] = sm[d] * inv_n;
                    }
                }
            }
        }

        // Quantize centroids to BF16 once, then re-assign against exact BF16 centroids for exact parity!
        uint16_t* cb_sub = out_cb_bf16.data() + size_t(s) * kTb3PqCentroids * d_sub;
        for (uint32_t k = 0u; k < k_cent; ++k) {
            float* c = cent.data() + size_t(k) * d_sub;
            uint16_t* cb_k = cb_sub + size_t(k) * d_sub;
            for (uint32_t d = 0u; d < d_sub; ++d) {
                const uint16_t bf = f32_to_bf16(c[d]);
                cb_k[d] = bf;
                c[d] = bf16_to_f32(bf);
            }
        }
        // Duplicate active centroids into unused slots when num_rows < 256 (avoids dead 0.0 centroids).
        for (uint32_t k = k_cent; k < kTb3PqCentroids; ++k) {
            std::memcpy(
                cb_sub + size_t(k) * d_sub,
                cb_sub + size_t(k % k_cent) * d_sub,
                size_t(d_sub) * sizeof(uint16_t));
        }
        for (uint32_t r = 0u; r < num_rows; ++r) {
            const float* x = data.data() + size_t(r) * kTb3EngramRowDim + col0;
            uint32_t best_k = 0u;
            float best_d = std::numeric_limits<float>::infinity();
            for (uint32_t k = 0u; k < k_cent; ++k) {
                const float* c = cent.data() + size_t(k) * d_sub;
                float dist = 0.0f;
                for (uint32_t d = 0u; d < d_sub; ++d) {
                    const float diff = x[d] - c[d];
                    dist += diff * diff;
                }
                if (dist < best_d) {
                    best_d = dist;
                    best_k = k;
                }
            }
            out_codes_stage[size_t(r) * n_sub + s] = static_cast<uint8_t>(best_k);
            if (out_residual) {
                float* res = out_residual->data() + size_t(r) * kTb3EngramRowDim + col0;
                const float* c = cent.data() + size_t(best_k) * d_sub;
                for (uint32_t d = 0u; d < d_sub; ++d) {
                    res[d] -= c[d];
                }
            }
        }
    }
}

} // namespace

Tb3Fp6EngramPacked pack_tb3_engram_fp6_e2m3_nz(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows)
{
    Tb3Fp6EngramPacked out;
    out.num_rows = num_rows;
    out.codec_mode = kTb3EngramCodecFp6E2m3Nz;
    out.scale_base_exp = kTb3Fp6ScaleBaseExp;
    out.fp6_pk.assign(size_t(num_rows) * kTb3Fp6RowU32s, 0u);
    out.row_sc2.assign((size_t(num_rows) + 3u) / 4u, 0u);
    if (num_rows > 0u) {
        pack_tb3_engram_fp6_chunk(
            w_fp8, s8_ue8m0, num_rows, true, kTb3Fp6ScaleBaseExp,
            out.fp6_pk.data(), out.row_sc2.data(), 1u);
    }
    return out;
}

void unpack_tb3_engram_fp6_e2m3_nz_row(
    const Tb3Fp6EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    if (row_id >= packed.num_rows) {
        std::memset(out_bf16, 0, 256u * sizeof(uint16_t));
        return;
    }
    const uint32_t sc_idx = (uint32_t(packed.row_sc2[row_id >> 2u]) >> ((row_id & 3u) * 2u)) & 3u;
    const uint32_t sc_u32 = (packed.scale_base_exp + sc_idx) << 23u;
    float fsc = 0.0f;
    std::memcpy(&fsc, &sc_u32, sizeof(fsc));

    const uint32_t* src = packed.fp6_pk.data() + size_t(row_id) * kTb3Fp6RowU32s;
    uint32_t c[16];
    for (uint32_t blk = 0u; blk < 16u; ++blk) {
        unpack_16x6b(src + blk * 3u, c);
        for (uint32_t k = 0u; k < 16u; ++k) {
            out_bf16[blk * 16u + k] = f32_to_bf16(decode_fp6_code_f32(c[k], true) * fsc);
        }
    }
}

Tb3Fp6EngramPacked pack_tb3_engram_fp6_sc127(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows)
{
    Tb3Fp6EngramPacked out;
    out.num_rows = num_rows;
    out.codec_mode = kTb3EngramCodecFp6Sc127;
    out.scale_base_exp = 127u;
    out.fp6_pk.assign(size_t(num_rows) * kTb3Fp6RowU32s, 0u);
    if (num_rows > 0u) {
        pack_tb3_engram_fp6_chunk(
            w_fp8, s8_ue8m0, num_rows, false, 127u,
            out.fp6_pk.data(), nullptr, 1u);
    }
    return out;
}

void unpack_tb3_engram_fp6_sc127_row(
    const Tb3Fp6EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    if (row_id >= packed.num_rows) {
        std::memset(out_bf16, 0, 256u * sizeof(uint16_t));
        return;
    }
    const uint32_t* src = packed.fp6_pk.data() + size_t(row_id) * kTb3Fp6RowU32s;
    uint32_t c[16];
    for (uint32_t blk = 0u; blk < 16u; ++blk) {
        unpack_16x6b(src + blk * 3u, c);
        for (uint32_t k = 0u; k < 16u; ++k) {
            out_bf16[blk * 16u + k] = f32_to_bf16(decode_fp6_code_f32(c[k], false));
        }
    }
}

Tb3EngramL1L14HybridPacked pack_tb3_engram_l1_lossless_l14_fp6_nz(
    const uint8_t* l1_w_fp8,
    const uint8_t* l1_s8_ue8m0,
    uint32_t l1_rows,
    const uint8_t* l14_w_fp8,
    const uint8_t* l14_s8_ue8m0,
    uint32_t l14_rows)
{
    Tb3EngramL1L14HybridPacked out;
    out.l1_lossless = pack_ecf_engram_rows(
        l1_w_fp8, l1_s8_ue8m0, l1_rows, kEngramEcf4BitPackRam, 119u, 120u, 1u);
    out.l14_fp6_nz = pack_tb3_engram_fp6_e2m3_nz(l14_w_fp8, l14_s8_ue8m0, l14_rows);
    return out;
}

void unpack_tb3_engram_hybrid_row(
    const Tb3EngramL1L14HybridPacked& packed,
    uint32_t table_idx,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    if (table_idx == 0u) {
        unpack_ecf_engram_row_bf16(packed.l1_lossless, row_id, out_bf16);
    } else {
        unpack_tb3_engram_fp6_e2m3_nz_row(packed.l14_fp6_nz, row_id, out_bf16);
    }
}

Tb3Q5G256EngramPacked pack_tb3_engram_q5_g256(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows)
{
    Tb3Q5G256EngramPacked out;
    out.num_rows = num_rows;
    out.q5_pk.assign(size_t(num_rows) * kTb3Q5G256CodeU32s, 0u);
    out.sb_bf16.assign(size_t(num_rows) * 2u, 0u);
    if (num_rows > 0u) {
        pack_tb3_engram_q5_g256_chunk(
            w_fp8, s8_ue8m0, num_rows, out.q5_pk.data(), out.sb_bf16.data(), 1u);
    }
    return out;
}

void unpack_tb3_engram_q5_g256_row(
    const Tb3Q5G256EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    if (row_id >= packed.num_rows) {
        std::memset(out_bf16, 0, 256u * sizeof(uint16_t));
        return;
    }
    const float scale = bf16_to_f32(packed.sb_bf16[size_t(row_id) * 2u + 0u]);
    const float bias  = bf16_to_f32(packed.sb_bf16[size_t(row_id) * 2u + 1u]);
    const uint32_t* src = packed.q5_pk.data() + size_t(row_id) * kTb3Q5G256CodeU32s;
    uint32_t c32[32];
    for (uint32_t blk = 0u; blk < 8u; ++blk) {
        unpack_32x5b(src + blk * 5u, c32);
        for (uint32_t k = 0u; k < 32u; ++k) {
            out_bf16[blk * 32u + k] = f32_to_bf16(std::fma(float(c32[k]), scale, bias));
        }
    }
}

Tb3Q4G64EngramPacked pack_tb3_engram_q4_g64(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows)
{
    Tb3Q4G64EngramPacked out;
    out.num_rows = num_rows;
    out.q4_pk.assign(size_t(num_rows) * kTb3Q4G64CodeU32s, 0u);
    out.sb_bf16.assign(size_t(num_rows) * kTb3Q4G64GroupsPerRow * 2u, 0u);
    if (num_rows > 0u) {
        pack_tb3_engram_q4_g64_chunk(
            w_fp8, s8_ue8m0, num_rows, out.q4_pk.data(), out.sb_bf16.data(), 1u);
    }
    return out;
}

void unpack_tb3_engram_q4_g64_row(
    const Tb3Q4G64EngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    if (row_id >= packed.num_rows) {
        std::memset(out_bf16, 0, 256u * sizeof(uint16_t));
        return;
    }
    const uint32_t* src = packed.q4_pk.data() + size_t(row_id) * kTb3Q4G64CodeU32s;
    const uint16_t* sb_src = packed.sb_bf16.data() + size_t(row_id) * (kTb3Q4G64GroupsPerRow * 2u);
    for (uint32_t g = 0u; g < kTb3Q4G64GroupsPerRow; ++g) {
        const float scale = bf16_to_f32(sb_src[g * 2u + 0u]);
        const float bias  = bf16_to_f32(sb_src[g * 2u + 1u]);
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t word = src[g * 8u + w];
            for (uint32_t nib = 0u; nib < 8u; ++nib) {
                const uint32_t q = (word >> (nib * 4u)) & 0xFu;
                out_bf16[g * 64u + w * 8u + nib] = f32_to_bf16(std::fma(float(q), scale, bias));
            }
        }
    }
}

Tb3M5engPqEngramPacked pack_tb3_engram_m5eng_pq(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint32_t code_bytes,
    uint32_t kmeans_iters)
{
    if (code_bytes != 8u && code_bytes != 16u && code_bytes != 24u) {
        throw std::invalid_argument("m5eng_pq code_bytes must be 8, 16, or 24");
    }
    Tb3M5engPqEngramPacked out;
    out.num_rows = num_rows;
    out.code_bytes = code_bytes;
    out.stage0_nsub = (code_bytes == 8u) ? 8u : 16u;
    out.stage1_nsub = (code_bytes == 24u) ? 8u : 0u;
    out.codes.assign(size_t(num_rows) * code_bytes, 0u);

    std::vector<float> rows(size_t(num_rows) * kTb3EngramRowDim, 0.0f);
    for (uint32_t r = 0u; r < num_rows; ++r) {
        decode_oracle_row_f32(w_fp8, s8_ue8m0, r, rows.data() + size_t(r) * kTb3EngramRowDim);
    }

    std::vector<uint8_t> codes0;
    std::vector<float> residual;
    train_pq_stage(
        rows,
        num_rows,
        out.stage0_nsub,
        kmeans_iters,
        out.cb0_bf16,
        codes0,
        (out.stage1_nsub > 0u) ? &residual : nullptr);

    if (out.stage1_nsub == 0u) {
        out.codes = std::move(codes0);
        return out;
    }

    std::vector<uint8_t> codes1;
    train_pq_stage(
        residual,
        num_rows,
        out.stage1_nsub,
        kmeans_iters,
        out.cb1_bf16,
        codes1,
        nullptr);

    for (uint32_t r = 0u; r < num_rows; ++r) {
        uint8_t* dst = out.codes.data() + size_t(r) * code_bytes;
        std::memcpy(dst, codes0.data() + size_t(r) * out.stage0_nsub, out.stage0_nsub);
        std::memcpy(dst + out.stage0_nsub, codes1.data() + size_t(r) * out.stage1_nsub, out.stage1_nsub);
    }
    return out;
}

void unpack_tb3_engram_m5eng_pq_row(
    const Tb3M5engPqEngramPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256])
{
    if (row_id >= packed.num_rows || packed.stage0_nsub == 0u) {
        std::memset(out_bf16, 0, 256u * sizeof(uint16_t));
        return;
    }
    const uint8_t* cr = packed.codes.data() + size_t(row_id) * packed.code_bytes;
    const uint32_t d0 = kTb3EngramRowDim / packed.stage0_nsub;
    float acc[256];
    for (uint32_t s = 0u; s < packed.stage0_nsub; ++s) {
        const uint32_t cid = uint32_t(cr[s]);
        const uint16_t* cent = packed.cb0_bf16.data() + (size_t(s) * kTb3PqCentroids + cid) * d0;
        for (uint32_t d = 0u; d < d0; ++d) {
            acc[s * d0 + d] = bf16_to_f32(cent[d]);
        }
    }
    if (packed.stage1_nsub > 0u) {
        const uint32_t d1 = kTb3EngramRowDim / packed.stage1_nsub;
        for (uint32_t s = 0u; s < packed.stage1_nsub; ++s) {
            const uint32_t cid = uint32_t(cr[packed.stage0_nsub + s]);
            const uint16_t* cent = packed.cb1_bf16.data() + (size_t(s) * kTb3PqCentroids + cid) * d1;
            for (uint32_t d = 0u; d < d1; ++d) {
                acc[s * d1 + d] += bf16_to_f32(cent[d]);
            }
        }
    }
    for (uint32_t i = 0u; i < 256u; ++i) {
        out_bf16[i] = f32_to_bf16(acc[i]);
    }
}

Tb3EngramQualityMetrics evaluate_tb3_engram_quality(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const uint16_t* decoded_bf16,
    uint32_t num_rows,
    uint64_t packed_bytes)
{
    Tb3EngramQualityMetrics m;
    m.packed_bytes = packed_bytes;
    double sig_pow = 0.0;
    double err_pow = 0.0;
    float oracle_row[256];

    for (uint32_t r = 0u; r < num_rows; ++r) {
        decode_oracle_row_f32(w_fp8, s8_ue8m0, r, oracle_row);
        const uint16_t* dec_row = decoded_bf16 + size_t(r) * 256u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const double ref = double(oracle_row[i]);
            const double got = double(bf16_to_f32(dec_row[i]));
            if (ref != 0.0) {
                m.nonzero_input_count++;
                if (got == 0.0) {
                    m.exact_zero_underflow_count++;
                }
            }
            const double diff = got - ref;
            sig_pow += ref * ref;
            err_pow += diff * diff;
            m.max_abs_err = std::max(m.max_abs_err, std::fabs(diff));
        }
    }
    if (err_pow == 0.0) {
        m.sqnr_db = 999.0;
    } else if (sig_pow > 0.0) {
        m.sqnr_db = 10.0 * std::log10(sig_pow / err_pow);
    }
    return m;
}

uint64_t tb3_engram_full_model_bytes(uint32_t codec_mode, uint32_t pq_code_bytes) {
    constexpr uint64_t kL1 = uint64_t(kEngramL1Rows);
    constexpr uint64_t kL14 = uint64_t(kEngramL14Rows);
    constexpr uint64_t kTot = kL1 + kL14;
    switch (codec_mode) {
        case kTb3EngramCodecNone:
            // Track A trimmed ECF4 baseline (~221.095 B/row -> 158.144 GiB).
            return 169805725216ULL;
        case kTb3EngramCodecFp6E2m3Nz: {
            // 192 B/row fp6_pk + ceil(rows/4) row_sc2 per table (137.513 GiB exact!).
            const uint64_t sc_l1 = (kL1 + 3ULL) / 4ULL;
            const uint64_t sc_l14 = (kL14 + 3ULL) / 4ULL;
            return kTot * uint64_t(kTb3Fp6RowBytes) + sc_l1 + sc_l14;
        }
        case kTb3EngramCodecL1LosslessL14Fp6Nz: {
            // Accounting figure: L1 theoretical lossless tANS12_2s (76.433 GiB = 82,069,365,760 B)
            // + L14 FP6_E2M3_nz (68.757 GiB) = 145.190 GiB. Runtime currently promotes L1 via
            // ram_engram_ecf4 (~221.19 B/row -> ~79.1 GiB); both fit safely in 7 sets (<= 23 GiB/set).
            const uint64_t l1_tans_2s_bytes = 82069365760ULL;
            const uint64_t l14_fp6_bytes = kL14 * uint64_t(kTb3Fp6RowBytes) + (kL14 + 3ULL) / 4ULL;
            return l1_tans_2s_bytes + l14_fp6_bytes;
        }
        case kTb3EngramCodecFp6Sc127:
            return kTot * uint64_t(kTb3Fp6RowBytes);
        case kTb3EngramCodecQ5G256:
            return kTot * uint64_t(kTb3Q5G256RowBytes);
        case kTb3EngramCodecQ4G64:
            return kTot * uint64_t(kTb3Q4G64RowBytes);
        case kTb3EngramCodecM5engPq: {
            // 128 KiB (8/16 B/r) or 256 KiB (24 B/r RVQ) codebook per table * 2 tables (L1 + L14)
            const uint64_t cb_bytes = (pq_code_bytes == 24u) ? (256ULL * 1024ULL * 2ULL) : (128ULL * 1024ULL * 2ULL);
            return kTot * uint64_t(pq_code_bytes) + cb_bytes;
        }
        default:
            return 0ULL;
    }
}

namespace {

static inline uint32_t resolve_tb3_threads(uint32_t requested, uint32_t work_items) {
    if (work_items <= 1u) return 1u;
    const unsigned hw = std::min<uint32_t>(std::thread::hardware_concurrency(), 16u);
    uint32_t t = (requested == 0u) ? ((hw > 0u) ? hw : 8u) : std::min<uint32_t>(requested, 16u);
    return std::max<uint32_t>(1u, std::min<uint32_t>(t, work_items));
}

static void parallel_for_rows_aligned4(
    uint32_t num_rows,
    uint32_t num_threads,
    const std::function<void(uint32_t, uint32_t)>& fn) {
    if (num_rows == 0u) return;
    const uint32_t groups = (num_rows + 3u) / 4u;
    const uint32_t nt = resolve_tb3_threads(num_threads, groups);
    if (nt <= 1u) {
        fn(0u, num_rows);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nt);
    const uint32_t per_thr_groups = (groups + nt - 1u) / nt;
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint32_t r0 = std::min<uint32_t>(num_rows, t * per_thr_groups * 4u);
        const uint32_t r1 = std::min<uint32_t>(num_rows, (t + 1u) * per_thr_groups * 4u);
        if (r0 >= r1) break;
        pool.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    for (auto& th : pool) th.join();
}

} // namespace

uint32_t tb3_engram_num_slabs_for_codec(uint32_t codec_mode) {
    switch (codec_mode) {
        case kTb3EngramCodecFp6E2m3Nz:
        case kTb3EngramCodecFp6Sc127:
        case kTb3EngramCodecQ5G256:
            return 6u;
        case kTb3EngramCodecQ4G64:
            return 5u;
        case kTb3EngramCodecM5engPq:
            return 1u;
        case kTb3EngramCodecL1LosslessL14Fp6Nz:
        case kTb3EngramCodecNone:
        default:
            return 7u;
    }
}

void compute_tb3_engram_slab_bounds(
    uint32_t num_rows,
    uint32_t num_slabs,
    std::vector<uint32_t>& out_bounds)
{
    const uint32_t ns = std::max<uint32_t>(1u, std::min<uint32_t>(num_slabs, kTb3MaxEngramSlabs));
    out_bounds.assign(size_t(ns) + 1u, 0u);
    out_bounds[ns] = num_rows;
    if (ns <= 1u || num_rows == 0u) return;
    const uint64_t total_sb = (uint64_t(num_rows) + 63ULL) / 64ULL;
    for (uint32_t s = 1u; s < ns; ++s) {
        const uint64_t sb = (total_sb * uint64_t(s)) / uint64_t(ns);
        const uint32_t r = static_cast<uint32_t>(std::min<uint64_t>(sb * 64ULL, uint64_t(num_rows)));
        out_bounds[s] = std::max<uint32_t>(out_bounds[s - 1u], r);
    }
}

void pack_tb3_engram_fp6_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    bool nonzero_floor,
    uint32_t scale_base_exp,
    uint32_t* out_fp6_pk,
    uint8_t* out_row_sc2_or_null,
    uint32_t num_threads)
{
    const auto pos = make_fp6_e2m3_pos_table(nonzero_floor);
    parallel_for_rows_aligned4(chunk_rows, num_threads, [&](uint32_t r0, uint32_t r1) {
        float row_f[256];
        uint32_t codes[16];
        for (uint32_t r = r0; r < r1; ++r) {
            decode_oracle_row_f32(w_fp8, s8_ue8m0, r, row_f);
            float inv_sc = 1.0f;
            if (out_row_sc2_or_null != nullptr) {
                float amax = 0.0f;
                for (uint32_t i = 0u; i < 256u; ++i) {
                    amax = std::max(amax, std::fabs(row_f[i]));
                }
                uint32_t sc_idx = 3u;
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const float max_repr = pos[31] * std::ldexp(1.0f, int(scale_base_exp + s) - 127);
                    if (max_repr >= amax) {
                        sc_idx = s;
                        break;
                    }
                }
                if ((r & 3u) == 0u) out_row_sc2_or_null[r >> 2u] = 0u;
                out_row_sc2_or_null[r >> 2u] |= static_cast<uint8_t>((sc_idx & 3u) << ((r & 3u) * 2u));
                inv_sc = std::ldexp(1.0f, 127 - int(scale_base_exp + sc_idx));
            }
            uint32_t* dst = out_fp6_pk + size_t(r) * kTb3Fp6RowU32s;
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                for (uint32_t k = 0u; k < 16u; ++k) {
                    codes[k] = quantize_fp6_code(row_f[blk * 16u + k], pos, inv_sc);
                }
                pack_16x6b(codes, dst + blk * 3u);
            }
        }
    });
}

void pack_tb3_engram_q5_g256_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    uint32_t* out_q5_pk,
    uint16_t* out_sb_bf16,
    uint32_t num_threads)
{
    parallel_for_rows_aligned4(chunk_rows, num_threads, [&](uint32_t r0, uint32_t r1) {
        float row_f[256];
        uint32_t c32[32];
        for (uint32_t r = r0; r < r1; ++r) {
            decode_oracle_row_f32(w_fp8, s8_ue8m0, r, row_f);
            float vmin = row_f[0], vmax = row_f[0];
            for (uint32_t i = 1u; i < 256u; ++i) {
                vmin = std::min(vmin, row_f[i]);
                vmax = std::max(vmax, row_f[i]);
            }
            const uint16_t bias_bf = f32_to_bf16(vmin);
            const float bias = bf16_to_f32(bias_bf);
            const float span = std::max(0.0f, vmax - bias);
            const uint16_t scale_bf = f32_to_bf16(span / 31.0f);
            const float scale = bf16_to_f32(scale_bf);
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            out_sb_bf16[size_t(r) * 2u + 0u] = scale_bf;
            out_sb_bf16[size_t(r) * 2u + 1u] = bias_bf;
            uint32_t* dst = out_q5_pk + size_t(r) * kTb3Q5G256CodeU32s;
            for (uint32_t blk = 0u; blk < 8u; ++blk) {
                for (uint32_t k = 0u; k < 32u; ++k) {
                    const float q_raw = (row_f[blk * 32u + k] - bias) * inv_scale;
                    const float qf = std::isfinite(q_raw) ? std::nearbyint(q_raw) : 0.0f;
                    c32[k] = static_cast<uint32_t>(std::clamp(qf, 0.0f, 31.0f));
                }
                pack_32x5b(c32, dst + blk * 5u);
            }
        }
    });
}

void pack_tb3_engram_q4_g64_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    uint32_t* out_q4_pk,
    uint16_t* out_sb_bf16,
    uint32_t num_threads)
{
    parallel_for_rows_aligned4(chunk_rows, num_threads, [&](uint32_t r0, uint32_t r1) {
        float row_f[256];
        for (uint32_t r = r0; r < r1; ++r) {
            decode_oracle_row_f32(w_fp8, s8_ue8m0, r, row_f);
            uint32_t* dst = out_q4_pk + size_t(r) * kTb3Q4G64CodeU32s;
            uint16_t* sb_dst = out_sb_bf16 + size_t(r) * (kTb3Q4G64GroupsPerRow * 2u);
            for (uint32_t g = 0u; g < kTb3Q4G64GroupsPerRow; ++g) {
                const float* grp = row_f + g * 64u;
                float vmin = grp[0], vmax = grp[0];
                for (uint32_t i = 1u; i < 64u; ++i) {
                    vmin = std::min(vmin, grp[i]);
                    vmax = std::max(vmax, grp[i]);
                }
                const uint16_t bias_bf = f32_to_bf16(vmin);
                const float bias = bf16_to_f32(bias_bf);
                const float span = std::max(0.0f, vmax - bias);
                const uint16_t scale_bf = f32_to_bf16(span / 15.0f);
                const float scale = bf16_to_f32(scale_bf);
                const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                sb_dst[g * 2u + 0u] = scale_bf;
                sb_dst[g * 2u + 1u] = bias_bf;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    uint32_t packed_w = 0u;
                    for (uint32_t nib = 0u; nib < 8u; ++nib) {
                        const float q_raw = (grp[w * 8u + nib] - bias) * inv_scale;
                        const float qf = std::isfinite(q_raw) ? std::nearbyint(q_raw) : 0.0f;
                        const uint32_t qi = static_cast<uint32_t>(std::clamp(qf, 0.0f, 15.0f));
                        packed_w |= (qi << (nib * 4u));
                    }
                    dst[g * 8u + w] = packed_w;
                }
            }
        }
    });
}

void fit_tb3_engram_m5eng_pq_codebooks(
    const uint8_t* sample_w_fp8,
    const uint8_t* sample_s8_ue8m0,
    uint32_t sample_rows,
    uint32_t code_bytes,
    uint32_t kmeans_iters,
    std::vector<uint16_t>& out_cb0_bf16,
    std::vector<uint16_t>& out_cb1_bf16)
{
    if (code_bytes != 8u && code_bytes != 16u && code_bytes != 24u) {
        throw std::invalid_argument("m5eng_pq code_bytes must be 8, 16, or 24");
    }
    const uint32_t s0 = (code_bytes == 8u) ? 8u : 16u;
    const uint32_t s1 = (code_bytes == 24u) ? 8u : 0u;
    std::vector<float> rows(size_t(sample_rows) * kTb3EngramRowDim, 0.0f);
    for (uint32_t r = 0u; r < sample_rows; ++r) {
        decode_oracle_row_f32(sample_w_fp8, sample_s8_ue8m0, r, rows.data() + size_t(r) * kTb3EngramRowDim);
    }
    std::vector<uint8_t> codes0;
    std::vector<float> residual;
    train_pq_stage(rows, sample_rows, s0, kmeans_iters, out_cb0_bf16, codes0, (s1 > 0u) ? &residual : nullptr);
    if (s1 > 0u) {
        std::vector<uint8_t> codes1;
        train_pq_stage(residual, sample_rows, s1, kmeans_iters, out_cb1_bf16, codes1, nullptr);
    } else {
        out_cb1_bf16.clear();
    }
}

void encode_tb3_engram_m5eng_pq_chunk(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t chunk_rows,
    uint32_t code_bytes,
    const uint16_t* cb0_bf16,
    const uint16_t* cb1_bf16_or_null,
    uint8_t* out_codes,
    uint32_t num_threads)
{
    if (code_bytes != 8u && code_bytes != 16u && code_bytes != 24u) {
        throw std::invalid_argument("m5eng_pq code_bytes must be 8, 16, or 24");
    }
    const uint32_t s0 = (code_bytes == 8u) ? 8u : 16u;
    const uint32_t s1 = (code_bytes == 24u) ? 8u : 0u;
    const uint32_t d0 = kTb3EngramRowDim / s0;
    const uint32_t d1 = (s1 > 0u) ? (kTb3EngramRowDim / s1) : 0u;

    // Pre-decode BF16 codebooks to FP32 once so per-row encoding avoids repeated shifts.
    std::vector<float> cb0_f(size_t(s0) * kTb3PqCentroids * d0, 0.0f);
    for (size_t i = 0; i < cb0_f.size(); ++i) cb0_f[i] = bf16_to_f32(cb0_bf16[i]);
    std::vector<float> cb1_f;
    if (s1 > 0u) {
        if (cb1_bf16_or_null == nullptr) {
            throw std::invalid_argument("m5eng_pq code_bytes == 24 requires non-null stage-1 codebook cb1_bf16");
        }
        cb1_f.resize(size_t(s1) * kTb3PqCentroids * d1, 0.0f);
        for (size_t i = 0; i < cb1_f.size(); ++i) cb1_f[i] = bf16_to_f32(cb1_bf16_or_null[i]);
    }

    parallel_for_rows_aligned4(chunk_rows, num_threads, [&](uint32_t r0, uint32_t r1) {
        float row_f[256];
        for (uint32_t r = r0; r < r1; ++r) {
            decode_oracle_row_f32(w_fp8, s8_ue8m0, r, row_f);
            uint8_t* cr = out_codes + size_t(r) * code_bytes;
            for (uint32_t s = 0u; s < s0; ++s) {
                const float* x = row_f + s * d0;
                const float* base_c = cb0_f.data() + size_t(s) * kTb3PqCentroids * d0;
                uint32_t best_k = 0u;
                float best_d = std::numeric_limits<float>::infinity();
                for (uint32_t k = 0u; k < kTb3PqCentroids; ++k) {
                    const float* c = base_c + size_t(k) * d0;
                    float dist = 0.0f;
                    for (uint32_t d = 0u; d < d0; ++d) {
                        const float diff = x[d] - c[d];
                        dist += diff * diff;
                    }
                    if (dist < best_d) {
                        best_d = dist;
                        best_k = k;
                    }
                }
                cr[s] = static_cast<uint8_t>(best_k);
                if (!cb1_f.empty()) {
                    const float* c = base_c + size_t(best_k) * d0;
                    for (uint32_t d = 0u; d < d0; ++d) row_f[s * d0 + d] -= c[d];
                }
            }
            if (!cb1_f.empty()) {
                for (uint32_t s = 0u; s < s1; ++s) {
                    const float* x = row_f + s * d1;
                    const float* base_c = cb1_f.data() + size_t(s) * kTb3PqCentroids * d1;
                    uint32_t best_k = 0u;
                    float best_d = std::numeric_limits<float>::infinity();
                    for (uint32_t k = 0u; k < kTb3PqCentroids; ++k) {
                        const float* c = base_c + size_t(k) * d1;
                        float dist = 0.0f;
                        for (uint32_t d = 0u; d < d1; ++d) {
                            const float diff = x[d] - c[d];
                            dist += diff * diff;
                        }
                        if (dist < best_d) {
                            best_d = dist;
                            best_k = k;
                        }
                    }
                    cr[s0 + s] = static_cast<uint8_t>(best_k);
                }
            }
        }
    });
}

} // namespace omlx::v41::codecs
