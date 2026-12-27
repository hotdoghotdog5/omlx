// SPDX-License-Identifier: MIT
// Track B (TB-3) Strictly Opt-In MoE 3-Bit Affine g64 Packer, Unpacker & Reference Matmul (C++20).

#include "tb3_moe_q3_g64.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

namespace omlx::v41::moe {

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

// Pack 32 x 3-bit codes into 3 x uint32_t (96 bits), matching p3_moe_c4_b2_nax.metal verbatim.
static inline void pack_32x3b(const uint32_t c[32], uint32_t out3[3]) {
    uint32_t w0 = 0u;
    for (uint32_t i = 0u; i < 10u; ++i) {
        w0 |= ((c[i] & 7u) << (i * 3u));
    }
    w0 |= ((c[10] & 3u) << 30u);

    uint32_t w1 = (c[10] >> 2u) & 1u;
    for (uint32_t i = 0u; i < 10u; ++i) {
        w1 |= ((c[11u + i] & 7u) << (1u + i * 3u));
    }
    w1 |= ((c[21] & 1u) << 31u);

    uint32_t w2 = (c[21] >> 1u) & 3u;
    for (uint32_t i = 0u; i < 10u; ++i) {
        w2 |= ((c[22u + i] & 7u) << (2u + i * 3u));
    }
    out3[0] = w0;
    out3[1] = w1;
    out3[2] = w2;
}

static inline void unpack_32x3b(const uint32_t in3[3], uint32_t c[32]) {
    const uint32_t w0 = in3[0];
    const uint32_t w1 = in3[1];
    const uint32_t w2 = in3[2];
    for (uint32_t i = 0u; i < 10u; ++i) {
        c[i] = (w0 >> (i * 3u)) & 7u;
    }
    c[10] = ((w0 >> 30u) & 3u) | ((w1 & 1u) << 2u);
    for (uint32_t i = 0u; i < 10u; ++i) {
        c[11u + i] = (w1 >> (1u + i * 3u)) & 7u;
    }
    c[21] = ((w1 >> 31u) & 1u) | ((w2 & 3u) << 1u);
    for (uint32_t i = 0u; i < 10u; ++i) {
        c[22u + i] = (w2 >> (2u + i * 3u)) & 7u;
    }
}

static inline void pack_group64_bf16(
    const uint16_t* row_bf16,
    uint32_t& out_sb_u32,
    uint32_t out_codes6[6])
{
    float vals[64];
    float vmin = bf16_to_f32(row_bf16[0]);
    float vmax = vmin;
    vals[0] = vmin;
    for (uint32_t i = 1u; i < 64u; ++i) {
        const float v = bf16_to_f32(row_bf16[i]);
        vals[i] = v;
        vmin = std::min(vmin, v);
        vmax = std::max(vmax, v);
    }
    const uint16_t bias_bf = f32_to_bf16(vmin);
    const float bias = bf16_to_f32(bias_bf);
    const float span = std::max(0.0f, vmax - bias);
    const uint16_t scale_bf = f32_to_bf16(span / 7.0f);
    const float scale = bf16_to_f32(scale_bf);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

    out_sb_u32 = uint32_t(scale_bf) | (uint32_t(bias_bf) << 16u);

    uint32_t c0[32];
    uint32_t c1[32];
    for (uint32_t i = 0u; i < 32u; ++i) {
        const float q0_raw = (vals[i] - bias) * inv_scale;
        const float q1_raw = (vals[32u + i] - bias) * inv_scale;
        const float q0 = std::isfinite(q0_raw) ? std::nearbyint(q0_raw) : 0.0f;
        const float q1 = std::isfinite(q1_raw) ? std::nearbyint(q1_raw) : 0.0f;
        c0[i] = static_cast<uint32_t>(std::clamp(q0, 0.0f, 7.0f));
        c1[i] = static_cast<uint32_t>(std::clamp(q1, 0.0f, 7.0f));
    }
    pack_32x3b(c0, out_codes6);
    pack_32x3b(c1, out_codes6 + 3u);
}

static inline void unpack_group64_bf16(
    uint32_t sb_u32,
    const uint32_t in_codes6[6],
    uint16_t* out_bf16)
{
    const float scale = bf16_to_f32(uint16_t(sb_u32 & 0xFFFFu));
    const float bias  = bf16_to_f32(uint16_t(sb_u32 >> 16u));
    uint32_t c0[32];
    uint32_t c1[32];
    unpack_32x3b(in_codes6, c0);
    unpack_32x3b(in_codes6 + 3u, c1);
    for (uint32_t i = 0u; i < 32u; ++i) {
        out_bf16[i]       = f32_to_bf16(std::fma(float(c0[i]), scale, bias));
        out_bf16[32u + i] = f32_to_bf16(std::fma(float(c1[i]), scale, bias));
    }
}

static inline float exact_swiglu_weighted_cpu(float g_fp32, float u_fp32, float rw, float limit) {
    float g = bf16_to_f32(f32_to_bf16(g_fp32));
    float u = bf16_to_f32(f32_to_bf16(u_fp32));
    if (limit > 0.0f) {
        g = std::min(g, limit);
        u = std::clamp(u, -limit, limit);
    }
    const float sw = (g / (1.0f + std::exp(-g))) * u;
    return bf16_to_f32(f32_to_bf16(sw * rw));
}

// Exact OCP MXFP4 E2M1 nibble -> FP32 table matching v41_ocp_mx_common.h:194.
static inline float fp4_e2m1_to_f32(uint8_t nib) {
    static constexpr uint32_t kBits[16] = {
        0x00000000u, 0x3F000000u, 0x3F800000u, 0x3FC00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40C00000u,
        0x80000000u, 0xBF000000u, 0xBF800000u, 0xBFC00000u,
        0xC0000000u, 0xC0400000u, 0xC0800000u, 0xC0C00000u
    };
    float f = 0.0f;
    std::memcpy(&f, &kBits[nib & 15u], sizeof(f));
    return f;
}

static inline float ue8m0_to_f32(uint8_t sc) {
    uint32_t bits = 0u;
    if (sc == 0x00u) bits = 0x00400000u;
    else if (sc == 0xFFu) bits = 0x7FC00000u;
    else bits = uint32_t(sc) << 23u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline void decode_mxfp4_group64_to_bf16(
    const uint8_t* w_fp4_32b,
    const uint8_t* s_u8_2b,
    uint16_t out_bf16[64])
{
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const float sc = ue8m0_to_f32(s_u8_2b[sub]);
        const uint8_t* wb = w_fp4_32b + sub * 16u;
        for (uint32_t b = 0u; b < 16u; ++b) {
            const uint8_t byte = wb[b];
            out_bf16[sub * 32u + b * 2u + 0u] = f32_to_bf16(fp4_e2m1_to_f32(byte & 0xFu) * sc);
            out_bf16[sub * 32u + b * 2u + 1u] = f32_to_bf16(fp4_e2m1_to_f32((byte >> 4u) & 0xFu) * sc);
        }
    }
}

static void parallel_for_q3_experts(
    uint32_t num_experts,
    uint32_t requested_threads,
    const std::function<void(uint32_t)>& fn) {
    if (num_experts == 0u) return;
    const unsigned hw = std::min<uint32_t>(std::thread::hardware_concurrency(), 16u);
    const uint32_t t = (requested_threads == 0u)
        ? ((hw > 0u) ? hw : 8u)
        : std::min<uint32_t>(requested_threads, 16u);
    const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(t, num_experts));
    if (nt <= 1u) {
        for (uint32_t e = 0u; e < num_experts; ++e) fn(e);
        return;
    }
    std::atomic<uint32_t> next_e{0u};
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (uint32_t i = 0u; i < nt; ++i) {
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

} // namespace

void pack_w13_q3_g64_bf16(
    uint32_t num_experts,
    const uint16_t* w1_bf16,
    const uint16_t* w3_bf16,
    uint32_t* out_tiles)
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint16_t* w1_e = w1_bf16 + size_t(e) * kMoeInter * kDim;
        const uint16_t* w3_e = w3_bf16 + size_t(e) * kMoeInter * kDim;
        for (uint32_t nt = 0u; nt < kC4W13Nt; ++nt) {
            for (uint32_t kt = 0u; kt < kC4W13Kt; ++kt) {
                uint32_t* tp = out_tiles + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kTb3Q3G64TileU32s;
                uint32_t* sb_ptr = tp;
                uint32_t* code_ptr = tp + kTb3Q3G64SbU32s;
                for (uint32_t r_loc = 0u; r_loc < kTb3Q3G64TileRows; ++r_loc) {
                    const bool is_w3 = (r_loc >= 32u);
                    const uint32_t r_row = nt * 32u + (r_loc & 31u);
                    const uint16_t* src_row = (is_w3 ? w3_e : w1_e) + size_t(r_row) * kDim + size_t(kt) * 128u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        const uint32_t grp_idx = g * 64u + r_loc;
                        pack_group64_bf16(
                            src_row + g * 64u,
                            sb_ptr[grp_idx],
                            code_ptr + grp_idx * 6u);
                    }
                }
            }
        }
    }
}

void pack_w2_q3_g64_bf16(
    uint32_t num_experts,
    const uint16_t* w2_bf16,
    uint32_t* out_tiles)
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint16_t* w2_e = w2_bf16 + size_t(e) * kDim * kMoeInter;
        for (uint32_t nt = 0u; nt < kC4W2_64Nt; ++nt) {
            for (uint32_t kt = 0u; kt < kC4W2_64Kt; ++kt) {
                uint32_t* tp = out_tiles + ((size_t(e) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt) * kTb3Q3G64TileU32s;
                uint32_t* sb_ptr = tp;
                uint32_t* code_ptr = tp + kTb3Q3G64SbU32s;
                for (uint32_t r_loc = 0u; r_loc < kTb3Q3G64TileRows; ++r_loc) {
                    const uint32_t r_row = nt * 64u + r_loc;
                    const uint16_t* src_row = w2_e + size_t(r_row) * kMoeInter + size_t(kt) * 128u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        const uint32_t grp_idx = g * 64u + r_loc;
                        pack_group64_bf16(
                            src_row + g * 64u,
                            sb_ptr[grp_idx],
                            code_ptr + grp_idx * 6u);
                    }
                }
            }
        }
    }
}

void unpack_w13_q3_g64_bf16(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint16_t* out_w1_bf16,
    uint16_t* out_w3_bf16)
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint16_t* w1_e = out_w1_bf16 + size_t(e) * kMoeInter * kDim;
        uint16_t* w3_e = out_w3_bf16 + size_t(e) * kMoeInter * kDim;
        for (uint32_t nt = 0u; nt < kC4W13Nt; ++nt) {
            for (uint32_t kt = 0u; kt < kC4W13Kt; ++kt) {
                const uint32_t* tp = in_tiles + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kTb3Q3G64TileU32s;
                const uint32_t* sb_ptr = tp;
                const uint32_t* code_ptr = tp + kTb3Q3G64SbU32s;
                for (uint32_t r_loc = 0u; r_loc < kTb3Q3G64TileRows; ++r_loc) {
                    const bool is_w3 = (r_loc >= 32u);
                    const uint32_t r_row = nt * 32u + (r_loc & 31u);
                    uint16_t* dst_row = (is_w3 ? w3_e : w1_e) + size_t(r_row) * kDim + size_t(kt) * 128u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        const uint32_t grp_idx = g * 64u + r_loc;
                        unpack_group64_bf16(sb_ptr[grp_idx], code_ptr + grp_idx * 6u, dst_row + g * 64u);
                    }
                }
            }
        }
    }
}

void unpack_w2_q3_g64_bf16(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint16_t* out_w2_bf16)
{
    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint16_t* w2_e = out_w2_bf16 + size_t(e) * kDim * kMoeInter;
        for (uint32_t nt = 0u; nt < kC4W2_64Nt; ++nt) {
            for (uint32_t kt = 0u; kt < kC4W2_64Kt; ++kt) {
                const uint32_t* tp = in_tiles + ((size_t(e) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt) * kTb3Q3G64TileU32s;
                const uint32_t* sb_ptr = tp;
                const uint32_t* code_ptr = tp + kTb3Q3G64SbU32s;
                for (uint32_t r_loc = 0u; r_loc < kTb3Q3G64TileRows; ++r_loc) {
                    const uint32_t r_row = nt * 64u + r_loc;
                    uint16_t* dst_row = w2_e + size_t(r_row) * kMoeInter + size_t(kt) * 128u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        const uint32_t grp_idx = g * 64u + r_loc;
                        unpack_group64_bf16(sb_ptr[grp_idx], code_ptr + grp_idx * 6u, dst_row + g * 64u);
                    }
                }
            }
        }
    }
}

void pack_w2_q3_g64_mxfp4(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint32_t num_threads)
{
    constexpr size_t kRowWBytes = kMoeInter / 2u;   // 1152 B
    constexpr size_t kRowSc     = kMoeInter / 32u;  // 72 scales
    constexpr size_t kExpWBytes = size_t(kDim) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kDim) * kRowSc;
    parallel_for_q3_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* ew2 = w2_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* es2 = s2_u8  + size_t(e) * kExpSc;
        uint16_t grp_bf16[64];
        for (uint32_t nt = 0u; nt < kC4W2_64Nt; ++nt) {
            for (uint32_t kt = 0u; kt < kC4W2_64Kt; ++kt) {
                uint32_t* tp = out_tiles + ((size_t(e) * kC4W2_64Nt + nt) * kC4W2_64Kt + kt) * kTb3Q3G64TileU32s;
                uint32_t* sb_ptr = tp;
                uint32_t* code_ptr = tp + kTb3Q3G64SbU32s;
                for (uint32_t r_loc = 0u; r_loc < kTb3Q3G64TileRows; ++r_loc) {
                    const uint32_t r_row = nt * 64u + r_loc;
                    const uint8_t* wrow = ew2 + size_t(r_row) * kRowWBytes + size_t(kt) * 64u;
                    const uint8_t* srow = es2 + size_t(r_row) * kRowSc + size_t(kt) * 4u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        decode_mxfp4_group64_to_bf16(wrow + g * 32u, srow + g * 2u, grp_bf16);
                        const uint32_t grp_idx = g * 64u + r_loc;
                        pack_group64_bf16(grp_bf16, sb_ptr[grp_idx], code_ptr + grp_idx * 6u);
                    }
                }
            }
        }
    });
}

void pack_w13_q3_g64_mxfp4(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint32_t num_threads)
{
    constexpr size_t kRowWBytes = kDim / 2u;   // 2560 B
    constexpr size_t kRowSc     = kDim / 32u;  // 160 scales
    constexpr size_t kExpWBytes = size_t(kMoeInter) * kRowWBytes;
    constexpr size_t kExpSc     = size_t(kMoeInter) * kRowSc;
    parallel_for_q3_experts(num_experts, num_threads, [&](uint32_t e) {
        const uint8_t* ew1 = w1_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* es1 = s1_u8  + size_t(e) * kExpSc;
        const uint8_t* ew3 = w3_fp4 + size_t(e) * kExpWBytes;
        const uint8_t* es3 = s3_u8  + size_t(e) * kExpSc;
        uint16_t grp_bf16[64];
        for (uint32_t nt = 0u; nt < kC4W13Nt; ++nt) {
            for (uint32_t kt = 0u; kt < kC4W13Kt; ++kt) {
                uint32_t* tp = out_tiles + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kTb3Q3G64TileU32s;
                uint32_t* sb_ptr = tp;
                uint32_t* code_ptr = tp + kTb3Q3G64SbU32s;
                for (uint32_t r_loc = 0u; r_loc < kTb3Q3G64TileRows; ++r_loc) {
                    const bool is_w3 = (r_loc >= 32u);
                    const uint32_t r_row = nt * 32u + (r_loc & 31u);
                    const uint8_t* wrow = (is_w3 ? ew3 : ew1) + size_t(r_row) * kRowWBytes + size_t(kt) * 64u;
                    const uint8_t* srow = (is_w3 ? es3 : es1) + size_t(r_row) * kRowSc + size_t(kt) * 4u;
                    for (uint32_t g = 0u; g < 2u; ++g) {
                        decode_mxfp4_group64_to_bf16(wrow + g * 32u, srow + g * 2u, grp_bf16);
                        const uint32_t grp_idx = g * 64u + r_loc;
                        pack_group64_bf16(grp_bf16, sb_ptr[grp_idx], code_ptr + grp_idx * 6u);
                    }
                }
            }
        }
    });
}

uint32_t cpu_ref_tb3_q3_g64_build_m16_tiles(
    const uint32_t* expert_counts,
    const uint32_t* expert_offsets,
    uint32_t num_experts,
    uint32_t max_tiles,
    uint32_t* out_tile_meta_u4)
{
    uint32_t nt = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t c = expert_counts[e];
        if (c == 0u) continue;
        const uint32_t off = expert_offsets[e];
        const uint32_t end = off + c;
        for (uint32_t r0 = off; r0 < end && nt < max_tiles; r0 += 16u) {
            const uint32_t r1 = std::min<uint32_t>(r0 + 16u, end);
            out_tile_meta_u4[size_t(nt) * 4u + 0u] = e;
            out_tile_meta_u4[size_t(nt) * 4u + 1u] = r0;
            out_tile_meta_u4[size_t(nt) * 4u + 2u] = r1;
            out_tile_meta_u4[size_t(nt) * 4u + 3u] = 0u;
            nt++;
        }
    }
    return nt;
}

void cpu_ref_q3_g64_w13_swiglu(
    const uint32_t* w13_tiles,
    uint32_t expert_id,
    const uint16_t* x_bf16,
    const float* rw,
    uint32_t M,
    float swiglu_limit,
    uint16_t* out_hq_bf16)
{
    std::vector<uint16_t> w1(size_t(kMoeInter) * kDim);
    std::vector<uint16_t> w3(size_t(kMoeInter) * kDim);
    const uint32_t* e_tiles = w13_tiles + size_t(expert_id) * kC4W13Nt * kC4W13Kt * kTb3Q3G64TileU32s;
    unpack_w13_q3_g64_bf16(1u, e_tiles, w1.data(), w3.data());

    for (uint32_t m = 0u; m < M; ++m) {
        const uint16_t* xm = x_bf16 + size_t(m) * kDim;
        const float rwm = rw ? rw[m] : 1.0f;
        uint16_t* om = out_hq_bf16 + size_t(m) * kMoeInter;
        for (uint32_t n = 0u; n < kMoeInter; ++n) {
            const uint16_t* w1n = w1.data() + size_t(n) * kDim;
            const uint16_t* w3n = w3.data() + size_t(n) * kDim;
            double g_acc = 0.0;
            double u_acc = 0.0;
            for (uint32_t k = 0u; k < kDim; ++k) {
                const double xv = double(bf16_to_f32(xm[k]));
                g_acc += xv * double(bf16_to_f32(w1n[k]));
                u_acc += xv * double(bf16_to_f32(w3n[k]));
            }
            om[n] = f32_to_bf16(exact_swiglu_weighted_cpu(float(g_acc), float(u_acc), rwm, swiglu_limit));
        }
    }
}

void cpu_ref_q3_g64_w2(
    const uint32_t* w2_tiles,
    uint32_t expert_id,
    const uint16_t* hq_bf16,
    uint32_t M,
    uint16_t* out_y_bf16)
{
    std::vector<uint16_t> w2(size_t(kDim) * kMoeInter);
    const uint32_t* e_tiles = w2_tiles + size_t(expert_id) * kC4W2_64Nt * kC4W2_64Kt * kTb3Q3G64TileU32s;
    unpack_w2_q3_g64_bf16(1u, e_tiles, w2.data());

    for (uint32_t m = 0u; m < M; ++m) {
        const uint16_t* hm = hq_bf16 + size_t(m) * kMoeInter;
        uint16_t* ym = out_y_bf16 + size_t(m) * kDim;
        for (uint32_t n = 0u; n < kDim; ++n) {
            const uint16_t* w2n = w2.data() + size_t(n) * kMoeInter;
            double acc = 0.0;
            for (uint32_t k = 0u; k < kMoeInter; ++k) {
                acc += double(bf16_to_f32(hm[k])) * double(bf16_to_f32(w2n[k]));
            }
            ym[n] = f32_to_bf16(float(acc));
        }
    }
}

} // namespace omlx::v41::moe
