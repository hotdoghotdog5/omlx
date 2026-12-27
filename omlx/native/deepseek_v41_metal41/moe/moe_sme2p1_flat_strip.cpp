// SPDX-License-Identifier: MIT
// Campaign UP-3 Pillar UP3-P10a & Track B UP3-TB5 dedicated SME2p1 TU.
// Compiled strictly WITHOUT global -march=armv9.2-a so non-SME TUs remain
// 100% free of addvl|cntd|cntw|x18. ZERO private libdispatch cluster SPI!

#include "moe_sme2p1_flat_strip.h"

#include <arm_neon.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace v41::up3_p10 {
namespace {

// Documents that an AArch64 inline-asm SME2 kernel mutates memory through `dst`
// (via st1w), which cppcheck cannot see inside `__asm__` blocks; compiles away under -O3.
inline void note_asm_mutates_output(float* dst) noexcept {
    (void)dst;
}

inline double now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline void transpose_store_4x4_u32(
    uint32_t* __restrict dst_base,
    uint32_t stride_u32,
    uint32x4_t r0,
    uint32x4_t r1,
    uint32x4_t r2,
    uint32x4_t r3) noexcept {
    const uint32x4_t t0 = vtrn1q_u32(r0, r1);
    const uint32x4_t t1 = vtrn2q_u32(r0, r1);
    const uint32x4_t t2 = vtrn1q_u32(r2, r3);
    const uint32x4_t t3 = vtrn2q_u32(r2, r3);
    vst1q_u32(dst_base + 0u * stride_u32,
              vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(dst_base + 1u * stride_u32,
              vreinterpretq_u32_u64(vzip1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
    vst1q_u32(dst_base + 2u * stride_u32,
              vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(dst_base + 3u * stride_u32,
              vreinterpretq_u32_u64(vzip2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
}

inline void unpack_b2_g32_to_bf16_u32x4(
    const uint8_t* __restrict nib16,
    uint8_t sh2,
    uint8_t exp_base,
    uint8x16_t tbl_hi,
    uint8x16_t tbl_lo,
    uint8x16_t mask_0f,
    uint16x8_t mask_7fff,
    uint32x4_t& out0,
    uint32x4_t& out1,
    uint32x4_t& out2,
    uint32x4_t& out3) noexcept {
    const uint8x16_t raw = vld1q_u8(nib16);
    const uint8x16_t lo_nib = vandq_u8(raw, mask_0f);
    const uint8x16_t hi_nib = vshrq_n_u8(raw, 4);
    const uint8x16_t even_hi = vqtbl1q_u8(tbl_hi, lo_nib);
    const uint8x16_t even_lo = vqtbl1q_u8(tbl_lo, lo_nib);
    const uint8x16_t odd_hi = vqtbl1q_u8(tbl_hi, hi_nib);
    const uint8x16_t odd_lo = vqtbl1q_u8(tbl_lo, hi_nib);
    uint16x8_t e0 = vreinterpretq_u16_u8(vzip1q_u8(even_lo, even_hi));
    uint16x8_t e1 = vreinterpretq_u16_u8(vzip2q_u8(even_lo, even_hi));
    uint16x8_t o0 = vreinterpretq_u16_u8(vzip1q_u8(odd_lo, odd_hi));
    uint16x8_t o1 = vreinterpretq_u16_u8(vzip2q_u8(odd_lo, odd_hi));
    const int32_t exp_shift = int32_t(exp_base) + int32_t(sh2 & 3u) - 127;
    const uint16x8_t delta = vdupq_n_u16(static_cast<uint16_t>(static_cast<uint32_t>(exp_shift) << 7));
    e0 = vaddq_u16(e0, vandq_u16(vtstq_u16(e0, mask_7fff), delta));
    e1 = vaddq_u16(e1, vandq_u16(vtstq_u16(e1, mask_7fff), delta));
    o0 = vaddq_u16(o0, vandq_u16(vtstq_u16(o0, mask_7fff), delta));
    o1 = vaddq_u16(o1, vandq_u16(vtstq_u16(o1, mask_7fff), delta));
    out0 = vreinterpretq_u32_u16(vzip1q_u16(e0, o0));
    out1 = vreinterpretq_u32_u16(vzip2q_u16(e0, o0));
    out2 = vreinterpretq_u32_u16(vzip1q_u16(e1, o1));
    out3 = vreinterpretq_u32_u16(vzip2q_u16(e1, o1));
}

static const int8x16x4_t kB2LutS8 = {{
    {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12},
    {0, 2, 4, 6, 8, 12, 16, 24, 0, -2, -4, -6, -8, -12, -16, -24},
    {0, 4, 8, 12, 16, 24, 32, 48, 0, -4, -8, -12, -16, -24, -32, -48},
    {0, 8, 16, 24, 32, 48, 64, 96, 0, -8, -16, -24, -32, -48, -64, -96},
}};

inline void unpack_b2_g32_to_i8_u32x2(
    const uint8_t* __restrict nib16,
    uint8_t sh2,
    uint8x16_t mask_0f,
    uint32x4_t& out0,
    uint32x4_t& out1) noexcept {
    const uint8x16_t raw = vld1q_u8(nib16);
    const uint8x16_t sh_off = vdupq_n_u8(static_cast<uint8_t>((sh2 & 3u) << 4));
    const int8x16_t vlo = vqtbl4q_s8(kB2LutS8, vorrq_u8(vandq_u8(raw, mask_0f), sh_off));
    const int8x16_t vhi = vqtbl4q_s8(kB2LutS8, vorrq_u8(vshrq_n_u8(raw, 4), sh_off));
    const int8x16x2_t z = vzipq_s8(vlo, vhi);
    out0 = vreinterpretq_u32_s8(z.val[0]);
    out1 = vreinterpretq_u32_s8(z.val[1]);
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

struct FlatStripJobArgs {
    const B2Tile8320* w_tiles;
    uint32_t n_strips;
    uint32_t super_kt;
    uint8_t exp_base;
    bool is_w2_paired_64;
    const uint16_t* a_pack;
    float* c_out;
    int64_t ldc;
    int64_t m_tiles;
    std::atomic<uint32_t>* next_strip;
};

void* flat_strip_bfmopa_worker(void* arg) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    auto* a = static_cast<FlatStripJobArgs*>(arg);
    const size_t strip_bf16_elems = size_t(a->super_kt) * 128u * 64u;
    std::vector<uint16_t> b_strip(strip_bf16_elems);
    const int64_t k_pairs = int64_t(a->super_kt) * 128LL;
    while (true) {
        const uint32_t nt = a->next_strip->fetch_add(1u, std::memory_order_relaxed);
        if (nt >= a->n_strips) break;
        const uint32_t tile_row = a->is_w2_paired_64 ? (nt >> 1) : nt;
        const uint32_t half = a->is_w2_paired_64 ? (nt & 1u) : 0u;
        for (uint32_t skt = 0u; skt < a->super_kt; ++skt) {
            const B2Tile8320* t = a->w_tiles + size_t(tile_row) * a->super_kt + skt;
            unpack_b2_32x256_to_bf16_neon(
                t->sc + half * 64u, t->nib + half * 4096u, a->exp_base,
                b_strip.data() + size_t(skt) * 128u * 64u);
        }
        sme2p1_bfmopa_strip_32(
            a->a_pack, b_strip.data(), a->c_out + int64_t(nt) * 32LL,
            a->ldc, k_pairs, a->m_tiles);
    }
    return nullptr;
}

} // namespace

bool should_enable_sme2p1_p3_offload(
    uint32_t m_tokens,
    double gpu_p3_bw_gbs,
    bool is_bf16_fallback) noexcept {
    if (is_bf16_fallback) {
        return m_tokens >= 1024u;
    }
    if (gpu_p3_bw_gbs > kUmaSuppressGpuBwGbs) {
        return false; // M=4K under UP3-P8 (749.5..840.3 GB/s): suppressed!
    }
    return m_tokens >= 8192u;
}

void unpack_b2_32x256_to_bf16_neon(
    const uint8_t* sc64,
    const uint8_t* nib4096,
    uint8_t exp_base,
    uint16_t* dst_bf16) noexcept {
    alignas(16) static constexpr uint8_t kTblHi[16] = {
        0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
        0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0,
    };
    alignas(16) static constexpr uint8_t kTblLo[16] = {
        0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
        0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
    };
    const uint8x16_t tbl_hi = vld1q_u8(kTblHi);
    const uint8x16_t tbl_lo = vld1q_u8(kTblLo);
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    const uint16x8_t mask_7fff = vdupq_n_u16(0x7FFF);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_bf16);
    for (uint32_t r = 0u; r < 32u; r += 4u) {
        const uint8_t* n0 = nib4096 + (r + 0u) * 128u;
        const uint8_t* n1 = nib4096 + (r + 1u) * 128u;
        const uint8_t* n2 = nib4096 + (r + 2u) * 128u;
        const uint8_t* n3 = nib4096 + (r + 3u) * 128u;
        uint16_t scw0 = 0u, scw1 = 0u, scw2 = 0u, scw3 = 0u;
        std::memcpy(&scw0, sc64 + (r + 0u) * 2u, 2);
        std::memcpy(&scw1, sc64 + (r + 1u) * 2u, 2);
        std::memcpy(&scw2, sc64 + (r + 2u) * 2u, 2);
        std::memcpy(&scw3, sc64 + (r + 3u) * 2u, 2);
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint32x4_t a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
            unpack_b2_g32_to_bf16_u32x4(n0 + g * 16u, uint8_t((scw0 >> (2u * g)) & 3u), exp_base, tbl_hi, tbl_lo, mask_0f, mask_7fff, a0, a1, a2, a3);
            unpack_b2_g32_to_bf16_u32x4(n1 + g * 16u, uint8_t((scw1 >> (2u * g)) & 3u), exp_base, tbl_hi, tbl_lo, mask_0f, mask_7fff, b0, b1, b2, b3);
            unpack_b2_g32_to_bf16_u32x4(n2 + g * 16u, uint8_t((scw2 >> (2u * g)) & 3u), exp_base, tbl_hi, tbl_lo, mask_0f, mask_7fff, c0, c1, c2, c3);
            unpack_b2_g32_to_bf16_u32x4(n3 + g * 16u, uint8_t((scw3 >> (2u * g)) & 3u), exp_base, tbl_hi, tbl_lo, mask_0f, mask_7fff, d0, d1, d2, d3);
            const uint32_t kp = g * 16u;
            transpose_store_4x4_u32(dst_u32 + (kp + 0u) * 32u + r, 32u, a0, b0, c0, d0);
            transpose_store_4x4_u32(dst_u32 + (kp + 4u) * 32u + r, 32u, a1, b1, c1, d1);
            transpose_store_4x4_u32(dst_u32 + (kp + 8u) * 32u + r, 32u, a2, b2, c2, d2);
            transpose_store_4x4_u32(dst_u32 + (kp + 12u) * 32u + r, 32u, a3, b3, c3, d3);
        }
    }
}

void unpack_b2_32x256_to_i8_neon(
    const uint8_t* sc64,
    const uint8_t* nib4096,
    int8_t* dst_i8) noexcept {
    const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_i8);
    for (uint32_t r = 0u; r < 32u; r += 4u) {
        const uint8_t* n0 = nib4096 + (r + 0u) * 128u;
        const uint8_t* n1 = nib4096 + (r + 1u) * 128u;
        const uint8_t* n2 = nib4096 + (r + 2u) * 128u;
        const uint8_t* n3 = nib4096 + (r + 3u) * 128u;
        uint16_t scw0 = 0u, scw1 = 0u, scw2 = 0u, scw3 = 0u;
        std::memcpy(&scw0, sc64 + (r + 0u) * 2u, 2);
        std::memcpy(&scw1, sc64 + (r + 1u) * 2u, 2);
        std::memcpy(&scw2, sc64 + (r + 2u) * 2u, 2);
        std::memcpy(&scw3, sc64 + (r + 3u) * 2u, 2);
        for (uint32_t g = 0u; g < 8u; ++g) {
            uint32x4_t a0, a1, b0, b1, c0, c1, d0, d1;
            unpack_b2_g32_to_i8_u32x2(n0 + g * 16u, uint8_t((scw0 >> (2u * g)) & 3u), mask_0f, a0, a1);
            unpack_b2_g32_to_i8_u32x2(n1 + g * 16u, uint8_t((scw1 >> (2u * g)) & 3u), mask_0f, b0, b1);
            unpack_b2_g32_to_i8_u32x2(n2 + g * 16u, uint8_t((scw2 >> (2u * g)) & 3u), mask_0f, c0, c1);
            unpack_b2_g32_to_i8_u32x2(n3 + g * 16u, uint8_t((scw3 >> (2u * g)) & 3u), mask_0f, d0, d1);
            const uint32_t kq = g * 8u;
            transpose_store_4x4_u32(dst_u32 + (kq + 0u) * 32u + r, 32u, a0, b0, c0, d0);
            transpose_store_4x4_u32(dst_u32 + (kq + 4u) * 32u + r, 32u, a1, b1, c1, d1);
        }
    }
}

void sme2p1_bfmopa_strip_32(
    const uint16_t* a_pack,
    const uint16_t* b_strip,
    float* c_out,
    int64_t ldc,
    int64_t k_pairs,
    int64_t m_tiles) noexcept {
    if (!a_pack || !b_strip || !c_out || k_pairs <= 0 || m_tiles <= 0) return;
    note_asm_mutates_output(c_out);
    const int64_t stride_bytes = ldc * 4LL;
    const int64_t a_tile_bytes = k_pairs * 128LL;
    const int64_t kp_quads = k_pairs >> 2;
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.h\n"
        "ptrue p1.s\n"
        "mov x15, %[mt]\n"
        "mov x16, %[a_base]\n"
        "mov x17, %[c_base]\n"
        "0:\n"
        "zero {za}\n"
        "mov x9, x16\n"
        "add x10, x16, #64\n"
        "mov x11, %[b_base]\n"
        "add x12, %[b_base], #64\n"
        "mov x13, %[kpq]\n"
        "1:\n"
        "ld1h {z0.h}, p0/z, [x9]\n"
        "ld1h {z1.h}, p0/z, [x10]\n"
        "ld1h {z2.h}, p0/z, [x11]\n"
        "ld1h {z3.h}, p0/z, [x12]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
        "bfmopa za1.s, p0/m, p0/m, z0.h, z3.h\n"
        "bfmopa za2.s, p0/m, p0/m, z1.h, z2.h\n"
        "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
        "ld1h {z4.h}, p0/z, [x9, #2, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x10, #2, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #2, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x12, #2, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
        "bfmopa za1.s, p0/m, p0/m, z4.h, z7.h\n"
        "bfmopa za2.s, p0/m, p0/m, z5.h, z6.h\n"
        "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
        "ld1h {z0.h}, p0/z, [x9, #4, mul vl]\n"
        "ld1h {z1.h}, p0/z, [x10, #4, mul vl]\n"
        "ld1h {z2.h}, p0/z, [x11, #4, mul vl]\n"
        "ld1h {z3.h}, p0/z, [x12, #4, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z0.h, z2.h\n"
        "bfmopa za1.s, p0/m, p0/m, z0.h, z3.h\n"
        "bfmopa za2.s, p0/m, p0/m, z1.h, z2.h\n"
        "bfmopa za3.s, p0/m, p0/m, z1.h, z3.h\n"
        "ld1h {z4.h}, p0/z, [x9, #6, mul vl]\n"
        "ld1h {z5.h}, p0/z, [x10, #6, mul vl]\n"
        "ld1h {z6.h}, p0/z, [x11, #6, mul vl]\n"
        "ld1h {z7.h}, p0/z, [x12, #6, mul vl]\n"
        "bfmopa za0.s, p0/m, p0/m, z4.h, z6.h\n"
        "bfmopa za1.s, p0/m, p0/m, z4.h, z7.h\n"
        "bfmopa za2.s, p0/m, p0/m, z5.h, z6.h\n"
        "bfmopa za3.s, p0/m, p0/m, z5.h, z7.h\n"
        "add x9, x9, #512\n"
        "add x10, x10, #512\n"
        "add x11, x11, #512\n"
        "add x12, x12, #512\n"
        "subs x13, x13, #1\n"
        "b.ne 1b\n"
        "mov w12, #0\n"
        "mov x13, x17\n"
        "add x14, x17, #64\n"
        "2:\n"
        "st1w {za0h.s[w12, 0]}, p1, [x13]\n"
        "st1w {za1h.s[w12, 0]}, p1, [x14]\n"
        "add x13, x13, %[sbytes]\n"
        "add x14, x14, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 2b\n"
        "mov w12, #0\n"
        "3:\n"
        "st1w {za2h.s[w12, 0]}, p1, [x13]\n"
        "st1w {za3h.s[w12, 0]}, p1, [x14]\n"
        "add x13, x13, %[sbytes]\n"
        "add x14, x14, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "add x16, x16, %[astride]\n"
        "add x17, x17, %[sbytes], lsl #5\n"
        "subs x15, x15, #1\n"
        "b.ne 0b\n"
        "smstop\n"
        : "=m"(*c_out)
        : [a_base] "r"(a_pack), [b_base] "r"(b_strip), [c_base] "r"(c_out),
          [sbytes] "r"(stride_bytes), [astride] "r"(a_tile_bytes),
          [kpq] "r"(kp_quads), [mt] "r"(m_tiles)
        : "cc", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "memory");
}

void sme2p1_smopa_strip_32(
    const int8_t* a_pack,
    const int8_t* b_strip,
    const float* sx_blocks,
    float* c_out,
    int64_t ldc,
    int64_t k_dim,
    int64_t k_acc,
    int64_t m_tiles) noexcept {
    if (!a_pack || !b_strip || !sx_blocks || !c_out || k_dim <= 0 || k_acc <= 0 || m_tiles <= 0) return;
    note_asm_mutates_output(c_out);
    const int64_t num_full = k_dim / k_acc;
    const int64_t rem_k = k_dim - num_full * k_acc;
    const int64_t num_tot = num_full + (rem_k > 0 ? 1 : 0);
    const int64_t stride_bytes = ldc * 4LL;
    const int64_t a_tile_bytes = k_dim * 32LL;
    const int64_t qd4_full = k_acc / 16LL;
    const int64_t qd4_rem = rem_k / 16LL;
    __asm__ volatile(
        ".arch_extension sme\n"
        ".arch_extension sme2\n"
        "smstart\n"
        "ptrue p0.b\n"
        "ptrue p1.s\n"
        "mov x15, #0\n"
        "10:\n"
        "cmp x15, %[mt]\n"
        "b.ge 19f\n"
        "mul x9, x15, %[a_stride]\n"
        "add x9, %[A], x9\n"
        "mov x11, %[B]\n"
        "lsl x17, x15, #5\n"
        "mul x17, x17, %[sbytes]\n"
        "add x17, x17, %[C]\n"
        "mul x14, x15, %[ntot]\n"
        "lsl x14, x14, #7\n"
        "add x14, %[sx], x14\n"
        "mov x16, #0\n"
        "0:\n"
        "cmp x16, %[ntot]\n"
        "b.ge 18f\n"
        "zero {za}\n"
        "cmp x16, %[nfull]\n"
        "csel x13, %[qd4_full], %[qd4_rem], lt\n"
        "1:\n"
        "add x10, x9, #64\n"
        "add x12, x11, #64\n"
        "ld1b {z0.b}, p0/z, [x9]\n"
        "ld1b {z1.b}, p0/z, [x10]\n"
        "ld1b {z2.b}, p0/z, [x11]\n"
        "ld1b {z3.b}, p0/z, [x12]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
        "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n"
        "smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
        "ld1b {z4.b}, p0/z, [x9, #2, mul vl]\n"
        "ld1b {z5.b}, p0/z, [x10, #2, mul vl]\n"
        "ld1b {z6.b}, p0/z, [x11, #2, mul vl]\n"
        "ld1b {z7.b}, p0/z, [x12, #2, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z4.b, z6.b\n"
        "smopa za1.s, p0/m, p0/m, z4.b, z7.b\n"
        "smopa za2.s, p0/m, p0/m, z5.b, z6.b\n"
        "smopa za3.s, p0/m, p0/m, z5.b, z7.b\n"
        "ld1b {z0.b}, p0/z, [x9, #4, mul vl]\n"
        "ld1b {z1.b}, p0/z, [x10, #4, mul vl]\n"
        "ld1b {z2.b}, p0/z, [x11, #4, mul vl]\n"
        "ld1b {z3.b}, p0/z, [x12, #4, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z0.b, z2.b\n"
        "smopa za1.s, p0/m, p0/m, z0.b, z3.b\n"
        "smopa za2.s, p0/m, p0/m, z1.b, z2.b\n"
        "smopa za3.s, p0/m, p0/m, z1.b, z3.b\n"
        "ld1b {z4.b}, p0/z, [x9, #6, mul vl]\n"
        "ld1b {z5.b}, p0/z, [x10, #6, mul vl]\n"
        "ld1b {z6.b}, p0/z, [x11, #6, mul vl]\n"
        "ld1b {z7.b}, p0/z, [x12, #6, mul vl]\n"
        "smopa za0.s, p0/m, p0/m, z4.b, z6.b\n"
        "smopa za1.s, p0/m, p0/m, z4.b, z7.b\n"
        "smopa za2.s, p0/m, p0/m, z5.b, z6.b\n"
        "smopa za3.s, p0/m, p0/m, z5.b, z7.b\n"
        "add x9, x9, #512\n"
        "add x11, x11, #512\n"
        "subs x13, x13, #1\n"
        "b.ne 1b\n"
        "mov x10, x17\n"
        "cbnz x16, 4f\n"
        "mov w12, #0\n"
        "2:\n"
        "ld1rw {z20.s}, p1/z, [x14]\n"
        "add x14, x14, #4\n"
        "mova z0.s, p1/m, za0h.s[w12, 0]\n"
        "mova z1.s, p1/m, za1h.s[w12, 0]\n"
        "scvtf z0.s, p1/m, z0.s\n"
        "scvtf z1.s, p1/m, z1.s\n"
        "fmul z0.s, p1/m, z0.s, z20.s\n"
        "fmul z1.s, p1/m, z1.s, z20.s\n"
        "st1w {z0.s}, p1, [x10]\n"
        "st1w {z1.s}, p1, [x10, #1, mul vl]\n"
        "add x10, x10, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 2b\n"
        "mov w12, #0\n"
        "3:\n"
        "ld1rw {z20.s}, p1/z, [x14]\n"
        "add x14, x14, #4\n"
        "mova z2.s, p1/m, za2h.s[w12, 0]\n"
        "mova z3.s, p1/m, za3h.s[w12, 0]\n"
        "scvtf z2.s, p1/m, z2.s\n"
        "scvtf z3.s, p1/m, z3.s\n"
        "fmul z2.s, p1/m, z2.s, z20.s\n"
        "fmul z3.s, p1/m, z3.s, z20.s\n"
        "st1w {z2.s}, p1, [x10]\n"
        "st1w {z3.s}, p1, [x10, #1, mul vl]\n"
        "add x10, x10, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 3b\n"
        "b 7f\n"
        "4:\n"
        "mov w12, #0\n"
        "5:\n"
        "ld1rw {z20.s}, p1/z, [x14]\n"
        "add x14, x14, #4\n"
        "mova z0.s, p1/m, za0h.s[w12, 0]\n"
        "mova z1.s, p1/m, za1h.s[w12, 0]\n"
        "ld1w {z21.s}, p1/z, [x10]\n"
        "ld1w {z22.s}, p1/z, [x10, #1, mul vl]\n"
        "scvtf z0.s, p1/m, z0.s\n"
        "scvtf z1.s, p1/m, z1.s\n"
        "fmla z21.s, p1/m, z0.s, z20.s\n"
        "fmla z22.s, p1/m, z1.s, z20.s\n"
        "st1w {z21.s}, p1, [x10]\n"
        "st1w {z22.s}, p1, [x10, #1, mul vl]\n"
        "add x10, x10, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 5b\n"
        "mov w12, #0\n"
        "6:\n"
        "ld1rw {z20.s}, p1/z, [x14]\n"
        "add x14, x14, #4\n"
        "mova z2.s, p1/m, za2h.s[w12, 0]\n"
        "mova z3.s, p1/m, za3h.s[w12, 0]\n"
        "ld1w {z21.s}, p1/z, [x10]\n"
        "ld1w {z22.s}, p1/z, [x10, #1, mul vl]\n"
        "scvtf z2.s, p1/m, z2.s\n"
        "scvtf z3.s, p1/m, z3.s\n"
        "fmla z21.s, p1/m, z2.s, z20.s\n"
        "fmla z22.s, p1/m, z3.s, z20.s\n"
        "st1w {z21.s}, p1, [x10]\n"
        "st1w {z22.s}, p1, [x10, #1, mul vl]\n"
        "add x10, x10, %[sbytes]\n"
        "add w12, w12, #1\n"
        "cmp w12, #16\n"
        "b.lt 6b\n"
        "7:\n"
        "add x16, x16, #1\n"
        "b 0b\n"
        "18:\n"
        "add x15, x15, #1\n"
        "b 10b\n"
        "19:\n"
        "smstop\n"
        : "+m"(*c_out)
        : [A] "r"(a_pack), [B] "r"(b_strip), [C] "r"(c_out), [sx] "r"(sx_blocks),
          [sbytes] "r"(stride_bytes), [a_stride] "r"(a_tile_bytes),
          [nfull] "r"(num_full), [ntot] "r"(num_tot),
          [qd4_full] "r"(qd4_full), [qd4_rem] "r"(qd4_rem), [mt] "r"(m_tiles)
        : "cc", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17",
          "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
          "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "memory");
}

FlatStripStats dispatch_18t_flat_strip_bfmopa(
    const B2Tile8320* w_tiles,
    uint32_t n_strips,
    uint32_t super_kt,
    uint8_t exp_base,
    const uint16_t* a_pack,
    float* c_out,
    int64_t ldc,
    int64_t m_tiles,
    bool is_w2_paired_64) noexcept {
    FlatStripStats st{};
    if (!w_tiles || !a_pack || !c_out || n_strips == 0u || super_kt == 0u || m_tiles <= 0) {
        return st;
    }
    const double t0 = now_ms();
    const uint32_t n_threads = std::min(kFlatStripThreads, n_strips);
    std::atomic<uint32_t> next_strip{0u};
    FlatStripJobArgs args{
        w_tiles, n_strips, super_kt, exp_base, is_w2_paired_64,
        a_pack, c_out, ldc, m_tiles, &next_strip};
    std::vector<pthread_t> threads(n_threads);
    for (uint32_t i = 0u; i < n_threads; ++i) {
        pthread_create(&threads[i], nullptr, flat_strip_bfmopa_worker, &args);
    }
    for (uint32_t i = 0u; i < n_threads; ++i) {
        pthread_join(threads[i], nullptr);
    }
    st.threads_used = n_threads;
    st.strips_dispatched = n_strips;
    st.elapsed_ms = now_ms() - t0;
    return st;
}

FlatStripStats dispatch_tb5_hybrid_splite(
    const Tb5Config& cfg,
    const float* x_f32,
    const B2Tile8320* w13_tiles,
    const B2Tile8320* w2_tiles,
    uint8_t exp_base_w13,
    uint8_t exp_base_w2,
    float* out_f32,
    uint32_t m_rows,
    uint32_t d_dim,
    uint32_t i_dim) noexcept {
    FlatStripStats st{};
    if (!cfg.opt_in_sme2_smopa_splite) {
        return st; // Strictly OFF by default!
    }
    if (!x_f32 || !w13_tiles || !w2_tiles || !out_f32 ||
        m_rows == 0u || d_dim == 0u || i_dim == 0u ||
        (d_dim % 256u) != 0u || (i_dim % 256u) != 0u) {
        return st;
    }
    const double t0 = now_ms();
    const uint32_t m_tiles = (m_rows + 31u) / 32u;
    const uint32_t m_pad = m_tiles * 32u;
    const uint32_t k_acc = (cfg.k_acc > 0u && (cfg.k_acc % 16u) == 0u && cfg.k_acc <= d_dim)
                               ? cfg.k_acc
                               : d_dim;
    const uint32_t n_blocks = (d_dim + k_acc - 1u) / k_acc;
    const uint32_t w13_strips = i_dim / 32u;
    const uint32_t w13_skt = d_dim / 256u;
    const uint32_t w2_strips = d_dim / 32u;
    const uint32_t w2_skt = i_dim / 256u;

    // 1. Dynamic alpha=6.0 outlier detection + blockwise INT8 activation pack for W1/W3 SMOPA.
    std::vector<int8_t> a_i8(size_t(m_tiles) * (d_dim / 4u) * 128u, 0);
    std::vector<float> sx(size_t(m_tiles) * n_blocks * 32u, 0.0f);
    std::vector<uint8_t> is_outlier(d_dim, 0u);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const float* xr = x_f32 + size_t(r) * d_dim;
        for (uint32_t c = 0u; c < d_dim; ++c) {
            if (std::fabs(xr[c]) >= cfg.outlier_alpha) is_outlier[c] = 1u;
        }
    }
    const float w13_scale = std::ldexp(1.0f, int(exp_base_w13) - 127) * 0.5f;
    for (uint32_t mt = 0u; mt < m_tiles; ++mt) {
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            const uint32_t k0 = bi * k_acc;
            const uint32_t k1 = std::min(k0 + k_acc, d_dim);
            for (uint32_t mr = 0u; mr < 32u; ++mr) {
                const uint32_t r = mt * 32u + mr;
                float amax = 0.0f;
                if (r < m_rows) {
                    const float* xr = x_f32 + size_t(r) * d_dim;
                    for (uint32_t c = k0; c < k1; ++c) {
                        if (!is_outlier[c]) amax = std::max(amax, std::fabs(xr[c]));
                    }
                }
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                sx[(size_t(mt) * n_blocks + bi) * 32u + mr] =
                    (amax > 0.0f) ? ((amax / 127.0f) * w13_scale) : 0.0f;
                if (r < m_rows) {
                    const float* xr = x_f32 + size_t(r) * d_dim;
                    for (uint32_t c = k0; c < k1; ++c) {
                        const int8_t q = is_outlier[c]
                                             ? int8_t(0)
                                             : static_cast<int8_t>(std::lrint(std::clamp(xr[c] * inv, -127.0f, 127.0f)));
                        a_i8[(size_t(mt) * (d_dim / 4u) + (c >> 2)) * 128u + mr * 4u + (c & 3u)] = q;
                    }
                }
            }
        }
    }

    // 2. W1/W3 B2-SMOPA + dynamic outlier FP32 correction + SwiGLU -> BF16 H pack.
    std::vector<float> gate(size_t(m_pad) * i_dim, 0.0f);
    std::vector<float> up(size_t(m_pad) * i_dim, 0.0f);
    std::vector<int8_t> b1_i8(size_t(w13_skt) * 64u * 128u);
    std::vector<int8_t> b3_i8(size_t(w13_skt) * 64u * 128u);
    for (uint32_t nt = 0u; nt < w13_strips; ++nt) {
        for (uint32_t skt = 0u; skt < w13_skt; ++skt) {
            const B2Tile8320* t = w13_tiles + size_t(nt) * w13_skt + skt;
            unpack_b2_32x256_to_i8_neon(t->sc, t->nib, b1_i8.data() + size_t(skt) * 64u * 128u);
            unpack_b2_32x256_to_i8_neon(t->sc + 64u, t->nib + 4096u, b3_i8.data() + size_t(skt) * 64u * 128u);
        }
        sme2p1_smopa_strip_32(
            a_i8.data(), b1_i8.data(), sx.data(), gate.data() + size_t(nt) * 32u,
            int64_t(i_dim), int64_t(d_dim), int64_t(k_acc), int64_t(m_tiles));
        sme2p1_smopa_strip_32(
            a_i8.data(), b3_i8.data(), sx.data(), up.data() + size_t(nt) * 32u,
            int64_t(i_dim), int64_t(d_dim), int64_t(k_acc), int64_t(m_tiles));
        // Add back exact FP32 contribution for dynamic alpha=6.0 outlier channels.
        for (uint32_t c = 0u; c < d_dim; ++c) {
            if (!is_outlier[c]) continue;
            const uint32_t kl = c & 3u;
            const uint32_t skt = c >> 8;
            const uint32_t sub = (c & 255u) >> 2;
            for (uint32_t nr = 0u; nr < 32u; ++nr) {
                const float w1v = float(b1_i8[(size_t(skt) * 64u + sub) * 128u + nr * 4u + kl]) * w13_scale;
                const float w3v = float(b3_i8[(size_t(skt) * 64u + sub) * 128u + nr * 4u + kl]) * w13_scale;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const float xv = x_f32[size_t(r) * d_dim + c];
                    gate[size_t(r) * i_dim + nt * 32u + nr] += xv * w1v;
                    up[size_t(r) * i_dim + nt * 32u + nr] += xv * w3v;
                }
            }
        }
    }

    // 3. Pack SwiGLU(gate) * up to BF16 SME2 layout for lossless W2 BFMOPA!
    const uint32_t h_kpairs = i_dim / 2u;
    std::vector<uint16_t> h_bf(size_t(m_tiles) * h_kpairs * 64u, 0u);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint32_t mt = r >> 5;
        const uint32_t mr = r & 31u;
        for (uint32_t c = 0u; c < i_dim; ++c) {
            const float gv = std::clamp(gate[size_t(r) * i_dim + c], -18.0f, 10.0f);
            const float uv = std::clamp(up[size_t(r) * i_dim + c], -10.0f, 10.0f);
            const float hv = silu_f32(gv) * uv;
            h_bf[(size_t(mt) * h_kpairs + (c >> 1)) * 64u + mr * 2u + (c & 1u)] = f32_to_bf16_rne(hv);
        }
    }
    (void)bf16_to_f32;

    // 4. W2 strictly via lossless 18T_flat_strip BFMOPA (no broken static top-32 W2!).
    std::vector<float> out_pad(size_t(m_pad) * d_dim, 0.0f);
    const FlatStripStats w2_st = dispatch_18t_flat_strip_bfmopa(
        w2_tiles, w2_strips, w2_skt, exp_base_w2,
        h_bf.data(), out_pad.data(), int64_t(d_dim), int64_t(m_tiles),
        /*is_w2_paired_64=*/true);
    std::memcpy(out_f32, out_pad.data(), size_t(m_rows) * d_dim * sizeof(float));

    st.threads_used = w2_st.threads_used;
    st.strips_dispatched = w13_strips + w2_st.strips_dispatched;
    st.elapsed_ms = now_ms() - t0;
    st.used_tb5_hybrid_smopa = true;
    return st;
}

} // namespace v41::up3_p10
