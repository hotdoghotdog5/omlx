// SPDX-License-Identifier: MIT
// Real Metal 4.1 ObjC++ GPU verification harness for Track B Pillar TB-2.
// Phase A: compiled with clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc -ObjC++
//          (ZERO GPU execution in Phase A!).
// Phase B: executed strictly inside /Users/omlx/.cache/m5-ultra-gpu/run_exclusive.sh
//          under BOTH MTL_SHADER_VALIDATION=0 and MTL_SHADER_VALIDATION=1.
//
// Dispatches ALL 9 TB-2 Metal 4.1 kernels on real M5 Ultra silicon using real
// DeepSeek-V4.1-Flash-1214 Layer 2 BF16 tensors with INDEPENDENT CPU reference
// pack, unpack, attention, verify, and indexer scoring parity checks:
//   1. v41_p1_comp_norm_rope_pack_turbo (TQ3 + TQ2-unbiased vs independent CPU pack)
//   2. v41_p1_append_soa128_pages (KV TQ3/TQ2 + Idx TQ2 SoA-128 offsets vs CPU)
//   3. v41_p1_idx_k_norm_rope_pack_turbo2 (vs independent CPU pack + norm parity)
//   4. v41_p2_turbo_rotated_decode_attn (B1 + B2, TQ3 + TQ2-unbiased vs CPU attn)
//   5. v41_p2_turbo_rotated_verify_attn (B1 + B2 + force_yarn_rope=1 vs 0, vs CPU attn)
//   6. p5_turbo2_score_soa128 (causal vis_per_req_ptr, full scores vs CPU + exported for Lyapunov)
//   7. p5_turbo2_build_hist_bmax (force_latest=1, do_blocks=1)
//   8. p5_turbo2_postcand_soa128 (exact 16,384 B TGMem + vis_per_req_ptr + score parity vs CPU)
//   9. p6_unpack_turbo_soa128_bf16 (TQ3 + TQ2-unbiased vs independent CPU unpack(cpu_pack))
// Plus randomized interleaved cold-SLC (>= 96 MiB GPU read-mutate-write flush) A/B timing.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "v41_metal41_abi.h"
#include "v41_turbo_kv_codec.h"

namespace {

// Binary header written by tests/test_tb2_gpu_fifo.py strictly from real BF16 checkpoint tensors.
struct RealFixtureHeader {
    uint32_t magic;       // 0x54423252 ('TB2R')
    uint32_t num_kv_rows; // 128
    uint32_t num_idx_rows;// 128
    uint32_t num_heads;   // 64
    // Followed by float32 arrays:
    //   kv_rows      [num_kv_rows * 512]   (real layers.2.attn.compressor.wkv.weight slice)
    //   comp_norm_w  [512]                 (real layers.2.attn.compressor.norm.weight)
    //   idx_k_rows   [num_idx_rows * 128]  (real layers.2.attn.indexer.wk.weight)
    //   idx_k_nw     [128]                 (real layers.2.attn.indexer.k_norm.weight)
    //   q_rows       [num_heads * 512]     (real layers.2.attn.wo_a.weight rows 0..63)
    //   attn_sink    [64]                  (real layers.2.attn.attn_sink F32)
    //   idx_q        [32 * 128]            (real layers.2.attn.wo_a.weight disjoint slice -- NOT idx_k!)
    //   idx_w        [32]                  (real layers.2.attn.indexer.weights_proj.weight slice)
};

constexpr uint32_t kFixtureMagic = 0x54423252u;
constexpr uint64_t kSlcFlushBytes = 128ULL * 1024ULL * 1024ULL; // >= 96 MiB (2x M5 Ultra 64 MiB SLC)
constexpr float kScaleQHost = 0.04419417382415922f; // 1 / sqrt(512)

static uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

static float f32_round_bf16(float x) {
    return bf16_to_f32(f32_to_bf16_rne(x));
}

static uint16_t f32_to_fp16_bits(float x) {
    __fp16 h = static_cast<__fp16>(x);
    uint16_t bits = 0u;
    std::memcpy(&bits, &h, 2u);
    return bits;
}

static float fp16_bits_to_f32(uint16_t h) {
    __fp16 x = 0;
    std::memcpy(&x, &h, 2u);
    return float(x);
}

static uint16_t bf16_ord_exact_cpu(uint16_t bits) {
    if ((bits & 0x7FFFu) > 0x7F80u) return 0x007Fu;
    if ((bits & 0x7FFFu) == 0u) return 0x8000u;
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

static float bf16_ord_to_f32(uint16_t ord) {
    if (ord == 0x007Fu) return NAN;
    const uint16_t bits = (ord & 0x8000u) ? static_cast<uint16_t>(ord & 0x7FFFu) : static_cast<uint16_t>(~ord);
    return bf16_to_f32(bits);
}

static float e4m3_alu_cpu(uint32_t b) {
    const uint32_t mag = b & 0x7Fu;
    const uint32_t sgn = (b & 0x80u) << 24;
    const uint32_t norm = (mag << 20) + 0x3C000000u;
    const float sub_f = float(mag) * 0.001953125f;
    uint32_t sub = 0u;
    std::memcpy(&sub, &sub_f, 4u);
    uint32_t bits = (mag >= 8u) ? norm : sub;
    bits = (mag == 0x7Fu) ? 0x7FC00000u : bits;
    bits |= sgn;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

static float ue8m0_to_f32_cpu(uint8_t sc) {
    if (sc == 0xFFu) return NAN;
    const uint32_t bits = (sc == 0u) ? 0x00400000u : (uint32_t(sc) << 23);
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

static float cpu_unpack_win_elem(const uint8_t* wp, uint32_t idx) {
    const float sc = ue8m0_to_f32_cpu(wp[512u + (idx >> 5)]);
    return f32_round_bf16(e4m3_alu_cpu(wp[idx]) * sc);
}

static void cpu_rht128_fwd_f64(double x[128]) {
    constexpr double kInvSqrt128 = 0.08838834764831845;
    for (uint32_t i = 0u; i < 128u; ++i) {
        if ((kTurboRhtNegMask128[i >> 5] >> (i & 31u)) & 1u) x[i] = -x[i];
    }
    for (uint32_t h = 1u; h < 128u; h <<= 1) {
        for (uint32_t i = 0u; i < 128u; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) x[i] *= kInvSqrt128;
}

static void cpu_rht512_inv_f64(double x[512]) {
    constexpr double kInvSqrt512 = 0.044194173824159216;
    for (uint32_t h = 1u; h < 512u; h <<= 1) {
        for (uint32_t i = 0u; i < 512u; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const double a = x[i + j];
                const double b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 512u; ++i) {
        double v = x[i] * kInvSqrt512;
        if ((kTurboRhtNegMask512[i >> 5] >> (i & 31u)) & 1u) v = -v;
        x[i] = v;
    }
}

static uint32_t cpu_quant3_512(float z) {
    uint32_t c = 0u;
    for (uint32_t k = 0u; k < 7u; ++k) {
        if (z > kTurbo3Thresh512[k]) ++c;
    }
    return c;
}

static uint32_t cpu_quant2_512(float z) {
    uint32_t c = 0u;
    for (uint32_t k = 0u; k < 3u; ++k) {
        if (z > kTurbo2Thresh512[k]) ++c;
    }
    return c;
}

static uint32_t cpu_quant2_128(float z) {
    uint32_t c = 0u;
    for (uint32_t k = 0u; k < 3u; ++k) {
        if (z > kTurbo2Thresh128[k]) ++c;
    }
    return c;
}

static void cpu_pack3_32(const uint32_t codes[32], uint32_t out_u32[3]) {
    out_u32[0] = 0u;
    out_u32[1] = 0u;
    out_u32[2] = 0u;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t c = codes[lane] & 7u;
        const uint32_t bit_off = lane * 3u;
        const uint32_t widx = bit_off >> 5;
        const uint32_t sh = bit_off & 31u;
        out_u32[widx] |= (c << sh);
        if (sh > 29u && widx < 2u) {
            out_u32[widx + 1u] |= (c >> (32u - sh));
        }
    }
}

static void cpu_pack2_32(const uint32_t codes[32], uint32_t out_u32[2]) {
    out_u32[0] = 0u;
    out_u32[1] = 0u;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t widx = lane >> 4;
        const uint32_t sh = (lane & 15u) * 2u;
        out_u32[widx] |= ((codes[lane] & 3u) << sh);
    }
}

// Independent CPU reference unpack matching v41_turbo_pack3_32_sg / pack2_32_sg layout.
// Each 32-element slice r in 0..15 packs lane 0..31 into 12 B (TQ3, 3 u32) or 8 B (TQ2, 2 u32).
static void cpu_unpack_kv_row_rot(
    const uint8_t* data, float norm_f, uint32_t codec_mode, float out512[512]) {
    const uint32_t* du = reinterpret_cast<const uint32_t*>(data);
    if (codec_mode == kKvCodecTurboLloyd3Bit) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t w0 = du[r * 3u + 0u];
            const uint32_t w1 = du[r * 3u + 1u];
            const uint32_t w2 = du[r * 3u + 2u];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t bit_off = lane * 3u;
                const uint32_t widx = bit_off >> 5;
                const uint32_t sh = bit_off & 31u;
                uint32_t code = 0u;
                if (widx == 0u) {
                    code = (w0 >> sh) & 7u;
                    if (sh > 29u) code |= ((w1 << (32u - sh)) & 7u);
                } else if (widx == 1u) {
                    code = (w1 >> sh) & 7u;
                    if (sh > 29u) code |= ((w2 << (32u - sh)) & 7u);
                } else {
                    code = (w2 >> sh) & 7u;
                }
                out512[r * 32u + lane] = kTurbo3Lut512[code] * norm_f;
            }
        }
    } else {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint32_t w0 = du[r * 2u + 0u];
            const uint32_t w1 = du[r * 2u + 1u];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t w = (lane < 16u) ? w0 : w1;
                const uint32_t sh = (lane & 15u) * 2u;
                const uint32_t code = (w >> sh) & 3u;
                out512[r * 32u + lane] = kTurbo2UnbLut512[code] * norm_f;
            }
        }
    }
}

// Independent CPU reference for v41_p1_comp_norm_rope_pack_turbo (RMSNorm -> inline YaRN RoPE -> RHT-512 -> pack).
static void cpu_kv_norm_rope_pack_turbo(
    const uint16_t in_bf[512],
    const uint16_t nw_bf[512],
    int32_t pos_i,
    const V41InlineRopeParams& rp,
    uint32_t codec_mode,
    uint8_t* out_data,
    uint16_t& out_norm_bits,
    float out_rot512[512]) {
    double v[512];
    double sq = 0.0;
    for (uint32_t i = 0u; i < 512u; ++i) {
        v[i] = double(bf16_to_f32(in_bf[i]));
        sq += v[i] * v[i];
    }
    const float inv = 1.0f / std::sqrt(float(sq) / 512.0f + 1e-6f);
    for (uint32_t i = 0u; i < 512u; ++i) {
        v[i] = double(f32_round_bf16(float(v[i]) * inv * bf16_to_f32(nw_bf[i])));
    }
    const uint32_t pos = uint32_t(std::max(0, pos_i));
    for (uint32_t pair = 0u; pair < 32u; ++pair) {
        const float theta = float(pos) * rp.inv_freq_comp[pair];
        const float cs = std::cos(theta);
        const float sn = std::sin(theta);
        const float r0 = float(v[448u + 2u * pair]);
        const float r1 = float(v[448u + 2u * pair + 1u]);
        v[448u + 2u * pair]      = double(f32_round_bf16(r0 * cs - r1 * sn));
        v[448u + 2u * pair + 1u] = double(f32_round_bf16(r1 * cs + r0 * sn));
    }
    double sq2 = 0.0;
    for (uint32_t i = 0u; i < 512u; ++i) sq2 += v[i] * v[i];
    const float raw_n = std::sqrt(float(sq2));
    const float norm_f = std::isfinite(raw_n) ? std::clamp(raw_n, 0.0f, 65504.0f) : 0.0f;
    out_norm_bits = f32_to_fp16_bits(norm_f);
    const float norm_q = fp16_bits_to_f32(out_norm_bits);
    const float inv_n = (norm_f > 0.0f) ? (1.0f / norm_f) : 0.0f;

    // z = sqrt(512) * R(u) = H_512(diag(s) * u)
    double z[512];
    for (uint32_t i = 0u; i < 512u; ++i) z[i] = v[i] * double(inv_n);
    v41_turbo_rht512_fwd_host_f64(z);
    const double s512 = std::sqrt(512.0);
    for (uint32_t i = 0u; i < 512u; ++i) z[i] *= s512;

    uint32_t* du = reinterpret_cast<uint32_t*>(out_data);
    for (uint32_t r = 0u; r < 16u; ++r) {
        uint32_t codes[32];
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            const float zv = float(z[r * 32u + lane]);
            codes[lane] = (codec_mode == kKvCodecTurboLloyd3Bit) ? cpu_quant3_512(zv) : cpu_quant2_512(zv);
            out_rot512[r * 32u + lane] =
                ((codec_mode == kKvCodecTurboLloyd3Bit) ? kTurbo3Lut512[codes[lane]] : kTurbo2UnbLut512[codes[lane]]) * norm_q;
        }
        if (codec_mode == kKvCodecTurboLloyd3Bit) cpu_pack3_32(codes, du + r * 3u);
        else cpu_pack2_32(codes, du + r * 2u);
    }
}

// Independent CPU reference for v41_p1_idx_k_norm_rope_pack_turbo2.
static void cpu_idx_k_norm_rope_pack_turbo2(
    const uint16_t in_bf[128],
    const uint16_t nw_bf[128],
    int32_t pos_i,
    const V41InlineRopeParams& rp,
    uint8_t out_data[32],
    uint16_t& out_norm_bits,
    float out_rot128[128]) {
    double v[128];
    double sq = 0.0;
    for (uint32_t i = 0u; i < 128u; ++i) {
        v[i] = double(bf16_to_f32(in_bf[i]));
        sq += v[i] * v[i];
    }
    const float inv = 1.0f / std::sqrt(float(sq) / 128.0f + 1e-6f);
    for (uint32_t i = 0u; i < 128u; ++i) {
        v[i] = double(f32_round_bf16(float(v[i]) * inv * bf16_to_f32(nw_bf[i])));
    }
    const uint32_t pos = uint32_t(std::max(0, pos_i));
    for (uint32_t pair = 0u; pair < 32u; ++pair) {
        const float theta = float(pos) * rp.inv_freq_comp[pair];
        const float cs = std::cos(theta);
        const float sn = std::sin(theta);
        const float r0 = float(v[64u + 2u * pair]);
        const float r1 = float(v[64u + 2u * pair + 1u]);
        v[64u + 2u * pair]      = double(f32_round_bf16(r0 * cs - r1 * sn));
        v[64u + 2u * pair + 1u] = double(f32_round_bf16(r1 * cs + r0 * sn));
    }
    double sq2 = 0.0;
    for (uint32_t i = 0u; i < 128u; ++i) sq2 += v[i] * v[i];
    const float raw_n = std::sqrt(float(sq2));
    const float norm_f = std::isfinite(raw_n) ? std::clamp(raw_n, 0.0f, 65504.0f) : 0.0f;
    out_norm_bits = f32_to_fp16_bits(norm_f);
    const float norm_q = fp16_bits_to_f32(out_norm_bits);
    const float inv_n = (norm_f > 0.0f) ? (1.0f / norm_f) : 0.0f;

    double z[128];
    for (uint32_t i = 0u; i < 128u; ++i) z[i] = v[i] * double(inv_n);
    cpu_rht128_fwd_f64(z);
    const double s128 = std::sqrt(128.0);
    for (uint32_t i = 0u; i < 128u; ++i) z[i] *= s128;

    uint32_t* du = reinterpret_cast<uint32_t*>(out_data);
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint32_t codes[32];
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            codes[lane] = cpu_quant2_128(float(z[r * 32u + lane]));
            out_rot128[r * 32u + lane] = kTurbo2Lut128[codes[lane]] * norm_q;
        }
        cpu_pack2_32(codes, du + r * 2u);
    }
}

// Independent CPU reference for v41_p2_turbo_rotated_decode_attn (B1 & B2, unquantized out).
static void cpu_turbo_decode_attn(
    const uint16_t* q_bf,
    const uint8_t* win_slot,
    const std::vector<float>& pooled_rot,
    const float* attn_sink,
    int32_t pos,
    uint32_t ratio,
    uint32_t rot_mode,
    uint32_t head,
    float out512[512]) {
    const uint32_t win_len = (pos < 0) ? 0u : std::min(uint32_t(pos + 1), kWinSize);
    const uint32_t win_start = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    const uint32_t avail_comp = (ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / ratio) : 0u;
    const uint32_t pool_len = std::min<uint32_t>(avail_comp, 128u);

    double q[512];
    for (uint32_t i = 0u; i < 512u; ++i) q[i] = double(bf16_to_f32(q_bf[size_t(head) * 512u + i]));
    if (rot_mode == kKvRotAttnB2WoaAbsorbed) v41_turbo_rht512_fwd_host_f64(q);

    double o_w[512] = {};
    double m_w = -INFINITY, l_w = 0.0;
    for (uint32_t k = 0u; k < win_len; ++k) {
        const uint32_t wslot = (win_start + k) & (kWinSize - 1u);
        const uint8_t* wp = win_slot + uint64_t(wslot) * kWinRowBytes;
        double dp = 0.0;
        float kv[512];
        for (uint32_t i = 0u; i < 512u; ++i) {
            kv[i] = cpu_unpack_win_elem(wp, i);
            dp += q[i] * double(kv[i]);
        }
        const double sc = dp * double(kScaleQHost);
        const double m_new = std::max(m_w, sc);
        const double al = std::isinf(m_w) ? 0.0 : std::exp(m_w - m_new);
        const double pf = std::exp(sc - m_new);
        l_w = l_w * al + pf;
        m_w = m_new;
        for (uint32_t i = 0u; i < 512u; ++i) o_w[i] = o_w[i] * al + pf * double(kv[i]);
    }

    if (pool_len > 0u) {
        if (rot_mode == kKvRotAttnB1SplitSoftmax) {
            v41_turbo_rht512_fwd_host_f64(q);
            double o_p[512] = {};
            double m_p = -INFINITY, l_p = 0.0;
            for (uint32_t cr = 0u; cr < pool_len; ++cr) {
                const float* kr = pooled_rot.data() + size_t(cr) * 512u;
                double dp = 0.0;
                for (uint32_t i = 0u; i < 512u; ++i) dp += q[i] * double(kr[i]);
                const double sc = dp * double(kScaleQHost);
                const double m_new = std::max(m_p, sc);
                const double al = std::isinf(m_p) ? 0.0 : std::exp(m_p - m_new);
                const double pf = std::exp(sc - m_new);
                l_p = l_p * al + pf;
                m_p = m_new;
                for (uint32_t i = 0u; i < 512u; ++i) o_p[i] = o_p[i] * al + pf * double(kr[i]);
            }
            if (l_p > 0.0) {
                cpu_rht512_inv_f64(o_p);
                const double m_both = std::max(m_w, m_p);
                const double aw = std::isinf(m_w) ? 0.0 : std::exp(m_w - m_both);
                const double ap = std::isinf(m_p) ? 0.0 : std::exp(m_p - m_both);
                for (uint32_t i = 0u; i < 512u; ++i) o_w[i] = o_w[i] * aw + o_p[i] * ap;
                m_w = m_both;
                l_w = l_w * aw + l_p * ap;
            }
        } else {
            for (uint32_t cr = 0u; cr < pool_len; ++cr) {
                const float* kr = pooled_rot.data() + size_t(cr) * 512u;
                double dp = 0.0;
                for (uint32_t i = 0u; i < 512u; ++i) dp += q[i] * double(kr[i]);
                const double sc = dp * double(kScaleQHost);
                const double m_new = std::max(m_w, sc);
                const double al = std::isinf(m_w) ? 0.0 : std::exp(m_w - m_new);
                const double pf = std::exp(sc - m_new);
                l_w = l_w * al + pf;
                m_w = m_new;
                for (uint32_t i = 0u; i < 512u; ++i) o_w[i] = o_w[i] * al + pf * double(kr[i]);
            }
        }
    }

    const double sk = double(attn_sink[head]);
    const double mf = std::max(m_w, sk);
    const double ew = std::isinf(m_w) ? 0.0 : std::exp(m_w - mf);
    const double es = std::isinf(sk) ? 0.0 : std::exp(sk - mf);
    const double den = l_w * ew + es;
    const double sc_o = (den > 0.0) ? (ew / den) : 0.0;
    for (uint32_t i = 0u; i < 512u; ++i) out512[i] = float(o_w[i] * sc_o);
}

static id<MTLLibrary> load_metallib(id<MTLDevice> dev, const std::string& path, std::string& err) {
    NSString* ns = [NSString stringWithUTF8String:path.c_str()];
    NSError* nserr = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:ns] error:&nserr];
    if (!lib) {
        err = "newLibraryWithURL failed for " + path + ": " +
              (nserr ? std::string([[nserr localizedDescription] UTF8String]) : "unknown");
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, std::string& err) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        err = std::string("Missing Metal kernel function: ") + name;
        return nil;
    }
    NSError* nserr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        err = std::string("PSO compile failed for ") + name + ": " +
              (nserr ? std::string([[nserr localizedDescription] UTF8String]) : "unknown");
    }
    return pso;
}

static id<MTLBuffer> alloc_buf(id<MTLDevice> dev, uint64_t bytes, const void* init_data = nullptr) {
    id<MTLBuffer> b = [dev newBufferWithLength:static_cast<NSUInteger>(std::max<uint64_t>(bytes, 16ULL))
                                       options:MTLResourceStorageModeShared];
    if (!b) return nil;
    std::memset(b.contents, 0, b.length);
    if (init_data && bytes > 0) {
        std::memcpy(b.contents, init_data, static_cast<size_t>(bytes));
    }
    return b;
}

static bool dispatch_sync(
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso,
    const std::vector<id<MTLBuffer>>& resident_bufs,
    const void* args_ptr,
    size_t args_size,
    MTLSize grid,
    MTLSize tpg,
    double* gpu_ms_out = nullptr,
    std::string* err_out = nullptr) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    // Make every indirect 64-bit gpuAddress buffer explicitly resident for Metal GPU MMU & VAL=1!
    for (id<MTLBuffer> b : resident_bufs) {
        if (b != nil) {
            [enc useResource:b usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }
    }
    [enc setBytes:args_ptr length:args_size atIndex:0];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tpg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        if (err_out) {
            *err_out = std::string("GPU command buffer failed: ") +
                       (cb.error ? std::string([[cb.error localizedDescription] UTF8String]) : "unknown");
        }
        return false;
    }
    if (gpu_ms_out) {
        *gpu_ms_out = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    return true;
}

static bool flush_slc_gpu(
    id<MTLCommandQueue> q,
    id<MTLComputePipelineState> pso_flush,
    id<MTLBuffer> flush_buf,
    uint32_t seed,
    std::string& err) {
    const uint32_t n_u64 = static_cast<uint32_t>(kSlcFlushBytes / 8ULL);
    struct FlushArgs {
        uint64_t ptr;
        uint32_t n;
        uint32_t seed;
    } fa{flush_buf.gpuAddress, n_u64, seed};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso_flush];
    [enc setBuffer:flush_buf offset:0 atIndex:0];
    [enc setBytes:&fa length:sizeof(fa) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        err = "Cold-SLC GPU flush failed";
        return false;
    }
    return true;
}

static bool write_json_and_return(const std::string& path, const std::string& body, int rc) {
    if (!path.empty()) {
        std::ofstream ofs(path);
        ofs << body << "\n";
    }
    std::cout << body << "\n";
    return rc == 0;
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string lib_dir, fixture_path, out_json;
        for (int i = 1; i + 1 < argc; i += 2) {
            std::string k = argv[i];
            std::string v = argv[i + 1];
            if (k == "--metallib-dir") lib_dir = v;
            else if (k == "--real-bf16-bin") fixture_path = v;
            else if (k == "--out-json") out_json = v;
        }
        if (lib_dir.empty() || fixture_path.empty()) {
            std::cerr << "usage: tb2_gpu_harness --metallib-dir <dir> --real-bf16-bin <bin> [--out-json <path>]\n";
            return 2;
        }

        // 1. Load real BF16 fixture
        std::ifstream ifs(fixture_path, std::ios::binary);
        if (!ifs) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"cannot open fixture\"}", 1);
            return 1;
        }
        RealFixtureHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || hdr.magic != kFixtureMagic || hdr.num_kv_rows != 128u || hdr.num_idx_rows != 128u) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"invalid fixture header\"}", 1);
            return 1;
        }
        auto read_vec = [&](size_t n) -> std::vector<float> {
            std::vector<float> v(n);
            ifs.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
            return v;
        };
        std::vector<float> kv_rows_f32 = read_vec(size_t(hdr.num_kv_rows) * 512u);
        std::vector<float> comp_nw_f32 = read_vec(512u);
        std::vector<float> idx_k_f32   = read_vec(size_t(hdr.num_idx_rows) * 128u);
        std::vector<float> idx_knw_f32 = read_vec(128u);
        std::vector<float> q_rows_f32  = read_vec(size_t(hdr.num_heads) * 512u);
        std::vector<float> attn_sink   = read_vec(64u);
        std::vector<float> idx_q_f32   = read_vec(32u * 128u);
        std::vector<float> idx_w_f32   = read_vec(32u);
        if (!ifs) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"truncated fixture\"}", 1);
            return 1;
        }

        // 2. Initialize Metal device & load all 4 Metal 4.1 .metallibs
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"MTLCreateSystemDefaultDevice returned nil\"}", 1);
            return 1;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        std::string err;
        id<MTLLibrary> lib_p1 = load_metallib(dev, lib_dir + "/p1_barriers_common.metallib", err);
        id<MTLLibrary> lib_p2 = load_metallib(dev, lib_dir + "/p2_decode_attn_bk64.metallib", err);
        id<MTLLibrary> lib_p5 = load_metallib(dev, lib_dir + "/p5_indexer_w0p1v2.metallib", err);
        id<MTLLibrary> lib_p6 = load_metallib(dev, lib_dir + "/p6_csa2_w0p2v3.metallib", err);
        if (!lib_p1 || !lib_p2 || !lib_p5 || !lib_p6) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }

        // Compile 128 MiB cold-SLC read-mutate-write flush kernel
        NSString* flush_src = @R"(
#include <metal_stdlib>
using namespace metal;
struct FlushArgs { ulong ptr; uint n; uint seed; };
kernel void tb2_slc_flush_u64(device ulong* buf [[buffer(0)]], constant FlushArgs& a [[buffer(1)]], uint tid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    ulong s = ulong(a.seed) * 0x9E3779B97F4A7C15UL + 1UL;
    for (uint i = tid; i < a.n; i += gsz) {
        buf[i] = (buf[i] ^ s) + 0xBF58476D1CE4E5B9UL;
    }
}
)";
        NSError* nserr = nil;
        id<MTLLibrary> lib_flush = [dev newLibraryWithSource:flush_src options:nil error:&nserr];
        if (!lib_flush) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"slc_flush compile failed\"}", 1);
            return 1;
        }

        id<MTLComputePipelineState> pso_kv_pack  = make_pso(dev, lib_p1, "v41_p1_comp_norm_rope_pack_turbo", err);
        id<MTLComputePipelineState> pso_append   = make_pso(dev, lib_p1, "v41_p1_append_soa128_pages", err);
        id<MTLComputePipelineState> pso_idx_pack = make_pso(dev, lib_p1, "v41_p1_idx_k_norm_rope_pack_turbo2", err);
        id<MTLComputePipelineState> pso_dec      = make_pso(dev, lib_p2, "v41_p2_turbo_rotated_decode_attn", err);
        id<MTLComputePipelineState> pso_ver      = make_pso(dev, lib_p2, "v41_p2_turbo_rotated_verify_attn", err);
        id<MTLComputePipelineState> pso_iscore   = make_pso(dev, lib_p5, "p5_turbo2_score_soa128", err);
        id<MTLComputePipelineState> pso_ihist    = make_pso(dev, lib_p5, "p5_turbo2_build_hist_bmax", err);
        id<MTLComputePipelineState> pso_ipost    = make_pso(dev, lib_p5, "p5_turbo2_postcand_soa128", err);
        id<MTLComputePipelineState> pso_unpack   = make_pso(dev, lib_p6, "p6_unpack_turbo_soa128_bf16", err);
        id<MTLComputePipelineState> pso_flush    = make_pso(dev, lib_flush, "tb2_slc_flush_u64", err);
        if (!pso_kv_pack || !pso_append || !pso_idx_pack || !pso_dec || !pso_ver ||
            !pso_iscore || !pso_ihist || !pso_ipost || !pso_unpack || !pso_flush) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }

        // Convert real BF16 inputs
        std::vector<uint16_t> comp_nw_bf(512), idx_knw_bf(128), kv_bf(128 * 512), idx_k_bf(128 * 128), q_bf(64 * 512), idx_q_bf(32 * 128);
        for (size_t i = 0; i < 512; ++i) comp_nw_bf[i] = f32_to_bf16_rne(comp_nw_f32[i]);
        for (size_t i = 0; i < 128; ++i) idx_knw_bf[i] = f32_to_bf16_rne(idx_knw_f32[i]);
        for (size_t i = 0; i < kv_bf.size(); ++i) kv_bf[i] = f32_to_bf16_rne(kv_rows_f32[i]);
        for (size_t i = 0; i < idx_k_bf.size(); ++i) idx_k_bf[i] = f32_to_bf16_rne(idx_k_f32[i]);
        for (size_t i = 0; i < q_bf.size(); ++i) q_bf[i] = f32_to_bf16_rne(q_rows_f32[i]);
        for (size_t i = 0; i < idx_q_bf.size(); ++i) idx_q_bf[i] = f32_to_bf16_rne(idx_q_f32[i]);

        // Build V41InlineRopeParams (10K vs 160K/40K YaRN -- distinct frequencies)
        V41InlineRopeParams rp{};
        rp.rope_theta = 10000.0f;
        rp.compress_rope_theta = 160000.0f;
        rp.rope_factor = 16.0f;
        rp.beta_fast = 32.0f;
        rp.beta_slow = 1.0f;
        rp.original_seq_len = 65536u;
        rp.rope_mode = kRopeModeInlineYarn;
        for (uint32_t i = 0u; i < kRopePairs; ++i) {
            rp.inv_freq_10k[i]  = std::pow(10000.0f,  -float(2u * i) / 64.0f);
            rp.inv_freq_comp[i] = std::pow(160000.0f, -float(2u * i) / 64.0f);
        }

        std::vector<int32_t> pos_128(128);
        std::vector<uint16_t> dest_slot(128, 0u);
        std::vector<uint32_t> dest_cidx(128);
        for (uint32_t i = 0u; i < 128u; ++i) {
            pos_128[i] = int32_t(1024u + i * 2u);
            dest_cidx[i] = i;
        }
        std::vector<int32_t> pt_data(size_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq, -1);
        pt_data[0] = 0; // kv_src_idx=0, slot=0, lpage=0 -> physical page 0

        std::vector<id<MTLBuffer>> all_bufs;
        auto abuf = [&](uint64_t bytes, const void* init_data = nullptr) -> id<MTLBuffer> {
            id<MTLBuffer> b = alloc_buf(dev, bytes, init_data);
            if (b != nil) all_bufs.push_back(b);
            return b;
        };

        id<MTLBuffer> b_kv_in     = abuf(kv_bf.size() * 2, kv_bf.data());
        id<MTLBuffer> b_comp_nw   = abuf(comp_nw_bf.size() * 2, comp_nw_bf.data());
        id<MTLBuffer> b_latent    = abuf(128 * 512 * 2);
        id<MTLBuffer> b_rope      = abuf(sizeof(rp), &rp);
        id<MTLBuffer> b_pos       = abuf(pos_128.size() * 4, pos_128.data());
        id<MTLBuffer> b_dslot     = abuf(dest_slot.size() * 2, dest_slot.data());
        id<MTLBuffer> b_dcidx     = abuf(dest_cidx.size() * 4, dest_cidx.data());
        id<MTLBuffer> b_pt        = abuf(pt_data.size() * 4, pt_data.data());
        id<MTLBuffer> b_norm_out  = abuf(128 * 2);
        id<MTLBuffer> b_q         = abuf(q_bf.size() * 2, q_bf.data());
        id<MTLBuffer> b_sink      = abuf(64 * 4, attn_sink.data());
        std::vector<int32_t> slot_pos(kMaxBatch, 2048);
        std::vector<uint16_t> act_slot(1, 0u);
        std::vector<int32_t> topk(512, -1);
        for (uint32_t i = 0u; i < 128u; ++i) topk[i] = int32_t(i);
        id<MTLBuffer> b_slot_pos  = abuf(slot_pos.size() * 4, slot_pos.data());
        id<MTLBuffer> b_act_slot  = abuf(2, act_slot.data());
        id<MTLBuffer> b_topk      = abuf(topk.size() * 4, topk.data());
        id<MTLBuffer> b_win_ring  = abuf(uint64_t(kNumLayers) * kMaxBatch * kWinSize * kWinRowBytes);
        id<MTLBuffer> b_win_new   = abuf(kWinRowBytes);
        id<MTLBuffer> b_out_bf    = abuf(64 * 512 * 2);
        id<MTLBuffer> b_out_bf2   = abuf(64 * 512 * 2);
        id<MTLBuffer> b_unpack    = abuf(128 * 512 * 2);

        // Populate window slot 0 with synthetic non-zero E4M3FN bytes (0x38..0x3B, ~1.0..1.375)
        // and UE8M0 scale byte 127 (scale = 1.0); slot_pos=2048 visits wslot=0 at k=127.
        {
            uint8_t* w = reinterpret_cast<uint8_t*>(b_win_ring.contents);
            for (uint32_t g = 0u; g < 16u; ++g) w[512u + g] = 127u;
            for (uint32_t j = 0u; j < 512u; ++j) w[j] = uint8_t(0x38u + (j & 3u));
            uint8_t* wn = reinterpret_cast<uint8_t*>(b_win_new.contents);
            for (uint32_t g = 0u; g < 16u; ++g) wn[512u + g] = 127u;
            for (uint32_t j = 0u; j < 512u; ++j) wn[j] = uint8_t(0x38u + ((j + 1u) & 3u));
        }

        // Dispatch Kernels 1, 2, 9, 4 for BOTH TQ3 and TQ2-unbiased with independent CPU parity checks.
        double max_kv_pack_norm_err_tq3 = 0.0, max_kv_pack_norm_err_tq2 = 0.0;
        double max_kv_byte_mismatch_frac_tq3 = 0.0, max_kv_byte_mismatch_frac_tq2 = 0.0;
        double max_unpack_err_tq3 = 0.0, max_unpack_err_tq2 = 0.0;
        double max_unpack_vs_cpupack_tq3 = 0.0, max_unpack_vs_cpupack_tq2 = 0.0;
        double max_dec_b1_abs = 0.0, max_dec_b2_abs = 0.0;
        double max_dec_b1_err_tq3 = 0.0, max_dec_b2_err_tq3 = 0.0;
        double max_dec_b1_err_tq2 = 0.0, max_dec_b2_err_tq2 = 0.0;

        id<MTLBuffer> b_kv_slab_tq3 = abuf(kKvTurbo3SoaPageBytes);
        id<MTLBuffer> b_kv_slab_tq2 = abuf(kKvTurbo2SoaPageBytes);
        std::vector<float> cpu_kv_rot_tq3(128 * 512), cpu_kv_rot_tq2(128 * 512);
        std::vector<float> gpu_kv_rot_tq3(128 * 512), gpu_kv_rot_tq2(128 * 512);

        for (uint32_t codec : {kKvCodecTurboLloyd3Bit, kKvCodecTurboLloyd2BitUnbiased}) {
            const uint32_t data_rb = v41_kv_data_row_bytes_for_codec(uint8_t(codec));
            id<MTLBuffer> b_pk = abuf(128ULL * data_rb);
            id<MTLBuffer> b_slab = (codec == kKvCodecTurboLloyd3Bit) ? b_kv_slab_tq3 : b_kv_slab_tq2;
            std::vector<float>& cpu_rot = (codec == kKvCodecTurboLloyd3Bit) ? cpu_kv_rot_tq3 : cpu_kv_rot_tq2;
            std::vector<float>& gpu_rot = (codec == kKvCodecTurboLloyd3Bit) ? gpu_kv_rot_tq3 : gpu_kv_rot_tq2;

            // (1) v41_p1_comp_norm_rope_pack_turbo
            V41TurboKvPackArgs pa{};
            pa.in_ptr = b_kv_in.gpuAddress;
            pa.norm_w_ptr = b_comp_nw.gpuAddress;
            pa.cos_ptr = b_rope.gpuAddress;
            pa.pos_ptr = b_pos.gpuAddress;
            pa.latent_ptr = b_latent.gpuAddress;
            pa.out_data_ptr = b_pk.gpuAddress;
            pa.out_norm_ptr = b_norm_out.gpuAddress;
            pa.C = 128u;
            pa.flags = 2u; // inline YaRN, BF16 input, real comp_norm_w + RoPE
            pa.codec_mode = codec;
            pa.norm_eps = 1e-6f;
            if (!dispatch_sync(queue, pso_kv_pack, all_bufs, &pa, sizeof(pa), MTLSizeMake(128, 1, 1), MTLSizeMake(128, 1, 1), nullptr, &err)) {
                write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
                return 1;
            }

            // (2) v41_p1_append_soa128_pages
            V41TurboAppendSoaArgs aa{};
            aa.data_in_ptr = b_pk.gpuAddress;
            aa.norm_in_ptr = b_norm_out.gpuAddress;
            aa.slabs[0] = b_slab.gpuAddress;
            aa.page_table_ptr = b_pt.gpuAddress;
            aa.dest_slot_ptr = b_dslot.gpuAddress;
            aa.dest_cidx_ptr = b_dcidx.gpuAddress;
            aa.C = 128u;
            aa.kv_src_idx = 0u;
            aa.data_row_bytes = data_rb;
            aa.max_slabs = 16u;
            aa.slab_shift = 0u;
            aa.slab_mask = 0u;
            aa.n_pages_cap = 1u;
            if (!dispatch_sync(queue, pso_append, all_bufs, &aa, sizeof(aa), MTLSizeMake(128, 1, 1), MTLSizeMake(64, 1, 1), nullptr, &err)) {
                write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
                return 1;
            }

            // (9) p6_unpack_turbo_soa128_bf16
            V41TurboUnpackSoaArgs ua{};
            ua.kv_slabs[0] = b_slab.gpuAddress;
            ua.page_table_ptr = b_pt.gpuAddress;
            ua.out_bf_ptr = b_unpack.gpuAddress;
            ua.num_rows = 128u;
            ua.slot_id = 0u;
            ua.kv_src_idx = 0u;
            ua.kv_slab_shift = 0u;
            ua.kv_slab_mask = 0u;
            ua.n_kv_pages_cap = 1u;
            ua.kv_codec_mode = codec;
            if (!dispatch_sync(queue, pso_unpack, all_bufs, &ua, sizeof(ua), MTLSizeMake(128, 1, 1), MTLSizeMake(32, 1, 1), nullptr, &err)) {
                write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
                return 1;
            }

            // Independent CPU pack reference + SoA-128 append verification + GPU unpack verification
            const uint8_t* sb = reinterpret_cast<const uint8_t*>(b_slab.contents);
            const uint16_t* ub = reinterpret_cast<const uint16_t*>(b_unpack.contents);
            double max_norm_e = 0.0, max_u_e = 0.0, max_u_cpu_e = 0.0;
            uint64_t byte_mismatches = 0ULL;
            const uint64_t total_data_bytes = 128ULL * uint64_t(data_rb);
            std::vector<uint8_t> cpu_row_bytes(data_rb);
            for (uint32_t r = 0u; r < 128u; ++r) {
                uint16_t cpu_nbits = 0u;
                cpu_kv_norm_rope_pack_turbo(
                    kv_bf.data() + size_t(r) * 512u,
                    comp_nw_bf.data(),
                    pos_128[r],
                    rp,
                    codec,
                    cpu_row_bytes.data(),
                    cpu_nbits,
                    cpu_rot.data() + size_t(r) * 512u);

                const uint8_t* drow = sb + v41_soa128_data_offset(0u, r, data_rb);
                uint16_t gpu_nbits = 0u;
                std::memcpy(&gpu_nbits, sb + v41_soa128_norm_offset(0u, r, data_rb), 2u);
                const float nf_g = fp16_bits_to_f32(gpu_nbits);
                const float nf_c = fp16_bits_to_f32(cpu_nbits);
                max_norm_e = std::max(max_norm_e, double(std::fabs(nf_g - nf_c)));
                for (uint32_t bi = 0u; bi < data_rb; ++bi) {
                    if (drow[bi] != cpu_row_bytes[bi]) ++byte_mismatches;
                }

                // Unpack GPU slab on CPU (exact unpack kernel parity) AND compare vs independent CPU pack!
                cpu_unpack_kv_row_rot(drow, nf_g, codec, gpu_rot.data() + size_t(r) * 512u);
                for (uint32_t c = 0u; c < 512u; ++c) {
                    const float gpu_v = bf16_to_f32(ub[size_t(r) * 512u + c]);
                    const float ref_g_v = bf16_to_f32(f32_to_bf16_rne(gpu_rot[size_t(r) * 512u + c]));
                    const float ref_c_v = bf16_to_f32(f32_to_bf16_rne(cpu_rot[size_t(r) * 512u + c]));
                    max_u_e = std::max(max_u_e, double(std::fabs(gpu_v - ref_g_v)));
                    max_u_cpu_e = std::max(max_u_cpu_e, double(std::fabs(gpu_v - ref_c_v)));
                }
            }
            const double mm_frac = double(byte_mismatches) / double(total_data_bytes);
            if (codec == kKvCodecTurboLloyd3Bit) {
                max_kv_pack_norm_err_tq3 = max_norm_e;
                max_kv_byte_mismatch_frac_tq3 = mm_frac;
                max_unpack_err_tq3 = max_u_e;
                max_unpack_vs_cpupack_tq3 = max_u_cpu_e;
            } else {
                max_kv_pack_norm_err_tq2 = max_norm_e;
                max_kv_byte_mismatch_frac_tq2 = mm_frac;
                max_unpack_err_tq2 = max_u_e;
                max_unpack_vs_cpupack_tq2 = max_u_cpu_e;
            }

            // (4) v41_p2_turbo_rotated_decode_attn (B1 & B2) vs independent CPU reference
            for (uint32_t rot_mode : {kKvRotAttnB1SplitSoftmax, kKvRotAttnB2WoaAbsorbed}) {
                V41TurboDecodeAttnArgs da{};
                da.Q_ptr = b_q.gpuAddress;
                da.win_ring_ptr = b_win_ring.gpuAddress;
                da.kv_slabs[0] = b_slab.gpuAddress;
                da.page_table_ptr = b_pt.gpuAddress;
                da.topk_idx_ptr = b_topk.gpuAddress;
                da.slot_pos_ptr = b_slot_pos.gpuAddress;
                da.active_slots_ptr = b_act_slot.gpuAddress;
                da.attn_sink_ptr = b_sink.gpuAddress;
                da.rope_cos_ptr = b_rope.gpuAddress;
                da.out_bf_ptr = (rot_mode == 0u) ? b_out_bf.gpuAddress : b_out_bf2.gpuAddress;
                da.B = 1u; da.layer_idx = 0u; da.kv_src_idx = 0u; da.ratio = 2u;
                da.do_epilogue = 0u; da.kv_slab_shift = 0u; da.kv_slab_mask = 0u;
                da.n_kv_pages_cap = 1u; da.rope_mode = kRopeModeInlineYarn;
                da.force_yarn_rope = 1u; da.kv_codec_mode = codec; da.kv_rot_mode = rot_mode;
                if (!dispatch_sync(queue, pso_dec, all_bufs, &da, sizeof(da), MTLSizeMake(1, 64, 1), MTLSizeMake(32, 1, 1), nullptr, &err)) {
                    write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
                    return 1;
                }
                const uint16_t* ob = reinterpret_cast<const uint16_t*>((rot_mode == 0u) ? b_out_bf.contents : b_out_bf2.contents);
                const uint8_t* win_cpu = reinterpret_cast<const uint8_t*>(b_win_ring.contents);
                double mx = 0.0, max_err = 0.0;
                float cpu_o[512];
                for (uint32_t h = 0u; h < 64u; ++h) {
                    cpu_turbo_decode_attn(q_bf.data(), win_cpu, gpu_rot, attn_sink.data(), 2048, 2u, rot_mode, h, cpu_o);
                    for (uint32_t c = 0u; c < 512u; ++c) {
                        const float fv = bf16_to_f32(ob[size_t(h) * 512u + c]);
                        if (!std::isfinite(fv)) {
                            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"non-finite decode attn output\"}", 1);
                            return 1;
                        }
                        mx = std::max(mx, double(std::fabs(fv)));
                        max_err = std::max(max_err, double(std::fabs(fv - cpu_o[c])));
                    }
                }
                if (codec == kKvCodecTurboLloyd3Bit) {
                    if (rot_mode == 0u) { max_dec_b1_abs = mx; max_dec_b1_err_tq3 = max_err; }
                    else { max_dec_b2_abs = mx; max_dec_b2_err_tq3 = max_err; }
                } else {
                    if (rot_mode == 0u) max_dec_b1_err_tq2 = max_err;
                    else max_dec_b2_err_tq2 = max_err;
                }
            }
        }

        // (5) v41_p2_turbo_rotated_verify_attn:
        //   (a) unquantized do_epilogue=0 parity vs CPU for B1 (ratio=0) and B2 (ratio=2)
        //   (b) do_epilogue=1 force_yarn_rope=1 vs 0 (has_pooled=false && ratio=0) -> force_yarn_diff > 0!
        std::vector<uint32_t> seq_off(1, 0u), seq_len(1, 1u);
        id<MTLBuffer> b_soff = abuf(4, seq_off.data());
        id<MTLBuffer> b_slen = abuf(4, seq_len.data());
        id<MTLBuffer> b_ver_yarn = abuf(64 * 512 * 2);
        id<MTLBuffer> b_ver_10k  = abuf(64 * 512 * 2);
        id<MTLBuffer> b_ver_b2   = abuf(64 * 512 * 2);
        id<MTLBuffer> b_ver_b1_raw = abuf(64 * 512 * 2);
        id<MTLBuffer> b_ver_b2_raw = abuf(64 * 512 * 2);
        auto run_ver = [&](uint32_t ratio_v, uint32_t force_y, uint32_t rot_m, uint32_t do_epi, id<MTLBuffer> dst) -> bool {
            V41TurboVerifyAttnArgs va{};
            va.Q_ptr = b_q.gpuAddress;
            va.win_ring_ptr = b_win_ring.gpuAddress;
            va.win_new_ptr = b_win_new.gpuAddress;
            va.kv_slabs[0] = b_kv_slab_tq3.gpuAddress;
            va.page_table_ptr = b_pt.gpuAddress;
            va.topk_idx_ptr = b_topk.gpuAddress;
            va.slot_pos_ptr = b_slot_pos.gpuAddress;
            va.active_slots_ptr = b_act_slot.gpuAddress;
            va.seq_offsets_ptr = b_soff.gpuAddress;
            va.seq_lens_ptr = b_slen.gpuAddress;
            va.attn_sink_ptr = b_sink.gpuAddress;
            va.rope_cos_ptr = b_rope.gpuAddress;
            va.out_bf_ptr = dst.gpuAddress;
            va.B = 1u; va.total_q = 1u; va.R_uniform = 1u; va.layer_idx = 0u; va.kv_src_idx = 0u;
            va.ratio = ratio_v; va.do_epilogue = do_epi; va.kv_slab_shift = 0u; va.kv_slab_mask = 0u;
            va.n_kv_pages_cap = 1u; va.kv_codec_mode = kKvCodecTurboLloyd3Bit;
            va.kv_rot_mode = rot_m; va.is_tree = 0u; va.has_staged_kv = 0u;
            va.force_yarn_rope = force_y;
            return dispatch_sync(queue, pso_ver, all_bufs, &va, sizeof(va), MTLSizeMake(1, 64, 1), MTLSizeMake(32, 1, 1), nullptr, &err);
        };
        if (!run_ver(0u, 1u, kKvRotAttnB1SplitSoftmax, 1u, b_ver_yarn) ||
            !run_ver(0u, 0u, kKvRotAttnB1SplitSoftmax, 1u, b_ver_10k) ||
            !run_ver(2u, 1u, kKvRotAttnB2WoaAbsorbed, 1u, b_ver_b2) ||
            !run_ver(0u, 1u, kKvRotAttnB1SplitSoftmax, 0u, b_ver_b1_raw) ||
            !run_ver(2u, 1u, kKvRotAttnB2WoaAbsorbed, 0u, b_ver_b2_raw)) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }
        // Build combined window ring view for verify (slot_pos=2048 -> start_pos=2049, win_new written at wslot 2049&127=1)
        std::vector<uint8_t> win_ver_cpu(kWinSize * kWinRowBytes);
        std::memcpy(win_ver_cpu.data(), b_win_ring.contents, win_ver_cpu.size());
        std::memcpy(win_ver_cpu.data() + uint64_t(2049u & (kWinSize - 1u)) * kWinRowBytes, b_win_new.contents, kWinRowBytes);
        double max_ver_b1_err = 0.0, max_ver_b2_err = 0.0, max_ver_abs = 0.0;
        {
            const uint16_t* v1r = reinterpret_cast<const uint16_t*>(b_ver_b1_raw.contents);
            const uint16_t* v2r = reinterpret_cast<const uint16_t*>(b_ver_b2_raw.contents);
            float cpu_o1[512], cpu_o2[512];
            for (uint32_t h = 0u; h < 64u; ++h) {
                // pos_q=2049 -> win_len=128 ending at 2049 (includes old slot 0 and new slot 1)
                cpu_turbo_decode_attn(q_bf.data(), win_ver_cpu.data(), gpu_kv_rot_tq3, attn_sink.data(), 2049, 0u, kKvRotAttnB1SplitSoftmax, h, cpu_o1);
                cpu_turbo_decode_attn(q_bf.data(), win_ver_cpu.data(), gpu_kv_rot_tq3, attn_sink.data(), 2049, 2u, kKvRotAttnB2WoaAbsorbed, h, cpu_o2);
                for (uint32_t c = 0u; c < 512u; ++c) {
                    const float g1 = bf16_to_f32(v1r[size_t(h) * 512u + c]);
                    const float g2 = bf16_to_f32(v2r[size_t(h) * 512u + c]);
                    if (!std::isfinite(g1) || !std::isfinite(g2)) {
                        write_json_and_return(out_json, "{\"ok\":false,\"error\":\"non-finite verify raw output\"}", 1);
                        return 1;
                    }
                    max_ver_abs = std::max(max_ver_abs, double(std::fabs(g2)));
                    max_ver_b1_err = std::max(max_ver_b1_err, double(std::fabs(g1 - cpu_o1[c])));
                    max_ver_b2_err = std::max(max_ver_b2_err, double(std::fabs(g2 - cpu_o2[c])));
                }
            }
        }
        double force_yarn_diff = 0.0;
        const uint16_t* vy = reinterpret_cast<const uint16_t*>(b_ver_yarn.contents);
        const uint16_t* v10 = reinterpret_cast<const uint16_t*>(b_ver_10k.contents);
        const uint16_t* vb2 = reinterpret_cast<const uint16_t*>(b_ver_b2.contents);
        for (size_t i = 0; i < 64u * 512u; ++i) {
            const float fy = bf16_to_f32(vy[i]), f10 = bf16_to_f32(v10[i]), f2 = bf16_to_f32(vb2[i]);
            if (!std::isfinite(fy) || !std::isfinite(f10) || !std::isfinite(f2)) {
                write_json_and_return(out_json, "{\"ok\":false,\"error\":\"non-finite verify attn output\"}", 1);
                return 1;
            }
            force_yarn_diff = std::max(force_yarn_diff, double(std::fabs(fy - f10)));
        }

        // (3) v41_p1_idx_k_norm_rope_pack_turbo2 + append into Idx SoA-128 slab + independent CPU parity
        id<MTLBuffer> b_ik_in   = abuf(idx_k_bf.size() * 2, idx_k_bf.data());
        id<MTLBuffer> b_ik_nw   = abuf(idx_knw_bf.size() * 2, idx_knw_bf.data());
        id<MTLBuffer> b_ik_data = abuf(128ULL * kIdxTurbo2DataRowBytes);
        id<MTLBuffer> b_ik_norm = abuf(128ULL * 2ULL);
        id<MTLBuffer> b_ik_slab = abuf(kIdxTurbo2SoaPageBytes);
        V41TurboIdxPackArgs ipa{};
        ipa.k_in_ptr = b_ik_in.gpuAddress;
        ipa.k_nw_ptr = b_ik_nw.gpuAddress;
        ipa.cos_ptr = b_rope.gpuAddress;
        ipa.pos_ptr = b_pos.gpuAddress;
        ipa.out_data_ptr = b_ik_data.gpuAddress;
        ipa.out_norm_ptr = b_ik_norm.gpuAddress;
        ipa.C = 128u; ipa.flags = 0u; ipa.norm_eps = 1e-6f;
        if (!dispatch_sync(queue, pso_idx_pack, all_bufs, &ipa, sizeof(ipa), MTLSizeMake(128, 1, 1), MTLSizeMake(128, 1, 1), nullptr, &err)) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }
        V41TurboAppendSoaArgs iaa{};
        iaa.data_in_ptr = b_ik_data.gpuAddress;
        iaa.norm_in_ptr = b_ik_norm.gpuAddress;
        iaa.slabs[0] = b_ik_slab.gpuAddress;
        iaa.page_table_ptr = b_pt.gpuAddress;
        iaa.dest_slot_ptr = b_dslot.gpuAddress;
        iaa.dest_cidx_ptr = b_dcidx.gpuAddress;
        iaa.C = 128u; iaa.kv_src_idx = 0u;
        iaa.data_row_bytes = kIdxTurbo2DataRowBytes;
        iaa.max_slabs = 8u; iaa.slab_shift = 0u; iaa.slab_mask = 0u; iaa.n_pages_cap = 1u;
        if (!dispatch_sync(queue, pso_append, all_bufs, &iaa, sizeof(iaa), MTLSizeMake(128, 1, 1), MTLSizeMake(64, 1, 1), nullptr, &err)) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }
        double max_idx_pack_norm_err = 0.0;
        uint64_t idx_byte_mismatches = 0ULL;
        std::vector<float> gpu_idx_rot(128 * 128);
        {
            const uint8_t* isb = reinterpret_cast<const uint8_t*>(b_ik_slab.contents);
            uint8_t cpu_id[32];
            float cpu_irot[128];
            for (uint32_t r = 0u; r < 128u; ++r) {
                uint16_t cpu_nbits = 0u;
                cpu_idx_k_norm_rope_pack_turbo2(
                    idx_k_bf.data() + size_t(r) * 128u,
                    idx_knw_bf.data(),
                    pos_128[r],
                    rp,
                    cpu_id,
                    cpu_nbits,
                    cpu_irot);
                const uint8_t* drow = isb + v41_soa128_data_offset(0u, r, kIdxTurbo2DataRowBytes);
                uint16_t gpu_nbits = 0u;
                std::memcpy(&gpu_nbits, isb + v41_soa128_norm_offset(0u, r, kIdxTurbo2DataRowBytes), 2u);
                const float nf_g = fp16_bits_to_f32(gpu_nbits);
                const float nf_c = fp16_bits_to_f32(cpu_nbits);
                max_idx_pack_norm_err = std::max(max_idx_pack_norm_err, double(std::fabs(nf_g - nf_c)));
                for (uint32_t bi = 0u; bi < 32u; ++bi) {
                    if (drow[bi] != cpu_id[bi]) ++idx_byte_mismatches;
                }
                const uint32_t* du = reinterpret_cast<const uint32_t*>(drow);
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    for (uint32_t lane = 0u; lane < 32u; ++lane) {
                        const uint32_t w = du[rr * 2u + ((lane < 16u) ? 0u : 1u)];
                        const uint32_t c = (w >> ((lane & 15u) * 2u)) & 3u;
                        gpu_idx_rot[size_t(r) * 128u + rr * 32u + lane] = kTurbo2Lut128[c] * nf_g;
                    }
                }
            }
        }
        const double idx_byte_mismatch_frac = double(idx_byte_mismatches) / double(128u * 32u);

        // (6) p5_turbo2_score_soa128 & (7) p5_turbo2_build_hist_bmax (causal vis_b = 75!)
        const uint32_t vis_b = 75u;
        std::vector<int32_t> vis_vec(1, int32_t(vis_b));
        std::vector<int32_t> blk_vec(16);
        for (int i = 0; i < 16; ++i) blk_vec[i] = i; // covers keys 0..127 (75..127 MUST be masked 0x007F!)
        id<MTLBuffer> b_iq    = abuf(idx_q_bf.size() * 2, idx_q_bf.data());
        id<MTLBuffer> b_iw    = abuf(idx_w_f32.size() * 4, idx_w_f32.data());
        id<MTLBuffer> b_vis   = abuf(4, vis_vec.data());
        id<MTLBuffer> b_sc    = abuf(128 * 2);
        id<MTLBuffer> b_hist  = abuf(256 * 4);
        id<MTLBuffer> b_bhist = abuf(256 * 4);
        id<MTLBuffer> b_bmax  = abuf(16 * 2);
        id<MTLBuffer> b_blks  = abuf(blk_vec.size() * 4, blk_vec.data());
        id<MTLBuffer> b_pc_sc = abuf(128 * 2);

        V41TurboIdxScoreArgs isa{};
        isa.q_ptr = b_iq.gpuAddress;
        isa.w_ptr = b_iw.gpuAddress;
        isa.idx_slabs[0] = b_ik_slab.gpuAddress;
        isa.page_table_ptr = b_pt.gpuAddress;
        isa.active_slots_ptr = b_act_slot.gpuAddress;
        isa.out_scores_u16 = b_sc.gpuAddress;
        isa.vis_per_req_ptr = b_vis.gpuAddress;
        isa.bmax_u16_ptr = b_bmax.gpuAddress;
        isa.split_hist_ptr = b_hist.gpuAddress;
        isa.split_bhist_ptr = b_bhist.gpuAddress;
        isa.block_idx_ptr = b_blks.gpuAddress;
        isa.B = 1u; isa.P = 128u; isa.P_stride = 128u; isa.kv_src_idx = 0u;
        isa.idx_slab_shift = 0u; isa.idx_slab_mask = 0u; isa.n_idx_pages_cap = 1u;
        isa.paged = 1u; isa.unbiased = 0u; isa.force_latest = 1u; isa.do_blocks = 1u; isa.n_blks = 16u;

        if (!dispatch_sync(queue, pso_iscore, all_bufs, &isa, sizeof(isa), MTLSizeMake(4, 1, 1), MTLSizeMake(32, 1, 1), nullptr, &err) ||
            !dispatch_sync(queue, pso_ihist,  all_bufs, &isa, sizeof(isa), MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), nullptr, &err)) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }
        uint32_t hist_sum = 0u;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(b_hist.contents);
        for (uint32_t i = 0u; i < 256u; ++i) hist_sum += hp[i];
        const uint16_t latest_bmax = reinterpret_cast<const uint16_t*>(b_bmax.contents)[(vis_b - 1u) >> 3];

        // CPU reference score for p5_turbo2_score_soa128 & p5_turbo2_postcand_soa128
        std::vector<float> cpu_iscore(vis_b, 0.0f);
        for (uint32_t h = 0u; h < 32u; ++h) {
            double qh[128];
            for (uint32_t d = 0u; d < 128u; ++d) qh[d] = double(bf16_to_f32(idx_q_bf[size_t(h) * 128u + d]));
            cpu_rht128_fwd_f64(qh);
            const float wh = idx_w_f32[h];
            for (uint32_t k = 0u; k < vis_b; ++k) {
                double dp = 0.0;
                const float* kr = gpu_idx_rot.data() + size_t(k) * 128u;
                for (uint32_t d = 0u; d < 128u; ++d) dp += qh[d] * double(kr[d]);
                const float s_bf = f32_round_bf16(float(dp));
                const float relu_s = std::isnan(s_bf) ? s_bf : std::max(s_bf, 0.0f);
                cpu_iscore[k] += f32_round_bf16(relu_s * wh);
            }
        }
        const uint16_t* sc_gpu_u16 = reinterpret_cast<const uint16_t*>(b_sc.contents);
        double max_iscore_err = 0.0;
        uint32_t iscore_nonzero = 0u;
        std::vector<float> gpu_iscore_f32(vis_b, 0.0f);
        for (uint32_t k = 0u; k < vis_b; ++k) {
            const float gv = bf16_ord_to_f32(sc_gpu_u16[k]);
            gpu_iscore_f32[k] = gv;
            if (gv != 0.0f) ++iscore_nonzero;
            const float cv = bf16_ord_to_f32(bf16_ord_exact_cpu(f32_to_bf16_rne(cpu_iscore[k])));
            max_iscore_err = std::max(max_iscore_err, double(std::fabs(gv - cv)));
        }

        // (8) p5_turbo2_postcand_soa128 with vis_per_req_ptr=75: keys >= 75 MUST be 0x007F!
        isa.out_scores_u16 = b_pc_sc.gpuAddress;
        if (!dispatch_sync(queue, pso_ipost, all_bufs, &isa, sizeof(isa), MTLSizeMake(4, 1, 1), MTLSizeMake(32, 1, 1), nullptr, &err)) {
            write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
            return 1;
        }
        const uint16_t* pc = reinterpret_cast<const uint16_t*>(b_pc_sc.contents);
        uint32_t oob_violations = 0u, valid_finite = 0u;
        double max_ipost_err = 0.0;
        for (uint32_t k = 0u; k < 128u; ++k) {
            if (k >= vis_b) {
                if (pc[k] != 0x007Fu) ++oob_violations;
            } else {
                const float sv = bf16_ord_to_f32(pc[k]);
                if (std::isfinite(sv)) ++valid_finite;
                const float cv = bf16_ord_to_f32(bf16_ord_exact_cpu(f32_to_bf16_rne(cpu_iscore[k])));
                max_ipost_err = std::max(max_ipost_err, double(std::fabs(sv - cv)));
            }
        }

        // Randomized interleaved cold-SLC (128 MiB GPU flush) A/B timing: B1 vs B2 decode attn
        id<MTLBuffer> b_flush = alloc_buf(dev, kSlcFlushBytes);
        std::vector<int> arms = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
        std::mt19937 rng(20261225u);
        std::shuffle(arms.begin(), arms.end(), rng);
        double b1_sum_ms = 0.0, b2_sum_ms = 0.0;
        int b1_n = 0, b2_n = 0;
        for (size_t t = 0; t < arms.size(); ++t) {
            if (!flush_slc_gpu(queue, pso_flush, b_flush, uint32_t(t + 1u), err)) {
                write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
                return 1;
            }
            V41TurboDecodeAttnArgs da{};
            da.Q_ptr = b_q.gpuAddress; da.win_ring_ptr = b_win_ring.gpuAddress;
            da.kv_slabs[0] = b_kv_slab_tq3.gpuAddress; da.page_table_ptr = b_pt.gpuAddress;
            da.topk_idx_ptr = b_topk.gpuAddress; da.slot_pos_ptr = b_slot_pos.gpuAddress;
            da.active_slots_ptr = b_act_slot.gpuAddress; da.attn_sink_ptr = b_sink.gpuAddress;
            da.rope_cos_ptr = b_rope.gpuAddress; da.out_bf_ptr = b_out_bf.gpuAddress;
            da.B = 1u; da.layer_idx = 0u; da.kv_src_idx = 0u; da.ratio = 2u;
            da.do_epilogue = 0u; da.kv_slab_shift = 0u; da.kv_slab_mask = 0u;
            da.n_kv_pages_cap = 1u; da.rope_mode = kRopeModeInlineYarn;
            da.force_yarn_rope = 1u; da.kv_codec_mode = kKvCodecTurboLloyd3Bit;
            da.kv_rot_mode = uint32_t(arms[t]);
            double gms = 0.0;
            if (!dispatch_sync(queue, pso_dec, all_bufs, &da, sizeof(da), MTLSizeMake(1, 64, 1), MTLSizeMake(32, 1, 1), &gms, &err)) {
                write_json_and_return(out_json, "{\"ok\":false,\"error\":\"" + err + "\"}", 1);
                return 1;
            }
            if (arms[t] == 0) { b1_sum_ms += gms; ++b1_n; }
            else { b2_sum_ms += gms; ++b2_n; }
        }

        // Strict end-to-end assertions across ALL 9 kernels
        const bool ok =
            (max_kv_pack_norm_err_tq3 <= 1e-2) && (max_kv_pack_norm_err_tq2 <= 1e-2) &&
            (max_kv_byte_mismatch_frac_tq3 <= 0.02) && (max_kv_byte_mismatch_frac_tq2 <= 0.02) &&
            (max_unpack_err_tq3 <= 1e-4) && (max_unpack_err_tq2 <= 1e-4) &&
            (max_unpack_vs_cpupack_tq3 <= 0.05) && (max_unpack_vs_cpupack_tq2 <= 0.05) &&
            (max_idx_pack_norm_err <= 1e-2) && (idx_byte_mismatch_frac <= 0.02) &&
            (max_dec_b1_abs > 0.0) && (max_dec_b2_abs > 0.0) &&
            (max_dec_b1_err_tq3 <= 2e-2) && (max_dec_b2_err_tq3 <= 2e-2) &&
            (max_dec_b1_err_tq2 <= 2e-2) && (max_dec_b2_err_tq2 <= 2e-2) &&
            (max_ver_abs > 0.0) && (max_ver_b1_err <= 2e-2) && (max_ver_b2_err <= 2e-2) &&
            (force_yarn_diff > 0.0) &&
            (max_iscore_err <= 2e-2) && (max_ipost_err <= 2e-2) && (iscore_nonzero > 0u) &&
            (oob_violations == 0u) && (valid_finite == vis_b) &&
            (hist_sum == vis_b) && (latest_bmax == 0xFF80u);

        std::string scores_json = "[";
        for (uint32_t k = 0u; k < vis_b; ++k) {
            if (k > 0u) scores_json += ",";
            char sb_tmp[32];
            std::snprintf(sb_tmp, sizeof(sb_tmp), "%.8g", gpu_iscore_f32[k]);
            scores_json += sb_tmp;
        }
        scores_json += "]";

        char json_buf[2048];
        std::snprintf(
            json_buf, sizeof(json_buf),
            "{\"ok\":%s,\"device\":\"%s\",\"kernels_dispatched\":9,"
            "\"max_kv_pack_norm_err_tq3\":%.6f,\"max_kv_pack_norm_err_tq2\":%.6f,"
            "\"max_kv_byte_mismatch_frac_tq3\":%.6f,\"max_kv_byte_mismatch_frac_tq2\":%.6f,"
            "\"max_unpack_err_tq3\":%.8f,\"max_unpack_err_tq2\":%.8f,"
            "\"max_unpack_vs_cpupack_tq3\":%.6f,\"max_unpack_vs_cpupack_tq2\":%.6f,"
            "\"max_idx_pack_norm_err\":%.6f,\"idx_byte_mismatch_frac\":%.6f,"
            "\"max_dec_b1_abs\":%.6f,\"max_dec_b2_abs\":%.6f,"
            "\"max_dec_b1_err_tq3\":%.6f,\"max_dec_b2_err_tq3\":%.6f,"
            "\"max_dec_b1_err_tq2\":%.6f,\"max_dec_b2_err_tq2\":%.6f,"
            "\"max_ver_abs\":%.6f,\"max_ver_b1_err\":%.6f,\"max_ver_b2_err\":%.6f,"
            "\"force_yarn_diff\":%.6f,"
            "\"max_iscore_err\":%.6f,\"max_ipost_err\":%.6f,\"iscore_nonzero\":%u,"
            "\"hist_sum\":%u,\"vis_b\":%u,\"latest_bmax_hex\":\"0x%04X\","
            "\"postcand_oob_violations\":%u,\"postcand_valid_finite\":%u,"
            "\"slc_flush_mib\":%llu,\"b1_mean_gpu_ms\":%.4f,\"b2_mean_gpu_ms\":%.4f,"
            "\"gpu_idx_scores\":%s}",
            ok ? "true" : "false",
            [[dev name] UTF8String],
            max_kv_pack_norm_err_tq3, max_kv_pack_norm_err_tq2,
            max_kv_byte_mismatch_frac_tq3, max_kv_byte_mismatch_frac_tq2,
            max_unpack_err_tq3, max_unpack_err_tq2,
            max_unpack_vs_cpupack_tq3, max_unpack_vs_cpupack_tq2,
            max_idx_pack_norm_err, idx_byte_mismatch_frac,
            max_dec_b1_abs, max_dec_b2_abs,
            max_dec_b1_err_tq3, max_dec_b2_err_tq3,
            max_dec_b1_err_tq2, max_dec_b2_err_tq2,
            max_ver_abs, max_ver_b1_err, max_ver_b2_err,
            force_yarn_diff,
            max_iscore_err, max_ipost_err, iscore_nonzero,
            hist_sum, vis_b, unsigned(latest_bmax),
            oob_violations, valid_finite,
            static_cast<unsigned long long>(kSlcFlushBytes >> 20),
            b1_sum_ms / double(std::max(1, b1_n)),
            b2_sum_ms / double(std::max(1, b2_n)),
            scores_json.c_str());
        write_json_and_return(out_json, json_buf, ok ? 0 : 1);
        return ok ? 0 : 1;
    }
}
