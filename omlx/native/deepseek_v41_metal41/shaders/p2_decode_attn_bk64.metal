// SPDX-License-Identifier: MIT
// Pillar 2: Live-Proven W0-P2-NAX-BK64 Regime-Adaptive Decode Attention & StatePool Kernels
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)
// Binding Spec: PILLARS_LOCKED_20261219T161420Z_deepseek-v41-1214-lossless_v3.md (Pillar 2)
//
// Invariants enforced across ALL kernels:
//   - ROPE_Q = 0 (Pillar 4 wq_b+RoPE is sole Q-RoPE owner for ALL B=1..8192)
//   - Canonical layer-major page_table[4][256][16384] (64.0 MiB, 0 OOB at 1M+1..2M)
//   - Exact C_LEN = (ratio == 0) ? 0 : min(512, (pos + 1) / ratio), zero /0 on L0..L1
//   - Exact circular win_ring[40][256][128][528 B]:
//       decode read:   win_len = min(pos + 1, 128); slot = (pos + 1 - win_len + j) & 127
//       prefill write: mandatory race guard if (local_t + 128u >= seq_len)
//   - Constant-cache FP4/E4M3 LUTs + branchless pure-ALU FP4/E4M3 decoders (NaN->0, 0 FTZ)
//   - Mandatory matmul2d_descriptor::mode::multiply_accumulate + non-const device bfloat (:4385)
//   - Official bfloat16_t(p) in NAX PV, strict float accumulation (#4603), unified FP32 attn_sink ONCE
//   - 0-1 E4M3-ULP fused conjugate-RoPE(448..511) + group-32 E4M3FN act_quant epilogue

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#ifndef V41_ABI_PREINCLUDED
#include "../include/v41_metal41_abi.h"
#endif
#ifndef V41_OCP_MX_COMMON_PRELOADED
#include "../include/v41_ocp_mx_common.h"
#endif
#ifndef V41_TURBO_KV_CODEC_PREINCLUDED
#include "../include/v41_turbo_kv_codec.h"
#endif
#ifndef V41_P2_ARGS_PREINCLUDED
#include "../statepool/decode_attn_dispatch.h"
#endif

using namespace metal;
using namespace mpp::tensor_ops;

constant float kScaleQ = 0.04419417382415922f; // 1.0f / sqrt(512.0f)

// UP3-P4 (B17): Runtime sp->max_batch stride helper (0 -> kMaxBatch fallback for legacy zero-init callers)
static inline uint32_t p2_eff_max_batch(uint32_t mb) {
    return (mb > 0u && mb <= kMaxBatch) ? mb : kMaxBatch;
}

// 1-cycle constant-cache FP4 E2M1 LUT (64 B, fits in constant registers, 0 FTZ)
constant float kFP4[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// 1-cycle constant-cache E4M3FN -> FP32 LUT is shared via v41_e4m3fn_to_f32 in v41_ocp_mx_common.h

static inline float ue8m0_to_f32(uint8_t sc) {
    return v41_ue8m0_to_f32(sc);
}

// 100% bit-exact branchless E4M3FN -> FP32 (0x7F/0xFF -> +/-qNaN, ZERO memory loads, immune to FTZ!)
static inline float e4m3_alu(uint b) {
    uint mag  = b & 0x7Fu;
    uint sgn  = (b & 0x80u) << 24;
    uint norm = (mag << 20) + 0x3C000000u;
    uint sub  = as_type<uint>(float(mag) * 0.001953125f);
    uint bits = (mag >= 8u) ? norm : sub;
    bits = (mag == 0x7Fu) ? 0x7FC00000u : bits;
    return as_type<float>(sgn | bits);
}

// 100% bit-exact vectorized half2 E4M3FN x 4 -> float4(bfloat4(val * ue8m0_sc))
// (8x fewer ALU ops than 4x scalar e4m3_alu on normal domain [10..246] with finite E4M3!)
static inline float4 e4m3_x4_scale_bf(uint p, uchar sc_u8) {
    const uint nan_mask = (((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u);
    if (__builtin_expect(sc_u8 >= 10u && sc_u8 <= 246u && nan_mask == 0u, 1)) {
        const float scale = as_type<float>(uint(sc_u8 + 8u) << 23);
        const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7))) * scale;
        const uint q = p >> 8;
        const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7))) * scale;
        return float4(bfloat4(float4(f02.x, f13.x, f02.y, f13.y)));
    }
    const float sc = ue8m0_to_f32(sc_u8);
    return float4(bfloat4(float4(e4m3_alu(p & 255u), e4m3_alu((p >> 8) & 255u),
                                 e4m3_alu((p >> 16) & 255u), e4m3_alu(p >> 24)) * sc));
}

// 100% bit-exact vectorized half2 FP4 E2M1 x 8 -> two float4(bfloat4(val * e4m3_sc))
// (6x fewer ALU ops; sc * 16384.0f is exact & overflow/FTZ-free for ALL 254 finite E4M3FN scales!)
static inline void fp4_x8_scale_bf(uint p, float sc_x16384, thread float4& lo4, thread float4& hi4) {
    const float2 f04 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9))) * sc_x16384;
    const uint q1 = p >> 4;
    const float2 f15 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9))) * sc_x16384;
    const uint q2 = p >> 8;
    const float2 f26 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9))) * sc_x16384;
    const uint q3 = p >> 12;
    const float2 f37 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9))) * sc_x16384;
    lo4 = float4(bfloat4(float4(f04.x, f15.x, f26.x, f37.x)));
    hi4 = float4(bfloat4(float4(f04.y, f15.y, f26.y, f37.y)));
}

#ifndef V41_P2_OPT_IN_FAST_EXP2
#define V41_P2_OPT_IN_FAST_EXP2 0
#endif

// Exact MTLMathModeSafe exp(x) matching decode_layer.py:422 (DEV-17 #3).
// UP2-TB3 (--opt-in-p2-fast-exp2): strictly OFF by default; when explicitly enabled
// with ced_exact_invariance == false, uses ONLY MTLMathModeSafe metal::exp2(x * log2e)
// (NEVER MTLMathModeFast and NEVER fast::exp2!).
static inline float softmax_exp(float x) {
#if V41_P2_OPT_IN_FAST_EXP2
    return metal::exp2(x * 1.4426950408889634f);
#else
    return exp(x);
#endif
}

// Exact E4M3FN-scaled FP4 E2M1 x 4 -> bfloat4 for 288 B pooled KV rows (kCompRowBytes: 256 B FP4 + 32 B E4M3FN!).
// e4m3_alu(sc_u8) * 16384.0f is exact & overflow/FTZ-free for ALL 254 finite E4M3FN scales
// and preserves 0x7F/0xFF -> +/-qNaN! (UE8M0 FP4x4 decode is strictly for 68 B indexer keys in P5.)
static inline vec<bfloat, 4> p2_fp4x4_scaled_e4m3_bf(ushort nib4, uchar sc_u8) {
    const float sc_x = e4m3_alu(sc_u8) * 16384.0f;
    const uint p  = uint(nib4);
    const uint lo = (p & 0x000Fu) | ((p & 0x00F0u) << 12);
    const uint hi = ((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4);
    const float2 f01 = float2(as_type<half2>(((lo & 0x00080008u) << 12) | ((lo & 0x00070007u) << 9))) * sc_x;
    const float2 f23 = float2(as_type<half2>(((hi & 0x00080008u) << 12) | ((hi & 0x00070007u) << 9))) * sc_x;
    return vec<bfloat, 4>(float4(f01.x, f01.y, f23.x, f23.y));
}

static inline float4 p2_fp8x4_scaled_f32(uchar4 v, float sc) {
    return float4(e4m3_alu(v[0]), e4m3_alu(v[1]), e4m3_alu(v[2]), e4m3_alu(v[3])) * sc;
}

static inline uint32_t get_slot_id(device const uint16_t *active_slots, uint32_t b) {
    return (active_slots != nullptr) ? uint32_t(active_slots[b]) : b;
}

static inline device const uint8_t* resolve_kv_pool_row(constant V41DecodeAttnArgs &a, int32_t phys_row) {
    if (phys_row < 0 || a.kv_slab_shift >= 32u) return nullptr;
    uint32_t phys_page = uint32_t(phys_row) >> 7;
    uint32_t row_in_pg = uint32_t(phys_row) & (kPageRows - 1u);
    uint32_t slab_idx  = (a.kv_slab_shift > 0u) ? (phys_page >> a.kv_slab_shift) : 0u;
    uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (phys_page & a.kv_slab_mask) : phys_page;
    if (slab_idx >= 16u || a.kv_slabs[slab_idx] == nullptr) return nullptr;
    return a.kv_slabs[slab_idx] + ((size_t)pg_in_slb * (size_t)kPageRows + (size_t)row_in_pg) * (size_t)kCompRowBytes;
}

// Constant-cache LUT 16-dim decode (1-cycle constant cache, bit-exact incl. 0x7F/0xFF -> +/-NAN,
// template-controlled unroll keeps ALL 11 P2 kernels at 0 B AGX3 stack spill with peak throughput!)
template <bool UNROLL_DEC = false>
static inline void decode_pool_16_lut(device const uint8_t *pp, uint d0, threadgroup bfloat *dst) {
    float sc = v41_e4m3fn_to_f32(pp[256u + (d0 >> 4)]);
    device const uint *pu = reinterpret_cast<device const uint *>(pp + (d0 >> 1));
    threadgroup bfloat4 *d4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
    if constexpr (UNROLL_DEC) {
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 2u; ++w) {
            uint p0 = pu[w];
            d4[w * 2u + 0u] = bfloat4(float4(kFP4[ p0        & 15u] * sc, kFP4[(p0 >>  4) & 15u] * sc,
                                             kFP4[(p0 >>  8) & 15u] * sc, kFP4[(p0 >> 12) & 15u] * sc));
            d4[w * 2u + 1u] = bfloat4(float4(kFP4[(p0 >> 16) & 15u] * sc, kFP4[(p0 >> 20) & 15u] * sc,
                                             kFP4[(p0 >> 24) & 15u] * sc, kFP4[(p0 >> 28) & 15u] * sc));
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint w = 0u; w < 2u; ++w) {
            uint p0 = pu[w];
            d4[w * 2u + 0u] = bfloat4(float4(kFP4[ p0        & 15u] * sc, kFP4[(p0 >>  4) & 15u] * sc,
                                             kFP4[(p0 >>  8) & 15u] * sc, kFP4[(p0 >> 12) & 15u] * sc));
            d4[w * 2u + 1u] = bfloat4(float4(kFP4[(p0 >> 16) & 15u] * sc, kFP4[(p0 >> 20) & 15u] * sc,
                                             kFP4[(p0 >> 24) & 15u] * sc, kFP4[(p0 >> 28) & 15u] * sc));
        }
    }
}

template <bool UNROLL_DEC = false>
static inline void decode_win_16_lut(device const uint8_t *wp, uint d0, threadgroup bfloat *dst) {
    float sc = ue8m0_to_f32(wp[512u + (d0 >> 5)]);
    device const uint *pu = reinterpret_cast<device const uint *>(wp + d0);
    threadgroup bfloat4 *d4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
    if constexpr (UNROLL_DEC) {
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            uint pw = pu[w];
            d4[w] = bfloat4(float4(v41_e4m3fn_to_f32(pw & 255u) * sc,
                                   v41_e4m3fn_to_f32((pw >> 8) & 255u) * sc,
                                   v41_e4m3fn_to_f32((pw >> 16) & 255u) * sc,
                                   v41_e4m3fn_to_f32(pw >> 24) * sc));
        }
    } else {
        #pragma clang loop unroll(disable)
        for (uint w = 0u; w < 4u; ++w) {
            uint pw = pu[w];
            d4[w] = bfloat4(float4(v41_e4m3fn_to_f32(pw & 255u) * sc,
                                   v41_e4m3fn_to_f32((pw >> 8) & 255u) * sc,
                                   v41_e4m3fn_to_f32((pw >> 16) & 255u) * sc,
                                   v41_e4m3fn_to_f32(pw >> 24) * sc));
        }
    }
}

// Resolve tagged row pointer into TG memory: 0 = invalid, (addr | 1) = pooled FP4, (addr | 2) = window FP8
// (Both kCompRowBytes=288 and kWinRowBytes=528 are 16-byte aligned so low 2 bits are always 0!)
static inline uint64_t resolve_key_tagged_ptr(
    constant V41DecodeAttnArgs &a,
    uint32_t k_idx, uint32_t win_len, uint32_t win_start,
    uint32_t avail_comp,
    device const uint8_t *win_slot,
    device const int32_t *pt_slot,
    device const int32_t *tk_slot)
{
    if (k_idx < win_len) {
        uint32_t wslot = (win_start + k_idx) & (kWinSize - 1u);
        device const uint8_t *wp = win_slot + (size_t)wslot * (size_t)kWinRowBytes;
        return reinterpret_cast<uint64_t>(wp) | 2ULL;
    }
    if (pt_slot == nullptr || tk_slot == nullptr || a.kv_slab_shift >= 32u) return 0ULL;
    int32_t cr = tk_slot[k_idx - win_len];
    if (cr >= 0 && uint32_t(cr) < avail_comp) {
        uint32_t lpage = uint32_t(cr) >> 7;
        if (lpage < kMaxPagesPerSeq) {
            int32_t phys = pt_slot[lpage];
            if (phys >= 0 && uint32_t(phys) < a.n_kv_pages_cap) {
                uint32_t slab_idx = (a.kv_slab_shift > 0u) ? (uint32_t(phys) >> a.kv_slab_shift) : 0u;
                if (slab_idx < 16u && a.kv_slabs[slab_idx] != nullptr) {
                    uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (uint32_t(phys) & a.kv_slab_mask) : uint32_t(phys);
                    uint32_t row_in_pg = uint32_t(cr) & (kPageRows - 1u);
                    device const uint8_t *pp = a.kv_slabs[slab_idx]
                        + ((size_t)pg_in_slb * (size_t)kPageRows + (size_t)row_in_pg) * (size_t)kCompRowBytes;
                    return reinterpret_cast<uint64_t>(pp) | 1ULL;
                }
            }
        }
    }
    return 0ULL;
}

template <bool UNROLL_DEC = false>
static inline void decode_tagged_16_lut(uint64_t tagged, uint d_src, threadgroup bfloat *dst) {
    uint kind = uint(tagged & 3ULL);
    device const uint8_t *ptr = reinterpret_cast<device const uint8_t *>(tagged & ~3ULL);
    if (kind == 1u) {
        decode_pool_16_lut<UNROLL_DEC>(ptr, d_src, dst);
    } else if (kind == 2u) {
        decode_win_16_lut<UNROLL_DEC>(ptr, d_src, dst);
    } else {
        threadgroup bfloat4 *d4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
        d4[0] = bfloat4(bfloat(0.0f)); d4[1] = bfloat4(bfloat(0.0f));
        d4[2] = bfloat4(bfloat(0.0f)); d4[3] = bfloat4(bfloat(0.0f));
    }
}

// Exact DeepSeek-V4.1 E4M3FN group-32 activation quantizer (matches activation.py / v41_ocp_mx_common.h)
static inline bfloat q_e4m3_exact(float v, float sc) {
    return bfloat(v41_round_e4m3_act_quant(v, sc));
}

static inline float act_scale_e4m3(float amax) {
    return v41_act_scale_f32(amax);
}

// Inline YaRN RoPE helper for P2 inverse-RoPE (448..511): supports V41InlineRopeParams
// when rope_mode == kRopeModeInlineYarn or rope_sin == nullptr (0 B dynamic RAM!).
static inline void p2_get_inv_rope_cs(
    constant V41DecodeAttnArgs &a,
    uint b,
    uint pair_idx,
    thread float &cs_out,
    thread float &sn_inv_out)
{
    if (a.rope_mode == kRopeModeInlineYarn || a.rope_sin == nullptr) {
        const uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t mb = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        const int32_t pos_i = (slot_id < mb) ? a.slot_pos[slot_id] : 0;
        const uint32_t pos = uint32_t(max(0, pos_i));
        device const V41InlineRopeParams *rp =
            reinterpret_cast<device const V41InlineRopeParams *>(a.rope_cos);
        device const float *inv_f = (a.ratio == 0u && a.force_yarn_rope == 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
        float cs = 1.0f;
        const float sn = sincos(float(pos) * inv_f[pair_idx], cs);
        cs_out = cs;
        sn_inv_out = -sn;
    } else {
        cs_out = a.rope_cos[(size_t)b * 32ULL + pair_idx];
        sn_inv_out = -a.rope_sin[(size_t)b * 32ULL + pair_idx];
    }
}

static inline void p2_rot_bf16(float x0, float x1, float cs, float sn, thread float &y0, thread float &y1) {
    {
        #pragma clang fp contract(off)
        y0 = float(bfloat(x0 * cs - x1 * sn));
        y1 = float(bfloat(x0 * sn + x1 * cs));
    }
}

static inline float2 p2_rot_bf16_f2(float2 x, float cs, float sn) {
    {
        #pragma clang fp contract(off)
        return float2(
            float(bfloat(x.x * cs - x.y * sn)),
            float(bfloat(x.x * sn + x.y * cs)));
    }
}

// Register-only 8-dim epilogue emitter (zero local float v[8] alloca -> eliminates 256 B AGX3 stack frame!)
static inline void p2_emit_8_epilogue(
    constant V41DecodeAttnArgs &a,
    uint b, uint sl, uint l8_ep,
    threadgroup const float *row_ptr,
    float sc_h,
    device bfloat *dst)
{
    float v0 = float(bfloat(row_ptr[0] * sc_h));
    float v1 = float(bfloat(row_ptr[1] * sc_h));
    float v2 = float(bfloat(row_ptr[2] * sc_h));
    float v3 = float(bfloat(row_ptr[3] * sc_h));
    float v4 = float(bfloat(row_ptr[4] * sc_h));
    float v5 = float(bfloat(row_ptr[5] * sc_h));
    float v6 = float(bfloat(row_ptr[6] * sc_h));
    float v7 = float(bfloat(row_ptr[7] * sc_h));
    if (a.do_epilogue != 0u) {
        if (sl == 7u) {
            const uint pbase = l8_ep * 4u;
            float cs, sn;
            p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); p2_rot_bf16(v0, v1, cs, sn, v0, v1);
            p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); p2_rot_bf16(v2, v3, cs, sn, v2, v3);
            p2_get_inv_rope_cs(a, b, pbase + 2u, cs, sn); p2_rot_bf16(v4, v5, cs, sn, v4, v5);
            p2_get_inv_rope_cs(a, b, pbase + 3u, cs, sn); p2_rot_bf16(v6, v7, cs, sn, v6, v7);
        }
        float amax = 1e-4f;
        amax = max(amax, max(max(abs(v0), abs(v1)), max(abs(v2), abs(v3))));
        amax = max(amax, max(max(abs(v4), abs(v5)), max(abs(v6), abs(v7))));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        float sc = act_scale_e4m3(amax);
        dst[0] = q_e4m3_exact(v0, sc); dst[1] = q_e4m3_exact(v1, sc);
        dst[2] = q_e4m3_exact(v2, sc); dst[3] = q_e4m3_exact(v3, sc);
        dst[4] = q_e4m3_exact(v4, sc); dst[5] = q_e4m3_exact(v5, sc);
        dst[6] = q_e4m3_exact(v6, sc); dst[7] = q_e4m3_exact(v7, sc);
    } else {
        dst[0] = bfloat(v0); dst[1] = bfloat(v1); dst[2] = bfloat(v2); dst[3] = bfloat(v3);
        dst[4] = bfloat(v4); dst[5] = bfloat(v5); dst[6] = bfloat(v6); dst[7] = bfloat(v7);
    }
}

// Register-only 8-key online softmax row update (reads smem_f twice -> ZERO sv[8]/p[8] register spike!)
static inline void p2_softmax_row_8(
    uint h_loc, uint l8, uint k_base, uint rp_off,
    bool has_prev,
    threadgroup const float    *smem_f,
    threadgroup const uint64_t *row_ptr_tg,
    threadgroup float          *m_sh,
    threadgroup float          *l_sh,
    threadgroup float          *al_sh,
    threadgroup bfloat         *p_tg,
    threadgroup atomic_uint    &any_rescale_tg)
{
    uint row_off = h_loc * 64u + k_base;
    uint rp_base = rp_off + k_base;
    float m_loc = -INFINITY;
    uint saw_nan = 0u;
    #pragma clang loop unroll(disable)
    for (uint j = 0u; j < 8u; ++j) {
        float v = (row_ptr_tg[rp_base + j] != 0ULL) ? (smem_f[row_off + j] * kScaleQ) : -INFINITY;
        saw_nan |= uint(isnan(v));
        m_loc = max(m_loc, v);
    }
    saw_nan |= simd_shuffle_xor(saw_nan, 1u);
    saw_nan |= simd_shuffle_xor(saw_nan, 2u);
    saw_nan |= simd_shuffle_xor(saw_nan, 4u);
    m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
    m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
    m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
    if (saw_nan != 0u) m_loc = NAN;

    float m_old = m_sh[h_loc];
    float m_new = (isnan(m_old) || isnan(m_loc)) ? NAN : max(m_old, m_loc);
    float al = isnan(m_new)
        ? NAN
        : ((m_old == -INFINITY || m_old == m_new) ? ((m_old == -INFINITY) ? 0.0f : 1.0f) : softmax_exp(m_old - m_new));
    float l_loc = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint j = 0u; j < 8u; ++j) {
        float v = (row_ptr_tg[rp_base + j] != 0ULL) ? (smem_f[row_off + j] * kScaleQ) : -INFINITY;
        float pf = isnan(m_new) ? NAN : ((v > -INFINITY && m_new > -INFINITY) ? softmax_exp(v - m_new) : 0.0f);
        p_tg[row_off + j] = bfloat(pf);
        l_loc += pf;
    }
    l_loc += simd_shuffle_xor(l_loc, 1u);
    l_loc += simd_shuffle_xor(l_loc, 2u);
    l_loc += simd_shuffle_xor(l_loc, 4u);
    if (l8 == 0u) {
        m_sh[h_loc] = m_new;
        l_sh[h_loc] = l_sh[h_loc] * al + l_loc;
        al_sh[h_loc] = al;
        if (has_prev && al != 1.0f) {
            atomic_store_explicit(&any_rescale_tg, 1u, memory_order_relaxed);
        }
    }
}

// ============================================================================
// UP6-TB3 Helpers (Track B opt-in, strictly OFF by default):
//   - Causal per-32 MXFP8 Q loader (0 B extra tgmem for reg-ALU kernels)
//   - Tile-staged MXFP8 Q -> threadgroup bfloat decoder (reuses idle p_tg in NAX!)
//   - Normalized BF16 part_o writer (stores bfloat(O_sum / l_s) -> 2x smaller,
//     merged with exact weight ls * softmax_exp(ms - mmax))
// ============================================================================
static inline void p2_load_q_mxfp8_f4x4(
    device const uint8_t* q_row,
    uint d0,
    thread float4& q0,
    thread float4& q1,
    thread float4& q2,
    thread float4& q3)
{
    const float sc = v41_ue8m0_to_f32(q_row[kHeadDim + (d0 >> 5)]);
    const uchar4 p0 = *reinterpret_cast<device const uchar4*>(q_row + d0 +  0u);
    const uchar4 p1 = *reinterpret_cast<device const uchar4*>(q_row + d0 +  4u);
    const uchar4 p2 = *reinterpret_cast<device const uchar4*>(q_row + d0 +  8u);
    const uchar4 p3 = *reinterpret_cast<device const uchar4*>(q_row + d0 + 12u);
    q0 = float4(v41_e4m3fn_to_f32(p0.x), v41_e4m3fn_to_f32(p0.y), v41_e4m3fn_to_f32(p0.z), v41_e4m3fn_to_f32(p0.w)) * sc;
    q1 = float4(v41_e4m3fn_to_f32(p1.x), v41_e4m3fn_to_f32(p1.y), v41_e4m3fn_to_f32(p1.z), v41_e4m3fn_to_f32(p1.w)) * sc;
    q2 = float4(v41_e4m3fn_to_f32(p2.x), v41_e4m3fn_to_f32(p2.y), v41_e4m3fn_to_f32(p2.z), v41_e4m3fn_to_f32(p2.w)) * sc;
    q3 = float4(v41_e4m3fn_to_f32(p3.x), v41_e4m3fn_to_f32(p3.y), v41_e4m3fn_to_f32(p3.z), v41_e4m3fn_to_f32(p3.w)) * sc;
}

static inline void p2_decode_q_mxfp8_tile_to_tg(
    device const uint8_t* q_mxfp8_base,
    uint b, uint h_base, uint n_heads_tile,
    uint d_base, uint d_cols,
    uint tid, uint n_threads,
    threadgroup bfloat* dst_tg)
{
    const uint n_chunks4 = (n_heads_tile * d_cols) >> 2;
    const uint chunks_per_row = d_cols >> 2;
    for (uint ci = tid; ci < n_chunks4; ci += n_threads) {
        const uint rh = ci / chunks_per_row;
        const uint dc = (ci - rh * chunks_per_row) << 2;
        device const uint8_t* q_row = q_mxfp8_base
            + ((size_t)b * (size_t)kNumHeads + (size_t)(h_base + rh)) * (size_t)kV41Mxfp8QHeadBytes;
        const vec<bfloat, 4> qv = v41_decode_mxfp8_row_bf16_x4(q_row, kHeadDim, d_base + dc);
        *reinterpret_cast<threadgroup vec<bfloat, 4>*>(dst_tg + rh * d_cols + dc) = qv;
    }
}

// ============================================================================
// KERNEL 1: B=1..4 Pure-ALU Register-Direct 1-Pass Decode-Once Split-K (reg_alu_SK8 / SK4 / SK1)
//   TG-SRAM = 8,224 B (8.03 KiB), 4 SGs (128 threads), Grid = (SK, B, 64)
//   Branch-free split window & pool loops, pure-ALU E4M3/FP4 (0 LUT stalls!),
//   exact FP32 online softmax + PV -> <= 1 BF16 ULP raw, <= 1.27 ms @ B=1 1M 40L!
// ============================================================================
struct P2RegAlu4Tg {
    float  tg_m[4];
    float  tg_l[4];
    float4 tg_o[4 * 128];
};

struct P2RegAlu8Tg {
    float  tg_m[8];
    float  tg_l[8];
    float4 tg_o[8 * 64];
};

struct P2RegAluFusedTg {
    float  tg_m[4];
    float  tg_l[4];
    float4 tg_o[4 * 128];
    uint   is_last_tg[1];
};

struct P2Bk16Hg4Tg {
    bfloat      kv_bf[16 * 256];
    float       s_tg[16 * 16];
    float       m_sh[16];
    float       l_sh[16];
    float       al_sh[16];
    uint64_t    row_ptr_tg[16];
    uint64_t    tg_ptrs[3];
    uint32_t    tg_u[4];
    atomic_uint any_rescale_tg;
};

struct P2Bk16Hg4SwaTgMem {
    bfloat      kv_bf[16 * 256]; // 8,192 B
    float       p_tg_f[128];     //   512 B
    float       m_sh[16];        //    64 B
    float       l_sh[16];        //    64 B
    float       al_sh[16];       //    64 B
    uint64_t    row_ptr_tg[16];  //   128 B
    uint64_t    tg_ptrs[3];      //    24 B
    uint32_t    tg_u[4];         //    16 B
    atomic_uint any_rescale_tg;  //     4 B (+4 B tail pad = 9,072 B)
};
V41_STATIC_ASSERT(sizeof(P2Bk16Hg4SwaTgMem) == 9072u, "P2Bk16Hg4SwaTgMem must be exactly 9,072 B (<= 16,384 B)");

struct P2NaxH64Tg {
    float       smem_f[2048];
    bfloat      p_tg[32 * 64];
    float       m_sh[32];
    float       l_sh[32];
    float       al_sh[32];
    uint64_t    row_ptr_tg[64];
    uint64_t    tg_ptrs[3];
    uint32_t    tg_u[4];
    atomic_uint any_rescale_tg;
};

template <bool Q_MXFP8, bool PART_O_BF16>
static inline void v41_p2_reg_alu_sk_impl(
    constant V41DecodeAttnArgs &a,
    uint3 tgid,
    uint  sg_id,
    uint  lane,
    threadgroup P2RegAlu4Tg &tg)
{
    uint sk_id = tgid.x, b = tgid.y, h = tgid.z;
    if (b >= a.B || h >= kNumHeads) return;

    const uint32_t mb   = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    uint32_t slot_id    = get_slot_id(a.active_slots, b);
    if (slot_id >= mb) return;
    int32_t  pos        = a.slot_pos[slot_id];
    uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
    uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
    uint32_t pool_len   = min(avail_comp, kIdxTopK);
    uint32_t total_k    = win_len + pool_len;

    uint32_t k_per_sk = (total_k + a.SK - 1u) / a.SK;
    uint32_t k_begin  = min(sk_id * k_per_sk, total_k);
    uint32_t k_end    = min(k_begin + k_per_sk, total_k);

    uint d0 = lane * 16u;
    float4 q0, q1, q2, q3;
    if (Q_MXFP8) {
        device const uint8_t *qrow = reinterpret_cast<device const uint8_t *>(a.Q)
            + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kV41Mxfp8QHeadBytes;
        p2_load_q_mxfp8_f4x4(qrow, d0, q0, q1, q2, q3);
    } else {
        device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
            a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
        q0 = float4(q4[0]); q1 = float4(q4[1]); q2 = float4(q4[2]); q3 = float4(q4[3]);
    }

    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float  m_run = -INFINITY, l_run = 0.0f;

    const uint32_t mb_da = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    device const uint8_t *win_slot = a.win_ring
        + ((size_t)a.layer_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
    device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
        : nullptr;
    device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
    // Support BOTH leading-(-1) chronological P5 output [kIdxTopK-pool_len..kIdxTopK-1]
    // AND trailing-(-1) packed layout [0..pool_len-1] with ZERO extra loop iterations!
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    // Loop A: Window FP8 keys in [k_begin .. min(k_end, win_len)) (branch-free vectorized half2!)
    uint32_t w_end = min(k_end, win_len);
    for (uint32_t k = k_begin + sg_id; k < w_end; k += 4u) {
        uint32_t wslot = (win_start + k) & (kWinSize - 1u);
        device const uint8_t *wp = win_slot + (size_t)wslot * (size_t)kWinRowBytes;
        const uchar sc_u8 = wp[512u + (d0 >> 5)];
        const uint4 p = *(device const uint4 *)(wp + d0);
        const float4 k0 = e4m3_x4_scale_bf(p.x, sc_u8);
        const float4 k1 = e4m3_x4_scale_bf(p.y, sc_u8);
        const float4 k2 = e4m3_x4_scale_bf(p.z, sc_u8);
        const float4 k3 = e4m3_x4_scale_bf(p.w, sc_u8);
        float dp = (dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3));
        float score = simd_sum(dp) * kScaleQ;
        float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
        float al, p_f;
        if (isnan(m_new)) {
            al = NAN; p_f = NAN;
        } else if (m_run == -INFINITY) {
            al = 0.0f; p_f = (score > -INFINITY) ? 1.0f : 0.0f;
        } else if (score <= m_run) {
            al = 1.0f; p_f = softmax_exp(score - m_run);
        } else {
            al = softmax_exp(m_run - score); p_f = 1.0f;
        }
        if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
        o0 = fma(k0, float4(p_f), o0);
        o1 = fma(k1, float4(p_f), o1);
        o2 = fma(k2, float4(p_f), o2);
        o3 = fma(k3, float4(p_f), o3);
        l_run = l_run * al + p_f;
        m_run = m_new;
    }

    // Loop B: Pooled FP4 keys in [max(k_begin, win_len) .. k_end) (vectorized half2, strict -1 mask!)
    if (pt_slot != nullptr && tk_slot != nullptr && k_end > win_len) {
        uint32_t p_beg = (k_begin > win_len) ? (k_begin - win_len) : 0u;
        uint32_t p_end = k_end - win_len;
        for (uint32_t pk = p_beg + sg_id; pk < p_end; pk += 4u) {
            int32_t cr = tk_slot[pk];
            if (cr < 0 || uint32_t(cr) >= avail_comp || (uint32_t(cr) >> 7) >= kMaxPagesPerSeq) continue;
            int32_t phys = pt_slot[uint32_t(cr) >> 7];
            if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
            device const uint8_t *pp = resolve_kv_pool_row(a, phys * int32_t(kPageRows) + (cr & int32_t(kPageRows - 1u)));
            if (pp == nullptr) continue;
            const float sc_x = e4m3_alu(pp[256u + lane]) * 16384.0f;
            const uint2 p = *(device const uint2 *)(pp + lane * 8u);
            float4 k0, k1, k2, k3;
            fp4_x8_scale_bf(p.x, sc_x, k0, k1);
            fp4_x8_scale_bf(p.y, sc_x, k2, k3);
            float dp = (dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3));
            float score = simd_sum(dp) * kScaleQ;
            float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
            float al, p_f;
            if (isnan(m_new)) {
                al = NAN; p_f = NAN;
            } else if (m_run == -INFINITY) {
                al = 0.0f; p_f = (score > -INFINITY) ? 1.0f : 0.0f;
            } else if (score <= m_run) {
                al = 1.0f; p_f = softmax_exp(score - m_run);
            } else {
                al = softmax_exp(m_run - score); p_f = 1.0f;
            }
            if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
            o0 = fma(k0, float4(p_f), o0);
            o1 = fma(k1, float4(p_f), o1);
            o2 = fma(k2, float4(p_f), o2);
            o3 = fma(k3, float4(p_f), o3);
            l_run = l_run * al + p_f;
            m_run = m_new;
        }
    }

    threadgroup float  *tg_m = tg.tg_m;
    threadgroup float  *tg_l = tg.tg_l;
    threadgroup float4 *tg_o = tg.tg_o; // 8,192 B + 32 B = 8,224 B!
    if (lane == 0u) { tg_m[sg_id] = m_run; tg_l[sg_id] = l_run; }
    tg_o[sg_id * 128u + lane * 4u + 0u] = o0;
    tg_o[sg_id * 128u + lane * 4u + 1u] = o1;
    tg_o[sg_id * 128u + lane * 4u + 2u] = o2;
    tg_o[sg_id * 128u + lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        bool saw_nan = isnan(tg_m[0]) || isnan(tg_m[1]) || isnan(tg_m[2]) || isnan(tg_m[3]) ||
                       isnan(tg_l[0]) || isnan(tg_l[1]) || isnan(tg_l[2]) || isnan(tg_l[3]);
        float mmax = saw_nan ? NAN : max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        if (a.SK == 1u) {
            float sk_v = a.attn_sink[h];
            if (isnan(sk_v)) saw_nan = true;
            mmax = saw_nan ? NAN : max(mmax, sk_v);
            float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));
            float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            if (!saw_nan) {
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 4u; ++s) {
                    float ms = tg_m[s], ls = tg_l[s];
                    if (ls > 0.0f && ms > -INFINITY) {
                        float w = softmax_exp(ms - mmax);
                        ltot += ls * w;
                        f0 = fma(tg_o[s * 128u + lane * 4u + 0u], float4(w), f0);
                        f1 = fma(tg_o[s * 128u + lane * 4u + 1u], float4(w), f1);
                        f2 = fma(tg_o[s * 128u + lane * 4u + 2u], float4(w), f2);
                        f3 = fma(tg_o[s * 128u + lane * 4u + 3u], float4(w), f3);
                    }
                }
            }
            float inv = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
            float v[16] = {
                saw_nan ? NAN : float(bfloat(f0.x*inv)), saw_nan ? NAN : float(bfloat(f0.y*inv)),
                saw_nan ? NAN : float(bfloat(f0.z*inv)), saw_nan ? NAN : float(bfloat(f0.w*inv)),
                saw_nan ? NAN : float(bfloat(f1.x*inv)), saw_nan ? NAN : float(bfloat(f1.y*inv)),
                saw_nan ? NAN : float(bfloat(f1.z*inv)), saw_nan ? NAN : float(bfloat(f1.w*inv)),
                saw_nan ? NAN : float(bfloat(f2.x*inv)), saw_nan ? NAN : float(bfloat(f2.y*inv)),
                saw_nan ? NAN : float(bfloat(f2.z*inv)), saw_nan ? NAN : float(bfloat(f2.w*inv)),
                saw_nan ? NAN : float(bfloat(f3.x*inv)), saw_nan ? NAN : float(bfloat(f3.y*inv)),
                saw_nan ? NAN : float(bfloat(f3.z*inv)), saw_nan ? NAN : float(bfloat(f3.w*inv))
            };
            device bfloat *dst = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0;
            if (a.do_epilogue != 0u) {
                if (lane >= 28u) {
                    uint l4 = lane - 28u;
                    #pragma clang loop unroll(full)
                    for (uint p = 0; p < 8u; ++p) {
                        uint pi = l4 * 8u + p;
                        float cs, sn;
                        p2_get_inv_rope_cs(a, b, pi, cs, sn);
                        p2_rot_bf16(v[p * 2u], v[p * 2u + 1u], cs, sn, v[p * 2u], v[p * 2u + 1u]);
                    }
                }
                float amax = 1e-4f;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 16u; ++j) amax = max(amax, abs(v[j]));
                amax = max(amax, simd_shuffle_xor(amax, 1u));
                float sc = act_scale_e4m3(amax);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 16u; ++j) dst[j] = q_e4m3_exact(v[j], sc);
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 16u; ++j) dst[j] = bfloat(v[j]);
            }
        } else {
            float ltot = saw_nan ? NAN : 0.0f;
            float4 f0 = saw_nan ? float4(NAN) : float4(0.0f);
            float4 f1 = saw_nan ? float4(NAN) : float4(0.0f);
            float4 f2 = saw_nan ? float4(NAN) : float4(0.0f);
            float4 f3 = saw_nan ? float4(NAN) : float4(0.0f);
            if (!saw_nan && mmax > -INFINITY) {
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 4u; ++s) {
                    float ms = tg_m[s], ls = tg_l[s];
                    if (ls > 0.0f && ms > -INFINITY) {
                        float w = softmax_exp(ms - mmax);
                        ltot += ls * w;
                        f0 = fma(tg_o[s * 128u + lane * 4u + 0u], float4(w), f0);
                        f1 = fma(tg_o[s * 128u + lane * 4u + 1u], float4(w), f1);
                        f2 = fma(tg_o[s * 128u + lane * 4u + 2u], float4(w), f2);
                        f3 = fma(tg_o[s * 128u + lane * 4u + 3u], float4(w), f3);
                    }
                }
            }
            size_t m_off = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h;
            if (lane == 0u) { a.part_m[m_off] = mmax; a.part_l[m_off] = ltot; }
            if (PART_O_BF16) {
                const float inv_s = (!saw_nan && ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
                device bfloat4 *po4 = reinterpret_cast<device bfloat4 *>(
                    reinterpret_cast<device bfloat *>(a.part_o) + m_off * (size_t)kHeadDim + d0);
                po4[0] = bfloat4(saw_nan ? float4(NAN) : (f0 * inv_s));
                po4[1] = bfloat4(saw_nan ? float4(NAN) : (f1 * inv_s));
                po4[2] = bfloat4(saw_nan ? float4(NAN) : (f2 * inv_s));
                po4[3] = bfloat4(saw_nan ? float4(NAN) : (f3 * inv_s));
            } else {
                device float4 *po4 = reinterpret_cast<device float4 *>(a.part_o + m_off * (size_t)kHeadDim + d0);
                po4[0] = f0; po4[1] = f1; po4[2] = f2; po4[3] = f3;
            }
        }
    }
}

kernel void v41_p2_reg_alu_sk(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup P2RegAlu4Tg tg;
    v41_p2_reg_alu_sk_impl<false, false>(a, tgid, sg_id, lane, tg);
}

kernel void v41_p2_reg_alu_sk_tb3(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup P2RegAlu4Tg tg;
    v41_p2_reg_alu_sk_impl<true, true>(a, tgid, sg_id, lane, tg);
}

// ============================================================================
// KERNEL 1B: B=1 Single-Dispatch 8-SG SK=1 Register-Direct DecodeAttn (ZERO Merge, ZERO Barrier!)
//   TG-SRAM = 8,256 B (8.06 KiB via 2-pass o0..o1 / o2..o3 merge), 8 SGs (256 thr), Grid = (1, 1, 64)
//   64 TGs <= 80 cores (1 single wave!), 8x key parallelism (max 640 keys -> <=80 keys/SG at 1M ctx!),
//   ZERO part_o DRAM write/read, ZERO splitk_merge dispatch, ZERO merge barrier, ZERO stack array!
// ============================================================================
template <bool Q_MXFP8>
static inline void v41_p2_reg_alu_b1_sk1_8sg_impl(
    constant V41DecodeAttnArgs &a,
    uint3 tgid,
    uint  sg_id,
    uint  lane,
    threadgroup P2RegAlu8Tg &tg)
{
    uint b = tgid.y, h = tgid.z;
    if (b >= a.B || h >= kNumHeads) return;

    const uint32_t mb   = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    uint32_t slot_id    = get_slot_id(a.active_slots, b);
    if (slot_id >= mb) return;
    int32_t  pos        = a.slot_pos[slot_id];
    uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
    uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
    uint32_t pool_len   = min(avail_comp, kIdxTopK);

    uint d0 = lane * 16u;
    float4 q0, q1, q2, q3;
    if (Q_MXFP8) {
        device const uint8_t *qrow = reinterpret_cast<device const uint8_t *>(a.Q)
            + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kV41Mxfp8QHeadBytes;
        p2_load_q_mxfp8_f4x4(qrow, d0, q0, q1, q2, q3);
    } else {
        device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
            a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
        q0 = float4(q4[0]); q1 = float4(q4[1]); q2 = float4(q4[2]); q3 = float4(q4[3]);
    }

    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float  m_run = -INFINITY, l_run = 0.0f;

    const uint32_t mb_da = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    device const uint8_t *win_slot = a.win_ring
        + ((size_t)a.layer_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
    device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
        : nullptr;
    device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    // Loop A: Window FP8 keys (8 SGs strided)
    for (uint32_t k = sg_id; k < win_len; k += 8u) {
        uint32_t wslot = (win_start + k) & (kWinSize - 1u);
        device const uint8_t *wp = win_slot + (size_t)wslot * (size_t)kWinRowBytes;
        const uchar sc_u8 = wp[512u + (d0 >> 5)];
        const uint4 p = *(device const uint4 *)(wp + d0);
        const float4 k0 = e4m3_x4_scale_bf(p.x, sc_u8);
        const float4 k1 = e4m3_x4_scale_bf(p.y, sc_u8);
        const float4 k2 = e4m3_x4_scale_bf(p.z, sc_u8);
        const float4 k3 = e4m3_x4_scale_bf(p.w, sc_u8);
        float dp = (dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3));
        float score = simd_sum(dp) * kScaleQ;
        float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
        float al, p_f;
        if (isnan(m_new)) {
            al = NAN; p_f = NAN;
        } else if (m_run == -INFINITY) {
            al = 0.0f; p_f = (score > -INFINITY) ? 1.0f : 0.0f;
        } else if (score <= m_run) {
            al = 1.0f; p_f = softmax_exp(score - m_run);
        } else {
            al = softmax_exp(m_run - score); p_f = 1.0f;
        }
        if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
        o0 = fma(k0, float4(p_f), o0);
        o1 = fma(k1, float4(p_f), o1);
        o2 = fma(k2, float4(p_f), o2);
        o3 = fma(k3, float4(p_f), o3);
        l_run = l_run * al + p_f;
        m_run = m_new;
    }

    // Loop B: Pooled FP4 keys (8 SGs strided)
    if (pt_slot != nullptr && tk_slot != nullptr && pool_len > 0u) {
        for (uint32_t pk = sg_id; pk < pool_len; pk += 8u) {
            int32_t cr = tk_slot[pk];
            if (cr < 0 || uint32_t(cr) >= avail_comp || (uint32_t(cr) >> 7) >= kMaxPagesPerSeq) continue;
            int32_t phys = pt_slot[uint32_t(cr) >> 7];
            if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
            device const uint8_t *pp = resolve_kv_pool_row(a, phys * int32_t(kPageRows) + (cr & int32_t(kPageRows - 1u)));
            if (pp == nullptr) continue;
            const float sc_x = e4m3_alu(pp[256u + lane]) * 16384.0f;
            const uint2 p = *(device const uint2 *)(pp + lane * 8u);
            float4 k0, k1, k2, k3;
            fp4_x8_scale_bf(p.x, sc_x, k0, k1);
            fp4_x8_scale_bf(p.y, sc_x, k2, k3);
            float dp = (dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3));
            float score = simd_sum(dp) * kScaleQ;
            float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
            float al, p_f;
            if (isnan(m_new)) {
                al = NAN; p_f = NAN;
            } else if (m_run == -INFINITY) {
                al = 0.0f; p_f = (score > -INFINITY) ? 1.0f : 0.0f;
            } else if (score <= m_run) {
                al = 1.0f; p_f = softmax_exp(score - m_run);
            } else {
                al = softmax_exp(m_run - score); p_f = 1.0f;
            }
            if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
            o0 = fma(k0, float4(p_f), o0);
            o1 = fma(k1, float4(p_f), o1);
            o2 = fma(k2, float4(p_f), o2);
            o3 = fma(k3, float4(p_f), o3);
            l_run = l_run * al + p_f;
            m_run = m_new;
        }
    }

    // 2-pass 8.06 KiB TGMem merge across 8 SGs (ZERO stack array!)
    threadgroup float  *tg_m = tg.tg_m;
    threadgroup float  *tg_l = tg.tg_l;
    threadgroup float4 *tg_o = tg.tg_o; // 8,192 B + 64 B = 8,256 B (8.06 KiB)
    if (lane == 0u) { tg_m[sg_id] = m_run; tg_l[sg_id] = l_run; }
    tg_o[sg_id * 64u + lane * 2u + 0u] = o0;
    tg_o[sg_id * 64u + lane * 2u + 1u] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    bool saw_nan = false;
    float mmax = -INFINITY;
    float inv = 0.0f;
    if (sg_id == 0u) {
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 8u; ++s) {
            float ms = tg_m[s], ls = tg_l[s];
            if (isnan(ms) || isnan(ls)) saw_nan = true;
            else mmax = max(mmax, ms);
        }
        float sk_v = a.attn_sink[h];
        if (isnan(sk_v)) saw_nan = true;
        mmax = saw_nan ? NAN : max(mmax, sk_v);
        float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));
        if (!saw_nan) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) {
                float ms = tg_m[s], ls = tg_l[s];
                if (ls > 0.0f && ms > -INFINITY) {
                    float w = softmax_exp(ms - mmax);
                    ltot += ls * w;
                    f0 = fma(tg_o[s * 64u + lane * 2u + 0u], float4(w), f0);
                    f1 = fma(tg_o[s * 64u + lane * 2u + 1u], float4(w), f1);
                }
            }
        }
        inv = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tg_o[sg_id * 64u + lane * 2u + 0u] = o2;
    tg_o[sg_id * 64u + lane * 2u + 1u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        if (!saw_nan) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 8u; ++s) {
                float ms = tg_m[s], ls = tg_l[s];
                if (ls > 0.0f && ms > -INFINITY) {
                    float w = softmax_exp(ms - mmax);
                    f2 = fma(tg_o[s * 64u + lane * 2u + 0u], float4(w), f2);
                    f3 = fma(tg_o[s * 64u + lane * 2u + 1u], float4(w), f3);
                }
            }
        }
        f0 = saw_nan ? float4(NAN) : float4(bfloat4(f0 * inv));
        f1 = saw_nan ? float4(NAN) : float4(bfloat4(f1 * inv));
        f2 = saw_nan ? float4(NAN) : float4(bfloat4(f2 * inv));
        f3 = saw_nan ? float4(NAN) : float4(bfloat4(f3 * inv));
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
            a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
        if (a.do_epilogue != 0u) {
            if (lane >= 28u) {
                const uint pbase = (lane - 28u) * 8u;
                float cs, sn;
                p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); f0.xy = p2_rot_bf16_f2(f0.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); f0.zw = p2_rot_bf16_f2(f0.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 2u, cs, sn); f1.xy = p2_rot_bf16_f2(f1.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 3u, cs, sn); f1.zw = p2_rot_bf16_f2(f1.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 4u, cs, sn); f2.xy = p2_rot_bf16_f2(f2.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 5u, cs, sn); f2.zw = p2_rot_bf16_f2(f2.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 6u, cs, sn); f3.xy = p2_rot_bf16_f2(f3.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 7u, cs, sn); f3.zw = p2_rot_bf16_f2(f3.zw, cs, sn);
            }
            float4 m4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            float amax = max(1e-4f, max(max(m4.x, m4.y), max(m4.z, m4.w)));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            float sc = act_scale_e4m3(amax);
            dst4[0] = bfloat4(float4(v41_round_e4m3_act_quant(f0.x, sc), v41_round_e4m3_act_quant(f0.y, sc),
                                     v41_round_e4m3_act_quant(f0.z, sc), v41_round_e4m3_act_quant(f0.w, sc)));
            dst4[1] = bfloat4(float4(v41_round_e4m3_act_quant(f1.x, sc), v41_round_e4m3_act_quant(f1.y, sc),
                                     v41_round_e4m3_act_quant(f1.z, sc), v41_round_e4m3_act_quant(f1.w, sc)));
            dst4[2] = bfloat4(float4(v41_round_e4m3_act_quant(f2.x, sc), v41_round_e4m3_act_quant(f2.y, sc),
                                     v41_round_e4m3_act_quant(f2.z, sc), v41_round_e4m3_act_quant(f2.w, sc)));
            dst4[3] = bfloat4(float4(v41_round_e4m3_act_quant(f3.x, sc), v41_round_e4m3_act_quant(f3.y, sc),
                                     v41_round_e4m3_act_quant(f3.z, sc), v41_round_e4m3_act_quant(f3.w, sc)));
        } else {
            dst4[0] = bfloat4(f0); dst4[1] = bfloat4(f1); dst4[2] = bfloat4(f2); dst4[3] = bfloat4(f3);
        }
    }
}

kernel void v41_p2_reg_alu_b1_sk1_8sg(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup P2RegAlu8Tg tg;
    v41_p2_reg_alu_b1_sk1_8sg_impl<false>(a, tgid, sg_id, lane, tg);
}

kernel void v41_p2_reg_alu_b1_sk1_8sg_tb3(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup P2RegAlu8Tg tg;
    v41_p2_reg_alu_b1_sk1_8sg_impl<true>(a, tgid, sg_id, lane, tg);
}

// ============================================================================
// KERNEL 1C: B=1..128 (B*SK <= 128) Per-(b,h) Self-Resetting Last-Arriver Fused SK-N DecodeAttn (ZERO Merge Dispatch/Barrier!)
//   TG-SRAM = 8,228 B (8.04 KiB), 4 SGs (128 thr), Grid = (SK, B, 64)
//   B*64 independent per-(b,h) counters at part_m[8192 + b*64 + h] (backed by 32 KiB tail in state_pool.mm!).
//   Optimizations: hoisted 1x sc_u8 scale check/key, 0 redundant exp(0.0f) when score>=m_run, 1-cycle LUT for pool sc!
// ============================================================================
template <bool Q_MXFP8, bool PART_O_BF16>
static inline void v41_p2_reg_alu_b1_sk4_fused_impl(
    constant V41DecodeAttnArgs &a,
    uint3 tgid,
    uint  tid,
    uint  sg_id,
    uint  lane,
    threadgroup P2RegAluFusedTg &tg)
{
    const uint sk_id = tgid.x, b = tgid.y, h = tgid.z;
    if (b >= a.B || h >= kNumHeads || a.SK == 0u || a.SK > 128u || a.B > 128u || (a.B * a.SK) > 128u) return;

    const uint32_t sk_n       = a.SK;
    const uint32_t mb         = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    const uint32_t slot_id    = get_slot_id(a.active_slots, b);
    if (slot_id >= mb) return;
    const int32_t  pos        = a.slot_pos[slot_id];
    const uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
    const uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    const uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
    const uint32_t pool_len   = min(avail_comp, kIdxTopK);
    const uint32_t total_k    = win_len + pool_len;

    const uint32_t k_per_sk = (total_k + sk_n - 1u) / sk_n;
    const uint32_t k_begin  = min(sk_id * k_per_sk, total_k);
    const uint32_t k_end    = min(k_begin + k_per_sk, total_k);

    const uint d0 = lane * 16u;
    float4 q0, q1, q2, q3;
    if (Q_MXFP8) {
        device const uint8_t *qrow = reinterpret_cast<device const uint8_t *>(a.Q)
            + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kV41Mxfp8QHeadBytes;
        p2_load_q_mxfp8_f4x4(qrow, d0, q0, q1, q2, q3);
    } else {
        device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
            a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
        q0 = float4(q4[0]); q1 = float4(q4[1]); q2 = float4(q4[2]); q3 = float4(q4[3]);
    }

    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float  m_run = -INFINITY, l_run = 0.0f;

    const uint32_t mb_da = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    device const uint8_t *win_slot = a.win_ring
        + ((size_t)a.layer_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
    device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_da + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
        : nullptr;
    device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    const uint32_t w_end = min(k_end, win_len);
    for (uint32_t k = k_begin + sg_id; k < w_end; k += 4u) {
        uint32_t wslot = (win_start + k) & (kWinSize - 1u);
        device const uint8_t *wp = win_slot + (size_t)wslot * (size_t)kWinRowBytes;
        const uchar sc_u8 = wp[512u + (d0 >> 5)];
        const uint4 p = *(device const uint4 *)(wp + d0);
        const uint nan_any = ((((p.x & 0x7F7F7F7Fu) + 0x01010101u) | ((p.y & 0x7F7F7F7Fu) + 0x01010101u) |
                               ((p.z & 0x7F7F7F7Fu) + 0x01010101u) | ((p.w & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u);
        float4 k0, k1, k2, k3;
        if (__builtin_expect(sc_u8 >= 10u && sc_u8 <= 246u && nan_any == 0u, 1)) {
            const float scale = as_type<float>(uint(sc_u8 + 8u) << 23);
            const float2 a0 = float2(as_type<half2>(((p.x & 0x00800080u) << 8) | ((p.x & 0x007F007Fu) << 7))) * scale;
            const uint px8 = p.x >> 8;
            const float2 a1 = float2(as_type<half2>(((px8 & 0x00800080u) << 8) | ((px8 & 0x007F007Fu) << 7))) * scale;
            k0 = float4(bfloat4(float4(a0.x, a1.x, a0.y, a1.y)));
            const float2 b0 = float2(as_type<half2>(((p.y & 0x00800080u) << 8) | ((p.y & 0x007F007Fu) << 7))) * scale;
            const uint py8 = p.y >> 8;
            const float2 b1 = float2(as_type<half2>(((py8 & 0x00800080u) << 8) | ((py8 & 0x007F007Fu) << 7))) * scale;
            k1 = float4(bfloat4(float4(b0.x, b1.x, b0.y, b1.y)));
            const float2 c0 = float2(as_type<half2>(((p.z & 0x00800080u) << 8) | ((p.z & 0x007F007Fu) << 7))) * scale;
            const uint pz8 = p.z >> 8;
            const float2 c1 = float2(as_type<half2>(((pz8 & 0x00800080u) << 8) | ((pz8 & 0x007F007Fu) << 7))) * scale;
            k2 = float4(bfloat4(float4(c0.x, c1.x, c0.y, c1.y)));
            const float2 d0f = float2(as_type<half2>(((p.w & 0x00800080u) << 8) | ((p.w & 0x007F007Fu) << 7))) * scale;
            const uint pw8 = p.w >> 8;
            const float2 d1f = float2(as_type<half2>(((pw8 & 0x00800080u) << 8) | ((pw8 & 0x007F007Fu) << 7))) * scale;
            k3 = float4(bfloat4(float4(d0f.x, d1f.x, d0f.y, d1f.y)));
        } else {
            k0 = e4m3_x4_scale_bf(p.x, sc_u8);
            k1 = e4m3_x4_scale_bf(p.y, sc_u8);
            k2 = e4m3_x4_scale_bf(p.z, sc_u8);
            k3 = e4m3_x4_scale_bf(p.w, sc_u8);
        }
        float dp = (dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3));
        float score = simd_sum(dp) * kScaleQ;
        float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
        float al, p_f;
        if (isnan(m_new)) {
            al = NAN; p_f = NAN;
        } else if (m_run == -INFINITY) {
            al = 0.0f; p_f = (score > -INFINITY) ? 1.0f : 0.0f;
        } else if (score <= m_run) {
            al = 1.0f; p_f = softmax_exp(score - m_run);
        } else {
            al = softmax_exp(m_run - score); p_f = 1.0f;
        }
        if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
        o0 = fma(k0, float4(p_f), o0);
        o1 = fma(k1, float4(p_f), o1);
        o2 = fma(k2, float4(p_f), o2);
        o3 = fma(k3, float4(p_f), o3);
        l_run = l_run * al + p_f;
        m_run = m_new;
    }

    if (pt_slot != nullptr && tk_slot != nullptr && k_end > win_len) {
        uint32_t p_beg = (k_begin > win_len) ? (k_begin - win_len) : 0u;
        uint32_t p_end = k_end - win_len;
        for (uint32_t pk = p_beg + sg_id; pk < p_end; pk += 4u) {
            int32_t cr = tk_slot[pk];
            if (cr < 0 || uint32_t(cr) >= avail_comp || (uint32_t(cr) >> 7) >= kMaxPagesPerSeq) continue;
            int32_t phys = pt_slot[uint32_t(cr) >> 7];
            if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
            device const uint8_t *pp = resolve_kv_pool_row(a, phys * int32_t(kPageRows) + (cr & int32_t(kPageRows - 1u)));
            if (pp == nullptr) continue;
            const float sc_x = v41_e4m3fn_to_f32(pp[256u + lane]) * 16384.0f;
            const uint2 p = *(device const uint2 *)(pp + lane * 8u);
            float4 k0, k1, k2, k3;
            fp4_x8_scale_bf(p.x, sc_x, k0, k1);
            fp4_x8_scale_bf(p.y, sc_x, k2, k3);
            float dp = (dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3));
            float score = simd_sum(dp) * kScaleQ;
            float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
            float al, p_f;
            if (isnan(m_new)) {
                al = NAN; p_f = NAN;
            } else if (m_run == -INFINITY) {
                al = 0.0f; p_f = (score > -INFINITY) ? 1.0f : 0.0f;
            } else if (score <= m_run) {
                al = 1.0f; p_f = softmax_exp(score - m_run);
            } else {
                al = softmax_exp(m_run - score); p_f = 1.0f;
            }
            if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
            o0 = fma(k0, float4(p_f), o0);
            o1 = fma(k1, float4(p_f), o1);
            o2 = fma(k2, float4(p_f), o2);
            o3 = fma(k3, float4(p_f), o3);
            l_run = l_run * al + p_f;
            m_run = m_new;
        }
    }

    threadgroup float  *tg_m = tg.tg_m;
    threadgroup float  *tg_l = tg.tg_l;
    threadgroup float4 *tg_o = tg.tg_o;
    threadgroup uint   *is_last_tg = tg.is_last_tg;
    if (lane == 0u) { tg_m[sg_id] = m_run; tg_l[sg_id] = l_run; }
    tg_o[sg_id * 128u + lane * 4u + 0u] = o0;
    tg_o[sg_id * 128u + lane * 4u + 1u] = o1;
    tg_o[sg_id * 128u + lane * 4u + 2u] = o2;
    tg_o[sg_id * 128u + lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device coherent(device) float  *c_part_m = reinterpret_cast<device coherent(device) float  *>(a.part_m);
    device coherent(device) float  *c_part_l = reinterpret_cast<device coherent(device) float  *>(a.part_l);
    device coherent(device) float4 *c_part_o = reinterpret_cast<device coherent(device) float4 *>(a.part_o);

    if (sg_id == 0u) {
        bool saw_nan = isnan(tg_m[0]) || isnan(tg_m[1]) || isnan(tg_m[2]) || isnan(tg_m[3]) ||
                       isnan(tg_l[0]) || isnan(tg_l[1]) || isnan(tg_l[2]) || isnan(tg_l[3]);
        float mmax = saw_nan ? NAN : max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float ltot = saw_nan ? NAN : 0.0f;
        float4 f0 = saw_nan ? float4(NAN) : float4(0.0f);
        float4 f1 = saw_nan ? float4(NAN) : float4(0.0f);
        float4 f2 = saw_nan ? float4(NAN) : float4(0.0f);
        float4 f3 = saw_nan ? float4(NAN) : float4(0.0f);
        if (!saw_nan && mmax > -INFINITY) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                float ms = tg_m[s], ls = tg_l[s];
                if (ls > 0.0f && ms > -INFINITY) {
                    float w = (ms == mmax) ? 1.0f : softmax_exp(ms - mmax);
                    ltot += ls * w;
                    f0 = fma(tg_o[s * 128u + lane * 4u + 0u], float4(w), f0);
                    f1 = fma(tg_o[s * 128u + lane * 4u + 1u], float4(w), f1);
                    f2 = fma(tg_o[s * 128u + lane * 4u + 2u], float4(w), f2);
                    f3 = fma(tg_o[s * 128u + lane * 4u + 3u], float4(w), f3);
                }
            }
        }
        const size_t m_off = ((size_t)b * (size_t)sk_n + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h;
        if (lane == 0u) { c_part_m[m_off] = mmax; c_part_l[m_off] = ltot; }
        const size_t o_off = m_off * 128ULL + (size_t)lane * 4ULL;
        if (PART_O_BF16) {
            const float inv_s = (!saw_nan && ltot > 0.0f) ? (1.0f / ltot) : 0.0f;
            device coherent(device) bfloat4 *c_part_ob =
                reinterpret_cast<device coherent(device) bfloat4 *>(a.part_o);
            c_part_ob[o_off + 0u] = bfloat4(saw_nan ? float4(NAN) : (f0 * inv_s));
            c_part_ob[o_off + 1u] = bfloat4(saw_nan ? float4(NAN) : (f1 * inv_s));
            c_part_ob[o_off + 2u] = bfloat4(saw_nan ? float4(NAN) : (f2 * inv_s));
            c_part_ob[o_off + 3u] = bfloat4(saw_nan ? float4(NAN) : (f3 * inv_s));
        } else {
            c_part_o[o_off + 0u] = f0; c_part_o[o_off + 1u] = f1;
            c_part_o[o_off + 2u] = f2; c_part_o[o_off + 3u] = f3;
        }
    }

    // Per-(b, h) self-resetting Last-Arriver barrier (ZERO spin cycles, ZERO merge dispatch, ZERO device barrier!)
    // Tail at part_m + 8192 holds 128 * 64 = 8,192 counters (32 KiB tail in state_pool.mm!).
    device coherent(device) atomic_uint *head_done =
        reinterpret_cast<device coherent(device) atomic_uint *>(a.part_m + 8192u);
    const size_t ctr_idx = (size_t)b * (size_t)kNumHeads + (size_t)h;
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&head_done[ctr_idx], 1u, memory_order_acq_rel, mem_flags::mem_device);
        const uint last = (prev + 1u == sk_n) ? 1u : 0u;
        is_last_tg[0] = last;
        if (last != 0u) {
            atomic_store_explicit(&head_done[ctr_idx], 0u, memory_order_relaxed, mem_flags::mem_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last_tg[0] == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);

    // Last TG merges all sk_n SLC-hot splits + unified attn_sink + register-only epilogue!
    if (sg_id == 0u) {
        float sk_v = a.attn_sink[h];
        bool saw_nan = isnan(sk_v);
        float mmax = saw_nan ? NAN : sk_v;
        for (uint s = 0u; s < sk_n; ++s) {
            const size_t mo = ((size_t)b * (size_t)sk_n + (size_t)s) * (size_t)kNumHeads + (size_t)h;
            float ms = c_part_m[mo], ls = c_part_l[mo];
            if (isnan(ms) || isnan(ls)) saw_nan = true;
            else mmax = max(mmax, ms);
        }
        float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));
        float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (!saw_nan) {
            for (uint s = 0u; s < sk_n; ++s) {
                const size_t mo = ((size_t)b * (size_t)sk_n + (size_t)s) * (size_t)kNumHeads + (size_t)h;
                float ms = c_part_m[mo], ls = c_part_l[mo];
                if (ls > 0.0f && ms > -INFINITY) {
                    float w = (ms == mmax) ? 1.0f : softmax_exp(ms - mmax);
                    ltot += ls * w;
                    const size_t oo = mo * 128ULL + (size_t)lane * 4ULL;
                    if (PART_O_BF16) {
                        const float wn = ls * w;
                        device coherent(device) bfloat4 *c_part_ob =
                            reinterpret_cast<device coherent(device) bfloat4 *>(a.part_o);
                        f0 = fma(float4(c_part_ob[oo + 0u]), float4(wn), f0);
                        f1 = fma(float4(c_part_ob[oo + 1u]), float4(wn), f1);
                        f2 = fma(float4(c_part_ob[oo + 2u]), float4(wn), f2);
                        f3 = fma(float4(c_part_ob[oo + 3u]), float4(wn), f3);
                    } else {
                        f0 = fma(c_part_o[oo + 0u], float4(w), f0);
                        f1 = fma(c_part_o[oo + 1u], float4(w), f1);
                        f2 = fma(c_part_o[oo + 2u], float4(w), f2);
                        f3 = fma(c_part_o[oo + 3u], float4(w), f3);
                    }
                }
            }
        }
        float inv = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
        f0 = saw_nan ? float4(NAN) : float4(bfloat4(f0 * inv));
        f1 = saw_nan ? float4(NAN) : float4(bfloat4(f1 * inv));
        f2 = saw_nan ? float4(NAN) : float4(bfloat4(f2 * inv));
        f3 = saw_nan ? float4(NAN) : float4(bfloat4(f3 * inv));
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
            a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
        if (a.do_epilogue != 0u) {
            if (lane >= 28u) {
                const uint pbase = (lane - 28u) * 8u;
                float cs, sn;
                p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); f0.xy = p2_rot_bf16_f2(f0.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); f0.zw = p2_rot_bf16_f2(f0.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 2u, cs, sn); f1.xy = p2_rot_bf16_f2(f1.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 3u, cs, sn); f1.zw = p2_rot_bf16_f2(f1.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 4u, cs, sn); f2.xy = p2_rot_bf16_f2(f2.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 5u, cs, sn); f2.zw = p2_rot_bf16_f2(f2.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 6u, cs, sn); f3.xy = p2_rot_bf16_f2(f3.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 7u, cs, sn); f3.zw = p2_rot_bf16_f2(f3.zw, cs, sn);
            }
            float4 m4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            float amax = max(1e-4f, max(max(m4.x, m4.y), max(m4.z, m4.w)));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            float sc = act_scale_e4m3(amax);
            dst4[0] = bfloat4(float4(v41_round_e4m3_act_quant(f0.x, sc), v41_round_e4m3_act_quant(f0.y, sc),
                                     v41_round_e4m3_act_quant(f0.z, sc), v41_round_e4m3_act_quant(f0.w, sc)));
            dst4[1] = bfloat4(float4(v41_round_e4m3_act_quant(f1.x, sc), v41_round_e4m3_act_quant(f1.y, sc),
                                     v41_round_e4m3_act_quant(f1.z, sc), v41_round_e4m3_act_quant(f1.w, sc)));
            dst4[2] = bfloat4(float4(v41_round_e4m3_act_quant(f2.x, sc), v41_round_e4m3_act_quant(f2.y, sc),
                                     v41_round_e4m3_act_quant(f2.z, sc), v41_round_e4m3_act_quant(f2.w, sc)));
            dst4[3] = bfloat4(float4(v41_round_e4m3_act_quant(f3.x, sc), v41_round_e4m3_act_quant(f3.y, sc),
                                     v41_round_e4m3_act_quant(f3.z, sc), v41_round_e4m3_act_quant(f3.w, sc)));
        } else {
            dst4[0] = bfloat4(f0); dst4[1] = bfloat4(f1); dst4[2] = bfloat4(f2); dst4[3] = bfloat4(f3);
        }
    }
}

kernel void v41_p2_reg_alu_b1_sk4_fused(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup P2RegAluFusedTg tg;
    v41_p2_reg_alu_b1_sk4_fused_impl<false, false>(a, tgid, tid, sg_id, lane, tg);
}

kernel void v41_p2_reg_alu_b1_sk4_fused_tb3(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    threadgroup P2RegAluFusedTg tg;
    v41_p2_reg_alu_b1_sk4_fused_impl<true, true>(a, tgid, tid, sg_id, lane, tg);
}

// ============================================================================
// KERNEL 2: L0..L1 / C_LEN==0 High-Occupancy Half-D Tiled SWA Kernel (BK=16, HG=4 -> 32 TGs at B=1!)
//   4 SGs (128 threads), 16 heads/TG, Grid = (SK, B, 4), SK = min(8, ceil(80/(4*B)))
//   Static TGMem = 9,476 B (9.25 KiB <= 16,368 B -> MTL_SHADER_VALIDATION=1 safe: ~18.96 KiB << 32 KiB!)
//   Tiles D=512 in two 256-dim halves inside 8 KiB kv_bf[16*256] (upper half reused directly for PV!),
//   satisfies MPPTensorOpsMatMul2dImpl.h:6364 & :6395 (k%16==0, qk=(16,16,32), pv=(16,32,16)).
// ============================================================================
template <bool Q_MXFP8, bool PART_O_BF16>
static inline void v41_p2_bk16_hg4_swa_impl(
    constant V41DecodeAttnArgs &a,
    uint3 tgid,
    uint  tid,
    uint  sg_id,
    threadgroup P2Bk16Hg4Tg &tg,
    threadgroup bfloat *q_tb3_tg)
{
    uint sk_id = tgid.x, b = tgid.y, hg = tgid.z;
    if (b >= a.B || hg >= 4u) return;

    threadgroup bfloat   *kv_bf = tg.kv_bf; // 8,192 B: 256-dim half tile (aliased as o_stage[16*128] = 8,192 B in epilogue!)
    threadgroup float    *s_tg  = tg.s_tg;  // 1,024 B (aliased with p_tg[16*16] = 512 B)
    threadgroup float    *m_sh  = tg.m_sh;
    threadgroup float    *l_sh  = tg.l_sh;
    threadgroup float    *al_sh = tg.al_sh; // 192 B
    threadgroup uint64_t *row_ptr_tg = tg.row_ptr_tg; //   128 B
    threadgroup uint64_t *tg_ptrs = tg.tg_ptrs;       //    24 B
    threadgroup uint32_t *tg_u = tg.tg_u;             //    16 B
    threadgroup atomic_uint &any_rescale_tg = tg.any_rescale_tg;  // 4 B -> Total = 9,580 B <= 16,368 B!
    threadgroup bfloat  *p_tg    = reinterpret_cast<threadgroup bfloat *>(s_tg);
    threadgroup float   *o_stage = reinterpret_cast<threadgroup float *>(kv_bf);

    uint h_base = hg * 16u;
    if (tid == 0u) {
        uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t mb_tg = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        if (slot_id >= mb_tg) {
            tg_u[0] = 0u; tg_u[1] = 0u; tg_u[2] = 0u; tg_u[3] = 0u;
            tg_ptrs[0] = 0ULL; tg_ptrs[1] = 0ULL; tg_ptrs[2] = 0ULL;
        } else {
            int32_t  pos        = a.slot_pos[slot_id];
            uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
            uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
            uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
            uint32_t pool_len   = min(avail_comp, kIdxTopK);
            tg_u[0] = win_len;
            tg_u[1] = win_start;
            tg_u[2] = avail_comp;
            tg_u[3] = win_len + pool_len;
            device const uint8_t *win_slot = a.win_ring
                + ((size_t)a.layer_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
            device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
                ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
                : nullptr;
            device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
            if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
                tk_slot += (kIdxTopK - pool_len);
            }
            tg_ptrs[0] = reinterpret_cast<uint64_t>(win_slot);
            tg_ptrs[1] = reinterpret_cast<uint64_t>(pt_slot);
            tg_ptrs[2] = reinterpret_cast<uint64_t>(tk_slot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t total_k = tg_u[3];

    uint32_t n_tiles  = (total_k + 15u) / 16u;
    uint32_t t_per_sk = (n_tiles + a.SK - 1u) / a.SK;
    uint32_t t_start  = sk_id * t_per_sk;
    uint32_t t_end    = min(t_start + t_per_sk, n_tiles);

    if (t_start >= t_end) {
        if (a.SK == 1u) {
            device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(
                a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim);
            for (uint i = tid; i < 16u * 128u; i += 128u) O4[i] = bfloat4(bfloat(0.0f));
        } else if (tid < 16u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = -INFINITY;
            a.part_l[moff] = 0.0f;
        }
        return;
    }

    if (tid < 16u) { m_sh[tid] = -INFINITY; l_sh[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Satisfies MPPTensorOpsMatMul2dImpl.h:6364 & :6395 (k%16==0, qk=(16,16,16), pv=(16,32,16))!
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;
    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> mm_pv;

    using dv_bf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tg_bf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tg_f32  = tensor<threadgroup float,  dextents<int, 2>, tensor_inline>;

    tg_bf16 tKV(kv_bf, dextents<int, 2>(256, 16));
    tg_f32  tS(s_tg,   dextents<int, 2>(16, 16));
    tg_bf16 tP(p_tg,   dextents<int, 2>(16, 16));

    // 4 accumulators per SG (each SG owns 128 output dims = 4 x 32 dims)
    auto o0 = mm_pv.get_destination_cooperative_tensor<tg_bf16, decltype(tKV.slice<32, 16>(0, 0)), float>();
    auto o1 = mm_pv.get_destination_cooperative_tensor<tg_bf16, decltype(tKV.slice<32, 16>(0, 0)), float>();
    auto o2 = mm_pv.get_destination_cooperative_tensor<tg_bf16, decltype(tKV.slice<32, 16>(0, 0)), float>();
    auto o3 = mm_pv.get_destination_cooperative_tensor<tg_bf16, decltype(tKV.slice<32, 16>(0, 0)), float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
    }

    auto decode_half = [&](uint d_base_off) {
        const uint r_dec = tid >> 3;
        const uint d_dec_half = (tid & 7u) * 32u;
        uint64_t tagged = row_ptr_tg[r_dec];
        uint d_src = d_base_off + d_dec_half;
        threadgroup bfloat *dst = kv_bf + r_dec * 256u + d_dec_half;
        #pragma clang loop unroll(disable)
        for (uint h2 = 0u; h2 < 2u; ++h2) {
            decode_tagged_16_lut(tagged, d_src + h2 * 16u, dst + h2 * 16u);
        }
    };

    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        if (tid < 16u) {
            uint32_t k0 = tile * 16u, valid_rows = min(16u, tg_u[3] - k0);
            row_ptr_tg[tid] = (tid < valid_rows)
                ? resolve_key_tagged_ptr(a, k0 + tid, tg_u[0], tg_u[1], tg_u[2],
                    reinterpret_cast<device const uint8_t *>(tg_ptrs[0]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[1]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[2]))
                : 0ULL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            device bfloat *Q_ptr = a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
            dv_bf16 tQ_full(Q_ptr, dextents<int, 2>(512, 16));
            // QK^T half 0 (d = 0..255) — scope sT so it dies before decode_half(256u) -> 0B stack spill!
            decode_half(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto sT = mm_qk.get_destination_cooperative_tensor<
                    decltype(tQ_full.slice<16, 16>(0, 0)), decltype(tKV.slice<16, 16>(0, 0)), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < sT.get_capacity(); ++i) sT[i] = 0.0f;
                if (Q_MXFP8) {
                    tg_bf16 tQ_stg(q_tb3_tg, dextents<int, 2>(64, 16));
                    device const uint8_t *q_mx = reinterpret_cast<device const uint8_t *>(a.Q);
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 256; k += 64) {
                        p2_decode_q_mxfp8_tile_to_tg(q_mx, b, h_base, 16u, uint(k), 64u, tid, 128u, q_tb3_tg);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma clang loop unroll(disable)
                        for (int kk = 0; kk < 64; kk += 16) {
                            auto sQ = tQ_stg.slice<16, 16>(kk, 0);
                            auto sK = tKV.slice<16, 16>(k + kk, 0);
                            mm_qk.run(sQ, sK, sT);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 256; k += 16) {
                        auto sQ = tQ_full.slice<16, 16>(k, 0);
                        auto sK = tKV.slice<16, 16>(k, 0);
                        mm_qk.run(sQ, sK, sT);
                    }
                }
                sT.store(tS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // QK^T half 1 (d = 256..511) — kept resident in kv_bf for immediate upper-half PV!
            decode_half(256u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto sT = mm_qk.get_destination_cooperative_tensor<
                    decltype(tQ_full.slice<16, 16>(0, 0)), decltype(tKV.slice<16, 16>(0, 0)), float>();
                sT.load(tS);
                if (Q_MXFP8) {
                    tg_bf16 tQ_stg(q_tb3_tg, dextents<int, 2>(64, 16));
                    device const uint8_t *q_mx = reinterpret_cast<device const uint8_t *>(a.Q);
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 256; k += 64) {
                        p2_decode_q_mxfp8_tile_to_tg(q_mx, b, h_base, 16u, uint(256 + k), 64u, tid, 128u, q_tb3_tg);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        #pragma clang loop unroll(disable)
                        for (int kk = 0; kk < 64; kk += 16) {
                            auto sQ = tQ_stg.slice<16, 16>(kk, 0);
                            auto sK = tKV.slice<16, 16>(k + kk, 0);
                            mm_qk.run(sQ, sK, sT);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (int k = 0; k < 256; k += 16) {
                        auto sQ = tQ_full.slice<16, 16>(256 + k, 0);
                        auto sK = tKV.slice<16, 16>(k, 0);
                        mm_qk.run(sQ, sK, sT);
                    }
                }
                sT.store(tS);
            }
        }
        if (tid == 0u) atomic_store_explicit(&any_rescale_tg, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 128 threads = 16 heads x 8 lanes/head (2 keys/lane)
        uint h_loc = tid >> 3, l8 = tid & 7u, k_base = l8 * 2u;
        float sv0 = (row_ptr_tg[k_base]      != 0ULL) ? (s_tg[h_loc * 16u + k_base]      * kScaleQ) : -INFINITY;
        float sv1 = (row_ptr_tg[k_base + 1u] != 0ULL) ? (s_tg[h_loc * 16u + k_base + 1u] * kScaleQ) : -INFINITY;
        uint saw_nan = uint(isnan(sv0) || isnan(sv1));
        saw_nan |= simd_shuffle_xor(saw_nan, 1u);
        saw_nan |= simd_shuffle_xor(saw_nan, 2u);
        saw_nan |= simd_shuffle_xor(saw_nan, 4u);
        float m_loc = max(sv0, sv1);
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
        m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
        if (saw_nan != 0u) m_loc = NAN;

        float m_old = m_sh[h_loc];
        float m_new = (isnan(m_old) || isnan(m_loc)) ? NAN : max(m_old, m_loc);
        float al = isnan(m_new)
            ? NAN
            : ((m_old == -INFINITY || m_old == m_new) ? ((m_old == -INFINITY) ? 0.0f : 1.0f) : softmax_exp(m_old - m_new));
        float p0 = isnan(m_new) ? NAN : ((sv0 > -INFINITY && m_new > -INFINITY) ? softmax_exp(sv0 - m_new) : 0.0f);
        float p1 = isnan(m_new) ? NAN : ((sv1 > -INFINITY && m_new > -INFINITY) ? softmax_exp(sv1 - m_new) : 0.0f);
        float l_loc = p0 + p1;
        l_loc += simd_shuffle_xor(l_loc, 1u);
        l_loc += simd_shuffle_xor(l_loc, 2u);
        l_loc += simd_shuffle_xor(l_loc, 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading s_tg before overwriting p_tg!
        p_tg[h_loc * 16u + k_base]      = bfloat(p0);
        p_tg[h_loc * 16u + k_base + 1u] = bfloat(p1);
        if (l8 == 0u) {
            m_sh[h_loc] = m_new;
            l_sh[h_loc] = l_sh[h_loc] * al + l_loc;
            al_sh[h_loc] = al;
            if (tile > t_start && al != 1.0f) {
                atomic_store_explicit(&any_rescale_tg, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tile > t_start && atomic_load_explicit(&any_rescale_tg, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                float f = al_sh[uint(o0.get_multidimensional_index(i)[1])];
                o0[i] *= f; o1[i] *= f; o2[i] *= f; o3[i] *= f;
            }
        }

        // Upper-half PV (sg_id in {2, 3} -> d = 256..511, ALREADY in kv_bf!)
        if (sg_id >= 2u) {
            const int sg_d_half = int(sg_id & 1u) * 128;
            auto sV0 = tKV.slice<32, 16>(sg_d_half +  0, 0); mm_pv.run(tP, sV0, o0);
            auto sV1 = tKV.slice<32, 16>(sg_d_half + 32, 0); mm_pv.run(tP, sV1, o1);
            auto sV2 = tKV.slice<32, 16>(sg_d_half + 64, 0); mm_pv.run(tP, sV2, o2);
            auto sV3 = tKV.slice<32, 16>(sg_d_half + 96, 0); mm_pv.run(tP, sV3, o3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Lower-half PV (sg_id in {0, 1} -> d = 0..255)
        decode_half(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id < 2u) {
            const int sg_d_half = int(sg_id & 1u) * 128;
            auto sV0 = tKV.slice<32, 16>(sg_d_half +  0, 0); mm_pv.run(tP, sV0, o0);
            auto sV1 = tKV.slice<32, 16>(sg_d_half + 32, 0); mm_pv.run(tP, sV1, o1);
            auto sV2 = tKV.slice<32, 16>(sg_d_half + 64, 0); mm_pv.run(tP, sV2, o2);
            auto sV3 = tKV.slice<32, 16>(sg_d_half + 96, 0); mm_pv.run(tP, sV3, o3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (a.SK == 1u) {
        if (tid < 16u) {
            float m_kv = m_sh[tid], lo = l_sh[tid], sk_v = a.attn_sink[h_base + tid];
            if (isnan(m_kv) || isnan(lo) || isnan(sk_v)) {
                al_sh[tid] = NAN;
            } else {
                float m_fin = max(m_kv, sk_v);
                float sc_o = (m_kv > -INFINITY) ? softmax_exp(m_kv - m_fin) : 0.0f;
                float sk_w = (sk_v > -INFINITY) ? softmax_exp(sk_v - m_fin) : 0.0f;
                float den  = lo * sc_o + sk_w;
                al_sh[tid] = (den > 0.0f) ? (sc_o / den) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat *O_base = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        uint h_ep = tid >> 3, l8_ep = tid & 7u;
        tg_f32 tOStage(o_stage, dextents<int, 2>(128, 16));
        for (uint sl = 0; sl < 4u; ++sl) {
            if (sg_id == sl) {
                auto s0 = tOStage.slice<32, 16>( 0, 0); o0.store(s0);
                auto s1 = tOStage.slice<32, 16>(32, 0); o1.store(s1);
                auto s2 = tOStage.slice<32, 16>(64, 0); o2.store(s2);
                auto s3 = tOStage.slice<32, 16>(96, 0); o3.store(s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // 128 threads = 16 heads x 8 lanes/head (16 dims/lane = 128 dims, zero float v[16] stack!)
            uint d_loc = l8_ep * 16u;
            float sc_h = al_sh[h_ep];
            threadgroup float *row_p = o_stage + h_ep * 128u + d_loc;
            device bfloat *dst = O_base + (size_t)h_ep * 512ULL + sl * 128u + d_loc;
            if (a.do_epilogue != 0u) {
                float amax = 1e-4f;
                #pragma clang loop unroll(disable)
                for (uint p = 0u; p < 8u; ++p) {
                    float x0 = float(bfloat(row_p[p * 2u + 0u] * sc_h));
                    float x1 = float(bfloat(row_p[p * 2u + 1u] * sc_h));
                    if (sl == 3u && l8_ep >= 4u) {
                        uint pi = (l8_ep - 4u) * 8u + p;
                        float cs, sn;
                        p2_get_inv_rope_cs(a, b, pi, cs, sn);
                        p2_rot_bf16(x0, x1, cs, sn, x0, x1);
                    }
                    row_p[p * 2u + 0u] = x0;
                    row_p[p * 2u + 1u] = x1;
                    amax = max(amax, max(abs(x0), abs(x1)));
                }
                amax = max(amax, simd_shuffle_xor(amax, 1u));
                float sc = act_scale_e4m3(amax);
                #pragma clang loop unroll(disable)
                for (uint j = 0u; j < 16u; ++j) dst[j] = q_e4m3_exact(row_p[j], sc);
            } else {
                #pragma clang loop unroll(disable)
                for (uint j = 0u; j < 16u; ++j) dst[j] = bfloat(row_p[j] * sc_h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        uint h_w = tid >> 3, l8_w = tid & 7u;
        tg_f32 tOStage(o_stage, dextents<int, 2>(128, 16));
        for (uint sl = 0; sl < 4u; ++sl) {
            if (sg_id == sl) {
                auto s0 = tOStage.slice<32, 16>( 0, 0); o0.store(s0);
                auto s1 = tOStage.slice<32, 16>(32, 0); o1.store(s1);
                auto s2 = tOStage.slice<32, 16>(64, 0); o2.store(s2);
                auto s3 = tOStage.slice<32, 16>(96, 0); o3.store(s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float4 *src4 = reinterpret_cast<threadgroup float4 *>(o_stage + h_w * 128u + l8_w * 16u);
            if constexpr (PART_O_BF16) {
                device bfloat *PO_bf = reinterpret_cast<device bfloat *>(a.part_o) + (((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
                const float ls_w = l_sh[h_w];
                const float inv_w = (ls_w > 0.0f && !isnan(ls_w)) ? (1.0f / ls_w) : 0.0f;
                device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(PO_bf + (size_t)h_w * 512ULL + sl * 128u + l8_w * 16u);
                dst4[0] = bfloat4(src4[0] * inv_w); dst4[1] = bfloat4(src4[1] * inv_w);
                dst4[2] = bfloat4(src4[2] * inv_w); dst4[3] = bfloat4(src4[3] * inv_w);
            } else {
                device float *PO = a.part_o + (((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
                device float4 *dst4 = reinterpret_cast<device float4 *>(PO + (size_t)h_w * 512ULL + sl * 128u + l8_w * 16u);
                dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid < 16u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = m_sh[tid];
            a.part_l[moff] = l_sh[tid];
        }
    }
}

kernel void v41_p2_bk16_hg4_swa(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup P2Bk16Hg4Tg tg;
    v41_p2_bk16_hg4_swa_impl<false, false>(a, tgid, tid, sg_id, tg, tg.kv_bf);
}

kernel void v41_p2_bk16_hg4_swa_tb3(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup P2Bk16Hg4Tg tg;
    threadgroup bfloat q_tb3_tg[16 * 64]; // 2,048 B only in opt-in TB3 PSO (default P2Bk16Hg4Tg stays 9,580 B!)
    v41_p2_bk16_hg4_swa_impl<true, true>(a, tgid, tid, sg_id, tg, q_tb3_tg);
}

// ============================================================================
// KERNEL 3: B=8 (SK=10) & B=16..48 (B=32 SK=4) 32-Heads/TG Pure-ALU NAX BK=64
//   Grid = (SK, B, 2), 8 SGs (256 thr), 32 heads/TG -> 64 acc GPRs/thread
//   Single-pass pv_desc(16, 16, 16),
//   Static TGMem = 13,228 B (<= 13,328 B <= 16,368 B -> 2 TGs/core & MTL_SHADER_VALIDATION=1 safe!)
// ============================================================================
template <bool Q_MXFP8, bool PART_O_BF16>
static inline void v41_p2_nax_h64_bk64_impl(
    constant V41DecodeAttnArgs &a,
    uint3 tgid,
    uint  tid,
    threadgroup P2NaxH64Tg &tg)
{
    uint sk_id = tgid.x, b = tgid.y, hg = tgid.z;
    if (b >= a.B || hg >= 2u) return;

    // 8,192 B (kv_bf[64*64] / s_tg[32*64] / o_stage[32*64]) + 4,096 B (p_tg[32*64])
    // + 384 B (m/l/al) + 512 B (row_ptr_tg[64]) + 44 B (tg_ptrs/tg_u/any_rescale) = 13,228 B <= 13,328 B!
    threadgroup float    *smem_f = tg.smem_f;
    threadgroup bfloat   *p_tg   = tg.p_tg;
    threadgroup float    *m_sh   = tg.m_sh;
    threadgroup float    *l_sh   = tg.l_sh;
    threadgroup float    *al_sh  = tg.al_sh;
    threadgroup uint64_t *row_ptr_tg = tg.row_ptr_tg;
    threadgroup uint64_t *tg_ptrs = tg.tg_ptrs;
    threadgroup uint32_t *tg_u = tg.tg_u;
    threadgroup atomic_uint &any_rescale_tg = tg.any_rescale_tg;
    threadgroup bfloat  *kv_bf = reinterpret_cast<threadgroup bfloat *>(smem_f);

    uint h_base = hg * 32u;
    if (tid == 0u) {
        uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t mb_tg = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        if (slot_id >= mb_tg) {
            tg_u[0] = 0u; tg_u[1] = 0u; tg_u[2] = 0u; tg_u[3] = 0u;
            tg_ptrs[0] = 0ULL; tg_ptrs[1] = 0ULL; tg_ptrs[2] = 0ULL;
        } else {
            int32_t  pos        = a.slot_pos[slot_id];
            uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
            uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
            uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
            uint32_t pool_len   = min(avail_comp, kIdxTopK);
            tg_u[0] = win_len;
            tg_u[1] = win_start;
            tg_u[2] = avail_comp;
            tg_u[3] = win_len + pool_len;
            device const uint8_t *win_slot = a.win_ring
                + ((size_t)a.layer_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
            device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
                ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
                : nullptr;
            device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
            if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
                tk_slot += (kIdxTopK - pool_len);
            }
            tg_ptrs[0] = reinterpret_cast<uint64_t>(win_slot);
            tg_ptrs[1] = reinterpret_cast<uint64_t>(pt_slot);
            tg_ptrs[2] = reinterpret_cast<uint64_t>(tk_slot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t total_k = tg_u[3];

    uint32_t n_tiles  = (total_k + 63u) / 64u;
    uint32_t t_per_sk = (n_tiles + a.SK - 1u) / a.SK;
    uint32_t t_start  = sk_id * t_per_sk;
    uint32_t t_end    = min(t_start + t_per_sk, n_tiles);

    if (t_start >= t_end) {
        if (a.SK == 1u) {
            device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(
                a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim);
            for (uint i = tid; i < 32u * 128u; i += 256u) O4[i] = bfloat4(bfloat(0.0f));
        } else if (tid < 32u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = -INFINITY;
            a.part_l[moff] = 0.0f;
        }
        return;
    }

    if (tid < 32u) { m_sh[tid] = -INFINITY; l_sh[tid] = 0.0f; al_sh[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_m = int(tid >> 7) * 16;
    const int sg_n = int((tid >> 5) & 3u) * 16;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> mm_qk;
    matmul2d<pv_desc, execution_simdgroup> mm_pv;

    using dv_bf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tg_bf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tg_f32  = tensor<threadgroup float,  dextents<int, 2>, tensor_inline>;

    tg_bf16 tKV(kv_bf, dextents<int, 2>(64, 64));
    tg_f32  tS(smem_f, dextents<int, 2>(64, 32));
    tg_bf16 tP(p_tg,   dextents<int, 2>(64, 32));

    using tg_p_sl = decltype(tP.slice<16, 16>(0, 0));
    using tg_v_sl = decltype(tKV.slice<16, 16>(0, 0));
    auto o0 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o1 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o2 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o3 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o4 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o5 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o6 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o7 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    device bfloat *Q_ptr = a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
    dv_bf16 tQ_full(Q_ptr, dextents<int, 2>(512, 32));
    uint r_dec = tid >> 2, g_dec = (tid & 3u) * 16u;

    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        if (tid < 64u) {
            uint32_t k0 = tile * 64u, valid_rows = min(64u, tg_u[3] - k0);
            row_ptr_tg[tid] = (tid < valid_rows)
                ? resolve_key_tagged_ptr(a, k0 + tid, tg_u[0], tg_u[1], tg_u[2],
                    reinterpret_cast<device const uint8_t *>(tg_ptrs[0]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[1]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[2]))
                : 0ULL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sT = mm_qk.get_destination_cooperative_tensor<decltype(tQ_full.slice<16, 16>(0, 0)), decltype(tKV.slice<16, 16>(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) sT[i] = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint sl = 0; sl < 8u; ++sl) {
                uint d0 = sl * 64u;
                decode_tagged_16_lut<true>(row_ptr_tg[r_dec], d0 + g_dec, kv_bf + r_dec * 64u + g_dec);
                if (Q_MXFP8) {
                    // Reuse idle p_tg[32 * 64] (4,096 B) during QK -> 0 B extra TGMem!
                    p2_decode_q_mxfp8_tile_to_tg(
                        reinterpret_cast<device const uint8_t *>(a.Q), b, h_base, 32u, d0, 64u, tid, 256u, p_tg);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 64; kk += 16) {
                    auto sK = tKV.slice<16, 16>(kk, sg_n);
                    if (Q_MXFP8) {
                        auto sQ = tP.slice<16, 16>(kk, sg_m);
                        mm_qk.run(sQ, sK, sT);
                    } else {
                        auto sQ = tQ_full.slice<16, 16>(int(d0) + kk, sg_m);
                        mm_qk.run(sQ, sK, sT);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            auto tS_sg = tS.slice<16, 16>(sg_n, sg_m);
            sT.store(tS_sg);
        }

        if (tid == 0u) atomic_store_explicit(&any_rescale_tg, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint h_loc = tid >> 3, l8 = tid & 7u, k_base = l8 * 8u;
        p2_softmax_row_8(h_loc, l8, k_base, 0u, (tile > t_start), smem_f, row_ptr_tg, m_sh, l_sh, al_sh, p_tg, any_rescale_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tile > t_start && atomic_load_explicit(&any_rescale_tg, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                float f = al_sh[uint(sg_m) + uint(o0.get_multidimensional_index(i)[1])];
                o0[i] *= f; o1[i] *= f; o2[i] *= f; o3[i] *= f;
                o4[i] *= f; o5[i] *= f; o6[i] *= f; o7[i] *= f;
            }
        }

        #define H64_PV_SL(SL, OREG) \
        { \
            uint d0 = (SL) * 64u; \
            decode_tagged_16_lut<true>(row_ptr_tg[r_dec], d0 + g_dec, kv_bf + r_dec * 64u + g_dec); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            for (int kk = 0; kk < 64; kk += 16) { \
                auto sP = tP.slice<16, 16>(kk, sg_m); \
                auto sV = tKV.slice<16, 16>(sg_n, kk); \
                mm_pv.run(sP, sV, OREG); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        H64_PV_SL(0u, o0); H64_PV_SL(1u, o1); H64_PV_SL(2u, o2); H64_PV_SL(3u, o3);
        H64_PV_SL(4u, o4); H64_PV_SL(5u, o5); H64_PV_SL(6u, o6); H64_PV_SL(7u, o7);
        #undef H64_PV_SL
    }

    if (a.SK == 1u) {
        if (tid < 32u) {
            float mo = m_sh[tid], lo = l_sh[tid], sk_v = a.attn_sink[h_base + tid];
            if (isnan(mo) || isnan(lo) || isnan(sk_v)) {
                al_sh[tid] = NAN;
            } else {
                float mf = max(mo, sk_v);
                float sc_o = (mo > -INFINITY) ? softmax_exp(mo - mf) : 0.0f;
                float sk_w = (sk_v > -INFINITY) ? softmax_exp(sk_v - mf) : 0.0f;
                float den  = lo * sc_o + sk_w;
                al_sh[tid] = (den > 0.0f) ? (sc_o / den) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat *O_base = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        uint h_ep = tid >> 3, l8_ep = tid & 7u;
        #define H64_EMIT_SL(SL, CREG) \
        { \
            auto tS_sg = tS.slice<16, 16>(sg_n, sg_m); \
            CREG.store(tS_sg); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint d_loc = l8_ep * 8u; \
            p2_emit_8_epilogue(a, b, (SL), l8_ep, smem_f + h_ep * 64u + d_loc, al_sh[h_ep], \
                               O_base + (size_t)h_ep * 512ULL + (SL) * 64u + d_loc); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        H64_EMIT_SL(0u, o0); H64_EMIT_SL(1u, o1); H64_EMIT_SL(2u, o2); H64_EMIT_SL(3u, o3);
        H64_EMIT_SL(4u, o4); H64_EMIT_SL(5u, o5); H64_EMIT_SL(6u, o6); H64_EMIT_SL(7u, o7);
        #undef H64_EMIT_SL
    } else {
        device float *PO = a.part_o + (((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        device bfloat *PO_bf = reinterpret_cast<device bfloat *>(a.part_o) + (((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        uint h_w = tid >> 3, l8_w = tid & 7u;
        const float ls_w = l_sh[h_w];
        const float inv_w = (ls_w > 0.0f && !isnan(ls_w)) ? (1.0f / ls_w) : 0.0f;
        #define H64_STORE_SL(SL, CREG) \
        { \
            auto tS_sg = tS.slice<16, 16>(sg_n, sg_m); \
            CREG.store(tS_sg); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            threadgroup float4 *src4 = reinterpret_cast<threadgroup float4 *>(smem_f + h_w * 64u + l8_w * 8u); \
            if (PART_O_BF16) { \
                device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(PO_bf + (size_t)h_w * 512ULL + (SL) * 64u + l8_w * 8u); \
                dst4[0] = bfloat4(src4[0] * inv_w); dst4[1] = bfloat4(src4[1] * inv_w); \
            } else { \
                device float4 *dst4 = reinterpret_cast<device float4 *>(PO + (size_t)h_w * 512ULL + (SL) * 64u + l8_w * 8u); \
                dst4[0] = src4[0]; dst4[1] = src4[1]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        H64_STORE_SL(0u, o0); H64_STORE_SL(1u, o1); H64_STORE_SL(2u, o2); H64_STORE_SL(3u, o3);
        H64_STORE_SL(4u, o4); H64_STORE_SL(5u, o5); H64_STORE_SL(6u, o6); H64_STORE_SL(7u, o7);
        #undef H64_STORE_SL
        if (tid < 32u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = m_sh[tid];
            a.part_l[moff] = l_sh[tid];
        }
    }
}

kernel void v41_p2_nax_h64_bk64(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]])
{
    threadgroup P2NaxH64Tg tg;
    v41_p2_nax_h64_bk64_impl<false, false>(a, tgid, tid, tg);
}

kernel void v41_p2_nax_h64_bk64_tb3(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]])
{
    threadgroup P2NaxH64Tg tg;
    v41_p2_nax_h64_bk64_impl<true, true>(a, tgid, tid, tg);
}

// ============================================================================
// KERNEL 3B (UP6-P9 Better Wheel): BK=16, hg=1, 16-SG (512 thr) In-Place 4x->1x Decode-Once
//   Grid = (SK, B, 1), 16 SGs (512 thr), ALL 64 heads in one TG (4 M-groups x 4 k_split/N-groups)
//   Static TGMem = 27,564 B <= 32,768 B:
//     kv_bf[16*512] (16 KiB) + p_tg[64*16] (2 KiB) + s_red[2*64*16] (8 KiB)
//     + m/l/al[64] (768 B) + row_ptr_tg[16] (128 B) + tg_ptrs/tg_u/any_rescale (44 B) = 27,564 B
//   64 FP32 acc GPRs/thr, 4-way k_split QK, balanced pairwise FP32 reduction,
//   0 extra launches, 0 B extra Set 24 scratch! (Opt-in A/B selector for UP6-W0-1 FIFO.)
// ============================================================================
kernel void v41_p2_nax_h64_bk16_16sg(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]])
{
    const uint sk_id = tgid.x, b = tgid.y;
    if (b >= a.B) return;

    // Static TGMem = 8,192 + 4,096 + 768 + 128 + 24 + 16 + 4 = 13,228 B <= 16,384 B (2 TGs/core!)
    threadgroup union {
        bfloat kv_bf[16 * 256];
        float  o_stage[64 * 32];
    } u_kv;
    threadgroup union {
        float  s_red[64 * 16];
        bfloat p_tg[64 * 16];
    } u_sp;
    threadgroup float       m_sh[64], l_sh[64], al_sh[64];
    threadgroup uint64_t    row_ptr_tg[16];
    threadgroup uint64_t    tg_ptrs[3];
    threadgroup uint32_t    tg_u[6];
    threadgroup atomic_uint any_rescale_tg;

    if (tid == 0u) {
        const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
        uint32_t slot_id = get_slot_id(a.active_slots, b);
        if (slot_id >= eff_mb) {
            tg_u[0] = 0u; tg_u[1] = 0u; tg_u[2] = 0u; tg_u[3] = 0u; tg_u[4] = 0u; tg_u[5] = 0u;
            tg_ptrs[0] = 0ULL; tg_ptrs[1] = 0ULL; tg_ptrs[2] = 0ULL;
        } else {
            int32_t  pos        = a.slot_pos[slot_id];
            uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
            uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
            uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
            uint32_t pool_len   = min(avail_comp, kIdxTopK);
            const uint32_t tot_k = win_len + pool_len;
            const uint32_t nt    = (tot_k + 15u) / 16u;
            const uint32_t tps   = (nt + a.SK - 1u) / a.SK;
            const uint32_t ts    = sk_id * tps;
            const uint32_t te    = min(ts + tps, nt);
            tg_u[0] = win_len;
            tg_u[1] = win_start;
            tg_u[2] = avail_comp;
            tg_u[3] = tot_k;
            tg_u[4] = ts;
            tg_u[5] = te;
            device const uint8_t *win_slot = a.win_ring
                + ((size_t)a.layer_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
            device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
                ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
                : nullptr;
            device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
            if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
                tk_slot += (kIdxTopK - pool_len);
            }
            tg_ptrs[0] = reinterpret_cast<uint64_t>(win_slot);
            tg_ptrs[1] = reinterpret_cast<uint64_t>(pt_slot);
            tg_ptrs[2] = reinterpret_cast<uint64_t>(tk_slot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_u[4] >= tg_u[5]) {
        if (a.SK == 1u) {
            device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(
                a.out_bf + (size_t)b * (size_t)kNumHeads * (size_t)kHeadDim);
            for (uint i = tid; i < 64u * 128u; i += 512u) O4[i] = bfloat4(bfloat(0.0f));
        } else if (tid < 64u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)tid;
            a.part_m[moff] = -INFINITY;
            a.part_l[moff] = 0.0f;
        }
        return;
    }

    if (tid < 64u) { m_sh[tid] = -INFINITY; l_sh[tid] = 0.0f; al_sh[tid] = 1.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg   = tid >> 5;   // 0..15
    const uint lane = tid & 31u;  // 0..31
    const int  sg_m = int(sg >> 2) * 16; // 0, 16, 32, 48
    const int  sg_k = int(sg & 3u);      // 0, 1, 2, 3 (4-way k_split QK & 4 N-groups PV)

    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> mm_qk;
    matmul2d<pv_desc, execution_simdgroup> mm_pv;

    using dv_bf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tg_bf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tg_f32  = tensor<threadgroup float,  dextents<int, 2>, tensor_inline>;

    tg_bf16 tKV(u_kv.kv_bf, dextents<int, 2>(256, 16));
    tg_bf16 tP(u_sp.p_tg,   dextents<int, 2>(16, 64));
    tg_f32  tS0(u_sp.s_red, dextents<int, 2>(16, 64));

    using tg_p_sl = decltype(tP.slice<16, 16>(0, 0));
    using tg_v_sl = decltype(tKV.slice<16, 16>(0, 0));
    auto o0 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o1 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o2 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o3 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o4 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o5 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o6 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o7 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    const uint r_dec  = sg;               // 1 full SG per row (0..15)
    const int  d_loc0 = (sg_k & 1) * 128; // 0 or 128 inside 256-dim half tile

    for (uint32_t tile = tg_u[4]; tile < tg_u[5]; ++tile) {
        if (tid < 16u) {
            uint32_t k0 = tile * 16u, valid_rows = min(16u, tg_u[3] - k0);
            row_ptr_tg[tid] = (tid < valid_rows)
                ? resolve_key_tagged_ptr(a, k0 + tid, tg_u[0], tg_u[1], tg_u[2],
                    reinterpret_cast<device const uint8_t *>(tg_ptrs[0]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[1]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[2]))
                : 0ULL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. Two-half QK^T (<= 13.2 KiB TGMem): half 0 (d=0..255), then half 1 (d=256..511 kept resident for PV!)
        {
            dv_bf16 tQ_full(a.Q + (size_t)b * (size_t)kNumHeads * (size_t)kHeadDim, dextents<int, 2>(512, 64));
            // Half 0 (d = 0..255)
            if (lane < 16u) {
                decode_tagged_16_lut<true>(row_ptr_tg[r_dec], lane * 16u, u_kv.kv_bf + r_dec * 256u + lane * 16u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto sT = mm_qk.get_destination_cooperative_tensor<
                    decltype(tQ_full.slice<16, 16>(0, 0)),
                    decltype(tKV.slice<16, 16>(0, 0)), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < sT.get_capacity(); ++i) sT[i] = 0.0f;
                if (sg_k < 2) {
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 128; kk += 16) {
                        auto sQ = tQ_full.slice<16, 16>(d_loc0 + kk, sg_m);
                        auto sK = tKV.slice<16, 16>(d_loc0 + kk, 0);
                        mm_qk.run(sQ, sK, sT);
                    }
                }
                if (sg_k == 0) {
                    auto tS_sg = tS0.slice<16, 16>(0, sg_m);
                    sT.store(tS_sg);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_k == 1) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                        auto idx = sT.get_multidimensional_index(i);
                        u_sp.s_red[(uint(sg_m) + uint(idx[1])) * 16u + uint(idx[0])] += sT[i];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Half 1 (d = 256..511) — kept resident in u_kv.kv_bf for immediate upper-half PV!
            if (lane < 16u) {
                decode_tagged_16_lut<true>(row_ptr_tg[r_dec], 256u + lane * 16u, u_kv.kv_bf + r_dec * 256u + lane * 16u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                auto sT = mm_qk.get_destination_cooperative_tensor<
                    decltype(tQ_full.slice<16, 16>(0, 0)),
                    decltype(tKV.slice<16, 16>(0, 0)), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < sT.get_capacity(); ++i) sT[i] = 0.0f;
                if (sg_k >= 2) {
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 128; kk += 16) {
                        auto sQ = tQ_full.slice<16, 16>(256 + d_loc0 + kk, sg_m);
                        auto sK = tKV.slice<16, 16>(d_loc0 + kk, 0);
                        mm_qk.run(sQ, sK, sT);
                    }
                }
                if (sg_k == 2) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                        auto idx = sT.get_multidimensional_index(i);
                        u_sp.s_red[(uint(sg_m) + uint(idx[1])) * 16u + uint(idx[0])] += sT[i];
                    }
                }
                if (tid == 0u) atomic_store_explicit(&any_rescale_tg, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_k == 3) {
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < sT.get_capacity(); ++i) {
                        auto idx = sT.get_multidimensional_index(i);
                        u_sp.s_red[(uint(sg_m) + uint(idx[1])) * 16u + uint(idx[0])] += sT[i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax: 64 heads x 8 threads/head = 512 thr (100% active, 2 keys/thr)
        {
            const uint h_loc  = tid >> 3;
            const uint l8     = tid & 7u;
            const uint k_base = l8 * 2u;
            const uint row_off = h_loc * 16u + k_base;
            float v0 = (row_ptr_tg[k_base + 0u] != 0ULL) ? (u_sp.s_red[row_off + 0u] * kScaleQ) : -INFINITY;
            float v1 = (row_ptr_tg[k_base + 1u] != 0ULL) ? (u_sp.s_red[row_off + 1u] * kScaleQ) : -INFINITY;
            uint saw_nan = uint(isnan(v0)) | uint(isnan(v1));
            float m_loc = max(v0, v1);
            saw_nan |= simd_shuffle_xor(saw_nan, 1u);
            saw_nan |= simd_shuffle_xor(saw_nan, 2u);
            saw_nan |= simd_shuffle_xor(saw_nan, 4u);
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            if (saw_nan != 0u) m_loc = NAN;

            float m_old = m_sh[h_loc];
            float m_new = (isnan(m_old) || isnan(m_loc)) ? NAN : max(m_old, m_loc);
            float al = isnan(m_new)
                ? NAN
                : ((m_old == -INFINITY || m_old == m_new) ? ((m_old == -INFINITY) ? 0.0f : 1.0f) : softmax_exp(m_old - m_new));
            float pf0 = isnan(m_new) ? NAN : ((v0 > -INFINITY && m_new > -INFINITY) ? softmax_exp(v0 - m_new) : 0.0f);
            float pf1 = isnan(m_new) ? NAN : ((v1 > -INFINITY && m_new > -INFINITY) ? softmax_exp(v1 - m_new) : 0.0f);
            float l_loc = pf0 + pf1;
            l_loc += simd_shuffle_xor(l_loc, 1u);
            l_loc += simd_shuffle_xor(l_loc, 2u);
            l_loc += simd_shuffle_xor(l_loc, 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup); // finish reading u_sp.s_red before writing u_sp.p_tg!
            u_sp.p_tg[row_off + 0u] = bfloat(pf0);
            u_sp.p_tg[row_off + 1u] = bfloat(pf1);
            if (l8 == 0u) {
                m_sh[h_loc] = m_new;
                l_sh[h_loc] = l_sh[h_loc] * al + l_loc;
                al_sh[h_loc] = al;
                if (tile > tg_u[4] && al != 1.0f) {
                    atomic_store_explicit(&any_rescale_tg, 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale & two-half PV (upper half 256..511 already in u_kv.kv_bf!)
        if (tile > tg_u[4] && atomic_load_explicit(&any_rescale_tg, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                float f = al_sh[uint(sg_m) + uint(o0.get_multidimensional_index(i)[1])];
                o0[i] *= f; o1[i] *= f; o2[i] *= f; o3[i] *= f;
                o4[i] *= f; o5[i] *= f; o6[i] *= f; o7[i] *= f;
            }
        }

        auto sP = tP.slice<16, 16>(0, sg_m);
        if (sg_k >= 2) {
            auto sV0 = tKV.slice<16, 16>(d_loc0 +   0, 0); mm_pv.run(sP, sV0, o0);
            auto sV1 = tKV.slice<16, 16>(d_loc0 +  16, 0); mm_pv.run(sP, sV1, o1);
            auto sV2 = tKV.slice<16, 16>(d_loc0 +  32, 0); mm_pv.run(sP, sV2, o2);
            auto sV3 = tKV.slice<16, 16>(d_loc0 +  48, 0); mm_pv.run(sP, sV3, o3);
            auto sV4 = tKV.slice<16, 16>(d_loc0 +  64, 0); mm_pv.run(sP, sV4, o4);
            auto sV5 = tKV.slice<16, 16>(d_loc0 +  80, 0); mm_pv.run(sP, sV5, o5);
            auto sV6 = tKV.slice<16, 16>(d_loc0 +  96, 0); mm_pv.run(sP, sV6, o6);
            auto sV7 = tKV.slice<16, 16>(d_loc0 + 112, 0); mm_pv.run(sP, sV7, o7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
            decode_tagged_16_lut<true>(row_ptr_tg[r_dec], lane * 16u, u_kv.kv_bf + r_dec * 256u + lane * 16u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_k < 2) {
            auto sV0 = tKV.slice<16, 16>(d_loc0 +   0, 0); mm_pv.run(sP, sV0, o0);
            auto sV1 = tKV.slice<16, 16>(d_loc0 +  16, 0); mm_pv.run(sP, sV1, o1);
            auto sV2 = tKV.slice<16, 16>(d_loc0 +  32, 0); mm_pv.run(sP, sV2, o2);
            auto sV3 = tKV.slice<16, 16>(d_loc0 +  48, 0); mm_pv.run(sP, sV3, o3);
            auto sV4 = tKV.slice<16, 16>(d_loc0 +  64, 0); mm_pv.run(sP, sV4, o4);
            auto sV5 = tKV.slice<16, 16>(d_loc0 +  80, 0); mm_pv.run(sP, sV5, o5);
            auto sV6 = tKV.slice<16, 16>(d_loc0 +  96, 0); mm_pv.run(sP, sV6, o6);
            auto sV7 = tKV.slice<16, 16>(d_loc0 + 112, 0); mm_pv.run(sP, sV7, o7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse u_kv.o_stage (8,192 B = 64 x 32 FP32) for epilogue!
    tg_f32 tO_stage(u_kv.o_stage, dextents<int, 2>(32, 64));

    if (a.SK == 1u) {
        if (tid < 64u) {
            float mo = m_sh[tid], lo = l_sh[tid], sk_v = a.attn_sink[tid];
            if (isnan(mo) || isnan(lo) || isnan(sk_v)) {
                al_sh[tid] = NAN;
            } else {
                float mf = max(mo, sk_v);
                float sc_o = (mo > -INFINITY) ? softmax_exp(mo - mf) : 0.0f;
                float sk_w = (sk_v > -INFINITY) ? softmax_exp(sk_v - mf) : 0.0f;
                float den  = lo * sc_o + sk_w;
                al_sh[tid] = (den > 0.0f) ? (sc_o / den) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat *O_base = a.out_bf + (size_t)b * (size_t)kNumHeads * (size_t)kHeadDim;
        const uint h_ep = tid >> 2;  // 0..63 (for tid < 256)
        const uint l4   = tid & 3u;  // 0..3 -> 4 contiguous lanes = 32-dim E4M3 group!

        #define BK16_EMIT_PAIR(P_IDX, C_EVEN, C_ODD) \
        _Pragma("clang loop unroll(full)") \
        for (int sk_i = 0; sk_i < 4; ++sk_i) { \
            if (sg_k == sk_i) { \
                auto tS_e = tO_stage.slice<16, 16>( 0, sg_m); \
                auto tS_o = tO_stage.slice<16, 16>(16, sg_m); \
                C_EVEN.store(tS_e); C_ODD.store(tS_o); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (tid < 256u) { \
                const uint d_gl = uint(sk_i) * 128u + (P_IDX) * 32u + l4 * 8u; \
                p2_emit_8_epilogue(a, b, d_gl >> 6, (d_gl & 63u) >> 3, \
                                   u_kv.o_stage + h_ep * 32u + l4 * 8u, \
                                   al_sh[h_ep], O_base + (size_t)h_ep * 512ULL + d_gl); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        BK16_EMIT_PAIR(0u, o0, o1);
        BK16_EMIT_PAIR(1u, o2, o3);
        BK16_EMIT_PAIR(2u, o4, o5);
        BK16_EMIT_PAIR(3u, o6, o7);
        #undef BK16_EMIT_PAIR
    } else {
        device float *PO = a.part_o + ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads * (size_t)kHeadDim;
        const uint h_w    = tid >> 3;        // 0..63
        const uint l8_w   = tid & 7u;        // 0..7 (4 floats/lane = 32 floats/head)
        const uint sg_loc = l8_w >> 2;       // 0..1
        const uint c4     = (l8_w & 3u) * 4u;// 0, 4, 8, 12

        #define BK16_STORE_SUB(NSUB, CREG) \
        { \
            if (sg_k < 2) { \
                auto tS_sg = tO_stage.slice<16, 16>(sg_k * 16, sg_m); \
                CREG.store(tS_sg); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            *reinterpret_cast<device float4 *>( \
                PO + (size_t)h_w * 512ULL + (size_t)sg_loc * 128ULL + (NSUB) * 16u + c4) = \
                *reinterpret_cast<threadgroup float4 *>(u_kv.o_stage + h_w * 32u + l8_w * 4u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (sg_k >= 2) { \
                auto tS_sg = tO_stage.slice<16, 16>((sg_k - 2) * 16, sg_m); \
                CREG.store(tS_sg); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            *reinterpret_cast<device float4 *>( \
                PO + (size_t)h_w * 512ULL + (size_t)(2u + sg_loc) * 128ULL + (NSUB) * 16u + c4) = \
                *reinterpret_cast<threadgroup float4 *>(u_kv.o_stage + h_w * 32u + l8_w * 4u); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        BK16_STORE_SUB(0u, o0); BK16_STORE_SUB(1u, o1); BK16_STORE_SUB(2u, o2); BK16_STORE_SUB(3u, o3);
        BK16_STORE_SUB(4u, o4); BK16_STORE_SUB(5u, o5); BK16_STORE_SUB(6u, o6); BK16_STORE_SUB(7u, o7);
        #undef BK16_STORE_SUB

        if (tid < 64u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)tid;
            a.part_m[moff] = m_sh[tid];
            a.part_l[moff] = l_sh[tid];
        }
    }
}

// ============================================================================
// KERNEL 4: B=64 Regime (bk128_vec_SK1 — 6.328 ms live-proven!)
//   BK=128, 8 SGs (256 thr), H_TG=32, 1-dispatch SK=1 online softmax,
//   matmul2d<32,128,64> & <32,64,128>, vectorized bfloat4 TG stores!
// ============================================================================
kernel void v41_p2_bk128_vec_sk1(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint b = tgid.y, hg = tgid.z;
    if (b >= a.B || hg >= 2u) return;

    threadgroup float    smem_f[2048];  // 8,192 B: kv_bf[64*64] OR s_tg[32*64] (total TGMem 13,748 B <= 16 KiB -> 2 TGs/core & MTL_SHADER_VALIDATION=1 safe!)
    threadgroup bfloat   p_tg[32 * 64]; // 4,096 B
    threadgroup float    m_sh[32], l_sh[32], al_sh[32];
    threadgroup uint64_t row_ptr_tg[128];
    threadgroup uint64_t tg_ptrs[3];
    threadgroup uint32_t tg_u[4];
    threadgroup atomic_uint any_rescale_tg;
    threadgroup bfloat  *kv_bf = reinterpret_cast<threadgroup bfloat *>(smem_f);

    uint h_base = hg * 32u;
    if (tid == 0u) {
        uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t mb_tg = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        if (slot_id >= mb_tg) {
            tg_u[0] = 0u; tg_u[1] = 0u; tg_u[2] = 0u; tg_u[3] = 0u;
            tg_ptrs[0] = 0ULL; tg_ptrs[1] = 0ULL; tg_ptrs[2] = 0ULL;
        } else {
            int32_t  pos        = a.slot_pos[slot_id];
            uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
            uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
            uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
            uint32_t pool_len   = min(avail_comp, kIdxTopK);
            tg_u[0] = win_len;
            tg_u[1] = win_start;
            tg_u[2] = avail_comp;
            tg_u[3] = win_len + pool_len;
            device const uint8_t *win_slot = a.win_ring
                + ((size_t)a.layer_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
            device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
                ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
                : nullptr;
            device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
            if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
                tk_slot += (kIdxTopK - pool_len);
            }
            tg_ptrs[0] = reinterpret_cast<uint64_t>(win_slot);
            tg_ptrs[1] = reinterpret_cast<uint64_t>(pt_slot);
            tg_ptrs[2] = reinterpret_cast<uint64_t>(tk_slot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t total_k = tg_u[3];
    uint32_t n_tiles = (total_k + 127u) / 128u;

    if (n_tiles == 0u) {
        device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(
            a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim);
        for (uint i = tid; i < 32u * 128u; i += 256u) O4[i] = bfloat4(bfloat(0.0f));
        return;
    }

    if (tid < 32u) { m_sh[tid] = -INFINITY; l_sh[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_m = int(tid >> 7) * 16;
    const int sg_n = int((tid >> 5) & 3u) * 16;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> mm_qk;
    constexpr auto pv_desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> mm_pv;

    using dv_bf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tg_bf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tg_f32  = tensor<threadgroup float,  dextents<int, 2>, tensor_inline>;

    tg_bf16 tKV(kv_bf, dextents<int, 2>(64, 64));
    tg_f32  tS(smem_f, dextents<int, 2>(64, 32));
    tg_bf16 tP(p_tg,   dextents<int, 2>(64, 32));

    using tg_p_sl = decltype(tP.slice<16, 16>(0, 0));
    using tg_v_sl = decltype(tKV.slice<16, 16>(0, 0));
    auto o0 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o1 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o2 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o3 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o4 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o5 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o6 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o7 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    device bfloat *Q_ptr = a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
    dv_bf16 tQ_full(Q_ptr, dextents<int, 2>(512, 32));
    uint r_dec = tid >> 2, g_dec = (tid & 3u) * 16u;

    for (uint32_t tile = 0; tile < n_tiles; ++tile) {
        uint32_t k0 = tile * 128u, valid_rows = min(128u, tg_u[3] - k0);
        if (tid < 128u) {
            row_ptr_tg[tid] = (tid < valid_rows)
                ? resolve_key_tagged_ptr(a, k0 + tid, tg_u[0], tg_u[1], tg_u[2],
                    reinterpret_cast<device const uint8_t *>(tg_ptrs[0]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[1]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[2]))
                : 0ULL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kh = 0u; kh < 2u; ++kh) {
            if (kh * 64u >= valid_rows) break;
            const uint rp_off = kh * 64u;

            {
                auto sT = mm_qk.get_destination_cooperative_tensor<decltype(tQ_full.slice<16, 16>(0, 0)), decltype(tKV.slice<16, 16>(0, 0)), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < sT.get_capacity(); ++i) sT[i] = 0.0f;

                #pragma clang loop unroll(disable)
                for (uint sl = 0; sl < 8u; ++sl) {
                    uint d0 = sl * 64u;
                    decode_tagged_16_lut(row_ptr_tg[rp_off + r_dec], d0 + g_dec, kv_bf + r_dec * 64u + g_dec);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 64; kk += 16) {
                        auto sQ = tQ_full.slice<16, 16>(int(d0) + kk, sg_m);
                        auto sK = tKV.slice<16, 16>(kk, sg_n);
                        mm_qk.run(sQ, sK, sT);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                auto tS_sg = tS.slice<16, 16>(sg_n, sg_m);
                sT.store(tS_sg);
            }
            if (tid == 0u) atomic_store_explicit(&any_rescale_tg, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint h_loc = tid >> 3, l8 = tid & 7u, k_base = l8 * 8u;
            const bool has_prev = (tile > 0u || kh > 0u);
            p2_softmax_row_8(h_loc, l8, k_base, rp_off, has_prev, smem_f, row_ptr_tg, m_sh, l_sh, al_sh, p_tg, any_rescale_tg);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (has_prev && atomic_load_explicit(&any_rescale_tg, memory_order_relaxed) != 0u) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                    float f = al_sh[uint(sg_m) + uint(o0.get_multidimensional_index(i)[1])];
                    o0[i] *= f; o1[i] *= f; o2[i] *= f; o3[i] *= f;
                    o4[i] *= f; o5[i] *= f; o6[i] *= f; o7[i] *= f;
                }
            }

            #define RUN_PV128_SL(SL, OREG) \
            { \
                uint d0 = (SL) * 64u; \
                decode_tagged_16_lut(row_ptr_tg[rp_off + r_dec], d0 + g_dec, kv_bf + r_dec * 64u + g_dec); \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
                for (int kk = 0; kk < 64; kk += 16) { \
                    auto sP = tP.slice<16, 16>(kk, sg_m); \
                    auto sV = tKV.slice<16, 16>(sg_n, kk); \
                    mm_pv.run(sP, sV, OREG); \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            }
            RUN_PV128_SL(0u, o0); RUN_PV128_SL(1u, o1); RUN_PV128_SL(2u, o2); RUN_PV128_SL(3u, o3);
            RUN_PV128_SL(4u, o4); RUN_PV128_SL(5u, o5); RUN_PV128_SL(6u, o6); RUN_PV128_SL(7u, o7);
            #undef RUN_PV128_SL
        }
    }

    if (tid < 32u) {
        float m_kv = m_sh[tid], lo = l_sh[tid], sk_v = a.attn_sink[h_base + tid];
        if (isnan(m_kv) || isnan(lo) || isnan(sk_v)) {
            al_sh[tid] = NAN;
        } else {
            float m_fin = max(m_kv, sk_v);
            float sc_o = (m_kv > -INFINITY) ? softmax_exp(m_kv - m_fin) : 0.0f;
            float sk_w = (sk_v > -INFINITY) ? softmax_exp(sk_v - m_fin) : 0.0f;
            float den  = lo * sc_o + sk_w;
            al_sh[tid] = (den > 0.0f) ? (sc_o / den) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat *O_base = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
    uint h_ep = tid >> 3, l8_ep = tid & 7u;
    #define EMIT_128(SL, OREG) \
    { \
        auto tS_sg = tS.slice<16, 16>(sg_n, sg_m); \
        OREG.store(tS_sg); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        uint d_loc = l8_ep * 8u; \
        p2_emit_8_epilogue(a, b, (SL), l8_ep, smem_f + h_ep * 64u + d_loc, al_sh[h_ep], \
                           O_base + (size_t)h_ep * 512ULL + (SL) * 64u + d_loc); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    }
    EMIT_128(0u, o0); EMIT_128(1u, o1); EMIT_128(2u, o2); EMIT_128(3u, o3);
    EMIT_128(4u, o4); EMIT_128(5u, o5); EMIT_128(6u, o6); EMIT_128(7u, o7);
    #undef EMIT_128
}

// ============================================================================
// KERNEL 5: B=128..256 Pareto-Optimal A1_bk64_8sg_SK1 (12.64 KiB, 2 TGs/core!)
//   19.9 ms B=256 mixed / 10.67 ms B=128 / 27.3 ms B=256 ALL-1M live-proven!
// ============================================================================
kernel void v41_p2_a1_bk64_8sg_sk1(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint sk_id = tgid.x, b = tgid.y, hg = tgid.z;
    if (b >= a.B || hg >= 2u) return;

    // 8,192 B (kv_bf[64*64] / s_tg[32*64] / o_stage[32*64]) + 4,096 B (p_tg[32*64]) + 940 B = 13,228 B!
    threadgroup float    smem_f[2048];
    threadgroup bfloat   p_tg[32 * 64];
    threadgroup float    m_sh[32], l_sh[32], al_sh[32];
    threadgroup uint64_t row_ptr_tg[64];
    threadgroup uint64_t tg_ptrs[3];
    threadgroup uint32_t tg_u[4];
    threadgroup atomic_uint any_rescale_tg;
    threadgroup bfloat  *kv_bf = reinterpret_cast<threadgroup bfloat *>(smem_f);

    uint h_base = hg * 32u;
    if (tid == 0u) {
        uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t mb_tg = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        if (slot_id >= mb_tg) {
            tg_u[0] = 0u; tg_u[1] = 0u; tg_u[2] = 0u; tg_u[3] = 0u;
            tg_ptrs[0] = 0ULL; tg_ptrs[1] = 0ULL; tg_ptrs[2] = 0ULL;
        } else {
            int32_t  pos        = a.slot_pos[slot_id];
            uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
            uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
            uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
            uint32_t pool_len   = min(avail_comp, kIdxTopK);
            tg_u[0] = win_len;
            tg_u[1] = win_start;
            tg_u[2] = avail_comp;
            tg_u[3] = win_len + pool_len;
            device const uint8_t *win_slot = a.win_ring
                + ((size_t)a.layer_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
            device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
                ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)mb_tg + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
                : nullptr;
            device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
            if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
                tk_slot += (kIdxTopK - pool_len);
            }
            tg_ptrs[0] = reinterpret_cast<uint64_t>(win_slot);
            tg_ptrs[1] = reinterpret_cast<uint64_t>(pt_slot);
            tg_ptrs[2] = reinterpret_cast<uint64_t>(tk_slot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t total_k = tg_u[3];

    uint32_t n_tiles  = (total_k + 63u) / 64u;
    uint32_t t_per_sk = (n_tiles + a.SK - 1u) / a.SK;
    uint32_t t_start  = sk_id * t_per_sk;
    uint32_t t_end    = min(t_start + t_per_sk, n_tiles);

    if (t_start >= t_end) {
        if (a.SK == 1u) {
            device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(
                a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim);
            for (uint i = tid; i < 32u * 128u; i += 256u) O4[i] = bfloat4(bfloat(0.0f));
        } else if (tid < 32u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = -INFINITY;
            a.part_l[moff] = 0.0f;
        }
        return;
    }

    if (tid < 32u) { m_sh[tid] = -INFINITY; l_sh[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int sg_m = int(tid >> 7) * 16;
    const int sg_n = int((tid >> 5) & 3u) * 16;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> mm_qk;
    constexpr auto pv_desc = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> mm_pv;

    using dv_bf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tg_bf16 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    using tg_f32  = tensor<threadgroup float,  dextents<int, 2>, tensor_inline>;

    tg_bf16 tKV(kv_bf, dextents<int, 2>(64, 64));
    tg_f32  tS(smem_f, dextents<int, 2>(64, 32));
    tg_bf16 tP(p_tg,   dextents<int, 2>(64, 32));

    using tg_p_sl = decltype(tP.slice<16, 16>(0, 0));
    using tg_v_sl = decltype(tKV.slice<16, 16>(0, 0));
    auto o0 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o1 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o2 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o3 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o4 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o5 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o6 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();
    auto o7 = mm_pv.get_destination_cooperative_tensor<tg_p_sl, tg_v_sl, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    device bfloat *Q_ptr = a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
    dv_bf16 tQ_full(Q_ptr, dextents<int, 2>(512, 32));
    uint r_dec = tid >> 2, g_dec = (tid & 3u) * 16u;

    for (uint32_t tile = t_start; tile < t_end; ++tile) {
        if (tid < 64u) {
            uint32_t k0 = tile * 64u, valid_rows = min(64u, tg_u[3] - k0);
            row_ptr_tg[tid] = (tid < valid_rows)
                ? resolve_key_tagged_ptr(a, k0 + tid, tg_u[0], tg_u[1], tg_u[2],
                    reinterpret_cast<device const uint8_t *>(tg_ptrs[0]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[1]),
                    reinterpret_cast<device const int32_t *>(tg_ptrs[2]))
                : 0ULL;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            auto sT = mm_qk.get_destination_cooperative_tensor<decltype(tQ_full.slice<16, 16>(0, 0)), decltype(tKV.slice<16, 16>(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < sT.get_capacity(); ++i) sT[i] = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint sl = 0; sl < 8u; ++sl) {
                uint d0 = sl * 64u;
                decode_tagged_16_lut<true>(row_ptr_tg[r_dec], d0 + g_dec, kv_bf + r_dec * 64u + g_dec);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(disable)
                for (int kk = 0; kk < 64; kk += 16) {
                    auto sQ = tQ_full.slice<16, 16>(int(d0) + kk, sg_m);
                    auto sK = tKV.slice<16, 16>(kk, sg_n);
                    mm_qk.run(sQ, sK, sT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            auto tS_sg = tS.slice<16, 16>(sg_n, sg_m);
            sT.store(tS_sg);
        }
        if (tid == 0u) atomic_store_explicit(&any_rescale_tg, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint h_loc = tid >> 3, l8 = tid & 7u, k_base = l8 * 8u;
        p2_softmax_row_8(h_loc, l8, k_base, 0u, (tile > t_start), smem_f, row_ptr_tg, m_sh, l_sh, al_sh, p_tg, any_rescale_tg);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tile > t_start && atomic_load_explicit(&any_rescale_tg, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
                float f = al_sh[uint(sg_m) + uint(o0.get_multidimensional_index(i)[1])];
                o0[i] *= f; o1[i] *= f; o2[i] *= f; o3[i] *= f;
                o4[i] *= f; o5[i] *= f; o6[i] *= f; o7[i] *= f;
            }
        }

        #define RUN_PV64_SL(SL, OREG) \
        { \
            uint d0 = (SL) * 64u; \
            decode_tagged_16_lut<true>(row_ptr_tg[r_dec], d0 + g_dec, kv_bf + r_dec * 64u + g_dec); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            for (int kk = 0; kk < 64; kk += 16) { \
                auto sP = tP.slice<16, 16>(kk, sg_m); \
                auto sV = tKV.slice<16, 16>(sg_n, kk); \
                mm_pv.run(sP, sV, OREG); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        RUN_PV64_SL(0u, o0); RUN_PV64_SL(1u, o1); RUN_PV64_SL(2u, o2); RUN_PV64_SL(3u, o3);
        RUN_PV64_SL(4u, o4); RUN_PV64_SL(5u, o5); RUN_PV64_SL(6u, o6); RUN_PV64_SL(7u, o7);
        #undef RUN_PV64_SL
    }

    if (a.SK == 1u) {
        if (tid < 32u) {
            float m_kv = m_sh[tid], lo = l_sh[tid], sk_v = a.attn_sink[h_base + tid];
            if (isnan(m_kv) || isnan(lo) || isnan(sk_v)) {
                al_sh[tid] = NAN;
            } else {
                float m_fin = max(m_kv, sk_v);
                float sc_o = (m_kv > -INFINITY) ? softmax_exp(m_kv - m_fin) : 0.0f;
                float sk_w = (sk_v > -INFINITY) ? softmax_exp(sk_v - m_fin) : 0.0f;
                float den  = lo * sc_o + sk_w;
                al_sh[tid] = (den > 0.0f) ? (sc_o / den) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat *O_base = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        uint h_ep = tid >> 3, l8_ep = tid & 7u;
        #define EMIT64_SL(SL, OREG) \
        { \
            auto tS_sg = tS.slice<16, 16>(sg_n, sg_m); \
            OREG.store(tS_sg); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            uint d_loc = l8_ep * 8u; \
            p2_emit_8_epilogue(a, b, (SL), l8_ep, smem_f + h_ep * 64u + d_loc, al_sh[h_ep], \
                               O_base + (size_t)h_ep * 512ULL + (SL) * 64u + d_loc); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        EMIT64_SL(0u, o0); EMIT64_SL(1u, o1); EMIT64_SL(2u, o2); EMIT64_SL(3u, o3);
        EMIT64_SL(4u, o4); EMIT64_SL(5u, o5); EMIT64_SL(6u, o6); EMIT64_SL(7u, o7);
        #undef EMIT64_SL
    } else {
        device float *PO = a.part_o + (((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        uint h_w = tid >> 3, l8_w = tid & 7u;
        #define STORE64_P(SL, OREG) \
        { \
            auto tS_sg = tS.slice<16, 16>(sg_n, sg_m); \
            OREG.store(tS_sg); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            device float4 *dst4 = reinterpret_cast<device float4 *>(PO + (size_t)h_w * 512ULL + (SL) * 64u + l8_w * 8u); \
            threadgroup float4 *src4 = reinterpret_cast<threadgroup float4 *>(smem_f + h_w * 64u + l8_w * 8u); \
            dst4[0] = src4[0]; dst4[1] = src4[1]; \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        }
        STORE64_P(0u, o0); STORE64_P(1u, o1); STORE64_P(2u, o2); STORE64_P(3u, o3);
        STORE64_P(4u, o4); STORE64_P(5u, o5); STORE64_P(6u, o6); STORE64_P(7u, o7);
        #undef STORE64_P
        if (tid < 32u) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = m_sh[tid];
            a.part_l[moff] = l_sh[tid];
        }
    }
}

// ============================================================================
// KERNEL 6: 1-SG Zero-Barrier FP32 Split-K Merge + Unified attn_sink + Epilogue
//   Grid = (2, 64, B), TG = (32, 1, 1), 0 B TG-SRAM!
// ============================================================================
template <bool PART_O_BF16>
static inline void v41_p2_splitk_merge_fast_impl(
    constant V41DecodeAttnArgs &a,
    uint3 tgid,
    uint  lane)
{
    uint d_half = tgid.x, h = tgid.y, b = tgid.z;
    if (b >= a.B || h >= kNumHeads) return;

    float sk_v = a.attn_sink[h];
    bool saw_nan = isnan(sk_v);
    float mmax = sk_v;
    for (uint s = 0; s < a.SK; ++s) {
        size_t moff = ((size_t)b * (size_t)a.SK + (size_t)s) * (size_t)kNumHeads + (size_t)h;
        float ms = a.part_m[moff], ls = a.part_l[moff];
        if (isnan(ms) || isnan(ls)) saw_nan = true;
        mmax = max(mmax, ms);
    }

    uint d0 = d_half * 256u + lane * 8u;
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));

    if (!saw_nan) {
        for (uint s = 0; s < a.SK; ++s) {
            size_t moff = ((size_t)b * (size_t)a.SK + (size_t)s) * (size_t)kNumHeads + (size_t)h;
            float ms = a.part_m[moff], ls = a.part_l[moff];
            if (ls > 0.0f && ms > -INFINITY) {
                float w = softmax_exp(ms - mmax);
                ltot += ls * w;
                if (PART_O_BF16) {
                    const float wn = ls * w;
                    device const bfloat4 *po4 = reinterpret_cast<device const bfloat4 *>(
                        reinterpret_cast<device const bfloat *>(a.part_o) + moff * (size_t)kHeadDim + (size_t)d0);
                    acc0 = fma(float4(po4[0]), float4(wn), acc0);
                    acc1 = fma(float4(po4[1]), float4(wn), acc1);
                } else {
                    device const float4 *po4 = reinterpret_cast<device const float4 *>(
                        a.part_o + moff * (size_t)kHeadDim + (size_t)d0);
                    acc0 = fma(po4[0], float4(w), acc0);
                    acc1 = fma(po4[1], float4(w), acc1);
                }
            }
        }
    }

    float inv_l = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
    float v[8] = {
        saw_nan ? NAN : float(bfloat(acc0.x * inv_l)), saw_nan ? NAN : float(bfloat(acc0.y * inv_l)),
        saw_nan ? NAN : float(bfloat(acc0.z * inv_l)), saw_nan ? NAN : float(bfloat(acc0.w * inv_l)),
        saw_nan ? NAN : float(bfloat(acc1.x * inv_l)), saw_nan ? NAN : float(bfloat(acc1.y * inv_l)),
        saw_nan ? NAN : float(bfloat(acc1.z * inv_l)), saw_nan ? NAN : float(bfloat(acc1.w * inv_l))
    };

    device bfloat *dst = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + (size_t)d0;
    if (a.do_epilogue != 0u) {
        if (d_half == 1u && lane >= 24u) {
            uint l8 = lane - 24u;
            #pragma clang loop unroll(full)
            for (uint p = 0; p < 4u; ++p) {
                uint pi = l8 * 4u + p;
                float cs, sn;
                p2_get_inv_rope_cs(a, b, pi, cs, sn);
                p2_rot_bf16(v[p * 2u], v[p * 2u + 1u], cs, sn, v[p * 2u], v[p * 2u + 1u]);
            }
        }
        float amax = 1e-4f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) amax = max(amax, abs(v[j]));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        float sc = act_scale_e4m3(amax);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) dst[j] = q_e4m3_exact(v[j], sc);
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8u; ++j) dst[j] = bfloat(v[j]);
    }
}

kernel void v41_p2_splitk_merge_fast(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    v41_p2_splitk_merge_fast_impl<false>(a, tgid, lane);
}

kernel void v41_p2_splitk_merge_fast_tb3(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    v41_p2_splitk_merge_fast_impl<true>(a, tgid, lane);
}

// ============================================================================
// STATEPOOL GPU MAINTENANCE KERNELS
// ============================================================================

// 7. Decode circular win_ring write: win_ring[layer][slot][pos & 127] <- packed_in[b] (528 B = 132 uints)
kernel void v41_p2_decode_write_win_ring(
    constant V41WinRingWriteArgs &a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint u = gid.x, b = gid.y;
    if (u >= 132u || b >= a.B) return;
    uint32_t slot_id = get_slot_id(a.active_slots, b);
    const uint32_t mb_wr = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    if (slot_id >= mb_wr) return;
    int32_t  pos     = a.slot_pos[slot_id];
    if (pos < 0) return;
    uint32_t wslot   = uint32_t(pos) & (kWinSize - 1u);
    size_t dst_off   = (((size_t)a.layer_idx * (size_t)mb_wr + (size_t)slot_id) * (size_t)kWinSize + (size_t)wslot) * (size_t)kWinRowBytes;
    device const uint32_t *src = reinterpret_cast<device const uint32_t *>(a.packed_in + (size_t)b * (size_t)kWinRowBytes);
    device uint32_t       *dst = reinterpret_cast<device uint32_t *>(a.win_ring + dst_off);
    dst[u] = src[u];
}

// 8. Parallel prefill race-guarded circular win_ring write:
//    MANDATORY RACE GUARD: if (local_t + 128u >= seq_len) -> zero parallel wrap races!
kernel void v41_p2_prefill_write_win_ring_guarded(
    constant V41PrefillWinWriteArgs &a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint u = gid.x, i = gid.y;
    if (u >= 132u || i >= a.total_tokens) return;
    uint32_t s        = uint32_t(a.meta->seq_id[i]);
    uint32_t local_t  = uint32_t(a.meta->tok_in_seq[i]);
    uint32_t seq_len  = a.meta->seq_len[s];
    if (local_t + 128u >= seq_len) {
        uint32_t slot_id  = uint32_t(a.meta->slot_id[s]);
        const uint32_t mb_pw = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
        if (slot_id >= mb_pw) return;
        int32_t  start_p  = a.meta->seq_start_pos[s];
        uint32_t ring_pos = uint32_t(start_p + int32_t(local_t)) & (kWinSize - 1u);
        size_t dst_off = (((size_t)a.layer_idx * (size_t)mb_pw + (size_t)slot_id) * (size_t)kWinSize + (size_t)ring_pos) * (size_t)kWinRowBytes;
        device const uint32_t *src = reinterpret_cast<device const uint32_t *>(a.packed_in + (size_t)i * (size_t)kWinRowBytes);
        device uint32_t       *dst = reinterpret_cast<device uint32_t *>(a.win_ring + dst_off);
        dst[u] = src[u];
    }
}

// 9. Exact FP32 ratio=2 Compressor decode step (Slots 4/5: 3.0 MiB pair, 0.00e+00 error!)
kernel void v41_p2_compressor_ratio2_fp32(
    constant V41CompressorArgs &a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x, b = gid.y;
    const uint32_t mb = p2_eff_max_batch(uint32_t(a.max_batch));
    if (d >= kHeadDim || b >= a.B || a.ratio2_idx >= kNumRatio2SrcLayers) return;
    uint32_t slot_id = get_slot_id(a.active_slots, b);
    if (slot_id >= mb) return;
    int32_t  pos     = a.slot_pos[slot_id];
    if (pos < 0) return;

    size_t p_off = ((size_t)slot_id * (size_t)kNumRatio2SrcLayers + (size_t)a.ratio2_idx) * (size_t)kHeadDim + (size_t)d;
    float cur_kv = a.kv_in[(size_t)b * (size_t)kHeadDim + (size_t)d];
    float cur_g  = a.gate_in[(size_t)b * (size_t)kHeadDim + (size_t)d];

    if ((uint32_t(pos) & 1u) == 0u) {
        a.partial_kv[p_off]   = cur_kv;
        a.partial_gate[p_off] = cur_g;
    } else {
        float prev_kv = a.partial_kv[p_off];
        float prev_g  = a.partial_gate[p_off];
        float m   = max(prev_g, cur_g);
        float w0  = exp(prev_g - m);
        float w1  = exp(cur_g - m);
        float inv = 1.0f / (w0 + w1);
        a.pooled_out[(size_t)b * (size_t)kHeadDim + (size_t)d] = (w0 * prev_kv + w1 * cur_kv) * inv;
    }
}

// 10. Layer-0 Slot 6 engram_hist[max_batch][3] int64 shift & append (-1 sentinel preserved)
kernel void v41_p2_update_engram_hist_l0(
    constant V41EngramHistArgs &a [[buffer(0)]],
    uint b [[thread_position_in_grid]])
{
    if (b >= a.B) return;
    const uint32_t mb = p2_eff_max_batch(a.max_batch);
    uint32_t slot_id = get_slot_id(a.active_slots, b);
    if (slot_id >= mb) return;
    device int64_t *h = a.engram_hist + (size_t)slot_id * (size_t)kEngramHistoryDepth;
    h[0] = h[1];
    h[1] = h[2];
    h[2] = a.new_token_ids[b];
}

// 11. Layer-major page_table append for Slot 2 (288 B = 72 uints) or Slot 3 (68 B = 17 uints)
kernel void v41_p2_append_page_row(
    constant V41PageAppendArgs &a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint u = gid.x, b = gid.y;
    // Turbo2 34 B SoA-128 rows must route exclusively via v41_p1_append_soa128_pages (not 4 B AoS).
    if ((a.row_bytes & 3u) != 0u || a.row_bytes == kIdxTurbo2RowBytes) return;
    uint u_max = a.row_bytes >> 2;
    if (u >= u_max || b >= a.B || a.ratio == 0u || a.kv_src_idx >= kNumKvSrcLayers || a.slab_shift >= 32u) return;

    uint32_t slot_id = get_slot_id(a.active_slots, b);
    const uint32_t mb_pa = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    if (slot_id >= mb_pa) return;
    int32_t  pos     = a.slot_pos[slot_id];
    if (pos < 0) return;
    if (a.ratio == 2u && ((uint32_t(pos) & 1u) == 0u)) return;

    uint32_t comp_row = uint32_t(pos) / a.ratio;
    uint32_t lpage    = comp_row >> 7;
    if (lpage >= kMaxPagesPerSeq) return;

    device const int32_t *pt_slot = a.page_table
        + ((size_t)a.kv_src_idx * (size_t)mb_pa + (size_t)slot_id) * (size_t)kMaxPagesPerSeq;
    int32_t phys = pt_slot[lpage];
    if (phys < 0 || uint32_t(phys) >= a.n_pages_cap) return;

    uint32_t row_in_pg = comp_row & (kPageRows - 1u);
    uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;
    if (a.row_bytes == kIdxTurbo2RowBytes) {
        max_slabs = (a.row_bytes == kIdxTurbo2RowBytes) ? kMaxIdxSlabs : 16u;
    }
    uint32_t slab_idx  = (a.slab_shift > 0u) ? (uint32_t(phys) >> a.slab_shift) : 0u;
    uint32_t pg_in_slb = (a.slab_shift > 0u) ? (uint32_t(phys) & a.slab_mask) : uint32_t(phys);
    if (slab_idx >= max_slabs || a.slabs[slab_idx] == nullptr) return;

    device const uint32_t *src = reinterpret_cast<device const uint32_t *>(a.row_in + (size_t)b * (size_t)a.row_bytes);
    device uint32_t *dst = reinterpret_cast<device uint32_t *>(
        a.slabs[slab_idx] + ((size_t)pg_in_slb * (size_t)kPageRows + (size_t)row_in_pg) * (size_t)a.row_bytes);
    dst[u] = src[u];
}

// ============================================================================
// O3B-P1 VERIFY ATTENTION PIPELINE (0 B AGX3 SPILL, R <= 64 TREES)
//   12. rt1_union_pairwise_merge_tree    (0 B spill, 2-pass streaming, R<=64)
//   13. rt2_remap_topk_to_union          (0 B spill)
//   14. rt2_fused_paged_dedup_unpack_bf16 (0 B spill, 8-grp dedup & B<=2 direct)
//   15. rt2_batched_v3_short_verify      (10,272 B SRAM, 0 B spill, Inline RoPE)
//   16. v41_p2_commit_verify_accepted    (transactional VerifyStageBuffer commit)
// ============================================================================

static inline uint p2_tg_exclusive_scan_256(uint val, uint tid, threadgroup uint *sg_totals) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint p = simd_prefix_exclusive_sum(val);
    if (lane == 31u) sg_totals[sg] = p + val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint s = (lane < 8u) ? sg_totals[lane] : 0u;
        const uint sp = simd_prefix_exclusive_sum(s);
        if (lane < 8u) sg_totals[lane] = sp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return p + sg_totals[sg];
}

static inline uint p2_merge_path_diag(
    device const int32_t *A, uint lenA,
    device const int32_t *B, uint lenB,
    uint diag)
{
    uint lo = (diag > lenB) ? (diag - lenB) : 0u;
    uint hi = min(diag, lenA);
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        const uint b_idx = diag - mid - 1u;
        if (A[mid] < B[b_idx]) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

// 12. Pairwise 2-Way Merge-Path Tree (0 B AGX3 stack spill — zero thread-local lk/lm arrays!, R <= 64)
// Grid: (B, 1, 1), tpg = (256, 1, 1), TG-SRAM = 3,884 B!
kernel void rt1_union_pairwise_merge_tree(
    constant V41VerifyUnionArgs &a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= a.B) return;

    const uint seq_off = (a.seq_offsets_ptr != nullptr) ? a.seq_offsets_ptr[b] : (b * a.R_uniform);
    const uint R = (a.seq_lens_ptr != nullptr) ? a.seq_lens_ptr[b] : a.R_uniform;
    const uint max_u = a.max_u;
    const uint scr_stride = a.scratch_stride;

    if (R == 0u || R > kVerifyMaxTreeNodes || max_u == 0u) {
        if (tid == 0u) {
            a.union_cnt_ptr[b] = 0u;
            if ((a.flags & kVerifyUnionPartitioned) != 0u) a.union_cnt_ptr[a.B + b] = 0u;
        }
        return;
    }

    const bool is_partitioned = ((a.flags & kVerifyUnionPartitioned) != 0u) && (a.ratio > 0u);
    const uint slot_id = get_slot_id(a.active_slots_ptr, b);
    const uint start_pos = (a.slot_pos_ptr != nullptr && slot_id < kMaxBatch)
        ? uint(max(0, a.slot_pos_ptr[slot_id] + 1))
        : a.start_pos_uniform;
    const uint committed_pooled = (a.ratio > 0u) ? (start_pos / a.ratio) : 0u;
    const uint num_pooled = (a.ratio > 0u)
        ? ((a.slot_pos_ptr != nullptr) ? ((start_pos + R) / a.ratio) : a.num_pooled_uniform)
        : 0u;

    threadgroup uint     seg_off[65];
    threadgroup uint     seg_len[65];
    threadgroup uint     next_len[65];
    threadgroup uint     sg_totals[8];
    threadgroup uint64_t staged_masks[64];
    threadgroup int32_t  boundary_k[256];
    threadgroup int32_t  boundary_last_k[256];
    threadgroup uint64_t boundary_m[256];

    device const int32_t *src = a.topk_raw_ptr + (size_t)seq_off * (size_t)kIdxTopK;
    device int32_t  *bufK[2] = {
        a.scratch_k_ptr + (size_t)b * (size_t)(2u * scr_stride),
        a.scratch_k_ptr + (size_t)b * (size_t)(2u * scr_stride) + (size_t)scr_stride
    };
    device uint64_t *bufM[2] = {
        a.scratch_m_ptr + (size_t)b * (size_t)(2u * scr_stride),
        a.scratch_m_ptr + (size_t)b * (size_t)(2u * scr_stride) + (size_t)scr_stride
    };

    // Stage 0: strip leading -1 padding from each sorted 512-entry run in parallel (R <= 64).
    // When kVerifyUnionPartitioned (NP-3 H5):
    //   - committed segment [lo, hi_comm) holds strictly [0, committed_pooled) for rt1 merge (ZERO -1 collision!)
    //   - staged segment [hi_comm, 512) resolves exact ancestor r_cand and records staged_used_mask!
    if (tid < R) {
        device const int32_t *run = src + (size_t)tid * (size_t)kIdxTopK;
        uint lo = 0u, hi = kIdxTopK;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if (run[mid] < 0) lo = mid + 1u;
            else hi = mid;
        }
        uint hi_comm = kIdxTopK;
        uint64_t loc_staged = 0ULL;
        if (is_partitioned) {
            const uint depth_r = (a.tree_depth_ptr != nullptr) ? uint(a.tree_depth_ptr[seq_off + tid]) : tid;
            const uint vis_lim = min((start_pos + depth_r + 1u) / a.ratio, num_pooled);
            const uint comm_lim = min(committed_pooled, vis_lim);
            uint lo2 = lo, hi2 = kIdxTopK;
            while (lo2 < hi2) {
                const uint mid = (lo2 + hi2) >> 1;
                if (uint(run[mid]) < comm_lim) lo2 = mid + 1u;
                else hi2 = mid;
            }
            hi_comm = lo2;
            const uint64_t anc = (a.tree_anc_mask_ptr != nullptr) ? a.tree_anc_mask_ptr[seq_off + tid] : 0ULL;
            for (uint si = hi_comm; si < kIdxTopK; ++si) {
                const int32_t raw_v = run[si];
                if (raw_v < 0 || uint(raw_v) >= vis_lim) break;
                if (uint(raw_v) >= committed_pooled) {
                    const uint abs_p = (a.ratio == 2u) ? (uint(raw_v) * 2u + 1u) : uint(raw_v);
                    uint r_cand = R;
                    if (a.tree_anc_mask_ptr != nullptr && a.tree_depth_ptr != nullptr) {
                        const uint r_lim = min(R, kVerifyMaxTreeNodes);
                        for (uint cand = 0u; cand < r_lim; ++cand) {
                            if (((anc >> cand) & 1ULL) != 0ULL &&
                                (start_pos + uint(a.tree_depth_ptr[seq_off + cand])) == abs_p) {
                                r_cand = cand;
                                break;
                            }
                        }
                    } else {
                        r_cand = (abs_p >= start_pos) ? (abs_p - start_pos) : R;
                    }
                    if (r_cand < R && r_cand < kVerifyMaxTreeNodes) {
                        loc_staged |= (uint64_t(1) << (r_cand & 63u));
                    }
                }
            }
        }
        seg_off[tid] = lo; // temporarily stores start offset within 512-run
        seg_len[tid] = (hi_comm >= lo) ? (hi_comm - lo) : 0u;
        staged_masks[tid] = loc_staged;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compact valid >= 0 committed runs into bufK[0]/bufM[0] with mandatory seg_off[R] <= scr_stride guard!
    if (tid == 0u) {
        uint acc = 0u;
        for (uint r = 0u; r < R; ++r) {
            next_len[r] = seg_off[r]; // save skip count
            seg_off[r] = acc;
            const uint avail = (acc < scr_stride) ? (scr_stride - acc) : 0u;
            const uint clamped_len = min(seg_len[r], avail);
            seg_len[r] = clamped_len;
            acc += clamped_len;
        }
        seg_off[R] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < R; ++r) {
        const uint len_r = seg_len[r];
        const uint skip_r = next_len[r];
        const uint dst_o = seg_off[r];
        const uint64_t rbit = uint64_t(1) << r;
        device const int32_t *run = src + (size_t)r * (size_t)kIdxTopK + skip_r;
        for (uint i = tid; i < len_r; i += 256u) {
            bufK[0][dst_o + i] = run[i];
            bufM[0][dst_o + i] = rbit;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint cur_runs = R;
    uint ping = 0u;
    bool did_dedup = false;

    // Run at least one dedup pass even when R == 1 so intra-run duplicates are always cleanly merged!
    while (cur_runs > 1u || (!did_dedup && cur_runs == 1u)) {
        did_dedup = true;
        const uint pong = ping ^ 1u;
        const bool single_run_dedup = (cur_runs == 1u);
        const uint n_pairs = single_run_dedup ? 1u : (cur_runs >> 1);
        const uint has_odd = single_run_dedup ? 0u : (cur_runs & 1u);
        const uint next_runs = n_pairs + has_odd;

        uint out_base = 0u;
        for (uint p = 0u; p < n_pairs; ++p) {
            const uint a_off = seg_off[2u * p];
            const uint a_len = seg_len[2u * p];
            const uint b_off = single_run_dedup ? 0u : seg_off[2u * p + 1u];
            const uint b_len = single_run_dedup ? 0u : seg_len[2u * p + 1u];
            const uint tot = a_len + b_len;
            if (tot == 0u) {
                if (tid == 0u) next_len[p] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            device const int32_t  *Ak = bufK[ping] + a_off;
            device const uint64_t *Am = bufM[ping] + a_off;
            device const int32_t  *Bk = bufK[ping] + b_off;
            device const uint64_t *Bm = bufM[ping] + b_off;

            const uint d0 = (tid * tot) >> 8;
            const uint d1 = ((tid + 1u) * tot) >> 8;
            const uint a0 = p2_merge_path_diag(Ak, a_len, Bk, b_len, d0);
            const uint b0 = d0 - a0;
            const uint a1 = p2_merge_path_diag(Ak, a_len, Bk, b_len, d1);
            const uint b1 = d1 - a1;

            // Pass 1 (ZERO stack arrays -> 0 B AGX3 spill!): count unique keys + track boundary first/last
            uint cnt = 0u;
            int32_t first_k = -1, last_k = -1;
            uint64_t first_m = 0ULL;
            uint ia = a0, ib = b0;
            while (ia < a1 || ib < b1) {
                int32_t kv;
                uint64_t mv;
                if (ia < a1 && (ib >= b1 || Ak[ia] <= Bk[ib])) {
                    kv = Ak[ia]; mv = Am[ia]; ++ia;
                } else {
                    kv = Bk[ib]; mv = Bm[ib]; ++ib;
                }
                if (cnt == 0u) {
                    first_k = kv; first_m = mv; last_k = kv; cnt = 1u;
                } else if (kv == last_k) {
                    if (cnt == 1u) first_m |= mv;
                } else {
                    last_k = kv; ++cnt;
                }
            }

            boundary_last_k[tid] = (cnt > 0u) ? last_k : -1;
            boundary_k[tid]      = (cnt > 0u) ? first_k : -1;
            boundary_m[tid]      = (cnt > 0u) ? first_m : 0ULL;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool drop_first = false;
            if (cnt > 0u && tid > 0u) {
                int prev_t = int(tid) - 1;
                while (prev_t >= 0 && boundary_last_k[prev_t] == -1) --prev_t;
                if (prev_t >= 0 && boundary_last_k[prev_t] == first_k) {
                    drop_first = true;
                }
            }

            // Walk across ALL consecutive threads sharing last_k (handles duplicates spanning >= 3..256 threads!)
            uint64_t extra_last_m = 0ULL;
            if (cnt > 0u && !(cnt == 1u && drop_first)) {
                for (uint next_t = tid + 1u; next_t < 256u; ++next_t) {
                    if (boundary_k[next_t] == -1) continue;
                    if (boundary_k[next_t] != last_k) break;
                    extra_last_m |= boundary_m[next_t];
                    if (boundary_last_k[next_t] != last_k) break;
                }
            }

            const uint start_i = drop_first ? 1u : 0u;
            const uint emit_n = (cnt > start_i) ? (cnt - start_i) : 0u;
            const uint off = p2_tg_exclusive_scan_256(emit_n, tid, sg_totals);

            // Pass 2 (ZERO stack arrays -> 0 B spill!): stream deduplicated keys directly into bufK[pong]/bufM[pong]
            if (emit_n > 0u) {
                device int32_t  *Dk = bufK[pong] + out_base;
                device uint64_t *Dm = bufM[pong] + out_base;
                uint wr = off;
                uint u_idx = 0u;
                int32_t cur_k = -1;
                uint64_t cur_m = 0ULL;
                bool has_cur = false;
                ia = a0; ib = b0;
                while (ia < a1 || ib < b1) {
                    int32_t kv;
                    uint64_t mv;
                    if (ia < a1 && (ib >= b1 || Ak[ia] <= Bk[ib])) {
                        kv = Ak[ia]; mv = Am[ia]; ++ia;
                    } else {
                        kv = Bk[ib]; mv = Bm[ib]; ++ib;
                    }
                    if (!has_cur) {
                        cur_k = kv; cur_m = mv; has_cur = true;
                    } else if (kv == cur_k) {
                        cur_m |= mv;
                    } else {
                        if (!(u_idx == 0u && drop_first)) {
                            Dk[wr] = cur_k;
                            Dm[wr] = cur_m;
                            ++wr;
                        }
                        ++u_idx;
                        cur_k = kv; cur_m = mv;
                    }
                }
                if (has_cur && !(u_idx == 0u && drop_first)) {
                    Dk[wr] = cur_k;
                    Dm[wr] = cur_m | extra_last_m;
                }
            }
            if (tid == 255u) next_len[p] = off + emit_n;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            out_base += next_len[p];
        }

        if (has_odd != 0u) {
            const uint o_off = seg_off[cur_runs - 1u];
            const uint o_len = seg_len[cur_runs - 1u];
            for (uint i = tid; i < o_len; i += 256u) {
                bufK[pong][out_base + i] = bufK[ping][o_off + i];
                bufM[pong][out_base + i] = bufM[ping][o_off + i];
            }
            if (tid == 0u) next_len[n_pairs] = o_len;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            uint acc = 0u;
            for (uint r = 0u; r < next_runs; ++r) {
                seg_off[r] = acc;
                seg_len[r] = next_len[r];
                acc += next_len[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        ping = pong;
        cur_runs = next_runs;
    }

    const uint u_comm = min(seg_len[0], max_u);
    device int32_t  *dst_i = a.union_idx_ptr   + (size_t)b * (size_t)max_u;
    device uint64_t *dst_m = a.union_qmask_ptr + (size_t)b * (size_t)max_u;
    for (uint i = tid; i < u_comm; i += 256u) {
        dst_i[i] = bufK[ping][i];
        dst_m[i] = bufM[ping][i];
    }
    // Post-rt1 H5 staged compaction using -(int32_t)(r_cand + 2) sentinel (NEVER collides with -1!)
    if (tid == 0u) {
        uint u_tot = u_comm;
        if ((a.flags & kVerifyUnionPartitioned) != 0u) {
            if (is_partitioned) {
                uint64_t sm = 0ULL;
                for (uint q = 0u; q < R; ++q) sm |= staged_masks[q];
                while (sm != 0ULL && u_tot < max_u) {
                    const uint r_cand = uint(ctz(sm));
                    sm &= (sm - 1ULL);
                    const uint64_t cand_bit = (r_cand < 64u) ? (uint64_t(1) << (r_cand & 63u)) : 0ULL;
                    uint64_t qm = 0ULL;
                    for (uint q = 0u; q < R; ++q) {
                        if ((staged_masks[q] & cand_bit) != 0ULL) {
                            qm |= (uint64_t(1) << (q & 63u));
                        }
                    }
                    dst_i[u_tot] = -int32_t(r_cand + 2u); // [-65..-2], strictly disjoint from -1!
                    dst_m[u_tot] = qm;
                    ++u_tot;
                }
            }
            a.union_cnt_ptr[a.B + b] = u_comm;
        }
        a.union_cnt_ptr[b] = u_tot;
    }
}

// 12b. 1-TG Exclusive Prefix Sum + Zero-Sync ZKC-C / Microbatch Indirect Dispatch Args (0 B spill!)
//      - Writes union_base_ptr[0..B_total] (unclamped full-batch offsets)
//      - Writes mb_base[g] at union_base_ptr + (g+1)*kVerifyZkcBaseStride (per-MB offsets starting at 0)
//      - Sets all_fit = (total_u <= pool_bf_cap_rows) WITHOUT CPU sync, eliminating silent clobber & dropped keys!
// Grid: (1, 1, 1), tpg = (32, 1, 1)
kernel void rt2_compute_union_base(
    constant V41VerifyUnionBaseArgs &a [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (lane == 0u) {
        const uint lim = min(a.B_total, 32u);
        uint acc = 0u;
        uint max_u_all = 0u;
        for (uint i = 0u; i < lim; ++i) {
            a.union_base_ptr[i] = acc;
            uint c = a.union_cnt_ptr[i];
            if (a.max_u_per_seq > 0u) c = min(c, a.max_u_per_seq);
            if (c > max_u_all) max_u_all = c;
            acc += c;
        }
        a.union_base_ptr[lim] = acc;
        const bool cap_fits = (a.pool_bf_cap_rows == 0u) || (acc <= a.pool_bf_cap_rows);
        const uint n_mb = min(a.num_mb, kVerifyZkcMaxMicrobatches);
        // When zkc_c_enabled == 0 and microbatches are configured, disable fast_all_fit so the
        // non-ZKC baseline executes genuine per-microbatch fallback on GPU (and non-index layers re-unpack).
        const bool all_fit = (a.zkc_c_enabled != 0u || n_mb == 0u) ? cap_fits : false;

        for (uint g = 0u; g < n_mb; ++g) {
            const uint b0 = min(a.mb_b_starts[g], lim);
            const uint blen = min(a.mb_b_lens[g], lim - b0);
            device uint32_t* mb_base = a.union_base_ptr + (g + 1u) * kVerifyZkcBaseStride;
            uint m_acc = 0u;
            uint max_u_g = 0u;
            for (uint i = 0u; i < blen; ++i) {
                mb_base[i] = m_acc;
                uint c = a.union_cnt_ptr[b0 + i];
                if (a.max_u_per_seq > 0u) c = min(c, a.max_u_per_seq);
                if (a.pool_bf_cap_rows > 0u) {
                    const uint rem = (m_acc < a.pool_bf_cap_rows) ? (a.pool_bf_cap_rows - m_acc) : 0u;
                    c = min(c, rem);
                }
                if (c > max_u_g) max_u_g = c;
                m_acc += c;
            }
            mb_base[blen] = m_acc;
            if (a.ind_args_ptr != nullptr) {
                const uint u_off = (kVerifyZkcIndMbUnpackBase + g) * 3u;
                const uint a_off = (kVerifyZkcIndMbAttnBase + g) * 3u;
                if (!all_fit && max_u_g > 0u && blen > 0u) {
                    a.ind_args_ptr[u_off + 0u] = (max_u_g + 3u) >> 2;
                    a.ind_args_ptr[u_off + 1u] = blen;
                    a.ind_args_ptr[u_off + 2u] = 1u;
                } else {
                    a.ind_args_ptr[u_off + 0u] = 0u;
                    a.ind_args_ptr[u_off + 1u] = 0u;
                    a.ind_args_ptr[u_off + 2u] = 0u;
                }
                if (!all_fit && a.mb_total_q[g] > 0u) {
                    a.ind_args_ptr[a_off + 0u] = 2u;
                    a.ind_args_ptr[a_off + 1u] = a.mb_total_q[g];
                    a.ind_args_ptr[a_off + 2u] = 1u;
                } else {
                    a.ind_args_ptr[a_off + 0u] = 0u;
                    a.ind_args_ptr[a_off + 1u] = 0u;
                    a.ind_args_ptr[a_off + 2u] = 0u;
                }
            }
        }
        if (a.ind_args_ptr != nullptr) {
            const uint fu_off = kVerifyZkcIndFastUnpack * 3u;
            const uint fa_off = kVerifyZkcIndFastAttn * 3u;
            if (all_fit && max_u_all > 0u && lim > 0u) {
                a.ind_args_ptr[fu_off + 0u] = (max_u_all + 3u) >> 2;
                a.ind_args_ptr[fu_off + 1u] = lim;
                a.ind_args_ptr[fu_off + 2u] = 1u;
            } else {
                a.ind_args_ptr[fu_off + 0u] = 0u;
                a.ind_args_ptr[fu_off + 1u] = 0u;
                a.ind_args_ptr[fu_off + 2u] = 0u;
            }
            if (all_fit && a.total_q > 0u) {
                a.ind_args_ptr[fa_off + 0u] = 2u;
                a.ind_args_ptr[fa_off + 1u] = a.total_q;
                a.ind_args_ptr[fa_off + 2u] = 1u;
            } else {
                a.ind_args_ptr[fa_off + 0u] = 0u;
                a.ind_args_ptr[fa_off + 1u] = 0u;
                a.ind_args_ptr[fa_off + 2u] = 0u;
            }
            for (uint g = n_mb; g < kVerifyZkcMaxMicrobatches; ++g) {
                const uint u_off = (kVerifyZkcIndMbUnpackBase + g) * 3u;
                const uint a_off = (kVerifyZkcIndMbAttnBase + g) * 3u;
                a.ind_args_ptr[u_off + 0u] = 0u;
                a.ind_args_ptr[u_off + 1u] = 0u;
                a.ind_args_ptr[u_off + 2u] = 0u;
                a.ind_args_ptr[a_off + 0u] = 0u;
                a.ind_args_ptr[a_off + 1u] = 0u;
                a.ind_args_ptr[a_off + 2u] = 0u;
            }
        }
    }
}

// Helper: find sequence index b for ragged query row qr via binary search on seq_offsets[0..B]
static inline void p2_resolve_verify_qr(
    uint qr, uint B, uint R_uniform,
    device const uint32_t *seq_offsets,
    device const uint32_t *seq_lens,
    thread uint &b_out, thread uint &qi_out, thread uint &seq_off_out, thread uint &R_b_out)
{
    if (seq_offsets == nullptr) {
        if (R_uniform == 0u) {
            b_out = B; qi_out = 0u; seq_off_out = 0u; R_b_out = 0u;
            return;
        }
        b_out = qr / R_uniform;
        qi_out = qr - b_out * R_uniform;
        seq_off_out = b_out * R_uniform;
        R_b_out = R_uniform;
        return;
    }
    uint lo = 0u, hi = B;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (seq_offsets[mid] <= qr) lo = mid;
        else hi = mid;
    }
    b_out = lo;
    seq_off_out = seq_offsets[lo];
    qi_out = qr - seq_off_out;
    R_b_out = (seq_lens != nullptr) ? seq_lens[lo] : (seq_offsets[lo + 1u] - seq_off_out);
}

// 13. Remap raw top-k indices -> compact [0..U-1] union positions (0 B AGX3 spill!)
// Grid: ((total_q * 512 + 255) / 256, 1, 1), tpg = (256, 1, 1)
kernel void rt2_remap_topk_to_union(
    constant V41VerifyFusedUnpackArgs &a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total_q = (a.seq_offsets_ptr != nullptr) ? a.seq_offsets_ptr[a.B] : (a.B * a.R_uniform);
    const uint total_entries = total_q * kIdxTopK;
    if (gid >= total_entries) return;

    const uint qr = gid >> 9;
    uint b, qi, seq_off, R_b;
    p2_resolve_verify_qr(qr, a.B, a.R_uniform, a.seq_offsets_ptr, a.seq_lens_ptr, b, qi, seq_off, R_b);
    if (b >= a.B) return;

    if (a.union_offsets_ptr != nullptr && a.union_overflow_flag_ptr != nullptr &&
        a.union_overflow_flag_ptr[0] != 0u) {
        // Fail-closed: on ragged U4 overflow NEVER remap against stale/unscattered union_idx!
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const uint b_abs = a.mb_b_start + b;
    const uint b_total = (a.mb_b_total > 0u) ? a.mb_b_total : a.B;
    const uint idx_stride = (a.union_idx_stride > 0u) ? a.union_idx_stride : a.max_u;
    const bool is_partitioned = (a.flags & kVerifyUnpackPartitioned) != 0u;

    const uint U = a.union_cnt_ptr[b_abs];
    const int32_t raw = a.topk_in_ptr[gid];
    if (raw < 0 || U == 0u || a.ratio == 0u) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const uint slot_id = get_slot_id(a.active_slots_ptr, b);
    const uint32_t mb_fu1 = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    const uint start_pos = (a.slot_pos_ptr != nullptr && slot_id < mb_fu1)
        ? uint(max(0, a.slot_pos_ptr[slot_id] + 1))
        : a.start_pos_uniform;
    const uint depth_r = (a.tree_depth_ptr != nullptr) ? uint(a.tree_depth_ptr[qr]) : qi;
    const uint num_pooled = (a.slot_pos_ptr != nullptr)
        ? ((start_pos + R_b) / a.ratio)
        : a.num_pooled_uniform;
    const uint vis_lim = min((start_pos + depth_r + 1u) / a.ratio, num_pooled);
    if (uint(raw) >= vis_lim) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const size_t u_base = (a.union_offsets_ptr != nullptr)
        ? (size_t)a.union_offsets_ptr[b_abs]
        : ((size_t)b_abs * (size_t)idx_stride);
    device const int32_t *uidx = a.union_idx_ptr + u_base;
    if (is_partitioned) {
        const uint U_comm = min(a.union_cnt_ptr[b_total + b_abs], U);
        const uint committed_pooled = start_pos / a.ratio;
        if (uint(raw) < committed_pooled) {
            uint lo = 0u, hi = U_comm;
            while (lo < hi) {
                const uint mid = (lo + hi) >> 1;
                if (uidx[mid] < raw) lo = mid + 1u;
                else hi = mid;
            }
            a.out_topk_ptr[gid] = (lo < U_comm && uidx[lo] == raw) ? lo : 0xFFFFFFFFu;
            return;
        }
        // Staged candidate slot: NEVER binary-search positive raw! Resolve exact ancestor r_cand -> -(r_cand + 2).
        const uint abs_p = (a.ratio == 2u) ? (uint(raw) * 2u + 1u) : uint(raw);
        uint r_cand = R_b;
        if (a.tree_anc_mask_ptr != nullptr && a.tree_depth_ptr != nullptr) {
            const uint64_t anc = a.tree_anc_mask_ptr[qr];
            const uint r_lim = min(R_b, kVerifyMaxTreeNodes);
            for (uint cand = 0u; cand < r_lim; ++cand) {
                if (((anc >> cand) & 1ULL) != 0ULL &&
                    (start_pos + uint(a.tree_depth_ptr[seq_off + cand])) == abs_p) {
                    r_cand = cand;
                    break;
                }
            }
        } else {
            r_cand = (abs_p >= start_pos) ? (abs_p - start_pos) : R_b;
        }
        uint found = 0xFFFFFFFFu;
        if (r_cand < R_b && r_cand < kVerifyMaxTreeNodes) {
            const int32_t want = -int32_t(r_cand + 2u);
            for (uint ui = U_comm; ui < U; ++ui) {
                const int32_t v = uidx[ui];
                if (v <= -2 && v == want) {
                    found = ui;
                    break;
                }
            }
        }
        a.out_topk_ptr[gid] = found;
        return;
    }

    uint lo = 0u, hi = U;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        if (uidx[mid] < raw) lo = mid + 1u;
        else hi = mid;
    }
    a.out_topk_ptr[gid] = (lo < U && uidx[lo] == raw) ? lo : 0xFFFFFFFFu;
}

static inline vec<bfloat, 4> p2_fp4x4_bf(ushort p2, float sc) {
    return vec<bfloat, 4>(
        bfloat(kFP4[ p2        & 15u] * sc),
        bfloat(kFP4[(p2 >>  4) & 15u] * sc),
        bfloat(kFP4[(p2 >>  8) & 15u] * sc),
        bfloat(kFP4[ p2 >> 12       ] * sc));
}

static inline vec<bfloat, 4> p2_fp8x4_bf(uchar4 c4, float sc) {
    return vec<bfloat, 4>(
        bfloat(v41_e4m3fn_to_f32(c4.x) * sc),
        bfloat(v41_e4m3fn_to_f32(c4.y) * sc),
        bfloat(v41_e4m3fn_to_f32(c4.z) * sc),
        bfloat(v41_e4m3fn_to_f32(c4.w) * sc));
}

// 14. 8-Group Fused Paged Deduped-Unpack (AND B<=2 Direct Skip-Union Unpack) -> BF16 (0 B spill!)
// Grid: (ceil(max_rows_per_seq / 4), B, 1), tpg = (128, 1, 1) -> 4 SGs x 1 row/SG, 0 barriers!
kernel void rt2_fused_paged_dedup_unpack_bf16(
    constant V41VerifyFusedUnpackArgs &a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    if (b >= a.B) return;

    const uint slot_id = get_slot_id(a.active_slots_ptr, b);
    const uint32_t mb_fu2 = (a.max_batch > 0u && a.max_batch <= kMaxBatch) ? a.max_batch : kMaxBatch;
    if (slot_id >= mb_fu2) return;

    const uint seq_off = (a.seq_offsets_ptr != nullptr) ? a.seq_offsets_ptr[b] : (b * a.R_uniform);
    const uint R_b = (a.seq_lens_ptr != nullptr) ? a.seq_lens_ptr[b] : a.R_uniform;
    const uint start_pos = (a.slot_pos_ptr != nullptr)
        ? uint(max(0, a.slot_pos_ptr[slot_id] + 1))
        : a.start_pos_uniform;
    const uint prior_rows = (a.slot_pos_ptr != nullptr)
        ? min(start_pos, kWinSize)
        : a.prior_rows_uniform;
    const uint win_total = prior_rows + R_b;

    const bool do_win = (a.flags & kVerifyUnpackWin) != 0u;
    const bool do_pool = ((a.flags & kVerifyUnpackPool) != 0u) && (a.ratio > 0u);
    const bool direct_no_union = (a.flags & kVerifyUnpackDirectBLe2) != 0u;
    const bool identity_range = (a.flags & kVerifyUnpackIdentityRange) != 0u;
    const bool is_partitioned = (a.flags & kVerifyUnpackPartitioned) != 0u;
    const uint b_abs = a.mb_b_start + b;
    const uint b_total = (a.mb_b_total > 0u) ? a.mb_b_total : a.B;
    const uint idx_stride = (a.union_idx_stride > 0u) ? a.union_idx_stride : a.max_u;
    const uint vis_lim_seq = (a.slot_pos_ptr != nullptr && a.ratio > 0u)
        ? ((start_pos + R_b) / a.ratio)
        : a.num_pooled_uniform;

    const uint win_rows_active = do_win ? win_total : 0u;
    const uint total_pool_rows = do_pool
        ? (identity_range ? min(vis_lim_seq, idx_stride)
                          : (direct_no_union ? (R_b * kIdxTopK) : min(a.union_cnt_ptr[b_abs], idx_stride)))
        : 0u;
    const uint row = tgid.x * 4u + sg;
    if (row >= win_rows_active + total_pool_rows) return;

    const uint d0 = lane * 16u;

    if (row < win_rows_active) {
        device const uint8_t *src = nullptr;
        if (row < prior_rows) {
            const uint abs_pos = start_pos - prior_rows + row;
            const uint ring_idx = abs_pos & (kWinSize - 1u);
            src = a.win_ring_ptr
                + ((size_t)a.layer_idx * (size_t)mb_fu2 + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes
                + (size_t)ring_idx * (size_t)kWinRowBytes;
        } else {
            const uint r_new = row - prior_rows;
            const uint m_idx = seq_off + r_new;
            if ((a.flags & kVerifyUnpackWinStage40L) != 0u) {
                src = a.win_new_ptr + ((size_t)m_idx * (size_t)a.num_layers + (size_t)a.layer_idx) * (size_t)kWinRowBytes;
            } else {
                src = a.win_new_ptr + (size_t)m_idx * (size_t)kWinRowBytes;
            }
        }
        const float sc = ue8m0_to_f32(src[512u + (lane >> 1)]);
        device const uchar4 *s4 = reinterpret_cast<device const uchar4 *>(src + d0);
        device vec<bfloat, 4> *dst4 = reinterpret_cast<device vec<bfloat, 4> *>(
            a.out_win_bf_ptr + ((size_t)b * (size_t)a.win_stride + (size_t)row) * (size_t)kHeadDim + d0);
        dst4[0] = p2_fp8x4_bf(s4[0], sc);
        dst4[1] = p2_fp8x4_bf(s4[1], sc);
        dst4[2] = p2_fp8x4_bf(s4[2], sc);
        dst4[3] = p2_fp8x4_bf(s4[3], sc);
        return;
    }

    const uint ui = row - win_rows_active;
    const size_t pool_base = (a.union_base_ptr != nullptr)
        ? (size_t)a.union_base_ptr[b]
        : ((size_t)b * (size_t)a.max_u);
    if (a.pool_bf_cap_rows > 0u && (pool_base + (size_t)ui) >= (size_t)a.pool_bf_cap_rows) {
        if (direct_no_union && !identity_range && lane == 0u) {
            const uint r_loc = ui >> 9;
            if (r_loc < R_b) {
                a.out_topk_ptr[(seq_off + r_loc) * kIdxTopK + (ui & 511u)] = 0xFFFFFFFFu;
            }
        }
        return;
    }
    int32_t raw_idx = -1;
    uint vis_lim = vis_lim_seq;
    if (identity_range) {
        // UP2-P6 Part C: can_bypass_indexer && !has_verify_tree direct identity [0..total_pool_rows) unpack.
        // Caller direct-binds sc.idx_topk (no union/remap needed!). Handles odd start_pos via comp_new_stage_ptr.
        // ZERO early-break!
        raw_idx = int32_t(ui);
    } else if (direct_no_union) {
        const uint r_loc = ui >> 9;
        if (r_loc >= R_b) return;
        const uint tk_slot = (seq_off + r_loc) * kIdxTopK + (ui & 511u);
        if (ui >= a.max_u) {
            if (lane == 0u) a.out_topk_ptr[tk_slot] = 0xFFFFFFFFu;
            return;
        }
        raw_idx = a.topk_in_ptr[tk_slot];
        const uint depth_r = (a.tree_depth_ptr != nullptr) ? uint(a.tree_depth_ptr[seq_off + r_loc]) : r_loc;
        vis_lim = min((start_pos + depth_r + 1u) / a.ratio, vis_lim);
        if (lane == 0u) {
            a.out_topk_ptr[tk_slot] = (raw_idx >= 0 && uint(raw_idx) < vis_lim) ? ui : 0xFFFFFFFFu;
        }
    } else {
        raw_idx = a.union_idx_ptr[(size_t)b_abs * (size_t)idx_stride + (size_t)ui];
    }

    device vec<bfloat, 4> *dst4 = reinterpret_cast<device vec<bfloat, 4> *>(
        a.out_pool_bf_ptr + (pool_base + (size_t)ui) * (size_t)kHeadDim + d0);

    // NP-3 H5 Partitioned Union staged sentinel: ui >= U_comm && raw_idx <= -2 -> r_cand = uint(-(raw_idx + 2))!
    if (!direct_no_union && !identity_range && is_partitioned) {
        const uint U_comm = a.union_cnt_ptr[b_total + b_abs];
        if (ui >= U_comm && raw_idx <= -2) {
            const uint r_cand = uint(-(raw_idx + 2));
            if (r_cand < R_b && a.comp_new_stage_ptr != nullptr) {
                device const uint8_t *src = a.comp_new_stage_ptr
                                          + (size_t)(seq_off + r_cand) * (size_t)kCompRowBytes;
                const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                dst4[0] = p2_fp4x4_bf(sp[0], sc);
                dst4[1] = p2_fp4x4_bf(sp[1], sc);
                dst4[2] = p2_fp4x4_bf(sp[2], sc);
                dst4[3] = p2_fp4x4_bf(sp[3], sc);
                return;
            }
            dst4[0] = vec<bfloat, 4>(bfloat(0.0f));
            dst4[1] = vec<bfloat, 4>(bfloat(0.0f));
            dst4[2] = vec<bfloat, 4>(bfloat(0.0f));
            dst4[3] = vec<bfloat, 4>(bfloat(0.0f));
            return;
        }
        if (ui >= U_comm) {
            dst4[0] = vec<bfloat, 4>(bfloat(0.0f));
            dst4[1] = vec<bfloat, 4>(bfloat(0.0f));
            dst4[2] = vec<bfloat, 4>(bfloat(0.0f));
            dst4[3] = vec<bfloat, 4>(bfloat(0.0f));
            return;
        }
    }

    if (raw_idx >= 0 && uint(raw_idx) < vis_lim) {
        // Transactional VerifyStageBuffer isolation: newly completed candidate pooled rows
        // (raw_idx >= start_pos / ratio) read from comp_new_stage_ptr instead of live kv_slabs!
        // H5 FIX: On branching trees (tree_anc_mask_ptr != nullptr && direct_no_union), resolve the
        // exact ancestor node r_cand whose depth matches abs_p (ZERO sibling depth collision!).
        const uint committed_pooled = start_pos / a.ratio;
        if (a.comp_new_stage_ptr != nullptr && uint(raw_idx) >= committed_pooled) {
            const uint abs_p = (a.ratio == 2u) ? (uint(raw_idx) * 2u + 1u) : uint(raw_idx);
            uint r_cand = R_b;
            if (direct_no_union && a.tree_anc_mask_ptr != nullptr && a.tree_depth_ptr != nullptr) {
                const uint r_loc = ui >> 9;
                const uint64_t anc = (r_loc < R_b) ? a.tree_anc_mask_ptr[seq_off + r_loc] : 0ULL;
                const uint r_lim = min(R_b, kVerifyMaxTreeNodes);
                for (uint cand = 0u; cand < r_lim; ++cand) {
                    if (((anc >> cand) & 1ULL) != 0ULL &&
                        (start_pos + uint(a.tree_depth_ptr[seq_off + cand])) == abs_p) {
                        r_cand = cand;
                        break;
                    }
                }
            } else {
                r_cand = (abs_p >= start_pos) ? (abs_p - start_pos) : R_b;
            }
            if (r_cand < R_b) {
                device const uint8_t *src = a.comp_new_stage_ptr
                                          + (size_t)(seq_off + r_cand) * (size_t)kCompRowBytes;
                const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                dst4[0] = p2_fp4x4_bf(sp[0], sc);
                dst4[1] = p2_fp4x4_bf(sp[1], sc);
                dst4[2] = p2_fp4x4_bf(sp[2], sc);
                dst4[3] = p2_fp4x4_bf(sp[3], sc);
                return;
            }
        } else if (a.kv_src_idx < kNumKvSrcLayers && a.slab_shift < 32u) {
            const uint lpage = uint(raw_idx) >> 7;
            const uint off   = uint(raw_idx) & (kPageRows - 1u);
            if (lpage < kMaxPagesPerSeq) {
                const int32_t phys = a.page_table_ptr[((size_t)a.kv_src_idx * (size_t)mb_fu2 + (size_t)slot_id) * (size_t)kMaxPagesPerSeq + lpage];
                if (phys >= 0 && uint(phys) < a.n_pages_cap) {
                    const uint slab_id = (a.slab_shift == 0u) ? 0u : (uint(phys) >> a.slab_shift);
                    const uint in_slab = (a.slab_shift == 0u) ? uint(phys) : (uint(phys) & a.slab_mask);
                    if (slab_id < 16u && a.kv_slabs[slab_id] != nullptr) {
                        device const uint8_t *src = a.kv_slabs[slab_id]
                                                  + ((size_t)in_slab * (size_t)kPageRows + (size_t)off) * (size_t)kCompRowBytes;
                        const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                        device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                        dst4[0] = p2_fp4x4_bf(sp[0], sc);
                        dst4[1] = p2_fp4x4_bf(sp[1], sc);
                        dst4[2] = p2_fp4x4_bf(sp[2], sc);
                        dst4[3] = p2_fp4x4_bf(sp[3], sc);
                        return;
                    }
                }
            }
        }
    }
    dst4[0] = vec<bfloat, 4>(bfloat(0.0f));
    dst4[1] = vec<bfloat, 4>(bfloat(0.0f));
    dst4[2] = vec<bfloat, 4>(bfloat(0.0f));
    dst4[3] = vec<bfloat, 4>(bfloat(0.0f));
}

// Compact 10,560 B (10.31 KiB <= 16 KiB) TG SRAM layout (>= 3 TGs/core, 0 B AGX3 spill!)
struct P2VerifyShortTgMem {
    int      sel[2][128];       // 1,024 B
    int      live[2][4];        //    32 B
    float    red_max[2][4][16]; //   512 B
    float    red_sum[2][4][16]; //   512 B
    bfloat   p_hi[2][8][256];   // 8,192 B (aliased BEFORE tile 0 for uint64_t tmask_sh[64]!)
    float    rope_cs[32];       //   128 B (precomputed BEFORE NAX loop -> 0 B spill!)
    float    rope_sn[32];       //   128 B
    uint64_t base_ptrs[4];      //    32 B ([0]=win_bf, [1]=pool_bf, [2]=topk, [3]=out -> 0 live VGPRs in loop!)
};
V41_STATIC_ASSERT(sizeof(P2VerifyShortTgMem) == 10560u, "P2VerifyShortTgMem must be exactly 10,560 B");

template <bool MAY_ROPE>
static inline void p2_verify_emit_qtr(
    int head0,
    short fm,
    short fn,
    int d_qtr,
    float inv0,
    float inv1,
    const thread float* o_vals,
    const threadgroup float* rope_cs,
    const threadgroup float* rope_sn,
    device bfloat* out_qr)
{
    const bool is_rope = MAY_ROPE && (d_qtr >= 448);
    const float invs[2] = {inv0, inv1};
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = invs[i];
        float v[2][4];
        float amax = 0.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                v[tn][j] = float(bfloat(o_vals[tn * 8 + i * 4 + j] * inv));
            }
            if (is_rope) {
                for (short j = 0; j < 4; j += 2) {
                    const uint pair_idx = uint(d_qtr + int(tn) * 16 + int(fn) + int(j) - 448) >> 1;
                    const float cs = rope_cs[pair_idx];
                    const float sn = -rope_sn[pair_idx];
                    const float a = v[tn][j];
                    const float b = v[tn][j + 1];
                    {
                        #pragma clang fp contract(off)
                        v[tn][j]     = float(bfloat(a * cs - b * sn));
                        v[tn][j + 1] = float(bfloat(a * sn + b * cs));
                    }
                }
            }
            for (short j = 0; j < 4; ++j) {
                amax = max(amax, abs(v[tn][j]));
            }
        }
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        const float sc_q = act_scale_e4m3(clamp(amax, 1e-4f, 3.38953139e38f));
        device bfloat* orow = out_qr + ulong(head) * ulong(kHeadDim) + ulong(d_qtr + int(fn));
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                orow[ulong(tn) * 16ul + ulong(j)] = q_e4m3_exact(v[tn][j], sc_q);
            }
        }
    }
}

constant uint32_t kP2E4M3LutU32[256] = {
    0x00000000u, 0x3B000000u, 0x3B800000u, 0x3BC00000u, 0x3C000000u, 0x3C200000u, 0x3C400000u, 0x3C600000u,
    0x3C800000u, 0x3C900000u, 0x3CA00000u, 0x3CB00000u, 0x3CC00000u, 0x3CD00000u, 0x3CE00000u, 0x3CF00000u,
    0x3D000000u, 0x3D100000u, 0x3D200000u, 0x3D300000u, 0x3D400000u, 0x3D500000u, 0x3D600000u, 0x3D700000u,
    0x3D800000u, 0x3D900000u, 0x3DA00000u, 0x3DB00000u, 0x3DC00000u, 0x3DD00000u, 0x3DE00000u, 0x3DF00000u,
    0x3E000000u, 0x3E100000u, 0x3E200000u, 0x3E300000u, 0x3E400000u, 0x3E500000u, 0x3E600000u, 0x3E700000u,
    0x3E800000u, 0x3E900000u, 0x3EA00000u, 0x3EB00000u, 0x3EC00000u, 0x3ED00000u, 0x3EE00000u, 0x3EF00000u,
    0x3F000000u, 0x3F100000u, 0x3F200000u, 0x3F300000u, 0x3F400000u, 0x3F500000u, 0x3F600000u, 0x3F700000u,
    0x3F800000u, 0x3F900000u, 0x3FA00000u, 0x3FB00000u, 0x3FC00000u, 0x3FD00000u, 0x3FE00000u, 0x3FF00000u,
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
    0x40800000u, 0x40900000u, 0x40A00000u, 0x40B00000u, 0x40C00000u, 0x40D00000u, 0x40E00000u, 0x40F00000u,
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
    0x41800000u, 0x41900000u, 0x41A00000u, 0x41B00000u, 0x41C00000u, 0x41D00000u, 0x41E00000u, 0x41F00000u,
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
    0x42800000u, 0x42900000u, 0x42A00000u, 0x42B00000u, 0x42C00000u, 0x42D00000u, 0x42E00000u, 0x42F00000u,
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
    0x43800000u, 0x43900000u, 0x43A00000u, 0x43B00000u, 0x43C00000u, 0x43D00000u, 0x43E00000u, 0x7FC00000u,
    0x80000000u, 0xBB000000u, 0xBB800000u, 0xBBC00000u, 0xBC000000u, 0xBC200000u, 0xBC400000u, 0xBC600000u,
    0xBC800000u, 0xBC900000u, 0xBCA00000u, 0xBCB00000u, 0xBCC00000u, 0xBCD00000u, 0xBCE00000u, 0xBCF00000u,
    0xBD000000u, 0xBD100000u, 0xBD200000u, 0xBD300000u, 0xBD400000u, 0xBD500000u, 0xBD600000u, 0xBD700000u,
    0xBD800000u, 0xBD900000u, 0xBDA00000u, 0xBDB00000u, 0xBDC00000u, 0xBDD00000u, 0xBDE00000u, 0xBDF00000u,
    0xBE000000u, 0xBE100000u, 0xBE200000u, 0xBE300000u, 0xBE400000u, 0xBE500000u, 0xBE600000u, 0xBE700000u,
    0xBE800000u, 0xBE900000u, 0xBEA00000u, 0xBEB00000u, 0xBEC00000u, 0xBED00000u, 0xBEE00000u, 0xBEF00000u,
    0xBF000000u, 0xBF100000u, 0xBF200000u, 0xBF300000u, 0xBF400000u, 0xBF500000u, 0xBF600000u, 0xBF700000u,
    0xBF800000u, 0xBF900000u, 0xBFA00000u, 0xBFB00000u, 0xBFC00000u, 0xBFD00000u, 0xBFE00000u, 0xBFF00000u,
    0xC0000000u, 0xC0100000u, 0xC0200000u, 0xC0300000u, 0xC0400000u, 0xC0500000u, 0xC0600000u, 0xC0700000u,
    0xC0800000u, 0xC0900000u, 0xC0A00000u, 0xC0B00000u, 0xC0C00000u, 0xC0D00000u, 0xC0E00000u, 0xC0F00000u,
    0xC1000000u, 0xC1100000u, 0xC1200000u, 0xC1300000u, 0xC1400000u, 0xC1500000u, 0xC1600000u, 0xC1700000u,
    0xC1800000u, 0xC1900000u, 0xC1A00000u, 0xC1B00000u, 0xC1C00000u, 0xC1D00000u, 0xC1E00000u, 0xC1F00000u,
    0xC2000000u, 0xC2100000u, 0xC2200000u, 0xC2300000u, 0xC2400000u, 0xC2500000u, 0xC2600000u, 0xC2700000u,
    0xC2800000u, 0xC2900000u, 0xC2A00000u, 0xC2B00000u, 0xC2C00000u, 0xC2D00000u, 0xC2E00000u, 0xC2F00000u,
    0xC3000000u, 0xC3100000u, 0xC3200000u, 0xC3300000u, 0xC3400000u, 0xC3500000u, 0xC3600000u, 0xC3700000u,
    0xC3800000u, 0xC3900000u, 0xC3A00000u, 0xC3B00000u, 0xC3C00000u, 0xC3D00000u, 0xC3E00000u, 0xFFC00000u
};

// 15. Batched Tree-Capable V3_SHORT+Epi (10,528 B SRAM, 0 B AGX3 spill!, uniform [[buffer(0..9)]], Inline YaRN RoPE!)
template <bool FUSE_EPI, bool Q_MXFP8 = false>
static inline void rt2_batched_v3_short_verify_impl(
    const device bfloat*           q,
    const device bfloat*           win_bf_all,
    const device bfloat*           pool_bf_all,
    const device uint*             topk_all,
    const device float*            sinks,
    const device float*            rope_cos,
    const device float*            rope_sin,
    const device uint64_t*         tree_mask_u64,
    device bfloat*                 out_all,
    constant V41VerifyV3ShortParams& prm,
    threadgroup P2VerifyShortTgMem& tg,
    threadgroup uint&              pool_lim_tg,
    uint2                          tgid,
    uint                           sg,
    uint                           lane)
{
    constexpr int D = int(kHeadDim);
    constexpr int BK = 128;
    const uint hh = tgid.x;
    const uint qr = tgid.y;
    if (qr >= prm.total_q) return;

    uint b, qi, seq_off, R_b;
    p2_resolve_verify_qr(qr, prm.B, prm.R_uniform, prm.seq_offsets_ptr, prm.seq_lens_ptr, b, qi, seq_off, R_b);
    b = simd_broadcast_first(b);
    qi = simd_broadcast_first(qi);
    seq_off = simd_broadcast_first(seq_off);
    R_b = simd_broadcast_first(R_b);
    if (b >= prm.B || (prm.is_tree != 0u && qi >= kVerifyMaxTreeNodes)) return;

    const int W = int(prm.win_size); // 128
    const int K = int(prm.topk_k);
    const int SLOTS = W + ((prm.ratio == 0u || K == 0) ? 0 : K);
    const float scale = prm.scale;

    const uint tid = sg * 32u + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;
    const int head0 = int(hh) * 32 + hg * 16;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    threadgroup auto& sel = tg.sel;
    threadgroup auto& live = tg.live;
    threadgroup auto& red_max = tg.red_max;
    threadgroup auto& red_sum = tg.red_sum;
    threadgroup auto& p_hi = tg.p_hi;

    // Precompute per-TG pointers (win_bf, pool_bf, topk, out) in TG-SRAM BEFORE NAX loop
    // so b, qi, seq_off, R_b, win_bf_all, pool_bf_all, topk_all, out_all are ALL dead during QK/PV -> 0 B AGX3 spill!
    const uint u_limit_raw = (prm.union_base_ptr != nullptr)
        ? (prm.union_base_ptr[b + 1u] - prm.union_base_ptr[b])
        : prm.max_u;
    const ulong pool_row_base_all = (prm.union_base_ptr != nullptr)
        ? ulong(prm.union_base_ptr[b])
        : (ulong(b) * ulong(prm.max_u));
    const uint u_limit = (prm.pool_bf_cap_rows > 0u)
        ? min(u_limit_raw, (pool_row_base_all < ulong(prm.pool_bf_cap_rows)) ? uint(ulong(prm.pool_bf_cap_rows) - pool_row_base_all) : 0u)
        : u_limit_raw;
    if (tid == 0u) {
        tg.base_ptrs[0] = reinterpret_cast<uint64_t>(win_bf_all + ulong(b) * ulong(prm.win_stride) * ulong(D));
        tg.base_ptrs[1] = reinterpret_cast<uint64_t>(pool_bf_all + pool_row_base_all * ulong(D));
        tg.base_ptrs[2] = reinterpret_cast<uint64_t>(topk_all + ulong(qr) * ulong(K));
        tg.base_ptrs[3] = reinterpret_cast<uint64_t>(out_all + ulong(qr) * ulong(kNumHeads) * ulong(D));
        pool_lim_tg = u_limit;
    }

    // Precompute 32 RoPE cos/sin pairs + tile 0 window staging BEFORE NAX loop
    // so o0..o3 accumulators are NEVER live across sincos / tree-mask decoding -> 0 B AGX3 spill!
    if (FUSE_EPI && tid < kRopePairs) {
        const uint slot_id = get_slot_id(prm.active_slots_ptr, b);
        const uint32_t mb_v3 = (prm.max_batch > 0u && prm.max_batch <= kMaxBatch) ? prm.max_batch : kMaxBatch;
        const uint start_pos = (prm.slot_pos_ptr != nullptr && slot_id < mb_v3)
            ? uint(max(0, prm.slot_pos_ptr[slot_id] + 1))
            : prm.start_pos_uniform;
        const uint pc_ep = (prm.is_tree != 0u) ? uint(popcount(tree_mask_u64[qr])) : 0u;
        const uint depth_ep = (prm.is_tree != 0u)
            ? ((prm.tree_depth_ptr != nullptr) ? uint(prm.tree_depth_ptr[qr]) : ((pc_ep > 0u) ? (pc_ep - 1u) : 0u))
            : qi;
        const uint pos = start_pos + depth_ep;
        if (prm.rope_mode == kRopeModeInlineYarn || rope_sin == nullptr) {
            device const V41InlineRopeParams* rp = reinterpret_cast<device const V41InlineRopeParams*>(rope_cos);
            device const float* inv_f = (prm.use_10k_rope != 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
            float cs = 1.0f;
            const float sn = sincos(float(pos) * inv_f[tid], cs);
            tg.rope_cs[tid] = cs;
            tg.rope_sn[tid] = sn;
        } else {
            tg.rope_cs[tid] = rope_cos[ulong(pos) * 32ul + ulong(tid)];
            tg.rope_sn[tid] = rope_sin[ulong(pos) * 32ul + ulong(tid)];
        }
    }

    // Load R_b <= 64 tree masks into tmask_sh[64] (aliased in dead p_hi BEFORE tile 0 -> 0 B extra SRAM!)
    threadgroup uint64_t* tmask_sh = reinterpret_cast<threadgroup uint64_t*>(&p_hi[0][0][0]);
    if (prm.is_tree != 0u) {
        if (tid < min(R_b, kVerifyMaxTreeNodes)) {
            tmask_sh[tid] = tree_mask_u64[seq_off + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage tile 0 (SWA window slots 0..W-1) BEFORE NAX accumulators exist!
    if (tid < uint(BK)) {
        const int slot = int(tid);
        int row = -1;
        if (slot < W) {
            const uint slot_id = get_slot_id(prm.active_slots_ptr, b);
            const uint32_t mb_v3s = (prm.max_batch > 0u && prm.max_batch <= kMaxBatch) ? prm.max_batch : kMaxBatch;
            const uint win_prior = (prm.slot_pos_ptr != nullptr && slot_id < mb_v3s)
                ? min(uint(max(0, prm.slot_pos_ptr[slot_id] + 1)), uint(W))
                : prm.prior_rows_uniform;
            const uint64_t tmask = (prm.is_tree != 0u)
                ? tmask_sh[qi]
                : ((qi >= 63u) ? ~uint64_t(0) : ((uint64_t(1) << (qi + 1u)) - uint64_t(1)));
            const uint pc_sw = (prm.is_tree != 0u) ? uint(popcount(tmask)) : (qi + 1u);
            // Use tree_depth_ptr consistently for BOTH RoPE & SWA when provided, guarding tmask == 0ULL!
            const uint depth_r = (prm.is_tree != 0u)
                ? ((prm.tree_depth_ptr != nullptr) ? uint(prm.tree_depth_ptr[qr]) : ((pc_sw > 0u) ? (pc_sw - 1u) : 0u))
                : qi;
            // Exact fixed 128-token SWA: (win_prior - k_idx) + depth_r < W (fixes RT1-01!)
            const uint prior_start = (win_prior + depth_r >= uint(W)) ? (win_prior + depth_r - uint(W - 1)) : 0u;
            const uint n_prior_vis = (win_prior > prior_start) ? (win_prior - prior_start) : 0u;
            const uint n_anc_avail = (prm.is_tree != 0u) ? pc_sw : (depth_r + 1u);
            const uint n_new_vis = min(n_anc_avail, uint(W) - n_prior_vis);
            if (uint(slot) < n_prior_vis) {
                row = int(prior_start + uint(slot));
            } else if (uint(slot) < n_prior_vis + n_new_vis) {
                const uint k_anc = uint(slot) - n_prior_vis;
                if (prm.is_tree == 0u) {
                    row = int(win_prior + k_anc);
                } else {
                    uint64_t m = tmask;
                    for (uint s = 0u; s < k_anc; ++s) m &= (m - uint64_t(1));
                    if (m != 0ULL) row = int(win_prior + uint(ctz(m)));
                }
            }
        } else if (slot < SLOTS) {
            const uint idx = topk_all[ulong(qr) * ulong(K) + ulong(slot - W)];
            row = (idx < u_limit) ? int(idx) : -1;
        }
        sel[0][tid] = row;
        const bool any_live = simd_any(row >= 0);
        if (lane == 0u) live[0][sg] = any_live ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage_pool = [&](int t, int buf_idx) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < SLOTS) {
                const uint pool_lim_cap = pool_lim_tg;
                const device uint* topk_qr = reinterpret_cast<const device uint*>(tg.base_ptrs[2]);
                const uint idx = topk_qr[uint(slot - W)];
                row = (idx < pool_lim_cap) ? int(idx) : -1;
            }
            sel[buf_idx][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0u) live[buf_idx][sg] = any_live ? 1 : 0;
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;

    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage_pool(t + 1, buf ^ 1);
            if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>,
            metal::remove_addrspace_t<decltype(qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>,
            float>();
        for (short e = 0; e < 16; ++e) sc[e] = 0.0f;

        if (j4 * 32 < tile_slots) {
            auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            const int k0 = j4 * 32 + int(fm);
            const device bfloat* kbase_u = reinterpret_cast<const device bfloat*>((t == 0) ? tg.base_ptrs[0] : tg.base_ptrs[1]);
            if constexpr (Q_MXFP8) {
                const device uint8_t* q_mx0 = reinterpret_cast<const device uint8_t*>(q)
                    + (ulong(qr) * ulong(kNumHeads) + ulong(head0 + int(fm))) * ulong(kV41Mxfp8QHeadBytes);
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 16) {
                    const float qsc0 = v41_ue8m0_to_f32(q_mx0[512u + uint(kk >> 5)]);
                    const uchar4 c0 = *reinterpret_cast<const device uchar4*>(q_mx0 + ulong(fn + kk));
                    qa[0] = bfloat(as_type<float>(kP2E4M3LutU32[c0.x]) * qsc0);
                    qa[1] = bfloat(as_type<float>(kP2E4M3LutU32[c0.y]) * qsc0);
                    qa[2] = bfloat(as_type<float>(kP2E4M3LutU32[c0.z]) * qsc0);
                    qa[3] = bfloat(as_type<float>(kP2E4M3LutU32[c0.w]) * qsc0);
                    const float qsc1 = v41_ue8m0_to_f32(q_mx0[8ul * ulong(kV41Mxfp8QHeadBytes) + 512u + uint(kk >> 5)]);
                    const uchar4 c1 = *reinterpret_cast<const device uchar4*>(q_mx0 + 8ul * ulong(kV41Mxfp8QHeadBytes) + ulong(fn + kk));
                    qa[4] = bfloat(as_type<float>(kP2E4M3LutU32[c1.x]) * qsc1);
                    qa[5] = bfloat(as_type<float>(kP2E4M3LutU32[c1.y]) * qsc1);
                    qa[6] = bfloat(as_type<float>(kP2E4M3LutU32[c1.z]) * qsc1);
                    qa[7] = bfloat(as_type<float>(kP2E4M3LutU32[c1.w]) * qsc1);
                    _Pragma("clang loop unroll(full)")
                    for (short idx = 0; idx < 4; ++idx) {
                        const int r_sel = sel[buf][k0 + int(idx) * 8];
                        const vec<bfloat, 4> kv = (r_sel >= 0)
                            ? *(const device vec<bfloat, 4>*)(kbase_u + ulong(r_sel) * ulong(D) + ulong(fn + kk))
                            : vec<bfloat, 4>(bfloat(0.0f));
                        kb[idx * 4 + 0] = kv.x; kb[idx * 4 + 1] = kv.y;
                        kb[idx * 4 + 2] = kv.z; kb[idx * 4 + 3] = kv.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            } else {
                const device bfloat* qr0 = q + (ulong(qr) * ulong(kNumHeads) + ulong(head0 + int(fm))) * ulong(D) + ulong(fn);
                _Pragma("clang loop unroll(disable)")
                for (short kk = 0; kk < D; kk += 16) {
                    const vec<bfloat, 4> q0 = *(const device vec<bfloat, 4>*)(qr0 + kk);
                    const vec<bfloat, 4> q1 = *(const device vec<bfloat, 4>*)(qr0 + 8 * D + kk);
                    qa[0] = q0.x; qa[1] = q0.y; qa[2] = q0.z; qa[3] = q0.w;
                    qa[4] = q1.x; qa[5] = q1.y; qa[6] = q1.z; qa[7] = q1.w;
                    _Pragma("clang loop unroll(full)")
                    for (short idx = 0; idx < 4; ++idx) {
                        const int r_sel = sel[buf][k0 + int(idx) * 8];
                        const vec<bfloat, 4> kv = (r_sel >= 0)
                            ? *(const device vec<bfloat, 4>*)(kbase_u + ulong(r_sel) * ulong(D) + ulong(fn + kk))
                            : vec<bfloat, 4>(bfloat(0.0f));
                        kb[idx * 4 + 0] = kv.x; kb[idx * 4 + 1] = kv.y;
                        kb[idx * 4 + 2] = kv.z; kb[idx * 4 + 3] = kv.w;
                    }
                    qk_op.run(qa, kb, sc);
                }
            }
        }

        uint ok_mask = 0u;
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j)
                if (sel[buf][j4 * 32 + int(tn) * 16 + int(fn) + int(j)] >= 0) ok_mask |= (1u << uint(tn * 4 + j));

        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j)
                    m = ((ok_mask & (1u << uint(tn * 4 + j))) != 0u) ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if ((lane & 9u) == 0u) { red_max[hg][j4][fm] = pmx[0]; red_max[hg][j4][fm + 8] = pmx[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage_pool(t + 1, buf ^ 1);

        float factor[2], mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]), max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = (isnan(m_run[i]) || isnan(mnew[i]) || (isinf(m_run[i]) && m_run[i] > 0.0f))
                ? NAN
                : ((m_run[i] == -INFINITY) ? 0.0f : ((m_run[i] == mnew[i]) ? 1.0f : exp(m_run[i] - mnew[i])));
            m_run[i] = mnew[i];
        }
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<bfloat, 8> h;
            for (short i = 0; i < 2; ++i)
                for (short j = 0; j < 4; ++j) {
                    const float e = ((ok_mask & (1u << uint(tn * 4 + j))) != 0u) ? exp(float(sc[tn * 8 + i * 4 + j]) * scale - mnew[i]) : 0.0f;
                    h[i * 4 + j] = bfloat(e);
                    rs[i] += e;
                }
            *(threadgroup vec<bfloat, 8>*)(&p_hi[hg][j4 * 2 + int(tn)][lane * 8u]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if ((lane & 9u) == 0u) { red_sum[hg][j4][fm] = rs[0]; red_sum[hg][j4][fm + 8] = rs[1]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = int(fm) + int(i) * 8;
            l_run[i] = l_run[i] * factor[i] + (((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r]);
        }

        const int n_ks = (tile_slots + 15) / 16;
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        const device bfloat* vbase_col = reinterpret_cast<const device bfloat*>((t == 0) ? tg.base_ptrs[0] : tg.base_ptrs[1]) + ulong(j4 * 128 + int(fn));
        _Pragma("clang loop unroll(disable)")
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<bfloat, 8> h = *(const threadgroup vec<bfloat, 8>*)(&p_hi[hg][ks][lane * 8u]);
            for (short e = 0; e < 8; ++e) pa[e] = h[e];
            const int k0 = int(ks) * 16 + int(fm);
            const int r0 = sel[buf][k0];
            const int r1 = sel[buf][k0 + 8];
            const device bfloat* v0 = (r0 >= 0) ? (vbase_col + ulong(r0) * ulong(D)) : nullptr;
            const device bfloat* v1 = (r1 >= 0) ? (vbase_col + ulong(r1) * ulong(D)) : nullptr;
            _Pragma("clang loop unroll(disable)")
            for (short np = 0; np < 4; ++np) {
                const int col = int(np) * 32;
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const vec<bfloat, 4> a0 = (v0 != nullptr) ? *(const device vec<bfloat, 4>*)(v0 + col + tn * 16) : vec<bfloat, 4>(bfloat(0.0f));
                    const vec<bfloat, 4> a1 = (v1 != nullptr) ? *(const device vec<bfloat, 4>*)(v1 + col + tn * 16) : vec<bfloat, 4>(bfloat(0.0f));
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                }
                if (np == 0) pv_op.run(pa, pb, o0);
                else if (np == 1) pv_op.run(pa, pb, o1);
                else if (np == 2) pv_op.run(pa, pb, o2);
                else pv_op.run(pa, pb, o3);
            }
        }
        if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float sv = sinks[head];
        const float sink_w = (isnan(sv) || isnan(m_run[i]))
            ? NAN
            : ((sv == -INFINITY) ? 0.0f : ((m_run[i] == -INFINITY) ? ((isinf(sv) && sv > 0.0f) ? NAN : 1.0f) : exp(sv - m_run[i])));
        const float denom = l_run[i] + sink_w;
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }

    device bfloat* out = reinterpret_cast<device bfloat*>(tg.base_ptrs[3]);
    // Step 1: Write BF16 output to out (releases ALL 64 o0..o3 GPRs before epilogue -> 0 B AGX3 spill!)
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float inv = invs[i];
        device bfloat* orow = out + ulong(head) * ulong(D) + ulong(j4 * 128 + int(fn));
        for (short tn = 0; tn < 2; ++tn)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[0  + tn * 16 + j] = bfloat(o0[e] * inv);
                orow[32 + tn * 16 + j] = bfloat(o1[e] * inv);
                orow[64 + tn * 16 + j] = bfloat(o2[e] * inv);
                orow[96 + tn * 16 + j] = bfloat(o3[e] * inv);
            }
    }
    if (!FUSE_EPI) return;

    // Step 2: Bit-exact 0-ULP L1-hot in-place inverse RoPE(448..511) + per-32 MXFP8 act_quant (0 o0..o3 regs live!)
    threadgroup_barrier(mem_flags::mem_device);
    const uint h_base_tg = hh * 32u;
    _Pragma("clang loop unroll(disable)")
    for (uint h_loc = sg; h_loc < 32u; h_loc += 8u) {
        device bfloat* hr = out + ulong(h_base_tg + h_loc) * ulong(D);
        _Pragma("clang loop unroll(disable)")
        for (uint grp = 0u; grp < 16u; ++grp) {
            const uint d = grp * 32u + lane;
            float val = float(hr[d]);
            if (d >= 448u) {
                const uint pair_idx = (d - 448u) >> 1;
                const float cs = tg.rope_cs[pair_idx];
                const float sn = -tg.rope_sn[pair_idx];
                const float partner = simd_shuffle_xor(val, 1u);
                const bool is_odd = (d & 1u) != 0u;
                const float a = is_odd ? partner : val;
                const float b_r = is_odd ? val : partner;
                {
                    #pragma clang fp contract(off)
                    val = is_odd ? float(bfloat(a * sn + b_r * cs)) : float(bfloat(a * cs - b_r * sn));
                }
            }
            const float amax = simd_max(abs(val));
            const float sc_q = act_scale_e4m3(clamp(amax, 1e-4f, 3.38953139e38f));
            hr[d] = q_e4m3_exact(val, sc_q);
        }
    }
}

kernel void rt2_batched_v3_short_verify(
    const device bfloat*             q             [[buffer(0)]],
    const device bfloat*             win_bf_all    [[buffer(1)]],
    const device bfloat*             pool_bf_all   [[buffer(2)]],
    const device uint*               topk_all      [[buffer(3)]],
    const device float*              sinks         [[buffer(4)]],
    const device float*              rope_cos      [[buffer(5)]],
    const device float*              rope_sin      [[buffer(6)]],
    const device uint64_t*           tree_mask_u64 [[buffer(7)]],
    device bfloat*                   out_all       [[buffer(8)]],
    constant V41VerifyV3ShortParams& prm           [[buffer(9)]],
    uint2                            tgid          [[threadgroup_position_in_grid]],
    uint                             sg            [[simdgroup_index_in_threadgroup]],
    uint                             lane          [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyShortTgMem tg;
    threadgroup uint pool_lim_tg;
    rt2_batched_v3_short_verify_impl<true>(q, win_bf_all, pool_bf_all, topk_all, sinks, rope_cos, rope_sin, tree_mask_u64, out_all, prm, tg, pool_lim_tg, tgid, sg, lane);
}

kernel void rt2_batched_v3_short_verify_raw(
    const device bfloat*             q             [[buffer(0)]],
    const device bfloat*             win_bf_all    [[buffer(1)]],
    const device bfloat*             pool_bf_all   [[buffer(2)]],
    const device uint*               topk_all      [[buffer(3)]],
    const device float*              sinks         [[buffer(4)]],
    const device float*              rope_cos      [[buffer(5)]],
    const device float*              rope_sin      [[buffer(6)]],
    const device uint64_t*           tree_mask_u64 [[buffer(7)]],
    device bfloat*                   out_all       [[buffer(8)]],
    constant V41VerifyV3ShortParams& prm           [[buffer(9)]],
    uint2                            tgid          [[threadgroup_position_in_grid]],
    uint                             sg            [[simdgroup_index_in_threadgroup]],
    uint                             lane          [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyShortTgMem tg;
    threadgroup uint pool_lim_tg;
    rt2_batched_v3_short_verify_impl<false>(q, win_bf_all, pool_bf_all, topk_all, sinks, rope_cos, rope_sin, tree_mask_u64, out_all, prm, tg, pool_lim_tg, tgid, sg, lane);
}

// UP6-TB3 isolated opt-in fast-verify PSO: causal per-32 MXFP8 q_buf (528 B/head, 0 B extra TGMem!)
kernel void rt2_batched_v3_short_verify_qmxfp8(
    const device bfloat*             q             [[buffer(0)]],
    const device bfloat*             win_bf_all    [[buffer(1)]],
    const device bfloat*             pool_bf_all   [[buffer(2)]],
    const device uint*               topk_all      [[buffer(3)]],
    const device float*              sinks         [[buffer(4)]],
    const device float*              rope_cos      [[buffer(5)]],
    const device float*              rope_sin      [[buffer(6)]],
    const device uint64_t*           tree_mask_u64 [[buffer(7)]],
    device bfloat*                   out_all       [[buffer(8)]],
    constant V41VerifyV3ShortParams& prm           [[buffer(9)]],
    uint2                            tgid          [[threadgroup_position_in_grid]],
    uint                             sg            [[simdgroup_index_in_threadgroup]],
    uint                             lane          [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyShortTgMem tg;
    threadgroup uint pool_lim_tg;
    rt2_batched_v3_short_verify_impl<true, true>(q, win_bf_all, pool_bf_all, topk_all, sinks, rope_cos, rope_sin, tree_mask_u64, out_all, prm, tg, pool_lim_tg, tgid, sg, lane);
}

// 16. Single-Dispatch Transactional Commit Kernel (0 host sync, 0 B spill!)
//     Reads V41VerifyStageBufferDesc + V41VerifyStageSlotHeader:
//       - c_b == 0 guard (zero state mutations!)
//       - Commits accepted window rows across num_layers (linear or arbitrary tree path)
//       - Exact 4-case ratio=2 parity (even/odd base_pos x even/odd c_b) + ratio=1 KV & Idx pages
//         (supporting idx_page_slab_ptrs_hi[4] when slab_id >= 4u!)
//       - Commits partial_kv/partial_gate when final accepted pos is even (odd-length sequence!)
//       - Updates engram_hist[slot_id][0..2] & slot_pos[slot_id]
//       - Atomically pushes freed unused speculative COW pages into V41GpuFreedPagesRingHeader!
// Grid: (B, 1, 1), tpg = (256, 1, 1)
kernel void v41_p2_commit_verify_accepted(
    constant V41VerifyCommitArgs &a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= a.B || a.stage_desc_ptr == nullptr || a.state_pool_ptr == nullptr) return;

    device const V41VerifyStageBufferDesc *desc = a.stage_desc_ptr;
    device BatchedV41StatePool *sp = a.state_pool_ptr;
    if (b >= desc->max_slots || desc->slot_hdrs_ptr == 0ULL || desc->accepted_counts_ptr == 0ULL) return;

    device const uint32_t *acc_counts = reinterpret_cast<device const uint32_t *>(desc->accepted_counts_ptr);
    const uint32_t c_b = acc_counts[b];

    // Steps 1..4: per-sequence data commit (strict c_b == 0 no-op guard for this sequence!).
    if (c_b > 0u) {
        device const V41VerifyStageSlotHeader *hdr =
            reinterpret_cast<device const V41VerifyStageSlotHeader *>(desc->slot_hdrs_ptr) + b;
        const uint32_t slot_id = uint32_t(hdr->slot_id);
        const uint32_t R_b = uint32_t(hdr->R);
        const uint32_t mb_c = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
        if (slot_id < mb_c && R_b > 0u && R_b <= kVerifyMaxTreeNodes && c_b <= R_b && hdr->base_pos >= 0) {
            const uint32_t seq_row_off = (a.seq_row_offsets_ptr != nullptr) ? a.seq_row_offsets_ptr[b] : (b * a.R_uniform);
            const uint32_t m_cap = desc->max_rows_m;
            const uint32_t base_pos = uint32_t(hdr->base_pos);
            const uint32_t num_layers = min(a.num_layers, kNumLayers);
            device const uint16_t *acc_nodes = reinterpret_cast<device const uint16_t *>(desc->accepted_nodes_ptr)
                                             + (size_t)b * (size_t)desc->max_tree_nodes;

            // 1. Commit accepted window rows (last min(c_b, 128) tokens) across all layers
            if (desc->win_ring_stage_ptr != 0ULL && sp->win_ring_ptr != 0ULL) {
                const uint32_t k_start = (c_b > kWinSize) ? (c_b - kWinSize) : 0u;
                device const uint8_t *w_stage = reinterpret_cast<device const uint8_t *>(desc->win_ring_stage_ptr);
                device uint8_t *w_ring = reinterpret_cast<device uint8_t *>(sp->win_ring_ptr);
                for (uint32_t k = k_start; k < c_b; ++k) {
                    const uint32_t node = uint32_t(acc_nodes[k]);
                    if (node >= R_b) continue;
                    const uint32_t m_row = seq_row_off + node;
                    if (m_row >= m_cap) continue;
                    const uint32_t ring_idx = (base_pos + k) & (kWinSize - 1u);
                    for (uint32_t l = 0u; l < num_layers; ++l) {
                        device const uint32_t *src = reinterpret_cast<device const uint32_t *>(
                            w_stage + ((size_t)m_row * (size_t)num_layers + (size_t)l) * (size_t)kWinRowBytes);
                        device uint32_t *dst = reinterpret_cast<device uint32_t *>(
                            w_ring + (((size_t)l * (size_t)mb_c + (size_t)slot_id) * (size_t)kWinSize + (size_t)ring_idx) * (size_t)kWinRowBytes);
                        if (tid < 132u) dst[tid] = src[tid];
                    }
                }
            }

            // 2. Commit pooled KV (288 B) and Idx (68 B) rows for all 4 kv_src_idx layers (exact 4-case ratio=2 parity + ratio=1!)
            if (sp->page_table_ptr != 0ULL) {
                device int32_t *pt_all = reinterpret_cast<device int32_t *>(sp->page_table_ptr);
                device const uint8_t *kv_stage = reinterpret_cast<device const uint8_t *>(desc->comp_kv_stage_ptr);
                device const uint8_t *ix_stage = reinterpret_cast<device const uint8_t *>(desc->idx_stage_ptr);

                const uint32_t sp_mb = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
                if (slot_id < sp_mb) {
                for (uint32_t ks = 0u; ks < kNumKvSrcLayers; ++ks) {
                    const uint32_t ratio = (ks < kNumRatio2SrcLayers) ? 2u : 1u;
                    device int32_t *pt_slot = pt_all + ((size_t)ks * (size_t)mb_c + (size_t)slot_id) * (size_t)kMaxPagesPerSeq;

                    for (uint32_t k = 0u; k < c_b; ++k) {
                        const uint32_t abs_p = base_pos + k;
                        if (ratio == 2u && ((abs_p & 1u) == 0u)) continue; // Only odd abs_p completes a ratio=2 pair!

                        const uint32_t node = uint32_t(acc_nodes[k]);
                        if (node >= R_b) continue;
                        const uint32_t m_row = seq_row_off + node;
                        if (m_row >= m_cap) continue;
                        const uint32_t comp_row = (ratio == 2u) ? (abs_p >> 1) : abs_p;
                        const uint32_t lpage = comp_row >> 7;
                        const uint32_t row_in_pg = comp_row & (kPageRows - 1u);
                        if (lpage >= kMaxPagesPerSeq) continue;

                        const int32_t phys = pt_slot[lpage];
                        if (phys < 0) continue;

                        // Commit pooled KV row (Track A 288 B AoS OR TB-2 opt-in SoA-128 TQ3/TQ2!)
                        if (kv_stage != nullptr && uint32_t(phys) < sp->n_kv_pages_cap && sp->kv_slab_shift < 32u) {
                            const uint32_t k_slab = (sp->kv_slab_shift > 0u) ? (uint32_t(phys) >> sp->kv_slab_shift) : 0u;
                            const uint32_t k_pg = (sp->kv_slab_shift > 0u) ? (uint32_t(phys) & sp->kv_slab_mask) : uint32_t(phys);
                            if (k_slab < 16u && sp->kv_page_slab_ptrs[k_slab] != 0ULL) {
                                device uint8_t *k_slab_base = reinterpret_cast<device uint8_t *>(sp->kv_page_slab_ptrs[k_slab]);
                                device const uint8_t *k_src_row =
                                    kv_stage + ((size_t)ks * (size_t)m_cap + (size_t)m_row) * (size_t)kCompRowBytes;
                                if (sp->comp_row_bytes == kKvTurbo3RowBytes || sp->comp_row_bytes == kKvTurbo2RowBytes) {
                                    const uint32_t d_bytes = (sp->comp_row_bytes == kKvTurbo3RowBytes) ? kKvTurbo3DataRowBytes : kKvTurbo2DataRowBytes;
                                    const uint32_t n_u32 = d_bytes >> 2;
                                    device const uint32_t *src = reinterpret_cast<device const uint32_t *>(k_src_row);
                                    device uint32_t *dst = reinterpret_cast<device uint32_t *>(
                                        k_slab_base + v41_soa128_data_offset(k_pg, row_in_pg, d_bytes));
                                    if (tid < n_u32) dst[tid] = src[tid];
                                    if (tid == 0u) {
                                        *reinterpret_cast<device uint16_t *>(
                                            k_slab_base + v41_soa128_norm_offset(k_pg, row_in_pg, d_bytes)) =
                                            *reinterpret_cast<device const uint16_t *>(k_src_row + d_bytes);
                                    }
                                } else if (tid < 72u) {
                                    device const uint32_t *src = reinterpret_cast<device const uint32_t *>(k_src_row);
                                    device uint32_t *dst = reinterpret_cast<device uint32_t *>(
                                        k_slab_base + ((size_t)k_pg * (size_t)kPageRows + (size_t)row_in_pg) * (size_t)kCompRowBytes);
                                    dst[tid] = src[tid];
                                }
                            }
                        }

                        // Commit indexer key row (Track A 68 B AoS OR TB-2 opt-in SoA-128 Idx TQ2; supports idx_page_slab_ptrs_hi[4]!)
                        if (ix_stage != nullptr && uint32_t(phys) < sp->n_idx_pages_cap && sp->idx_slab_shift < 32u) {
                            const uint32_t i_slab = (sp->idx_slab_shift > 0u) ? (uint32_t(phys) >> sp->idx_slab_shift) : 0u;
                            const uint32_t i_pg = (sp->idx_slab_shift > 0u) ? (uint32_t(phys) & sp->idx_slab_mask) : uint32_t(phys);
                            if (i_slab < 8u) {
                                const uint64_t ix_slab_addr = (i_slab >= 4u)
                                    ? sp->idx_page_slab_ptrs_hi[i_slab - 4u]
                                    : sp->idx_page_slab_ptrs[i_slab];
                                if (ix_slab_addr != 0ULL) {
                                    device uint8_t *i_slab_base = reinterpret_cast<device uint8_t *>(ix_slab_addr);
                                    device const uint8_t *i_src_row =
                                        ix_stage + ((size_t)ks * (size_t)m_cap + (size_t)m_row) * (size_t)kIdxRowBytes;
                                    if (sp->idx_row_bytes == kIdxTurbo2RowBytes) {
                                        device const uint32_t *src = reinterpret_cast<device const uint32_t *>(i_src_row);
                                        device uint32_t *dst = reinterpret_cast<device uint32_t *>(
                                            i_slab_base + v41_soa128_data_offset(i_pg, row_in_pg, kIdxTurbo2DataRowBytes));
                                        if (tid < 8u) dst[tid] = src[tid];
                                        if (tid == 0u) {
                                            *reinterpret_cast<device uint16_t *>(
                                                i_slab_base + v41_soa128_norm_offset(i_pg, row_in_pg, kIdxTurbo2DataRowBytes)) =
                                                *reinterpret_cast<device const uint16_t *>(i_src_row + kIdxTurbo2DataRowBytes);
                                        }
                                    } else if (tid < 17u) {
                                        device const uint32_t *src = reinterpret_cast<device const uint32_t *>(i_src_row);
                                        device uint32_t *dst = reinterpret_cast<device uint32_t *>(
                                            i_slab_base + ((size_t)i_pg * (size_t)kPageRows + (size_t)row_in_pg) * (size_t)kIdxRowBytes);
                                        dst[tid] = src[tid];
                                    }
                                }
                            }
                        }
                    }
                }
                }
            }

            // 3. Exact 4-case ratio=2 partial commit: if final accepted position (base_pos + c_b - 1) is EVEN,
            //    the sequence ends on an unpaired half-pair and MUST commit the staged partial_kv / partial_gate!
            //    Standardized VerifyStageBuffer per-node layout (kVerifyCommitPartialByNode, required for R_b > 2 / trees):
            //      partial_kv_stage_ptr[m_row][r2][0..511], shape [max_rows_m, 3, 512] float32.
            //    Legacy per-slot fallback (flag unset, R_b <= 2 linear only):
            //      partial_kv_stage_ptr[b][r2][0][0..511], shape [max_slots, 3, 2, 512] float32.
            const uint32_t last_pos = base_pos + c_b - 1u;
            if ((last_pos & 1u) == 0u && desc->partial_kv_stage_ptr != 0ULL && desc->partial_gate_stage_ptr != 0ULL &&
                sp->partial_kv_fp32_ptr != 0ULL && sp->partial_gate_fp32_ptr != 0ULL) {
                const uint32_t last_node = uint32_t(acc_nodes[c_b - 1u]);
                const uint32_t m_last = seq_row_off + last_node;
                const bool by_node = ((a.flags & kVerifyCommitPartialByNode) != 0u);
                if (last_node < R_b && (!by_node || m_last < m_cap)) {
                    device const float *pkv_src_base = reinterpret_cast<device const float *>(desc->partial_kv_stage_ptr);
                    device const float *pgt_src_base = reinterpret_cast<device const float *>(desc->partial_gate_stage_ptr);
                    device float *pkv_dst_base = reinterpret_cast<device float *>(sp->partial_kv_fp32_ptr);
                    device float *pgt_dst_base = reinterpret_cast<device float *>(sp->partial_gate_fp32_ptr);
                    for (uint32_t r2 = 0u; r2 < kNumRatio2SrcLayers; ++r2) {
                        const size_t src_off = by_node
                            ? (((size_t)m_last * (size_t)kNumRatio2SrcLayers + (size_t)r2) * (size_t)kHeadDim)
                            : (((size_t)b * (size_t)kNumRatio2SrcLayers + (size_t)r2) * (size_t)kHeadDim);
                        const size_t dst_off = ((size_t)slot_id * (size_t)kNumRatio2SrcLayers + (size_t)r2) * (size_t)kHeadDim;
                        for (uint d = tid; d < kHeadDim; d += 256u) {
                            pkv_dst_base[dst_off + d] = pkv_src_base[src_off + d];
                            pgt_dst_base[dst_off + d] = pgt_src_base[src_off + d];
                        }
                    }
                }
            }

            // 4. Update engram_hist[slot_id][0..2] & slot_pos[slot_id]
            if (tid == 0u) {
                if (sp->engram_hist_ptr != 0ULL) {
                    device int64_t *eh = reinterpret_cast<device int64_t *>(sp->engram_hist_ptr)
                                       + (size_t)slot_id * (size_t)kEngramHistoryDepth;
                    if ((a.flags & kVerifyCommitUseStagedEngram) != 0u && desc->engram_hist_stage_ptr != 0ULL) {
                        device const int64_t *eh_st = reinterpret_cast<device const int64_t *>(desc->engram_hist_stage_ptr)
                                                    + (size_t)b * (size_t)kEngramHistoryDepth;
                        eh[0] = eh_st[0];
                        eh[1] = eh_st[1];
                        eh[2] = eh_st[2];
                    } else if (a.token_map_ptr != 0ULL && a.token_map_len > 0u) {
                        device const uint32_t *tmap = reinterpret_cast<device const uint32_t *>(a.token_map_ptr);
                        const uint64_t img_mask = hdr->image_mask_u64;
                        for (uint32_t k = 0u; k < c_b; ++k) {
                            const uint32_t node = uint32_t(acc_nodes[k]);
                            if (node < R_b) {
                                int64_t t0;
                                if (node < 64u && ((img_mask >> (node & 63u)) & 1ULL) != 0ULL) {
                                    t0 = -1LL; // Vision token sentinel (matches exec.mm & p7_engram_hist_commit_prefill)
                                } else {
                                    const int32_t raw_tok = hdr->token_ids[node];
                                    t0 = (raw_tok >= 0 && uint32_t(raw_tok) < a.token_map_len)
                                        ? int64_t(tmap[uint32_t(raw_tok)])
                                        : int64_t(a.comp_pad_id);
                                }
                                eh[0] = eh[1];
                                eh[1] = eh[2];
                                eh[2] = t0;
                            }
                        }
                    } else {
                        for (uint32_t k = 0u; k < c_b; ++k) {
                            const uint32_t node = uint32_t(acc_nodes[k]);
                            if (node < R_b) {
                                eh[0] = eh[1];
                                eh[1] = eh[2];
                                eh[2] = int64_t(hdr->token_ids[node]);
                            }
                        }
                    }
                }
                if (sp->slot_pos_ptr != 0ULL) {
                    reinterpret_cast<device int32_t *>(sp->slot_pos_ptr)[slot_id] = int32_t(last_pos);
                }
            }
        }
    }

    // 5. Single-producer (tgid == 0 && tid == 0) release of unused speculative COW pages
    //    into V41GpuFreedPagesRingHeader across all sequences b_rel in [0, min(B, max_slots)):
    //    - Strictly writes ents[head & mask] BEFORE publishing gpu_write_head with release ordering!
    //    - On overflow (head - tail >= capacity): NEVER advances gpu_write_head and NEVER wipes pt_slot[lp]!
    //    - Touches ONLY lp in [new_pages, max_pages), 100% disjoint from [0, new_pages) read in step 2.
    if (tgid == 0u && tid == 0u && (a.flags & kVerifyCommitReleaseSpecPages) != 0u && sp->page_table_ptr != 0ULL) {
        const uint64_t ring_addr = (desc->freed_pages_ring_ptr != 0ULL)
            ? desc->freed_pages_ring_ptr
            : sp->freed_pages_ring_ptr;
        device V41GpuFreedPagesRingHeader *ring =
            reinterpret_cast<device V41GpuFreedPagesRingHeader *>(ring_addr);
        if (ring != nullptr && ring->capacity > 0u && ring->entries_ptr != 0ULL) {
            device atomic_uint *head_p = reinterpret_cast<device atomic_uint *>(&ring->gpu_write_head);
            device const atomic_uint *tail_p = reinterpret_cast<device const atomic_uint *>(&ring->cpu_read_tail);
            device V41FreedPageEntry *ents = reinterpret_cast<device V41FreedPageEntry *>(ring->entries_ptr);
            device int32_t *pt_all = reinterpret_cast<device int32_t *>(sp->page_table_ptr);
            device const V41VerifyStageSlotHeader *hdrs_all =
                reinterpret_cast<device const V41VerifyStageSlotHeader *>(desc->slot_hdrs_ptr);

            const uint32_t start_head = atomic_load_explicit(head_p, memory_order_acquire, mem_flags::mem_device);
            const uint32_t tail = atomic_load_explicit(tail_p, memory_order_acquire, mem_flags::mem_device);
            uint32_t head = start_head;
            uint32_t overflow = 0u;
            const uint32_t n_slots = min(a.B, desc->max_slots);

            for (uint32_t b_rel = 0u; b_rel < n_slots; ++b_rel) {
                const uint32_t c_rel = acc_counts[b_rel];
                if (c_rel == 0u) continue; // Mandatory c_b == 0 no-op guard!
                const V41VerifyStageSlotHeader hdr_rel = hdrs_all[b_rel];
                const uint32_t slot_rel = uint32_t(hdr_rel.slot_id);
                const uint32_t R_rel = uint32_t(hdr_rel.R);
                const uint32_t mb_rel = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
                if (slot_rel >= mb_rel || R_rel == 0u || R_rel > kVerifyMaxTreeNodes ||
                    c_rel > R_rel || hdr_rel.base_pos < 0) {
                    continue;
                }
                const uint32_t base_rel = uint32_t(hdr_rel.base_pos);
                // NP-1 (RT1-D1-10): keep reserve_ahead_tokens (>= R_{t+1}) reserved so 2-deep CB[t+1]
                // never sees its speculative pages freed or zeroed by CB[t]!
                const uint32_t new_seq_len = base_rel + c_rel + a.reserve_ahead_tokens;
                const uint32_t max_seq_len = base_rel + R_rel;
                for (uint32_t ks = 0u; ks < kNumKvSrcLayers; ++ks) {
                    const uint32_t ratio = (ks < kNumRatio2SrcLayers) ? 2u : 1u;
                    const uint32_t new_comp_rows = (ratio == 2u) ? (new_seq_len >> 1) : new_seq_len;
                    const uint32_t max_comp_rows = (ratio == 2u) ? (max_seq_len >> 1) : max_seq_len;
                    const uint32_t new_pages = (new_comp_rows + kPageRows - 1u) >> 7;
                    const uint32_t max_pages = min((max_comp_rows + kPageRows - 1u) >> 7, kMaxPagesPerSeq);
                    device int32_t *pt_slot = pt_all + ((size_t)ks * (size_t)mb_rel + (size_t)slot_rel) * (size_t)kMaxPagesPerSeq;
                    for (uint32_t lp = new_pages; lp < max_pages; ++lp) {
                        const int32_t phys = pt_slot[lp];
                        if (phys >= 0) {
                            if ((head - tail) < ring->capacity) {
                                ents[head & ring->mask] = V41FreedPageEntry{phys, uint16_t(ks), uint16_t(slot_rel)};
                                pt_slot[lp] = -1;
                                head += 1u;
                            } else {
                                overflow += 1u;
                            }
                        }
                    }
                }
            }

            if (head != start_head) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_release, thread_scope_device);
                atomic_store_explicit(head_p, head, memory_order_release, mem_flags::mem_device);
            }
            if (overflow > 0u) {
                device atomic_uint *ovf_p = reinterpret_cast<device atomic_uint *>(&ring->overflow_count);
                atomic_fetch_add_explicit(ovf_p, overflow, memory_order_release, mem_flags::mem_device);
            }
        }
    }
}

// ============================================================================
// TB-2 OPT-IN ROTATED-DOMAIN DECODE ATTENTION KERNEL (B1 Q+O Split-Softmax & B2 wo_a-Absorbed)
//   Strictly opt-in (NEVER invoked when --opt-in-kv-codec=none!).
//   - Defeats RT1's 1.118 ms per-row KV inverse-FWHT wall 4.00x (B1) - 7.88x (B2):
//       * ZERO KV inverse-FWHT! Reads SoA-128 TQ3 (192 B + 2 B) or TQ2-unbiased (128 B + 2 B)
//         directly in rotated domain!
//       * (B1 default): Window FP8 in original domain + Pooled TQ3/TQ2 in rotated domain via
//         in-register 1-SG forward RHT-512 on Q -> 1-SG inverse RHT-512 on O_pool -> exact
//         online-softmax merge with (m_w, l_w, O_w) + attn_sinks + conj-RoPE(448..511) + E4M3.
//       * (B2 opt-in): Both rotated win_ring & pooled TQ3/TQ2 attended in rotated domain with
//         1-SG forward RHT-512 on Q ONLY (0 inverse-FWHT on O!), exact block-7 H_8 x H_64
//         conj-RoPE correction in rotated space, ready for H^T-absorbed wo_a!
//   - Grid: (B, 64, 1), tpg = (32, 1, 1) (1 SG per (b, h), 0 B TGMem, 0 B AGX3 stack spill!).
// ============================================================================
static inline void p2_turbo_get_inv_rope_cs(
    constant V41TurboDecodeAttnArgs &a,
    uint b,
    uint pair_idx,
    thread float &cs_out,
    thread float &sn_inv_out)
{
    if (a.rope_mode == kRopeModeInlineYarn || a.rope_sin_ptr == 0ULL) {
        device const uint16_t* active_slots = reinterpret_cast<device const uint16_t*>(a.active_slots_ptr);
        device const int32_t*  slot_pos     = reinterpret_cast<device const int32_t*>(a.slot_pos_ptr);
        const uint32_t slot_id = get_slot_id(active_slots, b);
        const int32_t  pos_i   = (slot_id < kMaxBatch) ? slot_pos[slot_id] : 0;
        const uint32_t pos     = uint32_t(max(0, pos_i));
        device const V41InlineRopeParams* rp =
            reinterpret_cast<device const V41InlineRopeParams*>(a.rope_cos_ptr);
        device const float* inv_f = (a.ratio == 0u && a.force_yarn_rope == 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
        float cs = 1.0f;
        const float sn = sincos(float(pos) * inv_f[pair_idx], cs);
        cs_out = cs;
        sn_inv_out = -sn;
    } else {
        device const float* rcos = reinterpret_cast<device const float*>(a.rope_cos_ptr);
        device const float* rsin = reinterpret_cast<device const float*>(a.rope_sin_ptr);
        cs_out = rcos[uint64_t(b) * 32ULL + pair_idx];
        sn_inv_out = -rsin[uint64_t(b) * 32ULL + pair_idx];
    }
}

static inline void p2_turbo_load_q_16(
    device const bfloat* q_row, uint lane,
    thread float& v0,  thread float& v1,  thread float& v2,  thread float& v3,
    thread float& v4,  thread float& v5,  thread float& v6,  thread float& v7,
    thread float& v8,  thread float& v9,  thread float& v10, thread float& v11,
    thread float& v12, thread float& v13, thread float& v14, thread float& v15)
{
    v0  = float(q_row[0u  * 32u + lane]); v1  = float(q_row[1u  * 32u + lane]);
    v2  = float(q_row[2u  * 32u + lane]); v3  = float(q_row[3u  * 32u + lane]);
    v4  = float(q_row[4u  * 32u + lane]); v5  = float(q_row[5u  * 32u + lane]);
    v6  = float(q_row[6u  * 32u + lane]); v7  = float(q_row[7u  * 32u + lane]);
    v8  = float(q_row[8u  * 32u + lane]); v9  = float(q_row[9u  * 32u + lane]);
    v10 = float(q_row[10u * 32u + lane]); v11 = float(q_row[11u * 32u + lane]);
    v12 = float(q_row[12u * 32u + lane]); v13 = float(q_row[13u * 32u + lane]);
    v14 = float(q_row[14u * 32u + lane]); v15 = float(q_row[15u * 32u + lane]);
}

// Extract element idx = r * 32 + lane from SoA-128 KV row (r in 0..15, lane in 0..31) directly into scalar float!
static inline float p2_turbo_unpack_kv_elem(
    device const uint8_t* data_row,
    float norm_f,
    uint32_t codec_mode,
    uint r,
    uint lane)
{
    if (codec_mode == kKvCodecTurboLloyd3Bit) {
        device const uint32_t* pu = reinterpret_cast<device const uint32_t*>(data_row + r * 12u);
        const uint32_t c = v41_turbo_unpack3_at(pu[0], pu[1], pu[2], lane);
        return kTurbo3Lut512[c] * norm_f;
    }
    if (codec_mode != kKvCodecTurboLloyd2BitUnbiased) {
        return 0.0f;
    }
    device const uint32_t* pu = reinterpret_cast<device const uint32_t*>(data_row + r * 8u);
    const uint32_t w = (lane < 16u) ? pu[0] : pu[1];
    const uint32_t c = (w >> ((lane & 15u) * 2u)) & 3u;
    return kTurbo2UnbLut512[c] * norm_f;
}

static inline float p2_turbo_unpack_win_elem(device const uint8_t* wp, uint r, uint lane) {
    const uint idx = r * 32u + lane;
    const float sc = ue8m0_to_f32(wp[512u + r]);
    return float(bfloat(e4m3_alu(uint(wp[idx])) * sc));
}

kernel void v41_p2_turbo_rotated_decode_attn(
    constant V41TurboDecodeAttnArgs &a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.x;
    const uint h = tgid.y;
    if (b >= a.B || h >= kNumHeads) return;

    const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
    device const uint16_t* active_slots = reinterpret_cast<device const uint16_t*>(a.active_slots_ptr);
    device const int32_t*  slot_pos     = reinterpret_cast<device const int32_t*>(a.slot_pos_ptr);
    const uint32_t slot_id = get_slot_id(active_slots, b);
    if (slot_id >= eff_mb) return;

    const int32_t  pos        = slot_pos[slot_id];
    const uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
    const uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    const uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
    const uint32_t pool_len   = min(avail_comp, kIdxTopK);

    device const bfloat* q_row = reinterpret_cast<device const bfloat*>(a.Q_ptr)
        + (uint64_t(b) * kNumHeads + h) * kHeadDim;
    device const uint8_t* win_slot = reinterpret_cast<device const uint8_t*>(a.win_ring_ptr)
        + ((uint64_t(a.layer_idx) * eff_mb + slot_id) * kWinSize) * kWinRowBytes;
    device const int32_t* pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (reinterpret_cast<device const int32_t*>(a.page_table_ptr)
           + (uint64_t(a.kv_src_idx) * eff_mb + slot_id) * kMaxPagesPerSeq)
        : nullptr;
    device const int32_t* tk_slot = (a.topk_idx_ptr != 0ULL)
        ? (reinterpret_cast<device const int32_t*>(a.topk_idx_ptr) + uint64_t(b) * kIdxTopK)
        : nullptr;
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    // Load Q in [r * 32 + lane] layout (16 scalar GPRs, ZERO stack spill)
    float q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15;
    p2_turbo_load_q_16(q_row, lane, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15);

    const bool is_b2 = (a.kv_rot_mode == kKvRotAttnB2WoaAbsorbed);
    if (is_b2) {
        // B2: rotate Q ONCE upfront; attend BOTH rotated win_ring AND rotated pooled SoA-128 in rotated space!
        v41_turbo_rht512_fwd_sg(q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, lane);
    }

    // Phase 1: Window FP8 attention (unrotated in B1, rotated in B2)
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
    float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
    float m_w = -INFINITY, l_w = 0.0f;

    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < win_len; ++k) {
        const uint32_t wslot = (win_start + k) & (kWinSize - 1u);
        device const uint8_t* wp = win_slot + uint64_t(wslot) * kWinRowBytes;
        const float k0  = p2_turbo_unpack_win_elem(wp, 0u,  lane);
        const float k1  = p2_turbo_unpack_win_elem(wp, 1u,  lane);
        const float k2  = p2_turbo_unpack_win_elem(wp, 2u,  lane);
        const float k3  = p2_turbo_unpack_win_elem(wp, 3u,  lane);
        const float k4  = p2_turbo_unpack_win_elem(wp, 4u,  lane);
        const float k5  = p2_turbo_unpack_win_elem(wp, 5u,  lane);
        const float k6  = p2_turbo_unpack_win_elem(wp, 6u,  lane);
        const float k7  = p2_turbo_unpack_win_elem(wp, 7u,  lane);
        const float k8  = p2_turbo_unpack_win_elem(wp, 8u,  lane);
        const float k9  = p2_turbo_unpack_win_elem(wp, 9u,  lane);
        const float k10 = p2_turbo_unpack_win_elem(wp, 10u, lane);
        const float k11 = p2_turbo_unpack_win_elem(wp, 11u, lane);
        const float k12 = p2_turbo_unpack_win_elem(wp, 12u, lane);
        const float k13 = p2_turbo_unpack_win_elem(wp, 13u, lane);
        const float k14 = p2_turbo_unpack_win_elem(wp, 14u, lane);
        const float k15 = p2_turbo_unpack_win_elem(wp, 15u, lane);

        float dp = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
                 + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
                 + q8 * k8 + q9 * k9 + q10 * k10 + q11 * k11
                 + q12 * k12 + q13 * k13 + q14 * k14 + q15 * k15;
        const float sc = simd_sum(dp) * kScaleQ;
        const float m_new = max(m_w, sc);
        const float al = (m_w == -INFINITY) ? 0.0f : softmax_exp(m_w - m_new);
        const float pf = softmax_exp(sc - m_new);
        l_w = l_w * al + pf;
        m_w = m_new;
        o0  = o0  * al + pf * k0;  o1  = o1  * al + pf * k1;
        o2  = o2  * al + pf * k2;  o3  = o3  * al + pf * k3;
        o4  = o4  * al + pf * k4;  o5  = o5  * al + pf * k5;
        o6  = o6  * al + pf * k6;  o7  = o7  * al + pf * k7;
        o8  = o8  * al + pf * k8;  o9  = o9  * al + pf * k9;
        o10 = o10 * al + pf * k10; o11 = o11 * al + pf * k11;
        o12 = o12 * al + pf * k12; o13 = o13 * al + pf * k13;
        o14 = o14 * al + pf * k14; o15 = o15 * al + pf * k15;
    }

    // Phase 2: Pooled SoA-128 TQ3 / TQ2-unbiased attention in rotated domain (ZERO KV inverse-FWHT!)
    if (pool_len > 0u && pt_slot != nullptr && tk_slot != nullptr && a.kv_slab_shift < 32u) {
        const uint32_t data_row_bytes = v41_kv_data_row_bytes_for_codec(uint8_t(a.kv_codec_mode));
        if (!is_b2) {
            // B1: forward RHT-512 on Q once per head, accumulate rotated O_pool separately
            v41_turbo_rht512_fwd_sg(q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, lane);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
            float p8 = 0.0f, p9 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            float p12 = 0.0f, p13 = 0.0f, p14 = 0.0f, p15 = 0.0f;
            float m_p = -INFINITY, l_p = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint32_t idx = 0u; idx < pool_len; ++idx) {
                const int32_t cr = tk_slot[idx];
                if (cr < 0 || uint32_t(cr) >= avail_comp) continue;
                const uint32_t lpage = uint32_t(cr) >> 7;
                if (lpage >= kMaxPagesPerSeq) continue;
                const int32_t phys = pt_slot[lpage];
                if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
                const uint32_t slab_idx = (a.kv_slab_shift > 0u) ? (uint32_t(phys) >> a.kv_slab_shift) : 0u;
                if (slab_idx >= 16u || a.kv_slabs[slab_idx] == 0ULL) continue;
                const uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (uint32_t(phys) & a.kv_slab_mask) : uint32_t(phys);
                const uint32_t row_in_pg = uint32_t(cr) & (kPageRows - 1u);
                device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_idx]);
                device const uint8_t* data_row  = slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, data_row_bytes);
                const float norm_f = float(*reinterpret_cast<device const half*>(
                    slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, data_row_bytes)));

                const float k0  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 0u,  lane);
                const float k1  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 1u,  lane);
                const float k2  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 2u,  lane);
                const float k3  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 3u,  lane);
                const float k4  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 4u,  lane);
                const float k5  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 5u,  lane);
                const float k6  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 6u,  lane);
                const float k7  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 7u,  lane);
                const float k8  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 8u,  lane);
                const float k9  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 9u,  lane);
                const float k10 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 10u, lane);
                const float k11 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 11u, lane);
                const float k12 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 12u, lane);
                const float k13 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 13u, lane);
                const float k14 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 14u, lane);
                const float k15 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 15u, lane);

                float dp = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
                         + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
                         + q8 * k8 + q9 * k9 + q10 * k10 + q11 * k11
                         + q12 * k12 + q13 * k13 + q14 * k14 + q15 * k15;
                const float sc = simd_sum(dp) * kScaleQ;
                const float m_new = max(m_p, sc);
                const float al = (m_p == -INFINITY) ? 0.0f : softmax_exp(m_p - m_new);
                const float pf = softmax_exp(sc - m_new);
                l_p = l_p * al + pf;
                m_p = m_new;
                p0  = p0  * al + pf * k0;  p1  = p1  * al + pf * k1;
                p2  = p2  * al + pf * k2;  p3  = p3  * al + pf * k3;
                p4  = p4  * al + pf * k4;  p5  = p5  * al + pf * k5;
                p6  = p6  * al + pf * k6;  p7  = p7  * al + pf * k7;
                p8  = p8  * al + pf * k8;  p9  = p9  * al + pf * k9;
                p10 = p10 * al + pf * k10; p11 = p11 * al + pf * k11;
                p12 = p12 * al + pf * k12; p13 = p13 * al + pf * k13;
                p14 = p14 * al + pf * k14; p15 = p15 * al + pf * k15;
            }

            // B1 Split-Softmax Merge: inverse RHT-512 on O_pool ONCE per head, then exact online merge!
            if (l_p > 0.0f) {
                v41_turbo_rht512_inv_sg(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, lane);
                const float m_both = max(m_w, m_p);
                const float aw = (m_w > -INFINITY) ? softmax_exp(m_w - m_both) : 0.0f;
                const float ap = (m_p > -INFINITY) ? softmax_exp(m_p - m_both) : 0.0f;
                o0  = o0  * aw + p0  * ap; o1  = o1  * aw + p1  * ap;
                o2  = o2  * aw + p2  * ap; o3  = o3  * aw + p3  * ap;
                o4  = o4  * aw + p4  * ap; o5  = o5  * aw + p5  * ap;
                o6  = o6  * aw + p6  * ap; o7  = o7  * aw + p7  * ap;
                o8  = o8  * aw + p8  * ap; o9  = o9  * aw + p9  * ap;
                o10 = o10 * aw + p10 * ap; o11 = o11 * aw + p11 * ap;
                o12 = o12 * aw + p12 * ap; o13 = o13 * aw + p13 * ap;
                o14 = o14 * aw + p14 * ap; o15 = o15 * aw + p15 * ap;
                m_w = m_both;
                l_w = l_w * aw + l_p * ap;
            }
        } else {
            // B2: single unified rotated-domain online softmax straight into (o0..o15, m_w, l_w) -- ZERO O inverse-FWHT!
            #pragma clang loop unroll(disable)
            for (uint32_t idx = 0u; idx < pool_len; ++idx) {
                const int32_t cr = tk_slot[idx];
                if (cr < 0 || uint32_t(cr) >= avail_comp) continue;
                const uint32_t lpage = uint32_t(cr) >> 7;
                if (lpage >= kMaxPagesPerSeq) continue;
                const int32_t phys = pt_slot[lpage];
                if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
                const uint32_t slab_idx = (a.kv_slab_shift > 0u) ? (uint32_t(phys) >> a.kv_slab_shift) : 0u;
                if (slab_idx >= 16u || a.kv_slabs[slab_idx] == 0ULL) continue;
                const uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (uint32_t(phys) & a.kv_slab_mask) : uint32_t(phys);
                const uint32_t row_in_pg = uint32_t(cr) & (kPageRows - 1u);
                device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_idx]);
                device const uint8_t* data_row  = slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, data_row_bytes);
                const float norm_f = float(*reinterpret_cast<device const half*>(
                    slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, data_row_bytes)));

                const float k0  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 0u,  lane);
                const float k1  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 1u,  lane);
                const float k2  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 2u,  lane);
                const float k3  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 3u,  lane);
                const float k4  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 4u,  lane);
                const float k5  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 5u,  lane);
                const float k6  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 6u,  lane);
                const float k7  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 7u,  lane);
                const float k8  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 8u,  lane);
                const float k9  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 9u,  lane);
                const float k10 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 10u, lane);
                const float k11 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 11u, lane);
                const float k12 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 12u, lane);
                const float k13 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 13u, lane);
                const float k14 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 14u, lane);
                const float k15 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 15u, lane);

                float dp = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
                         + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
                         + q8 * k8 + q9 * k9 + q10 * k10 + q11 * k11
                         + q12 * k12 + q13 * k13 + q14 * k14 + q15 * k15;
                const float sc = simd_sum(dp) * kScaleQ;
                const float m_new = max(m_w, sc);
                const float al = (m_w == -INFINITY) ? 0.0f : softmax_exp(m_w - m_new);
                const float pf = softmax_exp(sc - m_new);
                l_w = l_w * al + pf;
                m_w = m_new;
                o0  = o0  * al + pf * k0;  o1  = o1  * al + pf * k1;
                o2  = o2  * al + pf * k2;  o3  = o3  * al + pf * k3;
                o4  = o4  * al + pf * k4;  o5  = o5  * al + pf * k5;
                o6  = o6  * al + pf * k6;  o7  = o7  * al + pf * k7;
                o8  = o8  * al + pf * k8;  o9  = o9  * al + pf * k9;
                o10 = o10 * al + pf * k10; o11 = o11 * al + pf * k11;
                o12 = o12 * al + pf * k12; o13 = o13 * al + pf * k13;
                o14 = o14 * al + pf * k14; o15 = o15 * al + pf * k15;
            }
        }
    }

    // Unified FP32 attn_sinks ONCE (exact scalar commuting with R_512!)
    const float sk_v = (a.attn_sink_ptr != 0ULL)
        ? reinterpret_cast<device const float*>(a.attn_sink_ptr)[h]
        : -INFINITY;
    float sc_o = 0.0f;
    if (isnan(m_w) || isnan(l_w) || isnan(sk_v)) {
        sc_o = NAN;
    } else {
        const float mf = max(m_w, sk_v);
        const float ew = (m_w > -INFINITY) ? softmax_exp(m_w - mf) : 0.0f;
        const float es = (sk_v > -INFINITY) ? softmax_exp(sk_v - mf) : 0.0f;
        const float den = l_w * ew + es;
        sc_o = (den > 0.0f) ? (ew / den) : 0.0f;
    }
    o0  *= sc_o; o1  *= sc_o; o2  *= sc_o; o3  *= sc_o;
    o4  *= sc_o; o5  *= sc_o; o6  *= sc_o; o7  *= sc_o;
    o8  *= sc_o; o9  *= sc_o; o10 *= sc_o; o11 *= sc_o;
    o12 *= sc_o; o13 *= sc_o; o14 *= sc_o; o15 *= sc_o;

    // Optional fused conjugate-RoPE(448..511) + group-32 E4M3FN act_quant epilogue
    device bfloat* out_row = reinterpret_cast<device bfloat*>(a.out_bf_ptr)
        + (uint64_t(b) * kNumHeads + h) * kHeadDim;
    if (a.do_epilogue != 0u) {
        float cs_lo = 1.0f, sn_lo = 0.0f, cs_hi = 1.0f, sn_hi = 0.0f;
        p2_turbo_get_inv_rope_cs(a, b, lane >> 1, cs_lo, sn_lo);
        p2_turbo_get_inv_rope_cs(a, b, 16u + (lane >> 1), cs_hi, sn_hi);
        if (is_b2) {
            v41_turbo_b2_rope_correct_sg(o0, o1, o2, o3, o4, o5, o6, o7,
                                         o8, o9, o10, o11, o12, o13, o14, o15,
                                         cs_lo, sn_lo, cs_hi, sn_hi, lane);
        } else {
            // B1: o14 holds dims 448..479, o15 holds dims 480..511 (1-SG adjacent pair via xor(1))
            // With sn = -sin(+pos): even (x' = x*cs - y*sn), odd (y' = y*cs + x*sn)
            const float p14 = simd_shuffle_xor(o14, ushort(1));
            const float p15 = simd_shuffle_xor(o15, ushort(1));
            const bool is_odd = ((lane & 1u) != 0u);
            {
                #pragma clang fp contract(off)
                o14 = float(bfloat(is_odd ? (o14 * cs_lo + p14 * sn_lo) : (o14 * cs_lo - p14 * sn_lo)));
                o15 = float(bfloat(is_odd ? (o15 * cs_hi + p15 * sn_hi) : (o15 * cs_hi - p15 * sn_hi)));
            }
        }
        // Group-32 E4M3FN act_quant per 32-element slice r=0..15 (1 simd_max per r -> exact group-32!)
        #define V41_T_EMIT_AQ(R, VAL) \
        { \
            const float vf = float(bfloat(VAL)); \
            const float am = clamp(simd_max(abs(vf)), 1e-4f, 3.38953139e38f); \
            const float sq = act_scale_e4m3(am); \
            out_row[(R) * 32u + lane] = q_e4m3_exact(vf, sq); \
        }
        V41_T_EMIT_AQ(0u,  o0);  V41_T_EMIT_AQ(1u,  o1);
        V41_T_EMIT_AQ(2u,  o2);  V41_T_EMIT_AQ(3u,  o3);
        V41_T_EMIT_AQ(4u,  o4);  V41_T_EMIT_AQ(5u,  o5);
        V41_T_EMIT_AQ(6u,  o6);  V41_T_EMIT_AQ(7u,  o7);
        V41_T_EMIT_AQ(8u,  o8);  V41_T_EMIT_AQ(9u,  o9);
        V41_T_EMIT_AQ(10u, o10); V41_T_EMIT_AQ(11u, o11);
        V41_T_EMIT_AQ(12u, o12); V41_T_EMIT_AQ(13u, o13);
        V41_T_EMIT_AQ(14u, o14); V41_T_EMIT_AQ(15u, o15);
        #undef V41_T_EMIT_AQ
    } else {
        out_row[0u  * 32u + lane] = bfloat(o0);  out_row[1u  * 32u + lane] = bfloat(o1);
        out_row[2u  * 32u + lane] = bfloat(o2);  out_row[3u  * 32u + lane] = bfloat(o3);
        out_row[4u  * 32u + lane] = bfloat(o4);  out_row[5u  * 32u + lane] = bfloat(o5);
        out_row[6u  * 32u + lane] = bfloat(o6);  out_row[7u  * 32u + lane] = bfloat(o7);
        out_row[8u  * 32u + lane] = bfloat(o8);  out_row[9u  * 32u + lane] = bfloat(o9);
        out_row[10u * 32u + lane] = bfloat(o10); out_row[11u * 32u + lane] = bfloat(o11);
        out_row[12u * 32u + lane] = bfloat(o12); out_row[13u * 32u + lane] = bfloat(o13);
        out_row[14u * 32u + lane] = bfloat(o14); out_row[15u * 32u + lane] = bfloat(o15);
    }
}

// ============================================================================
// TB-2 OPT-IN ROTATED-DOMAIN MULTI-TOKEN / TREE VERIFY ATTENTION (B1 & B2, 0 B SPILL!)
//   Handles O3B-P1 speculative verification (linear OR branching tree via tree_anc_mask_u64)
//   with ZERO per-KV-row inverse-FWHT: reads prior win_ring + win_new_ptr and paged SoA-128
//   kv_slabs + optional staged transactional comp_new_stage_ptr!
//   Grid: (total_q, 64, 1), tpg = (32, 1, 1), 0 B TGMem, 0 B AGX3 stack spill.
// ============================================================================
kernel void v41_p2_turbo_rotated_verify_attn(
    constant V41TurboVerifyAttnArgs &a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid.x;
    const uint h = tgid.y;
    if (m >= a.total_q || h >= kNumHeads || a.B == 0u) return;

    device const uint32_t* seq_offs = reinterpret_cast<device const uint32_t*>(a.seq_offsets_ptr);
    device const uint32_t* seq_lens = reinterpret_cast<device const uint32_t*>(a.seq_lens_ptr);
    uint lo = 0u, hi = a.B;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (seq_offs[mid] <= m) lo = mid;
        else hi = mid;
    }
    const uint b = lo;
    const uint seq_off = seq_offs[b];
    const uint R_b = (seq_lens != nullptr) ? seq_lens[b] : a.R_uniform;
    const uint qi = m - seq_off;
    if (b >= a.B || qi >= R_b) return;

    const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
    device const uint16_t* active_slots = reinterpret_cast<device const uint16_t*>(a.active_slots_ptr);
    device const int32_t*  slot_pos     = reinterpret_cast<device const int32_t*>(a.slot_pos_ptr);
    const uint32_t slot_id = get_slot_id(active_slots, b);
    if (slot_id >= eff_mb) return;

    const int32_t sp_i = slot_pos[slot_id];
    const uint32_t start_pos = (sp_i < 0) ? 0u : uint32_t(sp_i + 1);
    const uint32_t prior_win = min(start_pos, kWinSize);
    const uint32_t win_start = start_pos - prior_win;
    device const uint16_t* t_dep = (a.is_tree != 0u && a.tree_depth_ptr != 0ULL)
        ? reinterpret_cast<device const uint16_t*>(a.tree_depth_ptr) : nullptr;
    device const uint64_t* t_msk = (a.is_tree != 0u && a.tree_anc_mask_ptr != 0ULL)
        ? reinterpret_cast<device const uint64_t*>(a.tree_anc_mask_ptr) : nullptr;
    const uint32_t depth_q = (t_dep != nullptr) ? uint32_t(t_dep[m]) : qi;
    const uint32_t pos_q = start_pos + depth_q;
    const uint32_t c_len_prior = (a.ratio > 0u) ? (start_pos / a.ratio) : 0u;
    const uint32_t avail_comp = (a.ratio > 0u) ? ((pos_q + 1u) / a.ratio) : 0u;
    const uint32_t pool_len = min(avail_comp, kIdxTopK);

    device const bfloat* q_row = reinterpret_cast<device const bfloat*>(a.Q_ptr)
        + (uint64_t(m) * kNumHeads + h) * kHeadDim;
    device const uint8_t* win_slot = reinterpret_cast<device const uint8_t*>(a.win_ring_ptr)
        + ((uint64_t(a.layer_idx) * eff_mb + slot_id) * kWinSize) * kWinRowBytes;
    device const uint8_t* win_new_base = reinterpret_cast<device const uint8_t*>(a.win_new_ptr);
    device const int32_t* pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (reinterpret_cast<device const int32_t*>(a.page_table_ptr)
           + (uint64_t(a.kv_src_idx) * eff_mb + slot_id) * kMaxPagesPerSeq)
        : nullptr;
    device const int32_t* tk_slot = (a.topk_idx_ptr != 0ULL)
        ? (reinterpret_cast<device const int32_t*>(a.topk_idx_ptr) + uint64_t(m) * kIdxTopK)
        : nullptr;
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    float q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15;
    p2_turbo_load_q_16(q_row, lane, q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15);

    const bool is_b2 = (a.kv_rot_mode == kKvRotAttnB2WoaAbsorbed);
    if (is_b2) {
        v41_turbo_rht512_fwd_sg(q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, lane);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float o8 = 0.0f, o9 = 0.0f, o10 = 0.0f, o11 = 0.0f;
    float o12 = 0.0f, o13 = 0.0f, o14 = 0.0f, o15 = 0.0f;
    float m_w = -INFINITY, l_w = 0.0f;

    // Helper macro for one window row dot + online softmax update (keeps GPRs tiny, 0 B spill)
    #define V41_TV_ACC_WIN(WP_PTR) \
    { \
        const float k0  = p2_turbo_unpack_win_elem((WP_PTR), 0u,  lane); \
        const float k1  = p2_turbo_unpack_win_elem((WP_PTR), 1u,  lane); \
        const float k2  = p2_turbo_unpack_win_elem((WP_PTR), 2u,  lane); \
        const float k3  = p2_turbo_unpack_win_elem((WP_PTR), 3u,  lane); \
        const float k4  = p2_turbo_unpack_win_elem((WP_PTR), 4u,  lane); \
        const float k5  = p2_turbo_unpack_win_elem((WP_PTR), 5u,  lane); \
        const float k6  = p2_turbo_unpack_win_elem((WP_PTR), 6u,  lane); \
        const float k7  = p2_turbo_unpack_win_elem((WP_PTR), 7u,  lane); \
        const float k8  = p2_turbo_unpack_win_elem((WP_PTR), 8u,  lane); \
        const float k9  = p2_turbo_unpack_win_elem((WP_PTR), 9u,  lane); \
        const float k10 = p2_turbo_unpack_win_elem((WP_PTR), 10u, lane); \
        const float k11 = p2_turbo_unpack_win_elem((WP_PTR), 11u, lane); \
        const float k12 = p2_turbo_unpack_win_elem((WP_PTR), 12u, lane); \
        const float k13 = p2_turbo_unpack_win_elem((WP_PTR), 13u, lane); \
        const float k14 = p2_turbo_unpack_win_elem((WP_PTR), 14u, lane); \
        const float k15 = p2_turbo_unpack_win_elem((WP_PTR), 15u, lane); \
        const float dp = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3 \
                       + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7 \
                       + q8 * k8 + q9 * k9 + q10 * k10 + q11 * k11 \
                       + q12 * k12 + q13 * k13 + q14 * k14 + q15 * k15; \
        const float sc = simd_sum(dp) * kScaleQ; \
        const float m_new = max(m_w, sc); \
        const float al = (m_w == -INFINITY) ? 0.0f : softmax_exp(m_w - m_new); \
        const float pf = softmax_exp(sc - m_new); \
        l_w = l_w * al + pf; m_w = m_new; \
        o0  = o0  * al + pf * k0;  o1  = o1  * al + pf * k1; \
        o2  = o2  * al + pf * k2;  o3  = o3  * al + pf * k3; \
        o4  = o4  * al + pf * k4;  o5  = o5  * al + pf * k5; \
        o6  = o6  * al + pf * k6;  o7  = o7  * al + pf * k7; \
        o8  = o8  * al + pf * k8;  o9  = o9  * al + pf * k9; \
        o10 = o10 * al + pf * k10; o11 = o11 * al + pf * k11; \
        o12 = o12 * al + pf * k12; o13 = o13 * al + pf * k13; \
        o14 = o14 * al + pf * k14; o15 = o15 * al + pf * k15; \
    }

    // Phase 1a: Prior committed win_ring entries within SWA-128 of pos_q
    const uint32_t win_lo = (pos_q + 1u > kWinSize) ? (pos_q + 1u - kWinSize) : 0u;
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0u; k < prior_win; ++k) {
        const uint32_t abs_p = win_start + k;
        if (abs_p < win_lo) continue;
        device const uint8_t* wp = win_slot + uint64_t(abs_p & (kWinSize - 1u)) * kWinRowBytes;
        V41_TV_ACC_WIN(wp);
    }

    // Phase 1b: Ancestor candidate window entries from win_new_ptr
    const uint64_t anc_mask = (t_msk != nullptr) ? t_msk[m] : 0ULL;
    const uint32_t r_lim = (t_msk != nullptr) ? min(R_b, kVerifyMaxTreeNodes) : (qi + 1u);
    #pragma clang loop unroll(disable)
    for (uint32_t c = 0u; c < r_lim; ++c) {
        if (t_msk != nullptr && (((anc_mask >> (c & 63u)) & 1ULL) == 0ULL)) continue;
        const uint32_t d_c = (t_dep != nullptr) ? uint32_t(t_dep[seq_off + c]) : c;
        const uint32_t abs_p = start_pos + d_c;
        if (abs_p < win_lo || abs_p > pos_q) continue;
        device const uint8_t* wp = win_new_base + uint64_t(seq_off + c) * kWinRowBytes;
        V41_TV_ACC_WIN(wp);
    }
    #undef V41_TV_ACC_WIN

    // Phase 2: Pooled SoA-128 TQ3/TQ2 (plus staged candidate rows when has_staged_kv != 0!)
    if (pool_len > 0u && pt_slot != nullptr && tk_slot != nullptr && a.kv_slab_shift < 32u) {
        const uint32_t data_row_bytes = v41_kv_data_row_bytes_for_codec(uint8_t(a.kv_codec_mode));
        if (!is_b2) {
            v41_turbo_rht512_fwd_sg(q0, q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, lane);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
            float p8 = 0.0f, p9 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            float p12 = 0.0f, p13 = 0.0f, p14 = 0.0f, p15 = 0.0f;
            float m_p = -INFINITY, l_p = 0.0f;

            #pragma clang loop unroll(disable)
            for (uint32_t idx = 0u; idx < pool_len; ++idx) {
                const int32_t cr = tk_slot[idx];
                if (cr < 0 || uint32_t(cr) >= avail_comp) continue;
                device const uint8_t* data_row = nullptr;
                float norm_f = 0.0f;
                if (a.has_staged_kv != 0u && uint32_t(cr) >= c_len_prior && a.comp_new_stage_ptr != 0ULL) {
                    const uint32_t r_scan = (t_msk != nullptr) ? min(R_b, kVerifyMaxTreeNodes) : (qi + 1u);
                    for (uint32_t c = 0u; c < r_scan; ++c) {
                        if (t_msk != nullptr && (((anc_mask >> (c & 63u)) & 1ULL) == 0ULL)) continue;
                        const uint32_t d_c = (t_dep != nullptr) ? uint32_t(t_dep[seq_off + c]) : c;
                        const uint32_t ap = start_pos + d_c;
                        if (((ap + 1u) % a.ratio) == 0u && (ap / a.ratio) == uint32_t(cr)) {
                            device const uint8_t* st = reinterpret_cast<device const uint8_t*>(a.comp_new_stage_ptr)
                                + uint64_t(seq_off + c) * kCompRowBytes;
                            data_row = st;
                            norm_f = float(*reinterpret_cast<device const half*>(st + data_row_bytes));
                            break;
                        }
                    }
                } else {
                    const uint32_t lpage = uint32_t(cr) >> 7;
                    if (lpage >= kMaxPagesPerSeq) continue;
                    const int32_t phys = pt_slot[lpage];
                    if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
                    const uint32_t slab_idx = (a.kv_slab_shift > 0u) ? (uint32_t(phys) >> a.kv_slab_shift) : 0u;
                    if (slab_idx >= 16u || a.kv_slabs[slab_idx] == 0ULL) continue;
                    const uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (uint32_t(phys) & a.kv_slab_mask) : uint32_t(phys);
                    const uint32_t row_in_pg = uint32_t(cr) & (kPageRows - 1u);
                    device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_idx]);
                    data_row = slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, data_row_bytes);
                    norm_f = float(*reinterpret_cast<device const half*>(
                        slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, data_row_bytes)));
                }
                if (data_row == nullptr) continue;

                const float k0  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 0u,  lane);
                const float k1  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 1u,  lane);
                const float k2  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 2u,  lane);
                const float k3  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 3u,  lane);
                const float k4  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 4u,  lane);
                const float k5  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 5u,  lane);
                const float k6  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 6u,  lane);
                const float k7  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 7u,  lane);
                const float k8  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 8u,  lane);
                const float k9  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 9u,  lane);
                const float k10 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 10u, lane);
                const float k11 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 11u, lane);
                const float k12 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 12u, lane);
                const float k13 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 13u, lane);
                const float k14 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 14u, lane);
                const float k15 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 15u, lane);
                const float dp = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
                               + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
                               + q8 * k8 + q9 * k9 + q10 * k10 + q11 * k11
                               + q12 * k12 + q13 * k13 + q14 * k14 + q15 * k15;
                const float sc = simd_sum(dp) * kScaleQ;
                const float m_new = max(m_p, sc);
                const float al = (m_p == -INFINITY) ? 0.0f : softmax_exp(m_p - m_new);
                const float pf = softmax_exp(sc - m_new);
                l_p = l_p * al + pf; m_p = m_new;
                p0  = p0  * al + pf * k0;  p1  = p1  * al + pf * k1;
                p2  = p2  * al + pf * k2;  p3  = p3  * al + pf * k3;
                p4  = p4  * al + pf * k4;  p5  = p5  * al + pf * k5;
                p6  = p6  * al + pf * k6;  p7  = p7  * al + pf * k7;
                p8  = p8  * al + pf * k8;  p9  = p9  * al + pf * k9;
                p10 = p10 * al + pf * k10; p11 = p11 * al + pf * k11;
                p12 = p12 * al + pf * k12; p13 = p13 * al + pf * k13;
                p14 = p14 * al + pf * k14; p15 = p15 * al + pf * k15;
            }
            if (l_p > 0.0f) {
                v41_turbo_rht512_inv_sg(p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15, lane);
                const float m_both = max(m_w, m_p);
                const float aw = (m_w > -INFINITY) ? softmax_exp(m_w - m_both) : 0.0f;
                const float ap = (m_p > -INFINITY) ? softmax_exp(m_p - m_both) : 0.0f;
                o0  = o0  * aw + p0  * ap; o1  = o1  * aw + p1  * ap;
                o2  = o2  * aw + p2  * ap; o3  = o3  * aw + p3  * ap;
                o4  = o4  * aw + p4  * ap; o5  = o5  * aw + p5  * ap;
                o6  = o6  * aw + p6  * ap; o7  = o7  * aw + p7  * ap;
                o8  = o8  * aw + p8  * ap; o9  = o9  * aw + p9  * ap;
                o10 = o10 * aw + p10 * ap; o11 = o11 * aw + p11 * ap;
                o12 = o12 * aw + p12 * ap; o13 = o13 * aw + p13 * ap;
                o14 = o14 * aw + p14 * ap; o15 = o15 * aw + p15 * ap;
                m_w = m_both;
                l_w = l_w * aw + l_p * ap;
            }
        } else {
            #pragma clang loop unroll(disable)
            for (uint32_t idx = 0u; idx < pool_len; ++idx) {
                const int32_t cr = tk_slot[idx];
                if (cr < 0 || uint32_t(cr) >= avail_comp) continue;
                device const uint8_t* data_row = nullptr;
                float norm_f = 0.0f;
                if (a.has_staged_kv != 0u && uint32_t(cr) >= c_len_prior && a.comp_new_stage_ptr != 0ULL) {
                    const uint32_t r_scan = (t_msk != nullptr) ? min(R_b, kVerifyMaxTreeNodes) : (qi + 1u);
                    for (uint32_t c = 0u; c < r_scan; ++c) {
                        if (t_msk != nullptr && (((anc_mask >> (c & 63u)) & 1ULL) == 0ULL)) continue;
                        const uint32_t d_c = (t_dep != nullptr) ? uint32_t(t_dep[seq_off + c]) : c;
                        const uint32_t ap = start_pos + d_c;
                        if (((ap + 1u) % a.ratio) == 0u && (ap / a.ratio) == uint32_t(cr)) {
                            device const uint8_t* st = reinterpret_cast<device const uint8_t*>(a.comp_new_stage_ptr)
                                + uint64_t(seq_off + c) * kCompRowBytes;
                            data_row = st;
                            norm_f = float(*reinterpret_cast<device const half*>(st + data_row_bytes));
                            break;
                        }
                    }
                } else {
                    const uint32_t lpage = uint32_t(cr) >> 7;
                    if (lpage >= kMaxPagesPerSeq) continue;
                    const int32_t phys = pt_slot[lpage];
                    if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
                    const uint32_t slab_idx = (a.kv_slab_shift > 0u) ? (uint32_t(phys) >> a.kv_slab_shift) : 0u;
                    if (slab_idx >= 16u || a.kv_slabs[slab_idx] == 0ULL) continue;
                    const uint32_t pg_in_slb = (a.kv_slab_shift > 0u) ? (uint32_t(phys) & a.kv_slab_mask) : uint32_t(phys);
                    const uint32_t row_in_pg = uint32_t(cr) & (kPageRows - 1u);
                    device const uint8_t* slab_base = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_idx]);
                    data_row = slab_base + v41_soa128_data_offset(pg_in_slb, row_in_pg, data_row_bytes);
                    norm_f = float(*reinterpret_cast<device const half*>(
                        slab_base + v41_soa128_norm_offset(pg_in_slb, row_in_pg, data_row_bytes)));
                }
                if (data_row == nullptr) continue;

                const float k0  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 0u,  lane);
                const float k1  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 1u,  lane);
                const float k2  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 2u,  lane);
                const float k3  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 3u,  lane);
                const float k4  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 4u,  lane);
                const float k5  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 5u,  lane);
                const float k6  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 6u,  lane);
                const float k7  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 7u,  lane);
                const float k8  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 8u,  lane);
                const float k9  = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 9u,  lane);
                const float k10 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 10u, lane);
                const float k11 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 11u, lane);
                const float k12 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 12u, lane);
                const float k13 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 13u, lane);
                const float k14 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 14u, lane);
                const float k15 = p2_turbo_unpack_kv_elem(data_row, norm_f, a.kv_codec_mode, 15u, lane);
                const float dp = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3
                               + q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7
                               + q8 * k8 + q9 * k9 + q10 * k10 + q11 * k11
                               + q12 * k12 + q13 * k13 + q14 * k14 + q15 * k15;
                const float sc = simd_sum(dp) * kScaleQ;
                const float m_new = max(m_w, sc);
                const float al = (m_w == -INFINITY) ? 0.0f : softmax_exp(m_w - m_new);
                const float pf = softmax_exp(sc - m_new);
                l_w = l_w * al + pf; m_w = m_new;
                o0  = o0  * al + pf * k0;  o1  = o1  * al + pf * k1;
                o2  = o2  * al + pf * k2;  o3  = o3  * al + pf * k3;
                o4  = o4  * al + pf * k4;  o5  = o5  * al + pf * k5;
                o6  = o6  * al + pf * k6;  o7  = o7  * al + pf * k7;
                o8  = o8  * al + pf * k8;  o9  = o9  * al + pf * k9;
                o10 = o10 * al + pf * k10; o11 = o11 * al + pf * k11;
                o12 = o12 * al + pf * k12; o13 = o13 * al + pf * k13;
                o14 = o14 * al + pf * k14; o15 = o15 * al + pf * k15;
            }
        }
    }

    const float sk_v = (a.attn_sink_ptr != 0ULL) ? reinterpret_cast<device const float*>(a.attn_sink_ptr)[h] : -INFINITY;
    float sc_o = 0.0f;
    if (isnan(m_w) || isnan(l_w) || isnan(sk_v)) {
        sc_o = NAN;
    } else {
        const float mf = max(m_w, sk_v);
        const float ew = (m_w > -INFINITY) ? softmax_exp(m_w - mf) : 0.0f;
        const float es = (sk_v > -INFINITY) ? softmax_exp(sk_v - mf) : 0.0f;
        const float den = l_w * ew + es;
        sc_o = (den > 0.0f) ? (ew / den) : 0.0f;
    }
    o0  *= sc_o; o1  *= sc_o; o2  *= sc_o; o3  *= sc_o;
    o4  *= sc_o; o5  *= sc_o; o6  *= sc_o; o7  *= sc_o;
    o8  *= sc_o; o9  *= sc_o; o10 *= sc_o; o11 *= sc_o;
    o12 *= sc_o; o13 *= sc_o; o14 *= sc_o; o15 *= sc_o;

    device bfloat* out_row = reinterpret_cast<device bfloat*>(a.out_bf_ptr)
        + (uint64_t(m) * kNumHeads + h) * kHeadDim;
    if (a.do_epilogue != 0u) {
        device const V41InlineRopeParams* rp = reinterpret_cast<device const V41InlineRopeParams*>(a.rope_cos_ptr);
        device const float* inv_f = (a.ratio == 0u && a.force_yarn_rope == 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
        float cs_lo = 1.0f, cs_hi = 1.0f;
        const float sn_lo = -sincos(float(pos_q) * inv_f[lane >> 1], cs_lo);
        const float sn_hi = -sincos(float(pos_q) * inv_f[16u + (lane >> 1)], cs_hi);
        if (is_b2) {
            v41_turbo_b2_rope_correct_sg(o0, o1, o2, o3, o4, o5, o6, o7,
                                         o8, o9, o10, o11, o12, o13, o14, o15,
                                         cs_lo, sn_lo, cs_hi, sn_hi, lane);
        } else {
            const float p14 = simd_shuffle_xor(o14, ushort(1));
            const float p15 = simd_shuffle_xor(o15, ushort(1));
            const bool is_odd = ((lane & 1u) != 0u);
            {
                #pragma clang fp contract(off)
                o14 = float(bfloat(is_odd ? (o14 * cs_lo + p14 * sn_lo) : (o14 * cs_lo - p14 * sn_lo)));
                o15 = float(bfloat(is_odd ? (o15 * cs_hi + p15 * sn_hi) : (o15 * cs_hi - p15 * sn_hi)));
            }
        }
        #define V41_TV_EMIT_AQ(R, VAL) \
        { \
            const float vf = float(bfloat(VAL)); \
            const float am = clamp(simd_max(abs(vf)), 1e-4f, 3.38953139e38f); \
            const float sq = act_scale_e4m3(am); \
            out_row[(R) * 32u + lane] = q_e4m3_exact(vf, sq); \
        }
        V41_TV_EMIT_AQ(0u,  o0);  V41_TV_EMIT_AQ(1u,  o1);
        V41_TV_EMIT_AQ(2u,  o2);  V41_TV_EMIT_AQ(3u,  o3);
        V41_TV_EMIT_AQ(4u,  o4);  V41_TV_EMIT_AQ(5u,  o5);
        V41_TV_EMIT_AQ(6u,  o6);  V41_TV_EMIT_AQ(7u,  o7);
        V41_TV_EMIT_AQ(8u,  o8);  V41_TV_EMIT_AQ(9u,  o9);
        V41_TV_EMIT_AQ(10u, o10); V41_TV_EMIT_AQ(11u, o11);
        V41_TV_EMIT_AQ(12u, o12); V41_TV_EMIT_AQ(13u, o13);
        V41_TV_EMIT_AQ(14u, o14); V41_TV_EMIT_AQ(15u, o15);
        #undef V41_TV_EMIT_AQ
    } else {
        out_row[0u  * 32u + lane] = bfloat(o0);  out_row[1u  * 32u + lane] = bfloat(o1);
        out_row[2u  * 32u + lane] = bfloat(o2);  out_row[3u  * 32u + lane] = bfloat(o3);
        out_row[4u  * 32u + lane] = bfloat(o4);  out_row[5u  * 32u + lane] = bfloat(o5);
        out_row[6u  * 32u + lane] = bfloat(o6);  out_row[7u  * 32u + lane] = bfloat(o7);
        out_row[8u  * 32u + lane] = bfloat(o8);  out_row[9u  * 32u + lane] = bfloat(o9);
        out_row[10u * 32u + lane] = bfloat(o10); out_row[11u * 32u + lane] = bfloat(o11);
        out_row[12u * 32u + lane] = bfloat(o12); out_row[13u * 32u + lane] = bfloat(o13);
        out_row[14u * 32u + lane] = bfloat(o14); out_row[15u * 32u + lane] = bfloat(o15);
    }
}

// 17. NP-3 LIVE-SILICON-PROVEN 0 B-SPILL bf16_sd2_unpack_sk (M=2..40 Verify)
//     (SK-P permanently pruned per v3 §0.2 & RT1-D3-13..16!)
//     - rt2_v3s_bf16_sk_sd2      : gpr=96, ureg=60, stack_bytes=0, 2,904 B TGMem
//     - rt2_v3s_splitk_merge_epi : gpr=23, ureg=68, stack_bytes=0, 0 B TGMem
//     - All 5 fixes: per-seq slot_pos, tmask==0 guard, vis_lim/max_u, H5 tree,
//       full saw_nan propagation (sinks, part_m, part_l), eff_sk=min(SK, n_tiles).
// ============================================================================
struct P2VerifyV3sBf16SkTgMem {
    uint64_t tg_ptrs[6];     //    48 B: [0]=win_base,[1]=pool_base,[2]=topk_qr,[3]=part_o_dst,[4]=tmask,[5]=0
    uint32_t tg_u[8];        //    32 B: [0]=prior_start,[1]=n_prior_vis,[2]=n_new_vis,[3]=win_prior,[4]=qi,[5]=depth_r,[6]=valid_slot,[7]=0
    int32_t  sel[64];        //   256 B
    int32_t  live[2];        //     8 B
    float    red_max[4][16]; //   256 B
    float    red_sum[4][16]; //   256 B
    bfloat   p_hi[4][256];   // 2,048 B
};
V41_STATIC_ASSERT(sizeof(P2VerifyV3sBf16SkTgMem) == 2904u, "P2VerifyV3sBf16SkTgMem must be 2,904 B");

static inline uint p2_v3s_sk_compute_depth_r(
    uint is_tree, uint qi, uint qr, uint64_t tmask,
    device const uint16_t* tree_depth)
{
    if (is_tree == 0u) return qi;
    if (tree_depth != nullptr) return uint(tree_depth[qr]);
    const uint pc = uint(popcount(tmask));
    return (pc > 0u) ? (pc - 1u) : 0u;
}

// Grid: (eff_sk, total_q, 8) [hg = tgid.z & 3, sd = tgid.z >> 2], tpg = (128, 1, 1)
template <bool Q_MXFP8>
static inline void rt2_v3s_bf16_sk_sd2_impl(
    const device uint8_t*              q_raw,
    const device bfloat*               win_bf_all,
    const device bfloat*               pool_bf_all,
    const device uint*                 topk_all,
    const device uint64_t*             tree_mask_u64,
    device float*                      part_o,
    device float*                      part_m,
    device float*                      part_l,
    constant V41VerifyV3ShortSkParams& prm,
    threadgroup P2VerifyV3sBf16SkTgMem& tg,
    uint3 tgid,
    uint  sg,
    uint  lane)
{
    const uint sk_id = tgid.x;
    const uint qr    = tgid.y;
    const uint hg    = tgid.z & 3u;
    const uint sd    = tgid.z >> 2;
    if (qr >= prm.total_q || sk_id >= prm.SK || sd >= 2u) return;

    const int W = int(prm.win_size);
    const int K = int(prm.topk_k);
    const int SLOTS = W + ((prm.ratio == 0u || K == 0) ? 0 : K);
    const int n_tiles = (SLOTS + 63) >> 6;
    const int win_tiles = (W + 63) >> 6;
    const uint eff_sk = min(prm.SK, uint(max(n_tiles, 1)));

    const uint tid = sg * 32u + lane;
    const int j4 = int(sg);
    const int head0 = int(hg) * 16;
    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    if (sk_id >= eff_sk) {
        if (sd == 0u && j4 == 0 && (lane & 9u) == 0u) {
            const ulong moff0 = (ulong(qr) * ulong(prm.SK) + ulong(sk_id)) * 64ul + ulong(head0 + int(fm));
            part_m[moff0] = -INFINITY;
            part_l[moff0] = 0.0f;
            part_m[moff0 + 8ul] = -INFINITY;
            part_l[moff0 + 8ul] = 0.0f;
        }
        return;
    }
    const int t_begin = (n_tiles * int(sk_id)) / int(eff_sk);
    const int t_end   = (n_tiles * int(sk_id + 1u)) / int(eff_sk);
    if (t_begin >= t_end) {
        if (sd == 0u && j4 == 0 && (lane & 9u) == 0u) {
            const ulong moff0 = (ulong(qr) * ulong(prm.SK) + ulong(sk_id)) * 64ul + ulong(head0 + int(fm));
            part_m[moff0] = -INFINITY;
            part_l[moff0] = 0.0f;
            part_m[moff0 + 8ul] = -INFINITY;
            part_l[moff0 + 8ul] = 0.0f;
        }
        return;
    }

    if (tid == 0u) {
        uint b = 0u, qi = 0u, seq_off = 0u, R_b = 0u;
        p2_resolve_verify_qr(qr, prm.B, prm.R_uniform, prm.seq_offsets_ptr, prm.seq_lens_ptr, b, qi, seq_off, R_b);
        const uint slot_id = (prm.active_slots_ptr != nullptr && b < prm.B) ? uint(prm.active_slots_ptr[b]) : b;
        const bool valid_slot = (b < prm.B) && (slot_id < kMaxBatch) && (prm.is_tree == 0u || qi < kVerifyMaxTreeNodes);
        const uint start_pos = (valid_slot && prm.slot_pos_ptr != nullptr)
            ? uint(max(0, prm.slot_pos_ptr[slot_id] + 1))
            : prm.start_pos_uniform;
        const uint win_prior = (prm.slot_pos_ptr != nullptr) ? min(start_pos, uint(W)) : min(prm.prior_rows_uniform, uint(W));
        const uint64_t tmask = (prm.is_tree != 0u)
            ? (valid_slot ? tree_mask_u64[qr] : 0ULL)
            : ((qi >= 63u) ? ~uint64_t(0) : ((uint64_t(1) << ((qi + 1u) & 63u)) - 1ULL));
        const uint pc_sw = (prm.is_tree != 0u) ? uint(popcount(tmask)) : (qi + 1u);
        const uint depth_r = p2_v3s_sk_compute_depth_r(prm.is_tree, qi, qr, tmask, prm.tree_depth_ptr);
        const uint prior_start = (win_prior + depth_r >= uint(W)) ? (win_prior + depth_r - uint(W - 1)) : 0u;
        const uint n_prior_vis = (win_prior > prior_start) ? (win_prior - prior_start) : 0u;
        const uint n_anc_avail = (prm.is_tree != 0u) ? pc_sw : (depth_r + 1u);
        const uint n_new_vis = min(n_anc_avail, uint(W) - n_prior_vis);
        const ulong pool_row_base = (prm.union_base_ptr != nullptr && valid_slot)
            ? ulong(prm.union_base_ptr[b])
            : (ulong(b) * ulong(prm.max_u));

        tg.tg_ptrs[0] = reinterpret_cast<uint64_t>(win_bf_all  + ulong(b) * ulong(prm.win_stride) * 512ul);
        tg.tg_ptrs[1] = reinterpret_cast<uint64_t>(pool_bf_all + pool_row_base * 512ul);
        tg.tg_ptrs[2] = reinterpret_cast<uint64_t>(topk_all    + ulong(qr) * ulong(K));
        tg.tg_ptrs[3] = reinterpret_cast<uint64_t>(part_o      + (ulong(qr) * ulong(prm.SK) + ulong(sk_id)) * 64ul * 512ul);
        tg.tg_ptrs[4] = tmask;
        tg.tg_ptrs[5] = 0ULL;
        tg.tg_u[0] = prior_start;
        tg.tg_u[1] = n_prior_vis;
        tg.tg_u[2] = n_new_vis;
        tg.tg_u[3] = win_prior;
        tg.tg_u[4] = qi;
        tg.tg_u[5] = depth_r;
        const uint vis_lim = (prm.ratio == 0u)
            ? 0u
            : ((prm.slot_pos_ptr != nullptr)
                ? ((start_pos + R_b) / prm.ratio)
                : prm.num_pooled_uniform);
        const uint pool_lim_base = (prm.slot_pos_ptr != nullptr)
            ? prm.max_u
            : ((prm.union_cnt_ptr != nullptr && valid_slot)
                ? min(prm.max_u, prm.union_cnt_ptr[b])
                : min(prm.max_u, vis_lim));
        const uint pool_rem = (prm.pool_bf_cap_rows > 0u)
            ? ((pool_row_base < ulong(prm.pool_bf_cap_rows))
                ? uint(ulong(prm.pool_bf_cap_rows) - pool_row_base)
                : 0u)
            : prm.max_u;
        const uint pool_lim = min(pool_lim_base, pool_rem);
        tg.tg_u[6] = valid_slot ? 1u : 0u;
        tg.tg_u[7] = pool_lim;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }

    float m_run0 = -INFINITY, m_run1 = -INFINITY;
    float l_run0 = 0.0f, l_run1 = 0.0f;
    const uint d_j4_base = sd * 256u + uint(j4) * 64u;
    const float qk_scale = prm.scale;
    const ulong q_head_idx = ulong(qr) * 64ul + ulong(head0 + int(fm));
    const device bfloat*  q_row_bf  = reinterpret_cast<const device bfloat*>(q_raw) + q_head_idx * 512ul + ulong(fn);
    const device uint8_t* q_row_mx8 = q_raw + q_head_idx * 528ul;

    for (int t = t_begin; t < t_end; ++t) {
        const int tile_slots = min(64, SLOTS - t * 64);
        const bool is_win_tile = (t < win_tiles);
        if (tid < 64u) {
            const int slot = t * 64 + int(tid);
            int row = -1;
            if (tg.tg_u[6] != 0u) {
                if (is_win_tile && slot < W) {
                    const uint n_prior_vis = tg.tg_u[1];
                    const uint n_new_vis   = tg.tg_u[2];
                    if (uint(slot) < n_prior_vis) {
                        row = int(tg.tg_u[0] + uint(slot));
                    } else if (uint(slot) < n_prior_vis + n_new_vis) {
                        const uint k_anc = uint(slot) - n_prior_vis;
                        if (prm.is_tree == 0u) {
                            row = int(tg.tg_u[3] + k_anc);
                        } else {
                            uint64_t m = tg.tg_ptrs[4];
                            for (uint s = 0u; s < k_anc; ++s) m &= (m - 1ULL);
                            if (m != 0ULL) row = int(tg.tg_u[3] + uint(ctz(m)));
                        }
                    }
                } else if (!is_win_tile && slot < SLOTS) {
                    const device uint* tk_qr = reinterpret_cast<const device uint*>(tg.tg_ptrs[2]);
                    const uint idx = tk_qr[uint(slot - W)];
                    row = (idx < tg.tg_u[7]) ? int(idx) : -1;
                }
            }
            tg.sel[tid] = row;
            if (lane == 0u) tg.live[sg] = simd_any(row >= 0) ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tg.live[0] | tg.live[1]) == 0) {
            if (t + 1 < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 8; ++e) sc[e] = 0.0f;

        const device bfloat* kv_base = reinterpret_cast<const device bfloat*>(tg.tg_ptrs[is_win_tile ? 0 : 1]);
        if (j4 * 16 < tile_slots) {
            const int k0 = j4 * 16 + int(fm);
            const ulong kr0 = ulong(max(tg.sel[k0], 0)) * 512ul;
            const ulong kr1 = ulong(max(tg.sel[k0 + 8], 0)) * 512ul;
            _Pragma("clang loop unroll(disable)")
            for (short kk = 0; kk < 512; kk += 32) {
                float q_sc0 = 1.0f, q_sc1 = 1.0f;
                if (Q_MXFP8) {
                    const uint g_idx = uint(kk >> 5);
                    q_sc0 = as_type<float>(uint(q_row_mx8[512u + g_idx]) << 23);
                    q_sc1 = as_type<float>(uint(q_row_mx8[8u * 528u + 512u + g_idx]) << 23);
                }
                _Pragma("clang loop unroll(full)")
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    if (Q_MXFP8) {
                        const uchar4 b0 = *reinterpret_cast<const device uchar4*>(q_row_mx8 + ulong(fn + kd));
                        const uchar4 b1 = *reinterpret_cast<const device uchar4*>(q_row_mx8 + 8ul * 528ul + ulong(fn + kd));
                        qa[kh * 8 + 0] = bfloat(as_type<float>(kP2E4M3LutU32[b0.x]) * q_sc0);
                        qa[kh * 8 + 1] = bfloat(as_type<float>(kP2E4M3LutU32[b0.y]) * q_sc0);
                        qa[kh * 8 + 2] = bfloat(as_type<float>(kP2E4M3LutU32[b0.z]) * q_sc0);
                        qa[kh * 8 + 3] = bfloat(as_type<float>(kP2E4M3LutU32[b0.w]) * q_sc0);
                        qa[kh * 8 + 4] = bfloat(as_type<float>(kP2E4M3LutU32[b1.x]) * q_sc1);
                        qa[kh * 8 + 5] = bfloat(as_type<float>(kP2E4M3LutU32[b1.y]) * q_sc1);
                        qa[kh * 8 + 6] = bfloat(as_type<float>(kP2E4M3LutU32[b1.z]) * q_sc1);
                        qa[kh * 8 + 7] = bfloat(as_type<float>(kP2E4M3LutU32[b1.w]) * q_sc1);
                    } else {
                        const vec<bfloat, 4> q0 = *reinterpret_cast<const device vec<bfloat, 4>*>(q_row_bf + kd);
                        const vec<bfloat, 4> q1 = *reinterpret_cast<const device vec<bfloat, 4>*>(q_row_bf + 8 * 512 + kd);
                        qa[kh * 8 + 0] = q0.x; qa[kh * 8 + 1] = q0.y; qa[kh * 8 + 2] = q0.z; qa[kh * 8 + 3] = q0.w;
                        qa[kh * 8 + 4] = q1.x; qa[kh * 8 + 5] = q1.y; qa[kh * 8 + 6] = q1.z; qa[kh * 8 + 7] = q1.w;
                    }
                    const vec<bfloat, 4> kv0 = *reinterpret_cast<const device vec<bfloat, 4>*>(kv_base + kr0 + ulong(fn + kd));
                    const vec<bfloat, 4> kv1 = *reinterpret_cast<const device vec<bfloat, 4>*>(kv_base + kr1 + ulong(fn + kd));
                    kb[kh * 8 + 0] = kv0.x; kb[kh * 8 + 1] = kv0.y; kb[kh * 8 + 2] = kv0.z; kb[kh * 8 + 3] = kv0.w;
                    kb[kh * 8 + 4] = kv1.x; kb[kh * 8 + 5] = kv1.y; kb[kh * 8 + 6] = kv1.z; kb[kh * 8 + 7] = kv1.w;
                }
                qk_op.run(qa, kb, sc);
            }
        }

        uint ok_mask = 0u;
        for (short j = 0; j < 4; ++j) {
            const int col = j4 * 16 + int(fn) + int(j);
            if (col < tile_slots && tg.sel[col] >= 0) ok_mask |= (1u << uint(j));
        }
        float pmx0 = -INFINITY, pmx1 = -INFINITY;
        for (short j = 0; j < 4; ++j) {
            if ((ok_mask & (1u << uint(j))) != 0u) {
                pmx0 = max(pmx0, float(sc[j]));
                pmx1 = max(pmx1, float(sc[4 + j]));
            }
        }
        pmx0 = max(pmx0, simd_shuffle_xor(pmx0, ushort(1))); pmx0 = max(pmx0, simd_shuffle_xor(pmx0, ushort(8)));
        pmx1 = max(pmx1, simd_shuffle_xor(pmx1, ushort(1))); pmx1 = max(pmx1, simd_shuffle_xor(pmx1, ushort(8)));
        if ((lane & 9u) == 0u) { tg.red_max[j4][fm] = pmx0; tg.red_max[j4][fm + 8] = pmx1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float mt0 = max(max(tg.red_max[0][fm], tg.red_max[1][fm]), max(tg.red_max[2][fm], tg.red_max[3][fm]));
        const float mt1 = max(max(tg.red_max[0][fm + 8], tg.red_max[1][fm + 8]), max(tg.red_max[2][fm + 8], tg.red_max[3][fm + 8]));
        const float mn0 = max(m_run0, mt0 * qk_scale);
        const float mn1 = max(m_run1, mt1 * qk_scale);
        const float f0 = (m_run0 == -INFINITY) ? 0.0f : exp(m_run0 - mn0);
        const float f1 = (m_run1 == -INFINITY) ? 0.0f : exp(m_run1 - mn1);
        m_run0 = mn0; m_run1 = mn1;

        float rs0 = 0.0f, rs1 = 0.0f;
        vec<bfloat, 8> h(bfloat(0.0f));
        for (short j = 0; j < 4; ++j) {
            const bool v = ((ok_mask & (1u << uint(j))) != 0u);
            const float e0 = v ? exp(float(sc[j]) * qk_scale - mn0) : 0.0f;
            const float e1 = v ? exp(float(sc[4 + j]) * qk_scale - mn1) : 0.0f;
            h[j] = bfloat(e0); h[4 + j] = bfloat(e1);
            rs0 += e0; rs1 += e1;
        }
        *reinterpret_cast<threadgroup vec<bfloat, 8>*>(&tg.p_hi[j4][lane * 8u]) = h;
        rs0 += simd_shuffle_xor(rs0, ushort(1)); rs0 += simd_shuffle_xor(rs0, ushort(8));
        rs1 += simd_shuffle_xor(rs1, ushort(1)); rs1 += simd_shuffle_xor(rs1, ushort(8));
        if ((lane & 9u) == 0u) { tg.red_sum[j4][fm] = rs0; tg.red_sum[j4][fm + 8] = rs1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!simd_all(f0 == 1.0f && f1 == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = ((e & 4) == 0) ? f0 : f1;
                o0[e] *= f; o1[e] *= f;
            }
        }
        l_run0 = l_run0 * f0 + (((tg.red_sum[0][fm] + tg.red_sum[1][fm]) + tg.red_sum[2][fm]) + tg.red_sum[3][fm]);
        l_run1 = l_run1 * f1 + (((tg.red_sum[0][fm + 8] + tg.red_sum[1][fm + 8]) + tg.red_sum[2][fm + 8]) + tg.red_sum[3][fm + 8]);

        const int n_ks = (tile_slots + 15) >> 4;
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        _Pragma("clang loop unroll(disable)")
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<bfloat, 8> hp = *reinterpret_cast<const threadgroup vec<bfloat, 8>*>(&tg.p_hi[ks][lane * 8u]);
            for (short e = 0; e < 8; ++e) pa[e] = hp[e];
            const int k0 = int(ks) * 16 + int(fm);
            const device bfloat* v0 = kv_base + ulong(max(tg.sel[k0], 0)) * 512ul + ulong(d_j4_base + uint(fn));
            const device bfloat* v1 = kv_base + ulong(max(tg.sel[k0 + 8], 0)) * 512ul + ulong(d_j4_base + uint(fn));
            _Pragma("clang loop unroll(full)")
            for (short np = 0; np < 2; ++np) {
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const vec<bfloat, 4> a0 = *reinterpret_cast<const device vec<bfloat, 4>*>(v0 + np * 32 + tn * 16);
                    const vec<bfloat, 4> a1 = *reinterpret_cast<const device vec<bfloat, 4>*>(v1 + np * 32 + tn * 16);
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                }
                if (np == 0) pv_op.run(pa, pb, o0); else pv_op.run(pa, pb, o1);
            }
        }
        if (t + 1 < t_end) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sd == 0u && j4 == 0 && (lane & 9u) == 0u) {
        const ulong moff0 = (ulong(qr) * ulong(prm.SK) + ulong(sk_id)) * 64ul + ulong(head0 + int(fm));
        part_m[moff0] = m_run0;
        part_l[moff0] = l_run0;
        part_m[moff0 + 8ul] = m_run1;
        part_l[moff0 + 8ul] = l_run1;
    }
    device float* po_base = reinterpret_cast<device float*>(tg.tg_ptrs[3]);
    device float* dst0 = po_base + ulong(head0 + int(fm)) * 512ul + ulong(d_j4_base + uint(fn));
    device float* dst1 = po_base + ulong(head0 + int(fm) + 8) * 512ul + ulong(d_j4_base + uint(fn));
    for (short tn = 0; tn < 2; ++tn) {
        for (short j = 0; j < 4; ++j) {
            const short e0 = tn * 8 + j;
            const short e1 = tn * 8 + 4 + j;
            dst0[0  + tn * 16 + j] = o0[e0];
            dst0[32 + tn * 16 + j] = o1[e0];
            dst1[0  + tn * 16 + j] = o0[e1];
            dst1[32 + tn * 16 + j] = o1[e1];
        }
    }
}

kernel void rt2_v3s_bf16_sk_sd2(
    const device uint8_t*              q             [[buffer(0)]],
    const device bfloat*               win_bf_all    [[buffer(1)]],
    const device bfloat*               pool_bf_all   [[buffer(2)]],
    const device uint*                 topk_all      [[buffer(3)]],
    const device uint64_t*             tree_mask_u64 [[buffer(4)]],
    device float*                      part_o        [[buffer(5)]],
    device float*                      part_m        [[buffer(6)]],
    device float*                      part_l        [[buffer(7)]],
    constant V41VerifyV3ShortSkParams& prm           [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyV3sBf16SkTgMem tg;
    rt2_v3s_bf16_sk_sd2_impl<false>(
        q, win_bf_all, pool_bf_all, topk_all, tree_mask_u64,
        part_o, part_m, part_l, prm, tg, tgid, sg, lane);
}

kernel void rt2_v3s_bf16_sk_sd2_qmxfp8(
    const device uint8_t*              q             [[buffer(0)]],
    const device bfloat*               win_bf_all    [[buffer(1)]],
    const device bfloat*               pool_bf_all   [[buffer(2)]],
    const device uint*                 topk_all      [[buffer(3)]],
    const device uint64_t*             tree_mask_u64 [[buffer(4)]],
    device float*                      part_o        [[buffer(5)]],
    device float*                      part_m        [[buffer(6)]],
    device float*                      part_l        [[buffer(7)]],
    constant V41VerifyV3ShortSkParams& prm           [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyV3sBf16SkTgMem tg;
    rt2_v3s_bf16_sk_sd2_impl<true>(
        q, win_bf_all, pool_bf_all, topk_all, tree_mask_u64,
        part_o, part_m, part_l, prm, tg, tgid, sg, lane);
}

// Grid: (64, total_q, 1), tpg = (256, 1, 1) [8 SGs x 2 groups of 32 = 512 dims], 0 B TGMem!
kernel void rt2_v3s_splitk_merge_epi(
    const device float*                part_o        [[buffer(0)]],
    const device float*                part_m        [[buffer(1)]],
    const device float*                part_l        [[buffer(2)]],
    const device float*                sinks         [[buffer(3)]],
    const device V41InlineRopeParams*  inline_rope   [[buffer(4)]],
    const device uint64_t*             tree_mask_u64 [[buffer(5)]],
    device bfloat*                     out_bf        [[buffer(6)]],
    constant V41VerifyV3ShortSkParams& prm           [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], // (h, qr)
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint qr = tgid.y;
    if (qr >= prm.total_q || h >= kNumHeads) return;

    const int W = int(prm.win_size);
    const int K = int(prm.topk_k);
    const int SLOTS = W + ((prm.ratio == 0u || K == 0) ? 0 : K);
    const int n_tiles = (SLOTS + 63) >> 6;
    const uint eff_sk = min(prm.SK, uint(max(n_tiles, 1)));

    const ulong base_m = ulong(qr) * ulong(prm.SK) * 64ul + ulong(h);

    const float sk_v = sinks[h];
    bool saw_nan = isnan(sk_v);
    float m_max = sk_v;
    for (uint s = 0u; s < eff_sk; ++s) {
        const ulong moff = base_m + ulong(s) * 64ul;
        const float ms = part_m[moff];
        const float ls = part_l[moff];
        if (isnan(ms) || isnan(ls)) saw_nan = true;
        else m_max = max(m_max, ms);
    }

    float l_tot = saw_nan
        ? NAN
        : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == m_max) ? 1.0f : exp(sk_v - m_max)));
    if (!saw_nan) {
        for (uint s = 0u; s < eff_sk; ++s) {
            const ulong moff = base_m + ulong(s) * 64ul;
            const float ms = part_m[moff];
            const float ls = part_l[moff];
            if (ls > 0.0f && ms > -INFINITY) {
                const float w = (ms == m_max) ? 1.0f : exp(ms - m_max);
                l_tot += ls * w;
            }
        }
    }
    const float inv_l = saw_nan ? NAN : ((l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f);

    uint b = 0u, qi = 0u, seq_off = 0u, R_b = 0u;
    p2_resolve_verify_qr(qr, prm.B, prm.R_uniform, prm.seq_offsets_ptr, prm.seq_lens_ptr, b, qi, seq_off, R_b);
    const uint slot_id = (prm.active_slots_ptr != nullptr && b < prm.B) ? uint(prm.active_slots_ptr[b]) : b;
    const uint start_pos = (b < prm.B && slot_id < kMaxBatch && prm.slot_pos_ptr != nullptr)
        ? uint(max(0, prm.slot_pos_ptr[slot_id] + 1))
        : prm.start_pos_uniform;
    const uint64_t tmask = (prm.is_tree != 0u) ? tree_mask_u64[qr] : 0ULL;
    const uint depth_r = p2_v3s_sk_compute_depth_r(prm.is_tree, qi, qr, tmask, prm.tree_depth_ptr);
    const uint pos = start_pos + depth_r;
    const device float* inv_f = (prm.use_10k_rope != 0u) ? inline_rope->inv_freq_10k : inline_rope->inv_freq_comp;
    device bfloat* dst = out_bf + (ulong(qr) * 64ul + ulong(h)) * 512ul;

    for (uint gl = 0u; gl < 2u; ++gl) {
        const uint d = (sg * 2u + gl) * 32u + lane;
        float acc = 0.0f;
        if (!saw_nan) {
            for (uint s = 0u; s < eff_sk; ++s) {
                const ulong moff = base_m + ulong(s) * 64ul;
                const float ms = part_m[moff];
                const float ls = part_l[moff];
                if (ls > 0.0f && ms > -INFINITY) {
                    const float w = (ms == m_max) ? 1.0f : exp(ms - m_max);
                    acc = fma(part_o[moff * 512ul + ulong(d)], w, acc);
                }
            }
        }
        float v = saw_nan ? NAN : float(bfloat(acc * inv_l));
        if (prm.fuse_epi != 0u) {
            if (!saw_nan && d >= 448u) {
                const uint pair = (d - 448u) >> 1;
                float cs = 1.0f;
                const float sn = -sincos(float(pos) * inv_f[pair], cs);
                const float partner = simd_shuffle_xor(v, ushort(1));
                {
                    #pragma clang fp contract(off)
                    v = ((lane & 1u) == 0u)
                        ? float(bfloat(v * cs - partner * sn))
                        : float(bfloat(partner * sn + v * cs));
                }
            }
            const float sc_aq = v41_act_scale_f32(clamp(simd_max(fabs(v)), 1e-4f, 3.38953139e38f));
            v = saw_nan ? NAN : v41_round_e4m3_act_quant(v, sc_aq);
        }
        dst[d] = bfloat(v);
    }
}

// === UP2-P6 / UP3-P7a APPENDED HELPERS & KERNELS (L3-Right) ===

struct P2NaxVariantBTg {
    bfloat   kv[16][256]; // 8,192 B
    bfloat   p_bf[16][16];//   512 B
    uint64_t row_ptr[16]; //   128 B
    uint64_t tg_ptrs[3];  //    24 B
    uint32_t tg_u[4];     //    16 B
    uint8_t  valid[16];   //    16 B
};

struct Mode1OptionDTg {
    union {
        bfloat k_stg[64][64];     // 8,192 B
        bfloat v_stg[4][16][32];  // 4,096 B
    } kv;                         // 8,192 B
    union {
        float  s_acc[4][16][16];  // 4,096 B
        bfloat p_bf[4][16][16];   // 2,048 B
    } sp;                         // 4,096 B
    float    red[4][2][16];       //   512 B
    uint64_t row_ptr[16];         //   128 B (per-quarter hoisted tagged row ptrs -> 0 resolve_key regs in inner loop!)
    uint64_t anc_mask;            //     8 B
    uint32_t cfg[12];             //    48 B (b, seq_off, R_b, r_loc, slot_id, start_pos, prior_rows, win_total, depth_r, prior_start, vis_lim, n_keys)
    uint32_t meta[4];             //    16 B
};

struct Mode1OptionCTg {
    bfloat   kv_stg[16][256];     // 8,192 B
    union {
        float  s_acc[4][16][16];  // 4,096 B
        bfloat p_bf[4][16][16];   // 2,048 B
    } sp;                         // 4,096 B
    float    red[2][16];          //   128 B
    uint64_t row_ptr[16];         //   128 B
    uint64_t anc_mask;            //     8 B
    uint32_t cfg[12];             //    48 B
    uint32_t meta[2];             //     8 B
};

static inline void p2_decode_tagged_4_bf(uint64_t tagged, uint d_abs, thread vec<bfloat, 4>& out4) {
    const uint kind = uint(tagged & 3ULL);
    if (kind == 1u) {
        device const uint8_t *pp = reinterpret_cast<device const uint8_t *>(tagged & ~3ULL);
        const ushort nib4 = *reinterpret_cast<device const ushort *>(pp + (d_abs >> 1));
        out4 = p2_fp4x4_scaled_e4m3_bf(nib4, pp[256u + (d_abs >> 4)]);
    } else if (kind == 2u) {
        device const uint8_t *wp = reinterpret_cast<device const uint8_t *>(tagged & ~3ULL);
        const float sc = ue8m0_to_f32(wp[512u + (d_abs >> 5)]);
        const uchar4 v = *reinterpret_cast<device const uchar4 *>(wp + d_abs);
        out4 = vec<bfloat, 4>(p2_fp8x4_scaled_f32(v, sc));
    } else {
        out4 = vec<bfloat, 4>(bfloat(0.0f));
    }
}

static inline uint64_t p2_mode1_resolve_key(
    constant V41Mode1AttnArgs &a,
    uint32_t b, uint32_t r_loc, uint32_t seq_off, uint32_t R_b,
    uint32_t slot_id, uint32_t start_pos, uint32_t prior_rows, uint32_t win_total,
    uint32_t k_idx, uint32_t vis_lim)
{
    const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
    if (slot_id >= eff_mb) return 0ULL;
    if (k_idx < win_total) {
        if (k_idx < prior_rows) {
            const uint32_t ring_idx = (start_pos - prior_rows + k_idx) & (kWinSize - 1u);
            device const uint8_t *wp = a.win_ring
                + ((size_t)a.layer_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes
                + (size_t)ring_idx * (size_t)kWinRowBytes;
            return reinterpret_cast<uint64_t>(wp) | 2ULL;
        }
        const uint32_t m_idx = seq_off + (k_idx - prior_rows);
        device const uint8_t *wp = ((a.flags & 1u) != 0u)
            ? (a.win_new + ((size_t)m_idx * (size_t)a.num_layers + (size_t)a.layer_idx) * (size_t)kWinRowBytes)
            : (a.win_new + (size_t)m_idx * (size_t)kWinRowBytes);
        return reinterpret_cast<uint64_t>(wp) | 2ULL;
    }
    if (a.ratio == 0u || a.topk_idx == nullptr || a.kv_src_idx >= kNumKvSrcLayers || a.slab_shift >= 32u) return 0ULL;
    const uint32_t tk_pos = k_idx - win_total;
    if (tk_pos >= kIdxTopK) return 0ULL;
    const int32_t raw_idx = a.topk_idx[(size_t)(seq_off + r_loc) * (size_t)kIdxTopK + tk_pos];
    if (raw_idx < 0 || uint32_t(raw_idx) >= vis_lim) return 0ULL;
    const uint32_t committed_pooled = start_pos / a.ratio;
    if (a.comp_new_stage != nullptr && uint32_t(raw_idx) >= committed_pooled) {
        const uint32_t abs_p = (a.ratio == 2u) ? (uint32_t(raw_idx) * 2u + 1u) : uint32_t(raw_idx);
        uint32_t r_cand = R_b;
        if (a.tree_anc_mask != nullptr && a.tree_depth != nullptr) {
            const uint64_t anc = a.tree_anc_mask[seq_off + r_loc];
            const uint32_t r_lim = min(R_b, kVerifyMaxTreeNodes);
            for (uint32_t cand = 0u; cand < r_lim; ++cand) {
                if (cand < 64u && ((anc >> (cand & 63u)) & 1ULL) != 0ULL && (start_pos + uint32_t(a.tree_depth[seq_off + cand])) == abs_p) {
                    r_cand = cand;
                    break;
                }
            }
        } else {
            r_cand = (abs_p >= start_pos) ? (abs_p - start_pos) : R_b;
        }
        if (r_cand < R_b) {
            device const uint8_t *cp = a.comp_new_stage + (size_t)(seq_off + r_cand) * (size_t)kCompRowBytes;
            return reinterpret_cast<uint64_t>(cp) | 1ULL;
        }
        return 0ULL;
    }
    const uint32_t lpage = uint32_t(raw_idx) >> 7;
    if (lpage >= kMaxPagesPerSeq) return 0ULL;
    const int32_t phys = a.page_table[((size_t)a.kv_src_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kMaxPagesPerSeq + lpage];
    if (phys < 0 || uint32_t(phys) >= a.n_pages_cap) return 0ULL;
    const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
    const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
    if (slab_id >= 16u || a.kv_slabs[slab_id] == nullptr) return 0ULL;
    device const uint8_t *pp = a.kv_slabs[slab_id]
                             + ((size_t)in_slab * (size_t)kPageRows + (uint32_t(raw_idx) & (kPageRows - 1u))) * (size_t)kCompRowBytes;
    (void)b;
    return reinterpret_cast<uint64_t>(pp) | 1ULL;
}

static inline void p2_mode1_get_inv_rope_cs(
    constant V41Mode1AttnArgs &a,
    uint32_t abs_pos,
    uint pair_idx,
    thread float &cs_out,
    thread float &sn_inv_out)
{
    device const V41InlineRopeParams *rp =
        reinterpret_cast<device const V41InlineRopeParams *>(a.inline_rope_ptr);
    device const float *inv_f = (a.use_10k_rope != 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
    float cs = 1.0f;
    const float sn = sincos(float(abs_pos) * inv_f[pair_idx], cs);
    cs_out = cs;
    sn_inv_out = -sn;
}

kernel void v41_p2_b1_short_t2_scalar(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint sk_id = tgid.x, b = tgid.y, h = tgid.z;
    if (b != 0u || b >= a.B || h >= kNumHeads || a.SK == 0u || a.SK > 128u) return;

    const uint32_t eff_mb     = p2_eff_max_batch(a.max_batch);
    const uint32_t sk_n       = a.SK;
    const uint32_t slot_id    = get_slot_id(a.active_slots, b);
    if (slot_id >= eff_mb) return;
    const int32_t  pos        = a.slot_pos[slot_id];
    const uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
    const uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    const uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
    const uint32_t pool_len   = min(avail_comp, kIdxTopK);
    const uint32_t total_k    = win_len + pool_len;

    const uint32_t k_per_sk = (total_k + sk_n - 1u) / sk_n;
    const uint32_t k_begin  = min(sk_id * k_per_sk, total_k);
    const uint32_t k_end    = min(k_begin + k_per_sk, total_k);

    const uint d0 = lane * 16u;
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
    const float4 q0 = float4(q4[0]), q1 = float4(q4[1]), q2 = float4(q4[2]), q3 = float4(q4[3]);

    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    device const uint8_t *win_slot = a.win_ring
        + ((size_t)a.layer_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
    device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
        : nullptr;
    device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    // Named-scalar pk0..pk3 window loop (T=2 keys/iter across 4 SGs -> 0 allocas!)
    const uint32_t w_end = min(k_end, win_len);
    for (uint32_t kb = k_begin + sg_id * 2u; kb < w_end; kb += 8u) {
        const uint32_t w0 = (win_start + kb) & (kWinSize - 1u);
        device const uint8_t *wp0 = win_slot + (size_t)w0 * (size_t)kWinRowBytes;
        const uchar sc0 = wp0[512u + (d0 >> 5)];
        const uint4 p0 = *reinterpret_cast<device const uint4 *>(wp0 + d0);
        const uint pk0 = p0.x, pk1 = p0.y, pk2 = p0.z, pk3 = p0.w;
        const float4 ka0 = e4m3_x4_scale_bf(pk0, sc0);
        const float4 ka1 = e4m3_x4_scale_bf(pk1, sc0);
        const float4 ka2 = e4m3_x4_scale_bf(pk2, sc0);
        const float4 ka3 = e4m3_x4_scale_bf(pk3, sc0);

        const float score0 = simd_sum((dot(q0, ka0) + dot(q1, ka1)) + (dot(q2, ka2) + dot(q3, ka3))) * kScaleQ;
        const float m0 = (isnan(m_run) || isnan(score0)) ? NAN : max(m_run, score0);
        const float al0 = isnan(m0) ? NAN : ((m_run == -INFINITY) ? 0.0f : ((score0 <= m_run) ? 1.0f : softmax_exp(m_run - score0)));
        const float pf0 = isnan(m0) ? NAN : ((m_run == -INFINITY) ? ((score0 > -INFINITY) ? 1.0f : 0.0f) : ((score0 <= m_run) ? softmax_exp(score0 - m_run) : 1.0f));
        if (al0 != 1.0f) { o0 *= al0; o1 *= al0; o2 *= al0; o3 *= al0; }
        o0 = fma(ka0, float4(pf0), o0); o1 = fma(ka1, float4(pf0), o1);
        o2 = fma(ka2, float4(pf0), o2); o3 = fma(ka3, float4(pf0), o3);
        l_run = l_run * al0 + pf0;
        m_run = m0;

        if (kb + 1u < w_end) {
            const uint32_t w1 = (win_start + kb + 1u) & (kWinSize - 1u);
            device const uint8_t *wp1 = win_slot + (size_t)w1 * (size_t)kWinRowBytes;
            const uchar sc1 = wp1[512u + (d0 >> 5)];
            const uint4 p1 = *reinterpret_cast<device const uint4 *>(wp1 + d0);
            const uint qk0 = p1.x, qk1 = p1.y, qk2 = p1.z, qk3 = p1.w;
            const float4 kb0 = e4m3_x4_scale_bf(qk0, sc1);
            const float4 kb1 = e4m3_x4_scale_bf(qk1, sc1);
            const float4 kb2 = e4m3_x4_scale_bf(qk2, sc1);
            const float4 kb3 = e4m3_x4_scale_bf(qk3, sc1);

            const float score1 = simd_sum((dot(q0, kb0) + dot(q1, kb1)) + (dot(q2, kb2) + dot(q3, kb3))) * kScaleQ;
            const float m1 = (isnan(m_run) || isnan(score1)) ? NAN : max(m_run, score1);
            const float al1 = isnan(m1) ? NAN : ((m_run == -INFINITY) ? 0.0f : ((score1 <= m_run) ? 1.0f : softmax_exp(m_run - score1)));
            const float pf1 = isnan(m1) ? NAN : ((m_run == -INFINITY) ? ((score1 > -INFINITY) ? 1.0f : 0.0f) : ((score1 <= m_run) ? softmax_exp(score1 - m_run) : 1.0f));
            if (al1 != 1.0f) { o0 *= al1; o1 *= al1; o2 *= al1; o3 *= al1; }
            o0 = fma(kb0, float4(pf1), o0); o1 = fma(kb1, float4(pf1), o1);
            o2 = fma(kb2, float4(pf1), o2); o3 = fma(kb3, float4(pf1), o3);
            l_run = l_run * al1 + pf1;
            m_run = m1;
        }
    }

    // Pooled FP4 loop (exact E4M3FN-scaled 288 B pooled KV rows, named scalars)
    if (pt_slot != nullptr && tk_slot != nullptr && k_end > win_len) {
        const uint32_t p_beg = (k_begin > win_len) ? (k_begin - win_len) : 0u;
        const uint32_t p_end = k_end - win_len;
        for (uint32_t pk = p_beg + sg_id; pk < p_end; pk += 4u) {
            const int32_t cr = tk_slot[pk];
            if (cr < 0 || uint32_t(cr) >= avail_comp || (uint32_t(cr) >> 7) >= kMaxPagesPerSeq) continue;
            const int32_t phys = pt_slot[uint32_t(cr) >> 7];
            if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
            device const uint8_t *pp = resolve_kv_pool_row(a, phys * int32_t(kPageRows) + (cr & int32_t(kPageRows - 1u)));
            if (pp == nullptr) continue;
            const uchar sc_u8 = pp[256u + lane];
            const uint2 p = *reinterpret_cast<device const uint2 *>(pp + lane * 8u);
            const ushort n0 = ushort(p.x & 0xFFFFu), n1 = ushort(p.x >> 16);
            const ushort n2 = ushort(p.y & 0xFFFFu), n3 = ushort(p.y >> 16);
            const float4 k0 = float4(p2_fp4x4_scaled_e4m3_bf(n0, sc_u8));
            const float4 k1 = float4(p2_fp4x4_scaled_e4m3_bf(n1, sc_u8));
            const float4 k2 = float4(p2_fp4x4_scaled_e4m3_bf(n2, sc_u8));
            const float4 k3 = float4(p2_fp4x4_scaled_e4m3_bf(n3, sc_u8));
            const float score = simd_sum((dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3))) * kScaleQ;
            const float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
            const float al = isnan(m_new) ? NAN : ((m_run == -INFINITY) ? 0.0f : ((score <= m_run) ? 1.0f : softmax_exp(m_run - score)));
            const float pf = isnan(m_new) ? NAN : ((m_run == -INFINITY) ? ((score > -INFINITY) ? 1.0f : 0.0f) : ((score <= m_run) ? softmax_exp(score - m_run) : 1.0f));
            if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
            o0 = fma(k0, float4(pf), o0); o1 = fma(k1, float4(pf), o1);
            o2 = fma(k2, float4(pf), o2); o3 = fma(k3, float4(pf), o3);
            l_run = l_run * al + pf;
            m_run = m_new;
        }
    }

    threadgroup float  tg_m[4], tg_l[4];
    threadgroup float4 tg_o[4 * 128];
    threadgroup uint   is_last_tg[1];
    if (lane == 0u) { tg_m[sg_id] = m_run; tg_l[sg_id] = l_run; }
    tg_o[sg_id * 128u + lane * 4u + 0u] = o0;
    tg_o[sg_id * 128u + lane * 4u + 1u] = o1;
    tg_o[sg_id * 128u + lane * 4u + 2u] = o2;
    tg_o[sg_id * 128u + lane * 4u + 3u] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sk_n == 1u) {
        if (sg_id == 0u) {
            const float sk_v = a.attn_sink[h];
            bool saw_nan = isnan(sk_v) || isnan(tg_m[0]) || isnan(tg_m[1]) || isnan(tg_m[2]) || isnan(tg_m[3]) ||
                           isnan(tg_l[0]) || isnan(tg_l[1]) || isnan(tg_l[2]) || isnan(tg_l[3]);
            float mmax = saw_nan ? NAN : max(sk_v, max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3])));
            float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));
            float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
            if (!saw_nan && mmax > -INFINITY) {
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = tg_m[s], ls = tg_l[s];
                    if (ls > 0.0f && ms > -INFINITY) {
                        const float w = (ms == mmax) ? 1.0f : softmax_exp(ms - mmax);
                        ltot += ls * w;
                        f0 = fma(tg_o[s * 128u + lane * 4u + 0u], float4(w), f0);
                        f1 = fma(tg_o[s * 128u + lane * 4u + 1u], float4(w), f1);
                        f2 = fma(tg_o[s * 128u + lane * 4u + 2u], float4(w), f2);
                        f3 = fma(tg_o[s * 128u + lane * 4u + 3u], float4(w), f3);
                    }
                }
            }
            const float inv = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
            f0 = saw_nan ? float4(NAN) : float4(bfloat4(f0 * inv));
            f1 = saw_nan ? float4(NAN) : float4(bfloat4(f1 * inv));
            f2 = saw_nan ? float4(NAN) : float4(bfloat4(f2 * inv));
            f3 = saw_nan ? float4(NAN) : float4(bfloat4(f3 * inv));
            device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
                a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
            if (a.do_epilogue != 0u) {
                if (lane >= 28u) {
                    const uint pbase = (lane - 28u) * 8u;
                    float cs, sn;
                    p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); f0.xy = p2_rot_bf16_f2(f0.xy, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); f0.zw = p2_rot_bf16_f2(f0.zw, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 2u, cs, sn); f1.xy = p2_rot_bf16_f2(f1.xy, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 3u, cs, sn); f1.zw = p2_rot_bf16_f2(f1.zw, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 4u, cs, sn); f2.xy = p2_rot_bf16_f2(f2.xy, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 5u, cs, sn); f2.zw = p2_rot_bf16_f2(f2.zw, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 6u, cs, sn); f3.xy = p2_rot_bf16_f2(f3.xy, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 7u, cs, sn); f3.zw = p2_rot_bf16_f2(f3.zw, cs, sn);
                }
                const float4 m4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
                float amax = max(1e-4f, max(max(m4.x, m4.y), max(m4.z, m4.w)));
                amax = max(amax, simd_shuffle_xor(amax, 1u));
                const float sc = act_scale_e4m3(amax);
                dst4[0] = bfloat4(float4(v41_round_e4m3_act_quant(f0.x, sc), v41_round_e4m3_act_quant(f0.y, sc),
                                         v41_round_e4m3_act_quant(f0.z, sc), v41_round_e4m3_act_quant(f0.w, sc)));
                dst4[1] = bfloat4(float4(v41_round_e4m3_act_quant(f1.x, sc), v41_round_e4m3_act_quant(f1.y, sc),
                                         v41_round_e4m3_act_quant(f1.z, sc), v41_round_e4m3_act_quant(f1.w, sc)));
                dst4[2] = bfloat4(float4(v41_round_e4m3_act_quant(f2.x, sc), v41_round_e4m3_act_quant(f2.y, sc),
                                         v41_round_e4m3_act_quant(f2.z, sc), v41_round_e4m3_act_quant(f2.w, sc)));
                dst4[3] = bfloat4(float4(v41_round_e4m3_act_quant(f3.x, sc), v41_round_e4m3_act_quant(f3.y, sc),
                                         v41_round_e4m3_act_quant(f3.z, sc), v41_round_e4m3_act_quant(f3.w, sc)));
            } else {
                dst4[0] = bfloat4(f0); dst4[1] = bfloat4(f1); dst4[2] = bfloat4(f2); dst4[3] = bfloat4(f3);
            }
        }
        return;
    }

    device coherent(device) float  *c_part_m = reinterpret_cast<device coherent(device) float  *>(a.part_m);
    device coherent(device) float  *c_part_l = reinterpret_cast<device coherent(device) float  *>(a.part_l);
    device coherent(device) float4 *c_part_o = reinterpret_cast<device coherent(device) float4 *>(a.part_o);
    if (sg_id == 0u) {
        bool saw_nan = isnan(tg_m[0]) || isnan(tg_m[1]) || isnan(tg_m[2]) || isnan(tg_m[3]) ||
                       isnan(tg_l[0]) || isnan(tg_l[1]) || isnan(tg_l[2]) || isnan(tg_l[3]);
        float mmax = saw_nan ? NAN : max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float ltot = saw_nan ? NAN : 0.0f;
        float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (!saw_nan && mmax > -INFINITY) {
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < 4u; ++s) {
                const float ms = tg_m[s], ls = tg_l[s];
                if (ls > 0.0f && ms > -INFINITY) {
                    const float w = (ms == mmax) ? 1.0f : softmax_exp(ms - mmax);
                    ltot += ls * w;
                    f0 = fma(tg_o[s * 128u + lane * 4u + 0u], float4(w), f0);
                    f1 = fma(tg_o[s * 128u + lane * 4u + 1u], float4(w), f1);
                    f2 = fma(tg_o[s * 128u + lane * 4u + 2u], float4(w), f2);
                    f3 = fma(tg_o[s * 128u + lane * 4u + 3u], float4(w), f3);
                }
            }
        }
        const size_t m_off = (size_t)sk_id * (size_t)kNumHeads + (size_t)h;
        if (lane == 0u) { c_part_m[m_off] = mmax; c_part_l[m_off] = ltot; }
        const size_t o_off = m_off * 128ULL + (size_t)lane * 4ULL;
        c_part_o[o_off + 0u] = f0; c_part_o[o_off + 1u] = f1;
        c_part_o[o_off + 2u] = f2; c_part_o[o_off + 3u] = f3;
    }

    device coherent(device) atomic_uint *head_done =
        reinterpret_cast<device coherent(device) atomic_uint *>(a.part_m + 8192u);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&head_done[h * 32u], 1u, memory_order_acq_rel, mem_flags::mem_device);
        const uint last = (prev + 1u == sk_n) ? 1u : 0u;
        is_last_tg[0] = last;
        if (last != 0u) atomic_store_explicit(&head_done[h * 32u], 0u, memory_order_relaxed, mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last_tg[0] == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);

    if (sg_id == 0u) {
        const float sk_v = a.attn_sink[h];
        bool saw_nan = isnan(sk_v);
        float mmax = saw_nan ? NAN : sk_v;
        for (uint s = 0u; s < sk_n; ++s) {
            const size_t mo = (size_t)s * (size_t)kNumHeads + (size_t)h;
            const float ms = c_part_m[mo], ls = c_part_l[mo];
            if (isnan(ms) || isnan(ls)) saw_nan = true;
            else mmax = max(mmax, ms);
        }
        float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));
        float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        if (!saw_nan) {
            for (uint s = 0u; s < sk_n; ++s) {
                const size_t mo = (size_t)s * (size_t)kNumHeads + (size_t)h;
                const float ms = c_part_m[mo], ls = c_part_l[mo];
                if (ls > 0.0f && ms > -INFINITY) {
                    const float w = (ms == mmax) ? 1.0f : softmax_exp(ms - mmax);
                    ltot += ls * w;
                    const size_t oo = mo * 128ULL + (size_t)lane * 4ULL;
                    f0 = fma(c_part_o[oo + 0u], float4(w), f0);
                    f1 = fma(c_part_o[oo + 1u], float4(w), f1);
                    f2 = fma(c_part_o[oo + 2u], float4(w), f2);
                    f3 = fma(c_part_o[oo + 3u], float4(w), f3);
                }
            }
        }
        const float inv = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
        f0 = saw_nan ? float4(NAN) : float4(bfloat4(f0 * inv));
        f1 = saw_nan ? float4(NAN) : float4(bfloat4(f1 * inv));
        f2 = saw_nan ? float4(NAN) : float4(bfloat4(f2 * inv));
        f3 = saw_nan ? float4(NAN) : float4(bfloat4(f3 * inv));
        device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
            a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
        if (a.do_epilogue != 0u) {
            if (lane >= 28u) {
                const uint pbase = (lane - 28u) * 8u;
                float cs, sn;
                p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); f0.xy = p2_rot_bf16_f2(f0.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); f0.zw = p2_rot_bf16_f2(f0.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 2u, cs, sn); f1.xy = p2_rot_bf16_f2(f1.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 3u, cs, sn); f1.zw = p2_rot_bf16_f2(f1.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 4u, cs, sn); f2.xy = p2_rot_bf16_f2(f2.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 5u, cs, sn); f2.zw = p2_rot_bf16_f2(f2.zw, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 6u, cs, sn); f3.xy = p2_rot_bf16_f2(f3.xy, cs, sn);
                p2_get_inv_rope_cs(a, b, pbase + 7u, cs, sn); f3.zw = p2_rot_bf16_f2(f3.zw, cs, sn);
            }
            const float4 m4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
            float amax = max(1e-4f, max(max(m4.x, m4.y), max(m4.z, m4.w)));
            amax = max(amax, simd_shuffle_xor(amax, 1u));
            const float sc = act_scale_e4m3(amax);
            dst4[0] = bfloat4(float4(v41_round_e4m3_act_quant(f0.x, sc), v41_round_e4m3_act_quant(f0.y, sc),
                                     v41_round_e4m3_act_quant(f0.z, sc), v41_round_e4m3_act_quant(f0.w, sc)));
            dst4[1] = bfloat4(float4(v41_round_e4m3_act_quant(f1.x, sc), v41_round_e4m3_act_quant(f1.y, sc),
                                     v41_round_e4m3_act_quant(f1.z, sc), v41_round_e4m3_act_quant(f1.w, sc)));
            dst4[2] = bfloat4(float4(v41_round_e4m3_act_quant(f2.x, sc), v41_round_e4m3_act_quant(f2.y, sc),
                                     v41_round_e4m3_act_quant(f2.z, sc), v41_round_e4m3_act_quant(f2.w, sc)));
            dst4[3] = bfloat4(float4(v41_round_e4m3_act_quant(f3.x, sc), v41_round_e4m3_act_quant(f3.y, sc),
                                     v41_round_e4m3_act_quant(f3.z, sc), v41_round_e4m3_act_quant(f3.w, sc)));
        } else {
            dst4[0] = bfloat4(f0); dst4[1] = bfloat4(f1); dst4[2] = bfloat4(f2); dst4[3] = bfloat4(f3);
        }
    }
}

kernel void v41_p2_b1_htg4_sk_fused(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint sk_id = tgid.x, b = tgid.y, hg = tgid.z;
    if (b != 0u || b >= a.B || hg >= 16u || a.SK == 0u || a.SK > 128u) return;

    const uint32_t h          = hg * 4u + sg_id; // 1 SG per head within H_TG=4 group!
    const uint32_t eff_mb     = p2_eff_max_batch(a.max_batch);
    const uint32_t sk_n       = a.SK;
    const uint32_t slot_id    = get_slot_id(a.active_slots, b);
    if (slot_id >= eff_mb) return;
    const int32_t  pos        = a.slot_pos[slot_id];
    const uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
    const uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
    const uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
    const uint32_t pool_len   = min(avail_comp, kIdxTopK);
    const uint32_t total_k    = win_len + pool_len;

    const uint32_t k_per_sk = (total_k + sk_n - 1u) / sk_n;
    const uint32_t k_begin  = min(sk_id * k_per_sk, total_k);
    const uint32_t k_end    = min(k_begin + k_per_sk, total_k);

    const uint d0 = lane * 16u;
    device const bfloat4 *q4 = reinterpret_cast<device const bfloat4 *>(
        a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
    const float4 q0 = float4(q4[0]), q1 = float4(q4[1]), q2 = float4(q4[2]), q3 = float4(q4[3]);

    float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;

    device const uint8_t *win_slot = a.win_ring
        + ((size_t)a.layer_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
    device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
        ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
        : nullptr;
    device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
    if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
        tk_slot += (kIdxTopK - pool_len);
    }

    const uint32_t w_end = min(k_end, win_len);
    for (uint32_t k = k_begin; k < w_end; ++k) {
        const uint32_t wslot = (win_start + k) & (kWinSize - 1u);
        device const uint8_t *wp = win_slot + (size_t)wslot * (size_t)kWinRowBytes;
        const uchar sc_u8 = wp[512u + (d0 >> 5)];
        const uint4 p = *reinterpret_cast<device const uint4 *>(wp + d0);
        const float4 k0 = e4m3_x4_scale_bf(p.x, sc_u8);
        const float4 k1 = e4m3_x4_scale_bf(p.y, sc_u8);
        const float4 k2 = e4m3_x4_scale_bf(p.z, sc_u8);
        const float4 k3 = e4m3_x4_scale_bf(p.w, sc_u8);
        const float score = simd_sum((dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3))) * kScaleQ;
        const float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
        const float al = isnan(m_new) ? NAN : ((m_run == -INFINITY) ? 0.0f : ((score <= m_run) ? 1.0f : softmax_exp(m_run - score)));
        const float pf = isnan(m_new) ? NAN : ((m_run == -INFINITY) ? ((score > -INFINITY) ? 1.0f : 0.0f) : ((score <= m_run) ? softmax_exp(score - m_run) : 1.0f));
        if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
        o0 = fma(k0, float4(pf), o0); o1 = fma(k1, float4(pf), o1);
        o2 = fma(k2, float4(pf), o2); o3 = fma(k3, float4(pf), o3);
        l_run = l_run * al + pf;
        m_run = m_new;
    }

    if (pt_slot != nullptr && tk_slot != nullptr && k_end > win_len) {
        const uint32_t p_beg = (k_begin > win_len) ? (k_begin - win_len) : 0u;
        const uint32_t p_end = k_end - win_len;
        for (uint32_t pk = p_beg; pk < p_end; ++pk) {
            const int32_t cr = tk_slot[pk];
            if (cr < 0 || uint32_t(cr) >= avail_comp || (uint32_t(cr) >> 7) >= kMaxPagesPerSeq) continue;
            const int32_t phys = pt_slot[uint32_t(cr) >> 7];
            if (phys < 0 || uint32_t(phys) >= a.n_kv_pages_cap) continue;
            device const uint8_t *pp = resolve_kv_pool_row(a, phys * int32_t(kPageRows) + (cr & int32_t(kPageRows - 1u)));
            if (pp == nullptr) continue;
            const uchar sc_u8 = pp[256u + lane];
            const uint2 p = *reinterpret_cast<device const uint2 *>(pp + lane * 8u);
            const float4 k0 = float4(p2_fp4x4_scaled_e4m3_bf(ushort(p.x & 0xFFFFu), sc_u8));
            const float4 k1 = float4(p2_fp4x4_scaled_e4m3_bf(ushort(p.x >> 16), sc_u8));
            const float4 k2 = float4(p2_fp4x4_scaled_e4m3_bf(ushort(p.y & 0xFFFFu), sc_u8));
            const float4 k3 = float4(p2_fp4x4_scaled_e4m3_bf(ushort(p.y >> 16), sc_u8));
            const float score = simd_sum((dot(q0, k0) + dot(q1, k1)) + (dot(q2, k2) + dot(q3, k3))) * kScaleQ;
            const float m_new = (isnan(m_run) || isnan(score)) ? NAN : max(m_run, score);
            const float al = isnan(m_new) ? NAN : ((m_run == -INFINITY) ? 0.0f : ((score <= m_run) ? 1.0f : softmax_exp(m_run - score)));
            const float pf = isnan(m_new) ? NAN : ((m_run == -INFINITY) ? ((score > -INFINITY) ? 1.0f : 0.0f) : ((score <= m_run) ? softmax_exp(score - m_run) : 1.0f));
            if (al != 1.0f) { o0 *= al; o1 *= al; o2 *= al; o3 *= al; }
            o0 = fma(k0, float4(pf), o0); o1 = fma(k1, float4(pf), o1);
            o2 = fma(k2, float4(pf), o2); o3 = fma(k3, float4(pf), o3);
            l_run = l_run * al + pf;
            m_run = m_new;
        }
    }

    device coherent(device) float  *c_part_m = reinterpret_cast<device coherent(device) float  *>(a.part_m);
    device coherent(device) float  *c_part_l = reinterpret_cast<device coherent(device) float  *>(a.part_l);
    device coherent(device) float4 *c_part_o = reinterpret_cast<device coherent(device) float4 *>(a.part_o);
    const size_t m_off = (size_t)sk_id * (size_t)kNumHeads + (size_t)h;
    if (lane == 0u) { c_part_m[m_off] = m_run; c_part_l[m_off] = l_run; }
    const size_t o_off = m_off * 128ULL + (size_t)lane * 4ULL;
    c_part_o[o_off + 0u] = o0; c_part_o[o_off + 1u] = o1;
    c_part_o[o_off + 2u] = o2; c_part_o[o_off + 3u] = o3;

    // 128 B-padded head_done[hg * 32] (16 * 32 * 4 = 2,048 B <= 4,096 B tail!)
    threadgroup uint is_last_tg[1];
    device coherent(device) atomic_uint *head_done =
        reinterpret_cast<device coherent(device) atomic_uint *>(a.part_m + 8192u);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(&head_done[hg * 32u], 1u, memory_order_acq_rel, mem_flags::mem_device);
        const uint last = (prev + 1u == sk_n) ? 1u : 0u;
        is_last_tg[0] = last;
        if (last != 0u) {
            atomic_store_explicit(&head_done[hg * 32u], 0u, memory_order_relaxed, mem_flags::mem_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last_tg[0] == 0u) return;
    threadgroup_barrier(mem_flags::mem_device);

    const float sk_v = a.attn_sink[h];
    bool saw_nan = isnan(sk_v);
    float mmax = saw_nan ? NAN : sk_v;
    for (uint s = 0u; s < sk_n; ++s) {
        const size_t mo = (size_t)s * (size_t)kNumHeads + (size_t)h;
        const float ms = c_part_m[mo], ls = c_part_l[mo];
        if (isnan(ms) || isnan(ls)) saw_nan = true;
        else mmax = max(mmax, ms);
    }
    float ltot = saw_nan ? NAN : ((sk_v == -INFINITY) ? 0.0f : ((sk_v == mmax) ? 1.0f : softmax_exp(sk_v - mmax)));
    float4 f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    if (!saw_nan) {
        for (uint s = 0u; s < sk_n; ++s) {
            const size_t mo = (size_t)s * (size_t)kNumHeads + (size_t)h;
            const float ms = c_part_m[mo], ls = c_part_l[mo];
            if (ls > 0.0f && ms > -INFINITY) {
                const float w = (ms == mmax) ? 1.0f : softmax_exp(ms - mmax);
                ltot += ls * w;
                const size_t oo = mo * 128ULL + (size_t)lane * 4ULL;
                f0 = fma(c_part_o[oo + 0u], float4(w), f0);
                f1 = fma(c_part_o[oo + 1u], float4(w), f1);
                f2 = fma(c_part_o[oo + 2u], float4(w), f2);
                f3 = fma(c_part_o[oo + 3u], float4(w), f3);
            }
        }
    }
    const float inv = saw_nan ? NAN : ((ltot > 0.0f) ? (1.0f / ltot) : 0.0f);
    f0 = saw_nan ? float4(NAN) : float4(bfloat4(f0 * inv));
    f1 = saw_nan ? float4(NAN) : float4(bfloat4(f1 * inv));
    f2 = saw_nan ? float4(NAN) : float4(bfloat4(f2 * inv));
    f3 = saw_nan ? float4(NAN) : float4(bfloat4(f3 * inv));
    device bfloat4 *dst4 = reinterpret_cast<device bfloat4 *>(
        a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h) * (size_t)kHeadDim + d0);
    if (a.do_epilogue != 0u) {
        if (lane >= 28u) {
            const uint pbase = (lane - 28u) * 8u;
            float cs, sn;
            p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); f0.xy = p2_rot_bf16_f2(f0.xy, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); f0.zw = p2_rot_bf16_f2(f0.zw, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 2u, cs, sn); f1.xy = p2_rot_bf16_f2(f1.xy, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 3u, cs, sn); f1.zw = p2_rot_bf16_f2(f1.zw, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 4u, cs, sn); f2.xy = p2_rot_bf16_f2(f2.xy, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 5u, cs, sn); f2.zw = p2_rot_bf16_f2(f2.zw, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 6u, cs, sn); f3.xy = p2_rot_bf16_f2(f3.xy, cs, sn);
            p2_get_inv_rope_cs(a, b, pbase + 7u, cs, sn); f3.zw = p2_rot_bf16_f2(f3.zw, cs, sn);
        }
        const float4 m4 = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
        float amax = max(1e-4f, max(max(m4.x, m4.y), max(m4.z, m4.w)));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        const float sc = act_scale_e4m3(amax);
        dst4[0] = bfloat4(float4(v41_round_e4m3_act_quant(f0.x, sc), v41_round_e4m3_act_quant(f0.y, sc),
                                 v41_round_e4m3_act_quant(f0.z, sc), v41_round_e4m3_act_quant(f0.w, sc)));
        dst4[1] = bfloat4(float4(v41_round_e4m3_act_quant(f1.x, sc), v41_round_e4m3_act_quant(f1.y, sc),
                                 v41_round_e4m3_act_quant(f1.z, sc), v41_round_e4m3_act_quant(f1.w, sc)));
        dst4[2] = bfloat4(float4(v41_round_e4m3_act_quant(f2.x, sc), v41_round_e4m3_act_quant(f2.y, sc),
                                 v41_round_e4m3_act_quant(f2.z, sc), v41_round_e4m3_act_quant(f2.w, sc)));
        dst4[3] = bfloat4(float4(v41_round_e4m3_act_quant(f3.x, sc), v41_round_e4m3_act_quant(f3.y, sc),
                                 v41_round_e4m3_act_quant(f3.z, sc), v41_round_e4m3_act_quant(f3.w, sc)));
    } else {
        dst4[0] = bfloat4(f0); dst4[1] = bfloat4(f1); dst4[2] = bfloat4(f2); dst4[3] = bfloat4(f3);
    }
}

kernel void v41_p2_nax_variant_b(
    constant V41DecodeAttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sk_id = tgid.x, b = tgid.y, hg = tgid.z;
    if (b >= a.B || hg >= 4u || a.SK == 0u || a.SK > 128u) return;

    threadgroup P2NaxVariantBTg tg;
    if (tid == 0u) {
        const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
        const uint32_t slot_id = get_slot_id(a.active_slots, b);
        if (slot_id >= eff_mb) {
            tg.tg_u[0] = 0u; tg.tg_u[1] = 0u; tg.tg_u[2] = 0u; tg.tg_u[3] = 0u;
            tg.tg_ptrs[0] = 0ULL; tg.tg_ptrs[1] = 0ULL; tg.tg_ptrs[2] = 0ULL;
        } else {
            const int32_t  pos        = a.slot_pos[slot_id];
            const uint32_t win_len    = (pos < 0) ? 0u : min(uint32_t(pos + 1), kWinSize);
            const uint32_t win_start  = (pos < 0) ? 0u : (uint32_t(pos + 1) - win_len);
            const uint32_t avail_comp = (a.ratio > 0u && pos >= 0) ? (uint32_t(pos + 1) / a.ratio) : 0u;
            const uint32_t pool_len   = min(avail_comp, kIdxTopK);
            tg.tg_u[0] = win_len;
            tg.tg_u[1] = win_start;
            tg.tg_u[2] = avail_comp;
            tg.tg_u[3] = win_len + pool_len;
            device const uint8_t *win_slot = a.win_ring
                + ((size_t)a.layer_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kWinSize * (size_t)kWinRowBytes;
            device const int32_t *pt_slot = (a.ratio > 0u && a.kv_src_idx < kNumKvSrcLayers)
                ? (a.page_table + ((size_t)a.kv_src_idx * (size_t)eff_mb + (size_t)slot_id) * (size_t)kMaxPagesPerSeq)
                : nullptr;
            device const int32_t *tk_slot = (a.topk_idx != nullptr) ? (a.topk_idx + (size_t)b * (size_t)kIdxTopK) : nullptr;
            if (tk_slot != nullptr && pool_len > 0u && pool_len < kIdxTopK && tk_slot[kIdxTopK - 1u] >= 0 && tk_slot[0] < 0) {
                tk_slot += (kIdxTopK - pool_len);
            }
            tg.tg_ptrs[0] = reinterpret_cast<uint64_t>(win_slot);
            tg.tg_ptrs[1] = reinterpret_cast<uint64_t>(pt_slot);
            tg.tg_ptrs[2] = reinterpret_cast<uint64_t>(tk_slot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t total_k  = tg.tg_u[3];
    const uint32_t n_tiles  = (total_k + 15u) >> 4;
    const uint32_t t_per_sk = (n_tiles + a.SK - 1u) / a.SK;
    const uint32_t t_start  = sk_id * t_per_sk;
    const uint32_t t_end    = min(t_start + t_per_sk, n_tiles);

    const uint h_base = hg * 16u;
    if (t_start >= t_end) {
        if (a.SK == 1u) {
            device bfloat4 *O4 = reinterpret_cast<device bfloat4 *>(
                a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim);
            for (uint i = tid; i < 16u * 128u; i += 128u) O4[i] = bfloat4(bfloat(0.0f));
        } else if (tid < 16u) {
            const size_t moff = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)(h_base + tid);
            a.part_m[moff] = -INFINITY;
            a.part_l[moff] = 0.0f;
        }
        return;
    }

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;

    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    for (uint32_t t = t_start; t < t_end; ++t) {
        const uint32_t kb = t << 4;
        if (tid < 16u) {
            const uint32_t kg = kb + tid;
            const uint64_t tagged = (kg < tg.tg_u[3])
                ? resolve_key_tagged_ptr(a, kg, tg.tg_u[0], tg.tg_u[1], tg.tg_u[2],
                    reinterpret_cast<device const uint8_t *>(tg.tg_ptrs[0]),
                    reinterpret_cast<device const int32_t *>(tg.tg_ptrs[1]),
                    reinterpret_cast<device const int32_t *>(tg.tg_ptrs[2]))
                : 0ULL;
            tg.row_ptr[tid] = tagged;
            tg.valid[tid] = (tagged != 0ULL) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float factor[2];
        {
            device const bfloat *q_b = a.Q + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
            auto ct_a = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto ct_b = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            auto sc_t = qk_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            #pragma clang loop unroll(full)
            for (short e = 0; e < 8; ++e) sc_t[e] = 0.0f;

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                const uint r_loc = tid >> 3;
                const uint c_loc = (tid & 7u) * 32u;
                const uint d_abs = half_i * 256u + c_loc;
                const uint64_t tagged = tg.row_ptr[r_loc];
                #pragma clang loop unroll(disable)
                for (uint g = 0u; g < 8u; ++g) {
                    vec<bfloat, 4> kv4;
                    p2_decode_tagged_4_bf(tagged, d_abs + g * 4u, kv4);
                    *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv[r_loc][c_loc + g * 4u]) = kv4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(disable)
                for (uint kk = 0u; kk < 256u; kk += 32u) {
                    #pragma clang loop unroll(full)
                    for (short kh = 0; kh < 2; ++kh) {
                        const uint kd = half_i * 256u + kk + uint(kh) * 16u;
                        const uint kl = kk + uint(kh) * 16u;
                        const vec<bfloat, 4> qv0 = *reinterpret_cast<const device vec<bfloat, 4> *>(q_b + (size_t)fm * 512ULL + kd + uint(fn));
                        const vec<bfloat, 4> qv1 = *reinterpret_cast<const device vec<bfloat, 4> *>(q_b + (size_t)(fm + 8) * 512ULL + kd + uint(fn));
                        const vec<bfloat, 4> kv0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv[fm][kl + uint(fn)]);
                        const vec<bfloat, 4> kv1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv[fm + 8][kl + uint(fn)]);
                        ct_a[kh * 8 + 0] = qv0.x; ct_a[kh * 8 + 1] = qv0.y; ct_a[kh * 8 + 2] = qv0.z; ct_a[kh * 8 + 3] = qv0.w;
                        ct_a[kh * 8 + 4] = qv1.x; ct_a[kh * 8 + 5] = qv1.y; ct_a[kh * 8 + 6] = qv1.z; ct_a[kh * 8 + 7] = qv1.w;
                        ct_b[kh * 8 + 0] = kv0.x; ct_b[kh * 8 + 1] = kv0.y; ct_b[kh * 8 + 2] = kv0.z; ct_b[kh * 8 + 3] = kv0.w;
                        ct_b[kh * 8 + 4] = kv1.x; ct_b[kh * 8 + 5] = kv1.y; ct_b[kh * 8 + 6] = kv1.z; ct_b[kh * 8 + 7] = kv1.w;
                    }
                    qk_op.run(ct_a, ct_b, sc_t);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                float mx = -INFINITY;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint col = uint(fn) + uint(j);
                    const bool ok = (kb + col < tg.tg_u[3]) && (tg.valid[col] != 0u);
                    if (ok) mx = max(mx, sc_t[i * 4 + j]);
                }
                mx = max(mx, simd_shuffle_xor(mx, 1u));
                mx = max(mx, simd_shuffle_xor(mx, 8u));
                const float mscaled = (mx == -INFINITY) ? -INFINITY : (mx * kScaleQ);
                const float mn = max(m_run[i], mscaled);
                factor[i] = (m_run[i] == -INFINITY || mn == -INFINITY) ? 0.0f : softmax_exp(m_run[i] - mn);
                m_run[i] = mn;
                float rs = 0.0f;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const uint col = uint(fn) + uint(j);
                    const bool ok = (kb + col < tg.tg_u[3]) && (tg.valid[col] != 0u);
                    const float e = (ok && mn != -INFINITY)
                        ? softmax_exp(sc_t[i * 4 + j] * kScaleQ - mn) : 0.0f;
                    if (sg == 0u) tg.p_bf[uint(fm) + uint(i) * 8u][col] = bfloat(e);
                    rs += e;
                }
                rs += simd_shuffle_xor(rs, 1u);
                rs += simd_shuffle_xor(rs, 8u);
                l_run[i] = l_run[i] * factor[i] + rs;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) {
            const float f = factor[(e >> 2) & 1];
            o0[e] *= f; o1[e] *= f; o2[e] *= f; o3[e] *= f;
        }

        // PV: iterate backwards (1 -> 0) so half_i==1 reuses K[256..511] already sitting in tg.kv
        {
            auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            const vec<bfloat, 4> p0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.p_bf[fm][uint(fn)]);
            const vec<bfloat, 4> p1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.p_bf[fm + 8][uint(fn)]);
            pa[0] = p0.x; pa[1] = p0.y; pa[2] = p0.z; pa[3] = p0.w;
            pa[4] = p1.x; pa[5] = p1.y; pa[6] = p1.z; pa[7] = p1.w;
            const uint d_sg = sg * 64u;
            #pragma clang loop unroll(full)
            for (short nt = 0; nt < 2; ++nt) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const uint dn = d_sg + uint(nt) * 32u + uint(tn) * 16u + uint(fn);
                    const vec<bfloat, 4> v0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv[fm][dn]);
                    const vec<bfloat, 4> v1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv[fm + 8][dn]);
                    pb[tn * 8 + 0] = v0.x; pb[tn * 8 + 1] = v0.y; pb[tn * 8 + 2] = v0.z; pb[tn * 8 + 3] = v0.w;
                    pb[tn * 8 + 4] = v1.x; pb[tn * 8 + 5] = v1.y; pb[tn * 8 + 6] = v1.z; pb[tn * 8 + 7] = v1.w;
                }
                if (nt == 0) pv_op.run(pa, pb, o2);
                else         pv_op.run(pa, pb, o3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                const uint r_loc = tid >> 3;
                const uint c_loc = (tid & 7u) * 32u;
                const uint64_t tagged = tg.row_ptr[r_loc];
                #pragma clang loop unroll(disable)
                for (uint g = 0u; g < 8u; ++g) {
                    vec<bfloat, 4> kv4;
                    p2_decode_tagged_4_bf(tagged, c_loc + g * 4u, kv4);
                    *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv[r_loc][c_loc + g * 4u]) = kv4;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (short nt = 0; nt < 2; ++nt) {
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    const uint dn = d_sg + uint(nt) * 32u + uint(tn) * 16u + uint(fn);
                    const vec<bfloat, 4> v0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv[fm][dn]);
                    const vec<bfloat, 4> v1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv[fm + 8][dn]);
                    pb[tn * 8 + 0] = v0.x; pb[tn * 8 + 1] = v0.y; pb[tn * 8 + 2] = v0.z; pb[tn * 8 + 3] = v0.w;
                    pb[tn * 8 + 4] = v1.x; pb[tn * 8 + 5] = v1.y; pb[tn * 8 + 6] = v1.z; pb[tn * 8 + 7] = v1.w;
                }
                if (nt == 0) pv_op.run(pa, pb, o0);
                else         pv_op.run(pa, pb, o1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (a.SK == 1u) {
        const float sk0 = a.attn_sink[h_base + uint(fm)];
        const float sk1 = a.attn_sink[h_base + uint(fm + 8)];
        const float mf0 = max(m_run[0], sk0);
        const float mf1 = max(m_run[1], sk1);
        const float sc0 = (m_run[0] > -INFINITY) ? softmax_exp(m_run[0] - mf0) : 0.0f;
        const float sc1 = (m_run[1] > -INFINITY) ? softmax_exp(m_run[1] - mf1) : 0.0f;
        const float d0_fin = l_run[0] * sc0 + ((sk0 > -INFINITY) ? softmax_exp(sk0 - mf0) : 0.0f);
        const float d1_fin = l_run[1] * sc1 + ((sk1 > -INFINITY) ? softmax_exp(sk1 - mf1) : 0.0f);
        const float inv0 = (d0_fin > 0.0f) ? (sc0 / d0_fin) : 0.0f;
        const float inv1 = (d1_fin > 0.0f) ? (sc1 / d1_fin) : 0.0f;
        device bfloat *o_b = a.out_bf + ((size_t)b * (size_t)kNumHeads + (size_t)h_base) * (size_t)kHeadDim;
        auto emit_sk1 = [&](const decltype(o0)& acc, uint oi) {
            const uint half_i = oi >> 1;
            const uint nt = oi & 1u;
            float4 v0_arr[2], v1_arr[2];
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                const uint d = half_i * 256u + sg * 64u + nt * 32u + uint(tn) * 16u + uint(fn);
                float4 v0 = float4(bfloat4(float4(acc[tn * 8 + 0], acc[tn * 8 + 1], acc[tn * 8 + 2], acc[tn * 8 + 3]) * inv0));
                float4 v1 = float4(bfloat4(float4(acc[tn * 8 + 4], acc[tn * 8 + 5], acc[tn * 8 + 6], acc[tn * 8 + 7]) * inv1));
                if (a.do_epilogue != 0u && d >= 448u) {
                    const uint pbase = (d - 448u) >> 1;
                    float cs, sn;
                    p2_get_inv_rope_cs(a, b, pbase + 0u, cs, sn); v0.xy = p2_rot_bf16_f2(v0.xy, cs, sn); v1.xy = p2_rot_bf16_f2(v1.xy, cs, sn);
                    p2_get_inv_rope_cs(a, b, pbase + 1u, cs, sn); v0.zw = p2_rot_bf16_f2(v0.zw, cs, sn); v1.zw = p2_rot_bf16_f2(v1.zw, cs, sn);
                }
                v0_arr[tn] = v0;
                v1_arr[tn] = v1;
            }
            if (a.do_epilogue != 0u) {
                const float4 m0a = max(abs(v0_arr[0]), abs(v0_arr[1]));
                const float4 m1a = max(abs(v1_arr[0]), abs(v1_arr[1]));
                float am0 = max(1e-4f, max(max(m0a.x, m0a.y), max(m0a.z, m0a.w)));
                float am1 = max(1e-4f, max(max(m1a.x, m1a.y), max(m1a.z, m1a.w)));
                am0 = max(am0, simd_shuffle_xor(am0, 1u)); am0 = max(am0, simd_shuffle_xor(am0, 8u));
                am1 = max(am1, simd_shuffle_xor(am1, 1u)); am1 = max(am1, simd_shuffle_xor(am1, 8u));
                const float sc_q0 = act_scale_e4m3(am0);
                const float sc_q1 = act_scale_e4m3(am1);
                #pragma clang loop unroll(full)
                for (short tn = 0; tn < 2; ++tn) {
                    v0_arr[tn] = float4(v41_round_e4m3_act_quant(v0_arr[tn].x, sc_q0), v41_round_e4m3_act_quant(v0_arr[tn].y, sc_q0),
                                        v41_round_e4m3_act_quant(v0_arr[tn].z, sc_q0), v41_round_e4m3_act_quant(v0_arr[tn].w, sc_q0));
                    v1_arr[tn] = float4(v41_round_e4m3_act_quant(v1_arr[tn].x, sc_q1), v41_round_e4m3_act_quant(v1_arr[tn].y, sc_q1),
                                        v41_round_e4m3_act_quant(v1_arr[tn].z, sc_q1), v41_round_e4m3_act_quant(v1_arr[tn].w, sc_q1));
                }
            }
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                const uint d = half_i * 256u + sg * 64u + nt * 32u + uint(tn) * 16u + uint(fn);
                *reinterpret_cast<device bfloat4 *>(o_b + (size_t)fm * 512ULL + d)       = bfloat4(v0_arr[tn]);
                *reinterpret_cast<device bfloat4 *>(o_b + (size_t)(fm + 8) * 512ULL + d) = bfloat4(v1_arr[tn]);
            }
        };
        emit_sk1(o0, 0u); emit_sk1(o1, 1u); emit_sk1(o2, 2u); emit_sk1(o3, 3u);
    } else {
        const size_t base_mo = ((size_t)b * (size_t)a.SK + (size_t)sk_id) * (size_t)kNumHeads + (size_t)h_base;
        if (sg == 0u && ((lane & 9u) == 0u)) {
            a.part_m[base_mo + uint(fm)]     = m_run[0];
            a.part_l[base_mo + uint(fm)]     = l_run[0];
            a.part_m[base_mo + uint(fm + 8)] = m_run[1];
            a.part_l[base_mo + uint(fm + 8)] = l_run[1];
        }
        device float *po = a.part_o + base_mo * (size_t)kHeadDim;
        auto emit_skn = [&](const decltype(o0)& acc, uint oi) {
            const uint half_i = oi >> 1;
            const uint nt = oi & 1u;
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                const uint d = half_i * 256u + sg * 64u + nt * 32u + uint(tn) * 16u + uint(fn);
                *reinterpret_cast<device float4 *>(po + (size_t)fm * 512ULL + d)       = float4(acc[tn * 8 + 0], acc[tn * 8 + 1], acc[tn * 8 + 2], acc[tn * 8 + 3]);
                *reinterpret_cast<device float4 *>(po + (size_t)(fm + 8) * 512ULL + d) = float4(acc[tn * 8 + 4], acc[tn * 8 + 5], acc[tn * 8 + 6], acc[tn * 8 + 7]);
            }
        };
        emit_skn(o0, 0u); emit_skn(o1, 1u); emit_skn(o2, 2u); emit_skn(o3, 3u);
    }
}

kernel void v41_p2_mode1_64h_option_d_bk64(
    constant V41Mode1AttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qi = tgid.x;
    if (qi >= a.total_q || a.B == 0u) return;

    threadgroup Mode1OptionDTg tg;
    if (tid == 0u) {
        uint32_t b = 0u, seq_off = 0u, R_b = a.R_uniform;
        if (a.seq_offsets != nullptr && a.seq_lens != nullptr) {
            uint32_t lo = 0u, hi = a.B;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (a.seq_offsets[mid] <= qi) lo = mid;
                else hi = mid;
            }
            b = lo; seq_off = a.seq_offsets[b]; R_b = a.seq_lens[b];
        } else {
            b = qi / max(1u, a.R_uniform);
            seq_off = b * a.R_uniform;
        }
        const uint32_t r_loc = qi - seq_off;
        const uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
        if (slot_id >= eff_mb || r_loc >= R_b) {
            tg.cfg[11] = 0xFFFFFFFFu;
        } else {
            const uint32_t start_pos   = uint32_t(max(0, a.slot_pos[slot_id] + 1));
            const uint32_t prior_rows  = min(start_pos, kWinSize);
            const uint32_t win_total   = prior_rows + R_b;
            const uint32_t depth_r     = (a.tree_depth != nullptr) ? uint32_t(a.tree_depth[qi]) : r_loc;
            const uint32_t prior_start = (prior_rows + depth_r >= kWinSize) ? (prior_rows + depth_r - (kWinSize - 1u)) : 0u;
            const uint32_t vis_lim     = (a.ratio > 0u) ? ((start_pos + depth_r + 1u) / a.ratio) : 0u;
            const uint32_t pool_total  = (a.ratio > 0u && a.topk_idx != nullptr) ? kIdxTopK : 0u;
            tg.cfg[0] = b; tg.cfg[1] = seq_off; tg.cfg[2] = R_b; tg.cfg[3] = r_loc;
            tg.cfg[4] = slot_id; tg.cfg[5] = start_pos; tg.cfg[6] = prior_rows; tg.cfg[7] = win_total;
            tg.cfg[8] = depth_r; tg.cfg[9] = prior_start; tg.cfg[10] = vis_lim; tg.cfg[11] = win_total + pool_total;
            tg.anc_mask = (a.tree_anc_mask != nullptr) ? a.tree_anc_mask[qi] : 0ULL;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg.cfg[11] == 0xFFFFFFFFu) return;

    const uint hg = sg >> 2;
    const uint ds = sg & 3u;
    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>;
    auto pvo0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto pvo1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto pvo2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto pvo3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { pvo0[e] = 0.0f; pvo1[e] = 0.0f; pvo2[e] = 0.0f; pvo3[e] = 0.0f; }

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    // BK=16 micro-tiled across total keys (1x KV read, 0 B spill, ced_exact-safe!)
    for (uint32_t k_base = 0u; k_base < tg.cfg[11]; k_base += 16u) {
        {
            if (tid < 16u) {
                const uint32_t kg = k_base + tid;
                const uint64_t tagged = (kg < tg.cfg[11])
                    ? p2_mode1_resolve_key(a, tg.cfg[0], tg.cfg[3], tg.cfg[1], tg.cfg[2], tg.cfg[4],
                                           tg.cfg[5], tg.cfg[6], tg.cfg[7], kg, tg.cfg[10])
                    : 0ULL;
                tg.row_ptr[tid] = tagged;
            }
            for (uint i = tid; i < 4u * 256u; i += 512u) {
                tg.sp.s_acc[i >> 8][(i >> 4) & 15u][i & 15u] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(
                    a.Q + (size_t)qi * (64ULL * 512ULL), dextents<int, 2>(512, 64));
                tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tK(
                    &tg.kv.k_stg[0][0], dextents<int, 2>(64, 16));
                auto sc_t = qk_op.get_destination_cooperative_tensor<
                    decltype(tQ.slice<16, 16>(0, 0)),
                    decltype(tK.slice<16, 16>(0, 0)), float>();
                #pragma clang loop unroll(disable)
                for (uint32_t d_sl = 0u; d_sl < 8u; ++d_sl) {
                    const uint32_t d_off = d_sl * 64u;
                    if (tid < 256u) {
                        const uint rk = tid >> 4;
                        const uint ck = (tid & 15u) * 4u;
                        vec<bfloat, 4> kv4;
                        p2_decode_tagged_4_bf(tg.row_ptr[rk], d_off + ck, kv4);
                        *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv.k_stg[rk][ck]) = kv4;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if ((d_sl >> 1) == ds) {
                        #pragma clang loop unroll(full)
                        for (uint16_t e = 0; e < sc_t.get_capacity(); ++e) sc_t[e] = 0.0f;
                        #pragma clang loop unroll(disable)
                        for (int kk = 0; kk < 64; kk += 16) {
                            auto sQ = tQ.slice<16, 16>(int(d_off) + kk, int(hg * 16u));
                            auto sK = tK.slice<16, 16>(kk, 0);
                            qk_op.run(sQ, sK, sc_t);
                        }
                        #pragma clang loop unroll(full)
                        for (uint16_t e = 0; e < sc_t.get_capacity(); ++e) {
                            auto idx = sc_t.get_multidimensional_index(e);
                            tg.sp.s_acc[hg][uint(idx[1])][uint(idx[0])] += sc_t[e];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            // Online softmax staged through idle tg.kv.k_stg
            if (ds == 0u) {
                #pragma clang loop unroll(disable)
                for (short i = 0; i < 2; ++i) {
                    const uint r = uint(fm) + uint(i) * 8u;
                    uint ok_mask = 0u;
                    float mx = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const uint32_t col = uint(fn) + uint(j);
                        const uint32_t kg  = k_base + col;
                        bool ok = (kg < tg.cfg[11]) && (tg.row_ptr[col] != 0ULL);
                        if (ok && kg < tg.cfg[6]) {
                            ok = (kg >= tg.cfg[9]);
                        } else if (ok && kg < tg.cfg[7]) {
                            const uint32_t cand_r = kg - tg.cfg[6];
                            ok = (a.tree_anc_mask != nullptr) ? (cand_r < 64u && ((tg.anc_mask >> (cand_r & 63u)) & 1ULL) != 0ULL) : (cand_r <= tg.cfg[3]);
                        }
                        if (ok) {
                            ok_mask |= (1u << uint(j));
                            mx = max(mx, tg.sp.s_acc[hg][r][col]);
                        }
                    }
                    mx = max(mx, simd_shuffle_xor(mx, 1u));
                    mx = max(mx, simd_shuffle_xor(mx, 8u));
                    const float ms = (mx == -INFINITY) ? -INFINITY : (mx * a.scale);
                    const float mn = max(m_run[i], ms);
                    if ((lane & 9u) == 0u) tg.red[hg][0][r] = mn;
                    float rs = 0.0f;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const uint32_t col = uint(fn) + uint(j);
                        const float e = (((ok_mask >> uint(j)) & 1u) != 0u && mn != -INFINITY)
                            ? exp(tg.sp.s_acc[hg][r][col] * a.scale - mn) : 0.0f;
                        tg.kv.k_stg[hg * 16u + r][col] = bfloat(e);
                        rs += e;
                    }
                    rs += simd_shuffle_xor(rs, 1u);
                    rs += simd_shuffle_xor(rs, 8u);
                    if ((lane & 9u) == 0u) tg.red[hg][1][r] = rs;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ds == 0u) {
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const uint r = uint(fm) + uint(i) * 8u;
                    *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[hg][r][uint(fn)]) =
                        *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv.k_stg[hg * 16u + r][uint(fn)]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float factor[2];
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
                const uint r = uint(fm) + uint(i) * 8u;
                const float mn = tg.red[hg][0][r];
                factor[i] = (m_run[i] == -INFINITY || mn == -INFINITY) ? 0.0f : exp(m_run[i] - mn);
                m_run[i] = mn;
                l_run[i] = l_run[i] * factor[i] + tg.red[hg][1][r];
            }
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                pvo0[e] *= f; pvo1[e] *= f; pvo2[e] *= f; pvo3[e] *= f;
            }

            #pragma clang loop unroll(disable)
            for (uint nt = 0u; nt < 4u; ++nt) {
                {
                    const uint r_v = tid >> 5;
                    const uint c_v = (tid & 31u) * 4u;
                    const uint d_v = (c_v >> 5) * 128u + nt * 32u + (c_v & 31u);
                    vec<bfloat, 4> kv4;
                    p2_decode_tagged_4_bf(tg.row_ptr[r_v], d_v, kv4);
                    *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv.v_stg[c_v >> 5][r_v][c_v & 31u]) = kv4;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                    auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
                    const vec<bfloat, 4> p0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[hg][fm][uint(fn)]);
                    const vec<bfloat, 4> p1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[hg][fm + 8][uint(fn)]);
                    pa[0] = p0.x; pa[1] = p0.y; pa[2] = p0.z; pa[3] = p0.w;
                    pa[4] = p1.x; pa[5] = p1.y; pa[6] = p1.z; pa[7] = p1.w;
                    #pragma clang loop unroll(full)
                    for (short tn = 0; tn < 2; ++tn) {
                        const uint dl = uint(tn) * 16u + uint(fn);
                        const vec<bfloat, 4> v0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv.v_stg[ds][fm][dl]);
                        const vec<bfloat, 4> v1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv.v_stg[ds][fm + 8][dl]);
                        pb[tn * 8 + 0] = v0.x; pb[tn * 8 + 1] = v0.y; pb[tn * 8 + 2] = v0.z; pb[tn * 8 + 3] = v0.w;
                        pb[tn * 8 + 4] = v1.x; pb[tn * 8 + 5] = v1.y; pb[tn * 8 + 6] = v1.z; pb[tn * 8 + 7] = v1.w;
                    }
                    if (nt == 0u) pv_op.run(pa, pb, pvo0);
                    else if (nt == 1u) pv_op.run(pa, pb, pvo1);
                    else if (nt == 2u) pv_op.run(pa, pb, pvo2);
                    else pv_op.run(pa, pb, pvo3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    device bfloat *o_base = a.out_bf + (size_t)qi * (64ULL * 512ULL);
    const uint32_t abs_pos = tg.cfg[5] + tg.cfg[8];
    const float sk0 = (a.attn_sink != nullptr) ? a.attn_sink[hg * 16u + uint(fm)] : -INFINITY;
    const float sk1 = (a.attn_sink != nullptr) ? a.attn_sink[hg * 16u + uint(fm + 8)] : -INFINITY;
    const float mf0 = max(m_run[0], sk0), mf1 = max(m_run[1], sk1);
    const float sc0 = (m_run[0] > -INFINITY) ? exp(m_run[0] - mf0) : 0.0f;
    const float sc1 = (m_run[1] > -INFINITY) ? exp(m_run[1] - mf1) : 0.0f;
    const float d0_f = l_run[0] * sc0 + ((sk0 > -INFINITY) ? exp(sk0 - mf0) : 0.0f);
    const float d1_f = l_run[1] * sc1 + ((sk1 > -INFINITY) ? exp(sk1 - mf1) : 0.0f);
    const float inv0 = (d0_f > 0.0f) ? (sc0 / d0_f) : 0.0f;
    const float inv1 = (d1_f > 0.0f) ? (sc1 / d1_f) : 0.0f;
    // Step 1: Write BF16 output to o_base, releasing ALL 64 pvo0..pvo3 GPRs before epilogue!
    auto store_optd = [&](const decltype(pvo0)& acc, uint nt) {
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            const uint d = ds * 128u + nt * 32u + uint(tn) * 16u + uint(fn);
            *reinterpret_cast<device bfloat4 *>(o_base + (size_t)(hg * 16u + uint(fm)) * 512ULL + d) =
                bfloat4(float4(acc[tn * 8 + 0], acc[tn * 8 + 1], acc[tn * 8 + 2], acc[tn * 8 + 3]) * inv0);
            *reinterpret_cast<device bfloat4 *>(o_base + (size_t)(hg * 16u + uint(fm + 8)) * 512ULL + d) =
                bfloat4(float4(acc[tn * 8 + 4], acc[tn * 8 + 5], acc[tn * 8 + 6], acc[tn * 8 + 7]) * inv1);
        }
    };
    store_optd(pvo0, 0u); store_optd(pvo1, 1u); store_optd(pvo2, 2u); store_optd(pvo3, 3u);

    // Step 2: Optional L1-hot in-place inverse RoPE(448..511) + per-32 MXFP8 act_quant (0 pvo regs live!)
    if (a.do_epilogue != 0u) {
        threadgroup_barrier(mem_flags::mem_device);
        const uint g32 = lane; // 32 lanes per SG = 1 exact 32-element group
        #pragma clang loop unroll(disable)
        for (uint h = sg; h < 64u; h += 16u) {
            device bfloat *hr = o_base + (size_t)h * 512ULL;
            #pragma clang loop unroll(disable)
            for (uint grp = 0u; grp < 16u; ++grp) {
                const uint d = grp * 32u + g32;
                float val = float(hr[d]);
                if (d >= 448u && a.inline_rope_ptr != nullptr) {
                    const uint pair_i = (d - 448u) >> 1;
                    float cs, sn;
                    p2_mode1_get_inv_rope_cs(a, abs_pos, pair_i, cs, sn);
                    const float partner = simd_shuffle_xor(val, 1u);
                    const bool is_odd = (d & 1u) != 0u;
                    const float x0 = is_odd ? partner : val;
                    const float x1 = is_odd ? val : partner;
                    const float2 rot = p2_rot_bf16_f2(float2(x0, x1), cs, sn);
                    val = is_odd ? rot.y : rot.x;
                }
                const float am = max(1e-4f, simd_max(fabs(val)));
                const float sc_q = act_scale_e4m3(am);
                hr[d] = bfloat(v41_round_e4m3_act_quant(val, sc_q));
            }
        }
    }
}

kernel void v41_p2_mode1_64h_option_c_bk16_d256(
    constant V41Mode1AttnArgs &a [[buffer(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qi = tgid.x;
    if (qi >= a.total_q || a.B == 0u) return;

    threadgroup Mode1OptionCTg tg;
    if (tid == 0u) {
        uint32_t b = 0u, seq_off = 0u, R_b = a.R_uniform;
        if (a.seq_offsets != nullptr && a.seq_lens != nullptr) {
            uint32_t lo = 0u, hi = a.B;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (a.seq_offsets[mid] <= qi) lo = mid;
                else hi = mid;
            }
            b = lo; seq_off = a.seq_offsets[b]; R_b = a.seq_lens[b];
        } else {
            b = qi / max(1u, a.R_uniform);
            seq_off = b * a.R_uniform;
        }
        const uint32_t r_loc = qi - seq_off;
        const uint32_t slot_id = get_slot_id(a.active_slots, b);
        const uint32_t eff_mb = p2_eff_max_batch(a.max_batch);
        if (slot_id >= eff_mb || r_loc >= R_b) {
            tg.cfg[11] = 0xFFFFFFFFu;
        } else {
            const uint32_t start_pos   = uint32_t(max(0, a.slot_pos[slot_id] + 1));
            const uint32_t prior_rows  = min(start_pos, kWinSize);
            const uint32_t win_total   = prior_rows + R_b;
            const uint32_t depth_r     = (a.tree_depth != nullptr) ? uint32_t(a.tree_depth[qi]) : r_loc;
            const uint32_t prior_start = (prior_rows + depth_r >= kWinSize) ? (prior_rows + depth_r - (kWinSize - 1u)) : 0u;
            const uint32_t vis_lim     = (a.ratio > 0u) ? ((start_pos + depth_r + 1u) / a.ratio) : 0u;
            const uint32_t pool_total  = (a.ratio > 0u && a.topk_idx != nullptr) ? kIdxTopK : 0u;
            tg.cfg[0] = b; tg.cfg[1] = seq_off; tg.cfg[2] = R_b; tg.cfg[3] = r_loc;
            tg.cfg[4] = slot_id; tg.cfg[5] = start_pos; tg.cfg[6] = prior_rows; tg.cfg[7] = win_total;
            tg.cfg[8] = depth_r; tg.cfg[9] = prior_start; tg.cfg[10] = vis_lim; tg.cfg[11] = win_total + pool_total;
            tg.anc_mask = (a.tree_anc_mask != nullptr) ? a.tree_anc_mask[qi] : 0ULL;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg.cfg[11] == 0xFFFFFFFFu) return;

    const uint hg = sg >> 2;
    const uint ds = sg & 3u;
    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;
    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>;
    auto pvo0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto pvo1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto pvo2 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto pvo3 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { pvo0[e] = 0.0f; pvo1[e] = 0.0f; pvo2[e] = 0.0f; pvo3[e] = 0.0f; }

    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};
    const uint32_t n_tiles = (tg.cfg[11] + 15u) >> 4;

    // BK=16, D_chunk=256 (1.5x KV read: half_i==1 K_{256:511} reused in-place as V_{256:511}, 0 B spill!)
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        const uint32_t k_base = t << 4;
        if (tid < 16u) {
            const uint32_t kg = k_base + tid;
            tg.row_ptr[tid] = (kg < tg.cfg[11])
                ? p2_mode1_resolve_key(a, tg.cfg[0], tg.cfg[3], tg.cfg[1], tg.cfg[2], tg.cfg[4],
                                       tg.cfg[5], tg.cfg[6], tg.cfg[7], kg, tg.cfg[10])
                : 0ULL;
        }
        for (uint i = tid; i < 4u * 256u; i += 512u) {
            tg.sp.s_acc[i >> 8][(i >> 4) & 15u][i & 15u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tQ(
                a.Q + (size_t)qi * (64ULL * 512ULL), dextents<int, 2>(512, 64));
            tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tK(
                &tg.kv_stg[0][0], dextents<int, 2>(256, 16));
            auto sc_t = qk_op.get_destination_cooperative_tensor<
                decltype(tQ.slice<16, 16>(0, 0)),
                decltype(tK.slice<16, 16>(0, 0)), float>();
            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                const uint d_off = half_i * 256u;
                const uint r_loc_k = tid >> 5;
                const uint c_loc_k = (tid & 31u) * 8u;
                const uint64_t tagged = tg.row_ptr[r_loc_k];
                vec<bfloat, 4> kv0, kv1;
                p2_decode_tagged_4_bf(tagged, d_off + c_loc_k, kv0);
                p2_decode_tagged_4_bf(tagged, d_off + c_loc_k + 4u, kv1);
                *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv_stg[r_loc_k][c_loc_k])      = kv0;
                *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv_stg[r_loc_k][c_loc_k + 4u]) = kv1;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if ((ds >> 1) == half_i) {
                    #pragma clang loop unroll(full)
                    for (uint16_t e = 0; e < sc_t.get_capacity(); ++e) sc_t[e] = 0.0f;
                    const int d_sg_local = int((ds & 1u) * 128u);
                    #pragma clang loop unroll(disable)
                    for (int kk = 0; kk < 128; kk += 16) {
                        auto sQ = tQ.slice<16, 16>(int(d_off) + d_sg_local + kk, int(hg * 16u));
                        auto sK = tK.slice<16, 16>(d_sg_local + kk, 0);
                        qk_op.run(sQ, sK, sc_t);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint p = 0u; p < 2u; ++p) {
                    if ((ds >> 1) == half_i && (ds & 1u) == p) {
                        #pragma clang loop unroll(full)
                        for (uint16_t e = 0; e < sc_t.get_capacity(); ++e) {
                            auto idx = sc_t.get_multidimensional_index(e);
                            tg.sp.s_acc[hg][uint(idx[1])][uint(idx[0])] += sc_t[e];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Sequential per-hg softmax using compact bfloat4 registers
        #pragma clang loop unroll(disable)
        for (uint h_step = 0u; h_step < 4u; ++h_step) {
            vec<bfloat, 4> lp0 = vec<bfloat, 4>(bfloat(0.0f));
            vec<bfloat, 4> lp1 = vec<bfloat, 4>(bfloat(0.0f));
            if (hg == h_step && ds == 0u) {
                #pragma clang loop unroll(disable)
                for (short i = 0; i < 2; ++i) {
                    const uint r = uint(fm) + uint(i) * 8u;
                    float sreg[4];
                    float mx = -INFINITY;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const uint32_t col = uint(fn) + uint(j);
                        const uint32_t kg  = k_base + col;
                        bool ok = (kg < tg.cfg[11]) && (tg.row_ptr[col] != 0ULL);
                        if (ok && kg < tg.cfg[6]) {
                            ok = (kg >= tg.cfg[9]);
                        } else if (ok && kg < tg.cfg[7]) {
                            const uint32_t cand_r = kg - tg.cfg[6];
                            ok = (a.tree_anc_mask != nullptr) ? (cand_r < 64u && ((tg.anc_mask >> (cand_r & 63u)) & 1ULL) != 0ULL) : (cand_r <= tg.cfg[3]);
                        }
                        sreg[j] = ok ? tg.sp.s_acc[h_step][r][col] : -INFINITY;
                        mx = max(mx, sreg[j]);
                    }
                    mx = max(mx, simd_shuffle_xor(mx, 1u));
                    mx = max(mx, simd_shuffle_xor(mx, 8u));
                    const float ms = (mx == -INFINITY) ? -INFINITY : (mx * a.scale);
                    const float mn = max(m_run[i], ms);
                    if ((lane & 9u) == 0u) tg.red[0][r] = mn;
                    float rs = 0.0f;
                    vec<bfloat, 4> lp;
                    #pragma clang loop unroll(full)
                    for (short j = 0; j < 4; ++j) {
                        const float e = (sreg[j] > -INFINITY && mn != -INFINITY)
                            ? softmax_exp(sreg[j] * a.scale - mn) : 0.0f;
                        lp[j] = bfloat(e);
                        rs += e;
                    }
                    if (i == 0) lp0 = lp; else lp1 = lp;
                    rs += simd_shuffle_xor(rs, 1u);
                    rs += simd_shuffle_xor(rs, 8u);
                    if ((lane & 9u) == 0u) tg.red[1][r] = rs;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hg == h_step && ds == 0u) {
                *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[h_step][fm][uint(fn)])     = lp0;
                *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[h_step][fm + 8][uint(fn)]) = lp1;
            }
            if (hg == h_step) {
                float factor[2];
                #pragma clang loop unroll(full)
                for (short i = 0; i < 2; ++i) {
                    const uint r = uint(fm) + uint(i) * 8u;
                    const float mn = tg.red[0][r];
                    factor[i] = (m_run[i] == -INFINITY || mn == -INFINITY) ? 0.0f : softmax_exp(m_run[i] - mn);
                    m_run[i] = mn;
                    l_run[i] = l_run[i] * factor[i] + tg.red[1][r];
                }
                #pragma clang loop unroll(full)
                for (short e = 0; e < 16; ++e) {
                    const float f = factor[(e >> 2) & 1];
                    pvo0[e] *= f; pvo1[e] *= f; pvo2[e] *= f; pvo3[e] *= f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // PV: half_i==1 reuses K_{256:511} already sitting in tg.kv_stg! Reload only half_i==0!
        {
            auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
            for (int half_i = 1; half_i >= 0; --half_i) {
                if (half_i == 0) {
                    const uint r_loc_k = tid >> 5;
                    const uint c_loc_k = (tid & 31u) * 8u;
                    const uint64_t tagged = tg.row_ptr[r_loc_k];
                    vec<bfloat, 4> kv0, kv1;
                    p2_decode_tagged_4_bf(tagged, c_loc_k, kv0);
                    p2_decode_tagged_4_bf(tagged, c_loc_k + 4u, kv1);
                    *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv_stg[r_loc_k][c_loc_k])      = kv0;
                    *reinterpret_cast<threadgroup vec<bfloat, 4> *>(&tg.kv_stg[r_loc_k][c_loc_k + 4u]) = kv1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if ((ds >> 1) == uint(half_i)) {
                    const uint d_sg_local = (ds & 1u) * 128u;
                    const vec<bfloat, 4> p0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[hg][fm][uint(fn)]);
                    const vec<bfloat, 4> p1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.sp.p_bf[hg][fm + 8][uint(fn)]);
                    pa[0] = p0.x; pa[1] = p0.y; pa[2] = p0.z; pa[3] = p0.w;
                    pa[4] = p1.x; pa[5] = p1.y; pa[6] = p1.z; pa[7] = p1.w;
                    #pragma clang loop unroll(full)
                    for (short nt = 0; nt < 4; ++nt) {
                        const uint dl = d_sg_local + uint(nt) * 32u;
                        #pragma clang loop unroll(full)
                        for (short tn = 0; tn < 2; ++tn) {
                            const uint dn = dl + uint(tn) * 16u + uint(fn);
                            const vec<bfloat, 4> v0 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv_stg[fm][dn]);
                            const vec<bfloat, 4> v1 = *reinterpret_cast<const threadgroup vec<bfloat, 4> *>(&tg.kv_stg[fm + 8][dn]);
                            pb[tn * 8 + 0] = v0.x; pb[tn * 8 + 1] = v0.y; pb[tn * 8 + 2] = v0.z; pb[tn * 8 + 3] = v0.w;
                            pb[tn * 8 + 4] = v1.x; pb[tn * 8 + 5] = v1.y; pb[tn * 8 + 6] = v1.z; pb[tn * 8 + 7] = v1.w;
                        }
                        if (nt == 0) pv_op.run(pa, pb, pvo0);
                        else if (nt == 1) pv_op.run(pa, pb, pvo1);
                        else if (nt == 2) pv_op.run(pa, pb, pvo2);
                        else pv_op.run(pa, pb, pvo3);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    device bfloat *o_base = a.out_bf + (size_t)qi * (64ULL * 512ULL);
    const uint32_t abs_pos = tg.cfg[5] + tg.cfg[8];
    const float sk0 = (a.attn_sink != nullptr) ? a.attn_sink[hg * 16u + uint(fm)] : -INFINITY;
    const float sk1 = (a.attn_sink != nullptr) ? a.attn_sink[hg * 16u + uint(fm + 8)] : -INFINITY;
    const float mf0 = max(m_run[0], sk0), mf1 = max(m_run[1], sk1);
    const float sc0 = (m_run[0] > -INFINITY) ? softmax_exp(m_run[0] - mf0) : 0.0f;
    const float sc1 = (m_run[1] > -INFINITY) ? softmax_exp(m_run[1] - mf1) : 0.0f;
    const float d0_f = l_run[0] * sc0 + ((sk0 > -INFINITY) ? softmax_exp(sk0 - mf0) : 0.0f);
    const float d1_f = l_run[1] * sc1 + ((sk1 > -INFINITY) ? softmax_exp(sk1 - mf1) : 0.0f);
    const float inv0 = (d0_f > 0.0f) ? (sc0 / d0_f) : 0.0f;
    const float inv1 = (d1_f > 0.0f) ? (sc1 / d1_f) : 0.0f;
    // Step 1: Write BF16 output to o_base, releasing ALL 64 pvo0..pvo3 GPRs before epilogue!
    auto store_optc = [&](const decltype(pvo0)& acc, uint nt) {
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            const uint d = ds * 128u + nt * 32u + uint(tn) * 16u + uint(fn);
            *reinterpret_cast<device bfloat4 *>(o_base + (size_t)(hg * 16u + uint(fm)) * 512ULL + d) =
                bfloat4(float4(acc[tn * 8 + 0], acc[tn * 8 + 1], acc[tn * 8 + 2], acc[tn * 8 + 3]) * inv0);
            *reinterpret_cast<device bfloat4 *>(o_base + (size_t)(hg * 16u + uint(fm + 8)) * 512ULL + d) =
                bfloat4(float4(acc[tn * 8 + 4], acc[tn * 8 + 5], acc[tn * 8 + 6], acc[tn * 8 + 7]) * inv1);
        }
    };
    store_optc(pvo0, 0u); store_optc(pvo1, 1u); store_optc(pvo2, 2u); store_optc(pvo3, 3u);

    // Step 2: Optional L1-hot in-place inverse RoPE(448..511) + per-32 MXFP8 act_quant (0 pvo regs live!)
    if (a.do_epilogue != 0u) {
        threadgroup_barrier(mem_flags::mem_device);
        const uint g32 = lane;
        #pragma clang loop unroll(disable)
        for (uint h = sg; h < 64u; h += 16u) {
            device bfloat *hr = o_base + (size_t)h * 512ULL;
            #pragma clang loop unroll(disable)
            for (uint grp = 0u; grp < 16u; ++grp) {
                const uint d = grp * 32u + g32;
                float val = float(hr[d]);
                if (d >= 448u && a.inline_rope_ptr != nullptr) {
                    const uint pair_i = (d - 448u) >> 1;
                    float cs, sn;
                    p2_mode1_get_inv_rope_cs(a, abs_pos, pair_i, cs, sn);
                    const float partner = simd_shuffle_xor(val, 1u);
                    const bool is_odd = (d & 1u) != 0u;
                    const float x0 = is_odd ? partner : val;
                    const float x1 = is_odd ? val : partner;
                    const float2 rot = p2_rot_bf16_f2(float2(x0, x1), cs, sn);
                    val = is_odd ? rot.y : rot.x;
                }
                const float am = max(1e-4f, simd_max(fabs(val)));
                const float sc_q = act_scale_e4m3(am);
                hr[d] = bfloat(v41_round_e4m3_act_quant(val, sc_q));
            }
        }
    }
}

kernel void v41_p2_mode1_bqr2_pair_union(
    constant V41Mode1BqR2PairUnionArgs &a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    if (tgid >= a.max_pairs || a.B == 0u || a.R_uniform == 0u) return;
    // Map pair index deterministically across sequences (safe for R==1, odd R!)
    const uint32_t pairs_per_seq_u = (a.R_uniform + 1u) >> 1;
    uint32_t b = 0u, p_loc = tgid, seq_off = 0u, R_b = a.R_uniform;
    if (a.seq_offsets_ptr != nullptr && a.seq_lens_ptr != nullptr) {
        uint32_t acc = 0u;
        for (uint32_t s = 0u; s < a.B; ++s) {
            const uint32_t ps = (a.seq_lens_ptr[s] + 1u) >> 1;
            if (tgid < acc + ps) {
                b = s; p_loc = tgid - acc; seq_off = a.seq_offsets_ptr[s]; R_b = a.seq_lens_ptr[s];
                break;
            }
            acc += ps;
        }
        if (b >= a.B || R_b == 0u) return;
    } else {
        b = tgid / max(1u, pairs_per_seq_u);
        p_loc = tgid - b * max(1u, pairs_per_seq_u);
        seq_off = b * a.R_uniform;
        if (b >= a.B) return;
    }

    const uint32_t r_a = p_loc * 2u;
    uint32_t r_b = (r_a + 1u < R_b) ? (r_a + 1u) : 0xFFFFFFFFu;
    if (r_b != 0xFFFFFFFFu && a.tree_anc_mask_ptr != nullptr) {
        const uint64_t anc_a = a.tree_anc_mask_ptr[seq_off + r_a];
        const uint64_t anc_b = a.tree_anc_mask_ptr[seq_off + r_b];
        const bool same_branch = (r_a < 64u && ((anc_b >> (r_a & 63u)) & 1ULL) != 0ULL) ||
                                 (r_b < 64u && ((anc_a >> (r_b & 63u)) & 1ULL) != 0ULL);
        if (!same_branch) r_b = 0xFFFFFFFFu;
    }
    if (tid == 0u) {
        a.pair_rows[(size_t)tgid * 2ULL + 0u] = seq_off + r_a;
        a.pair_rows[(size_t)tgid * 2ULL + 1u] = (r_b != 0xFFFFFFFFu) ? (seq_off + r_b) : 0xFFFFFFFFu;
        device const int32_t *ka = a.topk_raw_ptr + (size_t)(seq_off + r_a) * (size_t)kIdxTopK;
        device const int32_t *kb = (r_b != 0xFFFFFFFFu) ? (a.topk_raw_ptr + (size_t)(seq_off + r_b) * (size_t)kIdxTopK) : nullptr;
        device int32_t *out_p = a.pair_union_idx + (size_t)tgid * 1024ULL;
        uint32_t ia = 0u, ib = 0u, u_cnt = 0u;
        while (ia < kIdxTopK && ka[ia] < 0) ++ia;
        while (kb != nullptr && ib < kIdxTopK && kb[ib] < 0) ++ib;
        while (ia < kIdxTopK || (kb != nullptr && ib < kIdxTopK)) {
            int32_t v = 0;
            if (kb == nullptr || ib >= kIdxTopK) {
                v = ka[ia++];
            } else if (ia >= kIdxTopK) {
                v = kb[ib++];
            } else if (ka[ia] < kb[ib]) {
                v = ka[ia++];
            } else if (kb[ib] < ka[ia]) {
                v = kb[ib++];
            } else {
                v = ka[ia++]; ++ib;
            }
            if (v >= 0 && (u_cnt == 0u || out_p[u_cnt - 1u] != v)) {
                out_p[u_cnt++] = v;
            }
        }
        a.pair_union_cnt[tgid] = u_cnt;
    }
}

// ============================================================================
// UP1-P04: 1x8 (16H/TG, 8-SG, N_v=64/SG, 6,208 B SRAM <= 6,400 B, 0 B spill)
//   - rt2_batched_v3_short_verify_1x8 / rt2_batched_v3_short_verify_1x8_raw
// ============================================================================
static inline float p4_safe_rescale_alpha(float m_old, float m_new) {
    if (isnan(m_old) || isnan(m_new) || (isinf(m_old) && m_old > 0.0f)) return NAN;
    if (m_old == -INFINITY) return 0.0f;
    if (m_old == m_new) return 1.0f;
    return softmax_exp(m_old - m_new);
}

static inline float p4_safe_sink_weight(float sink_val, float m_run_val) {
    if (isnan(sink_val) || isnan(m_run_val)) return NAN;
    if (sink_val == -INFINITY) return 0.0f;
    if (m_run_val == -INFINITY) return (isinf(sink_val) && sink_val > 0.0f) ? NAN : 1.0f;
    return softmax_exp(sink_val - m_run_val);
}

struct P2VerifyShort1x8TgMem {
    int      sel[2][128];     // 1,024 B
    int      live[2][4];      //    32 B
    float    tile_m[8][16];   //   512 B
    float    tile_l[8][16];   //   512 B
    bfloat   p_hi[8][256];    // 4,096 B (aliased: tmask_sh[64] pre-loop, rope_cs/sn[32] post-loop!)
    uint64_t base_ptrs[4];    //    32 B
};
V41_STATIC_ASSERT(sizeof(P2VerifyShort1x8TgMem) == 6208u, "P2VerifyShort1x8TgMem must be exactly 6,208 B (<= 6,400 B)");

template <bool FUSE_EPI>
static inline void rt2_batched_v3_short_verify_1x8_impl(
    const device bfloat*             q,
    const device bfloat*             win_bf_all,
    const device bfloat*             pool_bf_all,
    const device uint*               topk_all,
    const device float*              sinks,
    const device float*              rope_cos,
    const device float*              rope_sin,
    const device uint64_t*           tree_mask_u64,
    device bfloat*                   out_all,
    constant V41VerifyV3ShortParams& prm,
    threadgroup P2VerifyShort1x8TgMem& tg,
    uint2                            tgid,
    uint                             sg,
    uint                             lane)
{
    constexpr int D = int(kHeadDim);
    constexpr int BK = 128;
    const uint hg = tgid.x;
    const uint qr = tgid.y;
    if (qr >= prm.total_q || hg >= 4u) return;

    uint b, qi, seq_off, R_b;
    p2_resolve_verify_qr(qr, prm.B, prm.R_uniform, prm.seq_offsets_ptr, prm.seq_lens_ptr, b, qi, seq_off, R_b);
    b = simd_broadcast_first(b);
    qi = simd_broadcast_first(qi);
    seq_off = simd_broadcast_first(seq_off);
    R_b = simd_broadcast_first(R_b);
    if (b >= prm.B || (prm.is_tree != 0u && qi >= kVerifyMaxTreeNodes)) return;

    const int W = int(prm.win_size);
    const int K = int(prm.topk_k);
    const int SLOTS = W + ((prm.ratio == 0u || K == 0) ? 0 : K);
    const float scale = prm.scale;

    const uint tid = sg * 32u + lane;
    const int head0 = int(hg) * 16;
    const int d0 = int(sg) * 64;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    const ulong pool_base_rows = (prm.union_base_ptr != nullptr)
        ? ulong(prm.union_base_ptr[b])
        : (ulong(b) * ulong(prm.max_u));
    const uint u_limit_raw = (prm.union_base_ptr != nullptr)
        ? (prm.union_base_ptr[b + 1u] - prm.union_base_ptr[b])
        : prm.max_u;
    const uint pool_lim = (prm.pool_bf_cap_rows != 0u)
        ? ((pool_base_rows < ulong(prm.pool_bf_cap_rows))
            ? min(u_limit_raw, uint(ulong(prm.pool_bf_cap_rows) - pool_base_rows))
            : 0u)
        : u_limit_raw;

    if (tid == 0u) {
        tg.base_ptrs[0] = reinterpret_cast<uint64_t>(win_bf_all + ulong(b) * ulong(prm.win_stride) * ulong(D));
        tg.base_ptrs[1] = reinterpret_cast<uint64_t>(pool_bf_all + pool_base_rows * ulong(D));
        tg.base_ptrs[2] = reinterpret_cast<uint64_t>(topk_all + ulong(qr) * ulong(K));
        tg.base_ptrs[3] = reinterpret_cast<uint64_t>(out_all + ulong(qr) * ulong(kNumHeads) * ulong(D));
    }

    threadgroup uint64_t* tmask_sh = reinterpret_cast<threadgroup uint64_t*>(&tg.p_hi[0][0]);
    if (prm.is_tree != 0u) {
        if (tid < min(R_b, kVerifyMaxTreeNodes)) {
            tmask_sh[tid] = tree_mask_u64[seq_off + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < uint(BK)) {
        const int slot = int(tid);
        int row = -1;
        if (slot < W) {
            const uint max_b = p2_eff_max_batch(prm.max_batch);
            const uint slot_id = get_slot_id(prm.active_slots_ptr, b);
            const uint win_prior = (prm.slot_pos_ptr != nullptr && slot_id < max_b)
                ? min(uint(max(0, prm.slot_pos_ptr[slot_id] + 1)), uint(W))
                : prm.prior_rows_uniform;
            const uint64_t tmask = (prm.is_tree != 0u)
                ? tmask_sh[qi]
                : ((qi >= 63u) ? ~uint64_t(0) : ((uint64_t(1) << (qi + 1u)) - uint64_t(1)));
            const uint pc_sw = (prm.is_tree != 0u) ? uint(popcount(tmask)) : (qi + 1u);
            const uint depth_r = (prm.is_tree != 0u)
                ? ((prm.tree_depth_ptr != nullptr) ? uint(prm.tree_depth_ptr[qr]) : ((pc_sw > 0u) ? (pc_sw - 1u) : 0u))
                : qi;
            const uint prior_start = (win_prior + depth_r >= uint(W)) ? (win_prior + depth_r - uint(W - 1)) : 0u;
            const uint n_prior_vis = (win_prior > prior_start) ? (win_prior - prior_start) : 0u;
            const uint n_anc_avail = (prm.is_tree != 0u) ? pc_sw : (depth_r + 1u);
            const uint n_new_vis = min(n_anc_avail, uint(W) - n_prior_vis);
            if (uint(slot) < n_prior_vis) {
                row = int(prior_start + uint(slot));
            } else if (uint(slot) < n_prior_vis + n_new_vis) {
                const uint k_anc = uint(slot) - n_prior_vis;
                if (prm.is_tree == 0u) {
                    row = int(win_prior + k_anc);
                } else {
                    uint64_t m = tmask;
                    for (uint s = 0u; s < k_anc; ++s) m &= (m - uint64_t(1));
                    if (m != 0ULL) row = int(win_prior + uint(ctz(m)));
                }
            }
        } else if (slot < SLOTS) {
            const uint idx = topk_all[ulong(qr) * ulong(K) + ulong(slot - W)];
            row = (idx < pool_lim) ? int(idx) : -1;
        }
        tg.sel[0][tid] = row;
        const bool any_live = simd_any(row >= 0);
        if (lane == 0u) tg.live[0][sg] = any_live ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 16, 32, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    using pv_pa_t = metal::remove_addrspace_t<decltype(pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>())>;
    using pv_pb_t = metal::remove_addrspace_t<decltype(pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>())>;
    auto o0 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<pv_pa_t, pv_pb_t, float>();
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    auto stage_pool = [&](int t, int buf_idx) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < SLOTS) {
                const device uint* topk_qr = reinterpret_cast<const device uint*>(tg.base_ptrs[2]);
                const uint idx = topk_qr[uint(slot - W)];
                row = (idx < pool_lim) ? int(idx) : -1;
            }
            tg.sel[buf_idx][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0u) tg.live[buf_idx][sg] = any_live ? 1 : 0;
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        if ((tg.live[buf][0] | tg.live[buf][1] | tg.live[buf][2] | tg.live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) stage_pool(t + 1, buf ^ 1);
            if (t + 1 < n_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 8; ++e) sc[e] = 0.0f;

        const int my_k0 = int(sg) * 16;
        if (my_k0 < tile_slots) {
            const device bfloat* kbase_u = reinterpret_cast<const device bfloat*>((t == 0) ? tg.base_ptrs[0] : tg.base_ptrs[1]);
            const int s0 = my_k0 + int(fm);
            const ulong off0 = ulong(max(tg.sel[buf][s0], 0)) * ulong(D);
            const ulong off1 = ulong(max(tg.sel[buf][s0 + 8], 0)) * ulong(D);
            _Pragma("clang loop unroll(disable)")
            for (short kk = 0; kk < D; kk += 32) {
                _Pragma("clang loop unroll(full)")
                for (short kh = 0; kh < 2; ++kh) {
                    const short kd = kk + kh * 16;
                    const device bfloat* qr0 = q + (ulong(qr) * ulong(kNumHeads) + ulong(head0 + int(fm))) * ulong(D) + ulong(kd + int(fn));
                    const vec<bfloat, 4> qv0 = *(const device vec<bfloat, 4>*)(qr0);
                    qa[kh * 8 + 0] = qv0.x; qa[kh * 8 + 1] = qv0.y; qa[kh * 8 + 2] = qv0.z; qa[kh * 8 + 3] = qv0.w;
                    const vec<bfloat, 4> qv1 = *(const device vec<bfloat, 4>*)(qr0 + 8 * D);
                    qa[kh * 8 + 4] = qv1.x; qa[kh * 8 + 5] = qv1.y; qa[kh * 8 + 6] = qv1.z; qa[kh * 8 + 7] = qv1.w;
                    const vec<bfloat, 4> kv0 = *(const device vec<bfloat, 4>*)(kbase_u + off0 + ulong(kd + int(fn)));
                    kb[kh * 8 + 0] = kv0.x; kb[kh * 8 + 1] = kv0.y; kb[kh * 8 + 2] = kv0.z; kb[kh * 8 + 3] = kv0.w;
                    const vec<bfloat, 4> kv1 = *(const device vec<bfloat, 4>*)(kbase_u + off1 + ulong(kd + int(fn)));
                    kb[kh * 8 + 4] = kv1.x; kb[kh * 8 + 5] = kv1.y; kb[kh * 8 + 6] = kv1.z; kb[kh * 8 + 7] = kv1.w;
                }
                qk_op.run(qa, kb, sc);
            }
        }

        uint ok_mask = 0u;
        for (short j = 0; j < 4; ++j) {
            if (my_k0 + int(fn) + int(j) < tile_slots && tg.sel[buf][my_k0 + int(fn) + int(j)] >= 0) {
                ok_mask |= (1u << uint(j));
            }
        }

        float m_loc[2] = {-INFINITY, -INFINITY};
        float l_loc[2] = {0.0f, 0.0f};
        for (uint i = 0u; i < 2u; ++i) {
            float rmx = -INFINITY;
            bool saw_nan = false;
            for (uint j = 0u; j < 4u; ++j) {
                if ((ok_mask & (1u << (j & 3u))) != 0u) {
                    const float s = float(sc[i * 4u + j]) * scale;
                    if (isnan(s)) saw_nan = true;
                    else rmx = max(rmx, s);
                }
            }
            uint sn = uint(saw_nan);
            sn |= simd_shuffle_xor(sn, ushort(1));
            sn |= simd_shuffle_xor(sn, ushort(8));
            rmx = max(rmx, simd_shuffle_xor(rmx, ushort(1)));
            rmx = max(rmx, simd_shuffle_xor(rmx, ushort(8)));
            if (sn != 0u) rmx = NAN;
            m_loc[i] = rmx;

            float rsum = 0.0f;
            vec<bfloat, 4> pv;
            for (uint j = 0u; j < 4u; ++j) {
                const bool valid = ((ok_mask & (1u << (j & 3u))) != 0u);
                const float p = (!valid) ? 0.0f
                    : (isnan(rmx) ? NAN
                    : ((rmx == -INFINITY) ? 0.0f : softmax_exp(float(sc[i * 4u + j]) * scale - rmx)));
                pv[j] = bfloat(p);
                rsum += p;
            }
            *(threadgroup vec<bfloat, 4>*)(&tg.p_hi[sg][lane * 8u + i * 4u]) = pv;
            rsum += simd_shuffle_xor(rsum, ushort(1));
            rsum += simd_shuffle_xor(rsum, ushort(8));
            l_loc[i] = rsum;
        }
        if ((lane & 9u) == 0u) {
            tg.tile_m[sg][fm]      = m_loc[0];
            tg.tile_m[sg][fm + 8]  = m_loc[1];
            tg.tile_l[sg][fm]      = l_loc[0];
            tg.tile_l[sg][fm + 8]  = l_loc[1];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) stage_pool(t + 1, buf ^ 1);

        float mnew[2] = {m_run[0], m_run[1]};
        bool m_nan[2] = {isnan(m_run[0]), isnan(m_run[1])};
        for (uint s = 0u; s < 8u; ++s) {
            const float tm0 = tg.tile_m[s][fm];
            const float tm1 = tg.tile_m[s][fm + 8];
            if (isnan(tm0)) m_nan[0] = true; else mnew[0] = max(mnew[0], tm0);
            if (isnan(tm1)) m_nan[1] = true; else mnew[1] = max(mnew[1], tm1);
        }
        if (m_nan[0]) mnew[0] = NAN;
        if (m_nan[1]) mnew[1] = NAN;

        float alpha[2];
        for (uint i = 0u; i < 2u; ++i) {
            alpha[i] = p4_safe_rescale_alpha(m_run[i], mnew[i]);
        }
        if (!simd_all(alpha[0] == 1.0f && alpha[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = alpha[(e >> 2) & 1];
                o0[e] *= f; o1[e] *= f;
            }
        }
        l_run[0] *= alpha[0];
        l_run[1] *= alpha[1];
        m_run[0] = mnew[0];
        m_run[1] = mnew[1];

        const int n_ks = (tile_slots + 15) / 16;
        auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto pb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        const device bfloat* vbase_u = reinterpret_cast<const device bfloat*>((t == 0) ? tg.base_ptrs[0] : tg.base_ptrs[1]);
        _Pragma("clang loop unroll(disable)")
        for (int s = 0; s < n_ks; ++s) {
            const float b0 = p4_safe_rescale_alpha(tg.tile_m[s][fm],     mnew[0]);
            const float b1 = p4_safe_rescale_alpha(tg.tile_m[s][fm + 8], mnew[1]);
            l_run[0] = fma(tg.tile_l[s][fm],     b0, l_run[0]);
            l_run[1] = fma(tg.tile_l[s][fm + 8], b1, l_run[1]);
            const vec<bfloat, 8> h = *(const threadgroup vec<bfloat, 8>*)(&tg.p_hi[s][lane * 8u]);
            for (short j = 0; j < 4; ++j) {
                pa[j]     = bfloat(float(h[j])     * b0);
                pa[4 + j] = bfloat(float(h[4 + j]) * b1);
            }
            const int k0 = s * 16 + int(fm);
            const device bfloat* v0 = vbase_u + ulong(max(tg.sel[buf][k0], 0)) * ulong(D) + ulong(d0 + int(fn));
            const device bfloat* v1 = vbase_u + ulong(max(tg.sel[buf][k0 + 8], 0)) * ulong(D) + ulong(d0 + int(fn));
            _Pragma("clang loop unroll(full)")
            for (short np = 0; np < 2; ++np) {
                _Pragma("clang loop unroll(full)")
                for (short tn = 0; tn < 2; ++tn) {
                    const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(v0 + np * 32 + tn * 16);
                    const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(v1 + np * 32 + tn * 16);
                    pb[tn * 8 + 0] = a0.x; pb[tn * 8 + 1] = a0.y; pb[tn * 8 + 2] = a0.z; pb[tn * 8 + 3] = a0.w;
                    pb[tn * 8 + 4] = a1.x; pb[tn * 8 + 5] = a1.y; pb[tn * 8 + 6] = a1.z; pb[tn * 8 + 7] = a1.w;
                }
                if (np == 0) pv_op.run(pa, pb, o0);
                else         pv_op.run(pa, pb, o1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float invs[2];
    for (short i = 0; i < 2; ++i) {
        const int head = head0 + int(fm) + int(i) * 8;
        const float denom = l_run[i] + p4_safe_sink_weight(sinks[head], m_run[i]);
        invs[i] = (denom == 0.0f) ? 0.0f : (1.0f / denom);
    }

    device bfloat* out = reinterpret_cast<device bfloat*>(tg.base_ptrs[3]);
    if (!FUSE_EPI) {
        for (short i = 0; i < 2; ++i) {
            const int head = head0 + int(fm) + int(i) * 8;
            const float inv = invs[i];
            device bfloat* orow = out + ulong(head) * ulong(D) + ulong(d0 + int(fn));
            for (short tn = 0; tn < 2; ++tn)
                for (short j = 0; j < 4; ++j) {
                    const short e = tn * 8 + i * 4 + j;
                    orow[0  + tn * 16 + j] = bfloat(o0[e] * inv);
                    orow[32 + tn * 16 + j] = bfloat(o1[e] * inv);
                }
        }
        return;
    }

    threadgroup float* rope_cs = reinterpret_cast<threadgroup float*>(&tg.p_hi[0][0]);
    threadgroup float* rope_sn = rope_cs + 32;
    if (tid < kRopePairs) {
        const uint max_b = p2_eff_max_batch(prm.max_batch);
        const uint slot_id = get_slot_id(prm.active_slots_ptr, b);
        const uint start_pos = (prm.slot_pos_ptr != nullptr && slot_id < max_b)
            ? uint(max(0, prm.slot_pos_ptr[slot_id] + 1))
            : prm.start_pos_uniform;
        const uint pc_ep = (prm.is_tree != 0u) ? uint(popcount(tree_mask_u64[qr])) : 0u;
        const uint depth_ep = (prm.is_tree != 0u)
            ? ((prm.tree_depth_ptr != nullptr) ? uint(prm.tree_depth_ptr[qr]) : ((pc_ep > 0u) ? (pc_ep - 1u) : 0u))
            : qi;
        const uint pos = start_pos + depth_ep;
        if (prm.rope_mode == kRopeModeInlineYarn || rope_sin == nullptr) {
            device const V41InlineRopeParams* rp = reinterpret_cast<device const V41InlineRopeParams*>(rope_cos);
            device const float* inv_f = (prm.use_10k_rope != 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
            float cs = 1.0f;
            const float sn = sincos(float(pos) * inv_f[tid], cs);
            rope_cs[tid] = cs;
            rope_sn[tid] = sn;
        } else {
            rope_cs[tid] = rope_cos[ulong(pos) * 32ul + ulong(tid)];
            rope_sn[tid] = rope_sin[ulong(pos) * 32ul + ulong(tid)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float buf_o[16];
    if (sg == 7u) {
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        p2_verify_emit_qtr<true>(head0, fm, fn, d0,      invs[0], invs[1], buf_o, rope_cs, rope_sn, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        p2_verify_emit_qtr<true>(head0, fm, fn, d0 + 32, invs[0], invs[1], buf_o, rope_cs, rope_sn, out);
    } else {
        for (short e = 0; e < 16; ++e) buf_o[e] = o0[e];
        p2_verify_emit_qtr<false>(head0, fm, fn, d0,      invs[0], invs[1], buf_o, rope_cs, rope_sn, out);
        for (short e = 0; e < 16; ++e) buf_o[e] = o1[e];
        p2_verify_emit_qtr<false>(head0, fm, fn, d0 + 32, invs[0], invs[1], buf_o, rope_cs, rope_sn, out);
    }
}

kernel void rt2_batched_v3_short_verify_1x8(
    const device bfloat*             q             [[buffer(0)]],
    const device bfloat*             win_bf_all    [[buffer(1)]],
    const device bfloat*             pool_bf_all   [[buffer(2)]],
    const device uint*               topk_all      [[buffer(3)]],
    const device float*              sinks         [[buffer(4)]],
    const device float*              rope_cos      [[buffer(5)]],
    const device float*              rope_sin      [[buffer(6)]],
    const device uint64_t*           tree_mask_u64 [[buffer(7)]],
    device bfloat*                   out_all       [[buffer(8)]],
    constant V41VerifyV3ShortParams& prm           [[buffer(9)]],
    uint2                            tgid          [[threadgroup_position_in_grid]],
    uint                             sg            [[simdgroup_index_in_threadgroup]],
    uint                             lane          [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyShort1x8TgMem tg;
    rt2_batched_v3_short_verify_1x8_impl<true>(q, win_bf_all, pool_bf_all, topk_all, sinks, rope_cos, rope_sin, tree_mask_u64, out_all, prm, tg, tgid, sg, lane);
}

kernel void rt2_batched_v3_short_verify_1x8_raw(
    const device bfloat*             q             [[buffer(0)]],
    const device bfloat*             win_bf_all    [[buffer(1)]],
    const device bfloat*             pool_bf_all   [[buffer(2)]],
    const device uint*               topk_all      [[buffer(3)]],
    const device float*              sinks         [[buffer(4)]],
    const device float*              rope_cos      [[buffer(5)]],
    const device float*              rope_sin      [[buffer(6)]],
    const device uint64_t*           tree_mask_u64 [[buffer(7)]],
    device bfloat*                   out_all       [[buffer(8)]],
    constant V41VerifyV3ShortParams& prm           [[buffer(9)]],
    uint2                            tgid          [[threadgroup_position_in_grid]],
    uint                             sg            [[simdgroup_index_in_threadgroup]],
    uint                             lane          [[thread_index_in_simdgroup]])
{
    threadgroup P2VerifyShort1x8TgMem tg;
    rt2_batched_v3_short_verify_1x8_impl<false>(q, win_bf_all, pool_bf_all, topk_all, sinks, rope_cos, rope_sin, tree_mask_u64, out_all, prm, tg, tgid, sg, lane);
}

// ============================================================================
// UP5-P2: Ragged U4 Prefix-Sum Plan, Scatter & 1D Flat Indirect Pool Unpack
// ============================================================================
kernel void up5_p2_verify_ragged_plan(
    constant Up5VerifyRaggedPlanArgs &p [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    device const uint32_t *cnts = reinterpret_cast<device const uint32_t *>(p.union_cnt_ptr);
    device uint32_t *offs = reinterpret_cast<device uint32_t *>(p.union_offsets_ptr);
    device uint32_t *ovf_flag = reinterpret_cast<device uint32_t *>(p.union_overflow_flag_ptr);
    device uint32_t *ind_pool = reinterpret_cast<device uint32_t *>(p.indirect_pool_args_ptr);
    device uint32_t *ind_u4fb = reinterpret_cast<device uint32_t *>(p.indirect_u4_fb_args_ptr);
    device uint32_t *ind_mb   = reinterpret_cast<device uint32_t *>(p.indirect_mb_args_ptr);
    device uint32_t *mb_rng   = reinterpret_cast<device uint32_t *>(p.mb_ranges_ptr);

    uint32_t total_u = 0u;
    offs[0] = 0u;
    for (uint32_t b = 0u; b < p.B; ++b) {
        total_u += cnts[b];
        offs[b + 1u] = total_u;
    }

    const uint32_t max_mb = min(p.max_microbatches, kUp5MaxRaggedMicrobatches);
    for (uint32_t m = 0u; m < max_mb; ++m) {
        ind_mb[m * 3u + 0u] = 0u;
        ind_mb[m * 3u + 1u] = 0u;
        ind_mb[m * 3u + 2u] = 0u;
        mb_rng[m * 2u + 0u] = 0u;
        mb_rng[m * 2u + 1u] = 0u;
    }

    if (total_u <= p.pool_cap_rows) {
        ovf_flag[0] = 0u;
        const uint32_t tgs = (total_u + 3u) >> 2;
        ind_pool[0] = tgs; ind_pool[1] = (tgs > 0u) ? 1u : 0u; ind_pool[2] = (tgs > 0u) ? 1u : 0u;
        ind_u4fb[0] = 0u;  ind_u4fb[1] = 0u; ind_u4fb[2] = 0u;
        if (max_mb > 0u) {
            mb_rng[0] = 0u; mb_rng[1] = p.B;
            ind_mb[0] = tgs; ind_mb[1] = (tgs > 0u) ? 1u : 0u; ind_mb[2] = (tgs > 0u) ? 1u : 0u;
        }
    } else {
        ovf_flag[0] = 1u;
        if (p.union_overflow_ptr != 0ULL) {
            device atomic_uint *ovf = reinterpret_cast<device atomic_uint *>(p.union_overflow_ptr);
            atomic_fetch_add_explicit(ovf, 1u, memory_order_relaxed);
        }
        ind_pool[0] = 0u; ind_pool[1] = 0u; ind_pool[2] = 0u;
        const uint32_t fb_tgs = (p.pool_cap_rows + 3u) >> 2;
        ind_u4fb[0] = fb_tgs; ind_u4fb[1] = (fb_tgs > 0u) ? 1u : 0u; ind_u4fb[2] = (fb_tgs > 0u) ? 1u : 0u;

        uint32_t cur_mb = 0u;
        uint32_t cur_start = 0u;
        uint32_t cur_sum = 0u;
        for (uint32_t b = 0u; b < p.B; ++b) {
            const uint32_t ub = cnts[b];
            if (cur_sum > 0u && cur_sum + ub > p.pool_cap_rows) {
                if (cur_mb < max_mb) {
                    const uint32_t btgs = (cur_sum + 3u) >> 2;
                    mb_rng[cur_mb * 2u + 0u] = cur_start;
                    mb_rng[cur_mb * 2u + 1u] = b - cur_start;
                    ind_mb[cur_mb * 3u + 0u] = btgs;
                    ind_mb[cur_mb * 3u + 1u] = 1u;
                    ind_mb[cur_mb * 3u + 2u] = 1u;
                }
                cur_mb += 1u;
                cur_start = b;
                cur_sum = ub;
            } else {
                cur_sum += ub;
            }
        }
        if (cur_sum > 0u && cur_mb < max_mb) {
            const uint32_t btgs = (cur_sum + 3u) >> 2;
            mb_rng[cur_mb * 2u + 0u] = cur_start;
            mb_rng[cur_mb * 2u + 1u] = p.B - cur_start;
            ind_mb[cur_mb * 3u + 0u] = btgs;
            ind_mb[cur_mb * 3u + 1u] = 1u;
            ind_mb[cur_mb * 3u + 2u] = 1u;
        }
    }
}

kernel void up5_p2_verify_ragged_scatter(
    constant Up5VerifyRaggedPlanArgs &p [[buffer(0)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (b >= p.B) return;
    device const uint32_t *ovf_flag = reinterpret_cast<device const uint32_t *>(p.union_overflow_flag_ptr);
    if (ovf_flag[0] != 0u) return;
    device const uint32_t *cnts = reinterpret_cast<device const uint32_t *>(p.union_cnt_ptr);
    device const uint32_t *offs = reinterpret_cast<device const uint32_t *>(p.union_offsets_ptr);
    const uint32_t u_b = cnts[b];
    const uint32_t u_off = offs[b];
    if (u_off + u_b > p.pool_cap_rows) return;
    device const int32_t  *src_k = reinterpret_cast<device const int32_t *>(p.scratch_k_ptr)
                                 + (size_t)b * (size_t)(2u * p.scratch_stride);
    device const uint64_t *src_m = reinterpret_cast<device const uint64_t *>(p.scratch_m_ptr)
                                 + (size_t)b * (size_t)(2u * p.scratch_stride);
    device int32_t  *dst_k = reinterpret_cast<device int32_t *>(p.union_idx_ptr) + (size_t)u_off;
    device uint64_t *dst_m = reinterpret_cast<device uint64_t *>(p.union_qmask_ptr) + (size_t)u_off;
    for (uint32_t i = tid; i < u_b; i += 256u) {
        dst_k[i] = src_k[i];
        dst_m[i] = src_m[i];
    }
}

kernel void up5_p2_verify_pool_unpack_flat1d(
    constant V41VerifyFusedUnpackArgs &a [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    device const uint32_t *offs = (a.union_offsets_ptr != nullptr) ? a.union_offsets_ptr : a.union_base_ptr;
    const uint cap_rows = (a.pool_cap_rows != 0u) ? a.pool_cap_rows : a.pool_bf_cap_rows;
    if (offs == nullptr || a.ratio == 0u || a.B == 0u) return;
    const uint total_u = offs[a.B];
    const uint g_ui = tgid * 4u + sg;
    if (g_ui >= total_u || (cap_rows != 0u && g_ui >= cap_rows)) return;

    uint lo = 0u, hi = a.B;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (offs[mid] <= g_ui) lo = mid;
        else hi = mid;
    }
    const uint b = lo;
    const uint max_b = p2_eff_max_batch(a.max_batch);
    const uint slot_id = get_slot_id(a.active_slots_ptr, b);
    if (slot_id >= max_b) return;

    const uint seq_off = (a.seq_offsets_ptr != nullptr) ? a.seq_offsets_ptr[b] : (b * a.R_uniform);
    const uint R_b = (a.seq_lens_ptr != nullptr) ? a.seq_lens_ptr[b] : a.R_uniform;
    const uint start_pos = (a.slot_pos_ptr != nullptr)
        ? uint(max(0, a.slot_pos_ptr[slot_id] + 1))
        : a.start_pos_uniform;
    const uint committed_pooled = start_pos / a.ratio;
    const uint vis_lim = (a.slot_pos_ptr != nullptr) ? ((start_pos + R_b) / a.ratio) : a.num_pooled_uniform;
    const int32_t raw_idx = a.union_idx_ptr[g_ui];
    const uint d0 = lane * 16u;
    device vec<bfloat, 4> *dst4 = reinterpret_cast<device vec<bfloat, 4> *>(
        a.out_pool_bf_ptr + (size_t)g_ui * (size_t)kHeadDim + d0);

    const bool is_staged = ((uint(raw_idx) & kUp5StagedKeyMask) == kUp5StagedKeyTag);
    if (raw_idx >= 0) {
        if (is_staged) {
            const uint rc = uint(raw_idx) & kUp5StagedKeyValMask;
            if (a.comp_new_stage_ptr != nullptr && rc < min(R_b, kVerifyMaxTreeNodes)) {
                const uint d_c = (a.tree_depth_ptr != nullptr) ? uint(a.tree_depth_ptr[seq_off + rc]) : rc;
                const uint abs_p = start_pos + d_c;
                if (((abs_p + 1u) % a.ratio) == 0u) {
                    const uint cp = abs_p / a.ratio;
                    if (cp >= committed_pooled && cp < vis_lim) {
                        device const uint8_t *src = a.comp_new_stage_ptr
                                                  + (size_t)(seq_off + rc) * (size_t)kCompRowBytes;
                        const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                        device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                        dst4[0] = p2_fp4x4_bf(sp[0], sc);
                        dst4[1] = p2_fp4x4_bf(sp[1], sc);
                        dst4[2] = p2_fp4x4_bf(sp[2], sc);
                        dst4[3] = p2_fp4x4_bf(sp[3], sc);
                        return;
                    }
                }
            }
        } else if (uint(raw_idx) < vis_lim && a.kv_src_idx < kNumKvSrcLayers && a.slab_shift < 32u) {
            const uint lpage = uint(raw_idx) >> 7;
            const uint off   = uint(raw_idx) & (kPageRows - 1u);
            if (lpage < kMaxPagesPerSeq) {
                const int32_t phys = a.page_table_ptr[((size_t)a.kv_src_idx * (size_t)max_b + (size_t)slot_id) * (size_t)kMaxPagesPerSeq + lpage];
                if (phys >= 0 && uint(phys) < a.n_pages_cap) {
                    const uint slab_id = (a.slab_shift == 0u) ? 0u : (uint(phys) >> a.slab_shift);
                    const uint in_slab = (a.slab_shift == 0u) ? uint(phys) : (uint(phys) & a.slab_mask);
                    if (slab_id < 16u && a.kv_slabs[slab_id] != nullptr) {
                        device const uint8_t *src = a.kv_slabs[slab_id]
                                                  + ((size_t)in_slab * (size_t)kPageRows + (size_t)off) * (size_t)kCompRowBytes;
                        const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                        device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                        dst4[0] = p2_fp4x4_bf(sp[0], sc);
                        dst4[1] = p2_fp4x4_bf(sp[1], sc);
                        dst4[2] = p2_fp4x4_bf(sp[2], sc);
                        dst4[3] = p2_fp4x4_bf(sp[3], sc);
                        return;
                    }
                }
            }
        }
    }
    dst4[0] = vec<bfloat, 4>(bfloat(0.0f));
    dst4[1] = vec<bfloat, 4>(bfloat(0.0f));
    dst4[2] = vec<bfloat, 4>(bfloat(0.0f));
    dst4[3] = vec<bfloat, 4>(bfloat(0.0f));
}

// ============================================================================
// UP7-P10 Wave 3: rt3_global_dedup_ttas (16 KiB TG pre-filter + TTAS + O(1) H5)
// ============================================================================
static inline uint rt3_hash_u32(uint x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

kernel void rt3_zero_u32(
    device uint32_t       *dst   [[buffer(0)]],
    constant uint32_t     &count [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        dst[gid] = 0u;
    }
}

kernel void rt3_global_dedup_insert_phys_ttas(
    constant V41VerifyGlobalDedupArgs &a [[buffer(0)]],
    uint  tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]])
{
    const uint b = tgid.x;
    if (b >= a.B || a.ratio == 0u || a.max_batch == 0u || a.epoch == 0u || a.epoch > 15u) return;

    const uint slot_id = get_slot_id(a.active_slots_ptr, b);
    if (slot_id >= a.max_batch || a.kv_src_idx >= kNumKvSrcLayers) return;

    const uint seq_off = (a.seq_offsets_ptr != nullptr) ? a.seq_offsets_ptr[b] : (b * a.R_uniform);
    const uint R_b = (a.seq_lens_ptr != nullptr) ? a.seq_lens_ptr[b] : a.R_uniform;
    const uint start_pos = (a.slot_pos_ptr != nullptr)
        ? uint(max(0, a.slot_pos_ptr[slot_id] + 1))
        : a.start_pos_uniform;
    const uint num_pooled = (a.slot_pos_ptr != nullptr)
        ? ((start_pos + R_b) / a.ratio)
        : a.num_pooled_uniform;
    const uint committed_pooled = start_pos / a.ratio;
    const uint ep_bits = a.epoch << 28u;
    const uint max_probes = min(a.ht_mask + 1u, 64u);
    const size_t pt_base = ((size_t)a.kv_src_idx * (size_t)a.max_batch + (size_t)slot_id)
                         * (size_t)kMaxPagesPerSeq;

    // 16.000 KiB TG SRAM intra-sequence pre-filter (benign overflow falls through to TTAS)
    threadgroup atomic_uint tg_seen[4096];
    for (uint i = tid; i < 4096u; i += 256u) {
        atomic_store_explicit(&tg_seen[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device atomic_uint *ht_key_a = reinterpret_cast<device atomic_uint *>(a.ht_key_ptr);
    device atomic_uint *global_cnt_a = reinterpret_cast<device atomic_uint *>(a.global_cnt_ptr);
    device atomic_uint *ovf_flag_a = reinterpret_cast<device atomic_uint *>(a.ovf_flag_ptr);

    const uint n_entries = R_b * kIdxTopK;
    for (uint ei = tid; ei < n_entries; ei += 256u) {
        const uint qi = ei >> 9;
        const uint qr = seq_off + qi;
        const int32_t raw = a.topk_in_ptr[qr * kIdxTopK + (ei & 511u)];
        if (raw < 0) continue;
        const uint depth_r = (a.tree_depth_ptr != nullptr) ? uint(a.tree_depth_ptr[qr]) : qi;
        const uint vis_lim = min((start_pos + depth_r + 1u) / a.ratio, num_pooled);
        if (uint(raw) >= vis_lim) continue;
        if (uint(raw) >= committed_pooled) continue;

        const uint lpage = uint(raw) >> 7;
        if (lpage >= kMaxPagesPerSeq) continue;
        const int32_t phys = a.page_table_ptr[pt_base + lpage];
        if (phys < 0 || uint(phys) >= a.n_pages_cap) continue;

        const uint phys_key = (uint(phys) << 7u) | (uint(raw) & 127u);
        if (phys_key >= (1u << 28u)) {
            atomic_store_explicit(&ovf_flag_a[a.idx_ord], 1u, memory_order_relaxed);
            continue;
        }
        const uint tagged = ep_bits | phys_key;

        const uint h_base = rt3_hash_u32(phys_key);
        const uint h_tg = h_base & 4095u;
        const uint prev_tg = atomic_load_explicit(&tg_seen[h_tg], memory_order_relaxed);
        if (prev_tg == tagged) continue;
        if (prev_tg == 0u) {
            uint exp_tg = 0u;
            if (!atomic_compare_exchange_weak_explicit(
                    &tg_seen[h_tg], &exp_tg, tagged,
                    memory_order_relaxed, memory_order_relaxed) && exp_tg == tagged) {
                continue;
            }
        }

        bool inserted = false;
        uint h = h_base & a.ht_mask;
        for (uint p = 0u; p < max_probes; ++p) {
            uint cur = atomic_load_explicit(&ht_key_a[h], memory_order_relaxed);
            if (cur == tagged) {
                inserted = true;
                break;
            }
            while ((cur >> 28u) != a.epoch) {
                uint expected = cur;
                if (atomic_compare_exchange_weak_explicit(
                        &ht_key_a[h], &expected, tagged,
                        memory_order_relaxed, memory_order_relaxed)) {
                    const uint uid = atomic_fetch_add_explicit(
                        &global_cnt_a[a.idx_ord], 1u, memory_order_relaxed);
                    if (uid < a.comm_cap) {
                        a.union_phys_key_ptr[uid] = phys_key;
                        a.ht_val_ptr[h] = uid;
                    } else {
                        a.ht_val_ptr[h] = 0xFFFFFFFFu;
                        atomic_store_explicit(&ovf_flag_a[a.idx_ord], 1u, memory_order_relaxed);
                    }
                    inserted = true;
                    break;
                }
                if (expected == tagged) {
                    inserted = true;
                    break;
                }
                cur = expected;
            }
            if (inserted) {
                break;
            }
            h = (h + 1u) & a.ht_mask;
        }
        if (!inserted) {
            atomic_store_explicit(&ovf_flag_a[a.idx_ord], 1u, memory_order_relaxed);
        }
    }
}

kernel void rt3_remap_global(
    constant V41VerifyGlobalDedupArgs &a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total_entries = a.total_q * kIdxTopK;
    if (gid >= total_entries) return;

    const uint qr = gid >> 9;
    uint b, qi, seq_off, R_b;
    p2_resolve_verify_qr(qr, a.B, a.R_uniform, a.seq_offsets_ptr, a.seq_lens_ptr, b, qi, seq_off, R_b);
    if (b >= a.B || a.ratio == 0u || a.max_batch == 0u) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const int32_t raw = a.topk_in_ptr[gid];
    if (raw < 0) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const uint slot_id = get_slot_id(a.active_slots_ptr, b);
    if (slot_id >= a.max_batch || a.kv_src_idx >= kNumKvSrcLayers) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const uint start_pos = (a.slot_pos_ptr != nullptr)
        ? uint(max(0, a.slot_pos_ptr[slot_id] + 1))
        : a.start_pos_uniform;
    const uint depth_r = (a.tree_depth_ptr != nullptr) ? uint(a.tree_depth_ptr[qr]) : qi;
    const uint num_pooled = (a.slot_pos_ptr != nullptr)
        ? ((start_pos + R_b) / a.ratio)
        : a.num_pooled_uniform;
    const uint vis_lim = min((start_pos + depth_r + 1u) / a.ratio, num_pooled);
    if (uint(raw) >= vis_lim) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    const uint committed_pooled = start_pos / a.ratio;
    if (uint(raw) >= committed_pooled) {
        if (a.comp_new_stage_ptr == nullptr || a.staged_head == 0u) {
            a.out_topk_ptr[gid] = 0xFFFFFFFFu;
            return;
        }
        const uint abs_p = (a.ratio == 2u) ? (uint(raw) * 2u + 1u) : uint(raw);
        uint r_cand = R_b;
        if (a.tree_anc_mask_ptr != nullptr && a.tree_depth_ptr != nullptr) {
            const uint64_t anc = a.tree_anc_mask_ptr[qr];
            const uint r_lim = min(R_b, kVerifyMaxTreeNodes);
            for (uint cand = 0u; cand < r_lim; ++cand) {
                if (((anc >> cand) & 1ULL) != 0ULL &&
                    (start_pos + uint(a.tree_depth_ptr[seq_off + cand])) == abs_p) {
                    r_cand = cand;
                    break;
                }
            }
        } else {
            r_cand = (abs_p >= start_pos) ? (abs_p - start_pos) : R_b;
        }
        const uint m_row = seq_off + r_cand;
        a.out_topk_ptr[gid] = (r_cand < R_b && m_row < a.staged_head) ? m_row : 0xFFFFFFFFu;
        return;
    }

    const uint lpage = uint(raw) >> 7;
    if (lpage >= kMaxPagesPerSeq) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }
    const size_t pt_base = ((size_t)a.kv_src_idx * (size_t)a.max_batch + (size_t)slot_id)
                         * (size_t)kMaxPagesPerSeq;
    const int32_t phys = a.page_table_ptr[pt_base + lpage];
    if (phys < 0 || uint(phys) >= a.n_pages_cap) {
        a.out_topk_ptr[gid] = 0xFFFFFFFFu;
        return;
    }

    device atomic_uint *ht_key_a = reinterpret_cast<device atomic_uint *>(a.ht_key_ptr);
    const uint phys_key = (uint(phys) << 7u) | (uint(raw) & 127u);
    const uint tagged = (a.epoch << 28u) | phys_key;
    const uint max_probes = min(a.ht_mask + 1u, 64u);
    uint h = rt3_hash_u32(phys_key) & a.ht_mask;
    for (uint p = 0u; p < max_probes; ++p) {
        const uint cur = atomic_load_explicit(&ht_key_a[h], memory_order_relaxed);
        if (cur == tagged) {
            const uint uid = a.ht_val_ptr[h];
            a.out_topk_ptr[gid] = (uid < a.comm_cap) ? (a.staged_head + uid) : 0xFFFFFFFFu;
            return;
        }
        if ((cur >> 28u) != a.epoch) break;
        h = (h + 1u) & a.ht_mask;
    }
    a.out_topk_ptr[gid] = 0xFFFFFFFFu;
}

kernel void rt3_unpack_global_persistent(
    constant V41VerifyGlobalDedupArgs &a [[buffer(0)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  n_tg [[threadgroups_per_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    device atomic_uint *global_cnt_a = reinterpret_cast<device atomic_uint *>(a.global_cnt_ptr);
    const uint u_comm = min(
        atomic_load_explicit(&global_cnt_a[a.idx_ord], memory_order_relaxed),
        a.comm_cap);
    const uint total_rows = a.staged_head + u_comm;
    const uint d0 = lane * 16u;
    const uint stride = max(1u, n_tg) * 4u;

    for (uint row = tgid * 4u + sg; row < total_rows; row += stride) {
        device vec<bfloat, 4> *dst4 = reinterpret_cast<device vec<bfloat, 4> *>(
            a.out_pool_bf_ptr + (size_t)row * (size_t)kHeadDim + d0);

        if (row < a.staged_head) {
            if (a.comp_new_stage_ptr != nullptr && row < a.total_q) {
                device const uint8_t *src = a.comp_new_stage_ptr + (size_t)row * (size_t)kCompRowBytes;
                const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                dst4[0] = p2_fp4x4_bf(sp[0], sc);
                dst4[1] = p2_fp4x4_bf(sp[1], sc);
                dst4[2] = p2_fp4x4_bf(sp[2], sc);
                dst4[3] = p2_fp4x4_bf(sp[3], sc);
            } else {
                dst4[0] = vec<bfloat, 4>(bfloat(0.0f));
                dst4[1] = vec<bfloat, 4>(bfloat(0.0f));
                dst4[2] = vec<bfloat, 4>(bfloat(0.0f));
                dst4[3] = vec<bfloat, 4>(bfloat(0.0f));
            }
            continue;
        }

        const uint phys_key = a.union_phys_key_ptr[row - a.staged_head];
        const uint phys = phys_key >> 7u;
        const uint off  = phys_key & (kPageRows - 1u);
        if (phys < a.n_pages_cap && a.slab_shift < 32u) {
            const uint slab_id = (a.slab_shift == 0u) ? 0u : (phys >> a.slab_shift);
            const uint in_slab = (a.slab_shift == 0u) ? phys : (phys & a.slab_mask);
            if (slab_id < 16u && a.kv_slabs[slab_id] != nullptr) {
                device const uint8_t *src = a.kv_slabs[slab_id]
                                          + ((size_t)in_slab * (size_t)kPageRows + (size_t)off) * (size_t)kCompRowBytes;
                const float sc = v41_e4m3fn_to_f32(src[256u + lane]);
                device const ushort *sp = reinterpret_cast<device const ushort *>(src + (d0 >> 1));
                dst4[0] = p2_fp4x4_bf(sp[0], sc);
                dst4[1] = p2_fp4x4_bf(sp[1], sc);
                dst4[2] = p2_fp4x4_bf(sp[2], sc);
                dst4[3] = p2_fp4x4_bf(sp[3], sc);
                continue;
            }
        }
        dst4[0] = vec<bfloat, 4>(bfloat(0.0f));
        dst4[1] = vec<bfloat, 4>(bfloat(0.0f));
        dst4[2] = vec<bfloat, 4>(bfloat(0.0f));
        dst4[3] = vec<bfloat, 4>(bfloat(0.0f));
    }
}
