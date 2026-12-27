// SPDX-License-Identifier: MIT
// Pillar 4: Full Native 2D [32, 32] MXFP8 Dense Suite & Sole Q-RoPE Owner (ALL B=1..8192)
// Target: Apple M5 Ultra (applegpu_g17d), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)
//
// Mandatory v3 Pillar 4 Invariants:
//   1. True 2D [ceil(N/32), ceil(K/32)] UE8M0 scales (ZERO 32x scale repeat bloat).
//   2. Overflow-safe & FTZ-safe *256-first / *128-at-sc0 IEEE-754 ALU decoders (ZERO libm VGPR spill!
//      100% exact sc in [10..246], 0 sign-wrap at sc>=248, 0 0*Inf=NaN at sc>=247, 0 FTZ at sc==0).
//   3. 3-regime live-proven suite:
//        - B=1..3:    N4_4SG_Coalesced256B (ZERO 16 KB Xs tgmem!), wo_b hybrid N32_8SG,
//                     wq_b KS=1 + fused pre-RoPE bf16 + layer-specific Q-RoPE (10K L0..1 / 40K YaRN L2..39).
//        - B=4..256:  BM=32/64 + Split-K (SK=1,2,4) NAX (wq_a+wkv BM=32 SK=4, wo_b BM=64 SK=2,
//                     wq_b/wo_a/shared BM=64 SK=1 at B=256).
//        - M>=512:    BM=64, mandatory 16 KB tg_pool coalesced bf16 epilogue (NEVER get_multidimensional_index
//                     scatter-store!), runtime-M-guarded wo_a (0 OOB at M=1,37,255,2048), mandatory pre-RoPE
//                     bf16 round in wq_b+RoPE (sole Q-RoPE owner for ALL B=1..8192!).
//   4. Strict float accumulation (#4603), non-const device bfloat NAX operands (MPPTensorOpsMatMul2dImpl:4385),
//      mandatory matmul2d_descriptor::mode::multiply_accumulate.

#ifndef V41_ABI_PRELOADED
#include "../include/v41_metal41_abi.h"
#endif

#ifndef V41_OCP_MX_COMMON_PRELOADED
#include "../include/v41_ocp_mx_common.h"
#endif

#ifndef V41_DENSE_GEO4T_PRELOADED
#include "../codecs/dense_geo4t_pack.h"
#endif

#ifndef V41_P4_DISPATCH_PRELOADED
#include "../dense/dense_mxfp8_dispatch.h"
#endif

#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// DEV-02: Zero-overhead compile-time specialization for E4M3FN NaN weight checks in hot NAX loops.
// Validated finite-weight PSOs specialize kP4CheckWeightNan = false (eliminating 24 integer ALU ops
// per 32-weight group); NaN-audit PSOs specialize kP4CheckWeightNan = true.
// k_p4_audit_all_fp8_pairs does NOT depend on this constant and always audits all 65,536 pairs.
constant bool kP4CheckWeightNan [[function_constant(0)]];
constant bool kP4FastSc10To246  [[function_constant(6)]];

// ============================================================================
// 1. OVERFLOW-SAFE & FTZ-SAFE E4M3FN x UE8M0 DECODERS (ZERO libm VGPR SPILL!)
// ============================================================================

// Exact act_quant (E4M3FN, 32-element group, UE8M0 scale, clamped [-126, 127], activation.py:27 sign())
static inline int p4_act_scale_exp(float amax) {
    return v41_act_scale_exp(amax);
}

static inline float p4_act_scale_fn(float amax) {
    return v41_act_scale_f32(amax);
}

static inline bfloat p4_act_quant_bf16_exp(float x, int e) {
    const int ce = clamp(e, -126, 127);
    const float s = as_type<float>(uint(ce + 127) << 23);
    return bfloat(v41_round_e4m3_act_quant_exp(x, ce, s));
}

static inline bfloat p4_act_quant_bf16(float x, float s) {
    return bfloat(v41_round_e4m3_act_quant(x, s));
}

// Bit-exact IEEE-754 RNE BF16 bit-pattern for low scales sc in [0..9] (ZERO hardware FTZ even on subnormals!
// Returns ushort so NaN-masking selects stay in integer ALU instead of AGX3 bfloat fselect FTZ!)
// Input `f` carries the exact E4M3FN value * 2^-8 (from half2 bit-shift).
static inline ushort p4_scale_low_to_bf16_u16_exact(float f, uchar sc) {
    // Scale by 2^(sc + 24 - 119) = 2^(sc - 95): guarantees f_hi = ev * 2^(sc - 127 + 24) >= 2^-112 (always normal FP32!)
    const float f_hi = f * as_type<float>(uint(sc + 32u) << 23);
    const uint u = as_type<uint>(f_hi);
    const uint sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) return ushort(sign16);
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return ushort(sign16 | (uint(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp; // 1..8 produce subnormal (or round to min normal), >=9 underflows to +-0
    if (shift >= 9) return ushort(sign16);
    const uint sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint q = sig8 >> uint(shift);
    const uint rem = sig8 & ((1u << uint(shift)) - 1u);
    const uint half_bit = 1u << uint(shift - 1);
    const uint inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(sign16 | (q + inc));
}

// Compute overflow-safe & FTZ-safe (pre_mul, scale_mul) ONCE per 32-element group in pure IEEE-754 ALU:
//   - sc in [10..246]:  pre = 1.0f,   scale = 2^(sc - 119)  [100% normal BF16, ZERO FTZ, ZERO sign-wrap, ZERO 0*Inf=NaN]
//   - sc in [247..254]: pre = 256.0f, scale = 2^(sc - 127)  [normal FP32, *256 first -> 0*finite=0, ZERO wrap]
//   - sc in [0..9]:     exact bit-level RNE BF16 subnormal handler (p4_scale_low_to_bf16_exact) / *128-at-sc0 for GEMV FMA
//   - sc == 255:        pre = 1.0f,   scale = NAN
static inline void p4_ue8m0_edge_factors(uchar sc, thread float& pre, thread float& scale) {
    if (sc == 0u) {
        pre = 128.0f;
        scale = as_type<float>(1u << 23); // 2^-126 normal FP32 (immune to GPU FTZ)
    } else if (sc == 255u) {
        pre = 1.0f;
        scale = NAN;
    } else {
        pre = 256.0f;
        scale = as_type<float>(uint(sc) << 23); // 2^(sc-127) normal finite FP32 for sc in [247..254]
    }
}

// Branchless 2-op SWAR check: non-zero iff any of the 4 E4M3FN bytes in `p` is 0x7F or 0xFF (NaN).
static inline uint p4_has_e4m3_nan_x4(uint p) {
    return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

// Fast inner-loop x4 decoder when scale = 2^(sc-119) is already validated in sc in [10..246]
static inline void p4_decode_fp8_x4_fast(uint p, float scale, thread bfloat* out) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    out[0] = bfloat(f02.x * scale);
    out[1] = bfloat(f13.x * scale);
    out[2] = bfloat(f02.y * scale);
    out[3] = bfloat(f13.y * scale);
    if (__builtin_expect(p4_has_e4m3_nan_x4(p) != 0u, 0)) {
        if ((p & 0x7Fu) == 0x7Fu)          out[0] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 8) & 0x7Fu) == 0x7Fu)   out[1] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 16) & 0x7Fu) == 0x7Fu)  out[2] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 24) & 0x7Fu) == 0x7Fu)  out[3] = as_type<bfloat>(ushort(0x7FC0u));
    }
}

// Overflow/FTZ-safe x4 decoder for boundary scales sc in [0..9], [247..255], or E4M3FN NaN bytes
static inline void p4_decode_fp8_x4_edge(uint p, uchar sc, thread bfloat* out) {
    if (sc == 255u) {
        const bfloat qnan = as_type<bfloat>(ushort(0x7FC0u));
        out[0] = qnan; out[1] = qnan; out[2] = qnan; out[3] = qnan;
        return;
    }
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    if (sc < 10u) {
        const ushort u0 = ((p & 0x7Fu) == 0x7Fu)         ? ushort(0x7FC0u) : p4_scale_low_to_bf16_u16_exact(f02.x, sc);
        const ushort u1 = (((p >> 8) & 0x7Fu) == 0x7Fu)  ? ushort(0x7FC0u) : p4_scale_low_to_bf16_u16_exact(f13.x, sc);
        const ushort u2 = (((p >> 16) & 0x7Fu) == 0x7Fu) ? ushort(0x7FC0u) : p4_scale_low_to_bf16_u16_exact(f02.y, sc);
        const ushort u3 = (((p >> 24) & 0x7Fu) == 0x7Fu) ? ushort(0x7FC0u) : p4_scale_low_to_bf16_u16_exact(f13.y, sc);
        out[0] = as_type<bfloat>(u0);
        out[1] = as_type<bfloat>(u1);
        out[2] = as_type<bfloat>(u2);
        out[3] = as_type<bfloat>(u3);
        return;
    } else if (sc <= 246u) {
        const float scale = as_type<float>(uint(sc + 8u) << 23);
        out[0] = bfloat(f02.x * scale);
        out[1] = bfloat(f13.x * scale);
        out[2] = bfloat(f02.y * scale);
        out[3] = bfloat(f13.y * scale);
    } else {
        float pre, scale;
        p4_ue8m0_edge_factors(sc, pre, scale);
        const float2 v02 = (f02 * pre) * scale;
        const float2 v13 = (f13 * pre) * scale;
        out[0] = bfloat(v02.x);
        out[1] = bfloat(v13.x);
        out[2] = bfloat(v02.y);
        out[3] = bfloat(v13.y);
    }
    if (p4_has_e4m3_nan_x4(p) != 0u) {
        if ((p & 0x7Fu) == 0x7Fu)          out[0] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 8) & 0x7Fu) == 0x7Fu)   out[1] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 16) & 0x7Fu) == 0x7Fu)  out[2] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 24) & 0x7Fu) == 0x7Fu)  out[3] = as_type<bfloat>(ushort(0x7FC0u));
    }
}

// Decode 32 consecutive FP8 weights (2 x uint4) into threadgroup bfloat[32] with ONE hoisted scale check
// (plus compile-time-specialized NaN check when kP4CheckWeightNan=true) and vectorized uint4 tgmem stores!
// Unrolled explicitly on v0.x..v1.w (RT2-D3-21: removes ps[8] alloca [8 x i32], phi, and br_cond!).
static inline void p4_decode_fp8_32_to_tg(uint4 v0, uint4 v1, uchar sc, threadgroup bfloat* dst) {
    threadgroup packed_bfloat4* dst4 = reinterpret_cast<threadgroup packed_bfloat4*>(dst);
    bool fast_ok = kP4FastSc10To246 || (sc >= 10u && sc <= 246u);
    if (kP4CheckWeightNan) {
        const uint nan_any = p4_has_e4m3_nan_x4(v0.x) | p4_has_e4m3_nan_x4(v0.y)
                           | p4_has_e4m3_nan_x4(v0.z) | p4_has_e4m3_nan_x4(v0.w)
                           | p4_has_e4m3_nan_x4(v1.x) | p4_has_e4m3_nan_x4(v1.y)
                           | p4_has_e4m3_nan_x4(v1.z) | p4_has_e4m3_nan_x4(v1.w);
        fast_ok = fast_ok && (nan_any == 0u);
    }
    if (__builtin_expect(fast_ok, 1)) {
        const float scale = as_type<float>(uint(sc + 8u) << 23);
        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(dst);
        auto pack_pair = [&](uint p0, uint p1) -> uint4 {
            const float2 a02 = float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))) * scale;
            const uint q0 = p0 >> 8;
            const float2 a13 = float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))) * scale;
            const float2 b02 = float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))) * scale;
            const uint q1 = p1 >> 8;
            const float2 b13 = float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))) * scale;
            return uint4(
                as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))),
                as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
        };
        dst_u4[0] = pack_pair(v0.x, v0.y);
        dst_u4[1] = pack_pair(v0.z, v0.w);
        dst_u4[2] = pack_pair(v1.x, v1.y);
        dst_u4[3] = pack_pair(v1.z, v1.w);
    } else {
        // Cold boundary path (sc in [0..9], [247..255], or E4M3FN NaN): explicit scalar calls, zero alloca!
        bfloat tmp[4];
        p4_decode_fp8_x4_edge(v0.x, sc, tmp); dst4[0] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v0.y, sc, tmp); dst4[1] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v0.z, sc, tmp); dst4[2] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v0.w, sc, tmp); dst4[3] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v1.x, sc, tmp); dst4[4] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v1.y, sc, tmp); dst4[5] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v1.z, sc, tmp); dst4[6] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(v1.w, sc, tmp); dst4[7] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}

// Decode 16 consecutive FP8 weights (1 x uint4) into threadgroup bfloat[16] for NSG=8 (256 thr) BM=128 NAX kernels!
static inline void p4_decode_fp8_16_to_tg(uint4 wv, uchar sc, threadgroup bfloat* dst) {
    threadgroup packed_bfloat4* dst4 = reinterpret_cast<threadgroup packed_bfloat4*>(dst);
    bool fast_ok = kP4FastSc10To246 || (sc >= 10u && sc <= 246u);
    if (kP4CheckWeightNan) {
        const uint nan_any = p4_has_e4m3_nan_x4(wv.x) | p4_has_e4m3_nan_x4(wv.y)
                           | p4_has_e4m3_nan_x4(wv.z) | p4_has_e4m3_nan_x4(wv.w);
        fast_ok = fast_ok && (nan_any == 0u);
    }
    if (__builtin_expect(fast_ok, 1)) {
        const float scale = as_type<float>(uint(sc + 8u) << 23);
        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(dst);
        auto pack_pair = [&](uint p0, uint p1) -> uint4 {
            const float2 a02 = float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))) * scale;
            const uint q0 = p0 >> 8;
            const float2 a13 = float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))) * scale;
            const float2 b02 = float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))) * scale;
            const uint q1 = p1 >> 8;
            const float2 b13 = float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))) * scale;
            return uint4(
                as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))),
                as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
        };
        dst_u4[0] = pack_pair(wv.x, wv.y);
        dst_u4[1] = pack_pair(wv.z, wv.w);
    } else {
        bfloat tmp[4];
        p4_decode_fp8_x4_edge(wv.x, sc, tmp); dst4[0] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(wv.y, sc, tmp); dst4[1] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(wv.z, sc, tmp); dst4[2] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        p4_decode_fp8_x4_edge(wv.w, sc, tmp); dst4[3] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}

// Fast 4-element FP8 raw decode (carries exact 2^-8 factor from half2 bit-pattern) for decode-once multi-row GEMVs.
static inline float4 p4_decode_fp8_x4_raw_f32(uint p) {
    if (kP4CheckWeightNan && __builtin_expect(p4_has_e4m3_nan_x4(p), 0)) {
        return float4(NAN);
    }
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    return float4(f02.x, f13.x, f02.y, f13.y);
}

static inline float p4_dot4_exact(float4 w, float4 x) {
    return fma(w.w, x.w, fma(w.z, x.z, fma(w.y, x.y, w.x * x.x)));
}

// Fast 4-element FP8 raw dot product (carries exact 2^-8 factor from half2 bit-pattern).
// When kP4CheckWeightNan is specialized true (V41_P4_CHECK_WEIGHT_NAN=1), also detects E4M3FN NaN (0x7F/0xFF).
// When false (default), upload_mxfp8_weight enforces mandatory load-time SWAR NaN validation (0x7F/0xFF rejected).
static inline float p4_dot_fp8_x4_raw(uint p, float4 x) {
    if (kP4CheckWeightNan && __builtin_expect(p4_has_e4m3_nan_x4(p), 0)) {
        return NAN;
    }
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    return fma(f13.y, x.w, fma(f02.y, x.z, fma(f13.x, x.y, f02.x * x.x)));
}

// Overflow-safe & FTZ-safe UE8M0 group scale FMA in pure ALU (ZERO libm call!)
static inline float p4_fma_ue8m0_safe(float d, uchar sc, float acc) {
    if (kP4FastSc10To246) {
        return fma(d, as_type<float>(uint(sc + 8u) << 23), acc);
    }
    if (__builtin_expect(sc >= 1u && sc <= 246u, 1)) {
        return fma(d, as_type<float>(uint(sc + 8u) << 23), acc);
    }
    float pre, scale;
    p4_ue8m0_edge_factors(sc, pre, scale);
    return fma(d * pre, scale, acc);
}

// UP6-P5: B=1..4 register-decode FP8 activation x FP8 weight raw dot (0 B TGMem, 0 libm!).
// Both operands carry exact 2^-8 factor from half2 shift -> product carries 2^-16.
static inline float p4_dot_fp8_x4_fp8act_reg(uint pw, uint px) {
    if (__builtin_expect(p4_has_e4m3_nan_x4(px) || (kP4CheckWeightNan && p4_has_e4m3_nan_x4(pw)), 0)) {
        return NAN;
    }
    const float2 w02 = float2(as_type<half2>(((pw & 0x00800080u) << 8) | ((pw & 0x007F007Fu) << 7)));
    const uint qw = pw >> 8;
    const float2 w13 = float2(as_type<half2>(((qw & 0x00800080u) << 8) | ((qw & 0x007F007Fu) << 7)));
    const float2 x02 = float2(as_type<half2>(((px & 0x00800080u) << 8) | ((px & 0x007F007Fu) << 7)));
    const uint qx = px >> 8;
    const float2 x13 = float2(as_type<half2>(((qx & 0x00800080u) << 8) | ((qx & 0x007F007Fu) << 7)));
    return fma(w13.y, x13.y, fma(w02.y, x02.y, fma(w13.x, x13.x, w02.x * x02.x)));
}

// Overflow-safe & FTZ-safe paired UE8M0 (w, x) scale FMA for d_raw = dot * 2^-16.
static inline float p4_fma_ue8m0_pair_safe(float d_raw, uchar sc_w, uchar sc_x, float acc) {
    if (__builtin_expect(sc_w == 255u || sc_x == 255u, 0)) return NAN;
    const int exp_biased = int(sc_w) + int(sc_x) - 111; // (sc_w + sc_x - 238) + 127
    if (__builtin_expect(sc_w >= 1u && sc_x >= 1u && exp_biased >= 1 && exp_biased <= 254, 1)) {
        return fma(d_raw, as_type<float>(uint(exp_biased) << 23), acc);
    }
    float pw, sw, px, sx;
    p4_ue8m0_edge_factors(sc_w, pw, sw);
    p4_ue8m0_edge_factors(sc_x, px, sx);
    return acc + ((((d_raw * pw) * px) * sw) * sx);
}

// L2/SLC-friendly grouped threadgroup swizzle with serpentine traversal (UP1-P03 / RT2-D5).
// Optional kP4SwizzleFlagMortonZ selects exact bijective 8x8 super-tile Morton-Z decode
// via Metal 4.1 hardware `metal::deinterleave` for W0-3 cold-SLC A/B testing.
constant constexpr uint32_t kP4SwizzleFlagMortonZ = 2u;

static inline uint2 p4_swizzle_tgid(uint2 tgid, uint2 grid, uint G, uint swizzle_flags = 0u) {
    if ((swizzle_flags & kP4SwizzleFlagMortonZ) != 0u) {
        const uint bw = grid.x & ~7u;
        const uint bh = grid.y & ~7u;
        if (tgid.x < bw && tgid.y < bh) {
            const uint loc = ((tgid.y & 7u) << 3) | (tgid.x & 7u);
#if defined(__HAVE_INTERLEAVE_BITS__)
            const ushort2 zxy = metal::deinterleave(loc);
            return uint2((tgid.x & ~7u) + uint(zxy.x), (tgid.y & ~7u) + uint(zxy.y));
#else
            uint zx = loc & 0x55u;
            zx = (zx | (zx >> 1)) & 0x33u;
            zx = (zx | (zx >> 2)) & 0x0Fu;
            uint zy = (loc >> 1) & 0x55u;
            zy = (zy | (zy >> 1)) & 0x33u;
            zy = (zy | (zy >> 2)) & 0x0Fu;
            return uint2((tgid.x & ~7u) + zx, (tgid.y & ~7u) + zy);
#endif
        }
        return tgid;
    }
    if (G <= 1u) return tgid;
    const uint lin = tgid.y * grid.x + tgid.x;
    const uint grp_tiles = G * grid.y;
    const uint grp_id = lin / grp_tiles;
    const uint rem = lin % grp_tiles;
    const uint nx_base = grp_id * G;
    const uint grp_w = min(G, grid.x - nx_base);
    const uint mx = nx_base + (rem % grp_w);
    uint my = rem / grp_w;
    if ((swizzle_flags & kP4SwizzleFlagNoSerpentine) == 0u && (grp_id & 1u) != 0u) {
        my = (grid.y - 1u) - my;
    }
    return uint2(mx, my);
}

// Resolve RoPE position index for token/batch index m across all 4 position modes (clamped >= 0)
static inline uint p4_resolve_rope_pos(uint m, uint mode, uint64_t pos_meta_ptr, uint64_t slot_pos_ptr) {
    if (mode == kP4RopePosLinear) {
        return m;
    } else if (mode == kP4RopePosMultiSeq) {
        const device MultiSeqMeta* ms = reinterpret_cast<const device MultiSeqMeta*>(pos_meta_ptr);
        const uint sid = uint(ms->seq_id[m]);
        const int32_t raw_p = ms->seq_start_pos[sid] + int32_t(ms->tok_in_seq[m]);
        return uint(max(0, raw_p));
    } else if (mode == kP4RopePosDirectArray) {
        return uint(max(0, reinterpret_cast<const device int32_t*>(pos_meta_ptr)[m]));
    } else {
        const device StepHeader* sh = reinterpret_cast<const device StepHeader*>(pos_meta_ptr);
        const device int32_t* sp = reinterpret_cast<const device int32_t*>(slot_pos_ptr);
        return uint(max(0, sp[sh->active_slots[m]]));
    }
}

// O3B-P4 / v3 / UP3-P9 RoPE helper:
// Supports kRopeModeTable (0u, pos-indexed), kRopeModeInlineYarn (1u, 0 B dynamic RAM),
// AND kRopeModeChunkTable (2u, 2/4 MiB FP32 m-indexed chunk table with host-shifted layer_cos/sin!).
static inline void p4_load_rope_cs_row(
    uint pos, uint m_row, uint pair_idx, uint layer_idx, uint rope_mode,
    uint64_t cos_ptr, uint64_t sin_ptr,
    thread float& out_c, thread float& out_s)
{
    #pragma clang fp contract(off)
    if (rope_mode == kRopeModeChunkTable) {
        out_c = reinterpret_cast<const device float*>(cos_ptr)[size_t(m_row) * 32u + pair_idx];
        out_s = reinterpret_cast<const device float*>(sin_ptr)[size_t(m_row) * 32u + pair_idx];
    } else if (rope_mode == kRopeModeInlineYarn || (sin_ptr == 0ull && cos_ptr != 0ull)) {
        const device V41InlineRopeParams* rp = reinterpret_cast<const device V41InlineRopeParams*>(cos_ptr);
        // Bit 31 forces 160K YaRN compressed RoPE even for DFly2 layers 0..2 while preserving L0..L1 10K target RoPE.
        const bool force_comp = (layer_idx & 0x80000000u) != 0u;
        const float freq = (!force_comp && layer_idx < 2u) ? rp->inv_freq_10k[pair_idx] : rp->inv_freq_comp[pair_idx];
        const float angle = float(pos) * freq;
        float c_val;
        out_s = metal::sincos(angle, c_val);
        out_c = c_val;
    } else {
        out_c = reinterpret_cast<const device float*>(cos_ptr)[size_t(pos) * 32u + pair_idx];
        out_s = reinterpret_cast<const device float*>(sin_ptr)[size_t(pos) * 32u + pair_idx];
    }
}

// UP3-P9 (RT2-D3-14): Precompute FP32 [2, 2, M, 32] chunk-local m-indexed RoPE table once per chunk!
// Band 0 (offset 0) = 10K RoPE (L0..L1); Band 1 (offset 2*M*32) = 40K YaRN RoPE (L2..L39).
// Uses identical FP32 formula float(pos) * freq + metal::sincos for 0-ULP parity with kRopeModeInlineYarn!
// Struct P4ChunkRopePrecomputeArgs lives canonically in ../dense/dense_mxfp8_dispatch.h.
kernel void k_p4_precompute_chunk_rope_tables(
    constant P4ChunkRopePrecomputeArgs& A [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    #pragma clang fp contract(off)
    const uint pair_idx = gid.x; // 0..31
    const uint m = gid.y;        // 0..M-1
    if (pair_idx >= 32u || m >= A.M) return;

    const device V41InlineRopeParams* rp =
        reinterpret_cast<const device V41InlineRopeParams*>(A.inline_rope_params_ptr);
    device float* tbl = reinterpret_cast<device float*>(A.table_fp32_ptr);
    const size_t plane_elems = size_t(A.M) * 32ul;
    const size_t off = size_t(m) * 32ul + size_t(pair_idx);

    const uint pos = p4_resolve_rope_pos(m, A.rope_pos_mode, A.pos_meta_ptr, A.slot_pos_ptr);
    float c0, s0, c1, s1;
    s0 = metal::sincos(float(pos) * rp->inv_freq_10k[pair_idx], c0);
    s1 = metal::sincos(float(pos) * rp->inv_freq_comp[pair_idx], c1);

    tbl[0ul * plane_elems + off] = c0;
    tbl[1ul * plane_elems + off] = s0;
    tbl[2ul * plane_elems + off] = c1;
    tbl[3ul * plane_elems + off] = s1;
}

// ============================================================================
// 2. ABI VERIFICATION, EXHAUSTIVE DECODE AUDIT, & DVFS BURN KERNELS
// ============================================================================

kernel void k_p4_abi_smoke(
    device uint32_t* out_sizes [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        out_sizes[0] = uint32_t(sizeof(LayerWeightPtrs));
        out_sizes[1] = uint32_t(sizeof(ModelGlobalWeightPtrs));
        out_sizes[2] = uint32_t(sizeof(BatchedV41StatePool));
        out_sizes[3] = uint32_t(sizeof(MultiSeqMeta));
        out_sizes[4] = uint32_t(sizeof(StepDescriptor));
        out_sizes[5] = uint32_t(sizeof(P4DenseGemmArgs));
        out_sizes[6] = uint32_t(sizeof(P4DenseGemvArgs));
        out_sizes[7] = uint32_t(sizeof(P4SuperOpAttnArgs));
        out_sizes[8] = uint32_t(sizeof(P4WoBHcPostArgs));
        out_sizes[9] = uint32_t(sizeof(P4MhcNormPreHsqArgs));
        out_sizes[10] = uint32_t(V41_OFFSETOF(P4DenseGemmArgs, done_ptr));
    }
}

kernel void k_p4_audit_all_fp8_pairs(
    device ushort* out_bf16 [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 65536u) return;
    const uchar e4m3 = uchar(gid & 0xFFu);
    const uchar sc   = uchar(gid >> 8);
    // Zero early-return masking: directly exercises real decoders on ALL 65,536 (e4m3, sc) pairs incl. 0x7F/0xFF/sc=255!
    bfloat tmp[4];
    if (sc >= 10u && sc <= 246u) {
        p4_decode_fp8_x4_fast(uint(e4m3), as_type<float>(uint(sc + 8u) << 23), tmp);
    } else {
        p4_decode_fp8_x4_edge(uint(e4m3), sc, tmp);
    }
    out_bf16[gid] = as_type<ushort>(tmp[0]);
}

kernel void k_p4_dvfs_burn(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float*  C [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent), false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(4096, 4096));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(4096, 4096));
    auto tC = tensor<device float,  dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(4096, 4096));
    auto sA = tA.slice<dynamic_extent, 128>(0, int(tgid.y) * 128);
    auto sB = tB.slice<dynamic_extent, 64>(0, int(tgid.x) * 64);
    auto sC = tC.slice<64, 128>(int(tgid.x) * 64, int(tgid.y) * 128);
    op.run(sA, sB, sC);
}

// ============================================================================
// 3. REGIME 1: B = 1..3 DECODE MXFP8 2D [32,32] GEMV SUITE
//    - Dedicated B=1 kernels (ZERO B=2..3 register/tgmem bloat!)
//    - N4_4SG_Coalesced256B: ZERO 16 KB Xs tgmem! 4 rows/TG, 4 SGs (128 thr),
//      8 consecutive K-groups = 256 B cacheline bursts/row, only 64 B tgmem!
//    - wo_b Hybrid N32_8SG: 32 rows/TG, 8 SGs (256 thr)!
//    - wq_b KS=1 + mandatory pre-RoPE bf16 round + layer-specific Q-RoPE!
// ============================================================================

// Generic + Dual-Matrix (wq_a+wkv / shared_w13 raw) N4_4SG_Coalesced256B for B=1
kernel void k_p4_gemv_n4_4sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row   = tgid * 4u + r4;
    const bool valid_row = (row < P.N);

    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint nt32    = loc_row >> 5;

    float acc = 0.0f;
    if (valid_row) {
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* W  = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr);
        const device uchar* S  = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr);
        const device uint4* wr = W + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = S + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id * 8u + k_sub); kg < int(P.K32); kg += 32) {
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy)))
                    + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                    + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy)))
                    + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                    + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy)))
                    + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                    + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy)))
                    + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
        }
    }

    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);

    threadgroup float red[4][4];
    if (k_sub == 0u) red[sg_id][r4] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id == 0u && k_sub == 0u) {
        const float sum = red[0][r4] + red[1][r4] + red[2][r4] + red[3][r4];
        if (use_second && P.y2_ptr != 0ull) {
            reinterpret_cast<device bfloat*>(P.y2_ptr)[loc_row] = bfloat(sum);
        } else {
            reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(sum);
        }
    }
}

// Generic + Dual-Matrix N4_4SG_Coalesced256B for B = 2..3
kernel void k_p4_gemv_n4_4sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row   = tgid * 4u + r4;
    const bool valid_row = (row < P.N);

    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint nt32    = loc_row >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* W  = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr);
        const device uchar* S  = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr);
        const device uint4* wr = W + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = S + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id * 8u + k_sub); kg < int(P.K32); kg += 32) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc2 = p4_fma_ue8m0_safe(d, sc, acc2);
            }
        }
    }

    acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 4u);
    acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 4u);
    acc2 += simd_shuffle_xor(acc2, 1u); acc2 += simd_shuffle_xor(acc2, 2u); acc2 += simd_shuffle_xor(acc2, 4u);

    threadgroup float red[3][4][4];
    if (k_sub == 0u) {
        red[0][sg_id][r4] = acc0;
        red[1][sg_id][r4] = acc1;
        red[2][sg_id][r4] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id == 0u && k_sub == 0u) {
        const uint y_stride = (use_second && P.y2_ptr != 0ull) ? (P.N - P.N1) : ((P.y2_ptr != 0ull) ? P.N1 : P.N);
        device bfloat* Ybase = reinterpret_cast<device bfloat*>((use_second && P.y2_ptr != 0ull) ? P.y2_ptr : P.y_ptr);
        const uint col = (use_second && P.y2_ptr != 0ull) ? loc_row : row;
        Ybase[col] = bfloat(red[0][0][r4] + red[0][1][r4] + red[0][2][r4] + red[0][3][r4]);
        if (P.B >= 2u) Ybase[size_t(y_stride) + col] = bfloat(red[1][0][r4] + red[1][1][r4] + red[1][2][r4] + red[1][3][r4]);
        if (P.B >= 3u) Ybase[size_t(2u) * y_stride + col] = bfloat(red[2][0][r4] + red[2][1][r4] + red[2][2][r4] + red[2][3][r4]);
    }
}

// NP-4 / RT2-D2 Suite 5a: 4-Row Low-N 4-SG GEMV for M=2..4 (wq_a+wkv: 448 TGs, 1.97x cold-DRAM win, 0 B stack!)
kernel void k_p4_gemv_n4_4sg_b4(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r_loc    = lane & 3u;
    const uint sub_k    = lane >> 2; // 0..7
    const uint row      = tgid * 4u + r_loc;
    const bool valid_row = (row < P.N);

    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row    = use_second ? (row - P.N1) : row;
    const uint nt32       = loc_row >> 5;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id * 8u + sub_k); kg < int(P.K32); kg += 32) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                if (b < P.B) {
                    const device uint4* xb = X + size_t(b) * size_t(x_stride_u4) + ku;
                    const uint4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                    float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy)))
                            + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                            + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy)))
                            + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                            + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy)))
                            + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                            + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy)))
                            + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                    acc[b] = p4_fma_ue8m0_safe(d, sc, acc[b]);
                }
            }
        }
    }

    threadgroup float red[4][4][4]; // 256 B tgmem
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 4u; ++b) {
        float s = acc[b];
        s += simd_shuffle_xor(s, 16u);
        s += simd_shuffle_xor(s,  8u);
        s += simd_shuffle_xor(s,  4u);
        if (sub_k == 0u) red[b][sg_id][r_loc] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id < P.B && sg_id < 4u && sub_k == 0u) {
        const float sum = red[sg_id][0][r_loc] + red[sg_id][1][r_loc]
                        + red[sg_id][2][r_loc] + red[sg_id][3][r_loc];
        if (P.y2_ptr != 0ull) {
            if (use_second) {
                const uint n2 = P.N - P.N1;
                reinterpret_cast<device bfloat*>(P.y2_ptr)[size_t(sg_id) * size_t(n2) + loc_row] = bfloat(sum);
            } else {
                reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * size_t(P.N1) + row] = bfloat(sum);
            }
        } else {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * size_t(P.N) + row] = bfloat(sum);
        }
    }
}

// Wave-balanced B=1 16-lane/row GEMV (2 rows/SG, dynamic n_sgs -> 640 TGs @ 4 SGs or 320 TGs @ 8 SGs,
// 512 B bursts, 0 tgmem, 0 barriers!)
kernel void k_p4_gemv_l16_8sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sgs [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r2    = lane >> 4;
    const uint k_sub = lane & 15u;
    const uint row   = (tgid * n_sgs + sg_id) * 2u + r2;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint nt32    = loc_row >> 5;

    float acc = 0.0f;
    if (valid_row) {
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(k_sub); kg < int(P.K32); kg += 16) {
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                    + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                    + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                    + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
        }
    }

    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 8u);

    if (valid_row && k_sub == 0u) {
        if (use_second && P.y2_ptr != 0ull) {
            reinterpret_cast<device bfloat*>(P.y2_ptr)[loc_row] = bfloat(acc);
        } else {
            reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(acc);
        }
    }
}

// Fine-grained B=1 wo_a Pass 1: low-VGPR 1-row/SG raw GEMV to P.y_ptr (4 SGs = 128 thr -> 2048 TGs!)
kernel void k_p4_gemv_woa_raw_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sgs [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * n_sgs + sg_id;
    if (row >= P.N) return;
    const uint grp = row >> 10;
    const uint nt  = row >> 5;
    const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr) + grp * (4096u / 8u);
    const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
    const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);

    float acc = 0.0f;
    for (int kg = int(lane); kg < int(P.K32); kg += 32) {
        const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
        const uint ku  = uint(kg) * 4u;
        const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
        float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
        acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(acc);
    }
}

// Fine-grained B=1 wo_a Pass 2: in-place group-32 act_quant on 16 KiB P.y_ptr (0 OOB for unaligned N!)
kernel void k_p4_act_quant_inplace_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = (tgid * 4u + sg_id) * 32u + lane;
    device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
    const float v = (row < P.N) ? float(Y[row]) : 0.0f;
    const float s = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
    if (row < P.N) {
        Y[row] = p4_act_quant_bf16(v, s);
    }
}

// Hybrid N32_8SG for B=1: dynamic n_sgs (2..32 SGs = 64..1024 thr), 1 row/SG, 32 lanes/row = 1024 B burst,
// hardware simd_sum, ZERO threadgroup memory, ZERO threadgroup_barrier!
kernel void k_p4_gemv_n32_8sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sgs [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * n_sgs + sg_id;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint nt32    = loc_row >> 5;

    float acc = 0.0f;
    if (valid_row) {
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(lane); kg < int(P.K32); kg += 32) {
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                    + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                    + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                    + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
        }
    }

    acc = simd_sum(acc);

    // ZERO threadgroup memory AND ZERO threadgroup_barrier needed!
    if (valid_row && lane == 0u) {
        if (use_second && P.y2_ptr != 0ull) {
            reinterpret_cast<device bfloat*>(P.y2_ptr)[loc_row] = bfloat(acc);
        } else {
            reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(acc);
        }
    }
}

// Hybrid N32_8SG for wo_b at B=2..3
kernel void k_p4_gemv_n32_8sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc2 = p4_fma_ue8m0_safe(d, sc, acc2);
            }
        }
    }

    threadgroup float red[3][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id == 0u) {
        device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
        Y[row] = bfloat(red[0][0][lane]+red[0][1][lane]+red[0][2][lane]+red[0][3][lane]+red[0][4][lane]+red[0][5][lane]+red[0][6][lane]+red[0][7][lane]);
        if (P.B >= 2u) Y[size_t(P.N) + row] = bfloat(red[1][0][lane]+red[1][1][lane]+red[1][2][lane]+red[1][3][lane]+red[1][4][lane]+red[1][5][lane]+red[1][6][lane]+red[1][7][lane]);
        if (P.B >= 3u) Y[size_t(2u) * P.N + row] = bfloat(red[2][0][lane]+red[2][1][lane]+red[2][2][lane]+red[2][3][lane]+red[2][4][lane]+red[2][5][lane]+red[2][6][lane]+red[2][7][lane]);
    }
}

// O3B-P2 / RT1-D1-W0: 4-Row Hybrid N32_8SG GEMV for M=4 (-0.262 ms wo_b / ~-0.9 ms 40L @ M=4,
// 4,096 B tgmem, 0 B AGX3 spill, supports both single-matrix and 32-aligned dual-matrix ops!)
kernel void k_p4_gemv_n32_8sg_b4(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row  = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row    = use_second ? (row - P.N1) : row;
    const uint nt32       = loc_row >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* X3 = (P.B >= 4u) ? (X0 + 3u * x_stride_u4) : X0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc2 = p4_fma_ue8m0_safe(d, sc, acc2);
            }
            if (P.B >= 4u) {
                const uint4 x0 = X3[ku], x1 = X3[ku + 1u], x2 = X3[ku + 2u], x3 = X3[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc3 = p4_fma_ue8m0_safe(d, sc, acc3);
            }
        }
    }

    threadgroup float red[4][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    red[3][sg_id][lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id == 0u) {
        const float s0 = red[0][0][lane]+red[0][1][lane]+red[0][2][lane]+red[0][3][lane]+red[0][4][lane]+red[0][5][lane]+red[0][6][lane]+red[0][7][lane];
        const float s1 = red[1][0][lane]+red[1][1][lane]+red[1][2][lane]+red[1][3][lane]+red[1][4][lane]+red[1][5][lane]+red[1][6][lane]+red[1][7][lane];
        const float s2 = red[2][0][lane]+red[2][1][lane]+red[2][2][lane]+red[2][3][lane]+red[2][4][lane]+red[2][5][lane]+red[2][6][lane]+red[2][7][lane];
        const float s3 = red[3][0][lane]+red[3][1][lane]+red[3][2][lane]+red[3][3][lane]+red[3][4][lane]+red[3][5][lane]+red[3][6][lane]+red[3][7][lane];
        if (P.y2_ptr != 0ull) {
            if (use_second) {
                const uint n2 = P.N - P.N1;
                device bfloat* Y2 = reinterpret_cast<device bfloat*>(P.y2_ptr);
                Y2[loc_row] = bfloat(s0);
                if (P.B >= 2u) Y2[size_t(n2) + loc_row] = bfloat(s1);
                if (P.B >= 3u) Y2[size_t(2u) * n2 + loc_row] = bfloat(s2);
                if (P.B >= 4u) Y2[size_t(3u) * n2 + loc_row] = bfloat(s3);
            } else {
                device bfloat* Y1 = reinterpret_cast<device bfloat*>(P.y_ptr);
                Y1[row] = bfloat(s0);
                if (P.B >= 2u) Y1[size_t(P.N1) + row] = bfloat(s1);
                if (P.B >= 3u) Y1[size_t(2u) * P.N1 + row] = bfloat(s2);
                if (P.B >= 4u) Y1[size_t(3u) * P.N1 + row] = bfloat(s3);
            }
        } else {
            device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
            Y[row] = bfloat(s0);
            if (P.B >= 2u) Y[size_t(P.N) + row] = bfloat(s1);
            if (P.B >= 3u) Y[size_t(2u) * P.N + row] = bfloat(s2);
            if (P.B >= 4u) Y[size_t(3u) * P.N + row] = bfloat(s3);
        }
    }
}

// UP6-P5: Strictly B=1..4 register-decode FP8-activation GEMV (0 B extra TGMem beyond red[4][8][32]!).
// NEVER used for M >= 512 (SW-MXFP8 / HW-MXFP8 permanently pruned on silicon per UP-6 v3).
// x_ptr holds packed FP8 E4M3FN [B, K] (stride K_u4 uint4/row); x_scales holds UE8M0 [B, K32].
kernel void k_p4_gemv_n32_8sg_b4_fp8act(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    const device uchar* x_scales [[buffer(1)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row  = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row    = use_second ? (row - P.N1) : row;
    const uint nt32       = loc_row >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_row && P.B <= 4u) {
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + P.K_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * P.K_u4) : X0;
        const device uint4* X3 = (P.B >= 4u) ? (X0 + 3u * P.K_u4) : X0;
        const device uchar* XS0 = x_scales;
        const device uchar* XS1 = (P.B >= 2u) ? (XS0 + P.K32) : XS0;
        const device uchar* XS2 = (P.B >= 3u) ? (XS0 + 2u * P.K32) : XS0;
        const device uchar* XS3 = (P.B >= 4u) ? (XS0 + 3u * P.K32) : XS0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc_w = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            {
                const uint4 xa = X0[kg * 2], xb = X0[kg * 2 + 1];
                const float d = p4_dot_fp8_x4_fp8act_reg(wa.x, xa.x) + p4_dot_fp8_x4_fp8act_reg(wa.y, xa.y)
                              + p4_dot_fp8_x4_fp8act_reg(wa.z, xa.z) + p4_dot_fp8_x4_fp8act_reg(wa.w, xa.w)
                              + p4_dot_fp8_x4_fp8act_reg(wb.x, xb.x) + p4_dot_fp8_x4_fp8act_reg(wb.y, xb.y)
                              + p4_dot_fp8_x4_fp8act_reg(wb.z, xb.z) + p4_dot_fp8_x4_fp8act_reg(wb.w, xb.w);
                acc0 = p4_fma_ue8m0_pair_safe(d, sc_w, XS0[kg], acc0);
            }
            if (P.B >= 2u) {
                const uint4 xa = X1[kg * 2], xb = X1[kg * 2 + 1];
                const float d = p4_dot_fp8_x4_fp8act_reg(wa.x, xa.x) + p4_dot_fp8_x4_fp8act_reg(wa.y, xa.y)
                              + p4_dot_fp8_x4_fp8act_reg(wa.z, xa.z) + p4_dot_fp8_x4_fp8act_reg(wa.w, xa.w)
                              + p4_dot_fp8_x4_fp8act_reg(wb.x, xb.x) + p4_dot_fp8_x4_fp8act_reg(wb.y, xb.y)
                              + p4_dot_fp8_x4_fp8act_reg(wb.z, xb.z) + p4_dot_fp8_x4_fp8act_reg(wb.w, xb.w);
                acc1 = p4_fma_ue8m0_pair_safe(d, sc_w, XS1[kg], acc1);
            }
            if (P.B >= 3u) {
                const uint4 xa = X2[kg * 2], xb = X2[kg * 2 + 1];
                const float d = p4_dot_fp8_x4_fp8act_reg(wa.x, xa.x) + p4_dot_fp8_x4_fp8act_reg(wa.y, xa.y)
                              + p4_dot_fp8_x4_fp8act_reg(wa.z, xa.z) + p4_dot_fp8_x4_fp8act_reg(wa.w, xa.w)
                              + p4_dot_fp8_x4_fp8act_reg(wb.x, xb.x) + p4_dot_fp8_x4_fp8act_reg(wb.y, xb.y)
                              + p4_dot_fp8_x4_fp8act_reg(wb.z, xb.z) + p4_dot_fp8_x4_fp8act_reg(wb.w, xb.w);
                acc2 = p4_fma_ue8m0_pair_safe(d, sc_w, XS2[kg], acc2);
            }
            if (P.B >= 4u) {
                const uint4 xa = X3[kg * 2], xb = X3[kg * 2 + 1];
                const float d = p4_dot_fp8_x4_fp8act_reg(wa.x, xa.x) + p4_dot_fp8_x4_fp8act_reg(wa.y, xa.y)
                              + p4_dot_fp8_x4_fp8act_reg(wa.z, xa.z) + p4_dot_fp8_x4_fp8act_reg(wa.w, xa.w)
                              + p4_dot_fp8_x4_fp8act_reg(wb.x, xb.x) + p4_dot_fp8_x4_fp8act_reg(wb.y, xb.y)
                              + p4_dot_fp8_x4_fp8act_reg(wb.z, xb.z) + p4_dot_fp8_x4_fp8act_reg(wb.w, xb.w);
                acc3 = p4_fma_ue8m0_pair_safe(d, sc_w, XS3[kg], acc3);
            }
        }
    }

    threadgroup float red[4][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    red[3][sg_id][lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id == 0u) {
        const float s0 = red[0][0][lane]+red[0][1][lane]+red[0][2][lane]+red[0][3][lane]+red[0][4][lane]+red[0][5][lane]+red[0][6][lane]+red[0][7][lane];
        const float s1 = red[1][0][lane]+red[1][1][lane]+red[1][2][lane]+red[1][3][lane]+red[1][4][lane]+red[1][5][lane]+red[1][6][lane]+red[1][7][lane];
        const float s2 = red[2][0][lane]+red[2][1][lane]+red[2][2][lane]+red[2][3][lane]+red[2][4][lane]+red[2][5][lane]+red[2][6][lane]+red[2][7][lane];
        const float s3 = red[3][0][lane]+red[3][1][lane]+red[3][2][lane]+red[3][3][lane]+red[3][4][lane]+red[3][5][lane]+red[3][6][lane]+red[3][7][lane];
        if (P.y2_ptr != 0ull) {
            if (use_second) {
                const uint n2 = P.N - P.N1;
                device bfloat* Y2 = reinterpret_cast<device bfloat*>(P.y2_ptr);
                Y2[loc_row] = bfloat(s0);
                if (P.B >= 2u) Y2[size_t(n2) + loc_row] = bfloat(s1);
                if (P.B >= 3u) Y2[size_t(2u) * n2 + loc_row] = bfloat(s2);
                if (P.B >= 4u) Y2[size_t(3u) * n2 + loc_row] = bfloat(s3);
            } else {
                device bfloat* Y1 = reinterpret_cast<device bfloat*>(P.y_ptr);
                Y1[row] = bfloat(s0);
                if (P.B >= 2u) Y1[size_t(P.N1) + row] = bfloat(s1);
                if (P.B >= 3u) Y1[size_t(2u) * P.N1 + row] = bfloat(s2);
                if (P.B >= 4u) Y1[size_t(3u) * P.N1 + row] = bfloat(s3);
            }
        } else {
            device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
            Y[row] = bfloat(s0);
            if (P.B >= 2u) Y[size_t(P.N) + row] = bfloat(s1);
            if (P.B >= 3u) Y[size_t(2u) * P.N + row] = bfloat(s2);
            if (P.B >= 4u) Y[size_t(3u) * P.N + row] = bfloat(s3);
        }
    }
}

// SOLE Q-RoPE OWNER (Dedicated B=1!): low-VGPR wq_b KS=1 N16_4SG_Coalesced256B + mandatory pre-RoPE bf16 round
// + pure-register simd_shuffle_xor(8u) layer-specific Q-RoPE (10K L0..1 / 40K YaRN L2..39) on [448..511],
// ZERO threadgroup memory, ZERO barriers, 128 thr/TG (4 SGs), 16-VGPR peak occupancy!
kernel void k_p4_gemv_wqb_rope_n4_4sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row0  = tgid * 16u + sg_id * 4u;
    const uint row   = row0 + r4;
    const bool valid_row = (row < P.N);

    float acc = 0.0f;
    if (valid_row) {
        const uint nt32 = row >> 5;
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt32) * size_t(P.K32);

        for (int kg = int(k_sub); kg < int(P.K32); kg += 8) {
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                    + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                    + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                    + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
        }
    }

    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);

    const uint d_in_head = row0 & (kHeadDim - 1u);
    device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
    if (d_in_head < (kHeadDim - kRopeHeadDim)) {
        if (valid_row && k_sub == 0u) {
            Q[row] = bfloat(acc);
        }
    } else {
        const float y_bf = float(bfloat(acc));
        const float y_partner = simd_shuffle_xor(y_bf, 8u);
        if (k_sub == 0u && ((r4 & 1u) == 0u) && (row + 1u < P.N)) {
            #pragma clang fp contract(off)
            const uint pair_idx = (d_in_head + r4 - (kHeadDim - kRopeHeadDim)) >> 1;
            const uint pos = p4_resolve_rope_pos(0u, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c, s;
            p4_load_rope_cs_row(pos, 0u, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
            Q[row]      = bfloat((y_bf * c) - (y_partner * s));
            Q[row + 1u] = bfloat((y_bf * s) + (y_partner * c));
        }
    }
}

// SOLE Q-RoPE OWNER (B=2..3): wq_b KS=1 N4_4SG_Coalesced256B + fused RoPE
kernel void k_p4_gemv_wqb_rope_n4_4sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row0  = tgid * 4u;
    const uint row   = row0 + r4;
    const bool valid_row = (row < P.N);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const uint nt32 = row >> 5;
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id * 8u + k_sub); kg < int(P.K32); kg += 32) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc2 = p4_fma_ue8m0_safe(d, sc, acc2);
            }
        }
    }

    acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 4u);
    acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 4u);
    acc2 += simd_shuffle_xor(acc2, 1u); acc2 += simd_shuffle_xor(acc2, 2u); acc2 += simd_shuffle_xor(acc2, 4u);

    threadgroup float red[3][4][4];
    threadgroup float y4[3][4];
    if (k_sub == 0u) {
        red[0][sg_id][r4] = acc0;
        red[1][sg_id][r4] = acc1;
        red[2][sg_id][r4] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        if (k_sub == 0u) {
            y4[0][r4] = float(bfloat(red[0][0][r4] + red[0][1][r4] + red[0][2][r4] + red[0][3][r4]));
            if (P.B >= 2u) y4[1][r4] = float(bfloat(red[1][0][r4] + red[1][1][r4] + red[1][2][r4] + red[1][3][r4]));
            if (P.B >= 3u) y4[2][r4] = float(bfloat(red[2][0][r4] + red[2][1][r4] + red[2][2][r4] + red[2][3][r4]));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint d_in_head = row0 & (kHeadDim - 1u);
        device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
        if (d_in_head < (kHeadDim - kRopeHeadDim)) {
            if (valid_row && k_sub == 0u) {
                Q[row] = bfloat(y4[0][r4]);
                if (P.B >= 2u) Q[size_t(P.N) + row] = bfloat(y4[1][r4]);
                if (P.B >= 3u) Q[size_t(2u) * P.N + row] = bfloat(y4[2][r4]);
            }
        } else if (k_sub == 0u && ((r4 & 1u) == 0u) && (row + 1u < P.N)) {
            #pragma clang fp contract(off)
            const uint pair_idx = (d_in_head + r4 - (kHeadDim - kRopeHeadDim)) >> 1;
            for (uint b = 0u; b < P.B; ++b) {
                const uint pos = p4_resolve_rope_pos(b, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, b, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                const float a  = y4[b][r4];
                const float bv = y4[b][r4 + 1u];
                Q[size_t(b) * P.N + row]      = bfloat((a * c) - (bv * s));
                Q[size_t(b) * P.N + row + 1u] = bfloat((a * s) + (bv * c));
            }
        }
    }
}

// NP-4 / RT2-D2 Suite 5a: SOLE Q-RoPE OWNER (M=2..4 b4 & M=5..6 b6, STRICTLY wq_b!)
// Hybrid N32_8SG (1024 TGs, 0 B AGX3 stack) + mandatory pre-RoPE bf16 round + inline YaRN/10K RoPE!
template <int MAX_B>
static inline void p4_exec_gemv_wqb_rope_n32_8sg(
    constant P4DenseGemvArgs& P,
    uint tgid, uint sg_id, uint lane,
    threadgroup float* red_buf)
{
    const uint nt        = tgid;
    const uint row       = nt * 32u + lane;
    const bool valid_row = (row < P.N);

    float acc[MAX_B];
    #pragma clang loop unroll(full)
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            #pragma clang loop unroll(full)
            for (int b = 0; b < MAX_B; ++b) {
                if (uint(b) < P.B) {
                    const device uint4* xb = X + size_t(b) * size_t(x_stride_u4) + ku;
                    const uint4 x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
                    float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy)))
                            + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                            + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy)))
                            + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                            + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy)))
                            + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                            + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy)))
                            + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                    acc[b] = p4_fma_ue8m0_safe(d, sc, acc[b]);
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int b = 0; b < MAX_B; ++b) {
        red_buf[(b * 8 + int(sg_id)) * 32 + int(lane)] = acc[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < P.B && sg_id < uint(MAX_B)) {
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int s = 0; s < 8; ++s) {
            sum += red_buf[(int(sg_id) * 8 + s) * 32 + int(lane)];
        }
        const uint d_in_head = (nt * 32u) & (kHeadDim - 1u);
        device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
        if (d_in_head < (kHeadDim - kRopeHeadDim)) {
            if (valid_row) {
                Q[size_t(sg_id) * size_t(P.N) + row] = bfloat(sum);
            }
        } else {
            const float y_bf = float(bfloat(sum));
            const float y_partner = simd_shuffle_xor(y_bf, 1u);
            if (valid_row && ((row | 1u) < P.N)) {
                #pragma clang fp contract(off)
                const uint pair_idx = (d_in_head + (lane & ~1u) - (kHeadDim - kRopeHeadDim)) >> 1;
                const uint pos = p4_resolve_rope_pos(sg_id, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, sg_id, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                const float out_val = ((lane & 1u) == 0u)
                    ? ((y_bf * c) - (y_partner * s))
                    : ((y_partner * s) + (y_bf * c));
                Q[size_t(sg_id) * size_t(P.N) + row] = bfloat(out_val);
            }
        }
    }
}

kernel void k_p4_gemv_wqb_rope_n32_8sg_b4(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float red_buf[4 * 8 * 32]; // 4,096 B
    p4_exec_gemv_wqb_rope_n32_8sg<4>(P, tgid, sg_id, lane, red_buf);
}

kernel void k_p4_gemv_wqb_rope_n32_8sg_b6(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float red_buf[6 * 8 * 32]; // 6,144 B
    p4_exec_gemv_wqb_rope_n32_8sg<6>(P, tgid, sg_id, lane, red_buf);
}

// Dedicated B=1 Grouped strided wo_a (8 x [1024, 4096]) + mandatory bf16 round + group-32 act_quant
// Single-dispatch fused X+scale-reusing 16-SG (512 thr, 2 rows/SG -> 32 rows/TG = 1 exact act_quant group,
// 2x fewer X & scale loads, ZERO 2nd dispatch & ZERO 2nd device barrier!)
kernel void k_p4_gemv_woa_aq_n32_8sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt   = tgid;
    const uint row0 = nt * 32u + sg_id * 2u;
    const uint row1 = row0 + 1u;
    const bool valid0 = (row0 < P.N);
    const bool valid1 = (row1 < P.N);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (valid0) {
        const uint grp = row0 >> 10;
        const device uint4* X   = reinterpret_cast<const device uint4*>(P.x_ptr) + grp * (4096u / 8u);
        const device uint4* wr0 = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row0) * size_t(P.K_u4);
        const device uint4* wr1 = valid1 ? (wr0 + size_t(P.K_u4)) : wr0;
        const device uchar* sb  = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);

        for (int kg = int(lane); kg < int(P.K32); kg += 32) {
            const uchar sc = sb[kg];
            const uint ku  = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            const float4 fx0 = float4(as_type<bfloat4>(x0.xy)), fx1 = float4(as_type<bfloat4>(x0.zw));
            const float4 fx2 = float4(as_type<bfloat4>(x1.xy)), fx3 = float4(as_type<bfloat4>(x1.zw));
            const float4 fx4 = float4(as_type<bfloat4>(x2.xy)), fx5 = float4(as_type<bfloat4>(x2.zw));
            const float4 fx6 = float4(as_type<bfloat4>(x3.xy)), fx7 = float4(as_type<bfloat4>(x3.zw));
            {
                const uint4 wa = wr0[kg * 2], wb = wr0[kg * 2 + 1];
                float d = p4_dot_fp8_x4_raw(wa.x, fx0) + p4_dot_fp8_x4_raw(wa.y, fx1)
                        + p4_dot_fp8_x4_raw(wa.z, fx2) + p4_dot_fp8_x4_raw(wa.w, fx3)
                        + p4_dot_fp8_x4_raw(wb.x, fx4) + p4_dot_fp8_x4_raw(wb.y, fx5)
                        + p4_dot_fp8_x4_raw(wb.z, fx6) + p4_dot_fp8_x4_raw(wb.w, fx7);
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (valid1) {
                const uint4 wa = wr1[kg * 2], wb = wr1[kg * 2 + 1];
                float d = p4_dot_fp8_x4_raw(wa.x, fx0) + p4_dot_fp8_x4_raw(wa.y, fx1)
                        + p4_dot_fp8_x4_raw(wa.z, fx2) + p4_dot_fp8_x4_raw(wa.w, fx3)
                        + p4_dot_fp8_x4_raw(wb.x, fx4) + p4_dot_fp8_x4_raw(wb.y, fx5)
                        + p4_dot_fp8_x4_raw(wb.z, fx6) + p4_dot_fp8_x4_raw(wb.w, fx7);
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);

    threadgroup float y32[32]; // ONLY 128 B tgmem!
    if (lane == 0u) {
        y32[sg_id * 2u]      = valid0 ? float(bfloat(acc0)) : 0.0f;
        y32[sg_id * 2u + 1u] = valid1 ? float(bfloat(acc1)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const uint out_row = nt * 32u + lane;
        const float v = y32[lane];
        const float s = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
        if (out_row < P.N) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[out_row] = p4_act_quant_bf16(v, s);
        }
    }
}

// B=2..3 Grouped strided wo_a + fused act_quant
kernel void k_p4_gemv_woa_aq_n32_8sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const uint grp = row >> 10;
        const uint x_grp_u4 = grp * (4096u / 8u);
        const uint x_row_u4 = 32768u / 8u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr) + x_grp_u4;
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_row_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_row_u4) : X0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc2 = p4_fma_ue8m0_safe(d, sc, acc2);
            }
        }
    }

    threadgroup float red[3][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < P.B) {
        const float sum = red[sg_id][0][lane]+red[sg_id][1][lane]+red[sg_id][2][lane]+red[sg_id][3][lane]
                        + red[sg_id][4][lane]+red[sg_id][5][lane]+red[sg_id][6][lane]+red[sg_id][7][lane];
        const float v = valid_row ? float(bfloat(sum)) : 0.0f;
        const float s = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
        if (valid_row) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * P.N + row] = p4_act_quant_bf16(v, s);
        }
    }
}

// Fused shared_w1 + shared_w3 + SwiGLU (upper-only gate<=limit, up in [-limit,limit]) + group-32 act_quant for B=1..3
kernel void k_p4_gemv_shared_w13_swiglu_aq(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N1);

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1  = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2  = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* w1r = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* s1b = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);
        const device uint4* w3r = reinterpret_cast<const device uint4*>(P.w2_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* s3b = reinterpret_cast<const device uchar*>(P.s2d_2_ptr) + size_t(nt) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc1 = s1b[kg], sc3 = s3b[kg];
            const uint4 w1a = w1r[kg * 2], w1b = w1r[kg * 2 + 1];
            const uint4 w3a = w3r[kg * 2], w3b = w3r[kg * 2 + 1];
            const uint ku = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                float dg = p4_dot_fp8_x4_raw(w1a.x, f0)+p4_dot_fp8_x4_raw(w1a.y, f1)+p4_dot_fp8_x4_raw(w1a.z, f2)+p4_dot_fp8_x4_raw(w1a.w, f3)
                         + p4_dot_fp8_x4_raw(w1b.x, f4)+p4_dot_fp8_x4_raw(w1b.y, f5)+p4_dot_fp8_x4_raw(w1b.z, f6)+p4_dot_fp8_x4_raw(w1b.w, f7);
                float du = p4_dot_fp8_x4_raw(w3a.x, f0)+p4_dot_fp8_x4_raw(w3a.y, f1)+p4_dot_fp8_x4_raw(w3a.z, f2)+p4_dot_fp8_x4_raw(w3a.w, f3)
                         + p4_dot_fp8_x4_raw(w3b.x, f4)+p4_dot_fp8_x4_raw(w3b.y, f5)+p4_dot_fp8_x4_raw(w3b.z, f6)+p4_dot_fp8_x4_raw(w3b.w, f7);
                g0 = p4_fma_ue8m0_safe(dg, sc1, g0);
                u0 = p4_fma_ue8m0_safe(du, sc3, u0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                float dg = p4_dot_fp8_x4_raw(w1a.x, f0)+p4_dot_fp8_x4_raw(w1a.y, f1)+p4_dot_fp8_x4_raw(w1a.z, f2)+p4_dot_fp8_x4_raw(w1a.w, f3)
                         + p4_dot_fp8_x4_raw(w1b.x, f4)+p4_dot_fp8_x4_raw(w1b.y, f5)+p4_dot_fp8_x4_raw(w1b.z, f6)+p4_dot_fp8_x4_raw(w1b.w, f7);
                float du = p4_dot_fp8_x4_raw(w3a.x, f0)+p4_dot_fp8_x4_raw(w3a.y, f1)+p4_dot_fp8_x4_raw(w3a.z, f2)+p4_dot_fp8_x4_raw(w3a.w, f3)
                         + p4_dot_fp8_x4_raw(w3b.x, f4)+p4_dot_fp8_x4_raw(w3b.y, f5)+p4_dot_fp8_x4_raw(w3b.z, f6)+p4_dot_fp8_x4_raw(w3b.w, f7);
                g1 = p4_fma_ue8m0_safe(dg, sc1, g1);
                u1 = p4_fma_ue8m0_safe(du, sc3, u1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                float dg = p4_dot_fp8_x4_raw(w1a.x, f0)+p4_dot_fp8_x4_raw(w1a.y, f1)+p4_dot_fp8_x4_raw(w1a.z, f2)+p4_dot_fp8_x4_raw(w1a.w, f3)
                         + p4_dot_fp8_x4_raw(w1b.x, f4)+p4_dot_fp8_x4_raw(w1b.y, f5)+p4_dot_fp8_x4_raw(w1b.z, f6)+p4_dot_fp8_x4_raw(w1b.w, f7);
                float du = p4_dot_fp8_x4_raw(w3a.x, f0)+p4_dot_fp8_x4_raw(w3a.y, f1)+p4_dot_fp8_x4_raw(w3a.z, f2)+p4_dot_fp8_x4_raw(w3a.w, f3)
                         + p4_dot_fp8_x4_raw(w3b.x, f4)+p4_dot_fp8_x4_raw(w3b.y, f5)+p4_dot_fp8_x4_raw(w3b.z, f6)+p4_dot_fp8_x4_raw(w3b.w, f7);
                g2 = p4_fma_ue8m0_safe(dg, sc1, g2);
                u2 = p4_fma_ue8m0_safe(du, sc3, u2);
            }
        }
    }

    threadgroup float red_g[3][8][32];
    threadgroup float red_u[3][8][32];
    red_g[0][sg_id][lane] = g0; red_u[0][sg_id][lane] = u0;
    red_g[1][sg_id][lane] = g1; red_u[1][sg_id][lane] = u1;
    red_g[2][sg_id][lane] = g2; red_u[2][sg_id][lane] = u2;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < P.B) {
        const float gs = red_g[sg_id][0][lane]+red_g[sg_id][1][lane]+red_g[sg_id][2][lane]+red_g[sg_id][3][lane]
                       + red_g[sg_id][4][lane]+red_g[sg_id][5][lane]+red_g[sg_id][6][lane]+red_g[sg_id][7][lane];
        const float us = red_u[sg_id][0][lane]+red_u[sg_id][1][lane]+red_u[sg_id][2][lane]+red_u[sg_id][3][lane]
                       + red_u[sg_id][4][lane]+red_u[sg_id][5][lane]+red_u[sg_id][6][lane]+red_u[sg_id][7][lane];
        const float lim = P.swiglu_limit;
        float gv = float(bfloat(gs));
        float uv = float(bfloat(us));
        if (lim > 0.0f) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        const float hv  = valid_row ? float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv)) : 0.0f;
        const float sc  = p4_act_scale_fn(max(simd_max(abs(hv)), 1e-4f));
        if (valid_row) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * P.N1 + row] = p4_act_quant_bf16(hv, sc);
        }
    }
}

// ============================================================================
// 4. REGIMES 2 & 3: BM=16/32/48/64/128 + Split-K (SK=1,2,4) NAX MXFP8 2D [32,32] SUITE
//    - Compile-time GUARD_M specialization:
//        GUARD_M=false (M % BM == 0): compile-time tA.slice<BK, BM> (ZERO K-loop branch, 115+ TF/s!)
//        GUARD_M=true  (M % BM != 0): runtime-M-guarded untemplated slice on tail tiles (0 OOB!)
//    - NSG=4 (BM=16,32,48,64) and NSG=8 (BM=128 SK=2 on wo_b RF, sh_w13 LF, pipelined sh_w2 LF)
//    - Mandatory 16 KB tg_pool coalesced bf16 epilogue (NEVER scatter-store!)
// ============================================================================

template <int BM, bool SPLIT_K, bool GUARD_M, int NSG = 4, bool LOAD_FIRST = false>
static inline void p4_run_dense_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    static_assert(!(BM == 128 && !SPLIT_K), "BM=128 requires SPLIT_K=true (32 KiB acc exceeds 16 KiB tg_pool)");
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    const bool use_second = (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(use_second ? P.b2_ptr : P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(use_second ? P.bs2d_2_ptr : P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        if constexpr (NSG == 4) {
            const uint r_loc   = tid >> 1;
            const uint h_k     = tid & 1u;
            const uint n_glob  = n_loc_base + r_loc;
            const uint nb_glob = n_glob >> 5;
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        } else {
            // NSG == 8 (256 thr): 16 FP8 weights/thread (0 B AGX3 stack!)
            const uint r_loc   = tid >> 2;
            const uint q_k     = tid & 3u;
            const uint g_h     = q_k >> 1;
            const uint n_glob  = n_loc_base + r_loc;
            const uint nb_glob = n_glob >> 5;
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(g_h)];
            const uint4 wv = reinterpret_cast<const device uint4*>(
                B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(q_k * 4u))[0];
            p4_decode_fp8_16_to_tg(wv, sc, Wdst + r_loc * 64u + q_k * 16u);
        }
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    if (LOAD_FIRST) {
        // NP-7 (RT1-D2-19): Whitelisted LOAD_FIRST strictly for {sh_w2} at M >= 4096 (0 diffs, -0.26/-0.62 ms/40L).
        for (; k + 2 * BK < k1; k += 2 * BK) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, Ws0);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    } else {
        for (; k + 2 * BK < k1; k += 2 * BK) {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    }

    if constexpr (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) {
            cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        } else {
            cT.store(tP.slice(int(n0), int(m0)));
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool split_out = (P.c2_ptr != 0ull);
        device bfloat* C_out = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
        const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
        const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);

        // Coalesced 8-byte (bfloat4) stores: 16 threads x 4 bf16 = 64 cols/row (2 rows per SG iteration!)
        const uint r_sub = lane >> 4;        // 0..1
        const uint c4    = (lane & 15u) * 4u; // 0..60 step 4
        for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += uint(NSG) * 2u) {
            const uint r = r_base + r_sub;
            if (r >= uint(BM)) continue;
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
            const float4 v = src4[0];
            *reinterpret_cast<device uint2*>(C_out + size_t(m0 + r) * c_stride + c_col0 + c4) =
                uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
        }
    }
}

#define P4_DEF_DENSE_NAX_SCHED(NAME, BM, SK_FLAG, GM_FLAG, LF_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_dense_nax<BM, SK_FLAG, GM_FLAG, 4, LF_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

#define P4_DEF_DENSE_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
    P4_DEF_DENSE_NAX_SCHED(NAME, BM, SK_FLAG, GM_FLAG, false)

#define P4_DEF_DENSE_NAX_EX(NAME, BM, SK_FLAG, GM_FLAG, NSG, LF_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_dense_nax<BM, SK_FLAG, GM_FLAG, NSG, LF_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_DENSE_NAX(k_p4_dense_bm64_sk1,     64, false, false)
P4_DEF_DENSE_NAX(k_p4_dense_bm64_skn,     64, true,  false)
P4_DEF_DENSE_NAX(k_p4_dense_bm48_sk1,     48, false, false)
P4_DEF_DENSE_NAX(k_p4_dense_bm48_skn,     48, true,  false)
P4_DEF_DENSE_NAX(k_p4_dense_bm32_sk1,     32, false, false)
P4_DEF_DENSE_NAX(k_p4_dense_bm32_skn,     32, true,  false)
P4_DEF_DENSE_NAX(k_p4_dense_bm16_sk1,     16, false, false)
P4_DEF_DENSE_NAX(k_p4_dense_bm16_skn,     16, true,  false)
P4_DEF_DENSE_NAX(k_p4_dense_bm64_sk1_gm,  64, false, true)
P4_DEF_DENSE_NAX(k_p4_dense_bm64_skn_gm,  64, true,  true)
P4_DEF_DENSE_NAX(k_p4_dense_bm48_sk1_gm,  48, false, true)
P4_DEF_DENSE_NAX(k_p4_dense_bm48_skn_gm,  48, true,  true)
P4_DEF_DENSE_NAX(k_p4_dense_bm32_sk1_gm,  32, false, true)
P4_DEF_DENSE_NAX(k_p4_dense_bm32_skn_gm,  32, true,  true)
P4_DEF_DENSE_NAX(k_p4_dense_bm16_sk1_gm,  16, false, true)
P4_DEF_DENSE_NAX(k_p4_dense_bm16_skn_gm,  16, true,  true)
P4_DEF_DENSE_NAX(k_p4_dense_bm24_sk1_gm,  24, false, true)
P4_DEF_DENSE_NAX(k_p4_dense_bm24_skn_gm,  24, true,  true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm64_sk1_lf,    64, false, false, true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm64_skn_lf,    64, true,  false, true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm32_sk1_lf,    32, false, false, true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm32_skn_lf,    32, true,  false, true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm64_sk1_gm_lf, 64, false, true,  true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm64_skn_gm_lf, 64, true,  true,  true)
P4_DEF_DENSE_NAX_SCHED(k_p4_dense_bm48_skn_gm_lf, 48, true,  true,  true)
// NP-4 / RT2-D2 Suite 4a: BM=128 NSG=8 SK=2 strictly for wo_b (rf) and pipelined sh_w2 / raw sh_w13 (lf) at M in [208..320]!
P4_DEF_DENSE_NAX_EX(k_p4_dense_bm128_nsg8_skn_rf,    128, true, false, 8, false)
P4_DEF_DENSE_NAX_EX(k_p4_dense_bm128_nsg8_skn_rf_gm, 128, true, true,  8, false)
P4_DEF_DENSE_NAX_EX(k_p4_dense_bm128_nsg8_skn_lf,    128, true, false, 8, true)
P4_DEF_DENSE_NAX_EX(k_p4_dense_bm128_nsg8_skn_lf_gm, 128, true, true,  8, true)

// ============================================================================
// 4b. UP6-P6: FUSED kSharedW2 + p3_moe_combine_top6_vec (M >= 512 && SK == 1)
//     - execution_simdgroups<4> (128 threads), tg_pool[4096] = exact 16,384 B
//     - ZERO tg_inv[64][6] (would hit 17,920 B > 16 KiB occupancy cliff!)
//     - Half-warp simd_shuffle inv_order loaded AFTER cT.store(tY)
//     - Mandatory bfloat4(v) pre-add rounding for 0-ULP bit-exact parity vs
//       standalone kSharedW2 + p3_moe_combine_top6_vec
//     - LOAD_FIRST=true preserves NP-7 loadfirst pipeline strictly @ M >= 4096
// ============================================================================
template <int BM, bool GUARD_M, bool LOAD_FIRST>
static inline void p4_run_shared_w2_combine_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const int k0 = 0;
    const int k1 = int(P.K);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev       = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32    = int(P.K >> 2);
    const int K32      = int(P.K >> 5);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
        p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };

    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    if (LOAD_FIRST) {
        // NP-7 loadfirst pipeline (whitelisted strictly on {wq_b, sh_w2} @ M >= 4096):
        // Issue next double-buffered weight tile load+decode into disjoint Ws buffer before op.run.
        for (; k + 2 * BK < k1; k += 2 * BK) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, Ws0);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    } else {
        for (; k + 2 * BK < k1; k += 2 * BK) {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Register/uniform inv_order epilogue loaded AFTER cT.store(tY) (K-loop GPRs dead; 0 B extra tgmem!).
    const uint topk            = P.combine_topk;
    const bool has_combine     = (topk > 0u) && (P.combine_y_sorted_ptr != 0ull) && (P.combine_inv_order_ptr != 0ull);
    const device bfloat4* ys4  = reinterpret_cast<const device bfloat4*>(P.combine_y_sorted_ptr);
    const device uint*    inv  = reinterpret_cast<const device uint*>(P.combine_inv_order_ptr);
    device bfloat4*       out4 = reinterpret_cast<device bfloat4*>(P.c_ptr);
    const size_t d4_stride     = size_t(P.N >> 2);
    const uint r_sub           = lane >> 4;         // 0..1 (16 lanes share row r)
    const uint half_lane       = lane & 15u;        // 0..15
    const uint hw_base         = r_sub << 4;        // 0 or 16
    const uint c4              = half_lane * 4u;    // 0..60 step 4
    const size_t d4_col        = size_t((n0 + c4) >> 2);

    for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
        const uint r         = r_base + r_sub;
        const bool row_valid = (!GUARD_M) || (m0 + r < P.M);
        const size_t row_idx = size_t(m0 + r);

        float4 s = float4(0.0f);
        if (has_combine) {
            // All 32 lanes execute simd_shuffle uniformly within their own half-warp [hw_base, hw_base+16).
            for (uint j_base = 0u; j_base < topk; j_base += 16u) {
                const uint j_load = j_base + half_lane;
                const uint my_inv = (row_valid && (j_load < topk))
                    ? inv[row_idx * size_t(topk) + size_t(j_load)]
                    : ~0u;
                const uint chunk = min(16u, topk - j_base);
                for (uint j_off = 0u; j_off < chunk; ++j_off) {
                    const uint pos = simd_shuffle(my_inv, ushort(hw_base + j_off));
                    if (row_valid && pos != ~0u) {
                        s += float4(ys4[size_t(pos) * d4_stride + d4_col]);
                    }
                }
            }
        }
        if (row_valid) {
            const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
            const float4 v = src4[0];
            // Mandatory bfloat4(v) pre-add rounding for 0-ULP bit-exact parity with standalone
            // kSharedW2 (bfloat4 store) + p3_moe_combine_top6_vec (FP32 accumulate of bfloat4)!
            const bfloat4 sh_bf = bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
            s += float4(sh_bf);
            out4[row_idx * d4_stride + d4_col] = bfloat4(s);
        }
    }
}

#define P4_DEF_SHARED_W2_COMBINE_NAX(NAME, BM, GM_FLAG, LF_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_shared_w2_combine_nax<BM, GM_FLAG, LF_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_SHARED_W2_COMBINE_NAX(k_p4_shared_w2_combine_bm64_sk1,       64, false, false)
P4_DEF_SHARED_W2_COMBINE_NAX(k_p4_shared_w2_combine_bm64_sk1_gm,    64, true,  false)
P4_DEF_SHARED_W2_COMBINE_NAX(k_p4_shared_w2_combine_bm64_sk1_lf,    64, false, true)
P4_DEF_SHARED_W2_COMBINE_NAX(k_p4_shared_w2_combine_bm64_sk1_lf_gm, 64, true,  true)

// ============================================================================
// 5. SOLE Q-RoPE OWNER (B=4..8192): wq_b [32768, 1280] + Mandatory Pre-RoPE
//    bf16 Round + Layer-Specific RoPE (10K L0..1 / 40K YaRN L2..39)
// ============================================================================
template <int BM, bool SPLIT_K, bool GUARD_M, bool LOAD_FIRST = false>
static inline void p4_run_wqb_rope_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        if (n_glob >= P.N) {
            threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(Wdst + r_loc * 64u + h_k * 32u);
            dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
            return;
        }
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
        p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    if (LOAD_FIRST) {
        // NP-7 (RT1-D2-19): Whitelisted LOAD_FIRST strictly for {wq_b} at M >= 4096 (0 diffs, -1.26/-2.48 ms/40L).
        for (; k + 2 * BK < k1; k += 2 * BK) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, Ws0);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    } else {
        for (; k + 2 * BK < k1; k += 2 * BK) {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) {
            cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        } else {
            cT.store(tP.slice(int(n0), int(m0)));
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
        const bool do_rope = (((n0 >> 6) & 7u) == 7u);

        if (P.q_mxfp8_out != 0u) {
            device uint8_t* Qmx = reinterpret_cast<device uint8_t*>(P.c_ptr);
            const uint h = n0 >> 9;
            const uint d_in_h = n0 & 511u;
            const uint n_heads = P.N >> 9;
            const uint g_in_h = d_in_h >> 5;
            if (!do_rope) {
                for (uint r = sg_id; r < uint(BM); r += 4u) {
                    const uint m = m0 + r;
                    if (GUARD_M && (m >= P.M)) continue;
                    device uint8_t* qrow = Qmx + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(kV41Mxfp8QHeadBytes);
                    const float v0 = float(bfloat(tg_pool[r * 64u + lane]));
                    const float v1 = float(bfloat(tg_pool[r * 64u + 32u + lane]));
                    const float am0 = metal::max(simd_max(metal::isnan(v0) ? 0.0f : metal::fabs(v0)), 1e-4f);
                    const float am1 = metal::max(simd_max(metal::isnan(v1) ? 0.0f : metal::fabs(v1)), 1e-4f);
                    const int e0 = v41_act_scale_exp(am0);
                    const int e1 = v41_act_scale_exp(am1);
                    qrow[d_in_h + lane]       = v41_act_f32_to_e4m3fn_poszero(v0, e0);
                    qrow[d_in_h + 32u + lane] = v41_act_f32_to_e4m3fn_poszero(v1, e1);
                    if (lane == 0u) {
                        qrow[512u + g_in_h]      = uint8_t(e0 + 127);
                        qrow[512u + g_in_h + 1u] = uint8_t(e1 + 127);
                    }
                }
            } else {
                #pragma clang fp contract(off)
                for (uint r = sg_id; r < uint(BM); r += 4u) {
                    const uint m = m0 + r;
                    if (GUARD_M && (m >= P.M)) continue;
                    device uint8_t* qrow = Qmx + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(kV41Mxfp8QHeadBytes);
                    const float a = float(bfloat(tg_pool[r * 64u + 2u * lane]));
                    const float b = float(bfloat(tg_pool[r * 64u + 2u * lane + 1u]));
                    const uint pos = (P.rope_mode == kRopeModeChunkTable)
                        ? m
                        : p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                    float c, s;
                    p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                    const float y0 = float(bfloat((a * c) - (b * s)));
                    const float y1 = float(bfloat((a * s) + (b * c)));
                    float am = metal::max(metal::isnan(y0) ? 0.0f : metal::fabs(y0),
                                          metal::isnan(y1) ? 0.0f : metal::fabs(y1));
                    am = metal::max(am, simd_shuffle_xor(am, 1u));
                    am = metal::max(am, simd_shuffle_xor(am, 2u));
                    am = metal::max(am, simd_shuffle_xor(am, 4u));
                    am = metal::max(am, simd_shuffle_xor(am, 8u));
                    const int sc_e = v41_act_scale_exp(metal::max(am, 1e-4f));
                    qrow[d_in_h + 2u * lane]      = v41_act_f32_to_e4m3fn_poszero(y0, sc_e);
                    qrow[d_in_h + 2u * lane + 1u] = v41_act_f32_to_e4m3fn_poszero(y1, sc_e);
                    if (lane == 0u)  qrow[512u + g_in_h]      = uint8_t(sc_e + 127);
                    if (lane == 16u) qrow[512u + g_in_h + 1u] = uint8_t(sc_e + 127);
                }
            }
        } else if (!do_rope) {
            const uint r_sub = lane >> 4;
            const uint c4    = (lane & 15u) * 4u;
            for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
                const uint r = r_base + r_sub;
                if (r >= uint(BM)) continue;
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
                *reinterpret_cast<device uint2*>(Q + size_t(m) * size_t(P.N) + n0 + c4) =
                    uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
            }
        } else {
            #pragma clang fp contract(off)
            for (uint r = sg_id; r < uint(BM); r += 4u) {
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                if (n0 + 2u * lane + 1u >= P.N) continue;
                device bfloat* qrow = Q + size_t(m) * size_t(P.N) + n0;
                const float a = float(bfloat(tg_pool[r * 64u + 2u * lane]));
                const float b = float(bfloat(tg_pool[r * 64u + 2u * lane + 1u]));
                const uint pos = (P.rope_mode == kRopeModeChunkTable)
                    ? m
                    : p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                *reinterpret_cast<device uint*>(qrow + 2u * lane) =
                    as_type<uint>(bfloat2(bfloat((a * c) - (b * s)), bfloat((a * s) + (b * c))));
            }
        }
    }
}

#define P4_DEF_WQB_NAX_SCHED(NAME, BM, SK_FLAG, GM_FLAG, LF_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_wqb_rope_nax<BM, SK_FLAG, GM_FLAG, LF_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

#define P4_DEF_WQB_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
    P4_DEF_WQB_NAX_SCHED(NAME, BM, SK_FLAG, GM_FLAG, false)

P4_DEF_WQB_NAX(k_p4_wqb_rope_bm64_sk1,    64, false, false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm64_skn,    64, true,  false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm48_sk1,    48, false, false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm48_skn,    48, true,  false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm32_sk1,    32, false, false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm32_skn,    32, true,  false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm16_sk1,    16, false, false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm16_skn,    16, true,  false)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm64_sk1_gm, 64, false, true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm64_skn_gm, 64, true,  true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm48_sk1_gm, 48, false, true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm48_skn_gm, 48, true,  true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm32_sk1_gm, 32, false, true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm32_skn_gm, 32, true,  true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm16_sk1_gm, 16, false, true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm16_skn_gm, 16, true,  true)
P4_DEF_WQB_NAX(k_p4_wqb_rope_bm24_sk1_gm, 24, false, true)
P4_DEF_WQB_NAX_SCHED(k_p4_wqb_rope_bm64_sk1_lf,    64, false, false, true)
P4_DEF_WQB_NAX_SCHED(k_p4_wqb_rope_bm64_sk1_gm_lf, 64, false, true,  true)

// ============================================================================
// 6. RUNTIME-M-GUARDED STRIDED wo_a (8 x [1024, 4096]) + FUSED ACT_QUANT
//    0 OOB at M = 1, 37, 255, 2048, 4096, 8192! Uniform simd_max!
// ============================================================================
template <int BM, bool SPLIT_K, bool GUARD_M, bool LOAD_FIRST = false>
static inline void p4_run_woa_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_buf)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_buf);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    // UP6-P12 grp-major G=16 swap: keeps grp (0..7) OUTER so each 4.004 MiB W_grp stays pinned
    // in dual-die SLC and X is read 1.00x (288.03 MiB/L flat across all schedulers & 16-24 MiB/die).
    // UP1-P03: explicit P.SK == 0u guard & exact n_tiles_total grp_w bound.
    const uint n_tiles_total = (P.N + uint(BN) - 1u) / uint(BN);
    if (P.SK == 0u) return;
    const uint n_m_tiles = (P.M + uint(BM) - 1u) / uint(BM);
    const uint lin = tgid3.y * grid3.x + tgid3.x;
    const uint grp = lin / (16u * n_m_tiles);
    const uint rem = lin % (16u * n_m_tiles);
    const uint grp_base = grp * 16u;
    if (grp_base >= n_tiles_total) return;
    const uint grp_w = min(16u, n_tiles_total - grp_base);
    const uint n0  = (grp_base + (rem % grp_w)) * 64u;
    const uint m0  = (rem / grp_w) * uint(BM);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    const uint64_t grp_stride = (P.a_grp_stride_elems != 0ull) ? P.a_grp_stride_elems : 4096ull;
    const uint64_t row_stride = (P.a_row_stride_elems != 0ull) ? P.a_row_stride_elems : 32768ull;
    device bfloat* X_dev = reinterpret_cast<device bfloat*>(P.a_ptr) + size_t(grp) * size_t(grp_stride);
    const device uint*  W_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X_dev, dextents<int, 2>(4096, int(P.M)), array<int, 2>{1, int(row_stride)});
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        if (n_glob >= P.N) {
            threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(Wdst + r_loc * 64u + h_k * 32u);
            dst_u4[0] = uint4(0u); dst_u4[1] = uint4(0u); dst_u4[2] = uint4(0u); dst_u4[3] = uint4(0u);
            return;
        }
        const uchar sc = S_dev[size_t(nb_glob) * 128u + size_t(k >> 5) + size_t(h_k)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            W_dev + size_t(n_glob) * 1024u + size_t(k >> 2) + size_t(h_k * 8u));
        p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        if (LOAD_FIRST) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, Ws0);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k + BK < k1) {
        if (LOAD_FIRST) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        }
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) {
            cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        } else {
            cT.store(tP.slice(int(n0), int(m0)));
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_buf, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            const bool row_ok = (!GUARD_M) || (m0 + r < P.M);
            const bool col0_ok = row_ok && (n0 + lane < P.N);
            const float v0 = col0_ok ? float(bfloat(tg_buf[r * 64u + lane])) : 0.0f;
            const int e0 = p4_act_scale_exp(max(simd_max(abs(v0)), 1e-4f));
            if (row_ok && (n0 + 64u <= P.N)) {
                const ushort b0 = as_type<ushort>(p4_act_quant_bf16_exp(v0, e0));
                const ushort b0_hi = simd_shuffle_down(b0, 1u);
                const uint p0 = uint(b0) | (uint(b0_hi) << 16);
                const uint p0_hi = simd_shuffle_down(p0, 2u);

                const float v1 = float(bfloat(tg_buf[r * 64u + 32u + lane]));
                const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
                const ushort b1 = as_type<ushort>(p4_act_quant_bf16_exp(v1, e1));
                const ushort b1_hi = simd_shuffle_down(b1, 1u);
                const uint p1 = uint(b1) | (uint(b1_hi) << 16);
                const uint p1_hi = simd_shuffle_down(p1, 2u);

                if ((lane & 3u) == 0u) {
                    device bfloat* yrow = Yq + size_t(m0 + r) * size_t(P.N) + n0 + lane;
                    *reinterpret_cast<device uint2*>(yrow) = uint2(p0, p0_hi);
                    *reinterpret_cast<device uint2*>(yrow + 32u) = uint2(p1, p1_hi);
                }
            } else {
                if (col0_ok) {
                    Yq[size_t(m0 + r) * size_t(P.N) + n0 + lane] = p4_act_quant_bf16_exp(v0, e0);
                }
                const bool col1_ok = row_ok && (n0 + 32u + lane < P.N);
                const float v1 = col1_ok ? float(bfloat(tg_buf[r * 64u + 32u + lane])) : 0.0f;
                const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
                if (col1_ok) {
                    Yq[size_t(m0 + r) * size_t(P.N) + n0 + 32u + lane] = p4_act_quant_bf16_exp(v1, e1);
                }
            }
        }
    }
}

#define P4_DEF_WOA_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid  [[threadgroup_position_in_grid]], \
    uint3 grid3 [[threadgroups_per_grid]], \
    uint  tid   [[thread_index_in_threadgroup]], \
    uint  sg    [[simdgroup_index_in_threadgroup]], \
    uint  lane  [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_buf[4096]; \
    p4_run_woa_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid3, tid, sg, lane, tg_buf); \
}

P4_DEF_WOA_NAX(k_p4_woa_bm64_sk1,    64, false, false)
P4_DEF_WOA_NAX(k_p4_woa_bm64_skn,    64, true,  false)
P4_DEF_WOA_NAX(k_p4_woa_bm48_sk1,    48, false, false)
P4_DEF_WOA_NAX(k_p4_woa_bm48_skn,    48, true,  false)
P4_DEF_WOA_NAX(k_p4_woa_bm32_sk1,    32, false, false)
P4_DEF_WOA_NAX(k_p4_woa_bm32_skn,    32, true,  false)
P4_DEF_WOA_NAX(k_p4_woa_bm16_sk1,    16, false, false)
P4_DEF_WOA_NAX(k_p4_woa_bm16_skn,    16, true,  false)
P4_DEF_WOA_NAX(k_p4_woa_bm64_sk1_gm, 64, false, true)
P4_DEF_WOA_NAX(k_p4_woa_bm64_skn_gm, 64, true,  true)
P4_DEF_WOA_NAX(k_p4_woa_bm48_sk1_gm, 48, false, true)
P4_DEF_WOA_NAX(k_p4_woa_bm48_skn_gm, 48, true,  true)
P4_DEF_WOA_NAX(k_p4_woa_bm32_sk1_gm, 32, false, true)
P4_DEF_WOA_NAX(k_p4_woa_bm32_skn_gm, 32, true,  true)
P4_DEF_WOA_NAX(k_p4_woa_bm16_sk1_gm, 16, false, true)
P4_DEF_WOA_NAX(k_p4_woa_bm16_skn_gm, 16, true,  true)
P4_DEF_WOA_NAX(k_p4_woa_bm24_sk1_gm, 24, false, true)

// ============================================================================
// 7. FUSED SHARED_W13 (W1+W3 interleaved BN=64: [0..31]=W1, [32..63]=W3) +
//    SwiGLU (upper-only gate<=10, up in [-10,10]) + group-32 act_quant!
// ============================================================================
template <int BM, bool SPLIT_K, bool GUARD_M, int NSG = 4, bool LOAD_FIRST = false>
static inline void p4_run_shared_w13_swiglu_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    static_assert(!(BM == 128 && !SPLIT_K), "BM=128 SwiGLU requires SPLIT_K=true (32 KiB acc exceeds 16 KiB tg_pool)");
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n32_tile = tgid.x;
    const uint n0 = n32_tile * 32u;
    if (GUARD_M && (m0 >= P.M || n0 >= P.N1)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  W1_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S1_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);
    const device uint*  W3_dev = reinterpret_cast<const device uint*>(P.b2_ptr);
    const device uchar* S3_dev = reinterpret_cast<const device uchar*>(P.bs2d_2_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        if constexpr (NSG == 4) {
            const uint r_loc  = tid >> 1;
            const uint h_k    = tid & 1u;
            const bool is_w3  = (r_loc >= 32u);
            const uint n_glob = n0 + (r_loc & 31u);
            const uchar sc = (is_w3 ? S3_dev : S1_dev)[size_t(n32_tile) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                (is_w3 ? W3_dev : W1_dev) + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        } else {
            // NSG == 8 (256 thr): 16 FP8 weights/thread (0 B AGX3 stack!)
            const uint r_loc  = tid >> 2;
            const uint q_k    = tid & 3u;
            const uint g_h    = q_k >> 1;
            const bool is_w3  = (r_loc >= 32u);
            const uint n_glob = n0 + (r_loc & 31u);
            const uchar sc = (is_w3 ? S3_dev : S1_dev)[size_t(n32_tile) * size_t(K32) + size_t(k >> 5) + size_t(g_h)];
            const uint4 wv = reinterpret_cast<const device uint4*>(
                (is_w3 ? W3_dev : W1_dev) + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(q_k * 4u))[0];
            p4_decode_fp8_16_to_tg(wv, sc, Wdst + r_loc * 64u + q_k * 16u);
        }
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        if constexpr (LOAD_FIRST) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, Ws0);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k + BK < k1) {
        if constexpr (LOAD_FIRST) {
            load_w(k + BK, Ws1);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else {
            run_step(k, tB0);
            load_w(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        }
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if constexpr (SPLIT_K) {
        const uint p_cols = P.N1 * 2u;
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(p_cols);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(p_cols), int(P.M)));
        if (!GUARD_M || full_m) {
            cT.store(tP.slice<BN, BM>(int(n32_tile * 64u), int(m0)));
        } else {
            cT.store(tP.slice(int(n32_tile * 64u), int(m0)));
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);
        const float lim = P.swiglu_limit;
        for (uint r = sg_id; r < uint(BM); r += uint(NSG)) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            float g = float(bfloat(tg_pool[r * 64u + lane]));
            float u = float(bfloat(tg_pool[r * 64u + 32u + lane]));
            if (lim > 0.0f) {
                g = min(g, lim);
                u = clamp(u, -lim, lim);
            }
            const float h = float(bfloat((g / (1.0f + metal::precise::exp(-g))) * u));
            const float s = p4_act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq[size_t(m0 + r) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16(h, s);
        }
    }
}

#define P4_DEF_SWIGLU_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_shared_w13_swiglu_nax<BM, SK_FLAG, GM_FLAG, 4, false>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

#define P4_DEF_SWIGLU_NAX_EX(NAME, BM, SK_FLAG, GM_FLAG, NSG, LF_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_shared_w13_swiglu_nax<BM, SK_FLAG, GM_FLAG, NSG, LF_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm64_sk1,    64, false, false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm64_skn,    64, true,  false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm48_sk1,    48, false, false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm48_skn,    48, true,  false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm32_sk1,    32, false, false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm32_skn,    32, true,  false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm16_sk1,    16, false, false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm16_skn,    16, true,  false)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm64_sk1_gm, 64, false, true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm64_skn_gm, 64, true,  true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm48_sk1_gm, 48, false, true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm48_skn_gm, 48, true,  true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm32_sk1_gm, 32, false, true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm32_skn_gm, 32, true,  true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm16_sk1_gm, 16, false, true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm16_skn_gm, 16, true,  true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm24_sk1_gm, 24, false, true)
P4_DEF_SWIGLU_NAX(k_p4_shared_w13_swiglu_bm24_skn_gm, 24, true,  true)

// NP-4 / RT2-D2 Suite 4a: BM=128 NSG=8 SK=2 LF strictly for shared_w13_swiglu at M in [208..320]!
P4_DEF_SWIGLU_NAX_EX(k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf,    128, true, false, 8, true)
P4_DEF_SWIGLU_NAX_EX(k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf_gm, 128, true, true,  8, true)

// ============================================================================
// 7B. DUAL-MATMUL2D BM={72,96,128} NSG=8 AT EXACT 16,384 B TGMem (SK=1 & SK=N)
//     (Keeps cT0/cT1 in registers; strip-fuses one <=64x64 slab at a time!)
// ============================================================================
union P4Tg16K {
    bfloat ws[2][64 * 64];  // 16,384 B
    float  cf[64 * 64];     // 16,384 B
};
static_assert(sizeof(P4Tg16K) == 16384u, "P4Tg16K must be EXACT 16,384 B");

template <int BM0, int BM1, bool SPLIT_K, bool LOAD_FIRST, int OP_KIND>
// OP_KIND: 0=dense_bf16, 1=woa_aq, 2=swiglu_aq, 3=wqb_rope
static inline void p4_run_dual_ct_16k_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup P4Tg16K& tg)
{
    constexpr int BN = 64, BK = 64, NSG = 8;
    constexpr int BM = BM0 + BM1;
    constexpr auto d0 = matmul2d_descriptor(BM0, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d1 = matmul2d_descriptor(BM1, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroups<NSG>> op0;
    matmul2d<d1, execution_simdgroups<NSG>> op1;

    uint2 tgid;
    uint m0, n0, n32_tile = 0u, grp = 0u;
    if (OP_KIND == 1) {
        grp = tgid3.x >> 4;
        const uint2 loc_swz = p4_swizzle_tgid(uint2(tgid3.x & 15u, tgid3.y), uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), P.swizzle_g);
        tgid = uint2(grp * 16u + loc_swz.x, loc_swz.y);
        n0 = tgid.x * 64u;
        m0 = tgid.y * uint(BM);
    } else if (OP_KIND == 2) {
        tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
        n32_tile = tgid.x;
        n0 = n32_tile * 32u;
        m0 = tgid.y * uint(BM);
    } else {
        tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
        n0 = tgid.x * uint(BN);
        m0 = tgid.y * uint(BM);
    }
    const uint n_lim = (OP_KIND == 2) ? P.N1 : P.N;
    if (m0 >= P.M || n0 >= n_lim) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);

    const bool use_second = (OP_KIND == 0) && (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;

    device bfloat* A_dev = (OP_KIND == 1)
        ? (reinterpret_cast<device bfloat*>(P.a_ptr) + size_t(grp) * 4096u)
        : reinterpret_cast<device bfloat*>(P.a_ptr);
    const int a_stride_row = (OP_KIND == 1) ? 32768 : int(P.K);
    auto tA = (OP_KIND == 1)
        ? tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(4096, int(P.M)), array<int, 2>{1, a_stride_row})
        : tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(&tg.ws[0][0], extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(&tg.ws[1][0], extents<int, BK, BN>());

    auto sA0i = tA.slice<BK, BM0>(k0, int(m0));
    auto sA1i = tA.slice<BK, BM1>(k0, int(m0 + uint(BM0)));
    auto cT0 = op0.template get_destination_cooperative_tensor<decltype(sA0i), decltype(tB0), float>();
    auto cT1 = op1.template get_destination_cooperative_tensor<decltype(sA1i), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) cT0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) cT1[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const uint r_w = tid >> 2;
    const uint q   = tid & 3u;
    const uint h_k = q >> 1;
    const uint q_in = q & 1u;

    const device uint*  W_dev  = reinterpret_cast<const device uint*>((use_second || (OP_KIND == 2 && r_w >= 32u)) ? P.b2_ptr : P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>((use_second || (OP_KIND == 2 && r_w >= 32u)) ? P.bs2d_2_ptr : P.bs2d_ptr);
    const uint n_glob  = (OP_KIND == 2) ? (n0 + (r_w & 31u)) : (n_loc_base + r_w);
    const uint nb_glob = (OP_KIND == 2) ? n32_tile : (n_glob >> 5);
    const bool valid_rw = (OP_KIND == 2) ? (n_glob < P.N1) : (OP_KIND == 0 ? (n_glob < (use_second ? (P.N - P.N1) : P.N1)) : (n_glob < P.N));

    auto load_w = [&](int k_off, uint buf_idx) {
        threadgroup bfloat* dst = &tg.ws[buf_idx][r_w * 64u + q * 16u];
        if (!valid_rw) {
            threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
            d4[0] = uint4(0u); d4[1] = uint4(0u);
            return;
        }
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k_off >> 5) + size_t(h_k)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            W_dev + size_t(n_glob) * size_t(K_u32) + size_t(k_off >> 2) + size_t(q * 4u));
        bfloat tmp[16];
        if (__builtin_expect((!kP4CheckWeightNan) && (kP4FastSc10To246 || (sc >= 10u && sc <= 246u)), 1)) {
            const float scale = as_type<float>(uint(sc + 8u) << 23);
            const uint p0 = bp->x, p1 = bp->y, p2 = bp->z, p3 = bp->w;
            const uint ps[4] = {p0, p1, p2, p3};
            threadgroup uint2* d2 = reinterpret_cast<threadgroup uint2*>(dst);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i) {
                const uint a = ps[2 * i], b = ps[2 * i + 1];
                const float2 a02 = float2(as_type<half2>(((a & 0x00800080u) << 8) | ((a & 0x007F007Fu) << 7))) * scale;
                const uint qa = a >> 8;
                const float2 a13 = float2(as_type<half2>(((qa & 0x00800080u) << 8) | ((qa & 0x007F007Fu) << 7))) * scale;
                const float2 b02 = float2(as_type<half2>(((b & 0x00800080u) << 8) | ((b & 0x007F007Fu) << 7))) * scale;
                const uint qb = b >> 8;
                const float2 b13 = float2(as_type<half2>(((qb & 0x00800080u) << 8) | ((qb & 0x007F007Fu) << 7))) * scale;
                d2[i * 2]     = uint2(as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                                      as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))));
                d2[i * 2 + 1] = uint2(as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                                      as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
            }
            (void)q_in;
        } else {
            p4_decode_fp8_x4_edge(bp->x, sc, tmp + 0);
            p4_decode_fp8_x4_edge(bp->y, sc, tmp + 4);
            p4_decode_fp8_x4_edge(bp->z, sc, tmp + 8);
            p4_decode_fp8_x4_edge(bp->w, sc, tmp + 12);
            threadgroup packed_bfloat4* d4 = reinterpret_cast<threadgroup packed_bfloat4*>(dst);
            d4[0] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
            d4[1] = packed_bfloat4(tmp[4], tmp[5], tmp[6], tmp[7]);
            d4[2] = packed_bfloat4(tmp[8], tmp[9], tmp[10], tmp[11]);
            d4[3] = packed_bfloat4(tmp[12], tmp[13], tmp[14], tmp[15]);
        }
    };

    const bool full_m0 = (m0 + uint(BM0) <= P.M);
    const bool has_m1  = (m0 + uint(BM0) < P.M);
    const bool full_m1 = (m0 + uint(BM) <= P.M);
    auto run_step = [&](int k, thread auto& tB) {
        if (full_m0) { auto sA0 = tA.slice<BK, BM0>(k, int(m0)); op0.run(sA0, tB, cT0); }
        else         { auto sA0 = tA.slice(k, int(m0)); op0.run(sA0, tB, cT0); }
        if (has_m1) {
            if (full_m1) { auto sA1 = tA.slice<BK, BM1>(k, int(m0 + uint(BM0))); op1.run(sA1, tB, cT1); }
            else         { auto sA1 = tA.slice(k, int(m0 + uint(BM0))); op1.run(sA1, tB, cT1); }
        }
    };

    load_w(k0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        if (LOAD_FIRST) {
            load_w(k + BK, 1u);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, 0u);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            run_step(k, tB0);
            load_w(k + BK, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k + BK < k1) {
        if (LOAD_FIRST) {
            load_w(k + BK, 1u);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else {
            run_step(k, tB0);
            load_w(k + BK, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        }
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        const uint p_cols = (OP_KIND == 2) ? (P.N1 * 2u) : P.N;
        const int p_n0    = (OP_KIND == 2) ? int(n32_tile * 64u) : int(n0);
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(p_cols);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(p_cols), int(P.M)));
        if (full_m0) cT0.store(tP.slice<BN, BM0>(p_n0, int(m0)));
        else         cT0.store(tP.slice(p_n0, int(m0)));
        if (has_m1) {
            if (full_m1) cT1.store(tP.slice<BN, BM1>(p_n0, int(m0 + uint(BM0))));
            else         cT1.store(tP.slice(p_n0, int(m0 + uint(BM0))));
        }
        return;
    }

    auto flush_strip = [&](threadgroup float* cf, uint m0_sub, uint sub_bm) {
        if (OP_KIND == 0) {
            const bool split_out = (P.c2_ptr != 0ull);
            device bfloat* C_out = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
            const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
            const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);
            const uint r_sub = lane >> 4;
            const uint c4    = (lane & 15u) * 4u;
            for (uint r_base = sg_id * 2u; r_base < sub_bm; r_base += 16u) {
                const uint r = r_base + r_sub;
                if (r >= sub_bm || m0_sub + r >= P.M || n0 + c4 >= P.N) continue;
                const float4 v = *reinterpret_cast<const threadgroup float4*>(cf + r * 64u + c4);
                *reinterpret_cast<device uint2*>(C_out + size_t(m0_sub + r) * c_stride + c_col0 + c4) =
                    uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
            }
        } else if (OP_KIND == 1) {
            device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
            for (uint rm = sg_id; rm < sub_bm; rm += uint(NSG)) {
                const bool row_ok = (m0_sub + rm < P.M);
                const bool c0_ok = row_ok && (n0 + lane < P.N);
                const float v0 = c0_ok ? float(bfloat(cf[rm * 64u + lane])) : 0.0f;
                const int e0 = p4_act_scale_exp(max(simd_max(abs(v0)), 1e-4f));
                if (c0_ok) Yq[size_t(m0_sub + rm) * 8192u + n0 + lane] = p4_act_quant_bf16_exp(v0, e0);
                const bool c1_ok = row_ok && (n0 + 32u + lane < P.N);
                const float v1 = c1_ok ? float(bfloat(cf[rm * 64u + 32u + lane])) : 0.0f;
                const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
                if (c1_ok) Yq[size_t(m0_sub + rm) * 8192u + n0 + 32u + lane] = p4_act_quant_bf16_exp(v1, e1);
            }
        } else if (OP_KIND == 2) {
            device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);
            const float lim = P.swiglu_limit;
            for (uint rm = sg_id; rm < sub_bm; rm += uint(NSG)) {
                const bool valid = (m0_sub + rm < P.M) && (n0 + lane < P.N1);
                const float g = valid ? min(float(bfloat(cf[rm * 64u + lane])), lim) : 0.0f;
                const float u = valid ? clamp(float(bfloat(cf[rm * 64u + 32u + lane])), -lim, lim) : 0.0f;
                const float h = valid ? float(bfloat((g / (1.0f + metal::precise::exp(-g))) * u)) : 0.0f;
                const int ce = p4_act_scale_exp(max(simd_max(abs(h)), 1e-4f));
                if (valid) Hq[size_t(m0_sub + rm) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16_exp(h, ce);
            }
        } else {
            device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
            const bool do_rope = (((n0 >> 6) & 7u) == 7u);
            if (!do_rope) {
                const uint r_sub = lane >> 4;
                const uint c4    = (lane & 15u) * 4u;
                for (uint r_base = sg_id * 2u; r_base < sub_bm; r_base += 16u) {
                    const uint r = r_base + r_sub;
                    if (r >= sub_bm || m0_sub + r >= P.M || n0 + c4 >= P.N) continue;
                    const float4 v = *reinterpret_cast<const threadgroup float4*>(cf + r * 64u + c4);
                    *reinterpret_cast<device uint2*>(Q + size_t(m0_sub + r) * size_t(P.N) + n0 + c4) =
                        uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
                }
            } else {
                #pragma clang fp contract(off)
                for (uint rm = sg_id; rm < sub_bm; rm += uint(NSG)) {
                    const uint gm = m0_sub + rm;
                    if (gm >= P.M || n0 + 2u * lane + 1u >= P.N) continue;
                    const float a = float(bfloat(cf[rm * 64u + 2u * lane]));
                    const float b = float(bfloat(cf[rm * 64u + 2u * lane + 1u]));
                    const uint pos = p4_resolve_rope_pos(gm, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                    float c, s;
                    p4_load_rope_cs_row(pos, gm, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                    Q[size_t(gm) * size_t(P.N) + n0 + 2u * lane]      = bfloat((a * c) - (b * s));
                    Q[size_t(gm) * size_t(P.N) + n0 + 2u * lane + 1u] = bfloat((a * s) + (b * c));
                }
            }
        }
    };

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tTg0 = tensor<threadgroup float, extents<int, BN, BM0>, tensor_inline>(&tg.cf[0], extents<int, BN, BM0>());
    cT0.store(tTg0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    flush_strip(&tg.cf[0], m0, uint(BM0));
    if (has_m1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tTg1 = tensor<threadgroup float, extents<int, BN, BM1>, tensor_inline>(&tg.cf[0], extents<int, BN, BM1>());
        cT1.store(tTg1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        flush_strip(&tg.cf[0], m0 + uint(BM0), uint(BM1));
    }
}

#define P4_DEF_DUAL_CT_16K(NAME, BM0, BM1, SK_FLAG, LF_FLAG, OP_KIND) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup P4Tg16K tg; \
    p4_run_dual_ct_16k_nax<BM0, BM1, SK_FLAG, LF_FLAG, OP_KIND>(P, tgid, grid, tid, sg, lane, tg); \
}

P4_DEF_DUAL_CT_16K(k_p4_dense_bm128_sk1_rf,    64, 64, false, false, 0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm128_sk1_lf,    64, 64, false, true,  0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm128_skn_rf,    64, 64, true,  false, 0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm128_skn_lf,    64, 64, true,  true,  0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm96_sk1_rf,     64, 32, false, false, 0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm96_skn_rf,     64, 32, true,  false, 0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm72_sk1_rf,     40, 32, false, false, 0)
P4_DEF_DUAL_CT_16K(k_p4_dense_bm72_skn_rf,     40, 32, true,  false, 0)
P4_DEF_DUAL_CT_16K(k_p4_swiglu_bm128_sk1_lf,   64, 64, false, true,  2)
P4_DEF_DUAL_CT_16K(k_p4_swiglu_bm128_skn_lf,   64, 64, true,  true,  2)
P4_DEF_DUAL_CT_16K(k_p4_swiglu_bm96_sk1_rf,    64, 32, false, false, 2)
P4_DEF_DUAL_CT_16K(k_p4_swiglu_bm96_skn_rf,    64, 32, true,  false, 2)
P4_DEF_DUAL_CT_16K(k_p4_woa_bm128_sk1_rf,      64, 64, false, false, 1)
P4_DEF_DUAL_CT_16K(k_p4_woa_bm96_sk1_rf,       64, 32, false, false, 1)
P4_DEF_DUAL_CT_16K(k_p4_wqb_bm128_sk1_rf,      64, 64, false, false, 3)
P4_DEF_DUAL_CT_16K(k_p4_wqb_bm96_sk1_rf,       64, 32, false, false, 3)

// ============================================================================
// 7C. EXACT 16,384 B WbTg16K SPIN-FREE LAST-ARRIVER SPLIT-K (SK == 2 ONLY!)
//     Ported faithfully from RT2-D2 probes/rt2_d2_better_wheels.metal:
//       - Non-coherent cT.store(my_part) (TEST A compiler law!)
//       - is_last aliased inside tg.ws[0][0] (EXACT 16,384 B TGMem!)
//       - 128 B-padded done_ptr (stride 32 uints/tile) at P4DenseGemmArgs::_pad[1..2]
//       - Uniform post-exit mem_device | mem_threadgroup barrier (RT1-D2-13!)
//       - coherent(device) float4* / float* peer_part reads!
// ============================================================================
template <int SUB_BM, int NSG, int OP_KIND>
static inline void p4_wb_fuse_strip_64(
    threadgroup float* cf,
    const device coherent(device) float* peer_part,
    constant P4DenseGemmArgs& P,
    uint m0_sub,
    uint n0,
    uint n32_tile,
    uint sk,
    uint sg_id,
    uint lane)
{
    if (OP_KIND == 2) {
        // BN=64 interleaved layout: gate in [0..31], up in [32..63]
        const uint p_cols = P.N1 * 2u;
        const uint p_n0   = n32_tile * 64u;
        const float lim   = P.swiglu_limit;
        device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);
        for (uint rm = sg_id; rm < uint(SUB_BM); rm += uint(NSG)) {
            const uint gm = m0_sub + rm;
            if (gm >= P.M) continue;
            const bool valid = (n0 + lane < P.N1);
            const size_t p_row = size_t(gm) * size_t(p_cols) + size_t(p_n0);
            float g_val = 0.0f, u_val = 0.0f;
            if (valid) {
                const float g_my = cf[rm * 64u + lane];
                const float g_pr = peer_part[p_row + lane];
                const float u_my = cf[rm * 64u + 32u + lane];
                const float u_pr = peer_part[p_row + 32u + lane];
                g_val = min(float(bfloat((sk == 0u) ? (g_my + g_pr) : (g_pr + g_my))), lim);
                u_val = clamp(float(bfloat((sk == 0u) ? (u_my + u_pr) : (u_pr + u_my))), -lim, lim);
            }
            const float h = valid ? float(bfloat((g_val / (1.0f + metal::precise::exp(-g_val))) * u_val)) : 0.0f;
            const int ce = p4_act_scale_exp(max(simd_max(abs(h)), 1e-4f));
            if (valid) {
                Hq[size_t(gm) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16_exp(h, ce);
            }
        }
    } else if (OP_KIND == 1) {
        // Grouped wo_a + act_quant (2 groups of 32 cols per row)
        device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
        for (uint g_lin = sg_id; g_lin < uint(SUB_BM * 2); g_lin += uint(NSG)) {
            const uint rm = g_lin >> 1;
            const uint cn = (g_lin & 1u) * 32u + lane;
            const uint gm = m0_sub + rm;
            const bool valid = (gm < P.M) && (n0 + cn < P.N);
            float sum = 0.0f;
            if (valid) {
                const float my_v = cf[rm * 64u + cn];
                const float pr_v = peer_part[size_t(gm) * size_t(P.N) + (n0 + cn)];
                sum = (sk == 0u) ? (my_v + pr_v) : (pr_v + my_v);
            }
            const float v = valid ? float(bfloat(sum)) : 0.0f;
            const int ce = p4_act_scale_exp(max(simd_max(abs(v)), 1e-4f));
            if (valid) {
                Yq[size_t(gm) * 8192u + (n0 + cn)] = p4_act_quant_bf16_exp(v, ce);
            }
        }
    } else if (OP_KIND == 3) {
        // wq_b + mandatory pre-RoPE bf16 round + RoPE
        device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
        const bool do_rope = (((n0 >> 6) & 7u) == 7u);
        if (!do_rope) {
            const uint r_sub = lane >> 4;
            const uint c4    = (lane & 15u) * 4u;
            const device coherent(device) float4* peer4 = reinterpret_cast<const device coherent(device) float4*>(peer_part);
            for (uint r_base = sg_id * 2u; r_base < uint(SUB_BM); r_base += uint(NSG * 2)) {
                const uint r = r_base + r_sub;
                const uint gm = m0_sub + r;
                if (r >= uint(SUB_BM) || gm >= P.M || n0 + c4 >= P.N) continue;
                const float4 my4 = *reinterpret_cast<const threadgroup float4*>(cf + r * 64u + c4);
                const float4 pr4 = peer4[(size_t(gm) * size_t(P.N) + n0 + c4) >> 2];
                const float4 s4  = (sk == 0u) ? (my4 + pr4) : (pr4 + my4);
                *reinterpret_cast<device uint2*>(Q + size_t(gm) * size_t(P.N) + n0 + c4) =
                    uint2(as_type<uint>(bfloat2(bfloat(s4.x), bfloat(s4.y))),
                          as_type<uint>(bfloat2(bfloat(s4.z), bfloat(s4.w))));
            }
        } else {
            #pragma clang fp contract(off)
            for (uint rm = sg_id; rm < uint(SUB_BM); rm += uint(NSG)) {
                const uint gm = m0_sub + rm;
                if (gm >= P.M || n0 + 2u * lane + 1u >= P.N) continue;
                const size_t p_idx = size_t(gm) * size_t(P.N) + n0 + 2u * lane;
                const float a_my = cf[rm * 64u + 2u * lane];
                const float a_pr = peer_part[p_idx];
                const float b_my = cf[rm * 64u + 2u * lane + 1u];
                const float b_pr = peer_part[p_idx + 1u];
                const float a = float(bfloat((sk == 0u) ? (a_my + a_pr) : (a_pr + a_my)));
                const float b = float(bfloat((sk == 0u) ? (b_my + b_pr) : (b_pr + b_my)));
                const uint pos = p4_resolve_rope_pos(gm, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, gm, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                Q[p_idx]      = bfloat((a * c) - (b * s));
                Q[p_idx + 1u] = bfloat((a * s) + (b * c));
            }
        }
    } else {
        // Dense BF16 (single or dual-matrix c2_ptr) with vectorized coherent float4 peer read
        const bool use_second = (P.b2_ptr != 0ull) && (n0 >= P.N1);
        const bool split_out  = (P.c2_ptr != 0ull);
        const uint n_loc_base = use_second ? (n0 - P.N1) : n0;
        device bfloat* C_out  = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
        const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
        const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);
        const uint r_sub = lane >> 4;
        const uint c4    = (lane & 15u) * 4u;
        const device coherent(device) float4* peer4 = reinterpret_cast<const device coherent(device) float4*>(peer_part);
        for (uint r_base = sg_id * 2u; r_base < uint(SUB_BM); r_base += uint(NSG * 2)) {
            const uint r = r_base + r_sub;
            const uint gm = m0_sub + r;
            if (r >= uint(SUB_BM) || gm >= P.M || n0 + c4 >= P.N) continue;
            const float4 my4 = *reinterpret_cast<const threadgroup float4*>(cf + r * 64u + c4);
            const float4 pr4 = peer4[(size_t(gm) * size_t(P.N) + n0 + c4) >> 2];
            const float4 s4  = (sk == 0u) ? (my4 + pr4) : (pr4 + my4);
            *reinterpret_cast<device uint2*>(C_out + size_t(gm) * c_stride + c_col0 + c4) =
                uint2(as_type<uint>(bfloat2(bfloat(s4.x), bfloat(s4.y))),
                      as_type<uint>(bfloat2(bfloat(s4.z), bfloat(s4.w))));
        }
    }
}

template <int BM0, int BM1, int NSG, bool LOAD_FIRST, int OP_KIND>
static inline void p4_run_wb_16k(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup P4Tg16K& tg)
{
    constexpr int BN = 64, BK = 64;
    constexpr int BM = BM0 + BM1;
    constexpr bool DUAL_CT = (BM1 > 0);
    constexpr int EFF_BM1 = DUAL_CT ? BM1 : 32; // unused when !DUAL_CT
    constexpr auto d0 = matmul2d_descriptor(BM0, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d1 = matmul2d_descriptor(EFF_BM1, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroups<NSG>> op0;
    matmul2d<d1, execution_simdgroups<NSG>> op1;

    uint2 tgid;
    uint m0, n0, n32_tile = 0u, grp = 0u;
    if (OP_KIND == 1) {
        grp = tgid3.x >> 4;
        const uint2 loc_swz = p4_swizzle_tgid(uint2(tgid3.x & 15u, tgid3.y), uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), P.swizzle_g);
        tgid = uint2(grp * 16u + loc_swz.x, loc_swz.y);
        n0 = tgid.x * 64u;
        m0 = tgid.y * uint(BM);
    } else if (OP_KIND == 2) {
        tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
        n32_tile = tgid.x;
        n0 = n32_tile * 32u;
        m0 = tgid.y * uint(BM);
    } else {
        tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
        n0 = tgid.x * uint(BN);
        m0 = tgid.y * uint(BM);
    }
    const uint n_lim = (OP_KIND == 2) ? P.N1 : P.N;
    const uint sk = tgid3.z;
    if (P.SK != 2u || grid3.z != 2u || m0 >= P.M || n0 >= n_lim || P.done_ptr == 0ull) return;

    const uint k_half = P.K >> 1;
    const int k0 = int(sk * k_half);
    const int k1 = k0 + int(k_half);

    const bool use_second = (OP_KIND == 0) && (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;

    device bfloat* A_dev = (OP_KIND == 1)
        ? (reinterpret_cast<device bfloat*>(P.a_ptr) + size_t(grp) * 4096u)
        : reinterpret_cast<device bfloat*>(P.a_ptr);
    auto tA = (OP_KIND == 1)
        ? tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(4096, int(P.M)), array<int, 2>{1, 32768})
        : tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(&tg.ws[0][0], extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(&tg.ws[1][0], extents<int, BK, BN>());

    auto sA0i = tA.slice<BK, BM0>(k0, int(m0));
    auto sA1i = tA.slice<BK, EFF_BM1>(k0, int(m0 + uint(BM0)));
    auto cT0 = op0.template get_destination_cooperative_tensor<decltype(sA0i), decltype(tB0), float>();
    auto cT1 = op1.template get_destination_cooperative_tensor<decltype(sA1i), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) cT0[i] = 0.0f;
    if (DUAL_CT) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT1.get_capacity(); ++i) cT1[i] = 0.0f;
    }

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const uint n_threads = uint(NSG * 32);
    const uint q_mask  = (NSG == 8) ? 3u : 1u;
    const uint r_w = (NSG == 8) ? (tid >> 2u) : (tid >> 1u);
    const uint q   = tid & q_mask;
    const uint h_k = (NSG == 8) ? (q >> 1) : q;

    const device uint*  W_dev  = reinterpret_cast<const device uint*>((use_second || (OP_KIND == 2 && r_w >= 32u)) ? P.b2_ptr : P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>((use_second || (OP_KIND == 2 && r_w >= 32u)) ? P.bs2d_2_ptr : P.bs2d_ptr);
    const uint n_glob  = (OP_KIND == 2) ? (n0 + (r_w & 31u)) : (n_loc_base + r_w);
    const uint nb_glob = (OP_KIND == 2) ? n32_tile : (n_glob >> 5);
    const bool valid_rw = (OP_KIND == 2) ? (n_glob < P.N1) : (OP_KIND == 0 ? (n_glob < (use_second ? (P.N - P.N1) : P.N1)) : (n_glob < P.N));
    (void)n_threads;

    auto load_w = [&](int k_off, uint buf_idx) {
        if (NSG == 8) {
            threadgroup bfloat* dst = &tg.ws[buf_idx][r_w * 64u + q * 16u];
            if (!valid_rw) {
                threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
                d4[0] = uint4(0u); d4[1] = uint4(0u);
                return;
            }
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k_off >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                W_dev + size_t(n_glob) * size_t(K_u32) + size_t(k_off >> 2) + size_t(q * 4u));
            if (__builtin_expect((!kP4CheckWeightNan) && (kP4FastSc10To246 || (sc >= 10u && sc <= 246u)), 1)) {
                const float scale = as_type<float>(uint(sc + 8u) << 23);
                const uint ps[4] = {bp->x, bp->y, bp->z, bp->w};
                threadgroup uint2* d2 = reinterpret_cast<threadgroup uint2*>(dst);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; ++i) {
                    const uint a = ps[2 * i], b = ps[2 * i + 1];
                    const float2 a02 = float2(as_type<half2>(((a & 0x00800080u) << 8) | ((a & 0x007F007Fu) << 7))) * scale;
                    const uint qa = a >> 8;
                    const float2 a13 = float2(as_type<half2>(((qa & 0x00800080u) << 8) | ((qa & 0x007F007Fu) << 7))) * scale;
                    const float2 b02 = float2(as_type<half2>(((b & 0x00800080u) << 8) | ((b & 0x007F007Fu) << 7))) * scale;
                    const uint qb = b >> 8;
                    const float2 b13 = float2(as_type<half2>(((qb & 0x00800080u) << 8) | ((qb & 0x007F007Fu) << 7))) * scale;
                    d2[i * 2]     = uint2(as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                                          as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))));
                    d2[i * 2 + 1] = uint2(as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                                          as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
                }
            } else {
                bfloat tmp[16];
                p4_decode_fp8_x4_edge(bp->x, sc, tmp + 0);
                p4_decode_fp8_x4_edge(bp->y, sc, tmp + 4);
                p4_decode_fp8_x4_edge(bp->z, sc, tmp + 8);
                p4_decode_fp8_x4_edge(bp->w, sc, tmp + 12);
                threadgroup packed_bfloat4* d4 = reinterpret_cast<threadgroup packed_bfloat4*>(dst);
                d4[0] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
                d4[1] = packed_bfloat4(tmp[4], tmp[5], tmp[6], tmp[7]);
                d4[2] = packed_bfloat4(tmp[8], tmp[9], tmp[10], tmp[11]);
                d4[3] = packed_bfloat4(tmp[12], tmp[13], tmp[14], tmp[15]);
            }
        } else {
            threadgroup bfloat* dst = &tg.ws[buf_idx][r_w * 64u + h_k * 32u];
            if (!valid_rw) {
                threadgroup uint4* d4 = reinterpret_cast<threadgroup uint4*>(dst);
                d4[0] = uint4(0u); d4[1] = uint4(0u); d4[2] = uint4(0u); d4[3] = uint4(0u);
                return;
            }
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k_off >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                W_dev + size_t(n_glob) * size_t(K_u32) + size_t(k_off >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, dst);
        }
    };

    const bool full_m0 = (m0 + uint(BM0) <= P.M);
    const bool has_m1  = DUAL_CT && (m0 + uint(BM0) < P.M);
    const bool full_m1 = DUAL_CT && (m0 + uint(BM) <= P.M);
    auto run_step = [&](int k, thread auto& tB) {
        if (full_m0) { auto sA0 = tA.slice<BK, BM0>(k, int(m0)); op0.run(sA0, tB, cT0); }
        else         { auto sA0 = tA.slice(k, int(m0)); op0.run(sA0, tB, cT0); }
        if (has_m1) {
            if (full_m1) { auto sA1 = tA.slice<BK, EFF_BM1>(k, int(m0 + uint(BM0))); op1.run(sA1, tB, cT1); }
            else         { auto sA1 = tA.slice(k, int(m0 + uint(BM0))); op1.run(sA1, tB, cT1); }
        }
    };

    load_w(k0, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        if (LOAD_FIRST) {
            load_w(k + BK, 1u);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            load_w(k + 2 * BK, 0u);
            run_step(k + BK, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            run_step(k, tB0);
            load_w(k + BK, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_w(k + 2 * BK, 0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (k + BK < k1) {
        if (LOAD_FIRST) {
            load_w(k + BK, 1u);
            run_step(k, tB0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else {
            run_step(k, tB0);
            load_w(k + BK, 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        }
    } else if (k < k1) {
        run_step(k, tB0);
    }

    // Direct NON-COHERENT register -> device Part[sk] store (RT2-D2 TEST A compiler law!)
    const uint p_cols = (OP_KIND == 2) ? (P.N1 * 2u) : P.N;
    const int p_n0    = (OP_KIND == 2) ? int(n32_tile * 64u) : int(n0);
    const size_t plane = size_t(P.M) * size_t(p_cols);
    device float* my_part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * plane;
    auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(my_part, dextents<int, 2>(int(p_cols), int(P.M)));
    if (full_m0) cT0.store(tP.slice<BN, BM0>(p_n0, int(m0)));
    else         cT0.store(tP.slice(p_n0, int(m0)));
    if (has_m1) {
        if (full_m1) cT1.store(tP.slice<BN, EFF_BM1>(p_n0, int(m0 + uint(BM0))));
        else         cT1.store(tP.slice(p_n0, int(m0 + uint(BM0))));
    }

    // Device release barrier BEFORE atomic arrival ticket
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint* is_last_ptr = reinterpret_cast<threadgroup uint*>(&tg.ws[0][0]);
    const uint tile_id = tgid.y * grid3.x + tgid.x;
    device coherent(device) atomic_uint* done =
        reinterpret_cast<device coherent(device) atomic_uint*>(P.done_ptr) + size_t(tile_id) * kP4DoneTileStrideU32;
    if (tid == 0u) {
        const uint prev = atomic_fetch_add_explicit(done, 1u, memory_order_acq_rel, mem_flags::mem_device);
        is_last_ptr[0] = (prev == 1u) ? 1u : 0u;
        if (prev == 1u) {
            atomic_store_explicit(done, 0u, memory_order_relaxed, mem_flags::mem_device);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last_ptr[0] == 0u) return;

    // Uniform post-exit mem_device | mem_threadgroup barrier (RT1-D2-13!)
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    const device coherent(device) float* peer_part =
        reinterpret_cast<const device coherent(device) float*>(P.part_ptr) + size_t(sk ^ 1u) * plane;
    auto tTg0 = tensor<threadgroup float, extents<int, BN, BM0>, tensor_inline>(&tg.cf[0], extents<int, BN, BM0>());
    cT0.store(tTg0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p4_wb_fuse_strip_64<BM0, NSG, OP_KIND>(&tg.cf[0], peer_part, P, m0, n0, n32_tile, sk, sg_id, lane);
    if (has_m1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tTg1 = tensor<threadgroup float, extents<int, BN, EFF_BM1>, tensor_inline>(&tg.cf[0], extents<int, BN, EFF_BM1>());
        cT1.store(tTg1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p4_wb_fuse_strip_64<EFF_BM1, NSG, OP_KIND>(&tg.cf[0], peer_part, P, m0 + uint(BM0), n0, n32_tile, sk, sg_id, lane);
    }
}

#define P4_DEF_WB16K(NAME, BM0, BM1, NSG, LF_FLAG, OP_KIND) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup P4Tg16K tg; \
    p4_run_wb_16k<BM0, BM1, NSG, LF_FLAG, OP_KIND>(P, tgid, grid, tid, sg, lane, tg); \
}

// Dense BF16 WbTg16K (BM=32/48/64/72/96/128, RF & LF!)
P4_DEF_WB16K(k_p4_wb16k_dense_bm32_rf,   32,  0, 4, false, 0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm32_lf,   32,  0, 4, true,  0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm48_rf,   48,  0, 4, false, 0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm48_lf,   48,  0, 4, true,  0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm64_rf,   64,  0, 4, false, 0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm64_lf,   64,  0, 4, true,  0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm72_rf,   40, 32, 8, false, 0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm96_rf,   64, 32, 8, false, 0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm128_rf,  64, 64, 8, false, 0)
P4_DEF_WB16K(k_p4_wb16k_dense_bm128_lf,  64, 64, 8, true,  0)
// Grouped wo_a + act_quant WbTg16K
P4_DEF_WB16K(k_p4_wb16k_woa_bm32_rf,     32,  0, 4, false, 1)
P4_DEF_WB16K(k_p4_wb16k_woa_bm48_rf,     48,  0, 4, false, 1)
P4_DEF_WB16K(k_p4_wb16k_woa_bm64_rf,     64,  0, 4, false, 1)
// Shared W13 interleaved SwiGLU + act_quant WbTg16K
P4_DEF_WB16K(k_p4_wb16k_swiglu_bm32_rf,  32,  0, 4, false, 2)
P4_DEF_WB16K(k_p4_wb16k_swiglu_bm48_rf,  48,  0, 4, false, 2)
P4_DEF_WB16K(k_p4_wb16k_swiglu_bm64_rf,  64,  0, 4, false, 2)
P4_DEF_WB16K(k_p4_wb16k_swiglu_bm96_rf,  64, 32, 8, false, 2)
P4_DEF_WB16K(k_p4_wb16k_swiglu_bm128_lf, 64, 64, 8, true,  2)
// wq_b + pre-RoPE bf16 round + Q-RoPE WbTg16K
P4_DEF_WB16K(k_p4_wb16k_wqb_bm32_rf,     32,  0, 4, false, 3)
P4_DEF_WB16K(k_p4_wb16k_wqb_bm64_rf,     64,  0, 4, false, 3)

// ============================================================================
// 8. SPLIT-K REDUCTION EPILOGUES (4-SG/1-SG legacy + new 8-SG reducers!)
// ============================================================================

kernel void k_p4_splitk_reduce_bf16(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const size_t total_f4 = (size_t(P.M) * size_t(P.N)) >> 2;
    if (size_t(gid) >= total_f4) return;

    const device float4* Part = reinterpret_cast<const device float4*>(P.part_ptr);
    float4 acc = Part[gid];
    for (uint s = 1u; s < P.SK; ++s) {
        acc += Part[size_t(s) * total_f4 + size_t(gid)];
    }

    if (P.c2_ptr == 0ull) {
        reinterpret_cast<device bfloat4*>(P.c_ptr)[gid] = bfloat4(acc);
    } else {
        const size_t n_f4   = size_t(P.N) >> 2;
        const size_t n1_f4  = size_t(P.N1) >> 2;
        const size_t n2_f4  = n_f4 - n1_f4;
        const size_t m      = size_t(gid) / n_f4;
        const size_t col_f4 = size_t(gid) - m * n_f4;
        if (col_f4 < n1_f4) {
            reinterpret_cast<device bfloat4*>(P.c_ptr)[m * n1_f4 + col_f4] = bfloat4(acc);
        } else {
            reinterpret_cast<device bfloat4*>(P.c2_ptr)[m * n2_f4 + (col_f4 - n1_f4)] = bfloat4(acc);
        }
    }
}

// 8-SG vectorized BF16 Split-K reducer (256 thr/TG, 2 x float4/thr for better MLP!)
kernel void k_p4_splitk_reduce_bf16_8sg(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    const size_t total_f4 = (size_t(P.M) * size_t(P.N)) >> 2;
    const size_t base_gid = size_t(tgid) * 512ul + size_t(tid);
    const device float4* Part = reinterpret_cast<const device float4*>(P.part_ptr);
    const size_t n_f4  = size_t(P.N) >> 2;
    const size_t n1_f4 = size_t(P.N1) >> 2;
    const size_t n2_f4 = n_f4 - n1_f4;

    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 2u; ++u) {
        const size_t gid = base_gid + size_t(u) * 256ul;
        if (gid >= total_f4) continue;
        float4 acc = Part[gid];
        for (uint s = 1u; s < P.SK; ++s) {
            acc += Part[size_t(s) * total_f4 + gid];
        }
        if (P.c2_ptr == 0ull) {
            reinterpret_cast<device bfloat4*>(P.c_ptr)[gid] = bfloat4(acc);
        } else {
            const size_t m      = gid / n_f4;
            const size_t col_f4 = gid - m * n_f4;
            if (col_f4 < n1_f4) reinterpret_cast<device bfloat4*>(P.c_ptr)[m * n1_f4 + col_f4] = bfloat4(acc);
            else                reinterpret_cast<device bfloat4*>(P.c2_ptr)[m * n2_f4 + (col_f4 - n1_f4)] = bfloat4(acc);
        }
    }
}

kernel void k_p4_splitk_reduce_wqb_rope(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint n64 = tgid.x;
    const uint n0 = n64 * 64u;
    if (m >= P.M || n0 >= P.N) return;

    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Q         = reinterpret_cast<device bfloat*>(P.c_ptr);
    const size_t stride      = size_t(P.M) * size_t(P.N);
    const size_t base        = size_t(m) * size_t(P.N) + size_t(n0);

    if ((n64 & 7u) != 7u) {
        float a = 0.0f, b = 0.0f;
        for (uint s = 0u; s < P.SK; ++s) {
            a += Part[size_t(s) * stride + base + lane];
            b += Part[size_t(s) * stride + base + 32u + lane];
        }
        if (P.q_mxfp8_out != 0u) {
            const uint h = n0 >> 9;
            const uint d_in_h = n0 & 511u;
            const uint n_heads = P.N >> 9;
            const uint g_in_h = d_in_h >> 5;
            device uint8_t* qrow = reinterpret_cast<device uint8_t*>(P.c_ptr)
                + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(kV41Mxfp8QHeadBytes);
            const float v0 = float(bfloat(a));
            const float v1 = float(bfloat(b));
            const float am0 = metal::max(simd_max(metal::isnan(v0) ? 0.0f : metal::fabs(v0)), 1e-4f);
            const float am1 = metal::max(simd_max(metal::isnan(v1) ? 0.0f : metal::fabs(v1)), 1e-4f);
            const int e0 = v41_act_scale_exp(am0);
            const int e1 = v41_act_scale_exp(am1);
            qrow[d_in_h + lane]       = v41_act_f32_to_e4m3fn_poszero(v0, e0);
            qrow[d_in_h + 32u + lane] = v41_act_f32_to_e4m3fn_poszero(v1, e1);
            if (lane == 0u) {
                qrow[512u + g_in_h]      = uint8_t(e0 + 127);
                qrow[512u + g_in_h + 1u] = uint8_t(e1 + 127);
            }
        } else {
            Q[base + lane]       = bfloat(a);
            Q[base + 32u + lane] = bfloat(b);
        }
    } else {
        float a = 0.0f, b = 0.0f;
        for (uint s = 0u; s < P.SK; ++s) {
            a += Part[size_t(s) * stride + base + 2u * lane];
            b += Part[size_t(s) * stride + base + 2u * lane + 1u];
        }
        {
            #pragma clang fp contract(off)
            const float af = float(bfloat(a));
            const float bf = float(bfloat(b));
            const uint pos = (P.rope_mode == kRopeModeChunkTable)
                ? m
                : p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c, sn;
            p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, sn);
            if (P.q_mxfp8_out != 0u) {
                const uint h = n0 >> 9;
                const uint d_in_h = n0 & 511u;
                const uint n_heads = P.N >> 9;
                const uint g_in_h = d_in_h >> 5;
                device uint8_t* qrow = reinterpret_cast<device uint8_t*>(P.c_ptr)
                    + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(kV41Mxfp8QHeadBytes);
                const float y0 = float(bfloat((af * c) - (bf * sn)));
                const float y1 = float(bfloat((af * sn) + (bf * c)));
                float am = metal::max(metal::isnan(y0) ? 0.0f : metal::fabs(y0),
                                      metal::isnan(y1) ? 0.0f : metal::fabs(y1));
                am = metal::max(am, simd_shuffle_xor(am, 1u));
                am = metal::max(am, simd_shuffle_xor(am, 2u));
                am = metal::max(am, simd_shuffle_xor(am, 4u));
                am = metal::max(am, simd_shuffle_xor(am, 8u));
                const int sc_e = v41_act_scale_exp(metal::max(am, 1e-4f));
                qrow[d_in_h + 2u * lane]      = v41_act_f32_to_e4m3fn_poszero(y0, sc_e);
                qrow[d_in_h + 2u * lane + 1u] = v41_act_f32_to_e4m3fn_poszero(y1, sc_e);
                if (lane == 0u)  qrow[512u + g_in_h]      = uint8_t(sc_e + 127);
                if (lane == 16u) qrow[512u + g_in_h + 1u] = uint8_t(sc_e + 127);
            } else {
                *reinterpret_cast<device uint*>(Q + base + 2u * lane) =
                    as_type<uint>(bfloat2(bfloat((af * c) - (bf * sn)), bfloat((af * sn) + (bf * c))));
            }
        }
    }
}

// 8-SG wq_b+RoPE reducer (8 rows/TG along M -> 8x fewer TG launches!)
kernel void k_p4_splitk_reduce_wqb_rope_8sg(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y * 8u + sg_id;
    const uint n64 = tgid.x;
    const uint n0 = n64 * 64u;
    if (m >= P.M || n0 >= P.N) return;

    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Q         = reinterpret_cast<device bfloat*>(P.c_ptr);
    const size_t stride      = size_t(P.M) * size_t(P.N);
    const size_t base        = size_t(m) * size_t(P.N) + size_t(n0);

    if ((n64 & 7u) != 7u) {
        float a = 0.0f, b = 0.0f;
        for (uint s = 0u; s < P.SK; ++s) {
            a += Part[size_t(s) * stride + base + lane];
            b += Part[size_t(s) * stride + base + 32u + lane];
        }
        if (P.q_mxfp8_out != 0u) {
            const uint h = n0 >> 9;
            const uint d_in_h = n0 & 511u;
            const uint n_heads = P.N >> 9;
            const uint g_in_h = d_in_h >> 5;
            device uint8_t* qrow = reinterpret_cast<device uint8_t*>(P.c_ptr)
                + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(kV41Mxfp8QHeadBytes);
            const float v0 = float(bfloat(a));
            const float v1 = float(bfloat(b));
            const float am0 = metal::max(simd_max(metal::isnan(v0) ? 0.0f : metal::fabs(v0)), 1e-4f);
            const float am1 = metal::max(simd_max(metal::isnan(v1) ? 0.0f : metal::fabs(v1)), 1e-4f);
            const int e0 = v41_act_scale_exp(am0);
            const int e1 = v41_act_scale_exp(am1);
            qrow[d_in_h + lane]       = v41_act_f32_to_e4m3fn_poszero(v0, e0);
            qrow[d_in_h + 32u + lane] = v41_act_f32_to_e4m3fn_poszero(v1, e1);
            if (lane == 0u) {
                qrow[512u + g_in_h]      = uint8_t(e0 + 127);
                qrow[512u + g_in_h + 1u] = uint8_t(e1 + 127);
            }
        } else {
            Q[base + lane]       = bfloat(a);
            Q[base + 32u + lane] = bfloat(b);
        }
    } else {
        float a = 0.0f, b = 0.0f;
        for (uint s = 0u; s < P.SK; ++s) {
            a += Part[size_t(s) * stride + base + 2u * lane];
            b += Part[size_t(s) * stride + base + 2u * lane + 1u];
        }
        {
            #pragma clang fp contract(off)
            const float af = float(bfloat(a));
            const float bf = float(bfloat(b));
            const uint pos = (P.rope_mode == kRopeModeChunkTable)
                ? m
                : p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c, sn;
            p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, sn);
            if (P.q_mxfp8_out != 0u) {
                const uint h = n0 >> 9;
                const uint d_in_h = n0 & 511u;
                const uint n_heads = P.N >> 9;
                const uint g_in_h = d_in_h >> 5;
                device uint8_t* qrow = reinterpret_cast<device uint8_t*>(P.c_ptr)
                    + (size_t(m) * size_t(n_heads) + size_t(h)) * size_t(kV41Mxfp8QHeadBytes);
                const float y0 = float(bfloat((af * c) - (bf * sn)));
                const float y1 = float(bfloat((af * sn) + (bf * c)));
                float am = metal::max(metal::isnan(y0) ? 0.0f : metal::fabs(y0),
                                      metal::isnan(y1) ? 0.0f : metal::fabs(y1));
                am = metal::max(am, simd_shuffle_xor(am, 1u));
                am = metal::max(am, simd_shuffle_xor(am, 2u));
                am = metal::max(am, simd_shuffle_xor(am, 4u));
                am = metal::max(am, simd_shuffle_xor(am, 8u));
                const int sc_e = v41_act_scale_exp(metal::max(am, 1e-4f));
                qrow[d_in_h + 2u * lane]      = v41_act_f32_to_e4m3fn_poszero(y0, sc_e);
                qrow[d_in_h + 2u * lane + 1u] = v41_act_f32_to_e4m3fn_poszero(y1, sc_e);
                if (lane == 0u)  qrow[512u + g_in_h]      = uint8_t(sc_e + 127);
                if (lane == 16u) qrow[512u + g_in_h + 1u] = uint8_t(sc_e + 127);
            } else {
                Q[base + 2u * lane]      = bfloat((af * c) - (bf * sn));
                Q[base + 2u * lane + 1u] = bfloat((af * sn) + (bf * c));
            }
        }
    }
}

kernel void k_p4_splitk_reduce_woa_aq(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint n0 = tgid.x * 32u;
    if (m >= P.M || n0 >= P.N) return;

    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Yq        = reinterpret_cast<device bfloat*>(P.c_ptr);
    const size_t stride      = size_t(P.M) * size_t(P.N);
    const size_t base        = size_t(m) * size_t(P.N) + size_t(n0) + size_t(lane);
    const bool valid = (n0 + lane < P.N);

    float acc = 0.0f;
    if (valid) {
        for (uint s = 0u; s < P.SK; ++s) acc += Part[size_t(s) * stride + base];
    }
    const float v = valid ? float(bfloat(acc)) : 0.0f;
    const int ce  = p4_act_scale_exp(max(simd_max(abs(v)), 1e-4f));
    if (valid) Yq[base] = p4_act_quant_bf16_exp(v, ce);
}

// 8-SG wo_a + act_quant reducer (8 rows/TG along M!)
kernel void k_p4_splitk_reduce_woa_aq_8sg(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y * 8u + sg_id;
    const uint n0 = tgid.x * 32u;
    if (m >= P.M || n0 >= P.N) return;

    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Yq        = reinterpret_cast<device bfloat*>(P.c_ptr);
    const size_t stride      = size_t(P.M) * size_t(P.N);
    const size_t base        = size_t(m) * size_t(P.N) + size_t(n0) + size_t(lane);
    const bool valid = (n0 + lane < P.N);

    float acc = 0.0f;
    if (valid) {
        for (uint s = 0u; s < P.SK; ++s) acc += Part[size_t(s) * stride + base];
    }
    const float v = valid ? float(bfloat(acc)) : 0.0f;
    const int ce  = p4_act_scale_exp(max(simd_max(abs(v)), 1e-4f));
    if (valid) Yq[base] = p4_act_quant_bf16_exp(v, ce);
}

kernel void k_p4_splitk_reduce_swiglu_aq(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint n32 = tgid.x;
    const uint n0 = n32 * 32u;
    if (m >= P.M || n0 >= P.N1) return;

    const uint p_cols        = P.N1 * 2u;
    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Hq        = reinterpret_cast<device bfloat*>(P.c_ptr);
    const size_t stride      = size_t(P.M) * size_t(p_cols);
    const size_t base        = size_t(m) * size_t(p_cols) + size_t(n32) * 64u;
    const bool valid = (n0 + lane < P.N1);

    float g = 0.0f, u = 0.0f;
    if (valid) {
        for (uint s = 0u; s < P.SK; ++s) {
            g += Part[size_t(s) * stride + base + lane];
            u += Part[size_t(s) * stride + base + 32u + lane];
        }
    }
    const float lim = P.swiglu_limit;
    float gv = valid ? float(bfloat(g)) : 0.0f;
    float uv = valid ? float(bfloat(u)) : 0.0f;
    if (lim > 0.0f) {
        gv = min(gv, lim);
        uv = clamp(uv, -lim, lim);
    }
    const float hv  = valid ? float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv)) : 0.0f;
    const int ce    = p4_act_scale_exp(max(simd_max(abs(hv)), 1e-4f));
    if (valid) Hq[size_t(m) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16_exp(hv, ce);
}

// 8-SG shared_w13 SwiGLU + act_quant reducer (8 rows/TG along M!)
kernel void k_p4_splitk_reduce_swiglu_aq_8sg(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y * 8u + sg_id;
    const uint n32 = tgid.x;
    const uint n0 = n32 * 32u;
    if (m >= P.M || n0 >= P.N1) return;

    const uint p_cols        = P.N1 * 2u;
    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Hq        = reinterpret_cast<device bfloat*>(P.c_ptr);
    const size_t stride      = size_t(P.M) * size_t(p_cols);
    const size_t base        = size_t(m) * size_t(p_cols) + size_t(n32) * 64u;
    const bool valid = (n0 + lane < P.N1);

    float g = 0.0f, u = 0.0f;
    if (valid) {
        for (uint s = 0u; s < P.SK; ++s) {
            g += Part[size_t(s) * stride + base + lane];
            u += Part[size_t(s) * stride + base + 32u + lane];
        }
    }
    const float lim = P.swiglu_limit;
    float gv = valid ? float(bfloat(g)) : 0.0f;
    float uv = valid ? float(bfloat(u)) : 0.0f;
    if (lim > 0.0f) {
        gv = min(gv, lim);
        uv = clamp(uv, -lim, lim);
    }
    const float hv  = valid ? float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv)) : 0.0f;
    const int ce    = p4_act_scale_exp(max(simd_max(abs(hv)), 1e-4f));
    if (valid) Hq[size_t(m) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16_exp(hv, ce);
}

// ============================================================================
// 9. BW-5: DEDICATED M=4 FUSED GEMVS & COALESCED M=2..3 (c256)
// ============================================================================

// Coalesced c256 M=2..3 GEMV (256 B cacheline bursts, 1 weight read reused across B=2..3)
kernel void k_p4_gemv_c256_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row   = tgid * 4u + r4;
    const bool valid_row  = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row    = use_second ? (row - P.N1) : row;
    const uint nt32       = loc_row >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id * 8u + k_sub); kg < int(P.K32); kg += 32) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc0 = p4_fma_ue8m0_safe(d, sc, acc0);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc1 = p4_fma_ue8m0_safe(d, sc, acc1);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc2 = p4_fma_ue8m0_safe(d, sc, acc2);
            }
        }
    }
    acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 4u);
    acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 4u);
    acc2 += simd_shuffle_xor(acc2, 1u); acc2 += simd_shuffle_xor(acc2, 2u); acc2 += simd_shuffle_xor(acc2, 4u);

    threadgroup float red[3][4][4];
    if (k_sub == 0u) {
        red[0][sg_id][r4] = acc0; red[1][sg_id][r4] = acc1; red[2][sg_id][r4] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_row && sg_id == 0u && k_sub == 0u) {
        const uint y_stride = (use_second && P.y2_ptr != 0ull) ? (P.N - P.N1) : ((P.y2_ptr != 0ull) ? P.N1 : P.N);
        device bfloat* Ybase = reinterpret_cast<device bfloat*>((use_second && P.y2_ptr != 0ull) ? P.y2_ptr : P.y_ptr);
        const uint col = (use_second && P.y2_ptr != 0ull) ? loc_row : row;
        Ybase[col] = bfloat(red[0][0][r4] + red[0][1][r4] + red[0][2][r4] + red[0][3][r4]);
        if (P.B >= 2u) Ybase[size_t(y_stride) + col] = bfloat(red[1][0][r4] + red[1][1][r4] + red[1][2][r4] + red[1][3][r4]);
        if (P.B >= 3u) Ybase[size_t(2u) * y_stride + col] = bfloat(red[2][0][r4] + red[2][1][r4] + red[2][2][r4] + red[2][3][r4]);
    }
}

// Dedicated M=4 fused grouped strided wo_a + act_quant (0 OOB, uniform simd_max)
kernel void k_p4_gemv_woa_aq_n32_8sg_b4(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        const uint grp = row >> 10;
        const uint x_grp_u4 = grp * (4096u / 8u);
        const uint x_row_u4 = 32768u / 8u;
        const device uint4* Xbase = reinterpret_cast<const device uint4*>(P.x_ptr) + x_grp_u4;
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);
        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            #pragma clang loop unroll(full)
            for (uint b = 0u; b < 4u; ++b) {
                const device uint4* Xb = Xbase + size_t(b) * x_row_u4;
                const uint4 x0 = Xb[ku], x1 = Xb[ku + 1u], x2 = Xb[ku + 2u], x3 = Xb[ku + 3u];
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
                acc[b] = p4_fma_ue8m0_safe(d, sc, acc[b]);
            }
        }
    }

    threadgroup float red[4][8][32];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 4u; ++b) red[b][sg_id][lane] = acc[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 4u) {
        const float sum = red[sg_id][0][lane]+red[sg_id][1][lane]+red[sg_id][2][lane]+red[sg_id][3][lane]
                        + red[sg_id][4][lane]+red[sg_id][5][lane]+red[sg_id][6][lane]+red[sg_id][7][lane];
        const float v = valid_row ? float(bfloat(sum)) : 0.0f;
        const int ce  = p4_act_scale_exp(max(simd_max(abs(v)), 1e-4f));
        if (valid_row) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * P.N + row] = p4_act_quant_bf16_exp(v, ce);
        }
    }
}

// Dedicated M=4 fused shared_w13 + SwiGLU + act_quant (0 OOB, uniform simd_max)
kernel void k_p4_gemv_shared_w13_swiglu_aq_b4(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N1);

    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* Xbase = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* w1r = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* s1b = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(nt) * size_t(P.K32);
        const device uint4* w3r = reinterpret_cast<const device uint4*>(P.w2_ptr) + size_t(row) * size_t(P.K_u4);
        const device uchar* s3b = reinterpret_cast<const device uchar*>(P.s2d_2_ptr) + size_t(nt) * size_t(P.K32);
        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc1 = s1b[kg], sc3 = s3b[kg];
            const uint ku = uint(kg) * 4u;
            #pragma clang loop unroll(disable)
            for (uint b = 0u; b < 4u; ++b) {
                const device uint4* Xb = Xbase + size_t(b) * x_stride_u4;
                const uint4 x0 = Xb[ku], x1 = Xb[ku + 1u], x2 = Xb[ku + 2u], x3 = Xb[ku + 3u];
                const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                {
                    const uint4 w1a = w1r[kg * 2], w1b = w1r[kg * 2 + 1];
                    const float dg = p4_dot_fp8_x4_raw(w1a.x, f0)+p4_dot_fp8_x4_raw(w1a.y, f1)+p4_dot_fp8_x4_raw(w1a.z, f2)+p4_dot_fp8_x4_raw(w1a.w, f3)
                                   + p4_dot_fp8_x4_raw(w1b.x, f4)+p4_dot_fp8_x4_raw(w1b.y, f5)+p4_dot_fp8_x4_raw(w1b.z, f6)+p4_dot_fp8_x4_raw(w1b.w, f7);
                    g[b] = p4_fma_ue8m0_safe(dg, sc1, g[b]);
                }
                {
                    const uint4 w3a = w3r[kg * 2], w3b = w3r[kg * 2 + 1];
                    const float du = p4_dot_fp8_x4_raw(w3a.x, f0)+p4_dot_fp8_x4_raw(w3a.y, f1)+p4_dot_fp8_x4_raw(w3a.z, f2)+p4_dot_fp8_x4_raw(w3a.w, f3)
                                   + p4_dot_fp8_x4_raw(w3b.x, f4)+p4_dot_fp8_x4_raw(w3b.y, f5)+p4_dot_fp8_x4_raw(w3b.z, f6)+p4_dot_fp8_x4_raw(w3b.w, f7);
                    u[b] = p4_fma_ue8m0_safe(du, sc3, u[b]);
                }
            }
        }
    }

    threadgroup float red_g[4][8][32];
    threadgroup float red_u[4][8][32];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 4u; ++b) {
        red_g[b][sg_id][lane] = g[b];
        red_u[b][sg_id][lane] = u[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 4u) {
        const float gs = red_g[sg_id][0][lane]+red_g[sg_id][1][lane]+red_g[sg_id][2][lane]+red_g[sg_id][3][lane]
                       + red_g[sg_id][4][lane]+red_g[sg_id][5][lane]+red_g[sg_id][6][lane]+red_g[sg_id][7][lane];
        const float us = red_u[sg_id][0][lane]+red_u[sg_id][1][lane]+red_u[sg_id][2][lane]+red_u[sg_id][3][lane]
                       + red_u[sg_id][4][lane]+red_u[sg_id][5][lane]+red_u[sg_id][6][lane]+red_u[sg_id][7][lane];
        const float lim = P.swiglu_limit;
        const float gv  = valid_row ? min(float(bfloat(gs)), lim) : 0.0f;
        const float uv  = valid_row ? clamp(float(bfloat(us)), -lim, lim) : 0.0f;
        const float hv  = valid_row ? float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv)) : 0.0f;
        const int ce    = p4_act_scale_exp(max(simd_max(abs(hv)), 1e-4f));
        if (valid_row) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * P.N1 + row] = p4_act_quant_bf16_exp(hv, ce);
        }
    }
}

// Dedicated M=4 fused wq_b + pre-RoPE bf16 round + interleaved Q-RoPE (simd_shuffle_xor(1u))

// ============================================================================
// 10. BW-1: 160-TG PERSISTENT B=1 DENSE GEMV SUPER-OP (OPTION 1a + OPTION 1b)
//     - Entry-loaded local_sense (acquire, mem_device) -> safe across launches!
//     - Packed XOR-swizzled uint32_t tg_xf_u32[640] (4,736 B TGMem, 0 conflicts!)
//     - Interleaved RoPE (448+2*tid / head*512+local_p*2), bfloat2 writes
//     - win_ring_ptr, qr_aq_ptr, v41_f32_to_fp8_e4m3fn, max(0, pos) clamp
// ============================================================================
static inline void p4_superop_grid_barrier(
    device coherent(device) atomic_uint* bar_cnt,
    device coherent(device) atomic_uint* bar_sense,
    thread uint& local_sense,
    threadgroup uint* tg_sense,
    uint num_tgs,
    uint tid)
{
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        local_sense ^= 1u;
        const uint arrived = atomic_fetch_add_explicit(
            bar_cnt, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u;
        if (arrived == num_tgs) {
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed, mem_flags::mem_device);
            atomic_store_explicit(bar_sense, local_sense, memory_order_release, mem_flags::mem_device);
        } else {
            while (atomic_load_explicit(bar_sense, memory_order_acquire, mem_flags::mem_device) != local_sense) {
            }
        }
        tg_sense[0] = local_sense;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup, memory_order_acquire, thread_scope_device);
    local_sense = tg_sense[0];
}

// Helper: XOR-swizzled packed index inside uint32_t tg_xf_u32[640] (bfloat2, 1280 bf16 total)
static inline uint p4_swz_u32_idx(uint idx_u32) {
    // 5 iterations x 128 u32 (4 SGs x 32 lanes): bank = (w_j*32 + (w_lane ^ (w_j<<2))) & 31
    const uint it = idx_u32 >> 7;
    const uint rem = idx_u32 & 127u;
    const uint w_j = rem >> 5;
    const uint w_lane = rem & 31u;
    return (it << 7) | (w_j << 5) | (w_lane ^ (w_j << 2));
}

static inline uint8_t p4_f32_to_fp4_e2m1_safe(float x) {
    return v41_f32_to_fp4_e2m1(x);
}

static inline float p4_bf16_dot_row(const device bfloat* x, const device bfloat* w, uint K, uint lane) {
    const uint k_u4 = K >> 3;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    float acc = 0.0f;
    for (uint i = lane; i < k_u4; i += 32u) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy)));
        acc += dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
    }
    return simd_sum(acc);
}

static inline void p4_run_superop_attn_core(
    constant P4SuperOpAttnArgs& P,
    uint tg_id, uint tid, uint sg_id, uint lane,
    threadgroup uint* tg_xf_u32,
    threadgroup float* tg_red,
    threadgroup uint* tg_sense,
    thread uint& local_sense,
    bool do_folded)
{
    constexpr uint NUM_TGS = kP4B1SuperOpNumTgs; // 160
    const uint64_t scr = P.superop_scratch_ptr;
    device coherent(device) atomic_uint* bar_cnt =
        reinterpret_cast<device coherent(device) atomic_uint*>(scr + kP4B1SuperOpBarCntOff);
    device coherent(device) atomic_uint* bar_sense =
        reinterpret_cast<device coherent(device) atomic_uint*>(scr + kP4B1SuperOpBarSenseOff);
    device coherent(device) float* part_sq =
        reinterpret_cast<device coherent(device) float*>(scr);

    // Entry-load local_sense (acquire, mem_device) — fixes stateless barrier across launches!
    if (tid == 0u) {
        tg_sense[0] = atomic_load_explicit(bar_sense, memory_order_acquire, mem_flags::mem_device);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    local_sense = tg_sense[0];

    const uint pos = p4_resolve_rope_pos(0u, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
    const bool has_idx     = do_folded && ((P.fold_flags & kP4FoldHasIdx) != 0u);
    const bool has_kv      = do_folded && ((P.fold_flags & kP4FoldHasKv) != 0u);
    const bool has_wgate   = do_folded && ((P.fold_flags & kP4FoldHasWgate) != 0u);
    const bool bypass_idx  = do_folded && ((P.fold_flags & kP4FoldBypassIdx) != 0u);
    const bool has_idx_wk  = do_folded && ((P.fold_flags & kP4FoldHasIdxWk) != 0u);
    const bool comp_emit   = do_folded && ((P.fold_flags & kP4FoldCompEmit) != 0u);
    const bool is_cand_src = do_folded && ((P.fold_flags & kP4FoldIsCandSrc) != 0u);

    // ------------------------------------------------------------------------
    // PHASE 1: wq_a (1280 rows) + wkv (512 rows) [+ folded Wave 2a/2b rows]
    //          160 TGs x 4 SGs -> 12 rows/TG plain (1,920 >= 1,792)
    // ------------------------------------------------------------------------
    const device uint4* X = reinterpret_cast<const device uint4*>(P.x_ptr);
    const uint K_u4 = 5120u / 16u;
    const uint K32  = 5120u / 32u;
    const uint base_rows = 1280u + 512u; // 1792

    for (uint r = tg_id * 4u + sg_id; r < base_rows; r += NUM_TGS * 4u) {
        const bool is_kv = (r >= 1280u);
        const uint lr = is_kv ? (r - 1280u) : r;
        const device uint4* wr = reinterpret_cast<const device uint4*>(is_kv ? P.wkv_w_ptr : P.wqa_w_ptr)
                               + size_t(lr) * size_t(K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(is_kv ? P.wkv_s_ptr : P.wqa_s_ptr)
                               + size_t(lr >> 5) * size_t(K32);
        float acc = 0.0f;
        for (int kg = int(lane); kg < int(K32); kg += 32) {
            const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
            const uint ku  = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                    + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                    + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                    + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            reinterpret_cast<device coherent(device) bfloat*>(is_kv ? P.kv_raw_ptr : P.qr_raw_ptr)[lr] = bfloat(acc);
        }
    }

    // Optional Wave 2a / 2b folded Phase-1 linear rows (comp_wkv, comp_wgate, idx_weights_proj)
    if (do_folded) {
        const device bfloat* x_cur = reinterpret_cast<const device bfloat*>(P.x_cur_ptr);
        if (has_kv && P.comp_wkv_w_ptr != 0ull && P.comp_kv_f32_ptr != 0ull) {
            for (uint r = tg_id * 4u + sg_id; r < 512u; r += NUM_TGS * 4u) {
                const float v = p4_bf16_dot_row(x_cur, reinterpret_cast<const device bfloat*>(P.comp_wkv_w_ptr) + size_t(r) * 5120u, 5120u, lane);
                if (lane == 0u) reinterpret_cast<device coherent(device) float*>(P.comp_kv_f32_ptr)[r] = v;
            }
        }
        if (has_wgate && P.comp_wgate_w_ptr != 0ull && P.comp_gate_f32_ptr != 0ull) {
            for (uint r = tg_id * 4u + sg_id; r < 512u; r += NUM_TGS * 4u) {
                const float v = p4_bf16_dot_row(x_cur, reinterpret_cast<const device bfloat*>(P.comp_wgate_w_ptr) + size_t(r) * 5120u, 5120u, lane);
                if (lane == 0u) reinterpret_cast<device coherent(device) float*>(P.comp_gate_f32_ptr)[r] = v;
            }
        }
        if (has_idx && !bypass_idx && P.idx_wp_w_ptr != 0ull && P.idx_w_f32_ptr != 0ull) {
            for (uint r = tg_id * 4u + sg_id; r < 32u; r += NUM_TGS * 4u) {
                const float v = p4_bf16_dot_row(x_cur, reinterpret_cast<const device bfloat*>(P.idx_wp_w_ptr) + size_t(r) * 5120u, 5120u, lane);
                if (lane == 0u) reinterpret_cast<device float*>(P.idx_w_f32_ptr)[r] = float(bfloat(v)) * P.idx_w_scale;
            }
        }
    }

    p4_superop_grid_barrier(bar_cnt, bar_sense, local_sense, tg_sense, NUM_TGS, tid);

    // ------------------------------------------------------------------------
    // PHASE 2a: Parallel partial sum-of-squares for q_norm (1280) + kv_norm (512)
    //           tg_id 0 owns kv_norm, tg_id 1..40 compute q_norm chunks (or tg_id 0..39 for q_norm, 40 for kv_norm)
    // ------------------------------------------------------------------------
    if (tg_id == 0u) {
        const device coherent(device) bfloat* kv_raw = reinterpret_cast<const device coherent(device) bfloat*>(P.kv_raw_ptr);
        const device bfloat* kv_nw  = reinterpret_cast<const device bfloat*>(P.kv_nw_ptr);
        device uchar* dst = reinterpret_cast<device uchar*>(P.kv_pack_ptr);
        float sq = 0.0f;
        float vals[4];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            vals[i] = float(kv_raw[tid + i * 128u]);
            sq += vals[i] * vals[i];
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_sq = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
        const float inv_rms = 1.0f / metal::precise::sqrt(tot_sq / 512.0f + P.norm_eps);

        // Apply RMSNorm + bfloat round, store into packed tg_xf_u32 (first 256 u32)
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            vals[i] = float(bfloat((vals[i] * inv_rms) * float(kv_nw[tid + i * 128u])));
        }
        threadgroup float* tg_kv = reinterpret_cast<threadgroup float*>(tg_xf_u32);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) tg_kv[tid + i * 128u] = vals[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Exact INTERLEAVED RoPE: (448+2*tid, 448+2*tid+1) for tid < 32
        if (tid < 32u) {
            #pragma clang fp contract(off)
            float c_v, s_v;
            p4_load_rope_cs_row(pos, 0u, tid, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c_v, s_v);
            const float r0 = tg_kv[448u + 2u * tid];
            const float r1 = tg_kv[448u + 2u * tid + 1u];
            tg_kv[448u + 2u * tid]      = float(bfloat((r0 * c_v) - (r1 * s_v)));
            tg_kv[448u + 2u * tid + 1u] = float(bfloat((r0 * s_v) + (r1 * c_v)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pack 16 groups of 32 -> FP8 E4M3FN + UE8M0 into kv_pack_ptr AND win_ring_ptr!
        device uchar* wr_dst = nullptr;
        if (P.win_ring_ptr != 0ull && P.active_slots_ptr != 0ull && P.win_size > 0u) {
            const uint sl = uint(reinterpret_cast<const device uint16_t*>(P.active_slots_ptr)[0]);
            if (sl < P.max_slots) {
                wr_dst = reinterpret_cast<device uchar*>(P.win_ring_ptr)
                       + ((size_t(P.layer_idx) * size_t(P.max_slots) + sl) * size_t(P.win_size) + (pos & (P.win_size - 1u))) * 528ul;
            }
        }
        for (uint g = sg_id; g < 16u; g += 4u) {
            const uint idx = g * 32u + lane;
            const float v = tg_kv[idx];
            const int ce = p4_act_scale_exp(simd_max(abs(v)));
            const uchar q8 = v41_f32_to_fp8_e4m3fn(v, ce);
            dst[idx] = q8;
            if (wr_dst != nullptr) wr_dst[idx] = q8;
            if (lane == 0u) {
                const uchar sc8 = uchar(ce + 127);
                dst[512u + g] = sc8;
                if (wr_dst != nullptr) wr_dst[512u + g] = sc8;
            }
        }
    } else if (tg_id <= 10u) {
        // Compute q_norm sum-of-squares across 10 TGs (128 elems/TG = 1,280 total)
        const uint q_base = (tg_id - 1u) * 128u + tid;
        const float qv = float(reinterpret_cast<const device coherent(device) bfloat*>(P.qr_raw_ptr)[q_base]);
        float sq = simd_sum(qv * qv);
        if (lane == 0u) tg_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            part_sq[tg_id - 1u] = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]);
        }
    } else if (do_folded && has_kv && tg_id == 11u) {
        // Wave 2b folded compressor RMSNorm + interleaved RoPE + FP4 288 B pack
        const device coherent(device) float* c_kv = reinterpret_cast<const device coherent(device) float*>(P.comp_kv_f32_ptr);
        const device coherent(device) float* c_gt = has_wgate ? reinterpret_cast<const device coherent(device) float*>(P.comp_gate_f32_ptr) : nullptr;
        const device bfloat* nw  = reinterpret_cast<const device bfloat*>(P.comp_norm_w_ptr);
        threadgroup float* tg_c  = reinterpret_cast<threadgroup float*>(tg_xf_u32);
        float sq = 0.0f;
        for (uint i = tid; i < 512u; i += 128u) {
            float v = c_kv[i];
            if (has_wgate && c_gt != nullptr) {
                const float g = c_gt[i];
                v *= 1.0f / (1.0f + metal::precise::exp(-g));
            }
            tg_c[i] = v;
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3])) / 512.0f + P.norm_eps);
        for (uint i = tid; i < 512u; i += 128u) {
            const bfloat nv = bfloat(tg_c[i] * inv * float(nw[i]));
            if (P.comp_latent_bf_ptr != 0ull) reinterpret_cast<device bfloat*>(P.comp_latent_bf_ptr)[i] = nv;
            tg_c[i] = float(nv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            #pragma clang fp contract(off)
            float c_v, s_v;
            p4_load_rope_cs_row(pos, 0u, tid, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c_v, s_v);
            const float r0 = tg_c[448u + 2u * tid];
            const float r1 = tg_c[448u + 2u * tid + 1u];
            tg_c[448u + 2u * tid]      = float(bfloat((r0 * c_v) - (r1 * s_v)));
            tg_c[448u + 2u * tid + 1u] = float(bfloat((r0 * s_v) + (r1 * c_v)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (comp_emit && P.comp_packed_288_ptr != 0ull) {
            device uint8_t* out288 = reinterpret_cast<device uint8_t*>(P.comp_packed_288_ptr);
            if (tid < 32u) {
                const uint base = tid * 16u;
                float amax = 6.0f * (1.0f / 512.0f);
                for (uint j = 0u; j < 16u; ++j) amax = max(amax, fabs(tg_c[base + j]));
                const uint8_t sc_fp8 = v41_f32_to_fp8_e4m3fn(amax / 6.0f, 0);
                const uint32_t sa = sc_fp8 & 0x7Fu;
                const uint32_t se = sa >> 3, sm = sa & 7u;
                const float sc_f = (se == 0u) ? (float(sm) * (1.0f / 512.0f)) : as_type<float>(((se + 120u) << 23) | (sm << 20));
                const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                out288[256u + tid] = sc_fp8;
                for (uint j = 0u; j < 8u; ++j) {
                    const uint8_t lo = p4_f32_to_fp4_e2m1_safe(tg_c[base + 2u * j] * inv_sc);
                    const uint8_t hi = p4_f32_to_fp4_e2m1_safe(tg_c[base + 2u * j + 1u] * inv_sc);
                    out288[tid * 8u + j] = uint8_t((hi << 4) | (lo & 0xFu));
                }
            }
            // FIXABLE-1: device barrier + cooperative 128-thread page copy (0 race across 288 B!)
            threadgroup_barrier(mem_flags::mem_device);
            if (P.state_pool_ptr != 0ull && P.active_slots_ptr != 0ull) {
                const device BatchedV41StatePool* sp = reinterpret_cast<const device BatchedV41StatePool*>(P.state_pool_ptr);
                const uint sl = uint(reinterpret_cast<const device uint16_t*>(P.active_slots_ptr)[0]);
                const uint cidx = (P.ratio > 0u) ? (pos / P.ratio) : pos;
                const uint lpage = cidx >> 7;
                const uint off = cidx & 127u;
                if (sl < sp->max_batch && lpage < sp->max_pages_per_seq && P.kv_src_idx < kNumKvSrcLayers) {
                    const int32_t phys = reinterpret_cast<const device int32_t*>(sp->page_table_ptr)[
                        (uint64_t(P.kv_src_idx) * sp->max_batch + sl) * sp->max_pages_per_seq + lpage];
                    if (phys >= 0 && uint32_t(phys) < sp->n_kv_pages_cap && sp->kv_slab_shift < 32u) {
                        const uint kv_sh = sp->kv_slab_shift & 31u;
                        const uint slab_id = uint32_t(phys) >> kv_sh;
                        const uint in_slab = uint32_t(phys) & sp->kv_slab_mask;
                        if (slab_id < 16u && sp->kv_page_slab_ptrs[slab_id] != 0ull) {
                            device uint8_t* dst_pg = reinterpret_cast<device uint8_t*>(sp->kv_page_slab_ptrs[slab_id])
                                                   + (uint64_t(in_slab) * kPageRows + off) * kCompRowBytes;
                            for (uint b = tid; b < kCompRowBytes; b += 128u) dst_pg[b] = out288[b];
                        }
                    }
                }
            }
        }
    } else if (do_folded && bypass_idx && tg_id == 12u && P.idx_topk_ptr != 0ull) {
        device int32_t* tk = reinterpret_cast<device int32_t*>(P.idx_topk_ptr);
        const uint c_len = P.c_len_hint;
        for (uint i = tid; i < kIdxTopK; i += 128u) tk[i] = (i < c_len) ? int32_t(i) : -1;
        if (is_cand_src && P.idx_blocks_ptr != 0ull) {
            device int32_t* blk = reinterpret_cast<device int32_t*>(P.idx_blocks_ptr);
            const uint n_blk = (c_len + 7u) >> 3;
            for (uint i = tid; i < kCandTopKBlocks; i += 128u) blk[i] = (i < n_blk) ? int32_t(i) : -1;
        }
    }

    p4_superop_grid_barrier(bar_cnt, bar_sense, local_sense, tg_sense, NUM_TGS, tid);

    // ------------------------------------------------------------------------
    // PHASE 2b: Every TG computes q_norm + act_quant into XOR-swizzled uint32_t tg_xf_u32[640]!
    //           (2,560 B packed bfloat2, 0 bank conflicts on 32/32 reads & 16/16 writes!)
    //           tg_id 0 also writes optional P.qr_aq_ptr!
    // ------------------------------------------------------------------------
    float q_tot = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 10u; ++i) q_tot += part_sq[i];
    const float q_inv_rms = 1.0f / metal::precise::sqrt(q_tot / 1280.0f + P.norm_eps);

    const device coherent(device) bfloat* qr_raw = reinterpret_cast<const device coherent(device) bfloat*>(P.qr_raw_ptr);
    const device bfloat* q_nw   = reinterpret_cast<const device bfloat*>(P.q_nw_ptr);
    device bfloat* qr_aq_out = (P.qr_aq_ptr != 0ull) ? reinterpret_cast<device bfloat*>(P.qr_aq_ptr) : nullptr;
    for (uint g = sg_id; g < 40u; g += 4u) {
        const uint col = g * 32u + lane;
        const float v = float(bfloat((float(qr_raw[col]) * q_inv_rms) * float(q_nw[col])));
        const int ce = p4_act_scale_exp(max(simd_max(abs(v)), 1e-4f));
        const bfloat qbf = p4_act_quant_bf16_exp(v, ce);
        if (tg_id == 0u && qr_aq_out != nullptr) qr_aq_out[col] = qbf;
        const bfloat q_hi = as_type<bfloat>(ushort(simd_shuffle_down(uint(as_type<ushort>(qbf)), 1u)));
        if ((lane & 1u) == 0u) {
            const uint u_idx = (g * 16u) + (lane >> 1);
            tg_xf_u32[p4_swz_u32_idx(u_idx)] = as_type<uint>(bfloat2(qbf, q_hi));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ------------------------------------------------------------------------
    // PHASE 3: wq_b (32,768 rows) + pre-RoPE bf16 round + interleaved Q-RoPE
    //          (64 heads x 512, 160 TGs -> 204.8 rows/TG, bfloat2 writes!)
    //          Reading from XOR-swizzled tg_xf_u32[640] (0 DRAM X reads, 0 bank conflicts!)
    // ------------------------------------------------------------------------
    const uint wqb_k32 = 1280u / 32u; // 40
    const uint wqb_ku4 = 1280u / 16u; // 80
    device bfloat* Q = reinterpret_cast<device bfloat*>(P.q_out_ptr);

    // Assign 2 consecutive head-aligned pairs (4 rows) per TG iteration (100% TG-uniform RoPE branch!)
    static_assert(((kHeadDim - kRopeHeadDim) % 4u) == 0u && (kHeadDim % 4u) == 0u, "4-row RoPE block alignment");
    for (uint pair_base = tg_id * 2u; pair_base < 16384u; pair_base += NUM_TGS * 2u) {
        const uint pair_id = pair_base + (sg_id >> 1);
        const uint r_in_pair = sg_id & 1u;
        const uint row = pair_id * 2u + r_in_pair;
        const device uint4* wr = reinterpret_cast<const device uint4*>(P.wqb_w_ptr) + size_t(row) * size_t(wqb_ku4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.wqb_s_ptr) + size_t(row >> 5) * size_t(wqb_k32);
        float acc = 0.0f;
        for (uint kg = lane; kg < wqb_k32; kg += 32u) {
            const uint4 wa = wr[kg * 2u], wb = wr[kg * 2u + 1u];
            const uint u0 = kg * 16u;
            const uint p0 = tg_xf_u32[p4_swz_u32_idx(u0 + 0u)],  p1 = tg_xf_u32[p4_swz_u32_idx(u0 + 1u)];
            const uint p2 = tg_xf_u32[p4_swz_u32_idx(u0 + 2u)],  p3 = tg_xf_u32[p4_swz_u32_idx(u0 + 3u)];
            const uint p4 = tg_xf_u32[p4_swz_u32_idx(u0 + 4u)],  p5 = tg_xf_u32[p4_swz_u32_idx(u0 + 5u)];
            const uint p6 = tg_xf_u32[p4_swz_u32_idx(u0 + 6u)],  p7 = tg_xf_u32[p4_swz_u32_idx(u0 + 7u)];
            const uint p8 = tg_xf_u32[p4_swz_u32_idx(u0 + 8u)],  p9 = tg_xf_u32[p4_swz_u32_idx(u0 + 9u)];
            const uint pa = tg_xf_u32[p4_swz_u32_idx(u0 + 10u)], pb = tg_xf_u32[p4_swz_u32_idx(u0 + 11u)];
            const uint pc = tg_xf_u32[p4_swz_u32_idx(u0 + 12u)], pd = tg_xf_u32[p4_swz_u32_idx(u0 + 13u)];
            const uint pe = tg_xf_u32[p4_swz_u32_idx(u0 + 14u)], pf = tg_xf_u32[p4_swz_u32_idx(u0 + 15u)];
            float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(uint2(p0, p1))))
                    + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(uint2(p2, p3))))
                    + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(uint2(p4, p5))))
                    + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(uint2(p6, p7))))
                    + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(uint2(p8, p9))))
                    + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(uint2(pa, pb))))
                    + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(uint2(pc, pd))))
                    + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(uint2(pe, pf))));
            acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
        }
        acc = simd_sum(acc);
        const bool blk_is_rope = (((pair_base * 2u) & (kHeadDim - 1u)) >= (kHeadDim - kRopeHeadDim));
        if (!blk_is_rope) {
            if (lane == 0u) Q[row] = bfloat(acc);
        } else {
            const uint d_in_head = row & (kHeadDim - 1u);
            if (lane == 0u) tg_red[sg_id] = float(bfloat(acc));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u && r_in_pair == 0u) {
                #pragma clang fp contract(off)
                const uint rope_p = (d_in_head - (kHeadDim - kRopeHeadDim)) >> 1;
                float cv, sv;
                p4_load_rope_cs_row(pos, 0u, rope_p, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, cv, sv);
                const float a = tg_red[sg_id];
                const float b = tg_red[sg_id + 1u];
                reinterpret_cast<device uint*>(Q)[row >> 1] =
                    as_type<uint>(bfloat2(bfloat((a * cv) - (b * sv)), bfloat((a * sv) + (b * cv))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Optional Wave 2a / 2b folded Phase-3c: idx_wq_b (4,096 rows -> 32x128) gated on !bypass_idx (FIXABLE-6!)
    if (do_folded && has_idx && !bypass_idx && P.idx_wqb_w_ptr != 0ull && P.idx_q_ptr != 0ull) {
        device bfloat* Iq = reinterpret_cast<device bfloat*>(P.idx_q_ptr);
        for (uint row = tg_id * 4u + sg_id; row < 4096u; row += NUM_TGS * 4u) {
            const device uint4* wr = reinterpret_cast<const device uint4*>(P.idx_wqb_w_ptr) + size_t(row) * size_t(wqb_ku4);
            const device uchar* sb = reinterpret_cast<const device uchar*>(P.idx_wqb_s_ptr) + size_t(row >> 5) * size_t(wqb_k32);
            float acc = 0.0f;
            for (uint kg = lane; kg < wqb_k32; kg += 32u) {
                const uint4 wa = wr[kg * 2u], wb = wr[kg * 2u + 1u];
                const uint u0 = kg * 16u;
                float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+0u)], tg_xf_u32[p4_swz_u32_idx(u0+1u)]))))
                        + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+2u)], tg_xf_u32[p4_swz_u32_idx(u0+3u)]))))
                        + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+4u)], tg_xf_u32[p4_swz_u32_idx(u0+5u)]))))
                        + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+6u)], tg_xf_u32[p4_swz_u32_idx(u0+7u)]))))
                        + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+8u)], tg_xf_u32[p4_swz_u32_idx(u0+9u)]))))
                        + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+10u)], tg_xf_u32[p4_swz_u32_idx(u0+11u)]))))
                        + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+12u)], tg_xf_u32[p4_swz_u32_idx(u0+13u)]))))
                        + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(uint2(tg_xf_u32[p4_swz_u32_idx(u0+14u)], tg_xf_u32[p4_swz_u32_idx(u0+15u)]))));
                acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) Iq[row] = bfloat(acc);
        }
    }
    if (do_folded && has_idx_wk && P.idx_wk_w_ptr != 0ull && P.idx_k_packed_68_ptr != 0ull && tg_id == 0u) {
        const device bfloat* lat = reinterpret_cast<const device bfloat*>(P.comp_latent_bf_ptr);
        const device bfloat* knw = reinterpret_cast<const device bfloat*>(P.idx_k_norm_w_ptr);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* tg_k = reinterpret_cast<threadgroup float*>(tg_xf_u32);
        // Dedicated 1-row/thread full dot for 128 dims -> norm -> RoPE -> 68 B pack
        float my_k = 0.0f;
        const device bfloat* kw = reinterpret_cast<const device bfloat*>(P.idx_wk_w_ptr) + size_t(tid) * 512u;
        for (uint j = 0u; j < 512u; ++j) my_k = fma(float(lat[j]), float(kw[j]), my_k);
        float sq = simd_sum(my_k * my_k);
        if (lane == 0u) tg_red[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3])) / 128.0f + P.norm_eps);
        tg_k[tid] = float(bfloat(my_k * inv * float(knw[tid])));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            #pragma clang fp contract(off)
            float cv, sv;
            p4_load_rope_cs_row(pos, 0u, tid, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, cv, sv);
            const float r0 = tg_k[64u + 2u * tid];
            const float r1 = tg_k[64u + 2u * tid + 1u];
            tg_k[64u + 2u * tid]      = float(bfloat((r0 * cv) - (r1 * sv)));
            tg_k[64u + 2u * tid + 1u] = float(bfloat((r0 * sv) + (r1 * cv)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v = tg_k[sg_id * 32u + lane];
        const float amax = max(simd_max(fabs(v)), 6.0f * as_type<float>(0x00800000u));
        const float scaled = amax * (1.0f / 6.0f);
        const uint32_t pb = as_type<uint32_t>(scaled);
        const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
        const float v_sc = v41_scale_inv_ftz_safe(v, e);
        const uint8_t nib = p4_f32_to_fp4_e2m1_safe(v_sc);
        const uint8_t hi = uint8_t(simd_shuffle_down(uint(nib), 1u));
        device uint8_t* out68 = reinterpret_cast<device uint8_t*>(P.idx_k_packed_68_ptr);
        if ((lane & 1u) == 0u) out68[sg_id * 16u + (lane >> 1)] = uint8_t((hi << 4) | (nib & 0xFu));
        if (lane == 0u) out68[64u + sg_id] = uint8_t(e + 127);
        threadgroup_barrier(mem_flags::mem_device);
        if (comp_emit && P.state_pool_ptr != 0ull && P.active_slots_ptr != 0ull) {
            const device BatchedV41StatePool* sp = reinterpret_cast<const device BatchedV41StatePool*>(P.state_pool_ptr);
            const uint sl = uint(reinterpret_cast<const device uint16_t*>(P.active_slots_ptr)[0]);
            const uint cidx = (P.ratio > 0u) ? (pos / P.ratio) : pos;
            const uint lpage = cidx >> 7;
            const uint off = cidx & 127u;
            if (sl < sp->max_batch && lpage < sp->max_pages_per_seq && P.kv_src_idx < kNumKvSrcLayers) {
                const int32_t phys = reinterpret_cast<const device int32_t*>(sp->page_table_ptr)[
                    (uint64_t(P.kv_src_idx) * sp->max_batch + sl) * sp->max_pages_per_seq + lpage];
                if (phys >= 0 && uint32_t(phys) < sp->n_idx_pages_cap && sp->idx_slab_shift < 32u) {
                    const uint idx_sh = sp->idx_slab_shift & 31u;
                    const uint slab_id = uint32_t(phys) >> idx_sh;
                    const uint in_slab = uint32_t(phys) & sp->idx_slab_mask;
                    const uint64_t slab_ptr = (slab_id < 4u) ? sp->idx_page_slab_ptrs[slab_id]
                                            : ((slab_id < 8u) ? sp->idx_page_slab_ptrs_hi[slab_id - 4u] : 0ull);
                    if (slab_ptr != 0ull) {
                        device uint8_t* dst_pg = reinterpret_cast<device uint8_t*>(slab_ptr)
                                               + (uint64_t(in_slab) * kPageRows + off) * kIdxRowBytes;
                        for (uint b = tid; b < kIdxRowBytes; b += 128u) dst_pg[b] = out68[b];
                    }
                }
            }
        }
    }
}

kernel void k_p4_b1_superop_attn_plain(
    constant P4SuperOpAttnArgs& P [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    // Exact TGMem = 2560 + 16 + 4 = 2,580 B <= 4,736 B! (0 bank conflicts via XOR swizzle!)
    threadgroup uint  tg_xf_u32[640];
    threadgroup float tg_red[4];
    threadgroup uint  tg_sense[1];
    static_assert(sizeof(tg_xf_u32) + sizeof(tg_red) + sizeof(tg_sense) <= 4736u, "BW-1 TGMem cap");
    uint local_sense = 0u;
    p4_run_superop_attn_core(P, tg_id, tid, sg_id, lane, tg_xf_u32, tg_red, tg_sense, local_sense, false);
}

kernel void k_p4_b1_superop_attn_folded(
    constant P4SuperOpAttnArgs& P [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup uint  tg_xf_u32[640];
    threadgroup float tg_red[4];
    threadgroup uint  tg_sense[1];
    static_assert(sizeof(tg_xf_u32) + sizeof(tg_red) + sizeof(tg_sense) <= 4736u, "BW-1 folded TGMem cap");
    uint local_sense = 0u;
    p4_run_superop_attn_core(P, tg_id, tid, sg_id, lane, tg_xf_u32, tg_red, tg_sense, local_sense, true);
}

// ============================================================================
// 11. BW-3: B=1 wo_b + FUSED hc_post_attn + DETERMINISTIC partial_hsq[320]
//           (CL 20..29 @ +2560 B, ZERO float atomics, 4x fma()) + 20-TG norm!
// ============================================================================
kernel void k_p4_b1_wob_hcpost_hsq(
    constant P4WoBHcPostArgs& P [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    // Grid = (160, 1, 1), TG = 1024 thr (32 SGs -> 32 cols/TG, 5120 / 32 = 160 exact TGs!)
    const uint col = tg_id * 32u + sg_id;
    if (col >= P.N) return;

    const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
    const device uint4* wr = reinterpret_cast<const device uint4*>(P.w_ptr) + size_t(col) * size_t(P.K >> 4);
    const device uchar* sb = reinterpret_cast<const device uchar*>(P.s2d_ptr) + size_t(col >> 5) * size_t(P.K32);

    float acc = 0.0f;
    for (int kg = int(lane); kg < int(P.K32); kg += 32) {
        const uint4 wa = wr[kg * 2], wb = wr[kg * 2 + 1];
        const uint ku  = uint(kg) * 4u;
        const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
        float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
        acc = p4_fma_ue8m0_safe(d, sb[kg], acc);
    }
    acc = simd_sum(acc);

    threadgroup float tg_hsq[32];
    if (lane == 0u) {
        const float sub_v = float(bfloat(acc));
        const device bfloat* h_old = reinterpret_cast<const device bfloat*>(P.h_old_ptr);
        const device float*  post  = reinterpret_cast<const device float*>(P.post_ptr);
        const device float*  comb  = reinterpret_cast<const device float*>(P.comb_ptr);
        const device float*  pre   = reinterpret_cast<const device float*>(P.pre_ptr);
        device bfloat* h_new       = reinterpret_cast<device bfloat*>(P.h_new_ptr);
        device bfloat* pre_bf      = reinterpret_cast<device bfloat*>(P.pre_bf_ptr);

        const float ho0 = float(h_old[0u * P.N + col]);
        const float ho1 = float(h_old[1u * P.N + col]);
        const float ho2 = float(h_old[2u * P.N + col]);
        const float ho3 = float(h_old[3u * P.N + col]);

        float hsq = 0.0f;
        float pre_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            const float c_dot = fma(comb[s * 4u + 3u], ho3,
                                fma(comb[s * 4u + 2u], ho2,
                                fma(comb[s * 4u + 1u], ho1, comb[s * 4u + 0u] * ho0)));
            const float hn = float(bfloat(fma(post[s], sub_v, c_dot)));
            h_new[s * P.N + col] = bfloat(hn);
            hsq = fma(hn, hn, hsq);
            pre_acc = fma(pre[s], hn, pre_acc);
        }
        pre_bf[col] = bfloat(pre_acc);
        tg_hsq[sg_id] = hsq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Deterministic partial_hsq[320] at sc.mhc_partial + 640 floats (bytes [2560..3839], CL 20..29)!
    if (sg_id == 0u && lane < 2u) {
        const uint b = lane * 16u;
        float sum16 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) sum16 += tg_hsq[b + i];
        reinterpret_cast<device float*>(P.mhc_partial_ptr)[kP4Bw3PartialHsqOffF32 + tg_id * 2u + lane] = sum16;
    }
}

kernel void k_p4_b1_mhc_norm_from_pre_hsq(
    constant P4MhcNormPreHsqArgs& P [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    // Grid = (20, 1, 1), TG = 256 thr (8 SGs): reads pre_bf + deterministic partial_hsq[320], skips h_new!
    if (tg_id >= 20u) return;
    const uint d = tg_id * 256u + tid;
    const device bfloat* pre_bf = reinterpret_cast<const device bfloat*>(P.pre_bf_ptr);
    const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(P.norm_w_ptr);
    device coherent(device) float* partial = reinterpret_cast<device coherent(device) float*>(P.mhc_partial_ptr);
    device bfloat* x_out        = reinterpret_cast<device bfloat*>(P.x_out_ptr);
    device bfloat* xq_out       = reinterpret_cast<device bfloat*>(P.xq_out_ptr);

    const float pbf = (d < P.d_dim) ? float(pre_bf[d]) : 0.0f;
    const float ps_sg = simd_sum(pbf * pbf);
    threadgroup float tg_red[8];
    if (lane == 0u) tg_red[sg_id] = ps_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        partial[tg_id * 2u + 1u] = (tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3])
                                 + (tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]);
    }

    const uint target = P.gen * 20u;
    device coherent(device) atomic_uint* bar_ps =
        reinterpret_cast<device coherent(device) atomic_uint*>(partial + 256u);
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        atomic_fetch_add_explicit(bar_ps, 1u, memory_order_acq_rel, mem_flags::mem_device);
        while (atomic_load_explicit(bar_ps, memory_order_acquire, mem_flags::mem_device) < target) {
        }
    }
    threadgroup_barrier(mem_flags::mem_device, memory_order_acquire, thread_scope_device);

    if (sg_id == 0u) {
        const float pv = (lane < 20u) ? partial[lane * 2u + 1u] : 0.0f;
        const float psum = simd_sum(pv);
        if (lane == 0u) tg_red[0] = 1.0f / metal::precise::sqrt(psum / float(P.d_dim) + P.norm_eps);
    } else if (sg_id == 1u && tg_id == 0u) {
        float hsq = 0.0f;
        for (uint i = lane; i < P.n_hsq; i += 32u) hsq += partial[kP4Bw3PartialHsqOffF32 + i];
        const float hsum = simd_sum(hsq);
        if (lane == 0u) partial[257u] = 1.0f / metal::precise::sqrt(hsum / float(4u * P.d_dim) + P.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float xv = (d < P.d_dim) ? float(bfloat((pbf * tg_red[0]) * float(norm_w[d]))) : 0.0f;
    const int ce = p4_act_scale_exp(max(simd_max(abs(xv)), 1e-4f));
    if (d < P.d_dim) {
        x_out[d] = bfloat(xv);
        xq_out[d] = p4_act_quant_bf16_exp(xv, ce);
    }
}

// ============================================================================
// UP3-TB4a OPT-IN (OFF BY DEFAULT): Prefill-Only On-the-Fly P4 E4M3 -> INT8 1D g64 BK=64
//   - Method D hardware rint(): biased FP32 exp = 148 - min(emax_rel, 147) (shift = 13 - emax_rel)
//     verified max_abs_i8 = 120 <= 127, 0 overflows, 0/4,698 exhaustive bit diffs!
//   - 0 B extra weight RAM, 0 Set 12 change, 0.000 ms B=1 decode regression, DEV-10 NaN safety intact!
//   - TGMem dbl-buf Ws0+Ws1 = 2 * 64 * 64 = 8,192 B + 2 * 64 * 2 B = 8,448 B (8.25 KiB < 16 KiB)
// ============================================================================
static inline uint p4_tb4a_e4m3_max_exp_u4(uint p) {
    const uint e0 = (p >> 3) & 0xFu;
    const uint e1 = (p >> 11) & 0xFu;
    const uint e2 = (p >> 19) & 0xFu;
    const uint e3 = (p >> 27) & 0xFu;
    return max(max(e0, e1), max(e2, e3));
}

static inline uint p4_tb4a_unpack_x4_i8_hwrint(uint p, float scale) {
    const float2 a02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7))) * scale;
    const uint q = p >> 8;
    const float2 a13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7))) * scale;
    const uchar b0 = uchar(int8_t(metal::clamp(metal::rint(a02.x), -127.0f, 127.0f)));
    const uchar b1 = uchar(int8_t(metal::clamp(metal::rint(a13.x), -127.0f, 127.0f)));
    const uchar b2 = uchar(int8_t(metal::clamp(metal::rint(a02.y), -127.0f, 127.0f)));
    const uchar b3 = uchar(int8_t(metal::clamp(metal::rint(a13.y), -127.0f, 127.0f)));
    return uint(b0) | (uint(b1) << 8) | (uint(b2) << 16) | (uint(b3) << 24);
}

// Reconstruct exact true outer weight scale 2^(e_tot_max - 140) safely for ALL e_tot_max in [0..270]
static inline float p4_tb4a_outer_w_scale(int e_tot_max) {
    const int biased = e_tot_max - 13; // (e_tot_max - 140) + 127
    if (biased >= 1 && biased <= 254) {
        return as_type<float>(uint(biased) << 23);
    }
    return metal::ldexp(1.0f, e_tot_max - 140);
}

kernel void k_p4_otf_e4m3_i8_1dg64_hwrint_bk64(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (m0 >= P.M || n0 >= P.N) return;

    // 14,720 B exact <= 16,384 B (2 TGs/core):
    //   Ws (4,096 B) + As (2,048 B) + Wsc (256 B) + Asc (128 B) + tY_i32 (8,192 B)
    threadgroup int8_t  Ws[BN * BK];
    threadgroup int8_t  As[BM * BK];
    threadgroup float   Wsc[BN];
    threadgroup float   Asc[BM];
    threadgroup int32_t tY_i32[BM * BN];

    const device bfloat* A_bf = reinterpret_cast<const device bfloat*>(P.a_ptr);
    const device uint4*  B_u4 = reinterpret_cast<const device uint4*>(P.b_ptr);
    const device uchar*  S2d  = reinterpret_cast<const device uchar*>(P.bs2d_ptr);
    device bfloat*       C_bf = reinterpret_cast<device bfloat*>(P.c_ptr);
    const uint k_u4 = P.K >> 4u;
    const uint k_g32 = P.K >> 5u;
    const uint k_steps = P.K >> 6u;

    const device int8_t* A_i8 = reinterpret_cast<const device int8_t*>(P.part_ptr);
    const device float*  A_sc = reinterpret_cast<const device float*>(P.part_ptr + uint64_t(P.M) * uint64_t(P.K));
    const bool have_a_i8 = (P.part_ptr != 0ull);

    auto tA = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>(As, extents<int, BK, BM>());
    auto tB = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws, extents<int, BK, BN>());
    auto tY = tensor<threadgroup int32_t, extents<int, BN, BM>, tensor_inline>(tY_i32, extents<int, BN, BM>());

    constexpr auto desc_mul = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mul, execution_simdgroups<8>> op_mul;
    auto acc_i32 = op_mul.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

    // Each of 256 threads owns exactly 8 output elements in FP32 (100% layout-independent exact scaling!)
    float cf[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) cf[i] = 0.0f;

    for (uint s = 0u; s < k_steps; ++s) {
        if (tid < 128u) {
            const uint r = tid >> 1u;
            const uint hk = tid & 1u;
            const uint row = min(n0 + r, P.N - 1u);
            const uint kg = s * 2u + hk;
            const device uint4* src = B_u4 + uint64_t(row) * k_u4 + uint64_t(kg) * 2u;
            const uint4 v0 = src[0];
            const uint4 v1 = src[1];
            const int sc = int(S2d[uint64_t(row >> 5u) * k_g32 + kg]);
            uint em = max(max(p4_tb4a_e4m3_max_exp_u4(v0.x), p4_tb4a_e4m3_max_exp_u4(v0.y)),
                          max(p4_tb4a_e4m3_max_exp_u4(v0.z), p4_tb4a_e4m3_max_exp_u4(v0.w)));
            em = max(em, max(max(p4_tb4a_e4m3_max_exp_u4(v1.x), p4_tb4a_e4m3_max_exp_u4(v1.y)),
                             max(p4_tb4a_e4m3_max_exp_u4(v1.z), p4_tb4a_e4m3_max_exp_u4(v1.w))));
            const int e_tot_loc = sc + max(int(em), 1);
            const int e_tot_max = max(e_tot_loc, simd_shuffle_xor(e_tot_loc, 1u));
            const int emax_rel = e_tot_max - sc;
            // Method D exact constant: biased FP32 exp = 148 - min(emax_rel, 147) (max_abs=120 <= 127!)
            const float scale = as_type<float>(uint(148 - min(emax_rel, 147)) << 23);
            threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(Ws + r * 64u + hk * 32u);
            dst_u4[0] = uint4(p4_tb4a_unpack_x4_i8_hwrint(v0.x, scale), p4_tb4a_unpack_x4_i8_hwrint(v0.y, scale),
                              p4_tb4a_unpack_x4_i8_hwrint(v0.z, scale), p4_tb4a_unpack_x4_i8_hwrint(v0.w, scale));
            dst_u4[1] = uint4(p4_tb4a_unpack_x4_i8_hwrint(v1.x, scale), p4_tb4a_unpack_x4_i8_hwrint(v1.y, scale),
                              p4_tb4a_unpack_x4_i8_hwrint(v1.z, scale), p4_tb4a_unpack_x4_i8_hwrint(v1.w, scale));
            if (hk == 0u) Wsc[r] = p4_tb4a_outer_w_scale(e_tot_max);
        }
        if (have_a_i8) {
            if (tid < uint((BM * BK) / 16)) {
                const uint r = (tid * 16u) / 64u;
                const uint c = (tid * 16u) % 64u;
                const uint mr = min(m0 + r, P.M - 1u);
                reinterpret_cast<threadgroup uint4*>(As)[tid] =
                    *reinterpret_cast<const device uint4*>(A_i8 + uint64_t(mr) * P.K + s * 64u + c);
                if (c == 0u) Asc[r] = A_sc[uint64_t(mr) * k_steps + s];
            }
        } else {
            for (uint r = sg_id; r < uint(BM); r += 8u) {
                const uint mr = min(m0 + r, P.M - 1u);
                const uint64_t base = uint64_t(mr) * P.K + uint64_t(s) * 64u + uint64_t(lane) * 2u;
                const float v0 = float(A_bf[base + 0u]);
                const float v1 = float(A_bf[base + 1u]);
                const float amax = simd_max(max(metal::abs(v0), metal::abs(v1)));
                const float sc_f = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                As[r * 64u + lane * 2u + 0u] = int8_t(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
                As[r * 64u + lane * 2u + 1u] = int8_t(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
                if (lane == 0u) Asc[r] = sc_f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_mul.run(tA, tB, acc_i32);
        acc_i32.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint e = i * 256u + tid;
            const uint r = e >> 6u;
            const uint c = e & 63u;
            cf[i] = fma(float(tY_i32[e]), Asc[r] * Wsc[c], cf[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        const uint e = i * 256u + tid;
        const uint r = e >> 6u;
        const uint c = e & 63u;
        if (m0 + r < P.M && n0 + c < P.N) {
            C_bf[uint64_t(m0 + r) * P.N + (n0 + c)] = bfloat(cf[i]);
        }
    }
}

// ============================================================================
// UP6-P1: STRICTLY LOSSLESS DENSE MXFP8 DUAL-VIEW DECODE KERNELS (0 BIT DIFFS)
//   Co-Finalist 1 (default ALU): PAIR-5b-256/1024 + shift_r
//     - Split-plane 4b+1b (uint2 lo4 + uint16 hi1), (ch, p, sub) esc_bytes
//     - 1-pass simd_ballot (masked per 8-lane segment for 256-wt chunks)
//     - Universal Core-5 32 B LUT (min_e=9 -> fast-path e_lut - shift_r in [2..14], 0 subnormal branch!)
//     - 8-lane 256-wt Q-RoPE: register simd_shuffle_xor(8u), 0 B TGMem, 0 barriers!
//   Co-Finalist 2 (min-byte): Trimmed SplitZip-Geo-4T (u32) + shift_r
//     - Trimmed row-strided sm4[N,K/8] & bm[N,K/16], blk_hdr 6|6|6|8|shift_r:3, +4 B sentinel
//     - gz_load_bits32 (b==0u UB-safe), esc_used==8 refill, 4 scans, Phase 1 pipelined, TGMem X-stage
//   NO separate G=4 engram.wkv PSO suite! NO B_tile=4 or 2-row-split!
// ============================================================================

constant uint kPairCore5Lut[8] = {
    0xCCCDDCDDu,
    0xDEEDBDDBu,
    0xCEECBCCBu,
    0xBBADDAEEu,
    0xBEEBACCAu,
    0x9DD9BAABu,
    0xAEEA9CC9u,
    0x009BB9AAu,
};

static inline uint p4_dv_pair5b_lut_byte(uint c5) {
    return (kPairCore5Lut[c5 >> 2] >> ((c5 & 3u) * 8u)) & 0xFFu;
}

static inline uint p4_dv_sm4_nibble(uint4 sm, uint j) {
    const uint wl = (j & 8u) ? sm.y : sm.x;
    const uint wh = (j & 8u) ? sm.w : sm.z;
    const uint w  = (j & 16u) ? wh : wl;
    return (w >> ((j & 7u) * 4u)) & 0xFu;
}

// Bit-exact OCP E4M3FN decode * 2^-8 (matching p4_dot_fp8_x4_raw half2 convention).
static inline float gz_fp8_alu_m8(uint smv, uint e) {
    const uint fp8_bits = ((smv & 8u) << 4) | (e << 3) | (smv & 7u);
    return float(as_type<half>(ushort(((fp8_bits & 0x80u) << 8) | ((fp8_bits & 0x7Fu) << 7))));
}

// UB-safe 32-bit unaligned bitstream loader (b==0u avoids <<32u UB!).
static inline uint gz_load_bits32(const device uint* base, uint bit_off) {
    const uint w = bit_off >> 5;
    const uint b = bit_off & 31u;
    const uint lo = base[w];
    if (b == 0u) return lo;
    const uint sh_hi = (32u - b) & 31u;
    return (lo >> b) | (base[w + 1u] << sh_hi);
}

// Compute dot(row_weights[local_row], X[b0..b0+bc-1]) for a PAIR-5b-256 (L=8) or PAIR-5b-1024 (L=32) matrix.
// All 32 lanes of the SG execute in lockstep so simd_ballot(is_esc) is always uniform!
template <uint L, uint B_MAX>
static inline void p4_dv_pair5b_row_dot(
    const device DvMatrixHeader* hdr,
    const device uchar* s2d_base,
    const device bfloat* x_base,
    uint x_stride_cols,
    uint x_col_off,
    uint local_row,
    bool valid_row,
    uint r_in_sg,
    uint sub,
    uint b0,
    uint bc,
    thread float (&acc)[B_MAX])
{
    for (uint bi = 0u; bi < B_MAX; ++bi) acc[bi] = 0.0f;
    const device uchar* raw_base = reinterpret_cast<const device uchar*>(hdr);
    const device uint4* sm4_all  = reinterpret_cast<const device uint4*>(raw_base + hdr->sm4_off);
    const device uint2* lo4_all  = reinterpret_cast<const device uint2*>(raw_base + hdr->plane1_off);
    const device ushort* hi1_all = reinterpret_cast<const device ushort*>(raw_base + hdr->plane2_off);
    const device uint* row_off   = reinterpret_cast<const device uint*>(raw_base + hdr->row_off_off);
    const device uchar* esc_buf  = raw_base + hdr->tail_off;

    const uint n_chunks = hdr->n_chunks;
    const uint k32      = hdr->k_cols >> 5;
    const uint chunk_wt = L * 32u;
    const uint seg_all  = (L == 8u) ? 0xFFu : 0xFFFFFFFFu;
    const uint seg_sh   = (L == 8u) ? (r_in_sg * 8u) : 0u;
    const uint rank_msk = (sub == 0u) ? 0u : ((1u << (sub & 31u)) - 1u);

    uint esc_cur = 0u;
    uint shift_r = 0u;
    const device uchar* sb_row = nullptr;
    const device uint4* sm4_row = nullptr;
    if (valid_row) {
        const uint reo = row_off[local_row];
        esc_cur = reo & kDvRowOffMask;
        shift_r = (reo >> (kDvRowShiftBit & 31u)) & kDvRowShiftMask;
        sb_row  = s2d_base + size_t(local_row >> 5) * size_t(k32);
        sm4_row = sm4_all + size_t(local_row) * size_t(k32);
    }

    for (uint ch = 0u; ch < n_chunks; ++ch) {
        const size_t li = (size_t(local_row) * size_t(n_chunks) + size_t(ch)) * size_t(L) + size_t(sub);
        uint4 sm = uint4(0u);
        uint2 lo = uint2(0u);
        ushort hi = 0u;
        uchar sc = 127u;
        const uint k_lane0 = ch * chunk_wt + sub * 32u;
        if (valid_row) {
            sm = sm4_row[ch * L + sub];
            lo = lo4_all[li];
            hi = hi1_all[li];
            sc = sb_row[k_lane0 >> 5];
        }

        float d[B_MAX];
        for (uint bi = 0u; bi < B_MAX; ++bi) d[bi] = 0.0f;

        for (uint p = 0u; p < 16u; ++p) {
            uint c5 = 0u;
            bool is_esc = false;
            if (valid_row) {
                const uint lo_w = (p & 8u) ? lo.y : lo.x;
                c5 = ((lo_w >> ((p & 7u) * 4u)) & 0xFu) | (((uint(hi) >> (p & 15u)) & 1u) << 4);
                is_esc = (c5 == 31u);
            }
            const uint ballot   = uint(simd_vote::vote_t(simd_ballot(is_esc)));
            const uint seg_mask = (ballot >> (seg_sh & 31u)) & seg_all;
            if (valid_row) {
                uint e0_t, e1_t;
                if (is_esc) {
                    const uint rank = popcount(seg_mask & rank_msk);
                    const uint e01  = uint(esc_buf[esc_cur + rank]);
                    e0_t = (((e01 >> 4) & 0xFu) - shift_r) & 0xFu;
                    e1_t = ((e01 & 0xFu) - shift_r) & 0xFu;
                } else {
                    // Universal Core-5 LUT guarantees min_e = 9, so e_lut - shift_r in [2..14] (100% normal!).
                    const uint e01 = p4_dv_pair5b_lut_byte(c5);
                    e0_t = ((e01 >> 4) & 0xFu) - shift_r;
                    e1_t = (e01 & 0xFu) - shift_r;
                }
                const uint j0 = p * 2u;
                const float w0 = gz_fp8_alu_m8(p4_dv_sm4_nibble(sm, j0), e0_t);
                const float w1 = gz_fp8_alu_m8(p4_dv_sm4_nibble(sm, j0 + 1u), e1_t);
                const uint xk = x_col_off + k_lane0 + j0;
                for (uint bi = 0u; bi < bc; ++bi) {
                    const device bfloat* xb = x_base + size_t(b0 + bi) * size_t(x_stride_cols) + xk;
                    d[bi] = fma(w1, float(xb[1]), fma(w0, float(xb[0]), d[bi]));
                }
            }
            esc_cur += popcount(seg_mask);
        }

        if (valid_row) {
            for (uint bi = 0u; bi < bc; ++bi) {
                acc[bi] = p4_fma_ue8m0_safe(d[bi], sc, acc[bi]);
            }
        }
    }
}

// Compute dot(row_weights[local_row], x_tg[0..bc-1][0..1023]) for trimmed SplitZip-Geo-4T (u32) + shift_r.
// Uses gz_load_bits32 (b==0u UB-safe), esc_used==8 refill, 4 prefix sums, Phase 1 pipelined, TGMem X-staging.
template <uint B_MAX>
static inline void p4_dv_geo4t_row_dot(
    const device DvMatrixHeader* hdr,
    const device uchar* s2d_base,
    threadgroup const bfloat* x_tg,
    const device bfloat* x_base,
    uint x_stride_cols,
    uint x_col_off,
    uint local_row,
    bool valid_row,
    uint lane,
    uint b0,
    uint bc,
    uint tid,
    uint tpg,
    thread float (&acc)[B_MAX],
    threadgroup bfloat* x_stage_wr)
{
    for (uint bi = 0u; bi < B_MAX; ++bi) acc[bi] = 0.0f;
    const device uchar* raw_base = reinterpret_cast<const device uchar*>(hdr);
    const device uint4* sm4_all  = reinterpret_cast<const device uint4*>(raw_base + hdr->sm4_off);
    const device uint2* bm_all   = reinterpret_cast<const device uint2*>(raw_base + hdr->plane1_off);
    const device uint* bh_all    = reinterpret_cast<const device uint*>(raw_base + hdr->plane2_off);
    const device uint* rto_all   = reinterpret_cast<const device uint*>(raw_base + hdr->row_off_off);
    const device uint* tail_u32  = reinterpret_cast<const device uint*>(raw_base + hdr->tail_off);

    const uint n_blk = hdr->n_chunks;
    const uint k32   = hdr->k_cols >> 5;
    uint cur_w = valid_row ? rto_all[local_row] : 0u;
    const device uchar* sb_row = valid_row ? (s2d_base + size_t(local_row >> 5) * size_t(k32)) : nullptr;
    const device uint4* sm4_row = valid_row ? (sm4_all + size_t(local_row) * size_t(k32)) : nullptr;
    const device uint2* bm_row  = valid_row ? (bm_all + size_t(local_row) * size_t(k32)) : nullptr;
    const device uint* bh_row   = valid_row ? (bh_all + size_t(local_row) * size_t(n_blk)) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k_blk = b * 1024u;
        const uint al = min(32u, (hdr->k_cols - k_blk) >> 5);
        // Cooperative TGMem X-staging for current 1024-wt block (2 KiB / batch item, <= 8 KiB for B_MAX=4!)
        if (x_stage_wr != nullptr) {
            const uint copy_n = al * 32u;
            for (uint bi = 0u; bi < bc; ++bi) {
                const device bfloat* xs = x_base + size_t(b0 + bi) * size_t(x_stride_cols) + x_col_off + k_blk;
                threadgroup bfloat* xd = x_stage_wr + bi * 1024u;
                for (uint i = tid; i < copy_n; i += tpg) {
                    xd[i] = xs[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool lane_act = valid_row && (lane < al);
        uint w_s10 = 0u, w_s11 = 0u, w_s11b = 0u, w_esc = 0u, shift_r = 0u;
        if (valid_row) {
            const uint bh = bh_row[b];
            w_s10   = dv_geo4t_hdr_s10(bh);
            w_s11   = dv_geo4t_hdr_s11(bh);
            w_s11b  = dv_geo4t_hdr_s11b(bh);
            w_esc   = dv_geo4t_hdr_esc(bh);
            shift_r = dv_geo4t_hdr_shift_r(bh);
        }
        const device uint* p_s10  = tail_u32 + cur_w;
        const device uint* p_s11  = p_s10 + w_s10;
        const device uint* p_s11b = p_s11 + w_s11;
        const device uint* p_esc  = p_s11b + w_s11b;
        if (valid_row) cur_w += w_s10 + w_s11 + w_s11b + w_esc;

        // Hop 1: load bm & compute n10/n11
        uint b0m = 0u, b1m = 0u;
        if (lane_act) {
            const uint2 bm = bm_row[(k_blk >> 5) + lane];
            b0m = bm.x;
            b1m = bm.y;
        }
        const uint m10 = b1m & ~b0m;
        const uint m11 = b1m & b0m;
        const uint n10 = popcount(m10);
        const uint n11 = popcount(m11);

        // Scans 1 & 2 (uniform across all 32 lanes)
        const uint off10 = simd_prefix_exclusive_sum(n10);
        const uint off11 = simd_prefix_exclusive_sum(n11);

        // Phase 1 pipelined: issue s10c load alongside s11c load BEFORE Scan 3!
        const uint s10c = (lane_act && n10 != 0u) ? gz_load_bits32(p_s10, off10) : 0u;
        const uint s11c = (lane_act && n11 != 0u) ? gz_load_bits32(p_s11, off11) : 0u;

        const uint mask11 = (n11 == 32u) ? 0xFFFFFFFFu : ((n11 == 0u) ? 0u : ((1u << n11) - 1u));
        const uint n11b   = popcount(s11c & mask11);
        const uint off11b = simd_prefix_exclusive_sum(n11b); // Scan 3

        const uint s11bc = (lane_act && n11b != 0u) ? gz_load_bits32(p_s11b, off11b) : 0u;
        const uint mask11b = (n11b == 32u) ? 0xFFFFFFFFu : ((n11b == 0u) ? 0u : ((1u << n11b) - 1u));
        const uint nesc   = popcount(s11bc & mask11b);
        const uint offesc = simd_prefix_exclusive_sum(nesc); // Scan 4

        if (lane_act) {
            const uint4 sm = sm4_row[(k_blk >> 5) + lane];
            const uchar sc = sb_row[(k_blk >> 5) + lane];
            const uint lk = lane * 32u;
            float d[B_MAX];
            for (uint bi = 0u; bi < B_MAX; ++bi) d[bi] = 0.0f;

            // 0-tail (e_enc = 13 or 12)
            uint mm = ~b1m;
            while (mm != 0u) {
                const uint j = ctz(mm);
                mm &= (mm - 1u);
                const uint e_enc = ((b0m >> j) & 1u) ? 12u : 13u;
                const float w = gz_fp8_alu_m8(p4_dv_sm4_nibble(sm, j), (e_enc - shift_r) & 0xFu);
                for (uint bi = 0u; bi < bc; ++bi) {
                    const float xv = (x_tg != nullptr)
                        ? float(x_tg[bi * 1024u + lk + j])
                        : float(x_base[size_t(b0 + bi) * size_t(x_stride_cols) + x_col_off + k_blk + lk + j]);
                    d[bi] = fma(w, xv, d[bi]);
                }
            }
            // 1-tail (e_enc = 11 or 14)
            mm = m10;
            uint t10 = s10c;
            while (mm != 0u) {
                const uint j = ctz(mm);
                mm &= (mm - 1u);
                const uint e_enc = (t10 & 1u) ? 14u : 11u;
                t10 >>= 1;
                const float w = gz_fp8_alu_m8(p4_dv_sm4_nibble(sm, j), (e_enc - shift_r) & 0xFu);
                for (uint bi = 0u; bi < bc; ++bi) {
                    const float xv = (x_tg != nullptr)
                        ? float(x_tg[bi * 1024u + lk + j])
                        : float(x_base[size_t(b0 + bi) * size_t(x_stride_cols) + x_col_off + k_blk + lk + j]);
                    d[bi] = fma(w, xv, d[bi]);
                }
            }
            // 2+/3+/esc (e_enc = 10, 9, or 4-bit escape with esc_used == 8 refill!)
            mm = m11;
            uint t11 = s11c, t11b = s11bc;
            uint ebit = offesc << 2;
            uint ec = (nesc != 0u) ? gz_load_bits32(p_esc, ebit) : 0u;
            uint eu = 0u;
            while (mm != 0u) {
                const uint j = ctz(mm);
                mm &= (mm - 1u);
                uint e_enc = 10u;
                if (t11 & 1u) {
                    if (t11b & 1u) {
                        if (eu == 8u) {
                            ebit += 32u;
                            ec = gz_load_bits32(p_esc, ebit);
                            eu = 0u;
                        }
                        e_enc = ec & 0xFu;
                        ec >>= 4;
                        eu += 1u;
                    } else {
                        e_enc = 9u;
                    }
                    t11b >>= 1;
                }
                t11 >>= 1;
                const float w = gz_fp8_alu_m8(p4_dv_sm4_nibble(sm, j), (e_enc - shift_r) & 0xFu);
                for (uint bi = 0u; bi < bc; ++bi) {
                    const float xv = (x_tg != nullptr)
                        ? float(x_tg[bi * 1024u + lk + j])
                        : float(x_base[size_t(b0 + bi) * size_t(x_stride_cols) + x_col_off + k_blk + lk + j]);
                    d[bi] = fma(w, xv, d[bi]);
                }
            }
            for (uint bi = 0u; bi < bc; ++bi) {
                acc[bi] = p4_fma_ue8m0_safe(d[bi], sc, acc[bi]);
            }
        }
        if (x_stage_wr != nullptr) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// PAIR-5b-1024 (32 lanes/row, 4 rows/TG, 128 thr) — general + dual-matrix
// ----------------------------------------------------------------------------
kernel void k_p4_dv_pair5b_gemv_32_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sg_id;
    const bool valid = (row < P.N);
    const bool second = (row >= P.N1) && (P.w2_ptr != 0ULL);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(second ? P.w2_ptr : P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(second ? P.s2d_2_ptr : P.s2d_ptr);
    const uint lrow = second ? (row - P.N1) : row;
    float acc[1];
    p4_dv_pair5b_row_dot<32u, 1u>(
        hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
        lrow, valid, 0u, lane, 0u, 1u, acc);
    const float sum = simd_sum(acc[0]);
    if (valid && lane == 0u) {
        device bfloat* Y = reinterpret_cast<device bfloat*>(second ? P.y2_ptr : P.y_ptr);
        Y[lrow] = bfloat(sum);
    }
}

kernel void k_p4_dv_pair5b_gemv_32_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sg_id;
    const bool valid = (row < P.N);
    const bool second = (row >= P.N1) && (P.w2_ptr != 0ULL);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(second ? P.w2_ptr : P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(second ? P.s2d_2_ptr : P.s2d_ptr);
    const uint lrow = second ? (row - P.N1) : row;
    const uint out_stride = second ? (P.N - P.N1) : P.N1;
    device bfloat* Y = reinterpret_cast<device bfloat*>(second ? P.y2_ptr : P.y_ptr);

    for (uint b0 = 0u; b0 < P.B; b0 += 4u) {
        const uint bc = min(4u, P.B - b0);
        float acc[4];
        p4_dv_pair5b_row_dot<32u, 4u>(
            hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
            lrow, valid, 0u, lane, b0, bc, acc);
        for (uint bi = 0u; bi < bc; ++bi) {
            const float sum = simd_sum(acc[bi]);
            if (valid && lane == 0u) {
                Y[size_t(b0 + bi) * size_t(out_stride) + lrow] = bfloat(sum);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// PAIR-5b-256 (8 lanes/row, 4 rows/SG, 16 rows/TG, 128 thr) — sh_w2 / idx_wqb
// ----------------------------------------------------------------------------
kernel void k_p4_dv_pair5b_gemv_8_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4  = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = tgid * 16u + sg_id * 4u + r4;
    const bool valid = (row < P.N);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    float acc[1];
    p4_dv_pair5b_row_dot<8u, 1u>(
        hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
        row, valid, r4, sub, 0u, 1u, acc);
    float sum = acc[0];
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 4u);
    if (valid && sub == 0u) {
        reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(sum);
    }
}

kernel void k_p4_dv_pair5b_gemv_8_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4  = lane >> 3;
    const uint sub = lane & 7u;
    const uint row = tgid * 16u + sg_id * 4u + r4;
    const bool valid = (row < P.N);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);

    for (uint b0 = 0u; b0 < P.B; b0 += 4u) {
        const uint bc = min(4u, P.B - b0);
        float acc[4];
        p4_dv_pair5b_row_dot<8u, 4u>(
            hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
            row, valid, r4, sub, b0, bc, acc);
        for (uint bi = 0u; bi < bc; ++bi) {
            float sum = acc[bi];
            sum += simd_shuffle_xor(sum, 1u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 4u);
            if (valid && sub == 0u) {
                Y[size_t(b0 + bi) * size_t(P.N) + row] = bfloat(sum);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// PAIR-5b-256 Q-RoPE (8 lanes/row, 4 rows/SG, pure-register simd_shuffle_xor(8u), 0 B TGMem, 0 bars!)
// ----------------------------------------------------------------------------
kernel void k_p4_dv_pair5b_wqb_rope_8_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4   = lane >> 3;
    const uint sub  = lane & 7u;
    const uint row0 = tgid * 16u + sg_id * 4u;
    const uint row  = row0 + r4;
    const bool valid = (row < P.N);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    float acc[1];
    p4_dv_pair5b_row_dot<8u, 1u>(
        hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
        row, valid, r4, sub, 0u, 1u, acc);
    float sum = acc[0];
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 4u);

    const uint d_in_head = row0 & (kHeadDim - 1u);
    device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
    if (d_in_head < (kHeadDim - kRopeHeadDim)) {
        if (valid && sub == 0u) Q[row] = bfloat(sum);
    } else {
        const float y_bf = float(bfloat(sum));
        const float y_partner = simd_shuffle_xor(y_bf, 8u);
        if (sub == 0u && ((r4 & 1u) == 0u) && (row + 1u < P.N)) {
            #pragma clang fp contract(off)
            const uint pair_idx = (d_in_head + r4 - (kHeadDim - kRopeHeadDim)) >> 1;
            const uint pos = p4_resolve_rope_pos(0u, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c, s;
            p4_load_rope_cs_row(pos, 0u, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
            Q[row]      = bfloat((y_bf * c) - (y_partner * s));
            Q[row + 1u] = bfloat((y_bf * s) + (y_partner * c));
        }
    }
}

kernel void k_p4_dv_pair5b_wqb_rope_8_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4   = lane >> 3;
    const uint sub  = lane & 7u;
    const uint row0 = tgid * 16u + sg_id * 4u;
    const uint row  = row0 + r4;
    const bool valid = (row < P.N);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const uint d_in_head = row0 & (kHeadDim - 1u);
    device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);

    for (uint b0 = 0u; b0 < P.B; b0 += 4u) {
        const uint bc = min(4u, P.B - b0);
        float acc[4];
        p4_dv_pair5b_row_dot<8u, 4u>(
            hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
            row, valid, r4, sub, b0, bc, acc);
        for (uint bi = 0u; bi < bc; ++bi) {
            float sum = acc[bi];
            sum += simd_shuffle_xor(sum, 1u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 4u);
            if (d_in_head < (kHeadDim - kRopeHeadDim)) {
                if (valid && sub == 0u) Q[size_t(b0 + bi) * size_t(P.N) + row] = bfloat(sum);
            } else {
                const float y_bf = float(bfloat(sum));
                const float y_partner = simd_shuffle_xor(y_bf, 8u);
                if (sub == 0u && ((r4 & 1u) == 0u) && (row + 1u < P.N)) {
                    #pragma clang fp contract(off)
                    const uint pair_idx = (d_in_head + r4 - (kHeadDim - kRopeHeadDim)) >> 1;
                    const uint pos = p4_resolve_rope_pos(b0 + bi, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                    float c, s;
                    p4_load_rope_cs_row(pos, b0 + bi, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                    Q[size_t(b0 + bi) * size_t(P.N) + row]      = bfloat((y_bf * c) - (y_partner * s));
                    Q[size_t(b0 + bi) * size_t(P.N) + row + 1u] = bfloat((y_bf * s) + (y_partner * c));
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// PAIR-5b-1024 fused wo_a + act_quant (32 rows/TG, 8 SGs, 4 rows/SG)
// ----------------------------------------------------------------------------
kernel void k_p4_dv_pair5b_woa_aq(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_y[32];
    const uint row0 = tgid * 32u;
    const uint grp  = row0 / kOLoraRank;
    const uint x_col_off = grp * P.K;
    const uint x_stride  = kNumHeads * kHeadDim;
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    device bfloat* Yq = reinterpret_cast<device bfloat*>(P.y_ptr);

    for (uint b = 0u; b < P.B; ++b) {
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r_loc = sg_id + rr * 8u;
            const uint row   = row0 + r_loc;
            const bool valid = (row < P.N);
            float acc[1];
            p4_dv_pair5b_row_dot<32u, 1u>(
                hdr, s2d, reinterpret_cast<const device bfloat*>(P.x_ptr), x_stride, x_col_off,
                row, valid, 0u, lane, b, 1u, acc);
            const float sum = simd_sum(acc[0]);
            if (lane == 0u) tg_y[r_loc] = valid ? float(bfloat(sum)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint row = row0 + lane;
            const float v  = tg_y[lane];
            const float sc = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
            if (row < P.N) Yq[size_t(b) * size_t(P.N) + row] = p4_act_quant_bf16(v, sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// PAIR-5b-1024 fused shared_w13 + SwiGLU + act_quant (32 rows/TG, 8 SGs, 4 rows/SG)
// ----------------------------------------------------------------------------
kernel void k_p4_dv_pair5b_shared_swiglu(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_h[32];
    const uint row0 = tgid * 32u;
    const device DvMatrixHeader* hdr1 = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d1 = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const device DvMatrixHeader* hdr3 = reinterpret_cast<const device DvMatrixHeader*>(P.w2_ptr);
    const device uchar* s2d3 = reinterpret_cast<const device uchar*>(P.s2d_2_ptr);
    device bfloat* Hq = reinterpret_cast<device bfloat*>(P.y_ptr);
    const float lim = P.swiglu_limit;

    for (uint b = 0u; b < P.B; ++b) {
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r_loc = sg_id + rr * 8u;
            const uint row   = row0 + r_loc;
            const bool valid = (row < P.N1);
            float g_acc[1], u_acc[1];
            p4_dv_pair5b_row_dot<32u, 1u>(
                hdr1, s2d1, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
                row, valid, 0u, lane, b, 1u, g_acc);
            p4_dv_pair5b_row_dot<32u, 1u>(
                hdr3, s2d3, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
                row, valid, 0u, lane, b, 1u, u_acc);
            const float g = simd_sum(g_acc[0]);
            const float u = simd_sum(u_acc[0]);
            if (lane == 0u) {
                if (valid) {
                    const float gv = min(float(bfloat(g)), lim);
                    const float uv = clamp(float(bfloat(u)), -lim, lim);
                    tg_h[r_loc] = float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv));
                } else {
                    tg_h[r_loc] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint row = row0 + lane;
            const float v  = tg_h[lane];
            const float sc = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
            if (row < P.N1) Hq[size_t(b) * size_t(P.N1) + row] = p4_act_quant_bf16(v, sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// SplitZip-Geo-4T (u32) + shift_r + TGMem X-staging (4 rows/TG, 128 thr)
// ----------------------------------------------------------------------------
kernel void k_p4_dv_geo4t_gemv_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup bfloat x_tg[1024];
    const uint row = tgid * 4u + sg_id;
    const bool valid = (row < P.N);
    const bool second = (row >= P.N1) && (P.w2_ptr != 0ULL);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(second ? P.w2_ptr : P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(second ? P.s2d_2_ptr : P.s2d_ptr);
    const uint lrow = second ? (row - P.N1) : row;
    float acc[1];
    p4_dv_geo4t_row_dot<1u>(
        hdr, s2d, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
        lrow, valid, lane, 0u, 1u, sg_id * 32u + lane, 128u, acc, x_tg);
    const float sum = simd_sum(acc[0]);
    if (valid && lane == 0u) {
        reinterpret_cast<device bfloat*>(second ? P.y2_ptr : P.y_ptr)[lrow] = bfloat(sum);
    }
}

kernel void k_p4_dv_geo4t_gemv_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup bfloat x_tg[4 * 1024];
    const uint row = tgid * 4u + sg_id;
    const bool valid = (row < P.N);
    const bool second = (row >= P.N1) && (P.w2_ptr != 0ULL);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(second ? P.w2_ptr : P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(second ? P.s2d_2_ptr : P.s2d_ptr);
    const uint lrow = second ? (row - P.N1) : row;
    const uint out_stride = second ? (P.N - P.N1) : P.N1;
    device bfloat* Y = reinterpret_cast<device bfloat*>(second ? P.y2_ptr : P.y_ptr);

    for (uint b0 = 0u; b0 < P.B; b0 += 4u) {
        const uint bc = min(4u, P.B - b0);
        float acc[4];
        p4_dv_geo4t_row_dot<4u>(
            hdr, s2d, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
            lrow, valid, lane, b0, bc, sg_id * 32u + lane, 128u, acc, x_tg);
        for (uint bi = 0u; bi < bc; ++bi) {
            const float sum = simd_sum(acc[bi]);
            if (valid && lane == 0u) {
                Y[size_t(b0 + bi) * size_t(out_stride) + lrow] = bfloat(sum);
            }
        }
    }
}

kernel void k_p4_dv_geo4t_wqb_rope_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup bfloat x_tg[1024];
    threadgroup float y_tg[4];
    const uint row0 = tgid * 4u;
    const uint row  = row0 + sg_id;
    const bool valid = (row < P.N);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    float acc[1];
    p4_dv_geo4t_row_dot<1u>(
        hdr, s2d, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
        row, valid, lane, 0u, 1u, sg_id * 32u + lane, 128u, acc, x_tg);
    const float sum = simd_sum(acc[0]);
    if (lane == 0u) y_tg[sg_id] = valid ? float(bfloat(sum)) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u && lane < 4u) {
        const uint d_in_head = row0 & (kHeadDim - 1u);
        device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
        const uint r = row0 + lane;
        if (d_in_head < (kHeadDim - kRopeHeadDim)) {
            if (r < P.N) Q[r] = bfloat(y_tg[lane]);
        } else if ((lane & 1u) == 0u && (r + 1u < P.N)) {
            #pragma clang fp contract(off)
            const uint pair_idx = (d_in_head + lane - (kHeadDim - kRopeHeadDim)) >> 1;
            const uint pos = p4_resolve_rope_pos(0u, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c, s;
            p4_load_rope_cs_row(pos, 0u, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
            const float a  = y_tg[lane];
            const float bv = y_tg[lane + 1u];
            Q[r]      = bfloat((a * c) - (bv * s));
            Q[r + 1u] = bfloat((a * s) + (bv * c));
        }
    }
}

kernel void k_p4_dv_geo4t_wqb_rope_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup bfloat x_tg[4 * 1024];
    threadgroup float y_tg[4][4];
    const uint row0 = tgid * 4u;
    const uint row  = row0 + sg_id;
    const bool valid = (row < P.N);
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const uint d_in_head = row0 & (kHeadDim - 1u);
    device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);

    for (uint b0 = 0u; b0 < P.B; b0 += 4u) {
        const uint bc = min(4u, P.B - b0);
        float acc[4];
        p4_dv_geo4t_row_dot<4u>(
            hdr, s2d, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
            row, valid, lane, b0, bc, sg_id * 32u + lane, 128u, acc, x_tg);
        for (uint bi = 0u; bi < bc; ++bi) {
            const float sum = simd_sum(acc[bi]);
            if (lane == 0u) y_tg[bi][sg_id] = valid ? float(bfloat(sum)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && lane < 4u) {
            const uint r = row0 + lane;
            for (uint bi = 0u; bi < bc; ++bi) {
                if (d_in_head < (kHeadDim - kRopeHeadDim)) {
                    if (r < P.N) Q[size_t(b0 + bi) * size_t(P.N) + r] = bfloat(y_tg[bi][lane]);
                } else if ((lane & 1u) == 0u && (r + 1u < P.N)) {
                    #pragma clang fp contract(off)
                    const uint pair_idx = (d_in_head + lane - (kHeadDim - kRopeHeadDim)) >> 1;
                    const uint pos = p4_resolve_rope_pos(b0 + bi, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                    float c, s;
                    p4_load_rope_cs_row(pos, b0 + bi, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                    const float a  = y_tg[bi][lane];
                    const float bv = y_tg[bi][lane + 1u];
                    Q[size_t(b0 + bi) * size_t(P.N) + r]      = bfloat((a * c) - (bv * s));
                    Q[size_t(b0 + bi) * size_t(P.N) + r + 1u] = bfloat((a * s) + (bv * c));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_p4_dv_geo4t_woa_aq(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_y[32];
    threadgroup bfloat x_tg[1024];
    const uint row0 = tgid * 32u;
    const uint grp  = row0 / kOLoraRank;
    const uint x_col_off = grp * P.K;
    const uint x_stride  = kNumHeads * kHeadDim;
    const device DvMatrixHeader* hdr = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    device bfloat* Yq = reinterpret_cast<device bfloat*>(P.y_ptr);

    for (uint b = 0u; b < P.B; ++b) {
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r_loc = sg_id + rr * 8u;
            const uint row   = row0 + r_loc;
            const bool valid = (row < P.N);
            float acc[1];
            p4_dv_geo4t_row_dot<1u>(
                hdr, s2d, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), x_stride, x_col_off,
                row, valid, lane, b, 1u, sg_id * 32u + lane, 256u, acc, x_tg);
            const float sum = simd_sum(acc[0]);
            if (lane == 0u) tg_y[r_loc] = valid ? float(bfloat(sum)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint row = row0 + lane;
            const float v  = tg_y[lane];
            const float sc = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
            if (row < P.N) Yq[size_t(b) * size_t(P.N) + row] = p4_act_quant_bf16(v, sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_p4_dv_geo4t_shared_swiglu(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup float tg_h[32];
    threadgroup bfloat x_tg[1024];
    const uint row0 = tgid * 32u;
    const device DvMatrixHeader* hdr1 = reinterpret_cast<const device DvMatrixHeader*>(P.w_ptr);
    const device uchar* s2d1 = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const device DvMatrixHeader* hdr3 = reinterpret_cast<const device DvMatrixHeader*>(P.w2_ptr);
    const device uchar* s2d3 = reinterpret_cast<const device uchar*>(P.s2d_2_ptr);
    device bfloat* Hq = reinterpret_cast<device bfloat*>(P.y_ptr);
    const float lim = P.swiglu_limit;

    for (uint b = 0u; b < P.B; ++b) {
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r_loc = sg_id + rr * 8u;
            const uint row   = row0 + r_loc;
            const bool valid = (row < P.N1);
            float g_acc[1], u_acc[1];
            p4_dv_geo4t_row_dot<1u>(
                hdr1, s2d1, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
                row, valid, lane, b, 1u, sg_id * 32u + lane, 256u, g_acc, x_tg);
            p4_dv_geo4t_row_dot<1u>(
                hdr3, s2d3, x_tg, reinterpret_cast<const device bfloat*>(P.x_ptr), P.K, 0u,
                row, valid, lane, b, 1u, sg_id * 32u + lane, 256u, u_acc, x_tg);
            const float g = simd_sum(g_acc[0]);
            const float u = simd_sum(u_acc[0]);
            if (lane == 0u) {
                if (valid) {
                    const float gv = min(float(bfloat(g)), lim);
                    const float uv = clamp(float(bfloat(u)), -lim, lim);
                    tg_h[r_loc] = float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv));
                } else {
                    tg_h[r_loc] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint row = row0 + lane;
            const float v  = tg_h[lane];
            const float sc = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
            if (row < P.N1) Hq[size_t(b) * size_t(P.N1) + row] = p4_act_quant_bf16(v, sc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 8. CAMPAIGN UP-6 PILLAR UP6-P2: MXFP7 E3M3 OFFLINE-PERMUTED 7xuint32 SUITE
//    - 84 inner-loop / 88 total raw MSL IALU (-4 BELOW P0's 92!), 0 extra ptr regs
//    - BOTH Tile64 3-subarray (16 KiB TGMem) & RM coop-TG BK_stage=256 (30 KiB)
//      achieve exact ideal 28.0 32B-sectors/SG/BK64 (0 straddles on all 10 shapes)
//    - Strict fast_ok = (sc >= 6u && sc <= 242u) + pre=4096.0f / sc+36u / sc==255->qNaN
//      edge helper (16x fix vs p4_ue8m0_edge_factors!)
//    - kP4CheckWeightNan MUST remain false on E3M3 payloads (0x7F is finite -30.0!)
//    - Function constants (1) & (2) are ONLY referenced by k_p4_e3m3_* kernels so
//      all existing k_p4_* E4M3FN PSOs remain 100% unchanged!
// ============================================================================

constant uint kP4E3m3UnpackMode [[function_constant(1)]]; // 0=half2->f32, 1=bf2 fma, 2=half2 hmul
constant uint kP4E3m3DualMask   [[function_constant(2)]]; // bit0=primary E3M3, bit1=secondary E3M3

// Exact offline-permuted 7xuint32 -> 16 half2 pairs (each half = exact E3M3 * 2^-12).
// Inner-loop raw MSL IALU count: 7 * (5 + 4) + 11 + 10 = 84 (+ ~4 hoisted = 88, -4 vs P0!).
static inline void p4_e3m3_unpack_7xu32_to_h2(
    uint u0, uint u1, uint u2, uint u3, uint u4, uint u5, uint u6,
    thread uint h2[16])
{
    constexpr uint kMaskEm = 0x1F801F80u;
    constexpr uint kMaskS  = 0x80008000u;
    h2[0]  = ((u0 << 7) & kMaskEm) | ((u0 << 9) & kMaskS);
    h2[1]  = ( u0       & kMaskEm) | ((u0 << 2) & kMaskS);
    h2[2]  = ((u1 << 7) & kMaskEm) | ((u1 << 9) & kMaskS);
    h2[3]  = ( u1       & kMaskEm) | ((u1 << 2) & kMaskS);
    h2[4]  = ((u2 << 7) & kMaskEm) | ((u2 << 9) & kMaskS);
    h2[5]  = ( u2       & kMaskEm) | ((u2 << 2) & kMaskS);
    h2[6]  = ((u3 << 7) & kMaskEm) | ((u3 << 9) & kMaskS);
    h2[7]  = ( u3       & kMaskEm) | ((u3 << 2) & kMaskS);
    h2[8]  = ((u4 << 7) & kMaskEm) | ((u4 << 9) & kMaskS);
    h2[9]  = ( u4       & kMaskEm) | ((u4 << 2) & kMaskS);
    h2[10] = ((u5 << 7) & kMaskEm) | ((u5 << 9) & kMaskS);
    h2[11] = ( u5       & kMaskEm) | ((u5 << 2) & kMaskS);
    h2[12] = ((u6 << 7) & kMaskEm) | ((u6 << 9) & kMaskS);
    h2[13] = ( u6       & kMaskEm) | ((u6 << 2) & kMaskS);
    h2[14] = ((u0 >> 7) & 0x01800180u) | ((u1 >> 5) & 0x06000600u)
           | ((u2 >> 3) & 0x18001800u) | ((u6 << 1) & kMaskS);
    h2[15] = ((u3 >> 7) & 0x01800180u) | ((u4 >> 5) & 0x06000600u)
           | ((u5 >> 3) & 0x18001800u) | ( u6       & kMaskS);
}

// Bit-exact IEEE-754 RNE BF16 for low E3M3 scales sc in [0..5] (sc+36u = 16x fix vs P4 sc+32u!).
// Input `f` carries exact E3M3 * 2^-12 from half2 bit-placement.
static inline ushort p4_e3m3_scale_low_to_bf16_u16_exact(float f, uchar sc) {
    const float f_hi = f * as_type<float>(uint(sc + 36u) << 23); // 2^(sc - 127 + 24), always normal FP32
    const uint u = as_type<uint>(f_hi);
    const uint sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) return ushort(sign16);
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return ushort(sign16 | (uint(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp;
    if (shift >= 9) return ushort(sign16);
    const uint sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint q = sig8 >> uint(shift);
    const uint rem = sig8 & ((1u << uint(shift)) - 1u);
    const uint half_bit = 1u << uint(shift - 1);
    const uint inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(sign16 | (q + inc));
}

// Dedicated E3M3 edge factors (pre=4096.0f = 16x fix vs p4_ue8m0_edge_factors pre=256.0f!).
//   - sc == 0:        pre = 2048.0f, scale = 2^-126 (normal FP32, FTZ-immune)
//   - sc == 255:      pre = 1.0f,    scale = NAN
//   - sc in [243..254]: pre = 4096.0f, scale = 2^(sc-127) (0 +Inf@243, 0 sign-wrap@244..254!)
static inline void p4_e3m3_ue8m0_edge_factors(uchar sc, thread float& pre, thread float& scale) {
    if (sc == 0u) {
        pre = 2048.0f;
        scale = as_type<float>(1u << 23);
    } else if (sc == 255u) {
        pre = 1.0f;
        scale = NAN;
    } else {
        pre = 4096.0f;
        scale = as_type<float>(uint(sc) << 23);
    }
}

static inline void p4_e3m3_decode_h2_pair_edge(uint hp, uchar sc, thread bfloat& o0, thread bfloat& o1) {
    if (sc == 255u) {
        const bfloat qnan = as_type<bfloat>(ushort(0x7FC0u));
        o0 = qnan; o1 = qnan;
        return;
    }
    const float2 fv = float2(as_type<half2>(hp));
    if (sc < 6u) {
        o0 = as_type<bfloat>(p4_e3m3_scale_low_to_bf16_u16_exact(fv.x, sc));
        o1 = as_type<bfloat>(p4_e3m3_scale_low_to_bf16_u16_exact(fv.y, sc));
    } else if (sc <= 242u) {
        const float scale = as_type<float>(uint(sc + 12u) << 23);
        o0 = bfloat(fv.x * scale);
        o1 = bfloat(fv.y * scale);
    } else {
        float pre, scale;
        p4_e3m3_ue8m0_edge_factors(sc, pre, scale);
        const float2 v = (fv * pre) * scale;
        o0 = bfloat(v.x);
        o1 = bfloat(v.y);
    }
}

// Direct bfloat2 FMA helper for E3M3 fast path (0 value diffs for all sc in [4..250]).
static inline uint p4_e3m3_h2_to_bf2_fma(uint hp, uint sc_u) {
    const uint s_mask  = hp & 0x80008000u;
    const uint em_hi   = (hp & 0x1F801F80u) >> 3; // em << 4 in BF16 layout
    const uint e_bias  = (sc_u - 3u) << 7;
    const uint bf_norm = s_mask | (em_hi + (e_bias | (e_bias << 16)));
    const uint sb_exp  = (sc_u - 2u) << 7;
    const uint sb_u    = s_mask | sb_exp | (sb_exp << 16);
    const bfloat2 bn   = as_type<bfloat2>(bf_norm);
    const bfloat2 sub  = bn * bfloat2(bfloat(2.0f)) - as_type<bfloat2>(sb_u);
    const bool2 msk    = bool2((em_hi & 0x0380u) == 0u, (em_hi & 0x03800000u) == 0u);
    return as_type<uint>(select(as_type<ushort2>(bn), as_type<ushort2>(sub), msk));
}

// Decode 32 offline-permuted E3M3 codes (7 x uint32) into threadgroup bfloat[32] (4 x uint4 stores).
// Exact drop-in match for P0 dst_u4[0..3] layout! Zero kP4CheckWeightNan check (0x7F is finite -30.0!).
static inline void p4_e3m3_decode_32_to_tg(
    uint u0, uint u1, uint u2, uint u3, uint u4, uint u5, uint u6,
    uchar sc, uint unpack_mode, threadgroup bfloat* dst)
{
    uint h2[16];
    p4_e3m3_unpack_7xu32_to_h2(u0, u1, u2, u3, u4, u5, u6, h2);
    threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(dst);

    if (unpack_mode == 1u && __builtin_expect(sc >= 4u && sc <= 250u, 1)) {
        const uint sc_u = uint(sc);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint a02 = p4_e3m3_h2_to_bf2_fma(h2[4 * i + 0], sc_u);
            const uint a13 = p4_e3m3_h2_to_bf2_fma(h2[4 * i + 1], sc_u);
            const uint b02 = p4_e3m3_h2_to_bf2_fma(h2[4 * i + 2], sc_u);
            const uint b13 = p4_e3m3_h2_to_bf2_fma(h2[4 * i + 3], sc_u);
            const ushort2 ha02 = as_type<ushort2>(a02);
            const ushort2 ha13 = as_type<ushort2>(a13);
            const ushort2 hb02 = as_type<ushort2>(b02);
            const ushort2 hb13 = as_type<ushort2>(b13);
            dst_u4[i] = uint4(
                uint(ha02.x) | (uint(ha13.x) << 16),
                uint(ha02.y) | (uint(ha13.y) << 16),
                uint(hb02.x) | (uint(hb13.x) << 16),
                uint(hb02.y) | (uint(hb13.y) << 16));
        }
        return;
    }

    if (unpack_mode == 2u && __builtin_expect(sc >= 108u && sc <= 130u, 1)) {
        const int h_exp = int(sc) - 115 + 15;
        const ushort hs_u = (h_exp >= 1) ? ushort(uint(h_exp) << 10) : ushort(1u << uint(9 + h_exp));
        const half2 hs = as_type<half2>(uint(hs_u) | (uint(hs_u) << 16));
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const bfloat2 a02 = bfloat2(as_type<half2>(h2[4 * i + 0]) * hs);
            const bfloat2 a13 = bfloat2(as_type<half2>(h2[4 * i + 1]) * hs);
            const bfloat2 b02 = bfloat2(as_type<half2>(h2[4 * i + 2]) * hs);
            const bfloat2 b13 = bfloat2(as_type<half2>(h2[4 * i + 3]) * hs);
            dst_u4[i] = uint4(
                as_type<uint>(bfloat2(a02.x, a13.x)),
                as_type<uint>(bfloat2(a02.y, a13.y)),
                as_type<uint>(bfloat2(b02.x, b13.x)),
                as_type<uint>(bfloat2(b02.y, b13.y)));
        }
        return;
    }

    if (__builtin_expect(sc >= 6u && sc <= 242u, 1)) {
        const float scale = as_type<float>(uint(sc + 12u) << 23);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float2 a02 = float2(as_type<half2>(h2[4 * i + 0])) * scale;
            const float2 a13 = float2(as_type<half2>(h2[4 * i + 1])) * scale;
            const float2 b02 = float2(as_type<half2>(h2[4 * i + 2])) * scale;
            const float2 b13 = float2(as_type<half2>(h2[4 * i + 3])) * scale;
            dst_u4[i] = uint4(
                as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))),
                as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 4; ++i) {
            bfloat a0, a2, a1, a3, b0, b2, b1, b3;
            p4_e3m3_decode_h2_pair_edge(h2[4 * i + 0], sc, a0, a2);
            p4_e3m3_decode_h2_pair_edge(h2[4 * i + 1], sc, a1, a3);
            p4_e3m3_decode_h2_pair_edge(h2[4 * i + 2], sc, b0, b2);
            p4_e3m3_decode_h2_pair_edge(h2[4 * i + 3], sc, b1, b3);
            dst_u4[i] = uint4(
                as_type<uint>(bfloat2(a0, a1)),
                as_type<uint>(bfloat2(a2, a3)),
                as_type<uint>(bfloat2(b0, b1)),
                as_type<uint>(bfloat2(b2, b3)));
        }
    }
}

// Raw 32-weight E3M3 dot product (carries exact 2^-12 factor from half2 bit-placement).
static inline float p4_e3m3_dot_32_raw4(
    uint u0, uint u1, uint u2, uint u3, uint u4, uint u5, uint u6,
    uint4 x0, uint4 x1, uint4 x2, uint4 x3)
{
    uint h2[16];
    p4_e3m3_unpack_7xu32_to_h2(u0, u1, u2, u3, u4, u5, u6, h2);
    const float4 f0 = float4(as_type<bfloat4>(x0.xy));
    const float4 f1 = float4(as_type<bfloat4>(x0.zw));
    const float4 f2 = float4(as_type<bfloat4>(x1.xy));
    const float4 f3 = float4(as_type<bfloat4>(x1.zw));
    const float4 f4 = float4(as_type<bfloat4>(x2.xy));
    const float4 f5 = float4(as_type<bfloat4>(x2.zw));
    const float4 f6 = float4(as_type<bfloat4>(x3.xy));
    const float4 f7 = float4(as_type<bfloat4>(x3.zw));
    float d = 0.0f;
    {
        const float2 a02 = float2(as_type<half2>(h2[0]));  const float2 a13 = float2(as_type<half2>(h2[1]));
        const float2 b02 = float2(as_type<half2>(h2[2]));  const float2 b13 = float2(as_type<half2>(h2[3]));
        d = fma(a02.x, f0.x, fma(a13.x, f0.y, fma(a02.y, f0.z, fma(a13.y, f0.w, d))));
        d = fma(b02.x, f1.x, fma(b13.x, f1.y, fma(b02.y, f1.z, fma(b13.y, f1.w, d))));
    }
    {
        const float2 a02 = float2(as_type<half2>(h2[4]));  const float2 a13 = float2(as_type<half2>(h2[5]));
        const float2 b02 = float2(as_type<half2>(h2[6]));  const float2 b13 = float2(as_type<half2>(h2[7]));
        d = fma(a02.x, f2.x, fma(a13.x, f2.y, fma(a02.y, f2.z, fma(a13.y, f2.w, d))));
        d = fma(b02.x, f3.x, fma(b13.x, f3.y, fma(b02.y, f3.z, fma(b13.y, f3.w, d))));
    }
    {
        const float2 a02 = float2(as_type<half2>(h2[8]));  const float2 a13 = float2(as_type<half2>(h2[9]));
        const float2 b02 = float2(as_type<half2>(h2[10])); const float2 b13 = float2(as_type<half2>(h2[11]));
        d = fma(a02.x, f4.x, fma(a13.x, f4.y, fma(a02.y, f4.z, fma(a13.y, f4.w, d))));
        d = fma(b02.x, f5.x, fma(b13.x, f5.y, fma(b02.y, f5.z, fma(b13.y, f5.w, d))));
    }
    {
        const float2 a02 = float2(as_type<half2>(h2[12])); const float2 a13 = float2(as_type<half2>(h2[13]));
        const float2 b02 = float2(as_type<half2>(h2[14])); const float2 b13 = float2(as_type<half2>(h2[15]));
        d = fma(a02.x, f6.x, fma(a13.x, f6.y, fma(a02.y, f6.z, fma(a13.y, f6.w, d))));
        d = fma(b02.x, f7.x, fma(b13.x, f7.y, fma(b02.y, f7.z, fma(b13.y, f7.w, d))));
    }
    return d;
}

static inline float p4_e3m3_fma_ue8m0_safe(float d, uchar sc, float acc) {
    if (__builtin_expect(sc >= 6u && sc <= 242u, 1)) {
        return fma(d, as_type<float>(uint(sc + 12u) << 23), acc);
    }
    float pre, scale;
    p4_e3m3_ue8m0_edge_factors(sc, pre, scale);
    return fma(d * pre, scale, acc);
}

// Helper: load 7 x uint32 from Tile64 3-subarray (0 extra ptr regs: +0/+512/+768 u32!)
static inline void p4_e3m3_load_tile64_group(
    const device uint* tile_base, uint g_idx,
    thread uint& u0, thread uint& u1, thread uint& u2,
    thread uint& u3, thread uint& u4, thread uint& u5, thread uint& u6)
{
    const uint4 v0 = *reinterpret_cast<const device uint4*>(tile_base + g_idx * 4u);
    const uint2 v1 = *reinterpret_cast<const device uint2*>(tile_base + 512u + g_idx * 2u);
    const uint  v2 = tile_base[768u + g_idx];
    u0 = v0.x; u1 = v0.y; u2 = v0.z; u3 = v0.w;
    u4 = v1.x; u5 = v1.y;
    u6 = v2;
}

// Exhaustive 65,536 (code7, sc) GPU audit kernel for UP6-P2 (P-D1-2)!
// Tests ALL 3 unpack modes (f32, bf2_fma, h2_hmul) across ALL sc in [0..255] incl. 0x7F (-30.0) & sc==255 (qNaN)!
kernel void k_p4_e3m3_audit_all_pairs(
    device ushort* out_bf16 [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 65536u) return;
    const uchar code7 = uchar(gid & 0x7Fu);
    const uchar sc    = uchar((gid >> 8) & 0xFFu);
    const uint hp = ((uint(code7) & 0x40u) << 9) | ((uint(code7) & 0x3Fu) << 7);

    if (kP4E3m3UnpackMode == 1u && sc >= 4u && sc <= 250u) {
        const uint p = p4_e3m3_h2_to_bf2_fma(hp, uint(sc));
        out_bf16[gid] = ushort(p & 0xFFFFu);
        return;
    }
    if (kP4E3m3UnpackMode == 2u && sc >= 108u && sc <= 130u) {
        const int h_exp = int(sc) - 115 + 15;
        const ushort hs_u = (h_exp >= 1) ? ushort(uint(h_exp) << 10) : ushort(1u << uint(9 + h_exp));
        const half2 hs = as_type<half2>(uint(hs_u) | (uint(hs_u) << 16));
        const bfloat2 outv = bfloat2(as_type<half2>(hp) * hs);
        out_bf16[gid] = as_type<ushort>(outv.x);
        return;
    }
    bfloat o0, o1;
    p4_e3m3_decode_h2_pair_edge(hp, sc, o0, o1);
    out_bf16[gid] = as_type<ushort>(o0);
}

// ============================================================================
// 8A. TILE64 3-SUBARRAY E3M3 NAX KERNELS (16 KiB TGMem, 28.0 sectors/SG/BK64)
// ============================================================================

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_tile64_run_dense_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    const bool use_second = (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const bool is_e3m3 = use_second ? ((kP4E3m3DualMask & 2u) != 0u) : ((kP4E3m3DualMask & 1u) != 0u);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(use_second ? P.b2_ptr : P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(use_second ? P.bs2d_2_ptr : P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const int K64   = int(P.K >> 6);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint g_idx   = r_loc * 2u + h_k;
    const uint n_glob  = n_loc_base + r_loc;
    const uint nb_glob = n_glob >> 5;
    const uint nt64    = n_loc_base >> 6;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
        if (is_e3m3) {
            const device uint* tb = B_dev + size_t(nt64 * uint(K64) + uint(k >> 6)) * 896u;
            uint u0, u1, u2, u3, u4, u5, u6;
            p4_e3m3_load_tile64_group(tb, g_idx, u0, u1, u2, u3, u4, u5, u6);
            p4_e3m3_decode_32_to_tg(u0, u1, u2, u3, u4, u5, u6, sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
        } else {
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        }
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else                    cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool split_out = (P.c2_ptr != 0ull);
        device bfloat* C_out = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
        const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
        const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);
        const uint r_sub = lane >> 4;
        const uint c4    = (lane & 15u) * 4u;
        for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
            const uint r = r_base + r_sub;
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
            *reinterpret_cast<device uint2*>(C_out + size_t(m0 + r) * c_stride + c_col0 + c4) =
                uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
        }
    }
}

#define P4_DEF_E3M3_TILE64_DENSE(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e3m3_tile64_run_dense_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm64_sk1,    64, false, false)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm64_skn,    64, true,  false)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm32_sk1,    32, false, false)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm32_skn,    32, true,  false)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_TILE64_DENSE(k_p4_e3m3_t64_dense_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_tile64_run_wqb_rope_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K32 = int(P.K >> 5);
    const int K64 = int(P.K >> 6);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint g_idx   = r_loc * 2u + h_k;
    const uint nb_glob = (n0 + r_loc) >> 5;
    const uint nt64    = n0 >> 6;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
        const device uint* tb = B_dev + size_t(nt64 * uint(K64) + uint(k >> 6)) * 896u;
        uint u0, u1, u2, u3, u4, u5, u6;
        p4_e3m3_load_tile64_group(tb, g_idx, u0, u1, u2, u3, u4, u5, u6);
        p4_e3m3_decode_32_to_tg(u0, u1, u2, u3, u4, u5, u6, sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else                    cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
        const bool do_rope = (((n0 >> 6) & 7u) == 7u);
        if (!do_rope) {
            const uint r_sub = lane >> 4;
            const uint c4    = (lane & 15u) * 4u;
            for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
                const uint r = r_base + r_sub;
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
                *reinterpret_cast<device uint2*>(Q + size_t(m) * size_t(P.N) + n0 + c4) =
                    uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
            }
        } else {
            #pragma clang fp contract(off)
            for (uint r = sg_id; r < uint(BM); r += 4u) {
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                device bfloat* qrow = Q + size_t(m) * size_t(P.N) + n0;
                const float a = float(bfloat(tg_pool[r * 64u + 2u * lane]));
                const float b = float(bfloat(tg_pool[r * 64u + 2u * lane + 1u]));
                const uint pos = p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                qrow[2u * lane]      = bfloat((a * c) - (b * s));
                qrow[2u * lane + 1u] = bfloat((a * s) + (b * c));
            }
        }
    }
}

#define P4_DEF_E3M3_TILE64_WQB(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e3m3_tile64_run_wqb_rope_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm64_sk1,    64, false, false)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm64_skn,    64, true,  false)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm32_sk1,    32, false, false)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm32_skn,    32, true,  false)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_TILE64_WQB(k_p4_e3m3_t64_wqb_rope_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_tile64_run_woa_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_buf)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_buf);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint grp = tgid3.x >> 4;
    const uint2 loc_swz = p4_swizzle_tgid(uint2(tgid3.x & 15u, tgid3.y), uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), 8u);
    const uint n0  = (grp * 16u + loc_swz.x) * 64u;
    const uint m0  = loc_swz.y * uint(BM);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* X_dev = reinterpret_cast<device bfloat*>(P.a_ptr) + size_t(grp) * 4096u;
    const device uint*  W_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X_dev, dextents<int, 2>(4096, int(P.M)), array<int, 2>{1, 32768});
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint g_idx   = r_loc * 2u + h_k;
    const uint nb_glob = (n0 + r_loc) >> 5;
    const uint nt64    = n0 >> 6;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = S_dev[size_t(nb_glob) * 128u + size_t(k >> 5) + size_t(h_k)];
        const device uint* tb = W_dev + size_t(nt64 * 64u + uint(k >> 6)) * 896u;
        uint u0, u1, u2, u3, u4, u5, u6;
        p4_e3m3_load_tile64_group(tb, g_idx, u0, u1, u2, u3, u4, u5, u6);
        p4_e3m3_decode_32_to_tg(u0, u1, u2, u3, u4, u5, u6, sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else                    cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_buf, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float v0 = float(bfloat(tg_buf[r * 64u + lane]));
            const int e0 = p4_act_scale_exp(max(simd_max(abs(v0)), 1e-4f));
            Yq[size_t(m0 + r) * 8192u + n0 + lane] = p4_act_quant_bf16_exp(v0, e0);
            const float v1 = float(bfloat(tg_buf[r * 64u + 32u + lane]));
            const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
            Yq[size_t(m0 + r) * 8192u + n0 + 32u + lane] = p4_act_quant_bf16_exp(v1, e1);
        }
    }
}

#define P4_DEF_E3M3_TILE64_WOA(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_buf[4096]; \
    p4_e3m3_tile64_run_woa_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, tid, sg, lane, tg_buf); \
}

P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm64_sk1,    64, false, false)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm64_skn,    64, true,  false)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm32_sk1,    32, false, false)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm32_skn,    32, true,  false)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_TILE64_WOA(k_p4_e3m3_t64_woa_bm32_skn_gm, 32, true,  true)

// Shared W13 interleaved [0..31]=W1, [32..63]=W3 (supports mixed W1/W3 eligibility via kP4E3m3DualMask!)
template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_tile64_run_shared_w13_swiglu_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n32_tile = tgid.x;
    const uint n0 = n32_tile * 32u;
    if (GUARD_M && (m0 >= P.M || n0 >= P.N1)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  W1_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S1_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);
    const device uint*  W3_dev = reinterpret_cast<const device uint*>(P.b2_ptr);
    const device uchar* S3_dev = reinterpret_cast<const device uchar*>(P.bs2d_2_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const int K64   = int(P.K >> 6);
    const uint r_loc  = tid >> 1;
    const uint h_k    = tid & 1u;
    const bool is_w3  = (r_loc >= 32u);
    const uint n_glob = n0 + (r_loc & 31u);
    const bool row_e3m3 = is_w3 ? ((kP4E3m3DualMask & 2u) != 0u) : ((kP4E3m3DualMask & 1u) != 0u);
    const uint nt64   = n_glob >> 6;
    const uint g_idx  = (n_glob & 63u) * 2u + h_k;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = (is_w3 ? S3_dev : S1_dev)[size_t(n32_tile) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
        const device uint* W_use = is_w3 ? W3_dev : W1_dev;
        if (row_e3m3) {
            const device uint* tb = W_use + size_t(nt64 * uint(K64) + uint(k >> 6)) * 896u;
            uint u0, u1, u2, u3, u4, u5, u6;
            p4_e3m3_load_tile64_group(tb, g_idx, u0, u1, u2, u3, u4, u5, u6);
            p4_e3m3_decode_32_to_tg(u0, u1, u2, u3, u4, u5, u6, sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
        } else {
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                W_use + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        }
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        const uint p_cols = P.N1 * 2u;
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(p_cols);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(p_cols), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n32_tile * 64u), int(m0)));
        else                    cT.store(tP.slice(int(n32_tile * 64u), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);
        const float lim = P.swiglu_limit;
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float g = min(float(bfloat(tg_pool[r * 64u + lane])), lim);
            const float u = clamp(float(bfloat(tg_pool[r * 64u + 32u + lane])), -lim, lim);
            const float h = float(bfloat((g / (1.0f + metal::precise::exp(-g))) * u));
            const float s = p4_act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq[size_t(m0 + r) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16(h, s);
        }
    }
}

#define P4_DEF_E3M3_TILE64_SWIGLU(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e3m3_tile64_run_shared_w13_swiglu_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm64_sk1,    64, false, false)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm64_skn,    64, true,  false)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm32_sk1,    32, false, false)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm32_skn,    32, true,  false)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_TILE64_SWIGLU(k_p4_e3m3_t64_swiglu_bm32_skn_gm, 32, true,  true)

// K-split escape-free B=1 Tile64 tile-GEMV (4 SGs = 128 thr per 64-row tile, 0 escapes!).
// Uses grid.x = N/64, grid.y = K_split (or 1 for single-shot); writes direct BF16 when grid.y == 1,
// else FP32 partials [K_split, N] for k_p4_e3m3_t64_gemv_b1_reduce.
kernel void k_p4_e3m3_t64_gemv_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    device float* part_out [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid.x * 64u;
    if (n0 >= P.N) return;
    const bool use_second = (P.w2_ptr != 0ull) && (n0 >= P.N1);
    const bool is_e3m3 = use_second ? ((kP4E3m3DualMask & 2u) != 0u) : ((kP4E3m3DualMask & 1u) != 0u);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;
    const uint nt64 = n_loc_base >> 6;
    const uint K64 = P.K >> 6;
    const uint ks = tgid.y;
    const uint n_ks = max(grid.y, 1u);
    const uint kt_per_ks = (K64 + n_ks - 1u) / n_ks;
    const uint kt0 = ks * kt_per_ks;
    const uint kt1 = min(K64, kt0 + kt_per_ks);

    const device uint4* X4 = reinterpret_cast<const device uint4*>(P.x_ptr);
    const device uint*  W  = reinterpret_cast<const device uint*>(use_second ? P.w2_ptr : P.w_ptr);
    const device uchar* S  = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr);

    // 128 threads -> r_loc = tid >> 1 (0..63), h_k = tid & 1u (0..1): 100% coalesced 3-subarray reads!
    const uint r_loc = tid >> 1;
    const uint h_k   = tid & 1u;
    const uint g_idx = r_loc * 2u + h_k;
    const uint n_glob = n_loc_base + r_loc;
    const uint nb_glob = n_glob >> 5;
    float acc = 0.0f;

    for (uint kt = kt0; kt < kt1; ++kt) {
        const uint ku = (kt * 64u + h_k * 32u) >> 3;
        const uint4 x0 = X4[ku], x1 = X4[ku + 1u], x2 = X4[ku + 2u], x3 = X4[ku + 3u];
        const uchar sc = S[size_t(nb_glob) * size_t(P.K32) + size_t(kt * 2u + h_k)];
        if (is_e3m3) {
            const device uint* tb = W + size_t(nt64 * K64 + kt) * 896u;
            uint u0, u1, u2, u3, u4, u5, u6;
            p4_e3m3_load_tile64_group(tb, g_idx, u0, u1, u2, u3, u4, u5, u6);
            const float d = p4_e3m3_dot_32_raw4(u0, u1, u2, u3, u4, u5, u6, x0, x1, x2, x3);
            acc = p4_e3m3_fma_ue8m0_safe(d, sc, acc);
        } else {
            const device uint4* wp = reinterpret_cast<const device uint4*>(
                W + size_t(n_glob) * size_t(P.K >> 2) + size_t(kt * 16u + h_k * 8u));
            const uint4 wa = wp[0], wb = wp[1];
            const float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy)))
                          + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                          + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy)))
                          + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                          + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy)))
                          + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                          + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy)))
                          + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sc, acc);
        }
    }
    (void)sg; (void)lane;
    // Register reduction across the 2 lanes (h_k=0,1) sharing each row (0 B TGMem, 0 barriers!)
    acc += simd_shuffle_xor(acc, 1u);
    if (h_k == 0u && n0 + r_loc < P.N) {
        if (n_ks > 1u) {
            part_out[size_t(ks) * size_t(P.N) + n0 + r_loc] = acc;
        } else if (use_second && P.y2_ptr != 0ull) {
            reinterpret_cast<device bfloat*>(P.y2_ptr)[n_loc_base + r_loc] = bfloat(acc);
        } else {
            reinterpret_cast<device bfloat*>(P.y_ptr)[n0 + r_loc] = bfloat(acc);
        }
    }
}

kernel void k_p4_e3m3_t64_gemv_b1_reduce(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    const device float* part_in [[buffer(1)]],
    uint2 tgid2 [[threadgroup_position_in_grid]],
    uint2 grid2 [[threadgroups_per_grid]],
    uint  l_tid [[thread_index_in_threadgroup]])
{
    if (tgid2.y != 0u) return;
    const uint tid = tgid2.x * 256u + l_tid;
    if (tid >= P.N) return;
    const uint n_ks = grid2.y;
    float sum = 0.0f;
    for (uint s = 0u; s < n_ks; ++s) {
        sum += part_in[size_t(s) * size_t(P.N) + tid];
    }
    if (P.w2_ptr != 0ull && P.y2_ptr != 0ull && tid >= P.N1) {
        reinterpret_cast<device bfloat*>(P.y2_ptr)[tid - P.N1] = bfloat(sum);
    } else {
        reinterpret_cast<device bfloat*>(P.y_ptr)[tid] = bfloat(sum);
    }
}

// ============================================================================
// 8B. RM COOP-TG BK_stage=256 E3M3 NAX KERNELS (30 KiB TGMem, 28.0 sectors/SG)
//     K % 256 == 0 on ALL 10 dense MXFP8 shapes! Zero modulo in K-loop!
//     Note: Dispatcher enforces K_chunk % 256 == 0 when SPLIT_K is active.
// ============================================================================

__attribute__((unused)) static inline void p4_e3m3_coop_load_rm_bk256_64rows(
    const device uint* B_dev, uint n_loc_base, int k_abs, uint K_u32,
    uint tid, threadgroup uint* raw_stage)
{
    // 64 rows x 56 u32 (224 B = 14 x uint4) = 896 uint4 / 128 thr = 7 coalesced passes!
    // Precondition: k_abs % 256 == 0 so ((k_abs >> 5) * 7) / 4 == (k_abs >> 8) * 14 exact!
    const uint k_u4_off = uint(k_abs >> 8) * 14u;
    const uint stride_u4 = K_u32 >> 2;
    threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(raw_stage);
    const device uint4* src4_base = reinterpret_cast<const device uint4*>(B_dev);
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 7u; ++pass) {
        const uint idx = pass * 128u + tid;
        const uint r   = idx / 14u;
        const uint c4  = idx - r * 14u;
        dst4[idx] = src4_base[size_t(n_loc_base + r) * size_t(stride_u4) + k_u4_off + c4];
    }
}

__attribute__((unused)) static inline void p4_e3m3_coop_load_rm_bk256_32rows(
    const device uint* B_dev, uint n_loc_base, int k_abs, uint K_u32,
    uint tid, threadgroup uint* raw_stage)
{
    // 32 rows x 56 u32 (14 x uint4) = 448 uint4 -> 4 passes of 128 thr (guarded)
    const uint k_u4_off = uint(k_abs >> 8) * 14u;
    const uint stride_u4 = K_u32 >> 2;
    threadgroup uint4* dst4 = reinterpret_cast<threadgroup uint4*>(raw_stage);
    const device uint4* src4_base = reinterpret_cast<const device uint4*>(B_dev);
    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint idx = pass * 128u + tid;
        if (idx < 448u) {
            const uint r  = idx / 14u;
            const uint c4 = idx - r * 14u;
            dst4[idx] = src4_base[size_t(n_loc_base + r) * size_t(stride_u4) + k_u4_off + c4];
        }
    }
}

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_rm_bk256_run_dense_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool,
    threadgroup uint* raw_stage)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    const bool use_second = (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const bool is_e3m3 = use_second ? ((kP4E3m3DualMask & 2u) != 0u) : ((kP4E3m3DualMask & 1u) != 0u);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(use_second ? P.b2_ptr : P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(use_second ? P.bs2d_2_ptr : P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint K32 = P.K >> 5;
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n_loc_base + r_loc;
    const uint nb_glob = n_glob >> 5;

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };

    if (is_e3m3) {
        const uint K_u32_e3 = K32 * 7u;
        auto decode_sub = [&](int k_abs, uint sub, threadgroup bfloat* Wdst) {
            (void)raw_stage;
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k_abs >> 5) + size_t(h_k)];
            const device uint* sp = B_dev + size_t(n_glob) * size_t(K_u32_e3) + size_t(k_abs >> 8) * 56u + sub * 14u + h_k * 7u;
            p4_e3m3_decode_32_to_tg(sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[6],
                                    sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
        };
        for (int kb = k0; kb < k1; kb += 256) {
            decode_sub(kb, 0u, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(kb, tB0);
            decode_sub(kb + 64, 1u, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(kb + 64, tB1);
            decode_sub(kb + 128, 2u, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(kb + 128, tB0);
            decode_sub(kb + 192, 3u, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(kb + 192, tB1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint K_u32 = P.K >> 2;
        auto load_raw = [&](int k, threadgroup bfloat* Wdst) {
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        };
        load_raw(k0, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int k = k0;
        for (; k + 2 * BK < k1; k += 2 * BK) {
            run_step(k, tB0);
            load_raw(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
            load_raw(k + 2 * BK, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (k + BK < k1) {
            run_step(k, tB0);
            load_raw(k + BK, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            run_step(k + BK, tB1);
        } else if (k < k1) {
            run_step(k, tB0);
        }
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else                    cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool split_out = (P.c2_ptr != 0ull);
        device bfloat* C_out = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
        const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
        const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);
        const uint r_sub = lane >> 4;
        const uint c4    = (lane & 15u) * 4u;
        for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
            const uint r = r_base + r_sub;
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
            *reinterpret_cast<device uint2*>(C_out + size_t(m0 + r) * c_stride + c_col0 + c4) =
                uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
        }
    }
}

#define P4_DEF_E3M3_RMBK256_DENSE(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e3m3_rm_bk256_run_dense_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool, nullptr); \
}

P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm64_sk1,    64, false, false)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm64_skn,    64, true,  false)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm32_sk1,    32, false, false)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm32_skn,    32, true,  false)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_RMBK256_DENSE(k_p4_e3m3_rm_dense_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_rm_bk256_run_wqb_rope_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool,
    threadgroup uint* raw_stage)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint K32 = P.K >> 5;
    const uint K_u32_e3 = K32 * 7u;
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint nb_glob = (n0 + r_loc) >> 5;

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    auto decode_sub = [&](int k_abs, uint sub, threadgroup bfloat* Wdst) {
        (void)raw_stage;
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k_abs >> 5) + size_t(h_k)];
        const device uint* sp = B_dev + size_t(n0 + r_loc) * size_t(K_u32_e3) + size_t(k_abs >> 8) * 56u + sub * 14u + h_k * 7u;
        p4_e3m3_decode_32_to_tg(sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[6],
                                sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
    };

    for (int kb = k0; kb < k1; kb += 256) {
        decode_sub(kb, 0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb, tB0);
        decode_sub(kb + 64, 1u, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 64, tB1);
        decode_sub(kb + 128, 2u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 128, tB0);
        decode_sub(kb + 192, 3u, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 192, tB1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else                    cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
        const bool do_rope = (((n0 >> 6) & 7u) == 7u);
        if (!do_rope) {
            const uint r_sub = lane >> 4;
            const uint c4    = (lane & 15u) * 4u;
            for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
                const uint r = r_base + r_sub;
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
                *reinterpret_cast<device uint2*>(Q + size_t(m) * size_t(P.N) + n0 + c4) =
                    uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
            }
        } else {
            #pragma clang fp contract(off)
            for (uint r = sg_id; r < uint(BM); r += 4u) {
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                device bfloat* qrow = Q + size_t(m) * size_t(P.N) + n0;
                const float a = float(bfloat(tg_pool[r * 64u + 2u * lane]));
                const float b = float(bfloat(tg_pool[r * 64u + 2u * lane + 1u]));
                const uint pos = p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                qrow[2u * lane]      = bfloat((a * c) - (b * s));
                qrow[2u * lane + 1u] = bfloat((a * s) + (b * c));
            }
        }
    }
}

#define P4_DEF_E3M3_RMBK256_WQB(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e3m3_rm_bk256_run_wqb_rope_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool, nullptr); \
}

P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm64_sk1,    64, false, false)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm64_skn,    64, true,  false)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm32_sk1,    32, false, false)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm32_skn,    32, true,  false)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_RMBK256_WQB(k_p4_e3m3_rm_wqb_rope_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_rm_bk256_run_woa_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_buf,
    threadgroup uint* raw_stage)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_buf);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint grp = tgid3.x >> 4;
    const uint2 loc_swz = p4_swizzle_tgid(uint2(tgid3.x & 15u, tgid3.y), uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), 8u);
    const uint n0  = (grp * 16u + loc_swz.x) * 64u;
    const uint m0  = loc_swz.y * uint(BM);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* X_dev = reinterpret_cast<device bfloat*>(P.a_ptr) + size_t(grp) * 4096u;
    const device uint*  W_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X_dev, dextents<int, 2>(4096, int(P.M)), array<int, 2>{1, 32768});
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint K_u32_e3 = 128u * 7u;
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint nb_glob = (n0 + r_loc) >> 5;

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    auto decode_sub = [&](int k_abs, uint sub, threadgroup bfloat* Wdst) {
        (void)raw_stage;
        const uchar sc = S_dev[size_t(nb_glob) * 128u + size_t(k_abs >> 5) + size_t(h_k)];
        const device uint* sp = W_dev + size_t(n0 + r_loc) * size_t(K_u32_e3) + size_t(k_abs >> 8) * 56u + sub * 14u + h_k * 7u;
        p4_e3m3_decode_32_to_tg(sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[6],
                                sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
    };

    for (int kb = k0; kb < k1; kb += 256) {
        decode_sub(kb, 0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb, tB0);
        decode_sub(kb + 64, 1u, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 64, tB1);
        decode_sub(kb + 128, 2u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 128, tB0);
        decode_sub(kb + 192, 3u, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 192, tB1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else                    cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_buf, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float v0 = float(bfloat(tg_buf[r * 64u + lane]));
            const int e0 = p4_act_scale_exp(max(simd_max(abs(v0)), 1e-4f));
            Yq[size_t(m0 + r) * 8192u + n0 + lane] = p4_act_quant_bf16_exp(v0, e0);
            const float v1 = float(bfloat(tg_buf[r * 64u + 32u + lane]));
            const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
            Yq[size_t(m0 + r) * 8192u + n0 + 32u + lane] = p4_act_quant_bf16_exp(v1, e1);
        }
    }
}

#define P4_DEF_E3M3_RMBK256_WOA(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_buf[4096]; \
    p4_e3m3_rm_bk256_run_woa_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, tid, sg, lane, tg_buf, nullptr); \
}

P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm64_sk1,    64, false, false)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm64_skn,    64, true,  false)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm32_sk1,    32, false, false)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm32_skn,    32, true,  false)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_RMBK256_WOA(k_p4_e3m3_rm_woa_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e3m3_rm_bk256_run_shared_w13_swiglu_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool,
    threadgroup uint* raw_stage)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n32_tile = tgid.x;
    const uint n0 = n32_tile * 32u;
    if (GUARD_M && (m0 >= P.M || n0 >= P.N1)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  W1_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S1_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);
    const device uint*  W3_dev = reinterpret_cast<const device uint*>(P.b2_ptr);
    const device uchar* S3_dev = reinterpret_cast<const device uchar*>(P.bs2d_2_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint K_u32 = P.K >> 2;
    const uint K32   = P.K >> 5;
    const uint K_u32_e3 = K32 * 7u;
    const uint r_loc  = tid >> 1;
    const uint h_k    = tid & 1u;
    const bool is_w3  = (r_loc >= 32u);
    const uint n_glob = n0 + (r_loc & 31u);
    const bool row_e3m3 = is_w3 ? ((kP4E3m3DualMask & 2u) != 0u) : ((kP4E3m3DualMask & 1u) != 0u);

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    auto decode_sub = [&](int k_abs, uint sub, threadgroup bfloat* Wdst) {
        (void)raw_stage;
        const uchar sc = (is_w3 ? S3_dev : S1_dev)[size_t(n32_tile) * size_t(K32) + size_t(k_abs >> 5) + size_t(h_k)];
        if (row_e3m3) {
            const uint n_loc_row = is_w3 ? (n0 + (r_loc - 32u)) : n_glob;
            const device uint* sp = (is_w3 ? W3_dev : W1_dev) + size_t(n_loc_row) * size_t(K_u32_e3) + size_t(k_abs >> 8) * 56u + sub * 14u + h_k * 7u;
            p4_e3m3_decode_32_to_tg(sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], sp[6],
                                    sc, kP4E3m3UnpackMode, Wdst + r_loc * 64u + h_k * 32u);
        } else {
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                (is_w3 ? W3_dev : W1_dev) + size_t(n_glob) * size_t(K_u32) + size_t(k_abs >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        }
    };

    for (int kb = k0; kb < k1; kb += 256) {
        decode_sub(kb, 0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb, tB0);
        decode_sub(kb + 64, 1u, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 64, tB1);
        decode_sub(kb + 128, 2u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 128, tB0);
        decode_sub(kb + 192, 3u, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(kb + 192, tB1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (SPLIT_K) {
        const uint p_cols = P.N1 * 2u;
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(p_cols);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(p_cols), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n32_tile * 64u), int(m0)));
        else                    cT.store(tP.slice(int(n32_tile * 64u), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);
        const float lim = P.swiglu_limit;
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float g = min(float(bfloat(tg_pool[r * 64u + lane])), lim);
            const float u = clamp(float(bfloat(tg_pool[r * 64u + 32u + lane])), -lim, lim);
            const float h = float(bfloat((g / (1.0f + metal::precise::exp(-g))) * u));
            const float s = p4_act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq[size_t(m0 + r) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16(h, s);
        }
    }
}

#define P4_DEF_E3M3_RMBK256_SWIGLU(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e3m3_rm_bk256_run_shared_w13_swiglu_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool, nullptr); \
}

P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm64_sk1,    64, false, false)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm64_skn,    64, true,  false)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm32_sk1,    32, false, false)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm32_skn,    32, true,  false)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm64_sk1_gm, 64, false, true)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm64_skn_gm, 64, true,  true)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm32_sk1_gm, 32, false, true)
P4_DEF_E3M3_RMBK256_SWIGLU(k_p4_e3m3_rm_swiglu_bm32_skn_gm, 32, true,  true)

// ============================================================================
// 8C. RM B=1..16 E3M3 7xuint32 GEMV SUITE (0 extra ptr regs, exact edge guard!)
// ============================================================================

static inline float p4_e3m3_rm_row_dot_b(
    const device uint* wr_e3, const device uint4* wr_fp8, const device uchar* sb,
    const device uint4* X4, uint K32, uint K_u4, bool is_e3m3,
    uint lane_start, uint lane_stride)
{
    float acc = 0.0f;
    for (uint kg = lane_start; kg < K32; kg += lane_stride) {
        const uint ku = kg * 4u;
        const uint4 x0 = X4[ku], x1 = X4[ku + 1u], x2 = X4[ku + 2u], x3 = X4[ku + 3u];
        const uchar sc = sb[kg];
        if (is_e3m3) {
            const device uint* p = wr_e3 + size_t(kg) * 7u;
            const float d = p4_e3m3_dot_32_raw4(p[0], p[1], p[2], p[3], p[4], p[5], p[6], x0, x1, x2, x3);
            acc = p4_e3m3_fma_ue8m0_safe(d, sc, acc);
        } else {
            const uint4 wa = wr_fp8[kg * 2u], wb = wr_fp8[kg * 2u + 1u];
            const float d = p4_dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy)))
                          + p4_dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                          + p4_dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy)))
                          + p4_dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                          + p4_dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy)))
                          + p4_dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                          + p4_dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy)))
                          + p4_dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
            acc = p4_fma_ue8m0_safe(d, sc, acc);
        }
    }
    (void)K_u4;
    return acc;
}

kernel void k_p4_e3m3_rm_gemv_n4_4sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row   = tgid * 4u + r4;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const bool is_e3m3 = use_second ? ((kP4E3m3DualMask & 2u) != 0u) : ((kP4E3m3DualMask & 1u) != 0u);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint nt32    = loc_row >> 5;
    const device uint* W_base = reinterpret_cast<const device uint*>(use_second ? P.w2_ptr : P.w_ptr);
    const device uchar* S_base = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr);
    const device uint* wr_e3 = W_base + size_t(loc_row) * size_t(P.K32) * 7u;
    const device uint4* wr_f = reinterpret_cast<const device uint4*>(W_base) + size_t(loc_row) * size_t(P.K_u4);
    const device uchar* sb = S_base + size_t(nt32) * size_t(P.K32);
    const device uint4* X_all = reinterpret_cast<const device uint4*>(P.x_ptr);

    threadgroup float red[4][4];
    for (uint b = 0u; b < P.B; ++b) {
        float acc = 0.0f;
        if (valid_row) {
            acc = p4_e3m3_rm_row_dot_b(wr_e3, wr_f, sb, X_all + size_t(b) * size_t(P.K_u4 * 2u),
                                       P.K32, P.K_u4, is_e3m3, sg_id * 8u + k_sub, 32u);
        }
        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u);
        if (k_sub == 0u) red[sg_id][r4] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_row && sg_id == 0u && k_sub == 0u) {
            const float sum = red[0][r4] + red[1][r4] + red[2][r4] + red[3][r4];
            if (use_second && P.y2_ptr != 0ull) {
                reinterpret_cast<device bfloat*>(P.y2_ptr)[size_t(b) * size_t(P.N - P.N1) + loc_row] = bfloat(sum);
            } else {
                const uint y_stride = (P.y2_ptr != 0ull) ? P.N1 : P.N;
                reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(b) * size_t(y_stride) + row] = bfloat(sum);
            }
        }
        if (b + 1u < P.B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_p4_e3m3_rm_gemv_wqb_rope_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid * 4u;
    const uint r4 = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row = n0 + r4;
    const bool valid_row = (row < P.N);
    const uint nt32 = row >> 5;
    const device uint* W_base = reinterpret_cast<const device uint*>(P.w_ptr);
    const device uchar* S_base = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const device uint* wr_e3 = W_base + size_t(row) * size_t(P.K32) * 7u;
    const device uchar* sb = S_base + size_t(nt32) * size_t(P.K32);
    const device uint4* X_all = reinterpret_cast<const device uint4*>(P.x_ptr);
    const bool do_rope = (((n0 >> 6) & 7u) == 7u);

    threadgroup float red[4][4];
    for (uint b = 0u; b < P.B; ++b) {
        float acc = 0.0f;
        if (valid_row) {
            acc = p4_e3m3_rm_row_dot_b(wr_e3, nullptr, sb, X_all + size_t(b) * size_t(P.K_u4 * 2u),
                                       P.K32, P.K_u4, true, sg_id * 8u + k_sub, 32u);
        }
        acc += simd_shuffle_xor(acc, 1u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 4u);
        if (k_sub == 0u) red[sg_id][r4] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            if (!do_rope) {
                if (k_sub == 0u && valid_row) {
                    const float sum = red[0][r4] + red[1][r4] + red[2][r4] + red[3][r4];
                    reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(b) * size_t(P.N) + row] = bfloat(sum);
                }
            } else if (lane < 2u) {
                #pragma clang fp contract(off)
                const uint pair = lane; // 2 pairs in 4 consecutive rows
                const uint col_lo = (n0 & 63u) + 2u * pair;
                const uint p_idx = col_lo >> 1;
                const float a = float(bfloat(red[0][2u * pair] + red[1][2u * pair] + red[2][2u * pair] + red[3][2u * pair]));
                const float bv = float(bfloat(red[0][2u * pair + 1u] + red[1][2u * pair + 1u] + red[2][2u * pair + 1u] + red[3][2u * pair + 1u]));
                const uint pos = p4_resolve_rope_pos(b, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, b, p_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                device bfloat* qout = reinterpret_cast<device bfloat*>(P.y_ptr) + size_t(b) * size_t(P.N) + n0;
                qout[2u * pair]      = bfloat((a * c) - (bv * s));
                qout[2u * pair + 1u] = bfloat((a * s) + (bv * c));
            }
        }
        if (b + 1u < P.B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_p4_e3m3_rm_gemv_woa_aq_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0  = tgid * 32u;
    const uint grp = n0 >> 10;
    const uint row = n0 + sg_id * 4u;
    const device uint* W_base = reinterpret_cast<const device uint*>(P.w_ptr);
    const device uchar* S_base = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const device uint4* X_all = reinterpret_cast<const device uint4*>(P.x_ptr);

    threadgroup float y_buf[32];
    for (uint b = 0u; b < P.B; ++b) {
        const device uint4* X_grp = X_all + size_t(b) * 4096u + size_t(grp) * 512u;
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = row + j;
            const device uint* wr = W_base + size_t(r) * 128u * 7u;
            const device uchar* sb = S_base + size_t(r >> 5) * 128u;
            float acc = p4_e3m3_rm_row_dot_b(wr, nullptr, sb, X_grp, 128u, 512u, true, lane, 32u);
            acc = simd_sum(acc);
            if (lane == 0u) y_buf[sg_id * 4u + j] = float(bfloat(acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float v = y_buf[lane];
            const int e = p4_act_scale_exp(max(simd_max(abs(v)), 1e-4f));
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(b) * 8192u + n0 + lane] = p4_act_quant_bf16_exp(v, e);
        }
        if (b + 1u < P.B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_p4_e3m3_rm_gemv_shared_w13_swiglu(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid * 32u;
    const uint row = n0 + sg_id * 4u;
    const bool w1_e3 = ((kP4E3m3DualMask & 1u) != 0u);
    const bool w3_e3 = ((kP4E3m3DualMask & 2u) != 0u);
    const device uint*  W1_b = reinterpret_cast<const device uint*>(P.w_ptr);
    const device uchar* S1_b = reinterpret_cast<const device uchar*>(P.s2d_ptr);
    const device uint*  W3_b = reinterpret_cast<const device uint*>(P.w2_ptr);
    const device uchar* S3_b = reinterpret_cast<const device uchar*>(P.s2d_2_ptr);
    const device uint4* X_all = reinterpret_cast<const device uint4*>(P.x_ptr);
    const float lim = P.swiglu_limit;

    threadgroup float h_buf[32];
    for (uint b = 0u; b < P.B; ++b) {
        const device uint4* X_b = X_all + size_t(b) * size_t(P.K_u4 * 2u);
        for (uint j = 0u; j < 4u; ++j) {
            const uint r = row + j;
            if (r >= P.N1) continue;
            const device uchar* s1 = S1_b + size_t(r >> 5) * size_t(P.K32);
            const device uchar* s3 = S3_b + size_t(r >> 5) * size_t(P.K32);
            float g = p4_e3m3_rm_row_dot_b(
                W1_b + size_t(r) * size_t(P.K32) * 7u,
                reinterpret_cast<const device uint4*>(W1_b) + size_t(r) * size_t(P.K_u4),
                s1, X_b, P.K32, P.K_u4, w1_e3, lane, 32u);
            float u = p4_e3m3_rm_row_dot_b(
                W3_b + size_t(r) * size_t(P.K32) * 7u,
                reinterpret_cast<const device uint4*>(W3_b) + size_t(r) * size_t(P.K_u4),
                s3, X_b, P.K32, P.K_u4, w3_e3, lane, 32u);
            g = simd_sum(g);
            u = simd_sum(u);
            if (lane == 0u) {
                const float gv = min(float(bfloat(g)), lim);
                const float uv = clamp(float(bfloat(u)), -lim, lim);
                h_buf[sg_id * 4u + j] = float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u && n0 + lane < P.N1) {
            const float h = h_buf[lane];
            const float s = p4_act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(b) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16(h, s);
        }
        if (b + 1u < P.B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ============================================================================
// 9. UP6-TB1 (Track B Opt-In, STRICTLY OFF by Default Behind --opt-in-dense-mxfp6-e2m3):
//    Single-Copy MXFP6 E2M3_H2_zero (Primary) / E2M3_H1 / Optional +16 FP16 nz_03125
//    - Pre-permuted [k, k+16] lo4={s,m3} + hi2={e1,e0} inside 1 contiguous slab (0 B ABI growth!)
//    - SoA H2_lo16 / H2_hi16 warp-broadcast via (lane < 2u) + simd_shuffle (1 VGPR/thr!)
//    - half2 direct scaling on sc_eff in [113..128] (177 ops/32 wts < live P0 184!)
//    - float fast path on sc_eff in [6..240]
//    - Dedicated pre=16384.0f edge helper for [241..254] & bit-exact RNE BF16 for [0..5]
//    - Optional s_orig+6 reuse (sc_orig + 20u - d / half2 sc_orig - 92u - d)
// ============================================================================

constant bool kP4E2M3IsH2      [[function_constant(3)]];
constant bool kP4E2M3UseNz     [[function_constant(4)]];
constant bool kP4E2M3ReuseSOrig [[function_constant(5)]];

// Exact shift-fused FP8 E4M3FN -> half2 bit-pattern (verified 0/254 diffs, mask 0x3F803F80u).
__attribute__((unused)) static inline uint p4_e4m3_x2_to_half2_fused(uint p_shifted_by_8) {
    return (p_shifted_by_8 & 0x80008000u) | ((p_shifted_by_8 >> 1) & 0x3F803F80u);
}

static inline uint p4_e2m3_eff_sc(uchar sc_raw, uint d, bool reuse_s_orig) {
    const uint base = reuse_s_orig ? (uint(sc_raw) + 6u) : uint(sc_raw);
    return (base > d) ? (base - d) : 0u;
}

// Shift-fused [k, k+16] E2M3 4b+2b pair unpack into half2 carrying exact 2^-14 factor.
// Optional nz_03125: max(half2(mag), as_type<half2>(0x00200020u)) (+16 FP16 ops/32 wts, 0 extra IALU!).
static inline uint p4_e2m3_unpack_pair_h2(uint lw, uint hw, uint w_i, uint p, bool use_nz) {
    const uint s_part = (lw << (12u - 4u * p)) & 0x80008000u;
    const uint m_part = ((p <= 1u) ? (lw << (7u - 4u * p)) : (lw >> (4u * p - 7u))) & 0x03800380u;
    const uint hp = (w_i & 1u) * 4u + p;
    const uint e_part = ((hp <= 5u) ? (hw << (10u - 2u * hp)) : (hw >> (2u * hp - 10u))) & 0x0C000C00u;
    const uint mag = m_part | e_part;
    if (use_nz) {
        return s_part | as_type<uint>(max(as_type<half2>(mag), as_type<half2>(0x00200020u)));
    }
    return s_part | mag;
}

// Bit-exact IEEE-754 RNE BF16 converter for low scales sc_eff in [0..5] (ZERO GPU FTZ!).
// Input `f` carries exact E2M3 value * 2^-14 (from half2 bit-pattern).
static inline ushort p4_e2m3_scale_low_to_bf16_u16_exact(float f, uint sc_eff) {
    // Scale by 2^(sc_eff + 24 - 113) = 2^(sc_eff - 89): always normal FP32 even at sc_eff==0!
    const float f_hi = f * as_type<float>((sc_eff + 38u) << 23);
    const uint u = as_type<uint>(f_hi);
    const uint sign16 = (u >> 16) & 0x8000u;
    if ((u & 0x7FFFFFFFu) == 0u) return ushort(sign16);
    const int exp = int((u >> 23) & 0xFFu) - 24;
    if (exp >= 1) {
        return ushort(sign16 | (uint(exp) << 7) | ((u >> 16) & 0x7Fu));
    }
    const int shift = 1 - exp;
    if (shift >= 9) return ushort(sign16);
    const uint sig8 = 0x80u | ((u >> 16) & 0x7Fu);
    const uint q = sig8 >> uint(shift);
    const uint rem = sig8 & ((1u << uint(shift)) - 1u);
    const uint half_bit = 1u << uint(shift - 1);
    const uint inc = (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) ? 1u : 0u;
    return ushort(sign16 | (q + inc));
}

// Overflow-safe & FTZ-safe edge scale factors for E2M3 (pre=16384.0f on [241..254], *8192 at sc_eff==0).
static inline void p4_e2m3_ue8m0_edge_factors(uchar sc_raw, uint sc_eff, thread float& pre, thread float& scale) {
    if (sc_raw == 255u) {
        pre = 1.0f;
        scale = NAN;
    } else if (sc_eff == 0u) {
        pre = 8192.0f;                    // 2^13 * 2^-126 = 2^-113 = 2^(0 - 113)
        scale = as_type<float>(1u << 23); // 2^-126 normal FP32 (immune to GPU FTZ)
    } else if (sc_eff <= 254u) {
        pre = 16384.0f;                      // 2^14 recovers exact E2M3 value in [-7.5, +7.5] (0*16384 = 0!)
        scale = as_type<float>(sc_eff << 23); // 2^(sc_eff - 127) normal finite FP32
    } else {
        // s_orig+6 reuse when sc_orig in [249..254] & small d (sc_eff in [255..260]):
        // factor 2^(sc_eff - 113) = 2^120 * 2^(sc_eff - 233) so both factors are finite FP32
        // and intermediate mag * 2^106 never overflows (no 0*Inf=NaN, no premature +Inf!).
        pre = as_type<float>(247u << 23);              // 2^120
        scale = as_type<float>((sc_eff - 106u) << 23); // 2^(sc_eff - 233)
    }
}

// Convert one packed half2 pair (carrying 2^-14) to bfloat2 across ALL sc_raw [0..255] & d [0..3].
static inline bfloat2 p4_e2m3_scale_pair_to_bf2_edge(uint p02, uchar sc_raw, uint sc_eff) {
    if (sc_raw == 255u) {
        const bfloat qnan = as_type<bfloat>(ushort(0x7FC0u));
        return bfloat2(qnan, qnan);
    }
    const float2 fv = float2(as_type<half2>(p02));
    if (sc_eff < 6u) {
        return bfloat2(
            as_type<bfloat>(p4_e2m3_scale_low_to_bf16_u16_exact(fv.x, sc_eff)),
            as_type<bfloat>(p4_e2m3_scale_low_to_bf16_u16_exact(fv.y, sc_eff)));
    }
    if (sc_eff <= 240u) {
        const float scale = as_type<float>((sc_eff + 14u) << 23);
        const float2 sv = fv * scale;
        return bfloat2(bfloat(sv.x), bfloat(sv.y));
    }
    float pre, scale;
    p4_e2m3_ue8m0_edge_factors(sc_raw, sc_eff, pre, scale);
    const float2 sv = (fv * pre) * scale;
    return bfloat2(bfloat(sv.x), bfloat(sv.y));
}

// Decode 32 pre-permuted [k, k+16] E2M3 weights (uint4 lo4 + uint2 hi2) into threadgroup bfloat[32].
// Primary fast path: half2 direct scaling on sc_eff in [113..128] (177 ops/32 wts < live P0 184!).
static inline void p4_e2m3_decode_32_to_tg(
    uint4 lo4,
    uint2 hi2,
    uchar sc_raw,
    uint d,
    threadgroup bfloat* dst,
    bool use_nz,
    bool reuse_s_orig)
{
    const uint sc_eff = p4_e2m3_eff_sc(sc_raw, d, reuse_s_orig);
    threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(dst);
    const uint lws[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
    const uint hws[2] = {hi2.x, hi2.y};

    if (__builtin_expect(sc_raw != 255u && sc_eff >= 113u && sc_eff <= 128u, 1)) {
        // Direct half2 scaling: scale_h = 2^(sc_eff - 113), exponent bits = sc_eff - 98 (or sc_orig - 92 - d)
        const half scale_h = as_type<half>(ushort((sc_eff - 98u) << 10));
        uint lo_bf[8];
        uint hi_bf[8];
        #pragma clang loop unroll(full)
        for (uint w_i = 0u; w_i < 4u; ++w_i) {
            const uint lw = lws[w_i];
            const uint hw = hws[w_i >> 1];
            const half2 p0 = as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 0u, use_nz)) * scale_h;
            const half2 p1 = as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 1u, use_nz)) * scale_h;
            const half2 p2 = as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 2u, use_nz)) * scale_h;
            const half2 p3 = as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 3u, use_nz)) * scale_h;
            lo_bf[w_i * 2u]      = as_type<uint>(bfloat2(bfloat(p0.x), bfloat(p1.x)));
            lo_bf[w_i * 2u + 1u] = as_type<uint>(bfloat2(bfloat(p2.x), bfloat(p3.x)));
            hi_bf[w_i * 2u]      = as_type<uint>(bfloat2(bfloat(p0.y), bfloat(p1.y)));
            hi_bf[w_i * 2u + 1u] = as_type<uint>(bfloat2(bfloat(p2.y), bfloat(p3.y)));
        }
        dst_u4[0] = uint4(lo_bf[0], lo_bf[1], lo_bf[2], lo_bf[3]);
        dst_u4[1] = uint4(lo_bf[4], lo_bf[5], lo_bf[6], lo_bf[7]);
        dst_u4[2] = uint4(hi_bf[0], hi_bf[1], hi_bf[2], hi_bf[3]);
        dst_u4[3] = uint4(hi_bf[4], hi_bf[5], hi_bf[6], hi_bf[7]);
    } else if (__builtin_expect(sc_raw != 255u && sc_eff >= 6u && sc_eff <= 240u, 1)) {
        // Float fast path on sc_eff in [6..240] (reuse: sc_orig + 20u - d)
        const float scale_f = as_type<float>((sc_eff + 14u) << 23);
        uint lo_bf[8];
        uint hi_bf[8];
        #pragma clang loop unroll(full)
        for (uint w_i = 0u; w_i < 4u; ++w_i) {
            const uint lw = lws[w_i];
            const uint hw = hws[w_i >> 1];
            const float2 f0 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 0u, use_nz))) * scale_f;
            const float2 f1 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 1u, use_nz))) * scale_f;
            const float2 f2 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 2u, use_nz))) * scale_f;
            const float2 f3 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 3u, use_nz))) * scale_f;
            lo_bf[w_i * 2u]      = as_type<uint>(bfloat2(bfloat(f0.x), bfloat(f1.x)));
            lo_bf[w_i * 2u + 1u] = as_type<uint>(bfloat2(bfloat(f2.x), bfloat(f3.x)));
            hi_bf[w_i * 2u]      = as_type<uint>(bfloat2(bfloat(f0.y), bfloat(f1.y)));
            hi_bf[w_i * 2u + 1u] = as_type<uint>(bfloat2(bfloat(f2.y), bfloat(f3.y)));
        }
        dst_u4[0] = uint4(lo_bf[0], lo_bf[1], lo_bf[2], lo_bf[3]);
        dst_u4[1] = uint4(lo_bf[4], lo_bf[5], lo_bf[6], lo_bf[7]);
        dst_u4[2] = uint4(hi_bf[0], hi_bf[1], hi_bf[2], hi_bf[3]);
        dst_u4[3] = uint4(hi_bf[4], hi_bf[5], hi_bf[6], hi_bf[7]);
    } else {
        // Cold boundary path ([0..5] exact RNE subnormals, [241..254] pre=16384.0f, sc==255 qNaN)
        uint lo_bf[8];
        uint hi_bf[8];
        #pragma clang loop unroll(disable)
        for (uint w_i = 0u; w_i < 4u; ++w_i) {
            const uint lw = lws[w_i];
            const uint hw = hws[w_i >> 1];
            const bfloat2 b0 = p4_e2m3_scale_pair_to_bf2_edge(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 0u, use_nz), sc_raw, sc_eff);
            const bfloat2 b1 = p4_e2m3_scale_pair_to_bf2_edge(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 1u, use_nz), sc_raw, sc_eff);
            const bfloat2 b2 = p4_e2m3_scale_pair_to_bf2_edge(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 2u, use_nz), sc_raw, sc_eff);
            const bfloat2 b3 = p4_e2m3_scale_pair_to_bf2_edge(p4_e2m3_unpack_pair_h2(lw, hw, w_i, 3u, use_nz), sc_raw, sc_eff);
            lo_bf[w_i * 2u]      = as_type<uint>(bfloat2(b0.x, b1.x));
            lo_bf[w_i * 2u + 1u] = as_type<uint>(bfloat2(b2.x, b3.x));
            hi_bf[w_i * 2u]      = as_type<uint>(bfloat2(b0.y, b1.y));
            hi_bf[w_i * 2u + 1u] = as_type<uint>(bfloat2(b2.y, b3.y));
        }
        dst_u4[0] = uint4(lo_bf[0], lo_bf[1], lo_bf[2], lo_bf[3]);
        dst_u4[1] = uint4(lo_bf[4], lo_bf[5], lo_bf[6], lo_bf[7]);
        dst_u4[2] = uint4(hi_bf[0], hi_bf[1], hi_bf[2], hi_bf[3]);
        dst_u4[3] = uint4(hi_bf[4], hi_bf[5], hi_bf[6], hi_bf[7]);
    }
}

// Raw 32-weight E2M3 dot product (carries exact 2^-14 factor from half2 bit-pattern).
static inline float p4_e2m3_dot_32_raw(
    uint4 lo4, uint2 hi2,
    float4 fx0, float4 fx1, float4 fx2, float4 fx3,
    float4 fx4, float4 fx5, float4 fx6, float4 fx7,
    bool use_nz)
{
    const float2 a0 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.x, hi2.x, 0u, 0u, use_nz)));
    const float2 a1 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.x, hi2.x, 0u, 1u, use_nz)));
    const float2 a2 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.x, hi2.x, 0u, 2u, use_nz)));
    const float2 a3 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.x, hi2.x, 0u, 3u, use_nz)));
    const float2 b0 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.y, hi2.x, 1u, 0u, use_nz)));
    const float2 b1 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.y, hi2.x, 1u, 1u, use_nz)));
    const float2 b2 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.y, hi2.x, 1u, 2u, use_nz)));
    const float2 b3 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.y, hi2.x, 1u, 3u, use_nz)));
    const float2 c0 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.z, hi2.y, 2u, 0u, use_nz)));
    const float2 c1 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.z, hi2.y, 2u, 1u, use_nz)));
    const float2 c2 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.z, hi2.y, 2u, 2u, use_nz)));
    const float2 c3 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.z, hi2.y, 2u, 3u, use_nz)));
    const float2 d0 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.w, hi2.y, 3u, 0u, use_nz)));
    const float2 d1 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.w, hi2.y, 3u, 1u, use_nz)));
    const float2 d2 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.w, hi2.y, 3u, 2u, use_nz)));
    const float2 d3 = float2(as_type<half2>(p4_e2m3_unpack_pair_h2(lo4.w, hi2.y, 3u, 3u, use_nz)));

    float s = a0.x * fx0.x;
    s = fma(a1.x, fx0.y, s); s = fma(a2.x, fx0.z, s); s = fma(a3.x, fx0.w, s);
    s = fma(b0.x, fx1.x, s); s = fma(b1.x, fx1.y, s); s = fma(b2.x, fx1.z, s); s = fma(b3.x, fx1.w, s);
    s = fma(c0.x, fx2.x, s); s = fma(c1.x, fx2.y, s); s = fma(c2.x, fx2.z, s); s = fma(c3.x, fx2.w, s);
    s = fma(d0.x, fx3.x, s); s = fma(d1.x, fx3.y, s); s = fma(d2.x, fx3.z, s); s = fma(d3.x, fx3.w, s);
    s = fma(a0.y, fx4.x, s); s = fma(a1.y, fx4.y, s); s = fma(a2.y, fx4.z, s); s = fma(a3.y, fx4.w, s);
    s = fma(b0.y, fx5.x, s); s = fma(b1.y, fx5.y, s); s = fma(b2.y, fx5.z, s); s = fma(b3.y, fx5.w, s);
    s = fma(c0.y, fx6.x, s); s = fma(c1.y, fx6.y, s); s = fma(c2.y, fx6.z, s); s = fma(c3.y, fx6.w, s);
    s = fma(d0.y, fx7.x, s); s = fma(d1.y, fx7.y, s); s = fma(d2.y, fx7.z, s); s = fma(d3.y, fx7.w, s);
    return s;
}

static inline float p4_e2m3_fma_ue8m0_safe(float d, uchar sc_raw, uint delta, float acc, bool reuse_s_orig) {
    const uint sc_eff = p4_e2m3_eff_sc(sc_raw, delta, reuse_s_orig);
    if (__builtin_expect(sc_raw != 255u && sc_eff >= 1u && sc_eff <= 240u, 1)) {
        return fma(d, as_type<float>((sc_eff + 14u) << 23), acc);
    }
    float pre, scale;
    p4_e2m3_ue8m0_edge_factors(sc_raw, sc_eff, pre, scale);
    return fma(d * pre, scale, acc);
}

// SoA H2_lo16/hi16 (or H1) lane<2 + simd_shuffle warp broadcast helper for NAX tile loads.
static inline uint p4_e2m3_load_delta_nax(
    const device uint* d_lo_base,
    const device uint* d_hi_base,
    size_t tile_base,
    uint rl,
    uint lane,
    bool is_h2)
{
    const device uint* d_plane = (is_h2 && (rl >= 16u)) ? d_hi_base : d_lo_base;
    uint dw = 0u;
    if (lane < 2u) {
        dw = d_plane[tile_base + size_t(lane)];
    }
    dw = simd_shuffle(dw, lane & 1u);
    return is_h2 ? ((dw >> (2u * (rl & 15u))) & 3u) : ((dw >> (rl & 31u)) & 1u);
}

// SoA H2_lo16/hi16 (or H1) lane<2 + simd_shuffle warp broadcast for 32-row/TG GEMV kernels.
static inline uint p4_e2m3_load_delta_gemv_32row(
    const device uint* d_lo_base,
    const device uint* d_hi_base,
    size_t idx,
    uint rl,
    uint lane,
    bool is_h2)
{
    uint dw = 0u;
    if (is_h2) {
        if (lane < 2u) {
            dw = (lane == 0u) ? d_lo_base[idx] : d_hi_base[idx];
        }
        dw = simd_shuffle(dw, rl >> 4);
        return (dw >> (2u * (rl & 15u))) & 3u;
    }
    if (lane == 0u) dw = d_lo_base[idx];
    dw = simd_shuffle(dw, 0u);
    return (dw >> (rl & 31u)) & 1u;
}

static inline uint p4_e2m3_extract_delta_scalar(
    const device uint* d_lo_base,
    const device uint* d_hi_base,
    size_t idx,
    uint rl,
    bool is_h2)
{
    if (is_h2) {
        const uint dw = (rl < 16u) ? d_lo_base[idx] : d_hi_base[idx];
        return (dw >> (2u * (rl & 15u))) & 3u;
    }
    return (d_lo_base[idx] >> (rl & 31u)) & 1u;
}

// Exhaustive GPU audit kernel: tests all 64 E2M3 codes x 256 UE8M0 scales (16,384 pairs)
// for both zero and nz_03125 variants, storing BF16 bit-patterns for host verification.
kernel void k_p4_audit_all_e2m3_pairs(
    device ushort* out_zero_bf16 [[buffer(0)]],
    device ushort* out_nz_bf16   [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= 16384u) return;
    const uint c = gid & 63u;
    const uchar sc = uchar(gid >> 6);
    const uint lo_nib = ((c >> 5) << 3) | (c & 7u);
    const uint hi_nib = (c >> 3) & 3u;
    // Pack into (w_i=0, p=0) low half16
    const uint lw = lo_nib;
    const uint hw = hi_nib;

    const uint pz = p4_e2m3_unpack_pair_h2(lw, hw, 0u, 0u, false);
    const uint pn = p4_e2m3_unpack_pair_h2(lw, hw, 0u, 0u, true);
    const uint sc_eff = p4_e2m3_eff_sc(sc, 0u, kP4E2M3ReuseSOrig);

    if (sc != 255u && sc_eff >= 113u && sc_eff <= 128u) {
        const half scale_h = as_type<half>(ushort((sc_eff - 98u) << 10));
        const half hz = as_type<half2>(pz).x * scale_h;
        const half hn = as_type<half2>(pn).x * scale_h;
        out_zero_bf16[gid] = as_type<ushort>(bfloat(hz));
        out_nz_bf16[gid]   = as_type<ushort>(bfloat(hn));
    } else {
        out_zero_bf16[gid] = as_type<ushort>(p4_e2m3_scale_pair_to_bf2_edge(pz, sc, sc_eff).x);
        out_nz_bf16[gid]   = as_type<ushort>(p4_e2m3_scale_pair_to_bf2_edge(pn, sc, sc_eff).x);
    }
}

// ---------- UP6-TB1 Regime 1: E2M3 Decode GEMV (B=1..4) ----------

kernel void k_p4_e2m3_gemv_n4_4sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sg_id;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint N_mat = (P.w2_ptr != 0ull) ? (use_second ? (P.N - P.N1) : P.N1) : P.N;

    float acc = 0.0f;
    if (valid_row) {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(N_mat, P.K, kP4E2M3IsH2);
        const uint64_t slab = use_second ? P.w2_ptr : P.w_ptr;
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* lo = reinterpret_cast<const device uint4*>(slab + L.lo4_off) + size_t(loc_row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(slab + L.hi2_off) + size_t(loc_row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(slab + L.s2d_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(slab + L.delta_lo_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(slab + L.delta_hi_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const uint rl = loc_row & 31u;

        for (int kg = int(lane); kg < int(P.K32); kg += 32) {
            const uint ku = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
            const float dot = p4_e2m3_dot_32_raw(
                lo[kg], hi[kg],
                float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                kP4E2M3UseNz);
            acc = p4_e2m3_fma_ue8m0_safe(dot, sb[kg], d, acc, kP4E2M3ReuseSOrig);
        }
    }
    acc = simd_sum(acc);
    if (valid_row && lane == 0u) {
        if (use_second && P.y2_ptr != 0ull) reinterpret_cast<device bfloat*>(P.y2_ptr)[loc_row] = bfloat(acc);
        else reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(acc);
    }
}

kernel void k_p4_e2m3_gemv_n4_4sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row   = tgid * 4u + r4;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint N_mat = (P.w2_ptr != 0ull) ? (use_second ? (P.N - P.N1) : P.N1) : P.N;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(N_mat, P.K, kP4E2M3IsH2);
        const uint64_t slab = use_second ? P.w2_ptr : P.w_ptr;
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* lo = reinterpret_cast<const device uint4*>(slab + L.lo4_off) + size_t(loc_row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(slab + L.hi2_off) + size_t(loc_row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(slab + L.s2d_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(slab + L.delta_lo_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(slab + L.delta_hi_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const uint rl = loc_row & 31u;

        for (int kg = int(sg_id * 8u + k_sub); kg < int(P.K32); kg += 32) {
            const uchar sc = sb[kg];
            const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
            const uint4 lw = lo[kg];
            const uint2 hw = hi[kg];
            const uint ku = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc0 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc0, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc1 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc1, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc2 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc2, kP4E2M3ReuseSOrig);
            }
        }
    }
    acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 4u);
    acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 4u);
    acc2 += simd_shuffle_xor(acc2, 1u); acc2 += simd_shuffle_xor(acc2, 2u); acc2 += simd_shuffle_xor(acc2, 4u);

    threadgroup float red[3][4][4];
    if (k_sub == 0u) {
        red[0][sg_id][r4] = acc0;
        red[1][sg_id][r4] = acc1;
        red[2][sg_id][r4] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && k_sub == 0u && valid_row) {
        const float s0 = red[0][0][r4] + red[0][1][r4] + red[0][2][r4] + red[0][3][r4];
        const float s1 = red[1][0][r4] + red[1][1][r4] + red[1][2][r4] + red[1][3][r4];
        const float s2 = red[2][0][r4] + red[2][1][r4] + red[2][2][r4] + red[2][3][r4];
        if (use_second && P.y2_ptr != 0ull) {
            const uint n2 = P.N - P.N1;
            device bfloat* Y2 = reinterpret_cast<device bfloat*>(P.y2_ptr);
            Y2[loc_row] = bfloat(s0);
            if (P.B >= 2u) Y2[size_t(n2) + loc_row] = bfloat(s1);
            if (P.B >= 3u) Y2[size_t(2u) * n2 + loc_row] = bfloat(s2);
        } else {
            const uint stride = (P.y2_ptr != 0ull) ? P.N1 : P.N;
            device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
            Y[row] = bfloat(s0);
            if (P.B >= 2u) Y[size_t(stride) + row] = bfloat(s1);
            if (P.B >= 3u) Y[size_t(2u) * stride + row] = bfloat(s2);
        }
    }
}

kernel void k_p4_e2m3_gemv_n32_8sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint n_sgs [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * n_sgs + sg_id;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint N_mat = (P.w2_ptr != 0ull) ? (use_second ? (P.N - P.N1) : P.N1) : P.N;

    float acc = 0.0f;
    if (valid_row) {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(N_mat, P.K, kP4E2M3IsH2);
        const uint64_t slab = use_second ? P.w2_ptr : P.w_ptr;
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* lo = reinterpret_cast<const device uint4*>(slab + L.lo4_off) + size_t(loc_row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(slab + L.hi2_off) + size_t(loc_row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(slab + L.s2d_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(slab + L.delta_lo_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(slab + L.delta_hi_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const uint rl = loc_row & 31u;

        for (int kg = int(lane); kg < int(P.K32); kg += 32) {
            const uint ku = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
            const float dot = p4_e2m3_dot_32_raw(
                lo[kg], hi[kg],
                float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                kP4E2M3UseNz);
            acc = p4_e2m3_fma_ue8m0_safe(dot, sb[kg], d, acc, kP4E2M3ReuseSOrig);
        }
    }
    acc = simd_sum(acc);
    if (valid_row && lane == 0u) {
        if (use_second && P.y2_ptr != 0ull) reinterpret_cast<device bfloat*>(P.y2_ptr)[loc_row] = bfloat(acc);
        else reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(acc);
    }
}

kernel void k_p4_e2m3_gemv_n32_8sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint N_mat = (P.w2_ptr != 0ull) ? (use_second ? (P.N - P.N1) : P.N1) : P.N;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (valid_row) {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(N_mat, P.K, kP4E2M3IsH2);
        const uint64_t slab = use_second ? P.w2_ptr : P.w_ptr;
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* lo = reinterpret_cast<const device uint4*>(slab + L.lo4_off) + size_t(loc_row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(slab + L.hi2_off) + size_t(loc_row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(slab + L.s2d_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(slab + L.delta_lo_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(slab + L.delta_hi_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const uint rl = loc_row & 31u;

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
            const uint4 lw = lo[kg];
            const uint2 hw = hi[kg];
            const uint ku = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc0 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc0, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc1 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc1, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc2 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc2, kP4E2M3ReuseSOrig);
            }
        }
    }
    threadgroup float red[3][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_row && sg_id == 0u) {
        const float s0 = red[0][0][lane]+red[0][1][lane]+red[0][2][lane]+red[0][3][lane]+red[0][4][lane]+red[0][5][lane]+red[0][6][lane]+red[0][7][lane];
        const float s1 = red[1][0][lane]+red[1][1][lane]+red[1][2][lane]+red[1][3][lane]+red[1][4][lane]+red[1][5][lane]+red[1][6][lane]+red[1][7][lane];
        const float s2 = red[2][0][lane]+red[2][1][lane]+red[2][2][lane]+red[2][3][lane]+red[2][4][lane]+red[2][5][lane]+red[2][6][lane]+red[2][7][lane];
        if (use_second && P.y2_ptr != 0ull) {
            const uint n2 = P.N - P.N1;
            device bfloat* Y2 = reinterpret_cast<device bfloat*>(P.y2_ptr);
            Y2[loc_row] = bfloat(s0);
            if (P.B >= 2u) Y2[size_t(n2) + loc_row] = bfloat(s1);
            if (P.B >= 3u) Y2[size_t(2u) * n2 + loc_row] = bfloat(s2);
        } else {
            const uint stride = (P.y2_ptr != 0ull) ? P.N1 : P.N;
            device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
            Y[row] = bfloat(s0);
            if (P.B >= 2u) Y[size_t(stride) + row] = bfloat(s1);
            if (P.B >= 3u) Y[size_t(2u) * stride + row] = bfloat(s2);
        }
    }
}

kernel void k_p4_e2m3_gemv_n32_8sg_b4(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row = use_second ? (row - P.N1) : row;
    const uint N_mat = (P.w2_ptr != 0ull) ? (use_second ? (P.N - P.N1) : P.N1) : P.N;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_row) {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(N_mat, P.K, kP4E2M3IsH2);
        const uint64_t slab = use_second ? P.w2_ptr : P.w_ptr;
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* X3 = (P.B >= 4u) ? (X0 + 3u * x_stride_u4) : X0;
        const device uint4* lo = reinterpret_cast<const device uint4*>(slab + L.lo4_off) + size_t(loc_row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(slab + L.hi2_off) + size_t(loc_row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(slab + L.s2d_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(slab + L.delta_lo_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(slab + L.delta_hi_off) + size_t(loc_row >> 5) * size_t(P.K32);
        const uint rl = loc_row & 31u;

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
            const uint4 lw = lo[kg];
            const uint2 hw = hi[kg];
            const uint ku = uint(kg) * 4u;
            {
                const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc0 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc0, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 2u) {
                const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc1 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc1, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 3u) {
                const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc2 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc2, kP4E2M3ReuseSOrig);
            }
            if (P.B >= 4u) {
                const uint4 x0 = X3[ku], x1 = X3[ku + 1u], x2 = X3[ku + 2u], x3 = X3[ku + 3u];
                const float dot = p4_e2m3_dot_32_raw(
                    lw, hw,
                    float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                    float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                    float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                    float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                    kP4E2M3UseNz);
                acc3 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc3, kP4E2M3ReuseSOrig);
            }
        }
    }
    threadgroup float red[4][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    red[3][sg_id][lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_row && sg_id == 0u) {
        const float s0 = red[0][0][lane]+red[0][1][lane]+red[0][2][lane]+red[0][3][lane]+red[0][4][lane]+red[0][5][lane]+red[0][6][lane]+red[0][7][lane];
        const float s1 = red[1][0][lane]+red[1][1][lane]+red[1][2][lane]+red[1][3][lane]+red[1][4][lane]+red[1][5][lane]+red[1][6][lane]+red[1][7][lane];
        const float s2 = red[2][0][lane]+red[2][1][lane]+red[2][2][lane]+red[2][3][lane]+red[2][4][lane]+red[2][5][lane]+red[2][6][lane]+red[2][7][lane];
        const float s3 = red[3][0][lane]+red[3][1][lane]+red[3][2][lane]+red[3][3][lane]+red[3][4][lane]+red[3][5][lane]+red[3][6][lane]+red[3][7][lane];
        if (P.y2_ptr != 0ull) {
            if (use_second) {
                const uint n2 = P.N - P.N1;
                device bfloat* Y2 = reinterpret_cast<device bfloat*>(P.y2_ptr);
                Y2[loc_row] = bfloat(s0);
                if (P.B >= 2u) Y2[size_t(n2) + loc_row] = bfloat(s1);
                if (P.B >= 3u) Y2[size_t(2u) * n2 + loc_row] = bfloat(s2);
                if (P.B >= 4u) Y2[size_t(3u) * n2 + loc_row] = bfloat(s3);
            } else {
                device bfloat* Y1 = reinterpret_cast<device bfloat*>(P.y_ptr);
                Y1[row] = bfloat(s0);
                if (P.B >= 2u) Y1[size_t(P.N1) + row] = bfloat(s1);
                if (P.B >= 3u) Y1[size_t(2u) * P.N1 + row] = bfloat(s2);
                if (P.B >= 4u) Y1[size_t(3u) * P.N1 + row] = bfloat(s3);
            }
        } else {
            device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
            Y[row] = bfloat(s0);
            if (P.B >= 2u) Y[size_t(P.N) + row] = bfloat(s1);
            if (P.B >= 3u) Y[size_t(2u) * P.N + row] = bfloat(s2);
            if (P.B >= 4u) Y[size_t(3u) * P.N + row] = bfloat(s3);
        }
    }
}

kernel void k_p4_e2m3_gemv_wqb_rope_n4_4sg_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row0  = tgid * 16u + sg_id * 4u;
    const uint row   = row0 + r4;
    const bool valid_row = (row < P.N);

    float acc = 0.0f;
    if (valid_row) {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N, P.K, kP4E2M3IsH2);
        const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* lo = reinterpret_cast<const device uint4*>(P.w_ptr + L.lo4_off) + size_t(row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(P.w_ptr + L.hi2_off) + size_t(row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.w_ptr + L.s2d_off) + size_t(row >> 5) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_lo_off) + size_t(row >> 5) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_hi_off) + size_t(row >> 5) * size_t(P.K32);
        const uint rl = row & 31u;

        for (int kg = int(k_sub); kg < int(P.K32); kg += 8) {
            const uint ku = uint(kg) * 4u;
            const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
            const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
            const float dot = p4_e2m3_dot_32_raw(
                lo[kg], hi[kg],
                float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                kP4E2M3UseNz);
            acc = p4_e2m3_fma_ue8m0_safe(dot, sb[kg], d, acc, kP4E2M3ReuseSOrig);
        }
    }
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 4u);

    const uint d_in_head = row0 & (kHeadDim - 1u);
    device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
    if (d_in_head < (kHeadDim - kRopeHeadDim)) {
        if (valid_row && k_sub == 0u) Q[row] = bfloat(acc);
    } else {
        const float y_bf = float(bfloat(acc));
        const float y_partner = simd_shuffle_xor(y_bf, 8u);
        if (k_sub == 0u && ((r4 & 1u) == 0u) && (row + 1u < P.N)) {
            #pragma clang fp contract(off)
            const uint pair_idx = (d_in_head + r4 - (kHeadDim - kRopeHeadDim)) >> 1;
            const uint pos = p4_resolve_rope_pos(0u, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c, s;
            p4_load_rope_cs_row(pos, 0u, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
            Q[row]      = bfloat((y_bf * c) - (y_partner * s));
            Q[row + 1u] = bfloat((y_bf * s) + (y_partner * c));
        }
    }
}

kernel void k_p4_e2m3_gemv_wqb_rope_n4_4sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r4    = lane >> 3;
    const uint k_sub = lane & 7u;
    const uint row0  = tgid * 4u;
    const uint row   = row0 + r4;
    const bool valid_row = (row < P.N);

    threadgroup float red[3][4][4];
    const uint x_stride_u4 = P.K_u4 * 2u;
    const device uint4* X_base = reinterpret_cast<const device uint4*>(P.x_ptr);
    const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N, P.K, kP4E2M3IsH2);
    const device uint4* lo = valid_row ? (reinterpret_cast<const device uint4*>(P.w_ptr + L.lo4_off) + size_t(row) * size_t(P.K32)) : nullptr;
    const device uint2* hi = valid_row ? (reinterpret_cast<const device uint2*>(P.w_ptr + L.hi2_off) + size_t(row) * size_t(P.K32)) : nullptr;
    const device uchar* sb = valid_row ? (reinterpret_cast<const device uchar*>(P.w_ptr + L.s2d_off) + size_t(row >> 5) * size_t(P.K32)) : nullptr;
    const device uint* dlo = valid_row ? (reinterpret_cast<const device uint*>(P.w_ptr + L.delta_lo_off) + size_t(row >> 5) * size_t(P.K32)) : nullptr;
    const device uint* dhi = valid_row ? (reinterpret_cast<const device uint*>(P.w_ptr + L.delta_hi_off) + size_t(row >> 5) * size_t(P.K32)) : nullptr;
    const uint rl = row & 31u;

    for (uint b0 = 0u; b0 < P.B; b0 += 3u) {
        const uint nb = min(3u, P.B - b0);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
        if (valid_row) {
            const device uint4* X0 = X_base + size_t(b0) * size_t(x_stride_u4);
            const device uint4* X1 = (nb >= 2u) ? (X0 + x_stride_u4) : X0;
            const device uint4* X2 = (nb >= 3u) ? (X0 + 2u * x_stride_u4) : X0;

            for (int kg = int(sg_id * 8u + k_sub); kg < int(P.K32); kg += 32) {
                const uchar sc = sb[kg];
                const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
                const uint4 lw = lo[kg];
                const uint2 hw = hi[kg];
                const uint ku = uint(kg) * 4u;
                {
                    const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                    const float dot = p4_e2m3_dot_32_raw(
                        lw, hw,
                        float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                        float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                        float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                        float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                        kP4E2M3UseNz);
                    acc0 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc0, kP4E2M3ReuseSOrig);
                }
                if (nb >= 2u) {
                    const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                    const float dot = p4_e2m3_dot_32_raw(
                        lw, hw,
                        float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                        float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                        float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                        float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                        kP4E2M3UseNz);
                    acc1 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc1, kP4E2M3ReuseSOrig);
                }
                if (nb >= 3u) {
                    const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                    const float dot = p4_e2m3_dot_32_raw(
                        lw, hw,
                        float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                        float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                        float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                        float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                        kP4E2M3UseNz);
                    acc2 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc2, kP4E2M3ReuseSOrig);
                }
            }
        }
        acc0 += simd_shuffle_xor(acc0, 1u); acc0 += simd_shuffle_xor(acc0, 2u); acc0 += simd_shuffle_xor(acc0, 4u);
        acc1 += simd_shuffle_xor(acc1, 1u); acc1 += simd_shuffle_xor(acc1, 2u); acc1 += simd_shuffle_xor(acc1, 4u);
        acc2 += simd_shuffle_xor(acc2, 1u); acc2 += simd_shuffle_xor(acc2, 2u); acc2 += simd_shuffle_xor(acc2, 4u);

        if (k_sub == 0u) {
            red[0][sg_id][r4] = acc0;
            red[1][sg_id][r4] = acc1;
            red[2][sg_id][r4] = acc2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint d_in_head = row0 & (kHeadDim - 1u);
            device bfloat* Q = reinterpret_cast<device bfloat*>(P.y_ptr);
            for (uint bi = 0u; bi < nb; ++bi) {
                const uint b = b0 + bi;
                const float sum = red[bi][0][r4] + red[bi][1][r4] + red[bi][2][r4] + red[bi][3][r4];
                if (d_in_head < (kHeadDim - kRopeHeadDim)) {
                    if (k_sub == 0u && valid_row) Q[size_t(b) * P.N + row] = bfloat(sum);
                } else {
                    const float y_bf = float(bfloat(sum));
                    const float y_partner = simd_shuffle_xor(y_bf, 8u);
                    if (k_sub == 0u && ((r4 & 1u) == 0u) && (row + 1u < P.N)) {
                        #pragma clang fp contract(off)
                        const uint pair_idx = (d_in_head + r4 - (kHeadDim - kRopeHeadDim)) >> 1;
                        const uint pos = p4_resolve_rope_pos(b, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                        float c, s;
                        p4_load_rope_cs_row(pos, b, pair_idx, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                        Q[size_t(b) * P.N + row]      = bfloat((y_bf * c) - (y_partner * s));
                        Q[size_t(b) * P.N + row + 1u] = bfloat((y_bf * s) + (y_partner * c));
                    }
                }
            }
        }
        if (b0 + 3u < P.B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_p4_e2m3_gemv_woa_raw_b1(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 4u + sg_id;
    if (row >= P.N) return;
    const uint grp = row >> 10;
    const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N, P.K, kP4E2M3IsH2);
    const device uint4* X  = reinterpret_cast<const device uint4*>(P.x_ptr) + grp * (4096u / 8u);
    const device uint4* lo = reinterpret_cast<const device uint4*>(P.w_ptr + L.lo4_off) + size_t(row) * size_t(P.K32);
    const device uint2* hi = reinterpret_cast<const device uint2*>(P.w_ptr + L.hi2_off) + size_t(row) * size_t(P.K32);
    const device uchar* sb = reinterpret_cast<const device uchar*>(P.w_ptr + L.s2d_off) + size_t(row >> 5) * size_t(P.K32);
    const device uint* dlo = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_lo_off) + size_t(row >> 5) * size_t(P.K32);
    const device uint* dhi = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_hi_off) + size_t(row >> 5) * size_t(P.K32);
    const uint rl = row & 31u;

    float acc = 0.0f;
    for (int kg = int(lane); kg < int(P.K32); kg += 32) {
        const uint ku = uint(kg) * 4u;
        const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
        const uint d = p4_e2m3_extract_delta_scalar(dlo, dhi, size_t(kg), rl, kP4E2M3IsH2);
        const float dot = p4_e2m3_dot_32_raw(
            lo[kg], hi[kg],
            float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
            float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
            float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
            float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
            kP4E2M3UseNz);
        acc = p4_e2m3_fma_ue8m0_safe(dot, sb[kg], d, acc, kP4E2M3ReuseSOrig);
    }
    acc = simd_sum(acc);
    if (lane == 0u) reinterpret_cast<device bfloat*>(P.y_ptr)[row] = bfloat(acc);
}

kernel void k_p4_e2m3_gemv_woa_aq_n32_8sg_bn(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N);
    if (nt * 32u >= P.N) return;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N, P.K, kP4E2M3IsH2);
        const uint grp = (nt * 32u) >> 10;
        const uint x_grp_u4 = grp * (4096u / 8u);
        const uint x_row_u4 = 32768u / 8u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr) + x_grp_u4;
        const device uint4* X1 = (P.B >= 2u) ? (X0 + x_row_u4) : X0;
        const device uint4* X2 = (P.B >= 3u) ? (X0 + 2u * x_row_u4) : X0;
        const device uint4* lo = reinterpret_cast<const device uint4*>(P.w_ptr + L.lo4_off) + size_t(row) * size_t(P.K32);
        const device uint2* hi = reinterpret_cast<const device uint2*>(P.w_ptr + L.hi2_off) + size_t(row) * size_t(P.K32);
        const device uchar* sb = reinterpret_cast<const device uchar*>(P.w_ptr + L.s2d_off) + size_t(nt) * size_t(P.K32);
        const device uint* dlo = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_lo_off) + size_t(nt) * size_t(P.K32);
        const device uint* dhi = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_hi_off) + size_t(nt) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint d = p4_e2m3_load_delta_gemv_32row(dlo, dhi, size_t(kg), lane, lane, kP4E2M3IsH2);
            if (valid_row) {
                const uint4 lw = lo[kg];
                const uint2 hw = hi[kg];
                const uint ku = uint(kg) * 4u;
                {
                    const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                    const float dot = p4_e2m3_dot_32_raw(
                        lw, hw,
                        float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                        float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                        float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                        float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                        kP4E2M3UseNz);
                    acc0 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc0, kP4E2M3ReuseSOrig);
                }
                if (P.B >= 2u) {
                    const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                    const float dot = p4_e2m3_dot_32_raw(
                        lw, hw,
                        float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                        float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                        float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                        float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                        kP4E2M3UseNz);
                    acc1 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc1, kP4E2M3ReuseSOrig);
                }
                if (P.B >= 3u) {
                    const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                    const float dot = p4_e2m3_dot_32_raw(
                        lw, hw,
                        float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)),
                        float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)),
                        float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)),
                        float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)),
                        kP4E2M3UseNz);
                    acc2 = p4_e2m3_fma_ue8m0_safe(dot, sc, d, acc2, kP4E2M3ReuseSOrig);
                }
            }
        }
    }
    threadgroup float red[3][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id < P.B) {
        const float sum = red[sg_id][0][lane]+red[sg_id][1][lane]+red[sg_id][2][lane]+red[sg_id][3][lane]
                        + red[sg_id][4][lane]+red[sg_id][5][lane]+red[sg_id][6][lane]+red[sg_id][7][lane];
        const float v = valid_row ? float(bfloat(sum)) : 0.0f;
        const float s = p4_act_scale_fn(max(simd_max(abs(v)), 1e-4f));
        if (valid_row) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * P.N + row] = p4_act_quant_bf16(v, s);
        }
    }
}

kernel void k_p4_e2m3_gemv_shared_w13_swiglu_aq(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid;
    const uint row = nt * 32u + lane;
    const bool valid_row = (row < P.N1);
    if (nt * 32u >= P.N1) return;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f, g2 = 0.0f, u2 = 0.0f;
    {
        const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N1, P.K, kP4E2M3IsH2);
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0  = reinterpret_cast<const device uint4*>(P.x_ptr);
        const device uint4* X1  = (P.B >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2  = (P.B >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* w1lo = reinterpret_cast<const device uint4*>(P.w_ptr + L.lo4_off) + size_t(row) * size_t(P.K32);
        const device uint2* w1hi = reinterpret_cast<const device uint2*>(P.w_ptr + L.hi2_off) + size_t(row) * size_t(P.K32);
        const device uchar* s1b  = reinterpret_cast<const device uchar*>(P.w_ptr + L.s2d_off) + size_t(nt) * size_t(P.K32);
        const device uint*  d1lo = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_lo_off) + size_t(nt) * size_t(P.K32);
        const device uint*  d1hi = reinterpret_cast<const device uint*>(P.w_ptr + L.delta_hi_off) + size_t(nt) * size_t(P.K32);
        const device uint4* w3lo = reinterpret_cast<const device uint4*>(P.w2_ptr + L.lo4_off) + size_t(row) * size_t(P.K32);
        const device uint2* w3hi = reinterpret_cast<const device uint2*>(P.w2_ptr + L.hi2_off) + size_t(row) * size_t(P.K32);
        const device uchar* s3b  = reinterpret_cast<const device uchar*>(P.w2_ptr + L.s2d_off) + size_t(nt) * size_t(P.K32);
        const device uint*  d3lo = reinterpret_cast<const device uint*>(P.w2_ptr + L.delta_lo_off) + size_t(nt) * size_t(P.K32);
        const device uint*  d3hi = reinterpret_cast<const device uint*>(P.w2_ptr + L.delta_hi_off) + size_t(nt) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc1 = s1b[kg], sc3 = s3b[kg];
            const uint d1 = p4_e2m3_load_delta_gemv_32row(d1lo, d1hi, size_t(kg), lane, lane, kP4E2M3IsH2);
            const uint d3 = p4_e2m3_load_delta_gemv_32row(d3lo, d3hi, size_t(kg), lane, lane, kP4E2M3IsH2);
            if (valid_row) {
                const uint4 l1 = w1lo[kg]; const uint2 h1 = w1hi[kg];
                const uint4 l3 = w3lo[kg]; const uint2 h3 = w3hi[kg];
                const uint ku = uint(kg) * 4u;
                {
                    const uint4 x0 = X0[ku], x1 = X0[ku + 1u], x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                    const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                    const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                    const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                    const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                    g0 = p4_e2m3_fma_ue8m0_safe(p4_e2m3_dot_32_raw(l1, h1, f0, f1, f2, f3, f4, f5, f6, f7, kP4E2M3UseNz), sc1, d1, g0, kP4E2M3ReuseSOrig);
                    u0 = p4_e2m3_fma_ue8m0_safe(p4_e2m3_dot_32_raw(l3, h3, f0, f1, f2, f3, f4, f5, f6, f7, kP4E2M3UseNz), sc3, d3, u0, kP4E2M3ReuseSOrig);
                }
                if (P.B >= 2u) {
                    const uint4 x0 = X1[ku], x1 = X1[ku + 1u], x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                    const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                    const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                    const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                    const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                    g1 = p4_e2m3_fma_ue8m0_safe(p4_e2m3_dot_32_raw(l1, h1, f0, f1, f2, f3, f4, f5, f6, f7, kP4E2M3UseNz), sc1, d1, g1, kP4E2M3ReuseSOrig);
                    u1 = p4_e2m3_fma_ue8m0_safe(p4_e2m3_dot_32_raw(l3, h3, f0, f1, f2, f3, f4, f5, f6, f7, kP4E2M3UseNz), sc3, d3, u1, kP4E2M3ReuseSOrig);
                }
                if (P.B >= 3u) {
                    const uint4 x0 = X2[ku], x1 = X2[ku + 1u], x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                    const float4 f0 = float4(as_type<bfloat4>(x0.xy)), f1 = float4(as_type<bfloat4>(x0.zw));
                    const float4 f2 = float4(as_type<bfloat4>(x1.xy)), f3 = float4(as_type<bfloat4>(x1.zw));
                    const float4 f4 = float4(as_type<bfloat4>(x2.xy)), f5 = float4(as_type<bfloat4>(x2.zw));
                    const float4 f6 = float4(as_type<bfloat4>(x3.xy)), f7 = float4(as_type<bfloat4>(x3.zw));
                    g2 = p4_e2m3_fma_ue8m0_safe(p4_e2m3_dot_32_raw(l1, h1, f0, f1, f2, f3, f4, f5, f6, f7, kP4E2M3UseNz), sc1, d1, g2, kP4E2M3ReuseSOrig);
                    u2 = p4_e2m3_fma_ue8m0_safe(p4_e2m3_dot_32_raw(l3, h3, f0, f1, f2, f3, f4, f5, f6, f7, kP4E2M3UseNz), sc3, d3, u2, kP4E2M3ReuseSOrig);
                }
            }
        }
    }
    threadgroup float red_g[3][8][32];
    threadgroup float red_u[3][8][32];
    red_g[0][sg_id][lane] = g0; red_u[0][sg_id][lane] = u0;
    red_g[1][sg_id][lane] = g1; red_u[1][sg_id][lane] = u1;
    red_g[2][sg_id][lane] = g2; red_u[2][sg_id][lane] = u2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id < P.B) {
        const float gs = red_g[sg_id][0][lane]+red_g[sg_id][1][lane]+red_g[sg_id][2][lane]+red_g[sg_id][3][lane]
                       + red_g[sg_id][4][lane]+red_g[sg_id][5][lane]+red_g[sg_id][6][lane]+red_g[sg_id][7][lane];
        const float us = red_u[sg_id][0][lane]+red_u[sg_id][1][lane]+red_u[sg_id][2][lane]+red_u[sg_id][3][lane]
                       + red_u[sg_id][4][lane]+red_u[sg_id][5][lane]+red_u[sg_id][6][lane]+red_u[sg_id][7][lane];
        const float lim = P.swiglu_limit;
        float gv = float(bfloat(gs));
        float uv = float(bfloat(us));
        if (lim > 0.0f) {
            gv = min(gv, lim);
            uv = clamp(uv, -lim, lim);
        }
        const float hv  = valid_row ? float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv)) : 0.0f;
        const float sc  = p4_act_scale_fn(max(simd_max(abs(hv)), 1e-4f));
        if (valid_row) {
            reinterpret_cast<device bfloat*>(P.y_ptr)[size_t(sg_id) * P.N1 + row] = p4_act_quant_bf16(hv, sc);
        }
    }
}

// ---------- UP6-TB1 Regimes 2 & 3: E2M3 Prefill/Compute NAX (BM=32/64 + Split-K) ----------

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e2m3_run_dense_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    const bool use_second = (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;
    const uint N_mat = (P.b2_ptr != 0ull) ? (use_second ? (P.N - P.N1) : P.N1) : P.N;
    const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(N_mat, P.K, kP4E2M3IsH2);
    const uint64_t slab = use_second ? P.b2_ptr : P.b_ptr;

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint4* Lo_dev = reinterpret_cast<const device uint4*>(slab + L.lo4_off);
    const device uint2* Hi_dev = reinterpret_cast<const device uint2*>(slab + L.hi2_off);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(slab + L.s2d_off);
    const device uint* Dlo_dev = reinterpret_cast<const device uint*>(slab + L.delta_lo_off);
    const device uint* Dhi_dev = reinterpret_cast<const device uint*>(slab + L.delta_hi_off);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K32      = int(P.K >> 5);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n_loc_base + r_loc;
    const uint nb_glob = n_glob >> 5;
    const uint rl      = n_glob & 31u;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const size_t tile_base = size_t(nb_glob) * size_t(K32) + size_t(k >> 5);
        const uchar sc = Bs_dev[tile_base + size_t(h_k)];
        const uint d = p4_e2m3_load_delta_nax(Dlo_dev, Dhi_dev, tile_base, rl, lane, kP4E2M3IsH2);
        const size_t w_idx = size_t(n_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k);
        p4_e2m3_decode_32_to_tg(Lo_dev[w_idx], Hi_dev[w_idx], sc, d, Wdst + r_loc * 64u + h_k * 32u, kP4E2M3UseNz, kP4E2M3ReuseSOrig);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool split_out = (P.c2_ptr != 0ull);
        device bfloat* C_out = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
        const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
        const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);

        const uint r_sub = lane >> 4;
        const uint c4    = (lane & 15u) * 4u;
        for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
            const uint r = r_base + r_sub;
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
            *reinterpret_cast<device uint2*>(C_out + size_t(m0 + r) * c_stride + c_col0 + c4) =
                uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
        }
    }
}

#define P4_DEF_E2M3_DENSE_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e2m3_run_dense_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm64_sk1,    64, false, false)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm64_skn,    64, true,  false)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm32_sk1,    32, false, false)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm32_skn,    32, true,  false)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm64_sk1_gm, 64, false, true)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm64_skn_gm, 64, true,  true)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm32_sk1_gm, 32, false, true)
P4_DEF_E2M3_DENSE_NAX(k_p4_e2m3_dense_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e2m3_run_wqb_rope_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);
    const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N, P.K, kP4E2M3IsH2);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint4* Lo_dev = reinterpret_cast<const device uint4*>(P.b_ptr + L.lo4_off);
    const device uint2* Hi_dev = reinterpret_cast<const device uint2*>(P.b_ptr + L.hi2_off);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.b_ptr + L.s2d_off);
    const device uint* Dlo_dev = reinterpret_cast<const device uint*>(P.b_ptr + L.delta_lo_off);
    const device uint* Dhi_dev = reinterpret_cast<const device uint*>(P.b_ptr + L.delta_hi_off);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K32      = int(P.K >> 5);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;
    const uint rl      = n_glob & 31u;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const size_t tile_base = size_t(nb_glob) * size_t(K32) + size_t(k >> 5);
        const uchar sc = Bs_dev[tile_base + size_t(h_k)];
        const uint d = p4_e2m3_load_delta_nax(Dlo_dev, Dhi_dev, tile_base, rl, lane, kP4E2M3IsH2);
        const size_t w_idx = size_t(n_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k);
        p4_e2m3_decode_32_to_tg(Lo_dev[w_idx], Hi_dev[w_idx], sc, d, Wdst + r_loc * 64u + h_k * 32u, kP4E2M3UseNz, kP4E2M3ReuseSOrig);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
        const bool do_rope = (((n0 >> 6) & 7u) == 7u);
        if (!do_rope) {
            const uint r_sub = lane >> 4;
            const uint c4    = (lane & 15u) * 4u;
            for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
                const uint r = r_base + r_sub;
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                const float4 v = *reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
                *reinterpret_cast<device uint2*>(Q + size_t(m) * size_t(P.N) + n0 + c4) =
                    uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
            }
        } else {
            #pragma clang fp contract(off)
            for (uint r = sg_id; r < uint(BM); r += 4u) {
                const uint m = m0 + r;
                if (GUARD_M && (m >= P.M)) continue;
                device bfloat* qrow = Q + size_t(m) * size_t(P.N) + n0;
                const float a = float(bfloat(tg_pool[r * 64u + 2u * lane]));
                const float b = float(bfloat(tg_pool[r * 64u + 2u * lane + 1u]));
                const uint pos = p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
                float c, s;
                p4_load_rope_cs_row(pos, m, lane, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c, s);
                qrow[2u * lane]      = bfloat((a * c) - (b * s));
                qrow[2u * lane + 1u] = bfloat((a * s) + (b * c));
            }
        }
    }
}

#define P4_DEF_E2M3_WQB_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e2m3_run_wqb_rope_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm64_sk1,    64, false, false)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm64_skn,    64, true,  false)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm32_sk1,    32, false, false)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm32_skn,    32, true,  false)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm64_sk1_gm, 64, false, true)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm64_skn_gm, 64, true,  true)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm32_sk1_gm, 32, false, true)
P4_DEF_E2M3_WQB_NAX(k_p4_e2m3_wqb_rope_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e2m3_run_woa_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_buf)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_buf);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint m0 = tgid3.y * uint(BM);
    const uint n0 = tgid3.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint grp = n0 >> 10;
    const uint sk  = SPLIT_K ? tgid3.z : 0u;
    const int k0   = int(sk * P.K_chunk);
    const int k1   = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);
    const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N, P.K, kP4E2M3IsH2);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr) + size_t(grp) * 4096u;
    const device uint4* Lo_dev = reinterpret_cast<const device uint4*>(P.b_ptr + L.lo4_off);
    const device uint2* Hi_dev = reinterpret_cast<const device uint2*>(P.b_ptr + L.hi2_off);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.b_ptr + L.s2d_off);
    const device uint* Dlo_dev = reinterpret_cast<const device uint*>(P.b_ptr + L.delta_lo_off);
    const device uint* Dhi_dev = reinterpret_cast<const device uint*>(P.b_ptr + L.delta_hi_off);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(4096, int(P.M)), array<int, 2>{1, 32768});
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;
    const uint rl      = n_glob & 31u;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const size_t tile_base = size_t(nb_glob) * 128u + size_t(k >> 5);
        const uchar sc = Bs_dev[tile_base + size_t(h_k)];
        const uint d = p4_e2m3_load_delta_nax(Dlo_dev, Dhi_dev, tile_base, rl, lane, kP4E2M3IsH2);
        const size_t w_idx = size_t(n_glob) * 128u + size_t(k >> 5) + size_t(h_k);
        p4_e2m3_decode_32_to_tg(Lo_dev[w_idx], Hi_dev[w_idx], sc, d, Wdst + r_loc * 64u + h_k * 32u, kP4E2M3UseNz, kP4E2M3ReuseSOrig);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        else cT.store(tP.slice(int(n0), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_buf, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float v0 = float(bfloat(tg_buf[r * 64u + lane]));
            const int e0 = p4_act_scale_exp(max(simd_max(abs(v0)), 1e-4f));
            Yq[size_t(m0 + r) * 8192u + n0 + lane] = p4_act_quant_bf16_exp(v0, e0);
            const float v1 = float(bfloat(tg_buf[r * 64u + 32u + lane]));
            const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
            Yq[size_t(m0 + r) * 8192u + n0 + 32u + lane] = p4_act_quant_bf16_exp(v1, e1);
        }
    }
}

#define P4_DEF_E2M3_WOA_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_buf[4096]; \
    p4_e2m3_run_woa_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, tid, sg, lane, tg_buf); \
}

P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm64_sk1,    64, false, false)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm64_skn,    64, true,  false)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm32_sk1,    32, false, false)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm32_skn,    32, true,  false)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm64_sk1_gm, 64, false, true)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm64_skn_gm, 64, true,  true)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm32_sk1_gm, 32, false, true)
P4_DEF_E2M3_WOA_NAX(k_p4_e2m3_woa_bm32_skn_gm, 32, true,  true)

template <int BM, bool SPLIT_K, bool GUARD_M>
static inline void p4_e2m3_run_shared_w13_swiglu_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n32_tile = tgid.x;
    const uint n0 = n32_tile * 32u;
    if (GUARD_M && (m0 >= P.M || n0 >= P.N1)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);
    const P4E2M3SlabOffsets L = p4_compute_e2m3_slab_offsets(P.N1, P.K, kP4E2M3IsH2);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint4* W1lo = reinterpret_cast<const device uint4*>(P.b_ptr + L.lo4_off);
    const device uint2* W1hi = reinterpret_cast<const device uint2*>(P.b_ptr + L.hi2_off);
    const device uchar* S1   = reinterpret_cast<const device uchar*>(P.b_ptr + L.s2d_off);
    const device uint*  D1lo = reinterpret_cast<const device uint*>(P.b_ptr + L.delta_lo_off);
    const device uint*  D1hi = reinterpret_cast<const device uint*>(P.b_ptr + L.delta_hi_off);
    const device uint4* W3lo = reinterpret_cast<const device uint4*>(P.b2_ptr + L.lo4_off);
    const device uint2* W3hi = reinterpret_cast<const device uint2*>(P.b2_ptr + L.hi2_off);
    const device uchar* S3   = reinterpret_cast<const device uchar*>(P.b2_ptr + L.s2d_off);
    const device uint*  D3lo = reinterpret_cast<const device uint*>(P.b2_ptr + L.delta_lo_off);
    const device uint*  D3hi = reinterpret_cast<const device uint*>(P.b2_ptr + L.delta_hi_off);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K32     = int(P.K >> 5);
    const uint r_loc  = tid >> 1;
    const uint h_k    = tid & 1u;
    const bool is_w3  = (r_loc >= 32u);
    const uint rl     = r_loc & 31u;
    const uint n_glob = n0 + rl;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const size_t tile_base = size_t(n32_tile) * size_t(K32) + size_t(k >> 5);
        const uchar sc = (is_w3 ? S3 : S1)[tile_base + size_t(h_k)];
        const uint d = p4_e2m3_load_delta_nax(
            is_w3 ? D3lo : D1lo, is_w3 ? D3hi : D1hi, tile_base, rl, lane, kP4E2M3IsH2);
        const size_t w_idx = size_t(n_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k);
        p4_e2m3_decode_32_to_tg(
            (is_w3 ? W3lo : W1lo)[w_idx], (is_w3 ? W3hi : W1hi)[w_idx],
            sc, d, Wdst + r_loc * 64u + h_k * 32u, kP4E2M3UseNz, kP4E2M3ReuseSOrig);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        const uint p_cols = P.N1 * 2u;
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(p_cols);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(p_cols), int(P.M)));
        if (!GUARD_M || full_m) cT.store(tP.slice<BN, BM>(int(n32_tile * 64u), int(m0)));
        else cT.store(tP.slice(int(n32_tile * 64u), int(m0)));
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);
        const float lim = P.swiglu_limit;
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const float g = min(float(bfloat(tg_pool[r * 64u + lane])), lim);
            const float u = clamp(float(bfloat(tg_pool[r * 64u + 32u + lane])), -lim, lim);
            const float h = float(bfloat((g / (1.0f + metal::precise::exp(-g))) * u));
            const float s = p4_act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq[size_t(m0 + r) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16(h, s);
        }
    }
}

#define P4_DEF_E2M3_SWIGLU_NAX(NAME, BM, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_e2m3_run_shared_w13_swiglu_nax<BM, SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm64_sk1,    64, false, false)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm64_skn,    64, true,  false)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm32_sk1,    32, false, false)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm32_skn,    32, true,  false)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm64_sk1_gm, 64, false, true)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm64_skn_gm, 64, true,  true)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm32_sk1_gm, 32, false, true)
P4_DEF_E2M3_SWIGLU_NAX(k_p4_e2m3_shared_w13_swiglu_bm32_skn_gm, 32, true,  true)

// ============================================================================
// RESTORED UP1 KERNELS (DEV-01B: UP1-P06, UP1-P07, UP1-P10, UP1-P11)
// ============================================================================

// UP1-P06: Decode-once M=2..16 burst GEMV (8 SGs = 256 thr, 32 output rows/TG, 4 batch rows/chunk)
kernel void k_p4_gemv_burst_n32_8sg(
    constant P4DenseGemvArgs& P [[buffer(0)]],
    uint2 tgid  [[threadgroup_position_in_grid]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    const uint nt  = tgid.x;
    const uint b0  = tgid.y * 4u;
    const uint bn  = (b0 < P.B) ? min(4u, P.B - b0) : 0u;
    const uint row = nt * 32u + lane;
    const bool valid_row  = (row < P.N) && (bn > 0u);
    const bool use_second = valid_row && (P.w2_ptr != 0ull) && (row >= P.N1);
    const uint loc_row    = use_second ? (row - P.N1) : row;
    const uint nt32       = loc_row >> 5;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (valid_row) {
        const uint x_stride_u4 = P.K_u4 * 2u;
        const device uint4* X0 = reinterpret_cast<const device uint4*>(P.x_ptr) + size_t(b0) * x_stride_u4;
        const device uint4* X1 = (bn >= 2u) ? (X0 + x_stride_u4) : X0;
        const device uint4* X2 = (bn >= 3u) ? (X0 + 2u * x_stride_u4) : X0;
        const device uint4* X3 = (bn >= 4u) ? (X0 + 3u * x_stride_u4) : X0;
        const device uint4* wr = reinterpret_cast<const device uint4*>(use_second ? P.w2_ptr : P.w_ptr)
                               + size_t(loc_row) * size_t(P.K_u4);
        const device uchar* sb = reinterpret_cast<const device uchar*>(use_second ? P.s2d_2_ptr : P.s2d_ptr)
                               + size_t(nt32) * size_t(P.K32);

        for (int kg = int(sg_id); kg < int(P.K32); kg += 8) {
            const uchar sc = sb[kg];
            const uint ku  = uint(kg) * 4u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            {
                const uint4 wa = wr[kg * 2];
                const float4 w0 = p4_decode_fp8_x4_raw_f32(wa.x);
                const float4 w1 = p4_decode_fp8_x4_raw_f32(wa.y);
                const float4 w2 = p4_decode_fp8_x4_raw_f32(wa.z);
                const float4 w3 = p4_decode_fp8_x4_raw_f32(wa.w);
                {
                    const uint4 x0 = X0[ku], x1 = X0[ku + 1u];
                    d0 = p4_dot4_exact(w0, float4(as_type<bfloat4>(x0.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x0.zw)))
                       + p4_dot4_exact(w2, float4(as_type<bfloat4>(x1.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x1.zw)));
                }
                if (bn >= 2u) {
                    const uint4 x0 = X1[ku], x1 = X1[ku + 1u];
                    d1 = p4_dot4_exact(w0, float4(as_type<bfloat4>(x0.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x0.zw)))
                       + p4_dot4_exact(w2, float4(as_type<bfloat4>(x1.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x1.zw)));
                }
                if (bn >= 3u) {
                    const uint4 x0 = X2[ku], x1 = X2[ku + 1u];
                    d2 = p4_dot4_exact(w0, float4(as_type<bfloat4>(x0.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x0.zw)))
                       + p4_dot4_exact(w2, float4(as_type<bfloat4>(x1.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x1.zw)));
                }
                if (bn >= 4u) {
                    const uint4 x0 = X3[ku], x1 = X3[ku + 1u];
                    d3 = p4_dot4_exact(w0, float4(as_type<bfloat4>(x0.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x0.zw)))
                       + p4_dot4_exact(w2, float4(as_type<bfloat4>(x1.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x1.zw)));
                }
            }
            {
                const uint4 wb = wr[kg * 2 + 1];
                const float4 w0 = p4_decode_fp8_x4_raw_f32(wb.x);
                const float4 w1 = p4_decode_fp8_x4_raw_f32(wb.y);
                const float4 w2 = p4_decode_fp8_x4_raw_f32(wb.z);
                const float4 w3 = p4_decode_fp8_x4_raw_f32(wb.w);
                {
                    const uint4 x2 = X0[ku + 2u], x3 = X0[ku + 3u];
                    d0 += p4_dot4_exact(w0, float4(as_type<bfloat4>(x2.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot4_exact(w2, float4(as_type<bfloat4>(x3.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x3.zw)));
                }
                if (bn >= 2u) {
                    const uint4 x2 = X1[ku + 2u], x3 = X1[ku + 3u];
                    d1 += p4_dot4_exact(w0, float4(as_type<bfloat4>(x2.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot4_exact(w2, float4(as_type<bfloat4>(x3.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x3.zw)));
                }
                if (bn >= 3u) {
                    const uint4 x2 = X2[ku + 2u], x3 = X2[ku + 3u];
                    d2 += p4_dot4_exact(w0, float4(as_type<bfloat4>(x2.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot4_exact(w2, float4(as_type<bfloat4>(x3.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x3.zw)));
                }
                if (bn >= 4u) {
                    const uint4 x2 = X3[ku + 2u], x3 = X3[ku + 3u];
                    d3 += p4_dot4_exact(w0, float4(as_type<bfloat4>(x2.xy))) + p4_dot4_exact(w1, float4(as_type<bfloat4>(x2.zw)))
                        + p4_dot4_exact(w2, float4(as_type<bfloat4>(x3.xy))) + p4_dot4_exact(w3, float4(as_type<bfloat4>(x3.zw)));
                }
            }
            acc0 = p4_fma_ue8m0_safe(d0, sc, acc0);
            if (bn >= 2u) acc1 = p4_fma_ue8m0_safe(d1, sc, acc1);
            if (bn >= 3u) acc2 = p4_fma_ue8m0_safe(d2, sc, acc2);
            if (bn >= 4u) acc3 = p4_fma_ue8m0_safe(d3, sc, acc3);
        }
    }

    threadgroup float red[4][8][32];
    red[0][sg_id][lane] = acc0;
    red[1][sg_id][lane] = acc1;
    red[2][sg_id][lane] = acc2;
    red[3][sg_id][lane] = acc3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (valid_row && sg_id == 0u) {
        const float s0 = red[0][0][lane]+red[0][1][lane]+red[0][2][lane]+red[0][3][lane]+red[0][4][lane]+red[0][5][lane]+red[0][6][lane]+red[0][7][lane];
        const float s1 = red[1][0][lane]+red[1][1][lane]+red[1][2][lane]+red[1][3][lane]+red[1][4][lane]+red[1][5][lane]+red[1][6][lane]+red[1][7][lane];
        const float s2 = red[2][0][lane]+red[2][1][lane]+red[2][2][lane]+red[2][3][lane]+red[2][4][lane]+red[2][5][lane]+red[2][6][lane]+red[2][7][lane];
        const float s3 = red[3][0][lane]+red[3][1][lane]+red[3][2][lane]+red[3][3][lane]+red[3][4][lane]+red[3][5][lane]+red[3][6][lane]+red[3][7][lane];
        if (P.y2_ptr != 0ull) {
            if (use_second) {
                const uint n2 = P.N - P.N1;
                device bfloat* Y2 = reinterpret_cast<device bfloat*>(P.y2_ptr);
                Y2[size_t(b0 + 0u) * n2 + loc_row] = bfloat(s0);
                if (bn >= 2u) Y2[size_t(b0 + 1u) * n2 + loc_row] = bfloat(s1);
                if (bn >= 3u) Y2[size_t(b0 + 2u) * n2 + loc_row] = bfloat(s2);
                if (bn >= 4u) Y2[size_t(b0 + 3u) * n2 + loc_row] = bfloat(s3);
            } else {
                device bfloat* Y1 = reinterpret_cast<device bfloat*>(P.y_ptr);
                Y1[size_t(b0 + 0u) * P.N1 + row] = bfloat(s0);
                if (bn >= 2u) Y1[size_t(b0 + 1u) * P.N1 + row] = bfloat(s1);
                if (bn >= 3u) Y1[size_t(b0 + 2u) * P.N1 + row] = bfloat(s2);
                if (bn >= 4u) Y1[size_t(b0 + 3u) * P.N1 + row] = bfloat(s3);
            }
        } else {
            device bfloat* Y = reinterpret_cast<device bfloat*>(P.y_ptr);
            Y[size_t(b0 + 0u) * P.N + row] = bfloat(s0);
            if (bn >= 2u) Y[size_t(b0 + 1u) * P.N + row] = bfloat(s1);
            if (bn >= 3u) Y[size_t(b0 + 2u) * P.N + row] = bfloat(s2);
            if (bn >= 4u) Y[size_t(b0 + 3u) * P.N + row] = bfloat(s3);
        }
    }
}

// UP1-P06: BN=64, BK=32 (8,192 B TGMem -> 4 TGs/core) + 4-way load_w SWAR decode
template <bool SPLIT_K, bool GUARD_M>
static inline void p4_run_dense_bm32_bn64_bk32_8k(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BM = 32, BN = 64, BK = 32;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 2048;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0  = int(sk * P.K_chunk);
    const int k1  = k0 + int(P.K_chunk);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    const bool use_second = (P.b2_ptr != 0ull) && (n0 >= P.N1);
    const uint n_loc_base = use_second ? (n0 - P.N1) : n0;

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint2* B_u2  = reinterpret_cast<const device uint2*>(use_second ? P.b2_ptr : P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(use_second ? P.bs2d_2_ptr : P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_in = tid >> 2;
    const uint k_q  = tid & 3u;
    const uint K8   = P.K >> 3;
    const uint K32  = P.K >> 5;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uint kg = uint(k >> 5);
        const uint k8 = uint(k >> 3) + k_q;
        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(Wdst);
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint rn = r_in + pass * 32u;
            const uint n_glob = n_loc_base + rn;
            if (n0 + rn < P.N) {
                const uint sc = uint(Bs_dev[size_t(n_glob >> 5) * size_t(K32) + kg]);
                const uint2 pk = B_u2[size_t(n_glob) * size_t(K8) + k8];
                const uint2 lo = v41_swar_e4m3_x4_to_bf16_u2(pk.x, sc);
                const uint2 hi = v41_swar_e4m3_x4_to_bf16_u2(pk.y, sc);
                dst_u4[rn * 4u + k_q] = uint4(lo.x, lo.y, hi.x, hi.y);
            } else {
                dst_u4[rn * 4u + k_q] = uint4(0u);
            }
        }
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };

    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    if (SPLIT_K) {
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + size_t(sk) * size_t(P.M) * size_t(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(P.M)));
        if (!GUARD_M || full_m) {
            cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        } else {
            cT.store(tP.slice(int(n0), int(m0)));
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool split_out = (P.c2_ptr != 0ull);
        device bfloat* C_out = reinterpret_cast<device bfloat*>((use_second && split_out) ? P.c2_ptr : P.c_ptr);
        const size_t c_stride = split_out ? size_t(use_second ? (P.N - P.N1) : P.N1) : size_t(P.N);
        const size_t c_col0   = (use_second && split_out) ? size_t(n_loc_base) : size_t(n0);

        const uint r_sub = lane >> 4;
        const uint c4    = (lane & 15u) * 4u;
        for (uint r_base = sg_id * 2u; r_base < uint(BM); r_base += 8u) {
            const uint r = r_base + r_sub;
            if (GUARD_M && (m0 + r >= P.M)) continue;
            const threadgroup float4* src4 = reinterpret_cast<const threadgroup float4*>(tg_pool + r * 64u + c4);
            const float4 v = src4[0];
            *reinterpret_cast<device uint2*>(C_out + size_t(m0 + r) * c_stride + c_col0 + c4) =
                uint2(as_type<uint>(bfloat2(bfloat(v.x), bfloat(v.y))), as_type<uint>(bfloat2(bfloat(v.z), bfloat(v.w))));
        }
    }
}

#define P4_DEF_DENSE_8K(NAME, SK_FLAG, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[2048]; \
    p4_run_dense_bm32_bn64_bk32_8k<SK_FLAG, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_DENSE_8K(k_p4_dense_bm32_bn64_bk32_8k,        false, false)
P4_DEF_DENSE_8K(k_p4_dense_bm32_bn64_bk32_8k_skn,    true,  false)
P4_DEF_DENSE_8K(k_p4_dense_bm32_bn64_bk32_8k_gm,     false, true)
P4_DEF_DENSE_8K(k_p4_dense_bm32_bn64_bk32_8k_skn_gm, true,  true)

// UP1-P11 D4-7 A4-idxq: Fused kIndexerWqB [M, 4096] + RoPE(64..127) + FTZ-safe FP4 E2M1 g32 act_quant
template <int BM, bool GUARD_M>
static inline void p4_run_idx_wqb_rope_fp4_aq_nax(
    constant P4DenseGemmArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint2 tgid = p4_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (GUARD_M && (m0 >= P.M || n0 >= P.N)) return;

    const int k0 = 0;
    const int k1 = int(P.K);
    const bool full_m = (!GUARD_M) || (m0 + uint(BM) <= P.M);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto sA0 = tA.slice<BK, BM>(k0, int(m0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;

    auto load_w = [&](int k, threadgroup bfloat* Wdst) {
        const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
        p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (!GUARD_M || full_m) {
            auto sA = tA.slice<BK, BM>(k, int(m0));
            op.run(sA, tB, cT);
        } else {
            auto sA = tA.slice(k, int(m0));
            op.run(sA, tB, cT);
        }
    };
    load_w(k0, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int k = k0;
    for (; k + 2 * BK < k1; k += 2 * BK) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
        load_w(k + 2 * BK, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (k + BK < k1) {
        run_step(k, tB0);
        load_w(k + BK, Ws1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run_step(k + BK, tB1);
    } else if (k < k1) {
        run_step(k, tB0);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* Q = reinterpret_cast<device bfloat*>(P.c_ptr);
    const bool do_rope = (((n0 >> 6) & 1u) == 1u);
    const float fp4_floor = 6.0f * as_type<float>(0x00800000u);

    for (uint r = sg_id; r < uint(BM); r += 4u) {
        #pragma clang fp contract(off)
        const uint m = m0 + r;
        if (GUARD_M && (m >= P.M)) continue;
        device bfloat* qrow = Q + size_t(m) * size_t(P.N) + n0;
        float v0 = float(bfloat(tg_pool[r * 64u + lane]));
        float v1 = float(bfloat(tg_pool[r * 64u + 32u + lane]));
        if (do_rope) {
            const uint pos = p4_resolve_rope_pos(m, P.rope_pos_mode, P.pos_meta_ptr, P.slot_pos_ptr);
            float c0, s0, c1, s1;
            const uint pair0 = lane >> 1;
            const uint pair1 = (32u + lane) >> 1;
            p4_load_rope_cs_row(pos, m, pair0, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c0, s0);
            p4_load_rope_cs_row(pos, m, pair1, P.layer_idx, P.rope_mode, P.cos_ptr, P.sin_ptr, c1, s1);
            const float o0 = simd_shuffle_xor(v0, 1u);
            const float o1 = simd_shuffle_xor(v1, 1u);
            const bool is_odd = (lane & 1u) != 0u;
            const float a0 = is_odd ? o0 : v0;
            const float b0 = is_odd ? v0 : o0;
            const float a1 = is_odd ? o1 : v1;
            const float b1 = is_odd ? v1 : o1;
            v0 = float(bfloat(is_odd ? ((a0 * s0) + (b0 * c0)) : ((a0 * c0) - (b0 * s0))));
            v1 = float(bfloat(is_odd ? ((a1 * s1) + (b1 * c1)) : ((a1 * c1) - (b1 * s1))));
        }
        {
            const float amax = max(simd_max(fabs(v0)), fp4_floor);
            const uint32_t pb = as_type<uint32_t>(amax * (1.0f / 6.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
            const float vs = (e >= 127) ? ((v0 * 0x1p-126f) * 0.5f)
                                        : (v0 * as_type<float>(uint32_t(127 - metal::min(e, 126)) << 23));
            const uint8_t nib = v41_f32_to_fp4_e2m1(vs);
            qrow[lane] = bfloat(v41_fp4_e2m1_to_f32(nib) * sc_f);
        }
        {
            const float amax = max(simd_max(fabs(v1)), fp4_floor);
            const uint32_t pb = as_type<uint32_t>(amax * (1.0f / 6.0f));
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
            const float vs = (e >= 127) ? ((v1 * 0x1p-126f) * 0.5f)
                                        : (v1 * as_type<float>(uint32_t(127 - metal::min(e, 126)) << 23));
            const uint8_t nib = v41_f32_to_fp4_e2m1(vs);
            qrow[32u + lane] = bfloat(v41_fp4_e2m1_to_f32(nib) * sc_f);
        }
    }
}

#define P4_DEF_IDX_WQB_AQ_NAX(NAME, BM, GM_FLAG) \
kernel void NAME( \
    constant P4DenseGemmArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p4_run_idx_wqb_rope_fp4_aq_nax<BM, GM_FLAG>(P, tgid, grid, tid, sg, lane, tg_pool); \
}

P4_DEF_IDX_WQB_AQ_NAX(k_p4_idx_wqb_rope_fp4_aq_bm64_sk1,    64, false)
P4_DEF_IDX_WQB_AQ_NAX(k_p4_idx_wqb_rope_fp4_aq_bm32_sk1,    32, false)
P4_DEF_IDX_WQB_AQ_NAX(k_p4_idx_wqb_rope_fp4_aq_bm64_sk1_gm, 64, true)
P4_DEF_IDX_WQB_AQ_NAX(k_p4_idx_wqb_rope_fp4_aq_bm32_sk1_gm, 32, true)

// UP1-P10: SoA MXFP8 wo_a quantizer + BM=64 SK=1 GM SoA NAX kernel (exact 16,384 B TGMem)
static inline void p4_decode_soa_fp8_x16_to_bfloat_u4(
    uint4 fp8_u4, uchar sc_u8, thread uint4& out0, thread uint4& out1)
{
    const uint ps[4] = {fp8_u4.x, fp8_u4.y, fp8_u4.z, fp8_u4.w};
    bfloat bf[16];
    if (__builtin_expect(sc_u8 >= 10u && sc_u8 <= 246u, 1)) {
        const float sc_f = as_type<float>(uint(sc_u8 + 8u) << 23);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint p = ps[i];
            const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7))) * sc_f;
            const uint q = p >> 8;
            const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7))) * sc_f;
            bf[i * 4 + 0] = ((p & 0x7Fu) == 0x7Fu)         ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(f02.x);
            bf[i * 4 + 1] = (((p >> 8) & 0x7Fu) == 0x7Fu)  ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(f13.x);
            bf[i * 4 + 2] = (((p >> 16) & 0x7Fu) == 0x7Fu) ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(f02.y);
            bf[i * 4 + 3] = (((p >> 24) & 0x7Fu) == 0x7Fu) ? as_type<bfloat>(ushort(0x7FC0u)) : bfloat(f13.y);
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 4; ++i) {
            const uint p = ps[i];
            bf[i * 4 + 0] = v41_fp8_e4m3fn_to_bf16_scaled(uchar(p & 0xFFu), sc_u8);
            bf[i * 4 + 1] = v41_fp8_e4m3fn_to_bf16_scaled(uchar((p >> 8) & 0xFFu), sc_u8);
            bf[i * 4 + 2] = v41_fp8_e4m3fn_to_bf16_scaled(uchar((p >> 16) & 0xFFu), sc_u8);
            bf[i * 4 + 3] = v41_fp8_e4m3fn_to_bf16_scaled(uchar((p >> 24) & 0xFFu), sc_u8);
        }
    }
    out0 = uint4(
        as_type<uint>(bfloat2(bf[0],  bf[1])),  as_type<uint>(bfloat2(bf[2],  bf[3])),
        as_type<uint>(bfloat2(bf[4],  bf[5])),  as_type<uint>(bfloat2(bf[6],  bf[7])));
    out1 = uint4(
        as_type<uint>(bfloat2(bf[8],  bf[9])),  as_type<uint>(bfloat2(bf[10], bf[11])),
        as_type<uint>(bfloat2(bf[12], bf[13])), as_type<uint>(bfloat2(bf[14], bf[15])));
}

kernel void k_p4_soa_quant_woa_x(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    const uint g   = tgid.x * 4u + sg;
    const uint n_groups = P.K >> 5;
    if (row >= P.M || g >= n_groups) return;
    const device bfloat* src = reinterpret_cast<const device bfloat*>(P.a_ptr);
    device uchar* dst_fp8 = reinterpret_cast<device uchar*>(P.c_ptr);
    device uchar* dst_sc  = reinterpret_cast<device uchar*>(p4_get_a_sc_ptr(P));
    const size_t idx = size_t(row) * size_t(P.K) + size_t(g) * 32u + size_t(lane);
    const float v = float(src[idx]);
    const float amax = max(simd_max(abs(v)), 1e-4f);
    const uchar sc_u8 = uchar(v41_act_scale_exp(amax) + 127);
    dst_fp8[idx] = v41_f32_to_fp8_e4m3fn_canon_zero(v, sc_u8);
    if (lane == 0u) {
        dst_sc[size_t(row) * size_t(n_groups) + size_t(g)] = sc_u8;
    }
}

kernel void k_p4_woa_bm64_sk1_gm_soa(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint3 tgid3 [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sg_id [[simdgroup_index_in_threadgroup]],
    uint  lane  [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    alignas(16) threadgroup bfloat ws_pool[8192]; // Exact 16,384 B
    threadgroup bfloat* Ws0 = ws_pool;
    threadgroup bfloat* Ws1 = ws_pool + 2048;
    threadgroup bfloat* As0 = ws_pool + 4096;
    threadgroup bfloat* As1 = ws_pool + 6144;

    const uint grp = tgid3.x >> 4;
    const uint2 loc_swz = p4_swizzle_tgid(uint2(tgid3.x & 15u, tgid3.y), uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), 8u);
    const uint n0  = (grp * 16u + loc_swz.x) * 64u;
    const uint m0  = loc_swz.y * uint(BM);
    if (m0 >= P.M || n0 >= P.N) return;

    const device uchar* X_fp8 = reinterpret_cast<const device uchar*>(P.a_ptr) + size_t(grp) * 4096u;
    const uint64_t sc_addr = p4_get_a_sc_ptr(P);
    const device uchar* X_sc  = reinterpret_cast<const device uchar*>(sc_addr) + size_t(grp) * 128u;
    const device uint*  W_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA0 = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(As0, extents<int, BK, BM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(As1, extents<int, BK, BM>());
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto cT  = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc   = tid >> 1;
    const uint h_k     = tid & 1u;
    const uint n_glob  = n0 + r_loc;
    const uint nb_glob = n_glob >> 5;
    constexpr uint kSteps = 4096u / uint(BK);

    auto load_wa = [&](uint step, threadgroup bfloat* Wdst, threadgroup bfloat* Adst) {
        const uint k = step * uint(BK);
        const uchar w_sc = S_dev[size_t(nb_glob) * 128u + size_t(step)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            W_dev + size_t(n_glob) * 1024u + size_t(k >> 2) + size_t(h_k * 4u));
        threadgroup bfloat* wdst = Wdst + r_loc * 32u + h_k * 16u;
        uint4 wo0, wo1;
        p4_decode_soa_fp8_x16_to_bfloat_u4(bp[0], w_sc, wo0, wo1);
        threadgroup uint4* wd_u4 = reinterpret_cast<threadgroup uint4*>(wdst);
        wd_u4[0] = wo0;
        wd_u4[1] = wo1;

        threadgroup uint4* ad_u4 = reinterpret_cast<threadgroup uint4*>(Adst + r_loc * 32u + h_k * 16u);
        if (m0 + r_loc < P.M) {
            const uint m_glob = m0 + r_loc;
            const uint4 fp8_u4 = *reinterpret_cast<const device uint4*>(
                X_fp8 + size_t(m_glob) * 32768u + size_t(k) + size_t(h_k * 16u));
            const uchar x_sc = X_sc[size_t(m_glob) * 1024u + size_t(step)];
            uint4 ao0, ao1;
            p4_decode_soa_fp8_x16_to_bfloat_u4(fp8_u4, x_sc, ao0, ao1);
            ad_u4[0] = ao0;
            ad_u4[1] = ao1;
        } else {
            ad_u4[0] = uint4(0u);
            ad_u4[1] = uint4(0u);
        }
    };

    load_wa(0u, Ws0, As0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_wa(s + 1u, (buf == 0) ? Ws1 : Ws0, (buf == 0) ? As1 : As0);
        }
        if (buf == 0) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    threadgroup float* tg_buf = reinterpret_cast<threadgroup float*>(ws_pool);
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_buf, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* Yq = reinterpret_cast<device bfloat*>(P.c_ptr);
    for (uint r = sg_id; r < uint(BM); r += 4u) {
        if (m0 + r >= P.M) continue;
        const float v0 = float(bfloat(tg_buf[r * 64u + lane]));
        const int e0 = p4_act_scale_exp(max(simd_max(abs(v0)), 1e-4f));
        Yq[size_t(m0 + r) * 8192u + n0 + lane] = p4_act_quant_bf16_exp(v0, e0);

        const float v1 = float(bfloat(tg_buf[r * 64u + 32u + lane]));
        const int e1 = p4_act_scale_exp(max(simd_max(abs(v1)), 1e-4f));
        Yq[size_t(m0 + r) * 8192u + n0 + 32u + lane] = p4_act_quant_bf16_exp(v1, e1);
    }
}

// UP1-P07: Lock-Free 160-TG Static Stream-K (Exact O(1) Dense Bijection)
static inline uint p4_streamk_gcd(uint a, uint b) {
    while (b != 0u) { uint t = a % b; a = b; b = t; }
    return a;
}

static inline uint p4_streamk_exact_slot(uint tg, uint tid, uint k0, uint P_tiles, uint T_tgs) {
    const uint g = p4_streamk_gcd(P_tiles, T_tgs);
    const uint Pg = P_tiles / g;
    const uint Tg = T_tgs / g;
    if (k0 == 0u) {
        const uint n_shared = (tid + Pg - 1u) / Pg;
        const uint n_tg = (tid * Tg + Pg - 1u) / Pg;
        return tid + n_tg - n_shared;
    }
    const uint n_shared = (tid / Pg) + 1u;
    return (tid + 1u) + tg - n_shared;
}

kernel void k_p4_streamk_dense_bm32(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    const uint T = P.streamk_tgs;
    const uint P_tiles = P.streamk_p_tiles;
    const uint K_tiles = P.streamk_k_tiles;
    if (tg_id >= T || P_tiles == 0u || K_tiles == 0u) return;

    const ulong total_iters = ulong(P_tiles) * ulong(K_tiles);
    const uint it_start = uint((ulong(tg_id) * total_iters) / ulong(T));
    const uint it_end   = uint((ulong(tg_id + 1u) * total_iters) / ulong(T));
    if (it_start >= it_end) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup float tg_pool[4096];
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint n_tiles_x = (P.N + uint(BN) - 1u) / uint(BN);
    const bool dual_w = (P.b2_ptr != 0ull);
    const uint n1_tiles = dual_w ? (P.N1 / uint(BN)) : n_tiles_x;
    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const uint r_loc = tid >> 1;
    const uint h_k   = tid & 1u;

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    device float* PartBase = reinterpret_cast<device float*>(P.part_ptr);

    uint it = it_start;
    while (it < it_end) {
        const uint tile_id = it / K_tiles;
        const uint tile_end_it = (tile_id + 1u) * K_tiles;
        const uint run_end = min(it_end, tile_end_it);
        const uint k0_t = it - tile_id * K_tiles;
        const uint k1_t = run_end - tile_id * K_tiles;
        const uint m0 = (tile_id / n_tiles_x) * uint(BM);
        const uint tx = tile_id % n_tiles_x;
        const bool use_second = dual_w && (tx >= n1_tiles);
        const uint n_loc_base = (use_second ? (tx - n1_tiles) : tx) * uint(BN);
        const device uint*  B_dev  = reinterpret_cast<const device uint*>(use_second ? P.b2_ptr : P.b_ptr);
        const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(use_second ? P.bs2d_2_ptr : P.bs2d_ptr);
        const uint n_glob  = n_loc_base + r_loc;
        const uint nb_glob = n_glob >> 5;

        auto sA0 = tA.slice<BK, BM>(int(k0_t * 64u), int(m0));
        auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        auto load_w = [&](int k, threadgroup bfloat* Wdst) {
            const uchar sc = Bs_dev[size_t(nb_glob) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                B_dev + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        };

        const int k0 = int(k0_t * 64u);
        const int k1 = int(k1_t * 64u);
        const bool full_m = (m0 + uint(BM) <= P.M);
        load_w(k0, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (int k = k0; k < k1; k += BK) {
            if (k + BK < k1) load_w(k + BK, (buf == 0) ? Ws1 : Ws0);
            if (full_m) {
                auto sA = tA.slice<BK, BM>(k, int(m0));
                if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            } else {
                auto sA = tA.slice(k, int(m0));
                if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }

        const uint slot = p4_streamk_exact_slot(tg_id, tile_id, k0_t, P_tiles, T);
        device float* seg = PartBase + size_t(slot) * size_t(BM * BN);
        auto tP = tensor<device float, extents<int, BN, BM>, tensor_inline>(seg, extents<int, BN, BM>());
        cT.store(tP);
        it = run_end;
    }
}

kernel void k_p4_streamk_fixup_bf16(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint tile_id [[threadgroup_position_in_grid]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]])
{
    constexpr uint BM = 32u, BN = 64u;
    const uint P_tiles = P.streamk_p_tiles;
    const uint K_tiles = P.streamk_k_tiles;
    const uint T = P.streamk_tgs;
    if (tile_id >= P_tiles || K_tiles == 0u || T == 0u) return;

    const uint g = p4_streamk_gcd(P_tiles, T);
    const uint Pg = P_tiles / g;
    const uint Tg = T / g;
    const uint s_lo = tile_id + (tile_id * Tg + Pg - 1u) / Pg - (tile_id + Pg - 1u) / Pg;
    const uint next_tid = tile_id + 1u;
    const uint s_hi = next_tid + (next_tid * Tg + Pg - 1u) / Pg - (next_tid + Pg - 1u) / Pg;

    const uint n_tiles_x = (P.N + BN - 1u) / BN;
    const uint m0 = (tile_id / n_tiles_x) * BM;
    const uint n0 = (tile_id % n_tiles_x) * BN;
    const bool split_out = (P.c2_ptr != 0ull);
    const size_t n_f4  = size_t(P.N) >> 2;
    const size_t n1_f4 = size_t(P.N1) >> 2;
    const size_t n2_f4 = n_f4 - n1_f4;
    const device float4* Part4 = reinterpret_cast<const device float4*>(P.part_ptr);

    for (uint r = sg_id; r < BM; r += 8u) {
        const uint m = m0 + r;
        if (m >= P.M) continue;
        if (lane < 16u) {
            const size_t seg_off = size_t(r) * 16u + size_t(lane);
            float4 acc = Part4[size_t(s_lo) * (BM * 16u) + seg_off];
            for (uint s = s_lo + 1u; s < s_hi; ++s) {
                acc += Part4[size_t(s) * (BM * 16u) + seg_off];
            }
            const size_t col_f4 = (size_t(n0) >> 2) + size_t(lane);
            if (!split_out) {
                reinterpret_cast<device bfloat4*>(P.c_ptr)[size_t(m) * n_f4 + col_f4] = bfloat4(acc);
            } else if (col_f4 < n1_f4) {
                reinterpret_cast<device bfloat4*>(P.c_ptr)[size_t(m) * n1_f4 + col_f4] = bfloat4(acc);
            } else {
                reinterpret_cast<device bfloat4*>(P.c2_ptr)[size_t(m) * n2_f4 + (col_f4 - n1_f4)] = bfloat4(acc);
            }
        }
    }
}

kernel void k_p4_streamk_swiglu_bm32(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    constexpr int BM = 32, BN = 64, BK = 64;
    const uint T = P.streamk_tgs;
    const uint P_tiles = P.streamk_p_tiles;
    const uint K_tiles = P.streamk_k_tiles;
    if (tg_id >= T || P_tiles == 0u || K_tiles == 0u) return;

    const ulong total_iters = ulong(P_tiles) * ulong(K_tiles);
    const uint it_start = uint((ulong(tg_id) * total_iters) / ulong(T));
    const uint it_end   = uint((ulong(tg_id + 1u) * total_iters) / ulong(T));
    if (it_start >= it_end) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup float tg_pool[4096];
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint n_tiles_x = (P.N1 + 31u) / 32u;
    const int K_u32 = int(P.K >> 2);
    const int K32   = int(P.K >> 5);
    const uint r_loc = tid >> 1;
    const uint h_k   = tid & 1u;
    const bool is_w3 = (r_loc >= 32u);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  W1_dev = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* S1_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);
    const device uint*  W3_dev = reinterpret_cast<const device uint*>(P.b2_ptr);
    const device uchar* S3_dev = reinterpret_cast<const device uchar*>(P.bs2d_2_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    device float* PartBase = reinterpret_cast<device float*>(P.part_ptr);

    uint it = it_start;
    while (it < it_end) {
        const uint tile_id = it / K_tiles;
        const uint tile_end_it = (tile_id + 1u) * K_tiles;
        const uint run_end = min(it_end, tile_end_it);
        const uint k0_t = it - tile_id * K_tiles;
        const uint k1_t = run_end - tile_id * K_tiles;
        const uint m0 = (tile_id / n_tiles_x) * uint(BM);
        const uint n32_tile = tile_id % n_tiles_x;
        const uint n_glob = n32_tile * 32u + (r_loc & 31u);

        auto sA0 = tA.slice<BK, BM>(int(k0_t * 64u), int(m0));
        auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        auto load_w = [&](int k, threadgroup bfloat* Wdst) {
            const uchar sc = (is_w3 ? S3_dev : S1_dev)[size_t(n32_tile) * size_t(K32) + size_t(k >> 5) + size_t(h_k)];
            const device uint4* bp = reinterpret_cast<const device uint4*>(
                (is_w3 ? W3_dev : W1_dev) + size_t(n_glob) * size_t(K_u32) + size_t(k >> 2) + size_t(h_k * 8u));
            p4_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
        };

        const int k0 = int(k0_t * 64u);
        const int k1 = int(k1_t * 64u);
        const bool full_m = (m0 + uint(BM) <= P.M);
        load_w(k0, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (int k = k0; k < k1; k += BK) {
            if (k + BK < k1) load_w(k + BK, (buf == 0) ? Ws1 : Ws0);
            if (full_m) {
                auto sA = tA.slice<BK, BM>(k, int(m0));
                if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            } else {
                auto sA = tA.slice(k, int(m0));
                if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }

        const uint slot = p4_streamk_exact_slot(tg_id, tile_id, k0_t, P_tiles, T);
        device float* seg = PartBase + size_t(slot) * size_t(BM * BN);
        auto tP = tensor<device float, extents<int, BN, BM>, tensor_inline>(seg, extents<int, BN, BM>());
        cT.store(tP);
        it = run_end;
    }
}

kernel void k_p4_streamk_fixup_swiglu_aq(
    constant P4DenseGemmArgs& P [[buffer(0)]],
    uint tile_id [[threadgroup_position_in_grid]],
    uint sg_id   [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]])
{
    constexpr uint BM = 32u, BN = 64u;
    const uint P_tiles = P.streamk_p_tiles;
    const uint K_tiles = P.streamk_k_tiles;
    const uint T = P.streamk_tgs;
    if (tile_id >= P_tiles || K_tiles == 0u || T == 0u) return;

    const uint g = p4_streamk_gcd(P_tiles, T);
    const uint Pg = P_tiles / g;
    const uint Tg = T / g;
    const uint s_lo = tile_id + (tile_id * Tg + Pg - 1u) / Pg - (tile_id + Pg - 1u) / Pg;
    const uint next_tid = tile_id + 1u;
    const uint s_hi = next_tid + (next_tid * Tg + Pg - 1u) / Pg - (next_tid + Pg - 1u) / Pg;

    const uint n_tiles_x = (P.N1 + 31u) / 32u;
    const uint m0 = (tile_id / n_tiles_x) * BM;
    const uint n32 = tile_id % n_tiles_x;
    const uint n0 = n32 * 32u;
    const float lim = P.swiglu_limit;
    const device float* Part = reinterpret_cast<const device float*>(P.part_ptr);
    device bfloat* Hq = reinterpret_cast<device bfloat*>(P.c_ptr);

    for (uint r = sg_id; r < BM; r += 8u) {
        const uint m = m0 + r;
        if (m >= P.M) continue;
        const size_t seg_row = size_t(r) * BN;
        float g_acc = 0.0f, u_acc = 0.0f;
        for (uint s = s_lo; s < s_hi; ++s) {
            g_acc += Part[size_t(s) * (BM * BN) + seg_row + lane];
            u_acc += Part[size_t(s) * (BM * BN) + seg_row + 32u + lane];
        }
        const float gv = min(float(bfloat(g_acc)), lim);
        const float uv = clamp(float(bfloat(u_acc)), -lim, lim);
        const float hv = float(bfloat((gv / (1.0f + metal::precise::exp(-gv))) * uv));
        const float sc = p4_act_scale_fn(max(simd_max(abs(hv)), 1e-4f));
        Hq[size_t(m) * size_t(P.N1) + n0 + lane] = p4_act_quant_bf16(hv, sc);
    }
}
