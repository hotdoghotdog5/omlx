// SPDX-License-Identifier: MIT
// Pillar 3: C4 [113..128] Default / B2 2-Bit {119..122} Post-K-Loop Delta CSR
// Swizzled MXFP4 MoE & Concurrent MTL4 Specialized PSOs (Metal 4.1 / MTLLanguageVersion4_1).
//
// Invariants enforced:
//   - Single-source-of-truth ABI via ../moe/moe_c4_b2_pack.h -> ../include/v41_metal41_abi.h
//   - Overflow-safe *16384-first / metal::ldexp FP4 & *256-first / metal::ldexp FP8 decoders
//   - Strict float accumulators (ml-explore/mlx#4603) + matmul2d mode::multiply_accumulate
//   - Upper-only gate = min(bf16(g), 10.0), symmetric up = clamp(bf16(u), -10.0, 10.0)
//   - Per-expert bf16 rounding before W2 top-6 combine (decode_moe.py:758/918/933/945)
//   - Zero-CPU-sync GPU counting-sort + 3-regime barrier-free concurrent MTL4 PSOs
//   - MR4 (m<=4, unrolled 4 scalars, BN=32 dual-half W2_mr4) + BM=16/32/48/64 NAX (NO reg8!)

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "../moe/moe_c4_b2_pack.h"
#include "../moe/tb3_moe_q3_g64.h"
#include "../moe/moe_tb2_pack.h"
#include "../include/v41_ocp_mx_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. OVERFLOW-SAFE DECODERS, EXACT SWIGLU, & GROUP-32 ACT_QUANT HELPERS
// ============================================================================

// Vectorized overflow-safe FP4 E2M1 x8 -> 2x bfloat4 (compile-time FAST_SC -> ZERO runtime branch, ZERO ldexp):
//   - FAST_SC == true  (sc_u8 guaranteed in [1..238], C4 base<=223 & all B2): 1 pure power-of-2 multiply!
//   - FAST_SC == false (any sc_u8 in [0..254], incl. sc==0 & sc==252): branchless 2-step normal split e1+e2 = sc_u8+141.
template <bool FAST_SC>
static inline void decode_fp4_x8_vec_safe(uint p, uint sc_u8, thread bfloat4& out0, thread bfloat4& out1) {
    float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
    const uint p1 = p >> 4;
    float2 f1 = float2(as_type<half2>(((p1 & 0x00080008u) << 12) | ((p1 & 0x00070007u) << 9)));
    const uint p2 = p >> 8;
    float2 f2 = float2(as_type<half2>(((p2 & 0x00080008u) << 12) | ((p2 & 0x00070007u) << 9)));
    const uint p3 = p >> 12;
    float2 f3 = float2(as_type<half2>(((p3 & 0x00080008u) << 12) | ((p3 & 0x00070007u) << 9)));
    if (FAST_SC) {
        const float sc14 = as_type<float>((sc_u8 + 14u) << 23);
        f0 *= sc14; f1 *= sc14; f2 *= sc14; f3 *= sc14;
    } else {
        const uint sum = sc_u8 + 141u;
        const uint e1  = sum >> 1;
        const uint e2  = sum - e1;
        const float s1 = as_type<float>(e1 << 23);
        const float s2 = as_type<float>(e2 << 23);
        f0 = (f0 * s1) * s2;
        f1 = (f1 * s1) * s2;
        f2 = (f2 * s1) * s2;
        f3 = (f3 * s1) * s2;
    }
    out0 = bfloat4(bfloat(f0.x), bfloat(f1.x), bfloat(f2.x), bfloat(f3.x));
    out1 = bfloat4(bfloat(f0.y), bfloat(f1.y), bfloat(f2.y), bfloat(f3.y));
}

// Unscaled raw E2M1 (divided by 2^14) dot product with 8 bfloat activations (accumulated in float)
static inline float dot_fp4_x8_raw(uint p, float4 x0, float4 x1) {
    const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
    const uint p1 = p >> 4;
    const float2 f1 = float2(as_type<half2>(((p1 & 0x00080008u) << 12) | ((p1 & 0x00070007u) << 9)));
    const uint p2 = p >> 8;
    const float2 f2 = float2(as_type<half2>(((p2 & 0x00080008u) << 12) | ((p2 & 0x00070007u) << 9)));
    const uint p3 = p >> 12;
    const float2 f3 = float2(as_type<half2>(((p3 & 0x00080008u) << 12) | ((p3 & 0x00070007u) << 9)));
    float s = f0.x * x0.x + f1.x * x0.y + f2.x * x0.z + f3.x * x0.w;
    s = fma(f0.y, x1.x, s);
    s = fma(f1.y, x1.y, s);
    s = fma(f2.y, x1.z, s);
    s = fma(f3.y, x1.w, s);
    return s;
}

static inline float dot_fp4_group32_raw(uint4 wv, uint4 x0, uint4 x1, uint4 x2, uint4 x3) {
    float d = dot_fp4_x8_raw(wv.x, float4(as_type<bfloat4>(x0.xy)), float4(as_type<bfloat4>(x0.zw)));
    d += dot_fp4_x8_raw(wv.y, float4(as_type<bfloat4>(x1.xy)), float4(as_type<bfloat4>(x1.zw)));
    d += dot_fp4_x8_raw(wv.z, float4(as_type<bfloat4>(x2.xy)), float4(as_type<bfloat4>(x2.zw)));
    d += dot_fp4_x8_raw(wv.w, float4(as_type<bfloat4>(x3.xy)), float4(as_type<bfloat4>(x3.zw)));
    return d;
}

// Overflow-safe, branchless FP4 group-32 dot scaling for ALL sc_u8 in [0..254]:
//   - True scale on d_raw is 2^(sc_u8 - 113).
//   - FAST_SC == true (compile-time, sc_u8 in [1..238]): 1 pure power-of-2 multiply, ZERO branch!
//   - FAST_SC == false (compile-time, any sc_u8 in [0..254]): branchless split e1+e2 = sc_u8+141
//     where e1 in [70..197], e2 in [71..198] (ALWAYS normal FP32 -> zero Inf at sc==252, zero FTZ at sc==0!).
template <bool FAST_SC>
static inline float scale_fp4_dot_safe(float d_raw, uint sc_u8) {
    if (FAST_SC) {
        return d_raw * as_type<float>((sc_u8 + 14u) << 23);
    }
    const uint sum = sc_u8 + 141u;
    const uint e1  = sum >> 1;
    const uint e2  = sum - e1;
    return (d_raw * as_type<float>(e1 << 23)) * as_type<float>(e2 << 23);
}

// Overflow-safe B2 Post-K-Loop Delta correction using runtime b2_base (c4_base_w13 / c4_base_w2).
// Cancel def_term from acc FIRST so tiny true_term (e.g. sc_true==0 -> 2^-127 << 2^-8) is never absorbed!
static inline float apply_b2_delta(float acc, float d_raw, uchar sc_true, uint b2_base) {
    const float true_term = scale_fp4_dot_safe<false>(d_raw, uint(sc_true));
    const float def_term  = scale_fp4_dot_safe<false>(d_raw, b2_base);
    return (acc - def_term) + true_term;
}

static inline float apply_b2_delta_base(float acc, float d_raw, uchar sc_true, uint sc_base) {
    return apply_b2_delta(acc, d_raw, sc_true, sc_base);
}

template <int BASE_MODE> // 0=fixed base_floor, 1=base_nt (2 b/nt W13), 2=base_r (2 b/row)
static inline uint resolve_b2_base_w13(const device uchar* tbl, uint nt_id, uint is_w3, uint rg, uint base_floor) {
    if (BASE_MODE == 1 && tbl != nullptr) return p3_b2_load_base_nt_w13(tbl, nt_id, is_w3, base_floor);
    if (BASE_MODE == 2 && tbl != nullptr) return p3_b2_load_base_row(tbl, rg, base_floor);
    return base_floor;
}

template <int BASE_MODE> // 0=fixed base_floor, 1=base_nt (1 b/nt W2), 2=base_r (2 b/row)
static inline uint resolve_b2_base_w2(const device uchar* tbl, uint nt_id, uint rg, uint base_floor) {
    if (BASE_MODE == 1 && tbl != nullptr) return p3_b2_load_base_nt_w2(tbl, nt_id, base_floor);
    if (BASE_MODE == 2 && tbl != nullptr) return p3_b2_load_base_row(tbl, rg, base_floor);
    return base_floor;
}

// Dual-format B2 escape reader: supports BOTH O3B-P6 14S2 2-level Sparse Expert-to-Row Directory
// (B2SparseDirHeader, magic kP3B2SparseDirMagic = 0x32533431u) AND legacy 14B2 dense CSR
// (B2DeltaCsrHeader, magic kP3B2CsrMagic = 0x32423431u), with 0 B AGX3 register spill.
static inline bool b2_nt_has_escape(const device uchar* csr_base, uint nt_id, thread uint& out_magic) {
    const uint magic = *reinterpret_cast<const device uint*>(csr_base);
    out_magic = magic;
    const uint bm_off = (magic == kP3B2SparseDirMagic)
        ? reinterpret_cast<const device B2SparseDirHeader*>(csr_base)->nt_bitmap_byte_off
        : reinterpret_cast<const device B2DeltaCsrHeader*>(csr_base)->nt_bitmap_byte_off;
    const device uint* nt_has_esc = reinterpret_cast<const device uint*>(csr_base + bm_off);
    return (((nt_has_esc[nt_id >> 5u] >> (nt_id & 31u)) & 1u) != 0u);
}

static inline void b2_row_escape_range(
    const device uchar* csr_base,
    uint magic,
    uint e,
    uint rg,
    thread uint& out_i0,
    thread uint& out_i1,
    const device ushort* thread& out_row_val)
{
    if (magic == kP3B2SparseDirMagic) {
        const device B2SparseDirHeader* sh = reinterpret_cast<const device B2SparseDirHeader*>(csr_base);
        const device uint* exp_off = reinterpret_cast<const device uint*>(csr_base + sh->exp_off_byte_off);
        const device B2SparseRowEntry* ents = reinterpret_cast<const device B2SparseRowEntry*>(csr_base + sh->row_ent_byte_off);
        out_row_val = reinterpret_cast<const device ushort*>(csr_base + sh->row_val_byte_off);
        uint lo = exp_off[e];
        uint hi = exp_off[e + 1u];
        while (lo < hi) {
            const uint mid = lo + ((hi - lo) >> 1u);
            const uint rid = ents[mid].row_id;
            if (rid == rg) {
                const uint oc = ents[mid].esc_off_cnt;
                out_i0 = oc & 0xFFFFFFu;
                out_i1 = out_i0 + (oc >> 24u);
                return;
            }
            if (rid < rg) lo = mid + 1u; else hi = mid;
        }
        out_i0 = 0u;
        out_i1 = 0u;
    } else {
        const device B2DeltaCsrHeader* hdr = reinterpret_cast<const device B2DeltaCsrHeader*>(csr_base);
        const device uint* row_off = reinterpret_cast<const device uint*>(csr_base + hdr->row_off_byte_off);
        out_row_val = reinterpret_cast<const device ushort*>(csr_base + hdr->row_val_byte_off);
        out_i0 = row_off[rg];
        out_i1 = row_off[rg + 1u];
    }
}

// ============================================================================
// NP-10 Register-Bitmap M2_O1 Helpers (O(1) TidMask + popcount + u8)
// Contiguous blob pointed to by w13_b2_csr_ptr / w2_b2_csr_ptr (0 B ABI growth!)
// ============================================================================
struct RegBmBlobPtrs {
    const device uint4* nt_step_hdr;
    const device uint*  hit_esc_base;
    const device uint4* hit_tid_mask;
    const device uchar* esc_u8;
};

static inline RegBmBlobPtrs load_regbm_blob_ptrs(const device uchar* blob_base) {
    const device MoeRegBmM2O1Header* h = reinterpret_cast<const device MoeRegBmM2O1Header*>(blob_base);
    RegBmBlobPtrs p;
    p.nt_step_hdr  = reinterpret_cast<const device uint4*>(blob_base + h->nt_step_hdr_byte_off);
    p.hit_esc_base = reinterpret_cast<const device uint*>(blob_base + h->hit_esc_base_byte_off);
    p.hit_tid_mask = reinterpret_cast<const device uint4*>(blob_base + h->hit_tid_mask_byte_off);
    p.esc_u8       = blob_base + h->esc_u8_byte_off;
    return p;
}

static inline uint popcount_below_128(uint4 mask, uint idx) {
    const uint word = idx >> 5u;
    const uint bit  = idx & 31u;
    const uint lo_mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
    uint c = 0u;
    if (word > 0u) c += popcount(mask.x);
    if (word > 1u) c += popcount(mask.y);
    if (word > 2u) c += popcount(mask.z);
    const uint w = (word == 0u) ? mask.x : ((word == 1u) ? mask.y : ((word == 2u) ? mask.z : mask.w));
    return c + popcount(w & lo_mask);
}

static inline bool test_bit_128(uint4 mask, uint idx) {
    const uint word = idx >> 5u;
    const uint bit  = idx & 31u;
    const uint w = (word == 0u) ? mask.x : ((word == 1u) ? mask.y : ((word == 2u) ? mask.z : mask.w));
    return ((w >> bit) & 1u) != 0u;
}

static inline uint regbm_hit_rank(uint bm0, uint bm1, uint bm2, uint step64) {
    const uint word = step64 >> 5u;
    const uint bit  = step64 & 31u;
    const uint lo_mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
    if (word == 0u) return popcount(bm0 & lo_mask);
    if (word == 1u) return popcount(bm0) + popcount(bm1 & lo_mask);
    return popcount(bm0) + popcount(bm1) + popcount(bm2 & lo_mask);
}

static inline bool regbm_is_hit(uint bm0, uint bm1, uint bm2, uint step64) {
    const uint word = step64 >> 5u;
    const uint bit  = step64 & 31u;
    const uint w = (word == 0u) ? bm0 : ((word == 1u) ? bm1 : bm2);
    return ((w >> bit) & 1u) != 0u;
}

static inline uint regbm_lookup_scale(
    uint sc_default,
    bool step_hit,
    uint4 tmask,
    uint esc_base,
    const device uchar* esc_u8,
    uint tid64)
{
    if (step_hit && test_bit_128(tmask, tid64)) {
        return uint(esc_u8[esc_base + popcount_below_128(tmask, tid64)]);
    }
    return sc_default;
}

// Unscaled raw FP8 E4M3 (divided by 2^8) dot product with 4 bfloat activations
static inline float dot_fp8_x4_raw(uint p, float4 x) {
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    return fma(f13.y, x.w, fma(f02.y, x.z, fma(f13.x, x.y, f02.x * x.x)));
}

// Overflow-safe, branchless FP8 group-32 dot scaling for ALL sc_u8 in [0..254] (zero +8u wrap, zero sc==0 FTZ!)
static inline float scale_fp8_dot_safe(float d_raw, uchar sc_u8) {
    const uint sum = uint(sc_u8) + 135u;
    const uint e1  = sum >> 1;
    const uint e2  = sum - e1;
    return (d_raw * as_type<float>(e1 << 23)) * as_type<float>(e2 << 23);
}

// Exact group-32 MXFP8 activation quantization (matching activation.py:12-17 / v41_ocp_mx_common.h)
static inline float act_scale_fn(float amax) {
    return v41_act_scale_f32(amax);
}

static inline bfloat act_quant_bf16(float x, float s) {
    return bfloat(v41_round_e4m3_act_quant(x, s));
}

// Exact SwiGLU with upper-only gate clamp, symmetric up clamp, precise exp, and bf16 rounding
static inline float exact_swiglu_weighted(float g_fp32, float u_fp32, float rw, float limit) {
    float g = float(bfloat(g_fp32));
    float u = float(bfloat(u_fp32));
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    const float sw = (g / (1.0f + metal::precise::exp(-g))) * u;
    return float(bfloat(sw * rw));
}

// ============================================================================
// 2. ZERO-CPU-SYNC GPU COUNTING-SORT, BUCKET BUILDER, SCATTER, GATHER, COMBINE
// ============================================================================

// Single 384-thread TG (12 simdgroups) builds unified 10-bucket indirect MoE ABI (PR-ABI-2; active 0..6, reserved 7..9):
//   - expert_counts[384], expert_offsets[384], expert_cursor[384]
//   - TileDesc buckets (kP3NumBuckets=10u; active 0..6, reserved 7..9):
//       0 = kP3BucketMr4       (c <= 4, or c in 2..4 when B>=16 & decoupled W2_mr1 active)
//       1 = kP3BucketBm16Std   (BM16 NSG=4 BK=32 when total_bm16 > thresh or force_nax_no_mr4)
//       2 = kP3BucketBm32      (17..32)
//       3 = kP3BucketBm48      (33..48)
//       4 = kP3BucketBm64      (>48)
//       5 = kP3BucketBm16Fast  (BM16 NSG=8 BK=64 STRICTLY when 0 < total_bm16 <= 4(C4)/6(B2) && !force_nax!)
//       6 = kP3BucketDirectM16 (decoupled W2_mr1 c==1 tiles strictly when B>=16 && mr24>0 && mr1>0 && !force_nax)
//   - Indirect dispatch args [21 * 3] (kP3NumIndirectSlots=21u, kP3NumBuckets=10u, kP3W2IndBase=10u, kP3W2PersistIndSlot=20u):
//     Zeroes ALL 21 indirect dispatch triples (ind[0..62]) and populates active
//     W13 slots (0..6, x=72) & W2 slots (kP3W2IndBase..kP3W2IndBase+6, x=80).
kernel void p3_moe_count_and_bucket_build(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint tg_counts[384];
    threadgroup uint sg_sums[12];
    threadgroup uint sg_offs[12];
    threadgroup uint bucket_totals[6];

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* topk_ids = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    for (uint i = tid; i < A.M_slots; i += 384u) {
        const uint e = topk_ids[i];
        if (e < A.num_experts) {
            atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = (tid < A.num_experts)
        ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed)
        : 0u;

    device uint* expert_counts  = reinterpret_cast<device uint*>(A.expert_counts_ptr);
    device uint* expert_offsets = reinterpret_cast<device uint*>(A.expert_offsets_ptr);
    device uint* expert_cursor  = reinterpret_cast<device uint*>(A.expert_cursor_ptr);

    // 12-SG exclusive prefix sum for row_off (lane-uniform across all 32 lanes of sg_id == 0!)
    uint sg_pref = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg_id] = sg_pref + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint ex = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) sg_offs[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_off = sg_offs[sg_id] + sg_pref;

    if (tid < A.num_experts) {
        expert_counts[tid]  = c;
        expert_offsets[tid] = row_off;
        expert_cursor[tid]  = row_off;
    }

    // Count tiles per bucket for expert tid:
    //   c <= 4 -> bucket 0 (MR4) when !force_nax_no_mr4 (or idx 5 MR1 when B>=16 && c==1);
    //   else exclusively NAX buckets (BM64/48/32/16, NO reg8!).
    // NP-5: kP3FlagForceNaxNoMr4 (bit3 = 8u) routes c <= 4 into bucket 1 (BM16 NAX) for bit-exact <=1M CED wedge!
    const bool allow_mr4 = ((A.flags & kP3FlagForceNaxNoMr4) == 0u);
    const bool is_b2 = (A.w13_b2_csr_ptr != 0ull || A.w2_b2_csr_ptr != 0ull || ((A.flags & kP3FlagB2SparseDir) != 0u));
    const uint fast_thresh = is_b2 ? kP3B1FastTileThreshB2 : kP3B1FastTileThreshC4;
    uint nb[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    if (c > 0u) {
        if (allow_mr4 && c <= 4u) {
            if (A.B >= 16u && c == 1u) {
                nb[5] = 1u;
            } else {
                nb[0] = 1u;
            }
        } else {
            uint rem = c;
            while (rem > 0u) {
                if (rem > 48u)      { nb[4]++; rem -= min(rem, 64u); }
                else if (rem > 32u) { nb[3]++; rem = 0u; }
                else if (rem > 16u) { nb[2]++; rem = 0u; }
                else                { nb[1]++; rem = 0u; }
            }
        }
    }

    // Exclusive prefix sums for all 6 logical classes
    uint boff[6];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 6u; ++b) {
        const uint sp = simd_prefix_exclusive_sum(nb[b]);
        if (lane == 31u) sg_sums[sg_id] = sp + nb[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
            if (lane < 12u) {
                sg_offs[lane] = p;
                if (lane == 11u) bucket_totals[b] = p + sg_sums[11u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        boff[b] = sg_offs[sg_id] + sp;
    }

    // Decouple W2_mr1 || MR4 strictly when B>=16 AND MR4 (2..4) has >0 tiles AND MR1 has >0 tiles AND !force_nax.
    // Otherwise merge MR1 into bucket 0 (MR4) so zero extra bucket overhead occurs!
    const bool decouple_mr1 = allow_mr4 && (A.B >= 16u) && (bucket_totals[0] > 0u) && (bucket_totals[5] > 0u);
    const uint total_bm16   = bucket_totals[1];
    // Gate BM16_fast (NSG=8 BK=64, 0 B stack) STRICTLY to 0 < total_bm16 <= 4 (C4) / <= 6 (B2) && !force_nax!
    const bool use_bm16_fast = allow_mr4 && (total_bm16 > 0u) && (total_bm16 <= fast_thresh);
    const uint bm16_bucket   = use_bm16_fast ? kP3BucketBm16Fast : kP3BucketBm16Std;

    // Emit canonical v41_metal41_abi.h TileDesc entries into the 7 buckets (guarded against bucket_tile_stride!)
    device TileDesc* tiles_base = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
    if (c > 0u) {
        if (allow_mr4 && c <= 4u) {
            if (A.B >= 16u && c == 1u) {
                const uint dst_b = decouple_mr1 ? kP3BucketDirectM16 : kP3BucketMr4;
                const uint dst_i = decouple_mr1 ? boff[5] : (bucket_totals[0] + boff[5]);
                if (dst_i < A.bucket_tile_stride) {
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = 1u;
                    td.nt_idx    = 0u;
                    td.bm_mode   = uint16_t(dst_b);
                    td.row_start = row_off;
                    td._pad      = 0u;
                    tiles_base[dst_b * A.bucket_tile_stride + dst_i] = td;
                }
            } else {
                if (boff[0] < A.bucket_tile_stride) {
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(c);
                    td.nt_idx    = 0u;
                    td.bm_mode   = uint16_t(kP3BucketMr4);
                    td.row_start = row_off;
                    td._pad      = 0u;
                    tiles_base[kP3BucketMr4 * A.bucket_tile_stride + boff[0]] = td;
                }
            }
        } else {
            uint rem = c;
            uint p = row_off;
            uint cur_b[5] = {boff[0], boff[1], boff[2], boff[3], boff[4]};
            while (rem > 0u) {
                uint cls_idx;
                uint dst_bucket;
                uint tk;
                if (rem > 48u)      { cls_idx = 4u; dst_bucket = kP3BucketBm64; tk = min(rem, 64u); }
                else if (rem > 32u) { cls_idx = 3u; dst_bucket = kP3BucketBm48; tk = rem; }
                else if (rem > 16u) { cls_idx = 2u; dst_bucket = kP3BucketBm32; tk = rem; }
                else                { cls_idx = 1u; dst_bucket = bm16_bucket;   tk = rem; }

                if (cur_b[cls_idx] < A.bucket_tile_stride) {
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(tk);
                    td.nt_idx    = 0u;
                    td.bm_mode   = uint16_t(dst_bucket);
                    td.row_start = p;
                    td._pad      = 0u;
                    tiles_base[dst_bucket * A.bucket_tile_stride + cur_b[cls_idx]] = td;
                }
                cur_b[cls_idx]++;
                p += tk;
                rem -= tk;
            }
        }
    }

    // Zero ALL kP3NumIndirectSlots indirect dispatch triples and populate active buckets 0..6
    if (tid == 0u) {
        uint final_totals[kP3NumBuckets];
        for (uint b = 0u; b < kP3NumBuckets; ++b) {
            final_totals[b] = 0u;
        }
        final_totals[kP3BucketMr4]       = decouple_mr1 ? bucket_totals[0] : (bucket_totals[0] + bucket_totals[5]);
        final_totals[kP3BucketBm16Std]   = use_bm16_fast ? 0u : total_bm16;
        final_totals[kP3BucketBm32]      = bucket_totals[2];
        final_totals[kP3BucketBm48]      = bucket_totals[3];
        final_totals[kP3BucketBm64]      = bucket_totals[4];
        final_totals[kP3BucketBm16Fast]  = use_bm16_fast ? total_bm16 : 0u;
        final_totals[kP3BucketDirectM16] = decouple_mr1 ? bucket_totals[5] : 0u;

        device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
        for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
            ind[i] = 0u;
        }
        const uint w2_grid_x = ((A.flags & kP3FlagAtomicW2Combine) != 0u)
            ? p3_unpack_atomic_band_nt(A.flags)
            : kC4W2_64Nt;
        for (uint b = 0u; b < kP3NumBuckets; ++b) {
            const uint nt_b = min(final_totals[b], A.bucket_tile_stride);
            // W13 bucket b: Grid = (72, nt_b, 1)
            ind[(0u + b) * 3u + 0u] = (nt_b > 0u) ? kC4W13Nt : 0u;
            ind[(0u + b) * 3u + 1u] = nt_b;
            ind[(0u + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
            // W2 bucket b: Grid = (w2_grid_x, nt_b, 1) (80 for Track A/B_n=1; 40 for B_n=2; 20 for B_n=4)
            ind[(kP3W2IndBase + b) * 3u + 0u] = (nt_b > 0u) ? w2_grid_x : 0u;
            ind[(kP3W2IndBase + b) * 3u + 1u] = nt_b;
            ind[(kP3W2IndBase + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
        }
        // UP1-P07 HyTiS 2-level W13 indirect args (stored in unused kP3BucketDirectM16 slot when !decouple_mr1)
        if (!decouple_mr1) {
            device uint* hytis_ind = reinterpret_cast<device uint*>(
                tiles_base + kP3BucketDirectM16 * A.bucket_tile_stride);
            uint tot_rem = 0u;
            for (uint b = 1u; b <= 4u; ++b) {
                const uint nt_b = min(final_totals[b], A.bucket_tile_stride);
                const uint tot_tiles = kC4W13Nt * nt_b;
                const uint bulk_waves = tot_tiles / kP3HytisWaveTgs;
                const uint rem_tiles = tot_tiles - bulk_waves * kP3HytisWaveTgs;
                hytis_ind[(b - 1u) * 3u + 0u] = (bulk_waves > 0u) ? kP3HytisWaveTgs : 0u;
                hytis_ind[(b - 1u) * 3u + 1u] = bulk_waves;
                hytis_ind[(b - 1u) * 3u + 2u] = (bulk_waves > 0u) ? 1u : 0u;
                tot_rem += rem_tiles;
            }
            const uint res_x = min(tot_rem, kP3HytisWaveTgs);
            const uint res_y = (tot_rem > 0u) ? ((tot_rem + kP3HytisWaveTgs - 1u) / kP3HytisWaveTgs) : 0u;
            hytis_ind[kP3HytisResIndSlot * 3u + 0u] = res_x;
            hytis_ind[kP3HytisResIndSlot * 3u + 1u] = res_y;
            hytis_ind[kP3HytisResIndSlot * 3u + 2u] = (tot_rem > 0u) ? 1u : 0u;
        }
    }
}

// NP-4 Direct Zero-Sort M_slots <= 96 MoE Builder v2 (1 TG, 384 thr, ALL 5 RT1-D2-11 hazards fixed!):
//   - Emits c <= 4 -> kP3BucketMr4 (0u)
//   - Emits c >= 5 -> chunks of <= 16 into kP3BucketBm16Fast (5u) if 0 < total_bm16 <= thresh else kP3BucketBm16Std (1u)
//   - Zeroes ALL 14 indirect triples (ind[0..41])
//   - In-TG scatter of tok_sorted/rw_sorted/inv_order AND coalesced 384-thr X -> X_sorted for c >= 5 rows ONLY (0 extra barrier!)
kernel void p3_moe_direct_m16_build(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint tg_counts[384];
    threadgroup atomic_uint tg_cursor[384];
    threadgroup uint sg_sums[12];
    threadgroup uint sg_offs[12];
    threadgroup uint total_mr4_tiles;
    threadgroup uint tg_gather_pos[96];
    threadgroup uint tg_gather_tok[96];
    threadgroup atomic_uint tg_gather_n;

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    if (tid == 0u) {
        atomic_store_explicit(&tg_gather_n, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* topk_ids      = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    const device float* topk_weights = reinterpret_cast<const device float*>(A.topk_weights_ptr);
    const uint topk                  = v41_unpack_moe_topk(A.c4_exp_base);

    for (uint i = tid; i < A.M_slots; i += 384u) {
        const uint e = topk_ids[i];
        if (e < A.num_experts) {
            atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = (tid < A.num_experts)
        ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed)
        : 0u;

    // 12-SG exclusive prefix sum for row_off (lane-uniform across all 32 lanes of sg_id == 0!)
    uint sg_pref = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg_id] = sg_pref + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint ex = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) sg_offs[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_off = sg_offs[sg_id] + sg_pref;

    atomic_store_explicit(&tg_cursor[tid], row_off, memory_order_relaxed);
    if (tid < A.num_experts) {
        reinterpret_cast<device uint*>(A.expert_counts_ptr)[tid]  = c;
        reinterpret_cast<device uint*>(A.expert_offsets_ptr)[tid] = row_off;
        reinterpret_cast<device uint*>(A.expert_cursor_ptr)[tid]  = row_off;
    }

    // Bucket counts: c in 1..4 -> MR4 (bucket 0); c >= 5 -> BM16 chunks of <= 16 (bucket 5 if <=thresh else bucket 1)
    const uint nb0 = (c > 0u && c <= 4u) ? 1u : 0u;
    const uint nb1 = (c >= 5u) ? ((c + 15u) >> 4u) : 0u;

    const uint sp0 = simd_prefix_exclusive_sum(nb0);
    if (lane == 31u) sg_sums[sg_id] = sp0 + nb0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) {
            sg_offs[lane] = p;
            if (lane == 11u) total_mr4_tiles = p + sg_sums[11u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint boff0 = sg_offs[sg_id] + sp0;

    const uint sp1 = simd_prefix_exclusive_sum(nb1);
    if (lane == 31u) sg_sums[sg_id] = sp1 + nb1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) {
            sg_offs[lane] = p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint boff1 = sg_offs[sg_id] + sp1;
    const uint total_bm16_tiles = sg_offs[11u] + sg_sums[11u];

    const bool is_b2 = (A.w13_b2_csr_ptr != 0ull || A.w2_b2_csr_ptr != 0ull || ((A.flags & kP3FlagB2SparseDir) != 0u));
    const uint fast_thresh = is_b2 ? kP3B1FastTileThreshB2 : kP3B1FastTileThreshC4;
    const bool use_bm16_fast = (total_bm16_tiles > 0u) && (total_bm16_tiles <= fast_thresh);
    const uint bm16_bucket = use_bm16_fast ? kP3BucketBm16Fast : kP3BucketBm16Std;

    device TileDesc* tiles_base = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
    if (c > 0u && c <= 4u) {
        if (boff0 < A.bucket_tile_stride) {
            TileDesc td;
            td.expert_id = uint16_t(tid);
            td.rows      = uint16_t(c);
            td.nt_idx    = 0u;
            td.bm_mode   = uint16_t(kP3BucketMr4);
            td.row_start = row_off;
            td._pad      = 0u;
            tiles_base[kP3BucketMr4 * A.bucket_tile_stride + boff0] = td;
        }
    } else if (c >= 5u) {
        uint rem = c;
        uint p = row_off;
        uint cur = boff1;
        while (rem > 0u) {
            const uint tk = min(rem, 16u);
            if (cur < A.bucket_tile_stride) {
                TileDesc td;
                td.expert_id = uint16_t(tid);
                td.rows      = uint16_t(tk);
                td.nt_idx    = 0u;
                td.bm_mode   = uint16_t(bm16_bucket);
                td.row_start = p;
                td._pad      = 0u;
                tiles_base[bm16_bucket * A.bucket_tile_stride + cur] = td;
            }
            cur++;
            p += tk;
            rem -= tk;
        }
    }

    // In-TG scatter of tok_sorted, rw_sorted, inv_order + record c>=5 rows for coalesced 384-thr X_sorted gather
    device uint* tok_sorted = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
    device float* rw_sorted = reinterpret_cast<device float*>(A.rw_sorted_ptr);
    device uint* inv_order  = reinterpret_cast<device uint*>(A.inv_order_ptr);
    for (uint i = tid; i < A.M_slots; i += 384u) {
        const uint e = topk_ids[i];
        if (e >= A.num_experts) {
            inv_order[i] = ~0u;
        } else {
            const uint pos = atomic_fetch_add_explicit(&tg_cursor[e], 1u, memory_order_relaxed);
            const uint tok = i / topk;
            tok_sorted[pos] = tok;
            rw_sorted[pos]  = topk_weights[i];
            inv_order[i]    = pos;
            if (atomic_load_explicit(&tg_counts[e], memory_order_relaxed) >= 5u) {
                const uint gi = atomic_fetch_add_explicit(&tg_gather_n, 1u, memory_order_relaxed);
                if (gi < 96u) {
                    tg_gather_pos[gi] = pos;
                    tg_gather_tok[gi] = tok;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Coalesced 384-thread X -> X_sorted copy ONLY for rare c>=5 rows (typically 0..24 rows at M_slots<=96)
    const uint n_gather = min(atomic_load_explicit(&tg_gather_n, memory_order_relaxed), 96u);
    if (n_gather > 0u) {
        const device uint4* x_src = reinterpret_cast<const device uint4*>(A.x_ptr);
        device uint4* x_dst       = reinterpret_cast<device uint4*>(A.x_sorted_ptr);
        for (uint g = 0u; g < n_gather; ++g) {
            const device uint4* srow = x_src + size_t(tg_gather_tok[g]) * 640u;
            device uint4* drow       = x_dst + size_t(tg_gather_pos[g]) * 640u;
            for (uint col = tid; col < 640u; col += 384u) {
                drow[col] = srow[col];
            }
        }
    }

    if (tid == 0u) {
        const uint nt_mr4  = min(total_mr4_tiles, A.bucket_tile_stride);
        const uint nt_bm16 = min(total_bm16_tiles, A.bucket_tile_stride);
        device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
        for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
            ind[i] = 0u;
        }
        const uint w2_grid_x = ((A.flags & kP3FlagAtomicW2Combine) != 0u)
            ? p3_unpack_atomic_band_nt(A.flags)
            : kC4W2_64Nt;
        if (nt_mr4 > 0u) {
            ind[kP3BucketMr4 * 3u + 0u] = kC4W13Nt;
            ind[kP3BucketMr4 * 3u + 1u] = nt_mr4;
            ind[kP3BucketMr4 * 3u + 2u] = 1u;
            ind[(kP3W2IndBase + kP3BucketMr4) * 3u + 0u] = w2_grid_x;
            ind[(kP3W2IndBase + kP3BucketMr4) * 3u + 1u] = nt_mr4;
            ind[(kP3W2IndBase + kP3BucketMr4) * 3u + 2u] = 1u;
        }
        if (nt_bm16 > 0u) {
            ind[bm16_bucket * 3u + 0u] = kC4W13Nt;
            ind[bm16_bucket * 3u + 1u] = nt_bm16;
            ind[bm16_bucket * 3u + 2u] = 1u;
            ind[(kP3W2IndBase + bm16_bucket) * 3u + 0u] = w2_grid_x;
            ind[(kP3W2IndBase + bm16_bucket) * 3u + 1u] = nt_bm16;
            ind[(kP3W2IndBase + bm16_bucket) * 3u + 2u] = 1u;
        }
    }
}

// Verification helper: poison inv_order & tok_sorted with 0xDEADBEEFu to prove OOB sentinel handling
kernel void p3_moe_poison_inv(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= A.M_slots) return;
    device uint* inv_order  = reinterpret_cast<device uint*>(A.inv_order_ptr);
    device uint* tok_sorted = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
    inv_order[gid]  = 0xDEADBEEFu;
    tok_sorted[gid] = 0xDEADBEEFu;
}

// Fused scatter + conditional X-gather (eliminates 1 full dispatch + 1 full device barrier per layer;
// skips X_sorted copy for MR4 experts m<=4 which read X directly from 2.62 MB L2/SLC!)
kernel void p3_moe_scatter_and_gather_x(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tgid >= A.M_slots) return;
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    threadgroup atomic_uint tg_pos;
    if (tid == 0u) {
        const device uint* topk_ids      = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
        const device float* topk_weights = reinterpret_cast<const device float*>(A.topk_weights_ptr);
        device atomic_uint* cursor       = reinterpret_cast<device atomic_uint*>(A.expert_cursor_ptr);
        device uint* tok_sorted          = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
        device float* rw_sorted          = reinterpret_cast<device float*>(A.rw_sorted_ptr);
        device uint* inv_order           = reinterpret_cast<device uint*>(A.inv_order_ptr);
        const uint e = topk_ids[tgid];
        if (e >= A.num_experts) {
            inv_order[tgid] = ~0u;
            atomic_store_explicit(&tg_pos, ~0u, memory_order_relaxed);
        } else {
            const uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            tok_sorted[pos] = tgid / topk;
            rw_sorted[pos]  = topk_weights[tgid];
            inv_order[tgid] = pos;
            const device uint* ecounts = reinterpret_cast<const device uint*>(A.expert_counts_ptr);
            const bool allow_mr4 = ((A.flags & kP3FlagForceNaxNoMr4) == 0u);
            atomic_store_explicit(&tg_pos, (allow_mr4 && ecounts[e] <= 4u) ? ~0u : pos, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pos = atomic_load_explicit(&tg_pos, memory_order_relaxed);
    if (pos == ~0u) return;
    const uint t = tgid / topk;
    const device uint4* src = reinterpret_cast<const device uint4*>(A.x_ptr) + size_t(t) * 640u;
    device uint4* dst       = reinterpret_cast<device uint4*>(A.x_sorted_ptr) + size_t(pos) * 640u;
    for (uint i = tid; i < 640u; i += 256u) {
        dst[i] = src[i];
    }
}

kernel void p3_moe_scatter_indices(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= A.M_slots) return;
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const device uint* topk_ids      = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    const device float* topk_weights = reinterpret_cast<const device float*>(A.topk_weights_ptr);
    device atomic_uint* cursor       = reinterpret_cast<device atomic_uint*>(A.expert_cursor_ptr);
    device uint* tok_sorted          = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
    device float* rw_sorted          = reinterpret_cast<device float*>(A.rw_sorted_ptr);
    device uint* inv_order           = reinterpret_cast<device uint*>(A.inv_order_ptr);

    const uint e   = topk_ids[gid];
    if (e >= A.num_experts) {
        inv_order[gid] = ~0u;
        return;
    }
    const uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
    tok_sorted[pos] = gid / topk;
    rw_sorted[pos]  = topk_weights[gid];
    inv_order[gid]  = pos;
}

kernel void p3_moe_gather_x(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 640u || gid.y >= A.M_slots) return;
    const device uint* tok  = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
    const uint t = tok[gid.y];
    if (t >= A.B) return;
    const device uint4* src = reinterpret_cast<const device uint4*>(A.x_ptr);
    device uint4* dst       = reinterpret_cast<device uint4*>(A.x_sorted_ptr);
    dst[size_t(gid.y) * 640u + gid.x] = src[size_t(t) * 640u + gid.x];
}

// Scatter-gather unsorted Hq [M_slots, 2304] -> expert-sorted Hq [M_slots, 2304] (for per-op FP32 W2 verification)
kernel void p3_moe_scatter_hq(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= 288u || gid.y >= A.M_slots) return;
    const device uint* inv  = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    const uint pos = inv[gid.y];
    if (pos == ~0u) return;
    const device uint4* src = reinterpret_cast<const device uint4*>(A.x_ptr);
    device uint4* dst       = reinterpret_cast<device uint4*>(A.hq_ptr);
    dst[size_t(pos) * 288u + gid.x] = src[size_t(gid.y) * 288u + gid.x];
}

// Vectorized top-K combine in exact deterministic slot order j=0..topk-1 (plus optional shared_out add)
kernel void p3_moe_combine_top6_vec(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = A.B * 1280u;
    if (gid >= total) return;
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const uint row  = gid / 1280u;
    const uint d4   = gid % 1280u;
    const device bfloat4* ys = reinterpret_cast<const device bfloat4*>(A.y_sorted_ptr);
    const device uint* inv   = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    device bfloat4* out4     = reinterpret_cast<device bfloat4*>(A.out_ptr);

    float4 s = float4(0.0f);
    if ((A.flags & kP3FlagMxfp8YSortedWaiver) != 0u) {
        // UP6-TB3 opt-in (strictly OFF by default): explicit combine-waiver decoding per-32 MXFP8 moe_y_sorted (5280 B/row)
        const device uint8_t* ys_mx = reinterpret_cast<const device uint8_t*>(A.y_sorted_ptr);
        const uint32_t d = d4 * 4u;
        for (uint j = 0u; j < topk; ++j) {
            const uint pos = inv[row * topk + j];
            if (pos != ~0u) {
                const device uint8_t* yrow = ys_mx + size_t(pos) * size_t(kV41Mxfp8YSortedRowBytes);
                const float sc = v41_ue8m0_to_f32(yrow[kDim + (d >> 5)]);
                const uchar4 q4 = *reinterpret_cast<const device uchar4*>(yrow + d);
                s += float4(
                    v41_e4m3fn_to_f32(q4.x) * sc,
                    v41_e4m3fn_to_f32(q4.y) * sc,
                    v41_e4m3fn_to_f32(q4.z) * sc,
                    v41_e4m3fn_to_f32(q4.w) * sc);
            }
        }
    } else {
        for (uint j = 0u; j < topk; ++j) {
            const uint pos = inv[row * topk + j];
            if (pos != ~0u) {
                s += float4(ys[size_t(pos) * 1280u + d4]);
            }
        }
    }
    if ((A.flags & 1u) != 0u && A.shared_out_ptr != 0ull) {
        const device bfloat4* sh4 = reinterpret_cast<const device bfloat4*>(A.shared_out_ptr);
        s += float4(sh4[gid]);
    }
    out4[gid] = bfloat4(s);
}

// TB-4 Opt-In (OFF by default): Zero active FP32 N-band accumulator (aliased onto y_sorted_ptr; 0 B extra VRAM)
kernel void p3_moe_atomic_zero_band(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint band_nt = p3_unpack_atomic_band_nt(A.flags);
    const uint band_d4 = band_nt * 16u;
    const uint total   = A.B * band_d4;
    if (gid >= total) return;
    device float4* sub4 = reinterpret_cast<device float4*>(A.y_sorted_ptr);
    sub4[size_t(gid)] = float4(0.0f);
}

// TB-4 Opt-In (OFF by default): Cast FP32 N-band accumulator -> BF16 out (+ optional shared_out add + fused re-zero)
kernel void p3_moe_atomic_cast_band(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint band_nt    = p3_unpack_atomic_band_nt(A.flags);
    const uint nt64_start = p3_unpack_atomic_nt64_start(A.flags);
    const uint band_d4    = band_nt * 16u;
    const uint total      = A.B * band_d4;
    if (gid >= total) return;
    const uint row    = gid / band_d4;
    const uint local4 = gid % band_d4;
    const uint out_d4 = nt64_start * 16u + local4;
    if (out_d4 >= 1280u) return;

    device float4* sub4 = reinterpret_cast<device float4*>(A.y_sorted_ptr);
    float4 s = sub4[size_t(gid)];
    if ((A.flags & kP3FlagAtomicRezeroBand) != 0u) {
        sub4[size_t(gid)] = float4(0.0f);
    }
    const size_t out_idx = size_t(row) * 1280u + size_t(out_d4);
    if ((A.flags & kP3FlagAddSharedOut) != 0u && A.shared_out_ptr != 0ull) {
        const device bfloat4* sh4 = reinterpret_cast<const device bfloat4*>(A.shared_out_ptr);
        s += float4(sh4[out_idx]);
    }
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(A.out_ptr);
    out4[out_idx] = bfloat4(s);
}

// ============================================================================
// 3. REGIME A (B=1): C4 / B2 ROUTED + ZERO-REDUCTION 12-SG W2 CONCURRENT WITH
//    K-HALVED SHARED W13 (144 TGs) & FUSED-SWIGLU SHARED W2 (320 TGs)
// ============================================================================

struct P3B1W13Tg {
    float rg[8][32];
    float ru[8][32];
};

template <int MODE, bool FAST_SC = true, int BASE_MODE = 0> // 0=C4, 1=B2_14S2, 2=B2_RegBM_M2_O1, 3=B1_RegBM_M2_O1
static inline void exec_b1_w13(
    constant P3B1DispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3B1W13Tg& tg)
{
    const device uint4* X     = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device float* rw    = reinterpret_cast<const device float*>(A.rw_ptr);
    const device uint* W      = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    device bfloat* Hq         = reinterpret_cast<device bfloat*>(A.hq_ptr);

    const uint nt = tgid.x, slot = tgid.y;
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    if (slot >= topk) return;
    const uint e = chosen[slot];
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const size_t nt_glob = size_t(e) * kC4W13Nt + nt;
    const uint nt_id = e * kC4W13Nt + nt;
    const device uchar* b2_tbl = (MODE == 1 && BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w13_base_tbl_ptr) : nullptr;
    const uint r1g_k = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
    const uint r3g_k = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
    const uint base_w1 = (MODE == 1) ? resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, 0u, r1g_k, c4_base_w13) : c4_base_w13;
    const uint base_w3 = (MODE == 1) ? resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, 1u, r3g_k, c4_base_w13) : c4_base_w13;
    float ga = 0.0f, ua = 0.0f;

    if (MODE == 0) {
        const device uint* base_e = W + nt_glob * size_t(kC4W13Kt) * kC4TileU32s;
        for (uint kt = sg_id; kt < kC4W13Kt; kt += 8u) {
            const device uint* tp = base_e + size_t(kt) * kC4TileU32s;
            const uint sc1 = (tp[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu;
            const uint sc3 = (tp[16u + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
            const device uint4* w1p = reinterpret_cast<const device uint4*>(tp + 32u);
            const device uint4* w3p = reinterpret_cast<const device uint4*>(tp + 544u);
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < 4u; ++g) {
                const uint ku = kt * 16u + g * 4u;
                const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
                const float dg = dot_fp4_group32_raw(w1p[g * 32u + lane], x0, x1, x2, x3);
                const float du = dot_fp4_group32_raw(w3p[g * 32u + lane], x0, x1, x2, x3);
                ga += scale_fp4_dot_safe<FAST_SC>(dg, c4_base_w13 + ((sc1 >> (4u * g)) & 0xFu));
                ua += scale_fp4_dot_safe<FAST_SC>(du, c4_base_w13 + ((sc3 >> (4u * g)) & 0xFu));
            }
        }
    } else if (MODE == 1) {
        const device uint* base_e = W + nt_glob * size_t(kP3B2W13SuperKt) * kP3B2TileU32s;
        for (uint kt = sg_id; kt < kC4W13Kt; kt += 8u) {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
            const uint s1_16 = (sp[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu;
            const uint s3_16 = (sp[16u + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
            const uint s1_8  = (s1_16 >> (sub * 8u)) & 0xFFu;
            const uint s3_8  = (s3_16 >> (sub * 8u)) & 0xFFu;
            const device uint4* w1p = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
            const device uint4* w3p = w1p + 128u;
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < 4u; ++g) {
                const uint ku = kt * 16u + g * 4u;
                const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
                const float dg = dot_fp4_group32_raw(w1p[g * 32u + lane], x0, x1, x2, x3);
                const float du = dot_fp4_group32_raw(w3p[g * 32u + lane], x0, x1, x2, x3);
                ga += scale_fp4_dot_safe<true>(dg, base_w1 + ((s1_8 >> (2u * g)) & 3u));
                ua += scale_fp4_dot_safe<true>(du, base_w3 + ((s3_8 >> (2u * g)) & 3u));
            }
        }
    } else {
        const device uchar* blob_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
        const device MoeRegBmM2O1Header* m2h = reinterpret_cast<const device MoeRegBmM2O1Header*>(blob_base);
        const uint4 hdr = reinterpret_cast<const device uint4*>(blob_base + m2h->nt_step_hdr_byte_off)[nt_glob];
        const uint bm0 = hdr.x, bm1 = hdr.y, bm2 = hdr.z, nt_hit_base = hdr.w;
        const size_t stride_u32 = (MODE == 2) ? (size_t(kP3B2W13SuperKt) * kP3B2TileU32s) : size_t(kP3B1W13NtStrideU32);
        const device uint* base_e = W + nt_glob * stride_u32;
        const uint sc_base = (MODE == 2) ? c4_base_w13 : uint(kP3B1ScaleBase);

        for (uint kt = sg_id; kt < kC4W13Kt; kt += 8u) {
            uint sc1_bits, sc3_bits;
            const device uint4* w1p;
            if (MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                sc1_bits = (((sp[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                sc3_bits = (((sp[16u + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                w1p = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = base_e + size_t(sup) * kP3B1TileU32s;
                sc1_bits = (((sp[lane >> 1] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 4u)) & 0xFu;
                sc3_bits = (((sp[16u + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 4u)) & 0xFu;
                w1p = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
            }
            #pragma clang loop unroll(disable)
            for (uint s2 = 0u; s2 < 2u; ++s2) {
                const uint step64 = kt * 2u + s2;
                const bool step_hit = regbm_is_hit(bm0, bm1, bm2, step64);
                const uint h_idx = step_hit ? (nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64)) : 0u;
                #pragma clang loop unroll(disable)
                for (uint w_hlf = 0u; w_hlf < 2u; ++w_hlf) {
                    const uint g = s2 * 2u + w_hlf;
                    const uint ku = kt * 16u + g * 4u;
                    const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
                    const float dg = dot_fp4_group32_raw(w1p[g * 32u + lane], x0, x1, x2, x3);
                    const float du = dot_fp4_group32_raw(w1p[128u + g * 32u + lane], x0, x1, x2, x3);
                    uint sc1 = (MODE == 2) ? (sc_base + ((sc1_bits >> ((2u * g) & 31u)) & 3u)) : (sc_base + ((sc1_bits >> (g & 31u)) & 1u));
                    uint sc3 = (MODE == 2) ? (sc_base + ((sc3_bits >> ((2u * g) & 31u)) & 3u)) : (sc_base + ((sc3_bits >> (g & 31u)) & 1u));
                    if (step_hit) {
                        const uint4 tmask = reinterpret_cast<const device uint4*>(blob_base + m2h->hit_tid_mask_byte_off)[h_idx];
                        const uint ebase  = reinterpret_cast<const device uint*>(blob_base + m2h->hit_esc_base_byte_off)[h_idx];
                        const device uchar* esc_u8 = blob_base + m2h->esc_u8_byte_off;
                        sc1 = regbm_lookup_scale(sc1, true, tmask, ebase, esc_u8, (lane << 1u) | w_hlf);
                        sc3 = regbm_lookup_scale(sc3, true, tmask, ebase, esc_u8, ((32u + lane) << 1u) | w_hlf);
                    }
                    ga += scale_fp4_dot_safe<false>(dg, sc1);
                    ua += scale_fp4_dot_safe<false>(du, sc3);
                }
            }
        }
    }

    tg.rg[sg_id][lane] = ga;
    tg.ru[sg_id][lane] = ua;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float gf = tg.rg[0][lane] + tg.rg[1][lane] + tg.rg[2][lane] + tg.rg[3][lane]
                 + tg.rg[4][lane] + tg.rg[5][lane] + tg.rg[6][lane] + tg.rg[7][lane];
        float uf = tg.ru[0][lane] + tg.ru[1][lane] + tg.ru[2][lane] + tg.ru[3][lane]
                 + tg.ru[4][lane] + tg.ru[5][lane] + tg.ru[6][lane] + tg.ru[7][lane];

        if (MODE == 1 && A.w13_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_e = W + nt_glob * size_t(kP3B2W13SuperKt) * kP3B2TileU32s;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* w1p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    const float d = dot_fp4_group32_raw(w1p[g * 32u + lane], X[ku], X[ku + 1u], X[ku + 2u], X[ku + 3u]);
                    gf = apply_b2_delta(gf, d, sc_true, base_w1);
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* w3p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u) + 128u;
                    const uint ku = kg * 4u;
                    const float d = dot_fp4_group32_raw(w3p[g * 32u + lane], X[ku], X[ku + 1u], X[ku + 2u], X[ku + 3u]);
                    uf = apply_b2_delta(uf, d, sc_true, base_w3);
                }
            }
        }

        const float h = exact_swiglu_weighted(gf, uf, rw[slot], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        const bfloat h_q = act_quant_bf16(h, sc_aq);
        Hq[size_t(slot) * kMoeInter + nt * 32u + lane] = h_q;
        if ((A.flags & kP3FlagHqActiveMask) != 0u && A.hq_active_mask_ptr != 0ull) {
            const uint active_bits = uint32_t(simd_vote::vote_t(simd_ballot((as_type<uint16_t>(h_q) & 0x7FFFu) != 0u)));
            if (lane == 0u) {
                reinterpret_cast<device uint32_t*>(A.hq_active_mask_ptr)[size_t(slot) * kC4W13Nt + nt] = active_bits;
            }
        }
    }
}

kernel void p3_b1_w13_c4(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_c4_ext(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_b2(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<1, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_b2m2(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<2, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_b1m2(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<3, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_b2_basent(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<1, true, 1>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_b2_baser(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13<1, true, 2>(A, tgid, sg, lane, tg);
}

// B=1 Zero-Reduction 12-SG W2+Combine (Grid=(160, 1, 1), TG=384 thr = 6 slots x 2 K-halves)
struct P3B1W2_12sgTg {
    float ry[12][32];
    float ry_slot[6][32];
};

template <int MODE, bool FAST_SC = true, int BASE_MODE = 0> // 0=C4, 1=B2_14S2, 2=B2_RegBM_M2_O1, 3=B1_RegBM_M2_O1
static inline void exec_b1_w2_12sg(
    constant P3B1DispatchArgs& A,
    uint tgid, uint sg_id, uint lane,
    threadgroup P3B1W2_12sgTg& tg)
{
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device uint4* Hq    = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uint* W2     = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device float* Out_routed  = reinterpret_cast<device float*>(A.out_routed_ptr);
    device bfloat* Out_bf     = reinterpret_cast<device bfloat*>(A.out_ptr);

    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint nt32 = tgid, nt64 = nt32 >> 1, r64 = ((nt32 & 1u) << 5u) + lane;
    const uint slot = sg_id >> 1, kh = sg_id & 1u;
    float ya = 0.0f;

    if (slot < topk) {
        const uint e = chosen[slot];
        const size_t nt_glob = size_t(e) * kC4W2_64Nt + nt64;
        const device uint4* hq_s = Hq + size_t(slot) * 288u;
        if (MODE == 0) {
            const device uint* base_e = W2 + nt_glob * size_t(kC4W2_64Kt) * kC4TileU32s;
            for (uint kt = kh * 9u; kt < kh * 9u + 9u; ++kt) {
                const device uint* tp = base_e + size_t(kt) * kC4TileU32s;
                const uint sc_nib = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(tp + 32u);
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                    ya += scale_fp4_dot_safe<FAST_SC>(dy, c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu));
                }
            }
        } else if (MODE == 1) {
            const device uchar* b2_tbl = (BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w2_base_tbl_ptr) : nullptr;
            const uint base_w2 = resolve_b2_base_w2<BASE_MODE>(b2_tbl, e * kC4W2_64Nt + nt64, e * kDim + nt64 * 64u + r64, c4_base_w2);
            const device uint* base_e = W2 + nt_glob * size_t(kP3B2W2SuperKt) * kP3B2TileU32s;
            for (uint kt = kh * 9u; kt < kh * 9u + 9u; ++kt) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                const uint s_16 = (sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                const uint s_8  = (s_16 >> (sub * 8u)) & 0xFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                    ya += scale_fp4_dot_safe<true>(dy, base_w2 + ((s_8 >> (2u * g)) & 3u));
                }
            }
        } else {
            const RegBmBlobPtrs rb = load_regbm_blob_ptrs(reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr));
            const uint4 hdr = rb.nt_step_hdr[nt_glob];
            const uint bm0 = hdr.x, bm1 = hdr.y, bm2 = hdr.z, nt_hit_base = hdr.w;
            const size_t stride_u32 = (MODE == 2) ? (size_t(kP3B2W2SuperKt) * kP3B2TileU32s) : size_t(kP3B1W2NtStrideU32);
            const device uint* base_e = W2 + nt_glob * stride_u32;
            const uint sc_base = (MODE == 2) ? c4_base_w2 : uint(kP3B1ScaleBase);

            for (uint kt = kh * 9u; kt < kh * 9u + 9u; ++kt) {
                uint sc_bits;
                const device uint4* wp;
                if (MODE == 2) {
                    const uint sup = kt >> 1, sub = kt & 1u;
                    const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                    sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                    wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                } else {
                    const uint sup = kt >> 2, sub = kt & 3u;
                    const device uint* sp = base_e + size_t(sup) * kP3B1TileU32s;
                    sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 4u)) & 0xFu;
                    wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                }
                #pragma clang loop unroll(full)
                for (uint s2 = 0u; s2 < 2u; ++s2) {
                    const uint step64 = kt * 2u + s2;
                    const bool step_hit = regbm_is_hit(bm0, bm1, bm2, step64);
                    uint4 tmask = uint4(0u);
                    uint ebase = 0u;
                    if (step_hit) {
                        const uint h_idx = nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64);
                        tmask = rb.hit_tid_mask[h_idx];
                        ebase = rb.hit_esc_base[h_idx];
                    }
                    #pragma clang loop unroll(full)
                    for (uint w_hlf = 0u; w_hlf < 2u; ++w_hlf) {
                        const uint g = s2 * 2u + w_hlf;
                        const uint ku = kt * 16u + g * 4u;
                        const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                        uint sc_u8 = (MODE == 2) ? (sc_base + ((sc_bits >> ((2u * g) & 31u)) & 3u)) : (sc_base + ((sc_bits >> (g & 31u)) & 1u));
                        sc_u8 = regbm_lookup_scale(sc_u8, step_hit, tmask, ebase, rb.esc_u8, (r64 << 1u) | w_hlf);
                        ya += scale_fp4_dot_safe<false>(dy, sc_u8);
                    }
                }
            }
        }
    }

    tg.ry[sg_id][lane] = ya;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (MODE == 1 && A.w2_b2_csr_ptr != 0ull) {
        // SGs 0..topk-1 patch their respective slot's Post-K-Loop Delta CSR in parallel BEFORE bf16 rounding!
        if (sg_id < topk) {
            const uint s = sg_id;
            const uint es = chosen[s];
            float acc = tg.ry[s * 2u][lane] + tg.ry[s * 2u + 1u][lane];
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            const uint nt_id = es * kC4W2_64Nt + nt64;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_es   = W2 + (size_t(es) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
                const device uint4* hq_es    = Hq + size_t(s) * 288u;
                const uint rg = es * kDim + nt64 * 64u + r64;
                const device uchar* b2_tbl = (BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w2_base_tbl_ptr) : nullptr;
                const uint base_ep = resolve_b2_base_w2<BASE_MODE>(b2_tbl, nt_id, rg, c4_base_w2);
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, es, rg, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* wp = reinterpret_cast<const device uint4*>(base_es + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    const float d = dot_fp4_group32_raw(wp[g * 64u + r64], hq_es[ku], hq_es[ku + 1u], hq_es[ku + 2u], hq_es[ku + 3u]);
                    acc = apply_b2_delta(acc, d, sc_true, base_ep);
                }
            }
            tg.ry_slot[s][lane] = float(bfloat(acc));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            float sum = 0.0f;
            for (uint s = 0u; s < topk; ++s) sum += tg.ry_slot[s][lane];
            const uint d_idx = nt32 * 32u + lane;
            if (A.has_shared == 3u) {
                const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
                Out_bf[d_idx] = bfloat(sum + float(ShW2Bf[d_idx]));
            } else if (A.has_shared == 2u) {
                const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
                const float sh = float(bfloat(ShW2Part[d_idx] + ShW2Part[kDim + d_idx]));
                Out_bf[d_idx] = bfloat(sum + sh);
            } else if (A.has_shared != 0u) {
                Out_routed[d_idx] = sum;
            } else {
                Out_bf[d_idx] = bfloat(sum);
            }
        }
    } else {
        if (sg_id == 0u) {
            float sum = 0.0f;
            for (uint s = 0u; s < topk; ++s) {
                sum += float(bfloat(tg.ry[s * 2u][lane] + tg.ry[s * 2u + 1u][lane]));
            }
            const uint d_idx = nt32 * 32u + lane;
            if (A.has_shared == 3u) {
                const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
                Out_bf[d_idx] = bfloat(sum + float(ShW2Bf[d_idx]));
            } else if (A.has_shared == 2u) {
                const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
                const float sh = float(bfloat(ShW2Part[d_idx] + ShW2Part[kDim + d_idx]));
                Out_bf[d_idx] = bfloat(sum + sh);
            } else if (A.has_shared != 0u) {
                Out_routed[d_idx] = sum;
            } else {
                Out_bf[d_idx] = bfloat(sum);
            }
        }
    }
}

kernel void p3_b1_w2_c4_12sg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_c4_12sg_ext(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_12sg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<1, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2m2_12sg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<2, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b1m2_12sg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<3, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_12sg_basent(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<1, true, 1>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_12sg_baser(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2_12sgTg tg;
    exec_b1_w2_12sg<1, true, 2>(A, tgid, sg, lane, tg);
}

// Coalesced 512B-burst 160-TG (2.00 waves) 6-SG (192-thr) B=1 W2+Combine + Fused Shared Final Add:
//   - Grid = (160, 1, 1), TG = 192 thr (6 SGs = 1 SG/expert, 32 consecutive rows/TG = 512 B DRAM bursts!)
//   - ZERO K-half split overhead, 18 kt iters/lane hide DRAM latency, ONLY 768 B tgmem!
struct P3B1W2Slot6Tg {
    float ry_slot[6][32];
};

template <int MODE, bool FAST_SC = true, int BASE_MODE = 0> // 0=C4, 1=B2_14S2, 2=B2_RegBM_M2_O1, 3=B1_RegBM_M2_O1
static inline void exec_b1_w2_6sg_160tg(
    constant P3B1DispatchArgs& A,
    uint tgid, uint sg_id, uint lane,
    threadgroup P3B1W2Slot6Tg& tg)
{
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device uint4* Hq    = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uint* W2     = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device float* Out_routed  = reinterpret_cast<device float*>(A.out_routed_ptr);
    device bfloat* Out_bf     = reinterpret_cast<device bfloat*>(A.out_ptr);

    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint nt32 = tgid;
    const uint nt64 = nt32 >> 1;
    const uint r64  = ((nt32 & 1u) << 5u) + lane;
    const uint slot = sg_id;
    float acc = 0.0f;

    if (slot < topk) {
        const uint e = chosen[slot];
        const size_t nt_glob = size_t(e) * kC4W2_64Nt + nt64;
        const device uint4* hq_s = Hq + size_t(slot) * 288u;
        if (MODE == 0) {
            const device uint* base_e = W2 + nt_glob * size_t(kC4W2_64Kt) * kC4TileU32s;
            for (uint kt = 0u; kt < 18u; ++kt) {
                const device uint* tp = base_e + size_t(kt) * kC4TileU32s;
                const uint sc_nib = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(tp + 32u);
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                    acc += scale_fp4_dot_safe<FAST_SC>(dy, c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu));
                }
            }
        } else if (MODE == 1) {
            const device uchar* b2_tbl = (BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w2_base_tbl_ptr) : nullptr;
            const uint rg = e * kDim + nt64 * 64u + r64;
            const uint base_w2 = resolve_b2_base_w2<BASE_MODE>(b2_tbl, e * kC4W2_64Nt + nt64, rg, c4_base_w2);
            const device uint* base_e = W2 + nt_glob * size_t(kP3B2W2SuperKt) * kP3B2TileU32s;
            for (uint kt = 0u; kt < 18u; ++kt) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                const uint s_16 = (sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                const uint s_8  = (s_16 >> (sub * 8u)) & 0xFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                    acc += scale_fp4_dot_safe<true>(dy, base_w2 + ((s_8 >> (2u * g)) & 3u));
                }
            }
            if (A.w2_b2_csr_ptr != 0ull) {
                const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
                const uint nt_id = e * kC4W2_64Nt + nt64;
                uint csr_magic = 0u;
                if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                    uint i0 = 0u, i1 = 0u;
                    const device ushort* row_val = nullptr;
                    b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                    for (uint i = i0; i < i1; ++i) {
                        const ushort ev = row_val[i];
                        const uint kg = ev & 0xFFu;
                        const uchar sc_true = uchar(ev >> 8u);
                        const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                        const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                        const uint ku = kg * 4u;
                        const float d = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                        acc = apply_b2_delta(acc, d, sc_true, base_w2);
                    }
                }
            }
        } else {
            const RegBmBlobPtrs rb = load_regbm_blob_ptrs(reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr));
            const uint4 hdr = rb.nt_step_hdr[nt_glob];
            const uint bm0 = hdr.x, bm1 = hdr.y, bm2 = hdr.z, nt_hit_base = hdr.w;
            const size_t stride_u32 = (MODE == 2) ? (size_t(kP3B2W2SuperKt) * kP3B2TileU32s) : size_t(kP3B1W2NtStrideU32);
            const device uint* base_e = W2 + nt_glob * stride_u32;
            const uint sc_base = (MODE == 2) ? c4_base_w2 : uint(kP3B1ScaleBase);

            for (uint kt = 0u; kt < 18u; ++kt) {
                uint sc_bits;
                const device uint4* wp;
                if (MODE == 2) {
                    const uint sup = kt >> 1, sub = kt & 1u;
                    const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                    sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                    wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                } else {
                    const uint sup = kt >> 2, sub = kt & 3u;
                    const device uint* sp = base_e + size_t(sup) * kP3B1TileU32s;
                    sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 4u)) & 0xFu;
                    wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                }
                #pragma clang loop unroll(full)
                for (uint s2 = 0u; s2 < 2u; ++s2) {
                    const uint step64 = kt * 2u + s2;
                    const bool step_hit = regbm_is_hit(bm0, bm1, bm2, step64);
                    uint4 tmask = uint4(0u);
                    uint ebase = 0u;
                    if (step_hit) {
                        const uint h_idx = nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64);
                        tmask = rb.hit_tid_mask[h_idx];
                        ebase = rb.hit_esc_base[h_idx];
                    }
                    #pragma clang loop unroll(full)
                    for (uint w_hlf = 0u; w_hlf < 2u; ++w_hlf) {
                        const uint g = s2 * 2u + w_hlf;
                        const uint ku = kt * 16u + g * 4u;
                        const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                        uint sc_u8 = (MODE == 2) ? (sc_base + ((sc_bits >> ((2u * g) & 31u)) & 3u)) : (sc_base + ((sc_bits >> (g & 31u)) & 1u));
                        sc_u8 = regbm_lookup_scale(sc_u8, step_hit, tmask, ebase, rb.esc_u8, (r64 << 1u) | w_hlf);
                        acc += scale_fp4_dot_safe<false>(dy, sc_u8);
                    }
                }
            }
        }
        tg.ry_slot[slot][lane] = float(bfloat(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float sum = 0.0f;
        for (uint s = 0u; s < topk; ++s) sum += tg.ry_slot[s][lane];
        const uint d_idx = nt32 * 32u + lane;
        if (A.has_shared == 3u) {
            const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
            Out_bf[d_idx] = bfloat(sum + float(ShW2Bf[d_idx]));
        } else if (A.has_shared == 2u) {
            const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
            const float sh = float(bfloat(ShW2Part[d_idx] + ShW2Part[kDim + d_idx]));
            Out_bf[d_idx] = bfloat(sum + sh);
        } else if (A.has_shared != 0u) {
            Out_routed[d_idx] = sum;
        } else {
            Out_bf[d_idx] = bfloat(sum);
        }
    }
}

kernel void p3_b1_w2_c4_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_c4_6sg_160tg_ext(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<1, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2m2_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<2, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b1m2_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<3, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_6sg_160tg_basent(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<1, true, 1>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_6sg_160tg_baser(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_6sg_160tg<1, true, 2>(A, tgid, sg, lane, tg);
}

// B=1 K-Halved Coalesced Shared W13 (Grid=(288, 2, 1) = 576 TGs, TG=256 thr = 8 rows/TG, 0 tgmem!)
// Each SG owns 1 row, 32 lanes sweep contiguous 32B groups with simd_sum (100% coalesced DRAM burst!)
kernel void p3_b1_shared_w13_khalf(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 8u + sg_id;
    const uint nt  = row >> 5;
    const uint kh  = tgid.y;
    const uint kg0 = kh * 80u, kg1 = kg0 + 80u;
    const device uint4* X   = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint4* w1r = reinterpret_cast<const device uint4*>(A.shared_w1_w) + size_t(row) * 320u;
    const device uint4* w3r = reinterpret_cast<const device uint4*>(A.shared_w3_w) + size_t(row) * 320u;
    const device uchar* s1b = reinterpret_cast<const device uchar*>(A.shared_w1_s2d) + size_t(nt) * 160u;
    const device uchar* s3b = reinterpret_cast<const device uchar*>(A.shared_w3_s2d) + size_t(nt) * 160u;
    float ga = 0.0f, ua = 0.0f;

    for (uint kg = kg0 + lane; kg < kg1; kg += 32u) {
        const uint4 w1a = w1r[kg * 2u], w1b = w1r[kg * 2u + 1u];
        const uint4 w3a = w3r[kg * 2u], w3b = w3r[kg * 2u + 1u];
        const uint ku = kg * 4u;
        const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
        const float dg = dot_fp8_x4_raw(w1a.x, float4(as_type<bfloat4>(x0.xy))) + dot_fp8_x4_raw(w1a.y, float4(as_type<bfloat4>(x0.zw)))
                       + dot_fp8_x4_raw(w1a.z, float4(as_type<bfloat4>(x1.xy))) + dot_fp8_x4_raw(w1a.w, float4(as_type<bfloat4>(x1.zw)))
                       + dot_fp8_x4_raw(w1b.x, float4(as_type<bfloat4>(x2.xy))) + dot_fp8_x4_raw(w1b.y, float4(as_type<bfloat4>(x2.zw)))
                       + dot_fp8_x4_raw(w1b.z, float4(as_type<bfloat4>(x3.xy))) + dot_fp8_x4_raw(w1b.w, float4(as_type<bfloat4>(x3.zw)));
        const float du = dot_fp8_x4_raw(w3a.x, float4(as_type<bfloat4>(x0.xy))) + dot_fp8_x4_raw(w3a.y, float4(as_type<bfloat4>(x0.zw)))
                       + dot_fp8_x4_raw(w3a.z, float4(as_type<bfloat4>(x1.xy))) + dot_fp8_x4_raw(w3a.w, float4(as_type<bfloat4>(x1.zw)))
                       + dot_fp8_x4_raw(w3b.x, float4(as_type<bfloat4>(x2.xy))) + dot_fp8_x4_raw(w3b.y, float4(as_type<bfloat4>(x2.zw)))
                       + dot_fp8_x4_raw(w3b.z, float4(as_type<bfloat4>(x3.xy))) + dot_fp8_x4_raw(w3b.w, float4(as_type<bfloat4>(x3.zw)));
        ga += scale_fp8_dot_safe(dg, s1b[kg]);
        ua += scale_fp8_dot_safe(du, s3b[kg]);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0u) {
        reinterpret_cast<device float*>(A.sh_part_g_ptr)[kh * kMoeInter + row] = ga;
        reinterpret_cast<device float*>(A.sh_part_u_ptr)[kh * kMoeInter + row] = ua;
    }
}

// B=1 K-Halved Coalesced Shared W2 (Grid=(640, 2, 1) = 1280 TGs, TG=256 thr = 8 rows/TG) with fused SwiGLU+act_quant
kernel void p3_b1_shared_w2_khalf_fused(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 8u + sg_id;
    const uint nt  = row >> 5;
    const uint kh  = tgid.y;
    const uint kg0 = kh * 36u, kg1 = kg0 + 36u;
    const device float* ShPartG = reinterpret_cast<const device float*>(A.sh_part_g_ptr);
    const device float* ShPartU = reinterpret_cast<const device float*>(A.sh_part_u_ptr);

    threadgroup bfloat Hs_bf[1152];
    for (uint g = sg_id; g < 36u; g += 8u) {
        const uint idx = (kg0 + g) * 32u + lane;
        const float h = exact_swiglu_weighted(
            ShPartG[idx] + ShPartG[kMoeInter + idx],
            ShPartU[idx] + ShPartU[kMoeInter + idx],
            1.0f, A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hs_bf[g * 32u + lane] = act_quant_bf16(h, sc_aq);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup uint4* Hs = reinterpret_cast<const threadgroup uint4*>(Hs_bf);
    const device uint4* w2r = reinterpret_cast<const device uint4*>(A.shared_w2_w) + size_t(row) * 144u;
    const device uchar* s2b = reinterpret_cast<const device uchar*>(A.shared_w2_s2d) + size_t(nt) * 72u;
    float ya = 0.0f;

    for (uint kg = kg0 + lane; kg < kg1; kg += 32u) {
        const uint4 wa = w2r[kg * 2u], wb = w2r[kg * 2u + 1u];
        const uint lu = (kg - kg0) * 4u;
        const uint4 x0 = Hs[lu], x1 = Hs[lu + 1u], x2 = Hs[lu + 2u], x3 = Hs[lu + 3u];
        const float dy = dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                       + dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)))
                       + dot_fp8_x4_raw(wb.x, float4(as_type<bfloat4>(x2.xy))) + dot_fp8_x4_raw(wb.y, float4(as_type<bfloat4>(x2.zw)))
                       + dot_fp8_x4_raw(wb.z, float4(as_type<bfloat4>(x3.xy))) + dot_fp8_x4_raw(wb.w, float4(as_type<bfloat4>(x3.zw)));
        ya += scale_fp8_dot_safe(dy, s2b[kg]);
    }
    ya = simd_sum(ya);
    if (lane == 0u) {
        reinterpret_cast<device float*>(A.sh_w2_part_ptr)[kh * kDim + row] = ya;
    }
}

kernel void p3_b1_final_add(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= kDim) return;
    const device float* Out_routed = reinterpret_cast<const device float*>(A.out_routed_ptr);
    const device float* ShW2Part   = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
    device bfloat* Out             = reinterpret_cast<device bfloat*>(A.out_ptr);
    const float sh = float(bfloat(ShW2Part[gid] + ShW2Part[kDim + gid]));
    Out[gid] = bfloat(Out_routed[gid] + sh);
}

// ============================================================================
// 4. REGIME B & C: ZERO-SPILL UNROLLED 4-SCALAR MR4 (m<=4) + BN=32 DUAL-HALF W2_MR4
//    (NO reg8 — permanently pruned per v3 Pillar 3!)
// ============================================================================

// 8-SG (256-thr) Zero-tgmem-Xs Dual-Half W13_MR4:
//   - half_id = sg_id >> 2 (half 0 = W1 gate ONLY, half 1 = W3 up ONLY), ks = sg_id & 3 (4 K-split SGs/half)
//   - Direct L1/SLC broadcast read of X[tok_sorted[r0+r]] -> ZERO Xs_sg tgmem, ZERO simdgroup_barrier inside K-loop!
//   - Dedicated rows==1 zero-branch fast path (exact same FP32 summation order!)
struct P3W13Mr4Tg {
    float ry[2][4][4][32];
};

template <int MODE, bool FAST_SC = true, bool OUT_FP32 = false, int BUCKET_ID = 0, int BASE_MODE = 0> // MODE: 0=C4, 1=B2
static inline void exec_w13_mr4(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W13Mr4Tg& tg)
{
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint half_id = sg_id >> 2;  // 0 = W1 (gate), 1 = W3 (up)
    const uint ks      = sg_id & 3u;  // 0..3 K-split
    const size_t nt_glob = size_t(e) * kC4W13Nt + nt;
    const uint nt_id = e * kC4W13Nt + nt;
    const device uchar* b2_tbl = (MODE == 1 && BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w13_base_tbl_ptr) : nullptr;
    const uint rg_k = (e * 2u + half_id) * kMoeInter + nt * 32u + lane;
    const uint base_w13_k = (MODE == 1) ? resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, half_id, rg_k, c4_base_w13) : c4_base_w13;

    const device uint4* X_dev  = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint* tok_s   = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
    const uint t0 = tok_s[r0 + 0u];
    const uint t1 = (rows > 1u) ? tok_s[r0 + 1u] : t0;
    const uint t2 = (rows > 2u) ? tok_s[r0 + 2u] : t0;
    const uint t3 = (rows > 3u) ? tok_s[r0 + 3u] : t0;
    const device uint* W13     = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws    = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq          = reinterpret_cast<device bfloat*>(A.hq_ptr);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const uint sc_off = half_id * 16u;

    if (MODE == 0) {
        const device uint* base_e = W13 + nt_glob * size_t(kC4W13Kt) * kC4TileU32s;
        const uint w_off = half_id ? 544u : 32u;
        if (rows == 1u) {
            const device uint4* x0_base = X_dev + size_t(t0) * 640u;
            for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
                const device uint* tp = base_e + size_t(kt) * kC4TileU32s;
                const uint sc_bits = (tp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(tp + w_off);
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const uint sc_u8 = c4_base_w13 + ((sc_bits >> (4u * g)) & 0xFu);
                    const float d0 = dot_fp4_group32_raw(wp[g * 32u + lane], x0_base[ku], x0_base[ku + 1u], x0_base[ku + 2u], x0_base[ku + 3u]);
                    a0 += scale_fp4_dot_safe<FAST_SC>(d0, sc_u8);
                }
            }
        } else {
            const device uint4* x0_base = X_dev + size_t(t0) * 640u;
            const device uint4* x1_base = X_dev + size_t(t1) * 640u;
            const device uint4* x2_base = X_dev + size_t(t2) * 640u;
            const device uint4* x3_base = X_dev + size_t(t3) * 640u;
            for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
                const device uint* tp = base_e + size_t(kt) * kC4TileU32s;
                const uint sc_bits = (tp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(tp + w_off);
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const uint sc_u8 = c4_base_w13 + ((sc_bits >> (4u * g)) & 0xFu);
                    const uint4 wv = wp[g * 32u + lane];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int u = 0; u < 4; ++u) {
                        const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                        const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                        const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                        const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                        const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                        #define P3_ACC_MR4(XR, D) { \
                            uint4 xv = XR[ku + u]; \
                            float4 x0 = float4(as_type<bfloat4>(xv.xy)); \
                            float4 x1 = float4(as_type<bfloat4>(xv.zw)); \
                            D = fma(x0.x, f0.x, fma(x0.y, f1.x, fma(x0.z, f2.x, fma(x0.w, f3.x, D)))); \
                            D = fma(x1.x, f0.y, fma(x1.y, f1.y, fma(x1.z, f2.y, fma(x1.w, f3.y, D)))); \
                        }
                        P3_ACC_MR4(x0_base, d0);
                        P3_ACC_MR4(x1_base, d1);
                        if (rows > 2u) P3_ACC_MR4(x2_base, d2);
                        if (rows > 3u) P3_ACC_MR4(x3_base, d3);
                        #undef P3_ACC_MR4
                    }
                    a0 += scale_fp4_dot_safe<FAST_SC>(d0, sc_u8);
                    a1 += scale_fp4_dot_safe<FAST_SC>(d1, sc_u8);
                    if (rows > 2u) a2 += scale_fp4_dot_safe<FAST_SC>(d2, sc_u8);
                    if (rows > 3u) a3 += scale_fp4_dot_safe<FAST_SC>(d3, sc_u8);
                }
            }
        }
    } else if (MODE == 1) {
        const device uint* base_e = W13 + nt_glob * size_t(kP3B2W13SuperKt) * kP3B2TileU32s;
        if (rows == 1u) {
            const device uint4* x0_base = X_dev + size_t(t0) * 640u;
            for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                const uint sc_bits = (((sp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u) + half_id * 128u;
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const uint sc_u8 = base_w13_k + ((sc_bits >> (2u * g)) & 3u);
                    const float d0 = dot_fp4_group32_raw(wp[g * 32u + lane], x0_base[ku], x0_base[ku + 1u], x0_base[ku + 2u], x0_base[ku + 3u]);
                    a0 += scale_fp4_dot_safe<true>(d0, sc_u8);
                }
            }
        } else {
            const device uint4* x0_base = X_dev + size_t(t0) * 640u;
            const device uint4* x1_base = X_dev + size_t(t1) * 640u;
            const device uint4* x2_base = X_dev + size_t(t2) * 640u;
            const device uint4* x3_base = X_dev + size_t(t3) * 640u;
            for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                const uint sc_bits = (((sp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u) + half_id * 128u;
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const uint sc_u8 = base_w13_k + ((sc_bits >> (2u * g)) & 3u);
                    const uint4 wv = wp[g * 32u + lane];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int u = 0; u < 4; ++u) {
                        const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                        const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                        const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                        const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                        const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                        #define P3_ACC_MR4(XR, D) { \
                            uint4 xv = XR[ku + u]; \
                            float4 x0 = float4(as_type<bfloat4>(xv.xy)); \
                            float4 x1 = float4(as_type<bfloat4>(xv.zw)); \
                            D = fma(x0.x, f0.x, fma(x0.y, f1.x, fma(x0.z, f2.x, fma(x0.w, f3.x, D)))); \
                            D = fma(x1.x, f0.y, fma(x1.y, f1.y, fma(x1.z, f2.y, fma(x1.w, f3.y, D)))); \
                        }
                        P3_ACC_MR4(x0_base, d0);
                        P3_ACC_MR4(x1_base, d1);
                        if (rows > 2u) P3_ACC_MR4(x2_base, d2);
                        if (rows > 3u) P3_ACC_MR4(x3_base, d3);
                        #undef P3_ACC_MR4
                    }
                    a0 += scale_fp4_dot_safe<true>(d0, sc_u8);
                    a1 += scale_fp4_dot_safe<true>(d1, sc_u8);
                    if (rows > 2u) a2 += scale_fp4_dot_safe<true>(d2, sc_u8);
                    if (rows > 3u) a3 += scale_fp4_dot_safe<true>(d3, sc_u8);
                }
            }
        }
    } else {
        const RegBmBlobPtrs rb = load_regbm_blob_ptrs(reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr));
        const uint4 hdr = rb.nt_step_hdr[nt_glob];
        const uint bm0 = hdr.x, bm1 = hdr.y, bm2 = hdr.z, nt_hit_base = hdr.w;
        const size_t stride_u32 = (MODE == 2) ? (size_t(kP3B2W13SuperKt) * kP3B2TileU32s) : size_t(kP3B1W13NtStrideU32);
        const device uint* base_e = W13 + nt_glob * stride_u32;
        const uint sc_base = (MODE == 2) ? c4_base_w13 : uint(kP3B1ScaleBase);
        const uint r_loc = half_id * 32u + lane;
        const device uint4* x0_base = X_dev + size_t(t0) * 640u;
        const device uint4* x1_base = X_dev + size_t(t1) * 640u;
        const device uint4* x2_base = X_dev + size_t(t2) * 640u;
        const device uint4* x3_base = X_dev + size_t(t3) * 640u;

        for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
            uint sc_bits;
            const device uint4* wp;
            if (MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                sc_bits = (((sp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u) + half_id * 128u;
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = base_e + size_t(sup) * kP3B1TileU32s;
                sc_bits = (((sp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 4u)) & 0xFu;
                wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u) + half_id * 128u;
            }
            #pragma clang loop unroll(full)
            for (uint s2 = 0u; s2 < 2u; ++s2) {
                const uint step64 = kt * 2u + s2;
                const bool step_hit = regbm_is_hit(bm0, bm1, bm2, step64);
                uint4 tmask = uint4(0u);
                uint ebase = 0u;
                if (step_hit) {
                    const uint h_idx = nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64);
                    tmask = rb.hit_tid_mask[h_idx];
                    ebase = rb.hit_esc_base[h_idx];
                }
                for (uint w_hlf = 0u; w_hlf < 2u; ++w_hlf) {
                    const uint g = s2 * 2u + w_hlf;
                    const uint ku = kt * 16u + g * 4u;
                    uint sc_u8 = (MODE == 2) ? (sc_base + ((sc_bits >> ((2u * g) & 31u)) & 3u)) : (sc_base + ((sc_bits >> (g & 31u)) & 1u));
                    sc_u8 = regbm_lookup_scale(sc_u8, step_hit, tmask, ebase, rb.esc_u8, (r_loc << 1u) | w_hlf);
                    const uint4 wv = wp[g * 32u + lane];
                    if (rows == 1u) {
                        const float d0 = dot_fp4_group32_raw(wv, x0_base[ku], x0_base[ku + 1u], x0_base[ku + 2u], x0_base[ku + 3u]);
                        a0 += scale_fp4_dot_safe<false>(d0, sc_u8);
                    } else {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int u = 0; u < 4; ++u) {
                            const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                            const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                            const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                            const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                            const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                            #define P3_ACC_MR4(XR, D) { \
                                uint4 xv = XR[ku + uint(u)]; \
                                float4 x0 = float4(as_type<bfloat4>(xv.xy)); \
                                float4 x1 = float4(as_type<bfloat4>(xv.zw)); \
                                D = fma(x0.x, f0.x, fma(x0.y, f1.x, fma(x0.z, f2.x, fma(x0.w, f3.x, D)))); \
                                D = fma(x1.x, f0.y, fma(x1.y, f1.y, fma(x1.z, f2.y, fma(x1.w, f3.y, D)))); \
                            }
                            P3_ACC_MR4(x0_base, d0);
                            P3_ACC_MR4(x1_base, d1);
                            if (rows > 2u) P3_ACC_MR4(x2_base, d2);
                            if (rows > 3u) P3_ACC_MR4(x3_base, d3);
                            #undef P3_ACC_MR4
                        }
                        a0 += scale_fp4_dot_safe<false>(d0, sc_u8);
                        a1 += scale_fp4_dot_safe<false>(d1, sc_u8);
                        if (rows > 2u) a2 += scale_fp4_dot_safe<false>(d2, sc_u8);
                        if (rows > 3u) a3 += scale_fp4_dot_safe<false>(d3, sc_u8);
                    }
                }
            }
        }
    }

    tg.ry[half_id][ks][0][lane] = a0;
    if (rows > 1u) tg.ry[half_id][ks][1][lane] = a1;
    if (rows > 2u) tg.ry[half_id][ks][2][lane] = a2;
    if (rows > 3u) tg.ry[half_id][ks][3][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < rows) {
        const uint r = sg_id;
        float gf = tg.ry[0][0][r][lane] + tg.ry[0][1][r][lane] + tg.ry[0][2][r][lane] + tg.ry[0][3][r][lane];
        float uf = tg.ry[1][0][r][lane] + tg.ry[1][1][r][lane] + tg.ry[1][2][r][lane] + tg.ry[1][3][r][lane];

        if (MODE == 1 && A.w13_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_e = W13 + nt_glob * size_t(kP3B2W13SuperKt) * kP3B2TileU32s;
                const device uint4* xr    = X_dev + size_t(tok_s[r0 + r]) * 640u;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                const uint base_w1_ep = resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, 0u, r1g, c4_base_w13);
                const uint base_w3_ep = resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, 1u, r3g, c4_base_w13);
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* w1p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    gf = apply_b2_delta(gf, dot_fp4_group32_raw(w1p[g * 32u + lane], xr[ku], xr[ku + 1u], xr[ku + 2u], xr[ku + 3u]), sc_true, base_w1_ep);
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* w3p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u) + 128u;
                    const uint ku = kg * 4u;
                    uf = apply_b2_delta(uf, dot_fp4_group32_raw(w3p[g * 32u + lane], xr[ku], xr[ku + 1u], xr[ku + 2u], xr[ku + 3u]), sc_true, base_w3_ep);
                }
            }
        }

        if (OUT_FP32) {
            device float* H_fp32 = reinterpret_cast<device float*>(A.hq_ptr);
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + nt * 32u + lane]             = gf;
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + kMoeInter + nt * 32u + lane] = uf;
        } else {
            const float h = exact_swiglu_weighted(gf, uf, rws[r0 + r], A.swiglu_limit);
            const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            const bfloat h_q = act_quant_bf16(h, sc_aq);
            Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = h_q;
            if ((A.flags & kP3FlagHqActiveMask) != 0u && A.hq_active_mask_ptr != 0ull) {
                const uint active_bits = uint32_t(simd_vote::vote_t(simd_ballot((as_type<uint16_t>(h_q) & 0x7FFFu) != 0u)));
                if (lane == 0u) {
                    reinterpret_cast<device uint32_t*>(A.hq_active_mask_ptr)[size_t(r0 + r) * kC4W13Nt + nt] = active_bits;
                }
            }
        }
    }
}

kernel void p3_w13_mr4_c4(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_c4_ext(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, false, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<2, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b1m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<3, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_c4_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_c4_ext_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, true, 0>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<2, true, true, 0>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b1m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<3, true, true, 0>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2_basent(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, false, 0, 1>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2_baser(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, false, 0, 2>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2_basent_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, true, 0, 1>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_b2_baser_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, true, 0, 2>(A, tgid, sg, lane, tg);
}

// Decoupled c==1 W13 bucket 6 (kP3BucketDirectM16) for B>=16 when MR4 > 0 tiles
kernel void p3_w13_mr1_c4(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, true, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_c4_ext(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, false, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_b2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_b2m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<2, true, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_b1m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<3, true, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_c4_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, true, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_c4_ext_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<0, false, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_b2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<1, true, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_b2m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<2, true, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr1_b1m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4<3, true, true, 6>(A, tgid, sg, lane, tg);
}

// BN=32 Dual-Half 6-SG (192-thr) Zero-tgmem-Hs W2_mr4: Grid=(80/B_n, n_mr, 1), 2 halves x 3 K-split SGs (18 / 3 = 6 EXACT tiles/SG!)
struct P3W2Mr4DualHalfTg {
    float ry[2][3][4][32];
};

template <int MODE, bool FAST_SC = true, bool OUT_FP32 = false, bool ATOMIC_ACC = false, int BUCKET_ID = 0, int BASE_MODE = 0, bool Y_MXFP8 = false> // 0=C4, 1=B2, 2=B2M2, 3=B1M2
static inline void exec_w2_mr4_dualhalf(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W2Mr4DualHalfTg& tg)
{
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
                                 + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64_start = ATOMIC_ACC ? p3_unpack_atomic_nt64_start(A.flags) : 0u;
    const uint nt64 = nt64_start + tgid.x;
    if (ATOMIC_ACC && nt64 >= kC4W2_64Nt) return;
    const uint rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint half_id = (sg_id >= 3u) ? 1u : 0u;  // 0 = low 32 rows, 1 = high 32 rows
    const uint ks      = sg_id - half_id * 3u;     // 0..2 K-split (18 / 3 = 6 exact tiles!)
    const uint r64     = (half_id << 5u) + lane;
    const size_t nt_glob = size_t(e) * kC4W2_64Nt + nt64;
    const uint nt_id = e * kC4W2_64Nt + nt64;
    const uint rg = e * kDim + nt64 * 64u + r64;
    const device uchar* b2_tbl = (MODE == 1 && BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w2_base_tbl_ptr) : nullptr;
    const uint base_w2 = (MODE == 1) ? resolve_b2_base_w2<BASE_MODE>(b2_tbl, nt_id, rg, c4_base_w2) : c4_base_w2;

    const device uint4* Hq_dev = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uint* W2      = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted    = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;

    if (MODE == 0 || MODE == 1) {
        if (rows == 1u) {
            const device uint4* h0_base = Hq_dev + size_t(r0) * 288u;
            for (uint kt = ks; kt < kC4W2_64Kt; kt += 3u) {
                uint sc_bits;
                const device uint4* wp;
                if (MODE == 0) {
                    const device uint* tp = W2 + (nt_glob * size_t(kC4W2_64Kt) + kt) * kC4TileU32s;
                    sc_bits = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                    wp = reinterpret_cast<const device uint4*>(tp + 32u);
                } else {
                    const uint sup = kt >> 1, sub = kt & 1u;
                    const device uint* sp = W2 + (nt_glob * size_t(kP3B2W2SuperKt) + sup) * kP3B2TileU32s;
                    sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                    wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                }
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const uint sc_u8 = (MODE == 0)
                        ? (c4_base_w2 + ((sc_bits >> (4u * g)) & 0xFu))
                        : (base_w2 + ((sc_bits >> (2u * g)) & 3u));
                    const float d0 = dot_fp4_group32_raw(wp[g * 64u + r64], h0_base[ku], h0_base[ku + 1u], h0_base[ku + 2u], h0_base[ku + 3u]);
                    y0 += scale_fp4_dot_safe<(MODE == 1) || FAST_SC>(d0, sc_u8);
                }
            }
        } else {
            const device uint4* h0_base = Hq_dev + size_t(r0 + 0u) * 288u;
            const device uint4* h1_base = Hq_dev + size_t(r0 + 1u) * 288u;
            const device uint4* h2_base = Hq_dev + size_t(r0 + 2u) * 288u;
            const device uint4* h3_base = Hq_dev + size_t(r0 + 3u) * 288u;
            for (uint kt = ks; kt < kC4W2_64Kt; kt += 3u) {
                uint sc_bits;
                const device uint4* wp;
                if (MODE == 0) {
                    const device uint* tp = W2 + (nt_glob * size_t(kC4W2_64Kt) + kt) * kC4TileU32s;
                    sc_bits = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                    wp = reinterpret_cast<const device uint4*>(tp + 32u);
                } else {
                    const uint sup = kt >> 1, sub = kt & 1u;
                    const device uint* sp = W2 + (nt_glob * size_t(kP3B2W2SuperKt) + sup) * kP3B2TileU32s;
                    sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                    wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                }

                for (uint g = 0u; g < 4u; ++g) {
                    const uint ku = kt * 16u + g * 4u;
                    const uint sc_u8 = (MODE == 0)
                        ? (c4_base_w2 + ((sc_bits >> (4u * g)) & 0xFu))
                        : (base_w2 + ((sc_bits >> (2u * g)) & 3u));
                    const uint4 wv = wp[g * 64u + r64];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int u = 0; u < 4; ++u) {
                        const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                        const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                        const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                        const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                        const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                        #define P3_ACC_W2MR4(HR, D) { \
                            uint4 hv = HR[ku + u]; \
                            float4 a0 = float4(as_type<bfloat4>(hv.xy)); \
                            float4 a1 = float4(as_type<bfloat4>(hv.zw)); \
                            D = fma(a0.x, f0.x, fma(a0.y, f1.x, fma(a0.z, f2.x, fma(a0.w, f3.x, D)))); \
                            D = fma(a1.x, f0.y, fma(a1.y, f1.y, fma(a1.z, f2.y, fma(a1.w, f3.y, D)))); \
                        }
                        P3_ACC_W2MR4(h0_base, d0);
                        P3_ACC_W2MR4(h1_base, d1);
                        if (rows > 2u) P3_ACC_W2MR4(h2_base, d2);
                        if (rows > 3u) P3_ACC_W2MR4(h3_base, d3);
                        #undef P3_ACC_W2MR4
                    }
                    y0 += scale_fp4_dot_safe<(MODE == 1) || FAST_SC>(d0, sc_u8);
                    y1 += scale_fp4_dot_safe<(MODE == 1) || FAST_SC>(d1, sc_u8);
                    if (rows > 2u) y2 += scale_fp4_dot_safe<(MODE == 1) || FAST_SC>(d2, sc_u8);
                    if (rows > 3u) y3 += scale_fp4_dot_safe<(MODE == 1) || FAST_SC>(d3, sc_u8);
                }
            }
        }
    } else {
        const RegBmBlobPtrs rb = load_regbm_blob_ptrs(reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr));
        const uint4 hdr = rb.nt_step_hdr[nt_glob];
        const uint bm0 = hdr.x, bm1 = hdr.y, bm2 = hdr.z, nt_hit_base = hdr.w;
        const size_t stride_u32 = (MODE == 2) ? (size_t(kP3B2W2SuperKt) * kP3B2TileU32s) : size_t(kP3B1W2NtStrideU32);
        const device uint* base_e = W2 + nt_glob * stride_u32;
        const uint sc_base = (MODE == 2) ? c4_base_w2 : uint(kP3B1ScaleBase);
        const device uint4* h0_base = Hq_dev + size_t(r0 + 0u) * 288u;
        const device uint4* h1_base = Hq_dev + size_t(r0 + 1u) * 288u;
        const device uint4* h2_base = Hq_dev + size_t(r0 + 2u) * 288u;
        const device uint4* h3_base = Hq_dev + size_t(r0 + 3u) * 288u;

        for (uint kt = ks; kt < kC4W2_64Kt; kt += 3u) {
            uint sc_bits;
            const device uint4* wp;
            if (MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
                wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = base_e + size_t(sup) * kP3B1TileU32s;
                sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 4u)) & 0xFu;
                wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
            }
            #pragma clang loop unroll(full)
            for (uint s2 = 0u; s2 < 2u; ++s2) {
                const uint step64 = kt * 2u + s2;
                const bool step_hit = regbm_is_hit(bm0, bm1, bm2, step64);
                uint4 tmask = uint4(0u);
                uint ebase = 0u;
                if (step_hit) {
                    const uint h_idx = nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64);
                    tmask = rb.hit_tid_mask[h_idx];
                    ebase = rb.hit_esc_base[h_idx];
                }
                for (uint w_hlf = 0u; w_hlf < 2u; ++w_hlf) {
                    const uint g = s2 * 2u + w_hlf;
                    const uint ku = kt * 16u + g * 4u;
                    uint sc_u8 = (MODE == 2) ? (sc_base + ((sc_bits >> ((2u * g) & 31u)) & 3u)) : (sc_base + ((sc_bits >> (g & 31u)) & 1u));
                    sc_u8 = regbm_lookup_scale(sc_u8, step_hit, tmask, ebase, rb.esc_u8, (r64 << 1u) | w_hlf);
                    const uint4 wv = wp[g * 64u + r64];
                    if (rows == 1u) {
                        const float d0 = dot_fp4_group32_raw(wv, h0_base[ku], h0_base[ku + 1u], h0_base[ku + 2u], h0_base[ku + 3u]);
                        y0 += scale_fp4_dot_safe<false>(d0, sc_u8);
                    } else {
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int u = 0; u < 4; ++u) {
                            const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                            const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                            const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                            const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                            const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                            #define P3_ACC_W2MR4(HR, D) { \
                                uint4 hv = HR[ku + uint(u)]; \
                                float4 a0 = float4(as_type<bfloat4>(hv.xy)); \
                                float4 a1 = float4(as_type<bfloat4>(hv.zw)); \
                                D = fma(a0.x, f0.x, fma(a0.y, f1.x, fma(a0.z, f2.x, fma(a0.w, f3.x, D)))); \
                                D = fma(a1.x, f0.y, fma(a1.y, f1.y, fma(a1.z, f2.y, fma(a1.w, f3.y, D)))); \
                            }
                            P3_ACC_W2MR4(h0_base, d0);
                            P3_ACC_W2MR4(h1_base, d1);
                            if (rows > 2u) P3_ACC_W2MR4(h2_base, d2);
                            if (rows > 3u) P3_ACC_W2MR4(h3_base, d3);
                            #undef P3_ACC_W2MR4
                        }
                        y0 += scale_fp4_dot_safe<false>(d0, sc_u8);
                        y1 += scale_fp4_dot_safe<false>(d1, sc_u8);
                        if (rows > 2u) y2 += scale_fp4_dot_safe<false>(d2, sc_u8);
                        if (rows > 3u) y3 += scale_fp4_dot_safe<false>(d3, sc_u8);
                    }
                }
            }
        }
    }

    tg.ry[half_id][ks][0][lane] = y0;
    if (rows > 1u) tg.ry[half_id][ks][1][lane] = y1;
    if (rows > 2u) tg.ry[half_id][ks][2][lane] = y2;
    if (rows > 3u) tg.ry[half_id][ks][3][lane] = y3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = ks; r < rows; r += 3u) {
        float acc = tg.ry[half_id][0][r][lane] + tg.ry[half_id][1][r][lane]
                  + tg.ry[half_id][2][r][lane];

        if (MODE == 1 && A.w2_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_e = W2 + nt_glob * size_t(kP3B2W2SuperKt) * kP3B2TileU32s;
                const device uint4* hr    = Hq_dev + size_t(r0 + r) * 288u;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    acc = apply_b2_delta(acc, dot_fp4_group32_raw(wp[g * 64u + r64], hr[ku], hr[ku + 1u], hr[ku + 2u], hr[ku + 3u]), sc_true, base_w2);
                }
            }
        }

        if (ATOMIC_ACC) {
            const uint band_cols = p3_unpack_atomic_band_nt(A.flags) * 64u;
            const device uint* tok_sorted = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
            device atomic_float* sub_band = reinterpret_cast<device atomic_float*>(A.y_sorted_ptr);
            const uint tok = tok_sorted[r0 + r];
            if (tok < A.B) {
                const size_t off = size_t(tok) * size_t(band_cols) + size_t(tgid.x) * 64u + size_t(r64);
                atomic_fetch_add_explicit(&sub_band[off], acc, memory_order_relaxed);
            }
        } else if (OUT_FP32) {
            device float* Y_fp32 = reinterpret_cast<device float*>(A.y_sorted_ptr);
            Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + r64] = acc;
        } else if (Y_MXFP8) {
            // Each half_id (0 or 1) has 32 lanes owning exactly 1 MXFP8 group of 32 along D (0% cross-token leak!)
            device uint8_t* yrow = reinterpret_cast<device uint8_t*>(A.y_sorted_ptr)
                + size_t(r0 + r) * size_t(kV41Mxfp8YSortedRowBytes);
            const float amax = metal::max(simd_max(metal::isnan(acc) ? 0.0f : metal::fabs(acc)), 1e-4f);
            const int sc_e = v41_act_scale_exp(amax);
            yrow[nt64 * 64u + r64] = v41_act_f32_to_e4m3fn_poszero(acc, sc_e);
            if (lane == 0u) {
                yrow[kDim + nt64 * 2u + half_id] = uint8_t(sc_e + 127);
            }
        } else {
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + r64] = bfloat(acc);
        }
    }
}

kernel void p3_w2_mr4_c4(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_ext(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, false, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<2, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b1m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<3, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_ext_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<2, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b1m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<3, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, true, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_ext_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, false, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2m2_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<2, true, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b1m2_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<3, true, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_basent(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, false, false, 0, 1, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_baser(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, false, false, 0, 2, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_basent_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, true, false, 0, 1, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_baser_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, true, false, 0, 2, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_mxfp8(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, true, false, false, 0, 0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_c4_ext_mxfp8(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, false, false, false, 0, 0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_b2_mxfp8(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, false, false, 0, 0, true>(A, tgid, sg, lane, tg);
}

// NP-4 / RT1-D2-11 Decoupled W2_mr1 (c==1 ONLY, bucket 6 = kP3BucketDirectM16, 768 B tgmem, 0 B stack!):
struct P3W2Mr1DualHalfTg {
    float ry[2][3][32];
};

template <int MODE, bool FAST_SC = true, bool OUT_FP32 = false>
static inline void exec_w2_mr1_dualhalf(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W2Mr1DualHalfTg& tg)
{
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
                                 + kP3BucketDirectM16 * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint half_id = (sg_id >= 3u) ? 1u : 0u;
    const uint ks      = sg_id - half_id * 3u;
    const uint r64     = (half_id << 5u) + lane;

    const device uint4* Hq_dev = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uint* W2      = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted    = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    float y0 = 0.0f;
    const device uint4* h0_base = Hq_dev + size_t(r0) * 288u;
    for (uint kt = ks; kt < kC4W2_64Kt; kt += 3u) {
        uint sc_bits;
        const device uint4* wp;
        if (MODE == 0) {
            const device uint* tp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kC4TileU32s;
            sc_bits = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
            wp = reinterpret_cast<const device uint4*>(tp + 32u);
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
            sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
            wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
        }
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 4u; ++g) {
            const uint ku = kt * 16u + g * 4u;
            const uint sc_u8 = (MODE == 0)
                ? (c4_base_w2 + ((sc_bits >> (4u * g)) & 0xFu))
                : (c4_base_w2 + ((sc_bits >> (2u * g)) & 3u));
            const float d0 = dot_fp4_group32_raw(wp[g * 64u + r64], h0_base[ku], h0_base[ku + 1u], h0_base[ku + 2u], h0_base[ku + 3u]);
            y0 += scale_fp4_dot_safe<(MODE == 1) || FAST_SC>(d0, sc_u8);
        }
    }

    tg.ry[half_id][ks][lane] = y0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ks == 0u) {
        float acc = tg.ry[half_id][0][lane] + tg.ry[half_id][1][lane] + tg.ry[half_id][2][lane];
        if (MODE == 1 && A.w2_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            const uint nt_id = e * kC4W2_64Nt + nt64;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
                const uint rg = e * kDim + nt64 * 64u + r64;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    acc = apply_b2_delta(acc, dot_fp4_group32_raw(wp[g * 64u + r64], h0_base[ku], h0_base[ku + 1u], h0_base[ku + 2u], h0_base[ku + 3u]), sc_true, c4_base_w2);
                }
            }
        }
        if (OUT_FP32) {
            device float* Y_fp32 = reinterpret_cast<device float*>(A.y_sorted_ptr);
            Y_fp32[size_t(r0) * kDim + nt64 * 64u + r64] = acc;
        } else {
            Y_sorted[size_t(r0) * kDim + nt64 * 64u + r64] = bfloat(acc);
        }
    }
}

kernel void p3_w2_mr1_c4(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr1DualHalfTg tg;
    exec_w2_mr1_dualhalf<0, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_c4_ext(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr1DualHalfTg tg;
    exec_w2_mr1_dualhalf<0, false, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr1DualHalfTg tg;
    exec_w2_mr1_dualhalf<1, true, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_c4_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr1DualHalfTg tg;
    exec_w2_mr1_dualhalf<0, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_c4_ext_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr1DualHalfTg tg;
    exec_w2_mr1_dualhalf<0, false, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr1DualHalfTg tg;
    exec_w2_mr1_dualhalf<1, true, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b2m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<2, true, false, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b1m2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<3, true, false, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b2m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<2, true, true, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b1m2_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<3, true, true, false, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_c4_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, true, false, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_c4_ext_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<0, false, false, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b2_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<1, true, false, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b2m2_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<2, true, false, true, 6>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr1_b1m2_atomic(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4DualHalfTg tg;
    exec_w2_mr4_dualhalf<3, true, false, true, 6>(A, tgid, sg, lane, tg);
}

// ============================================================================
// 5. REGIME B & C: 16 KB SINGLE-cT NAX W13_cat64 & W2_64 FOR BM in {16,32,48,64}
//    Both C4 (MODE=0) and B2+PostDelta (MODE=1), 100% branchless inside K-loop!
//    NP-4 / RT2-D2 Suites 2a/2b:
//      - BM16_std  (NSG=4, BK=32, 8 KiB tgmem, 0 B stack): bucket 1 (n_tiles > 4 C4 / > 6 B2)
//      - BM16_fast (NSG=8, BK=64, 16 KiB tgmem, 0 B stack): bucket 5 (STRICTLY n_tiles <= 4 C4 / <= 6 B2!)
// ============================================================================

template <int BM, int BUCKET_ID, int MODE, int NSG, bool FAST_SC = true, bool OUT_FP32 = false, bool RF2X = false, int BK = ((BM == 16) ? 32 : 64), int BASE_MODE = 0, int PAD_BK = 64> // MODE: 0=C4, 1=B2, 2=RegBM_B2, 3=RegBM_B1
static inline void exec_w13_nax(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64;
    constexpr int WS_STRIDE = (BK == 64) ? PAD_BK : BK;
    constexpr bool kSingleBufPad = (BK == 64 && PAD_BK > 64);
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    constexpr uint kBufElems = uint(BN * WS_STRIDE); // 2048 bf16 (4 KB) for BK=32, 4096 bf16 (8 KB) for BK=64
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = kSingleBufPad ? Ws0 : (Ws0 + kBufElems);

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const size_t nt_glob = size_t(e) * kC4W13Nt + nt;
    const uint nt_id = e * kC4W13Nt + nt;
    const device uchar* b2_tbl = (MODE == 1 && BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w13_base_tbl_ptr) : nullptr;

    device bfloat* X_sorted  = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13   = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws  = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq        = reinterpret_cast<device bfloat*>(A.hq_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    const array<int, 2> ws_strides = {1, WS_STRIDE};
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>(), ws_strides).template slice<BK, BN>(0, 0);
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>(), ws_strides).template slice<BK, BN>(0, 0);
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    RegBmBlobPtrs rb{};
    uint bm0 = 0u, bm1 = 0u, bm2 = 0u, nt_hit_base = 0u;
    if constexpr (MODE == 2 || MODE == 3) {
        rb = load_regbm_blob_ptrs(reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr));
        const uint4 hdr = rb.nt_step_hdr[nt_glob];
        bm0 = hdr.x; bm1 = hdr.y; bm2 = hdr.z; nt_hit_base = hdr.w;
    }
    bool cached_hit = false;
    uint4 cached_tmask = uint4(0u);
    uint cached_ebase = 0u;
    auto refresh_step64_cache = [&](uint step64) {
        if constexpr (MODE == 2 || MODE == 3) {
            cached_hit = regbm_is_hit(bm0, bm1, bm2, step64);
            if (cached_hit) {
                const uint h_idx = nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64);
                cached_tmask = rb.hit_tid_mask[h_idx];
                cached_ebase = rb.hit_esc_base[h_idx];
            }
        }
    };

    constexpr bool kFast = (MODE == 1) || (FAST_SC && MODE != 2 && MODE != 3);
    constexpr uint kSteps = kDim / uint(BK); // 160 for BK=32, 80 for BK=64

    auto load_w = [&](uint step, threadgroup bfloat* Wdst) {
        if constexpr (BK == 32 && NSG == 4) {
            const uint step64 = step >> 1;
            const uint kt = step >> 2, g = step & 3u;
            const uint r_loc = tid >> 1, q_hlf = tid & 1u, is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
            const uint tid64 = (r_loc << 1u) | (step & 1u);
            if ((step & 1u) == 0u) {
                refresh_step64_cache(step64);
            }
            uint sc_u8;
            uint2 w2;
            if constexpr (MODE == 0) {
                const device uint* tp = W13 + (nt_glob * size_t(kC4W13Kt) + kt) * kC4TileU32s;
                const uint sc_nib = (tp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w13 + ((sc_nib >> (4u * g)) & 0xFu);
                w2    = reinterpret_cast<const device uint2*>(tp + (is_w3 ? 544u : 32u))[(g * 32u + r32) * 2u + q_hlf];
            } else if constexpr (MODE == 1 || MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = W13 + (nt_glob * size_t(kP3B2W13SuperKt) + sup) * kP3B2TileU32s;
                const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                const uint rg_k = (e * 2u + is_w3) * kMoeInter + nt * 32u + r32;
                const uint b_w13 = (MODE == 1) ? resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, is_w3, rg_k, c4_base_w13) : c4_base_w13;
                sc_u8 = b_w13 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(is_w3 * 128u + g * 32u + r32) * 2u + q_hlf];
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = W13 + nt_glob * size_t(kP3B1W13NtStrideU32) + size_t(sup) * kP3B1TileU32s;
                const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                const uint b1_sh = (sub * 4u + g) & 31u;
                sc_u8 = uint(kP3B1ScaleBase) + ((s16 >> b1_sh) & 1u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(is_w3 * 128u + g * 32u + r32) * 2u + q_hlf];
            }
            if constexpr (MODE == 2 || MODE == 3) {
                sc_u8 = regbm_lookup_scale(sc_u8, cached_hit, cached_tmask, cached_ebase, rb.esc_u8, tid64);
            }
            threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 32u + q_hlf * 16u);
            bfloat4 a, b;
            decode_fp4_x8_vec_safe<kFast>(w2.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
            decode_fp4_x8_vec_safe<kFast>(w2.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
        } else if constexpr (BK == 64 && NSG == 4) {
            const uint kt = step >> 1;
            const bool use_remap = (BK == 64 && PAD_BK > 64);
            const uint r_loc = use_remap ? (((tid >> 6u) << 5u) | (tid & 31u)) : (tid >> 1u);
            const uint w_hlf = use_remap ? ((tid >> 5u) & 1u) : (tid & 1u);
            const uint is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
            const uint g = (step & 1u) * 2u + w_hlf;
            refresh_step64_cache(step);
            uint sc_u8;
            uint4 wv;
            if constexpr (MODE == 0) {
                const device uint* tp = W13 + (nt_glob * size_t(kC4W13Kt) + kt) * kC4TileU32s;
                const uint sc_nib = (tp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w13 + ((sc_nib >> (4u * g)) & 0xFu);
                wv    = reinterpret_cast<const device uint4*>(tp + (is_w3 ? 544u : 32u))[g * 32u + r32];
            } else if constexpr (MODE == 1 || MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = W13 + (nt_glob * size_t(kP3B2W13SuperKt) + sup) * kP3B2TileU32s;
                const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                const uint rg_k = (e * 2u + is_w3) * kMoeInter + nt * 32u + r32;
                const uint b_w13 = (MODE == 1) ? resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, is_w3, rg_k, c4_base_w13) : c4_base_w13;
                sc_u8 = b_w13 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
                wv    = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = W13 + nt_glob * size_t(kP3B1W13NtStrideU32) + size_t(sup) * kP3B1TileU32s;
                const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                const uint b1_sh = (sub * 4u + g) & 31u;
                sc_u8 = uint(kP3B1ScaleBase) + ((s16 >> b1_sh) & 1u);
                wv    = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
            }
            if constexpr (MODE == 2 || MODE == 3) {
                sc_u8 = regbm_lookup_scale(sc_u8, cached_hit, cached_tmask, cached_ebase, rb.esc_u8, tid);
            }
            if constexpr (WS_STRIDE == 66) {
                threadgroup bfloat2* wd2 = reinterpret_cast<threadgroup bfloat2*>(Wdst + r_loc * uint(WS_STRIDE) + w_hlf * 32u);
                bfloat4 a, b;
                decode_fp4_x8_vec_safe<kFast>(wv.x, sc_u8, a, b); wd2[0] = a.xy; wd2[1] = a.zw; wd2[2] = b.xy; wd2[3] = b.zw;
                decode_fp4_x8_vec_safe<kFast>(wv.y, sc_u8, a, b); wd2[4] = a.xy; wd2[5] = a.zw; wd2[6] = b.xy; wd2[7] = b.zw;
                decode_fp4_x8_vec_safe<kFast>(wv.z, sc_u8, a, b); wd2[8] = a.xy; wd2[9] = a.zw; wd2[10] = b.xy; wd2[11] = b.zw;
                decode_fp4_x8_vec_safe<kFast>(wv.w, sc_u8, a, b); wd2[12] = a.xy; wd2[13] = a.zw; wd2[14] = b.xy; wd2[15] = b.zw;
            } else {
                threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * uint(WS_STRIDE) + w_hlf * 32u);
                bfloat4 a, b;
                decode_fp4_x8_vec_safe<kFast>(wv.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
                decode_fp4_x8_vec_safe<kFast>(wv.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
                decode_fp4_x8_vec_safe<kFast>(wv.z, sc_u8, a, b); wd4[4] = a; wd4[5] = b;
                decode_fp4_x8_vec_safe<kFast>(wv.w, sc_u8, a, b); wd4[6] = a; wd4[7] = b;
            }
        } else {
            // BK == 64 && NSG == 8 (256 thr): 16 FP4 weights/thread for C4, B2, B2-RegBM, B1-RegBM (0 B AGX3 stack!)
            const uint kt = step >> 1;
            const uint r_loc = tid >> 2, q_k = tid & 3u;
            const uint w_hlf = q_k >> 1, q_sub = q_k & 1u;
            const uint is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
            const uint g = (step & 1u) * 2u + w_hlf;
            refresh_step64_cache(step);
            uint sc_u8;
            uint2 w2;
            if constexpr (MODE == 0) {
                const device uint* tp = W13 + (nt_glob * size_t(kC4W13Kt) + kt) * kC4TileU32s;
                const uint sc_nib = (tp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w13 + ((sc_nib >> (4u * g)) & 0xFu);
                w2    = reinterpret_cast<const device uint2*>(tp + (is_w3 ? 544u : 32u))[(g * 32u + r32) * 2u + q_sub];
            } else if constexpr (MODE == 1 || MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = W13 + (nt_glob * size_t(kP3B2W13SuperKt) + sup) * kP3B2TileU32s;
                const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w13 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(is_w3 * 128u + g * 32u + r32) * 2u + q_sub];
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = W13 + nt_glob * size_t(kP3B1W13NtStrideU32) + size_t(sup) * kP3B1TileU32s;
                const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                const uint b1_sh = (sub * 4u + g) & 31u;
                sc_u8 = uint(kP3B1ScaleBase) + ((s16 >> b1_sh) & 1u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(is_w3 * 128u + g * 32u + r32) * 2u + q_sub];
            }
            if constexpr (MODE == 2 || MODE == 3) {
                sc_u8 = regbm_lookup_scale(sc_u8, cached_hit, cached_tmask, cached_ebase, rb.esc_u8, (r_loc << 1u) | w_hlf);
            }
            threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + q_k * 16u);
            bfloat4 a, b;
            decode_fp4_x8_vec_safe<kFast>(w2.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
            decode_fp4_x8_vec_safe<kFast>(w2.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
        }
    };

    if constexpr (kSingleBufPad) {
        // Single-buffered padded Ws0 keeps TGMem strictly <= 16 KiB (tg_pool[4096]) for PAD_BK in {66,68,72}
        for (uint s = 0u; s < kSteps; ++s) {
            load_w(s, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA, tB0, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (RF2X) {
        load_w(0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // NP-7 (RT1-D2-19): B2_rf2x_naive strictly for M >= 8192 burst (0 s16hoist, 0 bit diffs!).
        uint s = 0u;
        for (; s + 2u < kSteps; s += 2u) {
            auto sA0_step = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA0_step, tB0, cT);
            load_w(s + 1u, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA1_step = tA.slice<BK, BM>(int((s + 1u) * uint(BK)), int(r0));
            op.run(sA1_step, tB1, cT);
            load_w(s + 2u, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (s + 1u < kSteps) {
            auto sA0_step = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA0_step, tB0, cT);
            load_w(s + 1u, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA1_step = tA.slice<BK, BM>(int((s + 1u) * uint(BK)), int(r0));
            op.run(sA1_step, tB1, cT);
        } else if (s < kSteps) {
            auto sA0_step = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA0_step, tB0, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        load_w(0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (uint s = 0u; s < kSteps; ++s) {
            if (s + 1u < kSteps) load_w(s + 1u, (buf == 0) ? Ws1 : Ws0);
            auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Post-K-Loop Sparse Escape Delta Correction (B2 MODE=1 ONLY — amortized across all rows of tile!)
    if constexpr (MODE == 1) {
        if (A.w13_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* Xu4   = reinterpret_cast<const device uint4*>(A.x_sorted_ptr);
                const device uint* base_e = W13 + nt_glob * size_t(kP3B2W13SuperKt) * kP3B2TileU32s;

                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                const uint base_w1_ep = resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, 0u, r1g, c4_base_w13);
                const uint base_w3_ep = resolve_b2_base_w13<BASE_MODE>(b2_tbl, nt_id, 1u, r3g, c4_base_w13);
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                    for (uint r = sg_id; r < rows; r += uint(NSG)) {
                        const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                        tg_pool[r * 64u + lane] = apply_b2_delta(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, base_w1_ep);
                    }
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                    for (uint r = sg_id; r < rows; r += uint(NSG)) {
                        const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                        tg_pool[r * 64u + 32u + lane] = apply_b2_delta(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, base_w3_ep);
                    }
                }
            }
        }
    }

    if (OUT_FP32) {
        device float* H_fp32 = reinterpret_cast<device float*>(A.hq_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + nt * 32u + lane]             = tg_pool[r * 64u + lane];
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + kMoeInter + nt * 32u + lane] = tg_pool[r * 64u + 32u + lane];
        }
    } else {
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            const float h = exact_swiglu_weighted(tg_pool[r * 64u + lane], tg_pool[r * 64u + 32u + lane], rws[r0 + r], A.swiglu_limit);
            const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            const bfloat h_q = act_quant_bf16(h, sc_aq);
            Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = h_q;
            if ((A.flags & kP3FlagHqActiveMask) != 0u && A.hq_active_mask_ptr != 0ull) {
                const uint active_bits = uint32_t(simd_vote::vote_t(simd_ballot((as_type<uint16_t>(h_q) & 0x7FFFu) != 0u)));
                if (lane == 0u) {
                    reinterpret_cast<device uint32_t*>(A.hq_active_mask_ptr)[size_t(r0 + r) * kC4W13Nt + nt] = active_bits;
                }
            }
        }
    }
}

template <int BM, int BUCKET_ID, int MODE, int NSG, bool FAST_SC = true, bool OUT_FP32 = false, bool ATOMIC_ACC = false, bool RF2X = false, int BK = ((BM == 16) ? 32 : 64), int BASE_MODE = 0, int PAD_BK = 64, bool Y_MXFP8 = false> // MODE: 0=C4, 1=B2, 2=RegBM_B2, 3=RegBM_B1
static inline void exec_w2_nax(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64;
    constexpr int WS_STRIDE = (BK == 64) ? PAD_BK : BK;
    constexpr bool kSingleBufPad = (BK == 64 && PAD_BK > 64);
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    constexpr uint kBufElems = uint(BN * WS_STRIDE);
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = kSingleBufPad ? Ws0 : (Ws0 + kBufElems);

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64_start = ATOMIC_ACC ? p3_unpack_atomic_nt64_start(A.flags) : 0u;
    const uint nt64 = nt64_start + tgid.x;
    if (ATOMIC_ACC && nt64 >= kC4W2_64Nt) return;
    const uint rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const size_t nt_glob = size_t(e) * kC4W2_64Nt + nt64;
    const uint nt_id = e * kC4W2_64Nt + nt64;
    const device uchar* b2_tbl = (MODE == 1 && BASE_MODE != 0) ? reinterpret_cast<const device uchar*>(A.w2_base_tbl_ptr) : nullptr;

    device bfloat* Hq        = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2    = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted  = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    const array<int, 2> ws_strides = {1, WS_STRIDE};
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>(), ws_strides).template slice<BK, BN>(0, 0);
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>(), ws_strides).template slice<BK, BN>(0, 0);
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    RegBmBlobPtrs rb{};
    uint bm0 = 0u, bm1 = 0u, bm2 = 0u, nt_hit_base = 0u;
    if constexpr (MODE == 2 || MODE == 3) {
        rb = load_regbm_blob_ptrs(reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr));
        const uint4 hdr = rb.nt_step_hdr[nt_glob];
        bm0 = hdr.x; bm1 = hdr.y; bm2 = hdr.z; nt_hit_base = hdr.w;
    }
    bool cached_hit = false;
    uint4 cached_tmask = uint4(0u);
    uint cached_ebase = 0u;
    auto refresh_step64_cache = [&](uint step64) {
        if constexpr (MODE == 2 || MODE == 3) {
            cached_hit = regbm_is_hit(bm0, bm1, bm2, step64);
            if (cached_hit) {
                const uint h_idx = nt_hit_base + regbm_hit_rank(bm0, bm1, bm2, step64);
                cached_tmask = rb.hit_tid_mask[h_idx];
                cached_ebase = rb.hit_esc_base[h_idx];
            }
        }
    };

    constexpr bool kFast = (MODE == 1) || (FAST_SC && MODE != 2 && MODE != 3);
    constexpr uint kSteps = kMoeInter / uint(BK); // 72 for BK=32, 36 for BK=64

    auto load_w2 = [&](uint step, threadgroup bfloat* Wdst) {
        if constexpr (BK == 32 && NSG == 4) {
            const uint step64 = step >> 1;
            const uint kt = step >> 2, g = step & 3u;
            const uint r_loc = tid >> 1, q_hlf = tid & 1u;
            const uint tid64 = (r_loc << 1u) | (step & 1u);
            if ((step & 1u) == 0u) {
                refresh_step64_cache(step64);
            }
            uint sc_u8;
            uint2 w2;
            if constexpr (MODE == 0) {
                const device uint* tp = W2 + (nt_glob * size_t(kC4W2_64Kt) + kt) * kC4TileU32s;
                const uint sc_nib = (tp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu);
                w2    = reinterpret_cast<const device uint2*>(tp + 32u)[(g * 64u + r_loc) * 2u + q_hlf];
            } else if constexpr (MODE == 1 || MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = W2 + (nt_glob * size_t(kP3B2W2SuperKt) + sup) * kP3B2TileU32s;
                const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint rg_k = e * kDim + nt64 * 64u + r_loc;
                const uint b_w2 = (MODE == 1) ? resolve_b2_base_w2<BASE_MODE>(b2_tbl, nt_id, rg_k, c4_base_w2) : c4_base_w2;
                sc_u8 = b_w2 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(g * 64u + r_loc) * 2u + q_hlf];
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = W2 + nt_glob * size_t(kP3B1W2NtStrideU32) + size_t(sup) * kP3B1TileU32s;
                const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint b1_sh = (sub * 4u + g) & 31u;
                sc_u8 = uint(kP3B1ScaleBase) + ((s16 >> b1_sh) & 1u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(g * 64u + r_loc) * 2u + q_hlf];
            }
            if constexpr (MODE == 2 || MODE == 3) {
                sc_u8 = regbm_lookup_scale(sc_u8, cached_hit, cached_tmask, cached_ebase, rb.esc_u8, tid64);
            }
            threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 32u + q_hlf * 16u);
            bfloat4 a, b;
            decode_fp4_x8_vec_safe<kFast>(w2.x, sc_u8, a, b); dst4[0] = a; dst4[1] = b;
            decode_fp4_x8_vec_safe<kFast>(w2.y, sc_u8, a, b); dst4[2] = a; dst4[3] = b;
        } else if constexpr (BK == 64 && NSG == 4) {
            const uint kt = step >> 1;
            const bool use_remap = (BK == 64 && PAD_BK > 64);
            const uint r_loc = use_remap ? (((tid >> 6u) << 5u) | (tid & 31u)) : (tid >> 1u);
            const uint w_hlf = use_remap ? ((tid >> 5u) & 1u) : (tid & 1u);
            const uint g = (step & 1u) * 2u + w_hlf;
            refresh_step64_cache(step);
            uint sc_u8;
            uint4 wv;
            if constexpr (MODE == 0) {
                const device uint* tp = W2 + (nt_glob * size_t(kC4W2_64Kt) + kt) * kC4TileU32s;
                const uint sc_nib = (tp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu);
                wv    = reinterpret_cast<const device uint4*>(tp + 32u)[g * 64u + r_loc];
            } else if constexpr (MODE == 1 || MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = W2 + (nt_glob * size_t(kP3B2W2SuperKt) + sup) * kP3B2TileU32s;
                const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint rg_k = e * kDim + nt64 * 64u + r_loc;
                const uint b_w2 = (MODE == 1) ? resolve_b2_base_w2<BASE_MODE>(b2_tbl, nt_id, rg_k, c4_base_w2) : c4_base_w2;
                sc_u8 = b_w2 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
                wv    = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = W2 + nt_glob * size_t(kP3B1W2NtStrideU32) + size_t(sup) * kP3B1TileU32s;
                const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint b1_sh = (sub * 4u + g) & 31u;
                sc_u8 = uint(kP3B1ScaleBase) + ((s16 >> b1_sh) & 1u);
                wv    = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
            }
            if constexpr (MODE == 2 || MODE == 3) {
                sc_u8 = regbm_lookup_scale(sc_u8, cached_hit, cached_tmask, cached_ebase, rb.esc_u8, tid);
            }
            if constexpr (WS_STRIDE == 66) {
                threadgroup bfloat2* dst2 = reinterpret_cast<threadgroup bfloat2*>(Wdst + r_loc * uint(WS_STRIDE) + w_hlf * 32u);
                bfloat4 a, b;
                decode_fp4_x8_vec_safe<kFast>(wv.x, sc_u8, a, b); dst2[0] = a.xy; dst2[1] = a.zw; dst2[2] = b.xy; dst2[3] = b.zw;
                decode_fp4_x8_vec_safe<kFast>(wv.y, sc_u8, a, b); dst2[4] = a.xy; dst2[5] = a.zw; dst2[6] = b.xy; dst2[7] = b.zw;
                decode_fp4_x8_vec_safe<kFast>(wv.z, sc_u8, a, b); dst2[8] = a.xy; dst2[9] = a.zw; dst2[10] = b.xy; dst2[11] = b.zw;
                decode_fp4_x8_vec_safe<kFast>(wv.w, sc_u8, a, b); dst2[12] = a.xy; dst2[13] = a.zw; dst2[14] = b.xy; dst2[15] = b.zw;
            } else {
                threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * uint(WS_STRIDE) + w_hlf * 32u);
                bfloat4 a, b;
                decode_fp4_x8_vec_safe<kFast>(wv.x, sc_u8, a, b); dst4[0] = a; dst4[1] = b;
                decode_fp4_x8_vec_safe<kFast>(wv.y, sc_u8, a, b); dst4[2] = a; dst4[3] = b;
                decode_fp4_x8_vec_safe<kFast>(wv.z, sc_u8, a, b); dst4[4] = a; dst4[5] = b;
                decode_fp4_x8_vec_safe<kFast>(wv.w, sc_u8, a, b); dst4[6] = a; dst4[7] = b;
            }
        } else {
            // BK == 64 && NSG == 8 (256 thr): 16 FP4 weights/thread for C4, B2, B2-RegBM, B1-RegBM (0 B AGX3 stack!)
            const uint kt = step >> 1;
            const uint r_loc = tid >> 2, q_k = tid & 3u;
            const uint w_hlf = q_k >> 1, q_sub = q_k & 1u;
            const uint g = (step & 1u) * 2u + w_hlf;
            refresh_step64_cache(step);
            uint sc_u8;
            uint2 w2;
            if constexpr (MODE == 0) {
                const device uint* tp = W2 + (nt_glob * size_t(kC4W2_64Kt) + kt) * kC4TileU32s;
                const uint sc_nib = (tp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu);
                w2    = reinterpret_cast<const device uint2*>(tp + 32u)[(g * 64u + r_loc) * 2u + q_sub];
            } else if constexpr (MODE == 1 || MODE == 2) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = W2 + (nt_glob * size_t(kP3B2W2SuperKt) + sup) * kP3B2TileU32s;
                const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                sc_u8 = c4_base_w2 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(g * 64u + r_loc) * 2u + q_sub];
            } else {
                const uint sup = kt >> 2, sub = kt & 3u;
                const device uint* sp = W2 + nt_glob * size_t(kP3B1W2NtStrideU32) + size_t(sup) * kP3B1TileU32s;
                const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                const uint b1_sh = (sub * 4u + g) & 31u;
                sc_u8 = uint(kP3B1ScaleBase) + ((s16 >> b1_sh) & 1u);
                w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(g * 64u + r_loc) * 2u + q_sub];
            }
            if constexpr (MODE == 2 || MODE == 3) {
                sc_u8 = regbm_lookup_scale(sc_u8, cached_hit, cached_tmask, cached_ebase, rb.esc_u8, (r_loc << 1u) | w_hlf);
            }
            threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + q_k * 16u);
            bfloat4 a, b;
            decode_fp4_x8_vec_safe<kFast>(w2.x, sc_u8, a, b); dst4[0] = a; dst4[1] = b;
            decode_fp4_x8_vec_safe<kFast>(w2.y, sc_u8, a, b); dst4[2] = a; dst4[3] = b;
        }
    };

    if constexpr (kSingleBufPad) {
        // Single-buffered padded Ws0 keeps TGMem strictly <= 16 KiB (tg_pool[4096]) for PAD_BK in {66,68,72}
        for (uint s = 0u; s < kSteps; ++s) {
            load_w2(s, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA, tB0, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (RF2X) {
        load_w2(0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // NP-7 (RT1-D2-19): B2_rf2x_naive strictly for M >= 8192 burst (0 s16hoist, 0 bit diffs!).
        uint s = 0u;
        for (; s + 2u < kSteps; s += 2u) {
            auto sA0_step = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA0_step, tB0, cT);
            load_w2(s + 1u, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA1_step = tA.slice<BK, BM>(int((s + 1u) * uint(BK)), int(r0));
            op.run(sA1_step, tB1, cT);
            load_w2(s + 2u, Ws0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (s + 1u < kSteps) {
            auto sA0_step = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA0_step, tB0, cT);
            load_w2(s + 1u, Ws1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sA1_step = tA.slice<BK, BM>(int((s + 1u) * uint(BK)), int(r0));
            op.run(sA1_step, tB1, cT);
        } else if (s < kSteps) {
            auto sA0_step = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            op.run(sA0_step, tB0, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        load_w2(0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (uint s = 0u; s < kSteps; ++s) {
            if (s + 1u < kSteps) load_w2(s + 1u, (buf == 0) ? Ws1 : Ws0);
            auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
            if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Post-K-Loop Sparse Escape Delta Correction (B2 MODE=1 ONLY)
    if constexpr (MODE == 1) {
        if (A.w2_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* Hqu4  = reinterpret_cast<const device uint4*>(A.hq_ptr);
                const device uint* base_e = W2 + nt_glob * size_t(kP3B2W2SuperKt) * kP3B2TileU32s;

                const uint r_lo = e * kDim + nt64 * 64u + lane;
                const uint r_hi = e * kDim + nt64 * 64u + 32u + lane;
                const uint base_lo_ep = resolve_b2_base_w2<BASE_MODE>(b2_tbl, nt_id, r_lo, c4_base_w2);
                const uint base_hi_ep = resolve_b2_base_w2<BASE_MODE>(b2_tbl, nt_id, r_hi, c4_base_w2);
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r_lo, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + lane];
                    for (uint r = sg_id; r < rows; r += uint(NSG)) {
                        const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                        tg_pool[r * 64u + lane] = apply_b2_delta(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, base_lo_ep);
                    }
                }
                b2_row_escape_range(csr_base, csr_magic, e, r_hi, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + 32u + lane];
                    for (uint r = sg_id; r < rows; r += uint(NSG)) {
                        const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                        tg_pool[r * 64u + 32u + lane] = apply_b2_delta(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, base_hi_ep);
                    }
                }
            }
        }
    }

    // Per-expert bf16 rounding before combine (Track A) OR opt-in FP32 N-band atomic accumulate (TB-4) OR UP6-TB3 MXFP8
    if (ATOMIC_ACC) {
        const uint band_cols = p3_unpack_atomic_band_nt(A.flags) * 64u;
        const device uint* tok_sorted = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
        device atomic_float* sub_band = reinterpret_cast<device atomic_float*>(A.y_sorted_ptr);
        const uint col_lo = tgid.x * 64u + lane;
        const uint col_hi = col_lo + 32u;
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            const uint tok = tok_sorted[r0 + r];
            if (tok < A.B) {
                const size_t row_base = size_t(tok) * size_t(band_cols);
                atomic_fetch_add_explicit(&sub_band[row_base + col_lo], tg_pool[r * 64u + lane], memory_order_relaxed);
                atomic_fetch_add_explicit(&sub_band[row_base + col_hi], tg_pool[r * 64u + 32u + lane], memory_order_relaxed);
            }
        }
    } else if (OUT_FP32) {
        device float* Y_fp32 = reinterpret_cast<device float*>(A.y_sorted_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = tg_pool[r * 64u + lane];
            Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = tg_pool[r * 64u + 32u + lane];
        }
    } else if (Y_MXFP8) {
        // UP6-TB3 opt-in: 1 SG (32 lanes) owns exactly 1 group of 32 along D for each half ([0..31], [32..63])
        device uint8_t* Y_mx = reinterpret_cast<device uint8_t*>(A.y_sorted_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            device uint8_t* yrow = Y_mx + size_t(r0 + r) * size_t(kV41Mxfp8YSortedRowBytes);
            const float v0 = tg_pool[r * 64u + lane];
            const float v1 = tg_pool[r * 64u + 32u + lane];
            const float am0 = metal::max(simd_max(metal::isnan(v0) ? 0.0f : metal::fabs(v0)), 1e-4f);
            const float am1 = metal::max(simd_max(metal::isnan(v1) ? 0.0f : metal::fabs(v1)), 1e-4f);
            const int e0 = v41_act_scale_exp(am0);
            const int e1 = v41_act_scale_exp(am1);
            yrow[nt64 * 64u + lane]       = v41_act_f32_to_e4m3fn_poszero(v0, e0);
            yrow[nt64 * 64u + 32u + lane] = v41_act_f32_to_e4m3fn_poszero(v1, e1);
            if (lane == 0u) {
                yrow[kDim + nt64 * 2u + 0u] = uint8_t(e0 + 127);
                yrow[kDim + nt64 * 2u + 1u] = uint8_t(e1 + 127);
            }
        }
    } else {
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = bfloat(tg_pool[r * 64u + lane]);
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = bfloat(tg_pool[r * 64u + 32u + lane]);
        }
    }
}

#define P3_DEF_W13_NAX(BM, BID, NSG) \
kernel void p3_w13_nax_c4_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 0, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_ext_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 0, NSG, false, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 1, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2m2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 2, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b1m2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 3, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_basent_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 1, NSG, true, false, false, ((BM == 16) ? 32 : 64), 1, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_baser_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 1, NSG, true, false, false, ((BM == 16) ? 32 : 64), 2, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 0, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_ext_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 0, NSG, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 1, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2m2_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 2, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b1m2_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 3, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_basent_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 1, NSG, true, true, false, ((BM == 16) ? 32 : 64), 1, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_baser_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_nax<BM, BID, 1, NSG, true, true, false, ((BM == 16) ? 32 : 64), 2, 64>(A, tgid, tid, sg, lane, tg_pool); }

#define P3_DEF_W2_NAX(BM, BID, NSG) \
kernel void p3_w2_nax_c4_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, false, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2m2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 2, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b1m2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 3, NSG, true, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_basent_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, false, false, false, ((BM == 16) ? 32 : 64), 1, 64, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_baser_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, false, false, false, ((BM == 16) ? 32 : 64), 2, 64, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2m2_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 2, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b1m2_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 3, NSG, true, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_basent_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, true, false, false, ((BM == 16) ? 32 : 64), 1, 64, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_baser_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, true, false, false, ((BM == 16) ? 32 : 64), 2, 64, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_##BM##_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, true, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_##BM##_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, false, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_##BM##_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2m2_##BM##_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 2, NSG, true, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b1m2_##BM##_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 3, NSG, true, false, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_##BM##_mxfp8(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, true, false, false, false, ((BM == 16) ? 32 : 64), 0, 64, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_##BM##_mxfp8(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 0, NSG, false, false, false, false, ((BM == 16) ? 32 : 64), 0, 64, true>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_##BM##_mxfp8(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w2_nax<BM, BID, 1, NSG, true, false, false, false, ((BM == 16) ? 32 : 64), 0, 64, true>(A, tgid, tid, sg, lane, tg_pool); }

// Padded BK=64 warp-coalesced remap variants (PAD_BK in {66, 68, 72}; single-buffered Ws0 keeps TGMem strictly <= 16 KiB!)
#define P3_DEF_W13_NAX_PAD(BM, BID, PAD_BK) \
kernel void p3_w13_nax_b2_##BM##_pad##PAD_BK(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<BM, BID, 1, 4, true, false, false, 64, 0, PAD_BK>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_basent_##BM##_pad##PAD_BK(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<BM, BID, 1, 4, true, false, false, 64, 1, PAD_BK>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_baser_##BM##_pad##PAD_BK(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<BM, BID, 1, 4, true, false, false, 64, 2, PAD_BK>(A, tgid, tid, sg, lane, tg_pool); }

#define P3_DEF_W2_NAX_PAD(BM, BID, PAD_BK) \
kernel void p3_w2_nax_b2_##BM##_pad##PAD_BK(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<BM, BID, 1, 4, true, false, false, false, 64, 0, PAD_BK, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_basent_##BM##_pad##PAD_BK(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<BM, BID, 1, 4, true, false, false, false, 64, 1, PAD_BK, false>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_baser_##BM##_pad##PAD_BK(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<BM, BID, 1, 4, true, false, false, false, 64, 2, PAD_BK, false>(A, tgid, tid, sg, lane, tg_pool); }

// FIFO-D2-1 96 MiB SLC thrash helpers: clean read-only vs dirty writeback A/B
kernel void p3_bench_slc_thrash_ro(
    const device uint4* buf [[buffer(0)]],
    device uint* sink [[buffer(1)]],
    constant uint& n_u4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]])
{
    uint4 acc = uint4(0u);
    for (uint i = gid; i < n_u4; i += gsz) {
        acc ^= buf[i];
    }
    const uint x = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (x == 0xDEADBEEFu && gid == 0u) {
        sink[0] = x;
    }
}

kernel void p3_bench_slc_thrash_dirty(
    device uint4* buf [[buffer(0)]],
    constant uint& n_u4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]])
{
    for (uint i = gid; i < n_u4; i += gsz) {
        uint4 v = buf[i];
        v.x ^= 1u;
        buf[i] = v;
    }
}

kernel void p3_moe_unsort_w13_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint cols_f4 = (2u * kMoeInter) / 4u; // 1152 float4s
    if (gid.x >= cols_f4 || gid.y >= A.M_slots) return;
    const device float4* src = reinterpret_cast<const device float4*>(A.hq_ptr);
    device float4* dst       = reinterpret_cast<device float4*>(A.out_ptr);
    const device uint* inv   = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    const uint pos = inv[gid.y];
    dst[size_t(gid.y) * cols_f4 + gid.x] = (pos == ~0u) ? float4(0.0f) : src[size_t(pos) * cols_f4 + gid.x];
}

kernel void p3_moe_combine_top6_fp32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = A.B * kDim;
    if (gid >= total) return;
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const uint row = gid / kDim;
    const uint col = gid % kDim;
    const device float* ys = reinterpret_cast<const device float*>(A.y_sorted_ptr);
    const device uint* inv = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    device float* out_f    = reinterpret_cast<device float*>(A.out_ptr);
    float s = 0.0f;
    for (uint j = 0u; j < topk; ++j) {
        const uint pos = inv[row * topk + j];
        if (pos != ~0u) {
            s += ys[size_t(pos) * kDim + col];
        }
    }
    out_f[gid] = s;
}

P3_DEF_W13_NAX(16, 1, 4)
P3_DEF_W13_NAX(32, 2, 4)
P3_DEF_W13_NAX(48, 3, 4)
P3_DEF_W13_NAX(64, 4, 4)

P3_DEF_W2_NAX(16, 1, 4)
P3_DEF_W2_NAX(32, 2, 4)
P3_DEF_W2_NAX(48, 3, 4)
P3_DEF_W2_NAX(64, 4, 4)

P3_DEF_W13_NAX_PAD(32, 2, 66)
P3_DEF_W13_NAX_PAD(48, 3, 66)
P3_DEF_W13_NAX_PAD(64, 4, 66)
P3_DEF_W13_NAX_PAD(32, 2, 68)
P3_DEF_W13_NAX_PAD(48, 3, 68)
P3_DEF_W13_NAX_PAD(64, 4, 68)
P3_DEF_W13_NAX_PAD(32, 2, 72)
P3_DEF_W13_NAX_PAD(48, 3, 72)
P3_DEF_W13_NAX_PAD(64, 4, 72)

P3_DEF_W2_NAX_PAD(32, 2, 66)
P3_DEF_W2_NAX_PAD(48, 3, 66)
P3_DEF_W2_NAX_PAD(64, 4, 66)
P3_DEF_W2_NAX_PAD(32, 2, 68)
P3_DEF_W2_NAX_PAD(48, 3, 68)
P3_DEF_W2_NAX_PAD(64, 4, 68)
P3_DEF_W2_NAX_PAD(32, 2, 72)
P3_DEF_W2_NAX_PAD(48, 3, 72)
P3_DEF_W2_NAX_PAD(64, 4, 72)

// NP-4 / RT2-D2 Suites 2a/2b: Scoped BM16_fast (NSG=8, BK=64, 16 KiB tgmem, 0 B stack, bucket 5 = kP3BucketBm16Fast!)
#define P3_DEF_BM16_FAST() \
kernel void p3_w13_nax_c4_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 0, 8, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_ext_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 0, 8, false, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 1, 8, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 0, 8, true, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_ext_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 0, 8, false, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 1, 8, true, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 0, 8, true, false, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 0, 8, false, false, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 1, 8, true, false, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 0, 8, true, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 0, 8, false, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 1, 8, true, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2m2_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 2, 8, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b1m2_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 3, 8, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2m2_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 2, 8, true, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b1m2_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w13_nax<16, 5, 3, 8, true, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2m2_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 2, 8, true, false, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b1m2_16_fast(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 3, 8, true, false, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2m2_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 2, 8, true, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b1m2_16_fast_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 3, 8, true, true, false, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_16_fast_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 0, 8, true, false, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_16_fast_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 0, 8, false, false, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_16_fast_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 1, 8, true, false, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2m2_16_fast_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 2, 8, true, false, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b1m2_16_fast_atomic(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_nax<16, 5, 3, 8, true, false, true, false, 64>(A, tgid, tid, sg, lane, tg_pool); }

P3_DEF_BM16_FAST()

// NP-7 (RT1-D2-19): B2_rf2x_naive strictly for M >= 8192 burst (pruned at M=4096 & 0 s16hoist!).
kernel void p3_w13_nax_b2_64_rf2x(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ threadgroup float tg_pool[4096]; exec_w13_nax<64, 4, 1, 4, true, false, true, 64>(A, tgid, tid, sg, lane, tg_pool); }

kernel void p3_w2_nax_b2_64_rf2x(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ threadgroup float tg_pool[4096]; exec_w2_nax<64, 4, 1, 4, true, false, false, true, 64>(A, tgid, tid, sg, lane, tg_pool); }

// =====================================================================
// 6. TRACK B (TB-3) STRICTLY OPT-IN MoE 3-BIT AFFINE g64 UNPACK & NAX KERNELS
//    Strictly OFF by default; invoked ONLY when --opt-in-moe-q3-g64 is enabled.
//    Zero bfloat += (float accumulators only), <= 16 KiB TGMem, 0 B AGX3 spill!
// ============================================================================

template <typename DstPtrT>
static inline void p3_tb3_unpack_32x3b_to_bf4(
    uint w0, uint w1, uint w2, float sc, float bi, DstPtrT dst4)
{
    dst4[0] = bfloat4(
        bfloat(fma(float((w0 >> 0u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 3u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 6u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 9u) & 7u), sc, bi)));
    dst4[1] = bfloat4(
        bfloat(fma(float((w0 >> 12u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 15u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 18u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 21u) & 7u), sc, bi)));
    dst4[2] = bfloat4(
        bfloat(fma(float((w0 >> 24u) & 7u), sc, bi)),
        bfloat(fma(float((w0 >> 27u) & 7u), sc, bi)),
        bfloat(fma(float(((w0 >> 30u) & 3u) | ((w1 & 1u) << 2u)), sc, bi)),
        bfloat(fma(float((w1 >> 1u) & 7u), sc, bi)));
    dst4[3] = bfloat4(
        bfloat(fma(float((w1 >> 4u) & 7u), sc, bi)),
        bfloat(fma(float((w1 >> 7u) & 7u), sc, bi)),
        bfloat(fma(float((w1 >> 10u) & 7u), sc, bi)),
        bfloat(fma(float((w1 >> 13u) & 7u), sc, bi)));
    dst4[4] = bfloat4(
        bfloat(fma(float((w1 >> 16u) & 7u), sc, bi)),
        bfloat(fma(float((w1 >> 19u) & 7u), sc, bi)),
        bfloat(fma(float((w1 >> 22u) & 7u), sc, bi)),
        bfloat(fma(float((w1 >> 25u) & 7u), sc, bi)));
    dst4[5] = bfloat4(
        bfloat(fma(float((w1 >> 28u) & 7u), sc, bi)),
        bfloat(fma(float(((w1 >> 31u) & 1u) | ((w2 & 3u) << 1u)), sc, bi)),
        bfloat(fma(float((w2 >> 2u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 5u) & 7u), sc, bi)));
    dst4[6] = bfloat4(
        bfloat(fma(float((w2 >> 8u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 11u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 14u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 17u) & 7u), sc, bi)));
    dst4[7] = bfloat4(
        bfloat(fma(float((w2 >> 20u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 23u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 26u) & 7u), sc, bi)),
        bfloat(fma(float((w2 >> 29u) & 7u), sc, bi)));
}

// 1. Direct q3_g64 tile unpacker -> BF16 [N_rows, K] (128 threads/TG, Grid=(Nt, Kt, 1))
//    Unpacks 64 rows x 128 cols per tile; each thread unpacks one 64-element group (2x 32 elems).
kernel void p3_tb3_q3_g64_unpack_tile_bf16(
    constant P3Tb3Q3G64DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint nt = tgid.x;
    const uint kt = tgid.y;
    if (nt >= A.Nt || kt >= A.Kt || A.expert_id >= A.num_experts || tid >= 128u) return;

    const device uint* tp = reinterpret_cast<const device uint*>(A.w_tiles_ptr)
        + ((size_t(A.expert_id) * size_t(A.Nt) + size_t(nt)) * size_t(A.Kt) + size_t(kt))
        * size_t(kTb3Q3G64TileU32s);
    const uint grp_idx = tid; // g * 64 + r_loc
    const uint g = grp_idx >> 6u;
    const uint r_loc = grp_idx & 63u;

    const uint sb = tp[grp_idx];
    const float sc = float(as_type<bfloat>(ushort(sb & 0xFFFFu)));
    const float bi = float(as_type<bfloat>(ushort(sb >> 16u)));
    const device uint* cp = tp + kTb3Q3G64SbU32s + grp_idx * 6u;

    const uint K = A.Kt * 128u;
    uint out_row = 0u;
    if (A.is_w2 != 0u) {
        out_row = nt * 64u + r_loc;
    } else {
        const uint is_w3 = (r_loc >= 32u) ? 1u : 0u;
        out_row = is_w3 * kMoeInter + nt * 32u + (r_loc & 31u);
    }
    device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(
        reinterpret_cast<device bfloat*>(A.out_ptr)
        + size_t(out_row) * size_t(K) + size_t(kt) * 128ul + size_t(g) * 64ul);

    p3_tb3_unpack_32x3b_to_bf4(cp[0], cp[1], cp[2], sc, bi, dst4);
    p3_tb3_unpack_32x3b_to_bf4(cp[3], cp[4], cp[5], sc, bi, dst4 + 8u);
}

// 2. Real Metal 4.1 NAX q3_g64 W13 kernel (BM=16, BN=64, BK=64, NSG=4=128 thr, 16,384 B TGMem, 0 B spill)
kernel void p3_tb3_q3_g64_nax_w13(
    constant P3Tb3Q3G64DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64, NSG = 4;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    threadgroup float tg_pool[4096]; // Exact 16,384 B (<= MTL_SHADER_VALIDATION=1 limit)
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + uint(BN * BK);

    const uint nt = tgid.x;
    const uint m_base = tgid.y * uint(BM);
    if (nt >= kC4W13Nt || m_base >= A.M || A.expert_id >= A.num_experts) return;

    device bfloat* X_dev = reinterpret_cast<device bfloat*>(A.x_ptr);
    const device uint* W13 = reinterpret_cast<const device uint*>(A.w_tiles_ptr);
    const device float* rws = (A.rw_ptr != 0ull) ? reinterpret_cast<const device float*>(A.rw_ptr) : nullptr;
    device bfloat* Out = reinterpret_cast<device bfloat*>(A.out_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_dev, dextents<int, 2>(int(kDim), int(A.M_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(m_base));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc = tid >> 1u; // 0..63
    const uint sub32 = tid & 1u;  // 0..1 (32 elems per thread -> 128 * 32 = 4096 = 64 * 64!)
    constexpr uint kSteps = kDim / uint(BK); // 80 steps of BK=64

    auto load_w = [&](uint step, threadgroup bfloat* Wdst) {
        const uint kt = step >> 1u;
        const uint g = step & 1u;
        const device uint* tp = W13
            + ((size_t(A.expert_id) * kC4W13Nt + nt) * kC4W13Kt + kt) * kTb3Q3G64TileU32s;
        const uint grp_idx = g * 64u + r_loc;
        const uint sb = tp[grp_idx];
        const float sc = float(as_type<bfloat>(ushort(sb & 0xFFFFu)));
        const float bi = float(as_type<bfloat>(ushort(sb >> 16u)));
        const device uint* cp = tp + kTb3Q3G64SbU32s + grp_idx * 6u + sub32 * 3u;
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + sub32 * 32u);
        p3_tb3_unpack_32x3b_to_bf4(cp[0], cp[1], cp[2], sc, bi, dst4);
    };

    load_w(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(m_base));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows = min(uint(BM), A.M - m_base);
    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        const float rw = (rws != nullptr) ? rws[m_base + r] : 1.0f;
        const float h = exact_swiglu_weighted(
            tg_pool[r * 64u + lane],
            tg_pool[r * 64u + 32u + lane],
            rw,
            A.swiglu_limit);
        Out[size_t(m_base + r) * kMoeInter + nt * 32u + lane] = bfloat(h);
    }
}

// 3. Real Metal 4.1 NAX q3_g64 W2 kernel (BM=16, BN=64, BK=64, NSG=4=128 thr, 16,384 B TGMem, 0 B spill)
kernel void p3_tb3_q3_g64_nax_w2(
    constant P3Tb3Q3G64DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64, NSG = 4;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    threadgroup float tg_pool[4096]; // Exact 16,384 B (<= MTL_SHADER_VALIDATION=1 limit)
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + uint(BN * BK);

    const uint nt64 = tgid.x;
    const uint m_base = tgid.y * uint(BM);
    if (nt64 >= kC4W2_64Nt || m_base >= A.M || A.expert_id >= A.num_experts) return;

    device bfloat* Hq_dev = reinterpret_cast<device bfloat*>(A.x_ptr);
    const device uint* W2 = reinterpret_cast<const device uint*>(A.w_tiles_ptr);
    device bfloat* Out = reinterpret_cast<device bfloat*>(A.out_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq_dev, dextents<int, 2>(int(kMoeInter), int(A.M_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(m_base));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc = tid >> 1u; // 0..63
    const uint sub32 = tid & 1u;  // 0..1
    constexpr uint kSteps = kMoeInter / uint(BK); // 36 steps of BK=64

    auto load_w2 = [&](uint step, threadgroup bfloat* Wdst) {
        const uint kt = step >> 1u;
        const uint g = step & 1u;
        const device uint* tp = W2
            + ((size_t(A.expert_id) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kTb3Q3G64TileU32s;
        const uint grp_idx = g * 64u + r_loc;
        const uint sb = tp[grp_idx];
        const float sc = float(as_type<bfloat>(ushort(sb & 0xFFFFu)));
        const float bi = float(as_type<bfloat>(ushort(sb >> 16u)));
        const device uint* cp = tp + kTb3Q3G64SbU32s + grp_idx * 6u + sub32 * 3u;
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + sub32 * 32u);
        p3_tb3_unpack_32x3b_to_bf4(cp[0], cp[1], cp[2], sc, bi, dst4);
    };

    load_w2(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w2(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(m_base));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows = min(uint(BM), A.M - m_base);
    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        Out[size_t(m_base + r) * kDim + nt64 * 64u + lane]        = bfloat(tg_pool[r * 64u + lane]);
        Out[size_t(m_base + r) * kDim + nt64 * 64u + 32u + lane]  = bfloat(tg_pool[r * 64u + 32u + lane]);
    }
}

// 4. Unconditional scatter + uint4 X-gather for ALL M_slots rows (unlike p3_moe_scatter_and_gather_x,
//    never skips ecounts[e] <= 4u so grouped q3_g64 NAX always reads coalesced x_sorted!).
kernel void p3_tb3_q3_g64_scatter_all_x(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tgid >= A.M_slots) return;
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    threadgroup atomic_uint tg_pos;
    if (tid == 0u) {
        const device uint* topk_ids      = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
        const device float* topk_weights = reinterpret_cast<const device float*>(A.topk_weights_ptr);
        device atomic_uint* cursor       = reinterpret_cast<device atomic_uint*>(A.expert_cursor_ptr);
        device uint* tok_sorted          = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
        device float* rw_sorted          = reinterpret_cast<device float*>(A.rw_sorted_ptr);
        device uint* inv_order           = reinterpret_cast<device uint*>(A.inv_order_ptr);
        const uint e = topk_ids[tgid];
        if (e >= A.num_experts) {
            inv_order[tgid] = ~0u;
            atomic_store_explicit(&tg_pos, ~0u, memory_order_relaxed);
        } else {
            const uint pos = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            tok_sorted[pos] = tgid / topk;
            rw_sorted[pos]  = topk_weights[tgid];
            inv_order[tgid] = pos;
            atomic_store_explicit(&tg_pos, pos, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pos = atomic_load_explicit(&tg_pos, memory_order_relaxed);
    if (pos == ~0u) return;
    const uint t = tgid / topk;
    const device uint4* src = reinterpret_cast<const device uint4*>(A.x_ptr) + size_t(t) * 640u;
    device uint4* dst       = reinterpret_cast<device uint4*>(A.x_sorted_ptr) + size_t(pos) * 640u;
    for (uint i = tid; i < 640u; i += 256u) {
        dst[i] = src[i];
    }
}

// 5. Build flat BM=16 tile descriptors {expert_id, row_start, row_end, 0} + W13/W2 indirect args.
kernel void p3_tb3_q3_g64_build_m16_tiles(
    constant P3Tb3Q3G64GroupedArgs& A [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    const device uint* counts  = reinterpret_cast<const device uint*>(A.expert_counts_ptr);
    const device uint* offsets = reinterpret_cast<const device uint*>(A.expert_offsets_ptr);
    device uint4* meta         = reinterpret_cast<device uint4*>(A.tile_meta_ptr);
    device uint* ind           = reinterpret_cast<device uint*>(A.indirect_args_ptr);

    uint nt = 0u;
    uint overflow_tiles = 0u;
    for (uint e = 0u; e < A.num_experts; ++e) {
        const uint c = counts[e];
        if (c == 0u) continue;
        const uint off = offsets[e];
        const uint end = off + c;
        for (uint r0 = off; r0 < end; r0 += 16u) {
            if (nt >= A.max_tiles) {
                overflow_tiles++;
                continue;
            }
            const uint r1 = min(r0 + 16u, end);
            meta[nt] = uint4(e, r0, r1, 0u);
            nt++;
        }
    }
    // Fail-closed: if tile_meta overflowed A.max_tiles, suppress partial dispatch and record count in ind[6].
    const uint emit_nt = (overflow_tiles == 0u) ? nt : 0u;
    ind[0] = (emit_nt > 0u) ? kC4W13Nt : 0u;
    ind[1] = emit_nt;
    ind[2] = (emit_nt > 0u) ? 1u : 0u;
    ind[3] = (emit_nt > 0u) ? kC4W2_64Nt : 0u;
    ind[4] = emit_nt;
    ind[5] = (emit_nt > 0u) ? 1u : 0u;
    ind[6] = overflow_tiles;
}

// 6. Grouped indirect Metal 4.1 NAX q3_g64 W13 kernel (BM=16, BN=64, BK=64, NSG=4, 16 KiB TGMem, 0 B spill)
kernel void p3_tb3_q3_g64_w13_grouped(
    constant P3Tb3Q3G64GroupedArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64, NSG = 4;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    threadgroup float tg_pool[4096]; // Exact 16,384 B (<= MTL_SHADER_VALIDATION=1 limit)
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + uint(BN * BK);

    const uint nt = tgid.x;
    const uint tile_id = tgid.y;
    const uint4 tm = reinterpret_cast<const device uint4*>(A.tile_meta_ptr)[tile_id];
    const uint e = tm.x;
    const uint row_start = tm.y;
    const uint row_end = tm.z;
    if (nt >= kC4W13Nt || e >= A.num_experts || row_start >= row_end) return;

    device bfloat* X_dev = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13 = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Out = reinterpret_cast<device bfloat*>(A.hq_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_dev, dextents<int, 2>(int(kDim), int(row_end)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(row_start));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc = tid >> 1u;
    const uint sub32 = tid & 1u;
    constexpr uint kSteps = kDim / uint(BK);

    auto load_w = [&](uint step, threadgroup bfloat* Wdst) {
        const uint kt = step >> 1u;
        const uint g = step & 1u;
        const device uint* tp = W13
            + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kTb3Q3G64TileU32s;
        const uint grp_idx = g * 64u + r_loc;
        const uint sb = tp[grp_idx];
        const float sc = float(as_type<bfloat>(ushort(sb & 0xFFFFu)));
        const float bi = float(as_type<bfloat>(ushort(sb >> 16u)));
        const device uint* cp = tp + kTb3Q3G64SbU32s + grp_idx * 6u + sub32 * 3u;
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + sub32 * 32u);
        p3_tb3_unpack_32x3b_to_bf4(cp[0], cp[1], cp[2], sc, bi, dst4);
    };

    load_w(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(row_start));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows = row_end - row_start;
    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        const float rw = rws[row_start + r];
        const float h = exact_swiglu_weighted(
            tg_pool[r * 64u + lane],
            tg_pool[r * 64u + 32u + lane],
            rw,
            A.swiglu_limit);
        Out[size_t(row_start + r) * kMoeInter + nt * 32u + lane] = bfloat(h);
    }
}

// 7. Grouped indirect Metal 4.1 NAX q3_g64 W2 kernel (BM=16, BN=64, BK=64, NSG=4, 16 KiB TGMem, 0 B spill)
kernel void p3_tb3_q3_g64_w2_grouped(
    constant P3Tb3Q3G64GroupedArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16, BN = 64, BK = 64, NSG = 4;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    threadgroup float tg_pool[4096]; // Exact 16,384 B (<= MTL_SHADER_VALIDATION=1 limit)
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + uint(BN * BK);

    const uint nt64 = tgid.x;
    const uint tile_id = tgid.y;
    const uint4 tm = reinterpret_cast<const device uint4*>(A.tile_meta_ptr)[tile_id];
    const uint e = tm.x;
    const uint row_start = tm.y;
    const uint row_end = tm.z;
    if (nt64 >= kC4W2_64Nt || e >= A.num_experts || row_start >= row_end) return;

    device bfloat* Hq_dev = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2 = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Out = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq_dev, dextents<int, 2>(int(kMoeInter), int(row_end)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(row_start));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const uint r_loc = tid >> 1u;
    const uint sub32 = tid & 1u;
    constexpr uint kSteps = kMoeInter / uint(BK);

    auto load_w2 = [&](uint step, threadgroup bfloat* Wdst) {
        const uint kt = step >> 1u;
        const uint g = step & 1u;
        const device uint* tp = W2
            + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kTb3Q3G64TileU32s;
        const uint grp_idx = g * 64u + r_loc;
        const uint sb = tp[grp_idx];
        const float sc = float(as_type<bfloat>(ushort(sb & 0xFFFFu)));
        const float bi = float(as_type<bfloat>(ushort(sb >> 16u)));
        const device uint* cp = tp + kTb3Q3G64SbU32s + grp_idx * 6u + sub32 * 3u;
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + sub32 * 32u);
        p3_tb3_unpack_32x3b_to_bf4(cp[0], cp[1], cp[2], sc, bi, dst4);
    };

    load_w2(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w2(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(row_start));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rows = row_end - row_start;
    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        Out[size_t(row_start + r) * kDim + nt64 * 64u + lane]       = bfloat(tg_pool[r * 64u + lane]);
        Out[size_t(row_start + r) * kDim + nt64 * 64u + 32u + lane] = bfloat(tg_pool[r * 64u + 32u + lane]);
    }
}


// ============================================================================
// 6. UP6-P4: ZERO-BLOAT K-OUTER BK=1 DYNAMIC ACTIVATION-GATED MoE
//    - Primary: W13-dense -> exact WiSparse-W2 (0 B g_k / Set 24 / s=0% drift)
//    - Tier-0 Track A lossless exact Hq==0 skip (default; tau_l == 0.0f)
//    - Track B opt-in nonzero tau_l strictly gated behind --opt-in-moe-w32-skip
//    - base_nt_1b ({119, 120}) + sentinel-terminated 14K2 (0 cnt_10b overflow!)
//    - B=1: N_split_160tg_6sg_fused (0 B partials, has_shared==2u/3u) +
//           die-proof N_split_20_1CL_120tg (128 B CL/row, BF16 partials)
//    - B>1/B=32: M_cap(beta) hard-capped to m_e in {1,2} (m_e>=3 -> dense NAX!)
//    - M=4096 Prefill: legal (64,128,32,8) K-outer W2 NAX (24 KiB K-loop,
//           32 KiB tY, <=32 KiB TGMem, 0 B spill) + optional dual-ptr
//           exec_w13_split_nax (W1 BK=512 = 65 exact CLs, 0 B bloat)
// ============================================================================

// Parameterized B2 delta correction for arbitrary sc_base in {119u, 120u, ...}.

static inline float p4_fp4_nibble_raw_f32(uint nib) {
    return float(as_type<half>(ushort(((nib & 8u) << 12) | ((nib & 7u) << 9))));
}

// Exact PO-D2-4 sound upper bound against post-act_quant activations.
static inline float p4_po_d2_4_score(float abs_h_pre, float sc_aq, uchar col_norm_fp8) {
    const float norm_ceil = v41_e4m3fn_to_f32(col_norm_fp8);
    return (kP4PoD24NormalFactor * abs_h_pre + kP4PoD24SubnormalSlack * sc_aq) * norm_ceil;
}

// Strict Track-A / Track-B active-k predicate:
//   OPT_IN_SKIP == false -> lossless Tier-0 exact Hq == 0 skip ONLY (0.000 nats)
//   OPT_IN_SKIP == true  -> WiSparse-W2 threshold (gated behind --opt-in-moe-w32-skip)
template <bool OPT_IN_SKIP>
static inline bool p4_k_is_active(float h_val, uchar col_norm_fp8, float tau_l) {
    if (h_val == 0.0f) return false;
    if (!OPT_IN_SKIP || tau_l <= 0.0f) return true;
    return (fabs(h_val) * v41_e4m3fn_to_f32(col_norm_fp8)) >= tau_l;
}

// Resolve base_nt_1b from explicit pointer OR embedded 14K2 directory header
// so the inline K-loop and p4_kouter_kg_escape_range NEVER disagree on sc_base (119u vs 120u)!
static inline const device uint* p4_resolve_base_nt_ptr(
    const device uint* base_nt_1b,
    const device uchar* dir_base)
{
    if (base_nt_1b != nullptr) return base_nt_1b;
    if (dir_base == nullptr) return nullptr;
    const device B2KOuterDirHeader* hdr = reinterpret_cast<const device B2KOuterDirHeader*>(dir_base);
    if (hdr->magic != kP3B2KOuterDirMagic) return nullptr;
    return reinterpret_cast<const device uint*>(dir_base + hdr->base_nt_byte_off);
}

// O(1) popcount base_nt_1b lookup for (e, kg) relative to runtime c4_base_w2.
static inline uint p4_kouter_base_nt(const device uint* base_nt_1b, uint e, uint kg, uint c4_base_w2) {
    if (base_nt_1b == nullptr) return c4_base_w2;
    const uint nt_id = e * kP4KOuterW2Kg + kg;
    return c4_base_w2 + ((base_nt_1b[nt_id >> 5u] >> (nt_id & 31u)) & 1u);
}

// O(1) 14K2 (e, kg)-major sentinel kg_off[] escape lookup (ZERO cnt_10b overflow!).
static inline void p4_kouter_kg_escape_range(
    const device uchar* dir_base,
    uint e,
    uint kg,
    uint c4_base_w2,
    thread uint& out_i0,
    thread uint& out_i1,
    const device uint* thread& out_entries,
    thread uint& out_sc_base)
{
    out_i0 = 0u;
    out_i1 = 0u;
    out_entries = nullptr;
    out_sc_base = c4_base_w2;
    if (dir_base == nullptr) return;
    const device B2KOuterDirHeader* hdr = reinterpret_cast<const device B2KOuterDirHeader*>(dir_base);
    if (hdr->magic != kP3B2KOuterDirMagic || e >= hdr->num_experts || kg >= hdr->num_kg) return;

    const device uint* base_nt = reinterpret_cast<const device uint*>(dir_base + hdr->base_nt_byte_off);
    out_sc_base = p4_kouter_base_nt(base_nt, e, kg, c4_base_w2);

    const device uint* kg_bm = reinterpret_cast<const device uint*>(dir_base + hdr->kg_bm_byte_off);
    const uint w = kg >> 5u;
    const uint b = kg & 31u;
    const uint bm = kg_bm[e * 3u + w];
    if (((bm >> b) & 1u) == 0u) return;

    const uint low_mask = (b == 0u) ? 0u : ((1u << b) - 1u);
    uint local_idx = popcount(bm & low_mask);
    if (w > 0u) local_idx += popcount(kg_bm[e * 3u + 0u]);
    if (w > 1u) local_idx += popcount(kg_bm[e * 3u + 1u]);

    const device uint* exp_off = reinterpret_cast<const device uint*>(dir_base + hdr->exp_off_byte_off);
    const device uint* kg_off  = reinterpret_cast<const device uint*>(dir_base + hdr->kg_off_byte_off);
    const uint slot = exp_off[e] + local_idx;
    out_i0 = kg_off[slot];
    out_i1 = kg_off[slot + 1u];
    out_entries = reinterpret_cast<const device uint*>(dir_base + hdr->entry_val_byte_off);
}

// Lookup 2-bit inline scale for K-outer W2 at (e, kg, col_n).
static inline uint p4_kouter_inline_sc(
    const device uchar* w2_scales_base,
    uint e,
    uint kg,
    uint col_n,
    uint sc_base)
{
    const device uint* sc_row = reinterpret_cast<const device uint*>(
        w2_scales_base + (size_t(e) * kP4KOuterW2Kg + kg) * kP4KOuterW2ScaleRowBytes);
    const uint code2 = (sc_row[col_n >> 4u] >> ((col_n & 15u) * 2u)) & 3u;
    return sc_base + code2;
}

// ============================================================================
// 6a. B=1 Primary: N_split_160tg_6sg_fused (160 TGs = 2.00w, 0 B partials,
//     0 extra bar, preserves has_shared==2u/3u, 14K2 + base_nt_1b!)
// ============================================================================
template <bool OPT_IN_SKIP>
static inline void exec_b1_w2_kouter_160tg_6sg_fused(
    constant P3B1DispatchArgs& A,
    constant MoeSparsePtrs& S,
    uint tgid, uint sg_id, uint lane,
    threadgroup P3B1W2Slot6Tg& tg)
{
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device bfloat* Hq   = reinterpret_cast<const device bfloat*>(A.hq_ptr);
    const device uchar* W2k   = reinterpret_cast<const device uchar*>(S.w2_kouter_tiles);
    const device uchar* Sc2k  = reinterpret_cast<const device uchar*>(S.w2_kouter_scales);
    const device uchar* Dir   = reinterpret_cast<const device uchar*>(S.w2_14k2_dir_ptr);
    const device uchar* Norms = reinterpret_cast<const device uchar*>(S.w2_col_norms_fp8);
    const device uint* BaseNt = p4_resolve_base_nt_ptr(reinterpret_cast<const device uint*>(S.w2_base_nt_1b_ptr), Dir);
    device float* Out_routed  = reinterpret_cast<device float*>(A.out_routed_ptr);
    device bfloat* Out_bf     = reinterpret_cast<device bfloat*>(A.out_ptr);

    const uint topk = min(v41_unpack_moe_topk(A.c4_exp_base), 6u);
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint num_e = (A.num_experts > 0u) ? A.num_experts : kNumExperts;
    const uint col_n = tgid * 32u + lane;
    const uint slot  = sg_id;
    const float tau_l = (OPT_IN_SKIP && (S.sparse_flags & kP4SparseFlagOptInW32Skip) != 0u) ? S.tau_layer : 0.0f;
    float acc = 0.0f;

    if (slot < topk && col_n < kDim) {
        const uint e = chosen[slot];
        if (e < num_e) {
            const device bfloat* hq_s = Hq + size_t(slot) * kMoeInter;
            const device uchar* w2_e  = W2k + size_t(e) * kMoeInter * kP4KOuterW2RowBytes;
            const device uchar* nm_e  = (Norms != nullptr) ? (Norms + size_t(e) * kMoeInter) : nullptr;
            const uint nib_sh = (col_n & 1u) * 4u;
            const uint byte_off = col_n >> 1u;

            for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
                const uint sc_base = p4_kouter_base_nt(BaseNt, e, kg, c4_base_w2);
                const uint sc_inline = p4_kouter_inline_sc(Sc2k, e, kg, col_n, sc_base);
                const float scale_f = as_type<float>((sc_inline + 14u) << 23);
                float g_dot_raw = 0.0f;
                bool any_active = false;
                #pragma clang loop unroll(enable)
                for (uint kk = 0u; kk < 32u; ++kk) {
                    const uint k = kg * 32u + kk;
                    const float hv = float(hq_s[k]);
                    const uchar nm = (nm_e != nullptr) ? nm_e[k] : uchar(0x7Eu);
                    if (!p4_k_is_active<OPT_IN_SKIP>(hv, nm, tau_l)) continue;
                    any_active = true;
                    const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
                    const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
                    const float fv = p4_fp4_nibble_raw_f32(nib);
                    g_dot_raw = fma(fv, hv, g_dot_raw);
                }
                if (any_active) {
                    acc = fma(g_dot_raw, scale_f, acc);
                }
            }

            // Apply sentinel-terminated 14K2 overrides for this (e, col_n) across nonempty kg groups.
            if (Dir != nullptr) {
                for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
                    uint i0 = 0u, i1 = 0u, sc_base = c4_base_w2;
                    const device uint* entries = nullptr;
                    p4_kouter_kg_escape_range(Dir, e, kg, c4_base_w2, i0, i1, entries, sc_base);
                    if (i0 == i1) continue;
                    for (uint i = i0; i < i1; ++i) {
                        const uint ev = entries[i];
                        if ((ev & 0x1FFFu) != col_n) continue;
                        const uchar sc_true = uchar((ev >> 13u) & 0xFFu);
                        float g_dot_raw = 0.0f;
                        for (uint kk = 0u; kk < 32u; ++kk) {
                            const uint k = kg * 32u + kk;
                            const float hv = float(hq_s[k]);
                            const uchar nm = (nm_e != nullptr) ? nm_e[k] : uchar(0x7Eu);
                            if (!p4_k_is_active<OPT_IN_SKIP>(hv, nm, tau_l)) continue;
                            const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
                            const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
                            const float fv = p4_fp4_nibble_raw_f32(nib);
                            g_dot_raw = fma(fv, hv, g_dot_raw);
                        }
                        acc = apply_b2_delta_base(acc, g_dot_raw, sc_true, sc_base);
                        break;
                    }
                }
            }
        }
        tg.ry_slot[slot][lane] = float(bfloat(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u && col_n < kDim) {
        float sum = 0.0f;
        for (uint s = 0u; s < topk; ++s) sum += tg.ry_slot[s][lane];
        if (A.has_shared == 3u) {
            const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
            Out_bf[col_n] = bfloat(sum + float(ShW2Bf[col_n]));
        } else if (A.has_shared == 2u) {
            const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
            const float sh = float(bfloat(ShW2Part[col_n] + ShW2Part[kDim + col_n]));
            Out_bf[col_n] = bfloat(sum + sh);
        } else if (A.has_shared != 0u) {
            Out_routed[col_n] = sum;
        } else {
            Out_bf[col_n] = bfloat(sum);
        }
    }
}

kernel void p3_b1_w2_kouter_160tg_6sg_fused(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_kouter_160tg_6sg_fused<false>(A, S, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_kouter_160tg_6sg_fused_optin(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_kouter_160tg_6sg_fused<true>(A, S, tgid, sg, lane, tg);
}

// ============================================================================
// 6b. B=1 Die-Proof Fallback: N_split_20_1CL_120tg (Grid=(20,6,1), TG=256 thr,
//     256 cols/TG = 128 B exact 1 CL/row, BF16 partials [topk, 5120] = 61.44 KiB/L)
// ============================================================================
template <bool OPT_IN_SKIP>
static inline void exec_b1_w2_kouter_20_1cl_120tg(
    constant P3B1DispatchArgs& A,
    constant MoeSparsePtrs& S,
    uint2 tgid,
    uint tid)
{
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device bfloat* Hq   = reinterpret_cast<const device bfloat*>(A.hq_ptr);
    const device uchar* W2k   = reinterpret_cast<const device uchar*>(S.w2_kouter_tiles);
    const device uchar* Sc2k  = reinterpret_cast<const device uchar*>(S.w2_kouter_scales);
    const device uchar* Dir   = reinterpret_cast<const device uchar*>(S.w2_14k2_dir_ptr);
    const device uchar* Norms = reinterpret_cast<const device uchar*>(S.w2_col_norms_fp8);
    const device uint* BaseNt = p4_resolve_base_nt_ptr(reinterpret_cast<const device uint*>(S.w2_base_nt_1b_ptr), Dir);
    device bfloat* PartBf     = reinterpret_cast<device bfloat*>(S.b1_partials_ptr);

    const uint topk = min(v41_unpack_moe_topk(A.c4_exp_base), 6u);
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint num_e = (A.num_experts > 0u) ? A.num_experts : kNumExperts;
    const uint slot = tgid.y;
    const uint col_n = tgid.x * 256u + tid;
    if (slot >= topk || col_n >= kDim || PartBf == nullptr) return;

    const uint e = chosen[slot];
    if (e >= num_e) {
        PartBf[size_t(slot) * kDim + col_n] = bfloat(0.0f);
        return;
    }

    const float tau_l = (OPT_IN_SKIP && (S.sparse_flags & kP4SparseFlagOptInW32Skip) != 0u) ? S.tau_layer : 0.0f;
    const device bfloat* hq_s = Hq + size_t(slot) * kMoeInter;
    const device uchar* w2_e  = W2k + size_t(e) * kMoeInter * kP4KOuterW2RowBytes;
    const device uchar* nm_e  = (Norms != nullptr) ? (Norms + size_t(e) * kMoeInter) : nullptr;
    const uint nib_sh = (col_n & 1u) * 4u;
    const uint byte_off = col_n >> 1u;

    float acc = 0.0f;
    for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
        const uint sc_base = p4_kouter_base_nt(BaseNt, e, kg, c4_base_w2);
        const uint sc_inline = p4_kouter_inline_sc(Sc2k, e, kg, col_n, sc_base);
        const float scale_f = as_type<float>((sc_inline + 14u) << 23);
        float g_dot_raw = 0.0f;
        bool any_active = false;
        for (uint kk = 0u; kk < 32u; ++kk) {
            const uint k = kg * 32u + kk;
            const float hv = float(hq_s[k]);
            const uchar nm = (nm_e != nullptr) ? nm_e[k] : uchar(0x7Eu);
            if (!p4_k_is_active<OPT_IN_SKIP>(hv, nm, tau_l)) continue;
            any_active = true;
            const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
            const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
            const float fv = p4_fp4_nibble_raw_f32(nib);
            g_dot_raw = fma(fv, hv, g_dot_raw);
        }
        if (any_active) {
            acc = fma(g_dot_raw, scale_f, acc);
        }
    }

    if (Dir != nullptr) {
        for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            uint i0 = 0u, i1 = 0u, sc_base = c4_base_w2;
            const device uint* entries = nullptr;
            p4_kouter_kg_escape_range(Dir, e, kg, c4_base_w2, i0, i1, entries, sc_base);
            if (i0 == i1) continue;
            for (uint i = i0; i < i1; ++i) {
                const uint ev = entries[i];
                if ((ev & 0x1FFFu) != col_n) continue;
                const uchar sc_true = uchar((ev >> 13u) & 0xFFu);
                float g_dot_raw = 0.0f;
                for (uint kk = 0u; kk < 32u; ++kk) {
                    const uint k = kg * 32u + kk;
                    const float hv = float(hq_s[k]);
                    const uchar nm = (nm_e != nullptr) ? nm_e[k] : uchar(0x7Eu);
                    if (!p4_k_is_active<OPT_IN_SKIP>(hv, nm, tau_l)) continue;
                    const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
                    const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
                    const float fv = p4_fp4_nibble_raw_f32(nib);
                    g_dot_raw = fma(fv, hv, g_dot_raw);
                }
                acc = apply_b2_delta_base(acc, g_dot_raw, sc_true, sc_base);
                break;
            }
        }
    }
    PartBf[size_t(slot) * kDim + col_n] = bfloat(acc);
}

kernel void p3_b1_w2_kouter_20_1cl_120tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    exec_b1_w2_kouter_20_1cl_120tg<false>(A, S, tgid, tid);
}

kernel void p3_b1_w2_kouter_20_1cl_120tg_optin(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    exec_b1_w2_kouter_20_1cl_120tg<true>(A, S, tgid, tid);
}

kernel void p3_b1_w2_kouter_reduce_bf16(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= kDim) return;
    const device bfloat* PartBf = reinterpret_cast<const device bfloat*>(S.b1_partials_ptr);
    device float* Out_routed    = reinterpret_cast<device float*>(A.out_routed_ptr);
    device bfloat* Out_bf       = reinterpret_cast<device bfloat*>(A.out_ptr);
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    float sum = 0.0f;
    for (uint s = 0u; s < topk; ++s) {
        sum += float(PartBf[size_t(s) * kDim + gid]);
    }
    if (A.has_shared == 3u) {
        const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
        Out_bf[gid] = bfloat(sum + float(ShW2Bf[gid]));
    } else if (A.has_shared == 2u) {
        const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
        const float sh = float(bfloat(ShW2Part[gid] + ShW2Part[kDim + gid]));
        Out_bf[gid] = bfloat(sum + sh);
    } else if (A.has_shared != 0u) {
        Out_routed[gid] = sum;
    } else {
        Out_bf[gid] = bfloat(sum);
    }
}

// ============================================================================
// 6c. B>1 / B=32 M_cap(beta) Bucket Builder (HARD-CAPPED m_e in {1,2} sparse,
//     ALL m_e >= 3 routed directly to dense NAX on K-outer W2 — ZERO loop!)
// ============================================================================
kernel void p3_moe_count_and_bucket_build_p4(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint tg_counts[384];
    threadgroup uint sg_sums[12];
    threadgroup uint sg_offs[12];
    threadgroup uint bucket_totals[5];

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* topk_ids = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    for (uint i = tid; i < A.M_slots; i += 384u) {
        const uint e = topk_ids[i];
        if (e < A.num_experts) {
            atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = (tid < A.num_experts)
        ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed)
        : 0u;

    device uint* expert_counts  = reinterpret_cast<device uint*>(A.expert_counts_ptr);
    device uint* expert_offsets = reinterpret_cast<device uint*>(A.expert_offsets_ptr);
    device uint* expert_cursor  = reinterpret_cast<device uint*>(A.expert_cursor_ptr);

    uint sg_pref = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg_id] = sg_pref + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint ex = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) sg_offs[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_off = sg_offs[sg_id] + sg_pref;

    if (tid < A.num_experts) {
        expert_counts[tid]  = c;
        expert_offsets[tid] = row_off;
        expert_cursor[tid]  = row_off;
    }

    // Hard M_cap(beta) cap: m_cap <= kP4MCapHardMax (2u).
    // ALL m_e >= 3 (or > m_cap) route DIRECTLY to dense NAX buckets 1..4!
    const uint m_cap = min(S.m_cap_max, kP4MCapHardMax);
    uint nb[5] = {0u, 0u, 0u, 0u, 0u};
    if (c > 0u) {
        if (m_cap > 0u && c <= m_cap) {
            nb[0] = 1u;
        } else {
            uint rem = c;
            while (rem > 0u) {
                if (rem > 48u)      { nb[4]++; rem -= min(rem, 64u); }
                else if (rem > 32u) { nb[3]++; rem = 0u; }
                else if (rem > 16u) { nb[2]++; rem = 0u; }
                else                { nb[1]++; rem = 0u; }
            }
        }
    }

    uint boff[5];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 5u; ++b) {
        const uint sp = simd_prefix_exclusive_sum(nb[b]);
        if (lane == 31u) sg_sums[sg_id] = sp + nb[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
            if (lane < 12u) {
                sg_offs[lane] = p;
                if (lane == 11u) bucket_totals[b] = p + sg_sums[11u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        boff[b] = sg_offs[sg_id] + sp;
    }

    device TileDesc* tiles_base = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
    if (c > 0u) {
        if (m_cap > 0u && c <= m_cap) {
            if (boff[0] < A.bucket_tile_stride) {
                TileDesc td;
                td.expert_id = uint16_t(tid);
                td.rows      = uint16_t(c);
                td.nt_idx    = 0u;
                td.bm_mode   = 0u;
                td.row_start = row_off;
                td._pad      = 0u;
                tiles_base[0u * A.bucket_tile_stride + boff[0]] = td;
            }
        } else {
            uint rem = c;
            uint p = row_off;
            uint cur_b[5] = {boff[0], boff[1], boff[2], boff[3], boff[4]};
            while (rem > 0u) {
                uint b_idx;
                uint tk;
                if (rem > 48u)      { b_idx = 4u; tk = min(rem, 64u); }
                else if (rem > 32u) { b_idx = 3u; tk = rem; }
                else if (rem > 16u) { b_idx = 2u; tk = rem; }
                else                { b_idx = 1u; tk = rem; }
                if (cur_b[b_idx] < A.bucket_tile_stride) {
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(tk);
                    td.nt_idx    = 0u;
                    td.bm_mode   = uint16_t(b_idx);
                    td.row_start = p;
                    td._pad      = 0u;
                    tiles_base[b_idx * A.bucket_tile_stride + cur_b[b_idx]] = td;
                }
                cur_b[b_idx]++;
                p += tk;
                rem -= tk;
            }
        }
    }

    if (tid == 0u) {
        device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
        for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
            ind[i] = 0u;
        }
        for (uint b = 0u; b < 5u; ++b) {
            const uint nt_b = min(bucket_totals[b], A.bucket_tile_stride);
            // W13 stays N-outer 72 TGs across all buckets.
            ind[(0u + b) * 3u + 0u] = (nt_b > 0u) ? kC4W13Nt : 0u;
            ind[(0u + b) * 3u + 1u] = nt_b;
            ind[(0u + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
            // W2 bucket 0 (m_e <= 2 sparse): 20 TGs (128 B CL/row).
            // W2 buckets 1..4 (m_e >= 3 dense NAX (64,128,32,8)): 40 TGs (40 * 128 = 5120).
            const uint w2_gx = (b == 0u) ? 20u : 40u;
            ind[(kP3W2IndBase + b) * 3u + 0u] = (nt_b > 0u) ? w2_gx : 0u;
            ind[(kP3W2IndBase + b) * 3u + 1u] = nt_b;
            ind[(kP3W2IndBase + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
        }
    }
}

// Single-pass sparse K-outer W2 for m_e in {1, 2} ONLY (ZERO multi-pass m=1..2 loop!).
// Grid = (20, nt_0, 1), TG = 256 thr (256 cols = 128 B exact 1 CL/row, die-proof!).
template <bool OPT_IN_SKIP>
static inline void exec_w2_kouter_14k2_m2_b2(
    constant P3MoeDispatchArgs& A,
    constant MoeSparsePtrs& S,
    uint2 tgid,
    uint tid)
{
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr);
    const TileDesc td = tiles[tgid.y];
    const uint e = td.expert_id;
    const uint rows = min(uint(td.rows), kP4MCapHardMax);
    const uint r0 = td.row_start;
    const uint col_n = tgid.x * 256u + tid;
    if (e >= A.num_experts || col_n >= kDim || rows == 0u) return;

    const device bfloat* Hq   = reinterpret_cast<const device bfloat*>(A.hq_ptr);
    const device uchar* W2k   = reinterpret_cast<const device uchar*>(S.w2_kouter_tiles);
    const device uchar* Sc2k  = reinterpret_cast<const device uchar*>(S.w2_kouter_scales);
    const device uchar* Dir   = reinterpret_cast<const device uchar*>(S.w2_14k2_dir_ptr);
    const device uchar* Norms = reinterpret_cast<const device uchar*>(S.w2_col_norms_fp8);
    const device uint* BaseNt = p4_resolve_base_nt_ptr(reinterpret_cast<const device uint*>(S.w2_base_nt_1b_ptr), Dir);
    device bfloat* Y_sorted   = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    const float tau_l = (OPT_IN_SKIP && (S.sparse_flags & kP4SparseFlagOptInW32Skip) != 0u) ? S.tau_layer : 0.0f;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const device bfloat* hq0 = Hq + size_t(r0) * kMoeInter;
    const device bfloat* hq1 = (rows > 1u) ? (Hq + size_t(r0 + 1u) * kMoeInter) : nullptr;
    const device uchar* w2_e = W2k + size_t(e) * kMoeInter * kP4KOuterW2RowBytes;
    const device uchar* nm_e = (Norms != nullptr) ? (Norms + size_t(e) * kMoeInter) : nullptr;
    const uint nib_sh = (col_n & 1u) * 4u;
    const uint byte_off = col_n >> 1u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
        const uint sc_base = p4_kouter_base_nt(BaseNt, e, kg, c4_base_w2);
        const uint sc_inline = p4_kouter_inline_sc(Sc2k, e, kg, col_n, sc_base);
        const float scale_f = as_type<float>((sc_inline + 14u) << 23);
        float d0_raw = 0.0f;
        float d1_raw = 0.0f;
        bool any0 = false;
        bool any1 = false;
        for (uint kk = 0u; kk < 32u; ++kk) {
            const uint k = kg * 32u + kk;
            const uchar nm = (nm_e != nullptr) ? nm_e[k] : uchar(0x7Eu);
            const float h0 = float(hq0[k]);
            const float h1 = (hq1 != nullptr) ? float(hq1[k]) : 0.0f;
            const bool a0 = p4_k_is_active<OPT_IN_SKIP>(h0, nm, tau_l);
            const bool a1 = (hq1 != nullptr) && p4_k_is_active<OPT_IN_SKIP>(h1, nm, tau_l);
            if (!a0 && !a1) continue; // Single-pass union skip!
            const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
            const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
            const float fv = p4_fp4_nibble_raw_f32(nib);
            if (a0) { any0 = true; d0_raw = fma(fv, h0, d0_raw); }
            if (a1) { any1 = true; d1_raw = fma(fv, h1, d1_raw); }
        }
        if (any0) acc0 = fma(d0_raw, scale_f, acc0);
        if (any1) acc1 = fma(d1_raw, scale_f, acc1);
    }

    if (Dir != nullptr) {
        for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            uint i0 = 0u, i1 = 0u, sc_base = c4_base_w2;
            const device uint* entries = nullptr;
            p4_kouter_kg_escape_range(Dir, e, kg, c4_base_w2, i0, i1, entries, sc_base);
            if (i0 == i1) continue;
            for (uint i = i0; i < i1; ++i) {
                const uint ev = entries[i];
                if ((ev & 0x1FFFu) != col_n) continue;
                const uchar sc_true = uchar((ev >> 13u) & 0xFFu);
                float d0_raw = 0.0f;
                float d1_raw = 0.0f;
                for (uint kk = 0u; kk < 32u; ++kk) {
                    const uint k = kg * 32u + kk;
                    const uchar nm = (nm_e != nullptr) ? nm_e[k] : uchar(0x7Eu);
                    const float h0 = float(hq0[k]);
                    const float h1 = (hq1 != nullptr) ? float(hq1[k]) : 0.0f;
                    const bool a0 = p4_k_is_active<OPT_IN_SKIP>(h0, nm, tau_l);
                    const bool a1 = (hq1 != nullptr) && p4_k_is_active<OPT_IN_SKIP>(h1, nm, tau_l);
                    if (!a0 && !a1) continue;
                    const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
                    const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
                    const float fv = p4_fp4_nibble_raw_f32(nib);
                    if (a0) d0_raw = fma(fv, h0, d0_raw);
                    if (a1) d1_raw = fma(fv, h1, d1_raw);
                }
                acc0 = apply_b2_delta_base(acc0, d0_raw, sc_true, sc_base);
                if (hq1 != nullptr) acc1 = apply_b2_delta_base(acc1, d1_raw, sc_true, sc_base);
                break;
            }
        }
    }

    Y_sorted[size_t(r0) * kDim + col_n] = bfloat(acc0);
    if (rows > 1u) {
        Y_sorted[size_t(r0 + 1u) * kDim + col_n] = bfloat(acc1);
    }
}

kernel void p3_w2_kouter_14k2_m2_b2(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    exec_w2_kouter_14k2_m2_b2<false>(A, S, tgid, tid);
}

kernel void p3_w2_kouter_14k2_m2_b2_optin(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    exec_w2_kouter_14k2_m2_b2<true>(A, S, tgid, tid);
}

// ============================================================================
// 6d. M=4096 Prefill Legal (64, 128, 32, 8) K-Outer W2 NAX Kernel
//     - K-loop TGMem = 24 KiB (Ws0 8 KiB + Ws1 8 KiB + As 8 KiB) <= 32 KiB
//     - Epilogue TGMem = 32 KiB (BM=64 x BN=128 FP32 = 32,768 B EXACT)
//     - transpose_right = false (K-outer [E, 2304, 2560 B])
//     - NEVER (64, 256, 16) single-shot 64 KiB!
// ============================================================================
template <int BM, int BUCKET_ID, bool OUT_FP32>
static inline void exec_w2_kouter_nax_64_128_32_8(
    constant P3MoeDispatchArgs& A,
    constant MoeSparsePtrs& S,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    // 16 KiB TGMem-exact K-outer W2 NAX (2 x BN=64 sub-passes covering 128 cols per TG):
    //   - Mainloop: As[BM, 64] (<= 8 KiB) + Ws0[32, 64] (4 KiB) + Ws1[32, 64] (4 KiB) = 16,384 B EXACT!
    //   - Epilogue: tg_pool[BM, 64] FP32 (<= 16,384 B EXACT!)
    //   - Grid = (40, nt_b, 1), TG = 256 thr (8 SGs) — 100% ABI & bit-exact!
    constexpr int BN_SUB = 64;
    constexpr int BK = 32;
    constexpr int NSG = 8;
    constexpr auto desc = matmul2d_descriptor(BM, BN_SUB, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
                                 + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint n0_tg = tgid.x * 128u;
    const uint rows = td.rows, r0 = td.row_start, e = td.expert_id;

    const device bfloat* Hq   = reinterpret_cast<const device bfloat*>(A.hq_ptr);
    const device uchar* W2k   = reinterpret_cast<const device uchar*>(S.w2_kouter_tiles);
    const device uchar* Sc2k  = reinterpret_cast<const device uchar*>(S.w2_kouter_scales);
    const device uint* BaseNt = reinterpret_cast<const device uint*>(S.w2_base_nt_1b_ptr);
    const device uchar* Dir   = reinterpret_cast<const device uchar*>(S.w2_14k2_dir_ptr);
    device bfloat* Y_sorted   = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    // tg_pool is 4096 floats = 16,384 B = 8,192 bfloat:
    //   Ws0 = [0..2047] bf16 (4 KiB), Ws1 = [2048..4095] bf16 (4 KiB), As = [4096..4096+BM*64-1] bf16 (<= 8 KiB)
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + uint(BK * BN_SUB);
    threadgroup bfloat* As  = Ws1 + uint(BK * BN_SUB);

    auto tA_buf = tensor<threadgroup bfloat, extents<int, 64, BM>, tensor_inline>(As, extents<int, 64, BM>());
    auto tB0    = tensor<threadgroup bfloat, extents<int, BN_SUB, BK>, tensor_inline>(Ws0, extents<int, BN_SUB, BK>());
    auto tB1    = tensor<threadgroup bfloat, extents<int, BN_SUB, BK>, tensor_inline>(Ws1, extents<int, BN_SUB, BK>());
    auto sA0    = tA_buf.template slice<BK, BM>(0, 0);

    const device uchar* w2_e = W2k + size_t(e) * kMoeInter * kP4KOuterW2RowBytes;
    const device uchar* sc_e = Sc2k + size_t(e) * kP4KOuterW2Kg * kP4KOuterW2ScaleRowBytes;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);

    auto load_a64 = [&](uint k_base) {
        constexpr uint kVecsPerRow = 8u; // 64 bfloat / 8 = 8 uint4
        const uint total_vecs = uint(BM) * kVecsPerRow;
        for (uint vi = tid; vi < total_vecs; vi += 256u) {
            const uint rr = vi / kVecsPerRow;
            const uint cc = (vi % kVecsPerRow) * 8u;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(As + rr * 64u + cc);
            if (rr < rows && (k_base + cc) < kMoeInter) {
                dst[0] = *reinterpret_cast<const device uint4*>(Hq + size_t(r0 + rr) * kMoeInter + k_base + cc);
            } else {
                dst[0] = uint4(0u);
            }
        }
    };

    for (uint n_sub = 0u; n_sub < 2u; ++n_sub) {
        const uint n0 = n0_tg + n_sub * uint(BN_SUB);
        auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

        auto load_w_kouter = [&](uint kg, threadgroup bfloat* Wdst) {
            // 256 threads load [BK=32, BN_SUB=64] FP4 -> 8 cols (4 B = 1 uint) per thread!
            const uint sc_base = p4_kouter_base_nt(BaseNt, e, kg, c4_base_w2);
            const device uint* sc_row = reinterpret_cast<const device uint*>(sc_e + size_t(kg) * kP4KOuterW2ScaleRowBytes);
            const uint kk = tid >> 3u;     // 0..31
            const uint cb = tid & 7u;      // 0..7 (8 cols each -> 64 cols)
            const uint col_base = n0 + cb * 8u;
            const uint k_idx = kg * 32u + kk;
            const uint sc_word = sc_row[col_base >> 4u];
            const uint sc_shift_base = (col_base & 8u) ? 16u : 0u;
            const uint wp = *reinterpret_cast<const device uint*>(
                w2_e + size_t(k_idx) * kP4KOuterW2RowBytes + (col_base >> 1u));
            threadgroup bfloat* dst = Wdst + kk * uint(BN_SUB) + cb * 8u;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                const uint nib = (wp >> (j * 4u)) & 0xFu;
                const uint sc_u8 = sc_base + ((sc_word >> (sc_shift_base + j * 2u)) & 3u);
                const float f = p4_fp4_nibble_raw_f32(nib)
                              * as_type<float>((sc_u8 + 14u) << 23);
                dst[j] = bfloat(f);
            }
        };

        load_a64(0u);
        load_w_kouter(0u, Ws0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
            if (kg + 1u < kP4KOuterW2Kg) {
                load_w_kouter(kg + 1u, (buf == 0) ? Ws1 : Ws0);
            }
            auto sA = tA_buf.template slice<BK, BM>(int((kg & 1u) * 32u), 0);
            if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((kg & 1u) == 1u && (kg + 1u) < kP4KOuterW2Kg) {
                load_a64((kg + 1u) * 32u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            buf ^= 1;
        }

        auto tY = tensor<threadgroup float, extents<int, BN_SUB, BM>, tensor_inline>(tg_pool, extents<int, BN_SUB, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (Dir != nullptr) {
            for (uint kg = 0u; kg < kP4KOuterW2Kg; ++kg) {
                uint i0 = 0u, i1 = 0u, sc_base = c4_base_w2;
                const device uint* entries = nullptr;
                p4_kouter_kg_escape_range(Dir, e, kg, c4_base_w2, i0, i1, entries, sc_base);
                if (i0 == i1) continue;
                for (uint i = i0; i < i1; ++i) {
                    const uint ev = entries[i];
                    const uint col_n = ev & 0x1FFFu;
                    if (col_n < n0 || col_n >= n0 + uint(BN_SUB)) continue;
                    const uint col_loc = col_n - n0;
                    if ((col_loc & (uint(NSG) - 1u)) != sg_id) continue;
                    const uchar sc_true = uchar((ev >> 13u) & 0xFFu);
                    const uint nib_sh = (col_n & 1u) * 4u;
                    const uint byte_off = col_n >> 1u;
                    for (uint r = 0u; r < rows; ++r) {
                        const uint k = kg * 32u + lane;
                        const float hv = float(Hq[size_t(r0 + r) * kMoeInter + k]);
                        const uint wb = uint(w2_e[size_t(k) * kP4KOuterW2RowBytes + byte_off]);
                        const uint nib = (wb >> (nib_sh & 7u)) & 0xFu;
                        const float fv = p4_fp4_nibble_raw_f32(nib);
                        const float d_raw = simd_sum(fv * hv);
                        if (lane == 0u) {
                            tg_pool[r * uint(BN_SUB) + col_loc] = apply_b2_delta_base(
                                tg_pool[r * uint(BN_SUB) + col_loc], d_raw, sc_true, sc_base);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (OUT_FP32) {
            device float* Y_fp32 = reinterpret_cast<device float*>(A.y_sorted_ptr);
            for (uint r = sg_id; r < rows; r += uint(NSG)) {
                for (uint c = lane; c < uint(BN_SUB); c += 32u) {
                    if (n0 + c < kDim) {
                        Y_fp32[size_t(r0 + r) * kDim + n0 + c] = tg_pool[r * uint(BN_SUB) + c];
                    }
                }
            }
        } else {
            for (uint r = sg_id; r < rows; r += uint(NSG)) {
                for (uint c = lane; c < uint(BN_SUB); c += 32u) {
                    if (n0 + c < kDim) {
                        Y_sorted[size_t(r0 + r) * kDim + n0 + c] = bfloat(tg_pool[r * uint(BN_SUB) + c]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define P4_DEF_W2_KOUTER_NAX(BM, BID) \
kernel void p3_w2_kouter_nax_##BM( \
    constant P3MoeDispatchArgs& A [[buffer(0)]], \
    constant MoeSparsePtrs& S [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_kouter_nax_64_128_32_8<BM, BID, false>(A, S, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_kouter_nax_##BM##_fp32( \
    constant P3MoeDispatchArgs& A [[buffer(0)]], \
    constant MoeSparsePtrs& S [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[4096]; exec_w2_kouter_nax_64_128_32_8<BM, BID, true>(A, S, tgid, tid, sg, lane, tg_pool); }

P4_DEF_W2_KOUTER_NAX(16, 1)
P4_DEF_W2_KOUTER_NAX(32, 2)
P4_DEF_W2_KOUTER_NAX(48, 3)
P4_DEF_W2_KOUTER_NAX(64, 4)

// ============================================================================
// 6e. Optional Dual-Pointer exec_w13_split_nax (W1 BK=512 = 65 exact CLs,
//     W3 K-outer [E,2304,2560 B] + [E,2304,40 B], 0 B extra g_k / X / Set 24)
// ============================================================================
template <int BM, int BUCKET_ID, int NSG>
static inline void exec_w13_split_nax(
    constant P3MoeDispatchArgs& A,
    constant MoeSparsePtrs& S,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = (BM == 16) ? 32 : 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    constexpr uint kBufElems = uint(BN * BK);
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + kBufElems;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    if (e >= A.num_experts || nt >= kC4W13Nt) return;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);

    device bfloat* X_sorted    = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W1_spl  = reinterpret_cast<const device uint*>(S.w1_tiles_split);
    const device uchar* W3_spl = reinterpret_cast<const device uchar*>(S.w3_tiles_split);
    const device uchar* S3_spl = reinterpret_cast<const device uchar*>(S.w3_scales_split);
    const device float* rws    = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq          = reinterpret_cast<device bfloat*>(A.hq_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSupU32s = kP4W1SplitSuperTileBytes / 4u; // 2080 u32 = 8,320 B = 65 exact CLs
    constexpr uint kSteps = kDim / uint(BK);

    auto load_w_split = [&](uint step, threadgroup bfloat* Wdst) {
        if (BK == 32) {
            const uint kg = step; // 0..159
            const uint r_loc = tid >> 1u, q_hlf = tid & 1u;
            const bool is_w3 = (r_loc >= 32u);
            const uint r32 = r_loc & 31u;
            const uint row = nt * 32u + r32;
            uint sc_u8;
            uint2 w2;
            if (!is_w3) {
                const uint sup = kg >> 4u, g = kg & 15u;
                const device uint* sp = W1_spl + ((size_t(e) * kC4W13Nt + nt) * kP4W1SplitSuperKt + sup) * kSupU32s;
                sc_u8 = c4_base_w13 + ((sp[r32] >> (2u * g)) & 3u);
                w2 = reinterpret_cast<const device uint2*>(sp + 32u)[(g * 32u + r32) * 2u + q_hlf];
            } else {
                const uint sb = uint(S3_spl[(size_t(e) * kMoeInter + row) * kP4W3SplitScaleRowBytes + (kg >> 2u)]);
                sc_u8 = c4_base_w13 + ((sb >> ((kg & 3u) * 2u)) & 3u);
                w2 = reinterpret_cast<const device uint2*>(W3_spl + (size_t(e) * kMoeInter + row) * kP4KOuterW2RowBytes + kg * 16u)[q_hlf];
            }
            threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 32u + q_hlf * 16u);
            bfloat4 a, b;
            decode_fp4_x8_vec_safe<true>(w2.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
            decode_fp4_x8_vec_safe<true>(w2.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
        } else {
            const uint r_loc = tid >> 1u, w_hlf = tid & 1u;
            const uint kg = step * 2u + w_hlf; // 0..159
            const bool is_w3 = (r_loc >= 32u);
            const uint r32 = r_loc & 31u;
            const uint row = nt * 32u + r32;
            uint sc_u8;
            uint4 wv;
            if (!is_w3) {
                const uint sup = kg >> 4u, g = kg & 15u;
                const device uint* sp = W1_spl + ((size_t(e) * kC4W13Nt + nt) * kP4W1SplitSuperKt + sup) * kSupU32s;
                sc_u8 = c4_base_w13 + ((sp[r32] >> (2u * g)) & 3u);
                wv = reinterpret_cast<const device uint4*>(sp + 32u)[g * 32u + r32];
            } else {
                const uint sb = uint(S3_spl[(size_t(e) * kMoeInter + row) * kP4W3SplitScaleRowBytes + (kg >> 2u)]);
                sc_u8 = c4_base_w13 + ((sb >> ((kg & 3u) * 2u)) & 3u);
                wv = *reinterpret_cast<const device uint4*>(W3_spl + (size_t(e) * kMoeInter + row) * kP4KOuterW2RowBytes + kg * 16u);
            }
            threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 64u + w_hlf * 32u);
            bfloat4 a, b;
            decode_fp4_x8_vec_safe<true>(wv.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
            decode_fp4_x8_vec_safe<true>(wv.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
            decode_fp4_x8_vec_safe<true>(wv.z, sc_u8, a, b); wd4[4] = a; wd4[5] = b;
            decode_fp4_x8_vec_safe<true>(wv.w, sc_u8, a, b); wd4[6] = a; wd4[7] = b;
        }
    };

    load_w_split(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w_split(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply separate W1 & W3 14S2 escape dirs cleanly!
    const uint row_local = nt * 32u + lane;
    const uint rg = e * kMoeInter + row_local;
    const device uint4* Xu4 = reinterpret_cast<const device uint4*>(A.x_sorted_ptr);
    if (S.w1_b2_csr_ptr != 0ull) {
        const device uchar* csr1 = reinterpret_cast<const device uchar*>(S.w1_b2_csr_ptr);
        uint m1 = 0u;
        if (b2_nt_has_escape(csr1, e * kC4W13Nt + nt, m1)) {
            uint i0 = 0u, i1 = 0u;
            const device ushort* rv = nullptr;
            b2_row_escape_range(csr1, m1, e, rg, i0, i1, rv);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = rv[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint sup = kg >> 4u, g = kg & 15u;
                const device uint* sp = W1_spl + ((size_t(e) * kC4W13Nt + nt) * kP4W1SplitSuperKt + sup) * kSupU32s;
                const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u)[g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    tg_pool[r * 64u + lane] = apply_b2_delta_base(
                        tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]),
                        sc_true, c4_base_w13);
                }
            }
        }
    }
    if (S.w3_b2_csr_ptr != 0ull) {
        const device uchar* csr3 = reinterpret_cast<const device uchar*>(S.w3_b2_csr_ptr);
        uint m3 = 0u;
        if (b2_nt_has_escape(csr3, e * kC4W13Nt + nt, m3)) {
            uint i0 = 0u, i1 = 0u;
            const device ushort* rv = nullptr;
            b2_row_escape_range(csr3, m3, e, rg, i0, i1, rv);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = rv[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint4 wv = *reinterpret_cast<const device uint4*>(
                    W3_spl + (size_t(e) * kMoeInter + row_local) * kP4KOuterW2RowBytes + kg * 16u);
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    tg_pool[r * 64u + 32u + lane] = apply_b2_delta_base(
                        tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]),
                        sc_true, c4_base_w13);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        const float h = exact_swiglu_weighted(tg_pool[r * 64u + lane], tg_pool[r * 64u + 32u + lane], rws[r0 + r], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hq[size_t(r0 + r) * kMoeInter + row_local] = act_quant_bf16(h, sc_aq);
    }
}

#define P4_DEF_W13_SPLIT_NAX(BM, BID, NSG) \
kernel void p3_w13_split_nax_b2_##BM( \
    constant P3MoeDispatchArgs& A [[buffer(0)]], \
    constant MoeSparsePtrs& S [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; exec_w13_split_nax<BM, BID, NSG>(A, S, tgid, tid, sg, lane, tg_pool); }

P4_DEF_W13_SPLIT_NAX(16, 1, 4)
P4_DEF_W13_SPLIT_NAX(32, 2, 4)
P4_DEF_W13_SPLIT_NAX(48, 3, 4)
P4_DEF_W13_SPLIT_NAX(64, 4, 4)

// Build compacted active-k index list for K-outer W2 (post-act_quant Hq or PO-D2-4 conservative bound).
// In Track-A default mode (tau_l <= 0.0f or !opt_in), keeps every exact nonzero h_k != 0.
// In Track-B opt-in mode (tau_l > 0.0f), applies PO-D2-4 upper bound (1.0672f * |h| + 2^-9 * sc_aq) * ceil_e4m3fn(norm) >= tau_l.
kernel void p3_w2_kouter_active_k_po_d2_4(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant MoeSparsePtrs& S [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint slot = tgid.x;
    if (slot >= A.M_slots || S.w2_kouter_active_k_ptr == 0ull) return;
    const device uint* topk_ids = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    const device uint* inv_order = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    const uint e = topk_ids[slot];
    const uint pos = inv_order[slot];
    if (e >= A.num_experts || pos == ~0u || pos >= A.M_slots_padded) return;

    const device bfloat* Hq   = reinterpret_cast<const device bfloat*>(A.hq_ptr);
    const device uchar* Norms = reinterpret_cast<const device uchar*>(S.w2_col_norms_fp8);
    device ushort* ActiveOut  = reinterpret_cast<device ushort*>(S.w2_kouter_active_k_ptr) + size_t(pos) * kMoeInter;

    const float tau_l = ((S.sparse_flags & kP4SparseFlagOptInW32Skip) != 0u) ? S.tau_layer : 0.0f;
    const device bfloat* h_row = Hq + size_t(pos) * kMoeInter;
    const device uchar* nm_e = (Norms != nullptr) ? (Norms + size_t(e) * kMoeInter) : nullptr;

    threadgroup uint sg_counts[8];
    uint base_off = 0u; // Thread-uniform register running total (zero TGMem WAR race!)

    for (uint kg = 0u; kg < kP4KOuterW2Kg; kg += 8u) {
        const uint my_kg = kg + sg_id;
        float sc_aq = 0.0f;
        float h_val = 0.0f;
        uchar nm = uchar(0x7Eu);
        bool active = false;
        if (my_kg < kP4KOuterW2Kg) {
            const uint k = my_kg * 32u + lane;
            h_val = float(h_row[k]);
            sc_aq = act_scale_fn(max(simd_max(fabs(h_val)), 1e-4f));
            if (nm_e != nullptr) nm = nm_e[k];
            if (tau_l <= 0.0f) {
                active = (h_val != 0.0f);
            } else {
                active = (h_val != 0.0f) && (p4_po_d2_4_score(fabs(h_val), sc_aq, nm) >= tau_l);
            }
        }
        const uint sg_tot = simd_sum(active ? 1u : 0u);
        const uint sg_pre = simd_prefix_exclusive_sum(active ? 1u : 0u);
        if (lane == 31u) sg_counts[sg_id] = sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint blk_off = base_off;
        for (uint s = 0u; s < sg_id; ++s) blk_off += sg_counts[s];
        if (my_kg < kP4KOuterW2Kg && active) {
            ActiveOut[blk_off + sg_pre] = ushort(my_kg * 32u + lane);
        }
        uint step_tot = 0u;
        for (uint s = 0u; s < 8u; ++s) step_tot += sg_counts[s];
        base_off += step_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// ============================================================================
// UP6-TB2 TRACK B OPT-IN KERNELS (STRICTLY OFF BY DEFAULT)
//   - P11-7b (--opt-in-moe-p11-7b): BK=256 7xuint4 (112 B/row), 57-CL B2 super-tile (7,296 B)
//     Co-benchable simd_shuffle(kP11_lut, q/r) (0 ldc / 0 smem / 0 bank conf) vs constant half2[128]
//   - P12-11b (--opt-in-moe-p12-11b-mid): Zero-Stitch 60-CL Split-Plane (7,680 B exact, 16 B aligned)
//     PO-D2-5 minimal (c * 1821u) >> 18u + (rem * 683u) >> 13u + spare-code OOB guards (c >= 121u, c >= 1728u)
// ============================================================================

// Unscaled dot-product scaling: true scale is 2^(sc_u8 - 127).
// Branchless split e1 + e2 = sc_u8 + 127 stays normal FP32 across ALL sc_u8 in [0..254].
static inline float tb2_scale_unscaled_dot_safe(float d_u, uint sc_u8) {
    const uint sum = sc_u8 + 127u;
    const uint e1  = sum >> 1u;
    const uint e2  = sum - e1;
    return (d_u * as_type<float>(e1 << 23u)) * as_type<float>(e2 << 23u);
}

static inline float tb2_apply_b2_delta_unscaled(float acc, float d_u, uchar sc_true, uint b2_base) {
    const float true_term = tb2_scale_unscaled_dot_safe(d_u, uint(sc_true));
    const float def_term  = d_u * as_type<float>(b2_base << 23u);
    return (acc - def_term) + true_term;
}

// Extract 7-bit pair code directly from device uint* (zero 28-GPR pk[7] register footprint -> 0 B spill!)
static inline uint tb2_p11_extract_7b_dev(const device uint* row_u32, uint pair_idx) {
    const uint bit_pos = pair_idx * 7u;
    const uint widx = bit_pos >> 5u;
    const uint sh   = bit_pos & 31u;
    uint val = (row_u32[widx] >> sh) & 0x7Fu;
    if (sh > 25u) {
        const uint sh_hi = (32u - sh) & 31u;
        val |= (row_u32[widx + 1u] << sh_hi) & 0x7Fu;
    }
    return val;
}

// Decode & dot 1 group-32 (16 pairs) of P11-7b using EITHER:
//   USE_H2_LUT == false: simd_shuffle(lut_p11, q/r) + lanes 11..17 spare half2 (0 ldc / 0 smem / 0 bank conf!)
//   USE_H2_LUT == true : constant half2 kTb2P11PairH2Bits[128] (512 B LUT, free spare codes 121..127)
// Precondition when USE_H2_LUT == false: ALL lanes 0..17 MUST be active (uniform simdgroup).
template <bool USE_H2_LUT>
static inline float tb2_p11_dot_g32_unscaled(
    const device uint* row_u32,
    uint g,
    const device uint4* X_bk256,
    float lut_p11_scalar,
    uint lut_p11_spare_h2)
{
    float d = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint u = 0u; u < 4u; ++u) {
        const uint4 xv = X_bk256[g * 4u + u];
        const float4 x0 = float4(as_type<bfloat4>(xv.xy));
        const float4 x1 = float4(as_type<bfloat4>(xv.zw));
        float w[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint p_idx = g * 16u + u * 4u + j;
            const uint c = tb2_p11_extract_7b_dev(row_u32, p_idx);
            if (USE_H2_LUT) {
                (void)lut_p11_scalar;
                (void)lut_p11_spare_h2;
                const half2 h2 = as_type<half2>(kTb2P11PairH2Bits[c & 127u]);
                w[j * 2u + 0u] = float(h2.x);
                w[j * 2u + 1u] = float(h2.y);
            } else {
                // Guarded PO-D2-5: uniform simd_shuffle across ALL lanes (no divergent branch around shuffle!)
                const bool is_valid = (c < kTb2P11ValidPairs);
                const uint safe_c = is_valid ? c : 0u;
                const uint sh11 = kTb2Div11Shift & 31u;
                const uint q = (safe_c * kTb2Div11Mult) >> sh11;
                const uint r = safe_c - q * 11u;
                const float s0 = simd_shuffle(lut_p11_scalar, q);
                const float s1 = simd_shuffle(lut_p11_scalar, r);
                const uint sp_lane = 11u + min(is_valid ? 0u : (c - kTb2P11ValidPairs), 6u);
                const half2 sp_h2 = as_type<half2>(simd_shuffle(lut_p11_spare_h2, sp_lane));
                w[j * 2u + 0u] = is_valid ? s0 : float(sp_h2.x);
                w[j * 2u + 1u] = is_valid ? s1 : float(sp_h2.y);
            }
        }
        d = fma(w[0], x0.x, fma(w[1], x0.y, fma(w[2], x0.z, fma(w[3], x0.w, d))));
        d = fma(w[4], x1.x, fma(w[5], x1.y, fma(w[6], x1.z, fma(w[7], x1.w, d))));
    }
    return d;
}

template <bool USE_H2_LUT>
static inline float tb2_p11_dot_bk256(
    const device uint4* row_7u4,
    uint s_16,
    const device uint4* X_bk256,
    float lut_p11_scalar,
    uint lut_p11_spare_h2,
    uint b2_base)
{
    const device uint* row_u32 = reinterpret_cast<const device uint*>(row_7u4);
    float acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint g = 0u; g < 8u; ++g) {
        const uint sub = g >> 2u;
        const uint gl  = g & 3u;
        const uint sc_u8 = b2_base + (((s_16 >> (sub * 8u)) >> (2u * gl)) & 3u);
        const float d_u = tb2_p11_dot_g32_unscaled<USE_H2_LUT>(row_u32, g, X_bk256, lut_p11_scalar, lut_p11_spare_h2);
        acc += d_u * as_type<float>(sc_u8 << 23u);
    }
    return acc;
}

// Extract 11-bit triplet from P12-11b triplet plane (aligned const device uint* at byte offset 640).
static inline uint tb2_p12_extract_11b(const device uint* trip_u32, uint r_slot, uint t_idx) {
    const uint bit_pos = r_slot * kTb2P12RowTripletBits + t_idx * 11u;
    const uint widx = bit_pos >> 5u;
    const uint sh   = bit_pos & 31u;
    uint val = (trip_u32[widx] >> sh) & 0x7FFu;
    if (sh > 21u) {
        const uint sh_hi = (32u - sh) & 31u;
        val |= (trip_u32[widx + 1u] << sh_hi) & 0x7FFu;
    }
    return val;
}

// Zero-Stitch 60-CL Split-Plane P12-11b BK=256 dot product (1 row, 8 g32):
//   - Plane 0 (bytes 0..127, 1 CL): B2 2-bit UE8M0 scales
//   - Plane 1 (bytes 128..639, 4 CLs = 32 uint4): exact raw 4-bit FP4 leftovers (w30, w31 of each g32)
//   - Plane 2 (bytes 640..7679, 55 CLs = 40*11 uint4): 5,120 x 11-bit triplets (10/g32, w0..w29)
//   - PO-D2-5 minimal exact magic-mul: d2 = (c * 1821u) >> 18u; (NEVER 456u >> 16u!)
//   - Mandatory spare-code OOB guard: c >= 1728u safely guarded (never indexes OOB into kP12_lut!).
//   - Odd/even sign-alternated codebook via uniform simd_shuffle(kP12_lut, d) (12 <= 32 lanes).
static inline float tb2_p12_dot_bk256_60cl(
    const device uchar* st_bytes,
    uint r_slot,
    uint s_16,
    const device uint4* X_bk256,
    float lut_p12_scalar,
    uint b2_base)
{
    const device uchar* lv_bytes = st_bytes + kTb2P12LeftoverOff + r_slot * 8u;
    const device uint*  trip_u32 = reinterpret_cast<const device uint*>(st_bytes + kTb2P12TripletOff);
    float acc = 0.0f;

    #pragma clang loop unroll(disable)
    for (uint g = 0u; g < 8u; ++g) {
        const uint sub = g >> 2u;
        const uint gl  = g & 3u;
        const uint sc_u8 = b2_base + (((s_16 >> (sub * 8u)) >> (2u * gl)) & 3u);
        const float sc_f = as_type<float>(sc_u8 << 23u);
        const device bfloat* xb = reinterpret_cast<const device bfloat*>(X_bk256 + g * 4u);

        // Stream 10 triplets (w0..w29) directly into d_trip (NO float w[30] array -> 0 B AGX3 stack spill!)
        float d_trip = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint t = 0u; t < 10u; ++t) {
            const uint c = tb2_p12_extract_11b(trip_u32, r_slot, g * 10u + t);
            const bool is_valid = (c < kTb2P12ValidTriplets);
            const uint safe_c = is_valid ? c : 0u;
            const uint sh144 = kTb2Div144MinShift & 31u;
            const uint sh12 = kTb2Div12MinShift & 31u;
            const uint d2 = (safe_c * kTb2Div144MinMult) >> sh144;
            const uint rem = safe_c - d2 * 144u;
            const uint d1 = (rem * kTb2Div12MinMult) >> sh12;
            const uint d0 = rem - d1 * 12u;

            const bool even_t = ((t & 1u) == 0u);
            const uint idx0 = even_t ? d2 : (11u - d2);
            const uint idx1 = even_t ? (11u - d1) : d1;
            const uint idx2 = even_t ? d0 : (11u - d0);
            const float v0 = simd_shuffle(lut_p12_scalar, idx0);
            const float v1 = simd_shuffle(lut_p12_scalar, idx1);
            const float v2 = simd_shuffle(lut_p12_scalar, idx2);

            const float w0 = is_valid ? (even_t ?  v0 : -v0) : 0.0f;
            const float w1 = is_valid ? (even_t ? -v1 :  v1) : 0.0f;
            const float w2 = is_valid ? (even_t ?  v2 : -v2) : 0.0f;
            const uint base_w = t * 3u;
            d_trip = fma(w0, float(xb[base_w + 0u]),
                     fma(w1, float(xb[base_w + 1u]),
                     fma(w2, float(xb[base_w + 2u]), d_trip)));
        }

        // Accumulate w30..w31 (exact raw 4-bit FP4 leftovers from Plane 1)
        const uint lv = uint(lv_bytes[g]);
        const uint lv_lo = lv & 0x0Fu;
        const uint lv_hi = (lv >> 4u) & 0x0Fu;
        const float2 flv = float2(as_type<half2>(
            ((lv_lo & 0x8u) << 12) | ((lv_lo & 0x7u) << 9) |
            (((lv_hi & 0x8u) << 12) | ((lv_hi & 0x7u) << 9)) << 16));
        const float d_lv_raw = fma(flv.x, float(xb[30]), flv.y * float(xb[31]));
        acc += d_trip * sc_f + scale_fp4_dot_safe<true>(d_lv_raw, sc_u8);
    }
    return acc;
}

// Helper: load g32 unscaled dot for P11-7b B2 escape correction.
// MUST NOT call simd_shuffle: B2 escape loops have per-lane bounds (i0/i1 diverge across lanes!),
// so index constant LUTs directly (0 divergent-shuffle UB).
template <bool USE_H2_LUT>
static inline float tb2_p11_dot_single_g32_esc(
    const device uint4* row_7u4,
    uint g,
    const device uint4* X_bk256)
{
    const device uint* row_u32 = reinterpret_cast<const device uint*>(row_7u4);
    float d = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint u = 0u; u < 4u; ++u) {
        const uint4 xv = X_bk256[g * 4u + u];
        const float4 x0 = float4(as_type<bfloat4>(xv.xy));
        const float4 x1 = float4(as_type<bfloat4>(xv.zw));
        float w[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = tb2_p11_extract_7b_dev(row_u32, g * 16u + u * 4u + j);
            if (USE_H2_LUT) {
                const half2 h2 = as_type<half2>(kTb2P11PairH2Bits[c & 127u]);
                w[j * 2u + 0u] = float(h2.x);
                w[j * 2u + 1u] = float(h2.y);
            } else if (c < kTb2P11ValidPairs) {
                const uint sh11 = kTb2Div11Shift & 31u;
                const uint q = (c * kTb2Div11Mult) >> sh11;
                const uint r = c - q * 11u;
                w[j * 2u + 0u] = kTb2P11ScalarLut[q];
                w[j * 2u + 1u] = kTb2P11ScalarLut[r];
            } else {
                const half2 sp = as_type<half2>(kTb2P11PairH2Bits[c & 127u]);
                w[j * 2u + 0u] = float(sp.x);
                w[j * 2u + 1u] = float(sp.y);
            }
        }
        d = fma(w[0], x0.x, fma(w[1], x0.y, fma(w[2], x0.z, fma(w[3], x0.w, d))));
        d = fma(w[4], x1.x, fma(w[5], x1.y, fma(w[6], x1.z, fma(w[7], x1.w, d))));
    }
    return d;
}

// Helper: load single g32 unscaled dot for P12-11b B2 escape correction.
// MUST NOT call simd_shuffle: B2 escape loops have per-lane bounds (i0/i1 diverge across lanes!),
// so index constant kTb2P12AsymScalarLut directly (0 divergent-shuffle UB).
static inline float tb2_p12_dot_single_g32_esc(
    const device uchar* st_bytes,
    uint r_slot,
    uint g,
    const device uint4* X_bk256)
{
    const device uchar* lv_bytes = st_bytes + kTb2P12LeftoverOff + r_slot * 8u;
    const device uint*  trip_u32 = reinterpret_cast<const device uint*>(st_bytes + kTb2P12TripletOff);
    const device bfloat* xb = reinterpret_cast<const device bfloat*>(X_bk256 + g * 4u);
    float d_u = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint t = 0u; t < 10u; ++t) {
        const uint c = tb2_p12_extract_11b(trip_u32, r_slot, g * 10u + t);
        const bool is_valid = (c < kTb2P12ValidTriplets);
        const uint safe_c = is_valid ? c : 0u;
        const uint sh144 = kTb2Div144MinShift & 31u;
        const uint sh12 = kTb2Div12MinShift & 31u;
        const uint d2 = (safe_c * kTb2Div144MinMult) >> sh144;
        const uint rem = safe_c - d2 * 144u;
        const uint d1 = (rem * kTb2Div12MinMult) >> sh12;
        const uint d0 = rem - d1 * 12u;
        const bool even_t = ((t & 1u) == 0u);
        const uint idx0 = even_t ? d2 : (11u - d2);
        const uint idx1 = even_t ? (11u - d1) : d1;
        const uint idx2 = even_t ? d0 : (11u - d0);
        const float v0 = kTb2P12AsymScalarLut[idx0];
        const float v1 = kTb2P12AsymScalarLut[idx1];
        const float v2 = kTb2P12AsymScalarLut[idx2];
        const float w0 = is_valid ? (even_t ?  v0 : -v0) : 0.0f;
        const float w1 = is_valid ? (even_t ? -v1 :  v1) : 0.0f;
        const float w2 = is_valid ? (even_t ?  v2 : -v2) : 0.0f;
        const uint base_w = t * 3u;
        d_u = fma(w0, float(xb[base_w + 0u]),
              fma(w1, float(xb[base_w + 1u]),
              fma(w2, float(xb[base_w + 2u]), d_u)));
    }
    const uint lv = uint(lv_bytes[g]);
    const uint lv_lo = lv & 0x0Fu;
    const uint lv_hi = (lv >> 4u) & 0x0Fu;
    // Multiply by 16384.0f (2^14) so leftover matches unscaled triplet units for escape delta!
    const float2 flv = float2(as_type<half2>(
        ((lv_lo & 0x8u) << 12) | ((lv_lo & 0x7u) << 9) |
        (((lv_hi & 0x8u) << 12) | ((lv_hi & 0x7u) << 9)) << 16)) * 16384.0f;
    d_u = fma(flv.x, float(xb[30]), fma(flv.y, float(xb[31]), d_u));
    return d_u;
}

// ----------------------------------------------------------------------------
// B=1 W13 & W2 6-SG 160-TG Kernels (P11-7b shuffle/h2lut & P12-11b 60-CL)
// ----------------------------------------------------------------------------
template <int TB2_FMT, bool USE_H2_LUT> // TB2_FMT: 0=P11-7b, 1=P12-11b 60-CL
static inline void exec_b1_w13_tb2(
    constant P3B1DispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3B1W13Tg& tg)
{
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device float* rw    = reinterpret_cast<const device float*>(A.rw_ptr);
    const device uint4* X     = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uchar* W     = reinterpret_cast<const device uchar*>(A.w13_tiles_ptr);
    device bfloat* Hq         = reinterpret_cast<device bfloat*>(A.hq_ptr);

    const uint nt = tgid.x, slot = tgid.y, e = chosen[slot];
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const float lut_p11 = (lane < 11u) ? kTb2P11ScalarLut[lane] : 0.0f;
    const uint  lut_p11_sp = (lane >= 11u && lane < 18u) ? kTb2P11PairH2Bits[121u + (lane - 11u)] : 0u;
    const float lut_p12 = (lane < 12u) ? kTb2P12AsymScalarLut[lane] : 0.0f;

    const size_t st_bytes_sz = (TB2_FMT == 0) ? size_t(kTb2P11SuperTileBytes) : size_t(kTb2P12SuperTileBytes);
    const device uchar* base_e = W + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * st_bytes_sz;
    float ga = 0.0f, ua = 0.0f;

    for (uint sup = sg_id; sup < kP3B2W13SuperKt; sup += 8u) {
        const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
        const device uint* sc_u32 = reinterpret_cast<const device uint*>(st);
        const uint s1_16 = (sc_u32[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint s3_16 = (sc_u32[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const device uint4* X_sup = X + size_t(sup) * 32u;
        if (TB2_FMT == 0) {
            const device uint4* w1p = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(lane) * kTb2P11Bk256Bytes);
            const device uint4* w3p = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(32u + lane) * kTb2P11Bk256Bytes);
            ga += tb2_p11_dot_bk256<USE_H2_LUT>(w1p, s1_16, X_sup, lut_p11, lut_p11_sp, c4_base_w13);
            ua += tb2_p11_dot_bk256<USE_H2_LUT>(w3p, s3_16, X_sup, lut_p11, lut_p11_sp, c4_base_w13);
        } else {
            ga += tb2_p12_dot_bk256_60cl(st, lane, s1_16, X_sup, lut_p12, c4_base_w13);
            ua += tb2_p12_dot_bk256_60cl(st, 32u + lane, s3_16, X_sup, lut_p12, c4_base_w13);
        }
    }

    tg.rg[sg_id][lane] = ga;
    tg.ru[sg_id][lane] = ua;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float gf = tg.rg[0][lane] + tg.rg[1][lane] + tg.rg[2][lane] + tg.rg[3][lane]
                 + tg.rg[4][lane] + tg.rg[5][lane] + tg.rg[6][lane] + tg.rg[7][lane];
        float uf = tg.ru[0][lane] + tg.ru[1][lane] + tg.ru[2][lane] + tg.ru[3][lane]
                 + tg.ru[4][lane] + tg.ru[5][lane] + tg.ru[6][lane] + tg.ru[7][lane];

        if (A.w13_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint sup = kg >> 3u, kgl = kg & 7u;
                    const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
                    const device uint4* X_sup = X + size_t(sup) * 32u;
                    float d_u = 0.0f;
                    if (TB2_FMT == 0) {
                        const device uint4* w1p = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(lane) * kTb2P11Bk256Bytes);
                        d_u = tb2_p11_dot_single_g32_esc<USE_H2_LUT>(w1p, kgl, X_sup);
                    } else {
                        d_u = tb2_p12_dot_single_g32_esc(st, lane, kgl, X_sup);
                    }
                    gf = tb2_apply_b2_delta_unscaled(gf, d_u, sc_true, c4_base_w13);
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint sup = kg >> 3u, kgl = kg & 7u;
                    const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
                    const device uint4* X_sup = X + size_t(sup) * 32u;
                    float d_u = 0.0f;
                    if (TB2_FMT == 0) {
                        const device uint4* w3p = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(32u + lane) * kTb2P11Bk256Bytes);
                        d_u = tb2_p11_dot_single_g32_esc<USE_H2_LUT>(w3p, kgl, X_sup);
                    } else {
                        d_u = tb2_p12_dot_single_g32_esc(st, 32u + lane, kgl, X_sup);
                    }
                    uf = tb2_apply_b2_delta_unscaled(uf, d_u, sc_true, c4_base_w13);
                }
            }
        }

        const float h = exact_swiglu_weighted(gf, uf, rw[slot], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hq[size_t(slot) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
    }
}

template <int TB2_FMT, bool USE_H2_LUT>
static inline void exec_b1_w2_tb2_6sg_160tg(
    constant P3B1DispatchArgs& A,
    uint tgid, uint sg_id, uint lane,
    threadgroup P3B1W2Slot6Tg& tg)
{
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device uint4* Hq    = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uchar* W2    = reinterpret_cast<const device uchar*>(A.w2_tiles_ptr);
    device float* Out_routed  = reinterpret_cast<device float*>(A.out_routed_ptr);
    device bfloat* Out_bf     = reinterpret_cast<device bfloat*>(A.out_ptr);

    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const uint nt32 = tgid;
    const uint nt64 = nt32 >> 1u;
    const uint r64  = ((nt32 & 1u) << 5u) + lane;
    const uint slot = sg_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);

    const float lut_p11 = (lane < 11u) ? kTb2P11ScalarLut[lane] : 0.0f;
    const uint  lut_p11_sp = (lane >= 11u && lane < 18u) ? kTb2P11PairH2Bits[121u + (lane - 11u)] : 0u;
    const float lut_p12 = (lane < 12u) ? kTb2P12AsymScalarLut[lane] : 0.0f;

    const size_t st_bytes_sz = (TB2_FMT == 0) ? size_t(kTb2P11SuperTileBytes) : size_t(kTb2P12SuperTileBytes);
    float acc = 0.0f;

    if (slot < topk) {
        const uint e = chosen[slot];
        const device uint4* hq_s = Hq + size_t(slot) * 288u;
        const device uchar* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * st_bytes_sz;
        for (uint sup = 0u; sup < kP3B2W2SuperKt; ++sup) {
            const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
            const device uint* sc_u32 = reinterpret_cast<const device uint*>(st);
            const uint s_16 = (sc_u32[r64 >> 1u] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
            const device uint4* hq_sup = hq_s + size_t(sup) * 32u;
            if (TB2_FMT == 0) {
                const device uint4* wp = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(r64) * kTb2P11Bk256Bytes);
                acc += tb2_p11_dot_bk256<USE_H2_LUT>(wp, s_16, hq_sup, lut_p11, lut_p11_sp, c4_base_w2);
            } else {
                acc += tb2_p12_dot_bk256_60cl(st, r64, s_16, hq_sup, lut_p12, c4_base_w2);
            }
        }
        if (A.w2_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            const uint nt_id = e * kC4W2_64Nt + nt64;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const uint rg = e * kDim + nt64 * 64u + r64;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint sup = kg >> 3u, kgl = kg & 7u;
                    const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
                    const device uint4* hq_sup = hq_s + size_t(sup) * 32u;
                    float d_u = 0.0f;
                    if (TB2_FMT == 0) {
                        const device uint4* wp = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(r64) * kTb2P11Bk256Bytes);
                        d_u = tb2_p11_dot_single_g32_esc<USE_H2_LUT>(wp, kgl, hq_sup);
                    } else {
                        d_u = tb2_p12_dot_single_g32_esc(st, r64, kgl, hq_sup);
                    }
                    acc = tb2_apply_b2_delta_unscaled(acc, d_u, sc_true, c4_base_w2);
                }
            }
        }
        tg.ry_slot[slot][lane] = float(bfloat(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float sum = 0.0f;
        for (uint s = 0u; s < topk; ++s) sum += tg.ry_slot[s][lane];
        const uint d_idx = nt32 * 32u + lane;
        if (A.has_shared == 3u) {
            const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
            Out_bf[d_idx] = bfloat(sum + float(ShW2Bf[d_idx]));
        } else if (A.has_shared == 2u) {
            const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
            const float sh = float(bfloat(ShW2Part[d_idx] + ShW2Part[kDim + d_idx]));
            Out_bf[d_idx] = bfloat(sum + sh);
        } else if (A.has_shared != 0u) {
            Out_routed[d_idx] = sum;
        } else {
            Out_bf[d_idx] = bfloat(sum);
        }
    }
}

kernel void p3_b1_w13_tb2_p11_shuffle(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13_tb2<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_tb2_p11_h2lut(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13_tb2<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w13_tb2_p12_60cl(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W13Tg tg;
    exec_b1_w13_tb2<1, false>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_tb2_p11_shuffle_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_tb2_6sg_160tg<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_tb2_p11_h2lut_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_tb2_6sg_160tg<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_tb2_p12_60cl_6sg_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2Slot6Tg tg;
    exec_b1_w2_tb2_6sg_160tg<1, false>(A, tgid, sg, lane, tg);
}

// ----------------------------------------------------------------------------
// Direct M<=16 MR4 Kernels for TB2 P11-7b & P12-11b 60-CL
// ----------------------------------------------------------------------------
template <int TB2_FMT, bool USE_H2_LUT>
static inline void exec_w13_mr4_tb2(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W13Mr4Tg& tg)
{
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr);
    const TileDesc td = tiles[tgid.y];
    const uint e = td.expert_id, r0 = td.row_start, rows = td.rows, nt = tgid.x;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint half_id = sg_id >> 2u; // 0=W1, 1=W3
    const uint ks = sg_id & 3u;

    const device uint4* X_dev = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint* tok_s  = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
    const device float* rws   = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    const device uchar* W13   = reinterpret_cast<const device uchar*>(A.w13_tiles_ptr);
    device bfloat* Hq         = reinterpret_cast<device bfloat*>(A.hq_ptr);

    const float lut_p11 = (lane < 11u) ? kTb2P11ScalarLut[lane] : 0.0f;
    const uint  lut_p11_sp = (lane >= 11u && lane < 18u) ? kTb2P11PairH2Bits[121u + (lane - 11u)] : 0u;
    const float lut_p12 = (lane < 12u) ? kTb2P12AsymScalarLut[lane] : 0.0f;

    const size_t st_bytes_sz = (TB2_FMT == 0) ? size_t(kTb2P11SuperTileBytes) : size_t(kTb2P12SuperTileBytes);
    const device uchar* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * st_bytes_sz;
    const uint r_slot = half_id * 32u + lane;
    const uint sc_off = half_id * 16u;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint sup = ks; sup < kP3B2W13SuperKt; sup += 4u) {
        const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
        const device uint* sc_u32 = reinterpret_cast<const device uint*>(st);
        const uint s_16 = (sc_u32[sc_off + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        for (uint r = 0u; r < rows && r < 4u; ++r) {
            const device uint4* xr = X_dev + size_t(tok_s[r0 + r]) * 640u + size_t(sup) * 32u;
            if (TB2_FMT == 0) {
                const device uint4* wp = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(r_slot) * kTb2P11Bk256Bytes);
                acc[r] += tb2_p11_dot_bk256<USE_H2_LUT>(wp, s_16, xr, lut_p11, lut_p11_sp, c4_base_w13);
            } else {
                acc[r] += tb2_p12_dot_bk256_60cl(st, r_slot, s_16, xr, lut_p12, c4_base_w13);
            }
        }
    }

    for (uint r = 0u; r < 4u; ++r) tg.ry[half_id][ks][r][lane] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < rows) {
        const uint r = sg_id;
        float gf = tg.ry[0][0][r][lane] + tg.ry[0][1][r][lane] + tg.ry[0][2][r][lane] + tg.ry[0][3][r][lane];
        float uf = tg.ry[1][0][r][lane] + tg.ry[1][1][r][lane] + tg.ry[1][2][r][lane] + tg.ry[1][3][r][lane];
        if (A.w13_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* xr = X_dev + size_t(tok_s[r0 + r]) * 640u;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint sup = kg >> 3u, kgl = kg & 7u;
                    const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
                    float d_u = (TB2_FMT == 0)
                        ? tb2_p11_dot_single_g32_esc<USE_H2_LUT>(reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(lane) * kTb2P11Bk256Bytes), kgl, xr + size_t(sup) * 32u)
                        : tb2_p12_dot_single_g32_esc(st, lane, kgl, xr + size_t(sup) * 32u);
                    gf = tb2_apply_b2_delta_unscaled(gf, d_u, sc_true, c4_base_w13);
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint sup = kg >> 3u, kgl = kg & 7u;
                    const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
                    float d_u = (TB2_FMT == 0)
                        ? tb2_p11_dot_single_g32_esc<USE_H2_LUT>(reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(32u + lane) * kTb2P11Bk256Bytes), kgl, xr + size_t(sup) * 32u)
                        : tb2_p12_dot_single_g32_esc(st, 32u + lane, kgl, xr + size_t(sup) * 32u);
                    uf = tb2_apply_b2_delta_unscaled(uf, d_u, sc_true, c4_base_w13);
                }
            }
        }
        const float h = exact_swiglu_weighted(gf, uf, rws[r0 + r], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
    }
}

struct P3W2Mr4Tb2Tg {
    float ry[6][4][32];
};

template <int TB2_FMT, bool USE_H2_LUT>
static inline void exec_w2_mr4_tb2(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W2Mr4Tb2Tg& tg)
{
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr);
    const TileDesc td = tiles[tgid.y];
    const uint e = td.expert_id, r0 = td.row_start, rows = td.rows, nt64 = tgid.x;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint half_id = sg_id / 3u;
    const uint ks = sg_id % 3u;
    const uint r64 = half_id * 32u + lane;

    const device uint4* Hq   = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uchar* W2   = reinterpret_cast<const device uchar*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted  = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    const float lut_p11 = (lane < 11u) ? kTb2P11ScalarLut[lane] : 0.0f;
    const uint  lut_p11_sp = (lane >= 11u && lane < 18u) ? kTb2P11PairH2Bits[121u + (lane - 11u)] : 0u;
    const float lut_p12 = (lane < 12u) ? kTb2P12AsymScalarLut[lane] : 0.0f;

    const size_t st_bytes_sz = (TB2_FMT == 0) ? size_t(kTb2P11SuperTileBytes) : size_t(kTb2P12SuperTileBytes);
    const device uchar* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * st_bytes_sz;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint sup = ks; sup < kP3B2W2SuperKt; sup += 3u) {
        const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
        const device uint* sc_u32 = reinterpret_cast<const device uint*>(st);
        const uint s_16 = (sc_u32[r64 >> 1u] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
        for (uint r = 0u; r < rows && r < 4u; ++r) {
            const device uint4* hq_r = Hq + size_t(r0 + r) * 288u + size_t(sup) * 32u;
            if (TB2_FMT == 0) {
                const device uint4* wp = reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(r64) * kTb2P11Bk256Bytes);
                acc[r] += tb2_p11_dot_bk256<USE_H2_LUT>(wp, s_16, hq_r, lut_p11, lut_p11_sp, c4_base_w2);
            } else {
                acc[r] += tb2_p12_dot_bk256_60cl(st, r64, s_16, hq_r, lut_p12, c4_base_w2);
            }
        }
    }

    for (uint r = 0u; r < 4u; ++r) tg.ry[sg_id][r][lane] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ks == 0u) {
        for (uint r = 0u; r < rows && r < 4u; ++r) {
            float yf = tg.ry[half_id * 3u + 0u][r][lane] + tg.ry[half_id * 3u + 1u][r][lane] + tg.ry[half_id * 3u + 2u][r][lane];
            if (A.w2_b2_csr_ptr != 0ull) {
                const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
                const uint nt_id = e * kC4W2_64Nt + nt64;
                uint csr_magic = 0u;
                if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                    const device uint4* hq_r = Hq + size_t(r0 + r) * 288u;
                    const uint rg = e * kDim + nt64 * 64u + r64;
                    uint i0 = 0u, i1 = 0u;
                    const device ushort* row_val = nullptr;
                    b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                    for (uint i = i0; i < i1; ++i) {
                        const ushort ev = row_val[i];
                        const uint kg = ev & 0xFFu;
                        const uchar sc_true = uchar(ev >> 8u);
                        const uint sup = kg >> 3u, kgl = kg & 7u;
                        const device uchar* st = base_e + size_t(sup) * st_bytes_sz;
                        float d_u = (TB2_FMT == 0)
                            ? tb2_p11_dot_single_g32_esc<USE_H2_LUT>(reinterpret_cast<const device uint4*>(st + kTb2P11ScaleBytes + size_t(r64) * kTb2P11Bk256Bytes), kgl, hq_r + size_t(sup) * 32u)
                            : tb2_p12_dot_single_g32_esc(st, r64, kgl, hq_r + size_t(sup) * 32u);
                        yf = tb2_apply_b2_delta_unscaled(yf, d_u, sc_true, c4_base_w2);
                    }
                }
            }
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + r64] = bfloat(yf);
        }
    }
}

kernel void p3_w13_mr4_tb2_p11_shuffle(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4_tb2<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_tb2_p11_h2lut(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4_tb2<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w13_mr4_tb2_p12_60cl(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W13Mr4Tg tg;
    exec_w13_mr4_tb2<1, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_tb2_p11_shuffle(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4Tb2Tg tg;
    exec_w2_mr4_tb2<0, false>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_tb2_p11_h2lut(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4Tb2Tg tg;
    exec_w2_mr4_tb2<0, true>(A, tgid, sg, lane, tg);
}

kernel void p3_w2_mr4_tb2_p12_60cl(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3W2Mr4Tb2Tg tg;
    exec_w2_mr4_tb2<1, false>(A, tgid, sg, lane, tg);
}



// ============================================================================
// RESTORED UP1 SECTIONS (UP1-P06, UP1-P07, UP1-P08, UP1-P10, UP1-P12)
// ============================================================================


// Lossless FP4 E2M1 x8 -> int8_t x8 = (2 * E2M1) << s_bits in [-96, +96] (s_bits in [0..3]).
// Constant-space LUT (ZERO thread-stack allocation -> 0 B AGX3 stack spill!).
constant int8_t kP3E2m1x2I8Lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

static inline int8_t p3_e2m1_x2_i8(uint nib) {
    return kP3E2m1x2I8Lut[nib & 0xFu];
}

static inline void decode_fp4_x8_to_i8(uint p, uint s_bits, threadgroup int8_t* dst) {
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        dst[i] = int8_t(p3_e2m1_x2_i8((p >> (i * 4u)) & 0xFu) << (s_bits & 3u));
    }
}

// ============================================================================
// 1b. UP1-P10 ZERO-ABI-BUMP SoA MXFP8 HELPERS (fp8[M,K] + ue8m0[M,K/32])
//     - NEVER AoS 33 B! Always 32/256/4096 B-aligned fp8 plane + separate ue8m0 plane.
//     - Real uint4 (16 B) coalesced stores for fp8; FTZ-immune encoder (qNaN->0x7F, -0.0->0x00).
// ============================================================================

static inline uchar v41_act_scale_u8(float amax) {
    return uchar(v41_act_scale_exp(amax) + 127);
}

static inline void p3_decode_fp8_x16_to_bfloat_u4(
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

static inline float dot_fp4_group32_soa_raw(
    uint4 wv, const device uint4* h_fp8_u4, uchar h_sc_u8, uint kg)
{
    const device uint4* gp = h_fp8_u4 + size_t(kg) * 2u;
    uint4 x0, x1, x2, x3;
    p3_decode_fp8_x16_to_bfloat_u4(gp[0], h_sc_u8, x0, x1);
    p3_decode_fp8_x16_to_bfloat_u4(gp[1], h_sc_u8, x2, x3);
    return dot_fp4_group32_raw(wv, x0, x1, x2, x3);
}

// Write 32 FP32 values (1 lane per col in an SG) as SoA MXFP8 with coalesced uint4 (16 B) stores!
static inline void p3_sg_write_hq_soa_row32(
    float h_val, uchar sc_u8,
    device uchar* hq_fp8, device uchar* hq_sc,
    uint r_glob, uint nt, uint lane)
{
    const uchar q = v41_f32_to_fp8_e4m3fn_canon_zero(h_val, sc_u8);
    // Pack 4 consecutive lanes into 1 uint32 via simd_shuffle_down, then 4 words -> 1 uint4 store!
    const uint q0 = uint(q);
    const uint q1 = simd_shuffle_down(q0, 1u);
    const uint q2 = simd_shuffle_down(q0, 2u);
    const uint q3 = simd_shuffle_down(q0, 3u);
    const uint word = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    const uint w0 = word;
    const uint w1 = simd_shuffle_down(word, 4u);
    const uint w2 = simd_shuffle_down(word, 8u);
    const uint w3 = simd_shuffle_down(word, 12u);
    if (lane == 0u || lane == 16u) {
        device uint4* dst_u4 = reinterpret_cast<device uint4*>(hq_fp8 + size_t(r_glob) * kMoeInter + size_t(nt) * 32u + lane);
        dst_u4[0] = uint4(w0, w1, w2, w3);
    }
    if (lane == 0u) {
        hq_sc[size_t(r_glob) * (kMoeInter / 32u) + nt] = sc_u8;
    }
}


template <int BM, int BUCKET_ID, int MODE, bool FAST_SC = true>
static inline void exec_w13_nax_direct_x(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool,
    threadgroup uint* tg_tok_ids)
{
    static_assert(BM == 16 || BM == 32, "UP1-P06: Direct-X W13 strictly restricted to BM<=32 (<=16 KiB safe)");
    constexpr int BN = 64, BK = 32, NSG = 4;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    constexpr uint kWElems = uint(BN * BK); // 2048 bf16 = 4,096 B
    constexpr uint kXElems = uint(BM * BK); // 512 bf16 (1,024 B) for BM=16, 1024 bf16 (2,048 B) for BM=32
    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + kWElems;
    threadgroup bfloat* Xs0 = Ws1 + kWElems;
    threadgroup bfloat* Xs1 = Xs0 + kXElems;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);

    const device uint4* X_u4 = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint* tok_s = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
    const device uint* W13   = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws  = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq        = reinterpret_cast<device bfloat*>(A.hq_ptr);

    if (tid < uint(BM)) {
        tg_tok_ids[tid] = (tid < rows) ? tok_s[r0 + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tA0 = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(Xs0, extents<int, BK, BM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(Xs1, extents<int, BK, BM>());
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto cT  = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr bool kFast = (MODE == 1) || FAST_SC;
    constexpr uint kSteps = kDim / uint(BK); // 160

    auto load_w = [&](uint step, threadgroup bfloat* Wdst) {
        const uint kt = step >> 2, g = step & 3u;
        const uint r_loc = tid >> 1, q_hlf = tid & 1u, is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
        uint sc_u8;
        uint2 w2;
        if (MODE == 0) {
            const device uint* tp = W13 + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kC4TileU32s;
            const uint sc_nib = (tp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            sc_u8 = c4_base_w13 + ((sc_nib >> (4u * g)) & 0xFu);
            w2    = reinterpret_cast<const device uint2*>(tp + (is_w3 ? 544u : 32u))[(g * 32u + r32) * 2u + q_hlf];
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            sc_u8 = c4_base_w13 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
            w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(is_w3 * 128u + g * 32u + r32) * 2u + q_hlf];
        }
        threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 32u + q_hlf * 16u);
        bfloat4 a, b;
        if (kFast) {
            v41_swar_fp4_x8_to_bfloat4(w2.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
            v41_swar_fp4_x8_to_bfloat4(w2.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
        } else {
            decode_fp4_x8_vec_safe<false>(w2.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
            decode_fp4_x8_vec_safe<false>(w2.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
        }
    };

    auto load_x = [&](uint step, threadgroup bfloat* Xdst) {
        threadgroup uint4* xd4 = reinterpret_cast<threadgroup uint4*>(Xdst);
        const uint k_u4 = step * 4u; // 32 bf16 = 4 uint4
        const uint total_u4 = uint(BM) * 4u;
        for (uint idx = tid; idx < total_u4; idx += 128u) {
            const uint m_loc = idx >> 2;
            const uint c_u4  = idx & 3u;
            xd4[idx] = (m_loc < rows)
                ? X_u4[size_t(tg_tok_ids[m_loc]) * 640u + k_u4 + c_u4]
                : uint4(0u);
        }
    };

    load_w(0u, Ws0);
    load_x(0u, Xs0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w(s + 1u, (buf == 0) ? Ws1 : Ws0);
            load_x(s + 1u, (buf == 0) ? Xs1 : Xs0);
        }
        if (buf == 0) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (MODE == 1 && A.w13_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
        const uint nt_id = e * kC4W13Nt + nt;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            const device uint* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
            const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
            const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = X_u4 + size_t(tg_tok_ids[r]) * 640u + kg * 4u;
                    tg_pool[r * 64u + lane] = apply_b2_delta(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, c4_base_w13);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = X_u4 + size_t(tg_tok_ids[r]) * 640u + kg * 4u;
                    tg_pool[r * 64u + 32u + lane] = apply_b2_delta(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, c4_base_w13);
                }
            }
        }
    }

    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        const float h = exact_swiglu_weighted(tg_pool[r * 64u + lane], tg_pool[r * 64u + 32u + lane], rws[r0 + r], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
    }
}

#define P3_DEF_W13_NAX_DX(BM, BID) \
kernel void p3_w13_nax_c4_##BM##_dx(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2560 : 3072]; threadgroup uint tg_tok_ids[BM]; \
  exec_w13_nax_direct_x<BM, BID, 0, true>(A, tgid, tid, sg, lane, tg_pool, tg_tok_ids); } \
kernel void p3_w13_nax_c4_ext_##BM##_dx(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2560 : 3072]; threadgroup uint tg_tok_ids[BM]; \
  exec_w13_nax_direct_x<BM, BID, 0, false>(A, tgid, tid, sg, lane, tg_pool, tg_tok_ids); } \
kernel void p3_w13_nax_b2_##BM##_dx(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 2560 : 3072]; threadgroup uint tg_tok_ids[BM]; \
  exec_w13_nax_direct_x<BM, BID, 1, true>(A, tgid, tid, sg, lane, tg_pool, tg_tok_ids); }

P3_DEF_W13_NAX_DX(16, 1)
P3_DEF_W13_NAX_DX(32, 2)
// UP1-P07 HyTiS 2-LEVEL W13 NAX BULK & UNIFIED RESIDUAL TAIL (BIT-EXACT, 0.000 NATS)
//   Level 1 (bulk): exact multiples of 160 TGs per bucket b in {1..4} (0.00% wave tail!).
//   Level 2 (residual): packs ALL leftover tiles across b in {1..4} into unified <=160-TG wave(s).
//   Every tile (nt, y) executes identically once with SK=1 inside the same 16,384 B tg_pool!
// ============================================================================
#define P3_DEF_W13_HYTIS_BULK(BM, BID, NSG) \
kernel void p3_w13_hytis_bulk_c4_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; \
    const uint lin = tgid.y * kP3HytisWaveTgs + tgid.x; \
    exec_w13_nax<BM, BID, 0, NSG, true, false>(A, uint2(lin % kC4W13Nt, lin / kC4W13Nt), tid, sg, lane, tg_pool); \
} \
kernel void p3_w13_hytis_bulk_c4_ext_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; \
    const uint lin = tgid.y * kP3HytisWaveTgs + tgid.x; \
    exec_w13_nax<BM, BID, 0, NSG, false, false>(A, uint2(lin % kC4W13Nt, lin / kC4W13Nt), tid, sg, lane, tg_pool); \
} \
kernel void p3_w13_hytis_bulk_b2_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup float tg_pool[(BM == 16) ? 2048 : 4096]; \
    const uint lin = tgid.y * kP3HytisWaveTgs + tgid.x; \
    exec_w13_nax<BM, BID, 1, NSG, true, false>(A, uint2(lin % kC4W13Nt, lin / kC4W13Nt), tid, sg, lane, tg_pool); \
}

P3_DEF_W13_HYTIS_BULK(16, 1, 4)
P3_DEF_W13_HYTIS_BULK(32, 2, 4)
P3_DEF_W13_HYTIS_BULK(48, 3, 4)
P3_DEF_W13_HYTIS_BULK(64, 4, 4)

template <int MODE, bool FAST_SC>
static inline void exec_w13_hytis_residual(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg, uint lane,
    threadgroup float* tg_pool)
{
    const uint res_id = tgid.y * kP3HytisWaveTgs + tgid.x;
    const device uint* ind = reinterpret_cast<const device uint*>(A.indirect_args_ptr);
    uint acc = 0u;
    for (uint b = 1u; b <= 4u; ++b) {
        const uint nt_b = ind[b * 3u + 1u];
        const uint tot = kC4W13Nt * nt_b;
        const uint bulk = (tot / kP3HytisWaveTgs) * kP3HytisWaveTgs;
        const uint rem = tot - bulk;
        if (res_id < acc + rem) {
            const uint lin = bulk + (res_id - acc);
            const uint2 mapped = uint2(lin % kC4W13Nt, lin / kC4W13Nt);
            if (b == 1u)      exec_w13_nax<16, 1, MODE, 4, FAST_SC, false>(A, mapped, tid, sg, lane, tg_pool);
            else if (b == 2u) exec_w13_nax<32, 2, MODE, 4, FAST_SC, false>(A, mapped, tid, sg, lane, tg_pool);
            else if (b == 3u) exec_w13_nax<48, 3, MODE, 4, FAST_SC, false>(A, mapped, tid, sg, lane, tg_pool);
            else              exec_w13_nax<64, 4, MODE, 4, FAST_SC, false>(A, mapped, tid, sg, lane, tg_pool);
            return;
        }
        acc += rem;
    }
}

kernel void p3_w13_hytis_res_c4(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ threadgroup float tg_pool[4096]; exec_w13_hytis_residual<0, true>(A, tgid, tid, sg, lane, tg_pool); }

kernel void p3_w13_hytis_res_c4_ext(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ threadgroup float tg_pool[4096]; exec_w13_hytis_residual<0, false>(A, tgid, tid, sg, lane, tg_pool); }

kernel void p3_w13_hytis_res_b2(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ threadgroup float tg_pool[4096]; exec_w13_hytis_residual<1, true>(A, tgid, tid, sg, lane, tg_pool); }

// ============================================================================
// UP1-P08 Track B: B2->int8_t TGMem NAX kernels
// ============================================================================
template <int BM, int BUCKET_ID, int NSG>
static inline void exec_w13_nax_b2_i8(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = (BM == 16) ? 32 : 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    constexpr uint kBufElems = uint(BN * BK); // 2 KB (BM=16) / 4 KB (BM>=32) -> 2x smaller than bfloat!
    threadgroup int8_t* Ws0 = reinterpret_cast<threadgroup int8_t*>(tg_pool);
    threadgroup int8_t* Ws1 = Ws0 + kBufElems;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint base_raw = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint b2_base = (base_raw >= kP3B2MinExpBase && base_raw <= kP3B2MaxExpBase) ? base_raw : v41_p3_unpack_b2_base_w1(A.c4_exp_base);
    const float base_scale = as_type<float>((b2_base - 1u) << 23); // 2^(b2_base - 128)

    device bfloat* X_sorted  = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13   = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws  = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq        = reinterpret_cast<device bfloat*>(A.hq_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kDim / uint(BK);
    auto load_w_i8 = [&](uint step, threadgroup int8_t* Wdst) {
        if (BK == 32) {
            const uint kt = step >> 2, g = step & 3u;
            const uint r_loc = tid >> 1, q_hlf = tid & 1u, is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            const uint s_bits = (s16 >> (sub * 8u + g * 2u)) & 3u;
            const uint2 w2 = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(is_w3 * 128u + g * 32u + r32) * 2u + q_hlf];
            threadgroup int8_t* dst = Wdst + r_loc * 32u + q_hlf * 16u;
            decode_fp4_x8_to_i8(w2.x, s_bits, dst + 0);
            decode_fp4_x8_to_i8(w2.y, s_bits, dst + 8);
        } else {
            const uint kt = step >> 1;
            const uint r_loc = tid >> 1, w_hlf = tid & 1u, is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
            const uint g = (step & 1u) * 2u + w_hlf;
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            const uint s_bits = (s16 >> (sub * 8u + g * 2u)) & 3u;
            const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
            threadgroup int8_t* dst = Wdst + r_loc * 64u + w_hlf * 32u;
            decode_fp4_x8_to_i8(wv.x, s_bits, dst + 0);
            decode_fp4_x8_to_i8(wv.y, s_bits, dst + 8);
            decode_fp4_x8_to_i8(wv.z, s_bits, dst + 16);
            decode_fp4_x8_to_i8(wv.w, s_bits, dst + 24);
        }
    };

    load_w_i8(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w_i8(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        tg_pool[r * 64u + lane]       *= base_scale;
        tg_pool[r * 64u + 32u + lane] *= base_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (A.w13_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
        const uint nt_id = e * kC4W13Nt + nt;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            const device uint4* Xu4   = reinterpret_cast<const device uint4*>(A.x_sorted_ptr);
            const device uint* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
            const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
            const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    tg_pool[r * 64u + lane] = apply_b2_delta_base(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    tg_pool[r * 64u + 32u + lane] = apply_b2_delta_base(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base);
                }
            }
        }
    }

    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        const float h = exact_swiglu_weighted(tg_pool[r * 64u + lane], tg_pool[r * 64u + 32u + lane], rws[r0 + r], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
    }
}

template <int BM, int BUCKET_ID, int NSG>
static inline void exec_w2_nax_b2_i8(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = (BM == 16) ? 32 : 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    constexpr uint kBufElems = uint(BN * BK);
    threadgroup int8_t* Ws0 = reinterpret_cast<threadgroup int8_t*>(tg_pool);
    threadgroup int8_t* Ws1 = Ws0 + kBufElems;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint base_raw = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint b2_base = (base_raw >= kP3B2MinExpBase && base_raw <= kP3B2MaxExpBase) ? base_raw : v41_p3_unpack_b2_base_w2(A.c4_exp_base);
    const float base_scale = as_type<float>((b2_base - 1u) << 23); // L0..L35: 119u; L39 W2: 120u!

    device bfloat* Hq        = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2    = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted  = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kMoeInter / uint(BK);
    auto load_w2_i8 = [&](uint step, threadgroup int8_t* Wdst) {
        if (BK == 32) {
            const uint kt = step >> 2, g = step & 3u;
            const uint r_loc = tid >> 1, q_hlf = tid & 1u;
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
            const uint s_bits = (s16 >> (sub * 8u + g * 2u)) & 3u;
            const uint2 w2 = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(g * 64u + r_loc) * 2u + q_hlf];
            threadgroup int8_t* dst = Wdst + r_loc * 32u + q_hlf * 16u;
            decode_fp4_x8_to_i8(w2.x, s_bits, dst + 0);
            decode_fp4_x8_to_i8(w2.y, s_bits, dst + 8);
        } else {
            const uint kt = step >> 1;
            const uint r_loc = tid >> 1, w_hlf = tid & 1u;
            const uint g = (step & 1u) * 2u + w_hlf;
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
            const uint s_bits = (s16 >> (sub * 8u + g * 2u)) & 3u;
            const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
            threadgroup int8_t* dst = Wdst + r_loc * 64u + w_hlf * 32u;
            decode_fp4_x8_to_i8(wv.x, s_bits, dst + 0);
            decode_fp4_x8_to_i8(wv.y, s_bits, dst + 8);
            decode_fp4_x8_to_i8(wv.z, s_bits, dst + 16);
            decode_fp4_x8_to_i8(wv.w, s_bits, dst + 24);
        }
    };

    load_w2_i8(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) load_w2_i8(s + 1u, (buf == 0) ? Ws1 : Ws0);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        tg_pool[r * 64u + lane]       *= base_scale;
        tg_pool[r * 64u + 32u + lane] *= base_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (A.w2_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
        const uint nt_id = e * kC4W2_64Nt + nt64;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            const device uint4* Hqu4  = reinterpret_cast<const device uint4*>(A.hq_ptr);
            const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
            const uint r_lo = e * kDim + nt64 * 64u + lane;
            const uint r_hi = e * kDim + nt64 * 64u + 32u + lane;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, r_lo, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                    tg_pool[r * 64u + lane] = apply_b2_delta_base(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, r_hi, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                    tg_pool[r * 64u + 32u + lane] = apply_b2_delta_base(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base);
                }
            }
        }
    }

    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = bfloat(tg_pool[r * 64u + lane]);
        Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = bfloat(tg_pool[r * 64u + 32u + lane]);
    }
}

#define P3_DEF_B2_I8_NAX(BM, BID, NSG) \
kernel void p3_w13_nax_b2_i8_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 1024 : ((BM == 32) ? 2048 : ((BM == 48) ? 3072 : 4096))]; \
  exec_w13_nax_b2_i8<BM, BID, NSG>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_i8_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[(BM == 16) ? 1024 : ((BM == 32) ? 2048 : ((BM == 48) ? 3072 : 4096))]; \
  exec_w2_nax_b2_i8<BM, BID, NSG>(A, tgid, tid, sg, lane, tg_pool); }

P3_DEF_B2_I8_NAX(16, 1, 4)
P3_DEF_B2_I8_NAX(32, 2, 4)
P3_DEF_B2_I8_NAX(48, 3, 4)
P3_DEF_B2_I8_NAX(64, 4, 4)


// ============================================================================
// 6. UP1-P10 D4-3: REGISTER-RESIDENT 4 SGs x 2x[16,32] execution_simdgroup
//    W13 EPILOGUE (BM=64 ONLY, DECOUPLED FROM D4-2c!)
//    - Restores ALL 3 bfloat() casts, limit > 0, metal::precise::exp,
//      B2 CSR sparse escape cold-path fallback, dynamic tA.slice, and
//      exact simd_shuffle_xor(1/8) 32-col per-row amax reduction!
//    - ZERO 16 KiB FP32 tg_pool dump on the hot path (reuses dead ws_pool
//      strictly for 2,112 B FP8/BF16 coalesced uint4 staging!).
//    - OUT_SOA == false: writes BF16 act_quant to Hq (decoupled from D4-2c!).
//    - OUT_SOA == true:  writes coalesced uint4 FP8 + ue8m0 SoA planes!
// ============================================================================

template <bool OUT_SOA>
static inline void d43_w13_reg_swiglu_epilogue(
    thread float (&c_g)[16],
    thread float (&c_u)[16],
    float rw0, float rw1, float swiglu_limit,
    uint sg_id, uint lane,
    threadgroup uchar* ws_stage_data,  // OUT_SOA: 4*16*32 = 2,048 B FP8; !OUT_SOA: 4*16*64 = 4,096 B BF16
    threadgroup uchar* ws_stage_sc,    // 4*16 = 64 B ue8m0 scales
    device uchar* out_base,            // Hq base (BF16 or SoA fp8 plane)
    device uchar* out_sc,              // SoA ue8m0 plane (unused when !OUT_SOA)
    uint r0, uint rows, uint nt)
{
    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);
    const float rws[2] = {rw0, rw1};

    for (short i = 0; i < 2; ++i) {
        const uint r_loc = sg_id * 16u + uint(fm) + uint(i) * 8u;
        float h[2][4];
        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (short tn = 0; tn < 2; ++tn) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                // Restore ALL 3 bfloat() casts + if (limit > 0.0f) + metal::precise::exp!
                float g = float(bfloat(c_g[e]));
                float u = float(bfloat(c_u[e]));
                if (swiglu_limit > 0.0f) {
                    g = min(g, swiglu_limit);
                    u = clamp(u, -swiglu_limit, swiglu_limit);
                }
                const float sw = (g / (1.0f + metal::precise::exp(-g))) * u;
                const float v  = float(bfloat(sw * rws[i]));
                h[tn][j] = v;
                amax = max(amax, abs(v));
            }
        }
        // EXACT 32-column per-row max in 2 SIMD shuffle instructions (0 TGMem, 0 barriers!)
        amax = max(amax, simd_shuffle_xor(amax, ushort(1)));
        amax = max(amax, simd_shuffle_xor(amax, ushort(8)));
        amax = max(amax, 1e-4f);
        const float sc_f  = v41_act_scale_f32(amax);
        const uchar sc_u8 = v41_act_scale_u8(amax);

        if (OUT_SOA) {
            threadgroup uchar* srow = ws_stage_data + r_loc * 32u + uint(fn);
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    srow[tn * 16 + j] = v41_f32_to_fp8_e4m3fn_canon_zero(h[tn][j], sc_u8);
                }
            }
            if ((lane & 9u) == 0u) ws_stage_sc[r_loc] = sc_u8;
        } else {
            threadgroup bfloat* brow = reinterpret_cast<threadgroup bfloat*>(ws_stage_data) + r_loc * 32u + uint(fn);
            #pragma clang loop unroll(full)
            for (short tn = 0; tn < 2; ++tn) {
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    brow[tn * 16 + j] = act_quant_bf16(h[tn][j], sc_f);
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (OUT_SOA) {
        // Real coalesced uint4 (16 B) stores: 2 lanes per row x 16 rows = 512 B/wave!
        const uint row_in_sg = lane >> 1;
        const uint half_b    = (lane & 1u) * 16u;
        const uint r_loc     = sg_id * 16u + row_in_sg;
        if (r_loc < rows) {
            const uint r_glob = r0 + r_loc;
            const threadgroup uint4* src_u4 = reinterpret_cast<const threadgroup uint4*>(ws_stage_data + r_loc * 32u + half_b);
            device uint4* dst_u4 = reinterpret_cast<device uint4*>(out_base + size_t(r_glob) * kMoeInter + size_t(nt) * 32u + half_b);
            dst_u4[0] = src_u4[0];
            if ((lane & 1u) == 0u) {
                out_sc[size_t(r_glob) * (kMoeInter / 32u) + nt] = ws_stage_sc[r_loc];
            }
        }
    } else {
        device bfloat* Hq_bf = reinterpret_cast<device bfloat*>(out_base);
        const threadgroup bfloat* brow = reinterpret_cast<const threadgroup bfloat*>(ws_stage_data);
        for (uint r = 0u; r < 16u; ++r) {
            const uint r_loc = sg_id * 16u + r;
            if (r_loc < rows) {
                const uint r_glob = r0 + r_loc;
                Hq_bf[size_t(r_glob) * kMoeInter + size_t(nt) * 32u + lane] = brow[r_loc * 32u + lane];
            }
        }
    }
}

template <int MODE, bool FAST_SC, bool OUT_SOA>
static inline void exec_w13_nax_d43_bm64(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup bfloat* ws_pool) // exact 8,192 bfloat = 16,384 B
{
    constexpr int BM = 64, SG_M = 16, BN_H = 32, BK = 64;
    constexpr auto desc = matmul2d_descriptor(
        SG_M, BN_H, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    threadgroup bfloat* Ws0_g = ws_pool;
    threadgroup bfloat* Ws0_u = ws_pool + 2048;
    threadgroup bfloat* Ws1_g = ws_pool + 4096;
    threadgroup bfloat* Ws1_u = ws_pool + 6144;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + 4u * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    if (rows == 0u) return;
    const bool full_m = (rows >= uint(BM)) && (r0 + uint(BM) <= A.M_slots_padded);
    const uint sg_row0 = r0 + sg_id * uint(SG_M);
    const bool sg_full_m = (sg_row0 + uint(SG_M) <= A.M_slots_padded) && full_m;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);

    device bfloat* X_sorted = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13  = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws = reinterpret_cast<const device float*>(A.rw_sorted_ptr);

    auto tA    = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0_g = tensor<threadgroup bfloat, extents<int, BK, BN_H>, tensor_inline>(Ws0_g, extents<int, BK, BN_H>());
    auto tB0_u = tensor<threadgroup bfloat, extents<int, BK, BN_H>, tensor_inline>(Ws0_u, extents<int, BK, BN_H>());
    auto tB1_g = tensor<threadgroup bfloat, extents<int, BK, BN_H>, tensor_inline>(Ws1_g, extents<int, BK, BN_H>());
    auto tB1_u = tensor<threadgroup bfloat, extents<int, BK, BN_H>, tensor_inline>(Ws1_u, extents<int, BK, BN_H>());

    auto sA0 = tA.slice<BK, SG_M>(0, int(min(sg_row0, A.M_slots_padded - uint(SG_M))));
    auto c_g = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0_g), float>();
    auto c_u = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0_u), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_g.get_capacity(); ++i) { c_g[i] = 0.0f; c_u[i] = 0.0f; }

    constexpr bool kFast = (MODE == 1) || FAST_SC;
    constexpr uint kSteps = kDim / uint(BK); // 80

    auto load_w = [&](uint step, threadgroup bfloat* dst_g, threadgroup bfloat* dst_u) {
        const uint kt = step >> 1;
        const uint r_loc = tid >> 1, w_hlf = tid & 1u, is_w3 = (r_loc >= 32u) ? 1u : 0u, r32 = r_loc & 31u;
        const uint g = (step & 1u) * 2u + w_hlf;
        uint sc_u8;
        uint4 wv;
        if (MODE == 0) {
            const device uint* tp = W13 + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kC4TileU32s;
            const uint sc_nib = (tp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            sc_u8 = c4_base_w13 + ((sc_nib >> (4u * g)) & 0xFu);
            wv    = reinterpret_cast<const device uint4*>(tp + (is_w3 ? 544u : 32u))[g * 32u + r32];
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[is_w3 * 16u + (r32 >> 1)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            sc_u8 = c4_base_w13 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
            wv    = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
        }
        threadgroup bfloat* dst = is_w3 ? dst_u : dst_g;
        threadgroup bfloat4* wd4 = reinterpret_cast<threadgroup bfloat4*>(dst + r32 * 64u + w_hlf * 32u);
        bfloat4 a, b;
        decode_fp4_x8_vec_safe<kFast>(wv.x, sc_u8, a, b); wd4[0] = a; wd4[1] = b;
        decode_fp4_x8_vec_safe<kFast>(wv.y, sc_u8, a, b); wd4[2] = a; wd4[3] = b;
        decode_fp4_x8_vec_safe<kFast>(wv.z, sc_u8, a, b); wd4[4] = a; wd4[5] = b;
        decode_fp4_x8_vec_safe<kFast>(wv.w, sc_u8, a, b); wd4[6] = a; wd4[7] = b;
    };

    load_w(0u, Ws0_g, Ws0_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w(s + 1u, (buf == 0) ? Ws1_g : Ws0_g, (buf == 0) ? Ws1_u : Ws0_u);
        }
        // Dynamic tA.slice parity: static <BK, SG_M> on full tiles, dynamic bounds on partial tails!
        if (sg_full_m) {
            auto sA = tA.slice<BK, SG_M>(int(s * uint(BK)), int(sg_row0));
            if (buf == 0) { op.run(sA, tB0_g, c_g); op.run(sA, tB0_u, c_u); }
            else          { op.run(sA, tB1_g, c_g); op.run(sA, tB1_u, c_u); }
        } else if (sg_row0 < r0 + rows) {
            auto sA = tA.slice(int(s * uint(BK)), int(sg_row0));
            if (buf == 0) { op.run(sA, tB0_g, c_g); op.run(sA, tB0_u, c_u); }
            else          { op.run(sA, tB1_g, c_g); op.run(sA, tB1_u, c_u); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    // Cold-path B2 CSR sparse escape fallback (ONLY when MODE==1 && tile has CSR escapes):
    // Reuses dead ws_pool (16 KiB) for exact delta parity with live exec_w13_nax<64, 4, 1, 4>!
    if (MODE == 1 && A.w13_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
        const uint nt_id = e * kC4W13Nt + nt;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            threadgroup float* fp32_pool = reinterpret_cast<threadgroup float*>(ws_pool);
            auto tYg = tensor<threadgroup float, extents<int, BN_H, SG_M>, tensor_inline>(fp32_pool + sg_id * 1024u, extents<int, BN_H, SG_M>());
            auto tYu = tensor<threadgroup float, extents<int, BN_H, SG_M>, tensor_inline>(fp32_pool + sg_id * 1024u + 512u, extents<int, BN_H, SG_M>());
            c_g.store(tYg);
            c_u.store(tYu);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device uint4* Xu4   = reinterpret_cast<const device uint4*>(A.x_sorted_ptr);
            const device uint* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
            const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
            const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const uint kg = row_val[i] & 0xFFu;
                const uchar sc_true = uchar(row_val[i] >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                for (uint r = sg_id; r < rows; r += 4u) {
                    const uint sr = r >> 4, lr = r & 15u;
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    fp32_pool[sr * 1024u + lr * 32u + lane] =
                        apply_b2_delta(fp32_pool[sr * 1024u + lr * 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, c4_base_w13);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const uint kg = row_val[i] & 0xFFu;
                const uchar sc_true = uchar(row_val[i] >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                for (uint r = sg_id; r < rows; r += 4u) {
                    const uint sr = r >> 4, lr = r & 15u;
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    fp32_pool[sr * 1024u + 512u + lr * 32u + lane] =
                        apply_b2_delta(fp32_pool[sr * 1024u + 512u + lr * 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, c4_base_w13);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device uchar* out_base = reinterpret_cast<device uchar*>(A.hq_ptr);
            device uchar* out_sc   = out_base + v41_p3_soa_sc_ptr_offset(A.M_slots_padded, kMoeInter);
            for (uint r = sg_id; r < rows; r += 4u) {
                const uint sr = r >> 4, lr = r & 15u;
                const float h = exact_swiglu_weighted(
                    fp32_pool[sr * 1024u + lr * 32u + lane],
                    fp32_pool[sr * 1024u + 512u + lr * 32u + lane],
                    rws[r0 + r], A.swiglu_limit);
                if (OUT_SOA) {
                    const uchar sc_u8 = v41_act_scale_u8(max(simd_max(abs(h)), 1e-4f));
                    p3_sg_write_hq_soa_row32(h, sc_u8, out_base, out_sc, r0 + r, nt, lane);
                } else {
                    const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
                    reinterpret_cast<device bfloat*>(out_base)[size_t(r0 + r) * kMoeInter + size_t(nt) * 32u + lane] =
                        act_quant_bf16(h, sc_aq);
                }
            }
            return;
        }
    }

    // HOT PATH: 100% register-resident epilogue (ZERO 16 KiB FP32 tg_pool dump!)
    float cg_reg[16];
    float cu_reg[16];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < 16u; ++i) { cg_reg[i] = c_g[i]; cu_reg[i] = c_u[i]; }

    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const uint r_loc0 = sg_id * 16u + uint(fm);
    const uint r_loc1 = r_loc0 + 8u;
    const float rw0 = (r_loc0 < rows) ? rws[r0 + r_loc0] : 0.0f;
    const float rw1 = (r_loc1 < rows) ? rws[r0 + r_loc1] : 0.0f;
    threadgroup uchar* stage_data = reinterpret_cast<threadgroup uchar*>(ws_pool);
    threadgroup uchar* stage_sc   = stage_data + (OUT_SOA ? 2048u : 4096u);
    device uchar* out_base = reinterpret_cast<device uchar*>(A.hq_ptr);
    device uchar* out_sc   = out_base + v41_p3_soa_sc_ptr_offset(A.M_slots_padded, kMoeInter);
    d43_w13_reg_swiglu_epilogue<OUT_SOA>(
        cg_reg, cu_reg, rw0, rw1, A.swiglu_limit,
        sg_id, lane, stage_data, stage_sc, out_base, out_sc, r0, rows, nt);
}

#define P3_DEF_W13_D43(NAME, MODE, FAST_SC, OUT_SOA) \
kernel void NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ alignas(16) threadgroup bfloat ws_pool[8192]; exec_w13_nax_d43_bm64<MODE, FAST_SC, OUT_SOA>(A, tgid, tid, sg, lane, ws_pool); }

P3_DEF_W13_D43(p3_w13_nax_c4_64_d43,          0, true,  false)
P3_DEF_W13_D43(p3_w13_nax_c4_ext_64_d43,      0, false, false)
P3_DEF_W13_D43(p3_w13_nax_b2_64_d43,          1, true,  false)
P3_DEF_W13_D43(p3_w13_nax_c4_64_d43_soa,      0, true,  true)
P3_DEF_W13_D43(p3_w13_nax_c4_ext_64_d43_soa,  0, false, true)
P3_DEF_W13_D43(p3_w13_nax_b2_64_d43_soa,      1, true,  true)

// W0-8 hardware lane-map verifier: confirms (fm, fn) matches c_g.get_multidimensional_index() (0/512 mismatches!)
kernel void p3_d43_verify_lane_map(
    device uint* out_mismatch [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    threadgroup bfloat dummy_a[16 * 64];
    threadgroup bfloat dummy_b[32 * 64];
    auto tA = tensor<threadgroup bfloat, extents<int, 64, 16>, tensor_inline>(dummy_a, extents<int, 64, 16>());
    auto tB = tensor<threadgroup bfloat, extents<int, 64, 32>, tensor_inline>(dummy_b, extents<int, 64, 32>());
    auto c  = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    const short qid = short(lane >> 2);
    const short fm  = short((qid & 4) | ((lane >> 1) & 3));
    const short fn  = short(((qid & 2) | (lane & 1)) * 4);
    uint bad = 0u;
    #pragma clang loop unroll(full)
    for (short tn = 0; tn < 2; ++tn) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                const auto idx = c.get_multidimensional_index(uint16_t(e));
                const int exp_col = int(fn) + int(tn) * 16 + int(j);
                const int exp_row = int(fm) + int(i) * 8;
                if (int(idx[0]) != exp_col || int(idx[1]) != exp_row) bad++;
            }
        }
    }
    const uint tot = simd_sum(bad);
    if (lane == 0u) out_mismatch[0] = tot;
}

// ============================================================================
// 7. UP1-P10 p3_w2 Opt C (BM=64 ONLY; Opt B single-buffer permanently pruned!)
//    Double-buffered Ws[2][64x32] (8 KiB) + As[2][64x32] (8 KiB) = EXACT 16,384 B!
//    BK=32 => each Hq row chunk shares EXACTLY 1 ue8m0 scale byte from SoA plane!
// ============================================================================

template <int MODE, bool FAST_SC>
static inline void exec_w2_nax_optc_soa_bm64(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup bfloat* ws_pool) // exact 8,192 bfloat = 16,384 B
{
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Double-buffered (Opt C, ZERO single-buffer Opt B!):
    threadgroup bfloat* Ws0 = ws_pool;        // 64x32 = 2048 bf16 (4 KiB)
    threadgroup bfloat* Ws1 = ws_pool + 2048; // 64x32 = 2048 bf16 (4 KiB)
    threadgroup bfloat* As0 = ws_pool + 4096; // 64x32 = 2048 bf16 (4 KiB)
    threadgroup bfloat* As1 = ws_pool + 6144; // 64x32 = 2048 bf16 (4 KiB)

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + 4u * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    if (rows == 0u) return;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);

    const device uchar* Hq_fp8 = reinterpret_cast<const device uchar*>(A.hq_ptr);
    const device uchar* Hq_sc  = Hq_fp8 + v41_p3_soa_sc_ptr_offset(A.M_slots_padded, kMoeInter);
    const device uint* W2      = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted    = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    auto tA0 = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(As0, extents<int, BK, BM>());
    auto tA1 = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(As1, extents<int, BK, BM>());
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto cT  = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr bool kFast = (MODE == 1) || FAST_SC;
    constexpr uint kSteps = kMoeInter / uint(BK); // 72
    constexpr uint kGroups = kMoeInter / 32u;     // 72

    auto load_w2_and_a_soa = [&](uint step, threadgroup bfloat* Wdst, threadgroup bfloat* Adst) {
        const uint kt = step >> 2, g = step & 3u;
        const uint r_loc = tid >> 1, q_hlf = tid & 1u;
        uint sc_u8;
        uint2 w2;
        if (MODE == 0) {
            const device uint* tp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kC4TileU32s;
            const uint sc_nib = (tp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
            sc_u8 = c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu);
            w2    = reinterpret_cast<const device uint2*>(tp + 32u)[(g * 64u + r_loc) * 2u + q_hlf];
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[r_loc >> 1] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
            sc_u8 = c4_base_w2 + ((s16 >> (sub * 8u + g * 2u)) & 3u);
            w2    = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u)[(g * 64u + r_loc) * 2u + q_hlf];
        }
        threadgroup bfloat4* wdst4 = reinterpret_cast<threadgroup bfloat4*>(Wdst + r_loc * 32u + q_hlf * 16u);
        bfloat4 wa, wb;
        decode_fp4_x8_vec_safe<kFast>(w2.x, sc_u8, wa, wb); wdst4[0] = wa; wdst4[1] = wb;
        decode_fp4_x8_vec_safe<kFast>(w2.y, sc_u8, wa, wb); wdst4[2] = wa; wdst4[3] = wb;

        // Decode 16 FP8 bytes + 1 shared ue8m0 scale byte -> 2x uint4 (32 B) bfloat in As!
        threadgroup uint4* adst_u4 = reinterpret_cast<threadgroup uint4*>(Adst + r_loc * 32u + q_hlf * 16u);
        if (r_loc < rows) {
            const uint r_glob = r0 + r_loc;
            const uint4 fp8_u4 = *reinterpret_cast<const device uint4*>(
                Hq_fp8 + size_t(r_glob) * kMoeInter + size_t(step) * 32u + q_hlf * 16u);
            const uchar h_sc = Hq_sc[size_t(r_glob) * kGroups + step];
            uint4 o0, o1;
            p3_decode_fp8_x16_to_bfloat_u4(fp8_u4, h_sc, o0, o1);
            adst_u4[0] = o0;
            adst_u4[1] = o1;
        } else {
            adst_u4[0] = uint4(0u);
            adst_u4[1] = uint4(0u);
        }
    };

    load_w2_and_a_soa(0u, Ws0, As0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w2_and_a_soa(s + 1u, (buf == 0) ? Ws1 : Ws0, (buf == 0) ? As1 : As0);
        }
        if (buf == 0) op.run(tA0, tB0, cT); else op.run(tA1, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    threadgroup float* tg_pool = reinterpret_cast<threadgroup float*>(ws_pool);
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (MODE == 1 && A.w2_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, e * kC4W2_64Nt + nt64, csr_magic)) {
            const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, e * kDim + nt64 * 64u + lane, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const uint kg = row_val[i] & 0xFFu;
                const uchar sc_true = uchar(row_val[i] >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + lane];
                for (uint r = sg_id; r < rows; r += 4u) {
                    const uint r_glob = r0 + r;
                    const device uint4* h_u4 = reinterpret_cast<const device uint4*>(Hq_fp8 + size_t(r_glob) * kMoeInter);
                    tg_pool[r * 64u + lane] = apply_b2_delta(
                        tg_pool[r * 64u + lane], dot_fp4_group32_soa_raw(wv, h_u4, Hq_sc[size_t(r_glob) * kGroups + kg], kg), sc_true, c4_base_w2);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, e * kDim + nt64 * 64u + 32u + lane, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const uint kg = row_val[i] & 0xFFu;
                const uchar sc_true = uchar(row_val[i] >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + 32u + lane];
                for (uint r = sg_id; r < rows; r += 4u) {
                    const uint r_glob = r0 + r;
                    const device uint4* h_u4 = reinterpret_cast<const device uint4*>(Hq_fp8 + size_t(r_glob) * kMoeInter);
                    tg_pool[r * 64u + 32u + lane] = apply_b2_delta(
                        tg_pool[r * 64u + 32u + lane], dot_fp4_group32_soa_raw(wv, h_u4, Hq_sc[size_t(r_glob) * kGroups + kg], kg), sc_true, c4_base_w2);
                }
            }
        }
    }

    for (uint r = sg_id; r < rows; r += 4u) {
        Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = bfloat(tg_pool[r * 64u + lane]);
        Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = bfloat(tg_pool[r * 64u + 32u + lane]);
    }
}

#define P3_DEF_W2_OPTC_SOA(NAME, MODE, FAST_SC) \
kernel void NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ alignas(16) threadgroup bfloat ws_pool[8192]; exec_w2_nax_optc_soa_bm64<MODE, FAST_SC>(A, tgid, tid, sg, lane, ws_pool); }

P3_DEF_W2_OPTC_SOA(p3_w2_nax_c4_64_optc_soa,     0, true)
P3_DEF_W2_OPTC_SOA(p3_w2_nax_c4_ext_64_optc_soa, 0, false)
P3_DEF_W2_OPTC_SOA(p3_w2_nax_b2_64_optc_soa,     1, true)

// ============================================================================
// UP1-P12: CPU+GPU Coop MoE Doorbell / Split Count-Bucket Kernels
// ============================================================================
// UP1-P12: COOPERATIVE CPU(SME2p1)+GPU(NAX) DISJOINT BUCKET BUILD & 1-TG DOORBELL
//   Exact v3 sequence:
//     count_and_bucket_build_coop -> barrier(Device) -> scatter_and_gather_x
//     -> barrierAfterEncoderStages(Dispatch, Dispatch, Device|ResourceAlias)
//     -> 1-TG p3_moe_ring_doorbell (NO barrier after doorbell!)
//     -> W13 || ShW2 -> barrier(Device) -> W2
//     -> trailing barrierAfterStages(Dispatch|Blit, Dispatch|Blit, Device) before ser_ev
// ============================================================================
struct alignas(128) P3CoopDoorbellLine {
    atomic_uint seq;
    uint _pad[31]; // 128 B cacheline isolation
};

struct P3CoopDoorbellArgs {
    uint64_t doorbell_ptr;
    uint32_t step_seq;
    uint32_t _pad;
};

// 1-TG, 1-thread GPU->CPU one-way release doorbell (thread_scope_device default on MacOSX27.2.sdk).
// Caller MUST emit barrierAfterEncoderStages(Dispatch, Dispatch, Device | ResourceAlias) BEFORE this
// kernel and MUST NOT emit a barrier AFTER this kernel!
kernel void p3_moe_ring_doorbell(
    constant P3CoopDoorbellArgs& D [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid == 0u) {
        device coherent(device) P3CoopDoorbellLine* db =
            reinterpret_cast<device coherent(device) P3CoopDoorbellLine*>(D.doorbell_ptr);
        atomic_store_explicit(&db->seq, D.step_seq, memory_order_release, mem_flags::mem_device);
    }
}

// Disjoint CPU+GPU bucket builder: computes exact expert_counts/offsets/cursor for ALL experts
// (so scatter_and_gather_x prepares X_sorted for BOTH CPU and GPU, and combine_top6_vec merges both),
// while emitting W13/W2 indirect GPU tiles ONLY for experts where !(cpu_mask[e] != 0 && c >= 16u).
// Hard invariant: experts with c < 16u (incl. MR4 c <= 4 skipped by scatter_and_gather_x at :512)
// are ALWAYS kept on GPU, and cpu_active_mask[e] is overwritten with the exact authoritative partition!
kernel void p3_moe_count_and_bucket_build_coop(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    device uchar* cpu_mask [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint tg_counts[384];
    threadgroup uint sg_sums[12];
    threadgroup uint sg_offs[12];
    threadgroup uint bucket_totals[5];

    atomic_store_explicit(&tg_counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device uint* topk_ids = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    for (uint i = tid; i < A.M_slots; i += 384u) {
        const uint e = topk_ids[i];
        if (e < A.num_experts) {
            atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = (tid < A.num_experts)
        ? atomic_load_explicit(&tg_counts[tid], memory_order_relaxed)
        : 0u;

    device uint* expert_counts  = reinterpret_cast<device uint*>(A.expert_counts_ptr);
    device uint* expert_offsets = reinterpret_cast<device uint*>(A.expert_offsets_ptr);
    device uint* expert_cursor  = reinterpret_cast<device uint*>(A.expert_cursor_ptr);

    uint sg_pref = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg_id] = sg_pref + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint ex = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) sg_offs[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row_off = sg_offs[sg_id] + sg_pref;

    if (tid < A.num_experts) {
        expert_counts[tid]  = c;
        expert_offsets[tid] = row_off;
        expert_cursor[tid]  = row_off;
    }

    // Enforce strictly c >= 16u (> 4u MR4 skip threshold in p3_moe_scatter_and_gather_x)
    // and write back authoritative cpu_mask[tid] so cpu_worker sees the EXACT same partition!
    const bool req_cpu = (tid < A.num_experts && cpu_mask != nullptr && cpu_mask[tid] != 0u);
    const bool is_cpu = (req_cpu && c >= 16u);
    if (tid < A.num_experts && cpu_mask != nullptr) {
        cpu_mask[tid] = is_cpu ? uchar(1u) : uchar(0u);
    }
    uint nb[5] = {0u, 0u, 0u, 0u, 0u};
    if (c > 0u && !is_cpu) {
        if (c <= 4u) {
            nb[0] = 1u;
        } else {
            uint rem = c;
            while (rem > 0u) {
                if (rem > 48u)      { nb[4]++; rem -= min(rem, 64u); }
                else if (rem > 32u) { nb[3]++; rem = 0u; }
                else if (rem > 16u) { nb[2]++; rem = 0u; }
                else                { nb[1]++; rem = 0u; }
            }
        }
    }

    uint boff[5];
    #pragma clang loop unroll(full)
    for (uint b = 0u; b < 5u; ++b) {
        const uint sp = simd_prefix_exclusive_sum(nb[b]);
        if (lane == 31u) sg_sums[sg_id] = sp + nb[b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
            if (lane < 12u) {
                sg_offs[lane] = p;
                if (lane == 11u) bucket_totals[b] = p + sg_sums[11u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        boff[b] = sg_offs[sg_id] + sp;
    }

    device TileDesc* tiles_base = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
    if (c > 0u && !is_cpu) {
        if (c <= 4u) {
            if (boff[0] < A.bucket_tile_stride) {
                TileDesc td;
                td.expert_id = uint16_t(tid);
                td.rows      = uint16_t(c);
                td.nt_idx    = 0u;
                td.bm_mode   = 0u;
                td.row_start = row_off;
                td._pad      = 0u;
                tiles_base[0u * A.bucket_tile_stride + boff[0]] = td;
            }
        } else {
            uint rem = c;
            uint p = row_off;
            uint cur_b[5] = {boff[0], boff[1], boff[2], boff[3], boff[4]};
            while (rem > 0u) {
                uint b_idx;
                uint tk;
                if (rem > 48u)      { b_idx = 4u; tk = min(rem, 64u); }
                else if (rem > 32u) { b_idx = 3u; tk = rem; }
                else if (rem > 16u) { b_idx = 2u; tk = rem; }
                else                { b_idx = 1u; tk = rem; }
                if (cur_b[b_idx] < A.bucket_tile_stride) {
                    TileDesc td;
                    td.expert_id = uint16_t(tid);
                    td.rows      = uint16_t(tk);
                    td.nt_idx    = 0u;
                    td.bm_mode   = uint16_t(b_idx);
                    td.row_start = p;
                    td._pad      = 0u;
                    tiles_base[b_idx * A.bucket_tile_stride + cur_b[b_idx]] = td;
                }
                cur_b[b_idx]++;
                p += tk;
                rem -= tk;
            }
        }
    }

    if (tid == 0u) {
        device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
        for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
            ind[i] = 0u;
        }
        for (uint b = 0u; b < 5u; ++b) {
            const uint nt_b = min(bucket_totals[b], A.bucket_tile_stride);
            ind[(0u + b) * 3u + 0u] = (nt_b > 0u) ? kC4W13Nt : 0u;
            ind[(0u + b) * 3u + 1u] = nt_b;
            ind[(0u + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
            ind[(kP3W2IndBase + b) * 3u + 0u] = (nt_b > 0u) ? kC4W2_64Nt : 0u;
            ind[(kP3W2IndBase + b) * 3u + 1u] = nt_b;
            ind[(kP3W2IndBase + b) * 3u + 2u] = (nt_b > 0u) ? 1u : 0u;
        }
    }
}


// ============================================================================
// RESTORED UP2 SECTIONS (UP2-P01, UP2-P02, UP2-P03)
// Maps UP2 extended buckets into reserved slots 7..9 of kP3NumBuckets == 10u.
// ============================================================================
constant constexpr uint32_t kP3BucketMr2      = 7u;
constant constexpr uint32_t kP3BucketBm8      = 8u;
constant constexpr uint32_t kP3BucketBm64Tail = 9u;

static inline uint resolve_b2_scale_base_u(uint unpacked_base) {
    return (unpacked_base >= kP3B2MinExpBase && unpacked_base <= kP3B2MaxExpBase)
        ? unpacked_base
        : v41_p3_unpack_b2_base_w1(unpacked_base);
}

static inline float scale_b2_base_dot(float d_raw, uint b2_base, uint d_2bit) {
    return d_raw * as_type<float>((b2_base + 14u + d_2bit) << 23u);
}

static inline float scale_fp4_b2_offset_exact(float d_raw, uint d2, uint b2_base) {
    const uint exp_u = b2_base + 14u + d2;
    return d_raw * as_type<float>(exp_u << 23u);
}

// Helper: fetch packed tiles_pool base pointer for a given bucket from indirect_args_ptr + kP3BucketOffByteOff.
static inline const device TileDesc* p3_bucket_tiles_ptr(constant P3MoeDispatchArgs& A, uint bucket_id) {
    const device uint* bucket_off = reinterpret_cast<const device uint*>(A.indirect_args_ptr + kP3BucketOffByteOff);
    return reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr) + bucket_off[bucket_id];
}

// ============================================================================
// UP2-P1: Routed B=1 W2 Occupancy / Burst-Geometry Variants:
//   - 320-TG (16 rows x 2 g-lanes, 2x256 B @ 1 KB stride, full 14S2 CSR, sh_w2_bf-last)
//   - 640-TG ( 8 rows x 4 g-lanes, 4x128 B @ 1 KB stride, full 14S2 CSR, sh_w2_bf-last)
// Uses EXACT as_type<float>((133u + d) << 23u) (base=119) / (134u + d) << 23u (base=120)!
// ============================================================================
template <uint ROWS_PER_TG>
struct P3B1W2SplitgTg {
    float ry_slot[6][ROWS_PER_TG];
};

template <int MODE, bool FAST_SC, uint ROWS_PER_TG>
static inline void exec_b1_w2_splitg_fused(
    constant P3B1DispatchArgs& A,
    uint tgid, uint sg_id, uint lane,
    threadgroup P3B1W2SplitgTg<ROWS_PER_TG>& tg)
{
    constexpr uint G_PAR = 32u / ROWS_PER_TG; // 2 (320tg) or 4 (640tg)
    constexpr uint R_SHIFT = (ROWS_PER_TG == 16u) ? 4u : 3u;
    const device uint* chosen = reinterpret_cast<const device uint*>(A.chosen_ptr);
    const device uint4* Hq    = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uint* W2     = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device float* Out_routed  = reinterpret_cast<device float*>(A.out_routed_ptr);
    device bfloat* Out_bf     = reinterpret_cast<device bfloat*>(A.out_ptr);

    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint d_base = tgid * ROWS_PER_TG;
    const uint nt64   = d_base >> 6u;
    const uint r_loc  = lane & (ROWS_PER_TG - 1u);
    const uint g_lane = lane >> R_SHIFT;
    const uint r64    = (d_base & 63u) + r_loc;
    const uint slot   = sg_id;
    float acc = 0.0f;

    if (slot < topk) {
        const uint e = chosen[slot];
        const device uint4* hq_s = Hq + size_t(slot) * 288u;
        if (MODE == 0) {
            const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt * kC4TileU32s;
            for (uint kt = 0u; kt < 18u; ++kt) {
                const device uint* tp = base_e + size_t(kt) * kC4TileU32s;
                const uint sc_nib = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(tp + 32u);
                #pragma clang loop unroll(full)
                for (uint gs = 0u; gs < (4u / G_PAR); ++gs) {
                    const uint g = gs * G_PAR + g_lane;
                    const uint ku = kt * 16u + g * 4u;
                    const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                    acc += scale_fp4_dot_safe<FAST_SC>(dy, c4_base_w2 + ((sc_nib >> (4u * g)) & 0xFu));
                }
            }
        } else {
            const uint b2_base_w2 = resolve_b2_scale_base_u(c4_base_w2);
            const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
            for (uint kt = 0u; kt < 18u; ++kt) {
                const uint sup = kt >> 1, sub = kt & 1u;
                const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
                const uint s_16 = (sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
                const uint s_8  = (s_16 >> (sub * 8u)) & 0xFFu;
                const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
                #pragma clang loop unroll(full)
                for (uint gs = 0u; gs < (4u / G_PAR); ++gs) {
                    const uint g = gs * G_PAR + g_lane;
                    const uint ku = kt * 16u + g * 4u;
                    const float dy = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                    acc += scale_b2_base_dot(dy, b2_base_w2, (s_8 >> (2u * g)) & 3u);
                }
            }
            if (A.w2_b2_csr_ptr != 0ull) {
                const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
                const uint nt_id = e * kC4W2_64Nt + nt64;
                uint csr_magic = 0u;
                if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                    const uint rg = e * kDim + nt64 * 64u + r64;
                    uint i0 = 0u, i1 = 0u;
                    const device ushort* row_val = nullptr;
                    b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                    for (uint i = i0; i < i1; ++i) {
                        const ushort ev = row_val[i];
                        const uint kg = ev & 0xFFu;
                        const uchar sc_true = uchar(ev >> 8u);
                        const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                        if (g_lane == (g & (G_PAR - 1u))) {
                            const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                            const uint ku = kg * 4u;
                            const float d = dot_fp4_group32_raw(wp[g * 64u + r64], hq_s[ku], hq_s[ku + 1u], hq_s[ku + 2u], hq_s[ku + 3u]);
                            acc = apply_b2_delta_base(acc, d, sc_true, b2_base_w2);
                        }
                    }
                }
            }
        }
        // Deterministic g-lane reduction before per-expert bfloat rounding
        if (G_PAR == 2u) {
            acc += simd_shuffle_xor(acc, 16u);
        } else {
            const float a1 = simd_shuffle_xor(acc, 8u);
            const float a2 = simd_shuffle_xor(acc, 16u);
            const float a3 = simd_shuffle_xor(acc, 24u);
            acc = (acc + a1) + (a2 + a3);
        }
        if (g_lane == 0u) {
            tg.ry_slot[slot][r_loc] = float(bfloat(acc));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u && lane < ROWS_PER_TG) {
        float sum = 0.0f;
        for (uint s = 0u; s < topk; ++s) sum += tg.ry_slot[s][lane];
        const uint d_idx = d_base + lane;
        if (A.has_shared == 3u) {
            const device bfloat* ShW2Bf = reinterpret_cast<const device bfloat*>(A.sh_w2_part_ptr);
            Out_bf[d_idx] = bfloat(sum + float(ShW2Bf[d_idx]));
        } else if (A.has_shared == 2u) {
            const device float* ShW2Part = reinterpret_cast<const device float*>(A.sh_w2_part_ptr);
            const float sh = float(bfloat(ShW2Part[d_idx] + ShW2Part[kDim + d_idx]));
            Out_bf[d_idx] = bfloat(sum + sh);
        } else if (A.has_shared != 0u) {
            Out_routed[d_idx] = sum;
        } else {
            Out_bf[d_idx] = bfloat(sum);
        }
    }
}

kernel void p3_b1_w2_c4_320tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2SplitgTg<16u> tg;
    exec_b1_w2_splitg_fused<0, true, 16u>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_c4_320tg_ext(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2SplitgTg<16u> tg;
    exec_b1_w2_splitg_fused<0, false, 16u>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_320tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2SplitgTg<16u> tg;
    exec_b1_w2_splitg_fused<1, true, 16u>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_c4_640tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2SplitgTg<8u> tg;
    exec_b1_w2_splitg_fused<0, true, 8u>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_c4_640tg_ext(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2SplitgTg<8u> tg;
    exec_b1_w2_splitg_fused<0, false, 8u>(A, tgid, sg, lane, tg);
}

kernel void p3_b1_w2_b2_640tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup P3B1W2SplitgTg<8u> tg;
    exec_b1_w2_splitg_fused<1, true, 8u>(A, tgid, sg, lane, tg);
}

// B=1 K-Halved Coalesced Shared W13 (Grid=(288, 2, 1) = 576 TGs, TG=256 thr = 8 rows/TG, 0 tgmem!)
// Each SG owns 1 row, 32 lanes sweep contiguous 32B groups with simd_sum (100% coalesced DRAM burst!)

// ============================================================================
// UP2-P1: Full-K Unit-Stride Shared W13 (288 TGs, 0% tail, bit-exact BF16 sh_mid[2304])
//       + Full-K Unit-Stride Shared W2 (160 TGs, 0% tail, prologue act_quant_bf16 via v41_ocp_mx_common.h)
// Cuts ShPart SLC traffic 32x (943.7 MB -> 29.5 MB/40L) and SwiGLU exps 640x (58.98M -> 92K/40L)!
// Reuses A.sh_part_g_ptr (18,432 B >= 4,608 B) for BF16 sh_mid[2304], and writes BF16 sh_w2_bf[5120]
// into A.sh_w2_part_ptr (40,960 B >= 10,240 B) for has_shared==3u (0 B extra VRAM!).
// ============================================================================
kernel void p3_b1_shared_w13_fullk_288tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid * 8u + sg_id;
    const uint nt  = row >> 5;
    const device uint4* X   = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint4* w1r = reinterpret_cast<const device uint4*>(A.shared_w1_w) + size_t(row) * 320u;
    const device uint4* w3r = reinterpret_cast<const device uint4*>(A.shared_w3_w) + size_t(row) * 320u;
    const device uchar* s1b = reinterpret_cast<const device uchar*>(A.shared_w1_s2d) + size_t(nt) * 160u;
    const device uchar* s3b = reinterpret_cast<const device uchar*>(A.shared_w3_s2d) + size_t(nt) * 160u;

    // Split accumulators (kg < 80 vs kg >= 80) preserve kh=2 summation parity!
    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    #pragma clang loop unroll(full)
    for (uint kg = lane; kg < 160u; kg += 32u) {
        const uint4 w1a = w1r[kg * 2u], w1b = w1r[kg * 2u + 1u];
        const uint4 w3a = w3r[kg * 2u], w3b = w3r[kg * 2u + 1u];
        const uint ku = kg * 4u;
        const uint4 x0 = X[ku], x1 = X[ku + 1u], x2 = X[ku + 2u], x3 = X[ku + 3u];
        const float dg = dot_fp8_x4_raw(w1a.x, float4(as_type<bfloat4>(x0.xy))) + dot_fp8_x4_raw(w1a.y, float4(as_type<bfloat4>(x0.zw)))
                       + dot_fp8_x4_raw(w1a.z, float4(as_type<bfloat4>(x1.xy))) + dot_fp8_x4_raw(w1a.w, float4(as_type<bfloat4>(x1.zw)))
                       + dot_fp8_x4_raw(w1b.x, float4(as_type<bfloat4>(x2.xy))) + dot_fp8_x4_raw(w1b.y, float4(as_type<bfloat4>(x2.zw)))
                       + dot_fp8_x4_raw(w1b.z, float4(as_type<bfloat4>(x3.xy))) + dot_fp8_x4_raw(w1b.w, float4(as_type<bfloat4>(x3.zw)));
        const float du = dot_fp8_x4_raw(w3a.x, float4(as_type<bfloat4>(x0.xy))) + dot_fp8_x4_raw(w3a.y, float4(as_type<bfloat4>(x0.zw)))
                       + dot_fp8_x4_raw(w3a.z, float4(as_type<bfloat4>(x1.xy))) + dot_fp8_x4_raw(w3a.w, float4(as_type<bfloat4>(x1.zw)))
                       + dot_fp8_x4_raw(w3b.x, float4(as_type<bfloat4>(x2.xy))) + dot_fp8_x4_raw(w3b.y, float4(as_type<bfloat4>(x2.zw)))
                       + dot_fp8_x4_raw(w3b.z, float4(as_type<bfloat4>(x3.xy))) + dot_fp8_x4_raw(w3b.w, float4(as_type<bfloat4>(x3.zw)));
        const float s1 = scale_fp8_dot_safe(dg, s1b[kg]);
        const float s3 = scale_fp8_dot_safe(du, s3b[kg]);
        if (kg < 80u) { ga0 += s1; ua0 += s3; }
        else          { ga1 += s1; ua1 += s3; }
    }
    const float g = simd_sum(ga0) + simd_sum(ga1);
    const float u = simd_sum(ua0) + simd_sum(ua1);
    if (lane == 0u) {
        // Live exact_swiglu_weighted already returns float(bfloat(sw * rw)) -> BF16 sh_mid is bit-exact!
        device bfloat* sh_mid = reinterpret_cast<device bfloat*>(A.sh_part_g_ptr);
        sh_mid[row] = bfloat(exact_swiglu_weighted(g, u, 1.0f, A.swiglu_limit));
    }
}

kernel void p3_b1_shared_w2_fullk_160tg(
    constant P3B1DispatchArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const device bfloat* sh_mid = reinterpret_cast<const device bfloat*>(A.sh_part_g_ptr);
    threadgroup bfloat sh_tg[kMoeInter]; // 4,608 B
    // 72 group-32 blocks across 8 SGs = 9 exact iterations, exact OCP MX act_quant_bf16 via v41_ocp_mx_common.h
    for (uint g = sg_id; g < 72u; g += 8u) {
        const uint idx = g * 32u + lane;
        const float h = float(sh_mid[idx]);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        sh_tg[idx] = act_quant_bf16(h, sc_aq);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const threadgroup uint4* Hs = reinterpret_cast<const threadgroup uint4*>(sh_tg);
    const uint sub_r  = lane >> 4u;  // 0 or 1
    const uint h_lane = lane & 15u;  // 0..15 -> 16 x 16 B = 256 B burst
    const device uchar* s2b = reinterpret_cast<const device uchar*>(A.shared_w2_s2d) + size_t(tgid) * 72u;
    device bfloat* sh_w2_bf = reinterpret_cast<device bfloat*>(A.sh_w2_part_ptr);

    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint row = tgid * 32u + sg_id * 4u + pass * 2u + sub_r;
        const device uint4* w2r = reinterpret_cast<const device uint4*>(A.shared_w2_w) + size_t(row) * 144u;
        float ya0 = 0.0f, ya1 = 0.0f;
        // 144 uint4s / 16 lanes = 9 exact iterations (0% masked tail!)
        #pragma clang loop unroll(full)
        for (uint it = 0u; it < 9u; ++it) {
            const uint idx16 = it * 16u + h_lane;
            const uint kg = idx16 >> 1u;
            const uint4 wa = w2r[idx16];
            const uint lu = idx16 * 2u;
            const uint4 x0 = Hs[lu], x1 = Hs[lu + 1u];
            const float dy = dot_fp8_x4_raw(wa.x, float4(as_type<bfloat4>(x0.xy))) + dot_fp8_x4_raw(wa.y, float4(as_type<bfloat4>(x0.zw)))
                           + dot_fp8_x4_raw(wa.z, float4(as_type<bfloat4>(x1.xy))) + dot_fp8_x4_raw(wa.w, float4(as_type<bfloat4>(x1.zw)));
            const float sy = scale_fp8_dot_safe(dy, s2b[kg]);
            if (kg < 36u) ya0 += sy;
            else          ya1 += sy;
        }
        #pragma clang loop unroll(full)
        for (uint off = 8u; off > 0u; off >>= 1u) {
            ya0 += simd_shuffle_xor(ya0, off);
            ya1 += simd_shuffle_xor(ya1, off);
        }
        if (h_lane == 0u) {
            sh_w2_bf[row] = bfloat(ya0 + ya1);
        }
    }
}


struct P3W13Mr2Tg {
    float ry[2][4][2][32];
};

template <int MODE, bool FAST_SC = true, bool OUT_FP32 = false>
static inline void exec_w13_mr2(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W13Mr2Tg& tg)
{
    const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketMr2);
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint b2_base_w13 = resolve_b2_scale_base_u(c4_base_w13);
    const uint half_id = sg_id >> 2;
    const uint ks      = sg_id & 3u;

    const device uint4* X_dev = reinterpret_cast<const device uint4*>(A.x_ptr);
    const device uint* tok_s  = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
    const uint t0 = tok_s[r0 + 0u];
    const uint t1 = tok_s[r0 + 1u];
    const device uint4* x0_base = X_dev + size_t(t0) * 640u;
    const device uint4* x1_base = X_dev + size_t(t1) * 640u;
    const device uint* W13    = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device float* rws   = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq         = reinterpret_cast<device bfloat*>(A.hq_ptr);

    float a0 = 0.0f, a1 = 0.0f;
    const uint sc_off = half_id * 16u;

    for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
        uint sc_bits;
        const device uint4* wp;
        if (MODE == 0) {
            const device uint* tp = W13 + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kC4TileU32s;
            sc_bits = (tp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
            wp = reinterpret_cast<const device uint4*>(tp + (half_id ? 544u : 32u));
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
            sc_bits = (((sp[sc_off + (lane >> 1)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
            wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u) + half_id * 128u;
        }
        #pragma clang loop unroll(disable)
        for (uint g = 0u; g < 4u; ++g) {
            const uint ku = kt * 16u + g * 4u;
            const uint4 wv = wp[g * 32u + lane];
            float d0 = 0.0f, d1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int u = 0; u < 4; ++u) {
                const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                const uint4 xv0 = x0_base[ku + u];
                const float4 x0a = float4(as_type<bfloat4>(xv0.xy)), x0b = float4(as_type<bfloat4>(xv0.zw));
                d0 = fma(x0a.x, f0.x, fma(x0a.y, f1.x, fma(x0a.z, f2.x, fma(x0a.w, f3.x, d0))));
                d0 = fma(x0b.x, f0.y, fma(x0b.y, f1.y, fma(x0b.z, f2.y, fma(x0b.w, f3.y, d0))));
                const uint4 xv1 = x1_base[ku + u];
                const float4 x1a = float4(as_type<bfloat4>(xv1.xy)), x1b = float4(as_type<bfloat4>(xv1.zw));
                d1 = fma(x1a.x, f0.x, fma(x1a.y, f1.x, fma(x1a.z, f2.x, fma(x1a.w, f3.x, d1))));
                d1 = fma(x1b.x, f0.y, fma(x1b.y, f1.y, fma(x1b.z, f2.y, fma(x1b.w, f3.y, d1))));
            }
            if (MODE == 0) {
                const uint sc_u8 = c4_base_w13 + ((sc_bits >> (4u * g)) & 0xFu);
                a0 += scale_fp4_dot_safe<FAST_SC>(d0, sc_u8);
                a1 += scale_fp4_dot_safe<FAST_SC>(d1, sc_u8);
            } else {
                const uint d2 = (sc_bits >> (2u * g)) & 3u;
                a0 += scale_fp4_b2_offset_exact(d0, d2, b2_base_w13);
                a1 += scale_fp4_b2_offset_exact(d1, d2, b2_base_w13);
            }
        }
    }

    tg.ry[half_id][ks][0][lane] = a0;
    tg.ry[half_id][ks][1][lane] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < 2u) {
        const uint r = sg_id;
        float gf = tg.ry[0][0][r][lane] + tg.ry[0][1][r][lane] + tg.ry[0][2][r][lane] + tg.ry[0][3][r][lane];
        float uf = tg.ry[1][0][r][lane] + tg.ry[1][1][r][lane] + tg.ry[1][2][r][lane] + tg.ry[1][3][r][lane];

        if (MODE == 1 && A.w13_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
                const device uint4* xr = (r == 0u) ? x0_base : x1_base;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* w1p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    gf = apply_b2_delta_base(gf, dot_fp4_group32_raw(w1p[g * 32u + lane], xr[ku], xr[ku + 1u], xr[ku + 2u], xr[ku + 3u]), sc_true, b2_base_w13);
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* w3p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u) + 128u;
                    const uint ku = kg * 4u;
                    uf = apply_b2_delta_base(uf, dot_fp4_group32_raw(w3p[g * 32u + lane], xr[ku], xr[ku + 1u], xr[ku + 2u], xr[ku + 3u]), sc_true, b2_base_w13);
                }
            }
        }

        if (OUT_FP32) {
            device float* H_fp32 = reinterpret_cast<device float*>(A.hq_ptr);
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + nt * 32u + lane]             = gf;
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + kMoeInter + nt * 32u + lane] = uf;
        } else {
            const float h = exact_swiglu_weighted(gf, uf, rws[r0 + r], A.swiglu_limit);
            const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
        }
    }
}

// Zero-bloat 6-SG (192-thr) W2_MR2 (c == 2 only): 1,536 B TGMem (-50% vs MR4!)
struct P3W2Mr2DualHalfTg {
    float ry[2][3][2][32];
};

template <int MODE, bool FAST_SC = true, bool OUT_FP32 = false>
static inline void exec_w2_mr2_dualhalf(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup P3W2Mr2DualHalfTg& tg)
{
    const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketMr2);
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint b2_base_w2 = resolve_b2_scale_base_u(c4_base_w2);
    const uint half_id = (sg_id >= 3u) ? 1u : 0u;
    const uint ks      = sg_id - half_id * 3u;
    const uint r64     = (half_id << 5u) + lane;

    const device uint4* Hq_dev  = reinterpret_cast<const device uint4*>(A.hq_ptr);
    const device uint4* h0_base = Hq_dev + size_t(r0 + 0u) * 288u;
    const device uint4* h1_base = Hq_dev + size_t(r0 + 1u) * 288u;
    const device uint* W2       = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device bfloat* Y_sorted     = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);

    float y0 = 0.0f, y1 = 0.0f;
    for (uint kt = ks; kt < kC4W2_64Kt; kt += 3u) {
        uint sc_bits;
        const device uint4* wp;
        if (MODE == 0) {
            const device uint* tp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kC4TileU32s;
            sc_bits = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
            wp = reinterpret_cast<const device uint4*>(tp + 32u);
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
            sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
            wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
        }
        #pragma clang loop unroll(disable)
        for (uint g = 0u; g < 4u; ++g) {
            const uint ku = kt * 16u + g * 4u;
            const uint4 wv = wp[g * 64u + r64];
            float d0 = 0.0f, d1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (int u = 0; u < 4; ++u) {
                const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                const uint4 hv0 = h0_base[ku + u];
                const float4 a0a = float4(as_type<bfloat4>(hv0.xy)), a0b = float4(as_type<bfloat4>(hv0.zw));
                d0 = fma(a0a.x, f0.x, fma(a0a.y, f1.x, fma(a0a.z, f2.x, fma(a0a.w, f3.x, d0))));
                d0 = fma(a0b.x, f0.y, fma(a0b.y, f1.y, fma(a0b.z, f2.y, fma(a0b.w, f3.y, d0))));
                const uint4 hv1 = h1_base[ku + u];
                const float4 a1a = float4(as_type<bfloat4>(hv1.xy)), a1b = float4(as_type<bfloat4>(hv1.zw));
                d1 = fma(a1a.x, f0.x, fma(a1a.y, f1.x, fma(a1a.z, f2.x, fma(a1a.w, f3.x, d1))));
                d1 = fma(a1b.x, f0.y, fma(a1b.y, f1.y, fma(a1b.z, f2.y, fma(a1b.w, f3.y, d1))));
            }
            if (MODE == 0) {
                const uint sc_u8 = c4_base_w2 + ((sc_bits >> (4u * g)) & 0xFu);
                y0 += scale_fp4_dot_safe<FAST_SC>(d0, sc_u8);
                y1 += scale_fp4_dot_safe<FAST_SC>(d1, sc_u8);
            } else {
                const uint d2 = (sc_bits >> (2u * g)) & 3u;
                y0 += scale_fp4_b2_offset_exact(d0, d2, b2_base_w2);
                y1 += scale_fp4_b2_offset_exact(d1, d2, b2_base_w2);
            }
        }
    }

    tg.ry[half_id][ks][0][lane] = y0;
    tg.ry[half_id][ks][1][lane] = y1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ks < 2u) {
        const uint r = ks;
        float acc = tg.ry[half_id][0][r][lane] + tg.ry[half_id][1][r][lane] + tg.ry[half_id][2][r][lane];
        if (MODE == 1 && A.w2_b2_csr_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            const uint nt_id = e * kC4W2_64Nt + nt64;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
                const device uint4* hr = (r == 0u) ? h0_base : h1_base;
                const uint rg = e * kDim + nt64 * 64u + r64;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                    const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    acc = apply_b2_delta_base(acc, dot_fp4_group32_raw(wp[g * 64u + r64], hr[ku], hr[ku + 1u], hr[ku + 2u], hr[ku + 3u]), sc_true, b2_base_w2);
                }
            }
        }
        if (OUT_FP32) {
            reinterpret_cast<device float*>(A.y_sorted_ptr)[size_t(r0 + r) * kDim + nt64 * 64u + r64] = acc;
        } else {
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + r64] = bfloat(acc);
        }
    }
}

// Helper: compute W2 dot product for 1..8 contiguous rows of a single expert tile inside 160-TG W2_persist.
// Uses 16 B uint4 Hq loads, exact (133u+d)<<23u / (134u+d)<<23u B2 scale formula, and 14S2/14B2 escapes.
template <uint SLOTS>
struct P3W2PersistTg {
    bfloat ys_tg[SLOTS][32];
};

template <int MODE, bool FAST_SC, uint MAX_C, uint SLOTS_CAP>
static inline void p3_w2_persist_tile(
    constant P3MoeDispatchArgs& A,
    const TileDesc td,
    uint nt64,
    uint r64,
    uint lane,
    uint c4_base_w2,
    uint b2_base_w2,
    threadgroup P3W2PersistTg<SLOTS_CAP>& tg)
{
    const uint e = td.expert_id;
    const uint r0 = td.row_start;
    const uint rows = td.rows;
    const device uint4* Hq_dev = reinterpret_cast<const device uint4*>(A.hq_ptr) + size_t(r0) * 288u;
    const device uint* W2      = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);

    float acc[MAX_C];
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < MAX_C; ++r) acc[r] = 0.0f;

    for (uint kt = 0u; kt < kC4W2_64Kt; ++kt) {
        uint sc_bits;
        const device uint4* wp;
        if (MODE == 0) {
            const device uint* tp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kC4TileU32s;
            sc_bits = (tp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu;
            wp = reinterpret_cast<const device uint4*>(tp + 32u);
        } else {
            const uint sup = kt >> 1, sub = kt & 1u;
            const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
            sc_bits = (((sp[r64 >> 1] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
            wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
        }

        if (MAX_C == 1u || rows == 1u) {
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < 4u; ++g) {
                const uint ku = kt * 16u + g * 4u;
                const float d0 = dot_fp4_group32_raw(wp[g * 64u + r64], Hq_dev[ku], Hq_dev[ku + 1u], Hq_dev[ku + 2u], Hq_dev[ku + 3u]);
                if (MODE == 0) {
                    acc[0] += scale_fp4_dot_safe<FAST_SC>(d0, c4_base_w2 + ((sc_bits >> (4u * g)) & 0xFu));
                } else {
                    acc[0] += scale_fp4_b2_offset_exact(d0, (sc_bits >> (2u * g)) & 3u, b2_base_w2);
                }
            }
        } else {
            for (uint g = 0u; g < 4u; ++g) {
                const uint ku = kt * 16u + g * 4u;
                const uint4 wv = wp[g * 64u + r64];
                float d[MAX_C];
                #pragma clang loop unroll(full)
                for (uint r = 0u; r < MAX_C; ++r) d[r] = 0.0f;
                #pragma clang loop unroll(full)
                for (int u = 0; u < 4; ++u) {
                    const uint p = (u == 0) ? wv.x : ((u == 1) ? wv.y : ((u == 2) ? wv.z : wv.w));
                    const float2 f0 = float2(as_type<half2>(((p & 0x00080008u) << 12) | ((p & 0x00070007u) << 9)));
                    const uint q1 = p >> 4;  const float2 f1 = float2(as_type<half2>(((q1 & 0x00080008u) << 12) | ((q1 & 0x00070007u) << 9)));
                    const uint q2 = p >> 8;  const float2 f2 = float2(as_type<half2>(((q2 & 0x00080008u) << 12) | ((q2 & 0x00070007u) << 9)));
                    const uint q3 = p >> 12; const float2 f3 = float2(as_type<half2>(((q3 & 0x00080008u) << 12) | ((q3 & 0x00070007u) << 9)));
                    for (uint r = 0u; r < MAX_C; ++r) {
                        if (r < rows) {
                            const uint4 hv = Hq_dev[size_t(r) * 288u + ku + uint(u)];
                            const float4 a0 = float4(as_type<bfloat4>(hv.xy));
                            const float4 a1 = float4(as_type<bfloat4>(hv.zw));
                            d[r] = fma(a0.x, f0.x, fma(a0.y, f1.x, fma(a0.z, f2.x, fma(a0.w, f3.x, d[r]))));
                            d[r] = fma(a1.x, f0.y, fma(a1.y, f1.y, fma(a1.z, f2.y, fma(a1.w, f3.y, d[r]))));
                        }
                    }
                }
                if (MODE == 0) {
                    const uint sc_u8 = c4_base_w2 + ((sc_bits >> (4u * g)) & 0xFu);
                    for (uint r = 0u; r < MAX_C; ++r) {
                        if (r < rows) acc[r] += scale_fp4_dot_safe<FAST_SC>(d[r], sc_u8);
                    }
                } else {
                    const uint d2 = (sc_bits >> (2u * g)) & 3u;
                    for (uint r = 0u; r < MAX_C; ++r) {
                        if (r < rows) acc[r] += scale_fp4_b2_offset_exact(d[r], d2, b2_base_w2);
                    }
                }
            }
        }
    }

    if (MODE == 1 && A.w2_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
        const uint nt_id = e * kC4W2_64Nt + nt64;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            const device uint* base_e = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
            const uint rg = e * kDim + nt64 * 64u + r64;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2, g = kg & 3u, sup = kt >> 1, sub = kt & 1u;
                const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                const uint ku = kg * 4u;
                const uint4 wv = wp[g * 64u + r64];
                for (uint r = 0u; r < MAX_C; ++r) {
                    if (r < rows) {
                        const device uint4* hr = Hq_dev + size_t(r) * 288u + ku;
                        acc[r] = apply_b2_delta_base(acc[r], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base_w2);
                    }
                }
            }
        }
    }

    for (uint r = 0u; r < MAX_C; ++r) {
        if (r < rows && (r0 + r) < SLOTS_CAP) {
            tg.ys_tg[r0 + r][lane] = bfloat(acc[r]);
        }
    }
}

// 160-TG Persistent W2 + Fused Combine (zero Y_sorted, zero combine launch, 1 barrier total after W13!)
//   KIND == 1 (mr1_only): zero-union rows==1 only, M<=16 (6,144 B ys_tg)
//   KIND == 2 (mixed_c4): descending Mr4->Mr2->Mr1, M<=8, EXACT 3,072 B ys_tg
//   KIND == 3 (mixed_c8): Wave-0-gated Hybrid-D descending Bm16/Bm8->Mr4->Mr2->Mr1, M<=16, EXACT 6,144 B ys_tg
template <int MODE, bool FAST_SC, int KIND>
static inline void exec_w2_persist(
    constant P3MoeDispatchArgs& A,
    uint tgid, uint sg_id, uint lane,
    threadgroup P3W2PersistTg<(KIND == 2) ? 48u : 96u>& tg)
{
    constexpr uint kSlotsCap = (KIND == 2) ? 48u : 96u;
    constexpr uint kMaxC     = (KIND == 1) ? 1u  : ((KIND == 2) ? 4u : 8u);
    const uint nt32 = tgid;
    const uint nt64 = nt32 >> 1;
    const uint r64  = ((nt32 & 1u) << 5u) + lane;
    const uint d_idx = nt32 * 32u + lane;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint b2_base_w2 = resolve_b2_scale_base_u(c4_base_w2);
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);

    const device uint* ind = reinterpret_cast<const device uint*>(A.indirect_args_ptr);
    const device uint* bo  = reinterpret_cast<const device uint*>(A.indirect_args_ptr + kP3BucketOffByteOff);
    if (bo[kP3BucketOffPersistKindIdx] != uint(KIND)) return;
    const device TileDesc* pool = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr);

    // Build descending bucket schedule strictly from packed tiles_pool offsets
    uint b_list[6];
    uint n_b = 0u;
    if (KIND == 1) {
        b_list[n_b++] = kP3BucketMr1;
    } else if (KIND == 2) {
        b_list[n_b++] = kP3BucketMr4;
        b_list[n_b++] = kP3BucketMr2;
        b_list[n_b++] = kP3BucketMr1;
    } else {
        b_list[n_b++] = kP3BucketBm16Fast;
        b_list[n_b++] = kP3BucketBm16Std;
        b_list[n_b++] = kP3BucketBm8;
        b_list[n_b++] = kP3BucketMr4;
        b_list[n_b++] = kP3BucketMr2;
        b_list[n_b++] = kP3BucketMr1;
    }

    uint total_tiles = 0u;
    for (uint i = 0u; i < n_b; ++i) total_tiles += ind[b_list[i] * 3u + 1u];

    for (uint ti = sg_id; ti < total_tiles; ti += 8u) {
        uint rem = ti;
        for (uint i = 0u; i < n_b; ++i) {
            const uint b = b_list[i];
            const uint cnt = ind[b * 3u + 1u];
            if (rem < cnt) {
                const TileDesc td = pool[bo[b] + rem];
                p3_w2_persist_tile<MODE, FAST_SC, kMaxC, kSlotsCap>(
                    A, td, nt64, r64, lane, c4_base_w2, b2_base_w2, tg);
                break;
            }
            rem -= cnt;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Combine epilogue in exact deterministic order j=0..topk-1, THEN shared_out-last!
    const device uint* inv = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    const device bfloat* sh = reinterpret_cast<const device bfloat*>(A.shared_out_ptr);
    device bfloat* out_bf = reinterpret_cast<device bfloat*>(A.out_ptr);
    const bool add_sh = ((A.flags & kP3FlagAddSharedOut) != 0u) && (A.shared_out_ptr != 0ull);

    for (uint row = sg_id; row < A.B; row += 8u) {
        float s = 0.0f;
        for (uint j = 0u; j < topk; ++j) {
            const uint pos = inv[row * topk + j];
            if (pos != ~0u && pos < kSlotsCap) {
                s += float(tg.ys_tg[pos][lane]);
            }
        }
        if (add_sh) {
            s += float(sh[size_t(row) * kDim + d_idx]);
        }
        out_bf[size_t(row) * kDim + d_idx] = bfloat(s);
    }
}


// --- MR2 (8-SG W13 / 6-SG W2) instantiations ---
#define P3_DEF_MR2(SUFFIX, MODE, FAST_SC, OUT_FP32) \
kernel void p3_w13_mr2_##SUFFIX(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup P3W13Mr2Tg tg; exec_w13_mr2<MODE, FAST_SC, OUT_FP32>(A, tgid, sg, lane, tg); } \
kernel void p3_w2_mr2_##SUFFIX(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup P3W2Mr2DualHalfTg tg; exec_w2_mr2_dualhalf<MODE, FAST_SC, OUT_FP32>(A, tgid, sg, lane, tg); }
P3_DEF_MR2(c4,          0, true,  false)
P3_DEF_MR2(b2,          1, true,  false)
P3_DEF_MR2(c4_ext,      0, false, false)
P3_DEF_MR2(c4_fp32,     0, true,  true)
P3_DEF_MR2(b2_fp32,     1, true,  true)
P3_DEF_MR2(c4_ext_fp32, 0, false, true)

// --- 160-TG W2_persist instantiations ---
#define P3_DEF_W2_PERSIST(SUFFIX, MODE, FAST_SC) \
kernel void p3_w2_persist_mr1_only_##SUFFIX(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup P3W2PersistTg<96u> tg; exec_w2_persist<MODE, FAST_SC, 1>(A, tgid, sg, lane, tg); } \
kernel void p3_w2_persist_mixed_c4_##SUFFIX(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup P3W2PersistTg<48u> tg; static_assert(sizeof(tg) == 3072u, "mixed_c4 ys_tg must be 3072 B"); exec_w2_persist<MODE, FAST_SC, 2>(A, tgid, sg, lane, tg); } \
kernel void p3_w2_persist_mixed_c8_##SUFFIX(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup P3W2PersistTg<96u> tg; static_assert(sizeof(tg) == 6144u, "mixed_c8 ys_tg must be 6144 B"); exec_w2_persist<MODE, FAST_SC, 3>(A, tgid, sg, lane, tg); }

P3_DEF_W2_PERSIST(c4,     0, true)
P3_DEF_W2_PERSIST(b2,     1, true)
P3_DEF_W2_PERSIST(c4_ext, 0, false)


// --- Specialized NAX bucket macro for explicit names (BM8, BM64_tail) ---
#define P3_DEF_W13_NAX_NAMED(NAME, BM, BID, NSG, BK_OVR, POOL_F32) \
kernel void p3_w13_nax_c4_##NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w13_nax<BM, BID, 0, NSG, true, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_ext_##NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w13_nax<BM, BID, 0, NSG, false, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_##NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w13_nax<BM, BID, 1, NSG, true, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_##NAME##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w13_nax<BM, BID, 0, NSG, true, true, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_c4_ext_##NAME##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w13_nax<BM, BID, 0, NSG, false, true, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w13_nax_b2_##NAME##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w13_nax<BM, BID, 1, NSG, true, true, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); }

#define P3_DEF_W2_NAX_NAMED(NAME, BM, BID, NSG, BK_OVR, POOL_F32) \
kernel void p3_w2_nax_c4_##NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w2_nax<BM, BID, 0, NSG, true, false, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_##NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w2_nax<BM, BID, 0, NSG, false, false, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_##NAME(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w2_nax<BM, BID, 1, NSG, true, false, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_##NAME##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w2_nax<BM, BID, 0, NSG, true, true, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_c4_ext_##NAME##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w2_nax<BM, BID, 0, NSG, false, true, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); } \
kernel void p3_w2_nax_b2_##NAME##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup float tg_pool[POOL_F32]; exec_w2_nax<BM, BID, 1, NSG, true, true, false, false, BK_OVR>(A, tgid, tid, sg, lane, tg_pool); }

P3_DEF_W13_NAX_NAMED(8,       8,  kP3BucketBm8,       4, 32, 2048)
P3_DEF_W13_NAX_NAMED(64_tail, 64, kP3BucketBm64Tail,  8, 64, 4096)
P3_DEF_W2_NAX_NAMED(8,       8,  kP3BucketBm8,       4, 32, 2048)
P3_DEF_W2_NAX_NAMED(64_tail, 64, kP3BucketBm64Tail,  8, 64, 4096)


// ============================================================================
// UP2-P3 ADDITIVE EXTENSION HELPERS & KERNELS (D3_bf2/bf4, BM8, 32_BK32, tail64_nsg8, 2xBN64, bf16xi8, scan32, combine+mHC)
// ============================================================================
// Exact FP4 E2M1 -> int8_t scaled by 2^(d_shift + 1), d_shift in [0..3]: max |q| = 12 * 8 = 96 <= 127.
// Verified 128/128 (nib, d) triples exact (-0.0 -> 0). Recover with hoist = 2^(scale_base - 128).
static inline int8_t decode_fp4_nib_to_i8(uint nib, uint d_shift) {
    constexpr uint kMagTable = (12u << 28) | (8u << 24) | (6u << 20) | (4u << 16)
                             | (3u << 12)  | (2u << 8)  | (1u << 4)  | 0u;
    const int mag = int((kMagTable >> ((nib & 7u) * 4u)) & 0xFu) << d_shift;
    return int8_t((nib & 8u) ? -mag : mag);
}


static inline uint up2_resolve_b2_base_w13(uint packed_base) {
    const uint b = v41_unpack_c4_base_w13(packed_base);
    return (b >= kP3B2MinExpBase && b <= kP3B2MaxExpBase) ? b : v41_p3_unpack_b2_base_w1(packed_base);
}

static inline uint up2_resolve_b2_base_w2(uint packed_base) {
    const uint b = v41_unpack_c4_base_w2(packed_base);
    return (b >= kP3B2MinExpBase && b <= kP3B2MaxExpBase) ? b : v41_p3_unpack_b2_base_w2(packed_base);
}

[[maybe_unused]] static inline float scale_fp4_dot_b2_safe(float d_raw, uint sc_u8) {
    return (sc_u8 <= kP3B2FastScaleDotMaxBase)
        ? scale_fp4_dot_safe<true>(d_raw, sc_u8)
        : scale_fp4_dot_safe<false>(d_raw, sc_u8);
}

static inline void zero_counts_32_if_requested(
    constant P3MoeExtArgs& E,
    uint gid)
{
    if ((E.ext_flags & kP3ExtFlagZeroCounts32) != 0u && E.counts_32_ptr != 0ull && gid < kP3Counts32Experts) {
        device uint4* c4 = reinterpret_cast<device uint4*>(E.counts_32_ptr) + gid * 8u;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) c4[k] = uint4(0u);
    }
}
static inline void p3_count_expert_tiles(
    uint c, bool use_bm8, bool use_tail64,
    thread uint (&nb)[5], thread uint (&ext_nb)[2])
{
    for (uint i = 0u; i < 5u; ++i) nb[i] = 0u;
    ext_nb[0] = 0u;
    ext_nb[1] = 0u;
    if (c == 0u) return;
    if (c <= 4u) {
        nb[0] = 1u;
        return;
    }
    uint rem = c;
    while (rem > 0u) {
        if (use_tail64 && rem > 64u) {
            ext_nb[kP3ExtSlotBm64Tail64]++;
            rem -= min(rem, 128u);
        } else if (rem > 48u) {
            nb[4]++;
            rem -= min(rem, 64u);
        } else if (rem > 32u) {
            nb[3]++;
            rem = 0u;
        } else if (rem > 16u) {
            nb[2]++;
            rem = 0u;
        } else if (use_bm8 && rem <= 8u) {
            ext_nb[kP3ExtSlotBm8]++;
            rem = 0u;
        } else {
            nb[1]++;
            rem = 0u;
        }
    }
}

static inline void p3_emit_expert_tiles(
    uint e, uint c, uint row_off, bool use_bm8, bool use_tail64,
    uint stride, uint ext_stride,
    const thread uint (&boff)[5], const thread uint (&ext_boff)[2],
    device TileDesc* tiles_base, device TileDesc* ext_tiles_base)
{
    if (c == 0u) return;
    if (c <= 4u) {
        if (boff[0] < stride) {
            TileDesc td;
            td.expert_id = uint16_t(e);
            td.rows      = uint16_t(c);
            td.nt_idx    = 0u;
            td.bm_mode   = 0u;
            td.row_start = row_off;
            td._pad      = 0u;
            tiles_base[0u * stride + boff[0]] = td;
        }
        return;
    }
    uint rem = c;
    uint p = row_off;
    uint cur_b[5] = {boff[0], boff[1], boff[2], boff[3], boff[4]};
    uint cur_e[2] = {ext_boff[0], ext_boff[1]};
    while (rem > 0u) {
        if (use_tail64 && rem > 64u) {
            const uint tk = min(rem, 128u);
            if (ext_tiles_base != nullptr && cur_e[kP3ExtSlotBm64Tail64] < ext_stride) {
                TileDesc td;
                td.expert_id = uint16_t(e);
                td.rows      = uint16_t(tk); // Guaranteed 65 <= tk <= 128!
                td.nt_idx    = 0u;
                td.bm_mode   = uint16_t(kP3NumBuckets + kP3ExtSlotBm64Tail64);
                td.row_start = p;
                td._pad      = 0u;
                ext_tiles_base[kP3ExtSlotBm64Tail64 * ext_stride + cur_e[kP3ExtSlotBm64Tail64]] = td;
            }
            cur_e[kP3ExtSlotBm64Tail64]++;
            p += tk;
            rem -= tk;
        } else if (use_bm8 && rem <= 8u) {
            const uint tk = rem;
            if (ext_tiles_base != nullptr && cur_e[kP3ExtSlotBm8] < ext_stride) {
                TileDesc td;
                td.expert_id = uint16_t(e);
                td.rows      = uint16_t(tk); // 5 <= tk <= 8
                td.nt_idx    = 0u;
                td.bm_mode   = uint16_t(kP3NumBuckets + kP3ExtSlotBm8);
                td.row_start = p;
                td._pad      = 0u;
                ext_tiles_base[kP3ExtSlotBm8 * ext_stride + cur_e[kP3ExtSlotBm8]] = td;
            }
            cur_e[kP3ExtSlotBm8]++;
            p += tk;
            rem -= tk;
        } else {
            uint b_idx, tk;
            if (rem > 48u)      { b_idx = 4u; tk = min(rem, 64u); }
            else if (rem > 32u) { b_idx = 3u; tk = rem; }
            else if (rem > 16u) { b_idx = 2u; tk = rem; }
            else                { b_idx = 1u; tk = rem; }
            if (cur_b[b_idx] < stride) {
                TileDesc td;
                td.expert_id = uint16_t(e);
                td.rows      = uint16_t(tk);
                td.nt_idx    = 0u;
                td.bm_mode   = uint16_t(b_idx);
                td.row_start = p;
                td._pad      = 0u;
                tiles_base[b_idx * stride + cur_b[b_idx]] = td;
            }
            cur_b[b_idx]++;
            p += tk;
            rem -= tk;
        }
    }
}

static inline void p3_write_all_indirect_args(
    constant P3MoeDispatchArgs& A,
    constant P3MoeExtArgs& E,
    const thread uint (&bucket_totals)[5],
    const thread uint (&ext_totals)[2])
{
    device uint* ind = reinterpret_cast<device uint*>(A.indirect_args_ptr);
    for (uint i = 0u; i < kP3NumIndirectSlots * kP3IndirectStrideU32; ++i) {
        ind[i] = 0u;
    }
    device uint* eind = (E.ext_ind_ptr != 0ull) ? reinterpret_cast<device uint*>(E.ext_ind_ptr) : nullptr;
    if (eind != nullptr) {
        for (uint i = 0u; i < kP3ExtNumIndirectSlots * kP3IndirectStrideU32; ++i) {
            eind[i] = 0u;
        }
    }
    const bool allow_2bn64 = (eind != nullptr) && ((E.ext_flags & kP3ExtFlagEnable2Bn64) != 0u);
    const uint min_nt_b    = (E.two_bn64_min_nt_b > 0u) ? E.two_bn64_min_nt_b : kP3TwoBn64MinNtBDefault;

    for (uint b = 0u; b < 5u; ++b) {
        const uint nt_b = min(bucket_totals[b], A.bucket_tile_stride);
        if (nt_b == 0u) continue;
        // Dynamic nt_b >= 4 gate: route BM32/48/64 to 2x(BN=64) @ BK=64 (grid_x = 36 W13 / 40 W2)!
        if (allow_2bn64 && b >= 2u && nt_b >= min_nt_b) {
            const uint es = kP3ExtSlotBm32_2bn64 + (b - 2u);
            eind[es * 3u + 0u] = kC4W13Nt >> 1u;     // 36
            eind[es * 3u + 1u] = nt_b;
            eind[es * 3u + 2u] = 1u;
            eind[(kP3ExtW2IndBase + es) * 3u + 0u] = kC4W2_64Nt >> 1u; // 40
            eind[(kP3ExtW2IndBase + es) * 3u + 1u] = nt_b;
            eind[(kP3ExtW2IndBase + es) * 3u + 2u] = 1u;
        } else {
            ind[(0u + b) * 3u + 0u] = kC4W13Nt;      // 72
            ind[(0u + b) * 3u + 1u] = nt_b;
            ind[(0u + b) * 3u + 2u] = 1u;
            ind[(kP3W2IndBase + b) * 3u + 0u] = kC4W2_64Nt; // 80
            ind[(kP3W2IndBase + b) * 3u + 1u] = nt_b;
            ind[(kP3W2IndBase + b) * 3u + 2u] = 1u;
        }
    }
    if (eind != nullptr) {
        for (uint s = 0u; s < 2u; ++s) {
            const uint nt_b = min(ext_totals[s], E.ext_tile_stride);
            if (nt_b == 0u) continue;
            eind[s * 3u + 0u] = kC4W13Nt;
            eind[s * 3u + 1u] = nt_b;
            eind[s * 3u + 2u] = 1u;
            eind[(kP3ExtW2IndBase + s) * 3u + 0u] = kC4W2_64Nt;
            eind[(kP3ExtW2IndBase + s) * 3u + 1u] = nt_b;
            eind[(kP3ExtW2IndBase + s) * 3u + 2u] = 1u;
        }
    }
}

// Single 384-thread TG (12 simdgroups) builds:

kernel void p3_moe_hist_32tg_counts32(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant P3MoeExtArgs&      E [[buffer(1)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_hist[384];
    atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint chunk = (A.M_slots + 31u) >> 5u;
    const uint beg   = tgid * chunk;
    const uint end   = min(beg + chunk, A.M_slots);
    const device uint* topk_ids = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    for (uint i = beg + tid; i < end; i += 384u) {
        const uint e = topk_ids[i];
        if (e < A.num_experts && e < 384u) {
            atomic_fetch_add_explicit(&tg_hist[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* counts_32 = reinterpret_cast<device uint*>(E.counts_32_ptr);
    counts_32[tid * 32u + tgid] = atomic_load_explicit(&tg_hist[tid], memory_order_relaxed);
}

// UP2-P3 Fixed 32-TG scan_scatter_gather_x_32tg (Grid=(32,1,1), TG=(384,1,1)):
// Fixes ALL 4 D4 Wheel P2 bugs:
//   1) ALL 384 threads perform TG atomic scatter (NO serial `tid==0` loop!)
//   2) Stores `i / topk` (token id) + `rw_sorted` + `inv_order` (sentinel ~0u on OOB)
//   3) Warp-cooperative 640 x uint4 coalesced X_sorted copy for c > 4 experts
//   4) TG0 emits ALL core + ext TileDescs and ALL indirect triples (incl. dynamic nt_b >= 4 2xBN64!)
//   5) ZERO dead tg_off[384] array; reads single 48 KiB counts_32 via 8 x uint4 (128 B cacheline)!
kernel void p3_moe_scan_scatter_gather_x_32tg(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant P3MoeExtArgs&      E [[buffer(1)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint my_cursors[384];
    threadgroup uint        tg_total_e[384];
    threadgroup uint        sg_sums[12];
    threadgroup uint        sg_offs[12];
    threadgroup uint        bucket_totals[5];
    threadgroup uint        ext_totals[2];

    const device uint4* crow = reinterpret_cast<const device uint4*>(E.counts_32_ptr) + tid * 8u;
    uint total_e = 0u;
    uint prefix_before_me = 0u;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < 8u; ++g) {
        const uint4 v = crow[g];
        const uint b = g * 4u;
        total_e += (v.x + v.y) + (v.z + v.w);
        prefix_before_me += ((b + 0u < tgid) ? v.x : 0u)
                          + ((b + 1u < tgid) ? v.y : 0u)
                          + ((b + 2u < tgid) ? v.z : 0u)
                          + ((b + 3u < tgid) ? v.w : 0u);
    }
    const uint c = (tid < A.num_experts) ? total_e : 0u;
    tg_total_e[tid] = c;

    const uint sg_pref = simd_prefix_exclusive_sum(c);
    if (lane == 31u) sg_sums[sg_id] = sg_pref + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const uint ex = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
        if (lane < 12u) sg_offs[lane] = ex;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint global_off = sg_offs[sg_id] + sg_pref;

    atomic_store_explicit(&my_cursors[tid], global_off + prefix_before_me, memory_order_relaxed);

    if (tgid == 0u) {
        if (tid < A.num_experts) {
            reinterpret_cast<device uint*>(A.expert_counts_ptr)[tid]  = c;
            reinterpret_cast<device uint*>(A.expert_offsets_ptr)[tid] = global_off;
            reinterpret_cast<device uint*>(A.expert_cursor_ptr)[tid]  = global_off;
        }
        const bool use_bm8    = (E.ext_tiles_ptr != 0ull) && ((E.ext_flags & kP3ExtFlagEnableBm8) != 0u);
        const bool use_tail64 = (E.ext_tiles_ptr != 0ull) && ((E.ext_flags & kP3ExtFlagEnableBm64Tail64) != 0u);
        uint nb[5], ext_nb[2];
        p3_count_expert_tiles(c, use_bm8, use_tail64, nb, ext_nb);

        uint boff[5];
        #pragma clang loop unroll(full)
        for (uint b = 0u; b < 5u; ++b) {
            const uint sp = simd_prefix_exclusive_sum(nb[b]);
            if (lane == 31u) sg_sums[sg_id] = sp + nb[b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
                if (lane < 12u) {
                    sg_offs[lane] = p;
                    if (lane == 11u) bucket_totals[b] = p + sg_sums[11u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            boff[b] = sg_offs[sg_id] + sp;
        }
        uint ext_boff[2];
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 2u; ++s) {
            const uint sp = simd_prefix_exclusive_sum(ext_nb[s]);
            if (lane == 31u) sg_sums[sg_id] = sp + ext_nb[s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const uint p = simd_prefix_exclusive_sum((lane < 12u) ? sg_sums[lane] : 0u);
                if (lane < 12u) {
                    sg_offs[lane] = p;
                    if (lane == 11u) ext_totals[s] = p + sg_sums[11u];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ext_boff[s] = sg_offs[sg_id] + sp;
        }

        device TileDesc* tiles_base     = reinterpret_cast<device TileDesc*>(A.tiles_bucket_ptr);
        device TileDesc* ext_tiles_base = (E.ext_tiles_ptr != 0ull)
            ? reinterpret_cast<device TileDesc*>(E.ext_tiles_ptr) : nullptr;
        p3_emit_expert_tiles(
            tid, c, global_off, use_bm8, use_tail64,
            A.bucket_tile_stride, E.ext_tile_stride,
            boff, ext_boff, tiles_base, ext_tiles_base);

        if (tid == 0u) {
            uint bt_loc[5], et_loc[2];
            for (uint b = 0u; b < 5u; ++b) bt_loc[b] = bucket_totals[b];
            for (uint s = 0u; s < 2u; ++s) et_loc[s] = ext_totals[s];
            p3_write_all_indirect_args(A, E, bt_loc, et_loc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ALL 384 threads scatter + warp-cooperative 640 x uint4 X_sorted copy for c > 4 experts!
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const device uint* topk_ids      = reinterpret_cast<const device uint*>(A.topk_ids_ptr);
    const device float* topk_weights = reinterpret_cast<const device float*>(A.topk_weights_ptr);
    device uint* tok_sorted          = reinterpret_cast<device uint*>(A.tok_sorted_ptr);
    device float* rw_sorted          = reinterpret_cast<device float*>(A.rw_sorted_ptr);
    device uint* inv_order           = reinterpret_cast<device uint*>(A.inv_order_ptr);
    const device uint4* X_in         = reinterpret_cast<const device uint4*>(A.x_ptr);
    device uint4* X_sorted           = reinterpret_cast<device uint4*>(A.x_sorted_ptr);

    const uint chunk = (A.M_slots + 31u) >> 5u;
    const uint beg   = tgid * chunk;
    const uint end   = min(beg + chunk, A.M_slots);
    for (uint base = beg; base < end; base += 384u) {
        const uint i = base + tid;
        uint copy_pos = ~0u;
        uint copy_tok = 0u;
        if (i < end) {
            const uint e = topk_ids[i];
            if (e >= A.num_experts || e >= 384u) {
                inv_order[i] = ~0u;
            } else {
                const uint pos = atomic_fetch_add_explicit(&my_cursors[e], 1u, memory_order_relaxed);
                const uint tok = i / topk;
                tok_sorted[pos] = tok;
                rw_sorted[pos]  = topk_weights[i];
                inv_order[i]    = pos;
                if (tg_total_e[e] > 4u) {
                    copy_pos = pos;
                    copy_tok = tok;
                }
            }
        }
        // Warp-cooperative 640 x uint4 copy (20 coalesced 512 B bursts across 32 lanes, zero extra TGMem!)
        uint mask = uint(simd_vote::vote_t(simd_ballot(copy_pos != ~0u)));
        while (mask != 0u) {
            const uint src_lane = ctz(mask);
            mask &= (mask - 1u);
            const uint dst_p = simd_shuffle(copy_pos, src_lane);
            const uint src_t = simd_shuffle(copy_tok, src_lane);
            const device uint4* sp = X_in + size_t(src_t) * 640u;
            device uint4* dp       = X_sorted + size_t(dst_p) * 640u;
            #pragma clang loop unroll(enable)
            for (uint q = lane; q < 640u; q += 32u) {
                dp[q] = sp[q];
            }
        }
    }
}

static inline float4 p3_combine_topk_prefetched(
    constant P3MoeDispatchArgs& A,
    uint row,
    uint d4)
{
    const uint topk = v41_unpack_moe_topk(A.c4_exp_base);
    const device bfloat4* ys = reinterpret_cast<const device bfloat4*>(A.y_sorted_ptr);
    const device uint* inv   = reinterpret_cast<const device uint*>(A.inv_order_ptr);
    float4 s = float4(0.0f);
    if (topk == 6u) {
        const uint base_i = row * 6u;
        const uint p0 = inv[base_i + 0u];
        const uint p1 = inv[base_i + 1u];
        const uint p2 = inv[base_i + 2u];
        const uint p3 = inv[base_i + 3u];
        const uint p4 = inv[base_i + 4u];
        const uint p5 = inv[base_i + 5u];
        // Issue all 6 loads upfront before FP32 reduction in strict deterministic y0..y5 order!
        const bfloat4 zero4 = bfloat4(bfloat(0.0f));
        const bfloat4 v0 = (p0 != ~0u) ? ys[size_t(p0) * 1280u + d4] : zero4;
        const bfloat4 v1 = (p1 != ~0u) ? ys[size_t(p1) * 1280u + d4] : zero4;
        const bfloat4 v2 = (p2 != ~0u) ? ys[size_t(p2) * 1280u + d4] : zero4;
        const bfloat4 v3 = (p3 != ~0u) ? ys[size_t(p3) * 1280u + d4] : zero4;
        const bfloat4 v4 = (p4 != ~0u) ? ys[size_t(p4) * 1280u + d4] : zero4;
        const bfloat4 v5 = (p5 != ~0u) ? ys[size_t(p5) * 1280u + d4] : zero4;
        s = (((((float4(v0) + float4(v1)) + float4(v2)) + float4(v3)) + float4(v4)) + float4(v5));
    } else {
        for (uint j = 0u; j < topk; ++j) {
            const uint pos = inv[row * topk + j];
            if (pos != ~0u) {
                s += float4(ys[size_t(pos) * 1280u + d4]);
            }
        }
    }
    if ((A.flags & kP3FlagAddSharedOut) != 0u && A.shared_out_ptr != 0ull) {
        const device bfloat4* sh4 = reinterpret_cast<const device bfloat4*>(A.shared_out_ptr);
        s += float4(sh4[size_t(row) * 1280u + d4]);
    }
    return s;
}

kernel void p3_moe_combine_top6_mhc_post_only(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant P3MoeExtArgs&      E [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    zero_counts_32_if_requested(E, gid);
    constexpr uint D = kDim;
    constexpr uint D_VEC4 = D >> 2u; // 1280
    const uint total = A.B * D_VEC4;
    if (gid >= total) return;
    const uint row = gid / D_VEC4;
    const uint d4  = gid - row * D_VEC4;
    const uint d_vec = d4 << 2u;

    const float4 acc = p3_combine_topk_prefetched(A, row, d4);
    const bfloat4 acc_bf = bfloat4(acc);
    if ((E.ext_flags & kP3ExtFlagWriteSubOut) != 0u && A.out_ptr != 0ull) {
        reinterpret_cast<device bfloat4*>(A.out_ptr)[gid] = acc_bf;
    }
    const float4 sv = float4(acc_bf); // Explicit CED-safe BF16 round-trip boundary!

    const device bfloat* h_old   = reinterpret_cast<const device bfloat*>(E.h_old_ptr);
    const device float*  post_in = reinterpret_cast<const device float*>(E.post_in_ptr);
    const device float*  comb_in = reinterpret_cast<const device float*>(E.comb_in_ptr);
    device bfloat*       h_new   = reinterpret_cast<device bfloat*>(E.h_new_ptr);
    const size_t h_off = size_t(row) * 4ul * size_t(D) + size_t(d_vec);

    const float4 res0 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 0ul * size_t(D)));
    const float4 res1 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 1ul * size_t(D)));
    const float4 res2 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 2ul * size_t(D)));
    const float4 res3 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 3ul * size_t(D)));

    #pragma clang loop unroll(full)
    for (uint s = 0u; s < 4u; ++s) {
        float4 sm = float4(0.0f);
        sm = fma(float4(comb_in[row * 16u + 0u * 4u + s]), res0, sm);
        sm = fma(float4(comb_in[row * 16u + 1u * 4u + s]), res1, sm);
        sm = fma(float4(comb_in[row * 16u + 2u * 4u + s]), res2, sm);
        sm = fma(float4(comb_in[row * 16u + 3u * 4u + s]), res3, sm);
        *reinterpret_cast<device bfloat4*>(h_new + h_off + size_t(s) * size_t(D)) =
            bfloat4(float4(post_in[row * 4u + s]) * sv + sm);
    }
}

// UP2-P3 / D4-P3 Fused Combine + mHC_post_ffn + hc_pre + RMSNorm + optional group-32 act_quant_bf16
// (ready for direct wiring on 34..38L deferred layers once UP2-P5 integrates D4-P3; zero p8 edit!).
// Grid: (B, 1, 1), TG: (256, 1, 1), TGMem: 10,272 B (bfloat h_pre_tg[5120] + float sg_sq[8]).
kernel void p3_moe_combine_top6_mhc_norm_only_batched(
    constant P3MoeDispatchArgs& A [[buffer(0)]],
    constant P3MoeExtArgs&      E [[buffer(1)]],
    uint row   [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint gid = row * 256u + tid;
    zero_counts_32_if_requested(E, gid);
    if (row >= A.B) return;

    constexpr uint D = kDim;
    constexpr uint D_VEC4 = D >> 2u; // 1280
    threadgroup bfloat h_pre_tg[kDim];
    threadgroup float  sg_sq[8];

    const device bfloat* h_old   = reinterpret_cast<const device bfloat*>(E.h_old_ptr);
    const device float*  post_in = reinterpret_cast<const device float*>(E.post_in_ptr);
    const device float*  comb_in = reinterpret_cast<const device float*>(E.comb_in_ptr);
    const device float*  pre_in  = reinterpret_cast<const device float*>(E.pre_in_ptr);
    const device bfloat* norm_w  = reinterpret_cast<const device bfloat*>(E.norm_w_ptr);
    device bfloat*       h_new   = reinterpret_cast<device bfloat*>(E.h_new_ptr);
    const bool need_x   = ((E.mhc_flags & 1u) != 0u) && (E.x_out_ptr != 0ull);
    const bool do_quant = ((E.mhc_flags & 2u) != 0u) && (E.xq_out_ptr != 0ull);

    const float p0 = pre_in[row * 4u + 0u];
    const float p1 = pre_in[row * 4u + 1u];
    const float p2 = pre_in[row * 4u + 2u];
    const float p3 = pre_in[row * 4u + 3u];
    const float ps0 = post_in[row * 4u + 0u];
    const float ps1 = post_in[row * 4u + 1u];
    const float ps2 = post_in[row * 4u + 2u];
    const float ps3 = post_in[row * 4u + 3u];
    const float4 ps_v[4] = {float4(ps0), float4(ps1), float4(ps2), float4(ps3)};
    const float pr_v[4]  = {p0, p1, p2, p3};

    float sum_sq = 0.0f;
    for (uint d4 = tid; d4 < D_VEC4; d4 += 256u) {
        const uint d_vec = d4 << 2u;
        const size_t h_off = size_t(row) * 4ul * size_t(D) + size_t(d_vec);
        const float4 acc = p3_combine_topk_prefetched(A, row, d4);
        const bfloat4 acc_bf = bfloat4(acc);
        if ((E.ext_flags & kP3ExtFlagWriteSubOut) != 0u && A.out_ptr != 0ull) {
            reinterpret_cast<device bfloat4*>(A.out_ptr)[size_t(row) * D_VEC4 + d4] = acc_bf;
        }
        const float4 sv = float4(acc_bf); // Explicit CED-safe BF16 round-trip boundary!

        const float4 res0 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 0ul * size_t(D)));
        const float4 res1 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 1ul * size_t(D)));
        const float4 res2 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 2ul * size_t(D)));
        const float4 res3 = float4(*reinterpret_cast<const device bfloat4*>(h_old + h_off + 3ul * size_t(D)));

        float4 hp = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < 4u; ++s) {
            float4 sm = float4(0.0f);
            sm = fma(float4(comb_in[row * 16u + 0u * 4u + s]), res0, sm);
            sm = fma(float4(comb_in[row * 16u + 1u * 4u + s]), res1, sm);
            sm = fma(float4(comb_in[row * 16u + 2u * 4u + s]), res2, sm);
            sm = fma(float4(comb_in[row * 16u + 3u * 4u + s]), res3, sm);
            const bfloat4 hn_bf = bfloat4(ps_v[s] * sv + sm);
            *reinterpret_cast<device bfloat4*>(h_new + h_off + size_t(s) * size_t(D)) = hn_bf;
            hp = fma(float4(pr_v[s]), float4(hn_bf), hp);
        }
        const bfloat4 hp_bf = bfloat4(hp);
        *reinterpret_cast<threadgroup bfloat4*>(h_pre_tg + d_vec) = hp_bf;
        const float4 hpf = float4(hp_bf);
        sum_sq += dot(hpf, hpf);
    }

    const float sg_val = simd_sum(sum_sq);
    if (lane == 0u) sg_sq[sg_id] = sg_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = (sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3])
                       + (sg_sq[4] + sg_sq[5] + sg_sq[6] + sg_sq[7]);
    const float inv_rms = metal::rsqrt(tot_sq * (1.0f / float(D)) + E.norm_eps);

    device bfloat* x_out  = reinterpret_cast<device bfloat*>(E.x_out_ptr);
    device bfloat* xq_out = reinterpret_cast<device bfloat*>(E.xq_out_ptr);
    // Exact 1 contiguous 32-element group per SIMD so simd_max(abs(xv)) matches act_quant_bf16!
    for (uint g = sg_id; g < (D >> 5u); g += 8u) {
        const uint d = g * 32u + lane;
        const float xv = float(h_pre_tg[d]) * inv_rms * float(norm_w[d]);
        if (need_x) {
            x_out[size_t(row) * size_t(D) + d] = bfloat(xv);
        }
        if (do_quant) {
            const float sc_aq = act_scale_fn(max(simd_max(abs(xv)), 1e-4f));
            xq_out[size_t(row) * size_t(D) + d] = act_quant_bf16(xv, sc_aq);
        }
    }
}

// Shuffles my1 and my3 separately before select(..., lane < 16u) so lanes 0..15 NEVER pull W3!
static inline void d3_store_pair_bf2(
    ushort u1_0, ushort u1_1,
    ushort u3_0, ushort u3_1,
    uint k0, uint lane,
    threadgroup uint* wd_u32)
{
    const bool even = ((lane & 1u) == 0u);
    const ushort s1_0 = simd_shuffle_xor(u1_0, ushort(1u));
    const ushort s1_1 = simd_shuffle_xor(u1_1, ushort(1u));
    const uint my1 = even
        ? (uint(u1_0) | (uint(s1_0) << 16u))
        : (uint(s1_1) | (uint(u1_1) << 16u));
    const ushort s3_0 = simd_shuffle_xor(u3_0, ushort(1u));
    const ushort s3_1 = simd_shuffle_xor(u3_1, ushort(1u));
    const uint my3 = even
        ? (uint(u3_0) | (uint(s3_0) << 16u))
        : (uint(s3_1) | (uint(u3_1) << 16u));
    const ushort src_even = ushort((lane & 15u) << 1u);
    const ushort src_odd  = ushort(src_even | 1u);
    const uint t1_0 = simd_shuffle(my1, src_even);
    const uint t3_0 = simd_shuffle(my3, src_even);
    const uint t1_1 = simd_shuffle(my1, src_odd);
    const uint t3_1 = simd_shuffle(my3, src_odd);
    const bool lo_half = (lane < 16u);
    wd_u32[(k0 + 0u) * 32u + lane] = select(t3_0, t1_0, lo_half);
    wd_u32[(k0 + 1u) * 32u + lane] = select(t3_1, t1_1, lo_half);
}

// D3_bf4: 16x bfloat4 (uint2) store across 2 k-rows per 32-lane store (64 TG txns/step,
// 1-way on 32x4B 16-lane phase, 2-way theoretical min on 32-lane single-phase).
static inline void d3_store_pair_bf4(
    ushort u1_0, ushort u1_1,
    ushort u3_0, ushort u3_1,
    uint k0, uint lane,
    threadgroup uint2* wd_u2)
{
    const bool even = ((lane & 1u) == 0u);
    const ushort s1_0 = simd_shuffle_xor(u1_0, ushort(1u));
    const ushort s1_1 = simd_shuffle_xor(u1_1, ushort(1u));
    const uint my1 = even
        ? (uint(u1_0) | (uint(s1_0) << 16u))
        : (uint(s1_1) | (uint(u1_1) << 16u));
    const ushort s3_0 = simd_shuffle_xor(u3_0, ushort(1u));
    const ushort s3_1 = simd_shuffle_xor(u3_1, ushort(1u));
    const uint my3 = even
        ? (uint(u3_0) | (uint(s3_0) << 16u))
        : (uint(s3_1) | (uint(u3_1) << 16u));
    const uint q_col   = lane & 7u;
    const uint row_sel = (lane >> 4u) & 1u;
    const bool is_hi   = ((lane & 8u) != 0u);
    const ushort src_a = ushort((q_col << 2u) | row_sel);
    const ushort src_b = ushort(src_a | 2u);
    const uint a1 = simd_shuffle(my1, src_a);
    const uint b1 = simd_shuffle(my1, src_b);
    const uint a3 = simd_shuffle(my3, src_a);
    const uint b3 = simd_shuffle(my3, src_b);
    wd_u2[(k0 + row_sel) * 16u + (lane & 15u)] = is_hi ? uint2(a3, b3) : uint2(a1, b1);
}

// Helper: store 8 decoded bfloat values (bfloat4 a,b) x 2 halves via D3_bf2 or D3_bf4
template <bool USE_BF4>
static inline void d3_store_x8_pair(
    bfloat4 w1_a, bfloat4 w1_b,
    bfloat4 w3_a, bfloat4 w3_b,
    uint k_base, uint lane,
    threadgroup bfloat* Wdst)
{
    if (USE_BF4) {
        threadgroup uint2* wd2 = reinterpret_cast<threadgroup uint2*>(Wdst);
        d3_store_pair_bf4(as_type<ushort>(w1_a.x), as_type<ushort>(w1_a.y), as_type<ushort>(w3_a.x), as_type<ushort>(w3_a.y), k_base + 0u, lane, wd2);
        d3_store_pair_bf4(as_type<ushort>(w1_a.z), as_type<ushort>(w1_a.w), as_type<ushort>(w3_a.z), as_type<ushort>(w3_a.w), k_base + 2u, lane, wd2);
        d3_store_pair_bf4(as_type<ushort>(w1_b.x), as_type<ushort>(w1_b.y), as_type<ushort>(w3_b.x), as_type<ushort>(w3_b.y), k_base + 4u, lane, wd2);
        d3_store_pair_bf4(as_type<ushort>(w1_b.z), as_type<ushort>(w1_b.w), as_type<ushort>(w3_b.z), as_type<ushort>(w3_b.w), k_base + 6u, lane, wd2);
    } else {
        threadgroup uint* wd = reinterpret_cast<threadgroup uint*>(Wdst);
        d3_store_pair_bf2(as_type<ushort>(w1_a.x), as_type<ushort>(w1_a.y), as_type<ushort>(w3_a.x), as_type<ushort>(w3_a.y), k_base + 0u, lane, wd);
        d3_store_pair_bf2(as_type<ushort>(w1_a.z), as_type<ushort>(w1_a.w), as_type<ushort>(w3_a.z), as_type<ushort>(w3_a.w), k_base + 2u, lane, wd);
        d3_store_pair_bf2(as_type<ushort>(w1_b.x), as_type<ushort>(w1_b.y), as_type<ushort>(w3_b.x), as_type<ushort>(w3_b.y), k_base + 4u, lane, wd);
        d3_store_pair_bf2(as_type<ushort>(w1_b.z), as_type<ushort>(w1_b.w), as_type<ushort>(w3_b.z), as_type<ushort>(w3_b.w), k_base + 6u, lane, wd);
    }
}

// D3_bf2 / D3_bf4 W13 BK=64 loader: 2x512 B uint4 W1+W3 (100% CL eff), 1-way 0-conflict, parameterized base!
// Supports NSG=4 (sg=0,1 load all 4 u words) and NSG=8 (sg=0..3 split 2 u words each for 2x TG fill!).
template <int MODE, int NSG, bool FAST_SC, bool USE_BF4>
static inline void load_w13_bk64_d3(
    const device uint* W13, uint e, uint nt, uint step,
    uint c4_base, uint b2_base,
    uint sg_id, uint lane,
    threadgroup bfloat* Wdst)
{
    constexpr uint kActiveSgs = (NSG >= 8) ? 4u : 2u;
    if (sg_id >= kActiveSgs) return;
    const uint kt   = step >> 1u;
    const uint g_l  = sg_id & 1u;
    const uint g    = (step & 1u) * 2u + g_l;
    const uint u_lo = (NSG >= 8) ? ((sg_id >> 1u) * 2u) : 0u;
    const uint u_hi = (NSG >= 8) ? (u_lo + 2u) : 4u;

    uint s1_u8, s3_u8;
    uint4 w1v, w3v;
    if (MODE == 0) {
        const device uint* tp = W13 + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kC4TileU32s;
        const uint sc1 = (tp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc3 = (tp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s1_u8 = c4_base + ((sc1 >> (4u * g)) & 0xFu);
        s3_u8 = c4_base + ((sc3 >> (4u * g)) & 0xFu);
        w1v = reinterpret_cast<const device uint4*>(tp + 32u)[g * 32u + lane];
        w3v = reinterpret_cast<const device uint4*>(tp + 544u)[g * 32u + lane];
    } else {
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
        const uint sc1 = (sp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc3 = (sp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s1_u8 = b2_base + ((sc1 >> (sub * 8u + g * 2u)) & 3u);
        s3_u8 = b2_base + ((sc3 >> (sub * 8u + g * 2u)) & 3u);
        const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
        w1v = wp[g * 32u + lane];
        w3v = wp[128u + g * 32u + lane];
    }

    constexpr bool kFast = (MODE == 1) || FAST_SC;
    const uint k0 = g_l * 32u;
    for (uint u = u_lo; u < u_hi; ++u) {
        bfloat4 a0, a1, b0, b1;
        decode_fp4_x8_vec_safe<kFast>(w1v[u], s1_u8, a0, a1);
        decode_fp4_x8_vec_safe<kFast>(w3v[u], s3_u8, b0, b1);
        d3_store_x8_pair<USE_BF4>(a0, a1, b0, b1, k0 + u * 8u, lane, Wdst);
    }
}

// Splitless W2 BK=64 D3_bf2 / D3_bf4 loader: contiguous 1,024 B uint4 (CLs [0..7]), ZERO is_w3 branch!
template <int MODE, int NSG, bool FAST_SC, bool USE_BF4>
static inline void load_w2_bk64_d3(
    const device uint* W2, uint e, uint nt64, uint step,
    uint c4_base, uint b2_base,
    uint sg_id, uint lane,
    threadgroup bfloat* Wdst)
{
    constexpr uint kActiveSgs = (NSG >= 8) ? 4u : 2u;
    if (sg_id >= kActiveSgs) return;
    const uint kt   = step >> 1u;
    const uint g_l  = sg_id & 1u;
    const uint g    = (step & 1u) * 2u + g_l;
    const uint u_lo = (NSG >= 8) ? ((sg_id >> 1u) * 2u) : 0u;
    const uint u_hi = (NSG >= 8) ? (u_lo + 2u) : 4u;

    uint s_lo, s_hi;
    uint4 wlo, whi;
    if (MODE == 0) {
        const device uint* tp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kC4TileU32s;
        const uint sc_lo = (tp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc_hi = (tp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s_lo = c4_base + ((sc_lo >> (4u * g)) & 0xFu);
        s_hi = c4_base + ((sc_hi >> (4u * g)) & 0xFu);
        const device uint4* wp = reinterpret_cast<const device uint4*>(tp + 32u);
        wlo = wp[g * 64u + lane];
        whi = wp[g * 64u + 32u + lane];
    } else {
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
        const uint sc_lo = (sp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc_hi = (sp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s_lo = b2_base + ((sc_lo >> (sub * 8u + g * 2u)) & 3u);
        s_hi = b2_base + ((sc_hi >> (sub * 8u + g * 2u)) & 3u);
        const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
        wlo = wp[g * 64u + lane];
        whi = wp[g * 64u + 32u + lane];
    }

    constexpr bool kFast = (MODE == 1) || FAST_SC;
    const uint k0 = g_l * 32u;
    for (uint u = u_lo; u < u_hi; ++u) {
        bfloat4 a0, a1, b0, b1;
        decode_fp4_x8_vec_safe<kFast>(wlo[u], s_lo, a0, a1);
        decode_fp4_x8_vec_safe<kFast>(whi[u], s_hi, b0, b1);
        d3_store_x8_pair<USE_BF4>(a0, a1, b0, b1, k0 + u * 8u, lane, Wdst);
    }
}

// D3_bf2 BK=32 loader (for BM=8/16/32 BK=32 ping-pong: exact 8,192 B union, 160 loop bars W13 / 72 W2!).
// sg=0 loads u=0,1 (k=0..15) and sg=1 loads u=2,3 (k=16..31) from the SAME 4 cache lines concurrently!
template <int MODE, bool FAST_SC>
static inline void load_w13_bk32_d3(
    const device uint* W13, uint e, uint nt, uint step,
    uint c4_base, uint b2_base,
    uint sg_id, uint lane,
    threadgroup bfloat* Wdst)
{
    if (sg_id >= 2u) return;
    const uint kt = step >> 2u;
    const uint g  = step & 3u;
    uint s1_u8, s3_u8;
    uint2 w1v, w3v;
    if (MODE == 0) {
        const device uint* tp = W13 + ((size_t(e) * kC4W13Nt + nt) * kC4W13Kt + kt) * kC4TileU32s;
        const uint sc1 = (tp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc3 = (tp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s1_u8 = c4_base + ((sc1 >> (4u * g)) & 0xFu);
        s3_u8 = c4_base + ((sc3 >> (4u * g)) & 0xFu);
        w1v = reinterpret_cast<const device uint2*>(tp + 32u)[(g * 32u + lane) * 2u + sg_id];
        w3v = reinterpret_cast<const device uint2*>(tp + 544u)[(g * 32u + lane) * 2u + sg_id];
    } else {
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
        const uint sc1 = (sp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc3 = (sp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s1_u8 = b2_base + ((sc1 >> (sub * 8u + g * 2u)) & 3u);
        s3_u8 = b2_base + ((sc3 >> (sub * 8u + g * 2u)) & 3u);
        const device uint2* wp = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u);
        w1v = wp[(g * 32u + lane) * 2u + sg_id];
        w3v = wp[(128u + g * 32u + lane) * 2u + sg_id];
    }
    constexpr bool kFast = (MODE == 1) || FAST_SC;
    const uint k0 = sg_id * 16u;
    bfloat4 a0, a1, b0, b1;
    decode_fp4_x8_vec_safe<kFast>(w1v.x, s1_u8, a0, a1);
    decode_fp4_x8_vec_safe<kFast>(w3v.x, s3_u8, b0, b1);
    d3_store_x8_pair<false>(a0, a1, b0, b1, k0 + 0u, lane, Wdst);
    decode_fp4_x8_vec_safe<kFast>(w1v.y, s1_u8, a0, a1);
    decode_fp4_x8_vec_safe<kFast>(w3v.y, s3_u8, b0, b1);
    d3_store_x8_pair<false>(a0, a1, b0, b1, k0 + 8u, lane, Wdst);
}

template <int MODE, bool FAST_SC>
static inline void load_w2_bk32_d3(
    const device uint* W2, uint e, uint nt64, uint step,
    uint c4_base, uint b2_base,
    uint sg_id, uint lane,
    threadgroup bfloat* Wdst)
{
    if (sg_id >= 2u) return;
    const uint kt = step >> 2u;
    const uint g  = step & 3u;
    uint s_lo, s_hi;
    uint2 wlo, whi;
    if (MODE == 0) {
        const device uint* tp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kC4W2_64Kt + kt) * kC4TileU32s;
        const uint sc_lo = (tp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc_hi = (tp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s_lo = c4_base + ((sc_lo >> (4u * g)) & 0xFu);
        s_hi = c4_base + ((sc_hi >> (4u * g)) & 0xFu);
        const device uint2* wp = reinterpret_cast<const device uint2*>(tp + 32u);
        wlo = wp[(g * 64u + lane) * 2u + sg_id];
        whi = wp[(g * 64u + 32u + lane) * 2u + sg_id];
    } else {
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
        const uint sc_lo = (sp[lane >> 1u] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        const uint sc_hi = (sp[16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
        s_lo = b2_base + ((sc_lo >> (sub * 8u + g * 2u)) & 3u);
        s_hi = b2_base + ((sc_hi >> (sub * 8u + g * 2u)) & 3u);
        const device uint2* wp = reinterpret_cast<const device uint2*>(sp + 32u + sub * 1024u);
        wlo = wp[(g * 64u + lane) * 2u + sg_id];
        whi = wp[(g * 64u + 32u + lane) * 2u + sg_id];
    }
    constexpr bool kFast = (MODE == 1) || FAST_SC;
    const uint k0 = sg_id * 16u;
    bfloat4 a0, a1, b0, b1;
    decode_fp4_x8_vec_safe<kFast>(wlo.x, s_lo, a0, a1);
    decode_fp4_x8_vec_safe<kFast>(whi.x, s_hi, b0, b1);
    d3_store_x8_pair<false>(a0, a1, b0, b1, k0 + 0u, lane, Wdst);
    decode_fp4_x8_vec_safe<kFast>(wlo.y, s_lo, a0, a1);
    decode_fp4_x8_vec_safe<kFast>(whi.y, s_hi, b0, b1);
    d3_store_x8_pair<false>(a0, a1, b0, b1, k0 + 8u, lane, Wdst);
}

// Helper: shared W13 Post-K-Loop 14S2 delta correction + SwiGLU/act_quant epilogue
template <int NSG, bool OUT_FP32>
static inline void p3_w13_epilogue_apply_delta_and_store(
    constant P3MoeDispatchArgs& A,
    uint e, uint nt, uint r0, uint rows, uint b2_base_w13,
    uint sg_id, uint lane,
    bool do_b2_esc,
    threadgroup float* stage)
{
    if (do_b2_esc && A.w13_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
        const uint nt_id = e * kC4W13Nt + nt;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            const device uint4* Xu4   = reinterpret_cast<const device uint4*>(A.x_sorted_ptr);
            const device uint* base_e = reinterpret_cast<const device uint*>(A.w13_tiles_ptr)
                + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;

            const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
            const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    stage[r * 64u + lane] = apply_b2_delta(stage[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base_w13);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* xr = Xu4 + size_t(r0 + r) * 640u + kg * 4u;
                    stage[r * 64u + 32u + lane] = apply_b2_delta(stage[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base_w13);
                }
            }
        }
    }

    if (OUT_FP32) {
        device float* H_fp32 = reinterpret_cast<device float*>(A.hq_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + nt * 32u + lane]             = stage[r * 64u + lane];
            H_fp32[size_t(r0 + r) * (2u * kMoeInter) + kMoeInter + nt * 32u + lane] = stage[r * 64u + 32u + lane];
        }
    } else {
        const device float* rws = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
        device bfloat* Hq       = reinterpret_cast<device bfloat*>(A.hq_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            const float h = exact_swiglu_weighted(stage[r * 64u + lane], stage[r * 64u + 32u + lane], rws[r0 + r], A.swiglu_limit);
            const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
        }
    }
}

template <int NSG, bool OUT_FP32>
static inline void p3_w2_epilogue_apply_delta_and_store(
    constant P3MoeDispatchArgs& A,
    uint e, uint nt64, uint r0, uint rows, uint b2_base_w2,
    uint sg_id, uint lane,
    bool do_b2_esc,
    threadgroup float* stage)
{
    if (do_b2_esc && A.w2_b2_csr_ptr != 0ull) {
        const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
        const uint nt_id = e * kC4W2_64Nt + nt64;
        uint csr_magic = 0u;
        if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
            const device uint4* Hqu4  = reinterpret_cast<const device uint4*>(A.hq_ptr);
            const device uint* base_e = reinterpret_cast<const device uint*>(A.w2_tiles_ptr)
                + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;

            const uint r_lo = e * kDim + nt64 * 64u + lane;
            const uint r_hi = e * kDim + nt64 * 64u + 32u + lane;
            uint i0 = 0u, i1 = 0u;
            const device ushort* row_val = nullptr;
            b2_row_escape_range(csr_base, csr_magic, e, r_lo, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                    stage[r * 64u + lane] = apply_b2_delta(stage[r * 64u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base_w2);
                }
            }
            b2_row_escape_range(csr_base, csr_magic, e, r_hi, i0, i1, row_val);
            for (uint i = i0; i < i1; ++i) {
                const ushort ev = row_val[i];
                const uint kg = ev & 0xFFu;
                const uchar sc_true = uchar(ev >> 8u);
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + 32u + lane];
                for (uint r = sg_id; r < rows; r += uint(NSG)) {
                    const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                    stage[r * 64u + 32u + lane] = apply_b2_delta(stage[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base_w2);
                }
            }
        }
    }

    if (OUT_FP32) {
        device float* Y_fp32 = reinterpret_cast<device float*>(A.y_sorted_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = stage[r * 64u + lane];
            Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = stage[r * 64u + 32u + lane];
        }
    } else {
        device bfloat* Y_sorted = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = bfloat(stage[r * 64u + lane]);
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = bfloat(stage[r * 64u + 32u + lane]);
        }
    }
}

// Unified 1xBN64 NAX W13 (supports BM in {8, 16, 32, 48, 64}, BK in {32, 64}, D3_bf2/D3_bf4,
// exact 8,192 B / 16,384 B threadgroup union, lvalue slices, parameterized base!).
template <int BM, int BK, int BUCKET_ID, int MODE, int NSG, bool FAST_SC = true, bool OUT_FP32 = false, bool USE_BF4 = false>
static inline void exec_w13_nax_bk(
    constant P3MoeDispatchArgs& A,
    const device TileDesc* tiles_pool,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup bfloat* Ws0, threadgroup bfloat* Ws1, threadgroup float* stage)
{
    constexpr int BN = 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const TileDesc td = tiles_pool[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint b2_base_w13 = up2_resolve_b2_base_w13(A.c4_exp_base);

    device bfloat* X_sorted = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13  = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kDim / uint(BK);
    if constexpr (BK == 32) {
        load_w13_bk32_d3<MODE, FAST_SC>(W13, e, nt, 0u, c4_base_w13, b2_base_w13, sg_id, lane, Ws0);
    } else {
        load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt, 0u, c4_base_w13, b2_base_w13, sg_id, lane, Ws0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            threadgroup bfloat* Wnxt = (buf == 0) ? Ws1 : Ws0;
            if constexpr (BK == 32) {
                load_w13_bk32_d3<MODE, FAST_SC>(W13, e, nt, s + 1u, c4_base_w13, b2_base_w13, sg_id, lane, Wnxt);
            } else {
                load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt, s + 1u, c4_base_w13, b2_base_w13, sg_id, lane, Wnxt);
            }
        }
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    p3_w13_epilogue_apply_delta_and_store<NSG, OUT_FP32>(
        A, e, nt, r0, rows, b2_base_w13, sg_id, lane, (MODE == 1), stage);
    (void)BUCKET_ID;
}

template <int BM, int BK, int BUCKET_ID, int MODE, int NSG, bool FAST_SC = true, bool OUT_FP32 = false, bool USE_BF4 = false>
static inline void exec_w2_nax_bk(
    constant P3MoeDispatchArgs& A,
    const device TileDesc* tiles_pool,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup bfloat* Ws0, threadgroup bfloat* Ws1, threadgroup float* stage)
{
    constexpr int BN = 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const TileDesc td = tiles_pool[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint b2_base_w2 = up2_resolve_b2_base_w2(A.c4_exp_base);

    device bfloat* Hq      = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2  = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kMoeInter / uint(BK);
    if constexpr (BK == 32) {
        load_w2_bk32_d3<MODE, FAST_SC>(W2, e, nt64, 0u, c4_base_w2, b2_base_w2, sg_id, lane, Ws0);
    } else {
        load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt64, 0u, c4_base_w2, b2_base_w2, sg_id, lane, Ws0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            threadgroup bfloat* Wnxt = (buf == 0) ? Ws1 : Ws0;
            if constexpr (BK == 32) {
                load_w2_bk32_d3<MODE, FAST_SC>(W2, e, nt64, s + 1u, c4_base_w2, b2_base_w2, sg_id, lane, Wnxt);
            } else {
                load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt64, s + 1u, c4_base_w2, b2_base_w2, sg_id, lane, Wnxt);
            }
        }
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    p3_w2_epilogue_apply_delta_and_store<NSG, OUT_FP32>(
        A, e, nt64, r0, rows, b2_base_w2, sg_id, lane, (MODE == 1), stage);
    (void)BUCKET_ID;
}

// ----------------------------------------------------------------------------
// BM64_tail64 NSG=8 (c in [65..128], 32 acc regs/thr per tile, EXACT 16,384 B union,
// single 1x weight read, safe M_slots_padded = M_slots+64 >= r0+128, exact SwiGLU+act_quant!)
// ----------------------------------------------------------------------------
template <int MODE, bool FAST_SC = true, bool USE_BF4 = false>
static inline void exec_w13_nax_bm64_tail64_nsg8(
    constant P3MoeDispatchArgs& A,
    constant P3MoeExtArgs& E,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup bfloat* Ws0, threadgroup bfloat* Ws1, threadgroup float* stage)
{
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr)
        + kP3ExtSlotBm64Tail64 * E.ext_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint rows0 = min(rows, 64u);
    const uint rows1 = (rows > 64u) ? (rows - 64u) : 0u;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint b2_base_w13 = up2_resolve_b2_base_w13(A.c4_exp_base);

    device bfloat* X_sorted = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13  = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0_init = tA.slice<BK, BM>(0, int(r0));
    auto sA1_init = tA.slice<BK, BM>(0, int(r0 + 64u));
    auto cT0 = op.template get_destination_cooperative_tensor<decltype(sA0_init), decltype(tB0), float>();
    auto cT1 = op.template get_destination_cooperative_tensor<decltype(sA1_init), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) cT0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) cT1[i] = 0.0f;

    constexpr uint kSteps = kDim / uint(BK); // 80
    load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt, 0u, c4_base_w13, b2_base_w13, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt, s + 1u, c4_base_w13, b2_base_w13, sg_id, lane, (buf == 0) ? Ws1 : Ws0);
        }
        auto sA0 = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        auto sA1 = tA.slice<BK, BM>(int(s * uint(BK)), int(r0 + 64u));
        if (buf == 0) { op.run(sA0, tB0, cT0); op.run(sA1, tB0, cT1); }
        else          { op.run(sA0, tB1, cT0); op.run(sA1, tB1, cT1); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT0.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w13_epilogue_apply_delta_and_store<NSG, false>(A, e, nt, r0, rows0, b2_base_w13, sg_id, lane, (MODE == 1), stage);

    if (rows1 > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT1.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p3_w13_epilogue_apply_delta_and_store<NSG, false>(A, e, nt, r0 + 64u, rows1, b2_base_w13, sg_id, lane, (MODE == 1), stage);
    }
}

template <int MODE, bool FAST_SC = true, bool USE_BF4 = false>
static inline void exec_w2_nax_bm64_tail64_nsg8(
    constant P3MoeDispatchArgs& A,
    constant P3MoeExtArgs& E,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup bfloat* Ws0, threadgroup bfloat* Ws1, threadgroup float* stage)
{
    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr)
        + kP3ExtSlotBm64Tail64 * E.ext_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint rows0 = min(rows, 64u);
    const uint rows1 = (rows > 64u) ? (rows - 64u) : 0u;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint b2_base_w2 = up2_resolve_b2_base_w2(A.c4_exp_base);

    device bfloat* Hq     = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2 = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0_init = tA.slice<BK, BM>(0, int(r0));
    auto sA1_init = tA.slice<BK, BM>(0, int(r0 + 64u));
    auto cT0 = op.template get_destination_cooperative_tensor<decltype(sA0_init), decltype(tB0), float>();
    auto cT1 = op.template get_destination_cooperative_tensor<decltype(sA1_init), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) cT0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) cT1[i] = 0.0f;

    constexpr uint kSteps = kMoeInter / uint(BK); // 36
    load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt64, 0u, c4_base_w2, b2_base_w2, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt64, s + 1u, c4_base_w2, b2_base_w2, sg_id, lane, (buf == 0) ? Ws1 : Ws0);
        }
        auto sA0 = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        auto sA1 = tA.slice<BK, BM>(int(s * uint(BK)), int(r0 + 64u));
        if (buf == 0) { op.run(sA0, tB0, cT0); op.run(sA1, tB0, cT1); }
        else          { op.run(sA0, tB1, cT0); op.run(sA1, tB1, cT1); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT0.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w2_epilogue_apply_delta_and_store<NSG, false>(A, e, nt64, r0, rows0, b2_base_w2, sg_id, lane, (MODE == 1), stage);

    if (rows1 > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cT1.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p3_w2_epilogue_apply_delta_and_store<NSG, false>(A, e, nt64, r0 + 64u, rows1, b2_base_w2, sg_id, lane, (MODE == 1), stage);
    }
}

// ----------------------------------------------------------------------------
// 2x(BN=64) @ BK=64 (160 loop bars W13 / 72 W2, 0 B As_tg, EXACT 16,384 B union,
// dynamic nt_b >= 4 gate, BM=32 NSG=4, BM=48/64 NSG=8 for 0-spill safety!)
// ----------------------------------------------------------------------------
template <int BM, int BUCKET_ID, int MODE, int NSG, bool FAST_SC = true, bool USE_BF4 = false>
static inline void exec_w13_nax_2bn64_bk64(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup bfloat* Ws0, threadgroup bfloat* Ws1, threadgroup float* stage)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
        + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt0 = tgid.x * 2u, nt1 = nt0 + 1u, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w13 = v41_unpack_c4_base_w13(A.c4_exp_base);
    const uint b2_base_w13 = up2_resolve_b2_base_w13(A.c4_exp_base);

    device bfloat* X_sorted = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13  = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto cT1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) cT0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) cT1[i] = 0.0f;

    constexpr uint kSteps = kDim / uint(BK); // 80 steps x 2 bars/step = 160 loop bars/TG!
    load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt0, 0u, c4_base_w13, b2_base_w13, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < kSteps; ++s) {
        load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt1, s, c4_base_w13, b2_base_w13, sg_id, lane, Ws1);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        op.run(sA, tB0, cT0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < kSteps) {
            load_w13_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W13, e, nt0, s + 1u, c4_base_w13, b2_base_w13, sg_id, lane, Ws0);
        }
        op.run(sA, tB1, cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT0.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w13_epilogue_apply_delta_and_store<NSG, false>(A, e, nt0, r0, rows, b2_base_w13, sg_id, lane, (MODE == 1), stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT1.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w13_epilogue_apply_delta_and_store<NSG, false>(A, e, nt1, r0, rows, b2_base_w13, sg_id, lane, (MODE == 1), stage);
}

template <int BM, int BUCKET_ID, int MODE, int NSG, bool FAST_SC = true, bool USE_BF4 = false>
static inline void exec_w2_nax_2bn64_bk64(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup bfloat* Ws0, threadgroup bfloat* Ws1, threadgroup float* stage)
{
    constexpr int BN = 64, BK = 64;
    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
        + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt0 = tgid.x * 2u, nt1 = nt0 + 1u, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint c4_base_w2 = v41_unpack_c4_base_w2(A.c4_exp_base);
    const uint b2_base_w2 = up2_resolve_b2_base_w2(A.c4_exp_base);

    device bfloat* Hq     = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2 = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    auto cT1 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) cT0[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT1.get_capacity(); ++i) cT1[i] = 0.0f;

    constexpr uint kSteps = kMoeInter / uint(BK); // 36 steps x 2 bars/step = 72 loop bars/TG!
    load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt0, 0u, c4_base_w2, b2_base_w2, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < kSteps; ++s) {
        load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt1, s, c4_base_w2, b2_base_w2, sg_id, lane, Ws1);
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        op.run(sA, tB0, cT0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < kSteps) {
            load_w2_bk64_d3<MODE, NSG, FAST_SC, USE_BF4>(W2, e, nt0, s + 1u, c4_base_w2, b2_base_w2, sg_id, lane, Ws0);
        }
        op.run(sA, tB1, cT1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT0.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w2_epilogue_apply_delta_and_store<NSG, false>(A, e, nt0, r0, rows, b2_base_w2, sg_id, lane, (MODE == 1), stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cT1.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w2_epilogue_apply_delta_and_store<NSG, false>(A, e, nt1, r0, rows, b2_base_w2, sg_id, lane, (MODE == 1), stage);
}

// ----------------------------------------------------------------------------
// Wave-0-Gated Track A Lossless bfloat x int8_t -> float NAX (B2 MODE=1 ONLY!)
// EXACT 8,192 B TGMem union (4 TGs/core!) for BM in {32, 48, 64}, BK=64:
//   - 32x64 2-pass FP32 chunked staging via get_multidimensional_index (0 extra device B!)
//   - Option A 14S2 escape: cT *= 2^(b2_base - 128) FIRST, THEN apply_b2_delta(..., b2_base)!
//   - Optional bfloat[64*64] W2 epilogue (exact 8,192 B) when no 14S2 escape exists!
// ----------------------------------------------------------------------------
static inline void load_w13_b2_bk64_i8(
    const device uint* W13, uint e, uint nt, uint step,
    uint sg_id, uint lane,
    threadgroup int8_t* Ws_i8)
{
    const uint kt    = step >> 1u;
    const uint is_w3 = sg_id >> 1u;     // 0=W1, 1=W3 (NSG=4: 4 SGs each load 1 contiguous 512 B uint4!)
    const uint w_hlf = sg_id & 1u;      // 0..1 (k=0..31 / 32..63)
    const uint g     = (step & 1u) * 2u + w_hlf;
    const uint r_loc = is_w3 * 32u + lane;
    const uint sup   = kt >> 1u, sub = kt & 1u;
    const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
    const uint sc16  = (sp[is_w3 * 16u + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu;
    const uint d_sh  = (sc16 >> (sub * 8u + g * 2u)) & 3u;
    const uint4 wv   = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + lane];
    const uint k0    = w_hlf * 32u;
    #pragma clang loop unroll(disable)
    for (uint u = 0u; u < 4u; ++u) {
        const uint p = wv[u];
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 8u; ++j) {
            Ws_i8[(k0 + u * 8u + j) * 64u + r_loc] = decode_fp4_nib_to_i8((p >> (4u * j)) & 0xFu, d_sh);
        }
    }
}

static inline void load_w2_b2_bk64_i8(
    const device uint* W2, uint e, uint nt64, uint step,
    uint sg_id, uint lane,
    threadgroup int8_t* Ws_i8)
{
    const uint kt    = step >> 1u;
    const uint hi32  = sg_id >> 1u;     // 0=low 32 cols, 1=high 32 cols (splitless 512 B uint4!)
    const uint w_hlf = sg_id & 1u;
    const uint g     = (step & 1u) * 2u + w_hlf;
    const uint r_loc = hi32 * 32u + lane;
    const uint sup   = kt >> 1u, sub = kt & 1u;
    const device uint* sp = W2 + ((size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt + sup) * kP3B2TileU32s;
    const uint sc16  = (sp[r_loc >> 1u] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
    const uint d_sh  = (sc16 >> (sub * 8u + g * 2u)) & 3u;
    const uint4 wv   = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
    const uint k0    = w_hlf * 32u;
    #pragma clang loop unroll(disable)
    for (uint u = 0u; u < 4u; ++u) {
        const uint p = wv[u];
        #pragma clang loop unroll(disable)
        for (uint j = 0u; j < 8u; ++j) {
            Ws_i8[(k0 + u * 8u + j) * 64u + r_loc] = decode_fp4_nib_to_i8((p >> (4u * j)) & 0xFu, d_sh);
        }
    }
}

template <int BM, int BUCKET_ID>
static inline void exec_w13_b2_bf16_i8_8k(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup int8_t* Ws0, threadgroup int8_t* Ws1, threadgroup float* stage)
{
    constexpr int BN = 64, BK = 64, NSG = 4;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
        + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint b2_base_w13 = up2_resolve_b2_base_w13(A.c4_exp_base);
    // Exact power-of-2 hoist = 2^(b2_base - 128) -> biased FP32 exp = (b2_base - 1) in [1..248] (ALWAYS normal!)
    const float hoist = as_type<float>((b2_base_w13 - 1u) << 23u);

    device bfloat* X_sorted = reinterpret_cast<device bfloat*>(A.x_sorted_ptr);
    const device uint* W13  = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_sorted, dextents<int, 2>(int(kDim), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup int8_t, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kDim / uint(BK);
    load_w13_b2_bk64_i8(W13, e, nt, 0u, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w13_b2_bk64_i8(W13, e, nt, s + 1u, sg_id, lane, (buf == 0) ? Ws1 : Ws0);
        }
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    // Store cT via native cooperative_tensor store (0 B AGX3 stack spill; <= 16 KiB TGMem!).
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        stage[r * 64u + lane]       *= hoist;
        stage[r * 64u + 32u + lane] *= hoist;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p3_w13_epilogue_apply_delta_and_store<NSG, false>(A, e, nt, r0, rows, b2_base_w13, sg_id, lane, true, stage);
}

template <int BM, int BUCKET_ID, bool BF_STAGE_NO_ESC = false>
static inline void exec_w2_b2_bf16_i8_8k(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup int8_t* Ws0, threadgroup int8_t* Ws1,
    threadgroup float* stage_f32, threadgroup bfloat* stage_bf)
{
    (void)stage_bf;
    constexpr int BN = 64, BK = 64, NSG = 4;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
        + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint b2_base_w2 = up2_resolve_b2_base_w2(A.c4_exp_base);
    const float hoist = as_type<float>((b2_base_w2 - 1u) << 23u);

    device bfloat* Hq     = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2 = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup int8_t, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kMoeInter / uint(BK);
    load_w2_b2_bk64_i8(W2, e, nt64, 0u, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w2_b2_bk64_i8(W2, e, nt64, s + 1u, sg_id, lane, (buf == 0) ? Ws1 : Ws0);
        }
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }

    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage_f32, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool use_bf_stage_fast = false;
    if constexpr (BF_STAGE_NO_ESC) {
        use_bf_stage_fast = true;
        if (A.w2_b2_csr_ptr != 0ull) {
            uint csr_magic = 0u;
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            if (b2_nt_has_escape(csr_base, e * kC4W2_64Nt + nt64, csr_magic)) {
                use_bf_stage_fast = false;
            }
        }
    }
    if (use_bf_stage_fast) {
        device bfloat* Y_sorted = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);
        for (uint r = tid >> 5u; r < rows; r += uint(NSG)) {
            const uint l = tid & 31u;
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + l]       = bfloat(stage_f32[r * 64u + l] * hoist);
            Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + 32u + l] = bfloat(stage_f32[r * 64u + 32u + l] * hoist);
        }
    } else {
        for (uint r = sg_id; r < rows; r += uint(NSG)) {
            stage_f32[r * 64u + lane]       *= hoist;
            stage_f32[r * 64u + 32u + lane] *= hoist;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p3_w2_epilogue_apply_delta_and_store<NSG, false>(A, e, nt64, r0, rows, b2_base_w2, sg_id, lane, true, stage_f32);
    }
}

// Direct device float* store variant for Track A bf16 x int8_t verification (<= 16 KiB TGMem, 0 B spill!)
template <int BM, int BUCKET_ID>
static inline void exec_w2_b2_bf16_i8_dev_f32(
    constant P3MoeDispatchArgs& A,
    uint2 tgid, uint sg_id, uint lane,
    threadgroup int8_t* Ws0, threadgroup int8_t* Ws1,
    threadgroup float* stage_f32)
{
    constexpr int BN = 64, BK = 64, NSG = 4;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
        + BUCKET_ID * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint b2_base_w2 = up2_resolve_b2_base_w2(A.c4_exp_base);
    const float hoist = as_type<float>((b2_base_w2 - 1u) << 23u);

    device bfloat* Hq     = reinterpret_cast<device bfloat*>(A.hq_ptr);
    const device uint* W2 = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    device float* Y_fp32  = reinterpret_cast<device float*>(A.y_sorted_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(Hq, dextents<int, 2>(int(kMoeInter), int(A.M_slots_padded)));
    auto tB0 = tensor<threadgroup int8_t, extents<int, BN, BK>, tensor_inline>(Ws0, extents<int, BN, BK>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BN, BK>, tensor_inline>(Ws1, extents<int, BN, BK>());
    auto sA0 = tA.slice<BK, BM>(0, int(r0));
    auto cT  = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    constexpr uint kSteps = kMoeInter / uint(BK);
    load_w2_b2_bk64_i8(W2, e, nt64, 0u, sg_id, lane, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint s = 0u; s < kSteps; ++s) {
        if (s + 1u < kSteps) {
            load_w2_b2_bk64_i8(W2, e, nt64, s + 1u, sg_id, lane, (buf == 0) ? Ws1 : Ws0);
        }
        auto sA = tA.slice<BK, BM>(int(s * uint(BK)), int(r0));
        if (buf == 0) op.run(sA, tB0, cT); else op.run(sA, tB1, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1;
    }
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(stage_f32, extents<int, BN, BM>());
    cT.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg_id; r < rows; r += uint(NSG)) {
        Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + lane]       = stage_f32[r * 64u + lane] * hoist;
        Y_fp32[size_t(r0 + r) * kDim + nt64 * 64u + 32u + lane] = stage_f32[r * 64u + 32u + lane] * hoist;
    }
}

// ============================================================================
// 6. KERNEL INSTANTIATIONS (CORE + UP2-P3 D3_bf2/bf4, BM8, BM32_BK32,
//    BM64_tail64 NSG=8, 2xBN64@BK=64, & TRACK A bfloat x int8_t -> float)
// ============================================================================

#define P3_UNION_TG(BM, BK) \
    threadgroup union { \
        struct { bfloat Ws0[64 * (BK)]; bfloat Ws1[64 * (BK)]; } w; \
        float stage[(BM) * 64]; \
    } tg; \
    static_assert(sizeof(tg) == ((BK == 32 && BM <= 32) ? 8192u : 16384u), "Exact TGMem union size mismatch!")


#define P3_DEF_NAX_BF4(BM, BID) \
kernel void p3_w13_nax_c4_##BM##_bf4(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, uint(BID)); \
  exec_w13_nax_bk<BM, 64, BID, 0, 4, true, false, true>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w13_nax_b2_##BM##_bf4(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, uint(BID)); \
  exec_w13_nax_bk<BM, 64, BID, 1, 4, true, false, true>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w13_nax_c4_ext_##BM##_bf4(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, uint(BID)); \
  exec_w13_nax_bk<BM, 64, BID, 0, 4, false, false, true>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_c4_##BM##_bf4(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, uint(BID)); \
  exec_w2_nax_bk<BM, 64, BID, 0, 4, true, false, true>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_b2_##BM##_bf4(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, uint(BID)); \
  exec_w2_nax_bk<BM, 64, BID, 1, 4, true, false, true>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_c4_ext_##BM##_bf4(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, uint(BID)); \
  exec_w2_nax_bk<BM, 64, BID, 0, 4, false, false, true>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }

// BM=8 NAX (BK=32 8 KB & BK=64 16 KB, ext_tiles slot kP3ExtSlotBm8)
#define P3_DEF_BM8_NAX(BK) \
kernel void p3_w13_nax_c4_8_bk##BK(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(8, BK); const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr) + kP3ExtSlotBm8 * E.ext_tile_stride; \
  exec_w13_nax_bk<8, BK, 0, 0, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w13_nax_b2_8_bk##BK(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(8, BK); const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr) + kP3ExtSlotBm8 * E.ext_tile_stride; \
  exec_w13_nax_bk<8, BK, 0, 1, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w13_nax_c4_ext_8_bk##BK(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(8, BK); const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr) + kP3ExtSlotBm8 * E.ext_tile_stride; \
  exec_w13_nax_bk<8, BK, 0, 0, 4, false, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_c4_8_bk##BK(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(8, BK); const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr) + kP3ExtSlotBm8 * E.ext_tile_stride; \
  exec_w2_nax_bk<8, BK, 0, 0, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_b2_8_bk##BK(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(8, BK); const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr) + kP3ExtSlotBm8 * E.ext_tile_stride; \
  exec_w2_nax_bk<8, BK, 0, 1, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_c4_ext_8_bk##BK(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(8, BK); const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(E.ext_tiles_ptr) + kP3ExtSlotBm8 * E.ext_tile_stride; \
  exec_w2_nax_bk<8, BK, 0, 0, 4, false, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }

// BM=32 BK=32 (exact 8,192 B union, 4 TGs/core, ping-pong 160 loop bars W13 / 72 W2!)
kernel void p3_w13_nax_c4_32_bk32(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(32, 32); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketBm32);
  exec_w13_nax_bk<32, 32, 2, 0, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w13_nax_b2_32_bk32(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(32, 32); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketBm32);
  exec_w13_nax_bk<32, 32, 2, 1, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w13_nax_c4_ext_32_bk32(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(32, 32); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketBm32);
  exec_w13_nax_bk<32, 32, 2, 0, 4, false, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w2_nax_c4_32_bk32(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(32, 32); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketBm32);
  exec_w2_nax_bk<32, 32, 2, 0, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w2_nax_b2_32_bk32(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(32, 32); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketBm32);
  exec_w2_nax_bk<32, 32, 2, 1, 4, true, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w2_nax_c4_ext_32_bk32(constant P3MoeDispatchArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(32, 32); const device TileDesc* tiles = p3_bucket_tiles_ptr(A, kP3BucketBm32);
  exec_w2_nax_bk<32, 32, 2, 0, 4, false, false, false>(A, tiles, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }

// BM64_tail64 NSG=8 (exact 16,384 B union, 32 acc regs/thr per tile, c in [65..128])
kernel void p3_w13_nax_c4_64_tail64_nsg8(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(64, 64); exec_w13_nax_bm64_tail64_nsg8<0, true, false>(A, E, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w13_nax_b2_64_tail64_nsg8(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(64, 64); exec_w13_nax_bm64_tail64_nsg8<1, true, false>(A, E, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w13_nax_c4_ext_64_tail64_nsg8(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(64, 64); exec_w13_nax_bm64_tail64_nsg8<0, false, false>(A, E, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w2_nax_c4_64_tail64_nsg8(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(64, 64); exec_w2_nax_bm64_tail64_nsg8<0, true, false>(A, E, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w2_nax_b2_64_tail64_nsg8(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(64, 64); exec_w2_nax_bm64_tail64_nsg8<1, true, false>(A, E, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }
kernel void p3_w2_nax_c4_ext_64_tail64_nsg8(constant P3MoeDispatchArgs& A [[buffer(0)]], constant P3MoeExtArgs& E [[buffer(1)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ P3_UNION_TG(64, 64); exec_w2_nax_bm64_tail64_nsg8<0, false, false>(A, E, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }

// 2x(BN=64) @ BK=64 (160 loop bars W13 / 72 W2, 0 B As_tg, dynamic nt_b >= 4 gate)
#define P3_DEF_2BN64(BM, BID, NSG) \
kernel void p3_w13_nax_c4_##BM##_2bn64(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); exec_w13_nax_2bn64_bk64<BM, BID, 0, NSG, true, false>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w13_nax_b2_##BM##_2bn64(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); exec_w13_nax_2bn64_bk64<BM, BID, 1, NSG, true, false>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w13_nax_c4_ext_##BM##_2bn64(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); exec_w13_nax_2bn64_bk64<BM, BID, 0, NSG, false, false>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_c4_##BM##_2bn64(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); exec_w2_nax_2bn64_bk64<BM, BID, 0, NSG, true, false>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_b2_##BM##_2bn64(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); exec_w2_nax_2bn64_bk64<BM, BID, 1, NSG, true, false>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_nax_c4_ext_##BM##_2bn64(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ P3_UNION_TG(BM, 64); exec_w2_nax_2bn64_bk64<BM, BID, 0, NSG, false, false>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); }

// Track A lossless bfloat x int8_t -> float (<= 16 KiB TGMem union, 0 B AGX3 stack spill!)
#define P3_DEF_BF16_I8(BM, BID) \
kernel void p3_w13_b2_bf16_i8_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup union { struct { int8_t Ws0[64 * 64]; int8_t Ws1[64 * 64]; } w; float stage[(BM) * 64]; } tg; \
  static_assert(sizeof(tg) <= 16384u, "Track A bf16 x int8_t must stay <= 16 KiB!"); \
  exec_w13_b2_bf16_i8_8k<BM, BID>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage); } \
kernel void p3_w2_b2_bf16_i8_##BM(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup union { struct { int8_t Ws0[64 * 64]; int8_t Ws1[64 * 64]; } w; float stage_f32[(BM) * 64]; bfloat stage_bf[64 * 64]; } tg; \
  static_assert(sizeof(tg) <= 16384u, "Track A bf16 x int8_t must stay <= 16 KiB!"); \
  exec_w2_b2_bf16_i8_8k<BM, BID, false>(A, tgid, tid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage_f32, tg.stage_bf); } \
kernel void p3_w2_b2_bf16_i8_##BM##_bfstage(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup union { struct { int8_t Ws0[64 * 64]; int8_t Ws1[64 * 64]; } w; float stage_f32[(BM) * 64]; bfloat stage_bf[64 * 64]; } tg; \
  static_assert(sizeof(tg) <= 16384u, "Track A bf16 x int8_t must stay <= 16 KiB!"); \
  exec_w2_b2_bf16_i8_8k<BM, BID, true>(A, tgid, tid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage_f32, tg.stage_bf); } \
kernel void p3_w2_b2_bf16_i8_##BM##_fp32(constant P3MoeDispatchArgs& A [[buffer(0)]], \
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) \
{ threadgroup union { struct { int8_t Ws0[64 * 64]; int8_t Ws1[64 * 64]; } w; float stage_f32[(BM) * 64]; } tg; \
  static_assert(sizeof(tg) <= 16384u, "Track A bf16 x int8_t dev_f32 must stay <= 16 KiB!"); \
  exec_w2_b2_bf16_i8_dev_f32<BM, BID>(A, tgid, sg, lane, tg.w.Ws0, tg.w.Ws1, tg.stage_f32); }

P3_DEF_NAX_BF4(32, kP3BucketBm32)
P3_DEF_NAX_BF4(48, kP3BucketBm48)
P3_DEF_NAX_BF4(64, kP3BucketBm64)

P3_DEF_BM8_NAX(32)
P3_DEF_BM8_NAX(64)

P3_DEF_2BN64(32, kP3BucketBm32, 4)
P3_DEF_2BN64(48, kP3BucketBm48, 8)
P3_DEF_2BN64(64, kP3BucketBm64, 8)

P3_DEF_BF16_I8(32, kP3BucketBm32)
P3_DEF_BF16_I8(48, kP3BucketBm48)
P3_DEF_BF16_I8(64, kP3BucketBm64)


// ============================================================================
// RESTORED UP3 SECTION (UP3-P08 B2-FOLDED INT8 NAX SUITE — 29 KERNELS)
// ============================================================================
// ============================================================================
// 5. UP3-P8: P3 MoE g64+BF16 (+ OPT-IN g128+BF16) B2-FOLDED INT8 NAX SUITE
//    - Exact 2 KiB constant ushort kB2E2M1x2[4][256] LUT (2^d2 * 2 * E2M1 -> int8x2)
//    - 1.03125 B/elem (g64+BF16) — beats g32+UE8M0 & prod E4M3; no FP16 subnormal cliff
//    - NSG=8, hoisted uint32_t row bases, literal f1010_accum_nsg8 (0 num_el/get_c/is_v/fast)
//    - BK=64 dvA (8 KiB) + BK=32 2-sub-step mul+mac tgA (9 KiB) + M_reuse=2 BM=128 (14 KiB)
//    - MR4 reading X_i8 / Hq_i8 directly
//    - Exact per-tensor b2_base (119u or 120u) + L39.W2 sc_true==127u bit-exact FP32 delta
// ============================================================================

constant ushort kB2E2M1x2[4][256] = {
    // d2=0 (scale = 2^0 * 2 * E2M1)
    {
        0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
        0x0100u, 0x0101u, 0x0102u, 0x0103u, 0x0104u, 0x0106u, 0x0108u, 0x010Cu, 0x0100u, 0x01FFu, 0x01FEu, 0x01FDu, 0x01FCu, 0x01FAu, 0x01F8u, 0x01F4u,
        0x0200u, 0x0201u, 0x0202u, 0x0203u, 0x0204u, 0x0206u, 0x0208u, 0x020Cu, 0x0200u, 0x02FFu, 0x02FEu, 0x02FDu, 0x02FCu, 0x02FAu, 0x02F8u, 0x02F4u,
        0x0300u, 0x0301u, 0x0302u, 0x0303u, 0x0304u, 0x0306u, 0x0308u, 0x030Cu, 0x0300u, 0x03FFu, 0x03FEu, 0x03FDu, 0x03FCu, 0x03FAu, 0x03F8u, 0x03F4u,
        0x0400u, 0x0401u, 0x0402u, 0x0403u, 0x0404u, 0x0406u, 0x0408u, 0x040Cu, 0x0400u, 0x04FFu, 0x04FEu, 0x04FDu, 0x04FCu, 0x04FAu, 0x04F8u, 0x04F4u,
        0x0600u, 0x0601u, 0x0602u, 0x0603u, 0x0604u, 0x0606u, 0x0608u, 0x060Cu, 0x0600u, 0x06FFu, 0x06FEu, 0x06FDu, 0x06FCu, 0x06FAu, 0x06F8u, 0x06F4u,
        0x0800u, 0x0801u, 0x0802u, 0x0803u, 0x0804u, 0x0806u, 0x0808u, 0x080Cu, 0x0800u, 0x08FFu, 0x08FEu, 0x08FDu, 0x08FCu, 0x08FAu, 0x08F8u, 0x08F4u,
        0x0C00u, 0x0C01u, 0x0C02u, 0x0C03u, 0x0C04u, 0x0C06u, 0x0C08u, 0x0C0Cu, 0x0C00u, 0x0CFFu, 0x0CFEu, 0x0CFDu, 0x0CFCu, 0x0CFAu, 0x0CF8u, 0x0CF4u,
        0x0000u, 0x0001u, 0x0002u, 0x0003u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0000u, 0x00FFu, 0x00FEu, 0x00FDu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u,
        0xFF00u, 0xFF01u, 0xFF02u, 0xFF03u, 0xFF04u, 0xFF06u, 0xFF08u, 0xFF0Cu, 0xFF00u, 0xFFFFu, 0xFFFEu, 0xFFFDu, 0xFFFCu, 0xFFFAu, 0xFFF8u, 0xFFF4u,
        0xFE00u, 0xFE01u, 0xFE02u, 0xFE03u, 0xFE04u, 0xFE06u, 0xFE08u, 0xFE0Cu, 0xFE00u, 0xFEFFu, 0xFEFEu, 0xFEFDu, 0xFEFCu, 0xFEFAu, 0xFEF8u, 0xFEF4u,
        0xFD00u, 0xFD01u, 0xFD02u, 0xFD03u, 0xFD04u, 0xFD06u, 0xFD08u, 0xFD0Cu, 0xFD00u, 0xFDFFu, 0xFDFEu, 0xFDFDu, 0xFDFCu, 0xFDFAu, 0xFDF8u, 0xFDF4u,
        0xFC00u, 0xFC01u, 0xFC02u, 0xFC03u, 0xFC04u, 0xFC06u, 0xFC08u, 0xFC0Cu, 0xFC00u, 0xFCFFu, 0xFCFEu, 0xFCFDu, 0xFCFCu, 0xFCFAu, 0xFCF8u, 0xFCF4u,
        0xFA00u, 0xFA01u, 0xFA02u, 0xFA03u, 0xFA04u, 0xFA06u, 0xFA08u, 0xFA0Cu, 0xFA00u, 0xFAFFu, 0xFAFEu, 0xFAFDu, 0xFAFCu, 0xFAFAu, 0xFAF8u, 0xFAF4u,
        0xF800u, 0xF801u, 0xF802u, 0xF803u, 0xF804u, 0xF806u, 0xF808u, 0xF80Cu, 0xF800u, 0xF8FFu, 0xF8FEu, 0xF8FDu, 0xF8FCu, 0xF8FAu, 0xF8F8u, 0xF8F4u,
        0xF400u, 0xF401u, 0xF402u, 0xF403u, 0xF404u, 0xF406u, 0xF408u, 0xF40Cu, 0xF400u, 0xF4FFu, 0xF4FEu, 0xF4FDu, 0xF4FCu, 0xF4FAu, 0xF4F8u, 0xF4F4u
    },
    // d2=1 (scale = 2^1 * 2 * E2M1)
    {
        0x0000u, 0x0002u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0000u, 0x00FEu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u,
        0x0200u, 0x0202u, 0x0204u, 0x0206u, 0x0208u, 0x020Cu, 0x0210u, 0x0218u, 0x0200u, 0x02FEu, 0x02FCu, 0x02FAu, 0x02F8u, 0x02F4u, 0x02F0u, 0x02E8u,
        0x0400u, 0x0402u, 0x0404u, 0x0406u, 0x0408u, 0x040Cu, 0x0410u, 0x0418u, 0x0400u, 0x04FEu, 0x04FCu, 0x04FAu, 0x04F8u, 0x04F4u, 0x04F0u, 0x04E8u,
        0x0600u, 0x0602u, 0x0604u, 0x0606u, 0x0608u, 0x060Cu, 0x0610u, 0x0618u, 0x0600u, 0x06FEu, 0x06FCu, 0x06FAu, 0x06F8u, 0x06F4u, 0x06F0u, 0x06E8u,
        0x0800u, 0x0802u, 0x0804u, 0x0806u, 0x0808u, 0x080Cu, 0x0810u, 0x0818u, 0x0800u, 0x08FEu, 0x08FCu, 0x08FAu, 0x08F8u, 0x08F4u, 0x08F0u, 0x08E8u,
        0x0C00u, 0x0C02u, 0x0C04u, 0x0C06u, 0x0C08u, 0x0C0Cu, 0x0C10u, 0x0C18u, 0x0C00u, 0x0CFEu, 0x0CFCu, 0x0CFAu, 0x0CF8u, 0x0CF4u, 0x0CF0u, 0x0CE8u,
        0x1000u, 0x1002u, 0x1004u, 0x1006u, 0x1008u, 0x100Cu, 0x1010u, 0x1018u, 0x1000u, 0x10FEu, 0x10FCu, 0x10FAu, 0x10F8u, 0x10F4u, 0x10F0u, 0x10E8u,
        0x1800u, 0x1802u, 0x1804u, 0x1806u, 0x1808u, 0x180Cu, 0x1810u, 0x1818u, 0x1800u, 0x18FEu, 0x18FCu, 0x18FAu, 0x18F8u, 0x18F4u, 0x18F0u, 0x18E8u,
        0x0000u, 0x0002u, 0x0004u, 0x0006u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0000u, 0x00FEu, 0x00FCu, 0x00FAu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u,
        0xFE00u, 0xFE02u, 0xFE04u, 0xFE06u, 0xFE08u, 0xFE0Cu, 0xFE10u, 0xFE18u, 0xFE00u, 0xFEFEu, 0xFEFCu, 0xFEFAu, 0xFEF8u, 0xFEF4u, 0xFEF0u, 0xFEE8u,
        0xFC00u, 0xFC02u, 0xFC04u, 0xFC06u, 0xFC08u, 0xFC0Cu, 0xFC10u, 0xFC18u, 0xFC00u, 0xFCFEu, 0xFCFCu, 0xFCFAu, 0xFCF8u, 0xFCF4u, 0xFCF0u, 0xFCE8u,
        0xFA00u, 0xFA02u, 0xFA04u, 0xFA06u, 0xFA08u, 0xFA0Cu, 0xFA10u, 0xFA18u, 0xFA00u, 0xFAFEu, 0xFAFCu, 0xFAFAu, 0xFAF8u, 0xFAF4u, 0xFAF0u, 0xFAE8u,
        0xF800u, 0xF802u, 0xF804u, 0xF806u, 0xF808u, 0xF80Cu, 0xF810u, 0xF818u, 0xF800u, 0xF8FEu, 0xF8FCu, 0xF8FAu, 0xF8F8u, 0xF8F4u, 0xF8F0u, 0xF8E8u,
        0xF400u, 0xF402u, 0xF404u, 0xF406u, 0xF408u, 0xF40Cu, 0xF410u, 0xF418u, 0xF400u, 0xF4FEu, 0xF4FCu, 0xF4FAu, 0xF4F8u, 0xF4F4u, 0xF4F0u, 0xF4E8u,
        0xF000u, 0xF002u, 0xF004u, 0xF006u, 0xF008u, 0xF00Cu, 0xF010u, 0xF018u, 0xF000u, 0xF0FEu, 0xF0FCu, 0xF0FAu, 0xF0F8u, 0xF0F4u, 0xF0F0u, 0xF0E8u,
        0xE800u, 0xE802u, 0xE804u, 0xE806u, 0xE808u, 0xE80Cu, 0xE810u, 0xE818u, 0xE800u, 0xE8FEu, 0xE8FCu, 0xE8FAu, 0xE8F8u, 0xE8F4u, 0xE8F0u, 0xE8E8u
    },
    // d2=2 (scale = 2^2 * 2 * E2M1)
    {
        0x0000u, 0x0004u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0000u, 0x00FCu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u,
        0x0400u, 0x0404u, 0x0408u, 0x040Cu, 0x0410u, 0x0418u, 0x0420u, 0x0430u, 0x0400u, 0x04FCu, 0x04F8u, 0x04F4u, 0x04F0u, 0x04E8u, 0x04E0u, 0x04D0u,
        0x0800u, 0x0804u, 0x0808u, 0x080Cu, 0x0810u, 0x0818u, 0x0820u, 0x0830u, 0x0800u, 0x08FCu, 0x08F8u, 0x08F4u, 0x08F0u, 0x08E8u, 0x08E0u, 0x08D0u,
        0x0C00u, 0x0C04u, 0x0C08u, 0x0C0Cu, 0x0C10u, 0x0C18u, 0x0C20u, 0x0C30u, 0x0C00u, 0x0CFCu, 0x0CF8u, 0x0CF4u, 0x0CF0u, 0x0CE8u, 0x0CE0u, 0x0CD0u,
        0x1000u, 0x1004u, 0x1008u, 0x100Cu, 0x1010u, 0x1018u, 0x1020u, 0x1030u, 0x1000u, 0x10FCu, 0x10F8u, 0x10F4u, 0x10F0u, 0x10E8u, 0x10E0u, 0x10D0u,
        0x1800u, 0x1804u, 0x1808u, 0x180Cu, 0x1810u, 0x1818u, 0x1820u, 0x1830u, 0x1800u, 0x18FCu, 0x18F8u, 0x18F4u, 0x18F0u, 0x18E8u, 0x18E0u, 0x18D0u,
        0x2000u, 0x2004u, 0x2008u, 0x200Cu, 0x2010u, 0x2018u, 0x2020u, 0x2030u, 0x2000u, 0x20FCu, 0x20F8u, 0x20F4u, 0x20F0u, 0x20E8u, 0x20E0u, 0x20D0u,
        0x3000u, 0x3004u, 0x3008u, 0x300Cu, 0x3010u, 0x3018u, 0x3020u, 0x3030u, 0x3000u, 0x30FCu, 0x30F8u, 0x30F4u, 0x30F0u, 0x30E8u, 0x30E0u, 0x30D0u,
        0x0000u, 0x0004u, 0x0008u, 0x000Cu, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0000u, 0x00FCu, 0x00F8u, 0x00F4u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u,
        0xFC00u, 0xFC04u, 0xFC08u, 0xFC0Cu, 0xFC10u, 0xFC18u, 0xFC20u, 0xFC30u, 0xFC00u, 0xFCFCu, 0xFCF8u, 0xFCF4u, 0xFCF0u, 0xFCE8u, 0xFCE0u, 0xFCD0u,
        0xF800u, 0xF804u, 0xF808u, 0xF80Cu, 0xF810u, 0xF818u, 0xF820u, 0xF830u, 0xF800u, 0xF8FCu, 0xF8F8u, 0xF8F4u, 0xF8F0u, 0xF8E8u, 0xF8E0u, 0xF8D0u,
        0xF400u, 0xF404u, 0xF408u, 0xF40Cu, 0xF410u, 0xF418u, 0xF420u, 0xF430u, 0xF400u, 0xF4FCu, 0xF4F8u, 0xF4F4u, 0xF4F0u, 0xF4E8u, 0xF4E0u, 0xF4D0u,
        0xF000u, 0xF004u, 0xF008u, 0xF00Cu, 0xF010u, 0xF018u, 0xF020u, 0xF030u, 0xF000u, 0xF0FCu, 0xF0F8u, 0xF0F4u, 0xF0F0u, 0xF0E8u, 0xF0E0u, 0xF0D0u,
        0xE800u, 0xE804u, 0xE808u, 0xE80Cu, 0xE810u, 0xE818u, 0xE820u, 0xE830u, 0xE800u, 0xE8FCu, 0xE8F8u, 0xE8F4u, 0xE8F0u, 0xE8E8u, 0xE8E0u, 0xE8D0u,
        0xE000u, 0xE004u, 0xE008u, 0xE00Cu, 0xE010u, 0xE018u, 0xE020u, 0xE030u, 0xE000u, 0xE0FCu, 0xE0F8u, 0xE0F4u, 0xE0F0u, 0xE0E8u, 0xE0E0u, 0xE0D0u,
        0xD000u, 0xD004u, 0xD008u, 0xD00Cu, 0xD010u, 0xD018u, 0xD020u, 0xD030u, 0xD000u, 0xD0FCu, 0xD0F8u, 0xD0F4u, 0xD0F0u, 0xD0E8u, 0xD0E0u, 0xD0D0u
    },
    // d2=3 (scale = 2^3 * 2 * E2M1)
    {
        0x0000u, 0x0008u, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0040u, 0x0060u, 0x0000u, 0x00F8u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u, 0x00C0u, 0x00A0u,
        0x0800u, 0x0808u, 0x0810u, 0x0818u, 0x0820u, 0x0830u, 0x0840u, 0x0860u, 0x0800u, 0x08F8u, 0x08F0u, 0x08E8u, 0x08E0u, 0x08D0u, 0x08C0u, 0x08A0u,
        0x1000u, 0x1008u, 0x1010u, 0x1018u, 0x1020u, 0x1030u, 0x1040u, 0x1060u, 0x1000u, 0x10F8u, 0x10F0u, 0x10E8u, 0x10E0u, 0x10D0u, 0x10C0u, 0x10A0u,
        0x1800u, 0x1808u, 0x1810u, 0x1818u, 0x1820u, 0x1830u, 0x1840u, 0x1860u, 0x1800u, 0x18F8u, 0x18F0u, 0x18E8u, 0x18E0u, 0x18D0u, 0x18C0u, 0x18A0u,
        0x2000u, 0x2008u, 0x2010u, 0x2018u, 0x2020u, 0x2030u, 0x2040u, 0x2060u, 0x2000u, 0x20F8u, 0x20F0u, 0x20E8u, 0x20E0u, 0x20D0u, 0x20C0u, 0x20A0u,
        0x3000u, 0x3008u, 0x3010u, 0x3018u, 0x3020u, 0x3030u, 0x3040u, 0x3060u, 0x3000u, 0x30F8u, 0x30F0u, 0x30E8u, 0x30E0u, 0x30D0u, 0x30C0u, 0x30A0u,
        0x4000u, 0x4008u, 0x4010u, 0x4018u, 0x4020u, 0x4030u, 0x4040u, 0x4060u, 0x4000u, 0x40F8u, 0x40F0u, 0x40E8u, 0x40E0u, 0x40D0u, 0x40C0u, 0x40A0u,
        0x6000u, 0x6008u, 0x6010u, 0x6018u, 0x6020u, 0x6030u, 0x6040u, 0x6060u, 0x6000u, 0x60F8u, 0x60F0u, 0x60E8u, 0x60E0u, 0x60D0u, 0x60C0u, 0x60A0u,
        0x0000u, 0x0008u, 0x0010u, 0x0018u, 0x0020u, 0x0030u, 0x0040u, 0x0060u, 0x0000u, 0x00F8u, 0x00F0u, 0x00E8u, 0x00E0u, 0x00D0u, 0x00C0u, 0x00A0u,
        0xF800u, 0xF808u, 0xF810u, 0xF818u, 0xF820u, 0xF830u, 0xF840u, 0xF860u, 0xF800u, 0xF8F8u, 0xF8F0u, 0xF8E8u, 0xF8E0u, 0xF8D0u, 0xF8C0u, 0xF8A0u,
        0xF000u, 0xF008u, 0xF010u, 0xF018u, 0xF020u, 0xF030u, 0xF040u, 0xF060u, 0xF000u, 0xF0F8u, 0xF0F0u, 0xF0E8u, 0xF0E0u, 0xF0D0u, 0xF0C0u, 0xF0A0u,
        0xE800u, 0xE808u, 0xE810u, 0xE818u, 0xE820u, 0xE830u, 0xE840u, 0xE860u, 0xE800u, 0xE8F8u, 0xE8F0u, 0xE8E8u, 0xE8E0u, 0xE8D0u, 0xE8C0u, 0xE8A0u,
        0xE000u, 0xE008u, 0xE010u, 0xE018u, 0xE020u, 0xE030u, 0xE040u, 0xE060u, 0xE000u, 0xE0F8u, 0xE0F0u, 0xE0E8u, 0xE0E0u, 0xE0D0u, 0xE0C0u, 0xE0A0u,
        0xD000u, 0xD008u, 0xD010u, 0xD018u, 0xD020u, 0xD030u, 0xD040u, 0xD060u, 0xD000u, 0xD0F8u, 0xD0F0u, 0xD0E8u, 0xD0E0u, 0xD0D0u, 0xD0C0u, 0xD0A0u,
        0xC000u, 0xC008u, 0xC010u, 0xC018u, 0xC020u, 0xC030u, 0xC040u, 0xC060u, 0xC000u, 0xC0F8u, 0xC0F0u, 0xC0E8u, 0xC0E0u, 0xC0D0u, 0xC0C0u, 0xC0A0u,
        0xA000u, 0xA008u, 0xA010u, 0xA018u, 0xA020u, 0xA030u, 0xA040u, 0xA060u, 0xA000u, 0xA0F8u, 0xA0F0u, 0xA0E8u, 0xA0E0u, 0xA0D0u, 0xA0C0u, 0xA0A0u
    }
};

static inline uint32_t decode_b2fold_u16_lut_x4(uint16_t packed2bytes, uint d2) {
    const uint lo = uint(kB2E2M1x2[d2 & 3u][packed2bytes & 0xFFu]);
    const uint hi = uint(kB2E2M1x2[d2 & 3u][packed2bytes >> 8u]);
    return lo | (hi << 16u);
}

// Exact B2-folded INT8 escape delta correction (guards L39.W2 sc_true==127u & sc_true==0 bit-exact!).
// Inline code 0 in kB2E2M1x2 multiplies E2M1 by 2, scaled post-K by w_const = 2^(b2_base - 128),
// so inline contribution equals d_raw * 2^(b2_base - 113). True term uses split-exponent FP32.
static inline float apply_b2_delta_i8(float acc, float d_raw, uchar sc_true, uint b2_base) {
    return apply_b2_delta(acc, d_raw, sc_true, b2_base);
}

// Literal family-1010 unroll for BM=64, BN=64, NSG=8 (16 elems/thr, 2 unique rows/SG-pair).
// ZERO num_elements(), ZERO get_coordinate(), ZERO is_valid_element(), ZERO dynamic phi!
template <typename AccF, typename AccI32>
static inline void p3_f1010_accum_nsg8(thread AccF& cf, thread const AccI32& ci, float s0, float s1) {
    #define P3_F1010_FMA4(BASE, SC) \
        cf[(BASE) + 0] = fma(float(ci[(BASE) + 0]), (SC), cf[(BASE) + 0]); \
        cf[(BASE) + 1] = fma(float(ci[(BASE) + 1]), (SC), cf[(BASE) + 1]); \
        cf[(BASE) + 2] = fma(float(ci[(BASE) + 2]), (SC), cf[(BASE) + 2]); \
        cf[(BASE) + 3] = fma(float(ci[(BASE) + 3]), (SC), cf[(BASE) + 3])
    P3_F1010_FMA4( 0, s0);
    P3_F1010_FMA4( 4, s1);
    P3_F1010_FMA4( 8, s0);
    P3_F1010_FMA4(12, s1);
    #undef P3_F1010_FMA4
}

// Decode 32 B2-packed E2M1 weights (1x uint4 = 32 nibbles) for one 32-elem group into int8_t[32].
static inline void decode_b2_group32_i8(uint4 wv, uint d2, threadgroup int8_t* dst32) {
    threadgroup uint32_t* d4 = reinterpret_cast<threadgroup uint32_t*>(dst32);
    d4[0] = decode_b2fold_u16_lut_x4(uint16_t(wv.x & 0xFFFFu), d2);
    d4[1] = decode_b2fold_u16_lut_x4(uint16_t(wv.x >> 16u), d2);
    d4[2] = decode_b2fold_u16_lut_x4(uint16_t(wv.y & 0xFFFFu), d2);
    d4[3] = decode_b2fold_u16_lut_x4(uint16_t(wv.y >> 16u), d2);
    d4[4] = decode_b2fold_u16_lut_x4(uint16_t(wv.z & 0xFFFFu), d2);
    d4[5] = decode_b2fold_u16_lut_x4(uint16_t(wv.z >> 16u), d2);
    d4[6] = decode_b2fold_u16_lut_x4(uint16_t(wv.w & 0xFFFFu), d2);
    d4[7] = decode_b2fold_u16_lut_x4(uint16_t(wv.w >> 16u), d2);
}

// ----------------------------------------------------------------------------
// Stage A Quantizers: g64+BF16 (primary 1.03125 B/elem) & g128+BF16 (UP3-TB4a)
// 1-SIMD-group per group, 0 B TGMem, 0 threadgroup barriers, branchless BF16 scale.
// ----------------------------------------------------------------------------
kernel void p3_int8_stage_a_g64_bf16(
    constant P3Int8StageAArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint g = tgid * 8u + sg;
    const uint total_g = A.M * (A.K >> 6u);
    if (g >= total_g) return;
    const device bfloat* X = reinterpret_cast<const device bfloat*>(A.x_bf16_ptr);
    device int8_t* X_i8    = reinterpret_cast<device int8_t*>(A.x_i8_ptr);
    device bfloat* X_sc    = reinterpret_cast<device bfloat*>(A.x_sc_ptr);
    const uint64_t base = uint64_t(g) * 64u + uint64_t(lane) * 2u;
    const float v0 = float(X[base + 0u]);
    const float v1 = float(X[base + 1u]);
    const float amax = simd_max(max(metal::abs(v0), metal::abs(v1)));
    const bfloat sc_b = (amax > 0.0f) ? bfloat(amax * (1.0f / 127.0f)) : bfloat(0.0f);
    const float sc_f = float(sc_b);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    X_i8[base + 0u] = int8_t(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
    X_i8[base + 1u] = int8_t(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
    if (lane == 0u) X_sc[g] = sc_b;
}

kernel void p3_int8_stage_a_g128_bf16(
    constant P3Int8StageAArgs& A [[buffer(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    const uint g = tgid * 8u + sg;
    const uint total_g = A.M * (A.K >> 7u);
    if (g >= total_g) return;
    const device bfloat* X = reinterpret_cast<const device bfloat*>(A.x_bf16_ptr);
    device int8_t* X_i8    = reinterpret_cast<device int8_t*>(A.x_i8_ptr);
    device bfloat* X_sc    = reinterpret_cast<device bfloat*>(A.x_sc_ptr);
    const uint64_t base = uint64_t(g) * 128u + uint64_t(lane) * 4u;
    const float v0 = float(X[base + 0u]);
    const float v1 = float(X[base + 1u]);
    const float v2 = float(X[base + 2u]);
    const float v3 = float(X[base + 3u]);
    const float local_max = max(max(metal::abs(v0), metal::abs(v1)), max(metal::abs(v2), metal::abs(v3)));
    const float amax = simd_max(local_max);
    const bfloat sc_b = (amax > 0.0f) ? bfloat(amax * (1.0f / 127.0f)) : bfloat(0.0f);
    const float sc_f = float(sc_b);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    X_i8[base + 0u] = int8_t(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
    X_i8[base + 1u] = int8_t(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
    X_i8[base + 2u] = int8_t(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f));
    X_i8[base + 3u] = int8_t(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f));
    if (lane == 0u) X_sc[g] = sc_b;
}

// ----------------------------------------------------------------------------
// Unified W13 / W2 B2-folded INT8 NAX Core (NSG=8, 256 threads):
//   - IS_W2 = false (W13, K=5120, N=2304/nt=72, SwiGLU -> Hq_bf16 + Hq_i8)
//   - IS_W2 = true  (W2,  K=2304, N=5120/nt=80, -> Y_sorted bf16)
//   - BK = 64 (dvA, 8 KiB dbl-buf Ws0+Ws1) OR BK = 32 (tgA, 9 KiB, 2-sub-step mul+mac!)
//   - GROUP_K = 64 (primary g64+BF16) OR 128 (opt-in UP3-TB4a g128+BF16)
// ----------------------------------------------------------------------------
template <bool IS_W2, int BK, int GROUP_K, int BUCKET_ID, bool USE_TGA>
static inline void exec_p3_int8_b2_nax_nsg8(
    constant P3Int8NaxArgs& A,
    uint2 tgid, uint tid, uint sg_id, uint lane,
    threadgroup float* tg_pool)
{
    constexpr int BM = 64, BN = 64;
    constexpr uint kThreads = 256u; // NSG = 8
    constexpr uint kK = IS_W2 ? kMoeInter : kDim;
    constexpr uint kNt = IS_W2 ? kC4W2_64Nt : kC4W13Nt;
    constexpr uint kSupKt = IS_W2 ? kP3B2W2SuperKt : kP3B2W13SuperKt;
    constexpr uint kSubSteps = uint(GROUP_K / BK); // 1 (BK=64,G64), 2 (BK=32,G64 or BK=64,G128)
    constexpr uint kGroups = kK / uint(GROUP_K);

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
                                 + uint(BUCKET_ID) * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    if (rows == 0u) return;
    const uint b2_base_w1 = v41_p3_unpack_b2_base_w1(A.c4_exp_base);
    const uint b2_base_w3 = v41_p3_unpack_b2_base_w3(A.c4_exp_base);
    const uint b2_base_w2 = v41_p3_unpack_b2_base_w2(A.c4_exp_base);
    const uint b2_base_lo = IS_W2 ? b2_base_w2 : b2_base_w1;
    const uint b2_base_hi = IS_W2 ? b2_base_w2 : b2_base_w3;

    const device int8_t* Act_i8 = reinterpret_cast<const device int8_t*>(IS_W2 ? A.hq_i8_ptr : A.x_i8_ptr);
    const device bfloat* Act_sc = reinterpret_cast<const device bfloat*>(IS_W2 ? A.hq_sc_ptr : A.x_sc_ptr);
    const device uint*   W_b2   = reinterpret_cast<const device uint*>(IS_W2 ? A.w2_tiles_ptr : A.w13_tiles_ptr);
    const device uint*   tok_s  = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);

    threadgroup int8_t* Ws0 = reinterpret_cast<threadgroup int8_t*>(tg_pool);
    threadgroup int8_t* Ws1 = Ws0 + uint(BN * BK);
    threadgroup int8_t* As0 = Ws1 + uint(BN * BK);
    threadgroup int8_t* As1 = As0 + uint(BM * BK);

    auto tB0 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tA_tg0 = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>(As0, extents<int, BK, BM>());
    auto tA_tg1 = tensor<threadgroup int8_t, extents<int, BK, BM>, tensor_inline>(As1, extents<int, BK, BM>());
    auto tA_dv = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
        const_cast<device int8_t*>(Act_i8), dextents<int, 2>(int(kK), int(A.M_slots_padded)));

    constexpr auto desc_mul = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<8>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<8>> op_mac;
    auto acc_i32 = op_mul.template get_destination_cooperative_tensor<decltype(tA_tg0), decltype(tB0), int32_t>();

    float cf[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) cf[i] = 0.0f;

    const uint r_lane = (lane >> 2u) & 7u;
    const uint r_sg   = (sg_id & 1u) * 16u;
    const uint32_t loc0 = r_sg + r_lane;
    const uint32_t loc1 = r_sg + r_lane + 8u;
    const uint32_t safe_loc0 = min(loc0, rows - 1u);
    const uint32_t safe_loc1 = min(loc1, rows - 1u);
    const uint32_t row0 = (USE_TGA && !IS_W2) ? tok_s[r0 + safe_loc0] : (r0 + safe_loc0);
    const uint32_t row1 = (USE_TGA && !IS_W2) ? tok_s[r0 + safe_loc1] : (r0 + safe_loc1);
    const uint64_t sc_b0 = uint64_t(row0) * uint64_t(kGroups);
    const uint64_t sc_b1 = uint64_t(row1) * uint64_t(kGroups);

    auto load_w_step = [&](uint k_step, threadgroup int8_t* dst) {
        const uint k_off_g32 = k_step * uint(BK / 32);
        if constexpr (BK == 64) {
            // 256 threads decode 64 rows x 64 cols = 128 groups of 32 nibbles (2 thr/row)
            if (tid < 128u) {
                const uint r_loc = tid >> 1u;
                const uint half_g = tid & 1u;
                const uint kg = k_off_g32 + half_g;
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const device uint* sp = W_b2 + ((size_t(e) * kNt + nt) * kSupKt + sup) * kP3B2TileU32s;
                uint d2;
                uint4 wv;
                if constexpr (IS_W2) {
                    const uint s16 = (sp[r_loc >> 1u] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                    d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
                    wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
                } else {
                    const uint is_w3 = (r_loc >= 32u) ? 1u : 0u;
                    const uint r32 = r_loc & 31u;
                    const uint s16 = (sp[is_w3 * 16u + (r32 >> 1u)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                    d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
                    wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
                }
                decode_b2_group32_i8(wv, d2, dst + r_loc * 64u + half_g * 32u);
            }
        } else {
            // BK == 32: 64 rows x 32 cols = 64 groups of 32 nibbles
            if (tid < 64u) {
                const uint r_loc = tid;
                const uint kg = k_off_g32;
                const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                const device uint* sp = W_b2 + ((size_t(e) * kNt + nt) * kSupKt + sup) * kP3B2TileU32s;
                uint d2;
                uint4 wv;
                if constexpr (IS_W2) {
                    const uint s16 = (sp[r_loc >> 1u] >> ((r_loc & 1u) * 16u)) & 0xFFFFu;
                    d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
                    wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[g * 64u + r_loc];
                } else {
                    const uint is_w3 = (r_loc >= 32u) ? 1u : 0u;
                    const uint r32 = r_loc & 31u;
                    const uint s16 = (sp[is_w3 * 16u + (r32 >> 1u)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
                    d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
                    wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
                }
                decode_b2_group32_i8(wv, d2, dst + r_loc * 32u);
            }
        }
    };

    auto load_a_step = [&](uint k_step, threadgroup int8_t* dst) {
        if constexpr (USE_TGA) {
            constexpr uint kVecs = uint((BM * BK) / 16);
            const uint k_off = k_step * uint(BK);
            for (uint vec = tid; vec < kVecs; vec += kThreads) {
                const uint r_loc = (vec * 16u) / uint(BK);
                const uint c_loc = (vec * 16u) % uint(BK);
                if (r_loc < rows) {
                    const uint32_t src_row = IS_W2 ? (r0 + r_loc) : tok_s[r0 + r_loc];
                    reinterpret_cast<threadgroup uint4*>(dst)[vec] =
                        *reinterpret_cast<const device uint4*>(Act_i8 + uint64_t(src_row) * uint64_t(kK) + k_off + c_loc);
                } else {
                    reinterpret_cast<threadgroup uint4*>(dst)[vec] = uint4(0u);
                }
            }
        }
    };

    const uint total_steps = kGroups * kSubSteps;
    load_w_step(0u, Ws0);
    if constexpr (USE_TGA) load_a_step(0u, As0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf = 0u;
    for (uint g = 0u; g < kGroups; ++g) {
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < kSubSteps; ++sub) {
            const uint step = g * kSubSteps + sub;
            if (step + 1u < total_steps) {
                load_w_step(step + 1u, (buf == 0u) ? Ws1 : Ws0);
                if constexpr (USE_TGA) load_a_step(step + 1u, (buf == 0u) ? As1 : As0);
            }
            if constexpr (USE_TGA) {
                if (sub == 0u) {
                    if (buf == 0u) op_mul.run(tA_tg0, tB0, acc_i32);
                    else           op_mul.run(tA_tg1, tB1, acc_i32);
                } else {
                    if (buf == 0u) op_mac.run(tA_tg0, tB0, acc_i32);
                    else           op_mac.run(tA_tg1, tB1, acc_i32);
                }
            } else {
                auto sA = tA_dv.slice<BK, BM>(int(step * uint(BK)), int(r0));
                if (sub == 0u) {
                    if (buf == 0u) op_mul.run(sA, tB0, acc_i32);
                    else           op_mul.run(sA, tB1, acc_i32);
                } else {
                    if (buf == 0u) op_mac.run(sA, tB0, acc_i32);
                    else           op_mac.run(sA, tB1, acc_i32);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1u;
        }
        const float s0 = float(Act_sc[sc_b0 + g]);
        const float s1 = float(Act_sc[sc_b1 + g]);
        p3_f1010_accum_nsg8(cf, acc_i32, s0, s1);
    }

    const float w_const_lo = as_type<float>((b2_base_lo - 1u) << 23u);
    const float w_const_hi = as_type<float>((b2_base_hi - 1u) << 23u);
    auto acc_f = op_mul.template get_destination_cooperative_tensor<decltype(tA_tg0), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) {
        acc_f[i] = cf[i];
    }
    auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    acc_f.store(tY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Apply per-tensor w_const by explicit column half (0..31=W1/W2_lo, 32..63=W3/W2_hi) —
    // 100% layout-independent and exact for L39.w3 (b2_base_w1=119u != b2_base_w3=120u)!
    for (uint r = sg_id; r < rows; r += 8u) {
        tg_pool[r * 64u + lane]       *= w_const_lo;
        tg_pool[r * 64u + 32u + lane] *= w_const_hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Post-K-loop exact FP32 14S2 escape delta correction (handles L39.W2 sc_true==127u bit-exact!)
    if constexpr (IS_W2) {
        if (A.w2_b2_csr_ptr != 0ull && A.hq_bf16_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            const uint nt_id = e * kC4W2_64Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* Hqu4  = reinterpret_cast<const device uint4*>(A.hq_bf16_ptr);
                const device uint* base_e = W_b2 + (size_t(e) * kC4W2_64Nt + nt) * kP3B2W2SuperKt * kP3B2TileU32s;
                const uint r_lo = e * kDim + nt * 64u + lane;
                const uint r_hi = r_lo + 32u;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r_lo, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + lane];
                    for (uint r = sg_id; r < rows; r += 8u) {
                        const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                        tg_pool[r * 64u + lane] = apply_b2_delta_i8(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base_w2);
                    }
                }
                b2_row_escape_range(csr_base, csr_magic, e, r_hi, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 64u + 32u + lane];
                    for (uint r = sg_id; r < rows; r += 8u) {
                        const device uint4* hr = Hqu4 + size_t(r0 + r) * 288u + kg * 4u;
                        tg_pool[r * 64u + 32u + lane] = apply_b2_delta_i8(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, hr[0], hr[1], hr[2], hr[3]), sc_true, b2_base_w2);
                    }
                }
            }
        }
        device bfloat* Y_sorted = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);
        for (uint r = sg_id; r < rows; r += 8u) {
            Y_sorted[size_t(r0 + r) * kDim + nt * 64u + lane]       = bfloat(tg_pool[r * 64u + lane]);
            Y_sorted[size_t(r0 + r) * kDim + nt * 64u + 32u + lane] = bfloat(tg_pool[r * 64u + 32u + lane]);
        }
    } else {
        if (A.w13_b2_csr_ptr != 0ull && A.x_bf16_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* Xu4   = reinterpret_cast<const device uint4*>(A.x_bf16_ptr);
                const device uint* base_e = W_b2 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                    for (uint r = sg_id; r < rows; r += 8u) {
                        const uint32_t xrow = USE_TGA ? tok_s[r0 + r] : (r0 + r);
                        const device uint4* xr = Xu4 + size_t(xrow) * 640u + kg * 4u;
                        tg_pool[r * 64u + lane] = apply_b2_delta_i8(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base_w1);
                    }
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                    for (uint r = sg_id; r < rows; r += 8u) {
                        const uint32_t xrow = USE_TGA ? tok_s[r0 + r] : (r0 + r);
                        const device uint4* xr = Xu4 + size_t(xrow) * 640u + kg * 4u;
                        tg_pool[r * 64u + 32u + lane] = apply_b2_delta_i8(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base_w3);
                    }
                }
            }
        }
        const device float* rws = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
        device bfloat* Hq_bf    = reinterpret_cast<device bfloat*>(A.hq_bf16_ptr);
        for (uint r = sg_id; r < rows; r += 8u) {
            const float h = exact_swiglu_weighted(tg_pool[r * 64u + lane], tg_pool[r * 64u + 32u + lane], rws[r0 + r], A.swiglu_limit);
            const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq_bf[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
        }
    }
}

// Primary W13 / W2 INT8 NAX BK=64 dvA (8 KiB Ws0+Ws1, 16 KiB epilogue union) — ALL buckets 1..4
kernel void p3_w13_int8_b2_g64bf16_bk64_nsg8_b1(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 64, 1, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g64bf16_bk64_nsg8_b2(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 64, 2, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g64bf16_bk64_nsg8_b3(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 64, 3, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g64bf16_bk64_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096]; // 16 KiB exact (8 KiB Ws0+Ws1 + 16 KiB epilogue union)
    exec_p3_int8_b2_nax_nsg8<false, 64, 64, 4, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk64_nsg8_b1(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 64, 1, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk64_nsg8_b2(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 64, 2, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk64_nsg8_b3(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 64, 3, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk64_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096]; // 16 KiB exact
    exec_p3_int8_b2_nax_nsg8<true, 64, 64, 4, false>(A, tgid, tid, sg, lane, tg_pool);
}

// Unified BK=32 2-sub-step mode::multiply + mode::multiply_accumulate tgA (9 KiB K-loop, 2 TGs/core!) — ALL buckets 1..4
kernel void p3_w13_int8_b2_g64bf16_bk32_tga_nsg8_b1(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 32, 64, 1, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g64bf16_bk32_tga_nsg8_b2(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 32, 64, 2, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g64bf16_bk32_tga_nsg8_b3(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 32, 64, 3, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g64bf16_bk32_tga_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096]; // 16 KiB union (K-loop uses 8,192 B data + ~1 KiB staged meta = ~9 KiB)
    exec_p3_int8_b2_nax_nsg8<false, 32, 64, 4, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk32_tga_nsg8_b1(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 32, 64, 1, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk32_tga_nsg8_b2(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 32, 64, 2, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk32_tga_nsg8_b3(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 32, 64, 3, true>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g64bf16_bk32_tga_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096]; // 16 KiB union
    exec_p3_int8_b2_nax_nsg8<true, 32, 64, 4, true>(A, tgid, tid, sg, lane, tg_pool);
}

// Opt-in UP3-TB4a: g128+BF16 (1.015625 B/elem, 2 sub-steps BK=64 per single BF16 outer scale flush) — ALL buckets 1..4
kernel void p3_w13_int8_b2_g128bf16_bk64_nsg8_b1(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 128, 1, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g128bf16_bk64_nsg8_b2(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 128, 2, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g128bf16_bk64_nsg8_b3(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 128, 3, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w13_int8_b2_g128bf16_bk64_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<false, 64, 128, 4, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g128bf16_bk64_nsg8_b1(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 128, 1, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g128bf16_bk64_nsg8_b2(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 128, 2, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g128bf16_bk64_nsg8_b3(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 128, 3, false>(A, tgid, tid, sg, lane, tg_pool);
}

kernel void p3_w2_int8_b2_g128bf16_bk64_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float tg_pool[4096];
    exec_p3_int8_b2_nax_nsg8<true, 64, 128, 4, false>(A, tgid, tid, sg, lane, tg_pool);
}

// M_reuse=2: BM=128, BK=32, NSG=8, tgA (12,288 B data + metadata <= 14 KiB -> 2 TGs/core!),
// single reused acc_i32[16] + serialized 2-pass 16 KiB epilogue (0 spill!).
kernel void p3_w13_int8_b2_g64bf16_mreuse2_bm128_nsg8(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    constexpr int BM_HALF = 64, BN = 64, BK = 32;
    constexpr uint kThreads = 256u;
    constexpr uint kGroups = kDim / 64u; // 80 groups
    threadgroup float tg_pool[4096]; // 16 KiB exact (Ws0+Ws1=4 KiB, As0+As1=8 KiB -> 12 KiB data!)
    threadgroup int8_t* Ws0 = reinterpret_cast<threadgroup int8_t*>(tg_pool);
    threadgroup int8_t* Ws1 = Ws0 + uint(BN * BK);       // +2048 B
    threadgroup int8_t* As0 = Ws1 + uint(BN * BK);       // +2048 B (top 64 rows)
    threadgroup int8_t* As1 = As0 + uint(BM_HALF * BK);  // +2048 B (bot 64 rows)
    threadgroup int8_t* As2 = As1 + uint(BM_HALF * BK);  // +2048 B (next step top 64)
    threadgroup int8_t* As3 = As2 + uint(BM_HALF * BK);  // +2048 B (next step bot 64) -> 12,288 B total!

    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr)
                                 + 4u * A.bucket_tile_stride;
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    if (rows == 0u) return;
    const uint b2_base_w1 = v41_p3_unpack_b2_base_w1(A.c4_exp_base);
    const uint b2_base_w3 = v41_p3_unpack_b2_base_w3(A.c4_exp_base);
    const device int8_t* X_i8  = reinterpret_cast<const device int8_t*>(A.x_i8_ptr);
    const device bfloat* X_sc  = reinterpret_cast<const device bfloat*>(A.x_sc_ptr);
    const device uint*   W13   = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    const device uint*   tok_s = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);

    auto tB0 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup int8_t, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());
    auto tA0t = tensor<threadgroup int8_t, extents<int, BK, BM_HALF>, tensor_inline>(As0, extents<int, BK, BM_HALF>());
    auto tA0b = tensor<threadgroup int8_t, extents<int, BK, BM_HALF>, tensor_inline>(As1, extents<int, BK, BM_HALF>());
    auto tA1t = tensor<threadgroup int8_t, extents<int, BK, BM_HALF>, tensor_inline>(As2, extents<int, BK, BM_HALF>());
    auto tA1b = tensor<threadgroup int8_t, extents<int, BK, BM_HALF>, tensor_inline>(As3, extents<int, BK, BM_HALF>());

    constexpr auto desc_mul = matmul2d_descriptor(
        BM_HALF, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_mac = matmul2d_descriptor(
        BM_HALF, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul, execution_simdgroups<8>> op_mul;
    matmul2d<desc_mac, execution_simdgroups<8>> op_mac;
    // Single reused acc_i32[16] — mode::multiply overwrites so ZERO double accumulator live!
    auto acc_i32 = op_mul.template get_destination_cooperative_tensor<decltype(tA0t), decltype(tB0), int32_t>();

    float cf0[16];
    float cf1[16];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 16u; ++i) { cf0[i] = 0.0f; cf1[i] = 0.0f; }

    const uint r_lane = (lane >> 2u) & 7u;
    const uint r_sg   = (sg_id & 1u) * 16u;
    const uint32_t row0_t = tok_s[r0 + min(r_sg + r_lane, rows - 1u)];
    const uint32_t row1_t = tok_s[r0 + min(r_sg + r_lane + 8u, rows - 1u)];
    const bool has_bot = (rows > 64u);
    const uint32_t row0_b = has_bot ? tok_s[r0 + 64u + min(r_sg + r_lane, rows - 65u)] : row0_t;
    const uint32_t row1_b = has_bot ? tok_s[r0 + 64u + min(r_sg + r_lane + 8u, rows - 65u)] : row1_t;

    auto load_w = [&](uint step, threadgroup int8_t* dst) {
        if (tid < 64u) {
            const uint r_loc = tid;
            const uint is_w3 = (r_loc >= 32u) ? 1u : 0u;
            const uint r32 = r_loc & 31u;
            const uint kt = step >> 2u, g = step & 3u, sup = kt >> 1u, sub = kt & 1u;
            const device uint* sp = W13 + ((size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt + sup) * kP3B2TileU32s;
            const uint s16 = (sp[is_w3 * 16u + (r32 >> 1u)] >> ((r32 & 1u) * 16u)) & 0xFFFFu;
            const uint d2 = (s16 >> (sub * 8u + g * 2u)) & 3u;
            const uint4 wv = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u)[is_w3 * 128u + g * 32u + r32];
            decode_b2_group32_i8(wv, d2, dst + r_loc * 32u);
        }
    };
    auto load_a_half = [&](uint step, uint m_off, threadgroup int8_t* dst) {
        constexpr uint kVecs = uint((BM_HALF * BK) / 16); // 128 uint4s
        if (tid < kVecs) {
            const uint r_loc = (tid * 16u) / uint(BK);
            const uint c_loc = (tid * 16u) % uint(BK);
            if (m_off + r_loc < rows) {
                const uint32_t src_row = tok_s[r0 + m_off + r_loc];
                reinterpret_cast<threadgroup uint4*>(dst)[tid] =
                    *reinterpret_cast<const device uint4*>(X_i8 + uint64_t(src_row) * uint64_t(kDim) + step * uint(BK) + c_loc);
            } else {
                reinterpret_cast<threadgroup uint4*>(dst)[tid] = uint4(0u);
            }
        }
    };
    (void)kThreads;

    // Fixed slot ownership: slot 0 (Ws0, As0, As1) ALWAYS holds sub-step s0 = g*2;
    // slot 1 (Ws1, As2, As3) ALWAYS holds sub-step s1 = g*2+1 (zero stale-read / overwrite!).
    load_w(0u, Ws0);
    load_a_half(0u, 0u, As0);
    if (has_bot) load_a_half(0u, 64u, As1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = 0u; g < kGroups; ++g) {
        const uint s1_idx = g * 2u + 1u;
        // Prefetch sub-step s1 into slot 1 concurrently with top-half s0 compute from slot 0
        load_w(s1_idx, Ws1);
        load_a_half(s1_idx, 0u, As2);
        if (has_bot) load_a_half(s1_idx, 64u, As3);
        op_mul.run(tA0t, tB0, acc_i32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Both slot 0 (s0) and slot 1 (s1) are now visible and immutable for the rest of this group
        op_mac.run(tA1t, tB1, acc_i32);
        p3_f1010_accum_nsg8(cf0, acc_i32, float(X_sc[uint64_t(row0_t) * kGroups + g]),
                                          float(X_sc[uint64_t(row1_t) * kGroups + g]));
        if (has_bot) {
            // Bottom half reuses BOTH slot 0 (s0) and slot 1 (s1) weights!
            op_mul.run(tA0b, tB0, acc_i32);
            op_mac.run(tA1b, tB1, acc_i32);
            p3_f1010_accum_nsg8(cf1, acc_i32, float(X_sc[uint64_t(row0_b) * kGroups + g]),
                                              float(X_sc[uint64_t(row1_b) * kGroups + g]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // All reads of slot 0 and slot 1 finished; safe to load next group's s0 into slot 0
        if (g + 1u < kGroups) {
            const uint ns = (g + 1u) * 2u;
            load_w(ns, Ws0);
            load_a_half(ns, 0u, As0);
            if (has_bot) load_a_half(ns, 64u, As1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Serialized 2-pass 16 KiB epilogue (top 64 rows, then bottom 64 rows)
    const float wc_lo = as_type<float>((b2_base_w1 - 1u) << 23u);
    const float wc_hi = as_type<float>((b2_base_w3 - 1u) << 23u);
    auto acc_f = op_mul.template get_destination_cooperative_tensor<decltype(tA0t), decltype(tB0), float>();
    auto tY = tensor<threadgroup float, extents<int, BN, BM_HALF>, tensor_inline>(tg_pool, extents<int, BN, BM_HALF>());
    const device float* rws = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
    device bfloat* Hq_bf    = reinterpret_cast<device bfloat*>(A.hq_bf16_ptr);

    #pragma clang loop unroll(full)
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint m_base = r0 + pass * 64u;
        const uint p_rows = (rows > pass * 64u) ? min(rows - pass * 64u, 64u) : 0u;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            acc_f[i] = (pass == 0u) ? cf0[i] : cf1[i];
        }
        acc_f.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg_id; r < p_rows; r += 8u) {
            tg_pool[r * 64u + lane]       *= wc_lo;
            tg_pool[r * 64u + 32u + lane] *= wc_hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (A.w13_b2_csr_ptr != 0ull && A.x_bf16_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* Xu4   = reinterpret_cast<const device uint4*>(A.x_bf16_ptr);
                const device uint* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[g * 32u + lane];
                    for (uint r = sg_id; r < p_rows; r += 8u) {
                        const device uint4* xr = Xu4 + size_t(tok_s[m_base + r]) * 640u + kg * 4u;
                        tg_pool[r * 64u + lane] = apply_b2_delta_i8(tg_pool[r * 64u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base_w1);
                    }
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const uint4 wv = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u)[128u + g * 32u + lane];
                    for (uint r = sg_id; r < p_rows; r += 8u) {
                        const device uint4* xr = Xu4 + size_t(tok_s[m_base + r]) * 640u + kg * 4u;
                        tg_pool[r * 64u + 32u + lane] = apply_b2_delta_i8(tg_pool[r * 64u + 32u + lane], dot_fp4_group32_raw(wv, xr[0], xr[1], xr[2], xr[3]), sc_true, b2_base_w3);
                    }
                }
            }
        }
        for (uint r = sg_id; r < p_rows; r += 8u) {
            const float h = exact_swiglu_weighted(tg_pool[r * 64u + lane], tg_pool[r * 64u + 32u + lane], rws[m_base + r], A.swiglu_limit);
            const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
            Hq_bf[size_t(m_base + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// MR4 reading X_i8 / Hq_i8 directly (UP3-P8: zero extra BF16 gather on m<=4!)
// ----------------------------------------------------------------------------
static inline int32_t dot_b2_group32_i8_raw(uint4 wv, uint d2, const device int8_t* x32) {
    int32_t acc = 0;
    const uint words[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma clang loop unroll(disable)
    for (int u = 0; u < 4; ++u) {
        const uint w = words[u];
        const uint w0 = decode_b2fold_u16_lut_x4(uint16_t(w & 0xFFFFu), d2);
        const uint w1 = decode_b2fold_u16_lut_x4(uint16_t(w >> 16u), d2);
        const char4 a0 = as_type<char4>(w0);
        const char4 a1 = as_type<char4>(w1);
        const char4 b0 = *reinterpret_cast<const device char4*>(x32 + u * 8);
        const char4 b1 = *reinterpret_cast<const device char4*>(x32 + u * 8 + 4);
        acc += int32_t(a0.x) * int32_t(b0.x) + int32_t(a0.y) * int32_t(b0.y)
             + int32_t(a0.z) * int32_t(b0.z) + int32_t(a0.w) * int32_t(b0.w)
             + int32_t(a1.x) * int32_t(b1.x) + int32_t(a1.y) * int32_t(b1.y)
             + int32_t(a1.z) * int32_t(b1.z) + int32_t(a1.w) * int32_t(b1.w);
    }
    return acc;
}

kernel void p3_w13_mr4_int8_b2_g64bf16(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ry[2][4][4][32];
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr);
    const TileDesc td = tiles[tgid.y];
    const uint nt = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    if (rows == 0u) return;
    const uint b2_base_w1 = v41_p3_unpack_b2_base_w1(A.c4_exp_base);
    const uint b2_base_w3 = v41_p3_unpack_b2_base_w3(A.c4_exp_base);
    const uint half_id = sg_id >> 2u;
    const uint ks = sg_id & 3u;
    const uint b2_base_cur = half_id ? b2_base_w3 : b2_base_w1;
    const float w_const = as_type<float>((b2_base_cur - 1u) << 23u);

    const device int8_t* X_i8 = reinterpret_cast<const device int8_t*>(A.x_i8_ptr);
    const device bfloat* X_sc = reinterpret_cast<const device bfloat*>(A.x_sc_ptr);
    const device uint*   tok_s = reinterpret_cast<const device uint*>(A.tok_sorted_ptr);
    const device uint*   W13 = reinterpret_cast<const device uint*>(A.w13_tiles_ptr);
    // Match exact X layout of active NAX kernel: tgA/mreuse2 pass unsorted X [B, K],
    // while dvA/g128 pass sorted X [M_slots, K]!
    const bool use_unsorted_x = (A.flags & (kP3Int8FlagBk32TgA | kP3Int8FlagMReuse2)) != 0u;
    const bool is_g128        = (A.group_size == 128u);
    const uint k_sc_stride    = is_g128 ? (kDim / 128u) : (kDim / 64u);
    const uint32_t t0 = use_unsorted_x ? tok_s[r0 + 0u] : (r0 + 0u);
    const uint32_t t1 = (rows > 1u) ? (use_unsorted_x ? tok_s[r0 + 1u] : (r0 + 1u)) : t0;
    const uint32_t t2 = (rows > 2u) ? (use_unsorted_x ? tok_s[r0 + 2u] : (r0 + 2u)) : t0;
    const uint32_t t3 = (rows > 3u) ? (use_unsorted_x ? tok_s[r0 + 3u] : (r0 + 3u)) : t0;
    const device uint* base_e = W13 + (size_t(e) * kC4W13Nt + nt) * kP3B2W13SuperKt * kP3B2TileU32s;
    const uint sc_off = half_id * 16u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint kt = ks; kt < kC4W13Kt; kt += 4u) {
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
        const uint sc_bits = (((sp[sc_off + (lane >> 1u)] >> ((lane & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
        const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u) + half_id * 128u;
        #pragma clang loop unroll(disable)
        for (uint g = 0u; g < 4u; ++g) {
            const uint d2 = (sc_bits >> (2u * g)) & 3u;
            const uint kg = kt * 4u + g;
            const uint g_sc = is_g128 ? (kg >> 2u) : (kg >> 1u);
            const uint k_off = kg * 32u;
            const uint4 wv = wp[g * 32u + lane];
            a0 = fma(float(dot_b2_group32_i8_raw(wv, d2, X_i8 + size_t(t0) * kDim + k_off)), float(X_sc[size_t(t0) * k_sc_stride + g_sc]), a0);
            if (rows > 1u) a1 = fma(float(dot_b2_group32_i8_raw(wv, d2, X_i8 + size_t(t1) * kDim + k_off)), float(X_sc[size_t(t1) * k_sc_stride + g_sc]), a1);
            if (rows > 2u) a2 = fma(float(dot_b2_group32_i8_raw(wv, d2, X_i8 + size_t(t2) * kDim + k_off)), float(X_sc[size_t(t2) * k_sc_stride + g_sc]), a2);
            if (rows > 3u) a3 = fma(float(dot_b2_group32_i8_raw(wv, d2, X_i8 + size_t(t3) * kDim + k_off)), float(X_sc[size_t(t3) * k_sc_stride + g_sc]), a3);
        }
    }
    ry[half_id][ks][0][lane] = a0 * w_const;
    if (rows > 1u) ry[half_id][ks][1][lane] = a1 * w_const;
    if (rows > 2u) ry[half_id][ks][2][lane] = a2 * w_const;
    if (rows > 3u) ry[half_id][ks][3][lane] = a3 * w_const;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id < rows) {
        const uint r = sg_id;
        float gf = ry[0][0][r][lane] + ry[0][1][r][lane] + ry[0][2][r][lane] + ry[0][3][r][lane];
        float uf = ry[1][0][r][lane] + ry[1][1][r][lane] + ry[1][2][r][lane] + ry[1][3][r][lane];
        if (A.w13_b2_csr_ptr != 0ull && A.x_bf16_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w13_b2_csr_ptr);
            const uint nt_id = e * kC4W13Nt + nt;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const uint32_t xrow = use_unsorted_x ? tok_s[r0 + r] : (r0 + r);
                const device uint4* xr = reinterpret_cast<const device uint4*>(A.x_bf16_ptr) + size_t(xrow) * 640u;
                const uint r1g = (e * 2u + 0u) * kMoeInter + nt * 32u + lane;
                const uint r3g = (e * 2u + 1u) * kMoeInter + nt * 32u + lane;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, r1g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const device uint4* w1p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    gf = apply_b2_delta_i8(gf, dot_fp4_group32_raw(w1p[g * 32u + lane], xr[ku], xr[ku + 1u], xr[ku + 2u], xr[ku + 3u]), sc_true, b2_base_w1);
                }
                b2_row_escape_range(csr_base, csr_magic, e, r3g, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const device uint4* w3p = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u) + 128u;
                    const uint ku = kg * 4u;
                    uf = apply_b2_delta_i8(uf, dot_fp4_group32_raw(w3p[g * 32u + lane], xr[ku], xr[ku + 1u], xr[ku + 2u], xr[ku + 3u]), sc_true, b2_base_w3);
                }
            }
        }
        const device float* rws = reinterpret_cast<const device float*>(A.rw_sorted_ptr);
        device bfloat* Hq_bf    = reinterpret_cast<device bfloat*>(A.hq_bf16_ptr);
        const float h = exact_swiglu_weighted(gf, uf, rws[r0 + r], A.swiglu_limit);
        const float sc_aq = act_scale_fn(max(simd_max(abs(h)), 1e-4f));
        Hq_bf[size_t(r0 + r) * kMoeInter + nt * 32u + lane] = act_quant_bf16(h, sc_aq);
    }
}

kernel void p3_w2_mr4_int8_b2_g64bf16(
    constant P3Int8NaxArgs& A [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float ry[2][3][4][32];
    const device TileDesc* tiles = reinterpret_cast<const device TileDesc*>(A.tiles_bucket_ptr);
    const TileDesc td = tiles[tgid.y];
    const uint nt64 = tgid.x, rows = td.rows, r0 = td.row_start, e = td.expert_id;
    const uint b2_base_w2 = v41_p3_unpack_b2_base_w2(A.c4_exp_base);
    const float w_const = as_type<float>((b2_base_w2 - 1u) << 23u);
    const uint half_id = (sg_id >= 3u) ? 1u : 0u;
    const uint ks = sg_id - half_id * 3u;
    const uint r64 = (half_id << 5u) + lane;

    const device int8_t* Hq_i8 = reinterpret_cast<const device int8_t*>(A.hq_i8_ptr);
    const device bfloat* Hq_sc = reinterpret_cast<const device bfloat*>(A.hq_sc_ptr);
    const device uint*   W2    = reinterpret_cast<const device uint*>(A.w2_tiles_ptr);
    const device uint* base_e  = W2 + (size_t(e) * kC4W2_64Nt + nt64) * kP3B2W2SuperKt * kP3B2TileU32s;
    if (rows == 0u) return;
    const bool is_g128         = (A.group_size == 128u);
    const uint k_sc_stride     = is_g128 ? (kMoeInter / 128u) : (kMoeInter / 64u);

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    for (uint kt = ks; kt < kC4W2_64Kt; kt += 3u) {
        const uint sup = kt >> 1u, sub = kt & 1u;
        const device uint* sp = base_e + size_t(sup) * kP3B2TileU32s;
        const uint sc_bits = (((sp[r64 >> 1u] >> ((r64 & 1u) * 16u)) & 0xFFFFu) >> (sub * 8u)) & 0xFFu;
        const device uint4* wp = reinterpret_cast<const device uint4*>(sp + 32u + sub * 1024u);
        #pragma clang loop unroll(disable)
        for (uint g = 0u; g < 4u; ++g) {
            const uint d2 = (sc_bits >> (2u * g)) & 3u;
            const uint kg = kt * 4u + g;
            const uint g_sc = is_g128 ? (kg >> 2u) : (kg >> 1u);
            const uint k_off = kg * 32u;
            const uint4 wv = wp[g * 64u + r64];
            y0 = fma(float(dot_b2_group32_i8_raw(wv, d2, Hq_i8 + size_t(r0 + 0u) * kMoeInter + k_off)), float(Hq_sc[size_t(r0 + 0u) * k_sc_stride + g_sc]), y0);
            if (rows > 1u) y1 = fma(float(dot_b2_group32_i8_raw(wv, d2, Hq_i8 + size_t(r0 + 1u) * kMoeInter + k_off)), float(Hq_sc[size_t(r0 + 1u) * k_sc_stride + g_sc]), y1);
            if (rows > 2u) y2 = fma(float(dot_b2_group32_i8_raw(wv, d2, Hq_i8 + size_t(r0 + 2u) * kMoeInter + k_off)), float(Hq_sc[size_t(r0 + 2u) * k_sc_stride + g_sc]), y2);
            if (rows > 3u) y3 = fma(float(dot_b2_group32_i8_raw(wv, d2, Hq_i8 + size_t(r0 + 3u) * kMoeInter + k_off)), float(Hq_sc[size_t(r0 + 3u) * k_sc_stride + g_sc]), y3);
        }
    }
    ry[half_id][ks][0][lane] = y0 * w_const;
    if (rows > 1u) ry[half_id][ks][1][lane] = y1 * w_const;
    if (rows > 2u) ry[half_id][ks][2][lane] = y2 * w_const;
    if (rows > 3u) ry[half_id][ks][3][lane] = y3 * w_const;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* Y_sorted = reinterpret_cast<device bfloat*>(A.y_sorted_ptr);
    for (uint r = ks; r < rows; r += 3u) {
        float acc = ry[half_id][0][r][lane] + ry[half_id][1][r][lane] + ry[half_id][2][r][lane];
        if (A.w2_b2_csr_ptr != 0ull && A.hq_bf16_ptr != 0ull) {
            const device uchar* csr_base = reinterpret_cast<const device uchar*>(A.w2_b2_csr_ptr);
            const uint nt_id = e * kC4W2_64Nt + nt64;
            uint csr_magic = 0u;
            if (b2_nt_has_escape(csr_base, nt_id, csr_magic)) {
                const device uint4* hr = reinterpret_cast<const device uint4*>(A.hq_bf16_ptr) + size_t(r0 + r) * 288u;
                const uint rg = e * kDim + nt64 * 64u + r64;
                uint i0 = 0u, i1 = 0u;
                const device ushort* row_val = nullptr;
                b2_row_escape_range(csr_base, csr_magic, e, rg, i0, i1, row_val);
                for (uint i = i0; i < i1; ++i) {
                    const ushort ev = row_val[i];
                    const uint kg = ev & 0xFFu;
                    const uchar sc_true = uchar(ev >> 8u);
                    const uint kt = kg >> 2u, g = kg & 3u, sup = kt >> 1u, sub = kt & 1u;
                    const device uint4* wp = reinterpret_cast<const device uint4*>(base_e + size_t(sup) * kP3B2TileU32s + 32u + sub * 1024u);
                    const uint ku = kg * 4u;
                    acc = apply_b2_delta_i8(acc, dot_fp4_group32_raw(wp[g * 64u + r64], hr[ku], hr[ku + 1u], hr[ku + 2u], hr[ku + 3u]), sc_true, b2_base_w2);
                }
            }
        }
        Y_sorted[size_t(r0 + r) * kDim + nt64 * 64u + r64] = bfloat(acc);
    }
}
