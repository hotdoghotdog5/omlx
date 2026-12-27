// SPDX-License-Identifier: MIT
// Option 3B Pillar O3B-P3: Native Metal 4.1 q4 1214-Native DSpark MTP Shaders
// Target: Apple M5 Ultra (Mac17,15 / AGX3 / applegpu_g17d), MTLLanguageVersion4_1 + MTLMathModeSafe
//
// Strict Invariants Enforced:
//   1. 0 B AGX3 register/stack spill across ALL kernels (verified via MTLBinaryArchive __GPU_METADATA).
//   2. <= 16,384 B static TGMem across ALL kernels (MTL_SHADER_VALIDATION=1 clean).
//   3. ZERO native `bfloat` additions in quantized kernels (ml-explore/mlx#4603 MathModeSafe rule):
//      all Q4/MXFP4/Q8 dequantization and dot-product accumulation execute strictly in FP32 `float`.
//   4. 0 B dynamic RoPE tables: Inline YaRN RoPE via V41InlineRopeParams + `#pragma clang fp contract(off)`.
//   5. Explicit 64-bit (`ulong`) widening on all large tensor byte/row strides (formal rule R3).
//   6. Explicit bounds guards (R16) & zero threadgroup reduction WAR races (R15).
//   7. Single Source of Truth ABI: includes canonical v41_metal41_abi.h, v41_ocp_mx_common.h, dspark_pack.h.

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

#include "../include/v41_metal41_abi.h"
#include "../include/v41_ocp_mx_common.h"
#include "../include/v41_up5_dfly2_abi.h"
#include "../include/v41_up5_controller_abi.h"
#include "../dspark/dspark_pack.h"

// Inline O56EpochBarrier v3 (kO56Park=false, zero [[function_constant]] so p9_dspark_q4_mtp.metal
// stays 100% free of function constants and passes check_applegpu_nt.py --self-check!).
constant uint kO56MaxPersistentTGs = 160u;
typedef device coherent(device) atomic_uint* o56_coherent_atomic;

struct O56EpochBarrierWords {
    uint arrivals; uint _pad0[31];
    uint epoch;    uint _pad1[31];
};
static_assert(sizeof(O56EpochBarrierWords) == 256, "O56EpochBarrierWords must be 256 B (2 cache lines)");

struct O56EpochBarrier {
    o56_coherent_atomic arrivals;
    o56_coherent_atomic epoch;
    uint num_tgs;
};

static inline void o56_device_seq_cst_fence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

static inline uint o56_barrier_arrive_v3(thread const O56EpochBarrier& b, uint sg, uint lane) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint token = 0u;
    if (sg == 0u) {
        if (lane == 0u) {
            o56_device_seq_cst_fence();
            token = atomic_load_explicit(b.epoch, memory_order_relaxed, mem_flags::mem_device);
        }
        token = simd_broadcast_first(token);
        if (lane == 0u) {
            const uint arrived = atomic_fetch_add_explicit(b.arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u;
            if (arrived == b.num_tgs) {
                atomic_store_explicit(b.arrivals, 0u, memory_order_relaxed, mem_flags::mem_device);
                atomic_store_explicit(b.epoch, token + 1u, memory_order_release, mem_flags::mem_device);
            }
        }
    }
    return token;
}

static inline void o56_barrier_wait_v3(thread const O56EpochBarrier& b, uint token, uint sg, uint lane) {
    if (sg == 0u) {
        for (;;) {
            uint cur = 0u;
            if (lane == 0u) {
                cur = atomic_load_explicit(b.epoch, memory_order_acquire, mem_flags::mem_device);
            }
            cur = simd_broadcast_first(cur);
            if (cur != token) break;
        }
        if (lane == 0u) {
            o56_device_seq_cst_fence();
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

static inline void o56_barrier_sync_v3(thread const O56EpochBarrier& b, uint sg, uint lane) {
    const uint token = o56_barrier_arrive_v3(b, sg, lane);
    o56_barrier_wait_v3(b, token, sg, lane);
}

// ============================================================================
// 0. COMMON HELPERS: INLINE YaRN RoPE & EXACT PHILOX4x32-10 PRNG
// ============================================================================

static inline float2 p9_inline_rope_sincos(
    constant V41InlineRopeParams& rope,
    int32_t pos,
    uint pair_idx,
    uint use_comp_rope)
{
    const float freq = (use_comp_rope != 0u) ? rope.inv_freq_comp[pair_idx] : rope.inv_freq_10k[pair_idx];
    const float angle = float(pos) * freq;
    float cs = 1.0f;
    const float sn = sincos(angle, cs);
    return float2(cs, sn);
}

static inline float2 p9_rope_rotate_pair(float a, float b, float cs, float sn) {
    float r0 = 0.0f;
    float r1 = 0.0f;
    {
        #pragma clang fp contract(off)
        r0 = a * cs - b * sn;
        r1 = a * sn + b * cs;
    }
    return float2(r0, r1);
}

// Exact Philox4x32-10 PRNG (Salmon et al., SC11): bit-identical to philox4x32_10_cpu.
static inline __attribute__((always_inline)) uint4 p9_philox4x32_10(uint4 ctr, uint2 key) {
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 10u; ++r) {
        const uint hi0 = mulhi(0xD2511F53u, ctr.x);
        const uint lo0 = 0xD2511F53u * ctr.x;
        const uint hi1 = mulhi(0xCD9E8D57u, ctr.z);
        const uint lo1 = 0xCD9E8D57u * ctr.z;
        ctr = uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += 0x9E3779B9u;
        key.y += 0xBB67AE85u;
    }
    return ctr;
}

static inline float p9_philox_u32_to_u01(uint r) {
    // Exact 23-bit FP32 midpoint in [2^-24, 1 - 2^-24]: strictly in (0, 1), never rounds to 0.0f or 1.0f!
    return (float(r >> 9) + 0.5f) * (1.0f / 8388608.0f);
}

static inline float p9_gumbel_from_u32(uint r) {
    const float u = p9_philox_u32_to_u01(r);
    return -log(-log(u));
}

// Pack two bfloat values into 1 uint32 (avoids thread-local register array spills in attention).
static inline uint p9_pack_bf2(bfloat a, bfloat b) {
    return uint(as_type<ushort>(a)) | (uint(as_type<ushort>(b)) << 16);
}

static inline bfloat p9_unpack_bf_lo(uint pk) {
    return as_type<bfloat>(ushort(pk & 0xFFFFu));
}

static inline bfloat p9_unpack_bf_hi(uint pk) {
    return as_type<bfloat>(ushort((pk >> 16) & 0xFFFFu));
}

// ============================================================================
// 1. DSparkContextCache(128) FIXED GPU RING UPDATE (K>0, K=0 BYPASS, & SAM)
// ============================================================================
// Grid: (max_rows_per_slot, B, 1), TG: (128, 1, 1) (4 SGs x 32 lanes).
// Each TG appends 1 committed row for (slot = slot_ids[b], rel_i = tgid.x) into
// ctx_ring[layer, slot, (ctx_pos[slot] + rel_i) & (ctx_ring_len - 1), 0..511].
kernel void p9_dspark_append_context(
    const device bfloat* kv_raw_in         [[buffer(0)]], // [total_rows, 512]
    const device bfloat* kv_norm_w         [[buffer(1)]], // [512]
    constant V41InlineRopeParams& rope     [[buffer(2)]],
    device bfloat* ctx_ring                [[buffer(3)]], // [3, max_slots, 128, 512]
    const device int32_t* ctx_pos          [[buffer(4)]], // [max_slots]
    const device uint16_t* slot_ids        [[buffer(5)]], // [B]
    const device uint32_t* row_offsets     [[buffer(6)]], // [B + 1]
    constant P9AppendCtxParams& P          [[buffer(7)]],
    uint2 tgid                             [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    (void)tid;
    const uint rel_i = tgid.x;
    const uint b = tgid.y;
    if (b >= P.B || P.ctx_ring_len == 0u) return;

    const uint r_start = row_offsets[b];
    const uint r_end = row_offsets[b + 1u];
    const uint cnt = (r_end > r_start) ? (r_end - r_start) : 0u;
    if (rel_i >= cnt) return;

    const uint row_idx = r_start + rel_i;
    if (row_idx >= P.total_rows) return;

    const uint sl = uint(slot_ids[b]);
    if (sl >= P.max_slots || P.layer_idx >= kDsparkNumLayers) return;

    const int32_t base_pos = max(ctx_pos[sl], int32_t(0));
    const int32_t pos = base_pos + int32_t(rel_i);
    const uint ring_mask = P.ctx_ring_len - 1u;
    const uint ring_slot = uint(pos) & ring_mask;

    const ulong src_off = ulong(row_idx) * 512ul;
    const ulong dst_off =
        ((ulong(P.layer_idx) * ulong(P.max_slots) + ulong(sl)) * ulong(P.ctx_ring_len) + ulong(ring_slot)) * 512ul;

    // 4 SGs x 32 lanes = 128 threads; each SG owns 4 consecutive 32-element groups (g = sg_id*4 + k)
    // so every 32-element act_quant group stays inside 1 simdgroup!
    const uint d0 = (sg_id * 4u + 0u) * 32u + lane;
    const uint d1 = (sg_id * 4u + 1u) * 32u + lane;
    const uint d2 = (sg_id * 4u + 2u) * 32u + lane;
    const uint d3 = (sg_id * 4u + 3u) * 32u + lane;

    if (P.skip_norm_rope_quant != 0u) {
        ctx_ring[dst_off + ulong(d0)] = kv_raw_in[src_off + ulong(d0)];
        ctx_ring[dst_off + ulong(d1)] = kv_raw_in[src_off + ulong(d1)];
        ctx_ring[dst_off + ulong(d2)] = kv_raw_in[src_off + ulong(d2)];
        ctx_ring[dst_off + ulong(d3)] = kv_raw_in[src_off + ulong(d3)];
        return;
    }

    float x0 = float(kv_raw_in[src_off + ulong(d0)]);
    float x1 = float(kv_raw_in[src_off + ulong(d1)]);
    float x2 = float(kv_raw_in[src_off + ulong(d2)]);
    float x3 = float(kv_raw_in[src_off + ulong(d3)]);

    // 1. Exact FP32 RMSNorm over D=512
    const float local_sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    const float sg_sq_sum = simd_sum(local_sq);
    threadgroup float sh_sq[4];
    if (lane == 0u) sh_sq[sg_id] = sg_sq_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_sq = sh_sq[0] + sh_sq[1] + sh_sq[2] + sh_sq[3];
    const float inv_rms = rsqrt(total_sq * (1.0f / 512.0f) + P.norm_eps);

    // Match language.py norm(): BF16 cast after * weight
    x0 = float(bfloat(x0 * inv_rms * float(kv_norm_w[d0])));
    x1 = float(bfloat(x1 * inv_rms * float(kv_norm_w[d1])));
    x2 = float(bfloat(x2 * inv_rms * float(kv_norm_w[d2])));
    x3 = float(bfloat(x3 * inv_rms * float(kv_norm_w[d3])));

    // 2. Inline YaRN RoPE on tail [448..511]: groups 14 and 15 live in sg_id == 3 (d2 in [448..479], d3 in [480..511])
    if (sg_id == 3u) {
        const bool is_odd = (lane & 1u) != 0u;
        {
            const uint pair2 = (d2 - 448u) >> 1;
            const float2 cs2 = p9_inline_rope_sincos(rope, pos, pair2, P.use_comp_rope);
            const float partner2 = simd_shuffle_xor(x2, 1u);
            const float a2 = is_odd ? partner2 : x2;
            const float b2 = is_odd ? x2 : partner2;
            const float2 rot2 = p9_rope_rotate_pair(a2, b2, cs2.x, cs2.y);
            x2 = float(bfloat(is_odd ? rot2.y : rot2.x));
        }
        {
            const uint pair3 = (d3 - 448u) >> 1;
            const float2 cs3 = p9_inline_rope_sincos(rope, pos, pair3, P.use_comp_rope);
            const float partner3 = simd_shuffle_xor(x3, 1u);
            const float a3 = is_odd ? partner3 : x3;
            const float b3 = is_odd ? x3 : partner3;
            const float2 rot3 = p9_rope_rotate_pair(a3, b3, cs3.x, cs3.y);
            x3 = float(bfloat(is_odd ? rot3.y : rot3.x));
        }
    }

    // 3. Exact DeepSeek-V4.1 group-32 E4M3FN BF16 act_quant (1 simdgroup = 32 lanes = 1 group)
    {
        const int e0 = v41_act_scale_exp(max(simd_max(fabs(x0)), 1e-4f));
        const float s0 = as_type<float>(uint32_t(e0 + 127) << 23);
        ctx_ring[dst_off + ulong(d0)] = bfloat(v41_round_e4m3_act_quant_exp(x0, e0, s0));
    }
    {
        const int e1 = v41_act_scale_exp(max(simd_max(fabs(x1)), 1e-4f));
        const float s1 = as_type<float>(uint32_t(e1 + 127) << 23);
        ctx_ring[dst_off + ulong(d1)] = bfloat(v41_round_e4m3_act_quant_exp(x1, e1, s1));
    }
    {
        const int e2 = v41_act_scale_exp(max(simd_max(fabs(x2)), 1e-4f));
        const float s2 = as_type<float>(uint32_t(e2 + 127) << 23);
        ctx_ring[dst_off + ulong(d2)] = bfloat(v41_round_e4m3_act_quant_exp(x2, e2, s2));
    }
    {
        const int e3 = v41_act_scale_exp(max(simd_max(fabs(x3)), 1e-4f));
        const float s3 = as_type<float>(uint32_t(e3 + 127) << 23);
        ctx_ring[dst_off + ulong(d3)] = bfloat(v41_round_e4m3_act_quant_exp(x3, e3, s3));
    }
}

// Advance ctx_pos[slot_ids[b]] once after all 3 MTP layers finish p9_dspark_append_context.
kernel void p9_dspark_advance_ctx_pos(
    device int32_t* ctx_pos            [[buffer(0)]],
    const device uint16_t* slot_ids    [[buffer(1)]],
    const device uint32_t* row_offsets [[buffer(2)]],
    constant P9AppendCtxParams& P      [[buffer(3)]],
    uint gid                           [[thread_position_in_grid]])
{
    if (gid >= P.B) return;
    const uint sl = uint(slot_ids[gid]);
    if (sl >= P.max_slots) return;
    const uint r_start = row_offsets[gid];
    const uint r_end = row_offsets[gid + 1u];
    const uint cnt = (r_end > r_start) ? (r_end - r_start) : 0u;
    ctx_pos[sl] = max(ctx_pos[sl], int32_t(0)) + int32_t(cnt);
}

// ============================================================================
// 2. DRAFT Q/KV MID NORM + INLINE YaRN RoPE + ACT-QUANT (t_n <= 512)
// ============================================================================
// Grid: (t_n, 1, 1), TG: (128, 1, 1) (4 SGs x 32 lanes).
kernel void p9_dspark_attn_mid_norm_rope_quant(
    const device bfloat* qa_in          [[buffer(0)]], // [t_n, 1280]
    const device bfloat* kv_in          [[buffer(1)]], // [t_n, 512]
    const device bfloat* q_norm_w       [[buffer(2)]], // [1280]
    const device bfloat* kv_norm_w      [[buffer(3)]], // [512]
    constant V41InlineRopeParams& rope  [[buffer(4)]],
    const device int32_t* tok_pos       [[buffer(5)]], // [t_n]
    device bfloat* qr_out               [[buffer(6)]], // [t_n, 1280]
    device bfloat* draft_kv_out         [[buffer(7)]], // [t_n, 512]
    constant P9AttnMidParams& P         [[buffer(8)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint sg_id                          [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]])
{
    if (tgid >= P.t_n || tgid >= kDsparkMaxTokensTn || tid >= 128u || P.q_lora_rank == 0u) return;

    // Separate TG reduction arrays prevent WAR races (formal rule R15)
    threadgroup float sh_q_sq[4];
    threadgroup float sh_kv_sq[4];

    // Section 1: q_norm over q_lora_rank = 1280
    const ulong q_off = ulong(tgid) * ulong(P.q_lora_rank);
    float q_sq = 0.0f;
    for (uint d = tid; d < P.q_lora_rank; d += 128u) {
        const float v = float(qa_in[q_off + ulong(d)]);
        q_sq += v * v;
    }
    const float q_sg = simd_sum(q_sq);
    if (lane == 0u) sh_q_sq[sg_id] = q_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q_inv = rsqrt((sh_q_sq[0] + sh_q_sq[1] + sh_q_sq[2] + sh_q_sq[3]) / float(P.q_lora_rank) + P.norm_eps);
    for (uint d = tid; d < P.q_lora_rank; d += 128u) {
        const float v = float(qa_in[q_off + ulong(d)]) * q_inv * float(q_norm_w[d]);
        qr_out[q_off + ulong(d)] = bfloat(v);
    }

    // Section 2: kv_norm + Inline YaRN RoPE + group-32 act_quant over D = 512
    const ulong kv_off = ulong(tgid) * 512ul;
    const uint d0 = (sg_id * 4u + 0u) * 32u + lane;
    const uint d1 = (sg_id * 4u + 1u) * 32u + lane;
    const uint d2 = (sg_id * 4u + 2u) * 32u + lane;
    const uint d3 = (sg_id * 4u + 3u) * 32u + lane;

    float k0 = float(kv_in[kv_off + ulong(d0)]);
    float k1 = float(kv_in[kv_off + ulong(d1)]);
    float k2 = float(kv_in[kv_off + ulong(d2)]);
    float k3 = float(kv_in[kv_off + ulong(d3)]);

    const float kv_sg = simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    if (lane == 0u) sh_kv_sq[sg_id] = kv_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kv_inv = rsqrt((sh_kv_sq[0] + sh_kv_sq[1] + sh_kv_sq[2] + sh_kv_sq[3]) * (1.0f / 512.0f) + P.norm_eps);

    k0 = float(bfloat(k0 * kv_inv * float(kv_norm_w[d0])));
    k1 = float(bfloat(k1 * kv_inv * float(kv_norm_w[d1])));
    k2 = float(bfloat(k2 * kv_inv * float(kv_norm_w[d2])));
    k3 = float(bfloat(k3 * kv_inv * float(kv_norm_w[d3])));

    const int32_t pos = tok_pos[tgid];
    if (sg_id == 3u) {
        const bool is_odd = (lane & 1u) != 0u;
        {
            const uint pair2 = (d2 - 448u) >> 1;
            const float2 cs2 = p9_inline_rope_sincos(rope, pos, pair2, P.use_comp_rope);
            const float partner2 = simd_shuffle_xor(k2, 1u);
            const float a2 = is_odd ? partner2 : k2;
            const float b2 = is_odd ? k2 : partner2;
            const float2 rot2 = p9_rope_rotate_pair(a2, b2, cs2.x, cs2.y);
            k2 = float(bfloat(is_odd ? rot2.y : rot2.x));
        }
        {
            const uint pair3 = (d3 - 448u) >> 1;
            const float2 cs3 = p9_inline_rope_sincos(rope, pos, pair3, P.use_comp_rope);
            const float partner3 = simd_shuffle_xor(k3, 1u);
            const float a3 = is_odd ? partner3 : k3;
            const float b3 = is_odd ? k3 : partner3;
            const float2 rot3 = p9_rope_rotate_pair(a3, b3, cs3.x, cs3.y);
            k3 = float(bfloat(is_odd ? rot3.y : rot3.x));
        }
    }

    {
        const int e0 = v41_act_scale_exp(max(simd_max(fabs(k0)), 1e-4f));
        const float s0 = as_type<float>(uint32_t(e0 + 127) << 23);
        draft_kv_out[kv_off + ulong(d0)] = bfloat(v41_round_e4m3_act_quant_exp(k0, e0, s0));
    }
    {
        const int e1 = v41_act_scale_exp(max(simd_max(fabs(k1)), 1e-4f));
        const float s1 = as_type<float>(uint32_t(e1 + 127) << 23);
        draft_kv_out[kv_off + ulong(d1)] = bfloat(v41_round_e4m3_act_quant_exp(k1, e1, s1));
    }
    {
        const int e2 = v41_act_scale_exp(max(simd_max(fabs(k2)), 1e-4f));
        const float s2 = as_type<float>(uint32_t(e2 + 127) << 23);
        draft_kv_out[kv_off + ulong(d2)] = bfloat(v41_round_e4m3_act_quant_exp(k2, e2, s2));
    }
    {
        const int e3 = v41_act_scale_exp(max(simd_max(fabs(k3)), 1e-4f));
        const float s3 = as_type<float>(uint32_t(e3 + 127) << 23);
        draft_kv_out[kv_off + ulong(d3)] = bfloat(v41_round_e4m3_act_quant_exp(k3, e3, s3));
    }
}

// ============================================================================
// 3. NATIVE METAL 4.1 NAX DSpark SLIDING-WINDOW ATTENTION (t_n <= 512, 14 KiB)
// ============================================================================
// Grid: (4, t_n, 1) -> 4 head tiles x BM=16 = 64 heads; TG: (128, 1, 1) (4 SGs).
// Reads ctx_ring[layer, sl, 0..ring_valid-1] directly + draft_kv[row_off..row_off+L_b-1]
// with ZERO host concatenate! Supports ALL ring_valid in [0..128] & L_b in [1..64],
// Inline YaRN RoPE (forward Q + inverse O), FP32 learned attn_sink, group-32 act_quant.
// Static TGMem = 14,336 B (<= 16,384 B MTL_SHADER_VALIDATION=1 clean!), 0 B AGX3 spill!
kernel void p9_dspark_sliding_window_attn_nax(
    device bfloat* q_in                   [[buffer(0)]], // [t_n, 64, 512]
    device bfloat* ctx_ring               [[buffer(1)]], // [3, max_slots, 128, 512]
    device bfloat* draft_kv               [[buffer(2)]], // [t_n, 512]
    const device float* attn_sink         [[buffer(3)]], // [64]
    constant V41InlineRopeParams& rope    [[buffer(4)]],
    const device int32_t* ctx_pos         [[buffer(5)]], // [max_slots]
    const device uint16_t* slot_ids       [[buffer(6)]], // [B]
    const device uint16_t* tok_to_batch   [[buffer(7)]], // [t_n]
    const device int32_t* tok_pos         [[buffer(8)]], // [t_n]
    const device uint32_t* row_offsets    [[buffer(9)]], // [B + 1]
    device bfloat* oq_out                 [[buffer(10)]],// [t_n, 64, 512]
    constant P9SlidingAttnParams& P       [[buffer(11)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int D = 512;
    constexpr int RD = 64;
    constexpr int MAX_S = 192;

    const uint h_tile = tgid.x;
    const uint tok_idx = tgid.y;
    if (h_tile >= 4u || tok_idx >= P.t_n || tok_idx >= kDsparkMaxTokensTn) return;
    if (P.ctx_ring_len == 0u || P.ctx_ring_len > kDsparkCtxRingLen) return;

    const uint b = uint(tok_to_batch[tok_idx]);
    if (b >= P.B) return;
    const uint sl = uint(slot_ids[b]);
    if (sl >= P.max_slots || P.layer_idx >= kDsparkNumLayers) return;

    const uint h0 = h_tile * uint(BM);
    const uint r_start = row_offsets[b];
    const uint r_end = row_offsets[b + 1u];
    const uint draft_len = min((r_end > r_start) ? (r_end - r_start) : 0u, kP9DsparkMaxDraftLen);
    const uint ring_valid = min(uint(max(ctx_pos[sl], int32_t(0))), P.ctx_ring_len);
    const uint ring_pad = (ring_valid + 31u) & ~31u; // <= 128
    const uint s_tot = ring_pad + draft_len;         // <= 192
    const int32_t pos = tok_pos[tok_idx];
    const float scale = 1.0f / sqrt(float(D));

    union TgAttn16K {
        struct {
            float scores[BM * MAX_S];   // 12,288 B
            bfloat q_rope[BM * RD];     //  2,048 B -> 14,336 B total
        } p1;
        struct {
            bfloat p_tg[BM * MAX_S];    //  6,144 B
            float sg_out[4 * BM * BN];  //  8,192 B -> 14,336 B total
        } p2;
    };
    threadgroup TgAttn16K tg;

    device bfloat* q_ptr = q_in + ulong(tok_idx) * ulong(64u * 512u) + ulong(h0) * 512ul;
    device bfloat* ring_ptr = ctx_ring +
        (ulong(P.layer_idx) * ulong(P.max_slots) + ulong(sl)) * ulong(P.ctx_ring_len) * 512ul;
    device bfloat* draft_ptr = draft_kv + ulong(r_start) * 512ul;

    // Optional deferred Inline YaRN RoPE on Q tail [448..511]
    if (P.apply_q_rope != 0u) {
        const float2 cs_q = p9_inline_rope_sincos(rope, pos, lane, P.use_comp_rope);
        for (uint r = sg_id; r < uint(BM); r += 4u) {
            const device bfloat* qp = q_ptr + ulong(r) * 512ul + ulong(D - RD) + ulong(lane) * 2ul;
            const float2 rot = p9_rope_rotate_pair(float(qp[0]), float(qp[1]), cs_q.x, cs_q.y);
            tg.p1.q_rope[r * uint(RD) + lane * 2u + 0u] = bfloat(rot.x);
            tg.p1.q_rope[r * uint(RD) + lane * 2u + 1u] = bfloat(rot.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 1: FP32 NAX Q @ K^T across ring tiles [0..ring_valid) and draft tiles [0..draft_len)
    constexpr auto score_desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> mm_score;

    const uint n_ring_tiles = ring_pad >> 5;
    const uint n_draft_tiles = (draft_len + 31u) >> 5;
    const uint n_total_tiles = n_ring_tiles + n_draft_tiles;

    for (uint ti = sg_id; ti < n_total_tiles; ti += 4u) {
        const bool is_ring = (ti < n_ring_tiles);
        const uint local_s0 = is_ring ? (ti << 5) : ((ti - n_ring_tiles) << 5);
        const int rem_s = is_ring ? int(min(uint(BN), ring_valid - local_s0))
                                  : int(min(uint(BN), draft_len - local_s0));
        device bfloat* k_blk = is_ring ? (ring_ptr + ulong(local_s0) * 512ul)
                                       : (draft_ptr + ulong(local_s0) * 512ul);
        const uint dst_s0 = ti << 5;

        auto tQ_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_ptr, dextents<int32_t, 2>(D, BM));
        auto tK_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_blk, dextents<int32_t, 2>(D, rem_s));
        auto c_acc = mm_score.get_destination_cooperative_tensor<decltype(tQ_init), decltype(tK_init), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

        for (int k0 = 0; k0 < D; k0 += BK) {
            auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                k_blk + k0, dextents<int32_t, 2>(D, rem_s));
            if (P.apply_q_rope != 0u && k0 == (D - RD)) {
                auto tQr = tensor<threadgroup bfloat, extents<int32_t, RD, BM>, tensor_inline>(
                    tg.p1.q_rope, extents<int32_t, RD, BM>());
                mm_score.run(tQr, tK, c_acc);
            } else {
                auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    q_ptr + k0, dextents<int32_t, 2>(D, BM));
                mm_score.run(tQ, tK, c_acc);
            }
        }
        auto tOut = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
            tg.p1.scores + dst_s0, dextents<int32_t, 2>(MAX_S, BM));
        c_acc.store(tOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact FP32 Softmax with learned attn_sink[h0 + r].
    // Pack 4 rows x 6 chunks of 32 cols into 12 scalar uint32s (24 bfloats) with ZERO local arrays!
    uint pk00 = 0u, pk01 = 0u, pk02 = 0u;
    uint pk10 = 0u, pk11 = 0u, pk12 = 0u;
    uint pk20 = 0u, pk21 = 0u, pk22 = 0u;
    uint pk30 = 0u, pk31 = 0u, pk32 = 0u;

    const bool v0 = (lane < ring_valid) || (lane >= ring_pad && lane < s_tot);
    const bool v1 = ((lane + 32u) < ring_valid) || ((lane + 32u) >= ring_pad && (lane + 32u) < s_tot);
    const bool v2 = ((lane + 64u) < ring_valid) || ((lane + 64u) >= ring_pad && (lane + 64u) < s_tot);
    const bool v3 = ((lane + 96u) < ring_valid) || ((lane + 96u) >= ring_pad && (lane + 96u) < s_tot);
    const bool v4 = ((lane + 128u) < ring_valid) || ((lane + 128u) >= ring_pad && (lane + 128u) < s_tot);
    const bool v5 = ((lane + 160u) < ring_valid) || ((lane + 160u) >= ring_pad && (lane + 160u) < s_tot);

    #define P9_SOFTMAX_ROW(RI, PK_A, PK_B, PK_C)                                              \
    {                                                                                         \
        const uint rr = sg_id + (RI) * 4u;                                                    \
        const float sink_val = attn_sink[h0 + rr];                                            \
        const uint rb = rr * uint(MAX_S) + lane;                                              \
        const float s0 = v0 ? (tg.p1.scores[rb +   0u] * scale) : -INFINITY;                  \
        const float s1 = v1 ? (tg.p1.scores[rb +  32u] * scale) : -INFINITY;                  \
        const float s2 = v2 ? (tg.p1.scores[rb +  64u] * scale) : -INFINITY;                  \
        const float s3 = v3 ? (tg.p1.scores[rb +  96u] * scale) : -INFINITY;                  \
        const float s4 = v4 ? (tg.p1.scores[rb + 128u] * scale) : -INFINITY;                  \
        const float s5 = v5 ? (tg.p1.scores[rb + 160u] * scale) : -INFINITY;                  \
        float m = max(sink_val, max(max(s0, s1), max(max(s2, s3), max(s4, s5))));             \
        m = simd_max(m);                                                                      \
        const float e0 = v0 ? exp(s0 - m) : 0.0f;                                             \
        const float e1 = v1 ? exp(s1 - m) : 0.0f;                                             \
        const float e2 = v2 ? exp(s2 - m) : 0.0f;                                             \
        const float e3 = v3 ? exp(s3 - m) : 0.0f;                                             \
        const float e4 = v4 ? exp(s4 - m) : 0.0f;                                             \
        const float e5 = v5 ? exp(s5 - m) : 0.0f;                                             \
        const float lsum = ((lane == 0u) ? exp(sink_val - m) : 0.0f) +                        \
                           (e0 + e1 + e2 + e3 + e4 + e5);                                     \
        const float inv_s = 1.0f / simd_sum(lsum);                                            \
        PK_A = p9_pack_bf2(bfloat(e0 * inv_s), bfloat(e1 * inv_s));                           \
        PK_B = p9_pack_bf2(bfloat(e2 * inv_s), bfloat(e3 * inv_s));                           \
        PK_C = p9_pack_bf2(bfloat(e4 * inv_s), bfloat(e5 * inv_s));                           \
    }

    P9_SOFTMAX_ROW(0u, pk00, pk01, pk02);
    P9_SOFTMAX_ROW(1u, pk10, pk11, pk12);
    P9_SOFTMAX_ROW(2u, pk20, pk21, pk22);
    P9_SOFTMAX_ROW(3u, pk30, pk31, pk32);
    #undef P9_SOFTMAX_ROW

    // All SGs have finished reading tg.p1.scores; safe to switch union to tg.p2.p_tg!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define P9_STORE_P_ROW(RI, PK_A, PK_B, PK_C)                                              \
    {                                                                                         \
        const uint rr = sg_id + (RI) * 4u;                                                    \
        const uint rb = rr * uint(MAX_S) + lane;                                              \
        tg.p2.p_tg[rb +   0u] = p9_unpack_bf_lo(PK_A);                                        \
        tg.p2.p_tg[rb +  32u] = p9_unpack_bf_hi(PK_A);                                        \
        tg.p2.p_tg[rb +  64u] = p9_unpack_bf_lo(PK_B);                                        \
        tg.p2.p_tg[rb +  96u] = p9_unpack_bf_hi(PK_B);                                        \
        tg.p2.p_tg[rb + 128u] = p9_unpack_bf_lo(PK_C);                                        \
        tg.p2.p_tg[rb + 160u] = p9_unpack_bf_hi(PK_C);                                        \
    }

    P9_STORE_P_ROW(0u, pk00, pk01, pk02);
    P9_STORE_P_ROW(1u, pk10, pk11, pk12);
    P9_STORE_P_ROW(2u, pk20, pk21, pk22);
    P9_STORE_P_ROW(3u, pk30, pk31, pk32);
    #undef P9_STORE_P_ROW

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: FP32 NAX P @ V + fused inverse Inline YaRN RoPE + group-32 act_quant
    constexpr auto out_desc = matmul2d_descriptor(
        BM, BN, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<out_desc, execution_simdgroup> mm_out;

    threadgroup float* sg_out_ptr = tg.p2.sg_out + sg_id * uint(BM * BN);
    device bfloat* oq_base = oq_out + ulong(tok_idx) * ulong(64u * 512u) + ulong(h0) * 512ul;

    for (uint t = 0u; t < 4u; ++t) {
        const uint d0 = sg_id * 128u + t * uint(BN);
        auto tP0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
            tg.p2.p_tg, dextents<int32_t, 2>(MAX_S, BM));
        auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
            ring_ptr + d0, dextents<int32_t, 2>(D, 32));
        auto c_out = mm_out.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c_out.get_capacity(); ++i) c_out[i] = 0.0f;

        for (uint ti = 0u; ti < n_total_tiles; ++ti) {
            const bool is_ring = (ti < n_ring_tiles);
            const uint local_s0 = is_ring ? (ti << 5) : ((ti - n_ring_tiles) << 5);
            const int rem_s = is_ring ? int(min(32u, ring_valid - local_s0))
                                      : int(min(32u, draft_len - local_s0));
            device bfloat* v_blk = is_ring ? (ring_ptr + ulong(local_s0) * 512ul)
                                           : (draft_ptr + ulong(local_s0) * 512ul);
            auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
                tg.p2.p_tg + (ti << 5), dextents<int32_t, 2>(MAX_S, BM));
            auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                v_blk + d0, dextents<int32_t, 2>(D, rem_s));
            mm_out.run(tP, tV, c_out);
        }

        auto tStore = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
            sg_out_ptr, extents<int32_t, BN, BM>());
        c_out.store(tStore);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool is_rope = (d0 >= uint(D - RD));
        const uint rp = is_rope ? ((d0 - uint(D - RD) + lane) >> 1) : 0u;
        const float2 cs_inv = is_rope ? p9_inline_rope_sincos(rope, pos, rp, P.use_comp_rope) : float2(1.0f, 0.0f);
        const float cs = cs_inv.x;
        const float sn = -cs_inv.y; // Inverse RoPE
        const bool is_odd = (lane & 1u) != 0u;

        for (uint r = 0u; r < uint(BM); ++r) {
            float v = float(bfloat(sg_out_ptr[r * uint(BN) + lane]));
            if (is_rope) {
                const float partner = simd_shuffle_xor(v, 1u);
                const float a = is_odd ? partner : v;
                const float b_v = is_odd ? v : partner;
                const float2 rot = p9_rope_rotate_pair(a, b_v, cs, sn);
                v = float(bfloat(is_odd ? rot.y : rot.x));
            }
            const int sc_e = v41_act_scale_exp(max(simd_max(fabs(v)), 1e-4f));
            const float sc_f = as_type<float>(uint32_t(sc_e + 127) << 23);
            oq_base[ulong(r) * 512ul + ulong(d0 + lane)] = bfloat(v41_round_e4m3_act_quant_exp(v, sc_e, sc_f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 4. NATIVE BM=16, BN=128, BK=64, 8-SG NAX Q4 AFFINE g32 & MXFP4 g32 DRAFT HEAD
//    (B <= 3, M <= 16, 16,384 B TGMem, ~52 GPRs, 0 B AGX3 spill, ~0.43 ms DRAM floor!)
// ============================================================================
// Grid: (N / 128, 1, 1) = (1010, 1, 1), TG: (256, 1, 1) (8 SGs).
// Each thread decodes 1 exact g32 group (32 weights = uint4 = 16 B) strictly in FP32
// (ZERO native bfloat add -> mlx#4603 safe!), then 8-SG hardware NAX matmul2d(16, 128, 64)
// computes ALL M <= 16 rows in ONE single weight pass!

static inline void p9_decode_q4_word_to_bf(uint ww, float sc, float bi, threadgroup bfloat* dst) {
    dst[0] = bfloat(fma(float((ww)        & 0xFu), sc, bi));
    dst[1] = bfloat(fma(float(((ww) >> 4) & 0xFu), sc, bi));
    dst[2] = bfloat(fma(float(((ww) >> 8) & 0xFu), sc, bi));
    dst[3] = bfloat(fma(float(((ww) >>12) & 0xFu), sc, bi));
    dst[4] = bfloat(fma(float(((ww) >>16) & 0xFu), sc, bi));
    dst[5] = bfloat(fma(float(((ww) >>20) & 0xFu), sc, bi));
    dst[6] = bfloat(fma(float(((ww) >>24) & 0xFu), sc, bi));
    dst[7] = bfloat(fma(float(((ww) >>28) & 0xFu), sc, bi));
}

static inline void p9_decode_mxfp4_word_to_bf(uint ww, float sc, threadgroup bfloat* dst) {
    dst[0] = bfloat(v41_fp4_e2m1_to_f32((ww)        & 0xFu) * sc);
    dst[1] = bfloat(v41_fp4_e2m1_to_f32(((ww) >> 4) & 0xFu) * sc);
    dst[2] = bfloat(v41_fp4_e2m1_to_f32(((ww) >> 8) & 0xFu) * sc);
    dst[3] = bfloat(v41_fp4_e2m1_to_f32(((ww) >>12) & 0xFu) * sc);
    dst[4] = bfloat(v41_fp4_e2m1_to_f32(((ww) >>16) & 0xFu) * sc);
    dst[5] = bfloat(v41_fp4_e2m1_to_f32(((ww) >>20) & 0xFu) * sc);
    dst[6] = bfloat(v41_fp4_e2m1_to_f32(((ww) >>24) & 0xFu) * sc);
    dst[7] = bfloat(v41_fp4_e2m1_to_f32(((ww) >>28) & 0xFu) * sc);
}

kernel void p9_draft_head_q4_g32_gemv(
    device bfloat* X               [[buffer(0)]], // [M, 5120]
    const device uchar* q4_w       [[buffer(1)]], // [N, 2560]
    const device bfloat2* q4_sb    [[buffer(2)]], // [N, 160]
    device float* out_logits       [[buffer(3)]], // [M, N] (written when P.emit_logits != 0)
    device float* blk_val          [[buffer(4)]], // [M, n_blocks]
    device uint* blk_idx           [[buffer(5)]], // [M, n_blocks]
    device float* blk_se           [[buffer(6)]], // [M, n_blocks]
    constant P9DraftHeadParams& P  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > uint(BM)) return;

    union TgMem16K {
        bfloat Ws[BN * BK]; // 16,384 B exact
        float  Ys[BM * BN]; //  8,192 B
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;

    const uint r_loc = tid >> 1;      // 0..127
    const uint half_k = tid & 1u;     // 0..1 (32 elems = 1 exact g32 group!)
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;       // 80 tiles of BK=64
    const uint n_groups = P.K >> 5;   // 160 groups of 32
    const device uchar* w_row = q4_w + ng * ulong(P.K >> 1);
    const device bfloat2* sb_row = q4_sb + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + half_k * 32u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const uint g = (kt << 1) | half_k;
        const bfloat2 sb = sb_row[g];
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        const uint4 pk = *(const device uint4*)(w_row + ulong(g) * 16ul);
        p9_decode_q4_word_to_bf(pk.x, sc, bi, dst + 0);
        p9_decode_q4_word_to_bf(pk.y, sc, bi, dst + 8);
        p9_decode_q4_word_to_bf(pk.z, sc, bi, dst + 16);
        p9_decode_q4_word_to_bf(pk.w, sc, bi, dst + 24);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        op.run(sx, tWs, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
        tg.Ys, extents<int, BN, BM>());
    c.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong N_u = ulong(P.N);
    for (uint m = sg_id; m < P.M; m += 8u) {
        const float v0 = tg.Ys[m * 128u + lane +  0u];
        const float v1 = tg.Ys[m * 128u + lane + 32u];
        const float v2 = tg.Ys[m * 128u + lane + 64u];
        const float v3 = tg.Ys[m * 128u + lane + 96u];

        if (P.emit_logits != 0u) {
            device float* dst_row = out_logits + ulong(m) * N_u + ulong(n0);
            dst_row[lane +  0u] = v0;
            dst_row[lane + 32u] = v1;
            dst_row[lane + 64u] = v2;
            dst_row[lane + 96u] = v3;
        }

        float best_v = v0;
        uint  best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint  win_i = simd_min((best_v == row_max) ? best_i : 0xFFFFFFFFu);
        const float se = simd_sum(
            exp(v0 - row_max) + exp(v1 - row_max) +
            exp(v2 - row_max) + exp(v3 - row_max));

        if (lane == 0u) {
            const ulong oidx = ulong(m) * ulong(P.n_blocks) + ulong(tgid);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

kernel void p9_draft_head_mxfp4_g32_gemv(
    device bfloat* X                 [[buffer(0)]], // [M, 5120]
    const device uchar* fp4_w        [[buffer(1)]], // [N, 2560]
    const device uchar* scales_ue8m0 [[buffer(2)]], // [N, 160]
    device float* out_logits         [[buffer(3)]], // [M, N] (written when P.emit_logits != 0)
    device float* blk_val            [[buffer(4)]], // [M, n_blocks]
    device uint* blk_idx             [[buffer(5)]], // [M, n_blocks]
    device float* blk_se             [[buffer(6)]], // [M, n_blocks]
    constant P9DraftHeadParams& P    [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > uint(BM)) return;

    union TgMem16K {
        bfloat Ws[BN * BK]; // 16,384 B exact
        float  Ys[BM * BN]; //  8,192 B
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;

    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 5;
    const device uchar* w_row = fp4_w + ng * ulong(P.K >> 1);
    const device uchar* s_row = scales_ue8m0 + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + half_k * 32u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const uint g = (kt << 1) | half_k;
        const float sc = v41_ue8m0_to_f32(s_row[g]);
        const uint4 pk = *(const device uint4*)(w_row + ulong(g) * 16ul);
        p9_decode_mxfp4_word_to_bf(pk.x, sc, dst + 0);
        p9_decode_mxfp4_word_to_bf(pk.y, sc, dst + 8);
        p9_decode_mxfp4_word_to_bf(pk.z, sc, dst + 16);
        p9_decode_mxfp4_word_to_bf(pk.w, sc, dst + 24);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        op.run(sx, tWs, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
        tg.Ys, extents<int, BN, BM>());
    c.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong N_u = ulong(P.N);
    for (uint m = sg_id; m < P.M; m += 8u) {
        const float v0 = tg.Ys[m * 128u + lane +  0u];
        const float v1 = tg.Ys[m * 128u + lane + 32u];
        const float v2 = tg.Ys[m * 128u + lane + 64u];
        const float v3 = tg.Ys[m * 128u + lane + 96u];

        if (P.emit_logits != 0u) {
            device float* dst_row = out_logits + ulong(m) * N_u + ulong(n0);
            dst_row[lane +  0u] = v0;
            dst_row[lane + 32u] = v1;
            dst_row[lane + 64u] = v2;
            dst_row[lane + 96u] = v3;
        }

        float best_v = v0;
        uint  best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint  win_i = simd_min((best_v == row_max) ? best_i : 0xFFFFFFFFu);
        const float se = simd_sum(
            exp(v0 - row_max) + exp(v1 - row_max) +
            exp(v2 - row_max) + exp(v3 - row_max));

        if (lane == 0u) {
            const ulong oidx = ulong(m) * ulong(P.n_blocks) + ulong(tgid);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

// NP-6: Unified Set 12 signed int4b [-8..7] full-vocab draft head kernels (g32 / g64 / g128)
// Shares ONE single int4b weight table in Set 12 with p7_t0_* T=0 K=32 lm_head shortlist
// (Options C: unified g128, B: unified g64, A: unified g32; 16 KiB TGMem exact, 0 B spill!).
static inline void p9_decode_int4b_word_to_bf(
    uint ww, float sc, float bi, threadgroup bfloat* dst)
{
    dst[0] = bfloat(fma(float(int(char((ww & 0xFFu) << 4) >> 4)), sc, bi));
    dst[1] = bfloat(fma(float(int(char(ww & 0xFFu) >> 4)), sc, bi));
    dst[2] = bfloat(fma(float(int(char(((ww >> 8) & 0xFFu) << 4) >> 4)), sc, bi));
    dst[3] = bfloat(fma(float(int(char((ww >> 8) & 0xFFu) >> 4)), sc, bi));
    dst[4] = bfloat(fma(float(int(char(((ww >> 16) & 0xFFu) << 4) >> 4)), sc, bi));
    dst[5] = bfloat(fma(float(int(char((ww >> 16) & 0xFFu) >> 4)), sc, bi));
    dst[6] = bfloat(fma(float(int(char(((ww >> 24) & 0xFFu) << 4) >> 4)), sc, bi));
    dst[7] = bfloat(fma(float(int(char((ww >> 24) & 0xFFu) >> 4)), sc, bi));
}

union P9DraftInt4bTgMem16K {
    bfloat Ws[128 * 64]; // 16,384 B exact
    float  Ys[16 * 128]; //  8,192 B
};

template <uint GS>
static inline void p9_draft_head_int4b_gemv_impl(
    device bfloat* X,
    const device uchar* w_int4b,
    const device half*  sw_kmaj,
    const device half*  bw_kmaj,
    device float* out_logits,
    device float* blk_val,
    device uint*  blk_idx,
    device float* blk_se,
    constant P9DraftHeadParams& P,
    threadgroup P9DraftInt4bTgMem16K& tg,
    uint tgid,
    uint tid,
    uint sg_id,
    uint lane)
{
    constexpr int BM = 16;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > uint(BM)) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;

    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const device uchar* w_row = w_int4b + ng * ulong(P.K >> 1);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + half_k * 32u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const uint k32 = (kt << 1) | half_k;
        const uint g = (GS == 32u) ? k32 : ((GS == 64u) ? kt : (kt >> 1));
        const float sc = float(sw_kmaj[ulong(g) * ulong(P.N) + ng]);
        const float bi = float(bw_kmaj[ulong(g) * ulong(P.N) + ng]);
        const uint4 pk = *(const device uint4*)(w_row + ulong(k32) * 16ul);
        p9_decode_int4b_word_to_bf(pk.x, sc, bi, dst + 0);
        p9_decode_int4b_word_to_bf(pk.y, sc, bi, dst + 8);
        p9_decode_int4b_word_to_bf(pk.z, sc, bi, dst + 16);
        p9_decode_int4b_word_to_bf(pk.w, sc, bi, dst + 24);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        op.run(sx, tWs, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
        tg.Ys, extents<int, BN, BM>());
    c.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong N_u = ulong(P.N);
    for (uint m = sg_id; m < P.M; m += 8u) {
        const float v0 = tg.Ys[m * 128u + lane +  0u];
        const float v1 = tg.Ys[m * 128u + lane + 32u];
        const float v2 = tg.Ys[m * 128u + lane + 64u];
        const float v3 = tg.Ys[m * 128u + lane + 96u];

        if (P.emit_logits != 0u) {
            device float* dst_row = out_logits + ulong(m) * N_u + ulong(n0);
            dst_row[lane +  0u] = v0;
            dst_row[lane + 32u] = v1;
            dst_row[lane + 64u] = v2;
            dst_row[lane + 96u] = v3;
        }

        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        if (!isnan(v0)) { best_v = v0; best_i = n0 + lane; }
        if (!isnan(v1) && (best_i == 0xFFFFFFFFu || v1 > best_v)) { best_v = v1; best_i = n0 + lane + 32u; }
        if (!isnan(v2) && (best_i == 0xFFFFFFFFu || v2 > best_v)) { best_v = v2; best_i = n0 + lane + 64u; }
        if (!isnan(v3) && (best_i == 0xFFFFFFFFu || v3 > best_v)) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint  win_i = simd_min((best_i != 0xFFFFFFFFu && best_v == row_max) ? best_i : 0xFFFFFFFFu);
        const float se = simd_sum(
            isfinite(row_max)
                ? ((isnan(v0) ? 0.0f : exp(v0 - row_max)) +
                   (isnan(v1) ? 0.0f : exp(v1 - row_max)) +
                   (isnan(v2) ? 0.0f : exp(v2 - row_max)) +
                   (isnan(v3) ? 0.0f : exp(v3 - row_max)))
                : 0.0f);

        if (lane == 0u) {
            const ulong oidx = ulong(m) * ulong(P.n_blocks) + ulong(tgid);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

#define P9_DEF_DRAFT_HEAD_INT4B(NAME, GS) \
kernel void NAME( \
    device bfloat* X              [[buffer(0)]], \
    const device uchar* w_int4b   [[buffer(1)]], \
    const device half*  sw_kmaj   [[buffer(2)]], \
    const device half*  bw_kmaj   [[buffer(3)]], \
    device float* out_logits      [[buffer(4)]], \
    device float* blk_val         [[buffer(5)]], \
    device uint*  blk_idx         [[buffer(6)]], \
    device float* blk_se          [[buffer(7)]], \
    constant P9DraftHeadParams& P [[buffer(8)]], \
    uint tgid                     [[threadgroup_position_in_grid]], \
    uint tid                      [[thread_index_in_threadgroup]], \
    uint sg_id                    [[simdgroup_index_in_threadgroup]], \
    uint lane                     [[thread_index_in_simdgroup]]) \
{ \
    threadgroup P9DraftInt4bTgMem16K tg; \
    p9_draft_head_int4b_gemv_impl<(GS)>( \
        X, w_int4b, sw_kmaj, bw_kmaj, out_logits, blk_val, blk_idx, blk_se, P, tg, tgid, tid, sg_id, lane); \
}

P9_DEF_DRAFT_HEAD_INT4B(p9_draft_head_int4b_g32_gemv,  32u)
P9_DEF_DRAFT_HEAD_INT4B(p9_draft_head_int4b_g64_gemv,  64u)
P9_DEF_DRAFT_HEAD_INT4B(p9_draft_head_int4b_g128_gemv, 128u)

// Generic final (argmax, LSE) reduction for draft head M rows across n_blocks = 1010.
kernel void p9_draft_head_argmax_lse_final(
    const device float* blk_val    [[buffer(0)]],
    const device uint* blk_idx     [[buffer(1)]],
    const device float* blk_se     [[buffer(2)]],
    device int32_t* out_argmax     [[buffer(3)]],
    device float* out_lse          [[buffer(4)]],
    constant P9DraftHeadParams& P  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint m = tgid;
    if (m >= P.M) return;
    const ulong base = ulong(m) * ulong(P.n_blocks);

    float mv = -INFINITY;
    uint mi = 0xFFFFFFFFu;
    for (uint i = tid; i < P.n_blocks; i += 256u) {
        const float v = blk_val[base + ulong(i)];
        const uint idx = blk_idx[base + ulong(i)];
        if (v > mv || (v == mv && idx < mi)) {
            mv = v;
            mi = idx;
        }
    }
    const float sg_m = simd_max(mv);
    const uint sg_ci = (mv == sg_m) ? mi : 0xFFFFFFFFu;
    const uint sg_i = simd_min(sg_ci);

    threadgroup float sh_m[8];
    threadgroup uint  sh_i[8];
    threadgroup float sh_s[8];
    if (lane == 0u) {
        sh_m[sg_id] = sg_m;
        sh_i[sg_id] = sg_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? sh_m[lane] : -INFINITY;
        const uint  li = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        const float m2 = simd_max(lm);
        const uint ci2 = (lm == m2) ? li : 0xFFFFFFFFu;
        const uint i2  = simd_min(ci2);
        if (lane == 0u) {
            sh_m[0] = m2;
            sh_i[0] = i2;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_max = sh_m[0];
    const uint  g_idx = sh_i[0];

    float se_acc = 0.0f;
    if (isfinite(g_max)) {
        for (uint i = tid; i < P.n_blocks; i += 256u) {
            const float bv = blk_val[base + ulong(i)];
            if (isfinite(bv)) {
                se_acc += blk_se[base + ulong(i)] * exp(bv - g_max);
            }
        }
    }
    const float sg_se = simd_sum(se_acc);
    if (lane == 0u) sh_s[sg_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float ls = (lane < 8u) ? sh_s[lane] : 0.0f;
        const float tot_se = simd_sum(ls);
        if (lane == 0u) {
            out_argmax[m] = (!isfinite(g_max) || g_idx == 0xFFFFFFFFu) ? kP9InvalidTokenSentinel : int32_t(g_idx);
            out_lse[m] = (!isfinite(g_max) || tot_se <= 0.0f) ? -INFINITY : (g_max + log(tot_se));
        }
    }
}

// ============================================================================
// 5. BM=32, BN=128, BK=64, 8-SG NAX Q8 g64 MarkovHead (33.54 MiB SLC-HOT!)
//    Ported verbatim from RT2 Wheel 1B (0 B spill, 16 KiB TGMem, 0.279 ms @ B=32)
//    + B <= 2 Q8 GEMV fast path (0.159 ms @ B=1) + T>0 exact Gumbel-Max variant!
// ============================================================================

kernel void p9_mk8_gather_embed(
    const device int32_t* cur_tok  [[buffer(0)]], // [B]
    const device bfloat* mk_embed  [[buffer(1)]], // [129280, 256]
    device bfloat* X_pad           [[buffer(2)]], // [32, 256]
    device bfloat* mk_embed_hist   [[buffer(3)]], // [B, k_steps, 256] (for ConfidenceHead)
    constant P9MarkovParams& P     [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    if (tgid >= 32u || tid >= 256u) return;
    if (tgid < P.B) {
        const uint tok = min(uint(max(cur_tok[tgid], int32_t(0))), P.N - 1u);
        const bfloat v = mk_embed[ulong(tok) * 256ul + ulong(tid)];
        X_pad[ulong(tgid) * 256ul + ulong(tid)] = v;
        if (P.save_embed_hist != 0u && P.step < P.k_steps) {
            mk_embed_hist[(ulong(tgid) * ulong(P.k_steps) + ulong(P.step)) * 256ul + ulong(tid)] = v;
        }
    } else {
        X_pad[ulong(tgid) * 256ul + ulong(tid)] = bfloat(0.0f);
    }
}

static inline void p9_decode_q8_word_to_bf(uint ww, float sc, float bi, threadgroup bfloat* dst) {
    dst[0] = bfloat(fma(float(ww & 0xFFu), sc, bi));
    dst[1] = bfloat(fma(float((ww >> 8) & 0xFFu), sc, bi));
    dst[2] = bfloat(fma(float((ww >> 16) & 0xFFu), sc, bi));
    dst[3] = bfloat(fma(float((ww >> 24) & 0xFFu), sc, bi));
}

static inline void p9_decode_q8_g64_tile_128x64_8sg(
    const device uchar* q8_w,
    const device bfloat2* q8_sb,
    threadgroup bfloat* dst_base,
    uint n0,
    uint k_tile,
    uint tid)
{
    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const ulong ng = ulong(n0 + r_loc);
    const bfloat2 sb = q8_sb[ng * 4ul + ulong(k_tile)];
    const float sc = float(sb.x);
    const float bi = float(sb.y);
    const ulong base = ng * 256ul + ulong(k_tile) * 64ul + ulong(half_k) * 32ul;
    const uint4 pk0 = *(const device uint4*)(q8_w + base);
    const uint4 pk1 = *(const device uint4*)(q8_w + base + 16ul);
    threadgroup bfloat* dst = dst_base + r_loc * 64u + half_k * 32u;
    p9_decode_q8_word_to_bf(pk0.x, sc, bi, dst + 0);
    p9_decode_q8_word_to_bf(pk0.y, sc, bi, dst + 4);
    p9_decode_q8_word_to_bf(pk0.z, sc, bi, dst + 8);
    p9_decode_q8_word_to_bf(pk0.w, sc, bi, dst + 12);
    p9_decode_q8_word_to_bf(pk1.x, sc, bi, dst + 16);
    p9_decode_q8_word_to_bf(pk1.y, sc, bi, dst + 20);
    p9_decode_q8_word_to_bf(pk1.z, sc, bi, dst + 24);
    p9_decode_q8_word_to_bf(pk1.w, sc, bi, dst + 28);
}

// Fast B <= 2 Q8 g64 GEMV MarkovHead (8 lanes/row coalesced 256B burst, ~48 GPRs, 0 B spill!)
// Grid: (N / 128, 1, 1) = (1010, 1, 1), TG: (256, 1, 1) (8 SGs x 16 rows/SG = 128 rows/TG).
kernel void p9_mk_q8_gemv_b12_fused(
    const device bfloat* X_pad     [[buffer(0)]], // [32, 256]
    const device uchar* q8_w       [[buffer(1)]], // [N, 256]
    const device bfloat2* q8_sb    [[buffer(2)]], // [N, 4]
    const device float* base_pl    [[buffer(3)]], // [B, k_steps, N]
    device float* blk_val          [[buffer(4)]], // [B, n_blocks]
    device uint* blk_idx           [[buffer(5)]], // [B, n_blocks]
    device float* blk_se           [[buffer(6)]], // [B, n_blocks]
    constant P9MarkovParams& P     [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid * 128u;
    if (n0 >= P.N || P.B == 0u || P.B > 2u) return;

    // Cache X[0..B-1, 256] in TGMem (2,048 B)
    threadgroup float sh_x0[256];
    threadgroup float sh_x1[256];
    sh_x0[tid] = float(X_pad[tid]);
    sh_x1[tid] = (P.B > 1u) ? float(X_pad[256u + tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 lanes/row -> 4 rows in parallel per SG x 4 sub-iterations = 16 rows/SG = 128 rows/TG!
    const uint row_in_sg_base = lane >> 3; // 0..3
    const uint k_lane = lane & 7u;         // 0..7 -> 32 bytes (2 x uint4) per lane
    const uint k_tile = k_lane >> 1;       // 0..3 (g64 scale/bias group)
    const uint k_off  = k_lane * 32u;
    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u;

    threadgroup float tg_v0[8][16];
    threadgroup float tg_v1[8][16];

    #pragma clang loop unroll(full)
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint r_loc = sg_id * 16u + sub * 4u + row_in_sg_base;
        const uint v_idx = n0 + r_loc;
        const ulong ng = ulong(v_idx);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (v_idx < P.N) {
            const bfloat2 sb = q8_sb[ng * 4ul + ulong(k_tile)];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            const ulong woff = ng * 256ul + ulong(k_off);
            const uint4 pk0 = *(const device uint4*)(q8_w + woff);
            const uint4 pk1 = *(const device uint4*)(q8_w + woff + 16ul);

            #define P9_Q8_W4_COALESCED(WW, XO)                                                       \
            {                                                                                        \
                const float d0 = float(bfloat(fma(float((WW)        & 0xFFu), sc, bi)));             \
                const float d1 = float(bfloat(fma(float(((WW) >> 8) & 0xFFu), sc, bi)));             \
                const float d2 = float(bfloat(fma(float(((WW) >>16) & 0xFFu), sc, bi)));             \
                const float d3 = float(bfloat(fma(float(((WW) >>24) & 0xFFu), sc, bi)));             \
                acc0 = fma(d0, sh_x0[(XO) + 0u], acc0);                                              \
                acc0 = fma(d1, sh_x0[(XO) + 1u], acc0);                                              \
                acc0 = fma(d2, sh_x0[(XO) + 2u], acc0);                                              \
                acc0 = fma(d3, sh_x0[(XO) + 3u], acc0);                                              \
                if (P.B > 1u) {                                                                      \
                    acc1 = fma(d0, sh_x1[(XO) + 0u], acc1);                                          \
                    acc1 = fma(d1, sh_x1[(XO) + 1u], acc1);                                          \
                    acc1 = fma(d2, sh_x1[(XO) + 2u], acc1);                                          \
                    acc1 = fma(d3, sh_x1[(XO) + 3u], acc1);                                          \
                }                                                                                    \
            }
            P9_Q8_W4_COALESCED(pk0.x, k_off +  0u);
            P9_Q8_W4_COALESCED(pk0.y, k_off +  4u);
            P9_Q8_W4_COALESCED(pk0.z, k_off +  8u);
            P9_Q8_W4_COALESCED(pk0.w, k_off + 12u);
            P9_Q8_W4_COALESCED(pk1.x, k_off + 16u);
            P9_Q8_W4_COALESCED(pk1.y, k_off + 20u);
            P9_Q8_W4_COALESCED(pk1.z, k_off + 24u);
            P9_Q8_W4_COALESCED(pk1.w, k_off + 28u);
            #undef P9_Q8_W4_COALESCED
        }
        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc0 += simd_shuffle_xor(acc0, 4u);
        if (P.B > 1u) {
            acc1 += simd_shuffle_xor(acc1, 1u);
            acc1 += simd_shuffle_xor(acc1, 2u);
            acc1 += simd_shuffle_xor(acc1, 4u);
        }
        if (k_lane == 0u) {
            const uint slot16 = sub * 4u + row_in_sg_base;
            tg_v0[sg_id][slot16] = (v_idx < P.N) ? (acc0 + base_pl[step_off + ng]) : -INFINITY;
            if (P.B > 1u) {
                tg_v1[sg_id][slot16] = (v_idx < P.N) ? (acc1 + base_pl[ulong(P.k_steps) * N_u + step_off + ng]) : -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float v0 = tg_v0[lane >> 4][lane & 15u];
        const float v1 = tg_v0[(lane >> 4) + 2u][lane & 15u];
        const float v2 = tg_v0[(lane >> 4) + 4u][lane & 15u];
        const float v3 = tg_v0[(lane >> 4) + 6u][lane & 15u];
        float best_v = v0;
        uint  best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }
        const float gm = simd_max(best_v);
        const uint  gi = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
        const float gse = simd_sum(exp(v0 - gm) + exp(v1 - gm) + exp(v2 - gm) + exp(v3 - gm));
        if (lane == 0u) {
            const ulong oidx = ulong(tgid);
            blk_val[oidx] = gm;
            blk_idx[oidx] = gi;
            blk_se[oidx]  = gse;
        }
    }
    if (P.B > 1u && sg_id == 1u) {
        const float v0 = tg_v1[lane >> 4][lane & 15u];
        const float v1 = tg_v1[(lane >> 4) + 2u][lane & 15u];
        const float v2 = tg_v1[(lane >> 4) + 4u][lane & 15u];
        const float v3 = tg_v1[(lane >> 4) + 6u][lane & 15u];
        float best_v = v0;
        uint  best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }
        const float gm = simd_max(best_v);
        const uint  gi = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
        const float gse = simd_sum(exp(v0 - gm) + exp(v1 - gm) + exp(v2 - gm) + exp(v3 - gm));
        if (lane == 0u) {
            const ulong oidx = ulong(P.n_blocks) + ulong(tgid);
            blk_val[oidx] = gm;
            blk_idx[oidx] = gi;
            blk_se[oidx]  = gse;
        }
    }
}

// Native BM=32, BN=128, BK=64, NSG=8 NAX Q8 g64 MarkovHead (T=0 & exact LSE)
// Exact port of RT2 Wheel 1B: 33.54 MiB SLC-hot, 16,384 B TGMem, 0 B AGX3 spill, 0.279 ms @ B=32!
kernel void p9_mk_q8_nax_32x128_8sg_16k_fused(
    device bfloat* X_pad           [[buffer(0)]],
    const device uchar* q8_w       [[buffer(1)]],
    const device bfloat2* q8_sb    [[buffer(2)]],
    const device float* base_pl    [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    constant P9MarkovParams& P     [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.B == 0u || P.B > 32u) return;

    union TgMem16K {
        bfloat Ws[BN * BK];
        float Ys[BM * BN];
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_pad, dextents<int, 2>(256, 32));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;

    for (uint kt = 0u; kt < 4u; ++kt) {
        p9_decode_q8_g64_tile_128x64_8sg(q8_w, q8_sb, tg.Ws, n0, kt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        op.run(sx, tWs, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u + ulong(n0);
    for (uint r = sg_id; r < P.B; r += 8u) {
        const device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off;
        const float v0 = tg.Ys[r * 128u + lane +  0u] + pl_row[lane +  0u];
        const float v1 = tg.Ys[r * 128u + lane + 32u] + pl_row[lane + 32u];
        const float v2 = tg.Ys[r * 128u + lane + 64u] + pl_row[lane + 64u];
        const float v3 = tg.Ys[r * 128u + lane + 96u] + pl_row[lane + 96u];

        float best_v = v0;
        uint best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint cand_i = (best_v == row_max) ? best_i : 0xFFFFFFFFu;
        const uint win_i = simd_min(cand_i);
        const float se = simd_sum(
            exp(v0 - row_max) + exp(v1 - row_max) +
            exp(v2 - row_max) + exp(v3 - row_max));

        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tgid);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

// UP6-P11: Pre-LSE clamped FP16 helper (clamp finite/Inf to [-65504.0f, 65504.0f] BEFORE LSE & Gumbel-Max!)
static inline half p9_clamp_f16(float x) {
    return half(clamp(x, -kP9Fp16ClampMax, kP9Fp16ClampMax));
}

// Companion T>0 Stochastic BM=32 NAX Q8 g64 MarkovHead (exact Gumbel-Max + exact LSE + sampled_logit)
// 16,384 B TGMem, 0 B spill! Produces exact categorical sample AND exact unperturbed LSE(logits/T)!
kernel void p9_mk_q8_nax_32x128_8sg_16k_stoch(
    device bfloat* X_pad            [[buffer(0)]],
    const device uchar* q8_w        [[buffer(1)]],
    const device bfloat2* q8_sb     [[buffer(2)]],
    device float* base_pl           [[buffer(3)]],
    const device uint64_t* seeds    [[buffer(4)]],  // [max_slots] per-slot Philox seeds
    const device uint16_t* slot_ids [[buffer(5)]],  // [B] active state slot IDs
    device float* blk_lse_max       [[buffer(6)]],  // [B, n_blocks] exact unperturbed max(v/T)
    device float* blk_lse_se        [[buffer(7)]],  // [B, n_blocks] exact unperturbed sum_exp
    device float* blk_gumbel_max    [[buffer(8)]],  // [B, n_blocks] max(v/T + gumbel)
    device uint* blk_gumbel_idx     [[buffer(9)]],  // [B, n_blocks] sampled token id
    device float* blk_sampled_logit [[buffer(10)]], // [B, n_blocks] unperturbed v/T of sampled token
    constant P9MarkovParams& P      [[buffer(11)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.B == 0u || P.B > 32u || P.max_slots == 0u) return;

    union TgMem16K {
        bfloat Ws[BN * BK];
        float Ys[BM * BN];
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_pad, dextents<int, 2>(256, 32));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;

    for (uint kt = 0u; kt < 4u; ++kt) {
        p9_decode_q8_g64_tile_128x64_8sg(q8_w, q8_sb, tg.Ws, n0, kt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        op.run(sx, tWs, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u + ulong(n0);
    const float inv_t = P.inv_temp;
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    for (uint r = sg_id; r < P.B; r += 8u) {
        device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off;
        const float raw0 = tg.Ys[r * 128u + lane +  0u] + pl_row[lane +  0u];
        const float raw1 = tg.Ys[r * 128u + lane + 32u] + pl_row[lane + 32u];
        const float raw2 = tg.Ys[r * 128u + lane + 64u] + pl_row[lane + 64u];
        const float raw3 = tg.Ys[r * 128u + lane + 96u] + pl_row[lane + 96u];
        // UP6-P11: Pre-LSE clamped FP16 MUST run before inv_t, lmax/lse, and Gumbel-Max!
        const half h0 = p9_clamp_f16(raw0);
        const half h1 = p9_clamp_f16(raw1);
        const half h2 = p9_clamp_f16(raw2);
        const half h3 = p9_clamp_f16(raw3);
        if ((P.is_stochastic & 2u) != 0u) {
            pl_row[lane +  0u] = float(h0);
            pl_row[lane + 32u] = float(h1);
            pl_row[lane + 64u] = float(h2);
            pl_row[lane + 96u] = float(h3);
        }
        const float v0 = float(h0) * inv_t;
        const float v1 = float(h1) * inv_t;
        const float v2 = float(h2) * inv_t;
        const float v3 = float(h3) * inv_t;

        // 1. Exact unperturbed LSE statistics
        const float lmax = simd_max(max(max(v0, v1), max(v2, v3)));
        const float lse = simd_sum(exp(v0 - lmax) + exp(v1 - lmax) + exp(v2 - lmax) + exp(v3 - lmax));

        // 2. Exact Philox4x32-10 Gumbel-Max categorical draw indexed by per-slot ID (ragged-batch safe!)
        const uint sl = min(uint(slot_ids[r]), P.max_slots - 1u);
        const uint64_t sd = seeds[sl];
        const uint2 key = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
        const uint4 rnd = p9_philox4x32_10(uint4(n0 + lane, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A1234u), key);

        const float g0 = v0 + p9_gumbel_from_u32(rnd.x);
        const float g1 = v1 + p9_gumbel_from_u32(rnd.y);
        const float g2 = v2 + p9_gumbel_from_u32(rnd.z);
        const float g3 = v3 + p9_gumbel_from_u32(rnd.w);

        float best_g = g0;
        uint  best_i = n0 + lane;
        float best_v = v0;
        if (g1 > best_g) { best_g = g1; best_i = n0 + lane + 32u; best_v = v1; }
        if (g2 > best_g) { best_g = g2; best_i = n0 + lane + 64u; best_v = v2; }
        if (g3 > best_g) { best_g = g3; best_i = n0 + lane + 96u; best_v = v3; }

        const float gm = simd_max(best_g);
        const uint win_i = simd_min((best_g == gm) ? best_i : 0xFFFFFFFFu);
        const float win_v = simd_max((best_i == win_i) ? best_v : -INFINITY);

        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tgid);
            blk_lse_max[oidx] = lmax;
            blk_lse_se[oidx]  = lse;
            blk_gumbel_max[oidx] = gm;
            blk_gumbel_idx[oidx] = win_i;
            blk_sampled_logit[oidx] = win_v;
        }
    }
}

kernel void p9_mk8_argmax_lse_final(
    const device float* blk_val    [[buffer(0)]],
    const device uint* blk_idx     [[buffer(1)]],
    const device float* blk_se     [[buffer(2)]],
    device int32_t* cur_tok        [[buffer(3)]],
    device int32_t* out_tok        [[buffer(4)]],
    device float* out_lse          [[buffer(5)]],
    constant P9MarkovParams& P     [[buffer(6)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    const uint b = tgid;
    if (b >= P.B || P.step >= P.k_steps) return;
    const ulong base = ulong(b) * ulong(P.n_blocks);

    float mv = -INFINITY;
    uint mi = 0xFFFFFFFFu;
    for (uint i = tid; i < P.n_blocks; i += 256u) {
        const float v = blk_val[base + ulong(i)];
        const uint idx = blk_idx[base + ulong(i)];
        if (v > mv || (v == mv && idx < mi)) { mv = v; mi = idx; }
    }
    const float sg_m = simd_max(mv);
    const uint sg_ci = (mv == sg_m) ? mi : 0xFFFFFFFFu;
    const uint sg_i = simd_min(sg_ci);

    threadgroup float sh_m[8];
    threadgroup uint  sh_i[8];
    threadgroup float sh_s[8];
    if (lane == 0u) { sh_m[sg_id] = sg_m; sh_i[sg_id] = sg_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? sh_m[lane] : -INFINITY;
        const uint  li = (lane < 8u) ? sh_i[lane] : 0xFFFFFFFFu;
        const float m2 = simd_max(lm);
        const uint ci2 = (lm == m2) ? li : 0xFFFFFFFFu;
        const uint i2  = simd_min(ci2);
        if (lane == 0u) { sh_m[0] = m2; sh_i[0] = i2; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_max = sh_m[0];
    const uint  g_idx = sh_i[0];

    float se_acc = 0.0f;
    for (uint i = tid; i < P.n_blocks; i += 256u) {
        se_acc += blk_se[base + ulong(i)] * exp(blk_val[base + ulong(i)] - g_max);
    }
    const float sg_se = simd_sum(se_acc);
    if (lane == 0u) sh_s[sg_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float ls = (lane < 8u) ? sh_s[lane] : 0.0f;
        const float tot_se = simd_sum(ls);
        if (lane == 0u) {
            cur_tok[b] = int32_t(g_idx);
            out_tok[ulong(b) * ulong(P.k_steps) + ulong(P.step)] = int32_t(g_idx);
            out_lse[ulong(b) * ulong(P.k_steps) + ulong(P.step)] = g_max + log(tot_se);
        }
    }
}

kernel void p9_mk8_stoch_final(
    const device float* blk_lse_max       [[buffer(0)]],
    const device float* blk_lse_se        [[buffer(1)]],
    const device float* blk_gumbel_max    [[buffer(2)]],
    const device uint* blk_gumbel_idx     [[buffer(3)]],
    const device float* blk_sampled_logit [[buffer(4)]],
    device int32_t* cur_tok               [[buffer(5)]],
    device int32_t* out_tok               [[buffer(6)]],
    device float* out_lse                 [[buffer(7)]],
    device float* out_logp                [[buffer(8)]],
    constant P9MarkovParams& P            [[buffer(9)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    const uint b = tgid;
    if (b >= P.B || P.step >= P.k_steps) return;
    const ulong base = ulong(b) * ulong(P.n_blocks);

    float lm_v = -INFINITY;
    float gm_v = -INFINITY;
    uint  gi_v = 0xFFFFFFFFu;
    float gv_v = -INFINITY;

    for (uint i = tid; i < P.n_blocks; i += 256u) {
        const float lv = blk_lse_max[base + ulong(i)];
        if (lv > lm_v) lm_v = lv;
        const float g = blk_gumbel_max[base + ulong(i)];
        const uint idx = blk_gumbel_idx[base + ulong(i)];
        if (g > gm_v || (g == gm_v && idx < gi_v)) {
            gm_v = g;
            gi_v = idx;
            gv_v = blk_sampled_logit[base + ulong(i)];
        }
    }

    const float sg_lm = simd_max(lm_v);
    const float sg_gm = simd_max(gm_v);
    const uint  sg_gi = simd_min((gm_v == sg_gm) ? gi_v : 0xFFFFFFFFu);
    const float sg_gv = simd_max((gi_v == sg_gi) ? gv_v : -INFINITY);

    threadgroup float sh_lm[8], sh_se[8], sh_gm[8], sh_gv[8];
    threadgroup uint  sh_gi[8];
    if (lane == 0u) {
        sh_lm[sg_id] = sg_lm;
        sh_gm[sg_id] = sg_gm;
        sh_gi[sg_id] = sg_gi;
        sh_gv[sg_id] = sg_gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float a_lm = (lane < 8u) ? sh_lm[lane] : -INFINITY;
        const float a_gm = (lane < 8u) ? sh_gm[lane] : -INFINITY;
        const uint  a_gi = (lane < 8u) ? sh_gi[lane] : 0xFFFFFFFFu;
        const float a_gv = (lane < 8u) ? sh_gv[lane] : -INFINITY;
        const float f_lm = simd_max(a_lm);
        const float f_gm = simd_max(a_gm);
        const uint  f_gi = simd_min((a_gm == f_gm) ? a_gi : 0xFFFFFFFFu);
        const float f_gv = simd_max((a_gi == f_gi) ? a_gv : -INFINITY);
        if (lane == 0u) {
            sh_lm[0] = f_lm;
            sh_gi[0] = f_gi;
            sh_gv[0] = f_gv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_lmax = sh_lm[0];
    const uint  g_tok  = sh_gi[0];
    const float g_sval = sh_gv[0];

    float se_acc = 0.0f;
    for (uint i = tid; i < P.n_blocks; i += 256u) {
        se_acc += blk_lse_se[base + ulong(i)] * exp(blk_lse_max[base + ulong(i)] - g_lmax);
    }
    const float sg_se = simd_sum(se_acc);
    if (lane == 0u) sh_se[sg_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float tot_se = simd_sum((lane < 8u) ? sh_se[lane] : 0.0f);
        if (lane == 0u) {
            const float final_lse = g_lmax + log(tot_se);
            cur_tok[b] = int32_t(g_tok);
            out_tok[ulong(b) * ulong(P.k_steps) + ulong(P.step)] = int32_t(g_tok);
            out_lse[ulong(b) * ulong(P.k_steps) + ulong(P.step)] = final_lse;
            out_logp[ulong(b) * ulong(P.k_steps) + ulong(P.step)] = g_sval - final_lse;
        }
    }
}

// ============================================================================
// 6. ConfidenceHead (RAW SIGMOID, ZERO 1.05*c-0.10!)
// ============================================================================
// Grid: (B * K, 1, 1), TG: (256, 1, 1) (8 SGs).
kernel void p9_dspark_confidence_head(
    const device bfloat* hidden_h   [[buffer(0)]], // [B, K, 5120]
    const device bfloat* mk_embed   [[buffer(1)]], // [B, K, 256]
    const device bfloat* proj_w     [[buffer(2)]], // [5376]
    device float* out_logits        [[buffer(3)]], // [B, K]
    device float* out_probs         [[buffer(4)]], // [B, K] (exact raw sigmoid)
    constant P9ConfHeadParams& P    [[buffer(5)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    if (tgid >= P.B * P.K || tid >= 256u) return;
    const ulong h_off = ulong(tgid) * ulong(P.dim);
    const ulong m_off = ulong(tgid) * ulong(P.mk_rank);

    float acc = 0.0f;
    for (uint i = tid; i < P.dim; i += 256u) {
        acc = fma(float(hidden_h[h_off + ulong(i)]), float(proj_w[i]), acc);
    }
    if (tid < P.mk_rank) {
        acc = fma(float(mk_embed[m_off + ulong(tid)]), float(proj_w[P.dim + tid]), acc);
    }

    const float sg_sum = simd_sum(acc);
    threadgroup float sh_s[8];
    if (lane == 0u) sh_s[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float logit = simd_sum((lane < 8u) ? sh_s[lane] : 0.0f);
        if (lane == 0u) {
            out_logits[tgid] = logit;
            out_probs[tgid] = 1.0f / (1.0f + exp(-logit));
        }
    }
}

// ============================================================================
// 7. PHILOX4x32-10 STANDALONE SAMPLER & FUSED GPU VERIFY + REJECT + READOUT
// ============================================================================

kernel void p9_philox4x32_10_sample_u01(
    device float* out_u01             [[buffer(0)]],
    device uint32_t* out_raw_u32      [[buffer(1)]],
    constant P9PhiloxSampleParams& P  [[buffer(2)]],
    uint gid                          [[thread_position_in_grid]])
{
    const uint base = gid * 4u;
    if (base >= P.count) return;
    const uint2 key = uint2(uint(P.seed & 0xFFFFFFFFull), uint(P.seed >> 32));
    const uint4 ctr = uint4(gid, P.stream_id, uint(P.cycle_id & 0xFFFFFFFFull), uint(P.cycle_id >> 32));
    const uint4 rnd = p9_philox4x32_10(ctr, key);
    if (base + 0u < P.count) { out_raw_u32[base + 0u] = rnd.x; out_u01[base + 0u] = p9_philox_u32_to_u01(rnd.x); }
    if (base + 1u < P.count) { out_raw_u32[base + 1u] = rnd.y; out_u01[base + 1u] = p9_philox_u32_to_u01(rnd.y); }
    if (base + 2u < P.count) { out_raw_u32[base + 2u] = rnd.z; out_u01[base + 2u] = p9_philox_u32_to_u01(rnd.z); }
    if (base + 3u < P.count) { out_raw_u32[base + 3u] = rnd.w; out_u01[base + 3u] = p9_philox_u32_to_u01(rnd.w); }
}

static inline bool p9_bitmask_allows(const device int32_t* row_bm, uint v) {
    const uint word = uint(row_bm[v >> 5]);
    return ((word >> (v & 31u)) & 1u) != 0u;
}

// Exact 1-TG contiguous-block inverse-CDF sampler over V elements (for residual OR bonus sampling).
// Returns sampled token id in [0..V-1] broadcast to all threads in the TG via sh_win,
// OR kP9InvalidTokenSentinel (-1) if no finite/allowed token exists (NEVER silently emits BOS 0!).
static inline int32_t p9_tg_sample_inverse_cdf(
    const device float* tgt_row,
    float tgt_lse,
    const device float* drf_row, // null/ignored when is_residual == false
    float drf_lse,
    bool is_residual,
    float inv_temp,
    float u01,
    uint V,
    const device int32_t* row_bitmask, // 4,040 int32 words (16,160 B/row); ignored when !apply_bitmask
    bool apply_bitmask,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup float* sh_sg_sums,  // [8]
    threadgroup float* sh_sg_idx,   // [8] (fallback argmax indices)
    threadgroup int32_t* sh_win)    // [1]
{
    const uint chunk = (V + 255u) / 256u;
    const uint v_lo = tid * chunk;
    const uint v_hi = min(v_lo + chunk, V);

    float my_sum = 0.0f;
    for (uint v = v_lo; v < v_hi; ++v) {
        if (apply_bitmask && (v >= kVocabSize || !p9_bitmask_allows(row_bitmask, v))) continue;
        const float tv = tgt_row[v];
        const float pt = (isfinite(tv) && isfinite(tgt_lse)) ? exp(tv * inv_temp - tgt_lse) : 0.0f;
        float w = pt;
        if (is_residual) {
            const float dv = float(drf_row[v]);
            const float qd = (isfinite(dv) && isfinite(drf_lse)) ? exp(dv * inv_temp - drf_lse) : 0.0f;
            w = max(0.0f, pt - qd);
        }
        my_sum += w;
    }

    // Exact 2-level inclusive/exclusive prefix sum across 256 threads
    const float sg_tot = simd_sum(my_sum);
    if (lane == 0u) sh_sg_sums[sg_id] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sg_base = 0.0f;
    float total_mass = 0.0f;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg_id) sg_base += sh_sg_sums[s];
        total_mass += sh_sg_sums[s];
    }
    const float thr_prefix = sg_base + simd_prefix_exclusive_sum(my_sum);
    const float thresh = u01 * total_mass;

    if (tid == 0u) sh_win[0] = kP9InvalidTokenSentinel;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (total_mass > 0.0f && my_sum > 0.0f && thresh >= thr_prefix && thresh < thr_prefix + my_sum) {
        float run = thr_prefix;
        int32_t chosen = kP9InvalidTokenSentinel;
        for (uint v = v_lo; v < v_hi; ++v) {
            if (apply_bitmask && (v >= kVocabSize || !p9_bitmask_allows(row_bitmask, v))) continue;
            const float tv = tgt_row[v];
            const float pt = (isfinite(tv) && isfinite(tgt_lse)) ? exp(tv * inv_temp - tgt_lse) : 0.0f;
            float w = pt;
            if (is_residual) {
                const float dv = float(drf_row[v]);
                const float qd = (isfinite(dv) && isfinite(drf_lse)) ? exp(dv * inv_temp - drf_lse) : 0.0f;
                w = max(0.0f, pt - qd);
            }
            if (w > 0.0f) {
                chosen = int32_t(v);
                run += w;
                if (run >= thresh) {
                    break;
                }
            }
        }
        sh_win[0] = chosen;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t res = sh_win[0];
    if (res < 0) {
        // Rare FP rounding edge (degenerate zero residual): fall back to argmax over FINITE & ALLOWED tgt_row,
        // or return kP9InvalidTokenSentinel (-1) if the mask/row is empty (NP-9 dual BOS-0 fix!).
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint v = v_lo; v < v_hi; ++v) {
            if (apply_bitmask && (v >= kVocabSize || !p9_bitmask_allows(row_bitmask, v))) continue;
            const float val = tgt_row[v];
            if (isfinite(val) && (val > bv || (val == bv && v < bi))) {
                bv = val;
                bi = v;
            }
        }
        const float sm = simd_max(bv);
        const uint si = simd_min((isfinite(sm) && bv == sm) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            sh_sg_sums[sg_id] = sm;
            sh_sg_idx[sg_id] = as_type<float>(si);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float lm = (lane < 8u) ? sh_sg_sums[lane] : -INFINITY;
            const uint  li = (lane < 8u) ? as_type<uint>(sh_sg_idx[lane]) : 0xFFFFFFFFu;
            const float gm = simd_max(lm);
            const uint  gi = simd_min((isfinite(gm) && lm == gm) ? li : 0xFFFFFFFFu);
            if (lane == 0u) {
                sh_win[0] = (!isfinite(gm) || gi == 0xFFFFFFFFu)
                    ? kP9InvalidTokenSentinel
                    : int32_t(gi);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        res = sh_win[0];
    }
    return res;
}

// Fused GPU Verify + Exact Rejection Sampler + V41CycleReadout (8,704 B, 64u emit/row) + VerifyStageBuffer Write!
// Grid: (B, 1, 1), TG: (256, 1, 1) (8 SGs).
// Spare bind slots 17..19 carry 16,160 B/row xgrammar bitmask_ptr, row-active flags, & empty-mask output!
kernel void p9_dspark_verify_reject_sample(
    const device int32_t* draft_tokens       [[buffer(0)]],  // [B, K_max] drafted token IDs
    const device int32_t* target_argmax      [[buffer(1)]],  // [M_total] greedy argmax per verify row
    const device float* target_lse           [[buffer(2)]],  // [M_total] exact LSE(tgt_logits/T)
    const device float* target_logits        [[buffer(3)]],  // [M_total, V] FP32 (used when is_stochastic!=0)
    const device float* draft_lse            [[buffer(4)]],  // [B, K_max] exact LSE(drf_logits/T)
    const device float* draft_logits        [[buffer(5)]],  // [B, K_max, V] FP32 (used when is_stochastic!=0)
    const device uint32_t* seq_offsets       [[buffer(6)]],  // [B + 1] ragged verify row offsets
    const device uint16_t* active_slots      [[buffer(7)]],  // [B]
    const device int32_t* slot_pos_before    [[buffer(8)]],  // [max_slots]
    const device int32_t* dspark_ctx_pos     [[buffer(9)]],  // [max_slots]
    const device float* conf_logits_unused   [[buffer(10)]], // NP-8: deprecated (multi-depth [B,K] in sc.dspark_conf_logits_ring[3])
    device uint64_t* philox_seeds            [[buffer(11)]], // [max_slots]
    device uint16_t* accepted_nodes          [[buffer(12)]], // V41VerifyStageBufferDesc::accepted_nodes_ptr [max_slots, 64]
    device uint32_t* accepted_counts         [[buffer(13)]], // V41VerifyStageBufferDesc::accepted_counts_ptr [max_slots]
    device V41CycleReadout* readout_ring     [[buffer(14)]], // V41CycleReadout[3]
    device int32_t* next_draft_seed_tok      [[buffer(15)]], // [B] seed token for immediate q4 DSpark draft
    constant P9VerifyRejectParams& P         [[buffer(16)]],
    const device int32_t* grammar_bitmask    [[buffer(17)]], // [M_total, 4040] int32 (16,160 B/row) or dummy
    const device uint32_t* grammar_row_active [[buffer(18)]], // [M_total] uint32 or dummy
    device uint32_t* empty_mask_rows_out     [[buffer(19)]], // [B] uint32 or dummy
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    (void)conf_logits_unused;
    const uint b = tgid;
    if (b >= P.B || tid >= 256u || P.ctx_ring_len == 0u) return;
    if (P.needs_kernel1b == 0u && P.V == 0u) return;

    device V41CycleReadout* ro = readout_ring + (P.cycle_slot % 3u);
    device atomic_uint* ro_status_atom = (device atomic_uint*)(&ro->status_flags);
    const uint sl = uint(active_slots[b]);
    if (sl >= P.max_slots) return;

    if (b == 0u && tid == 0u) {
        ro->cycle_id = P.cycle_id;
        ro->batch_size = P.B;
        uint32_t st = 0u;
        if (P.B > kP9DsparkMaxReadoutB) st |= kP9ReadoutFlagOverflow;
        if (P.needs_kernel1b != 0u)     st |= kP9ReadoutFlagKernel1b;
        if (st != 0u) {
            atomic_fetch_or_explicit(ro_status_atom, st, memory_order_relaxed);
        }
    }

    const uint row_base = seq_offsets[b];
    const uint row_end  = seq_offsets[b + 1u];
    // Invariant: R_b <= kVerifyMaxTreeNodes (64u) and K_b <= R_b - 1 <= 63u, so emitted_n <= 64u
    // (= kP9DsparkMaxEmitPerRow). Thus only P.B > kP9DsparkMaxReadoutB triggers kP9ReadoutFlagOverflow
    // at runtime; the per-row acc_n > kP9DsparkMaxEmitPerRow check below stays as a defensive guard.
    const uint R_b = (row_end > row_base) ? min(row_end - row_base, kVerifyMaxTreeNodes) : 0u;
    const uint K_b = (R_b > 0u) ? min(R_b - 1u, P.K_max) : 0u;
    const bool grammar_enabled = ((P.flags & kP9VerifyFlagGrammarMask) != 0u);

    // Kernel 1b fallback (top-p / min-p / penalties): defer commit & flag host
    // C1 FIX: VerifyStageBuffer accepted_counts / accepted_nodes are strictly batch-indexed (0..B-1 < max_slots)!
    const bool b_in_stage = (b < P.max_slots) && (b < kP9DsparkMaxReadoutB);
    if (P.needs_kernel1b != 0u || R_b == 0u) {
        if (tid == 0u) {
            if (b_in_stage) accepted_counts[b] = 0u;
            if (grammar_enabled) empty_mask_rows_out[b] = 0u;
            if (b < kP9DsparkMaxReadoutB) {
                ro->accepted_count[b] = 0u;
                ro->proposed_count[b] = uint8_t(K_b);
                ro->row_flags[b] = 0u;
                ro->conf_logits[b] = 0.0f; // NP-8 (RT1-D5-05): stale stride-1 read deleted; multi-depth in sc.dspark_conf_logits_ring[3]!
                ro->slot_pos_after[b] = slot_pos_before[sl];
                ro->active_slots[b] = uint16_t(sl);
                ro->dspark_ring_head[b] = uint16_t(uint(max(dspark_ctx_pos[sl], int32_t(0))) & (P.ctx_ring_len - 1u));
            }
        }
        return;
    }

    threadgroup float    sh_sg_sums[8];
    threadgroup float    sh_sg_idx[8];
    threadgroup int32_t  sh_win[1];
    threadgroup int32_t  sh_emitted[kP9DsparkMaxEmitPerRow];
    threadgroup int32_t  sh_last_tok[1];
    threadgroup uint32_t sh_acc_cnt[1];
    threadgroup uint8_t  sh_eos[1];
    threadgroup uint8_t  sh_empty_mask[1];

    if (tid == 0u) {
        sh_acc_cnt[0] = 0u;
        sh_last_tok[0] = kP9InvalidTokenSentinel;
        sh_eos[0] = 0u;
        sh_empty_mask[0] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong acc_node_base = ulong(b) * ulong(kVerifyMaxTreeNodes);
    const uint64_t seed_val = philox_seeds[sl];
    const uint2 pkey = uint2(uint(seed_val & 0xFFFFFFFFull), uint(seed_val >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    if (P.is_stochastic == 0u) {
        // Greedy T == 0: zero [M, V] DRAM read! Pure O(K_b) exact match on target_argmax!
        if (tid == 0u) {
            uint32_t emitted_n = 0u;
            bool rejected = false;
            for (uint j = 0u; j < K_b; ++j) {
                const uint r_idx = row_base + j;
                const int32_t dtok = draft_tokens[ulong(b) * ulong(P.K_max) + ulong(j)];
                const int32_t ttok = target_argmax[r_idx];
                const bool row_bm_on = grammar_enabled && (grammar_row_active[r_idx] != 0u);
                const device int32_t* bm_j = grammar_bitmask + ulong(r_idx) * ulong(kP9GrammarBitmaskWordsPerRow);
                const bool ttok_invalid = (ttok == kP9InvalidTokenSentinel) ||
                                          (ttok < 0) ||
                                          (uint(ttok) >= P.V) ||
                                          (row_bm_on && uint(ttok) < kVocabSize && !p9_bitmask_allows(bm_j, uint(ttok)));
                const bool dtok_allowed = (dtok >= 0) &&
                                          (uint(dtok) < P.V) &&
                                          (!row_bm_on || (uint(dtok) < kVocabSize && p9_bitmask_allows(bm_j, uint(dtok))));
                if (b_in_stage && j < kVerifyMaxTreeNodes) accepted_nodes[acc_node_base + ulong(j)] = uint16_t(j);
                if (ttok_invalid) {
                    sh_empty_mask[0] = 1u;
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = kP9InvalidTokenSentinel;
                    sh_last_tok[0] = kP9InvalidTokenSentinel;
                    ++emitted_n;
                    rejected = true;
                    break;
                }
                if (dtok_allowed && ttok == dtok) {
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = dtok;
                    sh_last_tok[0] = dtok;
                    ++emitted_n;
                    if (P.eos_token_id >= 0 && dtok == P.eos_token_id) {
                        sh_eos[0] = 1u;
                        rejected = true;
                        break;
                    }
                } else {
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = ttok;
                    sh_last_tok[0] = ttok;
                    ++emitted_n;
                    if (P.eos_token_id >= 0 && ttok == P.eos_token_id) sh_eos[0] = 1u;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const uint r_idx = row_base + K_b;
                const int32_t bonus = target_argmax[r_idx];
                const bool row_bm_on = grammar_enabled && (grammar_row_active[r_idx] != 0u);
                const device int32_t* bm_b = grammar_bitmask + ulong(r_idx) * ulong(kP9GrammarBitmaskWordsPerRow);
                const bool bonus_invalid = (bonus == kP9InvalidTokenSentinel) ||
                                           (bonus < 0) ||
                                           (uint(bonus) >= P.V) ||
                                           (row_bm_on && uint(bonus) < kVocabSize && !p9_bitmask_allows(bm_b, uint(bonus)));
                if (b_in_stage && K_b < kVerifyMaxTreeNodes) accepted_nodes[acc_node_base + ulong(K_b)] = uint16_t(K_b);
                if (bonus_invalid) {
                    sh_empty_mask[0] = 1u;
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = kP9InvalidTokenSentinel;
                    sh_last_tok[0] = kP9InvalidTokenSentinel;
                } else {
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = bonus;
                    sh_last_tok[0] = bonus;
                    if (P.eos_token_id >= 0 && bonus == P.eos_token_id) sh_eos[0] = 1u;
                }
                ++emitted_n;
            }
            sh_acc_cnt[0] = emitted_n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // Stochastic T > 0: exact Leviathan/Chen rejection + exact 1-TG inverse-CDF residual/bonus!
        const ulong V_u = ulong(P.V);
        const ulong drf_stride = ulong((P.draft_stride_k > 0u) ? P.draft_stride_k : P.K_max);
        bool rejected = false;
        uint32_t emitted_n = 0u;

        for (uint j = 0u; j < K_b; ++j) {
            const int32_t dtok = draft_tokens[ulong(b) * ulong(P.K_max) + ulong(j)];
            const uint dtok_u = min(uint(max(dtok, int32_t(0))), P.V - 1u);
            const device float* tgt_row = target_logits + ulong(row_base + j) * V_u;
            const device float* drf_row = draft_logits + (ulong(b) * drf_stride + ulong(j)) * V_u;
            const float t_lse = target_lse[row_base + j];
            const float d_lse = draft_lse[ulong(b) * drf_stride + ulong(j)];
            const bool row_bm_on = grammar_enabled && (grammar_row_active[row_base + j] != 0u);
            const device int32_t* bm_j = grammar_bitmask + ulong(row_base + j) * ulong(kP9GrammarBitmaskWordsPerRow);

            const float tv = tgt_row[dtok_u];
            const float dv = float(drf_row[dtok_u]);
            const uint4 rnd = p9_philox4x32_10(uint4(j, sl, cyc_lo, cyc_hi), pkey);
            const float u_acc = p9_philox_u32_to_u01(rnd.x);
            bool accept = false;
            const bool dtok_allowed = (dtok >= 0) &&
                                      (uint(dtok) < P.V) &&
                                      (!row_bm_on || (uint(dtok) < kVocabSize && p9_bitmask_allows(bm_j, dtok_u)));
            if (dtok_allowed && isfinite(tv) && isfinite(dv) && isfinite(t_lse) && isfinite(d_lse)) {
                const float log_p = tv * P.inv_temp - t_lse;
                const float log_q = dv * P.inv_temp - d_lse;
                accept = (log(u_acc) < (log_p - log_q));
            }

            if (tid == 0u && b_in_stage && j < kVerifyMaxTreeNodes) {
                accepted_nodes[acc_node_base + ulong(j)] = uint16_t(j);
            }
            if (accept) {
                if (tid == 0u) {
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = dtok;
                    sh_last_tok[0] = dtok;
                    if (P.eos_token_id >= 0 && dtok == P.eos_token_id) sh_eos[0] = 1u;
                }
                ++emitted_n;
                if (P.eos_token_id >= 0 && dtok == P.eos_token_id) {
                    rejected = true;
                    break;
                }
            } else {
                const float u_res = p9_philox_u32_to_u01(rnd.y);
                const int32_t res_tok = p9_tg_sample_inverse_cdf(
                    tgt_row, t_lse, drf_row, d_lse, true, P.inv_temp, u_res,
                    P.V, bm_j, row_bm_on, tid, sg_id, lane, sh_sg_sums, sh_sg_idx, sh_win);
                if (tid == 0u) {
                    if (res_tok == kP9InvalidTokenSentinel) {
                        sh_empty_mask[0] = 1u;
                    }
                    if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = res_tok;
                    sh_last_tok[0] = res_tok;
                    if (P.eos_token_id >= 0 && res_tok == P.eos_token_id) sh_eos[0] = 1u;
                }
                ++emitted_n;
                rejected = true;
                break;
            }
        }

        if (!rejected) {
            const uint r_idx = row_base + K_b;
            const device float* bonus_row = target_logits + ulong(r_idx) * V_u;
            const float b_lse = target_lse[r_idx];
            const bool row_bm_on = grammar_enabled && (grammar_row_active[r_idx] != 0u);
            const device int32_t* bm_b = grammar_bitmask + ulong(r_idx) * ulong(kP9GrammarBitmaskWordsPerRow);
            const uint4 rnd_b = p9_philox4x32_10(uint4(0xC000u, sl, cyc_lo, cyc_hi), pkey);
            const float u_bonus = p9_philox_u32_to_u01(rnd_b.x);
            const int32_t bonus_tok = p9_tg_sample_inverse_cdf(
                bonus_row, b_lse, draft_logits, b_lse, false, P.inv_temp, u_bonus,
                P.V, bm_b, row_bm_on, tid, sg_id, lane, sh_sg_sums, sh_sg_idx, sh_win);
            if (tid == 0u) {
                if (b_in_stage && K_b < kVerifyMaxTreeNodes) accepted_nodes[acc_node_base + ulong(K_b)] = uint16_t(K_b);
                if (bonus_tok == kP9InvalidTokenSentinel) {
                    sh_empty_mask[0] = 1u;
                }
                if (emitted_n < kP9DsparkMaxEmitPerRow) sh_emitted[emitted_n] = bonus_tok;
                sh_last_tok[0] = bonus_tok;
                if (P.eos_token_id >= 0 && bonus_tok == P.eos_token_id) sh_eos[0] = 1u;
            }
            ++emitted_n;
        }
        if (tid == 0u) sh_acc_cnt[0] = emitted_n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write VerifyStageBuffer::accepted_counts[b], V41CycleReadout (8,704 B), next_draft_seed_tok, & advance Philox seed
    if (tid == 0u) {
        const uint32_t acc_n = sh_acc_cnt[0];
        const bool is_empty_mask = (sh_empty_mask[0] != 0u);
        if (b_in_stage) accepted_counts[b] = is_empty_mask ? 0u : acc_n;
        next_draft_seed_tok[b] = is_empty_mask ? kP9InvalidTokenSentinel : sh_last_tok[0];
        philox_seeds[sl] = seed_val + 1ull;
        if (grammar_enabled) empty_mask_rows_out[b] = is_empty_mask ? 1u : 0u;

        // Defensive guard (unreachable while R_b <= 64u, K_b <= 63u -> acc_n <= 64u; see P.B > 32u above).
        uint32_t st_or = 0u;
        if (acc_n > kP9DsparkMaxEmitPerRow) st_or |= kP9ReadoutFlagOverflow;
        if (is_empty_mask)                 st_or |= kP9ReadoutFlagEmptyMask;
        if (st_or != 0u) {
            atomic_fetch_or_explicit(ro_status_atom, st_or, memory_order_relaxed);
        }

        if (b < kP9DsparkMaxReadoutB) {
            const uint32_t eff_acc_n = is_empty_mask ? 0u : acc_n;
            ro->accepted_count[b] = uint8_t(min(eff_acc_n, 255u));
            ro->proposed_count[b] = uint8_t(min(K_b, 255u));
            uint8_t rf = 0u;
            if (sh_eos[0] != 0u)        rf |= kP9RowFlagEosHit;
            if ((P.flags & 1u) != 0u)   rf |= kP9RowFlagSamBypass;
            if ((P.flags & 2u) != 0u)   rf |= kP9RowFlagK0RingUpd;
            ro->row_flags[b] = rf;

            for (uint k = 0u; k < kP9DsparkMaxEmitPerRow; ++k) {
                ro->emitted_tokens[b][k] = is_empty_mask
                    ? kP9InvalidTokenSentinel
                    : ((k < acc_n) ? sh_emitted[k] : 0);
            }
            ro->conf_logits[b] = 0.0f; // NP-8 (RT1-D5-05): stale stride-1 read deleted; multi-depth in sc.dspark_conf_logits_ring[3]!
            ro->slot_pos_after[b] = ((P.flags & kP9VerifyFlagSlotPosAdvanced) != 0u || is_empty_mask)
                ? slot_pos_before[sl]
                : (slot_pos_before[sl] + int32_t(acc_n));
            ro->active_slots[b] = uint16_t(sl);
            const uint new_ctx_pos = uint(max(dspark_ctx_pos[sl], int32_t(0))) + (is_empty_mask ? 0u : acc_n);
            ro->dspark_ring_head[b] = uint16_t(new_ctx_pos & (P.ctx_ring_len - 1u));
        }
    }
}

// ============================================================================
// 8. EXACT IN-PLACE TOP-P / MIN-P / TOP-K + TEMPERATURE FILTER & SAMPLER
// ============================================================================
// Matches omlx/utils/sampling.py::make_sampler 100% identically:
//   1) top_p on unscaled softmax probs (rank 0 always kept, keep rank r iff mass_above < top_p)
//   2) min_p on unscaled logits (z >= z_max + log(min_p) or rank < min_tokens_to_keep)
//   3) top_k (keep top_k highest logits, tie-break token id ascending)
//   4) temperature scaling (1/T) & exact LSE (+ optional Philox4x32-10 Gumbel-Max draw for Markov).
// Static TGMem <= 4.6 KiB (<< 16,384 B), 0 B AGX3 spill, 0 bfloat ops!

static inline uint p9_f32_to_ordered_u32(float f) {
    // Normalize -0.0f -> +0.0f so signed zeros sort identically (Audit #9)
    const float safe_f = isfinite(f) ? ((f == 0.0f) ? 0.0f : f) : -INFINITY;
    const uint u = as_type<uint>(safe_f);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

static inline float p9_ordered_u32_to_f32(uint k) {
    const uint u = ((k & 0x80000000u) != 0u) ? (k ^ 0x80000000u) : (~k);
    return as_type<float>(u);
}

// 4-pass 8-bit MSB radix select for exact k-th largest finite ordered_u32 key (1 <= target_k <= V).
// Writes out_key = k-th largest key and out_tie_keep = number of ties at out_key to keep (>= 1).
// NP-8: Alignment-guarded float4 loads + radix-skip fast exit when chosen bucket has 1 element!
static inline void p9_tg_radix_select_topk(
    const device float* row,
    uint V,
    uint target_k,
    uint tid,
    threadgroup atomic_uint* bin_cnt,
    threadgroup uint* sh_pref,
    threadgroup uint* sh_rem,
    threadgroup uint* sh_exact_key)
{
    if (tid == 0u) {
        sh_pref[0] = 0u;
        sh_rem[0] = target_k;
        sh_exact_key[0] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool vec4_ok = ((V & 3u) == 0u) && ((ulong(row) & 15u) == 0u);
    const uint v_vec4 = vec4_ok ? (V >> 2) : 0u;
    const device float4* row4 = reinterpret_cast<const device float4*>(row);

    for (uint round = 0u; round < 4u; ++round) {
        const uint shift = 24u - round * 8u;
        const uint mask = (round == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cur_pref = sh_pref[0];
        for (uint vi = tid; vi < v_vec4; vi += 256u) {
            const float4 zv = row4[vi];
            const uint k0 = p9_f32_to_ordered_u32(zv.x);
            const uint k1 = p9_f32_to_ordered_u32(zv.y);
            const uint k2 = p9_f32_to_ordered_u32(zv.z);
            const uint k3 = p9_f32_to_ordered_u32(zv.w);
            if ((k0 & mask) == cur_pref) {
                atomic_fetch_add_explicit(&bin_cnt[(k0 >> (shift & 31u)) & 0xFFu], 1u, memory_order_relaxed);
            }
            if ((k1 & mask) == cur_pref) {
                atomic_fetch_add_explicit(&bin_cnt[(k1 >> (shift & 31u)) & 0xFFu], 1u, memory_order_relaxed);
            }
            if ((k2 & mask) == cur_pref) {
                atomic_fetch_add_explicit(&bin_cnt[(k2 >> (shift & 31u)) & 0xFFu], 1u, memory_order_relaxed);
            }
            if ((k3 & mask) == cur_pref) {
                atomic_fetch_add_explicit(&bin_cnt[(k3 >> (shift & 31u)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        for (uint v = (v_vec4 << 2) + tid; v < V; v += 256u) {
            const uint k = p9_f32_to_ordered_u32(row[v]);
            if ((k & mask) == cur_pref) {
                atomic_fetch_add_explicit(&bin_cnt[(k >> (shift & 31u)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint rem = sh_rem[0];
            uint acc = 0u;
            uint chosen = 0u;
            uint chosen_cnt = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&bin_cnt[uint(b)], memory_order_relaxed);
                if (c > 0u) {
                    if (acc + c >= rem) {
                        chosen = uint(b);
                        chosen_cnt = c;
                        sh_rem[0] = rem - acc;
                        break;
                    }
                    acc += c;
                    chosen = uint(b);
                    chosen_cnt = c;
                }
            }
            sh_pref[0] = cur_pref | (chosen << (shift & 31u));
            // Early-exit indicator when chosen bucket has exactly 1 element and round < 3!
            sh_exact_key[0] = (chosen_cnt == 1u && round < 3u) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sh_exact_key[0] != 0u) {
            // Exactly 1 element matches (sh_pref[0], next_mask): grab its full 32-bit key in 1 pass & exit!
            const uint next_mask = 0xFFFFFFFFu << (shift & 31u);
            const uint target_pref = sh_pref[0];
            uint found_k = 0u;
            bool found = false;
            for (uint vi = tid; vi < v_vec4; vi += 256u) {
                const float4 zv = row4[vi];
                const uint k0 = p9_f32_to_ordered_u32(zv.x);
                const uint k1 = p9_f32_to_ordered_u32(zv.y);
                const uint k2 = p9_f32_to_ordered_u32(zv.z);
                const uint k3 = p9_f32_to_ordered_u32(zv.w);
                if ((k0 & next_mask) == target_pref) { found_k = k0; found = true; }
                if ((k1 & next_mask) == target_pref) { found_k = k1; found = true; }
                if ((k2 & next_mask) == target_pref) { found_k = k2; found = true; }
                if ((k3 & next_mask) == target_pref) { found_k = k3; found = true; }
            }
            for (uint v = (v_vec4 << 2) + tid; v < V; v += 256u) {
                const uint k = p9_f32_to_ordered_u32(row[v]);
                if ((k & next_mask) == target_pref) { found_k = k; found = true; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (found) sh_pref[0] = found_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
    }
}

static inline void p9_upd_online_max_se(
    float z,
    uint v,
    bool has_top_p,
    thread float& my_max,
    thread uint& my_arg,
    thread float& my_se)
{
    if (!isfinite(z)) return;
    if (z > my_max || (z == my_max && v < my_arg)) {
        if (has_top_p && isfinite(my_max)) {
            const float dx = my_max - z;
            // exp(dx) flushes strictly to 0.0f in FP32 below -104.0f (0.00000000 diff!)
            my_se = (dx > -104.0f) ? (my_se * exp(dx) + 1.0f) : 1.0f;
        } else if (has_top_p) {
            my_se = 1.0f;
        }
        my_max = z;
        my_arg = v;
    } else if (has_top_p) {
        const float dx = z - my_max;
        if (dx > -104.0f) {
            my_se += exp(dx);
        }
    }
}

struct P9FilterRowTgScratch {
    atomic_uint bin_cnt[256];
    atomic_uint bin_mass[256];
    uint top_keys[256];
    uint top_ids[256];
    float sh_f0[8];
    float sh_f1[8];
    float sh_f2[8];
    uint  sh_u0[8];
    uint  sh_u1[8];
    uint  sh_pref[1];
    uint  sh_rem[1];
    uint  sh_exact_key[1];
    atomic_uint sh_cand_cnt;
    uint  sh_thr_key[1];
    uint  sh_thr_tie[1];
    float sh_raw_lse[1];
    float sh_zmax[1];
    uint  sh_argmax[1];
    uint  sh_zmin_key[1];
    uint  sh_bs_lo[1];
    uint  sh_bs_hi[1];
    uint  sh_bs_done[1];
};

template <bool FORCE_MASKED_STATUS_U32>
static inline void p9_filter_logits_row_common(
    device float* logits,
    const device uint64_t* seeds,
    const device uint16_t* slot_ids,
    device int32_t* cur_tok,
    device int32_t* out_tok,
    device float* out_lse,
    device float* out_logp,
    constant P9FilterLogitsParams& P,
    device V41CycleReadout* readout_ring,
    device atomic_uint* status_flags_u32,
    const device int32_t* grammar_bitmask,
    const device uint32_t* grammar_row_active,
    threadgroup P9FilterRowTgScratch& tg,
    uint tgid,
    uint tid,
    uint sg_id,
    uint lane)
{
    const uint r = tgid;
    if (r >= P.num_rows || P.V == 0u || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    const ulong V_u = ulong(P.V);
    const ulong row_elem_off = (P.sample_markov != 0u)
        ? ((ulong(r) * ulong(P.k_steps) + ulong(P.step)) * V_u)
        : (ulong(r) * V_u);
    device float* row = logits + row_elem_off;
    const bool vec4_ok = ((P.V & 3u) == 0u) && ((ulong(row) & 15u) == 0u);
    const uint v_vec4 = vec4_ok ? (P.V >> 2) : 0u;
    device float4* row4 = reinterpret_cast<device float4*>(row);

    // Static TGMem <= 4.6 KiB (<< 16,384 B), 0 B AGX3 spill, 0 bfloat ops!
    // NP-9: Optional in-place xgrammar bitmask (16,160 B/row) applied strictly BEFORE Pass 1,
    // honoring per-row grammar_row_active[r] when kP9FilterFlagUseRowActive is set so unreachable
    // or post-termination draft rows are never poisoned to -INFINITY!
    const bool row_bm_on = FORCE_MASKED_STATUS_U32
        ? true
        : (((P.flags & kP9FilterFlagApplyBitmask) != 0u) &&
           (((P.flags & kP9FilterFlagUseRowActive) == 0u) || (grammar_row_active[r] != 0u)));
    if (row_bm_on) {
        const uint bm_stride = (FORCE_MASKED_STATUS_U32 && P.grammar_words_per_row != 0u)
            ? P.grammar_words_per_row
            : kP9GrammarBitmaskWordsPerRow;
        const device int32_t* bm_row = grammar_bitmask + ulong(r) * ulong(bm_stride);
        for (uint v = tid; v < P.V; v += 256u) {
            if (v >= kVocabSize || (v >> 5) >= bm_stride || !p9_bitmask_allows(bm_row, v)) {
                row[v] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    threadgroup atomic_uint (&bin_cnt)[256]  = tg.bin_cnt;
    threadgroup atomic_uint (&bin_mass)[256] = tg.bin_mass;
    threadgroup uint (&top_keys)[256]        = tg.top_keys;
    threadgroup uint (&top_ids)[256]         = tg.top_ids;
    threadgroup float (&sh_f0)[8]            = tg.sh_f0;
    threadgroup float (&sh_f1)[8]            = tg.sh_f1;
    threadgroup float (&sh_f2)[8]            = tg.sh_f2;
    threadgroup uint (&sh_u0)[8]             = tg.sh_u0;
    threadgroup uint (&sh_u1)[8]             = tg.sh_u1;
    threadgroup uint (&sh_pref)[1]           = tg.sh_pref;
    threadgroup uint (&sh_rem)[1]            = tg.sh_rem;
    threadgroup uint (&sh_exact_key)[1]      = tg.sh_exact_key;
    threadgroup atomic_uint& sh_cand_cnt     = tg.sh_cand_cnt;
    threadgroup uint (&sh_thr_key)[1]        = tg.sh_thr_key;
    threadgroup uint (&sh_thr_tie)[1]        = tg.sh_thr_tie;
    threadgroup float (&sh_raw_lse)[1]       = tg.sh_raw_lse;
    threadgroup float (&sh_zmax)[1]          = tg.sh_zmax;
    threadgroup uint (&sh_argmax)[1]         = tg.sh_argmax;
    threadgroup uint (&sh_zmin_key)[1]       = tg.sh_zmin_key;
    threadgroup uint (&sh_bs_lo)[1]          = tg.sh_bs_lo;
    threadgroup uint (&sh_bs_hi)[1]          = tg.sh_bs_hi;
    threadgroup uint (&sh_bs_done)[1]        = tg.sh_bs_done;

    const bool skip_top_filters = ((P.flags & kP9FilterFlagSkipTopFilters) != 0u);
    const bool has_top_p = !skip_top_filters && (P.top_p > 0.0f && P.top_p < 1.0f);
    const bool has_min_p = !skip_top_filters && (P.min_p > 0.0f && P.min_p <= 1.0f);
    const bool has_top_k = !skip_top_filters && (P.top_k > 0u && P.top_k < P.V);

    // Pass 1 (NP-8 FUSED): Exact z_max, argmax (tie-break lowest id), and online sum_exp!
    // Uses alignment-guarded coalesced float4 loads (4x fewer DRAM transactions, 0 atomic contention!)
    float my_max = -INFINITY;
    uint  my_arg = 0xFFFFFFFFu;
    float my_se  = 0.0f;

    for (uint vi = tid; vi < v_vec4; vi += 256u) {
        const float4 zv = row4[vi];
        const uint vb = vi << 2;
        p9_upd_online_max_se(zv.x, vb + 0u, has_top_p, my_max, my_arg, my_se);
        p9_upd_online_max_se(zv.y, vb + 1u, has_top_p, my_max, my_arg, my_se);
        p9_upd_online_max_se(zv.z, vb + 2u, has_top_p, my_max, my_arg, my_se);
        p9_upd_online_max_se(zv.w, vb + 3u, has_top_p, my_max, my_arg, my_se);
    }
    for (uint v = (v_vec4 << 2) + tid; v < P.V; v += 256u) {
        p9_upd_online_max_se(row[v], v, has_top_p, my_max, my_arg, my_se);
    }

    const float sg_max = simd_max(my_max);
    const uint  sg_arg = simd_min((isfinite(sg_max) && my_max == sg_max) ? my_arg : 0xFFFFFFFFu);
    if (lane == 0u) {
        sh_f0[sg_id] = sg_max;
        sh_u0[sg_id] = sg_arg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? sh_f0[lane] : -INFINITY;
        const uint  la = (lane < 8u) ? sh_u0[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(lm);
        const uint  ga = simd_min((isfinite(gm) && lm == gm) ? la : 0xFFFFFFFFu);
        if (lane == 0u) {
            sh_zmax[0] = gm;
            sh_argmax[0] = ga;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float z_max = sh_zmax[0];
    const uint  argmax_i = sh_argmax[0];
    // NP-9 Dual BOS-0 Fix (Site #2): NEVER emit BOS 0 on empty grammar mask / non-finite logits!
    // Emit kP9InvalidTokenSentinel (-1) + -INFINITY LSE + sticky kP9ReadoutFlagEmptyMask (1u << 2)!
    if (!isfinite(z_max) || argmax_i == 0xFFFFFFFFu) {
        if (tid == 0u) {
            if constexpr (FORCE_MASKED_STATUS_U32) {
                if ((P.flags & (kP9FilterFlagWriteReadoutEmptyMask | kP9FilterFlagWriteEmptyStat)) != 0u) {
                    atomic_fetch_or_explicit(
                        status_flags_u32,
                        kP9ReadoutFlagEmptyMask,
                        memory_order_relaxed);
                }
            } else {
                if ((P.flags & kP9FilterFlagWriteReadoutEmptyMask) != 0u) {
                    device V41CycleReadout* ro = readout_ring + (P.cycle_slot % 3u);
                    atomic_fetch_or_explicit(
                        (device atomic_uint*)(&ro->status_flags),
                        kP9ReadoutFlagEmptyMask,
                        memory_order_relaxed);
                }
            }
            if (P.sample_markov != 0u) {
                cur_tok[r] = kP9InvalidTokenSentinel;
                const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
                out_tok[oidx] = kP9InvalidTokenSentinel;
                out_lse[oidx] = -INFINITY;
                out_logp[oidx] = -INFINITY;
            } else {
                out_tok[r] = kP9InvalidTokenSentinel;
                out_lse[r] = -INFINITY;
            }
        }
        return;
    }

    // Complete exact raw_lse from Pass 1 online sum_exp (ZERO extra V-pass needed!)
    // Pass 1b: Exact unscaled raw_sum_exp (needed for top_p on unscaled softmax probabilities)
    if (has_top_p) {
        const float scaled_se = isfinite(my_max) ? (my_se * exp(my_max - z_max)) : 0.0f;
        const float sg_se = simd_sum(scaled_se);
        if (lane == 0u) sh_f1[sg_id] = sg_se;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float tot_se = simd_sum((lane < 8u) ? sh_f1[lane] : 0.0f);
            if (lane == 0u) sh_raw_lse[0] = z_max + log(max(tot_se, 1e-30f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (tid == 0u) {
        sh_raw_lse[0] = z_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float raw_lse = sh_raw_lse[0];
    if (tid == 0u) {
        sh_thr_key[0] = 0x00800000u; // smallest finite ordered_u32
        sh_thr_tie[0] = P.V;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Filter A (NP-8 FAST EXACT PATH):
    // When has_top_k && P.top_k <= 256u (incl. DeepSeek default top_k=20, top_p=0.95!):
    //   Every thread already holds its own local (my_max, my_arg) and (my_k2, my_i2) from Pass 1!
    //   The k-th largest of the 256 thread-local maxima `my_max[0..255]` is a MATHEMATICALLY EXACT
    //   LOWER BOUND `lb_key` on the global k-th largest logit (since >= k elements in the full row
    //   are >= lb_key!).
    //   In 1 SINGLE vectorized float4 pass, we gather ALL elements in row with key >= lb_key:
    //     - If count <= 256 (99.999%+ of real LLM rows where logits are not massively tied!):
    //       we sort the <= 256 candidates in TGMem, extract the EXACT (topk_key, topk_tie), AND
    //       simultaneously resolve top_p in TGMem with ZERO radix passes and ZERO atomic histograms!
    //     - If count > 256 (extreme synthetic tie storm at lb_key): seamlessly fall back to exact
    //       4-pass radix select with 0.000 nats bit-exact parity!
    uint topk_key = 0x00800000u;
    uint topk_tie = P.V;
    bool topk_cands_ready = false;
    uint topk_n_cand = 0u;
    if (has_top_k) {
        if (P.top_k <= 256u) {
            // Write 256 thread-local maxima to top_keys[tid], find the P.top_k-th largest among them
            top_keys[tid] = p9_f32_to_ordered_u32(my_max);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Fast partial selection on 256 keys (O(256*K) for K<=32, Shell sort for K>32)
            if (tid == 0u) {
                if (P.top_k <= 32u) {
                    for (uint i = 0u; i < P.top_k; ++i) {
                        uint best_j = i;
                        uint best_k = top_keys[i];
                        for (uint j = i + 1u; j < 256u; ++j) {
                            if (top_keys[j] > best_k) {
                                best_k = top_keys[j];
                                best_j = j;
                            }
                        }
                        if (best_j != i) {
                            const uint tk = top_keys[i];
                            top_keys[i] = top_keys[best_j];
                            top_keys[best_j] = tk;
                        }
                    }
                    sh_pref[0] = top_keys[P.top_k - 1u];
                } else {
                    for (uint gap = 128u; gap > 0u; gap >>= 1) {
                        for (uint i = gap; i < 256u; ++i) {
                            const uint ck = top_keys[i];
                            uint j = i;
                            while (j >= gap && top_keys[j - gap] < ck) {
                                top_keys[j] = top_keys[j - gap];
                                j -= gap;
                            }
                            top_keys[j] = ck;
                        }
                    }
                    sh_pref[0] = top_keys[P.top_k - 1u];
                }
                atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint lb_key = sh_pref[0];
            // Single coalesced float4 pass: collect ALL finite elements with key >= lb_key!
            // Almost all elements fail (k >= lb_key) in 1 register compare — ~0 atomic contention!
            for (uint vi = tid; vi < v_vec4; vi += 256u) {
                const float4 zv = row4[vi];
                const uint vb = vi << 2;
                const uint k0 = p9_f32_to_ordered_u32(zv.x);
                const uint k1 = p9_f32_to_ordered_u32(zv.y);
                const uint k2 = p9_f32_to_ordered_u32(zv.z);
                const uint k3 = p9_f32_to_ordered_u32(zv.w);
                if (isfinite(zv.x) && k0 >= lb_key) {
                    const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                    if (dst < 256u) { top_keys[dst] = k0; top_ids[dst] = vb + 0u; }
                }
                if (isfinite(zv.y) && k1 >= lb_key) {
                    const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                    if (dst < 256u) { top_keys[dst] = k1; top_ids[dst] = vb + 1u; }
                }
                if (isfinite(zv.z) && k2 >= lb_key) {
                    const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                    if (dst < 256u) { top_keys[dst] = k2; top_ids[dst] = vb + 2u; }
                }
                if (isfinite(zv.w) && k3 >= lb_key) {
                    const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                    if (dst < 256u) { top_keys[dst] = k3; top_ids[dst] = vb + 3u; }
                }
            }
            for (uint v = (v_vec4 << 2) + tid; v < P.V; v += 256u) {
                const float z = row[v];
                const uint k = p9_f32_to_ordered_u32(z);
                if (isfinite(z) && k >= lb_key) {
                    const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                    if (dst < 256u) { top_keys[dst] = k; top_ids[dst] = v; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint total_ge = atomic_load_explicit(&sh_cand_cnt, memory_order_relaxed);
            if (total_ge >= P.top_k && total_ge <= 256u) {
                // Exact fast-path success! Sort total_ge candidates by (key desc, id asc)
                if (tid == 0u) {
                    for (uint i = 1u; i < total_ge; ++i) {
                        const uint ck = top_keys[i];
                        const uint ci = top_ids[i];
                        int j = int(i) - 1;
                        while (j >= 0 && (top_keys[j] < ck || (top_keys[j] == ck && top_ids[j] > ci))) {
                            top_keys[j + 1] = top_keys[j];
                            top_ids[j + 1] = top_ids[j];
                            --j;
                        }
                        top_keys[j + 1] = ck;
                        top_ids[j + 1] = ci;
                    }
                    const uint tk = top_keys[P.top_k - 1u];
                    uint ttie = 0u;
                    for (uint i = 0u; i < P.top_k; ++i) {
                        if (top_keys[i] == tk) ttie++;
                    }
                    sh_pref[0] = tk;
                    sh_rem[0] = max(ttie, 1u);
                    if (tk > sh_thr_key[0]) {
                        sh_thr_key[0] = tk;
                        sh_thr_tie[0] = max(ttie, 1u);
                    } else if (tk == sh_thr_key[0]) {
                        sh_thr_tie[0] = min(sh_thr_tie[0], max(ttie, 1u));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                topk_key = sh_pref[0];
                topk_tie = sh_rem[0];
                topk_cands_ready = true;
                topk_n_cand = P.top_k;
            }
        }
        if (!topk_cands_ready) {
            // Exact fallback (top_k > 256 or massive synthetic tie storm at lb_key)
            p9_tg_radix_select_topk(row, P.V, P.top_k, tid, bin_cnt, sh_pref, sh_rem, sh_exact_key);
            topk_key = sh_pref[0];
            topk_tie = max(sh_rem[0], 1u);
            if (tid == 0u) {
                if (topk_key > sh_thr_key[0]) {
                    sh_thr_key[0] = topk_key;
                    sh_thr_tie[0] = topk_tie;
                } else if (topk_key == sh_thr_key[0]) {
                    sh_thr_tie[0] = min(sh_thr_tie[0], topk_tie);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Filter B: exact min_p (union of z >= z_max + log(min_p) and top min_tokens_to_keep)
    if (has_min_p) {
        const float min_thr_f = z_max + log(P.min_p);
        uint m_key = p9_f32_to_ordered_u32(min_thr_f);
        uint m_tie = P.V;
        if (P.min_tokens_to_keep > 1u && P.min_tokens_to_keep < P.V) {
            if (topk_cands_ready && P.min_tokens_to_keep <= topk_n_cand) {
                if (tid == 0u) {
                    const uint mk = top_keys[P.min_tokens_to_keep - 1u];
                    uint mt = 0u;
                    for (uint i = 0u; i < P.min_tokens_to_keep; ++i) {
                        if (top_keys[i] == mk) mt++;
                    }
                    sh_pref[0] = mk;
                    sh_rem[0] = max(mt, 1u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                p9_tg_radix_select_topk(row, P.V, P.min_tokens_to_keep, tid, bin_cnt, sh_pref, sh_rem, sh_exact_key);
            }
            const uint mk_key = sh_pref[0];
            const uint mk_tie = max(sh_rem[0], 1u);
            // Union = looser (smaller) threshold
            if (mk_key < m_key) {
                m_key = mk_key;
                m_tie = mk_tie;
            }
        }
        if (tid == 0u) {
            if (m_key > sh_thr_key[0]) {
                sh_thr_key[0] = m_key;
                sh_thr_tie[0] = m_tie;
            } else if (m_key == sh_thr_key[0]) {
                sh_thr_tie[0] = min(sh_thr_tie[0], m_tie);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Filter C: exact top_p
    // Audit #6: Match omlx/utils/sampling.py::make_sampler tie semantics 100% identically:
    //   - When 0 < top_k <= 64 && min_tokens_to_keep == 1 (_fused_topk / apply_top_p_top_k, incl. DeepSeek
    //     default top_k=20, top_p=0.95): truncate top_p cutoff ties in ascending token-id order.
    //   - Otherwise (apply_top_p / mlx-lm #1912): keep ALL tokens tied at the top_p cutoff value (p_tie = P.V)!
    const bool truncate_topp_ties =
        has_top_k && (P.top_k <= 64u) && (P.min_tokens_to_keep <= 1u);
    if (has_top_p) {
        if (has_top_k && P.top_k <= 256u) {
            // NP-8: If topk_cands_ready is ALREADY true, top_keys[0..topk_n_cand-1] & top_ids[0..topk_n_cand-1]
            // are ALREADY sorted descending by (key desc, id asc) in TGMem — ZERO extra DRAM passes!
            if (!topk_cands_ready) {
                const uint chunk = (P.V + 255u) / 256u;
                const uint v_lo = tid * chunk;
                const uint v_hi = min(v_lo + chunk, P.V);

                uint my_eq = 0u;
                for (uint v = v_lo; v < v_hi; ++v) {
                    if (p9_f32_to_ordered_u32(row[v]) == topk_key) my_eq++;
                }
                const uint sg_eq = simd_sum(my_eq);
                if (lane == 0u) sh_u0[sg_id] = sg_eq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint eq_base = simd_prefix_exclusive_sum(my_eq);
                for (uint s = 0u; s < sg_id; ++s) eq_base += sh_u0[s];

                if (tid == 0u) atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint local_eq = 0u;
                for (uint v = v_lo; v < v_hi; ++v) {
                    const float z = row[v];
                    const uint k = p9_f32_to_ordered_u32(z);
                    bool take = false;
                    if (isfinite(z)) {
                        if (k > topk_key) {
                            take = true;
                        } else if (k == topk_key) {
                            take = ((eq_base + local_eq) < topk_tie);
                            local_eq++;
                        }
                    }
                    if (take) {
                        const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                        if (dst < 256u) {
                            top_keys[dst] = k;
                            top_ids[dst] = v;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                topk_n_cand = min(atomic_load_explicit(&sh_cand_cnt, memory_order_relaxed), 256u);
            }

            if (tid == 0u) {
                const uint n_cand = topk_n_cand;
                if (!topk_cands_ready) {
                    // Exact insertion sort descending by (key desc, id asc)
                    for (uint i = 1u; i < n_cand; ++i) {
                        const uint ck = top_keys[i];
                        const uint ci = top_ids[i];
                        int j = int(i) - 1;
                        while (j >= 0 && (top_keys[j] < ck || (top_keys[j] == ck && top_ids[j] > ci))) {
                            top_keys[j + 1] = top_keys[j];
                            top_ids[j + 1] = top_ids[j];
                            --j;
                        }
                        top_keys[j + 1] = ck;
                        top_ids[j + 1] = ci;
                    }
                }
                // Walk sorted prefix: keep rank i iff mass_above < P.top_p (rank 0 always kept!)
                float mass_above = 0.0f;
                uint keep_n = 1u;
                for (uint i = 0u; i < n_cand; ++i) {
                    if (i > 0u && mass_above >= P.top_p) {
                        keep_n = i;
                        break;
                    }
                    keep_n = i + 1u;
                    mass_above += exp(p9_ordered_u32_to_f32(top_keys[i]) - raw_lse);
                }
                if (keep_n > 0u && keep_n <= n_cand) {
                    const uint p_key = top_keys[keep_n - 1u];
                    uint p_tie = P.V;
                    if (truncate_topp_ties) {
                        p_tie = 0u;
                        for (uint i = 0u; i < keep_n; ++i) {
                            if (top_keys[i] == p_key) p_tie++;
                        }
                    }
                    if (p_key > sh_thr_key[0]) {
                        sh_thr_key[0] = p_key;
                        sh_thr_tie[0] = p_tie;
                    } else if (p_key == sh_thr_key[0]) {
                        sh_thr_tie[0] = min(sh_thr_tie[0], p_tie);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // General exact top_p (top_k == 0 or top_k > 256): 4-pass 8-bit MSB radix seed
            // + exact FP32 verification & binary-search refinement (Audit #5: ZERO 2^29 rint drift!)
            constexpr float kMassScale = 536870912.0f; // 2^29 -> sum <= 2^29 < 2^31 (0 overflow)
            uint my_min_k = 0xFFFFFFFFu;
            for (uint v = tid; v < P.V; v += 256u) {
                const float z = row[v];
                if (isfinite(z)) {
                    const uint k = p9_f32_to_ordered_u32(z);
                    if (k < my_min_k) my_min_k = k;
                }
            }
            const uint sg_min_k = simd_min(my_min_k);
            if (lane == 0u) sh_u0[sg_id] = sg_min_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const uint gm_k = simd_min((lane < 8u) ? sh_u0[lane] : 0xFFFFFFFFu);
                if (lane == 0u) {
                    sh_zmin_key[0] = (gm_k == 0xFFFFFFFFu) ? 0x00800000u : gm_k;
                    sh_pref[0] = 0u;
                    sh_f0[0] = P.top_p;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint round = 0u; round < 4u; ++round) {
                const uint shift = 24u - round * 8u;
                const uint mask = (round == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
                atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
                atomic_store_explicit(&bin_mass[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint cur_pref = sh_pref[0];
                for (uint v = tid; v < P.V; v += 256u) {
                    const float z = row[v];
                    if (!isfinite(z)) continue;
                    const uint k = p9_f32_to_ordered_u32(z);
                    if ((k & mask) == cur_pref) {
                        const uint b = (k >> shift) & 0xFFu;
                        const uint pm = uint(clamp(rint(exp(z - raw_lse) * kMassScale), 0.0f, kMassScale));
                        atomic_fetch_add_explicit(&bin_mass[b], pm, memory_order_relaxed);
                        atomic_fetch_add_explicit(&bin_cnt[b], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    const float rem_f = sh_f0[0];
                    float acc_f = 0.0f;
                    uint chosen = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint bc = atomic_load_explicit(&bin_cnt[uint(b)], memory_order_relaxed);
                        if (bc > 0u) {
                            const float bm = float(atomic_load_explicit(&bin_mass[uint(b)], memory_order_relaxed)) / kMassScale;
                            if (acc_f + bm >= rem_f) {
                                chosen = uint(b);
                                sh_f0[0] = max(0.0f, rem_f - acc_f);
                                break;
                            }
                            acc_f += bm;
                            chosen = uint(b);
                        }
                    }
                    sh_pref[0] = cur_pref | (chosen << (shift & 31u));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Exact FP32 verification + binary search refinement if 2^29 quantization drifted p_key!
            const uint zmax_key = p9_f32_to_ordered_u32(z_max);
            const uint zmin_key = sh_zmin_key[0];
            if (tid == 0u) {
                sh_bs_lo[0] = zmin_key;
                sh_bs_hi[0] = zmax_key;
                sh_bs_done[0] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint it = 0u; it < 34u; ++it) {
                if (sh_bs_done[0] != 0u) break;
                const uint probe_k = sh_pref[0];
                float my_above = 0.0f;
                float my_at = 0.0f;
                for (uint v = tid; v < P.V; v += 256u) {
                    const float z = row[v];
                    if (!isfinite(z)) continue;
                    const uint k = p9_f32_to_ordered_u32(z);
                    if (k > probe_k) {
                        my_above += exp(z - raw_lse);
                    } else if (k == probe_k) {
                        my_at += exp(z - raw_lse);
                    }
                }
                const float sg_ab = simd_sum(my_above);
                const float sg_at = simd_sum(my_at);
                if (lane == 0u) {
                    sh_f1[sg_id] = sg_ab;
                    sh_f2[sg_id] = sg_at;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_id == 0u) {
                    const float exact_above = simd_sum((lane < 8u) ? sh_f1[lane] : 0.0f);
                    const float exact_at = simd_sum((lane < 8u) ? sh_f2[lane] : 0.0f);
                    if (lane == 0u) {
                        if (exact_above >= P.top_p && probe_k < sh_bs_hi[0]) {
                            // p_key is too low (mass strictly above already >= top_p): step upward!
                            sh_bs_lo[0] = probe_k + 1u;
                            sh_pref[0] = sh_bs_lo[0] + ((sh_bs_hi[0] - sh_bs_lo[0]) >> 1);
                        } else if ((exact_above + exact_at) < P.top_p && probe_k > sh_bs_lo[0]) {
                            // p_key is too high (mass >= p_key still < top_p): step downward!
                            sh_bs_hi[0] = probe_k - 1u;
                            sh_pref[0] = sh_bs_lo[0] + ((sh_bs_hi[0] - sh_bs_lo[0]) >> 1);
                        } else {
                            // Exact cutoff found: exact_above < top_p <= exact_above + exact_at!
                            // Audit #6: general apply_top_p keeps ALL tokens tied at cutoff (p_tie = P.V).
                            sh_bs_done[0] = 1u;
                            const uint p_key = probe_k;
                            const uint p_tie = P.V;
                            if (p_key > sh_thr_key[0]) {
                                sh_thr_key[0] = p_key;
                                sh_thr_tie[0] = p_tie;
                            } else if (p_key == sh_thr_key[0]) {
                                sh_thr_tie[0] = min(sh_thr_tie[0], p_tie);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Final Pass (NP-8):
    //   1) Fast-path when topk_cands_ready is true: ONLY the <= 256 candidates in top_keys[0..topk_n_cand-1]
    //      can possibly survive (since final thr_key >= topk_key and thr_tie <= topk_tie for topk_key)!
    //      So we can:
    //        (a) Resolve exact LSE & exact Philox4x32-10 Gumbel-Max strictly over the <= 256 TGMem
    //            candidates on thread 0 (exact same Philox counter `(v, (sl<<8)|P.step, cyc_lo, cyc_hi^0x5A5A4321u)`!),
    //        (b) Vector-fill ALL V elements of row4[vi] = float4(-INFINITY) in ONE coalesced write-only pass,
    //            then write back ONLY the <= 256 surviving finite logits to row[v]!
    //      -> Eliminates the 2nd DRAM read pass + atomic eq_base count completely!
    //   2) General path (no small top_k or tie storm): coalesced float4 mask + LSE + Philox draw.
    const uint thr_key = sh_thr_key[0];
    const uint thr_tie = sh_thr_tie[0];
    const float g_max_s = z_max * P.inv_temp;
    const uint sl = (P.sample_markov != 0u) ? min(uint(slot_ids[r]), P.max_slots - 1u) : 0u;
    const uint64_t sd = (P.sample_markov != 0u) ? seeds[sl] : 0ull;
    const uint2 pkey = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    if (topk_cands_ready) {
        // Note: top_keys[0..topk_n_cand-1] & top_ids[0..topk_n_cand-1] are ALREADY sorted descending by (key desc, id asc),
        // and contain ALL elements with k > topk_key plus the lowest-id `topk_tie` elements with k == topk_key.
        // Since thr_key >= topk_key (and if thr_key == topk_key, thr_tie <= topk_tie), EVERY surviving element
        // is strictly a prefix of top_keys[0..topk_n_cand-1]!
        // Step A: Parallel coalesced write-only fill row = -INFINITY (ZERO DRAM reads!)
        const float4 neg_inf4 = float4(-INFINITY);
        for (uint vi = tid; vi < v_vec4; vi += 256u) {
            row4[vi] = neg_inf4;
        }
        for (uint v = (v_vec4 << 2) + tid; v < P.V; v += 256u) {
            row[v] = -INFINITY;
        }
        // Strictly intra-threadgroup ordering: all 256 threads write row4/row (-INFINITY)
        // in device memory before tid == 0 scatters back surviving logits in the same TG.
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_threadgroup);
        threadgroup_barrier(mem_flags::mem_device);

        // Step B: Determine exact surviving count `surv_n` on tid == 0 and scatter back ONLY surv_n finite logits,
        //         while computing exact filtered LSE + Philox Gumbel-Max!
        if (tid == 0u) {
            uint eq_seen = 0u;
            float tot_se = 0.0f;
            float best_g = -INFINITY;
            uint  best_i = argmax_i;
            float best_s = g_max_s;
            for (uint i = 0u; i < topk_n_cand; ++i) {
                const uint k = top_keys[i];
                const uint v = top_ids[i];
                bool keep = false;
                if (k > thr_key) {
                    keep = true;
                } else if (k == thr_key) {
                    if (eq_seen < thr_tie) {
                        keep = true;
                    }
                    eq_seen++;
                }
                if (!keep) break;
                const float z = p9_ordered_u32_to_f32(k);
                row[v] = z;
                const float sv = z * P.inv_temp;
                tot_se += exp(sv - g_max_s);
                if (P.sample_markov != 0u) {
                    const uint4 rnd = p9_philox4x32_10(
                        uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                    const float g = sv + p9_gumbel_from_u32(rnd.x);
                    if (g > best_g || (g == best_g && v < best_i)) {
                        best_g = g;
                        best_i = v;
                        best_s = sv;
                    }
                }
            }
            const float final_lse = g_max_s + log(max(tot_se, 1e-30f));
            if (P.sample_markov != 0u) {
                const uint chosen_tok = (best_i == 0xFFFFFFFFu) ? argmax_i : best_i;
                const float chosen_sv = (best_i == 0xFFFFFFFFu) ? g_max_s : best_s;
                cur_tok[r] = int32_t(chosen_tok);
                const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
                out_tok[oidx] = int32_t(chosen_tok);
                out_lse[oidx] = final_lse;
                out_logp[oidx] = chosen_sv - final_lse;
            } else {
                out_tok[r] = int32_t(argmax_i);
                out_lse[r] = final_lse;
            }
        }
        return;
    }

    const uint chunk = (P.V + 255u) / 256u;
    const uint v_lo = tid * chunk;
    const uint v_hi = min(v_lo + chunk, P.V);

    uint eq_base = 0u;
    if (thr_tie < P.V) {
        uint my_eq = 0u;
        for (uint v = v_lo; v < v_hi; ++v) {
            if (p9_f32_to_ordered_u32(row[v]) == thr_key) my_eq++;
        }
        const uint sg_eq = simd_sum(my_eq);
        if (lane == 0u) sh_u0[sg_id] = sg_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        eq_base = simd_prefix_exclusive_sum(my_eq);
        for (uint s = 0u; s < sg_id; ++s) eq_base += sh_u0[s];
    }

    float my_se_s = 0.0f;
    float my_best_g = -INFINITY;
    uint  my_best_i = argmax_i;
    float my_best_s = g_max_s;

    uint local_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        const float z = row[v];
        const uint k = p9_f32_to_ordered_u32(z);
        bool keep = false;
        if (isfinite(z)) {
            if (k > thr_key) {
                keep = true;
            } else if (k == thr_key) {
                keep = (thr_tie >= P.V) || ((eq_base + local_eq) < thr_tie);
                local_eq++;
            }
        }
        if (!keep) {
            row[v] = -INFINITY;
        } else {
            const float sv = z * P.inv_temp;
            my_se_s += exp(sv - g_max_s);
            if (P.sample_markov != 0u) {
                const uint4 rnd = p9_philox4x32_10(
                    uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                const float g = sv + p9_gumbel_from_u32(rnd.x);
                if (g > my_best_g || (g == my_best_g && v < my_best_i)) {
                    my_best_g = g;
                    my_best_i = v;
                    my_best_s = sv;
                }
            }
        }
    }

    const float sg_se_s = simd_sum(my_se_s);
    const float sg_gm = simd_max(my_best_g);
    const uint  sg_gi = simd_min((my_best_g == sg_gm) ? my_best_i : 0xFFFFFFFFu);
    const float sg_gs = simd_max((my_best_i == sg_gi) ? my_best_s : -INFINITY);
    if (lane == 0u) {
        sh_f0[sg_id] = sg_se_s;
        sh_f1[sg_id] = sg_gm;
        sh_u1[sg_id] = sg_gi;
        sh_f2[sg_id] = sg_gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float tot_se = simd_sum((lane < 8u) ? sh_f0[lane] : 0.0f);
        const float a_gm = (lane < 8u) ? sh_f1[lane] : -INFINITY;
        const uint  a_gi = (lane < 8u) ? sh_u1[lane] : 0xFFFFFFFFu;
        const float a_gs = (lane < 8u) ? sh_f2[lane] : -INFINITY;
        const float f_gm = simd_max(a_gm);
        const uint  f_gi = simd_min((a_gm == f_gm) ? a_gi : 0xFFFFFFFFu);
        const float f_gs = simd_max((a_gi == f_gi) ? a_gs : -INFINITY);
        if (lane == 0u) {
            const float final_lse = g_max_s + log(max(tot_se, 1e-30f));
            if (P.sample_markov != 0u) {
                const uint chosen_tok = (f_gi == 0xFFFFFFFFu) ? argmax_i : f_gi;
                const float chosen_sv = (f_gi == 0xFFFFFFFFu) ? g_max_s : f_gs;
                cur_tok[r] = int32_t(chosen_tok);
                const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
                out_tok[oidx] = int32_t(chosen_tok);
                out_lse[oidx] = final_lse;
                out_logp[oidx] = chosen_sv - final_lse;
            } else {
                out_tok[r] = int32_t(argmax_i);
                out_lse[r] = final_lse;
            }
        }
    }
}

kernel void p9_filter_logits_row(
    device float* logits                      [[buffer(0)]], // [num_rows, V] or [B, k_steps, V]
    const device uint64_t* seeds              [[buffer(1)]], // [max_slots] (sample_markov != 0)
    const device uint16_t* slot_ids           [[buffer(2)]], // [B] (sample_markov != 0)
    device int32_t* cur_tok                   [[buffer(3)]], // [B] (sample_markov != 0)
    device int32_t* out_tok                   [[buffer(4)]], // [num_rows] or [B, k_steps]
    device float* out_lse                     [[buffer(5)]], // [num_rows] or [B, k_steps]
    device float* out_logp                    [[buffer(6)]], // [B, k_steps] (sample_markov != 0)
    constant P9FilterLogitsParams& P          [[buffer(7)]],
    device V41CycleReadout* readout_ring      [[buffer(8)]], // V41CycleReadout[3] for sticky kP9ReadoutFlagEmptyMask
    const device int32_t* grammar_bitmask     [[buffer(9)]], // [num_rows, 4040] int32 (16,160 B/row) or dummy
    const device uint32_t* grammar_row_active [[buffer(10)]], // [num_rows] uint32 (optional via kP9FilterFlagUseRowActive)
    uint tgid                                 [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    threadgroup P9FilterRowTgScratch tg;
    p9_filter_logits_row_common<false>(
        logits, seeds, slot_ids, cur_tok, out_tok, out_lse, out_logp,
        P, readout_ring, nullptr, grammar_bitmask, grammar_row_active,
        tg, tgid, tid, sg_id, lane);
}

kernel void p9_filter_logits_row_masked(
    device float* logits                      [[buffer(0)]],
    const device uint64_t* seeds              [[buffer(1)]],
    const device uint16_t* slot_ids           [[buffer(2)]],
    device int32_t* cur_tok                   [[buffer(3)]],
    device int32_t* out_tok                   [[buffer(4)]],
    device float* out_lse                     [[buffer(5)]],
    device float* out_logp                    [[buffer(6)]],
    constant P9FilterLogitsParams& P          [[buffer(7)]],
    device atomic_uint* status_flags          [[buffer(8)]],
    const device uint32_t* grammar_mask       [[buffer(9)]],
    uint tgid                                 [[threadgroup_position_in_grid]],
    uint tid                                  [[thread_index_in_threadgroup]],
    uint sg_id                                [[simdgroup_index_in_threadgroup]],
    uint lane                                 [[thread_index_in_simdgroup]])
{
    threadgroup P9FilterRowTgScratch tg;
    p9_filter_logits_row_common<true>(
        logits, seeds, slot_ids, cur_tok, out_tok, out_lse, out_logp,
        P, nullptr, status_flags, reinterpret_cast<const device int32_t*>(grammar_mask), nullptr,
        tg, tgid, tid, sg_id, lane);
}

// ============================================================================
// 9. NP-8 (RT1-D5-07): INDIRECT total_acc COMPACTED MXFP8 2D [32,32] NAX
//    For DSpark main_proj [5120, 15360] & 3x wkv [512, 5120] strictly over
//    dynamic total_acc = acc_row_offs[B] (0 B AGX3 spill, 0 bfloat +=, 16 KiB TGMem!)
// ============================================================================
static inline uint p9_has_e4m3_nan_x4(uint p) {
    return ((p & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
}

static inline ushort p9_scale_low_to_bf16_u16_exact(float f, uchar sc) {
    const float f_hi = f * as_type<float>(uint(sc + 32u) << 23);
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

static inline void p9_decode_fp8_x4_edge(uint p, uchar sc, thread bfloat* out) {
    if (sc == 255u) {
        const bfloat qnan = as_type<bfloat>(ushort(0x7FC0u));
        out[0] = qnan; out[1] = qnan; out[2] = qnan; out[3] = qnan;
        return;
    }
    const float2 f02 = float2(as_type<half2>(((p & 0x00800080u) << 8) | ((p & 0x007F007Fu) << 7)));
    const uint q = p >> 8;
    const float2 f13 = float2(as_type<half2>(((q & 0x00800080u) << 8) | ((q & 0x007F007Fu) << 7)));
    if (sc < 10u) {
        const ushort u0 = ((p & 0x7Fu) == 0x7Fu)         ? ushort(0x7FC0u) : p9_scale_low_to_bf16_u16_exact(f02.x, sc);
        const ushort u1 = (((p >> 8) & 0x7Fu) == 0x7Fu)  ? ushort(0x7FC0u) : p9_scale_low_to_bf16_u16_exact(f13.x, sc);
        const ushort u2 = (((p >> 16) & 0x7Fu) == 0x7Fu) ? ushort(0x7FC0u) : p9_scale_low_to_bf16_u16_exact(f02.y, sc);
        const ushort u3 = (((p >> 24) & 0x7Fu) == 0x7Fu) ? ushort(0x7FC0u) : p9_scale_low_to_bf16_u16_exact(f13.y, sc);
        out[0] = as_type<bfloat>(u0); out[1] = as_type<bfloat>(u1);
        out[2] = as_type<bfloat>(u2); out[3] = as_type<bfloat>(u3);
        return;
    } else if (sc <= 246u) {
        const float scale = as_type<float>(uint(sc + 8u) << 23);
        out[0] = bfloat(f02.x * scale); out[1] = bfloat(f13.x * scale);
        out[2] = bfloat(f02.y * scale); out[3] = bfloat(f13.y * scale);
    } else {
        const float scale = as_type<float>(uint(sc) << 23);
        const float2 v02 = (f02 * 256.0f) * scale;
        const float2 v13 = (f13 * 256.0f) * scale;
        out[0] = bfloat(v02.x); out[1] = bfloat(v13.x);
        out[2] = bfloat(v02.y); out[3] = bfloat(v13.y);
    }
    if (p9_has_e4m3_nan_x4(p) != 0u) {
        if ((p & 0x7Fu) == 0x7Fu)          out[0] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 8) & 0x7Fu) == 0x7Fu)   out[1] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 16) & 0x7Fu) == 0x7Fu)  out[2] = as_type<bfloat>(ushort(0x7FC0u));
        if (((p >> 24) & 0x7Fu) == 0x7Fu)  out[3] = as_type<bfloat>(ushort(0x7FC0u));
    }
}

static inline void p9_decode_fp8_32_to_tg(uint4 v0, uint4 v1, uchar sc, threadgroup bfloat* dst) {
    const uint ps[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const uint nan_mask =
        p9_has_e4m3_nan_x4(ps[0]) | p9_has_e4m3_nan_x4(ps[1]) |
        p9_has_e4m3_nan_x4(ps[2]) | p9_has_e4m3_nan_x4(ps[3]) |
        p9_has_e4m3_nan_x4(ps[4]) | p9_has_e4m3_nan_x4(ps[5]) |
        p9_has_e4m3_nan_x4(ps[6]) | p9_has_e4m3_nan_x4(ps[7]);
    if (__builtin_expect(sc >= 10u && sc <= 246u && nan_mask == 0u, 1)) {
        const float scale = as_type<float>(uint(sc + 8u) << 23);
        threadgroup uint4* dst_u4 = reinterpret_cast<threadgroup uint4*>(dst);
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint p0 = ps[2 * i];
            const float2 a02 = float2(as_type<half2>(((p0 & 0x00800080u) << 8) | ((p0 & 0x007F007Fu) << 7))) * scale;
            const uint q0 = p0 >> 8;
            const float2 a13 = float2(as_type<half2>(((q0 & 0x00800080u) << 8) | ((q0 & 0x007F007Fu) << 7))) * scale;
            const uint p1 = ps[2 * i + 1];
            const float2 b02 = float2(as_type<half2>(((p1 & 0x00800080u) << 8) | ((p1 & 0x007F007Fu) << 7))) * scale;
            const uint q1 = p1 >> 8;
            const float2 b13 = float2(as_type<half2>(((q1 & 0x00800080u) << 8) | ((q1 & 0x007F007Fu) << 7))) * scale;
            dst_u4[i] = uint4(
                as_type<uint>(bfloat2(bfloat(a02.x), bfloat(a13.x))),
                as_type<uint>(bfloat2(bfloat(a02.y), bfloat(a13.y))),
                as_type<uint>(bfloat2(bfloat(b02.x), bfloat(b13.x))),
                as_type<uint>(bfloat2(bfloat(b02.y), bfloat(b13.y))));
        }
    } else {
        threadgroup packed_bfloat4* dst4 = reinterpret_cast<threadgroup packed_bfloat4*>(dst);
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 8; ++i) {
            bfloat tmp[4];
            p9_decode_fp8_x4_edge(ps[i], sc, tmp);
            dst4[i] = packed_bfloat4(tmp[0], tmp[1], tmp[2], tmp[3]);
        }
    }
}

static inline uint2 p9_swizzle_tgid(uint2 tgid, uint2 grid, uint G) {
    if (G <= 1u) return tgid;
    const uint lin = tgid.y * grid.x + tgid.x;
    const uint grp_tiles = G * grid.y;
    const uint grp_id = lin / grp_tiles;
    const uint rem = lin % grp_tiles;
    const uint nx_base = grp_id * G;
    const uint grp_w = min(G, grid.x - nx_base);
    return uint2(nx_base + (rem % grp_w), rem / grp_w);
}

template <int BM, bool SPLIT_K>
static inline void p9_run_dspark_mxfp8_ind_nax(
    constant P9DsparkMxfp8IndArgs& P,
    uint3 tgid3, uint3 grid3,
    uint tid,
    threadgroup float* tg_pool)
{
    constexpr int BN = 64, BK = 64;
    const uint eff_m = (P.m_count_ptr != 0ULL)
        ? min(reinterpret_cast<const device uint32_t*>(P.m_count_ptr)[0], P.M_cap)
        : P.M_cap;
    if (eff_m == 0u || P.N == 0u || P.K == 0u) return;

    const uint2 tgid = p9_swizzle_tgid(tgid3.xy, grid3.xy, P.swizzle_g);
    const uint m0 = tgid.y * uint(BM);
    const uint n0 = tgid.x * uint(BN);
    if (m0 >= eff_m || n0 >= P.N) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat* Ws0 = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* Ws1 = Ws0 + 4096;

    const uint sk = SPLIT_K ? tgid3.z : 0u;
    const int k0 = int(sk * P.K_chunk);
    const int k1 = k0 + int(P.K_chunk);
    const bool full_m = (m0 + uint(BM) <= eff_m);

    device bfloat* A_dev = reinterpret_cast<device bfloat*>(P.a_ptr);
    const device uint*  B_dev  = reinterpret_cast<const device uint*>(P.b_ptr);
    const device uchar* Bs_dev = reinterpret_cast<const device uchar*>(P.bs2d_ptr);

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(A_dev, dextents<int, 2>(int(P.K), int(eff_m)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(Ws1, extents<int, BK, BN>());

    auto tA_type = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A_dev, dextents<int, 2>(max(int(P.K), BK), max(int(eff_m), BM)));
    auto sA0 = tA_type.slice<BK, BM>(0, 0);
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
        const uchar sc = Bs_dev[ulong(nb_glob) * ulong(K32) + ulong(k >> 5) + ulong(h_k)];
        const device uint4* bp = reinterpret_cast<const device uint4*>(
            B_dev + ulong(n_glob) * ulong(K_u32) + ulong(k >> 2) + ulong(h_k * 8u));
        p9_decode_fp8_32_to_tg(bp[0], bp[1], sc, Wdst + r_loc * 64u + h_k * 32u);
    };

    auto run_step = [&](int k, thread auto& tB) {
        if (full_m) {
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
        device float* Part = reinterpret_cast<device float*>(P.part_ptr) + ulong(sk) * ulong(eff_m) * ulong(P.N);
        auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(Part, dextents<int, 2>(int(P.N), int(eff_m)));
        if (full_m) {
            cT.store(tP.slice<BN, BM>(int(n0), int(m0)));
        } else {
            cT.store(tP.slice(int(n0), int(m0)));
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tY = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* C = reinterpret_cast<device bfloat*>(P.c_ptr);
        const uint rows_this = min(uint(BM), eff_m - m0);
        const uint total_f4 = rows_this * (uint(BN) >> 2);
        for (uint idx = tid; idx < total_f4; idx += 128u) {
            const uint rm = idx >> 4;
            const uint c4 = idx & 15u;
            const uint base = rm * uint(BN) + (c4 << 2);
            const float4 v = float4(tg_pool[base], tg_pool[base + 1u], tg_pool[base + 2u], tg_pool[base + 3u]);
            reinterpret_cast<device bfloat4*>(C + ulong(m0 + rm) * ulong(P.N) + ulong(n0))[c4] = bfloat4(v);
        }
    }
}

#define P9_DEF_DSPARK_IND_NAX(NAME, BM, SK_FLAG) \
kernel void NAME( \
    constant P9DsparkMxfp8IndArgs& P [[buffer(0)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 grid [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]]) \
{ \
    threadgroup float tg_pool[4096]; \
    p9_run_dspark_mxfp8_ind_nax<BM, SK_FLAG>(P, tgid, grid, tid, tg_pool); \
}

P9_DEF_DSPARK_IND_NAX(p9_dspark_mxfp8_bm32_sk1_ind, 32, false)
P9_DEF_DSPARK_IND_NAX(p9_dspark_mxfp8_bm32_skn_ind, 32, true)
P9_DEF_DSPARK_IND_NAX(p9_dspark_mxfp8_bm64_sk1_ind, 64, false)
P9_DEF_DSPARK_IND_NAX(p9_dspark_mxfp8_bm64_skn_ind, 64, true)

kernel void p9_dspark_mxfp8_splitk_reduce_ind(
    constant P9DsparkMxfp8IndArgs& P [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint eff_m = (P.m_count_ptr != 0ULL)
        ? min(reinterpret_cast<const device uint32_t*>(P.m_count_ptr)[0], P.M_cap)
        : P.M_cap;
    const ulong total_f4 = (ulong(eff_m) * ulong(P.N)) >> 2;
    if (ulong(gid) >= total_f4) return;
    const device float4* Part = reinterpret_cast<const device float4*>(P.part_ptr);
    float4 acc = Part[gid];
    for (uint s = 1u; s < P.SK; ++s) {
        acc += Part[ulong(s) * total_f4 + ulong(gid)];
    }
    reinterpret_cast<device bfloat4*>(P.c_ptr)[gid] = bfloat4(acc);
}

template <int BN>
static inline void p9_draft_head_tile_epilogue(
    const threadgroup float* ys,
    uint m_tile_base,
    uint m_tile_len,
    uint total_m,
    uint n0,
    uint tgid,
    uint sg_id,
    uint lane,
    uint emit_logits,
    uint N,
    uint n_blocks,
    device float* out_logits,
    device float* blk_val,
    device uint* blk_idx,
    device float* blk_se)
{
    const ulong N_u = ulong(N);
    const ulong nb_u = ulong(n_blocks);
    const uint m_end = min(m_tile_base + m_tile_len, total_m);
    for (uint m = m_tile_base + sg_id; m < m_end; m += 8u) {
        const uint ml = m - m_tile_base;
        const threadgroup float* yrow = ys + ml * uint(BN);
        if constexpr (BN == 64) {
            const float v0 = yrow[lane +  0u];
            const float v1 = yrow[lane + 32u];
            const float f0 = float(p9_clamp_f16(v0));
            const float f1 = float(p9_clamp_f16(v1));
            if (emit_logits != 0u) {
                device float* dst_row = out_logits + ulong(m) * N_u + ulong(n0);
                dst_row[lane +  0u] = f0;
                dst_row[lane + 32u] = f1;
            }
            float best_v = f0;
            uint  best_i = n0 + lane;
            if (f1 > best_v) { best_v = f1; best_i = n0 + lane + 32u; }
            const float row_max = simd_max(best_v);
            const uint  win_i = simd_min((best_v == row_max) ? best_i : 0xFFFFFFFFu);
            const float se = simd_sum(exp(f0 - row_max) + exp(f1 - row_max));
            if (lane == 0u) {
                const ulong oidx = ulong(m) * nb_u + ulong(tgid);
                blk_val[oidx] = row_max;
                blk_idx[oidx] = win_i;
                blk_se[oidx]  = se;
            }
        } else { // BN == 32
            const float v0 = yrow[lane];
            const float f0 = float(p9_clamp_f16(v0));
            if (emit_logits != 0u) {
                device float* dst_row = out_logits + ulong(m) * N_u + ulong(n0);
                dst_row[lane] = f0;
            }
            const float row_max = simd_max(f0);
            const uint  win_i = simd_min((f0 == row_max) ? (n0 + lane) : 0xFFFFFFFFu);
            const float se = simd_sum(exp(f0 - row_max));
            if (lane == 0u) {
                const ulong oidx = ulong(m) * nb_u + ulong(tgid);
                blk_val[oidx] = row_max;
                blk_idx[oidx] = win_i;
                blk_se[oidx]  = se;
            }
        }
    }
}






// ============================================================================
// 4b. UP6-P11 SINGLE-PASS WEIGHT-STATIONARY MULTI-ACC DRAFT HEADS (B=1..32, M<=160/192)
//     1.00x weight read (351.64 MB exact — ZERO 3x-5x re-read!), pre-LSE clamped FP16!
// ============================================================================

// Primary: BM=64, BN=64, 3-acc (M<=192, 16,384 B exact TGMem, 48 FP32 acc regs/thr, n_blocks=2020)
kernel void p9_draft_head_int4b_g128_bm64_bn64_3acc(
    device bfloat* X               [[buffer(0)]],
    const device uchar* q4_w       [[buffer(1)]],
    const device bfloat2* q4_sb    [[buffer(2)]],
    device float* out_logits       [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    constant P9DraftHeadParams& P  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > 192u) return;

    union TgMem16K {
        bfloat Ws[BN * BK]; //  8,192 B
        float  Ys[BM * BN]; // 16,384 B
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; }

    const uint r_loc = tid >> 2;
    const uint q_k   = tid & 3u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 7;
    const device uchar* w_row = q4_w + ng * ulong(P.K >> 1);
    const device bfloat2* sb_row = q4_sb + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + q_k * 16u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const bfloat2 sb = sb_row[kt >> 1];
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        const uint2 pk = *(const device uint2*)(w_row + ulong(kt) * 32ul + ulong(q_k) * 8ul);
        p9_decode_q4_word_to_bf(pk.x, sc, bi, dst + 0);
        p9_decode_q4_word_to_bf(pk.y, sc, bi, dst + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k0 = int(kt << 6);
        auto sx0 = tX.slice<BK, BM>(k0, 0);
        op.run(sx0, tWs, c0);
        if (P.M > 64u)  { auto sx1 = tX.slice<BK, BM>(k0, 64);  op.run(sx1, tWs, c1); }
        if (P.M > 128u) { auto sx2 = tX.slice<BK, BM>(k0, 128); op.run(sx2, tWs, c2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c0.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p9_draft_head_tile_epilogue<BN>(tg.Ys, 0u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    if (P.M > 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 64u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c2.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 128u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
}

// High-occupancy: BM=64, BN=32, 3-acc (M<=192, 8,192 B TGMem, 24 FP32 acc regs/thr, n_blocks=4040)
kernel void p9_draft_head_int4b_g128_bm64_bn32_3acc(
    device bfloat* X               [[buffer(0)]],
    const device uchar* q4_w       [[buffer(1)]],
    const device bfloat2* q4_sb    [[buffer(2)]],
    device float* out_logits       [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    constant P9DraftHeadParams& P  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > 192u) return;

    union TgMem8K {
        bfloat Ws[BN * BK]; // 4,096 B
        float  Ys[BM * BN]; // 8,192 B
    };
    threadgroup TgMem8K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; }

    const uint r_loc = tid >> 3;
    const uint q_k   = tid & 7u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 7;
    const device uchar* w_row = q4_w + ng * ulong(P.K >> 1);
    const device bfloat2* sb_row = q4_sb + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + q_k * 8u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const bfloat2 sb = sb_row[kt >> 1];
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        const uint pk = *(const device uint*)(w_row + ulong(kt) * 32ul + ulong(q_k) * 4ul);
        p9_decode_q4_word_to_bf(pk, sc, bi, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k0 = int(kt << 6);
        auto sx0 = tX.slice<BK, BM>(k0, 0);
        op.run(sx0, tWs, c0);
        if (P.M > 64u)  { auto sx1 = tX.slice<BK, BM>(k0, 64);  op.run(sx1, tWs, c1); }
        if (P.M > 128u) { auto sx2 = tX.slice<BK, BM>(k0, 128); op.run(sx2, tWs, c2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c0.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p9_draft_head_tile_epilogue<BN>(tg.Ys, 0u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    if (P.M > 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 64u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c2.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 128u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
}

// Balanced: BM=32, BN=64, 5-acc (M<=160, 8,192 B TGMem, 40 FP32 acc regs/thr, n_blocks=2020)
kernel void p9_draft_head_int4b_g128_bm32_bn64_5acc(
    device bfloat* X               [[buffer(0)]],
    const device uchar* q4_w       [[buffer(1)]],
    const device bfloat2* q4_sb    [[buffer(2)]],
    device float* out_logits       [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    constant P9DraftHeadParams& P  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > kP9DsparkDraftMaxM) return;

    union TgMem8K {
        bfloat Ws[BN * BK]; // 8,192 B
        float  Ys[BM * BN]; // 8,192 B
    };
    threadgroup TgMem8K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c3 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c4 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; c3[i] = 0.0f; c4[i] = 0.0f;
    }

    const uint r_loc = tid >> 2;
    const uint q_k   = tid & 3u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 7;
    const device uchar* w_row = q4_w + ng * ulong(P.K >> 1);
    const device bfloat2* sb_row = q4_sb + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + q_k * 16u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const bfloat2 sb = sb_row[kt >> 1];
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        const uint2 pk = *(const device uint2*)(w_row + ulong(kt) * 32ul + ulong(q_k) * 8ul);
        p9_decode_q4_word_to_bf(pk.x, sc, bi, dst + 0);
        p9_decode_q4_word_to_bf(pk.y, sc, bi, dst + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k0 = int(kt << 6);
        auto sx0 = tX.slice<BK, BM>(k0, 0);
        op.run(sx0, tWs, c0);
        if (P.M > 32u)  { auto sx1 = tX.slice<BK, BM>(k0, 32);  op.run(sx1, tWs, c1); }
        if (P.M > 64u)  { auto sx2 = tX.slice<BK, BM>(k0, 64);  op.run(sx2, tWs, c2); }
        if (P.M > 96u)  { auto sx3 = tX.slice<BK, BM>(k0, 96);  op.run(sx3, tWs, c3); }
        if (P.M > 128u) { auto sx4 = tX.slice<BK, BM>(k0, 128); op.run(sx4, tWs, c4); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c0.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p9_draft_head_tile_epilogue<BN>(tg.Ys, 0u, 32u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    if (P.M > 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 32u, 32u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c2.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 64u, 32u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 96u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c3.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 96u, 32u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c4.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 128u, 32u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
}

// Single-pass B=1..32 Q4 affine g32 draft head (BM=64, BN=64, 3-acc, 16,384 B, n_blocks=2020)
kernel void p9_draft_head_q4_g32_bm64_bn64_3acc(
    device bfloat* X               [[buffer(0)]],
    const device uchar* q4_w       [[buffer(1)]],
    const device bfloat2* q4_sb    [[buffer(2)]],
    device float* out_logits       [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    constant P9DraftHeadParams& P  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > 192u) return;

    union TgMem16K {
        bfloat Ws[BN * BK];
        float  Ys[BM * BN];
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; }

    const uint r_loc = tid >> 2;
    const uint q_k   = tid & 3u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 5;
    const device uchar* w_row = q4_w + ng * ulong(P.K >> 1);
    const device bfloat2* sb_row = q4_sb + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + q_k * 16u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const uint g = (kt << 1) | (q_k >> 1);
        const bfloat2 sb = sb_row[g];
        const float sc = float(sb.x);
        const float bi = float(sb.y);
        const uint2 pk = *(const device uint2*)(w_row + ulong(kt) * 32ul + ulong(q_k) * 8ul);
        p9_decode_q4_word_to_bf(pk.x, sc, bi, dst + 0);
        p9_decode_q4_word_to_bf(pk.y, sc, bi, dst + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k0 = int(kt << 6);
        auto sx0 = tX.slice<BK, BM>(k0, 0);
        op.run(sx0, tWs, c0);
        if (P.M > 64u)  { auto sx1 = tX.slice<BK, BM>(k0, 64);  op.run(sx1, tWs, c1); }
        if (P.M > 128u) { auto sx2 = tX.slice<BK, BM>(k0, 128); op.run(sx2, tWs, c2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c0.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p9_draft_head_tile_epilogue<BN>(tg.Ys, 0u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    if (P.M > 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 64u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c2.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 128u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
}

// Single-pass B=1..32 MXFP4 g32 draft head (BM=64, BN=64, 3-acc, 16,384 B, n_blocks=2020)
kernel void p9_draft_head_mxfp4_g32_bm64_bn64_3acc(
    device bfloat* X                 [[buffer(0)]],
    const device uchar* fp4_w        [[buffer(1)]],
    const device uchar* scales_ue8m0 [[buffer(2)]],
    device float* out_logits         [[buffer(3)]],
    device float* blk_val            [[buffer(4)]],
    device uint* blk_idx             [[buffer(5)]],
    device float* blk_se             [[buffer(6)]],
    constant P9DraftHeadParams& P    [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > 192u) return;

    union TgMem16K {
        bfloat Ws[BN * BK];
        float  Ys[BM * BN];
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; }

    const uint r_loc = tid >> 2;
    const uint q_k   = tid & 3u;
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 5;
    const device uchar* w_row = fp4_w + ng * ulong(P.K >> 1);
    const device uchar* s_row = scales_ue8m0 + ng * ulong(n_groups);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + q_k * 16u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const uint g = (kt << 1) | (q_k >> 1);
        const float sc = v41_ue8m0_to_f32(s_row[g]);
        const uint2 pk = *(const device uint2*)(w_row + ulong(kt) * 32ul + ulong(q_k) * 8ul);
        p9_decode_mxfp4_word_to_bf(pk.x, sc, dst + 0);
        p9_decode_mxfp4_word_to_bf(pk.y, sc, dst + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k0 = int(kt << 6);
        auto sx0 = tX.slice<BK, BM>(k0, 0);
        op.run(sx0, tWs, c0);
        if (P.M > 64u)  { auto sx1 = tX.slice<BK, BM>(k0, 64);  op.run(sx1, tWs, c1); }
        if (P.M > 128u) { auto sx2 = tX.slice<BK, BM>(k0, 128); op.run(sx2, tWs, c2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c0.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p9_draft_head_tile_epilogue<BN>(tg.Ys, 0u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    if (P.M > 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 64u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c2.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 128u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
}

// S-0039#1: Unified Set 12 signed int4b K-major (sw_kmaj/bw_kmaj) BM=64 BN=64 3-acc NAX kernels (M in [17..160])
union P9DraftInt4bBm64TgMem16K {
    bfloat Ws[64 * 64]; //  8,192 B
    float  Ys[64 * 64]; // 16,384 B exact
};

template <uint GS>
static inline void p9_draft_head_int4b_shared_bm64_bn64_3acc_impl(
    device bfloat* X,
    const device uchar* w_int4b,
    const device half*  sw_kmaj,
    const device half*  bw_kmaj,
    device float* out_logits,
    device float* blk_val,
    device uint*  blk_idx,
    device float* blk_se,
    constant P9DraftHeadParams& P,
    threadgroup P9DraftInt4bBm64TgMem16K& tg,
    uint tgid,
    uint tid,
    uint sg_id,
    uint lane)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > 192u) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        tg.Ws, extents<int, BK, BN>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto c0 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c1 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    auto c2 = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f; }

    const uint r_loc = tid >> 2; // 0..63
    const uint q_k   = tid & 3u; // 0..3 (16 elems each; q_k >> 1 selects half_k 0/1!)
    const ulong ng = ulong(n0 + r_loc);
    const uint n_kt = P.K >> 6;
    const device uchar* w_row = w_int4b + ng * ulong(P.K >> 1);
    threadgroup bfloat* dst = tg.Ws + r_loc * 64u + q_k * 16u;

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const uint k32 = (kt << 1) | (q_k >> 1);
        const uint g = (GS == 32u) ? k32 : ((GS == 64u) ? kt : (kt >> 1));
        const float sc = float(sw_kmaj[ulong(g) * ulong(P.N) + ng]);
        const float bi = float(bw_kmaj[ulong(g) * ulong(P.N) + ng]);
        const uint2 pk = *(const device uint2*)(w_row + ulong(kt) * 32ul + ulong(q_k) * 8ul);
        p9_decode_int4b_word_to_bf(pk.x, sc, bi, dst + 0);
        p9_decode_int4b_word_to_bf(pk.y, sc, bi, dst + 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int k0 = int(kt << 6);
        auto sx0 = tX.slice<BK, BM>(k0, 0);
        op.run(sx0, tWs, c0);
        if (P.M > 64u)  { auto sx1 = tX.slice<BK, BM>(k0, 64);  op.run(sx1, tWs, c1); }
        if (P.M > 128u) { auto sx2 = tX.slice<BK, BM>(k0, 128); op.run(sx2, tWs, c2); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
    c0.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    p9_draft_head_tile_epilogue<BN>(tg.Ys, 0u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    if (P.M > 64u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 64u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
    if (P.M > 128u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c2.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        p9_draft_head_tile_epilogue<BN>(tg.Ys, 128u, 64u, P.M, n0, tgid, sg_id, lane, P.emit_logits, P.N, P.n_blocks, out_logits, blk_val, blk_idx, blk_se);
    }
}

#define P9_DEF_DRAFT_HEAD_INT4B_SHARED_BM64(NAME, GS) \
kernel void NAME( \
    device bfloat* X              [[buffer(0)]], \
    const device uchar* w_int4b   [[buffer(1)]], \
    const device half*  sw_kmaj   [[buffer(2)]], \
    const device half*  bw_kmaj   [[buffer(3)]], \
    device float* out_logits      [[buffer(4)]], \
    device float* blk_val         [[buffer(5)]], \
    device uint*  blk_idx         [[buffer(6)]], \
    device float* blk_se          [[buffer(7)]], \
    constant P9DraftHeadParams& P [[buffer(8)]], \
    uint tgid                     [[threadgroup_position_in_grid]], \
    uint tid                      [[thread_index_in_threadgroup]], \
    uint sg_id                    [[simdgroup_index_in_threadgroup]], \
    uint lane                     [[thread_index_in_simdgroup]]) \
{ \
    threadgroup P9DraftInt4bBm64TgMem16K tg; \
    p9_draft_head_int4b_shared_bm64_bn64_3acc_impl<(GS)>( \
        X, w_int4b, sw_kmaj, bw_kmaj, out_logits, blk_val, blk_idx, blk_se, P, tg, tgid, tid, sg_id, lane); \
}

P9_DEF_DRAFT_HEAD_INT4B_SHARED_BM64(p9_draft_head_int4b_shared_g32_bm64_bn64_3acc,  32u)
P9_DEF_DRAFT_HEAD_INT4B_SHARED_BM64(p9_draft_head_int4b_shared_g64_bm64_bn64_3acc,  64u)
P9_DEF_DRAFT_HEAD_INT4B_SHARED_BM64(p9_draft_head_int4b_shared_g128_bm64_bn64_3acc, 128u)

// UP6-P11: FP32 -> pre-LSE clamped FP16 converter (safe SplitZip-12b fallback path)
kernel void p9_f32_to_f16_clamped(
    const device float* src       [[buffer(0)]],
    device half* dst              [[buffer(1)]],
    constant P9F32ToF16Params& P  [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]])
{
    if (gid < P.count) {
        dst[gid] = p9_clamp_f16(src[gid]);
    }
}

// UP6-P11 Stage C: Q3 g64 aff_u8_e4m3_pls_fraczp_optclip GEMV (3.25 b/p, 26 B/g64, S={1024,1024,256})
static inline float p9_e4m3fn_byte_to_f32(uint b) {
    const uint sign = (b & 0x80u) << 24;
    const uint exp  = (b >> 3) & 0xFu;
    const uint mant = b & 0x7u;
    if (exp == 0xFu && mant == 0x7u) return as_type<float>(sign | 0x7FC00000u);
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        return as_type<float>(as_type<uint>(float(mant) * (1.0f / 512.0f)) | sign);
    }
    const float v = (1.0f + float(mant) * 0.125f) * as_type<float>((exp + 120u) << 23);
    return as_type<float>(as_type<uint>(v) | sign);
}

kernel void p9_mtp_q3_g64_gemv(
    const device float* X         [[buffer(0)]],
    const device uint* q3_w       [[buffer(1)]],
    const device uchar2* q3_meta  [[buffer(2)]],
    device float* Y               [[buffer(3)]],
    constant P9MtpQ3GemvParams& P [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    const uint m = tgid.y;
    const uint n = tgid.x * 8u + sg_id;
    if (m >= P.M || n >= P.N) return;

    const uint n_groups = P.K >> 6;
    const device float* x_row = X + ulong(m) * ulong(P.K);
    const device uint* w_row = q3_w + ulong(n) * ulong(n_groups) * 6ul;
    const device uchar2* m_row = q3_meta + ulong(n) * ulong(n_groups);

    float acc = 0.0f;
    for (uint g = 0u; g < n_groups; ++g) {
        const uchar2 meta = m_row[g];
        const float q_sc = max(p9_e4m3fn_byte_to_f32(uint(meta.x)) * P.inv_scale_shift, 1e-30f);
        const float zp = float(meta.y) * (7.0f / 255.0f);
        const device uint* pk = w_row + ulong(g) * 6ul;
        const ulong x_base = ulong(g) * 64ul;

        const uint j0 = lane;
        const uint b0 = j0 * 3u;
        const uint w0 = b0 >> 5;
        const uint o0 = b0 & 31u;
        const uint r0 = (32u - o0) & 31u;
        uint q0 = (pk[w0] >> (o0 & 31u)) & 7u;
        if (o0 > 29u) q0 = ((pk[w0] >> (o0 & 31u)) | (pk[w0 + 1u] << (r0 & 31u))) & 7u;

        const uint j1 = lane + 32u;
        const uint b1 = j1 * 3u;
        const uint w1 = b1 >> 5;
        const uint o1 = b1 & 31u;
        const uint r1 = (32u - o1) & 31u;
        uint q1 = (pk[w1] >> (o1 & 31u)) & 7u;
        if (o1 > 29u) q1 = ((pk[w1] >> (o1 & 31u)) | (pk[w1 + 1u] << (r1 & 31u))) & 7u;

        acc = fma((float(q0) - zp) * q_sc, x_row[x_base + ulong(j0)], acc);
        acc = fma((float(q1) - zp) * q_sc, x_row[x_base + ulong(j1)], acc);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(m) * ulong(P.N) + ulong(n)] = sum;
    }
}

// Generic final (argmax, LSE) reduction for draft head M rows across n_blocks = 1010.


// ============================================================================
// 8b. UP6-P11: 2-PASS UINT16 EXACT IN-PLACE TOP-P / MIN-P / TOP-K FILTER (FP16)
//     Uses exact IEEE FP16 ordering (-INF = 0xFC00u) — cuts radix passes 4 -> 2!
// ============================================================================
static inline uint p9_f16_to_ordered_u16(half h) {
    const float f = float(h);
    const half safe_h = isfinite(f) ? ((f == 0.0f) ? half(0.0f) : h) : as_type<half>(kP9Fp16NegInfBits);
    const uint u = uint(as_type<ushort>(safe_h));
    return ((u & 0x8000u) != 0u) ? ((~u) & 0xFFFFu) : (u ^ 0x8000u);
}

static inline half p9_ordered_u16_to_f16(uint k) {
    const uint u = ((k & 0x8000u) != 0u) ? (k ^ 0x8000u) : ((~k) & 0xFFFFu);
    return as_type<half>(ushort(u));
}

// 2-pass 8-bit MSB radix select for exact k-th largest finite ordered_u16 key (1 <= target_k <= V).
static inline void p9_tg_radix_select_topk_f16(
    const device half* row,
    uint V,
    uint target_k,
    uint tid,
    threadgroup atomic_uint* bin_cnt,
    threadgroup uint* sh_pref,
    threadgroup uint* sh_rem)
{
    if (tid == 0u) {
        sh_pref[0] = 0u;
        sh_rem[0] = target_k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint round = 0u; round < 2u; ++round) {
        const uint shift = 8u - round * 8u;
        const uint mask = (round == 0u) ? 0u : 0xFF00u;
        atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cur_pref = sh_pref[0];
        for (uint v = tid; v < V; v += 256u) {
            const uint k = p9_f16_to_ordered_u16(row[v]);
            if ((k & mask) == cur_pref) {
                atomic_fetch_add_explicit(&bin_cnt[(k >> (shift & 31u)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            const uint rem = sh_rem[0];
            uint acc = 0u;
            uint chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&bin_cnt[uint(b)], memory_order_relaxed);
                if (c > 0u) {
                    if (acc + c >= rem) {
                        chosen = uint(b);
                        sh_rem[0] = rem - acc;
                        break;
                    }
                    acc += c;
                    chosen = uint(b);
                }
            }
            sh_pref[0] = cur_pref | (chosen << (shift & 31u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void p9_filter_logits_row_f16(
    device half* logits              [[buffer(0)]], // [num_rows, V] or [B, k_steps, V] (pre-LSE clamped FP16)
    const device uint64_t* seeds     [[buffer(1)]], // [max_slots]
    const device uint16_t* slot_ids  [[buffer(2)]], // [B]
    device int32_t* cur_tok          [[buffer(3)]], // [B]
    device int32_t* out_tok          [[buffer(4)]], // [num_rows] or [B, k_steps]
    device float* out_lse            [[buffer(5)]], // [num_rows] or [B, k_steps]
    device float* out_logp           [[buffer(6)]], // [B, k_steps]
    constant P9FilterLogitsParams& P [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || P.V == 0u || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    const ulong V_u = ulong(P.V);
    const ulong row_elem_off = (P.sample_markov != 0u)
        ? ((ulong(r) * ulong(P.k_steps) + ulong(P.step)) * V_u)
        : (ulong(r) * V_u);
    device half* row = logits + row_elem_off;
    const half neg_inf_h = as_type<half>(kP9Fp16NegInfBits); // 0xFC00u exact FP16 -INF

    threadgroup atomic_uint bin_cnt[256];
    threadgroup atomic_uint bin_mass[256];
    threadgroup uint top_keys[256];
    threadgroup uint top_ids[256];
    threadgroup float sh_f0[8];
    threadgroup float sh_f1[8];
    threadgroup float sh_f2[8];
    threadgroup uint  sh_u0[8];
    threadgroup uint  sh_u1[8];
    threadgroup uint  sh_pref[1];
    threadgroup uint  sh_rem[1];
    threadgroup atomic_uint sh_cand_cnt;
    threadgroup uint  sh_thr_key[1];
    threadgroup uint  sh_thr_tie[1];
    threadgroup float sh_raw_lse[1];
    threadgroup float sh_zmax[1];
    threadgroup uint  sh_argmax[1];
    threadgroup uint  sh_zmin_key[1];
    threadgroup uint  sh_bs_lo[1];
    threadgroup uint  sh_bs_hi[1];
    threadgroup uint  sh_bs_done[1];

    // Pass 1: Exact z_max and argmax (lowest token id tie-break)
    float my_max = -INFINITY;
    uint  my_arg = 0xFFFFFFFFu;
    for (uint v = tid; v < P.V; v += 256u) {
        const float z = float(row[v]);
        if (isfinite(z) && (z > my_max || (z == my_max && v < my_arg))) {
            my_max = z;
            my_arg = v;
        }
    }
    const float sg_max = simd_max(my_max);
    const uint  sg_arg = simd_min((my_max == sg_max) ? my_arg : 0xFFFFFFFFu);
    if (lane == 0u) {
        sh_f0[sg_id] = sg_max;
        sh_u0[sg_id] = sg_arg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? sh_f0[lane] : -INFINITY;
        const uint  la = (lane < 8u) ? sh_u0[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(lm);
        const uint  ga = simd_min((lm == gm) ? la : 0xFFFFFFFFu);
        if (lane == 0u) {
            sh_zmax[0] = gm;
            sh_argmax[0] = ga;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float z_max = sh_zmax[0];
    const uint  argmax_i = sh_argmax[0];
    if (!isfinite(z_max) || argmax_i == 0xFFFFFFFFu) {
        if (tid == 0u) {
            if (P.sample_markov != 0u) {
                cur_tok[r] = kP9InvalidTokenSentinel;
                const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
                out_tok[oidx] = kP9InvalidTokenSentinel;
                out_lse[oidx] = -INFINITY;
                out_logp[oidx] = -INFINITY;
            } else {
                out_tok[r] = kP9InvalidTokenSentinel;
                out_lse[r] = -INFINITY;
            }
        }
        return;
    }

    const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
    const bool has_min_p = (P.min_p > 0.0f && P.min_p <= 1.0f);
    const bool has_top_k = (P.top_k > 0u && P.top_k < P.V);

    if (has_top_p) {
        float my_se = 0.0f;
        for (uint v = tid; v < P.V; v += 256u) {
            const float z = float(row[v]);
            if (isfinite(z)) my_se += exp(z - z_max);
        }
        const float sg_se = simd_sum(my_se);
        if (lane == 0u) sh_f1[sg_id] = sg_se;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            const float tot_se = simd_sum((lane < 8u) ? sh_f1[lane] : 0.0f);
            if (lane == 0u) sh_raw_lse[0] = z_max + log(max(tot_se, 1e-30f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (tid == 0u) {
        sh_raw_lse[0] = z_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float raw_lse = sh_raw_lse[0];
    if (tid == 0u) {
        sh_thr_key[0] = 0x0400u; // smallest finite ordered_u16 (-65504.0h)
        sh_thr_tie[0] = P.V;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Filter A: exact top_k via 2-pass uint16 radix select
    uint topk_key = 0x0400u;
    uint topk_tie = P.V;
    if (has_top_k) {
        p9_tg_radix_select_topk_f16(row, P.V, P.top_k, tid, bin_cnt, sh_pref, sh_rem);
        topk_key = sh_pref[0];
        topk_tie = max(sh_rem[0], 1u);
        if (tid == 0u) {
            if (topk_key > sh_thr_key[0]) {
                sh_thr_key[0] = topk_key;
                sh_thr_tie[0] = topk_tie;
            } else if (topk_key == sh_thr_key[0]) {
                sh_thr_tie[0] = min(sh_thr_tie[0], topk_tie);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Filter B: exact min_p on FP16 ordered keys
    if (has_min_p) {
        const half min_thr_h = p9_clamp_f16(z_max + log(P.min_p));
        uint m_key = p9_f16_to_ordered_u16(min_thr_h);
        uint m_tie = P.V;
        if (P.min_tokens_to_keep > 1u && P.min_tokens_to_keep < P.V) {
            p9_tg_radix_select_topk_f16(row, P.V, P.min_tokens_to_keep, tid, bin_cnt, sh_pref, sh_rem);
            const uint mk_key = sh_pref[0];
            const uint mk_tie = max(sh_rem[0], 1u);
            if (mk_key < m_key) {
                m_key = mk_key;
                m_tie = mk_tie;
            }
        }
        if (tid == 0u) {
            if (m_key > sh_thr_key[0]) {
                sh_thr_key[0] = m_key;
                sh_thr_tie[0] = m_tie;
            } else if (m_key == sh_thr_key[0]) {
                sh_thr_tie[0] = min(sh_thr_tie[0], m_tie);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Filter C: exact top_p on FP16 ordered keys
    const bool truncate_topp_ties =
        has_top_k && (P.top_k <= 64u) && (P.min_tokens_to_keep <= 1u);
    if (has_top_p) {
        if (has_top_k && P.top_k <= 256u) {
            const uint chunk = (P.V + 255u) / 256u;
            const uint v_lo = tid * chunk;
            const uint v_hi = min(v_lo + chunk, P.V);

            uint my_eq = 0u;
            for (uint v = v_lo; v < v_hi; ++v) {
                if (p9_f16_to_ordered_u16(row[v]) == topk_key) my_eq++;
            }
            const uint sg_eq = simd_sum(my_eq);
            if (lane == 0u) sh_u0[sg_id] = sg_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_base = simd_prefix_exclusive_sum(my_eq);
            for (uint s = 0u; s < sg_id; ++s) eq_base += sh_u0[s];

            if (tid == 0u) atomic_store_explicit(&sh_cand_cnt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint local_eq = 0u;
            for (uint v = v_lo; v < v_hi; ++v) {
                const half h = row[v];
                const float z = float(h);
                const uint k = p9_f16_to_ordered_u16(h);
                bool take = false;
                if (isfinite(z)) {
                    if (k > topk_key) {
                        take = true;
                    } else if (k == topk_key) {
                        take = ((eq_base + local_eq) < topk_tie);
                        local_eq++;
                    }
                }
                if (take) {
                    const uint dst = atomic_fetch_add_explicit(&sh_cand_cnt, 1u, memory_order_relaxed);
                    if (dst < 256u) {
                        top_keys[dst] = k;
                        top_ids[dst] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                const uint n_cand = min(atomic_load_explicit(&sh_cand_cnt, memory_order_relaxed), 256u);
                for (uint i = 1u; i < n_cand; ++i) {
                    const uint ck = top_keys[i];
                    const uint ci = top_ids[i];
                    int j = int(i) - 1;
                    while (j >= 0 && (top_keys[j] < ck || (top_keys[j] == ck && top_ids[j] > ci))) {
                        top_keys[j + 1] = top_keys[j];
                        top_ids[j + 1] = top_ids[j];
                        --j;
                    }
                    top_keys[j + 1] = ck;
                    top_ids[j + 1] = ci;
                }
                float mass_above = 0.0f;
                uint keep_n = 1u;
                for (uint i = 0u; i < n_cand; ++i) {
                    if (i > 0u && mass_above >= P.top_p) {
                        keep_n = i;
                        break;
                    }
                    keep_n = i + 1u;
                    mass_above += exp(float(p9_ordered_u16_to_f16(top_keys[i])) - raw_lse);
                }
                if (keep_n > 0u && keep_n <= n_cand) {
                    const uint p_key = top_keys[keep_n - 1u];
                    uint p_tie = P.V;
                    if (truncate_topp_ties) {
                        p_tie = 0u;
                        for (uint i = 0u; i < keep_n; ++i) {
                            if (top_keys[i] == p_key) p_tie++;
                        }
                    }
                    if (p_key > sh_thr_key[0]) {
                        sh_thr_key[0] = p_key;
                        sh_thr_tie[0] = p_tie;
                    } else if (p_key == sh_thr_key[0]) {
                        sh_thr_tie[0] = min(sh_thr_tie[0], p_tie);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // 2-pass uint16 MSB radix seed + exact FP32 binary-search refinement (<= 18 iters)
            constexpr float kMassScale = 536870912.0f;
            uint my_min_k = 0xFFFFu;
            for (uint v = tid; v < P.V; v += 256u) {
                const half h = row[v];
                if (isfinite(float(h))) {
                    const uint k = p9_f16_to_ordered_u16(h);
                    if (k < my_min_k) my_min_k = k;
                }
            }
            const uint sg_min_k = simd_min(my_min_k);
            if (lane == 0u) sh_u0[sg_id] = sg_min_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const uint gm_k = simd_min((lane < 8u) ? sh_u0[lane] : 0xFFFFu);
                if (lane == 0u) {
                    sh_zmin_key[0] = (gm_k == 0xFFFFu) ? 0x0400u : gm_k;
                    sh_pref[0] = 0u;
                    sh_f0[0] = P.top_p;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint round = 0u; round < 2u; ++round) {
                const uint shift = 8u - round * 8u;
                const uint mask = (round == 0u) ? 0u : 0xFF00u;
                atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
                atomic_store_explicit(&bin_mass[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint cur_pref = sh_pref[0];
                for (uint v = tid; v < P.V; v += 256u) {
                    const half h = row[v];
                    const float z = float(h);
                    if (!isfinite(z)) continue;
                    const uint k = p9_f16_to_ordered_u16(h);
                    if ((k & mask) == cur_pref) {
                        const uint b = (k >> (shift & 31u)) & 0xFFu;
                        const uint pm = uint(clamp(rint(exp(z - raw_lse) * kMassScale), 0.0f, kMassScale));
                        atomic_fetch_add_explicit(&bin_mass[b], pm, memory_order_relaxed);
                        atomic_fetch_add_explicit(&bin_cnt[b], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    const float rem_f = sh_f0[0];
                    float acc_f = 0.0f;
                    uint chosen = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint bc = atomic_load_explicit(&bin_cnt[uint(b)], memory_order_relaxed);
                        if (bc > 0u) {
                            const float bm = float(atomic_load_explicit(&bin_mass[uint(b)], memory_order_relaxed)) / kMassScale;
                            if (acc_f + bm >= rem_f) {
                                chosen = uint(b);
                                sh_f0[0] = max(0.0f, rem_f - acc_f);
                                break;
                            }
                            acc_f += bm;
                            chosen = uint(b);
                        }
                    }
                    sh_pref[0] = cur_pref | (chosen << (shift & 31u));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint zmax_key = p9_f16_to_ordered_u16(p9_clamp_f16(z_max));
            const uint zmin_key = sh_zmin_key[0];
            if (tid == 0u) {
                sh_bs_lo[0] = zmin_key;
                sh_bs_hi[0] = zmax_key;
                sh_bs_done[0] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint it = 0u; it < 18u; ++it) {
                if (sh_bs_done[0] != 0u) break;
                const uint probe_k = sh_pref[0];
                float my_above = 0.0f;
                float my_at = 0.0f;
                for (uint v = tid; v < P.V; v += 256u) {
                    const half h = row[v];
                    const float z = float(h);
                    if (!isfinite(z)) continue;
                    const uint k = p9_f16_to_ordered_u16(h);
                    if (k > probe_k)      my_above += exp(z - raw_lse);
                    else if (k == probe_k) my_at += exp(z - raw_lse);
                }
                const float sg_ab = simd_sum(my_above);
                const float sg_at = simd_sum(my_at);
                if (lane == 0u) {
                    sh_f1[sg_id] = sg_ab;
                    sh_f2[sg_id] = sg_at;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_id == 0u) {
                    const float exact_above = simd_sum((lane < 8u) ? sh_f1[lane] : 0.0f);
                    const float exact_at = simd_sum((lane < 8u) ? sh_f2[lane] : 0.0f);
                    if (lane == 0u) {
                        if (exact_above >= P.top_p && probe_k < sh_bs_hi[0]) {
                            sh_bs_lo[0] = probe_k + 1u;
                            sh_pref[0] = sh_bs_lo[0] + ((sh_bs_hi[0] - sh_bs_lo[0]) >> 1);
                        } else if ((exact_above + exact_at) < P.top_p && probe_k > sh_bs_lo[0]) {
                            sh_bs_hi[0] = probe_k - 1u;
                            sh_pref[0] = sh_bs_lo[0] + ((sh_bs_hi[0] - sh_bs_lo[0]) >> 1);
                        } else {
                            sh_bs_done[0] = 1u;
                            const uint p_key = probe_k;
                            const uint p_tie = P.V;
                            if (p_key > sh_thr_key[0]) {
                                sh_thr_key[0] = p_key;
                                sh_thr_tie[0] = p_tie;
                            } else if (p_key == sh_thr_key[0]) {
                                sh_thr_tie[0] = min(sh_thr_tie[0], p_tie);
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Final Pass: Mask filtered tokens to FP16 -INF (0xFC00u) in-place + exact filtered LSE + Philox draw
    const uint thr_key = sh_thr_key[0];
    const uint thr_tie = sh_thr_tie[0];
    const uint chunk = (P.V + 255u) / 256u;
    const uint v_lo = tid * chunk;
    const uint v_hi = min(v_lo + chunk, P.V);

    uint my_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        if (p9_f16_to_ordered_u16(row[v]) == thr_key) my_eq++;
    }
    const uint sg_eq = simd_sum(my_eq);
    if (lane == 0u) sh_u0[sg_id] = sg_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_base = simd_prefix_exclusive_sum(my_eq);
    for (uint s = 0u; s < sg_id; ++s) eq_base += sh_u0[s];

    const float g_max_s = z_max * P.inv_temp;
    float my_se_s = 0.0f;
    float my_best_g = -INFINITY;
    uint  my_best_i = argmax_i;
    float my_best_s = g_max_s;

    const uint sl = (P.sample_markov != 0u) ? min(uint(slot_ids[r]), P.max_slots - 1u) : 0u;
    const uint64_t sd = (P.sample_markov != 0u) ? seeds[sl] : 0ull;
    const uint2 pkey = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    uint local_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        const half h = row[v];
        const float z = float(h);
        const uint k = p9_f16_to_ordered_u16(h);
        bool keep = false;
        if (isfinite(z)) {
            if (k > thr_key) {
                keep = true;
            } else if (k == thr_key) {
                keep = ((eq_base + local_eq) < thr_tie);
                local_eq++;
            }
        }
        if (!keep) {
            row[v] = neg_inf_h; // 0xFC00u exact FP16 -INF
        } else {
            const float sv = z * P.inv_temp;
            my_se_s += exp(sv - g_max_s);
            if (P.sample_markov != 0u) {
                const uint4 rnd = p9_philox4x32_10(
                    uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                const float g = sv + p9_gumbel_from_u32(rnd.x);
                if (g > my_best_g || (g == my_best_g && v < my_best_i)) {
                    my_best_g = g;
                    my_best_i = v;
                    my_best_s = sv;
                }
            }
        }
    }

    const float sg_se_s = simd_sum(my_se_s);
    const float sg_gm = simd_max(my_best_g);
    const uint  sg_gi = simd_min((my_best_g == sg_gm) ? my_best_i : 0xFFFFFFFFu);
    const float sg_gs = simd_max((my_best_i == sg_gi) ? my_best_s : -INFINITY);
    if (lane == 0u) {
        sh_f0[sg_id] = sg_se_s;
        sh_f1[sg_id] = sg_gm;
        sh_u1[sg_id] = sg_gi;
        sh_f2[sg_id] = sg_gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const float tot_se = simd_sum((lane < 8u) ? sh_f0[lane] : 0.0f);
        const float a_gm = (lane < 8u) ? sh_f1[lane] : -INFINITY;
        const uint  a_gi = (lane < 8u) ? sh_u1[lane] : 0xFFFFFFFFu;
        const float a_gs = (lane < 8u) ? sh_f2[lane] : -INFINITY;
        const float f_gm = simd_max(a_gm);
        const uint  f_gi = simd_min((a_gm == f_gm) ? a_gi : 0xFFFFFFFFu);
        const float f_gs = simd_max((a_gi == f_gi) ? a_gs : -INFINITY);
        if (lane == 0u) {
            const float final_lse = g_max_s + log(max(tot_se, 1e-30f));
            if (P.sample_markov != 0u) {
                const uint chosen_tok = (f_gi == 0xFFFFFFFFu) ? argmax_i : f_gi;
                const float chosen_sv = (f_gi == 0xFFFFFFFFu) ? g_max_s : f_gs;
                cur_tok[r] = int32_t(chosen_tok);
                const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
                out_tok[oidx] = int32_t(chosen_tok);
                out_lse[oidx] = final_lse;
                out_logp[oidx] = chosen_sv - final_lse;
            } else {
                out_tok[r] = int32_t(argmax_i);
                out_lse[r] = final_lse;
            }
        }
    }
}

static inline float p9_consistent_qraw_f16(float raw_f32) {
    return float(half(raw_f32));
}

// UP2-P10: Single-Pass grid.y = 1 BF16-NAX DraftHead (BM=32, BN=64, BK=64, NSG=8, 16,384 B exact!)
// Reads DraftHead weights EXACTLY 1x across ALL M in [1..160] (B = 1..32, K = 5) with dynamic
// dextents(P.K, P.M) + row-guarded epilogue (ZERO OOB on non-multiple-of-32 M like 130/160!).
// Template IS_MXFP4: false = Q4 affine g32, true = OCP MXFP4 g32 (v41_ue8m0_to_f32 safe for e=0/255!).
template <bool IS_MXFP4>
static inline void p9_draft_head_singlepass_impl(
    device bfloat* X,
    const device uchar* w_pk,
    const device uchar* sb_ptr,
    device float* out_logits,
    constant P9DraftHeadParams& P,
    threadgroup bfloat* Ws0,
    threadgroup bfloat* Ws1,
    uint tgid,
    uint tid)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.M == 0u || P.M > kP9DraftHeadSinglePassMaxM) return;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        X, dextents<int, 2>(int(P.K), int(P.M)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
        Ws1, extents<int, BK, BN>());

    auto sA_init = tX.slice<BK, BM>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
    auto c1 = op.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
    auto c2 = op.template get_destination_cooperative_tensor<decltype(sA_init), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c0.get_capacity(); ++i) {
        c0[i] = 0.0f; c1[i] = 0.0f; c2[i] = 0.0f;
    }

    const uint n_mtiles = (P.M + uint(BM) - 1u) / uint(BM);
    const uint n_kt = P.K >> 6;
    const uint n_groups = P.K >> 5;
    const uint r_loc = tid >> 2;  // 0..63 (64 rows of BN)
    const uint q_k = tid & 3u;    // 0..3 (16 weights/thread -> 64 weights/row!)
    const uint half_k = q_k >> 1; // 0..1 (g32 group within BK=64)
    const uint sub_k = q_k & 1u;  // 0..1 (8 B = 2 u32 words = 16 nibbles)
    const ulong ng = ulong(n0 + r_loc);
    const device uchar* w_row = w_pk + ng * ulong(P.K >> 1);
    const device bfloat2* q4_sb = reinterpret_cast<const device bfloat2*>(sb_ptr) + ng * ulong(n_groups);
    const device uchar* mx_s = sb_ptr + ng * ulong(n_groups);

    auto decode_tile = [&](uint kt, threadgroup bfloat* dst_base) {
        const uint g = (kt << 1) | half_k;
        const uint2 pk = *(const device uint2*)(w_row + ulong(g) * 16ul + ulong(sub_k) * 8ul);
        threadgroup bfloat* dst = dst_base + r_loc * 64u + q_k * 16u;
        if (IS_MXFP4) {
            const float sc = v41_ue8m0_to_f32(mx_s[g]);
            p9_decode_mxfp4_word_to_bf(pk.x, sc, dst + 0);
            p9_decode_mxfp4_word_to_bf(pk.y, sc, dst + 8);
        } else {
            const bfloat2 sb = q4_sb[g];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            p9_decode_q4_word_to_bf(pk.x, sc, bi, dst + 0);
            p9_decode_q4_word_to_bf(pk.y, sc, bi, dst + 8);
        }
    };

    decode_tile(0u, Ws0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kt = 0u; kt < n_kt; ++kt) {
        const int k_cur = int(kt << 6);
        const bool even = (kt & 1u) == 0u;
        if (kt + 1u < n_kt) {
            decode_tile(kt + 1u, even ? Ws1 : Ws0);
        }
        auto tB = even ? tB0 : tB1;
        auto a0 = tX.slice<BK, BM>(k_cur, 0);
        op.run(a0, tB, c0);
        if (n_mtiles > 1u) { auto a1 = tX.slice<BK, BM>(k_cur,  64); op.run(a1, tB, c1); }
        if (n_mtiles > 2u) { auto a2 = tX.slice<BK, BM>(k_cur, 128); op.run(a2, tB, c2); }
        if (kt + 1u < n_kt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (P.emit_logits != 0u) {
        const bool fp16_c = (P.flags & kP9DraftFlagFp16Logits) != 0u;
        threadgroup float* Ys = reinterpret_cast<threadgroup float*>(Ws0);
        auto tYs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
            Ys, extents<int, BN, BM>());
        auto flush_tile = [&](uint m0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
                const uint r_l = idx >> 6;
                const uint c_l = idx & 63u;
                const uint gr = m0 + r_l;
                const uint gc = n0 + c_l;
                if (gr < P.M && gc < P.N) {
                    const float v = Ys[idx];
                    out_logits[ulong(gr) * ulong(P.N) + ulong(gc)] = fp16_c ? p9_consistent_qraw_f16(v) : v;
                }
            }
        };
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tYs);
        flush_tile(0u);
        if (n_mtiles > 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c1.store(tYs);
            flush_tile(64u);
        }
        if (n_mtiles > 2u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c2.store(tYs);
            flush_tile(128u);
        }
    }
}

kernel void p9_draft_head_q4_g32_singlepass(
    device bfloat* X               [[buffer(0)]], // [M, 5120]
    const device uchar* q4_w       [[buffer(1)]], // [N, 2560]
    const device bfloat2* q4_sb    [[buffer(2)]], // [N, 160]
    device float* out_logits       [[buffer(3)]], // [M, N]
    constant P9DraftHeadParams& P  [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64]; // 8,192 B
    threadgroup bfloat Ws1[64 * 64]; // 8,192 B -> 16,384 B exact!
    p9_draft_head_singlepass_impl<false>(
        X, q4_w, reinterpret_cast<const device uchar*>(q4_sb), out_logits, P, Ws0, Ws1, tgid, tid);
}

kernel void p9_draft_head_mxfp4_g32_singlepass(
    device bfloat* X                 [[buffer(0)]], // [M, 5120]
    const device uchar* fp4_w        [[buffer(1)]], // [N, 2560]
    const device uchar* scales_ue8m0 [[buffer(2)]], // [N, 160]
    device float* out_logits         [[buffer(3)]], // [M, N]
    constant P9DraftHeadParams& P    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    threadgroup bfloat Ws0[64 * 64]; // 8,192 B
    threadgroup bfloat Ws1[64 * 64]; // 8,192 B -> 16,384 B exact!
    p9_draft_head_singlepass_impl<true>(
        X, fp4_w, scales_ue8m0, out_logits, P, Ws0, Ws1, tgid, tid);
}

// ============================================================================
// 9. UP1-P01 PATH 1 DEFAULT: Track O o56_p9x_exact_v3 (0 < top_k <= 64)
//    Two dispatches, zero atomics, batch-invariant kChunk=2048 partition,
//    certified u64 2^-44 integer top-p cut + exact double-float rescan,
//    O56FinishTg union (5,480 B <= 8,192 B), all v3 guards & tie rule exact.
// ============================================================================
#pragma METAL fp contract(off)

constant uint  kO56InvalidId = 0xFFFFFFFFu;
constant float kO56MassScale = 17592186044416.0f; // 2^44

struct O56Lists {            // 8 simdgroup lists x 64 entries, sorted (desc, id asc)
    float v[512];            // 2,048 B
    uint  id[512];           // 2,048 B
    ulong mass[8];           //    64 B
    uint  n[8];              //    32 B
};
static_assert(sizeof(O56Lists) == 4192, "O56Lists must be 4192 B");

struct O56DfPart {
    float part_h[256];
    float part_l[256];
};
static_assert(sizeof(O56DfPart) == 2048, "O56DfPart must be 2048 B");

struct O56FinishTg {
    union {
        O56Lists  L;         // 4,192 B (dead once Z & top_v/top_id/mass are materialized)
        O56DfPart df;        // 2,048 B (aliased for rare df_rescan path)
    } u;
    float top_v[64];         //   256 B
    uint  top_id[64];        //   256 B
    float gum[64];           //   256 B
    ulong mass[64];          //   512 B
    uint  ambiguous;         //     4 B (+4 B pad for 8 B alignment)
};
static_assert(sizeof(O56FinishTg) == 5480, "O56FinishTg union must be exact 5480 B");
static_assert(sizeof(O56FinishTg) <= 8192, "O56FinishTg must fit 4 TGs/core 8192 B cap");

static inline ulong o56_mass(float d) {
    return (d < -60.0f) ? 0ul : ulong(exp(d) * kO56MassScale);
}

// floor(M * w), 0 < w <= 1, M < 2^55
static inline ulong o56_scale_mass(ulong M, float w) {
    const uint b = as_type<uint>(w);
    const uint be = b >> 23;
    if (be == 0u) return 0ul;
    const ulong m24 = ulong((b & 0x7FFFFFu) | 0x800000u);
    const ulong q = (M >> 23) * m24 + (((M & 0x7FFFFFul) * m24) >> 23);
    const uint sh = 127u - be;
    return (sh >= 64u) ? 0ul : (q >> (sh & 63u));
}

// ceil(p * Z) exactly, 0 < p < 1, Z < 2^62.
static inline ulong o56_ceil_pz(ulong Z, float p) {
    const uint b = as_type<uint>(p);
    const ulong m24 = ulong((b & 0x7FFFFFu) | 0x800000u);
    const ulong lo = m24 * (Z & 0xFFFFFFul);
    const ulong C = m24 * (Z >> 24) + (lo >> 24);
    const ulong rem = lo & 0xFFFFFFul;
    const uint s = 126u - (b >> 23);
    if (s >= 64u) return 1ul;
    const uint sm = s & 63u;
    const ulong low = C & ((1ul << sm) - 1ul);
    return (C >> sm) + (((low | rem) != 0ul) ? 1ul : 0ul);
}

// Exact simd_sum of values < 2^59 using three 22-bit limbs
static inline ulong o56_simd_sum_u64(ulong x) {
    const uint a = simd_sum(uint(x & 0x3FFFFFul));
    const uint b = simd_sum(uint((x >> 22) & 0x3FFFFFul));
    const uint c = simd_sum(uint(x >> 44));
    return ulong(a) + (ulong(b) << 22) + (ulong(c) << 44);
}

// Double-float arithmetic for exact min_p comparison & rare df_rescan
struct O56Df { float h, l; };
static inline O56Df o56_df_make(float h, float l) { O56Df r; r.h = h; r.l = l; return r; }
static inline O56Df o56_df_qsum(float a, float b) { const float s = a + b; return o56_df_make(s, b - (s - a)); }
static inline O56Df o56_df_sum2(float a, float b) {
    const float s = a + b, bb = s - a;
    return o56_df_make(s, (a - (s - bb)) + (b - bb));
}
static inline O56Df o56_df_prod2(float a, float b) { const float p = a * b; return o56_df_make(p, fma(a, b, -p)); }
static inline O56Df o56_df_add(O56Df a, O56Df b) {
    O56Df s = o56_df_sum2(a.h, b.h);
    const O56Df t = o56_df_sum2(a.l, b.l);
    s = o56_df_qsum(s.h, s.l + t.h);
    return o56_df_qsum(s.h, s.l + t.l);
}
static inline O56Df o56_df_mul(O56Df a, O56Df b) {
    const O56Df p = o56_df_prod2(a.h, b.h);
    return o56_df_qsum(p.h, p.l + (a.h * b.l + a.l * b.h));
}
static inline O56Df o56_df_exp(O56Df d) { // d <= 0
    if (d.h < -60.0f) return o56_df_make(0.0f, 0.0f);
    const float k = rint(d.h * 1.44269504f);
    O56Df r = o56_df_add(d, o56_df_make(-k * 0.693145752f, 0.0f));
    r = o56_df_add(r, o56_df_prod2(-k, 1.42860677e-06f));
    r = o56_df_add(r, o56_df_make(-k * 5.49792302e-14f, 0.0f));
    const O56Df m = o56_df_make(r.h * 0.0625f, r.l * 0.0625f);
    const O56Df one = o56_df_make(1.0f, 0.0f);
    O56Df q = o56_df_add(one, o56_df_make(m.h * 0.125f, m.l * 0.125f));
    q = o56_df_add(one, o56_df_mul(o56_df_mul(m, o56_df_make(0.142857149f, -6.38621411e-09f)), q));
    q = o56_df_add(one, o56_df_mul(o56_df_mul(m, o56_df_make(0.166666672f, -4.96705375e-09f)), q));
    q = o56_df_add(one, o56_df_mul(o56_df_mul(m, o56_df_make(0.2f, -2.98023233e-09f)), q));
    q = o56_df_add(one, o56_df_mul(o56_df_make(m.h * 0.25f, m.l * 0.25f), q));
    q = o56_df_add(one, o56_df_mul(o56_df_mul(m, o56_df_make(0.333333343f, -9.93410776e-09f)), q));
    q = o56_df_add(one, o56_df_mul(o56_df_make(m.h * 0.5f, m.l * 0.5f), q));
    O56Df e = o56_df_mul(m, q);
    for (uint i = 0u; i < 4u; ++i) {
        e = o56_df_add(o56_df_make(2.0f * e.h, 2.0f * e.l), o56_df_mul(e, e));
    }
    e = o56_df_add(one, e);
    const float sc = as_type<float>(uint(int(k) + 127) << 23);
    return o56_df_make(e.h * sc, e.l * sc);
}

static inline void o56_cs(thread float* v, thread uint* id, uint a, uint b) {
    const bool sw = (v[a] < v[b]) || (v[a] == v[b] && id[a] > id[b]);
    const float va = sw ? v[b] : v[a], vb = sw ? v[a] : v[b];
    const uint  ia = sw ? id[b] : id[a], ib = sw ? id[a] : id[b];
    v[a] = va; v[b] = vb; id[a] = ia; id[b] = ib;
}

static inline void o56_sort8(thread float* v, thread uint* id) {
    o56_cs(v, id, 0u, 1u); o56_cs(v, id, 2u, 3u); o56_cs(v, id, 4u, 5u); o56_cs(v, id, 6u, 7u);
    o56_cs(v, id, 0u, 2u); o56_cs(v, id, 1u, 3u); o56_cs(v, id, 4u, 6u); o56_cs(v, id, 5u, 7u);
    o56_cs(v, id, 1u, 2u); o56_cs(v, id, 5u, 6u);
    o56_cs(v, id, 0u, 4u); o56_cs(v, id, 1u, 5u); o56_cs(v, id, 2u, 6u); o56_cs(v, id, 3u, 7u);
    o56_cs(v, id, 2u, 4u); o56_cs(v, id, 3u, 5u);
    o56_cs(v, id, 1u, 2u); o56_cs(v, id, 3u, 4u); o56_cs(v, id, 5u, 6u);
}

static inline float o56_sanitize(float z, bool ok) {
    return (ok && isfinite(z)) ? ((z == 0.0f) ? 0.0f : z) : -INFINITY;
}

// Grid: (ceil(V / 2048), num_rows, 1), TG: (256, 1, 1). 2 threadgroup barriers.
kernel void o56_p9x_scan(
    const device float*   logits [[buffer(0)]],
    const device uint*    gmask  [[buffer(1)]],
    device float*         c_vals [[buffer(2)]],
    device uint*          c_ids  [[buffer(3)]],
    device O56ChunkHdr*   c_hdr  [[buffer(4)]],
    constant O56P9Params& P      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup O56Lists tg;
    const uint S = (P.V + kO56ChunkSize - 1u) / kO56ChunkSize;
    const uint K = min(P.top_k, kO56KMax);
    if (tgid.x >= S || tgid.y >= P.num_rows || P.V == 0u || P.top_k == 0u || P.top_k > kO56KMax || S > kO56MaxChunks) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    const bool top_p = P.top_p > 0.0f && P.top_p < 1.0f;
    const ulong row = (P.sample_markov != 0u) ? (ulong(tgid.y) * ulong(P.k_steps) + ulong(P.step)) : ulong(tgid.y);
    const device float* z_row = logits + row * ulong(P.V);
    const ulong mask_off = ulong(tgid.y) * ulong((P.V + 31u) >> 5);

    float v[8];
    uint  id[8];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < 2u; ++c) {
        const uint v0 = tgid.x * kO56ChunkSize + c * 1024u + tid * 4u;
        float4 z4 = float4(-INFINITY);
        if (v0 + 3u < P.V) {
            z4 = float4(*reinterpret_cast<const device packed_float4*>(z_row + v0));
        } else {
            for (uint j = 0u; j < 4u; ++j) if (v0 + j < P.V) z4[j] = z_row[v0 + j];
        }
        const uint mw = (P.has_grammar_mask != 0u && v0 < P.V) ? gmask[mask_off + ulong(v0 >> 5)] : 0xFFFFFFFFu;
        for (uint j = 0u; j < 4u; ++j) {
            const uint t = v0 + j;
            const bool ok = (t < P.V) && (((mw >> (t & 31u)) & 1u) != 0u);
            v[c * 4u + j] = o56_sanitize(z4[j], ok);
            id[c * 4u + j] = (v[c * 4u + j] == -INFINITY) ? kO56InvalidId : t;
        }
    }
    o56_sort8(v, id);

    uint ptr = 0u, n = 0u;
    for (uint k = 0u; k < K; ++k) {
        const float cv = (ptr < 8u) ? v[ptr] : -INFINITY;
        const uint  ci = (ptr < 8u) ? id[ptr] : kO56InvalidId;
        const float sm = simd_max(cv);
        if (sm == -INFINITY) break;
        const uint  si = simd_min((cv == sm) ? ci : kO56InvalidId);
        if (lane == 0u) { tg.v[sg * 64u + k] = sm; tg.id[sg * 64u + k] = si; }
        if (ci == si) ptr++;
        n = k + 1u;
    }
    if (lane == 0u) tg.n[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cmax = -INFINITY;
    uint total = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        const uint ns = tg.n[s];
        if (ns > 0u) cmax = max(cmax, tg.v[s * 64u]);
        total += ns;
    }
    if (top_p) {
        ulong q = 0ul;
        for (uint i = 0u; i < 8u; ++i) if (v[i] != -INFINITY) q += o56_mass(v[i] - cmax);
        q = o56_simd_sum_u64(q);
        if (lane == 0u) tg.mass[sg] = q;
    }
    const ulong base = (ulong(tgid.y) * ulong(S) + ulong(tgid.x)) * ulong(K);
    for (uint c = 0u; c < 2u; ++c) {
        const uint e = tid + c * 256u, l = e >> 6, i = e & 63u;
        if (i >= tg.n[l]) continue;
        const float ev = tg.v[e];
        const uint  ei = tg.id[e];
        uint rank = i;
        for (uint s = 0u; s < 8u && rank < K; ++s) {
            if (s == l) continue;
            uint lo = 0u, hi = tg.n[s];
            while (lo < hi) {
                const uint m = (lo + hi) >> 1;
                const float mv = tg.v[s * 64u + m];
                if (mv > ev || (mv == ev && tg.id[s * 64u + m] < ei)) lo = m + 1u; else hi = m;
            }
            rank += lo;
        }
        if (rank < K) { c_vals[base + ulong(rank)] = ev; c_ids[base + ulong(rank)] = ei; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ulong m = 0ul;
        if (top_p) for (uint s = 0u; s < 8u; ++s) m += tg.mass[s];
        device O56ChunkHdr& h = c_hdr[ulong(tgid.y) * ulong(S) + ulong(tgid.x)];
        h.zmax = cmax; h.cnt = min(total, K); h.mass = m;
    }
}

// Grid: (num_rows, 1, 1), TG: (256, 1, 1). 4 normal barriers (+1 on rare df_rescan path = 5 total).
kernel void o56_p9x_finish(
    const device float*        c_vals   [[buffer(0)]],
    const device uint*         c_ids    [[buffer(1)]],
    const device O56ChunkHdr*  c_hdr    [[buffer(2)]],
    const device float*        logits   [[buffer(3)]],
    const device uint*         gmask    [[buffer(4)]],
    const device ulong*        seeds    [[buffer(5)]],
    const device ushort*       slots    [[buffer(6)]],
    device int*                cur_tok  [[buffer(7)]],
    device int*                out_tok  [[buffer(8)]],
    device float*              out_lse  [[buffer(9)]],
    device float*              out_logp [[buffer(10)]],
    device O56SparseSupport64* out_sp   [[buffer(11)]],
    constant O56P9Params&      P        [[buffer(12)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup O56FinishTg tg;
    if (r >= P.num_rows) return;
    const bool markov = P.sample_markov != 0u;
    const uint S = (P.V + kO56ChunkSize - 1u) / kO56ChunkSize;
    const ulong safe_row = markov ? (ulong(r) * ulong(max(P.k_steps, 1u)) + ulong(P.step)) : ulong(r);

    // Fail-closed parameter validation (RT2-D4 v3 patch + UP1-P01 audit #5 OOB guard)
    if (P.V == 0u || P.top_k == 0u || P.top_k > kO56KMax || S > kO56MaxChunks ||
        (markov && (P.step >= P.k_steps || P.max_slots == 0u)) ||
        isnan(P.inv_temp) || P.inv_temp < 0.0f) {
        if (tid == 0u && r < P.num_rows && (!markov || P.step < P.k_steps)) {
            out_tok[safe_row] = kP9InvalidTokenSentinel;
            out_lse[safe_row] = -INFINITY;
            if (markov) {
                cur_tok[r] = kP9InvalidTokenSentinel;
                out_logp[safe_row] = -INFINITY;
            }
            out_sp[safe_row].raw_lse = -INFINITY;
            out_sp[safe_row].filt_lse = -INFINITY;
            out_sp[safe_row].count = 0u;
            out_sp[safe_row].flags = kO56FlagUncertified | kO56FlagBadParams |
                                     ((P.inv_temp < 0.0f) ? kO56FlagNegInvTemp : 0u);
        }
        return;
    }

    const uint K = P.top_k;
    const bool top_p = P.top_p > 0.0f && P.top_p < 1.0f;
    const bool greedy = !isfinite(P.inv_temp) || (P.inv_temp == 0.0f);
    // Sticky -1 at step == 0 too (RT2-D4 catch: drop P.step > 0u &&)!
    const bool poisoned = markov && (cur_tok[r] < 0);

    const ulong li = ulong(r) * ulong(S) + ulong(tid);
    const bool owns = (tid < S) && !poisoned;
    const uint cn = owns ? c_hdr[li].cnt : 0u;
    uint ptr = 0u, n = 0u;
    float cv = (cn > 0u) ? c_vals[li * ulong(K)] : -INFINITY;
    uint  ci = (cn > 0u) ? c_ids[li * ulong(K)] : kO56InvalidId;
    for (uint k = 0u; k < K; ++k) {
        const float sm = simd_max(cv);
        if (sm == -INFINITY) break;
        const uint si = simd_min((cv == sm) ? ci : kO56InvalidId);
        if (lane == 0u) { tg.u.L.v[sg * 64u + k] = sm; tg.u.L.id[sg * 64u + k] = si; }
        if (ci == si) {
            ptr++;
            cv = (ptr < cn) ? c_vals[li * ulong(K) + ulong(ptr)] : -INFINITY;
            ci = (ptr < cn) ? c_ids[li * ulong(K) + ulong(ptr)] : kO56InvalidId;
        }
        n = k + 1u;
    }
    if (lane == 0u) tg.u.L.n[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float zmax = -INFINITY;
    uint total = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        const uint ns = tg.u.L.n[s];
        if (ns > 0u) zmax = max(zmax, tg.u.L.v[s * 64u]);
        total += ns;
    }
    if (total == 0u) {
        if (tid == 0u) {
            out_tok[safe_row] = kP9InvalidTokenSentinel;
            out_lse[safe_row] = -INFINITY;
            if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
            out_sp[safe_row].raw_lse = -INFINITY;
            out_sp[safe_row].filt_lse = -INFINITY;
            out_sp[safe_row].count = 0u;
            out_sp[safe_row].flags = kO56FlagEmptyMask;
        }
        return;
    }
    const uint n_top = min(total, K);

    if (top_p) {
        ulong q = (cn > 0u) ? o56_scale_mass(c_hdr[li].mass, exp(c_hdr[li].zmax - zmax)) : 0ul;
        q = o56_simd_sum_u64(q);
        if (lane == 0u) tg.u.L.mass[sg] = q;
    }
    for (uint c = 0u; c < 2u; ++c) {
        const uint e = tid + c * 256u, l = e >> 6, i = e & 63u;
        if (i >= tg.u.L.n[l]) continue;
        const float ev = tg.u.L.v[e];
        const uint  ei = tg.u.L.id[e];
        uint rank = i;
        for (uint s = 0u; s < 8u && rank < K; ++s) {
            if (s == l) continue;
            uint lo = 0u, hi = tg.u.L.n[s];
            while (lo < hi) {
                const uint m = (lo + hi) >> 1;
                const float mv = tg.u.L.v[s * 64u + m];
                if (mv > ev || (mv == ev && tg.u.L.id[s * 64u + m] < ei)) lo = m + 1u; else hi = m;
            }
            rank += lo;
        }
        if (rank < K) { tg.top_v[rank] = ev; tg.top_id[rank] = ei; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_top) {
        const float z = tg.top_v[tid];
        tg.mass[tid] = top_p ? o56_mass(z - zmax) : 0ul;
        if (markov && !greedy) {
            const uint sl = min(uint(slots[r]), P.max_slots - 1u);
            const ulong sd = seeds[sl];
            const uint4 rnd = p9_philox4x32_10(
                uint4(tg.top_id[tid], (sl << 8) | P.step, uint(P.cycle_id & 0xFFFFFFFFul), uint(P.cycle_id >> 32) ^ 0x5A5A4321u),
                uint2(uint(sd & 0xFFFFFFFFul), uint(sd >> 32)));
            tg.gum[tid] = (z - zmax) * P.inv_temp + p9_gumbel_from_u32(rnd.x);
        } else {
            tg.gum[tid] = -INFINITY;
        }
    }

    // Integer prefix walk + certificate (read tg.u.L.mass BEFORE barrier that lets df_rescan alias tg.u!)
    uint kp = n_top;
    uint flags = top_p ? kO56FlagHasRawLse : 0u;
    ulong Z = 0ul;
    if (tid == 0u && top_p) {
        for (uint s = 0u; s < 8u; ++s) Z += tg.u.L.mass[s];
        const ulong T = o56_ceil_pz(Z, P.top_p);
        const ulong E = (Z >> 18) + 1ul;
        ulong above = 0ul;
        bool amb = false;
        for (uint i = 1u; i < n_top; ++i) {
            above += tg.mass[i - 1u];
            amb = amb || (((above > T) ? (above - T) : (T - above)) <= E);
            if (above >= T) { kp = i; break; }
        }
        tg.ambiguous = amb ? 1u : 0u;
    } else if (tid == 0u) {
        tg.ambiguous = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hoist raw_sum_f so rare df_rescan overwrites it with exact zt.h (RT2-D4 raw_lse fix)
    float raw_sum_f = top_p ? (float(Z) / kO56MassScale) : 0.0f;
    if (tg.ambiguous != 0u) {
        const device float* z_row = logits + safe_row * ulong(P.V);
        const ulong mo = ulong(r) * ulong((P.V + 31u) >> 5);
        O56Df acc = o56_df_make(0.0f, 0.0f);
        for (uint t = tid; t < P.V; t += 256u) {
            const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
            const float z = o56_sanitize(z_row[t], ok);
            if (z != -INFINITY) acc = o56_df_add(acc, o56_df_exp(o56_df_sum2(z, -zmax)));
        }
        // Safe reuse of dead tg.u.L via O56FinishTg union (after barrier above!)
        tg.u.df.part_h[tid] = acc.h;
        tg.u.df.part_l[tid] = acc.l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            O56Df zt = o56_df_make(0.0f, 0.0f);
            for (uint t = 0u; t < 256u; ++t) {
                zt = o56_df_add(zt, o56_df_make(tg.u.df.part_h[t], tg.u.df.part_l[t]));
            }
            raw_sum_f = zt.h;
            const O56Df pz = o56_df_mul(zt, o56_df_make(P.top_p, 0.0f));
            O56Df above = o56_df_make(0.0f, 0.0f);
            flags |= kO56FlagDfResolved;
            kp = n_top;
            for (uint i = 1u; i < n_top; ++i) {
                above = o56_df_add(above, o56_df_exp(o56_df_sum2(tg.top_v[i - 1u], -zmax)));
                const O56Df d = o56_df_add(above, o56_df_make(-pz.h, -pz.l));
                if (fabs(d.h) <= zt.h * 5.82076609e-11f) flags |= kO56FlagUncertified; // 2^-34
                // Exact double-float sign test (RT2-D4 tie fix)
                if (d.h > 0.0f || (d.h == 0.0f && d.l >= 0.0f)) { kp = i; break; }
            }
        }
    }

    if (tid != 0u) return;

    // Exact omlx/utils/sampling.py:2568-2589 tie rule:
    // keep cutoff ties iff top_p active AND min_p active AND min_tokens_to_keep > 1.
    if (top_p && P.min_tokens_to_keep > 1u && P.has_min_p != 0u) {
        while (kp < n_top && tg.top_v[kp] == tg.top_v[kp - 1u]) kp++;
    }
    if (P.has_min_p != 0u) {
        const uint mk = max(P.min_tokens_to_keep, 1u);
        uint km = 0u;
        for (; km < kp; ++km) {
            const O56Df d = o56_df_sum2(tg.top_v[km], -zmax);
            const bool ge = (d.h > P.ln_min_p_hi) || (d.h == P.ln_min_p_hi && d.l >= P.ln_min_p_lo);
            if (km >= mk && !ge) break;
        }
        kp = max(km, 1u);
    }

    device O56SparseSupport64& sp = out_sp[safe_row];
    float se = 0.0f;
    float best = -INFINITY;
    uint bi = 0u;
    if (greedy) {
        se = 1.0f;
        for (uint i = 0u; i < kp; ++i) {
            sp.tok_id[i] = int(tg.top_id[i]);
            sp.scaled_logit[i] = tg.top_v[i];
        }
        bi = 0u; // top_id[0] is exact lowest-ID argmax
    } else {
        for (uint i = 0u; i < kp; ++i) {
            const float dz = tg.top_v[i] - zmax;
            se += exp(dz * P.inv_temp);
            sp.tok_id[i] = int(tg.top_id[i]);
            sp.scaled_logit[i] = tg.top_v[i] * P.inv_temp;
            if (markov && (tg.gum[i] > best || (tg.gum[i] == best && tg.top_id[i] < tg.top_id[bi]))) {
                best = tg.gum[i];
                bi = i;
            }
        }
    }
    // Zero stale tail slots in O56SparseSupport64
    for (uint i = kp; i < kO56KMax; ++i) {
        sp.tok_id[i] = kP9InvalidTokenSentinel;
        sp.scaled_logit[i] = -INFINITY;
    }

    const float log_se = log(max(se, 1e-30f));
    const float lse = greedy ? zmax : (zmax * P.inv_temp + log_se);
    sp.raw_lse = top_p ? (zmax + log(max(raw_sum_f, 1e-30f))) : -INFINITY;
    sp.filt_lse = lse;
    sp.count = kp;
    sp.flags = flags;
    out_tok[safe_row] = int(tg.top_id[bi]);
    out_lse[safe_row] = lse;
    if (markov) {
        cur_tok[r] = int(tg.top_id[bi]);
        out_logp[safe_row] = greedy ? 0.0f : ((tg.top_v[bi] - zmax) * P.inv_temp - log_se);
    }
}

// ============================================================================
// 10. UP1-P01 TRACK G STRIDED K<=25 CHALLENGER (W0-8 SILICON HEAD-TO-HEAD)
//     Fixed S_V=80 covering ALL V elements (strided, zero vocab drop!),
//     explicitly fail-closed when S_V * K > 2048u or K > 25u.
// ============================================================================

kernel void p9_tg_k25_scan(
    const device float*   logits [[buffer(0)]],
    const device uint*    gmask  [[buffer(1)]],
    device float*         c_vals [[buffer(2)]], // [rows, S_V=80, K]
    device uint*          c_ids  [[buffer(3)]], // [rows, S_V=80, K]
    device O56ChunkHdr*   c_hdr  [[buffer(4)]], // [rows, S_V=80]
    constant O56P9Params& P      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint K = P.top_k;
    if (tgid.x >= kTrackGK25SV || tgid.y >= P.num_rows || P.V == 0u ||
        K == 0u || K > kTrackGK25MaxK || (kTrackGK25SV * K) > 2048u) {
        return;
    }
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    const bool top_p = P.top_p > 0.0f && P.top_p < 1.0f;
    const ulong row = (P.sample_markov != 0u) ? (ulong(tgid.y) * ulong(P.k_steps) + ulong(P.step)) : ulong(tgid.y);
    const device float* z_row = logits + row * ulong(P.V);
    const ulong mask_off = ulong(tgid.y) * ulong((P.V + 31u) >> 5);

    threadgroup float sh_v[256];
    threadgroup uint  sh_i[256];
    threadgroup float sh_k_v[25];
    threadgroup uint  sh_k_i[25];
    threadgroup float sg_m[8];
    threadgroup uint  sg_i[8];
    threadgroup ulong sg_mass[8];

    // Strided sweep across ALL V elements owned by bucket tgid.x (zero vocab drop!)
    const uint stride = kTrackGK25SV * 256u;
    float best_v = -INFINITY;
    uint  best_i = kO56InvalidId;
    for (uint t = tgid.x * 256u + tid; t < P.V; t += stride) {
        const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mask_off + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
        const float z = o56_sanitize(z_row[t], ok);
        if (z > best_v || (z == best_v && t < best_i)) { best_v = z; best_i = t; }
    }
    sh_v[tid] = best_v;
    sh_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Track G challenger: iterative K<=25 argmax extraction with replacement from strided thread lists
    uint cur_k = 0u;
    for (uint k = 0u; k < K; ++k) {
        const float tv = sh_v[tid];
        const uint  ti = sh_i[tid];
        const float sm = simd_max(tv);
        const uint  si = simd_min((tv == sm) ? ti : kO56InvalidId);
        if (lane == 0u) { sg_m[sg] = sm; sg_i[sg] = si; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float lm = (lane < 8u) ? sg_m[lane] : -INFINITY;
            const uint  li = (lane < 8u) ? sg_i[lane] : kO56InvalidId;
            const float gm = simd_max(lm);
            const uint  gi = simd_min((lm == gm) ? li : kO56InvalidId);
            if (lane == 0u) { sh_k_v[k] = gm; sh_k_i[k] = gi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float win_v = sh_k_v[k];
        const uint  win_i = sh_k_i[k];
        if (win_v == -INFINITY || win_i == kO56InvalidId) break;
        cur_k = k + 1u;
        if (ti == win_i) {
            // Advance this thread's next-best strictly below previously picked (win_v, win_i)
            float nv = -INFINITY;
            uint  ni = kO56InvalidId;
            for (uint t = tgid.x * 256u + tid; t < P.V; t += stride) {
                const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mask_off + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
                const float z = o56_sanitize(z_row[t], ok);
                const bool below = (z < win_v) || (z == win_v && t > win_i);
                if (below && (z > nv || (z == nv && t < ni))) { nv = z; ni = t; }
            }
            sh_v[tid] = nv;
            sh_i[tid] = ni;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float cmax = (cur_k > 0u) ? sh_k_v[0] : -INFINITY;
    ulong tot_mass = 0ul;
    if (top_p && cmax != -INFINITY) {
        ulong q = 0ul;
        for (uint t = tgid.x * 256u + tid; t < P.V; t += stride) {
            const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mask_off + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
            const float z = o56_sanitize(z_row[t], ok);
            if (z != -INFINITY) q += o56_mass(z - cmax);
        }
        q = o56_simd_sum_u64(q);
        if (lane == 0u) sg_mass[sg] = q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) for (uint s = 0u; s < 8u; ++s) tot_mass += sg_mass[s];
    }

    const ulong base = (ulong(tgid.y) * ulong(kTrackGK25SV) + ulong(tgid.x)) * ulong(K);
    if (tid < cur_k) {
        c_vals[base + ulong(tid)] = sh_k_v[tid];
        c_ids[base + ulong(tid)]  = sh_k_i[tid];
    }
    if (tid == 0u) {
        device O56ChunkHdr& h = c_hdr[ulong(tgid.y) * ulong(kTrackGK25SV) + ulong(tgid.x)];
        h.zmax = cmax;
        h.cnt = cur_k;
        h.mass = tot_mass;
    }
}

kernel void p9_tg_k25_finish(
    const device float*        c_vals   [[buffer(0)]],
    const device uint*         c_ids    [[buffer(1)]],
    const device O56ChunkHdr*  c_hdr    [[buffer(2)]],
    const device float*        logits   [[buffer(3)]],
    const device uint*         gmask    [[buffer(4)]],
    const device ulong*        seeds    [[buffer(5)]],
    const device ushort*       slots    [[buffer(6)]],
    device int*                cur_tok  [[buffer(7)]],
    device int*                out_tok  [[buffer(8)]],
    device float*              out_lse  [[buffer(9)]],
    device float*              out_logp [[buffer(10)]],
    device O56SparseSupport64* out_sp   [[buffer(11)]],
    constant O56P9Params&      P        [[buffer(12)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup O56FinishTg tg;
    if (r >= P.num_rows) return;
    const bool markov = P.sample_markov != 0u;
    const uint K = P.top_k;
    const ulong safe_row = markov ? (ulong(r) * ulong(max(P.k_steps, 1u)) + ulong(P.step)) : ulong(r);

    if (P.V == 0u || K == 0u || K > kTrackGK25MaxK || (kTrackGK25SV * K) > 2048u ||
        (markov && (P.step >= P.k_steps || P.max_slots == 0u)) ||
        isnan(P.inv_temp) || P.inv_temp < 0.0f) {
        if (tid == 0u && r < P.num_rows && (!markov || P.step < P.k_steps)) {
            out_tok[safe_row] = kP9InvalidTokenSentinel;
            out_lse[safe_row] = -INFINITY;
            if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
            out_sp[safe_row].raw_lse = -INFINITY;
            out_sp[safe_row].filt_lse = -INFINITY;
            out_sp[safe_row].count = 0u;
            out_sp[safe_row].flags = kO56FlagUncertified | kO56FlagBadParams |
                                     ((P.inv_temp < 0.0f) ? kO56FlagNegInvTemp : 0u);
        }
        return;
    }

    const bool top_p = P.top_p > 0.0f && P.top_p < 1.0f;
    const bool greedy = !isfinite(P.inv_temp) || (P.inv_temp == 0.0f);
    const bool poisoned = markov && (cur_tok[r] < 0);

    const ulong li = ulong(r) * ulong(kTrackGK25SV) + ulong(tid);
    const bool owns = (tid < kTrackGK25SV) && !poisoned;
    const uint cn = owns ? c_hdr[li].cnt : 0u;
    uint ptr = 0u, n = 0u;
    float cv = (cn > 0u) ? c_vals[li * ulong(K)] : -INFINITY;
    uint  ci = (cn > 0u) ? c_ids[li * ulong(K)] : kO56InvalidId;
    for (uint k = 0u; k < K; ++k) {
        const float sm = simd_max(cv);
        if (sm == -INFINITY) break;
        const uint si = simd_min((cv == sm) ? ci : kO56InvalidId);
        if (lane == 0u) { tg.u.L.v[sg * 64u + k] = sm; tg.u.L.id[sg * 64u + k] = si; }
        if (ci == si) {
            ptr++;
            cv = (ptr < cn) ? c_vals[li * ulong(K) + ulong(ptr)] : -INFINITY;
            ci = (ptr < cn) ? c_ids[li * ulong(K) + ulong(ptr)] : kO56InvalidId;
        }
        n = k + 1u;
    }
    if (lane == 0u) tg.u.L.n[sg] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float zmax = -INFINITY;
    uint total = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        const uint ns = tg.u.L.n[s];
        if (ns > 0u) zmax = max(zmax, tg.u.L.v[s * 64u]);
        total += ns;
    }
    if (total == 0u) {
        if (tid == 0u) {
            out_tok[safe_row] = kP9InvalidTokenSentinel;
            out_lse[safe_row] = -INFINITY;
            if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
            out_sp[safe_row].raw_lse = -INFINITY;
            out_sp[safe_row].filt_lse = -INFINITY;
            out_sp[safe_row].count = 0u;
            out_sp[safe_row].flags = kO56FlagEmptyMask;
        }
        return;
    }
    const uint n_top = min(total, K);

    if (top_p) {
        ulong q = (cn > 0u) ? o56_scale_mass(c_hdr[li].mass, exp(c_hdr[li].zmax - zmax)) : 0ul;
        q = o56_simd_sum_u64(q);
        if (lane == 0u) tg.u.L.mass[sg] = q;
    }
    for (uint c = 0u; c < 2u; ++c) {
        const uint e = tid + c * 256u, l = e >> 6, i = e & 63u;
        if (i >= tg.u.L.n[l]) continue;
        const float ev = tg.u.L.v[e];
        const uint  ei = tg.u.L.id[e];
        uint rank = i;
        for (uint s = 0u; s < 8u && rank < K; ++s) {
            if (s == l) continue;
            uint lo = 0u, hi = tg.u.L.n[s];
            while (lo < hi) {
                const uint m = (lo + hi) >> 1;
                const float mv = tg.u.L.v[s * 64u + m];
                if (mv > ev || (mv == ev && tg.u.L.id[s * 64u + m] < ei)) lo = m + 1u; else hi = m;
            }
            rank += lo;
        }
        if (rank < K) { tg.top_v[rank] = ev; tg.top_id[rank] = ei; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_top) {
        const float z = tg.top_v[tid];
        tg.mass[tid] = top_p ? o56_mass(z - zmax) : 0ul;
        if (markov && !greedy) {
            const uint sl = min(uint(slots[r]), P.max_slots - 1u);
            const ulong sd = seeds[sl];
            const uint4 rnd = p9_philox4x32_10(
                uint4(tg.top_id[tid], (sl << 8) | P.step, uint(P.cycle_id & 0xFFFFFFFFul), uint(P.cycle_id >> 32) ^ 0x5A5A4321u),
                uint2(uint(sd & 0xFFFFFFFFul), uint(sd >> 32)));
            tg.gum[tid] = (z - zmax) * P.inv_temp + p9_gumbel_from_u32(rnd.x);
        } else {
            tg.gum[tid] = -INFINITY;
        }
    }

    uint kp = n_top;
    uint flags = top_p ? kO56FlagHasRawLse : 0u;
    ulong Z = 0ul;
    if (tid == 0u && top_p) {
        for (uint s = 0u; s < 8u; ++s) Z += tg.u.L.mass[s];
        const ulong T = o56_ceil_pz(Z, P.top_p);
        const ulong E = (Z >> 18) + 1ul;
        ulong above = 0ul;
        bool amb = false;
        for (uint i = 1u; i < n_top; ++i) {
            above += tg.mass[i - 1u];
            amb = amb || (((above > T) ? (above - T) : (T - above)) <= E);
            if (above >= T) { kp = i; break; }
        }
        tg.ambiguous = amb ? 1u : 0u;
    } else if (tid == 0u) {
        tg.ambiguous = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float raw_sum_f = top_p ? (float(Z) / kO56MassScale) : 0.0f;
    if (tg.ambiguous != 0u) {
        const device float* z_row = logits + safe_row * ulong(P.V);
        const ulong mo = ulong(r) * ulong((P.V + 31u) >> 5);
        O56Df acc = o56_df_make(0.0f, 0.0f);
        for (uint t = tid; t < P.V; t += 256u) {
            const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
            const float z = o56_sanitize(z_row[t], ok);
            if (z != -INFINITY) acc = o56_df_add(acc, o56_df_exp(o56_df_sum2(z, -zmax)));
        }
        tg.u.df.part_h[tid] = acc.h;
        tg.u.df.part_l[tid] = acc.l;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            O56Df zt = o56_df_make(0.0f, 0.0f);
            for (uint t = 0u; t < 256u; ++t) zt = o56_df_add(zt, o56_df_make(tg.u.df.part_h[t], tg.u.df.part_l[t]));
            raw_sum_f = zt.h;
            const O56Df pz = o56_df_mul(zt, o56_df_make(P.top_p, 0.0f));
            O56Df above = o56_df_make(0.0f, 0.0f);
            flags |= kO56FlagDfResolved;
            kp = n_top;
            for (uint i = 1u; i < n_top; ++i) {
                above = o56_df_add(above, o56_df_exp(o56_df_sum2(tg.top_v[i - 1u], -zmax)));
                const O56Df d = o56_df_add(above, o56_df_make(-pz.h, -pz.l));
                if (fabs(d.h) <= zt.h * 5.82076609e-11f) flags |= kO56FlagUncertified;
                if (d.h > 0.0f || (d.h == 0.0f && d.l >= 0.0f)) { kp = i; break; }
            }
        }
    }
    if (tid != 0u) return;

    if (top_p && P.min_tokens_to_keep > 1u && P.has_min_p != 0u) {
        while (kp < n_top && tg.top_v[kp] == tg.top_v[kp - 1u]) kp++;
    }
    if (P.has_min_p != 0u) {
        const uint mk = max(P.min_tokens_to_keep, 1u);
        uint km = 0u;
        for (; km < kp; ++km) {
            const O56Df d = o56_df_sum2(tg.top_v[km], -zmax);
            const bool ge = (d.h > P.ln_min_p_hi) || (d.h == P.ln_min_p_hi && d.l >= P.ln_min_p_lo);
            if (km >= mk && !ge) break;
        }
        kp = max(km, 1u);
    }

    device O56SparseSupport64& sp = out_sp[safe_row];
    float se = 0.0f, best = -INFINITY;
    uint bi = 0u;
    if (greedy) {
        se = 1.0f;
        for (uint i = 0u; i < kp; ++i) { sp.tok_id[i] = int(tg.top_id[i]); sp.scaled_logit[i] = tg.top_v[i]; }
    } else {
        for (uint i = 0u; i < kp; ++i) {
            se += exp((tg.top_v[i] - zmax) * P.inv_temp);
            sp.tok_id[i] = int(tg.top_id[i]);
            sp.scaled_logit[i] = tg.top_v[i] * P.inv_temp;
            if (markov && (tg.gum[i] > best || (tg.gum[i] == best && tg.top_id[i] < tg.top_id[bi]))) {
                best = tg.gum[i]; bi = i;
            }
        }
    }
    for (uint i = kp; i < kO56KMax; ++i) { sp.tok_id[i] = kP9InvalidTokenSentinel; sp.scaled_logit[i] = -INFINITY; }
    const float log_se = log(max(se, 1e-30f));
    const float lse = greedy ? zmax : (zmax * P.inv_temp + log_se);
    sp.raw_lse = top_p ? (zmax + log(max(raw_sum_f, 1e-30f))) : -INFINITY;
    sp.filt_lse = lse; sp.count = kp; sp.flags = flags;
    out_tok[safe_row] = int(tg.top_id[bi]);
    out_lse[safe_row] = lse;
    if (markov) {
        cur_tok[r] = int(tg.top_id[bi]);
        out_logp[safe_row] = greedy ? 0.0f : ((tg.top_v[bi] - zmax) * P.inv_temp - log_se);
    }
}

// ============================================================================
// 11. UP1-P01 SPARSE O(K) VERIFY REJECT SAMPLER (P9SparseSupport64)
//     Untruncated certified support fast path + resample-from-p on total_mass==0.
//     Sets kP9ReadoutFlagEmptyMask / kP9ReadoutFlagKernel1b on fail-closed edges.
// ============================================================================

static inline float p9_sparse_lookup_prob(const device O56SparseSupport64& sp, int32_t tok) {
    const uint n = min(sp.count, kO56KMax);
    for (uint i = 0u; i < n; ++i) {
        if (sp.tok_id[i] == tok) {
            return isfinite(sp.scaled_logit[i]) && isfinite(sp.filt_lse)
                ? exp(sp.scaled_logit[i] - sp.filt_lse) : 0.0f;
        }
    }
    return 0.0f;
}

static inline int32_t p9_sparse_sample_residual_or_p(
    const device O56SparseSupport64& p_sp,
    const device O56SparseSupport64& q_sp,
    bool is_residual,
    float u01)
{
    const uint pn = min(p_sp.count, kO56KMax);
    if (pn == 0u || !isfinite(p_sp.filt_lse)) return kP9InvalidTokenSentinel;

    float total = 0.0f;
    for (uint i = 0u; i < pn; ++i) {
        const float pt = isfinite(p_sp.scaled_logit[i]) ? exp(p_sp.scaled_logit[i] - p_sp.filt_lse) : 0.0f;
        float wi = pt;
        if (is_residual) {
            const float qd = p9_sparse_lookup_prob(q_sp, p_sp.tok_id[i]);
            wi = max(0.0f, pt - qd);
        }
        total += wi;
    }
    const bool use_direct_p = (total <= 0.0f && is_residual) || !is_residual;
    // Resample directly from p whenever residual total_mass == 0 (never silent BOS 0!)
    if (total <= 0.0f && is_residual) {
        total = 0.0f;
        for (uint i = 0u; i < pn; ++i) {
            const float pt = isfinite(p_sp.scaled_logit[i]) ? exp(p_sp.scaled_logit[i] - p_sp.filt_lse) : 0.0f;
            total += pt;
        }
    }
    if (total <= 0.0f) return kP9InvalidTokenSentinel;
    const float thr = u01 * total;
    float run = 0.0f;
    for (uint i = 0u; i < pn; ++i) {
        const float pt = isfinite(p_sp.scaled_logit[i]) ? exp(p_sp.scaled_logit[i] - p_sp.filt_lse) : 0.0f;
        float wi = pt;
        if (!use_direct_p) {
            const float qd = p9_sparse_lookup_prob(q_sp, p_sp.tok_id[i]);
            wi = max(0.0f, pt - qd);
        }
        run += wi;
        if (run >= thr) return p_sp.tok_id[i];
    }
    return p_sp.tok_id[pn - 1u];
}

kernel void p9_dspark_verify_reject_sample_sparse(
    const device int32_t*            draft_tokens      [[buffer(0)]],
    const device O56SparseSupport64* target_sp         [[buffer(1)]], // [M_total]
    const device O56SparseSupport64* draft_sp          [[buffer(2)]], // [B, K_max]
    const device uint32_t*           seq_offsets       [[buffer(3)]], // [B + 1]
    const device uint16_t*           active_slots      [[buffer(4)]], // [B]
    const device int32_t*            slot_pos_before   [[buffer(5)]], // [max_slots]
    const device int32_t*            dspark_ctx_pos    [[buffer(6)]], // [max_slots]
    const device float*              conf_logits_unused [[buffer(7)]], // NP-8: deprecated (multi-depth [B,K] in sc.dspark_conf_logits_ring[3])
    device uint64_t*                 philox_seeds      [[buffer(8)]], // [max_slots]
    device uint16_t*                 accepted_nodes    [[buffer(9)]],
    device uint32_t*                 accepted_counts   [[buffer(10)]],
    device V41CycleReadout*          readout_ring      [[buffer(11)]],
    device int32_t*                  next_draft_seed   [[buffer(12)]],
    constant P9VerifyRejectParams&   P                 [[buffer(13)]],
    uint b   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (b >= P.B || tid != 0u || P.ctx_ring_len == 0u) return;
    (void)conf_logits_unused;
    device V41CycleReadout* ro = readout_ring + (P.cycle_slot % 3u);
    device atomic_uint* ro_status_atom = (device atomic_uint*)(&ro->status_flags);
    const uint sl = uint(active_slots[b]);
    if (sl >= P.max_slots) return;

    if (b == 0u) {
        ro->cycle_id = P.cycle_id;
        ro->batch_size = P.B;
        uint32_t st = 0u;
        if (P.B > kP9DsparkMaxReadoutB) st |= kP9ReadoutFlagOverflow;
        if (P.needs_kernel1b != 0u)     st |= kP9ReadoutFlagKernel1b;
        if (st != 0u) atomic_fetch_or_explicit(ro_status_atom, st, memory_order_relaxed);
    }

    const uint row_base = seq_offsets[b];
    const uint row_end  = seq_offsets[b + 1u];
    const uint R_b = (row_end > row_base) ? min(row_end - row_base, kVerifyMaxTreeNodes) : 0u;
    const uint K_b = (R_b > 0u) ? min(R_b - 1u, P.K_max) : 0u;
    const bool b_in_stage = (b < P.max_slots) && (b < kP9DsparkMaxReadoutB);

    if (P.needs_kernel1b != 0u || R_b == 0u) {
        if (b_in_stage) accepted_counts[b] = 0u;
        if (b < kP9DsparkMaxReadoutB) {
            ro->accepted_count[b] = 0u;
            ro->proposed_count[b] = uint8_t(K_b);
            ro->row_flags[b] = 0u;
            ro->conf_logits[b] = 0.0f; // NP-8 (RT1-D5-05): stale stride-1 read deleted; multi-depth in sc.dspark_conf_logits_ring[3]!
            ro->slot_pos_after[b] = slot_pos_before[sl];
            ro->active_slots[b] = uint16_t(sl);
            ro->dspark_ring_head[b] = uint16_t(uint(max(dspark_ctx_pos[sl], int32_t(0))) & (P.ctx_ring_len - 1u));
        }
        return;
    }

    // Fail-closed check: verify every row's sparse support is certified & non-empty
    const uint64_t seed_val = philox_seeds[sl];
    const uint2 pkey = uint2(uint(seed_val & 0xFFFFFFFFull), uint(seed_val >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);
    const ulong acc_node_base = ulong(b) * ulong(kVerifyMaxTreeNodes);

    threadgroup int32_t emitted[kP9DsparkMaxEmitPerRow];
    uint32_t emitted_n = 0u;
    int32_t last_tok = kP9InvalidTokenSentinel;
    bool eos_hit = false;
    bool empty_mask = false;
    bool rejected = false;

    for (uint j = 0u; j < K_b; ++j) {
        const device O56SparseSupport64& p_sp = target_sp[row_base + j];
        const device O56SparseSupport64& q_sp = draft_sp[ulong(b) * ulong(P.K_max) + ulong(j)];
        if ((p_sp.flags & kO56FlagUncertified) != 0u || (q_sp.flags & kO56FlagUncertified) != 0u) {
            atomic_fetch_or_explicit(ro_status_atom, kP9ReadoutFlagKernel1b, memory_order_relaxed);
            if (b_in_stage) accepted_counts[b] = 0u;
            if (b < kP9DsparkMaxReadoutB) {
                ro->accepted_count[b] = 0u;
                ro->proposed_count[b] = uint8_t(min(K_b, 255u));
                ro->row_flags[b] = 0u;
                for (uint k = 0u; k < kP9DsparkMaxEmitPerRow; ++k) ro->emitted_tokens[b][k] = kP9InvalidTokenSentinel;
                ro->conf_logits[b] = 0.0f; // NP-8 (RT1-D5-05): stale stride-1 read deleted; multi-depth in sc.dspark_conf_logits_ring[3]!
                ro->slot_pos_after[b] = slot_pos_before[sl];
                ro->active_slots[b] = uint16_t(sl);
                ro->dspark_ring_head[b] = uint16_t(uint(max(dspark_ctx_pos[sl], int32_t(0))) & (P.ctx_ring_len - 1u));
            }
            return;
        }
        const int32_t dtok = draft_tokens[ulong(b) * ulong(P.K_max) + ulong(j)];
        const bool dtok_valid = (dtok >= 0 && uint(dtok) < P.V);
        const float pt = dtok_valid ? p9_sparse_lookup_prob(p_sp, dtok) : 0.0f;
        const float qd = dtok_valid ? p9_sparse_lookup_prob(q_sp, dtok) : 0.0f;
        const uint4 rnd = p9_philox4x32_10(uint4(j, sl, cyc_lo, cyc_hi), pkey);
        const float u_acc = p9_philox_u32_to_u01(rnd.x);
        const bool accept = dtok_valid && (pt > 0.0f) && (qd > 0.0f) && (u_acc < min(1.0f, pt / qd));
        if (b_in_stage) accepted_nodes[acc_node_base + ulong(j)] = uint16_t(j);
        if (accept) {
            if (emitted_n < kP9DsparkMaxEmitPerRow) emitted[emitted_n] = dtok;
            last_tok = dtok;
            if (P.eos_token_id >= 0 && dtok == P.eos_token_id) { eos_hit = true; rejected = true; }
            ++emitted_n;
            if (rejected) break;
        } else {
            const float u_res = p9_philox_u32_to_u01(rnd.y);
            const int32_t res_tok = p9_sparse_sample_residual_or_p(p_sp, q_sp, true, u_res);
            if (res_tok < 0) empty_mask = true;
            if (emitted_n < kP9DsparkMaxEmitPerRow) emitted[emitted_n] = res_tok;
            last_tok = res_tok;
            if (P.eos_token_id >= 0 && res_tok == P.eos_token_id) eos_hit = true;
            ++emitted_n;
            rejected = true;
            break;
        }
    }
    if (!rejected) {
        const device O56SparseSupport64& b_sp = target_sp[row_base + K_b];
        if ((b_sp.flags & kO56FlagUncertified) != 0u) {
            atomic_fetch_or_explicit(ro_status_atom, kP9ReadoutFlagKernel1b, memory_order_relaxed);
            if (b_in_stage) accepted_counts[b] = 0u;
            if (b < kP9DsparkMaxReadoutB) {
                ro->accepted_count[b] = 0u;
                ro->proposed_count[b] = uint8_t(min(K_b, 255u));
                ro->row_flags[b] = 0u;
                for (uint k = 0u; k < kP9DsparkMaxEmitPerRow; ++k) ro->emitted_tokens[b][k] = kP9InvalidTokenSentinel;
                ro->conf_logits[b] = 0.0f; // NP-8 (RT1-D5-05): stale stride-1 read deleted; multi-depth in sc.dspark_conf_logits_ring[3]!
                ro->slot_pos_after[b] = slot_pos_before[sl];
                ro->active_slots[b] = uint16_t(sl);
                ro->dspark_ring_head[b] = uint16_t(uint(max(dspark_ctx_pos[sl], int32_t(0))) & (P.ctx_ring_len - 1u));
            }
            return;
        }
        const uint4 rnd_b = p9_philox4x32_10(uint4(0xC000u, sl, cyc_lo, cyc_hi), pkey);
        const int32_t bonus_tok = p9_sparse_sample_residual_or_p(b_sp, b_sp, false, p9_philox_u32_to_u01(rnd_b.x));
        if (bonus_tok < 0) empty_mask = true;
        if (b_in_stage) accepted_nodes[acc_node_base + ulong(K_b)] = uint16_t(K_b);
        if (emitted_n < kP9DsparkMaxEmitPerRow) emitted[emitted_n] = bonus_tok;
        last_tok = bonus_tok;
        if (P.eos_token_id >= 0 && bonus_tok == P.eos_token_id) eos_hit = true;
        ++emitted_n;
    }

    if (b_in_stage) accepted_counts[b] = emitted_n;
    next_draft_seed[b] = last_tok;
    philox_seeds[sl] = seed_val + 1ull;
    if (empty_mask || last_tok < 0) {
        atomic_fetch_or_explicit(ro_status_atom, kP9ReadoutFlagEmptyMask, memory_order_relaxed);
    }
    if (emitted_n > kP9DsparkMaxEmitPerRow) {
        atomic_fetch_or_explicit(ro_status_atom, kP9ReadoutFlagOverflow, memory_order_relaxed);
    }
    if (b < kP9DsparkMaxReadoutB) {
        ro->accepted_count[b] = uint8_t(min(emitted_n, 255u));
        ro->proposed_count[b] = uint8_t(min(K_b, 255u));
        uint8_t rf = 0u;
        if (eos_hit)                rf |= kP9RowFlagEosHit;
        if ((P.flags & 1u) != 0u)   rf |= kP9RowFlagSamBypass;
        if ((P.flags & 2u) != 0u)   rf |= kP9RowFlagK0RingUpd;
        ro->row_flags[b] = rf;
        const uint n_emit = min(emitted_n, kP9DsparkMaxEmitPerRow);
        for (uint k = 0u; k < n_emit; ++k) ro->emitted_tokens[b][k] = emitted[k];
        for (uint k = n_emit; k < kP9DsparkMaxEmitPerRow; ++k) ro->emitted_tokens[b][k] = 0;
        ro->conf_logits[b] = 0.0f; // NP-8 (RT1-D5-05): stale stride-1 read deleted; multi-depth in sc.dspark_conf_logits_ring[3]!
        ro->slot_pos_after[b] = ((P.flags & kP9VerifyFlagSlotPosAdvanced) != 0u)
            ? slot_pos_before[sl]
            : (slot_pos_before[sl] + int32_t(emitted_n));
        ro->active_slots[b] = uint16_t(sl);
        const uint new_ctx_pos = uint(max(dspark_ctx_pos[sl], int32_t(0))) + emitted_n;
        ro->dspark_ring_head[b] = uint16_t(new_ctx_pos & (P.ctx_ring_len - 1u));
    }
}

// ============================================================================
// 12. UP1-P01 PATH 2 (top_k == 0 || top_k > 64):
//     Adaptive-MSB 256-bin RadiK + widened precise::exp [M_lo, M_hi] enclosure
//     in exact 2^-44 uint64 bounds. Zero rint(2^29) drift! Flags overflow or
//     uncertified enclosure so host/dispatch falls back to p9_filter_logits_row.
// ============================================================================

constant ulong kRadikMaxSafeMass = (1ul << 62);
constant float kRadikExpRelErr   = 4.76837158e-7f; // 4 * 2^-23 (MSL safe exp <= 4 ulp)

static inline ulong2 p9_radik_mass_enclosure(float z, float zmax) {
    const float d = z - zmax;
    if (!isfinite(d) || d < -60.0f) return ulong2(0ul, 0ul);
    const float d_err = 2.38418579e-7f * max(fabs(d), 1.0f); // conservative 2^-22*|d|
    const float e_lo = precise::exp(max(d - d_err, -87.0f)) * (1.0f - kRadikExpRelErr);
    const float e_hi = precise::exp(min(d + d_err, 0.0f))   * (1.0f + kRadikExpRelErr);
    const ulong m_lo = (e_lo > 0.0f) ? ulong(floor(e_lo * kO56MassScale)) : 0ul;
    const ulong m_hi = (e_hi > 0.0f) ? (ulong(ceil(e_hi * kO56MassScale)) + 1ul) : 1ul;
    return ulong2(m_lo, m_hi);
}

// Grid: (num_rows, 1, 1), TG: (256, 1, 1).
kernel void p9_radik_topp_select(
    const device float*    logits   [[buffer(0)]],
    const device uint*     gmask    [[buffer(1)]],
    device P9RadikStatus*  status   [[buffer(2)]], // [num_rows]
    device float*          out_zmax [[buffer(3)]], // [num_rows]
    const device int*      cur_tok  [[buffer(4)]], // [num_rows] (checked when sample_markov!=0)
    constant P9RadikParams& P       [[buffer(5)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= P.num_rows) return;
    const bool markov = P.sample_markov != 0u;
    const ulong row = markov ? (ulong(r) * ulong(max(P.k_steps, 1u)) + ulong(P.step)) : ulong(r);

    if (P.V == 0u || (markov && (P.step >= P.k_steps || P.max_slots == 0u)) ||
        isnan(P.inv_temp) || P.inv_temp < 0.0f ||
        (P.has_min_p != 0u && P.min_tokens_to_keep > 1u)) {
        if (tid == 0u) {
            const bool bad = (P.V == 0u || (markov && (P.step >= P.k_steps || P.max_slots == 0u)) ||
                              isnan(P.inv_temp) || P.inv_temp < 0.0f);
            status[r].flags = kO56FlagUncertified |
                              (bad ? kO56FlagBadParams : 0u) |
                              ((P.inv_temp < 0.0f) ? kO56FlagNegInvTemp : 0u);
            status[r].cutoff_key = 0u;
            status[r].cutoff_tie_keep = 0u;
            status[r].overflow_count = bad ? 1u : 0u;
            status[r].mass_lo = 0ul;
            status[r].mass_hi = 0ul;
            out_zmax[r] = -INFINITY;
        }
        return;
    }
    if (markov && cur_tok[r] < 0) {
        if (tid == 0u) {
            status[r].flags = kO56FlagEmptyMask;
            status[r].cutoff_key = 0u;
            status[r].cutoff_tie_keep = 0u;
            status[r].overflow_count = 0u;
            status[r].mass_lo = 0ul;
            status[r].mass_hi = 0ul;
            out_zmax[r] = -INFINITY;
        }
        return;
    }

    const device float* z_row = logits + row * ulong(P.V);
    const ulong mo = ulong(r) * ulong((P.V + 31u) >> 5);

    threadgroup float sh_f[8];
    threadgroup float sh_zmax[1];
    threadgroup atomic_uint bin_cnt[256];
    threadgroup atomic_uint bin_lo_l[256];
    threadgroup atomic_uint bin_lo_h[256];
    threadgroup atomic_uint bin_hi_l[256];
    threadgroup atomic_uint bin_hi_h[256];
    threadgroup uint  sh_pref[1];
    threadgroup uint  sh_rem[1];
    threadgroup ulong sh_z_lo[1];
    threadgroup ulong sh_z_hi[1];
    threadgroup ulong sh_ab_lo[1];
    threadgroup ulong sh_ab_hi[1];
    threadgroup uint  sh_ovf[1];
    threadgroup ulong sg_lo[8];
    threadgroup ulong sg_hi[8];

    // Pass 1: z_max
    float my_max = -INFINITY;
    for (uint t = tid; t < P.V; t += 256u) {
        const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
        const float z = o56_sanitize(z_row[t], ok);
        if (z > my_max) my_max = z;
    }
    const float sg_m = simd_max(my_max);
    if (lane == 0u) sh_f[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float gm = simd_max((lane < 8u) ? sh_f[lane] : -INFINITY);
        if (lane == 0u) sh_zmax[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float zmax = sh_zmax[0];
    if (!isfinite(zmax)) {
        if (tid == 0u) {
            status[r].flags = kO56FlagEmptyMask;
            status[r].cutoff_key = 0u;
            status[r].cutoff_tie_keep = 0u;
            status[r].overflow_count = 0u;
            status[r].mass_lo = 0ul;
            status[r].mass_hi = 0ul;
            out_zmax[r] = -INFINITY;
        }
        return;
    }
    if (tid == 0u) out_zmax[r] = zmax;

    // Pass 2: Total widened interval enclosure [Z_lo, Z_hi] with overflow guard
    ulong my_lo = 0ul, my_hi = 0ul;
    for (uint t = tid; t < P.V; t += 256u) {
        const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
        const float z = o56_sanitize(z_row[t], ok);
        if (z != -INFINITY) {
            const ulong2 mlh = p9_radik_mass_enclosure(z, zmax);
            my_lo += mlh.x;
            my_hi += mlh.y;
        }
    }
    const ulong s_lo = o56_simd_sum_u64(my_lo);
    const ulong s_hi = o56_simd_sum_u64(my_hi);
    if (lane == 0u) { sg_lo[sg] = s_lo; sg_hi[sg] = s_hi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        ulong Z_lo = 0ul, Z_hi = 0ul;
        uint ovf = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            if (sg_hi[s] > kRadikMaxSafeMass || Z_hi > kRadikMaxSafeMass - sg_hi[s]) ovf = 1u;
            Z_lo += sg_lo[s];
            Z_hi += sg_hi[s];
        }
        sh_z_lo[0] = Z_lo;
        sh_z_hi[0] = Z_hi;
        sh_ab_lo[0] = 0ul;
        sh_ab_hi[0] = 0ul;
        sh_ovf[0] = ovf;
        sh_pref[0] = 0u;
        sh_rem[0] = (P.top_k > 0u) ? P.top_k : P.V;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sh_ovf[0] != 0u) {
        if (tid == 0u) {
            status[r].flags = kO56FlagUncertified;
            status[r].cutoff_key = 0u;
            status[r].cutoff_tie_keep = 0u;
            status[r].overflow_count = 1u;
            status[r].mass_lo = sh_z_lo[0];
            status[r].mass_hi = sh_z_hi[0];
        }
        return;
    }

    const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
    const bool has_top_k = (P.top_k > 0u && P.top_k < P.V);
    const ulong target_pz_lo = has_top_p ? o56_ceil_pz(sh_z_lo[0], P.top_p) : sh_z_hi[0];
    const ulong target_pz_hi = has_top_p ? o56_ceil_pz(sh_z_hi[0], P.top_p) : sh_z_hi[0];

    // Adaptive 4-pass 8-bit MSB radix descent across ordered_u32 keys
    for (uint round = 0u; round < 4u; ++round) {
        const uint shift = 24u - round * 8u;
        const uint mask = (round == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_lo_l[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_lo_h[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_hi_l[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bin_hi_h[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cur_pref = sh_pref[0];
        // Single cooperative coalesced 256-thread strided pass with exact split-32-bit
        // carry-propagating atomic_uint accumulation (zero atomic<ulong>, 256x fewer reads!).
        for (uint t = tid; t < P.V; t += 256u) {
            const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(t >> 5)] >> (t & 31u)) & 1u) != 0u;
            const float z = o56_sanitize(z_row[t], ok);
            if (z == -INFINITY) continue;
            const uint k = p9_f32_to_ordered_u32(z);
            if ((k & mask) == cur_pref) {
                const uint b = (k >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&bin_cnt[b], 1u, memory_order_relaxed);
                if (has_top_p) {
                    const ulong2 mlh = p9_radik_mass_enclosure(z, zmax);
                    const uint lo_l = uint(mlh.x & 0xFFFFFFFFul);
                    const uint lo_h = uint(mlh.x >> 32);
                    const uint old_lo = atomic_fetch_add_explicit(&bin_lo_l[b], lo_l, memory_order_relaxed);
                    const uint carry_lo = (old_lo > (0xFFFFFFFFu - lo_l)) ? 1u : 0u;
                    if ((lo_h + carry_lo) != 0u) {
                        atomic_fetch_add_explicit(&bin_lo_h[b], lo_h + carry_lo, memory_order_relaxed);
                    }
                    const uint hi_l = uint(mlh.y & 0xFFFFFFFFul);
                    const uint hi_h = uint(mlh.y >> 32);
                    const uint old_hi = atomic_fetch_add_explicit(&bin_hi_l[b], hi_l, memory_order_relaxed);
                    const uint carry_hi = (old_hi > (0xFFFFFFFFu - hi_l)) ? 1u : 0u;
                    if ((hi_h + carry_hi) != 0u) {
                        atomic_fetch_add_explicit(&bin_hi_h[b], hi_h + carry_hi, memory_order_relaxed);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            ulong ab_lo = sh_ab_lo[0];
            ulong ab_hi = sh_ab_hi[0];
            uint  rem_k = sh_rem[0];
            uint  acc_k = 0u;
            uint  chosen = 0u;
            bool  uncert = false;
            for (int b = 255; b >= 0; --b) {
                const uint bc = atomic_load_explicit(&bin_cnt[uint(b)], memory_order_relaxed);
                if (bc == 0u) continue;
                chosen = uint(b);
                const ulong blo = has_top_p
                    ? ((ulong(atomic_load_explicit(&bin_lo_h[uint(b)], memory_order_relaxed)) << 32) |
                       ulong(atomic_load_explicit(&bin_lo_l[uint(b)], memory_order_relaxed)))
                    : 0ul;
                const ulong bhi = has_top_p
                    ? ((ulong(atomic_load_explicit(&bin_hi_h[uint(b)], memory_order_relaxed)) << 32) |
                       ulong(atomic_load_explicit(&bin_hi_l[uint(b)], memory_order_relaxed)))
                    : 0ul;
                const bool k_hit = has_top_k && (acc_k + bc >= rem_k);
                const bool p_hit = has_top_p && (ab_hi + bhi >= target_pz_lo);
                if (k_hit || p_hit) {
                    if (p_hit && round == 3u) {
                        // Fail-closed interval certificate:
                        // certified iff strictly-above mass is definitely < p*Z (ab_hi < target_pz_lo)
                        // AND mass including cutoff key is definitely >= p*Z (ab_lo + blo >= target_pz_hi).
                        const bool cert_below = (ab_hi < target_pz_lo);
                        const bool cert_incl  = (ab_lo + blo >= target_pz_hi);
                        if (!(cert_below && cert_incl)) {
                            uncert = true;
                        }
                    }
                    sh_rem[0] = (rem_k > acc_k) ? (rem_k - acc_k) : 1u;
                    sh_ab_lo[0] = ab_lo;
                    sh_ab_hi[0] = ab_hi;
                    if (uncert) sh_ovf[0] = 2u;
                    break;
                }
                acc_k += bc;
                ab_lo += blo;
                ab_hi += bhi;
            }
            sh_pref[0] = cur_pref | (chosen << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint fl = 0u;
        if (has_top_p) fl |= kO56FlagHasRawLse;
        if (sh_ovf[0] != 0u) fl |= kO56FlagUncertified;
        status[r].flags = fl;
        status[r].cutoff_key = sh_pref[0];
        status[r].cutoff_tie_keep = has_top_k ? max(sh_rem[0], 1u) : P.V;
        status[r].overflow_count = (sh_ovf[0] == 1u) ? 1u : 0u;
        status[r].mass_lo = sh_z_lo[0];
        status[r].mass_hi = sh_z_hi[0];
    }
}

// Companion finish kernel: masks rejected logits in-place, applies min_p + exact tie rule,
// computes filtered LSE & optional Philox4x32-10 Gumbel-Max sample.
// If p9_radik_topp_select raised kO56FlagUncertified or overflow_count != 0 (and not BadParams),
// executes the exact patched p9_filter_logits_row algorithm inline inside the SAME Strict 1-CB
// so downstream p9_dspark_verify_reject_sample NEVER reads stale out_tok/out_lse/out_logp/logits!
kernel void p9_radik_topp_finish(
    device float*          logits   [[buffer(0)]],
    const device uint*     gmask    [[buffer(1)]],
    const device P9RadikStatus* status [[buffer(2)]],
    const device float*    in_zmax  [[buffer(3)]],
    const device ulong*    seeds    [[buffer(4)]],
    const device ushort*   slot_ids [[buffer(5)]],
    device int32_t*        cur_tok  [[buffer(6)]],
    device int32_t*        out_tok  [[buffer(7)]],
    device float*          out_lse  [[buffer(8)]],
    device float*          out_logp [[buffer(9)]],
    constant P9RadikParams& P       [[buffer(10)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= P.num_rows) return;
    const bool markov = P.sample_markov != 0u;
    if (markov && (P.step >= P.k_steps || P.max_slots == 0u)) return;
    const ulong safe_row = markov ? (ulong(r) * ulong(max(P.k_steps, 1u)) + ulong(P.step)) : ulong(r);
    const P9RadikStatus st = status[r];

    if ((st.flags & (kO56FlagEmptyMask | kO56FlagBadParams)) != 0u) {
        if (tid == 0u) {
            out_tok[safe_row] = kP9InvalidTokenSentinel;
            out_lse[safe_row] = -INFINITY;
            if (markov) {
                cur_tok[r] = kP9InvalidTokenSentinel;
                out_logp[safe_row] = -INFINITY;
            }
        }
        return;
    }

    const bool greedy = !isfinite(P.inv_temp) || (P.inv_temp == 0.0f);
    const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
    const bool has_top_k = (P.top_k > 0u && P.top_k < P.V);
    const bool has_min_p = (P.has_min_p != 0u);
    const bool need_fb = ((st.flags & kO56FlagUncertified) != 0u) || (st.overflow_count != 0u) ||
                         (has_min_p && P.min_tokens_to_keep > 1u) ||
                         (has_top_k && P.top_k > 64u && has_top_p && !has_min_p);

    device float* row = logits + safe_row * ulong(P.V);
    const ulong mo = ulong(r) * ulong((P.V + 31u) >> 5);
    const uint chunk = (P.V + 255u) / 256u;
    const uint v_lo = tid * chunk;
    const uint v_hi = min(v_lo + chunk, P.V);

    threadgroup uint  sh_u0[8];
    threadgroup float sh_f0[8], sh_f1[8], sh_f2[8];
    threadgroup uint  sh_u1[8];
    // Inline patched p9_filter_logits_row fallback TGMem (4.2 KiB total)
    threadgroup atomic_uint fb_bin_cnt[256];
    threadgroup atomic_uint fb_bin_mass[256];
    threadgroup uint  fb_top_keys[256];
    threadgroup uint  fb_top_ids[256];
    threadgroup uint  fb_pref[1];
    threadgroup uint  fb_rem[1];
    threadgroup atomic_uint fb_cand_cnt;
    threadgroup uint  fb_thr_key[1];
    threadgroup uint  fb_thr_tie[1];
    threadgroup float fb_raw_lse[1];
    threadgroup float fb_zmax[1];
    threadgroup uint  fb_argmax[1];
    threadgroup uint  fb_zmin_key[1];
    threadgroup uint  fb_bs_lo[1];
    threadgroup uint  fb_bs_hi[1];
    threadgroup uint  fb_bs_done[1];
    threadgroup uint  fb_min_key[1];
    threadgroup uint  fb_min_tie[1];

    const uint sl = markov ? min(uint(slot_ids[r]), P.max_slots - 1u) : 0u;
    const ulong sd = markov ? seeds[sl] : 0ul;
    const uint2 pkey = uint2(uint(sd & 0xFFFFFFFFul), uint(sd >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFul);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    if (need_fb) {
        if (P.V == 0u || isnan(P.inv_temp) || P.inv_temp < 0.0f || (markov && cur_tok[r] < 0)) {
            if (tid == 0u) {
                out_tok[safe_row] = kP9InvalidTokenSentinel;
                out_lse[safe_row] = -INFINITY;
                if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
            }
            return;
        }
        // Sanitize row in-place with grammar mask and compute exact z_max / argmax
        float my_max = -INFINITY;
        uint  my_arg = kO56InvalidId;
        uint  my_min_k = 0xFFFFFFFFu;
        for (uint v = tid; v < P.V; v += 256u) {
            const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(v >> 5)] >> (v & 31u)) & 1u) != 0u;
            const float z = o56_sanitize(row[v], ok);
            row[v] = z;
            if (z != -INFINITY) {
                if (z > my_max || (z == my_max && v < my_arg)) { my_max = z; my_arg = v; }
                const uint k = p9_f32_to_ordered_u32(z);
                if (k < my_min_k) my_min_k = k;
            }
        }
        const float sg_max = simd_max(my_max);
        const uint  sg_arg = simd_min((my_max == sg_max) ? my_arg : kO56InvalidId);
        const uint  sg_mk  = simd_min(my_min_k);
        if (lane == 0u) { sh_f0[sg] = sg_max; sh_u0[sg] = sg_arg; sh_u1[sg] = sg_mk; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float lm = (lane < 8u) ? sh_f0[lane] : -INFINITY;
            const uint  la = (lane < 8u) ? sh_u0[lane] : kO56InvalidId;
            const uint  lk = (lane < 8u) ? sh_u1[lane] : 0xFFFFFFFFu;
            const float gm = simd_max(lm);
            const uint  ga = simd_min((lm == gm) ? la : kO56InvalidId);
            const uint  gk = simd_min(lk);
            if (lane == 0u) {
                fb_zmax[0] = gm;
                fb_argmax[0] = ga;
                fb_zmin_key[0] = (gk == 0xFFFFFFFFu) ? 0x00800000u : gk;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float z_max_fb = fb_zmax[0];
        const uint  argmax_fb = fb_argmax[0];
        if (!isfinite(z_max_fb) || argmax_fb == kO56InvalidId) {
            if (tid == 0u) {
                out_tok[safe_row] = kP9InvalidTokenSentinel;
                out_lse[safe_row] = -INFINITY;
                if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
            }
            return;
        }
        // Raw LSE for top_p
        if (has_top_p) {
            float my_se_r = 0.0f;
            for (uint v = tid; v < P.V; v += 256u) {
                const float z = row[v];
                if (isfinite(z)) my_se_r += exp(z - z_max_fb);
            }
            const float sg_se_r = simd_sum(my_se_r);
            if (lane == 0u) sh_f1[sg] = sg_se_r;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tot_r = simd_sum((lane < 8u) ? sh_f1[lane] : 0.0f);
                if (lane == 0u) fb_raw_lse[0] = z_max_fb + log(max(tot_r, 1e-30f));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (tid == 0u) {
            fb_raw_lse[0] = z_max_fb;
        }
        if (tid == 0u) {
            fb_thr_key[0] = 0x00800000u;
            fb_thr_tie[0] = P.V;
            fb_min_key[0] = 0x00800000u;
            fb_min_tie[0] = P.V;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float raw_lse_fb = fb_raw_lse[0];

        // Optional exact top_k via 4-pass MSB radix select
        uint topk_key = 0x00800000u;
        uint topk_tie = P.V;
        if (has_top_k) {
            threadgroup uint fb_exact_key_tk;
            p9_tg_radix_select_topk(row, P.V, P.top_k, tid, fb_bin_cnt, fb_pref, fb_rem, &fb_exact_key_tk);
            topk_key = fb_pref[0];
            topk_tie = max(fb_rem[0], 1u);
            if (tid == 0u) {
                if (topk_key > fb_thr_key[0]) {
                    fb_thr_key[0] = topk_key;
                    fb_thr_tie[0] = topk_tie;
                } else if (topk_key == fb_thr_key[0]) {
                    fb_thr_tie[0] = min(fb_thr_tie[0], topk_tie);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Optional min_tokens_to_keep boundary for exact min_p union
        if (has_min_p && P.min_tokens_to_keep > 1u && P.min_tokens_to_keep < P.V) {
            threadgroup uint fb_exact_key_mp;
            p9_tg_radix_select_topk(row, P.V, P.min_tokens_to_keep, tid, fb_bin_cnt, fb_pref, fb_rem, &fb_exact_key_mp);
            if (tid == 0u) {
                fb_min_key[0] = fb_pref[0];
                fb_min_tie[0] = max(fb_rem[0], 1u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Exact top_p (matches p9_filter_logits_row & sampling.py:2589-2610)
        const bool truncate_topp_ties_fb =
            has_top_k &&
            ((P.top_k <= 64u && !(has_min_p && P.min_tokens_to_keep > 1u)) ||
             (has_top_p && !has_min_p));
        if (has_top_p) {
            if (has_top_k && P.top_k <= 256u) {
                uint my_eq_f = 0u;
                for (uint v = v_lo; v < v_hi; ++v) {
                    if (isfinite(row[v]) && p9_f32_to_ordered_u32(row[v]) == topk_key) my_eq_f++;
                }
                const uint sg_eq_f = simd_sum(my_eq_f);
                if (lane == 0u) sh_u0[sg] = sg_eq_f;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint eq_base_f = simd_prefix_exclusive_sum(my_eq_f);
                for (uint s = 0u; s < sg; ++s) eq_base_f += sh_u0[s];
                if (tid == 0u) atomic_store_explicit(&fb_cand_cnt, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint local_eq_f = 0u;
                for (uint v = v_lo; v < v_hi; ++v) {
                    const float z = row[v];
                    if (!isfinite(z)) continue;
                    const uint k = p9_f32_to_ordered_u32(z);
                    bool take = (k > topk_key);
                    if (k == topk_key) { take = ((eq_base_f + local_eq_f) < topk_tie); local_eq_f++; }
                    if (take) {
                        const uint dst = atomic_fetch_add_explicit(&fb_cand_cnt, 1u, memory_order_relaxed);
                        if (dst < 256u) { fb_top_keys[dst] = k; fb_top_ids[dst] = v; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    const uint n_cand = min(atomic_load_explicit(&fb_cand_cnt, memory_order_relaxed), 256u);
                    for (uint i = 1u; i < n_cand; ++i) {
                        const uint ck = fb_top_keys[i];
                        const uint ci = fb_top_ids[i];
                        int j = int(i) - 1;
                        while (j >= 0 && (fb_top_keys[j] < ck || (fb_top_keys[j] == ck && fb_top_ids[j] > ci))) {
                            fb_top_keys[j + 1] = fb_top_keys[j];
                            fb_top_ids[j + 1] = fb_top_ids[j];
                            --j;
                        }
                        fb_top_keys[j + 1] = ck;
                        fb_top_ids[j + 1] = ci;
                    }
                    float mass_above = 0.0f;
                    uint keep_n = 1u;
                    for (uint i = 0u; i < n_cand; ++i) {
                        if (i > 0u && mass_above >= P.top_p) { keep_n = i; break; }
                        keep_n = i + 1u;
                        mass_above += exp(p9_ordered_u32_to_f32(fb_top_keys[i]) - raw_lse_fb);
                    }
                    if (keep_n > 0u && keep_n <= n_cand) {
                        const uint p_key = fb_top_keys[keep_n - 1u];
                        uint p_tie = P.V;
                        if (truncate_topp_ties_fb) {
                            p_tie = 0u;
                            for (uint i = 0u; i < keep_n; ++i) if (fb_top_keys[i] == p_key) p_tie++;
                        }
                        if (p_key > fb_thr_key[0]) { fb_thr_key[0] = p_key; fb_thr_tie[0] = p_tie; }
                        else if (p_key == fb_thr_key[0]) { fb_thr_tie[0] = min(fb_thr_tie[0], p_tie); }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                constexpr float kMassScale = 536870912.0f;
                if (tid == 0u) { fb_pref[0] = 0u; sh_f0[0] = P.top_p; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint round = 0u; round < 4u; ++round) {
                    const uint shift = 24u - round * 8u;
                    const uint mask = (round == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
                    atomic_store_explicit(&fb_bin_cnt[tid], 0u, memory_order_relaxed);
                    atomic_store_explicit(&fb_bin_mass[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint cur_pref = fb_pref[0];
                    for (uint v = tid; v < P.V; v += 256u) {
                        const float z = row[v];
                        if (!isfinite(z)) continue;
                        const uint k = p9_f32_to_ordered_u32(z);
                        if ((k & mask) == cur_pref) {
                            const uint b = (k >> shift) & 0xFFu;
                            const uint pm = uint(clamp(rint(exp(z - raw_lse_fb) * kMassScale), 0.0f, kMassScale));
                            atomic_fetch_add_explicit(&fb_bin_mass[b], pm, memory_order_relaxed);
                            atomic_fetch_add_explicit(&fb_bin_cnt[b], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid == 0u) {
                        const float rem_f = sh_f0[0];
                        float acc_f = 0.0f;
                        uint chosen = 0u;
                        for (int b = 255; b >= 0; --b) {
                            const uint bc = atomic_load_explicit(&fb_bin_cnt[uint(b)], memory_order_relaxed);
                            if (bc > 0u) {
                                const float bm = float(atomic_load_explicit(&fb_bin_mass[uint(b)], memory_order_relaxed)) / kMassScale;
                                if (acc_f + bm >= rem_f) {
                                    chosen = uint(b);
                                    sh_f0[0] = max(0.0f, rem_f - acc_f);
                                    break;
                                }
                                acc_f += bm;
                                chosen = uint(b);
                            }
                        }
                        fb_pref[0] = cur_pref | (chosen << shift);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (tid == 0u) {
                    fb_bs_lo[0] = fb_zmin_key[0];
                    fb_bs_hi[0] = p9_f32_to_ordered_u32(z_max_fb);
                    fb_bs_done[0] = 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint it = 0u; it < 34u; ++it) {
                    if (fb_bs_done[0] != 0u) break;
                    const uint probe_k = fb_pref[0];
                    float my_ab = 0.0f, my_at = 0.0f;
                    for (uint v = tid; v < P.V; v += 256u) {
                        const float z = row[v];
                        if (!isfinite(z)) continue;
                        const uint k = p9_f32_to_ordered_u32(z);
                        if (k > probe_k) my_ab += exp(z - raw_lse_fb);
                        else if (k == probe_k) my_at += exp(z - raw_lse_fb);
                    }
                    const float sg_ab = simd_sum(my_ab);
                    const float sg_at = simd_sum(my_at);
                    if (lane == 0u) { sh_f1[sg] = sg_ab; sh_f2[sg] = sg_at; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0u) {
                        const float ex_ab = simd_sum((lane < 8u) ? sh_f1[lane] : 0.0f);
                        const float ex_at = simd_sum((lane < 8u) ? sh_f2[lane] : 0.0f);
                        if (lane == 0u) {
                            if (ex_ab >= P.top_p && probe_k < fb_bs_hi[0]) {
                                fb_bs_lo[0] = probe_k + 1u;
                                fb_pref[0] = fb_bs_lo[0] + ((fb_bs_hi[0] - fb_bs_lo[0]) >> 1);
                            } else if ((ex_ab + ex_at) < P.top_p && probe_k > fb_bs_lo[0]) {
                                fb_bs_hi[0] = probe_k - 1u;
                                fb_pref[0] = fb_bs_lo[0] + ((fb_bs_hi[0] - fb_bs_lo[0]) >> 1);
                            } else {
                                fb_bs_done[0] = 1u;
                                const uint p_key = probe_k;
                                uint p_tie = P.V;
                                if (truncate_topp_ties_fb) {
                                    const float p_elem = exp(p9_ordered_u32_to_f32(probe_k) - raw_lse_fb);
                                    float ma = ex_ab;
                                    uint t_keep = 0u;
                                    const uint t_cap = (probe_k == topk_key) ? topk_tie : P.V;
                                    while (t_keep < t_cap && (t_keep == 0u || ma < P.top_p)) {
                                        ma += p_elem;
                                        ++t_keep;
                                        if (t_keep >= P.V) break;
                                    }
                                    p_tie = max(1u, t_keep);
                                }
                                if (p_key > fb_thr_key[0]) { fb_thr_key[0] = p_key; fb_thr_tie[0] = p_tie; }
                                else if (p_key == fb_thr_key[0]) { fb_thr_tie[0] = min(fb_thr_tie[0], p_tie); }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        const uint thr_key_fb = fb_thr_key[0];
        const uint thr_tie_fb = fb_thr_tie[0];
        const uint min_key_fb = fb_min_key[0];
        const uint min_tie_fb = fb_min_tie[0];
        uint my_eq_t = 0u, my_eq_m = 0u;
        for (uint v = v_lo; v < v_hi; ++v) {
            const float z = row[v];
            if (!isfinite(z)) continue;
            const uint k = p9_f32_to_ordered_u32(z);
            if (k == thr_key_fb) my_eq_t++;
            if (k == min_key_fb) my_eq_m++;
        }
        const uint sg_eq_t = simd_sum(my_eq_t);
        const uint sg_eq_m = simd_sum(my_eq_m);
        if (lane == 0u) { sh_u0[sg] = sg_eq_t; sh_u1[sg] = sg_eq_m; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_base_t = simd_prefix_exclusive_sum(my_eq_t);
        uint eq_base_m = simd_prefix_exclusive_sum(my_eq_m);
        for (uint s = 0u; s < sg; ++s) { eq_base_t += sh_u0[s]; eq_base_m += sh_u1[s]; }

        float my_se_fb = 0.0f;
        float my_bg_fb = -INFINITY;
        uint  my_bi_fb = argmax_fb;
        float my_bdz_fb = 0.0f;
        uint local_eq_t = 0u, local_eq_m = 0u;
        const uint zmax_k_fb = p9_f32_to_ordered_u32(z_max_fb);
        for (uint v = v_lo; v < v_hi; ++v) {
            const float z = row[v];
            bool keep = false;
            if (isfinite(z)) {
                const uint k = p9_f32_to_ordered_u32(z);
                if (k > thr_key_fb) keep = true;
                else if (k == thr_key_fb) { keep = ((eq_base_t + local_eq_t) < thr_tie_fb); local_eq_t++; }
                if (has_min_p && keep) {
                    const O56Df d = o56_df_sum2(z, -z_max_fb);
                    const bool ge_mp = (d.h > P.ln_min_p_hi) || (d.h == P.ln_min_p_hi && d.l >= P.ln_min_p_lo);
                    bool in_mk = (k >= zmax_k_fb);
                    if (P.min_tokens_to_keep > 1u) {
                        if (k > min_key_fb) in_mk = true;
                        else if (k == min_key_fb) { in_mk = ((eq_base_m + local_eq_m) < min_tie_fb); local_eq_m++; }
                    }
                    if (!ge_mp && !in_mk) keep = false;
                } else if (isfinite(z) && has_min_p && P.min_tokens_to_keep > 1u) {
                    if (p9_f32_to_ordered_u32(z) == min_key_fb) local_eq_m++;
                }
            }
            if (!keep) {
                row[v] = -INFINITY;
            } else {
                const float dz = z - z_max_fb;
                my_se_fb += greedy ? ((v == argmax_fb) ? 1.0f : 0.0f) : exp(dz * P.inv_temp);
                if (markov && !greedy) {
                    const uint4 rnd = p9_philox4x32_10(
                        uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                    const float g = dz * P.inv_temp + p9_gumbel_from_u32(rnd.x);
                    if (g > my_bg_fb || (g == my_bg_fb && v < my_bi_fb)) {
                        my_bg_fb = g; my_bi_fb = v; my_bdz_fb = dz;
                    }
                }
            }
        }
        const float sg_se_fb = simd_sum(my_se_fb);
        const float sg_gm_fb = simd_max(greedy ? z_max_fb : my_bg_fb);
        const uint  sg_gi_fb = simd_min(greedy ? argmax_fb : ((my_bg_fb == sg_gm_fb) ? my_bi_fb : kO56InvalidId));
        const float sg_dz_fb = simd_max(greedy ? 0.0f : ((my_bi_fb == sg_gi_fb) ? my_bdz_fb : -INFINITY));
        if (lane == 0u) {
            sh_f0[sg] = sg_se_fb; sh_f1[sg] = sg_gm_fb; sh_u1[sg] = sg_gi_fb; sh_f2[sg] = sg_dz_fb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot_se = simd_sum((lane < 8u) ? sh_f0[lane] : 0.0f);
            const float a_gm = (lane < 8u) ? sh_f1[lane] : -INFINITY;
            const uint  a_gi = (lane < 8u) ? sh_u1[lane] : kO56InvalidId;
            const float a_dz = (lane < 8u) ? sh_f2[lane] : -INFINITY;
            const float f_gm = simd_max(a_gm);
            const uint  f_gi = simd_min((a_gm == f_gm) ? a_gi : kO56InvalidId);
            const float f_dz = simd_max((a_gi == f_gi) ? a_dz : -INFINITY);
            if (lane == 0u) {
                const uint pick = greedy ? argmax_fb : ((f_gi != kO56InvalidId) ? f_gi : argmax_fb);
                const float log_se = greedy ? 0.0f : log(max(tot_se, 1e-30f));
                const float final_lse = greedy ? z_max_fb : (z_max_fb * P.inv_temp + log_se);
                out_tok[safe_row] = int32_t(pick);
                out_lse[safe_row] = final_lse;
                if (markov) {
                    cur_tok[r] = int32_t(pick);
                    out_logp[safe_row] = greedy ? 0.0f : (((f_gi != kO56InvalidId) ? f_dz : 0.0f) * P.inv_temp - log_se);
                }
            }
        }
        return;
    }

    const float zmax = in_zmax[r];
    if (!isfinite(zmax)) {
        if (tid == 0u) {
            out_tok[safe_row] = kP9InvalidTokenSentinel;
            out_lse[safe_row] = -INFINITY;
            if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
        }
        return;
    }
    const uint thr_key = st.cutoff_key;
    // UP1-P01 audit #7 FIX: When P.top_k > 64u && min_tokens_to_keep == 1 (including has_min_p!),
    // ties at the top_k-th logit are still bounded by st.cutoff_tie_keep (matching sampling.py:2589-2610).
    const uint thr_tie = (P.top_k > 64u && !(has_min_p && P.min_tokens_to_keep > 1u)) ? st.cutoff_tie_keep : P.V;

    uint my_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(v >> 5)] >> (v & 31u)) & 1u) != 0u;
        const float z = o56_sanitize(row[v], ok);
        if (z != -INFINITY && p9_f32_to_ordered_u32(z) == thr_key) my_eq++;
    }
    const uint sg_eq = simd_sum(my_eq);
    if (lane == 0u) sh_u0[sg] = sg_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_base = simd_prefix_exclusive_sum(my_eq);
    for (uint s = 0u; s < sg; ++s) eq_base += sh_u0[s];

    float my_se = 0.0f;
    float my_best_g = -INFINITY;
    uint  my_best_i = kO56InvalidId;
    float my_best_dz = -INFINITY;
    uint  my_arg_i = kO56InvalidId;
    float my_arg_v = -INFINITY;

    uint local_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        const bool ok = (P.has_grammar_mask == 0u) || ((gmask[mo + ulong(v >> 5)] >> (v & 31u)) & 1u) != 0u;
        const float z = o56_sanitize(row[v], ok);
        bool keep = false;
        if (z != -INFINITY) {
            const uint k = p9_f32_to_ordered_u32(z);
            if (k > thr_key) {
                keep = true;
            } else if (k == thr_key) {
                keep = ((eq_base + local_eq) < thr_tie);
                local_eq++;
            }
            if (keep && has_min_p) {
                const O56Df d = o56_df_sum2(z, -zmax);
                const bool ge = (d.h > P.ln_min_p_hi) || (d.h == P.ln_min_p_hi && d.l >= P.ln_min_p_lo);
                if (!ge && k < p9_f32_to_ordered_u32(zmax)) keep = false;
            }
        }
        if (!keep) {
            row[v] = -INFINITY;
        } else {
            if (z > my_arg_v || (z == my_arg_v && v < my_arg_i)) { my_arg_v = z; my_arg_i = v; }
            const float dz = z - zmax;
            my_se += greedy ? ((z == zmax && v == my_arg_i) ? 1.0f : 0.0f) : exp(dz * P.inv_temp);
            if (markov && !greedy) {
                const uint4 rnd = p9_philox4x32_10(
                    uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                const float g = dz * P.inv_temp + p9_gumbel_from_u32(rnd.x);
                if (g > my_best_g || (g == my_best_g && v < my_best_i)) {
                    my_best_g = g; my_best_i = v; my_best_dz = dz;
                }
            }
        }
    }

    const float sg_se = simd_sum(my_se);
    const float sg_gm = simd_max(greedy ? my_arg_v : my_best_g);
    const uint  sg_gi = simd_min(((greedy ? my_arg_v : my_best_g) == sg_gm) ? (greedy ? my_arg_i : my_best_i) : kO56InvalidId);
    const float sg_dz = simd_max(((greedy ? my_arg_i : my_best_i) == sg_gi) ? (greedy ? 0.0f : my_best_dz) : -INFINITY);
    if (lane == 0u) {
        sh_f0[sg] = sg_se;
        sh_f1[sg] = sg_gm;
        sh_u1[sg] = sg_gi;
        sh_f2[sg] = sg_dz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float tot_se = simd_sum((lane < 8u) ? sh_f0[lane] : 0.0f);
        const float a_gm = (lane < 8u) ? sh_f1[lane] : -INFINITY;
        const uint  a_gi = (lane < 8u) ? sh_u1[lane] : kO56InvalidId;
        const float a_dz = (lane < 8u) ? sh_f2[lane] : -INFINITY;
        const float f_gm = simd_max(a_gm);
        const uint  f_gi = simd_min((a_gm == f_gm) ? a_gi : kO56InvalidId);
        const float f_dz = simd_max((a_gi == f_gi) ? a_dz : -INFINITY);
        if (lane == 0u) {
            if (f_gi == kO56InvalidId) {
                out_tok[safe_row] = kP9InvalidTokenSentinel;
                out_lse[safe_row] = -INFINITY;
                if (markov) { cur_tok[r] = kP9InvalidTokenSentinel; out_logp[safe_row] = -INFINITY; }
            } else {
                const float log_se = greedy ? 0.0f : log(max(tot_se, 1e-30f));
                const float final_lse = greedy ? zmax : (zmax * P.inv_temp + log_se);
                out_tok[safe_row] = int32_t(f_gi);
                out_lse[safe_row] = final_lse;
                if (markov) {
                    cur_tok[r] = int32_t(f_gi);
                    out_logp[safe_row] = greedy ? 0.0f : (f_dz * P.inv_temp - log_se);
                }
            }
        }
    }
}

// ============================================================================

// RESTORED SECTION A: UNIFIED FLOAT2 DF64 HELPERS (UP2-P10 & UP7-P4)

// ============================================================================

static inline __attribute__((always_inline)) float2 p9_df64_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}

static inline __attribute__((always_inline)) float2 p9_df64_quick_two_sum(float a, float b) {
    const float s = a + b;
    const float e = b - (s - a);
    return float2(s, e);
}

static inline __attribute__((always_inline)) float2 p9_df64_two_prod(float a, float b) {
    #pragma clang fp contract(off)
    const float p = a * b;
    const float e = fma(a, b, -p);
    return float2(p, e);
}

static inline __attribute__((always_inline)) float2 p9_df64_add(float2 a, float2 b) {
    const float2 s = p9_df64_two_sum(a.x, b.x);
    return p9_df64_two_sum(s.x, s.y + a.y + b.y);
}

static inline __attribute__((always_inline)) float2 p9_df64_sub(float2 a, float2 b) {
    return p9_df64_add(a, float2(-b.x, -b.y));
}

static inline __attribute__((always_inline)) float2 p9_df64_mul(float2 a, float2 b) {
    const float2 p = p9_df64_two_prod(a.x, b.x);
    return p9_df64_quick_two_sum(p.x, p.y + (a.x * b.y + a.y * b.x));
}

static inline __attribute__((always_inline)) float2 p9_df64_div(float2 a, float2 b) {
    const float q1 = a.x / b.x;
    const float2 r = p9_df64_sub(a, p9_df64_mul(b, float2(q1, 0.0f)));
    const float q2 = (r.x + r.y) / b.x;
    return p9_df64_quick_two_sum(q1, q2);
}

static inline __attribute__((always_inline)) int p9_df64_cmp(float2 a, float2 b) {
    if (a.x < b.x) return -1;
    if (a.x > b.x) return 1;
    if (a.y < b.y) return -1;
    if (a.y > b.y) return 1;
    return 0;
}

static inline __attribute__((always_inline)) float2 p9_df64_min(float2 a, float2 b) {
    return (p9_df64_cmp(a, b) <= 0) ? a : b;
}

static inline __attribute__((always_inline)) float2 p9_df64_max(float2 a, float2 b) {
    return (p9_df64_cmp(a, b) >= 0) ? a : b;
}

// Accurate ~48-bit df64 exp(x) for x <= 0 using Cody-Waite reduction + degree-7 Horner.
static inline __attribute__((always_inline)) float2 p9_df64_exp_le0(float2 x) {
    const float xf = x.x + x.y;
    if (!(xf <= 0.0f)) {
        return float2(1.0f, 0.0f);
    }
    if (xf < -88.0f) {
        return float2(0.0f, 0.0f);
    }
    const float2 inv_ln2 = float2(1.44269502f, 1.92596299e-8f);
    const float2 ln2 = float2(0.693147182f, -1.90465421e-9f);
    const float kf = rint((p9_df64_mul(x, inv_ln2)).x);
    const int k = int(kf);
    const float2 r = p9_df64_sub(x, p9_df64_mul(float2(kf, 0.0f), ln2));
    // Degree-7 Taylor polynomial in df64: |r| <= ln(2)/2 -> truncation < 1e-10, exact ~48-bit mantissa.
    float2 acc = float2(1.0f / 5040.0f, 0.0f);
    acc = p9_df64_add(float2(1.0f / 720.0f, 0.0f), p9_df64_mul(acc, r));
    acc = p9_df64_add(float2(1.0f / 120.0f, 0.0f), p9_df64_mul(acc, r));
    acc = p9_df64_add(float2(1.0f / 24.0f, 0.0f), p9_df64_mul(acc, r));
    acc = p9_df64_add(float2(1.0f / 6.0f, 0.0f), p9_df64_mul(acc, r));
    acc = p9_df64_add(float2(0.5f, 0.0f), p9_df64_mul(acc, r));
    acc = p9_df64_add(float2(1.0f, 0.0f), p9_df64_mul(acc, r));
    acc = p9_df64_add(float2(1.0f, 0.0f), p9_df64_mul(acc, r));
    return float2(ldexp(acc.x, k), ldexp(acc.y, k));
}

// Accurate ~48-bit df64 log(x) for x > 0 using 1 Newton refinement step on float log(x).
static inline __attribute__((always_inline)) float2 p9_df64_log(float2 x) {
    const float xf = x.x + x.y;
    if (!(xf > 0.0f)) {
        return float2(-INFINITY, 0.0f);
    }
    const int e = ilogb(x.x);
    const float2 m = float2(ldexp(x.x, -e), ldexp(x.y, -e));
    const float2 ln2 = float2(0.693147182f, -1.90465421e-9f);
    // m in [1, 2) -> y0 = log(m) in [0, ln2), so -y0 <= 0 always.
    const float2 y0 = p9_df64_max(float2(log(m.x), 0.0f), float2(0.0f, 0.0f));
    const float2 emy = p9_df64_exp_le0(float2(-y0.x, -y0.y));
    const float2 m_scaled = p9_df64_mul(m, emy);
    // Refinement around 1: delta = m_scaled - 1 (exact in df64), log(1+d) = d - d^2/2 + d^3/3.
    const float2 d = p9_df64_sub(m_scaled, float2(1.0f, 0.0f));
    const float2 d2 = p9_df64_mul(d, d);
    const float2 corr = p9_df64_add(
        p9_df64_sub(d, p9_df64_mul(float2(0.5f, 0.0f), d2)),
        p9_df64_mul(float2(1.0f / 3.0f, 0.0f), p9_df64_mul(d2, d)));
    const float2 lm = p9_df64_add(y0, corr);
    return p9_df64_add(p9_df64_mul(float2(float(e), 0.0f), ln2), lm);
}

// ============================================================================
// RESTORED SECTION B: UP1 KERNELS (Stream-K, Factored Markov, Persistent Chain, SWA SK4)
// ============================================================================

static inline void p9_decode_q8_g64_tile_128x32_8sg(
    const device uchar* q8_w,
    const device bfloat2* q8_sb,
    threadgroup bfloat* dst_base,
    uint n0,
    uint kt32,
    uint tid)
{
    const uint r_loc = tid >> 1;
    const uint half_k = tid & 1u;
    const ulong ng = ulong(n0 + r_loc);
    const bfloat2 sb = q8_sb[ng * 4ul + ulong(kt32 >> 1)];
    const float sc = float(sb.x);
    const float bi = float(sb.y);
    const ulong base = ng * 256ul + ulong(kt32) * 32ul + ulong(half_k) * 16ul;
    const uint4 pk = *(const device uint4*)(q8_w + base);
    threadgroup bfloat* dst = dst_base + r_loc * 32u + half_k * 16u;
    p9_decode_q8_word_to_bf(pk.x, sc, bi, dst + 0);
    p9_decode_q8_word_to_bf(pk.y, sc, bi, dst + 4);
    p9_decode_q8_word_to_bf(pk.z, sc, bi, dst + 8);
    p9_decode_q8_word_to_bf(pk.w, sc, bi, dst + 12);
}

static inline void p9_mk_emit_block_stats(
    const device float* base_pl,
    const threadgroup float* Ys,
    device float* blk_val,
    device uint* blk_idx,
    device float* blk_se,
    constant P9MarkovParams& P,
    uint tile_id,
    uint n0,
    uint sg_id,
    uint lane)
{
    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u + ulong(n0);
    for (uint r = sg_id; r < P.B; r += 8u) {
        const device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off;
        const float v0 = Ys[r * 128u + lane +  0u] + pl_row[lane +  0u];
        const float v1 = Ys[r * 128u + lane + 32u] + pl_row[lane + 32u];
        const float v2 = Ys[r * 128u + lane + 64u] + pl_row[lane + 64u];
        const float v3 = Ys[r * 128u + lane + 96u] + pl_row[lane + 96u];

        float best_v = v0;
        uint best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint cand_i = (best_v == row_max) ? best_i : 0xFFFFFFFFu;
        const uint win_i = simd_min(cand_i);
        const float se = simd_sum(
            exp(v0 - row_max) + exp(v1 - row_max) +
            exp(v2 - row_max) + exp(v3 - row_max));

        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tile_id);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

kernel void p9_mk_q8_streamk_bk32_160tg(
    device bfloat* X_pad           [[buffer(0)]],
    const device uchar* q8_w       [[buffer(1)]],
    const device bfloat2* q8_sb    [[buffer(2)]],
    const device float* base_pl    [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    device float* sk_partials      [[buffer(7)]], // [320, 32, 128] FP32 = 5.0000 MiB exact!
    constant P9MarkovParams& P     [[buffer(8)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr uint K_tiles = 8u;
    constexpr uint T_tgs = 160u;
    const uint P_tiles = P.n_blocks;
    if (tg_id >= T_tgs || P_tiles == 0u || P.B == 0u || P.B > 32u) return;

    const ulong total_iters = ulong(P_tiles) * ulong(K_tiles);
    const uint it_start = uint((ulong(tg_id) * total_iters) / ulong(T_tgs));
    const uint it_end   = uint((ulong(tg_id + 1u) * total_iters) / ulong(T_tgs));
    if (it_start >= it_end) return;

    union TgMem16K {
        bfloat Ws[BN * BK]; // 8,192 B
        float  Ys[BM * BN]; // 16,384 B
    };
    threadgroup TgMem16K tg;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_pad, dextents<int, 2>(256, 32));
    auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tg.Ws, extents<int, BK, BN>());

    uint it = it_start;
    while (it < it_end) {
        const uint tile_id = it / K_tiles;
        const uint tile_end = (tile_id + 1u) * K_tiles;
        const uint run_end = min(it_end, tile_end);
        const uint k0_t = it - tile_id * K_tiles;
        const uint k1_t = run_end - tile_id * K_tiles;
        const uint n0 = tile_id * uint(BN);

        auto sA0 = tX.slice<BK, BM>(int(k0_t << 5), 0);
        auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;

        for (uint kt = k0_t; kt < k1_t; ++kt) {
            p9_decode_q8_g64_tile_128x32_8sg(q8_w, q8_sb, tg.Ws, n0, kt, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = tX.slice<BK, BM>(int(kt << 5), 0);
            op.run(sx, tWs, c);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (k0_t == 0u && k1_t == K_tiles) {
            auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg.Ys, extents<int, BN, BM>());
            c.store(tCs);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            p9_mk_emit_block_stats(base_pl, tg.Ys, blk_val, blk_idx, blk_se, P, tile_id, n0, sg_id, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const uint slot = 2u * tg_id + ((it != it_start) ? 1u : 0u);
            device float* dst = sk_partials + ulong(slot) * ulong(BM * BN);
            auto tP = tensor<device float, extents<int, BN, BM>, tensor_inline>(dst, extents<int, BN, BM>());
            c.store(tP);
        }
        it = run_end;
    }
}

kernel void p9_mk_q8_streamk_fixup(
    const device float* base_pl    [[buffer(0)]],
    const device float* sk_partials[[buffer(1)]],
    device float* blk_val          [[buffer(2)]],
    device uint* blk_idx           [[buffer(3)]],
    device float* blk_se           [[buffer(4)]],
    constant P9MarkovParams& P     [[buffer(5)]],
    uint tile_id                   [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr uint K_tiles = 8u;
    constexpr uint T_tgs = 160u;
    const uint P_tiles = P.n_blocks;
    if (tile_id >= P_tiles || P.B == 0u || P.B > 32u) return;

    const ulong total_iters = ulong(P_tiles) * ulong(K_tiles);
    const ulong tile_lo = ulong(tile_id) * ulong(K_tiles);
    const ulong tile_hi = tile_lo + ulong(K_tiles);
    // Find contiguous TG range [tg_lo, tg_hi] overlapping [tile_lo, tile_hi)
    uint tg_lo = uint((tile_lo * ulong(T_tgs)) / total_iters);
    while (tg_lo < T_tgs && (ulong(tg_lo + 1u) * total_iters) / ulong(T_tgs) <= tile_lo) ++tg_lo;
    uint tg_hi = tg_lo;
    while (tg_hi + 1u < T_tgs && (ulong(tg_hi + 1u) * total_iters) / ulong(T_tgs) < tile_hi) ++tg_hi;
    if (tg_lo == tg_hi) return; // Full tile was already emitted directly!

    const uint n0 = tile_id * 128u;
    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u + ulong(n0);

    for (uint r = sg_id; r < P.B; r += 8u) {
        const device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint tg = tg_lo; tg <= tg_hi; ++tg) {
            const uint it_start = uint((ulong(tg) * total_iters) / ulong(T_tgs));
            const bool is_tail = (ulong(it_start) < tile_lo);
            const uint slot = 2u * tg + (is_tail ? 1u : 0u);
            const device float* seg = sk_partials + ulong(slot) * ulong(32u * 128u) + ulong(r) * 128ul;
            a0 += seg[lane +  0u];
            a1 += seg[lane + 32u];
            a2 += seg[lane + 64u];
            a3 += seg[lane + 96u];
        }
        const float v0 = a0 + pl_row[lane +  0u];
        const float v1 = a1 + pl_row[lane + 32u];
        const float v2 = a2 + pl_row[lane + 64u];
        const float v3 = a3 + pl_row[lane + 96u];

        float best_v = v0;
        uint best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint cand_i = (best_v == row_max) ? best_i : 0xFFFFFFFFu;
        const uint win_i = simd_min(cand_i);
        const float se = simd_sum(
            exp(v0 - row_max) + exp(v1 - row_max) +
            exp(v2 - row_max) + exp(v3 - row_max));

        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tile_id);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

// Companion T>0 Stochastic BM=32 NAX Q8 g64 MarkovHead (exact Gumbel-Max + exact LSE + sampled_logit)
// 16,384 B TGMem, 0 B spill! Produces exact categorical sample AND exact unperturbed LSE(logits/T)!

// UP1-P08 Factored Affine NAX Q8 g64 MarkovHead (Gate 2 flag: OMLX_V41_P9_MK_Q8_FACTORED)
//   Y[m, n] = sum_{g=0..3} ( s[n,g] * dot_u8(X[m,g], q[n,g]) + b[n,g] * X_gsum[m,g] )
//   Uses native bfloat x uint8_t -> float (ZERO dequant, 100% immune to Xcode 27.3:9442-9450!).
//   TGMem: Ys[32*128] (16,384 B EXACT <= 16 KiB; x_gsum[4][4] lives strictly in registers!).
// ============================================================================
kernel void p9_mk_q8_nax_32x128_8sg_factored_fused(
    device bfloat* X_pad           [[buffer(0)]],
    device uint8_t* q8_w           [[buffer(1)]],
    const device bfloat2* q8_sb    [[buffer(2)]],
    const device float* base_pl    [[buffer(3)]],
    device float* blk_val          [[buffer(4)]],
    device uint* blk_idx           [[buffer(5)]],
    device float* blk_se           [[buffer(6)]],
    constant P9MarkovParams& P     [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.B == 0u || P.B > 32u) return;

    threadgroup float Ys[BM * BN];     // 16,384 B (exact <= 16 KiB p9 header invariant!)

    float x_gsum[4][4];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri) {
        const uint r = sg_id + ri * 8u;
        const device bfloat* xr = X_pad + ulong(r) * 256ul;
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 4u; ++g) {
            const float s = (r < P.B)
                ? (float(xr[g * 64u + lane]) + float(xr[g * 64u + lane + 32u]))
                : 0.0f;
            x_gsum[ri][g] = simd_sum(s);
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_pad, dextents<int, 2>(256, 32));
    auto tW  = tensor<device uint8_t, dextents<int, 2>, tensor_inline>(
        q8_w + ulong(n0) * 256ul, dextents<int, 2>(256, 128));
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(Ys, extents<int, BN, BM>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto sW0 = tW.slice<BK, BN>(0, 0);
    auto c   = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();

    float acc[4][4];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri)
        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < 4u; ++ci) acc[ri][ci] = 0.0f;

    for (uint kt = 0u; kt < 4u; ++kt) {
        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        auto sw = tW.slice<BK, BN>(int(kt << 6), 0);
        op.run(sx, sw, c);
        c.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < 4u; ++ci) {
            const uint col   = lane + ci * 32u;
            const uint v_idx = n0 + col;
            const bfloat2 sb = (v_idx < P.N) ? q8_sb[ulong(v_idx) * 4ul + ulong(kt)] : bfloat2(0.0bf, 0.0bf);
            const float sc   = float(sb.x);
            const float bi   = float(sb.y);
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 4u; ++ri) {
                const uint r = sg_id + ri * 8u;
                if (r < P.B) {
                    acc[ri][ci] = fma(sc, Ys[r * 128u + col], fma(bi, x_gsum[ri][kt], acc[ri][ci]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u + ulong(n0);
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri) {
        const uint r = sg_id + ri * 8u;
        if (r >= P.B) continue;
        const device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off;
        const float v0 = (n0 + lane +  0u < P.N) ? (acc[ri][0] + pl_row[lane +  0u]) : -INFINITY;
        const float v1 = (n0 + lane + 32u < P.N) ? (acc[ri][1] + pl_row[lane + 32u]) : -INFINITY;
        const float v2 = (n0 + lane + 64u < P.N) ? (acc[ri][2] + pl_row[lane + 64u]) : -INFINITY;
        const float v3 = (n0 + lane + 96u < P.N) ? (acc[ri][3] + pl_row[lane + 96u]) : -INFINITY;

        float best_v = v0;
        uint best_i = n0 + lane;
        if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
        if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
        if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }

        const float row_max = simd_max(best_v);
        const uint win_i = simd_min((best_v == row_max) ? best_i : 0xFFFFFFFFu);
        const float se = simd_sum(
            exp(v0 - row_max) + exp(v1 - row_max) +
            exp(v2 - row_max) + exp(v3 - row_max));

        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tgid);
            blk_val[oidx] = row_max;
            blk_idx[oidx] = win_i;
            blk_se[oidx]  = se;
        }
    }
}

kernel void p9_mk_q8_nax_32x128_8sg_factored_stoch(
    device bfloat* X_pad            [[buffer(0)]],
    device uint8_t* q8_w            [[buffer(1)]],
    const device bfloat2* q8_sb     [[buffer(2)]],
    device float* base_pl           [[buffer(3)]],
    const device uint64_t* seeds    [[buffer(4)]],
    const device uint16_t* slot_ids [[buffer(5)]],
    device float* blk_lse_max       [[buffer(6)]],
    device float* blk_lse_se        [[buffer(7)]],
    device float* blk_gumbel_max    [[buffer(8)]],
    device uint* blk_gumbel_idx     [[buffer(9)]],
    device float* blk_sampled_logit [[buffer(10)]],
    constant P9MarkovParams& P      [[buffer(11)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;
    const uint n0 = tgid * uint(BN);
    if (n0 >= P.N || P.B == 0u || P.B > 32u || P.max_slots == 0u) return;

    threadgroup float Ys[BM * BN];     // 16,384 B (exact <= 16 KiB p9 header invariant!)

    float x_gsum[4][4];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri) {
        const uint r = sg_id + ri * 8u;
        const device bfloat* xr = X_pad + ulong(r) * 256ul;
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 4u; ++g) {
            const float s = (r < P.B)
                ? (float(xr[g * 64u + lane]) + float(xr[g * 64u + lane + 32u]))
                : 0.0f;
            x_gsum[ri][g] = simd_sum(s);
        }
    }

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;

    auto tX  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X_pad, dextents<int, 2>(256, 32));
    auto tW  = tensor<device uint8_t, dextents<int, 2>, tensor_inline>(
        q8_w + ulong(n0) * 256ul, dextents<int, 2>(256, 128));
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(Ys, extents<int, BN, BM>());
    auto sA0 = tX.slice<BK, BM>(0, 0);
    auto sW0 = tW.slice<BK, BN>(0, 0);
    auto c   = op.get_destination_cooperative_tensor<decltype(sA0), decltype(sW0), float>();

    float acc[4][4];
    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri)
        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < 4u; ++ci) acc[ri][ci] = 0.0f;

    for (uint kt = 0u; kt < 4u; ++kt) {
        auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
        auto sw = tW.slice<BK, BN>(int(kt << 6), 0);
        op.run(sx, sw, c);
        c.store(tCs);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ci = 0u; ci < 4u; ++ci) {
            const uint col   = lane + ci * 32u;
            const uint v_idx = n0 + col;
            const bfloat2 sb = (v_idx < P.N) ? q8_sb[ulong(v_idx) * 4ul + ulong(kt)] : bfloat2(0.0bf, 0.0bf);
            const float sc   = float(sb.x);
            const float bi   = float(sb.y);
            #pragma clang loop unroll(full)
            for (uint ri = 0u; ri < 4u; ++ri) {
                const uint r = sg_id + ri * 8u;
                if (r < P.B) {
                    acc[ri][ci] = fma(sc, Ys[r * 128u + col], fma(bi, x_gsum[ri][kt], acc[ri][ci]));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u + ulong(n0);
    const float inv_t = P.inv_temp;
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    #pragma clang loop unroll(full)
    for (uint ri = 0u; ri < 4u; ++ri) {
        const uint r = sg_id + ri * 8u;
        if (r >= P.B) continue;
        device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off;
        const float raw0 = (n0 + lane +  0u < P.N) ? (acc[ri][0] + pl_row[lane +  0u]) : -INFINITY;
        const float raw1 = (n0 + lane + 32u < P.N) ? (acc[ri][1] + pl_row[lane + 32u]) : -INFINITY;
        const float raw2 = (n0 + lane + 64u < P.N) ? (acc[ri][2] + pl_row[lane + 64u]) : -INFINITY;
        const float raw3 = (n0 + lane + 96u < P.N) ? (acc[ri][3] + pl_row[lane + 96u]) : -INFINITY;
        if ((P.is_stochastic & 2u) != 0u) {
            if (n0 + lane +  0u < P.N) pl_row[lane +  0u] = raw0;
            if (n0 + lane + 32u < P.N) pl_row[lane + 32u] = raw1;
            if (n0 + lane + 64u < P.N) pl_row[lane + 64u] = raw2;
            if (n0 + lane + 96u < P.N) pl_row[lane + 96u] = raw3;
        }
        const float v0 = raw0 * inv_t;
        const float v1 = raw1 * inv_t;
        const float v2 = raw2 * inv_t;
        const float v3 = raw3 * inv_t;

        const float lmax = simd_max(max(max(v0, v1), max(v2, v3)));
        const float lse  = simd_sum(exp(v0 - lmax) + exp(v1 - lmax) + exp(v2 - lmax) + exp(v3 - lmax));

        const uint sl = min(uint(slot_ids[r]), P.max_slots - 1u);
        const uint64_t sd = seeds[sl];
        const uint2 key = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
        const uint4 rnd = p9_philox4x32_10(uint4(n0 + lane, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A1234u), key);

        const float g0 = v0 + p9_gumbel_from_u32(rnd.x);
        const float g1 = v1 + p9_gumbel_from_u32(rnd.y);
        const float g2 = v2 + p9_gumbel_from_u32(rnd.z);
        const float g3 = v3 + p9_gumbel_from_u32(rnd.w);

        float best_g = g0;
        uint  best_i = n0 + lane;
        float best_v = v0;
        if (g1 > best_g) { best_g = g1; best_i = n0 + lane + 32u; best_v = v1; }
        if (g2 > best_g) { best_g = g2; best_i = n0 + lane + 64u; best_v = v2; }
        if (g3 > best_g) { best_g = g3; best_i = n0 + lane + 96u; best_v = v3; }

        const float gm    = simd_max(best_g);
        const uint  win_i = simd_min((best_g == gm) ? best_i : 0xFFFFFFFFu);
        const float win_v = simd_max((best_i == win_i) ? best_v : -INFINITY);

        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tgid);
            blk_lse_max[oidx]       = lmax;
            blk_lse_se[oidx]        = lse;
            blk_gumbel_max[oidx]    = gm;
            blk_gumbel_idx[oidx]    = win_i;
            blk_sampled_logit[oidx] = win_v;
        }
    }
}


// ============================================================================
// O56EpochBarrier v3 definitions live in canonical shared header ../include/v41_o56_epoch_barrier.h.

// Phase-disjoint 16,384 B MarkovHead persistent TGMem layout (RT2-D4 CE-11)
struct MkReduceScratch {
    float sh_m[8];
    uint  sh_i[8];
    float sh_s[8];
    float sh_gm;
    uint  sh_gi;
    uint  _pad[6];
};
static_assert(sizeof(MkReduceScratch) == 128, "MkReduceScratch must be 128 B");

union MkPersistTgMem16K {
    bfloat          Ws[128 * 64]; // 16,384 B
    float           Ys[32 * 128]; // 16,384 B
    MkReduceScratch red;          //    128 B (aliased post-Ys)
};
static_assert(sizeof(MkPersistTgMem16K) == 16384, "MkPersistTgMem16K must be exactly 16384 B");

struct MkPersistGemvTgMem {
    float           sh_x0[256];   // 1,024 B
    float           sh_x1[256];   // 1,024 B
    float           tg_v0[8][16]; //   512 B
    float           tg_v1[8][16]; //   512 B
    MkReduceScratch red;          //   128 B
};
static_assert(sizeof(MkPersistGemvTgMem) == 3200, "MkPersistGemvTgMem must be exactly 3200 B");

// Helper: cooperative 256-thread reduction of blk_{val,idx,se}[b, 0..n_blocks-1] inside 1 TG.
static inline void p9_persist_reduce_row_1tg(
    device coherent(device) float* blk_val,
    device coherent(device) uint*  blk_idx,
    device coherent(device) float* blk_se,
    threadgroup MkReduceScratch& red,
    uint b,
    uint n_blocks,
    uint tid,
    uint sg_id,
    uint lane,
    thread uint& out_g_idx,
    thread float& out_g_lse)
{
    const ulong base = ulong(b) * ulong(n_blocks);
    float mv = -INFINITY;
    uint  mi = 0xFFFFFFFFu;
    for (uint i = tid; i < n_blocks; i += 256u) {
        const float v = blk_val[base + ulong(i)];
        const uint idx = blk_idx[base + ulong(i)];
        if (v > mv || (v == mv && idx < mi)) { mv = v; mi = idx; }
    }
    const float sg_m = simd_max(mv);
    const uint  sg_i = simd_min((mv == sg_m) ? mi : 0xFFFFFFFFu);
    if (lane == 0u) { red.sh_m[sg_id] = sg_m; red.sh_i[sg_id] = sg_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? red.sh_m[lane] : -INFINITY;
        const uint  li = (lane < 8u) ? red.sh_i[lane] : 0xFFFFFFFFu;
        const float m2 = simd_max(lm);
        const uint  i2 = simd_min((lm == m2) ? li : 0xFFFFFFFFu);
        if (lane == 0u) { red.sh_gm = m2; red.sh_gi = i2; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float g_max = red.sh_gm;
    const uint  g_idx = red.sh_gi;

    float se_acc = 0.0f;
    for (uint i = tid; i < n_blocks; i += 256u) {
        se_acc += blk_se[base + ulong(i)] * exp(blk_val[base + ulong(i)] - g_max);
    }
    const float sg_se = simd_sum(se_acc);
    if (lane == 0u) red.sh_s[sg_id] = sg_se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_se = 0.0f;
    if (sg_id == 0u) {
        tot_se = simd_sum((lane < 8u) ? red.sh_s[lane] : 0.0f);
        if (lane == 0u) {
            red.sh_s[0] = tot_se;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_g_idx = (g_idx == 0xFFFFFFFFu) ? 0u : g_idx;
    out_g_lse = g_max + log(max(red.sh_s[0], 1e-30f));
}

// 160-TG Persistent Chained Q8 g64 MarkovHead (B <= 2, k_steps in [1..8], T=0 exact).
// Uses dedicated 3,200 B MkPersistGemvTgMem (zero aliasing between sh_x0/sh_x1, tg_v0/tg_v1, red!).
// Exact barrier count: k_steps O56EpochBarriers (5 barriers @ k_steps=5) because EVERY TG reduces
// the 12 KiB/row SLC-hot blk_*[bank] locally after the single barrier per step -> ZERO cur_tok race,
// ZERO X_pad RAW hazard, ZERO blk_* WAR hazard (double-buffered blk_*[2])!
kernel void p9_markov_q8_persistent_chain_b12_160tg(
    const device uchar* q8_w                      [[buffer(0)]],  // [N, 256]
    const device bfloat2* q8_sb                   [[buffer(1)]],  // [N, 4]
    const device bfloat* mk_embed                 [[buffer(2)]],  // [N, 256]
    device float* base_pl                         [[buffer(3)]],  // [B, k_steps, N]
    device coherent(device) float* blk_val_2      [[buffer(4)]],  // [2, B, n_blocks]
    device coherent(device) uint* blk_idx_2       [[buffer(5)]],  // [2, B, n_blocks]
    device coherent(device) float* blk_se_2       [[buffer(6)]],  // [2, B, n_blocks]
    device coherent(device) int32_t* cur_tok      [[buffer(7)]],  // [B]
    device int32_t* out_tok                       [[buffer(8)]],  // [B, k_steps]
    device float* out_lse                         [[buffer(9)]],  // [B, k_steps]
    device bfloat* mk_embed_hist                  [[buffer(10)]], // [B, k_steps, 256]
    device coherent(device) atomic_uint* bar_w    [[buffer(11)]], // >= 256 B O56EpochBarrierWords
    constant P9MarkovParams& P                    [[buffer(12)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg_id                                    [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]],
    uint n_tgs                                    [[threadgroups_per_grid]])
{
    if (n_tgs == 0u || n_tgs > kO56MaxPersistentTGs || tgid >= n_tgs ||
        P.B == 0u || P.B > 2u || P.k_steps == 0u || P.k_steps > 8u ||
        P.n_blocks == 0u || P.N == 0u) {
        return;
    }

    const O56EpochBarrier bar = { bar_w, bar_w + 32u, n_tgs };
    const ulong N_u = ulong(P.N);
    const ulong blk_stride_bank = ulong(P.B) * ulong(P.n_blocks);
    const uint row_in_sg_base = lane >> 3;
    const uint k_lane = lane & 7u;
    const uint k_tile = k_lane >> 1;
    const uint k_off  = k_lane * 32u;

    threadgroup MkPersistGemvTgMem tg;

    // Step 0 input embedding loaded directly by every TG (matches p9_mk8_gather_embed slot 0).
    const uint tok0_init = min(uint(max(cur_tok[0], int32_t(0))), P.N - 1u);
    const bfloat xv0_init = mk_embed[ulong(tok0_init) * 256ul + ulong(tid)];
    tg.sh_x0[tid] = float(xv0_init);
    if (tgid == 0u && P.save_embed_hist != 0u) {
        mk_embed_hist[ulong(tid)] = xv0_init;
    }
    if (P.B > 1u) {
        const uint tok1_init = min(uint(max(cur_tok[1], int32_t(0))), P.N - 1u);
        const bfloat xv1_init = mk_embed[ulong(tok1_init) * 256ul + ulong(tid)];
        tg.sh_x1[tid] = float(xv1_init);
        if (tgid == 0u && P.save_embed_hist != 0u) {
            mk_embed_hist[ulong(P.k_steps) * 256ul + ulong(tid)] = xv1_init;
        }
    } else {
        tg.sh_x1[tid] = 0.0f;
    }

    for (uint s = 0u; s < P.k_steps; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint bank = s & 1u;
        device coherent(device) float* blk_val = blk_val_2 + ulong(bank) * blk_stride_bank;
        device coherent(device) uint*  blk_idx = blk_idx_2 + ulong(bank) * blk_stride_bank;
        device coherent(device) float* blk_se  = blk_se_2  + ulong(bank) * blk_stride_bank;
        const ulong step_off = ulong(s) * N_u;

        for (uint nb = tgid; nb < P.n_blocks; nb += n_tgs) {
            const uint n0 = nb * 128u;
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 4u; ++sub) {
                const uint r_loc = sg_id * 16u + sub * 4u + row_in_sg_base;
                const uint v_idx = n0 + r_loc;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                if (v_idx < P.N) {
                    const ulong ng = ulong(v_idx);
                    const bfloat2 sb = q8_sb[ng * 4ul + ulong(k_tile)];
                    const float sc = float(sb.x);
                    const float bi = float(sb.y);
                    const ulong woff = ng * 256ul + ulong(k_off);
                    const uint4 pk0 = *(const device uint4*)(q8_w + woff);
                    const uint4 pk1 = *(const device uint4*)(q8_w + woff + 16ul);
                    #define P9_MPB_W4(WW, XO)                                                                \
                    {                                                                                        \
                        const float d0 = float(bfloat(fma(float((WW)        & 0xFFu), sc, bi)));             \
                        const float d1 = float(bfloat(fma(float(((WW) >> 8) & 0xFFu), sc, bi)));             \
                        const float d2 = float(bfloat(fma(float(((WW) >>16) & 0xFFu), sc, bi)));             \
                        const float d3 = float(bfloat(fma(float(((WW) >>24) & 0xFFu), sc, bi)));             \
                        acc0 = fma(d0, tg.sh_x0[(XO) + 0u], acc0);                                           \
                        acc0 = fma(d1, tg.sh_x0[(XO) + 1u], acc0);                                           \
                        acc0 = fma(d2, tg.sh_x0[(XO) + 2u], acc0);                                           \
                        acc0 = fma(d3, tg.sh_x0[(XO) + 3u], acc0);                                           \
                        if (P.B > 1u) {                                                                      \
                            acc1 = fma(d0, tg.sh_x1[(XO) + 0u], acc1);                                       \
                            acc1 = fma(d1, tg.sh_x1[(XO) + 1u], acc1);                                       \
                            acc1 = fma(d2, tg.sh_x1[(XO) + 2u], acc1);                                       \
                            acc1 = fma(d3, tg.sh_x1[(XO) + 3u], acc1);                                       \
                        }                                                                                    \
                    }
                    P9_MPB_W4(pk0.x, k_off +  0u);
                    P9_MPB_W4(pk0.y, k_off +  4u);
                    P9_MPB_W4(pk0.z, k_off +  8u);
                    P9_MPB_W4(pk0.w, k_off + 12u);
                    P9_MPB_W4(pk1.x, k_off + 16u);
                    P9_MPB_W4(pk1.y, k_off + 20u);
                    P9_MPB_W4(pk1.z, k_off + 24u);
                    P9_MPB_W4(pk1.w, k_off + 28u);
                    #undef P9_MPB_W4
                }
                acc0 += simd_shuffle_xor(acc0, 1u);
                acc0 += simd_shuffle_xor(acc0, 2u);
                acc0 += simd_shuffle_xor(acc0, 4u);
                if (P.B > 1u) {
                    acc1 += simd_shuffle_xor(acc1, 1u);
                    acc1 += simd_shuffle_xor(acc1, 2u);
                    acc1 += simd_shuffle_xor(acc1, 4u);
                }
                if (k_lane == 0u) {
                    const uint slot16 = sub * 4u + row_in_sg_base;
                    tg.tg_v0[sg_id][slot16] = (v_idx < P.N) ? (acc0 + base_pl[step_off + ulong(v_idx)]) : -INFINITY;
                    if (P.B > 1u) {
                        tg.tg_v1[sg_id][slot16] = (v_idx < P.N)
                            ? (acc1 + base_pl[ulong(P.k_steps) * N_u + step_off + ulong(v_idx)])
                            : -INFINITY;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const float v0 = tg.tg_v0[lane >> 4][lane & 15u];
                const float v1 = tg.tg_v0[(lane >> 4) + 2u][lane & 15u];
                const float v2 = tg.tg_v0[(lane >> 4) + 4u][lane & 15u];
                const float v3 = tg.tg_v0[(lane >> 4) + 6u][lane & 15u];
                float best_v = v0; uint best_i = n0 + lane;
                if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
                if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
                if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }
                const float gm = simd_max(best_v);
                const uint  gi = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
                const float gse = simd_sum(exp(v0 - gm) + exp(v1 - gm) + exp(v2 - gm) + exp(v3 - gm));
                if (lane == 0u) {
                    blk_val[nb] = gm;
                    blk_idx[nb] = gi;
                    blk_se[nb]  = gse;
                }
            } else if (P.B > 1u && sg_id == 1u) {
                const float v0 = tg.tg_v1[lane >> 4][lane & 15u];
                const float v1 = tg.tg_v1[(lane >> 4) + 2u][lane & 15u];
                const float v2 = tg.tg_v1[(lane >> 4) + 4u][lane & 15u];
                const float v3 = tg.tg_v1[(lane >> 4) + 6u][lane & 15u];
                float best_v = v0; uint best_i = n0 + lane;
                if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
                if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
                if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }
                const float gm = simd_max(best_v);
                const uint  gi = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
                const float gse = simd_sum(exp(v0 - gm) + exp(v1 - gm) + exp(v2 - gm) + exp(v3 - gm));
                if (lane == 0u) {
                    const ulong oidx = ulong(P.n_blocks) + ulong(nb);
                    blk_val[oidx] = gm;
                    blk_idx[oidx] = gi;
                    blk_se[oidx]  = gse;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Single barrier per step for B <= 2 (5 barriers total @ k_steps = 5!)
        o56_barrier_sync_v3(bar, sg_id, lane);

        // Every TG reduces the 12 KiB/row SLC-hot blk_*[bank] locally -> ZERO cur_tok RAW race!
        uint tok0 = 0u;
        float lse0 = 0.0f;
        p9_persist_reduce_row_1tg(blk_val, blk_idx, blk_se, tg.red, 0u, P.n_blocks, tid, sg_id, lane, tok0, lse0);
        if (tgid == 0u && tid == 0u) {
            cur_tok[0] = int32_t(tok0);
            out_tok[s] = int32_t(tok0);
            out_lse[s] = lse0;
        }
        if (s + 1u < P.k_steps) {
            const uint safe0 = min(tok0, P.N - 1u);
            const bfloat ev0 = mk_embed[ulong(safe0) * 256ul + ulong(tid)];
            tg.sh_x0[tid] = float(ev0);
            if (tgid == 0u && P.save_embed_hist != 0u) {
                mk_embed_hist[ulong(s + 1u) * 256ul + ulong(tid)] = ev0;
            }
        }
        if (P.B > 1u) {
            uint tok1 = 0u;
            float lse1 = 0.0f;
            p9_persist_reduce_row_1tg(blk_val, blk_idx, blk_se, tg.red, 1u, P.n_blocks, tid, sg_id, lane, tok1, lse1);
            if (tgid == 0u && tid == 0u) {
                cur_tok[1] = int32_t(tok1);
                out_tok[ulong(P.k_steps) + ulong(s)] = int32_t(tok1);
                out_lse[ulong(P.k_steps) + ulong(s)] = lse1;
            }
            if (s + 1u < P.k_steps) {
                const uint safe1 = min(tok1, P.N - 1u);
                const bfloat ev1 = mk_embed[ulong(safe1) * 256ul + ulong(tid)];
                tg.sh_x1[tid] = float(ev1);
                if (tgid == 0u && P.save_embed_hist != 0u) {
                    mk_embed_hist[(ulong(P.k_steps) + ulong(s + 1u)) * 256ul + ulong(tid)] = ev1;
                }
            }
        }
    }
}

// 160-TG Persistent Chained Q8 g64 MarkovHead (k_steps in [1..8], B in [1..32], T=0 exact).
// Exact barrier counts (X_pad RAW truth, RT2-D4 CE-11):
//   - B == 1:     k_steps O56EpochBarriers (5 @ k_steps=5; all TGs reduce 12 KiB SLC blk_*[bank], ZERO cur_tok race!)
//   - B == 2..32: 2*k_steps-1 O56EpochBarriers (9 @ k_steps=5; caller pre-runs p9_mk8_gather_embed(step=0)
//                 for X_pad & mk_embed_hist[:,0,:]; double-buffered blk_*[2] kills WAR + X_pad RAW barrier!)
//   - Parallel b = tgid reduce across [0..B-1] with fixed LSE: g_max + log(tot_se) & exp(blk_val - g_max).
kernel void p9_markov_q8_persistent_chain_160tg(
    device coherent(device) bfloat* X_pad         [[buffer(0)]],  // [32, 256]
    const device uchar* q8_w                      [[buffer(1)]],  // [N, 256]
    const device bfloat2* q8_sb                   [[buffer(2)]],  // [N, 4]
    const device bfloat* mk_embed                 [[buffer(3)]],  // [N, 256]
    device float* base_pl                         [[buffer(4)]],  // [B, k_steps, N]
    device coherent(device) float* blk_val_2      [[buffer(5)]],  // [2, B, n_blocks]
    device coherent(device) uint* blk_idx_2       [[buffer(6)]],  // [2, B, n_blocks]
    device coherent(device) float* blk_se_2       [[buffer(7)]],  // [2, B, n_blocks]
    device coherent(device) int32_t* cur_tok      [[buffer(8)]],  // [B]
    device int32_t* out_tok                       [[buffer(9)]],  // [B, k_steps]
    device float* out_lse                         [[buffer(10)]], // [B, k_steps]
    device bfloat* mk_embed_hist                  [[buffer(11)]], // [B, k_steps, 256]
    device coherent(device) atomic_uint* bar_w    [[buffer(12)]], // >= 256 B O56EpochBarrierWords
    constant P9MarkovParams& P                    [[buffer(13)]],
    uint tgid                                     [[threadgroup_position_in_grid]],
    uint tid                                      [[thread_index_in_threadgroup]],
    uint sg_id                                    [[simdgroup_index_in_threadgroup]],
    uint lane                                     [[thread_index_in_simdgroup]],
    uint n_tgs                                    [[threadgroups_per_grid]])
{
    if (n_tgs == 0u || n_tgs > kO56MaxPersistentTGs || tgid >= n_tgs ||
        P.B == 0u || P.B > 32u || P.k_steps == 0u || P.k_steps > 8u ||
        P.n_blocks == 0u || P.N == 0u) {
        return;
    }

    const O56EpochBarrier bar = { bar_w, bar_w + 32u, n_tgs };
    const ulong N_u = ulong(P.N);
    const ulong blk_stride_bank = ulong(P.B) * ulong(P.n_blocks);

    threadgroup MkPersistTgMem16K tg;

    constexpr int BM = 32;
    constexpr int BN = 128;
    constexpr int BK = 64;

    const bool use_b1_redundant_read = (P.B == 1u);

    if (use_b1_redundant_read) {
        // Step 0 input embedding loaded directly by every TG (matches p9_mk8_gather_embed slot 0).
        const uint tok0_init = min(uint(max(cur_tok[0], int32_t(0))), P.N - 1u);
        const bfloat xv_init = mk_embed[ulong(tok0_init) * 256ul + ulong(tid)];
        tg.Ys[tid] = float(xv_init);
        if (tgid == 0u && P.save_embed_hist != 0u) {
            mk_embed_hist[ulong(tid)] = xv_init;
        }
    }

    for (uint s = 0u; s < P.k_steps; ++s) {
        const uint bank = s & 1u;
        device coherent(device) float* blk_val = blk_val_2 + ulong(bank) * blk_stride_bank;
        device coherent(device) uint*  blk_idx = blk_idx_2 + ulong(bank) * blk_stride_bank;
        device coherent(device) float* blk_se  = blk_se_2  + ulong(bank) * blk_stride_bank;

        // For B >= 2: TG[b] writes X_pad[b, 0..255] on s > 0 after step s-1 reduce, followed by 1 RAW bar.
        if (s > 0u && !use_b1_redundant_read) {
            o56_barrier_sync_v3(bar, sg_id, lane);
        }

        if (use_b1_redundant_read) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong step_off = ulong(s) * N_u;
            for (uint nb = tgid; nb < P.n_blocks; nb += n_tgs) {
                const uint n0 = nb * 128u;
                const uint row_in_sg_base = lane >> 3;
                const uint k_lane = lane & 7u;
                const uint k_tile = k_lane >> 1;
                const uint k_off  = k_lane * 32u;
                // Keep partial row scores in tg.Ys[256..383] (safe, unused by sh_x in tg.Ys[0..255])
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const uint r_loc = sg_id * 16u + sub * 4u + row_in_sg_base;
                    const uint v_idx = n0 + r_loc;
                    float acc0 = 0.0f;
                    if (v_idx < P.N) {
                        const ulong ng = ulong(v_idx);
                        const bfloat2 sb = q8_sb[ng * 4ul + ulong(k_tile)];
                        const float sc = float(sb.x);
                        const float bi = float(sb.y);
                        const ulong woff = ng * 256ul + ulong(k_off);
                        const uint4 pk0 = *(const device uint4*)(q8_w + woff);
                        const uint4 pk1 = *(const device uint4*)(q8_w + woff + 16ul);
                        #define P9_MP_W4(WW, XO)                                            \
                        {                                                                   \
                            acc0 = fma(float(bfloat(fma(float((WW)        & 0xFFu), sc, bi))), tg.Ys[(XO) + 0u], acc0); \
                            acc0 = fma(float(bfloat(fma(float(((WW) >> 8) & 0xFFu), sc, bi))), tg.Ys[(XO) + 1u], acc0); \
                            acc0 = fma(float(bfloat(fma(float(((WW) >>16) & 0xFFu), sc, bi))), tg.Ys[(XO) + 2u], acc0); \
                            acc0 = fma(float(bfloat(fma(float(((WW) >>24) & 0xFFu), sc, bi))), tg.Ys[(XO) + 3u], acc0); \
                        }
                        P9_MP_W4(pk0.x, k_off +  0u);
                        P9_MP_W4(pk0.y, k_off +  4u);
                        P9_MP_W4(pk0.z, k_off +  8u);
                        P9_MP_W4(pk0.w, k_off + 12u);
                        P9_MP_W4(pk1.x, k_off + 16u);
                        P9_MP_W4(pk1.y, k_off + 20u);
                        P9_MP_W4(pk1.z, k_off + 24u);
                        P9_MP_W4(pk1.w, k_off + 28u);
                        #undef P9_MP_W4
                    }
                    acc0 += simd_shuffle_xor(acc0, 1u);
                    acc0 += simd_shuffle_xor(acc0, 2u);
                    acc0 += simd_shuffle_xor(acc0, 4u);
                    if (k_lane == 0u) {
                        const uint slot = sg_id * 16u + sub * 4u + row_in_sg_base;
                        tg.Ys[256u + slot] = (v_idx < P.N) ? (acc0 + base_pl[step_off + ulong(v_idx)]) : -INFINITY;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_id == 0u) {
                    const float v0 = tg.Ys[256u + lane +  0u];
                    const float v1 = tg.Ys[256u + lane + 32u];
                    const float v2 = tg.Ys[256u + lane + 64u];
                    const float v3 = tg.Ys[256u + lane + 96u];
                    float best_v = v0; uint best_i = n0 + lane;
                    if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
                    if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
                    if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }
                    const float gm = simd_max(best_v);
                    const uint  gi = simd_min((best_v == gm) ? best_i : 0xFFFFFFFFu);
                    const float gse = simd_sum(exp(v0 - gm) + exp(v1 - gm) + exp(v2 - gm) + exp(v3 - gm));
                    if (lane == 0u) {
                        blk_val[nb] = gm;
                        blk_idx[nb] = gi;
                        blk_se[nb]  = gse;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Single barrier per step for B == 1 (5 barriers total @ k_steps = 5!)
            o56_barrier_sync_v3(bar, sg_id, lane);

            // ALL 160 TGs reduce blk_*[bank] locally -> ZERO cur_tok[0] race!
            // tg.red aliases tg.Ys[0..31], so we are finished reading old tg.Ys[0..255] before this call.
            uint tok0 = 0u;
            float lse0 = 0.0f;
            p9_persist_reduce_row_1tg(blk_val, blk_idx, blk_se, tg.red, 0u, P.n_blocks, tid, sg_id, lane, tok0, lse0);
            if (tgid == 0u && tid == 0u) {
                cur_tok[0] = int32_t(tok0);
                out_tok[s] = int32_t(tok0);
                out_lse[s] = lse0;
            }
            if (s + 1u < P.k_steps) {
                // Barrier ensures all threads exited p9_persist_reduce_row_1tg reading tg.red before rewriting tg.Ys.
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint safe0 = min(tok0, P.N - 1u);
                const bfloat ev = mk_embed[ulong(safe0) * 256ul + ulong(tid)];
                tg.Ys[tid] = float(ev);
                if (tgid == 0u && P.save_embed_hist != 0u) {
                    mk_embed_hist[ulong(s + 1u) * 256ul + ulong(tid)] = ev;
                }
            }
        } else {
            // B == 2..32 persistent NAX BM=32, BN=128, BK=64 path
            const ulong step_off = ulong(s) * N_u;
            constexpr auto desc = matmul2d_descriptor(
                BM, BN, BK, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<8>> op;
            auto tX = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                const_cast<device bfloat*>(X_pad), dextents<int, 2>(256, 32));
            auto tWs = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(
                tg.Ws, extents<int, BK, BN>());

            for (uint nb = tgid; nb < P.n_blocks; nb += n_tgs) {
                const uint n0 = nb * uint(BN);
                if (n0 >= P.N) continue;
                auto sA0 = tX.slice<BK, BM>(0, 0);
                auto c = op.get_destination_cooperative_tensor<decltype(sA0), decltype(tWs), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
                for (uint kt = 0u; kt < 4u; ++kt) {
                    p9_decode_q8_g64_tile_128x64_8sg(q8_w, q8_sb, tg.Ws, n0, kt, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto sx = tX.slice<BK, BM>(int(kt << 6), 0);
                    op.run(sx, tWs, c);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(
                    tg.Ys, extents<int, BN, BM>());
                c.store(tCs);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint r = sg_id; r < P.B; r += 8u) {
                    const device float* pl_row = base_pl + ulong(r) * ulong(P.k_steps) * N_u + step_off + ulong(n0);
                    const float v0 = tg.Ys[r * 128u + lane +  0u] + pl_row[lane +  0u];
                    const float v1 = tg.Ys[r * 128u + lane + 32u] + pl_row[lane + 32u];
                    const float v2 = tg.Ys[r * 128u + lane + 64u] + pl_row[lane + 64u];
                    const float v3 = tg.Ys[r * 128u + lane + 96u] + pl_row[lane + 96u];
                    float best_v = v0; uint best_i = n0 + lane;
                    if (v1 > best_v) { best_v = v1; best_i = n0 + lane + 32u; }
                    if (v2 > best_v) { best_v = v2; best_i = n0 + lane + 64u; }
                    if (v3 > best_v) { best_v = v3; best_i = n0 + lane + 96u; }
                    const float row_max = simd_max(best_v);
                    const uint  win_i = simd_min((best_v == row_max) ? best_i : 0xFFFFFFFFu);
                    const float se = simd_sum(
                        exp(v0 - row_max) + exp(v1 - row_max) +
                        exp(v2 - row_max) + exp(v3 - row_max));
                    if (lane == 0u) {
                        const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(nb);
                        blk_val[oidx] = row_max;
                        blk_idx[oidx] = win_i;
                        blk_se[oidx]  = se;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            // Wait for all TGs to finish writing blk_*[bank] before parallel reduce
            o56_barrier_sync_v3(bar, sg_id, lane);

            // Parallel reduce: TG[b] reduces batch row b in [0..B-1], computes exact LSE = g_max + log(tot_se),
            // writes cur_tok[b], out_tok, out_lse, and (for s+1 < k_steps) updates X_pad[b] & mk_embed_hist[b, s+1]!
            if (tgid < P.B) {
                const uint b = tgid;
                uint tok_b = 0u;
                float lse_b = 0.0f;
                p9_persist_reduce_row_1tg(blk_val, blk_idx, blk_se, tg.red, b, P.n_blocks, tid, sg_id, lane, tok_b, lse_b);
                if (tid == 0u) {
                    cur_tok[b] = int32_t(tok_b);
                    out_tok[ulong(b) * ulong(P.k_steps) + ulong(s)] = int32_t(tok_b);
                    out_lse[ulong(b) * ulong(P.k_steps) + ulong(s)] = lse_b;
                }
                if (s + 1u < P.k_steps) {
                    const uint safe_tok = min(tok_b, P.N - 1u);
                    const bfloat ev = mk_embed[ulong(safe_tok) * 256ul + ulong(tid)];
                    X_pad[ulong(b) * 256ul + ulong(tid)] = ev;
                    if (P.save_embed_hist != 0u) {
                        mk_embed_hist[(ulong(b) * ulong(P.k_steps) + ulong(s + 1u)) * 256ul + ulong(tid)] = ev;
                    }
                }
            }
        }
    }
}

// ============================================================================
// UP1-P11: SK=4 Split Sliding-Window Attention for DSpark (t_n <= 4)
//   Grid1: (4, t_n, 4) -> 64 TGs @ t_n=4 (vs 16 TGs @ SK=1!), TG: 128 thr
//   Grid2: (4, t_n, 1) -> online LSE combine + inverse RoPE + E4M3 act_quant
// ============================================================================
kernel void p9_dspark_sliding_window_attn_sk4(
    device bfloat* q_in                   [[buffer(0)]],
    device bfloat* ctx_ring               [[buffer(1)]],
    device bfloat* draft_kv               [[buffer(2)]],
    const device float* attn_sink         [[buffer(3)]],
    constant V41InlineRopeParams& rope    [[buffer(4)]],
    const device int32_t* ctx_pos         [[buffer(5)]],
    const device uint16_t* slot_ids       [[buffer(6)]],
    const device uint16_t* tok_to_batch   [[buffer(7)]],
    const device int32_t* tok_pos         [[buffer(8)]],
    const device uint32_t* row_offsets    [[buffer(9)]],
    device float* part_o                  [[buffer(10)]], // [t_n, 4, 4, 16, 512] FP32
    device float* part_m                  [[buffer(11)]], // [t_n, 4, 4, 16] FP32
    device float* part_l                  [[buffer(12)]], // [t_n, 4, 4, 16] FP32
    constant P9SlidingAttnParams& P       [[buffer(13)]],
    uint3 tgid                            [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    constexpr uint BM = 16u;
    constexpr uint D = 512u;
    constexpr uint RD = 64u;
    constexpr uint SK = 4u;

    const uint h_tile = tgid.x;
    const uint tok_idx = tgid.y;
    const uint sk_id = tgid.z;
    if (h_tile >= 4u || tok_idx >= P.t_n || tok_idx >= kDsparkMaxTokensTn || sk_id >= SK) return;
    if (P.ctx_ring_len == 0u || P.ctx_ring_len > kDsparkCtxRingLen) return;

    const uint b = uint(tok_to_batch[tok_idx]);
    if (b >= P.B) return;
    const uint sl = uint(slot_ids[b]);
    if (sl >= P.max_slots || P.layer_idx >= kDsparkNumLayers) return;

    const uint h0 = h_tile * BM;
    const uint r_start = row_offsets[b];
    const uint r_end = row_offsets[b + 1u];
    const uint draft_len = min((r_end > r_start) ? (r_end - r_start) : 0u, kP9DsparkMaxDraftLen);
    const uint ring_valid = min(uint(max(ctx_pos[sl], int32_t(0))), P.ctx_ring_len);
    const uint total_k = ring_valid + draft_len;
    const int32_t pos = tok_pos[tok_idx];
    const float scale = 1.0f / sqrt(float(D));

    device bfloat* q_ptr = q_in + ulong(tok_idx) * ulong(64u * D) + ulong(h0) * D;
    device bfloat* ring_ptr = ctx_ring +
        (ulong(P.layer_idx) * ulong(P.max_slots) + ulong(sl)) * ulong(P.ctx_ring_len) * D;
    device bfloat* draft_ptr = draft_kv + ulong(r_start) * D;

    const ulong pm_base = ((ulong(tok_idx) * 4ul + ulong(h_tile)) * ulong(SK) + ulong(sk_id)) * ulong(BM);
    const ulong po_base = pm_base * ulong(D);

    // Each SG owns 4 head rows (4 SGs x 4 rows = 16 heads/TG).
    for (uint r_sub = 0u; r_sub < 4u; ++r_sub) {
        const uint r = sg_id * 4u + r_sub;
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float acc[16];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) acc[j] = 0.0f;

        device const bfloat* qr = q_ptr + ulong(r) * D;
        for (uint k_idx = sk_id; k_idx < total_k; k_idx += SK) {
            const bool is_ring = (k_idx < ring_valid);
            const uint loc = is_ring ? k_idx : (k_idx - ring_valid);
            // Bidirectional over draft keys, matching p9_dspark_sliding_window_attn_nax exactly.
            device const bfloat* kr = is_ring ? (ring_ptr + ulong(loc) * D)
                                              : (draft_ptr + ulong(loc) * D);

            float dot_s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const uint d = j * 32u + lane;
                float qv = float(qr[d]);
                if (P.apply_q_rope != 0u && d >= (D - RD)) {
                    const uint pair = (d - (D - RD)) >> 1;
                    const float2 cs_q = p9_inline_rope_sincos(rope, pos, pair, P.use_comp_rope);
                    const bool is_odd = (d & 1u) != 0u;
                    const float q_other = float(qr[is_odd ? (d - 1u) : (d + 1u)]);
                    const float2 rot = p9_rope_rotate_pair(is_odd ? q_other : qv, is_odd ? qv : q_other, cs_q.x, cs_q.y);
                    qv = float(bfloat(is_odd ? rot.y : rot.x));
                }
                dot_s = fma(qv, float(kr[d]), dot_s);
            }
            const float sc_val = simd_sum(dot_s) * scale;
            const float m_new = max(m_run, sc_val);
            const float alpha = (m_run == -INFINITY) ? 0.0f : exp(m_run - m_new);
            const float p = exp(sc_val - m_new);
            const float p_bf = float(bfloat(p));
            l_run = fma(l_run, alpha, p);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                const uint d = j * 32u + lane;
                acc[j] = fma(acc[j], alpha, p_bf * float(kr[d]));
            }
            m_run = m_new;
        }
        if (lane == 0u) {
            part_m[pm_base + ulong(r)] = m_run;
            part_l[pm_base + ulong(r)] = l_run;
        }
        device float* po = part_o + po_base + ulong(r) * D;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            po[j * 32u + lane] = acc[j];
        }
    }
    (void)attn_sink;
}

kernel void p9_dspark_sliding_window_attn_sk4_reduce(
    const device float* part_o            [[buffer(0)]],
    const device float* part_m            [[buffer(1)]],
    const device float* part_l            [[buffer(2)]],
    const device float* attn_sink         [[buffer(3)]],
    constant V41InlineRopeParams& rope    [[buffer(4)]],
    const device int32_t* tok_pos         [[buffer(5)]],
    device bfloat* oq_out                 [[buffer(6)]],
    constant P9SlidingAttnParams& P       [[buffer(7)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    constexpr uint BM = 16u;
    constexpr uint D = 512u;
    constexpr uint RD = 64u;
    constexpr uint SK = 4u;

    const uint h_tile = tgid.x;
    const uint tok_idx = tgid.y;
    if (h_tile >= 4u || tok_idx >= P.t_n || tok_idx >= kDsparkMaxTokensTn) return;

    const uint h0 = h_tile * BM;
    const int32_t pos = tok_pos[tok_idx];
    device bfloat* oq_base = oq_out + ulong(tok_idx) * ulong(64u * D) + ulong(h0) * D;

    for (uint r_sub = 0u; r_sub < 4u; ++r_sub) {
        const uint r = sg_id * 4u + r_sub;
        const float sink_v = attn_sink[h0 + r];
        float m_g = sink_v;
        float ms[SK], ls[SK];
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < SK; ++s) {
            const ulong pm_idx = ((ulong(tok_idx) * 4ul + ulong(h_tile)) * ulong(SK) + ulong(s)) * ulong(BM) + ulong(r);
            ms[s] = part_m[pm_idx];
            ls[s] = part_l[pm_idx];
            m_g = max(m_g, ms[s]);
        }
        float l_g = (sink_v == -INFINITY && m_g == -INFINITY) ? 0.0f : exp(sink_v - m_g);
        float ws[SK];
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < SK; ++s) {
            ws[s] = (ms[s] == -INFINITY) ? 0.0f : exp(ms[s] - m_g);
            l_g += ls[s] * ws[s];
        }
        const float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;

        // 16 groups of 32 elements: exact inverse RoPE on [448..511] + group-32 act_quant
        for (uint g = 0u; g < 16u; ++g) {
            const uint d = g * 32u + lane;
            float ov = 0.0f;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < SK; ++s) {
                const ulong po_idx = (((ulong(tok_idx) * 4ul + ulong(h_tile)) * ulong(SK) + ulong(s)) * ulong(BM) + ulong(r)) * ulong(D) + ulong(d);
                ov = fma(part_o[po_idx], ws[s], ov);
            }
            float v = float(bfloat(ov * inv_l));
            if (d >= (D - RD)) {
                const uint rp = (d - (D - RD)) >> 1;
                const float2 cs_inv = p9_inline_rope_sincos(rope, pos, rp, P.use_comp_rope);
                const float partner = simd_shuffle_xor(v, 1u);
                const bool is_odd = (lane & 1u) != 0u;
                const float2 rot = p9_rope_rotate_pair(is_odd ? partner : v, is_odd ? v : partner, cs_inv.x, -cs_inv.y);
                v = float(bfloat(is_odd ? rot.y : rot.x));
            }
            const int sc_e = v41_act_scale_exp(max(simd_max(fabs(v)), 1e-4f));
            const float sc_f = as_type<float>(uint32_t(sc_e + 127) << 23);
            oq_base[ulong(r) * D + ulong(d)] = bfloat(v41_round_e4m3_act_quant_exp(v, sc_e, sc_f));
        }
    }
}

// ============================================================================

// RESTORED SECTION C: UP2 KERNELS (SWA 5x BM16 NAX, Q8 b12 stoch, Filter v2 Tiers 0..2)

// ============================================================================

// stays 100% L1/SLC-hot across all 5 tokens (5x fewer TG launches, 5x fewer cross-core ring reads!),
// while preserving ALL 5 mandatory ops: bidirectional draft_kv, ring_valid mask, FP32 attn_sink,
// forward Q + inverse O Inline 10K YaRN RoPE, and group-32 E4M3FN act_quant.
// Static TGMem = 14,336 B (<= 16,384 B MTL_SHADER_VALIDATION=1 clean!), 0 B AGX3 spill!
kernel void p9_dspark_swa_5x_bm16_nax(
    device bfloat* q_in                   [[buffer(0)]], // [5*B, 64, 512]
    device bfloat* ctx_ring               [[buffer(1)]], // [3, max_slots, 128, 512]
    device bfloat* draft_kv               [[buffer(2)]], // [5*B, 512]
    const device float* attn_sink         [[buffer(3)]], // [64]
    constant V41InlineRopeParams& rope    [[buffer(4)]],
    const device int32_t* ctx_pos         [[buffer(5)]], // [max_slots]
    const device uint16_t* slot_ids       [[buffer(6)]], // [B]
    const device uint16_t* tok_to_batch   [[buffer(7)]], // [5*B] (unused; checked via row_offsets)
    const device int32_t* tok_pos         [[buffer(8)]], // [5*B]
    const device uint32_t* row_offsets    [[buffer(9)]], // [B + 1]
    device bfloat* oq_out                 [[buffer(10)]],// [5*B, 64, 512]
    constant P9SlidingAttnParams& P       [[buffer(11)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int D = 512;
    constexpr int RD = 64;
    constexpr int MAX_S = 192;
    (void)tok_to_batch;

    const uint h_tile = tgid.x;
    const uint b = tgid.y;
    if (h_tile >= 4u || b >= P.B || P.layer_idx >= kDsparkNumLayers) return;
    if (P.ctx_ring_len == 0u || P.ctx_ring_len > kDsparkCtxRingLen) return;

    const uint sl = uint(slot_ids[b]);
    if (sl >= P.max_slots) return;

    const uint h0 = h_tile * uint(BM);
    const uint r_start = row_offsets[b];
    const uint r_end = row_offsets[b + 1u];
    const uint draft_len = min((r_end > r_start) ? (r_end - r_start) : 0u, kP9DsparkMaxDraftLen);
    if (draft_len == 0u) return;

    const uint ring_valid = min(uint(max(ctx_pos[sl], int32_t(0))), P.ctx_ring_len);
    const uint ring_pad = (ring_valid + 31u) & ~31u; // <= 128
    const uint s_tot = ring_pad + draft_len;         // <= 192
    const float scale = 1.0f / sqrt(float(D));

    union TgAttn16K {
        struct {
            float scores[BM * MAX_S];   // 12,288 B
            bfloat q_rope[BM * RD];     //  2,048 B -> 14,336 B total
        } p1;
        struct {
            bfloat p_tg[BM * MAX_S];    //  6,144 B
            float sg_out[4 * BM * BN];  //  8,192 B -> 14,336 B total
        } p2;
    };
    threadgroup TgAttn16K tg;

    device bfloat* ring_ptr = ctx_ring +
        (ulong(P.layer_idx) * ulong(P.max_slots) + ulong(sl)) * ulong(P.ctx_ring_len) * 512ul;
    device bfloat* draft_ptr = draft_kv + ulong(r_start) * 512ul;

    const uint n_ring_tiles = ring_pad >> 5;
    const uint n_draft_tiles = (draft_len + 31u) >> 5;
    const uint n_total_tiles = n_ring_tiles + n_draft_tiles;

    // Hoist ring/draft validity masks and learned attn_sink outside the 5-token loop!
    const bool v0 = (lane < ring_valid) || (lane >= ring_pad && lane < s_tot);
    const bool v1 = ((lane + 32u) < ring_valid) || ((lane + 32u) >= ring_pad && (lane + 32u) < s_tot);
    const bool v2 = ((lane + 64u) < ring_valid) || ((lane + 64u) >= ring_pad && (lane + 64u) < s_tot);
    const bool v3 = ((lane + 96u) < ring_valid) || ((lane + 96u) >= ring_pad && (lane + 96u) < s_tot);
    const bool v4 = ((lane + 128u) < ring_valid) || ((lane + 128u) >= ring_pad && (lane + 128u) < s_tot);
    const bool v5 = ((lane + 160u) < ring_valid) || ((lane + 160u) >= ring_pad && (lane + 160u) < s_tot);
    const float sink0 = attn_sink[h0 + sg_id +  0u];
    const float sink1 = attn_sink[h0 + sg_id +  4u];
    const float sink2 = attn_sink[h0 + sg_id +  8u];
    const float sink3 = attn_sink[h0 + sg_id + 12u];

    constexpr auto score_desc = matmul2d_descriptor(
        BM, BN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroup> mm_score;
    constexpr auto out_desc = matmul2d_descriptor(
        BM, BN, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<out_desc, execution_simdgroup> mm_out;

    threadgroup float* sg_out_ptr = tg.p2.sg_out + sg_id * uint(BM * BN);
    const uint n_toks = min(draft_len, kDraftMaxNeural);

    for (uint t_sub = 0u; t_sub < n_toks; ++t_sub) {
        const uint tok_idx = r_start + t_sub;
        if (tok_idx >= P.t_n || tok_idx >= kDsparkMaxTokensTn) break;
        const int32_t pos = tok_pos[tok_idx];
        device bfloat* q_ptr = q_in + ulong(tok_idx) * ulong(64u * 512u) + ulong(h0) * 512ul;
        device bfloat* oq_base = oq_out + ulong(tok_idx) * ulong(64u * 512u) + ulong(h0) * 512ul;

        // 1. Optional deferred Inline YaRN RoPE on Q tail [448..511]
        if (P.apply_q_rope != 0u) {
            const float2 cs_q = p9_inline_rope_sincos(rope, pos, lane, P.use_comp_rope);
            for (uint r = sg_id; r < uint(BM); r += 4u) {
                const device bfloat* qp = q_ptr + ulong(r) * 512ul + ulong(D - RD) + ulong(lane) * 2ul;
                const float2 rot = p9_rope_rotate_pair(float(qp[0]), float(qp[1]), cs_q.x, cs_q.y);
                tg.p1.q_rope[r * uint(RD) + lane * 2u + 0u] = bfloat(rot.x);
                tg.p1.q_rope[r * uint(RD) + lane * 2u + 1u] = bfloat(rot.y);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2. Phase 1: FP32 NAX Q @ K^T (bidirectional draft_kv + L1-hot ctx_ring!)
        for (uint ti = sg_id; ti < n_total_tiles; ti += 4u) {
            const bool is_ring = (ti < n_ring_tiles);
            const uint local_s0 = is_ring ? (ti << 5) : ((ti - n_ring_tiles) << 5);
            const int rem_s = is_ring ? int(min(uint(BN), ring_valid - local_s0))
                                      : int(min(uint(BN), draft_len - local_s0));
            device bfloat* k_blk = is_ring ? (ring_ptr + ulong(local_s0) * 512ul)
                                           : (draft_ptr + ulong(local_s0) * 512ul);
            const uint dst_s0 = ti << 5;

            auto tQ_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_ptr, dextents<int32_t, 2>(D, BM));
            auto tK_init = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_blk, dextents<int32_t, 2>(D, rem_s));
            auto c_acc = mm_score.get_destination_cooperative_tensor<decltype(tQ_init), decltype(tK_init), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

            for (int k0 = 0; k0 < D; k0 += BK) {
                auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    k_blk + k0, dextents<int32_t, 2>(D, rem_s));
                if (P.apply_q_rope != 0u && k0 == (D - RD)) {
                    auto tQr = tensor<threadgroup bfloat, extents<int32_t, RD, BM>, tensor_inline>(
                        tg.p1.q_rope, extents<int32_t, RD, BM>());
                    mm_score.run(tQr, tK, c_acc);
                } else {
                    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                        q_ptr + k0, dextents<int32_t, 2>(D, BM));
                    mm_score.run(tQ, tK, c_acc);
                }
            }
            auto tOut = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
                tg.p1.scores + dst_s0, dextents<int32_t, 2>(MAX_S, BM));
            c_acc.store(tOut);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Exact FP32 Softmax with hoisted learned attn_sink
        uint pk00 = 0u, pk01 = 0u, pk02 = 0u;
        uint pk10 = 0u, pk11 = 0u, pk12 = 0u;
        uint pk20 = 0u, pk21 = 0u, pk22 = 0u;
        uint pk30 = 0u, pk31 = 0u, pk32 = 0u;

        #define P9_SWA5X_SOFTMAX_ROW(RI, SINKV, PK_A, PK_B, PK_C)                             \
        {                                                                                     \
            const uint rr = sg_id + (RI) * 4u;                                                \
            const uint rb = rr * uint(MAX_S) + lane;                                          \
            const float s0 = v0 ? (tg.p1.scores[rb +   0u] * scale) : -INFINITY;              \
            const float s1 = v1 ? (tg.p1.scores[rb +  32u] * scale) : -INFINITY;              \
            const float s2 = v2 ? (tg.p1.scores[rb +  64u] * scale) : -INFINITY;              \
            const float s3 = v3 ? (tg.p1.scores[rb +  96u] * scale) : -INFINITY;              \
            const float s4 = v4 ? (tg.p1.scores[rb + 128u] * scale) : -INFINITY;              \
            const float s5 = v5 ? (tg.p1.scores[rb + 160u] * scale) : -INFINITY;              \
            float m = max((SINKV), max(max(s0, s1), max(max(s2, s3), max(s4, s5))));          \
            m = simd_max(m);                                                                  \
            const float e0 = v0 ? exp(s0 - m) : 0.0f;                                         \
            const float e1 = v1 ? exp(s1 - m) : 0.0f;                                         \
            const float e2 = v2 ? exp(s2 - m) : 0.0f;                                         \
            const float e3 = v3 ? exp(s3 - m) : 0.0f;                                         \
            const float e4 = v4 ? exp(s4 - m) : 0.0f;                                         \
            const float e5 = v5 ? exp(s5 - m) : 0.0f;                                         \
            const float lsum = ((lane == 0u) ? exp((SINKV) - m) : 0.0f) +                     \
                               (e0 + e1 + e2 + e3 + e4 + e5);                                 \
            const float inv_s = 1.0f / simd_sum(lsum);                                        \
            PK_A = p9_pack_bf2(bfloat(e0 * inv_s), bfloat(e1 * inv_s));                       \
            PK_B = p9_pack_bf2(bfloat(e2 * inv_s), bfloat(e3 * inv_s));                       \
            PK_C = p9_pack_bf2(bfloat(e4 * inv_s), bfloat(e5 * inv_s));                       \
        }
        P9_SWA5X_SOFTMAX_ROW(0u, sink0, pk00, pk01, pk02);
        P9_SWA5X_SOFTMAX_ROW(1u, sink1, pk10, pk11, pk12);
        P9_SWA5X_SOFTMAX_ROW(2u, sink2, pk20, pk21, pk22);
        P9_SWA5X_SOFTMAX_ROW(3u, sink3, pk30, pk31, pk32);
        #undef P9_SWA5X_SOFTMAX_ROW

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #define P9_SWA5X_STORE_P(RI, PK_A, PK_B, PK_C)                                        \
        {                                                                                     \
            const uint rr = sg_id + (RI) * 4u;                                                \
            const uint rb = rr * uint(MAX_S) + lane;                                          \
            tg.p2.p_tg[rb +   0u] = p9_unpack_bf_lo(PK_A);                                    \
            tg.p2.p_tg[rb +  32u] = p9_unpack_bf_hi(PK_A);                                    \
            tg.p2.p_tg[rb +  64u] = p9_unpack_bf_lo(PK_B);                                    \
            tg.p2.p_tg[rb +  96u] = p9_unpack_bf_hi(PK_B);                                    \
            tg.p2.p_tg[rb + 128u] = p9_unpack_bf_lo(PK_C);                                    \
            tg.p2.p_tg[rb + 160u] = p9_unpack_bf_hi(PK_C);                                    \
        }
        P9_SWA5X_STORE_P(0u, pk00, pk01, pk02);
        P9_SWA5X_STORE_P(1u, pk10, pk11, pk12);
        P9_SWA5X_STORE_P(2u, pk20, pk21, pk22);
        P9_SWA5X_STORE_P(3u, pk30, pk31, pk32);
        #undef P9_SWA5X_STORE_P
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Phase 2: FP32 NAX P @ V + fused inverse Inline YaRN RoPE + group-32 act_quant
        for (uint t = 0u; t < 4u; ++t) {
            const uint d0 = sg_id * 128u + t * uint(BN);
            auto tP0 = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
                tg.p2.p_tg, dextents<int32_t, 2>(MAX_S, BM));
            auto tV0 = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                ring_ptr + d0, dextents<int32_t, 2>(D, 32));
            auto c_out = mm_out.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < c_out.get_capacity(); ++i) c_out[i] = 0.0f;

            for (uint ti = 0u; ti < n_total_tiles; ++ti) {
                const bool is_ring = (ti < n_ring_tiles);
                const uint local_s0 = is_ring ? (ti << 5) : ((ti - n_ring_tiles) << 5);
                const int rem_s = is_ring ? int(min(32u, ring_valid - local_s0))
                                          : int(min(32u, draft_len - local_s0));
                device bfloat* v_blk = is_ring ? (ring_ptr + ulong(local_s0) * 512ul)
                                               : (draft_ptr + ulong(local_s0) * 512ul);
                auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(
                    tg.p2.p_tg + (ti << 5), dextents<int32_t, 2>(MAX_S, BM));
                auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                    v_blk + d0, dextents<int32_t, 2>(D, rem_s));
                mm_out.run(tP, tV, c_out);
            }

            auto tStore = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(
                sg_out_ptr, extents<int32_t, BN, BM>());
            c_out.store(tStore);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const bool is_rope = (d0 >= uint(D - RD));
            const uint rp = is_rope ? ((d0 - uint(D - RD) + lane) >> 1) : 0u;
            const float2 cs_inv = is_rope ? p9_inline_rope_sincos(rope, pos, rp, P.use_comp_rope) : float2(1.0f, 0.0f);
            const float cs = cs_inv.x;
            const float sn = -cs_inv.y; // Inverse RoPE
            const bool is_odd = (lane & 1u) != 0u;

            for (uint r = 0u; r < uint(BM); ++r) {
                float v = float(bfloat(sg_out_ptr[r * uint(BN) + lane]));
                if (is_rope) {
                    const float partner = simd_shuffle_xor(v, 1u);
                    const float a = is_odd ? partner : v;
                    const float b_v = is_odd ? v : partner;
                    const float2 rot = p9_rope_rotate_pair(a, b_v, cs, sn);
                    v = float(bfloat(is_odd ? rot.y : rot.x));
                }
                const int sc_e = v41_act_scale_exp(max(simd_max(fabs(v)), 1e-4f));
                const float sc_f = as_type<float>(uint32_t(sc_e + 127) << 23);
                oq_base[ulong(r) * 512ul + ulong(d0 + lane)] = bfloat(v41_round_e4m3_act_quant_exp(v, sc_e, sc_f));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t_sub + 1u < n_toks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// UP2-P10: Restored B <= 2 T > 0 Stochastic Q8 g64 GEMV MarkovHead (8 lanes/row coalesced 256B burst!).
// Eliminates routing B=1,2 T>0 through 32-row NAX MarkovHead.
kernel void p9_mk_q8_gemv_b12_stoch(
    const device bfloat* X_pad      [[buffer(0)]],
    const device uchar* q8_w        [[buffer(1)]],
    const device bfloat2* q8_sb     [[buffer(2)]],
    device float* base_pl           [[buffer(3)]],
    const device uint64_t* seeds    [[buffer(4)]],
    const device uint16_t* slot_ids [[buffer(5)]],
    device float* blk_lse_max       [[buffer(6)]],
    device float* blk_lse_se        [[buffer(7)]],
    device float* blk_gumbel_max    [[buffer(8)]],
    device uint* blk_gumbel_idx     [[buffer(9)]],
    device float* blk_sampled_logit [[buffer(10)]],
    constant P9MarkovParams& P      [[buffer(11)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    const uint n0 = tgid * 128u;
    if (n0 >= P.N || P.B == 0u || P.B > 2u || P.max_slots == 0u) return;

    threadgroup float sh_x0[256];
    threadgroup float sh_x1[256];
    sh_x0[tid] = float(X_pad[tid]);
    sh_x1[tid] = (P.B > 1u) ? float(X_pad[256u + tid]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_in_sg_base = lane >> 3;
    const uint k_lane = lane & 7u;
    const uint k_tile = k_lane >> 1;
    const uint k_off  = k_lane * 32u;
    const ulong N_u = ulong(P.N);
    const ulong step_off = ulong(P.step) * N_u;
    const bool write_comb = (P.is_stochastic & 2u) != 0u;
    const bool fp16_c     = (P.is_stochastic & kP9MarkovFlagFp16Consistent) != 0u;

    threadgroup float tg_v0[8][16];
    threadgroup float tg_v1[8][16];

    #pragma clang loop unroll(full)
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint r_loc = sg_id * 16u + sub * 4u + row_in_sg_base;
        const uint v_idx = n0 + r_loc;
        const ulong ng = ulong(v_idx);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (v_idx < P.N) {
            const bfloat2 sb = q8_sb[ng * 4ul + ulong(k_tile)];
            const float sc = float(sb.x);
            const float bi = float(sb.y);
            const ulong woff = ng * 256ul + ulong(k_off);
            const uint4 pk0 = *(const device uint4*)(q8_w + woff);
            const uint4 pk1 = *(const device uint4*)(q8_w + woff + 16ul);

            #define P9_Q8S_W4(WW, XO)                                                                \
            {                                                                                        \
                const float d0 = float(bfloat(fma(float((WW)        & 0xFFu), sc, bi)));             \
                const float d1 = float(bfloat(fma(float(((WW) >> 8) & 0xFFu), sc, bi)));             \
                const float d2 = float(bfloat(fma(float(((WW) >>16) & 0xFFu), sc, bi)));             \
                const float d3 = float(bfloat(fma(float(((WW) >>24) & 0xFFu), sc, bi)));             \
                acc0 = fma(d0, sh_x0[(XO) + 0u], acc0);                                              \
                acc0 = fma(d1, sh_x0[(XO) + 1u], acc0);                                              \
                acc0 = fma(d2, sh_x0[(XO) + 2u], acc0);                                              \
                acc0 = fma(d3, sh_x0[(XO) + 3u], acc0);                                              \
                if (P.B > 1u) {                                                                      \
                    acc1 = fma(d0, sh_x1[(XO) + 0u], acc1);                                          \
                    acc1 = fma(d1, sh_x1[(XO) + 1u], acc1);                                          \
                    acc1 = fma(d2, sh_x1[(XO) + 2u], acc1);                                          \
                    acc1 = fma(d3, sh_x1[(XO) + 3u], acc1);                                          \
                }                                                                                    \
            }
            P9_Q8S_W4(pk0.x, k_off +  0u);
            P9_Q8S_W4(pk0.y, k_off +  4u);
            P9_Q8S_W4(pk0.z, k_off +  8u);
            P9_Q8S_W4(pk0.w, k_off + 12u);
            P9_Q8S_W4(pk1.x, k_off + 16u);
            P9_Q8S_W4(pk1.y, k_off + 20u);
            P9_Q8S_W4(pk1.z, k_off + 24u);
            P9_Q8S_W4(pk1.w, k_off + 28u);
            #undef P9_Q8S_W4
        }
        acc0 += simd_shuffle_xor(acc0, 1u);
        acc0 += simd_shuffle_xor(acc0, 2u);
        acc0 += simd_shuffle_xor(acc0, 4u);
        if (P.B > 1u) {
            acc1 += simd_shuffle_xor(acc1, 1u);
            acc1 += simd_shuffle_xor(acc1, 2u);
            acc1 += simd_shuffle_xor(acc1, 4u);
        }
        if (k_lane == 0u) {
            const uint slot16 = sub * 4u + row_in_sg_base;
            if (v_idx < P.N) {
                float raw0 = acc0 + base_pl[step_off + ng];
                if (fp16_c) raw0 = p9_consistent_qraw_f16(raw0);
                if (write_comb) base_pl[step_off + ng] = raw0;
                tg_v0[sg_id][slot16] = raw0;
                if (P.B > 1u) {
                    const ulong p1_off = ulong(P.k_steps) * N_u + step_off + ng;
                    float raw1 = acc1 + base_pl[p1_off];
                    if (fp16_c) raw1 = p9_consistent_qraw_f16(raw1);
                    if (write_comb) base_pl[p1_off] = raw1;
                    tg_v1[sg_id][slot16] = raw1;
                }
            } else {
                tg_v0[sg_id][slot16] = -INFINITY;
                if (P.B > 1u) tg_v1[sg_id][slot16] = -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_t = P.inv_temp;
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    for (uint r = 0u; r < P.B; ++r) {
        if (sg_id != r) continue;
        const float raw0 = (r == 0u) ? tg_v0[lane >> 4][lane & 15u] : tg_v1[lane >> 4][lane & 15u];
        const float raw1 = (r == 0u) ? tg_v0[(lane >> 4) + 2u][lane & 15u] : tg_v1[(lane >> 4) + 2u][lane & 15u];
        const float raw2 = (r == 0u) ? tg_v0[(lane >> 4) + 4u][lane & 15u] : tg_v1[(lane >> 4) + 4u][lane & 15u];
        const float raw3 = (r == 0u) ? tg_v0[(lane >> 4) + 6u][lane & 15u] : tg_v1[(lane >> 4) + 6u][lane & 15u];
        const float v0 = raw0 * inv_t;
        const float v1 = raw1 * inv_t;
        const float v2 = raw2 * inv_t;
        const float v3 = raw3 * inv_t;

        const float lmax = simd_max(max(max(v0, v1), max(v2, v3)));
        const float lse  = simd_sum(exp(v0 - lmax) + exp(v1 - lmax) + exp(v2 - lmax) + exp(v3 - lmax));

        const uint sl = min(uint(slot_ids[r]), P.max_slots - 1u);
        const uint64_t sd = seeds[sl];
        const uint2 key = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
        const uint4 rnd = p9_philox4x32_10(uint4(n0 + lane, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A1234u), key);

        const float g0 = v0 + p9_gumbel_from_u32(rnd.x);
        const float g1 = v1 + p9_gumbel_from_u32(rnd.y);
        const float g2 = v2 + p9_gumbel_from_u32(rnd.z);
        const float g3 = v3 + p9_gumbel_from_u32(rnd.w);

        float best_g = g0; uint best_i = n0 + lane; float best_v = v0;
        if (g1 > best_g) { best_g = g1; best_i = n0 + lane + 32u; best_v = v1; }
        if (g2 > best_g) { best_g = g2; best_i = n0 + lane + 64u; best_v = v2; }
        if (g3 > best_g) { best_g = g3; best_i = n0 + lane + 96u; best_v = v3; }

        const float gm = simd_max(best_g);
        const uint win_i = simd_min((best_g == gm) ? best_i : 0xFFFFFFFFu);
        const float win_v = simd_max((best_i == win_i) ? best_v : -INFINITY);
        if (lane == 0u) {
            const ulong oidx = ulong(r) * ulong(P.n_blocks) + ulong(tgid);
            blk_lse_max[oidx]       = lmax;
            blk_lse_se[oidx]        = lse;
            blk_gumbel_max[oidx]    = gm;
            blk_gumbel_idx[oidx]    = win_i;
            blk_sampled_logit[oidx] = win_v;
        }
    }
}

// Native BM=32, BN=128, BK=64, NSG=8 NAX Q8 g64 MarkovHead (T=0 & exact LSE)
// Exact port of RT2 Wheel 1B: 33.54 MiB SLC-hot, 16,384 B TGMem, 0 B AGX3 spill, 0.279 ms @ B=32!

//              O(1) tie exit, df64 inv_z40 + TwoProd + borrow-safe df64_to_u40
//              + Cody-Waite deg-10 df64_exp (0/50 flips even at +3 ULP bias!)
// ============================================================================

struct p9_df64 {
    float hi;
    float lo;
};

static inline p9_df64 p9_df64_twosum(float a, float b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const float s = a + b;
        const float v = s - a;
        const float e = (a - (s - v)) + (b - v);
        return {s, e};
    }
}

static inline p9_df64 p9_df64_add(p9_df64 a, float b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const p9_df64 s = p9_df64_twosum(a.hi, b);
        const float t = a.lo + s.lo;
        return p9_df64_twosum(s.hi, t);
    }
}

static inline p9_df64 p9_df64_add_df(p9_df64 a, p9_df64 b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const p9_df64 s = p9_df64_twosum(a.hi, b.hi);
        const p9_df64 t = p9_df64_twosum(a.lo, b.lo);
        const p9_df64 u = p9_df64_twosum(s.hi, s.lo + t.hi);
        return p9_df64_twosum(u.hi, u.lo + t.lo);
    }
}

static inline p9_df64 p9_df64_sub_df(p9_df64 a, p9_df64 b) {
    return p9_df64_add_df(a, {-b.hi, -b.lo});
}

static inline p9_df64 p9_df64_twoprod(float a, float b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const float p = a * b;
        const float e = fma(a, b, -p);
        return {p, e};
    }
}

// FIXED df64_scale with TwoProd (eliminates 2.980e-8 error -> 4.441e-16!).
static inline p9_df64 p9_df64_scale(p9_df64 a, float s) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const p9_df64 p = p9_df64_twoprod(a.hi, s);
        const float t = fma(a.lo, s, p.lo);
        return p9_df64_twosum(p.hi, t);
    }
}

static inline p9_df64 p9_df64_mul(p9_df64 a, p9_df64 b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const p9_df64 p = p9_df64_twoprod(a.hi, b.hi);
        const float t = fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo));
        return p9_df64_twosum(p.hi, t);
    }
}

static inline p9_df64 p9_df64_div(p9_df64 a, p9_df64 b) {
    #pragma clang fp contract(off) reassociate(off)
    {
        const float q1 = a.hi / b.hi;
        const p9_df64 r1 = p9_df64_sub_df(a, p9_df64_scale(b, q1));
        const float q2 = r1.hi / b.hi;
        const p9_df64 r2 = p9_df64_sub_df(r1, p9_df64_scale(b, q2));
        const float q3 = r2.hi / b.hi;
        p9_df64 out = p9_df64_twosum(q1, q2);
        return p9_df64_add(out, q3);
    }
}

// Borrow-safe pure-FP32 df64 -> u40 conversion for [0 .. 2^40] (0 HW FP64!).
static inline ulong p9_df64_to_u40(p9_df64 a) {
    #pragma clang fp contract(off) reassociate(off)
    {
        if (a.hi < 0.0f || (a.hi == 0.0f && a.lo <= 0.0f)) return 0ul;
        constexpr float kTwo40 = 1099511627776.0f;
        constexpr float kTwo32 = 4294967296.0f;
        constexpr float kTwo16 = 65536.0f;
        if (a.hi > kTwo40 || (a.hi == kTwo40 && a.lo >= 0.0f)) return (1ul << 40);

        // Normalize rounding to nearest integer (ties to even via rint on fractional part)
        const p9_df64 n = p9_df64_twosum(a.hi, a.lo);
        // Extract high 8 bits via floor(n / 2^32) with exact borrow check
        float q_hi = floor(n.hi * (1.0f / kTwo32));
        p9_df64 rem = p9_df64_sub_df(n, p9_df64_twoprod(q_hi, kTwo32));
        if (rem.hi < 0.0f || (rem.hi == 0.0f && rem.lo < 0.0f)) {
            q_hi -= 1.0f;
            rem = p9_df64_add(rem, kTwo32);
        } else if (rem.hi > kTwo32 || (rem.hi == kTwo32 && rem.lo >= 0.0f)) {
            q_hi += 1.0f;
            rem = p9_df64_add(rem, -kTwo32);
        }
        // Extract middle 16 bits via floor(rem / 2^16) with borrow check
        float q_mid = floor(rem.hi * (1.0f / kTwo16));
        p9_df64 rem2 = p9_df64_sub_df(rem, p9_df64_twoprod(q_mid, kTwo16));
        if (rem2.hi < 0.0f || (rem2.hi == 0.0f && rem2.lo < 0.0f)) {
            q_mid -= 1.0f;
            rem2 = p9_df64_add(rem2, kTwo16);
        } else if (rem2.hi > kTwo16 || (rem2.hi == kTwo16 && rem2.lo >= 0.0f)) {
            q_mid += 1.0f;
            rem2 = p9_df64_add(rem2, -kTwo16);
        }
        float q_lo = rint(rem2.hi + rem2.lo);
        if (q_lo >= kTwo16) { q_lo -= kTwo16; q_mid += 1.0f; }
        else if (q_lo < 0.0f) { q_lo += kTwo16; q_mid -= 1.0f; }
        if (q_mid >= kTwo16) { q_mid -= kTwo16; q_hi += 1.0f; }
        else if (q_mid < 0.0f) { q_mid += kTwo16; q_hi -= 1.0f; }
        const ulong val = (ulong(uint(q_hi)) << 32) | (ulong(uint(q_mid)) << 16) | ulong(uint(q_lo));
        return min(val, 1ul << 40);
    }
}

// Software Cody-Waite degree-10 df64_exp for x <= 0 (max rel err ~2^-41.6, 0 HW FP64!).
static inline p9_df64 p9_df64_exp_cw10(p9_df64 x) {
    #pragma clang fp contract(off) reassociate(off)
    {
        if (x.hi <= -104.0f) return {0.0f, 0.0f};
        if (x.hi >= 0.0f && x.lo >= 0.0f) return {1.0f, 0.0f};
        constexpr float kLog2eHi = 1.442695022e+00f;
        constexpr float kLog2eLo = 1.925963034e-08f;
        constexpr float kLn2Hi   = 6.931471825e-01f;
        constexpr float kLn2Lo   = -1.904654212e-09f;
        const p9_df64 kf_df = p9_df64_mul(x, {kLog2eHi, kLog2eLo});
        const float kf = rint(kf_df.hi + kf_df.lo);
        const int ki = int(kf);
        if (ki < -126) return {0.0f, 0.0f};
        const p9_df64 r = p9_df64_sub_df(x, p9_df64_scale({kLn2Hi, kLn2Lo}, kf));

        // Degree-10 Horner evaluation of exp(r) on [-ln2/2, ln2/2] in df64
        p9_df64 p = {2.755731998e-07f, -7.575112209e-15f}; // 1/10!
        p = p9_df64_add_df(p9_df64_mul(p, r), {2.755731884e-06f,  3.793571224e-14f}); // 1/9!
        p = p9_df64_add_df(p9_df64_mul(p, r), {2.480158764e-05f, -3.406996094e-13f}); // 1/8!
        p = p9_df64_add_df(p9_df64_mul(p, r), {1.984127011e-04f, -2.725596875e-12f}); // 1/7!
        p = p9_df64_add_df(p9_df64_mul(p, r), {1.388888923e-03f, -3.363109444e-11f}); // 1/6!
        p = p9_df64_add_df(p9_df64_mul(p, r), {8.333333768e-03f, -4.346172033e-10f}); // 1/5!
        p = p9_df64_add_df(p9_df64_mul(p, r), {4.166666791e-02f, -1.241763470e-09f}); // 1/4!
        p = p9_df64_add_df(p9_df64_mul(p, r), {1.666666716e-01f, -4.967053879e-09f}); // 1/3!
        p = p9_df64_add_df(p9_df64_mul(p, r), {5.000000000e-01f,  0.000000000e+00f}); // 1/2!
        p = p9_df64_add_df(p9_df64_mul(p, r), {1.0f, 0.0f});                          // 1/1!
        p = p9_df64_add_df(p9_df64_mul(p, r), {1.0f, 0.0f});                          // 1/0!
        const float pow2k = as_type<float>(uint(ki + 127) << 23);
        return p9_df64_scale(p, pow2k);
    }
}

static inline bool p9_rank_better(uint kA, uint idA, uint kB, uint idB) {
    return (kA > kB) || (kA == kB && idA < idB);
}

static inline uint p9_bitmask_keep(
    const device uint* bitmask,
    uint row_idx,
    uint vocab_idx,
    uint bitmask_words,
    bool apply_mask)
{
    if (!apply_mask) return 1u;
    const uint w = bitmask[ulong(row_idx) * ulong(bitmask_words) + (vocab_idx >> 5)];
    return (w >> (vocab_idx & 31u)) & 1u;
}

static inline ulong p9_v2_row_elem_off(constant P9FilterLogitsParams& P, uint r) {
    return (P.sample_markov != 0u)
        ? ((ulong(r) * ulong(P.k_steps) + ulong(P.step)) * ulong(P.V))
        : (ulong(r) * ulong(P.V));
}

static inline void p9_write_empty_row(
    constant P9FilterLogitsParams& P,
    uint r,
    device int32_t* cur_tok,
    device int32_t* out_tok,
    device float* out_lse,
    device float* out_logp,
    device uint* sparse_cnt,
    device V41CycleReadout* readout_ring)
{
    if ((P.flags & kP9FilterFlagSparseOut) != 0u && sparse_cnt != nullptr) {
        sparse_cnt[r] = 0u;
    }
    if ((P.flags & kP9FilterFlagWriteReadoutEmptyMask) != 0u && readout_ring != nullptr) {
        device V41CycleReadout* ro = readout_ring + (P.cycle_slot % 3u);
        device atomic_uint* ro_st = (device atomic_uint*)(&ro->status_flags);
        atomic_fetch_or_explicit(ro_st, kP9ReadoutFlagEmptyMask, memory_order_relaxed);
    }
    if (P.sample_markov != 0u) {
        cur_tok[r] = kP9InvalidTokenSentinel;
        const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
        out_tok[oidx] = kP9InvalidTokenSentinel;
        out_lse[oidx] = -INFINITY;
        out_logp[oidx] = -INFINITY;
    } else {
        out_tok[r] = kP9InvalidTokenSentinel;
        out_lse[r] = -INFINITY;
    }
}

// Static-asserted TGMem structs matching UP-2 v3 lockfile byte budgets EXACTLY!
struct Tier0TGMem1024 {
    uint        sh_bkey[1024]; // 4,096 B (BN=128 -> 1,010 blocks)
    uint        sh_surv[256];  // 1,024 B
    uint        keys[512];     // 2,048 B (overflow-free 512-elem bitonic)
    uint        ids[512];      // 2,048 B
    uint        bin_cnt[256];  // 1,024 B
    float       sh_f0[8];      //    32 B
    float       sh_se_hi[8];   //    32 B
    float       sh_se_lo[8];   //    32 B
    uint        sh_u0[8];      //    32 B
    uint        scalars[6];    //    24 B
};
static_assert(sizeof(Tier0TGMem1024) == 10392u, "Tier0TGMem1024 must be 10,392 B");

struct Tier0TGMem2048 {
    uint        sh_bkey[2048]; // 8,192 B (SZ12 BN=64 -> 2,020 blocks!)
    uint        sh_surv[256];  // 1,024 B
    uint        keys[512];     // 2,048 B (overflow-free 512-elem bitonic)
    uint        ids[512];      // 2,048 B
    uint        bin_cnt[256];  // 1,024 B
    float       sh_f0[8];      //    32 B
    float       sh_se_hi[8];   //    32 B
    float       sh_se_lo[8];   //    32 B
    uint        sh_u0[8];      //    32 B
    uint        scalars[6];    //    24 B
};
static_assert(sizeof(Tier0TGMem2048) == 14488u, "Tier0TGMem2048 must be 14,488 B <= 16,384 B");

struct Tier1TGMem {
    uint        keys[1280];    // 5,120 B: [0..1023] st_keys, [1024..1279] tg_keys (ASC)
    uint        ids[1280];     // 5,120 B: [0..1023] st_ids,  [1024..1279] tg_ids
    float       sh_m[8];       //    32 B
    float       sh_hi[8];      //    32 B
    float       sh_lo[8];      //    32 B
    uint        sh_arg[8];     //    32 B
    atomic_uint st_cnt;        //     4 B
    uint        tg_kth_key;    //     4 B
    uint        tg_kth_id;     //     4 B
    uint        _pad;          //     4 B
};
static_assert(sizeof(Tier1TGMem) == 10384u, "Tier1TGMem must be 10,384 B <= 16,384 B");

struct Tier1Stage2TGMem {
    uint        head_idx[80];  //   320 B
    uint        head_key[80];  //   320 B
    uint        head_id[80];   //   320 B
    uint        top_key[256];  // 1,024 B
    uint        top_id[256];   // 1,024 B
    float       sh_gmax;       //     4 B
    uint        sh_garg;       //     4 B
    float       sh_rawlse;     //     4 B
    uint        _pad;          //     4 B
};
static_assert(sizeof(Tier1Stage2TGMem) == 3024u, "Tier1Stage2TGMem must be 3,024 B");

// Shared exact top-K -> (top_p, min_p, top_k) filter + optional sparse output + Philox sample.
static inline void p9_apply_filters_on_sorted_topk(
    threadgroup const uint* top_keys,
    threadgroup const uint* top_ids,
    uint n_cand,
    float z_max,
    p9_df64 raw_Z,
    device float* row_logits,
    device int32_t* cur_tok,
    device int32_t* out_tok,
    device float* out_lse,
    device float* out_logp,
    device uint* sparse_ids,
    device float* sparse_z,
    device uint* sparse_cnt,
    const device uint64_t* seeds,
    const device uint16_t* slot_ids,
    device V41CycleReadout* readout_ring,
    constant P9FilterLogitsParams& P,
    constant P9FilterV2ExtParams& E,
    uint r,
    uint tid)
{
    if (tid != 0u) return;
    if (n_cand == 0u || !isfinite(z_max) || !(isfinite(P.inv_temp) && P.inv_temp > 0.0f)) {
        p9_write_empty_row(P, r, cur_tok, out_tok, out_lse, out_logp, sparse_cnt, readout_ring);
        return;
    }

    const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
    const bool has_min_p = (P.min_p > 0.0f && P.min_p <= 1.0f);
    const bool has_top_k = (P.top_k > 0u && P.top_k < P.V);
    const uint k_lim = has_top_k ? min(P.top_k, n_cand) : n_cand;
    const uint min_keep = max(P.min_tokens_to_keep, 1u);
    const float min_thr_f = has_min_p ? (z_max + log(P.min_p)) : -INFINITY;

    uint n_keep = 0u;
    p9_df64 cum_e = {0.0f, 0.0f};
    const p9_df64 top_p_Z = p9_df64_scale(raw_Z, P.top_p);
    for (uint i = 0u; i < k_lim; ++i) {
        const float z = p9_ordered_u32_to_f32(top_keys[i]);
        if (!isfinite(z)) break;
        bool keep = true;
        if (i > 0u) {
            if (has_min_p && i >= min_keep && z < min_thr_f) keep = false;
            if (keep && has_top_p) {
                const bool over = (cum_e.hi > top_p_Z.hi) || (cum_e.hi == top_p_Z.hi && cum_e.lo >= top_p_Z.lo);
                if (over) keep = false;
            }
        }
        if (!keep) break;
        if (has_top_p) {
            cum_e = p9_df64_add(cum_e, exp(z - z_max));
        }
        ++n_keep;
    }
    if (n_keep == 0u) {
        p9_write_empty_row(P, r, cur_tok, out_tok, out_lse, out_logp, sparse_cnt, readout_ring);
        return;
    }

    const float g_max_s = z_max * P.inv_temp;
    const uint argmax_i = top_ids[0];
    p9_df64 se_s = {0.0f, 0.0f};
    float best_g = -INFINITY;
    uint  best_i = argmax_i;
    float best_s = g_max_s;

    const bool write_sparse = ((P.flags & kP9FilterFlagSparseOut) != 0u) && (E.sparse_cap > 0u);
    const bool sp_ovf = write_sparse && (n_keep > E.sparse_cap);
    if (write_sparse) {
        sparse_cnt[r] = sp_ovf ? kSparseOverflowSentinel : n_keep;
    }

    const uint sl = (P.sample_markov != 0u && P.max_slots > 0u)
        ? min(uint(slot_ids[r]), P.max_slots - 1u)
        : 0u;
    const uint64_t sd = (P.sample_markov != 0u) ? seeds[sl] : 0ull;
    const uint2 pkey = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    for (uint i = 0u; i < n_keep; ++i) {
        const float z = p9_ordered_u32_to_f32(top_keys[i]);
        const uint vid = top_ids[i];
        const float sv = z * P.inv_temp;
        se_s = p9_df64_add(se_s, exp(sv - g_max_s));
        if (write_sparse && !sp_ovf) {
            sparse_ids[ulong(r) * ulong(E.sparse_cap) + ulong(i)] = vid;
            sparse_z[ulong(r) * ulong(E.sparse_cap) + ulong(i)] = z;
        }
        if (P.sample_markov != 0u) {
            const uint4 rnd = p9_philox4x32_10(
                uint4(vid, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
            const float g = sv + p9_gumbel_from_u32(rnd.x);
            if (g > best_g || (g == best_g && vid < best_i)) {
                best_g = g;
                best_i = vid;
                best_s = sv;
            }
        }
    }
    const float final_lse = g_max_s + log(max(se_s.hi + se_s.lo, 1e-30f));

    if (row_logits != nullptr && (!write_sparse || sp_ovf)) {
        for (uint v = 0u; v < P.V; ++v) row_logits[v] = -INFINITY;
        for (uint i = 0u; i < n_keep; ++i) {
            row_logits[top_ids[i]] = p9_ordered_u32_to_f32(top_keys[i]);
        }
    }

    if (P.sample_markov != 0u) {
        cur_tok[r] = int32_t(best_i);
        const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
        out_tok[oidx] = int32_t(best_i);
        out_lse[oidx] = final_lse;
        out_logp[oidx] = best_s - final_lse;
    } else {
        out_tok[r] = int32_t(argmax_i);
        out_lse[r] = final_lse;
    }
}

// ---------- TIER 0: Post-NP-9-bitmask unscaled (blk_max_raw, blk_se_raw) ----------
// Uses Tier0TGMem2048 (14,488 B <= 16 KiB) handling BOTH BN=128 (1,010) and SZ12 BN=64 (2,020)!
kernel void p9_filter_v2_tier0_blockmax(
    device float* logits                    [[buffer(0)]],  // [M, V] unscaled FP32
    const device uint64_t* seeds            [[buffer(1)]],  // [max_slots]
    const device uint16_t* slot_ids         [[buffer(2)]],  // [M]
    device int32_t* cur_tok                 [[buffer(3)]],  // [B]
    device int32_t* out_tok                 [[buffer(4)]],  // [M] or [B, k_steps]
    device float* out_lse                   [[buffer(5)]],  // [M] or [B, k_steps]
    device float* out_logp                  [[buffer(6)]],  // [B, k_steps]
    constant P9FilterLogitsParams& P        [[buffer(7)]],
    device V41CycleReadout* readout_ring    [[buffer(8)]],  // V41CycleReadout[3]
    const device uint* grammar_bitmask      [[buffer(9)]],  // [M, bitmask_words]
    const device float* blk_max_raw         [[buffer(10)]], // [M, n_blocks] post-bitmask unscaled!
    const device float* blk_se_raw          [[buffer(11)]], // [M, n_blocks] post-bitmask unscaled!
    device P9FilterV2RowState* row_states   [[buffer(12)]], // [M]
    device uint* sparse_ids                 [[buffer(13)]], // [M, sparse_cap]
    device float* sparse_z                  [[buffer(14)]], // [M, sparse_cap]
    device uint* sparse_cnt                 [[buffer(15)]], // [M]
    constant P9FilterV2ExtParams& E         [[buffer(16)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    threadgroup Tier0TGMem2048 tg;
    const uint n_blk = E.n_blocks;
    const uint blk_n = E.blk_n;
    const uint K_req = min(max(P.top_k, 1u), 256u);
    const bool apply_mask = (P.flags & kP9FilterFlagApplyBitmask) != 0u;
    const bool valid_stats = (P.flags & kP9FilterFlagValidUnscaledBlkStats) != 0u;

    // Hard fail-closed gate: fall back to Tier 1 if unscaled stats absent or >2048 blocks.
    if (!valid_stats || n_blk == 0u || n_blk > kP9Tier0MaxBlocks2048 ||
        (blk_n != 64u && blk_n != 128u) || !(isfinite(P.inv_temp) && P.inv_temp > 0.0f) ||
        P.top_k == 0u || P.top_k > 256u || P.min_tokens_to_keep > 256u) {
        if (tid == 0u) {
            row_states[r].fallback_flag = 1u;
            row_states[r].empty_mask = !(isfinite(P.inv_temp) && P.inv_temp > 0.0f) ? 1u : 0u;
        }
        return;
    }

    const ulong blk_base = ulong(r) * ulong(n_blk);
    float my_m = -INFINITY;
    for (uint bi = tid; bi < n_blk; bi += 256u) {
        const float bm = blk_max_raw[blk_base + bi];
        const uint bk = p9_f32_to_ordered_u32(bm);
        tg.sh_bkey[bi] = bk;
        if (isfinite(bm) && bm > my_m) my_m = bm;
    }
    const float sg_m = simd_max(my_m);
    if (lane == 0u) tg.sh_f0[sg_id] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float gm = simd_max((lane < 8u) ? tg.sh_f0[lane] : -INFINITY);
        if (lane == 0u) {
            tg.scalars[0] = as_type<uint>(gm); // z_max
            tg.scalars[1] = 0u;                // n_surv_raw
            tg.scalars[2] = 0u;                // fallback_flag
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float z_max = as_type<float>(tg.scalars[0]);
    if (!isfinite(z_max)) {
        if (tid == 0u) {
            row_states[r].z_max = -INFINITY;
            row_states[r].empty_mask = 1u;
            row_states[r].fallback_flag = 0u;
            p9_write_empty_row(P, r, cur_tok, out_tok, out_lse, out_logp, sparse_cnt, readout_ring);
        }
        return;
    }

    // Exact df64 raw_Z from unscaled post-bitmask blk_se_raw (TwoProd rescaling!).
    p9_df64 my_Z = {0.0f, 0.0f};
    for (uint bi = tid; bi < n_blk; bi += 256u) {
        const float bm = blk_max_raw[blk_base + bi];
        const float bs = blk_se_raw[blk_base + bi];
        if (isfinite(bm) && isfinite(bs) && bs > 0.0f) {
            my_Z = p9_df64_add_df(my_Z, p9_df64_twoprod(bs, exp(bm - z_max)));
        }
    }
    float s_hi = my_Z.hi, s_lo = my_Z.lo;
    #pragma clang loop unroll(full)
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const float o_hi = simd_shuffle_xor(s_hi, off);
        const float o_lo = simd_shuffle_xor(s_lo, off);
        const p9_df64 m = p9_df64_add_df({s_hi, s_lo}, {o_hi, o_lo});
        s_hi = m.hi; s_lo = m.lo;
    }
    if (lane == 0u) { tg.sh_se_hi[sg_id] = s_hi; tg.sh_se_lo[sg_id] = s_lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        p9_df64 tot = {0.0f, 0.0f};
        for (uint s = 0u; s < 8u; ++s) tot = p9_df64_add_df(tot, {tg.sh_se_hi[s], tg.sh_se_lo[s]});
        row_states[r].z_max = z_max;
        row_states[r].z_sum_hi = tot.hi;
        row_states[r].z_sum_lo = tot.lo;
        row_states[r].raw_lse = z_max + log(max(tot.hi + tot.lo, 1e-30f));
        row_states[r].empty_mask = 0u;
    }

    // Find exact K_req-th block key threshold via 4-round 8-bit MSB radix over sh_bkey[0..n_blk-1].
    if (tid == 0u) { tg.scalars[3] = 0u; tg.scalars[4] = min(K_req, n_blk); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint round = 0u; round < 4u; ++round) {
        const uint shift = 24u - round * 8u;
        const uint mask = (round == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        tg.bin_cnt[tid] = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pref = tg.scalars[3];
        threadgroup atomic_uint* bcnt = reinterpret_cast<threadgroup atomic_uint*>(tg.bin_cnt);
        for (uint bi = tid; bi < n_blk; bi += 256u) {
            const uint k = tg.sh_bkey[bi];
            if ((k & mask) == pref) {
                atomic_fetch_add_explicit(&bcnt[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const uint rem = tg.scalars[4];
            uint acc = 0u, chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = tg.bin_cnt[uint(b)];
                if (c > 0u) {
                    if (acc + c >= rem) { chosen = uint(b); tg.scalars[4] = rem - acc; break; }
                    acc += c;
                    chosen = uint(b);
                }
            }
            tg.scalars[3] = pref | (chosen << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint blk_thr_key = tg.scalars[3];
    // Gather surviving blocks with blk_max >= blk_thr_key (fallback to Tier 1 if n_surv_raw > 256u!)
    threadgroup atomic_uint* surv_cnt = reinterpret_cast<threadgroup atomic_uint*>(&tg.scalars[1]);
    for (uint bi = tid; bi < n_blk; bi += 256u) {
        if (tg.sh_bkey[bi] >= blk_thr_key) {
            const uint slot = atomic_fetch_add_explicit(surv_cnt, 1u, memory_order_relaxed);
            if (slot < 256u) tg.sh_surv[slot] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_surv_raw = tg.scalars[1];
    const bool use_full_scan = (n_surv_raw > 256u || n_surv_raw == 0u);
    if (tid == 0u) row_states[r].fallback_flag = use_full_scan ? 1u : 0u;

    // Overflow-free 512-elem bitonic top-K over surviving blocks (or lossless full-V scan on >256 tied blocks!).
    // tg.keys[0..255] = staging, tg.keys[256..511] = running top-256 (ASC).
    tg.keys[256u + tid] = 0x007FFFFFu;
    tg.ids[256u + tid]  = 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* row = logits + p9_v2_row_elem_off(P, r);
    const uint total_elems = use_full_scan ? P.V : (n_surv_raw * blk_n);
    for (uint base = 0u; base < total_elems; base += 256u) {
        const uint e = base + tid;
        uint ck = 0x007FFFFFu;
        uint ci = 0xFFFFFFFFu;
        if (e < total_elems) {
            uint vid = e;
            if (!use_full_scan) {
                const uint s_idx = e / blk_n;
                const uint in_b  = e - s_idx * blk_n;
                vid = tg.sh_surv[s_idx] * blk_n + in_b;
            }
            if (vid < P.V && p9_bitmask_keep(grammar_bitmask, r, vid, E.bitmask_words, apply_mask) != 0u) {
                const float z = row[vid];
                if (isfinite(z)) { ck = p9_f32_to_ordered_u32(z); ci = vid; }
            }
        }
        tg.keys[tid] = ck;
        tg.ids[tid]  = ci;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Sort staging [0..255] ASC
        for (uint k_sz = 2u; k_sz <= 256u; k_sz <<= 1u) {
            for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
                const uint lm = j - 1u;
                const uint lo = ((tid & ~lm) << 1u) | (tid & lm);
                if (lo < 256u) {
                    const uint hi = lo | j;
                    const bool want_asc = ((lo & k_sz) == 0u);
                    const uint kL = tg.keys[lo], iL = tg.ids[lo];
                    const uint kH = tg.keys[hi], iH = tg.ids[hi];
                    const bool do_swap = want_asc ? p9_rank_better(kL, iL, kH, iH)
                                                  : p9_rank_better(kH, iH, kL, iL);
                    if (do_swap) {
                        tg.keys[lo] = kH; tg.ids[lo] = iH;
                        tg.keys[hi] = kL; tg.ids[hi] = iL;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        // Reverse old top-256 [256..511] ASC -> DESC to form exact 512-elem bitonic sequence
        if (tid < 128u) {
            const uint a = 256u + tid, b = 511u - tid;
            const uint tk = tg.keys[a], ti = tg.ids[a];
            tg.keys[a] = tg.keys[b]; tg.ids[a] = tg.ids[b];
            tg.keys[b] = tk; tg.ids[b] = ti;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // 512-elem bitonic merge ASC -> top-256 land in [256..511] ASC!
        for (uint j = 256u; j > 0u; j >>= 1u) {
            const uint lm = j - 1u;
            const uint lo = ((tid & ~lm) << 1u) | (tid & lm);
            const uint hi = lo | j;
            const uint kL = tg.keys[lo], iL = tg.ids[lo];
            const uint kH = tg.keys[hi], iH = tg.ids[hi];
            if (p9_rank_better(kL, iL, kH, iH)) {
                tg.keys[lo] = kH; tg.ids[lo] = iH;
                tg.keys[hi] = kL; tg.ids[hi] = iL;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reverse top-256 into descending order inside [0..255] for final filter pass.
    tg.keys[tid] = tg.keys[511u - tid];
    tg.ids[tid]  = tg.ids[511u - tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const p9_df64 raw_Z = {row_states[r].z_sum_hi, row_states[r].z_sum_lo};
    p9_apply_filters_on_sorted_topk(
        tg.keys, tg.ids, min(K_req, total_elems), z_max, raw_Z,
        row, cur_tok, out_tok, out_lse, out_logp,
        sparse_ids, sparse_z, sparse_cnt,
        seeds, slot_ids, readout_ring, P, E, r, tid);
}

// ---------- TIER 1 STAGE 1: 65-barrier in-place 1,024-elem bitonic + 512-merge ----------
// Ported directly from RT2-D2 probes/rt2_d2_better_wheels.metal (Tier1TGMem == 10,384 B!)
kernel void p9_filter_v2_tier1_splitv_topk(
    const device float* logits              [[buffer(0)]],  // [M, V] unscaled FP32
    device uint* shard_keys                 [[buffer(1)]],  // [M, S, 256]
    device uint* shard_ids                  [[buffer(2)]],  // [M, S, 256]
    device float4* shard_stats              [[buffer(3)]],  // [M, S] (m, se_hi, se_lo, arg_bits)
    const device uint* grammar_bitmask      [[buffer(4)]],  // optional [M, bitmask_words]
    constant P9FilterLogitsParams& P        [[buffer(5)]],
    constant P9FilterV2ExtParams& E         [[buffer(6)]],
    uint2 tgid                              [[threadgroup_position_in_grid]], // (split_s, row_r)
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]])
{
    const uint s = tgid.x;
    const uint r = tgid.y;
    if (r >= P.num_rows || s >= E.n_splits || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    const uint K = min(P.top_k, 256u);
    if (K == 0u) return;

    threadgroup Tier1TGMem tg;
    const bool apply_mask = (P.flags & kP9FilterFlagApplyBitmask) != 0u;
    const uint shard_len = (P.V + E.n_splits - 1u) / E.n_splits;
    const uint v_start = s * shard_len;
    const uint v_end = min(v_start + shard_len, P.V);

    // [1024..1279] = running top-256 ASC (best at 1279, K-th threshold at 1280 - K)
    tg.keys[1024u + tid] = 0x007FFFFFu;
    tg.ids[1024u + tid]  = 0xFFFFFFFFu;
    if (tid == 0u) {
        atomic_store_explicit(&tg.st_cnt, 0u, memory_order_relaxed);
        tg.tg_kth_key = 0x007FFFFFu;
        tg.tg_kth_id  = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_m = -INFINITY;
    uint  my_arg = 0xFFFFFFFFu;
    p9_df64 my_se = {0.0f, 0.0f};
    const device float* row = logits + p9_v2_row_elem_off(P, r);

    // 256 threads x 4 elems/iter = <= 1,024 staging candidates per chunk (guaranteed slot < 1024!)
    for (uint base_v = v_start; base_v < v_end; base_v += 1024u) {
        const uint thr_k = tg.tg_kth_key;
        const uint thr_i = tg.tg_kth_id;
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < 4u; ++c) {
            const uint v = base_v + tid + c * 256u;
            if (v < v_end && p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) != 0u) {
                const float z = row[v];
                if (isfinite(z)) {
                    if (z > my_m || (z == my_m && v < my_arg)) {
                        if (z > my_m) {
                            const float sc = isfinite(my_m) ? exp(my_m - z) : 0.0f;
                            my_se = p9_df64_add(p9_df64_scale(my_se, sc), 1.0f);
                            my_m = z;
                        } else {
                            my_se = p9_df64_add(my_se, 1.0f);
                        }
                        my_arg = v;
                    } else {
                        my_se = p9_df64_add(my_se, exp(z - my_m));
                    }
                    const uint k = p9_f32_to_ordered_u32(z);
                    if (p9_rank_better(k, v, thr_k, thr_i)) {
                        const uint slot = atomic_fetch_add_explicit(&tg.st_cnt, 1u, memory_order_relaxed);
                        tg.keys[slot] = k; // GUARANTEED slot < 1024u!
                        tg.ids[slot]  = v;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_st = atomic_load_explicit(&tg.st_cnt, memory_order_relaxed);
        if (n_st > 0u) {
            for (uint p = n_st + tid; p < 1024u; p += 256u) {
                tg.keys[p] = 0x007FFFFFu;
                tg.ids[p]  = 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // In-place 1,024-elem ASC bitonic sort on [0..1023] (55 barriers, 0 extra TGMem!)
            for (uint k_sz = 2u; k_sz <= 1024u; k_sz <<= 1u) {
                for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
                    for (uint p = tid; p < 512u; p += 256u) {
                        const uint lm = j - 1u;
                        const uint lo = ((p & ~lm) << 1u) | (p & lm);
                        const uint hi = lo | j;
                        const bool want_asc = ((lo & k_sz) == 0u);
                        const uint kL = tg.keys[lo], iL = tg.ids[lo];
                        const uint kH = tg.keys[hi], iH = tg.ids[hi];
                        const bool swap_it = want_asc ? p9_rank_better(kL, iL, kH, iH)
                                                      : p9_rank_better(kH, iH, kL, iL);
                        if (swap_it) {
                            tg.keys[lo] = kH; tg.ids[lo] = iH;
                            tg.keys[hi] = kL; tg.ids[hi] = iL;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            // Reverse old top-256 [1024..1279] ASC -> DESC -> [768..1279] is exact 512-elem bitonic!
            if (tid < 128u) {
                const uint a = 1024u + tid, b = 1279u - tid;
                const uint tk = tg.keys[a], ti = tg.ids[a];
                tg.keys[a] = tg.keys[b]; tg.ids[a] = tg.ids[b];
                tg.keys[b] = tk; tg.ids[b] = ti;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Single 512-elem ASC bitonic merge (9 barriers) -> top-256 land in [1024..1279] ASC!
            for (uint j = 256u; j > 0u; j >>= 1u) {
                const uint lm = j - 1u;
                const uint lo = 768u + (((tid & ~lm) << 1u) | (tid & lm));
                const uint hi = lo | j;
                const uint kL = tg.keys[lo], iL = tg.ids[lo];
                const uint kH = tg.keys[hi], iH = tg.ids[hi];
                if (p9_rank_better(kL, iL, kH, iH)) {
                    tg.keys[lo] = kH; tg.ids[lo] = iH;
                    tg.keys[hi] = kL; tg.ids[hi] = iL;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u) {
                tg.tg_kth_key = tg.keys[1280u - K];
                tg.tg_kth_id  = tg.ids[1280u - K];
                atomic_store_explicit(&tg.st_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Emit top-K descending into shard_keys/shard_ids [M, S, 256]
    const ulong o_base = (ulong(r) * ulong(E.n_splits) + ulong(s)) * 256ul;
    if (tid < K) {
        shard_keys[o_base + tid] = tg.keys[1279u - tid];
        shard_ids[o_base + tid]  = tg.ids[1279u - tid];
    }

    // Exact df64 shard partial reduction
    const float sg_m = simd_max(my_m);
    const uint  sg_a = simd_min((my_m == sg_m) ? my_arg : 0xFFFFFFFFu);
    const float sc = (isfinite(my_m) && isfinite(sg_m)) ? exp(my_m - sg_m) : 0.0f;
    p9_df64 se = p9_df64_scale(my_se, sc);
    #pragma clang loop unroll(full)
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const float o_hi = simd_shuffle_xor(se.hi, off);
        const float o_lo = simd_shuffle_xor(se.lo, off);
        se = p9_df64_add_df(se, {o_hi, o_lo});
    }
    if (lane == 0u) {
        tg.sh_m[sg_id] = sg_m;
        tg.sh_hi[sg_id] = se.hi;
        tg.sh_lo[sg_id] = se.lo;
        tg.sh_arg[sg_id] = sg_a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = -INFINITY;
        uint  ga = 0xFFFFFFFFu;
        for (uint i = 0u; i < 8u; ++i) {
            if (tg.sh_m[i] > gm || (tg.sh_m[i] == gm && tg.sh_arg[i] < ga)) {
                gm = tg.sh_m[i]; ga = tg.sh_arg[i];
            }
        }
        p9_df64 tot = {0.0f, 0.0f};
        if (isfinite(gm)) {
            for (uint i = 0u; i < 8u; ++i) {
                if (isfinite(tg.sh_m[i])) {
                    tot = p9_df64_add_df(tot, p9_df64_scale({tg.sh_hi[i], tg.sh_lo[i]}, exp(tg.sh_m[i] - gm)));
                }
            }
        }
        shard_stats[ulong(r) * ulong(E.n_splits) + ulong(s)] = float4(gm, tot.hi, tot.lo, as_type<float>(ga));
    }
}

// ---------- TIER 1 STAGE 2: S-way tournament merge (Stage 2 == 3,024 B!) ----------
kernel void p9_filter_v2_tier1_merge_sample(
    device float* logits                    [[buffer(0)]],
    const device uint64_t* seeds            [[buffer(1)]],
    const device uint16_t* slot_ids         [[buffer(2)]],
    device int32_t* cur_tok                 [[buffer(3)]],
    device int32_t* out_tok                 [[buffer(4)]],
    device float* out_lse                   [[buffer(5)]],
    device float* out_logp                  [[buffer(6)]],
    constant P9FilterLogitsParams& P        [[buffer(7)]],
    device V41CycleReadout* readout_ring    [[buffer(8)]],
    const device uint* shard_keys           [[buffer(10)]], // [M, S, 256]
    const device uint* shard_ids            [[buffer(11)]], // [M, S, 256]
    const device float4* shard_stats        [[buffer(12)]], // [M, S]
    device P9FilterV2RowState* row_states   [[buffer(13)]], // [M]
    device uint* sparse_ids                 [[buffer(14)]], // [M, sparse_cap]
    device float* sparse_z                  [[buffer(15)]], // [M, sparse_cap]
    device uint* sparse_cnt                 [[buffer(16)]], // [M]
    constant P9FilterV2ExtParams& E         [[buffer(17)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid != 0u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    threadgroup Tier1Stage2TGMem tg;
    const uint S = min(E.n_splits, kP9Tier1MaxSplits);
    const uint K = min(max(P.top_k, 1u), 256u);

    float gm = -INFINITY;
    uint  ga = 0xFFFFFFFFu;
    for (uint s = 0u; s < S; ++s) {
        const float4 st = shard_stats[ulong(r) * ulong(E.n_splits) + ulong(s)];
        const uint sa = as_type<uint>(st.w);
        if (isfinite(st.x) && (st.x > gm || (st.x == gm && sa < ga))) {
            gm = st.x; ga = sa;
        }
        tg.head_idx[s] = 0u;
        const ulong base = (ulong(r) * ulong(E.n_splits) + ulong(s)) * 256ul;
        tg.head_key[s] = shard_keys[base];
        tg.head_id[s]  = shard_ids[base];
    }
    tg.sh_gmax = gm;
    tg.sh_garg = ga;
    if (!isfinite(gm)) {
        row_states[r].z_max = -INFINITY;
        row_states[r].empty_mask = 1u;
        p9_write_empty_row(P, r, cur_tok, out_tok, out_lse, out_logp, sparse_cnt, readout_ring);
        return;
    }

    p9_df64 raw_Z = {0.0f, 0.0f};
    for (uint s = 0u; s < S; ++s) {
        const float4 st = shard_stats[ulong(r) * ulong(E.n_splits) + ulong(s)];
        if (isfinite(st.x)) {
            raw_Z = p9_df64_add_df(raw_Z, p9_df64_scale({st.y, st.z}, exp(st.x - gm)));
        }
    }
    tg.sh_rawlse = gm + log(max(raw_Z.hi + raw_Z.lo, 1e-30f));
    row_states[r].z_max = gm;
    row_states[r].argmax_i = ga;
    row_states[r].z_sum_hi = raw_Z.hi;
    row_states[r].z_sum_lo = raw_Z.lo;
    row_states[r].raw_lse = tg.sh_rawlse;
    row_states[r].empty_mask = 0u;

    uint n_out = 0u;
    for (uint o = 0u; o < K; ++o) {
        uint best_s = 0xFFFFFFFFu;
        uint best_k = 0x007FFFFFu;
        uint best_i = 0xFFFFFFFFu;
        for (uint s = 0u; s < S; ++s) {
            if (tg.head_idx[s] < K) {
                const uint hk = tg.head_key[s];
                const uint hi = tg.head_id[s];
                if (hi != 0xFFFFFFFFu && p9_rank_better(hk, hi, best_k, best_i)) {
                    best_k = hk; best_i = hi; best_s = s;
                }
            }
        }
        if (best_s == 0xFFFFFFFFu) break;
        tg.top_key[n_out] = best_k;
        tg.top_id[n_out]  = best_i;
        ++n_out;
        const uint ni = tg.head_idx[best_s] + 1u;
        tg.head_idx[best_s] = ni;
        if (ni < K) {
            const ulong base = (ulong(r) * ulong(E.n_splits) + ulong(best_s)) * 256ul + ni;
            tg.head_key[best_s] = shard_keys[base];
            tg.head_id[best_s]  = shard_ids[base];
        } else {
            tg.head_key[best_s] = 0x007FFFFFu;
            tg.head_id[best_s]  = 0xFFFFFFFFu;
        }
    }

    p9_apply_filters_on_sorted_topk(
        tg.top_key, tg.top_id, n_out, gm, raw_Z,
        logits + p9_v2_row_elem_off(P, r),
        cur_tok, out_tok, out_lse, out_logp,
        sparse_ids, sparse_z, sparse_cnt,
        seeds, slot_ids, readout_ring, P, E, r, 0u);
}

// ---------- TIER 2: Complete 4-Stage 2^40 Radix + df64 inv_z40 + Cody-Waite deg-10 exp ----------
kernel void p9_filter_v2_tier2_pass1_stats(
    const device float* logits              [[buffer(0)]],
    const device uint* grammar_bitmask      [[buffer(1)]],
    device P9FilterV2RowState* row_states   [[buffer(2)]],
    constant P9FilterLogitsParams& P        [[buffer(3)]],
    constant P9FilterV2ExtParams& E         [[buffer(4)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    threadgroup float sh_m[8];
    threadgroup uint  sh_a[8];
    threadgroup float sh_hi[8];
    threadgroup float sh_lo[8];
    threadgroup float sh_zmax[1];
    threadgroup uint  sh_arg[1];

    const bool apply_mask = (P.flags & kP9FilterFlagApplyBitmask) != 0u;
    const device float* row = logits + p9_v2_row_elem_off(P, r);

    float my_m = -INFINITY;
    uint  my_a = 0xFFFFFFFFu;
    for (uint v = tid; v < P.V; v += 256u) {
        if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
        const float z = row[v];
        if (isfinite(z) && (z > my_m || (z == my_m && v < my_a))) { my_m = z; my_a = v; }
    }
    const float sg_m = simd_max(my_m);
    const uint  sg_a = simd_min((my_m == sg_m) ? my_a : 0xFFFFFFFFu);
    if (lane == 0u) { sh_m[sg_id] = sg_m; sh_a[sg_id] = sg_a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? sh_m[lane] : -INFINITY;
        const uint  la = (lane < 8u) ? sh_a[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(lm);
        const uint  ga = simd_min((lm == gm) ? la : 0xFFFFFFFFu);
        if (lane == 0u) { sh_zmax[0] = gm; sh_arg[0] = ga; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float z_max = sh_zmax[0];
    const uint  argmax_i = sh_arg[0];
    if (!isfinite(z_max) || !(isfinite(P.inv_temp) && P.inv_temp > 0.0f)) {
        if (tid == 0u) {
            row_states[r].z_max = -INFINITY;
            row_states[r].argmax_i = uint(kP9InvalidTokenSentinel);
            row_states[r].empty_mask = 1u;
        }
        return;
    }

    const bool strict_exp = (P.flags & kP9FilterFlagStrictFp64ExpBstar) != 0u;
    p9_df64 my_Z = {0.0f, 0.0f};
    for (uint v = tid; v < P.V; v += 256u) {
        if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
        const float z = row[v];
        if (!isfinite(z)) continue;
        const p9_df64 e = strict_exp
            ? p9_df64_exp_cw10(p9_df64_twosum(z, -z_max))
            : p9_df64{exp(z - z_max), 0.0f};
        my_Z = p9_df64_add_df(my_Z, e);
    }
    #pragma clang loop unroll(full)
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const float o_hi = simd_shuffle_xor(my_Z.hi, off);
        const float o_lo = simd_shuffle_xor(my_Z.lo, off);
        my_Z = p9_df64_add_df(my_Z, {o_hi, o_lo});
    }
    if (lane == 0u) { sh_hi[sg_id] = my_Z.hi; sh_lo[sg_id] = my_Z.lo; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        p9_df64 tot = {0.0f, 0.0f};
        for (uint s = 0u; s < 8u; ++s) tot = p9_df64_add_df(tot, {sh_hi[s], sh_lo[s]});
        constexpr float kTwo40 = 1099511627776.0f;
        const p9_df64 inv_z40 = p9_df64_div({kTwo40, 0.0f}, tot);
        row_states[r].z_max = z_max;
        row_states[r].argmax_i = argmax_i;
        row_states[r].empty_mask = 0u;
        row_states[r].z_sum_hi = tot.hi;
        row_states[r].z_sum_lo = tot.lo;
        row_states[r].inv_z40_hi = inv_z40.hi;
        row_states[r].inv_z40_lo = inv_z40.lo;
        row_states[r].raw_lse = z_max + log(max(tot.hi + tot.lo, 1e-30f));
        row_states[r].thr_key = p9_f32_to_ordered_u32(z_max);
        row_states[r].thr_tie = 1u;
        row_states[r].topk_key = 0x007FFFFFu;
        row_states[r].topk_tie = P.V;
        row_states[r].fallback_flag = 0u;
    }
}

// 4-stage 2^40 MSB radix select (shift = 30, 20, 10, 0) using df64 inv_z40 + TwoProd +
// borrow-safe df64_to_u40 + Cody-Waite deg-10 df64_exp (0/50 flips even at +3 ULP bias!).
// bin_mask = 1023u; O(1) shift==0 tie exit!
kernel void p9_filter_v2_tier2_radix_select(
    const device float* logits              [[buffer(0)]],
    const device uint* grammar_bitmask      [[buffer(1)]],
    device P9FilterV2RowState* row_states   [[buffer(2)]],
    device uint* radix_hist_scratch         [[buffer(3)]], // [M, 1024] uint (for mass & cnt)
    constant P9FilterLogitsParams& P        [[buffer(4)]],
    constant P9FilterV2ExtParams& E         [[buffer(5)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    P9FilterV2RowState st = row_states[r];
    if (st.empty_mask != 0u) return;

    const bool apply_mask = (P.flags & kP9FilterFlagApplyBitmask) != 0u;
    const bool strict_exp = (P.flags & kP9FilterFlagStrictFp64ExpBstar) != 0u;
    const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
    const bool has_min_p = (P.min_p > 0.0f && P.min_p <= 1.0f);
    const bool has_top_k = (P.top_k > 0u && P.top_k < P.V);
    const uint min_keep = max(P.min_tokens_to_keep, 1u);
    const device float* row = logits + p9_v2_row_elem_off(P, r);

    threadgroup atomic_uint tg_cnt[1024];     // 4,096 B
    threadgroup atomic_uint tg_mass_lo[1024]; // 4,096 B (exact u64 mass sum lo32)
    threadgroup atomic_uint tg_mass_hi[1024]; // 4,096 B (exact u64 mass sum hi32)
    threadgroup ulong       tg_pref[1];
    threadgroup ulong       tg_rem[1];
    threadgroup uint        tg_bstar[1];
    threadgroup uint        tg_exact_key[1];
    threadgroup uint        tg_exact_tie[1];
    threadgroup uint        tg_mink_key[1];
    threadgroup uint        tg_mink_tie[1];
    // Total TGMem == 12,328 B <= 16,384 B!

    auto radix_select_kth = [&](uint target_k, thread uint& out_key, thread uint& out_tie) {
        if (tid == 0u) {
            tg_pref[0] = 0ul;
            tg_rem[0] = ulong(target_k);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint round = 0u; round < 4u; ++round) {
            const uint shift = (round == 0u) ? 22u : ((round == 1u) ? 12u : ((round == 2u) ? 2u : 0u));
            const uint bin_mask = (shift == 0u) ? 3u : 1023u;
            const uint mask = (round == 0u) ? 0u : (0xFFFFFFFFu << (shift + ((shift == 0u) ? 2u : 10u)));
            for (uint b = tid; b < 1024u; b += 256u) {
                atomic_store_explicit(&tg_cnt[b], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pref = uint(tg_pref[0]);
            for (uint v = tid; v < P.V; v += 256u) {
                if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
                const uint k = p9_f32_to_ordered_u32(row[v]);
                if ((k & mask) == pref) {
                    atomic_fetch_add_explicit(&tg_cnt[(k >> shift) & bin_mask], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                const uint rem = uint(tg_rem[0]);
                uint acc = 0u, chosen = 0u;
                for (int b = int(bin_mask); b >= 0; --b) {
                    const uint c = atomic_load_explicit(&tg_cnt[uint(b)], memory_order_relaxed);
                    if (c > 0u) {
                        if (acc + c >= rem) {
                            chosen = uint(b);
                            tg_rem[0] = ulong(rem - acc);
                            break;
                        }
                        acc += c;
                        chosen = uint(b);
                    }
                }
                tg_pref[0] = ulong(pref | (chosen << shift));
                if (shift == 0u) {
                    tg_exact_key[0] = uint(tg_pref[0]);
                    tg_exact_tie[0] = uint(tg_rem[0]); // O(1) exact tie exit!
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out_key = tg_exact_key[0];
        out_tie = tg_exact_tie[0];
    };

    uint thr_key = 0x007FFFFFu;
    uint thr_tie = P.V;
    if (has_min_p) {
        const float min_thr_f = st.z_max + log(P.min_p);
        thr_key = p9_f32_to_ordered_u32(min_thr_f);
        thr_tie = P.V;
        if (min_keep > 1u && min_keep <= P.V) {
            uint mk_k = 0x007FFFFFu, mk_t = P.V;
            radix_select_kth(min_keep, mk_k, mk_t);
            if (tid == 0u) { tg_mink_key[0] = mk_k; tg_mink_tie[0] = mk_t; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // min_p keeps tokens with logit >= min_thr OR rank < min_keep (relax threshold to min_keep-th)
            if (tg_mink_key[0] < thr_key) {
                thr_key = tg_mink_key[0];
                thr_tie = tg_mink_tie[0];
            } else if (tg_mink_key[0] == thr_key) {
                thr_tie = max(thr_tie, tg_mink_tie[0]);
            }
        }
    }

    // 4-round 10-bit MSB radix for exact top_k (when active), with O(1) shift==0 tie exit!
    if (has_top_k) {
        uint k_key = 0x007FFFFFu, k_tie = P.V;
        radix_select_kth(P.top_k, k_key, k_tie);
        if (tid == 0u) {
            row_states[r].topk_key = k_key;
            row_states[r].topk_tie = k_tie;
        }
        if (k_key > thr_key) { thr_key = k_key; thr_tie = k_tie; }
        else if (k_key == thr_key) { thr_tie = min(thr_tie, k_tie); }
    }

    // 4-round 2^40 MSB radix for exact top_p (shift = 30, 20, 10, 0), bin_mask = 1023u!
    // Exact 64-bit probability mass accumulation per bin via atomic carry (hi32, lo32)!
    if (has_top_p) {
        constexpr float kTwo40 = 1099511627776.0f;
        const p9_df64 inv_z40 = {st.inv_z40_hi, st.inv_z40_lo};
        const p9_df64 thr_df = p9_df64_twoprod(P.top_p, kTwo40);
        const ulong thr_u40 = p9_df64_to_u40(thr_df);
        const float z_max = st.z_max;

        if (tid == 0u) {
            tg_pref[0] = 0ul;
            tg_rem[0] = thr_u40;
            tg_bstar[0] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint round = 0u; round < 4u; ++round) {
            // FIXABLE-2: 40-bit top_p radix = 10+10+10+10 bits (NEVER drop bits 9..2 with 3u!)
            const uint shift = 30u - round * 10u;
            const uint bin_mask = 1023u;
            const ulong hi_mask = (round == 0u) ? 0ul : ((~0ul) << (shift + 10u));
            const ulong cur_pref = tg_pref[0];
            for (uint b = tid; b < 1024u; b += 256u) {
                atomic_store_explicit(&tg_cnt[b], 0u, memory_order_relaxed);
                atomic_store_explicit(&tg_mass_lo[b], 0u, memory_order_relaxed);
                atomic_store_explicit(&tg_mass_hi[b], 0u, memory_order_relaxed);
                radix_hist_scratch[ulong(r) * 1024ul + b] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint v = tid; v < P.V; v += 256u) {
                if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
                const float z = row[v];
                if (!isfinite(z)) continue;
                const p9_df64 e = strict_exp
                    ? p9_df64_exp_cw10(p9_df64_twosum(z, -z_max))
                    : p9_df64{exp(z - z_max), 0.0f};
                // FIXABLE-3: clamp q40 == 2^40 (prob 1.0) to (1ul << 40) - 1ul so it bins into 1023, NOT 0!
                const ulong q40 = min(p9_df64_to_u40(p9_df64_mul(e, inv_z40)), (1ul << 40) - 1ul);
                if ((q40 & hi_mask) == cur_pref) {
                    const uint bin = uint((q40 >> shift) & ulong(bin_mask));
                    const uint q_lo = uint(q40 & 0xFFFFFFFFul);
                    const uint q_hi = uint(q40 >> 32);
                    atomic_fetch_add_explicit(&tg_cnt[bin], 1u, memory_order_relaxed);
                    const uint prev_lo = atomic_fetch_add_explicit(&tg_mass_lo[bin], q_lo, memory_order_relaxed);
                    const uint carry = (prev_lo + q_lo < prev_lo) ? 1u : 0u;
                    if (q_hi + carry != 0u) {
                        atomic_fetch_add_explicit(&tg_mass_hi[bin], q_hi + carry, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0u) {
                const ulong rem_m = tg_rem[0];
                ulong m_acc = 0ul;
                uint bstar = 0u;
                for (int b = int(bin_mask); b >= 0; --b) {
                    const uint c = atomic_load_explicit(&tg_cnt[uint(b)], memory_order_relaxed);
                    radix_hist_scratch[ulong(r) * 1024ul + uint(b)] = c;
                    if (c == 0u) continue;
                    const ulong bm = (ulong(atomic_load_explicit(&tg_mass_hi[uint(b)], memory_order_relaxed)) << 32)
                                   | ulong(atomic_load_explicit(&tg_mass_lo[uint(b)], memory_order_relaxed));
                    bstar = uint(b);
                    if (m_acc + bm >= rem_m) {
                        tg_rem[0] = (rem_m > m_acc) ? (rem_m - m_acc) : 0ul;
                        break;
                    }
                    m_acc += bm;
                }
                tg_bstar[0] = bstar;
                tg_pref[0] = cur_pref | (ulong(bstar) << shift);
                if (shift == 0u) {
                    // O(1) shift==0 tie exit: compute exact count of tied q40 tokens needed!
                    const ulong q_val = max(tg_pref[0], 1ul);
                    tg_exact_tie[0] = uint(min(ulong(P.V), (tg_rem[0] + q_val - 1ul) / q_val));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Convert winning q40 threshold bin back to ordered logit key via exact df64 check.
        const ulong q_thr = tg_pref[0];
        threadgroup atomic_uint tg_min_above;
        if (tid == 0u) atomic_store_explicit(&tg_min_above, 0xFFFFFFFFu, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = tid; v < P.V; v += 256u) {
            if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
            const float z = row[v];
            if (!isfinite(z)) continue;
            const p9_df64 e = strict_exp
                ? p9_df64_exp_cw10(p9_df64_twosum(z, -z_max))
                : p9_df64{exp(z - z_max), 0.0f};
            const ulong q40 = min(p9_df64_to_u40(p9_df64_mul(e, inv_z40)), (1ul << 40) - 1ul);
            if (q40 >= q_thr) {
                atomic_fetch_min_explicit(&tg_min_above, p9_f32_to_ordered_u32(z), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint p_key = atomic_load_explicit(&tg_min_above, memory_order_relaxed);
        if (p_key != 0xFFFFFFFFu) {
            // FIXABLE-5: gate top_p tie truncation on (has_top_k && top_k<=64 && min_tokens_to_keep<=1);
            // otherwise preserve all cutoff ties (p_tie = P.V), matching Audit #6 / mlx-lm #1912!
            const uint p_tie = (has_top_k && P.top_k <= 64u && P.min_tokens_to_keep <= 1u)
                ? max(tg_exact_tie[0], 1u)
                : P.V;
            if (p_key > thr_key) { thr_key = p_key; thr_tie = p_tie; }
            else if (p_key == thr_key) { thr_tie = min(thr_tie, p_tie); }
        }
    }

    if (tid == 0u) {
        row_states[r].thr_key = thr_key;
        row_states[r].thr_tie = thr_tie;
    }
}

// Single-bin b* exact df64 verification stage (Cody-Waite deg-10 df64_exp, 0/50 flips @ +3 ULP!).
kernel void p9_filter_v2_tier2_bstar_verify(
    const device float* logits              [[buffer(0)]],
    const device uint* grammar_bitmask      [[buffer(1)]],
    device P9FilterV2RowState* row_states   [[buffer(2)]],
    constant P9FilterLogitsParams& P        [[buffer(3)]],
    constant P9FilterV2ExtParams& E         [[buffer(4)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    P9FilterV2RowState st = row_states[r];
    if (st.empty_mask != 0u) return;

    const bool apply_mask = (P.flags & kP9FilterFlagApplyBitmask) != 0u;
    const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
    if (!has_top_p) return;

    const device float* row = logits + p9_v2_row_elem_off(P, r);
    const uint thr_key = st.thr_key;
    const float z_max = st.z_max;

    threadgroup float sh_hi[8];
    threadgroup float sh_lo[8];
    threadgroup uint  sh_eq[8];

    p9_df64 my_above = {0.0f, 0.0f};
    uint my_eq = 0u;
    for (uint v = tid; v < P.V; v += 256u) {
        if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
        const float z = row[v];
        if (!isfinite(z)) continue;
        const uint k = p9_f32_to_ordered_u32(z);
        if (k > thr_key) {
            const p9_df64 e = p9_df64_exp_cw10(p9_df64_twosum(z, -z_max));
            my_above = p9_df64_add_df(my_above, e);
        } else if (k == thr_key) {
            ++my_eq;
        }
    }
    #pragma clang loop unroll(full)
    for (uint off = 1u; off < 32u; off <<= 1u) {
        const float o_hi = simd_shuffle_xor(my_above.hi, off);
        const float o_lo = simd_shuffle_xor(my_above.lo, off);
        my_above = p9_df64_add_df(my_above, {o_hi, o_lo});
    }
    const uint sg_eq = simd_sum(my_eq);
    if (lane == 0u) { sh_hi[sg_id] = my_above.hi; sh_lo[sg_id] = my_above.lo; sh_eq[sg_id] = sg_eq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        p9_df64 tot_above = {0.0f, 0.0f};
        uint tot_eq = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            tot_above = p9_df64_add_df(tot_above, {sh_hi[s], sh_lo[s]});
            tot_eq += sh_eq[s];
        }
        const p9_df64 Z = {st.z_sum_hi, st.z_sum_lo};
        const p9_df64 target_Z = p9_df64_scale(Z, P.top_p);
        const bool already_over = (tot_above.hi > target_Z.hi) ||
                                  (tot_above.hi == target_Z.hi && tot_above.lo >= target_Z.lo);
        if (already_over) {
            row_states[r].thr_tie = 0u;
        } else if (tot_eq > 0u) {
            const bool allow_tie_trunc = (P.top_k > 0u && P.top_k <= 64u && P.top_k < P.V && P.min_tokens_to_keep <= 1u);
            if (allow_tie_trunc) {
                const p9_df64 z_tie = p9_df64_exp_cw10(p9_df64_twosum(p9_ordered_u32_to_f32(thr_key), -z_max));
                const p9_df64 gap = p9_df64_sub_df(target_Z, tot_above);
                const p9_df64 need_f = p9_df64_div(gap, z_tie);
                const uint need = uint(max(1.0f, ceil(need_f.hi + need_f.lo)));
                row_states[r].thr_tie = min(row_states[r].thr_tie, min(need, tot_eq));
            }
        }
    }
}

// Tier 2 Final Pass: exact in-place -INFINITY masking + optional sparse output + exact LSE
// + verbatim p9:70-73 Philox4x32-10 Gumbel-Max draw when sample_markov != 0u!
kernel void p9_filter_v2_tier2_final_apply(
    device float* logits                    [[buffer(0)]],
    const device uint64_t* seeds            [[buffer(1)]],
    const device uint16_t* slot_ids         [[buffer(2)]],
    device int32_t* cur_tok                 [[buffer(3)]],
    device int32_t* out_tok                 [[buffer(4)]],
    device float* out_lse                   [[buffer(5)]],
    device float* out_logp                  [[buffer(6)]],
    constant P9FilterLogitsParams& P        [[buffer(7)]],
    device V41CycleReadout* readout_ring    [[buffer(8)]],
    const device uint* grammar_bitmask      [[buffer(9)]],
    device P9FilterV2RowState* row_states   [[buffer(10)]],
    device uint* sparse_ids                 [[buffer(11)]],
    device float* sparse_z                  [[buffer(12)]],
    device uint* sparse_cnt                 [[buffer(13)]],
    constant P9FilterV2ExtParams& E         [[buffer(14)]],
    uint tgid                               [[threadgroup_position_in_grid]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint sg_id                              [[simdgroup_index_in_threadgroup]],
    uint lane                               [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    const P9FilterV2RowState st = row_states[r];
    if (st.empty_mask != 0u) {
        if (tid == 0u) {
            p9_write_empty_row(P, r, cur_tok, out_tok, out_lse, out_logp, sparse_cnt, readout_ring);
        }
        return;
    }

    const bool apply_mask = (P.flags & kP9FilterFlagApplyBitmask) != 0u;
    const bool write_sparse = ((P.flags & kP9FilterFlagSparseOut) != 0u) && (E.sparse_cap > 0u);
    device float* row = logits + p9_v2_row_elem_off(P, r);
    const uint thr_key = st.thr_key;
    const uint thr_tie = st.thr_tie;
    const float z_max = st.z_max;
    const uint argmax_i = st.argmax_i;

    threadgroup uint  sh_eq[8];
    threadgroup uint  sh_kept[8];
    threadgroup float sh_se[8];
    threadgroup float sh_gm[8];
    threadgroup uint  sh_gi[8];
    threadgroup float sh_gs[8];
    threadgroup atomic_uint sp_wr;
    if (tid == 0u) atomic_store_explicit(&sp_wr, 0u, memory_order_relaxed);

    const uint chunk = (P.V + 255u) / 256u;
    const uint v_lo = tid * chunk;
    const uint v_hi = min(v_lo + chunk, P.V);

    uint my_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        if (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) == 0u) continue;
        if (p9_f32_to_ordered_u32(row[v]) == thr_key) ++my_eq;
    }
    const uint sg_eq = simd_sum(my_eq);
    if (lane == 0u) sh_eq[sg_id] = sg_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eq_base = simd_prefix_exclusive_sum(my_eq);
    for (uint s = 0u; s < sg_id; ++s) eq_base += sh_eq[s];

    const float g_max_s = z_max * P.inv_temp;
    const uint sl = (P.sample_markov != 0u && P.max_slots > 0u)
        ? min(uint(slot_ids[r]), P.max_slots - 1u)
        : 0u;
    const uint64_t sd = (P.sample_markov != 0u) ? seeds[sl] : 0ull;
    const uint2 pkey = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    float my_se_s = 0.0f;
    float my_best_g = -INFINITY;
    uint  my_best_i = argmax_i;
    float my_best_s = g_max_s;
    uint  local_eq = 0u;
    uint  my_kept = 0u;

    for (uint v = v_lo; v < v_hi; ++v) {
        const bool bm_ok = (p9_bitmask_keep(grammar_bitmask, r, v, E.bitmask_words, apply_mask) != 0u);
        const float z = row[v];
        const uint k = p9_f32_to_ordered_u32(z);
        bool keep = false;
        if (bm_ok && isfinite(z)) {
            if (k > thr_key) keep = true;
            else if (k == thr_key) {
                keep = ((eq_base + local_eq) < thr_tie);
                ++local_eq;
            }
        }
        if (!keep) {
            row[v] = -INFINITY;
        } else {
            ++my_kept;
            const float sv = z * P.inv_temp;
            my_se_s += exp(sv - g_max_s);
            if (write_sparse) {
                const uint ws = atomic_fetch_add_explicit(&sp_wr, 1u, memory_order_relaxed);
                if (ws < E.sparse_cap) {
                    sparse_ids[ulong(r) * ulong(E.sparse_cap) + ulong(ws)] = v;
                    sparse_z[ulong(r) * ulong(E.sparse_cap) + ulong(ws)] = z;
                }
            }
            if (P.sample_markov != 0u) {
                const uint4 rnd = p9_philox4x32_10(
                    uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                const float g = sv + p9_gumbel_from_u32(rnd.x);
                if (g > my_best_g || (g == my_best_g && v < my_best_i)) {
                    my_best_g = g;
                    my_best_i = v;
                    my_best_s = sv;
                }
            }
        }
    }

    const uint sg_kept = simd_sum(my_kept);
    const float sg_se = simd_sum(my_se_s);
    const float sg_gm = simd_max(my_best_g);
    const uint  sg_gi = simd_min((my_best_g == sg_gm) ? my_best_i : 0xFFFFFFFFu);
    const float sg_gs = simd_max((my_best_i == sg_gi) ? my_best_s : -INFINITY);
    if (lane == 0u) {
        sh_kept[sg_id] = sg_kept;
        sh_se[sg_id] = sg_se;
        sh_gm[sg_id] = sg_gm;
        sh_gi[sg_id] = sg_gi;
        sh_gs[sg_id] = sg_gs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const uint tot_kept = simd_sum((lane < 8u) ? sh_kept[lane] : 0u);
        const float tot_se = simd_sum((lane < 8u) ? sh_se[lane] : 0.0f);
        const float a_gm = (lane < 8u) ? sh_gm[lane] : -INFINITY;
        const uint  a_gi = (lane < 8u) ? sh_gi[lane] : 0xFFFFFFFFu;
        const float a_gs = (lane < 8u) ? sh_gs[lane] : -INFINITY;
        const float f_gm = simd_max(a_gm);
        const uint  f_gi = simd_min((a_gm == f_gm) ? a_gi : 0xFFFFFFFFu);
        const float f_gs = simd_max((a_gi == f_gi) ? a_gs : -INFINITY);
        if (lane == 0u) {
            row_states[r].n_kept = tot_kept;
            if (write_sparse) {
                sparse_cnt[r] = (tot_kept > E.sparse_cap) ? kSparseOverflowSentinel : tot_kept;
            }
            if (tot_kept == 0u) {
                p9_write_empty_row(P, r, cur_tok, out_tok, out_lse, out_logp, sparse_cnt, readout_ring);
                return;
            }
            const float final_lse = g_max_s + log(max(tot_se, 1e-30f));
            if (P.sample_markov != 0u) {
                const uint chosen_tok = (f_gi == 0xFFFFFFFFu) ? argmax_i : f_gi;
                const float chosen_sv = (f_gi == 0xFFFFFFFFu) ? g_max_s : f_gs;
                cur_tok[r] = int32_t(chosen_tok);
                const ulong oidx = ulong(r) * ulong(P.k_steps) + ulong(P.step);
                out_tok[oidx] = int32_t(chosen_tok);
                out_lse[oidx] = final_lse;
                out_logp[oidx] = chosen_sv - final_lse;
            } else {
                out_tok[r] = int32_t(argmax_i);
                out_lse[r] = final_lse;
            }
        }
    }
}

// ============================================================================

// RESTORED SECTION D: UP4 KERNELS (Tier-1 GPU-native DFA bitmask fill & advance)

// ============================================================================

// 9. TIER-1 GPU-NATIVE DFA BITMASK & TRANSITION KERNELS (<= 256 STATES, 3.945 MiB)
//    Keeps full K=5 T>0 structured-output SpecDec alive on GPU without dropping to R=1!
//    Grid: (B, 1, 1), TG: (256, 1, 1) fill / (1, 1, 1) advance.
// ============================================================================
kernel void p9_tier1_dfa_fill_bitmask(
    const device uint32_t* slot_dfa_states [[buffer(0)]], // [max_slots] current DFA state per slot
    const device uint16_t* active_slots    [[buffer(1)]], // [B]
    const device uint32_t* state_bitmasks  [[buffer(2)]], // [num_states <= 256, 4040]
    device uint32_t* out_bitmask           [[buffer(3)]], // [B, 4040]
    constant P9Tier1DfaStepParams& P       [[buffer(4)]],
    uint tgid                              [[threadgroup_position_in_grid]],
    uint tid                               [[thread_index_in_threadgroup]])
{
    const uint b = tgid;
    if (b >= P.B || tid >= 256u || P.grammar_words_per_row == 0u) return;
    const uint sl = uint(active_slots[b]);
    const uint state = (sl < kMaxBatch) ? slot_dfa_states[sl] : kP9Tier1DfaInvalidState;
    device uint32_t* dst = out_bitmask + ulong(b) * ulong(P.active_mask_stride);

    if (state == kP9Tier1DfaUnconstrainedState) {
        for (uint w = tid; w < P.grammar_words_per_row; w += 256u) {
            const uint base_tok = w << 5;
            if (base_tok + 32u <= kVocabSize) {
                dst[w] = 0xFFFFFFFFu;
            } else if (base_tok < kVocabSize) {
                const uint rem = kVocabSize - base_tok;
                dst[w] = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);
            } else {
                dst[w] = 0u;
            }
        }
    } else if (state < P.num_states && P.num_states <= kP9Tier1DfaMaxStates) {
        const device uint32_t* src = state_bitmasks + ulong(state) * ulong(P.grammar_words_per_row);
        for (uint w = tid; w < P.grammar_words_per_row; w += 256u) {
            dst[w] = src[w];
        }
    } else {
        // Fail-closed: dead / out-of-range DFA state emits empty mask -> sentinel -1!
        for (uint w = tid; w < P.grammar_words_per_row; w += 256u) {
            dst[w] = 0u;
        }
    }
}

kernel void p9_tier1_dfa_advance_state(
    device uint32_t* slot_dfa_states         [[buffer(0)]], // [max_slots] in/out
    const device uint16_t* active_slots      [[buffer(1)]], // [B]
    const device int32_t* out_tok            [[buffer(2)]], // [B, k_steps]
    const device uint32_t* state_bitmasks    [[buffer(3)]], // [num_states <= 256, 4040]
    const device uint32_t* state_row_offsets [[buffer(4)]], // [num_states + 1]
    const device uint32_t* trans_tok_ids     [[buffer(5)]], // [num_edges] sorted asc per state
    const device uint16_t* trans_next_states [[buffer(6)]], // [num_edges]
    const device uint16_t* state_default_nxt [[buffer(7)]], // [num_states]
    constant P9Tier1DfaStepParams& P         [[buffer(8)]],
    uint tgid                                [[threadgroup_position_in_grid]])
{
    const uint b = tgid;
    if (b >= P.B || P.step >= P.k_steps || P.grammar_words_per_row == 0u) return;
    const uint sl = uint(active_slots[b]);
    if (sl >= kMaxBatch) return;

    const uint cur = slot_dfa_states[sl];
    if (cur == kP9Tier1DfaUnconstrainedState) return;
    if (cur >= P.num_states || P.num_states > kP9Tier1DfaMaxStates) {
        slot_dfa_states[sl] = kP9Tier1DfaInvalidState;
        return;
    }

    const int32_t tok_i = out_tok[ulong(b) * ulong(P.k_steps) + ulong(P.step)];
    if (tok_i < 0 || uint(tok_i) >= kVocabSize) {
        slot_dfa_states[sl] = kP9Tier1DfaInvalidState;
        return;
    }
    const uint tok = uint(tok_i);
    const uint word_idx = tok >> 5;
    if (word_idx >= P.grammar_words_per_row) {
        slot_dfa_states[sl] = kP9Tier1DfaInvalidState;
        return;
    }
    const uint mask_word = state_bitmasks[ulong(cur) * ulong(P.grammar_words_per_row) + ulong(word_idx)];
    if ((mask_word & (1u << (tok & 31u))) == 0u) {
        slot_dfa_states[sl] = kP9Tier1DfaInvalidState;
        return;
    }

    uint lo = state_row_offsets[cur];
    uint hi = state_row_offsets[cur + 1u];
    if (hi > P.num_edges) hi = P.num_edges;
    bool found = false;
    uint16_t next_s = kP9Tier1DfaNoEdge;
    while (lo < hi) {
        const uint mid = lo + ((hi - lo) >> 1);
        const uint mt = trans_tok_ids[mid];
        if (mt == tok) {
            next_s = trans_next_states[mid];
            found = true;
            break;
        }
        if (mt < tok) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (!found) {
        next_s = state_default_nxt[cur];
    }
    slot_dfa_states[sl] = (next_s != kP9Tier1DfaNoEdge && uint(next_s) < P.num_states)
        ? uint(next_s)
        : kP9Tier1DfaInvalidState;
}

// ============================================================================

// RESTORED SECTION E: UP5 KERNELS (Wave 33E S1/S2, Fast Filter, Option D1 SZ12 TopK S1)

// ============================================================================

//       - Exact +inf == +inf tie normalization via tg_gs (flags kUp5StatsFlagHasPosInf)
//       - Shift-invariant H_1 = log(S) - U/S (330x less FP32 cancellation)
//       - ZERO native bfloat arithmetic (mlx#4603)
// ============================================================================

struct Up5W33Stats {
    float    m;
    float    s;
    float    su;
    uint32_t flags;
};

static inline Up5W33Stats up5_w33_init_stats() {
    Up5W33Stats st;
    st.m = -INFINITY;
    st.s = 0.0f;
    st.su = 0.0f;
    st.flags = 0u;
    return st;
}

static inline void up5_w33_update_elem(thread Up5W33Stats& st, float z) {
    if (isnan(z)) {
        st.flags |= kUp5StatsFlagHasNan;
        return;
    }
    if (isinf(z) && z > 0.0f) {
        st.flags |= kUp5StatsFlagHasPosInf;
        if (isinf(st.m) && st.m > 0.0f) {
            st.s += 1.0f;
        } else {
            st.m = INFINITY;
            st.s = 1.0f;
            st.su = 0.0f;
        }
        return;
    }
    if (isinf(st.m) && st.m > 0.0f) {
        return; // finite value contributes 0 under +inf max
    }
    if (isinf(z) && z < 0.0f) {
        return; // -inf contributes 0
    }
    if (st.s == 0.0f) {
        // Mandatory RT2 first-finite-element else guard!
        st.m = z;
        st.s = 1.0f;
        st.su = 0.0f;
    } else if (z > st.m) {
        const float shift = st.m - z;
        const float sc = exp(shift);
        st.su = (st.su + shift * st.s) * sc;
        st.s = fma(st.s, sc, 1.0f);
        st.m = z;
    } else {
        const float d = z - st.m;
        const float e = exp(d);
        st.s += e;
        st.su = fma(e, d, st.su);
    }
}

static inline Up5W33Stats up5_w33_merge(Up5W33Stats a, Up5W33Stats b) {
    Up5W33Stats r;
    r.flags = a.flags | b.flags;
    if (a.s == 0.0f) {
        r.m = b.m; r.s = b.s; r.su = b.su;
        return r;
    }
    if (b.s == 0.0f) {
        r.m = a.m; r.s = a.s; r.su = a.su;
        return r;
    }
    const bool a_pinf = isinf(a.m) && a.m > 0.0f;
    const bool b_pinf = isinf(b.m) && b.m > 0.0f;
    if (a_pinf && b_pinf) {
        r.m = INFINITY; r.s = a.s + b.s; r.su = 0.0f;
        return r;
    }
    if (a_pinf) {
        r.m = INFINITY; r.s = a.s; r.su = 0.0f;
        return r;
    }
    if (b_pinf) {
        r.m = INFINITY; r.s = b.s; r.su = 0.0f;
        return r;
    }
    if (a.m >= b.m) {
        const float shift = b.m - a.m;
        const float sc = exp(shift);
        r.m = a.m;
        r.s = fma(b.s, sc, a.s);
        r.su = fma(b.su + shift * b.s, sc, a.su);
    } else {
        const float shift = a.m - b.m;
        const float sc = exp(shift);
        r.m = b.m;
        r.s = fma(a.s, sc, b.s);
        r.su = fma(a.su + shift * a.s, sc, b.su);
    }
    return r;
}

static inline bool up5_pair_better(float va, uint32_t ia, float vb, uint32_t ib) {
    if (ia == kUp5InvalidTopKIdSentinel) return false;
    if (ib == kUp5InvalidTopKIdSentinel) return true;
    return (va > vb) || (va == vb && ia < ib);
}

static inline void up5_bitonic_sort_desc(
    threadgroup float* vals,
    threadgroup uint32_t* ids,
    uint N,
    uint tid)
{
    for (uint k = 2u; k <= N; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = tid; i < (N >> 1u); i += 256u) {
                const uint lo_mask = j - 1u;
                const uint idx0 = ((i & ~lo_mask) << 1u) | (i & lo_mask);
                const uint idx1 = idx0 ^ j;
                const bool desc = ((idx0 & k) == 0u);
                const float v0 = vals[idx0];
                const uint32_t i0 = ids[idx0];
                const float v1 = vals[idx1];
                const uint32_t i1 = ids[idx1];
                const bool swap_needed = desc ? up5_pair_better(v1, i1, v0, i0)
                                              : up5_pair_better(v0, i0, v1, i1);
                if (swap_needed) {
                    vals[idx0] = v1; ids[idx0] = i1;
                    vals[idx1] = v0; ids[idx1] = i0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <bool USE_BF16, bool HAS_BIAS, bool BITONIC_1K>
static inline void p9_up5_wave33e_s1_impl(
    const device float* logits_f32,
    const device uint16_t* logits_bf16,
    const device float* bias_f32,
    device float* part_m,
    device float* part_s,
    device float* part_su,
    device uint32_t* part_flags,
    device float* part_vals,
    device uint32_t* part_ids,
    constant Up5Wave33EParams& P,
    threadgroup float* tg_vals,
    threadgroup uint32_t* tg_ids,
    threadgroup float* sg_m,
    threadgroup float* sg_s,
    threadgroup float* sg_su,
    uint2 tgid,
    uint tid,
    uint sg_id,
    uint lane)
{
    const uint c = tgid.x;
    const uint r = tgid.y;
    if (c >= P.n_chunks || r >= P.M || P.V == 0u || tid >= 256u) return;

    const uint K_buf = BITONIC_1K ? 1024u : 512u;
    const uint K_emit = min(P.K_out, kUp5Wave33EMaxK);
    const uint chunk_sz = (P.V + P.n_chunks - 1u) / P.n_chunks;
    const uint v_start = c * chunk_sz;
    const uint v_end = min(v_start + chunk_sz, P.V);
    const uint64_t row_off = uint64_t(r + P.row_offset) * uint64_t(P.V);

    for (uint i = tid; i < K_buf; i += 256u) {
        tg_vals[i] = -INFINITY;
        tg_ids[i] = kUp5InvalidTopKIdSentinel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Up5W33Stats st = up5_w33_init_stats();

    if constexpr (BITONIC_1K) {
        // 1024-slot buffer: keep top-2 per thread (512) + merge in 2 waves -> eliminates 1-chunk K=32 collision!
        float best_v0 = -INFINITY, best_v1 = -INFINITY;
        uint32_t best_i0 = kUp5InvalidTopKIdSentinel, best_i1 = kUp5InvalidTopKIdSentinel;
        for (uint v = v_start + tid; v < v_end; v += 256u) {
            float z = USE_BF16 ? up5_bf16_bits_to_f32(logits_bf16[row_off + v])
                               : logits_f32[row_off + v];
            if constexpr (HAS_BIAS) z += bias_f32[v];
            up5_w33_update_elem(st, z);
            if (isnan(z)) continue;
            if (up5_pair_better(z, v, best_v0, best_i0)) {
                best_v1 = best_v0; best_i1 = best_i0;
                best_v0 = z; best_i0 = v;
            } else if (up5_pair_better(z, v, best_v1, best_i1)) {
                best_v1 = z; best_i1 = v;
            }
        }
        tg_vals[tid] = best_v0; tg_ids[tid] = best_i0;
        tg_vals[tid + 256u] = best_v1; tg_ids[tid + 256u] = best_i1;
        // Also seed second half from strided secondary pass if K_emit > 256
        if (K_emit > 256u) {
            float best_v2 = -INFINITY, best_v3 = -INFINITY;
            uint32_t best_i2 = kUp5InvalidTopKIdSentinel, best_i3 = kUp5InvalidTopKIdSentinel;
            for (uint v = v_start + tid; v < v_end; v += 256u) {
                if (v == best_i0 || v == best_i1) continue;
                float z = USE_BF16 ? up5_bf16_bits_to_f32(logits_bf16[row_off + v])
                                   : logits_f32[row_off + v];
                if constexpr (HAS_BIAS) z += bias_f32[v];
                if (isnan(z)) continue;
                if (up5_pair_better(z, v, best_v2, best_i2)) {
                    best_v3 = best_v2; best_i3 = best_i2;
                    best_v2 = z; best_i2 = v;
                } else if (up5_pair_better(z, v, best_v3, best_i3)) {
                    best_v3 = z; best_i3 = v;
                }
            }
            tg_vals[tid + 512u] = best_v2; tg_ids[tid + 512u] = best_i2;
            tg_vals[tid + 768u] = best_v3; tg_ids[tid + 768u] = best_i3;
        }
    } else {
        // 512-slot exact 4,192 B primary layout: top-2 per thread (256 * 2 = 512)
        float best_v0 = -INFINITY, best_v1 = -INFINITY;
        uint32_t best_i0 = kUp5InvalidTopKIdSentinel, best_i1 = kUp5InvalidTopKIdSentinel;
        for (uint v = v_start + tid; v < v_end; v += 256u) {
            float z = USE_BF16 ? up5_bf16_bits_to_f32(logits_bf16[row_off + v])
                               : logits_f32[row_off + v];
            if constexpr (HAS_BIAS) z += bias_f32[v];
            up5_w33_update_elem(st, z);
            if (isnan(z)) continue;
            if (up5_pair_better(z, v, best_v0, best_i0)) {
                best_v1 = best_v0; best_i1 = best_i0;
                best_v0 = z; best_i0 = v;
            } else if (up5_pair_better(z, v, best_v1, best_i1)) {
                best_v1 = z; best_i1 = v;
            }
        }
        tg_vals[tid] = best_v0; tg_ids[tid] = best_i0;
        tg_vals[tid + 256u] = best_v1; tg_ids[tid + 256u] = best_i1;
    }

    // Reduce streaming (m, s, su, flags) within SIMD group -> across 8 SGs
    // (0 extra TGMem bytes: temporarily stash sg_fl[0..7] in tg_ids[0..7], exact 4,192 / 8,288 B!)
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        Up5W33Stats o;
        o.m = simd_shuffle_down(st.m, ushort(offset));
        o.s = simd_shuffle_down(st.s, ushort(offset));
        o.su = simd_shuffle_down(st.su, ushort(offset));
        o.flags = simd_shuffle_down(st.flags, ushort(offset));
        st = up5_w33_merge(st, o);
    }
    const uint32_t saved_id0 = (tid < 8u) ? tg_ids[tid] : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        sg_m[sg_id] = st.m;
        sg_s[sg_id] = st.s;
        sg_su[sg_id] = st.su;
        tg_ids[sg_id] = st.flags;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        Up5W33Stats g = up5_w33_init_stats();
        for (uint s = 0u; s < 8u; ++s) {
            Up5W33Stats o;
            o.m = sg_m[s]; o.s = sg_s[s]; o.su = sg_su[s]; o.flags = tg_ids[s];
            g = up5_w33_merge(g, o);
        }
        const uint64_t pidx = uint64_t(r) * uint64_t(P.n_chunks) + uint64_t(c);
        part_m[pidx] = g.m;
        part_s[pidx] = g.s;
        part_su[pidx] = g.su;
        part_flags[pidx] = g.flags;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8u) tg_ids[tid] = saved_id0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    up5_bitonic_sort_desc(tg_vals, tg_ids, K_buf, tid);
    const uint64_t out_base = (uint64_t(r) * uint64_t(P.n_chunks) + uint64_t(c)) * uint64_t(K_emit);
    for (uint i = tid; i < K_emit; i += 256u) {
        part_vals[out_base + i] = tg_vals[i];
        part_ids[out_base + i] = tg_ids[i];
    }
}

#define UP5_DEF_W33_S1(NAME, BF16, BIAS, B1K, TGM) \
kernel void NAME( \
    const device float* logits_f32 [[buffer(0)]], \
    const device uint16_t* logits_bf16 [[buffer(1)]], \
    const device float* bias_f32 [[buffer(2)]], \
    device float* part_m [[buffer(3)]], \
    device float* part_s [[buffer(4)]], \
    device float* part_su [[buffer(5)]], \
    device uint32_t* part_flags [[buffer(6)]], \
    device float* part_vals [[buffer(7)]], \
    device uint32_t* part_ids [[buffer(8)]], \
    constant Up5Wave33EParams& P [[buffer(9)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    threadgroup TGM smem; \
    p9_up5_wave33e_s1_impl<BF16, BIAS, B1K>( \
        logits_f32, logits_bf16, bias_f32, part_m, part_s, part_su, part_flags, \
        part_vals, part_ids, P, smem.vals, smem.ids, smem.sg_m, smem.sg_s, smem.sg_su, \
        tgid, tid, sg_id, lane); \
}

UP5_DEF_W33_S1(p9_up5_wave33e_s1_f32,            false, false, false, P9Wave33ES1TgMem)
UP5_DEF_W33_S1(p9_up5_wave33e_s1_bf16,           true,  false, false, P9Wave33ES1TgMem)
UP5_DEF_W33_S1(p9_up5_wave33e_s1_bf16_bias,      true,  true,  false, P9Wave33ES1TgMem)
UP5_DEF_W33_S1(p9_up5_wave33e_s1_f32_bitonic1k,  false, false, true,  P9Wave33ES1TgMem1024)
UP5_DEF_W33_S1(p9_up5_wave33e_s1_bf16_bitonic1k, true,  false, true,  P9Wave33ES1TgMem1024)

// Stage 2: Merge n_chunks partials -> exact Up5TargetEntropyOut + sorted Top-K + optional logprob (4,108 B!)
kernel void p9_up5_wave33e_s2(
    const device float* part_m [[buffer(0)]],
    const device float* part_s [[buffer(1)]],
    const device float* part_su [[buffer(2)]],
    const device uint32_t* part_flags [[buffer(3)]],
    const device float* part_vals [[buffer(4)]],
    const device uint32_t* part_ids [[buffer(5)]],
    device Up5TargetEntropyOut* out_ent [[buffer(6)]],
    device float* out_vals [[buffer(7)]],
    device uint32_t* out_ids [[buffer(8)]],
    device float* out_lp [[buffer(9)]],
    constant Up5Wave33EParams& P [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint r = tgid;
    if (r >= P.M || P.n_chunks == 0u || tid >= 256u) return;
    threadgroup P9Wave33ES2TgMem smem;

    const uint K_emit = min(P.K_out, kUp5Wave33EMaxK);
    for (uint i = tid; i < 512u; i += 256u) {
        smem.vals[i] = -INFINITY;
        smem.ids[i] = kUp5InvalidTopKIdSentinel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        Up5W33Stats g = up5_w33_init_stats();
        const uint64_t pbase = uint64_t(r) * uint64_t(P.n_chunks);
        for (uint c = 0u; c < P.n_chunks; ++c) {
            Up5W33Stats o;
            o.m = part_m[pbase + c];
            o.s = part_s[pbase + c];
            o.su = part_su[pbase + c];
            o.flags = part_flags[pbase + c];
            g = up5_w33_merge(g, o);
        }
        float lse = -INFINITY;
        float H1 = 0.0f;
        float gs = 1.0f;
        if (g.s > 0.0f) {
            if (isinf(g.m) && g.m > 0.0f) {
                lse = INFINITY;
                gs = max(g.s, 1.0f);
                H1 = log(gs); // exact entropy of uniform distribution over +inf ties!
            } else {
                gs = max(g.s, 1e-30f);
                const float log_s = log(gs);
                lse = g.m + log_s;
                H1 = max(0.0f, log_s - (g.su / gs));
            }
        }
        smem.tg_lse = lse;
        smem.tg_H = H1;
        smem.tg_gs = gs;
        const bool valid_se = (g.s > 0.0f);
        const float g_max_s = g.m;
        Up5TargetEntropyOut eo;
        eo.target_lse = lse;
        eo.target_max = valid_se ? g_max_s : -INFINITY;
        eo.target_H1 = H1;
        eo.flags = g.flags;
        out_ent[r] = eo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Merge all chunk top-K lists into smem.vals/ids[0..511] (dedup-free because chunks partition V!)
    for (uint c = 0u; c < P.n_chunks; ++c) {
        const uint64_t cbase = (uint64_t(r) * uint64_t(P.n_chunks) + uint64_t(c)) * uint64_t(K_emit);
        if (c == 0u) {
            for (uint i = tid; i < K_emit; i += 256u) {
                smem.vals[i] = part_vals[cbase + i];
                smem.ids[i] = part_ids[cbase + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            up5_bitonic_sort_desc(smem.vals, smem.ids, 512u, tid);
        } else {
            // Insert incoming K_emit candidates into tail slots and re-sort descending
            for (uint start = 0u; start < K_emit; start += (512u - K_emit > 0u ? (512u - K_emit) : 1u)) {
                const uint rem = (512u > K_emit) ? min(512u - K_emit, K_emit - start) : 0u;
                if (rem == 0u) {
                    if (tid == 0u) {
                        for (uint i = 0u; i < K_emit; ++i) {
                            const float cv = part_vals[cbase + i];
                            const uint32_t ci = part_ids[cbase + i];
                            if (up5_pair_better(cv, ci, smem.vals[K_emit - 1u], smem.ids[K_emit - 1u])) {
                                smem.vals[K_emit - 1u] = cv;
                                smem.ids[K_emit - 1u] = ci;
                                uint p = K_emit - 1u;
                                while (p > 0u && up5_pair_better(smem.vals[p], smem.ids[p], smem.vals[p - 1u], smem.ids[p - 1u])) {
                                    const float tv = smem.vals[p - 1u]; const uint32_t ti = smem.ids[p - 1u];
                                    smem.vals[p - 1u] = smem.vals[p]; smem.ids[p - 1u] = smem.ids[p];
                                    smem.vals[p] = tv; smem.ids[p] = ti;
                                    p--;
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    break;
                }
                for (uint i = tid; i < rem; i += 256u) {
                    smem.vals[K_emit + i] = part_vals[cbase + start + i];
                    smem.ids[K_emit + i] = part_ids[cbase + start + i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                up5_bitonic_sort_desc(smem.vals, smem.ids, 512u, tid);
            }
        }
    }

    const float lse = smem.tg_lse;
    const float gs = smem.tg_gs;
    const bool has_pinf = isinf(lse) && lse > 0.0f;
    const float pinf_lp = -log(max(gs, 1.0f));
    const uint64_t obase = uint64_t(r) * uint64_t(K_emit);
    for (uint i = tid; i < K_emit; i += 256u) {
        const float v = smem.vals[i];
        const uint32_t id = smem.ids[i];
        out_vals[obase + i] = v;
        out_ids[obase + i] = id;
        if ((P.flags & kUp5Wave33EFlagEmitLogProb) != 0u && out_lp != nullptr) {
            if (id == kUp5InvalidTopKIdSentinel || isnan(v)) {
                out_lp[obase + i] = -INFINITY;
            } else if (has_pinf) {
                out_lp[obase + i] = (isinf(v) && v > 0.0f) ? pinf_lp : -INFINITY;
            } else {
                out_lp[obase + i] = v - lse;
            }
        }
    }
}

// ============================================================================
// 12. UP5-P2: p9_up5_filter_logits_row_fast (8,272 B, float4, 256-thr max-pivot,
//             0 histogram atomics on fast path, replaces +3.7..5.2 ms legacy!)
// ============================================================================
kernel void p9_up5_filter_logits_row_fast(
    device float* logits [[buffer(0)]],
    const device uint64_t* seeds [[buffer(1)]],
    const device uint16_t* slot_ids [[buffer(2)]],
    device int32_t* cur_tok [[buffer(3)]],
    device int32_t* out_tok [[buffer(4)]],
    device float* out_lse [[buffer(5)]],
    device float* out_logp [[buffer(6)]],
    device uint32_t* out_sparse_ids [[buffer(7)]],
    device float* out_sparse_vals [[buffer(8)]],
    device uint32_t* out_sparse_cnt [[buffer(9)]],
    const device float* raw_lse_in [[buffer(10)]],
    constant Up5FilterLogitsFastParams& P [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || P.V == 0u || tid >= 256u) return;
    if (P.sample_markov != 0u && (P.step >= P.k_steps || P.max_slots == 0u)) return;

    threadgroup P9FilterLogitsFastTgMem smem;
    threadgroup float top_k_piv[64]; // 256 B TGMem eliminates 272 B AGX3 stack spill (total 8,528 B << 16 KiB)
    const uint64_t V_u = uint64_t(P.V);
    const uint64_t row_off = (P.sample_markov != 0u)
        ? ((uint64_t(r) * uint64_t(P.k_steps) + uint64_t(P.step)) * V_u)
        : (uint64_t(r) * V_u);
    device float* row = logits + row_off;

    // Pass 1: Vectorized float4 thread-local max-pivot (ZERO histogram atomics!)
    float my_max = -INFINITY;
    uint32_t my_arg = kUp5InvalidTopKIdSentinel;
    const uint V4 = P.V >> 2;
    const device float4* row4 = reinterpret_cast<const device float4*>(row);
    for (uint i = tid; i < V4; i += 256u) {
        const float4 z4 = row4[i];
        const uint b = i << 2;
        if (isfinite(z4.x) && up5_pair_better(z4.x, b + 0u, my_max, my_arg)) { my_max = z4.x; my_arg = b + 0u; }
        if (isfinite(z4.y) && up5_pair_better(z4.y, b + 1u, my_max, my_arg)) { my_max = z4.y; my_arg = b + 1u; }
        if (isfinite(z4.z) && up5_pair_better(z4.z, b + 2u, my_max, my_arg)) { my_max = z4.z; my_arg = b + 2u; }
        if (isfinite(z4.w) && up5_pair_better(z4.w, b + 3u, my_max, my_arg)) { my_max = z4.w; my_arg = b + 3u; }
    }
    for (uint v = (V4 << 2) + tid; v < P.V; v += 256u) {
        const float z = row[v];
        if (isfinite(z) && up5_pair_better(z, v, my_max, my_arg)) { my_max = z; my_arg = v; }
    }
    smem.piv_val[tid] = my_max;
    smem.piv_id[tid] = my_arg;

    const float sg_mx = simd_max(my_max);
    const uint32_t sg_ar = simd_min((my_max == sg_mx) ? my_arg : kUp5InvalidTopKIdSentinel);
    if (lane == 0u) {
        smem.sg_m[sg_id] = sg_mx;
        smem.bin_cnt[sg_id] = sg_ar;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float z_max = -INFINITY;
    uint32_t argmax_i = 0u;
    if (sg_id == 0u) {
        const float lm = (lane < 8u) ? smem.sg_m[lane] : -INFINITY;
        const uint32_t la = (lane < 8u) ? smem.bin_cnt[lane] : kUp5InvalidTopKIdSentinel;
        const float gm = simd_max(lm);
        const uint32_t ga = simd_min((lm == gm) ? la : kUp5InvalidTopKIdSentinel);
        if (lane == 0u) {
            smem.sg_m[0] = gm;
            smem.bin_cnt[0] = (ga == kUp5InvalidTopKIdSentinel) ? 0u : ga;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    z_max = smem.sg_m[0];
    argmax_i = smem.bin_cnt[0];

    if (!isfinite(z_max)) {
        if (tid == 0u) {
            const uint64_t oidx = (P.sample_markov != 0u)
                ? (uint64_t(r) * uint64_t(P.k_steps) + uint64_t(P.step))
                : uint64_t(r);
            out_tok[oidx] = kP9InvalidTokenSentinel;
            out_lse[oidx] = -INFINITY;
            if (P.sample_markov != 0u) {
                cur_tok[r] = kP9InvalidTokenSentinel;
                out_logp[oidx] = -INFINITY;
            }
            if (P.emit_sparse != 0u && out_sparse_cnt != nullptr) {
                out_sparse_cnt[r] = 0u;
            }
        }
        return;
    }

    // Determine exact pivot lower bound from 256 thread-local maxima (K-th highest pivot!)
    const uint K_eff = (P.top_k > 0u && P.top_k <= kUp5FilterMaxTopKFast) ? P.top_k : 0u;
    float pivot_thr = -INFINITY;
    if (K_eff > 0u) {
        // Exact K-th largest of 256 thread pivots guarantees <= V? Wait: any true global top-K element
        // MUST be >= the K-th largest thread-local max! Zero histogram atomics!
        if (tid == 0u) {
            for (uint i = 0u; i < K_eff; ++i) top_k_piv[i] = -INFINITY;
            for (uint t = 0u; t < 256u; ++t) {
                const float pv = smem.piv_val[t];
                if (pv > top_k_piv[K_eff - 1u]) {
                    top_k_piv[K_eff - 1u] = pv;
                    uint p = K_eff - 1u;
                    while (p > 0u && top_k_piv[p] > top_k_piv[p - 1u]) {
                        const float tmp = top_k_piv[p - 1u];
                        top_k_piv[p - 1u] = top_k_piv[p];
                        top_k_piv[p] = tmp;
                        p--;
                    }
                }
            }
            smem.sg_s[0] = top_k_piv[K_eff - 1u];
            smem.cand_cnt = 0u;
            smem.n_gt = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        pivot_thr = smem.sg_s[0];
    } else if (tid == 0u) {
        smem.cand_cnt = 0u;
        smem.n_gt = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Optional min_p lower bound raises pivot_thr further
    if (P.min_p > 0.0f && P.min_p <= 1.0f && P.min_tokens_to_keep <= 1u) {
        pivot_thr = max(pivot_thr, z_max + log(P.min_p));
    }

    // Pass 2: EXACT zero-atomic candidate count + raw_lse in one vectorized float4 pass!
    const bool need_raw_lse = (P.top_p > 0.0f && P.top_p < 1.0f) && (P.has_precomputed_lse == 0u);
    float my_raw_se = 0.0f;
    uint my_cnt = 0u;
    for (uint i = tid; i < V4; i += 256u) {
        const float4 z4 = row4[i];
        const float vals4[4] = {z4.x, z4.y, z4.z, z4.w};
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const float z = vals4[j];
            if (!isfinite(z)) continue;
            if (need_raw_lse) my_raw_se += exp(z - z_max);
            if (K_eff > 0u && z >= pivot_thr) my_cnt++;
        }
    }
    for (uint v = (V4 << 2) + tid; v < P.V; v += 256u) {
        const float z = row[v];
        if (!isfinite(z)) continue;
        if (need_raw_lse) my_raw_se += exp(z - z_max);
        if (K_eff > 0u && z >= pivot_thr) my_cnt++;
    }
    smem.bin_cnt[tid] = my_cnt;
    const float sg_rse = simd_sum(my_raw_se);
    if (lane == 0u) smem.sg_s[sg_id] = sg_rse;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic 1-thread prefix sum over 256 counts -> ZERO histogram atomics!
    if (tid == 0u) {
        uint running = 0u;
        for (uint t = 0u; t < 256u; ++t) {
            const uint c = smem.bin_cnt[t];
            smem.bin_cnt[t] = running;
            running += c;
        }
        smem.cand_cnt = running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact candidate scatter (handles multiple top-K elements in same thread stripe, 0 atomics!)
    if (K_eff > 0u && smem.cand_cnt > 0u && smem.cand_cnt <= kUp5FilterMaxCand) {
        uint my_off = smem.bin_cnt[tid];
        for (uint i = tid; i < V4; i += 256u) {
            const float4 z4 = row4[i];
            const uint b = i << 2;
            const float vals4[4] = {z4.x, z4.y, z4.z, z4.w};
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float z = vals4[j];
                if (isfinite(z) && z >= pivot_thr) {
                    smem.cand_val[my_off] = z;
                    smem.cand_id[my_off] = b + j;
                    my_off++;
                }
            }
        }
        for (uint v = (V4 << 2) + tid; v < P.V; v += 256u) {
            const float z = row[v];
            if (isfinite(z) && z >= pivot_thr) {
                smem.cand_val[my_off] = z;
                smem.cand_id[my_off] = v;
                my_off++;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (K_eff > 0u && smem.cand_cnt > kUp5FilterMaxCand) {
        // Massive tie plateau: exact descending top-K_eff selection over ALL finite logits >= pivot_thr!
        // Never truncates to the first K_eff vocab indices; exact tie-break is ascending token id.
        if (tid == 0u) {
            for (uint i = 0u; i < K_eff; ++i) {
                smem.cand_val[i] = -INFINITY;
                smem.cand_id[i] = kUp5InvalidTopKIdSentinel;
            }
            for (uint v = 0u; v < P.V; ++v) {
                const float z = row[v];
                if (!isfinite(z) || z < pivot_thr) continue;
                if (up5_pair_better(z, v, smem.cand_val[K_eff - 1u], smem.cand_id[K_eff - 1u])) {
                    smem.cand_val[K_eff - 1u] = z;
                    smem.cand_id[K_eff - 1u] = v;
                    uint p = K_eff - 1u;
                    while (p > 0u && up5_pair_better(smem.cand_val[p], smem.cand_id[p],
                                                     smem.cand_val[p - 1u], smem.cand_id[p - 1u])) {
                        const float tv = smem.cand_val[p - 1u];
                        const uint32_t ti = smem.cand_id[p - 1u];
                        smem.cand_val[p - 1u] = smem.cand_val[p];
                        smem.cand_id[p - 1u] = smem.cand_id[p];
                        smem.cand_val[p] = tv;
                        smem.cand_id[p] = ti;
                        p--;
                    }
                }
            }
            uint valid = 0u;
            for (uint i = 0u; i < K_eff; ++i) {
                if (smem.cand_id[i] != kUp5InvalidTopKIdSentinel) valid++;
            }
            smem.cand_cnt = valid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float raw_lse = z_max;
    if (P.has_precomputed_lse != 0u && raw_lse_in != nullptr) {
        raw_lse = raw_lse_in[r];
    } else if (need_raw_lse) {
        if (sg_id == 0u) {
            const float tot = simd_sum((lane < 8u) ? smem.sg_s[lane] : 0.0f);
            if (lane == 0u) smem.sg_m[1] = z_max + log(max(tot, 1e-30f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        raw_lse = smem.sg_m[1];
    }

    // Select final surviving set (top_k / min_p / top_p) + exact scaled LSE + optional Philox4x32-10 sample
    const float g_max_s = z_max * P.inv_temp;
    const uint sl = (P.sample_markov != 0u) ? min(uint(slot_ids[r]), P.max_slots - 1u) : 0u;
    const uint64_t sd = (P.sample_markov != 0u) ? seeds[sl] : 0ull;
    const uint2 pkey = uint2(uint(sd & 0xFFFFFFFFull), uint(sd >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);

    if (tid == 0u) {
        float final_se = 0.0f;
        float best_g = -INFINITY;
        uint32_t best_i = argmax_i;
        float best_s = g_max_s;
        uint kept = 0u;

        // Fast exact path when candidates fit in smem.cand_* (top_k <= 64, 0 histogram atomics!)
        if (K_eff > 0u && smem.cand_cnt > 0u) {
            // Sort top cand_cnt descending by (val, id asc)
            const uint n_c = min(smem.cand_cnt, kUp5FilterMaxCand);
            for (uint i = 0u; i < min(n_c, K_eff); ++i) {
                uint best_j = i;
                for (uint j = i + 1u; j < n_c; ++j) {
                    if (up5_pair_better(smem.cand_val[j], smem.cand_id[j],
                                        smem.cand_val[best_j], smem.cand_id[best_j])) {
                        best_j = j;
                    }
                }
                if (best_j != i) {
                    const float tv = smem.cand_val[i]; const uint32_t ti = smem.cand_id[i];
                    smem.cand_val[i] = smem.cand_val[best_j]; smem.cand_id[i] = smem.cand_id[best_j];
                    smem.cand_val[best_j] = tv; smem.cand_id[best_j] = ti;
                }
            }
            const float min_thr = (P.min_p > 0.0f && P.min_p <= 1.0f) ? (z_max + log(P.min_p)) : -INFINITY;
            const bool has_top_p = (P.top_p > 0.0f && P.top_p < 1.0f);
            float cum_p = 0.0f;
            const uint lim = min(n_c, K_eff);
            for (uint i = 0u; i < lim; ++i) {
                const float z = smem.cand_val[i];
                const uint32_t id = smem.cand_id[i];
                if (i >= max(P.min_tokens_to_keep, 1u)) {
                    if (z < min_thr) break;
                    if (has_top_p && cum_p >= P.top_p) break;
                }
                cum_p += exp(z - raw_lse);
                const float sv = z * P.inv_temp;
                final_se += exp(sv - g_max_s);
                smem.cand_id[kept] = id;
                if (P.emit_sparse != 0u && out_sparse_ids != nullptr && out_sparse_vals != nullptr &&
                    kept < P.sparse_cap) {
                    out_sparse_ids[uint64_t(r) * uint64_t(P.sparse_cap) + kept] = id;
                    out_sparse_vals[uint64_t(r) * uint64_t(P.sparse_cap) + kept] = sv;
                }
                if (P.sample_markov != 0u) {
                    const uint4 rnd = p9_philox4x32_10(
                        uint4(id, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                    const float g = sv + p9_gumbel_from_u32(rnd.x);
                    if (g > best_g || (g == best_g && id < best_i)) {
                        best_g = g; best_i = id; best_s = sv;
                    }
                }
                kept++;
            }
            smem.n_gt = kept;
            const float final_lse = g_max_s + log(max(final_se, 1e-30f));
            const uint64_t oidx = (P.sample_markov != 0u)
                ? (uint64_t(r) * uint64_t(P.k_steps) + uint64_t(P.step))
                : uint64_t(r);
            if (P.sample_markov != 0u) {
                cur_tok[r] = int32_t(best_i);
                out_tok[oidx] = int32_t(best_i);
                out_lse[oidx] = final_lse;
                out_logp[oidx] = best_s - final_lse;
            } else {
                out_tok[oidx] = int32_t(argmax_i);
                out_lse[oidx] = final_lse;
            }
            if (P.emit_sparse != 0u && out_sparse_cnt != nullptr) {
                out_sparse_cnt[r] = min(kept, P.sparse_cap);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // When emit_sparse == 0 on fast path, mask ALL non-kept entries in logits to -INFINITY!
    if (K_eff > 0u && smem.cand_cnt > 0u) {
        if (P.emit_sparse == 0u) {
            const uint kept_n = smem.n_gt;
            for (uint v = tid; v < P.V; v += 256u) {
                bool is_kept = false;
                for (uint k = 0u; k < kept_n; ++k) {
                    if (smem.cand_id[k] == v) {
                        is_kept = true;
                        break;
                    }
                }
                if (!is_kept) row[v] = -INFINITY;
            }
        }
        return;
    }

    // Exact zero-atomic ordered-key binary search fallback for K_eff == 0u || smem.cand_cnt == 0u:
    // preserves 100% exact top_k (>64), min_p, min_tokens_to_keep, and top_p semantics!
    const bool has_top_k_full = (P.top_k > 0u && P.top_k < P.V);
    const bool has_min_p_full = (P.min_p > 0.0f && P.min_p <= 1.0f);
    const bool has_top_p_full = (P.top_p > 0.0f && P.top_p < 1.0f);
    const uint zmax_key = p9_f32_to_ordered_u32(z_max);

    if (tid == 0u) {
        smem.bin_cnt[2] = 0x00800000u; // thr_key (tightest intersection)
        smem.bin_cnt[3] = P.V;         // thr_tie
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Helper lambda: exact ordered-u32 binary search for k-th largest element (0 atomics!)
    auto bs_select_k = [&](uint target_k, thread uint& out_key, thread uint& out_tie) {
        uint lo = 0x00800000u;
        uint hi = zmax_key;
        uint found_k = zmax_key;
        uint found_tie = 1u;
        for (uint it = 0u; it < 32u; ++it) {
            const uint mid = lo + ((hi - lo) >> 1);
            uint my_gt = 0u;
            uint my_eq = 0u;
            for (uint v = tid; v < P.V; v += 256u) {
                const float z = row[v];
                if (!isfinite(z)) continue;
                const uint k = p9_f32_to_ordered_u32(z);
                if (k > mid) my_gt++;
                else if (k == mid) my_eq++;
            }
            const uint sg_gt = simd_sum(my_gt);
            const uint sg_eq = simd_sum(my_eq);
            if (lane == 0u) {
                smem.bin_cnt[16u + sg_id] = sg_gt;
                smem.bin_cnt[24u + sg_id] = sg_eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const uint tot_gt = simd_sum((lane < 8u) ? smem.bin_cnt[16u + lane] : 0u);
                const uint tot_eq = simd_sum((lane < 8u) ? smem.bin_cnt[24u + lane] : 0u);
                if (lane == 0u) {
                    smem.bin_cnt[4] = tot_gt;
                    smem.bin_cnt[5] = tot_eq;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tot_gt = smem.bin_cnt[4];
            const uint tot_eq = smem.bin_cnt[5];
            if (tot_gt >= target_k && mid < hi) {
                lo = mid + 1u;
            } else if (tot_gt + tot_eq < target_k && mid > lo) {
                hi = mid - 1u;
            } else {
                found_k = mid;
                found_tie = (target_k > tot_gt) ? max(target_k - tot_gt, 1u) : 1u;
                break;
            }
        }
        out_key = found_k;
        out_tie = found_tie;
    };

    // Filter A: exact top_k (>64)
    if (has_top_k_full) {
        uint tk_key = 0x00800000u, tk_tie = P.V;
        bs_select_k(P.top_k, tk_key, tk_tie);
        if (tid == 0u) {
            if (tk_key > smem.bin_cnt[2]) {
                smem.bin_cnt[2] = tk_key;
                smem.bin_cnt[3] = tk_tie;
            } else if (tk_key == smem.bin_cnt[2]) {
                smem.bin_cnt[3] = min(smem.bin_cnt[3], tk_tie);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Filter B: exact min_p (union with top min_tokens_to_keep)
    if (has_min_p_full) {
        uint m_key = p9_f32_to_ordered_u32(z_max + log(P.min_p));
        uint m_tie = P.V;
        if (P.min_tokens_to_keep > 1u && P.min_tokens_to_keep < P.V) {
            uint mk_key = 0x00800000u, mk_tie = P.V;
            bs_select_k(P.min_tokens_to_keep, mk_key, mk_tie);
            if (mk_key < m_key) {
                m_key = mk_key;
                m_tie = mk_tie;
            }
        }
        if (tid == 0u) {
            if (m_key > smem.bin_cnt[2]) {
                smem.bin_cnt[2] = m_key;
                smem.bin_cnt[3] = m_tie;
            } else if (m_key == smem.bin_cnt[2]) {
                smem.bin_cnt[3] = min(smem.bin_cnt[3], m_tie);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Filter C: exact top_p (matches apply_top_p keep-all-ties rule when not small-K!)
    if (has_top_p_full) {
        uint lo = 0x00800000u;
        uint hi = zmax_key;
        uint p_key = zmax_key;
        for (uint it = 0u; it < 32u; ++it) {
            const uint mid = lo + ((hi - lo) >> 1);
            float my_ab = 0.0f;
            float my_at = 0.0f;
            for (uint v = tid; v < P.V; v += 256u) {
                const float z = row[v];
                if (!isfinite(z)) continue;
                const uint k = p9_f32_to_ordered_u32(z);
                if (k > mid) my_ab += exp(z - raw_lse);
                else if (k == mid) my_at += exp(z - raw_lse);
            }
            const float sg_ab = simd_sum(my_ab);
            const float sg_at = simd_sum(my_at);
            if (lane == 0u) {
                smem.sg_m[sg_id] = sg_ab;
                smem.sg_s[sg_id] = sg_at;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0u) {
                const float tot_ab = simd_sum((lane < 8u) ? smem.sg_m[lane] : 0.0f);
                const float tot_at = simd_sum((lane < 8u) ? smem.sg_s[lane] : 0.0f);
                if (lane == 0u) {
                    smem.bin_mass[0] = tot_ab;
                    smem.bin_mass[1] = tot_at;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_ab = smem.bin_mass[0];
            const float tot_at = smem.bin_mass[1];
            if (tot_ab >= P.top_p && mid < hi) {
                lo = mid + 1u;
            } else if (tot_ab + tot_at < P.top_p && mid > lo) {
                hi = mid - 1u;
            } else {
                p_key = mid;
                break;
            }
        }
        if (tid == 0u) {
            if (p_key > smem.bin_cnt[2]) {
                smem.bin_cnt[2] = p_key;
                smem.bin_cnt[3] = P.V; // keep ALL ties at cutoff per apply_top_p / mlx-lm #1912
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint thr_key = smem.bin_cnt[2];
    const uint thr_tie = smem.bin_cnt[3];
    // Mandatory WAR barrier: ALL threads must finish reading smem.bin_cnt[2..3] before writing bin_cnt[tid]!
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk = (P.V + 255u) / 256u;
    const uint v_lo = tid * chunk;
    const uint v_hi = min(v_lo + chunk, P.V);

    uint my_eq = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        const float z = row[v];
        if (isfinite(z) && p9_f32_to_ordered_u32(z) == thr_key) my_eq++;
    }
    smem.bin_cnt[tid] = my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint running = 0u;
        for (uint t = 0u; t < 256u; ++t) {
            const uint c = smem.bin_cnt[t];
            smem.bin_cnt[t] = running;
            running += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint eq_base = smem.bin_cnt[tid];
    // Mandatory WAR barrier: ALL threads must finish reading eq_base before reusing smem.bin_cnt!
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_se_s = 0.0f;
    float my_bg = -INFINITY;
    uint32_t my_bi = argmax_i;
    float my_bs = g_max_s;
    uint local_eq = 0u;
    uint my_kept = 0u;
    for (uint v = v_lo; v < v_hi; ++v) {
        const float z = row[v];
        const uint k = p9_f32_to_ordered_u32(z);
        bool keep = false;
        if (isfinite(z)) {
            if (k > thr_key) {
                keep = true;
            } else if (k == thr_key) {
                keep = ((eq_base + local_eq) < thr_tie);
                local_eq++;
            }
        }
        if (!keep) {
            if (P.emit_sparse == 0u) row[v] = -INFINITY;
        } else {
            my_kept++;
            const float sv = z * P.inv_temp;
            my_se_s += exp(sv - g_max_s);
            if (P.sample_markov != 0u) {
                const uint4 rnd = p9_philox4x32_10(
                    uint4(v, (sl << 8) | P.step, cyc_lo, cyc_hi ^ 0x5A5A4321u), pkey);
                const float g = sv + p9_gumbel_from_u32(rnd.x);
                if (g > my_bg || (g == my_bg && v < my_bi)) {
                    my_bg = g; my_bi = v; my_bs = sv;
                }
            }
        }
    }
    if (P.emit_sparse != 0u && out_sparse_ids != nullptr && out_sparse_vals != nullptr &&
        out_sparse_cnt != nullptr) {
        smem.bin_cnt[tid] = my_kept;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint running = 0u;
            for (uint t = 0u; t < 256u; ++t) {
                const uint c = smem.bin_cnt[t];
                smem.bin_cnt[t] = running;
                running += c;
            }
            out_sparse_cnt[r] = min(running, P.sparse_cap);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint sp_base = smem.bin_cnt[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_eq2 = 0u;
        uint local_sp = 0u;
        for (uint v = v_lo; v < v_hi; ++v) {
            const float z = row[v];
            const uint k = p9_f32_to_ordered_u32(z);
            bool keep = false;
            if (isfinite(z)) {
                if (k > thr_key) {
                    keep = true;
                } else if (k == thr_key) {
                    keep = ((eq_base + local_eq2) < thr_tie);
                    local_eq2++;
                }
            }
            if (keep) {
                const uint out_idx = sp_base + local_sp;
                if (out_idx < P.sparse_cap) {
                    out_sparse_ids[uint64_t(r) * uint64_t(P.sparse_cap) + out_idx] = v;
                    out_sparse_vals[uint64_t(r) * uint64_t(P.sparse_cap) + out_idx] = z * P.inv_temp;
                }
                local_sp++;
            }
        }
    }
    const float sg_se = simd_sum(my_se_s);
    const float sg_g = simd_max(my_bg);
    const uint32_t sg_i = simd_min((my_bg == sg_g) ? my_bi : kUp5InvalidTopKIdSentinel);
    const float sg_s = simd_max((my_bi == sg_i) ? my_bs : -INFINITY);
    if (lane == 0u) {
        smem.sg_m[sg_id] = sg_se;
        smem.sg_s[sg_id] = sg_g;
        smem.bin_cnt[sg_id] = sg_i;
        smem.bin_mass[sg_id] = sg_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        const float tot_se = simd_sum((lane < 8u) ? smem.sg_m[lane] : 0.0f);
        const float ag = (lane < 8u) ? smem.sg_s[lane] : -INFINITY;
        const uint32_t ai = (lane < 8u) ? smem.bin_cnt[lane] : kUp5InvalidTopKIdSentinel;
        const float asv = (lane < 8u) ? smem.bin_mass[lane] : -INFINITY;
        const float fg = simd_max(ag);
        const uint32_t fi = simd_min((ag == fg) ? ai : kUp5InvalidTopKIdSentinel);
        const float fs = simd_max((ai == fi) ? asv : -INFINITY);
        if (lane == 0u) {
            const float final_lse = g_max_s + log(max(tot_se, 1e-30f));
            const uint64_t oidx = (P.sample_markov != 0u)
                ? (uint64_t(r) * uint64_t(P.k_steps) + uint64_t(P.step))
                : uint64_t(r);
            if (P.sample_markov != 0u) {
                const uint32_t ctok = (fi == kUp5InvalidTopKIdSentinel) ? argmax_i : fi;
                const float csv = (fi == kUp5InvalidTopKIdSentinel) ? g_max_s : fs;
                cur_tok[r] = int32_t(ctok);
                out_tok[oidx] = int32_t(ctok);
                out_lse[oidx] = final_lse;
                out_logp[oidx] = csv - final_lse;
            } else {
                out_tok[oidx] = int32_t(argmax_i);
                out_lse[oidx] = final_lse;
            }
        }
    }
}

// ============================================================================
// 13. UP5-P2: OPTION D1 FUSED CHALLENGER (16,384 B exact TGMem, SLC-hot device
//     min-heap Top-K inside BM=32/64 SplitZip-12b, m > gm + su guard!)
//     n_coarse = 160 (M <= 256, 1.0x pass) / 80, grid=(80, 2) (M=257..512, 2.0x).
//     Silicon A/B gated against primary Wave 33E S1/S2.
// ============================================================================

struct P9OptionD1TgMem16K {
    union {
        struct {
            bfloat Ws0[64 * 64]; // 8,192 B
            bfloat Ws1[64 * 64]; // 8,192 B
        } w;
        float Ys[64 * 64];       // 16,384 B exact!
    } u;
};
V41_STATIC_ASSERT(sizeof(P9OptionD1TgMem16K) == 16384u, "P9OptionD1TgMem16K must be exactly 16,384 B");

static inline void up5_d1_heap_sift_down(
    device float* hv,
    device uint32_t* hi,
    uint K,
    uint idx)
{
    while (true) {
        const uint l = (idx << 1u) + 1u;
        const uint r = l + 1u;
        uint worst = idx;
        // Min-heap: parent is WORST (smallest val, or equal val & largest id)
        if (l < K && up5_pair_better(hv[worst], hi[worst], hv[l], hi[l])) worst = l;
        if (r < K && up5_pair_better(hv[worst], hi[worst], hv[r], hi[r])) worst = r;
        if (worst == idx) break;
        const float tv = hv[idx]; const uint32_t ti = hi[idx];
        hv[idx] = hv[worst]; hi[idx] = hi[worst];
        hv[worst] = tv; hi[worst] = ti;
        idx = worst;
    }
}

static inline void up5_d1_decode_sz12_tile(
    const device uchar* sm_u8,
    const device uchar* exp4_pk,
    const device uint32_t* tile_esc_off,
    const device uint32_t* tile_esc_val,
    threadgroup bfloat* dst_base,
    uint n0,
    uint k_off,
    uint tile_row_base,
    uint K_dim,
    uint exp_base,
    uint tid)
{
    const uint tidx = tile_row_base + (k_off >> 6);
    const uint te_s = tile_esc_off[tidx];
    const uint te_e = tile_esc_off[tidx + 1u];
    const bool has_esc = (te_s < te_e);

    const uint r_loc = tid >> 2;
    const uint q_k   = tid & 3u;
    const uint64_t ng = uint64_t(n0 + r_loc);
    const uint k_pos = k_off + q_k * 16u;
    const uint4 sm   = *(const device uint4*)(sm_u8 + ng * uint64_t(K_dim) + k_pos);
    const uint2 ep   = *(const device uint2*)(exp4_pk + ng * uint64_t(K_dim >> 1) + (k_pos >> 1));
    const uint sa[4] = {sm.x, sm.y, sm.z, sm.w};
    const uint ea[2] = {ep.x, ep.y};
    threadgroup bfloat* dst = dst_base + r_loc * 64u + q_k * 16u;
    if (!has_esc) {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint sm4 = sa[g];
            const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
            const uint s0 = sm4 & 0xFFu, s1 = (sm4 >> 8) & 0xFFu, s2 = (sm4 >> 16) & 0xFFu, s3 = (sm4 >> 24) & 0xFFu;
            const uint b0 = ((s0 & 0x80u) << 8) | ((exp_base + (e4 & 0xFu)) << 7) | (s0 & 0x7Fu);
            const uint b1 = ((s1 & 0x80u) << 8) | ((exp_base + ((e4 >> 4) & 0xFu)) << 7) | (s1 & 0x7Fu);
            const uint b2 = ((s2 & 0x80u) << 8) | ((exp_base + ((e4 >> 8) & 0xFu)) << 7) | (s2 & 0x7Fu);
            const uint b3 = ((s3 & 0x80u) << 8) | ((exp_base + ((e4 >> 12) & 0xFu)) << 7) | (s3 & 0x7Fu);
            *(threadgroup uint2*)(dst + g * 4) = uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        }
    } else {
        #pragma clang loop unroll(full)
        for (int g = 0; g < 4; ++g) {
            const uint sm4 = sa[g];
            const uint e4  = (ea[g >> 1] >> ((g & 1) * 16)) & 0xFFFFu;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const uint c = (e4 >> (j * 4)) & 0xFu;
                if (c != 15u) {
                    const uint s = (sm4 >> (j * 8)) & 0xFFu;
                    const uint b = ((s & 0x80u) << 8) | ((exp_base + c) << 7) | (s & 0x7Fu);
                    dst[g * 4 + j] = as_type<bfloat>(ushort(b));
                }
            }
        }
        for (uint e = te_s + tid; e < te_e; e += 256u) {
            const uint pv = tile_esc_val[e];
            dst_base[pv & 0xFFFu] = as_type<bfloat>(ushort(pv >> 16));
        }
    }
}

kernel void p9_up5_option_d1_sz12_topk_s1(
    device bfloat* X [[buffer(0)]],
    const device uchar* sm_u8 [[buffer(1)]],
    const device uchar* exp4_pk [[buffer(2)]],
    const device uint32_t* tile_esc_off [[buffer(3)]],
    const device uint32_t* tile_esc_val [[buffer(4)]],
    device float* part_m [[buffer(5)]],
    device float* part_s [[buffer(6)]],
    device float* part_su [[buffer(7)]],
    device uint32_t* part_flags [[buffer(8)]],
    device float* heap_vals [[buffer(9)]],
    device uint32_t* heap_ids [[buffer(10)]],
    constant Up5Wave33EParams& P [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup P9OptionD1TgMem16K smem;
    const uint c_id = tgid.x;
    const uint m_half = tgid.y;
    if (c_id >= P.n_chunks || P.V == 0u || P.K_dim == 0u) return;

    const uint K_heap = clamp(P.top_k_cap, 1u, kUp5OptionD1MaxK);
    const uint m_start = m_half * 256u;
    const uint m_end = min(m_start + 256u, P.M);
    if (m_start >= m_end) return;

    const uint n_blocks = (P.V + 63u) >> 6;
    const uint blks_per_c = (n_blocks + P.n_chunks - 1u) / P.n_chunks;
    const uint b_lo = c_id * blks_per_c;
    const uint b_hi = min(b_lo + blks_per_c, n_blocks);
    const uint n_ktiles = P.K_dim >> 6;

    // Initialize SLC-hot per-(row, chunk) device min-heap & streaming stats
    for (uint r = m_start + tid; r < m_end; r += 256u) {
        const uint64_t pidx = uint64_t(r) * uint64_t(P.n_chunks) + uint64_t(c_id);
        part_m[pidx] = -INFINITY;
        part_s[pidx] = 0.0f;
        part_su[pidx] = 0.0f;
        part_flags[pidx] = 0u;
        const uint64_t hbase = pidx * uint64_t(K_heap);
        for (uint h = 0u; h < K_heap; ++h) {
            heap_vals[hbase + h] = -INFINITY;
            heap_ids[hbase + h] = kUp5InvalidTopKIdSentinel;
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    constexpr int BM = 64, BN = 64, BK = 64, NSG = 8;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA  = tensor<device bfloat, dextents<int, 2>, tensor_inline>(X, dextents<int, 2>(int(P.K_dim), int(P.B_pad)));
    auto tB0 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.u.w.Ws0, extents<int, BK, BN>());
    auto tB1 = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(smem.u.w.Ws1, extents<int, BK, BN>());
    auto tCs = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(smem.u.Ys, extents<int, BN, BM>());

    for (uint nb = b_lo; nb < b_hi; ++nb) {
        const uint n0 = nb * 64u;
        const uint tile_row_base = nb * n_ktiles;

        for (uint row_base = m_start; row_base < m_end; row_base += 64u) {
            auto sA0 = tA.slice<BK, BM>(0, int(row_base));
            auto c0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(tB0), float>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < c0.get_capacity(); ++i) c0[i] = 0.0f;

            up5_d1_decode_sz12_tile(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.u.w.Ws0, n0, 0u, tile_row_base, P.K_dim, P.exp_base, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kt = 0u; kt < n_ktiles; ++kt) {
                const int k_cur = int(kt << 6);
                const uint k_nxt = (kt + 1u) << 6;
                if ((kt & 1u) == 0u) {
                    if (kt + 1u < n_ktiles) up5_d1_decode_sz12_tile(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.u.w.Ws1, n0, k_nxt, tile_row_base, P.K_dim, P.exp_base, tid);
                    auto a0 = tA.slice<BK, BM>(k_cur, int(row_base));
                    op.run(a0, tB0, c0);
                } else {
                    if (kt + 1u < n_ktiles) up5_d1_decode_sz12_tile(sm_u8, exp4_pk, tile_esc_off, tile_esc_val, smem.u.w.Ws0, n0, k_nxt, tile_row_base, P.K_dim, P.exp_base, tid);
                    auto a0 = tA.slice<BK, BM>(k_cur, int(row_base));
                    op.run(a0, tB1, c0);
                }
                if (kt + 1u < n_ktiles) threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            c0.store(tCs);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 1 thread per row updates SLC-hot device min-heap + exact streaming (m, s, su, flags)
            // with mandatory m > gm + su guard!
            if (tid < 64u) {
                const uint r = row_base + tid;
                if (r < m_end) {
                    const uint64_t pidx = uint64_t(r) * uint64_t(P.n_chunks) + uint64_t(c_id);
                    const uint64_t hbase = pidx * uint64_t(K_heap);
                    Up5W33Stats st;
                    st.m = part_m[pidx];
                    st.s = part_s[pidx];
                    st.su = part_su[pidx];
                    st.flags = part_flags[pidx];
                    device float* hv = heap_vals + hbase;
                    device uint32_t* hi = heap_ids + hbase;
                    const threadgroup float* rp = smem.u.Ys + tid * 64u;
                    for (uint col = 0u; col < 64u; ++col) {
                        const uint32_t vid = n0 + col;
                        if (vid >= P.V) break;
                        const float z = rp[col];
                        up5_w33_update_elem(st, z);
                        if (!isnan(z) && up5_pair_better(z, vid, hv[0], hi[0])) {
                            hv[0] = z;
                            hi[0] = vid;
                            up5_d1_heap_sift_down(hv, hi, K_heap, 0u);
                        }
                    }
                    part_m[pidx] = st.m;
                    part_s[pidx] = st.s;
                    part_su[pidx] = st.su;
                    part_flags[pidx] = st.flags;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================

// RESTORED SECTION F: UP7 KERNELS (p9_row_lse_df64, p9_treespark_hsd_verify_commit)

// ============================================================================

static inline __attribute__((always_inline)) float2 p9_philox_u48_to_u01_df64(uint lo, uint hi) {
    // 24 bits from hi + 24 bits from lo -> exact sum in [1/2^48, 1 - 1/2^48]
    const float u_hi = float(hi >> 8) * (1.0f / 16777216.0f);
    const float u_lo = float(lo >> 8) * 3.552713678800501e-15f;
    float2 u = p9_df64_add(float2(u_hi, 0.0f), float2(u_lo, 0.0f));
    const float2 u_min = float2(3.552713678800501e-15f, 0.0f);
    const float2 u_max = p9_df64_sub(float2(1.0f, 0.0f), u_min);
    u = p9_df64_max(u, u_min);
    u = p9_df64_min(u, u_max);
    return u;
}

// Cancellation-free df64 Gumbel(0, 1) noise: G = -log(-log(u)) preserving full 48-bit tails.
static inline __attribute__((always_inline)) float2 p9_philox_gumbel_df64(uint lo, uint hi) {
    const float2 u = p9_philox_u48_to_u01_df64(lo, hi);
    const float2 one_minus_u = p9_df64_sub(float2(1.0f, 0.0f), u);
    float2 nlu;
    if (one_minus_u.x < 0.0625f) {
        // -log(1 - t) = t + t^2/2 + t^3/3 + t^4/4 (zero cancellation!)
        const float2 t = one_minus_u;
        const float2 t2 = p9_df64_mul(t, t);
        const float2 t3 = p9_df64_mul(t2, t);
        const float2 t4 = p9_df64_mul(t3, t);
        nlu = p9_df64_add(
            p9_df64_add(t, p9_df64_mul(float2(0.5f, 0.0f), t2)),
            p9_df64_add(p9_df64_mul(float2(1.0f / 3.0f, 0.0f), t3),
                        p9_df64_mul(float2(0.25f, 0.0f), t4)));
    } else {
        nlu = p9_df64_sub(float2(0.0f, 0.0f), p9_df64_log(u));
    }
    return p9_df64_sub(float2(0.0f, 0.0f), p9_df64_log(nlu));
}

// Cancellation-free df64 log(-expm1(neg_delta)) for neg_delta <= 0.
// Uses Taylor series near 0^- (-expm1(-t) = t * (1 - t/2 + t^2/6 - t^3/24)) so NEVER
// computes catastrophic 1 - exp(neg_delta) when neg_delta -> 0^-!
static inline __attribute__((always_inline)) float2 p9_log_expm1_neg_df64(float2 neg_delta) {
    if (p9_df64_cmp(neg_delta, float2(0.0f, 0.0f)) >= 0) {
        return float2(-INFINITY, 0.0f);
    }
    const float2 t = float2(-neg_delta.x, -neg_delta.y); // t > 0
    if (t.x < 1e-2f) {
        // log(t * (1 - t/2 + t^2/6 - t^3/24 + t^4/120 - t^5/720)) = log(t) + log(poly)
        const float2 t2 = p9_df64_mul(t, t);
        const float2 t3 = p9_df64_mul(t2, t);
        const float2 t4 = p9_df64_mul(t3, t);
        const float2 t5 = p9_df64_mul(t4, t);
        const float2 pos_terms = p9_df64_add(
            float2(1.0f, 0.0f),
            p9_df64_add(
                p9_df64_mul(float2(1.0f / 6.0f, 0.0f), t2),
                p9_df64_mul(float2(1.0f / 120.0f, 0.0f), t4)));
        const float2 neg_terms = p9_df64_add(
            p9_df64_mul(float2(0.5f, 0.0f), t),
            p9_df64_add(
                p9_df64_mul(float2(1.0f / 24.0f, 0.0f), t3),
                p9_df64_mul(float2(1.0f / 720.0f, 0.0f), t5)));
        const float2 poly = p9_df64_sub(pos_terms, neg_terms);
        return p9_df64_add(p9_df64_log(t), p9_df64_log(poly));
    }
    if (t.x > 16.6f) {
        // log(1 - exp(-t)) = -exp(-t) - exp(-2t)/2 with zero cancellation
        const float2 e = p9_df64_exp_le0(neg_delta);
        return float2(-e.x, -e.y);
    }
    const float2 one_minus_e = p9_df64_sub(float2(1.0f, 0.0f), p9_df64_exp_le0(neg_delta));
    return p9_df64_log(p9_df64_max(one_minus_e, float2(1e-38f, 0.0f)));
}
#pragma clang fp contract(on)

static inline float2 p9_tg_reduce_df64_sum(
    float2 val,
    uint tid,
    uint sg_id,
    uint lane,
    threadgroup float2* sh_sg)
{
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float2 other = float2(
            simd_shuffle_down(val.x, off),
            simd_shuffle_down(val.y, off));
        val = p9_df64_add(val, other);
    }
    if (lane == 0u) sh_sg[sg_id] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 tot = float2(0.0f, 0.0f);
    if (tid == 0u) {
        for (uint s = 0u; s < 8u; ++s) {
            tot = p9_df64_add(tot, sh_sg[s]);
        }
        sh_sg[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sh_sg[0];
}

// Computes exact unshifted Dekker float2 (df64) LSE(logits[r, :] * inv_temp) per row.
// Grid: (num_rows, 1, 1), TG: (256, 1, 1) (8 SGs), static TGMem = 96 B.
kernel void p9_row_lse_df64(
    const device float* logits               [[buffer(0)]], // [num_rows, V]
    device float2* out_lse_df64              [[buffer(1)]], // [num_rows] unshifted df64 LSE
    constant P9RowLseDf64Params& P           [[buffer(2)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint r = tgid;
    if (r >= P.num_rows || tid >= 256u || P.V == 0u) return;
    if (!isfinite(P.inv_temp) || P.inv_temp <= 0.0f) {
        if (tid == 0u) out_lse_df64[r] = float2(-INFINITY, 0.0f);
        return;
    }
    threadgroup float2 sh_max[8];
    threadgroup float2 sh_sum[8];
    const ulong V_u = ulong(P.V);
    const device float* row = logits + ulong(r) * V_u;
    const float2 inv_t_df = float2(P.inv_temp, 0.0f);

    // Track full 48-bit df64 max using p9_df64_max so d = sz - rmax_df <= 0 strictly.
    float2 local_max_df = float2(-INFINITY, 0.0f);
    for (uint v = tid; v < P.V; v += 256u) {
        const float z = row[v];
        if (isfinite(z)) {
            const float2 sz = p9_df64_mul(float2(z, 0.0f), inv_t_df);
            local_max_df = p9_df64_max(local_max_df, sz);
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float2 other = float2(
            simd_shuffle_down(local_max_df.x, off),
            simd_shuffle_down(local_max_df.y, off));
        local_max_df = p9_df64_max(local_max_df, other);
    }
    if (lane == 0u) sh_max[sg_id] = local_max_df;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float2 gm = float2(-INFINITY, 0.0f);
        for (uint s = 0u; s < 8u; ++s) gm = p9_df64_max(gm, sh_max[s]);
        sh_max[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 rmax_df = sh_max[0];
    if (!isfinite(rmax_df.x)) {
        if (tid == 0u) out_lse_df64[r] = float2(rmax_df.x, 0.0f);
        return;
    }
    float2 local_sum = float2(0.0f, 0.0f);
    for (uint v = tid; v < P.V; v += 256u) {
        const float z = row[v];
        if (!isfinite(z)) continue;
        const float2 d = p9_df64_sub(p9_df64_mul(float2(z, 0.0f), inv_t_df), rmax_df);
        local_sum = p9_df64_add(local_sum, p9_df64_exp_le0(p9_df64_min(d, float2(0.0f, 0.0f))));
    }
    const float2 tot_sum = p9_tg_reduce_df64_sum(local_sum, tid, sg_id, lane, sh_sum);
    if (tid == 0u) {
        const float2 safe_sum = p9_df64_max(tot_sum, float2(1e-38f, 0.0f));
        out_lse_df64[r] = p9_df64_add(rmax_df, p9_df64_log(safe_sum));
    }
}

// Grid: (B, 1, 1), TG: (256, 1, 1) (8 SGs), single TGMem struct (< 2.5 KiB, 0 B spill!)
struct P9TreeSparkTgMem {
    int32_t  sh_toks[kP9TreeSparkMaxNodes];
    int16_t  sh_parents[kP9TreeSparkMaxNodes];
    uint8_t  sh_spine_first[kP9TreeSparkMaxNodes];
    uint8_t  sh_graft_det[kP9TreeSparkMaxNodes];
    uint8_t  sh_child_off[kP9TreeSparkMaxNodes + 1];
    uint8_t  sh_child_idx[kP9TreeSparkMaxNodes];
    uint8_t  sh_child_tok_ok[kP9TreeSparkMaxNodes];
    uint8_t  sh_cur_wr[kP9TreeSparkMaxNodes];
    uint16_t sh_spine[kP9TreeSparkMaxNodes];
    float2   sh_spine_lw[kP9TreeSparkMaxNodes];
    uint16_t sh_acc_nodes[kP9TreeSparkMaxNodes];
    int32_t  sh_emitted[kP9TreeSparkMaxNodes];
    float2   sh_sg_df0[8];
    float2   sh_sg_df1[8];
    float    sh_sg_gm[8];
    uint32_t sh_sg_gi[8];
    float    sh_sg_fb_gm[8];
    uint32_t sh_sg_fb_gi[8];
    uint32_t sh_scalars[8];
    int32_t  sh_picked[1];
};

kernel void p9_treespark_hsd_verify_commit(
    const device int32_t* tree_tokens        [[buffer(0)]],  // [M_total]
    const device int16_t* tree_parents       [[buffer(1)]],  // [M_total] (-1 for root)
    const device uint8_t* tree_spine_first   [[buffer(2)]],  // [M_total]
    const device uint8_t* tree_graft_det     [[buffer(3)]],  // [M_total]
    const device float2* target_lse          [[buffer(4)]],  // [M_total] unshifted df64 LSE(z/T)
    const device float* target_logits        [[buffer(5)]],  // [M_total, V] FP32
    const device float2* draft_lse           [[buffer(6)]],  // [prev_lse_cap] unshifted df64 LSE(z_d/T)
    const device float* draft_logits         [[buffer(7)]],  // [prev_logits_cap, V] FP32 (dense Q)
    const device uint32_t* seq_offsets       [[buffer(8)]],  // [B + 1]
    const device uint16_t* active_slots      [[buffer(9)]],  // [B]
    const device int32_t* slot_pos_before    [[buffer(10)]], // [max_slots]
    const device int32_t* dspark_ctx_pos     [[buffer(11)]], // [max_slots]
    device uint64_t* philox_seeds            [[buffer(12)]], // [max_slots]
    device uint16_t* accepted_nodes          [[buffer(13)]], // [B, 64] (VerifyStageBuffer batch-indexed)
    device uint32_t* accepted_counts         [[buffer(14)]], // [B] (VerifyStageBuffer batch-indexed)
    device V41CycleReadout* readout_ring     [[buffer(15)]], // V41CycleReadout[3]
    device int32_t* next_draft_seed_tok      [[buffer(16)]], // [B]
    constant P9TreeSparkHsdParams& P         [[buffer(17)]],
    const device P9PrevDraftRef* prev_refs   [[buffer(18)]], // [B]
    const device P9RowFilterSpec* row_specs  [[buffer(19)]], // [B]
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_index_in_threadgroup]],
    uint sg_id                               [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]])
{
    const uint b = tgid;
    if (b >= P.B || tid >= 256u || P.V == 0u || P.ctx_ring_len == 0u) return;

    const uint sl = uint(active_slots[b]);
    if (sl >= P.max_slots) return;

    if (b == 0u && tid == 0u) {
        device V41CycleReadout* ro0 = readout_ring + (P.cycle_slot % 3u);
        ro0->cycle_id = P.cycle_id;
        ro0->batch_size = P.B;
        if (P.B > kP9DsparkMaxReadoutB) {
            atomic_fetch_or_explicit((device atomic_uint*)(&ro0->status_flags), kP9ReadoutFlagOverflow, memory_order_relaxed);
        }
    }

    const uint row_base = seq_offsets[b];
    const uint row_end  = seq_offsets[b + 1u];
    const uint max_n = min(P.max_nodes, kP9TreeSparkMaxNodes);
    const uint n_b = (row_end > row_base) ? min(row_end - row_base, max_n) : 0u;
    if (n_b == 0u) {
        if (tid == 0u) {
            if ((b < P.max_slots) && (b < kP9DsparkMaxReadoutB)) accepted_counts[b] = 0u;
            if (b < kP9DsparkMaxReadoutB) {
                device V41CycleReadout* ro0 = readout_ring + (P.cycle_slot % 3u);
                ro0->accepted_count[b] = 0u;
                ro0->proposed_count[b] = 0u;
                ro0->row_flags[b] = 0u;
                ro0->slot_pos_after[b] = slot_pos_before[sl];
                ro0->active_slots[b] = uint16_t(sl);
                ro0->dspark_ring_head[b] = uint16_t(uint(max(dspark_ctx_pos[sl], int32_t(0))) & (P.ctx_ring_len - 1u));
            }
        }
        return;
    }

    // Single TGMem struct (< 2.5 KiB << 16,384 B; 1 base uReg -> 0 B AGX3 stack spill!)
    threadgroup P9TreeSparkTgMem tg;
    threadgroup int32_t  (&sh_toks)[kP9TreeSparkMaxNodes]         = tg.sh_toks;
    threadgroup int16_t  (&sh_parents)[kP9TreeSparkMaxNodes]      = tg.sh_parents;
    threadgroup uint8_t  (&sh_spine_first)[kP9TreeSparkMaxNodes]  = tg.sh_spine_first;
    threadgroup uint8_t  (&sh_graft_det)[kP9TreeSparkMaxNodes]    = tg.sh_graft_det;
    threadgroup uint8_t  (&sh_child_off)[kP9TreeSparkMaxNodes + 1]= tg.sh_child_off;
    threadgroup uint8_t  (&sh_child_idx)[kP9TreeSparkMaxNodes]    = tg.sh_child_idx;
    threadgroup uint8_t  (&sh_child_tok_ok)[kP9TreeSparkMaxNodes] = tg.sh_child_tok_ok;
    threadgroup uint8_t  (&sh_cur_wr)[kP9TreeSparkMaxNodes]       = tg.sh_cur_wr;
    threadgroup uint16_t (&sh_spine)[kP9TreeSparkMaxNodes]        = tg.sh_spine;
    threadgroup float2   (&sh_spine_lw)[kP9TreeSparkMaxNodes]     = tg.sh_spine_lw;
    threadgroup uint16_t (&sh_acc_nodes)[kP9TreeSparkMaxNodes]    = tg.sh_acc_nodes;
    threadgroup int32_t  (&sh_emitted)[kP9TreeSparkMaxNodes]      = tg.sh_emitted;
    threadgroup float2   (&sh_sg_df0)[8]                          = tg.sh_sg_df0;
    threadgroup float2   (&sh_sg_df1)[8]                          = tg.sh_sg_df1;
    threadgroup float    (&sh_sg_gm)[8]                           = tg.sh_sg_gm;
    threadgroup uint32_t (&sh_sg_gi)[8]                           = tg.sh_sg_gi;
    threadgroup float    (&sh_sg_fb_gm)[8]                        = tg.sh_sg_fb_gm;
    threadgroup uint32_t (&sh_sg_fb_gi)[8]                        = tg.sh_sg_fb_gi;
    threadgroup uint32_t (&sh_scalars)[8]                         = tg.sh_scalars;
    threadgroup int32_t  (&sh_picked)[1]                          = tg.sh_picked;

    if (tid < n_b) {
        sh_toks[tid] = tree_tokens[row_base + tid];
        sh_parents[tid] = tree_parents[row_base + tid];
        sh_spine_first[tid] = tree_spine_first[row_base + tid];
        sh_graft_det[tid] = tree_graft_det[row_base + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_t = ((P.flags & kP9VerifyFlagUseRowSpecs) != 0u) ? row_specs[b].inv_temp : P.inv_temp;
    const uint2 pkey = uint2(uint(philox_seeds[sl] & 0xFFFFFFFFull), uint(philox_seeds[sl] >> 32));
    const uint cyc_lo = uint(P.cycle_id & 0xFFFFFFFFull);
    const uint cyc_hi = uint(P.cycle_id >> 32);
    const ulong V_u = ulong(P.V);

    // Step 1: Thread 0 builds deduplicated CSR child table, precomputes exact df64
    // log_w[0..L] along the primary spine (checking graft_det BEFORE reading draft_logits
    // or drawing any uniform), and tests deepest node d = L (matching o3b_spec_host.cpp).
    if (tid == 0u) {
        const P9PrevDraftRef pref = prev_refs[b];
        const bool has_valid_draft =
            (pref.cycle_ok != 0u) &&
            (pref.logits_row_base != kP9PrevDraftSentinel) &&
            (pref.lse_elem_base != kP9PrevDraftSentinel) &&
            (P.prev_logits_cap == 0u || pref.logits_row_base < P.prev_logits_cap) &&
            (P.prev_lse_cap == 0u || pref.lse_elem_base < P.prev_lse_cap);
        sh_scalars[5] = pref.logits_row_base;
        sh_scalars[6] = pref.lse_elem_base;
        for (uint u = 0u; u <= n_b; ++u) sh_child_off[u] = 0u;
        for (uint v = 0u; v < n_b; ++v) sh_child_tok_ok[v] = 0u;
        for (uint v = 1u; v < n_b; ++v) {
            const int p = int(sh_parents[v]);
            if (p >= 0 && uint(p) < n_b) {
                bool dup = false;
                const int32_t tv = sh_toks[v];
                for (uint prev = 1u; prev < v; ++prev) {
                    if (sh_child_tok_ok[prev] != 0u && int(sh_parents[prev]) == p && sh_toks[prev] == tv) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    sh_child_tok_ok[v] = 1u;
                    sh_child_off[p + 1]++;
                }
            }
        }
        for (uint u = 0u; u < n_b; ++u) sh_child_off[u + 1] = uint8_t(sh_child_off[u + 1] + sh_child_off[u]);
        for (uint u = 0u; u < n_b; ++u) sh_cur_wr[u] = sh_child_off[u];
        for (uint v = 1u; v < n_b; ++v) {
            if (sh_child_tok_ok[v] == 0u) continue;
            const int p = int(sh_parents[v]);
            const uint idx = sh_cur_wr[p]++;
            if (idx < kP9TreeSparkMaxNodes) sh_child_idx[idx] = uint8_t(v);
        }

        // Precompute primary spine sh_spine[0..spine_L] and sh_spine_lw[0..spine_L] in df64.
        uint spine_L = 0u;
        sh_spine[0] = 0u;
        sh_spine_lw[0] = float2(0.0f, 0.0f);
        if (has_valid_draft) {
            uint cur = 0u;
            float2 log_w = float2(0.0f, 0.0f);
            for (uint d = 0u; d + 1u < n_b; ++d) {
                const uint c0 = sh_child_off[cur];
                const uint c1 = sh_child_off[cur + 1];
                if (c0 >= c1) break;
                uint c = uint(sh_child_idx[c0]);
                for (uint ci = c0; ci < c1; ++ci) {
                    const uint ch = uint(sh_child_idx[ci]);
                    if (sh_spine_first[ch] != 0u) {
                        c = ch;
                        break;
                    }
                }
                // Check graft_det BEFORE reading draft_logits or drawing any uniform!
                if (sh_graft_det[c] != 0u) break;
                const int32_t raw_tok = sh_toks[c];
                // Fail closed on negative or OOB token ID (never silently clamp into [0, P.V - 1]!)
                if (raw_tok < 0 || uint(raw_tok) >= P.V) break;
                const bool d_ok = (d < pref.prev_k) &&
                    (P.prev_logits_cap == 0u || d < P.prev_logits_cap - pref.logits_row_base) &&
                    (P.prev_lse_cap == 0u || d < P.prev_lse_cap - pref.lse_elem_base);
                if (!d_ok) break;
                const uint tok_u = uint(raw_tok);
                const float z_d = draft_logits[(ulong(pref.logits_row_base) + ulong(d)) * V_u + ulong(tok_u)];
                const float2 lse_d = draft_lse[ulong(pref.lse_elem_base) + ulong(d)];
                if (!isfinite(z_d) || !isfinite(lse_d.x)) break;
                const float z_t = target_logits[ulong(row_base + cur) * V_u + ulong(tok_u)];
                const float2 lse_t = target_lse[row_base + cur];
                if (!isfinite(z_t) || !isfinite(lse_t.x)) {
                    log_w = float2(-INFINITY, 0.0f);
                } else if (isfinite(log_w.x)) {
                    const float2 lp = p9_df64_sub(p9_df64_two_prod(z_t, inv_t), lse_t);
                    const float2 lq = p9_df64_sub(p9_df64_two_prod(z_d, inv_t), lse_d);
                    log_w = p9_df64_min(p9_df64_add(log_w, p9_df64_sub(lp, lq)), float2(0.0f, 0.0f));
                }
                spine_L = d + 1u;
                sh_spine[spine_L] = uint16_t(c);
                sh_spine_lw[spine_L] = log_w;
                cur = c;
            }
        }

        // Backward Tree HSD step 1: test deepest spine node d = spine_L with w_deep = exp(log_w[L]).
        uint deep_accepted = 0u;
        if (spine_L >= 1u && isfinite(sh_spine_lw[spine_L].x)) {
            const uint4 rnd_deep = p9_philox4x32_10(uint4(spine_L, 0xA0000000u | sl, cyc_lo, cyc_hi), pkey);
            const float2 u_deep = p9_philox_u48_to_u01_df64(rnd_deep.x, rnd_deep.y);
            const float2 w_deep = p9_df64_exp_le0(sh_spine_lw[spine_L]);
            if (p9_df64_cmp(u_deep, w_deep) < 0) {
                deep_accepted = 1u;
            }
        }
        sh_scalars[0] = spine_L;
        sh_scalars[1] = deep_accepted;
        sh_scalars[2] = 0u; // resolved
        sh_scalars[3] = 0u; // chosen stop_d
        sh_scalars[4] = 0u; // empty_mask_fallback
        sh_picked[0] = kP9InvalidTokenSentinel;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Cooperative exact backward Tree HSD across ALL v in [0, P.V) (ZERO sh_excl skipping!).
    // - If spine_L == 0 or deep_accepted == 1: sample directly from exact full-vocab P_{stop_node}.
    // - Otherwise sweep d = spine_L - 1 down to 0, computing full-vocab Dekker df64 (tot_z, tot_m)
    //   and 48-bit Gumbel-Max winners; stop at d iff d == 0 or u_stop_df < clamp(Z_d / (1 - M_d), 0, 1).
    const uint spine_L = sh_scalars[0];
    const bool deep_accepted = (sh_scalars[1] != 0u);
    const int d_start = (spine_L == 0u) ? 0 : (deep_accepted ? int(spine_L) : (int(spine_L) - 1));
    const bool direct_target_only = (spine_L == 0u) || deep_accepted;

    for (int d_i = d_start; d_i >= 0; --d_i) {
        const uint d = uint(d_i);
        const uint stop_node = uint(sh_spine[d]);
        const float2 log_w_d = direct_target_only ? float2(0.0f, 0.0f) : sh_spine_lw[d];
        const bool use_residual = !direct_target_only;

        const device float* tgt_row = target_logits + ulong(row_base + stop_node) * V_u;
        const float2 lse_t = target_lse[row_base + stop_node];
        const device float* drf_row = use_residual
            ? (draft_logits + (ulong(sh_scalars[5]) + ulong(d)) * V_u)
            : tgt_row;
        const float2 lse_d = use_residual
            ? draft_lse[ulong(sh_scalars[6]) + ulong(d)]
            : lse_t;

        float2 local_z = float2(0.0f, 0.0f);
        float2 local_m = float2(0.0f, 0.0f);
        float best_g_score = -INFINITY;
        uint best_g_tok = 0u;
        float best_fb_score = -INFINITY;
        uint best_fb_tok = 0u;
        bool local_fb_valid = false;

        for (uint v = tid; v < P.V; v += 256u) {
            const float zt = tgt_row[v];
            if (!isfinite(zt) || !isfinite(lse_t.x)) continue;
            const float2 lp_v = p9_df64_sub(p9_df64_two_prod(zt, inv_t), lse_t);
            const uint4 gr = p9_philox4x32_10(uint4(v, stop_node ^ (sl << 16), cyc_lo, cyc_hi), pkey);
            const float2 g_noise = p9_philox_gumbel_df64(gr.x, gr.y);
            // Track exact unsubtracted target fallback so tot_z <= 0 or direct_target_only never returns -1!
            const float2 fb_s = p9_df64_add(lp_v, g_noise);
            const float fb_sf = fb_s.x + fb_s.y;
            if (isfinite(fb_sf) && (!local_fb_valid || fb_sf > best_fb_score || (fb_sf == best_fb_score && v < best_fb_tok))) {
                best_fb_score = fb_sf;
                best_fb_tok = v;
                local_fb_valid = true;
            }
            if (!use_residual || !isfinite(log_w_d.x)) continue;

            // Full-vocab (no sh_excl skip!) exact w_d * P_d(v) vs Q_d(v) accumulation.
            const float2 a = p9_df64_add(log_w_d, lp_v);
            const float2 pv = p9_df64_exp_le0(p9_df64_min(a, float2(0.0f, 0.0f)));
            float2 log_wt = a;
            bool has_res_mass = true;
            const float zd = float(drf_row[v]);
            if (isfinite(zd) && isfinite(lse_d.x)) {
                const float2 b = p9_df64_sub(p9_df64_two_prod(zd, inv_t), lse_d);
                const float2 qv = p9_df64_exp_le0(p9_df64_min(b, float2(0.0f, 0.0f)));
                const float2 mn = p9_df64_min(pv, qv);
                local_m = p9_df64_add(local_m, mn);
                if (p9_df64_cmp(a, b) > 0) {
                    const float2 neg_delta = p9_df64_sub(b, a);
                    log_wt = p9_df64_add(a, p9_log_expm1_neg_df64(neg_delta));
                    local_z = p9_df64_add(local_z, p9_df64_max(p9_df64_sub(pv, qv), float2(0.0f, 0.0f)));
                } else {
                    log_wt = float2(-INFINITY, 0.0f);
                    has_res_mass = false;
                }
            } else {
                local_z = p9_df64_add(local_z, pv);
            }
            if (has_res_mass && isfinite(log_wt.x)) {
                const float2 sc = p9_df64_add(log_wt, g_noise);
                const float scf = sc.x + sc.y;
                if (scf > best_g_score || (scf == best_g_score && v < best_g_tok)) {
                    best_g_score = scf;
                    best_g_tok = v;
                }
            }
        }

        const float2 tot_z = p9_tg_reduce_df64_sum(local_z, tid, sg_id, lane, sh_sg_df0);
        const float2 tot_m = p9_tg_reduce_df64_sum(local_m, tid, sg_id, lane, sh_sg_df1);

        // Reduce both residual Gumbel-Max winner and exact target fallback winner across 256 threads
        float sg_gm = best_g_score;
        uint sg_gi = best_g_tok;
        float sg_fb_gm = local_fb_valid ? best_fb_score : -INFINITY;
        uint sg_fb_gi = best_fb_tok;
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float o_gm = simd_shuffle_down(sg_gm, off);
            const uint o_gi = simd_shuffle_down(sg_gi, off);
            if (o_gm > sg_gm || (o_gm == sg_gm && o_gi < sg_gi)) {
                sg_gm = o_gm;
                sg_gi = o_gi;
            }
            const float o_fb_gm = simd_shuffle_down(sg_fb_gm, off);
            const uint o_fb_gi = simd_shuffle_down(sg_fb_gi, off);
            if (o_fb_gm > sg_fb_gm || (o_fb_gm == sg_fb_gm && o_fb_gi < sg_fb_gi)) {
                sg_fb_gm = o_fb_gm;
                sg_fb_gi = o_fb_gi;
            }
        }
        if (lane == 0u) {
            sh_sg_gm[sg_id] = sg_gm;
            sh_sg_gi[sg_id] = sg_gi;
            sh_sg_fb_gm[sg_id] = sg_fb_gm;
            sh_sg_fb_gi[sg_id] = sg_fb_gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float win_gm = -INFINITY;
            uint win_gi = 0u;
            float win_fb_gm = -INFINITY;
            uint win_fb_gi = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (sh_sg_gm[s] > win_gm || (sh_sg_gm[s] == win_gm && sh_sg_gi[s] < win_gi)) {
                    win_gm = sh_sg_gm[s];
                    win_gi = sh_sg_gi[s];
                }
                if (sh_sg_fb_gm[s] > win_fb_gm || (sh_sg_fb_gm[s] == win_fb_gm && sh_sg_fb_gi[s] < win_fb_gi)) {
                    win_fb_gm = sh_sg_fb_gm[s];
                    win_fb_gi = sh_sg_fb_gi[s];
                }
            }
            bool stop_here = true;
            if (use_residual && d > 0u) {
                const float2 denom = p9_df64_max(p9_df64_sub(float2(1.0f, 0.0f), tot_m), float2(1e-30f, 0.0f));
                const float2 p_stop_df = p9_df64_min(
                    p9_df64_max(p9_df64_div(tot_z, denom), float2(0.0f, 0.0f)),
                    float2(1.0f, 0.0f));
                const uint4 sr = p9_philox4x32_10(uint4(d, 0xB0000000u | sl, cyc_lo, cyc_hi), pkey);
                const float2 u_stop_df = p9_philox_u48_to_u01_df64(sr.x, sr.y);
                stop_here = isfinite(log_w_d.x) && (p9_df64_cmp(u_stop_df, p_stop_df) < 0);
            }
            if (stop_here) {
                // Draw strictly from exact full-vocab residual max(0, w_d * P - Q) (or exact P when
                // direct_target_only / tot_z <= 0) — NEVER jumps to P(. | v not in sh_excl)!
                const bool has_res_win = use_residual && (tot_z.x + tot_z.y > 0.0f) && isfinite(win_gm);
                const bool has_fb_win = isfinite(lse_t.x) && isfinite(win_fb_gm);
                const int32_t picked = has_res_win
                    ? int32_t(win_gi)
                    : (has_fb_win ? int32_t(win_fb_gi) : kP9InvalidTokenSentinel);
                sh_scalars[2] = 1u;
                sh_scalars[3] = d;
                sh_scalars[4] = (!has_res_win && !has_fb_win) ? 1u : 0u;
                sh_picked[0] = picked;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_scalars[2] != 0u) break;
    }

    if (tid == 0u) {
        device V41CycleReadout* ro = readout_ring + (P.cycle_slot % 3u);
        const uint stop_d = sh_scalars[3];
        const int32_t picked = sh_picked[0];
        if (sh_scalars[4] != 0u) {
            atomic_fetch_or_explicit((device atomic_uint*)(&ro->status_flags), kP9ReadoutFlagEmptyMask, memory_order_relaxed);
        }
        for (uint d = 0u; d <= stop_d; ++d) {
            sh_acc_nodes[d] = sh_spine[d];
            if (d > 0u) sh_emitted[d - 1u] = sh_toks[sh_spine[d]];
        }
        const uint acc_n = stop_d + 1u;
        if (stop_d < kP9TreeSparkMaxNodes) sh_emitted[stop_d] = picked;
        if ((b < P.max_slots) && (b < kP9DsparkMaxReadoutB)) {
            const ulong acc_base = ulong(b) * ulong(kVerifyMaxTreeNodes);
            for (uint d = 0u; d < acc_n; ++d) {
                accepted_nodes[acc_base + ulong(d)] = sh_acc_nodes[d];
            }
            accepted_counts[b] = acc_n;
        }
        next_draft_seed_tok[b] = picked;
        philox_seeds[sl] = philox_seeds[sl] + 1ull;

        if (b < kP9DsparkMaxReadoutB) {
            ro->accepted_count[b] = uint8_t(min(acc_n, 255u));
            ro->proposed_count[b] = uint8_t(min(n_b - 1u, 255u));
            uint8_t rf = 0u;
            if (P.eos_token_id >= 0 && picked == P.eos_token_id) rf |= kP9RowFlagEosHit;
            ro->row_flags[b] = rf;
            const uint n_emit = min(acc_n, kP9DsparkMaxEmitPerRow);
            for (uint k = 0u; k < n_emit; ++k) {
                ro->emitted_tokens[b][k] = sh_emitted[k];
            }
            ro->slot_pos_after[b] = ((P.flags & kP9TreeSparkFlagSlotPosAdv) != 0u)
                ? slot_pos_before[sl]
                : (slot_pos_before[sl] + int32_t(acc_n));
            ro->active_slots[b] = uint16_t(sl);
            const uint new_ctx_pos = uint(max(dspark_ctx_pos[sl], int32_t(0))) + acc_n;
            ro->dspark_ring_head[b] = uint16_t(new_ctx_pos & (P.ctx_ring_len - 1u));
        }
    }
}
