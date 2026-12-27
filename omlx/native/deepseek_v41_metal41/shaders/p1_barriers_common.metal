// SPDX-License-Identifier: MIT
// Pillar 1: Metal 4.1 Direct-Dispatch Runtime Common Shaders & Barrier Primitives
// Target: Apple M5 Ultra (Mac17,15), MTLLanguageVersion4_1, MTLMathModeSafe (#4603)
// Single Source of Truth: includes canonical v41_metal41_abi.h directly (zero hand-mirrored structs).

#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#include "../include/v41_metal41_abi.h"
#include "../include/v41_ocp_mx_common.h"
#ifndef V41_TURBO_KV_CODEC_PREINCLUDED
#include "../include/v41_turbo_kv_codec.h"
#endif
#include "../include/v41_up5_dfly2_abi.h"

// UP3-P4 (B17): Runtime sp->max_batch helper (0 -> kMaxBatch fallback for legacy zero-init callers)
static inline uint32_t p1_eff_max_batch(uint32_t mb) {
    return (mb > 0u && mb <= kMaxBatch) ? mb : kMaxBatch;
}

// ============================================================================
// 1. <= 160-TG PERSISTENT coherent(device) SUPER-OP GRID BARRIER PRIMITIVE
// ============================================================================
// Verified live on M5 Ultra (rt2-d1/p01_true_m5_bw_and_barriers):
//   - <= kMaxPersistentTGs (160 TGs, 2 TGs/core VGPR-safe zone, safely below 320-TG cliff)
//   - 1.451 us/step cross-die coherent barrier (-31.5% vs 2.116 us external MTL4 barrier)
//   - Uses sense-reversing acquire/release atomic barrier with device memory fences.

struct V41CoherentBarrierState {
    device coherent(device) atomic_uint* arrival_count;
    device coherent(device) atomic_uint* sense_flag;
};

static inline void v41_coherent_grid_barrier(
    device coherent(device) atomic_uint* bar_cnt,
    device coherent(device) atomic_uint* bar_sense,
    thread uint32_t& local_sense,
    uint32_t num_tgs,
    uint tid)
{
    // Ensure all prior threadgroup writes to coherent(device) memory are globally visible.
    threadgroup_barrier(mem_flags::mem_device, memory_order_release, thread_scope_device);
    if (tid == 0u) {
        local_sense ^= 1u;
        uint32_t arrived =
            atomic_fetch_add_explicit(
                bar_cnt, 1u, memory_order_acq_rel, mem_flags::mem_device) +
            1u;
        if (arrived == num_tgs) {
            atomic_store_explicit(bar_cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(
                bar_sense, local_sense, memory_order_release, mem_flags::mem_device);
        } else {
            while (atomic_load_explicit(
                       bar_sense, memory_order_acquire, mem_flags::mem_device) !=
                   local_sense) {
                // Spin until final TG flips the global sense bit.
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device, memory_order_acquire, thread_scope_device);
}

// ============================================================================
// 2. CROSS-DIE PERSISTENT coherent(device) BARRIER VERIFICATION KERNEL
// ============================================================================
// TG[tg_id] reads the slot written in the prior round by TG[num_tgs - 1 - tg_id]
// (cross-die reversal on M5 Ultra UltraFusion dual-die fabric).

struct V41PersistBarrierVerifyArgs {
    device coherent(device) uint32_t* buf_a;
    device coherent(device) uint32_t* buf_b;
    device coherent(device) atomic_uint* bar_cnt;
    device coherent(device) atomic_uint* bar_sense;
    uint32_t n_u32;
    uint32_t n_rounds;
    uint32_t num_tgs;
    uint32_t _pad;
};

kernel void v41_p1_persist_barrier_verify(
    constant V41PersistBarrierVerifyArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (a.num_tgs == 0u || a.num_tgs > kMaxPersistentTGs) {
        return;
    }

    device coherent(device) uint32_t* buf_a = a.buf_a;
    device coherent(device) uint32_t* buf_b = a.buf_b;
    device coherent(device) atomic_uint* bar_cnt = a.bar_cnt;
    device coherent(device) atomic_uint* bar_sense = a.bar_sense;

    uint32_t sense = 0u;
    uint32_t n = a.n_u32;
    uint32_t gsz = a.num_tgs * tg_size;
    uint32_t rev_tg = a.num_tgs - 1u - tg_id;
    uint32_t my_idx = tg_id * tg_size + tid;
    uint32_t rd_idx = rev_tg * tg_size + tid;

    for (uint32_t r = 0u; r < a.n_rounds; ++r) {
        device coherent(device) uint32_t* src = (r & 1u) ? buf_b : buf_a;
        device coherent(device) uint32_t* dst = (r & 1u) ? buf_a : buf_b;
        if (gsz >= n) {
            if (my_idx < n) {
                dst[my_idx] = src[n - 1u - my_idx] + 1u;
            }
        } else {
            for (uint32_t off = 0u; off < n; off += gsz) {
                uint32_t wi = off + my_idx;
                uint32_t ri = off + rd_idx;
                if (wi < n && ri < n) {
                    dst[wi] = src[ri] + 1u;
                }
            }
        }
        if (r + 1u < a.n_rounds) {
            v41_coherent_grid_barrier(bar_cnt, bar_sense, sense, a.num_tgs, tid);
        }
    }
}

// ============================================================================
// 3. STEP DESCRIPTOR ([[buffer(0)]]) + STATIC OP ARGS ([[buffer(1)]]) KERNEL
// ============================================================================
// Verifies triple-buffered 256 KiB StepDescriptor + 61,440 B StaticOpArgsTable
// binding contract in a single MTL4CommandBuffer / MTL4ComputeCommandEncoder.

struct V41StepVerifyReceipt {
    uint64_t magic;
    uint64_t step_id;
    uint64_t io_ptrs_xor;
    uint32_t slot_idx;
    uint32_t batch_size_b;
    uint32_t total_tokens_m;
    uint32_t num_dynamic_ops;
    uint32_t op_checksum;
    uint32_t static_checksum;
    uint32_t dispatch_count;
    uint32_t engram_mode;
};

kernel void v41_p1_step_dispatch_verify(
    device const StepDescriptor& sd [[buffer(0)]],
    device const StaticOpArgsTable& st [[buffer(1)]],
    device const LayerWeightPtrs* layers [[buffer(2)]],
    device const ModelGlobalWeightPtrs& glob [[buffer(3)]],
    device const BatchedV41StatePool& pool [[buffer(4)]],
    constant uint32_t& dispatch_op_idx [[buffer(6)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    if (sd.header.diag_canary_gpu_ptr == 0ULL) {
        return;
    }

    device V41StepVerifyReceipt* out =
        reinterpret_cast<device V41StepVerifyReceipt*>(sd.header.diag_canary_gpu_ptr);

    uint32_t op_idx = dispatch_op_idx;
    uint32_t dyn_chk = 0u;
    uint32_t sta_chk = 0u;
    if (op_idx < sd.header.num_dynamic_ops && op_idx < kMaxDynamicOpsPerStep) {
        OpArgs op = sd.ops[op_idx];
        dyn_chk = op.m_or_b ^ (op.n_dim * 2654435761u) ^ op.k_dim ^ op.layer_idx ^ op.op_kind;
        uint32_t li = op.layer_idx < kNumLayers ? op.layer_idx : 0u;
        uint32_t si = op.op_kind < kMaxStaticOpsPerLayer ? op.op_kind : 0u;
        StaticOpArgs sa = st.ops[li][si];
        sta_chk = sa.n_dim ^ (sa.k_dim * 40503u) ^ sa.layer_idx ^ sa.op_kind;
        if (layers != nullptr && li < kNumLayers) {
            sta_chk ^= uint32_t(layers[li].c4_exp_base);
        }
    }
    sta_chk ^= uint32_t(glob.head_sz12_exp_base) ^ pool.page_rows;

    out->magic = sd.header.diag_magic;
    out->step_id = sd.header.step_id;
    out->io_ptrs_xor = sd.header.input_ids_gpu_ptr ^ sd.header.logits_out_gpu_ptr ^
                       sd.header.image_mask_gpu_ptr ^ sd.header.rope_pos_gpu_ptr;
    out->slot_idx = sd.header.slot_idx;
    out->batch_size_b = sd.header.batch_size_b;
    out->total_tokens_m = sd.header.total_tokens_m;
    out->num_dynamic_ops = sd.header.num_dynamic_ops;
    out->op_checksum ^= dyn_chk;
    out->static_checksum ^= sta_chk;
    out->dispatch_count += 1u;
    out->engram_mode = sd.header.engram_mode;
}

// ============================================================================
// 4. FULL-ENTROPY SPLITMIX64 PRNG FILLER & >= 2048-4096 TG uint4 x 4 STREAMER
// ============================================================================

struct V41PrngFillArgs {
    device uint4* dst;
    uint64_t vec4_count;
    uint32_t seed;
    uint32_t _pad;
};

kernel void v41_p1_fill_prng_u4(
    constant V41PrngFillArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]],
    uint nthreads [[threads_per_grid]])
{
    device uint4* ptr = a.dst;
    uint64_t count = a.vec4_count;
    uint64_t seed_mix = uint64_t(a.seed) * 0xbf58476d1ce4e5b9ULL;
    for (uint64_t i = uint64_t(tid); i < count; i += uint64_t(nthreads)) {
        uint64_t z = ((i + 1ULL) * 0x9e3779b97f4a7c15ULL) ^ seed_mix;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= (z >> 31);
        uint32_t w0 = uint32_t(z & 0xFFFFFFFFu);
        uint32_t w1 = uint32_t(z >> 32);
        ptr[i] = uint4(w0, w1, w0 ^ 0x517cc1b7u, w1 + 0x27d4eb2du);
    }
}

struct V41StreamSliceArgs {
    device const uint4* src;
    device uint32_t* out;
    uint64_t vec4_count;
};

// Contiguous per-TG uint4 x 4 unrolled streaming kernel.
// Verified live on M5 Ultra at 4,096 TGs x 256 threads: 988.20 GB/s med / 992.92 GB/s peak!
kernel void v41_p1_stream_u4x4(
    constant V41StreamSliceArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]])
{
    device const uint4* ptr = a.src;
    device uint32_t* out = a.out;

    uint64_t ept = (a.vec4_count + uint64_t(num_tgs) - 1ULL) / uint64_t(num_tgs);
    uint64_t st = uint64_t(tg_id) * ept;
    uint64_t en = min(st + ept, a.vec4_count);
    uint64_t stride = uint64_t(tg_size);

    uint4 a0 = uint4(0u);
    uint4 a1 = uint4(0u);
    uint4 a2 = uint4(0u);
    uint4 a3 = uint4(0u);

    uint64_t i = st + uint64_t(tid);
    for (; i + stride * 3ULL < en; i += stride * 4ULL) {
        a0 += ptr[i];
        a1 += ptr[i + stride];
        a2 += ptr[i + stride * 2ULL];
        a3 += ptr[i + stride * 3ULL];
    }
    for (; i < en; i += stride) {
        a0 += ptr[i];
    }
    uint4 v = (a0 + a1) + (a2 + a3);
    uint32_t sx = simd_sum(v.x + v.y + v.z + v.w);
    if (lane == 0u) {
        out[((tg_id << 3) + sid) & 16383u] = sx;
    }
}

// Sustained ALU FMA kick to wake M5 Ultra GPU + unified memory fabric out of idle P0/P7
// (~478 GB/s half-fabric droop) before pure-DRAM streaming benchmarks (which draw only ~25 W).
// Uses simd_sum across all 256 threads/TG so the Metal compiler cannot dead-code-eliminate
// lanes 1..255.
kernel void v41_p1_dvfs_fma_kick(
    device uint32_t* out [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sid [[simdgroup_index_in_threadgroup]])
{
    float4 a = float4(
        float((tg_id & 255u) + 1u) * 0.001123f,
        float(((tg_id >> 1) & 255u) + 1u) * 0.001237f,
        float(((tg_id >> 2) & 255u) + 1u) * 0.001361f,
        float(((tg_id >> 3) & 255u) + 1u) * 0.001489f);
    float4 b = float4(
        float(tid + 1u) * 0.000987f,
        float((tid ^ 85u) + 1u) * 0.000877f,
        float((tid ^ 170u) + 1u) * 0.000769f,
        float((tid ^ 255u) + 1u) * 0.000661f);
    const float4 c = float4(0.5001f, -0.4999f, 0.2503f, -0.2497f);
    const float4 k = float4(0.99991f, 0.99989f, 0.99983f, 0.99977f);
    for (uint i = 0u; i < 16384u; ++i) {
        a = fma(a, k, b);
        b = fma(b, k, c);
        a = fma(a, k, c);
        b = fma(b, k, -a * 0.0001f);
    }
    float s = simd_sum(a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w);
    if (lane == 0u) {
        out[((tg_id << 3) + sid) & 16383u] = as_type<uint32_t>(s);
    }
}

// ============================================================================
// 5. PAGE TOUCH (MAP_SHARED MMAP VERIFICATION) & POST-4GiB CANARY KERNELS
// ============================================================================

kernel void v41_p1_touch_pages(
    constant V41StreamSliceArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]],
    uint num_tgs [[threadgroups_per_grid]])
{
    uint64_t n_pages = (a.vec4_count * 16ULL) / 16384ULL;
    device const uint32_t* p = reinterpret_cast<device const uint32_t*>(a.src);
    device uint32_t* out = a.out;
    uint32_t acc = 0u;
    for (uint64_t pg = uint64_t(tg_id) * uint64_t(tg_size) + uint64_t(tid);
         pg < n_pages;
         pg += uint64_t(num_tgs) * uint64_t(tg_size)) {
        acc ^= p[pg * 4096ULL];
    }
    uint32_t s = simd_xor(acc);
    if ((tid & 31u) == 0u) {
        out[(tg_id * 8u + (tid >> 5)) & 16383u] = s;
    }
}

struct V41CanaryReadArgs {
    uint64_t buf_ptr;
    uint64_t byte_offset;
    uint64_t out_ptr;
};

kernel void v41_p1_read_u32_at_offset(
    constant V41CanaryReadArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    device const uint8_t* base = reinterpret_cast<device const uint8_t*>(a.buf_ptr);
    device const uint32_t* target =
        reinterpret_cast<device const uint32_t*>(base + a.byte_offset);
    device uint32_t* out = reinterpret_cast<device uint32_t*>(a.out_ptr);
    out[0] = target[0];
}

// ============================================================================
// 6. UNIFIED 40-LAYER FORWARD GLUE KERNELS (Milestone C, Exact Reference Math)
//    Zero Python/MLX fallthrough; all 40 layers run in ONE MTL4CommandBuffer!
// ============================================================================

static inline float v41_round_fp8_val(float a, int sc_e, float sc_f) {
    return v41_round_e4m3_act_quant_exp(a, sc_e, sc_f);
}

static inline float v41_fp4_to_f32(uint8_t nib) {
    return v41_fp4_e2m1_to_f32(nib);
}

// ============================================================================
// 6A. 0 B INLINE YaRN RoPE HELPERS (O3B-P0, compress_rope_theta=160000.0f, NO mscale)
//     Verified max_f32_ulp <= 3 across pos = 0..4,194,303 under MTLMathModeSafe.
// ============================================================================
static inline void v41_inline_yarn_rope_cs(
    uint32_t pos,
    uint32_t pair_idx,
    device const float* inv_freq,
    thread float& cs_out,
    thread float& sn_out)
{
    const float angle = float(pos) * inv_freq[pair_idx];
    float cs = 1.0f;
    const float sn = sincos(angle, cs);
    cs_out = cs;
    sn_out = sn;
}

static inline void v41_inline_yarn_rope_cs_params(
    uint32_t pos,
    uint32_t pair_idx,
    device const V41InlineRopeParams* rp,
    bool use_10k,
    thread float& cs_out,
    thread float& sn_out)
{
    device const float* inv_freq = use_10k ? rp->inv_freq_10k : rp->inv_freq_comp;
    v41_inline_yarn_rope_cs(pos, pair_idx, inv_freq, cs_out, sn_out);
}

static inline void v41_rope_rotate_pair_bf16(
    float a,
    float b,
    float cs,
    float sn,
    thread float& y0_out,
    thread float& y1_out)
{
    {
        #pragma clang fp contract(off)
        y0_out = float(bfloat(a * cs - b * sn));
        y1_out = float(bfloat(a * sn + b * cs));
    }
}

struct V41EvalInlineRopeArgs {
    uint64_t rope_params_ptr; // V41InlineRopeParams*
    uint64_t out_cos_ptr;     // [count, 32] float
    uint64_t out_sin_ptr;     // [count, 32] float
    uint32_t pos_base;
    uint32_t count;
    uint32_t use_10k;         // 1 = inv_freq_10k, 0 = inv_freq_comp (160K YaRN)
    uint32_t _pad;
};

kernel void v41_p1_eval_inline_rope(
    constant V41EvalInlineRopeArgs& a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= kRopePairs || gid.y >= a.count) return;
    device const V41InlineRopeParams* rp =
        reinterpret_cast<device const V41InlineRopeParams*>(a.rope_params_ptr);
    float cs = 1.0f, sn = 0.0f;
    v41_inline_yarn_rope_cs_params(a.pos_base + gid.y, gid.x, rp, (a.use_10k != 0u), cs, sn);
    const uint64_t idx = uint64_t(gid.y) * uint64_t(kRopePairs) + uint64_t(gid.x);
    reinterpret_cast<device float*>(a.out_cos_ptr)[idx] = cs;
    reinterpret_cast<device float*>(a.out_sin_ptr)[idx] = sn;
}

struct V41InitH4Args {
    uint64_t embed_ptr; // [M, D] bfloat
    uint64_t h4_ptr;    // [M, 4, D] bfloat
    uint64_t pre_ptr;   // [M, 4] float
    uint32_t M;
    uint32_t D;
};

kernel void v41_p1_init_h4_from_embed(
    constant V41InitH4Args& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    const uint64_t total = uint64_t(a.M) * uint64_t(a.D);
    if (uint64_t(tid) >= total) return;
    const uint32_t m = tid / a.D;
    const uint32_t d = tid % a.D;
    device const bfloat* emb = reinterpret_cast<device const bfloat*>(a.embed_ptr);
    device bfloat* h4 = reinterpret_cast<device bfloat*>(a.h4_ptr);
    const bfloat v = emb[tid];
    for (uint32_t s = 0u; s < kHcMult; ++s) {
        h4[(uint64_t(m) * kHcMult + s) * a.D + d] = v;
    }
    if (d == 0u) {
        device float* pre = reinterpret_cast<device float*>(a.pre_ptr);
        pre[m * kHcMult + 0u] = 1.0f;
        pre[m * kHcMult + 1u] = 0.0f;
        pre[m * kHcMult + 2u] = 0.0f;
        pre[m * kHcMult + 3u] = 0.0f;
    }
}

struct V41AttnMidArgs {
    uint64_t qa_ptr;           // [M, 1280] bfloat
    uint64_t kv_in_ptr;        // [M, 512] bfloat
    uint64_t q_nw_ptr;         // [1280] bfloat
    uint64_t kv_nw_ptr;        // [512] bfloat
    uint64_t cos_ptr;          // [*, 32] float
    uint64_t sin_ptr;          // [*, 32] float
    uint64_t pos_ptr;          // [M] int32
    uint64_t qr_ptr;           // [M, 1280] bfloat (RMSNorm output)
    uint64_t qr_aq_ptr;        // [M, 1280] bfloat (group-32 MXFP8 act_quant output)
    uint64_t kv_pack_ptr;      // [M, 528] uint8 (packed FP8 + UE8M0)
    uint64_t win_ring_ptr;     // Optional decode [40, 256, 128, 528] uint8 (0 -> prefill)
    uint64_t active_slots_ptr; // Optional decode [M] uint16
    uint32_t M;
    float    norm_eps;
    uint32_t layer_idx;
    uint32_t _pad;
    uint32_t max_batch;        // UP-6 PR-ABI-UP6: sp->max_batch stride (0 => kMaxBatch)
    uint32_t _pad_am[3];
};

// 2 parallel TGs per token (grid=(M, 2, 1), tpg=256):
//   tgid.y == 0: q_norm + group-32 act_quant (4 barriers: RAW/WAR/RAW + R15 guard on tg_red)
//   tgid.y == 1: kv_norm + RoPE(448..511) + pack_528 (+ fused decode win_ring write!)
kernel void v41_p1_attn_mid_norm_rope_pack(
    constant V41AttnMidArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint32_t m = tgid.x;
    if (m >= a.M) return;

    if (tgid.y == 0u) {
        device const bfloat* qa = reinterpret_cast<device const bfloat*>(a.qa_ptr) + uint64_t(m) * kQLoraRank;
        device const bfloat* q_nw = reinterpret_cast<device const bfloat*>(a.q_nw_ptr);
        device bfloat* qr_out = (a.qr_ptr != 0ULL)
            ? (reinterpret_cast<device bfloat*>(a.qr_ptr) + uint64_t(m) * kQLoraRank)
            : nullptr;
        device bfloat* qr_aq = reinterpret_cast<device bfloat*>(a.qr_aq_ptr) + uint64_t(m) * kQLoraRank;

        threadgroup float tg_red[8];
        float q_sq = 0.0f;
        for (uint i = tid; i < kQLoraRank; i += 256u) {
            const float v = float(qa[i]);
            q_sq += v * v;
        }
        q_sq = simd_sum(q_sq);
        if (lane == 0u) tg_red[sg] = q_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_tot = ((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]))
                          + ((tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]));
        const float q_inv = rsqrt(q_tot / float(kQLoraRank) + a.norm_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = sg; g < kQLoraRank / 32u; g += 8u) {
            const uint idx = g * 32u + lane;
            const float nv = float(bfloat(float(qa[idx]) * q_inv * float(q_nw[idx])));
            if (qr_out != nullptr) qr_out[idx] = bfloat(nv);
            const float amax = max(simd_max(fabs(nv)), 1e-4f);
            const int e = v41_act_scale_exp(amax);
            const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
            qr_aq[idx] = bfloat(v41_round_fp8_val(nv, e, sc_f));
        }
        return;
    }

    // tgid.y == 1: kv_norm + RoPE(448..511) + pack_528 (+ fused decode win_ring write!)
    device const bfloat* kv_in = reinterpret_cast<device const bfloat*>(a.kv_in_ptr) + uint64_t(m) * kHeadDim;
    device const bfloat* kv_nw = reinterpret_cast<device const bfloat*>(a.kv_nw_ptr);
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);
    device uint8_t* kv_pk = reinterpret_cast<device uint8_t*>(a.kv_pack_ptr) + uint64_t(m) * kWinRowBytes;

    threadgroup float tg_kv_red[8];
    threadgroup float tg_kv[kHeadDim];

    float kv_sq = 0.0f;
    for (uint i = tid; i < kHeadDim; i += 256u) {
        const float v = float(kv_in[i]);
        kv_sq += v * v;
    }
    kv_sq = simd_sum(kv_sq);
    if (lane == 0u) tg_kv_red[sg] = kv_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kv_tot = ((tg_kv_red[0] + tg_kv_red[1]) + (tg_kv_red[2] + tg_kv_red[3]))
                       + ((tg_kv_red[4] + tg_kv_red[5]) + (tg_kv_red[6] + tg_kv_red[7]));
    const float kv_inv = rsqrt(kv_tot / float(kHeadDim) + a.norm_eps);

    for (uint i = tid; i < kHeadDim; i += 256u) {
        tg_kv[i] = float(bfloat(float(kv_in[i]) * kv_inv * float(kv_nw[i])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int32_t pos = max(0, pos_arr[m]);
    if (tid < 32u) {
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a._pad & 1u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            const bool use_10k = ((a._pad & 2u) != 0u) || (((a._pad & 4u) == 0u) && (a.layer_idx < 2u));
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, use_10k, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_kv[448u + 2u * tid];
        const float r1 = tg_kv[448u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_kv[448u + 2u * tid]      = y0;
        tg_kv[448u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // TB-2 B2 opt-in (bit 3 of a._pad): rotate window KV in-place via 1-SG zero-spill RHT-512
    // BEFORE FP8+UE8M0 pack & win_ring write! Zero cost/impact when bit 3 is 0 (Track A & B1).
    if ((a._pad & 8u) != 0u) {
        if (sg == 0u) {
            float v0  = tg_kv[0u  * 32u + lane]; float v1  = tg_kv[1u  * 32u + lane];
            float v2  = tg_kv[2u  * 32u + lane]; float v3  = tg_kv[3u  * 32u + lane];
            float v4  = tg_kv[4u  * 32u + lane]; float v5  = tg_kv[5u  * 32u + lane];
            float v6  = tg_kv[6u  * 32u + lane]; float v7  = tg_kv[7u  * 32u + lane];
            float v8  = tg_kv[8u  * 32u + lane]; float v9  = tg_kv[9u  * 32u + lane];
            float v10 = tg_kv[10u * 32u + lane]; float v11 = tg_kv[11u * 32u + lane];
            float v12 = tg_kv[12u * 32u + lane]; float v13 = tg_kv[13u * 32u + lane];
            float v14 = tg_kv[14u * 32u + lane]; float v15 = tg_kv[15u * 32u + lane];
            v41_turbo_rht512_fwd_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
            tg_kv[0u  * 32u + lane] = v0;  tg_kv[1u  * 32u + lane] = v1;
            tg_kv[2u  * 32u + lane] = v2;  tg_kv[3u  * 32u + lane] = v3;
            tg_kv[4u  * 32u + lane] = v4;  tg_kv[5u  * 32u + lane] = v5;
            tg_kv[6u  * 32u + lane] = v6;  tg_kv[7u  * 32u + lane] = v7;
            tg_kv[8u  * 32u + lane] = v8;  tg_kv[9u  * 32u + lane] = v9;
            tg_kv[10u * 32u + lane] = v10; tg_kv[11u * 32u + lane] = v11;
            tg_kv[12u * 32u + lane] = v12; tg_kv[13u * 32u + lane] = v13;
            tg_kv[14u * 32u + lane] = v14; tg_kv[15u * 32u + lane] = v15;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device uint8_t* wr_dst = nullptr;
    if (a.win_ring_ptr != 0ULL && a.active_slots_ptr != 0ULL) {
        const uint32_t mb = p1_eff_max_batch(a.max_batch);
        const uint32_t sl = uint32_t(reinterpret_cast<device const uint16_t*>(a.active_slots_ptr)[m]);
        if (sl < mb && a.layer_idx < kNumLayers) {
            const uint32_t ring_idx = uint32_t(pos) & (kWinSize - 1u);
            wr_dst = reinterpret_cast<device uint8_t*>(a.win_ring_ptr)
                   + ((uint64_t(a.layer_idx) * uint64_t(mb) + sl) * kWinSize + ring_idx) * kWinRowBytes;
        }
    }

    for (uint g = sg; g < 16u; g += 8u) {
        const float v = tg_kv[g * 32u + lane];
        const float amax = max(simd_max(fabs(v)), 1e-4f);
        const float scaled = amax * (1.0f / 448.0f);
        const uint32_t pb = as_type<uint32_t>(scaled);
        const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
        const uint8_t q8 = v41_f32_to_fp8_e4m3fn(v, e);
        kv_pk[g * 32u + lane] = q8;
        if (wr_dst != nullptr) wr_dst[g * 32u + lane] = q8;
        if (lane == 0u) {
            const uint8_t sc8 = uint8_t(e + 127);
            kv_pk[512u + g] = sc8;
            if (wr_dst != nullptr) wr_dst[512u + g] = sc8;
        }
    }
}

struct V41AttnMidSkArgs {
    uint64_t part_ptr;         // [SK, M, kQLoraRank + kHeadDim] float
    uint64_t qa_ptr;           // optional [M, 1280] bfloat write-back (0 -> skip)
    uint64_t kv_in_ptr;        // optional [M, 512] bfloat write-back (0 -> skip)
    uint64_t q_nw_ptr;         // [1280] bfloat
    uint64_t kv_nw_ptr;        // [512] bfloat
    uint64_t cos_ptr;          // V41InlineRopeParams* or [*, 32] float
    uint64_t sin_ptr;          // 0 or [*, 32] float
    uint64_t pos_ptr;          // [M] int32
    uint64_t qr_ptr;           // [M, 1280] bfloat (RMSNorm output)
    uint64_t qr_aq_ptr;        // [M, 1280] bfloat (group-32 MXFP8 act_quant output)
    uint64_t kv_pack_ptr;      // [M, 528] uint8 (packed FP8 + UE8M0)
    uint64_t win_ring_ptr;     // Optional decode [40, 256, 128, 528] uint8 (0 -> prefill)
    uint64_t active_slots_ptr; // Optional decode [M] uint16
    uint32_t M;
    uint32_t SK;
    float    norm_eps;
    uint32_t layer_idx;
    uint32_t flags;
    uint32_t _pad;
};

// Fused P4 wq_a+wkv Split-K reduction + attn_mid (eliminates 1 device barrier/layer = -40 bars @ M in [4..511]!)
// Grid: (M, 2, 1), TG: 256. Bit-exact 0-ULP parity with k_p4_splitk_reduce_bf16 + v41_p1_attn_mid_norm_rope_pack.
kernel void v41_p1_wqa_wkv_sk_attn_mid(
    constant V41AttnMidSkArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint32_t m = tgid.x;
    if (m >= a.M || a.SK == 0u) return;

    constexpr uint32_t kN1F4 = kQLoraRank >> 2;
    constexpr uint32_t kN2F4 = kHeadDim >> 2;
    constexpr uint32_t kNF4  = kN1F4 + kN2F4;
    const size_t total_f4 = size_t(a.M) * size_t(kNF4);
    const device float4* Part = reinterpret_cast<const device float4*>(a.part_ptr);

    if (tgid.y == 0u) {
        device const bfloat* q_nw = reinterpret_cast<device const bfloat*>(a.q_nw_ptr);
        device bfloat* qr_out = (a.qr_ptr != 0ULL)
            ? (reinterpret_cast<device bfloat*>(a.qr_ptr) + uint64_t(m) * kQLoraRank)
            : nullptr;
        device bfloat* qr_aq = reinterpret_cast<device bfloat*>(a.qr_aq_ptr) + uint64_t(m) * kQLoraRank;
        device bfloat4* qa_dst = (a.qa_ptr != 0ULL)
            ? (reinterpret_cast<device bfloat4*>(a.qa_ptr) + uint64_t(m) * kN1F4)
            : nullptr;

        threadgroup float tg_red[8];
        threadgroup bfloat4 tg_q4[kN1F4];
        float q_sq = 0.0f;
        for (uint c4 = tid; c4 < kN1F4; c4 += 256u) {
            const size_t gid = size_t(m) * size_t(kNF4) + size_t(c4);
            float4 acc = Part[gid];
            for (uint s = 1u; s < a.SK; ++s) {
                acc += Part[size_t(s) * total_f4 + gid];
            }
            const bfloat4 bv = bfloat4(acc);
            tg_q4[c4] = bv;
            if (qa_dst != nullptr) qa_dst[c4] = bv;
            const float4 fv = float4(bv);
            q_sq += dot(fv, fv);
        }
        q_sq = simd_sum(q_sq);
        if (lane == 0u) tg_red[sg] = q_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float q_tot = ((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]))
                          + ((tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]));
        const float q_inv = rsqrt(q_tot / float(kQLoraRank) + a.norm_eps);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const bfloat* tg_q = reinterpret_cast<threadgroup const bfloat*>(tg_q4);
        for (uint g = sg; g < kQLoraRank / 32u; g += 8u) {
            const uint idx = g * 32u + lane;
            const float nv = float(bfloat(float(tg_q[idx]) * q_inv * float(q_nw[idx])));
            if (qr_out != nullptr) qr_out[idx] = bfloat(nv);
            const float amax = max(simd_max(fabs(nv)), 1e-4f);
            const int e = v41_act_scale_exp(amax);
            const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
            qr_aq[idx] = bfloat(v41_round_fp8_val(nv, e, sc_f));
        }
        return;
    }

    // tgid.y == 1: Split-K reduce kv + kv_norm + RoPE(448..511) + pack_528 (+ win_ring)
    device const bfloat* kv_nw = reinterpret_cast<device const bfloat*>(a.kv_nw_ptr);
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);
    device uint8_t* kv_pk = reinterpret_cast<device uint8_t*>(a.kv_pack_ptr) + uint64_t(m) * kWinRowBytes;
    device bfloat4* kv_dst = (a.kv_in_ptr != 0ULL)
        ? (reinterpret_cast<device bfloat4*>(a.kv_in_ptr) + uint64_t(m) * kN2F4)
        : nullptr;

    threadgroup float tg_kv_red[8];
    threadgroup float tg_kv[kHeadDim];

    float kv_sq = 0.0f;
    if (tid < kN2F4) {
        const size_t gid = size_t(m) * size_t(kNF4) + size_t(kN1F4) + size_t(tid);
        float4 acc = Part[gid];
        for (uint s = 1u; s < a.SK; ++s) {
            acc += Part[size_t(s) * total_f4 + gid];
        }
        const bfloat4 bv = bfloat4(acc);
        if (kv_dst != nullptr) kv_dst[tid] = bv;
        const float4 fv = float4(bv);
        tg_kv[tid * 4u + 0u] = fv.x;
        tg_kv[tid * 4u + 1u] = fv.y;
        tg_kv[tid * 4u + 2u] = fv.z;
        tg_kv[tid * 4u + 3u] = fv.w;
        kv_sq = dot(fv, fv);
    }
    kv_sq = simd_sum(kv_sq);
    if (lane == 0u) tg_kv_red[sg] = kv_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kv_tot = ((tg_kv_red[0] + tg_kv_red[1]) + (tg_kv_red[2] + tg_kv_red[3]))
                       + ((tg_kv_red[4] + tg_kv_red[5]) + (tg_kv_red[6] + tg_kv_red[7]));
    const float kv_inv = rsqrt(kv_tot / float(kHeadDim) + a.norm_eps);

    for (uint i = tid; i < kHeadDim; i += 256u) {
        tg_kv[i] = float(bfloat(tg_kv[i] * kv_inv * float(kv_nw[i])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int32_t pos = max(0, pos_arr[m]);
    if (tid < 32u) {
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a.flags & 1u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            const bool use_10k = ((a.flags & 2u) != 0u) || (((a.flags & 4u) == 0u) && (a.layer_idx < 2u));
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, use_10k, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_kv[448u + 2u * tid];
        const float r1 = tg_kv[448u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_kv[448u + 2u * tid]      = y0;
        tg_kv[448u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint8_t* wr_dst = nullptr;
    if (a.win_ring_ptr != 0ULL && a.active_slots_ptr != 0ULL) {
        const uint32_t sl = uint32_t(reinterpret_cast<device const uint16_t*>(a.active_slots_ptr)[m]);
        const uint32_t ms = ((a._pad >> 16) != 0u && (a._pad >> 16) <= kMaxBatch) ? (a._pad >> 16) : kMaxBatch;
        if (sl < ms && a.layer_idx < kNumLayers) {
            const uint32_t ring_idx = uint32_t(pos) & (kWinSize - 1u);
            wr_dst = reinterpret_cast<device uint8_t*>(a.win_ring_ptr)
                   + ((uint64_t(a.layer_idx) * ms + sl) * kWinSize + ring_idx) * kWinRowBytes;
        }
    }

    for (uint g = sg; g < 16u; g += 8u) {
        const float v = tg_kv[g * 32u + lane];
        const float amax = max(simd_max(fabs(v)), 1e-4f);
        const float scaled = amax * (1.0f / 448.0f);
        const uint32_t pb = as_type<uint32_t>(scaled);
        const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
        const uint8_t q8 = v41_f32_to_fp8_e4m3fn(v, e);
        const uint32_t q_u32 = uint32_t(q8)
                             | (simd_shuffle_down(uint32_t(q8), 1u) << 8)
                             | (simd_shuffle_down(uint32_t(q8), 2u) << 16)
                             | (simd_shuffle_down(uint32_t(q8), 3u) << 24);
        const uint4 q_u4 = uint4(
            q_u32,
            simd_shuffle_down(q_u32, 4u),
            simd_shuffle_down(q_u32, 8u),
            simd_shuffle_down(q_u32, 12u));
        if ((lane & 15u) == 0u) {
            *reinterpret_cast<device uint4*>(kv_pk + g * 32u + lane) = q_u4;
            if (wr_dst != nullptr) {
                *reinterpret_cast<device uint4*>(wr_dst + g * 32u + lane) = q_u4;
            }
        }
        if (lane == 0u) {
            const uint8_t sc8 = uint8_t(e + 127);
            kv_pk[512u + g] = sc8;
            if (wr_dst != nullptr) wr_dst[512u + g] = sc8;
        }
    }
}

struct V41Bf16LinearArgs {
    uint64_t x_ptr; // [M, K] bfloat
    uint64_t w_ptr; // [N, K] bfloat
    uint64_t y_ptr; // [M, N] float (flags&1) or bfloat
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit0=out_fp32, bit1=round_bf16_before_fp32 (for indexer.weights_proj)
    float    scale;
    uint32_t _pad;
};

// Vectorized uint4 (8x bf16/load) FP32-accumulated BF16 linear for B=1..3 decode GEMV
// (grid=(ceil(N/8), M, 1), tpg=256)
kernel void v41_p1_bf16_linear(
    constant V41Bf16LinearArgs& a [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    const uint32_t m = tgid.y;
    const uint32_t n = tgid.x * 8u + sg;
    if (m >= a.M || n >= a.N) return;
    device const uint4* x4 = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const bfloat*>(a.x_ptr) + uint64_t(m) * a.K);
    device const uint4* w4 = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const bfloat*>(a.w_ptr) + uint64_t(n) * a.K);
    const uint32_t k_u4 = a.K >> 3;
    float acc = 0.0f;
    for (uint32_t k = lane; k < k_u4; k += 32u) {
        const uint4 xv = x4[k];
        const uint4 wv = w4[k];
        acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy)))
             + dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
    }
    acc = simd_sum(acc) * a.scale;
    if (lane == 0u) {
        const uint64_t out_idx = uint64_t(m) * a.N + n;
        if (a.flags & 1u) {
            reinterpret_cast<device float*>(a.y_ptr)[out_idx] =
                (a.flags & 2u) ? float(bfloat(acc)) : acc;
        } else {
            reinterpret_cast<device bfloat*>(a.y_ptr)[out_idx] = bfloat(acc);
        }
    }
}

// Metal 4.1 NAX matmul2d (BM=32, BN=32, BK=64, 4 SGs = 128 thr, FP32 acc, tgmem-tiled) for M >= 4 BF16 linear
// Handles ALL BF16-scoped projections (compressor.wkv/wgate N=512, indexer.wk N=128, indexer.weights_proj N=32)
// Static extents<int, ...> + 8 KiB reused tg_pool guarantees 0 B AGX3 stack spill (4 TGs/core)!
// Grid: (ceil(N/32), ceil(M/32), 1), tpg = 128.
kernel void v41_p1_bf16_linear_nax(
    constant V41Bf16LinearArgs& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 64;
    const uint32_t m0 = tgid.y * uint32_t(BM);
    const uint32_t n0 = tgid.x * uint32_t(BN);
    if (m0 >= a.M || n0 >= a.N) return;

    // 8,192 B shared pool: during K-loop holds tgA[32*64] (4 KiB) + tgB[32*64] (4 KiB);
    // after K-loop holds tgC[32*32] float (4 KiB). Zero dynamic extents -> 0 B stack spill!
    threadgroup float tg_pool[2048];
    threadgroup bfloat* tgA = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* tgB = tgA + (BM * BK);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(tgA, extents<int, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tgB, extents<int, BK, BN>());
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_coop.get_capacity(); ++i) {
        c_coop[i] = 0.0f;
    }

    device const bfloat* X = reinterpret_cast<device const bfloat*>(a.x_ptr);
    device const bfloat* W = reinterpret_cast<device const bfloat*>(a.w_ptr);

    for (uint32_t k0 = 0u; k0 < a.K; k0 += uint32_t(BK)) {
        // Load tgA [32, 64] (2048 bf16 = 256 uint4 -> 2 uint4/thread)
        for (uint32_t idx = tid; idx < uint32_t((BM * BK) / 8); idx += 128u) {
            const uint32_t r = idx >> 3;
            const uint32_t c = (idx & 7u) << 3;
            const uint32_t gm = m0 + r;
            const uint4 v = (gm < a.M && k0 + c < a.K)
                ? *reinterpret_cast<device const uint4*>(X + uint64_t(gm) * a.K + k0 + c)
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(tgA + r * uint32_t(BK) + c) = v;
        }
        // Load tgB [32, 64] (2048 bf16 = 256 uint4 -> 2 uint4/thread)
        for (uint32_t idx = tid; idx < uint32_t((BN * BK) / 8); idx += 128u) {
            const uint32_t r = idx >> 3;
            const uint32_t c = (idx & 7u) << 3;
            const uint32_t gn = n0 + r;
            const uint4 v = (gn < a.N && k0 + c < a.K)
                ? *reinterpret_cast<device const uint4*>(W + uint64_t(gn) * a.K + k0 + c)
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(tgB + r * uint32_t(BK) + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    c_coop.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t idx = tid; idx < uint32_t(BM * BN); idx += 128u) {
        const uint32_t r = idx >> 5;
        const uint32_t c = idx & 31u;
        const uint32_t gm = m0 + r;
        const uint32_t gn = n0 + c;
        if (gm < a.M && gn < a.N) {
            const float val = tg_pool[idx] * a.scale;
            const uint64_t out_idx = uint64_t(gm) * a.N + gn;
            if (a.flags & 1u) {
                reinterpret_cast<device float*>(a.y_ptr)[out_idx] =
                    (a.flags & 2u) ? float(bfloat(val)) : val;
            } else {
                reinterpret_cast<device bfloat*>(a.y_ptr)[out_idx] = bfloat(val);
            }
        }
    }
}

struct V41CompPackArgs {
    uint64_t in_ptr;          // [*, 512] float (if flags&1) or bfloat
    uint64_t src_row_idx_ptr; // Optional [C] uint32 source row indices (0 -> linear 0..C-1)
    uint64_t norm_w_ptr;      // [512] bfloat
    uint64_t cos_ptr;         // [*, 32] float (40K YaRN)
    uint64_t sin_ptr;         // [*, 32] float (40K YaRN)
    uint64_t pos_ptr;         // [C] int32 (compressed absolute position = c_idx * ratio)
    uint64_t latent_ptr;      // [C, 512] bfloat (RMSNorm output before RoPE, fed to indexer.wk!)
    uint64_t out_288_ptr;     // [C, 288] uint8 (FP4 + E4M3 group-16)
    uint32_t C;
    uint32_t flags;           // bit0=in_fp32
    float    norm_eps;
    uint32_t _pad;
};

// RMSNorm(in, comp_norm_w) -> latent_bf[C,512] -> 40K YaRN RoPE -> pack FP4+E4M3 [C, 288]
kernel void v41_p1_comp_norm_rope_pack_288(
    constant V41CompPackArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.C) return;
    const uint32_t src_row = (a.src_row_idx_ptr != 0ULL)
        ? reinterpret_cast<device const uint32_t*>(a.src_row_idx_ptr)[tg_id]
        : tg_id;
    device const bfloat* nw = reinterpret_cast<device const bfloat*>(a.norm_w_ptr);
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);
    device bfloat* lat_out = reinterpret_cast<device bfloat*>(a.latent_ptr) + uint64_t(tg_id) * kHeadDim;
    device uint8_t* out288 = reinterpret_cast<device uint8_t*>(a.out_288_ptr) + uint64_t(tg_id) * kCompRowBytes;

    threadgroup float tg_red[8];
    threadgroup float tg_v[kHeadDim];

    float sq = 0.0f;
    for (uint i = tid; i < kHeadDim; i += 256u) {
        const float v = (a.flags & 1u)
            ? float(bfloat(reinterpret_cast<device const float*>(a.in_ptr)[uint64_t(src_row) * kHeadDim + i]))
            : float(reinterpret_cast<device const bfloat*>(a.in_ptr)[uint64_t(src_row) * kHeadDim + i]);
        tg_v[i] = v;
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? tg_red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) tg_red[0] = rsqrt(tot / float(kHeadDim) + a.norm_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_red[0];

    for (uint i = tid; i < kHeadDim; i += 256u) {
        const bfloat nv = bfloat(tg_v[i] * inv * float(nw[i]));
        lat_out[i] = nv;
        tg_v[i] = float(nv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const int32_t pos = max(0, pos_arr[tg_id]);
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a.flags & 2u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, false, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_v[448u + 2u * tid];
        const float r1 = tg_v[448u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_v[448u + 2u * tid]      = y0;
        tg_v[448u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pack 32 groups of 16 into [256 B FP4 | 32 B E4M3 scale]
    if (tid < 32u) {
        const uint base = tid * 16u;
        float amax = 6.0f * (1.0f / 512.0f); // exact quantization.py:55 floor for FP4+E4M3 (6 * 2^-9)
        for (uint j = 0u; j < 16u; ++j) amax = max(amax, fabs(tg_v[base + j]));
        const float raw_sc = amax / 6.0f;
        const uint8_t sc_fp8 = v41_f32_to_fp8_e4m3fn(raw_sc, 0);
        // Decode exact E4M3FN scale back to float
        const uint32_t sa = sc_fp8 & 0x7Fu;
        const uint32_t se = sa >> 3;
        const uint32_t sm = sa & 7u;
        const float sc_f = (se == 0u) ? (float(sm) * (1.0f / 512.0f))
                                      : as_type<float>(((se + 120u) << 23) | (sm << 20));
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        out288[256u + tid] = sc_fp8;
        for (uint j = 0u; j < 8u; ++j) {
            const uint8_t lo = v41_f32_to_fp4_e2m1(tg_v[base + 2u * j] * inv_sc);
            const uint8_t hi = v41_f32_to_fp4_e2m1(tg_v[base + 2u * j + 1u] * inv_sc);
            out288[tid * 8u + j] = uint8_t((hi << 4) | (lo & 0xFu));
        }
    }
}

struct V41IdxQArgs {
    uint64_t q_ptr;       // [M, 32, 128] bfloat input (and legacy in-place output when out_fp4_ptr == 0)
    uint64_t cos_ptr;     // [*, 32] float
    uint64_t sin_ptr;     // [*, 32] float
    uint64_t pos_ptr;     // [M] int32
    uint32_t M;
    uint32_t _pad;
    uint64_t out_fp4_ptr; // UP6-P5: optional [M, 32, 64] uint8 split-plane MXFP4 output (64 B aligned/head)
    uint64_t out_sc_ptr;  // UP6-P5: optional [M, 32, 4]  uint8 split-plane UE8M0 output (4 B aligned/head)
};

// 1 TG (128 thr = 4 SGs) per (m, h): 40K YaRN RoPE on dims 64..127 + FP4 group-32 act_quant
kernel void v41_p1_idx_q_rope_fp4_aq(
    constant V41IdxQArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint32_t m = tgid / kIdxHeads;
    const uint32_t h = tgid - m * kIdxHeads;
    if (m >= a.M || h >= kIdxHeads) return;
    device bfloat* row = reinterpret_cast<device bfloat*>(a.q_ptr) + (uint64_t(m) * kIdxHeads + h) * kIdxHeadDim;
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);

    threadgroup float tg_v[kIdxHeadDim];
    tg_v[tid] = float(row[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const int32_t pos = max(0, pos_arr[m]);
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a._pad & 1u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, false, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_v[64u + 2u * tid];
        const float r1 = tg_v[64u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_v[64u + 2u * tid]      = y0;
        tg_v[64u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 groups of 32 (1 SG per group)
    const float v = tg_v[sg * 32u + lane];
    const float amax = max(simd_max(fabs(v)), 6.0f * as_type<float>(0x00800000u)); // exact 6 * 2^-126 floor
    const float scaled = amax * (1.0f / 6.0f);
    const uint32_t pb = as_type<uint32_t>(scaled);
    const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
    const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
    const float v_scaled = (e >= 127)
        ? ((v * 0x1p-126f) * 0x1p-1f)
        : (v * as_type<float>(uint32_t(127 - metal::min(e, 126)) << 23));
    const uint8_t nib = metal::isnan(v)
        ? uint8_t((as_type<uint32_t>(v) & 0x80000000u) ? 0x8u : 0x0u)
        : v41_f32_to_fp4_e2m1(v_scaled);
    if (a.out_fp4_ptr != 0ULL && a.out_sc_ptr != 0ULL) {
        // UP6-P5: split-plane MXFP4 pack (64 B FP4 + 4 B UE8M0 = 68 B/head, -73.4375% vs 256 B BF16!)
        const uint64_t rh = uint64_t(m) * kIdxHeads + h;
        device uint8_t* out_fp4 = reinterpret_cast<device uint8_t*>(a.out_fp4_ptr) + rh * 64ULL;
        device uint8_t* out_sc  = reinterpret_cast<device uint8_t*>(a.out_sc_ptr)  + rh * 4ULL;
        const uint8_t hi = uint8_t(simd_shuffle_down(uint(nib), 1u));
        if ((lane & 1u) == 0u) {
            out_fp4[sg * 16u + (lane >> 1)] = uint8_t((hi << 4) | (nib & 0xFu));
        }
        if (lane == 0u) {
            out_sc[sg] = uint8_t(e + 127);
        }
    }
    row[sg * 32u + lane] = bfloat(v41_fp4_to_f32(nib) * sc_f);
}

struct V41IdxQSkArgs {
    uint64_t part_ptr; // [SK, M, 32, 128] float
    uint64_t q_ptr;    // [M, 32, 128] bfloat
    uint64_t cos_ptr;  // V41InlineRopeParams* or [*, 32] float
    uint64_t sin_ptr;  // 0 or [*, 32] float
    uint64_t pos_ptr;  // [M] int32
    uint32_t M;
    uint32_t SK;
    uint32_t flags;
    uint32_t _pad;
};

// Fused P4 indexer.wq_b Split-K reduction + inline YaRN RoPE(64..127) + FP4 group-32 act_quant
// Eliminates 1 device barrier per index-source layer (-8 bars @ M in [4..511])!
kernel void v41_p1_idx_q_sk_rope_fp4_aq(
    constant V41IdxQSkArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint32_t m = tgid / kIdxHeads;
    const uint32_t h = tgid - m * kIdxHeads;
    if (m >= a.M || h >= kIdxHeads || a.SK == 0u) return;

    const size_t total = size_t(a.M) * size_t(kIdxHeads) * size_t(kIdxHeadDim);
    const size_t off   = (size_t(m) * size_t(kIdxHeads) + size_t(h)) * size_t(kIdxHeadDim) + size_t(tid);
    const device float* Part = reinterpret_cast<const device float*>(a.part_ptr);
    float acc = Part[off];
    for (uint s = 1u; s < a.SK; ++s) {
        acc += Part[size_t(s) * total + off];
    }

    device bfloat* row = reinterpret_cast<device bfloat*>(a.q_ptr) + (uint64_t(m) * kIdxHeads + h) * kIdxHeadDim;
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);

    threadgroup float tg_v[kIdxHeadDim];
    tg_v[tid] = float(bfloat(acc));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const int32_t pos = max(0, pos_arr[m]);
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a.flags & 1u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, false, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_v[64u + 2u * tid];
        const float r1 = tg_v[64u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_v[64u + 2u * tid]      = y0;
        tg_v[64u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float v = tg_v[sg * 32u + lane];
    const float amax = max(simd_max(fabs(v)), 6.0f * as_type<float>(0x00800000u));
    const float scaled = amax * (1.0f / 6.0f);
    const uint32_t pb = as_type<uint32_t>(scaled);
    const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
    const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
    if (isnan(v) || isnan(amax)) {
        row[sg * 32u + lane] = bfloat(NAN);
    } else {
        const uint8_t nib = v41_f32_to_fp4_e2m1(v41_scale_inv_ftz_safe(v, e));
        row[sg * 32u + lane] = bfloat(v41_fp4_to_f32(nib) * sc_f);
    }
}

struct V41IdxKPackArgs {
    uint64_t k_in_ptr;   // [C, 128] bfloat
    uint64_t k_nw_ptr;   // [128] bfloat
    uint64_t cos_ptr;    // [*, 32] float
    uint64_t sin_ptr;    // [*, 32] float
    uint64_t pos_ptr;    // [C] int32
    uint64_t out_68_ptr; // [C, 68] uint8
    uint32_t C;
    float    norm_eps;
};

// 1 TG (128 thr) per compressed row: RMSNorm(128) -> RoPE(64..127) -> pack FP4+UE8M0 [68 B]
kernel void v41_p1_idx_k_norm_rope_pack_68(
    constant V41IdxKPackArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.C) return;
    device const bfloat* kin = reinterpret_cast<device const bfloat*>(a.k_in_ptr) + uint64_t(tg_id) * kIdxHeadDim;
    device const bfloat* knw = reinterpret_cast<device const bfloat*>(a.k_nw_ptr);
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);
    device uint8_t* out68 = reinterpret_cast<device uint8_t*>(a.out_68_ptr) + uint64_t(tg_id) * kIdxRowBytes;

    threadgroup float tg_red[4];
    threadgroup float tg_v[kIdxHeadDim];

    const float v0 = float(kin[tid]);
    float sq = simd_sum(v0 * v0);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
        tg_red[0] = rsqrt(tot / float(kIdxHeadDim) + a.norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_v[tid] = float(bfloat(v0 * tg_red[0] * float(knw[tid])));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const int32_t pos = max(0, pos_arr[tg_id]);
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, false, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_v[64u + 2u * tid];
        const float r1 = tg_v[64u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_v[64u + 2u * tid]      = y0;
        tg_v[64u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 groups of 32 -> 64 B FP4 + 4 B UE8M0
    const float v = tg_v[sg * 32u + lane];
    const float amax = max(simd_max(fabs(v)), 6.0f * as_type<float>(0x00800000u)); // exact 6 * 2^-126 floor
    const float scaled = amax * (1.0f / 6.0f);
    const uint32_t pb = as_type<uint32_t>(scaled);
    const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
    const float v_scaled = (e >= 127)
        ? ((v * 0x1p-126f) * 0x1p-1f)
        : (v * as_type<float>(uint32_t(127 - metal::min(e, 126)) << 23));
    const uint8_t nib = metal::isnan(v)
        ? uint8_t((as_type<uint32_t>(v) & 0x80000000u) ? 0x8u : 0x0u)
        : v41_f32_to_fp4_e2m1(v_scaled);
    const uint8_t hi = uint8_t(simd_shuffle_down(uint(nib), 1u));
    if ((lane & 1u) == 0u) {
        out68[sg * 16u + (lane >> 1)] = uint8_t((hi << 4) | (nib & 0xFu));
    }
    if (lane == 0u) {
        out68[64u + sg] = uint8_t(e + 127);
    }
}

struct V41AddBf16Args {
    uint64_t a_ptr;
    uint64_t b_ptr;
    uint64_t out_ptr;
    uint32_t count;
    uint32_t _pad;
};

kernel void v41_p1_add_bf16(
    constant V41AddBf16Args& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= a.count) return;
    device const bfloat* pa = reinterpret_cast<device const bfloat*>(a.a_ptr);
    device const bfloat* pb = reinterpret_cast<device const bfloat*>(a.b_ptr);
    device bfloat* po = reinterpret_cast<device bfloat*>(a.out_ptr);
    po[tid] = bfloat(fma(float(pa[tid]), 1.0f, float(pb[tid])));
}

struct V41ActQuantArgs {
    uint64_t in_ptr;
    uint64_t out_ptr;
    uint64_t count_ptr; // NP-8: optional const uint32_t* dynamic row count (0 -> use rows)
    uint32_t rows;
    uint32_t cols;
};

// Group-32 MXFP8 act_quant on [rows, cols] BF16 (1 SG per 32-group)
kernel void v41_p1_act_quant_mxfp8(
    constant V41ActQuantArgs& a [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    const uint32_t eff_rows = (a.count_ptr != 0ULL)
        ? min(reinterpret_cast<device const uint32_t*>(a.count_ptr)[0], a.rows)
        : a.rows;
    const uint32_t g_global = tg_id * 8u + sg;
    const uint32_t groups_per_row = a.cols >> 5;
    if (groups_per_row == 0u) return;
    const uint32_t r = g_global / groups_per_row;
    const uint32_t g = g_global % groups_per_row;
    if (r >= eff_rows) return;
    const uint64_t idx = uint64_t(r) * a.cols + g * 32u + lane;
    device const bfloat* pin = reinterpret_cast<device const bfloat*>(a.in_ptr);
    device bfloat* pout = reinterpret_cast<device bfloat*>(a.out_ptr);
    const float v = float(pin[idx]);
    const float amax = max(simd_max(fabs(v)), 1e-4f);
    const float scaled = amax * (1.0f / 448.0f);
    const uint32_t pb = as_type<uint32_t>(scaled);
    const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
    const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
    pout[idx] = bfloat(v41_round_fp8_val(v, e, sc_f));
}

struct V41FinalNormArgs {
    uint64_t h4_ptr;       // [M_in, 4, D] bfloat
    uint64_t pre_ptr;      // [M_in, 4] float
    uint64_t norm_w_ptr;   // [D] bfloat
    uint64_t emit_map_ptr; // [M_out] uint32 token indices into M_in (0 -> identity)
    uint64_t out_ptr;      // [M_pad, D] bfloat
    uint32_t M_out;
    uint32_t D;
    float    norm_eps;
    uint32_t M_pad;        // NP-6 prologue guard: when > M_out, zero-pads rows [M_out, M_pad) (0 blit+bar!)
};

// 1 TG (256 thr) per emitted output row: hc_pre(h4, pre) -> RMSNorm(final_norm_w)
// Prologue bounds guard zero-pads tail rows [M_out, M_pad) in-place, eliminating fillBuffer blit+barrier!
kernel void v41_p1_final_hc_pre_rmsnorm(
    constant V41FinalNormArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.M_out) {
        if (a.M_pad > a.M_out && tg_id < a.M_pad && a.D > 0u) {
            device bfloat* out_pad = reinterpret_cast<device bfloat*>(a.out_ptr) + uint64_t(tg_id) * a.D;
            for (uint d = tid; d < a.D; d += 256u) {
                out_pad[d] = bfloat(0.0f);
            }
        }
        return;
    }
    const uint32_t m_in = (a.emit_map_ptr != 0ULL)
        ? reinterpret_cast<device const uint32_t*>(a.emit_map_ptr)[tg_id]
        : tg_id;
    device const bfloat* h4 = reinterpret_cast<device const bfloat*>(a.h4_ptr) + uint64_t(m_in) * kHcMult * a.D;
    device const float* pre = reinterpret_cast<device const float*>(a.pre_ptr) + uint64_t(m_in) * kHcMult;
    device const bfloat* nw = reinterpret_cast<device const bfloat*>(a.norm_w_ptr);
    device bfloat* out = reinterpret_cast<device bfloat*>(a.out_ptr) + uint64_t(tg_id) * a.D;

    const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
    threadgroup float tg_red[8];

    float sq = 0.0f;
    for (uint d = tid; d < a.D; d += 256u) {
        const float sum = float(h4[0u * a.D + d]) * p0
                        + float(h4[1u * a.D + d]) * p1
                        + float(h4[2u * a.D + d]) * p2
                        + float(h4[3u * a.D + d]) * p3;
        const float v = float(bfloat(sum));
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? tg_red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) tg_red[0] = rsqrt(tot / float(a.D) + a.norm_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_red[0];

    for (uint d = tid; d < a.D; d += 256u) {
        const float sum = float(h4[0u * a.D + d]) * p0
                        + float(h4[1u * a.D + d]) * p1
                        + float(h4[2u * a.D + d]) * p2
                        + float(h4[3u * a.D + d]) * p3;
        const float v = float(bfloat(sum));
        out[d] = bfloat(v * inv * float(nw[d]));
    }
}

struct V41PrefillPageAppendArgs {
    uint64_t row_in_ptr;     // [C, row_bytes] uint8
    uint64_t slabs[16];      // KV or Idx slab pointers
    uint64_t page_table_ptr; // [4, 256, 16384] int32 layer-major
    uint64_t dest_slot_ptr;  // [C] uint16
    uint64_t dest_cidx_ptr;  // [C] uint32 (compressed row index in slot)
    uint32_t C;
    uint32_t kv_src_idx;
    uint32_t row_bytes;      // 288 or 68
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t max_batch;
    uint32_t _pad_pa;
};

// Parallel multi-row prefill page append into StatePool Slot 2 (288 B) or Slot 3 (68 B)
kernel void v41_p1_prefill_append_pages(
    constant V41PrefillPageAppendArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.C) return;
    const uint32_t kv_src = a.kv_src_idx & 0xFFFFu;
    const uint32_t ms_hdr = (a.max_batch != 0u && a.max_batch <= kMaxBatch)
        ? a.max_batch
        : (((a.kv_src_idx >> 16) != 0u && (a.kv_src_idx >> 16) <= kMaxBatch) ? (a.kv_src_idx >> 16) : kMaxBatch);
    const uint32_t ms_pa = ms_hdr;
    if (kv_src >= kNumKvSrcLayers || a.slab_shift >= 32u) return;
    const uint32_t slot = uint32_t(reinterpret_cast<device const uint16_t*>(a.dest_slot_ptr)[tg_id]);
    const uint32_t cidx = reinterpret_cast<device const uint32_t*>(a.dest_cidx_ptr)[tg_id];
    const uint32_t lpage = cidx >> 7;
    const uint32_t off = cidx & 127u;
    if (slot >= ms_pa || lpage >= kMaxPagesPerSeq) return;
    device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
    const uint64_t pt_idx = (uint64_t(kv_src) * ms_pa + slot) * kMaxPagesPerSeq + lpage;
    const int32_t phys = pt[pt_idx];
    if (phys < 0 || uint32_t(phys) >= a.n_pages_cap) return;
    const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
    const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
    uint32_t max_slabs = (a.row_bytes == kIdxRowBytes) ? 8u : 16u;
    if (a.row_bytes == kIdxTurbo2RowBytes) {
        max_slabs = (a.row_bytes == kIdxTurbo2RowBytes) ? kMaxIdxSlabs : 16u;
    }
    if (slab_id >= max_slabs || a.slabs[slab_id] == 0ULL) return;
    device const uint8_t* src = reinterpret_cast<device const uint8_t*>(a.row_in_ptr) + uint64_t(tg_id) * a.row_bytes;
    device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.slabs[slab_id])
                        + (uint64_t(in_slab) * kPageRows + off) * a.row_bytes;
    for (uint b = tid; b < a.row_bytes; b += 128u) {
        dst[b] = src[b];
    }
}

struct V41PrefillGatherSeqKvArgs {
    uint64_t win_ring_ptr;   // [40, 256, 128, 528] uint8
    uint64_t win_new_ptr;    // [M, 528] uint8
    uint64_t kv_slabs[16];   // Slot 2 slabs [N, 128, 288]
    uint64_t page_table_ptr; // [4, 256, 16384] int32
    uint64_t out_win_ptr;    // [prior_rows + seq_len, 528] uint8
    uint64_t out_pool_ptr;   // [num_pooled, 288] uint8
    uint32_t layer_idx;
    uint32_t slot_id;
    uint32_t start_pos;
    uint32_t prior_rows;
    uint32_t seq_offset;
    uint32_t seq_len;
    uint32_t kv_src_idx;
    uint32_t num_pooled;
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t max_slots;
};

// Gather contiguous [prior_rows + seq_len, 528] window KV + [num_pooled, 288] pooled KV for 1 sequence into P6 CSA2
kernel void v41_p1_prefill_gather_seq_kv(
    constant V41PrefillGatherSeqKvArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    const uint32_t ms_g = (a.max_slots > 0u && a.max_slots <= kMaxBatch) ? a.max_slots : kMaxBatch;
    if (a.slot_id >= ms_g || a.prior_rows > a.start_pos) return;
    const uint32_t win_total = a.prior_rows + a.seq_len;
    if (tg_id < win_total) {
        device const uint8_t* src = nullptr;
        if (tg_id < a.prior_rows) {
            if (a.layer_idx >= kNumLayers) return;
            const uint32_t abs_pos = a.start_pos - a.prior_rows + tg_id;
            const uint32_t ring_idx = abs_pos & (kWinSize - 1u);
            const uint64_t off = ((uint64_t(a.layer_idx) * ms_g + a.slot_id) * kWinSize + ring_idx) * kWinRowBytes;
            src = reinterpret_cast<device const uint8_t*>(a.win_ring_ptr) + off;
        } else {
            const uint32_t cur = a.seq_offset + (tg_id - a.prior_rows);
            src = reinterpret_cast<device const uint8_t*>(a.win_new_ptr) + uint64_t(cur) * kWinRowBytes;
        }
        device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.out_win_ptr) + uint64_t(tg_id) * kWinRowBytes;
        for (uint b = tid; b < kWinRowBytes; b += 128u) {
            dst[b] = src[b];
        }
        return;
    }
    const uint32_t p_idx = tg_id - win_total;
    if (p_idx >= a.num_pooled) return;
    const uint32_t lpage = p_idx >> 7;
    const uint32_t off = p_idx & 127u;
    if (a.kv_src_idx >= kNumKvSrcLayers || lpage >= kMaxPagesPerSeq || a.slab_shift >= 32u) return;
    device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
    const uint64_t pt_idx = (uint64_t(a.kv_src_idx) * ms_g + a.slot_id) * kMaxPagesPerSeq + lpage;
    const int32_t phys = pt[pt_idx];
    if (phys < 0 || uint32_t(phys) >= a.n_pages_cap) return;
    const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
    const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
    if (slab_id >= 16u || a.kv_slabs[slab_id] == 0ULL) return;
    device const uint8_t* src = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_id])
                              + (uint64_t(in_slab) * kPageRows + off) * kCompRowBytes;
    device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.out_pool_ptr) + uint64_t(p_idx) * kCompRowBytes;
    for (uint b = tid; b < kCompRowBytes; b += 128u) {
        dst[b] = src[b];
    }
}

struct V41WoABf16Args {
    uint64_t x_ptr;   // [M, 8, 4096] bfloat
    uint64_t w_ptr;   // [8, 1024, 4096] bfloat
    uint64_t out_ptr; // [M, 8, 1024] bfloat (with group-32 MXFP8 act_quant applied!)
    uint32_t M;
    uint32_t do_act_quant; // 1 = apply group-32 MXFP8 act_quant for wo_b MXFP8
};

// Vectorized uint4 BF16 grouped wo_a for B=1..3 decode GEMV (+ group-32 MXFP8 act_quant)
// Grid: (M * 256, 1, 1), tpg=256 (8 SGs x 4 rows/SG = 32 output rows = 1 act_quant group!)
kernel void v41_p1_wo_a_bf16_act_quant(
    constant V41WoABf16Args& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint32_t m = tgid >> 8;               // 0..M-1 (256 blocks per token)
    const uint32_t g_blk = tgid & 255u;         // 0..255
    const uint32_t grp = g_blk >> 5;            // 0..7
    const uint32_t row_base = (g_blk & 31u) * 32u; // 0..992 step 32
    if (m >= a.M || grp >= kOGroups) return;

    constexpr uint32_t kGrpK = (kNumHeads / kOGroups) * kHeadDim; // 4096
    constexpr uint32_t kGrpK_u4 = kGrpK >> 3;                     // 512 uint4
    device const uint4* x4 = reinterpret_cast<device const uint4*>(
        reinterpret_cast<device const bfloat*>(a.x_ptr) + (uint64_t(m) * kOGroups + grp) * kGrpK);
    device const bfloat* w_grp = reinterpret_cast<device const bfloat*>(a.w_ptr)
                               + (uint64_t(grp) * kOLoraRank + row_base) * kGrpK;
    device bfloat* out = reinterpret_cast<device bfloat*>(a.out_ptr)
                       + (uint64_t(m) * kOGroups + grp) * kOLoraRank + row_base;

    threadgroup float tg_y[32];
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t r_loc = sg * 4u + r;
        device const uint4* w4 = reinterpret_cast<device const uint4*>(w_grp + uint64_t(r_loc) * kGrpK);
        float acc = 0.0f;
        for (uint32_t k = lane; k < kGrpK_u4; k += 32u) {
            const uint4 xv = x4[k];
            const uint4 wv = w4[k];
            acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy)))
                 + dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            tg_y[r_loc] = float(bfloat(acc));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const float v = tg_y[tid];
        if (a.do_act_quant != 0u) {
            const float amax = max(simd_max(fabs(v)), 1e-4f);
            const float scaled = amax * (1.0f / 448.0f);
            const uint32_t pb = as_type<uint32_t>(scaled);
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
            out[tid] = bfloat(v41_round_fp8_val(v, e, sc_f));
        } else {
            out[tid] = bfloat(v);
        }
    }
}

// Metal 4.1 NAX matmul2d (BM=32, BN=32, BK=64, 4 SGs = 128 thr, FP32 acc, tgmem-tiled) for M >= 4 BF16 wo_a
// Fuses exact group-32 MXFP8 act_quant in 1 simdgroup per output row (ZERO extra dispatch!).
// Static extents<int, ...> + 8 KiB reused tg_pool guarantees 0 B AGX3 stack spill (4 TGs/core)!
// Grid: (256, ceil(M/32), 1), tpg = 128. (16,384 NAX TGs at M=2048 vs 524,288 scalar TGs!)
kernel void v41_p1_wo_a_bf16_nax_aq(
    constant V41WoABf16Args& a [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr uint32_t kGrpK = (kNumHeads / kOGroups) * kHeadDim; // 4096

    const uint32_t m0 = tgid.y * uint32_t(BM);
    const uint32_t g_blk = tgid.x;
    const uint32_t grp = g_blk >> 5;              // 0..7
    const uint32_t row_base = (g_blk & 31u) * 32u;// 0..992 step 32
    if (m0 >= a.M || grp >= kOGroups) return;

    // 8,192 B shared pool: tgA[32*64] + tgB[32*64] during K-loop, tgC[32*32] float after K-loop.
    threadgroup float tg_pool[2048];
    threadgroup bfloat* tgA = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* tgB = tgA + (BM * BK);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(tgA, extents<int, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tgB, extents<int, BK, BN>());
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_coop.get_capacity(); ++i) {
        c_coop[i] = 0.0f;
    }

    device const bfloat* X = reinterpret_cast<device const bfloat*>(a.x_ptr);
    device const bfloat* W_grp = reinterpret_cast<device const bfloat*>(a.w_ptr)
                               + (uint64_t(grp) * kOLoraRank + row_base) * kGrpK;

    for (uint32_t k0 = 0u; k0 < kGrpK; k0 += uint32_t(BK)) {
        for (uint32_t idx = tid; idx < uint32_t((BM * BK) / 8); idx += 128u) {
            const uint32_t r = idx >> 3;
            const uint32_t c = (idx & 7u) << 3;
            const uint32_t gm = m0 + r;
            const uint4 v = (gm < a.M)
                ? *reinterpret_cast<device const uint4*>(X + (uint64_t(gm) * kOGroups + grp) * kGrpK + k0 + c)
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(tgA + r * uint32_t(BK) + c) = v;
        }
        for (uint32_t idx = tid; idx < uint32_t((BN * BK) / 8); idx += 128u) {
            const uint32_t r = idx >> 3;
            const uint32_t c = (idx & 7u) << 3;
            const uint4 v = *reinterpret_cast<device const uint4*>(W_grp + uint64_t(r) * kGrpK + k0 + c);
            *reinterpret_cast<threadgroup uint4*>(tgB + r * uint32_t(BK) + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tC = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_pool, extents<int, BN, BM>());
    c_coop.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs process 32 rows (8 rows/SG), 1 exact 32-lane act_quant group per row!
    for (uint32_t r = sg; r < uint32_t(BM); r += 4u) {
        const uint32_t gm = m0 + r;
        if (gm >= a.M) continue;
        const float v = float(bfloat(tg_pool[r * uint32_t(BN) + lane]));
        device bfloat* out = reinterpret_cast<device bfloat*>(a.out_ptr)
                           + (uint64_t(gm) * kOGroups + grp) * kOLoraRank + row_base;
        if (a.do_act_quant != 0u) {
            const float amax = max(simd_max(fabs(v)), 1e-4f);
            const float scaled = amax * (1.0f / 448.0f);
            const uint32_t pb = as_type<uint32_t>(scaled);
            const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
            const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
            out[lane] = bfloat(v41_round_fp8_val(v, e, sc_f));
        } else {
            out[lane] = bfloat(v);
        }
    }
}

// ============================================================================
// 7. EXACT BIT-IDENTICAL SHORT-CONTEXT INDEXER BYPASS (DEV-07)
//    When max visible compressed keys <= kIdxTopK (512), EVERY visible key is
//    selected in canonical P5 chronological order with LEADING -1 padding:
//      [-1, ..., -1, 0, 1, ..., vis-1] (and blocks [-1, ..., -1, 0..n_blks-1]
//      when do_blocks != 0) in 1 tiny TG (< 2 us)!
// ============================================================================
struct V41FillIdentityTopkArgs {
    uint64_t vis_or_pos_ptr; // [M] int32: abs pos[m], vis = (ratio > 0 && pos >= 0) ? min((uint32_t(pos)+1)/ratio, kIdxTopK) : 0
    uint64_t idx_topk_ptr;   // [M, kIdxTopK] int32 (canonical P5 leading -1 pad)
    uint64_t idx_blocks_ptr; // [M, kCandTopKBlocks] int32 (canonical P5 leading -1 pad when do_blocks != 0)
    uint32_t M;
    uint32_t ratio;
    uint32_t do_blocks;
    uint32_t _pad;
};

kernel void v41_p1_fill_identity_topk(
    constant V41FillIdentityTopkArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.M) return;
    device const int32_t* vp = reinterpret_cast<device const int32_t*>(a.vis_or_pos_ptr);
    const int32_t raw = vp[tg_id];
    const uint32_t vis = (a.ratio > 0u && raw >= 0)
        ? min((uint32_t(raw) + 1u) / a.ratio, kIdxTopK)
        : 0u;

    const uint32_t lead_k = kIdxTopK - vis;
    device int32_t* topk_row =
        reinterpret_cast<device int32_t*>(a.idx_topk_ptr) + uint64_t(tg_id) * kIdxTopK;
    for (uint32_t i = tid; i < kIdxTopK; i += 256u) {
        topk_row[i] = (i >= lead_k) ? int32_t(i - lead_k) : -1;
    }
    if (a.do_blocks != 0u) {
        const uint32_t n_blks = min((vis + 7u) >> 3, kCandTopKBlocks);
        const uint32_t lead_b = kCandTopKBlocks - n_blks;
        device int32_t* blk_row =
            reinterpret_cast<device int32_t*>(a.idx_blocks_ptr) + uint64_t(tg_id) * kCandTopKBlocks;
        for (uint32_t i = tid; i < kCandTopKBlocks; i += 256u) {
            blk_row[i] = (i >= lead_b) ? int32_t(i - lead_b) : -1;
        }
    }
}

// ============================================================================
// 8. PRE-LAYER H4 STREAM-MEAN TAP CAPTURE FOR OPTION A MTP / D-SPARK
//    Reads h4 [M, 4, D] BF16 for rows [row_offset, row_offset + num_rows) and
//    writes bfloat(0.25f * (float(h0) + float(h1) + float(h2) + float(h3)))
//    into dst[r * (num_taps * D) + tap_idx * D + d].
//    Grid: (ceil(D / 256), num_rows, 1), tpg = (256, 1, 1), 0 B TG-SRAM!
// ============================================================================
struct V41CaptureH4MeanArgs {
    uint64_t h4_ptr;
    uint64_t dst_ptr;
    uint32_t row_offset;
    uint32_t num_rows;
    uint32_t tap_idx;
    uint32_t num_taps;
    uint32_t D;
    uint32_t _pad;
};

kernel void v41_p1_capture_h4_mean_bf16(
    constant V41CaptureH4MeanArgs& a [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint32_t d = gid.x;
    const uint32_t r = gid.y;
    if (d >= a.D || r >= a.num_rows) return;
    const uint32_t m = a.row_offset + r;
    device const bfloat* h4 = reinterpret_cast<device const bfloat*>(a.h4_ptr)
                            + uint64_t(m) * kHcMult * a.D;
    const float h0 = float(h4[0u * a.D + d]);
    const float h1 = float(h4[1u * a.D + d]);
    const float h2 = float(h4[2u * a.D + d]);
    const float h3 = float(h4[3u * a.D + d]);
    const uint64_t dst_idx = uint64_t(r) * uint64_t(a.num_taps) * uint64_t(a.D)
                           + uint64_t(a.tap_idx) * uint64_t(a.D)
                           + uint64_t(d);
    reinterpret_cast<device bfloat*>(a.dst_ptr)[dst_idx] =
        bfloat(0.25f * (h0 + h1 + h2 + h3));
}

// ============================================================================
// 9. COMPACT TOP-512 P6 PREFILL KV GATHER (BOUNDED SCRATCH UP TO B=32 x 1M!)
//    Gathers window rows [0..prior_rows+seq_len-1] into out_win_ptr AND gathers
//    ONLY the <= seq_len * 512 selected top-k pooled rows into out_pool_ptr,
//    rewriting compact indices [0..seq_len*512-1] or 0xFFFFFFFFu into out_topk_ptr!
//    Grid: (prior_rows + seq_len + seq_len * 512, 1, 1), tpg = (128, 1, 1).
// ============================================================================
struct V41PrefillGatherTopkCompactArgs {
    uint64_t win_ring_ptr;     // [40, 256, 128, 528] uint8
    uint64_t win_new_ptr;      // [M, 528] uint8
    uint64_t kv_slabs[16];     // Slot 2 slabs [N, 128, 288]
    uint64_t page_table_ptr;   // [4, 256, 16384] int32
    uint64_t topk_in_ptr;      // [M, 512] uint32
    uint64_t out_win_ptr;      // [prior_rows + seq_len, 528] uint8
    uint64_t out_pool_ptr;     // [seq_len * 512, 288] uint8
    uint64_t out_topk_ptr;     // [M, 512] uint32
    uint32_t layer_idx;
    uint32_t slot_id;
    uint32_t start_pos;
    uint32_t prior_rows;
    uint32_t seq_offset;
    uint32_t seq_len;
    uint32_t kv_src_idx;
    uint32_t num_pooled;
    uint32_t ratio;
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t max_batch;
    uint32_t _pad_tc;
};

kernel void v41_p1_prefill_gather_topk_compact(
    constant V41PrefillGatherTopkCompactArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    const uint32_t ratio_val = a.ratio & 0xFFFFu;
    const uint32_t ms_t = ((a.ratio >> 16) != 0u && (a.ratio >> 16) <= kMaxBatch) ? (a.ratio >> 16) : kMaxBatch;
    if (a.slot_id >= ms_t || a.prior_rows > a.start_pos) return;
    const uint32_t win_total = a.prior_rows + a.seq_len;
    if (tg_id < win_total) {
        device const uint8_t* src = nullptr;
        if (tg_id < a.prior_rows) {
            if (a.layer_idx >= kNumLayers) return;
            const uint32_t abs_pos = a.start_pos - a.prior_rows + tg_id;
            const uint32_t ring_idx = abs_pos & (kWinSize - 1u);
            const uint64_t off = ((uint64_t(a.layer_idx) * ms_t + a.slot_id) * kWinSize + ring_idx) * kWinRowBytes;
            src = reinterpret_cast<device const uint8_t*>(a.win_ring_ptr) + off;
        } else {
            const uint32_t cur = a.seq_offset + (tg_id - a.prior_rows);
            src = reinterpret_cast<device const uint8_t*>(a.win_new_ptr) + uint64_t(cur) * kWinRowBytes;
        }
        device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.out_win_ptr) + uint64_t(tg_id) * kWinRowBytes;
        for (uint b = tid; b < kWinRowBytes; b += 128u) {
            dst[b] = src[b];
        }
        return;
    }

    const uint32_t c_idx = tg_id - win_total;
    if (c_idx >= a.seq_len * kIdxTopK) return;
    const uint32_t qi = c_idx / kIdxTopK;
    const uint32_t k  = c_idx - qi * kIdxTopK;
    const uint64_t topk_pos = uint64_t(a.seq_offset + qi) * kIdxTopK + k;
    const uint32_t raw_idx = reinterpret_cast<device const uint32_t*>(a.topk_in_ptr)[topk_pos];
    const uint32_t vis_lim = (ratio_val > 0u) ? min((a.start_pos + qi + 1u) / ratio_val, a.num_pooled) : 0u;
    device uint32_t* out_topk = reinterpret_cast<device uint32_t*>(a.out_topk_ptr);
    device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.out_pool_ptr) + uint64_t(c_idx) * kCompRowBytes;

    bool valid = false;
    device const uint8_t* src = nullptr;
    if (raw_idx < vis_lim && a.kv_src_idx < kNumKvSrcLayers && a.slab_shift < 32u) {
        const uint32_t lpage = raw_idx >> 7;
        const uint32_t off = raw_idx & 127u;
        if (lpage < kMaxPagesPerSeq) {
            device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
            const uint64_t pt_idx = (uint64_t(a.kv_src_idx) * ms_t + a.slot_id) * kMaxPagesPerSeq + lpage;
            const int32_t phys = pt[pt_idx];
            if (phys >= 0 && uint32_t(phys) < a.n_pages_cap) {
                const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
                const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
                if (slab_id < 16u && a.kv_slabs[slab_id] != 0ULL) {
                    src = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_id])
                        + (uint64_t(in_slab) * kPageRows + off) * kCompRowBytes;
                    valid = true;
                }
            }
        }
    }

    if (valid) {
        for (uint b = tid; b < kCompRowBytes; b += 128u) {
            dst[b] = src[b];
        }
        if (tid == 0u) out_topk[topk_pos] = c_idx;
    } else {
        for (uint b = tid; b < kCompRowBytes; b += 128u) {
            dst[b] = 0u;
        }
        if (tid == 0u) out_topk[topk_pos] = 0xFFFFFFFFu;
    }
}

// ============================================================================
// 10. VERIFY SNAPSHOT RAW PRE-COMPRESSION KV & GATE CAPTURE (L2/L8/L14)
//     Copies [M, 512] FP32 comp_kv_f32 + comp_gate_f32 concurrently with
//     p8_multiseq_compressor_r2 (ZERO extra barriers!) for exact odd-token
//     rollback during speculative multi-token linear verification.
// ============================================================================
struct V41CopyVerifyKvGateArgs {
    uint64_t src_kv_ptr;
    uint64_t src_gate_ptr;
    uint64_t dst_kv_ptr;
    uint64_t dst_gate_ptr;
    uint32_t count_f32;
    uint32_t _pad;
};

kernel void v41_p1_copy_verify_kv_gate(
    constant V41CopyVerifyKvGateArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    const uint32_t row_base = tg_id * kHeadDim;
    if (row_base >= a.count_f32) return;
    const uint32_t elem = row_base + tid * 4u;
    if (elem + 4u <= a.count_f32) {
        device const float4* skv4 = reinterpret_cast<device const float4*>(a.src_kv_ptr);
        device const float4* sgt4 = reinterpret_cast<device const float4*>(a.src_gate_ptr);
        device float4* dkv4 = reinterpret_cast<device float4*>(a.dst_kv_ptr);
        device float4* dgt4 = reinterpret_cast<device float4*>(a.dst_gate_ptr);
        const uint32_t v_idx = elem >> 2;
        dkv4[v_idx] = skv4[v_idx];
        dgt4[v_idx] = sgt4[v_idx];
    } else if (elem < a.count_f32) {
        device const float* skv = reinterpret_cast<device const float*>(a.src_kv_ptr);
        device const float* sgt = reinterpret_cast<device const float*>(a.src_gate_ptr);
        device float* dkv = reinterpret_cast<device float*>(a.dst_kv_ptr);
        device float* dgt = reinterpret_cast<device float*>(a.dst_gate_ptr);
        for (uint32_t i = elem; i < a.count_f32; ++i) {
            dkv[i] = skv[i];
            dgt[i] = sgt[i];
        }
    }
}

// ============================================================================
// 11. S1-M4 SINGLE-DISPATCH GPU VERIFY STAGING (REPLACES PER-ROW HOST BLITS!)
//     Copies `count` rows of `row_u32_count * 4` bytes from `src_ptr` into
//     `dst_ptr + dst_base_offset_bytes + dst_row * dst_stride_bytes`
//     (and optional paired `src2_ptr -> dst2_ptr` for partial_kv + partial_gate).
//     Grid: (count, 1, 1), TG: (128, 1, 1), 0 B TGMem, 0 B AGX3 spill!
// ============================================================================
struct V41StageVerifyRowsArgs {
    uint64_t src_ptr;
    uint64_t dst_ptr;
    uint64_t src2_ptr;            // Optional paired stream (0 if unused)
    uint64_t dst2_ptr;
    uint64_t dst_row_map_ptr;     // Optional uint32_t[count] (0 -> identity tg_id)
    uint64_t dst_base_offset_bytes;
    uint32_t count;
    uint32_t row_u32_count;       // e.g. 132 (528B win), 72 (288B kv), 17 (68B idx), 512 (2048B partial)
    uint32_t src_stride_u32;
    uint32_t dst_stride_u32;
    uint32_t dst_row_cap;         // Hard bounds guard against OOB write
    uint32_t _pad;
};

kernel void v41_p1_stage_verify_rows(
    constant V41StageVerifyRowsArgs& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.count || a.src_ptr == 0ULL || a.dst_ptr == 0ULL) return;
    const uint32_t dst_row = (a.dst_row_map_ptr != 0ULL)
        ? reinterpret_cast<device const uint32_t*>(a.dst_row_map_ptr)[tg_id]
        : tg_id;
    if (dst_row >= a.dst_row_cap) return;

    const uint64_t base_u32 = a.dst_base_offset_bytes >> 2;
    device const uint32_t* s1 = reinterpret_cast<device const uint32_t*>(a.src_ptr)
                              + uint64_t(tg_id) * uint64_t(a.src_stride_u32);
    device uint32_t* d1 = reinterpret_cast<device uint32_t*>(a.dst_ptr)
                        + base_u32 + uint64_t(dst_row) * uint64_t(a.dst_stride_u32);
    for (uint32_t i = tid; i < a.row_u32_count; i += 128u) {
        d1[i] = s1[i];
    }
    if (a.src2_ptr != 0ULL && a.dst2_ptr != 0ULL) {
        device const uint32_t* s2 = reinterpret_cast<device const uint32_t*>(a.src2_ptr)
                                  + uint64_t(tg_id) * uint64_t(a.src_stride_u32);
        device uint32_t* d2 = reinterpret_cast<device uint32_t*>(a.dst2_ptr)
                            + base_u32 + uint64_t(dst_row) * uint64_t(a.dst_stride_u32);
        for (uint32_t i = tid; i < a.row_u32_count; i += 128u) {
            d2[i] = s2[i];
        }
    }
}

// ============================================================================
// 12. H5 TRANSACTIONAL TREE/LINEAR RATIO=2 COMPRESSOR (ZERO LIVE MUTATION!)
//     Exact softmax-weighted FP32 pooling matching p8_multiseq_compressor_r2,
//     reading prev from either partial_kv/gate (when prev_mrow == 0xFFFFFFFFu)
//     or kv_in[prev_mrow] (tree parent / linear prev), writing comp_out[tg_id].
//     Grid: (C, 1, 1), TG: (128, 1, 1), 0 B TGMem, 0 B AGX3 spill!
// ============================================================================
struct V41TreeCompressR2Args {
    uint64_t kv_in_ptr;          // [M, 512] float32
    uint64_t gate_in_ptr;        // [M, 512] float32
    uint64_t partial_kv_ptr;     // StatePool [256, 3, 2, 512] float32 (READ-ONLY!)
    uint64_t partial_gate_ptr;   // StatePool [256, 3, 2, 512] float32 (READ-ONLY!)
    uint64_t prev_mrow_ptr;      // [C] uint32_t (0xFFFFFFFFu -> read StatePool partial_kv/gate[slot])
    uint64_t cur_mrow_ptr;       // [C] uint32_t
    uint64_t slot_id_ptr;        // [C] uint16_t
    uint64_t out_pooled_ptr;     // [C, 512] float32
    uint32_t C;
    uint32_t M_cap;
    uint32_t ratio2_idx;         // 0..2
    uint32_t max_slots;
};

kernel void v41_p1_tree_compress_r2(
    constant V41TreeCompressR2Args& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.C || a.ratio2_idx >= kNumRatio2SrcLayers) return;
    const uint32_t cur_m  = reinterpret_cast<device const uint32_t*>(a.cur_mrow_ptr)[tg_id];
    const uint32_t prev_m = reinterpret_cast<device const uint32_t*>(a.prev_mrow_ptr)[tg_id];
    const uint32_t slot   = uint32_t(reinterpret_cast<device const uint16_t*>(a.slot_id_ptr)[tg_id]);
    const uint32_t ms_r2  = (a.max_slots > 0u && a.max_slots <= kMaxBatch) ? a.max_slots : kMaxBatch;
    if (cur_m >= a.M_cap || slot >= ms_r2) return;

    device const float* kv_in   = reinterpret_cast<device const float*>(a.kv_in_ptr);
    device const float* gate_in = reinterpret_cast<device const float*>(a.gate_in_ptr);
    device const float* p_kv    = reinterpret_cast<device const float*>(a.partial_kv_ptr);
    device const float* p_gate  = reinterpret_cast<device const float*>(a.partial_gate_ptr);
    device float* out_p         = reinterpret_cast<device float*>(a.out_pooled_ptr)
                                + uint64_t(tg_id) * uint64_t(kHeadDim);

    const uint64_t part_base = (uint64_t(slot) * uint64_t(kNumRatio2SrcLayers) + uint64_t(a.ratio2_idx)) * uint64_t(kHeadDim);
    const bool use_partial = (prev_m == 0xFFFFFFFFu);

    for (uint32_t d = tid; d < kHeadDim; d += 128u) {
        const float cur_kv = kv_in[uint64_t(cur_m) * uint64_t(kHeadDim) + d];
        const float cur_g  = gate_in[uint64_t(cur_m) * uint64_t(kHeadDim) + d];
        const float prev_kv = use_partial
            ? p_kv[part_base + d]
            : ((prev_m < a.M_cap) ? kv_in[uint64_t(prev_m) * uint64_t(kHeadDim) + d] : 0.0f);
        const float prev_g = use_partial
            ? p_gate[part_base + d]
            : ((prev_m < a.M_cap) ? gate_in[uint64_t(prev_m) * uint64_t(kHeadDim) + d] : 0.0f);
        const float m = max(prev_g, cur_g);
        const float w0 = metal::precise::exp(prev_g - m);
        const float w1 = metal::precise::exp(cur_g - m);
        out_p[d] = (w0 * prev_kv + w1 * cur_kv) / (w0 + w1);
    }
}

// ============================================================================
// 13. C3 + C6 GPU-AUTONOMOUS STRICT 1-CB DSPARK CYCLE PREP & 3-TAP GATHER
//     Runs inside the unified Strict 1-CB right after p9_dspark_verify_reject_sample
//     with ZERO host readback! Computes accepted row_offsets[0..B], acc_src_mrow[],
//     draft_input_ids[B * width] (seed + noise_token_id), draft_tok_to_batch[],
//     draft_tok_pos[], draft_row_offsets[B + 1], and gathers accepted 3-tap rows!
//     0 B AGX3 spill!
// ============================================================================
struct V41DsparkPrepMetaArgs {
    uint64_t accepted_counts_ptr;    // [max_slots] uint32_t (batch-indexed 0..B-1)
    uint64_t accepted_nodes_ptr;     // [max_slots, 64] uint16_t (batch-indexed 0..B-1)
    uint64_t seq_offsets_ptr;        // [B + 1] uint32_t (verify row offsets)
    uint64_t active_slots_ptr;       // [B] uint16_t
    uint64_t dspark_ctx_pos_ptr;     // [max_slots] int32_t
    uint64_t next_draft_seed_ptr;    // [B] int32_t
    uint64_t out_acc_row_offs_ptr;   // [B + 1] uint32_t (for encode_append_context + advance_ctx_pos)
    uint64_t out_acc_src_mrow_ptr;   // [max_acc_rows] uint32_t
    uint64_t out_draft_tok_ids_ptr;  // [B * width] int32_t
    uint64_t out_draft_t2b_ptr;      // [B * width] uint16_t
    uint64_t out_draft_pos_ptr;      // [B * width] int32_t
    uint64_t out_draft_row_offs_ptr; // [B + 1] uint32_t
    uint64_t out_indirect_args_ptr;  // NP-8: optional 8 x 12 B MTLDispatchThreadgroupsIndirectArguments (0 -> skip)
    uint32_t B;
    uint32_t width;                  // k_draft (1..5, or 0 for K=0 bypass)
    uint32_t max_acc_rows;
    uint32_t max_verify_m;
    int32_t  noise_token_id;         // 128799
    uint32_t max_slots;
    uint32_t dim;                    // 5120
    uint32_t head_dim;               // 512
    uint32_t main_bm;                // 32 or 64
    uint32_t main_sk;                // 1, 2, or 4
    uint32_t wkv_bm;                 // 32 or 64
    uint32_t wkv_sk;                 // 1, 2, or 4
};

kernel void v41_p1_dspark_prep_meta(
    constant V41DsparkPrepMetaArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]])
{
    if (tid != 0u || a.B == 0u || a.B > kMaxBatch) return;
    device const uint32_t* acc_cnt  = reinterpret_cast<device const uint32_t*>(a.accepted_counts_ptr);
    device const uint16_t* acc_nod  = reinterpret_cast<device const uint16_t*>(a.accepted_nodes_ptr);
    device const uint32_t* seq_off  = reinterpret_cast<device const uint32_t*>(a.seq_offsets_ptr);
    device const uint16_t* slots    = reinterpret_cast<device const uint16_t*>(a.active_slots_ptr);
    device const int32_t*  ctx_pos  = reinterpret_cast<device const int32_t*>(a.dspark_ctx_pos_ptr);
    device const int32_t*  seed_tok = reinterpret_cast<device const int32_t*>(a.next_draft_seed_ptr);

    device uint32_t* out_acc_offs = reinterpret_cast<device uint32_t*>(a.out_acc_row_offs_ptr);
    device uint32_t* out_acc_mrow = reinterpret_cast<device uint32_t*>(a.out_acc_src_mrow_ptr);
    device int32_t*  out_d_ids    = reinterpret_cast<device int32_t*>(a.out_draft_tok_ids_ptr);
    device uint16_t* out_d_t2b    = reinterpret_cast<device uint16_t*>(a.out_draft_t2b_ptr);
    device int32_t*  out_d_pos    = reinterpret_cast<device int32_t*>(a.out_draft_pos_ptr);
    device uint32_t* out_d_offs   = reinterpret_cast<device uint32_t*>(a.out_draft_row_offs_ptr);

    uint32_t running = 0u;
    out_acc_offs[0] = 0u;
    out_d_offs[0] = 0u;
    for (uint32_t b = 0u; b < a.B; ++b) {
        const uint32_t c_b = min(acc_cnt[b], kVerifyMaxTreeNodes);
        const uint32_t rbase = seq_off[b];
        const uint32_t rend  = seq_off[b + 1u];
        const uint32_t r_lim = (rend > rbase) ? (rend - rbase) : 0u;
        const uint32_t emit_c = min(c_b, r_lim);
        for (uint32_t k = 0u; k < emit_c; ++k) {
            if (running < a.max_acc_rows) {
                const uint32_t node = uint32_t(acc_nod[uint64_t(b) * uint64_t(kVerifyMaxTreeNodes) + k]);
                const uint32_t m_src = rbase + min(node, (r_lim > 0u) ? (r_lim - 1u) : 0u);
                out_acc_mrow[running] = min(m_src, (a.max_verify_m > 0u) ? (a.max_verify_m - 1u) : 0u);
                running++;
            }
        }
        out_acc_offs[b + 1u] = running;

        const uint32_t sl = uint32_t(slots[b]);
        const int32_t base_ctx = (sl < a.max_slots) ? max(ctx_pos[sl], int32_t(0)) : 0;
        const int32_t after_ctx = base_ctx + int32_t(emit_c);
        const uint32_t d_base = b * a.width;
        for (uint32_t w = 0u; w < a.width; ++w) {
            out_d_ids[d_base + w] = (w == 0u) ? seed_tok[b] : a.noise_token_id;
            out_d_t2b[d_base + w] = uint16_t(b);
            out_d_pos[d_base + w] = after_ctx + int32_t(w);
        }
        out_d_offs[b + 1u] = (b + 1u) * a.width;
    }

    // NP-8 (RT1-D5-07): Emit 8 x MTLDispatchThreadgroupsIndirectArguments (uint32_t[3]) for total_acc compaction!
    if (a.out_indirect_args_ptr != 0ULL) {
        device uint32_t* ind = reinterpret_cast<device uint32_t*>(a.out_indirect_args_ptr);
        const uint32_t total_acc = running;
        const uint32_t d_dim = (a.dim > 0u) ? a.dim : kDim;
        const uint32_t hd_dim = (a.head_dim > 0u) ? a.head_dim : kHeadDim;
        const uint32_t m_bm = (a.main_bm == 32u) ? 32u : 64u;
        const uint32_t m_sk = max(1u, a.main_sk);
        const uint32_t w_bm = (a.wkv_bm == 32u) ? 32u : 64u;
        const uint32_t w_sk = max(1u, a.wkv_sk);

        // Slot 0: gather_3taps -> (total_acc, 1, 1)
        ind[0]  = total_acc; ind[1]  = 1u; ind[2]  = 1u;
        // Slot 1: act_quant(3*D) -> ((total_acc * (3*D/32) + 7) / 8, 1, 1)
        const uint32_t n_grp_3d = total_acc * ((3u * d_dim) >> 5);
        ind[3]  = (n_grp_3d + 7u) >> 3; ind[4]  = 1u; ind[5]  = 1u;
        // Slot 2: main_proj NAX -> (ceil(D/64), ceil(total_acc/main_bm), main_sk)
        const uint32_t main_gy = (total_acc > 0u) ? ((total_acc + m_bm - 1u) / m_bm) : 0u;
        ind[6]  = (d_dim + 63u) >> 6; ind[7]  = main_gy; ind[8]  = (total_acc > 0u) ? m_sk : 0u;
        // Slot 3: main_proj Split-K reduce -> (ceil((total_acc * D / 4) / 256), 1, 1)
        const uint32_t main_f4 = (total_acc * d_dim) >> 2;
        ind[9]  = (m_sk > 1u && total_acc > 0u) ? ((main_f4 + 255u) >> 8) : 0u; ind[10] = 1u; ind[11] = 1u;
        // Slot 4: rmsnorm(D) -> (total_acc, 1, 1)
        ind[12] = total_acc; ind[13] = 1u; ind[14] = 1u;
        // Slot 5: act_quant(D) -> ((total_acc * (D/32) + 7) / 8, 1, 1)
        const uint32_t n_grp_d = total_acc * (d_dim >> 5);
        ind[15] = (n_grp_d + 7u) >> 3; ind[16] = 1u; ind[17] = 1u;
        // Slot 6: wkv NAX -> (ceil(head_dim/64), ceil(total_acc/wkv_bm), wkv_sk)
        const uint32_t wkv_gy = (total_acc > 0u) ? ((total_acc + w_bm - 1u) / w_bm) : 0u;
        ind[18] = (hd_dim + 63u) >> 6; ind[19] = wkv_gy; ind[20] = (total_acc > 0u) ? w_sk : 0u;
        // Slot 7: wkv Split-K reduce -> (ceil((total_acc * head_dim / 4) / 256), 1, 1)
        const uint32_t wkv_f4 = (total_acc * hd_dim) >> 2;
        ind[21] = (w_sk > 1u && total_acc > 0u) ? ((wkv_f4 + 255u) >> 8) : 0u; ind[22] = 1u; ind[23] = 1u;
    }
}

struct V41DsparkGather3TapsArgs {
    uint64_t capture_taps_ptr;   // [M_cap, n_taps * D] BF16 (n_taps = 1..3)
    uint64_t acc_row_offs_ptr;   // [B + 1] uint32_t (total_acc = acc_row_offs[B])
    uint64_t acc_src_mrow_ptr;   // [max_acc_rows] uint32_t
    uint64_t out_3taps_ptr;      // [max_acc_rows, 3 * D] BF16
    uint32_t B;
    uint32_t max_acc_rows;
    uint32_t capture_cols;       // n_taps * D (5120, 10240, or 15360)
    uint32_t D;                  // 5120
};

// Grid: indirect (total_acc, 1, 1) or (max_acc_rows, 1, 1), TG: (256, 1, 1), 0 B TGMem, 0 B AGX3 spill!
kernel void v41_p1_dspark_gather_3taps(
    constant V41DsparkGather3TapsArgs& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.max_acc_rows || a.D == 0u || a.capture_cols == 0u) return;
    const uint32_t total_acc = reinterpret_cast<device const uint32_t*>(a.acc_row_offs_ptr)[a.B];
    if (tg_id >= total_acc) return; // NP-8 (RT1-D5-07): drop dead 30 KiB/row zero-fill!
    device bfloat* dst = reinterpret_cast<device bfloat*>(a.out_3taps_ptr)
                       + uint64_t(tg_id) * uint64_t(3u * a.D);
    const uint32_t m_src = reinterpret_cast<device const uint32_t*>(a.acc_src_mrow_ptr)[tg_id];
    device const bfloat* src = reinterpret_cast<device const bfloat*>(a.capture_taps_ptr)
                             + uint64_t(m_src) * uint64_t(a.capture_cols);
    const uint32_t n_taps = max(1u, a.capture_cols / a.D);
    for (uint32_t t = 0u; t < 3u; ++t) {
        const uint32_t src_t = min(t, n_taps - 1u);
        for (uint32_t d = tid; d < a.D; d += 256u) {
            dst[t * a.D + d] = src[src_t * a.D + d];
        }
    }
}

// ============================================================================
// 14. C3 1-TG-PER-ROW BF16 RMSNORM (main_norm & mtp.2.norm, 0 B AGX3 spill!)
// ============================================================================
struct V41RmsNormBf16Args {
    uint64_t in_ptr;      // [M, D] BF16
    uint64_t weight_ptr;  // [D] BF16
    uint64_t out_ptr;     // [max(M, M_pad), D] BF16 (may alias in_ptr)
    uint64_t count_ptr;   // Optional uint32_t* dynamic row count (0 -> use M)
    uint32_t M;
    uint32_t D;
    float    eps;
    uint32_t M_pad;       // NP-6 prologue guard: when > eff_m, zero-pads rows [eff_m, M_pad) (0 blit+bar!)
};

kernel void v41_p1_rmsnorm_bf16(
    constant V41RmsNormBf16Args& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    if (a.D == 0u) return;
    const uint32_t eff_m = (a.count_ptr != 0ULL)
        ? min(reinterpret_cast<device const uint32_t*>(a.count_ptr)[0], a.M)
        : a.M;
    if (tg_id >= eff_m) {
        if (a.M_pad > eff_m && tg_id < a.M_pad) {
            device bfloat* pout_pad = reinterpret_cast<device bfloat*>(a.out_ptr) + uint64_t(tg_id) * uint64_t(a.D);
            for (uint32_t d = tid; d < a.D; d += 256u) {
                pout_pad[d] = bfloat(0.0f);
            }
        }
        return;
    }
    device const bfloat* pin = reinterpret_cast<device const bfloat*>(a.in_ptr) + uint64_t(tg_id) * uint64_t(a.D);
    device const bfloat* nw  = reinterpret_cast<device const bfloat*>(a.weight_ptr);
    device bfloat* pout      = reinterpret_cast<device bfloat*>(a.out_ptr) + uint64_t(tg_id) * uint64_t(a.D);

    threadgroup float tg_red[8];
    float sq = 0.0f;
    for (uint32_t d = tid; d < a.D; d += 256u) {
        const float v = float(pin[d]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < 8u) ? tg_red[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) tg_red[0] = rsqrt(tot / float(a.D) + a.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = tg_red[0];

    for (uint32_t d = tid; d < a.D; d += 256u) {
        pout[d] = bfloat(float(pin[d]) * inv * float(nw[d]));
    }
}

// ============================================================================
// 15. C4 1-TG-PER-ROW EXACT FP32 ARGMAX + MAX + LSE(logits * inv_temp) (0 B spill!)
//     NP-6 FIX: emits out_max_ptr on BOTH finite and !isfinite(row_max) fail-closed paths.
// ============================================================================
struct V41LogitsRowArgmaxLseArgs {
    uint64_t logits_ptr;      // [M, V] FP32
    uint64_t out_argmax_ptr;  // [M] int32_t (optional: 0 if unused)
    uint64_t out_max_ptr;     // [M] float   (optional: 0 if unused; NP-6 p1:1872 fix!)
    uint64_t out_lse_ptr;     // [M] float
    uint32_t M;
    uint32_t V;
    float    inv_temp;
    uint32_t _pad;
};

kernel void v41_p1_logits_row_argmax_lse_fp32(
    constant V41LogitsRowArgmaxLseArgs& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.M || a.V == 0u || a.logits_ptr == 0ULL) return;
    device const float* row = reinterpret_cast<device const float*>(a.logits_ptr)
                            + uint64_t(tg_id) * uint64_t(a.V);

    threadgroup float tg_max[8];
    threadgroup uint  tg_idx[8];
    threadgroup float tg_sum[8];

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint32_t v = tid; v < a.V; v += 256u) {
        const float val = row[v] * a.inv_temp;
        if (!isnan(val) && (bi == 0xFFFFFFFFu || val > bv || (val == bv && v < bi))) { bv = val; bi = v; }
    }
    const float sg_m = simd_max(bv);
    const uint  sg_i = simd_min((bi != 0xFFFFFFFFu && bv == sg_m) ? bi : 0xFFFFFFFFu);
    if (lane == 0u) { tg_max[sg] = sg_m; tg_idx[sg] = sg_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vm = (lane < 8u) ? tg_max[lane] : -INFINITY;
        const uint  vi = (lane < 8u) ? tg_idx[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(vm);
        const uint  gi = simd_min((vi != 0xFFFFFFFFu && vm == gm) ? vi : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_max[0] = gm;
            tg_idx[0] = gi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = tg_max[0];
    const uint  row_arg = tg_idx[0];

    if (!isfinite(row_max)) {
        if (tid == 0u) {
            if (a.out_max_ptr != 0ULL) {
                reinterpret_cast<device float*>(a.out_max_ptr)[tg_id] = row_max;
            }
            if (a.out_lse_ptr != 0ULL) {
                reinterpret_cast<device float*>(a.out_lse_ptr)[tg_id] = row_max;
            }
            if (a.out_argmax_ptr != 0ULL) {
                reinterpret_cast<device int32_t*>(a.out_argmax_ptr)[tg_id] = int32_t(row_arg);
            }
        }
        return;
    }

    float se = 0.0f;
    for (uint32_t v = tid; v < a.V; v += 256u) {
        const float val = row[v] * a.inv_temp;
        if (!isnan(val)) se += exp(val - row_max);
    }
    se = simd_sum(se);
    if (lane == 0u) tg_sum[sg] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vs = (lane < 8u) ? tg_sum[lane] : 0.0f;
        const float tot = simd_sum(vs);
        if (lane == 0u) {
            if (a.out_max_ptr != 0ULL) {
                reinterpret_cast<device float*>(a.out_max_ptr)[tg_id] = row_max;
            }
            if (a.out_lse_ptr != 0ULL) {
                reinterpret_cast<device float*>(a.out_lse_ptr)[tg_id] = row_max + log(max(tot, 1e-38f));
            }
            if (a.out_argmax_ptr != 0ULL) {
                reinterpret_cast<device int32_t*>(a.out_argmax_ptr)[tg_id] = int32_t(row_arg);
            }
        }
    }
}

// ============================================================================
// H-NEW-3b: EXACT TRANSACTIONAL STAGED INDEXER KEY MERGE (0 B AGX3 SPILL!)
// Scores newly completed candidate idx_k_68 rows in VerifyStageBuffer (c_pos >= c_len_prior)
// using bit-exact P5 FP4 E2M1 + UE8M0 ReLU math and merges into top-512 idx_topk (and
// idx_blocks on candidate_source_layer) for BOTH linear AND branching verify trees!
// Grid: (M, 1, 1), tpg: (256, 1, 1)
// ============================================================================
struct V41VerifyMergeStagedIdxArgs {
    uint64_t idx_q_ptr;         // [M, 32, 128] bfloat
    uint64_t idx_w_ptr;         // [M, 32] float
    uint64_t stage_idx_ptr;     // verify_stage_idx + kv_src * kVerifyStageCapM * 68 ([M, 68] uchar)
    uint64_t scores_u16_ptr;    // Optional [M, P_stride] uint16 historical scores (0 -> use topk_sc_u16_ptr / state_pool_ptr)
    uint64_t topk_ptr;          // [M, 512] int32 in-place
    uint64_t blocks_ptr;        // Optional [M, 2048] int32 in-place (when is_cand_src != 0)
    uint64_t topk_sc_u16_ptr;   // Optional [M, 512] uint16 ordered scores emitted by P5 (eliminates 512-key serial re-score!)
    uint64_t blocks_sc_u16_ptr; // Optional [M, 2048] uint16 ordered block scores emitted by L20 P5 (enables ctx>=16K eviction!)
    uint64_t state_pool_ptr;    // BatchedV41StatePool*
    uint64_t seq_offsets_ptr;   // [B+1] uint32
    uint64_t seq_lens_ptr;      // [B] uint32
    uint64_t active_slots_ptr;  // [B] uint16
    uint64_t tree_anc_mask_ptr; // Optional [M] uint64 (0 -> linear)
    uint64_t tree_depth_ptr;    // Optional [M] uint16 (0 -> linear)
    uint32_t M;
    uint32_t B;
    uint32_t R_uniform;
    uint32_t ratio;
    uint32_t P_stride;
    uint32_t kv_src_idx;
    uint32_t is_cand_src;
    uint32_t idx_q_mx4_sc_off_u32; // UP6-P5: 0 = BF16 idx_q_ptr; != 0 = split-plane MXFP4 (sc = q + off*4)
    uint32_t flags;                // UP6-P8: bit0 = use topk_sc_u16_ptr for O(1) historical score reuse
};
static_assert(sizeof(V41VerifyMergeStagedIdxArgs) == 152u, "V41VerifyMergeStagedIdxArgs must be 152 B matching host ABI");

static inline ushort p1_bf16_ordered_exact(bfloat bf) {
    const ushort bits = as_type<ushort>(bf);
    if ((bits & 0x7FFFu) > 0x7F80u) return 0x007Fu;
    if ((bits & 0x7FFFu) == 0u)     return 0x8000u;
    return (bits & 0x8000u) ? ushort(~bits) : ushort(bits ^ 0x8000u);
}

static inline float4 p1_p5_fp4x4_scaled(ushort p2, float sc) {
    const uint p  = uint(p2);
    const uint lo = (p & 0x000Fu) | ((p & 0x00F0u) << 12);
    const uint hi = ((p >> 8) & 0x000Fu) | ((p & 0xF000u) << 4);
    const float2 f01 = float2(as_type<half2>(((lo & 0x00080008u) << 12) | ((lo & 0x00070007u) << 9)));
    const float2 f23 = float2(as_type<half2>(((hi & 0x00080008u) << 12) | ((hi & 0x00070007u) << 9)));
    return (float4(f01.x, f01.y, f23.x, f23.y) * 16384.0f) * sc;
}

static inline ushort p1_score_idx_key_68(
    const device bfloat* q_row,
    const device float*  w_row,
    const device uchar*  key68,
    threadgroup float*   tg_k,
    threadgroup float*   tg_h,
    uint tid,
    const device uchar*  q_sc_row = nullptr)
{
    if (tid < 32u) {
        const uint g = tid >> 3;
        const float sc = v41_ue8m0_to_f32(key68[64u + g]);
        const ushort p2 = *reinterpret_cast<const device ushort*>(key68 + tid * 2u);
        const float4 v4 = p1_p5_fp4x4_scaled(p2, sc);
        // Exact P5 BF16 k_bf rounding parity
        tg_k[tid * 4u + 0u] = float(bfloat(v4.x));
        tg_k[tid * 4u + 1u] = float(bfloat(v4.y));
        tg_k[tid * 4u + 2u] = float(bfloat(v4.z));
        tg_k[tid * 4u + 3u] = float(bfloat(v4.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads = 32 heads x 8 threads/head (16 dims/thread)
    const uint h = tid >> 3;
    const uint sub = tid & 7u;
    const uint d0 = sub * 16u;
    float acc = 0.0f;
    if (q_sc_row != nullptr) {
        const device uchar* qh_fp4 = reinterpret_cast<const device uchar*>(q_row) + ulong(h) * 64ul + ulong(d0 >> 1);
        const float q_sc = v41_ue8m0_to_f32(q_sc_row[ulong(h) * 4ul + ulong(d0 >> 5)]);
        for (uint g = 0u; g < 4u; ++g) {
            const ushort qp2 = *reinterpret_cast<const device ushort*>(qh_fp4 + ulong(g * 2u));
            const float4 q4 = p1_p5_fp4x4_scaled(qp2, q_sc);
            acc = fma(float(bfloat(q4.x)), tg_k[d0 + g * 4u + 0u], acc);
            acc = fma(float(bfloat(q4.y)), tg_k[d0 + g * 4u + 1u], acc);
            acc = fma(float(bfloat(q4.z)), tg_k[d0 + g * 4u + 2u], acc);
            acc = fma(float(bfloat(q4.w)), tg_k[d0 + g * 4u + 3u], acc);
        }
    } else {
        const device bfloat* qh = q_row + ulong(h) * 128ul + ulong(d0);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(float(qh[i]), tg_k[d0 + i], acc);
        }
    }
    // 8-lane sub-group sum inside 32-lane simdgroup
    acc += simd_shuffle_xor(acc, ushort(1));
    acc += simd_shuffle_xor(acc, ushort(2));
    acc += simd_shuffle_xor(acc, ushort(4));
    if (sub == 0u) {
        const float d_bf = float(bfloat(acc));
        const float rel = (d_bf < 0.0f) ? 0.0f : d_bf;
        tg_h[h] = float(bfloat(rel * w_row[h]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact P5 32-head sequential sum (zero simd_sum tree-reduction ULP drift!)
    if (tid == 0u) {
        float sum32 = 0.0f;
        for (uint hi = 0u; hi < 32u; ++hi) {
            sum32 += tg_h[hi];
        }
        tg_h[0] = sum32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return p1_bf16_ordered_exact(bfloat(tg_h[0]));
}

// TB-2 opt-in --opt-in-idx-turbo2 scorer for transactional verify merge (matches p5_turbo2_score_soa128!)
static inline ushort p1_score_idx_key_turbo2(
    const device bfloat* q_row,
    const device float*  w_row,
    const device uchar*  data32,
    float                norm_f,
    bool                 unbiased,
    threadgroup float*   tg_k,
    threadgroup float*   tg_h,
    uint tid,
    uint sg,
    uint lane)
{
    if (sg == 0u) {
        const device uint32_t* du = reinterpret_cast<const device uint32_t*>(data32);
        const uint w0 = du[(lane < 16u) ? 0u : 1u];
        const uint w1 = du[(lane < 16u) ? 2u : 3u];
        const uint w2 = du[(lane < 16u) ? 4u : 5u];
        const uint w3 = du[(lane < 16u) ? 6u : 7u];
        const uint sh = (lane & 15u) * 2u;
        const uint c0 = (w0 >> (sh & 31u)) & 3u;
        const uint c1 = (w1 >> (sh & 31u)) & 3u;
        const uint c2 = (w2 >> (sh & 31u)) & 3u;
        const uint c3 = (w3 >> (sh & 31u)) & 3u;
        if (unbiased) {
            tg_k[0u * 32u + lane] = kTurbo2UnbLut128[c0] * norm_f;
            tg_k[1u * 32u + lane] = kTurbo2UnbLut128[c1] * norm_f;
            tg_k[2u * 32u + lane] = kTurbo2UnbLut128[c2] * norm_f;
            tg_k[3u * 32u + lane] = kTurbo2UnbLut128[c3] * norm_f;
        } else {
            tg_k[0u * 32u + lane] = kTurbo2Lut128[c0] * norm_f;
            tg_k[1u * 32u + lane] = kTurbo2Lut128[c1] * norm_f;
            tg_k[2u * 32u + lane] = kTurbo2Lut128[c2] * norm_f;
            tg_k[3u * 32u + lane] = kTurbo2Lut128[c3] * norm_f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 SGs x 4 heads/SG = 32 heads; each SG rotates its head via zero-spill 1-SG RHT-128!
    for (uint h = sg; h < kIdxHeads; h += 8u) {
        const device bfloat* qh = q_row + ulong(h) * 128ul;
        float q0 = float(qh[0u * 32u + lane]);
        float q1 = float(qh[1u * 32u + lane]);
        float q2 = float(qh[2u * 32u + lane]);
        float q3 = float(qh[3u * 32u + lane]);
        v41_turbo_rht128_fwd_sg(q0, q1, q2, q3, lane);
        const float dp = q0 * tg_k[0u * 32u + lane]
                       + q1 * tg_k[1u * 32u + lane]
                       + q2 * tg_k[2u * 32u + lane]
                       + q3 * tg_k[3u * 32u + lane];
        const float s_tot = simd_sum(dp);
        if (lane == 0u) {
            const float d_bf = float(bfloat(s_tot));
            const float rel = (d_bf < 0.0f) ? 0.0f : d_bf;
            tg_h[h] = float(bfloat(rel * w_row[h]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float sum32 = 0.0f;
        for (uint hi = 0u; hi < 32u; ++hi) {
            sum32 += tg_h[hi];
        }
        tg_h[0] = sum32;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return p1_bf16_ordered_exact(bfloat(tg_h[0]));
}

kernel void v41_p1_verify_merge_staged_idx(
    constant V41VerifyMergeStagedIdxArgs& a [[buffer(0)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.M || a.ratio == 0u || a.state_pool_ptr == 0ULL) return;
    const device uint32_t* seq_offs = reinterpret_cast<const device uint32_t*>(a.seq_offsets_ptr);
    const device uint32_t* seq_lens = reinterpret_cast<const device uint32_t*>(a.seq_lens_ptr);
    const device uint16_t* act_slots = reinterpret_cast<const device uint16_t*>(a.active_slots_ptr);
    const device BatchedV41StatePool* sp = reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr);
    const device int32_t* slot_pos = reinterpret_cast<const device int32_t*>(sp->slot_pos_ptr);

    // Resolve batch b and local node qi via binary search on seq_offs
    uint lo = 0u, hi = a.B;
    while (lo + 1u < hi) {
        const uint mid = (lo + hi) >> 1;
        if (seq_offs[mid] <= tg_id) lo = mid;
        else hi = mid;
    }
    const uint b = lo;
    if (b >= a.B) return;
    const uint seq_off = seq_offs[b];
    const uint R_b = (seq_lens != nullptr) ? seq_lens[b] : a.R_uniform;
    const uint qi = tg_id - seq_off;
    const uint slot_id = uint(act_slots[b]);
    const uint32_t ms_vm = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
    if (slot_id >= ms_vm) return;

    const uint start_pos = uint(max(0, slot_pos[slot_id] + 1));
    const uint c_len_prior = start_pos / a.ratio;
    const device uint16_t* t_dep = reinterpret_cast<const device uint16_t*>(a.tree_depth_ptr);
    const device uint64_t* t_msk = reinterpret_cast<const device uint64_t*>(a.tree_anc_mask_ptr);
    const uint depth_q = (t_dep != nullptr) ? uint(t_dep[tg_id]) : qi;
    const uint vis_full = (start_pos + depth_q + 1u) / a.ratio;
    if (vis_full <= c_len_prior) return;

    threadgroup float    tg_k[128];
    threadgroup float    tg_h[32];
    threadgroup int32_t  tg_top_idx[512];
    threadgroup uint32_t tg_top_sc[512];
    threadgroup uint32_t tg_cand_cpos[64];
    threadgroup uint32_t tg_cand_mrow[64];
    threadgroup ushort   tg_cand_sc[64];
    threadgroup uint32_t tg_n_cands[1];
    threadgroup uint32_t tg_red_val[8];
    threadgroup uint32_t tg_red_slot[8];

    // 1. Collect newly completed ancestor candidate compressed rows (<= 64), deduplicated & sorted ascending by c_pos!
    if (tid == 0u) {
        const uint64_t anc = (t_msk != nullptr) ? t_msk[tg_id] : 0ULL;
        const uint r_lim = min(R_b, kVerifyMaxTreeNodes);
        uint cnt = 0u;
        for (uint cand = 0u; cand < r_lim; ++cand) {
            const bool is_anc = (t_msk != nullptr) ? (((anc >> cand) & 1ULL) != 0ULL) : (cand <= qi);
            if (!is_anc) continue;
            const uint d_c = (t_dep != nullptr) ? uint(t_dep[seq_off + cand]) : cand;
            const uint abs_p = start_pos + d_c;
            if (((abs_p + 1u) % a.ratio) != 0u) continue;
            const uint c_pos = abs_p / a.ratio;
            if (c_pos >= c_len_prior && c_pos < vis_full && cnt < 64u) {
                bool dup = false;
                for (uint j = 0u; j < cnt; ++j) {
                    if (tg_cand_cpos[j] == c_pos) { dup = true; break; }
                }
                if (!dup) {
                    // Insertion sort ascending by c_pos
                    uint pos_i = cnt;
                    while (pos_i > 0u && tg_cand_cpos[pos_i - 1u] > c_pos) {
                        tg_cand_cpos[pos_i] = tg_cand_cpos[pos_i - 1u];
                        tg_cand_mrow[pos_i] = tg_cand_mrow[pos_i - 1u];
                        pos_i -= 1u;
                    }
                    tg_cand_cpos[pos_i] = c_pos;
                    tg_cand_mrow[pos_i] = seq_off + cand;
                    cnt += 1u;
                }
            }
        }
        tg_n_cands[0] = cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_cands = tg_n_cands[0];
    if (n_cands == 0u) return;

    const device uchar*  q_sc_row = (a.idx_q_mx4_sc_off_u32 != 0u)
        ? (reinterpret_cast<const device uchar*>(a.idx_q_ptr) + ulong(a.idx_q_mx4_sc_off_u32) * 4ul + ulong(tg_id) * 128ul)
        : nullptr;
    const device bfloat* q_row = (q_sc_row != nullptr)
        ? reinterpret_cast<const device bfloat*>(reinterpret_cast<const device uchar*>(a.idx_q_ptr) + ulong(tg_id) * 2048ul)
        : (reinterpret_cast<const device bfloat*>(a.idx_q_ptr) + ulong(tg_id) * 4096ul);
    const device float*  w_row = reinterpret_cast<const device float*>(a.idx_w_ptr)  + ulong(tg_id) * 32ul;
    const device uchar*  st_base = reinterpret_cast<const device uchar*>(a.stage_idx_ptr);
    device int32_t* topk_row = reinterpret_cast<device int32_t*>(a.topk_ptr) + ulong(tg_id) * 512ul;

    // 2. Load current top-512 historical indices and their exact uint16 ordered scores.
    //    NP-2 (RT1-D3-04): prefer compact topk_sc_u16_ptr[M, 512] emitted by all 8L P5 kernels
    //    (eliminates the 512-key serial state_pool_ptr re-score cliff on L2..L36!).
    device ushort* topk_sc_row = (a.topk_sc_u16_ptr != 0ULL)
        ? (reinterpret_cast<device ushort*>(a.topk_sc_u16_ptr) + ulong(tg_id) * 512ul)
        : nullptr;
    const device ushort* sc_row = (a.scores_u16_ptr != 0ULL)
        ? (reinterpret_cast<const device ushort*>(a.scores_u16_ptr) + ulong(tg_id) * ulong(a.P_stride))
        : nullptr;
    bool any_needs_sp_score = false;
    for (uint i = tid; i < 512u; i += 256u) {
        const int32_t idx = topk_row[i];
        tg_top_idx[i] = idx;
        if (idx < 0 || uint(idx) >= c_len_prior) {
            tg_top_sc[i] = 0u;
        } else if (topk_sc_row != nullptr) {
            tg_top_sc[i] = uint32_t(topk_sc_row[i]) + 1u; // +1 so empty/invalid (0u) always sorts strictly below valid!
        } else if (sc_row != nullptr && uint(idx) < a.P_stride) {
            tg_top_sc[i] = uint32_t(sc_row[idx]) + 1u;
        } else {
            tg_top_sc[i] = 0xFFFFFFFFu; // sentinel: scored below via state_pool_ptr
            any_needs_sp_score = true;
        }
    }
    const bool sg_any_sp = simd_any(any_needs_sp_score);
    if (lane == 0u) tg_red_val[sg] = sg_any_sp ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool need_sp_loop = (tg_red_val[0] | tg_red_val[1] | tg_red_val[2] | tg_red_val[3] |
                               tg_red_val[4] | tg_red_val[5] | tg_red_val[6] | tg_red_val[7]) != 0u;

    const bool is_idx_turbo2 = (sp->idx_row_bytes == kIdxTurbo2RowBytes);

    // If post-cand (sc_row == nullptr) or any idx >= P_stride, compute exact scores via state_pool_ptr
    if (need_sp_loop && a.kv_src_idx < kNumKvSrcLayers && sp->page_table_ptr != 0ULL && sp->idx_slab_shift < 32u &&
        sp->max_batch > 0u && sp->max_batch <= kMaxBatch && slot_id < sp->max_batch) {
        const device int32_t* pt = reinterpret_cast<const device int32_t*>(sp->page_table_ptr);
        for (uint i = 0u; i < 512u; ++i) {
            if (tg_top_sc[i] != 0xFFFFFFFFu) continue;
            const int32_t idx = tg_top_idx[i];
            const uint page_idx = uint(idx) >> 7;
            const uint row_in_pg = uint(idx) & 127u;
            const device uchar* kp = nullptr;
            float knorm = 0.0f;
            if (idx >= 0 && page_idx < kMaxPagesPerSeq) {
                const uint32_t ms_pt = (sp->max_batch > 0u && sp->max_batch <= kMaxBatch) ? sp->max_batch : kMaxBatch;
                const int32_t phys = pt[(ulong(a.kv_src_idx) * ulong(ms_pt) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx)];
                if (phys >= 0 && uint(phys) < sp->n_idx_pages_cap) {
                    const uint slab_id = (sp->idx_slab_shift > 0u) ? (uint(phys) >> sp->idx_slab_shift) : 0u;
                    const uint in_slb  = (sp->idx_slab_shift > 0u) ? (uint(phys) & sp->idx_slab_mask) : uint(phys);
                    if (slab_id < 8u) {
                        const uint64_t sa = (slab_id >= 4u) ? sp->idx_page_slab_ptrs_hi[slab_id - 4u] : sp->idx_page_slab_ptrs[slab_id];
                        if (sa != 0ULL) {
                            const device uchar* sbase = reinterpret_cast<const device uchar*>(sa);
                            if (is_idx_turbo2) {
                                kp = sbase + v41_soa128_data_offset(in_slb, row_in_pg, kIdxTurbo2DataRowBytes);
                                knorm = float(*reinterpret_cast<const device half*>(
                                    sbase + v41_soa128_norm_offset(in_slb, row_in_pg, kIdxTurbo2DataRowBytes)));
                            } else {
                                kp = sbase + (ulong(in_slb) * ulong(kPageRows) + ulong(row_in_pg)) * ulong(kIdxRowBytes);
                            }
                        }
                    }
                }
            }
            const ushort sc16 = (kp != nullptr)
                ? (is_idx_turbo2
                    ? p1_score_idx_key_turbo2(q_row, w_row, kp, knorm, /*unbiased=*/false, tg_k, tg_h, tid, sg, lane)
                    : p1_score_idx_key_68(q_row, w_row, kp, tg_k, tg_h, tid))
                : ushort(0u);
            if (tid == 0u) tg_top_sc[i] = (kp != nullptr) ? (uint32_t(sc16) + 1u) : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (need_sp_loop) {
        // Fail-closed: clear unresolved sentinel scores so they cannot persist as 0xFFFFFFFFu into merge.
        for (uint i = tid; i < 512u; i += 256u) {
            if (tg_top_sc[i] == 0xFFFFFFFFu) tg_top_sc[i] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Score each newly staged candidate key & merge into top-512, PRESERVING ascending chronological order (L-DELTA-2)!
    for (uint ci = 0u; ci < n_cands; ++ci) {
        const uint c_pos = tg_cand_cpos[ci];
        const uint mrow  = tg_cand_mrow[ci];
        const device uchar* kp = st_base + ulong(mrow) * ulong(kIdxRowBytes);
        const ushort cand_sc16 = is_idx_turbo2
            ? p1_score_idx_key_turbo2(
                  q_row, w_row, kp,
                  float(*reinterpret_cast<const device half*>(kp + kIdxTurbo2DataRowBytes)),
                  /*unbiased=*/false,
                  tg_k, tg_h, tid, sg, lane)
            : p1_score_idx_key_68(q_row, w_row, kp, tg_k, tg_h, tid);
        if (tid == 0u) tg_cand_sc[ci] = cand_sc16;
        const uint32_t cand_sc = uint32_t(cand_sc16) + 1u;

        // Find weakest slot in tg_top_sc[0..511] (smallest score; on tie, largest idx!)
        uint32_t w_sc = 0xFFFFFFFFu;
        int32_t  w_ix = -1;
        uint32_t w_sl = 0u;
        for (uint i = tid; i < 512u; i += 256u) {
            const uint32_t s_i = tg_top_sc[i];
            const int32_t  x_i = tg_top_idx[i];
            if (s_i < w_sc || (s_i == w_sc && x_i > w_ix)) {
                w_sc = s_i; w_ix = x_i; w_sl = i;
            }
        }
        // Reduce across simdgroup -> threadgroup
        const uint32_t sg_min_sc = simd_min(w_sc);
        const int32_t  sg_max_ix = simd_max((w_sc == sg_min_sc) ? w_ix : -2);
        const uint32_t sg_pick   = simd_min((w_sc == sg_min_sc && w_ix == sg_max_ix) ? w_sl : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_red_val[sg] = sg_min_sc;
            tg_red_slot[sg] = sg_pick;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint32_t g_sc = 0xFFFFFFFFu;
            int32_t  g_ix = -2;
            uint32_t g_sl = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                const uint32_t sl = tg_red_slot[s];
                if (sl >= 512u) continue;
                const uint32_t sc_s = tg_top_sc[sl];
                const int32_t  ix_s = tg_top_idx[sl];
                if (sc_s < g_sc || (sc_s == g_sc && ix_s > g_ix)) {
                    g_sc = sc_s; g_ix = ix_s; g_sl = sl;
                }
            }
            if (cand_sc > g_sc || (cand_sc == g_sc && (g_ix < 0 || int32_t(c_pos) < g_ix))) {
                // Shift [g_sl+1..511] left by 1 and insert c_pos in exact ascending chronological order!
                uint ins = g_sl;
                while (ins + 1u < 512u && tg_top_idx[ins + 1u] < int32_t(c_pos)) {
                    tg_top_idx[ins] = tg_top_idx[ins + 1u];
                    tg_top_sc[ins]  = tg_top_sc[ins + 1u];
                    ins += 1u;
                }
                tg_top_idx[ins] = int32_t(c_pos);
                tg_top_sc[ins]  = cand_sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Write chronologically sorted merged top-512 back to sc.idx_topk (and sc.idx_topk_sc_u16 if bound)
    for (uint i = tid; i < 512u; i += 256u) {
        topk_row[i] = tg_top_idx[i];
        if (topk_sc_row != nullptr) {
            topk_sc_row[i] = (tg_top_sc[i] > 0u) ? ushort(tg_top_sc[i] - 1u) : ushort(0x007Fu);
        }
    }

    // 5. NP-2 (RT1-D3-04) FIX for p1:2248-2263: On candidate_source_layer (L20), NEVER silently drop
    //    newly staged candidate blocks when blk_row[2048] is full (ctx >= 16,384 keys), and NEVER evict
    //    force_latest! Uses blocks_sc_u16_ptr[M, 2048] (when bound) to find & evict the exact weakest
    //    historical block (smallest score, breaking ties by largest blk_id) in O(2048/256) parallel steps,
    //    preserving exact ascending chronological order!
    if (a.is_cand_src != 0u && a.blocks_ptr != 0ULL) {
        device int32_t* blk_row = reinterpret_cast<device int32_t*>(a.blocks_ptr) + ulong(tg_id) * ulong(kCandTopKBlocks);
        device ushort* blk_sc_row = (a.blocks_sc_u16_ptr != 0ULL)
            ? (reinterpret_cast<device ushort*>(a.blocks_sc_u16_ptr) + ulong(tg_id) * ulong(kCandTopKBlocks))
            : nullptr;
        const int32_t latest_blk_full = (vis_full > 0u) ? int32_t((vis_full - 1u) >> 3) : -1;

        // If latest_blk_full advanced past prior latest block (c_len_prior - 1) >> 3, P5 wrote sentinel
        // 0xFF80u into blk_sc_row for that prior latest block. Re-score ALL non-latest slots carrying
        // 0xFF80u via state_pool_ptr so a legitimate historical +inf block stays 0xFF80u while the true
        // prior latest block is un-pinned to its real 8-key bmax (0-diff exact at ctx >= 16K!).
        if (blk_sc_row != nullptr && sp->page_table_ptr != 0ULL && a.kv_src_idx < kNumKvSrcLayers && sp->idx_slab_shift < 32u) {
            const device int32_t* pt = reinterpret_cast<const device int32_t*>(sp->page_table_ptr);
            uint32_t pin_cursor = 0u;
            while (pin_cursor < kCandTopKBlocks) {
                uint32_t local_pin = 0xFFFFFFFFu;
                for (uint j = pin_cursor + tid; j < kCandTopKBlocks; j += 256u) {
                    const int32_t v = blk_row[j];
                    if (v >= 0 && v != latest_blk_full && blk_sc_row[j] == 0xFF80u) {
                        local_pin = min(local_pin, j);
                    }
                }
                const uint32_t sg_pin = simd_min(local_pin);
                if (lane == 0u) tg_red_slot[sg] = sg_pin;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t pin_slot = 0xFFFFFFFFu;
                for (uint s = 0u; s < 8u; ++s) pin_slot = min(pin_slot, tg_red_slot[s]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (pin_slot >= kCandTopKBlocks) break;

                const int32_t pv = blk_row[pin_slot];
                ushort true_bm = 0x007Fu;
                const uint k0 = uint(pv) << 3;
                for (uint r = 0u; r < 8u; ++r) {
                    const uint k_idx = k0 + r;
                    if (k_idx >= c_len_prior) break;
                    const uint page_idx  = k_idx >> 7;
                    const uint row_in_pg = k_idx & 127u;
                    const device uchar* kp = nullptr;
                    float knorm = 0.0f;
                    if (page_idx < kMaxPagesPerSeq) {
                        const int32_t phys = pt[(ulong(a.kv_src_idx) * ulong(ms_vm) + ulong(slot_id)) * ulong(kMaxPagesPerSeq) + ulong(page_idx)];
                        if (phys >= 0 && uint(phys) < sp->n_idx_pages_cap) {
                            const uint slab_id = (sp->idx_slab_shift > 0u) ? (uint(phys) >> sp->idx_slab_shift) : 0u;
                            const uint in_slb  = (sp->idx_slab_shift > 0u) ? (uint(phys) & sp->idx_slab_mask) : uint(phys);
                            if (slab_id < 8u) {
                                const uint64_t sa = (slab_id >= 4u) ? sp->idx_page_slab_ptrs_hi[slab_id - 4u] : sp->idx_page_slab_ptrs[slab_id];
                                if (sa != 0ULL) {
                                    const device uchar* sbase = reinterpret_cast<const device uchar*>(sa);
                                    if (is_idx_turbo2) {
                                        kp = sbase + v41_soa128_data_offset(in_slb, row_in_pg, kIdxTurbo2DataRowBytes);
                                        knorm = float(*reinterpret_cast<const device half*>(
                                            sbase + v41_soa128_norm_offset(in_slb, row_in_pg, kIdxTurbo2DataRowBytes)));
                                    } else {
                                        kp = sbase + (ulong(in_slb) * ulong(kPageRows) + ulong(row_in_pg)) * ulong(kIdxRowBytes);
                                    }
                                }
                            }
                        }
                    }
                    if (kp != nullptr) {
                        const ushort ksc = is_idx_turbo2
                            ? p1_score_idx_key_turbo2(q_row, w_row, kp, knorm, /*unbiased=*/false, tg_k, tg_h, tid, sg, lane)
                            : p1_score_idx_key_68(q_row, w_row, kp, tg_k, tg_h, tid);
                        true_bm = max(true_bm, ksc);
                    }
                }
                if (tid == 0u) blk_sc_row[pin_slot] = true_bm;
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                pin_cursor = pin_slot + 1u;
            }
        }

        // Iterate over distinct staged blocks (tg_cand_cpos is already sorted ascending by c_pos!)
        uint ci = 0u;
        while (ci < n_cands) {
            const int32_t blk_id = int32_t(tg_cand_cpos[ci] >> 3);
            ushort blk_max_sc = tg_cand_sc[ci];
            uint cj = ci + 1u;
            while (cj < n_cands && int32_t(tg_cand_cpos[cj] >> 3) == blk_id) {
                blk_max_sc = max(blk_max_sc, tg_cand_sc[cj]);
                ++cj;
            }
            ci = cj;
            const bool is_latest = (blk_id == latest_blk_full);
            const uint32_t cand_blk_sc = is_latest ? 0xFF80u : uint32_t(blk_max_sc);

            // Parallel scan across 2,048 block slots for (found, empty_slot, weakest_slot)
            uint32_t local_found = 0xFFFFFFFFu;
            uint32_t local_empty = 0xFFFFFFFFu;
            uint32_t w_sc = 0xFFFFFFFFu;
            int32_t  w_ix = -2;
            uint32_t w_sl = 0xFFFFFFFFu;
            for (uint j = tid; j < kCandTopKBlocks; j += 256u) {
                const int32_t v = blk_row[j];
                if (v == blk_id) {
                    local_found = min(local_found, j);
                } else if (v < 0) {
                    local_empty = min(local_empty, j);
                } else {
                    uint32_t s_j = 0x007Fu;
                    if (blk_sc_row != nullptr) {
                        s_j = uint32_t(blk_sc_row[j]);
                    } else if (sc_row != nullptr) {
                        const uint k0 = uint(v) << 3;
                        ushort bm = 0x007Fu;
                        for (uint r = 0u; r < 8u; ++r) {
                            if (k0 + r < a.P_stride && k0 + r < c_len_prior) bm = max(bm, sc_row[k0 + r]);
                        }
                        s_j = uint32_t(bm);
                    } else {
                        // Without score buffer, rank older non-latest blocks weakest by largest slot index
                        s_j = (v == latest_blk_full) ? 0xFF80u : 0x8000u;
                    }
                    // Never evict latest_blk_full or a previously inserted staged block (v >= c_len_prior>>3 && is_latest)
                    if (v != latest_blk_full) {
                        if (s_j < w_sc || (s_j == w_sc && v > w_ix)) {
                            w_sc = s_j; w_ix = v; w_sl = j;
                        }
                    }
                }
            }
            const uint32_t sg_found = simd_min(local_found);
            const uint32_t sg_empty = simd_min(local_empty);
            if (lane == 0u) {
                tg_red_val[sg]  = sg_found;
                tg_red_slot[sg] = sg_empty;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint32_t g_found = 0xFFFFFFFFu;
            uint32_t g_empty = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                g_found = min(g_found, tg_red_val[s]);
                g_empty = min(g_empty, tg_red_slot[s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (g_found < kCandTopKBlocks) {
                if (tid == 0u && blk_sc_row != nullptr) {
                    blk_sc_row[g_found] = max(blk_sc_row[g_found], ushort(cand_blk_sc));
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                continue;
            }

            if (g_empty < kCandTopKBlocks) {
                if (tid == 0u) {
                    uint ins = g_empty;
                    while (ins + 1u < kCandTopKBlocks && blk_row[ins + 1u] < blk_id) {
                        blk_row[ins] = blk_row[ins + 1u];
                        if (blk_sc_row != nullptr) blk_sc_row[ins] = blk_sc_row[ins + 1u];
                        ins += 1u;
                    }
                    blk_row[ins] = blk_id;
                    if (blk_sc_row != nullptr) blk_sc_row[ins] = ushort(cand_blk_sc);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                continue;
            }

            // Full 2,048-slot table (ctx >= 16,384 keys): reduce global weakest evictable slot
            const uint32_t sg_min_sc = simd_min(w_sc);
            const int32_t  sg_max_ix = simd_max((w_sc == sg_min_sc) ? w_ix : -2);
            const uint32_t sg_pick   = simd_min((w_sc == sg_min_sc && w_ix == sg_max_ix) ? w_sl : 0xFFFFFFFFu);
            if (lane == 0u) {
                tg_red_val[sg]  = sg_min_sc;
                tg_red_slot[sg] = sg_pick;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint32_t g_sc = 0xFFFFFFFFu;
                int32_t  g_ix = -2;
                uint32_t g_sl = 0xFFFFFFFFu;
                for (uint s = 0u; s < 8u; ++s) {
                    const uint32_t sl = tg_red_slot[s];
                    if (sl >= kCandTopKBlocks) continue;
                    const uint32_t sc_s = tg_red_val[s];
                    const int32_t  ix_s = blk_row[sl];
                    if (sc_s < g_sc || (sc_s == g_sc && ix_s > g_ix)) {
                        g_sc = sc_s; g_ix = ix_s; g_sl = sl;
                    }
                }
                if (g_sl < kCandTopKBlocks &&
                    (is_latest || cand_blk_sc > g_sc || (cand_blk_sc == g_sc && blk_id < g_ix))) {
                    uint ins = g_sl;
                    while (ins + 1u < kCandTopKBlocks && blk_row[ins + 1u] < blk_id) {
                        blk_row[ins] = blk_row[ins + 1u];
                        if (blk_sc_row != nullptr) blk_sc_row[ins] = blk_sc_row[ins + 1u];
                        ins += 1u;
                    }
                    while (ins > 0u && blk_row[ins - 1u] > blk_id) {
                        blk_row[ins] = blk_row[ins - 1u];
                        if (blk_sc_row != nullptr) blk_sc_row[ins] = blk_sc_row[ins - 1u];
                        ins -= 1u;
                    }
                    blk_row[ins] = blk_id;
                    if (blk_sc_row != nullptr) blk_sc_row[ins] = ushort(cand_blk_sc);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// TB-2 OPT-IN ROTATED-DOMAIN TURBOQUANT PACK / APPEND / RHT-512 KERNELS
//   Strictly opt-in (NEVER invoked when --opt-in-kv-codec=none!).
//   0 B AGX3 stack spill, <= 2.2 KiB TGMem, ZERO NAX H_16 x H_32, ZERO bfloat +=.
// ============================================================================

// RMSNorm(512) -> latent_bf -> Inline YaRN RoPE(448..511) -> L2 norm (FP16) -> 1-SG RHT-512
// -> Beta(512) Lloyd-Max 3-bit (192 B) or 2-bit unbiased (128 B) + 2 B FP16 norm (SoA-128 staging)
// Grid: (C, 1, 1), tpg = (128, 1, 1) (4 SGs; SG 0 executes 1-SG zero-spill RHT-512 & bit-pack).
kernel void v41_p1_comp_norm_rope_pack_turbo(
    constant V41TurboKvPackArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.C) return;
    if (a.codec_mode != kKvCodecTurboLloyd3Bit && a.codec_mode != kKvCodecTurboLloyd2BitUnbiased) return;
    const uint32_t src_row = (a.src_row_idx_ptr != 0ULL)
        ? reinterpret_cast<device const uint32_t*>(a.src_row_idx_ptr)[tg_id]
        : tg_id;

    threadgroup float tg_red[4];
    threadgroup float tg_v[kHeadDim];

    if ((a.flags & 4u) != 0u) {
        // Direct raw BF16/FP32 post-RoPE row pack (used for verification & pre-normalized rows)
        float sq = 0.0f;
        for (uint i = tid; i < kHeadDim; i += 128u) {
            const float v = (a.flags & 1u)
                ? reinterpret_cast<device const float*>(a.in_ptr)[uint64_t(src_row) * kHeadDim + i]
                : float(reinterpret_cast<device const bfloat*>(a.in_ptr)[uint64_t(src_row) * kHeadDim + i]);
            tg_v[i] = v;
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_red[0] = sqrt(tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const bfloat* nw = reinterpret_cast<device const bfloat*>(a.norm_w_ptr);
        device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
        device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
        device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);
        device bfloat* lat_out = (a.latent_ptr != 0ULL)
            ? (reinterpret_cast<device bfloat*>(a.latent_ptr) + uint64_t(tg_id) * kHeadDim)
            : nullptr;

        float sq = 0.0f;
        for (uint i = tid; i < kHeadDim; i += 128u) {
            const float v = (a.flags & 1u)
                ? float(bfloat(reinterpret_cast<device const float*>(a.in_ptr)[uint64_t(src_row) * kHeadDim + i]))
                : float(reinterpret_cast<device const bfloat*>(a.in_ptr)[uint64_t(src_row) * kHeadDim + i]);
            tg_v[i] = v;
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float tot = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
            tg_red[0] = rsqrt(tot / float(kHeadDim) + a.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = tg_red[0];

        for (uint i = tid; i < kHeadDim; i += 128u) {
            const bfloat nv = bfloat(tg_v[i] * inv * float(nw[i]));
            if (lat_out != nullptr) lat_out[i] = nv;
            tg_v[i] = float(nv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            const int32_t pos = max(0, pos_arr[tg_id]);
            float c_v = 1.0f, s_v = 0.0f;
            if (a.sin_ptr == 0ULL || (a.flags & 2u) != 0u) {
                device const V41InlineRopeParams* rp =
                    reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
                v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, false, c_v, s_v);
            } else {
                c_v = cos_t[uint64_t(pos) * 32u + tid];
                s_v = sin_t[uint64_t(pos) * 32u + tid];
            }
            const float r0 = tg_v[448u + 2u * tid];
            const float r1 = tg_v[448u + 2u * tid + 1u];
            float y0 = 0.0f, y1 = 0.0f;
            v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
            tg_v[448u + 2u * tid]      = y0;
            tg_v[448u + 2u * tid + 1u] = y1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sq2 = 0.0f;
        for (uint i = tid; i < kHeadDim; i += 128u) {
            const float v = tg_v[i];
            sq2 += v * v;
        }
        sq2 = simd_sum(sq2);
        if (lane == 0u) tg_red[sg] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_red[0] = sqrt(tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // SG 0 performs exact 1-SG zero-spill RHT-512 (sqrt(d) * R(u) = H_512(diag(s) * u)!) + Lloyd-Max bit-pack!
    if (sg == 0u) {
        const float raw_norm_f = tg_red[0];
        const float norm_f = isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f;
        const float inv_n = (norm_f > 0.0f) ? (1.0f / norm_f) : 0.0f;
        if (lane == 0u) {
            reinterpret_cast<device half*>(a.out_norm_ptr)[tg_id] = half(norm_f);
        }

        float v0  = tg_v[0u  * 32u + lane] * inv_n; float v1  = tg_v[1u  * 32u + lane] * inv_n;
        float v2  = tg_v[2u  * 32u + lane] * inv_n; float v3  = tg_v[3u  * 32u + lane] * inv_n;
        float v4  = tg_v[4u  * 32u + lane] * inv_n; float v5  = tg_v[5u  * 32u + lane] * inv_n;
        float v6  = tg_v[6u  * 32u + lane] * inv_n; float v7  = tg_v[7u  * 32u + lane] * inv_n;
        float v8  = tg_v[8u  * 32u + lane] * inv_n; float v9  = tg_v[9u  * 32u + lane] * inv_n;
        float v10 = tg_v[10u * 32u + lane] * inv_n; float v11 = tg_v[11u * 32u + lane] * inv_n;
        float v12 = tg_v[12u * 32u + lane] * inv_n; float v13 = tg_v[13u * 32u + lane] * inv_n;
        float v14 = tg_v[14u * 32u + lane] * inv_n; float v15 = tg_v[15u * 32u + lane] * inv_n;

        // z = sqrt(512) * R(u) = H_512(diag(s) * u) (exact cancellation of sqrt(512)!)
        v41_turbo_apply_signs512_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
        v41_turbo_fwht512_unnorm_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);

        if (a.codec_mode == kKvCodecTurboLloyd3Bit) {
            device uint32_t* dst = reinterpret_cast<device uint32_t*>(
                reinterpret_cast<device uint8_t*>(a.out_data_ptr) + uint64_t(tg_id) * kKvTurbo3DataRowBytes);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v0),  lane, dst + 0u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v1),  lane, dst + 1u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v2),  lane, dst + 2u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v3),  lane, dst + 3u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v4),  lane, dst + 4u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v5),  lane, dst + 5u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v6),  lane, dst + 6u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v7),  lane, dst + 7u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v8),  lane, dst + 8u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v9),  lane, dst + 9u  * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v10), lane, dst + 10u * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v11), lane, dst + 11u * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v12), lane, dst + 12u * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v13), lane, dst + 13u * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v14), lane, dst + 14u * 3u);
            v41_turbo_pack3_32_sg(v41_turbo_quant3_512(v15), lane, dst + 15u * 3u);
        } else {
            device uint32_t* dst = reinterpret_cast<device uint32_t*>(
                reinterpret_cast<device uint8_t*>(a.out_data_ptr) + uint64_t(tg_id) * kKvTurbo2DataRowBytes);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v0),  lane, dst + 0u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v1),  lane, dst + 1u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v2),  lane, dst + 2u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v3),  lane, dst + 3u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v4),  lane, dst + 4u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v5),  lane, dst + 5u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v6),  lane, dst + 6u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v7),  lane, dst + 7u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v8),  lane, dst + 8u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v9),  lane, dst + 9u  * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v10), lane, dst + 10u * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v11), lane, dst + 11u * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v12), lane, dst + 12u * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v13), lane, dst + 13u * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v14), lane, dst + 14u * 2u);
            v41_turbo_pack2_32_sg(v41_turbo_quant2_512(v15), lane, dst + 15u * 2u);
        }
    }
}

// Append packed SoA-128 rows (data_row_bytes + 2 B FP16 norm) into paged KV (16 slabs) or Idx (8 slabs lo+hi)!
// Grid: (C, 1, 1), tpg = (64, 1, 1), 0 B TGMem, 0 B AGX3 stack spill.
kernel void v41_p1_append_soa128_pages(
    constant V41TurboAppendSoaArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.C) return;
    if (a.kv_src_idx >= kNumKvSrcLayers || a.slab_shift >= 32u || a.data_row_bytes == 0u) return;
    const uint32_t slot = uint32_t(reinterpret_cast<device const uint16_t*>(a.dest_slot_ptr)[tg_id]);
    const uint32_t cidx = reinterpret_cast<device const uint32_t*>(a.dest_cidx_ptr)[tg_id];
    const uint32_t lpage = cidx >> 7;
    const uint32_t off   = cidx & 127u;
    const uint32_t eff_mb = p1_eff_max_batch(a.max_batch);
    if (slot >= eff_mb || lpage >= kMaxPagesPerSeq) return;
    device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
    const uint64_t pt_idx = (uint64_t(a.kv_src_idx) * eff_mb + slot) * kMaxPagesPerSeq + lpage;
    const int32_t phys = pt[pt_idx];
    if (phys < 0 || uint32_t(phys) >= a.n_pages_cap) return;
    const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
    const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
    const uint32_t lim_slabs = min(a.max_slabs, 16u);
    if (slab_id >= lim_slabs || a.slabs[slab_id] == 0ULL) return;

    device uint8_t* slab_base = reinterpret_cast<device uint8_t*>(a.slabs[slab_id]);
    device const uint32_t* src_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const uint8_t*>(a.data_in_ptr) + uint64_t(tg_id) * a.data_row_bytes);
    device uint32_t* dst_u32 = reinterpret_cast<device uint32_t*>(
        slab_base + v41_soa128_data_offset(in_slab, off, a.data_row_bytes));
    const uint32_t n_u32 = a.data_row_bytes >> 2;
    for (uint u = tid; u < n_u32; u += 64u) {
        dst_u32[u] = src_u32[u];
    }
    if (tid == 0u) {
        const uint16_t norm_bits = reinterpret_cast<device const uint16_t*>(a.norm_in_ptr)[tg_id];
        *reinterpret_cast<device uint16_t*>(
            slab_base + v41_soa128_norm_offset(in_slab, off, a.data_row_bytes)) = norm_bits;
    }
}

// Standalone 0-barrier, 0-TGMem, 0-spill 1-SG-per-vector orthonormal RHT-512 (forward or inverse) on BF16 rows.
// Grid: (ceil(num_vecs / 4), 1, 1), tpg = (128, 1, 1) (4 SGs = 4 vectors/TG).
kernel void v41_p1_rht512_bf16(
    constant V41TurboRht512Args& a [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint32_t vec_id = tg_id * 4u + sg;
    if (vec_id >= a.num_vecs) return;
    device const bfloat* src = reinterpret_cast<device const bfloat*>(a.in_ptr) + uint64_t(vec_id) * kHeadDim;
    device bfloat* dst = reinterpret_cast<device bfloat*>(a.out_ptr) + uint64_t(vec_id) * kHeadDim;

    float v0  = float(src[0u  * 32u + lane]); float v1  = float(src[1u  * 32u + lane]);
    float v2  = float(src[2u  * 32u + lane]); float v3  = float(src[3u  * 32u + lane]);
    float v4  = float(src[4u  * 32u + lane]); float v5  = float(src[5u  * 32u + lane]);
    float v6  = float(src[6u  * 32u + lane]); float v7  = float(src[7u  * 32u + lane]);
    float v8  = float(src[8u  * 32u + lane]); float v9  = float(src[9u  * 32u + lane]);
    float v10 = float(src[10u * 32u + lane]); float v11 = float(src[11u * 32u + lane]);
    float v12 = float(src[12u * 32u + lane]); float v13 = float(src[13u * 32u + lane]);
    float v14 = float(src[14u * 32u + lane]); float v15 = float(src[15u * 32u + lane]);

    if (a.inverse == 0u) {
        v41_turbo_rht512_fwd_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
    } else {
        v41_turbo_rht512_inv_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
    }

    dst[0u  * 32u + lane] = bfloat(v0);  dst[1u  * 32u + lane] = bfloat(v1);
    dst[2u  * 32u + lane] = bfloat(v2);  dst[3u  * 32u + lane] = bfloat(v3);
    dst[4u  * 32u + lane] = bfloat(v4);  dst[5u  * 32u + lane] = bfloat(v5);
    dst[6u  * 32u + lane] = bfloat(v6);  dst[7u  * 32u + lane] = bfloat(v7);
    dst[8u  * 32u + lane] = bfloat(v8);  dst[9u  * 32u + lane] = bfloat(v9);
    dst[10u * 32u + lane] = bfloat(v10); dst[11u * 32u + lane] = bfloat(v11);
    dst[12u * 32u + lane] = bfloat(v12); dst[13u * 32u + lane] = bfloat(v13);
    dst[14u * 32u + lane] = bfloat(v14); dst[15u * 32u + lane] = bfloat(v15);
}

// Opt-in --opt-in-idx-turbo2: RMSNorm(128) -> RoPE(64..127) -> 1-SG RHT-128 -> Beta(128) 2-bit Lloyd-Max (32 B + 2 B)
// Grid: (C, 1, 1), tpg = (128, 1, 1), 0 B AGX3 stack spill.
kernel void v41_p1_idx_k_norm_rope_pack_turbo2(
    constant V41TurboIdxPackArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.C) return;
    device const bfloat* kin = reinterpret_cast<device const bfloat*>(a.k_in_ptr) + uint64_t(tg_id) * kIdxHeadDim;

    threadgroup float tg_red[4];
    threadgroup float tg_v[kIdxHeadDim];

    if ((a.flags & 1u) != 0u) {
        const float v0 = float(kin[tid]);
        tg_v[tid] = v0;
        const float sq = simd_sum(v0 * v0);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_red[0] = sqrt(tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        device const bfloat* knw = reinterpret_cast<device const bfloat*>(a.k_nw_ptr);
        device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
        device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
        device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);

        const float v0 = float(kin[tid]);
        const float sq = simd_sum(v0 * v0);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            const float tot = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];
            tg_red[0] = rsqrt(tot / float(kIdxHeadDim) + a.norm_eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_v[tid] = float(bfloat(v0 * tg_red[0] * float(knw[tid])));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            const int32_t pos = max(0, pos_arr[tg_id]);
            float c_v = 1.0f, s_v = 0.0f;
            if (a.sin_ptr == 0ULL) {
                device const V41InlineRopeParams* rp =
                    reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
                v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, false, c_v, s_v);
            } else {
                c_v = cos_t[uint64_t(pos) * 32u + tid];
                s_v = sin_t[uint64_t(pos) * 32u + tid];
            }
            const float r0 = tg_v[64u + 2u * tid];
            const float r1 = tg_v[64u + 2u * tid + 1u];
            float y0 = 0.0f, y1 = 0.0f;
            v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
            tg_v[64u + 2u * tid]      = y0;
            tg_v[64u + 2u * tid + 1u] = y1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float vr = tg_v[tid];
        const float sq2 = simd_sum(vr * vr);
        if (lane == 0u) tg_red[sg] = sq2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) tg_red[0] = sqrt(tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        const float raw_norm_f = tg_red[0];
        const float norm_f = isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f;
        const float inv_n = (norm_f > 0.0f) ? (1.0f / norm_f) : 0.0f;
        if (lane == 0u) {
            reinterpret_cast<device half*>(a.out_norm_ptr)[tg_id] = half(norm_f);
        }
        float v0 = tg_v[0u * 32u + lane] * inv_n;
        float v1 = tg_v[1u * 32u + lane] * inv_n;
        float v2 = tg_v[2u * 32u + lane] * inv_n;
        float v3 = tg_v[3u * 32u + lane] * inv_n;
        v0 *= v41_turbo_rht_sign128(0u * 32u + lane);
        v1 *= v41_turbo_rht_sign128(1u * 32u + lane);
        v2 *= v41_turbo_rht_sign128(2u * 32u + lane);
        v3 *= v41_turbo_rht_sign128(3u * 32u + lane);
        v41_turbo_fwht128_unnorm_sg(v0, v1, v2, v3, lane);

        device uint32_t* dst = reinterpret_cast<device uint32_t*>(
            reinterpret_cast<device uint8_t*>(a.out_data_ptr) + uint64_t(tg_id) * kIdxTurbo2DataRowBytes);
        v41_turbo_pack2_32_sg(v41_turbo_quant2_128(v0), lane, dst + 0u * 2u);
        v41_turbo_pack2_32_sg(v41_turbo_quant2_128(v1), lane, dst + 1u * 2u);
        v41_turbo_pack2_32_sg(v41_turbo_quant2_128(v2), lane, dst + 2u * 2u);
        v41_turbo_pack2_32_sg(v41_turbo_quant2_128(v3), lane, dst + 3u * 2u);
    }
}

// Opt-in TB-2 B2 prefill epilogue: exact block-7 H_8 x H_64 conj-RoPE(448..511) in rotated space
// + group-32 E4M3FN act_quant. Grid: (num_tokens, 64, 1), tpg = (32, 1, 1), 0 B TGMem, 0 B spill!
kernel void v41_p1_turbo_b2_rope_aq(
    constant V41TurboB2RopeAqArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint qi = tgid.x;
    const uint h  = tgid.y;
    if (qi >= a.num_tokens || h >= kNumHeads) return;
    if (a.layout_hl != 0u && a.out_ptr == 0ULL) return;

    device const bfloat* src_row = reinterpret_cast<device const bfloat*>(a.in_out_ptr)
        + ((a.layout_hl != 0u) ? (uint64_t(h) * a.num_tokens + qi) : (uint64_t(qi) * kNumHeads + h)) * kHeadDim;
    device bfloat* dst_row = reinterpret_cast<device bfloat*>(a.out_ptr != 0ULL ? a.out_ptr : a.in_out_ptr)
        + (uint64_t(qi) * kNumHeads + h) * kHeadDim;
    const int32_t pos_i = (a.pos_ptr != 0ULL) ? reinterpret_cast<device const int32_t*>(a.pos_ptr)[qi] : int32_t(qi);
    const uint32_t pos = uint32_t(max(0, pos_i));
    device const V41InlineRopeParams* rp = reinterpret_cast<device const V41InlineRopeParams*>(a.rope_cos_ptr);
    device const float* inv_f = (a.use_10k_rope != 0u) ? rp->inv_freq_10k : rp->inv_freq_comp;
    float cs_lo = 1.0f, cs_hi = 1.0f;
    const float sn_lo = -sincos(float(pos) * inv_f[lane >> 1], cs_lo);
    const float sn_hi = -sincos(float(pos) * inv_f[16u + (lane >> 1)], cs_hi);

    float v0  = float(src_row[0u  * 32u + lane]); float v1  = float(src_row[1u  * 32u + lane]);
    float v2  = float(src_row[2u  * 32u + lane]); float v3  = float(src_row[3u  * 32u + lane]);
    float v4  = float(src_row[4u  * 32u + lane]); float v5  = float(src_row[5u  * 32u + lane]);
    float v6  = float(src_row[6u  * 32u + lane]); float v7  = float(src_row[7u  * 32u + lane]);
    float v8  = float(src_row[8u  * 32u + lane]); float v9  = float(src_row[9u  * 32u + lane]);
    float v10 = float(src_row[10u * 32u + lane]); float v11 = float(src_row[11u * 32u + lane]);
    float v12 = float(src_row[12u * 32u + lane]); float v13 = float(src_row[13u * 32u + lane]);
    float v14 = float(src_row[14u * 32u + lane]); float v15 = float(src_row[15u * 32u + lane]);

    v41_turbo_b2_rope_correct_sg(v0, v1, v2, v3, v4, v5, v6, v7,
                                 v8, v9, v10, v11, v12, v13, v14, v15,
                                 cs_lo, sn_lo, cs_hi, sn_hi, lane);

    #define V41_TB2_EMIT_AQ(R, VAL) \
    { \
        const float vf = float(bfloat(VAL)); \
        const float am = clamp(simd_max(fabs(vf)), 1e-4f, 3.38953139e38f); \
        const float sq = v41_act_scale_f32(am); \
        dst_row[(R) * 32u + lane] = bfloat(v41_round_e4m3_act_quant(vf, sq)); \
    }
    V41_TB2_EMIT_AQ(0u,  v0);  V41_TB2_EMIT_AQ(1u,  v1);
    V41_TB2_EMIT_AQ(2u,  v2);  V41_TB2_EMIT_AQ(3u,  v3);
    V41_TB2_EMIT_AQ(4u,  v4);  V41_TB2_EMIT_AQ(5u,  v5);
    V41_TB2_EMIT_AQ(6u,  v6);  V41_TB2_EMIT_AQ(7u,  v7);
    V41_TB2_EMIT_AQ(8u,  v8);  V41_TB2_EMIT_AQ(9u,  v9);
    V41_TB2_EMIT_AQ(10u, v10); V41_TB2_EMIT_AQ(11u, v11);
    V41_TB2_EMIT_AQ(12u, v12); V41_TB2_EMIT_AQ(13u, v13);
    V41_TB2_EMIT_AQ(14u, v14); V41_TB2_EMIT_AQ(15u, v15);
    #undef V41_TB2_EMIT_AQ
}

// Stage candidate TurboQuant rows [data_row_bytes | 2 B FP16 norm] into existing VerifyStageBuffer
// slots (288 B for KV, 68 B for Idx) -- ZERO extra VRAM! Grid: (count, 1, 1), tpg = (64, 1, 1).
kernel void v41_p1_stage_turbo_verify_rows(
    constant V41TurboStageVerifyArgs& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.count || a.data_in_ptr == 0ULL || a.norm_in_ptr == 0ULL || a.dst_stage_ptr == 0ULL) return;
    const uint32_t dst_row = (a.dst_row_map_ptr != 0ULL)
        ? reinterpret_cast<device const uint32_t*>(a.dst_row_map_ptr)[tg_id]
        : tg_id;
    if (dst_row >= a.dst_row_cap || a.data_row_bytes + 2u > a.dst_stride_bytes) return;

    device const uint32_t* src_u32 = reinterpret_cast<device const uint32_t*>(
        reinterpret_cast<device const uint8_t*>(a.data_in_ptr) + uint64_t(tg_id) * a.data_row_bytes);
    device uint8_t* dst_row_p = reinterpret_cast<device uint8_t*>(a.dst_stage_ptr)
        + a.dst_base_offset_bytes + uint64_t(dst_row) * a.dst_stride_bytes;
    device uint32_t* dst_u32 = reinterpret_cast<device uint32_t*>(dst_row_p);
    const uint32_t n_u32 = a.data_row_bytes >> 2;
    for (uint u = tid; u < n_u32; u += 64u) {
        dst_u32[u] = src_u32[u];
    }
    if (tid == 0u) {
        const uint16_t norm_bits = reinterpret_cast<device const uint16_t*>(a.norm_in_ptr)[tg_id];
        *reinterpret_cast<device uint16_t*>(dst_row_p + a.data_row_bytes) = norm_bits;
    }
}

// Build compact top-K indices & row_ids list for TB-2 prefill at ctx > 256K (1M wave-262K safe!)
// Feeds p6_unpack_turbo_soa128_bf16 directly with ZERO 288 B AoS reads!
// Grid: (ceil(seq_len * 512 / 256), 1, 1), tpg = (256, 1, 1).
kernel void v41_p1_build_compact_topk_ids(
    constant V41TurboCompactTopkArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint32_t total = a.seq_len * kIdxTopK;
    if (gid >= total) return;
    const uint32_t qi = gid / kIdxTopK;
    const uint64_t topk_pos = uint64_t(a.seq_offset + qi) * kIdxTopK + (gid - qi * kIdxTopK);
    const uint32_t raw_idx = reinterpret_cast<device const uint32_t*>(a.topk_in_ptr)[topk_pos];
    const uint32_t vis_lim = (a.ratio > 0u) ? min((a.start_pos + qi + 1u) / a.ratio, a.num_pooled) : 0u;
    device uint32_t* out_topk = reinterpret_cast<device uint32_t*>(a.out_topk_ptr);
    device int32_t* out_ids   = reinterpret_cast<device int32_t*>(a.out_row_ids_ptr);
    if (raw_idx < vis_lim) {
        out_topk[topk_pos] = gid;
        out_ids[gid] = int32_t(raw_idx);
    } else {
        out_topk[topk_pos] = 0xFFFFFFFFu;
        out_ids[gid] = -1;
    }
}

// ============================================================================
// NP-1: GPU-Side Decode slot_pos Increment & Per-Slot Delta Rollback Kernels
//   Fixes RT2-w02 Race #1 (exec.mm:3305 pre-CB CPU slot_pos overwrite) AND
//   implements 1-step-late per-slot delta rollback snapshot/restore on GPU!
//   Zero bfloat += (mlx#4603 clean), zero threadgroup/stack spill.
// ============================================================================

struct V41AdvanceDecodeSlotPosArgs {
    uint64_t slot_pos_ptr;     // int32_t[256] StatePool slot_pos
    uint64_t active_slots_ptr; // uint16_t[B]
    uint64_t target_pos_ptr;   // optional int32_t[B] (if mode==1: write exact pos; mode==0: slot_pos[sl] += 1)
    uint32_t B;
    uint32_t mode;             // 0 = increment by 1 on GPU; 1 = set exact target_pos[b] (rollback restore)
};

kernel void v41_p1_advance_decode_slot_pos(
    constant V41AdvanceDecodeSlotPosArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= a.B || a.slot_pos_ptr == 0ULL || a.active_slots_ptr == 0ULL) return;
    const device uint16_t* slots = reinterpret_cast<const device uint16_t*>(a.active_slots_ptr);
    const uint32_t sl = uint32_t(slots[tid]);
    if (sl >= kMaxBatch) return;
    device int32_t* slot_pos = reinterpret_cast<device int32_t*>(a.slot_pos_ptr);
    if (a.mode == 0u) {
        slot_pos[sl] = slot_pos[sl] + 1;
    } else if (a.target_pos_ptr != 0ULL) {
        const device int32_t* tpos = reinterpret_cast<const device int32_t*>(a.target_pos_ptr);
        slot_pos[sl] = tpos[tid];
    }
}

// Per-slot delta rollback descriptor (covers all mutable in-place state for 1-step-late discard):
//   - scalar header: slot_pos(4B), slot_flags(4B), philox_seed(8B), dspark_ctx_pos(4B), acc_count(4B),
//     engram_hist[2][3] (48B, reserving +24B for NP-7 per-layer L1/L14 engram_hist[2] -> +768B @ B=32!)
//   - partial_kv_fp32 (12,288 B) + partial_gate_fp32 (12,288 B) = 24,576 B/slot
//   - win_ring delta: [num_layers <= 40][R_max][528 B] (40 * R_max * 528 B)
//   - dspark_ctx_ring delta: [3][R_max][1024 B] (3 * R_max * 1024 B)
//   - DSpark transients (4,260 B/slot): conf_logits(32B), conf_probs(32B), draft_toks(32B),
//     draft_lse(32B), draft_logp(32B), seed_tok(4B), mk_embed_hist(4096B)
struct V41DeltaRollbackSlotMeta {
    int32_t  saved_slot_pos;
    uint32_t saved_slot_flags;
    uint64_t saved_philox_seed;
    int32_t  saved_dspark_ctx_pos;
    uint32_t saved_acc_count;
    int32_t  saved_seed_tok;
    uint32_t valid;
    int64_t  saved_engram_hist[6]; // [2][3] (primary [0..2] + NP-7 L14 reserve [3..5])
};

struct V41DeltaRollbackArgs {
    uint64_t delta_buf_ptr;            // contiguous [B_cap][slot_stride_bytes]
    uint64_t active_slots_ptr;         // uint16_t[B]
    uint64_t slot_pos_ptr;             // int32_t[256]
    uint64_t slot_flags_ptr;           // uint32_t[256]
    uint64_t engram_hist_ptr;          // int64_t[256][3]
    uint64_t partial_kv_ptr;           // float[256][3][2][512]
    uint64_t partial_gate_ptr;         // float[256][3][2][512]
    uint64_t win_ring_ptr;             // uint8_t[40][256][128][528]
    uint64_t philox_seeds_ptr;         // optional uint64_t[256]
    uint64_t dspark_ctx_pos_ptr;       // optional int32_t[256]
    uint64_t dspark_ctx_ring_ptr;      // optional uint16_t[3][max_slots][128][512]
    uint64_t state_pool_ptr;           // optional BatchedV41StatePool* (for kv/idx tail row snapshot)
    uint64_t dspark_conf_logits_ptr;   // optional float[B_cap][8] (active cycle slot)
    uint64_t dspark_conf_probs_ptr;    // optional float[B_cap][8]
    uint64_t dspark_draft_toks_ptr;    // optional int32_t[B_cap][8]
    uint64_t dspark_draft_lse_ptr;     // optional float[B_cap][8]
    uint64_t dspark_draft_logp_ptr;    // optional float[B_cap][8]
    uint64_t dspark_seed_toks_ptr;     // optional int32_t[B_cap]
    uint64_t dspark_acc_counts_ptr;    // optional uint32_t[B_cap]
    uint64_t dspark_mk_embed_hist_ptr; // optional uint16_t[B_cap][8][256] (4,096 B/slot)
    uint32_t B;
    uint32_t R_max;                    // 1..16
    uint32_t num_layers;               // <= 40
    uint32_t slot_stride_bytes;        // 128B-aligned per-slot stride inside delta_buf_ptr
    uint32_t dspark_max_slots;         // 32 or 256
    uint32_t restore_slot_mask;        // bit b == 1 => restore slot b (for restore kernel)
    uint32_t trans_b_cap;              // capacity rows in dspark_* transient buffers (e.g. verify_max_b)
    uint32_t _pad0;
};

// Offsets within each slot's delta buffer (128B-aligned):
//   0      : V41DeltaRollbackSlotMeta (128 B)
//   128    : partial_kv_fp32 (12,288 B)
//   12416  : partial_gate_fp32 (12,288 B)
//   24704  : win_ring delta [num_layers * R_max * 528 B]
//   ctx_off   = 24704 + align128(num_layers * R_max * 528) : dspark_ctx_ring [3 * R_max * 1024 B]
//   trans_off = ctx_off + align128(3 * R_max * 1024)       : DSpark transients (4,352 B reserved)
//     +0    : conf_logits (32 B)
//     +32   : conf_probs  (32 B)
//     +64   : draft_toks  (32 B)
//     +96   : draft_lse   (32 B)
//     +128  : draft_logp  (32 B)
//     +160  : seed_tok    (4 B)
//     +164  : acc_count   (4 B)
//     +256  : mk_embed_hist (4,096 B) -> ends at +4,352 B
//   tail_off  = trans_off + 4352 : kv/idx tail rows (max 43 rows x (288 + 68) = 15,308 B; 15,360 B reserved)
inline device uchar* v41_idx_slab_ptr_rb(device const BatchedV41StatePool* sp, uint32_t si) {
    return reinterpret_cast<device uchar*>(
        (si < 4u) ? sp->idx_page_slab_ptrs[si] : sp->idx_page_slab_ptrs_hi[si - 4u]);
}

kernel void v41_p1_delta_rollback_snapshot(
    constant V41DeltaRollbackArgs& a [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint32_t b = tg_id;
    if (b >= a.B || a.delta_buf_ptr == 0ULL || a.active_slots_ptr == 0ULL) return;
    const uint32_t sl = uint32_t(reinterpret_cast<const device uint16_t*>(a.active_slots_ptr)[b]);
    if (sl >= kMaxBatch) return;

    device uchar* slot_base = reinterpret_cast<device uchar*>(a.delta_buf_ptr) + ulong(b) * ulong(a.slot_stride_bytes);
    device V41DeltaRollbackSlotMeta* meta = reinterpret_cast<device V41DeltaRollbackSlotMeta*>(slot_base);

    const int32_t cur_pos = (a.slot_pos_ptr != 0ULL)
        ? reinterpret_cast<const device int32_t*>(a.slot_pos_ptr)[sl]
        : -1;
    const int32_t cur_ctx_pos = (a.dspark_ctx_pos_ptr != 0ULL && sl < a.dspark_max_slots)
        ? reinterpret_cast<const device int32_t*>(a.dspark_ctx_pos_ptr)[sl]
        : 0;

    if (tid == 0u) {
        meta->saved_slot_pos = cur_pos;
        meta->saved_slot_flags = (a.slot_flags_ptr != 0ULL)
            ? reinterpret_cast<const device uint32_t*>(a.slot_flags_ptr)[sl]
            : 0u;
        meta->saved_philox_seed = (a.philox_seeds_ptr != 0ULL)
            ? reinterpret_cast<const device uint64_t*>(a.philox_seeds_ptr)[sl]
            : 0ULL;
        meta->saved_dspark_ctx_pos = cur_ctx_pos;
        meta->saved_acc_count = (a.dspark_acc_counts_ptr != 0ULL && b < a.trans_b_cap)
            ? reinterpret_cast<const device uint32_t*>(a.dspark_acc_counts_ptr)[b]
            : 0u;
        meta->saved_seed_tok = (a.dspark_seed_toks_ptr != 0ULL && b < a.trans_b_cap)
            ? reinterpret_cast<const device int32_t*>(a.dspark_seed_toks_ptr)[b]
            : 0;
        meta->valid = 1u;
        if (a.engram_hist_ptr != 0ULL) {
            const device int64_t* eh = reinterpret_cast<const device int64_t*>(a.engram_hist_ptr)
                                     + ulong(sl) * ulong(kEngramHistoryDepth);
            meta->saved_engram_hist[0] = eh[0];
            meta->saved_engram_hist[1] = eh[1];
            meta->saved_engram_hist[2] = eh[2];
        } else {
            meta->saved_engram_hist[0] = -1LL;
            meta->saved_engram_hist[1] = -1LL;
            meta->saved_engram_hist[2] = -1LL;
        }
        meta->saved_engram_hist[3] = -1LL;
        meta->saved_engram_hist[4] = -1LL;
        meta->saved_engram_hist[5] = -1LL;
    }

    // 1. Copy partial_kv_fp32 & partial_gate_fp32 (3 * 1 * 512 = 1536 floats each; UP6-P8 canonical layout)
    constexpr uint32_t kPartFloats = kNumRatio2SrcLayers * kHeadDim;
    if (a.partial_kv_ptr != 0ULL && a.partial_gate_ptr != 0ULL) {
        const device float* src_kv = reinterpret_cast<const device float*>(a.partial_kv_ptr) + ulong(sl) * ulong(kPartFloats);
        const device float* src_gt = reinterpret_cast<const device float*>(a.partial_gate_ptr) + ulong(sl) * ulong(kPartFloats);
        device float* dst_kv = reinterpret_cast<device float*>(slot_base + 128u);
        device float* dst_gt = reinterpret_cast<device float*>(slot_base + 128u + kPartFloats * 4u);
        for (uint32_t i = tid; i < kPartFloats; i += 256u) {
            dst_kv[i] = src_kv[i];
            dst_gt[i] = src_gt[i];
        }
    }

    const uint32_t ms_rb = (a.state_pool_ptr != 0ULL)
        ? ((reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr)->max_batch > 0u &&
            reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr)->max_batch <= kMaxBatch)
           ? reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr)->max_batch
           : kMaxBatch)
        : kMaxBatch;

    // 2. Copy win_ring delta rows [(cur_pos + 1 + r) & 127] across num_layers * R_max
    const uint32_t n_layers = min(a.num_layers, kNumLayers);
    const uint32_t r_max = min(a.R_max, 16u);
    const uint32_t win_off = 128u + 2u * kPartFloats * 4u; // 24,704 B
    if (a.win_ring_ptr != 0ULL && n_layers > 0u && r_max > 0u) {
        constexpr uint32_t kWinRowU32 = kWinRowBytes / 4u; // 132 u32
        const uint32_t total_rows = n_layers * r_max;
        const device uint32_t* wr_u32 = reinterpret_cast<const device uint32_t*>(a.win_ring_ptr);
        device uint32_t* dst_wr = reinterpret_cast<device uint32_t*>(slot_base + win_off);
        for (uint32_t row = 0u; row < total_rows; ++row) {
            const uint32_t l = row / r_max;
            const uint32_t r = row - l * r_max;
            const uint32_t ring_slot = uint32_t(cur_pos + 1 + int32_t(r)) & (kWinSize - 1u);
            const ulong src_row_u32 = (((ulong(l) * ulong(ms_rb) + ulong(sl)) * ulong(kWinSize)) + ulong(ring_slot)) * ulong(kWinRowU32);
            const ulong dst_row_u32 = ulong(row) * ulong(kWinRowU32);
            for (uint32_t c = tid; c < kWinRowU32; c += 256u) {
                dst_wr[dst_row_u32 + c] = wr_u32[src_row_u32 + c];
            }
        }
    }

    // 3. Copy dspark_ctx_ring delta rows [(cur_ctx_pos + r) & 127] across 3 MTP layers * R_max
    const uint32_t win_bytes_aligned = ((n_layers * r_max * kWinRowBytes + 127u) & ~127u);
    const uint32_t ctx_off = win_off + win_bytes_aligned;
    const uint32_t ctx_bytes_aligned = ((3u * r_max * kHeadDim * 2u + 127u) & ~127u);
    if (a.dspark_ctx_ring_ptr != 0ULL && sl < a.dspark_max_slots && r_max > 0u) {
        constexpr uint32_t kCtxRowU32 = (kHeadDim * 2u) / 4u; // 256 u32 (1024 B)
        const device uint32_t* cr_u32 = reinterpret_cast<const device uint32_t*>(a.dspark_ctx_ring_ptr);
        device uint32_t* dst_cr = reinterpret_cast<device uint32_t*>(slot_base + ctx_off);
        for (uint32_t m = 0u; m < 3u; ++m) {
            for (uint32_t r = 0u; r < r_max; ++r) {
                const uint32_t ring_slot = uint32_t(max(cur_ctx_pos, 0) + int32_t(r)) & (kWinSize - 1u);
                const ulong src_row_u32 = (((ulong(m) * ulong(a.dspark_max_slots) + ulong(sl)) * ulong(kWinSize)) + ulong(ring_slot)) * ulong(kCtxRowU32);
                const ulong dst_row_u32 = ulong(m * r_max + r) * ulong(kCtxRowU32);
                for (uint32_t c = tid; c < kCtxRowU32; c += 256u) {
                    dst_cr[dst_row_u32 + c] = cr_u32[src_row_u32 + c];
                }
            }
        }
    }

    // 4. Copy DSpark transient state (4,260 B active / 4,352 B aligned)
    const uint32_t trans_off = ctx_off + ctx_bytes_aligned;
    if (b < a.trans_b_cap && trans_off + 4352u <= a.slot_stride_bytes) {
        device uchar* tb = slot_base + trans_off;
        if (tid < 8u) {
            if (a.dspark_conf_logits_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(tb + 0u)[tid] =
                    reinterpret_cast<const device uint32_t*>(a.dspark_conf_logits_ptr)[ulong(b) * 8u + tid];
            }
            if (a.dspark_conf_probs_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(tb + 32u)[tid] =
                    reinterpret_cast<const device uint32_t*>(a.dspark_conf_probs_ptr)[ulong(b) * 8u + tid];
            }
            if (a.dspark_draft_toks_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(tb + 64u)[tid] =
                    reinterpret_cast<const device uint32_t*>(a.dspark_draft_toks_ptr)[ulong(b) * 8u + tid];
            }
            if (a.dspark_draft_lse_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(tb + 96u)[tid] =
                    reinterpret_cast<const device uint32_t*>(a.dspark_draft_lse_ptr)[ulong(b) * 8u + tid];
            }
            if (a.dspark_draft_logp_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(tb + 128u)[tid] =
                    reinterpret_cast<const device uint32_t*>(a.dspark_draft_logp_ptr)[ulong(b) * 8u + tid];
            }
        }
        if (tid == 0u) {
            reinterpret_cast<device int32_t*>(tb + 160u)[0] =
                (a.dspark_seed_toks_ptr != 0ULL) ? reinterpret_cast<const device int32_t*>(a.dspark_seed_toks_ptr)[b] : 0;
            reinterpret_cast<device uint32_t*>(tb + 164u)[0] =
                (a.dspark_acc_counts_ptr != 0ULL) ? reinterpret_cast<const device uint32_t*>(a.dspark_acc_counts_ptr)[b] : 0u;
        }
        if (a.dspark_mk_embed_hist_ptr != 0ULL) {
            constexpr uint32_t kMkHistU32 = 1024u; // 8 * 256 * 2 / 4 = 4,096 B
            const device uint32_t* src_mk = reinterpret_cast<const device uint32_t*>(a.dspark_mk_embed_hist_ptr)
                                          + ulong(b) * ulong(kMkHistU32);
            device uint32_t* dst_mk = reinterpret_cast<device uint32_t*>(tb + 256u);
            for (uint32_t i = tid; i < kMkHistU32; i += 256u) {
                dst_mk[i] = src_mk[i];
            }
        }
    }

    // 5. Copy KV/Idx compressed tail rows covering [cur_pos + 1 .. cur_pos + R_max] across all 4 kv_src layers
    const uint32_t tail_off = trans_off + 4352u;
    if (a.state_pool_ptr != 0ULL && r_max > 0u && tail_off + 15360u <= a.slot_stride_bytes) {
        device const BatchedV41StatePool* sp = reinterpret_cast<device const BatchedV41StatePool*>(a.state_pool_ptr);
        if (sp->page_table_ptr != 0ULL && sp->kv_slab_shift > 0u && sp->idx_slab_shift > 0u) {
            device const int32_t* pt_all = reinterpret_cast<device const int32_t*>(sp->page_table_ptr);
            device uint32_t* dst_kv_u32 = reinterpret_cast<device uint32_t*>(slot_base + tail_off);
            const uint32_t r2_slots = (r_max + 2u) / 2u; // <= 9 for R_max=16
            const uint32_t max_rows = 3u * r2_slots + r_max; // <= 43
            device uint32_t* dst_idx_u32 = dst_kv_u32 + ulong(max_rows) * (kCompRowBytes / 4u);
            const uint32_t tok_lo = uint32_t(max(cur_pos + 1, 0));
            uint32_t out_row = 0u;
            for (uint32_t ks = 0u; ks < kNumKvSrcLayers; ++ks) {
                const uint32_t ratio = (ks < kNumRatio2SrcLayers) ? 2u : 1u;
                const uint32_t c_lo = (ratio == 2u) ? (tok_lo >> 1) : tok_lo;
                const uint32_t c_cnt = (ratio == 2u) ? r2_slots : r_max;
                device const int32_t* pt_slot = pt_all + (ulong(ks) * ulong(ms_rb) + ulong(sl)) * ulong(kMaxPagesPerSeq);
                for (uint32_t ri = 0u; ri < c_cnt; ++ri) {
                    const uint32_t c_row = c_lo + ri;
                    const uint32_t lp = c_row >> 7;
                    const uint32_t r_in_pg = c_row & (kPageRows - 1u);
                    const int32_t phys = (lp < kMaxPagesPerSeq) ? pt_slot[lp] : -1;
                    if (phys >= 0) {
                        const uint32_t p_u = uint32_t(phys);
                        const uint32_t kv_sh = sp->kv_slab_shift & 31u;
                        const uint32_t kv_si = (sp->kv_slab_shift > 0u && sp->kv_slab_shift < 32u) ? (p_u >> kv_sh) : 16u;
                        const uint32_t kv_off_pg = p_u & sp->kv_slab_mask;
                        const uint64_t kv_slab = (kv_si < 16u) ? sp->kv_page_slab_ptrs[kv_si] : 0ULL;
                        if (kv_slab != 0ULL) {
                            device const uint32_t* sk = reinterpret_cast<device const uint32_t*>(
                                kv_slab + (ulong(kv_off_pg) * ulong(kPageRows) + ulong(r_in_pg)) * ulong(kCompRowBytes));
                            device uint32_t* dk = dst_kv_u32 + ulong(out_row) * (kCompRowBytes / 4u);
                            for (uint32_t c = tid; c < (kCompRowBytes / 4u); c += 256u) dk[c] = sk[c];
                        }
                        const uint32_t ix_sh = sp->idx_slab_shift & 31u;
                        const uint32_t ix_si = (sp->idx_slab_shift > 0u && sp->idx_slab_shift < 32u) ? (p_u >> ix_sh) : 8u;
                        const uint32_t ix_off_pg = p_u & sp->idx_slab_mask;
                        device uchar* ix_slab = (ix_si < 8u) ? v41_idx_slab_ptr_rb(sp, ix_si) : nullptr;
                        if (ix_slab != nullptr) {
                            device const uint32_t* sx = reinterpret_cast<device const uint32_t*>(
                                ix_slab + (ulong(ix_off_pg) * ulong(kPageRows) + ulong(r_in_pg)) * ulong(kIdxRowBytes));
                            device uint32_t* dx = dst_idx_u32 + ulong(out_row) * (kIdxRowBytes / 4u);
                            for (uint32_t c = tid; c < (kIdxRowBytes / 4u); c += 256u) dx[c] = sx[c];
                        }
                    }
                    ++out_row;
                }
            }
        }
    }
}

kernel void v41_p1_delta_rollback_restore(
    constant V41DeltaRollbackArgs& a [[buffer(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint32_t b = tg_id;
    if (b >= a.B || a.delta_buf_ptr == 0ULL || a.active_slots_ptr == 0ULL) return;
    const uint32_t b_shift = b & 31u;
    if (b < 32u && ((a.restore_slot_mask >> b_shift) & 1u) == 0u) return;

    const uint32_t sl = uint32_t(reinterpret_cast<const device uint16_t*>(a.active_slots_ptr)[b]);
    if (sl >= kMaxBatch) return;

    const device uchar* slot_base = reinterpret_cast<const device uchar*>(a.delta_buf_ptr) + ulong(b) * ulong(a.slot_stride_bytes);
    const device V41DeltaRollbackSlotMeta* meta = reinterpret_cast<const device V41DeltaRollbackSlotMeta*>(slot_base);
    if (meta->valid == 0u) return;

    const int32_t saved_pos = meta->saved_slot_pos;
    const int32_t saved_ctx_pos = meta->saved_dspark_ctx_pos;

    if (tid == 0u) {
        if (a.slot_pos_ptr != 0ULL) {
            reinterpret_cast<device int32_t*>(a.slot_pos_ptr)[sl] = saved_pos;
        }
        if (a.slot_flags_ptr != 0ULL) {
            reinterpret_cast<device uint32_t*>(a.slot_flags_ptr)[sl] = meta->saved_slot_flags;
        }
        if (a.philox_seeds_ptr != 0ULL) {
            reinterpret_cast<device uint64_t*>(a.philox_seeds_ptr)[sl] = meta->saved_philox_seed;
        }
        if (a.dspark_ctx_pos_ptr != 0ULL && sl < a.dspark_max_slots) {
            reinterpret_cast<device int32_t*>(a.dspark_ctx_pos_ptr)[sl] = saved_ctx_pos;
        }
        if (a.engram_hist_ptr != 0ULL) {
            device int64_t* eh = reinterpret_cast<device int64_t*>(a.engram_hist_ptr)
                               + ulong(sl) * ulong(kEngramHistoryDepth);
            eh[0] = meta->saved_engram_hist[0];
            eh[1] = meta->saved_engram_hist[1];
            eh[2] = meta->saved_engram_hist[2];
        }
    }

    constexpr uint32_t kPartFloats = kNumRatio2SrcLayers * kHeadDim;
    if (a.partial_kv_ptr != 0ULL && a.partial_gate_ptr != 0ULL) {
        const device float* src_kv = reinterpret_cast<const device float*>(slot_base + 128u);
        const device float* src_gt = reinterpret_cast<const device float*>(slot_base + 128u + kPartFloats * 4u);
        device float* dst_kv = reinterpret_cast<device float*>(a.partial_kv_ptr) + ulong(sl) * ulong(kPartFloats);
        device float* dst_gt = reinterpret_cast<device float*>(a.partial_gate_ptr) + ulong(sl) * ulong(kPartFloats);
        for (uint32_t i = tid; i < kPartFloats; i += 256u) {
            dst_kv[i] = src_kv[i];
            dst_gt[i] = src_gt[i];
        }
    }

    const uint32_t ms_rb = (a.state_pool_ptr != 0ULL)
        ? ((reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr)->max_batch > 0u &&
            reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr)->max_batch <= kMaxBatch)
           ? reinterpret_cast<const device BatchedV41StatePool*>(a.state_pool_ptr)->max_batch
           : kMaxBatch)
        : kMaxBatch;

    const uint32_t n_layers = min(a.num_layers, kNumLayers);
    const uint32_t r_max = min(a.R_max, 16u);
    const uint32_t win_off = 128u + 2u * kPartFloats * 4u;
    if (a.win_ring_ptr != 0ULL && n_layers > 0u && r_max > 0u) {
        constexpr uint32_t kWinRowU32 = kWinRowBytes / 4u;
        const uint32_t total_rows = n_layers * r_max;
        const device uint32_t* src_wr = reinterpret_cast<const device uint32_t*>(slot_base + win_off);
        device uint32_t* dst_wr = reinterpret_cast<device uint32_t*>(a.win_ring_ptr);
        for (uint32_t row = 0u; row < total_rows; ++row) {
            const uint32_t l = row / r_max;
            const uint32_t r = row - l * r_max;
            const uint32_t ring_slot = uint32_t(saved_pos + 1 + int32_t(r)) & (kWinSize - 1u);
            const ulong dst_row_u32 = (((ulong(l) * ulong(ms_rb) + ulong(sl)) * ulong(kWinSize)) + ulong(ring_slot)) * ulong(kWinRowU32);
            const ulong src_row_u32 = ulong(row) * ulong(kWinRowU32);
            for (uint32_t c = tid; c < kWinRowU32; c += 256u) {
                dst_wr[dst_row_u32 + c] = src_wr[src_row_u32 + c];
            }
        }
    }

    const uint32_t win_bytes_aligned = ((n_layers * r_max * kWinRowBytes + 127u) & ~127u);
    const uint32_t ctx_off = win_off + win_bytes_aligned;
    const uint32_t ctx_bytes_aligned = ((3u * r_max * kHeadDim * 2u + 127u) & ~127u);
    if (a.dspark_ctx_ring_ptr != 0ULL && sl < a.dspark_max_slots && r_max > 0u) {
        constexpr uint32_t kCtxRowU32 = (kHeadDim * 2u) / 4u;
        const device uint32_t* src_cr = reinterpret_cast<const device uint32_t*>(slot_base + ctx_off);
        device uint32_t* dst_cr = reinterpret_cast<device uint32_t*>(a.dspark_ctx_ring_ptr);
        for (uint32_t m = 0u; m < 3u; ++m) {
            for (uint32_t r = 0u; r < r_max; ++r) {
                const uint32_t ring_slot = uint32_t(max(saved_ctx_pos, 0) + int32_t(r)) & (kWinSize - 1u);
                const ulong dst_row_u32 = (((ulong(m) * ulong(a.dspark_max_slots) + ulong(sl)) * ulong(kWinSize)) + ulong(ring_slot)) * ulong(kCtxRowU32);
                const ulong src_row_u32 = ulong(m * r_max + r) * ulong(kCtxRowU32);
                for (uint32_t c = tid; c < kCtxRowU32; c += 256u) {
                    dst_cr[dst_row_u32 + c] = src_cr[src_row_u32 + c];
                }
            }
        }
    }

    // 4. Restore DSpark transient state (4,260 B active / 4,352 B aligned)
    const uint32_t trans_off = ctx_off + ctx_bytes_aligned;
    if (b < a.trans_b_cap && trans_off + 4352u <= a.slot_stride_bytes) {
        const device uchar* tb = slot_base + trans_off;
        if (tid < 8u) {
            if (a.dspark_conf_logits_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(a.dspark_conf_logits_ptr)[ulong(b) * 8u + tid] =
                    reinterpret_cast<const device uint32_t*>(tb + 0u)[tid];
            }
            if (a.dspark_conf_probs_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(a.dspark_conf_probs_ptr)[ulong(b) * 8u + tid] =
                    reinterpret_cast<const device uint32_t*>(tb + 32u)[tid];
            }
            if (a.dspark_draft_toks_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(a.dspark_draft_toks_ptr)[ulong(b) * 8u + tid] =
                    reinterpret_cast<const device uint32_t*>(tb + 64u)[tid];
            }
            if (a.dspark_draft_lse_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(a.dspark_draft_lse_ptr)[ulong(b) * 8u + tid] =
                    reinterpret_cast<const device uint32_t*>(tb + 96u)[tid];
            }
            if (a.dspark_draft_logp_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(a.dspark_draft_logp_ptr)[ulong(b) * 8u + tid] =
                    reinterpret_cast<const device uint32_t*>(tb + 128u)[tid];
            }
        }
        if (tid == 0u) {
            if (a.dspark_seed_toks_ptr != 0ULL) {
                reinterpret_cast<device int32_t*>(a.dspark_seed_toks_ptr)[b] =
                    reinterpret_cast<const device int32_t*>(tb + 160u)[0];
            }
            if (a.dspark_acc_counts_ptr != 0ULL) {
                reinterpret_cast<device uint32_t*>(a.dspark_acc_counts_ptr)[b] =
                    reinterpret_cast<const device uint32_t*>(tb + 164u)[0];
            }
        }
        if (a.dspark_mk_embed_hist_ptr != 0ULL) {
            constexpr uint32_t kMkHistU32 = 1024u;
            const device uint32_t* src_mk = reinterpret_cast<const device uint32_t*>(tb + 256u);
            device uint32_t* dst_mk = reinterpret_cast<device uint32_t*>(a.dspark_mk_embed_hist_ptr)
                                    + ulong(b) * ulong(kMkHistU32);
            for (uint32_t i = tid; i < kMkHistU32; i += 256u) {
                dst_mk[i] = src_mk[i];
            }
        }
    }

    // 5. Restore KV/Idx compressed tail rows
    const uint32_t tail_off = trans_off + 4352u;
    if (a.state_pool_ptr != 0ULL && r_max > 0u && tail_off + 15360u <= a.slot_stride_bytes) {
        device const BatchedV41StatePool* sp = reinterpret_cast<device const BatchedV41StatePool*>(a.state_pool_ptr);
        if (sp->page_table_ptr != 0ULL && sp->kv_slab_shift > 0u && sp->idx_slab_shift > 0u) {
            device const int32_t* pt_all = reinterpret_cast<device const int32_t*>(sp->page_table_ptr);
            const device uint32_t* src_kv_u32 = reinterpret_cast<const device uint32_t*>(slot_base + tail_off);
            const uint32_t r2_slots = (r_max + 2u) / 2u;
            const uint32_t max_rows = 3u * r2_slots + r_max;
            const device uint32_t* src_idx_u32 = src_kv_u32 + ulong(max_rows) * (kCompRowBytes / 4u);
            const uint32_t tok_lo = uint32_t(max(saved_pos + 1, 0));
            uint32_t out_row = 0u;
            for (uint32_t ks = 0u; ks < kNumKvSrcLayers; ++ks) {
                const uint32_t ratio = (ks < kNumRatio2SrcLayers) ? 2u : 1u;
                const uint32_t c_lo = (ratio == 2u) ? (tok_lo >> 1) : tok_lo;
                const uint32_t c_cnt = (ratio == 2u) ? r2_slots : r_max;
                device const int32_t* pt_slot = pt_all + (ulong(ks) * ulong(ms_rb) + ulong(sl)) * ulong(kMaxPagesPerSeq);
                for (uint32_t ri = 0u; ri < c_cnt; ++ri) {
                    const uint32_t c_row = c_lo + ri;
                    const uint32_t lp = c_row >> 7;
                    const uint32_t r_in_pg = c_row & (kPageRows - 1u);
                    const int32_t phys = (lp < kMaxPagesPerSeq) ? pt_slot[lp] : -1;
                    if (phys >= 0) {
                        const uint32_t p_u = uint32_t(phys);
                        const uint32_t kv_sh = sp->kv_slab_shift & 31u;
                        const uint32_t kv_si = (sp->kv_slab_shift > 0u && sp->kv_slab_shift < 32u) ? (p_u >> kv_sh) : 16u;
                        const uint32_t kv_off_pg = p_u & sp->kv_slab_mask;
                        const uint64_t kv_slab = (kv_si < 16u) ? sp->kv_page_slab_ptrs[kv_si] : 0ULL;
                        if (kv_slab != 0ULL) {
                            device uint32_t* dk = reinterpret_cast<device uint32_t*>(
                                kv_slab + (ulong(kv_off_pg) * ulong(kPageRows) + ulong(r_in_pg)) * ulong(kCompRowBytes));
                            const device uint32_t* sk = src_kv_u32 + ulong(out_row) * (kCompRowBytes / 4u);
                            for (uint32_t c = tid; c < (kCompRowBytes / 4u); c += 256u) dk[c] = sk[c];
                        }
                        const uint32_t ix_sh = sp->idx_slab_shift & 31u;
                        const uint32_t ix_si = (sp->idx_slab_shift > 0u && sp->idx_slab_shift < 32u) ? (p_u >> ix_sh) : 8u;
                        const uint32_t ix_off_pg = p_u & sp->idx_slab_mask;
                        device uchar* ix_slab = (ix_si < 8u) ? v41_idx_slab_ptr_rb(sp, ix_si) : nullptr;
                        if (ix_slab != nullptr) {
                            device uint32_t* dx = reinterpret_cast<device uint32_t*>(
                                ix_slab + (ulong(ix_off_pg) * ulong(kPageRows) + ulong(r_in_pg)) * ulong(kIdxRowBytes));
                            const device uint32_t* sx = src_idx_u32 + ulong(out_row) * (kIdxRowBytes / 4u);
                            for (uint32_t c = tid; c < (kIdxRowBytes / 4u); c += 256u) dx[c] = sx[c];
                        }
                    }
                    ++out_row;
                }
            }
        }
    }
}

// ============================================================================
// UP6-P8: SINGLE-DISPATCH COALESCED uint4 FREED-PAGE ZERO KERNEL
// Executes strictly on MTLStageDispatch (ZERO MTLStageBlit commands, 0 B TGMem!).
// Grid: (n_pages, 1, 1), tpg: (256, 1, 1) -> 1 TG per paired physical page (45,568 B).
// ============================================================================
struct V41_ALIGNAS(64) V41ZeroFreedPagesArgs {
    uint64_t state_pool_ptr;   // offset  0: constant BatchedV41StatePool*
    uint64_t page_ids_ptr;     // offset  8: device const uint32_t* (length == n_pages)
    uint32_t n_pages;          // offset 16: paired physical page count to zero
    uint32_t _pad[11];         // offset 20..63
};
V41_STATIC_ASSERT(sizeof(V41ZeroFreedPagesArgs) == 64, "V41ZeroFreedPagesArgs must be 64 B");
V41_STATIC_ASSERT((kPageRows * kCompRowBytes) % 16u == 0u, "KV page bytes must be 16 B aligned");
V41_STATIC_ASSERT((kPageRows * kIdxRowBytes) % 16u == 0u, "Idx page bytes must be 16 B aligned");

kernel void v41_p1_zero_freed_pages(
    constant V41ZeroFreedPagesArgs& a [[buffer(0)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.n_pages) return;
    constant BatchedV41StatePool* sp = reinterpret_cast<constant BatchedV41StatePool*>(a.state_pool_ptr);
    const uint32_t phys = reinterpret_cast<device const uint32_t*>(a.page_ids_ptr)[tg_id];
    if (phys >= sp->n_kv_pages_cap || phys >= sp->n_idx_pages_cap) return;

    const uint4 z = uint4(0u, 0u, 0u, 0u);

    // 1. KV page: kPageRows * comp_row_bytes (all native/TB-2 page sizes are multiples of 16 B)
    const uint32_t kv_slab = (sp->kv_slab_shift > 0u) ? (phys >> sp->kv_slab_shift) : 0u;
    const uint32_t kv_pg   = (sp->kv_slab_shift > 0u) ? (phys & sp->kv_slab_mask)   : phys;
    if (kv_slab < 16u && sp->kv_page_slab_ptrs[kv_slab] != 0ULL) {
        const uint64_t kv_row_bytes  = uint64_t(sp->comp_row_bytes ? sp->comp_row_bytes : kCompRowBytes);
        const uint64_t kv_page_bytes = uint64_t(kPageRows) * kv_row_bytes;
        device uint4* dst_kv = reinterpret_cast<device uint4*>(
            reinterpret_cast<device uint8_t*>(sp->kv_page_slab_ptrs[kv_slab])
            + uint64_t(kv_pg) * kv_page_bytes);
        const uint kv_u4 = uint(kv_page_bytes >> 4);
        for (uint i = tid; i < kv_u4; i += 256u) {
            dst_kv[i] = z;
        }
    }

    // 2. Idx page: kPageRows * idx_row_bytes (all native/TB-2 page sizes are multiples of 16 B)
    const uint32_t ix_slab = (sp->idx_slab_shift > 0u) ? (phys >> sp->idx_slab_shift) : 0u;
    const uint32_t ix_pg   = (sp->idx_slab_shift > 0u) ? (phys & sp->idx_slab_mask)   : phys;
    if (ix_slab < 8u) {
        const uint64_t ix_addr = (ix_slab >= 4u)
            ? sp->idx_page_slab_ptrs_hi[ix_slab - 4u]
            : sp->idx_page_slab_ptrs[ix_slab];
        if (ix_addr != 0ULL) {
            const uint64_t ix_row_bytes  = uint64_t(sp->idx_row_bytes ? sp->idx_row_bytes : kIdxRowBytes);
            const uint64_t ix_page_bytes = uint64_t(kPageRows) * ix_row_bytes;
            device uint4* dst_ix = reinterpret_cast<device uint4*>(
                reinterpret_cast<device uint8_t*>(ix_addr)
                + uint64_t(ix_pg) * ix_page_bytes);
            const uint ix_u4 = uint(ix_page_bytes >> 4);
            for (uint i = tid; i < ix_u4; i += 256u) {
                dst_ix[i] = z;
            }
        }
    }
}

// ============================================================================
// UP6-TB3 (Track B Opt-In, STRICTLY OFF by Default):
// Causal Token-Local MXFP8 Quantization (per-32 along D, 0% cross-token leak!)
//   Input:  [rows, D] bfloat (e.g. q_buf [M*64, 512])
//   Output: [rows, D + D/32] uint8 ([fp8_e4m3fn[D] | ue8m0_scales[D/32]])
//   1 SG (32 lanes) per group of 32 elements inside a single row (0 B TGMem!).
// ============================================================================
struct V41QuantQBufMxfp8Args {
    uint64_t in_bf16_ptr;   // [rows, D] bfloat
    uint64_t out_mxfp8_ptr; // [rows, D + D/32] uint8
    uint32_t rows;          // M * H (e.g. M * 64)
    uint32_t D;             // Head dim (multiple of 32, e.g. 512)
};

kernel void v41_p1_quant_q_buf_mxfp8_causal(
    constant V41QuantQBufMxfp8Args& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint32_t row = tgid.y;
    if (row >= a.rows) return;
    const uint32_t n_groups = a.D >> 5;
    const uint32_t g = tgid.x * 4u + sg; // 4 SGs (128 thr) per TG
    if (g >= n_groups) return;

    const device bfloat* in_row = reinterpret_cast<const device bfloat*>(a.in_bf16_ptr)
        + uint64_t(row) * uint64_t(a.D);
    device uint8_t* out_row = reinterpret_cast<device uint8_t*>(a.out_mxfp8_ptr)
        + uint64_t(row) * uint64_t(v41_mxfp8_row_bytes(a.D));

    const uint32_t d = g * 32u + lane;
    const float v = float(in_row[d]);
    const float av = metal::isnan(v) ? 0.0f : metal::fabs(v);
    const float amax = metal::max(simd_max(av), 1e-4f);
    const int sc_e = v41_act_scale_exp(amax);
    const uint8_t q8 = v41_act_f32_to_e4m3fn_poszero(v, sc_e);
    out_row[d] = q8;
    if (lane == 0u) {
        out_row[a.D + g] = uint8_t(sc_e + 127);
    }
}

// ============================================================================
// RESTORED UP1..UP5 KERNELS (DEV-01B: 14 kernels, 0 spill, <= 16 KiB TGMem)
// ============================================================================

// 1. UP1-P11: Cross-Die Persistent O56EpochBarrier v3 Verification Kernel
// Mirrors ../include/v41_o56_epoch_barrier.h with kO56Park=false (no function_constant(0) required).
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

struct O56BarrierVerifyParamsV3 {
    uint num_tgs;
    uint n_rounds;     // must be > 0 and even
    uint dispatch_id;
    uint fuzzy_work;
    uint words_bytes;  // must be >= sizeof(O56EpochBarrierWords) == 256
};

kernel void o56_epoch_barrier_verify_v3(
    device coherent(device) uint* buf_a        [[buffer(0)]],
    device coherent(device) uint* buf_b        [[buffer(1)]],
    device coherent(device) atomic_uint* words [[buffer(2)]],
    constant O56BarrierVerifyParamsV3& P       [[buffer(3)]],
    device atomic_uint* errors                 [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg  [[threads_per_threadgroup]])
{
    threadgroup uint tg_scratch[256];
    if (P.num_tgs == 0u || P.num_tgs > kO56MaxPersistentTGs || tgid >= P.num_tgs ||
        P.n_rounds == 0u || (P.n_rounds & 1u) != 0u ||
        P.words_bytes < sizeof(O56EpochBarrierWords) ||
        tpg < 32u || (tpg & 31u) != 0u || tpg > 256u) {
        if (tid == 0u && tgid == 0u) atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed);
        return;
    }
    const O56EpochBarrier bar = { words, words + 32u, P.num_tgs };
    const uint mine = tgid * tpg + tid;
    const uint peer = (P.num_tgs - 1u - tgid) * tpg + tid;
    const uint base = P.dispatch_id * P.n_rounds;
    uint sink = tid;

    for (uint r = 0u; r < P.n_rounds; ++r) {
        device coherent(device) uint* src = (r & 1u) ? buf_b : buf_a;
        device coherent(device) uint* dst = (r & 1u) ? buf_a : buf_b;
        const uint v = src[peer];
        if (v != base + r) atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed);
        dst[mine] = v + 1u;
        if (r + 1u < P.n_rounds) {
            const uint token = o56_barrier_arrive_v3(bar, sg, lane);
            tg_scratch[tid] = base + r + tid;
            for (uint k = 0u; k < P.fuzzy_work; ++k) sink = sink * 1664525u + 1013904223u;
            o56_barrier_wait_v3(bar, token, sg, lane);
            const uint partner = (tid + 32u) % tpg;
            if (tg_scratch[partner] != base + r + partner) {
                atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed);
            }
        }
    }
    if (sink == 0xFFFFFFFFu && P.fuzzy_work == 0xFFFFFFFFu) {
        atomic_fetch_add_explicit(errors, 1u, memory_order_relaxed);
    }
}

// 2 & 3. UP3-P3: Split attn_mid Q-only and KV-only kernels for L20..L38 & L39 tapering
static inline void v41_p1_attn_mid_exec_q_only(
    constant V41AttnMidArgs& a, uint32_t m, uint tid, uint lane, uint sg,
    threadgroup float* tg_red)
{
    device const bfloat* qa = reinterpret_cast<device const bfloat*>(a.qa_ptr) + uint64_t(m) * kQLoraRank;
    device const bfloat* q_nw = reinterpret_cast<device const bfloat*>(a.q_nw_ptr);
    device bfloat* qr_out = (a.qr_ptr != 0ULL)
        ? (reinterpret_cast<device bfloat*>(a.qr_ptr) + uint64_t(m) * kQLoraRank)
        : nullptr;
    device bfloat* qr_aq = reinterpret_cast<device bfloat*>(a.qr_aq_ptr) + uint64_t(m) * kQLoraRank;

    float q_sq = 0.0f;
    for (uint i = tid; i < kQLoraRank; i += 256u) {
        const float v = float(qa[i]);
        q_sq += v * v;
    }
    q_sq = simd_sum(q_sq);
    if (lane == 0u) tg_red[sg] = q_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q_tot = ((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]))
                      + ((tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]));
    const float q_inv = rsqrt(q_tot / float(kQLoraRank) + a.norm_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint g = sg; g < kQLoraRank / 32u; g += 8u) {
        const uint idx = g * 32u + lane;
        const float nv = float(bfloat(float(qa[idx]) * q_inv * float(q_nw[idx])));
        if (qr_out != nullptr) qr_out[idx] = bfloat(nv);
        const float amax = max(simd_max(fabs(nv)), 1e-4f);
        const int e = v41_act_scale_exp(amax);
        const float sc_f = as_type<float>(uint32_t(e + 127) << 23);
        qr_aq[idx] = bfloat(v41_round_fp8_val(nv, e, sc_f));
    }
}

static inline void v41_p1_attn_mid_exec_kv_only(
    constant V41AttnMidArgs& a, uint32_t m, uint tid, uint lane, uint sg,
    threadgroup float* tg_kv_red, threadgroup float* tg_kv)
{
    device const bfloat* kv_in = reinterpret_cast<device const bfloat*>(a.kv_in_ptr) + uint64_t(m) * kHeadDim;
    device const bfloat* kv_nw = reinterpret_cast<device const bfloat*>(a.kv_nw_ptr);
    device const int32_t* pos_arr = reinterpret_cast<device const int32_t*>(a.pos_ptr);
    device const float* cos_t = reinterpret_cast<device const float*>(a.cos_ptr);
    device const float* sin_t = reinterpret_cast<device const float*>(a.sin_ptr);
    device uint8_t* kv_pk = reinterpret_cast<device uint8_t*>(a.kv_pack_ptr) + uint64_t(m) * kWinRowBytes;

    float kv_sq = 0.0f;
    for (uint i = tid; i < kHeadDim; i += 256u) {
        const float v = float(kv_in[i]);
        kv_sq += v * v;
    }
    kv_sq = simd_sum(kv_sq);
    if (lane == 0u) tg_kv_red[sg] = kv_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float kv_tot = ((tg_kv_red[0] + tg_kv_red[1]) + (tg_kv_red[2] + tg_kv_red[3]))
                       + ((tg_kv_red[4] + tg_kv_red[5]) + (tg_kv_red[6] + tg_kv_red[7]));
    const float kv_inv = rsqrt(kv_tot / float(kHeadDim) + a.norm_eps);

    for (uint i = tid; i < kHeadDim; i += 256u) {
        tg_kv[i] = float(bfloat(float(kv_in[i]) * kv_inv * float(kv_nw[i])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int32_t pos = max(0, pos_arr[m]);
    if (tid < 32u) {
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a._pad & 1u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            const bool use_10k = ((a._pad & 2u) != 0u) || (((a._pad & 4u) == 0u) && (a.layer_idx < 2u));
            v41_inline_yarn_rope_cs_params(uint32_t(pos), tid, rp, use_10k, c_v, s_v);
        } else {
            c_v = cos_t[uint64_t(pos) * 32u + tid];
            s_v = sin_t[uint64_t(pos) * 32u + tid];
        }
        const float r0 = tg_kv[448u + 2u * tid];
        const float r1 = tg_kv[448u + 2u * tid + 1u];
        float y0 = 0.0f, y1 = 0.0f;
        v41_rope_rotate_pair_bf16(r0, r1, c_v, s_v, y0, y1);
        tg_kv[448u + 2u * tid]      = y0;
        tg_kv[448u + 2u * tid + 1u] = y1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((a._pad & 8u) != 0u) {
        if (sg == 0u) {
            float v0  = tg_kv[0u  * 32u + lane]; float v1  = tg_kv[1u  * 32u + lane];
            float v2  = tg_kv[2u  * 32u + lane]; float v3  = tg_kv[3u  * 32u + lane];
            float v4  = tg_kv[4u  * 32u + lane]; float v5  = tg_kv[5u  * 32u + lane];
            float v6  = tg_kv[6u  * 32u + lane]; float v7  = tg_kv[7u  * 32u + lane];
            float v8  = tg_kv[8u  * 32u + lane]; float v9  = tg_kv[9u  * 32u + lane];
            float v10 = tg_kv[10u * 32u + lane]; float v11 = tg_kv[11u * 32u + lane];
            float v12 = tg_kv[12u * 32u + lane]; float v13 = tg_kv[13u * 32u + lane];
            float v14 = tg_kv[14u * 32u + lane]; float v15 = tg_kv[15u * 32u + lane];
            v41_turbo_rht512_fwd_sg(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, lane);
            tg_kv[0u  * 32u + lane] = v0;  tg_kv[1u  * 32u + lane] = v1;
            tg_kv[2u  * 32u + lane] = v2;  tg_kv[3u  * 32u + lane] = v3;
            tg_kv[4u  * 32u + lane] = v4;  tg_kv[5u  * 32u + lane] = v5;
            tg_kv[6u  * 32u + lane] = v6;  tg_kv[7u  * 32u + lane] = v7;
            tg_kv[8u  * 32u + lane] = v8;  tg_kv[9u  * 32u + lane] = v9;
            tg_kv[10u * 32u + lane] = v10; tg_kv[11u * 32u + lane] = v11;
            tg_kv[12u * 32u + lane] = v12; tg_kv[13u * 32u + lane] = v13;
            tg_kv[14u * 32u + lane] = v14; tg_kv[15u * 32u + lane] = v15;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device uint8_t* wr_dst = nullptr;
    if (a.win_ring_ptr != 0ULL && a.active_slots_ptr != 0ULL) {
        const uint32_t mb = p1_eff_max_batch(a.max_batch);
        const uint32_t sl = uint32_t(reinterpret_cast<device const uint16_t*>(a.active_slots_ptr)[m]);
        if (sl < mb && a.layer_idx < kNumLayers) {
            const uint32_t ring_idx = uint32_t(pos) & (kWinSize - 1u);
            wr_dst = reinterpret_cast<device uint8_t*>(a.win_ring_ptr)
                   + ((uint64_t(a.layer_idx) * uint64_t(mb) + sl) * kWinSize + ring_idx) * kWinRowBytes;
        }
    }

    for (uint g = sg; g < 16u; g += 8u) {
        const float v = tg_kv[g * 32u + lane];
        const float amax = max(simd_max(fabs(v)), 1e-4f);
        const float scaled = amax * (1.0f / 448.0f);
        const uint32_t pb = as_type<uint32_t>(scaled);
        const int e = clamp(int((pb >> 23) & 255u) - 127 + int((pb & 0x7FFFFFu) != 0u), -126, 127);
        const uint8_t q8 = v41_f32_to_fp8_e4m3fn(v, e);
        kv_pk[g * 32u + lane] = q8;
        if (wr_dst != nullptr) wr_dst[g * 32u + lane] = q8;
        if (lane == 0u) {
            const uint8_t sc8 = uint8_t(e + 127);
            kv_pk[512u + g] = sc8;
            if (wr_dst != nullptr) wr_dst[512u + g] = sc8;
        }
    }
}

kernel void v41_p1_attn_mid_q_only(
    constant V41AttnMidArgs& a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_red[8];
    if (tgid >= a.M) return;
    v41_p1_attn_mid_exec_q_only(a, tgid, tid, lane, sg, tg_red);
}

kernel void v41_p1_attn_mid_kv_only(
    constant V41AttnMidArgs& a [[buffer(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float tg_kv_red[8];
    threadgroup float tg_kv[kHeadDim];
    if (tgid >= a.M) return;
    v41_p1_attn_mid_exec_kv_only(a, tgid, tid, lane, sg, tg_kv_red, tg_kv);
}

// 4. UP2-P5 B2: Fused wq_a+wkv Split-K Reduce + Balanced Interleaved attn_mid (M in [5, 256], SK >= 2)
struct V41FusedSkAttnMidArgs {
    uint64_t part_ptr;         // [SK, M, 1792] float (wq_a [0..1279] + wkv [1280..1791])
    uint64_t q_nw_ptr;         // [1280] bfloat
    uint64_t kv_nw_ptr;        // [512] bfloat
    uint64_t cos_ptr;          // V41InlineRopeParams* (when rope_flags & 1u) or cos table
    uint64_t sin_ptr;          // 0ULL for inline YaRN, else sin table
    uint64_t pos_ptr;          // [M] int32
    uint64_t qr_ptr;           // Optional [M, 1280] bfloat (0ULL skips dead write)
    uint64_t qr_aq_ptr;        // [M, 1280] bfloat (group-32 MXFP8 act_quant output)
    uint64_t kv_pack_ptr;      // [M, 528] uint8 (packed FP8 + UE8M0)
    uint64_t win_ring_ptr;     // Optional decode [40, 256, 128, 528] uint8 (0 -> prefill)
    uint64_t active_slots_ptr; // Optional decode [M] uint16
    uint32_t M;
    uint32_t SK;
    float    norm_eps;
    uint32_t layer_idx;
    uint32_t rope_flags;       // bit0=inline_yarn, bit1=force_10k, bit2=force_160k_yarn
    uint32_t _pad0;
};

kernel void v41_p1_splitk_reduce_wqa_wkv_attn_mid(
    constant V41FusedSkAttnMidArgs& a [[buffer(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    #pragma clang fp contract(off)
    const uint32_t m = tgid.x;
    if (m >= a.M || a.SK < 2u) return;

    const device float* Part = reinterpret_cast<const device float*>(a.part_ptr);
    constexpr uint64_t kTotalCols = uint64_t(kQLoraRank + kHeadDim); // 1792
    const uint64_t plane = uint64_t(a.M) * kTotalCols;
    const uint64_t row_base = uint64_t(m) * kTotalCols;
    threadgroup float tg_red[8]; // 32 B exact (0 B RoPE TGMem!)

    if (tgid.y == 0u) {
        const device bfloat* q_nw = reinterpret_cast<const device bfloat*>(a.q_nw_ptr);
        device bfloat* qr_out = (a.qr_ptr != 0ULL)
            ? (reinterpret_cast<device bfloat*>(a.qr_ptr) + uint64_t(m) * kQLoraRank)
            : nullptr;
        device bfloat* qr_aq = reinterpret_cast<device bfloat*>(a.qr_aq_ptr) + uint64_t(m) * kQLoraRank;

        float qv[5];
        float my_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 5u; ++g) {
            const uint c = (sg * 5u + g) * 32u + lane;
            float sum = 0.0f;
            for (uint s = 0u; s < a.SK; ++s) {
                sum += Part[uint64_t(s) * plane + row_base + c];
            }
            const float bf = float(bfloat(sum));
            qv[g] = bf;
            my_sq += bf * bf;
        }
        const float s_sq = simd_sum(my_sq);
        if (lane == 0u) tg_red[sg] = s_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_sq = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
        const float inv_rms = rsqrt(tot_sq / float(kQLoraRank) + a.norm_eps);

        #pragma clang loop unroll(full)
        for (uint g = 0u; g < 5u; ++g) {
            const uint c = (sg * 5u + g) * 32u + lane;
            const float nv = float(bfloat((qv[g] * inv_rms) * float(q_nw[c])));
            if (qr_out != nullptr) qr_out[c] = bfloat(nv);
            const float amax = max(simd_max(fabs(nv)), 1e-4f);
            const int ce = v41_act_scale_exp(amax);
            const float sc_f = as_type<float>(uint32_t(ce + 127) << 23);
            qr_aq[c] = bfloat(v41_round_fp8_val(nv, ce, sc_f));
        }
        return;
    }

    const device bfloat* kv_nw = reinterpret_cast<const device bfloat*>(a.kv_nw_ptr);
    device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.kv_pack_ptr) + uint64_t(m) * kWinRowBytes;

    const uint c0 = sg * 32u + lane;
    const uint c1 = (sg + 8u) * 32u + lane;
    float s0 = 0.0f, s1 = 0.0f;
    for (uint s = 0u; s < a.SK; ++s) {
        const uint64_t base = uint64_t(s) * plane + row_base + uint64_t(kQLoraRank);
        s0 += Part[base + c0];
        s1 += Part[base + c1];
    }
    float kv0 = float(bfloat(s0));
    float kv1 = float(bfloat(s1));
    const float s_sq = simd_sum(kv0 * kv0 + kv1 * kv1);
    if (lane == 0u) tg_red[sg] = s_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_sq = simd_sum((lane < 8u) ? tg_red[lane] : 0.0f);
    const float inv_rms = rsqrt(tot_sq / float(kHeadDim) + a.norm_eps);

    kv0 = float(bfloat((kv0 * inv_rms) * float(kv_nw[c0])));
    kv1 = float(bfloat((kv1 * inv_rms) * float(kv_nw[c1])));

    const int32_t pos = max(0, reinterpret_cast<const device int32_t*>(a.pos_ptr)[m]);
    if (sg >= 6u) {
        const uint32_t j = ((sg == 7u) ? 16u : 0u) + (lane >> 1);
        float c_v = 1.0f, s_v = 0.0f;
        if (a.sin_ptr == 0ULL || (a.rope_flags & 1u) != 0u) {
            device const V41InlineRopeParams* rp =
                reinterpret_cast<device const V41InlineRopeParams*>(a.cos_ptr);
            const bool use_10k = ((a.rope_flags & 2u) != 0u) ||
                                 (((a.rope_flags & 4u) == 0u) && (a.layer_idx < 2u));
            v41_inline_yarn_rope_cs_params(uint32_t(pos), j, rp, use_10k, c_v, s_v);
        } else {
            c_v = reinterpret_cast<const device float*>(a.cos_ptr)[uint64_t(pos) * 32u + j];
            s_v = reinterpret_cast<const device float*>(a.sin_ptr)[uint64_t(pos) * 32u + j];
        }
        const float partner = simd_shuffle_xor(kv1, 1u);
        kv1 = ((lane & 1u) == 0u)
            ? float(bfloat(kv1 * c_v - partner * s_v))
            : float(bfloat(partner * s_v + kv1 * c_v));
    }

    device uint8_t* wr_dst = nullptr;
    if (a.win_ring_ptr != 0ULL && a.active_slots_ptr != 0ULL) {
        const uint32_t sl = uint32_t(reinterpret_cast<device const uint16_t*>(a.active_slots_ptr)[m]);
        if (sl < kMaxBatch && a.layer_idx < kNumLayers) {
            const uint32_t ring_idx = uint32_t(pos) & (kWinSize - 1u);
            wr_dst = reinterpret_cast<device uint8_t*>(a.win_ring_ptr)
                   + ((uint64_t(a.layer_idx) * kMaxBatch + sl) * kWinSize + ring_idx) * kWinRowBytes;
        }
    }

    const int ce0 = v41_act_scale_exp(max(simd_max(fabs(kv0)), 1e-4f));
    const uint8_t q0 = v41_f32_to_fp8_e4m3fn(kv0, ce0);
    dst[c0] = q0;
    if (wr_dst != nullptr) wr_dst[c0] = q0;
    if (lane == 0u) {
        const uint8_t sc0 = uint8_t(ce0 + 127);
        dst[512u + sg] = sc0;
        if (wr_dst != nullptr) wr_dst[512u + sg] = sc0;
    }

    const int ce1 = v41_act_scale_exp(max(simd_max(fabs(kv1)), 1e-4f));
    const uint8_t q1 = v41_f32_to_fp8_e4m3fn(kv1, ce1);
    dst[c1] = q1;
    if (wr_dst != nullptr) wr_dst[c1] = q1;
    if (lane == 0u) {
        const uint8_t sc1 = uint8_t(ce1 + 127);
        dst[512u + sg + 8u] = sc1;
        if (wr_dst != nullptr) wr_dst[512u + sg + 8u] = sc1;
    }
}

// 5 & 6. UP2-P5 W5: Split-K Metal 4.1 NAX matmul2d + deterministic reducer
struct V41Bf16LinearSkArgs {
    uint64_t x_ptr;    // [M, K] bfloat
    uint64_t w_ptr;    // [N, K] bfloat
    uint64_t part_ptr; // [SK, M, N] float
    uint64_t y_ptr;    // [M, N] float (flags&1) or bfloat
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t SK;       // Split-K factor (exact divisor of K / 64)
    uint32_t K_chunk;  // K / SK (multiple of 64)
    uint32_t flags;    // bit0=out_fp32, bit1=round_bf16_before_fp32
    float    scale;
    uint32_t _pad0;
};

kernel void v41_p1_bf16_linear_nax_sk(
    constant V41Bf16LinearSkArgs& a [[buffer(0)]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint3 tgid3 [[threadgroup_position_in_grid]])
{
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 64;
    const uint32_t m0 = tgid3.y * uint32_t(BM);
    const uint32_t n0 = tgid3.x * uint32_t(BN);
    const uint32_t sk = tgid3.z;
    if (m0 >= a.M || n0 >= a.N || sk >= a.SK) return;

    const uint32_t k_start = sk * a.K_chunk;
    const uint32_t k_end = min(k_start + a.K_chunk, a.K);

    threadgroup float tg_pool[2048];
    threadgroup bfloat* tgA = reinterpret_cast<threadgroup bfloat*>(tg_pool);
    threadgroup bfloat* tgB = tgA + (BM * BK);

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int, BK, BM>, tensor_inline>(tgA, extents<int, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>(tgB, extents<int, BK, BN>());
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < c_coop.get_capacity(); ++i) {
        c_coop[i] = 0.0f;
    }

    device const bfloat* X = reinterpret_cast<device const bfloat*>(a.x_ptr);
    device const bfloat* W = reinterpret_cast<device const bfloat*>(a.w_ptr);

    for (uint32_t k0 = k_start; k0 < k_end; k0 += uint32_t(BK)) {
        for (uint32_t idx = tid; idx < uint32_t((BM * BK) / 8); idx += 128u) {
            const uint32_t r = idx >> 3;
            const uint32_t c = (idx & 7u) << 3;
            const uint32_t gm = m0 + r;
            const uint4 v = (gm < a.M && k0 + c < k_end)
                ? *reinterpret_cast<device const uint4*>(X + uint64_t(gm) * a.K + k0 + c)
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(tgA + r * uint32_t(BK) + c) = v;
        }
        for (uint32_t idx = tid; idx < uint32_t((BN * BK) / 8); idx += 128u) {
            const uint32_t r = idx >> 3;
            const uint32_t c = (idx & 7u) << 3;
            const uint32_t gn = n0 + r;
            const uint4 v = (gn < a.N && k0 + c < k_end)
                ? *reinterpret_cast<device const uint4*>(W + uint64_t(gn) * a.K + k0 + c)
                : uint4(0u);
            *reinterpret_cast<threadgroup uint4*>(tgB + r * uint32_t(BK) + c) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* part_plane = reinterpret_cast<device float*>(a.part_ptr)
                             + uint64_t(sk) * uint64_t(a.M) * uint64_t(a.N);
    auto tP = tensor<device float, dextents<int, 2>, tensor_inline>(
        part_plane, dextents<int, 2>(int(a.N), int(a.M)));
    if (m0 + uint32_t(BM) <= a.M && n0 + uint32_t(BN) <= a.N) {
        c_coop.store(tP.slice<BN, BM>(int(n0), int(m0)));
    } else {
        c_coop.store(tP.slice(int(n0), int(m0)));
    }
}

kernel void v41_p1_bf16_linear_sk_reduce(
    constant V41Bf16LinearSkArgs& a [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    const uint64_t total = uint64_t(a.M) * uint64_t(a.N);
    if (uint64_t(gid) >= total) return;
    const device float* part = reinterpret_cast<const device float*>(a.part_ptr);
    float acc = 0.0f;
    for (uint32_t s = 0u; s < a.SK; ++s) {
        acc += part[uint64_t(s) * total + uint64_t(gid)];
    }
    const float val = acc * a.scale;
    if ((a.flags & 1u) != 0u) {
        reinterpret_cast<device float*>(a.y_ptr)[gid] =
            ((a.flags & 2u) != 0u) ? float(bfloat(val)) : val;
    } else {
        reinterpret_cast<device bfloat*>(a.y_ptr)[gid] = bfloat(val);
    }
}

// 7. UP1-P11 / UP2-P5: Fused L39 hc_post_ffn + hc_pre + single-pass final RMSNorm
struct V41FinalPostPreNormArgs {
    uint64_t h4_ptr;       // [M_l, 4, D] bfloat (pre-post h4)
    uint64_t sub_ptr;      // [M_l, D] bfloat (sub_out)
    uint64_t post_ptr;     // [M_l, 4] float
    uint64_t comb_ptr;     // [M_l, 4, 4] float
    uint64_t pre_ptr;      // [M_l, 4] float
    uint64_t norm_w_ptr;   // [D] bfloat
    uint64_t emit_map_ptr; // [M_out] uint32 or 0
    uint64_t out_ptr;      // [M_out, D] bfloat (final_h_bf)
    uint32_t M_out;
    uint32_t D;
    float    norm_eps;
    uint32_t _pad;
};

kernel void v41_p1_final_hc_post_pre_rmsnorm(
    constant V41FinalPostPreNormArgs& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    if (tg_id >= a.M_out) return;
    static_assert(kDim == 20u * 256u, "A1 20-float register cache requires kDim == 5120");
    const uint32_t m_in = (a.emit_map_ptr != 0ULL)
        ? reinterpret_cast<device const uint32_t*>(a.emit_map_ptr)[tg_id]
        : tg_id;
    const uint64_t D_u = uint64_t(a.D);
    device const bfloat* h4 = reinterpret_cast<device const bfloat*>(a.h4_ptr) + uint64_t(m_in) * kHcMult * D_u;
    device const bfloat* sub = reinterpret_cast<device const bfloat*>(a.sub_ptr) + uint64_t(m_in) * D_u;
    device const float* post = reinterpret_cast<device const float*>(a.post_ptr) + uint64_t(m_in) * kHcMult;
    device const float* comb = reinterpret_cast<device const float*>(a.comb_ptr) + uint64_t(m_in) * (kHcMult * kHcMult);
    device const float* pre  = reinterpret_cast<device const float*>(a.pre_ptr) + uint64_t(m_in) * kHcMult;
    device const bfloat* nw  = reinterpret_cast<device const bfloat*>(a.norm_w_ptr);
    device bfloat* out       = reinterpret_cast<device bfloat*>(a.out_ptr) + uint64_t(tg_id) * D_u;

    const float po0 = post[0], po1 = post[1], po2 = post[2], po3 = post[3];
    const float pr0 = pre[0],  pr1 = pre[1],  pr2 = pre[2],  pr3 = pre[3];
    const float c00 = comb[0],  c01 = comb[1],  c02 = comb[2],  c03 = comb[3];
    const float c10 = comb[4],  c11 = comb[5],  c12 = comb[6],  c13 = comb[7];
    const float c20 = comb[8],  c21 = comb[9],  c22 = comb[10], c23 = comb[11];
    const float c30 = comb[12], c31 = comb[13], c32 = comb[14], c33 = comb[15];

    threadgroup float tg_red[8];
    float v_reg[20];
    float sq = 0.0f;

    if (a.D == kDim) {
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 20u; ++k) {
            const uint d = k * 256u + tid;
            const float r0 = float(h4[0u * kDim + d]);
            const float r1 = float(h4[1u * kDim + d]);
            const float r2 = float(h4[2u * kDim + d]);
            const float r3 = float(h4[3u * kDim + d]);
            const float sv = float(sub[d]);
            const float h0 = float(bfloat(fma(po0, sv, fma(c30, r3, fma(c20, r2, fma(c10, r1, c00 * r0))))));
            const float h1 = float(bfloat(fma(po1, sv, fma(c31, r3, fma(c21, r2, fma(c11, r1, c01 * r0))))));
            const float h2 = float(bfloat(fma(po2, sv, fma(c32, r3, fma(c22, r2, fma(c12, r1, c02 * r0))))));
            const float h3 = float(bfloat(fma(po3, sv, fma(c33, r3, fma(c23, r2, fma(c13, r1, c03 * r0))))));
            const float v = float(bfloat(h0 * pr0 + h1 * pr1 + h2 * pr2 + h3 * pr3));
            v_reg[k] = v;
            sq = fma(v, v, sq);
        }
        sq = simd_sum(sq);
        if (lane == 0u) tg_red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = ((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]))
                        + ((tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]));
        const float inv = rsqrt(tot / float(kDim) + a.norm_eps);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 20u; ++k) {
            const uint d = k * 256u + tid;
            out[d] = bfloat(v_reg[k] * inv * float(nw[d]));
        }
        return;
    }

    for (uint d = tid; d < a.D; d += 256u) {
        const float r0 = float(h4[0u * D_u + d]);
        const float r1 = float(h4[1u * D_u + d]);
        const float r2 = float(h4[2u * D_u + d]);
        const float r3 = float(h4[3u * D_u + d]);
        const float sv = float(sub[d]);
        const float h0 = float(bfloat(fma(po0, sv, fma(c30, r3, fma(c20, r2, fma(c10, r1, c00 * r0))))));
        const float h1 = float(bfloat(fma(po1, sv, fma(c31, r3, fma(c21, r2, fma(c11, r1, c01 * r0))))));
        const float h2 = float(bfloat(fma(po2, sv, fma(c32, r3, fma(c22, r2, fma(c12, r1, c02 * r0))))));
        const float h3 = float(bfloat(fma(po3, sv, fma(c33, r3, fma(c23, r2, fma(c13, r1, c03 * r0))))));
        const float v = float(bfloat(h0 * pr0 + h1 * pr1 + h2 * pr2 + h3 * pr3));
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0u) tg_red[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = ((tg_red[0] + tg_red[1]) + (tg_red[2] + tg_red[3]))
                    + ((tg_red[4] + tg_red[5]) + (tg_red[6] + tg_red[7]));
    const float inv = rsqrt(tot / float(a.D) + a.norm_eps);
    for (uint d = tid; d < a.D; d += 256u) {
        const float r0 = float(h4[0u * D_u + d]);
        const float r1 = float(h4[1u * D_u + d]);
        const float r2 = float(h4[2u * D_u + d]);
        const float r3 = float(h4[3u * D_u + d]);
        const float sv = float(sub[d]);
        const float h0 = float(bfloat(fma(po0, sv, fma(c30, r3, fma(c20, r2, fma(c10, r1, c00 * r0))))));
        const float h1 = float(bfloat(fma(po1, sv, fma(c31, r3, fma(c21, r2, fma(c11, r1, c01 * r0))))));
        const float h2 = float(bfloat(fma(po2, sv, fma(c32, r3, fma(c22, r2, fma(c12, r1, c02 * r0))))));
        const float h3 = float(bfloat(fma(po3, sv, fma(c33, r3, fma(c23, r2, fma(c13, r1, c03 * r0))))));
        const float v = float(bfloat(h0 * pr0 + h1 * pr1 + h2 * pr2 + h3 * pr3));
        out[d] = bfloat(v * inv * float(nw[d]));
    }
}

// 8. UP2-P6 Part A: 1-Dispatch Batched P6 KV Gather across ALL sequences in a step
struct V41PrefillGatherBatchedArgs {
    uint64_t win_ring_ptr;   // [40, 256, 128, 528] uint8
    uint64_t win_new_ptr;    // [M, 528] uint8
    uint64_t kv_slabs[16];   // Slot 2 slabs [N, 128, 288]
    uint64_t page_table_ptr; // [4, 256, 16384] int32
    uint64_t topk_in_ptr;    // [M, 512] uint32 (compact_topk sequences only)
    uint64_t out_win_base;   // Base of sc.p6_seq_win
    uint64_t out_pool_base;  // Base of sc.p6_seq_pool
    uint64_t out_topk_ptr;   // Base of sc.idx_topk_compact
    uint64_t seq_entries_ptr;// Hoisted P6BatchedSeqEntry[num_seqs]
    uint32_t num_seqs;
    uint32_t layer_idx;
    uint32_t kv_src_idx;
    uint32_t ratio;
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t total_tgs;
};

kernel void v41_p1_prefill_gather_kv_batched(
    constant V41PrefillGatherBatchedArgs& a [[buffer(0)]],
    uint tid   [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.total_tgs || a.num_seqs == 0u || a.seq_entries_ptr == 0ULL) return;
    device const P6BatchedSeqEntry* entries = reinterpret_cast<device const P6BatchedSeqEntry*>(a.seq_entries_ptr);

    uint32_t lo = 0u, hi = a.num_seqs;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (entries[mid].tg_begin <= tg_id) lo = mid;
        else hi = mid;
    }
    const P6BatchedSeqEntry e = entries[lo];
    const uint32_t local_tg = tg_id - e.tg_begin;
    if (e.slot_id >= kMaxBatch || e.prior_rows > e.start_pos) return;

    if (local_tg < e.win_rows) {
        device const uint8_t* src = nullptr;
        if (local_tg < e.prior_rows) {
            if (a.layer_idx >= kNumLayers) return;
            const uint32_t abs_pos = e.start_pos - e.prior_rows + local_tg;
            const uint32_t ring_idx = abs_pos & (kWinSize - 1u);
            const uint64_t off = ((uint64_t(a.layer_idx) * kMaxBatch + e.slot_id) * kWinSize + ring_idx) * kWinRowBytes;
            src = reinterpret_cast<device const uint8_t*>(a.win_ring_ptr) + off;
        } else {
            const uint32_t cur = e.seq_offset + (local_tg - e.prior_rows);
            src = reinterpret_cast<device const uint8_t*>(a.win_new_ptr) + uint64_t(cur) * kWinRowBytes;
        }
        device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.out_win_base)
                            + uint64_t(e.win_row_off + local_tg) * kWinRowBytes;
        constexpr uint32_t kWinU4 = kWinRowBytes >> 4; // 33 x uint4
        if (tid < kWinU4) {
            reinterpret_cast<device uint4*>(dst)[tid] = reinterpret_cast<device const uint4*>(src)[tid];
        }
        return;
    }

    const uint32_t p_local = local_tg - e.win_rows;
    if (p_local >= e.pool_rows) return;
    constexpr uint32_t kCompU4 = kCompRowBytes >> 4; // 18 x uint4
    device uint8_t* dst = reinterpret_cast<device uint8_t*>(a.out_pool_base)
                        + uint64_t(e.pool_row_off + p_local) * kCompRowBytes;

    if (e.use_compact_topk != 0u) {
        const uint32_t qi = p_local / kIdxTopK;
        const uint32_t k  = p_local - qi * kIdxTopK;
        const uint64_t topk_pos = uint64_t(e.seq_offset + qi) * kIdxTopK + k;
        const uint32_t raw_idx = reinterpret_cast<device const uint32_t*>(a.topk_in_ptr)[topk_pos];
        const uint32_t vis_lim = (a.ratio > 0u) ? min((e.start_pos + qi + 1u) / a.ratio, e.num_pooled) : 0u;
        device uint32_t* out_topk = reinterpret_cast<device uint32_t*>(a.out_topk_ptr);

        bool valid = false;
        device const uint8_t* src = nullptr;
        if (raw_idx < vis_lim && a.kv_src_idx < kNumKvSrcLayers && a.slab_shift < 32u) {
            const uint32_t lpage = raw_idx >> 7;
            const uint32_t off = raw_idx & 127u;
            if (lpage < kMaxPagesPerSeq) {
                device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
                const uint64_t pt_idx = (uint64_t(a.kv_src_idx) * kMaxBatch + e.slot_id) * kMaxPagesPerSeq + lpage;
                const int32_t phys = pt[pt_idx];
                if (phys >= 0 && uint32_t(phys) < a.n_pages_cap) {
                    const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
                    const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
                    if (slab_id < 16u && a.kv_slabs[slab_id] != 0ULL) {
                        src = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_id])
                            + (uint64_t(in_slab) * kPageRows + off) * kCompRowBytes;
                        valid = true;
                    }
                }
            }
        }
        if (valid) {
            if (tid < kCompU4) {
                reinterpret_cast<device uint4*>(dst)[tid] = reinterpret_cast<device const uint4*>(src)[tid];
            }
            if (tid == 0u) out_topk[topk_pos] = p_local;
        } else {
            if (tid < kCompU4) {
                reinterpret_cast<device uint4*>(dst)[tid] = uint4(0u);
            }
            if (tid == 0u) out_topk[topk_pos] = 0xFFFFFFFFu;
        }
        return;
    }

    if (p_local >= e.num_pooled || a.kv_src_idx >= kNumKvSrcLayers || a.slab_shift >= 32u) return;
    const uint32_t lpage = p_local >> 7;
    const uint32_t off = p_local & 127u;
    if (lpage >= kMaxPagesPerSeq) return;
    device const int32_t* pt = reinterpret_cast<device const int32_t*>(a.page_table_ptr);
    const uint64_t pt_idx = (uint64_t(a.kv_src_idx) * kMaxBatch + e.slot_id) * kMaxPagesPerSeq + lpage;
    const int32_t phys = pt[pt_idx];
    if (phys < 0 || uint32_t(phys) >= a.n_pages_cap) return;
    const uint32_t slab_id = (a.slab_shift == 0u) ? 0u : (uint32_t(phys) >> a.slab_shift);
    const uint32_t in_slab = (a.slab_shift == 0u) ? uint32_t(phys) : (uint32_t(phys) & a.slab_mask);
    if (slab_id >= 16u || a.kv_slabs[slab_id] == 0ULL) return;
    device const uint8_t* src = reinterpret_cast<device const uint8_t*>(a.kv_slabs[slab_id])
                              + (uint64_t(in_slab) * kPageRows + off) * kCompRowBytes;
    if (tid < kCompU4) {
        reinterpret_cast<device uint4*>(dst)[tid] = reinterpret_cast<device const uint4*>(src)[tid];
    }
}

// 9. UP3-P1 / RT2-D1-13: Short-ctx L20 causal identity blocks (P <= 16,384, ZERO 512 clamp!)
kernel void v41_p1_fill_identity_blocks_2048(
    constant V41FillIdentityTopkArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.M) return;
    device const int32_t* vp = reinterpret_cast<device const int32_t*>(a.vis_or_pos_ptr);
    const int32_t raw = vp[tg_id];
    const uint32_t vis = (a.ratio > 0u && raw >= 0)
        ? (uint32_t(raw) + 1u) / a.ratio
        : 0u;
    const uint32_t n_blks = min((vis + 7u) >> 3, kCandTopKBlocks);
    const uint32_t lead_b = kCandTopKBlocks - n_blks;
    device int32_t* blk_row =
        reinterpret_cast<device int32_t*>(a.idx_blocks_ptr) + uint64_t(tg_id) * kCandTopKBlocks;
    for (uint32_t i = tid; i < kCandTopKBlocks; i += 256u) {
        blk_row[i] = (i >= lead_b) ? int32_t(i - lead_b) : -1;
    }
}

// 10. UP3-P1 / RT2-D1-16: Compact Engram row_ids [M, 24] -> [M_text, 24]
struct V41EngramCompactIdsArgs {
    uint64_t src_ids_ptr;   // [M, 24] uint32
    uint64_t dst_ids_ptr;   // [M_text, 24] uint32
    uint64_t text_idx_ptr;  // [M] uint32 (UINT32_MAX for masked image tokens)
    uint32_t M;
    uint32_t n_heads;       // 24
};

kernel void v41_p1_engram_compact_row_ids(
    constant V41EngramCompactIdsArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    const uint32_t m = tid / a.n_heads;
    const uint32_t h = tid % a.n_heads;
    if (m >= a.M) return;
    const uint32_t dst_row = reinterpret_cast<device const uint32_t*>(a.text_idx_ptr)[m];
    if (dst_row == 0xFFFFFFFFu) return;
    device const uint32_t* src = reinterpret_cast<device const uint32_t*>(a.src_ids_ptr);
    device uint32_t* dst = reinterpret_cast<device uint32_t*>(a.dst_ids_ptr);
    dst[uint64_t(dst_row) * uint64_t(a.n_heads) + h] = src[uint64_t(m) * uint64_t(a.n_heads) + h];
}

// 11. UP3-P4 (B8 Option D+C): Multi-sequence tail-128 h4 stream-mean tap capture
struct V41CaptureH4MeanMultiSeqArgs {
    uint64_t h4_ptr;
    uint64_t dst_ptr;
    uint64_t ms_meta_ptr;
    uint64_t tail_lens_ptr;
    uint64_t dst_offsets_ptr;
    uint32_t num_seqs;
    uint32_t tail_rows;
    uint32_t tap_idx;
    uint32_t num_taps;
    uint32_t D;
    uint32_t max_dst_rows;
    uint32_t flags;
    uint32_t _pad;
};

kernel void v41_p1_capture_h4_mean_ms_bf16(
    constant V41CaptureH4MeanMultiSeqArgs& a [[buffer(0)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint32_t d = gid.x;
    const uint32_t r = gid.y;
    const uint32_t s = gid.z;
    if (d >= a.D || r >= a.tail_rows || s >= a.num_seqs || s >= kMaxBatch) return;
    device const MultiSeqMeta* meta = reinterpret_cast<device const MultiSeqMeta*>(a.ms_meta_ptr);
    const uint32_t seq_off = meta->seq_offset[s];
    const uint32_t seq_len = meta->seq_len[s];
    uint32_t keep = min(seq_len, a.tail_rows);
    if ((a.flags & 1u) != 0u && a.tail_lens_ptr != 0ULL) {
        const uint32_t target_len = reinterpret_cast<device const uint32_t*>(a.tail_lens_ptr)[s];
        const int64_t s_start = max(int64_t(0), int64_t(meta->seq_start_pos[s]));
        const int64_t s_end = s_start + int64_t(seq_len);
        const int64_t cut = (target_len > a.tail_rows) ? int64_t(target_len - a.tail_rows) : 0LL;
        if (s_end <= cut) {
            keep = 0u;
        } else if (s_start < cut) {
            keep = min(keep, uint32_t(s_end - cut));
        }
    }
    if (r >= keep) return;
    const uint32_t local_t = (seq_len - keep) + r;
    const uint32_t dst_base = reinterpret_cast<device const uint32_t*>(a.dst_offsets_ptr)[s];
    const uint32_t dst_row = dst_base + r;
    if (dst_row >= a.max_dst_rows) return;
    const uint32_t m = seq_off + local_t;
    device const bfloat* h4 = reinterpret_cast<device const bfloat*>(a.h4_ptr)
                            + uint64_t(m) * kHcMult * uint64_t(a.D);
    const float h0 = float(h4[0u * a.D + d]);
    const float h1 = float(h4[1u * a.D + d]);
    const float h2 = float(h4[2u * a.D + d]);
    const float h3 = float(h4[3u * a.D + d]);
    const uint64_t dst_idx = uint64_t(dst_row) * uint64_t(a.num_taps) * uint64_t(a.D)
                           + uint64_t(a.tap_idx) * uint64_t(a.D)
                           + uint64_t(d);
    reinterpret_cast<device bfloat*>(a.dst_ptr)[dst_idx] =
        bfloat(0.25f * (h0 + h1 + h2 + h3));
}

// 12. UP4-P6: 46-TG GPU COW Fork Prologue (v41_cow_fork_prologue)
struct V41CowForkPrologueArgs {
    uint64_t win_ring_ptr;          // [40][kMaxBatch][128][528 B]
    uint64_t partial_kv_ptr;        // [kMaxBatch][3][2][512] float32 (12 KiB/slot)
    uint64_t partial_gate_ptr;      // [kMaxBatch][3][2][512] float32 (12 KiB/slot)
    uint64_t engram_hist_ptr;       // [kMaxBatch][3] int64 (24 B/slot)
    uint64_t slot_pos_ptr;          // [kMaxBatch] int32
    uint64_t dspark_ctx_ring_ptr;   // layer-major [kDsparkNumLayers=3][dspark_max_slots][128][512] bfloat (0 => skip)
    uint64_t dspark_ctx_pos_ptr;    // [dspark_max_slots] int32 (0 => skip)
    uint64_t idx_slabs[8];          // lo[4] + hi[4] (shift=17u)
    uint64_t kv_slabs[16];          // up to 16 KV slabs
    int32_t  src_tail_phys[4];      // per-src {L2,L8,L14,L20} source tail phys_page (<0 => skip)
    int32_t  dst_tail_phys[4];      // per-src {L2,L8,L14,L20} cloned dst tail phys_page (<0 => skip)
    uint32_t src_slot;
    uint32_t dst_slot;
    uint32_t seq_len;
    uint32_t idx_slab_shift;
    uint32_t idx_slab_mask;
    uint32_t kv_slab_shift;
    uint32_t kv_slab_mask;
    uint32_t n_idx_pages_cap;
    uint32_t n_kv_pages_cap;
    uint32_t dspark_max_slots;      // ctx_ring_buf slot stride (<= kMaxBatch)
    uint32_t dspark_ctx_slice_bytes;// 131,072 B (128 * 512 * 2 B per (layer, slot) slice)
    uint32_t copy_kv_tail;          // 1 => also copy disjoint KV tail page (tail_rows * 288 B)
    uint32_t _pad_cow;
};

kernel void v41_cow_fork_prologue(
    constant V41CowForkPrologueArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (a.src_slot >= kMaxBatch || a.dst_slot >= kMaxBatch || a.src_slot == a.dst_slot) return;
    if (tg_id >= 46u) return;

    if (tg_id < kNumLayers) {
        if (a.seq_len == 0u || a.win_ring_ptr == 0ULL) return;
        const uint32_t wlen = (a.seq_len < kWinSize) ? a.seq_len : kWinSize;
        const uint32_t wstart = a.seq_len - wlen;
        const uint32_t row_words = kWinRowBytes >> 2;
        device const uint32_t* wr = reinterpret_cast<device const uint32_t*>(a.win_ring_ptr);
        device uint32_t* wr_mut = reinterpret_cast<device uint32_t*>(a.win_ring_ptr);
        const uint64_t layer_src_base = (uint64_t(tg_id) * kMaxBatch + uint64_t(a.src_slot)) * kWinSize;
        const uint64_t layer_dst_base = (uint64_t(tg_id) * kMaxBatch + uint64_t(a.dst_slot)) * kWinSize;
        for (uint32_t j = 0u; j < wlen; ++j) {
            const uint32_t rslot = (wstart + j) & (kWinSize - 1u);
            device const uint32_t* src_row = wr + (layer_src_base + rslot) * row_words;
            device uint32_t* dst_row = wr_mut + (layer_dst_base + rslot) * row_words;
            for (uint32_t w = tid; w < row_words; w += 128u) {
                dst_row[w] = src_row[w];
            }
        }
        return;
    }

    if (tg_id < 44u) {
        const uint32_t src_idx = tg_id - 40u;
        const uint32_t ratio = (src_idx < 3u) ? 2u : 1u;
        const uint32_t comp_rows = a.seq_len / ratio;
        const uint32_t tail_rows = comp_rows & (kPageRows - 1u);
        const int32_t src_phys = a.src_tail_phys[src_idx];
        const int32_t dst_phys = a.dst_tail_phys[src_idx];
        if (tail_rows == 0u || src_phys < 0 || dst_phys < 0) return;

        if (a.idx_slab_shift < 32u &&
            uint32_t(src_phys) < a.n_idx_pages_cap &&
            uint32_t(dst_phys) < a.n_idx_pages_cap) {
            const uint32_t s_slb = (a.idx_slab_shift == 0u) ? 0u : (uint32_t(src_phys) >> a.idx_slab_shift);
            const uint32_t s_off = (a.idx_slab_shift == 0u) ? uint32_t(src_phys) : (uint32_t(src_phys) & a.idx_slab_mask);
            const uint32_t d_slb = (a.idx_slab_shift == 0u) ? 0u : (uint32_t(dst_phys) >> a.idx_slab_shift);
            const uint32_t d_off = (a.idx_slab_shift == 0u) ? uint32_t(dst_phys) : (uint32_t(dst_phys) & a.idx_slab_mask);
            if (s_slb < 8u && d_slb < 8u && a.idx_slabs[s_slb] != 0ULL && a.idx_slabs[d_slb] != 0ULL) {
                const uint32_t idx_words = tail_rows * (kIdxRowBytes >> 2);
                device const uint32_t* s_ptr = reinterpret_cast<device const uint32_t*>(a.idx_slabs[s_slb])
                                             + uint64_t(s_off) * kPageRows * (kIdxRowBytes >> 2);
                device uint32_t* d_ptr = reinterpret_cast<device uint32_t*>(a.idx_slabs[d_slb])
                                       + uint64_t(d_off) * kPageRows * (kIdxRowBytes >> 2);
                for (uint32_t w = tid; w < idx_words; w += 128u) {
                    d_ptr[w] = s_ptr[w];
                }
            }
        }

        if (a.copy_kv_tail != 0u && a.kv_slab_shift < 32u &&
            uint32_t(src_phys) < a.n_kv_pages_cap &&
            uint32_t(dst_phys) < a.n_kv_pages_cap) {
            const uint32_t s_slb = (a.kv_slab_shift == 0u) ? 0u : (uint32_t(src_phys) >> a.kv_slab_shift);
            const uint32_t s_off = (a.kv_slab_shift == 0u) ? uint32_t(src_phys) : (uint32_t(src_phys) & a.kv_slab_mask);
            const uint32_t d_slb = (a.kv_slab_shift == 0u) ? 0u : (uint32_t(dst_phys) >> a.kv_slab_shift);
            const uint32_t d_off = (a.kv_slab_shift == 0u) ? uint32_t(dst_phys) : (uint32_t(dst_phys) & a.kv_slab_mask);
            if (s_slb < 16u && d_slb < 16u && a.kv_slabs[s_slb] != 0ULL && a.kv_slabs[d_slb] != 0ULL) {
                const uint32_t kv_words = tail_rows * (kCompRowBytes >> 2);
                device const uint32_t* s_ptr = reinterpret_cast<device const uint32_t*>(a.kv_slabs[s_slb])
                                             + uint64_t(s_off) * kPageRows * (kCompRowBytes >> 2);
                device uint32_t* d_ptr = reinterpret_cast<device uint32_t*>(a.kv_slabs[d_slb])
                                       + uint64_t(d_off) * kPageRows * (kCompRowBytes >> 2);
                for (uint32_t w = tid; w < kv_words; w += 128u) {
                    d_ptr[w] = s_ptr[w];
                }
            }
        }
        return;
    }

    if (tg_id == 44u) {
        // UP6-P8 compacted partial_kv / partial_gate to 1 row per ratio-2 src layer ([max_slots][3][1][512]).
        const uint32_t part_floats = kNumRatio2SrcLayers * kHeadDim;
        const bool is_odd = ((a.seq_len & 1u) != 0u);
        if (a.partial_kv_ptr != 0ULL) {
            device float* pkv = reinterpret_cast<device float*>(a.partial_kv_ptr);
            device const float* src_kv = pkv + uint64_t(a.src_slot) * part_floats;
            device float* dst_kv = pkv + uint64_t(a.dst_slot) * part_floats;
            for (uint32_t i = tid; i < part_floats; i += 128u) {
                dst_kv[i] = is_odd ? src_kv[i] : 0.0f;
            }
        }
        if (a.partial_gate_ptr != 0ULL) {
            device float* pgt = reinterpret_cast<device float*>(a.partial_gate_ptr);
            device const float* src_gt = pgt + uint64_t(a.src_slot) * part_floats;
            device float* dst_gt = pgt + uint64_t(a.dst_slot) * part_floats;
            for (uint32_t i = tid; i < part_floats; i += 128u) {
                dst_gt[i] = is_odd ? src_gt[i] : 0.0f;
            }
        }
        return;
    }

    if (a.engram_hist_ptr != 0ULL && tid < kEngramHistoryDepth) {
        device int64_t* eh = reinterpret_cast<device int64_t*>(a.engram_hist_ptr);
        const uint64_t s_base = uint64_t(a.src_slot) * kEngramHistoryDepth;
        const uint64_t d_base = uint64_t(a.dst_slot) * kEngramHistoryDepth;
        eh[d_base + tid] = (a.seq_len == 0u) ? -1LL : eh[s_base + tid];
    }
    if (a.slot_pos_ptr != 0ULL && tid == 0u) {
        device int32_t* sp = reinterpret_cast<device int32_t*>(a.slot_pos_ptr);
        sp[a.dst_slot] = (a.seq_len > 0u) ? int32_t(a.seq_len - 1u) : -1;
    }
    if (a.dspark_ctx_pos_ptr != 0ULL && tid == 0u &&
        a.src_slot < a.dspark_max_slots && a.dst_slot < a.dspark_max_slots) {
        device int32_t* cp = reinterpret_cast<device int32_t*>(a.dspark_ctx_pos_ptr);
        cp[a.dst_slot] = (a.seq_len == 0u) ? 0 : cp[a.src_slot];
    }
    if (a.dspark_ctx_ring_ptr != 0ULL && a.dspark_ctx_slice_bytes > 0u &&
        a.src_slot < a.dspark_max_slots && a.dst_slot < a.dspark_max_slots) {
        const uint32_t slice_words = a.dspark_ctx_slice_bytes >> 2;
        const uint64_t layer_stride_words = uint64_t(a.dspark_max_slots) * uint64_t(slice_words);
        device uint32_t* cr = reinterpret_cast<device uint32_t*>(a.dspark_ctx_ring_ptr);
        for (uint32_t layer = 0u; layer < kDsparkNumLayers; ++layer) {
            const uint64_t l_base = uint64_t(layer) * layer_stride_words;
            device const uint32_t* src_r = cr + l_base + uint64_t(a.src_slot) * slice_words;
            device uint32_t* dst_r = cr + l_base + uint64_t(a.dst_slot) * slice_words;
            if (a.seq_len == 0u) {
                for (uint32_t w = tid; w < slice_words; w += 128u) {
                    dst_r[w] = 0u;
                }
            } else {
                for (uint32_t w = tid; w < slice_words; w += 128u) {
                    dst_r[w] = src_r[w];
                }
            }
        }
    }
}

// 13. UP4-P7: Custom Compute Scatter Kernel (max_slabs=8u, planar 16 B records)
kernel void v41_ssd_ring_scatter_pages(
    constant V41SsdRingScatterArgs& a [[buffer(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (tg_id >= a.num_records) return;
    if (a.ring_ptr == 0ULL || a.records_ptr == 0ULL || tg_size == 0u) return;

    const V41SsdScatterRecord rec =
        reinterpret_cast<device const V41SsdScatterRecord*>(a.records_ptr)[tg_id];
    if (rec.kv_src_idx >= kNumKvSrcLayers) return;

    const bool is_idx = (rec.flags & kUp4SsdScatterFlagIdx) != 0u;
    const uint32_t expected_row_bytes = is_idx ? kIdxRowBytes : kCompRowBytes;
    if (rec.row_bytes != expected_row_bytes) return;

    const uint64_t page_bytes = uint64_t(kPageRows) * uint64_t(expected_row_bytes);
    if ((rec.ring_byte_offset & 15u) != 0u) return;
    if (uint64_t(rec.ring_byte_offset) > a.ring_bytes) return;
    if (page_bytes > a.ring_bytes - uint64_t(rec.ring_byte_offset)) return;

    const uint32_t pages_cap = is_idx ? a.n_idx_pages_cap : a.n_kv_pages_cap;
    if (rec.dst_phys_page >= pages_cap) return;

    const uint32_t shift = (rec.slab_shift != 0u)
        ? uint32_t(rec.slab_shift)
        : (is_idx ? a.idx_slab_shift : a.kv_slab_shift);
    if (shift >= 32u) return;

    const uint32_t mask = (rec.slab_shift != 0u)
        ? ((1u << shift) - 1u)
        : (is_idx ? a.idx_slab_mask : a.kv_slab_mask);
    const uint32_t slab_id = (shift == 0u) ? 0u : (rec.dst_phys_page >> shift);
    const uint32_t in_slab = (shift == 0u) ? rec.dst_phys_page : (rec.dst_phys_page & mask);

    if (slab_id >= kUp4SsdScatterMaxSlabs) return;

    const uint64_t slab_base = is_idx ? a.idx_slabs[slab_id] : a.kv_slabs[slab_id];
    if (slab_base == 0ULL) return;

    const uint64_t dst_byte_off = uint64_t(in_slab) * page_bytes;
    device const uint4* src = reinterpret_cast<device const uint4*>(
        a.ring_ptr + uint64_t(rec.ring_byte_offset));
    device uint4* dst = reinterpret_cast<device uint4*>(slab_base + dst_byte_off);
    const uint32_t n_vec4 = uint32_t(page_bytes >> 4);
    for (uint32_t i = tid; i < n_vec4; i += tg_size) {
        dst[i] = src[i];
    }
}

// 14. UP5-P1: Post-merge captured_topk[3, 512, 512] Snapshot & Staged-Key Decoder
kernel void v41_p1_up5_snapshot_topk(
    constant Up5SnapshotTopkParams& a [[buffer(0)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]])
{
    if (a.tap_idx >= kUp5MaxCaptureTaps || a.out_captured_ptr == 0ULL) return;
    const uint copy_rows = min(a.eff_cap_rows, a.M_l);
    if (tg_id >= copy_rows) return;
    const uint row_out = a.dst_row_offset + tg_id;
    if (row_out >= kUp5VerifyStageCapM) return;

    device int32_t* dst = reinterpret_cast<device int32_t*>(a.out_captured_ptr)
                        + (ulong(a.tap_idx) * ulong(kUp5VerifyStageCapM) + ulong(row_out)) * 512ULL;

    const bool fill_neg_one = ((a.flags & 1u) != 0u) || (a.topk_in_ptr == 0ULL);
    const bool use_prefill_rows = ((a.flags & 8u) != 0u) && (a.prefill_rows_ptr != 0ULL);
    const uint src_r = use_prefill_rows
        ? reinterpret_cast<const device uint32_t*>(a.prefill_rows_ptr)[tg_id]
        : (a.src_row_offset + tg_id);

    if (fill_neg_one || src_r >= a.M_l) {
        for (uint i = tid; i < 512u; i += 256u) {
            dst[i] = -1;
        }
        return;
    }

    const device int32_t* src = reinterpret_cast<const device int32_t*>(a.topk_in_ptr)
                              + ulong(src_r) * 512ULL;
    const bool decode_staged = ((a.flags & 2u) != 0u);
    const bool has_tree_depth = ((a.flags & 4u) != 0u) && (a.tree_depth_ptr != 0ULL);

    uint seq_off = 0u;
    uint seq_len = a.R_uniform;
    uint start_pos = 0u;
    if (decode_staged) {
        uint seq_idx = 0u;
        if (a.seq_offsets_ptr != 0ULL && a.seq_lens_ptr != 0ULL && a.B > 0u) {
            const device uint32_t* so = reinterpret_cast<const device uint32_t*>(a.seq_offsets_ptr);
            const device uint32_t* sl = reinterpret_cast<const device uint32_t*>(a.seq_lens_ptr);
            for (uint s = 0u; s < a.B; ++s) {
                const uint off_s = so[s];
                const uint len_s = sl[s];
                if (src_r >= off_s && src_r < off_s + len_s) {
                    seq_idx = s;
                    seq_off = off_s;
                    seq_len = len_s;
                    break;
                }
            }
        } else if (a.R_uniform > 0u) {
            seq_idx = src_r / a.R_uniform;
            seq_off = seq_idx * a.R_uniform;
            seq_len = a.R_uniform;
        }
        if (a.slot_pos_ptr != 0ULL && a.active_slots_ptr != 0ULL && seq_idx < a.B) {
            const uint16_t slot = reinterpret_cast<const device uint16_t*>(a.active_slots_ptr)[seq_idx];
            const int32_t sp = reinterpret_cast<const device int32_t*>(a.slot_pos_ptr)[slot];
            start_pos = uint(max(0, sp + 1));
        }
    }

    threadgroup uint32_t tg_keys[512]; // 2,048 B TGMem
    threadgroup atomic_uint tg_saw_staged;
    if (tid == 0u) atomic_store_explicit(&tg_saw_staged, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool local_staged = false;
    for (uint i = tid; i < 512u; i += 256u) {
        int32_t v = src[i];
        if (v >= 0 && decode_staged && up5_is_staged_key(uint32_t(v))) {
            local_staged = true;
            const uint32_t r_cand = up5_staged_key_rcand(uint32_t(v));
            if (a.ratio == 0u || r_cand >= seq_len || r_cand >= kVerifyMaxTreeNodes) {
                v = -1;
            } else {
                const uint32_t d_c = has_tree_depth
                    ? uint32_t(reinterpret_cast<const device uint16_t*>(a.tree_depth_ptr)[seq_off + r_cand])
                    : r_cand;
                const uint32_t abs_p = start_pos + d_c;
                v = int32_t(abs_p / a.ratio);
            }
        }
        tg_keys[i] = (v < 0) ? 0xFFFFFFFFu : uint32_t(v);
    }
    if (local_staged) {
        atomic_store_explicit(&tg_saw_staged, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&tg_saw_staged, memory_order_relaxed) != 0u) {
        for (uint k = 2u; k <= 512u; k <<= 1u) {
            for (uint j = k >> 1u; j > 0u; j >>= 1u) {
                const uint idx0 = tid;
                const uint idx1 = tid + 256u;
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint i = (pass == 0u) ? idx0 : idx1;
                    const uint ixj = i ^ j;
                    if (ixj > i) {
                        const bool asc = ((i & k) == 0u);
                        const uint32_t a_v = tg_keys[i];
                        const uint32_t b_v = tg_keys[ixj];
                        if ((asc && a_v > b_v) || (!asc && a_v < b_v)) {
                            tg_keys[i] = b_v;
                            tg_keys[ixj] = a_v;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    for (uint i = tid; i < 512u; i += 256u) {
        const uint32_t kv = tg_keys[i];
        dst[i] = (kv == 0xFFFFFFFFu) ? -1 : int32_t(kv);
    }
}
