// SPDX-License-Identifier: MIT
// Pillar 8 Native Metal 4.1 Dispatcher Header:
//   - Live-Proven W0-P3v2 Pure-GPU mHC (simdgroup_matrix<float,8,8>, <=10.50 KiB SRAM, Split-D decode)
//   - Exact FP32 GPU Gate (0/4096 top-6 mismatch) + <15 us GPU Counting Sort & TileDesc Emission
//   - Native MultiSeqMeta Boundary-Isolated Prefill (NgramHash, FP32 Compressor, SWA-128 + win_ring guard, EmitMask)
//   - Adaptive Prefill Chunking (M=8192 uncontended / M=4096 default / SLOWeave 256..2048 when decoding)
//
// Single source of truth: includes canonical ../include/v41_metal41_abi.h directly (ZERO hand-mirrored structs!).

#pragma once

#include "../include/v41_metal41_abi.h"

// ============================================================================
// SHARED HOST / MSL 4.1 KERNEL PARAMETER BLOCKS (100% single-source-of-truth)
// ============================================================================

struct V41_ALIGNAS(16) P8MhcParams {
    uint32_t m_rows;           // M (prefill) or B (decode)
    uint32_t d_dim;            // 5120 (kDim)
    uint32_t n_tiles;          // d_dim / BD
    uint32_t sinkhorn_iters;   // 20 (kHcSinkhornIters)
    float    norm_eps;         // 1e-20f
    float    hc_eps;           // 1e-6f
    uint32_t flags;            // bit0=POST, bit1=NEED_X, bit2=DO_QUANT, bit3=SKIP_FINAL_POST
    uint32_t _pad0;
};
V41_STATIC_ASSERT(sizeof(P8MhcParams) == 32, "P8MhcParams must be 32 B");
V41_HOST_STATIC_ASSERT(alignof(P8MhcParams) == 16, "P8MhcParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8MhcParams>, "P8MhcParams standard-layout");

struct V41_ALIGNAS(16) P8GateParams {
    uint32_t m_rows;           // M (prefill) or B (decode)
    uint32_t d_dim;            // 5120 (kDim)
    uint32_t n_experts;        // 384 (kNumExperts)
    uint32_t topk;             // 6 (kTopK default) or 5 (TB-1 opt-in k=5 unnorm)
    uint32_t score_func;       // enum V41GateScoreFunc
    uint32_t norm_topk_prob;   // 1 if normalize top-k probabilities
    uint32_t has_vl_bias;      // 1 if image_mask + bias_vl active
    uint32_t norm_ref_topk;    // 0 => same as topk (Track A); > topk => normalize over top-norm_ref_topk before emitting top-topk (TB-1: topk=5, norm_ref_topk=6)
    float    gate_temp;        // divisor on raw logits
    float    route_scale;      // output weight multiplier
    float    norm_eps;         // 1e-20f
    float    _pad1;
};
V41_STATIC_ASSERT(sizeof(P8GateParams) == 48, "P8GateParams must be 48 B");
V41_STATIC_ASSERT(V41_OFFSETOF(P8GateParams, norm_ref_topk) == 28, "P8GateParams::norm_ref_topk must be at offset 28");
V41_HOST_STATIC_ASSERT(alignof(P8GateParams) == 16, "P8GateParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8GateParams>, "P8GateParams standard-layout");

struct V41_ALIGNAS(16) P8CountingSortParams {
    uint32_t num_routes;       // M * kTopK (up to 8192 * 6 = 49152)
    uint32_t num_experts;      // 384 (kNumExperts)
    uint32_t topk;             // 6 (kTopK)
    uint32_t max_tiles;        // Capacity of TileDesc output buffer
};
V41_STATIC_ASSERT(sizeof(P8CountingSortParams) == 16, "P8CountingSortParams must be 16 B");
V41_HOST_STATIC_ASSERT(alignof(P8CountingSortParams) == 16, "P8CountingSortParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8CountingSortParams>, "P8CountingSortParams standard-layout");

struct V41_ALIGNAS(16) P8MultiSeqNgramParams {
    uint32_t pad_id;           // Compressed pad token ID
    uint32_t vocab_size;       // 129280 (kVocabSize)
    uint32_t n_heads_total;    // 24 (kEngramTotalHeads)
    uint32_t has_image_mask;   // 1 if image_mask buffer is non-null
    uint32_t mults_stride;     // 0 = shared mults[4] (canonical engram.py), 4 = per-head head_mults[24*4]
    uint32_t _pad0;
    uint32_t max_slots;        // NP-10 runtime max_slots (0 => kMaxBatch)
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(P8MultiSeqNgramParams) == 32, "P8MultiSeqNgramParams must be 32 B");
V41_HOST_STATIC_ASSERT(alignof(P8MultiSeqNgramParams) == 16, "P8MultiSeqNgramParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8MultiSeqNgramParams>, "P8MultiSeqNgramParams standard-layout");

struct V41_ALIGNAS(16) P8MultiSeqCompParams {
    uint32_t head_dim;         // 512 (kHeadDim)
    uint32_t max_comp_rows;    // Stride of compressed rows per slot
    uint32_t kv_src_idx;       // 0..2 for ratio=2 layers {2, 8, 14}
    uint32_t ratio;            // 2
};
V41_STATIC_ASSERT(sizeof(P8MultiSeqCompParams) == 16, "P8MultiSeqCompParams must be 16 B");
V41_HOST_STATIC_ASSERT(alignof(P8MultiSeqCompParams) == 16, "P8MultiSeqCompParams align 16");

struct V41_ALIGNAS(16) P8MultiSeqSwaParams {
    uint32_t n_heads;          // e.g. 64 (or test width)
    uint32_t head_dim;         // e.g. 512 (or test width)
    uint32_t window_size;      // 128 (kWinSize)
    float    scale;            // 1.0f / sqrt(head_dim)
    uint32_t layer_idx;        // 0..39 for canonical win_ring[40][max_batch][128][528 B]
    uint32_t win_ring_fp8;     // 1 = canonical 528 B FP8 E4M3FN+UE8M0 win_ring, 0 = BF16 [max_batch][128][HD]
    union {
        uint32_t max_slots;    // NP-10 runtime max_slots (0 => kMaxBatch)
        uint32_t max_batch;    // UP-6 PR-ABI-UP6 alias (0 => kMaxBatch)
    };
    uint32_t _pad1;
};
V41_STATIC_ASSERT(sizeof(P8MultiSeqSwaParams) == 32, "P8MultiSeqSwaParams must be 32 B");
V41_HOST_STATIC_ASSERT(alignof(P8MultiSeqSwaParams) == 16, "P8MultiSeqSwaParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8MultiSeqSwaParams>, "P8MultiSeqSwaParams standard-layout");

// Function constant indices shared between host PSO builder and p8_mhc_gate_w0p3v2.metal
V41_CONSTEXPR uint32_t kP8FcPost     = 0u;
V41_CONSTEXPR uint32_t kP8FcBd       = 1u;
V41_CONSTEXPR uint32_t kP8FcRmStep   = 2u;
V41_CONSTEXPR uint32_t kP8FcUseFma   = 3u;
V41_CONSTEXPR uint32_t kP8FcNeedX    = 4u;
V41_CONSTEXPR uint32_t kP8FcDoQuant  = 5u;
V41_CONSTEXPR uint32_t kP8FcSplits   = 6u;
V41_CONSTEXPR uint32_t kP8FcRmDec    = 7u;
V41_CONSTEXPR uint32_t kP8FcGateRmDec = 8u;

V41_CONSTEXPR uint32_t kMhcFlagK2Int8G64Bf16 = (1u << 4); // UP3-P8 Mode B: fused g64+BF16 INT8 output in k2_prefill

// UP2-P5 canonical mhc_partial layout & sizing (zero false sharing, 3-slot NP-1 safe)
V41_CONSTEXPR uint32_t kMhcB1BarPsFloatOff     = 256u;      // byte 1024 (CL 8)
V41_CONSTEXPR uint32_t kMhcB1InvHFloatOff      = 288u;      // byte 1152 (CL 9)
V41_CONSTEXPR uint64_t kMhcPartialSlotMinBytes = 1114112ULL;// 1.0625 MiB (>= 1.05 MiB, 4 KiB aligned)
V41_CONSTEXPR uint64_t kMhcPartialMinBytes3Slot = 3ULL * kMhcPartialSlotMinBytes; // 3.1875 MiB
V41_CONSTEXPR uint32_t kMhcA2FnHsqFloatOff     = 16384u;    // byte 65,536 (64 KiB aligned)
V41_CONSTEXPR uint32_t kMhcA2BarCntFloatOff    = 276480u;   // byte 1,105,920 (CL 8640)
V41_CONSTEXPR uint32_t kMhcA2BarSenseFloatOff  = 276512u;   // byte 1,106,048 (CL 8641)
V41_CONSTEXPR uint32_t kMhcD4P3KSplits         = 4u;        // 24 * 4 = 96 TGs (spin-free, 1.00x hc_fn read)
V41_CONSTEXPR uint32_t kMhcD4P3FnFloatOff      = 1024u;     // byte 4,096 (inv_h[0..255] in [0..1024))

struct V41_ALIGNAS(16) P8MhcCaptureArgs {
    uint64_t dst_ptr;    // [num_rows, num_taps, kDim] BF16 (0ULL => disabled)
    uint32_t row_offset;
    uint32_t num_rows;
    uint32_t tap_idx;
    uint32_t num_taps;
    uint32_t _pad0;
    uint32_t _pad1;
};
V41_STATIC_ASSERT(sizeof(P8MhcCaptureArgs) == 32, "P8MhcCaptureArgs must be 32 B");
V41_HOST_STATIC_ASSERT(alignof(P8MhcCaptureArgs) == 16, "P8MhcCaptureArgs align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8MhcCaptureArgs>, "P8MhcCaptureArgs standard-layout");

struct V41_ALIGNAS(16) P8Mhc1PassArgs {
    uint64_t h_old_ptr;
    uint64_t sub_in_ptr;
    uint64_t pre_in_ptr;
    uint64_t post_in_ptr;
    uint64_t comb_in_ptr;
    uint64_t fn_ptr;
    uint64_t scale_ptr;
    uint64_t base_ptr;
    uint64_t norm_w_ptr;
    uint64_t h_new_ptr;
    uint64_t x_out_ptr;
    uint64_t xq_out_ptr;
    uint64_t pre_out_ptr;
    uint64_t post_out_ptr;
    uint64_t comb_out_ptr;
    uint64_t partial_ptr;
    uint32_t m_rows;
    uint32_t sinkhorn_iters;
    float    norm_eps;
    float    hc_eps;
    uint32_t flags;      // bit3=SKIP_FINAL_POST
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(P8Mhc1PassArgs) == 160, "P8Mhc1PassArgs must be 160 B");
V41_HOST_STATIC_ASSERT(alignof(P8Mhc1PassArgs) == 16, "P8Mhc1PassArgs align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P8Mhc1PassArgs>, "P8Mhc1PassArgs standard-layout");

struct V41_ALIGNAS(16) PA1Params {
    uint32_t m_rows;         // M
    uint32_t k_dim;          // wo_b K = 8192 (kOGroups * kOLoraRank)
    uint32_t n_dim;          // wo_b N = 5120 (kDim)
    uint32_t partial_stride; // 26 or 32
    uint32_t n_bins;         // 20 (4-nt persistent) or 80 (1-nt disjoint)
    uint32_t sinkhorn_iters; // 20 (kHcSinkhornIters)
    float    norm_eps;       // 1e-20f
    float    hc_eps;         // 1e-6f
    uint32_t flags;          // bit0=POST, bit1=NEED_X, bit2=DO_QUANT
    uint32_t _pad[3];
};
V41_STATIC_ASSERT(sizeof(PA1Params) == 48, "PA1Params must be 48 B");
V41_HOST_STATIC_ASSERT(alignof(PA1Params) == 16, "PA1Params align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<PA1Params>, "PA1Params standard-layout");

#ifndef __METAL_VERSION__

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace v41::p8 {

// UP2-P5 runtime-selectable mHC execution modes for cold-SLC Wave 0 A/B
enum class MhcB1Mode : uint32_t {
    kPadded20Tg   = 0u, // Default: cacheline-padded 20-TG (partial[288] CL 9)
    kSingleTg1024 = 1u, // Optional A/B A0: atomic-free 1-TG 1024T
};

enum class MhcM2To256Mode : uint32_t {
    kNp5Bd256Rm32     = 0u, // Default: NP-5 K1/K2 (BD=32/128/256)
    kA2a80TgBd64      = 1u, // Fixed A2a: 80-TG BD=64 1-pass (M=2..64)
    kA2b160TgBd32     = 2u, // Fixed A2b: 160-TG BD=32 1-pass (M=2..64)
    kD4P3SplitOverlap = 3u, // Fixed D4-P3: norm_only + 96-TG fn + sinkhorn (bypassed if ced_exact_invariance!)
};

// Selected W0-P3v2 execution regime for a given (M/B, layer, sublayer, skip_logits)
struct MhcRegime {
    uint32_t bd;                 // 32 (B<=64), 128 (B>64), 512 (<=2K), 256 (4K/8K)
    uint32_t rm_step;            // 32 or 64 (prefill); 1/32 (decode)
    uint32_t n_tiles;            // kDim / bd
    uint32_t decode_splits;      // 80 (B=1), 8 (B=2..64), 2 (B>64), 0 (prefill)
    bool     use_decode_k1_b1;   // true for B <= 16 decode path
    bool     use_splitd_k2;      // true for decode Split-D K2
    bool     post;               // false on L0_attn, L1_attn, L14_attn (3/80)
    bool     need_x;             // false on 32/80 sublayers that only consume xq
    bool     skip_final_post;    // true on L39 hc_post_ffn when skip_logits==true
    uint32_t rm_dec = 1u;        // UP1-P09: kMhcRmDec in {1, 2, 4, 8, 16} for decode K1 fn reuse
};

// Pure C++20 decode row-tile selectors (UP1-P09: 6x-16x fn/w_fp32 traffic cut at 0 extra GPR/TGMem)
inline constexpr uint32_t select_mhc_rm_dec(uint32_t m_or_b) noexcept {
    if (m_or_b <= 1u) return 1u;
    if (m_or_b == 2u) return 2u;
    if (m_or_b <= 4u) return 4u;
    if (m_or_b <= 8u) return 8u;
    return 16u;
}

inline constexpr uint32_t select_gate_rm_dec(uint32_t m_rows) noexcept {
    if (m_rows <= 4u) return 4u;
    if (m_rows <= 8u) return 8u;
    return 16u;
}

// UP2-P10: E=128 BF16 SK=1 Gate regime selector (pure C++20, unit-testable without GPU)
enum class GateE128Regime : uint32_t {
    kDecode          = 0u,
    kBf16Sk1Bm16Bn4  = 1u,
    kBf16Sk1Bm16Bn8  = 2u,
    kBf16Sk1Bm16Bn16 = 3u,
};

inline GateE128Regime select_e128_gate_regime(uint32_t m_rows, uint32_t n_experts) noexcept {
    (void)n_experts;
    if (m_rows <= 20u) return GateE128Regime::kDecode;
    if (m_rows <= 64u) return GateE128Regime::kBf16Sk1Bm16Bn4;
    if (m_rows <= 120u) return GateE128Regime::kBf16Sk1Bm16Bn8;
    return GateE128Regime::kBf16Sk1Bm16Bn16;
}

// Exact IEEE-754 RNE 3-slice Ozaki BF16 decomposition (UP1-P09 W0-2 challenger; 3 contiguous NT BF16 planes).
void split_fp32_to_ozaki3_bf16(const float* src, uint16_t* dst_3planes, size_t n) noexcept;

// Pure C++20 regime selectors (deterministic, unit-testable without GPU)
// NP-5 Better Wheel 1B: is_prefill && M in [65, 512] -> BD=512, RM=32 (2x TGs, 0-bit diff vs 512x64, -9.66 ms/80L @ M=192!)
// NP-5 CED Exact Invariance: ced_exact_invariance==true unifies BD=256 (N_TILES=20) across ALL M>=1!
MhcRegime select_mhc_regime(
    uint32_t m_or_b,
    bool     is_prefill,
    uint32_t layer_idx,
    bool     is_ffn,
    bool     skip_logits,
    bool     ced_exact_invariance = false) noexcept;

// Track B (TB-1) strictly opt-in unnormalized k=5 MoE top-K routing plan.
// Strictly OFF by default (0.000000% Track A drift when opt_in_moe_k5_unnorm==false).
// Default Track B scope (v3 RT1-D2-22): R=1 decode (!is_prefill) only.
// SpecDec R>=2 verify stacking is gated behind opt_in_moe_k5_specdec (W0-TB1-TAU).
struct MoeTopkRoutingPlan {
    uint32_t emit_topk;      // 6 (Track A default) or 5 (TB-1 active -> M_slots = M * 5)
    uint32_t norm_ref_topk;  // 0 (Track A default) or 6 (TB-1 unnormalized k=5 over k=6 mass)
    bool     tb1_active;
};

MoeTopkRoutingPlan resolve_moe_topk_routing(
    uint32_t base_topk,
    bool     is_prefill,
    bool     is_verify_req,
    bool     opt_in_moe_k5_unnorm,
    bool     opt_in_moe_k5_specdec) noexcept;

// Adaptive prefill chunking policy locked in v3 Pillar 8 (W0-M8192 PASS):
//   - decode_active == true                      -> SLOWeave 256..2048 (50..150 ms TPOT budget)
//   - !decode_active && active_kv <= 40 GiB      -> M = 8192 (uncontended cold prefill)
//   - active_kv > 40 GiB || multi_seq            -> M = 4096 (default)
uint32_t select_adaptive_prefill_chunk(
    bool     decode_active,
    uint64_t active_kv_bytes,
    uint32_t remaining_tokens,
    bool     multi_seq,
    double   tpot_budget_ms = 100.0,
    double   est_ms_per_tok = 0.38,
    bool     mode1_ready = false) noexcept;

// Populate canonical MultiSeqMeta (36,736 B from v41_metal41_abi.h) for heterogeneous sequences.
// Returns true on valid bounds, false if num_seqs > kMaxBatch or total_tokens > chunk_cap.
bool build_multiseq_meta(
    MultiSeqMeta&          out_meta,
    const uint32_t*        seq_lens,
    const int32_t*         seq_start_pos,
    const uint16_t*        slot_ids,
    const uint8_t*         emit_logit_mask,
    uint32_t               num_seqs,
    uint32_t               chunk_cap,
    bool                   skip_logits,
    bool                   has_image_tokens) noexcept;

#ifdef __OBJC__
class MhcGateMultiSeqDispatcher {
public:
    MhcGateMultiSeqDispatcher();
    ~MhcGateMultiSeqDispatcher();

    MhcGateMultiSeqDispatcher(const MhcGateMultiSeqDispatcher&) = delete;
    MhcGateMultiSeqDispatcher& operator=(const MhcGateMultiSeqDispatcher&) = delete;

    // Compiles p8_mhc_gate_w0p3v2.metal live under MTLLanguageVersion4_1 + MTLMathModeSafe
    // and pre-specializes all W0-P3v2 mHC, FP32 Gate, Counting Sort, and MultiSeqMeta PSOs.
    bool initialize(id<MTLDevice> device, const char* shader_path, std::string* err_out = nullptr);

    bool is_initialized() const noexcept { return initialized_; }
    uint32_t compiled_pso_count() const noexcept { return pso_count_; }

    // UP1-P09 W0-2 challenger switches (env: OMLX_V41_P8_OZAKI3=1, OMLX_V41_P8_SWA_WHEEL=b)
    bool ozaki3_mode() const noexcept { return ozaki3_mode_; }
    void set_ozaki3_mode(bool enabled) noexcept { ozaki3_mode_ = enabled; }
    bool swa_wheel_b() const noexcept { return swa_wheel_b_; }
    void set_swa_wheel_b(bool enabled) noexcept { swa_wheel_b_ = enabled; }

    // Pure-GPU W0-P3v2 mHC fused K1 + K2 dispatch (ZERO CPU/ANE CB splits!).
    bool encode_mhc_fused(
        id<MTLComputeCommandEncoder> enc,
        const MhcRegime&             regime,
        uint32_t                     m_or_b,
        id<MTLBuffer>                h_old,
        id<MTLBuffer>                sub_in,
        id<MTLBuffer>                post_in,
        id<MTLBuffer>                comb_in,
        id<MTLBuffer>                pre_in,
        id<MTLBuffer>                fn_w,
        id<MTLBuffer>                norm_w,
        id<MTLBuffer>                scale_w,
        id<MTLBuffer>                base_w,
        id<MTLBuffer>                h_new,
        id<MTLBuffer>                pre_bf16,
        id<MTLBuffer>                partial_buf,
        id<MTLBuffer>                pre_out,
        id<MTLBuffer>                post_out,
        id<MTLBuffer>                comb_out,
        id<MTLBuffer>                x_out,
        id<MTLBuffer>                xq_out,
        float                        norm_eps = 1e-20f,
        float                        hc_eps   = 1e-6f) const;

    // Standalone hc_post for L0_ffn / L13_ffn Engram boundaries (no-op if skip_final_post!).
    bool encode_mhc_post_only(
        id<MTLComputeCommandEncoder> enc,
        uint32_t                     m_or_b,
        bool                         skip_final_post,
        id<MTLBuffer>                h_old,
        id<MTLBuffer>                sub_in,
        id<MTLBuffer>                post_in,
        id<MTLBuffer>                comb_in,
        id<MTLBuffer>                h_new) const;

    // Direct GPU dispatch of p8_mhc_post_only with explicit P.flags (for shader-side P.flags & 8u verification).
    bool encode_mhc_post_only_raw_flags(
        id<MTLComputeCommandEncoder> enc,
        uint32_t                     m_or_b,
        uint32_t                     flags,
        id<MTLBuffer>                h_old,
        id<MTLBuffer>                sub_in,
        id<MTLBuffer>                post_in,
        id<MTLBuffer>                comb_in,
        id<MTLBuffer>                h_new) const;

    // Exact FP32/BF16 GPU Gate (logits + top-k + norm_topk_prob + route_scale).
    // When gate_weight_is_bf16==true, gate_weight_buf holds native BF16 [n_experts, d_dim] (0 bit diffs!).
    bool encode_gate_fp32(
        id<MTLComputeCommandEncoder> enc,
        const P8GateParams&          params,
        id<MTLBuffer>                x_bf16,
        id<MTLBuffer>                gate_weight_fp32,
        id<MTLBuffer>                gate_bias_fp32,
        id<MTLBuffer>                gate_bias_vl_fp32,
        id<MTLBuffer>                image_mask_u8,
        id<MTLBuffer>                logits_scratch_fp32,
        id<MTLBuffer>                out_topk_idx_i32,
        id<MTLBuffer>                out_topk_weights_fp32,
        bool                         gate_weight_is_bf16 = false) const;

    // <15 us Pure-GPU Counting Sort + TileDesc emission (384 experts).
    bool encode_counting_sort(
        id<MTLComputeCommandEncoder> enc,
        const P8CountingSortParams&  params,
        id<MTLBuffer>                flat_expert_ids_i32,
        id<MTLBuffer>                flat_weights_fp32,
        id<MTLBuffer>                expert_counts_u32,
        id<MTLBuffer>                expert_offsets_u32,
        id<MTLBuffer>                expert_cursors_u32,
        id<MTLBuffer>                sorted_order_i32,
        id<MTLBuffer>                inverse_order_i32,
        id<MTLBuffer>                sorted_expert_ids_i32,
        id<MTLBuffer>                sorted_tok_ids_i32,
        id<MTLBuffer>                sorted_weights_fp32,
        id<MTLBuffer>                tile_descs_buf,
        id<MTLBuffer>                tile_count_u32) const;

    // Native MultiSeqMeta Boundary-Isolated Prefill Kernels
    bool encode_multiseq_ngram_hash(
        id<MTLComputeCommandEncoder> enc,
        const P8MultiSeqNgramParams& params,
        uint32_t                     total_tokens,
        id<MTLBuffer>                tok_ids_i32,
        id<MTLBuffer>                img_mask_u8,
        id<MTLBuffer>                meta_buf,
        id<MTLBuffer>                engram_hist_i64,
        id<MTLBuffer>                token_map_u32,
        id<MTLBuffer>                head_mults_u64,
        id<MTLBuffer>                head_mods_u32,
        id<MTLBuffer>                head_offs_u32,
        id<MTLBuffer>                out_hashes_u32) const;

    bool encode_multiseq_update_engram_hist(
        id<MTLComputeCommandEncoder> enc,
        const P8MultiSeqNgramParams& params,
        uint32_t                     num_seqs,
        id<MTLBuffer>                tok_ids_i32,
        id<MTLBuffer>                img_mask_u8,
        id<MTLBuffer>                meta_buf,
        id<MTLBuffer>                token_map_u32,
        id<MTLBuffer>                engram_hist_i64) const;

    bool encode_multiseq_compressor_r2(
        id<MTLComputeCommandEncoder> enc,
        const P8MultiSeqCompParams&  params,
        uint32_t                     num_seqs,
        id<MTLBuffer>                kv_in_fp32,
        id<MTLBuffer>                gate_in_fp32,
        id<MTLBuffer>                meta_buf,
        id<MTLBuffer>                partial_kv_fp32,
        id<MTLBuffer>                partial_gate_fp32,
        id<MTLBuffer>                comp_kv_out_fp32) const;

    bool encode_multiseq_swa128_winring(
        id<MTLComputeCommandEncoder> enc,
        const P8MultiSeqSwaParams&   params,
        uint32_t                     total_tokens,
        id<MTLBuffer>                q_bf16,
        id<MTLBuffer>                kv_bf16,
        id<MTLBuffer>                meta_buf,
        id<MTLBuffer>                o_bf16,
        id<MTLBuffer>                win_ring_bf16) const;

    bool encode_multiseq_emit_last_tokens(
        id<MTLComputeCommandEncoder> enc,
        uint32_t                     num_seqs,
        uint32_t                     dim,
        id<MTLBuffer>                h_in_bf16,
        id<MTLBuffer>                meta_buf,
        id<MTLBuffer>                h_out_bf16,
        id<MTLBuffer>                out_seq_map_u32) const;

    // Native Metal 4.1 (MTL4ComputeCommandEncoder + MTL4ArgumentTable) single-CB encoders
    // with explicit MTL4VisibilityOptionDevice barriers between dependent stages!
    bool encode_mhc_fused_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const MhcRegime&              regime,
        uint32_t                      m_or_b,
        uint64_t                      h_io_addr,
        uint64_t                      sub_in_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      fn_w_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      scale_w_addr,
        uint64_t                      base_w_addr,
        uint64_t                      pre_bf16_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      post_out_addr,
        uint64_t                      comb_out_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      params_gpu_addr,
        uint32_t                      b1_fused_gen = 0u) const;

    // Split-overlap B=1 mHC: critical-path 20-TG norm + zero-atomic 96-TG fn GEMV + 1-TG Sinkhorn!
    bool encode_mhc_b1_norm_20tg_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const MhcRegime&              regime,
        uint64_t                      h_io_addr,
        uint64_t                      sub_in_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_mhc_b1_fn_gemv_96tg_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint64_t                      h_in_addr,
        uint64_t                      fn_w_addr,
        uint64_t                      partial_buf_addr) const;

    // 1-thread GPU prologue reset for B=1 fused mHC barrier counter (CL 20 = partial[640]).
    bool encode_mhc_b1_reset_bar_ps_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint64_t                      partial_buf_addr) const;

    bool encode_mhc_b1_sinkhorn_only_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint64_t                      scale_w_addr,
        uint64_t                      base_w_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      post_out_addr,
        uint64_t                      comb_out_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_stage_a_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_fp32_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      params_gpu_addr,
        bool                          gate_weight_is_bf16 = false) const;

    bool encode_gate_stage_b_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_fp32_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_fp32_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr,
        bool                          gate_weight_is_bf16 = false) const;

    // NP-5 Lock-Free Parallel F2b Gate A+B Fusion (1 dispatch, 0 internal barrier, -40b/40L paired w/ ShW13!)
    // Returns number of dispatches emitted (1 for F2b, 2 if fallback to 2-stage), or 0 on error.
    uint32_t encode_gate_f2b_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_fp32_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      done_counters_u32_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr,
        bool                          ced_exact_invariance = false) const;

    bool encode_counting_sort_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8CountingSortParams&   params,
        uint64_t                      flat_expert_ids_i32_addr,
        uint64_t                      flat_weights_fp32_addr,
        uint64_t                      expert_counts_u32_addr,
        uint64_t                      expert_offsets_u32_addr,
        uint64_t                      expert_cursors_u32_addr,
        uint64_t                      sorted_order_i32_addr,
        uint64_t                      inverse_order_i32_addr,
        uint64_t                      sorted_expert_ids_i32_addr,
        uint64_t                      sorted_tok_ids_i32_addr,
        uint64_t                      sorted_weights_fp32_addr,
        uint64_t                      tile_descs_buf_addr,
        uint64_t                      tile_count_u32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_mhc_post_only_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      m_or_b,
        bool                          skip_final_post,
        uint64_t                      h_io_addr,
        uint64_t                      sub_in_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_multiseq_compressor_r2_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8MultiSeqCompParams&   params,
        uint32_t                      num_seqs,
        uint64_t                      kv_in_fp32_addr,
        uint64_t                      gate_in_fp32_addr,
        uint64_t                      meta_buf_addr,
        uint64_t                      partial_kv_fp32_addr,
        uint64_t                      partial_gate_fp32_addr,
        uint64_t                      comp_kv_out_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_multiseq_ngram_hash_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8MultiSeqNgramParams&  params,
        uint32_t                      total_tokens,
        uint64_t                      tok_ids_i32_addr,
        uint64_t                      img_mask_u8_addr,
        uint64_t                      meta_buf_addr,
        uint64_t                      engram_hist_i64_addr,
        uint64_t                      token_map_u32_addr,
        uint64_t                      head_mults_u64_addr,
        uint64_t                      head_mods_u32_addr,
        uint64_t                      head_offs_u32_addr,
        uint64_t                      out_hashes_u32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_multiseq_update_engram_hist_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      num_seqs,
        uint64_t                      tok_ids_i32_addr,
        uint64_t                      img_mask_u8_addr,
        uint64_t                      meta_buf_addr,
        uint64_t                      token_map_u32_addr,
        uint64_t                      engram_hist_i64_addr,
        uint64_t                      params_gpu_addr) const;

    // ------------------------------------------------------------------------
    // Restored UP1-P09 / UP2-P1,P2,P5,P10 / UP3-P8,P9 fast-path encoders
    // ------------------------------------------------------------------------

    // UP1-P09: Explicit 3-slice Ozaki BF16 challenger encoders (3 contiguous NT planes).
    bool encode_mhc_fused_oz3(
        id<MTLComputeCommandEncoder> enc,
        const MhcRegime&             regime,
        uint32_t                     m_or_b,
        id<MTLBuffer>                h_old,
        id<MTLBuffer>                sub_in,
        id<MTLBuffer>                post_in,
        id<MTLBuffer>                comb_in,
        id<MTLBuffer>                pre_in,
        id<MTLBuffer>                fn_oz3,
        id<MTLBuffer>                norm_w,
        id<MTLBuffer>                scale_w,
        id<MTLBuffer>                base_w,
        id<MTLBuffer>                h_new,
        id<MTLBuffer>                pre_bf16,
        id<MTLBuffer>                partial_buf,
        id<MTLBuffer>                pre_out,
        id<MTLBuffer>                post_out,
        id<MTLBuffer>                comb_out,
        id<MTLBuffer>                x_out,
        id<MTLBuffer>                xq_out,
        float                        norm_eps = 1e-20f,
        float                        hc_eps   = 1e-6f) const;

    bool encode_gate_fp32_oz3(
        id<MTLComputeCommandEncoder> enc,
        const P8GateParams&          params,
        id<MTLBuffer>                x_bf16,
        id<MTLBuffer>                w_oz3,
        id<MTLBuffer>                gate_bias_fp32,
        id<MTLBuffer>                gate_bias_vl_fp32,
        id<MTLBuffer>                image_mask_u8,
        id<MTLBuffer>                logits_scratch_fp32,
        id<MTLBuffer>                out_topk_idx_i32,
        id<MTLBuffer>                out_topk_weights_fp32) const;

    bool encode_mhc_fused_oz3_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const MhcRegime&              regime,
        uint32_t                      m_or_b,
        uint64_t                      h_old_addr,
        uint64_t                      sub_in_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      fn_oz3_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      scale_w_addr,
        uint64_t                      base_w_addr,
        uint64_t                      h_new_addr,
        uint64_t                      pre_bf16_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      post_out_addr,
        uint64_t                      comb_out_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_stage_a_oz3_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      w_oz3_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_fp32_oz3_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      w_oz3_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    // UP2-P1 / UP2-P10: Native BF16 Router Gate (NAX / rm4 / rm8 / SK1-BN4,8,16 / fused A+B).
    bool encode_gate_bf16(
        id<MTLComputeCommandEncoder> enc,
        const P8GateParams&          params,
        id<MTLBuffer>                x_bf16,
        id<MTLBuffer>                gate_weight_bf16,
        id<MTLBuffer>                gate_bias_fp32,
        id<MTLBuffer>                gate_bias_vl_fp32,
        id<MTLBuffer>                image_mask_u8,
        id<MTLBuffer>                logits_scratch_fp32,
        id<MTLBuffer>                out_topk_idx_i32,
        id<MTLBuffer>                out_topk_weights_fp32) const;

    bool encode_gate_bf16_stage_a_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_bf16_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_bf16_e128_stage_a_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_bf16_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_ab_bf16_fused_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_bf16_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      done_cnt_layer_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_bf16_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_bf16_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_gate_bf16_e128_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const P8GateParams&           params,
        uint64_t                      x_bf16_addr,
        uint64_t                      gate_weight_bf16_addr,
        uint64_t                      gate_bias_fp32_addr,
        uint64_t                      gate_bias_vl_fp32_addr,
        uint64_t                      image_mask_u8_addr,
        uint64_t                      logits_scratch_fp32_addr,
        uint64_t                      out_topk_idx_i32_addr,
        uint64_t                      out_topk_weights_fp32_addr,
        uint64_t                      params_gpu_addr) const;

    // UP2-P2: Fused 1-SG/row GateB + direct_m16_build (512 thr, <= 4,768 B TGMem, 0 device bars)
    bool encode_gateb_direct_m16_1sg_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint64_t                      p3_dispatch_args_gpu_addr,
        uint64_t                      fused_gateb_args_gpu_addr,
        bool                          is_mtp) const;

    // UP2-P5: A0 1-TG 1024-thr B=1 mHC norm+AQ, A2a/A2b 1-pass persistent, D4-P3 split-overlap batched
    bool encode_mhc_b1_norm_1tg_1024_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const MhcRegime&              regime,
        uint64_t                      h_old_addr,
        uint64_t                      sub_in_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      h_new_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      params_gpu_addr,
        bool                          capture_active = false,
        uint64_t                      capture_args_addr = 0ULL) const;

    bool encode_mhc_1pass_a2_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        bool                          use_a2b_160tg,
        bool                          post,
        bool                          need_x,
        bool                          do_quant,
        uint64_t                      args_gpu_addr,
        uint64_t                      bar_buf_addr,
        bool                          capture_active = false,
        uint64_t                      capture_args_addr = 0ULL) const;

    bool encode_mhc_d4p3_norm_only_batched_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const MhcRegime&              regime,
        uint32_t                      m_rows,
        uint64_t                      h_old_addr,
        uint64_t                      sub_in_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      h_new_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      params_gpu_addr,
        bool                          capture_active = false,
        uint64_t                      capture_args_addr = 0ULL) const;

    bool encode_mhc_d4p3_fn_gemm_batched_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      m_rows,
        uint64_t                      h_in_addr,
        uint64_t                      fn_w_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_mhc_d4p3_sinkhorn_batched_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      m_rows,
        uint64_t                      scale_w_addr,
        uint64_t                      base_w_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      post_out_addr,
        uint64_t                      comb_out_addr,
        uint64_t                      params_gpu_addr) const;

    // UP3-P8 Mode B: fused g64+BF16 INT8 Stage A inside k2_prefill
    bool encode_mhc_k2_prefill_g64bf16_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        const MhcRegime&              regime,
        uint32_t                      m_rows,
        uint64_t                      partial_buf_addr,
        uint64_t                      pre_bf16_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      scale_w_addr,
        uint64_t                      base_w_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      post_out_addr,
        uint64_t                      comb_out_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      x_i8_out_addr,
        uint64_t                      x_sc_out_addr,
        uint64_t                      params_gpu_addr,
        uint32_t                      params_flags = kMhcFlagK2Int8G64Bf16) const;

    // UP3-P9 (RT2-D3-15): P-A1-slim (16.00 KiB static TGMem, 2 TGs/core, deterministic 20/80-bin Kahan)
    bool encode_pa1_slim_20bin_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      m_rows,
        uint64_t                      woa_out_addr,
        uint64_t                      wob_w_addr,
        uint64_t                      wob_s2d_addr,
        uint64_t                      h_old_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      fn_w_addr,
        uint64_t                      h_new_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_pa1_slim_80bin_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      m_rows,
        uint64_t                      woa_out_addr,
        uint64_t                      wob_w_addr,
        uint64_t                      wob_s2d_addr,
        uint64_t                      h_old_addr,
        uint64_t                      post_in_addr,
        uint64_t                      comb_in_addr,
        uint64_t                      pre_in_addr,
        uint64_t                      fn_w_addr,
        uint64_t                      h_new_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      partial_buf_addr,
        uint64_t                      params_gpu_addr) const;

    bool encode_mhc_k2_prefill_nbins_mtl4(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable>         arg_table,
        uint32_t                      m_rows,
        uint64_t                      partial_buf_addr,
        uint64_t                      pre_bf16_addr,
        uint64_t                      norm_w_addr,
        uint64_t                      scale_w_addr,
        uint64_t                      base_w_addr,
        uint64_t                      pre_out_addr,
        uint64_t                      post_out_addr,
        uint64_t                      comb_out_addr,
        uint64_t                      x_out_addr,
        uint64_t                      xq_out_addr,
        uint64_t                      params_gpu_addr) const;

private:
    struct Impl;
    Impl*    impl_        = nullptr;
    bool     initialized_ = false;
    bool     ozaki3_mode_ = false;
    bool     swa_wheel_b_ = false;
    uint32_t pso_count_   = 0;
};
#endif // __OBJC__

} // namespace v41::p8

// C-ABI entry points for live verification & Python ctypes / Pillar 1 bridge
extern "C" {

// Compile p8_mhc_gate_w0p3v2.metal live on system default Metal device under MTLLanguageVersion4_1 + MTLMathModeSafe.
// Returns 0 on success (writes compiled PSO count to *out_pso_count), non-zero on failure.
int v41_p8_compile_verify_live(const char* shader_path, uint32_t* out_pso_count, char* err_buf, size_t err_buf_len);

// Execute live Metal 4.1 MultiSeqMeta 16-sequence heterogeneous parity test on GPU.
// Writes mismatch counts / max_abs_err to outputs. Returns 0 on success.
int v41_p8_run_multiseq_parity_live(
    const char* shader_path,
    uint64_t*   out_ngram_mm,
    uint64_t*   out_hist_mm,
    double*     out_comp_err,
    double*     out_pkv_err,
    double*     out_pg_err,
    uint64_t*   out_swa_mm,
    uint64_t*   out_ring_mm,
    uint64_t*   out_emit_mm);

// Execute live Metal 4.1 FP32 Gate + <15 us GPU Counting Sort benchmark & parity test on GPU.
int v41_p8_run_gate_csort_live(
    const char* shader_path,
    uint32_t    m_rows,
    uint32_t*   out_top6_mismatches,
    double*     out_weight_max_err,
    uint32_t*   out_csort_mismatches,
    double*     out_csort_median_us,
    double*     out_gate_median_ms);

// Execute live Metal 4.1 W0-P3v2 mHC benchmark & full element-by-element parity test (2K / 4K / 8K + -0.0f check).
int v41_p8_run_mhc_live(
    const char* shader_path,
    uint32_t    m_rows,
    uint32_t*   out_neg0_ok,
    uint32_t*   out_h_exact,
    double*     out_pre_max_err,
    double*     out_post_max_err,
    double*     out_comb_max_err,
    double*     out_xq_exact_pct,
    double*     out_real_mix_80l_ms);

// Execute live Metal 4.1 verification of P.flags & 8u (skip_final_post) across ALL 4 fused mHC kernels
// (p8_mhc_k1_sgmm, p8_mhc_k2_prefill, p8_mhc_k1_decode_b1, p8_mhc_k2_decode_splitd) + GPU-dispatched p8_mhc_post_only.
// Verifies dead L39 pre_out/post_out/comb_out are genuinely untouched while h_new/x_out/xq_out stay bit-exact!
int v41_p8_run_mhc_skip_final_post_live(
    const char* shader_path,
    uint32_t*   out_prefill_skip_ok,
    uint32_t*   out_decode_skip_ok,
    uint32_t*   out_post_only_skip_ok);

// Execute live Metal 4.1 chunked MultiSeqMeta (start_pos > 0) win_ring prior-chunk read verification
// for BOTH BF16 layout and raw-BF16->canonical win_ring[40][256][128][528 B] FP8 E4M3FN+UE8M0 layout
// (quantized inside the GPU kernel!), plus bit-63-set signed int64 floor-mod NgramHash parity,
// plus gate_temp == 0.0f NaN/Inf safety check.
int v41_p8_run_multiseq_chunked_winring_live(
    const char* shader_path,
    uint64_t*   out_chunked_bf16_swa_mm,
    uint64_t*   out_chunked_fp8_swa_mm,
    uint64_t*   out_fp8_ring_byte_mm,
    uint64_t*   out_signed_ngram_mm,
    uint32_t*   out_gate_temp0_ok);

// Query selected mHC regime for Option 3B Split-D verification (M<=64 uses BD=32 Split-D even when is_prefill=1).
void v41_p8_query_mhc_regime(
    uint32_t  m_or_b,
    uint32_t  is_prefill,
    uint32_t  layer_idx,
    uint32_t  is_ffn,
    uint32_t  skip_logits,
    uint32_t* out_bd,
    uint32_t* out_rm_step,
    uint32_t* out_decode_splits,
    uint32_t* out_use_splitd_k2,
    uint32_t* out_use_decode_k1_b1);

} // extern "C"

#endif // !__METAL_VERSION__
