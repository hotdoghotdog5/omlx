#ifndef V41_UP5_DFLY2_ABI_H
#define V41_UP5_DFLY2_ABI_H

// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P1: Additive Native Metal 4.1 DFlash2 / DFly2 ABI Header
// Zero-edit coexistence with frozen v41_metal41_abi.h (R8 / CI Gate 3 compliant).
//
// Compilers:
//   - C++20: clang++ -std=c++20 -Wall -Wextra -Werror
//   - MSL 4.1: metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror
//
// Provenance:
//   - PILLARS_LOCKED_20261225T180000Z_up5-dflash2-dfly2-tau8_v3.md (UP5-P1)
//   - RT2-D3/probes/rt2_d3_static_metal41_probe.metal (SHA-256 2af35216...)
//   - RT2-D4-11 (kUp5StagedKeyTag 0x40000000u | r_cand decode)
//   - RT2-D1-18 (CED_PARTIAL win_ring[20] stale guard)

#pragma once

#include "v41_metal41_abi.h"
#include "v41_ocp_mx_common.h"

// ============================================================================
// 1. UP-5 CONSTANTS, FLAGS, & ENUMS
// ============================================================================

// Explicit p8 shader flag constant (NEVER pass V41MhcFlags::kMhcSkipFinalPost = 16u!).
// CRITICAL (RT2-D3-04): ONLY valid on the separate post-L2 final_norm call!
// NEVER pass kUp5P8FlagSkipFinalPost on l=2 mHC_ffn (destroys fp/fo/fc!),
// p8_mhc_post_only, or b1_norm_20tg!
V41_CONSTEXPR uint32_t kUp5P8FlagSkipFinalPost      = 8u;
V41_CONSTEXPR uint32_t kUp5P8FlagPost               = 1u;
V41_CONSTEXPR uint32_t kUp5P8FlagNeedX              = 2u;
V41_CONSTEXPR uint32_t kUp5P8FlagDoQuant            = 4u;

#ifndef V41_UP5_CONF_LOGITS_MAX_K_DEFINED
#define V41_UP5_CONF_LOGITS_MAX_K_DEFINED
V41_CONSTEXPR uint32_t kUp5ConfLogitsMaxK           = 32u;
#endif
V41_CONSTEXPR uint32_t kUp5MaxCaptureTaps           = 3u;
V41_CONSTEXPR uint32_t kUp5VerifyStageCapM          = 512u;
V41_CONSTEXPR uint32_t kUp5Dfly2LegacyMaxW          = 16u;  // DFly2-B6 Mode 2A guard: W >= 17 crashes
V41_CONSTEXPR uint32_t kUp5Dfly2NumLayers           = 3u;
V41_CONSTEXPR uint32_t kUp5Dfly2NumHeads            = 64u;
V41_CONSTEXPR uint32_t kUp5Dfly2HeadDim             = 512u;
V41_CONSTEXPR uint32_t kUp5Dfly2BlockGateInDim      = 10240u; // 2 * kDim
V41_CONSTEXPR uint32_t kUp5Dfly2Aff8GroupSize       = 64u;
V41_CONSTEXPR uint32_t kUp5Dfly2DenseMatrixCount    = 33u;  // 3 * 8 + 9 global dense matrices
V41_CONSTEXPR uint32_t kUp5Dfly2WaveMaxChunkRows    = 512u; // 2x512 wave-chunking when B*W > 512
V41_CONSTEXPR uint32_t kUp5CtxBf16BytesPerSeq       = 655360u; // (512 + 128) * 512 * 2 B = 0.625 MiB/seq

// RT2-D4-11: Non-negative staged candidate key tag inside idx_topk / captured_topk
V41_CONSTEXPR uint32_t kUp5StagedKeyTag             = 0x40000000u;
V41_CONSTEXPR uint32_t kUp5StagedKeyMask            = 0xC0000000u;
V41_CONSTEXPR uint32_t kUp5StagedKeyPayloadMask     = 0x3FFFFFFFu;

// Up5Dfly2WeightPtrsV2::flags bits
V41_CONSTEXPR uint32_t kUp5FlagRope160k             = (1u << 0); // Use 160K/65536/16 YaRN RoPE
V41_CONSTEXPR uint32_t kUp5FlagCausalBlk            = (1u << 1); // Causal block attention mask
V41_CONSTEXPR uint32_t kUp5FlagTree                 = (1u << 2); // Tree draft / verify mask active
V41_CONSTEXPR uint32_t kUp5FlagDsparkFbOk           = (1u << 3); // DSpark 3-tap fallback valid (cap_taps >= 3)
V41_CONSTEXPR uint32_t kUp5FlagNoActQuantW8A16      = (1u << 4); // Wave 1 Aff8 g64 W8A16 (NO act_quant!)
V41_CONSTEXPR uint32_t kUp5FlagELowrankActive       = (1u << 5); // LiLiCorr E_lowrank [129280,256] resident
V41_CONSTEXPR uint32_t kUp5FlagWave1PtqAff8         = (1u << 6); // Wave 1 33/33 Aff8 PTQ marker

// Exact DFly2 B2_14S2 vs dynamic C4 constants (RT2-D3-15 verified)
V41_CONSTEXPR uint32_t kUp5B2MinBase                = 2u;
V41_CONSTEXPR uint32_t kUp5B2MaxBase                = 235u;
V41_CONSTEXPR uint32_t kUp5C4MaxSpan                = 16u;
#ifndef __METAL_VERSION__
inline constexpr uint64_t kUp5Set12MaxBytes           = 23ULL << 30;
inline constexpr uint64_t kUp5Global32GMinAvailBytes  = 32ULL << 30;
inline constexpr uint64_t kUp5Wave1Aff8ExtraBytes     = 49545216ULL;  // 47.250 MiB vs 2D MXFP8
inline constexpr uint64_t kUp5ELowrankAlignedBytes    = 35176448ULL;  // 33.5469 MiB (16 KiB aligned)
inline constexpr uint64_t kUp5Wave2BaseAvailBytes     = 34458394624ULL; // ~32.092 GiB (Huff8+MX2D raw)
inline constexpr uint64_t kUp5Wave2Pad24MBytes        = 24ULL << 20;
inline constexpr double   kUp5B2BreakEvenAdvPct       = 8.9802;
inline constexpr double   kUp5B2BreakEvenIidPct       = 8.9824;
inline constexpr double   kUp5B2BreakEvenClustPct     = 12.4988;
inline constexpr double   kUp5B2EscapeGatePct         = 0.1;
#endif

enum Up5QuantMode : uint32_t {
    kUp5Quant2DMxfp8 = 0u,
    kUp5QuantAff8G64 = 1u,
    kUp5QuantBf16    = 2u,
    kUp5QuantQatMxfp4 = 3u,
};

// Binding UP-5 DFlash2 / DFly2 execution modes
enum Up5Dfly2Mode : uint32_t {
    kUp5Dfly2Mode1AParallel               = 0u, // Mode 1A: Parallel DFlash2/DFly2
    kUp5Dfly2Mode1BDLoop                  = 1u, // Mode 1B: D-Loop 2-pass reuse
    kUp5Dfly2Mode1CPostHeadC3Star         = 2u, // Mode 1C: c3* (Par-AC + e_rank=256 LC r=128)
    kUp5Dfly2Mode1CPostHeadDFly21LC       = 3u, // Mode 1C: DFly2.1 LC r=128
    kUp5Dfly2Mode1CPostHeadLiLiCorr       = 4u, // Mode 1C: LiLiCorr E_lowrank
    kUp5Dfly2Mode1CPostHeadDblastK4       = 5u, // Mode 1C: Fused online-LSE full-vocab DBLAST K=4
    kUp5Dfly2Mode2ALegacyAff8HC           = 6u, // Mode 2A: Legacy Aff8 HC (W <= 16 guard)
    kUp5Dfly2Mode1CPostHeadDblastShortlist = 7u, // Mode 1C: DBLAST-SL (T=0 or alpha_eff >= 1.30 ONLY)
};

// ============================================================================
// 2. ADDITIVE SET-12 & SET-24 ABI STRUCTS (0 EDITS TO v41_metal41_abi.h)
// ============================================================================

struct V41_ALIGNAS(128) Up5Dfly2WeightPtrsV2 {
    uint64_t dfly2_layers_ptr;             //   0: [n_layers] LayerWeightPtrs (reuses frozen ABI struct verbatim)
    uint64_t eh_proj_w;                    //   8
    uint64_t eh_proj_s;                    //  16
    uint64_t eh_proj_b;                    //  24: Aff8 g64 bias (0 when 2D MXFP8)
    uint64_t enorm_w;                      //  32: [5120] BF16
    uint64_t hnorm_w;                      //  40: [5120] BF16
    uint64_t mtp_gate_w;                   //  48: [5120] BF16
    uint64_t final_norm_w;                 //  56: [5120] BF16
    uint64_t hc_gate_w;                    //  64
    uint64_t hc_gate_s;                    //  72
    uint64_t hc_gate_b;                    //  80
    uint64_t hc_up_w;                      //  88
    uint64_t hc_up_s;                      //  96
    uint64_t hc_up_b;                      // 104
    uint64_t hc_down_w;                    // 112
    uint64_t hc_down_s;                    // 120
    uint64_t hc_down_b;                    // 128
    uint64_t hc_hnorm_w;                   // 136
    uint64_t hc_enorm_w;                   // 144
    uint64_t ac_q_in_w;                    // 152
    uint64_t ac_q_in_s;                    // 160
    uint64_t ac_q_in_b;                    // 168
    uint64_t ac_kv_in_w;                   // 176
    uint64_t ac_kv_in_s;                   // 184
    uint64_t ac_kv_in_b;                   // 192
    uint64_t ac_wqb_w;                     // 200
    uint64_t ac_wqb_s;                     // 208
    uint64_t ac_wqb_b;                     // 216
    uint64_t ac_woa_w;                     // 224
    uint64_t ac_woa_s;                     // 232
    uint64_t ac_woa_b;                     // 240
    uint64_t ac_wob_w;                     // 248
    uint64_t ac_wob_s;                     // 256
    uint64_t ac_wob_b;                     // 264
    uint64_t ac_block_gate_bf16;           // 272: [64, 10240] BF16 (bias=False; dedicated BF16 GEMV)
    uint64_t ac_block_rel_bias_f32;        // 280: [64, max_block_slots] FP32
    uint64_t ac_block_gate_bias_f32;       // 288: [64, max_block_slots] FP32
    uint64_t ac_attn_sink_f32;             // 296: [64] FP32
    uint64_t ac_block_sink_f32;            // 304: [64] FP32
    uint64_t ac_q_norm_bf16;               // 312: [1280] BF16
    uint64_t ac_kv_norm_bf16;              // 320: [512] BF16
    uint64_t layer_aff8_b_ptrs[3][4];      // 328..423: [L0..L2][wq_a, wkv, wq_b, wo_b] Aff8 g64 bias ptrs
    uint64_t layer_aff8_extra_b_ptrs[3][4];// 424..519: [L0..L2][wo_a, shared.w1, shared.w2, shared.w3] (33/33 Aff8!)
    uint64_t e_lowrank_w;                  // 520: LiLiCorr / c3* [129280, 256] Q8 g64
    uint64_t e_lowrank_s;                  // 528
    uint64_t e_lowrank_b;                  // 536
    uint64_t post_head_u_w;                // 544: DBLAST / DFly2.1 U factor
    uint64_t post_head_u_s;                // 552
    uint64_t post_head_mix_w;              // 560: DBLAST mix / DFly2.1 gate+up
    uint64_t post_head_mix_s;              // 568
    uint64_t dspark_fallback_weights_ptr;  // 576: guarded by flags bit3 & cap_taps >= 3
    uint64_t global_quant_modes;           // 584: 2 bits/tensor (Up5QuantMode)
    uint32_t layer_quant_modes[3];         // 592..603: 2 bits/tensor per layer
    uint32_t has_vl_bias_mask;             // 604: 0u when DFly2 bias_vl == 0.0
    uint32_t dfly2_mode;                   // 608: enum Up5Dfly2Mode
    uint32_t n_layers;                     // 612
    uint32_t block_size;                   // 616
    uint32_t max_block_slots;              // 620
    uint32_t mask_token_id;                // 624
    uint32_t acorr_source_layer;           // 628: 2u
    uint32_t kv_source_layer;              // 632: 20u
    uint32_t cap_taps;                     // 636: 0/1/3
    uint32_t flags;                        // 640: kUp5Flag*
    uint32_t post_head_quant_modes;        // 644
    float    routed_scaling_factor;        // 648: 1.5f
    float    swiglu_limit_moe;             // 652: 10.0f
    float    swiglu_limit_hc;              // 656: 0.0f (unclamped when <= 0.0f!)
    float    norm_eps;                     // 660: 1e-20f
    float    hc_eps;                       // 664: 1e-6f
    uint32_t target_kv_layers[4];          // 668..683: {28,32,36,0}
    uint32_t target_idx_layers[4];         // 684..699: {28,32,36,0}
    uint32_t b2_scale_base_w13[4];         // 700..715: {119,119,119,0}
    uint32_t b2_scale_base_w2[4];          // 716..731: {119,119,119,0}
    uint32_t _pad[9];                      // 732..767
};
V41_STATIC_ASSERT(sizeof(Up5Dfly2WeightPtrsV2) == 768u, "Up5Dfly2WeightPtrsV2 must be 768 B");
V41_STATIC_ASSERT(alignof(Up5Dfly2WeightPtrsV2) == 128u, "Up5Dfly2WeightPtrsV2 must be 128-B aligned");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<Up5Dfly2WeightPtrsV2>, "Up5Dfly2WeightPtrsV2 standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, layer_aff8_b_ptrs) == 328u, "layer_aff8_b_ptrs offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, layer_aff8_extra_b_ptrs) == 424u, "extra aff8 bias offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, global_quant_modes) == 584u, "quant modes offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, dfly2_mode) == 608u, "dfly2_mode offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, flags) == 640u, "flags offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, b2_scale_base_w13) == 700u, "b2_scale_base_w13 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2WeightPtrsV2, _pad) == 732u, "zero implicit padding");

// Mutable Set-24 per-step pointers (ALWAYS push via ArgRingBump::push(s, /*align=*/128ULL)!)
struct V41_ALIGNAS(128) Up5Dfly2StepScratch {
    uint64_t captured_topk_ptr;            //   0: [3, 512, 512] int32 (3.00 MiB)
    uint64_t ctx_bf16_alias_ptr;           //   8: aliases sc.verify_pool_bf (B_wave <= floor(len / 655360))
    uint64_t anc_emb_scratch_ptr;          //  16: unfused slot-0 anc_emb (saved pre-mtp_fusion!)
    uint64_t block_keys_scratch_ptr;       //  24: [B_wave, max_block_slots, 512] BF16
    uint64_t h_norm_all_scratch_ptr;       //  32
    uint64_t blk_gate_out_ptr;             //  40: [B_wave, 64] FP32 from p9_up5_dfly2_block_gate_tanh
    uint64_t target_entropy_out_ptr;       //  48: [M] Up5TargetEntropyOut or FP32 H_1
    uint64_t target_lse_out_ptr;           //  56: [M] FP32 LSE
    uint64_t topk_val_out_ptr;             //  64: [M, K_out] FP32
    uint64_t topk_id_out_ptr;              //  72: [M, K_out] uint32
    uint32_t b_wave;                       //  80
    uint32_t s_ctx_max;                    //  84
    uint32_t slot_idx;                     //  88
    uint32_t d_splits;                     //  92: 1/2/4 D-split (0 B partial; mandatory for acorr!)
    uint32_t dst_row_offset;               //  96: multi-MB prefill compaction offset
    uint32_t _pad[7];                      // 100..127
};
V41_STATIC_ASSERT(sizeof(Up5Dfly2StepScratch) == 128u, "Up5Dfly2StepScratch must be 128 B");
V41_STATIC_ASSERT(alignof(Up5Dfly2StepScratch) == 128u, "Up5Dfly2StepScratch must be 128-B aligned");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<Up5Dfly2StepScratch>, "Up5Dfly2StepScratch standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2StepScratch, dst_row_offset) == 96u, "dst_row_offset offset");
V41_STATIC_ASSERT(V41_OFFSETOF(Up5Dfly2StepScratch, _pad) == 100u, "zero implicit padding");

// Additive target entropy/LSE output packet (UP5-P1 / UP5-P4 shared ABI)
#ifndef V41_UP5_TARGET_ENTROPY_OUT_DEFINED
#define V41_UP5_TARGET_ENTROPY_OUT_DEFINED
struct V41_ALIGNAS(16) Up5TargetEntropyOut {
    float    target_lse;                   //  0: log(sum(exp(z - z_max))) + z_max
    float    target_max;                   //  4: z_max (shift-invariant H_inf = target_lse - target_max)
    float    target_H1;                    //  8: streaming Shannon entropy H_1 = log(S) - U/S
    uint32_t flags;                        // 12: kUp5EntropyFlag* / kUp5StatsFlag*
};
V41_STATIC_ASSERT(sizeof(Up5TargetEntropyOut) == 16u, "Up5TargetEntropyOut must be 16 B");
V41_STATIC_ASSERT(alignof(Up5TargetEntropyOut) == 16u, "Up5TargetEntropyOut align 16");
#endif
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<Up5TargetEntropyOut>, "Up5TargetEntropyOut standard-layout");

// ============================================================================
// 3. DUAL-COMPILED KERNEL PARAMETER STRUCTS (p9_up5_dfly2_q4_draft.metal + p1)
// ============================================================================

struct V41_ALIGNAS(16) Up5Aff8GemmParams {
    uint64_t x_ptr;          //  0: [M, K] BF16 activation (NO act_quant!)
    uint64_t w_u8_ptr;       //  8: [N, K] uint8 affine quantized weights
    uint64_t s_bf16_ptr;     // 16: [N, K/64] BF16 group scales (ushort bits)
    uint64_t b_bf16_ptr;     // 24: [N, K/64] BF16 group biases (ushort bits)
    uint64_t y_ptr;          // 32: [M, N] BF16 output (or [M, N/2] when fused SwiGLU)
    uint64_t residual_ptr;   // 40: optional [M, N] BF16 residual (0 when none)
    uint32_t M;              // 48
    uint32_t N;              // 52
    uint32_t K;              // 56
    uint32_t flags;          // 60: b0=add_residual, b1=has_bias_vec(unused), b2=swiglu_pair
    float    swiglu_limit;   // 64: <= 0.0f disables clamp (fixes p4 bug!)
    uint32_t _pad[3];        // 68..79
};
V41_STATIC_ASSERT(sizeof(Up5Aff8GemmParams) == 80u, "Up5Aff8GemmParams must be 80 B");

struct V41_ALIGNAS(16) Up5BlockGateParams {
    uint64_t x_bf16_ptr;     //  0: [B_wave, K] BF16 input
    uint64_t w_bf16_ptr;     //  8: [64, K] BF16 weight (bias=False)
    uint64_t bias_f32_ptr;   // 16: optional [64] FP32 bias (0 if none)
    uint64_t out_f32_ptr;    // 24: [B_wave, 64] FP32 tanh output
    uint32_t B_wave;         // 32
    uint32_t K;              // 36: 10240
    uint32_t num_heads;      // 40: 64
    uint32_t _pad0;          // 44
};
V41_STATIC_ASSERT(sizeof(Up5BlockGateParams) == 48u, "Up5BlockGateParams must be 48 B");

struct V41_ALIGNAS(16) Up5BlockAttnParams {
    uint64_t q_bf16_ptr;           //  0: [B_wave, n_q, 64, 512] BF16
    uint64_t kv_ctx_bf16_ptr;      //  8: [B_wave, s_ctx_max, 512] BF16 (aliases verify_pool_bf!)
    uint64_t kv_blk_bf16_ptr;      // 16: [B_wave, max_block_slots, 512] BF16
    uint64_t o_bf16_ptr;           // 24: [B_wave, n_q, 64, 512] BF16
    uint64_t attn_sink_f32_ptr;    // 32: [64] FP32
    uint64_t block_sink_f32_ptr;   // 40: [64] FP32 (acorr only)
    uint64_t blk_gate_f32_ptr;     // 48: [B_wave, 64] FP32 tanh gate (acorr only)
    uint64_t blk_rel_bias_f32_ptr; // 56: [64, max_block_slots] FP32 (acorr only)
    uint64_t rope_params_ptr;      // 64: V41InlineRopeParams* (160K/65536/16)
    uint64_t seq_ctx_lens_ptr;     // 72: optional [B_wave] uint32 (0 -> s_ctx_max)
    uint64_t seq_blk_lens_ptr;     // 80: optional [B_wave] uint32 (0 -> max_block_slots)
    uint64_t seq_pos_base_ptr;     // 88: optional [B_wave] uint32 start pos for RoPE
    uint32_t B_wave;               // 96
    uint32_t n_q;                  // 100: <= block_size (6..16)
    uint32_t s_ctx_max;            // 104
    uint32_t max_block_slots;      // 108
    uint32_t num_heads;            // 112: 64
    uint32_t head_dim;             // 116: 512
    uint32_t d_splits;             // 120: 1, 2, or 4 (D-split ONLY! NO Split-K in-split acorr fold!)
    uint32_t flags;                // 124: b0=is_acorr, b1=causal_blk, b2=apply_rope_160k, b3=conj_rope_out
    float    inv_sqrt_d;           // 128: 1 / sqrt(512)
    uint32_t kv_ctx_stride_rows;   // 132: 640 (512 + 128)
    uint32_t _pad[2];              // 136..143
};
V41_STATIC_ASSERT(sizeof(Up5BlockAttnParams) == 144u, "Up5BlockAttnParams must be 144 B");

struct V41_ALIGNAS(16) Up5RmsNormParams {
    uint64_t in_bf16_ptr;    //  0
    uint64_t w_bf16_ptr;     //  8
    uint64_t out_bf16_ptr;   // 16
    uint32_t M;              // 24
    uint32_t D;              // 28
    float    eps;            // 32
    uint32_t _pad[3];        // 36..47
};
V41_STATIC_ASSERT(sizeof(Up5RmsNormParams) == 48u, "Up5RmsNormParams must be 48 B");

struct V41_ALIGNAS(16) Up5Dfly2MtpFuseParams {
    uint64_t emb_bf16_ptr;      //  0: [M, D] BF16 token embedding
    uint64_t h_bf16_ptr;        //  8: [M, D] BF16 target hidden tap
    uint64_t enorm_w_ptr;       // 16: [D] BF16
    uint64_t hnorm_w_ptr;       // 24: [D] BF16
    uint64_t anc_emb_out_ptr;   // 32: [B_wave, D] BF16 saved unfused slot-0 anc_emb
    uint64_t fused_out_ptr;     // 40: [M, D] BF16 enorm(emb) + hnorm(h)
    uint32_t M;                 // 48
    uint32_t B_wave;            // 52
    uint32_t block_size;        // 56: W (slot 0 of each block saved to anc_emb_out_ptr)
    uint32_t D;                 // 60: 5120
    float    eps;               // 64
    uint32_t _pad[3];           // 68..79
};
V41_STATIC_ASSERT(sizeof(Up5Dfly2MtpFuseParams) == 80u, "Up5Dfly2MtpFuseParams must be 80 B");

struct V41_ALIGNAS(16) Up5PostHeadParams {
    uint64_t h_bf16_ptr;       //  0: [M, D] BF16 hidden state
    uint64_t e_low_u8_ptr;     //  8: [V, r_e] Q8 / Aff8 E_lowrank table
    uint64_t e_low_s_ptr;      // 16: [V, r_e/64] BF16 scales
    uint64_t e_low_b_ptr;      // 24: [V, r_e/64] BF16 biases (0 for symmetric Q8)
    uint64_t u_w_ptr;          // 32: [V, r] low-rank head / DBLAST U factor
    uint64_t u_s_ptr;          // 40
    uint64_t mix_w_ptr;        // 48: [M, K_mix] or [K_mix, r] DBLAST/LC projection
    uint64_t out_buf_ptr;      // 56: [M, r_e] (c3*/LiLiCorr) or [M, 16] Up5TargetEntropyOut (DBLAST K=4)
    uint64_t out_topk_val_ptr; // 64: optional [M, K_out] FP32
    uint64_t out_topk_id_ptr;  // 72: optional [M, K_out] uint32
    uint64_t token_ids_ptr;    // 80: optional [M] int32 for E_lowrank gather
    uint32_t M;                // 88
    uint32_t V;                // 92: 129280
    uint32_t rank;             // 96: 64..256
    uint32_t k_mix;            // 100: K=4 for DBLAST K=4
    uint32_t mode;             // 104: Up5Dfly2Mode
    uint32_t k_out;            // 108: <= kUp5ConfLogitsMaxK (32)
    float    inv_temp;         // 112
    float    alpha_eff;        // 116: DBLAST-SL guard (>= 1.30f required when T > 0)
    uint32_t _pad[2];          // 120..127
};
V41_STATIC_ASSERT(sizeof(Up5PostHeadParams) == 128u, "Up5PostHeadParams must be 128 B");

struct V41_ALIGNAS(16) Up5SnapshotTopkParams {
    uint64_t topk_in_ptr;          //  0: [M_l, 512] int32 (0 -> fill -1)
    uint64_t out_captured_ptr;     //  8: [3, 512, 512] int32 (3.00 MiB)
    uint64_t seq_offsets_ptr;      // 16: optional [B+1] uint32
    uint64_t seq_lens_ptr;         // 24: optional [B] uint32
    uint64_t slot_pos_ptr;         // 32: optional [kMaxBatch] int32
    uint64_t active_slots_ptr;     // 40: optional [B] uint16
    uint64_t tree_depth_ptr;       // 48: optional [M] uint16
    uint64_t prefill_rows_ptr;     // 56: optional [copy_rows] uint32 (chunk-local seq_off+seq_len-1)
    uint32_t tap_idx;              // 64: 0..2
    uint32_t M_l;                  // 68
    uint32_t eff_cap_rows;         // 72: copy_rows = min(eff_cap_rows, M_l)
    uint32_t src_row_offset;       // 76
    uint32_t dst_row_offset;       // 80: multi-MB prefill compaction offset
    uint32_t B;                    // 84
    uint32_t R_uniform;            // 88
    uint32_t ratio;                // 92: 1, 2, or 4
    uint32_t flags;                // 96: b0=fill_neg_one, b1=decode_staged_tags, b2=has_tree_depth, b3=use_prefill_rows
    uint32_t _pad[3];              // 100..111
};
V41_STATIC_ASSERT(sizeof(Up5SnapshotTopkParams) == 112u, "Up5SnapshotTopkParams must be 112 B");

// ============================================================================
// 4. SHARED INLINE HELPERS (STAGED KEY DECODE + B_WAVE BOUND)
// ============================================================================

#ifdef __METAL_VERSION__
static inline bool up5_is_staged_key(uint32_t raw_key) {
    return (raw_key & kUp5StagedKeyMask) == kUp5StagedKeyTag;
}
static inline uint32_t up5_staged_key_rcand(uint32_t raw_key) {
    return raw_key & kUp5StagedKeyPayloadMask;
}
static inline uint32_t up5_max_b_wave(uint64_t verify_pool_bf_bytes) {
    return uint32_t(verify_pool_bf_bytes / uint64_t(kUp5CtxBf16BytesPerSeq));
}
#else
inline bool up5_is_staged_key(uint32_t raw_key) noexcept {
    return (raw_key & kUp5StagedKeyMask) == kUp5StagedKeyTag;
}
inline uint32_t up5_staged_key_rcand(uint32_t raw_key) noexcept {
    return raw_key & kUp5StagedKeyPayloadMask;
}
inline uint32_t up5_max_b_wave(uint64_t verify_pool_bf_bytes) noexcept {
    return static_cast<uint32_t>(verify_pool_bf_bytes / uint64_t(kUp5CtxBf16BytesPerSeq));
}
inline int32_t up5_decode_staged_key_host(
    uint32_t raw_key,
    uint32_t start_pos,
    uint32_t ratio,
    uint32_t r_lim,
    const uint16_t* tree_depth_seq_opt = nullptr) noexcept
{
    if (!up5_is_staged_key(raw_key)) {
        return static_cast<int32_t>(raw_key);
    }
    if (ratio == 0u) return -1;
    const uint32_t r_cand = up5_staged_key_rcand(raw_key);
    if (r_cand >= r_lim || r_cand >= kVerifyMaxTreeNodes) return -1;
    const uint32_t d_c = (tree_depth_seq_opt != nullptr) ? uint32_t(tree_depth_seq_opt[r_cand]) : r_cand;
    const uint32_t abs_p = start_pos + d_c;
    return static_cast<int32_t>(abs_p / ratio);
}
#endif

// ============================================================================
// UP5-P2 ADDITIVE CONSTANTS, HELPERS, STRUCTS & TGMEM
// ============================================================================

V41_CONSTEXPR uint32_t kUp5StagedKeyValMask      = 0x3FFFFFFFu;
V41_CONSTEXPR uint32_t kUp5InvalidTopKIdSentinel = 0x7FFFFFFFu; // NOT -1 (prevents empty slot beating real -INF)

V41_CONSTEXPR uint32_t kUp5MaxRaggedMicrobatches = 8u;   // Proven G_max = 5/6/8 @ 64M for R <= 16/32/64
V41_CONSTEXPR uint32_t kUp5VerifyPoolCap64M      = 65536u;
V41_CONSTEXPR uint32_t kUp5VerifyScratchRows     = 262144u; // Fixed 6.00 MiB scratch_k/m (Stage-0 safe!)
V41_CONSTEXPR uint32_t kUp5Wave33EChunks         = 16u;
V41_CONSTEXPR uint32_t kUp5Wave33EMaxK           = 512u;
V41_CONSTEXPR uint32_t kUp5FilterMaxCand         = 512u;
V41_CONSTEXPR uint32_t kUp5FilterMaxTopKFast     = 64u;
V41_CONSTEXPR uint32_t kUp5OptionD1Coarse160     = 160u; // M <= 256 (1.0x weight pass = 0.927 GiB)
V41_CONSTEXPR uint32_t kUp5OptionD1Coarse80      = 80u;  // M = 257..512, grid=(80, 2) (2.0x = 1.854 GiB)
V41_CONSTEXPR uint32_t kUp5OptionD1MaxK          = 64u;

// Bitmask flags for Up5Wave33EParams::flags
V41_CONSTEXPR uint32_t kUp5Wave33EFlagUseBf16    = (1u << 0);
V41_CONSTEXPR uint32_t kUp5Wave33EFlagHasBias    = (1u << 1);
V41_CONSTEXPR uint32_t kUp5Wave33EFlagBitonic1K  = (1u << 2);
V41_CONSTEXPR uint32_t kUp5Wave33EFlagEmitLogProb= (1u << 3);

// Bitmask flags for Up5Wave33EStage1Stats
V41_CONSTEXPR uint32_t kUp5StatsFlagHasNan       = (1u << 0);
V41_CONSTEXPR uint32_t kUp5StatsFlagHasPosInf    = (1u << 1);

// ============================================================================
// 2. PURE INTEGER RNE FP32 <-> BF16 BIT HELPERS (ZERO native bfloat arith!)
// ============================================================================
#ifdef __METAL_VERSION__
static inline uint16_t up5_f32_to_bf16_rne_bits(float x) {
    const uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return uint16_t((u >> 16) | 0x0040u); // quiet NaN
    }
    const uint lsb = (u >> 16) & 1u;
    const uint r = u + 0x7FFFu + lsb;
    return uint16_t(r >> 16);
}

static inline float up5_bf16_bits_to_f32(uint16_t b) {
    return as_type<float>(uint(b) << 16);
}

static inline bool up5_is_staged_key(int32_t raw) {
    return (uint(raw) & kUp5StagedKeyMask) == kUp5StagedKeyTag;
}
#else
static inline uint16_t up5_f32_to_bf16_rne_bits(float x) noexcept {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t r = u + 0x7FFFu + lsb;
    return static_cast<uint16_t>(r >> 16);
}

static inline float up5_bf16_bits_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline bool up5_is_staged_key(int32_t raw) noexcept {
    return (static_cast<uint32_t>(raw) & kUp5StagedKeyMask) == kUp5StagedKeyTag;
}
#endif

// ============================================================================
// 3. SHARED ABI STRUCTS (EXACT SIZES, ZERO IMPLICIT PADDING)
// ============================================================================

#ifndef V41_UP5_TARGET_ENTROPY_OUT_DEFINED
#define V41_UP5_TARGET_ENTROPY_OUT_DEFINED
struct V41_ALIGNAS(16) Up5TargetEntropyOut {
    float target_lse;  //  0: exact FP32 logsumexp(z)
    float target_max;  //  4: exact FP32 max(z) (H_inf = target_lse - target_max)
    float target_H1;   //  8: exact streaming Shannon entropy H_1 = log(S) - U/S
    uint32_t flags;    // 12: kUp5StatsFlagHasNan | kUp5StatsFlagHasPosInf
};
V41_STATIC_ASSERT(sizeof(Up5TargetEntropyOut) == 16u, "Up5TargetEntropyOut must be 16 B");
#endif

struct V41_ALIGNAS(16) Up5Wave33EParams {
    uint32_t M;             //  0: number of rows
    uint32_t V;             //  4: vocabulary size (e.g. 129,280)
    uint32_t K_out;         //  8: top-K emitted (1..512)
    uint32_t n_chunks;      // 12: 16 (S1->S2) or 80/160 (Option D1)
    uint32_t flags;         // 16: kUp5Wave33EFlag*
    uint32_t row_offset;    // 20: wave chunk row offset (0 or 512 for M=1024 2x512)
    float    inv_temp;      // 24: 1.0f / temperature (used for out_lp scaling)
    uint32_t top_k_cap;     // 28: Option D1 per-chunk min-heap K (16, 32, or 64)
    uint32_t B_pad;         // 32: padded row stride for X tensor
    uint32_t K_dim;         // 36: hidden dim (5120)
    uint32_t exp_base;      // 40: SplitZip-12b exp_base (119)
    uint32_t _pad_w33[5];   // 44..63
};
V41_STATIC_ASSERT(sizeof(Up5Wave33EParams) == 64u, "Up5Wave33EParams must be 64 B");

struct V41_ALIGNAS(16) Up5FilterLogitsFastParams {
    uint64_t cycle_id;           //  0
    uint32_t num_rows;           //  8
    uint32_t V;                  // 12
    uint32_t step;               // 16
    uint32_t k_steps;            // 20
    uint32_t top_k;              // 24 (0 = disabled; 1..64 = exact max-pivot fast path)
    uint32_t min_tokens_to_keep; // 28 (>= 1)
    uint32_t max_slots;          // 32
    uint32_t sample_markov;      // 36 (1 = sample via Philox4x32-10, 0 = exact filter+LSE+argmax)
    uint32_t emit_sparse;        // 40 (1 = write sparse out_sparse_ids/vals, skip -INF rewrite!)
    uint32_t has_precomputed_lse;// 44 (1 = read precomputed raw_lse_in[row])
    float    inv_temp;           // 48
    float    top_p;              // 52
    float    min_p;              // 56
    uint32_t sparse_cap;         // 60 (<= 64 when emit_sparse != 0)
};
V41_STATIC_ASSERT(sizeof(Up5FilterLogitsFastParams) == 64u, "Up5FilterLogitsFastParams must be 64 B");

struct V41_ALIGNAS(128) Up5VerifyRaggedPlanArgs {
    uint64_t union_cnt_ptr;           //  0: [B] exact raw unique counts U_b
    uint64_t union_offsets_ptr;       //  8: [B+1] output ragged offsets
    uint64_t union_overflow_ptr;      // 16: [1] atomic overflow counter (incremented iff total_U > pool_cap)
    uint64_t union_overflow_flag_ptr; // 24: [1] 0 = U4 active, 1 = overflow (multi-MB fallback)
    uint64_t indirect_pool_args_ptr;  // 32: [1] (tg_x, tg_y, tg_z) for 1D flat pool unpack (0,0,0 when empty)
    uint64_t indirect_u4_fb_args_ptr; // 40: [1] (tg_x, tg_y, tg_z) for non-index fallback (0,0,0 when U4 ok!)
    uint64_t indirect_mb_args_ptr;    // 48: [kUp5MaxRaggedMicrobatches] dispatch args (unused slots 0,0,0)
    uint64_t mb_ranges_ptr;           // 56: [kUp5MaxRaggedMicrobatches * 2] (b_start, b_count)
    uint64_t scratch_k_ptr;           // 64: [B, 2, scratch_stride] int32
    uint64_t scratch_m_ptr;           // 72: [B, 2, scratch_stride] uint64
    uint64_t union_idx_ptr;           // 80: [pool_cap_rows] int32
    uint64_t union_qmask_ptr;         // 88: [pool_cap_rows] uint64
    uint32_t B;                       // 96
    uint32_t pool_cap_rows;           // 100
    uint32_t scratch_stride;          // 104
    uint32_t max_microbatches;        // 108 (<= kUp5MaxRaggedMicrobatches)
    uint32_t _pad_rp[4];              // 112..127
};
V41_STATIC_ASSERT(sizeof(Up5VerifyRaggedPlanArgs) == 128u, "Up5VerifyRaggedPlanArgs must be 128 B");
V41_HOST_STATIC_ASSERT(alignof(Up5VerifyRaggedPlanArgs) == 128u, "Up5VerifyRaggedPlanArgs align 128");

// ============================================================================
// 4. WAVE 33E & FAST FILTER TGMEM STRUCTS (ALL <= 16,384 B, 0 B CLOBBER!)
// ============================================================================
#ifdef __METAL_VERSION__
struct P9Wave33ES1TgMem {
    float    sg_m[8];    //    32 B
    float    sg_s[8];    //    32 B
    float    sg_su[8];   //    32 B
    float    vals[512];  // 2,048 B
    uint32_t ids[512];   // 2,048 B (init sentinel 0x7FFFFFFFu!)
};
V41_STATIC_ASSERT(sizeof(P9Wave33ES1TgMem) == 4192u, "P9Wave33ES1TgMem must be 4,192 B");

struct P9Wave33ES1TgMem1024 {
    float    sg_m[8];     //    32 B
    float    sg_s[8];     //    32 B
    float    sg_su[8];    //    32 B
    float    vals[1024];  // 4,096 B
    uint32_t ids[1024];   // 4,096 B
};
V41_STATIC_ASSERT(sizeof(P9Wave33ES1TgMem1024) == 8288u, "P9Wave33ES1TgMem1024 must be 8,288 B");

struct P9Wave33ES2TgMem {
    float    tg_lse;     //     4 B
    float    tg_H;       //     4 B
    float    tg_gs;      //     4 B (exact +inf tie out_lp normalization)
    float    vals[512];  // 2,048 B
    uint32_t ids[512];   // 2,048 B
};
V41_STATIC_ASSERT(sizeof(P9Wave33ES2TgMem) == 4108u, "P9Wave33ES2TgMem must be 4,108 B");

struct P9FilterLogitsFastTgMem {
    float    piv_val[256];   // 1,024 B
    uint32_t piv_id[256];    // 1,024 B
    float    cand_val[512];  // 2,048 B
    uint32_t cand_id[512];   // 2,048 B
    uint32_t bin_cnt[256];   // 1,024 B
    float    bin_mass[256];  // 1,024 B
    float    sg_m[8];        //    32 B
    float    sg_s[8];        //    32 B
    uint32_t cand_cnt;       //     4 B
    uint32_t n_gt;           //     4 B
    uint32_t _pad[2];        //     8 B
};
V41_STATIC_ASSERT(sizeof(P9FilterLogitsFastTgMem) == 8272u, "P9FilterLogitsFastTgMem must be 8,272 B");
#endif

#endif // V41_UP5_DFLY2_ABI_H
