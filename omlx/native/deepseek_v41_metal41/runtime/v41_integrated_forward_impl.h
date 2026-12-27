// SPDX-License-Identifier: MIT
// Internal shared Impl definition between v41_integrated_forward.mm and v41_integrated_model_exec.mm.

#pragma once

#import "v41_integrated_forward.h"
#import "ane_metal41_bridge.h"
#import "up5_counter_heap.h"
#import "v41_coop_metal41_scheduler.h"
#import "v41_sme2p1_moe_engine.h"
#import "v41_up3_p10_ane_bank.h"
#import "v41_up3_p10_armb.h"
#import "tb4_ane_late_dense.h"

#import "ioreport_telemetry.h"

#import "../codecs/dense_geo4t_pack.h"
#import "../codecs/dense_e3m3_pack.h"
#import "../codecs/ecf4_engram_pack.h"
#import "../codecs/dense_e2m3_pack.h"
#import "../codecs/head_embed_engram_dispatch.h"
#import "../codecs/np10_engram_codecs.h"
#import "../codecs/splitzip12_pack.h"
#import "../csa2/csa2_w0p2v3_dispatch.h"
#import "../csa2/o56_urp_dispatch.h"
#import "../dense/dense_mxfp8_dispatch.h"
#import "../dense/wo_b_lora_dispatch.h"
#import "../dspark/dspark_pack.h"
#import "../dspark/dspark_q4_dispatch.h"
#import "../dspark/up5_dfly2_dispatch.h"
#import "../indexer/indexer_w0p1v2_dispatch.h"
#import "../mhc/mhc_gate_multiseq_dispatch.h"
#import "../moe/moe_c4_b2_pack.h"
#import "../moe/moe_dispatch.h"
#import "../moe/moe_sme2_splite.h"
#import "../moe/moe_sme2p1_flat_strip.h"
#import "../spec/up5_spsc_telemetry.h"
#import "../statepool/decode_attn_dispatch.h"
#import "../statepool/state_pool.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace v41 {

// Exact host mirrors of p1_barriers_common.metal glue kernel arg structs
struct V41InitH4ArgsHost {
    uint64_t embed_ptr;
    uint64_t h4_ptr;
    uint64_t pre_ptr;
    uint32_t M;
    uint32_t D;
};

struct V41AttnMidArgsHost {
    uint64_t qa_ptr;
    uint64_t kv_in_ptr;
    uint64_t q_nw_ptr;
    uint64_t kv_nw_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    uint64_t pos_ptr;
    uint64_t qr_ptr;
    uint64_t qr_aq_ptr;
    uint64_t kv_pack_ptr;
    uint64_t win_ring_ptr;
    uint64_t active_slots_ptr;
    uint32_t M;
    float    norm_eps;
    uint32_t layer_idx;
    uint32_t _pad;
    uint32_t max_batch;
    uint32_t _pad_am[3];
};

struct V41AttnMidSkArgsHost {
    uint64_t part_ptr;
    uint64_t qa_ptr;
    uint64_t kv_in_ptr;
    uint64_t q_nw_ptr;
    uint64_t kv_nw_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    uint64_t pos_ptr;
    uint64_t qr_ptr;
    uint64_t qr_aq_ptr;
    uint64_t kv_pack_ptr;
    uint64_t win_ring_ptr;
    uint64_t active_slots_ptr;
    uint32_t M;
    uint32_t SK;
    float    norm_eps;
    uint32_t layer_idx;
    uint32_t flags;
    uint32_t _pad;
};

struct V41Bf16LinearArgsHost {
    uint64_t x_ptr;
    uint64_t w_ptr;
    uint64_t y_ptr;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags;
    float    scale;
    uint32_t _pad;
};

struct V41CompPackArgsHost {
    uint64_t in_ptr;
    uint64_t src_row_idx_ptr;
    uint64_t norm_w_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    uint64_t pos_ptr;
    uint64_t latent_ptr;
    uint64_t out_288_ptr;
    uint32_t C;
    uint32_t flags;
    float    norm_eps;
    uint32_t _pad;
};

struct V41IdxQArgsHost {
    uint64_t q_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    uint64_t pos_ptr;
    uint32_t M;
    uint32_t _pad;
    uint64_t out_fp4_ptr = 0ULL; // UP6-P5: split-plane MXFP4 [M, 32, 64] uint8
    uint64_t out_sc_ptr  = 0ULL; // UP6-P5: split-plane UE8M0 [M, 32, 4]  uint8
};

struct V41IdxQSkArgsHost {
    uint64_t part_ptr;
    uint64_t q_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    uint64_t pos_ptr;
    uint32_t M;
    uint32_t SK;
    uint32_t flags;
    uint32_t _pad;
};

struct V41IdxKPackArgsHost {
    uint64_t k_in_ptr;
    uint64_t k_nw_ptr;
    uint64_t cos_ptr;
    uint64_t sin_ptr;
    uint64_t pos_ptr;
    uint64_t out_68_ptr;
    uint32_t C;
    float    norm_eps;
};

struct V41AddBf16ArgsHost {
    uint64_t a_ptr;
    uint64_t b_ptr;
    uint64_t out_ptr;
    uint32_t count;
    uint32_t _pad;
};

struct V41ActQuantArgsHost {
    uint64_t in_ptr;
    uint64_t out_ptr;
    uint64_t count_ptr;
    uint32_t rows;
    uint32_t cols;
};

struct V41FinalNormArgsHost {
    uint64_t h4_ptr;
    uint64_t pre_ptr;
    uint64_t norm_w_ptr;
    uint64_t emit_map_ptr;
    uint64_t out_ptr;
    uint32_t M_out;
    uint32_t D;
    float    norm_eps;
    uint32_t M_pad;
};
static_assert(sizeof(V41FinalNormArgsHost) == 56, "V41FinalNormArgsHost must match Metal V41FinalNormArgs (56 B)");

struct V41QuantQBufMxfp8ArgsHost {
    uint64_t in_bf16_ptr;
    uint64_t out_mxfp8_ptr;
    uint32_t rows;
    uint32_t D;
};

struct V41PrefillPageAppendArgsHost {
    uint64_t row_in_ptr;
    uint64_t slabs[16];
    uint64_t page_table_ptr;
    uint64_t dest_slot_ptr;
    uint64_t dest_cidx_ptr;
    uint32_t C;
    uint32_t kv_src_idx;
    uint32_t row_bytes;
    uint32_t slab_shift;
    uint32_t slab_mask;
    uint32_t n_pages_cap;
    uint32_t max_batch;
    uint32_t _pad_pa;
};

struct V41PrefillGatherSeqKvArgsHost {
    uint64_t win_ring_ptr;
    uint64_t win_new_ptr;
    uint64_t kv_slabs[16];
    uint64_t page_table_ptr;
    uint64_t out_win_ptr;
    uint64_t out_pool_ptr;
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
    union {
        uint32_t max_slots;
        uint32_t max_batch;
    };
};

struct V41WoABf16ArgsHost {
    uint64_t x_ptr;
    uint64_t w_ptr;
    uint64_t out_ptr;
    uint32_t M;
    uint32_t do_act_quant;
};

struct V41FillIdentityTopkArgsHost {
    uint64_t vis_or_pos_ptr;
    uint64_t idx_topk_ptr;
    uint64_t idx_blocks_ptr;
    uint32_t M;
    uint32_t ratio;
    uint32_t do_blocks;
    uint32_t _pad;
};

struct V41CaptureH4MeanArgsHost {
    uint64_t h4_ptr;
    uint64_t dst_ptr;
    uint32_t row_offset;
    uint32_t num_rows;
    uint32_t tap_idx;
    uint32_t num_taps;
    uint32_t D;
    uint32_t _pad;
};

// UP3-P4 (B8 Option D+C): Multi-seq tail-128 h4 stream-mean tap capture into aliased verify_pool_bf
// (0.00 MiB extra Set 24 when !transactional_verify && num_seqs <= 64).
struct V41CaptureH4MeanMultiSeqArgsHost {
    uint64_t h4_ptr;           // [M, 4, D] bfloat
    uint64_t dst_ptr;          // Aliased sc.verify_pool_bf [total_out_rows, num_taps, D] bfloat
    uint64_t ms_meta_ptr;      // Canonical MultiSeqMeta*
    uint64_t tail_lens_ptr;    // Optional [num_seqs] uint32 target lengths for Option C filter (0 -> capture trailing 128)
    uint64_t dst_offsets_ptr;  // [num_seqs] uint32 row offset in dst_ptr per sequence
    uint32_t num_seqs;         // <= 64 (kDsparkOptionDMaxSeqs)
    uint32_t tail_rows;        // 128 (kDsparkOptionDTailRows)
    uint32_t tap_idx;
    uint32_t num_taps;
    uint32_t D;
    uint32_t max_dst_rows;     // Capacity bound in rows (verify_pool_bf_bytes / (num_taps * D * 2))
    uint32_t flags;            // bit 0 = Option C target-len filter active
    uint32_t _pad;
};

struct V41PrefillGatherTopkCompactArgsHost {
    uint64_t win_ring_ptr;
    uint64_t win_new_ptr;
    uint64_t kv_slabs[16];
    uint64_t page_table_ptr;
    uint64_t topk_in_ptr;
    uint64_t out_win_ptr;
    uint64_t out_pool_ptr;
    uint64_t out_topk_ptr;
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

struct V41CopyVerifyKvGateArgsHost {
    uint64_t src_kv_ptr;
    uint64_t src_gate_ptr;
    uint64_t dst_kv_ptr;
    uint64_t dst_gate_ptr;
    uint32_t count_f32;
    uint32_t _pad;
};

struct V41StageVerifyRowsArgsHost {
    uint64_t src_ptr;
    uint64_t dst_ptr;
    uint64_t src2_ptr;
    uint64_t dst2_ptr;
    uint64_t dst_row_map_ptr;
    uint64_t dst_base_offset_bytes;
    uint32_t count;
    uint32_t row_u32_count;
    uint32_t src_stride_u32;
    uint32_t dst_stride_u32;
    uint32_t dst_row_cap;
    uint32_t _pad;
};

struct V41TreeCompressR2ArgsHost {
    uint64_t kv_in_ptr;
    uint64_t gate_in_ptr;
    uint64_t partial_kv_ptr;
    uint64_t partial_gate_ptr;
    uint64_t prev_mrow_ptr;
    uint64_t cur_mrow_ptr;
    uint64_t slot_id_ptr;
    uint64_t out_pooled_ptr;
    uint32_t C;
    uint32_t M_cap;
    uint32_t ratio2_idx;
    uint32_t max_slots;
};

struct V41DsparkPrepMetaArgsHost {
    uint64_t accepted_counts_ptr;
    uint64_t accepted_nodes_ptr;
    uint64_t seq_offsets_ptr;
    uint64_t active_slots_ptr;
    uint64_t dspark_ctx_pos_ptr;
    uint64_t next_draft_seed_ptr;
    uint64_t out_acc_row_offs_ptr;
    uint64_t out_acc_src_mrow_ptr;
    uint64_t out_draft_tok_ids_ptr;
    uint64_t out_draft_t2b_ptr;
    uint64_t out_draft_pos_ptr;
    uint64_t out_draft_row_offs_ptr;
    uint64_t out_indirect_args_ptr;
    uint32_t B;
    uint32_t width;
    uint32_t max_acc_rows;
    uint32_t max_verify_m;
    int32_t  noise_token_id;
    uint32_t max_slots;
    uint32_t dim;
    uint32_t head_dim;
    uint32_t main_bm;
    uint32_t main_sk;
    uint32_t wkv_bm;
    uint32_t wkv_sk;
};

struct V41DsparkGather3TapsArgsHost {
    uint64_t capture_taps_ptr;
    uint64_t acc_row_offs_ptr;
    uint64_t acc_src_mrow_ptr;
    uint64_t out_3taps_ptr;
    uint32_t B;
    uint32_t max_acc_rows;
    uint32_t capture_cols;
    uint32_t D;
};

struct V41RmsNormBf16ArgsHost {
    uint64_t in_ptr;
    uint64_t weight_ptr;
    uint64_t out_ptr;
    uint64_t count_ptr;
    uint32_t M;
    uint32_t D;
    float    eps;
    uint32_t M_pad;
};
static_assert(sizeof(V41RmsNormBf16ArgsHost) == 48, "V41RmsNormBf16ArgsHost must match Metal V41RmsNormBf16Args (48 B)");

struct V41LogitsRowArgmaxLseArgsHost {
    uint64_t logits_ptr;
    uint64_t out_argmax_ptr;
    uint64_t out_max_ptr;
    uint64_t out_lse_ptr;
    uint32_t M;
    uint32_t V;
    float    inv_temp;
    uint32_t _pad;
};
static_assert(sizeof(V41LogitsRowArgmaxLseArgsHost) == 48, "V41LogitsRowArgmaxLseArgsHost must match Metal V41LogitsRowArgmaxLseArgs (48 B)");

struct V41VerifyMergeStagedIdxArgsHost {
    uint64_t idx_q_ptr;
    uint64_t idx_w_ptr;
    uint64_t stage_idx_ptr;
    uint64_t scores_u16_ptr;
    uint64_t topk_ptr;
    uint64_t blocks_ptr;
    uint64_t topk_sc_u16_ptr;
    uint64_t blocks_sc_u16_ptr;
    uint64_t state_pool_ptr;
    uint64_t seq_offsets_ptr;
    uint64_t seq_lens_ptr;
    uint64_t active_slots_ptr;
    uint64_t tree_anc_mask_ptr;
    uint64_t tree_depth_ptr;
    uint32_t M;
    uint32_t B;
    uint32_t R_uniform;
    uint32_t ratio;
    uint32_t P_stride;
    uint32_t kv_src_idx;
    uint32_t is_cand_src;
    uint32_t idx_q_mx4_sc_off_u32; // UP6-P5: 0 = BF16 idx_q_ptr; != 0 = split-plane MXFP4
    uint32_t flags;           // UP6-P8: bit0 = use topk_sc_u16_ptr
};
static_assert(sizeof(V41VerifyMergeStagedIdxArgsHost) == 152, "V41VerifyMergeStagedIdxArgsHost must match p1_barriers_common.metal (152 B)");

struct V41AdvanceDecodeSlotPosArgsHost {
    uint64_t slot_pos_ptr;
    uint64_t active_slots_ptr;
    uint64_t target_pos_ptr;
    uint32_t B;
    uint32_t mode;
};

struct V41DeltaRollbackArgsHost {
    uint64_t delta_buf_ptr = 0ULL;
    uint64_t active_slots_ptr = 0ULL;
    uint64_t slot_pos_ptr = 0ULL;
    uint64_t slot_flags_ptr = 0ULL;
    uint64_t engram_hist_ptr = 0ULL;
    uint64_t partial_kv_ptr = 0ULL;
    uint64_t partial_gate_ptr = 0ULL;
    uint64_t win_ring_ptr = 0ULL;
    uint64_t philox_seeds_ptr = 0ULL;
    uint64_t dspark_ctx_pos_ptr = 0ULL;
    uint64_t dspark_ctx_ring_ptr = 0ULL;
    uint64_t state_pool_ptr = 0ULL;
    uint64_t dspark_conf_logits_ptr = 0ULL;
    uint64_t dspark_conf_probs_ptr = 0ULL;
    uint64_t dspark_draft_toks_ptr = 0ULL;
    uint64_t dspark_draft_lse_ptr = 0ULL;
    uint64_t dspark_draft_logp_ptr = 0ULL;
    uint64_t dspark_seed_toks_ptr = 0ULL;
    uint64_t dspark_acc_counts_ptr = 0ULL;
    uint64_t dspark_mk_embed_hist_ptr = 0ULL;
    uint32_t B = 0u;
    uint32_t R_max = 0u;
    uint32_t num_layers = 0u;
    uint32_t slot_stride_bytes = 0u;
    uint32_t dspark_max_slots = 0u;
    uint32_t restore_slot_mask = 0u;
    uint32_t trans_b_cap = 0u;
    uint32_t _pad0 = 0u;
};
static_assert(sizeof(V41DeltaRollbackArgsHost) == 192u, "V41DeltaRollbackArgsHost size must match MSL V41DeltaRollbackArgs");

// Per-CB-slot flight metadata (replaces 1-deep scalar verify_stage_pending / dspark_prev_draft_*!)
struct SlotFlightState {
    bool in_flight = false;
    uint64_t cycle_id = 0ULL;
    uint64_t signal_val = 0ULL;
    bool verify_stage_pending = false;
    uint32_t verify_stage_B = 0u;
    uint32_t verify_stage_R_uniform = 0u;
    bool verify_stage_has_seq_offsets = false;
    std::vector<uint16_t> verify_stage_slots;
    bool drafted = false;
    bool is_stochastic = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0u;
    float min_p = 0.0f;
    uint32_t min_keep = 1u;
    uint32_t k_steps = 0u;
    uint32_t r_max_snapshot = 0u;
    bool advances_r1_pos_delta = false;
    std::vector<uint16_t> active_slots;
    bool has_rollback_snapshot = false;
};

inline constexpr uint32_t kDsparkCaptureMaxRows = kVerifyStageCapM; // 512u (NP-3 unified M_cap=512!)
inline constexpr uint32_t kVerifyCaptureCapM    = kVerifyStageCapM; // 512u (NP-3 unified M_cap=512!)

struct VerifySlotSnapshot {
    bool valid = false;
    int32_t before_pos = -1;
    uint32_t seq_len = 0;
    uint32_t seq_offset = 0;
    uint32_t num_layers = 0;
    std::array<int64_t, kEngramHistoryDepth> engram_hist{{-1LL, -1LL, -1LL}};
    std::vector<uint8_t> saved_win_ring;
    std::array<std::vector<float>, kNumRatio2SrcLayers> verify_raw_kv;
    std::array<std::vector<float>, kNumRatio2SrcLayers> verify_raw_gate;
};

// Host in-memory Engram table fallback for fast multi-layer parity tests (mirrors DiskStreamEngramReader format)
struct HostMemoryEngramTable {
    bool loaded = false;
    uint64_t num_rows = 0;
    std::vector<uint8_t> weight_fp8; // [num_rows, 256]
    std::vector<uint8_t> scales_u8;  // [num_rows, 8]
};

// Owned Metal buffers for 1 loaded layer
struct OwnedLayerBuffers {
    bool loaded = false;
    bool wo_a_is_bf16 = false;
    bool has_engram = false;
    bool has_compressor = false;
    bool has_indexer = false;
    bool has_idx_wk = false;
    uint16_t e3m3_family_mask = 0u; // UP6-P2: bit per DenseE3m3Family packed as 7xu32 E3M3
    // UP6-TB1: Track B opt-in dense MXFP6 E2M3 single-slab flag (STRICTLY false by default).
    bool dense_e2m3_active = false;
    uint32_t dense_e2m3_wfmt = 0u; // kP4FmtE4M3Fn (0) when inactive
    bool dense_e2m3_reuse_s_orig = false;
    bool wo_a_e2m3_active = false;

    id<MTLBuffer> wq_a_w = nil, wq_a_s2d = nil;
    id<MTLBuffer> wkv_w = nil, wkv_s2d = nil;
    id<MTLBuffer> wq_b_w = nil, wq_b_s2d = nil;
    id<MTLBuffer> wo_a_w = nil, wo_a_s2d = nil; // wo_a_w holds BF16 if wo_a_is_bf16
    id<MTLBuffer> wo_b_w = nil, wo_b_s2d = nil;
    id<MTLBuffer> q_norm = nil, kv_norm = nil, attn_sinks = nil;
    id<MTLBuffer> attn_norm = nil, ffn_norm = nil;
    id<MTLBuffer> hc_attn_fn = nil, hc_attn_base = nil, hc_attn_scale = nil;
    id<MTLBuffer> hc_ffn_fn = nil, hc_ffn_base = nil, hc_ffn_scale = nil;
    id<MTLBuffer> gate_w = nil, gate_b = nil, gate_b_vl = nil;
    id<MTLBuffer> w13_tiles = nil, w2_tiles = nil;
    id<MTLBuffer> w13_b2_csr = nil, w2_b2_csr = nil;
    // UP6-P4 K-outer W2 buffers (allocated ONLY when opt_in_moe_w32_skip && L3..L37)
    id<MTLBuffer> w2_kouter_tiles = nil, w2_kouter_scales = nil;
    id<MTLBuffer> w2_kouter_dir = nil, w2_kouter_base_nt_1b = nil;
    id<MTLBuffer> w2_kouter_col_norms_fp8 = nil, w2_kouter_b1_partials = nil;
    id<MTLBuffer> shared_w1_w = nil, shared_w1_s2d = nil;
    id<MTLBuffer> shared_w3_w = nil, shared_w3_s2d = nil;
    id<MTLBuffer> shared_w2_w = nil, shared_w2_s2d = nil;
    id<MTLBuffer> comp_wkv = nil, comp_wgate = nil, comp_norm = nil;
    id<MTLBuffer> idx_wq_b_w = nil, idx_wq_b_s2d = nil;
    id<MTLBuffer> idx_wk = nil, idx_k_norm = nil, idx_weights_proj = nil;
    id<MTLBuffer> engram_wkv_w = nil, engram_wkv_s2d = nil;
    id<MTLBuffer> engram_qw = nil, engram_kw = nil;
    id<MTLBuffer> dv_dense_slab = nil; // UP6-P1: 1 contiguous slab behind LayerWeightPtrs::_reserved[4]
};

// Reusable forward-step scratch arena (registered in ResidencyArena Set 24 alongside P2 scratch)
struct ForwardScratchArena {
    uint32_t cap_tokens = 0;
    uint32_t cap_emit_logits = 0;
    uint32_t cap_vocab = 0;
    uint32_t cap_experts = 0;
    uint32_t cap_prefill_pool = 0;
    uint32_t cap_p6_win_total = 0;
    uint32_t cap_p6_pool_total = 0;
    uint32_t cap_capture_taps = 0;

    // Staging / parameter ring buffer (64-byte aligned bump allocator per CB, 16 MiB)
    id<MTLBuffer> arg_ring = nil;
    uint64_t      arg_ring_cap = 0;

    // Token / metadata buffers (UnifiedStepMeta embeds MultiSeqMeta at offset 0!)
    id<MTLBuffer> input_ids = nil;
    id<MTLBuffer> image_mask = nil;
    id<MTLBuffer> positions = nil;
    id<MTLBuffer> active_slots = nil;
    id<MTLBuffer> step_hdr = nil;
    id<MTLBuffer> ms_meta = nil; // Sized to sizeof(UnifiedStepMeta) = 45,056 B!
    id<MTLBuffer> emit_map = nil;

    // Residual & mHC ping-pong buffers (single in-place h4_a = h4_io!)
    id<MTLBuffer> embed_bf = nil;     // [M, 5120]
    id<MTLBuffer> h4_a = nil;         // [M, 4, 5120] (in-place h4_io; h4_b eliminated by UP6-P7!)
    id<MTLBuffer> pre_a = nil;        // [M, 4] fp32
    id<MTLBuffer> pre_b = nil;        // [M, 4] fp32
    id<MTLBuffer> post_a = nil;       // [M, 4] fp32
    id<MTLBuffer> post_b = nil;       // [M, 4] fp32
    id<MTLBuffer> comb_a = nil;       // [M, 16] fp32
    id<MTLBuffer> comb_b = nil;       // [M, 16] fp32
    id<MTLBuffer> mhc_pre_bf = nil;   // [M, 5120]
    id<MTLBuffer> mhc_partial = nil;  // [M, 160, 26] fp32 (and >= 3,200 B disjoint B=1 layout: CL 0..19,20,21,22..24)
    id<MTLBuffer> x_cur = nil;        // [M, 5120]
    id<MTLBuffer> xq_cur = nil;       // [M, 5120]
    id<MTLBuffer> sub_out = nil;      // [M, 5120] (attn_out / ffn_out)

    // Attention & P4 dense scratch (dead qr_norm deleted in NP-5; -210/-419 MB!)
    id<MTLBuffer> qr_raw = nil;       // [M, 1280]
    id<MTLBuffer> kv_raw = nil;       // [M, 512]
    id<MTLBuffer> qr_aq = nil;        // [M, 1280]
    id<MTLBuffer> win_packed = nil;   // [M, 528]
    id<MTLBuffer> q_buf = nil;        // [M, 64, 512]
    id<MTLBuffer> attn_grouped = nil; // [M, 8, 4096]
    id<MTLBuffer> wo_a_out = nil;     // [M, 8192]
    id<MTLBuffer> p4_splitk = nil;    // 64 MiB Split-K scratch: [0..48 MiB) pre/post + [48..64 MiB) idx_wq_b!
    id<MTLBuffer> engram_splitk = nil;// 18.75 MiB dedicated Engram Split-K scratch (zero L1/L14 collision!)

    // Compressor & P5 Indexer scratch
    id<MTLBuffer> comp_kv_f32 = nil;       // [M, 512] fp32
    id<MTLBuffer> comp_gate_f32 = nil;     // [M, 512] fp32
    id<MTLBuffer> comp_pooled_f32 = nil;   // [max(M, 256*cap_comp), 512] fp32
    id<MTLBuffer> comp_src_idx = nil;      // [M] uint32
    id<MTLBuffer> comp_pos = nil;          // [M] int32
    id<MTLBuffer> comp_dest_slot = nil;    // [M] uint16
    id<MTLBuffer> comp_dest_cidx = nil;    // [M] uint32
    id<MTLBuffer> comp_latent_bf = nil;    // [M, 512] bf16
    id<MTLBuffer> comp_packed_288 = nil;   // [M, 288] uint8
    id<MTLBuffer> idx_k_raw = nil;         // [M, 128] bf16
    id<MTLBuffer> idx_k_packed_68 = nil;   // [M, 68] uint8
    id<MTLBuffer> idx_q = nil;             // [M, 32, 128] bf16 (kIndexerWqB output)
    id<MTLBuffer> idx_q_mx4 = nil;         // UP6-P5: split-plane MXFP4 [M, 32, 64] FP4 + [M, 32, 4] UE8M0 (-73.4% vs BF16!)
    id<MTLBuffer> idx_w_f32 = nil;         // [M, 32] fp32
    id<MTLBuffer> idx_vis = nil;           // [256] int32
    id<MTLBuffer> idx_topk = nil;          // [M, 512] int32
    id<MTLBuffer> idx_topk_compact = nil;  // [M, 512] uint32 (compact P6 gather indices)
    id<MTLBuffer> idx_topk_sc_u16 = nil;   // [min(M, kVerifyMetaCapM), 512] uint16 (NP-2 0-rescore merge)
    id<MTLBuffer> idx_blocks = nil;        // [M, 2048] int32
    id<MTLBuffer> idx_blocks_sc_u16 = nil; // [min(M, kVerifyMetaCapM), 2048] uint16 (NP-2 L20 eviction fix)
    id<MTLBuffer> idx_scores_u16 = nil;    // P5 decode / postcand scores
    id<MTLBuffer> idx_split_hist = nil;
    id<MTLBuffer> idx_lo_hists = nil;
    id<MTLBuffer> idx_meta = nil;
    id<MTLBuffer> idx_prefill_ring = nil;  // Bounded P5 prefill ring scratch

    // P6 Prefill sequence gather / unpack scratch
    id<MTLBuffer> p6_seq_win = nil;        // [M + 128, 528]
    id<MTLBuffer> p6_seq_pool = nil;       // [cap_prefill_pool, 288]
    id<MTLBuffer> p6_unpack_loc = nil;     // [M + 128, 512] bf16
    id<MTLBuffer> p6_unpack_pool = nil;    // [cap_prefill_pool, 512] bf16

    // Engram scratch (disk-stream pre-gathered BF16 or RAM ECF4 gathered BF16)
    id<MTLBuffer> engram_rows_bf[kNumEngramLayers] = {nil, nil}; // [M, 6144] bf16
    id<MTLBuffer> engram_rows_aq = nil;    // [M, 6144] bf16
    id<MTLBuffer> engram_kv = nil;         // [M, 25600] bf16
    id<MTLBuffer> engram_row_ids[kNumEngramLayers] = {nil, nil}; // [M, 24] uint32

    // Gate + MoE + Shared scratch
    id<MTLBuffer> gate_logits = nil;       // [M, E] fp32
    id<MTLBuffer> gate_topk_idx = nil;     // [M, 6] int32
    id<MTLBuffer> gate_topk_wt = nil;      // [M, 6] fp32
    id<MTLBuffer> gate_f2b_done = nil;     // 4096 B lock-free atomic counters for F2b parallel top-6!
    id<MTLBuffer> shared_mid = nil;        // [M, 2304] bf16
    id<MTLBuffer> shared_out = nil;        // [M, 5120] bf16
    id<MTLBuffer> moe_x_sorted = nil;
    id<MTLBuffer> moe_hq = nil;
    id<MTLBuffer> moe_y_sorted = nil;
    id<MTLBuffer> moe_counts = nil;
    id<MTLBuffer> moe_offsets = nil;
    id<MTLBuffer> moe_cursor = nil;
    id<MTLBuffer> moe_tok_sorted = nil;
    id<MTLBuffer> moe_rw_sorted = nil;
    id<MTLBuffer> moe_inv_order = nil;
    id<MTLBuffer> moe_tiles_bucket = nil;
    id<MTLBuffer> moe_indirect_args = nil;
    id<MTLBuffer> moe_b1_out_routed = nil;
    id<MTLBuffer> moe_b1_sh_g = nil;
    id<MTLBuffer> moe_b1_sh_u = nil;
    id<MTLBuffer> moe_b1_sh_w2 = nil;

    // Final norm & output logits
    id<MTLBuffer> final_h_bf = nil;        // [M, 5120] bf16
    id<MTLBuffer> logits_fp32 = nil;       // [M, vocab] fp32

    // Option A MTP / D-Spark pre-layer tap capture & lazy verify snapshot raw KV/gate buffers
    id<MTLBuffer> dspark_capture = nil;    // [512, cap_capture_taps, 5120] bf16
    id<MTLBuffer> captured_topk = nil;     // UP5-P1: [3, 512, 512] int32 (3.00 MiB)
    bool verify_allocated = false;         // Lazy allocation gate for all 25 verify_* buffers (UP6-P7)
    id<MTLBuffer> verify_raw_kv = nil;     // [3, 512, 512] fp32 (3.00 MiB)
    id<MTLBuffer> verify_raw_gate = nil;   // [3, 512, 512] fp32 (3.00 MiB)

    // Option 3B (O3B-P1) / NP-3 Fast Multi-Token Verify Attention + Transactional VerifyStageBuffer
    uint32_t verify_max_b = 32u;
    uint32_t verify_max_u = 4096u;
    uint32_t verify_union_idx_rows = 131072u; // Unshrunk >= 512 KiB (131,072 * 4 B) so ZKC-A stays active even at 32 MiB pool!
    uint32_t verify_pool_bf_rows = 65536u;    // NP-3 Wave 1 default: 64 MiB (65,536 rows; 96 MiB = 98,304 rows for R=12..16)
    uint32_t verify_total_pool_rows = 65536u; // Alias tracking allocated verify_pool_bf row capacity
    uint32_t verify_win_stride = 192u;        // 128 prior + up to 64 tree nodes
    id<MTLBuffer> verify_union_idx = nil;        // [verify_union_idx_rows] int32 (unshrunk >= 512 KiB!)
    id<MTLBuffer> verify_union_qmask = nil;      // [verify_union_idx_rows] uint64
    id<MTLBuffer> verify_union_cnt = nil;        // [2 * verify_max_b] uint32 ([0..B)=U, [B..2*B)=U_comm)
    id<MTLBuffer> verify_union_base = nil;       // [(kVerifyZkcMaxMicrobatches + 1) * kVerifyZkcBaseStride] uint32
    id<MTLBuffer> verify_zkc_ind = nil;          // [kVerifyZkcIndSlots * 3] uint32 (256 B) indirect dispatch triples
    id<MTLBuffer> verify_scratch_k = nil;        // [2 * verify_union_idx_rows] int32
    id<MTLBuffer> verify_scratch_m = nil;        // [2 * verify_union_idx_rows] uint64
    id<MTLBuffer> verify_win_bf = nil;           // [B, win_stride, 512] bf16
    id<MTLBuffer> verify_pool_bf = nil;          // [verify_pool_bf_rows, 512] bf16 (64 MiB default / 96 MiB R=12..16)
    id<MTLBuffer> verify_topk_u32 = nil;         // [kVerifyMetaCapM, 512] uint32
    id<MTLBuffer> verify_tree_mask_u64 = nil;    // [kVerifyMetaCapM] uint64
    id<MTLBuffer> verify_tree_depth_u16 = nil;   // [kVerifyMetaCapM] uint16
    id<MTLBuffer> verify_seq_offsets = nil;      // [kMaxBatch + 1] uint32
    id<MTLBuffer> verify_seq_lens = nil;         // [kMaxBatch] uint32
    id<MTLBuffer> verify_vis_per_q = nil;        // [kVerifyMetaCapM] int32

    // Transactional VerifyStageBuffer (Set 24 persistent_step, ~12.8 MiB @ M=kVerifyStageCapM(512))
    id<MTLBuffer> verify_stage_desc = nil;       // V41VerifyStageBufferDesc (128 B)
    id<MTLBuffer> verify_stage_slot_hdrs = nil;  // [32] V41VerifyStageSlotHeader
    id<MTLBuffer> verify_stage_win_ring = nil;   // [kVerifyStageCapM, kNumLayers, 528]
    id<MTLBuffer> verify_stage_comp_kv = nil;    // [4, kVerifyStageCapM, 288]
    id<MTLBuffer> verify_stage_idx = nil;        // [4, kVerifyStageCapM, 68]
    id<MTLBuffer> verify_stage_partial_kv = nil; // [kVerifyStageCapM, 3, 512] fp32
    id<MTLBuffer> verify_stage_partial_gate = nil;// [kVerifyStageCapM, 3, 512] fp32
    id<MTLBuffer> verify_stage_engram_hist = nil;// [32, 3] int64
    id<MTLBuffer> verify_stage_acc_nodes = nil;  // [32, 64] uint16
    id<MTLBuffer> verify_stage_acc_counts = nil; // [32] uint32

    // Option 3B (O3B-P2) Fused SplitZip-12b lm_head (argmax, max_val, LSE) scratch
    id<MTLBuffer> head_blk_max_val = nil;        // [256, 2020] fp32 (also holds [12, 16160] streaming GEMV!)
    id<MTLBuffer> head_blk_max_idx = nil;        // [256, 2020] uint32
    id<MTLBuffer> head_blk_sum_exp = nil;        // [256, 2020] fp32
    id<MTLBuffer> head_out_tok = nil;            // [256] uint32
    id<MTLBuffer> head_out_max = nil;            // [256] fp32
    id<MTLBuffer> head_out_lse = nil;            // [256] fp32

    // NP-6: T=0 greedy K=32 shortlist scratch (Set 24; ~17.4 MiB total, reuses head_blk_max_* for fallback!)
    id<MTLBuffer> t0_qa_i8 = nil;                // [256, 5120] int8 (1.25 MiB)
    id<MTLBuffer> t0_sa_kmaj = nil;              // [160, 256] float (160 KiB)
    id<MTLBuffer> t0_sx_rmaj = nil;              // [256, 192] half  (96 KiB)
    id<MTLBuffer> t0_tile_top_val = nil;         // [256, 2020 * 5] float (9.86 MiB: top-4 + block_v5 plane)
    id<MTLBuffer> t0_tile_top_idx = nil;         // [256, 2020 * 4] uint32 (7.89 MiB)
    id<MTLBuffer> t0_cand_ids = nil;             // [256, 32] uint32 (32 KiB)
    id<MTLBuffer> t0_cand_logits = nil;          // [256, 32] float  (32 KiB)
    id<MTLBuffer> t0_margin_out = nil;           // [256] float      (1 KiB)
    id<MTLBuffer> t0_margin_fail = nil;          // [256] uint32     (1 KiB)
    id<MTLBuffer> t0_fail_row_ids = nil;         // [256] uint32     (1 KiB)
    id<MTLBuffer> t0_fail_ind_args = nil;        // [6] uint32       (24 B)

    // Option 3B (O3B-P3) Native DSpark draft runtime scratch (lives in Set 24)
    id<MTLBuffer> dspark_seed_toks = nil;        // [32] int32
    // UP7-P5 K_sched=1 anchor vs Markov cur_tok separation (+768 B = 2 * 3 * 32 * 4 B)
    id<MTLBuffer> dspark_anchor_tok = nil;       // [3][32] int32 (384 B, immutable K_sched=1 anchor!)
    id<MTLBuffer> dspark_mk_cur_tok = nil;       // [3][32] int32 (384 B, mutable Markov step cur_tok!)
    id<MTLBuffer> dspark_draft_toks = nil;       // [32, 8] int32
    id<MTLBuffer> dspark_draft_lse = nil;        // [32, 8] fp32
    id<MTLBuffer> dspark_draft_logp = nil;       // [32, 8] fp32
    id<MTLBuffer> dspark_mk_embed_hist = nil;    // [32, 8, 256] bf16
    id<MTLBuffer> dspark_conf_logits_ring = nil; // contiguous [3][32, 8] fp32 (3,072 B, NP-8 x NP-1, outside V41CycleReadout!)
    id<MTLBuffer> dspark_conf_probs = nil;       // [32, 8] fp32
    id<MTLBuffer> dspark_base_logits = nil;      // [align64(32*5), kVocabSize] fp32
    // UP7-P5 K_sched=1 T>0 ping-pong buffers (allocated ONLY when ksched1_t_gt0_enabled == true -> 0 B @ K_sched=0!)
    id<MTLBuffer> dspark_base_logits_pp[2] = {nil, nil};
    id<MTLBuffer> dspark_draft_lse_pp[2] = {nil, nil};
    id<MTLBuffer> dspark_draft_toks_pp[2] = {nil, nil};
    id<MTLBuffer> dspark_draft_kv = nil;         // [512, 512] bf16
    id<MTLBuffer> dspark_main_in = nil;          // [512, 15360] bf16 (15.00 MiB; kVerifyStageCapM, 3-tap gather & UP3-P4 B8 Option D tiled drain)
    id<MTLBuffer> dspark_main_x = nil;           // [kVerifyStageCapM, 5120] bf16 (main_norm(main_proj(3-taps)))
    id<MTLBuffer> dspark_main_kv[kDsparkNumLayers] = {nil, nil, nil}; // 3x [kVerifyStageCapM, 512] bf16 (race-free concurrent mtp.{0,1,2}.wkv!)
    id<MTLBuffer> dspark_row_offsets = nil;      // [33] uint32 (acc_row_offsets for append_context)
    id<MTLBuffer> dspark_acc_src_mrow = nil;     // [kVerifyStageCapM] uint32 (accepted target m_row indices)
    id<MTLBuffer> dspark_indirect_args = nil;    // NP-8: 8 x 12 B MTLDispatchThreadgroupsIndirectArguments (total_acc compaction)
    id<MTLBuffer> dspark_draft_tok_ids = nil;    // [160] int32 (B * width: seed + noise)
    id<MTLBuffer> dspark_draft_row_offs = nil;   // [33] uint32 (b * width)
    id<MTLBuffer> dspark_tok_to_batch = nil;     // [512] uint16
    id<MTLBuffer> dspark_tok_pos = nil;          // [512] int32
    id<MTLBuffer> dspark_h_pre_bf = nil;         // [160, 5120] bf16 (pre-norm MTP-2 hidden for ConfidenceHead)
    id<MTLBuffer> dspark_h_norm_bf = nil;        // [512, 5120] bf16 (kDsparkMaxTokensTn >= max(16, align64(t_n)))
    // NP-9: 16,160 B/row xgrammar bitmask scratch (512 * 16,160 = 7.89 MiB) for spare slots 17..19
    id<MTLBuffer> grammar_bitmask_buf = nil;     // [kVerifyStageCapM, 4040] int32 (7.89 MiB)
    id<MTLBuffer> grammar_row_active_buf = nil;  // [kVerifyStageCapM] uint32
    id<MTLBuffer> empty_mask_rows_buf = nil;     // [kMaxBatch] uint32 (covers full batch B <= 256)
    id<MTLBuffer> wo_b_lora_mid = nil;           // [cap_tokens, 128] fp32 (isolated wo_b LoRA intermediate in Set 24)

    // UP4-P10: [3]-ringed (kVerifyStageCapM=512, kP9GrammarWordsPerRow=4040) uint32 verify grammar bitmask
    // 3 * 512 * 4040 * 4 B = 24,821,760 B (23.671875 MiB), exact 256 B slot alignment.
    id<MTLBuffer> verify_grammar_bitmask_ring = nil;
    uint64_t      verify_grammar_slot_stride_bytes = 0;

    // UP4-P1: 3-lane arg_ring[3] (3 x 4 MiB = 12 MiB total; lane 0 aliases arg_ring)
    std::array<id<MTLBuffer>, IntegratedForwardEngine::kNumEncodeLanes> arg_ring_lanes = {nil, nil, nil};
    std::array<uint64_t, IntegratedForwardEngine::kNumEncodeLanes> arg_ring_lane_caps = {0ULL, 0ULL, 0ULL};

    // NP-1 3-slot rings [3] for ALL host-written staging, readbacks, ms_meta, engram, mhc_partial,
    // verify_seq_offsets, and delta rollback snapshots (active slot aliases kept for 100% caller compatibility).
    uint32_t active_ring_slot = 0u;
    std::array<id<MTLBuffer>, kNumDescriptorSlots> arg_ring_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> input_ids_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> image_mask_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> positions_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> active_slots_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> step_hdr_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> ms_meta_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> emit_map_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> mhc_partial_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_seq_offsets_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_seq_lens_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_tree_mask_u64_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_tree_depth_u16_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_stage_desc_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_stage_slot_hdrs_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_stage_acc_nodes_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> verify_stage_acc_counts_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> engram_row_ids_slots[kNumEngramLayers]{};
    std::array<id<MTLBuffer>, kNumEngramLayers>    engram_rows_bf_ring[kNumDescriptorSlots]{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_draft_toks_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_draft_lse_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_draft_logp_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_mk_embed_hist_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_conf_probs_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_seed_toks_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_row_offsets_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_draft_tok_ids_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_draft_row_offs_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_tok_to_batch_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_tok_pos_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> head_out_tok_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> head_out_max_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> head_out_lse_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> dspark_capture_slots{};
    std::array<id<MTLBuffer>, kNumDescriptorSlots> delta_rollback_slots{}; // [3] per-slot B=32 delta rollback buffers
    uint32_t delta_rollback_slot_stride = 0u;
    uint32_t delta_rollback_r_cap = 16u;
    // [2]-ring dspark_base_logits (+78.906 MiB lazily allocated ONLY when T>0 2-deep is enabled!)
    id<MTLBuffer> dspark_base_logits_slot1 = nil;

    // Select active ring slot s in {0, 1, 2} updating all active convenience aliases cleanly
    void bind_ring_slot(uint32_t slot) noexcept {
        const uint32_t s = slot % kNumDescriptorSlots;
        active_ring_slot = s;
        if (arg_ring_slots[s] != nil) arg_ring = arg_ring_slots[s];
        if (input_ids_slots[s] != nil) input_ids = input_ids_slots[s];
        if (image_mask_slots[s] != nil) image_mask = image_mask_slots[s];
        if (positions_slots[s] != nil) positions = positions_slots[s];
        if (active_slots_slots[s] != nil) active_slots = active_slots_slots[s];
        if (step_hdr_slots[s] != nil) step_hdr = step_hdr_slots[s];
        if (ms_meta_slots[s] != nil) ms_meta = ms_meta_slots[s];
        if (emit_map_slots[s] != nil) emit_map = emit_map_slots[s];
        if (mhc_partial_slots[s] != nil) mhc_partial = mhc_partial_slots[s];
        if (verify_seq_offsets_slots[s] != nil) verify_seq_offsets = verify_seq_offsets_slots[s];
        if (verify_seq_lens_slots[s] != nil) verify_seq_lens = verify_seq_lens_slots[s];
        if (verify_tree_mask_u64_slots[s] != nil) verify_tree_mask_u64 = verify_tree_mask_u64_slots[s];
        if (verify_tree_depth_u16_slots[s] != nil) verify_tree_depth_u16 = verify_tree_depth_u16_slots[s];
        if (verify_stage_desc_slots[s] != nil) verify_stage_desc = verify_stage_desc_slots[s];
        if (verify_stage_slot_hdrs_slots[s] != nil) verify_stage_slot_hdrs = verify_stage_slot_hdrs_slots[s];
        if (verify_stage_acc_nodes_slots[s] != nil) verify_stage_acc_nodes = verify_stage_acc_nodes_slots[s];
        if (verify_stage_acc_counts_slots[s] != nil) verify_stage_acc_counts = verify_stage_acc_counts_slots[s];
        for (uint32_t t = 0u; t < kNumEngramLayers; ++t) {
            if (engram_row_ids_slots[t][s] != nil) engram_row_ids[t] = engram_row_ids_slots[t][s];
            if (engram_rows_bf_ring[s][t] != nil) engram_rows_bf[t] = engram_rows_bf_ring[s][t];
        }
        if (dspark_draft_toks_slots[s] != nil) dspark_draft_toks = dspark_draft_toks_slots[s];
        if (dspark_draft_lse_slots[s] != nil) dspark_draft_lse = dspark_draft_lse_slots[s];
        if (dspark_draft_logp_slots[s] != nil) dspark_draft_logp = dspark_draft_logp_slots[s];
        if (dspark_mk_embed_hist_slots[s] != nil) dspark_mk_embed_hist = dspark_mk_embed_hist_slots[s];
        if (dspark_conf_probs_slots[s] != nil) dspark_conf_probs = dspark_conf_probs_slots[s];
        if (dspark_seed_toks_slots[s] != nil) dspark_seed_toks = dspark_seed_toks_slots[s];
        if (dspark_row_offsets_slots[s] != nil) dspark_row_offsets = dspark_row_offsets_slots[s];
        if (dspark_draft_tok_ids_slots[s] != nil) dspark_draft_tok_ids = dspark_draft_tok_ids_slots[s];
        if (dspark_draft_row_offs_slots[s] != nil) dspark_draft_row_offs = dspark_draft_row_offs_slots[s];
        if (dspark_tok_to_batch_slots[s] != nil) dspark_tok_to_batch = dspark_tok_to_batch_slots[s];
        if (dspark_tok_pos_slots[s] != nil) dspark_tok_pos = dspark_tok_pos_slots[s];
        if (head_out_tok_slots[s] != nil) head_out_tok = head_out_tok_slots[s];
        if (head_out_max_slots[s] != nil) head_out_max = head_out_max_slots[s];
        if (head_out_lse_slots[s] != nil) head_out_lse = head_out_lse_slots[s];
        if (dspark_capture_slots[s] != nil) dspark_capture = dspark_capture_slots[s];
    }

    std::vector<id<MTLBuffer>> all_buffers;
};

// UP4-P1 (RT2-D4-01): Zero-Copy PrefillBank[0] isolating Prefill scratch addresses
// from Decode (Set 24a) via ArgRingBump -> 0 B / 0.000 ms spill on preemption while keeping
// hc_post_only deferred (-12.24 GiB per 40L chunk)!
struct PrefillScratchBank {
    uint32_t cap_tokens = 0u;
    uint32_t max_ctx_tokens = 0u;
    uint32_t s_tile_cap = 2048u;
    bool     is_asymmetric_short = false;

    id<MTLBuffer> h4_a = nil;
    id<MTLBuffer> pre_a = nil;
    id<MTLBuffer> pre_b = nil;
    id<MTLBuffer> post_a = nil;
    id<MTLBuffer> post_b = nil;
    id<MTLBuffer> comb_a = nil;
    id<MTLBuffer> comb_b = nil;
    id<MTLBuffer> image_mask = nil;
    id<MTLBuffer> ms_meta = nil;
    id<MTLBuffer> idx_prefill_ring = nil;
    id<MTLBuffer> dspark_capture = nil;
    std::array<id<MTLBuffer>, kNumEngramLayers> engram_row_ids = {nil, nil};
    std::vector<id<MTLBuffer>> all_buffers;
};

// NP-7 (RT1-D5-17 / C4 + Pre-Test Audit #1/#4/#15): Dedicated FlowPrefill checkpoint strictly
// OUTSIDE h4_a/b and Set 24 decode coloring, registered inside Set 24's MTLResidencySet!
// Preserves h4 (160 MiB), pre (64 KiB), post (64 KiB), comb (256 KiB), idx_topk (8 MiB),
// optional engram_rows_bf[1] (+48 MiB), idx_blocks (+32 MiB), and dspark_capture (+7.5/15 MiB for L37..39!).
struct FlowPrefillSlotCheckpoint {
    bool     valid = false;
    uint16_t slot_id = 0u;
    uint32_t cap_m = 0u;
    uint32_t M = 0u;
    uint32_t saved_m_live = 0u;
    uint32_t next_layer = 0u;
    uint32_t cur_global_row_off = 0u;
    uint32_t idx_topk_row_base = 0u;
    uint32_t idx_blocks_row_base = 0u;
    uint32_t last_kv_src_c_len_max = 0u;
    uint32_t seq_pooled_count0 = 0u;
    bool     has_deferred_post = false;
    bool     has_idx_topk_saved = false;
    bool     has_l14_engram_saved = false;
    bool     has_idx_blocks_saved = false;
    bool     has_dspark_capture_saved = false;
    bool     has_staged_engram_hist = false;
    std::array<int64_t, kEngramHistoryDepth> staged_engram_hist{{-1LL, -1LL, -1LL}};
    bool     need_gpu_engram_hist_commit = false;
    uint32_t ced_tail_mode = 0u;
    uint32_t ced_total_prompt_len = 0u;
    uint64_t total_allocated_bytes = 0ULL;

    id<MTLBuffer> h4_ckpt = nil;              // [M, 4, 5120] bf16 (160.00 MiB @ 4K)
    id<MTLBuffer> pre_ckpt = nil;             // [M, 4] fp32 (64 KiB @ 4K)
    id<MTLBuffer> post_ckpt = nil;            // [M, 4] fp32 (64 KiB @ 4K)
    id<MTLBuffer> comb_ckpt = nil;            // [M, 16] fp32 (256 KiB @ 4K)
    id<MTLBuffer> idx_topk_ckpt = nil;        // [M, 512] uint32 (8.00 MiB @ 4K, Audit #1)
    id<MTLBuffer> engram_l14_ckpt = nil;      // [M, 6144] bf16 (48.00 MiB @ 4K, when keep_l14)
    id<MTLBuffer> idx_blocks_ckpt = nil;      // [M, 2048] int32 (32.00 MiB @ 4K, when L20..L36)
    id<MTLBuffer> dspark_capture_ckpt = nil;  // [256, 3, 5120] bf16 (7.50 MiB, when L37..L39 C4!)
    std::vector<id<MTLBuffer>> all_buffers;
};

struct IntegratedForwardEngine::Impl {
    Metal41Runtime* runtime = nullptr;
    std::string native_root;

    // All 8 Pillar dispatchers sharing P1's single MTLDevice, MTL4CommandQueue (q4), & MTL4Compiler
    omlx::v41::StatePoolManager p2_pool;
    omlx::v41::DecodeAttnDispatcher p2_attn;
    omlx::v41::moe::MoeDispatcher p3_moe;
    omlx::v41::p4::DenseMxfp8Dispatcher p4_dense;
    omlx::v41::p4::WoBLoraDispatcher wo_b_lora;
    omlx::v41::p5::Metal41P5IndexerDispatcher p5_indexer;
    omlx::v41::csa2::Csa2W0P2v3Dispatcher p6_csa2;
    std::unique_ptr<omlx::v41::urp::O56UrpDispatcher> o56_urp; // null unless OMLX_V41_P5_URP_ENABLE=1 (0 B when off)
    id<MTLResidencySet> o56_urp_private_set = nil;             // URP's Private scratch, an external set in the arena
    omlx::v41::codecs::P7MetalPipelines p7_codecs;
    v41::p8::MhcGateMultiSeqDispatcher p8_mhc;
    // Track B TB-4 strictly lazy Dual-ANE T4 (L20..L39) fallback engine (zero work when OFF)
    v41::tb4::DualAneT4Engine tb4_ane;

    // P1 Glue PSOs compiled via shared MTL4Compiler + MTL4Archive from shaders/p1_barriers_common.metal
    id<MTLLibrary> p1_glue_lib = nil;
    id<MTLComputePipelineState> pso_init_h4 = nil;
    id<MTLComputePipelineState> pso_attn_mid = nil;
    id<MTLComputePipelineState> pso_bf16_linear = nil;
    id<MTLComputePipelineState> pso_bf16_linear_nax = nil;
    id<MTLComputePipelineState> pso_comp_pack_288 = nil;
    id<MTLComputePipelineState> pso_idx_q_rope_aq = nil;
    id<MTLComputePipelineState> pso_quant_q_buf_mxfp8 = nil; // UP6-TB3 opt-in (OFF by default)
    id<MTLComputePipelineState> pso_idx_k_pack_68 = nil;
    id<MTLComputePipelineState> pso_add_bf16 = nil;
    id<MTLComputePipelineState> pso_act_quant_mxfp8 = nil;
    id<MTLComputePipelineState> pso_final_norm = nil;
    id<MTLComputePipelineState> pso_prefill_append = nil;
    id<MTLComputePipelineState> pso_prefill_gather_kv = nil;
    id<MTLComputePipelineState> pso_wo_a_bf16_aq = nil;
    id<MTLComputePipelineState> pso_wo_a_bf16_nax_aq = nil;
    id<MTLComputePipelineState> pso_fill_identity_topk = nil;
    id<MTLComputePipelineState> pso_capture_h4_mean = nil;
    id<MTLComputePipelineState> pso_capture_h4_mean_ms = nil;
    id<MTLComputePipelineState> pso_prefill_gather_topk_compact = nil;
    id<MTLComputePipelineState> pso_copy_verify_kv_gate = nil;
    id<MTLComputePipelineState> pso_stage_verify_rows = nil;
    id<MTLComputePipelineState> pso_tree_compress_r2 = nil;
    id<MTLComputePipelineState> pso_dspark_prep_meta = nil;
    id<MTLComputePipelineState> pso_dspark_gather_3taps = nil;
    id<MTLComputePipelineState> pso_rmsnorm_bf16 = nil;
    id<MTLComputePipelineState> pso_logits_row_argmax_lse = nil;
    id<MTLComputePipelineState> pso_verify_merge_staged_idx = nil;
    // Track B TB-2 Opt-In SoA-128 Pack/Append/RHT-512/B2-Rope/Stage/Compact PSOs (NEVER invoked when OFF!)
    id<MTLComputePipelineState> pso_comp_pack_turbo = nil;
    id<MTLComputePipelineState> pso_append_soa128 = nil;
    id<MTLComputePipelineState> pso_rht512_bf16 = nil;
    id<MTLComputePipelineState> pso_idx_k_pack_turbo2 = nil;
    id<MTLComputePipelineState> pso_turbo_b2_rope_aq = nil;
    id<MTLComputePipelineState> pso_stage_turbo_verify_rows = nil;
    id<MTLComputePipelineState> pso_build_compact_topk_ids = nil;

    id<MTLComputePipelineState> pso_advance_decode_slot_pos = nil;
    id<MTLComputePipelineState> pso_delta_rollback_snapshot = nil;
    id<MTLComputePipelineState> pso_delta_rollback_restore = nil;
    id<MTLComputePipelineState> pso_wqa_wkv_sk_attn_mid = nil;
    id<MTLComputePipelineState> pso_idx_q_sk_rope_fp4_aq = nil;
    id<MTLComputePipelineState> pso_zero_freed_pages = nil; // UP6-P8 single-dispatch uint4 zero
    id<MTLComputePipelineState> pso_up5_snapshot_topk = nil; // UP5-P1 optional captured_topk snapshot
    id<MTLComputePipelineState> pso_ssd_ring_scatter = nil;  // UP4-P7 Direct-DMA uint4 scatter kernel
    uint32_t p1_glue_pso_count = 0;
    // UP5-P1 runtime residency/aliasing guards
    bool pool_bf_dirty = false;
    bool win_ring20_stale_after_ced_skip = false;
    uint32_t up5_default_cap_taps = 3u;
    uint32_t up5_snapshot_dst_row_offset = 0u;

    struct DiskEngramTableSpec {
        bool valid = false;
        std::string weight_file;
        std::string weight_key;
        std::string scale_key;
    };

    // P7 Disk-streamed Engram default + HybridEngramController wired to P1 ResidencyArena
    omlx::v41::codecs::HybridEngramController engram_controller;
    std::array<omlx::v41::codecs::DiskStreamEngramReader, kNumEngramLayers> disk_engram;
    std::array<DiskEngramTableSpec, kNumEngramLayers> disk_engram_specs;
    std::array<HostMemoryEngramTable, kNumEngramLayers> host_engram;
    std::array<omlx::v41::codecs::P7EcfEngramMultiSlabBuffers, kNumEngramLayers> ram_engram_ecf4;
    std::array<omlx::v41::codecs::P7Tb3EngramMultiSlabBuffers, kNumEngramLayers> ram_engram_tb3;
    uint32_t tb3_engram_codec = kTb3EngramCodecNone;
    uint32_t tb3_pq_code_bytes = 16u;
    bool tb3_moe_q3_g64 = false;

    // NP-10: Canon-Mag-tANS12_2s / 2s_Par, FP6_E2M3_nz, and Huff8 32-stream embed_tokens device buffers
    struct Np10Tans2sSlabBufs {
        id<MTLBuffer> sign_u32 = nil;
        id<MTLBuffer> tans_stream = nil;
        id<MTLBuffer> sb128_offsets = nil;
        id<MTLBuffer> u16_deltas = nil;
    };
    struct Np10Tans2sTableBufs {
        bool ready = false;
        bool parallel_2t = false;
        uint32_t num_rows = 0;
        uint32_t num_slabs = 0;
        uint32_t esc_sym = 0;
        std::array<uint32_t, kEngramTotalResidencySets + 1u> row_bounds{};
        std::array<Np10Tans2sSlabBufs, kEngramTotalResidencySets> slabs{};
        id<MTLBuffer> tans_lut = nil;
        id<MTLBuffer> mag_bf16 = nil;
    };
    struct Np10Fp6NzSlabBufs {
        id<MTLBuffer> pk6 = nil;
        id<MTLBuffer> scales_2b = nil;
    };
    struct Np10Fp6NzTableBufs {
        bool ready = false;
        bool use_mse_scale = false;
        uint32_t num_rows = 0;
        uint32_t num_slabs = 0;
        std::array<uint32_t, kEngramTotalResidencySets + 1u> row_bounds{};
        std::array<Np10Fp6NzSlabBufs, kEngramTotalResidencySets> slabs{};
        id<MTLBuffer> mag_bf16_lut128 = nil;
    };
    struct Np10Huff8EmbedBufs {
        bool ready = false;
        uint32_t num_rows = 0;
        id<MTLBuffer> sm_u8 = nil;
        id<MTLBuffer> huff_stream = nil;
        id<MTLBuffer> row_off_f = nil;
        id<MTLBuffer> huff_lut = nil;
    };
    std::array<Np10Tans2sTableBufs, kNumEngramLayers> ram_engram_tans2s{};
    std::array<Np10Fp6NzTableBufs, kNumEngramLayers> ram_engram_fp6_nz{};
    Np10Huff8EmbedBufs huff8_embed{};
    std::vector<id<MTLBuffer>> sz7_shadow_bufs;

    // NP-10: Side MTL4CommandQueue q_eng + MTLEvents for M <= 256 Engram gather overlap!
    id<MTL4CommandQueue> eng_queue4 = nil;
    id<MTL4CommandAllocator> eng_l1_alloc = nil;
    id<MTL4CommandBuffer> eng_l1_cb = nil;
    id<MTL4CommandAllocator> eng_l14_alloc = nil;
    id<MTL4CommandBuffer> eng_l14_cb = nil;
    id<MTL4ArgumentTable> eng_arg_table = nil;
    id<MTL4CommandAllocator> q4_split_alloc[3] = {nil, nil, nil};
    id<MTL4CommandBuffer> q4_split_cb[3] = {nil, nil, nil};
    id<MTLEvent> ev_hash = nil;
    id<MTLEvent> ev_eng_l1 = nil;
    id<MTLEvent> ev_eng_l14 = nil;
    uint64_t eng_ev_seq = 0ULL;
    // UP6-P12 opt-in Design B (16 KiB SB-AoS, per-layer LUT, 8 B hdr, V41_ENGRAM_DESIGN_B=1)
    std::array<omlx::v41::codecs::P7DesignBEngramDeviceBuffers, kNumEngramLayers> ram_engram_designb;
    bool use_engram_designb = false;
    uint32_t engram_designb_k = 76u;
    uint32_t engram_designb_tpg = 4u;

    // Loaded Model State (supports both full 40L Option A checkpoints and N-layer parity models)
    ModelTopologyConfig topo = ModelTopologyConfig::canonical_40l();
    omlx::v41::codecs::DenseE3m3Policy e3m3_policy = omlx::v41::codecs::parse_dense_e3m3_policy_from_env();
    ModelGlobalWeightPtrs global_ptrs{};
    std::array<LayerWeightPtrs, kNumLayers> layer_ptrs{};
    std::array<MoeSparsePtrs, kNumLayers> moe_sparse_ptrs{};     // Host-readable UP6-P4 sparse descriptors (NEVER deref GPU VA _reserved[0]!)
    std::array<bool, kNumLayers> has_moe_sparse_ptrs{};
    std::array<OwnedLayerBuffers, kNumLayers> owned_layers{};

    // Global owned buffers (SplitZip-12b head & embed, NP-6 T=0 int4b shortlist, UP6-P10 INT8 head, final norm, 384 B Inline YaRN RoPE params, Engram hash tables)
    omlx::v41::codecs::P7SplitZip12DeviceBuffers sz12_embed;
    omlx::v41::codecs::P7SplitZip12DeviceBuffers sz12_head;
    omlx::v41::codecs::P7T0ShortlistDeviceBuffers t0_shortlist; // NP-6 Set 12 int4b_{g128|g64|g32} table!
    omlx::v41::codecs::P7LmHeadInt8DeviceBuffers int8_head;
    bool lm_head_dual_sz12 = false;
    id<MTLBuffer> buf_final_norm = nil;
    id<MTLBuffer> buf_inline_rope_params = nil; // Single 384 B resident V41InlineRopeParams (0 B dynamic RAM!)
    // NP-1 (RT1-D1-10): Per-CB-slot SPSC freed-pages rings [3] x 8192 (197,760 B total, 0 GPU atomics!)
    std::array<id<MTLBuffer>, kFreedPagesRingSlots> buf_freed_pages_hdrs{};
    std::array<id<MTLBuffer>, kFreedPagesRingSlots> buf_freed_pages_entries_slots{};
    id<MTLBuffer> buf_freed_pages_hdr = nil;    // Alias to slot 0 (V41GpuFreedPagesRingHeader, 384 B)
    id<MTLBuffer> buf_freed_pages_entries = nil;// Alias to slot 0 (V41FreedPageEntry[kFreedPagesRingCap], 64 KiB/slot)
    id<MTLBuffer> buf_zero_page_ids[kNumDescriptorSlots] = {}; // UP6-P8: 3x128 KiB batch page-ID ring (Set 24)
    uint64_t      zero_buf_signal_val[kNumDescriptorSlots] = {}; // real q4 MTLSharedEvent val per ring slot
    uint32_t      zero_buf_cursor = 0u;
    uint64_t      last_q4_signal_val = 0ULL;
    id<MTLBuffer> buf_engram_token_map = nil;
    id<MTLBuffer> buf_engram_mults = nil;
    id<MTLBuffer> buf_engram_mods = nil;
    id<MTLBuffer> buf_engram_offs = nil;
    id<MTLHeap>   set12_tiny_heap = nil; // UP6-P12: consolidated tiny Set 12 buffers (1 residency entry!)
    std::vector<uint32_t> host_engram_token_map;
    std::vector<uint64_t> host_engram_mults;
    std::vector<uint64_t> host_engram_mods_u64;
    std::vector<uint64_t> host_engram_offs_u64;
    bool global_weights_loaded = false;
    bool weights_finalized = false;
    mutable std::mutex dv_state_mu; // Leaf lock guarding Dual-View shadow detach vs encode_p4!
    std::atomic<bool> dv_shadow_detached{false};
    std::atomic<uint32_t> dv_active_codec{0u};
    std::atomic<uint64_t> dv_last_target_only_set12_bytes{0ULL};
    std::array<std::array<uint32_t, kDvSlotCount>, kNumLayers> dv_slot_offs{};
    std::vector<id<MTLBuffer>> dv_quarantined_slabs; // Retained if Order B Set 12 GPU drain/remove fails
    std::array<bool, ResidencyArena::kMoeSetCount> moe_set_registered{};
    std::vector<id<MTLBuffer>> moe_buffers_registered_incremental;

    // Option 3B (O3B-P3): Native Metal 4.1 q4 1214-Native DSpark MTP co-resident in Set 12 (0 extra sets!)
    omlx::v41::up5::Up5CounterHeap up5_counter_heap;
    omlx::v41::up5::Up5TelemetrySession up5_telemetry;
    // UP5-P6 fail-closed Mode 2 replay context (defaults reject replay until caller opts in)
    uint64_t up5_target_quant_id = 0ULL;
    uint16_t up5_token_map_ver = 0u;
    bool     up5_has_vl_bias_active = true;   // 40/40 live 1214 target layers carry bias_vl
    bool     up5_pii_clean_verified = false;  // Fail closed unless caller verifies PII-free
    uint8_t  up5_engram_mode = 0u;
    std::string up5_default_tenant_id;
    std::array<uint8_t, 32> up5_drafter_sha256{};
    omlx::v41::dspark::DsparkQ4Dispatcher dspark;
    // Campaign UP-5 Pillar UP5-P1: Native Metal 4.1 q4 DFlash2 / DFly2 dispatcher co-resident in Set 12
    omlx::v41::up5::Up5Dfly2Dispatcher up5_dfly2;
    // UP1-P12: Production SME2p1 Dual-Kernel Engine + Pre-Queued 21/41-CB Cooperative Scheduler
    omlx::v41::sme2p1::Sme2p1MoeEngine sme2p1_engine;
    omlx::v41::sme2p1::CoopMetal41Scheduler coop_scheduler;
    std::array<OwnedLayerBuffers, kDsparkNumLayers> dspark_owned_layers{};
    std::array<LayerWeightPtrs, kDsparkNumLayers> dspark_layer_ptrs{};
    id<MTLBuffer> buf_dspark_main_proj_w = nil;
    id<MTLBuffer> buf_dspark_main_proj_s2d = nil;
    id<MTLBuffer> buf_dspark_main_norm = nil;
    id<MTLBuffer> buf_dspark_final_norm = nil;
    id<MTLBuffer> buf_dspark_layers_table = nil;
    id<MTLBuffer> buf_dspark_weights_desc = nil;
    bool dspark_loaded = false;
    uint32_t dspark_residency_set_id = kDenseHeadDsparkSetId;
    uint32_t dspark_draft_head_mode = kDraftHeadQ4G32FullVocab;
    std::array<uint32_t, kDsparkNumLayers> dspark_mtp_ne = {kDsparkNumExperts, kDsparkNumExperts, kDsparkNumExperts};
    uint64_t dspark_pruned_experts_bytes = 0ULL;
    uint64_t dspark_stage_c_q3_bytes = 0ULL;
    uint64_t dspark_stage_c_mxfp4_dense_bytes = 0ULL;
    uint32_t dspark_noise_token_id = 128799u;
    uint32_t dspark_block_size = 5u;
    uint64_t dspark_total_bytes = 0ULL;
    uint64_t dspark_mtp_scales_checked = 0ULL;
    uint64_t dspark_mtp_escapes = 0ULL;
    uint32_t dspark_woa_exact_layers = 0u;
    uint64_t dspark_markov_head_bytes = 0ULL;
    uint64_t dspark_cycle_counter = 0ULL;
    bool dspark_prev_draft_valid = false;
    bool dspark_prev_draft_sparse_valid = false;
    bool dspark_prev_draft_stochastic = false;
    float dspark_prev_draft_temp = 0.0f;
    float dspark_prev_draft_top_p = 1.0f;
    uint32_t dspark_prev_draft_top_k = 0u;
    float dspark_prev_draft_min_p = 0.0f;
    uint32_t dspark_prev_draft_min_keep = 1u;
    uint32_t dspark_prev_draft_k = 0u;
    uint32_t dspark_prev_draft_lse_slot = 0u;
    uint32_t dspark_prev_draft_base_slot = 0u;
    uint64_t dspark_prev_draft_cycle_id = 0ULL;
    bool enable_sz12_fused_topk = false; // UP2-P7: explicit runtime toggle gated vs DRAM path pending Wave 0 A/B
    uint32_t sz12_fused_topk_k = 20u;    // UP2-P7: active top-K (1..64) when enable_sz12_fused_topk is true
    std::vector<uint16_t> dspark_prev_draft_slots;

    void invalidate_dspark_prev_draft_locked() noexcept {
        dspark_prev_draft_valid = false;
        dspark_prev_draft_sparse_valid = false;
        dspark_prev_draft_stochastic = false;
        dspark_prev_draft_temp = 0.0f;
        dspark_prev_draft_top_p = 1.0f;
        dspark_prev_draft_top_k = 0u;
        dspark_prev_draft_min_p = 0.0f;
        dspark_prev_draft_min_keep = 1u;
        dspark_prev_draft_k = 0u;
        dspark_prev_draft_lse_slot = 0u;
        dspark_prev_draft_base_slot = 0u;
        dspark_prev_draft_cycle_id = 0ULL;
        dspark_prev_draft_slots.clear();
    }

    void clear_dspark_prev_draft_slot(uint32_t slot_id) noexcept {
        for (uint16_t s : dspark_prev_draft_slots) {
            if (static_cast<uint32_t>(s) == slot_id) {
                invalidate_dspark_prev_draft_locked();
                return;
            }
        }
    }

    void clear_all_dspark_prev_draft_slots() noexcept {
        invalidate_dspark_prev_draft_locked();
    }
    std::vector<id<MTLBuffer>> dspark_set12_extra_bufs;

    // Option 3B (O3B-P6): Host-RAM preempted KV slot snapshots
    uint64_t next_preempt_snapshot_id = 1ULL;
    std::unordered_map<uint64_t, omlx::v41::PreemptedSlotSnapshot> preempted_snapshots;

    // NP-4 / RT1-D2-06: Lossless 33,436 B/slot rollback snapshot for transactional fast_r1_decode
    //   - 4 B old_pos + 24 B old_engram_hist[3]
    //   - 6,144 B old_partial_kv (3 * 512 f32, row 0) + 6,144 B old_partial_gate (3 * 512 f32, row 0)
    //   - 21,120 B old_win_ring_row (40 * 528 B at ring_idx = new_pos & (kWinSize - 1))
    //   = 33,436 B/slot (1,069,952 B = 1.020 MiB max @ B=32); 0-dispatch c_b==1 commit!
    struct FastR1RollbackSlot {
        uint16_t slot_id = 0u;
        int32_t  old_pos = -1;
        int32_t  new_pos = 0;
        std::array<int32_t, kNumKvSrcLayers> allocated_lps{{-1, -1, -1, -1}};
        int64_t  old_engram_hist[kEngramHistoryDepth]{};
        std::vector<float> old_partial_kv;    // kNumRatio2SrcLayers * kHeadDim floats (row 0)
        std::vector<float> old_partial_gate;  // kNumRatio2SrcLayers * kHeadDim floats (row 0)
        std::vector<uint8_t> old_win_ring_row;// num_layers * kWinRowBytes bytes
    };
    bool fast_r1_committed = false;
    std::vector<FastR1RollbackSlot> fast_r1_rollback_snaps;

    // Transactional VerifyStageBuffer pending commit state (flushed before COW fork!)
    bool verify_stage_pending = false;
    uint32_t verify_stage_B = 0u;
    uint32_t verify_stage_R_uniform = 0u;
    bool verify_stage_has_seq_offsets = false;
    std::vector<uint16_t> verify_stage_slots;

    // Reusable forward scratch arena (unified in ResidencyArena Set 24)
    ForwardScratchArena scratch;
    // UP7-P5 Scoped K_sched=1 flags & hybrid stop table
    bool ksched1_enabled = false;
    bool ksched1_t_gt0_enabled = false;
    uint32_t last_freed_ring_cb_slot = 0u;
    id<MTLBuffer> buf_hybrid_stop_table = nil;
    // UP4-P7: Persistent lazily-allocated 0.250 GiB Slot 28 (kUp4SsdRingSetId) staging ring.
    id<MTLBuffer> buf_ssd_ring = nil;            // kUp4SsdRingBytes (256 MiB, page-aligned Shared)
    id<MTLBuffer> buf_ssd_ring_recs = nil;       // Persistent scatter-record staging buffer
    uint64_t ssd_ring_recs_cap_bytes = 0ULL;
    id<MTLBuffer> buf_ssd_ring_args = nil;       // Persistent 192 B V41SsdRingScatterArgs buffer
    id<MTLResidencySet> rs_ssd_ring_slot28 = nil;
    uint64_t rs_ssd_ring_bytes = 0ULL;
    bool ssd_ring_attached = false;
    // UP1-D2-SYNC: Optional 4-slot shared planar IOSurface ring registered in
    // Set 24 (+0 residency sets over kV3ResidencyActiveSets=24). Mandatory ANE
    // DMA drain executes before every Set 24 rebuild/teardown.
    std::unique_ptr<v41::ane::AneMetal41Bridge> ane_bridge;
    bool np3_mode1_active = false;
    // Per-slot verify snapshots captured by forward_step(save_verify_state=true)
    std::array<VerifySlotSnapshot, kMaxBatch> verify_snapshots{};
    // Track active multi-chunk CED prefill total_L per slot so continuation chunks are never falsely rejected by short_suffix_lt_t_eff
    std::array<uint32_t, kMaxBatch> slot_ced_active_total_L{};
    // NP-7 (RT1-D5-17): Dedicated FlowPrefill checkpoint outside h4_a/b & Set 24 decode coloring
    FlowPrefillSlotCheckpoint flowprefill_ckpt{};
    // NP-7 (RT1-D5-15 / v25): Persistent 12T SME2p1 expert-level split-E engine
    omlx::v41::moe::MoeSplitEEngine splite_engine;
    // NP-7: Track async 2-deep SSD Engram prefetch metadata per async slot [0..1]
    struct AsyncDiskEngramMeta {
        bool     valid = false;
        uint16_t kv_slot_id = 0u;
        uint32_t M = 0u;
        std::array<int64_t, kEngramHistoryDepth> next_hist{{-1LL, -1LL, -1LL}};
    };
    std::array<AsyncDiskEngramMeta, 2> async_engram_meta{};

    // Shared 3-slot MTL4 command allocator / buffer / argument table ring (NP-1!)
    mutable std::mutex forward_mu;
    // UP4-P1 (RT2-D4-03 / RT1-D1-14): Strict ordered encode lanes (L5_lane[0] < L5_lane[1] < L5_lane[2])
    // + commit quiesce + epoch stamps + per-slot busy event + max_inflight_prefill_cbs = 1!
    mutable std::array<std::mutex, IntegratedForwardEngine::kNumEncodeLanes> encode_lane_mu{};
    std::atomic<bool> quiesce_commits_{false};
    std::atomic<uint64_t> scratch_gen_{1ULL};
    std::atomic<uint64_t> slab_gen_{1ULL};
    std::atomic<uint64_t> residency_gen_{1ULL};
    std::array<std::atomic<uint64_t>, kMaxBatch> slot_epoch_{};
    std::array<std::atomic<uint64_t>, kMaxBatch> slot_busy_ev_{};
    std::atomic<uint32_t> inflight_prefill_cbs_{0u};
    IntegratedForwardEngine::PrefillResumeState prefill_resume_{};
    PrefillScratchBank prefill_bank0_{};
    bool last_step_used_prefill_bank_ = false;
    bool statepool_drain_wired = false;
    std::array<id<MTL4CommandAllocator>, kNumDescriptorSlots> cmd_allocs{};
    std::array<id<MTL4CommandBuffer>, kNumDescriptorSlots> cmd_bufs{};
    std::array<id<MTL4ArgumentTable>, kNumDescriptorSlots> arg_tables{};
    std::array<SlotFlightState, kNumDescriptorSlots> slot_flight{};
    uint32_t active_cb_slot = 0u;
    uint32_t in_flight_cb_count = 0u;
    uint64_t next_cb_seq = 0ULL;
    std::array<int32_t, kMaxBatch> pending_r1_pos_delta{};
    // Convenience aliases to slot 0 (kept in sync with active slot)
    id<MTL4CommandAllocator> cmd_alloc = nil;
    id<MTL4CommandBuffer> cmd_buf = nil;
    id<MTL4ArgumentTable> arg_table = nil;
    // UP3-P10d: 5-slot coarse Arm B ring & ANE IOSurface Set 24 embedding (NEVER Set 25!).
    up3_p10::ArmBRingState armb_ring{};
    up3_p10::AneStaticBankController ane_bank{};
    up3_p10::ClpcEnergyMonitor clpc_monitor{};
    up3_p10::Tb5Config tb5_cfg{};
    std::vector<id<MTLBuffer>> ane_iosurface_buffers;
    bool enable_coarse_armb = false;

    void wait_for_ane_idle() noexcept {
        for (uint32_t s = 0u; s < kArmBIntraStepAllocSlots; ++s) {
            (void)armb_ring.completion.wait_slot_complete(s, 10000ULL);
        }
    }

    bool register_ane_iosurface_buffers(
        const std::vector<id<MTLBuffer>>& bufs,
        std::string& err_out) {
        wait_for_ane_idle();
        ane_iosurface_buffers = bufs;
        if (!runtime || !runtime->is_ready()) {
            return true;
        }
        std::vector<id<MTLBuffer>> unified_scratch = build_set24_scratch_buffers(scratch.all_buffers);
        return runtime->arena().register_slab_buffers(
            ResidencyArena::kScratchSetId,
            kSlabRoleRuntimeScratch,
            kStorageSharedUntracked,
            0u, kNumLayers,
            unified_scratch,
            /*attach_immediately=*/true,
            err_out);
    }

    // NP-1 Split Telemetry: rootless AppleT6050dCLPC (nJ) + async >=1s targeted IOReport residency
    ClpcEnergySampler clpc_sampler;
    IoReportResidencySampler residency_sampler;

    // Wait for a specific CB ring slot `s` and drain its SPSC freed_pages_ring[s] strictly post-signal!
    bool wait_and_reclaim_cb_slot_locked(uint32_t s, uint64_t timeout_ms, std::string& err_out) {
        const uint32_t idx = s % kNumDescriptorSlots;
        auto& sf = slot_flight[idx];
        if (!sf.in_flight) return true;
        if (dspark_loaded && dspark.is_ready()) {
            if (!dspark.wait_cycle_slot(idx, timeout_ms, err_out)) {
                return false;
            }
        }
        if (runtime != nullptr && sf.signal_val > 0ULL) {
            if (!runtime->wait_for_queue4_signal(sf.signal_val, timeout_ms, &err_out)) {
                return false;
            }
        }
        // Drain per-slot SPSC freed_pages_ring[idx] strictly AFTER alloc_ev.signaledValue >= slot_signal_val[idx]!
        std::string ring_err;
        (void)p2_pool.drain_gpu_freed_pages_ring_slot(idx, &ring_err);
        if (sf.advances_r1_pos_delta) {
            for (uint16_t sl : sf.active_slots) {
                if (sl < kMaxBatch && pending_r1_pos_delta[sl] > 0) {
                    pending_r1_pos_delta[sl] -= 1;
                }
            }
            sf.advances_r1_pos_delta = false;
        }
        sf.in_flight = false;
        sf.signal_val = 0ULL;
        if (in_flight_cb_count > 0u) in_flight_cb_count -= 1u;
        return true;
    }

    // Drain ALL in-flight 3-slot ring CBs (mandatory before COW, reset_slot, close, Set 24 realloc, free_slot!)
    bool drain_all_cb_slots_locked(uint64_t timeout_ms, std::string& err_out) {
        for (uint32_t s = 0u; s < kNumDescriptorSlots; ++s) {
            if (!wait_and_reclaim_cb_slot_locked(s, timeout_ms, err_out)) {
                return false;
            }
        }
        if (dspark_loaded && dspark.is_ready()) {
            if (!dspark.drain_all_cycles(timeout_ms, err_out)) {
                return false;
            }
        }
        if (runtime != nullptr && runtime->is_ready()) {
            if (!runtime->wait_for_queue4_idle(timeout_ms, &err_out)) {
                return false;
            }
        }
        // Drain all 3 SPSC freed-page rings strictly post-idle
        for (uint32_t s = 0u; s < kFreedPagesRingSlots; ++s) {
            (void)p2_pool.drain_gpu_freed_pages_ring_slot(s, nullptr);
        }
        in_flight_cb_count = 0u;
        pending_r1_pos_delta.fill(0);
        return true;
    }

    uint32_t total_in_flight_cbs_locked() const noexcept {
        uint32_t cnt = in_flight_cb_count;
        if (dspark_loaded && dspark.is_ready()) {
            cnt = std::max(cnt, dspark.in_flight_cb_count());
        }
        return cnt;
    }

    // UP2-P5 runtime selectors (binding v3 defaults)
    v41::p8::MhcB1Mode mhc_b1_mode = v41::p8::MhcB1Mode::kPadded20Tg;
    v41::p8::MhcM2To256Mode mhc_m2_256_mode = v41::p8::MhcM2To256Mode::kNp5Bd256Rm32;
    bool ced_exact_invariance = false;
    bool enable_fused_b2_attn_mid = true;
    bool enable_a3_boundary_fusion = true;
    bool enable_w5_bf16_splitk = true;
    bool barrier_scratch_dirty = false;

    IntegratedInitSummary summary{};
    bool initialized = false;
    // Track B (TB-1) strictly opt-in unnormalized k=5 MoE routing (OFF by default!)
    bool opt_in_moe_k5_unnorm = false;
    bool opt_in_moe_k5_specdec = false;
    uint64_t init_compressor_bytes_ = 0ULL;
    uint64_t init_swapouts_ = 0ULL;
    bool init_compressor_captured_ = false;
    bool hybrid_cb_hit = false;
    bool promote_cb_hit = false;
    std::string last_cb_err;

    Impl() {
        for (uint32_t i = 0u; i < kMaxBatch; ++i) {
            slot_epoch_[i].store(1ULL, std::memory_order_relaxed);
            slot_busy_ev_[i].store(0ULL, std::memory_order_relaxed);
        }
    }

    IntegratedForwardEngine::CommitTicket mint_commit_ticket(
        IntegratedForwardEngine::EncodeLane lane,
        uint32_t cb_kind,
        uint32_t slot_id) const noexcept
    {
        const uint32_t sid = (slot_id < kMaxBatch) ? slot_id : 0u;
        IntegratedForwardEngine::CommitTicket t{};
        t.lane          = static_cast<uint32_t>(lane);
        t.cb_kind       = cb_kind;
        t.scratch_gen   = scratch_gen_.load(std::memory_order_acquire);
        t.slab_gen      = slab_gen_.load(std::memory_order_acquire);
        t.residency_gen = residency_gen_.load(std::memory_order_acquire);
        t.slot_epoch    = slot_epoch_[sid].load(std::memory_order_acquire);
        t.slot_id       = sid;
        t.valid         = !quiesce_commits_.load(std::memory_order_acquire);
        return t;
    }

    bool validate_commit_ticket(const IntegratedForwardEngine::CommitTicket& t) const noexcept {
        if (!t.valid || quiesce_commits_.load(std::memory_order_acquire)) return false;
        const uint32_t sid = (t.slot_id < kMaxBatch) ? t.slot_id : 0u;
        return t.scratch_gen   == scratch_gen_.load(std::memory_order_acquire) &&
               t.slab_gen      == slab_gen_.load(std::memory_order_acquire) &&
               t.residency_gen == residency_gen_.load(std::memory_order_acquire) &&
               t.slot_epoch    == slot_epoch_[sid].load(std::memory_order_acquire);
    }

    bool ensure_ssd_ring_locked(uint64_t min_recs_bytes, std::string& err_out);
    void release_ssd_ring_locked();

    void ensure_statepool_drain_wired() {
        if (!statepool_drain_wired && runtime && runtime->is_ready()) {
            Metal41Runtime* rt = runtime;
            p2_pool.set_gpu_drain_callback([rt](std::string& drain_err) -> bool {
                return rt->wait_for_queue4_idle(10000ULL, &drain_err);
            });
            rt->arena().set_prefill_cb_wait_callback([rt](uint64_t sig, std::string& werr) -> bool {
                if (sig == 0ULL) return true;
                if (!rt || !rt->is_ready() || rt->shared_event() == nil) {
                    werr = "Metal41Runtime not ready for Set 24b prefill CB wait";
                    return false;
                }
                const BOOL signaled = [rt->shared_event() waitUntilSignaledValue:sig timeoutMS:10000ULL];
                if (!signaled) {
                    werr = "Set 24b timed out waiting on last_prefill_cb_sig=" + std::to_string(sig);
                    return false;
                }
                return true;
            });
            statepool_drain_wired = true;
        }
    }

    // Unified Set 24 (kScratchSetId) builder: ALWAYS includes P2 scratch, inline RoPE,
    // ALL kFreedPagesRingSlots freed-pages rings, ALL kNumDescriptorSlots zero_page_ids,
    // FlowPrefill checkpoints, optional URP shared / ANE ring / UP5 counter resolve buffers,
    // and the caller-provided ForwardScratchArena buffers.
    std::vector<id<MTLBuffer>> build_set24_scratch_buffers(
        const std::vector<id<MTLBuffer>>& extra_scratch,
        const std::vector<id<MTLBuffer>>* override_p2_scratch = nullptr,
        bool include_counter_resolve = true) const
    {
        std::vector<id<MTLBuffer>> out = override_p2_scratch
            ? *override_p2_scratch
            : p2_pool.scratch_buffers();
        if (buf_inline_rope_params != nil) out.push_back(buf_inline_rope_params);
        if (buf_hybrid_stop_table != nil) out.push_back(buf_hybrid_stop_table);
        for (uint32_t rs = 0u; rs < kFreedPagesRingSlots; ++rs) {
            if (buf_freed_pages_hdrs[rs] != nil) out.push_back(buf_freed_pages_hdrs[rs]);
            if (buf_freed_pages_entries_slots[rs] != nil) out.push_back(buf_freed_pages_entries_slots[rs]);
        }
        for (uint32_t zs = 0u; zs < kNumDescriptorSlots; ++zs) {
            if (buf_zero_page_ids[zs] != nil) out.push_back(buf_zero_page_ids[zs]);
        }
        if (include_counter_resolve &&
            up5_counter_heap.gpu_resolve_active() &&
            up5_counter_heap.resolve_buffer() != nil) {
            out.push_back(up5_counter_heap.resolve_buffer());
        }
        for (id<MTLBuffer> b : extra_scratch) {
            if (b != nil) out.push_back(b);
        }
        for (id<MTLBuffer> b : prefill_bank0_.all_buffers) {
            if (b != nil && std::find(out.begin(), out.end(), b) == out.end()) {
                out.push_back(b);
            }
        }
        for (id<MTLBuffer> b : flowprefill_ckpt.all_buffers) {
            if (b != nil) out.push_back(b);
        }
        if (o56_urp != nullptr) {
            const auto urp_shared = o56_urp->shared_residency_buffers();
            for (id<MTLBuffer> b : urp_shared) {
                if (b != nil) out.push_back(b);
            }
        }
        if (ane_bridge && ane_bridge->is_initialized()) {
            const auto ane_bufs = ane_bridge->ring_buffers();
            for (id<MTLBuffer> b : ane_bufs) {
                if (b != nil) out.push_back(b);
            }
        }
        return out;
    }

    template <typename DsparkDisp>
    static void clear_dspark_counter_resolve_hook_if_supported(DsparkDisp& d) {
        if constexpr (requires { d.set_counter_resolve_hook({}); }) {
            d.set_counter_resolve_hook({});
        }
    }

    bool attach_up5_counter_heap_residency(
        const std::vector<id<MTLBuffer>>& extra_scratch_bufs,
        std::string& err_out);
    void install_up5_counter_resolve_hook();

    bool ensure_forward_scratch(
        uint32_t need_tokens,
        uint32_t need_emit_logits,
        uint32_t need_p6_win_total,
        uint32_t need_p6_pool_total,
        std::string& err_out);
    bool shrink_p6_pool_if_hwm(uint32_t target_pool_rows, std::string& err_out);
    bool shrink_verify_pool_if_hwm(uint32_t target_pool_rows, std::string& err_out);
    bool update_inline_rope_params(std::string& err_out);
    bool check_engram_vm_safety_guard(
        id<MTLDevice> dev,
        uint64_t next_alloc_bytes,
        const char* stage,
        const char* guard_label,
        const char* refuse_suffix,
        std::string& msg) const;
    bool promote_engram_tables_to_ram_ecf4(std::string& err_out);
    bool promote_engram_tables_to_tb3_ram(std::string& err_out);
};

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t bf16_ulp_diff(uint16_t a, uint16_t b) noexcept {
    auto ord = [](uint16_t x) -> int32_t {
        if ((x & 0x7FFFu) == 0u) return 0;
        return (x & 0x8000u) ? -int32_t(x & 0x7FFFu) : int32_t(x & 0x7FFFu);
    };
    const int32_t d = ord(a) - ord(b);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

inline void emit_device_barrier(id<MTL4ComputeCommandEncoder> enc4) {
    [enc4 barrierAfterEncoderStages:MTLStageDispatch
                beforeEncoderStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice];
}

inline void emit_blit_dispatch_barrier(id<MTL4ComputeCommandEncoder> enc4) {
    [enc4 barrierAfterEncoderStages:(MTLStageDispatch | MTLStageBlit)
                beforeEncoderStages:(MTLStageDispatch | MTLStageBlit)
                  visibilityOptions:MTL4VisibilityOptionDevice];
}

// NP-7 / NP-1: Cross-CB device barrier for FlowPrefill Layered Prefill handoffs
// (zero stale reads across interleaved decode CBs, 19.7% faster than MTLSharedEvent on M5 Ultra).
inline void emit_cross_cb_barrier(id<MTL4ComputeCommandEncoder> enc4) {
    [enc4 barrierAfterStages:(MTLStageDispatch | MTLStageBlit)
           beforeQueueStages:(MTLStageDispatch | MTLStageBlit)
           visibilityOptions:MTL4VisibilityOptionDevice];
}

// Chunked MTL4 buffer copy helper enforcing <= kMaxBlitChunkBytes (2 GiB) per copy
// against the macOS 27.2.1 >4 GiB silent blit corruption bug (R5_MACOS27_BLIT_CHUNK_2GIB).
inline void copy_buffer_chunked_mtl4(
    id<MTL4ComputeCommandEncoder> enc4,
    id<MTLBuffer> src,
    NSUInteger src_off,
    id<MTLBuffer> dst,
    NSUInteger dst_off,
    uint64_t total_bytes) {
    uint64_t copied = 0ULL;
    while (copied < total_bytes) {
        const uint64_t chunk_bytes = std::min<uint64_t>(total_bytes - copied, kMaxBlitChunkBytes);
        [enc4 copyFromBuffer:src
                sourceOffset:src_off + NSUInteger(copied)
                    toBuffer:dst
           destinationOffset:dst_off + NSUInteger(copied)
                        size:NSUInteger(chunk_bytes)];
        copied += chunk_bytes;
    }
}


// NP-1 (RT1-D1-06 + W0-C + v25): Producer-side cross-CB barrier synchronizing CB[t+1] behind CB[t]
// across BOTH Dispatch and Blit stages with full device cache coherence (MTL4VisibilityOptionDevice)!
inline void emit_cross_cb_producer_barrier(id<MTL4ComputeCommandEncoder> enc4) {
    constexpr MTLStages kAllComputeAndBlit = MTLStageDispatch | MTLStageBlit;
    [enc4 barrierAfterStages:kAllComputeAndBlit
           beforeQueueStages:kAllComputeAndBlit
           visibilityOptions:MTL4VisibilityOptionDevice];
}

// UP1-P13: Inline alias delegating to emit_cross_cb_producer_barrier (preserving CI contract).
inline void emit_queue_device_barrier(id<MTL4ComputeCommandEncoder> enc4) {
    emit_cross_cb_producer_barrier(enc4);
}

inline id<MTLBuffer> alloc_shared_untracked(id<MTLDevice> dev, size_t nbytes, const void* init_data = nullptr) {
    const size_t len = std::max<size_t>(nbytes, 64u);
    id<MTLBuffer> buf =
        [dev newBufferWithLength:len
                         options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (buf != nil) {
        if (init_data != nullptr && nbytes > 0) {
            std::memcpy(buf.contents, init_data, nbytes);
            if (len > nbytes) std::memset(static_cast<uint8_t*>(buf.contents) + nbytes, 0, len - nbytes);
        } else {
            std::memset(buf.contents, 0, len);
        }
    }
    return buf;
}

// UP3-P1 / F-PRE-1: Zero-memset shared untracked allocation for GPU-overwritten scratch buffers.
inline id<MTLBuffer> alloc_shared_untracked_nozero(id<MTLDevice> dev, size_t nbytes) {
    const size_t len = std::max<size_t>(nbytes, 64u);
    return [dev newBufferWithLength:len
                            options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
}

} // namespace v41
