// SPDX-License-Identifier: MIT
// Option 3B Pillar O3B-P3: Native Metal 4.1 q4 1214-Native DSpark MTP Dispatcher,
// Strict 1-CB 3-Slot Rotating V41CycleReadout Ring (<= 900 us CPU gap SLA),
// Set 12 Co-Residency Manager, & Live-Verified libmlx.dylib Zero-Copy Bridge.
//
// Owned by WT-1C (o3b-wt1c-dspark-q4-mtp). Ready for WT-2-INT integration into
// v41_integrated_model_exec.mm and build_ext.py.

#pragma once

#include "../include/v41_metal41_abi.h"
#include "../include/v41_up5_dfly2_abi.h"
#include "dspark_pack.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

#ifdef V41_ENABLE_MLX_BRIDGE
#ifndef NDEBUG
#error "V41_ENABLE_MLX_BRIDGE requires -DNDEBUG to match libmlx.dylib 0.32.5 ABI (CommandEncoder::outputs_mtx_ offset)"
#endif
#include <mlx/array.h>
#include <mlx/stream.h>
#endif

namespace omlx::v41::dspark {

inline constexpr double kStrict1CbCpuGapSlaUs = 900.0; // Proven GPUPH P13=99.4-99.7% lock ceiling (RT2 Wheel 3B)
inline constexpr uint32_t kDraftHeadQ4MaxB    = 3u;    // B <= 3 (M <= 16) uses Q4 g32/MXFP4; B >= 4 (B=8,32) uses exact SplitZip-12b (zero tau loss!)
inline constexpr uint32_t kDraftHeadQ4MaxM    = 16u;   // Matches omlx-085 GEMV ceiling so B>=4 never hits padded BM64 Q4 path!
inline constexpr uint32_t kP9O56MaxRows       = 256u;  // Matches kVerifyCaptureCapM (256 rows)

enum class P01SamplerMode : uint8_t {
    O56ExactV3 = 0,         // Default: Track O o56_p9x_exact_v3 (0 < top_k <= 64) + RadiK (top_k == 0 || > 64)
    TrackGK25Challenger = 1,// Env-selectable W0-8 challenger: Track G strided K<=25 (S_V=80, S_V*K<=2048)
    LegacyFilter = 2,       // Patched p9_filter_logits_row fallback
};

P01SamplerMode select_up1_p01_sampler_mode();
void split_ln_min_p_df(float min_p, float& out_hi, float& out_lo);

// UP1-P07: Lock-free 160-TG static Stream-K constants for p9_mk_q8 BK=32 (exact 5.0000 MiB partial buffer!)
inline constexpr uint32_t kP9MkQ8StreamKStaticTGs    = 160u;
inline constexpr uint32_t kP9MkQ8StreamKMaxSlots     = 2u * kP9MkQ8StreamKStaticTGs; // 320 partial-only slots
inline constexpr uint64_t kP9MkQ8StreamKSlotBytes    = 32ULL * 128ULL * 4ULL;        // 16,384 B [BM=32, BN=128] FP32
inline constexpr uint64_t kP9MkQ8StreamKPartialBytes = uint64_t(kP9MkQ8StreamKMaxSlots) * kP9MkQ8StreamKSlotBytes; // 5.0000 MiB exact!
static_assert(kP9MkQ8StreamKPartialBytes == 5242880ULL, "p9_mk_q8 Stream-K partial budget must be 5.0000 MiB exact!");

inline bool p9_enable_streamk_env() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("V41_P9_ENABLE_STREAMK");
        return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0);
    }();
    return enabled;
}

struct DsparkResidencyPolicy {
    bool     co_resident_in_set12   = true;                      // Default: Set 12 (15.76-16.11 GiB << 23.0 GiB, 0 extra sets!)
    uint32_t residency_set_id       = kDenseHeadDsparkSetId;     // 12u default; 31u opt-in hot-swap
    uint32_t max_slots              = 32u;                       // overridden to kMaxBatch (256) by engine -> 96.00 MiB DSparkContextCache(128)
    uint32_t ctx_ring_len           = kDsparkCtxRingLen;         // 128u
    uint32_t max_tokens_tn          = kDsparkMaxTokensTn;        // 512u
    uint32_t draft_head_mode        = kDraftHeadQ4G32FullVocab;  // Q4 g32 / MXFP4 / int4b_g128 for B=1..32
    bool     use_mxfp4_draft_head   = false;                     // false = Q4 affine / int4b_g128, true = MXFP4 g32
    bool     use_int4b_g128_draft_head = false;                  // UP6-P11: 351.64 MB, 19.98 dB single-pass B=1..32
    uint32_t draft_head_tile_kind   = kDraftTileBM64BN64_3Acc;   // BM64BN64_3Acc (16K), BM64BN32_3Acc (8K), BM32BN64_5Acc (8K)
    std::array<uint32_t, kDsparkNumLayers> mtp_num_experts = {kDsparkNumExperts, kDsparkNumExperts, kDsparkNumExperts};
    uint64_t set12_base_target_bytes = 9363028705ULL;            // ~8.72 GiB live target Set 12 base (MXFP8 wo_a live)
};

struct DsparkRingTelemetry {
    uint64_t total_cycles          = 0;
    double   last_cpu_gap_us       = 0.0;
    double   max_cpu_gap_us        = 0.0;
    double   last_gpu_wait_ms      = 0.0;
    uint64_t sla_900us_violations  = 0;
};

struct DsparkPipelineReport {
    bool        ok = false;
    std::string error;
    double      compile_ms = 0.0;
    uint32_t    kernel_count = 0;
    uint64_t    max_static_tgmem_bytes = 0;
};

// Selects draft head mode per v3 O3B-P3 + NP-9 law (matches omlx-085):
//   grammar_active == true -> ALWAYS exact SplitZip-12b (NP-9 RT1-D5-12!)
//   B <= 3 (M <= 16)       -> Q4 affine g32 / MXFP4 full-vocab draft head
//   B >= 4 (M >= 17)       -> zero-extra-RAM SplitZip-12b exact (zero tau loss at B=8, B=32!)
inline uint32_t select_v3_draft_head_mode(
    uint32_t batch_size_b,
    uint32_t total_m,
    bool has_q4_head,
    bool grammar_active = false,
    uint32_t preferred_mode = kDraftHeadQ4G32FullVocab) {
    if (grammar_active) {
        return kDraftHeadSplitZip12Exact;
    }
    if (has_q4_head && batch_size_b <= kDraftHeadQ4MaxB &&
        total_m <= kDraftHeadQ4MaxM && total_m <= kP9DsparkDraftMaxM) {
        if (preferred_mode == kDraftHeadInt4bG128FullVocab ||
            preferred_mode == kDraftHeadMxfp4G32FullVocab ||
            preferred_mode == kDraftHeadQ4G32FullVocab) {
            return preferred_mode;
        }
        return kDraftHeadQ4G32FullVocab;
    }
    return kDraftHeadSplitZip12Exact;
}

class DsparkQ4Dispatcher {
public:
    DsparkQ4Dispatcher();
    ~DsparkQ4Dispatcher();

    DsparkQ4Dispatcher(const DsparkQ4Dispatcher&) = delete;
    DsparkQ4Dispatcher& operator=(const DsparkQ4Dispatcher&) = delete;

#ifdef __OBJC__
    // Initialize with existing Metal41Runtime device/queue/compiler (WT-2-INT path)
    // or pass nil for standalone self-contained Metal 4.1 initialization (unit test / benchmark path).
    DsparkPipelineReport init(
        const std::string& shader_path,
        const DsparkResidencyPolicy& policy,
        id<MTLDevice> device = nil,
        id<MTL4CommandQueue> queue4 = nil,
        id<MTL4Compiler> compiler = nil,
        id<MTLSharedEvent> shared_event = nil,
        id<MTLResidencySet> target_residency_set = nil);

    id<MTLDevice> device() const;
    id<MTL4CommandQueue> queue4() const;
    id<MTLSharedEvent> shared_event() const;
    id<MTLResidencySet> residency_set() const;
    id<MTLComputePipelineState> pipeline(const std::string& name) const;
    id<MTLBuffer> dummy_buffer() const;
    id<MTLBuffer> inline_rope_buffer() const;
    id<MTLBuffer> ctx_ring_buffer() const;
    id<MTLBuffer> ctx_pos_buffer() const;
    id<MTLBuffer> philox_seeds_buffer() const;
    id<MTLBuffer> cycle_readout_ring_buffer() const;
    id<MTLBuffer> o56_target_support_buffer() const;
    id<MTLBuffer> o56_draft_support_buffer() const;
    id<MTLBuffer> radik_status_buffer() const;
    id<MTLBuffer> radik_draft_status_buffer() const;

    // C5 FIX: Delegate Strict 1-CB commit+signal+wait to Metal41Runtime's monotonic
    // q4_commit_mu + shared_event counter (eliminating independent event_val desync!).
    using ExternalQ4CommitAndWaitFn = std::function<bool(
        id<MTL4CommandBuffer> cb, uint64_t timeout_ms, uint64_t& out_signal_val, std::string& error_out)>;
    using ExternalQ4CommitAsyncFn   = std::function<uint64_t(id<MTL4CommandBuffer>)>;
    using ExternalQ4WaitSignalFn    = std::function<bool(uint64_t, uint64_t, std::string&)>;
    using ExternalQ4DrainFn         = std::function<bool(uint64_t, std::string&)>;
    using HeartbeatPauseFn          = std::function<void()>;
    using ExternalSetReleaseFn      = std::function<bool(id<MTLResidencySet> rs, uint64_t total_bytes)>;
    using CounterResolveHook        = std::function<void(
        uint64_t cycle_id, uint32_t slot,
        id<MTL4ComputeCommandEncoder> enc, id<MTL4CommandBuffer> cb,
        bool after_end_encoding)>;
    void set_external_q4_commit_callback(ExternalQ4CommitAndWaitFn cb);
    void set_external_q4_async_callbacks(
        ExternalQ4CommitAsyncFn commit_async_cb,
        ExternalQ4WaitSignalFn wait_signal_cb,
        ExternalQ4DrainFn drain_cb);
    void set_runtime_closing_query(std::function<bool()> is_closing_fn);
    void reset_readout_status_flags(uint64_t cycle_id);
    void set_external_q4_drain_callback(ExternalQ4DrainFn cb);
    void set_external_set_release_callback(ExternalSetReleaseFn cb);
    void set_residency_mutation_guards(HeartbeatPauseFn pause_fn, HeartbeatPauseFn resume_fn);
    void set_counter_resolve_hook(CounterResolveHook hook);

    // H3 FIX: Export ALL internal DSpark MTLBuffers so Set 12 finalize_loaded_weights()
    // preserves 100% DSpark residency in BOTH call orders (and re-binds updated Set 12!).
    std::vector<id<MTLBuffer>> owned_residency_buffers() const;
    void bind_residency_set(id<MTLResidencySet> rs);
    // UP6-P1: Sync target-only Set 12 base bytes after finalize_loaded_weights() so
    // set12_projected_bytes() matches arena.plan().entries[12].total_bytes in BOTH call orders,
    // and route Order A attach_locked() through arena.set_mu[12].
    void set_set12_base_target_bytes(uint64_t bytes);
    void set_external_residency_set_mutex(std::mutex* rs_mu);

    // NP-10: Route Set 12 residency-set mutations through ResidencyArena's strict 6-level lock
    // order (transition_mu -> HeartbeatPauseGuard -> GPU drain -> set_mu[12]) — NEVER direct commit!
    using ExternalResidencyMutatorFn = std::function<bool(
        uint32_t set_id,
        const std::function<bool(id<MTLResidencySet>, std::vector<id<MTLBuffer>>&, uint64_t&, std::string&)>& mutator,
        std::string& error_out)>;
    void set_residency_mutator_callback(ExternalResidencyMutatorFn cb);

    // NP-10: Runtime max_slots resize (32 <-> 256) updating ctx_ring_buf, ctx_pos_buf, philox_seeds_buf!
    bool resize_max_slots(uint32_t target_slots, std::string& error_out);
    uint32_t max_slots() const;

    // Upload packed weights & attach to Set 12 (or opt-in Slot 31) with strict <= 23 GiB check!
    bool upload_q8_markov_weights(
        const DsparkQ8AffineG64Packed& q8_head,
        const uint16_t* mk_embed_bf16,
        uint32_t vocab_size,
        uint32_t markov_rank,
        std::string& error_out);

    bool upload_q4_draft_head_weights(
        const DsparkQ4AffineG32Packed& q4_head,
        std::string& error_out);

    bool upload_mxfp4_draft_head_weights(
        const DsparkMxfp4G32Packed& mx4_head,
        std::string& error_out);

    bool upload_int4b_g128_draft_head_weights(
        const DsparkInt4bG128Packed& i4_head,
        std::string& error_out);

    bool upload_mtp_q3_stage_c_weights(
        const DsparkQ3G64AffineOptClipPacked& q3_mat,
        std::string& error_out);

    bool upload_confidence_head_weights(
        const uint16_t* conf_proj_bf16,
        uint32_t in_dim,
        std::string& error_out);

    // Register an external allocation with the active residency set (Set 12 / Slot 31) and commit.
    bool attach_allocation(id<MTLAllocation> alloc, uint64_t bytes, std::string& error_out);

    // ---- Tier-1 GPU-native DFA Bitmask Table (<= 256 states = 3.945 MiB, UP4-P10) ----
    bool upload_tier1_dfa_table(
        uint32_t num_states,
        const uint32_t* state_bitmasks_u32,
        size_t state_bitmasks_words,
        const uint32_t* row_offsets_u32,
        size_t row_offsets_count,
        const uint32_t* trans_tok_ids_u32,
        const uint16_t* trans_next_states_u16,
        size_t num_edges,
        const uint16_t* default_next_u16,
        size_t default_next_count,
        const uint8_t* accepting_u8,
        size_t accepting_count,
        std::string& error_out);
    void clear_tier1_dfa_table();
    bool has_tier1_dfa_table() const noexcept;
    uint32_t tier1_dfa_num_states() const noexcept;
    uint64_t tier1_dfa_bitmask_bytes() const noexcept;
    bool set_tier1_dfa_slot_states(
        const uint16_t* active_slots,
        const uint32_t* states,
        size_t count,
        std::string& error_out);
    bool read_tier1_dfa_slot_states(
        const uint16_t* active_slots,
        size_t count,
        std::vector<uint32_t>& states_out,
        std::string& error_out) const;
    uint64_t tier1_dfa_slot_states_gpu_addr() const noexcept;
    uint64_t tier1_dfa_active_bitmask_gpu_addr() const noexcept;

    bool encode_tier1_dfa_fill_bitmask(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t slot_ids_addr,
        uint64_t out_bitmask_addr,
        const P9Tier1DfaStepParams& params,
        uint64_t params_gpu_addr);

    bool encode_tier1_dfa_advance_state(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t slot_ids_addr,
        uint64_t out_tok_addr,
        const P9Tier1DfaStepParams& params,
        uint64_t params_gpu_addr);

    // ---- UP1-P01 Exact Sparse Support / RadiK Encoders & Status Helpers ----
    bool encode_o56_p9x_exact(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t gmask_addr,
        uint64_t slot_ids_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,
        uint64_t out_sp_addr,
        const O56P9Params& params,
        uint64_t params_gpu_addr);

    bool encode_tg_k25_exact(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t gmask_addr,
        uint64_t slot_ids_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,
        uint64_t out_sp_addr,
        const O56P9Params& params,
        uint64_t params_gpu_addr);

    bool encode_radik_topp_exact(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t gmask_addr,
        uint64_t slot_ids_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,
        const P9RadikParams& params,
        uint64_t params_gpu_addr);

    bool encode_verify_reject_sample_sparse(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t draft_tokens_addr,
        uint64_t target_sp_addr,
        uint64_t draft_sp_addr,
        uint64_t seq_offsets_addr,
        uint64_t active_slots_addr,
        uint64_t slot_pos_before_addr,
        uint64_t conf_logits_step0_addr,
        uint64_t accepted_nodes_addr,
        uint64_t accepted_counts_addr,
        uint64_t next_draft_seed_tok_addr,
        const P9VerifyRejectParams& params,
        uint64_t params_gpu_addr);

    bool has_o56_uncertified_rows(bool is_draft, uint32_t row_count) const;
    bool has_radik_uncertified_rows(uint32_t row_count, bool is_draft = false) const;
    void clear_p01_status_buffers(bool clear_draft = false);

    // ---- Low-level encoder helpers (callable inside WT-2-INT's unified 40L+DSpark 1-CB!) ----
    // Guarded against R10 (zero NULL MTL4ArgumentTable addresses).

    bool encode_append_context(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t kv_raw_gpu_addr,
        uint64_t kv_norm_w_gpu_addr,
        uint64_t slot_ids_gpu_addr,
        uint64_t row_offsets_gpu_addr,
        const P9AppendCtxParams& params,
        uint64_t params_gpu_addr);

    bool encode_advance_ctx_pos(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t slot_ids_gpu_addr,
        uint64_t row_offsets_gpu_addr,
        const P9AppendCtxParams& params,
        uint64_t params_gpu_addr);

    bool encode_attn_mid_norm_rope_quant(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t qa_in_addr,
        uint64_t kv_in_addr,
        uint64_t q_norm_w_addr,
        uint64_t kv_norm_w_addr,
        uint64_t tok_pos_addr,
        uint64_t qr_out_addr,
        uint64_t draft_kv_out_addr,
        const P9AttnMidParams& params,
        uint64_t params_gpu_addr);

    bool encode_sliding_window_attn(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t q_in_addr,
        uint64_t draft_kv_addr,
        uint64_t attn_sink_addr,
        uint64_t slot_ids_addr,
        uint64_t tok_to_batch_addr,
        uint64_t tok_pos_addr,
        uint64_t row_offsets_addr,
        uint64_t oq_out_addr,
        const P9SlidingAttnParams& params,
        uint64_t params_gpu_addr);

    bool encode_draft_head_q4_g32(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t x_addr,
        uint64_t out_logits_addr,
        uint64_t blk_val_addr,
        uint64_t blk_idx_addr,
        uint64_t blk_se_addr,
        uint64_t out_argmax_addr,
        uint64_t out_lse_addr,
        const P9DraftHeadParams& params,
        uint64_t params_gpu_addr);

    bool encode_draft_head_mxfp4_g32(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t x_addr,
        uint64_t out_logits_addr,
        uint64_t blk_val_addr,
        uint64_t blk_idx_addr,
        uint64_t blk_se_addr,
        uint64_t out_argmax_addr,
        uint64_t out_lse_addr,
        const P9DraftHeadParams& params,
        uint64_t params_gpu_addr);

    // NP-6: Unified Set 12 signed int4b [-8..7] draft head (g32 / g64 / g128) sharing ONE weight table
    // with p7_t0_* shortlist (Options C/B/A; 0 B duplicated RAM!).
    bool encode_draft_head_int4b_shared(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint32_t group_size,
        uint64_t w_int4b_addr,
        uint64_t sw_kmaj_addr,
        uint64_t bw_kmaj_addr,
        uint64_t x_addr,
        uint64_t out_logits_addr,
        uint64_t blk_val_addr,
        uint64_t blk_idx_addr,
        uint64_t blk_se_addr,
        uint64_t out_argmax_addr,
        uint64_t out_lse_addr,
        const P9DraftHeadParams& params,
        uint64_t params_gpu_addr);

    bool encode_draft_head_int4b_g128(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t x_addr,
        uint64_t out_logits_addr,
        uint64_t blk_val_addr,
        uint64_t blk_idx_addr,
        uint64_t blk_se_addr,
        uint64_t out_argmax_addr,
        uint64_t out_lse_addr,
        const P9DraftHeadParams& params,

        uint64_t params_gpu_addr,
        uint32_t tile_kind = kDraftTileBM64BN64_3Acc);

    bool encode_f32_to_f16_clamped(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t src_f32_addr,
        uint64_t dst_f16_addr,
        const P9F32ToF16Params& params,
        uint64_t params_gpu_addr);

    bool encode_mtp_q3_g64_gemv(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t x_f32_addr,
        uint64_t y_f32_addr,
        const P9MtpQ3GemvParams& params,
        uint64_t params_gpu_addr);

    // Encodes ALL k_steps (default 5) chained autoregressive Q8 g64 MarkovHead steps in ONE CB
    // with ZERO host syncs! Automatically picks:
    //   - B <= 2 (T=0): p9_mk_q8_gemv_b12_fused (0.159 ms @ B=1)
    //   - B >= 3 (T=0): p9_mk_q8_nax_32x128_8sg_16k_fused (0.279 ms @ B=32)
    //   - T > 0:        p9_mk_q8_nax_32x128_8sg_16k_stoch (Gumbel-Max + exact LSE + logp)
    bool encode_markov_q8_chain(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t base_pl_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,      // mandatory when is_stochastic == true; optional (0) when false
        uint64_t mk_embed_hist_addr, // mandatory when save_embed_hist == true; optional (0) when false
        uint32_t B,
        uint32_t k_steps,
        bool is_stochastic,
        float inv_temp,
        uint64_t cycle_id,
        bool save_embed_hist,
        bool force_nax_for_b12 = false,
        uint64_t slot_ids_addr = 0ULL,
        bool write_combined_logits = false,
        float top_p = 1.0f,
        uint32_t top_k = 0u,
        float min_p = 0.0f,
        uint32_t min_tokens_to_keep = 1u,
        uint32_t vocab_size = kVocabSize); // exact sampling filters (0 extra syncs!)

    bool encode_filter_logits_row(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t slot_ids_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,
        const P9FilterLogitsParams& params,
        uint64_t params_gpu_addr,
        uint64_t grammar_bitmask_addr = 0ULL,
        uint64_t grammar_row_active_addr = 0ULL);

    // UP2-P7: Unified 3-Tier lossless p9_filter_logits_v2 (Tier 0 blockmax, Tier 1 Split-V, Tier 2 2^40 radix)
    bool encode_filter_logits_v2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t slot_ids_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,
        uint64_t grammar_bitmask_addr,
        uint64_t blk_max_raw_addr,
        uint64_t blk_se_raw_addr,
        const P9FilterLogitsParams& params,
        const P9FilterV2ExtParams& ext,
        uint64_t params_gpu_addr,
        uint64_t ext_gpu_addr,
        uint64_t sparse_ids_addr = 0ULL,
        uint64_t sparse_z_addr = 0ULL,
        uint64_t sparse_cnt_addr = 0ULL,
        uint32_t* out_mode = nullptr);

    id<MTLBuffer> v2_sparse_ids_buffer() const;
    id<MTLBuffer> v2_sparse_z_buffer() const;
    id<MTLBuffer> v2_sparse_cnt_buffer() const;

    // UP5-P2: Fast 256-stripe max-pivot filter (0 histogram atomics on fast path, exact fallback)
    bool encode_up5_filter_logits_row_fast(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t slot_ids_addr,
        uint64_t cur_tok_addr,
        uint64_t out_tok_addr,
        uint64_t out_lse_addr,
        uint64_t out_logp_addr,
        uint64_t out_sparse_ids_addr,
        uint64_t out_sparse_vals_addr,
        uint64_t out_sparse_cnt_addr,
        uint64_t raw_lse_in_addr,
        const Up5FilterLogitsFastParams& params,
        uint64_t params_gpu_addr);

    // UP5-P2: Wave 33E Stage 1 & Stage 2 (selects f32 / bf16 / bf16_bias / bitonic1k via flags)
    bool encode_up5_wave33e_s1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_f32_addr,
        uint64_t logits_bf16_addr,
        uint64_t bias_f32_addr,
        uint64_t part_m_addr,
        uint64_t part_s_addr,
        uint64_t part_su_addr,
        uint64_t part_flags_addr,
        uint64_t part_vals_addr,
        uint64_t part_ids_addr,
        const Up5Wave33EParams& params,
        uint64_t params_gpu_addr);

    bool encode_up5_wave33e_s2(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t part_m_addr,
        uint64_t part_s_addr,
        uint64_t part_su_addr,
        uint64_t part_flags_addr,
        uint64_t part_vals_addr,
        uint64_t part_ids_addr,
        uint64_t out_ent_addr,
        uint64_t out_vals_addr,
        uint64_t out_ids_addr,
        uint64_t out_lp_addr,
        const Up5Wave33EParams& params,
        uint64_t params_gpu_addr);

    // UP5-P2: Option D1 fused challenger (16,384 B exact TGMem, SLC-hot device min-heap)
    bool encode_up5_option_d1_sz12_topk_s1(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t x_bf16_addr,
        uint64_t sm_u8_addr,
        uint64_t exp4_pk_addr,
        uint64_t tile_esc_off_addr,
        uint64_t tile_esc_val_addr,
        uint64_t part_m_addr,
        uint64_t part_s_addr,
        uint64_t part_su_addr,
        uint64_t part_flags_addr,
        uint64_t heap_vals_addr,
        uint64_t heap_ids_addr,
        const Up5Wave33EParams& params,
        uint64_t params_gpu_addr);

    // UP7-P4: Exact df64 row LSE and single-CB GPU TreeSpark HSD verify+commit
    bool encode_row_lse_df64(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t logits_addr,
        uint64_t out_lse_df64_addr,
        const P9RowLseDf64Params& params,
        uint64_t params_gpu_addr);

    bool encode_treespark_hsd_verify_commit(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t tree_tokens_addr,
        uint64_t tree_parents_addr,
        uint64_t tree_spine_first_addr,
        uint64_t tree_graft_det_addr,
        uint64_t target_lse_addr,
        uint64_t target_logits_addr,
        uint64_t draft_lse_addr,
        uint64_t draft_logits_addr,
        uint64_t seq_offsets_addr,
        uint64_t active_slots_addr,
        uint64_t slot_pos_before_addr,
        uint64_t accepted_nodes_addr,
        uint64_t accepted_counts_addr,
        uint64_t next_draft_seed_tok_addr,
        const P9TreeSparkHsdParams& params,
        uint64_t params_gpu_addr,
        uint64_t prev_draft_refs_addr = 0ULL,
        uint64_t row_specs_addr = 0ULL);

    // NP-8 (RT1-D5-07): Indirect total_acc compacted MXFP8 2D [32,32] NAX projection
    // for DSpark main_proj & 3x wkv (dispatches strictly over total_acc rows!).
    uint32_t encode_dspark_mxfp8_indirect(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t args_gpu_addr,
        uint64_t gemm_indirect_addr,
        uint64_t reduce_indirect_addr,
        uint32_t bm,
        uint32_t sk);

    // Resets the per-CB Markov params bump cursor for active slot `slot % 3`.
    void reset_markov_params_cursor(uint32_t slot = 0u);

    bool encode_confidence_head(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t hidden_h_addr,
        uint64_t mk_embed_addr,
        uint64_t out_logits_addr,
        uint64_t out_probs_addr,
        const P9ConfHeadParams& params,
        uint64_t params_gpu_addr);

    bool encode_verify_reject_sample(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t draft_tokens_addr,
        uint64_t target_argmax_addr,
        uint64_t target_lse_addr,
        uint64_t target_logits_addr,
        uint64_t draft_lse_addr,
        uint64_t draft_logits_addr,
        uint64_t seq_offsets_addr,
        uint64_t active_slots_addr,
        uint64_t slot_pos_before_addr,
        uint64_t conf_logits_unused_addr,
        uint64_t accepted_nodes_addr,
        uint64_t accepted_counts_addr,
        uint64_t next_draft_seed_tok_addr,
        const P9VerifyRejectParams& params,
        uint64_t params_gpu_addr,
        uint64_t grammar_bitmask_addr = 0ULL,
        uint64_t grammar_row_active_addr = 0ULL,
        uint64_t empty_mask_rows_out_addr = 0ULL);

    bool encode_philox_sample(
        id<MTL4ComputeCommandEncoder> enc,
        id<MTL4ArgumentTable> at,
        uint64_t out_u01_addr,
        uint64_t out_raw_u32_addr,
        const P9PhiloxSampleParams& params,
        uint64_t params_gpu_addr);

    // ---- 3-Slot Cycle Ring: Strict 1-CB & NP-1 Tier-1 Serialized 2-Deep ----
    struct CycleHandle {
        uint64_t cycle_id = 0;
        uint32_t slot = 0;
        uint64_t signal_val = 0;
        id<MTL4CommandBuffer> cb = nil;
        id<MTL4ComputeCommandEncoder> enc = nil;
        id<MTL4ArgumentTable> at = nil;
    };

    // Begins Strict 1-CB cycle `cycle_id` on rotating slot `cycle_id % 3` (drains any prior in-flight work).
    bool begin_strict_1cb_cycle(uint64_t cycle_id, CycleHandle& out_handle, std::string& error_out);

    // Ends encoding (emitting MTLStageDispatch|MTLStageBlit producer barrier), commits `CB[cycle_id]`,
    // signals MTLSharedEvent, and strictly waits for completion BEFORE returning.
    bool commit_and_wait_strict_1cb_cycle(CycleHandle& handle, uint64_t timeout_ms, std::string& error_out);

    // NP-1 Tier-1 Serialized 2-Deep API (up to 2 in-flight CBs on 3-slot ring [0..2]):
    //   - Waits strictly for `slot_signal_val[slot]` before resetting `cmd_allocs[slot]`.
    //   - Serializes CB[t+1] behind CB[t] via producer-side `barrierAfterStages:(MTLStageDispatch|MTLStageBlit)
    //     beforeQueueStages:(MTLStageDispatch|MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice`.
    //   - Uses `alloc_ev` strictly for CPU reclaim and hard drains (ZERO GPU waitForEvent:!).
    bool begin_2deep_serial_cycle(
        uint64_t cycle_id, CycleHandle& out_handle, uint64_t timeout_ms, std::string& error_out);
    bool commit_2deep_serial_cycle(CycleHandle& handle, std::string& error_out);
    bool wait_cycle_slot(uint32_t slot, uint64_t timeout_ms, std::string& error_out);
    bool drain_all_cycles(uint64_t timeout_ms, std::string& error_out);
    uint32_t in_flight_cb_count() const;
    uint64_t slot_signal_value(uint32_t slot) const;

    // Read the 8,704 B V41CycleReadout written by `cycle_id` from slot `cycle_id % 3`.
    V41CycleReadout read_cycle_readout(uint64_t cycle_id) const;

    // Fenced snapshot helper: returns true only when `cycle_id` completed on slot `cycle_id % 3`
    // and (for internal shared_event commits) `shared_event.signaledValue >= slot_signal_val`.
    bool snapshot_readout_if_fenced(uint64_t cycle_id, V41CycleReadout& out_ro) const;

    // Reset a single slot's DSparkContextCache(128) cursor and Philox seed deterministically
    // (NP-1 Race #8 fix: drains q4 before mutating ctx_pos/philox_seeds!).
    void reset_slot_state(uint32_t slot_id, uint64_t philox_seed = 0x9E3779B97F4A7C15ULL);
#endif

    bool is_ready() const;
    bool is_quarantined() const;
    static size_t quarantined_instance_count();
    const DsparkWeightPtrs& weight_ptrs() const;
    void set_conf_logits_ring_ptr(uint64_t gpu_addr);
    void set_mtp_num_experts_per_layer(const std::array<uint32_t, kDsparkNumLayers>& mtp_ne);
    const DsparkResidencyPolicy& policy() const;
    DsparkRingTelemetry ring_telemetry() const;
    uint64_t set12_projected_bytes() const;
    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool was_quarantined_ = false;
};

#ifdef V41_ENABLE_MLX_BRIDGE
#ifdef __OBJC__
// Live-verified libmlx.dylib 0.32.5 zero-copy interop bridge (RT2 Wheel 4: 100/100 PASS).
// Enforces BOTH mandatory ABI rules:
//   1. Compiled strictly with -DNDEBUG (enforced by #error above).
//   2. Strongly retains id<MTLBuffer> (via __bridge_retained + CFRelease deleter) AND
//      strongly retains id<MTLSharedEvent> until MLX's commandBufferWithUnretainedReferences completes!
class V41MlxZeroCopyBridge {
public:
    // Zero-copy wraps ANY MTLBuffer (including non-16KiB-multiple sizes such as [5, 5120] BF16 = 51,200 B)
    // into an mlx::core::array backed directly by `mtl_buf` with exact CFRelease deleter.
    static mlx::core::array wrap_mtl_buffer_zero_copy(
        id<MTLBuffer> mtl_buf,
        mlx::core::Shape shape,
        mlx::core::Dtype dtype,
        void (*on_release_hook)(void*) = nullptr);

    // Synchronizes MLX's q3 stream on a Metal 4.1 q4 MTLSharedEvent value via exported
    // mlx::core::metal::get_command_encoder(stream) -> end_encoding(false) -> encodeWaitForEvent:.
    // Strongly retains `q4_ev` until the MLX command buffer completes!
    static void encode_mlx_wait_for_q4_event(
        mlx::core::Stream mlx_stream,
        id<MTLSharedEvent> q4_ev,
        uint64_t signal_value);
};
#endif // __OBJC__
#endif // V41_ENABLE_MLX_BRIDGE

} // namespace omlx::v41::dspark
