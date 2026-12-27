// SPDX-License-Identifier: MIT
// Unified 8-Pillar Metal 4.1 40-Layer Direct-Dispatch Integration Engine (v3/v4 Milestone C)
// Wires P2 (StatePool + DecodeAttn), P3 (MoE C4/B2 NAX), P4 (Dense 2D MXFP8 NAX),
// P5 (W0-P1v2 Indexer), P6 (W0-P2v3 Flash-CSA2+Epi), P7 (SplitZip-12b Head/Embed +
// ECF4 + Native pread/F_NOCACHE DiskStreamEngramReader + HybridEngramController),
// and P8 (W0-P3v2 mHC + FP32 Gate + <15us CountingSort + MultiSeqMeta) onto P1's
// SINGLE shared MTLDevice, SINGLE shared MTL4CommandQueue (q4), SINGLE shared
// MTL4Compiler, and P1's unified <= 25-set ResidencyArena (ZERO duplicate P2 sets!).
//
// Canonical ABI: ../include/v41_metal41_abi.h (read-only single source of truth).

#pragma once

#include "../include/v41_metal41_abi.h"
#include "../include/v41_turbo_kv_codec.h"
#include "metal41_runtime.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace v41 {

namespace ane {
struct AneRingConfig;
} // namespace ane

namespace up3_p10 {
struct AneW0H4GateState;
} // namespace up3_p10

struct IntegratedInitSummary {
    bool ok = false;
    std::string error;
    bool p1_ready = false;
    bool p2_ready = false;
    bool p2_uses_shared_queue = false;
    bool p2_uses_shared_compiler = false;
    bool p2_residency_sets_accounted = false;
    bool p2_unified_in_arena = false;
    uint32_t p2_external_sets = 0;
    bool p3_ready = false;
    bool p4_ready = false;
    bool p5_ready = false;
    bool p6_ready = false;
    bool p7_ready = false;
    bool p8_ready = false;
    uint32_t p1_glue_pso_count = 0;
    uint32_t p3_pso_count = 0;
    uint32_t p3_pso_total_count = 0;
    uint32_t p5_pso_count = 0;
    uint32_t p8_pso_count = 0;
    uint32_t arena_active_sets = 0;
    uint32_t arena_external_sets = 0;
    uint32_t arena_max_sets = kMaxResidencySets;
    uint32_t default_engram_mode = kEngramEcf4BitPackRam;
    double init_ms = 0.0;
};

struct IntegratedSingleCbParityResult {
    bool ok = false;
    std::string error;
    uint32_t num_pillars_dispatched_single_cb = 0;
    uint32_t total_dispatches_in_single_cb = 0;
    double single_cb_gpu_ms = 0.0;
    double single_cb_wall_ms = 0.0;

    // REAL numerical parity metrics against independent FP64/FP32 CPU oracles (locked v3 bounds!)
    uint64_t p7_embed_bit_mismatches = 0;
    uint64_t p7_engram_ecf4_bit_mismatches = 0;
    bool     p8_mhc_neg0_preserved = false;
    uint32_t p8_mhc_h_max_bf16_ulp = 0;
    double   p8_mhc_h_max_abs_err = 0.0;
    double   p8_mhc_pre_max_abs_err = 0.0;
    double   p8_mhc_post_max_abs_err = 0.0;
    double   p8_mhc_comb_max_abs_err = 0.0;
    double   p4_wqa_rel_l2 = 0.0;
    double   p4_wkv_rel_l2 = 0.0;
    uint32_t p5_idx_mismatches = 0;
    uint32_t p2_attn_max_bf16_ulp = 0;
    double   p2_attn_rel_l2 = 0.0;
    uint64_t p6_csa2_epi_bit_mismatches = 0;
    double   p6_csa2_epi_rel_l2 = 0.0;
    uint32_t p8_gate_top6_mismatches = 0;
    double   p8_gate_weight_max_err = 0.0;
    uint32_t p8_csort_mismatches = 0;
    double   p3_moe_rel_l2 = 0.0;
    double   p7_head_rel_l2 = 0.0;
    uint32_t arena_active_sets = 0;
};

struct HybridCallbackWiringResult {
    bool ok = false;
    std::string error;
    uint32_t initial_mode = 0;
    uint32_t after_promote_mode = 0;
    uint32_t after_kv_pressure_mode = 0;
    uint32_t peak_active_sets = 0;
    bool detach_preceded_grow = false;
    bool callback_invoked_hybrid = false;
    bool callback_invoked_promote = false;
};

// Model topology covering both canonical 40-layer DeepSeek-V4.1-1214 and N-layer parity configs.
struct ModelTopologyConfig {
    uint32_t num_layers = kNumLayers;
    uint32_t vocab_size = kVocabSize;
    uint32_t n_routed_experts = kNumExperts;
    uint32_t topk = kTopK;
    uint32_t score_func = kGateScoreSqrtSoftplus;
    bool     norm_topk_prob = true;
    float    gate_temp = 1.0f;
    float    route_scale = 1.5f;
    float    norm_eps = 1e-20f;
    float    hc_eps = 1e-6f;
    float    swiglu_limit = 10.0f;
    uint32_t sinkhorn_iters = kHcSinkhornIters;
    float    rope_theta = 10000.0f;
    float    compress_rope_theta = 160000.0f;
    uint32_t original_seq_len = 65536u;
    float    rope_factor = 16.0f;
    float    beta_fast = 32.0f;
    float    beta_slow = 1.0f;
    int32_t  candidate_source_layer = 20;
    uint32_t engram_pad_id = 2u;
    uint32_t max_rope_pos = 0xFFFFFFFFu; // Unbounded Inline YaRN RoPE (0 B dynamic RAM!)
    bool     strict_dec1_exact_40l_c4 = false; // Default false: Hybrid 36L B2 (14S2) + 4L C4; true: 40L C4
    // Track B TB-2 Opt-In KV/Indexer Codec & Rotated-Domain Attention (STRICTLY OFF BY DEFAULT!)
    uint8_t  opt_in_kv_codec = kKvCodecNativeFp4;             // 0=none (Track A default), 1=TQ3, 2=TQ2_unbiased
    uint8_t  opt_in_idx_codec = kIdxCodecNativeFp4;           // 0=none (Track A default), 1=idx_turbo2 (Lyapunov gated)
    uint8_t  opt_in_kv_rot_attn_mode = kKvRotAttnB1SplitSoftmax; // 0=B1 Q+O Split-Softmax (default), 1=B2 wo_a-absorbed
    bool     opt_in_nondet_moe_combine = false; // TB-4 Track B opt-in (STRICTLY OFF by default!)
    bool     opt_in_ane_late_dense = false;     // TB-4 Track B opt-in Dual-ANE T4 fallback (STRICTLY OFF by default!)
    // NP-6: 4-option Set 12 head configuration (0=SZ12-only, 1=Option C unified g128,
    //   2=Option B unified g64, 3=Option D Dual-Head g32+g128, 4=Option A g32 M<=64).
    //   Safe default 0u (exact SZ12) pending W0-D4-4 40L KLD/mean_tau sign-off!
    uint32_t set12_head_option = 0u;
    float    t0_shortlist_tau = 2.0f;          // Margin cert threshold (fail-closed exact SZ12 fallback on margin < tau)
    uint32_t moe_scale_portfolio = 0u;       // NP-10: 0=2c(default), 1=b1-cap, 2=sel7-cap, 3=2a, 4=c4-exact
    uint32_t engram_codec = 1u;              // NP-10: 0=ECF4, 1=Canon-Mag-tANS12_2s(default), 2=2s_Par, 3=FP6_03125, 4=FP6_0625, 5=L1_2s+L14_FP6
    bool     engram_allow_lossy_fp6_gate = false; // Strictly OFF by default pending W0-D4-4 Gate 2 KLD!
    bool     use_huff8_embed = false;        // NP-10: opt-in/auto Huff8 32-stream embed_tokens
    bool     defer_engram_l14 = false;       // NP-10: Layered Prefill deferred L14 via engram_row_ids[1]
    uint32_t runtime_max_slots = 32u;        // NP-10: 32 default (-0.708 GiB), live resize 32 <-> 256!

    bool     ced_exact_invariance = false;     // UP6-P1: scopes L35_post..L39 BM=64 SK=1 G=8 strictly to is_prefill!
    uint32_t up6_p1_codec = 0u;                // UP6-P1: 0=Raw, 1=PAIR-5b-256/1024+shift_r, 2=Geo-4T u32+shift_r
    uint32_t up6_p1_m_crossover = 8u;          // UP6-P1: B <= M_crossover uses Dual-View; M > M_crossover uses raw NAX
    bool     opt_in_moe_w32_skip = false;      // Track-B UP6-P4 opt-in dynamic skip (OFF by default!)
    // UP6-TB1 (Track B Opt-In, STRICTLY OFF by default behind --opt-in-dense-mxfp6-e2m3):
    bool     opt_in_dense_mxfp6_e2m3 = false;
    uint32_t dense_mxfp6_e2m3_mode = 0u;           // 0=H2_zero (primary), 1=H1_zero, 2=H2_nz_03125, 3=H1_nz_03125
    bool     dense_mxfp6_e2m3_reuse_s_orig = false; // false=RNE-refitted s_2d, true=s_orig+6 reuse
    bool     opt_in_moe_p11_7b = false;        // UP6-TB2 Track B (--opt-in-moe-p11-7b), STRICTLY OFF by default!
    bool     opt_in_moe_p11_h2_lut = false;    // UP6-TB2 shootout: constant half2[128] (vs default simd_shuffle)
    bool     opt_in_moe_p12_11b_mid = false;   // UP6-TB2 Track B (--opt-in-moe-p12-11b-mid), STRICTLY OFF by default!
    bool     opt_in_act_mxfp8_tierb = false;   // UP6-TB3 Track B opt-in (--opt-in-act-mxfp8-tierb): STRICTLY OFF by default!

    bool     enable_p3_int8_nax = false;       // UP3-P8: P3 MoE g64+BF16 INT8 NAX (prefill B>=2 only; 0.000 ms B=1)
    bool     opt_in_p4_otf_e4m3_i8_g64 = false; // UP3-TB4a: --opt-in-p4-otf-e4m3-i8-g64 (OFF by default)
    bool     opt_in_p3_int8_g128_bf16 = false;  // UP3-TB4a: --opt-in-p3-int8-g128-bf16 (OFF by default)
    bool     opt_in_p5_int4b_keys = false;      // UP3-TB4a: --opt-in-p5-int4b-keys (OFF by default)
    bool     opt_in_pa6_atomic_partial = false; // UP3-TB4b: --opt-in-pa6-atomic-partial (OFF by default)
    std::vector<uint32_t> dspark_target_layer_ids = {37u, 38u, 39u}; // Canonical config.json text_config.dspark_target_layer_ids
    int32_t  dspark_noise_token_id = 128799;
    uint32_t dspark_n_routed_experts = 128u;
    std::array<uint32_t, kDsparkNumLayers> dspark_num_experts_per_layer = {
        kDsparkNumExperts, kDsparkNumExperts, kDsparkNumExperts};
    std::array<uint32_t, kDsparkNumLayers> mtp_ne = {kDsparkNumExperts, kDsparkNumExperts, kDsparkNumExperts}; // UP6-P11 per-layer
    uint32_t dspark_num_experts_per_tok = 3u;

    std::array<uint32_t, kNumLayers> compress_ratios{};
    std::array<int8_t, kNumLayers>   kv_src_idx{};
    std::array<uint8_t, kNumLayers>  is_kv_source{};
    std::array<uint8_t, kNumLayers>  is_index_source{};
    std::array<int8_t, kNumLayers>   engram_table_idx{};

    static ModelTopologyConfig canonical_40l() noexcept;
};

// Host pointer views for loading global & per-layer weights from in-memory tensors (fast parity tests / MLX bridge)
struct HostGlobalWeightsView {
    const uint16_t* embed_bf16 = nullptr;      // [vocab_size, 5120] bf16
    const uint16_t* head_bf16 = nullptr;       // [vocab_size, 5120] bf16
    const uint16_t* final_norm_bf16 = nullptr; // [5120] bf16
    // Optional Engram hashing metadata
    const uint32_t* engram_token_map = nullptr; // [vocab_size] uint32
    const uint64_t* engram_mults = nullptr;     // [4] uint64 (canonical shared mults)
    const uint32_t* engram_mods = nullptr;      // [2, 24] uint32 (per table)
    const uint32_t* engram_offs = nullptr;      // [2, 24] uint32 (per table)
    uint32_t engram_num_tables = 0;
};

struct HostLayerWeightsView {
    uint32_t layer_idx = 0;

    // Attention MXFP8 2D [32, 32] (weights packed uint32 [N, K/4], scales uint8 [N/32, K/32] or 1D [N, K/32])
    const uint32_t* wq_a_w = nullptr;
    const uint8_t*  wq_a_s = nullptr;
    bool            wq_a_s_is_2d = true;
    const uint32_t* wkv_w = nullptr;
    const uint8_t*  wkv_s = nullptr;
    bool            wkv_s_is_2d = true;
    const uint32_t* wq_b_w = nullptr;
    const uint8_t*  wq_b_s = nullptr;
    bool            wq_b_s_is_2d = true;

    // wo_a: EITHER MXFP8 (wo_a_w + wo_a_s != nullptr) OR lossless BF16 (wo_a_bf16 != nullptr, 1214 v1!)
    const uint32_t* wo_a_w = nullptr;
    const uint8_t*  wo_a_s = nullptr;
    bool            wo_a_s_is_2d = true;
    const uint16_t* wo_a_bf16 = nullptr; // [8192, 4096] bf16 when BF16

    const uint32_t* wo_b_w = nullptr;
    const uint8_t*  wo_b_s = nullptr;
    bool            wo_b_s_is_2d = true;

    const uint16_t* q_norm_bf16 = nullptr;   // [1280]
    const uint16_t* kv_norm_bf16 = nullptr;  // [512]
    const float*    attn_sinks_fp32 = nullptr; // [64]

    // Norms & mHC
    const uint16_t* attn_norm_bf16 = nullptr; // [5120]
    const uint16_t* ffn_norm_bf16 = nullptr;  // [5120]
    const float*    hc_attn_fn_fp32 = nullptr;   // [24, 20480]
    const float*    hc_attn_base_fp32 = nullptr; // [24]
    const float*    hc_attn_scale_fp32 = nullptr;// [3]
    const float*    hc_ffn_fn_fp32 = nullptr;    // [24, 20480]
    const float*    hc_ffn_base_fp32 = nullptr;  // [24]
    const float*    hc_ffn_scale_fp32 = nullptr; // [3]

    // Gate (native BF16 [E, 5120] preferred via UP6-P12 OR FP32 [E, 5120]; biases FP32 [E])
    const float*    gate_weight_fp32 = nullptr;
    const uint16_t* gate_weight_bf16 = nullptr;
    const float*    gate_bias_fp32 = nullptr;
    const float*    gate_bias_vl_fp32 = nullptr;

    // Routed MoE MXFP4 (raw unpacked uint32 [E, 2304, 640] & [E, 5120, 288] + uint8 scales [E, 2304, 160] & [E, 5120, 72])
    const uint32_t* experts_w1_u32 = nullptr;
    const uint8_t*  experts_w1_s = nullptr;
    const uint32_t* experts_w3_u32 = nullptr;
    const uint8_t*  experts_w3_s = nullptr;
    const uint32_t* experts_w2_u32 = nullptr;
    const uint8_t*  experts_w2_s = nullptr;

    // Shared Expert MXFP8 2D [32, 32]
    const uint32_t* shared_w1_w = nullptr;
    const uint8_t*  shared_w1_s = nullptr;
    bool            shared_w1_s_is_2d = true;
    const uint32_t* shared_w3_w = nullptr;
    const uint8_t*  shared_w3_s = nullptr;
    bool            shared_w3_s_is_2d = true;
    const uint32_t* shared_w2_w = nullptr;
    const uint8_t*  shared_w2_s = nullptr;
    bool            shared_w2_s_is_2d = true;

    // Optional KV-source Compressor (BF16)
    const uint16_t* comp_wkv_bf16 = nullptr;   // [512, 5120]
    const uint16_t* comp_wgate_bf16 = nullptr; // [512, 5120] (ratio==2)
    const uint16_t* comp_norm_bf16 = nullptr;  // [512]

    // Optional Indexer (wq_b MXFP8, wk/weights_proj/k_norm BF16)
    const uint32_t* idx_wq_b_w = nullptr;
    const uint8_t*  idx_wq_b_s = nullptr;
    bool            idx_wq_b_s_is_2d = true;
    const uint16_t* idx_wk_bf16 = nullptr;           // [128, 512] (kv_source only)
    const uint16_t* idx_k_norm_bf16 = nullptr;       // [128] (kv_source only)
    const uint16_t* idx_weights_proj_bf16 = nullptr; // [32, 5120]

    // Optional Engram (L1, L14)
    const uint32_t* engram_wkv_w = nullptr;
    const uint8_t*  engram_wkv_s = nullptr;
    bool            engram_wkv_s_is_2d = true;
    const uint16_t* engram_q_weight_bf16 = nullptr; // [4, 5120]
    const uint16_t* engram_k_weight_bf16 = nullptr; // [4, 5120]
};

struct CheckpointLoadResult {
    bool ok = false;
    std::string error;
    uint32_t layers_loaded = 0;
    uint32_t shards_read = 0;
    uint32_t mtp_tensors_skipped = 0;
    uint32_t c4_layers = 0;
    uint32_t b2_layers = 0;
    uint32_t engram_disk_tables_opened = 0;
    uint64_t total_resident_bytes = 0;
    uint32_t arena_active_sets = 0;
    double elapsed_ms = 0.0;
};

struct ForwardStepRequest {
    bool is_prefill = false;
    bool skip_logits = false;
    bool return_hidden_on_skip_logits = true; // UP3-P1 / F-PRE-3: false skips L39 FFN + final_norm + hidden copy
    bool return_hidden = false;
    bool return_final_hidden = false;
    bool last_token_only = true;
    // Token IDs [total_tokens] and optional image_mask [total_tokens] (empty -> all text)
    std::vector<int32_t> input_ids;
    std::vector<uint8_t> image_mask;
    // Optional pre-merged BF16 embeddings [total_tokens * kDim] (DEV-01 Vision VLM support).
    // When non-empty (or borrowed zero-copy ptr/count set by PyBufView), skips P7 embed_gather.
    std::vector<uint16_t> inputs_embeds_bf16;
    const uint16_t* inputs_embeds_bf16_ptr = nullptr;
    size_t inputs_embeds_bf16_count = 0u;
    // UP2-P9: When > 0 on logits fallback (e.g. logprobs=True), pack compact TopKLogprobRow
    // (24 B hdr + 8*lp_k B, <= 256) instead of materializing full [M, V] FP32 logits.
    uint32_t logprobs_top_k = 0u;
    // Decode: active_slots[B] (B == input_ids.size())
    std::vector<uint16_t> active_slots;
    // Prefill: canonical MultiSeqMeta (used when is_prefill == true)
    bool has_multiseq_meta = false;
    MultiSeqMeta multiseq_meta{};
    // Option A MTP / D-Spark pre-layer hidden tap capture (mean over 4 mHC streams -> BF16)
    bool capture_dspark_taps = false;
    std::vector<uint32_t> capture_layer_ids = {37u, 38u, 39u};
    // NP-1 (RT1-D1-12): Fuse K=0 / R=1 dspark_append_context into the SAME single CB!
    bool fuse_dspark_append_context = false;
    // Exact lossless multi-token linear verify snapshot (requires is_prefill && M <= 256)
    bool save_verify_state = false;
    // Option 3B fast multi-token linear/tree verify controls (O3B-P1 + O3B-P2)
    bool is_verify = false;
    bool fused_argmax_lse = false;
    bool transactional_verify = false;
    // NP-6 Track A Hard Quality Guard fields:
    //   T=0 K=32 shortlist is ONLY permitted when temperature==0.0 && top_p==1.0 && min_p==0.0 &&
    //   top_k<=32 && !prompt_logprobs && !has_active_grammar (ALL T>0/filtered/grammar/logprobs -> exact SZ12!).
    bool allow_t0_k32_shortlist = false;
    float sampling_temperature = 0.0f;
    float sampling_top_p = 1.0f;
    float sampling_min_p = 0.0f;
    uint32_t sampling_top_k = 0u;
    bool request_prompt_logprobs = false;
    bool has_active_grammar = false;
    std::vector<uint64_t> tree_anc_masks; // Optional [M] uint64 tree ancestor bitmasks (R <= 64)
    std::vector<uint16_t> tree_depths;    // Optional [M] uint16 tree node depths
    std::vector<uint16_t> tree_parents;   // Optional [M] uint16 tree parent indices (0xFFFF = root)
    // Workstream 1: Exact Lossless CED Prefill (opt-in!)
    //   0 = off (full 40L), 1 = exact_wedge (2541->128), 2 = exact_flat (2541 across L20..L39)
    uint32_t ced_tail_mode = 0u;
    uint32_t ced_total_prompt_len = 0u;              // 0 => single-chunk L = seq_start_pos + seq_len
    uint32_t ced_tail_override = 0u;                 // 0 => canonical T_exact = 128 + 19 * 127 = 2541
    bool     ced_forbid_skip_for_prefix_snapshot = false; // Auto-fallback guard for mid-prompt prefix cache snapshots
    // DEV-04: Optional per-sequence metadata for lossless Phase-1 multi-seq CED prefill
    std::vector<uint32_t> seq_total_prompt_lens;     // Optional [num_seqs] total prompt lengths (0/empty => c_end_s)
    std::vector<uint8_t>  seq_forbid_ced_snapshot;   // Optional [num_seqs] per-seq snapshot forbid flags (empty => ced_forbid_skip_for_prefix_snapshot)
    // UP4-P10: Optional [3]-ring verify grammar bitmask binding (0 B overhead when use_grammar_mask == false)
    bool     use_grammar_mask = false;
    uint64_t grammar_ring_idx = 0ULL;
    std::vector<uint32_t> grammar_bitmask_words;     // Optional [M_out, kP9GrammarWordsPerRow] inline upload
    // Track B (TB-1) strictly opt-in bounded-KLD unnormalized k=5 MoE routing.
    // nullopt => inherit engine setting (default false); false => force exact Track A k=6;
    // true => force opt-in k=5 (SpecDec verify still requires effective opt_in_moe_k5_specdec).
    std::optional<bool> opt_in_moe_k5_unnorm = std::nullopt;
    std::optional<bool> opt_in_moe_k5_specdec = std::nullopt;
    // TB-4 Track B opt-in flags (STRICTLY OFF by default; 0.000000% Track A drift when false!)
    bool     opt_in_nondet_moe_combine = false;
    bool     opt_in_ane_late_dense = false;
    bool     echo = false;
    // NP-5: Bit-exact <=1M CED triangular wedge invariance (0.000000e+00 raw FP32 parity)
    bool     ced_exact_invariance = false;
    // NP-7 (RT1-D5-16 / C1..C3): Complete CED_PARTIAL two-pass replay controls:
    //   - skip_kv_update: bypasses Compressor, Indexer key update, partial_kv/gate, win_ring update,
    //     slot_pos advance, & BOTH engram_hist commit sites (:4103-4120 & :3759)!
    //   - stop_after_layer: stop cleanly after executing layers [0 .. stop_after_layer] (0xFFFFFFFF => all)
    //   - engram_hist_override_l1 / l14: per-layer pre-step engram_hist[3] override for Way 1A/1B replay!
    bool     skip_kv_update = false;
    uint32_t stop_after_layer = 0xFFFFFFFFu;
    bool     has_engram_hist_override_l1 = false;
    std::array<int64_t, kEngramHistoryDepth> engram_hist_override_l1{{-1LL, -1LL, -1LL}};
    bool     has_engram_hist_override_l14 = false;
    std::array<int64_t, kEngramHistoryDepth> engram_hist_override_l14{{-1LL, -1LL, -1LL}};
    // NP-7 (RT1-D5-17 / C4..C5): Hardened FlowPrefill Layered Prefill controls:
    //   - start_layer / end_layer_exclusive: execute layer slice [start_layer .. end_layer_exclusive)
    //     saving/restoring dedicated checkpoint outside h4_a/b + deferring engram_hist/slot_pos commits
    //     until final chunk layer (L19 in CED or L39 in full 40L)!
    bool     layered_prefill_active = false;
    uint32_t layered_start_layer = 0u;
    uint32_t layered_end_layer_exclusive = 0u;       // 0 => run to n_layers
    uint32_t layered_group_size = 2u;                // Event-driven G=2 layer granularity
    bool     layered_keep_l14_engram = true;         // 208.16 MiB keep L14 vs 160.16 MiB re-gather
    bool     layered_decode_waiting = false;         // Event-driven pause gate (0 copy when false!)
    // NP-7 (RT1-D5-15 / v25): 12T SME2p1 expert-level split-E configuration (E_cpu=6..8)
    bool     enable_sme2_splite = false;
    uint32_t sme2_splite_e_cpu = 0u;                 // 0 => live-tuned default (6 @ 4K, 8 @ 8K)
    uint32_t sme2_splite_threads = 12u;              // 12T Super default (24P A/B configurable)
    uint32_t sme2_splite_policy = 0u;                // 0=heaviest, 1=lowest_non_empty, 2=balanced_me
    uint32_t sme2_splite_affinity = 0u;              // 0=super12t, 1=perf24p, 2=all36t
    // NP-7: Async 2-deep SSD Engram prefetch slot (-1 = sync, 0/1 = consume pre-fetched slot)
    int32_t  engram_ssd_async_slot = -1;
    // NP-3 Controls (v3 + v25):
    //   - zkc_c_enabled: clean A/B toggle for deferred SD-02 40L ZKC-C FIFO verification (default true when num_microbatches==1u)
    //   - verify_pool_bf_rows_override: 0 => auto (64 MiB=65536 rows default; 96 MiB=98304 rows if R=12..16), or explicit {32768, 65536, 98304, 131072}
    bool     zkc_c_enabled = true;
    uint32_t verify_pool_bf_rows_override = 0u;

    // UP6-P8: Shared-prefix coalescing metadata (0 => disabled / independent KV scan)
    uint32_t shared_prefix_tokens_aligned256 = 0u;
    uint32_t shared_prefix_slot_id = 0u;

    // UP2-P6 Part C: Runtime selector for real NAX MODE1 64H cold-SLC A/B vs ZKC-C 64H BF16
    //   0 = off (ZKC-C / V3_SHORT BF16), 1 = Option D (BK=64, 12,816 B, ced_exact-safe), 2 = Option C (BK=16 D=256, 12,424 B)
    uint32_t mode1_variant = 0u;
    bool     opt_in_bqr2 = false;                    // Strictly OFF by default; requires all 6 can_enable_mode1_bqr2 gates
    bool     strict_bitwise_ced_invariance = false;  // UP3-P3 opt-in: force NO_MR4 + BM16_fast BK=64 + disable encode_b1 on L39 M_q=1
    // UP3-P4 (B8 Option D+C): 0.00 MiB extra Set 24 multi-seq DSpark capture aliased into sc.verify_pool_bf
    // when !transactional_verify && num_seqs <= 64, with optional Option C tail-only filtering and
    // in-CB 8-pass tiled drain via sc.dspark_main_in (15 MiB) -> Set 12 ctx_ring.
    std::vector<uint32_t> dspark_tail_target_lens;   // Optional [num_seqs] target prompt lengths for Option C filter
    bool     dspark_drain_to_ctx_ring = false;       // Run in-CB tiled drain via sc.dspark_main_in -> ctx_ring
    // UP3-P4 Hard MODE1 gate: NO G=4 <= 640 MiB escape hatch for K_pack > 4 on ctx >= 64K!
    bool     mode1_direct_paged_ready = false;
    bool     p6_s_pc_chunked = true;
};
using IntegratedForwardRequest = ForwardStepRequest;

// UP3-P4 (RT2-D5-02 / RT2-D5-10): Closed-form dynamic M_max controller with exact Set24 slopes,
// hard watchdog cushion (14.50 GiB), immediate defensive step-down, and 0.50 GiB / 2-chunk up-hysteresis.
enum class Set24Profile : uint32_t {
    kS13 = 0u, // Exact 24-phase colored Track A: 192.0 KiB/tok, dec_base = 0.6515 GiB
    kS3  = 1u, // Conservative colored (h4_a/b live): 248.0 KiB/tok, dec_base = 0.6798 GiB
    kS8  = 2u, // Worst-case additive (B=8 + Arm B + L0/L13): 288.0 KiB/tok, dec_base = 0.9400 GiB
};

struct MMaxState {
    uint32_t prev_m_max = kMaxPrefillChunk; // 8192u
    uint32_t up_stable_chunks = 0u;
};

struct MMaxParams {
    double dec_base_set24_gib = 0.6515;     // S13 @ M=512 (0.6798 for S3; NEVER stale 0.800!)
    double slope_kib_per_tok  = 192.0;      // S13 safe slope (S3: 248.0, S8: 288.0)
    double hard_floor_gib     = 14.50;      // +0.50 GiB cushion above 14.00 GiB live rev5 vm_watchdog
    double up_hysteresis_gib  = 0.50;       // Deadband required before stepping UP
    uint32_t min_up_stable    = 2u;         // Consecutive clean chunks required before step-up
    uint32_t lo_tok           = 512u;
    uint32_t hi_tok           = kMaxPrefillChunk; // 8192u
};

inline MMaxParams make_m_max_params(Set24Profile profile) noexcept {
    MMaxParams p{};
    switch (profile) {
        case Set24Profile::kS13:
            p.dec_base_set24_gib = 0.6515;
            p.slope_kib_per_tok  = 192.0;
            break;
        case Set24Profile::kS3:
            p.dec_base_set24_gib = 0.6798;
            p.slope_kib_per_tok  = 248.0;
            break;
        case Set24Profile::kS8:
            p.dec_base_set24_gib = 0.9400;
            p.slope_kib_per_tok  = 288.0;
            break;
    }
    p.hard_floor_gib = 14.50;
    p.up_hysteresis_gib = 0.50;
    p.min_up_stable = 2u;
    p.lo_tok = 512u;
    p.hi_tok = kMaxPrefillChunk;
    return p;
}

inline uint32_t clamp_floor_512(double raw_tok, uint32_t lo, uint32_t hi) noexcept {
    if (raw_tok <= static_cast<double>(lo)) return lo;
    const uint32_t floored = (static_cast<uint32_t>(raw_tok) / 512u) * 512u;
    if (floored < lo) return lo;
    return (floored > hi) ? hi : floored;
}

inline uint32_t compute_m_max(
    uint64_t avail_clean_rev5_bytes,
    uint64_t cur_set24_bytes,
    const MMaxParams& p,
    MMaxState& st) noexcept {
    constexpr double kGiB = double(1ULL << 30);
    constexpr double kKiB = 1024.0;
    const double avail_gib = double(avail_clean_rev5_bytes) / kGiB;
    const double cur_s24_gib = double(cur_set24_bytes) / kGiB;
    // Add back prefill growth already resident in Set 24 so Chunk 2 NEVER self-subtracts!
    const double growth_already_alloc = (cur_s24_gib > p.dec_base_set24_gib)
        ? (cur_s24_gib - p.dec_base_set24_gib)
        : 0.0;
    const double budget_gib = (avail_gib + growth_already_alloc) - p.hard_floor_gib;
    const double tok_per_gib = kGiB / (p.slope_kib_per_tok * kKiB);
    const uint32_t raw_m = clamp_floor_512(budget_gib * tok_per_gib, p.lo_tok, p.hi_tok);

    if (raw_m < st.prev_m_max) {
        st.prev_m_max = raw_m; // Immediate defensive step-down (zero watchdog overshoot!)
        st.up_stable_chunks = 0u;
        return raw_m;
    }
    if (raw_m > st.prev_m_max) {
        const uint32_t hyst_m = clamp_floor_512(
            (budget_gib - p.up_hysteresis_gib) * tok_per_gib, p.lo_tok, p.hi_tok);
        if (hyst_m > st.prev_m_max) {
            st.up_stable_chunks += 1u;
            if (st.up_stable_chunks >= p.min_up_stable) {
                st.prev_m_max = (hyst_m > st.prev_m_max) ? hyst_m : st.prev_m_max;
                st.up_stable_chunks = 0u;
            }
            return st.prev_m_max;
        }
    }
    st.up_stable_chunks = 0u;
    return st.prev_m_max;
}

inline constexpr uint32_t kDsparkOptionDMaxSeqs = 64u;     // 64 * 128 * 3 * 5120 * 2 = 240.00 MiB <= 256.00 MiB verify_pool_bf!
inline constexpr uint32_t kDsparkOptionDTailRows = 128u;    // Trailing 128 rows per finishing sequence
inline constexpr uint32_t kDsparkDrainTileRows   = 512u;    // Matches sc.dspark_main_in (512 * 15360 * 2 B = 15.00 MiB!)
inline constexpr uint32_t kP5DefaultSTileCap     = 1024u;   // UP3-P4 (B22): raised from 256u -> 1024u when ring fits
inline constexpr uint32_t kP5PostCandMaxS        = 4096u;   // UP3-P4 (B22): S_pc <= 4096 chunking cap
inline constexpr uint64_t kMode1HardGateCtxToks  = 65536ULL;// Hard MODE1 gate: ctx >= 64K with K_pack > 4 requires MODE1!

struct IntegratedEmbedResult {
    bool ok = false;
    std::string error;
    uint32_t rows = 0;
    uint32_t cols = kDim;
    std::vector<uint16_t> embed_bf16;
};

struct SlotStateExportResult {
    bool ok = false;
    std::string error;
    int32_t slot_pos = -1;
    uint32_t win_len = 0;
    uint32_t partial_rows = 0; // 1 when (token_count & 1) == 1, else 0
    std::vector<uint8_t> win_ring; // [40, win_len, 528] chronological
    std::array<uint32_t, kNumKvSrcLayers> kv_row_counts{};
    std::array<std::vector<uint8_t>, kNumKvSrcLayers> kv_rows;  // [n_i, 288]
    std::array<std::vector<uint8_t>, kNumKvSrcLayers> idx_rows; // [n_i, 68]
    std::vector<float> partial_kv;   // [3, partial_rows, 512]
    std::vector<float> partial_gate; // [3, partial_rows, 512]
    std::array<int64_t, kEngramHistoryDepth> engram_hist{{-1LL, -1LL, -1LL}};
    std::array<std::vector<int32_t>, kNumKvSrcLayers> page_ids;
};

struct SlotStateImportView {
    uint32_t token_count = 0;
    const uint8_t* win_ring_ptr = nullptr;
    size_t win_ring_bytes = 0;
    std::array<const uint8_t*, kNumKvSrcLayers> kv_rows_ptr{};
    std::array<size_t, kNumKvSrcLayers> kv_rows_bytes{};
    std::array<const uint8_t*, kNumKvSrcLayers> idx_rows_ptr{};
    std::array<size_t, kNumKvSrcLayers> idx_rows_bytes{};
    const float* partial_kv_ptr = nullptr;
    size_t partial_kv_floats = 0;
    const float* partial_gate_ptr = nullptr;
    size_t partial_gate_floats = 0;
    const int64_t* engram_hist_ptr = nullptr;
    size_t engram_hist_count = 0;
};

struct SlotCowForkResult {
    bool ok = false;
    uint32_t shared_pages = 0;
    uint32_t cloned_trailing_pages = 0;
    bool restored_odd_partials = false;
    std::string error;
};

struct ForwardStepResult {
    bool ok = false;
    std::string error;
    uint32_t num_layers_executed = 0;
    uint32_t output_rows = 0;
    uint32_t output_cols = 0; // vocab_size (FP32) or kDim (BF16 when skip_logits==true)
    bool     output_is_bf16 = false;
    uint32_t single_cb_dispatches = 0;
    double   disk_engram_ms = 0.0;
    double   gpu_ms = 0.0;
    double   wall_ms = 0.0;
    std::vector<float>    logits_fp32;
    std::vector<uint16_t> hidden_bf16;
    // UP2-P9: Compact TopKLogprobRow packed bytes (output_rows * (24 + 8 * topk_logprob_k)).
    std::vector<uint8_t>  topk_logprob_rows;
    uint32_t              topk_logprob_k = 0u;
    // Option A MTP / D-Spark captured pre-layer h4 stream-mean BF16 hidden taps [rows, num_taps * 5120]
    std::vector<uint16_t> dspark_hidden_bf16;
    uint32_t dspark_capture_rows = 0;
    uint32_t dspark_capture_row_offset = 0;
    uint32_t dspark_capture_cols = 0;
    // Option 3B fused SplitZip-12b lm_head (argmax, max_val, LSE) outputs when fused_argmax_lse == true
    std::vector<uint32_t> argmax_tokens;
    std::vector<float>    argmax_vals;
    std::vector<float>    lse_vals;
    bool dspark_ring_fused_in_cb = false;
    // Workstream 1: Exact Lossless CED execution telemetry
    uint32_t ced_mode_applied = 0u;
    uint32_t ced_layers_skipped = 0u;
    uint32_t ced_active_token_layers_l20_39 = 0u;
    std::string ced_fallback_reason;
    // Track B (TB-1) effective MoE top-K applied on target layers (6 default Track A, 5 when TB-1 active)
    uint32_t moe_topk_applied = kTopK;
    // TB-4 Track B opt-in execution telemetry
    bool     tb4_atomic_w2_used = false;
    uint32_t tb4_atomic_w2_bands = 0u;
    bool     tb4_ane_late_dense_active = false;
    uint32_t tb4_ane_late_dense_dispatches = 0u;
    double   tb4_ane_ms = 0.0;
    std::string tb4_ane_late_dense_reason;
    // NP-7 FlowPrefill & split-E execution telemetry
    bool     layered_paused = false;
    uint32_t layered_next_layer = 0u;
    uint64_t layered_checkpoint_bytes = 0ULL;
    uint32_t splite_experts_offloaded = 0u;
    double   splite_cpu_ms = 0.0;
    double   splite_combine_ms = 0.0;
};

struct DsparkLoadResult {
    bool ok = false;
    std::string error;
    bool loaded = false;
    uint32_t set_id = kDenseHeadDsparkSetId;
    uint64_t bytes = 0;
    uint64_t set12_projected_bytes = 0;
    uint64_t mtp_scales_checked = 0;
    uint64_t escapes = 0;
    uint32_t woa_exact_layers = 0;
    uint32_t draft_head_mode = kDraftHeadQ4G32FullVocab;
    uint64_t markov_head_bytes = 0;
    double elapsed_ms = 0.0;
};

struct SpeculativeStepRequest {
    std::vector<uint16_t> active_slots;            // [B]
    std::vector<int32_t>  draft_tokens;            // [M = sum(R_b)] verify tokens (or [B] seed tokens when !run_target_verify)
    std::vector<uint32_t> seq_lens;                // Optional [B] ragged R_b (empty => uniform M/B)
    std::vector<int32_t>  seq_start_pos;           // Optional [B] (empty => slot_pos + 1)
    std::vector<uint64_t> tree_anc_masks;          // Optional [M] uint64 masks (R <= 64)
    std::vector<uint16_t> tree_depths;             // Optional [M] uint16 depths
    std::vector<uint16_t> tree_parents;            // Optional [M] uint16 parents (0xFFFF = root)
    uint32_t k_draft = 5u;                         // Draft chain length (0 = K=0 fast bypass WITH context ring update!)
    float    temperature = 0.0f;                   // 0.0 = greedy, >0 = stochastic Philox4x32-10
    float    top_p = 1.0f;                         // (0, 1) active; <=0 or >=1 disabled (native GPU exact filter!)
    uint32_t top_k = 0u;                           // >0 active; 0 disabled (native GPU exact filter!)
    float    min_p = 0.0f;                         // (0, 1] active; <=0 disabled (native GPU exact filter!)
    uint32_t min_tokens_to_keep = 1u;              // >= 1 (for min_p)
    uint64_t grammar_digest = 0ULL;                // UP2-P7: digest matched in live_match
    uint32_t filter_mode = 0u;                     // UP2-P7: kP9FilterMode* matched in live_match
    bool     needs_kernel1b = false;               // True only if unsupported custom logits_processors active
    int32_t  eos_token_id = -1;
    bool     run_target_verify = true;             // Run native target model verify when loaded
    bool     sam_bypass = false;
    bool     append_context = true;                // Append accepted target hidden states to DSparkContextCache(128) (false for post-TreeSpark draft-only)
    bool     force_append_context = false;         // DEV-09: Force D-Spark context append even when k_draft == 0 (default false skips verify(k=0) overhead)
    // NP-1 Tier-1 Serialized 2-Deep controls:
    //   - `reserve_ahead_tokens` (>= R_{t+1}) kept reserved in V41VerifyCommitArgs so CB[t+1]
    //     never sees its speculative pages released/zeroed while in flight!
    //   - `enable_2deep_serial` enables non-blocking submit/reap via submit_speculative_2deep_serial()
    //     + reap_speculative_2deep_serial() with 1-step-late discard + GPU delta rollback!
    uint32_t reserve_ahead_tokens = 0u;
    bool     enable_2deep_serial = false;
    bool     enable_tpos_2deep_ring = false;       // If false on T>0, drains 1-deep instead of +78.9 MiB base_logits[2]
    // Optional pre-computed verify inputs when run_target_verify == false (standalone DSpark tests)
    // OR explicit stochastic T > 0 draft_logits [B, K_max, V] & draft_lse [B, K_max] (C4!)
    std::vector<uint32_t> supplied_target_argmax;  // [M]
    std::vector<float>    supplied_target_lse;     // [M]
    std::vector<uint16_t> supplied_hidden_bf16;    // [M, 15360] or [M, 5120]
    uint32_t              supplied_hidden_cols = 0u;
    std::vector<float>    supplied_draft_logits;   // Optional [B, K_max, V] FP32 for T > 0
    std::vector<float>    supplied_draft_lse;      // Optional [B, K_max] FP32 for T > 0
    std::vector<float>    supplied_target_logits;  // Optional [M, V] FP32 when run_target_verify == false && T > 0
    // Track B (TB-1) strictly opt-in bounded-KLD unnormalized k=5 MoE routing.
    // nullopt => inherit engine setting (default false); false => force exact Track A k=6;
    // true => force opt-in k=5 (SpecDec verify still requires effective opt_in_moe_k5_specdec).
    std::optional<bool>   opt_in_moe_k5_unnorm = std::nullopt;
    std::optional<bool>   opt_in_moe_k5_specdec = std::nullopt;
    // NP-9: xgrammar bitmask (16,160 B/row = 4,040 int32 words/row) + forced exact SZ12
    bool                  grammar_active = false;
    std::vector<int32_t>  grammar_bitmask;         // Optional [M * 4040] int32 bitmask
    std::vector<uint32_t> grammar_row_active;      // Optional [M] uint32 (1=apply mask, 0=skip)
    // UP4-P10: [3]-ring verify grammar bitmask + optional Tier-1 GPU-native DFA (<= 256 states, 3.945 MiB)
    bool                  use_grammar_mask = false;
    uint64_t              grammar_ring_idx = 0ULL;
    std::vector<uint32_t> grammar_bitmask_words;   // Optional [M, kP9GrammarWordsPerRow] inline upload
    bool                  use_tier1_dfa = false;
    std::vector<uint32_t> tier1_dfa_init_states;   // Optional [B] starting DFA state per active slot
};

struct SpeculativeStepResult {
    bool ok = false;
    std::string error;
    uint64_t cycle_id = 0;
    std::vector<uint8_t> accepted_counts;
    std::vector<std::vector<int32_t>> emitted_tokens;
    std::vector<std::vector<float>> conf_logits; // NP-8 (SD-01): full multi-depth [B][k_steps] from sc.dspark_conf_logits_ring[cycle_slot]
    std::vector<std::vector<int32_t>> next_draft_tokens;
    std::vector<int32_t> next_alt_root_tokens;
    std::vector<int32_t> slot_pos_after;
    double gpu_ms = 0.0;
    double cpu_gap_us = 0.0;
    bool kernel1b_fallback = false;
    bool overflow = false;
    uint32_t moe_topk_applied = kTopK;
    bool empty_mask = false;
    uint32_t readout_status_flags = 0u;
    uint32_t cb_slot = 0u;
    uint64_t signal_val = 0ULL;
    bool deferred_admission_required = false;
};

struct Speculative2DeepHandle {
    bool ok = false;
    std::string error;
    uint64_t cycle_id = 0ULL;
    uint32_t cb_slot = 0u;
    uint64_t signal_val = 0ULL;
    bool drafted = false;
    bool is_stochastic = false;
    uint32_t batch_size = 0u;
    uint32_t k_steps = 0u;
    std::vector<uint16_t> active_slots;
};

inline constexpr uint64_t np1_align_up_128(uint64_t x) noexcept {
    return (x + 127ULL) & ~127ULL;
}

// Pure-CPU helper computing exact NP-1 B=32 per-slot delta rollback bytes for R_max in {1,6,8,12,16}
// matching Lean (np1DeltaRollbackBytesPerSlot) and Z3 (04_blit_and_scratch_bounds.smt2 #12) bit-for-bit:
// 128 B-aligned sections: meta (76/100 -> 128 B), partial_kv+gate (24,576 B), win_ring (40*R*528 B),
// dspark_ctx_ring (3*R*1024 B), DSpark transients (4,260 -> 4,352 B), and kv/idx tail rows
// (3*((R+2)/2)+R)*356 B (odd start token spans (R+2)/2 R2 pairs).
inline constexpr uint64_t compute_np1_delta_rollback_bytes_per_slot(
    uint32_t r_max, bool include_engram_hist2 = true) noexcept {
    const uint64_t scalar_meta = 4ULL + 4ULL + 8ULL + 4ULL + 24ULL + (include_engram_hist2 ? 24ULL : 0ULL) + 32ULL; // slot_pos+flags+philox+ctx_pos+engram[1..2]+pt_delta
    const uint64_t meta_bytes = np1_align_up_128(scalar_meta);                    // 128 B (both 76 B and 100 B fit)
    const uint64_t partial_kv_gate = 24576ULL;                                    // 3 * 2 * 512 * 4 * 2 (128 B aligned)
    const uint64_t win_ring_delta = np1_align_up_128(40ULL * uint64_t(r_max) * 528ULL);
    const uint64_t dspark_ctx_delta = np1_align_up_128(3ULL * uint64_t(r_max) * 1024ULL);
    const uint64_t dspark_transients = np1_align_up_128(4260ULL);                 // conf_logits(32)+conf_probs(32)+draft_toks/lse/logp(96)+seed(4)+mk_embed_hist(4096) -> 4,352 B
    const uint64_t r2_slots = (uint64_t(r_max) + 2ULL) / 2ULL;
    const uint64_t kv_idx_tail_rows = np1_align_up_128((3ULL * r2_slots + uint64_t(r_max)) * 356ULL);
    return meta_bytes + partial_kv_gate + win_ring_delta + dspark_ctx_delta + dspark_transients + kv_idx_tail_rows;
}

// NP-1 (RT1-D1-04 + RT2-D1 + v25): Tier 2 concurrent disjoint overlap is strictly BANNED under
// ITL SLOs / mixed P||D and auto-disabled at >= 4 active KV slabs. When permitted on throughput-only
// multi-chunk prefill, source buffer parity MUST use `(iter & 1)` (100% disjoint, NEVER `slot & 1`!).
inline constexpr bool is_tier2_disjoint_prefill_allowed(
    uint32_t active_kv_slabs, bool itl_slo_active, bool has_active_decode) noexcept {
    return (active_kv_slabs < 4u) && !itl_slo_active && !has_active_decode;
}

inline constexpr uint32_t tier2_disjoint_buffer_index(uint64_t iter) noexcept {
    return static_cast<uint32_t>(iter & 1ULL);
}

struct Up5TelemetryStatsResult {
    uint32_t mode = 0u;
    uint64_t total_allocated_bytes = 0ULL;
    uint64_t dropped_metrics_events = 0ULL;
    uint64_t dropped_replay_events = 0ULL;
    uint64_t dropped_replay_chunks = 0ULL;
    uint64_t dropped_ineligible = 0ULL;
    uint64_t flushed_metrics_events = 0ULL;
    uint64_t flushed_replay_chunks = 0ULL;
    uint64_t flusher_errors = 0ULL;
    uint32_t worker_qos_applied = 0u;
    bool     counter_heap_ready = false;
    bool     counter_heap_gpu_resolve = false;
    bool     counter_heap_quarantined = false;
    uint64_t counter_heap_total_bytes = 0ULL;
    uint64_t counter_heap_freq_hz = 0ULL;
};

struct GrowKvSlabResult {
    bool ok = false;
    bool grew = false;
    uint32_t active_kv_slabs = 0;
    uint32_t n_kv_pages_cap = 0;
    uint32_t active_sets_on_queue = 0;
    std::string error;
};

struct ReservationStatsResult {
    uint32_t admission_page_limit = 0;
    uint32_t free_kv_pages = 0;
    uint32_t available_admission_pages = 0;
    uint32_t reserved_pages = 0;
    uint32_t queued_reservations = 0;
    uint32_t active_kv_slabs = 0;
    uint32_t max_kv_slabs = 0;
    uint32_t preemptions_performed = 0;
};

struct HeartbeatStatsResult {
    bool     running = false;
    uint64_t refresh_count = 0;
    uint64_t skipped_busy_sets = 0;
    uint64_t skipped_pressure_count = 0;
    double   last_duration_us = 0.0;
    bool     memory_pressure_critical = false;
    uint64_t recommended_max_working_set_bytes = 0;
};

struct ResidencySummaryResult {
    ResidencyStats arena_stats{};
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t current_allocated_bytes = 0;
    std::array<uint64_t, kEngramTotalResidencySets> engram_l1_slab_bytes{};
    std::array<uint64_t, kEngramTotalResidencySets> engram_l14_slab_bytes{};
    std::array<uint64_t, kEngramTotalResidencySets> engram_paired_set_bytes{};
    uint64_t engram_l1_total_bytes = 0;
    uint64_t engram_l1_meta_bytes = 0;
    uint64_t engram_l14_total_bytes = 0;
    uint64_t engram_l14_meta_bytes = 0;
    uint64_t engram_ecf4_total_bytes = 0;
    uint64_t dspark_set12_bytes = 0;
    uint64_t scratch_set_bytes = 0;
    uint32_t dspark_residency_set_id = kDenseHeadDsparkSetId;
    uint32_t active_kv_slabs = 0;
    uint32_t max_kv_slabs = 0;
    uint32_t n_kv_pages_cap = 0;
    uint32_t kv_residency_set_count = 0;
    uint32_t idx_residency_set_count = 0;
    uint32_t cow_clones_performed = 0;
    uint64_t gpu_freed_pages_drained = 0;
};

struct WoBLoraLoadResult {
    bool ok = false;
    std::string error;
    std::string adapter_dir;
    uint32_t rank = 0;
    float alpha = 0.0f;
    float scale = 0.0f;
    uint32_t num_layers = 0;
    std::vector<uint32_t> layers;
    uint64_t bytes = 0;
};

struct WoBLoraInfoResult {
    bool loaded = false;
    std::string adapter_dir;
    uint32_t rank = 0;
    float alpha = 0.0f;
    float scale = 0.0f;
    uint32_t num_layers = 0;
    std::vector<uint32_t> layers;
    uint64_t bytes = 0;
};

class IntegratedForwardEngine {
public:
    IntegratedForwardEngine(Metal41Runtime* runtime, const std::string& native_root_dir);
    ~IntegratedForwardEngine();

    IntegratedForwardEngine(const IntegratedForwardEngine&) = delete;
    IntegratedForwardEngine& operator=(const IntegratedForwardEngine&) = delete;

    // Initializes P1 glue + P2..P8 onto P1's shared MTLDevice, MTL4CommandQueue, MTL4Compiler,
    // and unified <= 25-set ResidencyArena (ZERO duplicate external P2 residency sets!).
    // Optional Track B TB-2 codec parameters default strictly to 0 (OFF — Track A 100% untouched!).
    IntegratedInitSummary initialize(
        uint32_t n_kv_pages_cap = 1024u,
        uint8_t opt_in_kv_codec = kKvCodecNativeFp4,
        uint8_t opt_in_idx_codec = kIdxCodecNativeFp4,
        uint8_t opt_in_kv_rot_attn_mode = kKvRotAttnB1SplitSoftmax);

    bool is_ready() const noexcept;
    bool has_loaded_weights() const noexcept;
    uint32_t max_slots() const noexcept;
    bool mode1_direct_paged_ready() const noexcept;
    IntegratedInitSummary init_summary() const;
    const ModelTopologyConfig& topology() const noexcept;

    // Configure model topology (default canonical 40-layer 1214 or N-layer parity model).
    bool configure_topology(const ModelTopologyConfig& cfg, std::string& error_out);

    // Track B (TB-1) strictly opt-in bounded-KLD unnormalized k=5 MoE routing configuration.
    // Strictly OFF by default (0.000000% Track A drift). When enabled, applies to R=1 decode
    // only unless allow_specdec=true explicitly opts into SpecDec R>=2 stacking (W0-TB1-TAU).
    void configure_opt_in_moe_k5(bool enabled, bool allow_specdec = false) noexcept;
    bool opt_in_moe_k5_unnorm_enabled() const noexcept;
    bool opt_in_moe_k5_specdec_enabled() const noexcept;

    // Load global weights (SplitZip-12b head & embed + final norm + Engram hash tables) from host.
    bool load_global_weights(const HostGlobalWeightsView& view, std::string& error_out);

    // Upload tokenizer-derived Engram NgramHash tables onto GPU for Option A checkpoints.
    bool set_engram_hash_tables(
        const uint32_t* engram_token_map,
        uint32_t vocab_size,
        const uint64_t* engram_mults,
        const uint32_t* engram_mods,
        const uint32_t* engram_offs,
        uint32_t engram_num_tables,
        std::string& error_out);

    // Load an in-memory host Engram FP8+UE8M0 table for fast disk-stream/RAM parity tests (table_idx 0 or 1).
    bool load_host_engram_table(
        uint32_t table_idx,
        const uint8_t* weight_fp8,
        const uint8_t* scales_u8,
        uint64_t num_rows,
        bool promote_to_ram_ecf4,
        std::string& error_out);

    // Load 1 layer's weights from host into native Metal 4.1 C4/B2 MoE + 2D MXFP8 + BF16 buffers.
    bool load_layer_weights(const HostLayerWeightsView& view, std::string& error_out);

    // Commit loaded layer/global weight buffers into P1 ResidencyArena (Sets 0..11 MoE, Set 12 Dense).
    bool finalize_loaded_weights(std::string& error_out);

    // Real Option A Unpacked 40-Layer Production Weight Loader:
    // Streams unpacked `.safetensors` shards via 8T F_NOCACHE + mmap(MAP_ANON)+NoCopy directly into
    // P1's <= 25-set ResidencyArena (Hybrid 36L B2 14S2 + 4L C4 default; strict_dec1_exact_40l_c4 opt-in).
    CheckpointLoadResult load_checkpoint_option_a(
        const std::string& model_dir,
        bool promote_engram_to_ram = true,
        uint32_t max_layers = kNumLayers,
        bool strict_dec1_exact_40l_c4 = false,
        bool opt_in_moe_p11_7b = false,
        bool opt_in_moe_p12_11b_mid = false,
        bool opt_in_moe_p11_h2_lut = false);

    // UP6-TB1 (Track B Opt-In, STRICTLY OFF by default behind --opt-in-dense-mxfp6-e2m3).
    // Must be called before load_layer_weights() / load_checkpoint_option_a().
    bool configure_dense_mxfp6_e2m3(
        bool enabled,
        uint32_t mode = 0u,
        bool reuse_s_orig = false,
        std::string* err_out = nullptr);

    // Option 3B (O3B-P3): Native Metal 4.1 q4 1214-Native DSpark MTP co-resident in Set 12 (0 extra sets!)
    DsparkLoadResult load_dspark_mtp_from_safetensors(
        const std::string& model_dir,
        uint32_t draft_head_mode = kDraftHeadQ4G32FullVocab,
        bool co_resident_set12 = true);
    // NP-6: Configure 4-option Set 12 head mode (0=SZ12-only, 1=C g128, 2=B g64, 3=D Dual g32+g128, 4=A g32 M<=64)
    // and margin certificate tau (default 2.0f) without code changes!
    bool set_set12_head_option(uint32_t option, float tau = 2.0f);
    uint32_t set12_head_option() const noexcept;
    uint32_t t0_shortlist_group_size() const noexcept;
    float t0_shortlist_tau() const noexcept;
    bool dspark_has_native_mtp() const noexcept;
    bool dspark_append_context(
        const std::vector<uint16_t>& slots,
        const uint16_t* hidden_bf16,
        uint32_t total_rows,
        uint32_t hidden_cols,
        const std::vector<uint32_t>& row_lens,
        std::string& error_out);
    void dspark_reset_slot(uint32_t slot_id, uint64_t philox_seed = 0x9E3779B97F4A7C15ULL);
    // Campaign UP-5 Pillar UP5-P1: Native Metal 4.1 q4 DFlash2 / DFly2 engine hooks
    bool init_up5_dfly2(const std::string& shader_path, std::string& error_out);
    bool up5_dfly2_ready() const noexcept;
    bool up5_dfly2_ensure_scratch(uint32_t need_tokens, std::string& error_out);
    bool up5_dfly2_pool_bf_dirty() const noexcept;
    void up5_dfly2_set_pool_bf_dirty(bool dirty) noexcept;
    void up5_dfly2_set_snapshot_dst_row_offset(uint32_t off) noexcept;
    void up5_dfly2_set_default_cap_taps(uint32_t taps) noexcept;
    // UP6-P8: Per-slot DSpark reset for fork_slot_cow (preserves active sibling drafts!)
    void dspark_reset_single_slot_for_fork(uint32_t slot_id, uint64_t philox_seed = 0x9E3779B97F4A7C15ULL);
    // UP6-P8: Single-owner BlockAwarePrefixCache atomic reclaimable pin counter & release
    void set_reclaimable_gpu_pin_pages(uint32_t n) noexcept;
    uint32_t release_sealed_kv_pages(const std::vector<int32_t>& phys_pages);
    SpeculativeStepResult step_speculative_verify_and_draft(const SpeculativeStepRequest& req);

    // UP4-P10: [3]-ringed (M_total_cap, 4040) verify grammar bitmask (23.671875 MiB, 256B-aligned slots)
    // and Tier-1 GPU-native DFA bitmask table (<= 256 states = 3.9453125 MiB).
    bool upload_verify_grammar_bitmask(
        uint64_t cb_ring_idx,
        const uint32_t* words_u32,
        uint32_t num_rows,
        uint32_t words_per_row,
        std::string& error_out);
    uint64_t verify_grammar_bitmask_slot_gpu_addr(uint64_t cb_ring_idx) const noexcept;
    uint64_t verify_grammar_bitmask_slot_stride_bytes() const noexcept;
    uint64_t verify_grammar_bitmask_ring_bytes() const noexcept;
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

    // Option 3B (O3B-P1/P2): Unified ragged/tree verify entrypoint + transactional VerifyStageBuffer commit
    ForwardStepResult step_verify_tree_batch(const ForwardStepRequest& req);
    bool commit_verify_accepted(
        const std::vector<std::vector<uint16_t>>& accepted_nodes,
        const std::vector<uint32_t>& accepted_counts,
        std::string& error_out);

    // Option 3B (O3B-P6): Design B Lazy POT KV Slab Growth, ReservationFCFS, Preemption, Heartbeat, Accounting, Quarantine
    // NP-10: Live runtime max_slots resize (32 <-> 256), 256-tok COW dedup, safe SZ7 detach,
    //        2c MoE portfolio selector, Huff8 embed loader, and Canon-Mag-tANS12_2s / FP6_nz loaders!
    void set_moe_scale_portfolio(uint32_t portfolio);
    void set_engram_codec(uint32_t codec_kind, bool allow_lossy_fp6_gate = false);
    uint32_t runtime_max_slots() const;
    bool resize_max_slots(uint32_t target_slots, std::string& error_out);
    bool dedup_shared_prefix_pages_256(uint32_t& deduped_pages_out, std::string& error_out);
    bool safe_detach_sz7_shadow(std::string& error_out);
    bool load_huff8_embed_tokens(
        const uint16_t* embed_bf16,
        uint32_t vocab_size,
        std::string& error_out,
        uint32_t wide_hdr_threshold = 255u);
    bool load_host_engram_tans12_2s(
        uint32_t table_idx,
        const uint8_t* weight_fp8,
        const uint8_t* scales_u8,
        uint32_t num_rows,
        bool parallel_2t,
        std::string& error_out);
    bool load_host_engram_fp6_nz(
        uint32_t table_idx,
        const uint8_t* weight_fp8,
        const uint8_t* scales_u8,
        uint32_t num_rows,
        bool mse_0625,
        std::string& error_out);

    GrowKvSlabResult grow_kv_slab_if_needed();
    bool reservation_fcfs_enqueue(uint64_t req_id, uint32_t prompt_pages, uint32_t decode_lease_pages = kDecodeLease2048Pages);
    bool reservation_fcfs_try_admit(uint64_t& admitted_req_id_out, bool allow_easy_backfill = true);
    bool reservation_fcfs_consume(uint64_t req_id, uint32_t pages_allocated);
    bool reservation_fcfs_release(uint64_t req_id);
    bool reservation_fcfs_reserve_decode_lease(uint64_t req_id, uint32_t lease_pages = kDecodeLease2048Pages);
    ReservationStatsResult reservation_fcfs_stats() const;
    bool preempt_slot_to_host(uint16_t slot_id, uint64_t& snapshot_id_out, uint32_t& pages_freed_out, std::string& error_out);
    bool restore_preempted_slot(uint16_t dst_slot, uint64_t snapshot_id, std::string& error_out);
    HeartbeatStatsResult heartbeat_stats() const;
    ResidencySummaryResult residency_summary() const;
    bool is_quarantined() const noexcept;
    static size_t quarantined_engine_count() noexcept;
    void test_force_quarantine_next_close(bool enable) noexcept;

    // StatePool slot lifecycle & BlockAwarePrefixCache Export / Import / COW Fork (DEV-02)
    int32_t allocate_slot();
    bool    free_slot(uint16_t slot_id);
    bool    reset_slot(uint16_t slot_id);
    int32_t get_slot_pos(uint16_t slot_id) const;
    void    set_slot_pos(uint16_t slot_id, int32_t pos);

    SlotStateExportResult export_slot_state(
        uint16_t slot_id,
        const int64_t* row_start_by_src = nullptr,
        const int64_t* row_end_by_src = nullptr);
    bool import_slot_state(
        uint16_t slot_id,
        const SlotStateImportView& view,
        std::string& error_out);
    SlotCowForkResult fork_slot_cow(
        uint16_t src_slot,
        uint16_t dst_slot,
        uint32_t seq_len);

    // DEV-01: Gather BF16 token embeddings [M, 5120] via P7 SplitZip-12b on q4 for VLM vision merging
    IntegratedEmbedResult embed_gather(const std::vector<int32_t>& input_ids);

    // DEV-03: Non-blocking q4 idle keep-warm (prevents macOS 27.2.1 5.8s idle-return unwire stall).
    // Returns true immediately if forward_mu is held by active inference, or after a lightweight
    // no-op MTL4CommandBuffer commit+signal on q4 completes.
    bool keep_warm_q4();

    // Option A MTP / D-Spark: Reuse already-loaded SplitZip-12b lm_head on q4 to project
    // BF16 hidden states [num_rows, kDim] -> [num_rows, vocab_size] FP32 logits (ZERO duplicate head weight!).
    bool project_lm_head(
        const uint16_t* hidden_bf16,
        uint32_t num_rows,
        std::vector<float>& logits_out,
        std::string& error_out);

    // Exact lossless multi-token linear verify rollback for slot_id after a forward_step with
    // save_verify_state=true. O(1) no-op when accepted == num_drafts; otherwise restores rejected
    // win_ring slots, releases trailing KV pages, restores exact odd-token partial_kv/gate,
    // and advances engram_hist by accepted_tokens[0..accepted].
    bool rollback_slot_verify(
        uint16_t slot_id,
        uint32_t accepted,
        uint32_t num_drafts,
        const std::vector<int32_t>& accepted_tokens,
        std::string& error_out,
        const std::vector<uint8_t>* image_mask = nullptr);

    // UP2-P7: Explicit runtime toggle for fused SZ12 BM=64,BN=64 top-K (16,384 B union + SLC-hot device local_topk)
    // vs DRAM lm_head path (defaults to false pending Wave 0 silicon A/B).
    void set_sz12_fused_topk_enabled(bool enabled, uint32_t top_k = 20u) noexcept;
    bool sz12_fused_topk_enabled() const noexcept;

    // Execute ALL loaded layers (0..num_layers-1, up to all 40 layers!) inside ONE SINGLE
    // MTL4CommandBuffer + ONE SINGLE MTL4ComputeCommandEncoder on P1's shared q4!
    ForwardStepResult forward_step(const ForwardStepRequest& req);

    // NP-7 (RT1-D5-17): Abort/cleanup a paused FlowPrefill layered prefill on slot_id,
    // releasing any KV pages past chunk_start and clearing in_flight_layer_cursor/slot_is_layered_dirty.
    bool abort_layered_prefill(uint16_t slot_id, uint32_t rollback_to_pos, std::string& error_out);
    bool any_paused_layered_prefill() const noexcept;
    bool is_slot_layered_dirty(uint16_t slot_id) const noexcept;
    uint8_t slot_in_flight_layer_cursor(uint16_t slot_id) const noexcept;

    // NP-7: Async 2-deep SSD Engram prefetch submission (`engram_ssd_offload=True`).
    // Computes exact NgramHash row IDs on CPU and launches non-blocking F_NOCACHE pread for slot_idx in {0, 1}.
    bool submit_async_disk_engram_prefetch(
        uint32_t async_slot_idx,
        uint16_t kv_slot_id,
        const std::vector<int32_t>& input_ids,
        const std::vector<uint8_t>& image_mask,
        const int64_t* engram_hist_override,
        std::string& error_out);
    void cancel_async_disk_engram_prefetches();

    // Executes ALL 8 Pillars inside ONE single MTL4CommandBuffer + ONE single
    // MTL4ComputeCommandEncoder on P1's shared q4 with locked v3 numerical parity gates!
    IntegratedSingleCbParityResult verify_all_8_pillars_single_cb();

    // Verifies P7 HybridEngramController callbacks wired directly to P1 ResidencyArena
    // (disk-stream default -> bottleneck-gated RAM promotion -> KV > 42 GiB Un-map-Before-Grow).
    HybridCallbackWiringResult verify_hybrid_engram_callback_wiring(
        uint64_t synthetic_slab_bytes = 65536ULL);

    // Native C++ pread + F_NOCACHE disk-streamed Engram reader (table_idx 0=L1, 1=L14).
    bool open_disk_engram_table(
        uint32_t table_idx,
        const std::string& safetensors_path,
        const std::string& weight_key,
        const std::string& scale_key,
        std::string& error_out);

    bool gather_disk_engram_rows_bf16(
        uint32_t table_idx,
        const uint32_t* row_ids,
        uint32_t n_rows,
        uint16_t* out_bf16,
        double& elapsed_ms_out,
        std::string& error_out) const;

    // Evaluate bottleneck-gated RAM promotion / KV overflow pressure via wired HybridEngramController.
    // Default `allow_promote=false` (O3B-P0 C++/Py invariant): never triggers synchronous mid-request
    // +158 GiB RAM promotion unless explicitly requested via `allow_promote=true`.
    // Strictly propagates callback errors (returns false with error_out if a transition fails!).
    bool evaluate_engram_policy(
        double disk_engram_ms,
        double bottleneck_threshold_ms,
        double active_kv_gib,
        uint32_t& resulting_mode_out,
        bool& transitioned_out,
        std::string& error_out,
        bool allow_promote = false);

    // Explicitly synchronize Engram controller & ResidencyArena into Hybrid-SSD opt-out mode
    // (used when caller selects `engram_posture="disk_stream"` / `engram_ssd_offload=True`).
    void set_engram_mode_hybrid_ssd();

    // UP1-D2-SYNC: Opt-in NP-3 MODE1 flag propagation & 4-slot ANE bridge init
    // (default OFF until W0-6 silicon gates pass). Registers ring IOSurface
    // MTLBuffers inside existing Set 24 (+0 residency sets).
    void set_np3_mode1_active(bool active);
    bool init_ane_bridge(
        const ane::AneRingConfig& cfg,
        bool np3_mode1_active,
        std::string& error_out);
    bool drain_ane_bridge(uint64_t timeout_ms, std::string& error_out);
    bool ane_bridge_is_initialized() const noexcept;
    bool ane_bridge_is_quarantined() const noexcept;
    bool ane_bridge_fallback_to_cpu_wait() const noexcept;
    uint64_t ane_bridge_ring_bytes() const noexcept;

    // UP3-P10b/d: Opt-in W0-UP3-H4 static ANE bank gate & coarse 5-CB Arm B controls
    // (strictly OFF by default until live silicon W0-UP3-H4 clears).
    void set_ane_bank_w0_h4_gate(const up3_p10::AneW0H4GateState& state) noexcept;
    up3_p10::AneW0H4GateState ane_bank_w0_h4_gate() const noexcept;
    void set_enable_coarse_armb(bool enable) noexcept;
    bool enable_coarse_armb() const noexcept;
    bool validate_ane_primary_bank_budget(std::string& error_out) const;

    // Track B (TB-3) strictly opt-in configuration (defaults to OFF: codec=0, pq=16, moe_q3=false).
    // Must be called before loading checkpoint weights; Track A path is 100% untouched when OFF.
    void set_tb3_opt_in_config(uint32_t engram_codec_mode, uint32_t pq_code_bytes, bool moe_q3_g64);
    uint32_t tb3_engram_codec_mode() const noexcept;
    uint32_t tb3_pq_code_bytes() const noexcept;
    bool tb3_moe_q3_g64_enabled() const noexcept;

    // Read-only diagnostic inspection of forward scratch buffers after forward_step().
    bool read_scratch_bytes(
        const std::string& name,
        uint64_t byte_offset,
        uint64_t byte_len,
        std::vector<uint8_t>& out,
        std::string& error_out) const;

    // NP-1 Tier-1 Serialized 2-Deep speculative submit / reap / 1-step-late discard & delta rollback:
    //   - Serializes CB[t+1] behind CB[t] via `barrierAfterStages:(MTLStageDispatch|MTLStageBlit)
    //     beforeQueueStages:(MTLStageDispatch|MTLStageBlit) visibilityOptions:MTL4VisibilityOptionDevice`
    //   - Uses 3-slot rings `[3]` for all host-written staging, readbacks, ms_meta, engram, mhc_partial,
    //     verify_seq_offsets, and per-CB-slot SPSC `freed_pages_ring[3] x 8192`
    //   - Drains strictly after `alloc_ev.signaledValue >= slot_signal_val[s]`
    //   - Supports 1-step-late per-slot discard + GPU delta rollback + 1-cycle admission defer!
    Speculative2DeepHandle submit_speculative_2deep_serial(const SpeculativeStepRequest& req);
    SpeculativeStepResult  reap_speculative_2deep_serial(const Speculative2DeepHandle& handle, uint64_t timeout_ms = 30000ULL);
    bool rollback_2deep_discarded_slots(
        uint32_t cb_slot,
        uint32_t restore_slot_mask,
        std::string& error_out);
    bool drain_2deep_ring(uint64_t timeout_ms, std::string& error_out);
    uint32_t in_flight_cb_count() const;

    // Split rootless AppleT6050dCLPC (nJ) + async targeted IOReport residency telemetry (NP-1)
    std::string sample_clpc_energy_json(uint32_t window_ms = 50u);
    bool start_residency_telemetry(uint32_t interval_ms = 1000u, std::string* err_out = nullptr);
    void stop_residency_telemetry();
    std::string latest_residency_telemetry_json() const;
    // Read-only diagnostic snapshot of current scratch arena row/byte capacities (NP-3 HWM shrink verification).
    struct ScratchCapacities {
        uint32_t cap_tokens = 0u;
        uint32_t cap_p6_pool_total = 0u;
        uint32_t verify_pool_bf_rows = 0u;
        uint32_t verify_union_idx_rows = 0u;
        uint64_t p6_unpack_pool_bytes = 0ULL;
        uint64_t verify_pool_bf_bytes = 0ULL;
    };
    ScratchCapacities get_scratch_capacities() const;

    // 100% per-stage B=1 GPU profiler across all loaded layers (isolated 40L CBs + barrier calibration).

    // 100% per-stage B=1 GPU profiler across all loaded layers (MTL4CommitFeedback GPU timestamps).
    bool profile_b1_stages(
        uint16_t slot_id,
        uint32_t warmup_iters,
        uint32_t bench_iters,
        std::vector<std::pair<std::string, double>>& out_ms,
        std::string& error_out);

    // UP2-P5 runtime selectors for cold-SLC Wave 0 A/B (defaults match binding v3 contract):
    //   mhc_b1_mode:     0=kPadded20Tg (default CL 9 partial[288]), 1=kSingleTg1024 (A0)
    //   mhc_m2_256_mode: 0=kNp5Bd256Rm32 (default), 1=kA2a80TgBd64, 2=kA2b160TgBd32, 3=kD4P3SplitOverlap
    void set_mhc_b1_mode(uint32_t mode);
    uint32_t mhc_b1_mode() const;
    void set_mhc_m2_256_mode(uint32_t mode);
    uint32_t mhc_m2_256_mode() const;
    void set_ced_exact_invariance(bool enabled);
    bool ced_exact_invariance() const;
    void set_enable_fused_b2_attn_mid(bool enabled);
    bool enable_fused_b2_attn_mid() const;
    void set_enable_a3_boundary_fusion(bool enabled);
    bool enable_a3_boundary_fusion() const;
    void set_enable_w5_bf16_splitk(bool enabled);
    bool enable_w5_bf16_splitk() const;

    // Isolated Native Metal 4.1 wo_b LoRA (T105_stage2_think_r1_s1: r <= 128, L15..L21)
    WoBLoraLoadResult load_wo_b_lora_adapter(const std::string& adapter_dir);
    void clear_wo_b_lora_adapter();
    WoBLoraInfoResult wo_b_lora_info() const;

    // UP5-P6: Opt-in MTL4CounterHeap lifecycle (attaches resolve_buf_ to Set 24;
    // fails closed to @autoreleasepool CPU resolveCounterRange: if attachment fails).
    bool init_up5_counter_heap(
        bool prefer_gpu_resolve,
        bool precise_granularity,
        std::string& error_out);

    // UP5-P6: Opt-in lock-free SPSC telemetry lifecycle (Mode 0 Off = 0 B default).
    bool start_up5_telemetry(
        uint32_t mode,
        const std::string& output_dir,
        const std::string& tenant_whitelist_csv,
        uint32_t flush_interval_ms,
        uint64_t max_shard_bytes,
        uint64_t max_dir_bytes,
        uint64_t min_free_bytes,
        std::string& error_out);
    void stop_up5_telemetry();
    Up5TelemetryStatsResult up5_telemetry_stats() const;
    void set_up5_replay_context(
        uint64_t target_quant_id,
        uint16_t token_map_ver,
        const std::string& tenant_id,
        bool has_vl_bias_active,
        bool pii_clean_verified,
        uint8_t engram_mode,
        const std::vector<uint8_t>& drafter_sha256);

    // UP7-P5: Live QuarantineRing fence, ShadowSlotFsm, HybridGpuStopTable, Pure-POSIX Persist Pool & K_sched=1 controls.
    void set_ksched1_enabled(bool enabled);
    bool ksched1_enabled() const noexcept;
    void set_ksched1_t_gt0_enabled(bool enabled);
    bool ksched1_t_gt0_enabled() const noexcept;
    void set_avail_clean_gib(double avail_clean_gib);
    void set_cb_fence_state(uint64_t submitted_cb_seq, uint64_t alloc_ev_seq);
    uint32_t record_cb_fence_complete(uint64_t alloc_ev_seq);
    void note_freed_ring_signal(uint32_t cb_slot, uint64_t cb_seq);
    bool attach_case_c_reader(uint16_t slot_id, uint64_t alloc_ev_seq, uint64_t cur_step);
    bool detach_case_c_reader(uint16_t slot_id);
    bool release_frozen_slot(uint16_t slot_id, uint64_t cur_cb_seq);
    int32_t begin_pre_staging(const std::vector<uint32_t>& target_pages);
    bool mark_ready_to_admit(uint16_t slot_id);
    bool promote_ready_to_active(uint16_t slot_id);
    bool abort_pre_staging(uint16_t slot_id);
    bool writers_must_yield() const noexcept;
    void add_stop_table_global_eos(uint32_t token_id);
    bool set_stop_table_slot_stops(
        uint32_t slot_id,
        const std::vector<uint32_t>& stop_tokens,
        int32_t remaining_max_tokens);
    bool submit_persist_snapshot(uint16_t slot_id, uint64_t cb_seq, bool release_after = false);
    uint64_t persist_pool_completed_tasks() const noexcept;

    // UP4-P7: Format "6" range-separated Direct-DMA F_NOCACHE=1 + F_RDAHEAD=0 4T multifd I/O,
    // persistent lazily-allocated 0.250 GiB Slot 28 (kUp4SsdRingSetId) Direct-DMA staging ring,
    // custom Metal compute scatter kernel `v41_ssd_ring_scatter_pages`, & canonical framed CC_SHA256.
    static bool ssd_format6_read_nocache_4t(
        const std::string& path,
        uint64_t kv_off, uint64_t kv_len, void* kv_dst,
        uint64_t idx_off, uint64_t idx_len, void* idx_dst,
        bool include_win_meta,
        uint64_t win_off, uint64_t win_len, void* win_dst,
        uint32_t num_threads,
        std::string& error_out);

    static bool ssd_format6_write_nocache_4t(
        const std::string& path,
        const void* header_src, uint64_t header_len,
        const void* kv_src, uint64_t kv_len,
        const void* idx_src, uint64_t idx_len,
        const void* win_src, uint64_t win_len,
        uint32_t num_threads,
        std::string& error_out);

    bool ensure_ssd_ring_buffer(std::string& error_out);
    uint64_t ssd_ring_buffer_bytes() const noexcept;

    bool ssd_ring_read_nocache_4t(
        const std::string& path,
        uint64_t kv_off, uint64_t kv_len, uint64_t ring_kv_off,
        uint64_t idx_off, uint64_t idx_len, uint64_t ring_idx_off,
        bool include_win_meta,
        uint64_t win_off, uint64_t win_len, uint64_t ring_win_off,
        uint32_t num_threads,
        std::string& error_out);

    bool dispatch_ssd_ring_scatter(
        const void* ring_bytes_src,
        uint64_t ring_bytes_len,
        const std::vector<V41SsdScatterRecord>& records,
        std::string& error_out);

    static bool compute_block_hash_v6_cc_sha256(
        const std::string& model_name,
        const std::string& cache_salt,
        bool has_parent,
        const uint8_t* parent_hash,
        size_t parent_hash_len,
        uint32_t block_size,
        bool is_tail,
        const int32_t* token_ids,
        size_t n_tokens,
        const uint8_t* encoded_extra_ranges,
        size_t encoded_extra_len,
        uint8_t out_digest[32],
        std::string& error_out,
        const std::string& tokenizer_fp = "",
        const std::string& numerics_rev = "",
        const std::string& payload_layout = "",
        const std::string& quant_cfg = "",
        const std::string& ced_mode = "");

    void close();

    // ========================================================================
    // UP4-P1: Zero-Copy Bank-Swap Sub-Layer Preemption, B3A-DynamicSK,
    // Option B W13|W2 Policy, & Epoch-Safe Lane/Commit State
    // ========================================================================
    enum class EncodeLane : uint32_t {
        kDecode  = 0u,
        kPrefill = 1u,
        kAux     = 2u,
    };

    enum class B2MoeSplitPolicy : uint32_t {
        // Locked Option B: true W13|W2 (341.200 MiB @ 4K, 681.907 MiB @ 8K, 0 bit diffs).
        // Option C FP32 partial sub_out is PERMANENTLY BANNED (2,468 canceling-outlier diffs!).
        kOptionB_W13_W2 = 0u,
    };

    static constexpr uint32_t kNumEncodeLanes          = 3u;
    static constexpr uint64_t kArgRingLaneBytes        = 4ULL << 20;   // 4 MiB per lane
    static constexpr uint64_t kArgRingTotalBytes       = kNumEncodeLanes * kArgRingLaneBytes; // 12 MiB total
    static constexpr uint32_t kMaxInflightPrefillCbs   = 1u;           // Strict D_pf = 1 (host-arbitrated)
    static constexpr uint64_t kAsymmetricShortBankBytes = 586ULL << 20;
    static constexpr uint64_t kOptionBW13W2Bytes4K     = 357774131ULL;
    static constexpr uint64_t kOptionBW13W2Bytes8K     = 715031708ULL;
    static constexpr double   kRev6HeadroomFloorGiB    = 14.0;

    static constexpr uint32_t compute_prefill_bank_s_tile_cap(
        uint32_t active_kv_slabs,
        uint32_t max_ctx_tokens,
        bool apc_two_slots = false) noexcept
    {
        if (active_kv_slabs >= 5u && max_ctx_tokens > 262144u) {
            return apc_two_slots ? 128u : 256u;
        }
        if (active_kv_slabs >= 5u && apc_two_slots) {
            return 512u;
        }
        return 2048u;
    }

    static constexpr uint32_t compute_up4_p1_b3a_sk(uint32_t s_tile) noexcept {
        const uint32_t qb = (s_tile > 0u) ? ((s_tile + 63u) >> 6) : 1u;
        const uint32_t raw = (160u + qb - 1u) / qb;
        return (raw < 15u) ? 15u : ((raw > 160u) ? 160u : raw);
    }

    static constexpr B2MoeSplitPolicy active_b2_moe_split_policy() noexcept {
        return B2MoeSplitPolicy::kOptionB_W13_W2;
    }

    struct CommitTicket {
        uint32_t lane          = 0u;
        uint32_t cb_kind       = kCbKindDecode;
        uint64_t scratch_gen   = 0ULL;
        uint64_t slab_gen      = 0ULL;
        uint64_t residency_gen = 0ULL;
        uint64_t slot_epoch    = 0ULL;
        uint32_t slot_id       = 0u;
        bool     valid         = false;
    };

    struct PrefillResumeState {
        bool     active             = false;
        uint32_t next_layer         = 0u;
        uint32_t next_sublayer      = 0u;  // 0=pre_attn, 1=p5_wave, 2=post_attn, 3=post_moe
        uint32_t p5_wave_idx        = 0u;
        uint32_t p5_chunk_beg       = 0u;
        uint32_t p5_chunk_end       = 0u;
        uint8_t  h4_parity          = 0u;  // 0 -> h4_a
        uint8_t  has_deferred_post  = 1u;  // hc_post_only kept deferred (-12.24 GiB / 40L chunk!)
        uint8_t  has_img            = 0u;
        uint8_t  _pad               = 0u;
        uint32_t num_rows           = 0u;
        uint32_t kv_slab_count      = 0u;
        uint32_t p5_s_tile_cap      = 2048u;
        uint32_t p5_s_k             = 15u;
        uint64_t scratch_gen        = 0ULL;
        uint64_t slab_gen           = 0ULL;
        uint64_t residency_gen      = 0ULL;
        std::array<uint64_t, kMaxBatch> slot_epochs{};
        std::vector<uint8_t> image_mask_saved;
        std::array<std::vector<uint32_t>, kNumEngramLayers> engram_row_ids_saved;
        std::vector<uint16_t> dspark_capture_saved;
        UnifiedStepMeta ms_meta_saved{};
        std::vector<uint16_t> p5_tau_saved;
        std::vector<uint16_t> p5_tau_blk_saved;
        std::array<int32_t, 4> fallback_cursor_raw{};
    };

    void begin_quiesce_commits() noexcept;
    void end_quiesce_commits() noexcept;
    void bump_slab_gen() noexcept;
    void bump_residency_gen() noexcept;
    void bump_slot_epoch(uint32_t slot_id) noexcept;
    uint64_t slot_busy_ev(uint32_t slot_id) const noexcept;
    uint32_t inflight_prefill_cbs() const noexcept;
    const PrefillResumeState& prefill_resume_state() const noexcept;

private:
    void dspark_reset_single_slot_for_fork_locked(uint32_t slot_id, uint64_t philox_seed);
    friend struct IntegratedForwardExecHelpers;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool was_quarantined_ = false;
    bool force_quarantine_on_close_ = false;
};

} // namespace v41
