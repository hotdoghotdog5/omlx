// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P1: Native Metal 4.1 DFlash2 / DFly2 Dispatcher
//
// Strict Compliance:
//   - ZERO edits to frozen v41_metal41_abi.h, p5, or p8!
//   - Binds Up5Dfly2WeightPtrsV2 (768 B, alignas(128)) & Up5Dfly2StepScratch (128 B, alignas(128))
//     via MTL4ArgumentTable with R10 non-nil dummy_buf safety.
//   - Inline 160000/65536/16 YaRN RoPE builder.
//   - Direct MhcRegime construction enforcing kUp5P8FlagSkipFinalPost = 8u ONLY on the separate
//     post-L2 final_norm call (NEVER on l=2 mHC_ffn!).
//   - B_wave <= floor(verify_pool_bf / 655360) + 2x512 wave chunking when B*W > 512.
//   - pool_bf_dirty tracking for [S5] / disjoint NP-7 FlowPrefill assertion.

#pragma once

#include "../include/v41_up5_dfly2_abi.h"
#include "../mhc/mhc_gate_multiseq_dispatch.h"
#include "up5_dfly2_pack.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace omlx::v41::up5 {

// ============================================================================
// 1. PURE C++20 HELPERS (TESTABLE WITHOUT GPU)
// ============================================================================

struct Up5WaveChunk {
    uint32_t seq_offset = 0u;
    uint32_t b_wave = 0u;
    uint32_t rows = 0u;
};

struct Up5WavePlan {
    bool ok = false;
    uint32_t max_b_wave = 0u;
    std::vector<Up5WaveChunk> chunks;
    std::string error;
};

// Computes safe B_wave chunk plan satisfying:
//   - 1 <= b_wave <= floor(verify_pool_bf_bytes / 655360)
//   - b_wave * block_size_w <= 512 (2x512 chunking when B*W > 512!)
//   - Mode 2A guard: block_size_w <= 16 when legacy Aff8 HC mode is selected.
//   - FlowPrefill disjointness assertion when paused layered prefill is active.
Up5WavePlan compute_up5_wave_plan(
    uint32_t total_b,
    uint32_t block_size_w,
    uint64_t verify_pool_bf_bytes,
    Up5Dfly2Mode mode,
    bool flowprefill_ckpt_disjoint = true) noexcept;

// Builds exact 160000 / 65536 / 16 YaRN inline RoPE table (0 B dynamic RoPE allocation).
V41InlineRopeParams build_up5_inline_rope_160k_params() noexcept;

// Direct MhcRegime builder (ZERO p8 edits!):
// CRITICAL (RT2-D3-04):
//   - For l=2 mHC_ffn: is_separate_final_norm MUST be false -> skip_final_post = false,
//     flags MUST NOT include kUp5P8FlagSkipFinalPost (8u)!
//   - kUp5P8FlagSkipFinalPost (8u) is set ONLY when is_separate_final_norm == true!
struct Up5MhcCallSpec {
    ::v41::p8::MhcRegime regime{};
    uint32_t p8_flags = 0u;
};

Up5MhcCallSpec build_up5_mhc_call_spec(
    uint32_t m_rows,
    bool is_prefill,
    uint32_t layer_idx,
    bool is_ffn,
    bool is_separate_final_norm,
    bool post,
    bool need_x,
    bool do_quant) noexcept;

// Mode-specific guard validator (Mode 2A W<=16, DBLAST-SL alpha_eff>=1.30, DSpark 3-tap cap_taps>=3).
bool validate_up5_dispatch_mode(
    Up5Dfly2Mode mode,
    uint32_t block_size_w,
    float inv_temp,
    float alpha_eff,
    uint32_t cap_taps,
    std::string& error_out);

// ============================================================================
// 2. METAL 4.1 DISPATCHER (OBJC++20)
// ============================================================================

struct Up5Dfly2InitReport {
    bool ok = false;
    std::string error;
    uint32_t kernel_count = 0u;
    uint64_t max_static_tgmem_bytes = 0ULL;
};

class Up5Dfly2Dispatcher {
public:
    Up5Dfly2Dispatcher();
    ~Up5Dfly2Dispatcher();

    Up5Dfly2Dispatcher(const Up5Dfly2Dispatcher&) = delete;
    Up5Dfly2Dispatcher& operator=(const Up5Dfly2Dispatcher&) = delete;

#ifdef __OBJC__
    Up5Dfly2InitReport init(
        const std::string& shader_path,
        id<MTLDevice> device,
        id<MTL4Compiler> compiler = nil,
        id<MTLResidencySet> target_residency_set = nil);

    void reset() noexcept;
    bool is_initialized() const noexcept;
    id<MTLBuffer> dummy_buffer() const;
    id<MTLBuffer> weight_ptrs_buffer() const;
    id<MTLBuffer> inline_rope_160k_buffer() const;
    id<MTLComputePipelineState> pipeline(const std::string& name) const;

    // Bind & upload immutable Set-12 Up5Dfly2WeightPtrsV2 (768 B, alignas(128))
    // with R10 zero-null safety (dummy_buf checked non-nil).
    bool set_weight_ptrs_v2(const Up5Dfly2WeightPtrsV2& ptrs, std::string& error_out);

    // Track pool_bf_dirty across [S5] / verify_pool_bf alias lifetimes.
    bool pool_bf_dirty() const noexcept;
    void set_pool_bf_dirty(bool dirty) noexcept;

    // Encode block gate BF16 [64, 10240] + bias + tanh (0 native bfloat ops).
    bool encode_block_gate_tanh(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint64_t params_gpu_addr,
        uint32_t num_heads,
        uint32_t b_wave,
        std::string& error_out);

    // Encode W8A16 Aff8 g64 dense GEMM (NO act_quant!) or decode GEMV (M <= 8).
    bool encode_dense_aff8_g64(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint64_t params_gpu_addr,
        uint32_t M,
        uint32_t N,
        bool swiglu_pair,
        std::string& error_out);

    // Encode V2 block attention / fused acorr (D-split ONLY, NO Split-K in-split acorr fold!).
    bool encode_block_attn_v2(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint64_t params_gpu_addr,
        uint32_t num_heads,
        uint32_t d_splits,
        uint32_t b_wave,
        uint32_t n_q,
        bool is_acorr,
        bool prefer_ds32,
        std::string& error_out);

    // Encode pre-fusion unfused slot-0 anc_emb snapshot + enorm/hnorm fusion.
    bool encode_save_anc_and_fuse(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint64_t params_gpu_addr,
        uint32_t M,
        std::string& error_out);

    // Encode RMSNorm BF16.
    bool encode_rmsnorm_bf16(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint64_t params_gpu_addr,
        uint32_t M,
        std::string& error_out);

    // Encode Mode 1C post-head (c3*/DFly2.1/LiLiCorr OR fused online-LSE DBLAST K=4).
    bool encode_post_head(
        id<MTL4ComputeCommandEncoder> enc4,
        id<MTL4ArgumentTable> at,
        uint64_t params_gpu_addr,
        const Up5PostHeadParams& p,
        std::string& error_out);

    // Encode Up5Dfly2StepScratch binding helper (R10 dummy_buf fallback + align=128 check).
    bool bind_step_scratch(
        id<MTL4ArgumentTable> at,
        uint64_t step_scratch_gpu_addr,
        uint32_t buffer_index,
        std::string& error_out);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace omlx::v41::up5
