// SPDX-License-Identifier: MIT
// Pillar NP-7 (RT1-D5-15 & v25 W0-S2-SPLITE):
// Production 12T SME2p1 Expert-Level `split-E` MoE Engine (E_cpu = 6..8)
// with Exact B2 14S2 2-Level Sparse Escape Decoding + Low-Me / Heavy Selection + 12T/24P Pool.
//
// COMPILE INVARIANT (Apple Clang 21 / macOS 27.2):
//   NO `-march=armv9.2-a`! Inline `.arch_extension sme; .arch_extension sme2;` only,
//   emitting ZERO `addvl`/`cntd`/`cntw` instructions outside streaming mode.

#pragma once

#include "../include/v41_metal41_abi.h"
#include "moe_c4_b2_pack.h"

#include <cstdint>
#include <string>
#include <vector>

namespace omlx::v41::moe {

enum class SplitESelectionPolicy : uint32_t {
    kHeaviest       = 0u, // Top-E_cpu heaviest experts (cuts CPU DRAM 3.3x; W0-C +4.25% / -7.6% energy @ M=8192)
    kLowestNonEmpty = 1u, // Lowest non-empty experts (for v25 low-Me A/B evaluation)
    kBalancedMe     = 2u, // Closest to target_me (64..192) for peak SME2p1 BFMOPA efficiency
};

enum class SplitECoreAffinity : uint32_t {
    kSuper12T = 0u, // 12T QOS_CLASS_USER_INTERACTIVE (12 Super cores / 2 SME2p1 clusters)
    kPerf24P  = 1u, // Up to 24T QOS_CLASS_UTILITY / QOS_CLASS_BACKGROUND (24P Perf cores A/B)
    kAll36T   = 2u, // All 36T QOS_CLASS_USER_INITIATED
};

struct MoeSplitEConfig {
    bool                 enabled          = false;
    uint32_t             e_cpu            = 0u;   // 0 => auto resolve_default_e_cpu(M) in [6..8]
    uint32_t             num_threads      = 12u;  // Default 12T Super cores (configurable 1..36)
    uint32_t             min_m            = 4096u;
    uint32_t             min_me           = 1u;
    uint32_t             max_me           = 1024u;
    uint32_t             target_me        = 128u;
    SplitESelectionPolicy selection_policy = SplitESelectionPolicy::kHeaviest;
    SplitECoreAffinity    core_affinity    = SplitECoreAffinity::kSuper12T;
};

// Live-silicon-tuned default E_cpu per PREFERENCES_LOCKED_v25 (W0-S2-SPLITE):
//   M >= 8192 -> 8 experts (+4.25% full / +5.26% raw / -7.6% energy proven on M5 Ultra)
//   M >= 4096 -> 6 experts (live-tuned E_cpu = 6..8 range)
//   M <  4096 -> 0 (disabled)
inline constexpr uint32_t resolve_default_e_cpu(uint32_t M) noexcept {
    if (M >= 8192u) return 8u;
    if (M >= 4096u) return 6u;
    return 0u;
}

struct SplitEPartitionPlan {
    std::vector<uint32_t> cpu_experts; // Selected expert IDs (size <= e_cpu)
    uint32_t              cpu_tokens = 0u;
    uint32_t              max_me_cpu = 0u;
    double                avg_me_cpu = 0.0;
};

struct SplitEExecStats {
    uint32_t experts_run  = 0u;
    uint32_t tokens_run   = 0u;
    uint32_t max_me       = 0u;
    double   compute_ms   = 0.0;
    double   combine_ms   = 0.0;
};

struct SplitECpuSelfTestResult {
    bool     ok                     = false;
    uint32_t neon_unpack_mismatches = 0u;
    uint32_t b2_escape_mismatches   = 0u;
    uint32_t combine_mismatches     = 0u;
    uint32_t nan_or_inf_count       = 0u;
    double   e2e_max_abs_err        = 0.0;
    double   e2e_max_rel_err        = 0.0;
    bool     selection_policy_ok    = false;
    std::string error;
};

// Pure deterministic expert partitioner + GPU topk_ids masker.
// Writes 0xFFFFFFFFu into gpu_topk_ids_inout for every slot assigned to a CPU expert
// so GPU p3_moe_count_and_bucket_build / scatter / combine skips those slots cleanly!
SplitEPartitionPlan select_and_mask_splite_experts(
    const uint32_t* topk_ids_in,
    uint32_t*       gpu_topk_ids_out,
    uint32_t        M,
    uint32_t        topk,
    uint32_t        num_experts,
    const MoeSplitEConfig& cfg);

// Persistent lazy-spawned ARM64 NEON + SME2p1 expert-level split-E executor.
// Thread-safe for serialized layer calls; zero background threads spawned until first active use.
class MoeSplitEEngine {
public:
    MoeSplitEEngine();
    ~MoeSplitEEngine();

    MoeSplitEEngine(const MoeSplitEEngine&) = delete;
    MoeSplitEEngine& operator=(const MoeSplitEEngine&) = delete;

    // Prepare CPU expert jobs from routing outputs (before launching GPU & CPU concurrently).
    // Masks selected CPU experts to 0xFFFFFFFFu in gpu_topk_ids_out.
    SplitEPartitionPlan prepare_layer_partition(
        const uint32_t* topk_ids_in,
        const float*    topk_weights_in,
        uint32_t*       gpu_topk_ids_out,
        uint32_t        M,
        uint32_t        topk,
        uint32_t        num_experts,
        const MoeSplitEConfig& cfg);

    // Execute all prepared CPU experts (W13 + exact SwiGLU(limit) + W2) on B2 14S2 (or C4) weights.
    // Reads shared-memory X_bf16 [M, 5120] and writes per-job FP32 outputs into internal scratch.
    bool execute_prepared_cpu(
        const uint16_t* x_bf16,
        const uint32_t* w13_tiles,
        const uint8_t*  w13_b2_csr,
        const uint32_t* w2_tiles,
        const uint8_t*  w2_b2_csr,
        bool            is_b2,
        uint32_t        c4_base_w13,
        uint32_t        c4_base_w2,
        float           swiglu_limit,
        const MoeSplitEConfig& cfg,
        SplitEExecStats* stats_out = nullptr,
        std::string*     err_out   = nullptr);

    // Parallel BF16 combine: adds per-expert BF16-rounded CPU outputs into GPU's out_bf16 [M, 5120]
    // strictly after GPU completes the remaining (num_experts - E_cpu) experts!
    bool combine_into_output(
        uint16_t*              out_bf16,
        const MoeSplitEConfig& cfg,
        SplitEExecStats*       stats_out = nullptr,
        std::string*           err_out   = nullptr);

    // Pure-CPU verification suite (NO GPU/Metal calls, < 200 ms):
    // verifies NEON B2 14S2 unpack + escape patching, SME2p1 BFMOPA + SwiGLU vs FP64 reference,
    // BF16 combine, and all 3 expert selection policies.
    static SplitECpuSelfTestResult run_cpu_self_test();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace omlx::v41::moe
