// SPDX-License-Identifier: MIT
// Pillar 1: Single-MTL4CommandBuffer Triple-Buffered StepDispatcher
// Canonical ABI: ../include/v41_metal41_abi.h
//   - 3 x 256 KiB StepDescriptor ring (768 KiB, [[buffer(0)]])
//   - Startup StaticOpArgsTable[960] (61,440 B, [[buffer(1)]])
//   - 3 x MTL4CommandBuffer / MTL4CommandAllocator / MTL4ArgumentTable
//   - Single default-concurrent MTL4ComputeCommandEncoder per step (zero CB splits)

#pragma once

#include "../include/v41_metal41_abi.h"
#include "metal41_runtime.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace v41 {

inline constexpr uint64_t kStepDiagMagic = 0x4D34315634314142ULL; // "M41V41AB"

// Exact P5 decode histogram sizing across ALL B in [1..512] (synced 1:1 with exec.mm:549-550!):
//   idx_split_hist = 1.00 MiB (1024 * 256 * 4 B, covers total_q * SK <= 1024 verify + decode)
//   idx_lo_hists   = 1.00 MiB (1024 * 256 * 4 B)
inline constexpr uint64_t kIdxSplitHistExactBytes = 1024ULL * 256ULL * sizeof(uint32_t); // 1,048,576 B (1.00 MiB)
inline constexpr uint64_t kIdxLoHistsExactBytes   = 1024ULL * 256ULL * sizeof(uint32_t); // 1,048,576 B (1.00 MiB)
inline constexpr uint64_t kIdxHistTotalExactBytes = kIdxSplitHistExactBytes + kIdxLoHistsExactBytes; // 2.00 MiB

inline constexpr uint32_t kDefaultVerifyStageSlots    = 32u;
inline constexpr uint32_t kDefaultVerifyStageRowsM    = kVerifyStageCapM; // 512u
inline constexpr uint32_t kDefaultVerifyPoolRows      = 65536u;           // NP-3 Wave 1 default: 64 MiB verify_pool_bf (65,536 rows; 96 MiB = 98,304 rows for R=12..16)
inline constexpr uint32_t kDefaultVerifyUnionIdxRows  = 131072u;          // NP-3 decoupled ZKC-A: 512 KiB unshrunk verify_union_idx even under 32 MiB pool!

// Exact 128B-aligned byte size of persistent VerifyStageBuffer shared by StepDispatcher and Set24ScratchPlan
uint64_t compute_verify_stage_buffer_bytes(
    uint32_t max_slots = kDefaultVerifyStageSlots,
    uint32_t max_rows_m = kDefaultVerifyStageRowsM) noexcept;

// Graph-colored Set 24 interval slice descriptor (256B-aligned static sub-allocation)
struct Set24BufferSlice {
    std::string name;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint64_t phase_mask = 0; // Bitmask over phases 0..32
    bool persistent = false;
    bool cpu_written = false; // Separate CPU-written staging buffers from flat GPU scratch (MTLBuffer.h:28-31)
};

struct Set24ScratchPlan {
    bool ok = false;
    bool zero_overlap_verified = false;
    uint32_t cap_m = 4096u;
    uint32_t cap_emit = 256u;
    uint32_t n_kv_pages = kMaxRefPagesUpfront;
    uint64_t raw_bytes = 0;
    uint64_t persistent_bytes = 0;
    uint64_t transient_clique_lb_bytes = 0;
    uint64_t colored_union_bytes = 0;
    uint64_t total_colored_bytes = 0;
    uint64_t cpu_staging_bytes = 0;
    uint64_t idx_hist_total_bytes = kIdxHistTotalExactBytes;
    uint64_t verify_stage_bytes = 0;
    uint64_t freed_pages_ring_bytes = 0;
    std::string best_algorithm;
    std::vector<Set24BufferSlice> slices;             // GPU-written flat scratch slab ONLY (zero cpu_written slices!)
    std::vector<Set24BufferSlice> cpu_staging_slices; // Separate CPU-written staging MTLBuffer plan (MTLBuffer.h:28-31)

    const Set24BufferSlice* find_slice(const std::string& name) const;
    const Set24BufferSlice* find_cpu_staging_slice(const std::string& name) const;
    bool verify_zero_overlap(std::string* err_out = nullptr) const;
};

// Compute formally verified 0-overlap Graph-Colored Set 24 scratch layout:
//   - M=4096 (5slab 655K, split p4_splitk, histfix 1.00 MiB): ~1.305 GiB
//   - M=8192 (5slab 655K, split p4_splitk, histfix 1.00 MiB): ~2.380 GiB
//   - M=512 post-prefill shrunk (cap_emit=256):               ~0.512 GiB
// NP-7 (RT1-D5-17 / C4 + Pre-Test Audit #1/#13): Exact FlowPrefill dedicated checkpoint byte sizes
// strictly outside h4_a/b and decode Set 24 coloring (registered inside Set 24 residency set!):
//   - Core: h4 (160 MiB) + pre (64 KiB) + post (64 KiB) + comb (256 KiB) + idx_topk (8 MiB) @ M=4096
//   - Tier 0 (CED 20L, re-gather L14):    core (168.375 MiB @ 4K; 160.375 MiB w/o idx_topk)
//   - Tier 1 (CED 20L, keep L14 Engram):  +48.00 MiB engram_rows_bf[1] (216.375 MiB)
//   - Tier 2 (Full 40L, pause <= L36):    +32.00 MiB idx_blocks (248.375 MiB)
//   - Tier 3 (Full 40L, pause L37..L39):  +7.50 MiB dspark_capture[256] (255.875 MiB) or +15.00 MiB ([512])
enum class FlowPrefillCheckpointTier : uint32_t {
    kCed20RegatherL14 = 0u,
    kCed20KeepL14     = 1u,
    kFull40LeL36      = 2u,
    kFull40L37to39    = 3u,
};

inline uint64_t compute_flowprefill_checkpoint_bytes(
    uint32_t cap_m,
    FlowPrefillCheckpointTier tier,
    uint32_t dspark_capture_rows = 256u) noexcept
{
    const uint64_t M = cap_m;
    const uint64_t h4_bytes   = M * uint64_t(kHcMult) * uint64_t(kDim) * 2ULL;     // 160.00 MiB @ 4096
    const uint64_t pre_bytes  = M * uint64_t(kHcMult) * 4ULL;                      //   0.0625 MiB @ 4096
    const uint64_t post_bytes = M * uint64_t(kHcMult) * 4ULL;                      //   0.0625 MiB @ 4096
    const uint64_t comb_bytes = M * uint64_t(kHcMult) * uint64_t(kHcMult) * 4ULL;  //   0.25 MiB @ 4096
    const uint64_t topk_bytes = M * uint64_t(kIdxTopK) * 4ULL;                     //   8.00 MiB @ 4096
    uint64_t total = h4_bytes + pre_bytes + post_bytes + comb_bytes + topk_bytes;
    if (tier >= FlowPrefillCheckpointTier::kCed20KeepL14) {
        total += M * uint64_t(kEngramTotalHeads) * uint64_t(kEngramHeadDim) * 2ULL; // +48.00 MiB @ 4096
    }
    if (tier >= FlowPrefillCheckpointTier::kFull40LeL36) {
        total += M * uint64_t(kCandTopKBlocks) * 4ULL;                              // +32.00 MiB @ 4096
    }
    if (tier >= FlowPrefillCheckpointTier::kFull40L37to39) {
        total += uint64_t(dspark_capture_rows) * 3ULL * uint64_t(kDim) * 2ULL;      // +7.50 / +15.00 MiB
    }
    return (total + 255ULL) & ~255ULL;
}

//   - M=4096 (5slab 655K, split p4_splitk, histfix 2.00 MiB): ~1.489 GiB
//   - M=8192 (5slab 655K, split p4_splitk, histfix 2.00 MiB): ~2.569 GiB
//   - M=512 post-prefill shrunk (cap_emit=256):               ~0.698 GiB
Set24ScratchPlan compute_set24_graph_colored_plan(
    uint32_t cap_m,
    uint32_t cap_emit = 256u,
    uint32_t n_kv_pages = kMaxRefPagesUpfront,
    bool split_p4_splitk = true,
    uint64_t p6_seq_pool_override_bytes = 0ULL,
    uint64_t p6_unpack_pool_override_bytes = 0ULL,
    bool force_p6_unpack_zero = false,
    uint32_t verify_stage_slots = kDefaultVerifyStageSlots,
    uint32_t verify_stage_rows_m = kDefaultVerifyStageRowsM,
    bool wqb_after_p5 = false,
    bool include_flowprefill_ckpt = false,
    FlowPrefillCheckpointTier flowprefill_tier = FlowPrefillCheckpointTier::kFull40L37to39,
    uint32_t verify_pool_rows = kDefaultVerifyPoolRows,
    bool opt_in_act_mxfp8_tierb = false,
    bool mode1_active = false);

struct PlannedDispatch {
    std::string pso_name;
    uint32_t grid_x = 1;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint32_t tg_x = 32;
    uint32_t tg_y = 1;
    uint32_t tg_z = 1;
    uint32_t op_idx = 0; // Index into StepDescriptor::ops[0..4031]
    bool barrier_after = false;
    bool wait_fence = false;
    bool update_fence = false;
    bool persistent = false; // If true, grid_x*grid_y*grid_z MUST be <= kMaxPersistentTGs (160)
};

struct StepSubmitParams {
    uint64_t step_id = 0;
    uint32_t batch_size_b = 1;
    uint32_t total_tokens_m = 1;
    bool is_prefill = false;
    bool is_verify = false;
    bool has_image_mask = false;
    bool last_token_only = false;
    uint32_t lm_head_mode = kLmHeadSplitZip12Gemv;
    uint32_t engram_mode = kEngramEcf4BitPackRam; // Canonical default: RAM ECF4 per PREFERENCES_LOCKED_v12/v13
    uint64_t input_ids_gpu_ptr = 0;
    uint64_t logits_out_gpu_ptr = 0;
    uint64_t image_mask_gpu_ptr = 0;
    uint64_t rope_pos_gpu_ptr = 0;
    std::vector<int32_t> token_ids;
    std::vector<uint16_t> active_slots;
    std::vector<uint8_t> emit_logit_step;
    std::vector<OpArgs> dynamic_ops; // <= kMaxDynamicOpsPerStep (4032)
    bool wait_for_completion = true;
    bool collect_gpu_timing = true;
};

struct StepSubmitResult {
    bool ok = false;
    std::string error;
    uint32_t slot_idx = 0;
    uint64_t signal_val = 0;
    double enqueue_ms = 0.0; // Pure CPU encode + commit latency (target < 0.20 ms)
    double gpu_ms = 0.0;     // GPU execution duration (if collected)
    uint64_t diag_magic = 0;
    uint64_t diag_step_id = 0;
    uint64_t diag_io_ptrs_xor = 0;
    uint32_t diag_slot_idx = 0;
    uint32_t diag_num_ops = 0;
    uint32_t diag_op_checksum = 0;
    uint32_t diag_static_checksum = 0;
    uint32_t diag_dispatch_count = 0;
    uint32_t diag_engram_mode = 0;
    bool refreshed_residency_after_idle = false;
};

struct EnqueueBenchResult {
    bool ok = false;
    std::string error;
    uint32_t num_dispatches = 0;
    uint32_t num_barriers = 0;
    uint32_t iters = 0;
    double enqueue_min_ms = 0.0;
    double enqueue_med_ms = 0.0;
    double enqueue_p95_ms = 0.0;
    double enqueue_mean_ms = 0.0;
};

class StepDispatcher {
public:
    explicit StepDispatcher(Metal41Runtime& runtime, uint64_t activation_scratch_bytes = (8ULL << 20));
    ~StepDispatcher();

    StepDispatcher(const StepDispatcher&) = delete;
    StepDispatcher& operator=(const StepDispatcher&) = delete;

    bool is_ready() const;
    std::string init_error() const;

    // Configure immutable per-layer StaticOpArgsTable[layer][slot] once at startup ([[buffer(1)]]).
    bool configure_static_op(
        uint32_t layer_idx,
        uint32_t op_slot,
        const StaticOpArgs& args,
        std::string& error_out);

    // Direct pointers into the shared ABI metadata tables in Residency Set 24.
    // staging MultiSeqMeta/UnifiedStepMeta is mutated/read under impl_->mu,
    // then snapshotted into triple-buffered GPU slots on submit_step().
    LayerWeightPtrs* layer_weight_ptrs();
    ModelGlobalWeightPtrs* global_weight_ptrs();
    BatchedV41StatePool* state_pool_header();
    bool set_multiseq_meta(const MultiSeqMeta& meta, std::string& error_out);
    bool copy_multiseq_meta(MultiSeqMeta& out) const;
    bool set_unified_step_meta(const UnifiedStepMeta& meta, std::string& error_out);
    bool copy_unified_step_meta(UnifiedStepMeta& out) const;

    // Persistent O3B-P1 / O3B-P3 / O3B-P6 Set 24 regions placed in persistent_step:
    //   - VerifyStageBuffer (compute_verify_stage_buffer_bytes(32, 512) = 17,875,968 B = 17.05 MiB)
    //   - 3 x (V41GpuFreedPagesRingHeader (384 B) + V41FreedPageEntry[8192] (64 KiB)) = 197,760 B
    //   - V41CycleReadout[3] (26,112 B)
    V41VerifyStageBufferDesc* verify_stage_desc();
    uint64_t verify_stage_desc_gpu_ptr() const;
    uint64_t verify_stage_total_bytes() const;
    V41GpuFreedPagesRingHeader* freed_pages_ring_header();
    V41FreedPageEntry* freed_pages_entries();
    uint64_t freed_pages_ring_gpu_ptr() const;
    V41CycleReadout* cycle_readout_ring();
    uint64_t cycle_readout_ring_gpu_ptr() const;
    Set24ScratchPlan active_set24_plan(uint32_t cap_m = kDefaultPrefillChunk,
                                       uint32_t cap_emit = 256u,
                                       bool mode1_active = false) const;

    uint64_t activation_arena_gpu_ptr() const;
    uint64_t activation_arena_bytes() const;
    uint64_t step_descriptor_ring_bytes() const;
    uint64_t static_ops_table_bytes() const;

    // Register the compiled dispatch sequence for a step.
    void clear_plan();
    bool add_dispatch(const PlannedDispatch& op, std::string& error_out);
    size_t plan_size() const;

    // Encode and commit one complete step in ONE MTL4CommandBuffer + ONE concurrent
    // MTL4ComputeCommandEncoder using triple-buffered 256 KiB StepDescriptor + StaticOpArgs.
    StepSubmitResult submit_step(const StepSubmitParams& params);

    // Wait for a previously submitted asynchronous step signal.
    bool wait_step(uint64_t signal_val, uint64_t timeout_ms = 10000ULL);

    // Benchmark pure CPU enqueue latency across realistic 40L dispatch/barrier counts.
    EnqueueBenchResult benchmark_enqueue_latency(
        uint32_t num_dispatches,
        uint32_t num_barriers,
        uint32_t iters = 200u);

    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace v41
