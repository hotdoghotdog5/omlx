// SPDX-License-Identifier: MIT
// Campaign UP-1 Pillar 12 (UP1-P12): Pre-Queued 21-CB (20L CED) / 41-CB (40L)
// Metal 4.1 Cooperative GPU(NAX) + CPU(SME2p1) UMA Scheduler.
//
// Final v3 Binding Contract:
//   - Scope gate: non-DSpark prefill ONLY (strictly outside begin_strict_1cb_cycle!)
//   - CB[0]: step1 prologue, NO waitForEvent(ev_cpu_done) before CB[0]
//   - CB[l>0]: combine_top6[l-1] prologue; at l in {1,14} mhc_post_ffn[l-1] + engram[l];
//              at l in {37,38,39} (40L) mhc_post_ffn[l-1] + capture_h4_mean[l]
//   - Layer body: count_and_bucket_build_coop -> barrier(Device) -> scatter_and_gather_x
//                 -> barrierAfterEncoderStages(Dispatch, Dispatch, Device|ResourceAlias)
//                 -> 1-TG ring_doorbell (NO barrier after doorbell!)
//                 -> W13 || ShW2 -> barrier(Device) -> W2
//                 -> trailing barrierAfterStages(Dispatch|Blit, beforeQueueStages: Dispatch|Blit, Device)
//   - Commit order:
//       [q4 commit:&cb_ring[l] count:1]
//       if l < L: signalEvent:ser_ev -> waitForEvent:ser_ev -> waitForEvent:ev_cpu_done
//       if l == L: signalEvent:ev_gpu_done (NO trailing waitForEvent:ev_cpu_done!)
//   - CPU loop: poll db_host->seq >= step_seq_base + l + 1 -> run Sme2p1MoeEngine
//               -> dmb ish (or dmb sy) -> ev_cpu_done.signaledValue = cpu_base + l + 1
//   - Host waits on ev_gpu_done BEFORE [cmd_alloc reset].

#pragma once

#include "v41_sme2p1_moe_engine.h"

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#ifdef __OBJC__
namespace omlx::v41::sme2p1 {

struct alignas(128) HostDoorbellLine {
    uint32_t seq;
    uint32_t _pad[31];
};
static_assert(sizeof(HostDoorbellLine) == 128, "HostDoorbellLine must be 128 B cacheline isolated");

struct CoopLayerCpuBinding {
    uint32_t layer_idx = 0u;
    uint8_t  moe_scale_mode_byte = 0u;
    uint8_t  c4_exp_base_w13 = kC4ExpBaseDefault;
    uint8_t  c4_exp_base_w2  = kC4ExpBaseDefault;
    uint32_t num_experts = kNumExperts;
    float    swiglu_limit = 10.0f;
    const uint32_t* w13_tiles = nullptr;
    const uint32_t* w2_tiles = nullptr;
    const uint8_t*  w13_b2_csr = nullptr;
    const uint8_t*  w2_b2_csr = nullptr;
    const uint16_t* x_sorted_bf16 = nullptr;
    uint16_t*       y_sorted_bf16 = nullptr;
    const float*    rw_sorted = nullptr;
    const uint32_t* expert_counts = nullptr;
    const uint32_t* expert_offsets = nullptr;
    std::vector<uint32_t> cpu_expert_ids;
};

struct CoopMetal41Callbacks {
    // CB[0] step1 prologue
    std::function<bool(id<MTL4ComputeCommandEncoder>, id<MTL4ArgumentTable>, std::string&)> encode_step1_prologue;
    // CB[l>0] combine_top6[l-1] prologue (reads y_sorted, inv_order, shared_out -> sub_out)
    std::function<bool(uint32_t prev_layer, id<MTL4ComputeCommandEncoder>, id<MTL4ArgumentTable>, std::string&)> encode_combine_prev;
    // CB[l] mhc_post_ffn[l-1] + engram[l] (l in {1,14}) or capture_h4_mean[l] (l in {37,38,39})
    std::function<bool(uint32_t layer_idx, bool do_engram, bool do_capture, id<MTL4ComputeCommandEncoder>, id<MTL4ArgumentTable>, std::string&)> encode_boundary_prologue;
    // CB[l] layer body (mHC_attn..mHC_ffn..gate||ShW13..count_coop..scatter..barrier..doorbell..W13||ShW2..barrier..W2)
    // Receives doorbell_gpu, step_seq, cpu_mask_gpu for this layer.
    std::function<bool(uint32_t layer_idx, uint64_t doorbell_gpu, uint32_t step_seq, uint64_t cpu_mask_gpu, id<MTL4ComputeCommandEncoder>, id<MTL4ArgumentTable>, std::string&)> encode_layer_body;
    // CB[L] final step20a/20b + tail/head
    std::function<bool(id<MTL4ComputeCommandEncoder>, id<MTL4ArgumentTable>, std::string&)> encode_final_cb;
    // Per-layer CPU expert binding (populates cpu_mask & weights/activation pointers)
    std::function<CoopLayerCpuBinding(uint32_t layer_idx)> get_cpu_binding;
    // Optional post-doorbell CPU hook executed strictly BEFORE dmb ish/sy + ev_cpu_done (used by Gate 1 UMA canary!)
    std::function<void(uint32_t layer_idx)> on_cpu_after_doorbell;
};

struct CoopStepResult {
    bool ok = false;
    std::string error;
    uint32_t num_cbs_committed = 0u;
    uint32_t layers_completed = 0u;
    uint32_t total_cpu_experts_run = 0u;
    uint32_t deadline_overruns = 0u;
    double   total_wall_ms = 0.0;
    double   cpu_compute_ms = 0.0;
    bool     used_dmb_sy = false;
};

// Pre-queued (num_layers + 1)-CB cooperative scheduler on a single shared MTL4CommandQueue.
class CoopMetal41Scheduler {
public:
    CoopMetal41Scheduler();
    ~CoopMetal41Scheduler();

    CoopMetal41Scheduler(const CoopMetal41Scheduler&) = delete;
    CoopMetal41Scheduler& operator=(const CoopMetal41Scheduler&) = delete;

    // Allocate shared events, residency-tracked doorbell/mask buffers, and pre-sized CB ring.
    bool init(
        id<MTLDevice> device,
        id<MTL4CommandQueue> queue4,
        uint32_t max_layers = kNumLayers,
        uint32_t max_experts = kNumExperts,
        std::string* out_error = nullptr);

    void shutdown();

    bool is_ready() const { return ready_; }
    id<MTLResidencySet> residency_set() const { return rs_; }
    id<MTLBuffer> doorbell_buffer() const { return doorbell_buf_; }
    id<MTLBuffer> cpu_mask_buffer() const { return cpu_mask_buf_; }
    id<MTLSharedEvent> ser_event() const { return ser_ev_; }
    id<MTLSharedEvent> ev_cpu_done() const { return ev_cpu_done_; }
    id<MTLSharedEvent> ev_gpu_done() const { return ev_gpu_done_; }
    id<MTL4CommandAllocator> cmd_allocator() const { return cmd_alloc_; }
    id<MTL4CommandBuffer> cb_at(uint32_t idx) const {
        return (idx < cb_ring_.size()) ? cb_ring_[idx] : nil;
    }

    // Prepare a validated (num_layers + 1)-CB cooperative plan reusing pre-allocated cb_ring_
    // and cmd_alloc_. Caller encodes CB[0..num_layers] via cb_at(i) and finalizes via
    // commit_preencoded_plan(). Rejects DSpark 1-CB cycles immediately.
    bool begin_preencoded_plan(
        uint32_t num_layers,
        const std::vector<uint32_t>& engram_layers,
        const std::vector<uint32_t>& capture_layers,
        bool is_dspark_active,
        std::vector<CoopCbPlanEntry>& out_plan,
        uint64_t& out_ser_base,
        uint64_t& out_cpu_base,
        uint64_t& out_gpu_target,
        uint32_t& out_db_base,
        std::string* out_error = nullptr);

    // Execute a pre-encoded (num_layers + 1)-CB plan with QOS_CLASS_USER_INTERACTIVE CPU worker.
    // get_cpu_binding_after_doorbell(l) is invoked strictly AFTER doorbell seq >= db_base+l+1
    // so the CPU sees GPU-written authoritative cpu_mask and expert_counts!
    CoopStepResult commit_preencoded_plan(
        Sme2p1MoeEngine& engine,
        uint32_t num_layers,
        const std::vector<CoopCbPlanEntry>& plan,
        uint64_t ser_base,
        uint64_t cpu_base,
        uint64_t gpu_target,
        uint32_t db_base,
        const std::function<CoopLayerCpuBinding(uint32_t layer_idx)>& get_cpu_binding_after_doorbell,
        const std::function<void(uint32_t layer_idx)>& on_cpu_after_doorbell = {},
        bool* out_gpu_submitted = nullptr,
        uint64_t gpu_timeout_ms = 30000u);

    // Reset command allocator on an aborted pre-encoded plan before commit.
    void abort_preencoded_plan();

    // Execute one non-DSpark prefill step using the exact v3 (L+1)-CB pre-queued protocol.
    // MUST NOT be called while a strict 1-CB DSpark cycle is active!
    CoopStepResult run_cooperative_prefill(
        Sme2p1MoeEngine& engine,
        uint32_t num_layers,
        const std::vector<uint32_t>& engram_layers,
        const std::vector<uint32_t>& capture_layers,
        bool is_dspark_active,
        const CoopMetal41Callbacks& cb,
        uint64_t gpu_timeout_ms = 30000u);

private:
    bool ready_ = false;
    uint32_t max_layers_ = 0u;
    uint32_t max_experts_ = 0u;
    id<MTLDevice> device_ = nil;
    id<MTL4CommandQueue> queue4_ = nil;
    id<MTL4CommandAllocator> cmd_alloc_ = nil;
    id<MTL4ArgumentTable> arg_table_ = nil;
    std::vector<id<MTL4CommandBuffer>> cb_ring_;
    id<MTLSharedEvent> ser_ev_ = nil;
    id<MTLSharedEvent> ev_cpu_done_ = nil;
    id<MTLSharedEvent> ev_gpu_done_ = nil;
    id<MTLResidencySet> rs_ = nil;
    id<MTLBuffer> doorbell_buf_ = nil; // 128 B Shared|Untracked
    id<MTLBuffer> cpu_mask_buf_ = nil; // [max_layers, align_up(max_experts, 64)] Shared|Untracked
    uint64_t ser_seq_ = 0u;
    uint64_t cpu_seq_ = 0u;
    uint64_t gpu_seq_ = 0u;
    uint32_t db_seq_ = 0u;
};

} // namespace omlx::v41::sme2p1
#endif // __OBJC__
