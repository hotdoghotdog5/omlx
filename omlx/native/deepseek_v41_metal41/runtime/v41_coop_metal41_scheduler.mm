// SPDX-License-Identifier: MIT
// Campaign UP-1 Pillar 12 (UP1-P12): Pre-Queued 21-CB (20L CED) / 41-CB (40L)
// Metal 4.1 Cooperative GPU(NAX) + CPU(SME2p1) UMA Scheduler.

#import "v41_coop_metal41_scheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <pthread.h>
#include <pthread/qos.h>
#include <thread>

namespace omlx::v41::sme2p1 {

namespace {

inline size_t align_up_sz(size_t x, size_t a) {
    return ((x + a - 1u) / a) * a;
}

inline id<MTLBuffer> alloc_shared_untracked_coop(id<MTLDevice> dev, size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 128u);
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:(MTLResourceStorageModeShared |
                                                MTLResourceHazardTrackingModeUntracked)];
    if (b != nil && b.contents != nullptr) {
        std::memset(b.contents, 0, sz);
    }
    return b;
}

inline void emit_trailing_ser_ev_barrier(id<MTL4ComputeCommandEncoder> enc4) {
    // Mandatory v3 trailing producer barrier before GPU<->GPU ser_ev signalEvent:
    // ser_ev is ordering-only on MacOSX27.2.sdk, so device-scope cache flush is required!
    [enc4 barrierAfterStages:(MTLStageDispatch | MTLStageBlit)
           beforeQueueStages:(MTLStageDispatch | MTLStageBlit)
           visibilityOptions:MTL4VisibilityOptionDevice];
}

} // namespace

CoopMetal41Scheduler::CoopMetal41Scheduler() = default;

CoopMetal41Scheduler::~CoopMetal41Scheduler() {
    shutdown();
}

bool CoopMetal41Scheduler::init(
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    uint32_t max_layers,
    uint32_t max_experts,
    std::string* out_error)
{
    shutdown();
    auto fail = [&](const char* msg) {
        if (out_error) *out_error = msg;
        shutdown();
        return false;
    };
    if (device == nil || queue4 == nil) {
        return fail("CoopMetal41Scheduler::init: nil device or queue4");
    }
    if (max_layers == 0u || max_layers > kNumLayers) {
        return fail("CoopMetal41Scheduler::init: invalid max_layers");
    }
    device_ = device;
    queue4_ = queue4;
    max_layers_ = max_layers;
    max_experts_ = max_experts;

    cmd_alloc_ = [device_ newCommandAllocator];
    if (cmd_alloc_ == nil) {
        return fail("CoopMetal41Scheduler::init: newCommandAllocator failed");
    }

    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 16;
    NSError* err = nil;
    arg_table_ = [device_ newArgumentTableWithDescriptor:atd error:&err];
    if (arg_table_ == nil) {
        return fail(err ? err.localizedDescription.UTF8String : "newArgumentTableWithDescriptor failed");
    }

    const uint32_t num_cbs = max_layers_ + 1u; // 21 for 20L CED, 41 for 40L
    cb_ring_.reserve(num_cbs);
    for (uint32_t i = 0u; i < num_cbs; ++i) {
        id<MTL4CommandBuffer> cb = [device_ newCommandBuffer];
        if (cb == nil) {
            return fail("CoopMetal41Scheduler::init: newCommandBuffer failed");
        }
        cb_ring_.push_back(cb);
    }

    ser_ev_ = [device_ newSharedEvent];
    ev_cpu_done_ = [device_ newSharedEvent];
    ev_gpu_done_ = [device_ newSharedEvent];
    if (ser_ev_ == nil || ev_cpu_done_ == nil || ev_gpu_done_ == nil) {
        return fail("CoopMetal41Scheduler::init: newSharedEvent failed");
    }

    doorbell_buf_ = alloc_shared_untracked_coop(device_, sizeof(HostDoorbellLine));
    const size_t mask_stride = align_up_sz(max_experts_, 64u);
    cpu_mask_buf_ = alloc_shared_untracked_coop(device_, size_t(max_layers_) * mask_stride);
    if (doorbell_buf_ == nil || cpu_mask_buf_ == nil) {
        return fail("CoopMetal41Scheduler::init: Shared|Untracked buffer allocation failed");
    }

    MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
    rsd.initialCapacity = 4;
    rs_ = [device_ newResidencySetWithDescriptor:rsd error:&err];
    if (rs_ == nil) {
        return fail(err ? err.localizedDescription.UTF8String : "newResidencySetWithDescriptor failed");
    }
    [rs_ addAllocation:doorbell_buf_];
    [rs_ addAllocation:cpu_mask_buf_];
    [rs_ commit];
    [queue4_ addResidencySet:rs_];

    ready_ = true;
    return true;
}

void CoopMetal41Scheduler::shutdown() {
    if (queue4_ != nil && rs_ != nil) {
        [queue4_ removeResidencySet:rs_];
    }
    cb_ring_.clear();
    arg_table_ = nil;
    cmd_alloc_ = nil;
    ser_ev_ = nil;
    ev_cpu_done_ = nil;
    ev_gpu_done_ = nil;
    doorbell_buf_ = nil;
    cpu_mask_buf_ = nil;
    rs_ = nil;
    queue4_ = nil;
    device_ = nil;
    max_layers_ = 0u;
    max_experts_ = 0u;
    ready_ = false;
}

bool CoopMetal41Scheduler::begin_preencoded_plan(
    uint32_t num_layers,
    const std::vector<uint32_t>& engram_layers,
    const std::vector<uint32_t>& capture_layers,
    bool is_dspark_active,
    std::vector<CoopCbPlanEntry>& out_plan,
    uint64_t& out_ser_base,
    uint64_t& out_cpu_base,
    uint64_t& out_gpu_target,
    uint32_t& out_db_base,
    std::string* out_error)
{
    auto fail = [&](const std::string& msg) {
        if (out_error) *out_error = msg;
        return false;
    };
    if (!ready_) {
        return fail("CoopMetal41Scheduler not initialized");
    }
    // Strict v3 scope gate: non-DSpark prefill ONLY (never inside begin_strict_1cb_cycle!)
    if (is_dspark_active) {
        return fail("UP1-P12 scope violation: cooperative 21/41-CB path forbidden during DSpark 1-CB cycle");
    }
    if (num_layers == 0u || num_layers > max_layers_) {
        return fail("num_layers out of range for pre-allocated CB ring");
    }
    out_plan = build_coop_cb_plan(num_layers, engram_layers, capture_layers);
    std::string verr;
    if (!validate_coop_cb_plan(out_plan, num_layers, &verr)) {
        return fail(verr);
    }

    out_ser_base = ser_seq_;
    out_cpu_base = cpu_seq_;
    out_gpu_target = ++gpu_seq_;
    out_db_base = db_seq_;
    ser_seq_ += uint64_t(num_layers);
    cpu_seq_ += uint64_t(num_layers);
    db_seq_ += num_layers;

    [cmd_alloc_ reset];
    return true;
}

void CoopMetal41Scheduler::abort_preencoded_plan() {
    if (cmd_alloc_ != nil) {
        [cmd_alloc_ reset];
    }
}

CoopStepResult CoopMetal41Scheduler::commit_preencoded_plan(
    Sme2p1MoeEngine& engine,
    uint32_t num_layers,
    const std::vector<CoopCbPlanEntry>& plan,
    uint64_t ser_base,
    uint64_t cpu_base,
    uint64_t gpu_target,
    uint32_t db_base,
    const std::function<CoopLayerCpuBinding(uint32_t layer_idx)>& get_cpu_binding_after_doorbell,
    const std::function<void(uint32_t layer_idx)>& on_cpu_after_doorbell,
    bool* out_gpu_submitted,
    uint64_t gpu_timeout_ms)
{
    CoopStepResult res{};
    if (!ready_) {
        res.error = "CoopMetal41Scheduler not initialized";
        return res;
    }
    if (!validate_coop_cb_plan(plan, num_layers, &res.error)) {
        return res;
    }
    const auto t_start = std::chrono::steady_clock::now();
    const uint32_t total_cbs = num_layers + 1u;
    const auto barrier_mode = engine.config().barrier_mode;
    res.used_dmb_sy = (barrier_mode == CoopBarrierMode::kDmbSy);

    // Launch CPU SME2p1 worker thread BEFORE committing CBs so doorbell polling starts immediately
    std::atomic<bool> abort_cpu{false};
    uint32_t cpu_experts_total = 0u;
    uint32_t cpu_overruns = 0u;
    double cpu_ms_total = 0.0;
    auto* db_host = reinterpret_cast<volatile HostDoorbellLine*>(doorbell_buf_.contents);
    id<MTLSharedEvent> ev_cpu = ev_cpu_done_;

    std::thread cpu_worker([&]() {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const uint32_t want_seq = db_base + l + 1u;
            while (!abort_cpu.load(std::memory_order_acquire)) {
                const uint32_t cur = __atomic_load_n(&db_host->seq, __ATOMIC_ACQUIRE);
                if (cur >= want_seq) break;
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#endif
            }
            if (abort_cpu.load(std::memory_order_acquire)) {
                // Ensure GPU never hangs waiting on ev_cpu_done during abort
                ev_cpu.signaledValue = cpu_base + l + 1u;
                continue;
            }
            if (get_cpu_binding_after_doorbell) {
                const CoopLayerCpuBinding b = get_cpu_binding_after_doorbell(l);
                if (!b.cpu_expert_ids.empty()) {
                    CpuLayerMoeArgs cargs{};
                    cargs.layer_idx = b.layer_idx;
                    cargs.moe_scale_mode_byte = b.moe_scale_mode_byte;
                    cargs.c4_exp_base_w13 = b.c4_exp_base_w13;
                    cargs.c4_exp_base_w2 = b.c4_exp_base_w2;
                    cargs.num_experts = b.num_experts;
                    cargs.swiglu_limit = b.swiglu_limit;
                    cargs.w13_tiles = b.w13_tiles;
                    cargs.w2_tiles = b.w2_tiles;
                    cargs.w13_b2_csr = b.w13_b2_csr;
                    cargs.w2_b2_csr = b.w2_b2_csr;
                    cargs.x_sorted_bf16 = b.x_sorted_bf16;
                    cargs.y_sorted_bf16 = b.y_sorted_bf16;
                    cargs.rw_sorted = b.rw_sorted;
                    cargs.expert_counts = b.expert_counts;
                    cargs.expert_offsets = b.expert_offsets;
                    cargs.cpu_expert_ids = b.cpu_expert_ids.data();
                    cargs.num_cpu_experts = static_cast<uint32_t>(b.cpu_expert_ids.size());

                    const CpuLayerExecStats st = engine.run_layer_experts(cargs);
                    cpu_experts_total += st.experts_run;
                    cpu_ms_total += st.elapsed_ms;
                    if (st.deadline_overrun) cpu_overruns++;
                }
            }
            if (on_cpu_after_doorbell) {
                on_cpu_after_doorbell(l);
            }
            // Mandatory UMA release barrier (dmb ish default, or dmb sy swept in Gate 1)
            emit_cpu_uma_release(barrier_mode);
            ev_cpu.signaledValue = cpu_base + l + 1u;
        }
    });

    // Exact v3 pre-queued commit order across all (L + 1) CBs:
    //   CB[0] has NO prior waitForEvent(ev_cpu_done)
    //   For l < L: commit -> signal ser_ev -> wait ser_ev -> wait ev_cpu_done
    //   For l == L: commit -> signal ev_gpu_done (NO trailing wait ev_cpu_done!)
    if (out_gpu_submitted) *out_gpu_submitted = true;
    for (uint32_t i = 0u; i < total_cbs; ++i) {
        id<MTL4CommandBuffer> one[1] = {cb_ring_[i]};
        [queue4_ commit:one count:1];
        res.num_cbs_committed++;
        if (plan[i].signal_ser_ev) {
            [queue4_ signalEvent:ser_ev_ value:(ser_base + i + 1u)];
        }
        if (plan[i].wait_ser_ev_next) {
            [queue4_ waitForEvent:ser_ev_ value:(ser_base + i + 1u)];
        }
        if (plan[i].wait_cpu_done_after) {
            [queue4_ waitForEvent:ev_cpu_done_ value:(cpu_base + i + 1u)];
        }
        if (plan[i].signal_ev_gpu_done) {
            [queue4_ signalEvent:ev_gpu_done_ value:gpu_target];
        }
    }

    // Wait strictly for GPU completion BEFORE resetting cmd_alloc_!
    const BOOL ok = [ev_gpu_done_ waitUntilSignaledValue:gpu_target timeoutMS:gpu_timeout_ms];
    if (!ok) {
        abort_cpu.store(true, std::memory_order_release);
        cpu_worker.join();
        res.error = "CoopMetal41Scheduler: timed out waiting for ev_gpu_done";
        return res;
    }
    cpu_worker.join();
    [cmd_alloc_ reset];

    const auto t_end = std::chrono::steady_clock::now();
    res.ok = true;
    res.layers_completed = num_layers;
    res.total_cpu_experts_run = cpu_experts_total;
    res.deadline_overruns = cpu_overruns;
    res.cpu_compute_ms = cpu_ms_total;
    res.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return res;
}

CoopStepResult CoopMetal41Scheduler::run_cooperative_prefill(
    Sme2p1MoeEngine& engine,
    uint32_t num_layers,
    const std::vector<uint32_t>& engram_layers,
    const std::vector<uint32_t>& capture_layers,
    bool is_dspark_active,
    const CoopMetal41Callbacks& cb,
    uint64_t gpu_timeout_ms)
{
    CoopStepResult res{};
    std::vector<CoopCbPlanEntry> plan;
    uint64_t ser_base = 0ULL;
    uint64_t cpu_base = 0ULL;
    uint64_t gpu_target = 0ULL;
    uint32_t db_base = 0u;
    if (!begin_preencoded_plan(
            num_layers, engram_layers, capture_layers, is_dspark_active,
            plan, ser_base, cpu_base, gpu_target, db_base, &res.error)) {
        return res;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const size_t mask_stride = align_up_sz(max_experts_, 64u);
    uint8_t* mask_base_cpu = static_cast<uint8_t*>(cpu_mask_buf_.contents);
    std::memset(mask_base_cpu, 0, size_t(num_layers) * mask_stride);

    // Pre-collect per-layer CPU bindings & write cpu_mask buffers BEFORE encoding CBs
    std::vector<CoopLayerCpuBinding> bindings(num_layers);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        if (cb.get_cpu_binding) {
            bindings[l] = cb.get_cpu_binding(l);
        } else {
            bindings[l].layer_idx = l;
        }
        uint8_t* lmask = mask_base_cpu + size_t(l) * mask_stride;
        for (uint32_t eid : bindings[l].cpu_expert_ids) {
            if (eid < max_experts_) {
                lmask[eid] = 1u;
            }
        }
    }

    // Encode ALL (num_layers + 1) CBs (21 CBs for 20L CED, 41 CBs for 40L) with single cmd_alloc
    const uint32_t total_cbs = num_layers + 1u;
    for (uint32_t i = 0u; i < total_cbs; ++i) {
        const CoopCbPlanEntry& pe = plan[i];
        id<MTL4CommandBuffer> cbuf = cb_ring_[i];
        [cbuf beginCommandBufferWithAllocator:cmd_alloc_];
        id<MTL4ComputeCommandEncoder> enc4 = [cbuf computeCommandEncoder];
        [enc4 setArgumentTable:arg_table_];

        std::string enc_err;
        if (pe.run_step1_prologue && cb.encode_step1_prologue) {
            if (!cb.encode_step1_prologue(enc4, arg_table_, enc_err)) {
                [enc4 endEncoding];
                [cbuf endCommandBuffer];
                abort_preencoded_plan();
                res.error = "CB[0] step1 prologue failed: " + enc_err;
                return res;
            }
        }
        if (pe.run_combine_prev_layer && cb.encode_combine_prev) {
            if (!cb.encode_combine_prev(i - 1u, enc4, arg_table_, enc_err)) {
                [enc4 endEncoding];
                [cbuf endCommandBuffer];
                abort_preencoded_plan();
                res.error = "CB[" + std::to_string(i) + "] combine_prev failed: " + enc_err;
                return res;
            }
            [enc4 barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
        }
        if ((pe.run_engram_prologue || pe.run_capture_h4_mean) && cb.encode_boundary_prologue) {
            if (!cb.encode_boundary_prologue(i, pe.run_engram_prologue, pe.run_capture_h4_mean, enc4, arg_table_, enc_err)) {
                [enc4 endEncoding];
                [cbuf endCommandBuffer];
                abort_preencoded_plan();
                res.error = "CB[" + std::to_string(i) + "] boundary prologue failed: " + enc_err;
                return res;
            }
            [enc4 barrierAfterEncoderStages:MTLStageDispatch
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionDevice];
        }
        if (pe.run_layer_body && cb.encode_layer_body) {
            const uint64_t lmask_gpu = cpu_mask_buf_.gpuAddress + uint64_t(i) * mask_stride;
            const uint32_t step_seq = db_base + i + 1u;
            if (!cb.encode_layer_body(i, doorbell_buf_.gpuAddress, step_seq, lmask_gpu, enc4, arg_table_, enc_err)) {
                [enc4 endEncoding];
                [cbuf endCommandBuffer];
                abort_preencoded_plan();
                res.error = "CB[" + std::to_string(i) + "] layer body failed: " + enc_err;
                return res;
            }
            // Mandatory v3 trailing barrier before GPU<->GPU ser_ev signalEvent!
            if (pe.trailing_barrier_before_ser_ev) {
                emit_trailing_ser_ev_barrier(enc4);
            }
        }
        if (pe.is_final_cb && cb.encode_final_cb) {
            if (!cb.encode_final_cb(enc4, arg_table_, enc_err)) {
                [enc4 endEncoding];
                [cbuf endCommandBuffer];
                abort_preencoded_plan();
                res.error = "Final CB[" + std::to_string(i) + "] failed: " + enc_err;
                return res;
            }
        }

        [enc4 endEncoding];
        [cbuf endCommandBuffer];
    }

    res = commit_preencoded_plan(
        engine, num_layers, plan, ser_base, cpu_base, gpu_target, db_base,
        [&](uint32_t l) -> CoopLayerCpuBinding { return bindings[l]; },
        cb.on_cpu_after_doorbell,
        nullptr,
        gpu_timeout_ms);
    if (res.ok) {
        const auto t_end = std::chrono::steady_clock::now();
        res.total_wall_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    }
    return res;
}

} // namespace omlx::v41::sme2p1
