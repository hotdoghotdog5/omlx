// SPDX-License-Identifier: MIT
// Campaign UP-3 Pillar UP3-P10d implementation: coarse 5-CB Arm B boundary planner,
// lock-free completion gate, and 5-slot command allocator / ArgRingBump slice ring.

#import "v41_up3_p10_armb.h"

#include <chrono>

namespace v41::up3_p10 {

ArmBBoundaryPlan compute_coarse_5cb_plan(
    uint32_t n_layers,
    uint32_t a_20_len,
    bool enable_coarse_armb) noexcept {
    ArmBBoundaryPlan plan{};
    if (!enable_coarse_armb) {
        plan.active_cb_count = 1u;
        return plan;
    }
    plan.cb0_end_after_l2_prep = (n_layers > 2u);
    plan.cb1_end_after_l8_prep = (n_layers > 8u);
    plan.cb2_end_at_l13_post = (n_layers > 14u);
    plan.cb3_end_after_l20_prep = (n_layers > 20u);
    plan.skip_cb4 = (a_20_len == 0u);

    uint32_t count = 1u;
    if (plan.cb0_end_after_l2_prep) ++count;
    if (plan.cb1_end_after_l8_prep) ++count;
    if (plan.cb2_end_at_l13_post) ++count;
    if (plan.cb3_end_after_l20_prep && !plan.skip_cb4) ++count;
    plan.active_cb_count = count;
    return plan;
}

void ArmBCompletionGate::mark_submitted(uint32_t cb_slot, uint64_t fence_val) noexcept {
    if (cb_slot < kArmBIntraStepAllocSlots) {
        slot_fence_[cb_slot].store(fence_val, std::memory_order_release);
    }
}

void ArmBCompletionGate::on_gpu_callback_complete(uint64_t fence_val) noexcept {
    // Strictly lock-free atomic CAS max + leaf cv_mu_ CV notify — NEVER acquires forward_mu!
    uint64_t cur = completed_fence_.load(std::memory_order_relaxed);
    while (cur < fence_val &&
           !completed_fence_.compare_exchange_weak(
               cur, fence_val, std::memory_order_release, std::memory_order_relaxed)) {
    }
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_.notify_all();
    }
}

bool ArmBCompletionGate::wait_slot_complete(uint32_t cb_slot, uint64_t timeout_ms) const noexcept {
    if (cb_slot >= kArmBIntraStepAllocSlots) return false;
    const uint64_t target = slot_fence_[cb_slot].load(std::memory_order_acquire);
    if (target == 0ULL) return true;
    if (completed_fence_.load(std::memory_order_acquire) >= target) return true;

    std::unique_lock<std::mutex> lk(cv_mu_);
    return cv_.wait_for(
        lk, std::chrono::milliseconds(timeout_ms),
        [&]() { return completed_fence_.load(std::memory_order_acquire) >= target; });
}

ArmBSlotView ArmBRingState::slice_for_slot(
    uint32_t slot, uint8_t* ring_cpu_base, uint64_t ring_gpu_base) const noexcept {
    const uint32_t s = slot % kArmBIntraStepAllocSlots;
    const uint64_t off = uint64_t(s) * kArmBSlotArgRingBytes;
    return ArmBSlotView{
        s,
        ring_cpu_base ? (ring_cpu_base + off) : nullptr,
        ring_gpu_base ? (ring_gpu_base + off) : 0ULL,
        kArmBSlotArgRingBytes,
    };
}

#ifdef __OBJC__
bool ArmBRingState::init(id<MTLDevice> dev, uint32_t max_buf_binds, std::string* err_out) {
    if (dev == nil) {
        if (err_out) *err_out = "ArmBRingState::init: nil MTLDevice";
        return false;
    }
    NSError* err = nil;
    MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = max_buf_binds;
    for (uint32_t s = 0u; s < kArmBIntraStepAllocSlots; ++s) {
        cmd_allocs[s] = [dev newCommandAllocator];
        cmd_bufs[s] = [dev newCommandBuffer];
        arg_tables[s] = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (cmd_allocs[s] == nil || cmd_bufs[s] == nil || arg_tables[s] == nil) {
            if (err_out) {
                *err_out = err ? err.localizedDescription.UTF8String
                               : "ArmBRingState::init: failed creating MTL4 slot objects";
            }
            release_all();
            return false;
        }
    }
    return true;
}

void ArmBRingState::release_all() noexcept {
    for (uint32_t s = 0u; s < kArmBIntraStepAllocSlots; ++s) {
        arg_tables[s] = nil;
        cmd_bufs[s] = nil;
        cmd_allocs[s] = nil;
    }
}
#endif

} // namespace v41::up3_p10
