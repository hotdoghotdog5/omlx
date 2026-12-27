// SPDX-License-Identifier: MIT
// Campaign UP-3 Pillar UP3-P10d: Coarse 5-CB Arm B Ring + 5-Slot 20 MiB ArgRingBump
// + Deadlock-Free Ticketed forward_mu FIFO (callbacks touch lock-free atomic+CV only!).
//
// Invariants (RT2-D4-11, RT2-D4-12):
//   - kNumDescriptorSlots == 3u UNCHANGED!
//   - kArmBIntraStepAllocSlots == 5u (5 x 4.0 MiB = 20.0 MiB contiguous ArgRingBump).
//   - Splits CB0|CB1, CB1|CB2, CB3|CB4 AFTER P-A2 + wq/wkv/idx_q and BEFORE L{2,8,20} P5/P6.
//   - Splits CB2|CB3 at L13 post_only | L14 engram_gate_add (single ANE L14 join).
//   - Skips CB4 when a_20 == 0.
//   - Completion callbacks NEVER acquire forward_mu (atomic + CV notify only!).

#pragma once

#include "../include/v41_metal41_abi.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace v41::up3_p10 {

static_assert(kNumDescriptorSlots == 3u, "kNumDescriptorSlots must remain 3u");
static_assert(kArmBIntraStepAllocSlots == 5u, "Arm B intra-step allocator ring must be 5u");

inline constexpr uint64_t kArmBSlotArgRingBytes = 4ULL << 20;                                      // 4.0 MiB
inline constexpr uint64_t kArmBTotalArgRingBytes = kArmBIntraStepAllocSlots * kArmBSlotArgRingBytes; // 20.0 MiB

struct ArmBSlotView {
    uint32_t slot_idx = 0u;
    uint8_t* cpu_base = nullptr;
    uint64_t gpu_base = 0ULL;
    uint64_t capacity = kArmBSlotArgRingBytes;
};

struct ArmBBoundaryPlan {
    bool cb0_end_after_l2_prep = false;   // After L2 P-A2 + wq/wkv/idx_q, before L2 P5/P6
    bool cb1_end_after_l8_prep = false;   // After L8 P-A2 + wq/wkv/idx_q, before L8 P5/P6
    bool cb2_end_at_l13_post = false;     // At L13 post_only | L14 engram_gate_add (single join)
    bool cb3_end_after_l20_prep = false;  // After L20 P-A2 + wq/wkv/idx_q, before L20 P5/P6
    bool skip_cb4 = false;                // True when a_20 == 0
    uint32_t active_cb_count = 1u;        // 4 when skip_cb4, 5 when full coarse split
};

// Compute exact coarse 5-CB Arm B split boundaries preserving 100% P-A2 and 0 B cross-CB Y_sorted.
ArmBBoundaryPlan compute_coarse_5cb_plan(
    uint32_t n_layers,
    uint32_t a_20_len,
    bool enable_coarse_armb) noexcept;

// Deadlock-free ticketed completion tracker: GPU completion callbacks call signal_complete()
// using lock-free atomic + CV notify ONLY (ZERO forward_mu acquisition!).
class ArmBCompletionGate {
public:
    ArmBCompletionGate() = default;

    void mark_submitted(uint32_t cb_slot, uint64_t fence_val) noexcept;
    void on_gpu_callback_complete(uint64_t fence_val) noexcept;
    bool wait_slot_complete(uint32_t cb_slot, uint64_t timeout_ms) const noexcept;
    uint64_t completed_fence() const noexcept {
        return completed_fence_.load(std::memory_order_acquire);
    }
    uint64_t slot_fence(uint32_t cb_slot) const noexcept {
        return (cb_slot < kArmBIntraStepAllocSlots)
                   ? slot_fence_[cb_slot].load(std::memory_order_acquire)
                   : 0ULL;
    }

private:
    std::array<std::atomic<uint64_t>, kArmBIntraStepAllocSlots> slot_fence_{};
    std::atomic<uint64_t> completed_fence_{0ULL};
    mutable std::mutex cv_mu_;
    mutable std::condition_variable cv_;
};

// 5-slot intra-step MTL4 command object + contiguous 20 MiB ArgRingBump slice manager.
struct ArmBRingState {
    uint64_t total_arg_ring_bytes = kArmBTotalArgRingBytes;
    uint32_t next_slot = 0u;
    ArmBCompletionGate completion;
#ifdef __OBJC__
    std::array<id<MTL4CommandAllocator>, kArmBIntraStepAllocSlots> cmd_allocs{};
    std::array<id<MTL4CommandBuffer>, kArmBIntraStepAllocSlots> cmd_bufs{};
    std::array<id<MTL4ArgumentTable>, kArmBIntraStepAllocSlots> arg_tables{};

    bool init(id<MTLDevice> dev, uint32_t max_buf_binds, std::string* err_out = nullptr);
    void release_all() noexcept;
#endif
    ArmBSlotView slice_for_slot(uint32_t slot, uint8_t* ring_cpu_base, uint64_t ring_gpu_base) const noexcept;
};

} // namespace v41::up3_p10
