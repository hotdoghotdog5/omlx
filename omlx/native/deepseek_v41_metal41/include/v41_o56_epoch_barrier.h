// SPDX-License-Identifier: MIT
// Shared Track O + RT2-D4 Hardened <= 160-TG Persistent O56EpochBarrier v3
// Single source of truth included by p1_barriers_common.metal and p9_dspark_q4_mtp.metal.
//   - Two separate 128 B cache lines (arrivals @ +0, epoch @ +128) -> zero false sharing!
//   - `if (lane == 0u)` guard on BOTH atomic loads -> 32x fewer coherent polls (5,120 -> 160!)
//   - Explicit `mem_flags::mem_device` on ALL atomic loads/stores.
//   - `mem_flags::mem_device | mem_flags::mem_threadgroup` on BOTH threadgroup_barrier fences.
//   - Explicit cross-die `atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device)` helper.
//   - Saturating spin counter (no uint32 wraparound on spurious wakeups).
//   - `#if defined(__HAVE_ATOMIC_WAIT_NOTIFY__)` guard for SDK compatibility.
//   - `kO56Park` stays false by default until dual-die 100K-cycle watchdog passes.
#pragma once

#ifdef __METAL_VERSION__

constant bool kO56Park_fc [[function_constant(0)]];
constant bool kO56Park = is_function_constant_defined(kO56Park_fc) ? kO56Park_fc : false;
constant uint kO56MaxPersistentTGs = 160u;
constant uint kO56SpinLimit = 256u;

typedef device coherent(device) atomic_uint* o56_coherent_atomic;

struct O56EpochBarrierWords {
    uint arrivals; uint _pad0[31];
    uint epoch;    uint _pad1[31];
};
static_assert(sizeof(O56EpochBarrierWords) == 256, "O56EpochBarrierWords must be 256 B (2 cache lines)");

struct O56EpochBarrier {
    o56_coherent_atomic arrivals;
    o56_coherent_atomic epoch;
    uint num_tgs;
};

static inline void o56_device_seq_cst_fence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
}

static inline uint o56_barrier_arrive_v3(thread const O56EpochBarrier& b, uint sg, uint lane) {
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint token = 0u;
    if (sg == 0u) {
        if (lane == 0u) {
            o56_device_seq_cst_fence();
            token = atomic_load_explicit(b.epoch, memory_order_relaxed, mem_flags::mem_device);
        }
        token = simd_broadcast_first(token);
        uint arrived = 0u;
        if (lane == 0u) {
            arrived = atomic_fetch_add_explicit(b.arrivals, 1u, memory_order_acq_rel, mem_flags::mem_device) + 1u;
            if (arrived == b.num_tgs) {
                atomic_store_explicit(b.arrivals, 0u, memory_order_relaxed, mem_flags::mem_device);
                atomic_store_explicit(b.epoch, token + 1u, memory_order_release, mem_flags::mem_device);
            }
        }
        arrived = simd_broadcast_first(arrived);
        if (kO56Park && arrived == b.num_tgs) {
#if defined(__HAVE_ATOMIC_WAIT_NOTIFY__)
            atomic_notify_all_simdgroup(b.epoch);
#endif
        }
    }
    return token;
}

static inline void o56_barrier_wait_v3(thread const O56EpochBarrier& b, uint token, uint sg, uint lane) {
    if (sg == 0u) {
        uint spins = 0u;
        for (;;) {
            uint cur = 0u;
            if (lane == 0u) {
                cur = atomic_load_explicit(b.epoch, memory_order_acquire, mem_flags::mem_device);
            }
            cur = simd_broadcast_first(cur);
            if (cur != token) break;
            if (kO56Park) {
                if (spins < kO56SpinLimit) ++spins;
#if defined(__HAVE_ATOMIC_WAIT_NOTIFY__)
                if (spins >= kO56SpinLimit) {
                    atomic_wait_explicit_simdgroup(b.epoch, token, memory_order_acquire, mem_flags::mem_device);
                }
#endif
            }
        }
        if (lane == 0u) {
            o56_device_seq_cst_fence();
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

static inline void o56_barrier_sync_v3(thread const O56EpochBarrier& b, uint sg, uint lane) {
    const uint token = o56_barrier_arrive_v3(b, sg, lane);
    o56_barrier_wait_v3(b, token, sg, lane);
}

#else // !__METAL_VERSION__

#include <stdint.h>

struct O56EpochBarrierWords {
    uint32_t arrivals; uint32_t _pad0[31];
    uint32_t epoch;    uint32_t _pad1[31];
};
static_assert(sizeof(O56EpochBarrierWords) == 256, "O56EpochBarrierWords must be 256 B (2 cache lines)");

#endif // __METAL_VERSION__
