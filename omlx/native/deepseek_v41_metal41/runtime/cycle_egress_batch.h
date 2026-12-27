// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 v3 (UP7-P3): Host-owned CycleEgressBatch snapshot & sidecar join table.
// Pure C++20 header (zero Obj-C/Metal runtime dependencies) so it compiles cleanly under
// clang++ -O3 -std=c++20 -Wall -Wextra -Werror, -fsanitize=thread, and cppcheck.
// ZERO edits to v41_metal41_abi.h.

#pragma once

#include "../include/v41_metal41_abi.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace omlx::v41 {

inline constexpr uint32_t kDsparkDraftToksRingSlots = kNumDescriptorSlots; // 3u
inline constexpr uint32_t kDsparkDraftToksMaxK = 8u;
inline constexpr size_t kDsparkDraftToksSlotBytes =
    size_t(kP9DsparkMaxReadoutB) * size_t(kDsparkDraftToksMaxK) * sizeof(int32_t); // 1,024 B (3,072 B ring)
static_assert(kDsparkDraftToksRingSlots == 3u, "dspark_draft_toks_ring must be triple-buffered");
static_assert(kDsparkDraftToksSlotBytes == 1024u, "dspark_draft_toks_ring slot must be 1,024 B");
static_assert(kDsparkDraftToksRingSlots * kDsparkDraftToksSlotBytes == 3072u,
              "3-slot dspark_draft_toks_ring must be exactly 3,072 B");

// finish_reason_hint values for CycleEgressRowSidecar.
inline constexpr uint8_t kEgressFinishNone      = 0u;
inline constexpr uint8_t kEgressFinishStop      = 1u;
inline constexpr uint8_t kEgressFinishLength    = 2u;
inline constexpr uint8_t kEgressFinishToolCalls = 3u;
inline constexpr uint8_t kEgressFinishAbort     = 4u;
inline constexpr uint8_t kEgressFinishError     = 5u;

// Host-side per-row metadata joined 1:1 with V41CycleReadout rows.
struct alignas(64) CycleEgressRowSidecar {
    uint64_t request_uid          = 0u;          // Monotonic host UID (matches RequestOutputCollector)
    uint32_t slot_gen             = 0u;          // Generation tag guarding StatePool slot reuse ABA
    uint16_t physical_slot        = 0u;          // 0..max_slots-1 (matches V41CycleReadout::active_slots[b])
    uint8_t  finish_reason_hint   = kEgressFinishNone;
    uint8_t  row_flags_host       = 0u;          // bit0=wants_logprobs, bit1=wants_x_omlx_tokens, bit2=aborted
    uint32_t remaining_max_tokens = 0u;          // For exact "length" termination parity
    uint32_t logprob_row_offset   = 0xFFFFFFFFu; // UINT32_MAX if !wants_logprobs
    uint64_t bench_dispatch_ns    = 0u;          // mach_absolute_time() snapshot for benchmark_* parity
    uint64_t _pad_ce[3]           = {};
};
static_assert(sizeof(CycleEgressRowSidecar) == 64u, "CycleEgressRowSidecar must be 64 B");
static_assert(alignof(CycleEgressRowSidecar) == 64u, "CycleEgressRowSidecar must be 64 B aligned");
static_assert(std::is_standard_layout_v<CycleEgressRowSidecar>,
              "CycleEgressRowSidecar must be standard-layout");

// Owned host-side snapshot produced strictly on _mlx_executor AFTER CB[t] fence completes
// and BEFORE submitting CB[t+1] or reusing readout/conf/draft slot (t % 3).
// ZERO raw pointers to GPU ring buffers!
struct CycleEgressBatch {
    uint64_t cycle_id = 0u;
    uint32_t num_rows = 0u;
    uint32_t _pad_cb  = 0u;
    V41CycleReadout readout{};
    std::array<float, kP9DsparkMaxReadoutB * kDsparkConfLogitsMaxK> conf_logits{};
    std::array<int32_t, kP9DsparkMaxReadoutB * kDsparkDraftToksMaxK> next_draft_toks{};
    bool kernel1b_fallback = false;
    std::vector<CycleEgressRowSidecar> sidecar;
    std::vector<int32_t> overflow_emitted_tokens;
    std::vector<uint8_t> overflow_accepted_counts;
    std::vector<int32_t> overflow_slot_pos_after;
    std::vector<float>   logprobs_payload;
};

// Copies V41CycleReadout[cycle_slot], dspark_conf_logits_ring[cycle_slot], and
// dspark_draft_toks_ring[cycle_slot] into an owned host CycleEgressBatch.
// Caller MUST hold the post-alloc_ev / pre-CB[t+1] invariant on _mlx_executor.
inline CycleEgressBatch snapshot_cycle_egress_batch(
    uint64_t cycle_id,
    const V41CycleReadout& fenced_readout,
    const float* conf_logits_ring_base,
    const int32_t* draft_toks_ring_base,
    size_t draft_toks_slot_bytes = kDsparkDraftToksSlotBytes,
    std::vector<CycleEgressRowSidecar> sidecar = {})
{
    CycleEgressBatch batch{};
    batch.cycle_id = cycle_id;
    batch.readout = fenced_readout;
    batch.kernel1b_fallback = (fenced_readout.status_flags & kP9ReadoutFlagKernel1b) != 0u;
    const size_t conf_slot = size_t(cycle_id % uint64_t(kDsparkConfLogitsRingSlots));
    if (conf_logits_ring_base != nullptr) {
        const auto* src = reinterpret_cast<const uint8_t*>(conf_logits_ring_base) +
                          conf_slot * size_t(kDsparkConfLogitsSlotBytes);
        std::memcpy(batch.conf_logits.data(), src, sizeof(batch.conf_logits));
    }
    const size_t draft_slot = size_t(cycle_id % uint64_t(kDsparkDraftToksRingSlots));
    if (draft_toks_ring_base != nullptr && draft_toks_slot_bytes > 0u) {
        const auto* src = reinterpret_cast<const uint8_t*>(draft_toks_ring_base) +
                          draft_slot * draft_toks_slot_bytes;
        const size_t copy_bytes = std::min(draft_toks_slot_bytes, sizeof(batch.next_draft_toks));
        std::memcpy(batch.next_draft_toks.data(), src, copy_bytes);
    }
    batch.sidecar = std::move(sidecar);
    batch.num_rows = static_cast<uint32_t>(
        !batch.sidecar.empty() ? batch.sidecar.size() : size_t(fenced_readout.batch_size));
    return batch;
}

} // namespace omlx::v41
