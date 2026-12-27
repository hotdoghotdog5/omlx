// SPDX-License-Identifier: MIT
// UP1-P05 Track O: Union-Ranked Pool (URP) MTL4 dispatcher.

#pragma once

#include "../include/o56_urp_abi.h"

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef __OBJC__
@protocol MTLDevice;
@protocol MTLBuffer;
@protocol MTL4ComputeCommandEncoder;
#endif

namespace omlx::v41::urp {

// Unset or unrecognised values give the fallback.
inline bool env_flag(const char* name, bool fallback) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) {
        return fallback;
    }
    const std::string_view v(raw);
    if (v == "1" || v == "true" || v == "on" || v == "yes") {
        return true;
    }
    if (v == "0" || v == "false" || v == "off" || v == "no") {
        return false;
    }
    return fallback;
}

// Default OFF until the W0-5 silicon race shows a win over MODE1.
inline bool urp_enabled() {
    return env_flag("OMLX_V41_P5_URP_ENABLE", false);
}

inline bool ksdh_enabled() {
    return env_flag("OMLX_V41_KSDH_FALLBACK_ENABLE", true);
}

// KSD-H is the fallback for builds and steps without MODE1. MODE1 reads the pooled KV in place, so there is nothing to
// keep and no setting may turn KSD-H on alongside it.
inline bool ksdh_active(bool mode1_active) {
    return !mode1_active && ksdh_enabled();
}

// NP-3 requests MODE1 per step through ForwardStepRequest::ced_exact_invariance, which this base does not have.
// Detecting the field keeps the gate correct before and after NP-3 merges.
template <typename Request>
constexpr bool mode1_requested([[maybe_unused]] const Request& request) {
    if constexpr (requires { request.ced_exact_invariance; }) {
        return request.ced_exact_invariance;
    } else {
        return false;
    }
}

// Groups per command buffer. Lossless CED moves the query range every layer and multi-sequence steps alternate slots,
// so a step can need one group per (layer, sequence). Callers use the live gather once the slots run out.
inline constexpr uint32_t kMaxGroupsPerCommandBuffer = 512u;

// Upper bound on a group's union, known before encoding. At most cap_rows means overflow == 1 cannot happen.
inline constexpr uint64_t worst_case_union_rows(uint32_t M, uint32_t num_pooled) noexcept {
    const uint64_t selected = uint64_t(M) * kIdxTopK;
    return selected < num_pooled ? selected : num_pooled;
}

struct O56UrpConfig {
    std::string native_root;                    // directory that contains include/ and shaders/
    uint32_t cap_rows = kO56CapRows;            // pool capacity; 1,024 B per row (256 MiB at the default)
    uint32_t max_query_rows = kMaxPrefillChunk; // remap capacity; 2,048 B per row (16 MiB at the default)
    bool host_visible_scratch = false;          // Shared instead of Private scratch, for readback in parity tests
};

struct O56UrpGroup {
    uint64_t topk_gpu_addr = 0;                 // [>= q_off + M, 512] int32, 16 B aligned
    uint64_t page_table_gpu_addr = 0;           // [4, 256, 16384] int32
    const uint64_t* kv_slab_gpu_addrs = nullptr;
    uint32_t num_kv_slabs = 0;                  // <= kO56MaxKvSlabs
    uint32_t q_off = 0;                         // first query row of the group within topk
    uint32_t M = 0;                             // query rows in the group
    uint32_t num_pooled = 0;
    uint32_t ratio = 0;
    uint32_t start_pos = 0;                     // absolute position of the group's first query, i.e. topk row q_off
    uint32_t idx_src_idx = 0;                   // idx_src_idx_for_layer(layer); the KV source is derived from it
    uint32_t slot_id = 0;
    uint32_t slab_shift = kDefaultKvSlabShift;
    uint32_t slab_mask = kDefaultKvSlabMask;
    uint32_t n_kv_pages_cap = 0;                // exclusive bound on physical page ids
    uint32_t attn_short_tgs[3] = {0, 0, 0};     // compact-pool attention grid
    uint32_t attn_packed_tgs[3] = {0, 0, 0};    // packed fallback attention grid
    uint32_t max_batch = kMaxBatch;             // runtime StatePool max_slots (<= kMaxBatch)
};

// GPU addresses for the group's attention layers. Encode both attention branches indirectly: exactly one is nonzero.
struct O56UrpOutputs {
    uint64_t pool_bf_gpu_addr = 0;              // [cap_rows, 512] BF16
    uint64_t remap_gpu_addr = 0;                // [M, 512] uint32; row 0 is query q_off
    uint64_t status_gpu_addr = 0;
    uint64_t attn_short_indirect_gpu_addr = 0;
    uint64_t attn_packed_indirect_gpu_addr = 0;
    uint32_t cap_rows = 0;
    uint32_t dispatches = 0;                    // dispatches encoded for this group
};

#ifdef __OBJC__

// Not thread-safe. There is one pool, so a group's attention must be encoded before the next group.
class O56UrpDispatcher {
public:
    // Returns nullptr and sets *error on failure.
    static std::unique_ptr<O56UrpDispatcher> create(id<MTLDevice> device, const O56UrpConfig& config,
                                                    std::string* error);
    ~O56UrpDispatcher();
    O56UrpDispatcher(const O56UrpDispatcher&) = delete;
    O56UrpDispatcher& operator=(const O56UrpDispatcher&) = delete;

    // True if encode_urp_mtl4 will take the group and its union cannot exceed the pool. Otherwise the caller must keep
    // the live gather and unpack for the sequence: that is the exact fallback, and it is decided before encoding.
    bool accepts(uint32_t cb_slot, uint32_t group_idx, const O56UrpGroup& group) const;

    // Encodes clear, mark, rank, remap and decode, ending with a barrier so attention can follow directly.
    // Replaces the encoder's pipeline and argument table. (cb_slot, group_idx) selects the args and status storage,
    // so the previous command buffer that used cb_slot must have completed.
    // Returns false and sets *error, with nothing encoded, if the group is invalid.
    bool encode_urp_mtl4(id<MTL4ComputeCommandEncoder> encoder, uint32_t cb_slot, uint32_t group_idx,
                         const O56UrpGroup& group, O56UrpOutputs* outputs, std::string* error);

    // Valid once the command buffer has completed; nullopt if out of range. overflow != 0: reject the output.
    // bad_pages != 0: visible rows had no page mapping and were dropped, exactly as the live compact gather drops them.
    std::optional<O56UrpStatus> read_status(uint32_t cb_slot, uint32_t group_idx) const;

    // Must be called before the first group of every encoder. The next encode then waits for earlier command buffers to
    // finish with the scratch, and clears both halves, since an earlier one may have been encoded but never committed.
    void invalidate_bitmaps() noexcept;

    // Every buffer that must be in a residency set on the queue, and the same buffers split by storage mode.
    std::vector<id<MTLBuffer>> owned_residency_buffers() const;
    std::vector<id<MTLBuffer>> shared_residency_buffers() const;
    std::vector<id<MTLBuffer>> private_residency_buffers() const;
    uint64_t owned_bytes() const;

private:
    struct Impl;
    explicit O56UrpDispatcher(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

#endif // __OBJC__

} // namespace omlx::v41::urp
