// SPDX-License-Identifier: MIT
// UP4-P8: Per-(slot_id, generation) SpecDec Cache Ownership Table (phys_row_owner[32])
// with fixed stride kDraftMaxNeural = 5u (0 clobbers, 0 ABA across arbitrary disjoint batches).
//
// Pure C++20 header (zero Objective-C / Metal dependencies) so it is directly
// compilable & unit-testable with `clang++ -std=c++20 -Werror`.

#pragma once

#include "../include/v41_metal41_abi.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

namespace omlx::v41::dspark {

inline constexpr uint8_t  kInvalidPhysRow = 0xFFu;
inline constexpr uint16_t kFreeOwnerSlot  = 0xFFFFu;

struct DsparkSlotCacheEntry {
    bool     valid = false;
    bool     stochastic = false;
    uint8_t  phys_row = kInvalidPhysRow; // 0..31 when valid, 0xFF when unassigned
    uint8_t  k_written = 0u;             // 0..kDraftMaxNeural (5u)
    uint64_t generation = 0ULL;          // monotonic per-slot generation (ABA guard)
    uint64_t last_use_tick = 0ULL;       // LRU ordering when table is full (32/32)
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    uint32_t top_k = 0u;
    float    min_p = 0.0f;
    uint32_t min_keep = 1u;
    uint32_t grammar_id = 0u;
    uint32_t bias_hash = 0u;
    uint32_t penalty_hash = 0u;
    std::array<float, kDsparkConfLogitsMaxK> last_conf_logits{};
};

struct DsparkDraftSig {
    bool     stochastic = false;
    uint8_t  k_steps = 0u;               // strictly <= kDraftMaxNeural (5u)
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    uint32_t top_k = 0u;
    float    min_p = 0.0f;
    uint32_t min_keep = 1u;
    uint32_t grammar_id = 0u;
    uint32_t bias_hash = 0u;
    uint32_t penalty_hash = 0u;
};

struct DsparkRowRelocation {
    uint8_t  src_row = 0u;
    uint8_t  dst_row = 0u;
    uint16_t slot_id = kFreeOwnerSlot;
};

// Fixed-32 physical row ownership allocator keyed by (slot_id, generation).
// Guarantees strict injectivity:
//   - No two valid slots ever share the same phys_row in [0, 32).
//   - Bit r of free_mask is 1 iff owner_slot[r] == kFreeOwnerSlot.
//   - Every valid slots[s] has phys_row < 32, owner_slot[phys_row] == s,
//     and owner_gen[phys_row] == slots[s].generation.
//   - fixed_k_stride is always kDraftMaxNeural (5u).
class DsparkPhysRowTable {
public:
    static constexpr uint32_t kNumPhysRows  = kP9DsparkMaxReadoutB; // 32u
    static constexpr uint32_t kMaxSlots     = kMaxBatch;            // 256u
    static constexpr uint32_t kFixedKStride = kDraftMaxNeural;      // 5u

    DsparkPhysRowTable() { invalidate_all(); }

    void invalidate_all() {
        for (auto& e : slots_) {
            const uint64_t next_gen = e.generation; // preserve monotonic generation across wipes (ABA guard!)
            e = DsparkSlotCacheEntry{};
            e.generation = next_gen;
        }
        owner_slot_.fill(kFreeOwnerSlot);
        owner_gen_.fill(0ULL);
        free_mask_ = 0xFFFFFFFFu;
    }

    // Invalidate a single slot and optionally bump its generation to eliminate ABA reuse.
    void invalidate_slot(uint16_t slot_id, bool bump_generation = true) {
        if (slot_id >= kMaxSlots) return;
        auto& e = slots_[slot_id];
        if (e.phys_row < kNumPhysRows && owner_slot_[e.phys_row] == slot_id) {
            owner_slot_[e.phys_row] = kFreeOwnerSlot;
            owner_gen_[e.phys_row] = 0ULL;
            free_mask_ |= (1u << e.phys_row);
        }
        const uint64_t next_gen = bump_generation ? (e.generation + 1ULL) : e.generation;
        e = DsparkSlotCacheEntry{};
        e.generation = next_gen;
    }

    void invalidate_slots(const std::vector<uint16_t>& slot_ids, bool bump_generation = true) {
        for (uint16_t sid : slot_ids) {
            invalidate_slot(sid, bump_generation);
        }
    }

    uint64_t generation(uint16_t slot_id) const {
        return (slot_id < kMaxSlots) ? slots_[slot_id].generation : 0ULL;
    }

    void set_generation(uint16_t slot_id, uint64_t gen) {
        if (slot_id >= kMaxSlots) return;
        auto& e = slots_[slot_id];
        if (e.generation != gen) {
            if (e.phys_row < kNumPhysRows && owner_slot_[e.phys_row] == slot_id) {
                owner_slot_[e.phys_row] = kFreeOwnerSlot;
                owner_gen_[e.phys_row] = 0ULL;
                free_mask_ |= (1u << e.phys_row);
            }
            e = DsparkSlotCacheEntry{};
            e.generation = gen;
        }
    }

    uint32_t active_row_count() const {
        return kNumPhysRows - static_cast<uint32_t>(std::popcount(free_mask_));
    }

    uint32_t free_mask() const { return free_mask_; }

    uint16_t owner_slot(uint32_t phys_row) const {
        return (phys_row < kNumPhysRows) ? owner_slot_[phys_row] : kFreeOwnerSlot;
    }

    uint64_t owner_gen(uint32_t phys_row) const {
        return (phys_row < kNumPhysRows) ? owner_gen_[phys_row] : 0ULL;
    }

    const DsparkSlotCacheEntry& entry(uint16_t slot_id) const {
        return slots_[slot_id];
    }

    // Exact per-(slot_id, generation) signature match check (never crosses slots or generations!).
    bool is_slot_match(uint16_t slot_id, uint64_t gen, const DsparkDraftSig& want) const {
        if (slot_id >= kMaxSlots || want.k_steps == 0u || want.k_steps > kFixedKStride) return false;
        const auto& e = slots_[slot_id];
        if (!e.valid || e.generation != gen) return false;
        if (e.phys_row >= kNumPhysRows) return false;
        if (owner_slot_[e.phys_row] != slot_id || owner_gen_[e.phys_row] != gen) return false;
        if (e.stochastic != want.stochastic) return false;
        if (e.k_written < want.k_steps) return false;
        if (e.temperature != want.temperature) return false;
        if (e.top_p != want.top_p) return false;
        if (e.top_k != want.top_k) return false;
        if (e.min_p != want.min_p) return false;
        if (e.min_keep != std::max<uint32_t>(1u, want.min_keep)) return false;
        if (e.grammar_id != want.grammar_id) return false;
        if (e.bias_hash != want.bias_hash) return false;
        if (e.penalty_hash != want.penalty_hash) return false;
        return true;
    }

    // Returns true and fills out_phys_rows[b] iff ALL active_slots match `want` under their current generation.
    bool match_batch(
        const std::vector<uint16_t>& active_slots,
        const DsparkDraftSig& want,
        std::array<uint8_t, kNumPhysRows>& out_phys_rows) const
    {
        out_phys_rows.fill(0u);
        if (active_slots.empty() || active_slots.size() > kNumPhysRows) return false;
        for (size_t b = 0; b < active_slots.size(); ++b) {
            const uint16_t sid = active_slots[b];
            if (sid >= kMaxSlots) return false;
            const uint64_t gen = slots_[sid].generation;
            if (!is_slot_match(sid, gen, want)) return false;
            out_phys_rows[b] = slots_[sid].phys_row;
        }
        return true;
    }

    // Build contiguous [32, kDsparkConfLogitsMaxK] confidence logit table indexed by phys_row.
    void fill_conf_logits_table(std::array<float, kNumPhysRows * kDsparkConfLogitsMaxK>& out) const {
        out.fill(0.0f);
        for (uint32_t r = 0u; r < kNumPhysRows; ++r) {
            const uint16_t sid = owner_slot_[r];
            if (sid < kMaxSlots && slots_[sid].valid && slots_[sid].phys_row == r) {
                std::memcpy(
                    out.data() + size_t(r) * size_t(kDsparkConfLogitsMaxK),
                    slots_[sid].last_conf_logits.data(),
                    size_t(kDsparkConfLogitsMaxK) * sizeof(float));
            }
        }
    }

    // Plan zero-extra-VRAM relocation so physical rows [0, B) are completely free of
    // paused live slots before DraftHead/MarkovHead write rows [0, B).
    // Returns the list of (src_row -> dst_row) GPU row copies to execute inside the CB.
    // Proof: |paused| <= 32 - B == |rows in [B, 32)|, so every paused owner in [0, B)
    // is guaranteed a distinct free row in [B, 32).
    // Participating slots that lose their old row are reassigned to [0, B) after verify reads them.
    bool prepare_batch_write_window(
        const std::vector<uint16_t>& active_slots,
        std::vector<DsparkRowRelocation>& relocations_out)
    {
        relocations_out.clear();
        const uint32_t B = static_cast<uint32_t>(active_slots.size());
        if (B == 0u || B > kNumPhysRows) return false;

        std::array<bool, kMaxSlots> participating{};
        for (uint16_t sid : active_slots) {
            if (sid >= kMaxSlots || participating[sid]) return false;
            participating[sid] = true;
        }

        // First release any participating slot's previous ownership (verify has already run!).
        for (uint16_t sid : active_slots) {
            auto& e = slots_[sid];
            if (e.phys_row < kNumPhysRows && owner_slot_[e.phys_row] == sid) {
                owner_slot_[e.phys_row] = kFreeOwnerSlot;
                owner_gen_[e.phys_row] = 0ULL;
                free_mask_ |= (1u << e.phys_row);
            }
            e.valid = false;
            e.phys_row = kInvalidPhysRow;
            e.k_written = 0u;
        }

        // Evict LRU paused slots only if active paused slots exceed (32 - B).
        while (active_row_count() > (kNumPhysRows - B)) {
            uint16_t victim = kFreeOwnerSlot;
            uint64_t best_tick = UINT64_MAX;
            for (uint32_t r = 0u; r < kNumPhysRows; ++r) {
                const uint16_t sid = owner_slot_[r];
                if (sid < kMaxSlots && slots_[sid].last_use_tick < best_tick) {
                    best_tick = slots_[sid].last_use_tick;
                    victim = sid;
                }
            }
            if (victim >= kMaxSlots) break;
            invalidate_slot(victim, /*bump_generation=*/false);
        }

        // Collect free rows strictly in [B, kNumPhysRows).
        uint32_t high_free = free_mask_ & (~((B >= 32u) ? 0xFFFFFFFFu : ((1u << B) - 1u)));
        for (uint32_t r = 0u; r < B; ++r) {
            const uint16_t paused_sid = owner_slot_[r];
            if (paused_sid == kFreeOwnerSlot) continue;
            if (high_free == 0u) return false;
            const uint8_t dst = static_cast<uint8_t>(std::countr_zero(high_free));
            high_free &= ~(1u << dst);

            // Update ownership table atomically with planned GPU copy.
            const uint64_t pgen = owner_gen_[r];
            owner_slot_[dst] = paused_sid;
            owner_gen_[dst] = pgen;
            owner_slot_[r] = kFreeOwnerSlot;
            owner_gen_[r] = 0ULL;
            free_mask_ &= ~(1u << dst);
            free_mask_ |= (1u << r);
            slots_[paused_sid].phys_row = dst;

            relocations_out.push_back(DsparkRowRelocation{static_cast<uint8_t>(r), dst, paused_sid});
        }
        return true;
    }

    // Commit newly drafted batch into physical rows [0, B) (fixed stride kDraftMaxNeural = 5u).
    // Strictly preserves all paused disjoint slots in [B, 32)!
    bool commit_batch_rows(
        const std::vector<uint16_t>& active_slots,
        const DsparkDraftSig& sig,
        bool mp_wrote_combined_logits,
        const std::vector<std::array<float, kDsparkConfLogitsMaxK>>* conf_logits_per_row = nullptr)
    {
        const uint32_t B = static_cast<uint32_t>(active_slots.size());
        if (B == 0u || B > kNumPhysRows || sig.k_steps == 0u || sig.k_steps > kFixedKStride) {
            return false;
        }
        // Only mark stochastic T>0 entries valid when MarkovHead wrote combined logits (mp.is_stochastic == 3u).
        if (sig.stochastic && !mp_wrote_combined_logits) {
            return false;
        }
        const uint64_t tick = ++tick_counter_;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint16_t sid = active_slots[b];
            if (sid >= kMaxSlots) return false;
            // Ensure no stale owner occupies row b
            const uint16_t prev_owner = owner_slot_[b];
            if (prev_owner < kMaxSlots && prev_owner != sid) {
                return false;
            }
            auto& e = slots_[sid];
            if (e.phys_row < kNumPhysRows && e.phys_row != b && owner_slot_[e.phys_row] == sid) {
                owner_slot_[e.phys_row] = kFreeOwnerSlot;
                owner_gen_[e.phys_row] = 0ULL;
                free_mask_ |= (1u << e.phys_row);
            }
            e.valid = true;
            e.stochastic = sig.stochastic;
            e.phys_row = static_cast<uint8_t>(b);
            e.k_written = sig.k_steps;
            e.last_use_tick = tick;
            e.temperature = sig.temperature;
            e.top_p = sig.top_p;
            e.top_k = sig.top_k;
            e.min_p = sig.min_p;
            e.min_keep = std::max<uint32_t>(1u, sig.min_keep);
            e.grammar_id = sig.grammar_id;
            e.bias_hash = sig.bias_hash;
            e.penalty_hash = sig.penalty_hash;
            if (conf_logits_per_row != nullptr && b < conf_logits_per_row->size()) {
                e.last_conf_logits = (*conf_logits_per_row)[b];
            } else {
                e.last_conf_logits.fill(0.0f);
            }
            owner_slot_[b] = sid;
            owner_gen_[b] = e.generation;
            free_mask_ &= ~(1u << b);
        }
        return true;
    }

    // Exact structural invariant verifier (for unit tests & debug checks).
    bool verify_invariants() const {
        uint32_t seen_rows = 0u;
        for (uint32_t sid = 0u; sid < kMaxSlots; ++sid) {
            const auto& e = slots_[sid];
            if (e.valid) {
                if (e.phys_row >= kNumPhysRows) return false;
                if (e.k_written == 0u || e.k_written > kFixedKStride) return false;
                const uint32_t bit = (1u << e.phys_row);
                if ((seen_rows & bit) != 0u) return false; // injectivity violation!
                seen_rows |= bit;
                if ((free_mask_ & bit) != 0u) return false;
                if (owner_slot_[e.phys_row] != sid) return false;
                if (owner_gen_[e.phys_row] != e.generation) return false;
            } else if (e.phys_row != kInvalidPhysRow) {
                return false;
            }
        }
        for (uint32_t r = 0u; r < kNumPhysRows; ++r) {
            const uint32_t bit = (1u << r);
            const bool is_free = ((free_mask_ & bit) != 0u);
            if (is_free) {
                if (owner_slot_[r] != kFreeOwnerSlot) return false;
                if ((seen_rows & bit) != 0u) return false;
            } else {
                const uint16_t sid = owner_slot_[r];
                if (sid >= kMaxSlots) return false;
                if (!slots_[sid].valid || slots_[sid].phys_row != r) return false;
                if (slots_[sid].generation != owner_gen_[r]) return false;
            }
        }
        return true;
    }

private:
    std::array<DsparkSlotCacheEntry, kMaxSlots> slots_{};
    std::array<uint16_t, kNumPhysRows>          owner_slot_{};
    std::array<uint64_t, kNumPhysRows>          owner_gen_{};
    uint32_t                                    free_mask_ = 0xFFFFFFFFu;
    uint64_t                                    tick_counter_ = 0ULL;
};

} // namespace omlx::v41::dspark
