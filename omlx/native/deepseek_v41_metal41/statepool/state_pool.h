// SPDX-License-Identifier: MIT
// Pillar 2: Canonical BatchedV41StatePool Manager (<= 0.725 GiB fixed residency set)
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1) + C++20/ObjC++
// Binding Spec: PILLARS_LOCKED_20261219T161420Z_deepseek-v41-1214-lossless_v3.md (Pillar 2)

#pragma once

#include "../include/v41_metal41_abi.h"
#include "../include/v41_turbo_kv_codec.h"

#ifndef __METAL_VERSION__

#include "quarantine_ring.h"
#include "slab_allocator.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Foundation/Foundation.h>
@protocol MTLDevice;
@protocol MTLBuffer;
@protocol MTLResidencySet;
@protocol MTL4CommandQueue;
@protocol MTL4ComputeCommandEncoder;
@protocol MTLBlitCommandEncoder;
#endif

namespace omlx::v41 {

// Strict within-layer stage ordering for KV-source layers {L2, L8, L14, L20}:
//   Comp(FP32) -> UpdK(Slot 3) -> Idx -> Pool(Slot 2) -> Attn
enum class LayerKvStage : uint8_t {
    kIdle = 0,
    kCompDone = 1,
    kUpdKDone = 2,
    kIdxDone = 3,
    kPoolDone = 4,
    kAttnDone = 5,
};

// Slot flag bits stored in BatchedV41StatePool::slot_flags_ptr[slot]
inline constexpr uint32_t kSlotFlagActive         = (1u << 0);
inline constexpr uint32_t kSlotFlagHasOddPartial  = (1u << 1);
inline constexpr uint32_t kSlotFlagCowRestored    = (1u << 2);

// Fixed StatePool residency set hard cap from v3 §5.2 & ABI (<= 0.725 GiB)
inline constexpr uint64_t kStatePoolResidencyCapBytes = 778462822ULL; // 0.725 * 2^30

// Layer topology helpers (exact DeepSeek-V4.1-1214 config)
inline constexpr uint32_t layer_compress_ratio(uint32_t layer_idx) noexcept {
    if (layer_idx < 2u) return 0u;
    if (layer_idx < 20u) return 2u;
    return 1u;
}

inline constexpr uint8_t layer_kv_src_idx(uint32_t layer_idx) noexcept {
    if (layer_idx < 2u) return 0xFFu;
    if (layer_idx < 8u) return 0u;   // L2..L7   -> src 0 (L2,  ratio=2)
    if (layer_idx < 14u) return 1u;  // L8..L13  -> src 1 (L8,  ratio=2)
    if (layer_idx < 20u) return 2u;  // L14..L19 -> src 2 (L14, ratio=2)
    return 3u;                       // L20..L39 -> src 3 (L20, ratio=1)
}

inline constexpr bool is_kv_source_layer(uint32_t layer_idx) noexcept {
    return layer_idx == 2u || layer_idx == 8u || layer_idx == 14u || layer_idx == 20u;
}

inline constexpr uint8_t layer_ratio2_src_idx(uint32_t layer_idx) noexcept {
    if (layer_idx == 2u) return 0u;
    if (layer_idx == 8u) return 1u;
    if (layer_idx == 14u) return 2u;
    return 0xFFu;
}

// Exact C_LEN formula locked by v3 Pillar 2:
//   C_LEN = (ratio == 0) ? 0 : min(512, (pos + 1) / ratio)
inline constexpr uint32_t compute_c_len(int32_t pos, uint32_t ratio) noexcept {
    if (ratio == 0u || pos < 0) return 0u;
    uint32_t avail = static_cast<uint32_t>(pos + 1) / ratio;
    return avail < kIdxTopK ? avail : kIdxTopK;
}

// Exact decode win_ring length & circular slot index locked by v3 Pillar 2:
//   win_len = min(pos + 1, 128); slot = (pos + 1 - win_len + j) & 127
inline constexpr uint32_t compute_win_len(int32_t pos) noexcept {
    if (pos < 0) return 0u;
    uint32_t p1 = static_cast<uint32_t>(pos + 1);
    return p1 < kWinSize ? p1 : kWinSize;
}

inline constexpr uint32_t compute_win_slot(int32_t pos, uint32_t j) noexcept {
    uint32_t wlen = compute_win_len(pos);
    uint32_t wstart = static_cast<uint32_t>(pos + 1) - wlen;
    return (wstart + j) & (kWinSize - 1u);
}

// Exact layer-major page_table[4][max_batch][16384] flat offset (matches p5_key_ptr sp->max_batch!)
inline constexpr size_t page_table_offset(
    uint32_t kv_src_idx, uint32_t slot_id, uint32_t logical_page,
    uint32_t max_batch = kMaxBatch) noexcept {
    const uint32_t mb = (max_batch > 0u && max_batch <= kMaxBatch) ? max_batch : kMaxBatch;
    return ((static_cast<size_t>(kv_src_idx) * static_cast<size_t>(mb) + static_cast<size_t>(slot_id))
            * static_cast<size_t>(kMaxPagesPerSeq))
           + static_cast<size_t>(logical_page);
}

// Exact win_ring[40][max_batch][128][528 B] byte offset
inline constexpr size_t win_ring_byte_offset(
    uint32_t layer_idx, uint32_t slot_id, uint32_t ring_slot,
    uint32_t max_batch = kMaxBatch) noexcept {
    const uint32_t mb = (max_batch > 0u && max_batch <= kMaxBatch) ? max_batch : kMaxBatch;
    return (((static_cast<size_t>(layer_idx) * static_cast<size_t>(mb) + static_cast<size_t>(slot_id))
             * static_cast<size_t>(kWinSize))
            + static_cast<size_t>(ring_slot))
           * static_cast<size_t>(kWinRowBytes);
}

// Exact partial_kv/gate float32[max_slots][3][1][512] float offset (1.5 MiB each at 256 slots; UP6-P8 row-0 only)
inline constexpr size_t partial_fp32_offset(uint32_t slot_id, uint32_t ratio2_idx, uint32_t row_idx = 0u) noexcept {
    (void)row_idx;
    return (static_cast<size_t>(slot_id) * static_cast<size_t>(kNumRatio2SrcLayers) + static_cast<size_t>(ratio2_idx))
           * static_cast<size_t>(kHeadDim);
}

// Exact prefix-block page count for 256-token oMLX prefix blocks -> (1, 1, 1, 2)
inline constexpr uint32_t prefix_block_pages_for_src(uint32_t kv_src_idx, uint32_t block_tokens = 256u) noexcept {
    uint32_t ratio = (kv_src_idx < 3u) ? 2u : 1u;
    uint32_t comp_rows = block_tokens / ratio;
    return (comp_rows + kPageRows - 1u) / kPageRows;
}

// Exact paired KV+Idx page count across all 4 KV sources {L2(r=2), L8(r=2), L14(r=2), L20(r=1)}.
//   tokens = 2048      -> 8 + 8 + 8 + 16 = 40 pages (kDecodeLease2048Pages)
//   tokens = 1,048,576 -> 4096*3 + 8192  = 20,480 pages (28 x 1Mi = 573,440 <= 90% * 655,360)
inline constexpr uint32_t compute_paired_pages_for_tokens(uint32_t tokens) noexcept {
    const uint32_t rows_r2 = tokens / 2u;
    const uint32_t rows_r1 = tokens;
    const uint32_t pg_r2 = (rows_r2 + kPageRows - 1u) / kPageRows;
    const uint32_t pg_r1 = (rows_r1 + kPageRows - 1u) / kPageRows;
    return 3u * pg_r2 + pg_r1;
}

static_assert(compute_paired_pages_for_tokens(2048u) == kDecodeLease2048Pages,
              "2,048-token decode lease must be exactly 40 paired pages");

inline constexpr uint32_t kDefaultAdmissionWatermarkPct = 90u;

// UP3-P2 Elastic Two-Zone StatePool constants (42.5 KiB metadata for 655,360 pg = 20,480 x 32-pg slots)
inline constexpr uint32_t kSaverPinCapPages       = 65536u; // 3.2 x 1M concurrent saves backpressure cap
inline constexpr uint32_t kAnchorMinHeadroomPages = 58982u; // 10% of 589,824-pg 90% WM reserved headroom
inline constexpr uint32_t kTwoZoneSuperRunPages   = 32u;    // exact gcd 16 KiB unit for KV & Idx
inline constexpr uint32_t kTwoZoneMaxSlots        = kMaxRefPagesUpfront / kTwoZoneSuperRunPages; // 20,480
inline constexpr uint32_t kTwoZoneBitsetWords     = kTwoZoneMaxSlots / 64u; // 320 uint64_t = 2.5 KiB (L1D-resident!)
inline constexpr uint32_t kTwoZoneSoftDmaSlots    = (kTwoZoneMaxSlots * 9u) / 10u; // 18,432 (90% soft target)

// Slot zone tags (1 B per 32-pg slot = 20 KiB total)
enum class TwoZoneSlotTag : uint8_t {
    kFree         = 0u,
    kDma          = 1u,
    kTail         = 2u,
    kTailBorrowed = 3u,
};
inline constexpr uint32_t kUp3MinMaxSlotsForPack32 = 48u;   // UP3-P4 (B17): >= 48/64 slots so K_pack=32 + decode + COW never exhaust!
inline constexpr uint32_t kUp3RecommendedMaxSlots  = 64u;

inline constexpr uint32_t effective_max_batch(uint32_t max_batch) noexcept {
    return (max_batch > 0u && max_batch <= kMaxBatch) ? max_batch : kMaxBatch;
}

// Provably race-free 4-state page FSM for off-mutex memset vs alloc_kv_page_nozero_locked():
//   DIRTY_FREE, ZEROING, CLEAN_FREE, and LIVE are strictly pairwise disjoint under StatePoolManager::mu.
enum class KvPageFsmState : uint8_t {
    LIVE       = 0u,
    DIRTY_FREE = 1u,
    ZEROING    = 2u,
    CLEAN_FREE = 3u,
};

// Lock-free append-only slab snapshot for PrefixSsdSaver pwrite/fsync (ZERO slab_grow_mu_ across I/O!)
// ODR-safe across pure C++20 and ObjC++: type-erased shared_ptr holds strong ARC MTLBuffer retains!
struct SlabSnapshot {
    std::array<uint8_t*, 16> kv_ptrs{};
    std::array<uint8_t*, 8>  idx_ptrs{};
    uint32_t n_kv_slabs = 0u;
    uint32_t n_idx_slabs = 0u;
    uint32_t kv_slab_shift = 0u;
    uint32_t idx_slab_shift = 0u;
    uint32_t n_pages_cap = 0u;
    std::shared_ptr<void> retained_owner;
};
static_assert(sizeof(SlabSnapshot) == 232u, "SlabSnapshot ODR layout must match across C++20 and ObjC++");

// UP3-P2 COW PrefixBlockIndex entry (maps 128 B PrefixProvenanceKey -> paired pages + engram_hist[3] + packed win_ring)
struct PrefixBlockEntry {
    PrefixProvenanceKey  key{};
    std::vector<int32_t> kv_phys_pages;      // paired KV/Idx physical page IDs
    int64_t              engram_hist[kEngramHistoryDepth] = {-1, -1, -1};
    std::vector<uint8_t> packed_win_ring;    // 0 or EXACT kV41WinRingSlotBytes (2,703,360 B, NO Set 23 pad!)
    uint64_t             last_access_tick = 0ULL;
    uint32_t             hit_count = 0u;
    uint32_t             saver_pins = 0u;
    bool                 is_hot_tier_16k = false; // 10% (58,982 pg) hot-tier RAM COW guard for L <= 16K
    bool                 prefers_tail_zone = false;
};

// Thread-safe host PrefixBlockIndex with hot-tier 16K RAM COW guard & LRU eviction support.
class PrefixBlockIndex {
public:
    PrefixBlockIndex() = default;
    void set_hot_tier_guard_pages(uint32_t pages) noexcept { hot_tier_guard_pages_ = pages; }
    uint32_t hot_tier_guard_pages() const noexcept { return hot_tier_guard_pages_; }

    // Insert or update a prefix entry; returns false if packed_win_ring has invalid non-zero size.
    bool insert_or_update(const PrefixBlockEntry& entry);
    bool lookup(const PrefixProvenanceKey& key, PrefixBlockEntry& out);
    // Return up to need_pages of evictable (saver_pins == 0) page IDs in LRU order,
    // respecting the 10% (58,982 pg) hot-tier RAM COW guard unless forced.
    std::vector<int32_t> evict_lru_pages(
        uint32_t need_pages,
        bool prefer_tail_zone = false,
        bool allow_evict_hot_tier = false);
    size_t entry_count() const;
    uint64_t tracked_pages() const;

private:
    struct KeyHash {
        size_t operator()(const PrefixProvenanceKey& k) const noexcept;
    };
    struct KeyEqual {
        bool operator()(const PrefixProvenanceKey& a, const PrefixProvenanceKey& b) const noexcept;
    };
    mutable std::mutex mu_;
    std::unordered_map<PrefixProvenanceKey, PrefixBlockEntry, KeyHash, KeyEqual> entries_;
    uint64_t tick_ = 1ULL;
    uint32_t hot_tier_guard_pages_ = kAnchorMinHeadroomPages; // 58,982 pg = 2.503 GiB
};

struct StatePoolConfig {
    uint32_t max_slots        = 32u;      // NP-10 runtime max_slots default=32 (resizeable 32 <-> 256!)
    uint32_t n_kv_pages_cap   = 16384u;   // Initial page cap (e.g. 131,072 for 1 lazy POT slab = 5.5625 GiB)
    uint32_t n_idx_pages_cap  = 16384u;   // MUST equal n_kv_pages_cap (shared physical page_table IDs!)
    uint32_t kv_slab_shift    = kDefaultKvSlabShift;  // 17u -> 131,072 pg/slab = 4.50 GiB KV (+1.0625 GiB Idx = 5.5625 GiB paired)
    uint32_t idx_slab_shift   = kDefaultIdxSlabShift; // 18u -> 262,144 pg/slab = 2.125 GiB/slab (<=3 slabs fits [4]; shift=17 uses hi[4]!)
    uint32_t max_batch        = 0u;       // 0u = unset sentinel (reconciled with max_slots in init_with_device; fail-closed on conflict!)
    uint32_t max_kv_slabs     = 5u;       // Up to 5 lazy POT slabs = 655,360 pg = 27.8125 GiB (full B=32 x 1M)
    uint32_t max_ref_pages    = kMaxRefPagesUpfront;  // Upfront 655,360 refcounts = 2.50 MiB static in Set 24
    uint32_t admission_watermark_pct = kDefaultAdmissionWatermarkPct; // 90% watermark -> 28 x 1Mi on 655K pg
    uint32_t splitk_max_slices = 128u;    // Guaranteed >= B*SK for ALL B=1..256 (verified by static_assert)
    uint8_t  kv_codec_mode    = kKvCodecNativeFp4;  // Track B TB-2 opt-in (0=none/default, 1=TQ3, 2=TQ2_unb)
    uint8_t  idx_codec_mode   = kIdxCodecNativeFp4; // Track B TB-2 opt-in (0=none/default, 1=Idx TQ2)
    uint8_t  kv_rot_attn_mode = kKvRotAttnB1SplitSoftmax; // 0=B1 Q+O Split-Softmax, 1=B2 wo_a-absorbed
    bool     create_private_residency_sets = true; // Set false when P1 ResidencyArena owns Sets 20..24!
};

struct StatePoolMetrics {
    uint64_t state_pool_set_bytes    = 0; // Must be <= kStatePoolResidencyCapBytes (0.725 GiB)
    uint64_t kv_pool_bytes           = 0;
    uint64_t idx_pool_bytes          = 0;
    uint64_t scratch_set_bytes       = 0;
    uint64_t recommended_max_working_set_bytes = 0; // Dynamic live working set (486.40 GiB / 480.0 GiB fallback)
    uint64_t gpu_freed_pages_drained = 0;
    uint32_t active_slots            = 0;
    uint32_t allocated_kv_pages      = 0;
    uint32_t allocated_idx_pages     = 0;
    uint32_t cow_clones_performed    = 0;
    uint32_t kv_residency_set_count  = 0; // Design B grouped: 1 set (slabs 0..2), 2 sets (slabs 3..4)
    uint32_t idx_residency_set_count = 0; // Design B grouped: 1 set (Set 22 holds all idx slabs <= 5.31 GiB)
    uint32_t active_kv_slabs         = 0; // 1..5 active lazy POT KV slabs
    uint32_t active_idx_slabs        = 0; // 1..3 (shift=18) or 1..5 (shift=17) active Idx slabs
    uint32_t reserved_pages          = 0; // ReservationFCFS + decode-lease reserved pages
    uint32_t pending_zero_pages      = 0; // UP6-P8: async retired pages queued for v41_p1_zero_freed_pages
    uint32_t queued_reservations     = 0;
    uint32_t preemptions_performed   = 0;
    // UP3-P2 split accounting & Elastic Two-Zone fragmentation telemetry:
    uint32_t active_pages            = 0;
    uint32_t evictable_cache_pages   = 0;
    uint32_t bg_pinned_pages         = 0;
    uint32_t largest_free_32pg_run   = 0;
    uint32_t largest_free_64pg_run   = 0;
    uint32_t tail_borrowed_pages     = 0;
};

struct KvReservationEntry {
    uint64_t req_id = 0;
    uint32_t prompt_pages = 0;
    uint32_t decode_lease_pages = kDecodeLease2048Pages;
    bool     admitted = false;
};

struct PreemptedPageBlob {
    uint32_t kv_src_idx = 0;
    uint32_t logical_page = 0;
    std::vector<uint8_t> kv_bytes;  // kPageRows * kCompRowBytes (36 KiB)
    std::vector<uint8_t> idx_bytes; // kPageRows * kIdxRowBytes  (8.5 KiB)
};

// UP6-P8: Move-only RAII pin releaser so PreemptedSlotSnapshot never leaks COW pins or UAFs on shutdown
class StatePoolPinReleaser {
public:
    virtual ~StatePoolPinReleaser() = default;
    virtual void release_pinned_pages(const std::vector<int32_t>& phys_pages) noexcept = 0;
};

struct PinnedPageRef {
    uint32_t kv_src_idx = 0;
    uint32_t logical_page = 0;
    int32_t  phys_page = -1;
};

struct PendingZeroPage {
    int32_t  phys_page = -1;
    uint64_t retire_signal_val = 0ULL;
};

// Host-RAM snapshot for preempting / swapping out an active KV slot to break long-thinking deadlocks
// UP6-P8: Move-only RAII snapshot supporting both COW-pinned pages and legacy host byte blobs,
// sealing engram_hist[2][3] + image_mask_bits + tenant/adapter/philox metadata.
struct PreemptedSlotSnapshot {
    uint16_t orig_slot_id = 0;
    int32_t  slot_pos = -1;
    uint32_t slot_flags = 0;
    uint64_t tenant_id = 0;
    uint64_t adapter_hash = 0;
    uint64_t philox_seed = 0;
    int64_t  engram_hist[2][kEngramHistoryDepth] = {{-1, -1, -1}, {-1, -1, -1}};
    int32_t  dspark_ctx_pos = 0;
    std::vector<uint8_t> dspark_ctx_ring;
    std::vector<uint8_t> image_mask_bits;
    std::vector<uint8_t> win_ring_rows;    // [kNumLayers][win_len][kWinRowBytes]
    std::vector<float>   partial_kv_fp32;  // [kNumRatio2SrcLayers * kHeadDim] (row-0 only, UP6-P8)
    std::vector<float>   partial_gate_fp32;// [kNumRatio2SrcLayers * kHeadDim] (row-0 only, UP6-P8)
    std::vector<PreemptedPageBlob> pages;  // Legacy byte-copy fallback (empty when COW-pinned)
    std::vector<PinnedPageRef> pinned_pages; // COW-preserving pinned physical pages (refcount >= 1)
    std::shared_ptr<StatePoolPinReleaser> releaser;
    uint32_t pages_freed = 0;
    bool     valid = false;

    PreemptedSlotSnapshot() = default;
    PreemptedSlotSnapshot(const PreemptedSlotSnapshot&) = delete;
    PreemptedSlotSnapshot& operator=(const PreemptedSlotSnapshot&) = delete;
    PreemptedSlotSnapshot(PreemptedSlotSnapshot&& o) noexcept
        : orig_slot_id(o.orig_slot_id),
          slot_pos(o.slot_pos),
          slot_flags(o.slot_flags),
          tenant_id(o.tenant_id),
          adapter_hash(o.adapter_hash),
          philox_seed(o.philox_seed),
          dspark_ctx_pos(o.dspark_ctx_pos),
          dspark_ctx_ring(std::move(o.dspark_ctx_ring)),
          image_mask_bits(std::move(o.image_mask_bits)),
          win_ring_rows(std::move(o.win_ring_rows)),
          partial_kv_fp32(std::move(o.partial_kv_fp32)),
          partial_gate_fp32(std::move(o.partial_gate_fp32)),
          pages(std::move(o.pages)),
          pinned_pages(std::move(o.pinned_pages)),
          releaser(std::move(o.releaser)),
          pages_freed(o.pages_freed),
          valid(o.valid) {
        for (int i = 0; i < 2; ++i)
            for (uint32_t j = 0; j < kEngramHistoryDepth; ++j)
                engram_hist[i][j] = o.engram_hist[i][j];
        o.valid = false;
        o.pages_freed = 0;
    }
    PreemptedSlotSnapshot& operator=(PreemptedSlotSnapshot&& o) noexcept {
        if (this != &o) {
            release_pins();
            orig_slot_id = o.orig_slot_id;
            slot_pos = o.slot_pos;
            slot_flags = o.slot_flags;
            tenant_id = o.tenant_id;
            adapter_hash = o.adapter_hash;
            philox_seed = o.philox_seed;
            for (int i = 0; i < 2; ++i)
                for (uint32_t j = 0; j < kEngramHistoryDepth; ++j)
                    engram_hist[i][j] = o.engram_hist[i][j];
            dspark_ctx_pos = o.dspark_ctx_pos;
            dspark_ctx_ring = std::move(o.dspark_ctx_ring);
            image_mask_bits = std::move(o.image_mask_bits);
            win_ring_rows = std::move(o.win_ring_rows);
            partial_kv_fp32 = std::move(o.partial_kv_fp32);
            partial_gate_fp32 = std::move(o.partial_gate_fp32);
            pages = std::move(o.pages);
            pinned_pages = std::move(o.pinned_pages);
            releaser = std::move(o.releaser);
            pages_freed = o.pages_freed;
            valid = o.valid;
            o.valid = false;
            o.pages_freed = 0;
        }
        return *this;
    }
    ~PreemptedSlotSnapshot() { release_pins(); }

    void release_pins() noexcept {
        if (releaser && !pinned_pages.empty()) {
            std::vector<int32_t> ids;
            ids.reserve(pinned_pages.size());
            for (const auto& r : pinned_pages) {
                if (r.phys_page >= 0) ids.push_back(r.phys_page);
            }
            if (!ids.empty()) {
                releaser->release_pinned_pages(ids);
            }
        }
        pinned_pages.clear();
        releaser.reset();
        valid = false;
    }
};

struct CowForkResult {
    bool     ok = false;
    uint32_t shared_pages = 0;
    uint32_t cloned_trailing_pages = 0;
    bool     restored_odd_partials = false;
    std::string error;
};

// Opaque Objective-C++ storage wrapper so pure C++20 callers can include state_pool.h cleanly
class StatePoolManager {
public:
    using GpuDrainCallback = std::function<bool(std::string& error_out)>;
    using Q4FenceCaptureCallback = std::function<Q4FenceToken()>;
    using Q4FenceWaitCallback = std::function<bool(const Q4FenceToken& token, uint64_t timeout_ms, std::string& error_out)>;

    StatePoolManager();
    ~StatePoolManager();

    StatePoolManager(const StatePoolManager&) = delete;
    StatePoolManager& operator=(const StatePoolManager&) = delete;

    // Register an in-flight q4 GPU drain callback invoked before returning pages to kv_free_list or resetting active slots.
    void set_gpu_drain_callback(GpuDrainCallback cb);
    // UP7-P7: Register (runtime_epoch, cb_seq) fence capture + bounded timeout wait callbacks.
    void set_q4_fence_callbacks(Q4FenceCaptureCallback capture_cb, Q4FenceWaitCallback wait_cb);
    // UP7-P7: Toggle unconditional full-page zeroing on release (only disable when tail-row zeroing is enforced!).
    void set_tail_zero_on_release(bool enable) noexcept;

    // Initialize Metal 4.1 buffers and residency sets (Set 23 StatePool <= 0.725 GiB, KV/Idx/Scratch sets)
    bool init(const StatePoolConfig& cfg, std::string* err_out = nullptr);
    void shutdown();
    bool is_initialized() const noexcept;

    // Canonical ABI struct (single source of truth from v41_metal41_abi.h)
    const BatchedV41StatePool& abi() const noexcept;
    StatePoolMetrics metrics() const noexcept;

    // Dynamic working set query (reads live MTLDevice.recommendedMaxWorkingSetSize; 480 GiB fallback)
    uint64_t recommended_max_working_set_bytes() const noexcept;

    // Design B Lazy POT KV Slab Growth (1 -> max_kv_slabs, e.g. 5 x 131,072 pg = 655,360 pg = 27.8125 GiB).
    // Commits & requests residency on the new grouped set BEFORE endResidency on replaced sets.
    bool grow_lazy_kv_slab(std::string* err_out = nullptr);
    uint32_t active_kv_slab_count() const noexcept;
    uint32_t max_kv_slab_count() const noexcept;
    bool has_spare_kv_slab() const noexcept;
    void discard_spare_kv_slab();
    void mirror_slot_pos_cpu(uint16_t slot_id, int32_t pos) noexcept;
    uint64_t lazy_freed_pages_count() const noexcept;

    // NP-10: Runtime max_slots resize (32 <-> 256) with strict shrink guard, GPU drain, and repack!
    uint32_t max_slots() const noexcept;
    bool resize_max_slots(uint32_t target_slots, std::string* err_out = nullptr);

    // NP-10: 256-token paired-page COW deduplication across immutable full blocks of active slots.
    bool dedup_shared_prefix_pages_256(uint32_t* deduped_pages_out = nullptr, std::string* err_out = nullptr);

    // Slot lifecycle (0..max_slots-1)
    int32_t allocate_slot();
    bool    free_slot(uint16_t slot_id);
    bool    reset_slot(uint16_t slot_id);
    bool    ensure_slot_active(uint16_t slot_id);
    bool    is_slot_active(uint16_t slot_id) const noexcept;

    // Direct host views into StorageModeShared unified memory buffers
    int32_t*  slot_pos_data() noexcept;
    uint32_t* slot_flags_data() noexcept;
    int64_t*  engram_hist_data() noexcept;       // [256][3] Layer-0 Slot 6 (-1 sentinel)
    uint8_t*  win_ring_data() noexcept;          // [40][256][128][528 B] (660.0 MiB)
    int32_t*  page_table_data() noexcept;        // [4][256][16384] LAYER-MAJOR (64.0 MiB)
    float*    partial_kv_fp32_data() noexcept;   // [256][3][1][512] float32 (1.5 MiB, UP6-P8)
    float*    partial_gate_fp32_data() noexcept; // [256][3][1][512] float32 (1.5 MiB, UP6-P8)
    uint32_t* page_refcount_data() noexcept;
    int32_t*  topk_idx_data() noexcept;          // [256][512]
    int32_t*  candidates_data() noexcept;        // [256][2048]
    int32_t*  prev_top512_data() noexcept;       // [4][256][512] in Set 23 (2.000 MiB, UP3-P5/P2)
    uint8_t*  kv_page_ptr(int32_t phys_page) noexcept;
    uint8_t*  idx_page_ptr(int32_t phys_page) noexcept;

    // Physical page pool + COW reference counting + Elastic Two-Zone 4-state FSM
    int32_t alloc_kv_page();
    int32_t alloc_kv_page_nozero(); // Strictly pops DIRTY_FREE (0 B memset; safe for full 128-row DMA overwrites!)
    bool    alloc_kv_run_32pg(uint32_t num_32pg_runs, std::vector<int32_t>& out_pages);
    bool    alloc_l20_paired_64pg_as_2x32(std::vector<int32_t>& out_pages); // L20 2x32-pg split!
    int32_t alloc_idx_page();
    bool    retain_kv_page(int32_t phys_page);
    bool    release_kv_page(int32_t phys_page);
    uint32_t kv_page_refcount(int32_t phys_page) const noexcept;
    KvPageFsmState kv_page_fsm_state(int32_t phys_page) const noexcept;
    void    record_last_q4_ev_val(uint64_t ev_val) noexcept;
    void    set_signaled_q4_ev_val_query(std::function<uint64_t()> cb);
    bool    pin_pages_for_saver(const std::vector<int32_t>& phys_pages, std::string* err_out = nullptr);
    void    unpin_pages_for_saver(const std::vector<int32_t>& phys_pages);
    void    set_lru_evict_callback(std::function<uint32_t(uint32_t need_pages, bool prefer_tail_zone)> cb);
    uint32_t evict_lru_blocks_for_alloc(uint32_t need_pages, bool prefer_tail_zone = false);
    void    set_evictable_cache_pages(uint32_t pages) noexcept;
    SlabSnapshot capture_slab_snapshot() const;

    // Bind logical page in layer-major page_table[kv_src_idx][slot_id][logical_page].
    // Ownership contract: transfers one already-owned/retained reference for phys_page >= 0
    // (must have refcount > 0) and releases any previously bound entry at that location.
    bool    set_page_table_entry(uint32_t kv_src_idx, uint16_t slot_id, uint32_t logical_page, int32_t phys_page);
    int32_t get_page_table_entry(uint32_t kv_src_idx, uint16_t slot_id, uint32_t logical_page) const noexcept;

    // Ensure writable physical page (lazy COW clone if refcount > 1)
    int32_t ensure_writable_page(uint32_t kv_src_idx, uint16_t slot_id, uint32_t logical_page,
                                 uint32_t valid_rows = kPageRows);

    // Unified Option 3B v3 COW-safe page-range helper (fixes P0 mass-clone bug in BOTH decode & prefill
    // AND the ratio=2 even-pos zero-row trap!):
    //   - Strictly gates on (c_start < c_end): 0 allocs and 0 COW clones when c_start == c_end!
    //   - Loops ONLY lp in [c_start >> 7, (c_end - 1) >> 7]
    //   - Passes valid_rows = (lp == lp_start) ? (c_start & 127u) : 0u (0 B memcpy on fresh page!)
    bool ensure_slot_pages_range(uint32_t kv_src_idx, uint16_t slot_id,
                                 uint32_t c_start, uint32_t c_end,
                                 std::vector<uint32_t>* newly_allocated_lps_out = nullptr);

    // Convenience token-range helper across all 4 KV sources {r=2, r=2, r=2, r=1}.
    // Updates *max_pooled_rows_out OUTSIDE the (c_start < c_end) guard per RT2-D4-04!
    bool ensure_slot_tokens_range(uint16_t slot_id, uint32_t start_tok, uint32_t end_tok,
                                  uint32_t* max_pooled_rows_out = nullptr,
                                  std::vector<std::pair<uint32_t, uint32_t>>* newly_allocated_out = nullptr);

    // Exact COW prefix-cache restore from src_slot -> dst_slot at prefix length seq_len:
    //   - Enforces slot_pos_data()[src_slot] + 1 == static_cast<int32_t>(seq_len)
    //   - Shares full pages (refcount++)
    //   - Clones trailing partial page whenever (seq_len / ratio) & 127 != 0 && ref > 1
    //   - Copies private win_ring[0..39] trailing min(seq_len, 128) rows in circular layout
    //   - Copies private float32 partial_kv/gate (Slots 4/5) for odd seq_len
    //   - Copies private Layer-0 Slot 6 engram_hist[3]
    CowForkResult fork_slot_cow(uint16_t src_slot, uint16_t dst_slot, uint32_t seq_len);

    // ReservationFCFS + 90% Watermark + 40-pg Decode Lease + Easy Backfill + Preemption/Swap-Out API
    uint32_t admission_page_limit() const noexcept;
    uint32_t free_kv_pages_count() const noexcept;
    uint32_t available_admission_pages() const noexcept;
    bool     enqueue_reservation(uint64_t req_id, uint32_t prompt_pages,
                                 uint32_t decode_lease_pages = kDecodeLease2048Pages);
    bool     try_admit_next(uint64_t& admitted_req_id_out, bool allow_easy_backfill = true);
    bool     reserve_decode_lease(uint64_t req_id, uint32_t lease_pages = kDecodeLease2048Pages);
    // Draw down remaining unallocated reservation balance as an admitted request allocates physical KV pages
    // (prevents double-counting allocated_kv_pages + reserved_pages_total in available_admission_pages()).
    bool     consume_reservation_pages(uint64_t req_id, uint32_t pages_allocated);
    bool     release_reservation(uint64_t req_id);
    // UP2-P6 FIXABLE-6: Zero the 8,192 B (64 heads x 128 B) Split-K head_done tail on abort/timeout cleanup
    void     reset_splitk_head_done_tail() noexcept;
    bool     preempt_slot_to_host(uint16_t slot_id, PreemptedSlotSnapshot& out, std::string* err_out = nullptr);
    bool     restore_preempted_slot(uint16_t dst_slot, const PreemptedSlotSnapshot& snap, std::string* err_out = nullptr);

    // V41GpuFreedPagesRingHeader Per-CB-Slot SPSC [3] x 8192 CPU Drain (NP-1 async GPU page reclamation)
    bool     bind_freed_pages_ring(V41GpuFreedPagesRingHeader* header, uint64_t header_gpu_addr,
                                   V41FreedPageEntry* entries);
    bool     bind_freed_pages_ring_slot(uint32_t slot, V41GpuFreedPagesRingHeader* header,
                                        uint64_t header_gpu_addr, V41FreedPageEntry* entries);
    void     note_freed_ring_signal(uint32_t cb_slot, uint64_t cb_seq);
    uint32_t drain_gpu_freed_pages_ring(std::string* err_out = nullptr);
    uint32_t drain_gpu_freed_pages_ring_slot(uint32_t slot, std::string* err_out = nullptr);

    // UP7-P5 Unified Host-Only SoA QuarantineRing, ShadowSlotFsm, HybridGpuStopTable & Pure-POSIX Persist Pool
    void     set_cb_fence_state(uint64_t submitted_cb_seq, uint64_t alloc_ev_seq);
    uint32_t record_cb_fence_complete(uint64_t alloc_ev_seq);
    void     set_avail_clean_gib(double avail_clean_gib);
    bool     attach_case_c_reader(uint16_t slot_id, uint64_t alloc_ev_seq, uint64_t cur_step);
    bool     detach_case_c_reader(uint16_t slot_id);
    bool     release_frozen_slot(uint16_t slot_id, uint64_t cur_cb_seq);
    int32_t  begin_pre_staging(const std::vector<uint32_t>& target_pages);
    bool     mark_ready_to_admit(uint16_t slot_id);
    bool     promote_ready_to_active(uint16_t slot_id);
    bool     abort_pre_staging(uint16_t slot_id);
    QuarantineRing*      quarantine_ring() noexcept;
    HybridGpuStopTable*  stop_table() noexcept;
    PosixUmaPersistPool* persist_pool() noexcept;

    // NP-7 (RT1-D5-17): Hardened FlowPrefill Layered Prefill slot state machine.
    // Tracks per-slot in-flight layer cursor (0..40, 0=clean/idle) and dirty flag so
    // fork_slot_cow / preempt_slot_to_host / export_slot_state fail closed on torn mid-layer state,
    // and any_paused_layered_prefill() locks Set 24 decode-shrink while paused!
    void     set_slot_layered_state(uint16_t slot_id, uint8_t layer_cursor, bool dirty) noexcept;
    void     clear_slot_layered_state(uint16_t slot_id) noexcept;
    uint8_t  slot_in_flight_layer_cursor(uint16_t slot_id) const noexcept;
    bool     is_slot_layered_dirty(uint16_t slot_id) const noexcept;
    bool     any_paused_layered_prefill() const noexcept;
    uint32_t paused_layered_prefill_count() const noexcept;
    // Truncates KV/Idx pages past rollback_to_pos using exact per-source compression ratios {2,2,2,1}
    // and releases every truncated physical page via release_kv_page_locked.
    uint32_t truncate_slot_pages(uint16_t slot_id, uint32_t rollback_to_pos) noexcept;

    // UP6-P8: Atomic reclaimable GPU pin counter (breaks Level 4 -> Level 1 lock cycle!)
    void     set_reclaimable_gpu_pin_pages(uint32_t n) noexcept;
    uint32_t reclaimable_gpu_pin_pages() const noexcept;
    uint32_t retain_sealed_pages(const std::vector<int32_t>& phys_pages);
    uint32_t release_sealed_pages(const std::vector<int32_t>& phys_pages);

    // UP6-P8: Async v41_p1_zero_freed_pages queue (MTLStageDispatch, retire_signal_val fenced!)
    void     set_async_zero_enabled(bool enabled) noexcept;
    void     set_q4_signal_timeline(uint64_t last_submitted, uint64_t completed) noexcept;
    uint32_t pending_zero_page_count() const noexcept;
    uint32_t take_pending_zero_pages_batch(uint32_t max_n, uint64_t ready_signal_val,
                                           std::vector<uint32_t>& out_ids);
    void     mark_zero_batch_in_flight(const std::vector<uint32_t>& ids, uint64_t signal_val);
    void     requeue_pending_zero_pages(const std::vector<uint32_t>& ids, uint64_t retire_signal_val);
    uint32_t reap_completed_zero_batches(uint64_t completed_signal_val);

    // Strict within-layer stage ordering verifier:
    //   Comp(FP32) -> UpdK(Slot 3) -> Idx -> Pool(Slot 2) -> Attn
    void reset_layer_stages();
    bool begin_layer_stage(uint32_t layer_idx, LayerKvStage next_stage, std::string* err_out = nullptr);
    LayerKvStage current_layer_stage(uint32_t layer_idx) const noexcept;

#ifdef __OBJC__
    // Dynamic Metal working set query (486.40 GiB live on M5 Ultra / 480.0 GiB fallback)
    static uint64_t query_recommended_max_working_set_bytes(id<MTLDevice> dev = nil) noexcept;

    // Optional shared-device init overload for Pillar 1 runtime injection (falls back to default device if nil)
    bool init_with_device(const StatePoolConfig& cfg, id<MTLDevice> shared_device, std::string* err_out = nullptr);

    // S2-M3 FIX: Atomic lazy KV slab growth with external ResidencyArena commit & full rollback on failure!
    using ExternalKvSlabCommitCallback = std::function<bool(
        const std::vector<id<MTLBuffer>>& kv_slabs,
        const std::vector<id<MTLBuffer>>& idx_slabs,
        std::string& error_out)>;
    bool grow_lazy_kv_slab_with_external_residency(
        const ExternalKvSlabCommitCallback& commit_cb,
        std::string* err_out = nullptr);

    // NP-10: Atomic 32 <-> 256 resize updating Set 22' (Idx + StatePool) and Set 24 (Scratch)
    // before old buffers are released (zero GPU UAF!).
    using ExternalStateResizeCommitCallback = std::function<bool(
        const std::vector<id<MTLBuffer>>& new_state_pool_bufs,
        const std::vector<id<MTLBuffer>>& new_scratch_bufs,
        std::string& error_out)>;
    bool resize_max_slots_with_external_residency(
        uint32_t target_slots,
        const ExternalStateResizeCommitCallback& commit_cb,
        std::string* err_out = nullptr);

    id<MTLDevice>       device() const noexcept;
    id<MTLBuffer>       abi_buffer() const noexcept;
    id<MTLBuffer>       win_ring_buffer() const noexcept;
    id<MTLBuffer>       page_table_buffer() const noexcept;
    id<MTLBuffer>       slot_pos_buffer() const noexcept;
    id<MTLBuffer>       engram_hist_buffer() const noexcept;
    id<MTLBuffer>       partial_kv_buffer() const noexcept;
    id<MTLBuffer>       partial_gate_buffer() const noexcept;
    id<MTLBuffer>       topk_idx_buffer() const noexcept;
    id<MTLBuffer>       part_o_buffer() const noexcept;
    id<MTLBuffer>       part_m_buffer() const noexcept;
    id<MTLBuffer>       part_l_buffer() const noexcept;
    id<MTLResidencySet> state_pool_residency_set() const noexcept;
    id<MTLResidencySet> kv_pool_residency_set() const noexcept;   // Slab 0 convenience accessor
    id<MTLResidencySet> idx_pool_residency_set() const noexcept;  // Slab 0 convenience accessor
    id<MTLResidencySet> scratch_residency_set() const noexcept;
    std::vector<id<MTLResidencySet>> kv_slab_residency_sets() const;  // 1 MTLResidencySet per KV slab
    std::vector<id<MTLResidencySet>> idx_slab_residency_sets() const; // 1 MTLResidencySet per Idx slab

    // Raw Metal buffer vectors for direct registration inside P1 ResidencyArena Sets 20..24
    // (ZERO duplicate residency sets when create_private_residency_sets == false!).
    std::vector<id<MTLBuffer>> state_pool_buffers() const;
    std::vector<id<MTLBuffer>> kv_slab_buffers() const;
    std::vector<id<MTLBuffer>> kv_slab_group0_buffers() const; // Design B Set 20: KV slabs 0..2 (<= 13.50 GiB)
    std::vector<id<MTLBuffer>> kv_slab_group1_buffers() const; // Design B Set 21: KV slabs 3..4 (<=  9.00 GiB)
    std::vector<id<MTLBuffer>> idx_slab_buffers() const;
    std::vector<id<MTLBuffer>> scratch_buffers() const;

    // Attach/detach ALL Pillar 2 residency sets (StatePool + per-slab KV/Idx + Scratch) to an external MTL4CommandQueue
    bool attach_to_queue(id<MTL4CommandQueue> queue, std::string* err_out = nullptr);
    void detach_from_queue(id<MTL4CommandQueue> queue);

    // Driver-safe <= 2 GiB chunked copy & fill helpers (macOS 27.2.1 >4 GiB bug guard)
    static void encode_chunked_copy_m4(id<MTL4ComputeCommandEncoder> enc,
                                       id<MTLBuffer> src, uint64_t src_off,
                                       id<MTLBuffer> dst, uint64_t dst_off,
                                       uint64_t total_bytes);
    static void encode_chunked_fill_m3(id<MTLBlitCommandEncoder> blit,
                                       id<MTLBuffer> dst, uint64_t dst_off,
                                       uint64_t total_bytes, uint8_t value);
#endif

private:
    struct Impl;
    Impl* impl_;
};

} // namespace omlx::v41

#endif // !__METAL_VERSION__
