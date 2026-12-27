// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P6 (v3 Final Binding Spec):
//   - Canonical ascending-tag u32-length-prefixed TLV HashVersion=2 (ARMv8 CC_SHA256)
//   - Immutable append-only refcounted TokenSlab (shared with UP7-P1, zero in-place realloc)
//   - Bounded LRU/TTL/RAM SessionHashCursorCache (slab lineage hit ~0.010 ms / memcmp fallback)
//   - Slab-indexed PrefixNodePool (never freed) + 128 B-aligned 64-shard atomic SeqLock
//     + pure-C++ noexcept Hazard Pointers (Michael 2004, H=1) — ZERO std::shared_mutex!
//   - Mandatory strict ascending shard-ID lock order (AB-BA deadlock impossible)
//   - O(1) leaf-first expected-return eviction tracking
//   - V41BoundaryMeta (64 B) & V41ExactUndoHeader (64 B) + 33,432 B N->N-1 single-row undo sidecar
//   - UnifiedPinAccountant (5/6/7-slab 24/29/34 table, staging vs resident split, r_head deficit)

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__) && __has_include(<os/lock.h>)
#include <os/lock.h>
#define OMLX_HAS_OS_UNFAIR_LOCK 1
#else
#define OMLX_HAS_OS_UNFAIR_LOCK 0
#endif

namespace omlx::prefix_index {

// ============================================================================
// Constants
// ============================================================================

inline constexpr uint16_t kHashVersionV2 = 2u;
inline constexpr uint16_t kHashV2FieldCount = 17u;
inline constexpr size_t kSha256Bytes = 32u;
inline constexpr size_t kPrefixShards = 64u;
inline constexpr size_t kCacheLineBytes = 128u; // Apple M5 Ultra L1 cache line
inline constexpr uint64_t kInvalidNodeHandle = 0ULL;
inline constexpr size_t kTokenSlabChunkTokens = 8192u;
inline constexpr uint32_t kDefaultMaxHpThreads = 128u;

// HashVersion=2 canonical domain separators
inline constexpr const char* kDomainBlkV2 = "omlx-v41-blk-v2";
inline constexpr const char* kDomainMtpV2 = "omlx-v41-mtp-v2";
inline constexpr const char* kDomainExactTermV2 = "omlx-v41-exact-term-v2";
inline constexpr const char* kDomainExactSplitV2 = "omlx-v41-exact-split-v2";

// HashVersion=2 flag bits
inline constexpr uint16_t kHashFlagExactTerminal = (1u << 0);
inline constexpr uint16_t kHashFlagExactSplit    = (1u << 1);
inline constexpr uint16_t kHashFlagHasImageMask  = (1u << 2);
inline constexpr uint16_t kHashFlagHasParent     = (1u << 3);
inline constexpr uint16_t kHashFlagMtpDomain     = (1u << 4);
inline constexpr uint16_t kHashFlagCommittedOnly = (1u << 5);
inline constexpr uint16_t kHashFlagTailTerminal  = (1u << 6);

// V4.1 SWA / Exact N->N-1 Undo binary contract (RT2-D4 w01.md 4.1 verbatim)
inline constexpr uint32_t kV41WinRingSnapMagic = 0x52573456u; // "V4WR"
inline constexpr uint32_t kV41ExactUndoMagic   = 0x554E3456u; // "V4NU"
inline constexpr uint16_t kV41SwaSchemaVer     = 1u;

inline constexpr uint32_t kV41NumLayers        = 40u;
inline constexpr uint32_t kV41WinSize          = 128u;
inline constexpr uint32_t kV41WinRowBytes      = 528u;   // 512 B FP8 + 16 B UE8M0
inline constexpr uint32_t kV41EvictedRowBytes  = kV41NumLayers * kV41WinRowBytes; // 21,120 B
inline constexpr uint32_t kV41OddPartialBytes  = 12288u; // 2 * (3 * 1 * 512 * 4)
inline constexpr uint32_t kV41EngramHistBytes  = 24u;    // int64_t[3]
inline constexpr uint32_t kV41MaxUndoPayloadBytes = kV41EvictedRowBytes + kV41OddPartialBytes; // 33,408 B
inline constexpr uint32_t kV41MaxLogicalUndoBytes = kV41MaxUndoPayloadBytes + kV41EngramHistBytes; // 33,432 B
inline constexpr uint32_t kV41FullWinRingBytes = kV41NumLayers * kV41WinSize * kV41WinRowBytes; // 2,703,360 B
inline constexpr uint32_t kV41FullOddTipBytes  = kV41FullWinRingBytes + kV41OddPartialBytes + kV41EngramHistBytes; // 2,715,672 B

inline constexpr uint16_t kBndFlagHasWinRing     = (1u << 0);
inline constexpr uint16_t kBndFlagHasOddPartials = (1u << 1);
inline constexpr uint16_t kBndFlagHasEngramHist  = (1u << 2);
inline constexpr uint16_t kBndFlagHasUndoNMinus1 = (1u << 3);
inline constexpr uint16_t kBndFlagVlmImageMask   = (1u << 4);
inline constexpr uint16_t kBndFlagCommittedOnly  = (1u << 5);

inline constexpr uint16_t kUndoFlagHasEvictedRow  = (1u << 0);
inline constexpr uint16_t kUndoFlagHasOddPartials = (1u << 1);

// Unified slab/page geometry (DeepSeek-V4.1)
inline constexpr uint32_t kPagesPerSlab            = 131072u; // 2^17 paired pages
inline constexpr uint32_t kOneMillionPairedPages   = 20480u;  // 3*4096 + 8192
inline constexpr uint32_t kDecodeLease2048Pages    = 40u;     // 3*8 + 16
inline constexpr uint32_t kFrozenCommittingPages   = 65536u;  // 2.78125 GiB exact
inline constexpr uint32_t kUnifiedPinWatermarkPct  = 85u;
inline constexpr uint64_t kPairedPageBytes         = 45568ULL; // 36,864 KV + 8,704 Idx

// ============================================================================
// Binary SWA Boundary & N->N-1 Exact Undo Headers (64 B each, little-endian)
// ============================================================================

struct alignas(64) V41BoundaryMeta {
    uint32_t magic = kV41WinRingSnapMagic;
    uint16_t schema_ver = kV41SwaSchemaVer;
    uint16_t flags = 0u;
    uint32_t token_count = 0u;
    uint16_t win_len = 0u;
    uint16_t reserved_u16 = 0u;
    int64_t  engram_hist[3] = {-1, -1, -1};
    uint64_t win_ring_seg_off = 0ULL;
    uint64_t undo_seg_off = 0ULL;
    uint32_t win_ring_crc32c = 0u;
    uint32_t meta_crc32c = 0u;
};
static_assert(sizeof(V41BoundaryMeta) == 64u, "V41BoundaryMeta must be exactly 64 bytes");

struct alignas(64) V41ExactUndoHeader {
    uint32_t magic = kV41ExactUndoMagic;
    uint16_t schema_ver = kV41SwaSchemaVer;
    uint16_t flags = 0u;
    uint32_t source_token_count = 0u;
    uint32_t target_token_count = 0u;
    uint32_t evicted_abs_pos = 0xFFFFFFFFu;
    uint32_t evicted_ring_slot = 0xFFFFFFFFu;
    int64_t  engram_hist_nm1[3] = {-1, -1, -1};
    uint32_t payload_bytes = 0u;
    uint32_t payload_crc32c = 0u;
    uint32_t reserved_u32 = 0u;
    uint32_t hdr_crc32c = 0u;
};
static_assert(sizeof(V41ExactUndoHeader) == 64u, "V41ExactUndoHeader must be exactly 64 bytes");

struct ExactUndoPlan {
    bool valid = false;
    uint32_t n = 0u;
    uint32_t tip = 0u;
    bool tip_is_odd = false;
    uint32_t tip_win_len = 0u;
    uint32_t partials_bytes = 0u;
    uint32_t evicted_bytes = 0u;
    uint32_t evicted_abs_pos = 0xFFFFFFFFu;
    uint32_t evicted_ring_slot = 0xFFFFFFFFu;
    uint32_t logical_undo_bytes = 0u; // payload + 24 B engram_hist_nm1
    uint32_t wire_total_bytes = 0u;   // 64 B header + payload
    uint32_t r2_rows = 0u;
    uint32_t r1_rows = 0u;
    uint32_t trailing_r2_page = 0u;
    uint32_t trailing_r1_page = 0u;
    bool needs_partial_cow = false;
    bool is_vllm69253_boundary = false;
};

struct DecodedExactUndo {
    bool ok = false;
    std::string error;
    V41ExactUndoHeader header{};
    std::vector<uint8_t> evicted_row_bytes; // 0 or 21,120 B
    std::vector<uint8_t> odd_partials_bytes; // 0 or 12,288 B
};

// ============================================================================
// Primitives: SHA-256 (ARMv8 CC_SHA256 on Apple) & CRC32C (Castagnoli)
// ============================================================================

using Digest256 = std::array<uint8_t, kSha256Bytes>;

Digest256 sha256_bytes(const uint8_t* data, size_t len) noexcept;
uint32_t crc32c(const uint8_t* data, size_t len, uint32_t seed = 0u) noexcept;

// ============================================================================
// Canonical Ascending-Tag u32-Length-Prefixed TLV HashVersion=2
// ============================================================================

struct RopeScalingParams {
    double   rope_theta = 10000.0;
    double   compress_rope_theta = 10000.0;
    uint32_t original_seq_len = 0u;
    double   rope_factor = 1.0;
    double   beta_fast = 32.0;
    double   beta_slow = 1.0;
    uint32_t max_seq_len = 0u;
};

struct ExtraKeyRange {
    uint32_t start = 0u;
    std::vector<uint8_t> canonical_keys_bytes;
};

struct HashV2Context {
    std::string domain_sep = kDomainBlkV2;
    uint16_t flags = kHashFlagCommittedOnly;
    std::string tenant_id;
    std::string model_name;
    std::string model_revision;
    Digest256 weight_fingerprint{};
    Digest256 tokenizer_sha256{};
    std::string kv_quant_format;
    std::string numerics;
    std::string lora_sig;
    std::string cache_layout_id;
    RopeScalingParams rope{};
    uint32_t swa_window_size = kV41WinSize;
    uint32_t block_size = 8192u;
    bool has_image_mask = false;
    Digest256 vision_feature_hash{};
    Digest256 image_mask_digest{};
    std::string quant_mode;
};

// Encodes all 17 canonical ascending-tag TLV fields into exact wire bytes.
// Throws std::invalid_argument if extra_key_ranges is not sorted ascending by start.
std::vector<uint8_t> encode_hash_v2_tlv(
    const HashV2Context& ctx,
    const uint8_t* parent_hash_ptr,
    size_t parent_hash_len,
    const uint32_t* token_ids_ptr,
    size_t token_count,
    const std::vector<ExtraKeyRange>& extra_key_ranges);

Digest256 compute_hash_v2(
    const HashV2Context& ctx,
    const uint8_t* parent_hash_ptr,
    size_t parent_hash_len,
    const uint32_t* token_ids_ptr,
    size_t token_count,
    const std::vector<ExtraKeyRange>& extra_key_ranges);

Digest256 compute_hash_v2_context_digest(const HashV2Context& ctx);

// ============================================================================
// Exact N->N-1 Undo Sidecar Encoding & Verification
// ============================================================================

ExactUndoPlan compute_exact_undo_plan(uint32_t n, uint32_t block_size = 8192u) noexcept;

V41BoundaryMeta finalize_boundary_meta(V41BoundaryMeta meta) noexcept;
bool verify_boundary_meta(const V41BoundaryMeta& meta) noexcept;

std::vector<uint8_t> encode_exact_undo_nm1(
    uint32_t source_n,
    const std::array<int64_t, 3>& engram_hist_nm1,
    const uint8_t* evicted_row_ptr,
    size_t evicted_row_len,
    const uint8_t* odd_partials_ptr,
    size_t odd_partials_len);

DecodedExactUndo decode_and_verify_exact_undo_nm1(
    const uint8_t* buf,
    size_t buf_len) noexcept;

// ============================================================================
// Immutable Append-Only Refcounted TokenSlab (shared with UP7-P1)
// Zero realloc / zero in-place mutation of [0, sealed_len).
// ============================================================================

class TokenSlab {
public:
    TokenSlab(uint64_t slab_id, uint64_t slab_gen, uint32_t capacity_tokens);
    ~TokenSlab();

    TokenSlab(const TokenSlab&) = delete;
    TokenSlab& operator=(const TokenSlab&) = delete;

    uint64_t slab_id() const noexcept { return slab_id_; }
    uint64_t slab_gen() const noexcept { return slab_gen_; }
    uint32_t capacity() const noexcept { return capacity_; }
    uint32_t sealed_len() const noexcept { return sealed_len_.load(std::memory_order_acquire); }

    // Single-writer append into [sealed_len, sealed_len + count), then release-publish sealed_len.
    // Returns false if count exceeds remaining capacity.
    bool append_tokens(const uint32_t* tokens, size_t count) noexcept;

    // Reads token at index < sealed_len. Returns false if out of bounds.
    bool read_token(uint32_t index, uint32_t& out) const noexcept;

    // Copies [offset, offset + count) <= sealed_len into dst.
    bool copy_range(uint32_t offset, uint32_t count, uint32_t* dst) const noexcept;

    // Compares [0, len) against external buffer using std::memcmp per 8,192-tok chunk.
    bool equals_prefix(const uint32_t* other, uint32_t len) const noexcept;

    size_t allocated_bytes() const noexcept;

private:
    uint64_t slab_id_;
    uint64_t slab_gen_;
    uint32_t capacity_;
    uint32_t num_chunks_;
    std::unique_ptr<std::atomic<uint32_t*>[]> chunks_;
    std::atomic<uint32_t> sealed_len_{0u};
    std::mutex writer_mu_;
};

// ============================================================================
// Bounded LRU/TTL/RAM SessionHashCursorCache
// ============================================================================

enum class CursorHitKind : uint8_t {
    kColdMiss = 0,
    kSlabLineageHit = 1, // Skips memcmp (~0.010 ms)
    kMemcmpReuseHit = 2, // Fresh unshared slab matched via memcmp (~0.316 ms cold)
};

struct CursorAdvanceResult {
    CursorHitKind hit_kind = CursorHitKind::kColdMiss;
    uint32_t reused_tokens = 0u;
    uint32_t hashed_tokens = 0u;
    std::vector<Digest256> block_hashes;
    bool did_memcmp = false;
};

struct CursorCacheStats {
    uint64_t slab_lineage_hits = 0ULL;
    uint64_t memcmp_reuse_hits = 0ULL;
    uint64_t cold_misses = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t truncations = 0ULL;
    size_t entry_count = 0u;
    size_t bytes_used = 0u;
    size_t max_ram_bytes = 0u;
    size_t max_entries = 0u;
    uint64_t ttl_ns = 0ULL;
};

class SessionHashCursorCache {
public:
    SessionHashCursorCache(
        size_t max_ram_bytes = 1024ULL * 1024ULL * 1024ULL,
        size_t max_entries = 1024u,
        uint64_t ttl_ns = 300ULL * 1000000000ULL);
    ~SessionHashCursorCache() = default;

    SessionHashCursorCache(const SessionHashCursorCache&) = delete;
    SessionHashCursorCache& operator=(const SessionHashCursorCache&) = delete;

    CursorAdvanceResult advance_from_slab(
        const std::string& session_id,
        const std::shared_ptr<TokenSlab>& slab,
        const HashV2Context& ctx,
        uint32_t token_count,
        const std::vector<ExtraKeyRange>& extra_key_ranges,
        uint64_t now_ns);

    CursorAdvanceResult advance_from_tokens(
        const std::string& session_id,
        const uint32_t* tokens,
        size_t token_count,
        const HashV2Context& ctx,
        const std::vector<ExtraKeyRange>& extra_key_ranges,
        uint64_t now_ns);

    // vllm#61160: truncate block_hashes and cursor position after rewind/abort/peel.
    bool truncate_to_tokens(const std::string& session_id, uint32_t kept_tokens, uint32_t block_size);

    // vllm#53912: publish strictly up to committed slot_pos (never speculative drafts).
    std::vector<Digest256> publish_committed(
        const std::string& session_id,
        int64_t committed_slot_pos,
        uint32_t block_size);

    void remove_session(const std::string& session_id);
    size_t evict_expired(uint64_t now_ns);
    void clear();
    CursorCacheStats stats() const;

private:
    struct Entry {
        std::string session_id;
        std::shared_ptr<TokenSlab> slab;
        uint64_t slab_id = 0ULL;
        uint64_t slab_gen = 0ULL;
        Digest256 ctx_digest{};
        uint32_t block_size = 8192u;
        uint32_t hashed_len = 0u;
        int64_t committed_slot_pos = -1;
        std::vector<Digest256> block_hashes;
        uint64_t last_access_ns = 0ULL;
        size_t approx_bytes = 0u;
        Entry* prev = nullptr;
        Entry* next = nullptr;
    };

    void unlink_locked(Entry* e) noexcept;
    void push_mru_locked(Entry* e) noexcept;
    void evict_until_budget_locked(uint64_t now_ns);
    static size_t compute_entry_bytes(const Entry& e) noexcept;

    mutable std::mutex mu_;
    size_t max_ram_bytes_;
    size_t max_entries_;
    uint64_t ttl_ns_;
    size_t bytes_used_ = 0u;
    std::unordered_map<std::string, std::unique_ptr<Entry>> entries_;
    Entry* lru_head_ = nullptr; // oldest
    Entry* lru_tail_ = nullptr; // newest
    CursorCacheStats stats_{};
};

// ============================================================================
// Pure-C++ noexcept Hazard Pointers (Michael 2004, H=1 slot per thread)
// Used for lock-free bounded-memory reclamation of resized shard BucketTables.
// ============================================================================

class HazardPointerDomain {
public:
    explicit HazardPointerDomain(size_t retire_threshold = 64u);
    ~HazardPointerDomain();

    HazardPointerDomain(const HazardPointerDomain&) = delete;
    HazardPointerDomain& operator=(const HazardPointerDomain&) = delete;

    // Thread-local slot registration (returns slot index in [0, kDefaultMaxHpThreads)).
    int acquire_thread_slot() noexcept;
    // Cached per-(thread, domain) HP slot; auto-released cleanly on thread exit.
    // Safe across multiple HazardPointerDomain instances and domain destruction.
    // Sets is_cached_out=true if TLS owns release; false means caller must release.
    int acquire_or_get_tls_slot(bool& is_cached_out) noexcept;
    void release_thread_slot(int slot) noexcept;

    void protect(int slot, void* ptr) noexcept;
    void clear(int slot) noexcept;

    // Retires ptr with custom deleter; reclaims everything not protected by any HP slot.
    void retire(void* ptr, void (*deleter)(void*)) noexcept;

    // Forces reclamation scan; returns count remaining protected.
    size_t scan() noexcept;
    size_t retired_pending() const noexcept;
    uint64_t reclaimed_total() const noexcept { return reclaimed_total_.load(std::memory_order_acquire); }

    struct alignas(kCacheLineBytes) Slot {
        std::atomic<bool> in_use{false};
        std::atomic<void*> ptr{nullptr};
    };
    struct SlotTable {
        std::array<Slot, kDefaultMaxHpThreads> slots{};
        std::atomic<bool> alive{true};
    };

private:
    struct RetiredItem {
        void* ptr;
        void (*deleter)(void*);
    };

    uint64_t domain_id_;
    std::shared_ptr<SlotTable> slot_table_;
    size_t retire_threshold_;
    mutable std::mutex retire_mu_;
    std::vector<RetiredItem> retired_;
    std::atomic<uint64_t> reclaimed_total_{0ULL};
};

// ============================================================================
// Slab-Indexed PrefixNodePool + 128 B-Aligned 64-Shard Atomic SeqLock
// + Strict Ascending Shard-ID Lock Order + O(1) Leaf-First Eviction
// ZERO std::shared_mutex! ZERO pthread_rwlock_t!
// ============================================================================

inline constexpr uint8_t kNodeFlagCommitted  = (1u << 0);
inline constexpr uint8_t kNodeFlagPinned     = (1u << 1);
inline constexpr uint8_t kNodeFlagSharedTail = (1u << 2);

struct PrefixLookupResult {
    bool found = false;
    uint64_t handle = kInvalidNodeHandle;
    uint64_t parent_handle = kInvalidNodeHandle;
    uint32_t block_id = 0u;
    uint32_t token_count = 0u;
    uint32_t prefix_len = 0u;
    uint32_t ref_count = 0u;
    uint32_t child_count = 0u;
    uint32_t gen = 0u;
    uint8_t flags = 0u;
};

struct PrefixIndexStats {
    size_t live_nodes = 0u;
    size_t leaf_evictable_count = 0u;
    size_t pool_allocated_slots = 0u;
    uint64_t lookups = 0ULL;
    uint64_t hits = 0ULL;
    uint64_t inserts = 0ULL;
    uint64_t evictions = 0ULL;
    uint64_t hp_reclaimed_tables = 0ULL;
    size_t hp_pending_tables = 0u;
};

class PrefixIndex {
public:
    static constexpr uint32_t kPoolChunkNodes = 4096u;
    static constexpr uint32_t kMaxPoolChunks = 256u; // 1,048,576 max nodes (never freed!)
    static constexpr size_t kInitialShardBuckets = 64u;

    PrefixIndex();
    ~PrefixIndex();

    PrefixIndex(const PrefixIndex&) = delete;
    PrefixIndex& operator=(const PrefixIndex&) = delete;

    // Deterministic shard ID from first 8 bytes of SHA-256 block hash.
    static uint32_t shard_for_hash(const Digest256& hash) noexcept;

    // Lock-free atomic SeqLock + Hazard-Pointer-protected lookup (noexcept, zero std::shared_mutex).
    PrefixLookupResult lookup(const Digest256& hash) const noexcept;

    // Inserts or updates node metadata; updates parent's child_count using strict ascending shard order.
    uint64_t insert(
        const Digest256& hash,
        uint64_t parent_handle,
        uint32_t block_id,
        uint32_t token_count,
        uint32_t prefix_len,
        uint64_t byte_size,
        uint8_t flags = kNodeFlagCommitted,
        uint64_t now_ns = 0ULL);

    bool touch(const Digest256& hash, uint64_t now_ns = 0ULL) noexcept;
    bool set_ref_count(const Digest256& hash, uint32_t ref_count) noexcept;
    bool set_pinned(const Digest256& hash, bool pinned) noexcept;

    // Removes a leaf node (child_count == 0 && ref_count == 0 && !pinned); returns false otherwise.
    bool remove_leaf(const Digest256& hash);

    // Removes a specific node (force-used for corruption isolation / wholesale clear).
    bool remove_force(const Digest256& hash);

    // O(1) leaf-first expected-return eviction candidate selection & optional removal.
    std::optional<Digest256> pop_leaf_eviction_candidate();

    void clear();
    PrefixIndexStats stats() const noexcept;

    // Exposes HP domain metrics for tests & diagnostics.
    HazardPointerDomain& hp_domain() noexcept { return hp_domain_; }

private:
    // Atomic-word node slot inside non-freeing slab pool (100% race-free under SeqLock + TSan).
    struct NodeSlot {
        std::atomic<uint64_t> hash_w[4]{};
        std::atomic<uint64_t> parent_handle{kInvalidNodeHandle};
        std::atomic<uint64_t> last_access_ns{0ULL};
        std::atomic<uint64_t> byte_size{1ULL};
        std::atomic<uint64_t> hit_count{0ULL};
        std::atomic<uint32_t> block_id{0u};
        std::atomic<uint32_t> token_count{0u};
        std::atomic<uint32_t> prefix_len{0u};
        std::atomic<uint32_t> ref_count{0u};
        std::atomic<uint32_t> child_count{0u};
        std::atomic<uint32_t> gen{1u};
        std::atomic<uint32_t> shard_id{0u};
        std::atomic<uint8_t>  flags{0u};
        std::atomic<uint8_t>  alive{0u};

        // Leaf eviction intrusive doubly-linked list (guarded strictly by evict_mu_).
        uint32_t evict_prev = UINT32_MAX;
        uint32_t evict_next = UINT32_MAX;
        bool in_evict_list = false;
    };

    struct BucketTable {
        size_t capacity = 0u;
        size_t mask = 0u;
        // Open-addressed table storing packed NodeHandle (0 = empty, kTombstone = erased).
        std::unique_ptr<std::atomic<uint64_t>[]> slots;
    };

    struct alignas(kCacheLineBytes) Shard {
#if OMLX_HAS_OS_UNFAIR_LOCK
        mutable os_unfair_lock wmu = OS_UNFAIR_LOCK_INIT;
#else
        mutable std::atomic<uint32_t> wmu{0u};
#endif
        std::atomic<uint64_t> seq{0ULL};
        std::atomic<BucketTable*> table{nullptr};
        size_t live_count = 0u;
        size_t tombstone_count = 0u;

        void lock_write() const noexcept;
        void unlock_write() const noexcept;
    };

    static inline constexpr uint64_t kTombstoneHandle = UINT64_MAX;
    static uint64_t pack_handle(uint32_t idx, uint32_t gen) noexcept {
        return (uint64_t(gen) << 32) | uint64_t(idx);
    }
    static uint32_t handle_idx(uint64_t h) noexcept { return static_cast<uint32_t>(h & 0xFFFFFFFFULL); }
    static uint32_t handle_gen(uint64_t h) noexcept { return static_cast<uint32_t>(h >> 32); }

    NodeSlot* get_slot(uint32_t idx) const noexcept;
    uint32_t alloc_slot_idx();
    void recycle_slot_idx(uint32_t idx);

    void lock_two_shards_ascending(uint32_t s1, uint32_t s2, uint32_t& lo_out, uint32_t& hi_out) const noexcept;
    void unlock_two_shards(uint32_t lo, uint32_t hi) const noexcept;

    uint64_t shard_find_locked(uint32_t s, const Digest256& hash) const noexcept;
    void shard_insert_locked(uint32_t s, const Digest256& hash, uint64_t handle);
    bool shard_erase_locked(uint32_t s, const Digest256& hash, uint64_t handle) noexcept;
    void shard_rehash_locked(uint32_t s, size_t new_cap);

    void evict_list_update_locked(uint32_t idx, bool eligible) noexcept;
    void evict_list_sync(uint32_t idx) noexcept;
    static bool digest_matches_slot(const NodeSlot& slot, const Digest256& hash) noexcept;
    static Digest256 read_slot_digest(const NodeSlot& slot) noexcept;
    static void delete_bucket_table(void* ptr) noexcept;

    mutable HazardPointerDomain hp_domain_{64u};
    std::array<Shard, kPrefixShards> shards_{};

    // Non-freeing chunked slab pool (pointers never invalidated during PrefixIndex lifetime).
    mutable std::mutex pool_mu_;
    std::array<std::atomic<NodeSlot*>, kMaxPoolChunks> chunks_{};
    uint32_t next_fresh_idx_ = 1u; // reserve 0 so valid handle != 0 even if gen==0
    std::vector<uint32_t> free_indices_;
    std::atomic<uint32_t> allocated_slots_{0u};
    std::atomic<size_t> live_nodes_{0u};

    // Leaf lock strictly ordered AFTER shard locks in lock DAG.
    mutable std::mutex evict_mu_;
    uint32_t evict_head_ = UINT32_MAX;
    uint32_t evict_tail_ = UINT32_MAX;
    size_t evict_count_ = 0u;

    mutable std::atomic<uint64_t> lookups_{0ULL};
    mutable std::atomic<uint64_t> hits_{0ULL};
    std::atomic<uint64_t> inserts_{0ULL};
    std::atomic<uint64_t> evictions_{0ULL};
};

// ============================================================================
// Unified Hierarchical Pin Accountant (sglang#59107, sglang#56396)
// Exact 5/6/7-slab table (24 / 29 / 34 disjoint 1M) + monotonic r_head deficit
// ============================================================================

struct SlabCapacitySpec {
    uint32_t slabs = 5u;
    uint32_t total_pages = 0u;
    double   total_gib = 0.0;
    uint32_t wm90_pages = 0u;
    uint32_t wm90_max_1m = 0u;
    uint32_t unified85_pages = 0u;
    uint32_t unified85_max_1m = 0u;
    uint32_t post_frozen_pages = 0u;
    uint32_t post_frozen_max_1m = 0u;
    double   min_cow_pct_for_32x1m = 0.0; // Includes 32 * 40 = 1,280 decode lease pages!
};

SlabCapacitySpec compute_slab_capacity_spec(uint32_t slabs);

struct PinAccountantSnapshot {
    uint32_t max_slabs = 5u;
    uint32_t total_pages = 0u;
    uint32_t unified_cap_pages = 0u;
    uint32_t staging_quota_pages = 0u;
    uint32_t resident_quota_pages = 0u;
    uint32_t staging_used_pages = 0u;
    uint32_t resident_used_pages = 0u;
    uint32_t head_deficit_reserved_pages = 0u;
    uint32_t head_skip_count = 0u;
    uint64_t head_req_id = 0ULL;
    bool     head_reservation_active = false;
    uint32_t max_prefetch_head_reqs = 2u;
};

struct HeadAdmissionDecision {
    bool allow_admit = false;
    bool should_preempt_victim = false;
    bool shed_head = false;
    uint32_t deficit_pages = 0u;
    std::string reason;
};

class UnifiedPinAccountant {
public:
    UnifiedPinAccountant(
        uint32_t max_slabs = 5u,
        uint32_t staging_quota_pages = kFrozenCommittingPages,
        uint32_t max_prefetch_head_reqs = 2u,
        uint32_t max_head_skips = 4u,
        uint64_t reserve_after_ns = 50ULL * 1000000ULL,
        uint64_t max_defer_ns = 5000ULL * 1000000ULL);

    void set_max_slabs(uint32_t max_slabs);

    bool reserve_staging(uint32_t pages);
    void release_staging(uint32_t pages);
    bool reserve_resident(uint32_t pages);
    void release_resident(uint32_t pages);

    // sglang#56396: gate wait-queue prefetch strictly to 1..2 head requests where whole request fits.
    bool allow_wait_prefetch(uint32_t wait_index, uint32_t request_pages) const;
    bool whole_request_fits(uint32_t request_pages) const;

    // Monotonic r_head deficit reservation + T_max_defer_ms preemption fallback.
    HeadAdmissionDecision evaluate_head(
        uint64_t head_req_id,
        uint32_t head_need_pages,
        uint64_t wait_elapsed_ns,
        bool has_preemptible_victim);

    bool allow_backfill(uint32_t backfill_need_pages);
    void clear_head_reservation(uint64_t req_id);

    PinAccountantSnapshot snapshot() const;

private:
    void recompute_quotas_locked();

    mutable std::mutex mu_;
    uint32_t max_slabs_ = 5u;
    uint32_t total_pages_ = 0u;
    uint32_t unified_cap_pages_ = 0u;
    uint32_t staging_quota_pages_ = kFrozenCommittingPages;
    uint32_t resident_quota_pages_ = 0u;
    uint32_t staging_used_pages_ = 0u;
    uint32_t resident_used_pages_ = 0u;
    uint32_t max_prefetch_head_reqs_ = 2u;
    uint32_t max_head_skips_ = 4u;
    uint64_t reserve_after_ns_ = 50ULL * 1000000ULL;
    uint64_t max_defer_ns_ = 5000ULL * 1000000ULL;

    uint64_t head_req_id_ = 0ULL;
    uint32_t head_need_pages_cached_ = 0u;
    uint32_t head_deficit_reserved_pages_ = 0u;
    uint32_t head_skip_count_ = 0u;
    bool     head_reservation_active_ = false;
};

} // namespace omlx::prefix_index
