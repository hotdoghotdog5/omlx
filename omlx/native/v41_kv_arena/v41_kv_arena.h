// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P8: Native C++20 V41KvArena engine.
//  - Preallocated (F_PREALLOCATE) 1-fd self-describing ring segments
//  - Async F_FULLFSYNC group commit (64 MiB / 75 ms / K=8) on Tier-3
//    QOS_CLASS_BACKGROUND (0x09; NEVER PRIO_DARWIN_BG or IOPOL_SCOPE_THREAD,
//    which wipe pthread QoS to 0x0 on macOS 27.2.1!)
//  - Separated pm_split_swa parallel SWA_SNAPSHOT plane + 33,432 B N->N-1 undo
//  - Dedicated 8T GIL-free POSIX read pool at QOS_CLASS_USER_INITIATED (0x19;
//    NEVER PRIO_DARWIN_BG or IOPOL_SCOPE_THREAD!) issuing >= 2 MiB coalesced
//    F_NOCACHE=1, F_RDAHEAD=0 preads with pipelined 4 MiB-chunk 4-way CRC32CX
//  - Burst-aware 0.25 DWPD token-bucket governor (11.57 MB/s + 64-128 GiB burst, 1.9541x WA)
//  - vllm#53298 REPAIRING_PREFIX + min(confirmed_pos, kept_tokens) rewind coordinator
#pragma once

#include "v41_kv_arena_format.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace omlx::v41_arena {

using Hash256 = std::array<uint8_t, 32>;

struct Hash256Hasher {
    size_t operator()(const Hash256& h) const noexcept {
        uint64_t a = 0;
        uint64_t b = 0;
        std::memcpy(&a, h.data(), 8);
        std::memcpy(&b, h.data() + 8, 8);
        return static_cast<size_t>(a ^ (b * 0x9E3779B97F4A7C15ULL));
    }
};

// RAII 16 KiB-aligned anonymous mmap buffer (matches kStorageMapAnonNoCopy VM contract)
class AlignedNoCopyBuffer {
public:
    AlignedNoCopyBuffer() = default;
    explicit AlignedNoCopyBuffer(size_t bytes);
    ~AlignedNoCopyBuffer();

    AlignedNoCopyBuffer(const AlignedNoCopyBuffer&) = delete;
    AlignedNoCopyBuffer& operator=(const AlignedNoCopyBuffer&) = delete;
    AlignedNoCopyBuffer(AlignedNoCopyBuffer&& other) noexcept;
    AlignedNoCopyBuffer& operator=(AlignedNoCopyBuffer&& other) noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return mapped_size_; }
    bool valid() const noexcept { return ptr_ != nullptr; }
    bool is_16k_aligned() const noexcept { return ptr_ != nullptr && is_16k_aligned_ptr(ptr_); }

private:
    void release() noexcept;
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0u;
    size_t mapped_size_ = 0u;
};

// Low-level POSIX I/O helpers with F_NOCACHE=1, F_RDAHEAD=0, EINTR/short-read loops, EINVAL bounce
bool set_fd_nocache_norahead(int fd, bool enable_nocache);
bool preallocate_fd(int fd, uint64_t capacity_bytes, std::string* err_out = nullptr);
bool sync_fd_durable(int fd, bool opt_in_deferred_fsync, std::string* err_out = nullptr);
ssize_t pread_all_nocache(int fd, uint8_t* dst, size_t len, uint64_t offset, std::string* err_out = nullptr);
ssize_t pwrite_all_nocache(int fd, const uint8_t* src, size_t len, uint64_t offset, std::string* err_out = nullptr);
int64_t count_mincore_resident_pages(const std::string& path);

// Build a canonical V41SegHeader with all HashVersion=2 / SafeKV namespace fields
V41SegHeader make_seg_header(
    uint64_t seg_id,
    uint64_t seg_generation,
    uint64_t capacity_bytes,
    RingClass ring_class,
    uint32_t block_size,
    uint32_t cache_schema_ver,
    uint32_t hash_version,
    uint32_t quant_mode,
    uint32_t numerics_flags,
    const std::array<uint8_t, 4>& layer_ratios,
    const Hash256& weight_sha256,
    const Hash256& quant_mode_sha256,
    const Hash256& lora_sig_sha256,
    const Hash256& tenant_id_sha256,
    const Hash256& cache_layout_sha256,
    uint8_t enc_mode = 0u);

struct RecoveredExtent {
    V41ExtentEntry entry{};
    uint64_t commit_seq = 0u;
    uint64_t seg_generation = 0u;
    uint64_t footer_off = 0u;
};

struct RecoveryResult {
    bool ok = false;
    bool header_valid = false;
    bool truncated = false;
    bool corrupt_rejected = false;
    uint64_t recovered_seg_id = 0u;
    uint64_t recovered_gen = 0u;
    uint64_t recovered_seq = 0u;
    uint64_t valid_end_off = 0u;
    uint64_t commits_recovered = 0u;
    std::vector<RecoveredExtent> extents;
    std::string error;
};

// Segment file creation, append-commit, and tail-scan + chain-back ftruncate() crash recovery FSM
bool create_segment_file(
    const std::string& path,
    const V41SegHeader& hdr,
    bool preallocate,
    bool opt_in_deferred_fsync,
    std::string* err_out = nullptr);

struct RawExtentWrite {
    Hash256 block_hash{};
    PlaneKind plane_kind = PlaneKind::kKvL2;
    uint16_t local_rows = 0u;
    uint32_t cum_token_offset = 0u;
    uint32_t win_start_and_engram = 0u;
    uint8_t flags = 0u;
    uint64_t aux_swa_seg_off = 0u;
    std::vector<uint8_t> payload;
};

struct AppendCommitResult {
    bool ok = false;
    uint64_t commit_seq = 0u;
    uint64_t footer_off = 0u;
    uint64_t new_end_off = 0u;
    uint64_t physical_bytes_written = 0u;
    std::vector<V41ExtentEntry> entries;
    std::string error;
};

AppendCommitResult append_commit_to_segment(
    int fd,
    const V41SegHeader& hdr,
    uint64_t write_cursor,
    uint64_t prev_commit_off,
    uint64_t commit_seq,
    const std::vector<RawExtentWrite>& extents,
    bool opt_in_deferred_fsync,
    bool do_sync);

RecoveryResult recover_segment_fd(int fd, bool verify_payload_crc = true, bool truncate_tail = true);
RecoveryResult recover_segment_file(const std::string& path, bool verify_payload_crc = true, bool truncate_tail = true);

// Burst-aware 0.25 DWPD physical-byte token-bucket governor
struct DwpdStats {
    uint64_t refill_bps = 0u;
    uint64_t burst_bytes = 0u;
    double physical_wa_factor = 0.0;
    uint64_t tokens_available = 0u;
    uint64_t admitted_logical_bytes = 0u;
    uint64_t gc_logical_bytes = 0u;
    uint64_t physical_bytes_debited = 0u;
    uint64_t throttled_events = 0u;
    uint64_t gc_paused_for_reads = 0u;
};

class DwpdGovernor {
public:
    DwpdGovernor(
        uint64_t refill_bps = kDefaultDwpdRefillBps,
        uint64_t burst_bytes = kDefaultDwpdBurstBytes,
        double physical_wa_factor = kDefaultPhysicalWaFactor);

    bool try_consume(uint64_t logical_bytes, bool is_gc, uint32_t active_reads);
    void advance_clock_ms_for_test(uint64_t delta_ms);
    DwpdStats stats() const;

private:
    void refill_locked();

    mutable std::mutex mu_;
    uint64_t refill_bps_;
    uint64_t burst_bytes_;
    double physical_wa_factor_;
    double tokens_;
    uint64_t last_refill_ns_;
    uint64_t synthetic_bonus_ns_ = 0u;
    uint64_t admitted_logical_bytes_ = 0u;
    uint64_t gc_logical_bytes_ = 0u;
    uint64_t physical_bytes_debited_ = 0u;
    uint64_t throttled_events_ = 0u;
    uint64_t gc_paused_for_reads_ = 0u;
};

// vllm#53298 REPAIRING_PREFIX + min(confirmed_pos, kept_tokens) coordinated rewind FSM
enum class RepairState : uint8_t {
    kNormal = 0,
    kRepairingPrefix = 1,
};

struct RewindDecision {
    RepairState state = RepairState::kNormal;
    uint64_t confirmed_pos = 0u;
    uint64_t kept_tokens = 0u;
    uint64_t rewind_target_tokens = 0u;
    Hash256 failed_block_hash{};
    uint64_t last_valid_verified_block = 0u;
    bool has_valid_verified_block = false;
    uint64_t valid_prefix_blocks = 0u;
};

class RepairCoordinator {
public:
    RewindDecision enter_repairing_prefix(
        const std::string& request_id,
        uint64_t confirmed_pos,
        uint64_t kept_tokens,
        const Hash256& failed_block_hash,
        uint64_t last_valid_verified_block,
        bool has_valid_verified_block = false,
        uint64_t valid_prefix_blocks = 0u);
    bool complete_repair(const std::string& request_id);
    RepairState get_state(const std::string& request_id) const;
    bool is_quarantined(const Hash256& block_hash) const;
    uint64_t total_rewinds() const;
    std::vector<RewindDecision> active_repairs() const;

private:
    mutable std::mutex mu_;
    std::unordered_map<std::string, RewindDecision> active_;
    std::unordered_map<Hash256, uint64_t, Hash256Hasher> quarantined_;
    uint64_t total_rewinds_ = 0u;
};

// Dedicated 8T GIL-free POSIX read pool (QOS_CLASS_USER_INITIATED, QoS-only on macOS 27.2.1)
// Pipelined >= 2 MiB NP-11 F_NOCACHE=1, F_RDAHEAD=0 pread + 4-way interleaved CRC32CX.
struct ReadExtentJob {
    int fd = -1;
    uint64_t file_off = 0u;
    uint64_t length = 0u;
    uint32_t expected_crc32c = 0u;
    bool verify_crc = true;
    uint8_t* dst = nullptr;
    Hash256 block_hash{};
    uint64_t block_index = 0u;
};

struct ReadBatchResult {
    bool ok = false;
    uint64_t bytes_read = 0u;
    uint64_t jobs_completed = 0u;
    uint64_t crc_failures = 0u;
    uint64_t io_failures = 0u;
    uint64_t failed_block_index = 0u;
    uint64_t last_valid_verified_block = 0u;
    bool has_valid_verified_block = false;
    uint64_t valid_prefix_blocks = 0u;
    uint64_t chunk_count = 0u;
    uint64_t min_chunk_bytes = 0u;
    Hash256 failed_block_hash{};
    std::vector<uint32_t> computed_crcs;
    std::vector<uint8_t> job_ok;
    std::string error;
};

class V41ReadPool {
public:
    explicit V41ReadPool(size_t num_threads = kReadPoolThreads);
    ~V41ReadPool();

    V41ReadPool(const V41ReadPool&) = delete;
    V41ReadPool& operator=(const V41ReadPool&) = delete;

    ReadBatchResult execute_batch(const std::vector<ReadExtentJob>& jobs);
    uint32_t active_pread_inflight() const noexcept { return active_inflight_.load(std::memory_order_acquire); }
    uint64_t last_min_chunk_bytes() const noexcept { return last_min_chunk_bytes_.load(std::memory_order_acquire); }
    uint64_t last_chunk_count() const noexcept { return last_chunk_count_.load(std::memory_order_acquire); }
    std::vector<uint32_t> worker_qos_classes() const;
    std::vector<int> worker_iopolicies() const;
    size_t num_threads() const noexcept { return threads_.size(); }

private:
    struct ChunkTask {
        size_t job_idx = 0u;
        int fd = -1;
        uint64_t file_off = 0u;
        uint64_t length = 0u;
        uint64_t rel_off = 0u;
        uint8_t* dst = nullptr;
    };

    struct BatchState {
        std::vector<ChunkTask> tasks;
        std::atomic<size_t> next_task{0u};
        std::vector<uint32_t> chunk_crcs;
        std::vector<uint8_t> chunk_ok;
        std::vector<std::string> chunk_errs;
        std::mutex done_mu;
        std::condition_variable done_cv;
        size_t pending_chunks = 0u;
    };

    void worker_loop(size_t worker_id);

    std::atomic<bool> stop_{false};
    std::atomic<uint32_t> active_inflight_{0u};
    std::atomic<uint64_t> last_min_chunk_bytes_{0u};
    std::atomic<uint64_t> last_chunk_count_{0u};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<BatchState>> batch_queue_;
    std::vector<uint32_t> worker_qos_;
    std::vector<int> worker_iopol_;
    std::vector<std::thread> threads_;
};

// SWA snapshot payload (pm_split_swa parallel SWA_SNAPSHOT plane)
struct SwaSnapshotData {
    uint32_t token_count = 0u;
    uint16_t win_len = 0u;
    bool has_odd_partials = false;
    bool has_engram_hist = false;
    bool vlm_image_mask = false;
    std::array<int64_t, 3> engram_hist{0, 0, 0};
    std::vector<uint8_t> win_ring;   // 40 * 128 * 528 = 2,703,360 B (or scaled win_len * 40 * 528)
    std::vector<uint8_t> partials;   // 12,288 B when token_count is odd, else empty
};

// Exact N -> N-1 undo payload (33,432 B worst-case logical undo)
struct UndoNm1Data {
    uint32_t source_token_count = 0u;
    uint32_t target_token_count = 0u;
    bool has_evicted_row = false;
    bool has_odd_partials = false;
    std::array<int64_t, 3> engram_hist_nm1{0, 0, 0};
    std::vector<uint8_t> evicted_row;  // 21,120 B (40 * 528 B) when source_token_count >= 129
    std::vector<uint8_t> odd_partials; // 12,288 B when source_token_count is even (target odd)
};

// Arena configuration
struct V41ArenaConfig {
    std::string dir_path;
    uint64_t segment_capacity_bytes = kDefaultSegCapacityBytes;
    uint32_t block_size = kDefaultBlockSize;
    uint32_t cache_schema_ver = kCacheSchemaVerV6;
    uint32_t hash_version = kHashVersionV2;
    uint32_t quant_mode = 0u;
    uint32_t numerics_flags = 0u;
    std::array<uint8_t, 4> layer_ratios{2u, 2u, 2u, 1u};
    Hash256 weight_sha256{};
    Hash256 quant_mode_sha256{};
    Hash256 lora_sig_sha256{};
    Hash256 tenant_id_sha256{};
    Hash256 cache_layout_sha256{};
    bool preallocate = true;
    // Strictly OFF by default! Enables os.fsync()/F_BARRIERFSYNC only under Track B UP7-TB1.
    bool opt_in_deferred_fsync = false;
    size_t read_pool_threads = kReadPoolThreads;
    size_t group_commit_max_bytes = kGroupCommitMaxBytes;
    uint32_t group_commit_max_age_ms = kGroupCommitMaxAgeMs;
    size_t group_commit_max_tasks = kGroupCommitMaxTasks;
    uint64_t dwpd_refill_bps = kDefaultDwpdRefillBps;
    uint64_t dwpd_burst_bytes = kDefaultDwpdBurstBytes;
    double physical_wa_factor = kDefaultPhysicalWaFactor;
};

struct V41ArenaStats {
    bool open = false;
    bool opt_in_deferred_fsync = false;
    uint64_t segment_count = 0u;
    uint64_t indexed_extents = 0u;
    uint64_t committed_batches = 0u;
    uint64_t sync_barriers_executed = 0u;
    uint64_t fullfsync_barriers_executed = 0u;
    uint64_t bytes_written_logical = 0u;
    uint64_t bytes_written_physical = 0u;
    uint64_t bytes_read = 0u;
    uint64_t crc_failures = 0u;
    uint64_t recovery_truncations = 0u;
    uint64_t recovery_corrupt_rejected = 0u;
    uint64_t recovery_namespace_mismatches = 0u;
    uint64_t tenant_erasures = 0u;
    uint32_t writer_qos_class = 0u;
    int writer_iopolicy = -1;
    std::vector<uint32_t> read_pool_qos_classes;
    std::vector<int> read_pool_iopolicies;
    DwpdStats dwpd;
    uint64_t total_rewinds = 0u;
};

struct ReadBlockResult {
    bool ok = false;
    uint32_t cum_token_offset = 0u;
    uint16_t local_rows = 0u;
    uint8_t plane_kind = 0u;
    uint8_t flags = 0u;
    std::vector<uint8_t> payload;
    RewindDecision rewind;
    std::string error;
};

// High-level 1-fd crash-safe V41KvArena with group-commit writer + 8T read pool + pm_split_swa
class V41KvArena {
public:
    explicit V41KvArena(const V41ArenaConfig& cfg);
    ~V41KvArena();

    V41KvArena(const V41KvArena&) = delete;
    V41KvArena& operator=(const V41KvArena&) = delete;

    // Enqueue a single block extent into the async F_FULLFSYNC group-commit writer
    bool put_extent(
        const Hash256& block_hash,
        PlaneKind plane_kind,
        const uint8_t* data,
        size_t len,
        uint16_t local_rows,
        uint32_t cum_token_offset,
        uint8_t flags = 0u,
        uint32_t win_start_and_engram = 0u,
        const Hash256* tenant_override = nullptr);

    // Enqueue separated pm_split_swa snapshot (fails closed if token_count > 0 && !has_engram_hist!)
    bool put_swa_snapshot(
        const Hash256& block_hash,
        const SwaSnapshotData& snap,
        const Hash256* tenant_override = nullptr);

    // Enqueue exact N -> N-1 single-row undo sidecar (33,432 B worst-case logical undo)
    bool put_undo_nm1(
        const Hash256& block_hash,
        const UndoNm1Data& undo,
        const Hash256* tenant_override = nullptr);

    // Block until all queued writes are durably committed (F_FULLFSYNC by default)
    bool flush(std::string* err_out = nullptr);

    // Lookup & pipelined 8T F_NOCACHE + 4-way CRC32CX read
    bool has_extent(const Hash256& block_hash, PlaneKind plane_kind) const;
    ReadBlockResult get_extent(
        const Hash256& block_hash,
        PlaneKind plane_kind,
        const std::string& request_id = "",
        uint64_t confirmed_pos = 0u,
        uint64_t kept_tokens = 0u);

    std::vector<ReadBlockResult> get_extents_pipelined(
        const std::vector<std::pair<Hash256, PlaneKind>>& keys,
        const std::string& request_id = "",
        uint64_t confirmed_pos = 0u,
        uint64_t kept_tokens = 0u);

    bool get_swa_snapshot(const Hash256& block_hash, SwaSnapshotData& out, std::string* err_out = nullptr);
    bool get_undo_nm1(const Hash256& block_hash, UndoNm1Data& out, std::string* err_out = nullptr);

    // SafeKV per-tenant erasure: drops index entries and unlinks tenant-owned segments
    uint64_t evict_tenant(const Hash256& tenant_id_sha256);

    // Re-scan and recover all segments on disk
    uint64_t recover_all();

    // Coordinated vllm#53298 rewind delegation
    RepairCoordinator& repair_coordinator() noexcept { return repair_; }
    DwpdGovernor& dwpd_governor() noexcept { return dwpd_; }
    V41ReadPool& read_pool() noexcept { return read_pool_; }

    V41ArenaStats stats() const;
    void close();

private:
    struct ExtentKey {
        Hash256 hash{};
        uint8_t plane = 0u;
        bool operator==(const ExtentKey& o) const noexcept {
            return plane == o.plane && hash == o.hash;
        }
    };
    struct ExtentKeyHasher {
        size_t operator()(const ExtentKey& k) const noexcept {
            return Hash256Hasher{}(k.hash) ^ (static_cast<size_t>(k.plane) * 0x517cc1b727220a95ULL);
        }
    };

    struct SegmentState {
        uint64_t seg_id = 0u;
        uint64_t seg_generation = 0u;
        RingClass ring_class = RingClass::kColdPrefix;
        Hash256 tenant_id{};
        std::string path;
        int fd = -1;
        V41SegHeader header{};
        uint64_t write_cursor = kSegHeaderBytes;
        uint64_t prev_commit_off = 0u;

        ~SegmentState();
        SegmentState() = default;
        SegmentState(const SegmentState&) = delete;
        SegmentState& operator=(const SegmentState&) = delete;
    };

    struct IndexLoc {
        uint64_t seg_id = 0u;
        uint64_t data_off = 0u;
        uint64_t data_len = 0u;
        uint32_t extent_crc32c = 0u;
        uint16_t local_rows = 0u;
        uint32_t cum_token_offset = 0u;
        uint8_t flags = 0u;
        uint32_t win_start_and_engram = 0u;
        Hash256 tenant_id{};
    };

    struct PendingTask {
        RingClass ring_class = RingClass::kColdPrefix;
        Hash256 tenant_id{};
        RawExtentWrite extent;
    };

    static RingClass ring_class_for_plane(PlaneKind kind) noexcept;
    SegmentState* ensure_active_segment_locked(RingClass rc, const Hash256& tenant_id, size_t needed_bytes, std::string* err_out);
    void writer_loop();
    void commit_batch_locked(std::vector<PendingTask>& batch, std::string* err_out);

    V41ArenaConfig cfg_;
    DwpdGovernor dwpd_;
    RepairCoordinator repair_;
    V41ReadPool read_pool_;

    mutable std::mutex close_mu_;
    mutable std::mutex state_mu_;
    std::unordered_map<uint64_t, std::shared_ptr<SegmentState>> segments_;
    std::unordered_map<ExtentKey, IndexLoc, ExtentKeyHasher> index_;
    uint64_t next_seg_id_ = 1u;
    uint64_t next_commit_seq_ = 1u;
    bool closed_ = false;

    // Group-commit writer state (Tier-3 QOS_CLASS_BACKGROUND)
    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::condition_variable q_flushed_cv_;
    std::deque<PendingTask> queue_;
    size_t queued_bytes_ = 0u;
    uint64_t enqueued_gen_ = 0u;
    uint64_t flushed_gen_ = 0u;
    bool writer_stop_ = false;
    bool flush_requested_ = false;
    std::string last_writer_error_;
    std::atomic<uint32_t> writer_qos_{0u};
    std::atomic<int> writer_iopol_{-1};
    std::thread writer_thread_;

    // Counters
    std::atomic<uint64_t> committed_batches_{0u};
    std::atomic<uint64_t> sync_barriers_{0u};
    std::atomic<uint64_t> fullfsync_barriers_{0u};
    std::atomic<uint64_t> bytes_written_logical_{0u};
    std::atomic<uint64_t> bytes_written_physical_{0u};
    std::atomic<uint64_t> bytes_read_{0u};
    std::atomic<uint64_t> crc_failures_{0u};
    std::atomic<uint64_t> recovery_truncations_{0u};
    std::atomic<uint64_t> recovery_corrupt_rejected_{0u};
    std::atomic<uint64_t> recovery_namespace_mismatches_{0u};
    std::atomic<uint64_t> tenant_erasures_{0u};
};

}  // namespace omlx::v41_arena
