// SPDX-License-Identifier: MIT
// Pillar 1: Zero-vm_fault MAP_SHARED mmap Arena Loader, 16T F_NOCACHE pread + kPackThreads ARM64 NEON
//           Pack-on-Load Safetensors Loader (Option A unpacked), RAII LoadedChunkHandle (DEV-02/DEV-06),
//           & <= 2 GiB Chunked Metal 3 / Metal 4 Copy+Fill Helpers.
// Canonical ABI: ../include/v41_metal41_abi.h

#pragma once

#include "../include/v41_metal41_abi.h"
#include "residency_arena.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace v41 {

inline constexpr uint64_t kArenaFileMagic = 0x4152454E41563431ULL; // "ARENAV41"
inline constexpr uint32_t kArenaFileVersion = 1u;
inline constexpr uint64_t kArenaPageSize = 16384ULL;
inline constexpr uint32_t kPreadThreads = 16u;
inline constexpr uint32_t kColdLoadPreadThreads = 8u;   // Optimal 8T F_NOCACHE NVMe (13.0-14.0 GB/s)
inline constexpr uint32_t kColdLoadWriteThreads = 28u;  // 28T non-constant write into mmap(MAP_ANON) (84-94 GB/s)
inline constexpr uint32_t kPackThreads = kMaxPackThreads; // UP1-P13/DEV-12: centralized 24T default (env-tunable 24T..32T for A/B)
inline constexpr uint64_t kMaxStreamingChunkBytes = (4ULL << 30);
inline constexpr uint64_t kMaxCoalesceGapBytes = (16ULL << 20);      // NP-11: 16 MiB gap (103 runs, 99.9997% 16K-aligned)
inline constexpr const char* kM5PackMagic = "M5PACKV3";
inline constexpr uint32_t kM5PackFormatVersion = 3u;
inline constexpr uint64_t kM5PackMinHeadroomBytes = (64ULL << 30);   // 64 GiB mandatory free-space gate

// NP-11 (RT1-D1-22): EOF-safe 16 KiB direct-DMA geometry descriptor.
// Guarantees:
//   bulk_end + read_len_roundup <= file_size  (0/82 shard EOF over-reads)
//   bulk_len + read_len_roundup <= mapped_len (0/103 backbone, 0/4 Engram, 0/112 MTP buffer OOB)
struct EofSafeDmaSpan {
    uint64_t aligned_min = 0;
    uint64_t tail_span = 0;
    uint64_t mapped_len = 0;
    uint64_t head_pad = 0;
    uint64_t bulk_end = 0;
    uint64_t bulk_len = 0;
    uint64_t rem = 0;
    uint64_t read_len_roundup = 0;
    uint64_t read_len_exact = 0;
    bool valid = false;
};

EofSafeDmaSpan compute_eof_safe_dma_span(
    uint64_t abs_begin,
    uint64_t abs_end,
    uint64_t file_size) noexcept;

// Persistent 8T IO pool telemetry (strictly <= 8 thread spawns across all 82 shards + Engram + MTP).
uint64_t io_pool_spawn_count() noexcept;
uint64_t io_pool_dispatch_count() noexcept;

// NP-11 (RT1-D1-25): M5PACKV3 disk-free gate (statvfs.f_bavail >= expected_pack_bytes + 64 GiB) & HW CRC32C.
bool check_m5pack_disk_headroom(
    const std::string& dst_dir,
    uint64_t expected_pack_bytes,
    uint64_t& avail_bytes_out,
    std::string& error_out);

uint32_t crc32c_arm64(const void* data, size_t len, uint32_t init_crc = 0u) noexcept;

struct AnonNoCopyBufferResult {
    bool ok = false;
    std::string error;
    uint64_t raw_byte_length = 0;
    uint64_t aligned_byte_length = 0;
    uint64_t gpu_address = 0;
    double mmap_ms = 0.0;
    double nocopy_wrap_ms = 0.0;
};

struct alignas(64) ArenaSlabDiskHeader {
    uint32_t slab_id;
    uint32_t role;
    uint32_t layer_lo;
    uint32_t layer_hi;
    uint64_t file_offset;
    uint64_t byte_length;
    uint8_t  sha256[32];
};
static_assert(sizeof(ArenaSlabDiskHeader) == 64, "ArenaSlabDiskHeader must be 64 B");

struct alignas(64) ArenaFileHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t num_slabs;
    uint32_t backbone_slabs;
    uint32_t engram_slabs;
    uint64_t total_payload_bytes;
    uint64_t reserved[4];
};
static_assert(sizeof(ArenaFileHeader) == 64, "ArenaFileHeader must be 64 B");

struct MappedSlabResult {
    uint32_t slab_id = 0;
    uint32_t role = 0;
    uint64_t gpu_address = 0;
    uint64_t byte_length = 0;
    double wrap_s = 0.0;
    double sha256_s = 0.0;
    double residency_s = 0.0;
    double total_s = 0.0;
    double mincore_before_pct = -1.0;
    double mincore_after_pct = -1.0;
    bool sha256_verified = false;
    bool non_nil = false;
};

struct TwoPhaseLoadResult {
    bool ok = false;
    std::string error;
    double phase1_backbone_ttft_s = 0.0;
    double phase2_engram_async_s = 0.0;
    uint64_t phase1_bytes = 0;
    uint64_t phase2_bytes = 0;
    uint32_t phase1_slabs = 0;
    uint32_t phase2_slabs = 0;
    std::vector<MappedSlabResult> slabs;
};

struct SafetensorsTensorMeta {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t data_begin = 0;
    uint64_t data_end = 0;
    uint32_t buffer_index = 0;
    uint64_t buffer_offset = 0;
};

// RAII owner for Metal buffers loaded from unpacked .safetensors shards (DEV-02 & DEV-06 fix).
class LoadedChunkHandle {
public:
    LoadedChunkHandle();
    ~LoadedChunkHandle();

    LoadedChunkHandle(const LoadedChunkHandle&) = delete;
    LoadedChunkHandle& operator=(const LoadedChunkHandle&) = delete;
    LoadedChunkHandle(LoadedChunkHandle&&) noexcept;
    LoadedChunkHandle& operator=(LoadedChunkHandle&&) noexcept;

    const std::string& file_path() const;
    uint64_t total_bytes_loaded() const;
    uint32_t chunk_count() const;
    uint32_t tensor_count() const;
    uint64_t max_chunk_bytes_used() const;
    double elapsed_s() const;
    double gb_s() const;
    int32_t target_slab_id() const;
    bool is_resident() const;
    bool arena_slab_still_resident() const;
    bool is_closed() const;

    const std::vector<SafetensorsTensorMeta>& tensors() const;
    std::vector<uint64_t> buffer_gpu_addresses() const;
    std::vector<uint64_t> buffer_lengths() const;
    size_t buffer_count() const;

    bool read_bytes(size_t buf_index, uint64_t offset, uint64_t length, std::string& out, std::string& error_out) const;
    bool buffer_sha256_hex(size_t buf_index, uint64_t byte_length, std::string& hex_out, std::string& error_out) const;

    void close();

#ifdef __OBJC__
    id<MTLBuffer> get_buffer(size_t buf_index) const;

    static std::shared_ptr<LoadedChunkHandle> create_internal(
        id<MTLDevice> device,
        id<MTL4CommandQueue> queue4,
        ResidencyArena* arena,
        int32_t target_slab_id,
        V41SlabRole role,
        std::string file_path,
        std::vector<id<MTLBuffer>> buffers,
        std::vector<SafetensorsTensorMeta> tensors,
        uint64_t total_bytes_loaded,
        uint32_t chunk_count,
        uint64_t max_chunk_bytes_used,
        double elapsed_s,
        std::string& error_out,
        bool attach_immediately = true);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ============================================================================
// 36-THREAD ARM64 NEON PACK-ON-LOAD PRIMITIVES (Option A Unpacked .safetensors)
// ============================================================================
struct NeonPackC4Result {
    bool ok = false;
    std::string error;
    uint64_t num_scales = 0;
    uint64_t packed_bytes = 0;
    uint64_t escape_count = 0;
    uint32_t threads_used = 0;
    double elapsed_ms = 0.0;
    double gb_s = 0.0;
};

struct NeonPackC4SwizzleResult {
    bool ok = false;
    std::string error;
    uint32_t num_experts = 0;
    uint32_t nt = 0;
    uint32_t kt = 0;
    uint64_t total_tiles = 0;
    uint64_t output_bytes = 0;
    uint64_t escape_count = 0;
    uint32_t threads_used = 0;
    double elapsed_ms = 0.0;
    double gb_s = 0.0;
};

struct NeonPackSplitZip12Result {
    bool ok = false;
    std::string error;
    uint64_t num_elems = 0;
    uint64_t exp4_bytes = 0;
    uint64_t sm_bytes = 0;
    uint64_t escape_count = 0;
    uint32_t threads_used = 0;
    double elapsed_ms = 0.0;
    double gb_s = 0.0;
};

struct NeonPackSplitZip12TiledResult {
    bool ok = false;
    std::string error;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t tiles_r = 0;
    uint32_t tiles_k = 0;
    uint32_t total_tiles = 0;
    uint64_t exp4_bytes = 0;
    uint64_t sm_bytes = 0;
    uint64_t escape_count = 0;
    uint32_t threads_used = 0;
    double elapsed_ms = 0.0;
    double gb_s = 0.0;
};

// Strict ARM64 NEON C4 4-bit scale packer (defaults to kPackThreads; *_36t symbol retained for ABI): REJECTS any out-of-range scale (ZERO silent truncation!).
NeonPackC4Result pack_c4_scales_neon_36t(
    const uint8_t* raw_scales,
    uint64_t num_scales,
    uint8_t c4_exp_base,
    uint8_t* dst_packed_4bit,
    uint32_t num_threads = kPackThreads);

// ARM64 NEON 128B C4 MoE tile swizzle packer (defaults to kPackThreads; *_36t symbol retained for ABI) for BOTH W13 (w1+w3 fused 32+32=64 rows/tile)
// and W2 (64 rows/tile), emitting canonical kC4TileBytes (4,224 B) tiles [E][Nt][Kt][4224 B].
// Rejects cleanly if ANY scale falls outside [c4_exp_base..c4_exp_base+15].
NeonPackC4SwizzleResult pack_w13_w2_c4_swizzle_neon_36t(
    const uint8_t* w_primary_fp4,   // W1 [E, N_rows, K/2] (if is_w13) or W2 [E, N_rows, K/2]
    const uint8_t* w_primary_sc,    // [E, N_rows, K/32] UE8M0
    const uint8_t* w3_fp4,          // W3 [E, N_rows, K/2] (non-null iff is_w13)
    const uint8_t* w3_sc,           // [E, N_rows, K/32] UE8M0 (non-null iff is_w13)
    uint32_t num_experts,
    uint32_t n_rows,                // N_w1 (mult of 32) if is_w13; N_w2 (mult of 64) if !is_w13
    uint32_t k_dim,                 // mult of 128
    bool is_w13,
    uint8_t c4_exp_base,
    uint8_t* dst_c4_tiles,          // size = E * Nt * Kt * kC4TileBytes (4224 B)
    uint32_t num_threads = kPackThreads);

// ARM64 NEON lossless SplitZip-12b flat encoder (defaults to kPackThreads; *_36t symbol retained for ABI; base=112, code 0..14 -> 112..126, 15 -> escape).
NeonPackSplitZip12Result pack_splitzip12_bf16_neon_36t(
    const uint16_t* raw_bf16,
    uint64_t num_elems,
    uint8_t exp_base,
    uint8_t* dst_exp4_pk,
    uint8_t* dst_sm_u8,
    std::vector<uint32_t>& esc_indices_out,
    std::vector<uint16_t>& esc_vals_out,
    uint32_t num_threads = kPackThreads);

// ARM64 NEON lossless 2D tiled SplitZip-12b encoder (defaults to kPackThreads; *_36t symbol retained for ABI) for [rows, cols] BF16 weights
// (rows % 32 == 0, cols % 128 == 0; produces tile_esc_off[(rows/32)*(cols/128) + 1] = 161,601
// for lm_head [129280, 5120] + packed tile_esc_val + row CSR offsets for GEMV B=1..16!).
// LEGACY / INCOMPATIBLE 32x128 FORMAT (reversed escape bits ((lr&0x1F)<<24)|((local_k&0x7F)<<16)|bf16).
// DO NOT use with p7_head_embed_engram.metal (expects 64x64 (bf16<<16)|((r_loc<<6)|k_loc) from
// omlx::v41::codecs::pack_splitzip12_bf16!). Retained solely for legacy unit-test ABI compatibility.
NeonPackSplitZip12TiledResult pack_splitzip12_tile_esc_off_neon_36t(
    const uint16_t* raw_bf16,
    uint32_t rows,
    uint32_t cols,
    uint8_t exp_base,
    uint8_t* dst_exp4_pk,
    uint8_t* dst_sm_u8,
    std::vector<uint32_t>& tile_esc_off_out,
    std::vector<uint32_t>& tile_esc_val_out,
    std::vector<uint32_t>& row_esc_off_out,
    std::vector<uint16_t>& row_esc_idx_out,
    std::vector<uint16_t>& row_esc_val_out,
    uint32_t num_threads = kPackThreads);

bool validate_v41_mmap_flags(int mmap_flags, std::string& error_out);
std::array<uint8_t, 32> compute_sha256(const void* data, size_t len);
std::string sha256_to_hex(const std::array<uint8_t, 32>& digest);
double measure_mincore_pct(void* addr, size_t len);

struct ArenaSlabWriteSpec {
    uint32_t slab_id = 0;
    V41SlabRole role = kSlabRoleMoeC4;
    uint32_t layer_lo = 0;
    uint32_t layer_hi = 0;
    const void* data = nullptr;
    uint64_t byte_length = 0;
};

bool write_omlx_v41_arena_file(
    const std::string& path,
    const std::vector<ArenaSlabWriteSpec>& slabs,
    bool use_nocache,
    std::string& error_out);

bool pread_nocache_16t_chunked(
    const std::string& path,
    void* dst,
    uint64_t file_offset,
    uint64_t total_bytes,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out);

// Option 3B v3 / NP-11 Cold-Load 8T F_NOCACHE + F_RDAHEAD=0 + 16 KiB direct-DMA pread (persistent 8T pool).
bool pread_nocache_8t_aligned(
    const std::string& path,
    void* dst,
    uint64_t file_offset,
    uint64_t total_bytes,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out);

// NP-11 (RT1-D1-22): EOF-safe mapped_len 16 KiB direct DMA over persistent 8T IO pool.
// Caller supplies a 16 KiB-aligned `dst` of size `mapped_len >= align_up(max(tail_span, 64), 16384)`
// and 16 KiB-aligned `file_offset`. Reads [file_offset, file_offset + bulk_len) directly in 4 MiB
// aligned stripes, clamps the final <16 KiB tail to min(file_size - bulk_end, align_up(rem, 16384))
// strictly within `mapped_len`, and zeroes [tail_span, mapped_len) before returning!
bool pread_nocache_8t_eof_safe_fd(
    int fd,
    uint64_t file_size,
    void* dst,
    uint64_t mapped_len,
    uint64_t file_offset,
    uint64_t tail_span,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out);

bool pread_nocache_8t_eof_safe(
    const std::string& path,
    void* dst,
    uint64_t mapped_len,
    uint64_t file_offset,
    uint64_t tail_span,
    uint64_t max_chunk_bytes,
    uint32_t& chunks_used_out,
    std::string& error_out);

// Option 3B v3 28T parallel non-constant write across 16 KiB-aligned anonymous mmap pages (84-94 GB/s).
bool parallel_write_anon_28t(
    void* dst,
    uint64_t byte_length,
    const std::function<void(uint8_t* base, uint64_t offset, uint64_t len, uint32_t thread_idx)>& writer_fn,
    uint32_t num_threads = kColdLoadWriteThreads,
    double* bw_gbs_out = nullptr);

bool parse_safetensors_header(
    const std::string& path,
    uint64_t& data_base_offset_out,
    std::vector<SafetensorsTensorMeta>& tensors_out,
    std::string& error_out);

#ifdef __OBJC__

// Option 3B v3 (RT2-D4-05) / UP4-P5 (RT1-UP4-D3-02): Allocate a 16 KiB-aligned anonymous
// mmap(MAP_PRIVATE | MAP_ANON) region wrapped in newBufferWithBytesNoCopy:
// (StorageModeShared | HazardTrackingModeUntracked) with an exact once-only munmap deallocator.
// Prefer the shared_ptr overload so the deallocator never captures raw pointers that could dangle!
AnonNoCopyBufferResult alloc_anon_mmap_nocopy_buffer(
    id<MTLDevice> device,
    uint64_t raw_byte_length,
    id<MTLBuffer> __strong& out_buffer,
    std::shared_ptr<std::atomic<uint64_t>> dealloc_counter_sp,
    std::shared_ptr<std::atomic<uint64_t>> munmap_fail_counter_sp = nullptr);

AnonNoCopyBufferResult alloc_anon_mmap_nocopy_buffer(
    id<MTLDevice> device,
    uint64_t raw_byte_length,
    id<MTLBuffer> __strong& out_buffer,
    std::atomic<uint64_t>* dealloc_counter_opt = nullptr,
    std::atomic<uint64_t>* munmap_fail_counter_opt = nullptr);

// Off-queue residency set creation + [rs commit] + [rs requestResidency] (zero forward_mu stall!).
bool prewire_residency_set_offqueue(
    id<MTLDevice> device,
    const std::vector<id<MTLBuffer>>& buffers,
    const char* label,
    id<MTLResidencySet> __strong& out_rs,
    double* commit_ms_out,
    double* req_res_ms_out,
    std::string& error_out);

// End-to-end Option 3B v3 Cold Loader:
//   mmap(MAP_PRIVATE | MAP_ANON) 16 KiB align -> 8T F_NOCACHE 16 KiB pread ->
//   newBufferWithBytesNoCopy: Shared|Untracked (munmap deallocator) -> off-queue [rs requestResidency]
bool load_safetensors_nocache_anon_nocopy(
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    ResidencyArena* arena,
    const std::string& path,
    const std::vector<std::string>& tensor_filter,
    uint64_t max_chunk_bytes,
    int32_t target_slab_id,
    V41SlabRole role,
    bool attach_immediately,
    std::shared_ptr<LoadedChunkHandle>& handle_out,
    std::string& error_out);

// Maps a 16 KiB-aligned region of `path` using MAP_SHARED + newBufferWithBytesNoCopy:.
// verify_sha256 defaults to false so Phase 1 TTFT never blocks on linear CPU hashing.
bool map_file_shared_nocopy(
    id<MTLDevice> device,
    ResidencyArena* arena,
    const std::string& path,
    uint64_t file_offset,
    uint64_t byte_length,
    uint32_t slab_id,
    V41SlabRole role,
    uint32_t layer_lo,
    uint32_t layer_hi,
    int mmap_flags,
    bool verify_sha256,
    const uint8_t* expected_sha256,
    id<MTLBuffer> __strong& out_buffer,
    MappedSlabResult& result_out,
    std::string& error_out);

// Non-blocking 2-Phase Arena Loader:
//   - start_load() maps Phase 1 Backbone IMMEDIATELY (zero synchronous SHA-256 on critical path!)
//     and launches Phase 2 Engram (+ optional async SHA-256 verification) on a background thread!
//   - engram_ready() polls non-blockingly; wait_engram_ready() joins when caller chooses.
class TwoPhaseArenaLoader {
public:
    TwoPhaseArenaLoader(id<MTLDevice> device, ResidencyArena* arena);
    ~TwoPhaseArenaLoader();

    bool start_load(
        const std::string& arena_path,
        bool verify_sha256_async,
        TwoPhaseLoadResult& phase1_result_out);

    TwoPhaseLoadResult phase1_result() const;
    bool engram_ready() const;
    TwoPhaseLoadResult wait_engram_ready();

private:
    id<MTLDevice> device_ = nil;
    ResidencyArena* arena_ = nullptr;
    TwoPhaseLoadResult phase1_result_{};
    std::future<TwoPhaseLoadResult> phase2_future_;
    bool has_phase2_ = false;
};

bool load_safetensors_nocache_to_handle(
    id<MTLDevice> device,
    id<MTL4CommandQueue> queue4,
    ResidencyArena* arena,
    const std::string& path,
    const std::vector<std::string>& tensor_filter,
    uint64_t max_chunk_bytes,
    int32_t target_slab_id,
    V41SlabRole role,
    std::shared_ptr<LoadedChunkHandle>& handle_out,
    std::string& error_out);

uint32_t encode_mtl4_copy_chunked(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> src,
    uint64_t src_offset,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint64_t chunk_bytes = kMaxBlitChunkBytes);

uint32_t encode_mtl4_fill_chunked(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint8_t value,
    uint64_t chunk_bytes = kMaxBlitChunkBytes);

uint32_t encode_mtl3_copy_chunked(
    id<MTLBlitCommandEncoder> enc,
    id<MTLBuffer> src,
    uint64_t src_offset,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint64_t chunk_bytes = kMaxBlitChunkBytes);

uint32_t encode_mtl3_fill_chunked(
    id<MTLBlitCommandEncoder> enc,
    id<MTLBuffer> dst,
    uint64_t dst_offset,
    uint64_t total_bytes,
    uint8_t value,
    uint64_t chunk_bytes = kMaxBlitChunkBytes);

#endif // __OBJC__

// ============================================================================
// UP3-P2: Dual-Tier DT_16K_64K Atomic .v41kvb v2 Shards + .v41tail Sidecars
//         + 8T HW CRC32C (seg_crc32c[8]) + Arm B Host-Deferred DMA Coordinator
// ============================================================================
enum class Up3V2Stack : uint8_t {
    kWave1Bf16     = 0u,
    kWave2aP5b     = 1u,
    kWave2bP3Int8_160 = 2u,
    kWave2bP3Int8_185 = 3u,
};

struct V41ShardSegmentView {
    const uint8_t* data = nullptr;
    uint64_t bytes = 0ULL;
};

struct V41ShardMutableView {
    uint8_t* data = nullptr;
    uint64_t bytes = 0ULL;
};

// Castagnoli CRC32C (uses ARM64 HW crc32cx/crc32cw/crc32ch/crc32cb when available).
uint32_t crc32c_hw_arm64(const void* data, size_t len, uint32_t init = 0u) noexcept;

// 8T parallel per-segment CRC32C (no crc32c_combine; 88+ GB/s on M5 Ultra vs 11.2 GB/s 1T!).
void compute_seg_crc32c_8t(
    const std::array<V41ShardSegmentView, 8>& segs,
    std::array<uint32_t, 8>& out_crcs);

// True v2 dynamic M_min(bw_ewma_gbs, scatter, stack, is_vlm) from RT2-D5-09.
uint32_t compute_dynamic_m_min_v2(
    double bw_ewma_gbs,
    bool scatter,
    Up3V2Stack stack,
    bool is_vlm) noexcept;

// Atomic DT_16K_64K .v41kvb v2 shard writer (temp file + fsync + rename + dir fsync).
bool write_v41kvb_shard_atomic(
    const std::string& final_path,
    uint32_t shard_blocks, // MUST be kKvShardTier16KBlocks (64) or kKvShardTier64KBlocks (256)
    uint32_t base_block_idx,
    const PrefixProvenanceKey& provenance,
    const std::array<V41ShardSegmentView, 8>& segs,
    const uint8_t* optional_win_ring_anchor, // nullptr or exact kV41WinRingSlotBytes (2,703,360 B)
    std::string& error_out);

// 8T F_NOCACHE direct shard reader with inline per-segment seg_crc32c[8] verification.
// Also signals kv_ready[kv_src] atomically (release) as soon as BOTH kv_L & idx_L pass CRC32C!
bool read_v41kvb_shard_8t_nocache(
    const std::string& path,
    const PrefixProvenanceKey* expected_provenance,
    const std::array<V41ShardMutableView, 8>& dst_segs,
    uint8_t* optional_win_ring_dst, // nullptr or exact kV41WinRingSlotBytes
    std::array<std::atomic<bool>, kNumKvSrcLayers>* kv_ready_out,
    V41ShardHeader* header_out,
    std::string& error_out);

// Lazy background 4 x 16K (64-blk) -> 1 x 64K (256-blk) shard compaction (atomic).
bool compact_4x16k_to_64k_atomic(
    const std::array<std::string, 4>& src_16k_paths,
    const std::string& dst_64k_path,
    std::string& error_out);

// Atomic .v41tail sidecar writer (512 B V41SidecarTailHeader + 12 KiB odd partial inside 16 KiB header page
// + 384 KiB dspark_ctx_ring + packed 2,703,360 B win_ring + 8 x 16 KiB-padded tail segments).
struct V41TailWriteRequest {
    PrefixProvenanceKey provenance{};
    uint32_t base_shard_tokens = 0u;
    uint32_t total_tokens_L1 = 0u;
    int32_t  slot_pos = -1;
    uint32_t slot_flags = kV41TailSlotFlagActive | kV41TailSlotFlagEngramMapped;
    int64_t  engram_hist[kEngramHistoryDepth] = {-1, -1, -1};
    const uint8_t* partial_kv_row0 = nullptr;   // nullptr or 6,144 B
    const uint8_t* partial_gate_row0 = nullptr; // nullptr or 6,144 B
    int32_t  dspark_ctx_pos = -1;
    uint32_t dspark_flags = 0u;
    uint64_t dspark_philox_seed = 0ULL;
    uint32_t dspark_proj_gflop_milli = 0u;
    const uint8_t* dspark_ctx_ring = nullptr;   // nullptr or exact kV41DsparkCtxRingBytes (393,216 B)
    const uint8_t* win_ring_packed = nullptr;   // nullptr or exact kV41WinRingSlotBytes (2,703,360 B!)
    uint16_t n_full_blocks = 0u;
    uint16_t n_partial_tok = 0u;
    uint8_t  has_partial_pages = 0u;
    std::array<V41ShardSegmentView, 8> segs{};
};

bool write_v41tail_atomic(
    const std::string& final_path,
    const V41TailWriteRequest& req,
    std::string& error_out);

// Fail-closed .v41tail reader: rejects missing kV41TailSlotFlagEngramMapped or CRC32C mismatch!
bool read_v41tail_8t_nocache(
    const std::string& path,
    const PrefixProvenanceKey* expected_provenance,
    bool require_engram_mapped,
    V41SidecarTailHeader& header_out,
    std::vector<uint8_t>* partial_kv_row0_out,
    std::vector<uint8_t>* partial_gate_row0_out,
    std::vector<uint8_t>* dspark_ctx_ring_out,
    std::vector<uint8_t>* win_ring_packed_out,
    std::array<V41ShardMutableView, 8>* dst_segs_opt,
    std::string& error_out);

// Arm B host-deferred DMA coordinator (BANS [q4 waitForEvent:ev_prefix]!).
// Gates CB_merge[kv_src] strictly on std::atomic<bool> kv_ready[kv_src] && crc_ok[kv_src].
struct ArmBDmaCoordinator {
    std::array<std::atomic<bool>, kNumKvSrcLayers> kv_ready{};
    std::array<std::atomic<bool>, kNumKvSrcLayers> crc_ok{};
    std::atomic<uint32_t> io_inflight_count{0u};
    std::atomic<bool> aborted{false};

    void reset() noexcept {
        for (uint32_t i = 0u; i < kNumKvSrcLayers; ++i) {
            kv_ready[i].store(false, std::memory_order_relaxed);
            crc_ok[i].store(false, std::memory_order_relaxed);
        }
        io_inflight_count.store(0u, std::memory_order_relaxed);
        aborted.store(false, std::memory_order_release);
    }

    void mark_ready(uint32_t kv_src, bool crc_passed) noexcept {
        if (kv_src >= kNumKvSrcLayers) return;
        crc_ok[kv_src].store(crc_passed, std::memory_order_release);
        kv_ready[kv_src].store(true, std::memory_order_release);
    }

    bool can_commit_layer(uint32_t kv_src) const noexcept {
        if (kv_src >= kNumKvSrcLayers || aborted.load(std::memory_order_acquire)) return false;
        return kv_ready[kv_src].load(std::memory_order_acquire) &&
               crc_ok[kv_src].load(std::memory_order_acquire);
    }

    bool should_preempt_for_urgent_decode() const noexcept {
        return io_inflight_count.load(std::memory_order_acquire) > 0u;
    }
};

} // namespace v41
