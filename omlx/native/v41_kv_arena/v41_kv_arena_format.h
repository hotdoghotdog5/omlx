// SPDX-License-Identifier: Apache-2.0
// Campaign UP-7 Pillar UP7-P8: Self-describing 1-fd V41KvArena wire format,
// SWA pm_split_swa metadata, N->N-1 undo record, and 4-way ARMv8 CRC32CX.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace omlx::v41_arena {

// Alignment & geometry constants (DeepSeek V4.1 40L backbone, SWA W=128)
inline constexpr size_t kPageAlignBytes = 16384u;          // 16 KiB XNU VM / APFS F_NOCACHE alignment
inline constexpr size_t kSegHeaderBytes = 16384u;          // V41SegHeader exact size
inline constexpr size_t kDefaultSegCapacityBytes = 134217728u; // 128 MiB = 8,192 x 16 KiB
inline constexpr size_t kPipelineChunkBytes = 4u * 1024u * 1024u; // 4 MiB pipelined read+CRC chunk
inline constexpr size_t kNp11MinCoalesceBytes = 2u * 1024u * 1024u; // >= 2 MiB NP-11 F_NOCACHE rule
inline constexpr size_t kGroupCommitMaxBytes = 64u * 1024u * 1024u; // 64 MiB batch threshold
inline constexpr uint32_t kGroupCommitMaxAgeMs = 75u;      // 75 ms max batch age
inline constexpr size_t kGroupCommitMaxTasks = 8u;         // K=8 turns behind one F_FULLFSYNC
inline constexpr size_t kReadPoolThreads = 8u;             // 8T GIL-free demand read + CRC32CX pool

// Exact block geometry (8,192-token block)
inline constexpr uint32_t kDefaultBlockSize = 8192u;
inline constexpr uint32_t kArenaFormatVer = 3u;
inline constexpr uint32_t kHashVersionV2 = 2u;
inline constexpr uint32_t kCacheSchemaVerV6 = 6u;
inline constexpr size_t kKvBlockBytes = 5898240u;          // 5.625 MiB = 360 x 16 KiB
inline constexpr size_t kIdxBlockBytes = 1392640u;         // 1.328125 MiB = 85 x 16 KiB
inline constexpr size_t kExtBlockBytes = kKvBlockBytes + kIdxBlockBytes; // 7,290,880 B = 445 x 16 KiB
inline constexpr size_t kWinRingBytes = 2703360u;          // 40 * 128 * 528 = 2.578125 MiB = 165 x 16 KiB
inline constexpr size_t kWinRingLayerSliceBytes = 67584u;  // 128 * 528 B (67,584 % 16,384 = 2,048 B)
inline constexpr size_t kWinRingRowBytes = 40u * 528u;     // 21,120 B evicted row N-129 across 40L
inline constexpr size_t kOddPartialsBytes = 12288u;        // 2 * 3 * 512 * 4 B (row 0 only for {L2,L8,L14})
inline constexpr size_t kEngramHistCount = 3u;
inline constexpr size_t kEngramHistBytes = 24u;            // int64_t[3]
inline constexpr size_t kUndoNm1MaxPayloadBytes = kWinRingRowBytes + kOddPartialsBytes; // 33,408 B
inline constexpr size_t kUndoNm1LogicalBytes = kUndoNm1MaxPayloadBytes + kEngramHistBytes; // 33,432 B
inline constexpr size_t kFullOddTipExactBytes = kWinRingBytes + kOddPartialsBytes + kEngramHistBytes; // 2,715,672 B

// Burst-aware 0.25 DWPD token-bucket governor (4 TB decimal = 4,000 GB)
inline constexpr uint64_t kDefaultDwpdRefillBps = 11574074ULL;      // 11.57 MB/s = 1,000 GB/day
inline constexpr uint64_t kDefaultDwpdBurstBytes = 64ULL * 1024ULL * 1024ULL * 1024ULL; // 64 GiB
inline constexpr double kDefaultPhysicalWaFactor = 1.9541;          // (1/0.70) * 1.3679 (RT2-D4-04)

// Magic numbers (little-endian ASCII tags)
inline constexpr uint64_t kSegHeaderMagic = 0x314134564F4D4C58ULL;  // "XLMOV4A1"
inline constexpr uint64_t kCommitFooterMagic = 0x544F4F464F4D4C58ULL; // "XLMOFoot"
inline constexpr uint64_t kCommitTrailerMagic = 0x4C5254434F4D4C58ULL; // "XLMOCTRL"
inline constexpr uint32_t kWinRingSnapMagic = 0x52573456u;          // "V4WR"
inline constexpr uint32_t kExactUndoMagic = 0x554E3456u;            // "V4NU"
inline constexpr uint16_t kSwaSchemaVer = 1u;

// Ring classes (pm_split_swa separates interior win_ring out of straight-line reads)
enum class RingClass : uint8_t {
    kColdPrefix = 0,
    kHotTip = 1,
    kSwaSnapshot = 2,
};

// Extent plane kinds
enum class PlaneKind : uint8_t {
    kKvL2 = 0,
    kKvL8 = 1,
    kKvL14 = 2,
    kKvL20 = 3,
    kIdxL2 = 4,
    kIdxL8 = 5,
    kIdxL14 = 6,
    kIdxL20 = 7,
    kWinRingRaw = 8,
    kPartialsEngramTip = 9,
    kUndoNm1 = 10,
};

// Extent flags
inline constexpr uint8_t kExtentFlagHasOddPartial = (1u << 0);
inline constexpr uint8_t kExtentFlagVlmImageMask = (1u << 1);
inline constexpr uint8_t kExtentFlagWinStartInAux = (1u << 2);
inline constexpr uint8_t kExtentFlagCommittedTip = (1u << 3);

// Boundary meta flags
inline constexpr uint16_t kBndFlagHasWinRing = (1u << 0);
inline constexpr uint16_t kBndFlagHasOddPartials = (1u << 1);
inline constexpr uint16_t kBndFlagHasEngramHist = (1u << 2);
inline constexpr uint16_t kBndFlagHasUndoNMinus1 = (1u << 3);
inline constexpr uint16_t kBndFlagVlmImageMask = (1u << 4);
inline constexpr uint16_t kBndFlagCommittedOnly = (1u << 5);

// Exact undo header flags
inline constexpr uint16_t kUndoFlagHasEvictedRow = (1u << 0);
inline constexpr uint16_t kUndoFlagHasOddPartials = (1u << 1);

// 16,384 B exact segment header (offset 0x0000..0x3FFF)
struct alignas(64) V41SegHeader {
    uint64_t magic;                        // [0..7]
    uint32_t arena_format_ver;             // [8..11]  kArenaFormatVer (3)
    uint32_t hash_version;                 // [12..15] kHashVersionV2 (2)
    uint64_t seg_id;                       // [16..23]
    uint64_t seg_generation;               // [24..31]
    uint64_t capacity_bytes;               // [32..39]
    uint8_t ring_class;                    // [40]     RingClass
    uint8_t enc_mode;                      // [41]     0=none, 1=per-tenant AEAD
    uint16_t kv_ratio_mask;                // [42..43] compact mask
    uint8_t layer_ratios[4];               // [44..47] {2, 2, 2, 1} for {L2, L8, L14, L20}
    uint32_t block_size;                   // [48..51] 8192
    uint32_t cache_schema_ver;             // [52..55] 6
    uint32_t numerics_flags;               // [56..59] canonical dtype/rounding flags
    uint32_t quant_mode;                   // [60..63] canonical quant mode enum
    uint8_t weight_sha256_256b[32];        // [64..95]
    uint8_t quant_mode_sha256[32];         // [96..127]
    uint8_t lora_sig_sha256[32];           // [128..159]
    uint8_t tenant_id_sha256[32];          // [160..191]
    uint8_t cache_layout_sha256[32];       // [192..223]
    uint64_t header_crc32c;                // [224..231] CRC32C over bytes [0..223]
    uint8_t reserved_pad[16384u - 232u];   // [232..16383] zero padding to exact 16 KiB
};
static_assert(sizeof(V41SegHeader) == 16384u, "V41SegHeader must be exactly 16 KiB");
static_assert(offsetof(V41SegHeader, header_crc32c) == 224u, "header_crc32c offset mismatch");

// 64 B exact extent entry
struct V41ExtentEntry {
    uint8_t block_hash[32];                // [0..31]  HashVersion=2 chained block hash
    uint32_t data_off_16k;                 // [32..35] offset in 16 KiB units
    uint32_t data_len_16k;                 // [36..39] length in 16 KiB units
    uint32_t extent_crc32c;                // [40..43] per-extent Castagnoli CRC32C
    uint16_t local_rows;                   // [44..45] block_size / ratio (checked separately from cum)
    uint8_t plane_kind;                    // [46]     PlaneKind
    uint8_t flags;                         // [47]     kExtentFlag*
    uint32_t cum_token_offset;             // [48..51] cumulative sequence offset (omlx#1675)
    uint32_t win_start_and_engram;         // [52..55] low 7b=win_start [0..127], bit7=has_engram_hist
    uint64_t aux_swa_seg_off;              // [56..63] optional SWA_SNAPSHOT seg/offset pointer
};
static_assert(sizeof(V41ExtentEntry) == 64u, "V41ExtentEntry must be exactly 64 B");

// 48 B exact commit footer head (16 KiB aligned at footer_off)
struct V41CommitFooterHead {
    uint64_t footer_magic;                 // [0..7]   kCommitFooterMagic
    uint64_t seg_id;                       // [8..15]
    uint64_t seg_generation;               // [16..23]
    uint64_t commit_seq;                   // [24..31] strictly monotonic
    uint64_t prev_commit_off;              // [32..39] 0 for first commit, else prior footer_off
    uint32_t entry_count;                  // [40..43] number of V41ExtentEntry following head
    uint32_t total_footer_len_16k;         // [44..47] padded 16 KiB size of entire footer block
};
static_assert(sizeof(V41CommitFooterHead) == 48u, "V41CommitFooterHead must be exactly 48 B");

// 64 B exact commit trailer (final 64 B of CommitFooter block at footer_end - 64)
struct V41CommitTrailer {
    uint64_t trailer_magic;                // [0..7]   kCommitTrailerMagic
    uint64_t commit_seq;                   // [8..15]  must match head.commit_seq
    uint64_t seg_generation;               // [16..23] must match header.seg_generation
    uint32_t footer_off_16k;               // [24..27] self-locates head during tail scan
    uint32_t total_footer_len_16k;         // [28..31] must match head.total_footer_len_16k
    uint64_t committed_bytes_end;          // [32..39] logical cursor end for resume/ftruncate
    uint8_t engram_pad[16];                // [40..55] zero (future AEAD tag)
    uint32_t reserved;                     // [56..59] 0
    uint32_t trailer_crc32c;               // [60..63] CRC32C over [footer_off .. trailer_off + 60)
};
static_assert(sizeof(V41CommitTrailer) == 64u, "V41CommitTrailer must be exactly 64 B");
static_assert(offsetof(V41CommitTrailer, trailer_crc32c) == 60u, "trailer_crc32c offset mismatch");

// 64 B exact SWA boundary metadata (w01.md)
struct alignas(64) V41BoundaryMeta {
    uint32_t magic;                        // [0..3]   kWinRingSnapMagic
    uint16_t schema_ver;                   // [4..5]   kSwaSchemaVer (1)
    uint16_t flags;                        // [6..7]   kBndFlag*
    uint32_t token_count;                  // [8..11]  committed K (slot_pos == K - 1)
    uint16_t win_len;                      // [12..13] min(K, 128)
    uint16_t reserved_u16;                 // [14..15] 0
    int64_t engram_hist[3];                // [16..39] Slot 6 compressed IDs (-1 sentinel/image)
    uint64_t win_ring_seg_off;             // [40..47] 16 KiB-aligned offset (0 if absent)
    uint64_t undo_seg_off;                 // [48..55] offset of V41ExactUndoHeader (0 if absent)
    uint32_t win_ring_crc32c;              // [56..59] CRC32C over win_ring payload
    uint32_t meta_crc32c;                  // [60..63] CRC32C over bytes [0..59]
};
static_assert(sizeof(V41BoundaryMeta) == 64u, "V41BoundaryMeta must be exactly 64 B");

// 64 B exact N -> N-1 single-row undo header (w01.md)
struct alignas(64) V41ExactUndoHeader {
    uint32_t magic;                        // [0..3]   kExactUndoMagic
    uint16_t schema_ver;                   // [4..5]   kSwaSchemaVer (1)
    uint16_t flags;                        // [6..7]   kUndoFlag*
    uint32_t source_token_count;           // [8..11]  N
    uint32_t target_token_count;           // [12..15] N - 1 (must equal source - 1)
    uint32_t evicted_abs_pos;              // [16..19] N - 129 when bit0 set, else 0xFFFFFFFFu
    uint32_t evicted_ring_slot;            // [20..23] (N - 129) & 127 when bit0 set, else 0xFFFFFFFFu
    int64_t engram_hist_nm1[3];            // [24..47] Slot 6 at token_count = N - 1
    uint32_t payload_bytes;                // [48..51] 0 | 12288 | 21120 | 33408
    uint32_t payload_crc32c;               // [52..55] CRC32C over trailing payload
    uint32_t reserved_u32;                 // [56..59] 0
    uint32_t hdr_crc32c;                   // [60..63] CRC32C over bytes [0..59]
};
static_assert(sizeof(V41ExactUndoHeader) == 64u, "V41ExactUndoHeader must be exactly 64 B");

// Alignment helpers
inline constexpr size_t align_up_16k(size_t n) {
    return (n + kPageAlignBytes - 1u) & ~(kPageAlignBytes - 1u);
}

inline bool is_16k_aligned_ptr(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & (kPageAlignBytes - 1u)) == 0u;
}

inline constexpr bool is_16k_aligned_val(uint64_t v) {
    return (v & (kPageAlignBytes - 1u)) == 0u;
}

inline constexpr size_t footer_padded_bytes(size_t entry_count) {
    return align_up_16k(sizeof(V41CommitFooterHead) + entry_count * sizeof(V41ExtentEntry) + sizeof(V41CommitTrailer));
}

// Castagnoli CRC-32C (polynomial 0x82F63B78u, ARMv8 __crc32cd/__crc32cb hardware accelerated)
uint32_t crc32c_serial(const uint8_t* data, size_t len, uint32_t init_crc = 0u);
uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, size_t len2);
uint32_t crc32c_4way(const uint8_t* data, size_t len, uint32_t init_crc = 0u);

// Header/footer checksum helpers
void finalize_seg_header_crc(V41SegHeader& hdr);
bool verify_seg_header(const V41SegHeader& hdr);
void finalize_boundary_meta_crc(V41BoundaryMeta& meta);
bool verify_boundary_meta(const V41BoundaryMeta& meta);
void finalize_undo_header_crc(V41ExactUndoHeader& hdr);
bool verify_undo_header(const V41ExactUndoHeader& hdr);

}  // namespace omlx::v41_arena
