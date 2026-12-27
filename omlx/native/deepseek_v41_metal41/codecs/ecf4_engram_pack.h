// SPDX-License-Identifier: MIT
// Pillar 7: ECF4_BitPack (158.213 GiB, 7 sets) & ECF8_Opt Engram Codec + Format-A 1-Bit {120,119} Scales
// Canonical ABI: ../include/v41_metal41_abi.h (zero hand-mirrored structs).

#pragma once

#include "../include/v41_metal41_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace omlx::v41::codecs {

inline constexpr uint32_t kEcf4PackDefaultThreads = 28u; // NP-11: 15.54/13.67 GB/s @ 28T (> 13.1-14.0 GB/s NVMe)
inline constexpr uint32_t kEcf4PackMaxThreads = 32u;     // Leaves >= 4/36 cores free for watchdogd/vm_pageout & IO pool

struct CanonicalHuffTable {
    HuffLut lut{};
    uint8_t code_len[16]{};
    uint16_t code_val[16]{};
    // NP-11 (RT1-D1-26): 256-entry pair LUT for (e0 << 4) | e1 -> combined code (max 16 bits)
    uint32_t pair_code[256]{};
    uint8_t pair_len[256]{};
};

// Optimal Kraft-complete L<=8 Canonical Huffman codebook locked in v3 Pillar 7:
//   {13:2, 14:2, 12:3, 11:3, 15:3, 10:4, 9:6, 8:6, 7..0:8} (Kraft sum = 256/256 exact).
CanonicalHuffTable build_optimal_engram_huff_table();

// NP-11 (RT1-D1-26): Chunk-level reference scalar and live-proven NEON u64 encoders (0 bit diffs!).
void pack_chunk_ecf4_scalar(
    const CanonicalHuffTable& htbl,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t r0,
    uint32_t nrows,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint8_t* sm4_base,
    uint8_t* s1_base,
    uint16_t* u15_base,
    uint8_t* huff_out,
    uint32_t* sb_rel_offsets,
    uint32_t& out_huff_len,
    uint32_t& out_esc_rows,
    uint32_t& out_esc_sc);

void pack_chunk_ecf4_neon_u64(
    const CanonicalHuffTable& htbl,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t r0,
    uint32_t nrows,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint8_t* sm4_base,
    uint8_t* s1_base,
    uint16_t* u15_base,
    uint8_t* huff_out,
    uint32_t* sb_rel_offsets,
    uint32_t& out_huff_len,
    uint32_t& out_esc_rows,
    uint32_t& out_esc_sc);

// Persistent 28-32T ECF4 pack pool direct-to-slab encoder (zero per-call thread spawns,
// zero intermediate sm4/s1/u15 copies!). Appends compressed huff bytes into `huff_dst`
// while space permits, or seamlessly spills to `spill_huff` on synthetic high-entropy tables.
struct Ecf4DirectPackStats {
    uint64_t huff_bytes_written = 0;
    uint64_t esc_rows = 0;
    uint64_t esc_scales = 0;
    uint32_t sb_written = 0;
};

Ecf4DirectPackStats pack_ecf4_direct_to_slab_neon_u64(
    const CanonicalHuffTable& htbl,
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint8_t scale_lo,
    uint8_t scale_hi,
    uint8_t* sm4_dst,
    uint8_t* s1_dst,
    uint16_t* u15_dst,
    uint64_t* sb64_dst,
    uint8_t* huff_dst,
    size_t huff_cap,
    size_t& huff_cursor,
    bool& spilled,
    std::vector<uint8_t>& spill_huff,
    uint32_t num_threads = kEcf4PackDefaultThreads);

// Persistent 28-32T pack pool telemetry (0 spawns after one-time initialization).
uint64_t ecf4_pack_pool_spawn_count() noexcept;
uint64_t ecf4_pack_pool_dispatch_count() noexcept;

struct EcfEngramPacked {
    uint32_t num_rows = 0;
    uint8_t mode = kEngramEcf4BitPackRam; // kEngramEcf4BitPackRam (default) or kEngramEcf8OptRam
    uint8_t scale_base_lo = 119u;
    uint8_t scale_base_hi = 120u;
    HuffLut huff_lut{};

    // Co-resident sign+mantissa4 [num_rows, 128] (2x 4-bit nibbles per byte)
    std::vector<uint8_t> sm4_table;
    // Variable-length stream per row:
    //   [Optional Format-A inline scale esc: emask(1B) + evals[popcount(emask)]]
    //   [Header: 4B u32 (10+11+11b) for ECF4_BitPack, OR 7B sub_off[1..7] for ECF8_Opt]
    //   [Huffman exponent bitstream]
    // Trailing 64 zero guard bytes for safe 32-bit MSB reservoir preload.
    std::vector<uint8_t> huff_stream;
    // Superblock-64 byte offsets: [ceil(num_rows / 64) + 1]
    std::vector<uint64_t> sb64_offsets;
    // Per-row u15 delta inside superblock + bit 15 (0x8000) has_scale_escape fast-skip flag
    std::vector<uint16_t> u15_deltas;
    // 1-bit base scales [num_rows]: bit b = 0 -> scale_base_hi (120), 1 -> scale_base_lo (119)
    std::vector<uint8_t> scales_1bit;

    uint64_t total_scale_escapes = 0;
    uint64_t total_escape_rows = 0;
};

// Multi-threaded ECF4_BitPack / ECF8_Opt packer for Engram FP8_E4M3 [num_rows, 256] + UE8M0 [num_rows, 8].
EcfEngramPacked pack_ecf_engram_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint8_t mode = kEngramEcf4BitPackRam,
    uint8_t scale_lo = 119u,
    uint8_t scale_hi = 120u,
    uint32_t num_threads = 0);

// Exact FP8 E4M3 * UE8M0 -> BF16 conversion (bit-exact oracle matching Metal kernel).
uint16_t fp8_e4m3_scaled_to_bf16_bits(uint8_t w_fp8, uint8_t s_ue8m0);

// Bit-exact CPU decode of a single row into 256 BF16 bits.
void unpack_ecf_engram_row_bf16(const EcfEngramPacked& packed, uint32_t row_id, uint16_t out_bf16[256]);

// Verifies all rows [0..num_rows) against raw FP8 + 8-bit UE8M0 oracle. Returns total BF16 bit mismatches (must be 0).
size_t verify_ecf_engram_exact(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const EcfEngramPacked& packed);

// Exact packed byte footprint (sm4 + huff_stream_payload + sb64_offsets + u15_deltas + scales_1bit).
uint64_t ecf_packed_footprint_bytes(const EcfEngramPacked& packed);

// 7-Set MTLResidencySet slab partition for full L1 (384,006,168) + L14 (384,016,682) Engram (22.60 GiB/set < 23 GiB).
struct Engram7SetPlan {
    uint32_t num_sets = kEngramTotalResidencySets; // 7
    std::array<uint32_t, 8> l1_row_bounds{};       // superblock-64 aligned
    std::array<uint32_t, 8> l14_row_bounds{};      // superblock-64 aligned
    std::array<uint64_t, 7> est_set_bytes{};       // paired L1 + L14 bytes per set
};

Engram7SetPlan plan_engram_7set_slabs(
    uint32_t l1_rows = kEngramL1Rows,
    uint32_t l14_rows = kEngramL14Rows,
    double avg_bytes_per_row = 221.19);

// RAM ECF4 Default + Automatic Un-map-Before-Grow SSD Spill & Explicit SSD Opt-Out Controller:
//   - Default: RAM-resident 7-set ECF4_BitPack (`kEngramEcf4BitPackRam`, 7 Engram sets, 3 KV sets)
//     per PREFERENCES_LOCKED_v12/v13 & BASELINE_LOCKED_option3b §2.
//   - Overflow: when in RAM mode and `active_kv_gib > kHybridEngramKvTriggerGiB (42 GiB)`, detaches
//     6 Engram sets (7->1) BEFORE growing KV (3->9) and invokes `on_transition_to_hybrid_ssd`
//     (wired to Pillar 1's `ResidencyArena::transition_to_hybrid_ssd()` during Integration Wave).
//   - Explicit SSD opt-out: callers starting in `kEngramHybridSsd` (state=2, 1 Engram set, 9 KV sets)
//     may promote to RAM via `promote_to_ram_if_bottleneck()` when `active_kv_gib <= kHybridEngramKvRevertGiB`.
struct HybridEngramController {
    using TransitionCallback = std::function<bool(ResidencySlabPlan*)>;

    uint8_t mode = kEngramEcf4BitPackRam; // Canonical default: RAM ECF4
    uint32_t state = 0u;                  // 0=full_ram_25, 1=detaching_engram_6, 2=hybrid_ssd_25
    uint32_t active_engram_sets = kEngramTotalResidencySets; // 7 in ECF4 RAM, 1 in Hybrid SSD
    uint32_t active_kv_sets = 3u;         // 3 in ECF4 RAM, 9 in Hybrid SSD
    bool ram_promoted_on_bottleneck = true;

    // Integration Wave hooks (wired directly to Pillar 1 ResidencyArena methods):
    TransitionCallback on_transition_to_hybrid_ssd;
    TransitionCallback on_promote_to_ram;

    void set_hybrid_transition_callback(TransitionCallback cb) {
        on_transition_to_hybrid_ssd = std::move(cb);
    }
    void set_ram_promotion_callback(TransitionCallback cb) {
        on_promote_to_ram = std::move(cb);
    }

    // Swap from disk-streamed default into 7-set ECF4 RAM ONLY if disk streaming is a measured bottleneck.
    bool promote_to_ram_if_bottleneck(
        double disk_engram_ms,
        double bottleneck_threshold_ms,
        double active_kv_gib,
        ResidencySlabPlan* plan = nullptr);

    // Explicitly transition from RAM back to disk-streamed Hybrid SSD (Un-map-Before-Grow 7->1 BEFORE 3->9).
    bool transition_to_hybrid_ssd(ResidencySlabPlan* plan = nullptr);

    // Monitor KV pressure: triggers Un-map-Before-Grow when RAM-promoted and KV > 42 GiB.
    bool update_kv_usage_gib(double active_kv_gib, ResidencySlabPlan* plan = nullptr);
};

} // namespace omlx::v41::codecs
