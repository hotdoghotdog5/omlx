// SPDX-License-Identifier: MIT
// Pillar NP-10: Bit-Exact Canon-Mag-tANS12_2s (153.004 GiB, -6.592 GiB), 2s_Par backup (154.434 GiB),
//               Huff8 32-stream embed_tokens (888.642 MB, -105.361 MB, u64 bit-63 wide_hdr escape),
//               and W0-D4-4 Gated FP6_E2M3_nz_03125 / nz_0625_MSE / L1(2s)+L14(FP6_nz) codecs.
// Canonical ABI: ../include/v41_metal41_abi.h (zero hand-mirrored structs).

#pragma once

#include "../include/v41_metal41_abi.h"
#include "ecf4_engram_pack.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace omlx::v41::codecs {

// ============================================================================
// 1. NP-10 Engram Codec Routing Policy (PREFERENCES_LOCKED_v25 DEV-04)
// ============================================================================
enum class Np10EngramCodecKind : uint8_t {
    kEcf4Meta3_4s       = 0u, // Wave 1 fallback / baseline (158.140 GiB, 7 sets)
    kTans12_2s          = 1u, // NP-10 primary Track A default (153.004 GiB, 7 sets, bit_diffs=0)
    kTans12_2sPar       = 2u, // Backup 2T/row 5B hdr (154.434 GiB, 7 sets, bit_diffs=0)
    kFp6E2m3Nz03125     = 3u, // GATED (W0-D4-4 / TB-3): 137.513 GiB, 6 sets, 0.000% z_uf
    kFp6E2m3Nz0625Mse   = 4u, // GATED (W0-D4-4 / TB-3): 137.513 GiB, 6 sets, MSE s2
    kHybridL1TansL14Fp6 = 5u, // GATED (W0-D4-4 / TB-3): 145.190 GiB, 7 sets, L1 lossless + L14 FP6_nz
};

enum class Np10EngramDispatchPath : uint8_t {
    kQEngOverlapSideQueue = 0u, // M <= 256: q_eng side MTL4CommandQueue + MTLEvent (hides L1 behind L0, L14 behind L1..13)
    kInlineSerialOnQ4     = 1u, // M > 256 (incl. M=4096 prefill): inline serial on q4 (avoids +0.82 ms q_eng contention!)
    kDeferredL14Only      = 2u, // Layered Prefill: run L1 immediately, defer L14 via engram_row_ids[1] (384 KiB)
};

// Exact PREFERENCES_LOCKED_v25 routing rule:
//   - Decode / verify M <= 256: q_eng side queue overlap
//   - Prefill M > 256 (incl. M=4096): inline serial tANS12_2s (0.247 ms)
inline Np10EngramDispatchPath select_np10_engram_dispatch_path(
    uint32_t m_tokens,
    bool is_prefill,
    bool layered_prefill_defer_l14 = false) noexcept
{
    if (layered_prefill_defer_l14) {
        return Np10EngramDispatchPath::kDeferredL14Only;
    }
    if (!is_prefill && m_tokens <= kMaxBatch) {
        return Np10EngramDispatchPath::kQEngOverlapSideQueue;
    }
    if (is_prefill && m_tokens <= kMaxBatch) {
        return Np10EngramDispatchPath::kQEngOverlapSideQueue;
    }
    return Np10EngramDispatchPath::kInlineSerialOnQ4;
}

inline bool np10_engram_codec_is_lossless(Np10EngramCodecKind kind) noexcept {
    return kind == Np10EngramCodecKind::kEcf4Meta3_4s ||
           kind == Np10EngramCodecKind::kTans12_2s ||
           kind == Np10EngramCodecKind::kTans12_2sPar;
}

// ============================================================================
// 2. Canon-Mag-tANS12_2s (3 B hdr, 1T/row) & tANS12_2s_Par (5 B hdr, 2T/row)
//    - L = 4096 (logL = 12)
//    - Strict uint32_t per-symbol nb<=16 refill (ZERO 64-bit ALU in MSL 4.1!)
//    - >= 150 direct canonical BF16 magnitudes + active raw-15b esc_sym!
//    - Incompressible sign_u32[8] (H_sign = 0.999996)
// ============================================================================
static constexpr uint32_t kTans12L           = 4096u;
static constexpr uint32_t kTans12LogL        = 12u;
static constexpr uint32_t kTans12SbRows      = 128u;
static constexpr uint32_t kTans12MinDirect   = 150u;
static constexpr uint32_t kTans12GuardBytes  = 64u;

struct Tans12Model {
    uint32_t esc_sym = 0u;                       // >= 150 when >= 150 distinct mags observed (or n_direct)
    std::vector<uint16_t> mag_bf16;              // [esc_sym + 1] canonical 15-bit BF16 magnitudes (bit 15 == 0)
    std::array<int32_t, 32768> mag_to_sym{};     // exact lookup: -1 => esc_sym
    std::vector<uint32_t> freq;                  // sum(freq) == 4096, freq[s] >= 1 for ALL s incl. esc_sym!
    std::vector<uint32_t> dec_lut;               // [4096]: sym:8 | (nb:4<<8) | (next_base:12<<16)
    std::vector<std::vector<uint32_t>> sym_states;
};

// Builds a canonical magnitude tANS-12 model from real FP8+UE8M0 Engram rows.
// Guarantees esc_sym has freq >= 1 so ANY unseen BF16 magnitude round-trips bit-exactly!
// When max_direct_mags == 0, includes all observed distinct magnitudes up to 254 (default caps at 254
// so esc_sym <= 254 fits in uint8_t sym field of dec_lut!).
Tans12Model build_tans12_model_from_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    uint32_t max_direct_mags = 254u);

// Builds a canonical magnitude tANS-12 model directly from BF16 bits [num_rows, 256] (for synthetic/esc tests).
Tans12Model build_tans12_model_from_bf16(
    const uint16_t* rows_bf16,
    uint32_t num_rows,
    uint32_t max_direct_mags = 254u);

struct Tans12_2sPacked {
    uint32_t num_rows = 0;
    bool parallel_2t = false;                    // false: 3B hdr (1T/row), true: 5B hdr w/ u16 boff1 (2T/row)
    uint32_t esc_sym = 0;
    std::vector<uint32_t> sign_u32;              // [num_rows * 8] (32 B/row)
    std::vector<uint8_t> tans_stream;            // superblock-128 packed + 64 zero guard bytes
    std::vector<uint64_t> sb128_offsets;         // [ceil(num_rows / 128) + 1]
    std::vector<uint16_t> u16_deltas;            // [num_rows] byte offset within sb128
    std::vector<uint32_t> tans_lut;              // [4096]
    std::vector<uint16_t> mag_bf16;              // [esc_sym + 1]
    uint64_t total_escapes = 0;
    uint64_t payload_bytes = 0;                  // excl. trailing guard bytes
};

// Multi-threaded packer for Canon-Mag-tANS12_2s (parallel_2t=false) or 2s_Par (parallel_2t=true).
// Throws std::overflow_error if any sb128 delta exceeds 65,535 B or boff1 exceeds 65,535 bits.
Tans12_2sPacked pack_tans12_2s_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    const Tans12Model& model,
    bool parallel_2t = false,
    uint32_t num_threads = 0);

// Direct BF16 packer (useful for esc_sym adversarial stress tests).
Tans12_2sPacked pack_tans12_2s_bf16_rows(
    const uint16_t* rows_bf16,
    uint32_t num_rows,
    const Tans12Model& model,
    bool parallel_2t = false,
    uint32_t num_threads = 0);

// Bit-exact CPU decoder matching MSL 4.1 k_w0eng_tans12_2s / _par (uint32_t per-sym nb<=16 refill!).
void unpack_tans12_2s_row_bf16(
    const Tans12_2sPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

// Returns total BF16 bit mismatches (must be 0).
size_t verify_tans12_2s_exact(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    const Tans12_2sPacked& packed);

uint64_t tans12_2s_footprint_bytes(const Tans12_2sPacked& packed);

// ============================================================================
// 3. Huff8 32-Stream embed_tokens (888.642 MB, -105.361 MB)
//    - 31 x u8 lengths + native @air.simd_prefix_exclusive_sum.u.i32
//    - u64 row_off_f bit-63 wide_hdr escape -> 31 x u16 lengths (up to 65,535 B/stream lossless!)
//    - 256-entry uint16_t huff_lut: sym:8 | (len:4<<8) | (is_esc:1<<12)
// ============================================================================
static constexpr uint32_t kHuff8EmbedStreams    = 32u;
static constexpr uint32_t kHuff8EmbedCols       = kDim; // 5120
static constexpr uint32_t kHuff8EmbedPerStream  = kHuff8EmbedCols / kHuff8EmbedStreams; // 160
static constexpr uint64_t kHuff8WideHdrFlag     = (1ULL << 63);
static constexpr uint32_t kHuff8GuardBytes      = 64u;

struct Huff8EmbedPacked {
    uint32_t num_rows = 0;                       // 129,280 full vocab
    std::array<uint16_t, 256> huff_lut{};        // sym:8 | (len:4<<8) | (is_esc:1<<12)
    std::array<uint8_t, 256> code_len{};         // 0 => escaped
    std::array<uint8_t, 256> code_val{};         // MSB-aligned code bits
    uint8_t esc_code_len = 0u;
    uint8_t esc_code_val = 0u;
    std::vector<uint8_t> sm_u8;                  // [num_rows * 5120] ((b>>8)&0x80)|(b&0x7F)
    std::vector<uint8_t> huff_stream;            // rows + 64 trailing zero guard bytes
    std::vector<uint64_t> row_off_f;             // [num_rows] low 63b=byte_off, bit63=wide_hdr (31x u16)
    uint64_t total_escapes = 0;
    uint64_t wide_hdr_rows = 0;
    uint32_t max_stream_bytes = 0;
    uint64_t payload_bytes = 0;
};

// Multi-threaded lossless Huff8 32-stream packer for BF16 embed_tokens [num_rows, 5120].
// Pass force_wide_hdr_threshold <= 255 in unit tests to exercise the bit-63 wide_hdr escape path!
Huff8EmbedPacked pack_huff8_embed_rows(
    const uint16_t* embed_bf16,
    uint32_t num_rows,
    uint32_t num_threads = 0,
    uint32_t wide_hdr_threshold = 255u);

void unpack_huff8_embed_row_bf16(
    const Huff8EmbedPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[kDim]);

size_t verify_huff8_embed_exact(
    const uint16_t* embed_bf16,
    const Huff8EmbedPacked& packed);

uint64_t huff8_embed_footprint_bytes(const Huff8EmbedPacked& packed);

// ============================================================================
// 4. W0-D4-4 GATED FP6_E2M3_nz_03125 / nz_0625_MSE (192.25 B/row, 6 sets)
//    - 1-ushort LUT edit: pos[0] = 0.03125f (3.072% -> 0.000% exact zeros, +0.240 dB!)
//    - 64 B constant mag_lut32 (or 256 B pre-scaled mag_lut128[4*32] BF16!)
//    - Strictly gated out of Track A default pending W0-D4-4 40L Gate 2 KLD!
// ============================================================================
struct Fp6E2m3NzPacked {
    uint32_t num_rows = 0;
    uint8_t base_exp = 125u;                     // {125,126,127,128} => {0.25, 0.5, 1.0, 2.0}
    float pos0_floor = 0.03125f;                 // 0.03125f (b125) or 0.0625f (MSE)
    bool use_mse_scale = false;
    std::array<float, 32> pos_lut32{};
    std::array<uint16_t, 128> mag_bf16_lut128{}; // [(s2 << 5) | mag_idx] exact BF16 magnitude (bit15==0)
    std::vector<uint8_t> pk6;                    // [num_rows * 192] (4x 6-bit codes per 3 bytes)
    std::vector<uint8_t> scales_2b;              // [ceil(num_rows / 4)] (4x 2-bit scales per byte)
    uint64_t zero_underflow = 0;
    uint64_t clip_elems = 0;
    double sqnr_db = 0.0;
    double max_abs_err = 0.0;
};

Fp6E2m3NzPacked pack_fp6_e2m3_nz_rows(
    const uint8_t* w_fp8,
    const uint8_t* s8_ue8m0,
    uint32_t num_rows,
    float pos0_floor = 0.03125f,
    bool use_mse_scale = false,
    uint8_t base_exp = 125u,
    uint32_t num_threads = 0);

void unpack_fp6_e2m3_nz_row_bf16(
    const Fp6E2m3NzPacked& packed,
    uint32_t row_id,
    uint16_t out_bf16[256]);

uint64_t fp6_e2m3_nz_footprint_bytes(const Fp6E2m3NzPacked& packed);

} // namespace omlx::v41::codecs
