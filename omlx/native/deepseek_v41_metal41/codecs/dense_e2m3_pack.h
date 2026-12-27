// SPDX-License-Identifier: MIT
// Campaign UP-6 Track B Opt-In Pillar UP6-TB1:
// Single-Copy MXFP6 E2M3_H2_zero (Primary) / E2M3_H1 / Optional nz_03125 Packer
// Canonical ABI: ../include/v41_metal41_abi.h (0 B growth to P4DenseGemvArgs/P4DenseGemmArgs!).
// Strictly OFF by default behind --opt-in-dense-mxfp6-e2m3.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace omlx::v41::codecs {

// UP6-TB1 E2M3 variant selector (primary default when opted in: kE2M3H2Zero).
enum class DenseE2M3Mode : uint32_t {
    kE2M3H2Zero    = 0u, // Primary: 2 b/g32 SoA H2_lo16/hi16, exact zeros (6.0703125 b/wt)
    kE2M3H1Zero    = 1u, // Ablation: 1 b/g32 H1, exact zeros (6.0390625 b/wt)
    kE2M3H2Nz03125 = 2u, // Opt-in A/B: 2 b/g32 SoA H2, code 0 -> +-0.03125 (half2 fmax 0x0020)
    kE2M3H1Nz03125 = 3u, // Opt-in A/B: 1 b/g32 H1, code 0 -> +-0.03125
};

enum class DenseE2M3ScaleMode : uint32_t {
    kRefitS2d       = 0u, // RNE-refitted s_2d = opt_ue8m0_exp(amax_2d, 7.5)
    kReuseSOrigPlus6 = 1u, // Keep unmodified s_orig; ALU bias folded as sc_orig + 20u - d (half2: sc_orig - 92u - d)
};

inline bool e2m3_mode_is_h2(DenseE2M3Mode mode) noexcept {
    return mode == DenseE2M3Mode::kE2M3H2Zero || mode == DenseE2M3Mode::kE2M3H2Nz03125;
}

inline bool e2m3_mode_is_nz(DenseE2M3Mode mode) noexcept {
    return mode == DenseE2M3Mode::kE2M3H2Nz03125 || mode == DenseE2M3Mode::kE2M3H1Nz03125;
}

// Deterministic 128-byte-aligned single-slab byte offsets for (N, K, is_h2).
// Exact mirror of dense_mxfp8_dispatch.h::compute_e2m3_slab_layout so host packer,
// dispatcher, and Metal 4.1 kernels agree bit-for-bit with 0 B struct growth!
struct DenseE2M3SlabLayout {
    uint64_t lo4_off;        // [N, K/2] bytes: pre-permuted [k, k+16] lo4={s, m3}
    uint64_t lo4_bytes;
    uint64_t hi2_off;        // [N, K/4] bytes: pre-permuted [k, k+16] hi2={e1, e0}
    uint64_t hi2_bytes;
    uint64_t s2d_off;        // [ceil(N/32), K/32] bytes: UE8M0 2D tile scales
    uint64_t s2d_bytes;
    uint64_t delta_lo_off;   // [ceil(N/32), K/32] uint32_t: H2_lo16 (rows 0..15) or H1 (rows 0..31)
    uint64_t delta_lo_bytes;
    uint64_t delta_hi_off;   // [ceil(N/32), K/32] uint32_t: H2_hi16 (rows 16..31); 0 bytes for H1
    uint64_t delta_hi_bytes;
    uint64_t total_bytes;
};

DenseE2M3SlabLayout compute_dense_e2m3_slab_layout(
    uint32_t n_rows,
    uint32_t k_cols,
    bool is_h2) noexcept;

struct DenseE2M3PackedSlab {
    uint32_t n_rows = 0u;
    uint32_t k_cols = 0u;
    DenseE2M3Mode mode = DenseE2M3Mode::kE2M3H2Zero;
    DenseE2M3ScaleMode scale_mode = DenseE2M3ScaleMode::kRefitS2d;
    DenseE2M3SlabLayout layout{};
    std::vector<uint8_t> slab; // Single contiguous allocation containing all 5 planes
    uint8_t min_sc_eff = 255u;
    uint8_t max_sc_eff = 0u;
    uint32_t count_nan_source = 0u;
};

// Multi-threaded packer from native 2D [ceil(N/32), K/32] MXFP8 E4M3FN weights to
// single-slab pre-permuted [k, k+16] MXFP6 E2M3 (H2_zero primary / H1 / nz_03125).
// Requirements:
//   - n_rows > 0, k_cols > 0, (k_cols % 32 == 0).
//   - Rejects E4M3FN NaN bytes (0x7F/0xFF) in source weights (returns false, sets err_out).
//   - Caps worker threads at <= 16u (formal/audit_real_code.py invariant).
bool pack_dense_e2m3_from_e4m3fn(
    const uint8_t* src_e4m3,
    const uint8_t* src_s2d,
    uint32_t n_rows,
    uint32_t k_cols,
    DenseE2M3Mode mode,
    DenseE2M3ScaleMode scale_mode,
    DenseE2M3PackedSlab& out_slab,
    uint32_t num_threads = 0u,
    std::string* err_out = nullptr);

// Bit-exact CPU unpack from single slab back to float32 (matching Metal 4.1 ALU decoders
// including half2 direct scale [113..128], float [6..240], and edge [0..5]/[241..254]/s_orig+6!).
void unpack_dense_e2m3_to_f32(
    const DenseE2M3PackedSlab& packed,
    float* out_f32);

// Bit-exact CPU unpack from single slab back to BF16 RNE uint16_t matching Metal 4.1 shaders.
void unpack_dense_e2m3_to_bf16(
    const DenseE2M3PackedSlab& packed,
    uint16_t* out_bf16);

// Helper: unpack one 32-weight pre-permuted [k, k+16] E2M3 block directly to raw 6-bit codes (0..63).
void unpack_e2m3_32_codes(
    const uint32_t lo4[4],
    const uint32_t hi2[2],
    uint8_t out_codes[32]) noexcept;

// Helper: pack 32 raw 6-bit E2M3 codes into pre-permuted [k, k+16] lo4={s,m3} + hi2={e1,e0}.
void pack_e2m3_32_codes(
    const uint8_t in_codes[32],
    uint32_t out_lo4[4],
    uint32_t out_hi2[2]) noexcept;

// Helper: exact shift-fused FP8 E4M3FN -> half2 bit-pattern (verified 0/254 diffs, mask 0x3F803F80u).
inline uint32_t e4m3_x2_to_half2_fused(uint32_t p_shifted_by_8) noexcept {
    return (p_shifted_by_8 & 0x80008000u) | ((p_shifted_by_8 >> 1) & 0x3F803F80u);
}

} // namespace omlx::v41::codecs
