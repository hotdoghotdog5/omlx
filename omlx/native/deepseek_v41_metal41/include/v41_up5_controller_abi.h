// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P4 Additive Controller & Entropy ABI Header.
// ZERO edits to frozen include/v41_metal41_abi.h (R8).
// Works identically under C++20 (clang++ -std=c++20 -Wall -Wextra -Werror) AND
// Metal 4.1 (metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror).

#pragma once

#ifdef __METAL_VERSION__
  #include <metal_stdlib>
  using namespace metal;
  #define V41_UP5_CONSTEXPR constant constexpr
  #define V41_UP5_ALIGNAS(N) alignas(N)
  #define V41_UP5_STATIC_ASSERT(COND, MSG) static_assert(COND, MSG)
  #define V41_UP5_INLINE static inline
#else
  #include <cmath>
  #include <cstddef>
  #include <cstdint>
  #include <type_traits>
  #define V41_UP5_CONSTEXPR inline constexpr
  #define V41_UP5_ALIGNAS(N) alignas(N)
  #define V41_UP5_STATIC_ASSERT(COND, MSG) static_assert(COND, MSG)
  #define V41_UP5_INLINE inline
#endif

// ============================================================================
// 1. UP5-P4 CONTROLLER, ENTROPY, LATTICE & RLS CONSTANTS
// ============================================================================
#ifndef V41_UP5_CONF_LOGITS_MAX_K_DEFINED
#define V41_UP5_CONF_LOGITS_MAX_K_DEFINED
V41_UP5_CONSTEXPR uint32_t kUp5ConfLogitsMaxK          = 32u;
#endif
V41_UP5_CONSTEXPR uint32_t kUp5VerifyCaptureCapM       = 512u;
V41_UP5_CONSTEXPR uint32_t kUp5MaxBatch                = 32u;
V41_UP5_CONSTEXPR uint32_t kUp5MaxSlots                = 256u;
V41_UP5_CONSTEXPR uint32_t kUp5MaxDraftK               = 15u;   // block_size=16 => k1_cap in [0..15]
V41_UP5_CONSTEXPR uint32_t kUp5MaxBlockSize            = 16u;
V41_UP5_CONSTEXPR uint32_t kUp5ConfLogitsRingSlots     = 3u;
V41_UP5_CONSTEXPR uint32_t kUp5ConfLogitsSlotBytes     =
    kUp5MaxBatch * kUp5ConfLogitsMaxK * 4u; // 4,096 B/slot (12,288 B across 3 slots)

V41_UP5_CONSTEXPR uint32_t kUp5TileLatticeCount        = 13u;
V41_UP5_CONSTEXPR uint32_t kUp5TileLattice13[13]       = {
    16u, 32u, 48u, 64u, 96u, 128u, 144u, 160u, 192u, 256u, 320u, 384u, 512u
};

V41_UP5_CONSTEXPR uint32_t kUp5RlsDim                  = 9u;
V41_UP5_CONSTEXPR uint32_t kUp5LutBBuckets             = 8u;
V41_UP5_CONSTEXPR uint32_t kUp5LutCtxBuckets           = 5u;
V41_UP5_CONSTEXPR uint32_t kUp5LutTileBins             = 8u;
V41_UP5_CONSTEXPR uint32_t kUp5LutCells                =
    kUp5LutBBuckets * kUp5LutCtxBuckets; // 40 cells x 8 tile bins x 4 B = 1,280 B
V41_UP5_CONSTEXPR uint32_t kUp5RlsStateBytes           =
    (kUp5RlsDim * 8u) + (kUp5RlsDim * kUp5RlsDim * 8u) + (kUp5LutCells * kUp5LutTileBins * 4u); // 2,000 B

V41_UP5_CONSTEXPR float kUp5DefaultAdaServeSloMs       = 200.0f;

// Up5TargetEntropyOut::flags bitmask (all disjoint powers of 2)
V41_UP5_CONSTEXPR uint32_t kUp5EntropyFlagValid        = 1u << 0;
V41_UP5_CONSTEXPR uint32_t kUp5EntropyFlagScaled       = 1u << 1; // temperature-scaled (sv = z * inv_temp)
V41_UP5_CONSTEXPR uint32_t kUp5EntropyFlagFiltered     = 1u << 2; // top_k / top_p / min_p mask applied
V41_UP5_CONSTEXPR uint32_t kUp5EntropyFlagNonFinite    = 1u << 3; // z_max or sum_exp non-finite / empty

// Better-Wheel E2 K=0 wake-up defaults (RT2-D5-07)
V41_UP5_CONSTEXPR uint32_t kUp5K0MinProbeInterval      = 8u;
V41_UP5_CONSTEXPR uint32_t kUp5K0MaxProbeInterval      = 512u;
V41_UP5_CONSTEXPR uint32_t kUp5K0StealthCap1Pct        = 69u;
V41_UP5_CONSTEXPR uint32_t kUp5K0CooldownBase          = 32u;
V41_UP5_CONSTEXPR uint32_t kUp5K0CooldownMax           = 256u;
V41_UP5_CONSTEXPR uint32_t kUp5K0SamTriggerLen         = 4u;
V41_UP5_CONSTEXPR uint32_t kUp5K0MinStepsForDeltaH1    = 4u;
V41_UP5_CONSTEXPR float    kUp5K0DeltaH1Trigger        = -0.55f;
V41_UP5_CONSTEXPR float    kUp5K0DeltaH1Rearm          = -0.15f;
V41_UP5_CONSTEXPR float    kUp5K0H1EmaSlowDecay        = 0.94f;
V41_UP5_CONSTEXPR float    kUp5K0H1EmaSlowAlpha        = 0.06f;

// ============================================================================
// 2. ADDITIVE TARGET ENTROPY STRUCT (16 B, exact same scale/filter domain!)
// ============================================================================
#ifndef V41_UP5_TARGET_ENTROPY_OUT_DEFINED
#define V41_UP5_TARGET_ENTROPY_OUT_DEFINED
struct V41_UP5_ALIGNAS(16) Up5TargetEntropyOut {
    float    target_lse; // logsumexp(z_eff) in active scale/filter domain
    float    target_max; // max(z_eff) in active scale/filter domain (NEVER unscaled vs scaled lse!)
    float    target_H1;  // exact streaming Shannon entropy: log(S) - U/S (>= 0)
    uint32_t flags;      // kUp5EntropyFlag* bitmask
};

V41_UP5_STATIC_ASSERT(sizeof(Up5TargetEntropyOut) == 16, "Up5TargetEntropyOut must be 16 B");
V41_UP5_STATIC_ASSERT(alignof(Up5TargetEntropyOut) == 16, "Up5TargetEntropyOut must be 16 B aligned");
#endif
V41_UP5_STATIC_ASSERT(kUp5ConfLogitsMaxK == 32u, "kUp5ConfLogitsMaxK must be 32u");
V41_UP5_STATIC_ASSERT(kUp5VerifyCaptureCapM == 512u, "kUp5VerifyCaptureCapM must be 512u");
V41_UP5_STATIC_ASSERT(kUp5ConfLogitsSlotBytes == 4096u, "kUp5ConfLogitsSlotBytes must be 4096 B");
V41_UP5_STATIC_ASSERT(kUp5TileLatticeCount == 13u, "kUp5TileLatticeCount must be 13u");
V41_UP5_STATIC_ASSERT(kUp5RlsDim == 9u, "kUp5RlsDim must be 9u");
V41_UP5_STATIC_ASSERT(kUp5LutCells == 40u, "kUp5LutCells must be 40u");
V41_UP5_STATIC_ASSERT(kUp5RlsStateBytes == 2000u, "kUp5RlsStateBytes must be 2000 B");
V41_UP5_STATIC_ASSERT(
    (kUp5EntropyFlagValid & kUp5EntropyFlagScaled) == 0u &&
    (kUp5EntropyFlagValid & kUp5EntropyFlagFiltered) == 0u &&
    (kUp5EntropyFlagValid & kUp5EntropyFlagNonFinite) == 0u &&
    (kUp5EntropyFlagScaled & kUp5EntropyFlagFiltered) == 0u &&
    (kUp5EntropyFlagScaled & kUp5EntropyFlagNonFinite) == 0u &&
    (kUp5EntropyFlagFiltered & kUp5EntropyFlagNonFinite) == 0u,
    "kUp5EntropyFlag* bits must be mutually disjoint");

// ============================================================================
// 3. SHIFT-INVARIANT ENTROPY HELPERS (ZERO CANCELLATION, ZERO NATIVE BF16)
// ============================================================================
// Exact min-entropy H_inf(p) = -log(p_max) = lse - z_max >= 0 in matching domain.
V41_UP5_INLINE float up5_entropy_h_inf(float lse, float max_val) {
#ifdef __METAL_VERSION__
    if (!isfinite(lse) || !isfinite(max_val)) return 0.0f;
    const float h = lse - max_val;
    return (h > 0.0f) ? h : 0.0f;
#else
    if (!std::isfinite(lse) || !std::isfinite(max_val)) return 0.0f;
    const float h = lse - max_val;
    return (h > 0.0f) ? h : 0.0f;
#endif
}

// Exact streaming Shannon entropy H_1(p) = log(S) - U/S where:
//   S = sum_v exp(z_v - z_max) >= 1
//   U = sum_v (z_v - z_max) * exp(z_v - z_max) <= 0
// Adds two non-negative terms (log(S) >= 0 and -U/S >= 0), giving ~330x less
// FP32 rounding error at |shift| = 10,000 than (lse - U/S) - z_max.
V41_UP5_INLINE float up5_entropy_h1_from_su(float sum_exp, float sum_u) {
#ifdef __METAL_VERSION__
    if (!isfinite(sum_exp) || !isfinite(sum_u) || sum_exp <= 0.0f) return 0.0f;
    const float safe_s = max(sum_exp, 1e-38f);
    const float h = log(safe_s) - (sum_u / safe_s);
    return (isfinite(h) && h > 0.0f) ? h : 0.0f;
#else
    if (!std::isfinite(sum_exp) || !std::isfinite(sum_u) || sum_exp <= 0.0f) return 0.0f;
    const float safe_s = (sum_exp > 1e-38f) ? sum_exp : 1e-38f;
    const float h = std::log(safe_s) - (sum_u / safe_s);
    return (std::isfinite(h) && h > 0.0f) ? h : 0.0f;
#endif
}

#ifndef __METAL_VERSION__
static_assert(std::is_standard_layout_v<Up5TargetEntropyOut>, "Up5TargetEntropyOut must be standard layout");
static_assert(std::is_trivially_copyable_v<Up5TargetEntropyOut>, "Up5TargetEntropyOut must be trivially copyable");
#endif
