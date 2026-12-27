// SPDX-License-Identifier: MIT
// Campaign UP-3 Pillar UP3-P10b: Static 20L Split-N I=1536 (768/die) Lossless FP16
// ANE Bank + Tier 3 L14.engram.wkv + Safe MIL SiLU + libIOReport CLPC Telemetry.
//
// Binding v3 Specification (RT2-D4-07, RT2-D4-08, RT2-D4-13, RT2-D4-18):
//   - Primary ANE bank: static 20L split-N I=1536 (768/die) lossless FP16
//     (2 compiles total, 0.8789 GiB total, 22.50 MiB/die < 32 MiB SRAM).
//   - Tier 3: L14.engram.wkv (0.293 GiB FP16, GPU-side FP32 sw unscale,
//     12L RAM ECF4 window / 14L Disk-Stream window, gated OFF on has_img==true).
//   - Safe MIL SiLU: clip(gc, -18.0, 10.0) + 0.5*gc*(1+tanh(0.5*gc)) OR
//     gc*sigmoid(gc) — NEVER 1/(1+exp(-gc)) or unguarded exp(-gc)!
//   - sx <= 2^14 factor split (GPU fallback for >= 2^22).
//   - Gated on W0-UP3-H4 threshold until live silicon probe clears.

#pragma once

#include "../include/v41_metal41_abi.h"

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#endif

namespace v41::up3_p10 {

// Canonical UP3-P10b static bank constants (RT2-D4-08).
inline constexpr uint32_t kAnePrimaryLayers = 20u;
inline constexpr uint32_t kAnePrimaryHiddenDim = 5120u;
inline constexpr uint32_t kAnePrimaryInterTotal = 1536u;
inline constexpr uint32_t kAnePrimaryInterPerDie = kAnePrimaryInterTotal / 2u; // 768
inline constexpr uint32_t kAnePrimaryCompiles = 2u;
inline constexpr uint64_t kAnePrimaryDieSramBytes =
    uint64_t(3u) * kAnePrimaryHiddenDim * kAnePrimaryInterPerDie * sizeof(uint16_t); // 23,592,960 B = 22.50 MiB
inline constexpr uint64_t kAneSramHardCapBytes = 32ULL << 20;                        // 32 MiB
inline constexpr uint64_t kAnePrimaryBankTotalBytes =
    uint64_t(kAnePrimaryLayers) * uint64_t(2u) * kAnePrimaryDieSramBytes; // 943,718,400 B = 0.87890625 GiB

// Tier 3 L14.engram.wkv FP16 constants (RT2-D4-07, RT2-D4-08, RT2-D4-12).
inline constexpr uint32_t kAneEngramL14Layer = 14u;
inline constexpr uint64_t kAneL14EngramWkvBytes =
    uint64_t(kEngramWkvIn) * uint64_t(kEngramWkvOut) * sizeof(uint16_t); // 314,572,800 B = 0.29296875 GiB
inline constexpr uint32_t kAneL14WindowLayersRamEcf4 = 12u;
inline constexpr uint32_t kAneL14WindowLayersDiskStream = 14u;

// Q15.16 sx exponent factoring limits (RT2-D4-07).
inline constexpr float kAneSxMilMaxSafe = 16384.0f;       // 2^14
inline constexpr float kAneSxGpuFallbackMin = 4194304.0f; // 2^22

// Verified live AppleCLPC Energy Counters channel ID (RT2-D4-13 / RT2-D4-18).
inline constexpr uint64_t kClpcPackageEnergyChannelId = 0x99ee79a95ULL;

enum class AneSiluMode : uint32_t {
    kTanh5Op = 0u,    // clip(-18,10) + 0.5*gc*(1+tanh(0.5*gc)) [k2_horizon/ane_prefill.py:72-76]
    kSigmoid3Op = 1u, // clip(-18,10) + gc*sigmoid(gc) [33-pt ANE LUT]
};

enum class AneKTileMode : uint32_t {
    kFull5120 = 0u,
    kSplit2x2560 = 1u, // rustane dim=5120 cliff avoidance sweep
};

struct AneSxFactorPlan {
    float sx_mil = 1.0f;        // Always <= 2^14 when !route_to_gpu
    float sx_gpu_post = 1.0f;   // Applied on GPU in FP32/BF16
    bool route_to_gpu = false;  // True when |sx| >= 2^22 or non-finite
};

struct AneW0H4GateState {
    bool ane_threshold_cleared = false; // Default OFF until W0-UP3-H4 clears silicon!
    bool l14_engram_cleared = false;
    bool dual_die_non_aliasing_ok = false;
    bool r1_r5_zero_nan_ok = false;
    double measured_i1536_tflops = 0.0;
    double measured_l14_tflops = 0.0;
    double pair_over_solo_ratio = 0.0;
    double clpc_soak_droop_pct = 0.0;
};

struct ClpcEnergySample {
    bool valid = false;
    uint64_t pkg_energy_nj = 0ULL;
    uint64_t dynamic_channel_count = 0ULL;
    double sample_cost_ms = 0.0;
    std::string group_name = "CLPC";
    std::string subgroup_name = "Energy Counters";
    std::vector<std::pair<std::string, int64_t>> channels;
};

// Pure math helper: split sx so MIL-side scale <= 2^14, or route >= 2^22 / non-finite to GPU.
AneSxFactorPlan plan_ane_sx_factoring(float abs_sx) noexcept;

// Generate canonical static FP16 SwiGLU-down MIL using safe tanh or sigmoid SiLU.
// Never emits 1/(1+exp(-gc)) or unguarded exp(-gc).
std::string generate_safe_swiglu_down_mil(
    uint32_t hidden_dim,
    uint32_t inter_per_die,
    uint32_t seq_len,
    uint64_t w1_off,
    uint64_t w3_off,
    uint64_t w2_off,
    AneSiluMode silu_mode = AneSiluMode::kTanh5Op,
    AneKTileMode k_tile_mode = AneKTileMode::kSplit2x2560);

// Generate Tier 3 L14.engram.wkv MIL (GPU performs FP32 sw unscale!).
std::string generate_l14_engram_wkv_mil(
    uint32_t seq_len,
    uint64_t wkv_off,
    AneKTileMode k_tile_mode = AneKTileMode::kSplit2x2560);

// Rootless libIOReport sampler subscribing to "CLPC" / "Energy Counters".
class ClpcEnergyMonitor {
public:
    ClpcEnergyMonitor();
    ~ClpcEnergyMonitor();

    ClpcEnergyMonitor(const ClpcEnergyMonitor&) = delete;
    ClpcEnergyMonitor& operator=(const ClpcEnergyMonitor&) = delete;

    bool init(std::string* err_out = nullptr);
    ClpcEnergySample sample_delta();
    bool ready() const noexcept { return ready_; }

private:
    bool ready_ = false;
    void* subscription_ = nullptr;
    void* subbed_channels_ = nullptr;
    void* prev_samples_ = nullptr;
};

// Static 20L ANE Bank controller wired into IntegratedForwardEngine.
class AneStaticBankController {
public:
    AneStaticBankController() = default;

    void set_w0_h4_gate_result(const AneW0H4GateState& state) noexcept;
    const AneW0H4GateState& gate_state() const noexcept { return gate_; }

    bool can_dispatch_shared_expert(uint32_t layer_idx, bool has_img, float abs_sx) const noexcept;
    bool can_dispatch_l14_engram(bool has_img, bool ram_ecf4_mode, uint32_t* window_layers_out = nullptr) const noexcept;

    // Validate SRAM / byte budgets before compiling the 2-compile static 20L bank.
    static bool validate_primary_bank_budget(std::string* err_out = nullptr);

#ifdef __OBJC__
    // ARC-safe CFTypeRef + __bridge_transfer IOSurface -> MTLBuffer wrapper.
    static id<MTLBuffer> wrap_iosurface_arc_safe(id<MTLDevice> dev, IOSurfaceRef surf);
#endif

private:
    AneW0H4GateState gate_{};
};

} // namespace v41::up3_p10
