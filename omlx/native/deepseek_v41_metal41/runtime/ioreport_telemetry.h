// SPDX-License-Identifier: MIT
// Pillar NP-1: Split Rootless AppleT6050dCLPC (nJ) Energy Sampler +
//              Async Targeted IOReport Residency Sampler (GPU Stats + SoC Stats)
//
// Design invariants (RT1-D1-05 + RT2-w01 live macOS 27.2.1 Mac17,15 verification):
//   1. Sampler A (`ClpcEnergySampler`, ~0.09-0.20 ms, hot-window safe, rootless euid!=0):
//      - Discovers `AppleCLPC` via IOKit (`com.apple.driver.AppleT6050dCLPC` on M5 Ultra).
//      - Synthesizes the 6 hidden `CLPC / Energy Counters` channels in `nJ`:
//          CPU Energy      (index=16, key=0x18b3010e)
//          GPU Energy      (index=25, key=0xedeca11a)
//          ANE             (index=24, key=0x188bd883)
//          DRAM            (index=26, key=0xa33196f9)
//          DCS             (index=27, key=0x0b3c717e)
//          Package Energy  (index=9,  key=0x9ee79a95)
//      - NEVER reads frozen macOS 27 `Energy Model` mJ channels or SMC PSTR/PDTR (`stats#3813`).
//   2. Sampler B (`IoReportResidencySampler`, ~20 ms sample, async >=1 s poll OFF hot path):
//      - Subscribes strictly to targeted `"GPU Stats"` + `"SoC Stats"`.
//      - Captures `GPUPH` INCLUDING `OFF` (reports both `p13_incl_off_pct` and `p13_active_pct`,
//        plus `off_pct`, `p9_12_incl_off_pct`, `p3_4_incl_off_pct`), `BSTGPUPH`, `GPU_CLTM`,
//        `PMU_RC`, and ALL 32 `DIE_{0,1}_{,GFX_}DCS_F1..F8` residency channels (`F8` = peak).
//      - NEVER reads `IOAccelerator` `Device Utilization %` (`stats#3812`) or `PSTR/PDTR`.
//      - Serializes JSON strictly via `std::ostringstream` (ZERO fixed 320B/512B buffer caps!).

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace v41 {

struct ClpcChannelKey {
    uint32_t index = 0u;
    uint32_t key = 0u;
    const char* name = "";
    constexpr uint64_t full_id() const noexcept {
        return (static_cast<uint64_t>(index) << 32) | static_cast<uint64_t>(key);
    }
};

// Live-verified AppleT6050dCLPC (M5 Ultra Mac17,15, macOS 27.2.1) nJ channel keys
inline constexpr ClpcChannelKey kAppleT6050dClpcChannels[6] = {
    {16u, 0x18b3010eu, "CPU Energy"},
    {25u, 0xedeca11au, "GPU Energy"},
    {24u, 0x188bd883u, "ANE"},
    {26u, 0xa33196f9u, "DRAM"},
    {27u, 0x0b3c717eu, "DCS"},
    { 9u, 0x9ee79a95u, "Package Energy"},
};

inline constexpr uint32_t kDcsExpectedChannelCount = 32u; // DIE_{0,1}_{,GFX_}DCS_F1..F8
inline constexpr uint32_t kDefaultResidencyPollIntervalMs = 1000u;

struct ClpcEnergyDelta {
    bool valid = false;
    bool using_apple_clpc = false;
    std::string error;
    std::string driver_bundle_id;
    std::string name_matched;
    uint64_t registry_entry_id = 0ULL;

    double dt_s = 0.0;
    double sample_start_ms = 0.0;
    double sample_end_ms = 0.0;

    int64_t cpu_nj = 0;
    int64_t gpu_nj = 0;
    int64_t ane_nj = 0;
    int64_t dram_nj = 0;
    int64_t dcs_nj = 0;
    int64_t pkg_nj = 0;

    double cpu_w = 0.0;
    double gpu_w = 0.0;
    double ane_w = 0.0;
    double dram_w = 0.0;
    double dcs_w = 0.0;
    double pkg_w = 0.0;

    std::string to_json() const;
};

struct IoReportResidencySnapshot {
    bool valid = false;
    std::string error;
    uint64_t sample_seq = 0ULL;
    double dt_s = 0.0;
    double s0_ms = 0.0;
    double s1_ms = 0.0;

    // GPUPH (incl. OFF so OFF% is never hidden and P13% is never inflated!)
    double off_pct = 0.0;
    double p13_incl_off_pct = 0.0;
    double p13_active_pct = 0.0;
    double p9_12_incl_off_pct = 0.0;
    double p3_4_incl_off_pct = 0.0;

    // BSTGPUPH, GPU_CLTM, PMU_RC
    double bst_p13_pct = 0.0;
    double no_cltm_pct = 0.0;
    double pmu_rc_none_pct = 0.0;

    // Full state residency maps (state_name -> pct in [0, 100])
    std::map<std::string, double> gpuph_states;
    std::map<std::string, double> bstgpuph_states;
    std::map<std::string, double> gpu_cltm_states;
    std::map<std::string, double> pmu_rc_states;

    // All 32 DIE_{0,1}_{,GFX_}DCS_F1..F8 residency percentages (active/ACT residency)
    std::map<std::string, double> dcs_residency_pct;
    uint32_t dcs_channels_observed = 0u;

    std::string to_json() const;
};

// Sampler A: Rootless ~0.15 ms AppleT6050dCLPC nJ energy sampler (safe inside tight windows)
class ClpcEnergySampler {
public:
    ClpcEnergySampler();
    ~ClpcEnergySampler();

    ClpcEnergySampler(const ClpcEnergySampler&) = delete;
    ClpcEnergySampler& operator=(const ClpcEnergySampler&) = delete;

    bool init(std::string* err_out = nullptr);
    bool is_ready() const noexcept;
    std::string driver_bundle_id() const;
    uint64_t registry_entry_id() const noexcept;

    // Two-phase window measurement: begin_window() -> workload -> end_window()
    bool begin_window(std::string* err_out = nullptr);
    ClpcEnergyDelta end_window();

    // Blocking convenience sample over window_ms
    ClpcEnergyDelta sample_window(uint32_t window_ms = 50u);

    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Sampler B: Async >=1 s targeted IOReport residency sampler ("GPU Stats" + "SoC Stats")
class IoReportResidencySampler {
public:
    IoReportResidencySampler();
    ~IoReportResidencySampler();

    IoReportResidencySampler(const IoReportResidencySampler&) = delete;
    IoReportResidencySampler& operator=(const IoReportResidencySampler&) = delete;

    bool init(std::string* err_out = nullptr);
    bool is_ready() const noexcept;

    // Start/stop background async poller (enforces interval_ms >= 1000 ms to stay OFF hot path)
    bool start_async(uint32_t interval_ms = kDefaultResidencyPollIntervalMs, std::string* err_out = nullptr);
    void stop_async();
    bool is_running() const noexcept;

    // Latest cached async snapshot (non-blocking O(1) read)
    IoReportResidencySnapshot latest_snapshot() const;

    // Synchronous single-window sample (for offline diagnostics/tests)
    IoReportResidencySnapshot sample_once(uint32_t window_ms = 100u);

    void close();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Pure-CPU helper to parse a GPUPH state residency map into canonical summary metrics
// (shared by live IOReport reader and pure-CPU unit tests).
void summarize_gpuph_residency(
    const std::map<std::string, int64_t>& raw_ticks,
    IoReportResidencySnapshot& out);

} // namespace v41
