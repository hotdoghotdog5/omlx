// SPDX-License-Identifier: MIT
// UP4-P4: Native C++/ObjC++ AppleT6050dCLPC 6-Channel IOReport Energy Reader.
// Pure-CPU, zero Metal, zero GPU, zero ANE. Safe to call from any thread.

#pragma once

#include <cstdint>
#include <string>

namespace v41 {

struct ClpcPowerSample {
    bool ok = false;
    bool is_live = false;
    std::string error;
    std::string bundle_id;
    uint64_t registry_entry_id = 0;
    double dt_s = 0.0;
    double cpu_w = 0.0;
    double gpu_w = 0.0;
    double ane_w = 0.0;
    double dram_w = 0.0;
    double dcs_w = 0.0;
    double package_w = 0.0;
};

// Reads a validated delta sample across the 6 verified AppleT6050dCLPC energy channels:
//   CPU Energy     (16, 0x18b3010e) -> 0x1018b3010e
//   GPU Energy     (25, 0xedeca11a) -> 0x19edeca11a
//   ANE            (24, 0x188bd883) -> 0x18188bd883
//   DRAM           (26, 0xa33196f9) -> 0x1aa33196f9
//   DCS            (27, 0x0b3c717e) -> 0x1b0b3c717e
//   Package Energy ( 9, 0x9ee79a95) -> 0x99ee79a95 (PD0R < 290 W guard)
// First call initializes the subscription baseline and returns ok=false with error="initializing".
// Subsequent calls compute exact delta_watts enforcing fmt==1, unit_scale_j()>0, and raw>=0.
ClpcPowerSample read_clpc_power_snapshot();

} // namespace v41
