// SPDX-License-Identifier: MIT
// UP1-P13: Centralized cold-load packer thread resolver (C++20 host only).
// Defaults to kMaxPackThreads (24u, leaving >=12 cores free on 36-core M5 Ultra),
// env-tunable via OMLX_V41_PACK_THREADS up to kMaxPackThreadsSweepCeiling (28u),
// and clamps down to 16u under macOS VM memory pressure (WARN/CRITICAL) per R2.

#pragma once

#include "v41_metal41_abi.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <thread>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace omlx::v41 {

inline bool host_memory_pressure_elevated() noexcept {
#ifdef __APPLE__
    int level = 0;
    size_t sz = sizeof(level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &sz, nullptr, 0) == 0) {
        // 1 = NORMAL, 2 = WARN, 4 = CRITICAL
        return level >= 2;
    }
#endif
    return false;
}

inline uint32_t resolve_pack_threads_cap() noexcept {
    uint32_t cap = kMaxPackThreads;
    if (const char* env = std::getenv("OMLX_V41_PACK_THREADS")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env, &end, 10);
        if (end != env && parsed >= 1ul) {
            cap = static_cast<uint32_t>(
                std::min<unsigned long>(parsed, static_cast<unsigned long>(kMaxPackThreadsSweepCeiling)));
        }
    }
    if (host_memory_pressure_elevated()) {
        cap = std::min<uint32_t>(cap, kDiskStreamEngramMaxThreads);
    }
    return std::max<uint32_t>(1u, cap);
}

inline uint32_t resolve_v41_pack_threads(uint32_t requested, uint32_t work_items = 0u) noexcept {
    const uint32_t cap = resolve_pack_threads_cap();
    const unsigned hw_raw = std::thread::hardware_concurrency();
    const uint32_t hw = (hw_raw > 0u)
        ? std::min<uint32_t>(static_cast<uint32_t>(hw_raw), cap)
        : std::min<uint32_t>(8u, cap);
    uint32_t t = (requested == 0u) ? hw : std::min<uint32_t>(requested, cap);
    t = std::min<uint32_t>(t, hw);
    if (work_items > 0u) {
        t = std::min<uint32_t>(t, work_items);
    }
    return std::max<uint32_t>(1u, t);
}

} // namespace omlx::v41
