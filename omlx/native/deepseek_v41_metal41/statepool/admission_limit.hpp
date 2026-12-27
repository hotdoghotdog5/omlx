// SPDX-License-Identifier: Apache-2.0
// Pure-C++20 helper shared by StatePoolManager::admission_page_limit_locked()
// and CPU unit tests (UP7-P6 sglang#59107 split staging/resident quotas).

#pragma once

#include <algorithm>
#include <cstdint>

namespace omlx::statepool {

inline constexpr uint64_t kFrozenCommittingStagingPages = 65536ULL;
inline constexpr uint64_t kUnifiedPinWatermarkPct = 85ULL;

inline constexpr uint32_t compute_admission_page_limit(
    uint32_t n_kv_pages_cap,
    uint32_t admission_watermark_pct) noexcept {
    const uint32_t pct = std::min<uint32_t>(admission_watermark_pct, 100u);
    uint64_t limit = (uint64_t(n_kv_pages_cap) * pct) / 100ULL;
    // On full multi-slab pools (>= 2 * 65,536 pages), enforce the unified 85%
    // pin watermark minus the 65,536-page (2.78125 GiB) FROZEN_COMMITTING
    // staging quota, yielding exact 24 / 29 / 34 whole disjoint 1M slots for
    // 5 / 6 / 7 slabs (491,520 / 602,931 / 714,342 pages).
    if (uint64_t(n_kv_pages_cap) >= 2ULL * kFrozenCommittingStagingPages) {
        const uint64_t unified_cap =
            (uint64_t(n_kv_pages_cap) * kUnifiedPinWatermarkPct) / 100ULL;
        const uint64_t resident_quota =
            (unified_cap > kFrozenCommittingStagingPages)
                ? (unified_cap - kFrozenCommittingStagingPages)
                : 0ULL;
        limit = std::min(limit, resident_quota);
    }
    return static_cast<uint32_t>(limit);
}

} // namespace omlx::statepool
