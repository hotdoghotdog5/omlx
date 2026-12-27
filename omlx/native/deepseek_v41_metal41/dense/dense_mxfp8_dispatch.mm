// SPDX-License-Identifier: MIT
// Pillar 4: Native 2D [32, 32] MXFP8 Dense Suite & Sole Q-RoPE Dispatcher Implementation
// Target: Apple M5 Ultra (Mac17,15), Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dense_mxfp8_dispatch.h"
#include "../codecs/dense_geo4t_pack.h"
#include "../include/v41_m41_pso_utils.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace omlx::v41::p4 {

namespace {
std::atomic<uint32_t> g_wob_swizzle_g{0u}; // 0 = lazy-init from V41_P4_WOB_SWIZZLE_G (default kP4SwizzleG20)

inline bool is_valid_wob_swizzle_g(uint32_t g) noexcept {
    return g == kP4SwizzleG8 || g == kP4SwizzleG20 || g == kP4SwizzleG32 || g == kP4SwizzleG40;
}
} // namespace

uint32_t wob_swizzle_g() noexcept {
    uint32_t v = g_wob_swizzle_g.load(std::memory_order_relaxed);
    if (v != 0u) return v;
    v = kP4SwizzleG20;
    if (const char* env = std::getenv("V41_P4_WOB_SWIZZLE_G")) {
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(env, &endp, 10);
        if (endp != env && *endp == '\0' && is_valid_wob_swizzle_g(static_cast<uint32_t>(parsed))) {
            v = static_cast<uint32_t>(parsed);
        }
    }
    g_wob_swizzle_g.store(v, std::memory_order_relaxed);
    return v;
}

bool set_wob_swizzle_g(uint32_t g) noexcept {
    if (!is_valid_wob_swizzle_g(g)) return false;
    g_wob_swizzle_g.store(g, std::memory_order_relaxed);
    return true;
}

bool p4_enable_sk5_env() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("V41_P4_ENABLE_SK5");
        return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0);
    }();
    return enabled;
}

bool p4_enable_streamk_env() noexcept {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("V41_P4_ENABLE_STREAMK");
        return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0);
    }();
    return enabled;
}

// Analytical per-die (<=24 MiB / 32 MiB SLC) optimal panel width G_N* (UP1-P03 / RT2-D5 §1.2),
// reconciled with UP6-P12 wob_swizzle_g() (default kP4SwizzleG20; overridable via V41_P4_WOB_SWIZZLE_G or OMLX_V41_P4_SWIZZLE_WO_B).
static uint32_t p4_env_u32(const char* name, uint32_t def_val) {
    const char* s = std::getenv(name);
    if (!s || !s[0]) return def_val;
    char* endp = nullptr;
    const unsigned long v = std::strtoul(s, &endp, 10);
    return (endp != s) ? static_cast<uint32_t>(v) : def_val;
}

static uint32_t select_die_optimal_swizzle_g(DenseOpKind op, uint32_t M, uint32_t K) {
    constexpr uint32_t kSwizzleG10 = 10u;
    constexpr uint32_t kSwizzleG12 = 12u;
    constexpr uint32_t kSwizzleG14 = 14u;
    constexpr uint32_t kSwizzleG16 = 16u;
    static const uint32_t kWqAG    = p4_env_u32("OMLX_V41_P4_SWIZZLE_WQ_A", kSwizzleG14);
    static const uint32_t kWoAG    = p4_env_u32("OMLX_V41_P4_SWIZZLE_WO_A", kP4SwizzleNone);
    static const uint32_t kShW13G  = p4_env_u32("OMLX_V41_P4_SWIZZLE_SH_W13", kSwizzleG12);
    static const uint32_t kEngramG = p4_env_u32("OMLX_V41_P4_SWIZZLE_ENGRAM", kSwizzleG10);
    static const uint32_t kWqBG    = p4_env_u32("OMLX_V41_P4_SWIZZLE_WQ_B", kSwizzleG16);

    switch (op) {
        case DenseOpKind::kWoAActQuant:     return kWoAG;    // default 0 (linear G_N=16 inside 16-tile group)
        case DenseOpKind::kWqAWkv:          return kWqAG;    // default 14 (optional 28)
        case DenseOpKind::kWoB: {
            static const bool has_p03_wob_env = []() {
                const char* s = std::getenv("OMLX_V41_P4_SWIZZLE_WO_B");
                return s != nullptr && s[0] != '\0';
            }();
            static const uint32_t kWoBEnvG = p4_env_u32("OMLX_V41_P4_SWIZZLE_WO_B", kP4SwizzleG20);
            return has_p03_wob_env ? kWoBEnvG : wob_swizzle_g();
        }
        case DenseOpKind::kSharedW13:
        case DenseOpKind::kSharedW13SwiGLU: return kShW13G;  // default 12
        case DenseOpKind::kEngramWkv:       return kEngramG; // default 10
        case DenseOpKind::kWqBRope:         return kWqBG;    // default 16
        default:
            return (M >= 512u || K >= 8192u) ? kP4SwizzleG8 : kP4SwizzleG4;
    }
}

// ============================================================================
// 1. PURE DETERMINISTIC 3-REGIME DISPATCH POLICY (NP-4 Cold-SLC Proven Table)
// ============================================================================
DenseRegimePlan select_dense_regime(
    DenseOpKind op, uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance) {
    DenseRegimePlan plan{};
    plan.use_n32_hybrid = false;
    plan.use_n4_4sg_b4 = false;
    plan.load_first = false;
    plan.use_loadfirst = false;

    // NP-5 <=1M CED Exact Invariance Override (and NP-4 RT1-D2-05/14): force uniform BM=64, SK=1, G=8 (G=0 wo_a)
    // across ALL M>=1 (incl. L35_post..L39 wedge taper and straddling chunks) for 0.000000e+00 parity!
    if (ced_exact_invariance) {
        plan.regime = (M >= 512u) ? DenseRegime::kPrefillNaxM512Plus : DenseRegime::kComputeNaxB4to256;
        plan.bm = 64u;
        plan.sk = 1u;
        plan.rows_per_tg = (op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
        plan.tg_threads = 128u;
        plan.swizzle_g = (op == DenseOpKind::kWoAActQuant) ? kP4SwizzleNone : kP4SwizzleG8;
        return plan;
    }

    auto can_split = [&](uint32_t sk) -> bool {
        return sk > 1u && (K % (sk * 64u) == 0u);
    };
    auto cap_splitk = [&](DenseRegimePlan p) -> DenseRegimePlan {
        if (p.sk > 1u) {
            const uint64_t p_cols = (op == DenseOpKind::kSharedW13SwiGLU)
                ? (uint64_t(N) * 2ULL)
                : uint64_t(N);
            if (uint64_t(p.sk) * uint64_t(M) * p_cols * 4ULL > (64ULL << 20)) {
                p.sk = 1u;
                if (p.bm == 128u) {
                    p.bm = 64u;
                    p.tg_threads = 128u;
                    p.load_first = false;
                }
            }
        }
        return p;
    };

    // Regime 1A: M == 1 Ultra-tuned B=1 Decode GEMV (keep live_2pass_woa_aq_wob; B=1 fused woa_aq pruned!)
    if (M <= 1u) {
        plan.regime = DenseRegime::kDecodeGemvB1to3;
        plan.bm = 0u;
        plan.sk = 1u;
        plan.swizzle_g = kP4SwizzleNone;
        if (op == DenseOpKind::kWoB) {
            plan.rows_per_tg = 4u;
            plan.tg_threads = 128u;
            plan.use_n32_hybrid = true;
        } else if (op == DenseOpKind::kEngramWkv) {
            plan.rows_per_tg = 8u;
            plan.tg_threads = 256u;
            plan.use_n32_hybrid = true;
        } else if (op == DenseOpKind::kWqAWkv || op == DenseOpKind::kSharedW13) {
            plan.rows_per_tg = 4u;
            plan.tg_threads = 128u;
            plan.use_n32_hybrid = true;
        } else if (op == DenseOpKind::kSharedW2) {
            plan.rows_per_tg = 32u;
            plan.tg_threads = 1024u;
            plan.use_n32_hybrid = true;
        } else if (op == DenseOpKind::kWoAActQuant) {
            plan.rows_per_tg = 4u;
            plan.tg_threads = 128u;
        } else if (op == DenseOpKind::kSharedW13SwiGLU) {
            plan.rows_per_tg = 32u;
            plan.tg_threads = 256u;
        } else if (op == DenseOpKind::kWqBRope) {
            plan.rows_per_tg = 16u;
            plan.tg_threads = 128u;
        } else {
            plan.rows_per_tg = 4u;
            plan.tg_threads = 128u;
        }
        return plan;
    }

    // Regime 1B: M = 2..4 Cold-SLC Winners (RT2-D2 Suite 5a, -1.460 ms/40L @ M=4!):
    //   - wq_a+wkv:          gemv_n4_4sg_b4 (448 TGs, 1.97x cold-DRAM win!)
    //   - wq_b:              gemv_n32_8sg_b4 (w/ inline RoPE, -0.519 ms/40L)
    //   - sh_w2:             gemv_n32_8sg_b4 (-0.096 ms/40L)
    //   - wo_b (M=2..4):     BM=16 SK=4 when N%64==0 && K%64==0 (-0.096 ms/40L @ M=4; unaligned N/K falls back to N32_8SG GEMV)
    //   - wo_a / sh_w13_swiglu: M=2..3 stays GEMV; M=4 uses BM=16 SK=4
    if (M <= 4u) {
        if (op == DenseOpKind::kWqAWkv) {
            plan.regime = DenseRegime::kDecodeGemvB1to3;
            plan.bm = 0u;
            plan.sk = 1u;
            plan.rows_per_tg = 4u;
            plan.tg_threads = 128u;
            plan.swizzle_g = kP4SwizzleNone;
            plan.use_n4_4sg_b4 = true;
            return plan;
        }
        if (op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2) {
            plan.regime = DenseRegime::kDecodeGemvB1to3;
            plan.bm = 0u;
            plan.sk = 1u;
            plan.rows_per_tg = 32u;
            plan.tg_threads = 256u;
            plan.swizzle_g = kP4SwizzleNone;
            plan.use_n32_hybrid = true;
            return plan;
        }
        if (M <= 3u && op != DenseOpKind::kWoB) {
            // Keep M=2..3 GEMV for wo_a, sh_w13_swiglu, sh_w13, indexer, engram, generic (0 OOB on unaligned N)
            plan.regime = DenseRegime::kDecodeGemvB1to3;
            plan.bm = 0u;
            plan.sk = 1u;
            plan.swizzle_g = kP4SwizzleNone;
            if (op == DenseOpKind::kWoAActQuant || op == DenseOpKind::kSharedW13SwiGLU) {
                plan.rows_per_tg = 32u;
                plan.tg_threads = 256u;
            } else {
                plan.rows_per_tg = 4u;
                plan.tg_threads = 128u;
            }
            return plan;
        }
        if (op == DenseOpKind::kWoB) {
            // M=2..4 wo_b: BM=16 SK=4 when N%64==0 && K%64==0, else N32_8SG GEMV fallback for unaligned N/K unit tests
            if ((N % 64u == 0u) && (K % 64u == 0u)) {
                plan.regime = DenseRegime::kComputeNaxB4to256;
                plan.bm = 16u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                plan.rows_per_tg = 64u;
                plan.tg_threads = 128u;
                plan.swizzle_g = (K >= 8192u) ? kP4SwizzleG8 : kP4SwizzleG4;
                return cap_splitk(plan);
            }
            plan.regime = DenseRegime::kDecodeGemvB1to3;
            plan.bm = 0u;
            plan.sk = 1u;
            plan.rows_per_tg = 32u;
            plan.tg_threads = 256u;
            plan.swizzle_g = kP4SwizzleNone;
            plan.use_n32_hybrid = true;
            return plan;
        }
        // M == 4 other ops -> BM=16 SK=4 NAX
        plan.regime = DenseRegime::kComputeNaxB4to256;
        plan.bm = 16u;
        plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
        plan.rows_per_tg = (op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
        plan.tg_threads = 128u;
        plan.swizzle_g = (op == DenseOpKind::kWoAActQuant) ? kP4SwizzleNone
                       : ((K >= 8192u) ? kP4SwizzleG8 : kP4SwizzleG4);
        return cap_splitk(plan);
    }

    // Regime 1C: M = 5..6 (RT2-D2 Suite 5a, -0.509 ms/40L):
    //   - STRICTLY wq_b -> gemv_n32_8sg_b6 (BAN b6 on ALL non-wq_b ops!)
    //   - ALL other ops -> BM=16 SK=4
    if (M <= 6u) {
        if (op == DenseOpKind::kWqBRope) {
            plan.regime = DenseRegime::kDecodeGemvB1to3;
            plan.bm = 0u;
            plan.sk = 1u;
            plan.rows_per_tg = 32u;
            plan.tg_threads = 256u;
            plan.swizzle_g = kP4SwizzleNone;
            plan.use_n32_hybrid = true;
            return plan;
        }
        plan.regime = DenseRegime::kComputeNaxB4to256;
        plan.bm = 16u;
        plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
        plan.rows_per_tg = (op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
        plan.tg_threads = 128u;
        plan.swizzle_g = (op == DenseOpKind::kWoAActQuant) ? kP4SwizzleNone
                       : ((K >= 8192u) ? kP4SwizzleG8 : kP4SwizzleG4);
        return cap_splitk(plan);
    }

    // Regime 2A: M = 7..16 (RT2-D2 Suite 5a, -0.27..-0.31 ms/40L): BM=16 SK=4 across ALL ops!
    if (M <= 16u) {
        plan.regime = DenseRegime::kComputeNaxB4to256;
        plan.bm = 16u;
        plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
        plan.rows_per_tg = (op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
        plan.tg_threads = 128u;
        plan.swizzle_g = (op == DenseOpKind::kWoAActQuant) ? kP4SwizzleNone
                       : ((K >= 8192u) ? kP4SwizzleG8 : kP4SwizzleG4);
        return cap_splitk(plan);
    }

    // Regime 3: M >= 512 Prefill (BM=64, SK=1, mandatory 16 KB tg_pool coalesced bf16 epilogue)
    if (M >= 512u) {
        plan.regime = DenseRegime::kPrefillNaxM512Plus;
        plan.bm = 64u;
        plan.sk = 1u;
        plan.rows_per_tg = (op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
        plan.tg_threads = 128u;
        plan.swizzle_g = select_die_optimal_swizzle_g(op, M, K);
        // NP-7 (RT1-D2-19): Whitelist p4 loadfirst STRICTLY to {wq_b, sh_w2} at M >= 4096!
        plan.use_loadfirst = p4_loadfirst_whitelisted(op, M);
        return plan;
    }

    // Regime 2B: M = 17..511 Cold-SLC-Proven Compute-Bound Dense NAX Suite
    plan.regime = DenseRegime::kComputeNaxB4to256;
    plan.rows_per_tg = (op == DenseOpKind::kSharedW13SwiGLU) ? 32u : 64u;
    plan.tg_threads = 128u;
    plan.swizzle_g = select_die_optimal_swizzle_g(op, M, K);

    if (M >= 321u) {
        // M in [321..511]: prefill-adjacent BM=64 SK=1 (or SK=2 on wo_b if divisible)
        plan.bm = 64u;
        plan.sk = (op == DenseOpKind::kWoB && can_split(2u)) ? 2u : 1u;
    } else if (M >= 208u) {
        // M in [208..320] (incl. M=256, RT2-D2 Suite 4a: -2.784 ms/40L!):
        //   - wo_b:     BM=128 NSG=8 SK=2 RF (-1.397 ms)
        //   - sh_w13:   BM=128 NSG=8 SK=2 LF (-0.939 ms)
        //   - sh_w2:    BM=128 NSG=8 SK=2 LF (-0.443 ms, O3B-P2 pipelined!)
        //   - wo_a:     FORBID BM=128 (+22.6% regression!) -> lock to BM=64 SK=2 RF!
        //   - wq_a+wkv: BM=32 SK=4; idx_wqb: BM=32 SK=2; wq_b/engram: BM=64 SK=1
        switch (op) {
            case DenseOpKind::kWoB:
                if (can_split(2u)) {
                    plan.bm = 128u;
                    plan.sk = 2u;
                    plan.tg_threads = 256u;
                    plan.load_first = false;
                } else {
                    plan.bm = 64u;
                    plan.sk = 1u;
                }
                break;
            case DenseOpKind::kSharedW13:
            case DenseOpKind::kSharedW13SwiGLU:
            case DenseOpKind::kSharedW2:
                if (can_split(2u)) {
                    plan.bm = 128u;
                    plan.sk = 2u;
                    plan.tg_threads = 256u;
                    plan.load_first = true;
                } else {
                    plan.bm = 64u;
                    plan.sk = 1u;
                }
                break;
            case DenseOpKind::kWoAActQuant:
                // FORBID BM=128 on strided wo_a! Lock to bm64_sk2_rf!
                plan.bm = 64u;
                plan.sk = can_split(2u) ? 2u : 1u;
                plan.load_first = false;
                break;
            case DenseOpKind::kWqAWkv:
                plan.bm = 32u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kIndexerWqB:
                plan.bm = 32u;
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            default:
                plan.bm = 64u;
                plan.sk = 1u;
                break;
        }
    } else if (M >= 161u) {
        // M in [161..207] (incl. M=192): v3 NP-4 targets M=64, 96, 128, 144, and [208..320];
        // at M=192, BM=64 SK=1 already saturates 3 full waves (240 TGs on 80 cores) without Split-K
        // reduction overhead (keeping wo_b BM=64 SK=2, idx_wqb BM=32 SK=2, wq_a+wkv BM=32 SK=4)
        // and preserves exact Gate 2 16x192 KLD parity (SK=2 verified <= 1 ULP vs FP64).
        switch (op) {
            case DenseOpKind::kWqAWkv:
                plan.bm = 32u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kWoB:
                plan.bm = 64u;
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            case DenseOpKind::kIndexerWqB:
                plan.bm = 32u;
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            default:
                plan.bm = 64u;
                plan.sk = 1u;
                break;
        }
    } else if (M >= 137u) {
        // M in [137..160] (incl. M=144, RT2-D2 Suite 4b: -3.358 ms/40L, -16.0%!):
        // Zero-pad BM=48 SK=2 RF across ALL 4 ops (wo_b, sh_w13, pipelined sh_w2, wo_a)!
        switch (op) {
            case DenseOpKind::kWqAWkv:
                plan.bm = 32u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kWoB:
            case DenseOpKind::kWoAActQuant:
            case DenseOpKind::kSharedW13:
            case DenseOpKind::kSharedW13SwiGLU:
            case DenseOpKind::kSharedW2:
            case DenseOpKind::kIndexerWqB:
                plan.bm = 48u;
                plan.sk = can_split(2u) ? 2u : 1u;
                plan.load_first = false;
                break;
            default:
                plan.bm = 48u;
                plan.sk = 1u;
                break;
        }
    } else if (M >= 113u) {
        // M in [113..136] (incl. M=128, -5.22/-5.55 ms/40L): BM=64 SK=2 (NEVER 64/1!)
        switch (op) {
            case DenseOpKind::kWqAWkv:
                plan.bm = 32u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kWoB:
            case DenseOpKind::kWoAActQuant:
            case DenseOpKind::kSharedW13:
            case DenseOpKind::kSharedW13SwiGLU:
            case DenseOpKind::kSharedW2:
            case DenseOpKind::kIndexerWqB:
                plan.bm = 64u;
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            default:
                plan.bm = 64u;
                plan.sk = 1u;
                break;
        }
    } else if (M >= 81u) {
        // M in [81..112] (incl. M=96, RT2-D2 Suite 4b: -0.303 ms/40L):
        // Keep bm32_sk2 on wo_b/sh_w13/sh_w2; ship zero-pad BM=48 SK=2 RF on wo_a!
        switch (op) {
            case DenseOpKind::kWqAWkv:
                plan.bm = 32u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kWoAActQuant:
                plan.bm = 48u;
                plan.sk = can_split(2u) ? 2u : 1u;
                plan.load_first = false;
                break;
            case DenseOpKind::kWoB:
            case DenseOpKind::kSharedW13:
            case DenseOpKind::kSharedW13SwiGLU:
            case DenseOpKind::kSharedW2:
            case DenseOpKind::kIndexerWqB:
                plan.bm = 32u;
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            default:
                plan.bm = 32u;
                plan.sk = 1u;
                break;
        }
    } else if (M >= 49u) {
        // M in [49..80] (incl. M=64, -0.62/-0.65 ms/40L): BM=64 SK=2 (NEVER 64/1!)
        switch (op) {
            case DenseOpKind::kWqAWkv:
                plan.bm = 32u;
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kWoB:
            case DenseOpKind::kWoAActQuant:
            case DenseOpKind::kSharedW13:
            case DenseOpKind::kSharedW13SwiGLU:
            case DenseOpKind::kSharedW2:
            case DenseOpKind::kIndexerWqB:
                plan.bm = 64u;
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            case DenseOpKind::kWqBRope:
                plan.bm = 64u;
                plan.sk = 1u;
                break;
            default:
                plan.bm = 64u;
                plan.sk = 1u;
                break;
        }
    } else {
        // M in [17..48] (incl. M=24, 32, 48): BM=32 + Split-K
        plan.bm = 32u;
        switch (op) {
            case DenseOpKind::kWqAWkv:
            case DenseOpKind::kWoB:
            case DenseOpKind::kSharedW13:
            case DenseOpKind::kSharedW13SwiGLU:
                plan.sk = can_split(4u) ? 4u : (can_split(2u) ? 2u : 1u);
                break;
            case DenseOpKind::kWoAActQuant:
            case DenseOpKind::kSharedW2:
            case DenseOpKind::kIndexerWqB:
            case DenseOpKind::kEngramWkv:
                plan.sk = can_split(2u) ? 2u : 1u;
                break;
            case DenseOpKind::kWqBRope:
                plan.sk = 1u;
                break;
            default: {
                const uint32_t m_tiles = (M + 31u) / 32u;
                const uint32_t n_tiles = (N + 63u) / 64u;
                const uint32_t base_tgs = m_tiles * n_tiles;
                if (base_tgs < 160u && can_split(4u)) plan.sk = 4u;
                else if (base_tgs < 320u && can_split(2u)) plan.sk = 2u;
                else plan.sk = 1u;
                break;
            }
        }
    }
    return cap_splitk(plan);
}

DenseRegimePlan select_shared_w2_concurrent_regime(
    uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance) {
    DenseRegimePlan plan = select_dense_regime(DenseOpKind::kSharedW2, M, N, K, ced_exact_invariance);
    if (ced_exact_invariance) {
        return plan; // Already BM=64, SK=1, G=8!
    }
    if (plan.regime != DenseRegime::kDecodeGemvB1to3) {
        plan.sk = 1u; // Legacy SK=1 helper (0 extra barriers & 0 B p4_splitk)
        plan.bm = (M >= 192u) ? 64u : 32u;
        plan.rows_per_tg = 64u;
        plan.tg_threads = 128u;
        plan.load_first = false;
        plan.swizzle_g = (M >= 512u || K >= 8192u) ? kP4SwizzleG8 : kP4SwizzleG4;
        plan.use_loadfirst = (plan.bm == 64u) && p4_loadfirst_whitelisted(DenseOpKind::kSharedW2, M);
    }
    return plan;
}

DenseRegimePlan select_shared_w2_pipelined_regime(
    uint32_t M, uint32_t N, uint32_t K, bool ced_exact_invariance)
{
    return select_dense_regime(DenseOpKind::kSharedW2, M, N, K, ced_exact_invariance);
}

bool dv_is_l35_post_or_later(uint32_t layer_idx, DenseOpKind op) noexcept {
    if (layer_idx >= 36u) return true;
    if (layer_idx == 35u) {
        return (op == DenseOpKind::kWoAActQuant ||
                op == DenseOpKind::kWoB ||
                op == DenseOpKind::kSharedW13 ||
                op == DenseOpKind::kSharedW13SwiGLU ||
                op == DenseOpKind::kSharedW2);
    }
    return false;
}

bool dv_should_use_raw_nax(
    uint32_t codec,
    uint32_t M,
    uint32_t m_crossover,
    bool ced_exact_invariance,
    bool is_prefill,
    uint32_t layer_idx,
    DenseOpKind op) noexcept
{
    if (codec == kDvCodecRaw) return true;
    if (M == 0u || M > m_crossover) return true;
    if (ced_exact_invariance && is_prefill && dv_is_l35_post_or_later(layer_idx, op)) {
        return true;
    }
    return false;
}

bool can_fuse_shared_w2_combine(
    uint32_t M,
    uint32_t N,
    uint32_t K,
    const DenseRegimePlan& sh_w2_plan,
    uint32_t topk) noexcept
{
    // UP6-P6 strict guard: FORBIDDEN for any M < 512 OR SK != 1 (preserves NP-4 O3B-P2 pipelined SK=2!).
    if (M < 512u) return false;
    if (sh_w2_plan.regime != DenseRegime::kPrefillNaxM512Plus) return false;
    if (sh_w2_plan.sk != 1u) return false;
    if (sh_w2_plan.bm != 64u) return false;
    if (N == 0u || (N % 64u) != 0u) return false;
    if (K == 0u || (K % 64u) != 0u) return false;
    if (topk == 0u) return false;
    return true;
}

// ============================================================================
// 2. MXFP8 vs BF16 SCOPE VALIDATOR & UE8M0 SCALE DOMAIN AUDIT
// ============================================================================
bool validate_layer_mxfp8_scope(const LayerWeightPtrs& lwp, std::string* err_out) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };

    // Core-5 MUST have non-zero FP8 weights AND non-zero 2D scales
    if (!lwp.wq_a_w || !lwp.wq_a_s2d) return fail("Missing wq_a weight or 2D scale");
    if (!lwp.wkv_w || !lwp.wkv_s2d)   return fail("Missing wkv weight or 2D scale");
    if (!lwp.wq_b_w || !lwp.wq_b_s2d) return fail("Missing wq_b weight or 2D scale");
    if (!lwp.wo_a_w || !lwp.wo_a_s2d) return fail("Missing wo_a MXFP8 weight or 2D scale (no BF16 wo_a!)");
    if (!lwp.wo_b_w || !lwp.wo_b_s2d) return fail("Missing wo_b weight or 2D scale");
    if (!lwp.shared_w1_w || !lwp.shared_w1_s2d) return fail("Missing shared_w1 weight or 2D scale");
    if (!lwp.shared_w3_w || !lwp.shared_w3_s2d) return fail("Missing shared_w3 weight or 2D scale");
    if (!lwp.shared_w2_w || !lwp.shared_w2_s2d) return fail("Missing shared_w2 weight or 2D scale");

    // Conditional MXFP8 sparse projections: engram.wkv (L1, L14) and indexer.wq_b (8L)
    if (lwp.has_engram && (!lwp.engram_wkv_w || !lwp.engram_wkv_s2d)) {
        return fail("Engram layer missing engram.wkv MXFP8 weight or 2D scale");
    }
    if (lwp.idx_src_idx != 0xFFu && (!lwp.idx_wq_b_w || !lwp.idx_wq_b_s2d)) {
        return fail("Indexer layer missing indexer.wq_b MXFP8 weight or 2D scale");
    }

    // MANDATORY v3 Pillar 4 BF16 scope: compressor.wkv/wgate & indexer.wk/weights_proj MUST stay BF16 (s2d == 0)!
    if (lwp.idx_weights_proj_s2d != 0ull) return fail("indexer.weights_proj must stay BF16 (s2d == 0)");
    if (lwp.idx_wk_s2d != 0ull)           return fail("indexer.wk must stay BF16 (s2d == 0)");
    if (lwp.comp_wkv_s2d != 0ull)         return fail("compressor.wkv must stay BF16 (s2d == 0)");
    if (lwp.comp_wgate_s2d != 0ull)       return fail("compressor.wgate must stay BF16 (s2d == 0)");

    // Only KV-source layers (L2, L8, L14, L20: idx_src_idx < kNumKvSrcLayers) own compressor/idx_wk;
    // consumer layers (L3..7, L9..13, L15..19, L21..39) carry kv_src_idx pointing to their KV source.
    const bool owns_compressor = (lwp.kv_src_idx != 0xFFu && lwp.idx_src_idx != 0xFFu && lwp.idx_src_idx < kNumKvSrcLayers);
    if (owns_compressor) {
        if (lwp.comp_wkv_w == 0ull) return fail("KV-source layer missing compressor.wkv");
        if ((lwp.dense_bf16_mask & kDenseBf16CompWkv) == 0u) return fail("dense_bf16_mask missing kDenseBf16CompWkv");
        if ((lwp.dense_bf16_mask & kDenseBf16IdxWk) == 0u)   return fail("dense_bf16_mask missing kDenseBf16IdxWk");
        if (lwp.ratio2_src_idx != 0xFFu && (lwp.dense_bf16_mask & kDenseBf16CompWgate) == 0u) {
            return fail("dense_bf16_mask missing kDenseBf16CompWgate on ratio=2 source layer");
        }
        if (lwp.ratio2_src_idx == 0xFFu && lwp.comp_wgate_w != 0ull) {
            return fail("L20 (ratio=1) must NOT carry compressor.wgate (only 3L [2,8,14] have wgate!)");
        }
    }
    if (lwp.idx_src_idx != 0xFFu && (lwp.dense_bf16_mask & kDenseBf16IdxWeightsProj) == 0u) {
        return fail("dense_bf16_mask missing kDenseBf16IdxWeightsProj");
    }
    return true;
}

ScaleDomainReport audit_mxfp8_2d_scales(const uint8_t* scales, size_t count) {
    ScaleDomainReport rep{};
    rep.min_sc = 255u;
    rep.max_sc = 0u;
    rep.count_nan_255 = 0ull;
    rep.count_outside_tgbf16_10_246 = 0ull;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t sc = scales[i];
        if (sc < rep.min_sc) rep.min_sc = sc;
        if (sc > rep.max_sc) rep.max_sc = sc;
        if (sc == 255u) {
            rep.count_nan_255++;
            rep.count_outside_tgbf16_10_246++;
        } else if (sc < 10u || sc > 246u) {
            rep.count_outside_tgbf16_10_246++;
        }
    }
    rep.all_in_tgbf16_exact_domain = (rep.count_outside_tgbf16_10_246 == 0ull);
    return rep;
}

// ============================================================================
// 3. EXACT LAYER-SPECIFIC RoPE TABLE BUILDER (10K L0..1 / 40K YaRN L2..39)
//    Matches omlx/patches/deepseek_v41/language.py::_rope_freqs & _rope_table!
// ============================================================================
void build_layer_rope_tables(
    uint32_t layer_idx,
    uint32_t max_pos,
    float* cos_out,
    float* sin_out,
    float rope_theta,
    float compress_rope_theta,
    uint32_t original_seq_len,
    float rope_factor,
    float beta_fast,
    float beta_slow)
{
    #pragma clang fp contract(off)
    constexpr uint32_t d = kRopeHeadDim; // 64
    constexpr uint32_t half_d = d / 2u;  // 32
    const bool compressed = (layer_idx >= 2u);
    const double base = compressed ? double(compress_rope_theta) : double(rope_theta);
    const uint32_t orig_len = compressed ? original_seq_len : 0u;

    float freqs[half_d];
    for (uint32_t i = 0u; i < half_d; ++i) {
        const float exp_f = float(2u * i) / float(d);
        const float pwr = float(std::pow(base, double(exp_f)));
        freqs[i] = 1.0f / pwr;
    }

    if (orig_len > 0u) {
        auto corrected = [&](double rotations) -> double {
            return double(d) * std::log(double(orig_len) / (rotations * 2.0 * M_PI)) / (2.0 * std::log(base));
        };
        const float low  = float(std::max(std::floor(corrected(double(beta_fast))), 0.0));
        const float high = float(std::min(std::ceil(corrected(double(beta_slow))), double(d - 1u)));
        const float denom = std::max(high - low, 1e-3f);
        for (uint32_t i = 0u; i < half_d; ++i) {
            const float ramp = std::clamp((float(i) - low) / denom, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            const float a = (freqs[i] / rope_factor) * (1.0f - smooth);
            const float b = freqs[i] * smooth;
            freqs[i] = a + b;
        }
    }

    for (uint32_t pos = 0u; pos < max_pos; ++pos) {
        const float pf = float(pos);
        for (uint32_t i = 0u; i < half_d; ++i) {
            const double angle = double(float(pf * freqs[i]));
            cos_out[size_t(pos) * half_d + i] = float(std::cos(angle));
            sin_out[size_t(pos) * half_d + i] = float(std::sin(angle));
        }
    }
}

void build_inline_rope_params(
    V41InlineRopeParams& out,
    float rope_theta,
    float compress_rope_theta,
    uint32_t original_seq_len,
    float rope_factor,
    float beta_fast,
    float beta_slow)
{
    #pragma clang fp contract(off)
    std::memset(&out, 0, sizeof(out));
    constexpr uint32_t d = kRopeHeadDim; // 64
    constexpr uint32_t half_d = d / 2u;  // 32

    // L0..L1: standard 10K RoPE (no YaRN compression, no mscale)
    for (uint32_t i = 0u; i < half_d; ++i) {
        const float exp_f = float(2u * i) / float(d);
        out.inv_freq_10k[i] = 1.0f / float(std::pow(double(rope_theta), double(exp_f)));
    }

    // L2..L39: 160K YaRN RoPE (compress_rope_theta=160000.0f, orig=65536, factor=16.0f, NO mscale)
    const double base_c = double(compress_rope_theta);
    for (uint32_t i = 0u; i < half_d; ++i) {
        const float exp_f = float(2u * i) / float(d);
        out.inv_freq_comp[i] = 1.0f / float(std::pow(base_c, double(exp_f)));
    }
    if (original_seq_len > 0u) {
        auto corrected = [&](double rotations) -> double {
            return double(d) * std::log(double(original_seq_len) / (rotations * 2.0 * M_PI)) / (2.0 * std::log(base_c));
        };
        const float low  = float(std::max(std::floor(corrected(double(beta_fast))), 0.0));
        const float high = float(std::min(std::ceil(corrected(double(beta_slow))), double(d - 1u)));
        const float denom = std::max(high - low, 1e-3f);
        for (uint32_t i = 0u; i < half_d; ++i) {
            const float ramp = std::clamp((float(i) - low) / denom, 0.0f, 1.0f);
            const float smooth = 1.0f - ramp;
            const float a = (out.inv_freq_comp[i] / rope_factor) * (1.0f - smooth);
            const float b = out.inv_freq_comp[i] * smooth;
            out.inv_freq_comp[i] = a + b;
        }
    }

    out.rope_theta          = rope_theta;
    out.compress_rope_theta = compress_rope_theta;
    out.rope_factor         = rope_factor;
    out.beta_fast           = beta_fast;
    out.beta_slow           = beta_slow;
    out.original_seq_len    = original_seq_len;
    out.rope_mode           = kRopeModeInlineYarn;
}

// ============================================================================
// 4. METAL 4.1 SOURCE ASSEMBLY & LIVE COMPILER HELPER
// ============================================================================
static bool read_file_to_string(const std::string& path, std::string& out, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Failed to open file: " + path;
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

static bool assemble_metal41_source(
    const std::string& abi_header_path,
    const std::string& dispatch_header_path,
    const std::string& metal_shader_path,
    std::string& combined_out,
    std::string* err_out)
{
    std::string abi_src, ocp_src, dv_src, disp_src, shader_src;
    if (!read_file_to_string(abi_header_path, abi_src, err_out)) return false;
    std::string ocp_header_path;
    std::string dv_header_path;
    const size_t slash = abi_header_path.find_last_of('/');
    if (slash != std::string::npos) {
        const std::string inc_dir = abi_header_path.substr(0, slash + 1);
        ocp_header_path = inc_dir + "v41_ocp_mx_common.h";
        dv_header_path = inc_dir + "../codecs/dense_geo4t_pack.h";
    } else {
        ocp_header_path = "v41_ocp_mx_common.h";
        dv_header_path = "../codecs/dense_geo4t_pack.h";
    }
    if (!read_file_to_string(ocp_header_path, ocp_src, err_out)) return false;
    if (!read_file_to_string(dv_header_path, dv_src, err_out)) return false;
    if (!read_file_to_string(dispatch_header_path, disp_src, err_out)) return false;
    if (!read_file_to_string(metal_shader_path, shader_src, err_out)) return false;

    // Strip #pragma once from concatenated headers so MSL 4.1 compiler emits 0 warnings
    auto strip_pragma_once = [](std::string& s) {
        const std::string needle = "#pragma once";
        size_t pos = 0;
        while ((pos = s.find(needle, pos)) != std::string::npos) {
            s.replace(pos, needle.size(), "// pragma once");
        }
    };
    strip_pragma_once(abi_src);
    strip_pragma_once(ocp_src);
    strip_pragma_once(dv_src);
    strip_pragma_once(disp_src);

    std::stringstream ss;
    ss << "#define V41_ABI_PRELOADED 1\n";
    ss << "#define V41_OCP_MX_COMMON_PRELOADED 1\n";
    ss << "#define V41_DENSE_GEO4T_PRELOADED 1\n";
    ss << "#define V41_P4_DISPATCH_PRELOADED 1\n";
    ss << abi_src << "\n";
    ss << ocp_src << "\n";
    ss << dv_src << "\n";
    ss << disp_src << "\n";
    ss << shader_src << "\n";
    combined_out = ss.str();
    return true;
}

// ============================================================================
// 5. DenseMxfp8Dispatcher IMPLEMENTATION (MTL4Compiler + MTL4ComputeCommandEncoder)
// ============================================================================
struct E2M3PsoSuite {
    bool ready = false;
    id<MTLComputePipelineState> p_gemv_n4_4sg_b1 = nil;
    id<MTLComputePipelineState> p_gemv_n4_4sg_bn = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_b1 = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_bn = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_b4 = nil;
    id<MTLComputePipelineState> p_gemv_wqb_rope_b1 = nil;
    id<MTLComputePipelineState> p_gemv_wqb_rope_bn = nil;
    id<MTLComputePipelineState> p_gemv_woa_raw_b1 = nil;
    id<MTLComputePipelineState> p_gemv_woa_aq_bn = nil;
    id<MTLComputePipelineState> p_gemv_shared_swiglu = nil;

    id<MTLComputePipelineState> p_dense_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_dense_bm64_skn = nil;
    id<MTLComputePipelineState> p_dense_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_dense_bm32_skn = nil;
    id<MTLComputePipelineState> p_dense_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_dense_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm32_skn_gm = nil;

    id<MTLComputePipelineState> p_wqb_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_wqb_bm64_skn = nil;
    id<MTLComputePipelineState> p_wqb_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_wqb_bm32_skn = nil;
    id<MTLComputePipelineState> p_wqb_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm32_skn_gm = nil;

    id<MTLComputePipelineState> p_woa_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_woa_bm64_skn = nil;
    id<MTLComputePipelineState> p_woa_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_woa_bm32_skn = nil;
    id<MTLComputePipelineState> p_woa_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_woa_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm32_skn_gm = nil;

    id<MTLComputePipelineState> p_swiglu_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_skn = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_skn = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_skn_gm = nil;
};

static inline uint32_t e2m3_suite_slot(uint32_t wfmt, bool reuse_s_orig) noexcept {
    const bool is_h2 = (wfmt == kP4FmtE2M3H2Zero || wfmt == kP4FmtE2M3H2Nz03125);
    const bool use_nz = (wfmt == kP4FmtE2M3H2Nz03125 || wfmt == kP4FmtE2M3H1Nz03125);
    return (is_h2 ? 1u : 0u) | (use_nz ? 2u : 0u) | (reuse_s_orig ? 4u : 0u);
}

struct DenseMxfp8Dispatcher::Impl {
    id<MTLDevice> dev = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTLLibrary> lib = nil;
    bool check_weight_nan = false;

    // Verification & burn PSOs
    id<MTLComputePipelineState> p_abi_smoke = nil;
    id<MTLComputePipelineState> p_audit_fp8 = nil;
    id<MTLComputePipelineState> p_audit_e2m3 = nil;
    id<MTLComputePipelineState> p_dvfs_burn = nil;

    // Regime 1: B=1..6 Cold-SLC GEMV PSOs
    id<MTLComputePipelineState> p_gemv_n4_4sg_b1 = nil;
    id<MTLComputePipelineState> p_gemv_n4_4sg_bn = nil;
    id<MTLComputePipelineState> p_gemv_n4_4sg_b4 = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_b1 = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_bn = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_b4 = nil;
    id<MTLComputePipelineState> p_gemv_n32_8sg_b4_fp8act = nil;
    id<MTLComputePipelineState> p_gemv_wqb_rope_b1 = nil;
    id<MTLComputePipelineState> p_gemv_wqb_rope_bn = nil;
    id<MTLComputePipelineState> p_gemv_wqb_rope_n32_b4 = nil;
    id<MTLComputePipelineState> p_gemv_wqb_rope_n32_b6 = nil;
    id<MTLComputePipelineState> p_gemv_woa_raw_b1 = nil;
    id<MTLComputePipelineState> p_gemv_aq_inplace_b1 = nil;
    id<MTLComputePipelineState> p_gemv_woa_aq_bn = nil;
    id<MTLComputePipelineState> p_gemv_shared_swiglu = nil;

    // Regimes 2 & 3: NAX BM=16/32/48/64/128 + Split-K PSOs (Wave A + UP-6 complete matrix)
    id<MTLComputePipelineState> p_dense_bm128_skn_rf = nil;
    id<MTLComputePipelineState> p_dense_bm128_skn_rf_gm = nil;
    id<MTLComputePipelineState> p_dense_bm128_skn_lf = nil;
    id<MTLComputePipelineState> p_dense_bm128_skn_lf_gm = nil;
    id<MTLComputePipelineState> p_dense_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_dense_bm64_skn = nil;
    id<MTLComputePipelineState> p_dense_bm48_sk1 = nil;
    id<MTLComputePipelineState> p_dense_bm48_skn = nil;
    id<MTLComputePipelineState> p_dense_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_dense_bm32_skn = nil;
    id<MTLComputePipelineState> p_dense_bm16_sk1 = nil;
    id<MTLComputePipelineState> p_dense_bm16_skn = nil;
    id<MTLComputePipelineState> p_dense_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_dense_bm48_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm48_skn_gm = nil;
    id<MTLComputePipelineState> p_dense_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm32_skn_gm = nil;
    id<MTLComputePipelineState> p_dense_bm16_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm16_skn_gm = nil;
    id<MTLComputePipelineState> p_dense_bm64_sk1_lf = nil;
    id<MTLComputePipelineState> p_dense_bm64_sk1_gm_lf = nil;

    // UP6-P6: Fused kSharedW2 + p3_moe_combine_top6_vec PSOs (M >= 512 && SK == 1, NSG=4, 16,384 B exact).
    id<MTLComputePipelineState> p_shw2_combine_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_shw2_combine_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_shw2_combine_bm64_sk1_lf = nil;
    id<MTLComputePipelineState> p_shw2_combine_bm64_sk1_lf_gm = nil;

    id<MTLComputePipelineState> p_wqb_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_wqb_bm64_skn = nil;
    id<MTLComputePipelineState> p_wqb_bm48_sk1 = nil;
    id<MTLComputePipelineState> p_wqb_bm48_skn = nil;
    id<MTLComputePipelineState> p_wqb_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_wqb_bm32_skn = nil;
    id<MTLComputePipelineState> p_wqb_bm16_sk1 = nil;
    id<MTLComputePipelineState> p_wqb_bm16_skn = nil;
    id<MTLComputePipelineState> p_wqb_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm48_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm48_skn_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm32_skn_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm16_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm16_skn_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm64_sk1_lf = nil;
    id<MTLComputePipelineState> p_wqb_bm64_sk1_gm_lf = nil;

    id<MTLComputePipelineState> p_woa_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_woa_bm64_skn = nil;
    id<MTLComputePipelineState> p_woa_bm48_sk1 = nil;
    id<MTLComputePipelineState> p_woa_bm48_skn = nil;
    id<MTLComputePipelineState> p_woa_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_woa_bm32_skn = nil;
    id<MTLComputePipelineState> p_woa_bm16_sk1 = nil;
    id<MTLComputePipelineState> p_woa_bm16_skn = nil;
    id<MTLComputePipelineState> p_woa_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_woa_bm48_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm48_skn_gm = nil;
    id<MTLComputePipelineState> p_woa_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm32_skn_gm = nil;
    id<MTLComputePipelineState> p_woa_bm16_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm16_skn_gm = nil;

    id<MTLComputePipelineState> p_swiglu_bm128_skn_lf = nil;
    id<MTLComputePipelineState> p_swiglu_bm128_skn_lf_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_skn = nil;
    id<MTLComputePipelineState> p_swiglu_bm48_sk1 = nil;
    id<MTLComputePipelineState> p_swiglu_bm48_skn = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_skn = nil;
    id<MTLComputePipelineState> p_swiglu_bm16_sk1 = nil;
    id<MTLComputePipelineState> p_swiglu_bm16_skn = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm64_skn_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm48_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm48_skn_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm32_skn_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm16_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm16_skn_gm = nil;

    // Split-K reduction PSOs (legacy + 8-SG reducers + UP1-P07 160-TG static Stream-K)
    id<MTLComputePipelineState> p_red_bf16 = nil;
    id<MTLComputePipelineState> p_red_bf16_8sg = nil;
    id<MTLComputePipelineState> p_red_wqb_rope = nil;
    id<MTLComputePipelineState> p_red_wqb_rope_8sg = nil;
    id<MTLComputePipelineState> p_red_woa_aq = nil;
    id<MTLComputePipelineState> p_red_woa_aq_8sg = nil;
    id<MTLComputePipelineState> p_red_swiglu_aq = nil;
    id<MTLComputePipelineState> p_red_swiglu_aq_8sg = nil;
    id<MTLComputePipelineState> p_streamk_dense_bm32 = nil;
    id<MTLComputePipelineState> p_streamk_fixup_bf16 = nil;
    id<MTLComputePipelineState> p_streamk_swiglu_bm32 = nil;
    id<MTLComputePipelineState> p_streamk_fixup_swiglu_aq = nil;

    // UP1-P06/P10/P11 PSOs (burst GEMV, 8K BK=32, SoA wo_a, fused idx_wqb FP4 AQ)
    id<MTLComputePipelineState> p_gemv_burst_n32_8sg = nil;
    id<MTLComputePipelineState> p_dense_bm32_8k = nil;
    id<MTLComputePipelineState> p_dense_bm32_8k_skn = nil;
    id<MTLComputePipelineState> p_dense_bm32_8k_gm = nil;
    id<MTLComputePipelineState> p_dense_bm32_8k_skn_gm = nil;
    id<MTLComputePipelineState> p_idx_wqb_aq_bm64_sk1 = nil;
    id<MTLComputePipelineState> p_idx_wqb_aq_bm32_sk1 = nil;
    id<MTLComputePipelineState> p_idx_wqb_aq_bm64_sk1_gm = nil;
    id<MTLComputePipelineState> p_idx_wqb_aq_bm32_sk1_gm = nil;
    id<MTLComputePipelineState> p_soa_quant_woa_x = nil;
    id<MTLComputePipelineState> p_woa_bm64_sk1_gm_soa = nil;

    // UP2-P04 BW-1, BW-3, BW-5, BM={24,72,96,128} + LF + Exact 16 KiB WbTg16K PSOs
    id<MTLComputePipelineState> p_superop_plain = nil;
    id<MTLComputePipelineState> p_superop_plain_fast = nil;
    id<MTLComputePipelineState> p_superop_folded = nil;
    id<MTLComputePipelineState> p_superop_folded_fast = nil;
    id<MTLComputePipelineState> p_wob_hcpost_b1 = nil;
    id<MTLComputePipelineState> p_wob_hcpost_b1_fast = nil;
    id<MTLComputePipelineState> p_mhc_norm_pre_hsq = nil;
    id<MTLComputePipelineState> p_gemv_c256_bn = nil;
    id<MTLComputePipelineState> p_gemv_woa_aq_b4 = nil;
    id<MTLComputePipelineState> p_gemv_swiglu_b4 = nil;
    id<MTLComputePipelineState> p_dense_bm24_sk1_gm = nil;
    id<MTLComputePipelineState> p_dense_bm24_skn_gm = nil;
    id<MTLComputePipelineState> p_dense_bm48_skn_gm_lf = nil;
    id<MTLComputePipelineState> p_dense_bm64_skn_lf = nil;
    id<MTLComputePipelineState> p_dense_bm64_skn_gm_lf = nil;
    id<MTLComputePipelineState> p_dense_bm72_sk1_rf = nil;
    id<MTLComputePipelineState> p_dense_bm72_skn_rf = nil;
    id<MTLComputePipelineState> p_dense_bm96_sk1_rf = nil;
    id<MTLComputePipelineState> p_dense_bm96_skn_rf = nil;
    id<MTLComputePipelineState> p_dense_bm128_sk1_rf = nil;
    id<MTLComputePipelineState> p_dense_bm128_sk1_lf = nil;
    id<MTLComputePipelineState> p_dense_bm128_skn_rf_u2 = nil;
    id<MTLComputePipelineState> p_dense_bm128_skn_lf_u2 = nil;
    id<MTLComputePipelineState> p_wqb_bm24_sk1_gm = nil;
    id<MTLComputePipelineState> p_wqb_bm96_sk1_rf = nil;
    id<MTLComputePipelineState> p_wqb_bm128_sk1_rf = nil;
    id<MTLComputePipelineState> p_woa_bm24_sk1_gm = nil;
    id<MTLComputePipelineState> p_woa_bm96_sk1_rf = nil;
    id<MTLComputePipelineState> p_woa_bm128_sk1_rf = nil;
    id<MTLComputePipelineState> p_swiglu_bm24_sk1_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm24_skn_gm = nil;
    id<MTLComputePipelineState> p_swiglu_bm96_sk1_rf = nil;
    id<MTLComputePipelineState> p_swiglu_bm96_skn_rf = nil;
    id<MTLComputePipelineState> p_swiglu_bm128_sk1_lf = nil;
    id<MTLComputePipelineState> p_swiglu_bm128_skn_lf_u2 = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm32_rf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm32_lf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm48_rf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm48_lf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm64_rf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm64_lf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm72_rf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm96_rf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm128_rf = nil;
    id<MTLComputePipelineState> p_wb16k_dense_bm128_lf = nil;
    id<MTLComputePipelineState> p_wb16k_woa_bm32_rf = nil;
    id<MTLComputePipelineState> p_wb16k_woa_bm48_rf = nil;
    id<MTLComputePipelineState> p_wb16k_woa_bm64_rf = nil;
    id<MTLComputePipelineState> p_wb16k_swiglu_bm32_rf = nil;
    id<MTLComputePipelineState> p_wb16k_swiglu_bm48_rf = nil;
    id<MTLComputePipelineState> p_wb16k_swiglu_bm64_rf = nil;
    id<MTLComputePipelineState> p_wb16k_swiglu_bm96_rf = nil;
    id<MTLComputePipelineState> p_wb16k_swiglu_bm128_lf = nil;
    id<MTLComputePipelineState> p_wb16k_wqb_bm32_rf = nil;
    id<MTLComputePipelineState> p_wb16k_wqb_bm64_rf = nil;

    // UP3-P9 (RT2-D3-14): Chunk-local m-indexed FP32 RoPE table precompute PSO
    id<MTLComputePipelineState> p_precompute_chunk_rope = nil;

    // UP6-P1: Strictly Lossless Dense Dual-View PSOs (NO separate G=4 engram.wkv PSO suite!)
    std::atomic<uint32_t> dv_codec{kDvCodecRaw};
    std::atomic<uint32_t> dv_m_crossover{8u};
    id<MTLComputePipelineState> p_dv_pair5b_gemv_32_b1 = nil;
    id<MTLComputePipelineState> p_dv_pair5b_gemv_32_bn = nil;
    id<MTLComputePipelineState> p_dv_pair5b_gemv_8_b1 = nil;
    id<MTLComputePipelineState> p_dv_pair5b_gemv_8_bn = nil;
    id<MTLComputePipelineState> p_dv_pair5b_wqb_rope_8_b1 = nil;
    id<MTLComputePipelineState> p_dv_pair5b_wqb_rope_8_bn = nil;
    id<MTLComputePipelineState> p_dv_pair5b_woa_aq = nil;
    id<MTLComputePipelineState> p_dv_pair5b_shared_swiglu = nil;
    id<MTLComputePipelineState> p_dv_geo4t_gemv_b1 = nil;
    id<MTLComputePipelineState> p_dv_geo4t_gemv_bn = nil;
    id<MTLComputePipelineState> p_dv_geo4t_wqb_rope_b1 = nil;
    id<MTLComputePipelineState> p_dv_geo4t_wqb_rope_bn = nil;
    id<MTLComputePipelineState> p_dv_geo4t_woa_aq = nil;
    id<MTLComputePipelineState> p_dv_geo4t_shared_swiglu = nil;
    // Campaign UP-6 Pillar UP6-P2: MXFP7 E3M3 7xuint32 PSOs (only compiled when opt-in env=1!)
    bool e3m3_ready = false;
    P4E3m3UnpackMode e3m3_unpack = P4E3m3UnpackMode::kHalf2ToF32;
    id<MTLComputePipelineState> p_e3m3_audit = nil;

    // Indexed by [mask - 1] for dual_e3m3_mask in {1, 2, 3}
    id<MTLComputePipelineState> p_e3m3_t64_dense[3][8]{};   // [mask-1][bm32/64, sk1/n, gm0/1]
    id<MTLComputePipelineState> p_e3m3_t64_swiglu[3][8]{};
    id<MTLComputePipelineState> p_e3m3_t64_gemv_b1[3]{};
    id<MTLComputePipelineState> p_e3m3_t64_gemv_b1_red = nil;
    id<MTLComputePipelineState> p_e3m3_t64_wqb[8]{};
    id<MTLComputePipelineState> p_e3m3_t64_woa[8]{};

    id<MTLComputePipelineState> p_e3m3_rm_dense[3][8]{};
    id<MTLComputePipelineState> p_e3m3_rm_swiglu[3][8]{};
    id<MTLComputePipelineState> p_e3m3_rm_wqb[8]{};
    id<MTLComputePipelineState> p_e3m3_rm_woa[8]{};
    id<MTLComputePipelineState> p_e3m3_rm_gemv_n4_bn[3]{};
    id<MTLComputePipelineState> p_e3m3_rm_gemv_wqb_bn = nil;
    id<MTLComputePipelineState> p_e3m3_rm_gemv_woa_bn = nil;
    id<MTLComputePipelineState> p_e3m3_rm_gemv_swiglu[3]{};

    // UP6-TB1: Specialized E2M3 PSO suites indexed by (is_h2 | use_nz<<1 | reuse_s_orig<<2)
    mutable std::mutex e2m3_mu;
    mutable E2M3PsoSuite e2m3_suites[8];

    bool compile_e2m3_suite_locked(uint32_t slot, std::string* err_out) const {
        if (e2m3_suites[slot].ready) return true;
        const bool is_h2 = (slot & 1u) != 0u;
        const bool use_nz = (slot & 2u) != 0u;
        const bool reuse_s_orig = (slot & 4u) != 0u;

        const bool fast_sc_10_to_246 = false;
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&check_weight_nan type:MTLDataTypeBool atIndex:0];
        [fcv setConstantValue:&is_h2 type:MTLDataTypeBool atIndex:3];
        [fcv setConstantValue:&use_nz type:MTLDataTypeBool atIndex:4];
        [fcv setConstantValue:&reuse_s_orig type:MTLDataTypeBool atIndex:5];
        [fcv setConstantValue:&fast_sc_10_to_246 type:MTLDataTypeBool atIndex:6];

        auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
            MTL4LibraryFunctionDescriptor* base_fd = [MTL4LibraryFunctionDescriptor new];
            base_fd.library = lib;
            base_fd.name = [NSString stringWithUTF8String:fn_name];
            MTL4SpecializedFunctionDescriptor* spec_fd = [MTL4SpecializedFunctionDescriptor new];
            spec_fd.functionDescriptor = base_fd;
            spec_fd.constantValues = fcv;
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = spec_fd;
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                          compilerTaskOptions:nil
                                                                                        error:&pe];
            if (!pso && err_out) {
                *err_out = std::string("E2M3 PSO compile failed for ") + fn_name + ": " +
                           (pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        E2M3PsoSuite s{};
        bool ok = true;
        auto load = [&](id<MTLComputePipelineState> __strong & dst, const char* fn) {
            if (!ok) return;
            dst = make_pso(fn);
            if (!dst) ok = false;
        };

        load(s.p_gemv_n4_4sg_b1,     "k_p4_e2m3_gemv_n4_4sg_b1");
        load(s.p_gemv_n4_4sg_bn,     "k_p4_e2m3_gemv_n4_4sg_bn");
        load(s.p_gemv_n32_8sg_b1,    "k_p4_e2m3_gemv_n32_8sg_b1");
        load(s.p_gemv_n32_8sg_bn,    "k_p4_e2m3_gemv_n32_8sg_bn");
        load(s.p_gemv_n32_8sg_b4,    "k_p4_e2m3_gemv_n32_8sg_b4");
        load(s.p_gemv_wqb_rope_b1,   "k_p4_e2m3_gemv_wqb_rope_n4_4sg_b1");
        load(s.p_gemv_wqb_rope_bn,   "k_p4_e2m3_gemv_wqb_rope_n4_4sg_bn");
        load(s.p_gemv_woa_raw_b1,    "k_p4_e2m3_gemv_woa_raw_b1");
        load(s.p_gemv_woa_aq_bn,     "k_p4_e2m3_gemv_woa_aq_n32_8sg_bn");
        load(s.p_gemv_shared_swiglu, "k_p4_e2m3_gemv_shared_w13_swiglu_aq");

        load(s.p_dense_bm64_sk1,     "k_p4_e2m3_dense_bm64_sk1");
        load(s.p_dense_bm64_skn,     "k_p4_e2m3_dense_bm64_skn");
        load(s.p_dense_bm32_sk1,     "k_p4_e2m3_dense_bm32_sk1");
        load(s.p_dense_bm32_skn,     "k_p4_e2m3_dense_bm32_skn");
        load(s.p_dense_bm64_sk1_gm,  "k_p4_e2m3_dense_bm64_sk1_gm");
        load(s.p_dense_bm64_skn_gm,  "k_p4_e2m3_dense_bm64_skn_gm");
        load(s.p_dense_bm32_sk1_gm,  "k_p4_e2m3_dense_bm32_sk1_gm");
        load(s.p_dense_bm32_skn_gm,  "k_p4_e2m3_dense_bm32_skn_gm");

        load(s.p_wqb_bm64_sk1,       "k_p4_e2m3_wqb_rope_bm64_sk1");
        load(s.p_wqb_bm64_skn,       "k_p4_e2m3_wqb_rope_bm64_skn");
        load(s.p_wqb_bm32_sk1,       "k_p4_e2m3_wqb_rope_bm32_sk1");
        load(s.p_wqb_bm32_skn,       "k_p4_e2m3_wqb_rope_bm32_skn");
        load(s.p_wqb_bm64_sk1_gm,    "k_p4_e2m3_wqb_rope_bm64_sk1_gm");
        load(s.p_wqb_bm64_skn_gm,    "k_p4_e2m3_wqb_rope_bm64_skn_gm");
        load(s.p_wqb_bm32_sk1_gm,    "k_p4_e2m3_wqb_rope_bm32_sk1_gm");
        load(s.p_wqb_bm32_skn_gm,    "k_p4_e2m3_wqb_rope_bm32_skn_gm");

        load(s.p_woa_bm64_sk1,       "k_p4_e2m3_woa_bm64_sk1");
        load(s.p_woa_bm64_skn,       "k_p4_e2m3_woa_bm64_skn");
        load(s.p_woa_bm32_sk1,       "k_p4_e2m3_woa_bm32_sk1");
        load(s.p_woa_bm32_skn,       "k_p4_e2m3_woa_bm32_skn");
        load(s.p_woa_bm64_sk1_gm,    "k_p4_e2m3_woa_bm64_sk1_gm");
        load(s.p_woa_bm64_skn_gm,    "k_p4_e2m3_woa_bm64_skn_gm");
        load(s.p_woa_bm32_sk1_gm,    "k_p4_e2m3_woa_bm32_sk1_gm");
        load(s.p_woa_bm32_skn_gm,    "k_p4_e2m3_woa_bm32_skn_gm");

        load(s.p_swiglu_bm64_sk1,    "k_p4_e2m3_shared_w13_swiglu_bm64_sk1");
        load(s.p_swiglu_bm64_skn,    "k_p4_e2m3_shared_w13_swiglu_bm64_skn");
        load(s.p_swiglu_bm32_sk1,    "k_p4_e2m3_shared_w13_swiglu_bm32_sk1");
        load(s.p_swiglu_bm32_skn,    "k_p4_e2m3_shared_w13_swiglu_bm32_skn");
        load(s.p_swiglu_bm64_sk1_gm, "k_p4_e2m3_shared_w13_swiglu_bm64_sk1_gm");
        load(s.p_swiglu_bm64_skn_gm, "k_p4_e2m3_shared_w13_swiglu_bm64_skn_gm");
        load(s.p_swiglu_bm32_sk1_gm, "k_p4_e2m3_shared_w13_swiglu_bm32_sk1_gm");
        load(s.p_swiglu_bm32_skn_gm, "k_p4_e2m3_shared_w13_swiglu_bm32_skn_gm");

        if (!ok) return false;
        s.ready = true;
        e2m3_suites[slot] = s;
        return true;
    }
};

DenseMxfp8Dispatcher::~DenseMxfp8Dispatcher() {
    delete impl_;
    impl_ = nullptr;
}

bool DenseMxfp8Dispatcher::initialize(
    id<MTLDevice> device,
    const std::string& abi_header_path,
    const std::string& dispatch_header_path,
    const std::string& metal_shader_path,
    std::string* err_out)
{
    @autoreleasepool {
        if (!device) {
            if (err_out) *err_out = "MTLDevice is nil";
            return false;
        }
        std::string combined_src;
        if (!assemble_metal41_source(abi_header_path, dispatch_header_path, metal_shader_path, combined_src, err_out)) {
            return false;
        }

        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            if (err_out) *err_out = std::string("MTL4Compiler creation failed: ") + (err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;

        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = [NSString stringWithUTF8String:combined_src.c_str()];
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            if (err_out) *err_out = std::string("MSL 4.1 compile failed: ") + (err ? [[err localizedDescription] UTF8String] : "unknown");
            return false;
        }

        // DEV-02 / DEV-07: Specialize kP4CheckWeightNan [[function_constant(0)]] = false for validated
        // finite-weight NAX PSOs (eliminating 24 ALU ops/group), or true if V41_P4_CHECK_WEIGHT_NAN=1.
        // SAFETY INVARIANT: Production weight uploads validate 100% of MXFP8 weight bytes at load time
        // via SWAR `mxfp8_bytes_contain_nan` in `v41_integrated_model_exec.mm::upload_mxfp8_weight`.
        // Any standalone/untrusted P4 dylib caller bypassing `upload_mxfp8_weight` MUST set
        // `V41_P4_CHECK_WEIGHT_NAN=1` (or validate weight bytes against E4M3 NaN 0x7F/0xFF upfront).
        const char* nan_env = std::getenv("V41_P4_CHECK_WEIGHT_NAN");
        const bool check_weight_nan = (nan_env != nullptr && std::strcmp(nan_env, "1") == 0);
        const bool fast_sc_10_to_246 = false;
        const bool fast_sc_on = true;
        MTLFunctionConstantValues* fc_nax = [MTLFunctionConstantValues new];
        [fc_nax setConstantValue:&check_weight_nan type:MTLDataTypeBool atIndex:0];
        [fc_nax setConstantValue:&fast_sc_10_to_246 type:MTLDataTypeBool atIndex:6];
        MTLFunctionConstantValues* fc_fast = [MTLFunctionConstantValues new];
        [fc_fast setConstantValue:&check_weight_nan type:MTLDataTypeBool atIndex:0];
        [fc_fast setConstantValue:&fast_sc_on       type:MTLDataTypeBool atIndex:6];

        auto make_pso = [&](const char* fn_name, MTLFunctionConstantValues* fcv) -> id<MTLComputePipelineState> {
            MTL4LibraryFunctionDescriptor* base_fd = [MTL4LibraryFunctionDescriptor new];
            base_fd.library = lib;
            base_fd.name = [NSString stringWithUTF8String:fn_name];
            MTL4FunctionDescriptor* fd = base_fd;
            if (fcv != nil) {
                MTL4SpecializedFunctionDescriptor* spec_fd = [MTL4SpecializedFunctionDescriptor new];
                spec_fd.functionDescriptor = base_fd;
                spec_fd.constantValues = fcv;
                fd = spec_fd;
            }
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = fd;
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            NSError* pe = nil;
            id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                          compilerTaskOptions:nil
                                                                                        error:&pe];
            if (!pso && err_out) {
                *err_out = std::string("PSO compile failed for ") + fn_name + ": " +
                           (pe ? [[pe localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };

        auto* impl = new Impl();
        impl->dev = device;
        impl->compiler = compiler;
        impl->lib = lib;
        impl->check_weight_nan = check_weight_nan;

        bool ok = true;
        auto load = [&](id<MTLComputePipelineState> __strong & dst, const char* fn, MTLFunctionConstantValues* fcv = nil) {
            if (!ok) return;
            dst = make_pso(fn, fcv);
            if (!dst) ok = false;
        };

        const bool audit_reuse_default = false;
        MTLFunctionConstantValues* fc_audit_e2m3 = [MTLFunctionConstantValues new];
        [fc_audit_e2m3 setConstantValue:&audit_reuse_default type:MTLDataTypeBool atIndex:5];

        load(impl->p_abi_smoke,          "k_p4_abi_smoke");
        load(impl->p_audit_fp8,          "k_p4_audit_all_fp8_pairs");
        load(impl->p_audit_e2m3,         "k_p4_audit_all_e2m3_pairs", fc_audit_e2m3);
        load(impl->p_dvfs_burn,          "k_p4_dvfs_burn");
        load(impl->p_gemv_n4_4sg_b1,       "k_p4_gemv_n4_4sg_b1", fc_nax);
        load(impl->p_gemv_n4_4sg_bn,       "k_p4_gemv_n4_4sg_bn", fc_nax);
        load(impl->p_gemv_n4_4sg_b4,       "k_p4_gemv_n4_4sg_b4", fc_nax);
        load(impl->p_gemv_n32_8sg_b1,      "k_p4_gemv_n32_8sg_b1", fc_nax);
        load(impl->p_gemv_n32_8sg_bn,      "k_p4_gemv_n32_8sg_bn", fc_nax);
        load(impl->p_gemv_n32_8sg_b4,      "k_p4_gemv_n32_8sg_b4", fc_nax);
        load(impl->p_gemv_n32_8sg_b4_fp8act, "k_p4_gemv_n32_8sg_b4_fp8act", fc_nax);
        load(impl->p_gemv_wqb_rope_b1,     "k_p4_gemv_wqb_rope_n4_4sg_b1", fc_nax);
        load(impl->p_gemv_wqb_rope_bn,     "k_p4_gemv_wqb_rope_n4_4sg_bn", fc_nax);
        load(impl->p_gemv_wqb_rope_n32_b4, "k_p4_gemv_wqb_rope_n32_8sg_b4", fc_nax);
        load(impl->p_gemv_wqb_rope_n32_b6, "k_p4_gemv_wqb_rope_n32_8sg_b6", fc_nax);
        load(impl->p_gemv_woa_raw_b1,      "k_p4_gemv_woa_raw_b1", fc_nax);
        load(impl->p_gemv_aq_inplace_b1,   "k_p4_act_quant_inplace_b1");
        load(impl->p_gemv_woa_aq_bn,       "k_p4_gemv_woa_aq_n32_8sg_bn", fc_nax);
        load(impl->p_gemv_shared_swiglu,   "k_p4_gemv_shared_w13_swiglu_aq", fc_nax);

        load(impl->p_dense_bm128_skn_rf,    "k_p4_dense_bm128_nsg8_skn_rf", fc_nax);
        load(impl->p_dense_bm128_skn_rf_gm, "k_p4_dense_bm128_nsg8_skn_rf_gm", fc_nax);
        load(impl->p_dense_bm128_skn_lf,    "k_p4_dense_bm128_nsg8_skn_lf", fc_nax);
        load(impl->p_dense_bm128_skn_lf_gm, "k_p4_dense_bm128_nsg8_skn_lf_gm", fc_nax);
        load(impl->p_dense_bm64_sk1,     "k_p4_dense_bm64_sk1", fc_nax);
        load(impl->p_dense_bm64_skn,     "k_p4_dense_bm64_skn", fc_nax);
        load(impl->p_dense_bm48_sk1,     "k_p4_dense_bm48_sk1", fc_nax);
        load(impl->p_dense_bm48_skn,     "k_p4_dense_bm48_skn", fc_nax);
        load(impl->p_dense_bm32_sk1,     "k_p4_dense_bm32_sk1", fc_nax);
        load(impl->p_dense_bm32_skn,     "k_p4_dense_bm32_skn", fc_nax);
        load(impl->p_dense_bm16_sk1,     "k_p4_dense_bm16_sk1", fc_nax);
        load(impl->p_dense_bm16_skn,     "k_p4_dense_bm16_skn", fc_nax);
        load(impl->p_dense_bm64_sk1_gm,  "k_p4_dense_bm64_sk1_gm", fc_nax);
        load(impl->p_dense_bm64_skn_gm,  "k_p4_dense_bm64_skn_gm", fc_nax);
        load(impl->p_dense_bm48_sk1_gm,  "k_p4_dense_bm48_sk1_gm", fc_nax);
        load(impl->p_dense_bm48_skn_gm,  "k_p4_dense_bm48_skn_gm", fc_nax);
        load(impl->p_dense_bm32_sk1_gm,  "k_p4_dense_bm32_sk1_gm", fc_nax);
        load(impl->p_dense_bm32_skn_gm,  "k_p4_dense_bm32_skn_gm", fc_nax);
        load(impl->p_dense_bm16_sk1_gm,  "k_p4_dense_bm16_sk1_gm", fc_nax);
        load(impl->p_dense_bm16_skn_gm,  "k_p4_dense_bm16_skn_gm", fc_nax);
        load(impl->p_dense_bm64_sk1_lf,    "k_p4_dense_bm64_sk1_lf", fc_nax);
        load(impl->p_dense_bm64_sk1_gm_lf, "k_p4_dense_bm64_sk1_gm_lf", fc_nax);

        load(impl->p_shw2_combine_bm64_sk1,       "k_p4_shared_w2_combine_bm64_sk1", fc_nax);
        load(impl->p_shw2_combine_bm64_sk1_gm,    "k_p4_shared_w2_combine_bm64_sk1_gm", fc_nax);
        load(impl->p_shw2_combine_bm64_sk1_lf,    "k_p4_shared_w2_combine_bm64_sk1_lf", fc_nax);
        load(impl->p_shw2_combine_bm64_sk1_lf_gm, "k_p4_shared_w2_combine_bm64_sk1_lf_gm", fc_nax);

        load(impl->p_wqb_bm64_sk1,       "k_p4_wqb_rope_bm64_sk1", fc_nax);
        load(impl->p_wqb_bm64_skn,       "k_p4_wqb_rope_bm64_skn", fc_nax);
        load(impl->p_wqb_bm48_sk1,       "k_p4_wqb_rope_bm48_sk1", fc_nax);
        load(impl->p_wqb_bm48_skn,       "k_p4_wqb_rope_bm48_skn", fc_nax);
        load(impl->p_wqb_bm32_sk1,       "k_p4_wqb_rope_bm32_sk1", fc_nax);
        load(impl->p_wqb_bm32_skn,       "k_p4_wqb_rope_bm32_skn", fc_nax);
        load(impl->p_wqb_bm16_sk1,       "k_p4_wqb_rope_bm16_sk1", fc_nax);
        load(impl->p_wqb_bm16_skn,       "k_p4_wqb_rope_bm16_skn", fc_nax);
        load(impl->p_wqb_bm64_sk1_gm,    "k_p4_wqb_rope_bm64_sk1_gm", fc_nax);
        load(impl->p_wqb_bm64_skn_gm,    "k_p4_wqb_rope_bm64_skn_gm", fc_nax);
        load(impl->p_wqb_bm48_sk1_gm,    "k_p4_wqb_rope_bm48_sk1_gm", fc_nax);
        load(impl->p_wqb_bm48_skn_gm,    "k_p4_wqb_rope_bm48_skn_gm", fc_nax);
        load(impl->p_wqb_bm32_sk1_gm,    "k_p4_wqb_rope_bm32_sk1_gm", fc_nax);
        load(impl->p_wqb_bm32_skn_gm,    "k_p4_wqb_rope_bm32_skn_gm", fc_nax);
        load(impl->p_wqb_bm16_sk1_gm,    "k_p4_wqb_rope_bm16_sk1_gm", fc_nax);
        load(impl->p_wqb_bm16_skn_gm,    "k_p4_wqb_rope_bm16_skn_gm", fc_nax);
        load(impl->p_wqb_bm64_sk1_lf,    "k_p4_wqb_rope_bm64_sk1_lf", fc_nax);
        load(impl->p_wqb_bm64_sk1_gm_lf, "k_p4_wqb_rope_bm64_sk1_gm_lf", fc_nax);

        load(impl->p_woa_bm64_sk1,          "k_p4_woa_bm64_sk1", fc_nax);
        load(impl->p_woa_bm64_skn,          "k_p4_woa_bm64_skn", fc_nax);
        load(impl->p_woa_bm48_sk1,          "k_p4_woa_bm48_sk1", fc_nax);
        load(impl->p_woa_bm48_skn,          "k_p4_woa_bm48_skn", fc_nax);
        load(impl->p_woa_bm32_sk1,          "k_p4_woa_bm32_sk1", fc_nax);
        load(impl->p_woa_bm32_skn,          "k_p4_woa_bm32_skn", fc_nax);
        load(impl->p_woa_bm16_sk1,          "k_p4_woa_bm16_sk1", fc_nax);
        load(impl->p_woa_bm16_skn,          "k_p4_woa_bm16_skn", fc_nax);
        load(impl->p_woa_bm64_sk1_gm,       "k_p4_woa_bm64_sk1_gm", fc_nax);
        load(impl->p_woa_bm64_skn_gm,       "k_p4_woa_bm64_skn_gm", fc_nax);
        load(impl->p_woa_bm48_sk1_gm,       "k_p4_woa_bm48_sk1_gm", fc_nax);
        load(impl->p_woa_bm48_skn_gm,       "k_p4_woa_bm48_skn_gm", fc_nax);
        load(impl->p_woa_bm32_sk1_gm,       "k_p4_woa_bm32_sk1_gm", fc_nax);
        load(impl->p_woa_bm32_skn_gm,       "k_p4_woa_bm32_skn_gm", fc_nax);
        load(impl->p_woa_bm16_sk1_gm,       "k_p4_woa_bm16_sk1_gm", fc_nax);
        load(impl->p_woa_bm16_skn_gm,       "k_p4_woa_bm16_skn_gm", fc_nax);

        load(impl->p_swiglu_bm128_skn_lf,    "k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf", fc_nax);
        load(impl->p_swiglu_bm128_skn_lf_gm, "k_p4_shared_w13_swiglu_bm128_nsg8_skn_lf_gm", fc_nax);
        load(impl->p_swiglu_bm64_sk1,        "k_p4_shared_w13_swiglu_bm64_sk1", fc_nax);
        load(impl->p_swiglu_bm64_skn,        "k_p4_shared_w13_swiglu_bm64_skn", fc_nax);
        load(impl->p_swiglu_bm48_sk1,        "k_p4_shared_w13_swiglu_bm48_sk1", fc_nax);
        load(impl->p_swiglu_bm48_skn,        "k_p4_shared_w13_swiglu_bm48_skn", fc_nax);
        load(impl->p_swiglu_bm32_sk1,        "k_p4_shared_w13_swiglu_bm32_sk1", fc_nax);
        load(impl->p_swiglu_bm32_skn,        "k_p4_shared_w13_swiglu_bm32_skn", fc_nax);
        load(impl->p_swiglu_bm16_sk1,        "k_p4_shared_w13_swiglu_bm16_sk1", fc_nax);
        load(impl->p_swiglu_bm16_skn,        "k_p4_shared_w13_swiglu_bm16_skn", fc_nax);
        load(impl->p_swiglu_bm64_sk1_gm,     "k_p4_shared_w13_swiglu_bm64_sk1_gm", fc_nax);
        load(impl->p_swiglu_bm64_skn_gm,     "k_p4_shared_w13_swiglu_bm64_skn_gm", fc_nax);
        load(impl->p_swiglu_bm48_sk1_gm,     "k_p4_shared_w13_swiglu_bm48_sk1_gm", fc_nax);
        load(impl->p_swiglu_bm48_skn_gm,     "k_p4_shared_w13_swiglu_bm48_skn_gm", fc_nax);
        load(impl->p_swiglu_bm32_sk1_gm,     "k_p4_shared_w13_swiglu_bm32_sk1_gm", fc_nax);
        load(impl->p_swiglu_bm32_skn_gm,     "k_p4_shared_w13_swiglu_bm32_skn_gm", fc_nax);
        load(impl->p_swiglu_bm16_sk1_gm,     "k_p4_shared_w13_swiglu_bm16_sk1_gm", fc_nax);
        load(impl->p_swiglu_bm16_skn_gm,     "k_p4_shared_w13_swiglu_bm16_skn_gm", fc_nax);

        load(impl->p_red_bf16,           "k_p4_splitk_reduce_bf16");
        load(impl->p_red_bf16_8sg,       "k_p4_splitk_reduce_bf16_8sg");
        load(impl->p_red_wqb_rope,       "k_p4_splitk_reduce_wqb_rope");
        load(impl->p_red_wqb_rope_8sg,   "k_p4_splitk_reduce_wqb_rope_8sg");
        load(impl->p_red_woa_aq,         "k_p4_splitk_reduce_woa_aq");
        load(impl->p_red_woa_aq_8sg,     "k_p4_splitk_reduce_woa_aq_8sg");
        load(impl->p_red_swiglu_aq,      "k_p4_splitk_reduce_swiglu_aq");
        load(impl->p_red_swiglu_aq_8sg,  "k_p4_splitk_reduce_swiglu_aq_8sg");

        // UP1-P06/P07/P10/P11 restored PSOs
        load(impl->p_gemv_burst_n32_8sg,     "k_p4_gemv_burst_n32_8sg", fc_nax);
        load(impl->p_dense_bm32_8k,          "k_p4_dense_bm32_bn64_bk32_8k", fc_nax);
        load(impl->p_dense_bm32_8k_skn,      "k_p4_dense_bm32_bn64_bk32_8k_skn", fc_nax);
        load(impl->p_dense_bm32_8k_gm,       "k_p4_dense_bm32_bn64_bk32_8k_gm", fc_nax);
        load(impl->p_dense_bm32_8k_skn_gm,   "k_p4_dense_bm32_bn64_bk32_8k_skn_gm", fc_nax);
        load(impl->p_idx_wqb_aq_bm64_sk1,    "k_p4_idx_wqb_rope_fp4_aq_bm64_sk1", fc_nax);
        load(impl->p_idx_wqb_aq_bm32_sk1,    "k_p4_idx_wqb_rope_fp4_aq_bm32_sk1", fc_nax);
        load(impl->p_idx_wqb_aq_bm64_sk1_gm, "k_p4_idx_wqb_rope_fp4_aq_bm64_sk1_gm", fc_nax);
        load(impl->p_idx_wqb_aq_bm32_sk1_gm, "k_p4_idx_wqb_rope_fp4_aq_bm32_sk1_gm", fc_nax);
        load(impl->p_soa_quant_woa_x,        "k_p4_soa_quant_woa_x");
        load(impl->p_woa_bm64_sk1_gm_soa,    "k_p4_woa_bm64_sk1_gm_soa", fc_nax);
        load(impl->p_streamk_dense_bm32,     "k_p4_streamk_dense_bm32", fc_nax);
        load(impl->p_streamk_fixup_bf16,     "k_p4_streamk_fixup_bf16");
        load(impl->p_streamk_swiglu_bm32,    "k_p4_streamk_swiglu_bm32", fc_nax);
        load(impl->p_streamk_fixup_swiglu_aq,"k_p4_streamk_fixup_swiglu_aq");

        // UP2-P04 restored PSOs (BW-1, BW-3, BW-5, BM={24,72,96,128}, LF, WbTg16K)
        load(impl->p_superop_plain,          "k_p4_b1_superop_attn_plain", fc_nax);
        load(impl->p_superop_plain_fast,     "k_p4_b1_superop_attn_plain", fc_fast);
        load(impl->p_superop_folded,         "k_p4_b1_superop_attn_folded", fc_nax);
        load(impl->p_superop_folded_fast,    "k_p4_b1_superop_attn_folded", fc_fast);
        load(impl->p_wob_hcpost_b1,          "k_p4_b1_wob_hcpost_hsq", fc_nax);
        load(impl->p_wob_hcpost_b1_fast,     "k_p4_b1_wob_hcpost_hsq", fc_fast);
        load(impl->p_mhc_norm_pre_hsq,       "k_p4_b1_mhc_norm_from_pre_hsq");
        load(impl->p_gemv_c256_bn,           "k_p4_gemv_c256_bn", fc_nax);
        load(impl->p_gemv_woa_aq_b4,         "k_p4_gemv_woa_aq_n32_8sg_b4", fc_nax);
        load(impl->p_gemv_swiglu_b4,         "k_p4_gemv_shared_w13_swiglu_aq_b4", fc_nax);
        load(impl->p_dense_bm24_sk1_gm,      "k_p4_dense_bm24_sk1_gm", fc_nax);
        load(impl->p_dense_bm24_skn_gm,      "k_p4_dense_bm24_skn_gm", fc_nax);
        load(impl->p_dense_bm48_skn_gm_lf,   "k_p4_dense_bm48_skn_gm_lf", fc_nax);
        load(impl->p_dense_bm64_skn_lf,      "k_p4_dense_bm64_skn_lf", fc_nax);
        load(impl->p_dense_bm64_skn_gm_lf,   "k_p4_dense_bm64_skn_gm_lf", fc_nax);
        load(impl->p_dense_bm72_sk1_rf,      "k_p4_dense_bm72_sk1_rf", fc_nax);
        load(impl->p_dense_bm72_skn_rf,      "k_p4_dense_bm72_skn_rf", fc_nax);
        load(impl->p_dense_bm96_sk1_rf,      "k_p4_dense_bm96_sk1_rf", fc_nax);
        load(impl->p_dense_bm96_skn_rf,      "k_p4_dense_bm96_skn_rf", fc_nax);
        load(impl->p_dense_bm128_sk1_rf,     "k_p4_dense_bm128_sk1_rf", fc_nax);
        load(impl->p_dense_bm128_sk1_lf,     "k_p4_dense_bm128_sk1_lf", fc_nax);
        load(impl->p_dense_bm128_skn_rf_u2,  "k_p4_dense_bm128_skn_rf", fc_nax);
        load(impl->p_dense_bm128_skn_lf_u2,  "k_p4_dense_bm128_skn_lf", fc_nax);
        load(impl->p_wqb_bm24_sk1_gm,        "k_p4_wqb_rope_bm24_sk1_gm", fc_nax);
        load(impl->p_wqb_bm96_sk1_rf,        "k_p4_wqb_bm96_sk1_rf", fc_nax);
        load(impl->p_wqb_bm128_sk1_rf,       "k_p4_wqb_bm128_sk1_rf", fc_nax);
        load(impl->p_woa_bm24_sk1_gm,        "k_p4_woa_bm24_sk1_gm", fc_nax);
        load(impl->p_woa_bm96_sk1_rf,        "k_p4_woa_bm96_sk1_rf", fc_nax);
        load(impl->p_woa_bm128_sk1_rf,       "k_p4_woa_bm128_sk1_rf", fc_nax);
        load(impl->p_swiglu_bm24_sk1_gm,     "k_p4_shared_w13_swiglu_bm24_sk1_gm", fc_nax);
        load(impl->p_swiglu_bm24_skn_gm,     "k_p4_shared_w13_swiglu_bm24_skn_gm", fc_nax);
        load(impl->p_swiglu_bm96_sk1_rf,     "k_p4_swiglu_bm96_sk1_rf", fc_nax);
        load(impl->p_swiglu_bm96_skn_rf,     "k_p4_swiglu_bm96_skn_rf", fc_nax);
        load(impl->p_swiglu_bm128_sk1_lf,    "k_p4_swiglu_bm128_sk1_lf", fc_nax);
        load(impl->p_swiglu_bm128_skn_lf_u2, "k_p4_swiglu_bm128_skn_lf", fc_nax);
        load(impl->p_wb16k_dense_bm32_rf,    "k_p4_wb16k_dense_bm32_rf", fc_nax);
        load(impl->p_wb16k_dense_bm32_lf,    "k_p4_wb16k_dense_bm32_lf", fc_nax);
        load(impl->p_wb16k_dense_bm48_rf,    "k_p4_wb16k_dense_bm48_rf", fc_nax);
        load(impl->p_wb16k_dense_bm48_lf,    "k_p4_wb16k_dense_bm48_lf", fc_nax);
        load(impl->p_wb16k_dense_bm64_rf,    "k_p4_wb16k_dense_bm64_rf", fc_nax);
        load(impl->p_wb16k_dense_bm64_lf,    "k_p4_wb16k_dense_bm64_lf", fc_nax);
        load(impl->p_wb16k_dense_bm72_rf,    "k_p4_wb16k_dense_bm72_rf", fc_nax);
        load(impl->p_wb16k_dense_bm96_rf,    "k_p4_wb16k_dense_bm96_rf", fc_nax);
        load(impl->p_wb16k_dense_bm128_rf,   "k_p4_wb16k_dense_bm128_rf", fc_nax);
        load(impl->p_wb16k_dense_bm128_lf,   "k_p4_wb16k_dense_bm128_lf", fc_nax);
        load(impl->p_wb16k_woa_bm32_rf,      "k_p4_wb16k_woa_bm32_rf", fc_nax);
        load(impl->p_wb16k_woa_bm48_rf,      "k_p4_wb16k_woa_bm48_rf", fc_nax);
        load(impl->p_wb16k_woa_bm64_rf,      "k_p4_wb16k_woa_bm64_rf", fc_nax);
        load(impl->p_wb16k_swiglu_bm32_rf,   "k_p4_wb16k_swiglu_bm32_rf", fc_nax);
        load(impl->p_wb16k_swiglu_bm48_rf,   "k_p4_wb16k_swiglu_bm48_rf", fc_nax);
        load(impl->p_wb16k_swiglu_bm64_rf,   "k_p4_wb16k_swiglu_bm64_rf", fc_nax);
        load(impl->p_wb16k_swiglu_bm96_rf,   "k_p4_wb16k_swiglu_bm96_rf", fc_nax);
        load(impl->p_wb16k_swiglu_bm128_lf,  "k_p4_wb16k_swiglu_bm128_lf", fc_nax);
        load(impl->p_wb16k_wqb_bm32_rf,      "k_p4_wb16k_wqb_bm32_rf", fc_nax);
        load(impl->p_wb16k_wqb_bm64_rf,      "k_p4_wb16k_wqb_bm64_rf", fc_nax);

        // UP3-P9 restored PSO
        load(impl->p_precompute_chunk_rope,  "k_p4_precompute_chunk_rope_tables");

        // UP6-P1 Dual-View PSOs (PAIR-5b-256/1024 + shift_r and Geo-4T u32 + shift_r)
        // NOTE: k_p4_dv_* call p4_fma_ue8m0_safe which consumes kP4FastSc10To246 [[function_constant(6)]].
        load(impl->p_dv_pair5b_gemv_32_b1,    "k_p4_dv_pair5b_gemv_32_b1", fc_nax);
        load(impl->p_dv_pair5b_gemv_32_bn,    "k_p4_dv_pair5b_gemv_32_bn", fc_nax);
        load(impl->p_dv_pair5b_gemv_8_b1,     "k_p4_dv_pair5b_gemv_8_b1", fc_nax);
        load(impl->p_dv_pair5b_gemv_8_bn,     "k_p4_dv_pair5b_gemv_8_bn", fc_nax);
        load(impl->p_dv_pair5b_wqb_rope_8_b1, "k_p4_dv_pair5b_wqb_rope_8_b1", fc_nax);
        load(impl->p_dv_pair5b_wqb_rope_8_bn, "k_p4_dv_pair5b_wqb_rope_8_bn", fc_nax);
        load(impl->p_dv_pair5b_woa_aq,        "k_p4_dv_pair5b_woa_aq", fc_nax);
        load(impl->p_dv_pair5b_shared_swiglu, "k_p4_dv_pair5b_shared_swiglu", fc_nax);
        load(impl->p_dv_geo4t_gemv_b1,        "k_p4_dv_geo4t_gemv_b1", fc_nax);
        load(impl->p_dv_geo4t_gemv_bn,        "k_p4_dv_geo4t_gemv_bn", fc_nax);
        load(impl->p_dv_geo4t_wqb_rope_b1,    "k_p4_dv_geo4t_wqb_rope_b1", fc_nax);
        load(impl->p_dv_geo4t_wqb_rope_bn,    "k_p4_dv_geo4t_wqb_rope_bn", fc_nax);
        load(impl->p_dv_geo4t_woa_aq,         "k_p4_dv_geo4t_woa_aq", fc_nax);
        load(impl->p_dv_geo4t_shared_swiglu,  "k_p4_dv_geo4t_shared_swiglu", fc_nax);
        // UP6-P2: Strictly opt-in compilation of MXFP7 E3M3 7xuint32 PSOs (OFF by default!).
        // kP4CheckWeightNan MUST remain false for E3M3 (0x7F is finite -30.0; source E4M3FN validated pre-quant!).
        const char* e3m3_en = std::getenv("V41_OPT_IN_UP6_P2_DENSE_E3M3");
        if (ok && e3m3_en != nullptr && std::strcmp(e3m3_en, "1") == 0) {
            uint32_t unpack_u = 0u;
            if (const char* uenv = std::getenv("V41_UP6_P2_UNPACK")) {
                if (std::strcmp(uenv, "bf2_fma") == 0) unpack_u = 1u;
                else if (std::strcmp(uenv, "h2_hmul") == 0) unpack_u = 2u;
            }
            impl->e3m3_unpack = static_cast<P4E3m3UnpackMode>(unpack_u);
            auto make_fc_e3m3 = [&](uint32_t dual_mask) -> MTLFunctionConstantValues* {
                MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
                const bool e3_check_nan = false;
                [fc setConstantValue:&e3_check_nan type:MTLDataTypeBool atIndex:0];
                [fc setConstantValue:&unpack_u type:MTLDataTypeUInt atIndex:1];
                [fc setConstantValue:&dual_mask type:MTLDataTypeUInt atIndex:2];
                [fc setConstantValue:&fast_sc_10_to_246 type:MTLDataTypeBool atIndex:6];
                return fc;
            };
            MTLFunctionConstantValues* fc_m[3] = {make_fc_e3m3(1u), make_fc_e3m3(2u), make_fc_e3m3(3u)};
            static const char* kT64Dense[8] = {
                "k_p4_e3m3_t64_dense_bm64_sk1", "k_p4_e3m3_t64_dense_bm64_skn",
                "k_p4_e3m3_t64_dense_bm32_sk1", "k_p4_e3m3_t64_dense_bm32_skn",
                "k_p4_e3m3_t64_dense_bm64_sk1_gm", "k_p4_e3m3_t64_dense_bm64_skn_gm",
                "k_p4_e3m3_t64_dense_bm32_sk1_gm", "k_p4_e3m3_t64_dense_bm32_skn_gm",
            };
            static const char* kT64Swiglu[8] = {
                "k_p4_e3m3_t64_swiglu_bm64_sk1", "k_p4_e3m3_t64_swiglu_bm64_skn",
                "k_p4_e3m3_t64_swiglu_bm32_sk1", "k_p4_e3m3_t64_swiglu_bm32_skn",
                "k_p4_e3m3_t64_swiglu_bm64_sk1_gm", "k_p4_e3m3_t64_swiglu_bm64_skn_gm",
                "k_p4_e3m3_t64_swiglu_bm32_sk1_gm", "k_p4_e3m3_t64_swiglu_bm32_skn_gm",
            };
            static const char* kT64Wqb[8] = {
                "k_p4_e3m3_t64_wqb_rope_bm64_sk1", "k_p4_e3m3_t64_wqb_rope_bm64_skn",
                "k_p4_e3m3_t64_wqb_rope_bm32_sk1", "k_p4_e3m3_t64_wqb_rope_bm32_skn",
                "k_p4_e3m3_t64_wqb_rope_bm64_sk1_gm", "k_p4_e3m3_t64_wqb_rope_bm64_skn_gm",
                "k_p4_e3m3_t64_wqb_rope_bm32_sk1_gm", "k_p4_e3m3_t64_wqb_rope_bm32_skn_gm",
            };
            static const char* kT64Woa[8] = {
                "k_p4_e3m3_t64_woa_bm64_sk1", "k_p4_e3m3_t64_woa_bm64_skn",
                "k_p4_e3m3_t64_woa_bm32_sk1", "k_p4_e3m3_t64_woa_bm32_skn",
                "k_p4_e3m3_t64_woa_bm64_sk1_gm", "k_p4_e3m3_t64_woa_bm64_skn_gm",
                "k_p4_e3m3_t64_woa_bm32_sk1_gm", "k_p4_e3m3_t64_woa_bm32_skn_gm",
            };
            static const char* kRmDense[8] = {
                "k_p4_e3m3_rm_dense_bm64_sk1", "k_p4_e3m3_rm_dense_bm64_skn",
                "k_p4_e3m3_rm_dense_bm32_sk1", "k_p4_e3m3_rm_dense_bm32_skn",
                "k_p4_e3m3_rm_dense_bm64_sk1_gm", "k_p4_e3m3_rm_dense_bm64_skn_gm",
                "k_p4_e3m3_rm_dense_bm32_sk1_gm", "k_p4_e3m3_rm_dense_bm32_skn_gm",
            };
            static const char* kRmSwiglu[8] = {
                "k_p4_e3m3_rm_swiglu_bm64_sk1", "k_p4_e3m3_rm_swiglu_bm64_skn",
                "k_p4_e3m3_rm_swiglu_bm32_sk1", "k_p4_e3m3_rm_swiglu_bm32_skn",
                "k_p4_e3m3_rm_swiglu_bm64_sk1_gm", "k_p4_e3m3_rm_swiglu_bm64_skn_gm",
                "k_p4_e3m3_rm_swiglu_bm32_sk1_gm", "k_p4_e3m3_rm_swiglu_bm32_skn_gm",
            };
            static const char* kRmWqb[8] = {
                "k_p4_e3m3_rm_wqb_rope_bm64_sk1", "k_p4_e3m3_rm_wqb_rope_bm64_skn",
                "k_p4_e3m3_rm_wqb_rope_bm32_sk1", "k_p4_e3m3_rm_wqb_rope_bm32_skn",
                "k_p4_e3m3_rm_wqb_rope_bm64_sk1_gm", "k_p4_e3m3_rm_wqb_rope_bm64_skn_gm",
                "k_p4_e3m3_rm_wqb_rope_bm32_sk1_gm", "k_p4_e3m3_rm_wqb_rope_bm32_skn_gm",
            };
            static const char* kRmWoa[8] = {
                "k_p4_e3m3_rm_woa_bm64_sk1", "k_p4_e3m3_rm_woa_bm64_skn",
                "k_p4_e3m3_rm_woa_bm32_sk1", "k_p4_e3m3_rm_woa_bm32_skn",
                "k_p4_e3m3_rm_woa_bm64_sk1_gm", "k_p4_e3m3_rm_woa_bm64_skn_gm",
                "k_p4_e3m3_rm_woa_bm32_sk1_gm", "k_p4_e3m3_rm_woa_bm32_skn_gm",
            };
            load(impl->p_e3m3_audit, "k_p4_e3m3_audit_all_pairs", fc_m[2]);
            load(impl->p_e3m3_t64_gemv_b1_red, "k_p4_e3m3_t64_gemv_b1_reduce");
            for (int mi = 0; mi < 3; ++mi) {
                load(impl->p_e3m3_t64_gemv_b1[mi], "k_p4_e3m3_t64_gemv_b1", fc_m[mi]);
                load(impl->p_e3m3_rm_gemv_n4_bn[mi], "k_p4_e3m3_rm_gemv_n4_4sg_bn", fc_m[mi]);
                load(impl->p_e3m3_rm_gemv_swiglu[mi], "k_p4_e3m3_rm_gemv_shared_w13_swiglu", fc_m[mi]);
                for (int k = 0; k < 8; ++k) {
                    load(impl->p_e3m3_t64_dense[mi][k], kT64Dense[k], fc_m[mi]);
                    load(impl->p_e3m3_t64_swiglu[mi][k], kT64Swiglu[k], fc_m[mi]);
                    load(impl->p_e3m3_rm_dense[mi][k], kRmDense[k], fc_m[mi]);
                    load(impl->p_e3m3_rm_swiglu[mi][k], kRmSwiglu[k], fc_m[mi]);
                }
            }
            for (int k = 0; k < 8; ++k) {
                load(impl->p_e3m3_t64_wqb[k], kT64Wqb[k], fc_m[0]);
                load(impl->p_e3m3_t64_woa[k], kT64Woa[k], fc_m[0]);
                load(impl->p_e3m3_rm_wqb[k], kRmWqb[k], fc_m[0]);
                load(impl->p_e3m3_rm_woa[k], kRmWoa[k], fc_m[0]);
            }
            load(impl->p_e3m3_rm_gemv_wqb_bn, "k_p4_e3m3_rm_gemv_wqb_rope_bn", fc_m[0]);
            load(impl->p_e3m3_rm_gemv_woa_bn, "k_p4_e3m3_rm_gemv_woa_aq_bn", fc_m[0]);
            impl->e3m3_ready = ok;
        }
        if (ok) {
            std::lock_guard<std::mutex> lk(impl->e2m3_mu);
            // Pre-compile primary UP6-TB1 suite (E2M3_H2_zero, refit_s2d -> slot 1) so every
            // initialize()/compile check validates E2M3 Metal 4.1 kernels under MTLMathModeSafe!
            if (!impl->compile_e2m3_suite_locked(e2m3_suite_slot(kP4FmtE2M3H2Zero, false), err_out)) {
                ok = false;
            }
        }

        if (!ok) {
            delete impl;
            return false;
        }
        delete impl_;
        impl_ = impl;
        return true;
    }
}

bool DenseMxfp8Dispatcher::is_ready() const {
    return impl_ != nullptr && impl_->lib != nil;
}

bool DenseMxfp8Dispatcher::has_soa_woa() const {
    return impl_ != nullptr && impl_->p_soa_quant_woa_x != nil && impl_->p_woa_bm64_sk1_gm_soa != nil;
}

bool DenseMxfp8Dispatcher::e3m3_psos_ready() const {
    return impl_ != nullptr && impl_->e3m3_ready;
}

P4E3m3UnpackMode DenseMxfp8Dispatcher::e3m3_unpack_mode() const {
    return impl_ ? impl_->e3m3_unpack : P4E3m3UnpackMode::kHalf2ToF32;
}

bool DenseMxfp8Dispatcher::ensure_e2m3_psos(uint32_t wfmt, bool e2m3_reuse_s_orig, std::string* err_out) const {
    if (!impl_ || !impl_->lib || !impl_->compiler) {
        if (err_out) *err_out = "DenseMxfp8Dispatcher not initialized";
        return false;
    }
    if (wfmt == kP4FmtE4M3Fn) return true;
    if (wfmt > kP4FmtE2M3H1Nz03125) {
        if (err_out) *err_out = "Invalid P4WeightFormat for E2M3";
        return false;
    }
    const uint32_t slot = e2m3_suite_slot(wfmt, e2m3_reuse_s_orig);
    std::lock_guard<std::mutex> lk(impl_->e2m3_mu);
    return impl_->compile_e2m3_suite_locked(slot, err_out);
}

uint32_t DenseMxfp8Dispatcher::encode_gemv_b1to3(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint64_t gemv_args_gpu_addr,
    uint32_t wfmt,
    bool e2m3_reuse_s_orig) const
{
    const DenseRegimePlan plan = select_dense_regime(op, B, N, K);
    id<MTLComputePipelineState> pso = nil;
    uint32_t grid_x = 0u;
    uint32_t tg_threads = plan.tg_threads;

    const bool use_e2m3 = (wfmt != kP4FmtE4M3Fn);
    const E2M3PsoSuite* es = nullptr;
    if (use_e2m3) {
        const uint32_t slot = e2m3_suite_slot(wfmt, e2m3_reuse_s_orig);
        std::lock_guard<std::mutex> lk(impl_->e2m3_mu);
        if (!impl_->e2m3_suites[slot].ready &&
            !impl_->compile_e2m3_suite_locked(slot, nullptr)) {
            return 0u;
        }
        es = &impl_->e2m3_suites[slot];
    }

    if (B == 1u && op == DenseOpKind::kWoAActQuant) {
        id<MTLComputePipelineState> woa_pso = use_e2m3 ? es->p_gemv_woa_raw_b1 : impl_->p_gemv_woa_raw_b1;
        if (!woa_pso || !impl_->p_gemv_aq_inplace_b1) return 0u;
        [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:woa_pso];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
        [enc setComputePipelineState:impl_->p_gemv_aq_inplace_b1];
        [enc dispatchThreadgroups:MTLSizeMake((N + 127u) / 128u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return 2u;
    }

    // UP1-P06 opt-in burst decode-once GEMV (OMLX_V41_P4_BURST_GEMV=1)
    static const char* burst_env = std::getenv("OMLX_V41_P4_BURST_GEMV");
    const bool use_burst_gemv = !use_e2m3
                             && (burst_env != nullptr && burst_env[0] == '1' && burst_env[1] == '\0')
                             && (B >= 2u && B <= 16u) && (N >= 4096u && K >= 2048u)
                             && (op != DenseOpKind::kWqBRope && op != DenseOpKind::kWoAActQuant && op != DenseOpKind::kSharedW13SwiGLU)
                             && (impl_->p_gemv_burst_n32_8sg != nil);
    if (use_burst_gemv) {
        [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:impl_->p_gemv_burst_n32_8sg];
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (B + 3u) / 4u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return 1u;
    }

    if (op == DenseOpKind::kWqBRope) {
        if (use_e2m3) {
            if (B == 1u) {
                pso = es->p_gemv_wqb_rope_b1;
                grid_x = (N + 15u) / 16u;
                tg_threads = 128u;
            } else {
                pso = es->p_gemv_wqb_rope_bn;
                grid_x = (N + 3u) / 4u;
                tg_threads = 128u;
            }
        } else if (B == 1u) {
            pso = impl_->p_gemv_wqb_rope_b1;
            grid_x = (N + 15u) / 16u;
            tg_threads = 128u;
        } else if (B <= 4u) {
            pso = impl_->p_gemv_wqb_rope_n32_b4;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else if (B <= 6u) {
            // B in [5..6] STRICTLY wq_b!
            pso = impl_->p_gemv_wqb_rope_n32_b6;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else {
            // Defensive fallback if invoked directly with B > 6 outside select_dense_regime
            pso = impl_->p_gemv_wqb_rope_bn;
            grid_x = (N + 3u) / 4u;
            tg_threads = 128u;
        }
    } else if (op == DenseOpKind::kWoAActQuant) {
        pso = use_e2m3 ? es->p_gemv_woa_aq_bn : impl_->p_gemv_woa_aq_bn;
        grid_x = (N + 31u) / 32u;
        tg_threads = 256u;
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        pso = use_e2m3 ? es->p_gemv_shared_swiglu : impl_->p_gemv_shared_swiglu;
        grid_x = (N + 31u) / 32u; // N = N1 (2304)
        tg_threads = 256u;
    } else if (plan.use_n4_4sg_b4 || (op == DenseOpKind::kWqAWkv && B >= 2u && B <= 4u)) {
        if (use_e2m3 && B >= 4u) {
            pso = es->p_gemv_n32_8sg_b4;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else {
            pso = use_e2m3 ? es->p_gemv_n4_4sg_bn : impl_->p_gemv_n4_4sg_b4;
            grid_x = (N + 3u) / 4u;
            tg_threads = 128u;
        }
    } else if (plan.use_n32_hybrid || (op == DenseOpKind::kWoB && B <= 4u)) {
        if (B == 1u) {
            pso = use_e2m3 ? es->p_gemv_n32_8sg_b1 : impl_->p_gemv_n32_8sg_b1;
            grid_x = (N + plan.rows_per_tg - 1u) / plan.rows_per_tg;
            tg_threads = plan.tg_threads;
        } else {
            if (use_e2m3) {
                pso = (B == 4u) ? es->p_gemv_n32_8sg_b4 : es->p_gemv_n32_8sg_bn;
            } else {
                pso = (B <= 4u) ? impl_->p_gemv_n32_8sg_b4 : impl_->p_gemv_n32_8sg_bn;
            }
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        }
    } else {
        pso = use_e2m3 ? ((B == 1u) ? es->p_gemv_n4_4sg_b1 : es->p_gemv_n4_4sg_bn)
                       : ((B == 1u) ? impl_->p_gemv_n4_4sg_b1 : impl_->p_gemv_n4_4sg_bn);
        grid_x = (N + 3u) / 4u;
        tg_threads = 128u;
    }

    if (!pso) return 0u;
    [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_nax_gemm_part_only(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override,
    uint64_t gemv_args_gpu_addr) const
{
    const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    if (plan.regime == DenseRegime::kDecodeGemvB1to3) {
        if (gemv_args_gpu_addr == 0ull) return 0u;
        return encode_gemv_b1to3(enc, arg_table, op, M, N, K, gemv_args_gpu_addr);
    }
    const uint32_t sk = (plan.sk >= 1u) ? plan.sk : 1u;
    const bool split_k = (sk > 1u);
    uint32_t bm = plan.bm;
    // FORBID BM=128 on strided wo_a or non-Split-K ops (safety net!)
    if (bm == 128u && (!split_k || op == DenseOpKind::kWoAActQuant || op == DenseOpKind::kWqBRope)) {
        bm = 64u;
    }
    if (bm != 16u && bm != 32u && bm != 48u && bm != 64u && bm != 128u) {
        bm = 64u;
    }
    const bool need_gm = (M % bm != 0u);
    const uint32_t tg_threads = (bm == 128u) ? 256u : 128u;

    id<MTLComputePipelineState> pso = nil;
    uint32_t grid_x = (N + 63u) / 64u;
    const uint32_t grid_y = (M + bm - 1u) / bm;

    if (op == DenseOpKind::kWqBRope) {
        if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm64_skn_gm : impl_->p_wqb_bm64_skn)
                          : (need_gm ? impl_->p_wqb_bm64_sk1_gm : impl_->p_wqb_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm48_skn_gm : impl_->p_wqb_bm48_skn)
                          : (need_gm ? impl_->p_wqb_bm48_sk1_gm : impl_->p_wqb_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm16_skn_gm : impl_->p_wqb_bm16_skn)
                          : (need_gm ? impl_->p_wqb_bm16_sk1_gm : impl_->p_wqb_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm32_skn_gm : impl_->p_wqb_bm32_skn)
                          : (need_gm ? impl_->p_wqb_bm32_sk1_gm : impl_->p_wqb_bm32_sk1);
        }
    } else if (op == DenseOpKind::kWoAActQuant) {
        if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm64_skn_gm : impl_->p_woa_bm64_skn)
                          : (need_gm ? impl_->p_woa_bm64_sk1_gm : impl_->p_woa_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm48_skn_gm : impl_->p_woa_bm48_skn)
                          : (need_gm ? impl_->p_woa_bm48_sk1_gm : impl_->p_woa_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm16_skn_gm : impl_->p_woa_bm16_skn)
                          : (need_gm ? impl_->p_woa_bm16_sk1_gm : impl_->p_woa_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_woa_bm32_skn_gm : impl_->p_woa_bm32_skn)
                          : (need_gm ? impl_->p_woa_bm32_sk1_gm : impl_->p_woa_bm32_sk1);
        }
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        grid_x = (N + 31u) / 32u;
        if (bm == 128u) {
            pso = need_gm ? impl_->p_swiglu_bm128_skn_lf_gm : impl_->p_swiglu_bm128_skn_lf;
        } else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm64_skn_gm : impl_->p_swiglu_bm64_skn)
                          : (need_gm ? impl_->p_swiglu_bm64_sk1_gm : impl_->p_swiglu_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm48_skn_gm : impl_->p_swiglu_bm48_skn)
                          : (need_gm ? impl_->p_swiglu_bm48_sk1_gm : impl_->p_swiglu_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm16_skn_gm : impl_->p_swiglu_bm16_skn)
                          : (need_gm ? impl_->p_swiglu_bm16_sk1_gm : impl_->p_swiglu_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm32_skn_gm : impl_->p_swiglu_bm32_skn)
                          : (need_gm ? impl_->p_swiglu_bm32_sk1_gm : impl_->p_swiglu_bm32_sk1);
        }
    } else {
        if (bm == 128u) {
            if (plan.load_first) {
                pso = need_gm ? impl_->p_dense_bm128_skn_lf_gm : impl_->p_dense_bm128_skn_lf;
            } else {
                pso = need_gm ? impl_->p_dense_bm128_skn_rf_gm : impl_->p_dense_bm128_skn_rf;
            }
        } else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm64_skn_gm : impl_->p_dense_bm64_skn)
                          : (need_gm ? impl_->p_dense_bm64_sk1_gm : impl_->p_dense_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm48_skn_gm : impl_->p_dense_bm48_skn)
                          : (need_gm ? impl_->p_dense_bm48_sk1_gm : impl_->p_dense_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm16_skn_gm : impl_->p_dense_bm16_skn)
                          : (need_gm ? impl_->p_dense_bm16_sk1_gm : impl_->p_dense_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_dense_bm32_skn_gm : impl_->p_dense_bm32_skn)
                          : (need_gm ? impl_->p_dense_bm32_sk1_gm : impl_->p_dense_bm32_sk1);
        }
    }

    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, sk)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_nax_splitk_reduce_only(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override) const
{
    const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    if (plan.regime == DenseRegime::kDecodeGemvB1to3 || plan.sk <= 1u) {
        return 0u;
    }

    id<MTLComputePipelineState> red_pso = nil;
    if (op == DenseOpKind::kWqBRope) {
        red_pso = impl_->p_red_wqb_rope;
    } else if (op == DenseOpKind::kWoAActQuant) {
        red_pso = impl_->p_red_woa_aq;
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        red_pso = impl_->p_red_swiglu_aq;
    } else {
        red_pso = impl_->p_red_bf16;
    }

    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:red_pso];
    if (op == DenseOpKind::kWqBRope) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (op == DenseOpKind::kWoAActQuant) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        const size_t total_f4 = (size_t(M) * size_t(N)) / 4u;
        const size_t red_tgs = (total_f4 + 255u) / 256u;
        [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_gemv_b4_fp8act(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint32_t B,
    uint32_t N,
    uint64_t gemv_args_gpu_addr,
    uint64_t x_scales_gpu_addr) const
{
    if (!impl_ || !impl_->p_gemv_n32_8sg_b4_fp8act) return 0u;
    if (B == 0u || B > 4u || gemv_args_gpu_addr == 0ULL || x_scales_gpu_addr == 0ULL) return 0u;
    const uint32_t grid_x = (N + 31u) / 32u;
    [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
    [arg_table setAddress:x_scales_gpu_addr atIndex:1];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->p_gemv_n32_8sg_b4_fp8act];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_nax_gemm(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override,
    bool skip_reduce,
    uint32_t wfmt,
    bool e2m3_reuse_s_orig) const
{
    const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    const uint32_t sk = (plan.sk >= 1u) ? plan.sk : 1u;
    const bool split_k = (sk > 1u);

    const bool use_e2m3 = (wfmt != kP4FmtE4M3Fn);
    uint32_t bm = plan.bm;
    if (use_e2m3) {
        bm = (bm == 32u || bm == 16u) ? 32u : 64u;
    } else {
        if (bm == 128u && (!split_k || op == DenseOpKind::kWoAActQuant || op == DenseOpKind::kWqBRope)) {
            bm = 64u;
        }
        if (bm != 16u && bm != 32u && bm != 48u && bm != 64u && bm != 128u) {
            bm = 64u;
        }
    }
    const bool need_gm = (M % bm != 0u);
    const uint32_t tg_threads = (!use_e2m3 && bm == 128u) ? 256u : 128u;
    const E2M3PsoSuite* es = nullptr;
    if (use_e2m3) {
        const uint32_t slot = e2m3_suite_slot(wfmt, e2m3_reuse_s_orig);
        std::lock_guard<std::mutex> lk(impl_->e2m3_mu);
        if (!impl_->e2m3_suites[slot].ready &&
            !impl_->compile_e2m3_suite_locked(slot, nullptr)) {
            return 0u;
        }
        es = &impl_->e2m3_suites[slot];
    }

    id<MTLComputePipelineState> pso = nil;
    id<MTLComputePipelineState> red_pso = nil;
    uint32_t grid_x = (N + 63u) / 64u;
    const uint32_t grid_y = (M + bm - 1u) / bm;
    const bool use_lf64 = (!use_e2m3 && !split_k && bm == 64u && plan.use_loadfirst && p4_loadfirst_whitelisted(op, M));

    if (op == DenseOpKind::kWqBRope) {
        if (use_e2m3) {
            if (bm == 64u) pso = split_k ? (need_gm ? es->p_wqb_bm64_skn_gm : es->p_wqb_bm64_skn) : (need_gm ? es->p_wqb_bm64_sk1_gm : es->p_wqb_bm64_sk1);
            else           pso = split_k ? (need_gm ? es->p_wqb_bm32_skn_gm : es->p_wqb_bm32_skn) : (need_gm ? es->p_wqb_bm32_sk1_gm : es->p_wqb_bm32_sk1);
        } else if (use_lf64) {
            pso = need_gm ? impl_->p_wqb_bm64_sk1_gm_lf : impl_->p_wqb_bm64_sk1_lf;
        } else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm64_skn_gm : impl_->p_wqb_bm64_skn) : (need_gm ? impl_->p_wqb_bm64_sk1_gm : impl_->p_wqb_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm48_skn_gm : impl_->p_wqb_bm48_skn) : (need_gm ? impl_->p_wqb_bm48_sk1_gm : impl_->p_wqb_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm16_skn_gm : impl_->p_wqb_bm16_skn) : (need_gm ? impl_->p_wqb_bm16_sk1_gm : impl_->p_wqb_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm32_skn_gm : impl_->p_wqb_bm32_skn) : (need_gm ? impl_->p_wqb_bm32_sk1_gm : impl_->p_wqb_bm32_sk1);
        }
        red_pso = impl_->p_red_wqb_rope;
    } else if (op == DenseOpKind::kWoAActQuant) {
        if (use_e2m3) {
            if (bm == 64u) pso = split_k ? (need_gm ? es->p_woa_bm64_skn_gm : es->p_woa_bm64_skn) : (need_gm ? es->p_woa_bm64_sk1_gm : es->p_woa_bm64_sk1);
            else           pso = split_k ? (need_gm ? es->p_woa_bm32_skn_gm : es->p_woa_bm32_skn) : (need_gm ? es->p_woa_bm32_sk1_gm : es->p_woa_bm32_sk1);
        } else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm64_skn_gm : impl_->p_woa_bm64_skn) : (need_gm ? impl_->p_woa_bm64_sk1_gm : impl_->p_woa_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm48_skn_gm : impl_->p_woa_bm48_skn) : (need_gm ? impl_->p_woa_bm48_sk1_gm : impl_->p_woa_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm16_skn_gm : impl_->p_woa_bm16_skn) : (need_gm ? impl_->p_woa_bm16_sk1_gm : impl_->p_woa_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_woa_bm32_skn_gm : impl_->p_woa_bm32_skn) : (need_gm ? impl_->p_woa_bm32_sk1_gm : impl_->p_woa_bm32_sk1);
        }
        red_pso = impl_->p_red_woa_aq;
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        grid_x = (N + 31u) / 32u;
        if (use_e2m3) {
            if (bm == 64u) pso = split_k ? (need_gm ? es->p_swiglu_bm64_skn_gm : es->p_swiglu_bm64_skn) : (need_gm ? es->p_swiglu_bm64_sk1_gm : es->p_swiglu_bm64_sk1);
            else           pso = split_k ? (need_gm ? es->p_swiglu_bm32_skn_gm : es->p_swiglu_bm32_skn) : (need_gm ? es->p_swiglu_bm32_sk1_gm : es->p_swiglu_bm32_sk1);
        } else if (bm == 128u) {
            pso = need_gm ? impl_->p_swiglu_bm128_skn_lf_gm : impl_->p_swiglu_bm128_skn_lf;
        } else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm64_skn_gm : impl_->p_swiglu_bm64_skn) : (need_gm ? impl_->p_swiglu_bm64_sk1_gm : impl_->p_swiglu_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm48_skn_gm : impl_->p_swiglu_bm48_skn) : (need_gm ? impl_->p_swiglu_bm48_sk1_gm : impl_->p_swiglu_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm16_skn_gm : impl_->p_swiglu_bm16_skn) : (need_gm ? impl_->p_swiglu_bm16_sk1_gm : impl_->p_swiglu_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm32_skn_gm : impl_->p_swiglu_bm32_skn) : (need_gm ? impl_->p_swiglu_bm32_sk1_gm : impl_->p_swiglu_bm32_sk1);
        }
        red_pso = impl_->p_red_swiglu_aq;
    } else {
        if (use_e2m3) {
            if (bm == 64u) pso = split_k ? (need_gm ? es->p_dense_bm64_skn_gm : es->p_dense_bm64_skn) : (need_gm ? es->p_dense_bm64_sk1_gm : es->p_dense_bm64_sk1);
            else           pso = split_k ? (need_gm ? es->p_dense_bm32_skn_gm : es->p_dense_bm32_skn) : (need_gm ? es->p_dense_bm32_sk1_gm : es->p_dense_bm32_sk1);
        } else if (bm == 128u) {
            if (plan.load_first) {
                pso = need_gm ? impl_->p_dense_bm128_skn_lf_gm : impl_->p_dense_bm128_skn_lf;
            } else {
                pso = need_gm ? impl_->p_dense_bm128_skn_rf_gm : impl_->p_dense_bm128_skn_rf;
            }
        } else if (use_lf64) {
            pso = need_gm ? impl_->p_dense_bm64_sk1_gm_lf : impl_->p_dense_bm64_sk1_lf;
        } else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm64_skn_gm : impl_->p_dense_bm64_skn) : (need_gm ? impl_->p_dense_bm64_sk1_gm : impl_->p_dense_bm64_sk1);
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm48_skn_gm : impl_->p_dense_bm48_skn) : (need_gm ? impl_->p_dense_bm48_sk1_gm : impl_->p_dense_bm48_sk1);
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm16_skn_gm : impl_->p_dense_bm16_skn) : (need_gm ? impl_->p_dense_bm16_sk1_gm : impl_->p_dense_bm16_sk1);
        } else {
            pso = split_k ? (need_gm ? impl_->p_dense_bm32_skn_gm : impl_->p_dense_bm32_skn) : (need_gm ? impl_->p_dense_bm32_sk1_gm : impl_->p_dense_bm32_sk1);
        }
        red_pso = impl_->p_red_bf16;
    }

    if (!pso || (split_k && !red_pso)) return 0u;
    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];

    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, sk)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];

    if (!split_k || skip_reduce) return 1u;

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    [enc setComputePipelineState:red_pso];
    if (op == DenseOpKind::kWqBRope) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (op == DenseOpKind::kWoAActQuant) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        const size_t total_f4 = (size_t(M) * size_t(N)) / 4u;
        const size_t red_tgs = (total_f4 + 255u) / 256u;
        [enc dispatchThreadgroups:MTLSizeMake(red_tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 2u;
}

void DenseMxfp8Dispatcher::set_dualview_config(uint32_t codec, uint32_t m_crossover) {
    if (!impl_) return;
    impl_->dv_codec.store(codec, std::memory_order_release);
    impl_->dv_m_crossover.store(m_crossover, std::memory_order_release);
}

uint32_t DenseMxfp8Dispatcher::dualview_codec() const {
    return impl_ ? impl_->dv_codec.load(std::memory_order_acquire) : kDvCodecRaw;
}

uint32_t DenseMxfp8Dispatcher::dualview_m_crossover() const {
    return impl_ ? impl_->dv_m_crossover.load(std::memory_order_acquire) : 0u;
}

uint32_t DenseMxfp8Dispatcher::encode_dualview_gemv(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint64_t gemv_args_gpu_addr,
    uint32_t codec_override) const
{
    if (!impl_) return 0u;
    const uint32_t codec = (codec_override != 0u) ? codec_override : impl_->dv_codec.load(std::memory_order_acquire);
    if (codec == kDvCodecRaw) return 0u;
    id<MTLComputePipelineState> pso = nil;
    uint32_t grid_x = 1u;
    uint32_t tg_threads = 128u;

    if (codec == kDvCodecPair5b) {
        const bool use_8lane = (op == DenseOpKind::kWqBRope ||
                                op == DenseOpKind::kIndexerWqB ||
                                op == DenseOpKind::kSharedW2 ||
                                (K % 1024u != 0u));
        if (op == DenseOpKind::kWqBRope) {
            pso = (B == 1u) ? impl_->p_dv_pair5b_wqb_rope_8_b1 : impl_->p_dv_pair5b_wqb_rope_8_bn;
            grid_x = (N + 15u) / 16u;
        } else if (op == DenseOpKind::kWoAActQuant) {
            pso = impl_->p_dv_pair5b_woa_aq;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else if (op == DenseOpKind::kSharedW13SwiGLU) {
            pso = impl_->p_dv_pair5b_shared_swiglu;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else if (use_8lane) {
            pso = (B == 1u) ? impl_->p_dv_pair5b_gemv_8_b1 : impl_->p_dv_pair5b_gemv_8_bn;
            grid_x = (N + 15u) / 16u;
        } else {
            pso = (B == 1u) ? impl_->p_dv_pair5b_gemv_32_b1 : impl_->p_dv_pair5b_gemv_32_bn;
            grid_x = (N + 3u) / 4u;
        }
    } else {
        // SplitZip-Geo-4T (u32) + shift_r + TGMem X-staging
        if (op == DenseOpKind::kWqBRope) {
            pso = (B == 1u) ? impl_->p_dv_geo4t_wqb_rope_b1 : impl_->p_dv_geo4t_wqb_rope_bn;
            grid_x = (N + 3u) / 4u;
        } else if (op == DenseOpKind::kWoAActQuant) {
            pso = impl_->p_dv_geo4t_woa_aq;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else if (op == DenseOpKind::kSharedW13SwiGLU) {
            pso = impl_->p_dv_geo4t_shared_swiglu;
            grid_x = (N + 31u) / 32u;
            tg_threads = 256u;
        } else {
            pso = (B == 1u) ? impl_->p_dv_geo4t_gemv_b1 : impl_->p_dv_geo4t_gemv_bn;
            grid_x = (N + 3u) / 4u;
        }
    }

    if (pso == nil) return 0u;
    [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_dense_op(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemv_args_gpu_addr,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override,
    bool skip_reduce,
    uint32_t wfmt,
    bool e2m3_reuse_s_orig) const
{
    const DenseRegimePlan auto_plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    const bool use_gemv = (auto_plan.regime == DenseRegime::kDecodeGemvB1to3);
    if (use_gemv) {
        return encode_gemv_b1to3(enc, arg_table, op, M, N, K, gemv_args_gpu_addr, wfmt, e2m3_reuse_s_orig);
    }
    return encode_nax_gemm(enc, arg_table, op, M, N, K, gemm_args_gpu_addr, &auto_plan, skip_reduce, wfmt, e2m3_reuse_s_orig);
}

uint32_t DenseMxfp8Dispatcher::encode_dense_op_ex(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemv_args_gpu_addr,
    uint64_t gemm_args_gpu_addr,
    uint32_t dual_e3m3_mask,
    P4WeightFormat fmt,
    uint64_t part_out_gpu_addr,
    const DenseRegimePlan* plan_override) const
{
    if (dual_e3m3_mask == 0u || fmt == P4WeightFormat::kE4M3FnRaw || !e3m3_psos_ready()) {
        return encode_dense_op(enc, arg_table, op, M, N, K, gemv_args_gpu_addr, gemm_args_gpu_addr, plan_override);
    }
    const int mi = int(std::min<uint32_t>(std::max<uint32_t>(dual_e3m3_mask, 1u), 3u) - 1u);
    const bool is_rm = (fmt == P4WeightFormat::kE3m3RmBk256);

    // RM B=1..16 GEMV (0 extra ptr regs; handles dual mixed eligibility via kP4E3m3DualMask)
    if (is_rm && M <= 16u && gemv_args_gpu_addr != 0ULL) {
        id<MTLComputePipelineState> pso = nil;
        uint32_t grid_x = 0u;
        uint32_t threads = 128u;
        if (op == DenseOpKind::kWqBRope) {
            pso = impl_->p_e3m3_rm_gemv_wqb_bn;
            grid_x = (N + 3u) / 4u;
            threads = 128u;
        } else if (op == DenseOpKind::kWoAActQuant) {
            pso = impl_->p_e3m3_rm_gemv_woa_bn;
            grid_x = (N + 31u) / 32u;
            threads = 256u;
        } else if (op == DenseOpKind::kSharedW13SwiGLU) {
            pso = impl_->p_e3m3_rm_gemv_swiglu[mi];
            grid_x = (N + 31u) / 32u;
            threads = 256u;
        } else {
            pso = impl_->p_e3m3_rm_gemv_n4_bn[mi];
            grid_x = (N + 3u) / 4u;
            threads = 128u;
        }
        [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        return 1u;
    }

    // Tile64 K-split escape-free B=1 tile-GEMV for raw linear ops (when gemv_args supplied)
    if (!is_rm && M == 1u && gemv_args_gpu_addr != 0ULL &&
        op != DenseOpKind::kWqBRope && op != DenseOpKind::kWoAActQuant && op != DenseOpKind::kSharedW13SwiGLU) {
        const uint32_t grid_x = (N + 63u) / 64u;
        const uint32_t k_split = (part_out_gpu_addr != 0ULL && grid_x < 160u && (K % 256u == 0u)) ? 4u : 1u;
        [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
        [arg_table setAddress:(part_out_gpu_addr != 0ULL ? part_out_gpu_addr : gemv_args_gpu_addr) atIndex:1];
        [enc setArgumentTable:arg_table];
        [enc setComputePipelineState:impl_->p_e3m3_t64_gemv_b1[mi]];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, k_split, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (k_split > 1u) {
            [enc barrierAfterEncoderStages:MTLStageDispatch
                       beforeEncoderStages:MTLStageDispatch
                         visibilityOptions:MTL4VisibilityOptionDevice];
            [enc setComputePipelineState:impl_->p_e3m3_t64_gemv_b1_red];
            [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, k_split, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            return 2u;
        }
        return 1u;
    }

    // NAX BM=32/64 (+ Split-K) path for Tile64 (16 KiB) or RM coop-TG BK_stage=256 (30 KiB)
    DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    uint32_t bm = (plan.bm == 64u) ? 64u : 32u;
    uint32_t sk = (plan.sk >= 1u) ? plan.sk : 1u;
    if (is_rm && sk > 1u && (K % (sk * 256u)) != 0u) {
        sk = 1u; // Enforce k_abs % 256 == 0 precondition for RM BK_stage=256 coop loader
    }
    const bool split_k = (sk > 1u);
    const bool need_gm = (M % bm != 0u);
    const int idx = ((bm == 32u) ? 2 : 0) + (split_k ? 1 : 0) + (need_gm ? 4 : 0);

    id<MTLComputePipelineState> pso = nil;
    id<MTLComputePipelineState> red_pso = nil;
    uint32_t grid_x = (N + 63u) / 64u;
    const uint32_t grid_y = (M + bm - 1u) / bm;

    if (op == DenseOpKind::kWqBRope) {
        pso = is_rm ? impl_->p_e3m3_rm_wqb[idx] : impl_->p_e3m3_t64_wqb[idx];
        red_pso = impl_->p_red_wqb_rope;
    } else if (op == DenseOpKind::kWoAActQuant) {
        pso = is_rm ? impl_->p_e3m3_rm_woa[idx] : impl_->p_e3m3_t64_woa[idx];
        red_pso = impl_->p_red_woa_aq;
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        grid_x = (N + 31u) / 32u;
        pso = is_rm ? impl_->p_e3m3_rm_swiglu[mi][idx] : impl_->p_e3m3_t64_swiglu[mi][idx];
        red_pso = impl_->p_red_swiglu_aq;
    } else {
        pso = is_rm ? impl_->p_e3m3_rm_dense[mi][idx] : impl_->p_e3m3_t64_dense[mi][idx];
        red_pso = impl_->p_red_bf16;
    }

    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, sk)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (!split_k) return 1u;

    [enc barrierAfterEncoderStages:MTLStageDispatch
               beforeEncoderStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
    [enc setComputePipelineState:red_pso];
    if (op == DenseOpKind::kWqBRope) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else if (op == DenseOpKind::kWoAActQuant || op == DenseOpKind::kSharedW13SwiGLU) {
        [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    } else {
        const size_t total_f4 = (size_t(M) * size_t(N)) / 4u;
        [enc dispatchThreadgroups:MTLSizeMake((total_f4 + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return 2u;
}

uint32_t DenseMxfp8Dispatcher::encode_shared_w2_combine(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t topk,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override) const
{
    const DenseRegimePlan plan = plan_override ? *plan_override : select_shared_w2_concurrent_regime(M, N, K);
    if (!can_fuse_shared_w2_combine(M, N, K, plan, topk)) {
        std::fprintf(stderr,
            "[UP6-P6] ERROR: encode_shared_w2_combine forbidden for M=%u N=%u K=%u topk=%u regime=%u bm=%u sk=%u "
            "(requires M>=512 && SK==1 && BM==64 && N%%64==0 && K%%64==0 && topk>0)\n",
            M, N, K, topk, static_cast<unsigned>(plan.regime), plan.bm, plan.sk);
        return 0u;
    }
    const bool need_gm = (M % 64u != 0u);
    // Preserve NP-7 loadfirst whitelist strictly on {wq_b, sh_w2} @ M >= 4096 (RUN_FIRST for 512 <= M < 4096).
    const bool load_first = (M >= 4096u);
    id<MTLComputePipelineState> pso = load_first
        ? (need_gm ? impl_->p_shw2_combine_bm64_sk1_lf_gm : impl_->p_shw2_combine_bm64_sk1_lf)
        : (need_gm ? impl_->p_shw2_combine_bm64_sk1_gm    : impl_->p_shw2_combine_bm64_sk1);
    const uint32_t grid_x = (N + 63u) / 64u;
    const uint32_t grid_y = (M + 63u) / 64u;

    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1u;
}

// ----------------------------------------------------------------------------
// Restored UP1-P06,P07,P10,P11 / UP2-P04,P10 / UP3-P9 fast-path encoders
// ----------------------------------------------------------------------------

uint32_t DenseMxfp8Dispatcher::encode_woa_soa_quant(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint32_t M,
    uint32_t K,
    uint64_t gemm_args_gpu_addr) const
{
    if (!impl_ || !impl_->p_soa_quant_woa_x || M == 0u || K == 0u) return 0u;
    const uint32_t n_groups = K >> 5;
    const uint32_t gx = (n_groups + 3u) / 4u;
    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->p_soa_quant_woa_x];
    [enc dispatchThreadgroups:MTLSizeMake(gx, M, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1u;
}

bool DenseMxfp8Dispatcher::encode_nax_gemm_compute_only(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan& plan,
    uint32_t splitk_mode,
    uint64_t splitk_cnt_addr,
    bool use_soa_mxfp8_act) const
{
    if (!impl_ || M == 0u || N == 0u || K == 0u) return false;
    const uint32_t bm = (plan.bm > 0u) ? plan.bm : 64u;
    const uint32_t sk = (plan.sk >= 1u) ? plan.sk : 1u;
    const bool split_k = (sk > 1u);
    const bool lf = plan.load_first;
    const uint32_t grid_x = (op == DenseOpKind::kSharedW13SwiGLU) ? ((N + 31u) / 32u) : ((N + 63u) / 64u);
    const uint32_t grid_y_base = (M + bm - 1u) / bm;

    const bool can_streamk =
        splitk_mode == kP4SplitKModeStreamK160 &&
        bm == 32u &&
        (K % 64u == 0u) &&
        (op == DenseOpKind::kWqAWkv || op == DenseOpKind::kSharedW13SwiGLU) &&
        p4_streamk_is_exact_dense(grid_x * grid_y_base, K / 64u, kP4StreamKStaticTGs);

    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];

    if (can_streamk) {
        id<MTLComputePipelineState> sk_pso = (op == DenseOpKind::kSharedW13SwiGLU)
            ? impl_->p_streamk_swiglu_bm32 : impl_->p_streamk_dense_bm32;
        if (sk_pso == nil) return false;
        [enc setComputePipelineState:sk_pso];
        [enc dispatchThreadgroups:MTLSizeMake(kP4StreamKStaticTGs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    // Optional UP2-P04 WbTg16K spin-free last-arriver path (SK == 2 only)
    if (plan.use_wb_16k && sk == 2u) {
        id<MTLComputePipelineState> wb_pso = nil;
        if (op == DenseOpKind::kWqBRope && (bm == 32u || bm == 64u)) {
            wb_pso = (bm == 64u) ? impl_->p_wb16k_wqb_bm64_rf : impl_->p_wb16k_wqb_bm32_rf;
        } else if (op == DenseOpKind::kWoAActQuant && (bm == 32u || bm == 48u || bm == 64u)) {
            wb_pso = (bm == 64u) ? impl_->p_wb16k_woa_bm64_rf
                   : ((bm == 48u) ? impl_->p_wb16k_woa_bm48_rf : impl_->p_wb16k_woa_bm32_rf);
        } else if (op == DenseOpKind::kSharedW13SwiGLU) {
            if (bm == 128u)     wb_pso = impl_->p_wb16k_swiglu_bm128_lf;
            else if (bm == 96u) wb_pso = impl_->p_wb16k_swiglu_bm96_rf;
            else if (bm == 64u) wb_pso = impl_->p_wb16k_swiglu_bm64_rf;
            else if (bm == 48u) wb_pso = impl_->p_wb16k_swiglu_bm48_rf;
            else if (bm == 32u) wb_pso = impl_->p_wb16k_swiglu_bm32_rf;
        } else if (op != DenseOpKind::kWqBRope && op != DenseOpKind::kWoAActQuant) {
            if (bm == 128u)     wb_pso = lf ? impl_->p_wb16k_dense_bm128_lf : impl_->p_wb16k_dense_bm128_rf;
            else if (bm == 96u) wb_pso = impl_->p_wb16k_dense_bm96_rf;
            else if (bm == 72u) wb_pso = impl_->p_wb16k_dense_bm72_rf;
            else if (bm == 64u) wb_pso = lf ? impl_->p_wb16k_dense_bm64_lf : impl_->p_wb16k_dense_bm64_rf;
            else if (bm == 48u) wb_pso = lf ? impl_->p_wb16k_dense_bm48_lf : impl_->p_wb16k_dense_bm48_rf;
            else if (bm == 32u) wb_pso = lf ? impl_->p_wb16k_dense_bm32_lf : impl_->p_wb16k_dense_bm32_rf;
        }
        if (wb_pso != nil) {
            const uint32_t wb_thr = (bm >= 72u) ? 256u : 128u;
            [enc setComputePipelineState:wb_pso];
            [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y_base, 2)
                threadsPerThreadgroup:MTLSizeMake(wb_thr, 1, 1)];
            return false; // self-reduced!
        }
    }

    id<MTLComputePipelineState> pso = nil;
    uint32_t eff_bm = bm;
    const bool need_gm = (M % bm != 0u);
    if (op == DenseOpKind::kWqBRope) {
        if (bm == 128u && !split_k)     { pso = impl_->p_wqb_bm128_sk1_rf; eff_bm = 128u; }
        else if (bm == 96u && !split_k) { pso = impl_->p_wqb_bm96_sk1_rf;  eff_bm = 96u; }
        else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm64_skn_gm : impl_->p_wqb_bm64_skn)
                          : (need_gm ? impl_->p_wqb_bm64_sk1_gm : impl_->p_wqb_bm64_sk1);
            eff_bm = 64u;
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm48_skn_gm : impl_->p_wqb_bm48_skn)
                          : (need_gm ? impl_->p_wqb_bm48_sk1_gm : impl_->p_wqb_bm48_sk1);
            eff_bm = 48u;
        } else if (bm == 24u && !split_k) { pso = impl_->p_wqb_bm24_sk1_gm; eff_bm = 24u; }
        else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_wqb_bm16_skn_gm : impl_->p_wqb_bm16_skn)
                          : (need_gm ? impl_->p_wqb_bm16_sk1_gm : impl_->p_wqb_bm16_sk1);
            eff_bm = 16u;
        } else {
            eff_bm = 32u;
            const bool gm32 = (M % 32u != 0u);
            pso = split_k ? (gm32 ? impl_->p_wqb_bm32_skn_gm : impl_->p_wqb_bm32_skn)
                          : (gm32 ? impl_->p_wqb_bm32_sk1_gm : impl_->p_wqb_bm32_sk1);
        }
    } else if (op == DenseOpKind::kWoAActQuant) {
        if (bm == 128u && !split_k)     { pso = impl_->p_woa_bm128_sk1_rf; eff_bm = 128u; }
        else if (bm == 96u && !split_k) { pso = impl_->p_woa_bm96_sk1_rf;  eff_bm = 96u; }
        else if (bm == 64u) {
            if (!split_k && use_soa_mxfp8_act && impl_->p_woa_bm64_sk1_gm_soa != nil) {
                pso = impl_->p_woa_bm64_sk1_gm_soa;
            } else {
                pso = split_k ? (need_gm ? impl_->p_woa_bm64_skn_gm : impl_->p_woa_bm64_skn)
                              : (need_gm ? impl_->p_woa_bm64_sk1_gm : impl_->p_woa_bm64_sk1);
            }
            eff_bm = 64u;
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm48_skn_gm : impl_->p_woa_bm48_skn)
                          : (need_gm ? impl_->p_woa_bm48_sk1_gm : impl_->p_woa_bm48_sk1);
            eff_bm = 48u;
        } else if (bm == 24u && !split_k) { pso = impl_->p_woa_bm24_sk1_gm; eff_bm = 24u; }
        else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_woa_bm16_skn_gm : impl_->p_woa_bm16_skn)
                          : (need_gm ? impl_->p_woa_bm16_sk1_gm : impl_->p_woa_bm16_sk1);
            eff_bm = 16u;
        } else {
            eff_bm = 32u;
            const bool gm32 = (M % 32u != 0u);
            pso = split_k ? (gm32 ? impl_->p_woa_bm32_skn_gm : impl_->p_woa_bm32_skn)
                          : (gm32 ? impl_->p_woa_bm32_sk1_gm : impl_->p_woa_bm32_sk1);
        }
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        if (bm == 128u)     { pso = split_k ? impl_->p_swiglu_bm128_skn_lf_u2 : impl_->p_swiglu_bm128_sk1_lf; eff_bm = 128u; }
        else if (bm == 96u) { pso = split_k ? impl_->p_swiglu_bm96_skn_rf  : impl_->p_swiglu_bm96_sk1_rf;     eff_bm = 96u; }
        else if (bm == 64u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm64_skn_gm : impl_->p_swiglu_bm64_skn)
                          : (need_gm ? impl_->p_swiglu_bm64_sk1_gm : impl_->p_swiglu_bm64_sk1);
            eff_bm = 64u;
        } else if (bm == 48u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm48_skn_gm : impl_->p_swiglu_bm48_skn)
                          : (need_gm ? impl_->p_swiglu_bm48_sk1_gm : impl_->p_swiglu_bm48_sk1);
            eff_bm = 48u;
        } else if (bm == 24u) {
            pso = split_k ? impl_->p_swiglu_bm24_skn_gm : impl_->p_swiglu_bm24_sk1_gm;
            eff_bm = 24u;
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_swiglu_bm16_skn_gm : impl_->p_swiglu_bm16_skn)
                          : (need_gm ? impl_->p_swiglu_bm16_sk1_gm : impl_->p_swiglu_bm16_sk1);
            eff_bm = 16u;
        } else {
            eff_bm = 32u;
            const bool gm32 = (M % 32u != 0u);
            pso = split_k ? (gm32 ? impl_->p_swiglu_bm32_skn_gm : impl_->p_swiglu_bm32_skn)
                          : (gm32 ? impl_->p_swiglu_bm32_sk1_gm : impl_->p_swiglu_bm32_sk1);
        }
    } else {
        static const char* v8k_env = std::getenv("OMLX_V41_P4_8K_VARIANT");
        const bool use_8k = (v8k_env != nullptr && v8k_env[0] == '1' && v8k_env[1] == '\0');
        if (bm == 128u) {
            pso = split_k ? (lf ? impl_->p_dense_bm128_skn_lf_u2 : impl_->p_dense_bm128_skn_rf_u2)
                          : (lf ? impl_->p_dense_bm128_sk1_lf : impl_->p_dense_bm128_sk1_rf);
            eff_bm = 128u;
        } else if (bm == 96u) {
            pso = split_k ? impl_->p_dense_bm96_skn_rf : impl_->p_dense_bm96_sk1_rf;
            eff_bm = 96u;
        } else if (bm == 72u) {
            pso = split_k ? impl_->p_dense_bm72_skn_rf : impl_->p_dense_bm72_sk1_rf;
            eff_bm = 72u;
        } else if (bm == 64u) {
            if (lf) {
                pso = split_k ? (need_gm ? impl_->p_dense_bm64_skn_gm_lf : impl_->p_dense_bm64_skn_lf)
                              : (need_gm ? impl_->p_dense_bm64_sk1_gm_lf : impl_->p_dense_bm64_sk1_lf);
            } else {
                pso = split_k ? (need_gm ? impl_->p_dense_bm64_skn_gm : impl_->p_dense_bm64_skn)
                              : (need_gm ? impl_->p_dense_bm64_sk1_gm : impl_->p_dense_bm64_sk1);
            }
            eff_bm = 64u;
        } else if (bm == 48u) {
            pso = split_k ? (lf ? impl_->p_dense_bm48_skn_gm_lf : (need_gm ? impl_->p_dense_bm48_skn_gm : impl_->p_dense_bm48_skn))
                          : (need_gm ? impl_->p_dense_bm48_sk1_gm : impl_->p_dense_bm48_sk1);
            eff_bm = 48u;
        } else if (bm == 24u) {
            pso = split_k ? impl_->p_dense_bm24_skn_gm : impl_->p_dense_bm24_sk1_gm;
            eff_bm = 24u;
        } else if (bm == 16u) {
            pso = split_k ? (need_gm ? impl_->p_dense_bm16_skn_gm : impl_->p_dense_bm16_skn)
                          : (need_gm ? impl_->p_dense_bm16_sk1_gm : impl_->p_dense_bm16_sk1);
            eff_bm = 16u;
        } else if (use_8k && (K % 32u == 0u)) {
            eff_bm = 32u;
            const bool gm32 = (M % 32u != 0u);
            pso = split_k ? (gm32 ? impl_->p_dense_bm32_8k_skn_gm : impl_->p_dense_bm32_8k_skn)
                          : (gm32 ? impl_->p_dense_bm32_8k_gm : impl_->p_dense_bm32_8k);
        } else {
            eff_bm = 32u;
            const bool gm32 = (M % 32u != 0u);
            pso = split_k ? (gm32 ? impl_->p_dense_bm32_skn_gm : impl_->p_dense_bm32_skn)
                          : (gm32 ? impl_->p_dense_bm32_sk1_gm : impl_->p_dense_bm32_sk1);
        }
    }

    if (pso == nil) return false;
    const uint32_t eff_thr = (eff_bm >= 72u) ? 256u : 128u;
    const uint32_t grid_y = (M + eff_bm - 1u) / eff_bm;
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, sk)
        threadsPerThreadgroup:MTLSizeMake(eff_thr, 1, 1)];
    const bool last_arriver_active =
        (splitk_mode == kP4SplitKModeLastArriver) && (splitk_cnt_addr != 0ull);
    return split_k && !last_arriver_active;
}

uint32_t DenseMxfp8Dispatcher::encode_nax_gemm_reduce_only(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan& plan,
    uint32_t splitk_mode) const
{
    if (!impl_ || M == 0u || N == 0u) return 0u;
    const uint32_t bm = (plan.bm == 32u) ? 32u : 64u;
    const uint32_t grid_x = (op == DenseOpKind::kSharedW13SwiGLU) ? ((N + 31u) / 32u) : ((N + 63u) / 64u);
    const uint32_t grid_y = (M + bm - 1u) / bm;
    const bool use_streamk =
        splitk_mode == kP4SplitKModeStreamK160 &&
        bm == 32u &&
        (K % 64u == 0u) &&
        (op == DenseOpKind::kWqAWkv || op == DenseOpKind::kSharedW13SwiGLU) &&
        p4_streamk_is_exact_dense(grid_x * grid_y, K / 64u, kP4StreamKStaticTGs);

    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];

    if (use_streamk) {
        id<MTLComputePipelineState> fix_pso = (op == DenseOpKind::kSharedW13SwiGLU)
            ? impl_->p_streamk_fixup_swiglu_aq : impl_->p_streamk_fixup_bf16;
        if (fix_pso == nil) return 0u;
        [enc setComputePipelineState:fix_pso];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x * grid_y, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return 1u;
    }

    const bool use_8sg_red = (M >= 64u);
    if (op == DenseOpKind::kWqBRope) {
        if (use_8sg_red && impl_->p_red_wqb_rope_8sg) {
            [enc setComputePipelineState:impl_->p_red_wqb_rope_8sg];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:impl_->p_red_wqb_rope];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else if (op == DenseOpKind::kWoAActQuant) {
        if (use_8sg_red && impl_->p_red_woa_aq_8sg) {
            [enc setComputePipelineState:impl_->p_red_woa_aq_8sg];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:impl_->p_red_woa_aq];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else if (op == DenseOpKind::kSharedW13SwiGLU) {
        if (use_8sg_red && impl_->p_red_swiglu_aq_8sg) {
            [enc setComputePipelineState:impl_->p_red_swiglu_aq_8sg];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (M + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:impl_->p_red_swiglu_aq];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, M, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    } else {
        const size_t total_f4 = (size_t(M) * size_t(N)) / 4u;
        if (use_8sg_red && impl_->p_red_bf16_8sg) {
            [enc setComputePipelineState:impl_->p_red_bf16_8sg];
            [enc dispatchThreadgroups:MTLSizeMake((total_f4 + 511u) / 512u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:impl_->p_red_bf16];
            [enc dispatchThreadgroups:MTLSizeMake((total_f4 + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_idx_wqb_rope_fp4_aq(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override) const
{
    if (!impl_ || M < 4u || (N % 64u) != 0u || (K % 64u) != 0u) return 0u;
    const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(DenseOpKind::kIndexerWqB, M, N, K);
    if (plan.sk > 1u) return 0u;
    const uint32_t bm = (plan.bm == 32u) ? 32u : 64u;
    const bool need_gm = (M % bm != 0u);
    id<MTLComputePipelineState> pso = (bm == 64u)
        ? (need_gm ? impl_->p_idx_wqb_aq_bm64_sk1_gm : impl_->p_idx_wqb_aq_bm64_sk1)
        : (need_gm ? impl_->p_idx_wqb_aq_bm32_sk1_gm : impl_->p_idx_wqb_aq_bm32_sk1);
    if (pso == nil) return 0u;
    const uint32_t grid_x = N / 64u;
    const uint32_t grid_y = (M + bm - 1u) / bm;
    [arg_table setAddress:gemm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, 1u)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_gemv_b4(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t N,
    uint32_t K,
    uint64_t gemv_args_gpu_addr,
    bool fast_sc_10_246) const
{
    (void)K;
    (void)fast_sc_10_246;
    if (!impl_ || N == 0u) return 0u;
    id<MTLComputePipelineState> pso = impl_->p_gemv_n32_8sg_b4;
    if (op == DenseOpKind::kWoAActQuant)          pso = impl_->p_gemv_woa_aq_b4;
    else if (op == DenseOpKind::kSharedW13SwiGLU) pso = impl_->p_gemv_swiglu_b4;
    else if (op == DenseOpKind::kWqBRope)         pso = impl_->p_gemv_wqb_rope_n32_b4;
    if (pso == nil) return 0u;

    const uint32_t grid_x = (N + 31u) / 32u;
    [arg_table setAddress:gemv_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(grid_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_superop_attn_b1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t superop_args_gpu_addr,
    bool folded,
    bool fast_sc_10_246) const
{
    if (!impl_) return 0u;
    id<MTLComputePipelineState> pso = folded
        ? (fast_sc_10_246 ? impl_->p_superop_folded_fast : impl_->p_superop_folded)
        : (fast_sc_10_246 ? impl_->p_superop_plain_fast : impl_->p_superop_plain);
    if (pso == nil) return 0u;
    [arg_table setAddress:superop_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(kP4B1SuperOpNumTgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_wob_hcpost_b1(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint32_t N,
    uint64_t wob_hcpost_args_gpu_addr,
    bool fast_sc_10_246) const
{
    if (!impl_ || N == 0u) return 0u;
    id<MTLComputePipelineState> pso = fast_sc_10_246 ? impl_->p_wob_hcpost_b1_fast : impl_->p_wob_hcpost_b1;
    if (pso == nil) return 0u;
    [arg_table setAddress:wob_hcpost_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_mhc_b1_norm_from_pre_hsq(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint64_t norm_args_gpu_addr) const
{
    if (!impl_ || !impl_->p_mhc_norm_pre_hsq) return 0u;
    [arg_table setAddress:norm_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->p_mhc_norm_pre_hsq];
    [enc dispatchThreadgroups:MTLSizeMake(20, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_nax_gemm_partial(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override) const
{
    const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    encode_nax_gemm_compute_only(enc, arg_table, op, M, N, K, gemm_args_gpu_addr, plan);
    return 1u;
}

uint32_t DenseMxfp8Dispatcher::encode_nax_gemm_reduce(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    DenseOpKind op,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint64_t gemm_args_gpu_addr,
    const DenseRegimePlan* plan_override) const
{
    const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(op, M, N, K);
    if (plan.sk <= 1u) return 0u;
    return encode_nax_gemm_reduce_only(enc, arg_table, op, M, N, K, gemm_args_gpu_addr, plan);
}

uint32_t DenseMxfp8Dispatcher::encode_precompute_chunk_rope_tables(
    id<MTL4ComputeCommandEncoder> enc,
    id<MTL4ArgumentTable> arg_table,
    uint32_t M,
    uint64_t rope_precompute_args_gpu_addr) const
{
    if (!impl_ || !impl_->p_precompute_chunk_rope || M == 0u) return 0u;
    [arg_table setAddress:rope_precompute_args_gpu_addr atIndex:0];
    [enc setArgumentTable:arg_table];
    [enc setComputePipelineState:impl_->p_precompute_chunk_rope];
    [enc dispatchThreadgroups:MTLSizeMake(1u, (M + 7u) / 8u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    return 1u;
}

// ============================================================================
// 6. CPU REFERENCE MATH HELPERS (Exact FP64 Verification for Unit/Parity Tests)
// ============================================================================
namespace {

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16);
}

static float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double e4m3fn_to_f64(uint8_t b, bool& is_nan) {
    is_nan = ((b & 0x7Fu) == 0x7Fu);
    if (is_nan) return NAN;
    const double sign = (b & 0x80u) ? -1.0 : 1.0;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 0u) return sign * double(m) * std::ldexp(1.0, -9);
    return sign * (1.0 + double(m) / 8.0) * std::ldexp(1.0, int(e) - 7);
}

static float ref_act_scale(float amax) {
    float p = amax * (1.0f / 448.0f);
    uint32_t b = 0;
    std::memcpy(&b, &p, 4);
    int e = int((b >> 23) & 0xFFu) - 127 + int((b & 0x7FFFFFu) != 0u);
    uint32_t su = uint32_t(e + 127) << 23;
    float s = 0.0f;
    std::memcpy(&s, &su, 4);
    return s;
}

static float ref_round_e4m3(float v) {
    const float a = std::fabs(v);
    uint32_t au = 0;
    std::memcpy(&au, &a, 4);
    const int step_e = std::max(int((au >> 23) & 0xFFu) - 127 - 3, -9);
    uint32_t su = uint32_t(step_e + 127) << 23;
    float step = 0.0f;
    std::memcpy(&step, &su, 4);
    const float q = std::min(std::rint(a / step) * step, 448.0f);
    return v < 0.0f ? -q : q;
}

static uint16_t ref_act_quant_bf16(float x, float s) {
    const float clamped = std::clamp(x / s, -448.0f, 448.0f);
    return f32_to_bf16_rne(ref_round_e4m3(clamped) * s);
}

static uint32_t compute_max_ulp_bf16(const uint16_t* actual, const uint16_t* ref, size_t count) {
    uint32_t m = 0u;
    for (size_t i = 0; i < count; ++i) {
        const uint32_t d = uint32_t(std::abs(int(actual[i]) - int(ref[i])));
        if (d > m) m = d;
    }
    return m;
}

static double compute_rel_l2_fp32(const float* actual, const double* ref, size_t count) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double d = double(actual[i]) - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

static double compute_rel_l2_bf16(const uint16_t* actual, const uint16_t* ref, size_t count) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double a = double(bf16_to_f32(actual[i]));
        const double r = double(bf16_to_f32(ref[i]));
        const double d = a - r;
        num += d * d;
        den += r * r;
    }
    return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

// Chunked <= 2 GiB private copy helper (macOS 27.2.1 >4 GiB blit bug invariant!)
static id<MTLBuffer> make_private_copy_chunked(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> src) {
    id<MTLBuffer> dst = [dev newBufferWithLength:src.length options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    for (size_t off = 0; off < src.length; off += kMaxBlitChunkBytes) {
        const size_t len = std::min<size_t>(kMaxBlitChunkBytes, src.length - off);
        [blit copyFromBuffer:src sourceOffset:off toBuffer:dst destinationOffset:off size:len];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return dst;
}

static double commit_mtl4_and_wait_ms(id<MTL4CommandQueue> q4, id<MTL4CommandBuffer> cb4) {
    __block double gpu_ms = 0.0;
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    MTL4CommitOptions* co = [MTL4CommitOptions new];
    [co addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        gpu_ms = (fb.GPUEndTime - fb.GPUStartTime) * 1000.0;
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> cbs[1] = {cb4};
    [q4 commit:cbs count:1 options:co];
    dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    return gpu_ms;
}

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
};

} // namespace

} // namespace omlx::v41::p4

// ============================================================================
// 7. C-ABI PRODUCTION & VERIFICATION ENTRY POINTS
// ============================================================================
using namespace omlx::v41::p4;

extern "C" {

int v41_p4_compile_and_verify_metal41(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    char* err_buf,
    size_t err_buf_len)
{
    @autoreleasepool {
        auto write_err = [&](const std::string& msg) {
            if (err_buf && err_buf_len > 0) {
                std::snprintf(err_buf, err_buf_len, "%s", msg.c_str());
            }
        };
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            write_err("MTLCreateSystemDefaultDevice returned nil");
            return 1;
        }

        // 1. Verify via MTL4Compiler (MTLLanguageVersion4_1 + MTLMathModeSafe)
        std::string combined_src, err_str;
        if (!assemble_metal41_source(abi_header_path, dispatch_header_path, metal_shader_path, combined_src, &err_str)) {
            write_err(err_str);
            return 2;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) {
            write_err(std::string("MTL4Compiler failed: ") + (err ? [[err localizedDescription] UTF8String] : "unknown"));
            return 3;
        }
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.name = @"p4_abi_smoke";
        ldesc.source = [NSString stringWithUTF8String:combined_src.c_str()];
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) {
            write_err(std::string("MTL4 newLibraryWithDescriptor failed: ") + (err ? [[err localizedDescription] UTF8String] : "unknown"));
            return 3;
        }

        // 2. Verify via production MTL4Compiler (all 48 PSOs incl. full _gm matrix!)
        DenseMxfp8Dispatcher disp;
        if (!disp.initialize(dev, abi_header_path, dispatch_header_path, metal_shader_path, &err_str)) {
            write_err(err_str);
            return 4;
        }

        // 3. Execute k_p4_abi_smoke on GPU via Metal 4.1 PSO and verify GPU sizeof() == C++20 host sizeof()!
        id<MTLComputePipelineState> pso = omlx::v41::v41_build_mtl4_pso(
            compiler, lib, "k_p4_abi_smoke", nil, 1u, 32u, NO, &err);
        if (!pso) {
            write_err("k_p4_abi_smoke MTL4 PSO failed");
            return 5;
        }
        id<MTLBuffer> out_buf = [dev newBufferWithLength:7 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        std::memset(out_buf.contents, 0, 7 * sizeof(uint32_t));
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:out_buf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint32_t* sz = static_cast<const uint32_t*>(out_buf.contents);
        const uint32_t expected[7] = {
            uint32_t(sizeof(LayerWeightPtrs)),
            uint32_t(sizeof(ModelGlobalWeightPtrs)),
            uint32_t(sizeof(BatchedV41StatePool)),
            uint32_t(sizeof(MultiSeqMeta)),
            uint32_t(sizeof(StepDescriptor)),
            uint32_t(sizeof(P4DenseGemmArgs)),
            uint32_t(sizeof(P4DenseGemvArgs)),
        };
        for (int i = 0; i < 7; ++i) {
            if (sz[i] != expected[i]) {
                write_err("GPU vs Host ABI sizeof mismatch at idx " + std::to_string(i) +
                          ": gpu=" + std::to_string(sz[i]) + " host=" + std::to_string(expected[i]));
                return 6;
            }
        }
        return 0;
    }
}

int v41_p4_run_decode_audit(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4DecodeAuditResult* out_result)
{
    if (!out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { out_result->status = 1; return 1; }
        std::string combined_src, err_str;
        if (!assemble_metal41_source(abi_header_path, dispatch_header_path, metal_shader_path, combined_src, &err_str)) {
            out_result->status = 2;
            return 2;
        }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) { out_result->status = 3; return 3; }
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.name = @"p4_decode_audit";
        ldesc.source = [NSString stringWithUTF8String:combined_src.c_str()];
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) { out_result->status = 3; return 3; }
        id<MTLComputePipelineState> pso = omlx::v41::v41_build_mtl4_pso(
            compiler, lib, "k_p4_audit_all_fp8_pairs", nil, 256u, 256u, NO, &err);
        if (!pso) { out_result->status = 4; return 4; }

        id<MTLBuffer> out_buf = [dev newBufferWithLength:65536 * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:out_buf offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        const uint16_t* gpu = static_cast<const uint16_t*>(out_buf.contents);
        for (int sc = 0; sc <= 255; ++sc) {
            for (int b = 0; b < 256; ++b) {
                bool is_nan = false;
                const double ev = e4m3fn_to_f64(uint8_t(b), is_nan);
                const uint16_t got_bf16 = gpu[(sc << 8) | b];
                if (is_nan || sc == 255) {
                    // Verify true OCP MX NaN decoding (0x7F/0xFF or sc==255 -> BF16 NaN)
                    if ((got_bf16 & 0x7FFFu) <= 0x7F80u) {
                        out_result->mismatches_all_0_254++;
                    }
                    continue;
                }
                out_result->finite_pairs_tested++;
                const double exact = (ev == 0.0) ? ev : std::ldexp(ev, sc - 127);
                const uint16_t ref_bf16 = f32_to_bf16_rne(float(exact));

                const bool is_bf16_subnormal_ref = ((ref_bf16 & 0x7F80u) == 0u) && ((ref_bf16 & 0x007Fu) != 0u);
                if (is_bf16_subnormal_ref) out_result->subnormal_ref_count_0_9++;

                if (got_bf16 != ref_bf16) {
                    // Record EVERY mismatch transparently with ZERO subnormal filtering!
                    out_result->mismatches_all_0_254++;
                    if (is_bf16_subnormal_ref) out_result->subnormal_mismatch_count_0_9++;
                    const bool got_nan = ((got_bf16 & 0x7FFFu) > 0x7F80u);
                    if (ev == 0.0 && sc >= 247 && got_nan) out_result->zero_inf_nan_errors_ge247++;
                    if (sc >= 248 && ((got_bf16 ^ ref_bf16) & 0x8000u)) out_result->sign_wrap_errors_ge248++;
                    if (sc == 0 && (ref_bf16 & 0x7F80u) != 0u && (got_bf16 & 0x7FFFu) == 0u) out_result->ftz_errors_sc0++;
                    if (sc >= 10 && sc <= 246) out_result->mismatches_tgbf16_10_246++;
                }
            }
        }
        out_result->status = (out_result->mismatches_all_0_254 == 0u &&
                              out_result->mismatches_tgbf16_10_246 == 0u &&
                              out_result->sign_wrap_errors_ge248 == 0u &&
                              out_result->zero_inf_nan_errors_ge247 == 0u &&
                              out_result->ftz_errors_sc0 == 0u) ? 0 : 10;
        return out_result->status;
    }
}

int v41_p4_run_correctness_and_canary_suite(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4CorrectnessReport* out_report)
{
    if (!out_report) return -1;
    std::memset(out_report, 0, sizeof(*out_report));

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { out_report->status = 1; return 1; }

        DenseMxfp8Dispatcher disp;
        std::string err_str;
        if (!disp.initialize(dev, abi_header_path, dispatch_header_path, metal_shader_path, &err_str)) {
            std::fprintf(stderr, "P4 dispatcher init failed: %s\n", err_str.c_str());
            out_report->status = 2;
            return 2;
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];

        // Allocate shared workspace buffers for correctness + canary verification
        const size_t CANARY_BYTES = 262144u; // 256 KiB pre + 256 KiB post = 512 KiB canaries!
        const uint32_t CANARY_VAL = 0xDEADBEEFu;

        id<MTLBuffer> bA    = [dev newBufferWithLength:2048ULL * 32768 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW1   = [dev newBufferWithLength:32768ULL * 4096     options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS1   = [dev newBufferWithLength:1024ULL * 128       options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2   = [dev newBufferWithLength:2304ULL * 5120      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS2   = [dev newBufferWithLength:72ULL * 160         options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut  = [dev newBufferWithLength:CANARY_BYTES * 2 + 2048ULL * 32768 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut2 = [dev newBufferWithLength:CANARY_BYTES * 2 + 2048ULL * 512 * 2   options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPart = [dev newBufferWithLength:CANARY_BYTES * 2 + 4ULL * 1024 * 8192 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCos0 = [dev newBufferWithLength:4096ULL * 32 * 4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSin0 = [dev newBufferWithLength:4096ULL * 32 * 4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCos2 = [dev newBufferWithLength:4096ULL * 32 * 4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSin2 = [dev newBufferWithLength:4096ULL * 32 * 4    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMs   = [dev newBufferWithLength:sizeof(MultiSeqMeta) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bArgs = [dev newBufferWithLength:64 * 256            options:MTLResourceStorageModeShared];

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 16;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        for (id<MTLBuffer> b in @[bA, bW1, bS1, bW2, bS2, bOut, bOut2, bPart, bCos0, bSin0, bCos2, bSin2, bMs, bArgs]) {
            [rset addAllocation:b];
        }
        [rset commit];
        [q4 addResidencySet:rset];

        // Build exact layer-specific RoPE tables: L0 (10K) & L2 (40K YaRN)
        build_layer_rope_tables(0u, 4096u, static_cast<float*>(bCos0.contents), static_cast<float*>(bSin0.contents));
        build_layer_rope_tables(2u, 4096u, static_cast<float*>(bCos2.contents), static_cast<float*>(bSin2.contents));

        XorShift32 rng(0x5A3C91E7u);
        auto fill_bf16 = [&](uint16_t* p, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const float v = float(int(rng.next() & 255u) - 128) / 256.0f;
                p[i] = f32_to_bf16_rne(v);
            }
        };
        auto fill_fp8 = [&](uint8_t* p, size_t n) {
            // Valid finite E4M3FN bytes (avoid 0x7F/0xFF NaN; exercise positive & negative normals/subnormals)
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = uint8_t(rng.next() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
                // Keep moderate exponents to avoid bf16 saturation in dot sums
                b = uint8_t((b & 0x80u) | ((b & 0x3Fu)));
                p[i] = b;
            }
        };
        auto fill_scales_2d = [&](uint8_t* p, size_t n) {
            for (size_t i = 0; i < n; ++i) p[i] = uint8_t(116u + (rng.next() & 7u)); // [116..123] in [10..246]
        };

        auto arm_canaries = [&](id<MTLBuffer> buf, size_t payload_bytes) {
            uint32_t* pre = static_cast<uint32_t*>(buf.contents);
            for (size_t i = 0; i < CANARY_BYTES / 4u; ++i) pre[i] = CANARY_VAL;
            uint32_t* post = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(buf.contents) + CANARY_BYTES + payload_bytes);
            for (size_t i = 0; i < CANARY_BYTES / 4u; ++i) post[i] = CANARY_VAL;
        };
        auto check_canaries = [&](id<MTLBuffer> buf, size_t payload_bytes) -> uint32_t {
            uint32_t bad = 0u;
            const uint32_t* pre = static_cast<const uint32_t*>(buf.contents);
            for (size_t i = 0; i < CANARY_BYTES / 4u; ++i) if (pre[i] != CANARY_VAL) bad++;
            const uint32_t* post = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(buf.contents) + CANARY_BYTES + payload_bytes);
            for (size_t i = 0; i < CANARY_BYTES / 4u; ++i) if (post[i] != CANARY_VAL) bad++;
            return bad;
        };

        auto decode_w_elem = [&](const uint8_t* W, const uint8_t* S2d, uint32_t row, uint32_t col, uint32_t K) -> double {
            bool is_nan = false;
            const double ev = e4m3fn_to_f64(W[size_t(row) * K + col], is_nan);
            const uint8_t sc = S2d[size_t(row >> 5) * (K >> 5) + (col >> 5)];
            return (ev == 0.0) ? 0.0 : std::ldexp(ev, int(sc) - 127);
        };

        auto run_gpu = [&](auto&& encode_fn) {
            [alloc4 reset];
            [cb4 beginCommandBufferWithAllocator:alloc4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            commit_mtl4_and_wait_ms(q4, cb4);
        };

        // -----------------------------------------------------------------
        // TEST 1: Runtime-M-guarded wo_a (8x[1024,4096] + act_quant) at M = 1, 37, 255, 2048!
        // -----------------------------------------------------------------
        {
            const uint32_t N = 8192u, K = 4096u;
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(N) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(N / 32u) * (K / 32u));

            for (uint32_t M : {1u, 37u, 255u, 2048u}) {
                fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * 32768u);
                const size_t payload = size_t(M) * N * 2u;
                arm_canaries(bOut, payload);

                auto* g_args = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                auto* v_args = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(g_args, 0, sizeof(*g_args));
                std::memset(v_args, 0, sizeof(*v_args));

                const DenseRegimePlan plan = select_dense_regime(DenseOpKind::kWoAActQuant, M, N, K);
                g_args->a_ptr = bA.gpuAddress;
                g_args->b_ptr = bW1.gpuAddress;
                g_args->bs2d_ptr = bS1.gpuAddress;
                g_args->c_ptr = bOut.gpuAddress + CANARY_BYTES;
                g_args->part_ptr = bPart.gpuAddress + CANARY_BYTES;
                g_args->M = M; g_args->N = N; g_args->N1 = N; g_args->K = K;
                g_args->SK = plan.sk; g_args->K_chunk = K / plan.sk;
                g_args->swizzle_g = plan.swizzle_g;

                v_args->x_ptr = bA.gpuAddress;
                v_args->w_ptr = bW1.gpuAddress;
                v_args->s2d_ptr = bS1.gpuAddress;
                v_args->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                v_args->B = M; v_args->N = N; v_args->N1 = N; v_args->K = K;
                v_args->K_u4 = K / 16u; v_args->K32 = K / 32u;

                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_dense_op(enc, at, DenseOpKind::kWoAActQuant, M, N, K,
                                         bArgs.gpuAddress + 256, bArgs.gpuAddress);
                });

                const uint32_t oob = check_canaries(bOut, payload);
                out_report->oob_canary_violations += oob;
                if (M == 1u)    out_report->woa_m1_oob = oob;
                if (M == 37u)   out_report->woa_m37_oob = oob;
                if (M == 255u)  out_report->woa_m255_oob = oob;
                if (M == 2048u) out_report->woa_m2048_oob = oob;

                // Spot-check exact FP64 reference parity on first & last rows (across 256 cols = 8 groups of 32)
                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W_cpu = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S_cpu = static_cast<const uint8_t*>(bS1.contents);
                const uint16_t* Y_gpu = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);

                std::vector<uint32_t> check_rows = {0u, M - 1u};
                if (M > 10u) check_rows.push_back(M / 2u);
                std::vector<uint16_t> ref_vals, got_vals;
                for (uint32_t m : check_rows) {
                    for (uint32_t grp = 0u; grp < 8u; ++grp) {
                        const uint32_t n0 = grp * 1024u; // test first 32 cols of EVERY one of the 8 groups!
                        float v32[32];
                        float amax = 1e-4f;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < K; ++k) {
                                const double xv = double(bf16_to_f32(A_cpu[size_t(m) * 32768u + grp * 4096u + k]));
                                acc += xv * decode_w_elem(W_cpu, S_cpu, n0 + j, k, K);
                            }
                            v32[j] = bf16_to_f32(f32_to_bf16_rne(float(acc)));
                            amax = std::max(amax, std::fabs(v32[j]));
                        }
                        const float sc = ref_act_scale(amax);
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            ref_vals.push_back(ref_act_quant_bf16(v32[j], sc));
                            got_vals.push_back(Y_gpu[size_t(m) * N + n0 + j]);
                        }
                    }
                }
                const double rel = compute_rel_l2_bf16(got_vals.data(), ref_vals.data(), ref_vals.size());
                out_report->max_rel_l2_woa_aq = std::max(out_report->max_rel_l2_woa_aq, rel);
                out_report->max_bf16_ulp_all_ops = std::max(out_report->max_bf16_ulp_all_ops,
                    compute_max_ulp_bf16(got_vals.data(), ref_vals.data(), ref_vals.size()));
            }
        }

        // -----------------------------------------------------------------
        // TEST 1B: Exact FP32-Accumulator matmul2d(bf16 x bf16 -> float) RelL2 vs FP64 (<= 1e-6!)
        // -----------------------------------------------------------------
        {
            const uint32_t M = 64u, N = 256u, K = 1024u;
            fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * K);
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(N) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(N / 32u) * (K / 32u));
            auto* ga = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
            std::memset(ga, 0, sizeof(*ga));
            ga->a_ptr = bA.gpuAddress; ga->b_ptr = bW1.gpuAddress; ga->bs2d_ptr = bS1.gpuAddress;
            ga->c_ptr = bOut.gpuAddress + CANARY_BYTES; ga->part_ptr = bPart.gpuAddress + CANARY_BYTES;
            ga->M = M; ga->N = N; ga->N1 = N; ga->K = K;
            ga->SK = 2u; ga->K_chunk = K / 2u; ga->swizzle_g = kP4SwizzleG8;

            DenseRegimePlan sk2_plan{};
            sk2_plan.regime = DenseRegime::kComputeNaxB4to256;
            sk2_plan.bm = 64u; sk2_plan.sk = 2u; sk2_plan.rows_per_tg = 64u;
            sk2_plan.tg_threads = 128u; sk2_plan.swizzle_g = kP4SwizzleG8;
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_nax_gemm(enc, at, DenseOpKind::kGenericDense, M, N, K, bArgs.gpuAddress, &sk2_plan);
            });
            const float* P0 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(bPart.contents) + CANARY_BYTES);
            const float* P1 = P0 + size_t(M) * N;
            const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
            const uint8_t*  W_cpu = static_cast<const uint8_t*>(bW1.contents);
            const uint8_t*  S_cpu = static_cast<const uint8_t*>(bS1.contents);
            std::vector<float> got_f32(size_t(M) * N);
            std::vector<double> ref_f64(size_t(M) * N);
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < N; ++n) {
                    const size_t idx = size_t(m) * N + n;
                    got_f32[idx] = P0[idx] + P1[idx];
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        acc += double(bf16_to_f32(A_cpu[size_t(m) * K + k])) * decode_w_elem(W_cpu, S_cpu, n, k, K);
                    }
                    ref_f64[idx] = acc;
                }
            }
            out_report->fp32_accum_rel_l2 = compute_rel_l2_fp32(got_f32.data(), ref_f64.data(), ref_f64.size());
        }

        // -----------------------------------------------------------------
        // TEST 2: wq_b+RoPE (Sole Q-RoPE Owner!) across L0 (10K), L2 (40K YaRN),
        //         MultiSeqMeta heterogeneous sequences, AND B=1/2/3 GEMV!
        // -----------------------------------------------------------------
        {
            const uint32_t N = 1024u, K = 1280u; // 2 heads x 512 dims (both dims 0..447 & 448..511 RoPE!)
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(N) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(N / 32u) * (K / 32u));

            auto verify_wqb = [&](uint32_t M, uint32_t layer_idx, uint32_t rope_mode, id<MTLBuffer> cosB, id<MTLBuffer> sinB) -> double {
                fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * K);
                const size_t payload = size_t(M) * N * 2u;
                arm_canaries(bOut, payload);

                auto* g_args = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                auto* v_args = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(g_args, 0, sizeof(*g_args));
                std::memset(v_args, 0, sizeof(*v_args));

                g_args->a_ptr = bA.gpuAddress;
                g_args->b_ptr = bW1.gpuAddress;
                g_args->bs2d_ptr = bS1.gpuAddress;
                g_args->c_ptr = bOut.gpuAddress + CANARY_BYTES;
                g_args->part_ptr = bPart.gpuAddress + CANARY_BYTES;
                g_args->cos_ptr = cosB.gpuAddress;
                g_args->sin_ptr = sinB.gpuAddress;
                g_args->pos_meta_ptr = (rope_mode == kP4RopePosMultiSeq) ? bMs.gpuAddress : 0ull;
                g_args->M = M; g_args->N = N; g_args->N1 = N; g_args->K = K;
                const DenseRegimePlan plan = select_dense_regime(DenseOpKind::kWqBRope, M, N, K);
                g_args->SK = (plan.sk >= 1u) ? plan.sk : 1u;
                g_args->K_chunk = K / g_args->SK;
                g_args->layer_idx = layer_idx;
                g_args->rope_pos_mode = rope_mode;
                g_args->swizzle_g = plan.swizzle_g;

                v_args->x_ptr = bA.gpuAddress;
                v_args->w_ptr = bW1.gpuAddress;
                v_args->s2d_ptr = bS1.gpuAddress;
                v_args->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                v_args->cos_ptr = cosB.gpuAddress;
                v_args->sin_ptr = sinB.gpuAddress;
                v_args->B = M; v_args->N = N; v_args->N1 = N; v_args->K = K;
                v_args->K_u4 = K / 16u; v_args->K32 = K / 32u;
                v_args->layer_idx = layer_idx;
                v_args->rope_pos_mode = rope_mode;

                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_dense_op(enc, at, DenseOpKind::kWqBRope, M, N, K,
                                         bArgs.gpuAddress + 256, bArgs.gpuAddress);
                });
                out_report->oob_canary_violations += check_canaries(bOut, payload);

                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W_cpu = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S_cpu = static_cast<const uint8_t*>(bS1.contents);
                const float*    C_cpu = static_cast<const float*>(cosB.contents);
                const float*    Sn_cpu = static_cast<const float*>(sinB.contents);
                const auto*     ms = static_cast<const MultiSeqMeta*>(bMs.contents);
                const uint16_t* Q_gpu = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);

                std::vector<uint16_t> ref_vals(size_t(M) * N);
                for (uint32_t m = 0u; m < M; ++m) {
                    const uint32_t pos = (rope_mode == kP4RopePosMultiSeq)
                        ? uint32_t(ms->seq_start_pos[ms->seq_id[m]]) + uint32_t(ms->tok_in_seq[m])
                        : m;
                    for (uint32_t n = 0u; n < N; ++n) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            acc += double(bf16_to_f32(A_cpu[size_t(m) * K + k])) * decode_w_elem(W_cpu, S_cpu, n, k, K);
                        }
                        ref_vals[size_t(m) * N + n] = f32_to_bf16_rne(float(acc));
                    }
                    // Apply mandatory pre-RoPE bf16 -> FP32 RoPE -> bf16 on dims [448..511] of each head!
                    for (uint32_t h = 0u; h < N / 512u; ++h) {
                        for (uint32_t p = 0u; p < 32u; ++p) {
                            #pragma clang fp contract(off)
                            const size_t i0 = size_t(m) * N + h * 512u + 448u + 2u * p;
                            const float a = bf16_to_f32(ref_vals[i0]);
                            const float b = bf16_to_f32(ref_vals[i0 + 1u]);
                            const float c = C_cpu[size_t(pos) * 32u + p];
                            const float s = Sn_cpu[size_t(pos) * 32u + p];
                            const float ra = (a * c) - (b * s);
                            const float rb = (a * s) + (b * c);
                            ref_vals[i0]      = f32_to_bf16_rne(ra);
                            ref_vals[i0 + 1u] = f32_to_bf16_rne(rb);
                        }
                    }
                }
                out_report->max_bf16_ulp_all_ops = std::max(out_report->max_bf16_ulp_all_ops,
                    compute_max_ulp_bf16(Q_gpu, ref_vals.data(), ref_vals.size()));
                return compute_rel_l2_bf16(Q_gpu, ref_vals.data(), ref_vals.size());
            };

            // Layer 0 (10K RoPE) at B=1, B=3, M=37
            out_report->max_rel_l2_wqb_rope_l0_10k = std::max({
                verify_wqb(1u, 0u, kP4RopePosLinear, bCos0, bSin0),
                verify_wqb(3u, 0u, kP4RopePosLinear, bCos0, bSin0),
                verify_wqb(37u, 0u, kP4RopePosLinear, bCos0, bSin0)
            });
            // Layer 2 (40K YaRN RoPE) at B=1, M=64
            out_report->max_rel_l2_wqb_rope_l2_40k = std::max(
                verify_wqb(1u, 2u, kP4RopePosLinear, bCos2, bSin2),
                verify_wqb(64u, 2u, kP4RopePosLinear, bCos2, bSin2));

            // MultiSeqMeta heterogeneous 3 sequences: len 11 (start=5), len 17 (start=1024), len 9 (start=2000) -> M=37!
            auto* ms = static_cast<MultiSeqMeta*>(bMs.contents);
            std::memset(ms, 0, sizeof(*ms));
            ms->num_seqs = 3u;
            ms->total_tokens = 37u;
            const uint32_t lens[3] = {11u, 17u, 9u};
            const int32_t starts[3] = {5, 1024, 2000};
            uint32_t flat = 0u;
            for (uint32_t s = 0u; s < 3u; ++s) {
                ms->seq_offset[s] = flat;
                ms->seq_len[s] = lens[s];
                ms->seq_start_pos[s] = starts[s];
                for (uint32_t t = 0u; t < lens[s]; ++t) {
                    ms->seq_id[flat] = uint16_t(s);
                    ms->tok_in_seq[flat] = uint16_t(t);
                    flat++;
                }
            }
            out_report->max_rel_l2_wqb_multiseq = verify_wqb(37u, 2u, kP4RopePosMultiSeq, bCos2, bSin2);
        }

        // -----------------------------------------------------------------
        // TEST 3: Fused dual-matrix wq_a+wkv [1792, 5120] (split c_ptr/c2_ptr + Split-K SK=4!)
        // -----------------------------------------------------------------
        {
            const uint32_t N1 = 1280u, N2 = 512u, N = 1792u, K = 5120u;
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(N1) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(N1 / 32u) * (K / 32u));
            fill_fp8(static_cast<uint8_t*>(bW2.contents), size_t(N2) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS2.contents), size_t(N2 / 32u) * (K / 32u));

            for (uint32_t M : {1u, 2u, 3u, 64u, 256u}) {
                fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * K);
                arm_canaries(bOut, size_t(M) * N1 * 2u);
                arm_canaries(bOut2, size_t(M) * N2 * 2u);

                auto* g_args = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                auto* v_args = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(g_args, 0, sizeof(*g_args));
                std::memset(v_args, 0, sizeof(*v_args));

                const DenseRegimePlan plan = select_dense_regime(DenseOpKind::kWqAWkv, M, N, K);
                g_args->a_ptr = bA.gpuAddress;
                g_args->b_ptr = bW1.gpuAddress; g_args->bs2d_ptr = bS1.gpuAddress;
                g_args->b2_ptr = bW2.gpuAddress; g_args->bs2d_2_ptr = bS2.gpuAddress;
                g_args->c_ptr = bOut.gpuAddress + CANARY_BYTES;
                g_args->c2_ptr = bOut2.gpuAddress + CANARY_BYTES;
                g_args->part_ptr = bPart.gpuAddress + CANARY_BYTES;
                g_args->M = M; g_args->N = N; g_args->N1 = N1; g_args->K = K;
                g_args->SK = (plan.sk >= 1u) ? plan.sk : 1u;
                g_args->K_chunk = K / g_args->SK;
                g_args->swizzle_g = plan.swizzle_g;

                v_args->x_ptr = bA.gpuAddress;
                v_args->w_ptr = bW1.gpuAddress; v_args->s2d_ptr = bS1.gpuAddress;
                v_args->w2_ptr = bW2.gpuAddress; v_args->s2d_2_ptr = bS2.gpuAddress;
                v_args->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                v_args->y2_ptr = bOut2.gpuAddress + CANARY_BYTES;
                v_args->B = M; v_args->N = N; v_args->N1 = N1; v_args->K = K;
                v_args->K_u4 = K / 16u; v_args->K32 = K / 32u;

                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_dense_op(enc, at, DenseOpKind::kWqAWkv, M, N, K,
                                         bArgs.gpuAddress + 256, bArgs.gpuAddress);
                });
                out_report->oob_canary_violations += check_canaries(bOut, size_t(M) * N1 * 2u);
                out_report->oob_canary_violations += check_canaries(bOut2, size_t(M) * N2 * 2u);

                // Verify first & last rows against FP64 reference
                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W1_c  = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S1_c  = static_cast<const uint8_t*>(bS1.contents);
                const uint8_t*  W2_c  = static_cast<const uint8_t*>(bW2.contents);
                const uint8_t*  S2_c  = static_cast<const uint8_t*>(bS2.contents);
                const uint16_t* Y1_g  = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);
                const uint16_t* Y2_g  = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut2.contents) + CANARY_BYTES);

                std::vector<uint16_t> ref_v, got_v;
                for (uint32_t m : (M == 1u ? std::vector<uint32_t>{0u} : std::vector<uint32_t>{0u, M - 1u})) {
                    for (uint32_t n = 0u; n < N1; n += 17u) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * K + k])) * decode_w_elem(W1_c, S1_c, n, k, K);
                        ref_v.push_back(f32_to_bf16_rne(float(acc)));
                        got_v.push_back(Y1_g[size_t(m) * N1 + n]);
                    }
                    for (uint32_t n = 0u; n < N2; n += 13u) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * K + k])) * decode_w_elem(W2_c, S2_c, n, k, K);
                        ref_v.push_back(f32_to_bf16_rne(float(acc)));
                        got_v.push_back(Y2_g[size_t(m) * N2 + n]);
                    }
                }
                const double rel = compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size());
                out_report->max_rel_l2_wqa_wkv = std::max(out_report->max_rel_l2_wqa_wkv, rel);
                if (M == 1u) out_report->max_rel_l2_b1_gemv = std::max(out_report->max_rel_l2_b1_gemv, rel);
                if (M == 2u || M == 3u) out_report->max_rel_l2_b2_b3_gemv = std::max(out_report->max_rel_l2_b2_b3_gemv, rel);
            }
        }

        // -----------------------------------------------------------------
        // TEST 4: wo_b hybrid N32_8SG (B=1..3) + BM64 SK=2 (B=256)
        // -----------------------------------------------------------------
        {
            const uint32_t N = 512u, K = 1024u;
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(N) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(N / 32u) * (K / 32u));
            for (uint32_t M : {1u, 2u, 3u, 128u, 256u}) {
                fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * K);
                arm_canaries(bOut, size_t(M) * N * 2u);
                auto* g_args = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                auto* v_args = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(g_args, 0, sizeof(*g_args));
                std::memset(v_args, 0, sizeof(*v_args));
                const DenseRegimePlan plan = select_dense_regime(DenseOpKind::kWoB, M, N, K);
                g_args->a_ptr = bA.gpuAddress; g_args->b_ptr = bW1.gpuAddress; g_args->bs2d_ptr = bS1.gpuAddress;
                g_args->c_ptr = bOut.gpuAddress + CANARY_BYTES; g_args->part_ptr = bPart.gpuAddress + CANARY_BYTES;
                g_args->M = M; g_args->N = N; g_args->N1 = N; g_args->K = K;
                g_args->SK = (plan.sk >= 1u) ? plan.sk : 1u; g_args->K_chunk = K / g_args->SK; g_args->swizzle_g = plan.swizzle_g;

                v_args->x_ptr = bA.gpuAddress; v_args->w_ptr = bW1.gpuAddress; v_args->s2d_ptr = bS1.gpuAddress;
                v_args->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                v_args->B = M; v_args->N = N; v_args->N1 = N; v_args->K = K; v_args->K_u4 = K / 16u; v_args->K32 = K / 32u;

                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_dense_op(enc, at, DenseOpKind::kWoB, M, N, K, bArgs.gpuAddress + 256, bArgs.gpuAddress);
                });
                out_report->oob_canary_violations += check_canaries(bOut, size_t(M) * N * 2u);

                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W_cpu = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S_cpu = static_cast<const uint8_t*>(bS1.contents);
                const uint16_t* Y_gpu = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);
                std::vector<uint16_t> ref_v, got_v;
                for (uint32_t m : (M == 1u ? std::vector<uint32_t>{0u} : std::vector<uint32_t>{0u, M - 1u})) {
                    for (uint32_t n = 0u; n < N; n += 7u) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * K + k])) * decode_w_elem(W_cpu, S_cpu, n, k, K);
                        ref_v.push_back(f32_to_bf16_rne(float(acc)));
                        got_v.push_back(Y_gpu[size_t(m) * N + n]);
                    }
                }
                const double rel = compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size());
                out_report->max_rel_l2_generic = std::max(out_report->max_rel_l2_generic, rel);
                if (M == 1u) out_report->max_rel_l2_b1_gemv = std::max(out_report->max_rel_l2_b1_gemv, rel);
                if (M == 2u || M == 3u) out_report->max_rel_l2_b2_b3_gemv = std::max(out_report->max_rel_l2_b2_b3_gemv, rel);
            }
            // Explicit k_p4_gemv_n32_8sg_b4 parity check (DenseOpKind::kSharedW2 at M = 2, 4)
            for (uint32_t M : {2u, 4u}) {
                fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * K);
                arm_canaries(bOut, size_t(M) * N * 2u);
                auto* v_args = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(v_args, 0, sizeof(*v_args));
                v_args->x_ptr = bA.gpuAddress; v_args->w_ptr = bW1.gpuAddress; v_args->s2d_ptr = bS1.gpuAddress;
                v_args->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                v_args->B = M; v_args->N = N; v_args->N1 = N; v_args->K = K; v_args->K_u4 = K / 16u; v_args->K32 = K / 32u;

                const DenseRegimePlan sh_plan = select_dense_regime(DenseOpKind::kSharedW2, M, N, K);
                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_nax_gemm_part_only(enc, at, DenseOpKind::kSharedW2, M, N, K, 0ull, &sh_plan, bArgs.gpuAddress + 256);
                });
                out_report->oob_canary_violations += check_canaries(bOut, size_t(M) * N * 2u);

                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W_cpu = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S_cpu = static_cast<const uint8_t*>(bS1.contents);
                const uint16_t* Y_gpu = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);
                std::vector<uint16_t> ref_v, got_v;
                for (uint32_t m = 0u; m < M; ++m) {
                    for (uint32_t n = 0u; n < N; n += 7u) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * K + k])) * decode_w_elem(W_cpu, S_cpu, n, k, K);
                        ref_v.push_back(f32_to_bf16_rne(float(acc)));
                        got_v.push_back(Y_gpu[size_t(m) * N + n]);
                    }
                }
                const double rel = compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size());
                out_report->max_rel_l2_generic = std::max(out_report->max_rel_l2_generic, rel);
                out_report->max_rel_l2_b2_b3_gemv = std::max(out_report->max_rel_l2_b2_b3_gemv, rel);
            }
        }

        // -----------------------------------------------------------------
        // TEST 5: Fused shared_w13_swiglu_aq (upper-only gate<=10, up in [-10,10] + aq)
        // -----------------------------------------------------------------
        {
            const uint32_t N1 = 256u, K = 1024u;
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(N1) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(N1 / 32u) * (K / 32u));
            fill_fp8(static_cast<uint8_t*>(bW2.contents), size_t(N1) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS2.contents), size_t(N1 / 32u) * (K / 32u));

            for (uint32_t M : {1u, 3u, 37u, 128u}) {
                fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(M) * K);
                arm_canaries(bOut, size_t(M) * N1 * 2u);
                auto* g_args = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                auto* v_args = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(g_args, 0, sizeof(*g_args));
                std::memset(v_args, 0, sizeof(*v_args));
                const DenseRegimePlan plan = select_dense_regime(DenseOpKind::kSharedW13SwiGLU, M, N1, K);
                g_args->a_ptr = bA.gpuAddress;
                g_args->b_ptr = bW1.gpuAddress; g_args->bs2d_ptr = bS1.gpuAddress;
                g_args->b2_ptr = bW2.gpuAddress; g_args->bs2d_2_ptr = bS2.gpuAddress;
                g_args->c_ptr = bOut.gpuAddress + CANARY_BYTES; g_args->part_ptr = bPart.gpuAddress + CANARY_BYTES;
                g_args->M = M; g_args->N = N1; g_args->N1 = N1; g_args->K = K;
                g_args->SK = (plan.sk >= 1u) ? plan.sk : 1u; g_args->K_chunk = K / g_args->SK;
                g_args->swizzle_g = plan.swizzle_g; g_args->swiglu_limit = 10.0f;

                v_args->x_ptr = bA.gpuAddress;
                v_args->w_ptr = bW1.gpuAddress; v_args->s2d_ptr = bS1.gpuAddress;
                v_args->w2_ptr = bW2.gpuAddress; v_args->s2d_2_ptr = bS2.gpuAddress;
                v_args->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                v_args->B = M; v_args->N = N1; v_args->N1 = N1; v_args->K = K;
                v_args->K_u4 = K / 16u; v_args->K32 = K / 32u; v_args->swiglu_limit = 10.0f;

                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_dense_op(enc, at, DenseOpKind::kSharedW13SwiGLU, M, N1, K,
                                         bArgs.gpuAddress + 256, bArgs.gpuAddress);
                });
                out_report->oob_canary_violations += check_canaries(bOut, size_t(M) * N1 * 2u);

                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W1_c  = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S1_c  = static_cast<const uint8_t*>(bS1.contents);
                const uint8_t*  W3_c  = static_cast<const uint8_t*>(bW2.contents);
                const uint8_t*  S3_c  = static_cast<const uint8_t*>(bS2.contents);
                const uint16_t* H_gpu = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);

                std::vector<uint16_t> ref_v, got_v;
                for (uint32_t m : (M == 1u ? std::vector<uint32_t>{0u} : std::vector<uint32_t>{0u, M - 1u})) {
                    for (uint32_t g32 = 0u; g32 < N1 / 32u; ++g32) {
                        float h32[32];
                        float amax = 1e-4f;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const uint32_t n = g32 * 32u + j;
                            double ag = 0.0, au = 0.0;
                            for (uint32_t k = 0u; k < K; ++k) {
                                const double xv = double(bf16_to_f32(A_cpu[size_t(m) * K + k]));
                                ag += xv * decode_w_elem(W1_c, S1_c, n, k, K);
                                au += xv * decode_w_elem(W3_c, S3_c, n, k, K);
                            }
                            const float gv = std::min(bf16_to_f32(f32_to_bf16_rne(float(ag))), 10.0f);
                            const float uv = std::clamp(bf16_to_f32(f32_to_bf16_rne(float(au))), -10.0f, 10.0f);
                            const float hv = bf16_to_f32(f32_to_bf16_rne((gv / (1.0f + std::exp(-gv))) * uv));
                            h32[j] = hv;
                            amax = std::max(amax, std::fabs(hv));
                        }
                        const float sc = ref_act_scale(amax);
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            ref_v.push_back(ref_act_quant_bf16(h32[j], sc));
                            got_v.push_back(H_gpu[size_t(m) * N1 + g32 * 32u + j]);
                        }
                    }
                }
                const double rel = compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size());
                out_report->max_rel_l2_shared_swiglu = std::max(out_report->max_rel_l2_shared_swiglu, rel);
            }
        }

        // -----------------------------------------------------------------
        // TEST 6 (DEV-08 & DEV-17): Exhaustive Live GPU OOB Canary Matrix across
        //   M in {1, 37, 193, 200, 255, 513, 1000} for EVERY DenseOpKind!
        //   Arms 512 KiB pre/post canaries on bOut, bOut2, AND Split-K bPart,
        //   AND verifies exact FP64 numerical parity on ALL 8 _gm override cases
        //   (all 7 newly added _gm PSOs + dual-weight kWqAWkv bm64_skn_gm)!
        // -----------------------------------------------------------------
        {
            fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(1000u) * 32768u);
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(8192u) * 5120u);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(8192u / 32u) * (5120u / 32u));
            fill_fp8(static_cast<uint8_t*>(bW2.contents), size_t(512u) * 5120u);
            fill_scales_2d(static_cast<uint8_t*>(bS2.contents), size_t(512u / 32u) * (5120u / 32u));

            struct OpCanaryCase {
                DenseOpKind op;
                uint32_t N;
                uint32_t N1;
                uint32_t K;
                bool dual_weight;
                bool split_out;
            };
            const OpCanaryCase cases[10] = {
                {DenseOpKind::kWqAWkv,          1792u, 1280u, 5120u, true,  true},
                {DenseOpKind::kWqBRope,         1024u, 1024u, 1280u, false, false},
                {DenseOpKind::kWoAActQuant,     8192u, 8192u, 4096u, false, false},
                {DenseOpKind::kWoB,              512u,  512u, 1024u, false, false},
                {DenseOpKind::kSharedW13,        512u,  256u, 1024u, true,  false},
                {DenseOpKind::kSharedW13SwiGLU,  256u,  256u, 1024u, true,  false},
                {DenseOpKind::kSharedW2,         512u,  512u, 1024u, false, false},
                {DenseOpKind::kEngramWkv,        512u,  512u, 1024u, false, false},
                {DenseOpKind::kIndexerWqB,       512u,  512u, 1280u, false, false},
                {DenseOpKind::kGenericDense,     512u,  512u, 1024u, false, false},
            };
            const uint32_t test_ms[7] = {1u, 37u, 193u, 200u, 255u, 513u, 1000u};

            auto run_canary_case = [&](const OpCanaryCase& cc, uint32_t M, const DenseRegimePlan* plan_override, bool check_parity) {
                const DenseRegimePlan plan = plan_override ? *plan_override : select_dense_regime(cc.op, M, cc.N, cc.K);
                const size_t out1_bytes = size_t(M) * size_t(cc.split_out ? cc.N1 : cc.N) * 2u;
                const size_t out2_bytes = cc.split_out ? (size_t(M) * size_t(cc.N - cc.N1) * 2u) : 0u;
                const uint32_t p_cols = (cc.op == DenseOpKind::kSharedW13SwiGLU) ? (cc.N1 * 2u) : cc.N;
                const size_t part_bytes = (plan.sk > 1u) ? (size_t(plan.sk) * size_t(M) * size_t(p_cols) * 4u) : 0u;

                arm_canaries(bOut, out1_bytes);
                if (cc.split_out) arm_canaries(bOut2, out2_bytes);
                if (part_bytes > 0u) arm_canaries(bPart, part_bytes);

                auto* ga = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                auto* va = reinterpret_cast<P4DenseGemvArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
                std::memset(ga, 0, sizeof(*ga));
                std::memset(va, 0, sizeof(*va));

                ga->a_ptr = bA.gpuAddress;
                ga->b_ptr = bW1.gpuAddress;
                ga->bs2d_ptr = bS1.gpuAddress;
                ga->b2_ptr = cc.dual_weight ? bW2.gpuAddress : 0ull;
                ga->bs2d_2_ptr = cc.dual_weight ? bS2.gpuAddress : 0ull;
                ga->c_ptr = bOut.gpuAddress + CANARY_BYTES;
                ga->c2_ptr = cc.split_out ? (bOut2.gpuAddress + CANARY_BYTES) : 0ull;
                ga->part_ptr = bPart.gpuAddress + CANARY_BYTES;
                ga->cos_ptr = bCos2.gpuAddress;
                ga->sin_ptr = bSin2.gpuAddress;
                ga->M = M; ga->N = cc.N; ga->N1 = cc.N1; ga->K = cc.K;
                ga->SK = (plan.sk >= 1u) ? plan.sk : 1u;
                ga->K_chunk = cc.K / ga->SK;
                ga->layer_idx = 2u;
                ga->rope_pos_mode = kP4RopePosLinear;
                ga->swizzle_g = plan.swizzle_g;
                ga->swiglu_limit = 10.0f;

                va->x_ptr = bA.gpuAddress;
                va->w_ptr = bW1.gpuAddress;
                va->s2d_ptr = bS1.gpuAddress;
                va->w2_ptr = cc.dual_weight ? bW2.gpuAddress : 0ull;
                va->s2d_2_ptr = cc.dual_weight ? bS2.gpuAddress : 0ull;
                va->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                va->y2_ptr = cc.split_out ? (bOut2.gpuAddress + CANARY_BYTES) : 0ull;
                va->cos_ptr = bCos2.gpuAddress;
                va->sin_ptr = bSin2.gpuAddress;
                va->B = M; va->N = cc.N; va->N1 = cc.N1; va->K = cc.K;
                va->K_u4 = cc.K / 16u; va->K32 = cc.K / 32u;
                va->layer_idx = 2u;
                va->rope_pos_mode = kP4RopePosLinear;
                va->swiglu_limit = 10.0f;

                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_dense_op(enc, at, cc.op, M, cc.N, cc.K,
                                         bArgs.gpuAddress + 256, bArgs.gpuAddress, plan_override);
                });

                uint32_t oob = check_canaries(bOut, out1_bytes);
                if (cc.split_out) oob += check_canaries(bOut2, out2_bytes);
                if (part_bytes > 0u) oob += check_canaries(bPart, part_bytes);
                out_report->all_ops_gm_matrix_cases_tested++;
                out_report->all_ops_gm_matrix_oob += oob;
                out_report->oob_canary_violations += oob;

                if (!check_parity) return;

                const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                const uint8_t*  W1_c  = static_cast<const uint8_t*>(bW1.contents);
                const uint8_t*  S1_c  = static_cast<const uint8_t*>(bS1.contents);
                const uint8_t*  W2_c  = static_cast<const uint8_t*>(bW2.contents);
                const uint8_t*  S2_c  = static_cast<const uint8_t*>(bS2.contents);
                const float*    C_cpu = static_cast<const float*>(bCos2.contents);
                const float*    Sn_cpu = static_cast<const float*>(bSin2.contents);
                const uint16_t* Y1_g  = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);
                const uint16_t* Y2_g  = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut2.contents) + CANARY_BYTES);

                std::vector<uint32_t> check_rows = {0u, M / 2u, M - 1u};
                std::vector<uint16_t> ref_v, got_v;

                if (cc.op == DenseOpKind::kGenericDense || cc.op == DenseOpKind::kWqAWkv) {
                    for (uint32_t m : check_rows) {
                        for (uint32_t n = 0u; n < cc.N1; n += 17u) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < cc.K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * cc.K + k])) * decode_w_elem(W1_c, S1_c, n, k, cc.K);
                            ref_v.push_back(f32_to_bf16_rne(float(acc)));
                            got_v.push_back(Y1_g[size_t(m) * (cc.split_out ? cc.N1 : cc.N) + n]);
                        }
                        if (cc.split_out) {
                            const uint32_t N2 = cc.N - cc.N1;
                            for (uint32_t n = 0u; n < N2; n += 13u) {
                                double acc = 0.0;
                                for (uint32_t k = 0u; k < cc.K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * cc.K + k])) * decode_w_elem(W2_c, S2_c, n, k, cc.K);
                                ref_v.push_back(f32_to_bf16_rne(float(acc)));
                                got_v.push_back(Y2_g[size_t(m) * N2 + n]);
                            }
                        }
                    }
                } else if (cc.op == DenseOpKind::kWqBRope) {
                    for (uint32_t m : check_rows) {
                        // Check non-RoPE sample cols [0..447] AND full RoPE head-0 dims [448..511] + head-1 dims [960..1023]
                        for (uint32_t n = 0u; n < 448u; n += 31u) {
                            double acc = 0.0;
                            for (uint32_t k = 0u; k < cc.K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(m) * cc.K + k])) * decode_w_elem(W1_c, S1_c, n, k, cc.K);
                            ref_v.push_back(f32_to_bf16_rne(float(acc)));
                            got_v.push_back(Y1_g[size_t(m) * cc.N + n]);
                        }
                        for (uint32_t h = 0u; h < cc.N / 512u; ++h) {
                            for (uint32_t p = 0u; p < 32u; ++p) {
                                #pragma clang fp contract(off)
                                const uint32_t n0 = h * 512u + 448u + 2u * p;
                                double acc0 = 0.0, acc1 = 0.0;
                                for (uint32_t k = 0u; k < cc.K; ++k) {
                                    const double xv = double(bf16_to_f32(A_cpu[size_t(m) * cc.K + k]));
                                    acc0 += xv * decode_w_elem(W1_c, S1_c, n0, k, cc.K);
                                    acc1 += xv * decode_w_elem(W1_c, S1_c, n0 + 1u, k, cc.K);
                                }
                                const float a = bf16_to_f32(f32_to_bf16_rne(float(acc0)));
                                const float b = bf16_to_f32(f32_to_bf16_rne(float(acc1)));
                                const float c = C_cpu[size_t(m) * 32u + p];
                                const float s = Sn_cpu[size_t(m) * 32u + p];
                                ref_v.push_back(f32_to_bf16_rne((a * c) - (b * s)));
                                ref_v.push_back(f32_to_bf16_rne((a * s) + (b * c)));
                                got_v.push_back(Y1_g[size_t(m) * cc.N + n0]);
                                got_v.push_back(Y1_g[size_t(m) * cc.N + n0 + 1u]);
                            }
                        }
                    }
                } else if (cc.op == DenseOpKind::kWoAActQuant) {
                    for (uint32_t m : check_rows) {
                        for (uint32_t grp = 0u; grp < 8u; ++grp) {
                            const uint32_t n0 = grp * 1024u;
                            float v32[32];
                            float amax = 1e-4f;
                            for (uint32_t j = 0u; j < 32u; ++j) {
                                double acc = 0.0;
                                for (uint32_t k = 0u; k < cc.K; ++k) {
                                    acc += double(bf16_to_f32(A_cpu[size_t(m) * 32768u + grp * 4096u + k]))
                                         * decode_w_elem(W1_c, S1_c, n0 + j, k, cc.K);
                                }
                                v32[j] = bf16_to_f32(f32_to_bf16_rne(float(acc)));
                                amax = std::max(amax, std::fabs(v32[j]));
                            }
                            const float sc = ref_act_scale(amax);
                            for (uint32_t j = 0u; j < 32u; ++j) {
                                ref_v.push_back(ref_act_quant_bf16(v32[j], sc));
                                got_v.push_back(Y1_g[size_t(m) * cc.N + n0 + j]);
                            }
                        }
                    }
                } else if (cc.op == DenseOpKind::kSharedW13SwiGLU) {
                    for (uint32_t m : check_rows) {
                        for (uint32_t g32 = 0u; g32 < cc.N1 / 32u; g32 += 3u) {
                            float h32[32];
                            float amax = 1e-4f;
                            for (uint32_t j = 0u; j < 32u; ++j) {
                                const uint32_t n = g32 * 32u + j;
                                double ag = 0.0, au = 0.0;
                                for (uint32_t k = 0u; k < cc.K; ++k) {
                                    const double xv = double(bf16_to_f32(A_cpu[size_t(m) * cc.K + k]));
                                    ag += xv * decode_w_elem(W1_c, S1_c, n, k, cc.K);
                                    au += xv * decode_w_elem(W2_c, S2_c, n, k, cc.K);
                                }
                                const float gv = std::min(bf16_to_f32(f32_to_bf16_rne(float(ag))), 10.0f);
                                const float uv = std::clamp(bf16_to_f32(f32_to_bf16_rne(float(au))), -10.0f, 10.0f);
                                const float hv = bf16_to_f32(f32_to_bf16_rne((gv / (1.0f + std::exp(-gv))) * uv));
                                h32[j] = hv;
                                amax = std::max(amax, std::fabs(hv));
                            }
                            const float sc = ref_act_scale(amax);
                            for (uint32_t j = 0u; j < 32u; ++j) {
                                ref_v.push_back(ref_act_quant_bf16(h32[j], sc));
                                got_v.push_back(Y1_g[size_t(m) * cc.N1 + g32 * 32u + j]);
                            }
                        }
                    }
                }
                const double rel = compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size());
                const uint32_t ulp = compute_max_ulp_bf16(got_v.data(), ref_v.data(), ref_v.size());
                out_report->max_rel_l2_gm_overrides = std::max(out_report->max_rel_l2_gm_overrides, rel);
                out_report->max_bf16_ulp_gm_overrides = std::max(out_report->max_bf16_ulp_gm_overrides, ulp);
            };

            // 10 ops x 7 M values = 70 default-policy live GPU canary runs!
            for (const auto& cc : cases) {
                for (uint32_t M : test_ms) {
                    run_canary_case(cc, M, nullptr, false);
                }
            }

            // Explicitly exercise & verify FP64 numerical parity on ALL 9 _gm override cases:
            //   1) p_dense_bm64_skn_gm  (kGenericDense, M=193, BM=64, SK=2)
            //   2) p_dense_bm64_skn_gm  (dual-weight split-output kWqAWkv, M=193, BM=64, SK=2)
            //   3) p_swiglu_bm64_sk1_gm (kSharedW13SwiGLU, M=513, BM=64, SK=1)
            //   4) p_swiglu_bm64_skn_gm (kSharedW13SwiGLU, M=193, BM=64, SK=2)
            //   5) p_swiglu_bm32_sk1_gm (kSharedW13SwiGLU, M=37, BM=32, SK=1)
            //   6) p_wqb_bm64_skn_gm    (kWqBRope, M=193, BM=64, SK=2)
            //   7) p_wqb_bm32_skn_gm    (kWqBRope, M=37, BM=32, SK=2)
            //   8) p_woa_bm64_skn_gm    (kWoAActQuant, M=193, BM=64, SK=2)
            //   9) k_p4_woa_bm32_skn_gm (kWoAActQuant, M=1, 4, 17, 31, BM=32, SK=2) [DEV-03]
            auto make_plan = [](uint32_t bm, uint32_t sk, uint32_t swz) -> DenseRegimePlan {
                DenseRegimePlan p{};
                p.regime = DenseRegime::kComputeNaxB4to256;
                p.bm = bm; p.sk = sk; p.rows_per_tg = 64u; p.tg_threads = 128u; p.swizzle_g = swz;
                return p;
            };
            const DenseRegimePlan p_bm64_sk2 = make_plan(64u, 2u, kP4SwizzleG4);
            const DenseRegimePlan p_bm64_sk1 = make_plan(64u, 1u, kP4SwizzleG8);
            const DenseRegimePlan p_bm32_sk1 = make_plan(32u, 1u, kP4SwizzleG4);
            const DenseRegimePlan p_bm32_sk2 = make_plan(32u, 2u, kP4SwizzleG4);
            const DenseRegimePlan p_woa_bm64_sk2 = make_plan(64u, 2u, kP4SwizzleNone);
            const DenseRegimePlan p_woa_bm32_sk2 = make_plan(32u, 2u, kP4SwizzleNone);

            run_canary_case(cases[9], 193u, &p_bm64_sk2, true);     // p_dense_bm64_skn_gm (generic)
            run_canary_case(cases[0], 193u, &p_bm64_sk2, true);     // p_dense_bm64_skn_gm (dual-weight kWqAWkv!)
            run_canary_case(cases[5], 513u, &p_bm64_sk1, true);     // p_swiglu_bm64_sk1_gm
            run_canary_case(cases[5], 193u, &p_bm64_sk2, true);     // p_swiglu_bm64_skn_gm
            run_canary_case(cases[5],  37u, &p_bm32_sk1, true);     // p_swiglu_bm32_sk1_gm
            run_canary_case(cases[1], 193u, &p_bm64_sk2, true);     // p_wqb_bm64_skn_gm
            run_canary_case(cases[1],  37u, &p_bm32_sk2, true);     // p_wqb_bm32_skn_gm
            run_canary_case(cases[2], 193u, &p_woa_bm64_sk2, true); // p_woa_bm64_skn_gm
            for (uint32_t m_woa : {1u, 4u, 17u, 31u}) {
                run_canary_case(cases[2], m_woa, &p_woa_bm32_sk2, true); // k_p4_woa_bm32_skn_gm
            }
        }

        // -----------------------------------------------------------------
        // TEST 7 (DEV-17 & DEV-18.3): Unaligned N % 4 != 0 / N % 32 != 0 GEMV
        //   Verify ALL 5 GEMV kernel families (kGenericDense, kWoB, kWqBRope,
        //   kWoAActQuant, kSharedW13SwiGLU) at N=67 PLUS kWqBRope at N=511 (RoPE tail!)
        //   for BOTH B=1 and B=3: 0 deadlocks, 0 OOB canaries, & exact FP64 parity!
        // -----------------------------------------------------------------
        {
            const uint32_t K = 256u;
            fill_fp8(static_cast<uint8_t*>(bW1.contents), size_t(512u) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS1.contents), size_t(512u / 32u) * (K / 32u));
            fill_fp8(static_cast<uint8_t*>(bW2.contents), size_t(512u) * K);
            fill_scales_2d(static_cast<uint8_t*>(bS2.contents), size_t(512u / 32u) * (K / 32u));

            struct UnalignedGemvCase { DenseOpKind op; uint32_t N; bool dual_w; };
            const UnalignedGemvCase ucases[6] = {
                {DenseOpKind::kGenericDense,    67u, false},
                {DenseOpKind::kWoB,             67u, false},
                {DenseOpKind::kWqBRope,         67u, false},
                {DenseOpKind::kWoAActQuant,     67u, false},
                {DenseOpKind::kSharedW13SwiGLU, 67u, true},
                {DenseOpKind::kWqBRope,        511u, false},
            };

            const uint8_t* W1_c   = static_cast<const uint8_t*>(bW1.contents);
            const uint8_t* S1_c   = static_cast<const uint8_t*>(bS1.contents);
            const uint8_t* W2_c   = static_cast<const uint8_t*>(bW2.contents);
            const uint8_t* S2_c   = static_cast<const uint8_t*>(bS2.contents);
            const float*   C_cpu  = static_cast<const float*>(bCos2.contents);
            const float*   Sn_cpu = static_cast<const float*>(bSin2.contents);

            for (const auto& uc : ucases) {
                for (uint32_t B : {1u, 3u}) {
                    const uint32_t x_stride = (uc.op == DenseOpKind::kWoAActQuant) ? 32768u : K;
                    fill_bf16(static_cast<uint16_t*>(bA.contents), size_t(B) * x_stride);
                    const size_t payload = size_t(B) * uc.N * 2u;
                    arm_canaries(bOut, payload);

                    auto* va = reinterpret_cast<P4DenseGemvArgs*>(bArgs.contents);
                    std::memset(va, 0, sizeof(*va));
                    va->x_ptr = bA.gpuAddress;
                    va->w_ptr = bW1.gpuAddress; va->s2d_ptr = bS1.gpuAddress;
                    va->w2_ptr = uc.dual_w ? bW2.gpuAddress : 0ull;
                    va->s2d_2_ptr = uc.dual_w ? bS2.gpuAddress : 0ull;
                    va->y_ptr = bOut.gpuAddress + CANARY_BYTES;
                    va->cos_ptr = bCos2.gpuAddress; va->sin_ptr = bSin2.gpuAddress;
                    va->B = B; va->N = uc.N; va->N1 = uc.N; va->K = K;
                    va->K_u4 = K / 16u; va->K32 = K / 32u;
                    va->layer_idx = 2u; va->rope_pos_mode = kP4RopePosLinear;
                    va->swiglu_limit = 10.0f;

                    run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                        disp.encode_gemv_b1to3(enc, at, uc.op, B, uc.N, K, bArgs.gpuAddress);
                    });

                    const uint32_t oob = check_canaries(bOut, payload);
                    out_report->gemv_unaligned_n_cases_tested++;
                    out_report->gemv_unaligned_n_oob += oob;
                    out_report->oob_canary_violations += oob;

                    // Verify FP64 parity on the partial tail group [tail_start .. uc.N - 1] for all B rows!
                    const uint16_t* A_cpu = static_cast<const uint16_t*>(bA.contents);
                    const uint16_t* Y_gpu = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bOut.contents) + CANARY_BYTES);
                    std::vector<uint16_t> ref_v, got_v;
                    for (uint32_t b = 0u; b < B; ++b) {
                        if (uc.op == DenseOpKind::kGenericDense || uc.op == DenseOpKind::kWoB || (uc.op == DenseOpKind::kWqBRope && uc.N == 67u)) {
                            for (uint32_t n = 64u; n < uc.N; ++n) {
                                double acc = 0.0;
                                for (uint32_t k = 0u; k < K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(b) * K + k])) * decode_w_elem(W1_c, S1_c, n, k, K);
                                ref_v.push_back(f32_to_bf16_rne(float(acc)));
                                got_v.push_back(Y_gpu[size_t(b) * uc.N + n]);
                            }
                        } else if (uc.op == DenseOpKind::kWqBRope && uc.N == 511u) {
                            // Verify valid RoPE pair (508, 509) inside the partial tail TG [508..510]
                            #pragma clang fp contract(off)
                            const uint32_t p = (508u - 448u) / 2u;
                            double a0 = 0.0, a1 = 0.0;
                            for (uint32_t k = 0u; k < K; ++k) {
                                const double xv = double(bf16_to_f32(A_cpu[size_t(b) * K + k]));
                                a0 += xv * decode_w_elem(W1_c, S1_c, 508u, k, K);
                                a1 += xv * decode_w_elem(W1_c, S1_c, 509u, k, K);
                            }
                            const float af = bf16_to_f32(f32_to_bf16_rne(float(a0)));
                            const float bf = bf16_to_f32(f32_to_bf16_rne(float(a1)));
                            const float c = C_cpu[size_t(b) * 32u + p];
                            const float s = Sn_cpu[size_t(b) * 32u + p];
                            ref_v.push_back(f32_to_bf16_rne((af * c) - (bf * s)));
                            ref_v.push_back(f32_to_bf16_rne((af * s) + (bf * c)));
                            got_v.push_back(Y_gpu[size_t(b) * uc.N + 508u]);
                            got_v.push_back(Y_gpu[size_t(b) * uc.N + 509u]);
                        } else if (uc.op == DenseOpKind::kWoAActQuant) {
                            float v3[3];
                            float amax = 1e-4f;
                            for (uint32_t j = 0u; j < 3u; ++j) {
                                double acc = 0.0;
                                for (uint32_t k = 0u; k < K; ++k) acc += double(bf16_to_f32(A_cpu[size_t(b) * 32768u + k])) * decode_w_elem(W1_c, S1_c, 64u + j, k, K);
                                v3[j] = bf16_to_f32(f32_to_bf16_rne(float(acc)));
                                amax = std::max(amax, std::fabs(v3[j]));
                            }
                            const float sc = ref_act_scale(amax);
                            for (uint32_t j = 0u; j < 3u; ++j) {
                                ref_v.push_back(ref_act_quant_bf16(v3[j], sc));
                                got_v.push_back(Y_gpu[size_t(b) * uc.N + 64u + j]);
                            }
                        } else if (uc.op == DenseOpKind::kSharedW13SwiGLU) {
                            float h3[3];
                            float amax = 1e-4f;
                            for (uint32_t j = 0u; j < 3u; ++j) {
                                double ag = 0.0, au = 0.0;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    const double xv = double(bf16_to_f32(A_cpu[size_t(b) * K + k]));
                                    ag += xv * decode_w_elem(W1_c, S1_c, 64u + j, k, K);
                                    au += xv * decode_w_elem(W2_c, S2_c, 64u + j, k, K);
                                }
                                const float gv = std::min(bf16_to_f32(f32_to_bf16_rne(float(ag))), 10.0f);
                                const float uv = std::clamp(bf16_to_f32(f32_to_bf16_rne(float(au))), -10.0f, 10.0f);
                                h3[j] = bf16_to_f32(f32_to_bf16_rne((gv / (1.0f + std::exp(-gv))) * uv));
                                amax = std::max(amax, std::fabs(h3[j]));
                            }
                            const float sc = ref_act_scale(amax);
                            for (uint32_t j = 0u; j < 3u; ++j) {
                                ref_v.push_back(ref_act_quant_bf16(h3[j], sc));
                                got_v.push_back(Y_gpu[size_t(b) * uc.N + 64u + j]);
                            }
                        }
                    }
                    const double rel = compute_rel_l2_bf16(got_v.data(), ref_v.data(), ref_v.size());
                    out_report->max_rel_l2_gemv_unaligned_n = std::max(out_report->max_rel_l2_gemv_unaligned_n, rel);
                }
            }
        }

        [q4 removeResidencySet:rset];
        out_report->status = (out_report->oob_canary_violations == 0u) ? 0 : 20;
        return out_report->status;
    }
}

int v41_p4_run_perf_benchmark(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4BenchReport* out_report)
{
    if (!out_report) return -1;
    std::memset(out_report, 0, sizeof(*out_report));

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { out_report->status = 1; return 1; }

        DenseMxfp8Dispatcher disp;
        std::string err_str;
        if (!disp.initialize(dev, abi_header_path, dispatch_header_path, metal_shader_path, &err_str)) {
            std::fprintf(stderr, "P4 bench init failed: %s\n", err_str.c_str());
            out_report->status = 2;
            return 2;
        }

        // Compile DVFS burn PSO for clean turbo lock before compute-bound measurements
        std::string combined_src;
        assemble_metal41_source(abi_header_path, dispatch_header_path, metal_shader_path, combined_src, &err_str);
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.name = @"p4_dvfs_burn";
        ldesc.source = [NSString stringWithUTF8String:combined_src.c_str()];
        ldesc.options = opts;
        id<MTLLibrary> lib = compiler ? [compiler newLibraryWithDescriptor:ldesc error:&err] : nil;
        id<MTLComputePipelineState> p_burn = lib ? omlx::v41::v41_build_mtl4_pso(
            compiler, lib, "k_p4_dvfs_burn", nil, 256u, 256u, NO, &err) : nil;
        if (!p_burn) { out_report->status = 3; return 3; }
        id<MTLCommandQueue> q3 = [dev newCommandQueue];

        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];

        // DVFS turbo burn helper
        id<MTLBuffer> bBurnA = [dev newBufferWithLength:4096ULL * 4096 * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bBurnB = [dev newBufferWithLength:4096ULL * 4096 * 2 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> bBurnC = [dev newBufferWithLength:4096ULL * 4096 * 4 options:MTLResourceStorageModePrivate];
        auto dvfs_burn = [&](int reps) {
            id<MTLCommandBuffer> cb = [q3 commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_burn];
            [enc setBuffer:bBurnA offset:0 atIndex:0];
            [enc setBuffer:bBurnB offset:0 atIndex:1];
            [enc setBuffer:bBurnC offset:0 atIndex:2];
            for (int r = 0; r < reps; ++r) {
                [enc dispatchThreadgroups:MTLSizeMake(4096 / 64, 4096 / 128, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        XorShift32 rng(0x13579BDFu);

        // =====================================================================
        // COLD-DRAM 40-LAYER MULTI-BUFFER WEIGHTS (DEV-18.6):
        //   4 distinct StorageModePrivate buffers x 10 layers = 6.480 GB weights
        //   + 4 distinct StorageModePrivate scale buffers = 6.33 MB (6.487 GB >> SLC!)
        //   Every buffer <= 1.62 GiB (< 2 GiB macOS 27.2.1 blit chunk cap).
        //   ZERO reused 256 MiB single weight buffer in Part A OR Part B!
        // =====================================================================
        const size_t L_BYTES = 1792ULL * 5120 + 32768ULL * 1280 + 8192ULL * 4096
                             + 5120ULL * 8192 + 4608ULL * 5120 + 5120ULL * 2304;
        const size_t S_BYTES = L_BYTES / 1024u;
        const size_t o0 = 0;
        const size_t o1 = o0 + 1792ULL * 5120;
        const size_t o2 = o1 + 32768ULL * 1280;
        const size_t o3 = o2 + 8192ULL * 4096;
        const size_t o4 = o3 + 5120ULL * 8192;
        const size_t o5 = o4 + 4608ULL * 5120;

        constexpr uint32_t kNumChunks = 4u;
        constexpr uint32_t kLayersPerChunk = 10u;
        const size_t CHUNK_W = size_t(kLayersPerChunk) * L_BYTES; // 1.620 GB < 2 GiB
        const size_t CHUNK_S = size_t(kLayersPerChunk) * S_BYTES; // 1.582 MB

        id<MTLBuffer> bW_chunks[kNumChunks];
        id<MTLBuffer> bS_chunks[kNumChunks];
        {
            id<MTLBuffer> stgW = [dev newBufferWithLength:CHUNK_W options:MTLResourceStorageModeShared];
            id<MTLBuffer> stgS = [dev newBufferWithLength:CHUNK_S options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < CHUNK_W / 4u; ++i) reinterpret_cast<uint32_t*>(stgW.contents)[i] = rng.next() & 0x7E7E7E7Eu;
            for (size_t i = 0; i < CHUNK_S; ++i)      static_cast<uint8_t*>(stgS.contents)[i] = uint8_t(118u + (rng.next() & 3u));
            for (uint32_t c = 0u; c < kNumChunks; ++c) {
                reinterpret_cast<uint32_t*>(stgW.contents)[0] ^= (0x01010101u * (c + 1u));
                bW_chunks[c] = make_private_copy_chunked(dev, q3, stgW);
                bS_chunks[c] = make_private_copy_chunked(dev, q3, stgS);
            }
            stgW = nil;
            stgS = nil;
        }
        auto layer_w_addr = [&](uint32_t l, size_t off) -> uint64_t {
            return bW_chunks[l / kLayersPerChunk].gpuAddress + size_t(l % kLayersPerChunk) * L_BYTES + off;
        };
        auto layer_s_addr = [&](uint32_t l, size_t off) -> uint64_t {
            return bS_chunks[l / kLayersPerChunk].gpuAddress + size_t(l % kLayersPerChunk) * S_BYTES + off;
        };

        // =====================================================================
        // PART A: B = 256 & M = 4096 CORE-5 COLD-40L MULTI-BUFFER BENCHMARK!
        //   Streams across ALL 40 distinct cold layers (l = 0..39, 6.487 GB >> SLC!)
        // =====================================================================
        {
            id<MTLBuffer> sA   = [dev newBufferWithLength:4096ULL * 32768 * 2 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bCos = [dev newBufferWithLength:4096ULL * 32 * 4    options:MTLResourceStorageModeShared];
            id<MTLBuffer> bSin = [dev newBufferWithLength:4096ULL * 32 * 4    options:MTLResourceStorageModeShared];
            for (size_t i = 0; i < (4096ULL * 32768) / 2; ++i) {
                reinterpret_cast<uint32_t*>(sA.contents)[i] = 0x3D803D80u;
            }
            build_layer_rope_tables(2u, 4096u, static_cast<float*>(bCos.contents), static_cast<float*>(bSin.contents));

            id<MTLBuffer> bA    = make_private_copy_chunked(dev, q3, sA); sA = nil;
            id<MTLBuffer> bC    = [dev newBufferWithLength:4096ULL * 32768 * 2 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bPart = [dev newBufferWithLength:4ULL * 256 * 32768 * 4 options:MTLResourceStorageModePrivate];
            id<MTLBuffer> bArgs = [dev newBufferWithLength:40 * 6 * sizeof(P4DenseGemmArgs) options:MTLResourceStorageModeShared];

            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = 16;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
            for (uint32_t c = 0u; c < kNumChunks; ++c) {
                [rset addAllocation:bW_chunks[c]];
                [rset addAllocation:bS_chunks[c]];
            }
            for (id<MTLBuffer> b in @[bA, bC, bPart, bCos, bSin, bArgs]) [rset addAllocation:b];
            [rset commit];
            [rset requestResidency];
            [q4 addResidencySet:rset];

            struct ProjSpec { DenseOpKind op; uint32_t N, K; size_t wo, so; double* ms_256; double* ms_4096; };
            ProjSpec projs[6] = {
                {DenseOpKind::kWqAWkv,       1792u, 5120u, o0, o0 / 1024u, &out_report->b256_wqa_wkv_ms,    &out_report->m4096_wqa_wkv_ms},
                {DenseOpKind::kWqBRope,     32768u, 1280u, o1, o1 / 1024u, &out_report->b256_wqb_rope_ms,   &out_report->m4096_wqb_rope_ms},
                {DenseOpKind::kWoAActQuant,  8192u, 4096u, o2, o2 / 1024u, &out_report->b256_woa_ms,        &out_report->m4096_woa_ms},
                {DenseOpKind::kWoB,          5120u, 8192u, o3, o3 / 1024u, &out_report->b256_wob_ms,        &out_report->m4096_wob_ms},
                {DenseOpKind::kSharedW13,    4608u, 5120u, o4, o4 / 1024u, &out_report->b256_shared_w13_ms, &out_report->m4096_shared_w13_ms},
                {DenseOpKind::kSharedW2,     5120u, 2304u, o5, o5 / 1024u, &out_report->b256_shared_w2_ms,  &out_report->m4096_shared_w2_ms},
            };

            auto bench_m_cold40 = [&](uint32_t M, double& total_ms_out, double& tflops_out, bool is_256) {
                // Populate all 40x6 = 240 distinct cold-layer arg blocks for this M
                auto* ga_all = reinterpret_cast<P4DenseGemmArgs*>(bArgs.contents);
                for (uint32_t l = 0u; l < 40u; ++l) {
                    for (uint32_t pi = 0u; pi < 6u; ++pi) {
                        const auto& pr = projs[pi];
                        const DenseRegimePlan plan = select_dense_regime(pr.op, M, pr.N, pr.K);
                        auto& ga = ga_all[l * 6u + pi];
                        std::memset(&ga, 0, sizeof(ga));
                        ga.a_ptr = bA.gpuAddress;
                        ga.b_ptr = layer_w_addr(l, pr.wo);
                        ga.bs2d_ptr = layer_s_addr(l, pr.so);
                        ga.c_ptr = bC.gpuAddress;
                        ga.part_ptr = bPart.gpuAddress;
                        ga.cos_ptr = bCos.gpuAddress;
                        ga.sin_ptr = bSin.gpuAddress;
                        ga.M = M; ga.N = pr.N; ga.N1 = pr.N; ga.K = pr.K;
                        ga.SK = plan.sk; ga.K_chunk = pr.K / plan.sk;
                        ga.layer_idx = l;
                        ga.rope_pos_mode = kP4RopePosLinear;
                        ga.swizzle_g = plan.swizzle_g;
                    }
                }

                dvfs_burn(80);
                double sum_ms = 0.0;
                double sum_tflops = 0.0;
                // Time each projection across ALL 40 distinct cold layers (l = 0..39) in one CB!
                for (uint32_t pi = 0u; pi < 6u; ++pi) {
                    const auto& pr = projs[pi];
                    const DenseRegimePlan plan = select_dense_regime(pr.op, M, pr.N, pr.K);
                    auto run_40l = [&]() -> double {
                        [alloc4 reset];
                        [cb4 beginCommandBufferWithAllocator:alloc4];
                        id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
                        for (uint32_t l = 0u; l < 40u; ++l) {
                            const uint64_t ga_addr = bArgs.gpuAddress + uint64_t(l * 6u + pi) * sizeof(P4DenseGemmArgs);
                            disp.encode_nax_gemm(enc, at, pr.op, M, pr.N, pr.K, ga_addr, &plan);
                            if (l + 1u < 40u) {
                                [enc barrierAfterEncoderStages:MTLStageDispatch
                                           beforeEncoderStages:MTLStageDispatch
                                             visibilityOptions:MTL4VisibilityOptionDevice];
                            }
                        }
                        [enc endEncoding];
                        [cb4 endCommandBuffer];
                        return commit_mtl4_and_wait_ms(q4, cb4);
                    };
                    const int warmups = is_256 ? 3 : 1;
                    const int iters   = is_256 ? 7 : 3;
                    for (int w = 0; w < warmups; ++w) run_40l();
                    std::vector<double> ts;
                    for (int it = 0; it < iters; ++it) ts.push_back(run_40l());
                    std::sort(ts.begin(), ts.end());
                    const double ms_40l = ts[iters / 2];
                    if (is_256) *pr.ms_256 = ms_40l; else *pr.ms_4096 = ms_40l;
                    sum_ms += ms_40l;
                    sum_tflops += 2.0 * double(M) * double(pr.N) * double(pr.K) * 40.0 / 1e12;
                }
                total_ms_out = sum_ms;
                tflops_out = sum_tflops / (sum_ms * 1e-3);
            };

            bench_m_cold40(256u,  out_report->b256_core5_ms,  out_report->b256_core5_tflops,  true);
            bench_m_cold40(4096u, out_report->m4096_core5_ms, out_report->m4096_core5_tflops, false);

            [q4 removeResidencySet:rset];
        }

        // =====================================================================
        // PART B: B = 1 COLD-40L DENSE+SHARED MXFP8 2D GEMV (6.487 GB >> SLC!)
        //   Reuses the exact same 4 cold-DRAM multi-buffer private weight chunks!
        //   N4_4SG_Coalesced256B + wo_b Hybrid N32_8SG, 240 causal MTL4 barriers!
        // =====================================================================
        {
            const size_t TOT_W = 40ULL * L_BYTES;
            const size_t TOT_S = 40ULL * S_BYTES;
            const MTLResourceOptions untracked_shared =
                MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
            id<MTLBuffer> bX    = [dev newBufferWithLength:32768 * 2 options:untracked_shared];
            id<MTLBuffer> bY    = [dev newBufferWithLength:32768 * 2 options:untracked_shared];
            id<MTLBuffer> bCos  = [dev newBufferWithLength:32 * 4 options:untracked_shared];
            id<MTLBuffer> bSin  = [dev newBufferWithLength:32 * 4 options:untracked_shared];
            id<MTLBuffer> bArgs = [dev newBufferWithLength:40 * 6 * sizeof(P4DenseGemvArgs) options:untracked_shared];

            for (size_t i = 0; i < 32768u; ++i) static_cast<uint16_t*>(bX.contents)[i] = 0x3D80u;
            build_layer_rope_tables(2u, 1u, static_cast<float*>(bCos.contents), static_cast<float*>(bSin.contents));

            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = 16;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
            for (uint32_t c = 0u; c < kNumChunks; ++c) {
                [rset addAllocation:bW_chunks[c]];
                [rset addAllocation:bS_chunks[c]];
            }
            for (id<MTLBuffer> b in @[bX, bY, bCos, bSin, bArgs]) [rset addAllocation:b];
            [rset commit];
            [rset requestResidency];
            [q4 addResidencySet:rset];

            struct B1OpSpec { DenseOpKind op; uint32_t N, K; size_t wo, so; };
            const B1OpSpec ops[6] = {
                {DenseOpKind::kWqAWkv,       1792u, 5120u, o0, o0 / 1024u},
                {DenseOpKind::kWqBRope,     32768u, 1280u, o1, o1 / 1024u},
                {DenseOpKind::kWoAActQuant,  8192u, 4096u, o2, o2 / 1024u},
                {DenseOpKind::kWoB,          5120u, 8192u, o3, o3 / 1024u},
                {DenseOpKind::kSharedW13,    4608u, 5120u, o4, o4 / 1024u},
                {DenseOpKind::kSharedW2,     5120u, 2304u, o5, o5 / 1024u},
            };

            auto* pa = reinterpret_cast<P4DenseGemvArgs*>(bArgs.contents);
            for (uint32_t l = 0u; l < 40u; ++l) {
                for (uint32_t j = 0u; j < 6u; ++j) {
                    auto& a = pa[l * 6u + j];
                    std::memset(&a, 0, sizeof(a));
                    a.x_ptr = bX.gpuAddress;
                    a.w_ptr = layer_w_addr(l, ops[j].wo);
                    a.s2d_ptr = layer_s_addr(l, ops[j].so);
                    a.y_ptr = bY.gpuAddress;
                    a.cos_ptr = bCos.gpuAddress;
                    a.sin_ptr = bSin.gpuAddress;
                    a.B = 1u; a.N = ops[j].N; a.N1 = ops[j].N; a.K = ops[j].K;
                    a.K_u4 = ops[j].K / 16u; a.K32 = ops[j].K / 32u;
                    a.layer_idx = l;
                    a.rope_pos_mode = kP4RopePosLinear;
                }
            }

            // Fault in 6.487 GB residency page tables, then lock GPU turbo clocks immediately before each arm!
            const double tot_gb = double(TOT_W + TOT_S) / 1e9;
            auto bench_b1 = [&](bool causal_barriers) -> double {
                auto run_once = [&]() -> double {
                    [alloc4 reset];
                    [cb4 beginCommandBufferWithAllocator:alloc4];
                    id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
                    for (uint32_t l = 0u; l < 40u; ++l) {
                        for (uint32_t j = 0u; j < 6u; ++j) {
                            const uint64_t addr = bArgs.gpuAddress + uint64_t(l * 6u + j) * sizeof(P4DenseGemvArgs);
                            disp.encode_gemv_b1to3(enc, at, ops[j].op, 1u, ops[j].N, ops[j].K, addr);
                            if (causal_barriers) {
                                [enc barrierAfterEncoderStages:MTLStageDispatch
                                           beforeEncoderStages:MTLStageDispatch
                                             visibilityOptions:MTL4VisibilityOptionDevice];
                            }
                        }
                    }
                    [enc endEncoding];
                    [cb4 endCommandBuffer];
                    return commit_mtl4_and_wait_ms(q4, cb4);
                };
                run_once();
                dvfs_burn(60);
                for (int w = 0; w < 2; ++w) run_once();
                std::vector<double> ts;
                for (int i = 0; i < 11; ++i) {
                    dvfs_burn(6);
                    ts.push_back(run_once());
                }
                std::sort(ts.begin(), ts.end());
                return ts[5];
            };

            out_report->b1_core5_causal_ms   = bench_b1(true);
            out_report->b1_core5_causal_gbps = tot_gb / (out_report->b1_core5_causal_ms * 1e-3);
            out_report->b1_core5_0bar_ms     = bench_b1(false);
            out_report->b1_core5_0bar_gbps   = tot_gb / (out_report->b1_core5_0bar_ms * 1e-3);

            [q4 removeResidencySet:rset];
        }

        out_report->status = 0;
        return 0;
    }
}

void v41_p4_build_layer_rope_tables(
    uint32_t layer_idx,
    uint32_t max_pos,
    float* cos_out,
    float* sin_out)
{
    build_layer_rope_tables(layer_idx, max_pos, cos_out, sin_out);
}

void v41_p4_build_inline_rope_params(V41InlineRopeParams* out_params) {
    if (!out_params) return;
    build_inline_rope_params(*out_params);
}

int v41_p4_run_option3b_verify(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4Option3BReport* out_report)
{
    if (!out_report) return -1;
    std::memset(out_report, 0, sizeof(*out_report));
    out_report->status = -1;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -2;

        DenseMxfp8Dispatcher disp;
        std::string err_str;
        if (!disp.initialize(dev, abi_header_path, dispatch_header_path, metal_shader_path, &err_str)) {
            std::fprintf(stderr, "[v41_p4_o3b] init failed: %s\n", err_str.c_str());
            return -3;
        }

        NSError* err = nil;
        MTL4CommandQueueDescriptor* qd = [MTL4CommandQueueDescriptor new];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:qd error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        if (!q4 || !cb4 || !alloc4 || !at) return -4;

        uint32_t rng = 0x3B1B2026u;
        auto next_u32 = [&]() -> uint32_t {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
        };
        auto fill_bf16 = [&](uint16_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                float v = (float(int(next_u32() & 255u) - 128) / 128.0f) * 0.5f;
                dst[i] = f32_to_bf16_rne(v);
            }
        };
        auto fill_fp8_valid = [&](uint8_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                uint8_t b = uint8_t(next_u32() & 0xFFu);
                if ((b & 0x7Fu) == 0x7Fu) b ^= 0x01u;
                dst[i] = b;
            }
        };
        auto fill_scales = [&](uint8_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                dst[i] = uint8_t(118u + (next_u32() % 11u)); // [118..128]
            }
        };
        auto ref_matmul_mxfp8_2d_fp64 = [&](const uint16_t* x_bf16, const uint8_t* w_fp8, const uint8_t* s2d,
                                            uint32_t M, uint32_t N, uint32_t K, double* out_f64) {
            const uint32_t K32 = K / 32u;
            for (uint32_t m = 0u; m < M; ++m) {
                const uint16_t* xr = x_bf16 + size_t(m) * K;
                for (uint32_t n = 0u; n < N; ++n) {
                    const uint8_t* wr = w_fp8 + size_t(n) * K;
                    const uint8_t* sr = s2d + size_t(n / 32u) * K32;
                    double acc = 0.0;
                    for (uint32_t kg = 0u; kg < K32; ++kg) {
                        const double sc = std::ldexp(1.0, int(sr[kg]) - 127);
                        double gd = 0.0;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            bool is_nan = false;
                            const double wv = e4m3fn_to_f64(wr[kg * 32u + j], is_nan);
                            gd += double(bf16_to_f32(xr[kg * 32u + j])) * wv;
                        }
                        acc += gd * sc;
                    }
                    out_f64[size_t(m) * N + n] = acc;
                }
            }
        };
        auto check_rel_l2_ulp = [&](const uint16_t* got, const std::vector<double>& ref, uint32_t& max_ulp) -> double {
            std::vector<uint16_t> ref_bf(ref.size());
            for (size_t i = 0; i < ref.size(); ++i) ref_bf[i] = f32_to_bf16_rne(float(ref[i]));
            const uint32_t u = compute_max_ulp_bf16(got, ref_bf.data(), ref.size());
            if (u > max_ulp) max_ulp = u;
            return compute_rel_l2_bf16(got, ref_bf.data(), ref.size());
        };

        auto run_cb = [&](const std::vector<id<MTLBuffer>>& bufs, auto&& encode_fn) {
            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = bufs.size() + 4;
            NSError* re = nil;
            id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&re];
            for (id<MTLBuffer> b : bufs) if (b) [rset addAllocation:b];
            [rset commit];
            [q4 addResidencySet:rset];
            [alloc4 reset];
            [cb4 beginCommandBufferWithAllocator:alloc4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            encode_fn(enc);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            commit_mtl4_and_wait_ms(q4, cb4);
            [q4 removeResidencySet:rset];
        };

        constexpr uint16_t kCanary = 0xBEEFu;

        // 1) M=4 wo_b [N=256, K=512] (NP-4 routes M=4 wo_b to BM=16 SK=4 NAX!) + OOB canary
        {
            const uint32_t M = 4u, N = 256u, K = 512u;
            const auto plan = select_dense_regime(DenseOpKind::kWoB, M, N, K);
            const size_t y_elems = size_t(M) * N;
            const size_t canary_elems = 1024u;
            id<MTLBuffer> bX = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:size_t(N) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS = [dev newBufferWithLength:size_t(N / 32u) * (K / 32u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [dev newBufferWithLength:(y_elems + canary_elems) * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bP = [dev newBufferWithLength:size_t(std::max(plan.sk, 1u)) * y_elems * 4u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA = [dev newBufferWithLength:512u options:MTLResourceStorageModeShared];
            fill_bf16(static_cast<uint16_t*>(bX.contents), size_t(M) * K);
            fill_fp8_valid(static_cast<uint8_t*>(bW.contents), size_t(N) * K);
            fill_scales(static_cast<uint8_t*>(bS.contents), size_t(N / 32u) * (K / 32u));
            auto* y_ptr = static_cast<uint16_t*>(bY.contents);
            for (size_t i = 0; i < y_elems + canary_elems; ++i) y_ptr[i] = kCanary;

            P4DenseGemvArgs gv{};
            gv.x_ptr = bX.gpuAddress; gv.w_ptr = bW.gpuAddress; gv.s2d_ptr = bS.gpuAddress;
            gv.y_ptr = bY.gpuAddress;
            gv.B = M; gv.N = N; gv.N1 = N; gv.K = K; gv.K_u4 = K / 16u; gv.K32 = K / 32u;
            std::memcpy(bA.contents, &gv, sizeof(gv));

            P4DenseGemmArgs gm{};
            gm.a_ptr = bX.gpuAddress; gm.b_ptr = bW.gpuAddress; gm.bs2d_ptr = bS.gpuAddress;
            gm.c_ptr = bY.gpuAddress; gm.part_ptr = bP.gpuAddress;
            gm.M = M; gm.N = N; gm.N1 = N; gm.K = K;
            gm.SK = std::max(plan.sk, 1u); gm.K_chunk = K / gm.SK;
            gm.swizzle_g = plan.swizzle_g;
            std::memcpy(static_cast<uint8_t*>(bA.contents) + 256u, &gm, sizeof(gm));

            run_cb({bX, bW, bS, bY, bP, bA}, [&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_dense_op(enc, at, DenseOpKind::kWoB, M, N, K, bA.gpuAddress, bA.gpuAddress + 256ull);
            });

            for (size_t i = y_elems; i < y_elems + canary_elems; ++i) {
                if (y_ptr[i] != kCanary) out_report->oob_violations++;
            }
            std::vector<double> ref(y_elems, 0.0);
            ref_matmul_mxfp8_2d_fp64(
                static_cast<const uint16_t*>(bX.contents),
                static_cast<const uint8_t*>(bW.contents),
                static_cast<const uint8_t*>(bS.contents),
                M, N, K, ref.data());
            out_report->b4_wob_rel_l2 = check_rel_l2_ulp(y_ptr, ref, out_report->b4_wob_max_ulp);
        }

        // 2) M=4 k_p4_gemv_n4_4sg_b4 dual-matrix wq_a+wkv [N1=128, N2=64, K=512]
        {
            const uint32_t M = 4u, N1 = 128u, N2 = 64u, N = N1 + N2, K = 512u;
            id<MTLBuffer> bX  = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW1 = [dev newBufferWithLength:size_t(N1) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS1 = [dev newBufferWithLength:size_t(N1 / 32u) * (K / 32u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW2 = [dev newBufferWithLength:size_t(N2) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS2 = [dev newBufferWithLength:size_t(N2 / 32u) * (K / 32u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY1 = [dev newBufferWithLength:size_t(M) * N1 * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY2 = [dev newBufferWithLength:size_t(M) * N2 * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA  = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
            fill_bf16(static_cast<uint16_t*>(bX.contents), size_t(M) * K);
            fill_fp8_valid(static_cast<uint8_t*>(bW1.contents), size_t(N1) * K);
            fill_scales(static_cast<uint8_t*>(bS1.contents), size_t(N1 / 32u) * (K / 32u));
            fill_fp8_valid(static_cast<uint8_t*>(bW2.contents), size_t(N2) * K);
            fill_scales(static_cast<uint8_t*>(bS2.contents), size_t(N2 / 32u) * (K / 32u));

            P4DenseGemvArgs gv{};
            gv.x_ptr = bX.gpuAddress; gv.w_ptr = bW1.gpuAddress; gv.s2d_ptr = bS1.gpuAddress;
            gv.w2_ptr = bW2.gpuAddress; gv.s2d_2_ptr = bS2.gpuAddress;
            gv.y_ptr = bY1.gpuAddress; gv.y2_ptr = bY2.gpuAddress;
            gv.B = M; gv.N = N; gv.N1 = N1; gv.K = K; gv.K_u4 = K / 16u; gv.K32 = K / 32u;
            std::memcpy(bA.contents, &gv, sizeof(gv));

            run_cb({bX, bW1, bS1, bW2, bS2, bY1, bY2, bA}, [&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_dense_op(enc, at, DenseOpKind::kWqAWkv, M, N, K, bA.gpuAddress, 0ull);
            });

            std::vector<double> ref1(size_t(M) * N1), ref2(size_t(M) * N2);
            ref_matmul_mxfp8_2d_fp64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW1.contents), static_cast<const uint8_t*>(bS1.contents), M, N1, K, ref1.data());
            ref_matmul_mxfp8_2d_fp64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW2.contents), static_cast<const uint8_t*>(bS2.contents), M, N2, K, ref2.data());
            double e1 = check_rel_l2_ulp(static_cast<const uint16_t*>(bY1.contents), ref1, out_report->b4_dual_max_ulp);
            double e2 = check_rel_l2_ulp(static_cast<const uint16_t*>(bY2.contents), ref2, out_report->b4_dual_max_ulp);
            out_report->b4_dual_rel_l2 = std::max(e1, e2);
        }

        // 3) O3B-P2 SharedW2 SK=1 concurrent regime check at M=24 [N=512, K=256]
        {
            const uint32_t M = 24u, N = 512u, K = 256u;
            const auto plan = select_shared_w2_concurrent_regime(M, N, K);
            id<MTLBuffer> bX = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bW = [dev newBufferWithLength:size_t(N) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS = [dev newBufferWithLength:size_t(N / 32u) * (K / 32u) options:MTLResourceStorageModeShared];
            id<MTLBuffer> bY = [dev newBufferWithLength:size_t(M) * N * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> bA = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
            fill_bf16(static_cast<uint16_t*>(bX.contents), size_t(M) * K);
            fill_fp8_valid(static_cast<uint8_t*>(bW.contents), size_t(N) * K);
            fill_scales(static_cast<uint8_t*>(bS.contents), size_t(N / 32u) * (K / 32u));

            P4DenseGemmArgs gm{};
            gm.a_ptr = bX.gpuAddress; gm.b_ptr = bW.gpuAddress; gm.bs2d_ptr = bS.gpuAddress;
            gm.c_ptr = bY.gpuAddress;
            gm.M = M; gm.N = N; gm.N1 = N; gm.K = K; gm.SK = plan.sk; gm.K_chunk = K / plan.sk;
            gm.swizzle_g = plan.swizzle_g;
            std::memcpy(bA.contents, &gm, sizeof(gm));

            uint32_t ndisp = 0u;
            run_cb({bX, bW, bS, bY, bA}, [&](id<MTL4ComputeCommandEncoder> enc) {
                ndisp = disp.encode_dense_op(enc, at, DenseOpKind::kSharedW2, M, N, K, 0ull, bA.gpuAddress, &plan);
            });
            out_report->shared_w2_sk1_dispatches = ndisp;
            std::vector<double> ref(size_t(M) * N);
            ref_matmul_mxfp8_2d_fp64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents), static_cast<const uint8_t*>(bS.contents), M, N, K, ref.data());
            uint32_t u_dummy = 0u;
            out_report->shared_w2_sk1_rel_l2 = check_rel_l2_ulp(static_cast<const uint16_t*>(bY.contents), ref, u_dummy);
        }

        // 4) ALL 4 Inline YaRN RoPE kernels (gemv_b1, gemv_bn, nax_sk1, splitk_reduce) across pos 0..4,000,000 (L0 & L2)
        {
            V41InlineRopeParams rp{};
            build_inline_rope_params(rp);
            id<MTLBuffer> bRP = [dev newBufferWithBytes:&rp length:sizeof(rp) options:MTLResourceStorageModeShared];

            const uint32_t test_positions[9] = {0u, 1u, 127u, 4096u, 65535u, 65536u, 131072u, 1000000u, 4000000u};
            const uint32_t N = 512u, K = 256u; // 1 full head of 512 dims (last 64 dims [448..511] are RoPE!)
            id<MTLBuffer> bW = [dev newBufferWithLength:size_t(N) * K options:MTLResourceStorageModeShared];
            id<MTLBuffer> bS = [dev newBufferWithLength:size_t(N / 32u) * (K / 32u) options:MTLResourceStorageModeShared];
            fill_fp8_valid(static_cast<uint8_t*>(bW.contents), size_t(N) * K);
            fill_scales(static_cast<uint8_t*>(bS.contents), size_t(N / 32u) * (K / 32u));

            auto run_rope_case = [&](uint32_t M, uint32_t sk, uint32_t layer_idx, const uint32_t* pos_arr) -> double {
                id<MTLBuffer> bX   = [dev newBufferWithLength:size_t(M) * K * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bPos = [dev newBufferWithBytes:pos_arr length:size_t(M) * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bY   = [dev newBufferWithLength:size_t(M) * N * 2u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bP   = [dev newBufferWithLength:size_t(sk) * M * N * 4u options:MTLResourceStorageModeShared];
                id<MTLBuffer> bA   = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
                fill_bf16(static_cast<uint16_t*>(bX.contents), size_t(M) * K);

                if (M <= 3u) {
                    P4DenseGemvArgs gv{};
                    gv.x_ptr = bX.gpuAddress; gv.w_ptr = bW.gpuAddress; gv.s2d_ptr = bS.gpuAddress;
                    gv.y_ptr = bY.gpuAddress;
                    gv.cos_ptr = bRP.gpuAddress; gv.sin_ptr = 0ull;
                    gv.pos_meta_ptr = bPos.gpuAddress;
                    gv.B = M; gv.N = N; gv.N1 = N; gv.K = K; gv.K_u4 = K / 16u; gv.K32 = K / 32u;
                    gv.layer_idx = layer_idx;
                    gv.rope_pos_mode = kP4RopePosDirectArray;
                    gv.rope_mode = kRopeModeInlineYarn;
                    std::memcpy(bA.contents, &gv, sizeof(gv));
                    run_cb({bRP, bW, bS, bX, bPos, bY, bA}, [&](id<MTL4ComputeCommandEncoder> enc) {
                        disp.encode_gemv_b1to3(enc, at, DenseOpKind::kWqBRope, M, N, K, bA.gpuAddress);
                    });
                } else {
                    DenseRegimePlan pl{};
                    pl.regime = DenseRegime::kComputeNaxB4to256;
                    pl.bm = 32u; pl.sk = sk; pl.rows_per_tg = 64u; pl.tg_threads = 128u; pl.swizzle_g = 4u;
                    P4DenseGemmArgs gm{};
                    gm.a_ptr = bX.gpuAddress; gm.b_ptr = bW.gpuAddress; gm.bs2d_ptr = bS.gpuAddress;
                    gm.c_ptr = bY.gpuAddress; gm.part_ptr = bP.gpuAddress;
                    gm.cos_ptr = bRP.gpuAddress; gm.sin_ptr = 0ull;
                    gm.pos_meta_ptr = bPos.gpuAddress;
                    gm.M = M; gm.N = N; gm.N1 = N; gm.K = K; gm.SK = sk; gm.K_chunk = K / sk;
                    gm.layer_idx = layer_idx;
                    gm.rope_pos_mode = kP4RopePosDirectArray;
                    gm.rope_mode = kRopeModeInlineYarn;
                    gm.swizzle_g = 4u;
                    std::memcpy(bA.contents, &gm, sizeof(gm));
                    run_cb({bRP, bW, bS, bX, bPos, bY, bP, bA}, [&](id<MTL4ComputeCommandEncoder> enc) {
                        disp.encode_nax_gemm(enc, at, DenseOpKind::kWqBRope, M, N, K, bA.gpuAddress, &pl);
                    });
                }

                // FP64 reference with pre-RoPE bf16 round + exact inline YaRN RoPE
                std::vector<double> ref(size_t(M) * N, 0.0);
                ref_matmul_mxfp8_2d_fp64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents), static_cast<const uint8_t*>(bS.contents), M, N, K, ref.data());
                const float* inv_f = (layer_idx < 2u) ? rp.inv_freq_10k : rp.inv_freq_comp;
                for (uint32_t m = 0u; m < M; ++m) {
                    const float pf = float(pos_arr[m]);
                    for (uint32_t p = 0u; p < 32u; ++p) {
                        const size_t idx0 = size_t(m) * N + 448u + 2u * p;
                        const float a = bf16_to_f32(f32_to_bf16_rne(float(ref[idx0])));
                        const float b = bf16_to_f32(f32_to_bf16_rne(float(ref[idx0 + 1u])));
                        const float ang = pf * inv_f[p];
                        const float c = std::cos(ang);
                        const float s = std::sin(ang);
                        ref[idx0]      = double(a * c - b * s);
                        ref[idx0 + 1u] = double(a * s + b * c);
                    }
                }
                return check_rel_l2_ulp(static_cast<const uint16_t*>(bY.contents), ref, out_report->inline_rope_max_ulp);
            };

            const uint32_t p_b1[1] = {4000000u};
            const uint32_t p_b3[3] = {0u, 65536u, 4000000u};
            out_report->inline_rope_gemv_b1_rel_l2 = std::max(
                run_rope_case(1u, 1u, 0u, p_b1), run_rope_case(1u, 1u, 2u, p_b1));
            out_report->inline_rope_gemv_bn_rel_l2 = std::max(
                run_rope_case(3u, 1u, 0u, p_b3), run_rope_case(3u, 1u, 2u, p_b3));
            out_report->inline_rope_nax_sk1_rel_l2 = std::max(
                run_rope_case(9u, 1u, 0u, test_positions), run_rope_case(9u, 1u, 2u, test_positions));
            out_report->inline_rope_nax_skn_rel_l2 = std::max(
                run_rope_case(9u, 2u, 0u, test_positions), run_rope_case(9u, 2u, 2u, test_positions));
        }

        out_report->status = 0;
        return 0;
    }
}

int v41_p4_run_up2_p04_verify(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4Up2VerifyReport* out_report)
{
    if (!out_report) return -1;
    std::memset(out_report, 0, sizeof(*out_report));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { out_report->status = 1; return 1; }
        DenseMxfp8Dispatcher disp;
        std::string err_str;
        if (!disp.initialize(dev, abi_header_path, dispatch_header_path, metal_shader_path, &err_str)) {
            std::fprintf(stderr, "UP2-P4 verify init failed: %s\n", err_str.c_str());
            out_report->status = 2;
            return 2;
        }

        NSError* err = nil;
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&err];
        id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
        id<MTL4CommandAllocator> alloc4 = [dev newCommandAllocator];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];

        constexpr size_t kCanary = 65536u;
        constexpr uint32_t kCanaryVal = 0xDEADBEEFu;

        id<MTLBuffer> bX      = [dev newBufferWithLength:256ULL * 32768 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW      = [dev newBufferWithLength:32768ULL * 5120    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bW2     = [dev newBufferWithLength:32768ULL * 5120    options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS      = [dev newBufferWithLength:1024ULL * 160      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bS2     = [dev newBufferWithLength:1024ULL * 160      options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY      = [dev newBufferWithLength:kCanary * 2 + 256ULL * 32768 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPart   = [dev newBufferWithLength:4ULL * 256 * 32768 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bDone   = [dev newBufferWithLength:kP4DoneBankBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bScr    = [dev newBufferWithLength:kP4B1SuperOpScratchBytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bRope   = [dev newBufferWithLength:sizeof(V41InlineRopeParams) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPos    = [dev newBufferWithLength:256 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSlots  = [dev newBufferWithLength:256 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNorm   = [dev newBufferWithLength:5120 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNorm2  = [dev newBufferWithLength:5120 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQr     = [dev newBufferWithLength:1280 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bQrAq   = [dev newBufferWithLength:1280 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKvRaw  = [dev newBufferWithLength:512 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKvPack = [dev newBufferWithLength:528 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bWin    = [dev newBufferWithLength:40ULL * 2 * 128 * 528 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH4Old  = [dev newBufferWithLength:4ULL * 5120 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bH4New  = [dev newBufferWithLength:4ULL * 5120 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPreBf  = [dev newBufferWithLength:5120 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bMhcP   = [dev newBufferWithLength:16640 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPost   = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bComb   = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPre    = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIdxW   = [dev newBufferWithLength:512ULL * 5120 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIdxQ   = [dev newBufferWithLength:4096 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIdxWF  = [dev newBufferWithLength:32 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIdxK   = [dev newBufferWithLength:68 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCompF  = [dev newBufferWithLength:512 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCompL  = [dev newBufferWithLength:512 * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bCompP  = [dev newBufferWithLength:288 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bKvSlab = [dev newBufferWithLength:128ULL * 288 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIxSlab = [dev newBufferWithLength:128ULL * 68 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bPT     = [dev newBufferWithLength:4ULL * 2 * 16 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bSP     = [dev newBufferWithLength:sizeof(BatchedV41StatePool) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bTk     = [dev newBufferWithLength:kIdxTopK * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bBlk    = [dev newBufferWithLength:kCandTopKBlocks * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bArgs   = [dev newBufferWithLength:64 * 512 options:MTLResourceStorageModeShared];

        MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
        rsd.initialCapacity = 48;
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:rsd error:&err];
        NSArray<id<MTLBuffer>>* all_bufs = @[
            bX, bW, bW2, bS, bS2, bY, bPart, bDone, bScr, bRope, bPos, bSlots, bNorm, bNorm2,
            bQr, bQrAq, bKvRaw, bKvPack, bWin, bH4Old, bH4New, bPreBf, bMhcP, bPost, bComb, bPre,
            bIdxW, bIdxQ, bIdxWF, bIdxK, bCompF, bCompL, bCompP, bKvSlab, bIxSlab, bPT, bSP, bTk, bBlk, bArgs
        ];
        for (id<MTLBuffer> b in all_bufs) [rset addAllocation:b];
        [rset commit];
        [q4 addResidencySet:rset];

        auto arm = [&](size_t payload) {
            uint8_t* p = static_cast<uint8_t*>(bY.contents);
            for (size_t i = 0; i < kCanary / 4; ++i) reinterpret_cast<uint32_t*>(p)[i] = kCanaryVal;
            std::memset(p + kCanary, 0, payload);
            for (size_t i = 0; i < kCanary / 4; ++i) reinterpret_cast<uint32_t*>(p + kCanary + payload)[i] = kCanaryVal;
        };
        auto chk_oob = [&](size_t payload) -> uint32_t {
            const uint8_t* p = static_cast<const uint8_t*>(bY.contents);
            uint32_t bad = 0u;
            for (size_t i = 0; i < kCanary / 4; ++i) {
                if (reinterpret_cast<const uint32_t*>(p)[i] != kCanaryVal) bad++;
                if (reinterpret_cast<const uint32_t*>(p + kCanary + payload)[i] != kCanaryVal) bad++;
            }
            return bad;
        };
        auto chk_done_zero = [&]() -> uint32_t {
            const uint32_t* d = static_cast<const uint32_t*>(bDone.contents);
            uint32_t bad = 0u;
            for (size_t i = 0; i < kP4DoneBankBytes / 4; ++i) {
                if (d[i] != 0u) bad++;
            }
            return bad;
        };
        auto run_gpu = [&](auto&& fn) {
            [alloc4 reset];
            [cb4 beginCommandBufferWithAllocator:alloc4];
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            fn(enc);
            [enc endEncoding];
            [cb4 endCommandBuffer];
            commit_mtl4_and_wait_ms(q4, cb4);
        };

        XorShift32 rng(0xC0FFEE42u);
        auto fill_bf16 = [&](uint16_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rne((float(rng.next() & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f);
        };
        auto fill_fp8 = [&](uint8_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) { uint8_t v = uint8_t(rng.next() & 0xFFu); if ((v & 0x7Fu) == 0x7Fu) v = 0x38u; dst[i] = v; }
        };
        auto fill_sc = [&](uint8_t* dst, size_t n) {
            for (size_t i = 0; i < n; ++i) dst[i] = uint8_t(120u + (rng.next() % 11u));
        };
        auto ref_gemm_f64 = [&](const uint16_t* A, const uint8_t* W, const uint8_t* S,
                                uint32_t M, uint32_t N, uint32_t K, std::vector<double>& out,
                                uint32_t a_stride = 0u) {
            out.assign(size_t(M) * N, 0.0);
            const uint32_t astr = (a_stride > 0u) ? a_stride : K;
            const uint32_t k32 = K / 32u;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        bool isn = false;
                        const double wv = e4m3fn_to_f64(W[size_t(n) * K + k], isn);
                        const double sc = std::ldexp(1.0, int(S[size_t(n / 32u) * k32 + (k / 32u)]) - 127);
                        acc += double(bf16_to_f32(A[size_t(m) * astr + k])) * wv * sc;
                    }
                    out[size_t(m) * N + n] = acc;
                }
            }
        };
        auto rel_l2_bf16_f64 = [&](const uint16_t* got, const std::vector<double>& ref) -> double {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double d = double(bf16_to_f32(got[i])) - ref[i];
                num += d * d;
                den += ref[i] * ref[i];
            }
            return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
        };

        auto ref_swiglu_aq_f64 = [&](const uint16_t* A, const uint8_t* W1, const uint8_t* S1,
                                     const uint8_t* W3, const uint8_t* S3,
                                     uint32_t M, uint32_t N1, uint32_t K, float lim,
                                     std::vector<double>& out) {
            std::vector<double> g, u;
            ref_gemm_f64(A, W1, S1, M, N1, K, g);
            ref_gemm_f64(A, W3, S3, M, N1, K, u);
            out.assign(size_t(M) * N1, 0.0);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n0 = 0; n0 < N1; n0 += 32u) {
                    const uint32_t cnt = std::min(32u, N1 - n0);
                    float h32[32] = {};
                    float amax = 1e-4f;
                    for (uint32_t j = 0; j < cnt; ++j) {
                        const float gv = std::min(bf16_to_f32(f32_to_bf16_rne(float(g[size_t(m) * N1 + n0 + j]))), lim);
                        const float uv = std::clamp(bf16_to_f32(f32_to_bf16_rne(float(u[size_t(m) * N1 + n0 + j]))), -lim, lim);
                        h32[j] = bf16_to_f32(f32_to_bf16_rne((gv / (1.0f + std::exp(-gv))) * uv));
                        amax = std::max(amax, std::fabs(h32[j]));
                    }
                    const float sc = ref_act_scale(amax);
                    for (uint32_t j = 0; j < cnt; ++j) {
                        out[size_t(m) * N1 + n0 + j] = double(bf16_to_f32(ref_act_quant_bf16(h32[j], sc)));
                    }
                }
            }
        };
        auto ref_aq_rows_f64 = [&](const std::vector<double>& raw, uint32_t M, uint32_t N,
                                   std::vector<double>& out) {
            out.assign(size_t(M) * N, 0.0);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t n0 = 0; n0 < N; n0 += 32u) {
                    const uint32_t cnt = std::min(32u, N - n0);
                    float v32[32] = {};
                    float amax = 1e-4f;
                    for (uint32_t j = 0; j < cnt; ++j) {
                        v32[j] = bf16_to_f32(f32_to_bf16_rne(float(raw[size_t(m) * N + n0 + j])));
                        amax = std::max(amax, std::fabs(v32[j]));
                    }
                    const float sc = ref_act_scale(amax);
                    for (uint32_t j = 0; j < cnt; ++j) {
                        out[size_t(m) * N + n0 + j] = double(bf16_to_f32(ref_act_quant_bf16(v32[j], sc)));
                    }
                }
            }
        };
        auto rel_l2_slice = [&](const uint16_t* got, const std::vector<double>& ref,
                                size_t begin_idx, size_t end_idx) -> double {
            double num = 0.0, den = 0.0;
            for (size_t i = begin_idx; i < end_idx; ++i) {
                const double d = double(bf16_to_f32(got[i])) - ref[i];
                num += d * d;
                den += ref[i] * ref[i];
            }
            return (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
        };

        V41InlineRopeParams rp{};
        build_inline_rope_params(rp);
        std::memcpy(bRope.contents, &rp, sizeof(rp));
        std::memset(bDone.contents, 0, kP4DoneBankBytes);
        std::memset(bScr.contents, 0, kP4B1SuperOpScratchBytes);
        std::memset(bWin.contents, 0, 40ULL * 2 * 128 * 528);
        static_cast<uint16_t*>(bSlots.contents)[0] = 0u;
        for (uint32_t i = 0; i < 256; ++i) static_cast<int32_t*>(bPos.contents)[i] = int32_t(i + 5u);
        fill_bf16(static_cast<uint16_t*>(bX.contents), 256ULL * 8192);
        fill_fp8(static_cast<uint8_t*>(bW.contents), 32768ULL * 1280);
        fill_fp8(static_cast<uint8_t*>(bW2.contents), 4096ULL * 5120);
        fill_sc(static_cast<uint8_t*>(bS.contents), 1024ULL * 160);
        fill_sc(static_cast<uint8_t*>(bS2.contents), 1024ULL * 160);
        fill_bf16(static_cast<uint16_t*>(bNorm.contents), 5120);
        fill_bf16(static_cast<uint16_t*>(bNorm2.contents), 5120);
        fill_bf16(static_cast<uint16_t*>(bIdxW.contents), 512ULL * 5120);
        fill_bf16(static_cast<uint16_t*>(bH4Old.contents), 4ULL * 5120);
        for (int i = 0; i < 4; ++i) {
            static_cast<float*>(bPre.contents)[i] = 0.25f;
            static_cast<float*>(bPost.contents)[i] = 0.5f;
        }
        for (int i = 0; i < 16; ++i) static_cast<float*>(bComb.contents)[i] = (i % 5 == 0) ? 0.5f : 0.1f;

        // 1. BW-1 plain (3 consecutive launches testing entry-loaded local_sense!) + folded (bypass_idx & ap2/ap3!)
        {
            auto* sp = static_cast<BatchedV41StatePool*>(bSP.contents);
            std::memset(sp, 0, sizeof(*sp));
            sp->page_table_ptr = bPT.gpuAddress;
            sp->kv_page_slab_ptrs[0] = bKvSlab.gpuAddress;
            sp->idx_page_slab_ptrs[0] = bIxSlab.gpuAddress;
            sp->max_batch = 2u;
            sp->max_pages_per_seq = 16u;
            sp->kv_slab_shift = 17u; sp->kv_slab_mask = 0x1FFFFu;
            sp->idx_slab_shift = 18u; sp->idx_slab_mask = 0x3FFFFu;
            sp->n_kv_pages_cap = 1u; sp->n_idx_pages_cap = 1u;
            std::memset(bPT.contents, 0, 4ULL * 2 * 16 * 4);

            auto* soa = static_cast<P4SuperOpAttnArgs*>(bArgs.contents);
            std::memset(soa, 0, sizeof(*soa));
            soa->x_ptr = bX.gpuAddress;
            soa->wqa_w_ptr = bW.gpuAddress; soa->wqa_s_ptr = bS.gpuAddress;
            soa->wkv_w_ptr = bW2.gpuAddress; soa->wkv_s_ptr = bS2.gpuAddress;
            soa->wqb_w_ptr = bW.gpuAddress; soa->wqb_s_ptr = bS.gpuAddress;
            soa->q_nw_ptr = bNorm.gpuAddress; soa->kv_nw_ptr = bNorm2.gpuAddress;
            soa->qr_raw_ptr = bQr.gpuAddress; soa->kv_raw_ptr = bKvRaw.gpuAddress;
            soa->q_out_ptr = bY.gpuAddress + kCanary;
            soa->kv_pack_ptr = bKvPack.gpuAddress;
            soa->superop_scratch_ptr = bScr.gpuAddress;
            soa->cos_ptr = bRope.gpuAddress;
            soa->win_ring_ptr = bWin.gpuAddress;
            soa->active_slots_ptr = bSlots.gpuAddress;
            soa->qr_aq_ptr = bQrAq.gpuAddress;
            soa->pos_meta_ptr = bPos.gpuAddress;
            soa->layer_idx = 1u; soa->rope_pos_mode = kP4RopePosDirectArray;
            soa->rope_mode = kRopeModeInlineYarn; soa->max_slots = 2u; soa->win_size = 128u;
            soa->norm_eps = 1e-6f;
            for (uint32_t run = 0u; run < 3u; ++run) {
                arm(32768u * 2u);
                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_superop_attn_b1(enc, at, bArgs.gpuAddress, false, false);
                });
                out_report->oob_violations += chk_oob(32768u * 2u);
                out_report->bw1_plain_launches++;
            }

            // Real FP64 reference parity for BW-1 plain (kv_pack + Q[32768] w/ norm + aq + pre-RoPE bf16 + interleaved RoPE)
            {
                const uint32_t pos0 = uint32_t(static_cast<const int32_t*>(bPos.contents)[0]);
                const uint16_t* x0 = static_cast<const uint16_t*>(bX.contents);
                const uint8_t* wqa_w = static_cast<const uint8_t*>(bW.contents);
                const uint8_t* wqa_s = static_cast<const uint8_t*>(bS.contents);
                const uint8_t* wkv_w = static_cast<const uint8_t*>(bW2.contents);
                const uint8_t* wkv_s = static_cast<const uint8_t*>(bS2.contents);
                const uint16_t* q_nw = static_cast<const uint16_t*>(bNorm.contents);
                const uint16_t* kv_nw = static_cast<const uint16_t*>(bNorm2.contents);

                std::vector<double> qr_raw_ref, kv_raw_ref;
                ref_gemm_f64(x0, wqa_w, wqa_s, 1u, 1280u, 5120u, qr_raw_ref);
                ref_gemm_f64(x0, wkv_w, wkv_s, 1u, 512u, 5120u, kv_raw_ref);

                double kv_sq = 0.0;
                for (uint32_t i = 0; i < 512u; ++i) {
                    const double v = double(bf16_to_f32(f32_to_bf16_rne(float(kv_raw_ref[i]))));
                    kv_sq += v * v;
                }
                const float kv_inv = 1.0f / std::sqrt(float(kv_sq) / 512.0f + 1e-6f);
                std::vector<double> kv_ref(512u, 0.0);
                for (uint32_t i = 0; i < 512u; ++i) {
                    const float v = bf16_to_f32(f32_to_bf16_rne(float(kv_raw_ref[i])));
                    kv_ref[i] = double(bf16_to_f32(f32_to_bf16_rne(v * kv_inv * bf16_to_f32(kv_nw[i]))));
                }
                for (uint32_t p = 0; p < 32u; ++p) {
                    const float r0 = float(kv_ref[448u + 2u * p]);
                    const float r1 = float(kv_ref[448u + 2u * p + 1u]);
                    const float ang = float(pos0) * rp.inv_freq_10k[p];
                    const float cv = std::cos(ang), sv = std::sin(ang);
                    kv_ref[448u + 2u * p]      = double(bf16_to_f32(f32_to_bf16_rne(r0 * cv - r1 * sv)));
                    kv_ref[448u + 2u * p + 1u] = double(bf16_to_f32(f32_to_bf16_rne(r0 * sv + r1 * cv)));
                }
                const uint8_t* kvp = static_cast<const uint8_t*>(bKvPack.contents);
                double kv_num = 0.0, kv_den = 0.0;
                for (uint32_t g = 0; g < 512u; g += 32u) {
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(float(kv_ref[g + j])));
                    const float sc_ref = ref_act_scale(std::max(amax, 1e-4f));
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const uint32_t i = g + j;
                        const float clamped = std::clamp(float(kv_ref[i]) / sc_ref, -448.0f, 448.0f);
                        const double ref_q = double(ref_round_e4m3(clamped) * sc_ref);
                        bool isn = false;
                        const double qv = e4m3fn_to_f64(kvp[i], isn);
                        const double sc = std::ldexp(1.0, int(kvp[512u + (i / 32u)]) - 127);
                        const double d = (qv * sc) - ref_q;
                        kv_num += d * d;
                        kv_den += ref_q * ref_q;
                    }
                }
                out_report->bw1_plain_kv_rel_l2 = (kv_den > 0.0) ? std::sqrt(kv_num / kv_den) : std::sqrt(kv_num);

                double q_sq = 0.0;
                for (uint32_t i = 0; i < 1280u; ++i) {
                    const double v = double(bf16_to_f32(f32_to_bf16_rne(float(qr_raw_ref[i]))));
                    q_sq += v * v;
                }
                const float q_inv = 1.0f / std::sqrt(float(q_sq) / 1280.0f + 1e-6f);
                std::vector<uint16_t> qr_aq_ref(1280u, 0u);
                for (uint32_t g = 0; g < 1280u; g += 32u) {
                    float v32[32] = {};
                    float amax = 1e-4f;
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const float rv = bf16_to_f32(f32_to_bf16_rne(float(qr_raw_ref[g + j])));
                        v32[j] = bf16_to_f32(f32_to_bf16_rne(rv * q_inv * bf16_to_f32(q_nw[g + j])));
                        amax = std::max(amax, std::fabs(v32[j]));
                    }
                    const float sc = ref_act_scale(amax);
                    for (uint32_t j = 0; j < 32u; ++j) qr_aq_ref[g + j] = ref_act_quant_bf16(v32[j], sc);
                }
                std::vector<double> q_ref;
                ref_gemm_f64(qr_aq_ref.data(), wqa_w, wqa_s, 1u, 32768u, 1280u, q_ref);
                for (uint32_t h = 0; h < 64u; ++h) {
                    for (uint32_t p = 0; p < 32u; ++p) {
                        const size_t i0 = size_t(h) * 512u + 448u + 2u * p;
                        const float a = bf16_to_f32(f32_to_bf16_rne(float(q_ref[i0])));
                        const float b = bf16_to_f32(f32_to_bf16_rne(float(q_ref[i0 + 1u])));
                        const float ang = float(pos0) * rp.inv_freq_10k[p];
                        const float cv = std::cos(ang), sv = std::sin(ang);
                        q_ref[i0]      = double(bf16_to_f32(f32_to_bf16_rne(a * cv - b * sv)));
                        q_ref[i0 + 1u] = double(bf16_to_f32(f32_to_bf16_rne(a * sv + b * cv)));
                    }
                }
                out_report->bw1_plain_q_rel_l2 = rel_l2_bf16_f64(
                    reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), q_ref);
            }

            // Folded Wave 2a with bypass_idx=1: idx_q & idx_w_f32 sentinels MUST remain untouched (FIXABLE-6!)
            std::memset(bIdxQ.contents, 0xA5, 4096 * 2);
            std::memset(bIdxWF.contents, 0x5A, 32 * 4);
            soa->x_cur_ptr = bX.gpuAddress;
            soa->idx_wqb_w_ptr = bW.gpuAddress; soa->idx_wqb_s_ptr = bS.gpuAddress;
            soa->idx_wp_w_ptr = bIdxW.gpuAddress;
            soa->idx_q_ptr = bIdxQ.gpuAddress; soa->idx_w_f32_ptr = bIdxWF.gpuAddress;
            soa->idx_topk_ptr = bTk.gpuAddress; soa->idx_blocks_ptr = bBlk.gpuAddress;
            soa->c_len_hint = 12u; soa->idx_w_scale = 1.0f / 64.0f;
            soa->fold_flags = kP4FoldHasIdx | kP4FoldBypassIdx | kP4FoldIsCandSrc;
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_superop_attn_b1(enc, at, bArgs.gpuAddress, true, false);
            });
            for (size_t i = 0; i < 4096 * 2; ++i) {
                if (static_cast<const uint8_t*>(bIdxQ.contents)[i] != 0xA5) out_report->bw1_bypass_wasted_writes++;
            }
            for (size_t i = 0; i < 32 * 4; ++i) {
                if (static_cast<const uint8_t*>(bIdxWF.contents)[i] != 0x5A) out_report->bw1_bypass_wasted_writes++;
            }

            // Folded Wave 2b (ratio=1, comp_emit=1): ap2 288 B & ap3 68 B MUST match staging buffers byte-for-byte (FIXABLE-1!)
            std::memset(bCompP.contents, 0, 288);
            std::memset(bIdxK.contents, 0, 68);
            std::memset(bKvSlab.contents, 0, 128ULL * 288);
            std::memset(bIxSlab.contents, 0, 128ULL * 68);
            soa->state_pool_ptr = bSP.gpuAddress;
            soa->comp_wkv_w_ptr = bIdxW.gpuAddress; soa->comp_norm_w_ptr = bNorm.gpuAddress;
            soa->comp_kv_f32_ptr = bCompF.gpuAddress; soa->comp_latent_bf_ptr = bCompL.gpuAddress;
            soa->comp_packed_288_ptr = bCompP.gpuAddress;
            soa->idx_wk_w_ptr = bIdxW.gpuAddress; soa->idx_k_norm_w_ptr = bNorm.gpuAddress;
            soa->idx_k_packed_68_ptr = bIdxK.gpuAddress;
            soa->ratio = 1u; soa->kv_src_idx = 0u;
            soa->fold_flags = kP4FoldHasKv | kP4FoldCompEmit | kP4FoldHasIdxWk;
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_superop_attn_b1(enc, at, bArgs.gpuAddress, true, false);
            });
            const uint32_t pos0 = uint32_t(static_cast<const int32_t*>(bPos.contents)[0]);
            const uint8_t* kv_pg = static_cast<const uint8_t*>(bKvSlab.contents) + size_t(pos0) * 288u;
            const uint8_t* ix_pg = static_cast<const uint8_t*>(bIxSlab.contents) + size_t(pos0) * 68u;
            uint32_t comp_nz = 0u, idxk_nz = 0u;
            for (size_t i = 0; i < 288; ++i) {
                const uint8_t sv = static_cast<const uint8_t*>(bCompP.contents)[i];
                if (sv != 0u) comp_nz++;
                if (kv_pg[i] != sv) out_report->bw1_ap2_bytes_mismatched++;
            }
            for (size_t i = 0; i < 68; ++i) {
                const uint8_t sv = static_cast<const uint8_t*>(bIdxK.contents)[i];
                if (sv != 0u) idxk_nz++;
                if (ix_pg[i] != sv) out_report->bw1_ap3_bytes_mismatched++;
            }
            if (comp_nz == 0u) out_report->bw1_ap2_bytes_mismatched += 288u;
            if (idxk_nz == 0u) out_report->bw1_ap3_bytes_mismatched += 68u;
        }

        // 2. BW-3: wo_b + hc_post_attn + partial_hsq[320] + 20-TG norm_from_pre_hsq (FP64 ref parity!)
        {
            std::memset(bMhcP.contents, 0, 16640);
            auto* whp = static_cast<P4WoBHcPostArgs*>(bArgs.contents);
            std::memset(whp, 0, sizeof(*whp));
            whp->x_ptr = bX.gpuAddress; whp->w_ptr = bW.gpuAddress; whp->s2d_ptr = bS.gpuAddress;
            whp->h_old_ptr = bH4Old.gpuAddress; whp->post_ptr = bPost.gpuAddress;
            whp->comb_ptr = bComb.gpuAddress; whp->pre_ptr = bPre.gpuAddress;
            whp->h_new_ptr = bH4New.gpuAddress; whp->pre_bf_ptr = bPreBf.gpuAddress;
            whp->mhc_partial_ptr = bMhcP.gpuAddress;
            whp->N = 5120u; whp->K = 512u; whp->K32 = 16u; whp->K_u2 = 64u;
            auto* na = reinterpret_cast<P4MhcNormPreHsqArgs*>(static_cast<uint8_t*>(bArgs.contents) + 256);
            std::memset(na, 0, sizeof(*na));
            na->pre_bf_ptr = bPreBf.gpuAddress; na->norm_w_ptr = bNorm.gpuAddress;
            na->mhc_partial_ptr = bMhcP.gpuAddress; na->x_out_ptr = bY.gpuAddress + kCanary;
            na->xq_out_ptr = bY.gpuAddress + kCanary + 5120u * 2u;
            na->d_dim = 5120u; na->n_hsq = 320u; na->gen = 1u; na->norm_eps = 1e-6f;
            arm(5120u * 4u);
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_wob_hcpost_b1(enc, at, 5120u, bArgs.gpuAddress, false);
                [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice];
                disp.encode_mhc_b1_norm_from_pre_hsq(enc, at, bArgs.gpuAddress + 256);
            });
            out_report->oob_violations += chk_oob(5120u * 4u);

            std::vector<double> sub_ref;
            ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                         static_cast<const uint8_t*>(bS.contents), 1u, 5120u, 512u, sub_ref);
            const uint16_t* h_old = static_cast<const uint16_t*>(bH4Old.contents);
            const float* post = static_cast<const float*>(bPost.contents);
            const float* comb = static_cast<const float*>(bComb.contents);
            const float* pre = static_cast<const float*>(bPre.contents);
            const uint16_t* nw = static_cast<const uint16_t*>(bNorm.contents);
            std::vector<double> hnew_ref(4ULL * 5120u, 0.0);
            std::vector<float> pre_ref(5120u, 0.0f);
            double hsq_tot = 0.0, psq_tot = 0.0;
            for (uint32_t c = 0; c < 5120u; ++c) {
                const float sub_v = bf16_to_f32(f32_to_bf16_rne(float(sub_ref[c])));
                const float ho0 = bf16_to_f32(h_old[0u * 5120u + c]);
                const float ho1 = bf16_to_f32(h_old[1u * 5120u + c]);
                const float ho2 = bf16_to_f32(h_old[2u * 5120u + c]);
                const float ho3 = bf16_to_f32(h_old[3u * 5120u + c]);
                float pre_acc = 0.0f;
                for (uint32_t s = 0; s < 4u; ++s) {
                    const float c_dot = comb[s * 4u + 0u] * ho0 + comb[s * 4u + 1u] * ho1
                                      + comb[s * 4u + 2u] * ho2 + comb[s * 4u + 3u] * ho3;
                    const float hn = bf16_to_f32(f32_to_bf16_rne(post[s] * sub_v + c_dot));
                    hnew_ref[size_t(s) * 5120u + c] = double(hn);
                    hsq_tot += double(hn) * double(hn);
                    pre_acc += pre[s] * hn;
                }
                pre_ref[c] = bf16_to_f32(f32_to_bf16_rne(pre_acc));
                psq_tot += double(pre_ref[c]) * double(pre_ref[c]);
            }
            out_report->bw3_hnew_rel_l2 = rel_l2_bf16_f64(static_cast<const uint16_t*>(bH4New.contents), hnew_ref);
            const float inv_p = 1.0f / std::sqrt(float(psq_tot) / 5120.0f + 1e-6f);
            const float ref_inv_h = 1.0f / std::sqrt(float(hsq_tot) / 20480.0f + 1e-6f);
            std::vector<double> x_ref(5120u, 0.0);
            for (uint32_t c = 0; c < 5120u; ++c) {
                x_ref[c] = double(bf16_to_f32(f32_to_bf16_rne(pre_ref[c] * inv_p * bf16_to_f32(nw[c]))));
            }
            out_report->bw3_x_rel_l2 = rel_l2_bf16_f64(
                reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), x_ref);
            const float inv_h = static_cast<const float*>(bMhcP.contents)[257];
            if (!std::isfinite(inv_h) || inv_h <= 0.0f ||
                std::fabs(inv_h - ref_inv_h) > 1e-3f * ref_inv_h) {
                out_report->bw3_x_rel_l2 = std::max(out_report->bw3_x_rel_l2, 1.0);
            }
        }

        // 3. BW-5: M=3 c256_bn + M=4 fused (woa_aq, swiglu_aq, wqb_rope) — all FP64 verified!
        {
            const uint32_t N = 256u, K = 512u;
            auto* va = static_cast<P4DenseGemvArgs*>(bArgs.contents);
            std::memset(va, 0, sizeof(*va));
            va->x_ptr = bX.gpuAddress; va->w_ptr = bW.gpuAddress; va->s2d_ptr = bS.gpuAddress;
            va->w2_ptr = bW2.gpuAddress; va->s2d_2_ptr = bS2.gpuAddress;
            va->y_ptr = bY.gpuAddress + kCanary; va->cos_ptr = bRope.gpuAddress;
            va->pos_meta_ptr = bPos.gpuAddress; va->rope_pos_mode = kP4RopePosDirectArray;
            va->rope_mode = kRopeModeInlineYarn; va->swiglu_limit = 10.0f; va->layer_idx = 0u;
            va->B = 3u; va->N = N; va->N1 = N; va->K = K; va->K_u4 = K / 16u; va->K32 = K / 32u;
            arm(3u * N * 2u);
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_gemv_b1to3(enc, at, DenseOpKind::kGenericDense, 3u, N, K, bArgs.gpuAddress, kP4FmtE4M3Fn, false);
            });
            out_report->oob_violations += chk_oob(3u * N * 2u);
            std::vector<double> ref;
            ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                         static_cast<const uint8_t*>(bS.contents), 3u, N, K, ref);
            out_report->bw5_c256_m3_rel_l2 = rel_l2_bf16_f64(
                reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), ref);

            va->B = 4u;
            // M=4 wo_a + act_quant (strided 32768-bf16 rows)
            arm(4u * N * 2u);
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_gemv_b4(enc, at, DenseOpKind::kWoAActQuant, N, K, bArgs.gpuAddress, false);
            });
            out_report->oob_violations += chk_oob(4u * N * 2u);
            {
                std::vector<double> raw_ref, aq_ref;
                ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                             static_cast<const uint8_t*>(bS.contents), 4u, N, K, raw_ref, 32768u);
                ref_aq_rows_f64(raw_ref, 4u, N, aq_ref);
                out_report->bw5_b4_woa_rel_l2 = rel_l2_bf16_f64(
                    reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), aq_ref);
            }

            // M=4 shared_w13 + SwiGLU + act_quant
            arm(4u * N * 2u);
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_gemv_b4(enc, at, DenseOpKind::kSharedW13SwiGLU, N, K, bArgs.gpuAddress, false);
            });
            out_report->oob_violations += chk_oob(4u * N * 2u);
            {
                std::vector<double> sw_ref;
                ref_swiglu_aq_f64(static_cast<const uint16_t*>(bX.contents),
                                  static_cast<const uint8_t*>(bW.contents), static_cast<const uint8_t*>(bS.contents),
                                  static_cast<const uint8_t*>(bW2.contents), static_cast<const uint8_t*>(bS2.contents),
                                  4u, N, K, 10.0f, sw_ref);
                out_report->bw5_b4_swiglu_rel_l2 = rel_l2_bf16_f64(
                    reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), sw_ref);
            }

            // M=4 wq_b + pre-RoPE bf16 + interleaved RoPE (N=512 exercises head dims 448..511!)
            const uint32_t N_q = 512u;
            va->N = N_q; va->N1 = N_q;
            arm(4u * N_q * 2u);
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_gemv_b4(enc, at, DenseOpKind::kWqBRope, N_q, K, bArgs.gpuAddress, false);
            });
            out_report->oob_violations += chk_oob(4u * N_q * 2u);
            {
                std::vector<double> qr_ref;
                ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                             static_cast<const uint8_t*>(bS.contents), 4u, N_q, K, qr_ref);
                for (uint32_t m = 0; m < 4u; ++m) {
                    const float pm = float(static_cast<const int32_t*>(bPos.contents)[m]);
                    for (uint32_t p = 0; p < 32u; ++p) {
                        const size_t i0 = size_t(m) * N_q + 448u + 2u * p;
                        const float a = bf16_to_f32(f32_to_bf16_rne(float(qr_ref[i0])));
                        const float b = bf16_to_f32(f32_to_bf16_rne(float(qr_ref[i0 + 1u])));
                        const float ang = pm * rp.inv_freq_10k[p];
                        const float cv = std::cos(ang), sv = std::sin(ang);
                        qr_ref[i0]      = double(bf16_to_f32(f32_to_bf16_rne(a * cv - b * sv)));
                        qr_ref[i0 + 1u] = double(bf16_to_f32(f32_to_bf16_rne(a * sv + b * cv)));
                    }
                }
                out_report->bw5_b4_wqb_rel_l2 = rel_l2_bf16_f64(
                    reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), qr_ref);
            }
        }

        // 4. WbTg16K across BM={32,48,64,72,96,128} (RF & LF), non-multiple M, done_ptr==0 post-check!
        {
            const struct { uint32_t M, bm; bool lf; } wb_cases[] = {
                {37u, 32u, false}, {37u, 32u, true}, {53u, 48u, false},
                {73u, 64u, false}, {73u, 64u, true}, {75u, 72u, false},
                {100u, 96u, false}, {137u, 128u, false}, {137u, 128u, true},
            };
            const uint32_t N = 128u, K = 512u;
            for (const auto& tc : wb_cases) {
                std::memset(bDone.contents, 0, kP4DoneBankBytes);
                DenseRegimePlan plan{};
                plan.regime = DenseRegime::kComputeNaxB4to256;
                plan.bm = tc.bm; plan.sk = 2u; plan.rows_per_tg = 64u;
                plan.tg_threads = (tc.bm >= 72u) ? 256u : 128u;
                plan.swizzle_g = kP4SwizzleG4;
                plan.load_first = tc.lf; plan.use_wb_16k = true;
                auto* ga = static_cast<P4DenseGemmArgs*>(bArgs.contents);
                std::memset(ga, 0, sizeof(*ga));
                ga->a_ptr = bX.gpuAddress; ga->b_ptr = bW.gpuAddress; ga->bs2d_ptr = bS.gpuAddress;
                ga->c_ptr = bY.gpuAddress + kCanary; ga->part_ptr = bPart.gpuAddress;
                ga->done_ptr = bDone.gpuAddress;
                ga->M = tc.M; ga->N = N; ga->N1 = N; ga->K = K;
                ga->SK = 2u; ga->K_chunk = K / 2u; ga->swizzle_g = kP4SwizzleG4;
                arm(size_t(tc.M) * N * 2u);
                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_nax_gemm(enc, at, DenseOpKind::kGenericDense, tc.M, N, K, bArgs.gpuAddress, &plan, false);
                });
                out_report->oob_violations += chk_oob(size_t(tc.M) * N * 2u);
                out_report->done_nonzero_violations += chk_done_zero();
                std::vector<double> ref;
                ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                             static_cast<const uint8_t*>(bS.contents), tc.M, N, K, ref);
                out_report->wb16k_max_rel_l2 = std::max(
                    out_report->wb16k_max_rel_l2,
                    rel_l2_bf16_f64(reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), ref));
                out_report->wb16k_cases_tested++;
            }
        }

        // 5. FIXABLE-2 regression test: kSharedW13SwiGLU M=37 (BM=48, SK=4) MUST match FP64 on rows 32..36!
        {
            const uint32_t M = 37u, N1 = 64u, K = 512u;
            std::memset(bDone.contents, 0, kP4DoneBankBytes);
            const DenseRegimePlan plan = select_dense_regime(DenseOpKind::kSharedW13SwiGLU, M, N1, K);
            auto* ga = static_cast<P4DenseGemmArgs*>(bArgs.contents);
            std::memset(ga, 0, sizeof(*ga));
            ga->a_ptr = bX.gpuAddress; ga->b_ptr = bW.gpuAddress; ga->bs2d_ptr = bS.gpuAddress;
            ga->b2_ptr = bW2.gpuAddress; ga->bs2d_2_ptr = bS2.gpuAddress;
            ga->c_ptr = bY.gpuAddress + kCanary; ga->part_ptr = bPart.gpuAddress;
            ga->done_ptr = bDone.gpuAddress;
            ga->M = M; ga->N = N1; ga->N1 = N1; ga->K = K;
            ga->SK = plan.sk; ga->K_chunk = K / plan.sk; ga->swizzle_g = plan.swizzle_g; ga->swiglu_limit = 10.0f;
            arm(size_t(M) * N1 * 2u);
            run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                disp.encode_nax_gemm(enc, at, DenseOpKind::kSharedW13SwiGLU, M, N1, K, bArgs.gpuAddress, &plan, false);
            });
            out_report->oob_violations += chk_oob(size_t(M) * N1 * 2u);
            out_report->done_nonzero_violations += chk_done_zero();
            std::vector<double> sw_ref;
            ref_swiglu_aq_f64(static_cast<const uint16_t*>(bX.contents),
                              static_cast<const uint8_t*>(bW.contents), static_cast<const uint8_t*>(bS.contents),
                              static_cast<const uint8_t*>(bW2.contents), static_cast<const uint8_t*>(bS2.contents),
                              M, N1, K, 10.0f, sw_ref);
            const uint16_t* got = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary);
            out_report->swiglu_m37_tail_rel_l2 = rel_l2_slice(got, sw_ref, size_t(32u) * N1, size_t(M) * N1);
        }

        // 6. BM={24,72,96} & ALL 4 8-SG reducers (M=64, BM=32, SK=4)
        {
            const uint32_t K = 512u;
            const struct { DenseOpKind op; uint32_t M, N, bm, sk; } cases[] = {
                {DenseOpKind::kGenericDense,    23u, 128u, 24u, 2u},
                {DenseOpKind::kGenericDense,    72u, 128u, 72u, 4u},
                {DenseOpKind::kGenericDense,    96u, 128u, 96u, 4u},
                {DenseOpKind::kGenericDense,    64u, 128u, 32u, 4u},
                {DenseOpKind::kWqBRope,         64u, 512u, 32u, 4u},
                {DenseOpKind::kWoAActQuant,     64u,  64u, 32u, 4u},
                {DenseOpKind::kSharedW13SwiGLU, 64u,  64u, 32u, 4u},
            };
            for (const auto& tc : cases) {
                DenseRegimePlan plan{};
                plan.regime = DenseRegime::kComputeNaxB4to256;
                plan.bm = tc.bm; plan.sk = tc.sk; plan.rows_per_tg = 64u;
                plan.tg_threads = (tc.bm >= 72u) ? 256u : 128u;
                plan.swizzle_g = kP4SwizzleG4;
                auto* ga = static_cast<P4DenseGemmArgs*>(bArgs.contents);
                std::memset(ga, 0, sizeof(*ga));
                ga->a_ptr = bX.gpuAddress; ga->b_ptr = bW.gpuAddress; ga->bs2d_ptr = bS.gpuAddress;
                ga->b2_ptr = bW2.gpuAddress; ga->bs2d_2_ptr = bS2.gpuAddress;
                ga->c_ptr = bY.gpuAddress + kCanary; ga->part_ptr = bPart.gpuAddress;
                ga->cos_ptr = bRope.gpuAddress; ga->pos_meta_ptr = bPos.gpuAddress;
                ga->rope_pos_mode = kP4RopePosDirectArray; ga->rope_mode = kRopeModeInlineYarn;
                ga->layer_idx = 0u; ga->swiglu_limit = 10.0f;
                ga->M = tc.M; ga->N = tc.N; ga->N1 = tc.N; ga->K = K;
                ga->SK = tc.sk; ga->K_chunk = K / tc.sk; ga->swizzle_g = kP4SwizzleG4;
                arm(size_t(tc.M) * tc.N * 2u);
                run_gpu([&](id<MTL4ComputeCommandEncoder> enc) {
                    disp.encode_nax_gemm(enc, at, tc.op, tc.M, tc.N, K, bArgs.gpuAddress, &plan, false);
                });
                out_report->oob_violations += chk_oob(size_t(tc.M) * tc.N * 2u);
                std::vector<double> ref;
                if (tc.op == DenseOpKind::kSharedW13SwiGLU) {
                    ref_swiglu_aq_f64(static_cast<const uint16_t*>(bX.contents),
                                      static_cast<const uint8_t*>(bW.contents), static_cast<const uint8_t*>(bS.contents),
                                      static_cast<const uint8_t*>(bW2.contents), static_cast<const uint8_t*>(bS2.contents),
                                      tc.M, tc.N, K, 10.0f, ref);
                } else if (tc.op == DenseOpKind::kWoAActQuant) {
                    std::vector<double> raw;
                    ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                                 static_cast<const uint8_t*>(bS.contents), tc.M, tc.N, K, raw, 32768u);
                    ref_aq_rows_f64(raw, tc.M, tc.N, ref);
                } else {
                    ref_gemm_f64(static_cast<const uint16_t*>(bX.contents), static_cast<const uint8_t*>(bW.contents),
                                 static_cast<const uint8_t*>(bS.contents), tc.M, tc.N, K, ref);
                    if (tc.op == DenseOpKind::kWqBRope) {
                        for (uint32_t m = 0; m < tc.M; ++m) {
                            const float pm = float(static_cast<const int32_t*>(bPos.contents)[m]);
                            for (uint32_t p = 0; p < 32u; ++p) {
                                const size_t i0 = size_t(m) * tc.N + 448u + 2u * p;
                                const float a = bf16_to_f32(f32_to_bf16_rne(float(ref[i0])));
                                const float b = bf16_to_f32(f32_to_bf16_rne(float(ref[i0 + 1u])));
                                const float ang = pm * rp.inv_freq_10k[p];
                                const float cv = std::cos(ang), sv = std::sin(ang);
                                ref[i0]      = double(bf16_to_f32(f32_to_bf16_rne(a * cv - b * sv)));
                                ref[i0 + 1u] = double(bf16_to_f32(f32_to_bf16_rne(a * sv + b * cv)));
                            }
                        }
                    }
                }
                const double rl2 = rel_l2_bf16_f64(
                    reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(bY.contents) + kCanary), ref);
                if (tc.bm == 32u) out_report->red8sg_max_rel_l2 = std::max(out_report->red8sg_max_rel_l2, rl2);
                else              out_report->bm24_72_96_max_rel_l2 = std::max(out_report->bm24_72_96_max_rel_l2, rl2);
            }
        }

        const bool ok =
            out_report->oob_violations == 0u &&
            out_report->done_nonzero_violations == 0u &&
            out_report->bw1_plain_launches == 3u &&
            out_report->bw1_plain_q_rel_l2 < 1e-2 &&
            out_report->bw1_plain_kv_rel_l2 < 2e-2 &&
            out_report->bw1_bypass_wasted_writes == 0u &&
            out_report->bw1_ap2_bytes_mismatched == 0u &&
            out_report->bw1_ap3_bytes_mismatched == 0u &&
            out_report->bw3_hnew_rel_l2 < 1e-2 &&
            out_report->bw3_x_rel_l2 < 1e-2 &&
            out_report->bw5_c256_m3_rel_l2 < 1e-2 &&
            out_report->bw5_b4_woa_rel_l2 < 1e-2 &&
            out_report->bw5_b4_swiglu_rel_l2 < 1e-2 &&
            out_report->bw5_b4_wqb_rel_l2 < 1e-2 &&
            out_report->wb16k_cases_tested == 9u &&
            out_report->wb16k_max_rel_l2 < 1e-2 &&
            out_report->swiglu_m37_tail_rel_l2 < 1e-2 &&
            out_report->bm24_72_96_max_rel_l2 < 1e-2 &&
            out_report->red8sg_max_rel_l2 < 1e-2;
        out_report->status = ok ? 0 : 10;
        [q4 removeResidencySet:rset];
        return out_report->status;
    }
}

int v41_p4_run_e3m3_decode_audit(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    uint32_t unpack_mode,
    uint16_t* out_bf16_65536)
{
    @autoreleasepool {
        if (!out_bf16_65536) return -1;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -2;
        std::string combined_src, err_str;
        if (!assemble_metal41_source(abi_header_path, dispatch_header_path, metal_shader_path, combined_src, &err_str)) {
            return -3;
        }
        NSError* err = nil;
        MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:cdesc error:&err];
        if (!compiler) return -4;
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = [NSString stringWithUTF8String:combined_src.c_str()];
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) return -5;

        MTLFunctionConstantValues* fc = [MTLFunctionConstantValues new];
        const bool check_nan = false;
        const bool fast_sc_10_to_246 = false;
        const uint32_t dual_mask = 3u;
        [fc setConstantValue:&check_nan type:MTLDataTypeBool atIndex:0];
        [fc setConstantValue:&unpack_mode type:MTLDataTypeUInt atIndex:1];
        [fc setConstantValue:&dual_mask type:MTLDataTypeUInt atIndex:2];
        [fc setConstantValue:&fast_sc_10_to_246 type:MTLDataTypeBool atIndex:6];

        MTL4LibraryFunctionDescriptor* base_fd = [MTL4LibraryFunctionDescriptor new];
        base_fd.library = lib;
        base_fd.name = @"k_p4_e3m3_audit_all_pairs";
        MTL4SpecializedFunctionDescriptor* spec_fd = [MTL4SpecializedFunctionDescriptor new];
        spec_fd.functionDescriptor = base_fd;
        spec_fd.constantValues = fc;
        MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = spec_fd;
        id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                      compilerTaskOptions:nil
                                                                                    error:&err];
        if (!pso) return -6;

        id<MTLBuffer> out_buf = [dev newBufferWithLength:65536u * sizeof(uint16_t)
                                                 options:MTLResourceStorageModeShared];
        id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:alloc];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 4;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        [at setAddress:out_buf.gpuAddress atIndex:0];
        id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setArgumentTable:at];
        [enc setComputePipelineState:pso];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb endCommandBuffer];
        id<MTL4CommandBuffer> cbs[1] = {cb};
        [q commit:cbs count:1];
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        [q signalEvent:ev value:1];
        if (![ev waitUntilSignaledValue:1 timeoutMS:10000]) return -7;
        std::memcpy(out_bf16_65536, out_buf.contents, 65536u * sizeof(uint16_t));
        return 0;
    }
}

int v41_p4_run_e2m3_decode_audit(
    const char* abi_header_path,
    const char* dispatch_header_path,
    const char* metal_shader_path,
    V41P4E2M3DecodeAuditResult* out_result)
{
    if (!out_result) return -1;
    std::memset(out_result, 0, sizeof(*out_result));
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { out_result->status = -2; return -2; }
        std::string src;
        if (!assemble_metal41_source(abi_header_path, dispatch_header_path, metal_shader_path, src, nullptr)) {
            out_result->status = -3; return -3;
        }
        NSError* err = nil;
        id<MTL4Compiler> compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        MTLCompileOptions* opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeSafe;
        MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
        ldesc.source = [NSString stringWithUTF8String:src.c_str()];
        ldesc.options = opts;
        id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:ldesc error:&err];
        if (!lib) { out_result->status = -4; return -4; }

        constexpr uint32_t kPairs = 16384u; // 64 codes x 256 scales
        id<MTLBuffer> bZero = [dev newBufferWithLength:kPairs * 2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bNz   = [dev newBufferWithLength:kPairs * 2u options:MTLResourceStorageModeShared];
        id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
        id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
        id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
        MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 2;
        id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
        id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        [rset addAllocation:bZero];
        [rset addAllocation:bNz];
        [rset commit];
        [q4 addResidencySet:rset];

        auto e2m3_ref_f64 = [](uint32_t c, bool nz) -> double {
            const double sign = (c & 32u) ? -1.0 : 1.0;
            const uint32_t e = (c >> 3) & 3u;
            const uint32_t m = c & 7u;
            if (e == 0u) return sign * ((nz && m == 0u) ? 0.03125 : (double(m) * 0.125));
            return sign * (1.0 + double(m) * 0.125) * std::ldexp(1.0, int(e) - 1);
        };
        auto f64_to_bf16_u16 = [](double v) -> uint16_t {
            const float f = float(v);
            return f32_to_bf16_rne(f);
        };

        uint32_t qnan_errors_sc255 = 0u;
        uint64_t ev_val = 0ULL;
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        for (bool reuse_s_orig : {false, true}) {
            MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
            [fcv setConstantValue:&reuse_s_orig type:MTLDataTypeBool atIndex:5];
            MTL4LibraryFunctionDescriptor* fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = lib;
            fd.name = @"k_p4_audit_all_e2m3_pairs";
            MTL4SpecializedFunctionDescriptor* sfd = [MTL4SpecializedFunctionDescriptor new];
            sfd.functionDescriptor = fd;
            sfd.constantValues = fcv;
            MTL4ComputePipelineDescriptor* pd = [MTL4ComputePipelineDescriptor new];
            pd.computeFunctionDescriptor = sfd;
            pd.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
            id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                          compilerTaskOptions:nil
                                                                                        error:&err];
            if (!pso) { [q4 removeResidencySet:rset]; out_result->status = -5; return -5; }

            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [at setAddress:bZero.gpuAddress atIndex:0];
            [at setAddress:bNz.gpuAddress atIndex:1];
            [enc setArgumentTable:at];
            [enc setComputePipelineState:pso];
            [enc dispatchThreadgroups:MTLSizeMake(kPairs / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb endCommandBuffer];

            id<MTL4CommandBuffer> cbs[1] = {cb};
            [q4 commit:cbs count:1];
            ev_val += 1ULL;
            [q4 signalEvent:ev value:ev_val];
            [ev waitUntilSignaledValue:ev_val timeoutMS:10000];

            const auto* got_z = static_cast<const uint16_t*>(bZero.contents);
            const auto* got_n = static_cast<const uint16_t*>(bNz.contents);
            for (uint32_t sc = 0u; sc < 256u; ++sc) {
                if (sc == 255u) {
                    for (uint32_t c = 0u; c < 64u; ++c) {
                        const uint32_t idx = (sc << 6) | c;
                        out_result->pairs_tested += 1u;
                        if (got_z[idx] != 0x7FC0u || got_n[idx] != 0x7FC0u) qnan_errors_sc255 += 1u;
                    }
                    continue;
                }
                const int sc_eff = reuse_s_orig ? int(sc) + 6 : int(sc);
                const double scale = std::ldexp(1.0, sc_eff - 127);
                for (uint32_t c = 0u; c < 64u; ++c) {
                    const uint32_t idx = (sc << 6) | c;
                    out_result->pairs_tested += 1u;
                    const double rz = e2m3_ref_f64(c, false) * scale;
                    const double rn = e2m3_ref_f64(c, true) * scale;
                    const uint16_t exp_z = f64_to_bf16_u16(rz);
                    const uint16_t exp_n = f64_to_bf16_u16(rn);
                    const bool h2_win = (sc_eff >= 113 && sc_eff <= 128);

                    if (got_z[idx] != exp_z) {
                        out_result->zero_mismatches_all_0_254 += 1u;
                        if (h2_win) out_result->zero_mismatches_h2_113_128 += 1u;
                        if (sc_eff >= 241 &&
                            ((((got_z[idx] & 0x7F80u) == 0x7F80u) && ((exp_z & 0x7F80u) != 0x7F80u)) ||
                             ((got_z[idx] & 0x8000u) != (exp_z & 0x8000u)))) {
                            out_result->inf_or_sign_wrap_errors += 1u;
                        }
                        if (sc_eff == 0 && ((got_z[idx] & 0x7FFFu) == 0u) && ((exp_z & 0x7FFFu) != 0u)) {
                            out_result->ftz_errors_sc0 += 1u;
                        }
                    }
                    if (got_n[idx] != exp_n) {
                        out_result->nz_mismatches_all_0_254 += 1u;
                        if (h2_win) out_result->nz_mismatches_h2_113_128 += 1u;
                        if (sc_eff >= 241 &&
                            ((((got_n[idx] & 0x7F80u) == 0x7F80u) && ((exp_n & 0x7F80u) != 0x7F80u)) ||
                             ((got_n[idx] & 0x8000u) != (exp_n & 0x8000u)))) {
                            out_result->inf_or_sign_wrap_errors += 1u;
                        }
                    }
                }
            }
        }
        [q4 removeResidencySet:rset];
        const bool pass = (out_result->zero_mismatches_all_0_254 == 0u) &&
                          (out_result->nz_mismatches_all_0_254 == 0u) &&
                          (out_result->inf_or_sign_wrap_errors == 0u) &&
                          (out_result->ftz_errors_sc0 == 0u) &&
                          (qnan_errors_sc255 == 0u);
        out_result->status = pass ? 0 : 1;
        return out_result->status;
    }
}

} // extern "C"
