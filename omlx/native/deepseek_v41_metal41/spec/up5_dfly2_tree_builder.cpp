// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P3:
//   Zero-Alloc C++20 (< 40 us) Dual-Regime Diffusion Tree Builder & RelLog AO-GBV Engine
// Compiled strictly with: clang++ -std=c++20 -O3 -Wall -Wextra -Werror

#include "up5_dfly2_tree_builder.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define UP5_HAS_NEON_FP64 1
#else
#define UP5_HAS_NEON_FP64 0
#endif

#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif

namespace nb = nanobind;

namespace o3b::spec::dfly2 {

// ============================================================================
// Monotonic High-Resolution Timer (mach_absolute_time on macOS)
// ============================================================================

uint64_t up5_monotonic_ns() noexcept {
#if defined(__APPLE__)
    static const mach_timebase_info_data_t tb = []() {
        mach_timebase_info_data_t info{};
        (void)mach_timebase_info(&info);
        return info;
    }();
    const uint64_t t = mach_absolute_time();
    if (tb.numer == tb.denom) {
        return t;
    }
    return static_cast<uint64_t>((static_cast<__uint128_t>(t) * tb.numer) / tb.denom);
#else
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
#endif
}

// ============================================================================
// Stateless Philox4x32-10 PRNG (zero-init, bit-identical across 1T..16T)
// ============================================================================

Philox4 philox4x32_10(uint64_t key, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;

    uint32_t k0 = static_cast<uint32_t>(key);
    uint32_t k1 = static_cast<uint32_t>(key >> 32);
    uint32_t x0 = c0, x1 = c1, x2 = c2, x3 = c3;

    for (uint32_t r = 0; r < 10u; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(kM0) * static_cast<uint64_t>(x0);
        const uint64_t p1 = static_cast<uint64_t>(kM1) * static_cast<uint64_t>(x2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        x0 = hi1 ^ x1 ^ k0;
        x1 = lo1;
        x2 = hi0 ^ x3 ^ k1;
        x3 = lo0;
        k0 += kW0;
        k1 += kW1;
    }
    return Philox4{{x0, x1, x2, x3}};
}

double philox_uniform_fp64(
    uint64_t rng_seed,
    uint32_t slot_id,
    uint32_t step_id,
    uint32_t node_idx,
    uint32_t draw_group) noexcept {
    const Philox4 p = philox4x32_10(rng_seed, slot_id, step_id, node_idx, draw_group);
    const uint64_t u64 = (static_cast<uint64_t>(p.v[0]) << 32) | static_cast<uint64_t>(p.v[1]);
    return static_cast<double>(u64 >> 11) * 0x1.0p-53;
}

// ============================================================================
// Neumaier FP64 Sum & NEON FP64 exp_fp64 (Cody-Waite + degree-13 Horner)
// ============================================================================

double neumaier_sum_fp64_inline(const double* data, size_t n) noexcept {
    double s = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = data[i];
        const double t = s + v;
        if (std::abs(s) >= std::abs(v)) {
            c += (s - t) + v;
        } else {
            c += (v - t) + s;
        }
        s = t;
    }
    return s + c;
}

namespace {

inline constexpr double kInvLn2 = 1.44269504088896340736;
inline constexpr double kLn2Hi  = 0x1.62e42fefa39efp-1;
inline constexpr double kLn2Lo  = 0x1.abc9e3b39803fp-56;

inline double exp_poly_deg13_scalar(double r) noexcept {
    double p = 1.0 / 6227020800.0;
    p = std::fma(p, r, 1.0 / 479001600.0);
    p = std::fma(p, r, 1.0 / 39916800.0);
    p = std::fma(p, r, 1.0 / 3628800.0);
    p = std::fma(p, r, 1.0 / 362880.0);
    p = std::fma(p, r, 1.0 / 40320.0);
    p = std::fma(p, r, 1.0 / 5040.0);
    p = std::fma(p, r, 1.0 / 720.0);
    p = std::fma(p, r, 1.0 / 120.0);
    p = std::fma(p, r, 1.0 / 24.0);
    p = std::fma(p, r, 1.0 / 6.0);
    p = std::fma(p, r, 0.5);
    p = std::fma(p, r, 1.0);
    p = std::fma(p, r, 1.0);
    return p;
}

} // namespace

double exp_fp64_scalar(double x) noexcept {
    if (x > 709.782712893384) {
        return std::numeric_limits<double>::infinity();
    }
    if (x < -708.3964185322641) {
        return std::exp(x); // Exact subnormal / 0.0 handling
    }
    if (std::isnan(x)) {
        return x;
    }
    const double kf = std::rint(x * kInvLn2);
    const double r = std::fma(-kf, kLn2Lo, std::fma(-kf, kLn2Hi, x));
    const double er = exp_poly_deg13_scalar(r);
    const int64_t k = static_cast<int64_t>(kf);
    const uint64_t bits = static_cast<uint64_t>(k + 1023) << 52;
    double scale = 0.0;
    std::memcpy(&scale, &bits, sizeof(scale));
    return er * scale;
}

void exp_fp64_batch(const double* in, double* out, size_t n) noexcept {
#if UP5_HAS_NEON_FP64
    const float64x2_t v_inv_ln2 = vdupq_n_f64(kInvLn2);
    const float64x2_t v_neg_hi  = vdupq_n_f64(-kLn2Hi);
    const float64x2_t v_neg_lo  = vdupq_n_f64(-kLn2Lo);
    const float64x2_t v_c13 = vdupq_n_f64(1.0 / 6227020800.0);
    const float64x2_t v_c12 = vdupq_n_f64(1.0 / 479001600.0);
    const float64x2_t v_c11 = vdupq_n_f64(1.0 / 39916800.0);
    const float64x2_t v_c10 = vdupq_n_f64(1.0 / 3628800.0);
    const float64x2_t v_c9  = vdupq_n_f64(1.0 / 362880.0);
    const float64x2_t v_c8  = vdupq_n_f64(1.0 / 40320.0);
    const float64x2_t v_c7  = vdupq_n_f64(1.0 / 5040.0);
    const float64x2_t v_c6  = vdupq_n_f64(1.0 / 720.0);
    const float64x2_t v_c5  = vdupq_n_f64(1.0 / 120.0);
    const float64x2_t v_c4  = vdupq_n_f64(1.0 / 24.0);
    const float64x2_t v_c3  = vdupq_n_f64(1.0 / 6.0);
    const float64x2_t v_c2  = vdupq_n_f64(0.5);
    const float64x2_t v_one = vdupq_n_f64(1.0);
    const int64x2_t v_bias  = vdupq_n_s64(1023);

    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        const double x0 = in[i];
        const double x1 = in[i + 1];
        if (x0 >= -708.0 && x0 <= 709.0 && x1 >= -708.0 && x1 <= 709.0) {
            const float64x2_t x = vld1q_f64(in + i);
            const float64x2_t kf = vrndnq_f64(vmulq_f64(x, v_inv_ln2));
            const float64x2_t r = vfmaq_f64(vfmaq_f64(x, kf, v_neg_hi), kf, v_neg_lo);
            float64x2_t p = v_c13;
            p = vfmaq_f64(v_c12, p, r);
            p = vfmaq_f64(v_c11, p, r);
            p = vfmaq_f64(v_c10, p, r);
            p = vfmaq_f64(v_c9,  p, r);
            p = vfmaq_f64(v_c8,  p, r);
            p = vfmaq_f64(v_c7,  p, r);
            p = vfmaq_f64(v_c6,  p, r);
            p = vfmaq_f64(v_c5,  p, r);
            p = vfmaq_f64(v_c4,  p, r);
            p = vfmaq_f64(v_c3,  p, r);
            p = vfmaq_f64(v_c2,  p, r);
            p = vfmaq_f64(v_one, p, r);
            p = vfmaq_f64(v_one, p, r);
            const int64x2_t k = vaddq_s64(vcvtq_s64_f64(kf), v_bias);
            const uint64x2_t bits = vshlq_n_u64(vreinterpretq_u64_s64(k), 52);
            const float64x2_t sc = vreinterpretq_f64_u64(bits);
            vst1q_f64(out + i, vmulq_f64(p, sc));
        } else {
            out[i] = exp_fp64_scalar(x0);
            out[i + 1] = exp_fp64_scalar(x1);
        }
    }
    if (i < n) {
        out[i] = exp_fp64_scalar(in[i]);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        out[i] = exp_fp64_scalar(in[i]);
    }
#endif
}

// ============================================================================
// VerifyCostTable (13-point NAX tile lattice cost model)
// ============================================================================

double VerifyCostTable::eval_verify_ms(uint32_t m_total) const noexcept {
    if (m_total <= m_pts[0]) {
        return verify_ms[0] * r1_ema_scale;
    }
    for (uint32_t i = 1; i < kNumPts; ++i) {
        if (m_total <= m_pts[i]) {
            const double x0 = static_cast<double>(m_pts[i - 1]);
            const double x1 = static_cast<double>(m_pts[i]);
            const double t = (static_cast<double>(m_total) - x0) / (x1 - x0);
            const double base = verify_ms[i - 1] + t * (verify_ms[i] - verify_ms[i - 1]);
            return base * verify_ema_scale;
        }
    }
    const double slope = (verify_ms[kNumPts - 1] - verify_ms[kNumPts - 2])
        / static_cast<double>(m_pts[kNumPts - 1] - m_pts[kNumPts - 2]);
    return (verify_ms[kNumPts - 1] + slope * static_cast<double>(m_total - m_pts[kNumPts - 1]))
        * verify_ema_scale;
}

double VerifyCostTable::eval_draft_ms(uint32_t batch_size, uint32_t max_depth) const noexcept {
    if (max_depth == 0u) {
        return 0.0;
    }
    // Wave-1 / Wave-2 unified DFly2 draft latency proxy (ms)
    const double base_prep = (batch_size <= 1u) ? 2.20 : (batch_size <= 8u ? 3.20 : 4.80);
    const double per_depth = (batch_size <= 1u) ? 0.55 : (batch_size <= 8u ? 0.65 : 0.85);
    return base_prep + per_depth * static_cast<double>(max_depth);
}

// ============================================================================
// RelLog AO-GBV Helpers (subtraction-free, scale-invariant, K in {2, 3, 4})
// ============================================================================

namespace {

inline double logaddexp_fp64(double a, double b) noexcept {
    if (std::isinf(a) && a < 0.0) {
        return b;
    }
    if (std::isinf(b) && b < 0.0) {
        return a;
    }
    const double m = (a >= b) ? a : b;
    return m + std::log1p(exp_fp64_scalar(-std::abs(a - b)));
}

inline double poly_sum_k(double x, double y, uint32_t K) noexcept {
    double s = 0.0;
    double xj = 1.0;
    double y_pow[4] = {1.0, y, y * y, y * y * y};
    for (uint32_t j = 0; j < K; ++j) {
        s += xj * y_pow[K - 1u - j];
        xj *= x;
    }
    return s;
}

inline double pow1p_eps(double eps, double u, uint32_t m) noexcept {
    const double z = eps * u;
    double p = 1.0;
    for (uint32_t i = 0; i < m; ++i) {
        p *= (1.0 + z);
    }
    return p;
}

// Exact ((1 + eps*u)^m - 1) / eps with ZERO cancellation for ALL eps in [0, 1]!
inline double pow1p_div_eps(double eps, double u, uint32_t m) noexcept {
    if (m == 0u) {
        return 0.0;
    }
    const double eu = eps * u;
    if (m == 1u) {
        return u;
    }
    if (m == 2u) {
        return u * (2.0 + eu);
    }
    // m == 3u
    return u * (3.0 + eu * (3.0 + eu));
}

// Exact (P_K(1 + eps*u, 1 + eps*v) - K) / eps with ZERO cancellation!
inline double s_k_div_eps(double eps, double u, double v, uint32_t K) noexcept {
    double s = 0.0;
    for (uint32_t j = 0; j < K; ++j) {
        const uint32_t m1 = j;
        const uint32_t m2 = K - 1u - j;
        s += pow1p_div_eps(eps, u, m1) * pow1p_eps(eps, v, m2)
            + pow1p_div_eps(eps, v, m2);
    }
    return s;
}

inline double log_y_from_u(double log_y_prev, double log_g_prev, double u) noexcept {
    if (u <= 0.0) {
        return std::min(0.0, log_y_prev);
    }
    const double ly = logaddexp_fp64(log_y_prev, log_g_prev + std::log(u));
    return (ly > 0.0) ? 0.0 : ly;
}

inline double clamp_prob01(double x) noexcept {
    if (!(x > 0.0)) {
        return 0.0;
    }
    return (x > 1.0) ? 1.0 : x;
}

inline int32_t sort_class_of(double pv, double qv) noexcept {
    if (qv <= 0.0) {
        return (pv > 0.0) ? 0 : 3;
    }
    if (pv <= 0.0) {
        return 2;
    }
    return 1;
}

inline double sort_ratio_of(double pv, double qv) noexcept {
    if (qv > 0.0 && pv > 0.0) {
        return -(pv / qv);
    }
    return 0.0;
}

} // namespace

bool rellog_ao_gbv_is_enabled(
    double tau_est,
    uint32_t k_paths,
    uint32_t k_cand,
    bool q_short_exact) noexcept {
    return q_short_exact
        && (k_paths >= kGbvMinPathsK)
        && (k_paths <= kGbvMaxPathsK)
        && (k_cand >= kGbvMinCandK)
        && (tau_est >= kGbvRegimeMinTau);
}

void rellog_ao_gbv_split_zero_alloc(
    const double* P_d,
    const double* Q_d,
    const int32_t* tok_ids,
    uint32_t V,
    double log_y_prev,
    double log_g_prev,
    uint32_t K,
    GbvVerifyScratch& scratch,
    RelLogGbvSplitOut& out) noexcept {
    out.vocab_v = V;
    out.inv_f0_f1_violations = 0u;
    out.neg_gap_violations = 0u;
    out.used_closed_form_k2 = (K == 2u) ? 1u : 0u;
    out.used_log_shortcut = 0u;

    if (V == 0u || V > kDflyMaxCandK || K < kGbvMinPathsK || K > kGbvMaxPathsK) {
        return;
    }

    const uint32_t aug_n = 2u * V;
    for (uint32_t i = 0; i < aug_n; ++i) {
        out.qG_aug[i] = 0.0;
        out.P_aug[i] = 0.0;
        out.ly_aug[i] = -std::numeric_limits<double>::infinity();
        out.lg_aug[i] = -std::numeric_limits<double>::infinity();
        out.rank_side[i] = 0;
        out.rank_tie[i] = 0;
        out.aug_id[i] = 0u;
    }
    for (uint32_t v = 0; v < V; ++v) {
        out.side_th[v] = 0.0;
    }

    // Clamp parent log_y <= 0.0 (RT2-D4-06)
    if (log_y_prev > 0.0) {
        log_y_prev = 0.0;
    }

    // Deterministic total order (cls, -P/Q, tok_id) via zero-alloc insertion sort (V <= 32)
    uint32_t* order = scratch.order;
    for (uint32_t i = 0; i < V; ++i) {
        order[i] = i;
    }
    for (uint32_t i = 1; i < V; ++i) {
        const uint32_t key_v = order[i];
        const int32_t key_cls = sort_class_of(P_d[key_v], Q_d[key_v]);
        const double key_r = sort_ratio_of(P_d[key_v], Q_d[key_v]);
        const int32_t key_tok = tok_ids ? tok_ids[key_v] : static_cast<int32_t>(key_v);
        uint32_t j = i;
        while (j > 0u) {
            const uint32_t pv_idx = order[j - 1u];
            const int32_t p_cls = sort_class_of(P_d[pv_idx], Q_d[pv_idx]);
            const double p_r = sort_ratio_of(P_d[pv_idx], Q_d[pv_idx]);
            const int32_t p_tok = tok_ids ? tok_ids[pv_idx] : static_cast<int32_t>(pv_idx);
            const bool less = (key_cls < p_cls)
                || (key_cls == p_cls && key_r < p_r)
                || (key_cls == p_cls && key_r == p_r && key_tok < p_tok);
            if (!less) {
                break;
            }
            order[j] = pv_idx;
            --j;
        }
        order[j] = key_v;
    }

    // Pure-additive suffix sum of Q_d in order[] (ZERO subtractions!)
    double* q_ord = scratch.q_ordered;
    double* suffix_q = scratch.suffix_q;
    for (uint32_t i = 0; i < V; ++i) {
        const double qv = Q_d[order[i]];
        q_ord[i] = (qv > 0.0) ? qv : 0.0;
    }
    suffix_q[V] = 0.0;
    for (uint32_t i = V; i > 0u; --i) {
        suffix_q[i - 1u] = suffix_q[i] + q_ord[i - 1u];
    }

    // Scale-invariant regime switch cancelling parent scale max(y_prev, g_prev)
    // ZERO exp()/log() calls inside the inner token or bisection loop!
    const bool use_case_b = (log_y_prev > log_g_prev);
    double r_or_eps = 0.0;
    double denom = 1.0;
    double s_D = 0.0;
    if (!use_case_b) {
        r_or_eps = (std::isinf(log_y_prev) && log_y_prev < 0.0)
            ? 0.0
            : exp_fp64_scalar(log_y_prev - log_g_prev);
        denom = poly_sum_k(r_or_eps + 1.0, r_or_eps, K);
    } else {
        const double diff = log_g_prev - log_y_prev;
        if (diff < kGbvShortcutLogDiff) {
            out.used_log_shortcut = 1u;
        }
        r_or_eps = std::isfinite(diff) ? exp_fp64_scalar(diff) : 0.0;
        s_D = s_k_div_eps(r_or_eps, 1.0, 0.0, K);
        denom = static_cast<double>(K) + r_or_eps * s_D;
    }
    if (!(denom > 0.0 && std::isfinite(denom))) {
        denom = 1.0;
    }

    double bot_u = 0.0;
    const double neg_inf = -std::numeric_limits<double>::infinity();

    for (uint32_t idx_ord = 0; idx_ord < V; ++idx_ord) {
        const uint32_t v = order[idx_ord];
        const double pv = (P_d[v] > 0.0) ? P_d[v] : 0.0;
        const double qv = q_ord[idx_ord];
        const uint32_t raw_tok = static_cast<uint32_t>(tok_ids ? tok_ids[v] : static_cast<int32_t>(v));
        const uint32_t p_slot = 2u * v;
        const uint32_t m_slot = 2u * v + 1u;
        out.aug_id[p_slot] = pack_aug_id(raw_tok, 1u);
        out.aug_id[m_slot] = pack_aug_id(raw_tok, 0u);

        if (qv <= 0.0) {
            // Preserve Q=0, P>0 mass in P_aug (never silently dropped — RT2-D4-07!)
            if (pv > 0.0) {
                out.P_aug[p_slot] = pv;
                out.qG_aug[p_slot] = 0.0;
                out.rank_side[p_slot] = 2;
                out.rank_tie[p_slot] = -static_cast<int32_t>(idx_ord);
            }
            continue;
        }

        const double rem_u = suffix_q[idx_ord];
        const double rem_after = suffix_q[idx_ord + 1u];
        const double top_u = bot_u + rem_u; // PURE ADDITION!
        if (top_u < bot_u) {
            out.neg_gap_violations += 1u;
        }

        auto eval_pair_a = [&](double th, double& qp_out, double& qm_out) noexcept {
            const double r = r_or_eps;
            if (th > 0.0) {
                const double lp = th * qv;
                const double u_p_lo = bot_u + rem_after + (1.0 - th) * qv;
                qp_out = clamp_prob01(lp * poly_sum_k(r + top_u, r + u_p_lo, K) / denom);
            } else {
                qp_out = 0.0;
            }
            if (th < 1.0) {
                const double lm = (1.0 - th) * qv;
                qm_out = clamp_prob01(lm * poly_sum_k(r + bot_u + lm, r + bot_u, K) / denom);
            } else {
                qm_out = 0.0;
            }
        };

        auto eval_delta_b = [&](double th, double& dp_out, double& dm_out) noexcept {
            const double eps = r_or_eps;
            if (th > 0.0) {
                const double lp = th * qv;
                const double u_p_lo = bot_u + rem_after + (1.0 - th) * qv;
                const double sp = s_k_div_eps(eps, top_u, u_p_lo, K);
                dp_out = lp * eps * (sp - s_D) / denom;
            } else {
                dp_out = 0.0;
            }
            if (th < 1.0) {
                const double lm = (1.0 - th) * qv;
                const double sm = s_k_div_eps(eps, bot_u + lm, bot_u, K);
                dm_out = lm * eps * (sm - s_D) / denom;
            } else {
                dm_out = 0.0;
            }
        };

        double th = 0.0;
        if (pv <= 0.0) {
            th = 0.0;
        } else if (!use_case_b) {
            if (K == 2u) {
                const double r = r_or_eps;
                const double f0 = qv * (2.0 * r + 2.0 * bot_u + qv) / denom;
                const double f1 = qv * (2.0 * r + 2.0 * bot_u + 2.0 * rem_after + qv) / denom;
                if (f0 > f1 + 1e-15) {
                    out.inv_f0_f1_violations += 1u;
                }
                const double df = qv * (2.0 * rem_after) / denom; // subtraction-free!
                if (pv <= f0) {
                    th = 0.0;
                } else if (pv >= f1 || df <= 0.0) {
                    th = 1.0;
                } else {
                    th = (pv - f0) / df;
                }
            } else {
                double zp = 0.0, zm = 0.0, fp = 0.0, fm = 0.0;
                eval_pair_a(0.0, zp, zm);
                eval_pair_a(1.0, fp, fm);
                const double f0 = zm;
                const double f1 = fp;
                if (f0 > f1 + 1e-15) {
                    out.inv_f0_f1_violations += 1u;
                }
                if (pv <= f0) {
                    th = 0.0;
                } else if (pv >= f1) {
                    th = 1.0;
                } else {
                    double lo = 0.0, hi = 1.0;
                    for (uint32_t it = 0; it < kGbvBisectIters; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        double mp = 0.0, mm = 0.0;
                        eval_pair_a(mid, mp, mm);
                        if ((mp + mm) < pv) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    th = 0.5 * (lo + hi);
                }
            }
        } else {
            // Case B: log_y_prev > log_g_prev — full 53-bit precision down to eps = 1e-300!
            const double eps = r_or_eps;
            const double dpq = pv - qv;
            if (eps == 0.0) {
                th = (dpq > 0.0) ? 1.0 : 0.0;
            } else if (K == 2u) {
                const double d0 = qv * eps * (2.0 * bot_u + qv - 1.0) / denom;
                const double df = 2.0 * qv * eps * rem_after / denom; // subtraction-free >= 0!
                const double d1 = d0 + df;
                if (d0 > d1 + 1e-15) {
                    out.inv_f0_f1_violations += 1u;
                }
                if (dpq <= d0) {
                    th = 0.0;
                } else if (dpq >= d1 || df <= 0.0) {
                    th = 1.0;
                } else {
                    th = (dpq - d0) / df;
                }
            } else {
                double d0p = 0.0, d0m = 0.0, d1p = 0.0, d1m = 0.0;
                eval_delta_b(0.0, d0p, d0m);
                eval_delta_b(1.0, d1p, d1m);
                if (d0m > d1p + 1e-15) {
                    out.inv_f0_f1_violations += 1u;
                }
                if (dpq <= d0m) {
                    th = 0.0;
                } else if (dpq >= d1p) {
                    th = 1.0;
                } else {
                    double lo = 0.0, hi = 1.0;
                    for (uint32_t it = 0; it < kGbvBisectIters; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        double mp = 0.0, mm = 0.0;
                        eval_delta_b(mid, mp, mm);
                        if ((mp + mm) < dpq) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    th = 0.5 * (lo + hi);
                }
            }
        }

        if (th < 0.0) {
            th = 0.0;
        } else if (th > 1.0) {
            th = 1.0;
        }
        out.side_th[v] = th;

        double qp_m = 0.0, qm_m = 0.0;
        if (!use_case_b) {
            eval_pair_a(th, qp_m, qm_m);
        } else {
            double dp = 0.0, dm = 0.0;
            eval_delta_b(th, dp, dm);
            qp_m = (th > 0.0) ? clamp_prob01(th * qv + dp) : 0.0;
            qm_m = (th < 1.0) ? clamp_prob01((1.0 - th) * qv + dm) : 0.0;
        }

        out.qG_aug[p_slot] = qp_m;
        out.qG_aug[m_slot] = qm_m;
        const double tot_m = qp_m + qm_m;
        if (tot_m > 0.0 && pv > 0.0) {
            out.P_aug[p_slot] = pv * (qp_m / tot_m);
            out.P_aug[m_slot] = pv * (qm_m / tot_m);
        } else if (pv > 0.0) {
            out.P_aug[p_slot] = pv;
        }

        const double log_qv = std::log(qv);
        if (th > 0.0) {
            const double u_p_lo = bot_u + rem_after + (1.0 - th) * qv;
            out.ly_aug[p_slot] = log_y_from_u(log_y_prev, log_g_prev, u_p_lo);
            out.lg_aug[p_slot] = log_g_prev + log_qv + std::log(th);
        } else {
            out.ly_aug[p_slot] = neg_inf;
            out.lg_aug[p_slot] = neg_inf;
        }
        if (th < 1.0) {
            out.ly_aug[m_slot] = log_y_from_u(log_y_prev, log_g_prev, bot_u);
            out.lg_aug[m_slot] = log_g_prev + log_qv + std::log1p(-th);
        } else {
            out.ly_aug[m_slot] = neg_inf;
            out.lg_aug[m_slot] = neg_inf;
        }

        // Exact discrete rank tuple (NEVER collides in FP64!):
        //   '+' pieces descending from top: (1, -idx_ord)
        //   '-' pieces ascending from bot:  (0, +idx_ord)
        out.rank_side[p_slot] = 1;
        out.rank_tie[p_slot] = -static_cast<int32_t>(idx_ord);
        out.rank_side[m_slot] = 0;
        out.rank_tie[m_slot] = static_cast<int32_t>(idx_ord);

        // Pure-additive lower edge advance
        bot_u += (1.0 - th) * qv;
    }
}

namespace {

inline uint32_t sample_discrete_zero_alloc(const double* probs, uint32_t n, double u) noexcept {
    if (n == 0u) {
        return 0u;
    }
    const double z = neumaier_sum_fp64_inline(probs, n);
    if (!(z > 0.0 && std::isfinite(z))) {
        return 0u;
    }
    const double target = u * z;
    double acc = 0.0;
    double comp = 0.0;
    uint32_t last_pos = 0u;
    for (uint32_t i = 0; i < n; ++i) {
        const double p = probs[i];
        if (p > 0.0) {
            last_pos = i;
            const double t = acc + p;
            if (std::abs(acc) >= std::abs(p)) {
                comp += (acc - t) + p;
            } else {
                comp += (p - t) + acc;
            }
            acc = t;
            if ((acc + comp) > target) {
                return i;
            }
        }
    }
    return last_pos;
}

} // namespace

void rellog_ao_gbv_verify_chain(
    const double* P_rows,
    const double* Q_rows,
    const int32_t* tok_ids_rows,
    uint32_t L,
    uint32_t V,
    uint32_t K,
    uint64_t rng_seed,
    uint32_t slot_id,
    uint32_t step_id,
    GbvVerifyScratch& scratch,
    GbvVerifyOutput& out,
    const int32_t* drafted_toks,
    const uint8_t* drafted_coins) noexcept {
    out.accepted_len = 0u;
    out.bonus_token = 0;
    out.stop_depth = 0;
    out.inv_f0_f1_violations = 0u;
    out.neg_gap_violations = 0u;
    out.max_qG_sum_err = 0.0;
    out.max_P_sum_err = 0.0;
    out.used_shortcut = false;

    if (L == 0u || L > kDflyMaxDraftLenL || V == 0u || V > kDflyMaxCandK
        || K < kGbvMinPathsK || K > kGbvMaxPathsK) {
        return;
    }
    if ((drafted_toks != nullptr) != (drafted_coins != nullptr)) {
        out.bonus_token = -1;
        return;
    }

    const uint32_t aug_n = 2u * V;
    double ly = -std::numeric_limits<double>::infinity();
    double lg = 0.0;
    scratch.chain_lw[0] = 0.0;
    scratch.chain_w[0] = 1.0;

    // Forward pass: build exact RelLog AO-GBV split along winning (a_t, c_t) path
    for (uint32_t d = 0; d < L; ++d) {
        const double* Pd = P_rows + static_cast<size_t>(d) * V;
        const double* Qd = Q_rows + static_cast<size_t>(d) * V;
        const int32_t* Td = tok_ids_rows ? (tok_ids_rows + static_cast<size_t>(d) * V) : nullptr;
        RelLogGbvSplitOut& sp = scratch.path_splits[d];
        rellog_ao_gbv_split_zero_alloc(Pd, Qd, Td, V, ly, lg, K, scratch, sp);
        out.inv_f0_f1_violations += sp.inv_f0_f1_violations;
        out.neg_gap_violations += sp.neg_gap_violations;
        if (sp.used_log_shortcut != 0u) {
            out.used_shortcut = true;
        }
        const double qg_err = std::abs(neumaier_sum_fp64_inline(sp.qG_aug, aug_n) - 1.0);
        const double p_err = std::abs(neumaier_sum_fp64_inline(sp.P_aug, aug_n) - 1.0);
        if (qg_err > out.max_qG_sum_err) {
            out.max_qG_sum_err = qg_err;
        }
        if (p_err > out.max_P_sum_err) {
            out.max_P_sum_err = p_err;
        }

        uint32_t s_win = aug_n;
        double pc = 0.0;
        double qc = 0.0;
        if (drafted_toks != nullptr && drafted_coins != nullptr) {
            // Verify EXACT forwarded (a_t, c_t) trajectory — ZERO resampling of the draft chain!
            const int32_t want_tok = drafted_toks[d];
            const uint8_t want_coin = drafted_coins[d];
            if (want_tok >= 0 && want_coin <= 1u) {
                const uint32_t want_aug = pack_aug_id(static_cast<uint32_t>(want_tok), want_coin);
                for (uint32_t s_idx = 0; s_idx < aug_n; ++s_idx) {
                    if (sp.aug_id[s_idx] == want_aug) {
                        s_win = s_idx;
                        break;
                    }
                }
            }
            if (s_win >= aug_n) {
                // Fail closed: forwarded (tok, coin) absent from augmented support!
                out.bonus_token = -1;
                return;
            }
            scratch.win_aug_idx[d] = s_win;
            scratch.win_tok_id[d] = static_cast<uint32_t>(want_tok);
            scratch.win_coin[d] = want_coin;
            pc = sp.P_aug[s_win];
            qc = sp.qG_aug[s_win];
        } else {
            const double u_win = philox_uniform_fp64(rng_seed, slot_id, step_id, d, 0x4741u);
            s_win = sample_discrete_zero_alloc(sp.qG_aug, aug_n, u_win);
            scratch.win_aug_idx[d] = s_win;
            scratch.win_tok_id[d] = unpack_aug_tok(sp.aug_id[s_win]);
            scratch.win_coin[d] = unpack_aug_coin(sp.aug_id[s_win]);
            pc = sp.P_aug[s_win];
            qc = sp.qG_aug[s_win];
        }
        if (pc > 0.0 && qc > 0.0 && std::isfinite(scratch.chain_lw[d])) {
            double nl = scratch.chain_lw[d] + std::log(pc) - std::log(qc);
            if (nl > 0.0) {
                nl = 0.0;
            }
            scratch.chain_lw[d + 1u] = nl;
            scratch.chain_w[d + 1u] = exp_fp64_scalar(nl);
        } else {
            scratch.chain_lw[d + 1u] = -std::numeric_limits<double>::infinity();
            scratch.chain_w[d + 1u] = 0.0;
        }

        ly = sp.ly_aug[s_win];
        lg = sp.lg_aug[s_win];
    }

    // Full-block accept test
    const double u_all = philox_uniform_fp64(rng_seed, slot_id, step_id, L, 0x4742u);
    if (u_all < scratch.chain_w[L]) {
        for (uint32_t d = 0; d < L; ++d) {
            out.accepted_tokens[d] = static_cast<int32_t>(scratch.win_tok_id[d]);
            out.accepted_coins[d] = scratch.win_coin[d];
        }
        out.accepted_len = L;
        out.stop_depth = static_cast<int32_t>(L);
        out.bonus_token = -1;
        return;
    }

    // Backward stop-depth selection with cancellation-free denom = sum max(0, qG - w_d * P)
    for (uint32_t d = L; d > 1u; --d) {
        const uint32_t di = d - 1u;
        const RelLogGbvSplitOut& sp = scratch.path_splits[di];
        const double wd = scratch.chain_w[di];
        double* raw = scratch.tmp_raw;
        double* dn_arr = scratch.tmp_norm;
        for (uint32_t s = 0; s < aug_n; ++s) {
            const double diff_p = wd * sp.P_aug[s] - sp.qG_aug[s];
            const double diff_q = sp.qG_aug[s] - wd * sp.P_aug[s];
            raw[s] = (diff_p > 0.0) ? diff_p : 0.0;
            dn_arr[s] = (diff_q > 0.0) ? diff_q : 0.0;
        }
        const double Zd = neumaier_sum_fp64_inline(raw, aug_n);
        const double denom = neumaier_sum_fp64_inline(dn_arr, aug_n);
        double p_stop = 0.0;
        if (scratch.chain_lw[di] == 0.0 && denom > 0.0) {
            p_stop = 1.0;
        } else if (denom > 0.0 && Zd > 0.0) {
            p_stop = clamp_prob01(Zd / denom);
        }
        const double u_st = philox_uniform_fp64(rng_seed, slot_id, step_id, di, 0x4743u);
        if (u_st < p_stop) {
            for (uint32_t k = 0; k < di; ++k) {
                out.accepted_tokens[k] = static_cast<int32_t>(scratch.win_tok_id[k]);
                out.accepted_coins[k] = scratch.win_coin[k];
            }
            out.accepted_len = di;
            out.stop_depth = static_cast<int32_t>(di);
            const double u_bon = philox_uniform_fp64(rng_seed, slot_id, step_id, di, 0x4744u);
            const double* bdist = (Zd > 0.0 && std::isfinite(Zd)) ? raw : sp.P_aug;
            const uint32_t s_bon = sample_discrete_zero_alloc(bdist, aug_n, u_bon);
            out.bonus_token = static_cast<int32_t>(unpack_aug_tok(sp.aug_id[s_bon]));
            return;
        }
    }

    // Root fallback d == 0
    const RelLogGbvSplitOut& sp0 = scratch.path_splits[0];
    double* raw0 = scratch.tmp_raw;
    for (uint32_t s = 0; s < aug_n; ++s) {
        const double diff_p = sp0.P_aug[s] - sp0.qG_aug[s];
        raw0[s] = (diff_p > 0.0) ? diff_p : 0.0;
    }
    const double z0 = neumaier_sum_fp64_inline(raw0, aug_n);
    const double u_b0 = philox_uniform_fp64(rng_seed, slot_id, step_id, 0u, 0x4745u);
    const double* bdist0 = (z0 > 0.0 && std::isfinite(z0)) ? raw0 : sp0.P_aug;
    const uint32_t s_b0 = sample_discrete_zero_alloc(bdist0, aug_n, u_b0);
    out.accepted_len = 0u;
    out.stop_depth = 0;
    out.bonus_token = static_cast<int32_t>(unpack_aug_tok(sp0.aug_id[s_b0]));
}

// ============================================================================
// Wave-2 1-GEMM A_i B_i^T Bilinear Edge Scorer (ZERO Viterbi!)
// ============================================================================

void score_wave2_aibt_edges(
    const float* hidden_proj,
    const float* pred_codebook,
    const float* succ_codebook,
    int32_t pred_tok,
    const int32_t* cand_toks,
    const float* unary_scores,
    uint32_t K,
    uint32_t D_cb,
    uint32_t V_cb,
    float post_softcap,
    float* out_scores) noexcept {
    if (K == 0u || out_scores == nullptr) {
        return;
    }
    const bool valid_pred = (hidden_proj != nullptr)
        && (pred_codebook != nullptr)
        && (succ_codebook != nullptr)
        && (D_cb > 0u)
        && (pred_tok >= 0)
        && (static_cast<uint32_t>(pred_tok) < V_cb);
    const float* pred_row = valid_pred
        ? (pred_codebook + static_cast<size_t>(pred_tok) * D_cb)
        : nullptr;
    for (uint32_t k = 0; k < K; ++k) {
        float sc = (unary_scores != nullptr) ? unary_scores[k] : 0.0f;
        const int32_t ctok = (cand_toks != nullptr) ? cand_toks[k] : -1;
        if (valid_pred && ctok >= 0 && static_cast<uint32_t>(ctok) < V_cb) {
            const float* succ_row = succ_codebook + static_cast<size_t>(ctok) * D_cb;
            float dot = 0.0f;
            for (uint32_t d = 0; d < D_cb; ++d) {
                dot += pred_row[d] * hidden_proj[d] * succ_row[d];
            }
            sc += dot;
        }
        if (post_softcap > 0.0f) {
            sc = post_softcap * std::tanh(sc / post_softcap);
        }
        out_scores[k] = sc;
    }
}

// ============================================================================
// Binding Pass-2 T>0 Law & Canonical Child Ordering Validators
// ============================================================================

uint32_t enforce_pass2_det_law(
    uint8_t* is_graft_det,
    const uint8_t* depends_on_future_spine,
    uint32_t num_nodes) noexcept {
    if (is_graft_det == nullptr || depends_on_future_spine == nullptr) {
        return 0u;
    }
    uint32_t forced = 0u;
    for (uint32_t i = 0; i < num_nodes; ++i) {
        if (depends_on_future_spine[i] != 0u && is_graft_det[i] == 0u) {
            is_graft_det[i] = 1u;
            ++forced;
        }
    }
    return forced;
}

bool validate_canonical_child_order(
    const int32_t* parents,
    const uint8_t* is_spine_first,
    const uint8_t* is_graft_det,
    uint32_t num_nodes) noexcept {
    if (num_nodes == 0u || parents == nullptr || is_spine_first == nullptr || is_graft_det == nullptr) {
        return num_nodes == 0u;
    }
    // Per parent, child phase must be non-decreasing: 0=spine, 1=RRSw(0), 2=det_graft(1)
    uint8_t last_phase[kDflyMaxTreeNodes];
    bool has_spine[kDflyMaxTreeNodes];
    if (num_nodes > kDflyMaxTreeNodes) {
        return false;
    }
    for (uint32_t i = 0; i < num_nodes; ++i) {
        last_phase[i] = 0u;
        has_spine[i] = false;
    }
    for (uint32_t v = 1u; v < num_nodes; ++v) {
        const int32_t p = parents[v];
        if (p < 0 || static_cast<uint32_t>(p) >= v) {
            return false;
        }
        const uint32_t pu = static_cast<uint32_t>(p);
        uint8_t phase = 1u;
        if (is_spine_first[v] != 0u) {
            if (is_graft_det[v] != 0u || has_spine[pu]) {
                return false;
            }
            phase = 0u;
            has_spine[pu] = true;
        } else if (is_graft_det[v] != 0u) {
            phase = 2u;
        }
        if (phase < last_phase[pu]) {
            return false;
        }
        last_phase[pu] = phase;
    }
    return true;
}

// ============================================================================
// Zero-Alloc Compact Tree HSD Verifier (ALL RT2-D4-01..03, 19 Fixes Built In!)
// ============================================================================

namespace {

inline double lookup_sparse_prob(
    const int32_t* ids,
    const double* probs,
    uint32_t len,
    int32_t tok) noexcept {
    // Coalesces duplicate token IDs cleanly if any caller ever passes them (RT2-D4-02!)
    double sum = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
        if (ids[i] == tok && probs[i] > 0.0 && std::isfinite(probs[i])) {
            sum += probs[i];
        }
    }
    return sum;
}

inline uint32_t sample_target_with_residual(
    const int32_t* t_ids,
    const double* t_probs,
    uint32_t t_len,
    const int32_t* q_ids,
    const double* q_probs,
    uint32_t q_len,
    double log_rho,
    bool has_q,
    double u,
    double* scratch_raw,
    const uint8_t* blocked = nullptr) noexcept {
    double z = 0.0;
    double comp = 0.0;
    for (uint32_t i = 0; i < t_len; ++i) {
        if (blocked != nullptr && blocked[i] != 0u) {
            scratch_raw[i] = 0.0;
            continue;
        }
        const double pj = (t_probs[i] > 0.0 && std::isfinite(t_probs[i])) ? t_probs[i] : 0.0;
        double r = pj;
        if (has_q && pj > 0.0) {
            const double qj = lookup_sparse_prob(q_ids, q_probs, q_len, t_ids[i]);
            if (std::isinf(log_rho) && log_rho < 0.0) {
                r = pj;
            } else if (log_rho > 0.0) {
                const double inv_rho = exp_fp64_scalar(-log_rho);
                const double sub = (qj > 0.0 && inv_rho > 0.0) ? (qj * inv_rho) : 0.0;
                r = (pj > sub) ? (pj - sub) : 0.0;
            } else {
                const double rho = exp_fp64_scalar(log_rho);
                const double sub = (qj > 0.0) ? qj : 0.0;
                r = (rho * pj > sub) ? (rho * pj - sub) : 0.0;
            }
        }
        scratch_raw[i] = r;
        const double t = z + r;
        comp += (std::abs(z) >= std::abs(r)) ? ((z - t) + r) : ((r - t) + z);
        z = t;
    }
    const double tot = z + comp;
    if (!(tot > 0.0 && std::isfinite(tot))) {
        return sample_discrete_zero_alloc(t_probs, t_len, u);
    }
    // Direct division / tot (NEVER inv_z = 1.0 / tot, fixing subnormal overflow at log_w = -720!)
    const double target = u;
    double acc = 0.0;
    double ac = 0.0;
    uint32_t last_pos = 0u;
    for (uint32_t i = 0; i < t_len; ++i) {
        if (scratch_raw[i] > 0.0) {
            last_pos = i;
            const double pv = scratch_raw[i] / tot;
            const double t = acc + pv;
            ac += (std::abs(acc) >= std::abs(pv)) ? ((acc - t) + pv) : ((pv - t) + acc);
            acc = t;
            if ((acc + ac) > target) {
                return i;
            }
        }
    }
    return last_pos;
}

inline int32_t sample_remove_and_renorm(
    const int32_t* ids,
    const double* probs,
    uint32_t len,
    const uint8_t* blocked,
    double u,
    double* scratch_raw) noexcept {
    double tot = 0.0;
    double comp = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
        const double p = (blocked[i] == 0u && probs[i] > 0.0 && std::isfinite(probs[i]))
            ? probs[i]
            : 0.0;
        scratch_raw[i] = p;
        const double t = tot + p;
        comp += (std::abs(tot) >= std::abs(p)) ? ((tot - t) + p) : ((p - t) + tot);
        tot = t;
    }
    tot += comp;
    if (!(tot > 0.0 && std::isfinite(tot))) {
        return -1;
    }
    uint32_t last_pos = 0u;
    double acc = 0.0;
    double ac = 0.0;
    for (uint32_t i = 0; i < len; ++i) {
        if (scratch_raw[i] > 0.0) {
            last_pos = i;
            const double pv = scratch_raw[i] / tot; // direct / tot (no subnormal inv_z!)
            const double t = acc + pv;
            ac += (std::abs(acc) >= std::abs(pv)) ? ((acc - t) + pv) : ((pv - t) + acc);
            acc = t;
            if ((acc + ac) > u) {
                return ids[i];
            }
        }
    }
    return ids[last_pos];
}

} // namespace

void tree_hsd_verify_step_compact_with_u(
    const TreeHSDInput& hsd,
    uint32_t seq_idx,
    const double* const* target_probs_per_node,
    const int32_t* const* target_ids_per_node,
    const uint32_t* target_lens,
    const double* u_draws,
    uint32_t u_draws_len,
    uint64_t rng_seed,
    uint32_t step_id,
    uint32_t slot_id,
    CompactTreeHSDOutput& out) noexcept {
    out.accepted_len = 0u;
    out.bonus_token = -1;
    out.stop_node = 0;
    out.duplicate_siblings_blocked = 0;
    out.graft_terminated = false;
    out.used_fallback_det = false;

    if (seq_idx >= hsd.num_seqs) {
        return;
    }
    const uint32_t base = hsd.row_start[seq_idx];
    const uint32_t end = hsd.row_start[seq_idx + 1u];
    if (end <= base || end > kDflyMaxTotalM) {
        return;
    }
    const uint32_t N = end - base;
    if (N > kDflyMaxTreeNodes) {
        return;
    }

    // Build zero-alloc intrusive child lists with strict DAG check (0 <= p < v) & dup-sib dedup
    uint16_t child_head[kDflyMaxTreeNodes];
    uint16_t child_tail[kDflyMaxTreeNodes];
    uint16_t next_sib[kDflyMaxTreeNodes];
    for (uint32_t i = 0; i < N; ++i) {
        child_head[i] = kDflyInvalidIdx;
        child_tail[i] = kDflyInvalidIdx;
        next_sib[i] = kDflyInvalidIdx;
    }
    for (uint32_t v = 1u; v < N; ++v) {
        const int32_t p = hsd.parents[base + v];
        if (p < 0 || static_cast<uint32_t>(p) >= v) {
            continue;
        }
        const uint32_t pu = static_cast<uint32_t>(p);
        const int32_t tok = hsd.token_ids[base + v];
        bool dup = false;
        for (uint16_t c = child_head[pu]; c != kDflyInvalidIdx; c = next_sib[c]) {
            if (hsd.token_ids[base + c] == tok) {
                dup = true;
                break;
            }
        }
        if (dup) {
            ++out.duplicate_siblings_blocked;
            continue;
        }
        const bool is_spine = (hsd.is_spine_first[base + v] != 0u) && (hsd.is_graft_det[base + v] == 0u);
        if (child_head[pu] == kDflyInvalidIdx) {
            child_head[pu] = static_cast<uint16_t>(v);
            child_tail[pu] = static_cast<uint16_t>(v);
        } else if (is_spine) {
            // Partition spine_first strictly at child_head[pu] (matching o3b_spec_host.cpp:832-855)
            next_sib[v] = child_head[pu];
            child_head[pu] = static_cast<uint16_t>(v);
        } else {
            next_sib[child_tail[pu]] = static_cast<uint16_t>(v);
            child_tail[pu] = static_cast<uint16_t>(v);
        }
    }

    // Fail closed if any node exceeds kDflyMaxTargetSupport (512u) — ZERO silent truncation!
    if (target_lens != nullptr) {
        for (uint32_t i = 0; i < N; ++i) {
            if (target_lens[i] > kDflyMaxTargetSupport) {
                out.used_fallback_det = true;
                return;
            }
        }
    }

    // Local stack scratch (supports full O3B-P4 S <= 512u sparse target support, zero heap alloc!)
    double scratch_raw[kDflyMaxTargetSupport];
    uint8_t blocked_t[kDflyMaxTargetSupport];
    uint32_t draw_ctr = 0u;
    bool u_oob = false;
    auto next_u = [&](uint32_t node_u) noexcept {
        const uint32_t idx = draw_ctr++;
        if (u_draws != nullptr) {
            if (idx < u_draws_len) {
                return u_draws[idx];
            }
            u_oob = true;
            return 1.0;
        }
        return philox_uniform_fp64(rng_seed, slot_id, step_id, node_u, idx);
    };
    auto finalize_u_check = [&]() noexcept {
        if (u_oob) {
            out.used_fallback_det = true;
        }
    };

    out.accepted_nodes[out.accepted_len++] = 0;
    uint32_t cur = 0u;
    uint32_t cur_tlen = (target_lens != nullptr) ? target_lens[cur] : 0u;

    while (true) {
        if (child_head[cur] == kDflyInvalidIdx) {
            out.stop_node = static_cast<int32_t>(cur);
            if (cur_tlen > 0u) {
                const uint32_t idx = sample_discrete_zero_alloc(
                    target_probs_per_node[cur], cur_tlen, next_u(cur));
                out.bonus_token = target_ids_per_node[cur][idx];
            }
            finalize_u_check();
            return;
        }

        // Partition children of cur: spine_first + secondary siblings
        uint16_t first_child = child_head[cur];
        const bool has_spine = (hsd.is_spine_first[base + first_child] != 0u)
            && (hsd.is_graft_det[base + first_child] == 0u);

        if (has_spine) {
            // Walk primary spine
            uint32_t spine[kDflyMaxTreeNodes];
            uint32_t spine_len = 0u;
            double spine_lw[kDflyMaxTreeNodes + 1u];
            double spine_w[kDflyMaxTreeNodes + 1u];
            spine[spine_len++] = cur;
            spine_lw[0] = 0.0;
            spine_w[0] = 1.0;

            uint32_t node = cur;
            uint32_t nxt = first_child;
            while (nxt != kDflyInvalidIdx) {
                const CompactQRow& qrow = hsd.q_rows[base + node];
                const int32_t tok_n = hsd.token_ids[base + nxt];
                const uint32_t tlen_n = (target_lens != nullptr) ? target_lens[node] : 0u;
                const double pc = (tlen_n > 0u)
                    ? lookup_sparse_prob(target_ids_per_node[node], target_probs_per_node[node], tlen_n, tok_n)
                    : 0.0;
                const double qc = lookup_sparse_prob(qrow.ids, qrow.probs, qrow.len, tok_n);
                if (pc > 0.0 && qc > 0.0 && std::isfinite(spine_lw[spine_len - 1u])) {
                    double nl = spine_lw[spine_len - 1u] + std::log(pc) - std::log(qc);
                    if (nl > 0.0) {
                        nl = 0.0;
                    }
                    spine_lw[spine_len] = nl;
                    spine_w[spine_len] = exp_fp64_scalar(nl);
                } else {
                    spine_lw[spine_len] = -std::numeric_limits<double>::infinity();
                    spine_w[spine_len] = 0.0;
                }
                spine[spine_len++] = nxt;
                node = nxt;
                const uint16_t ch = child_head[node];
                if (ch != kDflyInvalidIdx
                    && hsd.is_spine_first[base + ch] != 0u
                    && hsd.is_graft_det[base + ch] == 0u) {
                    nxt = ch;
                } else {
                    nxt = kDflyInvalidIdx;
                }
            }

            // Full spine accept
            const uint32_t L_s = spine_len - 1u;
            if (next_u(spine[L_s]) < spine_w[L_s]) {
                for (uint32_t k = 1u; k <= L_s; ++k) {
                    out.accepted_nodes[out.accepted_len++] = static_cast<int32_t>(spine[k]);
                }
                cur = spine[L_s];
                cur_tlen = (target_lens != nullptr) ? target_lens[cur] : 0u;
                continue;
            }

            // Backward stop-depth with cancellation-free denom = sum_{Q_d} max(0, Q_d - w_d * P_d) (RT2-D4-02!)
            // MUST start at L_s - 1u (matching o3b_spec_host.cpp:811 d = L - 2): spine[L_s] was
            // already tested above via full-spine accept `u < spine_w[L_s]`.
            bool handled = false;
            for (uint32_t d = (L_s > 1u ? L_s - 1u : 0u); d >= 1u; --d) {
                const uint32_t nd = spine[d];
                const CompactQRow& qrow = hsd.q_rows[base + nd];
                const uint32_t tlen_d = (target_lens != nullptr) ? target_lens[nd] : 0u;
                const double wd = spine_w[d];
                double zd = 0.0, zc = 0.0;
                for (uint32_t i = 0; i < tlen_d; ++i) {
                    const double pj = (target_probs_per_node[nd][i] > 0.0) ? target_probs_per_node[nd][i] : 0.0;
                    const double qj = lookup_sparse_prob(qrow.ids, qrow.probs, qrow.len, target_ids_per_node[nd][i]);
                    const double r = (wd * pj > qj) ? (wd * pj - qj) : 0.0;
                    const double t = zd + r;
                    zc += (std::abs(zd) >= std::abs(r)) ? ((zd - t) + r) : ((r - t) + zd);
                    zd = t;
                }
                zd += zc;
                double dn = 0.0, dc = 0.0;
                double s_q = 0.0, s_qc = 0.0;
                for (uint32_t i = 0; i < qrow.len; ++i) {
                    const double qj = (qrow.probs[i] > 0.0) ? qrow.probs[i] : 0.0;
                    {
                        const double tq = s_q + qj;
                        s_qc += (std::abs(s_q) >= std::abs(qj)) ? ((s_q - tq) + qj) : ((qj - tq) + s_q);
                        s_q = tq;
                    }
                    const double pj = (tlen_d > 0u)
                        ? lookup_sparse_prob(target_ids_per_node[nd], target_probs_per_node[nd], tlen_d, qrow.ids[i])
                        : 0.0;
                    const double r = (qj > wd * pj) ? (qj - wd * pj) : 0.0;
                    const double t = dn + r;
                    dc += (std::abs(dn) >= std::abs(r)) ? ((dn - t) + r) : ((r - t) + dn);
                    dn = t;
                }
                s_q += s_qc;
                dn += dc;
                if (s_q < 1.0) {
                    dn += (1.0 - s_q);
                }
                double p_stop = 0.0;
                if (dn > 0.0 && zd > 0.0) {
                    p_stop = clamp_prob01(zd / dn);
                }
                if (next_u(nd) < p_stop) {
                    for (uint32_t k = 1u; k <= d; ++k) {
                        out.accepted_nodes[out.accepted_len++] = static_cast<int32_t>(spine[k]);
                    }
                    // Test secondary siblings attached to nd directly against residual R_d (o3b:840-849)
                    std::memset(blocked_t, 0, sizeof(blocked_t));
                    bool branched = false;
                    for (uint16_t s = child_head[nd]; s != kDflyInvalidIdx; s = next_sib[s]) {
                        if (hsd.is_spine_first[base + s] != 0u && hsd.is_graft_det[base + s] == 0u) {
                            continue;
                        }
                        const int32_t stok = hsd.token_ids[base + s];
                        double r_num = 0.0;
                        double r_tot = 0.0;
                        for (uint32_t i = 0; i < tlen_d; ++i) {
                            if (blocked_t[i] != 0u) {
                                continue;
                            }
                            const double pj = (target_probs_per_node[nd][i] > 0.0) ? target_probs_per_node[nd][i] : 0.0;
                            const double qj = lookup_sparse_prob(qrow.ids, qrow.probs, qrow.len, target_ids_per_node[nd][i]);
                            const double r = (wd * pj > qj) ? (wd * pj - qj) : 0.0;
                            r_tot += r;
                            if (target_ids_per_node[nd][i] == stok) {
                                r_num += r;
                            }
                        }
                        const double a_prob = (r_tot > 0.0) ? clamp_prob01(r_num / r_tot) : 0.0;
                        if (next_u(s) < a_prob) {
                            out.accepted_nodes[out.accepted_len++] = static_cast<int32_t>(s);
                            cur = s;
                            cur_tlen = (target_lens != nullptr) ? target_lens[cur] : 0u;
                            branched = true;
                            break;
                        }
                        for (uint32_t i = 0; i < tlen_d; ++i) {
                            if (target_ids_per_node[nd][i] == stok) {
                                blocked_t[i] = 1u;
                            }
                        }
                    }
                    if (!branched) {
                        out.stop_node = static_cast<int32_t>(nd);
                        if (tlen_d > 0u) {
                            const uint32_t bi = sample_target_with_residual(
                                target_ids_per_node[nd], target_probs_per_node[nd], tlen_d,
                                qrow.ids, qrow.probs, qrow.len, spine_lw[d], true,
                                next_u(nd), scratch_raw, blocked_t);
                            out.bonus_token = target_ids_per_node[nd][bi];
                        }
                        finalize_u_check();
                        return;
                    }
                    handled = true;
                    break;
                }
            }
            if (handled) {
                continue;
            }
            // Spine rejected back to root `cur`: maintain explicit normalized stack residual
            // res_cur = norm((P_cur - Q_cur)_+) and q_rem = norm(Q_cur \ {c1, seen}) so BOTH
            // RRSw siblings (is_graft_det==0) AND det/Pass-2 f_root siblings (is_graft_det==1)
            // are 0.000-nat exact (matches o3b_spec_host.cpp:840-929)!
            const CompactQRow& qcur = hsd.q_rows[base + cur];
            const uint32_t tlen_c = (target_lens != nullptr) ? target_lens[cur] : 0u;
            double res_cur[kDflyMaxTargetSupport];
            double q_rem_arr[kDflyMaxCandK];
            uint32_t q_len_c = std::min(qcur.len, kDflyMaxCandK);
            double res_z = 0.0, res_c = 0.0;
            for (uint32_t i = 0; i < tlen_c; ++i) {
                const double pj = (target_probs_per_node[cur][i] > 0.0) ? target_probs_per_node[cur][i] : 0.0;
                const double qj = lookup_sparse_prob(qcur.ids, qcur.probs, q_len_c, target_ids_per_node[cur][i]);
                const double rv = (pj > qj) ? (pj - qj) : 0.0;
                res_cur[i] = rv;
                const double t = res_z + rv;
                res_c += (std::abs(res_z) >= std::abs(rv)) ? ((res_z - t) + rv) : ((rv - t) + res_z);
                res_z = t;
            }
            res_z += res_c;
            if (res_z > 0.0 && std::isfinite(res_z)) {
                for (uint32_t i = 0; i < tlen_c; ++i) {
                    res_cur[i] /= res_z; // direct / res_z (subnormal-safe!)
                }
            }
            const int32_t c1_tok = hsd.token_ids[base + first_child];
            double qrem_z = 0.0, qrem_c = 0.0;
            for (uint32_t i = 0; i < q_len_c; ++i) {
                const double qv = (qcur.ids[i] != c1_tok && qcur.probs[i] > 0.0) ? qcur.probs[i] : 0.0;
                q_rem_arr[i] = qv;
                const double t = qrem_z + qv;
                qrem_c += (std::abs(qrem_z) >= std::abs(qv)) ? ((qrem_z - t) + qv) : ((qv - t) + qrem_z);
                qrem_z = t;
            }
            qrem_z += qrem_c;
            if (qrem_z > 0.0 && std::isfinite(qrem_z)) {
                for (uint32_t i = 0; i < q_len_c; ++i) {
                    q_rem_arr[i] /= qrem_z;
                }
            }
            bool branched_root = false;
            bool saw_det_sib = false;
            for (uint16_t s = child_head[cur]; s != kDflyInvalidIdx; s = next_sib[s]) {
                if (s == first_child) {
                    continue;
                }
                const int32_t stok = hsd.token_ids[base + s];
                const bool is_det = (hsd.is_graft_det[base + s] != 0u);
                const double q_rem_s = is_det
                    ? 0.0
                    : lookup_sparse_prob(qcur.ids, q_rem_arr, q_len_c, stok);
                const double r_s = (tlen_c > 0u)
                    ? lookup_sparse_prob(target_ids_per_node[cur], res_cur, tlen_c, stok)
                    : 0.0;
                if (!is_det && q_rem_s > 0.0) {
                    // RRSw sibling (is_graft_det == 0, strictly independent of realized s0!)
                    const double a_rr = clamp_prob01(r_s / q_rem_s);
                    if (next_u(s) < a_rr) {
                        out.accepted_nodes[out.accepted_len++] = static_cast<int32_t>(s);
                        cur = s;
                        cur_tlen = (target_lens != nullptr) ? target_lens[cur] : 0u;
                        branched_root = true;
                        break;
                    }
                    // Exact residual update: res_cur <- norm((res_cur - q_rem)_+)
                    double nz = 0.0, nc = 0.0;
                    for (uint32_t i = 0; i < tlen_c; ++i) {
                        const double qv = lookup_sparse_prob(qcur.ids, q_rem_arr, q_len_c, target_ids_per_node[cur][i]);
                        const double rv = (res_cur[i] > qv) ? (res_cur[i] - qv) : 0.0;
                        res_cur[i] = rv;
                        const double t = nz + rv;
                        nc += (std::abs(nz) >= std::abs(rv)) ? ((nz - t) + rv) : ((rv - t) + nz);
                        nz = t;
                    }
                    nz += nc;
                    if (nz > 0.0 && std::isfinite(nz)) {
                        for (uint32_t i = 0; i < tlen_c; ++i) {
                            res_cur[i] /= nz;
                        }
                    }
                    // Remove stok from q_rem_arr and renormalize
                    double nqz = 0.0, nqc = 0.0;
                    for (uint32_t i = 0; i < q_len_c; ++i) {
                        if (qcur.ids[i] == stok) {
                            q_rem_arr[i] = 0.0;
                        }
                        const double qv = q_rem_arr[i];
                        const double t = nqz + qv;
                        nqc += (std::abs(nqz) >= std::abs(qv)) ? ((nqz - t) + qv) : ((qv - t) + nqz);
                        nqz = t;
                    }
                    nqz += nqc;
                    if (nqz > 0.0 && std::isfinite(nqz)) {
                        for (uint32_t i = 0; i < q_len_c; ++i) {
                            q_rem_arr[i] /= nqz;
                        }
                    }
                } else {
                    if (is_det) {
                        saw_det_sib = true;
                    }
                    // Exact pointwise residual accept (RT2-D4-19: f_root & Pass-2 safe!)
                    const double a_det = clamp_prob01(r_s);
                    if (next_u(s) < a_det) {
                        out.accepted_nodes[out.accepted_len++] = static_cast<int32_t>(s);
                        cur = s;
                        cur_tlen = (target_lens != nullptr) ? target_lens[cur] : 0u;
                        branched_root = true;
                        break;
                    }
                    // Remove stok from both res_cur and q_rem_arr and renormalize
                    double nz = 0.0, nc = 0.0;
                    for (uint32_t i = 0; i < tlen_c; ++i) {
                        if (target_ids_per_node[cur][i] == stok) {
                            res_cur[i] = 0.0;
                        }
                        const double rv = res_cur[i];
                        const double t = nz + rv;
                        nc += (std::abs(nz) >= std::abs(rv)) ? ((nz - t) + rv) : ((rv - t) + nz);
                        nz = t;
                    }
                    nz += nc;
                    if (nz > 0.0 && std::isfinite(nz)) {
                        for (uint32_t i = 0; i < tlen_c; ++i) {
                            res_cur[i] /= nz;
                        }
                    }
                    double nqz = 0.0, nqc = 0.0;
                    for (uint32_t i = 0; i < q_len_c; ++i) {
                        if (qcur.ids[i] == stok) {
                            q_rem_arr[i] = 0.0;
                        }
                        const double qv = q_rem_arr[i];
                        const double t = nqz + qv;
                        nqc += (std::abs(nqz) >= std::abs(qv)) ? ((nqz - t) + qv) : ((qv - t) + nqz);
                        nqz = t;
                    }
                    nqz += nqc;
                    if (nqz > 0.0 && std::isfinite(nqz)) {
                        for (uint32_t i = 0; i < q_len_c; ++i) {
                            q_rem_arr[i] /= nqz;
                        }
                    }
                }
            }
            if (!branched_root) {
                if (saw_det_sib) {
                    out.graft_terminated = true;
                }
                out.stop_node = static_cast<int32_t>(cur);
                if (tlen_c > 0u) {
                    const double rz = neumaier_sum_fp64_inline(res_cur, tlen_c);
                    const uint32_t bi = (rz > 0.0 && std::isfinite(rz))
                        ? sample_discrete_zero_alloc(res_cur, tlen_c, next_u(cur))
                        : sample_discrete_zero_alloc(target_probs_per_node[cur], tlen_c, next_u(cur));
                    out.bonus_token = target_ids_per_node[cur][bi];
                }
                finalize_u_check();
                return;
            }
            continue;
        }

        // Pure deterministic siblings at `cur` (e.g. Pass-2 / SAM / SA graft only)
        const uint32_t tlen_c = (target_lens != nullptr) ? target_lens[cur] : 0u;
        std::memset(blocked_t, 0, sizeof(blocked_t));
        bool accepted_det = false;
        for (uint16_t s = child_head[cur]; s != kDflyInvalidIdx; s = next_sib[s]) {
            const int32_t stok = hsd.token_ids[base + s];
            double p_num = 0.0, p_tot = 0.0;
            for (uint32_t i = 0; i < tlen_c; ++i) {
                if (blocked_t[i] != 0u) {
                    continue;
                }
                const double pj = (target_probs_per_node[cur][i] > 0.0) ? target_probs_per_node[cur][i] : 0.0;
                p_tot += pj;
                if (target_ids_per_node[cur][i] == stok) {
                    p_num += pj;
                }
            }
            const double a_p = (p_tot > 0.0) ? clamp_prob01(p_num / p_tot) : 0.0;
            if (next_u(s) < a_p) {
                out.accepted_nodes[out.accepted_len++] = static_cast<int32_t>(s);
                cur = s;
                cur_tlen = (target_lens != nullptr) ? target_lens[cur] : 0u;
                accepted_det = true;
                break;
            }
            for (uint32_t i = 0; i < tlen_c; ++i) {
                if (target_ids_per_node[cur][i] == stok) {
                    blocked_t[i] = 1u;
                }
            }
        }
        if (!accepted_det) {
            out.graft_terminated = true;
            out.stop_node = static_cast<int32_t>(cur);
            if (tlen_c > 0u) {
                const int32_t btok = sample_remove_and_renorm(
                    target_ids_per_node[cur], target_probs_per_node[cur], tlen_c,
                    blocked_t, next_u(cur), scratch_raw);
                out.bonus_token = (btok >= 0) ? btok : target_ids_per_node[cur][0];
            }
            finalize_u_check();
            return;
        }
    }
}

void tree_hsd_verify_step_compact(
    const TreeHSDInput& hsd,
    uint32_t seq_idx,
    const double* const* target_probs_per_node,
    const int32_t* const* target_ids_per_node,
    const uint32_t* target_lens,
    uint64_t rng_seed,
    uint32_t step_id,
    uint32_t slot_id,
    CompactTreeHSDOutput& out) noexcept {
    tree_hsd_verify_step_compact_with_u(
        hsd, seq_idx, target_probs_per_node, target_ids_per_node, target_lens,
        nullptr, 0u, rng_seed, step_id, slot_id, out);
}

// ============================================================================
// Zero-Alloc TreeBuilder Internal Helpers
// ============================================================================

namespace {

inline double platt_cal(const double platt[4], double raw_conf, bool is_stoch) noexcept {
    const double c = std::clamp(raw_conf, 1e-4, 1.0 - 1e-4);
    const double logit = std::log(c / (1.0 - c));
    const double a = is_stoch ? platt[2] : platt[0];
    const double b = is_stoch ? platt[3] : platt[1];
    const double z = std::clamp(a * logit + b, -12.0, 12.0);
    return std::clamp(1.0 / (1.0 + exp_fp64_scalar(-z)), 0.01, 0.99);
}

inline uint32_t snap_to_nax_tile(uint32_t m_total) noexcept {
    for (uint32_t c : kNaxTileSnaps) {
        if (m_total <= c) {
            return c;
        }
    }
    return kDflyMaxTotalM;
}

inline void build_compact_qrow(
    const int32_t* raw_ids,
    const float* raw_lps,
    uint32_t K,
    double lse_full_val,
    double temperature,
    double top_p,
    uint32_t top_k,
    double min_p,
    CompactQRow& qrow,
    TreeWorkerScratch& ws) noexcept {
    std::memset(&qrow, 0, sizeof(qrow));
    for (uint32_t i = 0; i < kDflyMaxCandK; ++i) {
        qrow.ids[i] = kP9InvalidTokenSentinel;
    }
    if (K == 0u || raw_ids == nullptr || raw_lps == nullptr) {
        return;
    }
    const uint32_t kc = std::min(K, kDflyMaxCandK);
    uint32_t valid_n = 0u;
    double z_max = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < kc; ++i) {
        const int32_t tid = raw_ids[i];
        const float lp = raw_lps[i];
        if (tid >= 0 && tid < kVocabSize && std::isfinite(lp)) {
            ws.tmp_ids[valid_n] = tid;
            ws.tmp_qrem[valid_n] = static_cast<double>(lp);
            if (static_cast<double>(lp) > z_max) {
                z_max = static_cast<double>(lp);
            }
            ++valid_n;
        }
    }
    if (valid_n == 0u || !std::isfinite(z_max)) {
        return;
    }

    // Sort valid candidates descending by log-prob, ascending by token id on tie (insertion sort, zero alloc)
    for (uint32_t i = 1u; i < valid_n; ++i) {
        const int32_t kt = ws.tmp_ids[i];
        const double kz = ws.tmp_qrem[i];
        uint32_t j = i;
        while (j > 0u) {
            const double pz = ws.tmp_qrem[j - 1u];
            const int32_t pt = ws.tmp_ids[j - 1u];
            if (kz > pz || (kz == pz && kt < pt)) {
                ws.tmp_ids[j] = pt;
                ws.tmp_qrem[j] = pz;
                --j;
            } else {
                break;
            }
        }
        ws.tmp_ids[j] = kt;
        ws.tmp_qrem[j] = kz;
    }

    // Deduplicate identical token IDs keeping first (highest) entry
    uint32_t dedup_n = 0u;
    for (uint32_t i = 0; i < valid_n; ++i) {
        bool dup = false;
        for (uint32_t j = 0; j < dedup_n; ++j) {
            if (ws.tmp_ids[j] == ws.tmp_ids[i]) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            ws.tmp_ids[dedup_n] = ws.tmp_ids[i];
            ws.tmp_qrem[dedup_n] = ws.tmp_qrem[i];
            ++dedup_n;
        }
    }

    // Unscaled softmax weights via NEON FP64 exp_fp64_batch
    double shifted[kDflyMaxCandK];
    for (uint32_t i = 0; i < dedup_n; ++i) {
        shifted[i] = ws.tmp_qrem[i] - z_max;
    }
    exp_fp64_batch(shifted, ws.tmp_probs, dedup_n);
    const double raw_sum = neumaier_sum_fp64_inline(ws.tmp_probs, dedup_n);
    const double inv_raw = (raw_sum > 0.0 && std::isfinite(raw_sum)) ? (1.0 / raw_sum) : 0.0;
    const double lse_short = z_max + std::log(std::max(raw_sum, 1e-300));
    const double full_mass = std::isfinite(lse_full_val)
        ? clamp_prob01(exp_fp64_scalar(lse_short - lse_full_val))
        : 1.0;

    // Optional top_p / min_p / top_k prefix truncation (exact rank-0 kept)
    uint32_t keep_n = dedup_n;
    bool filtered = false;
    if (top_p > 0.0 && top_p < 1.0) {
        filtered = true;
        double ma = 0.0, mc = 0.0;
        uint32_t kp = 1u;
        for (uint32_t r = 0; r < keep_n; ++r) {
            if (r > 0u && (ma + mc) >= top_p) {
                kp = r;
                break;
            }
            kp = r + 1u;
            const double pv = ws.tmp_probs[r] * inv_raw;
            const double t = ma + pv;
            mc += (std::abs(ma) >= std::abs(pv)) ? ((ma - t) + pv) : ((pv - t) + ma);
            ma = t;
        }
        keep_n = std::max(1u, kp);
    }
    if (min_p > 0.0 && min_p <= 1.0) {
        filtered = true;
        const double thr = z_max + std::log(min_p);
        uint32_t km = 1u;
        for (uint32_t r = 1u; r < keep_n; ++r) {
            if (ws.tmp_qrem[r] >= thr) {
                km = r + 1u;
            } else {
                break;
            }
        }
        keep_n = std::max(1u, km);
    }
    if (top_k > 0u && top_k < keep_n) {
        filtered = true;
        keep_n = top_k;
    }

    // Apply temperature scaling strictly on surviving support [0..keep_n)
    const double eff_t = (temperature > 0.0) ? temperature : 1.0;
    const double inv_t = 1.0 / eff_t;
    for (uint32_t i = 0; i < keep_n; ++i) {
        shifted[i] = (ws.tmp_qrem[i] - z_max) * inv_t;
    }
    exp_fp64_batch(shifted, ws.tmp_probs, keep_n);
    const double Z = neumaier_sum_fp64_inline(ws.tmp_probs, keep_n);
    if (!(Z > 0.0 && std::isfinite(Z))) {
        return;
    }
    for (uint32_t i = 0; i < keep_n; ++i) {
        qrow.ids[i] = ws.tmp_ids[i];
        qrow.probs[i] = ws.tmp_probs[i] / Z; // direct / Z (subnormal-safe!)
    }
    qrow.len = keep_n;
    qrow.lse_full = lse_full_val;
    qrow.lse_shortlist = lse_short;
    qrow.tail_mass = std::max(0.0, 1.0 - full_mass);
    qrow.max_prob_full = qrow.probs[0] * (filtered ? 1.0 : full_mass);
    qrow.prob_sum_check = neumaier_sum_fp64_inline(qrow.probs, keep_n);
    qrow.flags = kQRowFlagValid
        | (qrow.tail_mass > 1e-12 ? kQRowFlagTailTrunc : 0u)
        | (filtered ? kQRowFlagFiltered : 0u)
        | kQRowFlagShortExact;
}

inline void link_child(UnifiedVerifyNode* nodes, uint16_t parent, uint16_t child) noexcept {
    nodes[child].next_sibling = kDflyInvalidIdx;
    if (nodes[parent].first_child == kDflyInvalidIdx) {
        nodes[parent].first_child = child;
    } else {
        uint16_t cur = nodes[parent].first_child;
        while (nodes[cur].next_sibling != kDflyInvalidIdx) {
            cur = nodes[cur].next_sibling;
        }
        nodes[cur].next_sibling = child;
    }
}

inline bool parent_has_token(
    const UnifiedVerifyNode* nodes,
    uint16_t parent,
    int32_t tok) noexcept {
    for (uint16_t c = nodes[parent].first_child; c != kDflyInvalidIdx; c = nodes[c].next_sibling) {
        if (nodes[c].token_id == tok) {
            return true;
        }
    }
    return false;
}

inline void heap_push(TreeWorkerScratch& ws, const TreeWorkerScratch::HeapEntry& e) noexcept {
    if (ws.heap_size >= kDflyHeapCap) {
        return;
    }
    uint16_t i = ws.heap_size++;
    ws.heap[i] = e;
    while (i > 0u) {
        const uint16_t p = static_cast<uint16_t>((i - 1u) >> 1);
        const auto& a = ws.heap[i];
        const auto& b = ws.heap[p];
        const bool greater = (a.priority > b.priority)
            || (a.priority == b.priority && a.tie_id < b.tie_id);
        if (!greater) {
            break;
        }
        std::swap(ws.heap[i], ws.heap[p]);
        i = p;
    }
}

inline TreeWorkerScratch::HeapEntry heap_pop(TreeWorkerScratch& ws) noexcept {
    const TreeWorkerScratch::HeapEntry top = ws.heap[0];
    const uint16_t n = --ws.heap_size;
    if (n > 0u) {
        ws.heap[0] = ws.heap[n];
        uint16_t i = 0u;
        while (true) {
            const uint16_t l = static_cast<uint16_t>(2u * i + 1u);
            const uint16_t r = static_cast<uint16_t>(l + 1u);
            uint16_t best = i;
            if (l < n) {
                const auto& a = ws.heap[l];
                const auto& b = ws.heap[best];
                if (a.priority > b.priority || (a.priority == b.priority && a.tie_id < b.tie_id)) {
                    best = l;
                }
            }
            if (r < n) {
                const auto& a = ws.heap[r];
                const auto& b = ws.heap[best];
                if (a.priority > b.priority || (a.priority == b.priority && a.tie_id < b.tie_id)) {
                    best = r;
                }
            }
            if (best == i) {
                break;
            }
            std::swap(ws.heap[i], ws.heap[best]);
            i = best;
        }
    }
    return top;
}

struct BuildCtx {
    const DiffusionTopKInput* in;
    Dfly2TreeArena* arena;
    TreeWorkerScratch* scratch_per_thr;
    uint32_t max_scratch_threads;
    std::atomic<uint32_t> busy_mask{0u};
    // Stack-only compact metadata (~1.2 KiB total, ZERO hidden multi-MB TLS page faults!)
    uint32_t req_node_cnt[kDflyMaxFastB]{};
    uint32_t req_dups[kDflyMaxFastB]{};
    uint32_t req_grafts[kDflyMaxFastB]{};
    uint32_t req_nth_used[kDflyMaxFastB]{};
    uint32_t req_heap_used[kDflyMaxFastB]{};
    uint32_t req_pass2_forced[kDflyMaxFastB]{};
    uint32_t req_f9_reserved[kDflyMaxFastB]{};
    uint32_t req_stoch_clamped[kDflyMaxFastB]{};
    uint8_t  req_regime[kDflyMaxFastB]{};
};

inline uint32_t acquire_scratch(BuildCtx& ctx) noexcept {
    while (true) {
        const uint32_t m = ctx.busy_mask.load(std::memory_order_acquire);
        for (uint32_t i = 0; i < ctx.max_scratch_threads; ++i) {
            const uint32_t bit = 1u << i;
            if ((m & bit) == 0u) {
                uint32_t expected = m;
                if (ctx.busy_mask.compare_exchange_weak(
                        expected, m | bit, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return i;
                }
                break;
            }
        }
#if defined(__aarch64__)
        asm volatile("yield");
#endif
    }
}

inline void release_scratch(BuildCtx& ctx, uint32_t idx) noexcept {
    ctx.busy_mask.fetch_and(~(1u << idx), std::memory_order_release);
}

void build_single_request_impl(
    uint32_t b,
    BuildCtx& ctx,
    uint32_t emit_cap,
    bool emit_to_arena) noexcept {
    const DiffusionTopKInput& in = *ctx.in;
    Dfly2TreeArena& arena = *ctx.arena;
    const uint32_t sid = acquire_scratch(ctx);
    TreeWorkerScratch& ws = ctx.scratch_per_thr[sid];

    const uint32_t L = std::min(in.draft_len, kDflyMaxDraftLenL);
    const uint32_t K = std::min(in.cand_k, kDflyMaxCandK);
    const uint32_t N_cap = std::clamp(emit_cap, 1u, kDflyMaxTreeNodes);
    const uint32_t slot_id = in.slot_ids ? static_cast<uint32_t>(in.slot_ids[b]) : b;
    const int32_t root_tok = in.root_tokens ? in.root_tokens[b] : 0;
    const bool is_stoch = in.is_stochastic_row
        ? (in.is_stochastic_row[b] != 0u)
        : (in.is_stochastic != 0u);
    const double temp = in.temperature_row ? static_cast<double>(in.temperature_row[b])
                                           : static_cast<double>(in.temperature);
    const double top_p = in.top_p_row ? static_cast<double>(in.top_p_row[b]) : 1.0;
    const uint32_t top_k = in.top_k_row ? in.top_k_row[b] : 0u;
    const double min_p = in.min_p_row ? static_cast<double>(in.min_p_row[b]) : 0.0;
    const double tau_b = in.tau_est_row ? static_cast<double>(in.tau_est_row[b])
                                        : static_cast<double>(in.tau_est_default);

    const bool use_gbv = is_stoch
        && rellog_ao_gbv_is_enabled(tau_b, in.gbv_k_paths, K, in.q_short_exact != 0u);
    ctx.req_regime[b] = static_cast<uint8_t>(
        use_gbv ? VerifierRegime::kRelLogAoGbv : VerifierRegime::kTreeHsd);

    const GraftDescriptor* graft = (in.enable_graft != 0u && in.grafts != nullptr)
        ? &in.grafts[b]
        : nullptr;
    const bool force_pass2_det = (in.pass2_uses_future_spine != 0u)
        || (graft != nullptr && (graft->pass2_uses_future_spine != 0u || graft->is_f_root_pass2 != 0u));

    // Reset worker state
    ws.heap_size = 0u;
    std::memset(ws.child_cnt, 0, sizeof(ws.child_cnt));
    UnifiedVerifyNode* lnodes = ws.local_nodes;
    std::memset(lnodes, 0, sizeof(UnifiedVerifyNode) * N_cap);

    // Optional direct arena emit base (Phase 2 writes strictly to disjoint [base, base + N_cap))
    const uint32_t arena_base = emit_to_arena ? arena.hsd.row_start[b] : 0u;
    auto write_qrow_for_node = [&](uint32_t node_local, const CompactQRow& qr) noexcept {
        lnodes[node_local].has_q_dist = (qr.flags & kQRowFlagValid) ? 1u : 0u;
        if (emit_to_arena && node_local < N_cap) {
            std::memcpy(&arena.hsd.q_rows[arena_base + node_local], &qr, sizeof(CompactQRow));
        }
    };

    uint32_t n_nodes = 0u;
    uint32_t dups_blk = 0u;
    uint32_t graft_cnt = 0u;
    uint32_t nth_used = 0u;
    uint32_t heap_used = 0u;
    uint32_t pass2_forced = 0u;
    uint32_t f9_reserved = 0u;

    // Root node 0
    lnodes[0].anc_mask = 1ULL;
    lnodes[0].reach_prob = 1.0;
    lnodes[0].score = 0.0;
    lnodes[0].cond_q_prob = 1.0;
    lnodes[0].token_id = (root_tok >= 0 && root_tok < kVocabSize) ? root_tok : 0;
    lnodes[0].parent_idx = kDflyInvalidIdx;
    lnodes[0].depth_r = 0u;
    lnodes[0].local_idx = 0u;
    lnodes[0].first_child = kDflyInvalidIdx;
    lnodes[0].next_sibling = kDflyInvalidIdx;
    lnodes[0].source_kind = static_cast<uint8_t>(TreeSourceKind::kRoot);
    n_nodes = 1u;
    ws.gain_curve[0] = 1.0;

    // Precompute per-depth CompactQRow in worker scratch (100% L1/L2 resident)
    const size_t b_stride_lk = static_cast<size_t>(L) * K;
    for (uint32_t d = 0; d < L; ++d) {
        const int32_t* ids_d = in.tok_ids + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
        const float* lps_d = in.log_probs + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
        const double lse_d = in.lse_full
            ? static_cast<double>(in.lse_full[static_cast<size_t>(b) * L + d])
            : std::numeric_limits<double>::quiet_NaN();
        build_compact_qrow(ids_d, lps_d, K, lse_d, is_stoch ? temp : 1.0, top_p, top_k, min_p,
                           ws.depth_q_cache[d], ws);
    }

    auto make_node = [&](uint16_t par, int32_t tok, double reach, double sc, double cq,
                         uint8_t is_sp, uint8_t is_gd, uint8_t is_rr, uint8_t kind,
                         uint16_t src_c) noexcept -> uint16_t {
        if (n_nodes >= N_cap || tok < 0 || tok >= kVocabSize) {
            return kDflyInvalidIdx;
        }
        if (parent_has_token(lnodes, par, tok)) {
            ++dups_blk;
            return kDflyInvalidIdx;
        }
        const uint16_t idx = static_cast<uint16_t>(n_nodes++);
        UnifiedVerifyNode& nd = lnodes[idx];
        nd.anc_mask = lnodes[par].anc_mask | (1ULL << idx);
        nd.reach_prob = reach;
        nd.score = sc;
        nd.cond_q_prob = cq;
        nd.token_id = tok;
        nd.parent_idx = par;
        nd.depth_r = static_cast<uint16_t>(lnodes[par].depth_r + 1u);
        nd.local_idx = idx;
        nd.first_child = kDflyInvalidIdx;
        nd.next_sibling = kDflyInvalidIdx;
        nd.src_cand_idx = src_c;
        // Enforce Binding Pass-2 Law (RT2-D4-19): any fork v / f_root using future spine => is_graft_det=1!
        uint8_t eff_gd = is_gd;
        uint8_t eff_sp = is_sp;
        uint8_t eff_rr = is_rr;
        if (force_pass2_det && idx > 0u) {
            if (eff_gd == 0u) {
                ++pass2_forced;
            }
            eff_gd = 1u;
            eff_sp = 0u;
            eff_rr = 0u;
        }
        nd.is_spine_first = eff_sp;
        nd.is_graft_det = eff_gd;
        nd.is_rrsw_sib = eff_rr;
        nd.source_kind = kind;
        link_child(lnodes, par, idx);
        ws.child_cnt[par]++;
        ws.gain_curve[idx] = reach;
        return idx;
    };

    if (is_stoch) {
        // ====================================================================
        // MODE 2 (T > 0): F9-Fixed Tree HSD + RRSw + Canonical Child Ordering
        //   1. Reserve ALL RRSw (is_graft_det=0) slots using realization-independent
        //      prior strictly BEFORE sampling s0!
        //   2. When N_cap trims the tree, shrink spine_budget FIRST so F9 RRSw slots
        //      are NEVER truncated ahead of lower-priority deep spine tails!
        //   3. Emit per parent STRICTLY as:
        //      [spine (is_spine_first=1), ...RRSw (0) in draw order..., ...det_graft (1)...]
        // ====================================================================
        uint32_t max_rrsw = std::max(1u, std::min(in.max_rrsw_per_parent, 4u));
        if (N_cap <= 2u) {
            max_rrsw = 0u;
        }

        // Realization-independent prior branch weight (F9 fix — NEVER reads q_rem0[s0]!)
        const CompactQRow& q0 = ws.depth_q_cache[0];
        double prior_branch_0 = 0.0;
        if (in.f9_prior_mode == static_cast<uint8_t>(F9PriorMode::kOneMinusQC1)
            && in.prior_c1_row != nullptr) {
            const int32_t c1 = in.prior_c1_row[b];
            const double qc1 = lookup_sparse_prob(q0.ids, q0.probs, q0.len, c1);
            prior_branch_0 = std::max(0.0, 1.0 - qc1);
        } else if (in.f9_prior_mode == static_cast<uint8_t>(F9PriorMode::kPlattConfRaw)
                   && in.conf_raw != nullptr) {
            const double cr = static_cast<double>(in.conf_raw[static_cast<size_t>(b) * L]);
            prior_branch_0 = std::max(0.0, 1.0 - platt_cal(arena.platt_params, cr, true));
        } else {
            prior_branch_0 = std::max(0.0, 1.0 - q0.max_prob_full);
        }
        // Pre-reserve RRSw budget slots at root strictly BEFORE drawing s0!
        const uint32_t root_rrsw_slots = (q0.len > 1u && N_cap > 2u && !force_pass2_det)
            ? std::min(std::min(max_rrsw, q0.len - 1u), N_cap - 2u)
            : 0u;
        f9_reserved += root_rrsw_slots;
        const uint32_t spine_budget = (N_cap > 1u + root_rrsw_slots)
            ? std::min(L, N_cap - 1u - root_rrsw_slots)
            : 0u;

        // Assign root's Q_short row (for verification against child tokens)
        write_qrow_for_node(0u, q0);

        // Sample primary spine s0 -> s_{spine_budget-1} using Philox4x32-10
        int32_t root_s0_tok = -1;
        uint16_t cur_par = 0u;
        double cur_reach = 1.0;
        for (uint32_t d = 0; d < spine_budget && n_nodes < N_cap; ++d) {
            const CompactQRow& qd = ws.depth_q_cache[d];
            if ((qd.flags & kQRowFlagValid) == 0u || qd.len == 0u) {
                break;
            }
            const double u_sp = philox_uniform_fp64(in.rng_seed, slot_id, in.step_id, cur_par, d);
            const uint32_t pick = sample_discrete_zero_alloc(qd.probs, qd.len, u_sp);
            const int32_t tok = qd.ids[pick];
            // Realization-independent reach estimate using max_prob_full (NEVER realized q[pick]!)
            double p_step = 0.40 + 0.52 * qd.max_prob_full;
            if (in.conf_raw != nullptr) {
                const double cr = static_cast<double>(in.conf_raw[static_cast<size_t>(b) * L + d]);
                p_step = 0.5 * p_step + 0.5 * platt_cal(arena.platt_params, cr, true);
            }
            cur_reach *= p_step;
            const uint16_t nid = make_node(
                cur_par, tok, cur_reach, cur_reach, qd.probs[pick],
                force_pass2_det ? 0u : 1u,
                force_pass2_det ? 1u : 0u,
                0u,
                static_cast<uint8_t>(force_pass2_det ? TreeSourceKind::kPass2Fork : TreeSourceKind::kDiffusion),
                static_cast<uint16_t>(d));
            if (nid == kDflyInvalidIdx) {
                break;
            }
            if (d == 0u) {
                root_s0_tok = tok;
            }
            if (d + 1u < L) {
                write_qrow_for_node(nid, ws.depth_q_cache[d + 1u]);
            }
            cur_par = nid;
        }

        // Now draw the pre-reserved RRSw siblings at root 0 from Q_0 \ {s0, prior drawn}
        // Strictly ordered immediately after spine_first (canonical phase 1!)
        if (root_rrsw_slots > 0u && root_s0_tok >= 0 && (q0.flags & kQRowFlagValid) != 0u) {
            double qrem[kDflyMaxCandK];
            for (uint32_t j = 0; j < q0.len; ++j) {
                qrem[j] = (q0.ids[j] == root_s0_tok) ? 0.0 : q0.probs[j];
            }
            for (uint32_t rs = 0; rs < root_rrsw_slots && n_nodes < N_cap; ++rs) {
                const double zrem = neumaier_sum_fp64_inline(qrem, q0.len);
                if (!(zrem > 0.0 && std::isfinite(zrem))) {
                    break;
                }
                const double u_rr = philox_uniform_fp64(
                    in.rng_seed, slot_id, in.step_id, 0u, 0x1000u + rs);
                const uint32_t sp = sample_discrete_zero_alloc(qrem, q0.len, u_rr);
                const int32_t stok = q0.ids[sp];
                const double cq = qrem[sp] / zrem;
                qrem[sp] = 0.0;
                const double rr_reach = std::clamp(prior_branch_0 * 0.5, 0.05, 0.25);
                const uint16_t sid_node = make_node(
                    0u, stok, rr_reach, rr_reach, cq,
                    0u, 0u, 1u, static_cast<uint8_t>(TreeSourceKind::kDiffusion),
                    static_cast<uint16_t>(sp));
                if (sid_node != kDflyInvalidIdx && L > 1u) {
                    write_qrow_for_node(sid_node, ws.depth_q_cache[1]);
                }
            }
        }

        // Optional deterministic grafts (phase 2, STRICTLY AFTER spine and RRSw!)
        if (graft != nullptr && n_nodes < N_cap) {
            const bool g_has_sa = (graft->sa_sam_tokens != nullptr && graft->sa_sam_len > 0u);
            if (g_has_sa) {
                uint16_t anchor = 0u;
                uint16_t off = 0u;
                if (graft->allow_prefix_fuse != 0u) {
                    while (off < graft->sa_sam_len) {
                        uint16_t match = kDflyInvalidIdx;
                        for (uint16_t c = lnodes[anchor].first_child;
                             c != kDflyInvalidIdx;
                             c = lnodes[c].next_sibling) {
                            if (lnodes[c].token_id == graft->sa_sam_tokens[off]) {
                                match = c;
                                break;
                            }
                        }
                        if (match == kDflyInvalidIdx) {
                            break;
                        }
                        anchor = match;
                        ++off;
                    }
                }
                const uint8_t kind = static_cast<uint8_t>(
                    (graft->pass2_uses_future_spine != 0u || graft->is_f_root_pass2 != 0u)
                        ? TreeSourceKind::kPass2Fork
                        : TreeSourceKind::kSamSaGraft);
                for (; off < graft->sa_sam_len && n_nodes < N_cap; ++off) {
                    const uint16_t gn = make_node(
                        anchor, graft->sa_sam_tokens[off],
                        std::max(0.05, graft->sa_sam_p_emp * 0.5),
                        std::max(0.05, graft->sa_sam_p_emp * 0.5),
                        0.0, 0u, 1u, 0u, kind, off);
                    if (gn == kDflyInvalidIdx) {
                        break;
                    }
                    ++graft_cnt;
                    anchor = gn;
                }
            }
        }
    } else {
        // ====================================================================
        // MODE 1 (T = 0): TAPS-DARTree / DDTree / DSpark Greedy Bigram Walk
        //   (Whole-chain Viterbi explicitly BANNED!)
        //   Branch 1: Monotone DARTree std::nth_element fast path
        //   Branch 2: Fixed-capacity stack binary max-heap (kDflyHeapCap=128)
        // ====================================================================
        const bool can_wave2_aibt = (in.hidden_proj != nullptr)
            && (in.pred_codebook != nullptr)
            && (in.succ_codebook != nullptr)
            && (in.codebook_dim > 0u)
            && (in.codebook_vocab > 0u);
        const bool use_nth_fast = (in.edge_is_monotone != 0u)
            && (in.post_softcap == 0.0f)
            && (graft == nullptr)
            && !can_wave2_aibt
            && (L > 0u && K > 0u);

        if (use_nth_fast) {
            nth_used = 1u;
            // Construct candidate cumulative log-score buffer on stack (max L*K <= 256)
            struct CandRec {
                float cum_score;
                uint16_t depth;
                uint16_t k_idx;
                int32_t tok;
            };
            CandRec cands[kDflyMaxCandSlots];
            uint32_t c_cnt = 0u;
            float spine_cum = 0.0f;
            for (uint32_t d = 0; d < L && c_cnt < kDflyMaxCandSlots; ++d) {
                const float* lps_d = in.log_probs + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
                const int32_t* ids_d = in.tok_ids + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
                const float* es_d = in.edge_scores
                    ? (in.edge_scores + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K)
                    : nullptr;
                float best_step = -std::numeric_limits<float>::infinity();
                for (uint32_t k = 0; k < K && c_cnt < kDflyMaxCandSlots; ++k) {
                    const int32_t t = ids_d[k];
                    if (t < 0 || t >= kVocabSize || !std::isfinite(lps_d[k])) {
                        continue;
                    }
                    const float step_s = std::min(0.0f, lps_d[k] + (es_d ? es_d[k] : 0.0f));
                    if (step_s > best_step) {
                        best_step = step_s;
                    }
                    cands[c_cnt++] = CandRec{
                        spine_cum + step_s, static_cast<uint16_t>(d + 1u), static_cast<uint16_t>(k), t
                    };
                }
                if (std::isfinite(best_step)) {
                    spine_cum += best_step;
                }
            }
            const uint32_t take = std::min(N_cap - 1u, c_cnt);
            if (take < c_cnt) {
                std::nth_element(cands, cands + take, cands + c_cnt,
                                 [](const CandRec& a, const CandRec& c) {
                                     if (a.cum_score != c.cum_score) {
                                         return a.cum_score > c.cum_score;
                                     }
                                     if (a.depth != c.depth) {
                                         return a.depth < c.depth;
                                     }
                                     return a.k_idx < c.k_idx;
                                 });
            }
            std::sort(cands, cands + take, [](const CandRec& a, const CandRec& c) {
                if (a.depth != c.depth) {
                    return a.depth < c.depth;
                }
                if (a.cum_score != c.cum_score) {
                    return a.cum_score > c.cum_score;
                }
                return a.k_idx < c.k_idx;
            });
            uint16_t depth_head[kDflyMaxDraftLenL + 1u];
            depth_head[0] = 0u;
            for (uint32_t d = 1u; d <= L; ++d) {
                depth_head[d] = kDflyInvalidIdx;
            }
            for (uint32_t i = 0; i < take && n_nodes < N_cap; ++i) {
                const uint16_t par = (depth_head[cands[i].depth - 1u] != kDflyInvalidIdx)
                    ? depth_head[cands[i].depth - 1u]
                    : 0u;
                const uint8_t is_first = (ws.child_cnt[par] == 0u) ? 1u : 0u;
                const double reach = exp_fp64_scalar(std::min(0.0, static_cast<double>(cands[i].cum_score)));
                const uint16_t nid = make_node(
                    par, cands[i].tok, reach, static_cast<double>(cands[i].cum_score),
                    0.0, is_first, is_first ? 0u : 1u, 0u,
                    static_cast<uint8_t>(TreeSourceKind::kEdgeCond), cands[i].k_idx);
                if (nid != kDflyInvalidIdx && depth_head[cands[i].depth] == kDflyInvalidIdx) {
                    depth_head[cands[i].depth] = nid;
                }
            }
        } else {
            // Stack binary max-heap greedy bigram walk (Wave-1 DDTree/DSpark or Wave-2 1-GEMM A_i B_i^T!)
            auto push_depth_candidates = [&](uint16_t par_local, uint32_t d, double par_score) noexcept {
                if (d >= L) {
                    return;
                }
                const int32_t* ids_d = in.tok_ids + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
                const float* lps_d = in.log_probs + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
                float scored[kDflyMaxCandK];
                if (can_wave2_aibt) {
                    const float* hproj = in.hidden_proj
                        + (static_cast<size_t>(b) * L + d) * in.codebook_dim;
                    score_wave2_aibt_edges(
                        hproj, in.pred_codebook, in.succ_codebook,
                        lnodes[par_local].token_id, ids_d, lps_d, K,
                        in.codebook_dim, in.codebook_vocab, in.post_softcap, scored);
                } else {
                    const float* es_d = in.edge_scores
                        ? (in.edge_scores + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K)
                        : nullptr;
                    for (uint32_t k = 0; k < K; ++k) {
                        float sc = lps_d[k] + (es_d ? es_d[k] : 0.0f);
                        if (in.post_softcap > 0.0f) {
                            sc = in.post_softcap * std::tanh(sc / in.post_softcap);
                        }
                        scored[k] = sc;
                    }
                }
                const uint32_t br = std::min(K, 4u);
                for (uint32_t k = 0; k < br; ++k) {
                    const int32_t tok = ids_d[k];
                    if (tok < 0 || tok >= kVocabSize || !std::isfinite(scored[k])) {
                        continue;
                    }
                    TreeWorkerScratch::HeapEntry e{};
                    e.priority = static_cast<float>(par_score) + scored[k];
                    e.tie_id = (d << 12) | k;
                    e.cand_idx = static_cast<uint16_t>(k);
                    e.parent_local = par_local;
                    e.depth = static_cast<uint16_t>(d + 1u);
                    e.is_prim = (k == 0u) ? 1u : 0u;
                    e.source = static_cast<uint8_t>(
                        (can_wave2_aibt || in.edge_scores != nullptr)
                            ? TreeSourceKind::kEdgeCond
                            : TreeSourceKind::kDiffusion);
                    heap_push(ws, e);
                }
            };

            push_depth_candidates(0u, 0u, 0.0);
            while (n_nodes < N_cap && ws.heap_size > 0u) {
                const auto e = heap_pop(ws);
                const uint32_t d = static_cast<uint32_t>(e.depth - 1u);
                const int32_t* ids_d = in.tok_ids + static_cast<size_t>(b) * b_stride_lk + static_cast<size_t>(d) * K;
                const int32_t tok = ids_d[e.cand_idx];
                const double reach = exp_fp64_scalar(std::min(0.0, static_cast<double>(e.priority)));
                const uint8_t is_first = (ws.child_cnt[e.parent_local] == 0u) ? 1u : 0u;
                const uint16_t nid = make_node(
                    e.parent_local, tok, reach, static_cast<double>(e.priority), 0.0,
                    is_first, is_first ? 0u : 1u, 0u, e.source, e.cand_idx);
                if (nid != kDflyInvalidIdx) {
                    ++heap_used;
                    push_depth_candidates(nid, d + 1u, static_cast<double>(e.priority));
                }
            }
        }

        // Optional deterministic SAM/SA graft at T=0
        if (graft != nullptr && graft->sa_sam_tokens != nullptr && graft->sa_sam_len > 0u && n_nodes < N_cap) {
            uint16_t anchor = 0u;
            uint16_t off = 0u;
            if (graft->allow_prefix_fuse != 0u) {
                while (off < graft->sa_sam_len) {
                    uint16_t match = kDflyInvalidIdx;
                    for (uint16_t c = lnodes[anchor].first_child;
                         c != kDflyInvalidIdx;
                         c = lnodes[c].next_sibling) {
                        if (lnodes[c].token_id == graft->sa_sam_tokens[off]) {
                            match = c;
                            break;
                        }
                    }
                    if (match == kDflyInvalidIdx) {
                        break;
                    }
                    anchor = match;
                    ++off;
                }
            }
            for (; off < graft->sa_sam_len && n_nodes < N_cap; ++off) {
                const uint16_t gn = make_node(
                    anchor, graft->sa_sam_tokens[off],
                    std::max(0.05, graft->sa_sam_p_emp),
                    std::log(std::max(0.05, graft->sa_sam_p_emp)),
                    0.0, 0u, 1u, 0u, static_cast<uint8_t>(TreeSourceKind::kSamSaGraft), off);
                if (gn == kDflyInvalidIdx) {
                    break;
                }
                ++graft_cnt;
                anchor = gn;
            }
        }
    }

    // Store per-request metadata (zero TLS!). Phase 2 writes directly to arena.
    ctx.req_node_cnt[b] = n_nodes;
    ctx.req_dups[b] = dups_blk;
    ctx.req_grafts[b] = graft_cnt;
    ctx.req_nth_used[b] = nth_used;
    ctx.req_heap_used[b] = heap_used;
    ctx.req_pass2_forced[b] = pass2_forced;
    ctx.req_f9_reserved[b] = f9_reserved;
    ctx.req_stoch_clamped[b] = 0u;
    if (!emit_to_arena) {
        arena.gain_len[b] = n_nodes;
        const uint32_t base_floor = is_stoch
            ? std::max(2u, in.min_nodes_stoch)
            : std::max(1u, in.min_nodes_det);
        // Protect F9-pre-reserved RRSw slots ahead of deep spine tails!
        const uint32_t f9_floor = (is_stoch && f9_reserved > 0u) ? (2u + f9_reserved) : base_floor;
        arena.min_r[b] = std::min(std::max(base_floor, f9_floor), n_nodes);
        arena.max_r[b] = n_nodes;
        std::memcpy(arena.gain_curves[b], ws.gain_curve, sizeof(double) * n_nodes);
    } else {
        const int32_t bpos = in.base_pos ? in.base_pos[b] : 0;
        V41VerifyStageSlotHeader& sh = arena.local_stage_hdrs[b];
        std::memset(&sh, 0, sizeof(sh));
        sh.base_pos = bpos;
        sh.slot_id = static_cast<uint16_t>(slot_id);
        sh.R = static_cast<uint16_t>(n_nodes);
        sh.flags = 3u;

        uint32_t is_tree = 0u;
        for (uint32_t i = 0; i < n_nodes; ++i) {
            const uint32_t g = arena_base + i;
            UnifiedVerifyNode nd = lnodes[i];
            nd.global_row = static_cast<uint16_t>(g);
            arena.nodes[g] = nd;

            arena.hsd.token_ids[g] = nd.token_id;
            arena.hsd.parents[g] = (nd.parent_idx == kDflyInvalidIdx)
                ? -1
                : static_cast<int32_t>(nd.parent_idx);
            arena.hsd.is_spine_first[g] = nd.is_spine_first;
            arena.hsd.is_graft_det[g] = nd.is_graft_det;
            arena.hsd.is_rrsw_sib[g] = nd.is_rrsw_sib;
            if (nd.has_q_dist == 0u) {
                std::memset(&arena.hsd.q_rows[g], 0, sizeof(CompactQRow));
            }

            sh.anc_mask[i] = nd.anc_mask;
            sh.parent_idx[i] = nd.parent_idx;
            sh.depth_r[i] = nd.depth_r;
            sh.token_ids[i] = nd.token_id;
            if (i > 0u && nd.parent_idx != static_cast<uint16_t>(i - 1u)) {
                is_tree = 1u;
            }

            arena.local_step_meta.base.seq_id[g] = static_cast<uint16_t>(b);
            arena.local_step_meta.base.tok_in_seq[g] = static_cast<uint16_t>(nd.depth_r);
            arena.local_step_meta.tree_anc_mask[g] = nd.anc_mask;
            arena.local_step_meta.tree_depth[g] = nd.depth_r;
            arena.local_step_meta.tree_parent[g] = (in.global_parent_meta != 0u && nd.parent_idx != kDflyInvalidIdx)
                ? static_cast<uint16_t>(arena_base + nd.parent_idx)
                : nd.parent_idx;
        }
        // Zero any trailing allocated slots [n_nodes, N_cap) so stale previous-step nodes are never exposed!
        for (uint32_t i = n_nodes; i < N_cap; ++i) {
            const uint32_t g = arena_base + i;
            arena.nodes[g] = UnifiedVerifyNode{};
            arena.hsd.token_ids[g] = 0;
            arena.hsd.parents[g] = -1;
            arena.hsd.is_spine_first[g] = 0u;
            arena.hsd.is_graft_det[g] = 0u;
            arena.hsd.is_rrsw_sib[g] = 0u;
            std::memset(&arena.hsd.q_rows[g], 0, sizeof(CompactQRow));
        }
        sh.is_tree = is_tree;

        arena.local_step_meta.base.slot_id[b] = static_cast<uint16_t>(slot_id);
        arena.local_step_meta.base.seq_offset[b] = arena_base;
        arena.local_step_meta.base.seq_len[b] = n_nodes;
        arena.local_step_meta.base.seq_start_pos[b] = bpos;
        arena.local_step_meta.base.emit_logit_mask[b] = 1u;
        arena.local_step_meta.is_verify_seq[b] = 1u;
    }

    release_scratch(ctx, sid);
}

void build_single_request(int32_t item, void* vctx) noexcept {
    BuildCtx& ctx = *static_cast<BuildCtx*>(vctx);
    const uint32_t N_cap = std::clamp(ctx.in->max_nodes_per_tree, 2u, kDflyMaxTreeNodes);
    build_single_request_impl(static_cast<uint32_t>(item), ctx, N_cap, false);
}

void emit_single_request(int32_t item, void* vctx) noexcept {
    BuildCtx& ctx = *static_cast<BuildCtx*>(vctx);
    const uint32_t b = static_cast<uint32_t>(item);
    build_single_request_impl(b, ctx, ctx.arena->max_r[b], true);
}

} // namespace

void Dfly2TreeBuilder::build_batch(
    const DiffusionTopKInput& in,
    Dfly2TreeArena& arena,
    TreeWorkerScratch* scratch_per_thr,
    uint32_t max_scratch_threads,
    DiffusionTreePlan& out,
    SASAMSpinPool* pool,
    uint32_t num_threads) const noexcept {
    const uint64_t t0 = up5_monotonic_ns();
    std::memset(&out, 0, sizeof(out));

    const uint32_t B = std::min(in.batch_size, kDflyMaxFastB);
    if (B == 0u || scratch_per_thr == nullptr || max_scratch_threads == 0u
        || in.tok_ids == nullptr || in.log_probs == nullptr) {
        return;
    }

    const uint32_t eff_thr = std::clamp(
        std::min(num_threads, std::min(max_scratch_threads, B)), 1u, static_cast<uint32_t>(kMaxSpinThreads));

    // Compact ~1.2 KiB BuildCtx on the stack (ZERO hidden static thread_local TLS page faults!)
    BuildCtx ctx{};
    ctx.in = &in;
    ctx.arena = &arena;
    ctx.scratch_per_thr = scratch_per_thr;
    ctx.max_scratch_threads = max_scratch_threads;
    ctx.busy_mask.store(0u, std::memory_order_relaxed);

    // Phase 1: Per-request tree sizing & gain curves (parallel across SASAMSpinPool if provided)
    if (pool != nullptr && eff_thr > 1u) {
        pool->dispatch_external(static_cast<int32_t>(B), static_cast<int32_t>(eff_thr),
                                build_single_request, &ctx);
    } else {
        for (uint32_t b = 0; b < B; ++b) {
            build_single_request(static_cast<int32_t>(b), &ctx);
        }
    }

    // Exact per-request prefix water-fill / Dinkelbach allocation under total_m_cap (<= 512):
    //   - ZERO global non-topological prefix-skip!
    //   - Handles arbitrary non-monotonic gain_curves without dropping budget!
    //   - Keeps F9-pre-reserved RRSw slots intact whenever m_cap allows!
    const uint32_t m_cap = std::clamp(in.total_m_cap, B, kDflyMaxTotalM);
    const uint32_t per_req_hard_cap = std::max(1u, m_cap / B);
    uint32_t cur_r[kDflyMaxFastB]{};
    uint32_t best_r[kDflyMaxFastB]{};
    uint32_t total_m = 0u;
    for (uint32_t b = 0; b < B; ++b) {
        // Clamp floor strictly so sum_b min_r[b] <= m_cap always holds
        const uint32_t mr = std::min(arena.min_r[b], std::min(ctx.req_node_cnt[b], per_req_hard_cap));
        arena.min_r[b] = mr;
        cur_r[b] = mr;
        best_r[b] = mr;
        total_m += mr;
    }

    double sum_tok = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t r = 0; r < cur_r[b]; ++r) {
            sum_tok += arena.gain_curves[b][r];
        }
    }
    const double d_ms = arena.cost_table.eval_draft_ms(B, in.draft_len);
    double v_ms = arena.cost_table.eval_verify_ms(
        (in.use_tile_snap != 0u) ? snap_to_nax_tile(total_m) : total_m);
    double best_tps = sum_tok / std::max(v_ms + d_ms, 1e-6);

    uint32_t dink_iters = 1u;
    uint32_t cur_m = total_m;
    double cur_tok = sum_tok;
    while (cur_m < m_cap) {
        uint32_t best_b = kDflyMaxFastB;
        double best_gain = -std::numeric_limits<double>::infinity();
        for (uint32_t b = 0; b < B; ++b) {
            if (cur_r[b] < ctx.req_node_cnt[b]) {
                const double g = arena.gain_curves[b][cur_r[b]];
                if (g > best_gain) {
                    best_gain = g;
                    best_b = b;
                }
            }
        }
        if (best_b == kDflyMaxFastB) {
            break;
        }
        cur_r[best_b]++;
        cur_tok += best_gain;
        ++cur_m;
        if (in.enable_dinkelbach != 0u) {
            const uint32_t eval_m = (in.use_tile_snap != 0u) ? snap_to_nax_tile(cur_m) : cur_m;
            const double tps = cur_tok / std::max(arena.cost_table.eval_verify_ms(eval_m) + d_ms, 1e-6);
            ++dink_iters;
            if (tps >= best_tps) {
                best_tps = tps;
                std::memcpy(best_r, cur_r, sizeof(uint32_t) * B);
            }
        } else {
            std::memcpy(best_r, cur_r, sizeof(uint32_t) * B);
        }
    }
    for (uint32_t b = 0; b < B; ++b) {
        arena.max_r[b] = best_r[b];
    }

    // Prefix sum row_start[0..B]
    arena.hsd.num_seqs = B;
    arena.hsd.row_start[0] = 0u;
    for (uint32_t b = 0; b < B; ++b) {
        arena.hsd.row_start[b + 1u] = arena.hsd.row_start[b] + arena.max_r[b];
    }
    arena.hsd.total_nodes = arena.hsd.row_start[B];

    // Update UnifiedStepMeta header (only active fields, zero full-8192 clear!)
    arena.local_step_meta.base.num_seqs = B;
    arena.local_step_meta.base.total_tokens = arena.hsd.total_nodes;
    arena.local_step_meta.m_verify_cap = kDflyMaxTotalM;
    arena.local_step_meta.num_verify_seqs = B;
    arena.local_step_meta.num_prefill_seqs = 0u;
    arena.local_step_meta.unified_flags = 1u | 2u | 4u; // is_verify | has_tree | update_dspark_ring=1!
    std::memset(arena.local_step_meta.base.is_verify_seq_bits, 0,
                sizeof(arena.local_step_meta.base.is_verify_seq_bits));
    for (uint32_t b = 0; b < B; ++b) {
        arena.local_step_meta.base.is_verify_seq_bits[b >> 5] |= (1u << (b & 31u));
        arena.local_step_meta.row_start[b] = arena.hsd.row_start[b];
    }
    arena.local_step_meta.row_start[B] = arena.hsd.total_nodes;

    // Phase 2: Disjoint parallel emission into arena / stage_hdrs / step_meta
    if (pool != nullptr && eff_thr > 1u) {
        pool->dispatch_external(static_cast<int32_t>(B), static_cast<int32_t>(eff_thr),
                                emit_single_request, &ctx);
    } else {
        for (uint32_t b = 0; b < B; ++b) {
            emit_single_request(static_cast<int32_t>(b), &ctx);
        }
    }

    uint32_t r_max_real = 0u;
    uint32_t tot_dups = 0u, tot_grafts = 0u, tot_nth = 0u, tot_heap = 0u;
    uint32_t tot_p2 = 0u, tot_f9 = 0u, tot_clamp = 0u;
    double final_tok = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        out.r_per_req[b] = arena.max_r[b];
        out.regime_per_req[b] = ctx.req_regime[b];
        r_max_real = std::max(r_max_real, arena.max_r[b]);
        tot_dups += ctx.req_dups[b];
        tot_grafts += ctx.req_grafts[b];
        tot_nth += ctx.req_nth_used[b];
        tot_heap += ctx.req_heap_used[b];
        tot_p2 += ctx.req_pass2_forced[b];
        tot_f9 += ctx.req_f9_reserved[b];
        tot_clamp += ctx.req_stoch_clamped[b];
        for (uint32_t r = 0; r < arena.max_r[b]; ++r) {
            final_tok += arena.gain_curves[b][r];
        }
    }

    out.stage_hdrs = arena.local_stage_hdrs;
    out.step_meta = &arena.local_step_meta;
    out.nodes = arena.nodes;
    out.hsd = &arena.hsd;
    out.num_seqs = B;
    out.m_total = arena.hsd.total_nodes;
    out.m_snapped_cap = (in.use_tile_snap != 0u) ? snap_to_nax_tile(out.m_total) : out.m_total;
    out.r_max_realized = r_max_real;
    out.dinkelbach_iters = dink_iters;
    out.total_dups_blocked = tot_dups;
    out.total_graft_nodes = tot_grafts;
    out.stochastic_floor_clamps = tot_clamp;
    out.used_nth_element_fastpath = tot_nth;
    out.used_heap_nodes = tot_heap;
    out.pass2_det_forced = tot_p2;
    out.f9_rrsw_slots_reserved = tot_f9;
    out.pred_verify_ms = arena.cost_table.eval_verify_ms(out.m_snapped_cap);
    out.pred_draft_ms = d_ms;
    out.expected_total_tokens = final_tok;
    out.lambda_tps = final_tok / std::max(out.pred_verify_ms + out.pred_draft_ms, 1e-6);
    out.build_ns = up5_monotonic_ns() - t0;
}

// ============================================================================
// nanobind==3.1.0 Python Bindings (called from o3b_spec_host.cpp NB_MODULE)
// ============================================================================

void bind_up5_dfly2_tree_builder(nb::module_& m) {
    m.def("up5_struct_sizes", []() {
        return std::vector<std::pair<std::string, size_t>>{
            {"CompactQRow", sizeof(CompactQRow)},
            {"CompactQRow_align", alignof(CompactQRow)},
            {"TreeHSDInput", sizeof(TreeHSDInput)},
            {"TreeHSDInput_q_rows_off", offsetof(TreeHSDInput, q_rows)},
            {"TreeWorkerScratch", sizeof(TreeWorkerScratch)},
            {"TreeWorkerScratch_align", alignof(TreeWorkerScratch)},
            {"Dfly2TreeArena", sizeof(Dfly2TreeArena)},
            {"Dfly2TreeArena_align", alignof(Dfly2TreeArena)},
            {"UnifiedVerifyNode", sizeof(UnifiedVerifyNode)},
            {"GraftDescriptor", sizeof(GraftDescriptor)},
            {"DiffusionTopKInput", sizeof(DiffusionTopKInput)},
            {"VerifyCostTable", sizeof(VerifyCostTable)},
            {"RelLogGbvSplitOut", sizeof(RelLogGbvSplitOut)},
            {"GbvVerifyScratch", sizeof(GbvVerifyScratch)},
        };
    });

    m.def("up5_monotonic_ns", &up5_monotonic_ns);
    m.def("philox_uniform_fp64", &philox_uniform_fp64,
          nb::arg("rng_seed"), nb::arg("slot_id"), nb::arg("step_id"),
          nb::arg("node_idx"), nb::arg("draw_group"));
    m.def("exp_fp64_scalar", &exp_fp64_scalar, nb::arg("x"));
    m.def("rellog_ao_gbv_is_enabled", &rellog_ao_gbv_is_enabled,
          nb::arg("tau_est"), nb::arg("k_paths"), nb::arg("k_cand"),
          nb::arg("q_short_exact") = true);

    m.def("exp_fp64_batch_np", [](nb::ndarray<const double, nb::c_contig> x) {
        std::vector<double> out(x.size());
        exp_fp64_batch(x.data(), out.data(), x.size());
        return out;
    }, nb::arg("x"));

    m.def("rellog_ao_gbv_split_np", [](
              nb::ndarray<const double, nb::c_contig> P_d,
              nb::ndarray<const double, nb::c_contig> Q_d,
              double log_y_prev,
              double log_g_prev,
              uint32_t K,
              std::optional<nb::ndarray<const int32_t, nb::c_contig>> tok_ids) {
        const uint32_t V = static_cast<uint32_t>(P_d.size());
        if (V == 0u || V > kDflyMaxCandK) {
            throw std::invalid_argument("rellog_ao_gbv_split_np: V must be in [1, 32]");
        }
        if (static_cast<uint32_t>(Q_d.size()) != V) {
            throw std::invalid_argument("rellog_ao_gbv_split_np: Q_d length must match P_d");
        }
        if (K < kGbvMinPathsK || K > kGbvMaxPathsK) {
            throw std::invalid_argument("rellog_ao_gbv_split_np: K must be in [2, 4]");
        }
        const int32_t* tid_ptr = nullptr;
        if (tok_ids.has_value()) {
            if (static_cast<uint32_t>(tok_ids->size()) != V) {
                throw std::invalid_argument("rellog_ao_gbv_split_np: tok_ids length must match P_d");
            }
            tid_ptr = tok_ids->data();
        }
        auto sc = std::make_unique<GbvVerifyScratch>();
        auto out = std::make_unique<RelLogGbvSplitOut>();
        rellog_ao_gbv_split_zero_alloc(
            P_d.data(), Q_d.data(), tid_ptr, V, log_y_prev, log_g_prev, K, *sc, *out);
        const uint32_t aug_n = 2u * V;
        nb::dict d;
        d["qG_aug"] = std::vector<double>(out->qG_aug, out->qG_aug + aug_n);
        d["P_aug"] = std::vector<double>(out->P_aug, out->P_aug + aug_n);
        d["ly_aug"] = std::vector<double>(out->ly_aug, out->ly_aug + aug_n);
        d["lg_aug"] = std::vector<double>(out->lg_aug, out->lg_aug + aug_n);
        d["side_th"] = std::vector<double>(out->side_th, out->side_th + V);
        d["rank_side"] = std::vector<int32_t>(out->rank_side, out->rank_side + aug_n);
        d["rank_tie"] = std::vector<int32_t>(out->rank_tie, out->rank_tie + aug_n);
        d["aug_id"] = std::vector<uint32_t>(out->aug_id, out->aug_id + aug_n);
        d["inv_f0_f1_violations"] = out->inv_f0_f1_violations;
        d["neg_gap_violations"] = out->neg_gap_violations;
        d["used_closed_form_k2"] = out->used_closed_form_k2;
        d["used_log_shortcut"] = out->used_log_shortcut;
        return d;
    }, nb::arg("P_d"), nb::arg("Q_d"), nb::arg("log_y_prev"), nb::arg("log_g_prev"),
       nb::arg("K"), nb::arg("tok_ids") = std::nullopt);

    m.def("rellog_ao_gbv_verify_chain_np", [](
              nb::ndarray<const double, nb::ndim<2>, nb::c_contig> P_rows,
              nb::ndarray<const double, nb::ndim<2>, nb::c_contig> Q_rows,
              uint32_t K,
              uint64_t rng_seed,
              uint32_t slot_id,
              uint32_t step_id,
              std::optional<nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig>> tok_ids_rows,
              std::optional<nb::ndarray<const int32_t, nb::c_contig>> drafted_toks,
              std::optional<nb::ndarray<const uint8_t, nb::c_contig>> drafted_coins) {
        const uint32_t L = static_cast<uint32_t>(P_rows.shape(0));
        const uint32_t V = static_cast<uint32_t>(P_rows.shape(1));
        if (L == 0u || L > kDflyMaxDraftLenL) {
            throw std::invalid_argument("rellog_ao_gbv_verify_chain_np: L must be in [1, 32]");
        }
        if (V == 0u || V > kDflyMaxCandK) {
            throw std::invalid_argument("rellog_ao_gbv_verify_chain_np: V must be in [1, 32]");
        }
        if (K < kGbvMinPathsK || K > kGbvMaxPathsK) {
            throw std::invalid_argument("rellog_ao_gbv_verify_chain_np: K must be in [2, 4]");
        }
        if (static_cast<uint32_t>(Q_rows.shape(0)) != L
            || static_cast<uint32_t>(Q_rows.shape(1)) != V) {
            throw std::invalid_argument("rellog_ao_gbv_verify_chain_np: Q_rows shape must match P_rows");
        }
        const int32_t* tid_ptr = nullptr;
        if (tok_ids_rows.has_value()) {
            if (static_cast<uint32_t>(tok_ids_rows->shape(0)) != L
                || static_cast<uint32_t>(tok_ids_rows->shape(1)) != V) {
                throw std::invalid_argument("rellog_ao_gbv_verify_chain_np: tok_ids_rows shape must match P_rows");
            }
            tid_ptr = tok_ids_rows->data();
        }
        if (drafted_toks.has_value() != drafted_coins.has_value()) {
            throw std::invalid_argument(
                "rellog_ao_gbv_verify_chain_np: drafted_toks and drafted_coins must both be provided or omitted");
        }
        const int32_t* dt_ptr = nullptr;
        const uint8_t* dc_ptr = nullptr;
        if (drafted_toks.has_value()) {
            if (static_cast<uint32_t>(drafted_toks->size()) != L
                || static_cast<uint32_t>(drafted_coins->size()) != L) {
                throw std::invalid_argument(
                    "rellog_ao_gbv_verify_chain_np: drafted_toks and drafted_coins length must equal L");
            }
            for (uint32_t d = 0; d < L; ++d) {
                if (drafted_coins->data()[d] > 1u) {
                    throw std::invalid_argument(
                        "rellog_ao_gbv_verify_chain_np: drafted_coins values must be 0 or 1");
                }
            }
            dt_ptr = drafted_toks->data();
            dc_ptr = drafted_coins->data();
        }
        auto sc = std::make_unique<GbvVerifyScratch>();
        GbvVerifyOutput out{};
        rellog_ao_gbv_verify_chain(
            P_rows.data(), Q_rows.data(), tid_ptr, L, V, K, rng_seed, slot_id, step_id, *sc, out,
            dt_ptr, dc_ptr);
        if (dt_ptr != nullptr && out.bonus_token == -1 && out.accepted_len == 0u && out.stop_depth == 0) {
            throw std::invalid_argument(
                "rellog_ao_gbv_verify_chain_np: forwarded (tok, coin) not found in aug_id support");
        }
        nb::dict d;
        d["accepted_tokens"] = std::vector<int32_t>(out.accepted_tokens, out.accepted_tokens + out.accepted_len);
        d["accepted_coins"] = std::vector<uint8_t>(out.accepted_coins, out.accepted_coins + out.accepted_len);
        d["bonus_token"] = out.bonus_token;
        d["stop_depth"] = out.stop_depth;
        d["inv_f0_f1_violations"] = out.inv_f0_f1_violations;
        d["neg_gap_violations"] = out.neg_gap_violations;
        d["max_qG_sum_err"] = out.max_qG_sum_err;
        d["max_P_sum_err"] = out.max_P_sum_err;
        d["used_shortcut"] = out.used_shortcut;
        return d;
    }, nb::arg("P_rows"), nb::arg("Q_rows"), nb::arg("K"),
       nb::arg("rng_seed"), nb::arg("slot_id") = 0u, nb::arg("step_id") = 0u,
       nb::arg("tok_ids_rows") = std::nullopt,
       nb::arg("drafted_toks") = std::nullopt,
       nb::arg("drafted_coins") = std::nullopt);

    m.def("score_wave2_aibt_edges_np", [](
              nb::ndarray<const float, nb::c_contig> hidden_proj,
              nb::ndarray<const float, nb::ndim<2>, nb::c_contig> pred_cb,
              nb::ndarray<const float, nb::ndim<2>, nb::c_contig> succ_cb,
              int32_t pred_tok,
              nb::ndarray<const int32_t, nb::c_contig> cand_toks,
              nb::ndarray<const float, nb::c_contig> unary_scores,
              float post_softcap) {
        const uint32_t K = static_cast<uint32_t>(cand_toks.size());
        const uint32_t D_cb = static_cast<uint32_t>(hidden_proj.size());
        const uint32_t V_cb = static_cast<uint32_t>(pred_cb.shape(0));
        if (D_cb == 0u || static_cast<uint32_t>(pred_cb.shape(1)) != D_cb) {
            throw std::invalid_argument("score_wave2_aibt_edges_np: pred_cb.shape(1) must equal hidden_proj size");
        }
        if (V_cb == 0u
            || static_cast<uint32_t>(succ_cb.shape(0)) != V_cb
            || static_cast<uint32_t>(succ_cb.shape(1)) != D_cb) {
            throw std::invalid_argument("score_wave2_aibt_edges_np: succ_cb shape must match pred_cb (V_cb, D_cb)");
        }
        if (static_cast<uint32_t>(unary_scores.size()) != K) {
            throw std::invalid_argument("score_wave2_aibt_edges_np: unary_scores size must equal cand_toks size");
        }
        std::vector<float> out(K);
        score_wave2_aibt_edges(
            hidden_proj.data(), pred_cb.data(), succ_cb.data(),
            pred_tok, cand_toks.data(), unary_scores.data(),
            K, D_cb, V_cb, post_softcap, out.data());
        return out;
    }, nb::arg("hidden_proj"), nb::arg("pred_cb"), nb::arg("succ_cb"),
       nb::arg("pred_tok"), nb::arg("cand_toks"), nb::arg("unary_scores"),
       nb::arg("post_softcap") = 0.0f);

    auto run_tree_hsd_np = [](
        const std::vector<int32_t>& token_ids,
        const std::vector<int32_t>& parents,
        const std::vector<uint8_t>& is_spine_first,
        const std::vector<uint8_t>& is_graft_det,
        const std::vector<uint8_t>& is_rrsw_sib,
        const std::vector<std::vector<int32_t>>& q_ids,
        const std::vector<std::vector<double>>& q_probs,
        const std::vector<std::vector<int32_t>>& target_ids,
        const std::vector<std::vector<double>>& target_probs,
        const double* u_draws,
        uint32_t u_draws_len,
        uint64_t rng_seed,
        uint32_t step_id,
        uint32_t slot_id) {
        const uint32_t N = static_cast<uint32_t>(token_ids.size());
        if (N == 0u || N > kDflyMaxTreeNodes) {
            throw std::invalid_argument(
                "tree_hsd_verify_step_compact_np: N must be in [1, kDflyMaxTreeNodes (64)]");
        }
        if (static_cast<uint32_t>(parents.size()) != N) {
            throw std::invalid_argument(
                "tree_hsd_verify_step_compact_np: parents length must equal token_ids length");
        }
        if ((!is_spine_first.empty() && static_cast<uint32_t>(is_spine_first.size()) != N)
            || (!is_graft_det.empty() && static_cast<uint32_t>(is_graft_det.size()) != N)
            || (!is_rrsw_sib.empty() && static_cast<uint32_t>(is_rrsw_sib.size()) != N)) {
            throw std::invalid_argument(
                "tree_hsd_verify_step_compact_np: non-empty flag vectors must have length N");
        }
        auto hsd_ptr = std::make_unique<TreeHSDInput>();
        TreeHSDInput& hsd = *hsd_ptr;
        hsd.num_seqs = 1u;
        hsd.row_start[0] = 0u;
        hsd.row_start[1] = N;
        hsd.total_nodes = N;
        const double* t_probs_ptrs[kDflyMaxTreeNodes]{};
        const int32_t* t_ids_ptrs[kDflyMaxTreeNodes]{};
        uint32_t t_lens[kDflyMaxTreeNodes]{};
        for (uint32_t i = 0; i < N; ++i) {
            hsd.token_ids[i] = token_ids[i];
            hsd.parents[i] = parents[i];
            hsd.is_spine_first[i] = i < is_spine_first.size() ? is_spine_first[i] : 0u;
            hsd.is_graft_det[i] = i < is_graft_det.size() ? is_graft_det[i] : 0u;
            hsd.is_rrsw_sib[i] = i < is_rrsw_sib.size() ? is_rrsw_sib[i] : 0u;
            if (i < q_ids.size() || i < q_probs.size()) {
                if (i >= q_ids.size() || i >= q_probs.size() || q_ids[i].size() != q_probs[i].size()) {
                    throw std::invalid_argument(
                        "tree_hsd_verify_step_compact_np: q_ids and q_probs sizes must match per node");
                }
                if (q_ids[i].size() > kDflyMaxCandK) {
                    throw std::invalid_argument(
                        "tree_hsd_verify_step_compact_np: q support > kDflyMaxCandK (32)");
                }
                const uint32_t ql = static_cast<uint32_t>(q_ids[i].size());
                hsd.q_rows[i].len = ql;
                for (uint32_t j = 0; j < ql; ++j) {
                    hsd.q_rows[i].ids[j] = q_ids[i][j];
                    hsd.q_rows[i].probs[j] = q_probs[i][j];
                }
                hsd.q_rows[i].flags = kQRowFlagValid;
            }
            if (i < target_ids.size() || i < target_probs.size()) {
                if (i >= target_ids.size() || i >= target_probs.size()
                    || target_ids[i].size() != target_probs[i].size()) {
                    throw std::invalid_argument(
                        "tree_hsd_verify_step_compact_np: target_ids and target_probs sizes must match per node");
                }
                const uint32_t tl = static_cast<uint32_t>(target_ids[i].size());
                if (tl > kDflyMaxTargetSupport) {
                    throw std::invalid_argument(
                        "tree_hsd_verify_step_compact_np: target support > kDflyMaxTargetSupport (512)");
                }
                t_ids_ptrs[i] = target_ids[i].data();
                t_probs_ptrs[i] = target_probs[i].data();
                t_lens[i] = tl;
            }
        }
        CompactTreeHSDOutput out{};
        tree_hsd_verify_step_compact_with_u(
            hsd, 0u, t_probs_ptrs, t_ids_ptrs, t_lens,
            u_draws, u_draws_len, rng_seed, step_id, slot_id, out);
        nb::dict d;
        d["accepted_nodes"] = std::vector<int32_t>(out.accepted_nodes, out.accepted_nodes + out.accepted_len);
        d["bonus_token"] = out.bonus_token;
        d["stop_node"] = out.stop_node;
        d["duplicate_siblings_blocked"] = out.duplicate_siblings_blocked;
        d["graft_terminated"] = out.graft_terminated;
        d["used_fallback_det"] = out.used_fallback_det;
        return d;
    };

    m.def("tree_hsd_verify_step_compact_np", [run_tree_hsd_np](
              const std::vector<int32_t>& token_ids,
              const std::vector<int32_t>& parents,
              const std::vector<uint8_t>& is_spine_first,
              const std::vector<uint8_t>& is_graft_det,
              const std::vector<uint8_t>& is_rrsw_sib,
              const std::vector<std::vector<int32_t>>& q_ids,
              const std::vector<std::vector<double>>& q_probs,
              const std::vector<std::vector<int32_t>>& target_ids,
              const std::vector<std::vector<double>>& target_probs,
              uint64_t rng_seed,
              uint32_t step_id,
              uint32_t slot_id) {
        return run_tree_hsd_np(
            token_ids, parents, is_spine_first, is_graft_det, is_rrsw_sib,
            q_ids, q_probs, target_ids, target_probs,
            nullptr, 0u, rng_seed, step_id, slot_id);
    }, nb::arg("token_ids"), nb::arg("parents"), nb::arg("is_spine_first"),
       nb::arg("is_graft_det"), nb::arg("is_rrsw_sib"),
       nb::arg("q_ids"), nb::arg("q_probs"),
       nb::arg("target_ids"), nb::arg("target_probs"),
       nb::arg("rng_seed") = uint64_t{42}, nb::arg("step_id") = 0u, nb::arg("slot_id") = 0u);

    m.def("tree_hsd_verify_step_compact_with_u_np", [run_tree_hsd_np](
              const std::vector<int32_t>& token_ids,
              const std::vector<int32_t>& parents,
              const std::vector<uint8_t>& is_spine_first,
              const std::vector<uint8_t>& is_graft_det,
              const std::vector<uint8_t>& is_rrsw_sib,
              const std::vector<std::vector<int32_t>>& q_ids,
              const std::vector<std::vector<double>>& q_probs,
              const std::vector<std::vector<int32_t>>& target_ids,
              const std::vector<std::vector<double>>& target_probs,
              const std::vector<double>& u_draws) {
        if (u_draws.empty()) {
            throw std::invalid_argument("tree_hsd_verify_step_compact_with_u_np: u_draws must be non-empty");
        }
        return run_tree_hsd_np(
            token_ids, parents, is_spine_first, is_graft_det, is_rrsw_sib,
            q_ids, q_probs, target_ids, target_probs,
            u_draws.data(), static_cast<uint32_t>(u_draws.size()), 0u, 0u, 0u);
    }, nb::arg("token_ids"), nb::arg("parents"), nb::arg("is_spine_first"),
       nb::arg("is_graft_det"), nb::arg("is_rrsw_sib"),
       nb::arg("q_ids"), nb::arg("q_probs"),
       nb::arg("target_ids"), nb::arg("target_probs"),
       nb::arg("u_draws"));

    m.def("validate_canonical_child_order", [](
              const std::vector<int32_t>& parents,
              const std::vector<uint8_t>& is_spine_first,
              const std::vector<uint8_t>& is_graft_det) {
        if (is_spine_first.size() != parents.size() || is_graft_det.size() != parents.size()) {
            throw std::invalid_argument(
                "validate_canonical_child_order: parents, is_spine_first, is_graft_det must have equal length");
        }
        return validate_canonical_child_order(
            parents.data(), is_spine_first.data(), is_graft_det.data(),
            static_cast<uint32_t>(parents.size()));
    }, nb::arg("parents"), nb::arg("is_spine_first"), nb::arg("is_graft_det"));

    m.def("enforce_pass2_det_law", [](
              std::vector<uint8_t> is_graft_det,
              const std::vector<uint8_t>& depends_on_future_spine) {
        if (is_graft_det.size() != depends_on_future_spine.size()) {
            throw std::invalid_argument(
                "enforce_pass2_det_law: is_graft_det and depends_on_future_spine must have equal length");
        }
        const uint32_t forced = enforce_pass2_det_law(
            is_graft_det.data(), depends_on_future_spine.data(),
            static_cast<uint32_t>(is_graft_det.size()));
        return std::make_pair(is_graft_det, forced);
    }, nb::arg("is_graft_det"), nb::arg("depends_on_future_spine"));

    // Expose persistent Dfly2TreeArena + builder wrapper for zero-alloc Python benchmarks & tests
    struct PyDfly2TreeRunner {
        Dfly2TreeArena arena{};
        std::array<TreeWorkerScratch, kMaxSpinThreads> scratch{};
        Dfly2TreeBuilder builder{};
        DiffusionTreePlan plan{};
        SASAMSpinPool* pool = nullptr;
        explicit PyDfly2TreeRunner(int32_t max_threads) {
            init_arena_defaults(arena);
            if (max_threads > 1) {
                pool = new SASAMSpinPool(32, max_threads);
            }
        }
        ~PyDfly2TreeRunner() { delete pool; }
        PyDfly2TreeRunner(const PyDfly2TreeRunner&) = delete;
        PyDfly2TreeRunner& operator=(const PyDfly2TreeRunner&) = delete;
    };

    nb::class_<PyDfly2TreeRunner>(m, "Dfly2TreeRunner")
        .def(nb::init<int32_t>(), nb::arg("max_threads") = 16)
        .def("build_batch_np", [](
                 PyDfly2TreeRunner& self,
                 nb::ndarray<const int32_t, nb::ndim<3>, nb::c_contig> tok_ids,
                 nb::ndarray<const float, nb::ndim<3>, nb::c_contig> log_probs,
                 nb::ndarray<const int32_t, nb::c_contig> root_tokens,
                 uint64_t rng_seed,
                 uint32_t step_id,
                 bool is_stochastic,
                 float temperature,
                 uint32_t max_nodes_per_tree,
                 uint32_t total_m_cap,
                 uint32_t num_threads,
                 bool edge_is_monotone,
                 uint8_t gbv_k_paths,
                 float tau_est,
                 bool pass2_uses_future_spine,
                 uint8_t f9_prior_mode) {
            const uint32_t B_in = static_cast<uint32_t>(tok_ids.shape(0));
            const uint32_t L_in = static_cast<uint32_t>(tok_ids.shape(1));
            const uint32_t K_in = static_cast<uint32_t>(tok_ids.shape(2));
            if (B_in == 0u || B_in > kDflyMaxFastB) {
                throw std::invalid_argument("build_batch_np: batch_size B must be in [1, 32]");
            }
            if (L_in == 0u || L_in > kDflyMaxDraftLenL) {
                throw std::invalid_argument("build_batch_np: draft_len L must be in [1, 32]");
            }
            if (K_in == 0u || K_in > kDflyMaxCandK) {
                throw std::invalid_argument("build_batch_np: cand_k K must be in [1, 32]");
            }
            if (static_cast<uint32_t>(log_probs.shape(0)) != B_in
                || static_cast<uint32_t>(log_probs.shape(1)) != L_in
                || static_cast<uint32_t>(log_probs.shape(2)) != K_in) {
                throw std::invalid_argument("build_batch_np: log_probs shape must match tok_ids shape");
            }
            if (static_cast<uint32_t>(root_tokens.size()) < B_in) {
                throw std::invalid_argument("build_batch_np: root_tokens size must be >= B");
            }
            DiffusionTopKInput in{};
            in.tok_ids = tok_ids.data();
            in.log_probs = log_probs.data();
            in.root_tokens = root_tokens.data();
            in.rng_seed = rng_seed;
            in.step_id = step_id;
            in.batch_size = B_in;
            in.draft_len = L_in;
            in.cand_k = K_in;
            in.frontier_w_max = 1u;
            in.temperature = temperature;
            in.tau_est_default = tau_est;
            in.max_nodes_per_tree = max_nodes_per_tree;
            in.total_m_cap = total_m_cap;
            in.min_nodes_stoch = 2u;
            in.min_nodes_det = 1u;
            in.max_rrsw_per_parent = 2u;
            in.is_stochastic = is_stochastic ? 1u : 0u;
            in.edge_is_monotone = edge_is_monotone ? 1u : 0u;
            in.use_tile_snap = 1u;
            in.enable_dinkelbach = 1u;
            in.f9_prior_mode = f9_prior_mode;
            in.gbv_k_paths = gbv_k_paths;
            in.q_short_exact = (in.cand_k >= kGbvMinCandK) ? 1u : 0u;
            in.pass2_uses_future_spine = pass2_uses_future_spine ? 1u : 0u;

            {
                nb::gil_scoped_release rel;
                self.builder.build_batch(
                    in, self.arena, self.scratch.data(),
                    static_cast<uint32_t>(self.scratch.size()),
                    self.plan, self.pool, num_threads);
            }

            const uint32_t M = self.plan.m_total;
            const uint32_t B = self.plan.num_seqs;
            nb::dict d;
            d["m_total"] = M;
            d["m_snapped_cap"] = self.plan.m_snapped_cap;
            d["build_ns"] = self.plan.build_ns;
            d["r_per_req"] = std::vector<uint32_t>(self.plan.r_per_req, self.plan.r_per_req + B);
            d["regime_per_req"] = std::vector<uint8_t>(self.plan.regime_per_req, self.plan.regime_per_req + B);
            d["row_start"] = std::vector<uint32_t>(self.arena.hsd.row_start, self.arena.hsd.row_start + B + 1u);
            d["token_ids"] = std::vector<int32_t>(self.arena.hsd.token_ids, self.arena.hsd.token_ids + M);
            d["parents"] = std::vector<int32_t>(self.arena.hsd.parents, self.arena.hsd.parents + M);
            d["is_spine_first"] = std::vector<uint8_t>(self.arena.hsd.is_spine_first, self.arena.hsd.is_spine_first + M);
            d["is_graft_det"] = std::vector<uint8_t>(self.arena.hsd.is_graft_det, self.arena.hsd.is_graft_det + M);
            d["is_rrsw_sib"] = std::vector<uint8_t>(self.arena.hsd.is_rrsw_sib, self.arena.hsd.is_rrsw_sib + M);
            d["pass2_det_forced"] = self.plan.pass2_det_forced;
            d["f9_rrsw_slots_reserved"] = self.plan.f9_rrsw_slots_reserved;
            d["used_nth_element_fastpath"] = self.plan.used_nth_element_fastpath;
            d["used_heap_nodes"] = self.plan.used_heap_nodes;
            d["total_dups_blocked"] = self.plan.total_dups_blocked;
            return d;
        }, nb::arg("tok_ids"), nb::arg("log_probs"), nb::arg("root_tokens"),
           nb::arg("rng_seed") = uint64_t{42}, nb::arg("step_id") = 0u,
           nb::arg("is_stochastic") = false, nb::arg("temperature") = 1.0f,
           nb::arg("max_nodes_per_tree") = 16u, nb::arg("total_m_cap") = 512u,
           nb::arg("num_threads") = 1u, nb::arg("edge_is_monotone") = false,
           nb::arg("gbv_k_paths") = uint8_t{0}, nb::arg("tau_est") = 3.5f,
           nb::arg("pass2_uses_future_spine") = false, nb::arg("f9_prior_mode") = uint8_t{0})
        .def("bench_build_ns", [](
                 PyDfly2TreeRunner& self,
                 nb::ndarray<const int32_t, nb::ndim<3>, nb::c_contig> tok_ids,
                 nb::ndarray<const float, nb::ndim<3>, nb::c_contig> log_probs,
                 nb::ndarray<const int32_t, nb::c_contig> root_tokens,
                 uint32_t iters,
                 uint32_t num_threads,
                 bool is_stochastic,
                 uint32_t max_nodes_per_tree,
                 uint32_t total_m_cap) {
            const uint32_t B_in = static_cast<uint32_t>(tok_ids.shape(0));
            const uint32_t L_in = static_cast<uint32_t>(tok_ids.shape(1));
            const uint32_t K_in = static_cast<uint32_t>(tok_ids.shape(2));
            if (B_in == 0u || B_in > kDflyMaxFastB) {
                throw std::invalid_argument("bench_build_ns: batch_size B must be in [1, 32]");
            }
            if (L_in == 0u || L_in > kDflyMaxDraftLenL) {
                throw std::invalid_argument("bench_build_ns: draft_len L must be in [1, 32]");
            }
            if (K_in == 0u || K_in > kDflyMaxCandK) {
                throw std::invalid_argument("bench_build_ns: cand_k K must be in [1, 32]");
            }
            if (static_cast<uint32_t>(log_probs.shape(0)) != B_in
                || static_cast<uint32_t>(log_probs.shape(1)) != L_in
                || static_cast<uint32_t>(log_probs.shape(2)) != K_in) {
                throw std::invalid_argument("bench_build_ns: log_probs shape must match tok_ids shape");
            }
            if (static_cast<uint32_t>(root_tokens.size()) < B_in) {
                throw std::invalid_argument("bench_build_ns: root_tokens size must be >= B");
            }
            DiffusionTopKInput in{};
            in.tok_ids = tok_ids.data();
            in.log_probs = log_probs.data();
            in.root_tokens = root_tokens.data();
            in.rng_seed = 42u;
            in.batch_size = B_in;
            in.draft_len = L_in;
            in.cand_k = K_in;
            in.frontier_w_max = 1u;
            in.temperature = 0.6f;
            in.max_nodes_per_tree = max_nodes_per_tree;
            in.total_m_cap = total_m_cap;
            in.min_nodes_stoch = 2u;
            in.min_nodes_det = 1u;
            in.max_rrsw_per_parent = 2u;
            in.is_stochastic = is_stochastic ? 1u : 0u;
            in.use_tile_snap = 1u;
            in.enable_dinkelbach = 1u;
            std::vector<uint64_t> times_ns(iters);
            {
                nb::gil_scoped_release rel;
                for (uint32_t i = 0; i < iters; ++i) {
                    in.step_id = i;
                    const uint64_t t0 = up5_monotonic_ns();
                    self.builder.build_batch(
                        in, self.arena, self.scratch.data(),
                        static_cast<uint32_t>(self.scratch.size()),
                        self.plan, self.pool, num_threads);
                    times_ns[i] = up5_monotonic_ns() - t0;
                }
            }
            return times_ns;
        }, nb::arg("tok_ids"), nb::arg("log_probs"), nb::arg("root_tokens"),
           nb::arg("iters") = 1000u, nb::arg("num_threads") = 16u,
           nb::arg("is_stochastic") = true, nb::arg("max_nodes_per_tree") = 16u,
           nb::arg("total_m_cap") = 512u);
}

} // namespace o3b::spec::dfly2
