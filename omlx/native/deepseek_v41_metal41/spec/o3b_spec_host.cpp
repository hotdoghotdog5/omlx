// SPDX-License-Identifier: MIT
// Option 3B v3 Host Speculative Engine Implementation + nanobind==3.1.0 Module
// Compiled strictly with: clang++ -std=c++20 -O3 -Wall -Wextra -Werror

#include "o3b_spec_host.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iterator>
#include <future>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>

#if defined(__ARM_NEON__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define O3B_HAS_NEON 1
#else
#define O3B_HAS_NEON 0
#endif
#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace nb = nanobind;

namespace o3b::spec::dfly2 {
void bind_up5_dfly2_tree_builder(nb::module_& m);
} // namespace o3b::spec::dfly2

namespace o3b::spec {

// ============================================================================
// 1. CPU C++20 IEEE-754 FP64 Tree HSD + RRSw + spines=1
// ============================================================================

double neumaier_sum_fp64(const double* data, size_t n) {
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

std::vector<double> sign_split_residual_fp64(
    const std::vector<double>& P,
    const std::vector<double>& Q,
    double log_rho) {
    const size_t n = P.size();
    if (n != Q.size()) {
        throw std::invalid_argument("sign_split_residual_fp64: P and Q size mismatch");
    }
    if (n == 0) {
        return {};
    }
    if (std::isinf(log_rho) && log_rho < 0.0) {
        return P;
    }
    std::vector<double> r(n, 0.0);
    if (log_rho > 0.0) {
        const double inv_rho = std::exp(-log_rho); // in [0, 1); 0.0 at log_rho=+800 -> zero overflow!
        for (size_t i = 0; i < n; ++i) {
            const double pj = P[i];
            if (pj > 0.0) {
                const double qj = Q[i];
                const double sub = (qj > 0.0 && inv_rho > 0.0) ? (qj * inv_rho) : 0.0;
                r[i] = std::max(0.0, pj - sub);
            }
        }
    } else {
        const double rho = std::exp(log_rho); // in [0, 1]
        for (size_t i = 0; i < n; ++i) {
            const double pj = P[i];
            if (pj > 0.0) {
                const double qj = Q[i];
                r[i] = std::max(0.0, rho * pj - qj);
            }
        }
    }
    const double Z = neumaier_sum_fp64(r.data(), n);
    if (!(Z > 0.0 && std::isfinite(Z))) {
        return P;
    }
    // Direct division avoids subnormal Z -> (1.0 / Z = +inf) -> NaN (UP5-P0b)
    for (size_t i = 0; i < n; ++i) {
        r[i] /= Z;
    }
    return r;
}

std::vector<double> filter_logits_probs_fp64(
    const std::vector<double>& logits,
    double temperature,
    double top_p,
    int32_t top_k,
    double min_p,
    int32_t min_tokens_to_keep) {
    const size_t V = logits.size();
    if (V == 0) {
        return {};
    }
    if (!(temperature > 0.0)) {
        // Greedy T == 0: exact one-hot on argmax (lowest index on tie)
        size_t best_i = 0;
        double best_v = logits[0];
        for (size_t i = 1; i < V; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_i = i;
            }
        }
        std::vector<double> out(V, 0.0);
        out[best_i] = 1.0;
        return out;
    }

    // Sort token indices descending by logit, ascending by token id on ties (exact match to make_sampler)
    std::vector<size_t> order(V);
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (logits[a] != logits[b]) {
            return logits[a] > logits[b];
        }
        return a < b;
    });

    const double z_max = logits[order[0]];
    std::vector<double> raw_exp(V, 0.0);
    for (size_t r = 0; r < V; ++r) {
        const double z = logits[order[r]];
        raw_exp[r] = std::isfinite(z) ? std::exp(z - z_max) : 0.0;
    }
    const double raw_sum = neumaier_sum_fp64(raw_exp.data(), V);
    const double inv_raw_sum = (raw_sum > 0.0 && std::isfinite(raw_sum)) ? (1.0 / raw_sum) : 0.0;

    // Intersect the three monotone descending-rank prefix filters (exact match to omlx/utils/sampling.py::make_sampler):
    //   1) top_p: keep rank r iff mass_above(r) < top_p (rank 0 always kept).
    //      Audit #6: Match omlx/utils/sampling.py tie semantics across BOTH regimes:
    //        - 0 < top_k <= 64 && min_tokens_to_keep == 1 (_fused_topk / apply_top_p_top_k):
    //          truncate cutoff ties by ascending token id.
    //        - Otherwise (apply_top_p / mlx-lm #1912): keep ALL tokens tied at the cutoff logit!
    //   2) min_p: keep rank r iff z >= z_max + log(min_p) OR r < min_tokens_to_keep
    //   3) top_k: keep rank r < top_k
    const bool truncate_topp_ties =
        (top_k > 0 && top_k <= 64 && std::max<int32_t>(1, min_tokens_to_keep) == 1);
    size_t keep_n = V;
    if (top_p > 0.0 && top_p < 1.0) {
        double mass_above = 0.0;
        double comp = 0.0;
        size_t kp = 1;
        for (size_t r = 0; r < V; ++r) {
            if (r > 0 && (mass_above + comp) >= top_p) {
                kp = r;
                break;
            }
            kp = r + 1;
            const double pv = raw_exp[r] * inv_raw_sum;
            const double t = mass_above + pv;
            comp += (std::abs(mass_above) >= std::abs(pv)) ? ((mass_above - t) + pv) : ((pv - t) + mass_above);
            mass_above = t;
        }
        kp = std::max<size_t>(1, kp);
        if (!truncate_topp_ties && kp < V) {
            // Keep ALL tokens tied with the cutoff logit (matching apply_top_p / mlx-lm #1912)
            const double cutoff_z = logits[order[kp - 1]];
            while (kp < V && logits[order[kp]] == cutoff_z) {
                ++kp;
            }
        }
        keep_n = std::min(keep_n, kp);
    }
    if (min_p > 0.0 && min_p <= 1.0) {
        const size_t min_keep = static_cast<size_t>(std::max<int32_t>(1, min_tokens_to_keep));
        const double min_thr = z_max + std::log(min_p);
        size_t km = 0;
        for (size_t r = 0; r < keep_n; ++r) {
            if (r < min_keep || logits[order[r]] >= min_thr) {
                km = r + 1;
            } else {
                break;
            }
        }
        keep_n = std::min(keep_n, std::max<size_t>(1, km));
    }
    if (top_k > 0 && static_cast<size_t>(top_k) < keep_n) {
        keep_n = static_cast<size_t>(top_k);
    }

    // Apply 1/T temperature scaling and exact FP64 softmax strictly on surviving support [0..keep_n)
    const double inv_t = 1.0 / temperature;
    std::vector<double> surv_exp(keep_n, 0.0);
    for (size_t r = 0; r < keep_n; ++r) {
        const double z = logits[order[r]];
        surv_exp[r] = std::isfinite(z) ? std::exp((z - z_max) * inv_t) : 0.0;
    }
    const double Z = neumaier_sum_fp64(surv_exp.data(), keep_n);
    std::vector<double> probs(V, 0.0);
    if (Z > 0.0 && std::isfinite(Z)) {
        // Direct division avoids subnormal Z -> (1.0 / Z = +inf) -> NaN (UP5-P0b)
        for (size_t r = 0; r < keep_n; ++r) {
            probs[order[r]] = surv_exp[r] / Z;
        }
    } else {
        probs[order[0]] = 1.0;
    }
    return probs;
}

namespace {

inline uint32_t float_to_order_desc(float f) {
    const float safe = (f == 0.0f) ? 0.0f : f;
    uint32_t u = 0;
    std::memcpy(&u, &safe, 4);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return ~(u ^ mask);
}

inline float masked_logit_f32(const float* logits, const uint8_t* mask_bits, uint32_t i) {
    const bool ok = !mask_bits || (((mask_bits[i >> 3] >> (i & 7u)) & 1u) != 0u);
    return ok ? logits[i] : -std::numeric_limits<float>::infinity();
}

inline void neumaier_add_fp64(double& sum, double& comp, double v) {
    const double t = sum + v;
    comp += (std::abs(sum) >= std::abs(v)) ? ((sum - t) + v) : ((v - t) + sum);
    sum = t;
}

// Degree-7 Cody-Waite exp(x) for x <= 0 (flushes x < -88.722839f to exact 0.0f).
#if O3B_HAS_NEON
inline float32x4_t cw7_exp_neg_neon(float32x4_t x) {
    const uint32x4_t is_tiny = vcltq_f32(x, vdupq_n_f32(-88.722839f));
    x = vmaxq_f32(x, vdupq_n_f32(-87.33654475f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, log2e));
    const int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vmlsq_f32(x, kf, ln2_hi);
    r = vmlsq_f32(r, kf, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.0f / 5040.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 720.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const float32x4_t pow2k = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    return vbslq_f32(is_tiny, vdupq_n_f32(0.0f), vmulq_f32(p, pow2k));
}
#endif

inline float cw7_exp_neg_scalar(float x) {
    if (x < -88.722839f) return 0.0f;
    if (x < -87.33654475f) x = -87.33654475f;
    const float kf = std::nearbyint(x * 1.4426950408889634f);
    const int32_t ki = static_cast<int32_t>(kf);
    float r = x - kf * 0.693145751953125f;
    r -= kf * 1.428606765330187e-6f;
    float p = 1.0f / 5040.0f;
    p = std::fma(p, r, 1.0f / 720.0f);
    p = std::fma(p, r, 1.0f / 120.0f);
    p = std::fma(p, r, 1.0f / 24.0f);
    p = std::fma(p, r, 1.0f / 6.0f);
    p = std::fma(p, r, 0.5f);
    p = std::fma(p, r, 1.0f);
    p = std::fma(p, r, 1.0f);
    const uint32_t bits = static_cast<uint32_t>(ki + 127) << 23;
    float pow2k = 0.0f;
    std::memcpy(&pow2k, &bits, 4);
    return p * pow2k;
}

} // namespace

SparseFilterResult filter_logits_probs_f32_v2(
    const float* logits,
    const uint8_t* mask_bits,
    uint32_t V,
    double temperature,
    double top_p,
    int32_t top_k,
    double min_p,
    int32_t min_tokens_to_keep,
    bool fail_closed_empty) {
    SparseFilterResult out;
    if (!logits || V == 0u) {
        out.empty_failclosed = true;
        return out;
    }

    const int32_t safe_top_k = (top_k > 0) ? top_k : 0;
    const int32_t safe_min_keep = std::max<int32_t>(1, min_tokens_to_keep);
    const bool need_top_p = (top_p > 0.0 && top_p < 1.0);
    const bool need_min_p = (min_p > 0.0 && min_p <= 1.0);
    const bool truncate_topp_ties =
        (safe_top_k > 0) &&
        ((safe_top_k <= 64 && !(need_min_p && safe_min_keep > 1)) || (need_top_p && !need_min_p));

    // Exact greedy fast path (T <= 0 or subnormal T overflowing 1/T)
    if (!(temperature > 0.0) || !std::isfinite(1.0 / temperature)) {
        size_t best_i = 0;
        float best_v = -std::numeric_limits<float>::infinity();
        bool found = false;
        for (uint32_t i = 0; i < V; ++i) {
            const float z = masked_logit_f32(logits, mask_bits, i);
            if (std::isnan(z)) continue;
            if (!found || z > best_v) {
                best_v = z;
                best_i = i;
                found = true;
            }
        }
        if (fail_closed_empty && (!found || (std::isinf(best_v) && best_v < 0.0f))) {
            out.empty_failclosed = true;
            return out;
        }
        out.ids.push_back(static_cast<int32_t>(best_i));
        out.probs.push_back(1.0);
        return out;
    }

    // Pass 1: order-independent max + NaN / +Inf detection (NaN sanitized -> -INFINITY)
    float z_max = -std::numeric_limits<float>::infinity();
    bool has_nan = false;
    bool has_pinf = false;
    uint32_t i = 0;
#if O3B_HAS_NEON
    float32x4_t vmax4 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    uint32x4_t vnan_any = vdupq_n_u32(0);
    uint32x4_t vpinf_any = vdupq_n_u32(0);
    const float32x4_t vpinf = vdupq_n_f32(std::numeric_limits<float>::infinity());
    const float32x4_t vninf = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    if (!mask_bits) {
        for (; i + 4 <= V; i += 4) {
            const float32x4_t z = vld1q_f32(logits + i);
            const uint32x4_t is_nan = vmvnq_u32(vceqq_f32(z, z));
            vnan_any = vorrq_u32(vnan_any, is_nan);
            vpinf_any = vorrq_u32(vpinf_any, vceqq_f32(z, vpinf));
            vmax4 = vmaxnmq_f32(vmax4, vbslq_f32(is_nan, vninf, z));
        }
    } else {
        static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
        const uint32x4_t vbits = vld1q_u32(kBits);
        for (; i + 8 <= V; i += 8) {
            const uint32_t mb = mask_bits[i >> 3];
            if (mb == 0u) continue;
            float32x4_t z0 = vbslq_f32(vtstq_u32(vdupq_n_u32(mb), vbits), vld1q_f32(logits + i), vninf);
            float32x4_t z1 = vbslq_f32(vtstq_u32(vdupq_n_u32(mb >> 4), vbits), vld1q_f32(logits + i + 4), vninf);
            const uint32x4_t n0 = vmvnq_u32(vceqq_f32(z0, z0));
            const uint32x4_t n1 = vmvnq_u32(vceqq_f32(z1, z1));
            vnan_any = vorrq_u32(vnan_any, vorrq_u32(n0, n1));
            vpinf_any = vorrq_u32(vpinf_any, vorrq_u32(vceqq_f32(z0, vpinf), vceqq_f32(z1, vpinf)));
            vmax4 = vmaxnmq_f32(vmax4, vmaxnmq_f32(vbslq_f32(n0, vninf, z0), vbslq_f32(n1, vninf, z1)));
        }
    }
    has_nan = (vmaxvq_u32(vnan_any) != 0u);
    has_pinf = (vmaxvq_u32(vpinf_any) != 0u);
    z_max = vmaxvq_f32(vmax4);
#endif
    for (; i < V; ++i) {
        const float z = masked_logit_f32(logits, mask_bits, i);
        if (std::isnan(z)) has_nan = true;
        else if (z == std::numeric_limits<float>::infinity()) has_pinf = true;
        else if (z > z_max) z_max = z;
    }

    if (has_nan || has_pinf || !std::isfinite(z_max)) {
        if (fail_closed_empty && !has_nan && !has_pinf && !std::isfinite(z_max)) {
            out.empty_failclosed = true;
            return out;
        }
        out.used_fp64_fallback = true;
        std::vector<double> l64(V);
        for (uint32_t j = 0; j < V; ++j) {
            l64[j] = static_cast<double>(masked_logit_f32(logits, mask_bits, j));
        }
        const auto probs = filter_logits_probs_fp64(
            l64, temperature, top_p, safe_top_k, min_p, safe_min_keep);
        for (uint32_t j = 0; j < V; ++j) {
            if (probs[j] > 0.0) {
                out.ids.push_back(static_cast<int32_t>(j));
                out.probs.push_back(probs[j]);
            }
        }
        return out;
    }

    // Pass 2: FP64 Neumaier raw_sum using degree-7 Cody-Waite exp_neg (cutoff -38.0f)
    double raw_sum = 0.0;
    double raw_comp = 0.0;
    if (need_top_p) {
        uint32_t j = 0;
#if O3B_HAS_NEON
        const float32x4_t vzm = vdupq_n_f32(z_max);
        const float32x4_t vcut = vdupq_n_f32(-38.0f);
        const float32x4_t vninf2 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        static constexpr uint32_t kBits[4] = {1u, 2u, 4u, 8u};
        const uint32x4_t vbits = vld1q_u32(kBits);
        alignas(16) float tmp[4];
        for (; j + 4 <= V; j += 4) {
            float32x4_t z;
            if (!mask_bits) {
                z = vld1q_f32(logits + j);
            } else {
                const uint32_t mb = (mask_bits[j >> 3] >> (j & 7u)) & 0xFu;
                if (mb == 0u) continue;
                z = vbslq_f32(vtstq_u32(vdupq_n_u32(mb), vbits), vld1q_f32(logits + j), vninf2);
            }
            const float32x4_t d = vsubq_f32(z, vzm);
            if (vmaxvq_u32(vcgeq_f32(d, vcut)) == 0u) continue;
            vst1q_f32(tmp, cw7_exp_neg_neon(d));
            for (int lane = 0; lane < 4; ++lane) {
                if (tmp[lane] > 0.0f) neumaier_add_fp64(raw_sum, raw_comp, static_cast<double>(tmp[lane]));
            }
        }
#endif
        for (; j < V; ++j) {
            const float z = masked_logit_f32(logits, mask_bits, j);
            const float d = z - z_max;
            if (d >= -38.0f) neumaier_add_fp64(raw_sum, raw_comp, static_cast<double>(cw7_exp_neg_scalar(d)));
        }
        raw_sum += raw_comp;
    }

    // Order-independent O(V) 256-bin descending float-order radix histogram selection (0 < top_k <= 64)
    struct Cand { float z; uint32_t id; };
    std::vector<Cand> cands;
    const bool is_fast_topk = (safe_top_k > 0 && safe_top_k <= 64 && truncate_topp_ties);
    if (is_fast_topk) {
        const size_t K = static_cast<size_t>(safe_top_k);
        uint32_t hist[256] = {};
        for (uint32_t j = 0; j < V; ++j) {
            const float z = masked_logit_f32(logits, mask_bits, j);
            if (z == -std::numeric_limits<float>::infinity()) continue;
            hist[float_to_order_desc(z) >> 24]++;
        }
        size_t cum = 0;
        uint32_t target_bin = 255;
        for (uint32_t b = 0; b < 256; ++b) {
            cum += hist[b];
            if (cum >= K) { target_bin = b; break; }
        }
        uint32_t prefix_hi = target_bin;
        int shift = 24;
        size_t rem_k = K;
        while (shift >= 8 && hist[prefix_hi & 0xFFu] > 512u) {
            uint32_t prev_cum = 0;
            for (uint32_t b = 0; b < (prefix_hi & 0xFFu); ++b) prev_cum += hist[b];
            rem_k -= static_cast<size_t>(prev_cum);
            const int next_shift = shift - 8;
            const uint32_t mask_hi = (shift == 32) ? 0u : (~0u << shift);
            const uint32_t expected_hi = prefix_hi << shift;
            uint32_t shist[256] = {};
            for (uint32_t j = 0; j < V; ++j) {
                const float z = masked_logit_f32(logits, mask_bits, j);
                if (z == -std::numeric_limits<float>::infinity()) continue;
                const uint32_t key = float_to_order_desc(z);
                if ((key & mask_hi) == expected_hi) shist[(key >> next_shift) & 0xFFu]++;
            }
            size_t scum = 0;
            uint32_t sbin = 255;
            for (uint32_t b = 0; b < 256; ++b) {
                scum += shist[b];
                if (scum >= rem_k) { sbin = b; break; }
            }
            std::memcpy(hist, shist, sizeof(hist));
            prefix_hi = (prefix_hi << 8) | sbin;
            shift = next_shift;
            if (shift == 0 && shist[sbin] > 512u) break;
        }
        const uint32_t key_hi_bound = prefix_hi << shift;
        const uint32_t key_mask = ~0u << shift;
        cands.reserve(600);
        std::vector<Cand> ties;
        ties.reserve(64);
        for (uint32_t j = 0; j < V; ++j) {
            const float z = masked_logit_f32(logits, mask_bits, j);
            if (z == -std::numeric_limits<float>::infinity()) continue;
            const uint32_t key = float_to_order_desc(z);
            if (key < key_hi_bound) {
                cands.push_back({(z == 0.0f) ? 0.0f : z, j});
            } else if ((key & key_mask) == key_hi_bound) {
                if (cands.size() + ties.size() < K || shift > 0) {
                    ties.push_back({(z == 0.0f) ? 0.0f : z, j});
                }
            }
        }
        if (!ties.empty()) cands.insert(cands.end(), ties.begin(), ties.end());
        const size_t keep_sort = std::min(K, cands.size());
        std::partial_sort(
            cands.begin(), cands.begin() + static_cast<ptrdiff_t>(keep_sort), cands.end(),
            [](const Cand& a, const Cand& b) {
                if (a.z != b.z) return a.z > b.z;
                return a.id < b.id;
            });
        if (cands.size() > K) cands.resize(K);
    } else {
        cands.reserve(V);
        for (uint32_t j = 0; j < V; ++j) {
            const float z = masked_logit_f32(logits, mask_bits, j);
            if (std::isfinite(z)) cands.push_back({(z == 0.0f) ? 0.0f : z, j});
        }
        if (cands.empty()) {
            if (fail_closed_empty) { out.empty_failclosed = true; return out; }
            out.ids.push_back(0);
            out.probs.push_back(1.0);
            return out;
        }
        std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.z != b.z) return a.z > b.z;
            return a.id < b.id;
        });
    }

    double inv_raw_sum = (raw_sum > 0.0 && std::isfinite(raw_sum)) ? (1.0 / raw_sum) : 0.0;
    size_t keep_n = cands.size();
    if (need_top_p) {
        bool near_boundary = false;
        double mass_above = 0.0;
        double comp = 0.0;
        size_t kp = 1;
        for (size_t r = 0; r < cands.size(); ++r) {
            const double m_now = mass_above + comp;
            if (r > 0 && std::abs(m_now - top_p) < 1e-5) near_boundary = true;
            if (r > 0 && m_now >= top_p) { kp = r; break; }
            kp = r + 1;
            neumaier_add_fp64(mass_above, comp, std::exp(double(cands[r].z) - double(z_max)) * inv_raw_sum);
        }
        // 1e-5 boundary certifier: recompute exact FP64 raw_sum if within uncertainty band!
        if (near_boundary) {
            out.used_fp64_fallback = true;
            double exact_rs = 0.0, exact_c = 0.0;
            for (uint32_t j = 0; j < V; ++j) {
                const float z = masked_logit_f32(logits, mask_bits, j);
                if (std::isfinite(z)) neumaier_add_fp64(exact_rs, exact_c, std::exp(double(z) - double(z_max)));
            }
            exact_rs += exact_c;
            inv_raw_sum = (exact_rs > 0.0 && std::isfinite(exact_rs)) ? (1.0 / exact_rs) : 0.0;
            mass_above = 0.0; comp = 0.0; kp = 1;
            for (size_t r = 0; r < cands.size(); ++r) {
                if (r > 0 && (mass_above + comp) >= top_p) { kp = r; break; }
                kp = r + 1;
                neumaier_add_fp64(mass_above, comp, std::exp(double(cands[r].z) - double(z_max)) * inv_raw_sum);
            }
        }
        kp = std::max<size_t>(1, kp);
        if (!truncate_topp_ties && kp < cands.size()) {
            const double cutoff_z = double(cands[kp - 1].z);
            while (kp < cands.size() && double(cands[kp].z) == cutoff_z) ++kp;
        }
        keep_n = std::min(keep_n, kp);
    }
    if (need_min_p) {
        const size_t mk = static_cast<size_t>(safe_min_keep);
        const double min_thr = double(z_max) + std::log(min_p);
        size_t km = 0;
        for (size_t r = 0; r < keep_n; ++r) {
            if (r < mk || double(cands[r].z) >= min_thr) km = r + 1;
            else break;
        }
        keep_n = std::min(keep_n, std::max<size_t>(1, km));
    }
    if (safe_top_k > 0 && static_cast<size_t>(safe_top_k) < keep_n) {
        keep_n = static_cast<size_t>(safe_top_k);
    }

    const double inv_t = 1.0 / temperature;
    std::vector<double> surv(keep_n, 0.0);
    for (size_t r = 0; r < keep_n; ++r) {
        surv[r] = std::exp((double(cands[r].z) - double(z_max)) * inv_t);
    }
    const double Z = neumaier_sum_fp64(surv.data(), keep_n);
    out.ids.resize(keep_n);
    out.probs.resize(keep_n);
    if (Z > 0.0 && std::isfinite(Z)) {
        for (size_t r = 0; r < keep_n; ++r) {
            out.ids[r] = static_cast<int32_t>(cands[r].id);
            out.probs[r] = surv[r] / Z;
        }
    } else {
        out.ids.resize(1);
        out.probs.resize(1);
        out.ids[0] = static_cast<int32_t>(cands[0].id);
        out.probs[0] = 1.0;
    }
    return out;
}

std::pair<double, double> filtered_rejection_exact_l1_fp64(
    const std::vector<double>& target_logits,
    const std::vector<double>& draft_logits,
    double temperature,
    double top_p,
    int32_t top_k,
    double min_p,
    int32_t min_tokens_to_keep,
    bool filter_draft) {
    const size_t V = target_logits.size();
    if (V == 0 || draft_logits.size() != V) {
        throw std::invalid_argument("filtered_rejection_exact_l1_fp64: size mismatch");
    }
    const auto P = filter_logits_probs_fp64(
        target_logits, temperature, top_p, top_k, min_p, min_tokens_to_keep);
    const auto Q = filter_draft
        ? filter_logits_probs_fp64(draft_logits, temperature, top_p, top_k, min_p, min_tokens_to_keep)
        : filter_logits_probs_fp64(draft_logits, temperature, 1.0, 0, 0.0, 1);

    std::vector<double> res_raw(V, 0.0);
    std::vector<double> acc_mass(V, 0.0);
    for (size_t v = 0; v < V; ++v) {
        acc_mass[v] = std::min(P[v], Q[v]);
        res_raw[v] = std::max(0.0, P[v] - Q[v]);
    }
    const double alpha = neumaier_sum_fp64(acc_mass.data(), V);
    const double Z = neumaier_sum_fp64(res_raw.data(), V);
    const double rej = 1.0 - alpha;

    double l1 = 0.0;
    for (size_t v = 0; v < V; ++v) {
        const double p_emit = acc_mass[v] + ((Z > 0.0) ? (rej * (res_raw[v] / Z)) : 0.0);
        l1 += std::abs(p_emit - P[v]);
    }
    return {l1, alpha};
}

std::vector<int32_t> filtered_rejection_sample_batch_cpu(
    const std::vector<double>& target_logits,
    const std::vector<double>& draft_logits,
    double temperature,
    double top_p,
    int32_t top_k,
    double min_p,
    int32_t min_tokens_to_keep,
    bool filter_draft,
    int32_t num_draws,
    uint64_t seed) {
    const size_t V = target_logits.size();
    if (V == 0 || draft_logits.size() != V || num_draws <= 0) {
        return {};
    }
    const auto P = filter_logits_probs_fp64(
        target_logits, temperature, top_p, top_k, min_p, min_tokens_to_keep);
    const auto Q = filter_draft
        ? filter_logits_probs_fp64(draft_logits, temperature, top_p, top_k, min_p, min_tokens_to_keep)
        : filter_logits_probs_fp64(draft_logits, temperature, 1.0, 0, 0.0, 1);
    const auto R = sign_split_residual_fp64(P, Q, 0.0);

    std::vector<double> cdf_q(V, 0.0);
    std::vector<double> cdf_r(V, 0.0);
    double acc_q = 0.0, acc_r = 0.0;
    for (size_t v = 0; v < V; ++v) {
        acc_q += Q[v];
        acc_r += R[v];
        cdf_q[v] = acc_q;
        cdf_r[v] = acc_r;
    }
    cdf_q.back() = 1.0;
    cdf_r.back() = 1.0;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<int32_t> samples;
    samples.reserve(static_cast<size_t>(num_draws));
    for (int32_t d = 0; d < num_draws; ++d) {
        const double uq = u01(rng);
        const size_t x = static_cast<size_t>(
            std::lower_bound(cdf_q.begin(), cdf_q.end(), uq) - cdf_q.begin());
        const size_t x_clamped = std::min(x, V - 1);
        const double qx = Q[x_clamped];
        const double px = P[x_clamped];
        const double a = (qx > 0.0) ? std::min(1.0, px / qx) : 0.0;
        if (u01(rng) < a) {
            samples.push_back(static_cast<int32_t>(x_clamped));
        } else {
            const double ur = u01(rng);
            const size_t y = static_cast<size_t>(
                std::lower_bound(cdf_r.begin(), cdf_r.end(), ur) - cdf_r.begin());
            samples.push_back(static_cast<int32_t>(std::min(y, V - 1)));
        }
    }
    return samples;
}

TreeHSDExact2StepResult tree_hsd_verify_exact_2step(
    const std::vector<double>& P0,
    const std::vector<double>& Q0,
    const std::vector<std::vector<double>>& P1,
    const std::vector<std::vector<double>>& Q1) {
    const size_t V = P0.size();
    if (V == 0 || Q0.size() != V || P1.size() != V || Q1.size() != V) {
        throw std::invalid_argument("tree_hsd_verify_exact_2step: invalid dimensions");
    }
    for (size_t i = 0; i < V; ++i) {
        if (P1[i].size() != V || Q1[i].size() != V) {
            throw std::invalid_argument("tree_hsd_verify_exact_2step: invalid P1/Q1 row size");
        }
    }

    std::vector<std::vector<double>> P_true(V, std::vector<double>(V, 0.0));
    std::vector<std::vector<double>> P_emit_hsd(V, std::vector<double>(V, 0.0));
    std::vector<std::vector<double>> P_emit_tok(V, std::vector<double>(V, 0.0));
    for (size_t i = 0; i < V; ++i) {
        for (size_t j = 0; j < V; ++j) {
            P_true[i][j] = P0[i] * P1[i][j];
        }
    }

    std::vector<double> R0_raw(V, 0.0);
    for (size_t x = 0; x < V; ++x) {
        R0_raw[x] = std::max(0.0, P0[x] - Q0[x]);
    }
    const double Z0 = neumaier_sum_fp64(R0_raw.data(), V);
    std::vector<double> R0 = P0;
    if (Z0 > 0.0 && std::isfinite(Z0)) {
        for (size_t x = 0; x < V; ++x) {
            R0[x] = R0_raw[x] / Z0;
        }
    }

    double ev_hsd = 0.0;
    double ev_tok = 0.0;

    std::vector<double> R1_raw(V, 0.0);
    std::vector<double> min_m2(V, 0.0);
    std::vector<double> R1(V, 0.0);
    std::vector<double> Q0_rem(V, 0.0);
    std::vector<double> R_sib_raw(V, 0.0);
    std::vector<double> R_sib(V, 0.0);
    std::vector<double> R1_tok_raw(V, 0.0);
    std::vector<double> R1_tok(V, 0.0);

    for (size_t c1 = 0; c1 < V; ++c1) {
        const double p_c1 = Q0[c1];
        if (!(p_c1 > 0.0)) {
            continue;
        }
        const double log_w1 = (P0[c1] > 0.0)
            ? std::min(0.0, std::log(P0[c1]) - std::log(Q0[c1]))
            : -std::numeric_limits<double>::infinity();
        const double w1 = std::exp(log_w1);

        for (size_t y = 0; y < V; ++y) {
            R1_raw[y] = std::max(0.0, w1 * P1[c1][y] - Q1[c1][y]);
            min_m2[y] = std::min(Q1[c1][y], w1 * P1[c1][y]);
        }
        const double Z1 = neumaier_sum_fp64(R1_raw.data(), V);
        const double M2 = neumaier_sum_fp64(min_m2.data(), V);
        const double one_minus_M2 = 1.0 - M2;
        const double p_stop1 = (one_minus_M2 > 0.0) ? std::clamp(Z1 / one_minus_M2, 0.0, 1.0) : 0.0;
        if (Z1 > 0.0 && std::isfinite(Z1)) {
            for (size_t y = 0; y < V; ++y) {
                R1[y] = R1_raw[y] / Z1;
            }
        } else {
            R1 = P1[c1];
        }

        // Root RRSw sibling c2 distribution Q0(. | != c1)
        for (size_t x = 0; x < V; ++x) {
            Q0_rem[x] = (x == c1) ? 0.0 : Q0[x];
        }
        const double sum_q_rem = neumaier_sum_fp64(Q0_rem.data(), V);
        if (sum_q_rem > 0.0) {
            for (size_t x = 0; x < V; ++x) {
                Q0_rem[x] /= sum_q_rem;
            }
        }
        for (size_t x = 0; x < V; ++x) {
            R_sib_raw[x] = std::max(0.0, R0[x] - Q0_rem[x]);
        }
        const double Z_sib = neumaier_sum_fp64(R_sib_raw.data(), V);
        if (Z_sib > 0.0 && std::isfinite(Z_sib)) {
            for (size_t x = 0; x < V; ++x) {
                R_sib[x] = R_sib_raw[x] / Z_sib;
            }
        } else {
            R_sib = R0;
        }

        // Standard token-level R1 residual for EV comparison
        for (size_t y = 0; y < V; ++y) {
            R1_tok_raw[y] = std::max(0.0, P1[c1][y] - Q1[c1][y]);
        }
        const double Z1_tok = neumaier_sum_fp64(R1_tok_raw.data(), V);
        if (Z1_tok > 0.0 && std::isfinite(Z1_tok)) {
            for (size_t y = 0; y < V; ++y) {
                R1_tok[y] = R1_tok_raw[y] / Z1_tok;
            }
        } else {
            R1_tok = P1[c1];
        }

        for (size_t g1 = 0; g1 < V; ++g1) {
            const double p_g1 = Q1[c1][g1];
            if (!(p_g1 > 0.0)) {
                continue;
            }
            const double log_w2 = (P1[c1][g1] > 0.0 && std::isfinite(log_w1))
                ? std::min(0.0, log_w1 + std::log(P1[c1][g1]) - std::log(Q1[c1][g1]))
                : -std::numeric_limits<double>::infinity();
            const double w2 = std::exp(log_w2);

            // (A) Exact Tree HSD + RRSw
            P_emit_hsd[c1][g1] += p_c1 * p_g1 * w2;
            ev_hsd += p_c1 * p_g1 * w2 * 3.0;

            const double p_rej2 = 1.0 - w2;
            for (size_t y = 0; y < V; ++y) {
                P_emit_hsd[c1][y] += p_c1 * p_g1 * p_rej2 * p_stop1 * R1[y];
            }
            ev_hsd += p_c1 * p_g1 * p_rej2 * p_stop1 * 2.0;

            const double p_to_root = p_c1 * p_g1 * p_rej2 * (1.0 - p_stop1);
            if (!(sum_q_rem > 0.0)) {
                // One-hot Q0 (no untried RRSw sibling): emit directly from root residual R0
                for (size_t x0 = 0; x0 < V; ++x0) {
                    for (size_t y = 0; y < V; ++y) {
                        P_emit_hsd[x0][y] += p_to_root * R0[x0] * P1[x0][y];
                    }
                }
                ev_hsd += p_to_root * 1.0;
            } else {
                for (size_t c2 = 0; c2 < V; ++c2) {
                    if (c2 == c1 || !(Q0_rem[c2] > 0.0)) {
                        continue;
                    }
                    const double p_c2 = Q0_rem[c2];
                    const double a_sib = std::min(1.0, R0[c2] / p_c2);
                    for (size_t y = 0; y < V; ++y) {
                        P_emit_hsd[c2][y] += p_to_root * p_c2 * a_sib * P1[c2][y];
                    }
                    ev_hsd += p_to_root * p_c2 * a_sib * 2.0;
                    const double p_rej_sib = p_to_root * p_c2 * (1.0 - a_sib);
                    for (size_t x0 = 0; x0 < V; ++x0) {
                        for (size_t y = 0; y < V; ++y) {
                            P_emit_hsd[x0][y] += p_rej_sib * R_sib[x0] * P1[x0][y];
                        }
                    }
                    ev_hsd += p_rej_sib * 1.0;
                }
            }

            // (B) Standard Token-Level RRSw baseline
            const double a1_tok = std::min(1.0, P0[c1] / Q0[c1]);
            const double a2_tok = std::min(1.0, P1[c1][g1] / Q1[c1][g1]);
            P_emit_tok[c1][g1] += p_c1 * p_g1 * a1_tok * a2_tok;
            ev_tok += p_c1 * p_g1 * a1_tok * a2_tok * 3.0;
            for (size_t y = 0; y < V; ++y) {
                P_emit_tok[c1][y] += p_c1 * p_g1 * a1_tok * (1.0 - a2_tok) * R1_tok[y];
            }
            ev_tok += p_c1 * p_g1 * a1_tok * (1.0 - a2_tok) * 2.0;
            const double p_to_root_t = p_c1 * p_g1 * (1.0 - a1_tok);
            if (!(sum_q_rem > 0.0)) {
                for (size_t x0 = 0; x0 < V; ++x0) {
                    for (size_t y = 0; y < V; ++y) {
                        P_emit_tok[x0][y] += p_to_root_t * R0[x0] * P1[x0][y];
                    }
                }
                ev_tok += p_to_root_t * 1.0;
            } else {
                for (size_t c2 = 0; c2 < V; ++c2) {
                    if (c2 == c1 || !(Q0_rem[c2] > 0.0)) {
                        continue;
                    }
                    const double p_c2 = Q0_rem[c2];
                    const double a_sib = std::min(1.0, R0[c2] / p_c2);
                    for (size_t y = 0; y < V; ++y) {
                        P_emit_tok[c2][y] += p_to_root_t * p_c2 * a_sib * P1[c2][y];
                    }
                    ev_tok += p_to_root_t * p_c2 * a_sib * 2.0;
                    const double p_rej_sib = p_to_root_t * p_c2 * (1.0 - a_sib);
                    for (size_t x0 = 0; x0 < V; ++x0) {
                        for (size_t y = 0; y < V; ++y) {
                            P_emit_tok[x0][y] += p_rej_sib * R_sib[x0] * P1[x0][y];
                        }
                    }
                    ev_tok += p_rej_sib * 1.0;
                }
            }
        }
    }

    double l1_hsd = 0.0;
    double l1_tok = 0.0;
    for (size_t i = 0; i < V; ++i) {
        for (size_t j = 0; j < V; ++j) {
            l1_hsd += std::abs(P_emit_hsd[i][j] - P_true[i][j]);
            l1_tok += std::abs(P_emit_tok[i][j] - P_true[i][j]);
        }
    }
    return TreeHSDExact2StepResult{l1_hsd, l1_tok, ev_hsd, ev_tok};
}

namespace {

struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<double> probs;

    double prob_of(int32_t tok) const {
        const auto it = std::find(ids.begin(), ids.end(), tok);
        if (it != ids.end()) {
            return probs[static_cast<size_t>(it - ids.begin())];
        }
        return 0.0;
    }

    int32_t sample(double u) const {
        if (ids.empty()) {
            return 0;
        }
        const double total = neumaier_sum_fp64(probs.data(), probs.size());
        if (!(total > 0.0 && std::isfinite(total))) {
            return ids[0];
        }
        const double target = std::clamp(u, 0.0, 1.0 - 1e-16) * total;
        double cdf = 0.0;
        double comp = 0.0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const double v = std::max(0.0, probs[i]);
            const double t = cdf + v;
            comp += (std::abs(cdf) >= std::abs(v)) ? ((cdf - t) + v) : ((v - t) + cdf);
            cdf = t;
            if (cdf + comp >= target) {
                return ids[i];
            }
        }
        return ids.back();
    }
};

// Open-addressed hash table for strict O(|P| + |Q|) HSD probability lookup
// (replaces quadratic O(|P|*|Q|) Q.prob_of scans at BOTH o3b_spec_host.cpp:645 and :818!).
struct TokProbTable {
    static constexpr int32_t kEmptyKey = std::numeric_limits<int32_t>::min();
    std::vector<int32_t> keys;
    std::vector<double> vals;
    size_t mask = 0;

    static inline size_t hash_tok(int32_t tok) {
        uint32_t x = static_cast<uint32_t>(tok);
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return static_cast<size_t>(x);
    }

    explicit TokProbTable(const SparseDist& D) {
        if (D.ids.empty()) {
            return;
        }
        size_t cap = 8;
        const size_t target = D.ids.size() * 2 + 1;
        while (cap < target) {
            cap <<= 1;
        }
        keys.assign(cap, kEmptyKey);
        vals.assign(cap, 0.0);
        mask = cap - 1;
        for (size_t i = 0; i < D.ids.size(); ++i) {
            const int32_t k = D.ids[i];
            if (k == kEmptyKey) {
                continue;
            }
            size_t idx = hash_tok(k) & mask;
            while (keys[idx] != kEmptyKey && keys[idx] != k) {
                idx = (idx + 1) & mask;
            }
            keys[idx] = k;
            vals[idx] = D.probs[i];
        }
    }

    double lookup(int32_t tok) const {
        if (mask == 0 || tok == kEmptyKey) {
            return 0.0;
        }
        size_t idx = hash_tok(tok) & mask;
        while (true) {
            const int32_t k = keys[idx];
            if (k == tok) {
                return vals[idx];
            }
            if (k == kEmptyKey) {
                return 0.0;
            }
            idx = (idx + 1) & mask;
        }
    }
};

static SparseDist build_target_dist(
    int32_t u,
    const std::vector<std::vector<int32_t>>& target_ids,
    const std::vector<std::vector<double>>& target_probs,
    const std::vector<uint8_t>& exact_flags,
    const std::unordered_map<int32_t, std::vector<double>>& dense_fallback_P,
    bool& used_dense_fallback) {
    SparseDist d;
    const bool is_exact = (static_cast<size_t>(u) < exact_flags.size()) && (exact_flags[u] != 0);
    if (!is_exact) {
        auto it = dense_fallback_P.find(u);
        if (it == dense_fallback_P.end() || it->second.empty()) {
            throw std::invalid_argument(
                "tree_hsd_verify_step: exact_flags[u]==0 requires non-empty dense_fallback_P[u]");
        }
        used_dense_fallback = true;
        const auto& full = it->second;
        d.ids.reserve(full.size());
        d.probs.reserve(full.size());
        for (size_t tok = 0; tok < full.size(); ++tok) {
            if (full[tok] > 0.0 && std::isfinite(full[tok])) {
                d.ids.push_back(static_cast<int32_t>(tok));
                d.probs.push_back(full[tok]);
            }
        }
        const double z = neumaier_sum_fp64(d.probs.data(), d.probs.size());
        if (!(z > 0.0 && std::isfinite(z))) {
            throw std::invalid_argument(
                "tree_hsd_verify_step: dense_fallback_P[u] must have finite positive probability mass");
        }
        std::transform(d.probs.begin(), d.probs.end(), d.probs.begin(), [z](double p) { return p / z; });
        return d;
    }
    if (static_cast<size_t>(u) < target_probs.size()) {
        const auto& tp = target_probs[u];
        const bool has_ids = (static_cast<size_t>(u) < target_ids.size()) && !target_ids[u].empty();
        d.ids.reserve(tp.size());
        d.probs.reserve(tp.size());
        for (size_t i = 0; i < tp.size(); ++i) {
            if (tp[i] > 0.0 && std::isfinite(tp[i])) {
                d.ids.push_back(has_ids ? target_ids[u][i] : static_cast<int32_t>(i));
                d.probs.push_back(tp[i]);
            }
        }
        const double z = neumaier_sum_fp64(d.probs.data(), d.probs.size());
        if (!(z > 0.0 && std::isfinite(z))) {
            throw std::invalid_argument(
                "tree_hsd_verify_step: target_probs[u] must have finite positive probability mass");
        }
        std::transform(d.probs.begin(), d.probs.end(), d.probs.begin(), [z](double p) { return p / z; });
    }
    return d;
}

// UP2-P11 Sub-Prob q' Sites 1 & 2 (o3b_spec_host.cpp:632-640):
// When allow_subprob_q_prime == true:
//   - Accept 0.0 <= z <= 1.0 + 1e-6 (including empty Q'_d when m_drop == 1.0).
//   - DO NOT renormalize d.probs by 1/z when z < 1.0! (Only damp tiny FP overshoot z > 1.0.)
static SparseDist build_draft_dist(
    int32_t u,
    const std::vector<std::vector<int32_t>>& draft_ids,
    const std::vector<std::vector<double>>& draft_probs,
    bool allow_subprob_q_prime = false) {
    SparseDist d;
    if (static_cast<size_t>(u) >= draft_probs.size()) {
        return d;
    }
    const auto& qp = draft_probs[u];
    const bool has_ids = (static_cast<size_t>(u) < draft_ids.size()) && !draft_ids[u].empty();
    d.ids.reserve(qp.size());
    d.probs.reserve(qp.size());
    for (size_t i = 0; i < qp.size(); ++i) {
        if (qp[i] > 0.0 && std::isfinite(qp[i])) {
            d.ids.push_back(has_ids ? draft_ids[u][i] : static_cast<int32_t>(i));
            d.probs.push_back(qp[i]);
        }
    }
    if (!d.probs.empty()) {
        const double z = neumaier_sum_fp64(d.probs.data(), d.probs.size());
        if (allow_subprob_q_prime) {
            if (!std::isfinite(z) || z < 0.0 || z > 1.0 + 1e-6) {
                throw std::invalid_argument(
                    "tree_hsd_verify_step: sub-probability draft_probs[u] must satisfy 0 <= sum <= 1 + 1e-6");
            }
            if (z > 1.0) {
                for (double& p : d.probs) {
                    p /= z;
                }
            }
        } else {
            if (!(z > 0.0 && std::isfinite(z)) || z < 1.0 - 1e-6 || z > 1.0 + 1e-6) {
                throw std::invalid_argument(
                    "tree_hsd_verify_step: draft_probs[u] must sum to 1.0 (within 1e-6) for exact Z_d");
            }
            for (double& p : d.probs) {
                p /= z;
            }
        }
    }
    return d;
}

// Linear O(|P| + |Q|) align_residual (replaces quadratic o3b_spec_host.cpp:645!).
static SparseDist align_residual(
    const SparseDist& P,
    const SparseDist& Q,
    double log_rho) {
    TokProbTable q_tbl(Q);
    std::vector<double> q_aligned(P.ids.size(), 0.0);
    for (size_t i = 0; i < P.ids.size(); ++i) {
        q_aligned[i] = q_tbl.lookup(P.ids[i]);
    }
    SparseDist out;
    out.ids = P.ids;
    out.probs = sign_split_residual_fp64(P.probs, q_aligned, log_rho);
    return out;
}

static SparseDist remove_token_and_renorm(const SparseDist& D, int32_t tok) {
    SparseDist out;
    out.ids.reserve(D.ids.size());
    out.probs.reserve(D.probs.size());
    for (size_t i = 0; i < D.ids.size(); ++i) {
        if (D.ids[i] != tok && D.probs[i] > 0.0) {
            out.ids.push_back(D.ids[i]);
            out.probs.push_back(D.probs[i]);
        }
    }
    const double z = neumaier_sum_fp64(out.probs.data(), out.probs.size());
    if (!(z > 0.0 && std::isfinite(z))) {
        return SparseDist{};
    }
    // Direct division avoids subnormal z -> (1.0 / z = +inf) -> NaN (UP5-P0b)
    std::transform(out.probs.begin(), out.probs.end(), out.probs.begin(), [z](double p) { return p / z; });
    return out;
}

// UP2-P11 Sub-Prob q' Site 5 (o3b_spec_host.cpp:874):
// Divide remaining Q'_rem entries by (1 - Q_0(c1)) — preserving missing mass m_0 —
// NOT (1 - m_0 - Q_0(c1)) = sum(Q'_0) - Q_0(c1)!
static SparseDist remove_token_and_renorm_subprob(const SparseDist& D, int32_t tok) {
    SparseDist out;
    out.ids.reserve(D.ids.size());
    out.probs.reserve(D.probs.size());
    double q_removed = 0.0;
    for (size_t i = 0; i < D.ids.size(); ++i) {
        if (D.ids[i] == tok) {
            q_removed += std::max(0.0, D.probs[i]);
        } else if (D.probs[i] > 0.0) {
            out.ids.push_back(D.ids[i]);
            out.probs.push_back(D.probs[i]);
        }
    }
    const double denom = 1.0 - q_removed;
    if (!(denom > 0.0 && std::isfinite(denom)) || out.probs.empty()) {
        return SparseDist{};
    }
    const double inv_d = 1.0 / denom;
    for (double& p : out.probs) {
        p *= inv_d;
    }
    return out;
}

} // namespace

TreeHSDVerifyOutput tree_hsd_verify_step(
    const std::vector<int32_t>& token_ids,
    const std::vector<int32_t>& parents,
    const std::vector<uint8_t>& is_spine_first,
    const std::vector<uint8_t>& is_graft_det,
    const std::vector<std::vector<int32_t>>& target_ids,
    const std::vector<std::vector<double>>& target_probs,
    const std::vector<std::vector<int32_t>>& draft_ids,
    const std::vector<std::vector<double>>& draft_probs,
    const std::vector<uint8_t>& exact_flags,
    const std::unordered_map<int32_t, std::vector<double>>& dense_fallback_P,
    const std::vector<double>& u_draws,
    uint64_t seed,
    bool allow_subprob_q_prime,
    bool is_block_verification,
    const std::vector<uint8_t>& is_dropped_qprime,
    const std::vector<uint8_t>& truncated_after_node) {
    const int32_t N = static_cast<int32_t>(token_ids.size());
    TreeHSDVerifyOutput out;
    out.accepted_nodes = {0};
    out.stop_node = 0;
    if (N <= 0 || static_cast<int32_t>(parents.size()) != N) {
        return out;
    }
    // NP-9 (RT1-D5-11): Fail closed if is_graft_det is omitted or length-mismatched!
    if (static_cast<int32_t>(is_graft_det.size()) != N) {
        throw std::invalid_argument(
            "tree_hsd_verify_step: is_graft_det is non-optional and must match token_ids.size()");
    }

    // Build deduplicated children adjacency per parent (seen_child_tok guard prevents L1=0.400!).
    // NP-9 (RT1-D5-11): Sort spine child (is_spine_first && !is_graft_det) strictly BEFORE dedup
    // so a graft carrying the same token can NEVER shadow the stochastic spine at children[p][0]!
    std::vector<std::vector<int32_t>> raw_children(N);
    for (int32_t v = 1; v < N; ++v) {
        const int32_t p = parents[v];
        if (p < 0 || p >= N) {
            continue;
        }
        raw_children[p].push_back(v);
    }
    std::vector<std::vector<int32_t>> children(N);
    for (int32_t p = 0; p < N; ++p) {
        auto& rc = raw_children[p];
        if (rc.size() > 1) {
            std::stable_partition(
                rc.begin(),
                rc.end(),
                [&](int32_t v) {
                    const bool sf = (static_cast<size_t>(v) < is_spine_first.size())
                        ? (is_spine_first[v] != 0)
                        : false;
                    const bool gd = (is_graft_det[v] != 0);
                    return sf && !gd;
                });
        }
        for (int32_t v : rc) {
            const bool dup = std::any_of(children[p].begin(), children[p].end(),
                [&](int32_t existing) { return token_ids[existing] == token_ids[v]; });
            if (dup) {
                out.duplicate_siblings_blocked++;
            } else {
                children[p].push_back(v);
            }
        }
    }

    // UP2-P11 MANDATORY BAN: Explicitly reject mixed L >= 2 sub-probability Block-Verification HSD!
    // Proven max TVD = 0.1580 (mean TVD = 0.0311) in RT2-D5 Counter-Wheel 1.
    if (allow_subprob_q_prime && is_block_verification) {
        std::vector<int32_t> depth(N, 0);
        int32_t max_depth = 0;
        for (int32_t v = 1; v < N; ++v) {
            const int32_t p = parents[v];
            if (p >= 0 && p < N) {
                depth[v] = depth[p] + 1;
                max_depth = std::max(max_depth, depth[v]);
            }
        }
        bool has_subprob = false;
        for (int32_t u = 0; u < static_cast<int32_t>(draft_probs.size()) && u < N; ++u) {
            if (draft_probs[u].empty()) {
                // Empty draft distribution represents m_drop == 1.0 (pure sub-probability!)
                has_subprob = true;
                break;
            }
            double s = 0.0;
            for (double qv : draft_probs[u]) {
                if (qv > 0.0 && std::isfinite(qv)) {
                    s += qv;
                }
            }
            if (s < 1.0 - 1e-6) {
                has_subprob = true;
                break;
            }
        }
        if (has_subprob && max_depth >= 2) {
            throw std::invalid_argument(
                "UP2-P11 BAN: mixed L >= 2 sub-probability Block-Verification HSD is forbidden "
                "(proven max TVD = 0.1580); use token-wise Zero-Z q' or pre-draw D-Cut instead");
        }
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    size_t u_cursor = 0;
    auto next_u = [&]() -> double {
        if (u_cursor < u_draws.size()) {
            return std::clamp(u_draws[u_cursor++], 0.0, 1.0 - 1e-16);
        }
        return u01(rng);
    };

    auto get_P = [&](int32_t u) -> SparseDist {
        return build_target_dist(
            u, target_ids, target_probs, exact_flags, dense_fallback_P, out.used_dense_fallback);
    };
    auto get_Q = [&](int32_t u) -> SparseDist {
        return build_draft_dist(u, draft_ids, draft_probs, allow_subprob_q_prime);
    };

    // Walk starting at root 0. At each node u:
    //  1) If a valid primary spine chain exists from u (is_spine_first && !is_graft_det && Q(c) > 0),
    //     run exact prefix-clamped Tree HSD backward verification along the spine!
    //  2) If the spine rejects back to u, continue seamlessly to untried RRSw/residual siblings
    //     under u (including deterministic Mode B SAM-grafted nodes terminated cleanly against R_u).
    int32_t cur = 0;
    while (true) {
        const auto& chs = children[cur];
        SparseDist P_cur = get_P(cur);
        if (chs.empty()) {
            if (allow_subprob_q_prime &&
                static_cast<size_t>(cur) < truncated_after_node.size() &&
                truncated_after_node[cur] != 0) {
                // UP2-P11 Sub-Prob q' Site 3/4: Truncated leaf draws from R'_cur = norm((P - Q')_+), NOT P_cur!
                SparseDist Q_leaf = get_Q(cur);
                SparseDist R_leaf = align_residual(P_cur, Q_leaf, 0.0);
                out.spine_truncated_qprime = true;
                out.stop_node = cur;
                out.bonus_token = R_leaf.ids.empty() ? P_cur.sample(next_u()) : R_leaf.sample(next_u());
                return out;
            }
            out.stop_node = cur;
            out.bonus_token = P_cur.sample(next_u());
            return out;
        }

        // Identify primary spine starting at cur
        std::vector<int32_t> spine_nodes;
        std::vector<double> spine_log_w;
        int32_t probe = cur;
        double log_w = 0.0;
        bool dropped_root_qp = false;
        bool spine_trunc_qp = false;
        while (!children[probe].empty()) {
            const int32_t c = children[probe][0];
            const bool prim_ok = (static_cast<size_t>(c) < is_spine_first.size())
                ? (is_spine_first[c] != 0)
                : true;
            const bool graft = (static_cast<size_t>(c) < is_graft_det.size())
                && (is_graft_det[c] != 0);
            const bool dropped_flag = allow_subprob_q_prime
                && (static_cast<size_t>(c) < is_dropped_qprime.size())
                && (is_dropped_qprime[c] != 0);
            const bool trunc_here = allow_subprob_q_prime
                && (static_cast<size_t>(probe) < truncated_after_node.size())
                && (truncated_after_node[probe] != 0);
            if (!prim_ok || graft) {
                if (graft) {
                    out.graft_terminated = true;
                }
                break;
            }
            if (dropped_flag || trunc_here) {
                if (probe == cur) {
                    dropped_root_qp = true;
                } else {
                    spine_trunc_qp = true;
                }
                break;
            }
            SparseDist Q_p = get_Q(probe);
            const double qc = Q_p.prob_of(token_ids[c]);
            if (!(qc > 0.0 && std::isfinite(qc))) {
                if (allow_subprob_q_prime) {
                    if (probe == cur) {
                        dropped_root_qp = true;
                    } else {
                        spine_trunc_qp = true;
                    }
                } else {
                    out.graft_terminated = true;
                }
                break;
            }
            SparseDist P_p = (probe == cur) ? P_cur : get_P(probe);
            const double pc = P_p.prob_of(token_ids[c]);
            if (!(pc > 0.0) || !std::isfinite(log_w)) {
                log_w = -std::numeric_limits<double>::infinity();
            } else {
                log_w = std::min(0.0, log_w + std::log(pc) - std::log(qc));
            }
            spine_nodes.push_back(c);
            spine_log_w.push_back(log_w);
            probe = c;
        }
        // Also detect explicit truncation right after the last spine node
        if (!spine_nodes.empty() && allow_subprob_q_prime) {
            const int32_t last_nd = spine_nodes.back();
            if (static_cast<size_t>(last_nd) < truncated_after_node.size()
                && truncated_after_node[last_nd] != 0) {
                spine_trunc_qp = true;
            }
        }

        SparseDist residual_cur = P_cur;

        if (!spine_nodes.empty()) {
            const int32_t L = static_cast<int32_t>(spine_nodes.size());
            // UP2-P11 Sub-Prob q' Site 4 (o3b_spec_host.cpp:750-754, :796-806, :810):
            // When spine is truncated under q' (w_drop == 0), skip deepest full-accept
            // and start backward loop at d = L - 1 (NOT L - 2)!
            if (!spine_trunc_qp) {
                // 1) Deepest node acceptance with probability w_L = exp(spine_log_w[L-1])
                const double w_deep = std::exp(spine_log_w[L - 1]);
                if (next_u() < w_deep) {
                    for (int32_t nd : spine_nodes) {
                        out.accepted_nodes.push_back(nd);
                    }
                    cur = spine_nodes.back();
                    continue;
                }
            } else {
                out.spine_truncated_qprime = true;
            }

            // 2) Intermediate backward stops d = (spine_trunc_qp ? L - 1 : L - 2) down to 0
            const int32_t d_start = spine_trunc_qp ? (L - 1) : (L - 2);
            bool accepted_intermediate = false;
            for (int32_t d = d_start; d >= 0; --d) {
                const int32_t node_d = spine_nodes[d];
                const double w_d = std::exp(spine_log_w[d]);
                SparseDist P_d = get_P(node_d);
                SparseDist Q_d = get_Q(node_d);
                // Linear O(|P_d| + |Q_d|) lookup (replaces quadratic o3b_spec_host.cpp:818!)
                TokProbTable q_tbl_d(Q_d);
                std::vector<double> r_raw(P_d.ids.size(), 0.0);
                std::vector<double> m_next(P_d.ids.size(), 0.0);
                for (size_t i = 0; i < P_d.ids.size(); ++i) {
                    const double qv = q_tbl_d.lookup(P_d.ids[i]);
                    r_raw[i] = std::max(0.0, w_d * P_d.probs[i] - qv);
                    m_next[i] = std::min(qv, w_d * P_d.probs[i]);
                }
                const double Z_d = neumaier_sum_fp64(r_raw.data(), r_raw.size());
                const double M_next = neumaier_sum_fp64(m_next.data(), m_next.size());
                const double denom = 1.0 - M_next;
                const double p_stop = (denom > 0.0) ? std::clamp(Z_d / denom, 0.0, 1.0) : 0.0;
                if (next_u() < p_stop) {
                    for (int32_t k = 0; k <= d; ++k) {
                        out.accepted_nodes.push_back(spine_nodes[k]);
                    }
                    // If node_d has secondary siblings beyond its spine child, test them against R_d;
                    // otherwise sample bonus directly from R_d.
                    SparseDist R_d = align_residual(P_d, Q_d, spine_log_w[d]);
                    if (children[node_d].size() <= 1) {
                        out.stop_node = node_d;
                        out.bonus_token = R_d.sample(next_u());
                        return out;
                    }
                    // Test secondary siblings at node_d against R_d (NP-9 E4: set out.graft_terminated!)
                    int32_t accepted_sib = -1;
                    for (size_t j = 1; j < children[node_d].size(); ++j) {
                        const int32_t sv = children[node_d][j];
                        const bool graft = (static_cast<size_t>(sv) < is_graft_det.size())
                            && (is_graft_det[sv] != 0);
                        if (graft) {
                            out.graft_terminated = true;
                        }
                        const int32_t stok = token_ids[sv];
                        const double rs = R_d.prob_of(stok);
                        if (rs > 0.0 && next_u() < rs) {
                            accepted_sib = sv;
                            break;
                        }
                        R_d = remove_token_and_renorm(R_d, stok);
                    }
                    if (accepted_sib >= 0) {
                        out.accepted_nodes.push_back(accepted_sib);
                        cur = accepted_sib;
                        accepted_intermediate = true;
                        break;
                    }
                    out.stop_node = node_d;
                    out.bonus_token = R_d.ids.empty()
                        ? P_d.sample(next_u())
                        : R_d.sample(next_u());
                    return out;
                }
            }
            if (accepted_intermediate) {
                continue;
            }

            // 3) Spine rejected all the way back to cur -> transition to root residual R0 = norm((P - Q)_+)
            SparseDist Q_cur = get_Q(cur);
            residual_cur = align_residual(P_cur, Q_cur, 0.0);
            constexpr size_t sib_start_idx = 1;

            // UP2-P11 Sub-Prob q' Site 5 (o3b_spec_host.cpp:874):
            // RRSw sibling test for secondary children using Q_rem(. | != c1):
            // under allow_subprob_q_prime divide by (1 - Q_0(c1)) preserving m_0!
            const int32_t c1_tok = token_ids[chs[0]];
            SparseDist Q_rem = allow_subprob_q_prime
                ? remove_token_and_renorm_subprob(Q_cur, c1_tok)
                : remove_token_and_renorm(Q_cur, c1_tok);
            int32_t accepted_sib = -1;
            for (size_t j = sib_start_idx; j < chs.size(); ++j) {
                const int32_t sv = chs[j];
                const int32_t stok = token_ids[sv];
                const bool sib_dropped = allow_subprob_q_prime
                    && (static_cast<size_t>(sv) < is_dropped_qprime.size())
                    && (is_dropped_qprime[sv] != 0);
                if (sib_dropped) {
                    // UP2-P11 Site 5: dropped sub-prob RRSw sibling terminates directly into
                    // sampling R_sib = align_residual(residual_cur, Q'_rem, 0.0) (never raw R'_0
                    // and never continuing into subsequent siblings when chs.size() >= 3!).
                    residual_cur = align_residual(residual_cur, Q_rem, 0.0);
                    break;
                }
                const bool graft = (static_cast<size_t>(sv) < is_graft_det.size())
                    && (is_graft_det[sv] != 0);
                const double q_rem_s = graft ? 0.0 : Q_rem.prob_of(stok);
                if (!graft && q_rem_s > 0.0) {
                    const double r_s = residual_cur.prob_of(stok);
                    const double a_sib = std::min(1.0, r_s / q_rem_s);
                    if (next_u() < a_sib) {
                        accepted_sib = sv;
                        break;
                    }
                    residual_cur = align_residual(residual_cur, Q_rem, 0.0);
                    Q_rem = allow_subprob_q_prime
                        ? remove_token_and_renorm_subprob(Q_rem, stok)
                        : remove_token_and_renorm(Q_rem, stok);
                } else {
                    if (graft) {
                        out.graft_terminated = true;
                    }
                    // Deterministic graft / Q=0 child: exact direct test against residual_cur
                    const double r_s = residual_cur.prob_of(stok);
                    if (r_s > 0.0 && next_u() < r_s) {
                        accepted_sib = sv;
                        break;
                    }
                    residual_cur = remove_token_and_renorm(residual_cur, stok);
                    Q_rem = allow_subprob_q_prime
                        ? remove_token_and_renorm_subprob(Q_rem, stok)
                        : remove_token_and_renorm(Q_rem, stok);
                }
            }
            if (accepted_sib >= 0) {
                out.accepted_nodes.push_back(accepted_sib);
                cur = accepted_sib;
                continue;
            }
            out.stop_node = cur;
            out.bonus_token = residual_cur.ids.empty()
                ? P_cur.sample(next_u())
                : residual_cur.sample(next_u());
            return out;
        }

        // UP2-P11 Sub-Prob q' Site 3 (o3b_spec_host.cpp:776-779, :792, :917-938):
        // When root child c_1 was dropped under sub-probability q', sample from
        // R'_0 = norm((P_cur - Q'_cur)_+), NEVER raw P_cur!
        if (dropped_root_qp) {
            SparseDist Q_cur = get_Q(cur);
            residual_cur = align_residual(P_cur, Q_cur, 0.0);
            out.dropped_root_qprime = true;
            // Secondary non-dropped children after dropped c_1 are tested against R'_0
            int32_t accepted_det = -1;
            for (size_t j = 1; j < chs.size(); ++j) {
                const int32_t sv = chs[j];
                const int32_t stok = token_ids[sv];
                const double r_s = residual_cur.prob_of(stok);
                if (r_s > 0.0 && next_u() < r_s) {
                    accepted_det = sv;
                    break;
                }
                residual_cur = remove_token_and_renorm(residual_cur, stok);
            }
            if (accepted_det >= 0) {
                out.accepted_nodes.push_back(accepted_det);
                cur = accepted_det;
                continue;
            }
            out.stop_node = cur;
            out.bonus_token = residual_cur.ids.empty()
                ? P_cur.sample(next_u())
                : residual_cur.sample(next_u());
            return out;
        }

        // No valid primary spine at cur (e.g., deterministic Mode B SAM graft at root):
        // Test each distinct child directly against residual_cur (log_w reset to 0.0 on accept!).
        int32_t accepted_det = -1;
        for (size_t j = 0; j < chs.size(); ++j) {
            const int32_t sv = chs[j];
            const int32_t stok = token_ids[sv];
            const double r_s = residual_cur.prob_of(stok);
            if (r_s > 0.0 && next_u() < r_s) {
                accepted_det = sv;
                break;
            }
            residual_cur = remove_token_and_renorm(residual_cur, stok);
        }
        if (accepted_det >= 0) {
            out.accepted_nodes.push_back(accepted_det);
            cur = accepted_det;
            continue;
        }
        out.stop_node = cur;
        out.bonus_token = residual_cur.ids.empty()
            ? P_cur.sample(next_u())
            : residual_cur.sample(next_u());
        return out;
    }
}

SparseTargetSupport extract_sparse_target_support_fp32(
    const float* logits_fp32,
    size_t vocab_v,
    double temperature,
    int32_t sparse_top_s,
    const std::vector<int32_t>& extra_ids,
    double tail_mass_tol) {
    SparseTargetSupport out;
    if (vocab_v == 0 || logits_fp32 == nullptr) {
        return out;
    }
    const double inv_t = (temperature > 0.0) ? (1.0 / temperature) : 1.0;

    // Pass 1: find max logit in FP32 promoted on the fly (0 full-vocab FP64 allocation!)
    double max_l = -std::numeric_limits<double>::infinity();
    for (size_t v = 0; v < vocab_v; ++v) {
        const double z = static_cast<double>(logits_fp32[v]) * inv_t;
        if (std::isfinite(z) && z > max_l) {
            max_l = z;
        }
    }
    if (!std::isfinite(max_l)) {
        out.ids.push_back(0);
        out.probs.push_back(1.0);
        out.exact_flag = 1;
        return out;
    }

    const size_t top_s = std::clamp<size_t>(
        static_cast<size_t>(std::max<int32_t>(1, sparse_top_s)), 1, vocab_v);

    // Full small-vocab fast path
    if (vocab_v <= top_s) {
        std::vector<double> ex(vocab_v, 0.0);
        for (size_t v = 0; v < vocab_v; ++v) {
            const double z = static_cast<double>(logits_fp32[v]) * inv_t;
            ex[v] = std::isfinite(z) ? std::exp(z - max_l) : 0.0;
        }
        const double s_ex = neumaier_sum_fp64(ex.data(), vocab_v);
        const double inv_s = (s_ex > 0.0 && std::isfinite(s_ex)) ? (1.0 / s_ex) : 0.0;
        out.ids.resize(vocab_v);
        out.probs.resize(vocab_v);
        for (size_t v = 0; v < vocab_v; ++v) {
            out.ids[v] = static_cast<int32_t>(v);
            out.probs[v] = ex[v] * inv_s;
        }
        out.exact_flag = 1;
        return out;
    }

    // Pass 2: streaming min-heap top-S + exact Neumaier sum_exp in a SINGLE FP32 scan!
    // Memory: O(top_s) (~8 KiB) instead of 529.53 MB float64 copy!
    using HeapItem = std::pair<float, int32_t>; // (logit_fp32, token_id)
    auto cmp = [](const HeapItem& a, const HeapItem& b) {
        return a.first > b.first; // min-heap by logit
    };
    std::vector<HeapItem> heap;
    heap.reserve(top_s + 1);
    double sum_exp = 0.0;
    double sum_comp = 0.0;
    for (size_t v = 0; v < vocab_v; ++v) {
        const float lf = logits_fp32[v];
        const double z = static_cast<double>(lf) * inv_t;
        const double ev = std::isfinite(z) ? std::exp(z - max_l) : 0.0;
        const double t = sum_exp + ev;
        sum_comp += (std::abs(sum_exp) >= std::abs(ev)) ? ((sum_exp - t) + ev) : ((ev - t) + sum_exp);
        sum_exp = t;
        if (heap.size() < top_s) {
            heap.emplace_back(lf, static_cast<int32_t>(v));
            std::push_heap(heap.begin(), heap.end(), cmp);
        } else if (lf > heap.front().first) {
            std::pop_heap(heap.begin(), heap.end(), cmp);
            heap.back() = {lf, static_cast<int32_t>(v)};
            std::push_heap(heap.begin(), heap.end(), cmp);
        }
    }
    const double total_z = sum_exp + sum_comp;
    const double inv_z = (total_z > 0.0 && std::isfinite(total_z)) ? (1.0 / total_z) : 0.0;

    std::vector<int32_t> sup_ids;
    sup_ids.reserve(heap.size() + extra_ids.size());
    for (const auto& it : heap) {
        sup_ids.push_back(it.second);
    }
    for (int32_t eid : extra_ids) {
        if (eid >= 0 && static_cast<size_t>(eid) < vocab_v) {
            sup_ids.push_back(eid);
        }
    }
    std::sort(sup_ids.begin(), sup_ids.end());
    sup_ids.erase(std::unique(sup_ids.begin(), sup_ids.end()), sup_ids.end());

    out.ids = std::move(sup_ids);
    out.probs.resize(out.ids.size(), 0.0);
    for (size_t i = 0; i < out.ids.size(); ++i) {
        const double z = static_cast<double>(logits_fp32[out.ids[i]]) * inv_t;
        out.probs[i] = std::isfinite(z) ? (std::exp(z - max_l) * inv_z) : 0.0;
    }
    const double kept_mass = neumaier_sum_fp64(out.probs.data(), out.probs.size());
    if (kept_mass < 1.0 - tail_mass_tol) {
        out.exact_flag = 0;
        out.dense_fallback_probs.resize(vocab_v, 0.0);
        for (size_t v = 0; v < vocab_v; ++v) {
            const double z = static_cast<double>(logits_fp32[v]) * inv_t;
            out.dense_fallback_probs[v] = std::isfinite(z) ? (std::exp(z - max_l) * inv_z) : 0.0;
        }
    } else {
        out.exact_flag = 1;
    }
    return out;
}

TreeSparkBatchVerifyOutput treespark_verify_batch_fp32(
    const float* logits_fp32,
    size_t num_rows,
    size_t vocab_v,
    double temperature,
    int32_t sparse_top_s,
    const std::vector<std::vector<int32_t>>& tree_token_ids,
    const std::vector<std::vector<int32_t>>& tree_parents,
    const std::vector<std::vector<uint8_t>>& is_spine_first,
    const std::vector<std::vector<uint8_t>>& is_graft_det,
    const std::vector<std::vector<std::vector<int32_t>>>& draft_ids,
    const std::vector<std::vector<std::vector<double>>>& draft_probs,
    const std::vector<std::vector<uint8_t>>& exact_flags,
    const std::vector<std::vector<double>>& u_draws,
    uint64_t seed,
    bool allow_subprob_q_prime,
    bool is_block_verification) {
    TreeSparkBatchVerifyOutput batch_out;
    const size_t B = tree_token_ids.size();
    batch_out.accepted_nodes.reserve(B);
    batch_out.accepted_counts.reserve(B);
    batch_out.emitted_tokens.reserve(B);
    batch_out.duplicate_siblings_blocked.reserve(B);

    // Single hoisted RNG across all B rows (eliminates per-row np.random.default_rng()!)
    std::mt19937_64 batch_rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    size_t row_off = 0;
    for (size_t b = 0; b < B; ++b) {
        const auto& toks_b = tree_token_ids[b];
        const auto& pars_b = tree_parents[b];
        const size_t n_b = toks_b.size();
        if (row_off + n_b > num_rows) {
            throw std::invalid_argument("treespark_verify_batch_fp32: sum(tree sizes) exceeds logits num_rows");
        }
        std::vector<std::vector<int32_t>> t_ids_b(n_b);
        std::vector<std::vector<double>> t_probs_b(n_b);
        std::vector<uint8_t> ef_b(n_b, 1);
        if (b < exact_flags.size() && exact_flags[b].size() == n_b) {
            ef_b = exact_flags[b];
        }
        std::unordered_map<int32_t, std::vector<double>> fb_b;
        bool any_fb = false;

        for (size_t u = 0; u < n_b; ++u) {
            std::vector<int32_t> extra;
            if (b < draft_ids.size() && u < draft_ids[b].size()) {
                extra.insert(extra.end(), draft_ids[b][u].begin(), draft_ids[b][u].end());
            }
            for (size_t ch = 1; ch < n_b; ++ch) {
                if (ch < pars_b.size() && pars_b[ch] == static_cast<int32_t>(u)) {
                    extra.push_back(toks_b[ch]);
                }
            }
            auto sup = extract_sparse_target_support_fp32(
                logits_fp32 + (row_off + u) * vocab_v,
                vocab_v,
                temperature,
                sparse_top_s,
                extra);
            if (sup.exact_flag == 0) {
                ef_b[u] = 0;
                fb_b.emplace(static_cast<int32_t>(u), std::move(sup.dense_fallback_probs));
                any_fb = true;
            }
            t_ids_b[u] = std::move(sup.ids);
            t_probs_b[u] = std::move(sup.probs);
        }

        std::vector<uint8_t> sf_b;
        if (b < is_spine_first.size() && is_spine_first[b].size() == n_b) {
            sf_b = is_spine_first[b];
        } else {
            sf_b.assign(n_b, 0);
            sf_b[0] = 1;
            for (size_t u = 1; u < n_b; ++u) {
                const int32_t p = pars_b[u];
                bool is_first = true;
                for (size_t j = 1; j < u; ++j) {
                    if (pars_b[j] == p) {
                        is_first = false;
                        break;
                    }
                }
                sf_b[u] = is_first ? 1 : 0;
            }
        }
        std::vector<uint8_t> gd_b = (b < is_graft_det.size() && is_graft_det[b].size() == n_b)
            ? is_graft_det[b]
            : std::vector<uint8_t>(n_b, 0);
        std::vector<double> u_b;
        if (b < u_draws.size() && !u_draws[b].empty()) {
            u_b = u_draws[b];
        } else {
            u_b.resize(n_b + 2);
            for (double& uv : u_b) {
                uv = u01(batch_rng);
            }
        }

        const auto empty_ids = std::vector<std::vector<int32_t>>{};
        const auto empty_probs = std::vector<std::vector<double>>{};
        auto hsd_out = tree_hsd_verify_step(
            toks_b,
            pars_b,
            sf_b,
            gd_b,
            t_ids_b,
            t_probs_b,
            (b < draft_ids.size()) ? draft_ids[b] : empty_ids,
            (b < draft_probs.size()) ? draft_probs[b] : empty_probs,
            ef_b,
            fb_b,
            u_b,
            batch_rng(),
            allow_subprob_q_prime,
            is_block_verification);

        std::vector<int32_t> emitted;
        emitted.reserve(hsd_out.accepted_nodes.size());
        for (size_t i = 1; i < hsd_out.accepted_nodes.size(); ++i) {
            emitted.push_back(toks_b[hsd_out.accepted_nodes[i]]);
        }
        emitted.push_back(hsd_out.bonus_token);
        if (any_fb || hsd_out.used_dense_fallback) {
            batch_out.dense_fallback_rows.push_back(static_cast<int32_t>(b));
        }
        batch_out.accepted_counts.push_back(static_cast<int32_t>(hsd_out.accepted_nodes.size()));
        batch_out.accepted_nodes.push_back(std::move(hsd_out.accepted_nodes));
        batch_out.emitted_tokens.push_back(std::move(emitted));
        batch_out.duplicate_siblings_blocked.push_back(hsd_out.duplicate_siblings_blocked);
        row_off += n_b;
    }
    return batch_out;
}

EcoSpecGateDecision evaluate_ecospec_gate(
    double temperature,
    int32_t top_k,
    bool has_w0_trace,
    double std_du_40l,
    double r_pred,
    double delta_t_verify_ms,
    double t_cycle_ms,
    double delta_e_tau,
    double e_tau,
    double t_keep_ms) {
    EcoSpecGateDecision dec;
    dec.gate_topk_snapshot_bytes = kEcoSpecGateTopKSnapshotBytes;
    dec.tier1_deferred_to_track2 = kEcoSpecTier1DeferredToTrack2;

    if (!has_w0_trace || !std::isfinite(std_du_40l) || !std::isfinite(r_pred)) {
        dec.reason = "W0-D5-TRACE metrics missing or non-finite (fail-closed)";
        return dec;
    }
    dec.w0_trace_passed = (std_du_40l >= kEcoSpecStdDu40LMin) && (r_pred >= kEcoSpecRPredMin);
    if (!dec.w0_trace_passed) {
        dec.reason = "W0-D5-TRACE gate failed (requires std(dU_40L) >= 0.60 && r_pred >= 0.45)";
        return dec;
    }
    if (!(t_cycle_ms > 0.0 && std::isfinite(t_cycle_ms)) ||
        !(e_tau > 0.0 && std::isfinite(e_tau)) ||
        !std::isfinite(delta_t_verify_ms) ||
        !std::isfinite(delta_e_tau) ||
        !std::isfinite(t_keep_ms)) {
        dec.reason = "Invalid timing/tau metrics for net-win inequality";
        return dec;
    }
    dec.verify_saving_ratio = delta_t_verify_ms / t_cycle_ms;
    dec.cost_ratio = (std::abs(delta_e_tau) / e_tau) + (std::max(0.0, t_keep_ms) / t_cycle_ms);
    dec.net_win_passed = dec.verify_saving_ratio > dec.cost_ratio;
    if (!dec.net_win_passed) {
        dec.reason = "Net-win gate failed (dT_verify/T_cycle <= |dE[tau]|/E[tau] + T_Keep/T_cycle)";
        return dec;
    }
    dec.enabled = true;
    if (!(temperature > 0.0)) {
        dec.mode = "t0_post_draw";
        dec.reason = "Greedy T=0 post-draw EcoSpec truncation permitted";
    } else if (top_k > 0 && top_k <= kEcoSpecFilteredMaxTopK) {
        dec.mode = "filtered_zero_z_qprime";
        dec.reason = "Filtered top_k<=64 T>0: Token-wise Zero-Z q' on S_filt only (mixed L>=2 BV/HSD banned)";
    } else {
        dec.mode = "unfiltered_predraw_dcut";
        dec.reason = "Unfiltered T>0: pre-draw D-Cut + is_graft_det=1 siblings only (post-draw forbidden)";
    }
    return dec;
}

// ============================================================================
// NP-1 (RT1-D1-12): Zero-Python-Upcast C++20 TreeSpark T>0 FP64 Softmax + HSD
// ============================================================================

std::vector<TreeHSDVerifyOutput> treespark_verify_batch_logits_fp32(
    const float* logits_ptr,
    size_t total_rows,
    size_t vocab_size,
    double temperature,
    int32_t sparse_top_s,
    const std::vector<std::vector<int32_t>>& tree_token_ids,
    const std::vector<std::vector<int32_t>>& tree_parents,
    const std::vector<std::vector<uint8_t>>& is_spine_first,
    const std::vector<std::vector<uint8_t>>& is_graft_det,
    const std::vector<std::vector<std::vector<int32_t>>>& draft_ids,
    const std::vector<std::vector<std::vector<double>>>& draft_probs,
    const std::vector<std::vector<uint8_t>>& exact_flags,
    const std::vector<std::unordered_map<int32_t, std::vector<double>>>& dense_fallback_P,
    const std::vector<std::vector<double>>& u_draws,
    uint64_t seed) {
    if (logits_ptr == nullptr || vocab_size == 0) {
        throw std::invalid_argument("treespark_verify_batch_logits_fp32: empty logits");
    }
    if (!(temperature > 0.0 && std::isfinite(temperature))) {
        throw std::invalid_argument("treespark_verify_batch_logits_fp32: temperature must be finite > 0");
    }
    const size_t B = tree_token_ids.size();
    if (tree_parents.size() != B || draft_ids.size() != B || draft_probs.size() != B) {
        throw std::invalid_argument("treespark_verify_batch_logits_fp32: batch size mismatch");
    }
    const size_t expected_rows = std::accumulate(
        tree_token_ids.begin(), tree_token_ids.end(), size_t{0},
        [](size_t acc, const std::vector<int32_t>& toks) { return acc + toks.size(); });
    if (total_rows < expected_rows) {
        throw std::invalid_argument("treespark_verify_batch_logits_fp32: logits row count < sum(seq_lens)");
    }

    const double inv_t = 1.0 / temperature;
    const size_t top_s = std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(std::max(1, sparse_top_s)), vocab_size));

    std::vector<double> probs_full(vocab_size, 0.0);
    std::vector<double> exp_buf(vocab_size, 0.0);
    std::vector<int32_t> order(vocab_size, 0);
    std::vector<TreeHSDVerifyOutput> outputs;
    outputs.reserve(B);

    size_t row_off = 0;
    for (size_t b = 0; b < B; ++b) {
        const auto& toks_b = tree_token_ids[b];
        const auto& pars_b = tree_parents[b];
        const size_t n_b = toks_b.size();
        if (pars_b.size() != n_b) {
            throw std::invalid_argument("treespark_verify_batch_logits_fp32: tree_parents length mismatch");
        }
        const auto& d_ids_b = draft_ids[b];
        const auto& d_probs_b = draft_probs[b];

        std::vector<uint8_t> ef_b;
        if (b < exact_flags.size() && !exact_flags[b].empty()) {
            ef_b = exact_flags[b];
        } else {
            ef_b.assign(n_b, 1u);
        }

        std::unordered_map<int32_t, std::vector<double>> fb_b;
        if (b < dense_fallback_P.size()) {
            fb_b = dense_fallback_P[b];
        }

        std::vector<std::vector<int32_t>> t_ids_b;
        std::vector<std::vector<double>> t_probs_b;
        t_ids_b.reserve(n_b);
        t_probs_b.reserve(n_b);

        for (size_t u = 0; u < n_b; ++u) {
            const float* row_f = logits_ptr + (row_off + u) * vocab_size;
            double m_l = -std::numeric_limits<double>::infinity();
            for (size_t v = 0; v < vocab_size; ++v) {
                const double zv = static_cast<double>(row_f[v]) * inv_t;
                exp_buf[v] = zv;
                if (zv > m_l) m_l = zv;
            }
            for (size_t v = 0; v < vocab_size; ++v) {
                const double zv = exp_buf[v];
                exp_buf[v] = std::isfinite(zv) ? std::exp(zv - m_l) : 0.0;
            }
            const double s_ex = std::max(neumaier_sum_fp64(exp_buf.data(), vocab_size), 1e-300);
            const double inv_s = 1.0 / s_ex;
            for (size_t v = 0; v < vocab_size; ++v) {
                probs_full[v] = exp_buf[v] * inv_s;
            }

            if (vocab_size <= top_s) {
                std::vector<int32_t> ids(vocab_size);
                std::iota(ids.begin(), ids.end(), 0);
                t_ids_b.push_back(std::move(ids));
                t_probs_b.push_back(probs_full);
            } else {
                std::iota(order.begin(), order.end(), 0);
                const size_t cut = vocab_size - top_s;
                std::nth_element(
                    order.begin(), order.begin() + static_cast<ptrdiff_t>(cut), order.end(),
                    [&probs_full](int32_t a, int32_t c) { return probs_full[a] < probs_full[c]; });
                std::vector<int32_t> sup_ids;
                sup_ids.reserve(top_s + 64);
                for (size_t i = cut; i < vocab_size; ++i) {
                    sup_ids.push_back(order[i]);
                }
                if (u < d_ids_b.size()) {
                    std::copy_if(
                        d_ids_b[u].begin(), d_ids_b[u].end(), std::back_inserter(sup_ids),
                        [vocab_size](int32_t tid) {
                            return tid >= 0 && static_cast<size_t>(tid) < vocab_size;
                        });
                }
                for (size_t ch_u = 1; ch_u < n_b; ++ch_u) {
                    if (pars_b[ch_u] == static_cast<int32_t>(u)) {
                        const int32_t ctok = toks_b[ch_u];
                        if (ctok >= 0 && static_cast<size_t>(ctok) < vocab_size) {
                            sup_ids.push_back(ctok);
                        }
                    }
                }
                std::sort(sup_ids.begin(), sup_ids.end());
                sup_ids.erase(std::unique(sup_ids.begin(), sup_ids.end()), sup_ids.end());

                std::vector<double> sup_probs;
                sup_probs.reserve(sup_ids.size());
                std::transform(
                    sup_ids.begin(), sup_ids.end(), std::back_inserter(sup_probs),
                    [&probs_full](int32_t id) { return probs_full[static_cast<size_t>(id)]; });
                const double mass = neumaier_sum_fp64(sup_probs.data(), sup_probs.size());
                if (u < ef_b.size() && ef_b[u] == 1u && mass < 1.0 - 1e-7) {
                    ef_b[u] = 0u;
                    if (fb_b.find(static_cast<int32_t>(u)) == fb_b.end()) {
                        fb_b.emplace(static_cast<int32_t>(u), probs_full);
                    }
                }
                t_ids_b.push_back(std::move(sup_ids));
                t_probs_b.push_back(std::move(sup_probs));
            }
        }

        std::vector<uint8_t> sf_b;
        if (b < is_spine_first.size() && !is_spine_first[b].empty()) {
            sf_b = is_spine_first[b];
        } else {
            sf_b.assign(n_b, 0u);
            for (size_t u = 0; u < n_b; ++u) {
                if (u == 0) {
                    sf_b[u] = 1u;
                } else if (pars_b[u] >= 0) {
                    auto it = std::find(pars_b.begin() + 1, pars_b.end(), pars_b[u]);
                    const size_t first_ch = (it != pars_b.end())
                        ? static_cast<size_t>(it - pars_b.begin())
                        : u;
                    sf_b[u] = (u == first_ch) ? 1u : 0u;
                }
            }
        }
        std::vector<uint8_t> gd_b = (b < is_graft_det.size() && !is_graft_det[b].empty())
            ? is_graft_det[b]
            : std::vector<uint8_t>(n_b, 0u);
        std::vector<double> u_b;
        if (b < u_draws.size() && !u_draws[b].empty()) {
            u_b = u_draws[b];
        } else {
            std::mt19937_64 rng(seed ^ (0x9E3779B97F4A7C15ULL * (b + 1ULL)));
            std::uniform_real_distribution<double> uni(0.0, 1.0);
            u_b.resize(n_b + 2);
            std::generate(u_b.begin(), u_b.end(), [&uni, &rng]() { return uni(rng); });
        }

        outputs.push_back(tree_hsd_verify_step(
            toks_b, pars_b, sf_b, gd_b, t_ids_b, t_probs_b,
            d_ids_b, d_probs_b, ef_b, fb_b, u_b, seed + b));
        row_off += n_b;
    }
    return outputs;
}

// ============================================================================
// 2. SA-IS + ReversedStaticSA + Layout B UnifiedOASAM + TenantPrefixTrie + SpinPool
// ============================================================================

namespace sais {

static inline bool is_lms(const std::vector<uint8_t>& t, int32_t i) {
    return i > 0 && t[i] == 1 && t[i - 1] == 0;
}

static void get_buckets(
    const int32_t* s, int32_t n, int32_t K, std::vector<int32_t>& bkt, bool end) {
    std::fill(bkt.begin(), bkt.begin() + K, 0);
    for (int32_t i = 0; i < n; ++i) {
        bkt[s[i]]++;
    }
    int32_t sum = 0;
    for (int32_t i = 0; i < K; ++i) {
        sum += bkt[i];
        bkt[i] = end ? sum : (sum - bkt[i]);
    }
}

static void induce_sal(
    const int32_t* s, int32_t* SA, int32_t n, int32_t K,
    const std::vector<uint8_t>& t, std::vector<int32_t>& bkt) {
    get_buckets(s, n, K, bkt, false);
    for (int32_t i = 0; i < n; ++i) {
        const int32_t j = SA[i] - 1;
        if (j >= 0 && t[j] == 0) {
            SA[bkt[s[j]]++] = j;
        }
    }
}

static void induce_sas(
    const int32_t* s, int32_t* SA, int32_t n, int32_t K,
    const std::vector<uint8_t>& t, std::vector<int32_t>& bkt) {
    get_buckets(s, n, K, bkt, true);
    for (int32_t i = n - 1; i >= 0; --i) {
        const int32_t j = SA[i] - 1;
        if (j >= 0 && t[j] == 1) {
            SA[--bkt[s[j]]] = j;
        }
    }
}

static void build_impl(const int32_t* s, int32_t* SA, int32_t n, int32_t K) {
    if (n <= 1) {
        if (n == 1) {
            SA[0] = 0;
        }
        return;
    }
    std::vector<uint8_t> t(n, 0);
    t[n - 1] = 1;
    for (int32_t i = n - 2; i >= 0; --i) {
        t[i] = (s[i] < s[i + 1] || (s[i] == s[i + 1] && t[i + 1] == 1)) ? 1 : 0;
    }
    std::vector<int32_t> bkt(K, 0);
    get_buckets(s, n, K, bkt, true);
    std::fill(SA, SA + n, -1);
    for (int32_t i = 1; i < n; ++i) {
        if (is_lms(t, i)) {
            SA[--bkt[s[i]]] = i;
        }
    }
    induce_sal(s, SA, n, K, t, bkt);
    induce_sas(s, SA, n, K, t, bkt);

    int32_t n1 = 0;
    for (int32_t i = 0; i < n; ++i) {
        if (is_lms(t, SA[i])) {
            SA[n1++] = SA[i];
        }
    }
    std::fill(SA + n1, SA + n, -1);
    int32_t name = 0;
    int32_t prev = -1;
    for (int32_t i = 0; i < n1; ++i) {
        const int32_t pos = SA[i];
        bool diff = false;
        for (int32_t d = 0; d < n; ++d) {
            if (prev == -1 || s[pos + d] != s[prev + d] || t[pos + d] != t[prev + d]) {
                diff = true;
                break;
            } else if (d > 0 && (is_lms(t, pos + d) || is_lms(t, prev + d))) {
                break;
            }
        }
        if (diff) {
            name++;
            prev = pos;
        }
        SA[n1 + (pos >> 1)] = name - 1;
    }
    for (int32_t i = n - 1, j = n - 1; i >= n1; --i) {
        if (SA[i] >= 0) {
            SA[j--] = SA[i];
        }
    }
    int32_t* SA1 = SA;
    int32_t* s1 = SA + n - n1;
    if (name < n1) {
        build_impl(s1, SA1, n1, name);
    } else {
        for (int32_t i = 0; i < n1; ++i) {
            SA1[s1[i]] = i;
        }
    }
    get_buckets(s, n, K, bkt, true);
    int32_t j = 0;
    for (int32_t i = 1; i < n; ++i) {
        if (is_lms(t, i)) {
            s1[j++] = i;
        }
    }
    for (int32_t i = 0; i < n1; ++i) {
        SA1[i] = s1[SA1[i]];
    }
    std::fill(SA + n1, SA + n, -1);
    for (int32_t i = n1 - 1; i >= 0; --i) {
        const int32_t p = SA[i];
        SA[i] = -1;
        SA[--bkt[s[p]]] = p;
    }
    induce_sal(s, SA, n, K, t, bkt);
    induce_sas(s, SA, n, K, t, bkt);
}

static std::vector<int32_t> build_sa(const std::vector<int32_t>& tokens, int32_t vocab) {
    const int32_t L = static_cast<int32_t>(tokens.size());
    if (L == 0) {
        return {};
    }
    std::vector<int32_t> s(L + 1);
    for (int32_t i = 0; i < L; ++i) {
        s[i] = std::clamp(tokens[i], 0, vocab - 1) + 1;
    }
    s[L] = 0;
    std::vector<int32_t> sa_full(L + 1);
    build_impl(s.data(), sa_full.data(), L + 1, vocab + 1);
    std::vector<int32_t> sa(L);
    std::memcpy(sa.data(), sa_full.data() + 1, static_cast<size_t>(L) * sizeof(int32_t));
    return sa;
}

} // namespace sais

void ReversedStaticSA::build(const std::vector<int32_t>& fwd_tokens) {
    L = static_cast<int32_t>(fwd_tokens.size());
    if (L <= 0) {
        clear();
        return;
    }
    rev.resize(L);
    for (int32_t i = 0; i < L; ++i) {
        rev[i] = std::clamp(fwd_tokens[L - 1 - i], 0, kVocabSize - 1);
    }
    sa = sais::build_sa(rev, kVocabSize);
    bkt_start.assign(kVocabSize + 1, 0);
    for (int32_t i = 0; i < L; ++i) {
        bkt_start[rev[i] + 1]++;
    }
    for (int32_t v = 1; v <= kVocabSize; ++v) {
        bkt_start[v] += bkt_start[v - 1];
    }
}

void ReversedStaticSA::clear() {
    L = 0;
    rev.clear();
    sa.clear();
    bkt_start.clear();
}

SAQueryResult ReversedStaticSA::query(
    const int32_t* tail,
    int32_t tail_len,
    int32_t max_d,
    int32_t max_cont) const {
    SAQueryResult res;
    if (tail_len <= 0 || L <= 0 || bkt_start.empty()) {
        return res;
    }
    const int32_t t0 = tail[tail_len - 1];
    if (t0 < 0 || t0 >= kVocabSize) {
        return res;
    }
    int32_t l = bkt_start[t0];
    int32_t r = bkt_start[t0 + 1];
    if (l >= r) {
        return res;
    }
    int32_t best_l = l;
    int32_t best_r = r;
    int32_t best_d = 1;
    const int32_t lim = std::min(tail_len, max_d);
    for (int32_t d = 1; d < lim; ++d) {
        const int32_t target = tail[tail_len - 1 - d];
        if (r - l == 1) {
            const int32_t pos = sa[l] + d;
            if (pos >= L || rev[pos] != target) {
                break;
            }
            best_d = d + 1;
            best_l = l;
            best_r = r;
            continue;
        }
        int32_t lo = l;
        int32_t hi = r;
        while (lo < hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            const int32_t pos = sa[mid] + d;
            const int32_t val = (pos < L) ? rev[pos] : -1;
            if (val < target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const int32_t nl = lo;
        if (nl >= r) {
            break;
        }
        const int32_t pos_nl = sa[nl] + d;
        if (pos_nl >= L || rev[pos_nl] != target) {
            break;
        }
        hi = r;
        while (lo < hi) {
            const int32_t mid = lo + ((hi - lo) >> 1);
            const int32_t pos = sa[mid] + d;
            const int32_t val = (pos < L) ? rev[pos] : -1;
            if (val <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        l = nl;
        r = lo;
        best_d = d + 1;
        best_l = l;
        best_r = r;
    }

    res.mlen = best_d;
    res.l = best_l;
    res.r = best_r;
    if (best_d <= 0 || best_l >= best_r) {
        return res;
    }

    // Compute modal continuation token and empirical agreement p_emp over [best_l, best_r)
    const int32_t range = best_r - best_l;
    if (range == 1) {
        const int32_t rp = sa[best_l];
        if (rp > 0) {
            res.cont_tok = rev[rp - 1];
            res.p_emp = 1.0;
            const int32_t take = std::min(max_cont, rp);
            res.draft_tokens.reserve(take);
            for (int32_t k = 1; k <= take; ++k) {
                res.draft_tokens.push_back(rev[rp - k]);
            }
        }
    } else {
        const int32_t sample_n = std::min(range, 32);
        std::array<int32_t, 32> cand_toks{};
        std::array<int32_t, 32> cand_rps{};
        int32_t valid = 0;
        for (int32_t i = 0; i < sample_n; ++i) {
            const int32_t rp = sa[best_l + i];
            if (rp > 0) {
                cand_toks[valid] = rev[rp - 1];
                cand_rps[valid] = rp;
                valid++;
            }
        }
        if (valid > 0) {
            int32_t best_tok = cand_toks[0];
            int32_t best_rp = cand_rps[0];
            int32_t best_cnt = 1;
            for (int32_t i = 0; i < valid; ++i) {
                const int32_t target_tok = cand_toks[i];
                const int32_t cnt = static_cast<int32_t>(
                    std::count(cand_toks.begin(), cand_toks.begin() + valid, target_tok));
                if (cnt > best_cnt) {
                    best_cnt = cnt;
                    best_tok = cand_toks[i];
                    best_rp = cand_rps[i];
                }
            }
            res.cont_tok = best_tok;
            res.p_emp = static_cast<double>(best_cnt) / static_cast<double>(valid);
            const int32_t take = std::min(max_cont, best_rp);
            res.draft_tokens.reserve(take);
            for (int32_t k = 1; k <= take; ++k) {
                res.draft_tokens.push_back(rev[best_rp - k]);
            }
        }
    }
    return res;
}

// ============================================================================
// UnifiedOASAM (Layout B: 1.063 MiB/slot, 65,536-slot open-addressed table)
// ============================================================================

struct UnifiedOASAM::AsyncRebuildState {
    std::future<std::unique_ptr<UnifiedOASAM>> future;
    std::vector<int32_t> delta_tokens;
    bool in_flight = false;
    int32_t rebuild_count = 0;
};

UnifiedOASAM::UnifiedOASAM()
    : async_rebuild_(std::make_unique<AsyncRebuildState>()) {
    nodes_.resize(kSamMaxStates);
    htab_.assign(kSamHashSize, {kSamEmptyKey, -1});
    touched_htab_.reserve(3 * kSamMaxLen);
    cedges_.reserve(3 * kSamMaxLen);
    tokens_.reserve(kSamMaxLen);
    reset_fast();
}

UnifiedOASAM::~UnifiedOASAM() {
    cancel_async_rebuild();
}

UnifiedOASAM::UnifiedOASAM(UnifiedOASAM&&) noexcept = default;
UnifiedOASAM& UnifiedOASAM::operator=(UnifiedOASAM&&) noexcept = default;

size_t UnifiedOASAM::footprint_bytes() const {
    return nodes_.capacity() * sizeof(Node)
        + htab_.capacity() * sizeof(HashSlot)
        + touched_htab_.capacity() * sizeof(uint32_t)
        + cedges_.capacity() * sizeof(CloneEdge)
        + tokens_.capacity() * sizeof(int32_t);
}

void UnifiedOASAM::cancel_async_rebuild() {
    if (async_rebuild_ && async_rebuild_->in_flight && async_rebuild_->future.valid()) {
        (void)async_rebuild_->future.get();
    }
    if (async_rebuild_) {
        async_rebuild_->in_flight = false;
        async_rebuild_->delta_tokens.clear();
    }
}

void UnifiedOASAM::reset_fast() {
    cancel_async_rebuild();
    for (uint32_t idx : touched_htab_) {
        htab_[idx].key = kSamEmptyKey;
    }
    touched_htab_.clear();
    cedges_.clear();
    tokens_.clear();
    sz_ = 1;
    last_ = 0;
    nodes_[0] = {-1, 0, -1, -1};
}

void UnifiedOASAM::swap_from(UnifiedOASAM& other) noexcept {
    cancel_async_rebuild();
    other.cancel_async_rebuild();
    nodes_.swap(other.nodes_);
    htab_.swap(other.htab_);
    touched_htab_.swap(other.touched_htab_);
    cedges_.swap(other.cedges_);
    tokens_.swap(other.tokens_);
    std::swap(sz_, other.sz_);
    std::swap(last_, other.last_);
}

bool UnifiedOASAM::async_rebuild_in_flight() const {
    return async_rebuild_ && async_rebuild_->in_flight;
}

int32_t UnifiedOASAM::async_rebuild_count() const {
    return async_rebuild_ ? async_rebuild_->rebuild_count : 0;
}

void UnifiedOASAM::start_async_rebuild() {
    if (!async_rebuild_ || async_rebuild_->in_flight) {
        return;
    }
    const int32_t keep_n = std::min<int32_t>(
        kSamAsyncRebuildKeep, static_cast<int32_t>(tokens_.size()));
    std::vector<int32_t> snapshot(tokens_.end() - keep_n, tokens_.end());
    async_rebuild_->delta_tokens.clear();
    async_rebuild_->in_flight = true;
    async_rebuild_->future = std::async(
        std::launch::async,
        [snap = std::move(snapshot)]() -> std::unique_ptr<UnifiedOASAM> {
            auto fresh = std::make_unique<UnifiedOASAM>();
            for (int32_t t : snap) {
                fresh->extend_core(t);
            }
            return fresh;
        });
}

void UnifiedOASAM::finish_async_rebuild(bool wait) {
    if (!async_rebuild_ || !async_rebuild_->in_flight || !async_rebuild_->future.valid()) {
        return;
    }
    if (!wait) {
        if (async_rebuild_->future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return;
        }
    }
    auto fresh = async_rebuild_->future.get();
    async_rebuild_->in_flight = false;
    auto deltas = std::move(async_rebuild_->delta_tokens);
    async_rebuild_->delta_tokens.clear();
    if (!fresh) {
        return;
    }
    // Replay delta tokens appended during background rebuild (O(delta) microseconds on hot path!)
    for (int32_t t : deltas) {
        fresh->extend_core(t);
    }
    nodes_.swap(fresh->nodes_);
    htab_.swap(fresh->htab_);
    touched_htab_.swap(fresh->touched_htab_);
    cedges_.swap(fresh->cedges_);
    tokens_.swap(fresh->tokens_);
    sz_ = fresh->sz_;
    last_ = fresh->last_;
    async_rebuild_->rebuild_count++;
}

void UnifiedOASAM::poll_async_rebuild() {
    finish_async_rebuild(false);
}

int32_t UnifiedOASAM::find_edge(int32_t s, int32_t tok) const {
    const uint32_t key = pack_key(s, tok);
    uint32_t idx = hash_key(key) & kSamHashMask;
    while (true) {
        const uint32_t k = htab_[idx].key;
        if (k == key) {
            return htab_[idx].to;
        }
        if (k == kSamEmptyKey) {
            return -1;
        }
        idx = (idx + 1) & kSamHashMask;
    }
}

void UnifiedOASAM::insert_new_edge(int32_t s, int32_t tok, int32_t to) {
    const uint32_t key = pack_key(s, tok);
    uint32_t idx = hash_key(key) & kSamHashMask;
    while (htab_[idx].key != kSamEmptyKey) {
        idx = (idx + 1) & kSamHashMask;
    }
    htab_[idx] = {key, to};
    touched_htab_.push_back(idx);
    const int32_t ei = static_cast<int32_t>(cedges_.size());
    cedges_.push_back({tok, nodes_[s].clone_head});
    nodes_[s].clone_head = ei;
}

void UnifiedOASAM::update_edge(int32_t s, int32_t tok, int32_t to) {
    const uint32_t key = pack_key(s, tok);
    uint32_t idx = hash_key(key) & kSamHashMask;
    while (htab_[idx].key != key) {
        idx = (idx + 1) & kSamHashMask;
    }
    htab_[idx].to = to;
}

void UnifiedOASAM::extend_core(int32_t tok) {
    if (tok < 0 || tok >= kVocabSize || static_cast<int32_t>(tokens_.size()) >= kSamMaxLen) {
        return;
    }
    const int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);
    const int32_t cur = sz_++;
    nodes_[cur] = {0, nodes_[last_].len + 1, pos, -1};
    int32_t p = last_;
    while (p != -1 && find_edge(p, tok) == -1) {
        insert_new_edge(p, tok, cur);
        p = nodes_[p].link;
    }
    if (p == -1) {
        nodes_[cur].link = 0;
    } else {
        const int32_t q = find_edge(p, tok);
        if (nodes_[p].len + 1 == nodes_[q].len) {
            nodes_[cur].link = q;
        } else {
            const int32_t clone = sz_++;
            nodes_[clone] = {nodes_[q].link, nodes_[p].len + 1, nodes_[q].endpos, -1};
            for (int32_t e = nodes_[q].clone_head; e != -1; e = cedges_[e].next) {
                const int32_t ctok = cedges_[e].tok;
                const int32_t cto = find_edge(q, ctok);
                insert_new_edge(clone, ctok, cto);
            }
            while (p != -1 && find_edge(p, tok) == q) {
                update_edge(p, tok, clone);
                p = nodes_[p].link;
            }
            nodes_[q].link = nodes_[cur].link = clone;
        }
    }
    last_ = cur;
}

void UnifiedOASAM::extend(int32_t tok) {
    if (tok < 0 || tok >= kVocabSize) {
        return;
    }
    // Check if an in-flight async rebuild already completed (non-blocking O(delta) swap!).
    if (async_rebuild_ && async_rebuild_->in_flight) {
        finish_async_rebuild(false);
    }
    // If still full before async build finished, complete the in-flight rebuild cleanly.
    if (static_cast<int32_t>(tokens_.size()) >= kSamMaxLen) {
        if (async_rebuild_ && async_rebuild_->in_flight) {
            finish_async_rebuild(true);
        } else {
            start_async_rebuild();
            finish_async_rebuild(true);
        }
    }
    if (async_rebuild_ && async_rebuild_->in_flight) {
        async_rebuild_->delta_tokens.push_back(tok);
    }
    extend_core(tok);
    // Launch double-buffered async 8K SAM rebuild early at 7,168 tokens (zero hot-path spike!).
    if (static_cast<int32_t>(tokens_.size()) >= kSamAsyncRebuildTrigger &&
        (!async_rebuild_ || !async_rebuild_->in_flight)) {
        start_async_rebuild();
    }
}

SAMQueryResult UnifiedOASAM::query_earlier(
    const int32_t* tail,
    int32_t tlen,
    int32_t max_cont) const {
    SAMQueryResult res;
    if (tlen <= 0 || tokens_.empty()) {
        return res;
    }
    int32_t s = 0;
    int32_t mlen = 0;
    const int32_t start = std::max(0, tlen - 64);
    const int32_t cur_end = static_cast<int32_t>(tokens_.size()) - 1;
    for (int32_t i = start; i < tlen; ++i) {
        const int32_t t = tail[i];
        if (t < 0 || t >= kVocabSize) {
            s = 0;
            mlen = 0;
            continue;
        }
        while (s != 0 && find_edge(s, t) == -1) {
            s = nodes_[s].link;
            mlen = nodes_[s].len;
        }
        const int32_t nxt = find_edge(s, t);
        if (nxt != -1) {
            s = nxt;
            mlen++;
        } else {
            s = 0;
            mlen = 0;
        }
    }
    int32_t v = s;
    while (v > 0) {
        const int32_t ep = nodes_[v].endpos;
        if (ep >= 0 && ep < cur_end && ep + 1 < static_cast<int32_t>(tokens_.size())) {
            res.mlen = std::min(mlen, nodes_[v].len);
            res.cont_tok = tokens_[ep + 1];
            const int32_t avail = static_cast<int32_t>(tokens_.size()) - (ep + 1);
            const int32_t take = std::min(max_cont, avail);
            res.draft_tokens.reserve(take);
            for (int32_t k = 0; k < take; ++k) {
                res.draft_tokens.push_back(tokens_[ep + 1 + k]);
            }
            break;
        }
        v = nodes_[v].link;
    }
    return res;
}

// ============================================================================
// TenantPrefixTrie (Strictly Isolated Per tenant_id — LRU-32 Bounded + FlatCSRTrie!)
// ============================================================================

TenantPrefixTrie::TenantPrefixTrie(
    int32_t max_depth,
    size_t max_nodes_per_tenant,
    size_t max_tenants)
    : max_depth_(std::max(4, max_depth)),
      max_nodes_per_tenant_(std::max<size_t>(256, max_nodes_per_tenant)),
      max_tenants_(std::max<size_t>(1, max_tenants)) {}

void TenantPrefixTrie::touch_lru(const std::string& tenant_id, TenantStore& store) {
    (void)tenant_id;
    lru_order_.splice(lru_order_.begin(), lru_order_, store.lru_it);
    store.lru_it = lru_order_.begin();
}

// Flat open-addressed edge table for TenantPrefixTrie (zero per-node std::unordered_map!)
static inline uint64_t trie_hash64(uint64_t k) {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebull;
    k ^= k >> 31;
    return k;
}

int32_t TenantPrefixTrie::TenantStore::find_edge(int32_t parent, int32_t tok) const {
    if (edges.empty() || parent < 0 || tok < 0) return -1;
    const uint64_t key = EdgeSlot::pack_key(parent, tok);
    const size_t mask = edges.size() - 1;
    size_t idx = static_cast<size_t>(trie_hash64(key)) & mask;
    while (true) {
        const EdgeSlot& sl = edges[idx];
        if (sl.key == key) return sl.child;
        if (sl.key == 0xFFFFFFFFFFFFFFFFull) return -1;
        idx = (idx + 1) & mask;
    }
}

void TenantPrefixTrie::TenantStore::insert_edge(int32_t parent, int32_t tok, int32_t child) {
    const uint64_t key = EdgeSlot::pack_key(parent, tok);
    if ((edge_count + 1) * 2 > edges.size()) {
        const size_t new_sz = edges.empty() ? 64 : edges.size() * 2;
        std::vector<EdgeSlot> grown(new_sz);
        const size_t mask = new_sz - 1;
        for (const EdgeSlot& sl : edges) {
            if (sl.key == 0xFFFFFFFFFFFFFFFFull) continue;
            size_t idx = static_cast<size_t>(trie_hash64(sl.key)) & mask;
            while (grown[idx].key != 0xFFFFFFFFFFFFFFFFull) idx = (idx + 1) & mask;
            grown[idx] = sl;
        }
        edges.swap(grown);
    }
    const size_t mask = edges.size() - 1;
    size_t idx = static_cast<size_t>(trie_hash64(key)) & mask;
    while (edges[idx].key != 0xFFFFFFFFFFFFFFFFull && edges[idx].key != key) {
        idx = (idx + 1) & mask;
    }
    if (edges[idx].key == 0xFFFFFFFFFFFFFFFFull) edge_count++;
    edges[idx].key = key;
    edges[idx].child = child;
}

void TenantPrefixTrie::insert_sequence(
    const std::string& tenant_id,
    const std::vector<int32_t>& tokens) {
    if (tenant_id.empty() || tokens.size() < 2) {
        return;
    }
    auto existing = tenants_.find(tenant_id);
    if (existing == tenants_.end()) {
        // Enforce LRU-32 (or configured max_tenants_) cap BEFORE inserting new tenant!
        while (tenants_.size() >= max_tenants_ && !lru_order_.empty()) {
            const std::string victim = lru_order_.back();
            lru_order_.pop_back();
            tenants_.erase(victim);
        }
        lru_order_.push_front(tenant_id);
        TenantStore created;
        created.lru_it = lru_order_.begin();
        existing = tenants_.emplace(tenant_id, std::move(created)).first;
    } else {
        touch_lru(tenant_id, existing->second);
    }
    auto& store = existing->second;
    const int32_t n = static_cast<int32_t>(tokens.size());
    // Index reversed n-grams ending at position i with continuation tokens[i+1]
    const int32_t start_i = std::max(0, n - 4096);
    for (int32_t i = start_i; i + 1 < n; ++i) {
        int32_t cur = 0;
        const int32_t cont = tokens[i + 1];
        const int32_t max_d = std::min(max_depth_, i + 1);
        for (int32_t d = 0; d < max_d; ++d) {
            const int32_t tok = tokens[i - d];
            if (tok < 0) {
                break;
            }
            int32_t nxt = store.find_edge(cur, tok);
            if (nxt < 0) {
                if (store.nodes.size() >= max_nodes_per_tenant_) {
                    break;
                }
                nxt = static_cast<int32_t>(store.nodes.size());
                store.insert_edge(cur, tok, nxt);
                TrieNode nd;
                nd.tok = tok;
                nd.next_tok = cont;
                nd.hits = 1;
                store.nodes.push_back(nd);
            } else {
                store.nodes[nxt].next_tok = cont;
                store.nodes[nxt].hits++;
            }
            cur = nxt;
        }
    }
}

void TenantPrefixTrie::adopt_staged_tenant(
    const std::string& tenant_id,
    TenantPrefixTrie& staged) {
    if (tenant_id.empty()) {
        staged.clear_all();
        return;
    }
    auto src_it = staged.tenants_.find(tenant_id);
    if (src_it == staged.tenants_.end()) {
        staged.clear_all();
        return;
    }
    auto dst_it = tenants_.find(tenant_id);
    if (dst_it == tenants_.end()) {
        while (tenants_.size() >= max_tenants_ && !lru_order_.empty()) {
            const std::string victim = lru_order_.back();
            lru_order_.pop_back();
            tenants_.erase(victim);
        }
        lru_order_.push_front(tenant_id);
        TenantStore created;
        created.lru_it = lru_order_.begin();
        created.nodes = std::move(src_it->second.nodes);
        created.edges = std::move(src_it->second.edges);
        created.edge_count = src_it->second.edge_count;
        tenants_.emplace(tenant_id, std::move(created));
    } else {
        TenantStore& dst = dst_it->second;
        const TenantStore& src = src_it->second;
        if (!src.nodes.empty() && !dst.nodes.empty()) {
            std::vector<std::vector<std::pair<int32_t, int32_t>>> adj(src.nodes.size());
            for (const auto& e : src.edges) {
                if (e.key != 0xFFFFFFFFFFFFFFFFull && e.child >= 0) {
                    const int32_t ep = static_cast<int32_t>(e.key >> 32);
                    const int32_t et = static_cast<int32_t>(e.key & 0xFFFFFFFFull);
                    if (ep >= 0 && static_cast<size_t>(ep) < adj.size()) {
                        adj[static_cast<size_t>(ep)].emplace_back(et, e.child);
                    }
                }
            }
            std::vector<std::pair<int32_t, int32_t>> stack;
            stack.emplace_back(0, 0);
            while (!stack.empty()) {
                const auto [src_idx, dst_idx] = stack.back();
                stack.pop_back();
                for (const auto& [tok, src_child] : adj[static_cast<size_t>(src_idx)]) {
                    const TrieNode& sc = src.nodes[static_cast<size_t>(src_child)];
                    const int32_t existing = dst.find_edge(dst_idx, tok);
                    if (existing < 0) {
                        if (dst.nodes.size() >= max_nodes_per_tenant_) {
                            continue;
                        }
                        const int32_t new_idx = static_cast<int32_t>(dst.nodes.size());
                        TrieNode nd;
                        nd.tok = sc.tok;
                        nd.next_tok = sc.next_tok;
                        nd.hits = sc.hits;
                        dst.nodes.push_back(std::move(nd));
                        dst.insert_edge(dst_idx, tok, new_idx);
                        if (!adj[static_cast<size_t>(src_child)].empty()) {
                            stack.emplace_back(src_child, new_idx);
                        }
                    } else {
                        TrieNode& dc = dst.nodes[static_cast<size_t>(existing)];
                        if (sc.next_tok >= 0) {
                            dc.next_tok = sc.next_tok;
                        }
                        dc.hits += sc.hits;
                        if (!adj[static_cast<size_t>(src_child)].empty()) {
                            stack.emplace_back(src_child, existing);
                        }
                    }
                }
            }
        }
        touch_lru(tenant_id, dst);
    }
    staged.clear_all();
}

TenantPrefixTrie::TrieMatch TenantPrefixTrie::query_suffix(
    const std::string& tenant_id,
    const int32_t* tail,
    int32_t tlen,
    int32_t max_cont) const {
    TrieMatch out;
    if (tenant_id.empty() || tlen <= 0) {
        return out;
    }
    auto tit = tenants_.find(tenant_id);
    if (tit == tenants_.end()) {
        return out;
    }
    const auto& store = tit->second;
    const auto& nodes = store.nodes;
    int32_t cur = 0;
    int32_t depth = 0;
    const int32_t lim = std::min(tlen, max_depth_);
    for (int32_t d = 0; d < lim; ++d) {
        const int32_t tok = tail[tlen - 1 - d];
        const int32_t nxt = store.find_edge(cur, tok);
        if (nxt < 0) {
            break;
        }
        cur = nxt;
        depth = d + 1;
    }
    if (depth <= 0 || nodes[cur].next_tok < 0) {
        return out;
    }
    out.mlen = depth;
    // Roll forward up to max_cont greedy continuations within THIS tenant's trie ONLY
    std::vector<int32_t> window(tail + std::max(0, tlen - max_depth_), tail + tlen);
    for (int32_t step = 0; step < max_cont; ++step) {
        int32_t c2 = 0;
        int32_t d2 = 0;
        const int32_t wlen = static_cast<int32_t>(window.size());
        const int32_t lim2 = std::min(wlen, max_depth_);
        for (int32_t d = 0; d < lim2; ++d) {
            const int32_t nxt = store.find_edge(c2, window[wlen - 1 - d]);
            if (nxt < 0) {
                break;
            }
            c2 = nxt;
            d2 = d + 1;
        }
        if (d2 < std::min(depth, 4) || nodes[c2].next_tok < 0) {
            break;
        }
        const int32_t nxt = nodes[c2].next_tok;
        out.draft_tokens.push_back(nxt);
        window.push_back(nxt);
    }
    return out;
}

FlatCSRTrie TenantPrefixTrie::build_flat_csr(const std::string& tenant_id) const {
    FlatCSRTrie csr;
    csr.max_depth = max_depth_;
    auto tit = tenants_.find(tenant_id);
    if (tit == tenants_.end()) {
        return csr;
    }
    const auto& nodes = tit->second.nodes;
    const size_t n = nodes.size();
    csr.tok.reserve(n);
    csr.next_tok.reserve(n);
    csr.hits.reserve(n);
    csr.first_child.reserve(n);
    csr.num_children.reserve(n);
    std::vector<std::vector<std::pair<int32_t, int32_t>>> adj(n);
    size_t total_edges = 0;
    for (const auto& e : tit->second.edges) {
        if (e.key != 0xFFFFFFFFFFFFFFFFull && e.child >= 0) {
            const int32_t ep = static_cast<int32_t>(e.key >> 32);
            const int32_t et = static_cast<int32_t>(e.key & 0xFFFFFFFFull);
            if (ep >= 0 && static_cast<size_t>(ep) < n) {
                adj[static_cast<size_t>(ep)].emplace_back(et, e.child);
                ++total_edges;
            }
        }
    }
    csr.edge_tok.reserve(total_edges);
    csr.edge_dst.reserve(total_edges);
    for (size_t i = 0; i < n; ++i) {
        const auto& nd = nodes[i];
        auto& sorted_edges = adj[i];
        std::sort(sorted_edges.begin(), sorted_edges.end());
        csr.tok.push_back(nd.tok);
        csr.next_tok.push_back(nd.next_tok);
        csr.hits.push_back(nd.hits);
        csr.first_child.push_back(static_cast<uint32_t>(csr.edge_tok.size()));
        csr.num_children.push_back(static_cast<uint32_t>(sorted_edges.size()));
        for (const auto& kv : sorted_edges) {
            csr.edge_tok.push_back(kv.first);
            csr.edge_dst.push_back(kv.second);
        }
    }
    return csr;
}

void TenantPrefixTrie::evict_tenant(const std::string& tenant_id) {
    auto it = tenants_.find(tenant_id);
    if (it != tenants_.end()) {
        lru_order_.erase(it->second.lru_it);
        tenants_.erase(it);
    }
}

void TenantPrefixTrie::clear_all() {
    tenants_.clear();
    lru_order_.clear();
}

size_t TenantPrefixTrie::memory_bytes() const {
    size_t bytes = 0;
    for (const auto& kv : tenants_) {
        const auto& nodes = kv.second.nodes;
        bytes += nodes.capacity() * sizeof(TrieNode);
        bytes += kv.second.edges.capacity() * sizeof(EdgeSlot);
    }
    return bytes;
}

// ============================================================================
// NP-9: MutableTailOASAM64 (64K, 8 B bit-packed slot, 8.50 MiB/tenant)
// ============================================================================

MutableTailOASAM64::MutableTailOASAM64() {
    nodes_.resize(kSam64KMaxStates);
    htab_packed_.assign(kSam64KHtabSize, 0ULL);
    touched_.reserve(kSam64KMaxEdges);
    cedges_.reserve(kSam64KMaxEdges);
    tokens_.reserve(kSam64KTailCap);
    reset_fast();
}

void MutableTailOASAM64::reset_fast() {
    for (uint32_t idx : touched_) {
        htab_packed_[idx] = 0ULL;
    }
    touched_.clear();
    cedges_.clear();
    tokens_.clear();
    nodes_[0] = {-1, 0, -1, -1};
    sz_ = 1;
    last_ = 0;
}

size_t MutableTailOASAM64::footprint_bytes() const {
    return nodes_.capacity() * sizeof(Node)
        + htab_packed_.capacity() * sizeof(uint64_t)
        + touched_.capacity() * sizeof(uint32_t)
        + cedges_.capacity() * sizeof(CloneEdge)
        + tokens_.capacity() * sizeof(uint32_t);
}

int32_t MutableTailOASAM64::find_edge(int32_t s, uint32_t tok) const {
    const uint64_t key = pack_key35(s, tok);
    uint32_t idx = slot_idx(key);
    while (true) {
        const uint64_t v = htab_packed_[idx];
        if (v == 0ULL) {
            return -1;
        }
        if ((v >> 18) == key) {
            return static_cast<int32_t>(v & ((1ULL << 18) - 1ULL));
        }
        idx = (idx + 1u) & kSam64KHtabMask;
    }
}

void MutableTailOASAM64::insert_new_edge(int32_t s, uint32_t tok, int32_t to) {
    const uint64_t key = pack_key35(s, tok);
    uint32_t idx = slot_idx(key);
    while (htab_packed_[idx] != 0ULL) {
        idx = (idx + 1u) & kSam64KHtabMask;
    }
    htab_packed_[idx] = pack_slot53(key, to);
    touched_.push_back(idx);
    const int32_t ei = static_cast<int32_t>(cedges_.size());
    cedges_.push_back({static_cast<int32_t>(tok), nodes_[static_cast<size_t>(s)].clone_head});
    nodes_[static_cast<size_t>(s)].clone_head = ei;
}

void MutableTailOASAM64::update_edge(int32_t s, uint32_t tok, int32_t to) {
    const uint64_t key = pack_key35(s, tok);
    uint32_t idx = slot_idx(key);
    while ((htab_packed_[idx] >> 18) != key) {
        idx = (idx + 1u) & kSam64KHtabMask;
    }
    htab_packed_[idx] = pack_slot53(key, to);
}

void MutableTailOASAM64::extend(uint32_t tok) {
    if (tok >= static_cast<uint32_t>(kVocabSize)) {
        return;
    }
    if (tokens_.size() >= kSam64KTailCap) {
        // Keep trailing halo when caller extends past 64K directly without manager flush
        const size_t keep_n = std::min<size_t>(kEpochHaloLen, tokens_.size());
        std::vector<uint32_t> halo(tokens_.end() - static_cast<std::ptrdiff_t>(keep_n), tokens_.end());
        reset_fast();
        for (uint32_t t : halo) {
            extend(t);
        }
    }
    const int32_t pos = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);
    const int32_t cur = sz_++;
    nodes_[static_cast<size_t>(cur)] = {0, nodes_[static_cast<size_t>(last_)].len + 1, pos, -1};
    int32_t p = last_;
    while (p != -1 && find_edge(p, tok) == -1) {
        insert_new_edge(p, tok, cur);
        p = nodes_[static_cast<size_t>(p)].link;
    }
    if (p == -1) {
        nodes_[static_cast<size_t>(cur)].link = 0;
    } else {
        const int32_t q = find_edge(p, tok);
        if (nodes_[static_cast<size_t>(p)].len + 1 == nodes_[static_cast<size_t>(q)].len) {
            nodes_[static_cast<size_t>(cur)].link = q;
        } else {
            const int32_t clone = sz_++;
            nodes_[static_cast<size_t>(clone)] = {
                nodes_[static_cast<size_t>(q)].link,
                nodes_[static_cast<size_t>(p)].len + 1,
                nodes_[static_cast<size_t>(q)].endpos,
                -1
            };
            for (int32_t e = nodes_[static_cast<size_t>(q)].clone_head; e != -1; e = cedges_[static_cast<size_t>(e)].next) {
                const uint32_t ctok = static_cast<uint32_t>(cedges_[static_cast<size_t>(e)].tok);
                const int32_t cto = find_edge(q, ctok);
                insert_new_edge(clone, ctok, cto);
            }
            while (p != -1 && find_edge(p, tok) == q) {
                update_edge(p, tok, clone);
                p = nodes_[static_cast<size_t>(p)].link;
            }
            nodes_[static_cast<size_t>(q)].link = clone;
            nodes_[static_cast<size_t>(cur)].link = clone;
        }
    }
    last_ = cur;
}

SAMQueryResult MutableTailOASAM64::query_earlier(
    const int32_t* tail,
    int32_t tlen,
    int32_t max_cont) const {
    SAMQueryResult res;
    if (tlen <= 0 || tokens_.empty() || max_cont <= 0) {
        return res;
    }
    int32_t s = 0;
    int32_t mlen = 0;
    const int32_t start = std::max(0, tlen - 256);
    const int32_t cur_end = static_cast<int32_t>(tokens_.size()) - 1;
    for (int32_t i = start; i < tlen; ++i) {
        const int32_t ti = tail[i];
        if (ti < 0 || ti >= kVocabSize) {
            s = 0;
            mlen = 0;
            continue;
        }
        const uint32_t t = static_cast<uint32_t>(ti);
        while (s != 0 && find_edge(s, t) == -1) {
            s = nodes_[static_cast<size_t>(s)].link;
            mlen = nodes_[static_cast<size_t>(s)].len;
        }
        const int32_t nxt = find_edge(s, t);
        if (nxt != -1) {
            s = nxt;
            mlen++;
        } else {
            s = 0;
            mlen = 0;
        }
    }
    int32_t v = s;
    while (v > 0) {
        const int32_t ep = nodes_[static_cast<size_t>(v)].endpos;
        if (ep >= 0 && ep < cur_end && ep + 1 < static_cast<int32_t>(tokens_.size())) {
            res.mlen = std::min(mlen, nodes_[static_cast<size_t>(v)].len);
            res.cont_tok = static_cast<int32_t>(tokens_[static_cast<size_t>(ep + 1)]);
            const int32_t avail = static_cast<int32_t>(tokens_.size()) - (ep + 1);
            const int32_t take = std::min(max_cont, avail);
            res.draft_tokens.reserve(static_cast<size_t>(take));
            for (int32_t k = 0; k < take; ++k) {
                res.draft_tokens.push_back(static_cast<int32_t>(tokens_[static_cast<size_t>(ep + 1 + k)]));
            }
            break;
        }
        v = nodes_[static_cast<size_t>(v)].link;
    }
    return res;
}

// ============================================================================
// NP-9: FrozenEpochSA256K (Layout F1, 9.980 B/tok, 256-tok Halo, Async SA-IS)
// ============================================================================

FrozenEpochSA256K FrozenEpochSA256K::build(
    uint64_t ep_id,
    const std::string& tid,
    const std::vector<uint32_t>& fwd_with_halo,
    uint32_t halo_len) {
    FrozenEpochSA256K ep;
    ep.epoch_id = ep_id;
    ep.tenant_id = tid;
    ep.halo_len = std::min<uint32_t>(halo_len, static_cast<uint32_t>(fwd_with_halo.size()));
    ep.payload_len = static_cast<uint32_t>(fwd_with_halo.size()) - ep.halo_len;

    const auto t0 = std::chrono::steady_clock::now();
    ep.tokens = fwd_with_halo;
    const int32_t N = static_cast<int32_t>(ep.tokens.size());
    if (N > 0) {
        std::vector<int32_t> rev_i32(static_cast<size_t>(N));
        for (int32_t i = 0; i < N; ++i) {
            const uint32_t tk = ep.tokens[static_cast<size_t>(N - 1 - i)];
            rev_i32[static_cast<size_t>(i)] = static_cast<int32_t>(
                std::min<uint32_t>(tk, static_cast<uint32_t>(kVocabSize - 1)));
        }
        std::vector<int32_t> sa_i32 = sais::build_sa(rev_i32, kVocabSize);
        ep.sa.resize(static_cast<size_t>(N));
        for (int32_t i = 0; i < N; ++i) {
            ep.sa[static_cast<size_t>(i)] = static_cast<uint32_t>(sa_i32[static_cast<size_t>(i)]);
        }
        ep.bkt1_start.assign(static_cast<size_t>(kVocabSize) + 1u, 0u);
        for (int32_t i = 0; i < N; ++i) {
            const uint32_t tok = ep.rev_tok(ep.sa[static_cast<size_t>(i)]);
            if (tok < static_cast<uint32_t>(kVocabSize)) {
                ep.bkt1_start[static_cast<size_t>(tok) + 1u]++;
            }
        }
        for (uint32_t v = 1u; v <= static_cast<uint32_t>(kVocabSize); ++v) {
            ep.bkt1_start[v] += ep.bkt1_start[v - 1u];
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    ep.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ep;
}

SAMQueryResult FrozenEpochSA256K::query(
    const int32_t* tail,
    int32_t tlen,
    int32_t max_d,
    int32_t max_cont) const {
    SAMQueryResult res;
    if (tlen < 1 || sa.empty() || bkt1_start.empty() || max_cont <= 0) {
        return res;
    }
    const int32_t last_i = tail[tlen - 1];
    if (last_i < 0 || last_i >= kVocabSize) {
        return res;
    }
    const uint32_t N = static_cast<uint32_t>(tokens.size());
    uint32_t lo = bkt1_start[static_cast<size_t>(last_i)];
    uint32_t hi = bkt1_start[static_cast<size_t>(last_i) + 1u];
    if (lo >= hi) {
        return res;
    }
    const int32_t max_depth = std::min(tlen, max_d);
    int32_t matched = 1;
    for (int32_t d = 1; d < max_depth; ++d) {
        const int32_t want_i = tail[tlen - 1 - d];
        if (want_i < 0 || want_i >= kVocabSize) {
            break;
        }
        if (hi - lo == 1u) {
            const uint32_t pos = sa[lo] + static_cast<uint32_t>(d);
            if (pos >= N || static_cast<int32_t>(rev_tok(pos)) != want_i) {
                break;
            }
            matched = d + 1;
            continue;
        }
        uint32_t l = lo;
        uint32_t r = hi;
        while (l < r) {
            const uint32_t mid = l + ((r - l) >> 1);
            const uint32_t p = sa[mid];
            const int32_t ch = (p + static_cast<uint32_t>(d) < N)
                ? static_cast<int32_t>(rev_tok(p + static_cast<uint32_t>(d)))
                : -1;
            if (ch < want_i) {
                l = mid + 1u;
            } else {
                r = mid;
            }
        }
        const uint32_t nlo = l;
        r = hi;
        while (l < r) {
            const uint32_t mid = l + ((r - l) >> 1);
            const uint32_t p = sa[mid];
            const int32_t ch = (p + static_cast<uint32_t>(d) < N)
                ? static_cast<int32_t>(rev_tok(p + static_cast<uint32_t>(d)))
                : -1;
            if (ch <= want_i) {
                l = mid + 1u;
            } else {
                r = mid;
            }
        }
        const uint32_t nhi = l;
        if (nlo >= nhi) {
            break;
        }
        lo = nlo;
        hi = nhi;
        matched = d + 1;
    }

    const uint32_t scan_lim = std::min<uint32_t>(hi - lo, 8u);
    for (uint32_t s = 0u; s < scan_lim; ++s) {
        const uint32_t rev_p = sa[lo + s];
        const uint32_t fwd_end = N - 1u - rev_p;
        if (fwd_end + 1u < N) {
            res.mlen = matched;
            res.cont_tok = static_cast<int32_t>(tokens[fwd_end + 1u]);
            const uint32_t avail = N - (fwd_end + 1u);
            const uint32_t take = std::min<uint32_t>(static_cast<uint32_t>(max_cont), avail);
            res.draft_tokens.reserve(take);
            for (uint32_t k = 0u; k < take; ++k) {
                res.draft_tokens.push_back(static_cast<int32_t>(tokens[fwd_end + 1u + k]));
            }
            break;
        }
    }
    return res;
}

// ============================================================================
// NP-9: ChunkedEpochSAMManager (Global Adaptive LRU <= 2 GiB / <= 4 GiB, O(1) Evict)
// ============================================================================

ChunkedEpochSAMManager::ChunkedEpochSAMManager(
    uint32_t active_kv_slabs,
    uint32_t epoch_payload_tokens,
    uint32_t halo_tokens)
    : active_kv_slabs_(active_kv_slabs),
      epoch_payload_tokens_(std::max<uint32_t>(1024u, epoch_payload_tokens)),
      halo_tokens_(std::min<uint32_t>(halo_tokens, epoch_payload_tokens_ / 2u)),
      cap_bytes_(active_kv_slabs >= 4u ? kSamCapBytesHighSlabs : kSamCapBytesLowSlabs),
      build_worker_([this]() { this->async_worker_loop(); }) {}

ChunkedEpochSAMManager::~ChunkedEpochSAMManager() {
    {
        std::lock_guard<std::mutex> lk(build_mu_);
        stop_worker_ = true;
    }
    build_cv_.notify_all();
    if (build_worker_.joinable()) {
        build_worker_.join();
    }
}

void ChunkedEpochSAMManager::async_worker_loop() {
    while (true) {
        PendingBuild job;
        {
            std::unique_lock<std::mutex> lk(build_mu_);
            build_cv_.wait(lk, [&]() { return stop_worker_ || !build_queue_.empty(); });
            if (stop_worker_ && build_queue_.empty()) {
                return;
            }
            job = std::move(build_queue_.front());
            build_queue_.pop_front();
            build_in_progress_ = true;
        }
        FrozenEpochSA256K built = FrozenEpochSA256K::build(
            job.epoch_id, job.tenant_id, job.fwd_with_halo, job.halo_len);
        built.parent_epoch_id = job.parent_epoch_id;
        built.is_interim = job.is_interim;
        {
            std::lock_guard<std::mutex> mlk(lru_mu_);
            last_sais_build_ms_ = built.build_ms;
            insert_frozen_locked(job.ws, std::move(built), job.tenant_gen);
        }
        {
            std::lock_guard<std::mutex> lk(build_mu_);
            build_in_progress_ = false;
            if (build_queue_.empty()) {
                build_idle_cv_.notify_all();
            }
        }
    }
}

void ChunkedEpochSAMManager::wait_async_builds() {
    std::unique_lock<std::mutex> lk(build_mu_);
    build_idle_cv_.wait(lk, [&]() { return build_queue_.empty() && !build_in_progress_; });
}

void ChunkedEpochSAMManager::set_active_kv_slabs(uint32_t active_kv_slabs) {
    std::lock_guard<std::mutex> lk(lru_mu_);
    active_kv_slabs_ = active_kv_slabs;
    cap_bytes_ = (active_kv_slabs >= 4u) ? kSamCapBytesHighSlabs : kSamCapBytesLowSlabs;
    enforce_cap_locked();
}

void ChunkedEpochSAMManager::set_global_cap_bytes(uint64_t cap_bytes) {
    std::lock_guard<std::mutex> lk(lru_mu_);
    cap_bytes_ = cap_bytes;
    enforce_cap_locked();
}

std::shared_ptr<ChunkedEpochSAMManager::TenantWorkspace>
ChunkedEpochSAMManager::find_workspace(const std::string& tenant_id) const {
    std::shared_lock<std::shared_mutex> slk(map_mu_);
    auto it = tenants_.find(tenant_id);
    return (it == tenants_.end()) ? nullptr : it->second;
}

std::shared_ptr<ChunkedEpochSAMManager::TenantWorkspace>
ChunkedEpochSAMManager::get_or_create_workspace(const std::string& tenant_id) {
    {
        std::shared_lock<std::shared_mutex> slk(map_mu_);
        auto it = tenants_.find(tenant_id);
        if (it != tenants_.end()) {
            return it->second;
        }
    }
    std::unique_lock<std::shared_mutex> ulk(map_mu_);
    auto it = tenants_.find(tenant_id);
    if (it != tenants_.end()) {
        return it->second;
    }
    auto ws = std::make_shared<TenantWorkspace>();
    ws->mutable_tail = std::make_unique<MutableTailOASAM64>();
    ws->staging.reserve(epoch_payload_tokens_);
    ws->current_parent_epoch_id = next_epoch_id_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t ssz = static_cast<uint64_t>(ws->staging.capacity()) * sizeof(uint32_t);
    ws->staging_bytes_tracked = ssz;
    const uint64_t msz = static_cast<uint64_t>(ws->mutable_tail->footprint_bytes()) + ssz;
    {
        std::lock_guard<std::mutex> llk(lru_mu_);
        used_mutable_bytes_ += msz;
        enforce_cap_locked();
        max_total_bytes_seen_ = std::max(max_total_bytes_seen_, used_mutable_bytes_ + used_frozen_bytes_);
    }
    tenants_.emplace(tenant_id, ws);
    return ws;
}

bool ChunkedEpochSAMManager::evict_oldest_locked(uint64_t* freed_bytes_out) {
    if (lru_.empty()) {
        if (freed_bytes_out) *freed_bytes_out = 0;
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto& victim = lru_.back();
    const uint64_t vsz = static_cast<uint64_t>(victim.epoch.exact_bytes());
    if (victim.ws) {
        auto& tvec = victim.ws->epochs;
        const size_t idx = victim.tenant_vec_idx;
        if (idx < tvec.size()) {
            const size_t last_idx = tvec.size() - 1u;
            if (idx != last_idx) {
                tvec[idx] = tvec[last_idx];
                tvec[idx]->tenant_vec_idx = idx;
            }
            tvec.pop_back();
        }
        victim.ws->has_frozen_epochs.store(!tvec.empty(), std::memory_order_release);
    }
    lru_.pop_back();
    used_frozen_bytes_ = (used_frozen_bytes_ >= vsz) ? (used_frozen_bytes_ - vsz) : 0ULL;
    total_evictions_++;
    const auto t1 = std::chrono::steady_clock::now();
    last_evict_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (freed_bytes_out) *freed_bytes_out = vsz;
    return true;
}

void ChunkedEpochSAMManager::enforce_cap_locked() {
    while ((used_mutable_bytes_ + used_frozen_bytes_) > cap_bytes_ && !lru_.empty()) {
        evict_oldest_locked(nullptr);
    }
}

void ChunkedEpochSAMManager::remove_interim_for_parent_locked(
    TenantWorkspace& ws,
    uint64_t parent_epoch_id) {
    auto& tvec = ws.epochs;
    size_t i = 0;
    while (i < tvec.size()) {
        auto it = tvec[i];
        if (it->epoch.is_interim && it->epoch.parent_epoch_id == parent_epoch_id) {
            const uint64_t vsz = static_cast<uint64_t>(it->epoch.exact_bytes());
            used_frozen_bytes_ = (used_frozen_bytes_ >= vsz) ? (used_frozen_bytes_ - vsz) : 0ULL;
            lru_.erase(it);
            const size_t last_idx = tvec.size() - 1u;
            if (i != last_idx) {
                tvec[i] = tvec[last_idx];
                tvec[i]->tenant_vec_idx = i;
            }
            tvec.pop_back();
        } else {
            ++i;
        }
    }
    ws.has_frozen_epochs.store(!tvec.empty(), std::memory_order_release);
}

void ChunkedEpochSAMManager::insert_frozen_locked(
    const std::shared_ptr<TenantWorkspace>& ws,
    FrozenEpochSA256K&& ep,
    uint64_t expected_gen) {
    if (!ws || ws->generation.load(std::memory_order_acquire) != expected_gen) {
        return; // Tenant was evicted while async SA-IS ran -> discard cleanly!
    }
    if (ep.is_interim && ep.parent_epoch_id != 0 &&
        ep.parent_epoch_id <= ws->last_completed_parent_epoch_id) {
        // Parent full 256K epoch already committed (e.g., sync build beat queued async interim):
        // discard stale interim build so it can never become an orphan!
        return;
    }
    if (!ep.is_interim && ep.parent_epoch_id != 0) {
        // Atomically retire interim 64K sub-epochs before charging the full 256K_F1 epoch
        // so steady-state 32x4M stays strictly at 1.5131 GiB with zero transient cap churn!
        ws->last_completed_parent_epoch_id =
            std::max(ws->last_completed_parent_epoch_id, ep.parent_epoch_id);
        remove_interim_for_parent_locked(*ws, ep.parent_epoch_id);
    }
    const uint64_t sz = static_cast<uint64_t>(ep.exact_bytes());
    while ((used_mutable_bytes_ + used_frozen_bytes_ + sz) > cap_bytes_ && !lru_.empty()) {
        evict_oldest_locked(nullptr);
    }
    if ((used_mutable_bytes_ + used_frozen_bytes_ + sz) > cap_bytes_) {
        // Even with 0 frozen epochs, mutable tails alone exceed cap: refuse inserting over cap!
        return;
    }
    const size_t vec_idx = ws->epochs.size();
    lru_.push_front(LruEntry{ws, vec_idx, std::move(ep)});
    ws->epochs.push_back(lru_.begin());
    ws->has_frozen_epochs.store(true, std::memory_order_release);
    used_frozen_bytes_ += sz;
    max_total_bytes_seen_ = std::max(max_total_bytes_seen_, used_mutable_bytes_ + used_frozen_bytes_);
}

void ChunkedEpochSAMManager::ingest_tokens(
    const std::string& tenant_id,
    const std::vector<int32_t>& tokens,
    bool async_build) {
    if (tenant_id.empty()) {
        throw std::invalid_argument(
            "ChunkedEpochSAMManager::ingest_tokens requires a non-empty authenticated tenant_id");
    }
    if (tokens.empty()) {
        return;
    }

    auto ws = get_or_create_workspace(tenant_id);
    std::vector<PendingBuild> to_build;
    {
        std::lock_guard<std::mutex> wlk(ws->ws_mu);
        uint64_t valid_count = 0;
        const uint64_t cur_gen = ws->generation.load(std::memory_order_acquire);
        for (int32_t raw_t : tokens) {
            if (raw_t < 0 || raw_t >= kVocabSize) {
                continue;
            }
            valid_count++;
            const uint32_t tk = static_cast<uint32_t>(raw_t);
            ws->mutable_tail->extend(tk);
            ws->staging.push_back(tk);
            if (ws->staging.size() >= epoch_payload_tokens_) {
                PendingBuild job;
                job.ws = ws;
                job.epoch_id = ws->current_parent_epoch_id;
                job.parent_epoch_id = ws->current_parent_epoch_id;
                job.is_interim = false;
                job.tenant_gen = cur_gen;
                job.tenant_id = tenant_id;
                job.halo_len = static_cast<uint32_t>(ws->last_halo.size());
                job.fwd_with_halo.reserve(ws->last_halo.size() + ws->staging.size());
                job.fwd_with_halo.insert(job.fwd_with_halo.end(), ws->last_halo.begin(), ws->last_halo.end());
                job.fwd_with_halo.insert(job.fwd_with_halo.end(), ws->staging.begin(), ws->staging.end());
                const size_t h_take = std::min<size_t>(halo_tokens_, ws->staging.size());
                ws->last_halo.assign(
                    ws->staging.end() - static_cast<std::ptrdiff_t>(h_take),
                    ws->staging.end());
                ws->staging.clear();
                ws->staging_interim_cursor = 0;
                ws->current_parent_epoch_id = next_epoch_id_.fetch_add(1, std::memory_order_relaxed);
                to_build.push_back(std::move(job));
            } else if (epoch_payload_tokens_ > kSam64KTailCap &&
                       ws->mutable_tail->num_tokens() >= kSam64KTailCap) {
                const size_t start_with_halo = (ws->staging_interim_cursor >= halo_tokens_)
                    ? (ws->staging_interim_cursor - halo_tokens_)
                    : 0;
                PendingBuild job;
                job.ws = ws;
                job.epoch_id = next_epoch_id_.fetch_add(1, std::memory_order_relaxed);
                job.parent_epoch_id = ws->current_parent_epoch_id;
                job.is_interim = true;
                job.tenant_gen = cur_gen;
                job.tenant_id = tenant_id;
                job.halo_len = static_cast<uint32_t>(ws->staging_interim_cursor - start_with_halo);
                job.fwd_with_halo.assign(
                    ws->staging.begin() + static_cast<std::ptrdiff_t>(start_with_halo),
                    ws->staging.end());
                ws->staging_interim_cursor = ws->staging.size();
                to_build.push_back(std::move(job));

                const size_t h_keep = std::min<size_t>(halo_tokens_, ws->staging.size());
                const size_t h_off = ws->staging.size() - h_keep;
                ws->mutable_tail->reset_fast();
                for (size_t hi = h_off; hi < ws->staging.size(); ++hi) {
                    ws->mutable_tail->extend(ws->staging[hi]);
                }
            }
        }
        if (valid_count > 0) {
            ws->total_ingested.fetch_add(valid_count, std::memory_order_release);
        }
        const uint64_t cur_staging_bytes = static_cast<uint64_t>(ws->staging.capacity()) * sizeof(int32_t);
        {
            // Lock order is strictly ws_mu -> lru_mu_ (lru_mu_ never acquires ws_mu)
            // so concurrent writers on the same tenant can never publish stale staging capacity.
            std::lock_guard<std::mutex> llk(lru_mu_);
            if (ws->generation.load(std::memory_order_acquire) == cur_gen &&
                cur_staging_bytes != ws->staging_bytes_tracked) {
                used_mutable_bytes_ =
                    (used_mutable_bytes_ >= ws->staging_bytes_tracked)
                        ? (used_mutable_bytes_ - ws->staging_bytes_tracked)
                        : 0ULL;
                ws->staging_bytes_tracked = cur_staging_bytes;
                used_mutable_bytes_ += cur_staging_bytes;
                enforce_cap_locked();
                max_total_bytes_seen_ = std::max(max_total_bytes_seen_, used_mutable_bytes_ + used_frozen_bytes_);
            }
        }
    }

    if (to_build.empty()) {
        return;
    }
    if (async_build) {
        {
            std::lock_guard<std::mutex> blk(build_mu_);
            std::move(to_build.begin(), to_build.end(), std::back_inserter(build_queue_));
        }
        build_cv_.notify_one();
    } else {
        for (const auto& j : to_build) {
            FrozenEpochSA256K built = FrozenEpochSA256K::build(
                j.epoch_id, j.tenant_id, j.fwd_with_halo, j.halo_len);
            built.parent_epoch_id = j.parent_epoch_id;
            built.is_interim = j.is_interim;
            std::lock_guard<std::mutex> lk(lru_mu_);
            last_sais_build_ms_ = built.build_ms;
            insert_frozen_locked(j.ws, std::move(built), j.tenant_gen);
        }
    }
}

bool ChunkedEpochSAMManager::has_extra_history_for_slot(
    const std::string& tenant_id,
    uint64_t slot_total_tokens) const {
    if (tenant_id.empty()) {
        return false;
    }
    if (slot_total_tokens > 8192u) {
        return true;
    }
    auto ws = find_workspace(tenant_id);
    if (!ws) {
        return false;
    }
    return ws->has_frozen_epochs.load(std::memory_order_acquire)
        || ws->total_ingested.load(std::memory_order_acquire) > slot_total_tokens;
}

SAMQueryResult ChunkedEpochSAMManager::query(
    const std::string& tenant_id,
    const int32_t* tail,
    int32_t tlen,
    int32_t max_cont) {
    SAMQueryResult best;
    if (tenant_id.empty() || tlen <= 0 || max_cont <= 0) {
        return best;
    }
    auto ws = find_workspace(tenant_id);
    if (!ws) {
        return best;
    }
    {
        std::lock_guard<std::mutex> wlk(ws->ws_mu);
        if (ws->mutable_tail) {
            auto r0 = ws->mutable_tail->query_earlier(tail, tlen, max_cont);
            if (r0.mlen > best.mlen && !r0.draft_tokens.empty()) {
                best = std::move(r0);
            }
        }
    }
    if (best.mlen >= 32 || !ws->has_frozen_epochs.load(std::memory_order_acquire)) {
        return best;
    }
    std::lock_guard<std::mutex> llk(lru_mu_);
    for (int i = static_cast<int>(ws->epochs.size()) - 1; i >= 0; --i) {
        auto it = ws->epochs[static_cast<size_t>(i)];
        auto r = it->epoch.query(tail, tlen, 256, max_cont);
        if (r.mlen > best.mlen && !r.draft_tokens.empty()) {
            best = std::move(r);
            lru_.splice(lru_.begin(), lru_, it);
            if (best.mlen >= 32) {
                break;
            }
        }
    }
    return best;
}

uint64_t ChunkedEpochSAMManager::evict_for_pressure(uint64_t target_free_bytes) {
    std::lock_guard<std::mutex> lk(lru_mu_);
    uint64_t freed = 0ULL;
    while (freed < target_free_bytes && !lru_.empty()) {
        uint64_t one = 0ULL;
        if (!evict_oldest_locked(&one)) {
            break;
        }
        freed += one;
    }
    return freed;
}

bool ChunkedEpochSAMManager::evict_oldest_epoch() {
    std::lock_guard<std::mutex> lk(lru_mu_);
    return evict_oldest_locked(nullptr);
}

void ChunkedEpochSAMManager::evict_tenant(const std::string& tenant_id) {
    std::shared_ptr<TenantWorkspace> ws;
    {
        std::unique_lock<std::shared_mutex> ulk(map_mu_);
        auto tit = tenants_.find(tenant_id);
        if (tit == tenants_.end()) {
            return;
        }
        ws = std::move(tit->second);
        tenants_.erase(tit);
    }
    ws->generation.fetch_add(1, std::memory_order_release);
    std::lock_guard<std::mutex> llk(lru_mu_);
    for (auto it : ws->epochs) {
        const uint64_t vsz = static_cast<uint64_t>(it->epoch.exact_bytes());
        used_frozen_bytes_ = (used_frozen_bytes_ >= vsz) ? (used_frozen_bytes_ - vsz) : 0ULL;
        lru_.erase(it);
        total_evictions_++;
    }
    ws->epochs.clear();
    ws->has_frozen_epochs.store(false, std::memory_order_release);
    if (ws->mutable_tail) {
        const uint64_t msz = static_cast<uint64_t>(ws->mutable_tail->footprint_bytes()) + ws->staging_bytes_tracked;
        used_mutable_bytes_ = (used_mutable_bytes_ >= msz) ? (used_mutable_bytes_ - msz) : 0ULL;
        ws->staging_bytes_tracked = 0ULL;
    } else if (ws->staging_bytes_tracked > 0ULL) {
        used_mutable_bytes_ = (used_mutable_bytes_ >= ws->staging_bytes_tracked)
            ? (used_mutable_bytes_ - ws->staging_bytes_tracked)
            : 0ULL;
        ws->staging_bytes_tracked = 0ULL;
    }
}

void ChunkedEpochSAMManager::clear_all() {
    wait_async_builds();
    std::unique_lock<std::shared_mutex> ulk(map_mu_);
    std::lock_guard<std::mutex> llk(lru_mu_);
    lru_.clear();
    tenants_.clear();
    used_mutable_bytes_ = 0ULL;
    used_frozen_bytes_ = 0ULL;
}

ChunkedSAMStats ChunkedEpochSAMManager::stats() const {
    ChunkedSAMStats st;
    {
        std::shared_lock<std::shared_mutex> slk(map_mu_);
        st.tenant_count = tenants_.size();
    }
    {
        std::lock_guard<std::mutex> llk(lru_mu_);
        st.cap_bytes = cap_bytes_;
        st.active_kv_slabs = active_kv_slabs_;
        st.mutable_bytes = used_mutable_bytes_;
        st.frozen_bytes = used_frozen_bytes_;
        st.total_bytes = used_mutable_bytes_ + used_frozen_bytes_;
        st.max_total_bytes_seen = max_total_bytes_seen_;
        st.frozen_epoch_count = lru_.size();
        st.total_evictions = total_evictions_;
        st.last_sais_build_ms = last_sais_build_ms_;
        st.last_evict_us = last_evict_us_;
        st.epoch_payload_tokens = epoch_payload_tokens_;
        st.halo_tokens = halo_tokens_;
    }
    {
        std::lock_guard<std::mutex> blk(build_mu_);
        st.pending_async_builds = build_queue_.size() + (build_in_progress_ ? 1u : 0u);
    }
    return st;
}

// ============================================================================
// SASAMSpinPool (UP4-P9 <=4T + 36-slot SAArtifact slab + UP7-P11 adaptive inline
// + pre-wake jitter gate + NP-9 ChunkedEpochSAMManager + canonical waterfill)
// ============================================================================

SASAMSpinPool::SASAMSpinPool(int32_t max_slots, int32_t max_threads, size_t max_tenants)
    : max_slots_(std::max(1, max_slots)),
      // UP4-P9 (RT2-D5-05): strictly clamp <= 4T so legacy callers passing 16 never spawn 11 idle threads.
      max_threads_(std::clamp(max_threads, 1, kDefaultSasamMaxThreads)),
      slots_(static_cast<size_t>(max_slots_)),
      tenant_trie_(32, 65536, max_tenants) {
    free_slab_indices_.reserve(kSAArtifactSlabSlots);
    for (int32_t i = static_cast<int32_t>(kSAArtifactSlabSlots) - 1; i >= 0; --i) {
        free_slab_indices_.push_back(i);
    }
    pending_publish_.reserve(kSAArtifactSlabSlots);
    builder_thread_ = std::thread([this]() { this->builder_loop(); });
    workers_.reserve(static_cast<size_t>(max_threads_ > 1 ? max_threads_ - 1 : 0));
    for (int32_t i = 1; i < max_threads_; ++i) {
        workers_.emplace_back([this, i]() { this->worker_loop(i); });
    }
}

SASAMSpinPool::~SASAMSpinPool() {
    // 1. Stop joinable async builder thread first (waking both build_cv_ and free_slab_cv_).
    builder_stop_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(builder_mu_);
    }
    builder_cv_.notify_all();
    {
        std::lock_guard<std::mutex> plk(publish_mu_);
    }
    free_slab_cv_.notify_all();
    if (builder_thread_.joinable()) {
        builder_thread_.join();
    }
    // 2. Wake and join all persistent cacheline-isolated workers cleanly.
    stop_.store(true, std::memory_order_seq_cst);
    for (int32_t i = 1; i < max_threads_; ++i) {
        auto& ws = worker_sync_[static_cast<size_t>(i)];
        {
            std::lock_guard<std::mutex> lk(ws.mu);
            ws.target_epoch.fetch_add(1, std::memory_order_seq_cst);
        }
        ws.cv.notify_one();
    }
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
}

void SASAMSpinPool::observe_gpu_step_duration_us(double duration_us) noexcept {
    if (duration_us < 0.0 || !std::isfinite(duration_us)) {
        return;
    }
    std::lock_guard<std::mutex> lk(gpu_stat_mu_);
    if (gpu_samples_ == 0u) {
        gpu_mean_us_ = duration_us;
        gpu_m2_us_ = 0.0;
        gpu_samples_ = 1u;
        return;
    }
    if (gpu_samples_ < 64u) {
        gpu_samples_ += 1u;
        const double delta = duration_us - gpu_mean_us_;
        gpu_mean_us_ += delta / static_cast<double>(gpu_samples_);
        const double delta2 = duration_us - gpu_mean_us_;
        gpu_m2_us_ += delta * delta2;
    } else {
        constexpr double kAlpha = 0.1;
        const double diff = duration_us - gpu_mean_us_;
        gpu_mean_us_ += kAlpha * diff;
        const double var_prev = gpu_m2_us_ / 63.0;
        const double var_new = (1.0 - kAlpha) * (var_prev + kAlpha * diff * diff);
        gpu_m2_us_ = var_new * 63.0;
    }
}

double SASAMSpinPool::gpu_step_sigma_us() const noexcept {
    std::lock_guard<std::mutex> lk(gpu_stat_mu_);
    if (gpu_samples_ < 2u) {
        return 0.0;
    }
    const double var = gpu_m2_us_ / static_cast<double>(gpu_samples_ - 1u);
    return (var > 0.0) ? std::sqrt(var) : 0.0;
}

bool SASAMSpinPool::should_pre_wake() const noexcept {
    std::lock_guard<std::mutex> lk(gpu_stat_mu_);
    if (gpu_samples_ < 4u) {
        return false;
    }
    const double var = gpu_m2_us_ / static_cast<double>(gpu_samples_ - 1u);
    const double sigma = (var > 0.0) ? std::sqrt(var) : 0.0;
    return sigma <= kPreWakeMaxSigmaUs;
}

void SASAMSpinPool::wake_worker(int32_t worker_idx, uint64_t target_epoch, bool is_pre_wake) {
    if (worker_idx <= 0 || worker_idx >= max_threads_) {
        return;
    }
    auto& ws = worker_sync_[static_cast<size_t>(worker_idx)];
    if (is_pre_wake) {
        ws.pre_wake_gen.fetch_add(1, std::memory_order_seq_cst);
    } else {
        ws.target_epoch.store(target_epoch, std::memory_order_seq_cst);
    }
    if (ws.parked.load(std::memory_order_seq_cst) != 0u) {
        std::lock_guard<std::mutex> lk(ws.mu);
        ws.cv.notify_one();
    }
}

int32_t SASAMSpinPool::pre_wake_workers(int32_t desired_threads) {
    if (!should_pre_wake() || max_threads_ <= 1) {
        return 0;
    }
    const int32_t eff = std::min(desired_threads, max_threads_);
    const int32_t wake_count = std::min(std::max(0, eff - 1), kMaxSuperPoolThreads - 1);
    for (int32_t i = 1; i <= wake_count; ++i) {
        wake_worker(i, 0ULL, /*is_pre_wake=*/true);
    }
    return wake_count;
}

void SASAMSpinPool::pre_wake(int32_t active_workers) noexcept {
    if (max_threads_ <= 1 || stop_.load(std::memory_order_acquire)) {
        return;
    }
    const int32_t lim = (active_workers <= 0)
        ? max_threads_
        : std::clamp(active_workers, 1, max_threads_);
    for (int32_t w = 1; w < lim; ++w) {
        wake_worker(w, 0ULL, /*is_pre_wake=*/true);
    }
}

int32_t SASAMSpinPool::acquire_slab_locked() {
    if (free_slab_indices_.empty()) {
        return -1;
    }
    const int32_t idx = free_slab_indices_.back();
    free_slab_indices_.pop_back();
    sa_slab_[static_cast<size_t>(idx)].in_use = true;
    return idx;
}

void SASAMSpinPool::release_slab_locked(int32_t idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= kSAArtifactSlabSlots) {
        return;
    }
    SAArtifact& art = sa_slab_[static_cast<size_t>(idx)];
    art.sa.clear();
    art.sam_staging.reset_fast();
    art.staged_trie.clear_all();
    art.tenant_id.clear();
    art.slot_id = -1;
    art.generation = 0;
    art.prompt_len = 0;
    art.in_use = false;
    free_slab_indices_.push_back(idx);
    free_slab_cv_.notify_one();
}

void SASAMSpinPool::builder_loop() {
    while (true) {
        PendingBuildTask task;
        {
            std::unique_lock<std::mutex> lk(builder_mu_);
            builder_cv_.wait(lk, [&]() {
                return builder_stop_.load(std::memory_order_acquire) || !build_queue_.empty();
            });
            if (builder_stop_.load(std::memory_order_acquire) && build_queue_.empty()) {
                return;
            }
            task = std::move(build_queue_.front());
            build_queue_.pop();
        }
        int32_t slab_idx = -1;
        {
            std::unique_lock<std::mutex> plk(publish_mu_);
            if (task.slot_id < 0
                || task.slot_id >= max_slots_
                || task.generation != slots_[static_cast<size_t>(task.slot_id)].generation) {
                continue;
            }
            free_slab_cv_.wait(plk, [&]() {
                return !free_slab_indices_.empty()
                    || builder_stop_.load(std::memory_order_acquire)
                    || task.generation != slots_[static_cast<size_t>(task.slot_id)].generation;
            });
            if (builder_stop_.load(std::memory_order_acquire)
                || task.generation != slots_[static_cast<size_t>(task.slot_id)].generation) {
                continue;
            }
            slab_idx = acquire_slab_locked();
        }
        if (slab_idx < 0) {
            continue;
        }
        SAArtifact& art = sa_slab_[static_cast<size_t>(slab_idx)];
        art.slot_id = task.slot_id;
        art.generation = task.generation;
        art.tenant_id = task.tenant_id;
        art.prompt_len = static_cast<uint64_t>(task.prompt_copy.size());
        art.sa.build(task.prompt_copy);
        art.sam_staging.reset_fast();
        const int32_t start = std::max(0, static_cast<int32_t>(task.prompt_copy.size()) - 4096);
        for (int32_t i = start; i < static_cast<int32_t>(task.prompt_copy.size()); ++i) {
            art.sam_staging.extend(task.prompt_copy[static_cast<size_t>(i)]);
        }
        art.staged_trie.clear_all();
        if (!task.tenant_id.empty()) {
            art.staged_trie.insert_sequence(task.tenant_id, task.prompt_copy);
            chunked_mgr_.ingest_tokens(task.tenant_id, task.prompt_copy, /*async_build=*/true);
        }
        {
            std::lock_guard<std::mutex> plk(publish_mu_);
            pending_publish_.push_back(slab_idx);
        }
    }
}

void SASAMSpinPool::submit_slot_prompt_async(
    int32_t slot_id,
    const std::string& tenant_id,
    const int32_t* data,
    size_t count) {
    if (slot_id < 0 || slot_id >= max_slots_) {
        throw std::out_of_range("SASAMSpinPool::submit_slot_prompt_async: slot_id out of range");
    }
    PendingBuildTask task;
    task.slot_id = slot_id;
    task.tenant_id = tenant_id;
    if (data != nullptr && count > 0) {
        task.prompt_copy.assign(data, data + count);
    }
    {
        std::lock_guard<std::mutex> plk(publish_mu_);
        task.generation = ++slots_[static_cast<size_t>(slot_id)].generation;
    }
    free_slab_cv_.notify_one();
    {
        std::lock_guard<std::mutex> lk(builder_mu_);
        build_queue_.push(std::move(task));
    }
    builder_cv_.notify_one();
}

size_t SASAMSpinPool::drain_pending_publishes() {
    std::vector<int32_t> ready;
    {
        std::lock_guard<std::mutex> plk(publish_mu_);
        if (pending_publish_.empty()) {
            return 0;
        }
        ready.swap(pending_publish_);
    }
    size_t published = 0;
    for (int32_t slab_idx : ready) {
        SAArtifact& art = sa_slab_[static_cast<size_t>(slab_idx)];
        const int32_t sid = art.slot_id;
        bool recycle_only = false;
        if (sid < 0 || sid >= max_slots_) {
            std::lock_guard<std::mutex> plk(publish_mu_);
            release_slab_locked(slab_idx);
            recycle_only = true;
        } else {
            std::lock_guard<std::mutex> plk(publish_mu_);
            const uint64_t cur_gen = slots_[static_cast<size_t>(sid)].generation;
            if (art.generation != cur_gen) {
                release_slab_locked(slab_idx);
                recycle_only = true;
            }
        }
        if (recycle_only) {
            continue;
        }
        SlotState& st = slots_[static_cast<size_t>(sid)];
        st.tenant_id = art.tenant_id;
        st.sa = std::move(art.sa);
        st.sam.swap_from(art.sam_staging);
        st.miss_streak = 0;
        st.quiet_remaining = 0;
        st.last_drafted_k = 0;
        st.last_accepted_k = 0;
        st.last_was_mode_a = false;
        st.slot_total_tokens = art.prompt_len;
        if (!st.tenant_id.empty()) {
            tenant_trie_.adopt_staged_tenant(st.tenant_id, art.staged_trie);
        }
        {
            std::lock_guard<std::mutex> plk(publish_mu_);
            release_slab_locked(slab_idx);
        }
        ++published;
    }
    return published;
}

size_t SASAMSpinPool::pending_publish_count() const {
    std::lock_guard<std::mutex> plk(publish_mu_);
    return pending_publish_.size();
}

size_t SASAMSpinPool::sa_artifact_free_slots() const {
    std::lock_guard<std::mutex> plk(publish_mu_);
    return free_slab_indices_.size();
}

int32_t SASAMSpinPool::parked_worker_count() const {
    return parked_worker_count_in_subset(max_threads_);
}

int32_t SASAMSpinPool::parked_worker_count_in_subset(int32_t eff_threads) const {
    const int32_t lim = std::min(eff_threads, max_threads_);
    int32_t n = 0;
    for (int32_t w = 1; w < lim; ++w) {
        if (worker_sync_[static_cast<size_t>(w)].parked.load(std::memory_order_acquire) != 0u) {
            ++n;
        }
    }
    return n;
}

void SASAMSpinPool::set_slot_prompt(
    int32_t slot_id,
    const std::string& tenant_id,
    const std::vector<int32_t>& prompt_tokens) {
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    if (slot_id < 0 || slot_id >= max_slots_) {
        throw std::out_of_range("SASAMSpinPool::set_slot_prompt: slot_id out of range");
    }
    auto& st = slots_[static_cast<size_t>(slot_id)];
    {
        std::lock_guard<std::mutex> plk(publish_mu_);
        ++st.generation;
    }
    st.tenant_id = tenant_id;
    st.sa.build(prompt_tokens);
    st.sam.reset_fast();
    const int32_t start = std::max(0, static_cast<int32_t>(prompt_tokens.size()) - 4096);
    for (int32_t i = start; i < static_cast<int32_t>(prompt_tokens.size()); ++i) {
        st.sam.extend(prompt_tokens[static_cast<size_t>(i)]);
    }
    st.miss_streak = 0;
    st.quiet_remaining = 0;
    st.last_drafted_k = 0;
    st.last_accepted_k = 0;
    st.last_was_mode_a = false;
    st.slot_total_tokens = static_cast<uint64_t>(prompt_tokens.size());
    if (!tenant_id.empty()) {
        tenant_trie_.insert_sequence(tenant_id, prompt_tokens);
        chunked_mgr_.ingest_tokens(tenant_id, prompt_tokens, /*async_build=*/true);
    }
}

void SASAMSpinPool::clear_slot(int32_t slot_id) {
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    if (slot_id < 0 || slot_id >= max_slots_) {
        return;
    }
    auto& st = slots_[static_cast<size_t>(slot_id)];
    {
        std::lock_guard<std::mutex> plk(publish_mu_);
        ++st.generation;
    }
    st.tenant_id.clear();
    st.sa.clear();
    st.sam.reset_fast();
    st.miss_streak = 0;
    st.quiet_remaining = 0;
    st.last_drafted_k = 0;
    st.last_accepted_k = 0;
    st.last_was_mode_a = false;
    st.slot_total_tokens = 0;
}

void SASAMSpinPool::evict_tenant(const std::string& tenant_id) {
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    tenant_trie_.evict_tenant(tenant_id);
    chunked_mgr_.evict_tenant(tenant_id);
}

void SASAMSpinPool::observe_slot_outcome(
    int32_t slot_id,
    int32_t drafted_k,
    int32_t accepted_k,
    bool was_mode_a) {
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    if (slot_id < 0 || slot_id >= max_slots_) {
        return;
    }
    auto& st = slots_[static_cast<size_t>(slot_id)];
    st.last_drafted_k = drafted_k;
    st.last_accepted_k = accepted_k;
    st.last_was_mode_a = was_mode_a;
    if (was_mode_a) {
        if (accepted_k == 0 && drafted_k > 0) {
            st.miss_streak++;
            if (st.miss_streak >= kModeAQuietMissLimit) {
                st.quiet_remaining = kModeAQuietCycles;
                st.miss_streak = 0;
            }
        } else if (accepted_k > 0) {
            st.miss_streak = 0;
        }
    }
}

size_t SASAMSpinPool::sam_slot_footprint_bytes() const {
    return slots_.empty() ? 0 : slots_[0].sam.footprint_bytes();
}

void SASAMSpinPool::run_cur_job_items() {
    if (cur_job_.is_external) {
        const int32_t n = cur_job_.batch_size;
        void (*fn)(int32_t, void*) = cur_job_.ext_fn;
        void* ctx = cur_job_.ext_ctx;
        while (true) {
            const int32_t i = next_item_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) {
                break;
            }
            fn(i, ctx);
        }
        return;
    }
    run_active_slots();
}

void SASAMSpinPool::run_active_slots() {
    const BatchJob& job = cur_job_;
    while (true) {
        const int32_t i = next_item_.fetch_add(1, std::memory_order_relaxed);
        if (i >= job.batch_size) {
            break;
        }
        const int32_t sid = (*job.slot_ids)[i];
        auto& out = (*job.results)[i];
        out.slot_id = sid;
        out.update_dspark_ring = true; // ALWAYS true in v3!
        const int32_t br = (job.base_r && static_cast<size_t>(i) < job.base_r->size())
            ? std::max(1, (*job.base_r)[i])
            : 6;
        out.proposed_r = br;
        out.proposed_k = std::max(0, br - 1);

        if (sid < 0 || sid >= max_slots_) {
            continue;
        }
        if (std::chrono::steady_clock::now() > job.deadline) {
            out.timed_out = true;
            out.mode_a_triggered = false;
            out.proposed_k = std::max(0, br - 1);
            out.proposed_r = br;
            continue;
        }

        auto& st = slots_[static_cast<size_t>(sid)];
        if (job.new_tokens && static_cast<size_t>(i) < job.new_tokens->size()) {
            const auto& nt_i = (*job.new_tokens)[i];
            for (int32_t tok : nt_i) {
                st.sam.extend(tok);
            }
            st.slot_total_tokens += static_cast<uint64_t>(nt_i.size());
            if (!st.tenant_id.empty() && !nt_i.empty()) {
                chunked_mgr_.ingest_tokens(st.tenant_id, nt_i, /*async_build=*/true);
            }
        }

        if (st.quiet_remaining > 0) {
            st.quiet_remaining--;
            out.mode_a_triggered = false;
            continue;
        }

        const int32_t wide_max_k = (job.batch_size <= 4) ? kModeAWideMaxK64 : kModeAWideMaxK;
        const auto& tail = (*job.tails)[i];
        const int32_t tlen = static_cast<int32_t>(tail.size());
        auto sa_res = st.sa.query(tail.data(), tlen, 32, wide_max_k);
        auto sam_res = st.sam.query_earlier(tail.data(), tlen, wide_max_k);
        TenantPrefixTrie::TrieMatch trie_res;
        SAMQueryResult chunked_res;
        const int32_t sa_valid_mlen = sa_res.draft_tokens.empty() ? 0 : sa_res.mlen;
        const int32_t sam_valid_mlen = sam_res.draft_tokens.empty() ? 0 : sam_res.mlen;
        if (!st.tenant_id.empty()) {
            trie_res = tenant_trie_.query_suffix(st.tenant_id, tail.data(), tlen, wide_max_k);
            const int32_t local_mlen = std::max(sa_valid_mlen, sam_valid_mlen);
            if (local_mlen < 32 &&
                chunked_mgr_.has_extra_history_for_slot(st.tenant_id, st.slot_total_tokens)) {
                chunked_res = chunked_mgr_.query(st.tenant_id, tail.data(), tlen, wide_max_k);
            }
        }

        int32_t best_mlen = sa_valid_mlen;
        int32_t best_range = sa_res.draft_tokens.empty() ? 0 : (sa_res.r - sa_res.l);
        double best_p_emp = sa_res.draft_tokens.empty() ? 0.0 : sa_res.p_emp;
        const std::vector<int32_t>* best_draft = &sa_res.draft_tokens;

        if (sam_res.mlen > best_mlen && !sam_res.draft_tokens.empty()) {
            best_mlen = sam_res.mlen;
            best_range = 1;
            best_p_emp = 1.0;
            best_draft = &sam_res.draft_tokens;
        }
        if (chunked_res.mlen > best_mlen && !chunked_res.draft_tokens.empty()) {
            best_mlen = chunked_res.mlen;
            best_range = 1;
            best_p_emp = 1.0;
            best_draft = &chunked_res.draft_tokens;
        }
        if (trie_res.mlen > best_mlen && !trie_res.draft_tokens.empty()) {
            best_mlen = trie_res.mlen;
            best_range = 1;
            best_p_emp = 1.0;
            best_draft = &trie_res.draft_tokens;
        }

        out.mlen = best_mlen;
        out.sa_range = best_range;
        out.p_emp = best_p_emp;

        // v3 Mode A Gate (RT1-D2-08 UPHELD):
        // Enter ONLY at mlen >= 10 OR (r - l >= 2 && p_emp >= 0.85) — NEVER mlen >= 6!
        const bool enter_mode_a = !best_draft->empty()
            && (best_mlen >= kModeAMinMatchLen
                || (best_range >= 2 && best_p_emp >= kModeAPempMin));

        if (enter_mode_a) {
            out.mode_a_triggered = true;
            const bool streak_ok = st.last_was_mode_a
                && st.last_drafted_k > 0
                && st.last_accepted_k >= st.last_drafted_k;
            const bool can_widen = streak_ok || (best_mlen >= kModeAWideMatchLen);
            const int32_t target_k = can_widen
                ? std::min<int32_t>(wide_max_k, static_cast<int32_t>(best_draft->size()))
                : std::min<int32_t>(kModeAProbeK, static_cast<int32_t>(best_draft->size()));
            out.widened = can_widen && (target_k > kModeAProbeK);
            out.proposed_k = target_k;
            out.proposed_r = target_k + 1;
            out.draft_tokens.assign(best_draft->begin(), best_draft->begin() + target_k);
        }
    }
}

void SASAMSpinPool::worker_loop(int32_t worker_idx) {
#if defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    constexpr uint32_t kFastSpinIters = 4096u;
    constexpr auto kSpinWindow = std::chrono::microseconds(500);
    auto& ws = worker_sync_[static_cast<size_t>(worker_idx)];
    uint64_t seen_ep = 0;
    uint64_t seen_pw = 0;
    while (true) {
        uint64_t cur_ep = ws.target_epoch.load(std::memory_order_acquire);
        uint64_t cur_pw = ws.pre_wake_gen.load(std::memory_order_acquire);
        if (cur_ep == seen_ep) {
            uint32_t iters = 0;
            std::chrono::steady_clock::time_point spin_start{};
            while ((cur_ep = ws.target_epoch.load(std::memory_order_acquire)) == seen_ep) {
                if (stop_.load(std::memory_order_acquire)) {
                    return;
                }
                cur_pw = ws.pre_wake_gen.load(std::memory_order_acquire);
                if (cur_pw != seen_pw) {
                    seen_pw = cur_pw;
                    iters = 0;
                }
                ++iters;
                if (iters == kFastSpinIters) {
                    spin_start = std::chrono::steady_clock::now();
                } else if (iters > kFastSpinIters && (iters & 255u) == 0u) {
                    if (std::chrono::steady_clock::now() - spin_start >= kSpinWindow) {
                        std::unique_lock<std::mutex> lk(ws.mu);
                        ws.parked.store(1u, std::memory_order_seq_cst);
                        ws.cv.wait(lk, [&]() {
                            return ws.target_epoch.load(std::memory_order_seq_cst) != seen_ep
                                || ws.pre_wake_gen.load(std::memory_order_seq_cst) != seen_pw
                                || stop_.load(std::memory_order_seq_cst);
                        });
                        ws.parked.store(0u, std::memory_order_relaxed);
                        if (stop_.load(std::memory_order_acquire)) {
                            return;
                        }
                        cur_pw = ws.pre_wake_gen.load(std::memory_order_acquire);
                        if (cur_pw != seen_pw) {
                            seen_pw = cur_pw;
                            iters = 0;
                        }
                        cur_ep = ws.target_epoch.load(std::memory_order_acquire);
                        if (cur_ep != seen_ep) {
                            break;
                        }
                        spin_start = std::chrono::steady_clock::now();
                    }
                }
#if defined(__aarch64__)
                asm volatile("yield");
#else
                std::this_thread::yield();
#endif
            }
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        seen_ep = cur_ep;
        run_cur_job_items();
        ws.done_epoch.store(cur_ep, std::memory_order_release);
    }
}

void SASAMSpinPool::dispatch_external(
    int32_t num_items,
    int32_t active_workers,
    void (*fn)(int32_t item, void* ctx),
    void* ctx) noexcept {
    if (num_items <= 0 || fn == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    const int32_t eff_threads = std::clamp(std::min(active_workers, num_items), 1, max_threads_);
    cur_job_.active_workers = eff_threads;
    cur_job_.batch_size = num_items;
    cur_job_.is_external = true;
    cur_job_.ext_fn = fn;
    cur_job_.ext_ctx = ctx;
    cur_job_.slot_ids = nullptr;
    cur_job_.new_tokens = nullptr;
    cur_job_.tails = nullptr;
    cur_job_.base_r = nullptr;
    cur_job_.results = nullptr;
    next_item_.store(0, std::memory_order_relaxed);

    if (eff_threads > 1 && max_threads_ > 1) {
        const uint64_t my_epoch = epoch_.fetch_add(1, std::memory_order_seq_cst) + 1u;
        for (int32_t w = 1; w < eff_threads; ++w) {
            wake_worker(w, my_epoch, /*is_pre_wake=*/false);
        }
        run_cur_job_items();
        for (int32_t w = 1; w < eff_threads; ++w) {
            auto& ws = worker_sync_[static_cast<size_t>(w)];
            while (ws.done_epoch.load(std::memory_order_acquire) < my_epoch) {
#if defined(__aarch64__)
                asm volatile("yield");
#else
                std::this_thread::yield();
#endif
            }
        }
    } else {
        run_cur_job_items();
    }
}

std::vector<SASAMSlotResult> SASAMSpinPool::step_batch(
    const std::vector<int32_t>& slot_ids,
    const std::vector<std::vector<int32_t>>& new_tokens,
    const std::vector<std::vector<int32_t>>& tails,
    const std::vector<int32_t>& base_r,
    int32_t deadline_us,
    const std::vector<std::string>& request_uids,
    const std::vector<double>& slot_alphas,
    const std::vector<double>& trim_deficits,
    bool apply_waterfill_trim) {
    const int32_t B = static_cast<int32_t>(slot_ids.size());
    std::vector<SASAMSlotResult> results(B);
    if (B == 0) {
        return results;
    }
    if (tails.size() < slot_ids.size()) {
        throw std::invalid_argument("SASAMSpinPool::step_batch: tails.size() < slot_ids.size()");
    }
    std::lock_guard<std::mutex> dlk(dispatch_mu_);
    (void)drain_pending_publishes();

    // MEDIUM #13 guard: reject duplicate slot_ids using zero-alloc stack bitmask (<= 256 slots)
    if (max_slots_ <= 256) {
        uint64_t seen_mask[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (int32_t sid : slot_ids) {
            if (sid >= 0 && sid < max_slots_) {
                const uint32_t wi = static_cast<uint32_t>(sid) >> 6;
                const uint64_t bit = 1ULL << (static_cast<uint32_t>(sid) & 63u);
                if ((seen_mask[wi] & bit) != 0ULL) {
                    throw std::invalid_argument("SASAMSpinPool::step_batch: duplicate slot_id in batch");
                }
                seen_mask[wi] |= bit;
            }
        }
    } else {
        std::vector<uint8_t> seen_slot(static_cast<size_t>(max_slots_), 0);
        for (int32_t sid : slot_ids) {
            if (sid >= 0 && sid < max_slots_) {
                if (seen_slot[static_cast<size_t>(sid)] != 0) {
                    throw std::invalid_argument("SASAMSpinPool::step_batch: duplicate slot_id in batch");
                }
                seen_slot[static_cast<size_t>(sid)] = 1;
            }
        }
    }

    // UP7-P11 (RT2-D5-16): Adaptive inline policy!
    const double cur_ema_us = ema_slot_us_.load(std::memory_order_acquire);
    const double target_p50_us = static_cast<double>(std::max(1, deadline_us));
    const bool inline_preferred =
        (B <= 16) ||
        (static_cast<double>(B) * cur_ema_us <= target_p50_us) ||
        (B <= 32 && cur_ema_us <= kInlineSlotUsCrossover);
    const int32_t desired_threads = inline_preferred ? 1 : std::min(kMaxSuperPoolThreads, max_threads_);
    const int32_t eff_threads = std::min(desired_threads, max_threads_);
    last_eff_threads_.store(eff_threads, std::memory_order_release);

    const auto t0 = std::chrono::steady_clock::now();

    cur_job_.active_workers = eff_threads;
    cur_job_.batch_size = B;
    cur_job_.is_external = false;
    cur_job_.ext_fn = nullptr;
    cur_job_.ext_ctx = nullptr;
    cur_job_.slot_ids = &slot_ids;
    cur_job_.new_tokens = &new_tokens;
    cur_job_.tails = &tails;
    cur_job_.base_r = &base_r;
    cur_job_.results = &results;
    const int32_t eff_deadline_us = (eff_threads > 1)
        ? std::max(deadline_us, 250)
        : std::max(1, deadline_us);
    cur_job_.deadline = t0 + std::chrono::microseconds(eff_deadline_us);
    next_item_.store(0, std::memory_order_relaxed);

    if (eff_threads > 1 && max_threads_ > 1) {
        parallel_batches_.fetch_add(1, std::memory_order_relaxed);
        const uint64_t my_epoch = epoch_.fetch_add(1, std::memory_order_seq_cst) + 1u;
        for (int32_t w = 1; w < eff_threads; ++w) {
            wake_worker(w, my_epoch, /*is_pre_wake=*/false);
        }
        run_active_slots();
        for (int32_t w = 1; w < eff_threads; ++w) {
            auto& ws = worker_sync_[static_cast<size_t>(w)];
            while (ws.done_epoch.load(std::memory_order_acquire) < my_epoch) {
#if defined(__aarch64__)
                asm volatile("yield");
#else
                std::this_thread::yield();
#endif
            }
        }
    } else {
        inline_batches_.fetch_add(1, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        run_active_slots();
    }

    const double elapsed_us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
    const double per_slot_us = elapsed_us / static_cast<double>(B);
    ema_slot_us_.store(0.8 * cur_ema_us + 0.2 * per_slot_us, std::memory_order_release);

    // UP7-P10 Wave 1: Canonical p_emp-aware waterfill trim keyed by
    // (p_marg asc, -trim_deficit_uid, blake2b_u64(uid)).
    if (apply_waterfill_trim && B >= 16) {
        int32_t total_r = std::accumulate(
            results.begin(), results.end(), int32_t{0},
            [](int32_t acc, const auto& r) { return acc + r.proposed_r; });
        if (total_r > kWaterfillCapB16) {
            std::vector<CanonicalWaterfillItem> items(static_cast<size_t>(B));
            for (int32_t i = 0; i < B; ++i) {
                const auto& r = results[static_cast<size_t>(i)];
                const int32_t sid = slot_ids[static_cast<size_t>(i)];
                std::string uid;
                if (static_cast<size_t>(i) < request_uids.size() && !request_uids[static_cast<size_t>(i)].empty()) {
                    uid = request_uids[static_cast<size_t>(i)];
                } else if (sid >= 0 && sid < max_slots_ && !slots_[static_cast<size_t>(sid)].tenant_id.empty()) {
                    uid = slots_[static_cast<size_t>(sid)].tenant_id + ":" + std::to_string(sid);
                } else {
                    uid = "slot:" + std::to_string(sid);
                }
                const double alpha_i = (static_cast<size_t>(i) < slot_alphas.size() && std::isfinite(slot_alphas[static_cast<size_t>(i)]))
                    ? std::clamp(slot_alphas[static_cast<size_t>(i)], 0.0, 1.0)
                    : 0.78;
                const double def_i = (static_cast<size_t>(i) < trim_deficits.size() && std::isfinite(trim_deficits[static_cast<size_t>(i)]))
                    ? trim_deficits[static_cast<size_t>(i)]
                    : 0.0;
                const double p_emp_i = std::isfinite(r.p_emp) ? std::clamp(r.p_emp, 0.0, 1.0) : 0.0;
                items[static_cast<size_t>(i)] = CanonicalWaterfillItem{
                    blake2b_u64(uid),
                    alpha_i,
                    p_emp_i,
                    def_i,
                    r.proposed_r,
                    r.mode_a_triggered,
                    r.widened,
                };
            }
            canonical_waterfill_trim(items, kWaterfillCapB16);
            for (int32_t i = 0; i < B; ++i) {
                auto& r = results[static_cast<size_t>(i)];
                const auto& it = items[static_cast<size_t>(i)];
                r.proposed_r = it.r_alloc;
                r.proposed_k = std::max(0, it.r_alloc - 1);
                if (static_cast<int32_t>(r.draft_tokens.size()) > r.proposed_k) {
                    r.draft_tokens.resize(static_cast<size_t>(r.proposed_k));
                }
                if (r.proposed_r <= 1) {
                    r.mode_a_triggered = false;
                }
                r.widened = it.widened && (r.proposed_k > kModeAProbeK);
            }
        }
    }

    // Guarantee update_dspark_ring == true on EVERY slot
    for (auto& r : results) {
        r.update_dspark_ring = true;
    }
    return results;
}

// ============================================================================
// 2B. RFC 7693 BLAKE2b-64 + Canonical p_emp-Aware Waterfill Trim (UP7-P10 Wave 1)
// ============================================================================

namespace {

inline uint64_t rotr64(uint64_t x, unsigned n) noexcept {
    return (x >> n) | (x << (64u - n));
}

inline uint64_t load_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(p[0])
        | (static_cast<uint64_t>(p[1]) << 8)
        | (static_cast<uint64_t>(p[2]) << 16)
        | (static_cast<uint64_t>(p[3]) << 24)
        | (static_cast<uint64_t>(p[4]) << 32)
        | (static_cast<uint64_t>(p[5]) << 40)
        | (static_cast<uint64_t>(p[6]) << 48)
        | (static_cast<uint64_t>(p[7]) << 56);
}

inline void blake2b_compress(
    std::array<uint64_t, 8>& h,
    const std::array<uint8_t, 128>& block,
    uint64_t t_low,
    bool is_last) noexcept {
    static constexpr std::array<uint64_t, 8> kIV = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    static constexpr uint8_t kSigma[12][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
        {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
        {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
        {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
        {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
        {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
        {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
        {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
        {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    };

    std::array<uint64_t, 16> m{};
    for (size_t i = 0; i < 16; ++i) {
        m[i] = load_le64(block.data() + i * 8);
    }
    std::array<uint64_t, 16> v{};
    for (size_t i = 0; i < 8; ++i) {
        v[i] = h[i];
        v[i + 8] = kIV[i];
    }
    v[12] ^= t_low;
    if (is_last) {
        v[14] = ~v[14];
    }

    auto mix = [&](size_t a, size_t b, size_t c, size_t d, uint64_t x, uint64_t y) {
        v[a] = v[a] + v[b] + x;
        v[d] = rotr64(v[d] ^ v[a], 32);
        v[c] = v[c] + v[d];
        v[b] = rotr64(v[b] ^ v[c], 24);
        v[a] = v[a] + v[b] + y;
        v[d] = rotr64(v[d] ^ v[a], 16);
        v[c] = v[c] + v[d];
        v[b] = rotr64(v[b] ^ v[c], 63);
    };

    for (size_t r = 0; r < 12; ++r) {
        const auto& s = kSigma[r];
        mix(0, 4, 8, 12, m[s[0]], m[s[1]]);
        mix(1, 5, 9, 13, m[s[2]], m[s[3]]);
        mix(2, 6, 10, 14, m[s[4]], m[s[5]]);
        mix(3, 7, 11, 15, m[s[6]], m[s[7]]);
        mix(0, 5, 10, 15, m[s[8]], m[s[9]]);
        mix(1, 6, 11, 12, m[s[10]], m[s[11]]);
        mix(2, 7, 8, 13, m[s[12]], m[s[13]]);
        mix(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    for (size_t i = 0; i < 8; ++i) {
        h[i] ^= v[i] ^ v[i + 8];
    }
}

inline int64_t quantize_p_marg(const CanonicalWaterfillItem& item) noexcept {
    double pm = 0.0;
    if (item.is_mode_a) {
        pm = std::isfinite(item.p_emp) ? std::clamp(item.p_emp, 0.0, 1.0) : 0.0;
    } else {
        const double a = std::isfinite(item.alpha) ? std::clamp(item.alpha, 0.0, 1.0) : 0.0;
        const int32_t exp_pos = std::max(0, item.r_alloc - 1);
        pm = std::pow(a, static_cast<double>(exp_pos));
    }
    return static_cast<int64_t>(std::llround(std::clamp(pm, 0.0, 1.0) * 1e9));
}

inline int64_t quantize_neg_deficit(double trim_deficit) noexcept {
    const double d = std::isfinite(trim_deficit) ? std::clamp(trim_deficit, -1e9, 1e9) : 0.0;
    return -static_cast<int64_t>(std::llround(d * 1e6));
}

} // namespace

uint64_t blake2b_u64(std::string_view data) noexcept {
    std::array<uint64_t, 8> h = {
        0x6a09e667f3bcc908ULL ^ 0x01010008ULL, // fanout=1, depth=1, digest_len=8
        0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL,
        0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL,
        0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL,
        0x5be0cd19137e2179ULL,
    };
    std::array<uint8_t, 128> block{};
    uint64_t t = 0;
    size_t off = 0;
    const size_t n = data.size();
    while (n - off > 128) {
        std::memcpy(block.data(), data.data() + off, 128);
        off += 128;
        t += 128;
        blake2b_compress(h, block, t, false);
    }
    block.fill(0);
    const size_t rem = n - off;
    if (rem > 0) {
        std::memcpy(block.data(), data.data() + off, rem);
    }
    t += rem;
    blake2b_compress(h, block, t, true);
    return h[0];
}

int32_t canonical_waterfill_trim(
    std::vector<CanonicalWaterfillItem>& items,
    int32_t m_cap) {
    if (items.empty() || m_cap <= 0) {
        return 0;
    }
    int64_t total_r = 0;
    for (auto& it : items) {
        if (it.r_alloc < 1) {
            it.r_alloc = 1;
        }
        total_r += it.r_alloc;
    }
    if (total_r <= m_cap) {
        return 0;
    }

    struct HeapNode {
        int64_t p_marg_q;
        int64_t neg_def_q;
        uint64_t uid_hash;
        size_t idx;
    };
    struct HeapGreater {
        bool operator()(const HeapNode& a, const HeapNode& b) const noexcept {
            if (a.p_marg_q != b.p_marg_q) return a.p_marg_q > b.p_marg_q;
            if (a.neg_def_q != b.neg_def_q) return a.neg_def_q > b.neg_def_q;
            return a.uid_hash > b.uid_hash;
        }
    };

    std::vector<HeapNode> storage;
    storage.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].r_alloc > 1) {
            storage.push_back(HeapNode{
                quantize_p_marg(items[i]),
                quantize_neg_deficit(items[i].trim_deficit),
                items[i].uid_hash,
                i,
            });
        }
    }
    std::priority_queue<HeapNode, std::vector<HeapNode>, HeapGreater> pq(
        HeapGreater{}, std::move(storage));

    int32_t trimmed = 0;
    while (total_r > m_cap && !pq.empty()) {
        HeapNode top = pq.top();
        pq.pop();
        auto& it = items[top.idx];
        if (it.r_alloc <= 1) {
            continue;
        }
        it.r_alloc -= 1;
        total_r -= 1;
        trimmed += 1;
        if (it.r_alloc <= kModeAProbeK + 1) {
            it.widened = false;
        }
        if (it.r_alloc > 1) {
            top.p_marg_q = quantize_p_marg(it);
            pq.push(top);
        }
    }
    return trimmed;
}

std::pair<std::vector<int32_t>, std::vector<uint8_t>> canonical_waterfill_trim_uids(
    const std::vector<std::string>& uids,
    const std::vector<int32_t>& r_alloc,
    const std::vector<uint8_t>& is_mode_a,
    const std::vector<double>& alphas,
    const std::vector<double>& p_emps,
    const std::vector<double>& trim_deficits,
    int32_t m_cap) {
    const size_t n = r_alloc.size();
    if (uids.size() != n || is_mode_a.size() != n || alphas.size() != n ||
        p_emps.size() != n || trim_deficits.size() != n) {
        throw std::invalid_argument("canonical_waterfill_trim_uids: input vector lengths must match");
    }
    std::vector<CanonicalWaterfillItem> items(n);
    for (size_t i = 0; i < n; ++i) {
        items[i] = CanonicalWaterfillItem{
            blake2b_u64(uids[i]),
            alphas[i],
            p_emps[i],
            trim_deficits[i],
            r_alloc[i],
            is_mode_a[i] != 0u,
            r_alloc[i] > kModeAProbeK + 1,
        };
    }
    canonical_waterfill_trim(items, m_cap);
    std::vector<int32_t> out_r(n);
    std::vector<uint8_t> out_w(n);
    for (size_t i = 0; i < n; ++i) {
        out_r[i] = items[i].r_alloc;
        out_w[i] = items[i].widened ? 1u : 0u;
    }
    return {std::move(out_r), std::move(out_w)};
}

// ============================================================================
// 2C. FC[9] batch_mask384[40][32] Popcount + Wide-Ridge MoEExpertSlopeRLS
// ============================================================================

uint32_t batch_mask384_popcount(const uint8_t* data, size_t n_bytes) {
    if (!data || n_bytes < kBatchMask384Bytes) {
        throw std::invalid_argument("batch_mask384_popcount: buffer must be >= 5,120 B (40 x 32 uint32)");
    }
    uint32_t total = 0u;
    for (size_t l = 0; l < kBatchMask384Layers; ++l) {
        const size_t row_off = l * kBatchMask384StrideU32 * sizeof(uint32_t);
        for (size_t w = 0; w < kBatchMask384ActiveU32; ++w) {
            uint32_t word = 0u;
            std::memcpy(&word, data + row_off + w * sizeof(uint32_t), sizeof(word));
            total += static_cast<uint32_t>(std::popcount(word));
        }
    }
    return total;
}

uint32_t batch_mask384_popcount_and_clear(uint8_t* data, size_t n_bytes) {
    const uint32_t total = batch_mask384_popcount(data, n_bytes);
    std::memset(data, 0, kBatchMask384Bytes);
    return total;
}

MoEExpertSlopeRLS::MoEExpertSlopeRLS(
    double prior_ce,
    double prior_beta,
    double clamp_lo,
    double clamp_hi,
    double gamma,
    double ridge_lambda)
    : prior_ce_(std::isfinite(prior_ce) ? prior_ce : kMoePriorCeMsPerExp),
      prior_beta_(std::isfinite(prior_beta) ? prior_beta : 0.32),
      clamp_lo_(clamp_lo),
      clamp_hi_(std::max(clamp_lo, clamp_hi)),
      gamma_(std::clamp(gamma, 0.97, 0.99)),
      lambda_(std::max(1e-4, ridge_lambda)) {
    reset(0);
}

void MoEExpertSlopeRLS::reset(uint64_t lut_epoch) {
    s_mm_ = lambda_;
    s_me_ = 0.0;
    s_ee_ = lambda_;
    s_my_ = lambda_ * prior_beta_;
    s_ey_ = lambda_ * prior_ce_;
    n_eff_ = lambda_;
    beta_hat_ = prior_beta_;
    ce_hat_ = std::clamp(prior_ce_, clamp_lo_, clamp_hi_);
    lut_epoch_ = lut_epoch;
    updates_ = 0;
    used_eiv_fallback_ = false;
}

void MoEExpertSlopeRLS::observe(
    double m_centered,
    double e_centered,
    double y_ms,
    double sigma_eta) {
    if (!std::isfinite(m_centered) || !std::isfinite(e_centered) || !std::isfinite(y_ms)) {
        return;
    }
    const double sig = (std::isfinite(sigma_eta) && sigma_eta > 0.0) ? sigma_eta : 0.0;
    s_mm_ = gamma_ * s_mm_ + m_centered * m_centered;
    s_me_ = gamma_ * s_me_ + m_centered * e_centered;
    s_ee_ = gamma_ * s_ee_ + e_centered * e_centered;
    s_my_ = gamma_ * s_my_ + m_centered * y_ms;
    s_ey_ = gamma_ * s_ey_ + e_centered * y_ms;
    n_eff_ = gamma_ * n_eff_ + 1.0;

    double ee_eff = s_ee_;
    if (sig > 0.0) {
        // EB-EIV-RLS fallback strictly when subsampled sigma_eta > 0 (RT2-D1-20)
        ee_eff = std::max(lambda_, s_ee_ - n_eff_ * sig * sig);
        used_eiv_fallback_ = true;
    }
    const double det = s_mm_ * ee_eff - s_me_ * s_me_;
    if (det > 1e-6) {
        const double b_cand = (ee_eff * s_my_ - s_me_ * s_ey_) / det;
        const double c_cand = (-s_me_ * s_my_ + s_mm_ * s_ey_) / det;
        if (std::isfinite(b_cand) && std::isfinite(c_cand)) {
            beta_hat_ = b_cand;
            ce_hat_ = std::clamp(c_cand, clamp_lo_, clamp_hi_);
        }
    }
    updates_ += 1;
}

// ============================================================================
// 3. NP-8: HierPlatt + 40-Cell 2D-RLS LUT + Renewal-Reward Dinkelbach + Signed DRR
// ============================================================================

TempSplitOnlinePlatt::TempSplitOnlinePlatt() {
    reset_all();
}

void TempSplitOnlinePlatt::reset(bool is_stochastic) {
    BranchState& st = state(is_stochastic);
    st = BranchState{};
}

void TempSplitOnlinePlatt::reset_all() {
    st_t0_ = BranchState{};
    st_tpos_ = BranchState{};
}

double TempSplitOnlinePlatt::calibrate(double raw_conf, bool is_stochastic, int32_t depth) const {
    const double c = std::clamp(std::isfinite(raw_conf) ? raw_conf : 0.70, 1e-4, 1.0 - 1e-4);
    const double logit = std::log(c / (1.0 - c));
    const BranchState& st = state(is_stochastic);
    const int32_t d = std::clamp(depth, 0, kHierPlattMaxDepth - 1);
    const double w_d = st.n_eff[d] / (st.n_eff[d] + kHierPlattTauPrior);
    const double a_eff = std::clamp(st.a_g + w_d * st.da[d], kHierPlattAMin, kHierPlattAMax);
    const double b_eff = std::clamp(st.b_g + w_d * st.db[d], kHierPlattBMin, kHierPlattBMax);
    const double z = std::clamp(a_eff * logit + b_eff, -12.0, 12.0);
    return std::clamp(1.0 / (1.0 + std::exp(-z)), 0.01, 0.99);
}

void TempSplitOnlinePlatt::update(
    double raw_conf,
    bool accepted,
    bool is_stochastic,
    double lr,
    int32_t depth) {
    if (!std::isfinite(raw_conf) || !std::isfinite(lr) || lr <= 0.0) {
        return;
    }
    const double c = std::clamp(raw_conf, 1e-4, 1.0 - 1e-4);
    const double logit = std::log(c / (1.0 - c));
    const int32_t d = std::clamp(depth, 0, kHierPlattMaxDepth - 1);
    BranchState& st = state(is_stochastic);

    const double p = calibrate(raw_conf, is_stochastic, d);
    const double y = accepted ? 1.0 : 0.0;
    const double err = y - p;

    // 1. Update 16-obs rolling signed residual ring buffer to detect systematic miscalibration bias
    //    |mean(y - p)| > 0.20 (NOT mean(|y - p|), since calibrated Bern(p) already has E[|y-p|]=2p(1-p)<=0.50!)
    st.err_ring[st.err_ring_pos] = err;
    st.err_ring_pos = (st.err_ring_pos + 1) & 15;
    if (st.err_ring_count < 16) {
        st.err_ring_count++;
    }
    double sum_err = 0.0;
    for (int32_t i = 0; i < st.err_ring_count; ++i) {
        sum_err += st.err_ring[i];
    }
    st.rolling_abs_err = std::abs(sum_err / static_cast<double>(std::max(1, st.err_ring_count)));
    st.regime_shift_boost = (st.err_ring_count >= 16 && st.rolling_abs_err > 0.20);
    const double eff_lr = st.regime_shift_boost ? std::max(lr, 0.15) : lr;

    // 2. Lightweight 10-bin OPS / calibeating monitor (Gupta & Ramdas 2023)
    const int32_t bin = std::clamp(static_cast<int32_t>(p * 10.0), 0, 9);
    constexpr double kOpsDecay = 0.985;
    for (int32_t bi = 0; bi < 10; ++bi) {
        st.ops_bin_pred[bi] *= kOpsDecay;
        st.ops_bin_obs[bi] *= kOpsDecay;
        st.ops_bin_w[bi] *= kOpsDecay;
    }
    st.ops_bin_pred[bin] += p;
    st.ops_bin_obs[bin] += y;
    st.ops_bin_w[bin] += 1.0;
    double tot_w = 0.0;
    double weighted_ece = 0.0;
    for (int32_t bi = 0; bi < 10; ++bi) {
        if (st.ops_bin_w[bi] > 1e-9) {
            tot_w += st.ops_bin_w[bi];
            weighted_ece += std::abs(st.ops_bin_pred[bi] - st.ops_bin_obs[bi]);
        }
    }
    st.ops_ece_ewma = (tot_w > 1e-9) ? (weighted_ece / tot_w) : 0.0;
    st.total_obs++;
    // Hysteretic ECE fallback guard: engage static_K* fallback if OPS ECE > 0.18 (after warmup >= 32),
    // release cleanly once OPS ECE drops below 0.12.
    if (st.total_obs >= 32) {
        if (!st.ece_fallback_active && st.ops_ece_ewma > 0.18) {
            st.ece_fallback_active = true;
        } else if (st.ece_fallback_active && st.ops_ece_ewma < 0.12) {
            st.ece_fallback_active = false;
        }
    }

    // 3. Decay effective depth counts (n_eff decay = 0.995) and update global + depth residuals
    for (int32_t k = 0; k < kHierPlattMaxDepth; ++k) {
        st.n_eff[k] *= kHierPlattNeffDecay;
    }
    st.n_eff[d] += 1.0;

    // Global empirical-Bayes prior update: a_g in [0.25, 3.0], b_g in [-3.0, 3.0]
    st.a_g = std::clamp(st.a_g + eff_lr * err * logit - 1e-3 * (st.a_g - 1.0), kHierPlattAMin, kHierPlattAMax);
    st.b_g = std::clamp(st.b_g + eff_lr * err - 1e-3 * st.b_g, kHierPlattBMin, kHierPlattBMax);

    // Depth-specific residual update: |da[d]|, |db[d]| <= 1.0, weighted by w_d = n_eff/(n_eff+16)
    const double w_d = st.n_eff[d] / (st.n_eff[d] + kHierPlattTauPrior);
    const double lr_d = eff_lr * (0.5 + 0.5 * w_d);
    st.da[d] = std::clamp(st.da[d] + lr_d * err * logit - 2e-3 * st.da[d], -kHierPlattDeltaMax, kHierPlattDeltaMax);
    st.db[d] = std::clamp(st.db[d] + lr_d * err - 2e-3 * st.db[d], -kHierPlattDeltaMax, kHierPlattDeltaMax);
}

std::pair<double, double> TempSplitOnlinePlatt::params(bool is_stochastic) const {
    const BranchState& st = state(is_stochastic);
    return std::make_pair(st.a_g, st.b_g);
}

std::pair<double, double> TempSplitOnlinePlatt::depth_params(bool is_stochastic, int32_t depth) const {
    const BranchState& st = state(is_stochastic);
    const int32_t d = std::clamp(depth, 0, kHierPlattMaxDepth - 1);
    const double w_d = st.n_eff[d] / (st.n_eff[d] + kHierPlattTauPrior);
    const double a_eff = std::clamp(st.a_g + w_d * st.da[d], kHierPlattAMin, kHierPlattAMax);
    const double b_eff = std::clamp(st.b_g + w_d * st.db[d], kHierPlattBMin, kHierPlattBMax);
    return std::make_pair(a_eff, b_eff);
}

void TempSplitOnlinePlatt::set_params(bool is_stochastic, double a, double b) {
    BranchState& st = state(is_stochastic);
    if (std::isfinite(a)) {
        st.a_g = std::clamp(a, kHierPlattAMin, kHierPlattAMax);
    }
    if (std::isfinite(b)) {
        st.b_g = std::clamp(b, kHierPlattBMin, kHierPlattBMax);
    }
}

bool TempSplitOnlinePlatt::is_ece_fallback_active(bool is_stochastic) const {
    return state(is_stochastic).ece_fallback_active;
}

bool TempSplitOnlinePlatt::is_regime_shift_boost_active(bool is_stochastic) const {
    return state(is_stochastic).regime_shift_boost;
}

double TempSplitOnlinePlatt::ops_ece(bool is_stochastic) const {
    return state(is_stochastic).ops_ece_ewma;
}

double TempSplitOnlinePlatt::rolling_abs_err(bool is_stochastic) const {
    return state(is_stochastic).rolling_abs_err;
}

HierPlattStats TempSplitOnlinePlatt::stats(bool is_stochastic) const {
    const BranchState& st = state(is_stochastic);
    HierPlattStats out;
    out.a_global = st.a_g;
    out.b_global = st.b_g;
    out.da.assign(st.da, st.da + kHierPlattMaxDepth);
    out.db.assign(st.db, st.db + kHierPlattMaxDepth);
    out.n_eff.assign(st.n_eff, st.n_eff + kHierPlattMaxDepth);
    out.rolling_abs_err = st.rolling_abs_err;
    out.ops_ece_ewma = st.ops_ece_ewma;
    out.obs_count = st.total_obs;
    out.regime_shift_boost = st.regime_shift_boost;
    out.ece_fallback_active = st.ece_fallback_active;
    return out;
}

void TempSplitOnlinePlatt::fit_binned(
    const std::vector<double>& mean_raw,
    const std::vector<double>& emp_acc,
    const std::vector<double>& weights,
    bool is_stochastic) {
    const size_t n = mean_raw.size();
    if (n == 0 || emp_acc.size() != n || weights.size() != n) {
        return;
    }
    const double wsum = neumaier_sum_fp64(weights.data(), n);
    if (!(wsum > 0.0)) {
        return;
    }
    std::vector<double> logits(n);
    std::vector<double> wn(n);
    for (size_t i = 0; i < n; ++i) {
        const double c = std::clamp(mean_raw[i], 1e-4, 1.0 - 1e-4);
        logits[i] = std::log(c / (1.0 - c));
        wn[i] = weights[i] / wsum;
    }
    double best_a = 1.0;
    double best_b = 0.0;
    double best_ece = 1e9;
    for (int ai = 0; ai <= 110; ++ai) {
        const double a_cand = 0.25 + 0.025 * ai; // [0.25, 3.00]
        for (int bi = 0; bi <= 120; ++bi) {
            const double b_cand = -3.0 + 0.05 * bi; // [-3.0, 3.0]
            double ece = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double p = 1.0 / (1.0 + std::exp(-std::clamp(a_cand * logits[i] + b_cand, -12.0, 12.0)));
                ece += wn[i] * std::abs(p - emp_acc[i]);
            }
            if (ece < best_ece) {
                best_ece = ece;
                best_a = a_cand;
                best_b = b_cand;
            }
        }
    }
    set_params(is_stochastic, best_a, best_b);
}

double TempSplitOnlinePlatt::compute_ece(
    const std::vector<double>& mean_raw,
    const std::vector<double>& emp_acc,
    const std::vector<double>& weights,
    bool is_stochastic) const {
    const size_t n = mean_raw.size();
    if (n == 0 || emp_acc.size() != n || weights.size() != n) {
        return 0.0;
    }
    const double wsum = neumaier_sum_fp64(weights.data(), n);
    if (!(wsum > 0.0)) {
        return 0.0;
    }
    double ece = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = calibrate(mean_raw[i], is_stochastic, 0);
        ece += (weights[i] / wsum) * std::abs(p - emp_acc[i]);
    }
    return ece;
}

// ============================================================================
// AdaptiveSpecController: 40-Cell 2D-RLS LUT + Renewal-Reward Dinkelbach MCKP
// ============================================================================

namespace {

static constexpr std::array<int32_t, kRlsNumBatchBins> kRlsBatchCenters = {1, 2, 4, 8, 12, 16, 24, 32};
static constexpr std::array<int32_t, kRlsNumKnots> kRlsMKnotMultipliers = {1, 2, 3, 4, 5, 6, 8, 12};

static int32_t rls_knot_index(int32_t batch_size, int32_t m_total) {
    const int32_t b = std::max(1, batch_size);
    const double mult = static_cast<double>(std::max(m_total, b)) / static_cast<double>(b);
    int32_t best_k = 0;
    double best_dist = 1e9;
    for (int32_t k = 0; k < kRlsNumKnots; ++k) {
        const double d = std::abs(mult - static_cast<double>(kRlsMKnotMultipliers[k]));
        if (d < best_dist) {
            best_dist = d;
            best_k = k;
        }
    }
    return best_k;
}

static double rls_knot_residual_blend(const Rls2DCell& cell, int32_t batch_size, int32_t m_total) {
    const int32_t b = std::max(1, batch_size);
    const double mult = static_cast<double>(std::max(m_total, b)) / static_cast<double>(b);
    // Find bracketing knots and interpolate residual only when n_eff >= 8 (smooth ramp 0..1 over [8..16])
    int32_t lo = 0;
    int32_t hi = kRlsNumKnots - 1;
    for (int32_t k = 0; k + 1 < kRlsNumKnots; ++k) {
        if (mult >= static_cast<double>(kRlsMKnotMultipliers[k]) &&
            mult <= static_cast<double>(kRlsMKnotMultipliers[k + 1])) {
            lo = k;
            hi = k + 1;
            break;
        }
    }
    if (mult <= static_cast<double>(kRlsMKnotMultipliers.front())) {
        lo = hi = 0;
    } else if (mult >= static_cast<double>(kRlsMKnotMultipliers.back())) {
        lo = hi = kRlsNumKnots - 1;
    }

    auto eff_r = [&](int32_t idx) -> double {
        const double n = static_cast<double>(cell.n_knot[idx]);
        if (n < 8.0) {
            return 1.0;
        }
        const double w = std::min(1.0, (n - 8.0) / 8.0);
        return 1.0 + w * (cell.r_knot[idx] - 1.0);
    };

    if (lo == hi) {
        return eff_r(lo);
    }
    const double t = (mult - static_cast<double>(kRlsMKnotMultipliers[lo]))
        / static_cast<double>(kRlsMKnotMultipliers[hi] - kRlsMKnotMultipliers[lo]);
    return eff_r(lo) * (1.0 - t) + eff_r(hi) * t;
}

} // namespace

void AdaptiveSpecController::init_rls_cells() {
    for (int32_t c = 0; c < kRlsNumCells; ++c) {
        Rls2DCell& cell = rls_cells_[c];
        cell.alpha_r1 = 1.0;
        cell.alpha = 1.0;
        cell.beta = 1.0;
        cell.p00 = 0.25;
        cell.p01 = 0.0;
        cell.p10 = 0.0;
        cell.p11 = 0.25;
        for (int32_t k = 0; k < kRlsNumKnots; ++k) {
            cell.r_knot[k] = 1.0;
            cell.n_knot[k] = 0.0f;
        }
        cell.rel_err_ewma = 0.0f;
        cell.obs_count = 0u;
        cell.pad0 = 0u;
        cell.pad1 = 0u;
        cell.pad2 = 0ull;
    }
}

AdaptiveSpecController::AdaptiveSpecController(
    int32_t r_max,
    int32_t k0_hysteresis_cycles,
    int32_t k0_probe_interval)
    : r_max_(std::clamp(r_max, 2, 12)),
      k0_hysteresis_cycles_(std::max(1, k0_hysteresis_cycles)),
      k0_probe_interval_(std::max(1, k0_probe_interval)) {
    init_rls_cells();
    reset_rls_cells_for_epoch(0);
}

size_t AdaptiveSpecController::b_bin_index(int32_t batch_size) noexcept {
    static constexpr std::array<int32_t, kRlsNumBBins> kBBins = {1, 2, 4, 8, 12, 16, 24, 32};
    size_t best = 0;
    int32_t best_dist = std::abs(batch_size - kBBins[0]);
    for (size_t i = 1; i < kRlsNumBBins; ++i) {
        const int32_t d = std::abs(batch_size - kBBins[i]);
        if (d < best_dist) {
            best_dist = d;
            best = i;
        }
    }
    return best;
}

double AdaptiveSpecController::e_lut_baseline(int32_t batch_size, int32_t m_total) noexcept {
    const double b = static_cast<double>(std::max(1, batch_size));
    const double m = static_cast<double>(std::max(1, m_total));
    const double per_layer = 384.0 * (1.0 - std::pow(1.0 - 6.0 / 384.0, m));
    (void)b;
    return per_layer;
}

double AdaptiveSpecController::delta_cliff_ms(int32_t m_total) const noexcept {
    if (!cliffs_verified_ || verified_hero_cliffs_.empty()) {
        return 0.0;
    }
    double jump = 0.0;
    for (const auto& [cliff_m, delta_ms] : verified_hero_cliffs_) {
        if (m_total > cliff_m) {
            jump += delta_ms;
        }
    }
    return jump;
}

void AdaptiveSpecController::set_verified_hero_cliffs(
    const std::vector<std::pair<int32_t, double>>& cliffs,
    const std::vector<double>& p_values) {
    if (cliffs.size() != p_values.size()) {
        throw std::invalid_argument("set_verified_hero_cliffs: cliffs and p_values lengths must match");
    }
    verified_hero_cliffs_.clear();
    for (size_t i = 0; i < cliffs.size(); ++i) {
        if (cliffs[i].first > 0 && std::isfinite(cliffs[i].second) &&
            std::isfinite(p_values[i]) && cliffs[i].second >= kW0Up7CliffMinDeltaMs &&
            p_values[i] < 0.01) {
            verified_hero_cliffs_.push_back(cliffs[i]);
        }
    }
    std::sort(verified_hero_cliffs_.begin(), verified_hero_cliffs_.end());
    cliffs_verified_ = !verified_hero_cliffs_.empty();
}

void AdaptiveSpecController::clear_verified_hero_cliffs() {
    verified_hero_cliffs_.clear();
    cliffs_verified_ = false;
}

void AdaptiveSpecController::reset_rls_cells_for_epoch(uint64_t epoch) {
    lut_epoch_ = epoch;
    moe_rls_.reset(epoch);
    for (auto& cell : coupled_rls_cells_) {
        cell = CoupledRls2DCell{};
        cell.alpha = 1.0;
        cell.beta = 1.0;
        cell.p00 = 2.0;
        cell.p01 = 0.0;
        cell.p11 = 2.0;
        cell.r_knot.fill(0.0);
        cell.lut_epoch = epoch;
        cell.updates = 0;
        cell.gamma = kMoeDefaultGamma;
        cell.s_mm = kMoeDefaultRidgeLambda;
        cell.s_me = 0.0;
        cell.s_ee = kMoeDefaultRidgeLambda;
        cell.s_my = kMoeDefaultRidgeLambda * 0.32;
        cell.s_ey = kMoeDefaultRidgeLambda * kMoePriorCeMsPerExp;
        cell.n_eff = kMoeDefaultRidgeLambda;
    }
}

void AdaptiveSpecController::set_lut_epoch(uint64_t lut_epoch) {
    if (lut_epoch != lut_epoch_) {
        init_rls_cells();
        reset_rls_cells_for_epoch(lut_epoch);
    }
}

double AdaptiveSpecController::interp_r_knot(
    const std::array<double, kRlsNumKnots>& knots,
    int32_t m_total) noexcept {
    static constexpr std::array<int32_t, kRlsNumKnots> kKnots = {16, 32, 48, 64, 96, 128, 160, 192};
    if (m_total <= kKnots.front()) return knots.front();
    if (m_total >= kKnots.back()) return knots.back();
    for (size_t i = 0; i + 1 < static_cast<size_t>(kRlsNumKnots); ++i) {
        if (m_total >= kKnots[i] && m_total <= kKnots[i + 1]) {
            const double t = static_cast<double>(m_total - kKnots[i]) /
                static_cast<double>(kKnots[i + 1] - kKnots[i]);
            return knots[i] + t * (knots[i + 1] - knots[i]);
        }
    }
    return knots.back();
}

void AdaptiveSpecController::update_r_knot(
    std::array<double, kRlsNumKnots>& knots,
    int32_t m_total,
    double residual_ms,
    double lr) noexcept {
    static constexpr std::array<int32_t, kRlsNumKnots> kKnots = {16, 32, 48, 64, 96, 128, 160, 192};
    if (!std::isfinite(residual_ms)) return;
    size_t best = 0;
    int32_t best_dist = std::abs(m_total - kKnots[0]);
    for (size_t i = 1; i < static_cast<size_t>(kRlsNumKnots); ++i) {
        const int32_t d = std::abs(m_total - kKnots[i]);
        if (d < best_dist) {
            best_dist = d;
            best = i;
        }
    }
    knots[best] = std::clamp(knots[best] + lr * (residual_ms - knots[best]), -30.0, 30.0);
}

double AdaptiveSpecController::predict_coupled_ms(
    int32_t batch_size,
    int32_t m_total,
    int32_t max_ctx,
    double e_t,
    double e_lut) const {
    const size_t bi = b_bin_index(batch_size);
    const size_t ci = static_cast<size_t>(ctx_bin_index(max_ctx));
    const auto& cell = coupled_rls_cells_[bi * kRlsNumCtxBinsU + ci];
    const double t_b = decode_r1_ms(batch_size);
    const double t_m = verify_ms_post_o3b(m_total);
    const double e_base = (e_lut >= 0.0) ? e_lut : e_lut_baseline(batch_size, m_total);
    const double d_cliff = delta_cliff_ms(m_total);
    return cell.alpha * t_b
        + cell.beta * (t_m - t_b)
        + d_cliff
        + moe_rls_.predict_delta_ms(e_t - e_base)
        + interp_r_knot(cell.r_knot, m_total);
}

void AdaptiveSpecController::observe_coupled(
    int32_t batch_size,
    int32_t m_total,
    int32_t max_ctx,
    double e_t,
    double elapsed_ms,
    double sigma_eta,
    uint64_t lut_epoch,
    double e_lut) {
    if (!(elapsed_ms > 0.0 && std::isfinite(elapsed_ms)) || !std::isfinite(e_t) ||
        batch_size <= 0 || m_total <= 0) {
        return;
    }
    if (lut_epoch != lut_epoch_) {
        reset_rls_cells_for_epoch(lut_epoch);
    }
    const double t_b = decode_r1_ms(batch_size);
    const double t_m = verify_ms_post_o3b(m_total);
    const double e_base = (e_lut >= 0.0) ? e_lut : e_lut_baseline(batch_size, m_total);
    const double e_diff = e_t - e_base;
    const double d_cliff = delta_cliff_ms(m_total);
    const double x0 = t_b;
    const double x1 = std::max(0.0, t_m - t_b);

    const size_t bi = b_bin_index(batch_size);
    const size_t ci = static_cast<size_t>(ctx_bin_index(max_ctx));
    auto& cell = coupled_rls_cells_[bi * kRlsNumCtxBinsU + ci];
    const double g = std::clamp(cell.gamma, 0.97, 0.99);

    const double m_cent = static_cast<double>(m_total) - 144.0;
    const double y_moe = elapsed_ms - d_cliff - (cell.alpha * x0 + cell.beta * x1);
    moe_rls_.observe(m_cent, e_diff, y_moe, sigma_eta);

    cell.s_mm = g * cell.s_mm + m_cent * m_cent;
    cell.s_me = g * cell.s_me + m_cent * e_diff;
    cell.s_ee = g * cell.s_ee + e_diff * e_diff;
    cell.s_my = g * cell.s_my + m_cent * y_moe;
    cell.s_ey = g * cell.s_ey + e_diff * y_moe;
    cell.n_eff = g * cell.n_eff + 1.0;

    const double t_res = elapsed_ms - d_cliff - moe_rls_.predict_delta_ms(e_diff);

    const double px0 = cell.p00 * x0 + cell.p01 * x1;
    const double px1 = cell.p01 * x0 + cell.p11 * x1;
    const double denom = g + x0 * px0 + x1 * px1;
    if (denom > 1e-9 && std::isfinite(denom)) {
        const double k0 = px0 / denom;
        const double k1 = px1 / denom;
        const double pred = cell.alpha * x0 + cell.beta * x1;
        const double err = t_res - pred;
        cell.alpha = std::clamp(cell.alpha + k0 * err, 0.50, 2.00);
        cell.beta = std::clamp(cell.beta + k1 * err, 0.35, 2.50);
        cell.p00 = std::clamp((cell.p00 - k0 * px0) / g, 1e-6, 100.0);
        cell.p01 = std::clamp((cell.p01 - k0 * px1) / g, -50.0, 50.0);
        cell.p11 = std::clamp((cell.p11 - k1 * px1) / g, 1e-6, 100.0);
    }
    const double post_err = t_res - (cell.alpha * x0 + cell.beta * x1);
    update_r_knot(cell.r_knot, m_total, post_err, 0.15);
    cell.updates += 1;
}

const CoupledRls2DCell& AdaptiveSpecController::rls_cell(size_t b_bin, size_t ctx_bin) const {
    if (b_bin >= kRlsNumBBins || ctx_bin >= kRlsNumCtxBinsU) {
        throw std::out_of_range("AdaptiveSpecController::rls_cell: bin index out of range");
    }
    return coupled_rls_cells_[b_bin * kRlsNumCtxBinsU + ctx_bin];
}

int32_t AdaptiveSpecController::batch_bin_index(int32_t batch_size) {
    const int32_t b = std::max(1, batch_size);
    int32_t best_idx = 0;
    int32_t best_dist = std::abs(b - kRlsBatchCenters[0]);
    for (int32_t i = 1; i < kRlsNumBatchBins; ++i) {
        const int32_t d = std::abs(b - kRlsBatchCenters[i]);
        if (d < best_dist) {
            best_dist = d;
            best_idx = i;
        }
    }
    return best_idx;
}

int32_t AdaptiveSpecController::ctx_bin_index(int32_t ctx_len) {
    if (ctx_len <= 4096) return 0;
    if (ctx_len <= 32768) return 1;
    if (ctx_len <= 131072) return 2;
    if (ctx_len <= 524288) return 3;
    return 4;
}

double AdaptiveSpecController::decode_r1_ms(int32_t batch_size) {
    // Real M5 Ultra RAM ECF4 measured fast R=1 decode latency anchors (BASELINE_LOCKED_option3b + post-O3B):
    //   B=1: 17.60, B=4: 37.29, B=8: 45.99, B=12: 52.55, B=16: 57.30, B=24: 71.00, B=32: 76.00 ms
    // Strictly satisfies decode_r1_ms(m) <= verify_ms_post_o3b(m) for ALL m >= 1 (Audit #8)!
    const double b = static_cast<double>(std::max(1, batch_size));
    static constexpr std::array<double, 8> kBs = {1.0, 2.0, 4.0, 8.0, 12.0, 16.0, 24.0, 32.0};
    static constexpr std::array<double, 8> kMs = {17.60, 26.50, 37.29, 45.99, 52.55, 57.30, 71.00, 76.00};
    if (b <= kBs.front()) {
        return kMs.front();
    }
    if (b >= kBs.back()) {
        return kMs.back() + (b - kBs.back()) * 0.5625;
    }
    for (size_t i = 0; i + 1 < kBs.size(); ++i) {
        if (b >= kBs[i] && b <= kBs[i + 1]) {
            const double t = (b - kBs[i]) / (kBs[i + 1] - kBs[i]);
            return kMs[i] + t * (kMs[i + 1] - kMs[i]);
        }
    }
    return kMs.back();
}

double AdaptiveSpecController::verify_ms_post_o3b(int32_t m_total) {
    // Calibrated M5 Ultra RAM ECF4 post-O3B verify surface (real R=6/R=1 ratio ~2.17x-2.34x,
    // replacing the broken analytic 3.47x ratio that caused B>=8 permanent K=0 deadlock!).
    // Strictly satisfies decode_r1_ms(m) <= verify_ms_post_o3b(m) for ALL m >= 1 (Audit #8)!
    const double m = static_cast<double>(std::max(1, m_total));
    static constexpr std::array<double, 17> kMsX = {
        1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 72.0, 96.0, 128.0, 144.0, 160.0, 192.0
    };
    static constexpr std::array<double, 17> kMsY = {
        17.60, 26.50, 37.29, 42.00, 46.00, 55.50, 65.00, 74.00, 78.50, 100.00, 113.00, 119.00, 134.00, 152.00, 161.00, 168.00, 178.00
    };
    if (m <= kMsX.front()) {
        return kMsY.front();
    }
    if (m >= kMsX.back()) {
        return kMsY.back() + (m - kMsX.back()) * 0.5625;
    }
    for (size_t i = 0; i + 1 < kMsX.size(); ++i) {
        if (m >= kMsX[i] && m <= kMsX[i + 1]) {
            const double t = (m - kMsX[i]) / (kMsX[i + 1] - kMsX[i]);
            return kMsY[i] + t * (kMsY[i + 1] - kMsY[i]);
        }
    }
    return kMsY.back();
}

double AdaptiveSpecController::predict_r1_ms(int32_t batch_size, int32_t ctx_len) const {
    const int32_t bb = batch_bin_index(batch_size);
    const int32_t cb = ctx_bin_index(ctx_len);
    const Rls2DCell& cell = rls_cells_[bb * kRlsNumCtxBins + cb];
    return decode_r1_ms(batch_size) * cell.alpha_r1;
}

double AdaptiveSpecController::predict_verify_ms(int32_t batch_size, int32_t m_total, int32_t ctx_len) const {
    const int32_t b = std::max(1, batch_size);
    const int32_t m = std::max(b, m_total);
    const int32_t bb = batch_bin_index(b);
    const int32_t cb = ctx_bin_index(ctx_len);
    const Rls2DCell& cell = rls_cells_[bb * kRlsNumCtxBins + cb];
    const double t_b = verify_ms_post_o3b(b);
    const double dt_m = std::max(0.0, verify_ms_post_o3b(m) - t_b);
    const double lin_hat = cell.alpha * t_b + cell.beta * dt_m;
    const double knot_mult = rls_knot_residual_blend(cell, b, m);
    return std::max(1.0, lin_hat * knot_mult);
}

void AdaptiveSpecController::set_rls_gamma(double gamma) {
    if (std::isfinite(gamma)) {
        rls_gamma_ = std::clamp(gamma, 0.97, 0.99);
    }
}

void AdaptiveSpecController::bump_lut_epoch() {
    lut_epoch_++;
    init_rls_cells();
    reset_rls_cells_for_epoch(lut_epoch_);
    r1_ema_scale_ = 1.0;
    verify_ema_scale_ = 1.0;
    for (int32_t i = 0; i < kRlsNumBatchBins; ++i) {
        reward_bins_[i] = RewardState{};
    }
    last_reward_bin_ = 0;
}

void AdaptiveSpecController::reset_ema() {
    init_rls_cells();
    reset_rls_cells_for_epoch(lut_epoch_);
    r1_ema_scale_ = 1.0;
    verify_ema_scale_ = 1.0;
    for (int32_t i = 0; i < kRlsNumBatchBins; ++i) {
        reward_bins_[i] = RewardState{};
    }
    last_reward_bin_ = 0;
}

Rls2DCellSnapshot AdaptiveSpecController::rls_cell_snapshot(int32_t batch_size, int32_t ctx_len) const {
    const int32_t bb = batch_bin_index(batch_size);
    const int32_t cb = ctx_bin_index(ctx_len);
    const Rls2DCell& cell = rls_cells_[bb * kRlsNumCtxBins + cb];
    Rls2DCellSnapshot snap;
    snap.alpha_r1 = cell.alpha_r1;
    snap.alpha = cell.alpha;
    snap.beta = cell.beta;
    snap.trace_p = cell.p00 + cell.p11;
    snap.rel_err_ewma = static_cast<double>(cell.rel_err_ewma);
    snap.obs_count = cell.obs_count;
    snap.r_knot.assign(cell.r_knot, cell.r_knot + kRlsNumKnots);
    snap.n_knot.resize(kRlsNumKnots);
    for (int32_t k = 0; k < kRlsNumKnots; ++k) {
        snap.n_knot[k] = static_cast<double>(cell.n_knot[k]);
    }
    return snap;
}

void AdaptiveSpecController::observe_verify_ms(int32_t m_total, bool is_k0, double elapsed_ms) {
    // Backwards-compatible legacy API: when is_k0=true, batch_size == m_total;
    // when is_k0=false, infer representative batch_size from m_total while keeping legacy scalar EMA mirror.
    const int32_t b_est = is_k0 ? std::max(1, m_total) : std::max(1, std::min(32, (m_total + 5) / 6));
    observe_verify_ms_2d(b_est, m_total, 0, is_k0, elapsed_ms);
}

void AdaptiveSpecController::observe_verify_ms_2d(
    int32_t batch_size,
    int32_t m_total,
    int32_t ctx_len,
    bool is_k0,
    double elapsed_ms) {
    if (!(elapsed_ms > 1.0 && std::isfinite(elapsed_ms)) || m_total <= 0 || batch_size <= 0) {
        return;
    }
    const int32_t bb = batch_bin_index(batch_size);
    const int32_t cb = ctx_bin_index(ctx_len);
    Rls2DCell& cell = rls_cells_[bb * kRlsNumCtxBins + cb];

    // Update legacy scalar EMA mirror for backwards-compatible telemetry
    const double pred_legacy = is_k0 ? decode_r1_ms(m_total) : verify_ms_post_o3b(m_total);
    if (pred_legacy > 1.0) {
        const double ratio = std::clamp(elapsed_ms / pred_legacy, 0.50, 2.00);
        constexpr double kEmaAlpha = 0.15;
        if (is_k0) {
            r1_ema_scale_ = std::clamp((1.0 - kEmaAlpha) * r1_ema_scale_ + kEmaAlpha * ratio, 0.50, 2.00);
        } else {
            verify_ema_scale_ = std::clamp((1.0 - kEmaAlpha) * verify_ema_scale_ + kEmaAlpha * ratio, 0.50, 2.00);
        }
    }

    if (is_k0) {
        // Separate R=1 scalar EWMA (never contaminates M>B verify slope!)
        const double base_r1 = decode_r1_ms(batch_size);
        if (base_r1 > 1.0) {
            const double ratio = std::clamp(elapsed_ms / base_r1, 0.50, 2.00);
            constexpr double kR1Alpha = 0.15;
            cell.alpha_r1 = std::clamp((1.0 - kR1Alpha) * cell.alpha_r1 + kR1Alpha * ratio, 0.50, 2.00);
        }
        return;
    }

    // 2-parameter EWMA-discounted Ridge/RLS update (RT1-D5-08):
    //   x_t = [T_lut(B), T_lut(M) - T_lut(B)]^T normalized by T_lut(B) for well-conditioned P_t!
    //   y_norm = y_t / T_lut(B) = alpha * 1.0 + beta * ((T_lut(M) - T_lut(B)) / T_lut(B))
    const double t_b = std::max(1.0, verify_ms_post_o3b(batch_size));
    const double dt_m = std::max(0.0, verify_ms_post_o3b(std::max(batch_size, m_total)) - t_b);
    const double x0 = 1.0;
    const double x1 = dt_m / t_b;
    const double y_norm = elapsed_ms / t_b;

    const double y_hat_full = predict_verify_ms(batch_size, m_total, ctx_len);
    const double rel_err = std::abs(elapsed_ms - y_hat_full) / std::max(1.0, elapsed_ms);
    cell.rel_err_ewma = static_cast<float>(0.875 * static_cast<double>(cell.rel_err_ewma) + 0.125 * rel_err);
    cell.obs_count++;

    // Single-cell regime-change covariance reset if rolling 16-cycle |y - y_hat|/y > 0.12:
    // keep warm-started (alpha, beta) and reset P_t = 0.25 * I + knot residuals so RLS re-converges
    // cleanly without sawtoothing persistent regimes (full-LUT lut_epoch_++ stays strictly in bump_lut_epoch()).
    if (cell.obs_count >= 16u && cell.rel_err_ewma > 0.12f) {
        cell.p00 = 0.25; cell.p01 = 0.0;
        cell.p10 = 0.0;  cell.p11 = 0.25;
        for (int32_t k = 0; k < kRlsNumKnots; ++k) {
            cell.r_knot[k] = 1.0;
            cell.n_knot[k] = 0.0f;
        }
        cell.rel_err_ewma = 0.0f;
        cell.obs_count = 1u;
    }

    const double gamma = std::clamp(rls_gamma_, 0.97, 0.99);
    const double px0 = cell.p00 * x0 + cell.p01 * x1;
    const double px1 = cell.p10 * x0 + cell.p11 * x1;
    const double denom = gamma + x0 * px0 + x1 * px1;
    if (denom > 1e-12) {
        const double k0 = px0 / denom;
        const double k1 = px1 / denom;
        const double innov = y_norm - (cell.alpha * x0 + cell.beta * x1);
        cell.alpha = std::clamp(cell.alpha + k0 * innov, 0.50, 2.00);
        cell.beta  = std::clamp(cell.beta + k1 * innov, 0.40, 2.20);

        const double np00 = (cell.p00 - k0 * px0) / gamma;
        const double np01 = (cell.p01 - k0 * px1) / gamma;
        const double np10 = (cell.p10 - k1 * px0) / gamma;
        const double np11 = (cell.p11 - k1 * px1) / gamma;
        cell.p00 = np00;
        cell.p01 = 0.5 * (np01 + np10);
        cell.p10 = cell.p01;
        cell.p11 = np11;

        // Trace reset to P0 = 0.25 * I2 if tr(P_t) > 10.0 (prevents beta blow-up on pure M=B runs)
        if (!std::isfinite(cell.p00 + cell.p11) || (cell.p00 + cell.p11) > 10.0 || cell.p00 < 0.0 || cell.p11 < 0.0) {
            cell.p00 = 0.25; cell.p01 = 0.0;
            cell.p10 = 0.0;  cell.p11 = 0.25;
        }
    }

    // Update 8-knot residual table
    const double lin_post = std::max(1.0, (cell.alpha * x0 + cell.beta * x1) * t_b);
    const double knot_ratio = std::clamp(elapsed_ms / lin_post, 0.70, 1.40);
    const int32_t ki = rls_knot_index(batch_size, m_total);
    cell.n_knot[ki] = static_cast<float>(static_cast<double>(cell.n_knot[ki]) * 0.99 + 1.0);
    constexpr double kKnotAlpha = 0.12;
    cell.r_knot[ki] = std::clamp((1.0 - kKnotAlpha) * cell.r_knot[ki] + kKnotAlpha * knot_ratio, 0.70, 1.40);
}

void AdaptiveSpecController::observe_cycle_reward(
    double realized_tokens,
    double cycle_ms,
    int32_t batch_size,
    int32_t ctx_len) {
    if (!(realized_tokens > 0.0 && cycle_ms > 0.5 && std::isfinite(realized_tokens) && std::isfinite(cycle_ms))) {
        return;
    }
    const int32_t b = std::max(1, batch_size);
    const int32_t bb = batch_bin_index(b);
    last_reward_bin_ = bb;
    RewardState& rb = reward_bins_[bb];

    const double r1_ms = predict_r1_ms(b, ctx_len) + draft_q4_ms(b, 0);
    const double r1_lam = static_cast<double>(b) / std::max(1.0, r1_ms);

    if (!rb.lambda_initialized) {
        rb.ew_tau = realized_tokens;
        rb.ew_ms = cycle_ms;
        rb.lambda_hat = std::clamp(rb.ew_tau / std::max(1.0, rb.ew_ms), r1_lam, 5.0 * r1_lam);
        rb.lambda_initialized = true;
        return;
    }

    // Two-sided Page-Hinkley / CUSUM detector on normalized renewal surplus (tau_c - lambda_hat * T_c)
    const double surplus = (realized_tokens - rb.lambda_hat * cycle_ms) / std::max(1.0, static_cast<double>(b));
    constexpr double kCusumDrift = 0.15;
    constexpr double kCusumThresh = 1.50;
    rb.cusum_pos = std::max(0.0, rb.cusum_pos + surplus - kCusumDrift);
    rb.cusum_neg = std::max(0.0, rb.cusum_neg - surplus - kCusumDrift);
    rb.cusum_shift_active = (rb.cusum_pos > kCusumThresh || rb.cusum_neg > kCusumThresh);
    const double alpha_ew = rb.cusum_shift_active ? 0.16 : 0.04;
    if (rb.cusum_shift_active) {
        rb.cusum_pos *= 0.5;
        rb.cusum_neg *= 0.5;
    }

    // Separate numerator / denominator EWMAs (NEVER EWMA(tau/T)!)
    rb.ew_tau = (1.0 - alpha_ew) * rb.ew_tau + alpha_ew * realized_tokens;
    rb.ew_ms  = (1.0 - alpha_ew) * rb.ew_ms  + alpha_ew * cycle_ms;
    rb.lambda_hat = std::clamp(rb.ew_tau / std::max(1.0, rb.ew_ms), r1_lam, 5.0 * r1_lam);
}

double AdaptiveSpecController::decode_r1_ms_2d(int32_t batch_size, int32_t ctx_len) {
    const double base_ms = decode_r1_ms(batch_size);
    const double ctx = static_cast<double>(std::max(0, ctx_len));
    // First-principles KV/indexer bandwidth slope across ctx in [128..1M] (calibrated to UP-2 v3 §5):
    // B=1 c128->1M: +0.24 ms (+0.23e-6 ms/tok); B=32 c128->1M: +6.62 ms (+6.3e-6 ms/tok).
    const double b = static_cast<double>(std::max(1, batch_size));
    const double extra_ctx = std::max(0.0, ctx - 128.0);
    const double slope_per_tok_per_b = 0.20e-6;
    return base_ms + b * extra_ctx * slope_per_tok_per_b;
}

double AdaptiveSpecController::verify_ms_2d(int32_t m_total, int32_t ctx_len) {
    const double base_ms = verify_ms_post_o3b(m_total);
    const double ctx = static_cast<double>(std::max(0, ctx_len));
    const double m = static_cast<double>(std::max(1, m_total));
    const double extra_ctx = std::max(0.0, ctx - 128.0);
    // Calibrated verify KV + P5 indexer scan slope across ctx in [128..1M]
    const double slope_per_tok_per_m = 0.20e-6;
    return base_ms + std::min(m, 64.0) * extra_ctx * slope_per_tok_per_m;
}

double AdaptiveSpecController::draft_q4_ms(
    int32_t batch_size,
    int32_t k_depth,
    bool is_stochastic,
    bool has_sampling_filters) {
    // K=0 ALWAYS pays ~0.15 ms native q4 dspark_append_context (update_dspark_ring=true)!
    if (k_depth <= 0) {
        return 0.15;
    }
    const double b = static_cast<double>(std::max(1, batch_size));
    // UP2-P11 G11 FIX (RT2-D5 w03 §3.1):
    //   Replaces stale LUT (B=1: 3.21 ms -> +82.4% bias vs live_roof_unif 1.760 ms!)
    //   and cleanly separates T=0/unfiltered vs T>0 filtered (p9_filter_logits_row)!
    //   Unfiltered T=0 live_roof_unif@1040 k=5 totals:
    //     B=1: 1.760, B=4: 4.127, B=8: 5.732, B=12: 6.759, B=16: 7.556, B=24: 8.916, B=32: 9.967 ms
    //   Filtered T>0 (top_p/top_k/min_p) k=5 totals:
    //     B=1: 6.90,  B=4: 8.08,  B=8: 9.43,  B=12: 10.20, B=16: 10.90, B=24: 12.46, B=32: 13.97 ms
    static constexpr std::array<double, 7> kBs = {1, 4, 8, 12, 16, 24, 32};
    static constexpr std::array<double, 7> kUnifBase = {1.410, 3.527, 4.932, 5.859, 6.556, 7.816, 8.717};
    static constexpr std::array<double, 7> kUnifMk   = {0.070, 0.120, 0.160, 0.180, 0.200, 0.220, 0.250};
    static constexpr std::array<double, 7> kFiltTot5 = {6.900, 8.080, 9.430, 10.200, 10.900, 12.460, 13.970};

    auto interp = [&](const std::array<double, 7>& arr) -> double {
        if (b <= kBs.front()) {
            return arr.front();
        }
        if (b >= kBs.back()) {
            return arr.back();
        }
        for (size_t i = 0; i + 1 < kBs.size(); ++i) {
            if (b >= kBs[i] && b <= kBs[i + 1]) {
                const double t = (b - kBs[i]) / (kBs[i + 1] - kBs[i]);
                return arr[i] + t * (arr[i + 1] - arr[i]);
            }
        }
        return arr.back();
    };

    const double base = interp(kUnifBase);
    const double mk = interp(kUnifMk);
    double ms = base + mk * static_cast<double>(k_depth);
    if (is_stochastic && has_sampling_filters) {
        const double unif5 = base + mk * 5.0;
        const double filt_extra5 = std::max(0.0, interp(kFiltTot5) - unif5);
        ms += filt_extra5 * (static_cast<double>(k_depth) / 5.0);
    }
    return ms;
}

bool AdaptiveSpecController::is_m_tile_snap(int32_t m, int32_t b_times_rcap) {
    if (m <= 32 || m == b_times_rcap) {
        return true;
    }
    return m == 48 || m == 64 || m == 96 || m == 128 || m == 160 || m == 192 || m == 512;
}

KKTPlanResult AdaptiveSpecController::plan_from_depth_probs_internal(
    const std::vector<std::vector<double>>& per_req_depth_probs,
    bool is_stochastic,
    bool use_m_tile_snap,
    int32_t r_max_override,
    int32_t ctx_len,
    bool allow_fixed_m_swap,
    bool use_static_k_fallback) {
    const int32_t B = static_cast<int32_t>(per_req_depth_probs.size());
    KKTPlanResult best;
    best.update_dspark_ring = true;
    if (B <= 0) {
        return best;
    }

    const int32_t r_max = (r_max_override >= 2) ? std::min(r_max_override, kRMaxModeA) : r_max_;
    const int32_t m_cap = (B >= 16) ? std::min(B * r_max, kWaterfillCapB16) : (B * r_max);

    const double r1_total_ms = predict_r1_ms(B, ctx_len) + draft_q4_ms(B, 0);
    const double r1_lam = static_cast<double>(B) / std::max(1.0, r1_total_ms);
    const RewardState& rb = reward_bins_[batch_bin_index(B)];

    // Per-batch-bin renewal-reward rate lambda_hat = clip(E_ewma[tau_c]/E_ewma[T_c], r1_lam, 5*r1_lam).
    // On cold start (before observe_cycle_reward for this batch bin), run Dinkelbach fixed-point
    // iteration below so cold-start maximizes exact E[tau]/T instead of under-penalizing T at r1_lam!
    double eff_lambda = rb.lambda_initialized
        ? std::clamp(rb.lambda_hat, r1_lam, 5.0 * r1_lam)
        : r1_lam;

    // Candidate 0: K=0 fast bypass (R_i = 1, M = B, update_dspark_ring = true!)
    KKTPlanResult k0_cand;
    k0_cand.r_per_req.assign(static_cast<size_t>(B), 1);
    k0_cand.use_fixed_m_swap.assign(static_cast<size_t>(B), false);
    k0_cand.m_total = B;
    k0_cand.r_cap = 1;
    k0_cand.max_k = 0;
    k0_cand.k0_bypass = true;
    k0_cand.update_dspark_ring = true;
    k0_cand.used_static_k_fallback = use_static_k_fallback;
    k0_cand.expected_tokens = static_cast<double>(B);
    k0_cand.expected_tps = k0_cand.expected_tokens / std::max(1.0, r1_total_ms) * 1000.0;

    // Static-K* ECE fallback guard (RT1-D5-03): when HierPlatt OPS ECE monitor flags miscalibration,
    // sweep UNIFORM R in {1..min(r_max, m_cap/B)} (NOT hardcoded max K=5, which blows up HardMath -60%!)
    // using Dinkelbach / throughput so healthy workloads stay at uniform K* and 0%-accept HardMath enters K=0!
    if (use_static_k_fallback) {
        const int32_t max_r_u = std::max(1, std::min(r_max, m_cap / B));
        KKTPlanResult best_u = k0_cand;
        best_u.lambda_hat = eff_lambda;
        best_u.dinkelbach_obj = k0_cand.expected_tokens - eff_lambda * r1_total_ms;
        best_u.used_static_k_fallback = true;
        for (int32_t r_u = 2; r_u <= max_r_u; ++r_u) {
            double tot_tau = 0.0;
            for (int32_t i = 0; i < B; ++i) {
                double p_surv = 1.0;
                tot_tau += 1.0;
                for (int32_t d = 1; d < r_u; ++d) {
                    const double p_d = (static_cast<size_t>(d - 1) < per_req_depth_probs[i].size())
                        ? std::clamp(per_req_depth_probs[i][static_cast<size_t>(d - 1)], 0.0, 0.9999)
                        : (per_req_depth_probs[i].empty() ? 0.70 : std::clamp(per_req_depth_probs[i].back(), 0.0, 0.9999));
                    p_surv *= p_d;
                    tot_tau += p_surv;
                }
            }
            const double t_ms = predict_verify_ms(B, B * r_u, ctx_len) + draft_q4_ms(B, r_u - 1);
            const double obj = tot_tau - eff_lambda * t_ms;
            const double tps = tot_tau / std::max(1.0, t_ms) * 1000.0;
            if (obj > best_u.dinkelbach_obj + 1e-12 ||
                (std::abs(obj - best_u.dinkelbach_obj) <= 1e-12 && tps > best_u.expected_tps)) {
                best_u.r_per_req.assign(static_cast<size_t>(B), r_u);
                best_u.use_fixed_m_swap.assign(static_cast<size_t>(B), false);
                best_u.m_total = B * r_u;
                best_u.r_cap = r_u;
                best_u.max_k = r_u - 1;
                best_u.k0_bypass = false;
                best_u.update_dspark_ring = true;
                best_u.used_static_k_fallback = true;
                best_u.expected_tokens = tot_tau;
                best_u.expected_tps = tps;
                best_u.lambda_hat = eff_lambda;
                best_u.dinkelbach_obj = obj;
            }
        }
        if (best_u.k0_bypass && max_r_u >= 2) {
            k0_bypass_cycles_++;
            if (k0_bypass_cycles_ >= k0_probe_interval_) {
                k0_bypass_cycles_ = 0;
                // Emit bounded uniform recovery probe (K=2) so Platt can re-calibrate cleanly!
                const int32_t pr_r = std::min(3, max_r_u);
                KKTPlanResult pr;
                pr.r_per_req.assign(static_cast<size_t>(B), pr_r);
                pr.use_fixed_m_swap.assign(static_cast<size_t>(B), false);
                pr.m_total = B * pr_r;
                pr.r_cap = pr_r;
                pr.max_k = pr_r - 1;
                pr.k0_bypass = false;
                pr.update_dspark_ring = true;
                pr.used_static_k_fallback = true;
                const double t_pr = predict_verify_ms(B, B * pr_r, ctx_len) + draft_q4_ms(B, pr_r - 1);
                pr.expected_tokens = static_cast<double>(B);
                pr.expected_tps = pr.expected_tokens / std::max(1.0, t_pr) * 1000.0;
                pr.lambda_hat = eff_lambda;
                pr.dinkelbach_obj = pr.expected_tokens - eff_lambda * t_pr;
                return pr;
            }
        } else {
            k0_bypass_cycles_ = 0;
        }
        return best_u;
    }

    // Build exact cumulative survival gains g[i][d] = prod_{j=0..d-1} p_step[i][j] for d=1..r_max-1
    // Also evaluate fixed_M_N6_swap INSIDE the single joint MCKP objective (RT1-D5-04: zero double-counting!):
    // when allow_fixed_m_swap=true and R_i == 6 (so swapping the weakest leaf depth-5 node for a depth-1 sibling
    // preserves M = sum(R_i) unchanged!), swap iff conservative residual sibling gain exceeds leaf gain.
    struct Item {
        double gain;
        int32_t req_idx;
    };
    std::vector<Item> items;
    items.reserve(static_cast<size_t>(B) * static_cast<size_t>(r_max));

    // Precompute per-request survival probabilities
    std::vector<std::vector<double>> surv(static_cast<size_t>(B));
    std::vector<double> p0_req(static_cast<size_t>(B), 0.70);
    for (int32_t i = 0; i < B; ++i) {
        const auto& row = per_req_depth_probs[i];
        surv[i].resize(static_cast<size_t>(r_max), 0.0);
        surv[i][0] = 1.0;
        double acc_p = 1.0;
        for (int32_t d = 1; d < r_max; ++d) {
            double p_d = 0.70;
            if (!row.empty()) {
                const size_t idx = std::min(static_cast<size_t>(d - 1), row.size() - 1);
                p_d = std::isfinite(row[idx]) ? std::clamp(row[idx], 0.0, 0.9999) : 0.70;
            }
            if (d == 1) p0_req[i] = p_d;
            acc_p *= p_d;
            surv[i][d] = acc_p;
        }
    }

    auto evaluate_sweep = [&](double lam, KKTPlanResult& out_best_spec) {
        out_best_spec = KKTPlanResult{};
        out_best_spec.update_dspark_ring = true;
        out_best_spec.expected_tps = -1.0;
        out_best_spec.dinkelbach_obj = -1e18;
        out_best_spec.lambda_hat = lam;

        for (int32_t r_cap = 2; r_cap <= r_max; ++r_cap) {
            items.clear();
            for (int32_t i = 0; i < B; ++i) {
                for (int32_t d = 1; d < r_cap; ++d) {
                    items.push_back({surv[i][d], i});
                }
            }
            std::stable_sort(
                items.begin(),
                items.end(),
                [](const Item& x, const Item& y) { return x.gain > y.gain; });

            std::vector<int32_t> r_cur(static_cast<size_t>(B), 1);
            double tot_tau = static_cast<double>(B);
            const int32_t max_m_this = std::min(B * r_cap, m_cap);
            const double d_ms = draft_q4_ms(B, r_cap - 1);

            for (size_t idx = 0; idx < items.size(); ++idx) {
                const int32_t m = B + static_cast<int32_t>(idx) + 1;
                if (m > max_m_this) {
                    break;
                }
                r_cur[items[idx].req_idx]++;
                tot_tau += items[idx].gain;
                if (use_m_tile_snap && !is_m_tile_snap(m, max_m_this)) {
                    continue;
                }

                // Joint MCKP fixed_M_N6_swap evaluation (RT1-D5-04: zero additive double-counting,
                // zero unc0/unc0 cancellation bug! Conservative sibling marginal = (1 - p0) * 0.35 * p0).
                double swap_delta = 0.0;
                std::vector<bool> swap_flags(static_cast<size_t>(B), false);
                if (allow_fixed_m_swap && r_cap >= 6) {
                    for (int32_t i = 0; i < B; ++i) {
                        if (r_cur[i] == 6) {
                            const double leaf_gain = surv[i][5];
                            const double unc0 = std::max(0.0, 1.0 - p0_req[i]);
                            // Conservative conditional 2nd-choice survival (strictly scales with unc0, never unc0/unc0!)
                            const double sib_gain = unc0 * std::min(0.45, 0.50 * p0_req[i]);
                            if (sib_gain > leaf_gain) {
                                swap_delta += (sib_gain - leaf_gain);
                                swap_flags[i] = true;
                            }
                        }
                    }
                }

                const double eff_tau = tot_tau + swap_delta;
                const double t_ms = predict_verify_ms(B, m, ctx_len) + d_ms;
                const double obj = eff_tau - lam * t_ms;
                const double tps = eff_tau / std::max(1.0, t_ms) * 1000.0;
                if (obj > out_best_spec.dinkelbach_obj + 1e-12 ||
                    (std::abs(obj - out_best_spec.dinkelbach_obj) <= 1e-12 && tps > out_best_spec.expected_tps)) {
                    out_best_spec.r_per_req = r_cur;
                    out_best_spec.use_fixed_m_swap = std::move(swap_flags);
                    out_best_spec.m_total = m;
                    out_best_spec.r_cap = *std::max_element(r_cur.begin(), r_cur.end());
                    out_best_spec.max_k = out_best_spec.r_cap - 1;
                    out_best_spec.k0_bypass = false;
                    out_best_spec.expected_tokens = eff_tau;
                    out_best_spec.expected_tps = tps;
                    out_best_spec.dinkelbach_obj = obj;
                    out_best_spec.lambda_hat = lam;
                    out_best_spec.update_dspark_ring = true;
                }
            }
        }
    };

    KKTPlanResult best_spec;
    if (rb.lambda_initialized) {
        evaluate_sweep(eff_lambda, best_spec);
    } else {
        // Exact Dinkelbach fixed-point iteration on cold start (converges in 2..4 steps!)
        for (int32_t fp_it = 0; fp_it < 8; ++fp_it) {
            evaluate_sweep(eff_lambda, best_spec);
            if (best_spec.expected_tps <= 0.0) {
                break;
            }
            const double next_lam = std::clamp(
                best_spec.expected_tps / 1000.0, r1_lam, 5.0 * r1_lam);
            if (std::abs(next_lam - eff_lambda) <= 1e-6 * std::max(1.0, r1_lam)) {
                eff_lambda = next_lam;
                best_spec.lambda_hat = eff_lambda;
                best_spec.dinkelbach_obj = best_spec.expected_tokens -
                    eff_lambda * (best_spec.expected_tokens / (best_spec.expected_tps / 1000.0));
                break;
            }
            eff_lambda = next_lam;
        }
    }
    k0_cand.lambda_hat = eff_lambda;
    k0_cand.dinkelbach_obj = k0_cand.expected_tokens - eff_lambda * r1_total_ms;

    // Decoupled hysteresis vs mandatory probe interval (RT1-D5-02):
    //   - When ECE is low, effective hysteresis is k0_hysteresis_cycles_ (default 1 for fast K=0 entry!).
    //   - During high-ECE / cold-start uncertainty (when ops_ece_ewma > 0.15 and k0_hysteresis_cycles_ == 1),
    //     bump effective hysteresis to 2 to avoid jitter.
    //   - Mandatory k0_probe_interval_ (default 8) guarantees K=0 escape!
    const bool high_ece_uncertain = (platt_.ops_ece(is_stochastic) > 0.15);
    const int32_t eff_hyst = (k0_hysteresis_cycles_ == 1 && high_ece_uncertain) ? 2 : k0_hysteresis_cycles_;

    const bool k0_wins = (best_spec.expected_tps < 0.0) ||
        (k0_cand.dinkelbach_obj >= best_spec.dinkelbach_obj - 1e-12);
    if (k0_wins) {
        k0_streak_++;
        if (k0_streak_ >= eff_hyst || best_spec.expected_tps < 0.0) {
            k0_bypass_cycles_++;
            if (best_spec.expected_tps >= 0.0 && k0_bypass_cycles_ >= k0_probe_interval_) {
                // Emit 1-cycle mandatory recovery probe (best_spec, k0_bypass=false)
                k0_bypass_cycles_ = 0;
                return best_spec;
            }
            return k0_cand;
        }
        return best_spec;
    }
    k0_streak_ = 0;
    k0_bypass_cycles_ = 0;
    return best_spec;
}

KKTPlanResult AdaptiveSpecController::plan_batch(
    const std::vector<double>& alphas,
    bool is_stochastic,
    bool use_m_tile_snap,
    int32_t r_max_override,
    int32_t ctx_len,
    bool allow_fixed_m_swap) {
    std::vector<std::vector<double>> depth_probs;
    depth_probs.reserve(alphas.size());
    const int32_t r_max = (r_max_override >= 2) ? std::min(r_max_override, 12) : r_max_;
    for (double a : alphas) {
        const double ca = std::isfinite(a) ? std::clamp(a, 0.0, 0.9999) : 0.70;
        depth_probs.emplace_back(static_cast<size_t>(std::max(1, r_max - 1)), ca);
    }
    return plan_from_depth_probs_internal(
        depth_probs, is_stochastic, use_m_tile_snap, r_max_override, ctx_len, allow_fixed_m_swap, false);
    return plan_from_depth_probs_internal(
        depth_probs, is_stochastic, use_m_tile_snap, r_max_override, ctx_len, allow_fixed_m_swap, false);
}

KKTPlanResult AdaptiveSpecController::plan_batch_2d(
    const std::vector<double>& alphas,
    int32_t ctx_len,
    const std::vector<uint8_t>& mode_a_eligible,
    bool is_stochastic,
    bool has_sampling_filters,
    bool use_m_tile_snap,
    double cycle_ms_slo_ratio,
    double low_p_itl_cap_ms,
    double low_p_itl_slo_ratio) {
    const int32_t B = static_cast<int32_t>(alphas.size());
    KKTPlanResult empty;
    empty.update_dspark_ring = true;
    if (B <= 0) {
        return empty;
    }

    // Per-request hard cap: r_max_neural = 6 (kDraftMaxNeural=5u) vs r_max_mode_a (NP-9: 64 for B<=4, 12 for B>=5!)
    const int32_t r_max_mode_a = (B <= 4) ? (kModeAWideMaxK64 + 1) : kRMaxModeA;
    std::vector<int32_t> per_req_rmax(static_cast<size_t>(B), kRMaxNeural);
    bool any_mode_a = false;
    for (int32_t i = 0; i < B; ++i) {
        if (static_cast<size_t>(i) < mode_a_eligible.size() && mode_a_eligible[i] != 0) {
            per_req_rmax[i] = r_max_mode_a;
            any_mode_a = true;
        }
    }

    auto compute_low_p_itl = [&](const std::vector<int32_t>& r_vec, double cycle_ms) -> double {
        double worst_itl = cycle_ms;
        for (int32_t i = 0; i < B; ++i) {
            const double a = std::clamp(alphas[i], 0.0, 0.9999);
            const int32_t r_i = std::max(1, r_vec[i]);
            double tau_i = 1.0;
            double p = a;
            for (int32_t d = 1; d < r_i; ++d) {
                tau_i += p;
                p *= a;
            }
            const double itl_i = cycle_ms / std::max(tau_i, 1.0);
            if (itl_i > worst_itl || i == 0) {
                worst_itl = (i == 0) ? itl_i : std::max(worst_itl, itl_i);
            }
        }
        return worst_itl;
    };

    auto sweep_with_cap = [&](int32_t global_r_cap_limit,
                              double max_cycle_ms,
                              double max_low_p_itl_ms,
                              bool& any_rejected_by_slo,
                              KKTPlanResult& out_k0,
                              KKTPlanResult& out_best_spec) -> void {
        out_k0 = KKTPlanResult{};
        out_k0.r_per_req.assign(static_cast<size_t>(B), 1);
        out_k0.m_total = B;
        out_k0.r_cap = 1;
        out_k0.max_k = 0;
        out_k0.k0_bypass = true;
        out_k0.update_dspark_ring = true;
        out_k0.expected_tokens = static_cast<double>(B);
        out_k0.predicted_cycle_ms =
            decode_r1_ms_2d(B, ctx_len) * r1_ema_scale_ +
            draft_q4_ms(B, 0, is_stochastic, has_sampling_filters);
        out_k0.predicted_low_p_itl_ms = out_k0.predicted_cycle_ms;
        out_k0.expected_tps = out_k0.expected_tokens / out_k0.predicted_cycle_ms * 1000.0;

        out_best_spec = KKTPlanResult{};
        out_best_spec.update_dspark_ring = true;
        out_best_spec.expected_tps = -1.0;

        struct Item {
            double gain;
            int32_t req_idx;
        };
        std::vector<Item> items;
        items.reserve(static_cast<size_t>(B) * static_cast<size_t>(global_r_cap_limit));

        const int32_t m_cap = (B >= 16)
            ? std::min(B * global_r_cap_limit, kWaterfillCapB16)
            : (B * global_r_cap_limit);

        for (int32_t r_cap = 2; r_cap <= global_r_cap_limit; ++r_cap) {
            items.clear();
            bool has_neural_row = false;
            int32_t max_neural_k = 0;
            for (int32_t i = 0; i < B; ++i) {
                const int32_t req_lim = std::min(r_cap, per_req_rmax[i]);
                if (per_req_rmax[i] == kRMaxNeural) {
                    has_neural_row = true;
                    max_neural_k = std::max(max_neural_k, std::min(req_lim - 1, kDraftMaxNeural));
                }
                const double a = std::clamp(alphas[i], 0.0, 0.9999);
                double p = a;
                for (int32_t d = 1; d < req_lim; ++d) {
                    items.push_back({p, i});
                    p *= a;
                }
            }
            if (items.empty()) {
                continue;
            }
            std::stable_sort(
                items.begin(),
                items.end(),
                [](const Item& x, const Item& y) { return x.gain > y.gain; });

            std::vector<int32_t> r_cur(static_cast<size_t>(B), 1);
            double tot_tau = static_cast<double>(B);
            const int32_t max_m_this = std::min(B + static_cast<int32_t>(items.size()), m_cap);
            // Neural draft cost is strictly capped at kDraftMaxNeural=5u (Mode A SA+SAM draft is host-side 0.15 ms!)
            const int32_t draft_k = has_neural_row ? max_neural_k : 0;
            const double d_ms = draft_q4_ms(B, draft_k, is_stochastic, has_sampling_filters);

            for (size_t idx = 0; idx < items.size(); ++idx) {
                const int32_t m = B + static_cast<int32_t>(idx) + 1;
                if (m > max_m_this) {
                    break;
                }
                r_cur[items[idx].req_idx]++;
                tot_tau += items[idx].gain;
                if (use_m_tile_snap && !is_m_tile_snap(m, max_m_this)) {
                    continue;
                }
                const double cycle_ms = verify_ms_2d(m, ctx_len) * verify_ema_scale_ + d_ms;
                const double low_p_itl = compute_low_p_itl(r_cur, cycle_ms);
                const bool cycle_ok = (max_cycle_ms <= 0.0) || (cycle_ms <= max_cycle_ms);
                const bool itl_ok = (max_low_p_itl_ms <= 0.0) || (low_p_itl <= max_low_p_itl_ms);
                if (!cycle_ok || !itl_ok) {
                    any_rejected_by_slo = true;
                    continue;
                }
                const double tps = tot_tau / cycle_ms * 1000.0;
                if (tps > out_best_spec.expected_tps) {
                    out_best_spec.r_per_req = r_cur;
                    out_best_spec.m_total = m;
                    out_best_spec.r_cap = *std::max_element(r_cur.begin(), r_cur.end());
                    out_best_spec.max_k = out_best_spec.r_cap - 1;
                    out_best_spec.k0_bypass = false;
                    out_best_spec.expected_tokens = tot_tau;
                    out_best_spec.expected_tps = tps;
                    out_best_spec.predicted_cycle_ms = cycle_ms;
                    out_best_spec.predicted_low_p_itl_ms = low_p_itl;
                    out_best_spec.update_dspark_ring = true;
                }
            }
        }
    };

    auto apply_k0_hysteresis = [&](const KKTPlanResult& k0_cand,
                                   const KKTPlanResult& best_spec,
                                   double ref_cycle_ms,
                                   bool slo_clamped) -> KKTPlanResult {
        if (best_spec.expected_tps < 0.0 || k0_cand.expected_tps >= best_spec.expected_tps) {
            k0_streak_++;
            if (k0_streak_ >= k0_hysteresis_cycles_ || best_spec.expected_tps < 0.0) {
                k0_bypass_cycles_++;
                if (best_spec.expected_tps >= 0.0 && k0_bypass_cycles_ >= k0_probe_interval_) {
                    k0_bypass_cycles_ = 0;
                    KKTPlanResult out = best_spec;
                    out.predicted_cycle_ms_r6 = ref_cycle_ms;
                    out.slo_clamped = slo_clamped;
                    return out;
                }
                KKTPlanResult out = k0_cand;
                out.predicted_cycle_ms_r6 = ref_cycle_ms;
                out.slo_clamped = slo_clamped;
                return out;
            }
            KKTPlanResult out = best_spec;
            out.predicted_cycle_ms_r6 = ref_cycle_ms;
            out.slo_clamped = slo_clamped;
            return out;
        }
        k0_streak_ = 0;
        k0_bypass_cycles_ = 0;
        KKTPlanResult out = best_spec;
        out.predicted_cycle_ms_r6 = ref_cycle_ms;
        out.slo_clamped = slo_clamped;
        return out;
    };

    // Baseline reference: strictly r_max_neural = 6 (unconstrained by Mode A widening)
    bool dummy_rej = false;
    KKTPlanResult ref_k0, ref_spec;
    sweep_with_cap(kRMaxNeural, 0.0, 0.0, dummy_rej, ref_k0, ref_spec);
    const KKTPlanResult& ref_r6 =
        (ref_spec.expected_tps >= 0.0 && ref_spec.expected_tps > ref_k0.expected_tps)
        ? ref_spec
        : ref_k0;
    const double eff_cycle_slo = (cycle_ms_slo_ratio > 0.0 ? cycle_ms_slo_ratio : kDefaultCycleMsSloRatio)
        * ref_r6.predicted_cycle_ms;
    double eff_itl_slo = 0.0;
    if (low_p_itl_cap_ms > 0.0) {
        eff_itl_slo = low_p_itl_cap_ms;
    }
    if (low_p_itl_slo_ratio > 0.0) {
        const double ratio_itl = low_p_itl_slo_ratio * ref_r6.predicted_low_p_itl_ms;
        eff_itl_slo = (eff_itl_slo > 0.0) ? std::min(eff_itl_slo, ratio_itl) : ratio_itl;
    }

    if (!any_mode_a) {
        return apply_k0_hysteresis(ref_k0, ref_spec, ref_r6.predicted_cycle_ms, false);
    }

    bool rejected_by_slo = false;
    KKTPlanResult ma_k0, ma_spec;
    sweep_with_cap(r_max_mode_a, eff_cycle_slo, eff_itl_slo, rejected_by_slo, ma_k0, ma_spec);
    // Guarantee safety fallback to ref_spec if SLO filtered out all Mode A candidates and hurt tps
    const KKTPlanResult& chosen_spec =
        (ma_spec.expected_tps < ref_r6.expected_tps &&
         ref_spec.expected_tps >= 0.0 &&
         (eff_itl_slo <= 0.0 || ref_spec.predicted_low_p_itl_ms <= eff_itl_slo))
        ? ref_spec
        : ma_spec;
    return apply_k0_hysteresis(ma_k0, chosen_spec, ref_r6.predicted_cycle_ms, rejected_by_slo);
}

KKTPlanResult AdaptiveSpecController::plan_from_confs(
    const std::vector<std::vector<double>>& per_req_raw_confs,
    bool is_stochastic,
    bool use_m_tile_snap,
    int32_t r_max_override,
    int32_t ctx_len,
    bool allow_fixed_m_swap) {
    const int32_t r_max = (r_max_override >= 2) ? std::min(r_max_override, 12) : r_max_;
    const int32_t max_k = std::max(1, r_max - 1);
    std::vector<std::vector<double>> depth_probs;
    depth_probs.reserve(per_req_raw_confs.size());
    for (const auto& req_c : per_req_raw_confs) {
        std::vector<double> row(static_cast<size_t>(max_k), 0.70);
        if (!req_c.empty()) {
            for (int32_t d = 0; d < max_k; ++d) {
                const size_t idx = std::min(static_cast<size_t>(d), req_c.size() - 1);
                row[static_cast<size_t>(d)] = platt_.calibrate(req_c[idx], is_stochastic, d);
            }
        }
        depth_probs.push_back(std::move(row));
    }
    const bool ece_fb = platt_.is_ece_fallback_active(is_stochastic);
    return plan_from_depth_probs_internal(
        depth_probs, is_stochastic, use_m_tile_snap, r_max_override, ctx_len, allow_fixed_m_swap, ece_fb);
}

KKTPlanResult AdaptiveSpecController::plan_from_depth_probs(
    const std::vector<std::vector<double>>& per_req_depth_probs,
    bool is_stochastic,
    bool use_m_tile_snap,
    int32_t r_max_override,
    int32_t ctx_len,
    bool allow_fixed_m_swap) {
    return plan_from_depth_probs_internal(
        per_req_depth_probs, is_stochastic, use_m_tile_snap, r_max_override, ctx_len, allow_fixed_m_swap, false);
}

// ============================================================================
// UP4-P2: Unit-Invariant Anti-Windup SymmetricSignedDRR ([-Q_b, +Q_b])
// ============================================================================

SymmetricSignedDRR::SymmetricSignedDRR(
    double decode_share_target,
    double t_max_prefill_wait_ms,
    double q_b_ms,
    double itl_slo_ms,
    double rescale_ratio_threshold)
    : decode_share_target_(std::clamp(decode_share_target, 0.05, 0.95)),
      t_max_prefill_wait_ms_(std::max(1.0, t_max_prefill_wait_ms)),
      q_b_ms_(std::max(0.0, q_b_ms)),
      itl_slo_ms_(std::max(0.0, itl_slo_ms)),
      rescale_ratio_threshold_(std::max(1.05, rescale_ratio_threshold)) {}

double SymmetricSignedDRR::c_max_ms() const {
    const double s = decode_share_target_;
    const double raw = 2.0 * std::max(s * ewma_pf_ms_, (1.0 - s) * ewma_dec_ms_);
    const double cap = (raw > 0.0) ? raw : ((q_b_ms_ > 0.0) ? q_b_ms_ : 220.0);
    if (q_b_ms_ > 0.0) {
        return std::min(q_b_ms_, cap);
    }
    return cap;
}

void SymmetricSignedDRR::clamp_credit_(bool is_shift) {
    const double bound = c_max_ms();
    if (is_shift) {
        if (std::abs(pf_credit_ms_) > bound) {
            pf_credit_ms_ = std::clamp(pf_credit_ms_, -bound, bound);
            ++rescale_events_;
            ++clips_;
        }
        return;
    }
    if (pf_credit_ms_ > bound) {
        pf_credit_ms_ = bound;
        ++clips_;
    } else if (pf_credit_ms_ < -bound) {
        pf_credit_ms_ = -bound;
        ++clips_;
    }
}

bool SymmetricSignedDRR::should_run_prefill(
    double prefill_wait_ms,
    double decode_wait_ms,
    bool contended) const {
    if (!contended) {
        return true;
    }
    if (itl_slo_ms_ > 0.0 && decode_wait_ms >= itl_slo_ms_) {
        return false;
    }
    return (pf_credit_ms_ >= 0.0) || (prefill_wait_ms >= t_max_prefill_wait_ms_);
}

void SymmetricSignedDRR::on_prefill_chunk(double chunk_ms, bool contended, bool vetoed) {
    const double dt = (std::isfinite(chunk_ms) && chunk_ms > 0.0) ? chunk_ms : 0.0;
    if (dt <= 0.0) {
        return;
    }
    total_prefill_ms_ += dt;
    if (!contended) {
        pf_credit_ms_ = 0.0;
        return;
    }
    bool is_shift = false;
    if (ewma_pf_ms_ <= 0.0) {
        ewma_pf_ms_ = dt;
    } else {
        const double ratio = std::max(dt / ewma_pf_ms_, ewma_pf_ms_ / dt);
        is_shift = (ratio > rescale_ratio_threshold_);
        ewma_pf_ms_ = is_shift ? dt : (0.9 * ewma_pf_ms_ + 0.1 * dt);
    }
    if (!vetoed) {
        pf_credit_ms_ -= decode_share_target_ * dt;
    }
    clamp_credit_(is_shift);
}

void SymmetricSignedDRR::on_decode_step(double decode_ms, bool contended, bool vetoed) {
    const double dt = (std::isfinite(decode_ms) && decode_ms > 0.0) ? decode_ms : 0.0;
    if (dt <= 0.0) {
        return;
    }
    total_decode_ms_ += dt;
    if (!contended) {
        pf_credit_ms_ = 0.0;
        return;
    }
    bool is_shift = false;
    if (ewma_dec_ms_ <= 0.0) {
        ewma_dec_ms_ = dt;
    } else {
        const double ratio = std::max(dt / ewma_dec_ms_, ewma_dec_ms_ / dt);
        is_shift = (ratio > rescale_ratio_threshold_);
        ewma_dec_ms_ = is_shift ? dt : (0.9 * ewma_dec_ms_ + 0.1 * dt);
    }
    if (!vetoed) {
        pf_credit_ms_ += (1.0 - decode_share_target_) * dt;
    }
    clamp_credit_(is_shift);
}

void SymmetricSignedDRR::on_hybrid_step(
    double t_gpu_ms,
    double t_dec_hat_ms,
    bool contended,
    bool vetoed) {
    const double tg = (std::isfinite(t_gpu_ms) && t_gpu_ms > 0.0) ? t_gpu_ms : 0.0;
    const double td = (std::isfinite(t_dec_hat_ms) && t_dec_hat_ms > 0.0) ? t_dec_hat_ms : 0.0;
    const double d_eff = std::min(tg, td);
    const double p_eff = std::max(0.0, tg - d_eff);
    if (d_eff <= 0.0 && p_eff <= 0.0) {
        return;
    }
    total_decode_ms_ += d_eff;
    total_prefill_ms_ += p_eff;
    if (!contended) {
        pf_credit_ms_ = 0.0;
        return;
    }
    bool is_shift = false;
    if (d_eff > 0.0) {
        if (ewma_dec_ms_ <= 0.0) {
            ewma_dec_ms_ = d_eff;
        } else {
            const double ratio = std::max(d_eff / ewma_dec_ms_, ewma_dec_ms_ / d_eff);
            const bool shift_d = (ratio > rescale_ratio_threshold_);
            is_shift = is_shift || shift_d;
            ewma_dec_ms_ = shift_d ? d_eff : (0.9 * ewma_dec_ms_ + 0.1 * d_eff);
        }
    }
    if (p_eff > 0.0) {
        if (ewma_pf_ms_ <= 0.0) {
            ewma_pf_ms_ = p_eff;
        } else {
            const double ratio = std::max(p_eff / ewma_pf_ms_, ewma_pf_ms_ / p_eff);
            const bool shift_p = (ratio > rescale_ratio_threshold_);
            is_shift = is_shift || shift_p;
            ewma_pf_ms_ = shift_p ? p_eff : (0.9 * ewma_pf_ms_ + 0.1 * p_eff);
        }
    }
    if (!vetoed) {
        const double s = decode_share_target_;
        pf_credit_ms_ += (1.0 - s) * d_eff - s * p_eff;
    }
    clamp_credit_(is_shift);
}

void SymmetricSignedDRR::set_decode_share_target(double new_target) {
    const double clamped = std::clamp(new_target, 0.05, 0.95);
    if (std::abs(clamped - decode_share_target_) > 1e-12) {
        decode_share_target_ = clamped;
        clamp_credit_(true);
    }
}

void SymmetricSignedDRR::reset() {
    pf_credit_ms_ = 0.0;
    ewma_dec_ms_ = 0.0;
    ewma_pf_ms_ = 0.0;
    total_prefill_ms_ = 0.0;
    total_decode_ms_ = 0.0;
    clips_ = 0;
    rescale_events_ = 0;
}

double SymmetricSignedDRR::realized_decode_share() const {
    const double total = total_prefill_ms_ + total_decode_ms_;
    return (total > 0.0) ? (total_decode_ms_ / total) : 0.0;
}

bool SymmetricSignedDRR::share_clamped_by_itl_slo(double t_cyc_ms) const {
    if (q_b_ms_ <= 0.0 || t_cyc_ms <= 0.0 || !std::isfinite(t_cyc_ms)) {
        return false;
    }
    return decode_share_target_ < (t_cyc_ms / (t_cyc_ms + q_b_ms_));
}

// ============================================================================
// SignedContinuousDRR (Hardened anti-windup wrapper over SymmetricSignedDRR)
// ============================================================================

SignedContinuousDRR::SignedContinuousDRR(
    double decode_share_target,
    double t_max_prefill_wait_ms,
    double q_b_ms)
    : impl_(decode_share_target, t_max_prefill_wait_ms, q_b_ms) {}

bool SignedContinuousDRR::should_run_prefill(
    double prefill_wait_ms,
    double decode_wait_ms,
    bool contended) const {
    return impl_.should_run_prefill(prefill_wait_ms, decode_wait_ms, contended);
}

void SignedContinuousDRR::on_prefill_chunk(double chunk_ms, bool contended) {
    impl_.on_prefill_chunk(chunk_ms, contended, false);
}

void SignedContinuousDRR::on_decode_step(double decode_ms, bool contended) {
    impl_.on_decode_step(decode_ms, contended, false);
}

void SignedContinuousDRR::on_hybrid_step(double t_gpu_ms, double t_dec_hat_ms, bool contended) {
    impl_.on_hybrid_step(t_gpu_ms, t_dec_hat_ms, contended, false);
}

void SignedContinuousDRR::reset() {
    impl_.reset();
}

namespace {

inline DoubleDouble dd_two_sum(double a, double b) noexcept {
    const double s = a + b;
    const double bb = s - a;
    const double e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

inline DoubleDouble dd_add(DoubleDouble a, DoubleDouble b) noexcept {
    const DoubleDouble s = dd_two_sum(a.hi, b.hi);
    return dd_two_sum(s.hi, s.lo + a.lo + b.lo);
}

inline bool is_excluded_token(int32_t tok, const int32_t* excl_tokens, size_t excl_count) noexcept {
    for (size_t i = 0; i < excl_count; ++i) {
        if (excl_tokens[i] == tok) return true;
    }
    return false;
}

} // namespace

DoubleDouble compute_unshifted_lse_dd(
    const float* logits,
    size_t vocab_size,
    double inv_temp)
{
    if (logits == nullptr || vocab_size == 0 || !std::isfinite(inv_temp) || inv_temp <= 0.0) {
        return {-std::numeric_limits<double>::infinity(), 0.0};
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        if (std::isfinite(z)) {
            const double sz = z * inv_temp;
            if (sz > max_val) max_val = sz;
        }
    }
    if (!std::isfinite(max_val)) {
        return {max_val, 0.0};
    }
    DoubleDouble sum{0.0, 0.0};
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        if (!std::isfinite(z)) continue;
        const double e = std::exp(std::min(z * inv_temp - max_val, 0.0));
        sum = dd_add(sum, {e, 0.0});
    }
    const double sum_v = std::max(sum.value(), 1e-300);
    return dd_add({max_val, 0.0}, {std::log(sum_v), 0.0});
}

TreeSparkLseDdSampleResult treespark_hsd_verify_row_lse_dd(
    const float* tgt_logits,
    const float* drf_logits,
    size_t vocab_size,
    double inv_temp,
    double u_draw,
    double w_d,
    const int32_t* excl_tokens,
    size_t excl_count,
    double lse_t_hi,
    double lse_t_lo,
    bool has_lse_t,
    double lse_d_hi,
    double lse_d_lo,
    bool has_lse_d)
{
    TreeSparkLseDdSampleResult res{};
    if (tgt_logits == nullptr || vocab_size == 0 ||
        !std::isfinite(inv_temp) || inv_temp <= 0.0 ||
        !std::isfinite(w_d) || w_d <= 0.0) {
        return res;
    }
    const DoubleDouble lse_t = has_lse_t
        ? DoubleDouble{lse_t_hi, lse_t_lo}
        : compute_unshifted_lse_dd(tgt_logits, vocab_size, inv_temp);
    res.lse_hi = lse_t.hi;
    res.lse_lo = lse_t.lo;
    if (!std::isfinite(lse_t.hi)) {
        return res;
    }
    const double u_clamped = std::clamp(std::isfinite(u_draw) ? u_draw : 0.0, 0.0, 1.0 - 1e-16);

    if (drf_logits == nullptr) {
        if (excl_count == 0) {
            DoubleDouble cdf{0.0, 0.0};
            int32_t last_valid = -1;
            for (size_t v = 0; v < vocab_size; ++v) {
                const double z = static_cast<double>(tgt_logits[v]);
                if (!std::isfinite(z)) continue;
                const double d = (z * inv_temp - lse_t.hi) - lse_t.lo;
                const double p = std::exp(std::min(d, 0.0));
                last_valid = static_cast<int32_t>(v);
                cdf = dd_add(cdf, {p, 0.0});
                if (cdf.value() >= u_clamped) {
                    res.token = last_valid;
                    res.z_mass = 1.0;
                    return res;
                }
            }
            res.token = last_valid;
            res.z_mass = cdf.value();
            return res;
        }
        DoubleDouble z_tot{0.0, 0.0};
        for (size_t v = 0; v < vocab_size; ++v) {
            if (is_excluded_token(static_cast<int32_t>(v), excl_tokens, excl_count)) continue;
            const double z = static_cast<double>(tgt_logits[v]);
            if (!std::isfinite(z)) continue;
            const double d = (z * inv_temp - lse_t.hi) - lse_t.lo;
            z_tot = dd_add(z_tot, {std::exp(std::min(d, 0.0)), 0.0});
        }
        const double z_val = z_tot.value();
        res.z_mass = z_val;
        if (z_val <= 0.0) return res;
        const double thresh = u_clamped * z_val;
        DoubleDouble cdf{0.0, 0.0};
        int32_t last_valid = -1;
        for (size_t v = 0; v < vocab_size; ++v) {
            if (is_excluded_token(static_cast<int32_t>(v), excl_tokens, excl_count)) continue;
            const double z = static_cast<double>(tgt_logits[v]);
            if (!std::isfinite(z)) continue;
            const double d = (z * inv_temp - lse_t.hi) - lse_t.lo;
            last_valid = static_cast<int32_t>(v);
            cdf = dd_add(cdf, {std::exp(std::min(d, 0.0)), 0.0});
            if (cdf.value() >= thresh) {
                res.token = last_valid;
                return res;
            }
        }
        res.token = last_valid;
        return res;
    }

    const DoubleDouble lse_d = has_lse_d
        ? DoubleDouble{lse_d_hi, lse_d_lo}
        : compute_unshifted_lse_dd(drf_logits, vocab_size, inv_temp);
    if (!std::isfinite(lse_d.hi)) {
        return res;
    }
    res.used_dense_fallback = true;
    DoubleDouble z_tot{0.0, 0.0};
    for (size_t v = 0; v < vocab_size; ++v) {
        if (is_excluded_token(static_cast<int32_t>(v), excl_tokens, excl_count)) continue;
        const double zt = static_cast<double>(tgt_logits[v]);
        if (!std::isfinite(zt)) continue;
        const double dt = (zt * inv_temp - lse_t.hi) - lse_t.lo;
        const double wp = w_d * std::exp(std::min(dt, 0.0));
        const double zd = static_cast<double>(drf_logits[v]);
        const double q = std::isfinite(zd)
            ? std::exp(std::min((zd * inv_temp - lse_d.hi) - lse_d.lo, 0.0))
            : 0.0;
        if (wp > q) {
            z_tot = dd_add(z_tot, {wp - q, 0.0});
        }
    }
    const double z_val = z_tot.value();
    res.z_mass = z_val;
    if (z_val <= 0.0) return res;
    const double thresh = u_clamped * z_val;
    DoubleDouble cdf{0.0, 0.0};
    int32_t last_valid = -1;
    for (size_t v = 0; v < vocab_size; ++v) {
        if (is_excluded_token(static_cast<int32_t>(v), excl_tokens, excl_count)) continue;
        const double zt = static_cast<double>(tgt_logits[v]);
        if (!std::isfinite(zt)) continue;
        const double dt = (zt * inv_temp - lse_t.hi) - lse_t.lo;
        const double wp = w_d * std::exp(std::min(dt, 0.0));
        const double zd = static_cast<double>(drf_logits[v]);
        const double q = std::isfinite(zd)
            ? std::exp(std::min((zd * inv_temp - lse_d.hi) - lse_d.lo, 0.0))
            : 0.0;
        if (wp > q) {
            last_valid = static_cast<int32_t>(v);
            cdf = dd_add(cdf, {wp - q, 0.0});
            if (cdf.value() >= thresh) {
                res.token = last_valid;
                return res;
            }
        }
    }
    res.token = last_valid;
    return res;
}

KKTPlanResult step_plan_and_feedback(
    AdaptiveSpecController& controller,
    const std::vector<double>& obs_raw_confs,
    const std::vector<int32_t>& obs_accepted,
    const std::vector<int32_t>& obs_proposed,
    bool obs_is_stochastic,
    const std::vector<std::vector<double>>& next_per_req_raw_confs,
    bool next_is_stochastic,
    bool use_m_tile_snap,
    int32_t r_max_override)
{
    const size_t n = std::min({obs_raw_confs.size(), obs_accepted.size(), obs_proposed.size()});
    for (size_t i = 0; i < n; ++i) {
        const int32_t prop = obs_proposed[i];
        if (prop > 0) {
            const int32_t acc = std::clamp(obs_accepted[i], 0, prop);
            controller.platt().update(obs_raw_confs[i], acc == prop, obs_is_stochastic);
        }
    }
    return controller.plan_from_confs(
        next_per_req_raw_confs,
        next_is_stochastic,
        use_m_tile_snap,
        r_max_override);
}

} // namespace o3b::spec

// ============================================================================
// nanobind==3.1.0 Python Extension Module: _o3b_spec_host
// ============================================================================

NB_MODULE(_o3b_spec_host, m) {
    using namespace o3b::spec;

    m.doc() = "Option 3B v3 C++20 Host Speculative Engine (Tree HSD FP64, SA+8K Unified-OA SAM SpinPool, Temp-Split Platt, 2D KKT, Signed DRR)";

    m.attr("VOCAB_SIZE") = kVocabSize;
    m.attr("SAM_MAX_LEN") = kSamMaxLen;
    m.attr("SAM_ASYNC_REBUILD_TRIGGER") = kSamAsyncRebuildTrigger;
    m.attr("WATERFILL_CAP_B16") = kWaterfillCapB16;
    m.attr("DRAFT_MAX_NEURAL") = kDraftMaxNeural;
    m.attr("R_MAX_NEURAL") = kRMaxNeural;
    m.attr("R_MAX_MODE_A") = kRMaxModeA;
    m.attr("DEFAULT_CYCLE_MS_SLO_RATIO") = kDefaultCycleMsSloRatio;
    m.attr("MODE_A_MIN_MATCH_LEN") = kModeAMinMatchLen;
    m.attr("MODE_A_PEMP_MIN") = kModeAPempMin;
    m.attr("MODE_A_WIDE_MATCH_LEN") = kModeAWideMatchLen;
    m.attr("MODE_A_PROBE_K") = kModeAProbeK;
    m.attr("MODE_A_WIDE_MAX_K64") = kModeAWideMaxK64;
    m.attr("SAM64K_TAIL_CAP") = kSam64KTailCap;
    m.attr("EPOCH_256K_PAYLOAD") = kEpoch256KPayload;
    m.attr("EPOCH_HALO_LEN") = kEpochHaloLen;
    m.attr("SAM_CAP_BYTES_HIGH_SLABS") = kSamCapBytesHighSlabs;
    m.attr("SAM_CAP_BYTES_LOW_SLABS") = kSamCapBytesLowSlabs;
    m.attr("ECOSPEC_STD_DU_40L_MIN") = kEcoSpecStdDu40LMin;
    m.attr("ECOSPEC_R_PRED_MIN") = kEcoSpecRPredMin;
    m.attr("ECOSPEC_FILTERED_MAX_TOP_K") = kEcoSpecFilteredMaxTopK;
    m.attr("ECOSPEC_GATE_TOPK_SNAPSHOT_BYTES") = kEcoSpecGateTopKSnapshotBytes;
    m.attr("ECOSPEC_TIER1_DEFERRED_TO_TRACK2") = kEcoSpecTier1DeferredToTrack2;
    m.attr("RLS_NUM_B_BINS") = kRlsNumBBins;
    m.attr("RLS_NUM_CTX_BINS") = kRlsNumCtxBinsU;
    m.attr("RLS_NUM_CELLS") = kRlsNumCells;
    m.attr("SIZEOF_RLS_2D_CELL") = sizeof(Rls2DCell);
    m.attr("MOE_PRIOR_CE_MS_PER_EXP") = kMoePriorCeMsPerExp;
    m.attr("MOE_CE_CLAMP_LO") = kMoeCeClampLo;
    m.attr("MOE_CE_CLAMP_HI") = kMoeCeClampHi;
    m.attr("MOE_DEFAULT_GAMMA") = kMoeDefaultGamma;
    m.attr("BATCH_MASK384_BYTES") = kBatchMask384Bytes;
    m.attr("BATCH_MASK384_RING3_BYTES") = kBatchMask384Ring3Bytes;

    m.def("blake2b_u64", [](const std::string& uid) {
        return blake2b_u64(uid);
    }, nb::arg("uid"));
    m.def("canonical_waterfill_trim_uids", &canonical_waterfill_trim_uids,
          nb::arg("uids"),
          nb::arg("r_alloc"),
          nb::arg("is_mode_a"),
          nb::arg("alphas"),
          nb::arg("p_emps"),
          nb::arg("trim_deficits"),
          nb::arg("m_cap") = kWaterfillCapB16);
    m.def("batch_mask384_popcount", [](const nb::bytes& buf) {
        return batch_mask384_popcount(
            reinterpret_cast<const uint8_t*>(buf.c_str()), buf.size());
    }, nb::arg("mask_bytes"));
    m.def("batch_mask384_popcount_and_clear", [](nb::bytearray& buf) {
        return batch_mask384_popcount_and_clear(
            reinterpret_cast<uint8_t*>(buf.data()), buf.size());
    }, nb::arg("mask_bytes"));

    // 1. Tree HSD FP64
    m.def("neumaier_sum_fp64", [](const std::vector<double>& xs) {
        return neumaier_sum_fp64(xs.data(), xs.size());
    });
    m.def("sign_split_residual_fp64", &sign_split_residual_fp64,
          nb::arg("P"), nb::arg("Q"), nb::arg("log_rho"));
    m.def("filter_logits_probs_fp64", &filter_logits_probs_fp64,
          nb::arg("logits"),
          nb::arg("temperature"),
          nb::arg("top_p") = 1.0,
          nb::arg("top_k") = 0,
          nb::arg("min_p") = 0.0,
          nb::arg("min_tokens_to_keep") = 1);
    nb::class_<SparseFilterResult>(m, "SparseFilterResult")
        .def_ro("ids", &SparseFilterResult::ids)
        .def_ro("probs", &SparseFilterResult::probs)
        .def_ro("empty_failclosed", &SparseFilterResult::empty_failclosed)
        .def_ro("used_fp64_fallback", &SparseFilterResult::used_fp64_fallback);
    m.def("filter_logits_probs_f32_v2",
          [](const std::vector<float>& logits,
             double temperature,
             double top_p,
             int32_t top_k,
             double min_p,
             int32_t min_tokens_to_keep,
             bool fail_closed_empty) {
              return filter_logits_probs_f32_v2(
                  logits.data(), nullptr, static_cast<uint32_t>(logits.size()),
                  temperature, top_p, top_k, min_p, min_tokens_to_keep, fail_closed_empty);
          },
          nb::arg("logits"),
          nb::arg("temperature"),
          nb::arg("top_p") = 1.0,
          nb::arg("top_k") = 0,
          nb::arg("min_p") = 0.0,
          nb::arg("min_tokens_to_keep") = 1,
          nb::arg("fail_closed_empty") = false);
    m.def("filtered_rejection_exact_l1_fp64", &filtered_rejection_exact_l1_fp64,
          nb::arg("target_logits"),
          nb::arg("draft_logits"),
          nb::arg("temperature"),
          nb::arg("top_p") = 1.0,
          nb::arg("top_k") = 0,
          nb::arg("min_p") = 0.0,
          nb::arg("min_tokens_to_keep") = 1,
          nb::arg("filter_draft") = true);
    m.def("filtered_rejection_sample_batch_cpu",
          [](const std::vector<double>& target_logits,
             const std::vector<double>& draft_logits,
             double temperature, double top_p, int32_t top_k, double min_p,
             int32_t min_tokens_to_keep, bool filter_draft, int32_t num_draws, uint64_t seed) {
              nb::gil_scoped_release release;
              return filtered_rejection_sample_batch_cpu(
                  target_logits, draft_logits, temperature, top_p, top_k,
                  min_p, min_tokens_to_keep, filter_draft, num_draws, seed);
          },
          nb::arg("target_logits"),
          nb::arg("draft_logits"),
          nb::arg("temperature"),
          nb::arg("top_p") = 1.0,
          nb::arg("top_k") = 0,
          nb::arg("min_p") = 0.0,
          nb::arg("min_tokens_to_keep") = 1,
          nb::arg("filter_draft") = true,
          nb::arg("num_draws") = 100000,
          nb::arg("seed") = uint64_t{2026});

    nb::class_<TreeHSDVerifyOutput>(m, "TreeHSDVerifyOutput")
        .def_ro("accepted_nodes", &TreeHSDVerifyOutput::accepted_nodes)
        .def_ro("bonus_token", &TreeHSDVerifyOutput::bonus_token)
        .def_ro("stop_node", &TreeHSDVerifyOutput::stop_node)
        .def_ro("used_dense_fallback", &TreeHSDVerifyOutput::used_dense_fallback)
        .def_ro("duplicate_siblings_blocked", &TreeHSDVerifyOutput::duplicate_siblings_blocked)
        .def_ro("graft_terminated", &TreeHSDVerifyOutput::graft_terminated)
        .def_ro("dropped_root_qprime", &TreeHSDVerifyOutput::dropped_root_qprime)
        .def_ro("spine_truncated_qprime", &TreeHSDVerifyOutput::spine_truncated_qprime)
        .def_ro("saw_det_fork_sibling", &TreeHSDVerifyOutput::saw_det_fork_sibling)
        .def_ro("sam_graft_accepted", &TreeHSDVerifyOutput::sam_graft_accepted);

    nb::class_<SparseTargetSupport>(m, "SparseTargetSupport")
        .def_ro("ids", &SparseTargetSupport::ids)
        .def_ro("probs", &SparseTargetSupport::probs)
        .def_ro("exact_flag", &SparseTargetSupport::exact_flag)
        .def_ro("dense_fallback_probs", &SparseTargetSupport::dense_fallback_probs);

    nb::class_<TreeSparkBatchVerifyOutput>(m, "TreeSparkBatchVerifyOutput")
        .def_ro("accepted_nodes", &TreeSparkBatchVerifyOutput::accepted_nodes)
        .def_ro("accepted_counts", &TreeSparkBatchVerifyOutput::accepted_counts)
        .def_ro("emitted_tokens", &TreeSparkBatchVerifyOutput::emitted_tokens)
        .def_ro("dense_fallback_rows", &TreeSparkBatchVerifyOutput::dense_fallback_rows)
        .def_ro("duplicate_siblings_blocked", &TreeSparkBatchVerifyOutput::duplicate_siblings_blocked);

    nb::class_<EcoSpecGateDecision>(m, "EcoSpecGateDecision")
        .def_ro("enabled", &EcoSpecGateDecision::enabled)
        .def_ro("mode", &EcoSpecGateDecision::mode)
        .def_ro("w0_trace_passed", &EcoSpecGateDecision::w0_trace_passed)
        .def_ro("net_win_passed", &EcoSpecGateDecision::net_win_passed)
        .def_ro("verify_saving_ratio", &EcoSpecGateDecision::verify_saving_ratio)
        .def_ro("cost_ratio", &EcoSpecGateDecision::cost_ratio)
        .def_ro("gate_topk_snapshot_bytes", &EcoSpecGateDecision::gate_topk_snapshot_bytes)
        .def_ro("tier1_deferred_to_track2", &EcoSpecGateDecision::tier1_deferred_to_track2)
        .def_ro("reason", &EcoSpecGateDecision::reason);

    m.def("evaluate_ecospec_gate", &evaluate_ecospec_gate,
          nb::arg("temperature"),
          nb::arg("top_k"),
          nb::arg("has_w0_trace"),
          nb::arg("std_du_40l"),
          nb::arg("r_pred"),
          nb::arg("delta_t_verify_ms"),
          nb::arg("t_cycle_ms"),
          nb::arg("delta_e_tau"),
          nb::arg("e_tau"),
          nb::arg("t_keep_ms"));

    m.def("extract_sparse_target_support_fp32",
          [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> logits_fp32,
             double temperature,
             int32_t sparse_top_s,
             const std::vector<int32_t>& extra_ids,
             double tail_mass_tol) {
              return extract_sparse_target_support_fp32(
                  logits_fp32.data(), logits_fp32.size(), temperature, sparse_top_s, extra_ids, tail_mass_tol);
          },
          nb::arg("logits_fp32"),
          nb::arg("temperature"),
          nb::arg("sparse_top_s") = 512,
          nb::arg("extra_ids") = std::vector<int32_t>{},
          nb::arg("tail_mass_tol") = 1e-7);

    m.def("treespark_verify_batch_fp32",
          [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> logits_flat_fp32,
             size_t num_rows,
             size_t vocab_v,
             double temperature,
             int32_t sparse_top_s,
             const std::vector<std::vector<int32_t>>& tree_token_ids,
             const std::vector<std::vector<int32_t>>& tree_parents,
             const std::vector<std::vector<uint8_t>>& is_spine_first,
             const std::vector<std::vector<uint8_t>>& is_graft_det,
             const std::vector<std::vector<std::vector<int32_t>>>& draft_ids,
             const std::vector<std::vector<std::vector<double>>>& draft_probs,
             const std::vector<std::vector<uint8_t>>& exact_flags,
             const std::vector<std::vector<double>>& u_draws,
             uint64_t seed,
             bool allow_subprob_q_prime,
             bool is_block_verification) {
              if (logits_flat_fp32.size() < num_rows * vocab_v) {
                  throw std::invalid_argument("treespark_verify_batch_fp32: logits buffer too small");
              }
              return treespark_verify_batch_fp32(
                  logits_flat_fp32.data(),
                  num_rows,
                  vocab_v,
                  temperature,
                  sparse_top_s,
                  tree_token_ids,
                  tree_parents,
                  is_spine_first,
                  is_graft_det,
                  draft_ids,
                  draft_probs,
                  exact_flags,
                  u_draws,
                  seed,
                  allow_subprob_q_prime,
                  is_block_verification);
          },
          nb::arg("logits_flat_fp32"),
          nb::arg("num_rows"),
          nb::arg("vocab_v"),
          nb::arg("temperature"),
          nb::arg("sparse_top_s") = 512,
          nb::arg("tree_token_ids"),
          nb::arg("tree_parents"),
          nb::arg("is_spine_first") = std::vector<std::vector<uint8_t>>{},
          nb::arg("is_graft_det") = std::vector<std::vector<uint8_t>>{},
          nb::arg("draft_ids") = std::vector<std::vector<std::vector<int32_t>>>{},
          nb::arg("draft_probs") = std::vector<std::vector<std::vector<double>>>{},
          nb::arg("exact_flags") = std::vector<std::vector<uint8_t>>{},
          nb::arg("u_draws") = std::vector<std::vector<double>>{},
          nb::arg("seed") = uint64_t{2026},
          nb::arg("allow_subprob_q_prime") = false,
          nb::arg("is_block_verification") = false);

    nb::class_<TreeHSDExact2StepResult>(m, "TreeHSDExact2StepResult")
        .def_ro("l1_tree_hsd", &TreeHSDExact2StepResult::l1_tree_hsd)
        .def_ro("l1_token_rrsw", &TreeHSDExact2StepResult::l1_token_rrsw)
        .def_ro("ev_tokens_tree_hsd", &TreeHSDExact2StepResult::ev_tokens_tree_hsd)
        .def_ro("ev_tokens_token_rrsw", &TreeHSDExact2StepResult::ev_tokens_token_rrsw);

    m.def("tree_hsd_verify_exact_2step", &tree_hsd_verify_exact_2step,
          nb::arg("P0"), nb::arg("Q0"), nb::arg("P1"), nb::arg("Q1"));

    m.def("tree_hsd_verify_step",
          [](const std::vector<int32_t>& token_ids,
             const std::vector<int32_t>& parents,
             const std::vector<uint8_t>& is_spine_first,
             const std::vector<uint8_t>& is_graft_det,
             const std::vector<std::vector<int32_t>>& target_ids,
             const std::vector<std::vector<double>>& target_probs,
             const std::vector<std::vector<int32_t>>& draft_ids,
             const std::vector<std::vector<double>>& draft_probs,
             const std::vector<uint8_t>& exact_flags,
             const std::unordered_map<int32_t, std::vector<double>>& dense_fallback_P,
             const std::vector<double>& u_draws,
             uint64_t seed,
             bool allow_subprob_q_prime,
             bool is_block_verification,
             const std::vector<uint8_t>& is_dropped_qprime,
             const std::vector<uint8_t>& truncated_after_node) {
              nb::gil_scoped_release release;
              return tree_hsd_verify_step(
                  token_ids, parents, is_spine_first, is_graft_det,
                  target_ids, target_probs, draft_ids, draft_probs,
                  exact_flags, dense_fallback_P, u_draws, seed,
                  allow_subprob_q_prime, is_block_verification,
                  is_dropped_qprime, truncated_after_node);
          },
          nb::arg("token_ids"),
          nb::arg("parents"),
          nb::arg("is_spine_first"),
          nb::arg("is_graft_det"),
          nb::arg("target_ids"),
          nb::arg("target_probs"),
          nb::arg("draft_ids"),
          nb::arg("draft_probs"),
          nb::arg("exact_flags"),
          nb::arg("dense_fallback_P") = std::unordered_map<int32_t, std::vector<double>>{},
          nb::arg("u_draws") = std::vector<double>{},
          nb::arg("seed") = uint64_t{2026},
          nb::arg("allow_subprob_q_prime") = false,
          nb::arg("is_block_verification") = false,
          nb::arg("is_dropped_qprime") = std::vector<uint8_t>{},
          nb::arg("truncated_after_node") = std::vector<uint8_t>{});

    // NP-1 (RT1-D1-12): Direct contiguous float32 ndarray TreeSpark T>0 verifier (GIL-free C++20!)
    m.def("treespark_verify_batch_fp32_logits",
          [](nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> logits,
             double temperature,
             int32_t sparse_top_s,
             const std::vector<std::vector<int32_t>>& tree_token_ids,
             const std::vector<std::vector<int32_t>>& tree_parents,
             const std::vector<std::vector<uint8_t>>& is_spine_first,
             const std::vector<std::vector<uint8_t>>& is_graft_det,
             const std::vector<std::vector<std::vector<int32_t>>>& draft_ids,
             const std::vector<std::vector<std::vector<double>>>& draft_probs,
             const std::vector<std::vector<uint8_t>>& exact_flags,
             const std::vector<std::unordered_map<int32_t, std::vector<double>>>& dense_fallback_P,
             const std::vector<std::vector<double>>& u_draws,
             uint64_t seed) {
              const float* ptr = logits.data();
              const size_t rows = logits.shape(0);
              const size_t vocab = logits.shape(1);
              nb::gil_scoped_release release;
              return treespark_verify_batch_logits_fp32(
                  ptr, rows, vocab, temperature, sparse_top_s,
                  tree_token_ids, tree_parents, is_spine_first, is_graft_det,
                  draft_ids, draft_probs, exact_flags, dense_fallback_P, u_draws, seed);
          },
          nb::arg("logits"),
          nb::arg("temperature"),
          nb::arg("sparse_top_s") = 512,
          nb::arg("tree_token_ids"),
          nb::arg("tree_parents"),
          nb::arg("is_spine_first") = std::vector<std::vector<uint8_t>>{},
          nb::arg("is_graft_det") = std::vector<std::vector<uint8_t>>{},
          nb::arg("draft_ids"),
          nb::arg("draft_probs"),
          nb::arg("exact_flags") = std::vector<std::vector<uint8_t>>{},
          nb::arg("dense_fallback_P") = std::vector<std::unordered_map<int32_t, std::vector<double>>>{},
          nb::arg("u_draws") = std::vector<std::vector<double>>{},
          nb::arg("seed") = uint64_t{2026});

    // 2. SA + 8K Unified-OA SAM + Tenant Trie + SpinPool
    nb::class_<SAQueryResult>(m, "SAQueryResult")
        .def_ro("mlen", &SAQueryResult::mlen)
        .def_ro("l", &SAQueryResult::l)
        .def_ro("r", &SAQueryResult::r)
        .def_ro("cont_tok", &SAQueryResult::cont_tok)
        .def_ro("p_emp", &SAQueryResult::p_emp)
        .def_ro("draft_tokens", &SAQueryResult::draft_tokens);

    nb::class_<ReversedStaticSA>(m, "ReversedStaticSA")
        .def(nb::init<>())
        .def("build", [](ReversedStaticSA& self, const std::vector<int32_t>& fwd_tokens) {
            nb::gil_scoped_release release;
            self.build(fwd_tokens);
        }, nb::arg("fwd_tokens"))
        .def("clear", &ReversedStaticSA::clear)
        .def("query", [](const ReversedStaticSA& self, const std::vector<int32_t>& tail, int32_t max_d, int32_t max_cont) {
            return self.query(tail.data(), static_cast<int32_t>(tail.size()), max_d, max_cont);
        }, nb::arg("tail"), nb::arg("max_d") = 32, nb::arg("max_cont") = 16)
        .def_ro("length", &ReversedStaticSA::L);

    nb::class_<SAMQueryResult>(m, "SAMQueryResult")
        .def_ro("mlen", &SAMQueryResult::mlen)
        .def_ro("cont_tok", &SAMQueryResult::cont_tok)
        .def_ro("draft_tokens", &SAMQueryResult::draft_tokens);

    nb::class_<UnifiedOASAM>(m, "UnifiedOASAM")
        .def(nb::init<>())
        .def("reset_fast", &UnifiedOASAM::reset_fast)
        .def("swap_from", &UnifiedOASAM::swap_from, nb::arg("other"))
        .def("extend", &UnifiedOASAM::extend, nb::arg("tok"))
        .def("extend_many", [](UnifiedOASAM& self, const std::vector<int32_t>& toks) {
            for (int32_t t : toks) {
                self.extend(t);
            }
        }, nb::arg("toks"))
        .def("query_earlier", [](const UnifiedOASAM& self, const std::vector<int32_t>& tail, int32_t max_cont) {
            return self.query_earlier(tail.data(), static_cast<int32_t>(tail.size()), max_cont);
        }, nb::arg("tail"), nb::arg("max_cont") = 16)
        .def("poll_async_rebuild", &UnifiedOASAM::poll_async_rebuild)
        .def("async_rebuild_in_flight", &UnifiedOASAM::async_rebuild_in_flight)
        .def("async_rebuild_count", &UnifiedOASAM::async_rebuild_count)
        .def("footprint_bytes", &UnifiedOASAM::footprint_bytes)
        .def("num_tokens", &UnifiedOASAM::num_tokens)
        .def("num_states", &UnifiedOASAM::num_states);

    nb::class_<FlatCSRTrie>(m, "FlatCSRTrie")
        .def_ro("tok", &FlatCSRTrie::tok)
        .def_ro("next_tok", &FlatCSRTrie::next_tok)
        .def_ro("hits", &FlatCSRTrie::hits)
        .def_ro("first_child", &FlatCSRTrie::first_child)
        .def_ro("num_children", &FlatCSRTrie::num_children)
        .def_ro("edge_tok", &FlatCSRTrie::edge_tok)
        .def_ro("edge_dst", &FlatCSRTrie::edge_dst)
        .def_ro("max_depth", &FlatCSRTrie::max_depth)
        .def("footprint_bytes", &FlatCSRTrie::footprint_bytes);

    nb::class_<TenantPrefixTrie::TrieMatch>(m, "TrieMatch")
        .def_ro("mlen", &TenantPrefixTrie::TrieMatch::mlen)
        .def_ro("draft_tokens", &TenantPrefixTrie::TrieMatch::draft_tokens);

    nb::class_<TenantPrefixTrie>(m, "TenantPrefixTrie")
        .def(nb::init<int32_t, size_t, size_t>(),
             nb::arg("max_depth") = 32,
             nb::arg("max_nodes_per_tenant") = 65536,
             nb::arg("max_tenants") = kDefaultMaxTenants)
        .def("insert_sequence", &TenantPrefixTrie::insert_sequence, nb::arg("tenant_id"), nb::arg("tokens"))
        .def("query_suffix", [](const TenantPrefixTrie& self, const std::string& tenant_id, const std::vector<int32_t>& tail, int32_t max_cont) {
            return self.query_suffix(tenant_id, tail.data(), static_cast<int32_t>(tail.size()), max_cont);
        }, nb::arg("tenant_id"), nb::arg("tail"), nb::arg("max_cont") = 16)
        .def("build_flat_csr", &TenantPrefixTrie::build_flat_csr, nb::arg("tenant_id"))
        .def("evict_tenant", &TenantPrefixTrie::evict_tenant, nb::arg("tenant_id"))
        .def("clear_all", &TenantPrefixTrie::clear_all)
        .def("tenant_count", &TenantPrefixTrie::tenant_count)
        .def("max_tenants", &TenantPrefixTrie::max_tenants)
        .def("memory_bytes", &TenantPrefixTrie::memory_bytes);

    nb::class_<SASAMSlotResult>(m, "SASAMSlotResult")
        .def_ro("slot_id", &SASAMSlotResult::slot_id)
        .def_ro("mlen", &SASAMSlotResult::mlen)
        .def_ro("sa_range", &SASAMSlotResult::sa_range)
        .def_ro("p_emp", &SASAMSlotResult::p_emp)
        .def_ro("mode_a_triggered", &SASAMSlotResult::mode_a_triggered)
        .def_ro("widened", &SASAMSlotResult::widened)
        .def_ro("proposed_k", &SASAMSlotResult::proposed_k)
        .def_ro("proposed_r", &SASAMSlotResult::proposed_r)
        .def_ro("timed_out", &SASAMSlotResult::timed_out)
        .def_ro("update_dspark_ring", &SASAMSlotResult::update_dspark_ring)
        .def_ro("draft_tokens", &SASAMSlotResult::draft_tokens);

    nb::class_<MutableTailOASAM64>(m, "MutableTailOASAM64")
        .def(nb::init<>())
        .def("reset_fast", &MutableTailOASAM64::reset_fast)
        .def("extend", [](MutableTailOASAM64& self, int32_t tok) {
            if (tok >= 0) self.extend(static_cast<uint32_t>(tok));
        }, nb::arg("tok"))
        .def("extend_many", [](MutableTailOASAM64& self, const std::vector<int32_t>& toks) {
            for (int32_t t : toks) {
                if (t >= 0) self.extend(static_cast<uint32_t>(t));
            }
        }, nb::arg("toks"))
        .def("query_earlier", [](const MutableTailOASAM64& self, const std::vector<int32_t>& tail, int32_t max_cont) {
            return self.query_earlier(tail.data(), static_cast<int32_t>(tail.size()), max_cont);
        }, nb::arg("tail"), nb::arg("max_cont") = 63)
        .def("footprint_bytes", &MutableTailOASAM64::footprint_bytes)
        .def("num_tokens", &MutableTailOASAM64::num_tokens)
        .def("num_states", &MutableTailOASAM64::num_states);

    nb::class_<FrozenEpochSA256K>(m, "FrozenEpochSA256K")
        .def_static("build", [](uint64_t ep_id, const std::string& tid, const std::vector<int32_t>& fwd_with_halo, uint32_t halo_len) {
            std::vector<uint32_t> u32;
            u32.reserve(fwd_with_halo.size());
            std::transform(fwd_with_halo.begin(), fwd_with_halo.end(), std::back_inserter(u32),
                [](int32_t t) { return t >= 0 ? static_cast<uint32_t>(t) : 0u; });
            return FrozenEpochSA256K::build(ep_id, tid, u32, halo_len);
        }, nb::arg("epoch_id"), nb::arg("tenant_id"), nb::arg("fwd_with_halo"), nb::arg("halo_len") = kEpochHaloLen)
        .def("query", [](const FrozenEpochSA256K& self, const std::vector<int32_t>& tail, int32_t max_d, int32_t max_cont) {
            return self.query(tail.data(), static_cast<int32_t>(tail.size()), max_d, max_cont);
        }, nb::arg("tail"), nb::arg("max_d") = 256, nb::arg("max_cont") = 63)
        .def("exact_bytes", &FrozenEpochSA256K::exact_bytes)
        .def_ro("epoch_id", &FrozenEpochSA256K::epoch_id)
        .def_ro("tenant_id", &FrozenEpochSA256K::tenant_id)
        .def_ro("payload_len", &FrozenEpochSA256K::payload_len)
        .def_ro("halo_len", &FrozenEpochSA256K::halo_len)
        .def_ro("build_ms", &FrozenEpochSA256K::build_ms);

    nb::class_<ChunkedSAMStats>(m, "ChunkedSAMStats")
        .def_ro("cap_bytes", &ChunkedSAMStats::cap_bytes)
        .def_ro("active_kv_slabs", &ChunkedSAMStats::active_kv_slabs)
        .def_ro("mutable_bytes", &ChunkedSAMStats::mutable_bytes)
        .def_ro("frozen_bytes", &ChunkedSAMStats::frozen_bytes)
        .def_ro("total_bytes", &ChunkedSAMStats::total_bytes)
        .def_ro("max_total_bytes_seen", &ChunkedSAMStats::max_total_bytes_seen)
        .def_ro("tenant_count", &ChunkedSAMStats::tenant_count)
        .def_ro("frozen_epoch_count", &ChunkedSAMStats::frozen_epoch_count)
        .def_ro("total_evictions", &ChunkedSAMStats::total_evictions)
        .def_ro("pending_async_builds", &ChunkedSAMStats::pending_async_builds)
        .def_ro("last_sais_build_ms", &ChunkedSAMStats::last_sais_build_ms)
        .def_ro("last_evict_us", &ChunkedSAMStats::last_evict_us)
        .def_ro("epoch_payload_tokens", &ChunkedSAMStats::epoch_payload_tokens)
        .def_ro("halo_tokens", &ChunkedSAMStats::halo_tokens);

    nb::class_<ChunkedEpochSAMManager>(m, "ChunkedEpochSAMManager")
        .def(nb::init<uint32_t, uint32_t, uint32_t>(),
             nb::arg("active_kv_slabs") = 4u,
             nb::arg("epoch_payload_tokens") = kEpoch256KPayload,
             nb::arg("halo_tokens") = kEpochHaloLen)
        .def("set_active_kv_slabs", &ChunkedEpochSAMManager::set_active_kv_slabs, nb::arg("active_kv_slabs"))
        .def("set_global_cap_bytes", &ChunkedEpochSAMManager::set_global_cap_bytes, nb::arg("cap_bytes"))
        .def("ingest_tokens", &ChunkedEpochSAMManager::ingest_tokens,
             nb::arg("tenant_id"), nb::arg("tokens"), nb::arg("async_build") = true)
        .def("query", [](ChunkedEpochSAMManager& self, const std::string& tenant_id, const std::vector<int32_t>& tail, int32_t max_cont) {
            return self.query(tenant_id, tail.data(), static_cast<int32_t>(tail.size()), max_cont);
        }, nb::arg("tenant_id"), nb::arg("tail"), nb::arg("max_cont") = 63)
        .def("evict_for_pressure", &ChunkedEpochSAMManager::evict_for_pressure, nb::arg("target_free_bytes"))
        .def("evict_oldest_epoch", &ChunkedEpochSAMManager::evict_oldest_epoch)
        .def("evict_tenant", &ChunkedEpochSAMManager::evict_tenant, nb::arg("tenant_id"))
        .def("clear_all", &ChunkedEpochSAMManager::clear_all)
        .def("wait_async_builds", &ChunkedEpochSAMManager::wait_async_builds)
        .def("stats", &ChunkedEpochSAMManager::stats);

    nb::class_<SASAMSpinPool>(m, "SASAMSpinPool")
        .def(nb::init<int32_t, int32_t, size_t>(),
             nb::arg("max_slots") = 32,
             nb::arg("max_threads") = kDefaultSasamMaxThreads,
             nb::arg("max_tenants") = kDefaultMaxTenants)
        .def("set_slot_prompt", &SASAMSpinPool::set_slot_prompt,
             nb::arg("slot_id"), nb::arg("tenant_id"), nb::arg("prompt_tokens"))
        .def("submit_slot_prompt_async",
             [](SASAMSpinPool& self,
                int32_t slot_id,
                const std::string& tenant_id,
                nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> arr) {
                 self.submit_slot_prompt_async(slot_id, tenant_id, arr.data(), arr.shape(0));
             },
             nb::arg("slot_id"), nb::arg("tenant_id"), nb::arg("prompt_tokens"))
        .def("drain_pending_publishes", &SASAMSpinPool::drain_pending_publishes)
        .def("clear_slot", &SASAMSpinPool::clear_slot, nb::arg("slot_id"))
        .def("evict_tenant", &SASAMSpinPool::evict_tenant, nb::arg("tenant_id"))
        .def("observe_slot_outcome", &SASAMSpinPool::observe_slot_outcome,
             nb::arg("slot_id"), nb::arg("drafted_k"), nb::arg("accepted_k"), nb::arg("was_mode_a"))
        .def("observe_gpu_step_duration_us", &SASAMSpinPool::observe_gpu_step_duration_us,
             nb::arg("duration_us"))
        .def("gpu_step_sigma_us", &SASAMSpinPool::gpu_step_sigma_us)
        .def("should_pre_wake", &SASAMSpinPool::should_pre_wake)
        .def("pre_wake_workers", &SASAMSpinPool::pre_wake_workers, nb::arg("desired_threads"))
        .def("pre_wake", &SASAMSpinPool::pre_wake, nb::arg("active_workers") = 0)
        .def("ema_slot_us", &SASAMSpinPool::ema_slot_us)
        .def("inline_batch_count", &SASAMSpinPool::inline_batch_count)
        .def("parallel_batch_count", &SASAMSpinPool::parallel_batch_count)
        .def("last_effective_threads", &SASAMSpinPool::last_effective_threads)
        .def("step_batch", [](SASAMSpinPool& self,
                              const std::vector<int32_t>& slot_ids,
                              const std::vector<std::vector<int32_t>>& new_tokens,
                              const std::vector<std::vector<int32_t>>& tails,
                              const std::vector<int32_t>& base_r,
                              int32_t deadline_us,
                              const std::vector<std::string>& request_uids,
                              const std::vector<double>& slot_alphas,
                              const std::vector<double>& trim_deficits,
                              bool apply_waterfill_trim) {
            nb::gil_scoped_release release;
            return self.step_batch(
                slot_ids, new_tokens, tails, base_r, deadline_us,
                request_uids, slot_alphas, trim_deficits, apply_waterfill_trim);
        },
             nb::arg("slot_ids"),
             nb::arg("new_tokens"),
             nb::arg("tails"),
             nb::arg("base_r") = std::vector<int32_t>{},
             nb::arg("deadline_us") = kDefaultSasamDeadlineUs,
             nb::arg("request_uids") = std::vector<std::string>{},
             nb::arg("slot_alphas") = std::vector<double>{},
             nb::arg("trim_deficits") = std::vector<double>{},
             nb::arg("apply_waterfill_trim") = true)
        .def("sam_slot_footprint_bytes", &SASAMSpinPool::sam_slot_footprint_bytes)
        .def("tenant_count", &SASAMSpinPool::tenant_count)
        .def("max_tenants", &SASAMSpinPool::max_tenants)
        .def("trie_memory_bytes", &SASAMSpinPool::trie_memory_bytes)
        .def("pending_publish_count", &SASAMSpinPool::pending_publish_count)
        .def("sa_artifact_free_slots", &SASAMSpinPool::sa_artifact_free_slots)
        .def("sa_artifact_slab_capacity", &SASAMSpinPool::sa_artifact_slab_capacity)
        .def("max_threads", &SASAMSpinPool::max_threads)
        .def("active_worker_cap", &SASAMSpinPool::active_worker_cap)
        .def("parked_worker_count", &SASAMSpinPool::parked_worker_count)
        .def("parked_worker_count_in_subset", &SASAMSpinPool::parked_worker_count_in_subset,
             nb::arg("eff_threads"))
        .def("completed_epochs", &SASAMSpinPool::completed_epochs)
        .def("set_active_kv_slabs", &SASAMSpinPool::set_active_kv_slabs, nb::arg("active_kv_slabs"))
        .def("set_sam_global_cap_bytes", &SASAMSpinPool::set_sam_global_cap_bytes, nb::arg("cap_bytes"))
        .def("evict_sam_for_pressure", &SASAMSpinPool::evict_sam_for_pressure, nb::arg("target_free_bytes"))
        .def("wait_sam_async_builds", &SASAMSpinPool::wait_sam_async_builds)
        .def("chunked_sam_stats", &SASAMSpinPool::chunked_sam_stats);

    // 3. NP-8: HierPlatt + 40-Cell 2D-RLS + Renewal-Reward Dinkelbach + SignedContinuousDRR
    nb::class_<HierPlattStats>(m, "HierPlattStats")
        .def_ro("a_global", &HierPlattStats::a_global)
        .def_ro("b_global", &HierPlattStats::b_global)
        .def_ro("da", &HierPlattStats::da)
        .def_ro("db", &HierPlattStats::db)
        .def_ro("n_eff", &HierPlattStats::n_eff)
        .def_ro("rolling_abs_err", &HierPlattStats::rolling_abs_err)
        .def_ro("ops_ece_ewma", &HierPlattStats::ops_ece_ewma)
        .def_ro("obs_count", &HierPlattStats::obs_count)
        .def_ro("regime_shift_boost", &HierPlattStats::regime_shift_boost)
        .def_ro("ece_fallback_active", &HierPlattStats::ece_fallback_active);

    nb::class_<TempSplitOnlinePlatt>(m, "TempSplitOnlinePlatt")
        .def(nb::init<>())
        .def("calibrate", &TempSplitOnlinePlatt::calibrate,
             nb::arg("raw_conf"), nb::arg("is_stochastic"), nb::arg("depth") = 0)
        .def("update", &TempSplitOnlinePlatt::update,
             nb::arg("raw_conf"), nb::arg("accepted"), nb::arg("is_stochastic"),
             nb::arg("lr") = 0.05, nb::arg("depth") = 0)
        .def("params", &TempSplitOnlinePlatt::params, nb::arg("is_stochastic"))
        .def("depth_params", &TempSplitOnlinePlatt::depth_params,
             nb::arg("is_stochastic"), nb::arg("depth") = 0)
        .def("set_params", &TempSplitOnlinePlatt::set_params, nb::arg("is_stochastic"), nb::arg("a"), nb::arg("b"))
        .def("reset", &TempSplitOnlinePlatt::reset, nb::arg("is_stochastic"))
        .def("reset_all", &TempSplitOnlinePlatt::reset_all)
        .def("is_ece_fallback_active", &TempSplitOnlinePlatt::is_ece_fallback_active, nb::arg("is_stochastic"))
        .def("is_regime_shift_boost_active", &TempSplitOnlinePlatt::is_regime_shift_boost_active, nb::arg("is_stochastic"))
        .def("ops_ece", &TempSplitOnlinePlatt::ops_ece, nb::arg("is_stochastic"))
        .def("rolling_abs_err", &TempSplitOnlinePlatt::rolling_abs_err, nb::arg("is_stochastic"))
        .def("stats", &TempSplitOnlinePlatt::stats, nb::arg("is_stochastic"))
        .def("fit_binned", &TempSplitOnlinePlatt::fit_binned,
             nb::arg("mean_raw"), nb::arg("emp_acc"), nb::arg("weights"), nb::arg("is_stochastic"))
        .def("compute_ece", &TempSplitOnlinePlatt::compute_ece,
             nb::arg("mean_raw"), nb::arg("emp_acc"), nb::arg("weights"), nb::arg("is_stochastic"));

    nb::class_<Rls2DCellSnapshot>(m, "Rls2DCellSnapshot")
        .def_ro("alpha_r1", &Rls2DCellSnapshot::alpha_r1)
        .def_ro("alpha", &Rls2DCellSnapshot::alpha)
        .def_ro("beta", &Rls2DCellSnapshot::beta)
        .def_ro("trace_p", &Rls2DCellSnapshot::trace_p)
        .def_ro("rel_err_ewma", &Rls2DCellSnapshot::rel_err_ewma)
        .def_ro("obs_count", &Rls2DCellSnapshot::obs_count)
        .def_ro("r_knot", &Rls2DCellSnapshot::r_knot)
        .def_ro("n_knot", &Rls2DCellSnapshot::n_knot);

    nb::class_<KKTPlanResult>(m, "KKTPlanResult")
        .def_ro("r_per_req", &KKTPlanResult::r_per_req)
        .def_ro("use_fixed_m_swap", &KKTPlanResult::use_fixed_m_swap)
        .def_ro("m_total", &KKTPlanResult::m_total)
        .def_ro("r_cap", &KKTPlanResult::r_cap)
        .def_ro("max_k", &KKTPlanResult::max_k)
        .def_ro("k0_bypass", &KKTPlanResult::k0_bypass)
        .def_ro("update_dspark_ring", &KKTPlanResult::update_dspark_ring)
        .def_ro("used_static_k_fallback", &KKTPlanResult::used_static_k_fallback)
        .def_ro("expected_tps", &KKTPlanResult::expected_tps)
        .def_ro("expected_tokens", &KKTPlanResult::expected_tokens)
        .def_ro("dinkelbach_obj", &KKTPlanResult::dinkelbach_obj)
        .def_ro("lambda_hat", &KKTPlanResult::lambda_hat)
        .def_ro("predicted_cycle_ms", &KKTPlanResult::predicted_cycle_ms)
        .def_ro("predicted_cycle_ms_r6", &KKTPlanResult::predicted_cycle_ms_r6)
        .def_ro("predicted_low_p_itl_ms", &KKTPlanResult::predicted_low_p_itl_ms)
        .def_ro("slo_clamped", &KKTPlanResult::slo_clamped);

    nb::class_<AdaptiveSpecController>(m, "AdaptiveSpecController")
        .def(nb::init<int32_t, int32_t, int32_t>(),
             nb::arg("r_max") = kDefaultRMax,
             nb::arg("k0_hysteresis_cycles") = kDefaultK0HysteresisLowEce,
             nb::arg("k0_probe_interval") = kDefaultK0ProbeInterval)
        .def("platt", [](AdaptiveSpecController& self) -> TempSplitOnlinePlatt& { return self.platt(); },
             nb::rv_policy::reference_internal)
        .def_static("is_m_tile_snap", &AdaptiveSpecController::is_m_tile_snap,
                    nb::arg("m"), nb::arg("b_times_rcap"))
        .def_static("decode_r1_ms", &AdaptiveSpecController::decode_r1_ms, nb::arg("batch_size"))
        .def_static("decode_r1_ms_2d", &AdaptiveSpecController::decode_r1_ms_2d,
                    nb::arg("batch_size"), nb::arg("ctx_len"))
        .def_static("verify_ms_post_o3b", &AdaptiveSpecController::verify_ms_post_o3b, nb::arg("m_total"))
        .def_static("batch_bin_index", &AdaptiveSpecController::batch_bin_index, nb::arg("batch_size"))
        .def_static("ctx_bin_index", &AdaptiveSpecController::ctx_bin_index, nb::arg("ctx_len"))
        .def_static("rls_lut_bytes", &AdaptiveSpecController::rls_lut_bytes)
        .def("predict_r1_ms", &AdaptiveSpecController::predict_r1_ms,
             nb::arg("batch_size"), nb::arg("ctx_len") = 0)
        .def("predict_verify_ms", &AdaptiveSpecController::predict_verify_ms,
             nb::arg("batch_size"), nb::arg("m_total"), nb::arg("ctx_len") = 0)
        .def_static("verify_ms_2d", &AdaptiveSpecController::verify_ms_2d,
                    nb::arg("m_total"), nb::arg("ctx_len"))
        .def_static("draft_q4_ms", &AdaptiveSpecController::draft_q4_ms,
                    nb::arg("batch_size"), nb::arg("k_depth"),
                    nb::arg("is_stochastic") = false,
                    nb::arg("has_sampling_filters") = false)
        .def("observe_verify_ms", &AdaptiveSpecController::observe_verify_ms,
             nb::arg("m_total"), nb::arg("is_k0"), nb::arg("elapsed_ms"))
        .def("observe_verify_ms_2d", &AdaptiveSpecController::observe_verify_ms_2d,
             nb::arg("batch_size"), nb::arg("m_total"), nb::arg("ctx_len"),
             nb::arg("is_k0"), nb::arg("elapsed_ms"))
        .def("observe_cycle_reward", &AdaptiveSpecController::observe_cycle_reward,
             nb::arg("realized_tokens"), nb::arg("cycle_ms"),
             nb::arg("batch_size"), nb::arg("ctx_len") = 0)
        .def("bump_lut_epoch", &AdaptiveSpecController::bump_lut_epoch)
        .def("set_lut_epoch", &AdaptiveSpecController::set_lut_epoch, nb::arg("lut_epoch"))
        .def("lut_epoch", &AdaptiveSpecController::lut_epoch)
        .def_static("b_bin_index", &AdaptiveSpecController::b_bin_index, nb::arg("batch_size"))
        .def_static("e_lut_baseline", &AdaptiveSpecController::e_lut_baseline,
                    nb::arg("batch_size"), nb::arg("m_total"))
        .def("delta_cliff_ms", &AdaptiveSpecController::delta_cliff_ms, nb::arg("m_total"))
        .def("cliffs_verified", &AdaptiveSpecController::cliffs_verified)
        .def("set_verified_hero_cliffs", &AdaptiveSpecController::set_verified_hero_cliffs,
             nb::arg("cliffs"), nb::arg("p_values"))
        .def("clear_verified_hero_cliffs", &AdaptiveSpecController::clear_verified_hero_cliffs)
        .def("predict_coupled_ms", &AdaptiveSpecController::predict_coupled_ms,
             nb::arg("batch_size"),
             nb::arg("m_total"),
             nb::arg("max_ctx"),
             nb::arg("e_t"),
             nb::arg("e_lut") = -1.0)
        .def("observe_coupled", &AdaptiveSpecController::observe_coupled,
             nb::arg("batch_size"),
             nb::arg("m_total"),
             nb::arg("max_ctx"),
             nb::arg("e_t"),
             nb::arg("elapsed_ms"),
             nb::arg("sigma_eta") = 0.0,
             nb::arg("lut_epoch") = uint64_t{0},
             nb::arg("e_lut") = -1.0)
        .def("rls_grid_bytes", &AdaptiveSpecController::rls_grid_bytes)
        .def("moe_ce_hat", [](const AdaptiveSpecController& self) {
            return self.moe_rls().ce_hat();
        })
        .def("moe_beta_hat", [](const AdaptiveSpecController& self) {
            return self.moe_rls().beta_hat();
        })
        .def("moe_used_eiv_fallback", [](const AdaptiveSpecController& self) {
            return self.moe_rls().used_eiv_fallback();
        })
        .def("rls_cell_state", [](const AdaptiveSpecController& self, size_t b_bin, size_t ctx_bin) {
            const auto& c = self.rls_cell(b_bin, ctx_bin);
            std::vector<double> knots(c.r_knot.begin(), c.r_knot.end());
            return std::make_pair(
                std::make_pair(c.alpha, c.beta),
                std::make_pair(c.updates, std::move(knots)));
        }, nb::arg("b_bin"), nb::arg("ctx_bin"))
        .def("r1_ema_scale", &AdaptiveSpecController::r1_ema_scale)
        .def("verify_ema_scale", &AdaptiveSpecController::verify_ema_scale)
        .def("lambda_hat", &AdaptiveSpecController::lambda_hat)
        .def("lambda_hat_for_batch", &AdaptiveSpecController::lambda_hat_for_batch, nb::arg("batch_size"))
        .def("rls_gamma", &AdaptiveSpecController::rls_gamma)
        .def("set_rls_gamma", &AdaptiveSpecController::set_rls_gamma, nb::arg("gamma"))
        .def("cusum_shift_active", &AdaptiveSpecController::cusum_shift_active)
        .def("cusum_shift_active_for_batch", &AdaptiveSpecController::cusum_shift_active_for_batch, nb::arg("batch_size"))
        .def("rls_cell_snapshot", &AdaptiveSpecController::rls_cell_snapshot,
             nb::arg("batch_size"), nb::arg("ctx_len") = 0)
        .def("reset_ema", &AdaptiveSpecController::reset_ema)
        .def("plan_batch", &AdaptiveSpecController::plan_batch,
             nb::arg("alphas"),
             nb::arg("is_stochastic") = false,
             nb::arg("use_m_tile_snap") = true,
             nb::arg("r_max_override") = 0,
             nb::arg("ctx_len") = 0,
             nb::arg("allow_fixed_m_swap") = false)
        .def("plan_batch_2d", &AdaptiveSpecController::plan_batch_2d,
             nb::arg("alphas"),
             nb::arg("ctx_len"),
             nb::arg("mode_a_eligible") = std::vector<uint8_t>{},
             nb::arg("is_stochastic") = false,
             nb::arg("has_sampling_filters") = false,
             nb::arg("use_m_tile_snap") = true,
             nb::arg("cycle_ms_slo_ratio") = kDefaultCycleMsSloRatio,
             nb::arg("low_p_itl_cap_ms") = 0.0,
             nb::arg("low_p_itl_slo_ratio") = kDefaultLowPItlSloRatio)
        .def("plan_from_confs", &AdaptiveSpecController::plan_from_confs,
             nb::arg("per_req_raw_confs"),
             nb::arg("is_stochastic") = false,
             nb::arg("use_m_tile_snap") = true,
             nb::arg("r_max_override") = 0,
             nb::arg("ctx_len") = 0,
             nb::arg("allow_fixed_m_swap") = false)
        .def("plan_from_depth_probs", &AdaptiveSpecController::plan_from_depth_probs,
             nb::arg("per_req_depth_probs"),
             nb::arg("is_stochastic") = false,
             nb::arg("use_m_tile_snap") = true,
             nb::arg("r_max_override") = 0,
             nb::arg("ctx_len") = 0,
             nb::arg("allow_fixed_m_swap") = false)
        .def("k0_streak", &AdaptiveSpecController::k0_streak)
        .def("k0_bypass_cycles", &AdaptiveSpecController::k0_bypass_cycles)
        .def("k0_hysteresis_cycles", &AdaptiveSpecController::k0_hysteresis_cycles)
        .def("k0_probe_interval", &AdaptiveSpecController::k0_probe_interval)
        .def("reset_hysteresis", &AdaptiveSpecController::reset_hysteresis);

    nb::class_<SymmetricSignedDRR>(m, "SymmetricSignedDRR")
        .def(nb::init<double, double, double, double, double>(),
             nb::arg("decode_share_target") = 1.0 / 3.0,
             nb::arg("t_max_prefill_wait_ms") = 1500.0,
             nb::arg("q_b_ms") = 220.0,
             nb::arg("itl_slo_ms") = 100.0,
             nb::arg("rescale_ratio_threshold") = 1.5)
        .def("should_run_prefill", &SymmetricSignedDRR::should_run_prefill,
             nb::arg("prefill_wait_ms") = 0.0,
             nb::arg("decode_wait_ms") = 0.0,
             nb::arg("contended") = true)
        .def("on_prefill_chunk", &SymmetricSignedDRR::on_prefill_chunk,
             nb::arg("chunk_ms"),
             nb::arg("contended") = true,
             nb::arg("vetoed") = false)
        .def("on_decode_step", &SymmetricSignedDRR::on_decode_step,
             nb::arg("decode_ms"),
             nb::arg("contended") = true,
             nb::arg("vetoed") = false)
        .def("on_hybrid_step", &SymmetricSignedDRR::on_hybrid_step,
             nb::arg("t_gpu_ms"),
             nb::arg("t_dec_hat_ms"),
             nb::arg("contended") = true,
             nb::arg("vetoed") = false)
        .def("set_decode_share_target", &SymmetricSignedDRR::set_decode_share_target,
             nb::arg("new_target"))
        .def("reset", &SymmetricSignedDRR::reset)
        .def("pf_credit_ms", &SymmetricSignedDRR::pf_credit_ms)
        .def("total_prefill_ms", &SymmetricSignedDRR::total_prefill_ms)
        .def("total_decode_ms", &SymmetricSignedDRR::total_decode_ms)
        .def("realized_decode_share", &SymmetricSignedDRR::realized_decode_share)
        .def("decode_share_target", &SymmetricSignedDRR::decode_share_target)
        .def("t_max_prefill_wait_ms", &SymmetricSignedDRR::t_max_prefill_wait_ms)
        .def("q_b_ms", &SymmetricSignedDRR::q_b_ms)
        .def("itl_slo_ms", &SymmetricSignedDRR::itl_slo_ms)
        .def("c_max_ms", &SymmetricSignedDRR::c_max_ms)
        .def("clips", &SymmetricSignedDRR::clips)
        .def("rescale_events", &SymmetricSignedDRR::rescale_events)
        .def("share_clamped_by_itl_slo", &SymmetricSignedDRR::share_clamped_by_itl_slo,
             nb::arg("t_cyc_ms"));

    nb::class_<SignedContinuousDRR>(m, "SignedContinuousDRR")
        .def(nb::init<double, double, double>(),
             nb::arg("decode_share_target") = 1.0 / 3.0,
             nb::arg("t_max_prefill_wait_ms") = 1500.0,
             nb::arg("q_b_ms") = 220.0)
        .def("should_run_prefill", &SignedContinuousDRR::should_run_prefill,
             nb::arg("prefill_wait_ms") = 0.0,
             nb::arg("decode_wait_ms") = 0.0,
             nb::arg("contended") = true)
        .def("on_prefill_chunk", &SignedContinuousDRR::on_prefill_chunk,
             nb::arg("chunk_ms"),
             nb::arg("contended") = true)
        .def("on_decode_step", &SignedContinuousDRR::on_decode_step,
             nb::arg("decode_ms"),
             nb::arg("contended") = true)
        .def("on_hybrid_step", &SignedContinuousDRR::on_hybrid_step,
             nb::arg("t_gpu_ms"),
             nb::arg("t_dec_hat_ms"),
             nb::arg("contended") = true)
        .def("reset", &SignedContinuousDRR::reset)
        .def("pf_credit_ms", &SignedContinuousDRR::pf_credit_ms)
        .def("total_prefill_ms", &SignedContinuousDRR::total_prefill_ms)
        .def("total_decode_ms", &SignedContinuousDRR::total_decode_ms)
        .def("realized_decode_share", &SignedContinuousDRR::realized_decode_share)
        .def("decode_share_target", &SignedContinuousDRR::decode_share_target)
        .def("t_max_prefill_wait_ms", &SignedContinuousDRR::t_max_prefill_wait_ms)
        .def("q_b_ms", &SignedContinuousDRR::q_b_ms)
        .def("c_max_ms", &SignedContinuousDRR::c_max_ms)
        .def("clips", &SignedContinuousDRR::clips);

    // 4. UP7-P4 / RT2-D3-06: Exact Double-Double lse_dd TreeSpark fallback & batched plan+feedback
    nb::class_<DoubleDouble>(m, "DoubleDouble")
        .def_ro("hi", &DoubleDouble::hi)
        .def_ro("lo", &DoubleDouble::lo)
        .def("value", &DoubleDouble::value);

    nb::class_<TreeSparkLseDdSampleResult>(m, "TreeSparkLseDdSampleResult")
        .def_ro("token", &TreeSparkLseDdSampleResult::token)
        .def_ro("z_mass", &TreeSparkLseDdSampleResult::z_mass)
        .def_ro("lse_hi", &TreeSparkLseDdSampleResult::lse_hi)
        .def_ro("lse_lo", &TreeSparkLseDdSampleResult::lse_lo)
        .def_ro("used_dense_fallback", &TreeSparkLseDdSampleResult::used_dense_fallback);

    m.def("compute_unshifted_lse_dd", [](const std::vector<float>& logits, double inv_temp) {
        return compute_unshifted_lse_dd(logits.data(), logits.size(), inv_temp);
    }, nb::arg("logits"), nb::arg("inv_temp"));

    m.def("treespark_hsd_verify_row_lse_dd", [](
        const std::vector<float>& tgt_logits,
        const std::vector<float>& drf_logits,
        double inv_temp,
        double u_draw,
        double w_d,
        const std::vector<int32_t>& excl_tokens) {
        return treespark_hsd_verify_row_lse_dd(
            tgt_logits.data(),
            drf_logits.empty() ? nullptr : drf_logits.data(),
            tgt_logits.size(),
            inv_temp,
            u_draw,
            w_d,
            excl_tokens.empty() ? nullptr : excl_tokens.data(),
            excl_tokens.size());
    },
    nb::arg("tgt_logits"),
    nb::arg("drf_logits") = std::vector<float>{},
    nb::arg("inv_temp"),
    nb::arg("u_draw"),
    nb::arg("w_d") = 1.0,
    nb::arg("excl_tokens") = std::vector<int32_t>{});

    m.def("step_plan_and_feedback", &step_plan_and_feedback,
          nb::arg("controller"),
          nb::arg("obs_raw_confs"),
          nb::arg("obs_accepted"),
          nb::arg("obs_proposed"),
          nb::arg("obs_is_stochastic"),
          nb::arg("next_per_req_raw_confs"),
          nb::arg("next_is_stochastic"),
          nb::arg("use_m_tile_snap") = true,
          nb::arg("r_max_override") = 0);

    // 5. UP5-P3 Zero-Alloc Dfly2TreeBuilder + RelLog AO-GBV + Compact Verifier
    dfly2::bind_up5_dfly2_tree_builder(m);
}
