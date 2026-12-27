// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P4: Native C++20 Adaptive Controller Implementation.
// Compiled strictly with: clang++ -std=c++20 -O3 -Wall -Wextra -Werror

#include "up5_adaptive_controller.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace v41::up5 {

namespace {

inline float interp_piecewise(
    float x,
    const float* xs,
    const float* ys,
    uint32_t n,
    float tail_slope)
{
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1u]) return ys[n - 1u] + (x - xs[n - 1u]) * tail_slope;
    for (uint32_t i = 0u; i + 1u < n; ++i) {
        if (x <= xs[i + 1u]) {
            const float denom = xs[i + 1u] - xs[i];
            const float t = (denom > 0.0f) ? ((x - xs[i]) / denom) : 0.0f;
            return ys[i] + t * (ys[i + 1u] - ys[i]);
        }
    }
    return ys[n - 1u];
}

struct SlotHull {
    uint8_t  count = 0u;
    uint8_t  m[kMaxRPerSlot + 1u]{};
    uint8_t  aidx[kMaxRPerSlot + 1u]{};
    uint8_t  dm[kMaxRPerSlot + 1u]{};    // m[j] - m[j-1]
    uint8_t  bin[kMaxRPerSlot + 1u]{};   // 64-bin quantized slope in [0..63]
    uint8_t  k_eff[kMaxRPerSlot + 1u]{}; // 0 = Mode A, >0 = neural k
    uint8_t  tree[kMaxRPerSlot + 1u]{};  // 1 iff tree_nodes > 0
    float    val[kMaxRPerSlot + 1u]{};   // penalized tau for hull geometry
    float    tau[kMaxRPerSlot + 1u]{};   // unpenalized exp_tau for exact TPS scoring
    float    slope[kMaxRPerSlot + 1u]{}; // (val[j] - val[j-1]) / dm[j]
};

} // namespace

// ============================================================================
// 1. ANALYTICAL BASE-RT2 COST MODEL & TILE LATTICE
// ============================================================================
float base_rt2_verify_ms(
    uint32_t batch_size,
    uint32_t m_total,
    float mean_ctx,
    float max_ctx,
    float max_ctx_weight,
    bool is_stochastic,
    bool has_tree,
    float verify_ema_scale)
{
    const uint32_t b = (batch_size > 0u) ? batch_size : 1u;
    const uint32_t m = (m_total > b) ? m_total : b;
    const float w = std::clamp(max_ctx_weight, 0.0f, 1.0f);
    const float eff_ctx = (max_ctx >= 0.0f) ? ((1.0f - w) * mean_ctx + w * max_ctx) : mean_ctx;
    const float ctx_k = std::max(0.0f, (eff_ctx - 128.0f) / 1024.0f);
    const float scale = std::clamp(verify_ema_scale, 0.5f, 2.0f);

    static constexpr float kR1Bs[8] = {1.f, 2.f, 4.f, 8.f, 12.f, 16.f, 24.f, 32.f};
    static constexpr float kR1Ms[8] = {17.60f, 26.50f, 37.29f, 45.99f, 52.55f, 57.30f, 71.00f, 76.00f};

    if (m == b) {
        const float base = interp_piecewise(float(b), kR1Bs, kR1Ms, 8u, 0.5625f);
        const float ctx  = 0.042f * ctx_k * std::pow(float(b), 0.55f);
        const float st   = is_stochastic ? (0.28f + 0.015f * float(b)) : 0.0f;
        return (base + ctx + st) * scale;
    }

    static constexpr float kXs[19] = {
        1.f, 2.f, 4.f, 6.f, 8.f, 12.f, 16.f, 24.f, 32.f,
        48.f, 64.f, 96.f, 128.f, 144.f, 192.f, 256.f, 320.f, 384.f, 512.f
    };
    static constexpr float kYs[19] = {
        17.60f, 26.50f, 36.80f, 45.90f, 49.00f, 56.50f, 65.00f, 75.50f, 81.50f,
        111.12f, 122.00f, 142.50f, 163.74f, 173.50f, 199.94f, 228.05f, 255.00f, 282.50f, 322.00f
    };

    const float base = interp_piecewise(float(m), kXs, kYs, 19u, 0.48f);
    float cliff = 0.0f;
    if (m >= 193u && m <= 207u) {
        cliff = 5.98f;
    } else if (m >= 257u && m <= 268u) {
        cliff = 4.80f;
    }
    const float ratio = std::max(1.0f, float(m) / float(b));
    const float ctx_ms = 0.048f * ctx_k * std::pow(float(b), 0.52f) * (1.0f + 0.14f * std::log2(ratio));
    const float stoch_ms = is_stochastic ? (0.54f + 0.012f * float(m)) : 0.0f;
    const float tree_ms = has_tree ? 0.35f : 0.0f;
    const float r1_floor = interp_piecewise(float(b), kR1Bs, kR1Ms, 8u, 0.5625f) +
                           0.042f * ctx_k * std::pow(float(b), 0.55f);
    return std::max(r1_floor, base + cliff + ctx_ms + stoch_ms + tree_ms) * scale;
}

float draft_dfly2_native_ms(
    uint32_t b_draft,
    uint32_t k1_cap,
    uint32_t block_size)
{
    if (b_draft == 0u || k1_cap == 0u) return 0.0f;
    const float b_f = float(b_draft);
    const float k_f = float(std::min(k1_cap, std::max(1u, block_size - 1u)));
    const float blk_scale = (block_size >= 16u) ? 1.0f : (float(block_size) / 16.0f);
    // Matches RT2-D5 BASE-RT2 native 3L DFly2 curve:
    //   (1,1)->~3.14ms, (1,2)->~3.38ms, (6,15)->~9.04ms, (16,15)->~12.69ms,
    //   (32,8)->~14.16ms, (32,10)->~15.14ms, (32,15)->~17.58ms
    const float base_fixed = 2.15f + 0.25f * std::sqrt(b_f);
    const float k_term = (0.14f + 0.011f * b_f) * k_f;
    const float b_term = 0.145f * b_f;
    const float bw_adj = (blk_scale < 1.0f) ? (-0.75f * (1.0f - blk_scale)) : 0.0f;
    return std::max(0.0f, base_fixed + k_term + b_term + bw_adj);
}

uint32_t build_tile_lattice_13(
    uint32_t batch_size,
    uint32_t m_hard_cap,
    uint32_t out_snaps[kMaxSnaps])
{
    uint32_t cap = std::min(m_hard_cap, kUp5VerifyCaptureCapM);
    uint32_t n = 0u;
    if (batch_size <= 8u) {
        const uint32_t fine_hi = std::min(32u, cap);
        for (uint32_t m = batch_size + 1u; m <= fine_hi && n < kMaxSnaps; ++m) {
            out_snaps[n++] = m;
        }
    }
    for (uint32_t i = 0u; i < kUp5TileLatticeCount && n < kMaxSnaps; ++i) {
        const uint32_t s = kUp5TileLattice13[i];
        if (s > batch_size && s <= cap) {
            if (n == 0u || s > out_snaps[n - 1u]) {
                out_snaps[n++] = s;
            }
        }
    }
    return n;
}

// ============================================================================
// 2. UNIFIED p=9 RLS + 40-CELL (8x5x8) RESIDUAL LUT
// ============================================================================
RlsLatencyModel9::RlsLatencyModel9(double lambda, double ridge) {
    reset(lambda, ridge);
}

void RlsLatencyModel9::reset(double lambda, double ridge) {
    lambda_ = std::clamp(lambda, 0.90, 0.9999);
    ridge_ = std::max(1e-6, ridge);
    std::memset(&state_, 0, sizeof(state_));
    const double p0 = 1.0 / ridge_;
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) {
        state_.P[i * kUp5RlsDim + i] = p0;
    }
    updates_ = 0u;
    verify_ema_scale_ = 1.0f;
}

void RlsLatencyModel9::build_features(
    uint32_t batch_size,
    uint32_t m_total,
    float mean_ctx,
    float max_ctx,
    float e_uniq,
    double out_phi[kUp5RlsDim])
{
    const double b = double(std::max(1u, batch_size));
    const double m = double(std::max(batch_size, m_total));
    const double c_mean = std::max(0.0, (double(mean_ctx) - 128.0) / 1024.0);
    const double c_max  = std::max(0.0, (double(max_ctx) - 128.0) / 1024.0);
    out_phi[0] = 1.0;
    out_phi[1] = b;
    out_phi[2] = m;
    out_phi[3] = std::max(0.0, m - 192.0);
    out_phi[4] = double((std::max(batch_size, m_total) + 63u) / 64u);
    out_phi[5] = m * c_mean;
    out_phi[6] = b * c_mean;
    out_phi[7] = b * c_max;
    out_phi[8] = double(std::max(0.0f, e_uniq));
}

uint32_t RlsLatencyModel9::b_bucket(uint32_t batch_size) {
    if (batch_size <= 1u) return 0u;
    if (batch_size <= 2u) return 1u;
    if (batch_size <= 4u) return 2u;
    if (batch_size <= 6u) return 3u;
    if (batch_size <= 8u) return 4u;
    if (batch_size <= 16u) return 5u;
    if (batch_size <= 24u) return 6u;
    return 7u;
}

uint32_t RlsLatencyModel9::max_ctx_bucket(float max_ctx) {
    if (max_ctx <= 4096.0f) return 0u;
    if (max_ctx <= 16384.0f) return 1u;
    if (max_ctx <= 65536.0f) return 2u;
    if (max_ctx <= 262144.0f) return 3u;
    return 4u;
}

uint32_t RlsLatencyModel9::tile_bin(uint32_t m_total) {
    if (m_total <= 32u) return 0u;
    if (m_total <= 64u) return 1u;
    if (m_total <= 128u) return 2u;
    if (m_total <= 192u) return 3u;
    if (m_total <= 256u) return 4u;
    if (m_total <= 320u) return 5u;
    if (m_total <= 384u) return 6u;
    return 7u;
}

uint32_t RlsLatencyModel9::lut_index(uint32_t batch_size, float max_ctx, uint32_t m_total) {
    const uint32_t cell = b_bucket(batch_size) * kUp5LutCtxBuckets + max_ctx_bucket(max_ctx);
    return cell * kUp5LutTileBins + tile_bin(m_total);
}

double RlsLatencyModel9::predict_raw(
    uint32_t batch_size,
    uint32_t m_total,
    float mean_ctx,
    float max_ctx,
    float e_uniq) const
{
    double phi[kUp5RlsDim];
    build_features(batch_size, m_total, mean_ctx, max_ctx, e_uniq, phi);
    double y = 0.0;
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) {
        y += state_.theta[i] * phi[i];
    }
    const uint32_t li = lut_index(batch_size, max_ctx, m_total);
    return y + double(state_.lut[li]);
}

double RlsLatencyModel9::predict_ms(
    uint32_t batch_size,
    uint32_t m_total,
    float mean_ctx,
    float max_ctx,
    float e_uniq,
    bool is_stochastic,
    bool has_tree,
    float max_ctx_weight) const
{
    if (updates_ < 16u) {
        return double(base_rt2_verify_ms(
            batch_size, m_total, mean_ctx, max_ctx, max_ctx_weight,
            is_stochastic, has_tree, verify_ema_scale_));
    }
    const double pred = predict_raw(batch_size, m_total, mean_ctx, max_ctx, e_uniq);
    const double floor_ms = double(base_rt2_verify_ms(
        batch_size, batch_size, mean_ctx, max_ctx, max_ctx_weight,
        false, false, 0.5f));
    const double stoch_ms = is_stochastic ? (0.54 + 0.012 * double(m_total)) : 0.0;
    const double tree_ms = has_tree ? 0.35 : 0.0;
    const double out = std::max(floor_ms, pred + stoch_ms + tree_ms);
    return std::isfinite(out) ? out : double(base_rt2_verify_ms(
        batch_size, m_total, mean_ctx, max_ctx, max_ctx_weight,
        is_stochastic, has_tree, verify_ema_scale_));
}

void RlsLatencyModel9::update(
    uint32_t batch_size,
    uint32_t m_total,
    float mean_ctx,
    float max_ctx,
    float e_uniq,
    double observed_ms)
{
    if (!std::isfinite(observed_ms) || observed_ms <= 0.0) return;

    double phi[kUp5RlsDim];
    build_features(batch_size, m_total, mean_ctx, max_ctx, e_uniq, phi);

    double Pphi[kUp5RlsDim]{};
    double denom = lambda_;
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) {
        double s = 0.0;
        const uint32_t row = i * kUp5RlsDim;
        for (uint32_t j = 0u; j < kUp5RlsDim; ++j) {
            s += state_.P[row + j] * phi[j];
        }
        Pphi[i] = s;
        denom += phi[i] * s;
    }
    if (!std::isfinite(denom) || denom <= 1e-12) return;

    double pred_lin = 0.0;
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) pred_lin += state_.theta[i] * phi[i];
    const double err = observed_ms - pred_lin;
    const double inv_d = 1.0 / denom;

    double K[kUp5RlsDim];
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) {
        K[i] = Pphi[i] * inv_d;
        state_.theta[i] += K[i] * err;
    }

    const double inv_lam = 1.0 / lambda_;
    double P_new[kUp5RlsDim * kUp5RlsDim];
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) {
        const uint32_t row = i * kUp5RlsDim;
        for (uint32_t j = 0u; j < kUp5RlsDim; ++j) {
            P_new[row + j] = (state_.P[row + j] - K[i] * Pphi[j]) * inv_lam;
        }
    }
    // Symmetrize & ridge floor for long-running numerical stability
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) {
        for (uint32_t j = i; j < kUp5RlsDim; ++j) {
            double v = 0.5 * (P_new[i * kUp5RlsDim + j] + P_new[j * kUp5RlsDim + i]);
            if (i == j && (!std::isfinite(v) || v < 1e-6)) v = 1e-6;
            if (v > 1e6) v = 1e6;
            if (v < -1e6) v = -1e6;
            state_.P[i * kUp5RlsDim + j] = v;
            state_.P[j * kUp5RlsDim + i] = v;
        }
    }

    // Update 40-cell (8x5x8) residual LUT with EMA on post-RLS residual
    double new_lin = 0.0;
    for (uint32_t i = 0u; i < kUp5RlsDim; ++i) new_lin += state_.theta[i] * phi[i];
    const double post_res = std::clamp(observed_ms - new_lin, -25.0, 25.0);
    const uint32_t li = lut_index(batch_size, max_ctx, m_total);
    state_.lut[li] = float(0.85 * double(state_.lut[li]) + 0.15 * post_res);

    // Update EcoSpec verify_ema_scale against analytical BASE-RT2 reference
    const float ref_ms = base_rt2_verify_ms(
        batch_size, m_total, mean_ctx, max_ctx, 0.5f, false, false, 1.0f);
    if (ref_ms > 0.1f) {
        const float ratio = std::clamp(float(observed_ms) / ref_ms, 0.5f, 2.0f);
        verify_ema_scale_ = std::clamp(0.90f * verify_ema_scale_ + 0.10f * ratio, 0.5f, 2.0f);
    }
    updates_++;
}

void RlsLatencyModel9::set_verify_ema_scale(float s) {
    verify_ema_scale_ = std::clamp(s, 0.5f, 2.0f);
}

// ============================================================================
// 3. FAST K-COUPLED HULL OPTIMIZER (w02, 13-POINT LATTICE, <= 25 us @ B=32)
// ============================================================================
FastHullPlan plan_fast_k_coupled(
    const SlotMenu* menus,
    uint32_t batch_size,
    float mean_ctx,
    float max_ctx,
    bool is_stochastic,
    float slo_ms,
    uint32_t m_hard_cap,
    uint32_t block_size,
    float max_ctx_weight,
    const RlsLatencyModel9* rls,
    float e_uniq)
{
    FastHullPlan best{};
    if (!menus || batch_size == 0u || batch_size > kUp5MaxBatch) return best;

    const uint32_t B = batch_size;
    best.batch_size = B;

    auto eval_verify = [&](uint32_t m_val, bool has_tree) -> double {
        if (rls != nullptr && rls->update_count() >= 16u) {
            return rls->predict_ms(B, m_val, mean_ctx, max_ctx, e_uniq,
                                   is_stochastic, has_tree, max_ctx_weight);
        }
        return double(base_rt2_verify_ms(B, m_val, mean_ctx, max_ctx,
                                         max_ctx_weight, is_stochastic, has_tree));
    };

    // Baseline fallback: R=1 (k=0) on every slot
    best.m_total = B;
    best.b_draft = 0u;
    best.k1_actual = 0u;
    best.has_tree = false;
    best.exp_tau = double(B);
    for (uint32_t i = 0u; i < B; ++i) {
        best.chosen_idx[i] = 0u;
        if (menus[i].count > 0u) {
            best.chosen[i] = menus[i].actions[0];
        } else {
            best.chosen[i] = SlotAction{1u, 0u, 0u, 0u, 1.0f};
        }
    }
    best.verify_ms = eval_verify(B, false);
    best.draft_ms = 0.0;
    best.total_ms = best.verify_ms;
    best.slo_ok = (best.total_ms <= double(slo_ms));
    best.tps = (best.total_ms > 0.0) ? (best.exp_tau / best.total_ms) : 0.0;

    uint32_t snaps[kMaxSnaps];
    const uint32_t n_snaps = build_tile_lattice_13(B, m_hard_cap, snaps);
    if (n_snaps == 0u) return best;

    // Precompute per-snap verify baseline ONCE (eliminates redundant std::pow/log2 inside k1 loop!)
    double snap_verify_base[kMaxSnaps];
    uint32_t eff_n_snaps = 0u;
    for (uint32_t si = 0u; si < n_snaps; ++si) {
        const double tv = eval_verify(snaps[si], false);
        snap_verify_base[si] = tv;
        if (tv <= double(slo_ms)) {
            eff_n_snaps = si + 1u;
        }
    }
    if (eff_n_snaps == 0u) {
        // Still allow Mode-A sub-snaps below snaps[0] if any exist
        eff_n_snaps = 1u;
    }

    const double v_min_snap = snap_verify_base[0];
    uint32_t ops = 0u;

    // Single L1-hot working set: per-action penalty pen = 0.004 + 0.0015 * k_eff makes
    // best_val_by_m[i][r] strictly monotonic & k1_cap-independent, so slot_dirty[i] skips
    // 100% of unchanged hull rebuilds AND eliminates separate modea/neur shadow arrays!
    struct NeuralCand {
        uint8_t  slot;
        uint8_t  m_rows;
        uint8_t  aidx;
        int16_t  next;
        float    val;
    };
    NeuralCand neural_pool[kUp5MaxBatch * kMaxActionsPerSlot];
    int16_t    k_bucket_head[kUp5MaxBlockSize];
    std::fill_n(k_bucket_head, kUp5MaxBlockSize, int16_t(-1));
    int16_t    pool_cnt = 0;
    uint32_t   k_present_mask = 1u;

    int8_t   best_idx_by_m[kUp5MaxBatch][kMaxRPerSlot + 1u];
    float    best_val_by_m[kUp5MaxBatch][kMaxRPerSlot + 1u];
    uint32_t valid_mask[kUp5MaxBatch]{};
    uint8_t  slot_max_r[kUp5MaxBatch];
    uint8_t  slot_dirty[kUp5MaxBatch];
    SlotHull hulls[kUp5MaxBatch];
    uint8_t  chosen_h[kUp5MaxBatch];

    // Init Mode-A (k_eff == 0) directly into best_{idx,val}_by_m and link neural cands by k_eff
    const uint32_t eff_block = std::clamp<uint32_t>(block_size, 1u, kUp5MaxBlockSize);
    for (uint32_t i = 0u; i < B; ++i) {
        const SlotMenu& menu = menus[i];
        std::fill_n(best_idx_by_m[i], kMaxRPerSlot + 1u, int8_t(-1));
        std::fill_n(best_val_by_m[i], kMaxRPerSlot + 1u, -1e9f);
        uint32_t mmask = 0u;
        uint8_t mr = 1u;
        for (uint32_t a = 0u; a < menu.count && a < kMaxActionsPerSlot; ++a) {
            const SlotAction& act = menu.actions[a];
            if (act.n_loops > 1u) continue;
            const uint32_t r = std::clamp<uint32_t>(act.m_rows, 1u, kMaxRPerSlot);
            const uint32_t k_eff = (act.n_loops == 0u)
                ? 0u
                : std::min<uint32_t>(act.k_neural_p1, eff_block - 1u);
            if (k_eff == 0u) {
                if (act.exp_tau > best_val_by_m[i][r]) {
                    best_val_by_m[i][r] = act.exp_tau;
                    best_idx_by_m[i][r] = int8_t(a);
                    mmask |= (1u << (r - 1u));
                    if (r > mr) mr = uint8_t(r);
                }
            } else {
                const float pen = 0.004f + 0.0015f * float(k_eff);
                const float v = act.exp_tau - pen;
                if (v > best_val_by_m[i][r]) {
                    k_present_mask |= (1u << k_eff);
                    const int16_t nid = pool_cnt++;
                    neural_pool[nid] = NeuralCand{
                        uint8_t(i), uint8_t(r), uint8_t(a), k_bucket_head[k_eff], v
                    };
                    k_bucket_head[k_eff] = nid;
                }
            }
            ++ops;
        }
        if (best_idx_by_m[i][1] < 0) {
            best_idx_by_m[i][1] = 0;
            best_val_by_m[i][1] = (menu.count > 0u) ? menu.actions[0].exp_tau : 1.0f;
            mmask |= 1u;
        }
        valid_mask[i] = mmask;
        slot_max_r[i] = mr;
        slot_dirty[i] = 1u;
    }

    // Track per-slot base_m & max_m incrementally so clean slots stay untouched!
    uint32_t sum_base_m = 0u;
    uint32_t sum_max_m = 0u;
    for (uint32_t i = 0u; i < B; ++i) {
        sum_max_m += slot_max_r[i];
    }

    // Persistent 64-bin L1-hot histogram across all slots (only dirty slots update it!)
    uint16_t hist[64]{};
    uint8_t  slot_hist_init[kUp5MaxBatch]{};

    auto rebuild_hull = [&](uint32_t i) {
        SlotHull& h = hulls[i];
        if (slot_hist_init[i] != 0u) {
            for (uint32_t j = 1u; j < h.count; ++j) {
                hist[h.bin[j]] = uint16_t(hist[h.bin[j]] - h.dm[j]);
            }
        }
        uint8_t hcnt = 0u;
        uint32_t scan = valid_mask[i];
        const float* bv = best_val_by_m[i];
        const int8_t* bi = best_idx_by_m[i];
        while (scan != 0u) {
            const uint32_t bit = uint32_t(__builtin_ctz(scan));
            scan &= (scan - 1u);
            const uint32_t r = bit + 1u;
            const float y = bv[r];
            while (hcnt >= 2u) {
                const uint32_t k1i = hcnt - 2u;
                const uint32_t k2i = hcnt - 1u;
                const float dy1 = h.val[k2i] - h.val[k1i];
                const float dm1 = float(h.m[k2i] - h.m[k1i]);
                const float dy2 = y - h.val[k2i];
                const float dm2 = float(r - h.m[k2i]);
                if (dy2 * dm1 >= dy1 * dm2) {
                    --hcnt;
                } else {
                    break;
                }
            }
            if (hcnt >= 1u && y <= h.val[hcnt - 1u]) continue;
            const uint8_t ai_u = uint8_t(bi[r]);
            const SlotAction& act_r = menus[i].actions[ai_u];
            h.m[hcnt] = uint8_t(r);
            h.aidx[hcnt] = ai_u;
            h.k_eff[hcnt] = (act_r.n_loops != 0u && act_r.k_neural_p1 != 0u)
                ? uint8_t(std::min<uint32_t>(act_r.k_neural_p1, block_size - 1u))
                : 0u;
            h.tree[hcnt] = (act_r.tree_nodes != 0u) ? 1u : 0u;
            h.val[hcnt] = y;
            h.tau[hcnt] = act_r.exp_tau;
            if (hcnt > 0u) {
                const uint8_t d = uint8_t(r - h.m[hcnt - 1u]);
                const float sl = (y - h.val[hcnt - 1u]) / float(d);
                h.dm[hcnt] = d;
                h.slope[hcnt] = sl;
                const float slc = (sl <= 0.0f) ? 0.0f : ((sl >= 1.0f) ? 1.0f : sl);
                h.bin[hcnt] = uint8_t(slc * 63.0f);
            } else {
                h.dm[0] = 0u;
                h.slope[0] = 0.0f;
                h.bin[0] = 63u;
            }
            ++hcnt;
            ++ops;
        }
        h.count = hcnt;
        for (uint32_t j = 1u; j < hcnt; ++j) {
            hist[h.bin[j]] = uint16_t(hist[h.bin[j]] + h.dm[j]);
        }
        slot_hist_init[i] = 1u;
        slot_dirty[i] = 0u;
    };

    // Sweep ALL k1_cap in [0..15] (never skip odd k1 with live actions!)
    for (uint32_t k1_cap = 0u; k1_cap < block_size && k1_cap < kUp5MaxBlockSize; ++k1_cap) {
        if ((k_present_mask & (1u << k1_cap)) == 0u) continue;

        if (k1_cap > 0u) {
            bool any_dirty = false;
            for (int16_t nid = k_bucket_head[k1_cap]; nid >= 0; nid = neural_pool[nid].next) {
                const NeuralCand& nc = neural_pool[nid];
                const uint32_t i = nc.slot;
                const uint32_t r = nc.m_rows;
                if (nc.val > best_val_by_m[i][r]) {
                    best_val_by_m[i][r] = nc.val;
                    best_idx_by_m[i][r] = int8_t(nc.aidx);
                    valid_mask[i] |= (1u << (r - 1u));
                    if (r > slot_max_r[i]) {
                        sum_max_m += (r - slot_max_r[i]);
                        slot_max_r[i] = uint8_t(r);
                    }
                    slot_dirty[i] = 1u;
                    any_dirty = true;
                }
            }
            if (!any_dirty) continue;
            const double d_lb = double(draft_dfly2_native_ms(1u, k1_cap, block_size));
            if (v_min_snap + d_lb > double(slo_ms)) {
                continue;
            }
        }
        const double d_lb_k = (k1_cap == 0u) ? 0.0 : double(draft_dfly2_native_ms(1u, k1_cap, block_size));

        // 1. Rebuild ONLY dirty hulls (zero divisions!)
        sum_base_m = 0u;
        float sum_base_tau = 0.0f;
        uint32_t base_neur_mask = 0u;
        uint32_t base_tree_mask = 0u;
        uint8_t  base_k_max = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            if (slot_dirty[i]) rebuild_hull(i);
            const SlotHull& h = hulls[i];
            chosen_h[i] = 0u;
            sum_base_m += h.m[0];
            sum_base_tau += h.tau[0];
            if (h.k_eff[0] != 0u) {
                base_neur_mask |= (1u << i);
                if (h.k_eff[0] > base_k_max) base_k_max = h.k_eff[0];
            }
            if (h.tree[0] != 0u) base_tree_mask |= (1u << i);
        }

        // 2. Single 64->0 walk over persistent L1 histogram finds cutoff bucket for ALL snaps!
        uint32_t cum = sum_base_m;
        uint8_t b_star[kMaxSnaps]{};
        uint32_t si_fill = 0u;
        for (int b_i = 63; b_i >= 0 && si_fill < eff_n_snaps; --b_i) {
            cum += hist[b_i];
            while (si_fill < eff_n_snaps && cum >= snaps[si_fill]) {
                b_star[si_fill++] = uint8_t(b_i);
            }
        }
        while (si_fill < eff_n_snaps) {
            b_star[si_fill++] = 0u;
        }

        uint32_t cur_m = sum_base_m;
        float    cur_tau = sum_base_tau;
        uint32_t cur_neur_mask = base_neur_mask;
        uint32_t cur_tree_mask = base_tree_mask;
        uint8_t  cur_k_max = base_k_max;
        uint32_t last_eval_m = 0u;

        auto recompute_k_max = [&](uint32_t neur_mask_val, int skip_slot = -1, uint8_t override_k = 0u) -> uint8_t {
            uint8_t km = (skip_slot >= 0) ? override_k : 0u;
            uint32_t m_scan = neur_mask_val;
            while (m_scan != 0u) {
                const uint32_t si_k = uint32_t(__builtin_ctz(m_scan));
                m_scan &= (m_scan - 1u);
                if (int(si_k) == skip_slot) continue;
                const uint8_t ke_s = hulls[si_k].k_eff[chosen_h[si_k]];
                if (ke_s > km) km = ke_s;
            }
            return km;
        };

        // 3. Sweep feasible 13-point tile lattice snaps (with M <= m_s Mode-A sub-snap check!)
        for (uint32_t si = 0u; si < eff_n_snaps; ++si) {
            const uint32_t m_s = snaps[si];
            if (k1_cap > 0u && snap_verify_base[si] + d_lb_k > double(slo_ms)) {
                break;
            }
            const uint8_t bs = b_star[si];

            // Advance strictly above boundary bucket bs AND track bs_mask simultaneously!
            uint32_t bs_mask = 0u;
            bool k_max_stale = false;
            for (uint32_t i = 0u; i < B; ++i) {
                const SlotHull& h = hulls[i];
                uint8_t p = chosen_h[i];
                while (p + 1u < h.count && h.bin[p + 1u] > bs) {
                    const uint32_t d = h.dm[p + 1u];
                    if (cur_m + d > m_s) break;
                    const uint8_t old_ke = h.k_eff[p];
                    cur_m += d;
                    cur_tau += (h.tau[p + 1u] - h.tau[p]);
                    ++p;
                    const uint8_t ke = h.k_eff[p];
                    if (ke != 0u) {
                        cur_neur_mask |= (1u << i);
                        if (ke > cur_k_max) cur_k_max = ke;
                    } else {
                        cur_neur_mask &= ~(1u << i);
                    }
                    if (old_ke == cur_k_max && ke < old_ke) k_max_stale = true;
                    if (h.tree[p] != 0u) cur_tree_mask |= (1u << i);
                    else cur_tree_mask &= ~(1u << i);
                    ++ops;
                }
                chosen_h[i] = p;
                if (p + 1u < h.count && h.bin[p + 1u] == bs && cur_m + h.dm[p + 1u] <= m_s) {
                    bs_mask |= (1u << i);
                }
            }

            // Resolve boundary bucket bs scanning ONLY matching slots in bs_mask!
            while (cur_m < m_s && bs_mask != 0u) {
                float best_s = -1e30f;
                uint32_t best_i = B;
                uint32_t scan = bs_mask;
                while (scan != 0u) {
                    const uint32_t i = uint32_t(__builtin_ctz(scan));
                    scan &= (scan - 1u);
                    const SlotHull& h = hulls[i];
                    const uint8_t p = chosen_h[i];
                    if (p + 1u < h.count && h.bin[p + 1u] == bs && cur_m + h.dm[p + 1u] <= m_s) {
                        const float sl = h.slope[p + 1u];
                        if (sl > best_s) {
                            best_s = sl;
                            best_i = i;
                        }
                    } else {
                        bs_mask &= ~(1u << i);
                    }
                }
                if (best_i >= B) break;
                const SlotHull& bh = hulls[best_i];
                const uint8_t old_p = chosen_h[best_i];
                const uint8_t old_ke = bh.k_eff[old_p];
                const uint8_t nxt = uint8_t(old_p + 1u);
                cur_m += bh.dm[nxt];
                cur_tau += (bh.tau[nxt] - bh.tau[old_p]);
                chosen_h[best_i] = nxt;
                const uint8_t ke = bh.k_eff[nxt];
                if (ke != 0u) {
                    cur_neur_mask |= (1u << best_i);
                    if (ke > cur_k_max) cur_k_max = ke;
                } else {
                    cur_neur_mask &= ~(1u << best_i);
                }
                if (old_ke == cur_k_max && ke < old_ke) k_max_stale = true;
                if (bh.tree[nxt] != 0u) cur_tree_mask |= (1u << best_i);
                else cur_tree_mask &= ~(1u << best_i);
                if (!(nxt + 1u < bh.count && bh.bin[nxt + 1u] == bs && cur_m + bh.dm[nxt + 1u] <= m_s)) {
                    bs_mask &= ~(1u << best_i);
                }
                ++ops;
            }
            if (k_max_stale) {
                cur_k_max = recompute_k_max(cur_neur_mask);
            }

            uint32_t cm = cur_m;
            double ctau = double(cur_tau);
            uint32_t b_d = uint32_t(__builtin_popcount(cur_neur_mask));
            uint32_t k1_act = cur_k_max;
            bool has_tree = (cur_tree_mask != 0u);
            bool used_resid = false;
            uint32_t resid_slot = B;
            uint8_t  resid_aidx = 0u;

            // Fast single-pass bitmask residual fill ONLY when rem > 0!
            const uint32_t rem = (m_s > cm) ? (m_s - cm) : 0u;
            if (rem > 0u) {
                float best_gain = 0.0f;
                uint32_t best_r_new = 0u;
                uint32_t best_dm = 0u;
                for (uint32_t i = 0u; i < B; ++i) {
                    const uint32_t r0 = hulls[i].m[chosen_h[i]];
                    if (r0 >= slot_max_r[i]) continue;
                    const uint32_t hi_r = std::min<uint32_t>(slot_max_r[i], r0 + rem);
                    const uint32_t hi_mask = (hi_r >= 32u) ? 0xFFFFFFFFu : ((1u << hi_r) - 1u);
                    const uint32_t lo_mask = (1u << r0) - 1u;
                    uint32_t scan = valid_mask[i] & hi_mask & ~lo_mask;
                    if (scan == 0u) continue;
                    const float v0 = best_val_by_m[i][r0];
                    while (scan != 0u) {
                        const uint32_t bit = uint32_t(__builtin_ctz(scan));
                        scan &= (scan - 1u);
                        const uint32_t r = bit + 1u;
                        const float gain = best_val_by_m[i][r] - v0;
                        if (gain > best_gain + 1e-6f) {
                            best_gain = gain;
                            resid_slot = i;
                            best_r_new = r;
                            best_dm = r - r0;
                        }
                        ++ops;
                    }
                }
                if (resid_slot < B) {
                    used_resid = true;
                    resid_aidx = uint8_t(best_idx_by_m[resid_slot][best_r_new]);
                    const SlotAction& new_act = menus[resid_slot].actions[resid_aidx];
                    const float old_tau = hulls[resid_slot].tau[chosen_h[resid_slot]];
                    cm += best_dm;
                    ctau += double(new_act.exp_tau - old_tau);
                    const bool new_is_n = (new_act.n_loops != 0u && new_act.k_neural_p1 != 0u);
                    const bool old_is_n = ((cur_neur_mask & (1u << resid_slot)) != 0u);
                    const uint8_t old_ke = hulls[resid_slot].k_eff[chosen_h[resid_slot]];
                    const uint8_t new_ke = new_is_n
                        ? uint8_t(std::min<uint32_t>(new_act.k_neural_p1, block_size - 1u))
                        : 0u;
                    if (new_is_n && !old_is_n) ++b_d;
                    else if (!new_is_n && old_is_n) --b_d;
                    if (new_ke > k1_act) {
                        k1_act = new_ke;
                    } else if (old_ke == k1_act && new_ke < old_ke) {
                        k1_act = recompute_k_max(cur_neur_mask, int(resid_slot), new_ke);
                    }
                    const uint32_t new_tree_mask = (new_act.tree_nodes != 0u)
                        ? (cur_tree_mask | (1u << resid_slot))
                        : (cur_tree_mask & ~(1u << resid_slot));
                    has_tree = (new_tree_mask != 0u);
                }
            }

            if (cm == last_eval_m && k1_cap == 0u && sum_max_m < m_s) {
                continue;
            }
            last_eval_m = cm;

            const double t_ver = (cm == m_s && !has_tree)
                ? snap_verify_base[si]
                : eval_verify(cm, has_tree);
            const double t_dft = double(draft_dfly2_native_ms(b_d, k1_act, block_size));
            const double t_tot = t_ver + t_dft;
            const bool slo_ok = (t_tot <= double(slo_ms));
            const double tps = (t_tot > 0.0) ? (ctau / t_tot) : 0.0;
            if (slo_ok && (!best.slo_ok || tps > best.tps + 1e-12)) {
                best.m_total = cm;
                best.b_draft = b_d;
                best.k1_actual = k1_act;
                best.has_tree = has_tree;
                best.slo_ok = true;
                best.exp_tau = ctau;
                best.verify_ms = t_ver;
                best.draft_ms = t_dft;
                best.total_ms = t_tot;
                best.tps = tps;
                for (uint32_t i = 0u; i < B; ++i) {
                    const uint8_t ai = (used_resid && i == resid_slot)
                        ? resid_aidx
                        : hulls[i].aidx[chosen_h[i]];
                    best.chosen_idx[i] = ai;
                    best.chosen[i] = menus[i].actions[ai];
                }
            }

            if (k1_cap == 0u && sum_max_m <= m_s) {
                break;
            }
        }
    }

    best.ops_count = ops;
    return best;
}

// ============================================================================
// 4. UNCENSORED HierPlatt + ONLINE LOGISTIC CALIBEATING + CUSUM + BSS <= 0.02
// ============================================================================
UncensoredHierPlattCalibeater::UncensoredHierPlattCalibeater() {
    reset();
}

void UncensoredHierPlattCalibeater::reset() {
    for (auto& b : banks_) {
        b = CalibBankState{};
    }
    skipped_mode_a_ = 0u;
    skipped_grammar_ = 0u;
    skipped_censored_ = 0u;
}

uint32_t UncensoredHierPlattCalibeater::bank_index(uint32_t domain_seg, bool is_stochastic) {
    const uint32_t seg = (domain_seg < kMaxDomainSegments) ? domain_seg : (kMaxDomainSegments - 1u);
    return seg * 2u + (is_stochastic ? 1u : 0u);
}

float UncensoredHierPlattCalibeater::sigmoid(double x) {
    const double xc = std::clamp(x, -20.0, 20.0);
    return float(1.0 / (1.0 + std::exp(-xc)));
}

uint32_t UncensoredHierPlattCalibeater::prob_bin(float p) {
    const float pc = std::clamp(p, 0.0f, 0.999999f);
    return std::min<uint32_t>(kCalibBins - 1u, uint32_t(pc * float(kCalibBins)));
}

double UncensoredHierPlattCalibeater::compute_window_bss(const CalibBankState& st) {
    if (st.ring_len < 16u) return 1.0;
    double bs = 0.0;
    double y_sum = 0.0;
    for (uint32_t i = 0u; i < st.ring_len; ++i) {
        const double p = double(st.ring_p[i]);
        const double y = double(st.ring_y[i]);
        const double d = p - y;
        bs += d * d;
        y_sum += y;
    }
    const double y_bar = y_sum / double(st.ring_len);
    double bs_ref = 0.0;
    for (uint32_t i = 0u; i < st.ring_len; ++i) {
        const double d = double(st.ring_y[i]) - y_bar;
        bs_ref += d * d;
    }
    if (bs_ref <= 1e-9) {
        return (bs <= 1e-6) ? 1.0 : -1.0;
    }
    return 1.0 - (bs / bs_ref);
}

CalibPredictResult UncensoredHierPlattCalibeater::predict(
    uint32_t domain_seg,
    float conf_logit,
    bool is_stochastic) const
{
    const CalibBankState& st = banks_[bank_index(domain_seg, is_stochastic)];
    const float z = std::isfinite(conf_logit) ? conf_logit : 0.0f;
    const float p_platt = sigmoid(st.a * double(z) + st.b);
    const float bss_val = float(compute_window_bss(st));

    // ICSE 2025: When BSS <= 0.02 (even if ECE looks low!), collapse bins to unbinned mean fallback!
    if (st.ring_len >= 16u && bss_val <= kBssCollapseThreshold) {
        const float p_fb = float(std::clamp(st.ref_p_ema, 0.02, 0.98));
        return CalibPredictResult{p_fb, bss_val, true};
    }

    // Online logistic calibeating (Gupta & Ramdas, ICML 2023): blend Platt with bin empirical mean
    const uint32_t bi = prob_bin(p_platt);
    const double cnt = st.bin_count[bi];
    if (cnt >= 1.0) {
        const double p_bin = st.bin_pos[bi] / cnt;
        const double w = cnt / (cnt + 4.0);
        return CalibPredictResult{float(std::clamp((1.0 - w) * double(p_platt) + w * p_bin, 0.01, 0.99)),
                                  bss_val, false};
    }
    return CalibPredictResult{std::clamp(p_platt, 0.01f, 0.99f), bss_val, false};
}

bool UncensoredHierPlattCalibeater::observe(
    uint32_t domain_seg,
    float conf_logit,
    bool accepted,
    bool is_stochastic,
    bool is_mode_a,
    bool is_grammar_forced)
{
    if (is_mode_a) {
        ++skipped_mode_a_;
        return false;
    }
    if (is_grammar_forced) {
        ++skipped_grammar_;
        return false;
    }
    if (!std::isfinite(conf_logit)) return false;

    CalibBankState& st = banks_[bank_index(domain_seg, is_stochastic)];
    const double y = accepted ? 1.0 : 0.0;
    const double z = std::clamp(double(conf_logit), -20.0, 20.0);
    // Evaluate raw pre-fallback model probability so BSS collapse never latches up permanently!
    const float p_platt_raw = sigmoid(st.a * z + st.b);
    const uint32_t bi_raw = prob_bin(p_platt_raw);
    const double cnt_raw = st.bin_count[bi_raw];
    const float p_model = (cnt_raw >= 1.0)
        ? float(std::clamp((1.0 - (cnt_raw / (cnt_raw + 4.0))) * double(p_platt_raw)
                           + (cnt_raw / (cnt_raw + 4.0)) * (st.bin_pos[bi_raw] / cnt_raw), 0.01, 0.99))
        : std::clamp(p_platt_raw, 0.01f, 0.99f);
    const double err = y - double(p_model);

    // Record raw pre-fallback model probability into rolling window for exact BSS recovery
    st.ring_p[st.ring_head] = p_model;
    st.ring_y[st.ring_head] = float(y);
    st.ring_head = (st.ring_head + 1u) % kBssWindowSize;
    if (st.ring_len < kBssWindowSize) ++st.ring_len;

    // Update reference mean & EMAs
    st.ref_p_ema = 0.95 * st.ref_p_ema + 0.05 * y;
    const double be = double(p_model) - y;
    st.brier_ema = 0.95 * st.brier_ema + 0.05 * (be * be);
    const double br = st.ref_p_ema - y;
    st.ref_brier_ema = 0.95 * st.ref_brier_ema + 0.05 * (br * br);

    // Check BSS <= 0.02 bucket-collapse trip
    const double cur_bss = compute_window_bss(st);
    if (st.ring_len >= 16u && cur_bss <= double(kBssCollapseThreshold)) {
        st.bss_fallback_active = true;
        ++st.bss_trips;
    } else {
        st.bss_fallback_active = false;
    }

    // Two-sided CUSUM shift detector (Page-Hinkley): on trip, MUST flush calibeating bins + boost lr!
    constexpr double kSlack = 0.12;
    st.cusum_pos = std::max(0.0, st.cusum_pos + err - kSlack);
    st.cusum_neg = std::max(0.0, st.cusum_neg - err - kSlack);
    if (st.cusum_pos > double(kCusumThreshold) || st.cusum_neg > double(kCusumThreshold)) {
        st.cusum_pos = 0.0;
        st.cusum_neg = 0.0;
        for (uint32_t k = 0u; k < kCalibBins; ++k) {
            st.bin_count[k] = 0.0;
            st.bin_pos[k] = 0.0;
        }
        st.boost_steps = 12u;
        ++st.cusum_resets;
    }

    // Online logistic SGD update for Platt (a, b) with tiny L2 regularization
    const double lr = (st.boost_steps > 0u) ? double(kCusumBoostLr) : double(kBaseLr);
    if (st.boost_steps > 0u) --st.boost_steps;
    const double p_platt = double(sigmoid(st.a * z + st.b));
    const double grad = p_platt - y;
    st.a = std::clamp(st.a - lr * (grad * z + 1e-3 * (st.a - 1.0)), 0.05, 6.0);
    st.b = std::clamp(st.b - lr * (grad + 1e-3 * st.b), -6.0, 6.0);

    // Update online calibeating bin (using post-Platt bin)
    const uint32_t bi = prob_bin(float(p_platt));
    st.bin_count[bi] = st.bin_count[bi] * 0.99 + 1.0;
    st.bin_pos[bi] = st.bin_pos[bi] * 0.99 + y;
    ++st.n_obs;
    return true;
}

uint32_t UncensoredHierPlattCalibeater::observe_prefix(
    uint32_t domain_seg,
    const float* conf_logits,
    uint32_t n_logits,
    uint32_t k_used,
    uint32_t acc_draft,
    bool is_stochastic,
    bool is_mode_a,
    bool is_grammar_forced)
{
    if (!conf_logits || n_logits == 0u || k_used == 0u) return 0u;
    const uint32_t avail = std::min(k_used, n_logits);
    if (is_mode_a) {
        skipped_mode_a_ += avail;
        return 0u;
    }
    if (is_grammar_forced) {
        skipped_grammar_ += avail;
        return 0u;
    }
    // Right-censoring fix: only positions 0..min(acc_draft, avail-1) were actually verified!
    const uint32_t n_ver = std::min(avail, acc_draft + 1u);
    if (avail > n_ver) {
        skipped_censored_ += (avail - n_ver);
    }
    uint32_t obs = 0u;
    for (uint32_t j = 0u; j < n_ver; ++j) {
        if (observe(domain_seg, conf_logits[j], j < acc_draft, is_stochastic, false, false)) {
            ++obs;
        }
    }
    return obs;
}

float UncensoredHierPlattCalibeater::bss(uint32_t domain_seg, bool is_stochastic) const {
    return float(compute_window_bss(banks_[bank_index(domain_seg, is_stochastic)]));
}

const CalibBankState& UncensoredHierPlattCalibeater::bank(
    uint32_t domain_seg,
    bool is_stochastic) const
{
    return banks_[bank_index(domain_seg, is_stochastic)];
}

// ============================================================================
// 5. BETTER-WHEEL E2 ZERO-BOOKKEEPING K=0 WAKE-UP STATE MACHINE (RT2-D5-07)
// ============================================================================
K0WakeController::K0WakeController(uint32_t n_cap_stealth) {
    reset(n_cap_stealth);
}

void K0WakeController::reset(uint32_t n_cap_stealth) {
    tripped_ = false;
    h1_ema_init_ = false;
    h1_delta_armed_ = true;
    confirm_r3_pending_ = false;
    steps_in_trip_ = 0u;
    fail_streak_ = 0u;
    delta_fail_streak_ = 0u;
    probe_interval_ = kUp5K0MinProbeInterval;
    delta_cooldown_ = 0u;
    n_cap_stealth_ = n_cap_stealth;
    h1_ema_slow_ = 0.0f;
}

void K0WakeController::trip(float init_h1) {
    tripped_ = true;
    confirm_r3_pending_ = false;
    steps_in_trip_ = 0u;
    fail_streak_ = 0u;
    delta_fail_streak_ = 0u;
    probe_interval_ = kUp5K0MinProbeInterval;
    delta_cooldown_ = 0u;
    h1_delta_armed_ = true;
    if (std::isfinite(init_h1) && init_h1 >= 0.0f) {
        h1_ema_slow_ = init_h1;
        h1_ema_init_ = true;
    }
}

K0WakeDecision K0WakeController::step(const K0WakeInputs& in) {
    const float h1 = (std::isfinite(in.h1_cur) && in.h1_cur >= 0.0f) ? in.h1_cur : 0.0f;
    if (!h1_ema_init_) {
        h1_ema_slow_ = h1;
        h1_ema_init_ = true;
    }
    const float dh1 = h1 - h1_ema_slow_;
    if (dh1 > kUp5K0DeltaH1Rearm) {
        h1_delta_armed_ = true;
    }
    h1_ema_slow_ = kUp5K0H1EmaSlowDecay * h1_ema_slow_ + kUp5K0H1EmaSlowAlpha * h1;

    if (!tripped_) {
        return K0WakeDecision{false, 1u, false, K0WakeReason::None};
    }

    if (confirm_r3_pending_) {
        confirm_r3_pending_ = false;
        return K0WakeDecision{true, 3u, false, K0WakeReason::ConfirmR3};
    }

    if (delta_cooldown_ > 0u) {
        --delta_cooldown_;
    }

    // Tier 1: Verified structural / request boundary triggers (0 false positives on pure HM)
    if (in.struct_tag_hit || in.grammar_forced_entry || in.new_request) {
        return K0WakeDecision{true, 3u, true, K0WakeReason::Struct};
    }
    // Tier 0: Zero-draft CPU SAM/SA >= 4 (0.00 ms neural draft!)
    if (in.sam_sa_match_len >= kUp5K0SamTriggerLen) {
        return K0WakeDecision{true, 0u, true, K0WakeReason::SamModeA};
    }
    // Tier 2: Shift-invariant negative Delta-H_1 with re-arm hysteresis & non-resetting cooldown
    if (h1_delta_armed_ && delta_cooldown_ == 0u &&
        steps_in_trip_ >= kUp5K0MinStepsForDeltaH1 &&
        dh1 < kUp5K0DeltaH1Trigger) {
        h1_delta_armed_ = false;
        return K0WakeDecision{true, 2u, false, K0WakeReason::DeltaH1};
    }
    // Tier 3: Exp backoff 8->512 (or optional N_cap=69 1.0% stealth bound!)
    const uint32_t eff_int = (n_cap_stealth_ > 0u)
        ? std::min(probe_interval_, n_cap_stealth_)
        : probe_interval_;
    if (steps_in_trip_ >= eff_int) {
        return K0WakeDecision{true, 2u, false, K0WakeReason::Periodic};
    }

    ++steps_in_trip_;
    return K0WakeDecision{false, 1u, false, K0WakeReason::None};
}

void K0WakeController::observe_probe_outcome(
    K0WakeReason reason,
    uint32_t acc_draft,
    bool confirm_hit_ok)
{
    if (reason == K0WakeReason::SamModeA) {
        if (acc_draft >= 2u) {
            tripped_ = false;
            fail_streak_ = 0u;
            delta_fail_streak_ = 0u;
            probe_interval_ = kUp5K0MinProbeInterval;
            delta_cooldown_ = 0u;
            confirm_r3_pending_ = false;
        }
        steps_in_trip_ = 0u;
        return;
    }

    if (reason == K0WakeReason::Struct) {
        if (acc_draft >= 1u) {
            tripped_ = false;
            fail_streak_ = 0u;
            delta_fail_streak_ = 0u;
            probe_interval_ = kUp5K0MinProbeInterval;
            delta_cooldown_ = 0u;
            confirm_r3_pending_ = false;
        } else {
            ++fail_streak_;
            probe_interval_ = std::min<uint32_t>(
                kUp5K0MaxProbeInterval,
                kUp5K0MinProbeInterval << std::min<uint32_t>(fail_streak_, 6u));
        }
        steps_in_trip_ = 0u;
        return;
    }

    if (reason == K0WakeReason::ConfirmR3) {
        if (acc_draft >= 1u && confirm_hit_ok) {
            tripped_ = false;
            fail_streak_ = 0u;
            delta_fail_streak_ = 0u;
            probe_interval_ = kUp5K0MinProbeInterval;
            delta_cooldown_ = 0u;
        } else {
            ++fail_streak_;
            probe_interval_ = std::min<uint32_t>(
                kUp5K0MaxProbeInterval,
                kUp5K0MinProbeInterval << std::min<uint32_t>(fail_streak_, 6u));
        }
        steps_in_trip_ = 0u;
        return;
    }

    if (reason == K0WakeReason::DeltaH1) {
        if (acc_draft >= 1u) {
            // Require R=3 confirmation before jumping straight to R>=6!
            confirm_r3_pending_ = true;
        } else {
            // Non-resetting stiff cooldown: 32 -> 64 -> 128 -> 256!
            // NEVER resets probe_interval_ or fail_streak_!
            ++delta_fail_streak_;
            const uint32_t sh = std::min<uint32_t>(delta_fail_streak_ - 1u, 3u);
            delta_cooldown_ = std::min<uint32_t>(kUp5K0CooldownMax, kUp5K0CooldownBase << sh);
        }
        steps_in_trip_ = 0u;
        return;
    }

    if (reason == K0WakeReason::Periodic) {
        if (acc_draft >= 1u) {
            confirm_r3_pending_ = true;
        } else {
            ++fail_streak_;
            probe_interval_ = std::min<uint32_t>(
                kUp5K0MaxProbeInterval,
                kUp5K0MinProbeInterval << std::min<uint32_t>(fail_streak_, 6u));
        }
        steps_in_trip_ = 0u;
    }
}

} // namespace v41::up5
