// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P4: Native C++20 Adaptive Controller
//   - Fast K-Coupled Hull (w02, 13-point tile lattice, k1_cap in 0..15, M<=m_s Mode-A sub-snap)
//   - Hard Coupled AdaServe SLO: T_verify(B, M, max_ctx, has_tree) + T_draft(B_d, k1_cap) <= slo_ms
//   - Unified p=9 RLS (max_ctx, mean_ctx, E_uniq) + 40-cell (8x5x8) residual LUT (2,000 B)
//   - Uncensored HierPlatt + Online Logistic Calibeating + CUSUM reset + BSS <= 0.02 fallback
//   - Better-Wheel E2 zero-bookkeeping K=0 wake-up state machine
//
// ZERO heap allocations in plan_fast_k_coupled(). ZERO edits to v41_metal41_abi.h.

#pragma once

#include "../include/v41_up5_controller_abi.h"

#include <array>
#include <cstdint>

namespace v41::up5 {

inline constexpr uint32_t kMaxActionsPerSlot     = 64u;
inline constexpr uint32_t kMaxRPerSlot           = 32u;
inline constexpr uint32_t kMaxSnaps              = 32u;
inline constexpr uint32_t kMaxDomainSegments     = 16u;
inline constexpr uint32_t kCalibBins             = 10u;
inline constexpr uint32_t kBssWindowSize         = 64u;
inline constexpr float    kBssCollapseThreshold  = 0.02f;
inline constexpr float    kCusumThreshold        = 1.80f;
inline constexpr float    kCusumBoostLr          = 0.45f;
inline constexpr float    kBaseLr                = 0.08f;

// ============================================================================
// 1. ANALYTICAL BASE-RT2 COST MODEL & TILE LATTICE
// ============================================================================
struct BaseRt2Config {
    float block_size       = 16.0f;
    float max_ctx_weight   = 0.5f;
    float verify_ema_scale = 1.0f;
};

float base_rt2_verify_ms(
    uint32_t batch_size,
    uint32_t m_total,
    float mean_ctx,
    float max_ctx,
    float max_ctx_weight,
    bool is_stochastic,
    bool has_tree,
    float verify_ema_scale = 1.0f);

float draft_dfly2_native_ms(
    uint32_t b_draft,
    uint32_t k1_cap,
    uint32_t block_size = 16u);

uint32_t build_tile_lattice_13(
    uint32_t batch_size,
    uint32_t m_hard_cap,
    uint32_t out_snaps[kMaxSnaps]);

// ============================================================================
// 2. UNIFIED p=9 RLS + 40-CELL (8x5x8) RESIDUAL LUT (EXACT 2,000 B STATE)
// ============================================================================
struct RlsSerializedState {
    double theta[kUp5RlsDim];
    double P[kUp5RlsDim * kUp5RlsDim];
    float  lut[kUp5LutCells * kUp5LutTileBins];
};
static_assert(sizeof(RlsSerializedState) == kUp5RlsStateBytes,
              "RlsSerializedState must match kUp5RlsStateBytes (2,000 B)");

class RlsLatencyModel9 {
public:
    explicit RlsLatencyModel9(double lambda = 0.995, double ridge = 1e-3);

    void reset(double lambda = 0.995, double ridge = 1e-3);

    static void build_features(
        uint32_t batch_size,
        uint32_t m_total,
        float mean_ctx,
        float max_ctx,
        float e_uniq,
        double out_phi[kUp5RlsDim]);

    static uint32_t b_bucket(uint32_t batch_size);
    static uint32_t max_ctx_bucket(float max_ctx);
    static uint32_t tile_bin(uint32_t m_total);
    static uint32_t lut_index(uint32_t batch_size, float max_ctx, uint32_t m_total);

    double predict_raw(
        uint32_t batch_size,
        uint32_t m_total,
        float mean_ctx,
        float max_ctx,
        float e_uniq) const;

    double predict_ms(
        uint32_t batch_size,
        uint32_t m_total,
        float mean_ctx,
        float max_ctx,
        float e_uniq,
        bool is_stochastic,
        bool has_tree,
        float max_ctx_weight = 0.5f) const;

    void update(
        uint32_t batch_size,
        uint32_t m_total,
        float mean_ctx,
        float max_ctx,
        float e_uniq,
        double observed_ms);

    const RlsSerializedState& state() const { return state_; }
    uint64_t update_count() const { return updates_; }
    float verify_ema_scale() const { return verify_ema_scale_; }
    void set_verify_ema_scale(float s);

private:
    RlsSerializedState state_{};
    double lambda_ = 0.995;
    double ridge_  = 1e-3;
    uint64_t updates_ = 0u;
    float verify_ema_scale_ = 1.0f;
};

// ============================================================================
// 3. FAST K-COUPLED HULL OPTIMIZER (ZERO HEAP ALLOC, < 25 us p99 @ B=32)
// ============================================================================
struct SlotAction {
    uint16_t m_rows      = 1u;   // Total target verify rows for this slot (>= 1)
    uint16_t k_neural_p1 = 0u;   // Neural draft tokens requested (0 = Mode A / R=1)
    uint16_t tree_nodes  = 0u;   // Tree branch nodes (>0 => has_tree=true)
    uint16_t n_loops     = 0u;   // 0 = Mode A / R=1; 1 = single-pass DFly2
    float    exp_tau     = 1.0f; // Expected emitted tokens in [1, m_rows]
};

struct SlotMenu {
    uint32_t count = 0u;
    SlotAction actions[kMaxActionsPerSlot]{};
};

struct FastHullPlan {
    uint32_t batch_size = 0u;
    uint32_t m_total    = 0u;
    uint32_t b_draft    = 0u;
    uint32_t k1_actual  = 0u;
    uint32_t ops_count  = 0u;
    bool     has_tree   = false;
    bool     slo_ok     = true;
    double   exp_tau    = 0.0;
    double   verify_ms  = 0.0;
    double   draft_ms   = 0.0;
    double   total_ms   = 0.0;
    double   tps        = 0.0;
    uint16_t chosen_idx[kUp5MaxBatch]{};
    SlotAction chosen[kUp5MaxBatch]{};
};

FastHullPlan plan_fast_k_coupled(
    const SlotMenu* menus,
    uint32_t batch_size,
    float mean_ctx,
    float max_ctx,
    bool is_stochastic,
    float slo_ms = kUp5DefaultAdaServeSloMs,
    uint32_t m_hard_cap = kUp5VerifyCaptureCapM,
    uint32_t block_size = kUp5MaxBlockSize,
    float max_ctx_weight = 0.5f,
    const RlsLatencyModel9* rls = nullptr,
    float e_uniq = 0.0f);

// ============================================================================
// 4. UNCENSORED HierPlatt + ONLINE LOGISTIC CALIBEATING + CUSUM + BSS <= 0.02
// ============================================================================
struct CalibBankState {
    double a = 1.0;
    double b = 0.0;
    double bin_count[kCalibBins]{};
    double bin_pos[kCalibBins]{};
    double cusum_pos = 0.0;
    double cusum_neg = 0.0;
    double brier_ema = 0.25;
    double ref_p_ema = 0.50;
    double ref_brier_ema = 0.25;
    uint64_t n_obs = 0u;
    uint64_t cusum_resets = 0u;
    uint64_t bss_trips = 0u;
    uint32_t boost_steps = 0u;
    bool     bss_fallback_active = false;
    // Rolling ring for exact window Brier Skill Score
    float    ring_p[kBssWindowSize]{};
    float    ring_y[kBssWindowSize]{};
    uint32_t ring_head = 0u;
    uint32_t ring_len  = 0u;
};

struct CalibPredictResult {
    float prob = 0.5f;
    float bss  = 0.0f;
    bool  bss_fallback_active = false;
};

class UncensoredHierPlattCalibeater {
public:
    UncensoredHierPlattCalibeater();

    void reset();

    // Returns calibrated probability + live BSS + fallback state.
    CalibPredictResult predict(
        uint32_t domain_seg,
        float conf_logit,
        bool is_stochastic) const;

    // Single-position observation. Strictly skips Mode A and grammar-forced tokens!
    // Returns true iff the observation was accepted into calibration state.
    bool observe(
        uint32_t domain_seg,
        float conf_logit,
        bool accepted,
        bool is_stochastic,
        bool is_mode_a,
        bool is_grammar_forced);

    // Right-censoring-safe prefix observation:
    // ONLY observes positions j in [0, min(k_used, n_logits, acc_draft + 1)).
    // Never labels unverified tokens (j > acc_draft) as rejected!
    // Returns number of positions actually observed.
    uint32_t observe_prefix(
        uint32_t domain_seg,
        const float* conf_logits,
        uint32_t n_logits,
        uint32_t k_used,
        uint32_t acc_draft,
        bool is_stochastic,
        bool is_mode_a,
        bool is_grammar_forced);

    float bss(uint32_t domain_seg, bool is_stochastic) const;
    const CalibBankState& bank(uint32_t domain_seg, bool is_stochastic) const;
    uint64_t skipped_mode_a() const { return skipped_mode_a_; }
    uint64_t skipped_grammar() const { return skipped_grammar_; }
    uint64_t skipped_censored() const { return skipped_censored_; }

private:
    static uint32_t bank_index(uint32_t domain_seg, bool is_stochastic);
    static float sigmoid(double x);
    static uint32_t prob_bin(float p);
    static double compute_window_bss(const CalibBankState& st);

    CalibBankState banks_[kMaxDomainSegments * 2u]{};
    uint64_t skipped_mode_a_   = 0u;
    uint64_t skipped_grammar_  = 0u;
    uint64_t skipped_censored_ = 0u;
};

// ============================================================================
// 5. BETTER-WHEEL E2 ZERO-BOOKKEEPING K=0 WAKE-UP STATE MACHINE (RT2-D5-07)
// ============================================================================
enum class K0WakeReason : uint8_t {
    None      = 0u,
    SamModeA  = 1u, // Tier 0: SAM/SA >= 4 (0.00 ms neural draft)
    Struct    = 2u, // Tier 1: </think>, {, [, ```, grammar forced, new request
    DeltaH1   = 3u, // Tier 2: -DeltaH_1 < -0.55 w/ hysteresis & non-resetting cooldown
    Periodic  = 4u, // Tier 3: exp backoff 8->512 (or min(..., N_cap=69))
    ConfirmR3 = 5u, // Follow-up R=3 confirmation after R_probe=2 hit
};

struct K0WakeDecision {
    bool         wake          = false;
    uint8_t      r_probe       = 1u;   // 0 = Mode A, 1 = stay AR, 2 = cheap probe, 3 = confirm/struct
    bool         reset_backoff = false;
    K0WakeReason reason        = K0WakeReason::None;
};

struct K0WakeInputs {
    float    h1_cur               = 0.0f;  // exact log(S) - U/S in active (T, filter) domain
    uint32_t sam_sa_match_len     = 0u;
    bool     struct_tag_hit       = false;
    bool     grammar_forced_entry = false;
    bool     new_request          = false;
};

class K0WakeController {
public:
    explicit K0WakeController(uint32_t n_cap_stealth = 0u);

    void reset(uint32_t n_cap_stealth = 0u);
    void trip(float init_h1 = 0.0f);
    K0WakeDecision step(const K0WakeInputs& in);
    void observe_probe_outcome(K0WakeReason reason, uint32_t acc_draft, bool confirm_hit_ok = true);

    bool     tripped() const { return tripped_; }
    uint32_t steps_in_trip() const { return steps_in_trip_; }
    uint32_t fail_streak() const { return fail_streak_; }
    uint32_t delta_fail_streak() const { return delta_fail_streak_; }
    uint32_t probe_interval() const { return probe_interval_; }
    uint32_t delta_cooldown() const { return delta_cooldown_; }
    uint32_t n_cap_stealth() const { return n_cap_stealth_; }
    bool     h1_delta_armed() const { return h1_delta_armed_; }
    bool     confirm_r3_pending() const { return confirm_r3_pending_; }
    float    h1_ema_slow() const { return h1_ema_slow_; }

    // Setters for deterministic test parity checks
    void set_n_cap_stealth(uint32_t n_cap) { n_cap_stealth_ = n_cap; }

private:
    bool     tripped_            = false;
    bool     h1_ema_init_        = false;
    bool     h1_delta_armed_     = true;
    bool     confirm_r3_pending_ = false;
    uint32_t steps_in_trip_      = 0u;
    uint32_t fail_streak_        = 0u;
    uint32_t delta_fail_streak_  = 0u;
    uint32_t probe_interval_     = kUp5K0MinProbeInterval;
    uint32_t delta_cooldown_     = 0u;
    uint32_t n_cap_stealth_      = 0u; // 0 = E2 default; 69 = R2 1.0% stealth bound
    float    h1_ema_slow_        = 0.0f;
};

} // namespace v41::up5
