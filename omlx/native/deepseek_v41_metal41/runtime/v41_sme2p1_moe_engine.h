// SPDX-License-Identifier: MIT
// Campaign UP-1 Pillar 12 (UP1-P12): Production SME2p1 Dual-Kernel MoE Engine
//
// Final v3 Binding Contract (PILLARS_LOCKED_20261225T200623Z_up1-m5-hyper-kernels_v3.md):
//   1. Chunked FMOPA za.h (FEAT_SME_F16F16, K_c=512 -> FP32, 46.92 dB true 1-step FP16 SQNR):
//        - Covers ALL 80/80 MoE tensors: L0..L35 B2_14S2 (72/80) AND L36..L39 C4 [113..128] (8/80)
//        - ZERO activation quantization, ZERO Omega bypass, exact IEEE FP16 weights (s_w=2^-3 B2 / 2^(sc-127) C4)
//        - Overflow-proof per-chunk power-of-2 X shift: K_c * M_x * M_w <= 49,152 < 65,504
//        - In-stream SME2 LUTI4 + fmul cuts helper->SME L2 transit 4x (67.50 -> 17.14 MiB/exp)
//   2. In-L1d SMOPA za.s (K_s=1024, L0..L35 72/80 B2 ONLY):
//        - All-4-tile MOVAZ (w12..w15), ld1rw row-scale broadcast, in-L1d Omega correction
//        - Uses L1 MAD proxy threshold (10 * mean(|x|)), NEVER the unreachable 8*sigma > 2% trigger
//        - Automatic row/layer fallback to chunked FMOPA za.h when layer >= 36, C4, L39 W2, or rho >= 0.4%
//   3. Mandatory "v0".."v31" clobbers on EVERY smstart/smstop asm block, .arch_extension sme2p1,
//      fixed dlsym(RTLD_DEFAULT, "dispatch_apply_cluster") (NO leading underscore!).
//   4. Super-cluster producer-consumer (6T-8T, 1 expert at a time per Super cluster), direct BF16
//      y_sorted writes (3.22 MiB activation L2), and budget-capped [64..128] sweet-spot expert selection.
//   5. Pure-C++20 Pre-Queued 21-CB (20L CED) / 41-CB (40L) MTL4 cooperative plan builder & invariants:
//        - Trailing barrierAfterStages(Dispatch|Blit, Dispatch|Blit, Device) before GPU<->GPU ser_ev
//        - Split scatter -> barrier(Device|ResourceAlias) -> 1-TG ring_doorbell (NO barrier after doorbell!)
//        - L0/13/36..38 prologues (hc_post_ffn[l-1] + engram[l] / capture_h4_mean[l])
//        - dmb ish (or dmb sy sweepable in Gate 1) + ev_cpu_done signaling.

#pragma once

#include "../include/v41_metal41_abi.h"
#include "../moe/moe_c4_b2_pack.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace omlx::v41::sme2p1 {

// ============================================================================
// 1. CONFIGURATION & KERNEL SELECTION
// ============================================================================

enum class Sme2p1KernelMode : uint8_t {
    kOff       = 0u, // Disabled (default until W0-7 verifies silicon winner)
    kAuto      = 1u, // Select fastest verified path (FMOPA za.h on 80/80 or SMOPA L0..L35 w/ FMOPA fallback)
    kFmopaZah  = 2u, // Chunked FMOPA za.h (K_c=512 -> FP32, covers ALL 80/80 B2+C4 tensors)
    kSmopa     = 3u, // In-L1d SMOPA za.s (K_s=1024, L0..L35 72/80 B2 w/ row-FMOPA fallback)
    kBfmopaZas = 4u, // NP-7 baseline comparator for W0-7 race (BFMOPA za.s)
};

enum class CoopBarrierMode : uint8_t {
    kDmbIsh = 0u, // Inner Shareable (default per v3 spec)
    kDmbSy  = 1u, // Full System (swept in Gate 1)
};

inline constexpr uint32_t kSmeExpertMeMinSweet = 64u;
inline constexpr uint32_t kSmeExpertMeMaxSweet = 128u;
inline constexpr uint32_t kSmeDefaultMaxCpuExperts = 32u;
inline constexpr uint32_t kSmeAbsoluteMaxCpuExperts = 128u;
inline constexpr float    kSmeDefaultOutlierMult = 10.0f;      // L1 proxy: 10 * mean(|x|), NEVER 8*sigma > 2%
inline constexpr float    kSmeSmopaFallbackRho   = 0.004f;     // Route >= 0.4% outlier rows to FMOPA za.h
inline constexpr float    kSmeF16AccumSafeProd   = 49152.0f;   // 1.33x headroom below IEEE FP16 max 65,504
inline constexpr float    kSmeB2WeightScalePow2  = 64.0f;      // s_w = 2^6 = 64 maps B2 [0..12] -> [0.125..12] w/ 2^-3
inline constexpr float    kSmeB2WeightMaxNorm    = 6.0f;       // E2M1_max * 2^(3-3) = 6.0 inside FP16
inline constexpr size_t   kSmeDirectBf16YMiBNum  = 3375104u;   // ~3.22 MiB activation L2 (M_e=64..128, D=5120)

struct Sme2p1EngineConfig {
    Sme2p1KernelMode mode = Sme2p1KernelMode::kOff;
    uint32_t fmopa_k_chunk = 512u;            // {256, 512, 1024}
    uint32_t smopa_k_chunk = 1024u;           // {256, 512, 1024}
    uint32_t clusters = 2u;                   // {1, 2} Super clusters
    uint32_t threads_per_cluster = 4u;        // {2, 3, 4} -> 6T or 8T Super-Cluster PC
    uint32_t cpu_expert_budget = 0u;          // 0 = disabled/auto-disabled unless >0; capped at 128
    uint32_t sweet_min_tokens = kSmeExpertMeMinSweet; // 64
    uint32_t sweet_max_tokens = kSmeExpertMeMaxSweet; // 128
    bool     use_instream_luti4 = true;       // SME2 LUTI4 + fmul cuts helper->SME L2 transit 4x
    bool     prefer_smopa_l0_35 = false;      // Used when mode == kAuto after W0-7 picks winner
    float    outlier_mult = kSmeDefaultOutlierMult;
    float    smopa_fallback_rho = kSmeSmopaFallbackRho;
    float    deadline_ms = 24.0f;             // Overrun guard: drops E_cpu=0 on next step
    CoopBarrierMode barrier_mode = CoopBarrierMode::kDmbIsh;

    bool enabled() const {
        return mode != Sme2p1KernelMode::kOff && cpu_expert_budget > 0u;
    }

    static Sme2p1EngineConfig from_env();
};

// ============================================================================
// 2. PURE-C++20 MATHEMATICAL & DISPATCH HELPERS (CROSS-PLATFORM TESTABLE)
// ============================================================================

// True 1-step IEEE FP16 accumulation SQNR (dB): SNR = 6 / (u^2 * K_c), u = 2^-11.
// Corrects the +11.2 dB bug in analyze_smopa_sqnr_kld_and_models.py:145-147.
double expected_fmopa_zah_sqnr_db(uint32_t k_chunk);

// Compute overflow-proof power-of-2 shift exponent e_x >= 0 such that
//   k_chunk * (amax_chunk * 2^-e_x) * w_max <= kSmeF16AccumSafeProd (49,152 < 65,504).
// Zero mantissa rounding! Multiply chunk output back by ldexpf(1.0f, e_x).
int compute_fp16_chunk_pow2_shift(float amax_chunk, uint32_t k_chunk, float w_max = kSmeB2WeightMaxNorm);

// Select effective kernel for a specific layer/tensor/row outlier rate.
//   - L36..L39 (C4 [113..128]), L39 W2 (base=120 RegBM_M2_O1), or rho >= 0.4% -> ALWAYS FMOPA za.h
//   - L0..L35 B2_14S2 with rho < 0.4% -> SMOPA when requested
Sme2p1KernelMode resolve_tensor_kernel(
    const Sme2p1EngineConfig& cfg,
    uint32_t layer_idx,
    bool is_w2,
    uint8_t moe_scale_mode_byte,
    float outlier_rho);

// Budget-capped [sweet_min_tokens..sweet_max_tokens] expert selector.
// Writes cpu_mask[0..num_experts-1] (1 = CPU, 0 = GPU) and returns ordered list of CPU expert IDs.
// Experts are prioritized by proximity to the [64..128] sweet spot, never exceeding budget.
std::vector<uint32_t> select_cpu_experts(
    const uint32_t* expert_counts,
    uint32_t num_experts,
    const Sme2p1EngineConfig& cfg,
    uint8_t* out_cpu_mask);

// ============================================================================
// 3. PRE-QUEUED 21-CB (20L CED) / 41-CB (40L) COOPERATIVE PROTOCOL PLAN
// ============================================================================

struct CoopCbPlanEntry {
    uint32_t cb_index = 0u;
    bool     is_final_cb = false;
    bool     wait_cpu_done_before = false;
    bool     run_step1_prologue = false;
    bool     run_combine_prev_layer = false;
    bool     run_mhc_post_prev_layer = false; // True at L0/13 post (CB[1], CB[14]) & L36..38 post (CB[37..39])
    bool     run_engram_prologue = false;     // True at CB[1], CB[14]
    bool     run_capture_h4_mean = false;     // True at CB[37..39] for 40L
    bool     run_layer_body = false;          // True for CB[0..L-1]
    bool     split_scatter_barrier_doorbell = false;
    bool     barrier_after_doorbell = false;  // MUST ALWAYS BE FALSE!
    bool     trailing_barrier_before_ser_ev = false; // MUST BE TRUE for CB[0..L-1]!
    bool     signal_ser_ev = false;
    bool     wait_ser_ev_next = false;
    bool     wait_cpu_done_after = false;     // True for CB[0..L-1], FALSE for CB[L]!
    bool     signal_ev_gpu_done = false;      // True ONLY for CB[L]
    uint32_t layer_idx = 0u;                  // Valid when run_layer_body == true
};

// Build the exact deadlock-free (num_layers + 1)-CB cooperative execution plan:
//   - num_layers = 20 (CED) -> 21 CBs (CB[0..20])
//   - num_layers = 40 (full) -> 41 CBs (CB[0..40])
std::vector<CoopCbPlanEntry> build_coop_cb_plan(
    uint32_t num_layers,
    const std::vector<uint32_t>& engram_layers = {1u, 14u},
    const std::vector<uint32_t>& capture_layers = {37u, 38u, 39u});

// Verify every structural deadlock-freedom & ordering invariant of a cooperative CB plan.
bool validate_coop_cb_plan(
    const std::vector<CoopCbPlanEntry>& plan,
    uint32_t num_layers,
    std::string* out_error = nullptr);

// ============================================================================
// 4. HARDWARE PROBES & PRODUCTION EXECUTION ENGINE
// ============================================================================

struct Sme2p1Capabilities {
    bool smstart_canary_ok = false;       // Verified "v0".."v31" clobber preserves live FP vars
    bool fmopa_zah_movaz_ok = false;      // FEAT_SME_F16F16 + SME2p1 movaz on .h tiles
    bool luti4_zt0_ok = false;            // SME2 LUTI4 + zt0 no SIGILL
    bool dispatch_apply_cluster_ok = false; // dlsym(RTLD_DEFAULT, "dispatch_apply_cluster") (NO leading _)
    bool sme_available = false;
};

struct CpuLayerMoeArgs {
    uint32_t layer_idx = 0u;
    uint8_t  moe_scale_mode_byte = 0u;    // Nibble-split w13 | (w2 << 4)
    uint8_t  c4_exp_base_w13 = kC4ExpBaseDefault;
    uint8_t  c4_exp_base_w2  = kC4ExpBaseDefault;
    uint32_t num_experts = kNumExperts;
    float    swiglu_limit = 10.0f;

    // Weight pointers (packed C4 or B2 tiles + optional 14S2/14B2 escape directory)
    const uint32_t* w13_tiles = nullptr;
    const uint32_t* w2_tiles = nullptr;
    const uint8_t*  w13_b2_csr = nullptr;
    const uint8_t*  w2_b2_csr = nullptr;

    // Shared UMA activation pointers (direct BF16 x_sorted / y_sorted!)
    const uint16_t* x_sorted_bf16 = nullptr;  // [M_slots + 64, kDim] BF16
    uint16_t*       y_sorted_bf16 = nullptr;  // [M_slots + 64, kDim] BF16
    const float*    rw_sorted = nullptr;      // [M_slots] routing weight
    const uint32_t* expert_counts = nullptr;  // [num_experts]
    const uint32_t* expert_offsets = nullptr; // [num_experts]

    // Experts assigned to CPU for this layer
    const uint32_t* cpu_expert_ids = nullptr;
    uint32_t        num_cpu_experts = 0u;
};

struct CpuLayerExecStats {
    uint32_t experts_run = 0u;
    uint32_t experts_fmopa = 0u;
    uint32_t experts_smopa = 0u;
    uint32_t experts_bfmopa = 0u;
    uint32_t rows_fallback_fmopa = 0u;
    bool     deadline_overrun = false;
    double   elapsed_ms = 0.0;
};

// Emit UMA release barrier on CPU strictly before setting ev_cpu_done.signaledValue.
void emit_cpu_uma_release(CoopBarrierMode mode);

// Pure-CPU FMOPA za.h vs SMOPA za.s vs BFMOPA za.s benchmark result.
struct PureCpuBenchResult {
    Sme2p1Capabilities caps{};
    double fmopa_zah_1t_ms = 0.0;
    double fmopa_zah_1t_tflops = 0.0;
    double smopa_1t_ms = 0.0;
    double smopa_1t_tops = 0.0;
    double bfmopa_1t_ms = 0.0;
    double bfmopa_1t_tflops = 0.0;
    double fmopa_zah_pc_ms = 0.0;
    double fmopa_zah_pc_tflops = 0.0;
    double smopa_pc_ms = 0.0;
    double smopa_pc_tops = 0.0;
    double fmopa_zah_hw_sqnr_db_k512 = 0.0;
    double fmopa_zah_c4_sqnr_db_k512 = 0.0;
    double smopa_outlier_sqnr_db = 0.0;
    double smopa_l1_mad_det_pct = 0.0;
    double x_bf16_to_f16_pack_ms = 0.0;
    double neon_swiglu_bf16_ms = 0.0;
    std::string winner; // "fmopa_zah" or "smopa"
};

class Sme2p1MoeEngine {
public:
    Sme2p1MoeEngine();
    explicit Sme2p1MoeEngine(const Sme2p1EngineConfig& cfg);
    ~Sme2p1MoeEngine();

    Sme2p1MoeEngine(const Sme2p1MoeEngine&) = delete;
    Sme2p1MoeEngine& operator=(const Sme2p1MoeEngine&) = delete;

    const Sme2p1EngineConfig& config() const { return cfg_; }
    void set_config(const Sme2p1EngineConfig& cfg) { cfg_ = cfg; }
    const Sme2p1Capabilities& capabilities() const { return caps_; }

    // Probe hardware SME2p1 ISA & safety canaries once.
    const Sme2p1Capabilities& init_capabilities();

    // Execute all CPU-assigned experts for one layer, writing direct BF16 rows into y_sorted_bf16.
    // Streams 1 expert at a time per Super cluster (stays within 16 MiB Super L2 + 3.22 MiB activation L2).
    CpuLayerExecStats run_layer_experts(const CpuLayerMoeArgs& args);

    // Run standalone pure-CPU FMOPA za.h vs SMOPA za.s vs BFMOPA za.s micro-benchmark + SQNR check.
    PureCpuBenchResult run_pure_cpu_fmopa_vs_smopa_bench(int reps = 10, int pc_jobs = 16);

    // Low-level single-expert runner (production SME2p1 hardware kernels on Apple Silicon:
    //   kern_fmopa_zah_chunked_fp32 + hoisted SME2 LUTI4+fmul (128/128 blocks) + pack_x_bf16_to_f16_scaled,
    //   kern_smopa_all4_movaz + in-L1d Omega, kern_bfmopa_zas_all4_movaz,
    //   run_swiglu_neon_bf16, and 6T-8T Super-Cluster PC with QOS_CLASS_USER_INTERACTIVE).
    // Writes BF16 row outputs weighted by rw_sorted[row_off + m].
    void run_single_expert(
        const CpuLayerMoeArgs& args,
        uint32_t expert_id,
        uint32_t row_off,
        uint32_t m_count,
        Sme2p1KernelMode mode,
        CpuLayerExecStats& stats);

    // Exact scalar mathematical oracle (strictly for unit tests & W0-7 Gate 2 parity harness).
    void run_single_expert_scalar_oracle(
        const CpuLayerMoeArgs& args,
        uint32_t expert_id,
        uint32_t row_off,
        uint32_t m_count,
        Sme2p1KernelMode mode,
        CpuLayerExecStats& stats);

    // Unpack a B2 (14S2/14B2) or C4 tile into exact IEEE 754 float32 weights for parity verification.
    static void decode_w13_expert_row_f32(
        const uint32_t* w13_tiles,
        const uint8_t*  w13_b2_csr,
        bool is_b2,
        uint8_t c4_exp_base,
        uint32_t expert_id,
        uint32_t is_w3,
        uint32_t row,
        float* out_row_f32);

    static void decode_w2_expert_row_f32(
        const uint32_t* w2_tiles,
        const uint8_t*  w2_b2_csr,
        bool is_b2,
        uint8_t c4_exp_base,
        uint32_t expert_id,
        uint32_t row,
        float* out_row_f32);

private:
    Sme2p1EngineConfig cfg_{};
    Sme2p1Capabilities caps_{};
    bool caps_probed_ = false;
    bool last_step_overran_ = false;
};

} // namespace omlx::v41::sme2p1
