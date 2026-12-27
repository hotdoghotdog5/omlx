// SPDX-License-Identifier: MIT
// Campaign UP-5 Pillar UP5-P3:
//   Zero-Alloc C++20 (< 40 us) Dual-Regime Diffusion Tree Builder & RelLog AO-GBV Engine
//
// Provenance:
//   - PILLARS_LOCKED_20261225T180000Z_up5-dflash2-dfly2-tau8_v3.md (UP5-P3, Section 0.1 #4e/#5)
//   - RT2-D4 REPORT.md (RT2-D4-04..08, 19, 20, 24) & workers/{w01, w04, w05}.md
//
// Hard Contracts:
//   - Zero edits to frozen v41_metal41_abi.h (included read-only).
//   - Zero heap allocations (malloc/new/std::vector) on hot build/verify paths.
//   - CompactQRow: alignas(128), 512 B exact (4.0 x 128 B Apple Silicon cachelines).
//   - TreeHSDInput: _pad[116], offsetof(q_rows) == 6,784 B (multiple of 128 B).
//   - TreeWorkerScratch: _pad[62], 24,704 B exact (193 x 128 B lines, 0 B implicit pad).
//   - Dfly2TreeArena: 417,024 B (407.25 KiB exact), static_assert verified.
//   - F9-fixed Tree HSD: all RRSw (is_graft_det=0) slots reserved strictly before drawing s0;
//     canonical child order [spine (is_spine_first=1), ...RRSw..., ...det_graft...].
//   - RelLog AO-GBV (K=2..4): subtraction-free suffix_q, scale-invariant (log_y, log_g)
//     recursion with log_y <= 0 clamp, retain Q=0 & P>0 mass, (side, -idx_ord) rank tuples,
//     aug_id = tok | (coin << 24), rescaled FP64 closed-form K=2, >=53-iter bisection K=3..4,
//     hard-contracted to Q_short (K_cand >= 32), dynamically regime-gated (tau >= 7.0).
//   - Binding Pass-2 T>0 law: any fork v or root-of-Pass-2 fork f_root depending on C_{i+2:L}
//     or w_{2:H} enforces is_graft_det = 1 + fresh U^(2).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../include/v41_metal41_abi.h"
#include "o3b_spec_host.h"

namespace o3b::spec::dfly2 {

inline constexpr uint32_t kDflyMaxFastB        = kP9DsparkMaxReadoutB; // 32u
inline constexpr uint32_t kDflyMaxDraftLenL    = 32u;
inline constexpr uint32_t kDflyMaxCandK        = 32u;                  // K_cand <= 32u
inline constexpr uint32_t kDflyMaxTargetSupport = 512u;                // O3B-P4 sparse S <= 512u
inline constexpr uint32_t kDflyMaxAugK         = 2u * kDflyMaxCandK;   // 64u (2 * K_cand)
inline constexpr uint32_t kDflyMaxTreeNodes    = kVerifyMaxTreeNodes;  // 64u (uint64_t anc_mask)
inline constexpr uint32_t kDflyMaxTotalM       = kVerifyMetaCapM;      // 512u
inline constexpr uint32_t kDflyHeapCap         = 128u;                 // 2.0 KiB L1-hot
inline constexpr uint32_t kDflyMaxWfItems      = 2048u;                // B=32 * N=64
inline constexpr uint32_t kDflyMaxCandSlots    = 256u;
inline constexpr uint16_t kDflyInvalidIdx      = 0xFFFFu;
inline constexpr uint32_t kNumTileSnapCliffs   = 13u;

// Unified v3 13-point NAX tile lattice
inline constexpr std::array<uint32_t, kNumTileSnapCliffs> kNaxTileSnaps = {
    16u, 32u, 48u, 64u, 96u, 128u, 144u, 160u, 192u, 256u, 320u, 384u, 512u
};

// RelLog AO-GBV constants (RT2-D4-05..07, RT2-D4-20)
inline constexpr uint32_t kGbvMinCandK         = 32u;
inline constexpr uint32_t kGbvMinPathsK        = 2u;
inline constexpr uint32_t kGbvMaxPathsK        = 4u;
inline constexpr double   kGbvRegimeMinTau     = 7.0;
inline constexpr uint32_t kGbvCoinShift        = 24u;
inline constexpr uint32_t kGbvTokMask          = 0x00FFFFFFu;
inline constexpr uint32_t kGbvBisectIters      = 60u; // >= 53 IEEE-754 mantissa bits
inline constexpr double   kGbvShortcutLogDiff  = -37.0;

// Wave-1 / Wave-2 1P BFS-HC block_keys bounds (RT2-D4-24)
inline constexpr uint32_t kWave1BfsHcMaxL      = 5u;  // DFly2-B6 block_size=6 (slots 1..5)
inline constexpr uint32_t kAcorrMaxBlockSlots  = 16u; // DFly2 acorr_max_block_slots (slots 1..15)
inline constexpr uint32_t kBlockKeyBytesPerRow = 1024u; // 512 * BF16 = 1 KiB/slot (6 KiB/branch @ B6)

enum class TreeSourceKind : uint8_t {
    kRoot        = 0u,
    kDiffusion   = 1u,
    kEdgeCond    = 2u, // DFlash2 1-GEMM A_i B_i^T / DFly2 / DSpark greedy bigram
    kSamSaGraft  = 3u, // SASAMSlotResult (Mode A or secondary graft)
    kCanonBpe    = 4u, // Canonical-BPE boundary/continuation graft
    kPass2Fork   = 5u, // Pass-2 fork / f_root (ALWAYS is_graft_det=1!)
};

enum class F9PriorMode : uint8_t {
    kOneMinusMaxQ0   = 0u, // (1 - max_v Q_0(v)), realization-independent
    kOneMinusQC1     = 1u, // (1 - Q_0(c_1)) using fixed prior anchor c_1 (mode/hint)
    kPlattConfRaw    = 2u, // Platt-calibrated conf_raw[depth] (realization-independent)
};

enum class VerifierRegime : uint8_t {
    kTreeHsd     = 0u, // Exact F9-fixed Tree HSD + RRSw + spines=1
    kRelLogAoGbv = 1u, // Exact RelLog AO-GBV (K=2..4, Q_short K_cand>=32, tau>=7.0)
};

// ============================================================================
// Stateless Philox4x32-10 RNG (bit-identical across 1T/4T/8T/16T)
// ============================================================================

struct Philox4 {
    uint32_t v[4];
};

Philox4 philox4x32_10(uint64_t key, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3) noexcept;

// Exact 53-bit IEEE-754 FP64 uniform in [0, 1)
double philox_uniform_fp64(
    uint64_t rng_seed,
    uint32_t slot_id,
    uint32_t step_id,
    uint32_t node_idx,
    uint32_t draw_group) noexcept;

// ============================================================================
// NEON FP64 exp_fp64 & Neumaier Summation (zero heap alloc)
// ============================================================================

double neumaier_sum_fp64_inline(const double* data, size_t n) noexcept;
double exp_fp64_scalar(double x) noexcept;
void exp_fp64_batch(const double* in, double* out, size_t n) noexcept;

// ============================================================================
// 1. CompactQRow (alignas(128), 512 B exact = 4.0 x 128 B cachelines)
// ============================================================================

struct alignas(128) CompactQRow {
    double   probs[kDflyMaxCandK]; // off   0..255 (256 B): sum == 1.0 (|err| <= 1e-14)
    int32_t  ids[kDflyMaxCandK];   // off 256..383 (128 B): -1 = unused pad
    double   tail_mass;            // off 384..391 (  8 B): max(0, 1 - sum_K q_full)
    double   lse_full;             // off 392..399 (  8 B): full-vocab LSE
    double   lse_shortlist;        // off 400..407 (  8 B): shortlist LSE_K
    double   max_prob_full;        // off 408..415 (  8 B): realization-independent max_V q
    double   prob_sum_check;       // off 416..423 (  8 B): Neumaier sum check
    uint32_t len;                  // off 424..427 (  4 B): active entries in [0..32]
    uint32_t flags;                // off 428..431 (  4 B): bit0=valid, bit1=tail_trunc, bit2=filtered, bit3=q_short_exact
    uint8_t  _pad[80];             // off 432..511 ( 80 B): explicit zero-pad to 512 B
};
static_assert(sizeof(CompactQRow) == 512, "CompactQRow must be 512 B exact (4x128 B)");
static_assert(alignof(CompactQRow) == 128, "CompactQRow must be alignas(128)");
static_assert(std::is_standard_layout_v<CompactQRow> && std::is_trivially_copyable_v<CompactQRow>);

inline constexpr uint32_t kQRowFlagValid       = (1u << 0);
inline constexpr uint32_t kQRowFlagTailTrunc   = (1u << 1);
inline constexpr uint32_t kQRowFlagFiltered    = (1u << 2);
inline constexpr uint32_t kQRowFlagShortExact  = (1u << 3);

// ============================================================================
// 2. GraftDescriptor (alignas(64), 64 B exact)
// ============================================================================

struct alignas(64) GraftDescriptor {
    const int32_t* sa_sam_tokens;           // off  0 (8 B)
    const int32_t* bpe_tokens;              // off  8 (8 B)
    double         sa_sam_p_emp;            // off 16 (8 B)
    int32_t        sa_sam_mlen;             // off 24 (4 B)
    int32_t        sa_sam_range;            // off 28 (4 B)
    uint16_t       sa_sam_len;              // off 32 (2 B)
    uint16_t       bpe_len;                 // off 34 (2 B)
    uint16_t       bpe_anchor_hint;         // off 36 (2 B): 0xFFFF => longest matching prefix
    uint8_t        mode_a_triggered;        // off 38 (1 B)
    uint8_t        sa_sam_widened;          // off 39 (1 B)
    uint8_t        allow_prefix_fuse;       // off 40 (1 B)
    uint8_t        allow_full_det_takeover; // off 41 (1 B)
    uint8_t        pass2_uses_future_spine; // off 42 (1 B): forces is_graft_det=1!
    uint8_t        is_f_root_pass2;         // off 43 (1 B): Pass-2 f_root (o3b:879-893) -> is_graft_det=1!
    uint8_t        _pad[20];                // off 44..63
};
static_assert(sizeof(GraftDescriptor) == 64 && alignof(GraftDescriptor) == 64);
static_assert(std::is_standard_layout_v<GraftDescriptor> && std::is_trivially_copyable_v<GraftDescriptor>);

// ============================================================================
// 3. DiffusionTopKInput (alignas(64), 256 B exact)
// ============================================================================

struct alignas(64) DiffusionTopKInput {
    const int32_t*         tok_ids;                 // off   0: [B, L, K] (or ragged cand slots)
    const float*           log_probs;               // off   8: [B, L, K] full-vocab z - lse_full
    const float*           lse_full;                // off  16: [B, L] optional
    const float*           edge_scores;             // off  24: [B, L, K] optional precomputed bigram scores
    const int32_t*         level_offsets;           // off  32: [L + 1] optional ragged offsets
    const int32_t*         parent_slot_ids;         // off  40: [B, total_cand_slots] optional
    // Optional Wave-2 1-GEMM A_i B_i^T bilinear codebook inputs (NO Viterbi!)
    const float*           hidden_proj;             // off  48: [B, L, D_cb] optional
    const float*           pred_codebook;           // off  56: [V_cb, D_cb] optional
    const float*           succ_codebook;           // off  64: [V_cb, D_cb] optional
    // Realization-independent quality / calibration signals
    const float*           pos_entropy;             // off  72: [B, L] optional
    const float*           conf_raw;                // off  80: [B, L] optional
    // Per-request state
    const int32_t*         root_tokens;             // off  88: [B]
    const int32_t*         slot_ids;                // off  96: [B]
    const int32_t*         base_pos;                // off 104: [B]
    const uint8_t*         is_stochastic_row;       // off 112: [B] optional
    const float*           temperature_row;         // off 120: [B] optional
    const float*           top_p_row;               // off 128: [B] optional
    const uint32_t*        top_k_row;               // off 136: [B] optional
    const float*           min_p_row;               // off 144: [B] optional
    const float*           tau_est_row;             // off 152: [B] optional per-row tau estimate
    const int32_t*         prior_c1_row;            // off 160: [B] optional fixed anchor c_1 for F9
    const GraftDescriptor* grafts;                  // off 168: [B] optional
    uint64_t               rng_seed;                // off 176: Philox4x32-10 base key
    uint32_t               step_id;                 // off 184: Philox step counter (fresh per step!)
    uint32_t               batch_size;              // off 188: B in [1..32]
    uint32_t               draft_len;               // off 192: L in [1..32]
    uint32_t               cand_k;                  // off 196: K in [1..32]
    uint32_t               frontier_w_max;          // off 200: 1 unary, W DARTree
    uint32_t               codebook_dim;            // off 204: D_cb for Wave-2 A_i B_i^T
    uint32_t               codebook_vocab;          // off 208: V_cb bounds check
    float                  temperature;             // off 212
    float                  post_softcap;            // off 216
    float                  tau_est_default;         // off 220: default tau estimate for GBV gate
    uint32_t               max_nodes_per_tree;      // off 224: [2..64]
    uint32_t               total_m_cap;             // off 228: [B..512]
    uint32_t               min_nodes_stoch;         // off 232: >= 2
    uint32_t               min_nodes_det;           // off 236: >= 1
    uint32_t               max_rrsw_per_parent;     // off 240: F9 pre-reserved RRSw slots (default 1..3)
    uint8_t                is_stochastic;           // off 244
    uint8_t                edge_is_monotone;        // off 245: 1 => DARTree nth_element fast path
    uint8_t                use_tile_snap;           // off 246
    uint8_t                enable_graft;            // off 247
    uint8_t                enable_dinkelbach;       // off 248
    uint8_t                global_parent_meta;      // off 249
    uint8_t                f9_prior_mode;           // off 250: F9PriorMode
    uint8_t                gbv_k_paths;             // off 251: 0=Tree HSD, 2..4=RelLog AO-GBV request
    uint8_t                q_short_exact;           // off 252: 1 iff Q_short carries exact shortlist
    uint8_t                pass2_uses_future_spine; // off 253: Binding Pass-2 Law global override
    uint8_t                _pad[2];                 // off 254..255
};
static_assert(sizeof(DiffusionTopKInput) == 256 && alignof(DiffusionTopKInput) == 64);
static_assert(std::is_standard_layout_v<DiffusionTopKInput> && std::is_trivially_copyable_v<DiffusionTopKInput>);

// ============================================================================
// 4. UnifiedVerifyNode (alignas(64), 64 B exact)
// ============================================================================

struct alignas(64) UnifiedVerifyNode {
    uint64_t anc_mask;       // off  0 (8 B): slot-local bitmask
    double   reach_prob;     // off  8 (8 B): realization-independent reach prob
    double   score;          // off 16 (8 B): cumulative / TAPS / DARTree score
    double   cond_q_prob;    // off 24 (8 B): Q_parent(tok) (0.0 on det graft)
    int32_t  token_id;       // off 32 (4 B): [0, kVocabSize)
    uint16_t parent_idx;     // off 36 (2 B): 0xFFFF for root 0; strictly < local_idx
    uint16_t depth_r;        // off 38 (2 B): [0..63] (< kWinSize=128)
    uint16_t local_idx;      // off 40 (2 B): [0..63]
    uint16_t global_row;     // off 42 (2 B): row_start[b] + local_idx (< 512)
    uint16_t first_child;    // off 44 (2 B): intrusive head (0xFFFF = leaf)
    uint16_t next_sibling;   // off 46 (2 B): intrusive link (0xFFFF = end)
    uint16_t src_cand_idx;   // off 48 (2 B)
    uint8_t  is_spine_first; // off 50 (1 B)
    uint8_t  is_graft_det;   // off 51 (1 B)
    uint8_t  is_rrsw_sib;    // off 52 (1 B)
    uint8_t  source_kind;    // off 53 (1 B): TreeSourceKind
    uint8_t  has_q_dist;     // off 54 (1 B)
    uint8_t  _pad[9];        // off 55..63
};
static_assert(sizeof(UnifiedVerifyNode) == 64 && alignof(UnifiedVerifyNode) == 64);
static_assert(std::is_standard_layout_v<UnifiedVerifyNode> && std::is_trivially_copyable_v<UnifiedVerifyNode>);

// ============================================================================
// 5. TreeHSDInput (alignas(128), _pad[116], 268,928 B exact)
// ============================================================================

struct alignas(128) TreeHSDInput {
    int32_t     token_ids[kDflyMaxTotalM];      // 2,048 B
    int32_t     parents[kDflyMaxTotalM];        // 2,048 B (-1 for each slot root 0)
    uint8_t     is_spine_first[kDflyMaxTotalM]; //   512 B
    uint8_t     is_graft_det[kDflyMaxTotalM];   //   512 B
    uint8_t     is_rrsw_sib[kDflyMaxTotalM];    //   512 B
    uint32_t    row_start[kMaxBatch + 1u];      // 1,028 B
    uint32_t    num_seqs;                       //     4 B
    uint32_t    total_nodes;                    //     4 B
    uint8_t     _pad[116];                      //   116 B -> offset 6,784 (53 x 128 B!)
    CompactQRow q_rows[kDflyMaxTotalM];         // 262,144 B (512 x 512 B!)
};
static_assert(offsetof(TreeHSDInput, q_rows) == 6784, "TreeHSDInput::q_rows must sit at 6,784 B");
static_assert((offsetof(TreeHSDInput, q_rows) % 128) == 0, "TreeHSDInput::q_rows 128B aligned");
static_assert(sizeof(TreeHSDInput) == 268928, "TreeHSDInput must be 268,928 B exact");
static_assert(alignof(TreeHSDInput) == 128);
static_assert(std::is_standard_layout_v<TreeHSDInput> && std::is_trivially_copyable_v<TreeHSDInput>);

// ============================================================================
// 6. VerifyCostTable (alignas(64), 192 B exact)
// ============================================================================

struct alignas(64) VerifyCostTable {
    static constexpr uint32_t kNumPts = 14u;
    std::array<uint32_t, kNumPts> m_pts = {
        1u, 4u, 8u, 16u, 32u, 48u, 64u, 96u, 128u, 144u, 192u, 256u, 384u, 512u
    };
    std::array<double, kNumPts> verify_ms = {
        17.60, 37.29, 46.00, 65.00, 78.50, 100.00, 113.00, 134.00,
        152.00, 161.00, 178.00, 214.00, 286.00, 358.00
    };
    double r1_ema_scale     = 1.0;
    double verify_ema_scale = 1.0;
    uint8_t _pad[8]         = {};

    double eval_verify_ms(uint32_t m_total) const noexcept;
    double eval_draft_ms(uint32_t batch_size, uint32_t max_depth) const noexcept;
};
static_assert(sizeof(VerifyCostTable) == 192 && alignof(VerifyCostTable) == 64);
static_assert(std::is_standard_layout_v<VerifyCostTable>);

// ============================================================================
// 7. DiffusionTreePlan (alignas(128))
// ============================================================================

struct alignas(128) DiffusionTreePlan {
    V41VerifyStageSlotHeader* stage_hdrs;
    UnifiedStepMeta*          step_meta;
    UnifiedVerifyNode*        nodes;
    TreeHSDInput*             hsd;
    uint32_t num_seqs;
    uint32_t m_total;
    uint32_t m_snapped_cap;
    uint32_t r_max_realized;
    uint32_t dinkelbach_iters;
    uint32_t total_dups_blocked;
    uint32_t total_graft_nodes;
    uint32_t stochastic_floor_clamps;
    uint32_t used_nth_element_fastpath;
    uint32_t used_heap_nodes;
    uint32_t pass2_det_forced;
    uint32_t f9_rrsw_slots_reserved;
    double   lambda_tps;
    double   expected_total_tokens;
    double   pred_verify_ms;
    double   pred_draft_ms;
    uint64_t build_ns;
    uint32_t r_per_req[kMaxBatch];
    uint8_t  regime_per_req[kMaxBatch]; // VerifierRegime
};

// ============================================================================
// 8. TreeWorkerScratch (alignas(128), _pad[62], 24,704 B exact)
// ============================================================================

struct alignas(128) TreeWorkerScratch {
    struct alignas(16) HeapEntry {
        float    priority;
        uint32_t tie_id;
        uint16_t cand_idx;
        uint16_t parent_local;
        uint16_t depth;
        uint8_t  is_prim;
        uint8_t  source;
    };
    static_assert(sizeof(HeapEntry) == 16);

    HeapEntry         heap[kDflyHeapCap];              // 2,048 B
    uint16_t          heap_size;                       //     2 B
    uint16_t          pending_sec_head[kDflyMaxTreeNodes]; // 128 B
    uint16_t          pending_sec_tail[kDflyMaxTreeNodes]; // 128 B
    uint16_t          cid_to_local[kDflyMaxCandSlots];     // 512 B
    uint8_t           child_cnt[kDflyMaxTreeNodes];        //  64 B
    uint8_t           _pad[62];                            //  62 B -> offset 2,944 (23 x 128 B!)
    UnifiedVerifyNode local_nodes[kDflyMaxTreeNodes];      // 4,096 B
    double            gain_curve[kDflyMaxTreeNodes];       //   512 B
    uint16_t          pick_order[kDflyMaxTreeNodes];       //   128 B
    double            tmp_probs[kDflyMaxCandK];            //   256 B
    double            tmp_qrem[kDflyMaxCandK];             //   256 B
    int32_t           tmp_ids[kDflyMaxCandK];              //   128 B -> offset 8,320 (65 x 128 B!)
    CompactQRow       depth_q_cache[kDflyMaxDraftLenL];    // 16,384 B -> total 24,704 B!
};
static_assert(offsetof(TreeWorkerScratch, local_nodes) == 2944, "local_nodes 128B aligned");
static_assert(offsetof(TreeWorkerScratch, depth_q_cache) == 8320, "depth_q_cache 128B aligned");
static_assert(sizeof(TreeWorkerScratch) == 24704, "TreeWorkerScratch must be 24,704 B exact");
static_assert(alignof(TreeWorkerScratch) == 128);
static_assert(std::is_standard_layout_v<TreeWorkerScratch> && std::is_trivially_copyable_v<TreeWorkerScratch>);

// ============================================================================
// 9. Dfly2TreeArena (alignas(128), 417,024 B = 407.25 KiB exact)
// ============================================================================

struct alignas(128) Dfly2TreeArena {
    struct alignas(8) WaterfillItem {
        float    gain;
        uint16_t req_idx;
        uint16_t rank;
    };
    static_assert(sizeof(WaterfillItem) == 8);

    UnifiedVerifyNode        nodes[kDflyMaxTotalM];                      //  32,768 B
    TreeHSDInput             hsd;                                        // 268,928 B
    double                   gain_curves[kDflyMaxFastB][kDflyMaxTreeNodes]; // 16,384 B
    uint32_t                 gain_len[kDflyMaxFastB];                    //     128 B
    uint32_t                 min_r[kDflyMaxFastB];                       //     128 B
    uint32_t                 max_r[kDflyMaxFastB];                       //     128 B
    WaterfillItem            wf_items[kDflyMaxWfItems];                  //  16,384 B
    V41VerifyStageSlotHeader local_stage_hdrs[kDflyMaxFastB];            //  36,864 B
    UnifiedStepMeta          local_step_meta;                            //  45,056 B
    VerifyCostTable          cost_table;                                 //     192 B
    double                   platt_params[4];                            //      32 B (a_t0, b_t0, a_tpos, b_tpos)
    uint8_t                  _pad_tail[32];                              //      32 B -> 417,024 B!
};
static_assert(sizeof(Dfly2TreeArena) == 417024, "Dfly2TreeArena must be 407.25 KiB (417,024 B) exact");
static_assert(alignof(Dfly2TreeArena) == 128);
static_assert(std::is_standard_layout_v<Dfly2TreeArena> && std::is_trivially_copyable_v<Dfly2TreeArena>);

// Helper: initialize Platt parameters to identity (a=1, b=0) without heap alloc
inline void init_arena_defaults(Dfly2TreeArena& arena) noexcept {
    arena.cost_table = VerifyCostTable{};
    arena.platt_params[0] = 1.0;
    arena.platt_params[1] = 0.0;
    arena.platt_params[2] = 1.0;
    arena.platt_params[3] = 0.0;
}

// ============================================================================
// 10. Separate Post-Verify RelLog AO-GBV Scratch & Zero-Alloc Outputs
// ============================================================================

struct alignas(128) RelLogGbvSplitOut {
    double   qG_aug[kDflyMaxAugK];     // 512 B: 2*v='+' top, 2*v+1='-' bottom
    double   P_aug[kDflyMaxAugK];      // 512 B: preserves Q=0 & P>0 mass!
    double   ly_aug[kDflyMaxAugK];     // 512 B: clamped <= 0.0
    double   lg_aug[kDflyMaxAugK];     // 512 B: relative log gap width
    double   side_th[kDflyMaxCandK];   // 256 B: theta in [0, 1]
    int32_t  rank_side[kDflyMaxAugK];  // 256 B: 2=(Q=0,P>0), 1=top(+), 0=bot(-)
    int32_t  rank_tie[kDflyMaxAugK];   // 256 B: -idx_ord for '+'/(2), +idx_ord for '-'
    uint32_t aug_id[kDflyMaxAugK];     // 256 B: tok | (coin << 24)
    uint32_t vocab_v;                  //   4 B
    uint32_t inv_f0_f1_violations;     //   4 B: MUST be 0
    uint32_t neg_gap_violations;       //   4 B: MUST be 0
    uint32_t used_closed_form_k2;      //   4 B
    uint32_t used_log_shortcut;        //   4 B
    uint8_t  _pad[108];                // 108 B -> total 3,200 B (25 x 128 B!)
};
static_assert(sizeof(RelLogGbvSplitOut) == 3200 && alignof(RelLogGbvSplitOut) == 128);
static_assert(std::is_standard_layout_v<RelLogGbvSplitOut> && std::is_trivially_copyable_v<RelLogGbvSplitOut>);

struct alignas(128) GbvVerifyScratch {
    uint32_t order[kDflyMaxCandK];
    double   q_ordered[kDflyMaxCandK];
    double   suffix_q[kDflyMaxCandK + 1u];
    double   tmp_raw[kDflyMaxAugK];
    double   tmp_norm[kDflyMaxAugK];
    double   chain_lw[kDflyMaxDraftLenL + 1u];
    double   chain_w[kDflyMaxDraftLenL + 1u];
    uint32_t win_aug_idx[kDflyMaxDraftLenL];
    uint32_t win_tok_id[kDflyMaxDraftLenL];
    uint8_t  win_coin[kDflyMaxDraftLenL];
    uint8_t  _pad[32];
    RelLogGbvSplitOut split_cur;
    RelLogGbvSplitOut path_splits[kDflyMaxDraftLenL]; // L <= 32 exact cached splits
};

struct GbvVerifyOutput {
    int32_t  accepted_tokens[kDflyMaxDraftLenL]; // masked with & kGbvTokMask (0xFFFFFFu)
    uint8_t  accepted_coins[kDflyMaxDraftLenL];  // augmented coin labels c_t in {0, 1}
    uint32_t accepted_len;                       // 0..L
    int32_t  bonus_token;                        // masked with & kGbvTokMask
    int32_t  stop_depth;                         // 0..L
    uint32_t inv_f0_f1_violations;
    uint32_t neg_gap_violations;
    double   max_qG_sum_err;
    double   max_P_sum_err;
    bool     used_shortcut;
};

struct CompactTreeHSDOutput {
    int32_t  accepted_nodes[kDflyMaxTreeNodes];
    uint32_t accepted_len;
    int32_t  bonus_token;
    int32_t  stop_node;
    int32_t  duplicate_siblings_blocked;
    bool     graft_terminated;
    bool     used_fallback_det;
};

// ============================================================================
// 11. Zero-Alloc Public C++20 Engine API
// ============================================================================

inline uint32_t pack_aug_id(uint32_t tok, uint8_t coin) noexcept {
    return (tok & kGbvTokMask) | (static_cast<uint32_t>(coin & 1u) << kGbvCoinShift);
}
inline uint32_t unpack_aug_tok(uint32_t aug_id) noexcept {
    return aug_id & kGbvTokMask;
}
inline uint8_t unpack_aug_coin(uint32_t aug_id) noexcept {
    return static_cast<uint8_t>((aug_id >> kGbvCoinShift) & 1u);
}

// Dynamic regime gate: RelLog AO-GBV requires K in [2,4], Q_short exact, K_cand >= 32, tau >= 7.0
bool rellog_ao_gbv_is_enabled(
    double tau_est,
    uint32_t k_paths,
    uint32_t k_cand,
    bool q_short_exact) noexcept;

// Single-step subtraction-free RelLog AO-GBV split (K in {2, 3, 4}, V <= 32)
void rellog_ao_gbv_split_zero_alloc(
    const double* P_d,
    const double* Q_d,
    const int32_t* tok_ids,
    uint32_t V,
    double log_y_prev,
    double log_g_prev,
    uint32_t K,
    GbvVerifyScratch& scratch,
    RelLogGbvSplitOut& out) noexcept;

// Full K-path chain verification under RelLog AO-GBV with augmented (a_t, c_t) coin labels
// and cancellation-free denom = sum max(0, Q_d - w_d * P_d)
void rellog_ao_gbv_verify_chain(
    const double* P_rows,        // [L, V] target distributions on aligned support
    const double* Q_rows,        // [L, V] draft Q_short distributions
    const int32_t* tok_ids_rows, // [L, V] vocabulary token IDs (optional; nullptr => 0..V-1)
    uint32_t L,
    uint32_t V,
    uint32_t K,
    uint64_t rng_seed,
    uint32_t slot_id,
    uint32_t step_id,
    GbvVerifyScratch& scratch,
    GbvVerifyOutput& out,
    const int32_t* drafted_toks = nullptr,  // optional [L] exact forwarded draft tokens (zero resampling!)
    const uint8_t* drafted_coins = nullptr) noexcept; // optional [L] exact forwarded draft coins {0,1}

// Wave-2 1-GEMM A_i B_i^T bilinear edge scorer (zero-alloc, NO Viterbi!)
void score_wave2_aibt_edges(
    const float* hidden_proj,   // [D_cb]
    const float* pred_codebook, // [V_cb, D_cb]
    const float* succ_codebook, // [V_cb, D_cb]
    int32_t pred_tok,
    const int32_t* cand_toks,   // [K]
    const float* unary_scores,  // [K]
    uint32_t K,
    uint32_t D_cb,
    uint32_t V_cb,
    float post_softcap,
    float* out_scores) noexcept;

// Zero-alloc compact Tree HSD verifier over TreeHSDInput (all RT2-D4-02/03/19 fixes baked in!)
// Explicit-draw entrypoint enables exact analytical CDF-cell integration over the live C++ core.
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
    CompactTreeHSDOutput& out) noexcept;

void tree_hsd_verify_step_compact(
    const TreeHSDInput& hsd,
    uint32_t seq_idx,
    const double* const* target_probs_per_node, // [R][len_u] aligned to node_q or target_ids_per_node
    const int32_t* const* target_ids_per_node,  // [R][t_len_u]
    const uint32_t* target_lens,                // [R]
    uint64_t rng_seed,
    uint32_t step_id,
    uint32_t slot_id,
    CompactTreeHSDOutput& out) noexcept;

// Validate & enforce Binding Pass-2 T>0 law on any fork v or f_root depending on C_{i+2:L} / w_{2:H}
uint32_t enforce_pass2_det_law(
    uint8_t* is_graft_det,
    const uint8_t* depends_on_future_spine,
    uint32_t num_nodes) noexcept;

// Validate canonical child ordering [spine (is_spine_first=1), ...RRSw (0)..., ...det_graft (1)...]
bool validate_canonical_child_order(
    const int32_t* parents,
    const uint8_t* is_spine_first,
    const uint8_t* is_graft_det,
    uint32_t num_nodes) noexcept;

// Wave-1 1P BFS-HC block_keys slot guard (L <= 5 for Wave-1 DFly2-B6, L <= 15 for acorr_max_block_slots=16)
inline bool bfs_hc_slot_in_bounds(uint32_t draft_idx, uint32_t max_block_slots = kAcorrMaxBlockSlots) noexcept {
    return (draft_idx + 1u) < max_block_slots;
}

class Dfly2TreeBuilder {
public:
    Dfly2TreeBuilder() = default;

    // Strictly ZERO heap allocations across arbitrary repeated calls!
    // Bit-identical across num_threads in {1, 4, 8, 16}.
    void build_batch(
        const DiffusionTopKInput& in,
        Dfly2TreeArena& arena,
        TreeWorkerScratch* scratch_per_thr,
        uint32_t max_scratch_threads,
        DiffusionTreePlan& out,
        SASAMSpinPool* pool = nullptr,
        uint32_t num_threads = 1u) const noexcept;
};

// Monotonic mach_absolute_time() nanosecond clock (portable fallback off macOS)
uint64_t up5_monotonic_ns() noexcept;

} // namespace o3b::spec::dfly2
