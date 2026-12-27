// SPDX-License-Identifier: MIT
// Option 3B Pillar O3B-P3: Native Metal 4.1 q4 1214-Native DSpark MTP
// Shared C++20 / MSL 4.1 Parameter Structs (Single Source of Truth) & Host Packers (<= 16u threads per R2).
//
// Owned by WT-1C (o3b-wt1c-dspark-q4-mtp). Zero hand-mirrored ABI structs:
// includes canonical ../include/v41_metal41_abi.h directly.

#pragma once

#include "../include/v41_metal41_abi.h"

// ============================================================================
// 1. DUAL-COMPILED (C++20 + MSL 4.1) p9_dspark_q4_mtp.metal KERNEL PARAMS
// ============================================================================
V41_CONSTEXPR uint32_t kP9DsparkMarkovRank    = 256u;
V41_CONSTEXPR uint32_t kP9DsparkMaxDraftLen   = 64u;
V41_CONSTEXPR uint32_t kP9DsparkAttnMaxS      = 192u;  // 128 ctx ring + up to 64 draft tokens
V41_CONSTEXPR uint32_t kP9DsparkConfInDim     = kDim + kP9DsparkMarkovRank; // 5376
V41_CONSTEXPR uint32_t kP9DsparkDraftMaxM         = 160u;  // UP6-P11 / UP2-P10: single-pass B=1..32 draft head (32 * 5 = 160)
V41_CONSTEXPR uint32_t kP9DraftHeadSinglePassMaxM = 160u;  // UP2-P10: B <= 32, K = 5 single-pass grid.y=1 DraftHead
V41_CONSTEXPR uint32_t kP9SparseMaxK              = 64u;   // UP2-P10: Sparse [B, 5, K_eff<=64] FP32 passthrough
V41_CONSTEXPR uint32_t kP9SparseOverflowSentinel  = 0xFFFFFFFFu;
V41_CONSTEXPR uint32_t kDsparkSwa5xMinB           = 16u;   // UP2-P10: 5x BM=16 NAX SWA threshold (B <= 12 uses (4,5B,1))
V41_CONSTEXPR uint64_t kDsparkWkvSplitkSliceBytes = (1ULL << 20); // 1.0 MiB/layer (3.0 MiB total inside p4_splitk Slice 0)
V41_CONSTEXPR uint32_t kP9VocabBlockN         = 128u;
V41_CONSTEXPR uint32_t kP9VocabNumBlocks      = kVocabSize / kP9VocabBlockN; // 1010
V41_CONSTEXPR uint32_t kP9VocabBlockN64       = 64u;
V41_CONSTEXPR uint32_t kP9VocabNumBlocks64    = kVocabSize / kP9VocabBlockN64; // 2020
V41_CONSTEXPR uint32_t kP9VocabBlockN32       = 32u;
V41_CONSTEXPR uint32_t kP9VocabNumBlocks32    = kVocabSize / kP9VocabBlockN32; // 4040
V41_CONSTEXPR float    kP9Fp16ClampMax        = 65504.0f;
V41_CONSTEXPR uint16_t kP9Fp16NegInfBits      = 0xFC00u; // IEEE FP16 -INF
V41_CONSTEXPR float    kP9DsparkQ3ScaleShift0 = 1024.0f; // mtp.0 (0 sat on max 0.2143)
V41_CONSTEXPR float    kP9DsparkQ3ScaleShift1 = 1024.0f; // mtp.1 (0 sat on max 0.2500)
V41_CONSTEXPR float    kP9DsparkQ3ScaleShift2 = 256.0f;  // mtp.2 (0 sat on max 1.2857; 1024 saturates 660 grps!)
V41_CONSTEXPR uint64_t kP9MtpExpertC4Bytes    = 18247680ULL; // (72*40 + 80*18) * 4224 B/expert

// UP6-P11 simultaneous multi-acc single-pass draft head tiling selection
V41_CONSTEXPR uint32_t kDraftTileBM64BN64_3Acc  = 0u; // M<=192, 16,384 B TGMem, 48 regs/thr, 2020 blocks
V41_CONSTEXPR uint32_t kDraftTileBM64BN32_3Acc  = 1u; // M<=192,  8,192 B TGMem, 24 regs/thr, 4040 blocks
V41_CONSTEXPR uint32_t kDraftTileBM32BN64_5Acc  = 2u; // M<=160,  8,192 B TGMem, 40 regs/thr, 2020 blocks
V41_CONSTEXPR uint32_t kDraftTileLegacyBM16BN128 = 3u; // M<=16,  16,384 B TGMem, 1010 blocks

V41_STATIC_ASSERT(kP9DsparkDraftMaxM == kP9DsparkMaxReadoutB * kDraftMaxNeural, "UP6-P11 kP9DsparkDraftMaxM == 32*5 == 160");
V41_STATIC_ASSERT(kVocabSize % kP9VocabBlockN64 == 0u && kP9VocabNumBlocks64 == 2020u, "kVocabSize / 64 == 2020");
V41_STATIC_ASSERT(kVocabSize % kP9VocabBlockN32 == 0u && kP9VocabNumBlocks32 == 4040u, "kVocabSize / 32 == 4040");

V41_STATIC_ASSERT(kVocabSize % kP9VocabBlockN == 0u, "kVocabSize must be divisible by 128");
V41_STATIC_ASSERT(kP9VocabNumBlocks == 1010u, "129280 / 128 must equal 1010");
V41_STATIC_ASSERT(kDsparkCtxRingLen + kP9DsparkMaxDraftLen == kP9DsparkAttnMaxS, "Attn MAX_S mismatch");
V41_STATIC_ASSERT(kP9DsparkConfInDim == 5376u, "ConfidenceHead input dim must be 5376");
V41_STATIC_ASSERT(kP9DsparkMaxReadoutB == 32u, "V41CycleReadout readout batch must be 32u");
V41_STATIC_ASSERT(kP9DsparkMaxEmitPerRow == kVerifyMaxTreeNodes && kP9DsparkMaxEmitPerRow == 64u, "NP-9 kP9DsparkMaxEmitPerRow must equal kVerifyMaxTreeNodes (64u)");
V41_STATIC_ASSERT(kDraftMaxNeural == 5u, "NP-9 kDraftMaxNeural must remain decoupled at 5u");
V41_STATIC_ASSERT(kP9ReadoutFlagEmptyMask == (1u << 2) && kP9InvalidTokenSentinel == -1, "NP-9 fail-closed mask flag & -1 sentinel");
V41_STATIC_ASSERT(sizeof(V41CycleReadout) == 8704u, "V41CycleReadout must be 8,704 B");
V41_STATIC_ASSERT(kP9DraftHeadSinglePassMaxM == kP9DsparkMaxReadoutB * kDraftMaxNeural, "UP2-P10 single-pass M == B*5");
V41_STATIC_ASSERT(3ULL * kDsparkWkvSplitkSliceBytes <= (36ULL << 20), "UP2-P10 3x wkv splitk slices must fit in Slice 0 (36 MiB)");

// Row / verify flags matching v41_metal41_abi.h V41CycleReadout (status flags defined in v41_metal41_abi.h)
V41_CONSTEXPR uint8_t  kP9RowFlagEosHit              = (1u << 0);
V41_CONSTEXPR uint8_t  kP9RowFlagSamBypass           = (1u << 1);
V41_CONSTEXPR uint8_t  kP9RowFlagK0RingUpd           = (1u << 2);
V41_CONSTEXPR uint32_t kP9VerifyFlagSamBypass        = (1u << 0);
V41_CONSTEXPR uint32_t kP9VerifyFlagK0RingUpd        = (1u << 1);
V41_CONSTEXPR uint32_t kP9VerifyFlagSlotPosAdvanced  = (1u << 2);
// Canonical Level-4 Disjoint P9 Verify Flags (bits 0..13 — ZERO collisions!)
V41_CONSTEXPR uint32_t kP9VerifyFlagUsePrevDraftRef  = (1u << 3);  // UP-7
V41_CONSTEXPR uint32_t kP9VerifyFlagUseRowSpecs      = (1u << 4);  // UP-7
V41_CONSTEXPR uint32_t kP9VerifyFlagUseStopTable     = (1u << 5);  // UP-7
V41_CONSTEXPR uint32_t kP9VerifyFlagCheckSlotFlags   = (1u << 6);  // UP-7
V41_CONSTEXPR uint32_t kP9VerifyFlagPerRowSpecs      = (1u << 7);  // UP-7
V41_CONSTEXPR uint32_t kP9VerifyFlagDraftLogitsFp16  = (1u << 8);  // UP-4
V41_CONSTEXPR uint32_t kP9VerifyFlagUsePhysRowMap    = (1u << 9);  // UP-4
V41_CONSTEXPR uint32_t kP9VerifyFlagGrammarMask      = (1u << 10); // NP-9 (relocated from bit3)
V41_CONSTEXPR uint32_t kP9VerifyFlagSparseDraft      = (1u << 11); // UP2-P10 (relocated from bit4)
V41_CONSTEXPR uint32_t kP9VerifyFlagFp16Draft        = (1u << 12); // UP2-P10 (relocated from bit5)
V41_CONSTEXPR uint32_t kP9VerifyFlagUseSparse        = (1u << 13); // UP2-P7 (relocated from bit6)
V41_STATIC_ASSERT(kP9VerifyFlagGrammarMask == (1u << 10) && kP9VerifyFlagSparseDraft == (1u << 11) &&
                  kP9VerifyFlagFp16Draft == (1u << 12) && kP9VerifyFlagUseSparse == (1u << 13),
                  "L4 disjoint P9 verify flags 10..13");

V41_CONSTEXPR uint32_t kP9AppendFlagCheckSlotFlags   = (1u << 0);

// Canonical Level-4 Disjoint P9 Markov Flags (bits 0..8 — ZERO collisions!)
V41_CONSTEXPR uint32_t kP9MarkovFlagStochastic           = (1u << 0); // shared
V41_CONSTEXPR uint32_t kP9MarkovFlagWriteLogits          = (1u << 1); // UP-7
V41_CONSTEXPR uint32_t kP9MarkovFlagPerRowSpecs          = (1u << 2); // UP-7
V41_CONSTEXPR uint32_t kP9MarkovFlagBaseLogitsFp16       = (1u << 3); // UP4-P5
V41_CONSTEXPR uint32_t kP9MarkovFlagWriteCombined        = (1u << 4); // UP-4/UP-7
V41_CONSTEXPR uint32_t kP9MarkovFlagSkipGumbelWrites     = (1u << 5); // UP-4
V41_CONSTEXPR uint32_t kP9MarkovFlagApplyBitmask         = (1u << 6); // NP-9 (relocated from bit2)
V41_CONSTEXPR uint32_t kP9MarkovFlagFp16Consistent       = (1u << 7); // UP2-P10 (relocated from bit3)
V41_CONSTEXPR uint32_t kP9MarkovFlagWriteCombinedLogits  = (1u << 8); // NP-9/UP-2 (relocated from bit1)
V41_CONSTEXPR uint32_t kP9DraftFlagFp16Logits            = (1u << 0); // UP2-P10
V41_STATIC_ASSERT(kP9MarkovFlagBaseLogitsFp16 == (1u << 3) && kP9MarkovFlagWriteCombined == (1u << 4) &&
                  kP9MarkovFlagSkipGumbelWrites == (1u << 5) && kP9MarkovFlagApplyBitmask == (1u << 6) &&
                  kP9MarkovFlagFp16Consistent == (1u << 7) && kP9MarkovFlagWriteCombinedLogits == (1u << 8),
                  "L4 disjoint P9 Markov flags 3..8");

// NP-9 Grammar bitmask stride: ceil(129280 / 32) = 4,040 int32 words = 16,160 B/row
V41_CONSTEXPR uint32_t kP9GrammarBitmaskWordsPerRow  = (kVocabSize + 31u) / 32u;
V41_CONSTEXPR uint32_t kP9GrammarBitmaskBytesPerRow  = kP9GrammarBitmaskWordsPerRow * 4u;
V41_STATIC_ASSERT(kP9GrammarBitmaskWordsPerRow == 4040u, "NP-9 grammar bitmask must be 4,040 int32 words/row");
V41_STATIC_ASSERT(kP9GrammarBitmaskBytesPerRow == 16160u, "NP-9 grammar bitmask must be 16,160 B/row");

// UP2-P7 Unified 3-Tier Lossless p9_filter_logits_v2 & Sparse Verify Contract
V41_CONSTEXPR uint32_t kSparseOverflowSentinel       = 0xFFFFFFFFu;
V41_CONSTEXPR uint32_t kP9Tier0MaxBlocks1024         = 1024u;
V41_CONSTEXPR uint32_t kP9Tier0MaxBlocks2048         = 2048u;
V41_CONSTEXPR uint32_t kP9Tier1MaxTopK               = 256u;
V41_CONSTEXPR uint32_t kP9Tier1MaxSplits             = 80u;
V41_CONSTEXPR uint32_t kP9Tier2DefaultSplits         = 8u;
V41_CONSTEXPR uint32_t kP9MaxSparseK                 = 64u;

V41_CONSTEXPR uint32_t kP9FilterModeDense            = 0u;
V41_CONSTEXPR uint32_t kP9FilterModeTier0            = 1u;
V41_CONSTEXPR uint32_t kP9FilterModeTier1            = 2u;
V41_CONSTEXPR uint32_t kP9FilterModeTier2            = 3u;
V41_CONSTEXPR uint32_t kP9FilterModeSparse           = 4u;

// Canonical Level-4 Disjoint P9FilterLogitsParams::flags bitfield (bits 0..18 — ZERO collisions!)
V41_CONSTEXPR uint32_t kP9FilterFlagApplyBitmask           = (1u << 0);  // NP-9
V41_CONSTEXPR uint32_t kP9FilterFlagWriteReadoutEmptyMask  = (1u << 1);  // NP-9
V41_CONSTEXPR uint32_t kP9FilterFlagSkipTopFilters         = (1u << 2);  // NP-9
V41_CONSTEXPR uint32_t kP9FilterFlagUseRowActive           = (1u << 3);  // NP-9
V41_CONSTEXPR uint32_t kP9FilterFlagValidUnscaledBlkStats  = (1u << 4);  // UP2-P7
V41_CONSTEXPR uint32_t kP9FilterFlagSparseOut              = (1u << 5);  // UP2-P7
V41_CONSTEXPR uint32_t kP9FilterFlagStrictFp64ExpBstar     = (1u << 6);  // UP2-P7
V41_CONSTEXPR uint32_t kP9FilterFlagForceTier1             = (1u << 7);  // UP2-P7
V41_CONSTEXPR uint32_t kP9FilterFlagForceTier2             = (1u << 8);  // UP2-P7
V41_CONSTEXPR uint32_t kP9FilterFlagEmitSparse             = (1u << 9);  // UP2-P10
V41_CONSTEXPR uint32_t kP9FilterFlagFp16Consistent         = (1u << 10); // UP2-P10
V41_CONSTEXPR uint32_t kP9FilterFlagSaveEmbedHist          = (1u << 11); // UP2-P10
V41_CONSTEXPR uint32_t kP9FilterFlagPerRowParams           = (1u << 12); // UP-4 (relocated from 0)
V41_CONSTEXPR uint32_t kP9FilterFlagGrammarMask            = (1u << 13); // UP-4 (relocated from 1)
V41_CONSTEXPR uint32_t kP9FilterFlagSparsePenalty          = (1u << 14); // UP-4 (relocated from 2)
V41_CONSTEXPR uint32_t kP9FilterFlagEmitTopLogp            = (1u << 15); // UP-4 (relocated from 3)
V41_CONSTEXPR uint32_t kP9FilterFlagBaseLogitsFp16         = (1u << 16); // UP-4 (relocated from 4)
V41_CONSTEXPR uint32_t kP9FilterFlagNonDestructive         = (1u << 17); // UP-4 (relocated from 5)
V41_CONSTEXPR uint32_t kP9FilterFlagWriteEmptyStat         = (1u << 18); // UP-4 (relocated from 6)

struct V41_ALIGNAS(8) P9SparseEntry {
    int32_t token_id;
    float   logit;
};
V41_STATIC_ASSERT(sizeof(P9SparseEntry) == 8, "P9SparseEntry must be 8 B");

struct V41_ALIGNAS(16) P9SparseMeta {
    uint32_t count;
    float    q_lse_hi;
    float    q_lse_lo;
    uint32_t flags;
};
V41_STATIC_ASSERT(sizeof(P9SparseMeta) == 16, "P9SparseMeta must be 16 B");
V41_STATIC_ASSERT(uint64_t(kP9DsparkMaxReadoutB) * kDraftMaxNeural * kP9SparseMaxK * sizeof(P9SparseEntry) == 81920ULL,
                  "UP2-P10 sparse entries payload must be exactly 80.00 KiB (81,920 B)");

// UP-7 Cross-Cycle Draft Reference, RowFilterSpec, TreeSpark HSD, RowLseDf64
V41_CONSTEXPR float    kP9FilterTinyTempInvLimit        = 1e5f; // T_b < 1e-5 promotes to greedy (0 NaN!)
V41_CONSTEXPR uint32_t kP9TreeSparkFlagSparseQ       = (1u << 0);
V41_CONSTEXPR uint32_t kP9TreeSparkFlagSlotPosAdv    = (1u << 1);
V41_CONSTEXPR uint32_t kP9TreeSparkMaxNodes          = 64u;
V41_CONSTEXPR uint32_t kP9PrevDraftSentinel          = 0xFFFFFFFFu;

// UP7-P4 / RT2-D3-05: Per-row previous-cycle draft offset descriptor bound at [[buffer(20)]]
// (leaves [[buffer(17..19)]] strictly reserved for NP-9 bitmask_ptr and [[buffer(10)]] for NP-8 D9-2).
struct V41_ALIGNAS(16) P9PrevDraftRef {
    uint32_t logits_row_base; // element-row offset into draft_logits (0xFFFFFFFFu = K=0 sentinel)
    uint32_t lse_elem_base;   // element offset into draft_lse
    uint32_t prev_k;          // variable stride k_steps written by previous cycle
    uint32_t cycle_ok;        // 1 iff entry.cycle_id == prev_cycle_id && filter signature matches
};
V41_STATIC_ASSERT(sizeof(P9PrevDraftRef) == 16, "P9PrevDraftRef must be 16 B");

// UP7-P4 / UP7-P9: Per-row sampling filter spec bound at [[buffer(21)]].
struct V41_ALIGNAS(8) P9RowFilterSpec {
    float    inv_temp;        // 1.0f / T_b when stochastic
    float    top_p;           // (0, 1) active
    float    min_p;           // (0, 1] active
    uint32_t top_k;           // 0 = disabled
    uint32_t min_tokens_to_keep; // >= 1u
    uint32_t flags;              // bit0=is_stoch_b, bit1=has_filters_b, bit2=truncate_topp_ties_b
};
V41_STATIC_ASSERT(sizeof(P9RowFilterSpec) == 24, "P9RowFilterSpec must be 24 B");

// UP7-P4 / RT2-D3-06: Single-CB fused GPU TreeSpark HSD verify+commit kernel params (64 B).
struct V41_ALIGNAS(16) P9TreeSparkHsdParams {
    uint64_t cycle_id;        // monotonic Philox4x32-10 cycle counter
    uint32_t B;               // active batch count (<= 32fast readout)
    uint32_t V;               // vocab_size = 129280
    uint32_t max_slots;       // StatePool max slots (64 / 256)
    uint32_t ctx_ring_len;    // 128
    uint32_t cycle_slot;      // cycle_id % 3
    uint32_t max_nodes;       // <= kP9TreeSparkMaxNodes (64u)
    float    inv_temp;        // fallback global 1/T (overridden per-row when row_specs active)
    int32_t  eos_token_id;    // EOS token id (-1 disabled)
    uint32_t flags;           // bit0=sparse_q, bit1=slot_pos_advanced, bit4=use_row_specs
    uint32_t prev_logits_cap; // bounds guard on draft_logits rows
    uint32_t sparse_q_cap;    // max sparse draft support entries per node (<= 64)
    uint32_t prev_lse_cap;    // bounds guard on draft_lse float2 elems
};
V41_STATIC_ASSERT(sizeof(P9TreeSparkHsdParams) == 64, "P9TreeSparkHsdParams must be 64 B");

// Row-wise unshifted Dekker float2 (df64) LSE kernel params (16 B).
struct V41_ALIGNAS(16) P9RowLseDf64Params {
    uint32_t num_rows;        // M target rows or prev_logits_cap draft rows
    uint32_t V;               // vocab_size = 129280
    float    inv_temp;        // 1.0f / T
    uint32_t _pad0;
};
V41_STATIC_ASSERT(sizeof(P9RowLseDf64Params) == 16, "P9RowLseDf64Params must be 16 B");

// UP-7 Cross-Cycle Draft Reference, RowFilterSpec, TreeSpark HSD, RowLseDf64
V41_CONSTEXPR uint32_t kP9RowFilterFlagStochastic       = (1u << 0);
V41_CONSTEXPR uint32_t kP9RowFilterFlagHasFilters       = (1u << 1);
V41_CONSTEXPR uint32_t kP9RowFilterFlagTruncateToppTies = (1u << 2);
// (UP-4 flags kP9VerifyFlagDraftLogitsFp16=bit8, kP9VerifyFlagUsePhysRowMap=bit9 declared above!)

struct V41_ALIGNAS(16) P9AppendCtxParams {
    uint32_t B;                    // active batch count (<= 256)
    uint32_t max_slots;            // ring slot stride (256 -> 96.00 MiB DSparkContextCache(128))
    uint32_t layer_idx;            // MTP layer in [0..2]
    uint32_t ctx_ring_len;         // 128 (power of two)
    uint32_t total_rows;           // total rows in kv_raw_in
    uint32_t max_rows_per_slot;    // grid.x
    uint32_t use_comp_rope;        // 0 = inv_freq_10k (DSpark canonical), 1 = inv_freq_comp
    uint32_t skip_norm_rope_quant; // 0 = full kv_norm + inline RoPE + act_quant, 1 = pre-quantized scatter
    float    norm_eps;             // 1e-6f
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(P9AppendCtxParams) == 48, "P9AppendCtxParams must be 48 B");

struct V41_ALIGNAS(16) P9AttnMidParams {
    uint32_t t_n;                  // <= kDsparkMaxTokensTn (512)
    uint32_t q_lora_rank;          // 1280
    uint32_t head_dim;             // 512
    uint32_t use_comp_rope;        // 0 = inv_freq_10k
    float    norm_eps;             // 1e-6f
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(P9AttnMidParams) == 32, "P9AttnMidParams must be 32 B");

struct V41_ALIGNAS(16) P9SlidingAttnParams {
    uint32_t B;                    // active batch count
    uint32_t t_n;                  // total draft tokens across batch (<= 512)
    uint32_t max_slots;            // ring slot stride
    uint32_t layer_idx;            // MTP layer in [0..2]
    uint32_t ctx_ring_len;         // 128
    uint32_t apply_q_rope;         // 1 = deferred Inline YaRN RoPE on Q[448..511], 0 = already rotated
    uint32_t use_comp_rope;        // 0 = inv_freq_10k (DSpark canonical)
    uint32_t _pad0;
};
V41_STATIC_ASSERT(sizeof(P9SlidingAttnParams) == 32, "P9SlidingAttnParams must be 32 B");

struct V41_ALIGNAS(16) P9DraftHeadParams {
    uint32_t M;                    // active rows (1..160 for B <= 32, kDraftMaxNeural == 5)
    uint32_t N;                    // vocab_size = 129280
    uint32_t K;                    // dim = 5120
    uint32_t n_blocks;             // N / BN (1010 for BN=128, 2020 for BN=64, 4040 for BN=32)
    uint32_t emit_logits;          // 1 = write logits [M, N], 0 = fused argmax/LSE only
    uint32_t flags;                // bit0 = kP9DraftFlagFp16Logits (consistent float(half(raw_f32)))
    uint32_t _pad1;
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(P9DraftHeadParams) == 32, "P9DraftHeadParams must be 32 B");

// UP6-P11 Stage C Q3 g64 aff_u8_e4m3_pls_fraczp_optclip GEMV params (3.25 b/p, 26 B/g64)
struct V41_ALIGNAS(16) P9MtpQ3GemvParams {
    uint32_t M;                    // active rows
    uint32_t N;                    // output rows
    uint32_t K;                    // input dim (multiple of 64)
    float    inv_scale_shift;      // 1.0f / S_layer (S = {1024, 1024, 256})
};
V41_STATIC_ASSERT(sizeof(P9MtpQ3GemvParams) == 16, "P9MtpQ3GemvParams must be 16 B");

// UP6-P11 FP32 -> pre-LSE clamped FP16 conversion params (SplitZip-12b fallback safety)
struct V41_ALIGNAS(16) P9F32ToF16Params {
    uint32_t count;                // total elements to convert
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
V41_STATIC_ASSERT(sizeof(P9F32ToF16Params) == 16, "P9F32ToF16Params must be 16 B");

struct V41_ALIGNAS(16) P9MarkovParams {
    uint32_t B;                    // active batch rows (1..32)
    uint32_t N;                    // vocab_size = 129280
    uint32_t K;                    // markov_rank = 256
    uint32_t step;                 // current draft step (0..k_steps-1)
    uint32_t k_steps;              // draft chain steps (default 5)
    uint32_t n_blocks;             // N / 128 = 1010
    uint32_t save_embed_hist;      // 1 = save mk_embed into [B, k_steps, 256] for ConfidenceHead
    uint32_t is_stochastic;        // 0 = greedy argmax + LSE, 1 = Gumbel-Max + exact LSE + sampled_logit, 2 = write raw0..raw3 to base_pl & return early (o56_p9x_exact_v3), 3 = legacy write + Philox
    float    inv_temp;             // 1.0f / temperature when is_stochastic != 0, else 1.0f
    uint32_t max_slots;            // state slot table size (256; bounds-checks slot_ids[r])
    uint64_t cycle_id;             // deterministic Philox4x32-10 cycle counter
};
V41_STATIC_ASSERT(sizeof(P9MarkovParams) == 48, "P9MarkovParams must be 48 B");

struct V41_ALIGNAS(16) P9ConfHeadParams {
    uint32_t B;                    // batch size
    uint32_t K;                    // draft steps per sequence
    uint32_t dim;                  // 5120
    uint32_t mk_rank;              // 256
};
V41_STATIC_ASSERT(sizeof(P9ConfHeadParams) == 16, "P9ConfHeadParams must be 16 B");

struct V41_ALIGNAS(16) P9VerifyRejectParams {
    uint64_t cycle_id;             // monotonic cycle id
    uint32_t B;                    // active batch count (<= 32 fast readout)
    uint32_t V;                    // vocab_size = 129280
    uint32_t K_max;                // draft token stride per sequence (e.g., 5..8)
    uint32_t max_slots;            // state slot table size (256)
    uint32_t ctx_ring_len;         // 128
    uint32_t cycle_slot;           // cycle_id % 3
    uint32_t is_stochastic;        // 0 = greedy T=0, 1 = stochastic T>0 exact Philox4x32-10 rejection + residual
    uint32_t needs_kernel1b;       // 1 = top-p/min-p/penalties active -> flag Kernel 1b fallback
    float    inv_temp;             // 1.0f / T for stochastic mode
    int32_t  eos_token_id;         // EOS token id (-1 to disable)
    uint32_t flags;                // L4 disjoint kP9VerifyFlag* bits 0..13
    uint16_t prev_max_b;           // offset 52: UP-7 max batch rows in previous cycle
    uint16_t prev_k_steps;         // offset 54: UP-7 prev_k_steps stride (0 => 1)
    uint32_t prev_logits_cap;      // offset 56: UP-7 total rows in draft_logits buffer
    uint32_t prev_lse_cap;         // offset 60: UP-7 total elems in draft_lse buffer
    uint32_t conf_k_stride;        // offset 64: UP4-P8 stride of conf_logits_step0 (0 => 8u)
    uint32_t draft_k_stride;       // offset 68: UP4-P8 stride of draft_logits/draft_lse
    uint32_t sparse_k_cap;         // offset 72: UP2-P7/P10 sparse candidate cap per row
    uint32_t sparse_draft_row_off; // offset 76: UP2-P7/P10 row offset of draft candidates
    uint16_t draft_stride_k;       // offset 80: NP-8 actual row stride of draft_logits/draft_lse
    uint16_t filter_mode;          // offset 82: UP2-P7 kP9FilterMode*
    uint32_t _pad_vrp[3];          // offset 84..95 -> 96 B exact (16B aligned)
};
V41_STATIC_ASSERT(sizeof(P9VerifyRejectParams) == 96, "P9VerifyRejectParams L4 union must be 96 B");
V41_STATIC_ASSERT(alignof(P9VerifyRejectParams) == 16, "P9VerifyRejectParams align 16");

// NP-8: Compact Indirect MXFP8 2D [32,32] NAX projection for DSpark main_proj & 3x wkv
// (runs strictly over dynamic total_acc rows emitted by v41_p1_dspark_prep_meta!)
V41_CONSTEXPR uint32_t kDsparkIndirectNumSlots  = 8u;
V41_CONSTEXPR uint32_t kDsparkIndirectSlotBytes = 12u; // sizeof(MTLDispatchThreadgroupsIndirectArguments)
V41_STATIC_ASSERT(kDsparkIndirectNumSlots * kDsparkIndirectSlotBytes == 96u, "8 indirect slots == 96 B");

struct V41_ALIGNAS(64) P9DsparkMxfp8IndArgs {
    uint64_t a_ptr;        // [M_cap, K] bfloat
    uint64_t b_ptr;        // [N, K/4] uint32 packed FP8 E4M3FN
    uint64_t bs2d_ptr;     // [ceil(N/32), K/32] uint8 UE8M0 true 2D scales
    uint64_t c_ptr;        // [M_cap, N] bfloat
    uint64_t part_ptr;     // [SK, eff_m, N] float (when SK > 1)
    uint64_t m_count_ptr;  // const uint32_t* dynamic total_acc (0 -> use M_cap)
    uint32_t M_cap;        // upper bound on rows (M)
    uint32_t N;            // 5120 (main_proj) or 512 (wkv)
    uint32_t K;            // 15360 (main_proj) or 5120 (wkv)
    uint32_t SK;           // 1, 2, or 4
    uint32_t K_chunk;      // K / SK (multiple of 64)
    uint32_t swizzle_g;    // 0, 4, or 8
    uint32_t _pad[10];
};
V41_STATIC_ASSERT(sizeof(P9DsparkMxfp8IndArgs) == 128, "P9DsparkMxfp8IndArgs must be 128 B (2x64 B)");

struct V41_ALIGNAS(16) P9PhiloxSampleParams {
    uint64_t seed;
    uint64_t cycle_id;
    uint32_t count;
    uint32_t stream_id;
    uint32_t _pad0;
    uint32_t _pad1;
};
V41_STATIC_ASSERT(sizeof(P9PhiloxSampleParams) == 32, "P9PhiloxSampleParams must be 32 B");

// UP-4 Option A+ per-row logits filter constants & flags (fits maxBufferBindCount=24/20).
V41_CONSTEXPR uint32_t kP9GrammarWordsPerRow        = 4040u; // ceil(129280 / 32)
V41_CONSTEXPR uint32_t kP9VerifyGrammarSlotBytes    = kVerifyStageCapM * kP9GrammarWordsPerRow * 4u; // 8,273,920 B (256B-aligned)
V41_CONSTEXPR uint32_t kP9VerifyGrammarRingBytes    = kNumDescriptorSlots * kP9VerifyGrammarSlotBytes; // 24,821,760 B (23.671875 MiB)
V41_CONSTEXPR uint32_t kP9Tier1DfaMaxStates         = 256u;
V41_CONSTEXPR uint32_t kP9Tier1DfaBitmaskBytes      = kP9Tier1DfaMaxStates * kP9GrammarWordsPerRow * 4u; // 4,136,960 B (3.9453125 MiB)
V41_CONSTEXPR uint32_t kP9Tier1DfaInvalidState      = 0xFFFFFFFFu;
V41_CONSTEXPR uint32_t kP9Tier1DfaUnconstrainedState = 0xFFFFFFFEu;
V41_CONSTEXPR uint16_t kP9Tier1DfaNoEdge            = 0xFFFFu;
V41_CONSTEXPR uint32_t kP9TopLogprobsCap            = 20u;   // OpenAI top_logprobs <= 20

V41_STATIC_ASSERT(kP9GrammarWordsPerRow * 32u >= kVocabSize, "Grammar bitmask row must cover full kVocabSize");
V41_STATIC_ASSERT(kP9VerifyGrammarSlotBytes == 8273920u, "Verify grammar slot must be 8,273,920 B (7.890625 MiB)");
V41_STATIC_ASSERT((kP9VerifyGrammarSlotBytes % 256u) == 0u, "Verify grammar slot must be 256 B aligned");
V41_STATIC_ASSERT(kP9VerifyGrammarRingBytes == 24821760u, "[3]-ring verify grammar buffer must be 24,821,760 B (23.671875 MiB)");
V41_STATIC_ASSERT(kP9Tier1DfaBitmaskBytes == 4136960u, "Tier-1 DFA bitmask table must be 4,136,960 B (3.9453125 MiB)");

// Tier-1 GPU-native DFA step parameters (32 B, 16B-aligned).
struct V41_ALIGNAS(16) P9Tier1DfaStepParams {
    uint32_t B;                     // active batch rows (<= kP9DsparkMaxReadoutB = 32)
    uint32_t num_states;            // compiled DFA states (<= kP9Tier1DfaMaxStates = 256)
    uint32_t grammar_words_per_row; // kP9GrammarWordsPerRow (4040u)
    uint32_t num_edges;             // compact CSR explicit transition edge count
    uint32_t step;                  // current draft step (0..k_steps-1)
    uint32_t k_steps;               // draft chain length (>= 1)
    uint32_t active_mask_stride;    // kP9GrammarWordsPerRow (4040u)
    uint32_t _pad0;
};
V41_STATIC_ASSERT(sizeof(P9Tier1DfaStepParams) == 32, "P9Tier1DfaStepParams must be 32 B");
V41_STATIC_ASSERT(alignof(P9Tier1DfaStepParams) == 16, "P9Tier1DfaStepParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P9Tier1DfaStepParams>, "P9Tier1DfaStepParams standard-layout");

// Per-row scratch state shared across Unified 3-Tier p9_filter_logits_v2 stages (64 B, 16B-aligned).
struct V41_ALIGNAS(16) P9FilterV2RowState {
    float    z_max;
    uint32_t argmax_i;
    uint32_t zmin_key;
    uint32_t empty_mask;     // 1u when !isfinite(z_max) or invalid inv_temp or empty bitmask
    float    z_sum_hi;       // df64 unscaled Z = sum exp(z - z_max)
    float    z_sum_lo;
    float    inv_z40_hi;     // df64 2^40 / Z
    float    inv_z40_lo;
    float    raw_lse;
    uint32_t thr_key;
    uint32_t thr_tie;
    uint32_t fallback_flag;  // Tier 0 -> Tier 1 handoff when n_surv_raw > 256u
    uint32_t topk_key;
    uint32_t topk_tie;
    uint32_t n_kept;
    uint32_t _pad0;
};
V41_STATIC_ASSERT(sizeof(P9FilterV2RowState) == 64, "P9FilterV2RowState must be 64 B");

// Extra dispatch descriptor for p9_filter_logits_v2 multi-stage kernels (32 B, 16B-aligned).
struct V41_ALIGNAS(16) P9FilterV2ExtParams {
    uint32_t n_blocks;       // block-max count (1010 for BN=128, 2020 for SZ12 BN=64)
    uint32_t blk_n;          // block width (128 or 64)
    uint32_t n_splits;       // Split-V shard count S (default 8, <= 80)
    uint32_t sparse_cap;     // max sparse output candidates per row (0 = dense in-place only)
    uint32_t bitmask_words;  // ceil(V / 32) when kP9FilterFlagApplyBitmask is set
    uint32_t tier_sel;       // 0 = Tier 0 (+T1 fallback), 1 = Tier 1, 2 = Tier 2
    uint32_t _pad0;
    uint32_t _pad1;
};
V41_STATIC_ASSERT(sizeof(P9FilterV2ExtParams) == 32, "P9FilterV2ExtParams must be 32 B");

// Exact in-place top_p / min_p / top_k + temperature logits filter & optional Philox4x32-10 sampler.
struct V41_ALIGNAS(16) P9FilterLogitsParams {
    uint64_t cycle_id;                  // offset   0: Philox4x32-10 cycle counter (sample_markov != 0)
    uint32_t num_rows;                  // offset   8: M (target verify) or B (Markov draft step)
    uint32_t V;                         // offset  12: vocab_size = 129280
    uint32_t step;                      // offset  16: Markov draft step (0..k_steps-1); 0 for target verify
    uint32_t k_steps;                   // offset  20: Markov draft chain length (>= 1); 1 for target verify
    uint32_t top_k;                     // offset  24: 0 = disabled, >0 = keep top_k highest logits
    uint32_t min_tokens_to_keep;        // offset  28: >= 1 (for min_p)
    uint32_t max_slots;                 // offset  32: runtime state slot table size (256)
    uint32_t sample_markov;             // offset  36: 0 = filter target logits; 1 = filter draft + sample Markov
    float    inv_temp;                  // offset  40: 1.0f / temperature
    float    top_p;                     // offset  44: in (0, 1) active; <=0 or >=1 disabled
    float    min_p;                     // offset  48: in (0, 1] active; <=0 disabled
    uint32_t flags;                     // offset  52: L4 disjoint kP9FilterFlag* bits 0..18
    uint32_t grammar_words_per_row;     // offset  56: kP9GrammarWordsPerRow (4040u) when active, else 0u
    uint32_t top_logprobs_k;            // offset  60: 0..kP9TopLogprobsCap (20u)
    uint64_t row_params_ptr;            // offset  64: optional P9RowFilterParams[num_rows] (buffer(9))
    uint64_t grammar_bitmask_ptr;       // offset  72: optional uint32_t[num_rows, 4040] (buffer(10))
    uint64_t status_flags_ptr;          // offset  80: optional atomic_uint* status_flags (buffer(8))
    uint64_t sparse_penalty_ptr;        // offset  88: optional sparse CSR penalty buffer (buffer(11))
    uint64_t out_top_logprobs_vals_ptr; // offset  96: optional float[num_rows, top_logprobs_k] (buffer(12))
    uint64_t out_top_logprobs_ids_ptr;  // offset 104: optional int32_t[num_rows, top_logprobs_k] (buffer(13))
    uint32_t max_penalties_per_row;     // offset 112
    uint32_t eos_token_id_plus1;        // offset 116: 0 = unset; >=1 encodes eos_token_id = val - 1
    uint32_t write_entropy;             // offset 120: 1 = emit Up5TargetEntropyOut at buffer(14) (UP5-P4)
    uint16_t _pad0;                     // offset 124..125: UP-7 use_row_specs
    uint16_t _pad1;                     // offset 126..127: UP-7 num_batch_b
    uint32_t cycle_slot;                // offset 128: NP-9/UP-2 cycle_id % 3 for status_flags EmptyMask
    uint32_t _pad_l4[3];                // offset 132..143 (16B aligned -> 144 B exact)
};
V41_STATIC_ASSERT(sizeof(P9FilterLogitsParams) == 144, "P9FilterLogitsParams L4 union must be 144 B");
V41_STATIC_ASSERT(alignof(P9FilterLogitsParams) == 16, "P9FilterLogitsParams align 16");
V41_STATIC_ASSERT(V41_OFFSETOF(P9FilterLogitsParams, flags) == 52, "P9FilterLogitsParams::flags offset 52");
V41_STATIC_ASSERT(V41_OFFSETOF(P9FilterLogitsParams, cycle_slot) == 128, "P9FilterLogitsParams::cycle_slot offset 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P9FilterLogitsParams>, "P9FilterLogitsParams standard-layout");

// ============================================================================
// 1b. UP1-P01 EXACT SAMPLING ABI: o56_p9x_exact_v3 (Path 1), Track G K<=25
//     Challenger, & Adaptive-MSB RadiK [M_lo, M_hi] (Path 2)
// ============================================================================

V41_CONSTEXPR uint32_t kO56ChunkSize       = 2048u;
V41_CONSTEXPR uint32_t kO56KMax            = 64u;
V41_CONSTEXPR uint32_t kO56MaxChunks       = 128u;
V41_CONSTEXPR uint32_t kTrackGK25SV        = 80u;
V41_CONSTEXPR uint32_t kTrackGK25MaxK      = 25u;
V41_CONSTEXPR uint32_t kO56FlagEmptyMask   = (1u << 2);  // == kP9ReadoutFlagEmptyMask
V41_CONSTEXPR uint32_t kO56FlagDfResolved  = (1u << 8);
V41_CONSTEXPR uint32_t kO56FlagUncertified = (1u << 9);
V41_CONSTEXPR uint32_t kO56FlagBadParams   = (1u << 10);
V41_CONSTEXPR uint32_t kO56FlagHasRawLse   = (1u << 11);
V41_CONSTEXPR uint32_t kO56FlagNegInvTemp  = (1u << 12);

struct V41_ALIGNAS(16) O56P9Params {
    uint64_t cycle_id;
    uint32_t num_rows;
    uint32_t V;
    uint32_t step;
    uint32_t k_steps;
    uint32_t top_k;
    uint32_t min_tokens_to_keep;
    uint32_t max_slots;
    uint32_t sample_markov;
    float    inv_temp;
    float    top_p;
    float    ln_min_p_hi;
    float    ln_min_p_lo;
    uint32_t has_min_p;
    uint32_t has_grammar_mask;
};
V41_STATIC_ASSERT(sizeof(O56P9Params) == 64, "O56P9Params must be 64 B");

struct V41_ALIGNAS(16) O56ChunkHdr {
    float    zmax;
    uint32_t cnt;
    uint64_t mass;
};
V41_STATIC_ASSERT(sizeof(O56ChunkHdr) == 16, "O56ChunkHdr must be 16 B");

struct V41_ALIGNAS(16) O56SparseSupport64 {
    float    raw_lse;
    float    filt_lse;
    uint32_t count;
    uint32_t flags;
    int32_t  tok_id[64];
    float    scaled_logit[64];
};
V41_STATIC_ASSERT(sizeof(O56SparseSupport64) == 528, "O56SparseSupport64 must be 528 B");
typedef O56SparseSupport64 P9SparseSupport64;

struct V41_ALIGNAS(16) P9RadikParams {
    uint64_t cycle_id;
    uint32_t num_rows;
    uint32_t V;
    uint32_t step;
    uint32_t k_steps;
    uint32_t top_k;              // 0 = disabled, >64 = Path 2 exact top_k + top_p
    uint32_t min_tokens_to_keep;
    uint32_t max_slots;
    uint32_t sample_markov;
    float    inv_temp;
    float    top_p;
    float    ln_min_p_hi;
    float    ln_min_p_lo;
    uint32_t has_min_p;
    uint32_t has_grammar_mask;
};
V41_STATIC_ASSERT(sizeof(P9RadikParams) == 64, "P9RadikParams must be 64 B");

struct V41_ALIGNAS(16) P9RadikStatus {
    uint32_t flags;              // kO56Flag* bitmask (Uncertified/BadParams/EmptyMask)
    uint32_t cutoff_key;         // ordered_u32 cutoff key
    uint32_t cutoff_tie_keep;    // number of ties to keep at cutoff_key
    uint32_t overflow_count;     // non-zero => fall back to patched p9_filter_logits_row
    uint64_t mass_lo;            // certified lower bound (2^-44 of exp(z_max))
    uint64_t mass_hi;            // certified upper bound (2^-44 of exp(z_max))
};
V41_STATIC_ASSERT(sizeof(P9RadikStatus) == 32, "P9RadikStatus must be 32 B");

// ============================================================================
// 2. HOST-ONLY C++20 PACKER & PRE-VALIDATION API (<= 16u THREADS PER R2)
// ============================================================================
#ifndef __METAL_VERSION__

#include <array>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace omlx::v41::dspark {

inline constexpr uint32_t kMaxPackThreads = ::kMaxPackThreads; // UP1-P13: centralized 24u default (env-tunable up to 28u)

struct DsparkQ4AffineG32Packed {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t group_size = 32u;
    std::vector<uint8_t>  q4_w;   // [N, K/2] uint8 (low nibble = even col, high nibble = odd col)
    std::vector<uint16_t> q4_sb;  // [N, K/32, 2] interleaved BF16 (scale, bias) matching bfloat2

    uint64_t total_bytes() const {
        return uint64_t(q4_w.size()) + uint64_t(q4_sb.size()) * sizeof(uint16_t);
    }
};

struct DsparkMxfp4G32Packed {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t group_size = 32u;
    std::vector<uint8_t> fp4_w;        // [N, K/2] uint8 (low nibble = even, high = odd, OCP E2M1)
    std::vector<uint8_t> scales_ue8m0; // [N, K/32] uint8 UE8M0

    uint64_t total_bytes() const {
        return uint64_t(fp4_w.size()) + uint64_t(scales_ue8m0.size());
    }
};

// UP6-P11 canonical single-pass B=1..32 draft head (byte-identical to MXFP4 g32: 351,641,600 B, +1.42 dB SNR!)
struct DsparkInt4bG128Packed {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t group_size = 128u;
    std::vector<uint8_t>  q4_w;   // [N, K/2] uint8 (low nibble = even col, high nibble = odd col, uint4 0..15)
    std::vector<uint16_t> q4_sb;  // [N, K/128, 2] interleaved BF16 (scale, bias) matching bfloat2

    uint64_t total_bytes() const {
        return uint64_t(q4_w.size()) + uint64_t(q4_sb.size()) * sizeof(uint16_t);
    }
};

// UP6-P11 Stage C Q3 g64 aff_u8_e4m3_pls_fraczp_optclip (3.25 b/p, 26 B/g64, S={1024,1024,256}, 8b frac zp, 5-pt MSE clip)
struct DsparkQ3G64AffineOptClipPacked {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t group_size = 64u;
    float    scale_shift = 1024.0f;
    std::vector<uint32_t> q3_w;    // [N, K/64, 6] packed 64x3-bit LSB-first (24 B/g64, 16B-friendly SoA plane)
    std::vector<uint8_t>  q3_meta; // [N, K/64, 2] (sc_e4m3fn, zp_u8 in [0..255])

    uint64_t total_bytes() const {
        return uint64_t(q3_w.size()) * sizeof(uint32_t) + uint64_t(q3_meta.size());
    }
};

// UP6-P11 load-time suppressed-expert compaction plan (97/384 zombies -> NE={116,100,71}, -1.6485 GiB Set 12!)
struct MtpExpertCompactionPlan {
    std::array<bool, kDsparkNumLayers> enable_layer = {false, false, false};
    std::array<uint32_t, kDsparkNumLayers> orig_ne = {kDsparkNumExperts, kDsparkNumExperts, kDsparkNumExperts};
    std::array<uint32_t, kDsparkNumLayers> kept_ne = {kDsparkNumExperts, kDsparkNumExperts, kDsparkNumExperts};
    std::array<std::vector<uint32_t>, kDsparkNumLayers> kept_expert_ids{};
    uint64_t pruned_experts = 0ULL;
    uint64_t bytes_saved = 0ULL;
};

struct DsparkQ8AffineG64Packed {
    uint32_t N = 0;
    uint32_t K = 0;
    uint32_t group_size = 64u;
    std::vector<uint8_t>  q8_w;   // [N, K] uint8 (33,095,680 B for [129280, 256])
    std::vector<uint16_t> q8_sb;  // [N, K/64, 2] interleaved BF16 (scale, bias) matching bfloat2 (2,068,480 B)

    uint64_t total_bytes() const {
        return uint64_t(q8_w.size()) + uint64_t(q8_sb.size()) * sizeof(uint16_t);
    }
};

struct DsparkWoaMxfp82DPacked {
    uint32_t N = 0;
    uint32_t K = 0;
    std::vector<uint8_t> fp8_w;   // [N, K] E4M3FN
    std::vector<uint8_t> s2d;     // [N/32, K/32] UE8M0
    bool verified_exact = false;

    uint64_t total_bytes() const {
        return uint64_t(fp8_w.size()) + uint64_t(s2d.size());
    }
};

struct MtpSplitBaseValidation {
    uint32_t mtp_layer_idx = 0;
    uint8_t  base_w13 = 0;
    uint8_t  base_w2 = 0;
    uint8_t  min_scale_w13 = 255u;
    uint8_t  max_scale_w13 = 0u;
    uint8_t  min_scale_w2 = 255u;
    uint8_t  max_scale_w2 = 0u;
    uint64_t total_scales_w13 = 0;
    uint64_t total_scales_w2 = 0;
    uint64_t escape_count_w13 = 0;
    uint64_t escape_count_w2 = 0;
    uint32_t packed_c4_moe_base = 0; // v41_pack_c4_moe_base(base_w13, base_w2, kDsparkTopK)
    bool     ok = false;
    std::string error;
};

// Canonical split-base C4 lookup for 1214 DSpark MTP layers {0, 1, 2}:
//   mtp.0 -> (109, 109), mtp.1 -> (110, 110), mtp.2 -> (109, 112).
std::pair<uint8_t, uint8_t> canonical_mtp_c4_split_base(uint32_t mtp_layer_idx);

// Clamp requested thread count to [1, kMaxPackThreads (24u, env-tunable up to 28u, 16u under VM pressure)].
uint32_t effective_pack_threads(uint32_t requested_threads, uint32_t work_items);

// Pack BF16 [N, K] -> Q4 affine g32 draft head (B <= 3 fast path, <= 16u threads).
DsparkQ4AffineG32Packed pack_q4_affine_g32(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads = 0u);

// Pack BF16 [N, K] -> OCP MXFP4 g32 draft head (B <= 32 fast path, <= 16u threads).
DsparkMxfp4G32Packed pack_mxfp4_g32(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads = 0u);

// UP6-P11: Pack BF16 [N, K] -> int4b_g128 draft head (351,641,600 B, 19.98 dB, B=1..32 single-pass!).
DsparkInt4bG128Packed pack_int4b_g128(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads = 0u);

// UP6-P11 Stage C: per-layer E4M3 scale shift {1024, 1024, 256} (0 saturation across all 158.7M grps!).
float canonical_mtp_q3_scale_shift(uint32_t mtp_layer_idx);

// UP6-P11 Stage C: Pack FP32 [N, K] -> Q3 g64 aff_u8_e4m3_pls_fraczp_optclip (3.25 b/p, 5-pt MSE clip).
DsparkQ3G64AffineOptClipPacked pack_q3_g64_aff_u8_e4m3_optclip(
    const float* w_f32,
    uint32_t N,
    uint32_t K,
    float scale_shift,
    uint32_t num_threads = 0u,
    uint64_t* out_sat_count = nullptr);

// UP6-P11: Parse OMLX_V41_MTP_PRUNE_ZOMBIES ("0", "1", or "m0,m1,m2" per-layer W0-MTP-ZOMBIE toggle).
bool parse_mtp_prune_spec(
    const std::string& spec,
    std::array<bool, kDsparkNumLayers>& enable_out);

// UP6-P11: Compute per-expert W2 zero-nibble fraction and return kept expert IDs (thresh=0.55 keeps borderline 40.5%/49.2%!).
std::vector<uint32_t> select_mtp_alive_experts_by_w2_zero(
    const uint8_t* w2_packed_u8,
    uint32_t num_experts,
    size_t bytes_per_expert,
    float zero_thresh = 0.55f);

// UP6-P11: Gather kept_ids rows from raw tensor into contiguous compacted buffer.
std::vector<uint8_t> compact_mtp_rows_bytes(
    const uint8_t* src,
    uint32_t orig_experts,
    size_t bytes_per_expert,
    const std::vector<uint32_t>& kept_ids);

// UP6-P11 Stage C: Certify Q3 g64 aff_u8_e4m3_pls_fraczp_optclip on an [E, N, K] MXFP4 expert tensor.
// Packs every expert via pack_q3_g64_aff_u8_e4m3_optclip (S={1024,1024,256}), accumulates exact
// q3_total_bytes & sat_count, and outputs round-tripped MXFP4 bytes/scales for live 40L W0-MTP-COMPACT
// mean_tau measurement without modifying UP6-P3/P4's p3_moe_c4_b2_nax.metal.
void roundtrip_mtp_experts_q3_stage_c(
    uint32_t mtp_layer_idx,
    uint32_t num_experts,
    uint32_t N,
    uint32_t K,
    const uint8_t* in_w_u8,
    const uint8_t* in_s_u8,
    std::vector<uint8_t>& out_w_u8,
    std::vector<uint8_t>& out_s_u8,
    uint64_t& out_q3_bytes,
    uint64_t& out_sat_count);

// UP6-P11 Stage C: Certify MXFP4 g32 MTP dense projection (-0.247 GiB) behind W0-MTP-COMPACT toggle.
// Dequantizes 2D [32, 32] MXFP8 -> BF16, packs exact MXFP4 g32 via pack_mxfp4_g32, records exact
// mxfp4_bytes, and round-trips back to 2D [32, 32] MXFP8 (0 NaN bytes) for live 40L mean_tau measurement.
void roundtrip_mtp_dense_mxfp4_stage_c(
    uint32_t N,
    uint32_t K,
    const uint8_t* in_fp8_w,
    const uint8_t* in_s2d,
    std::vector<uint8_t>& out_fp8_w,
    std::vector<uint8_t>& out_s2d,
    uint64_t& out_mxfp4_bytes);

// Pack BF16 [N, K] -> Q8 affine g64 MarkovHead (33.54 MiB SLC-hot, <= 16u threads).
DsparkQ8AffineG64Packed pack_q8_affine_g64_markov(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads = 0u);

// Lossless 2D [32, 32] MXFP8 conversion for mtp.{0,1,2}.attn.wo_a.weight (-95.91 MiB, 0 bit diffs!).
// Verifies 100.00% bit-exact BF16 round-trip; returns false and clears outputs on even 1 mismatch.
bool pack_bf16_woa_to_2d_mxfp8_exact(
    const uint16_t* w_bf16,
    uint32_t N,
    uint32_t K,
    DsparkWoaMxfp82DPacked& out,
    uint32_t num_threads = 0u);

// Pre-validate split-base C4 (109,109)/(110,110)/(109,112) UE8M0 scales across MTP layers (0 escapes!).
MtpSplitBaseValidation validate_mtp_split_base_c4_scales(
    uint32_t mtp_layer_idx,
    const uint8_t* w1_scales,
    size_t w1_count,
    const uint8_t* w3_scales,
    size_t w3_count,
    const uint8_t* w2_scales,
    size_t w2_count,
    uint8_t base_w13_override = 0u,
    uint8_t base_w2_override = 0u);

// CPU dequantization & BF16/FP16/FP8 helpers (exact bit-for-bit oracles matching p9_dspark_q4_mtp.metal).
float    bf16_bits_to_f32(uint16_t bits);
uint16_t f32_to_bf16_rne(float f);
float    f16_bits_to_f32(uint16_t bits);
uint16_t f32_to_f16_clamped_rne(float f);
uint8_t  f32_to_e4m3fn_host(float f);
float    e4m3fn_to_f32_host(uint8_t b);
uint16_t fp8_e4m3_ue8m0_to_bf16_bits(uint8_t fp8_code, uint8_t sc_ue8m0);
void     dequant_q4_affine_g32_row(const DsparkQ4AffineG32Packed& p, uint32_t row, float* out_f32);
void     dequant_mxfp4_g32_row(const DsparkMxfp4G32Packed& p, uint32_t row, float* out_f32);
void     dequant_int4b_g128_row(const DsparkInt4bG128Packed& p, uint32_t row, float* out_f32);
void     dequant_q3_g64_aff_u8_e4m3_row(const DsparkQ3G64AffineOptClipPacked& p, uint32_t row, float* out_f32);
void     dequant_q8_affine_g64_row(const DsparkQ8AffineG64Packed& p, uint32_t row, float* out_f32);

// Build canonical V41InlineRopeParams (384 B, theta=10000 & compress_rope_theta=160000 YaRN, NO mscale).
V41InlineRopeParams build_inline_yarn_rope_params(
    float rope_theta = kRopeThetaDefault,
    float compress_rope_theta = kCompressRopeThetaDefault,
    uint32_t original_seq_len = kRopeOrigSeqLenDefault,
    float rope_factor = kRopeFactorDefault,
    float beta_fast = kRopeBetaFastDefault,
    float beta_slow = kRopeBetaSlowDefault);

// CPU reference Philox4x32-10 PRNG (exact Salmon et al. SC11 constants, bit-identical to GPU).
std::array<uint32_t, 4> philox4x32_10_cpu(
    std::array<uint32_t, 4> ctr,
    std::array<uint32_t, 2> key);
float philox_u32_to_u01(uint32_t r);

} // namespace omlx::v41::dspark

#endif // __METAL_VERSION__
