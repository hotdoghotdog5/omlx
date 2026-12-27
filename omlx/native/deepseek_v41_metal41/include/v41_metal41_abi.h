// SPDX-License-Identifier: MIT
// Canonical Option 3B v3 Single-Source-of-Truth ABI Header for DeepSeek-V4.1-Flash-1214
// Target: Apple M5 Ultra (Mac17,15, 512 GiB, iogpu.wired_limit_mb=498073 / 486.40 GiB)
// Compilers: C++20 (clang++ -std=c++20 -Wall -Wextra -Werror) AND
//            Metal 4.1 (metal -std=metal4.1 -fmetal-math-mode=safe -Wall -Wextra -Werror
//                       & MTL4Compiler MTLLanguageVersion4_1 + MTLMathModeSafe)
//
// Reconciles ALL 5 Option 3B Domains & RT1/RT2 Findings (v1 -> v2 -> v3):
//   - LayerWeightPtrs (512 B): c4_exp_base (w13) @ 440, c4_exp_base_w2 @ 452 (inside _pad_lwp),
//     B2 2-level Sparse Expert-to-Row Directory (B2SparseDirHeader 64 B + B2SparseRowEntry 8 B)
//   - V41VerifyAttnArgs (512 B): uint64_t masks + tmask_sh[64] + fixed SWA (win_prior-k_idx)+depth_r < 128
//   - UnifiedStepMeta (45,056 B): embeds MultiSeqMeta (36,736 B) at byte offset 0 + M_cap = 512
//   - V41VerifyStageBufferDesc (128 B) + V41VerifyStageSlotHeader (1,152 B, persistent_step in Set 24)
//   - V41GpuFreedPagesRingHeader (384 B) + V41FreedPageEntry (8 B, 3 SPSC slots x 8192 entries)
//   - BatchedV41StatePool (384 B): kv_slab_shift = 17 (5.5625 GiB paired/slab), idx_slab_shift = 17 + hi[4]
//   - ResidencySlabPlan (2,176 B): Set 12 DSpark co-residency + NP-10 24/32 map (Set 20=3x4.5G,
//     Set 21=2x4.5G, Set 22'=Idx+State32, Set 24=Scratch; 8 spare sets), dynamic max_working_set_bytes
//   - V41InlineRopeParams (384 B): 0 B dynamic RAM Inline YaRN RoPE (compress_rope_theta = 160000.0f, no mscale)
//   - DsparkWeightPtrs (512 B) + V41CycleReadout (8,704 B, 64u emit/row): native q4 1214 DSpark MTP + 3-slot ring

#pragma once

#ifdef __METAL_VERSION__
  #include <metal_stdlib>
  using namespace metal;
  #define V41_CONSTEXPR constant constexpr
  #define V41_ALIGNAS(N) alignas(N)
  #define V41_OFFSETOF(TYPE, MEMBER) __builtin_offsetof(TYPE, MEMBER)
  #define V41_STATIC_ASSERT(COND, MSG) static_assert(COND, MSG)
  #define V41_HOST_STATIC_ASSERT(COND, MSG)
#else
  #include <cstdint>
  #include <cstddef>
  #include <cstring>
  #include <type_traits>
  #define V41_CONSTEXPR inline constexpr
  #define V41_ALIGNAS(N) alignas(N)
  #define V41_OFFSETOF(TYPE, MEMBER) __builtin_offsetof(TYPE, MEMBER)
  #define V41_STATIC_ASSERT(COND, MSG) static_assert(COND, MSG)
  #define V41_HOST_STATIC_ASSERT(COND, MSG) static_assert(COND, MSG)
#endif

// ============================================================================
// 1. MODEL, DRAFTER, ROPE & HARDWARE GUARD CONSTANTS
// ============================================================================
V41_CONSTEXPR uint32_t kNumLayers                = 40u;
V41_CONSTEXPR uint32_t kDim                      = 5120u;
V41_CONSTEXPR uint32_t kMoeInter                 = 2304u;
V41_CONSTEXPR uint32_t kNumExperts               = 384u;
V41_CONSTEXPR uint32_t kTopK                     = 6u;
V41_CONSTEXPR uint32_t kVocabSize                = 129280u;

// 1214-Native Built-in DSpark MTP Geometry (language_model.mtp.{0,1,2})
V41_CONSTEXPR uint32_t kDsparkNumLayers          = 3u;
V41_CONSTEXPR uint32_t kDsparkNumExperts         = 128u;   // Default uniform ceiling; per-layer counts live in DsparkWeightPtrs::dspark_num_experts_per_layer[4]
V41_CONSTEXPR uint32_t kDsparkMtp0CompactedExperts = 116u; // UP6-P11: 12 zombies pruned
V41_CONSTEXPR uint32_t kDsparkMtp1CompactedExperts = 100u; // UP6-P11: 28 zombies pruned
V41_CONSTEXPR uint32_t kDsparkMtp2CompactedExperts = 71u;  // UP6-P11: 57 zombies pruned (97/384 total, -1.6485 GiB!)
V41_CONSTEXPR uint32_t kDsparkTopK               = 3u;
V41_CONSTEXPR uint32_t kDsparkCtxRingLen         = 128u;   // Fixed 96.00 MiB @ max_slots=256 (0 B/tok > 128)
V41_CONSTEXPR uint32_t kDsparkMaxTokensTn        = 512u;   // Replaces legacy t_n <= 128 cliff
V41_CONSTEXPR uint8_t  kDsparkMtp0C4BaseW13      = 109u;   // 0 escapes verified across 424.7M MTP scales
V41_CONSTEXPR uint8_t  kDsparkMtp0C4BaseW2       = 109u;
V41_CONSTEXPR uint8_t  kDsparkMtp1C4BaseW13      = 110u;
V41_CONSTEXPR uint8_t  kDsparkMtp1C4BaseW2       = 110u;
V41_CONSTEXPR uint8_t  kDsparkMtp2C4BaseW13      = 109u;
V41_CONSTEXPR uint8_t  kDsparkMtp2C4BaseW2       = 112u;

// Attention, Inline YaRN RoPE (0 B dynamic RAM), Compression & Indexer Geometry
V41_CONSTEXPR uint32_t kNumHeads                 = 64u;
V41_CONSTEXPR uint32_t kHeadDim                  = 512u;
V41_CONSTEXPR uint32_t kRopeHeadDim              = 64u;
V41_CONSTEXPR uint32_t kRopePairs                = 32u;    // kRopeHeadDim / 2
V41_CONSTEXPR float    kRopeThetaDefault         = 10000.0f;
V41_CONSTEXPR float    kCompressRopeThetaDefault = 160000.0f; // Live 1214 canonical (NOT stale 40000.0f!)
V41_CONSTEXPR uint32_t kRopeOrigSeqLenDefault    = 65536u;
V41_CONSTEXPR float    kRopeFactorDefault        = 16.0f;
V41_CONSTEXPR float    kRopeBetaFastDefault      = 32.0f;
V41_CONSTEXPR float    kRopeBetaSlowDefault      = 1.0f;   // NO mscale factor in V4.1-1214!
V41_CONSTEXPR uint32_t kQLoraRank                = 1280u;
V41_CONSTEXPR uint32_t kOGroups                  = 8u;
V41_CONSTEXPR uint32_t kOLoraRank                = 1024u;
V41_CONSTEXPR uint32_t kIdxHeads                 = 32u;
V41_CONSTEXPR uint32_t kIdxHeadDim               = 128u;
V41_CONSTEXPR uint32_t kIdxTopK                  = 512u;
V41_CONSTEXPR uint32_t kCandSrcLayer             = 20u;
V41_CONSTEXPR uint32_t kCandTopKBlocks           = 2048u;
V41_CONSTEXPR uint32_t kCandBlockSize            = 8u;
V41_CONSTEXPR uint32_t kNumKvSrcLayers           = 4u;     // {2, 8, 14, 20}
V41_CONSTEXPR uint32_t kNumRatio2SrcLayers       = 3u;     // {2, 8, 14} (L20 ratio=1)
V41_CONSTEXPR uint32_t kNumIdxSrcLayers          = 8u;     // {2, 8, 14, 20, 24, 28, 32, 36}

// Engram (ECF4_BitPack, 7 sets x 22.60 GiB = 158.21 GiB) & mHC Constants
V41_CONSTEXPR uint32_t kNumEngramLayers          = 2u;     // {1, 14}
V41_CONSTEXPR uint32_t kEngramMaxNgram           = 4u;
V41_CONSTEXPR uint32_t kEngramHistoryDepth       = 3u;     // Layer-0 Slot 6 history depth = 3
V41_CONSTEXPR uint32_t kEngramNHeads             = 8u;
V41_CONSTEXPR uint32_t kEngramTotalHeads         = 24u;    // 3 * 8
V41_CONSTEXPR uint32_t kEngramHeadDim            = 256u;
V41_CONSTEXPR uint32_t kEngramWkvIn              = 6144u;  // 24 * 256
V41_CONSTEXPR uint32_t kEngramWkvOut             = 25600u; // (4 + 1) * 5120
V41_CONSTEXPR uint32_t kEngramTotalResidencySets = 7u;     // Sets 13..19 (7 x <=22.80 GiB ECF4)
V41_CONSTEXPR uint32_t kEngramSbRows             = 64u;
V41_CONSTEXPR uint32_t kEngramL1Rows             = 384006168u;
V41_CONSTEXPR uint32_t kEngramL14Rows            = 384016682u;
V41_CONSTEXPR uint32_t kHcMult                   = 4u;
V41_CONSTEXPR uint32_t kHcVecSize                = 24u;    // (2 + 4) * 4
V41_CONSTEXPR uint32_t kHcSinkhornIters          = 20u;

// Hybrid 36L B2 (72/80 L0..L35 B2 + 8/80 L36..L39 C4 legacy; NP-10 2c adds L39.W2 B2_RegBM_M2_O1(120)) MoE Constants
V41_CONSTEXPR uint8_t  kC4ExpBaseDefault         = 113u;   // [113..128], 0 escapes on target 40L
V41_CONSTEXPR uint8_t  kL39W2B2Base              = 120u;   // NP-10 2c: STRICTLY L39 W2 ONLY (L36..L38 W2 stay 119!)
V41_CONSTEXPR uint32_t kL39W2LayerIdx            = 39u;
V41_CONSTEXPR uint8_t  kMoeScaleModeMask         = 0x0Fu;  // Nibble-split moe_scale_mode = w13 | (w2 << 4)
V41_CONSTEXPR uint32_t kMoeScaleModeW2Shift      = 4u;
V41_CONSTEXPR uint32_t kHybridB2LastLayer        = 35u;    // L0..L35 B2 Sparse Dir, L36..L39 C4 (legacy)
V41_CONSTEXPR uint32_t kC4TileBytes              = 4224u;  // 128 B 4-bit scales + 4096 B FP4
V41_CONSTEXPR uint32_t kC4TileU32s               = 1056u;  // 4224 / 4
V41_CONSTEXPR uint32_t kB2TileBytes              = 8320u;  // 128 B 2-bit scales + 8192 B FP4 (BK=256)
V41_CONSTEXPR uint32_t kP3B2LegacyCsrMagic       = 0x32423431u; // "14B2" (legacy dense row_off)
V41_CONSTEXPR uint32_t kP3B2SparseDirMagic       = 0x32533431u; // "14S2" (v3 2-level sparse dir, 0.505 MiB/36L)
V41_CONSTEXPR uint32_t kP3B2KOuterDirMagic       = 0x324B3431u; // "14K2" (UP-6 K-outer W2 sparse dir)
V41_CONSTEXPR uint32_t kC4W13Nt                  = 72u;    // 2304 / 32 (32 W1 + 32 W3 = BN=64)
V41_CONSTEXPR uint32_t kC4W13Kt                  = 40u;    // 5120 / 128 (BK=128)
V41_CONSTEXPR uint32_t kC4W2_64Nt                = 80u;    // 5120 / 64 (BN=64)
V41_CONSTEXPR uint32_t kC4W2_64Kt                = 18u;    // 2304 / 128 (BK=128)

// SplitZip-12b Unified Head & Embed Constants (0.927 GiB head, 64x64 tiles, 4-regime zero-spill hybrid)
V41_CONSTEXPR uint8_t  kSplitZip12ExpBase        = 112u;
V41_CONSTEXPR uint32_t kHeadSz12TileEscOffCount  = 161601u; // (129280 / 64) * (5120 / 64) + 1

// UP1-P13 Cold-Load Packer Thread Caps (36-core M5 Ultra)
V41_CONSTEXPR uint32_t kMaxPackThreads             = 24u; // Default: >=12 cores free for watchdogd/vm_pageout/NVMe IRQs
V41_CONSTEXPR uint32_t kMaxPackThreadsSweepCeiling = 28u; // Env-tunable ceiling for non-overlapped sweep
V41_CONSTEXPR uint32_t kDiskStreamEngramMaxThreads = 16u; // Keep DiskStreamEngramReader capped at 16u

// Runtime, Lazy POT StatePool, Verify, Freed Ring & Residency Hardware Guard Constants
V41_CONSTEXPR uint32_t kMaxBatch                 = 256u;
V41_CONSTEXPR uint32_t kMaxPrefillChunk          = 8192u;
V41_CONSTEXPR uint32_t kDefaultPrefillChunk      = 4096u;
V41_CONSTEXPR uint32_t kVerifyMetaCapM           = 512u;   // UnifiedStepMeta verify row capacity
V41_CONSTEXPR uint32_t kVerifyStageCapM          = 512u;   // NP-3: active compute/staging cap sum(R) <= 512
V41_CONSTEXPR uint32_t kVerifyPoolRows           = 262144u; // UP2-P6: retained 256 MiB default decoupled from kVerifyStageCapM (0 regression on B*R<=512!)
V41_CONSTEXPR uint32_t kVerifyScratchMinRows     = 131072u; // UP2-P6: verify_scratch_k/m >= 2 * max(131072u, kVerifyStageCapM * kIdxTopK)
V41_CONSTEXPR uint64_t kArgRingTotalBytes        = (16ULL << 20); // 16 MiB total parameter ring
V41_CONSTEXPR uint64_t kArgRingSlotBytes         = 5592320ULL;    // UP2-P6 / NP-1: 3 x 5.33 MiB, 128 B-aligned (<= 16 MiB)
V41_CONSTEXPR uint32_t kDsparkMkParamsSlotCap    = 128u;    // Per-CB-slot P9MarkovParams entries
V41_CONSTEXPR uint64_t kDsparkMkParamsEntryBytes = 256ULL;  // Stride per P9MarkovParams entry
V41_CONSTEXPR uint64_t kDsparkMkParamsSlotBytes  = uint64_t(kDsparkMkParamsSlotCap) * kDsparkMkParamsEntryBytes; // 32 KiB / slot
V41_CONSTEXPR uint64_t kDsparkMkParamsTotalBytes = 3ULL * kDsparkMkParamsSlotBytes; // 3 x 32 KiB = 96 KiB
V41_CONSTEXPR uint64_t kP5VerifyScoresMaxBytes   = (128ULL << 20); // 128 MiB idx_scores_u16 cap (materialized verify)
V41_CONSTEXPR uint32_t kVerifyMaxTreeNodes       = 64u;    // uint64_t anc_mask + tmask_sh[64] (R <= 64)
V41_CONSTEXPR uint32_t kP9DsparkMaxReadoutB      = 32u;    // V41CycleReadout fixed 32-slot fast readout
V41_CONSTEXPR uint32_t kP9DsparkMaxEmitPerRow    = kVerifyMaxTreeNodes; // NP-9: 64u single-source-of-truth!
V41_CONSTEXPR uint32_t kDraftMaxNeural           = 5u;     // NP-9: decoupled from kP9DsparkMaxEmitPerRow (-173.59 MiB!)
V41_CONSTEXPR uint32_t kDsparkCaptureMaxRows     = 256u;   // UP2-P9 SSoT (reconciles exec.mm:594 & step_dispatcher.mm:1309)
V41_CONSTEXPR uint32_t kP9ReadoutFlagOverflow    = (1u << 0);
V41_CONSTEXPR uint32_t kP9ReadoutFlagKernel1b    = (1u << 1);
V41_CONSTEXPR uint32_t kP9ReadoutFlagEmptyMask   = (1u << 2); // NP-9: fail-closed empty grammar mask / !isfinite(z_max)
V41_CONSTEXPR int32_t  kP9InvalidTokenSentinel   = -1;        // NP-9: NEVER emit BOS 0 on fail-closed!
// UP2-P9 canonical MTL4ArgumentTable slot limits & high-slot pinning (slots 0..30 ONLY; slot 31 illegal!)
V41_CONSTEXPR uint32_t kV41MaxBufferBindCount    = 31u;
V41_CONSTEXPR uint32_t kV41ArgSlotMinPinned      = 20u;
V41_CONSTEXPR uint32_t kV41ArgSlotMaxPinned      = 30u;
V41_CONSTEXPR uint32_t kV41PinSlotP7VerifyReject0 = 20u;   // Coordinated with UP2-P7
V41_CONSTEXPR uint32_t kV41PinSlotP7VerifyReject1 = 21u;   // Coordinated with UP2-P7
V41_CONSTEXPR uint32_t kV41PinSlotP7VerifyReject2 = 22u;   // Coordinated with UP2-P7
V41_CONSTEXPR uint32_t kV41PinSlotStepHdr        = 23u;
V41_CONSTEXPR uint32_t kV41PinSlotMsMeta         = 24u;
V41_CONSTEXPR uint32_t kV41PinSlotPositions      = 25u;
V41_CONSTEXPR uint32_t kV41PinSlotActiveSlots    = 26u;
V41_CONSTEXPR uint32_t kV41PinSlotInlineRope     = 27u;
V41_CONSTEXPR uint32_t kV41PinSlotStatePool      = 28u;
V41_CONSTEXPR uint32_t kV41PinSlotP9CtxRing      = 29u;
V41_CONSTEXPR uint32_t kV41PinSlotP9PhiloxSeeds  = 30u;
V41_STATIC_ASSERT(kV41MaxBufferBindCount == 31u, "Metal 4 MTL4ArgumentTable maxBufferBindCount is 31");
V41_STATIC_ASSERT(kV41ArgSlotMaxPinned < kV41MaxBufferBindCount, "Pinned slots must never touch slot 31");
V41_STATIC_ASSERT(kV41ArgSlotMaxPinned - kV41ArgSlotMinPinned + 1u == 11u, "Top-11 pinned slots 20..30");
// UP2-P9 canonical TopKLogprobRow ABI (24 B header + 8 * lp_k B; 35,328 B @ B=32 R=6 K=20; 0 extra slots!)
V41_CONSTEXPR uint32_t kTopKLogprobHeaderBytes   = 24u;
V41_CONSTEXPR uint32_t kTopKLogprobEntryBytes    = 8u;
V41_CONSTEXPR uint32_t kTopKLogprobMaxK          = 256u;
V41_CONSTEXPR uint16_t kTopKLogprobFlagOverflow  = uint16_t(1u << 0);
V41_CONSTEXPR uint16_t kTopKLogprobFlagExactDf64 = uint16_t(1u << 1);
V41_CONSTEXPR uint16_t kTopKLogprobFlagChosenInK = uint16_t(1u << 2);
V41_CONSTEXPR uint16_t kTopKLogprobFlagEmptyMask = uint16_t(1u << 3);
V41_CONSTEXPR uint32_t kNumDescriptorSlots       = 3u;
V41_CONSTEXPR uint32_t kArmBIntraStepAllocSlots  = 5u;     // UP3-P2/P10: intra-step Arm B alloc ring (keeps kNumDescriptorSlots == 3u!)
V41_CONSTEXPR uint32_t kDsparkConfLogitsRingSlots = kNumDescriptorSlots; // NP-8 x NP-1: 3-slot sc.dspark_conf_logits[3]
V41_CONSTEXPR uint32_t kDsparkConfLogitsMaxK     = 8u;
V41_CONSTEXPR uint32_t kDsparkConfLogitsSlotBytes = kP9DsparkMaxReadoutB * kDsparkConfLogitsMaxK * 4u; // 1,024 B/slot (3 KiB total)
V41_CONSTEXPR uint32_t kFreedPagesRingSlots      = kNumDescriptorSlots; // NP-1: 3 per-CB-slot SPSC rings
V41_CONSTEXPR uint32_t kFreedPagesRingCap        = 8192u;  // NP-1: 8192 * 8 B = 64 KiB/slot (8.0-cycle margin @ B=256!)
V41_CONSTEXPR uint32_t kPageRows                 = 128u;
V41_CONSTEXPR uint32_t kMaxPagesPerSeq           = 16384u; // 16384 * 128 = 2,097,152 compressed rows (2M+)
V41_CONSTEXPR uint32_t kWinSize                  = 128u;
V41_CONSTEXPR uint32_t kWinRowBytes              = 528u;   // 512 B FP8 + 16 B UE8M0
V41_CONSTEXPR uint32_t kCompRowBytes             = 288u;   // 256 B FP4 + 32 B E4M3
V41_CONSTEXPR uint32_t kIdxRowBytes              = 68u;    // 64 B FP4 + 4 B UE8M0
// UP2-P8 internal paged Split-SoA layout (64 B FP4 plane @ +0, 4 B UE8M0 plane @ +8192; ZERO SSD format bump!)
V41_CONSTEXPR uint32_t kIdxFp4Bytes              = 64u;
V41_CONSTEXPR uint32_t kIdxScaleBytes            = 4u;
V41_CONSTEXPR uint32_t kIdxSoaFp4Off             = 0u;
V41_CONSTEXPR uint32_t kIdxSoaScaleOff           = kPageRows * kIdxFp4Bytes; // 8,192 B
V41_CONSTEXPR uint32_t kIdxPageBytes             = kPageRows * kIdxRowBytes; // 8,704 B
V41_CONSTEXPR uint32_t kIdxMaxSlabs              = 8u;     // slabs 0..3 + idx_page_slab_ptrs_hi[0..3]
V41_CONSTEXPR uint32_t kP5WalkfirstMaxVis        = 16384u; // 0-alloca scalar register walkfirst ceiling
V41_CONSTEXPR uint32_t kP5HybridChunkMaxCtx      = 131072u;// Option B (<= 128 MiB scores_u16 kFuseHist 1W+1R)
V41_CONSTEXPR uint32_t kP5HybridStreamMinCtx     = 262144u;// Option A (NP-2 Pigeonhole-exact streaming)
V41_STATIC_ASSERT(kIdxFp4Bytes + kIdxScaleBytes == kIdxRowBytes, "Idx FP4 + scale must equal 68 B");
V41_STATIC_ASSERT(kIdxSoaScaleOff == 8192u, "Idx Split-SoA scale offset must be 8,192 B");
V41_STATIC_ASSERT(kIdxSoaScaleOff + kPageRows * kIdxScaleBytes == kIdxPageBytes, "Idx Split-SoA page size must be 8,704 B");
V41_STATIC_ASSERT(kIdxPageBytes == 8704u, "Idx Split-SoA page size must be 8,704 B");
V41_CONSTEXPR uint32_t kDefaultKvSlabShift       = 17u;    // 131,072 pg = 4.50 GiB KV (+1.0625 GiB Idx = 5.5625 GiB paired)
V41_CONSTEXPR uint32_t kDefaultKvSlabMask        = (1u << kDefaultKvSlabShift) - 1u; // 0x1FFFFu
V41_CONSTEXPR uint32_t kMaxIdxSlabs              = 8u;     // UP3-P2: lo[4] + hi[4] hardware slab pointer array cap
V41_CONSTEXPR uint32_t kDefaultIdxSlabShift      = 18u;    // UP3-P2: 131,072 pg = 1.0625 GiB/slab (5 <= kMaxIdxSlabs=8u: lo[4]+hi[4]!)
V41_CONSTEXPR uint32_t kDefaultIdxSlabMask       = (1u << kDefaultIdxSlabShift) - 1u; // 0x3FFFFu
V41_CONSTEXPR uint32_t kUp3IdxSlabShift          = 17u;    // UP3-P2: 131,072 pg/slab == kDefaultKvSlabShift (5 <= kMaxIdxSlabs=8u!)
V41_CONSTEXPR uint32_t kUp3IdxSlabMask           = (1u << kUp3IdxSlabShift) - 1u; // 0x1FFFFu
V41_CONSTEXPR uint32_t kP3B2Base120              = 120u;   // UP3-P8: expanded per-tensor b2_base=120u (L36.w2, L37.w2, L38.w2, L39.w3, L39.w2)
V41_CONSTEXPR uint32_t kP6OGroupStridePadded4128 = 4128u;  // UP3-P9: [M,8,4128] padded o_group stride (+2/+4 MiB)
V41_CONSTEXPR uint32_t kP6OGroupStridePadded4160 = 4160u;  // UP3-P9: [M,8,4160] 128B-aligned padded o_group stride (+4/+8 MiB)
V41_CONSTEXPR uint32_t kPrevTop512SrcLayers      = 4u;     // UP3-P5: {L2, L8, L14, L20}
V41_CONSTEXPR uint32_t kPrevTop512Bytes          = 2097152u; // 4 * 256 * 512 * 4 B = 2.000 MiB exact in Set 23!
V41_CONSTEXPR uint64_t kV41TailMagic             = 0x31544C4941543456ULL; // "V4TAILT1" LE
V41_CONSTEXPR uint64_t kV41ShardMagic            = 0x003242564B313456ULL; // "V41KVB2\0" LE
V41_CONSTEXPR uint16_t kV41TailFormatVersion     = 2u;
V41_CONSTEXPR uint16_t kV41ShardFormatVersion    = 2u;
V41_CONSTEXPR uint32_t kV41TailSlotFlagActive        = (1u << 0);
V41_CONSTEXPR uint32_t kV41TailSlotFlagHasOddPartial = (1u << 1);
V41_CONSTEXPR uint32_t kV41TailSlotFlagCowRestored   = (1u << 2);
V41_CONSTEXPR uint32_t kV41TailSlotFlagHasImageMask  = (1u << 3);
V41_CONSTEXPR uint32_t kV41TailSlotFlagEngramMapped  = (1u << 4); // FAIL-CLOSED guard post exec.mm:7154,8897 fix!
V41_CONSTEXPR uint32_t kKvShardTier16KBlocks     = 64u;    // UP3-P2 DT_16K_64K: 16K tier (64 x 256 tok)
V41_CONSTEXPR uint32_t kKvShardTier64KBlocks     = 256u;   // UP3-P2 DT_16K_64K: 64K tier (256 x 256 tok)
V41_CONSTEXPR uint32_t kV41Align16K              = 16384u;
V41_CONSTEXPR uint32_t kV41PartialKvGateRow0Bytes = kNumRatio2SrcLayers * kHeadDim * 4u * 2u; // 12,288 B
V41_CONSTEXPR uint32_t kV41DsparkCtxRingBytes    = kDsparkNumLayers * kDsparkCtxRingLen * kHeadDim * 2u; // 393,216 B
V41_CONSTEXPR uint32_t kV41WinRingSlotBytes      = kNumLayers * kWinSize * kWinRowBytes; // 2,703,360 B (165 x 16 KiB exact; NO Set 23 pad!)
V41_CONSTEXPR uint32_t kMaxRefPagesUpfront       = 655360u;// 5 * 131,072 pg = 2.50 MiB static refcount table
V41_CONSTEXPR uint32_t kDecodeLease2048Pages     = 40u;    // Exact 2048-tok lease: 3*8 (r=2) + 16 (r=1) = 40 paired pg
V41_CONSTEXPR uint32_t kMaxResidencySets         = 32u;    // Hard MTL4CommandQueue limit (SIGABRT at #33)
V41_CONSTEXPR uint32_t kBootResidencySets        = 24u;    // Design B: 12 BB + Set12(Dense+DSpark) + 7 ECF4 + Set20(KV 0..2) + Set22(Idx) + Set23(State) + Set24(Scratch)
V41_CONSTEXPR uint32_t kDefaultResidencySets     = 25u;    // Legacy compatibility: 13 BB + 7 ECF4 + 2 KV (Sets 20..21) + 1 Idx + 1 State + 1 Scratch
V41_CONSTEXPR uint32_t kMaxRamEcf4ResidencySets  = 25u;    // Design B: 24 sets for 1..3 KV slabs, 25 sets for 4..5 KV slabs (ZERO Set 25..30 collision!)
V41_CONSTEXPR uint32_t kV3ResidencyActiveSets    = 24u;    // NP-10 24/32 map (8 spare): 12 MoE + Set12 + 7 Engram + Set20(3x4.5G) + Set21(2x4.5G) + Set22'(Idx+State32) + Set24(Scratch)
V41_CONSTEXPR uint32_t kV3ResidencySpareSets     = kMaxResidencySets - kV3ResidencyActiveSets; // 8u spare sets
V41_CONSTEXPR uint32_t kUp4MaxActiveResidencySets = 29u;   // UP-4 max: 12 MoE + Set12 + 7 Engram + 5 paired slabs + State32@22 + Set24b@23 + Set24a@24 + SSD@28
V41_CONSTEXPR uint32_t kUp4MinSpareResidencySets  = kMaxResidencySets - kUp4MaxActiveResidencySets; // 3u spare ({29,30,31})
V41_CONSTEXPR uint32_t kUp4StatePoolSetId         = 22u;   // UP4-P6 target: State32 migrated 23 -> 22
V41_CONSTEXPR uint32_t kUp4ScratchPrefillSetId    = 23u;   // UP4-P5/P6 target: Set 24b transient prefill arena
V41_CONSTEXPR uint32_t kUp4SsdRingSetId           = 28u;   // UP4-P7 target: 0.250 GiB Direct-DMA SSD staging ring
V41_CONSTEXPR uint32_t kDenseHeadDsparkSetId     = 12u;    // Default DSpark co-residency (16.14-16.51 GiB <= 23.0 GiB)
V41_CONSTEXPR uint32_t kLazyKvSet0Id             = 20u;    // Design B / NP-10 Set 20: KV slabs 0..2 (3 x 4.50 GiB = 13.50 GiB <= 23 GiB)
V41_CONSTEXPR uint32_t kLazyKvSet0Slabs          = 3u;
V41_CONSTEXPR uint32_t kLazyKvSet1Id             = 21u;    // Design B / NP-10 Set 21: KV slabs 3..4 (2 x 4.50 GiB =  9.00 GiB <= 23 GiB)
V41_CONSTEXPR uint32_t kLazyKvSet1Slabs          = 2u;
V41_CONSTEXPR uint32_t kIdxStateMergedSetId      = 22u;    // NP-10 Set 22': Idx + State32 merged (5.40 GiB <= 23 GiB)
V41_CONSTEXPR uint32_t kRuntimeScratchSetId      = 24u;    // NP-10 Set 24: Scratch (separate from Set 22')
V41_CONSTEXPR uint32_t kHybridKvOverflowSetStart = 25u;    // Sets 25..30: Hybrid SSD KV overflow (100% preserved, 0 collision!)
V41_CONSTEXPR uint32_t kHybridKvOverflowSetCount = 6u;
V41_CONSTEXPR uint32_t kDrafterSetId             = 31u;    // Optional isolated hot-swap drafter set (protected from clear loops!)
V41_CONSTEXPR uint64_t kMaxSetBytes              = (23ULL << 30); // 23 GiB < 24 GiB (mlx#4211)
V41_CONSTEXPR uint64_t kMaxBlitChunkBytes        = (2ULL << 30);  // 2 GiB (macOS 27.2.1 >4GiB copy/fill bug)
V41_CONSTEXPR uint32_t kMaxPersistentTGs         = 160u;
V41_CONSTEXPR uint32_t kAdaptiveM8192KvThrottleGiB = 40u;
V41_CONSTEXPR uint32_t kHybridEngramKvTriggerGiB = 42u;
V41_CONSTEXPR uint32_t kHybridEngramKvRevertGiB  = 36u;
V41_CONSTEXPR uint32_t kMaxStaticOpsPerLayer     = 24u;
V41_CONSTEXPR uint32_t kMaxDynamicOpsPerStep     = 4032u;

// Unconditional compile-time constant invariants (BOTH C++20 and MSL 4.1)
V41_STATIC_ASSERT(uint64_t(kMaxBatch) * kWinSize * kWinRowBytes * kNumLayers == 692060160ULL, "win_ring must be 660.0 MiB");
V41_STATIC_ASSERT(uint64_t(kNumKvSrcLayers) * kMaxBatch * kMaxPagesPerSeq * 4ULL == 67108864ULL, "page_table must be 64.0 MiB");
V41_STATIC_ASSERT(uint64_t(kMaxBatch) * kNumRatio2SrcLayers * kHeadDim * 4ULL == 1572864ULL, "partial array must be 1.5 MiB (UP6-P8 row-1 trim)");
V41_STATIC_ASSERT(kC4W13Nt * 32u == kMoeInter && kC4W13Kt * 128u == kDim, "C4 W13 tile grid mismatch");
V41_STATIC_ASSERT(kC4W2_64Nt * 64u == kDim && kC4W2_64Kt * 128u == kMoeInter, "C4 W2_64 tile grid mismatch");
V41_STATIC_ASSERT(kHeadSz12TileEscOffCount == (kVocabSize / 64u) * (kDim / 64u) + 1u, "tile_esc_off count mismatch");
V41_STATIC_ASSERT((1u << kDefaultKvSlabShift) == 131072u, "kv_slab_shift=17 must yield 131,072 pages/slab");
V41_STATIC_ASSERT(5u * (1u << kDefaultKvSlabShift) == kMaxRefPagesUpfront, "5 lazy slabs must equal 655,360 pages");
V41_STATIC_ASSERT(5u * (1u << kDefaultIdxSlabShift) >= kMaxRefPagesUpfront, "5 idx slabs at shift=17 must cover 655,360 pages (lo[4]+hi[4]<=8)");
V41_STATIC_ASSERT(kHybridKvOverflowSetStart + kHybridKvOverflowSetCount == kDrafterSetId, "hybrid KV sets 25..30 must end before Slot 31");
V41_STATIC_ASSERT(kMaxRamEcf4ResidencySets <= kMaxResidencySets - 7u, "Design B RAM ECF4 sets must leave >=7 spare sets below 32");
V41_STATIC_ASSERT(kV3ResidencyActiveSets == 24u && kV3ResidencySpareSets == 8u, "NP-10 24/32 residency map must leave 8 spare sets");
V41_STATIC_ASSERT(kUp4MaxActiveResidencySets == 29u && kUp4MinSpareResidencySets == 3u, "UP-4 29/32 residency map must leave 3 spare sets");
V41_STATIC_ASSERT(kUp4MaxActiveResidencySets <= kMaxResidencySets - 3u, "UP-4 active residency sets must leave >=3 spare sets below 32");
V41_STATIC_ASSERT(kUp4StatePoolSetId == 22u && kUp4ScratchPrefillSetId == 23u && kUp4SsdRingSetId == 28u, "UP-4 canonical set IDs (22/23/28)");
V41_STATIC_ASSERT(kLazyKvSet0Slabs + kLazyKvSet1Slabs == 5u, "Set 20 (3x4.5G) + Set 21 (2x4.5G) must cover 5 KV slabs");
V41_STATIC_ASSERT(kIdxStateMergedSetId == 22u && kRuntimeScratchSetId == 24u, "Set 22' (Idx+State32) and Set 24 (Scratch) IDs");
V41_STATIC_ASSERT(kVerifyStageCapM == 512u && kVerifyStageCapM == kVerifyMetaCapM, "NP-3 kVerifyStageCapM must be 512u");
V41_STATIC_ASSERT(kVerifyPoolRows == 262144u && uint64_t(kVerifyPoolRows) * kHeadDim * 2ULL == (256ULL << 20), "UP2-P6 kVerifyPoolRows must retain 256 MiB default decoupled from kVerifyStageCapM");
V41_STATIC_ASSERT(kVerifyScratchMinRows == 131072u && (kVerifyStageCapM * kIdxTopK) >= kVerifyScratchMinRows, "UP2-P6 verify_scratch_k/m >= 2 * max(131072u, kVerifyStageCapM * kIdxTopK)");
V41_STATIC_ASSERT((kArgRingSlotBytes % 128ULL) == 0ULL && uint64_t(kNumDescriptorSlots) * kArgRingSlotBytes <= kArgRingTotalBytes, "UP2-P6 NP-1 arg_ring must split 16 MiB into 3 x 5,592,320 B 128 B-aligned slices");
V41_STATIC_ASSERT(kDsparkMkParamsSlotBytes == 32768ULL && kDsparkMkParamsTotalBytes == uint64_t(kNumDescriptorSlots) * kDsparkMkParamsSlotBytes, "UP2-P6 DsparkQ4Dispatcher::mk_params_ring_buf must be 3 x 32 KiB");
V41_STATIC_ASSERT((kWinRowBytes % 16u) == 0u, "kWinRowBytes (528 B) must be 16 B-aligned for uint4 gather");
V41_STATIC_ASSERT((kCompRowBytes % 16u) == 0u, "kCompRowBytes (288 B) must be 16 B-aligned for uint4 gather");
V41_STATIC_ASSERT((kIdxRowBytes % 16u) != 0u && (kIdxRowBytes % 4u) == 0u, "kIdxRowBytes (68 B) is 4 B-aligned only; MUST use uint32_t, never uint4");
V41_STATIC_ASSERT(kP5VerifyScoresMaxBytes == (128ULL << 20), "kP5VerifyScoresMaxBytes must be 128 MiB");
V41_STATIC_ASSERT(kP9DsparkMaxEmitPerRow == kVerifyMaxTreeNodes && kP9DsparkMaxEmitPerRow == 64u, "NP-9 kP9DsparkMaxEmitPerRow must be 64u");
V41_STATIC_ASSERT(kDraftMaxNeural == 5u, "NP-9 kDraftMaxNeural must remain decoupled at 5u");
V41_STATIC_ASSERT(kP9ReadoutFlagEmptyMask == (1u << 2) && kP9InvalidTokenSentinel == -1, "NP-9 fail-closed mask flag & -1 sentinel");
V41_STATIC_ASSERT(kDsparkConfLogitsRingSlots == 3u && kDsparkConfLogitsSlotBytes == 1024u, "NP-8 x NP-1 [3]-slot conf_logits ring (3 KiB)");
V41_STATIC_ASSERT(kFreedPagesRingSlots == 3u && kFreedPagesRingCap == 8192u, "NP-1 per-CB-slot SPSC freed ring 3 x 8192");
V41_STATIC_ASSERT((kFreedPagesRingCap & (kFreedPagesRingCap - 1u)) == 0u, "kFreedPagesRingCap must be power of two");
V41_STATIC_ASSERT(kL39W2B2Base == 120u && kL39W2LayerIdx == 39u, "NP-10 L39 W2 B2 base must be 120u");
V41_STATIC_ASSERT(kNumDescriptorSlots == 3u && kArmBIntraStepAllocSlots == 5u, "UP3 Arm B ring must be separate from kNumDescriptorSlots==3u");
V41_STATIC_ASSERT(kMaxIdxSlabs == 8u && kUp3IdxSlabShift == 17u && kUp3IdxSlabMask == 0x1FFFFu, "UP3 idx slab shift=17 constants");
V41_STATIC_ASSERT(5u * (1u << kUp3IdxSlabShift) == kMaxRefPagesUpfront, "5 idx slabs at shift=17 must equal 655,360 pages");
V41_STATIC_ASSERT(kP3B2Base120 == 120u, "UP3 expanded b2_base=120u");
V41_STATIC_ASSERT(kP6OGroupStridePadded4128 == 4128u && kP6OGroupStridePadded4160 == 4160u, "UP3 padded o_group strides");
V41_STATIC_ASSERT(kPrevTop512SrcLayers * kMaxBatch * kIdxTopK * 4u == kPrevTop512Bytes, "prev_top512 must be 2.000 MiB exact");
V41_STATIC_ASSERT(kV41TailMagic == 0x31544C4941543456ULL && kV41ShardMagic == 0x003242564B313456ULL, "UP3 tail/shard magics");
V41_STATIC_ASSERT(kV41TailSlotFlagEngramMapped == (1u << 4), "UP3 kV41TailSlotFlagEngramMapped must be bit4");
V41_STATIC_ASSERT(kKvShardTier16KBlocks == 64u && kKvShardTier64KBlocks == 256u, "UP3 DT_16K_64K shard tiers");
V41_STATIC_ASSERT(kV41PartialKvGateRow0Bytes == 12288u, "odd partial row0 pair must be 12 KiB");
V41_STATIC_ASSERT(kV41DsparkCtxRingBytes == 393216u && (kV41DsparkCtxRingBytes % kV41Align16K) == 0u, "dspark ctx ring must be 24 x 16 KiB exact");
V41_STATIC_ASSERT(kV41WinRingSlotBytes == 2703360u && (kV41WinRingSlotBytes % kV41Align16K) == 0u, "packed win_ring slot must be 165 x 16 KiB exact");

// ============================================================================
// 2. DUAL-COMPILER BIT-PACKING HELPERS & ENUMERATIONS
// ============================================================================
inline uint32_t v41_pack_c4_moe_base(uint8_t base_w13, uint8_t base_w2, uint8_t topk = 0u, uint8_t flags_ext = 0u) {
    return uint32_t(base_w13) | (uint32_t(base_w2) << 8) | (uint32_t(topk) << 16) | (uint32_t(flags_ext) << 24);
}
inline uint32_t v41_unpack_c4_base_w13(uint32_t packed) {
    return packed & 0xFFu;
}
inline uint32_t v41_unpack_c4_base_w2(uint32_t packed) {
    uint32_t w2 = (packed >> 8) & 0xFFu;
    return w2 != 0u ? w2 : (packed & 0xFFu);
}
inline uint32_t v41_unpack_moe_topk(uint32_t packed) {
    uint32_t tk = (packed >> 16) & 0xFFu;
    return tk != 0u ? tk : kTopK;
}

// NP-10 nibble-split moe_scale_mode helpers: byte = w13 | (w2 << 4) (0 B ABI growth in LayerWeightPtrs!).
// Backwards-compatible: when upper nibble w2 == 0, unpack_w2 returns w13 (preserving legacy single-mode values).
inline uint8_t v41_pack_moe_scale_mode(uint8_t w13_mode, uint8_t w2_mode) {
    return uint8_t((w13_mode & kMoeScaleModeMask) | ((w2_mode & kMoeScaleModeMask) << kMoeScaleModeW2Shift));
}
inline uint8_t v41_unpack_moe_scale_mode_w13(uint8_t packed) {
    return uint8_t(packed & kMoeScaleModeMask);
}
inline uint8_t v41_unpack_moe_scale_mode_w2(uint8_t packed) {
    const uint8_t w2 = uint8_t((packed >> kMoeScaleModeW2Shift) & kMoeScaleModeMask);
    return (w2 != 0u) ? w2 : uint8_t(packed & kMoeScaleModeMask);
}

enum V41MoeScaleMode : uint8_t {
    kMoeScaleC4Inline4Bit          = 0u, // C4 [base..base+15] inline 128 B (L36..L39 legacy, all 3 MTP layers)
    kMoeScaleB2Inline2BitSparseDir = 1u, // B2 {119..122} inline 128 B + 14S2 2-level Sparse Dir (72/80 L0..L35 legacy; NP-10 2c L39.W2=120)
    kMoeScaleB2Inline2BitPostDelta = 1u, // Legacy alias
    kMoeScaleB2RegBmM2O1           = 2u, // B2 RegBM_M2_O1 (NP-10 2c default on L39 W2 ONLY w/ base=120!)
    kMoeScaleB1RegBmM2O1           = 3u, // B1 RegBM_M2_O1 (capacity opt-in --moe-scales=b1-capacity / sel7-capacity)
    kMoeScaleB2BaseNt              = 4u, // UP-6: 1 b/nt W2 / 2 b/nt W13 {119, 120}
    kMoeScaleB2BaseRow2Bit         = 5u, // UP-6: 2 b/row {119..122}
    kMoeScaleB2KOuter14K2          = 6u, // UP6-P4: K-outer W2 [E,2304,2560 B] + base_nt_1b + 14K2 sentinel kg_off[]
    kMoeScaleP11_7b_TB2            = 7u, // UP-6 Track B opt-in: P11-7b
    kMoeScaleP12_11b_TB2           = 8u, // UP-6 Track B opt-in: P12-11b
    kMoeScaleC4ExplicitNibble      = 0x0Fu, // Sentinel for nibble-split fallback (preferred: LayerWeightPtrs::moe_scale_mode_w2!)
    kMoeScaleP11_7b                = kMoeScaleP11_7b_TB2,
    kMoeScaleP12_11b               = kMoeScaleP12_11b_TB2,
};

// UP-6 helper for LayerWeightPtrs::moe_scale_mode_w2 (offset 453): 0 = inherit moe_scale_mode, 1+mode -> 254 modes!
inline uint8_t v41_decode_moe_scale_mode_w2_ext(uint8_t moe_scale_mode_w13, uint8_t moe_scale_mode_w2_ext) {
    return (moe_scale_mode_w2_ext != 0u) ? uint8_t(moe_scale_mode_w2_ext - 1u) : moe_scale_mode_w13;
}

// UP6-P4 K-Outer W2, PO-D2-4, W1 BK=512, & Track-B Dynamic Skip Constants
V41_CONSTEXPR uint32_t kP4KOuterW2MinLayer       = 3u;          // L0..L2 stay N-outer B2 (tau_l == 0)
V41_CONSTEXPR uint32_t kP4KOuterW2MaxLayer       = 37u;         // L38..L39 stay N-outer B2 (tau_l == 0)
V41_CONSTEXPR uint32_t kP4KOuterW2Kg             = 72u;         // kMoeInter / 32
V41_CONSTEXPR uint32_t kP4KOuterW2RowBytes       = 2560u;       // kDim / 2 = 20 exact 128 B CLs
V41_CONSTEXPR uint32_t kP4KOuterW2ScaleRowBytes  = 1280u;       // kDim * 2b / 8 = 10 exact 128 B CLs
V41_CONSTEXPR uint32_t kP4W1SplitBk              = 512u;        // 16 g32 groups x 32 rows -> 0 B pad bloat
V41_CONSTEXPR uint32_t kP4W1SplitSuperKt         = 10u;         // kDim / 512
V41_CONSTEXPR uint32_t kP4W1SplitSuperTileBytes  = 8320u;       // 128 B hdr + 8,192 B FP4 = 65 exact CLs
V41_CONSTEXPR uint32_t kP4W3SplitScaleRowBytes   = 40u;         // (kDim / 32) * 2b / 8 = 40 B/row (s^4 CL skip)
V41_CONSTEXPR uint32_t kP4FusedTgUBatch          = 32u;         // g32-batched tg_u[2][32][10] = 2,560 B (72 bars)
V41_CONSTEXPR uint32_t kP4MCapHardMax            = 2u;          // Hard cap: m_e in {1,2} sparse, m_e >= 3 dense NAX
V41_CONSTEXPR float    kP4PoD24NormalFactor      = 1.0672f;     // E4M3FN normal * BF16^2 RNE upper bound
V41_CONSTEXPR float    kP4PoD24SubnormalSlack    = 1.0f / 512.0f; // 2^-9 * sc_aq subnormal rounding slack
V41_CONSTEXPR uint32_t kP4SparseFlagTier0HqZero  = (1u << 0);   // Track A lossless exact Hq == 0 skip
V41_CONSTEXPR uint32_t kP4SparseFlagTwoStageW3W2 = (1u << 1);   // Secondary 2-stage W1 -> W3 -> WiSparse W2
V41_CONSTEXPR uint32_t kP4SparseFlagFusedG32     = (1u << 2);   // Optional g32-batched fused W3+W2
V41_CONSTEXPR uint32_t kP4SparseFlagRSparseBias  = (1u << 3);   // Optional bias term
V41_CONSTEXPR uint32_t kP4SparseFlagMLe2Only     = (1u << 4);   // m_e in {1,2} sparse, m_e >= 3 dense NAX
V41_CONSTEXPR uint32_t kP4SparseFlagW2_14K2      = (1u << 5);   // 14K2 (e,kg)-major sentinel kg_off[] directory
V41_CONSTEXPR uint32_t kP4SparseFlagW2BaseNt1b   = (1u << 6);   // base_nt_1b in {119, 120} per (e, kg)
V41_CONSTEXPR uint32_t kP4SparseFlagOptInW32Skip = (1u << 7);   // Track B --opt-in-moe-w32-skip (OFF by default!)
V41_CONSTEXPR uint32_t kP4SparseFlagMLe1Only     = (1u << 8);   // Dynamic M_cap(beta): m_e == 1 only when beta<=0.90
V41_CONSTEXPR uint32_t kP4NSplit160tg6sgFused    = 0u;          // B=1 primary: 160 TGs = 2.00w, 0 B partials, has_shared==2u
V41_CONSTEXPR uint32_t kP4NSplit20_1CL_120tg     = 1u;          // B=1 die-proof: 20x6=120 TGs, 128 B CL/row, BF16 partials
V41_CONSTEXPR uint32_t kP4NSplit20xK2_240tg      = 2u;          // B=1 die-proof alt: 240 TGs = 3.00w, BF16 partials

inline bool v41_p4_layer_allows_kouter(uint32_t layer_idx) {
    return (layer_idx >= kP4KOuterW2MinLayer) && (layer_idx <= kP4KOuterW2MaxLayer);
}

inline uint32_t v41_p4_m_cap_from_beta(float beta, float s) {
    if (beta > 0.92f || s > 0.32f) return 2u;
    return 1u;
}

inline bool v41_p4_route_m_cap_sparse(uint32_t m_e, uint32_t m_cap_max) {
    const uint32_t eff_cap = (m_cap_max < kP4MCapHardMax) ? m_cap_max : kP4MCapHardMax;
    return (m_e >= 1u) && (m_e <= eff_cap);
}

// UP3-P8 per-tensor B2 base=120u helper covering exact 5 tensors from 16.99B-group scan:
//   L36.w2, L37.w2, L38.w2, L39.w3, L39.w2  (role: 0=w1, 1=w3, 2=w2)
inline bool v41_p3_is_b2_base_120_tensor(uint32_t layer_idx, uint32_t role) {
    return (role == 2u && layer_idx >= 36u && layer_idx <= 39u) || (role == 1u && layer_idx == 39u);
}
inline uint8_t v41_p3_tensor_b2_base(uint32_t layer_idx, uint32_t role) {
    return v41_p3_is_b2_base_120_tensor(layer_idx, role) ? uint8_t(kP3B2Base120) : uint8_t(119u);
}

enum V41RopeMode : uint32_t {
    kRopeModeTable      = 0u, // Legacy precomputed table (deprecated; retained for parity tests only)
    kRopeModeInlineYarn = 1u, // Default v3: 0 B dynamic RAM Inline YaRN RoPE (FP32 sincos, MTLMathModeSafe)
    kRopeModeChunkTable = 2u, // UP3-P9: 2/4 MiB FP32 m-indexed chunk RoPE table (host-shifted layer_cos/sin)
};

enum V41DenseBf16Bit : uint32_t {
    kDenseBf16IdxWeightsProj = (1u << 0),
    kDenseBf16IdxWk          = (1u << 1),
    kDenseBf16CompWkv        = (1u << 2),
    kDenseBf16CompWgate      = (1u << 3),
    kDenseBf16GateW          = (1u << 4), // UP6-P12: exact native BF16 ffn.gate.weight (40L+3MTP, -161.22 MB, 0 bit diffs)
};

enum V41MhcFlags : uint32_t {
    kMhcAttnPost      = (1u << 0),
    kMhcFfnPost       = (1u << 1),
    kMhcNeedXAttn     = (1u << 2),
    kMhcNeedXFfn      = (1u << 3),
    kMhcSkipFinalPost = (1u << 4),
};

enum V41GateScoreFunc : uint32_t {
    kGateScoreSoftmax      = 0u,
    kGateScoreSigmoid      = 1u,
    kGateScoreSqrtSoftplus = 2u,
};

enum V41LmHeadMode : uint32_t {
    kLmHeadSplitZip12Gemv      = 0u, // M = 1..16: SplitZip-12b GEMV (incl. unrolled gemv_b{3,6})
    kLmHeadSplitZip12NaxHybrid = 1u, // M = 17..256: 4-regime zero-spill hybrid (bm64/bm128/bm128_64_asym/2iter)
    kLmHeadSplitZip12NaxTile   = 1u, // Legacy alias
    kLmHeadSkip                = 2u, // Intermediate prefill chunks (skip_lm_head=true)
    kLmHeadInt8Gemv            = 3u, // UP6-P10 M = 1..16: Escape-free INT8 (Q8_0/g64/row) GEMV (0 B TGMem)
    kLmHeadInt8Nax             = 4u, // UP6-P10 M = 17..256: Escape-free INT8 NAX (16,384 B TGMem exact, device-L1 reg scales)
};

// UP6-P10: Escape-free INT8 T>0 lm_head format selector (Q8_0 g32 FP16 primary).
enum V41LmHeadInt8Mode : uint32_t {
    kLmHeadInt8Off      = 0u, // Strict 0.000-nat SplitZip-12b
    kLmHeadInt8Q80G32   = 1u, // Primary: INT8 g32 FP16 scale (703,283,200 B, 8.50 b/wt)
    kLmHeadInt8G64Fp16  = 2u, // Co-candidate: INT8 g64 FP16 scale (682,598,400 B, 8.25 b/wt)
    kLmHeadInt8PerRow   = 3u, // Co-benchmark: INT8 per-row FP32 scale (662,430,720 B, 8.00625 b/wt)
};

inline uint64_t v41_pack_head_int8_meta(uint32_t mode, uint32_t group_size, uint32_t flags = 0u) {
    return uint64_t(mode & 0xFFu) | (uint64_t(group_size & 0xFFFFu) << 8) | (uint64_t(flags) << 24);
}
inline uint32_t v41_unpack_head_int8_mode(uint64_t meta) {
    return uint32_t(meta & 0xFFu);
}
inline uint32_t v41_unpack_head_int8_group_size(uint64_t meta) {
    return uint32_t((meta >> 8) & 0xFFFFu);
}

enum V41DraftHeadMode : uint32_t {
    kDraftHeadQ4G32FullVocab     = 0u, // B<=32 (M<=160) single-pass Q4 affine g32 draft head
    kDraftHeadSplitZip12Exact    = 1u, // Exact SplitZip-12b fallback (when no draft head loaded)
    kDraftHeadQ8FullVocab        = 2u, // Pruned for lm_head (reserved enum value; DO NOT reuse!)
    kDraftHeadMxfp4G32FullVocab  = 3u, // NP-6: canonical MXFP4 g32 draft head (fixes enum 2u collision!)
    kDraftHeadInt4bG128FullVocab = 4u, // UP6-P11: canonical single-pass B=1..32 int4b_g128 (351.64 MB, 19.98 dB!)
};
V41_STATIC_ASSERT(kDraftHeadMxfp4G32FullVocab == 3u && kDraftHeadQ8FullVocab == 2u, "NP-6 draft head enum collision guard");
V41_STATIC_ASSERT(kDraftHeadInt4bG128FullVocab == 4u, "UP6-P11 int4b_g128 draft head enum");
V41_STATIC_ASSERT(uint64_t(kVocabSize) * (uint64_t(kDim / 2u) + uint64_t(kDim / 32u) * 4ULL) == 413696000ULL,
                  "Q4 affine g32 draft head must be 413.70 MB (0.385 GiB)");
V41_STATIC_ASSERT(uint64_t(kVocabSize) * (uint64_t(kDim / 2u) + uint64_t(kDim / 32u) * 1ULL) == 351641600ULL,
                  "MXFP4 g32 draft head must be 351.64 MB (-15.0% floor vs Q4 affine g32)");

enum V41EngramMode : uint8_t {
    kEngramEcf4BitPackRam    = 0u, // Default: 4-stream bit-packed ECF4 (158.21 GiB, Sets 13..19)
    kEngramEcf8OptRam        = 1u, // Optional 8-stream ECF8
    kEngramHybridSsd         = 2u, // Fallback when KV pressure exceeds RAM budget (detaches Sets 14..19)
};

// Canonical UP-4 command-buffer classification (shared across host scheduler, RLS & StepHeader)
enum V41CbKind : uint32_t {
    kCbKindDecode   = 0u,
    kCbKindPrefill  = 1u,
    kCbKindHybrid   = 2u,
    kCbKindFallback = 3u,
    kCbKindAux      = 4u,
};
#ifndef __METAL_VERSION__
namespace omlx::v41 {
enum class CbKind : uint32_t {
    kDecode   = kCbKindDecode,
    kPrefill  = kCbKindPrefill,
    kHybrid   = kCbKindHybrid,
    kFallback = kCbKindFallback,
    kAux      = kCbKindAux,
};
} // namespace omlx::v41
#endif

// Canonical UP-4 MultiSeqMeta / UnifiedStepMeta / UnifiedHybridExt / StepHeader / DSpark flag bits
V41_CONSTEXPR uint32_t kMultiSeqFlagHasPrefillBits   = (1u << 3);
V41_CONSTEXPR uint32_t kUnifiedFlagIsHybridPd        = (1u << 3);
V41_CONSTEXPR uint32_t kHybridFlagIsHybridPd         = (1u << 0);
V41_CONSTEXPR uint32_t kHybridFlagPfZeroCopyPrefix   = (1u << 1);
V41_CONSTEXPR uint32_t kHybridFlagPfCommitEngram     = (1u << 2);
V41_CONSTEXPR uint32_t kHybridFlagHasDecodeR1        = (1u << 3);
V41_CONSTEXPR uint32_t kHybridFlagOrderPfFirst       = (1u << 4);
V41_CONSTEXPR uint32_t kHybridFlagCedExactInvariance = (1u << 5);
V41_CONSTEXPR uint32_t kStepFlagIsHybridPd           = (1u << 5);
V41_CONSTEXPR uint32_t kDsparkFlagBaseLogitsFp16     = (1u << 3);

struct V41_ALIGNAS(64) HuffLut {
    uint8_t sym[256];
    uint8_t len[256];
};
V41_STATIC_ASSERT(sizeof(HuffLut) == 512, "HuffLut must be 512 B");

struct V41_ALIGNAS(16) TileDesc {
    uint16_t expert_id;
    uint16_t rows;
    uint16_t nt_idx;
    uint16_t bm_mode; // PR-ABI-2: 0=MR1, 1=MR2, 2=MR4, 3=BM8, 4=BM16_std, 5=BM16_fast, 6=BM32, 7=BM48, 8=BM64, 9=BM64_tail
    uint32_t row_start;
    uint32_t _pad;
};
V41_STATIC_ASSERT(sizeof(TileDesc) == 16, "TileDesc must be 16 B");

// ============================================================================
// 3. B2 2-LEVEL SPARSE EXPERT-TO-ROW DIRECTORY (14S2, 0.505 MiB / 36L, 0 B SPILL)
// ============================================================================
struct V41_ALIGNAS(64) B2SparseDirHeader {
    uint32_t magic;              // offset  0: kP3B2SparseDirMagic (0x32533431u "14S2")
    uint32_t num_experts;        // offset  4: 384 (target)
    uint32_t num_nt;             // offset  8: 72 for W13, 80 for W2
    uint32_t num_rows;           // offset 12: E * 2 * 2304 (W13) or E * 5120 (W2)
    uint32_t num_nonempty_rows;  // offset 16: rows with >= 1 escape
    uint32_t num_escapes;        // offset 20: total escape entries
    uint32_t nt_bitmap_byte_off; // offset 24: 64B-aligned offset -> uint32_t[(E * num_nt + 31)/32]
    uint32_t exp_off_byte_off;   // offset 28: 64B-aligned offset -> uint32_t[num_experts + 1]
    uint32_t row_ent_byte_off;   // offset 32: 64B-aligned offset -> B2SparseRowEntry[max(1, num_nonempty_rows)]
    uint32_t row_val_byte_off;   // offset 36: 64B-aligned offset -> uint16_t[max(1, num_escapes)] (lo8=kg, hi8=sc_true)
    uint32_t total_bytes;        // offset 40
    uint32_t _pad[5];            // offset 44..63
};
V41_STATIC_ASSERT(sizeof(B2SparseDirHeader) == 64, "B2SparseDirHeader must be 64 B");
V41_STATIC_ASSERT(alignof(B2SparseDirHeader) == 64, "B2SparseDirHeader align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<B2SparseDirHeader>, "B2SparseDirHeader standard-layout");

struct V41_ALIGNAS(8) B2SparseRowEntry {
    uint32_t row_id;             // offset 0: global row id in [0..num_rows)
    uint32_t esc_off_cnt;        // offset 4: bits[23:0]=esc_off, bits[31:24]=esc_cnt (<=160)
};
V41_STATIC_ASSERT(sizeof(B2SparseRowEntry) == 8, "B2SparseRowEntry must be 8 B");
V41_STATIC_ASSERT(alignof(B2SparseRowEntry) == 8, "B2SparseRowEntry align 8");

// UP-6 K-outer W2 sparse directory (14K2, magic kP3B2KOuterDirMagic = 0x324B3431u)
struct V41_ALIGNAS(8) B2KOuterKgEntry {
    uint16_t kg;                 // offset 0: K-group index [0..num_kg)
    uint16_t cnt;                // offset 2: escape entry count for this kg
    uint32_t off;                // offset 4: starting index in entry_val[]
};
V41_STATIC_ASSERT(sizeof(B2KOuterKgEntry) == 8, "B2KOuterKgEntry must be 8 B");
V41_STATIC_ASSERT(alignof(B2KOuterKgEntry) == 8, "B2KOuterKgEntry align 8");

// ============================================================================
// 3b. UP6-P4 K-OUTER (e, kg)-MAJOR DIRECTORY ("14K2", SENTINEL kg_off[]) & MoeSparsePtrs (128 B)
// ============================================================================
// Exact layout (0 cnt_10b overflow; L3..L37.W2 + base_nt_1b <= 461 KiB across 35L!):
//   - B2KOuterDirHeader (64 B)
//   - exp_off[num_experts + 1] uint32_t (indexes nonempty kg_off[])
//   - kg_bm[num_experts * 3] uint32_t (96 bits/exp covering kg in [0..71] for O(1) popcount)
//   - kg_off[num_nonempty_kg + 1] uint32_t (sentinel-terminated offsets into entries[]; 0 overflow!)
//   - entries[max(1, num_escapes)] uint32_t (bits[12:0]=row_n in [0..5119], bits[20:13]=sc_true)
//   - base_nt_1b[(num_experts * num_kg + 31) / 32] uint32_t (0 -> 119u, 1 -> 120u per (e, kg))
struct V41_ALIGNAS(64) B2KOuterDirHeader {
    uint32_t magic;              // offset  0: kP3B2KOuterDirMagic (0x324B3431u "14K2")
    uint32_t num_experts;        // offset  4: 384 (target)
    uint32_t num_kg;             // offset  8: 72 for W2 (kMoeInter / 32)
    uint32_t num_rows;           // offset 12: 5120 for W2 (kDim)
    uint32_t num_nonempty_kg;    // offset 16: count of (e, kg) pairs with >= 1 escape
    uint32_t num_escapes;        // offset 20: total escape entries
    uint32_t exp_off_byte_off;   // offset 24: 64B-aligned offset -> uint32_t[num_experts + 1]
    uint32_t kg_bm_byte_off;     // offset 28: 64B-aligned offset -> uint32_t[num_experts * 3]
    uint32_t kg_off_byte_off;    // offset 32: 64B-aligned offset -> uint32_t[num_nonempty_kg + 1]
    uint32_t entry_val_byte_off; // offset 36: 64B-aligned offset -> uint32_t[max(1, num_escapes)]
    uint32_t base_nt_byte_off;   // offset 40: 64B-aligned offset -> uint32_t[(E * num_kg + 31) / 32]
    uint32_t total_bytes;        // offset 44
    uint32_t _pad[4];            // offset 48..63
};
V41_STATIC_ASSERT(sizeof(B2KOuterDirHeader) == 64, "B2KOuterDirHeader must be 64 B");
V41_STATIC_ASSERT(alignof(B2KOuterDirHeader) == 64, "B2KOuterDirHeader align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<B2KOuterDirHeader>, "B2KOuterDirHeader standard-layout");

// Grouped UP6-P4 sparse pointers stored behind LayerWeightPtrs::_reserved[0] (offset 456).
// Strictly NO w3_row_norms_fp8 (permanently pruned per RT2-D2 swiglu_limit=10.0 proof!).
struct V41_ALIGNAS(64) MoeSparsePtrs {
    uint64_t w1_tiles_split;         // offset   0: optional W1 BK=512 (8,320 B = 65 exact CLs)
    uint64_t w3_tiles_split;         // offset   8: optional W3 [E, 2304, 2560 B]
    uint64_t w3_scales_split;        // offset  16: optional W3 [E, 2304, 40 B] (s^4 CL skip)
    uint64_t w1_b2_csr_ptr;          // offset  24: optional W1 14S2 blob
    uint64_t w3_b2_csr_ptr;          // offset  32: optional W3 14S2 blob
    uint64_t w2_kouter_tiles;        // offset  40: W2 [E, 2304, 2560 B] (20 exact CLs/k)
    uint64_t w2_kouter_scales;       // offset  48: W2 [E, 72, 1280 B] (10 exact CLs/kg)
    uint64_t w2_14k2_dir_ptr;        // offset  56: B2KOuterDirHeader* ("14K2", sentinel kg_off[])
    uint64_t w2_col_norms_fp8;       // offset  64: uint8_t[E, 2304] ceil_e4m3fn(||W2[:,k]||_2) (PO-D2-4)
    uint64_t w2_rsparse_bias;        // offset  72: optional bfloat[E, 5120]
    uint64_t b1_partials_ptr;        // offset  80: bfloat[topk, 5120] for N_split_20_1CL_120tg
    uint64_t w2_kouter_active_k_ptr; // offset  88: optional uint16_t[M_slots_padded, 2304]
    float    tau_layer;              // offset  96: 0.0f on L0..2, L38..39 & default Track A
    uint32_t sparse_flags;           // offset 100: kP4SparseFlag*
    uint32_t n_split_mode;           // offset 104: 0=160tg_6sg_fused, 1=20_1CL_120tg, 2=20xK2_240tg
    uint32_t m_cap_max;              // offset 108: hard capped <= 2u (m_e >= 3 -> dense NAX!)
    uint64_t w2_base_nt_1b_ptr;      // offset 112: uint32_t[(E * 72 + 31) / 32] (0=119u, 1=120u)
    uint64_t hq_active_mask_ptr;     // offset 120: uint32_t[M_slots_padded, 72] (non-atomic 288 B/row)
};
V41_STATIC_ASSERT(sizeof(MoeSparsePtrs) == 128, "MoeSparsePtrs must be 128 B");
V41_STATIC_ASSERT(alignof(MoeSparsePtrs) == 64, "MoeSparsePtrs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<MoeSparsePtrs>, "MoeSparsePtrs standard-layout");
V41_STATIC_ASSERT(kP4W1SplitSuperTileBytes == 8320u && (kP4W1SplitSuperTileBytes % 128u) == 0u, "W1 BK=512 must be 65 exact 128B CLs");
V41_STATIC_ASSERT(kP4KOuterW2RowBytes == 2560u && (kP4KOuterW2RowBytes % 128u) == 0u, "K-outer W2 row must be 20 exact 128B CLs");
V41_STATIC_ASSERT(kP4KOuterW2ScaleRowBytes == 1280u && (kP4KOuterW2ScaleRowBytes % 128u) == 0u, "K-outer W2 scale row must be 10 exact 128B CLs");

// ============================================================================
// 4. PER-LAYER GPU WEIGHT ADDRESS TABLE (LayerWeightPtrs[40], EXACTLY 512 B)
// ============================================================================
struct V41_ALIGNAS(128) LayerWeightPtrs {
    // --- Dense MXFP8 Weights + Native 2D UE8M0 Scales (128 B, offsets 0..127) ---
    uint64_t wq_a_w;
    uint64_t wq_a_s2d;
    uint64_t wkv_w;
    uint64_t wkv_s2d;
    uint64_t wq_b_w;
    uint64_t wq_b_s2d;
    uint64_t wo_a_w;
    uint64_t wo_a_s2d;
    uint64_t wo_b_w;
    uint64_t wo_b_s2d;
    uint64_t shared_w1_w;
    uint64_t shared_w1_s2d;
    uint64_t shared_w3_w;
    uint64_t shared_w3_s2d;
    uint64_t shared_w2_w;
    uint64_t shared_w2_s2d;

    // --- Conditional / Sparse-Layer Dense Weights + 2D Scales (96 B, offsets 128..223) ---
    uint64_t engram_wkv_w;
    uint64_t engram_wkv_s2d;
    uint64_t idx_wq_b_w;
    uint64_t idx_wq_b_s2d;
    uint64_t idx_weights_proj_w;
    uint64_t idx_weights_proj_s2d;
    uint64_t idx_wk_w;
    uint64_t idx_wk_s2d;
    uint64_t comp_wkv_w;
    uint64_t comp_wkv_s2d;
    uint64_t comp_wgate_w;
    uint64_t comp_wgate_s2d;

    // --- Routed MoE C4 Inline (mode=0) or B2 Inline + 14S2 Sparse Dir (mode=1) (32 B, 224..255) ---
    uint64_t w13_moe_tiles;          // offset 224
    uint64_t w2_moe_tiles;           // offset 232
    uint64_t w13_b2_delta_csr;       // offset 240: B2SparseDirHeader* (14S2) or legacy 14B2 CSR in B2 mode; 0 in C4
    uint64_t w2_b2_delta_csr;        // offset 248: B2SparseDirHeader* (14S2) or legacy 14B2 CSR in B2 mode; 0 in C4

    // --- Exact FP32 mHC + Exact FP32 Gate + Exact FP32 attn_sinks (80 B, offsets 256..335) ---
    uint64_t hc_attn_fn;
    uint64_t hc_attn_scale;
    uint64_t hc_attn_base;
    uint64_t hc_ffn_fn;
    uint64_t hc_ffn_scale;
    uint64_t hc_ffn_base;
    uint64_t gate_weight;
    uint64_t gate_bias;
    uint64_t gate_bias_vl;
    uint64_t attn_sinks;

    // --- BF16 RMSNorms & Engram Q/K Weights (64 B, offsets 336..399) ---
    uint64_t attn_norm_w;
    uint64_t ffn_norm_w;
    uint64_t q_norm_w;
    uint64_t kv_norm_w;
    uint64_t comp_norm_w;
    uint64_t idx_k_norm_w;
    uint64_t engram_q_w;
    uint64_t engram_k_w;

    // --- Per-Layer Scalars, Modes & Flags (offsets 400..511) ---
    uint32_t layer_idx;              // offset 400
    uint32_t compress_ratio;         // offset 404
    uint32_t hc_sinkhorn_iters;      // offset 408
    uint32_t dense_bf16_mask;        // offset 412
    uint32_t mhc_flags;              // offset 416
    uint32_t gate_score_func;        // offset 420
    float    norm_eps;               // offset 424
    float    hc_eps;                 // offset 428
    float    gate_temp;              // offset 432
    float    route_scale;            // offset 436
    uint8_t  c4_exp_base;            // offset 440 (w13 base: C4 target=113/MTP={109,110,109}; B2=119)
    uint8_t  moe_scale_mode;         // offset 441 (0=C4, 1=B2_sparse_dir)
    uint8_t  kv_src_idx;             // offset 442
    uint8_t  ratio2_src_idx;         // offset 443
    uint8_t  idx_src_idx;            // offset 444
    uint8_t  engram_tbl_idx;         // offset 445
    uint8_t  has_engram;             // offset 446
    uint8_t  has_vl_bias;            // offset 447
    uint32_t moe_b2_fallback_mask;   // offset 448
    uint8_t  c4_exp_base_w2;         // offset 452 (0 => use c4_exp_base; MTP={109,110,112})
    uint8_t  moe_scale_mode_w2;      // offset 453 (UP-6: 0=inherit moe_scale_mode, 1+mode -> 254 modes, 0 nibble collision!)
    uint8_t  _pad_lwp[2];            // offset 454..455
    uint64_t _reserved[7];           // offset 456..511: [0]=MoeSparsePtrs*, [4]@488=UP6-P1 dv_dense_slab_ptr; [5..6] free
};
V41_STATIC_ASSERT(sizeof(LayerWeightPtrs) == 512, "LayerWeightPtrs must be 512 B (4x128 B)");
V41_STATIC_ASSERT(alignof(LayerWeightPtrs) == 128, "LayerWeightPtrs align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<LayerWeightPtrs>, "LayerWeightPtrs standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, w13_moe_tiles) == 224, "w13_moe_tiles offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, w13_b2_delta_csr) == 240, "w13_b2_delta_csr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, w2_b2_delta_csr) == 248, "w2_b2_delta_csr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, hc_attn_fn) == 256, "hc_attn_fn offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, c4_exp_base) == 440, "c4_exp_base offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, moe_b2_fallback_mask) == 448, "moe_b2_fallback_mask offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, c4_exp_base_w2) == 452, "c4_exp_base_w2 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, moe_scale_mode_w2) == 453, "moe_scale_mode_w2 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, _reserved) == 456, "_reserved offset");
V41_STATIC_ASSERT(V41_OFFSETOF(LayerWeightPtrs, _reserved) + 4u * sizeof(uint64_t) == 488u, "dv_dense_slab_ptr offset 488");

// PR-ABI-UP6 dual-compiler LayerWeightPtrs MoE scale-mode resolvers (0 B growth, full NP-10 nibble compat!).
inline uint8_t v41_resolve_layer_moe_scale_mode_w13(
#ifdef __METAL_VERSION__
    const thread LayerWeightPtrs& layer
#else
    const LayerWeightPtrs& layer
#endif
) {
    if (layer.moe_scale_mode_w2 != 0u) return layer.moe_scale_mode;
    return v41_unpack_moe_scale_mode_w13(layer.moe_scale_mode);
}

inline uint8_t v41_resolve_layer_moe_scale_mode_w2(
#ifdef __METAL_VERSION__
    const thread LayerWeightPtrs& layer
#else
    const LayerWeightPtrs& layer
#endif
) {
    if (layer.moe_scale_mode_w2 != 0u) return uint8_t(layer.moe_scale_mode_w2 - 1u);
    return v41_unpack_moe_scale_mode_w2(layer.moe_scale_mode);
}

inline uint64_t v41_layer_w13_base_tbl(
#ifdef __METAL_VERSION__
    const thread LayerWeightPtrs& layer
#else
    const LayerWeightPtrs& layer
#endif
) {
    return layer._reserved[1];
}

inline uint64_t v41_layer_w2_base_tbl(
#ifdef __METAL_VERSION__
    const thread LayerWeightPtrs& layer
#else
    const LayerWeightPtrs& layer
#endif
) {
    return layer._reserved[2];
}

// ============================================================================
// 5. 0 B INLINE YaRN RoPE PARAMETER STRUCT (384 B CONSTANT, UNBOUNDED CTX)
// ============================================================================
struct V41_ALIGNAS(128) V41InlineRopeParams {
    float    inv_freq_10k[kRopePairs];  // offset   0 (128 B, L0..L1 theta=10000)
    float    inv_freq_comp[kRopePairs]; // offset 128 (128 B, L2..L39 theta=160000 YaRN)
    float    rope_theta;                // offset 256: 10000.0f
    float    compress_rope_theta;       // offset 260: 160000.0f
    float    rope_factor;               // offset 264: 16.0f
    float    beta_fast;                 // offset 268: 32.0f
    float    beta_slow;                 // offset 272: 1.0f
    uint32_t original_seq_len;          // offset 276: 65536u
    uint32_t rope_mode;                 // offset 280: kRopeModeInlineYarn (1u)
    uint32_t _pad[25];                  // offset 284..383 (ZERO implicit tail pad)
};
V41_STATIC_ASSERT(sizeof(V41InlineRopeParams) == 384, "V41InlineRopeParams must be 384 B (3x128 B)");
V41_STATIC_ASSERT(alignof(V41InlineRopeParams) == 128, "V41InlineRopeParams align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41InlineRopeParams>, "V41InlineRopeParams standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41InlineRopeParams, compress_rope_theta) == 260, "compress_rope_theta offset");

// ============================================================================
// 6. GLOBAL MODEL WEIGHT & ENGRAM/HEAD/EMBED POINTER TABLE (640 B)
// ============================================================================
struct V41_ALIGNAS(128) ModelGlobalWeightPtrs {
    uint64_t final_norm_w;              // offset   0
    uint64_t rope_cos_ptr;              // offset   8: V41InlineRopeParams* when rope_mode==1 (0 B dynamic RoPE!)
    uint64_t rope_sin_ptr;              // offset  16: 0 in inline YaRN mode
    uint64_t embed_sz12_exp;            // offset  24
    uint64_t embed_sz12_mant;
    uint64_t embed_sz12_esc_idx;
    uint64_t embed_sz12_esc_val;
    uint64_t embed_sz12_row_esc_off;
    uint64_t head_sz12_exp;             // offset  64
    uint64_t head_sz12_mant;
    uint64_t head_sz12_esc_idx;
    uint64_t head_sz12_esc_val;
    uint64_t head_sz12_row_esc_off;
    uint64_t head_sz12_tile_esc_off;
    uint64_t head_sz12_tile_esc_val;
    uint64_t engram_ecf4_slabs[7];      // offset 120
    uint64_t engram_sm4_slabs[7];
    uint64_t engram_sb64_offsets[2];
    uint64_t engram_u15_deltas[2];
    uint64_t engram_scales_1bit[2];
    uint64_t engram_scales_esc[2];
    uint64_t engram_scales_esc_off[2];
    uint64_t engram_token_map_u32;
    uint64_t engram_hash_mults_ptr[2];
    uint64_t engram_hash_primes_ptr[2];
    uint64_t engram_hash_offsets_ptr[2];
    uint64_t engram_huff_lut_ptr[2];
    uint32_t engram_slab_row_start[8];
    uint32_t engram_table_rows[2];
    uint32_t engram_pad_id;
    uint32_t rope_max_pos;              // 0xFFFFFFFFu in inline YaRN mode (unbounded)
    uint8_t  head_sz12_exp_base;        // 112
    uint8_t  embed_sz12_exp_base;       // 112
    uint8_t  engram_mode;               // enum V41EngramMode
    uint8_t  engram_scale_base_lo;      // 119
    uint8_t  engram_scale_base_hi;      // 120
    uint8_t  rope_mode;                 // enum V41RopeMode (1 = Inline YaRN)
    uint8_t  _pad_glob[2];
    uint64_t dspark_weights_ptr;        // offset 440 (reused _res_glob[0] -> DsparkWeightPtrs*)
    // UP6-P10: Escape-free INT8 T>0 lm_head (0 B struct growth; carved from _res_glob)
    uint64_t head_int8_q;               // offset 448: [V, K] int8_t weights (661,913,600 B)
    uint64_t head_int8_scales;          // offset 456: half* [V, K/32], half* [V, K/64], or float* [V]
    uint64_t head_int8_meta;            // offset 464: packed V41LmHeadInt8Mode | (group_size << 8)
    uint64_t _res_glob[21];             // offset 472..639 (168 B free; explicit pad -> 640 B)
};
V41_STATIC_ASSERT(sizeof(ModelGlobalWeightPtrs) == 640, "ModelGlobalWeightPtrs must be 640 B (5x128 B)");
V41_STATIC_ASSERT(alignof(ModelGlobalWeightPtrs) == 128, "ModelGlobalWeightPtrs align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<ModelGlobalWeightPtrs>, "ModelGlobalWeightPtrs standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(ModelGlobalWeightPtrs, head_sz12_exp) == 64, "head_sz12_exp offset");
V41_STATIC_ASSERT(V41_OFFSETOF(ModelGlobalWeightPtrs, engram_ecf4_slabs) == 120, "engram_ecf4_slabs offset");
V41_STATIC_ASSERT(V41_OFFSETOF(ModelGlobalWeightPtrs, dspark_weights_ptr) == 440, "dspark_weights_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(ModelGlobalWeightPtrs, head_int8_q) == 448, "head_int8_q offset");
V41_STATIC_ASSERT(V41_OFFSETOF(ModelGlobalWeightPtrs, head_int8_scales) == 456, "head_int8_scales offset");
V41_STATIC_ASSERT(V41_OFFSETOF(ModelGlobalWeightPtrs, head_int8_meta) == 464, "head_int8_meta offset");

// ============================================================================
// 7. BATCHED STATE POOL (384 B, DESIGN B LAZY POT SLABS kv_slab_shift=17, idx_slab_shift=17 + hi[4])
// ============================================================================
struct V41_ALIGNAS(128) BatchedV41StatePool {
    uint64_t slot_pos_ptr;              // offset   0
    uint64_t slot_flags_ptr;            // offset   8
    uint64_t engram_hist_ptr;           // offset  16
    uint64_t win_ring_ptr;              // offset  24
    uint64_t page_table_ptr;            // offset  32
    uint64_t partial_kv_fp32_ptr;       // offset  40
    uint64_t partial_gate_fp32_ptr;     // offset  48
    uint64_t kv_page_pool_ptr;          // offset  56
    uint64_t idx_page_pool_ptr;         // offset  64
    uint64_t page_refcount_ptr;         // offset  72 (upfront 655,360 * 4 B = 2.50 MiB!)
    uint64_t kv_page_slab_ptrs[16];     // offset  80 (128 B; shift=17 -> 5 slabs = 655,360 pg <= 16)
    uint64_t idx_page_slab_ptrs[4];     // offset 208 (32 B; shift=17 -> slabs 0..3; slabs 4..7 in hi[4]!)
    uint64_t splitk_part_o_ptr;         // offset 240
    uint64_t splitk_part_m_ptr;         // offset 248
    uint64_t splitk_part_l_ptr;         // offset 256
    // Fixed stride invariant: always equal to kMaxBatch (256u) matching page_table[4][256][16384].
    uint32_t max_batch;                 // offset 264 (256)
    uint32_t max_pages_per_seq;         // offset 268 (16384)
    uint32_t page_rows;                 // offset 272 (128)
    uint32_t win_size;                  // offset 276 (128)
    uint32_t win_row_bytes;             // offset 280 (528)
    uint32_t comp_row_bytes;            // offset 284 (288)
    uint32_t idx_row_bytes;             // offset 288 (68)
    uint32_t kv_slab_shift;             // offset 292 (ALWAYS 17u, NEVER 0u even with 1 slab!)
    uint32_t kv_slab_mask;              // offset 296 (0x1FFFFu)
    uint32_t idx_slab_shift;            // offset 300 (17u default -> 1.0625 GiB/slab, 5 <= 8 via hi[4])
    uint32_t idx_slab_mask;             // offset 304 (0x1FFFFu)
    uint32_t n_kv_pages_cap;            // offset 308 (grows lazily 131072..655360)
    uint32_t n_idx_pages_cap;           // offset 312
    uint32_t n_max_ref_pages;           // offset 316 (655360u static)
    uint32_t splitk_max_sk;             // offset 320
    uint32_t active_kv_slabs;           // offset 324 (reused _pad_sp: 1..5 active lazy slabs)
    uint64_t idx_page_slab_ptrs_hi[4];  // offset 328..359 (reused _res_sp[0..31]: slabs 4..7 if shift=17!)
    uint64_t freed_pages_ring_ptr;      // offset 360..367 (reused _res_sp[32..39]: V41GpuFreedPagesRingHeader*)
    uint64_t prev_top512_ptr;           // offset 368..375 (UP3-P5: int32_t[4][256][512] = 2.000 MiB in Set 23!)
    uint8_t  _res_sp[8];                // offset 376..383
};
V41_STATIC_ASSERT(sizeof(BatchedV41StatePool) == 384, "BatchedV41StatePool must be 384 B");
V41_STATIC_ASSERT(alignof(BatchedV41StatePool) == 128, "BatchedV41StatePool align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<BatchedV41StatePool>, "BatchedV41StatePool standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, engram_hist_ptr) == 16, "engram_hist_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, page_refcount_ptr) == 72, "page_refcount_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, kv_page_slab_ptrs) == 80, "kv_page_slab_ptrs offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, idx_page_slab_ptrs) == 208, "idx_page_slab_ptrs offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, kv_slab_shift) == 292, "kv_slab_shift offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, idx_slab_shift) == 300, "idx_slab_shift offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, idx_slab_mask) == 304, "idx_slab_mask offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, idx_page_slab_ptrs_hi) == 328, "idx_page_slab_ptrs_hi offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, freed_pages_ring_ptr) == 360, "freed_pages_ring_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(BatchedV41StatePool, prev_top512_ptr) == 368, "prev_top512_ptr offset");

// ============================================================================
// 8. V41VerifyAttnArgs (512 B, uint64_t MASKS + tmask_sh[64] + INLINE ROPE)
// ============================================================================
struct V41_ALIGNAS(128) V41VerifyAttnArgs {
    uint64_t q_ptr;                     // offset   0: bfloat[M_verify, 64, 512] (ROPE_Q=0!)
    uint64_t win_ring_ptr;              // offset   8: uint8_t[40, 256, 128, 528] read-only prior window
    uint64_t win_new_stage_ptr;         // offset  16: uint8_t VerifyStageBuffer candidate window rows
    uint64_t kv_slabs[16];              // offset  24..151: committed pooled KV slabs (kv_slab_shift=17)
    uint64_t comp_new_stage_ptr;        // offset 152: VerifyStageBuffer odd-depth comp_pair rows (288 B)
    uint64_t page_table_ptr;            // offset 160: int32_t[4, kMaxBatch(256), 16384] layer-major (stride = kMaxBatch)
    uint64_t union_idx_ptr;             // offset 168: int32_t[B, max_union] ascending deduplicated row ids
    uint64_t union_qmask_u64_ptr;       // offset 176: uint64_t[B, max_union] (ALWAYS 64-bit, R<=64!)
    uint64_t union_cnt_ptr;             // offset 184: uint32_t[B] valid union length (<= R * 512)
    uint64_t tree_mask_u64_ptr;         // offset 192: uint64_t[M_verify] -> loaded into threadgroup tmask_sh[64]
    uint64_t tree_depth_u16_ptr;        // offset 200: uint16_t[M_verify] -> (win_prior - k_idx) + depth_r < 128u!
    uint64_t slot_pos_ptr;              // offset 208: int32_t[256] pre-verify last written pos
    uint64_t active_slots_ptr;          // offset 216: uint16_t[B]
    uint64_t attn_sink_ptr;             // offset 224: float[64]
    uint64_t inline_rope_ptr;           // offset 232: V41InlineRopeParams* (0 B dynamic RoPE!)
    uint64_t seq_offsets_ptr;           // offset 240: uint32_t[B+1] ragged verify row offsets
    uint64_t seq_lens_ptr;              // offset 248: uint32_t[B] ragged per-seq R_b
    uint64_t part_o_ptr;                // offset 256: float Split-K partial O
    uint64_t part_m_ptr;                // offset 264: float Split-K partial max
    uint64_t part_l_ptr;                // offset 272: float Split-K partial denom
    uint64_t out_bf_ptr;                // offset 280: bfloat[M_verify, 64, 512]
    uint64_t out_fp8_ptr;               // offset 288: optional fused conj-RoPE + group-32 E4M3FN output
    uint64_t out_scale_ptr;             // offset 296: optional fused UE8M0 scales
    uint32_t B;                         // offset 304
    uint32_t R_max;                     // offset 308: max R_b across batch (2..64)
    uint32_t R_tile;                    // offset 312: 2, 4, 8, 16, or 32 (H_tg = 32 / R_tile)
    uint32_t H_tg;                      // offset 316: 16, 8, 4, 2, or 1
    uint32_t r_chunk_base;              // offset 320: 0 or 32 (second pass if R_max > 32)
    uint32_t max_union;                 // offset 324: stride of union_idx / union_qmask_u64
    uint32_t layer_idx;                 // offset 328
    uint32_t kv_src_idx;                // offset 332: 0..3 or 0xFF (L0..L1)
    uint32_t ratio;                     // offset 336: 0, 1, or 2
    uint32_t SK;                        // offset 340: Split-K factor (>=1, balanced tile bounds)
    uint32_t do_epilogue;               // offset 344: 1 = fused conj-RoPE + E4M3FN quant
    uint32_t is_tree;                   // offset 348: 0 = linear causal, 1 = tree_mask_u64 + tree_depth_u16
    uint32_t kv_slab_shift;             // offset 352: 17u
    uint32_t kv_slab_mask;              // offset 356: 0x1FFFFu
    uint32_t n_kv_pages_cap;            // offset 360
    uint32_t rope_mode;                 // offset 364: kRopeModeInlineYarn (1u)
    uint32_t win_size;                  // offset 368: 128u ((win_prior - k_idx) + depth_r < win_size)
    uint32_t tmask_sh_cap;              // offset 372: kVerifyMaxTreeNodes (64u -> threadgroup uint64_t tmask_sh[64])
    uint32_t flags;                     // offset 376: bit0=odd_only, bit1=partial_root, bit2=balanced_sk, bit3=ragged
    uint32_t _pad_va[33];               // offset 380..511 (132 B, ZERO implicit tail pad)
};
V41_STATIC_ASSERT(sizeof(V41VerifyAttnArgs) == 512, "V41VerifyAttnArgs must be exactly 512 B (4x128 B)");
V41_STATIC_ASSERT(alignof(V41VerifyAttnArgs) == 128, "V41VerifyAttnArgs align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41VerifyAttnArgs>, "V41VerifyAttnArgs standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyAttnArgs, union_qmask_u64_ptr) == 176, "union_qmask_u64_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyAttnArgs, tree_mask_u64_ptr) == 192, "tree_mask_u64_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyAttnArgs, inline_rope_ptr) == 232, "inline_rope_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyAttnArgs, tmask_sh_cap) == 372, "tmask_sh_cap offset");

// ============================================================================
// 9. MultiSeqMeta (36,736 B) & UnifiedStepMeta (EMBEDDED AT OFFSET 0, M_cap=512)
// ============================================================================
// Canonical 40 B [M_dec | M_pf] Hybrid P+D overlay embedded inside UnifiedStepMeta::_pad_um[104]
// leaving 64 B spare (16-byte aligned @ offset 44,992; 0 B GPU struct growth!).
struct V41_ALIGNAS(4) UnifiedHybridExt {
    uint32_t m_prefill_rows;      // offset  0 (UnifiedStepMeta @ 44952)
    uint32_t m_decode_rows;       // offset  4 (UnifiedStepMeta @ 44956)
    uint32_t num_decode_r1_seqs;  // offset  8 (UnifiedStepMeta @ 44960)
    uint32_t ced_dropout_layer;   // offset 12 (UnifiedStepMeta @ 44964; 20u or 0xFFFFFFFFu)
    uint32_t prefill_seq_offset;  // offset 16 (UnifiedStepMeta @ 44968; B_dec under [M_dec | M_pf])
    uint32_t prefill_row_offset;  // offset 20 (UnifiedStepMeta @ 44972; M_dec under [M_dec | M_pf])
    uint32_t hybrid_flags;        // offset 24 (UnifiedStepMeta @ 44976; kHybridFlag*)
    uint32_t l20_kv_active_rows;  // offset 28 (UnifiedStepMeta @ 44980)
    uint32_t decode_seq_offset;   // offset 32 (UnifiedStepMeta @ 44984; 0u under [M_dec | M_pf])
    uint32_t decode_row_offset;   // offset 36 (UnifiedStepMeta @ 44988; 0u under [M_dec | M_pf])
};
V41_STATIC_ASSERT(sizeof(UnifiedHybridExt) == 40, "UnifiedHybridExt must be 40 B");
V41_STATIC_ASSERT(alignof(UnifiedHybridExt) == 4, "UnifiedHybridExt align 4");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<UnifiedHybridExt>, "UnifiedHybridExt standard-layout");

struct V41_ALIGNAS(128) MultiSeqMeta {
    uint32_t num_seqs;                     // offset     0 (<= 256)
    uint32_t total_tokens;                 // offset     4 (<= 8192)
    uint32_t chunk_cap;                    // offset     8 (4096 default, 8192 adaptive)
    uint32_t flags;                        // offset    12 (bit0=skip_logits, bit1=has_image, bit2=has_verify_bits, bit3=has_prefill_bits)
    uint16_t seq_id[kMaxPrefillChunk];     // offset    16 (16,384 B)
    uint16_t tok_in_seq[kMaxPrefillChunk]; // offset 16400 (16,384 B)
    uint16_t slot_id[kMaxBatch];           // offset 32784 (   512 B)
    uint32_t seq_offset[kMaxBatch];        // offset 33296 ( 1,024 B)
    uint32_t seq_len[kMaxBatch];           // offset 34320 ( 1,024 B)
    int32_t  seq_start_pos[kMaxBatch];     // offset 35344 ( 1,024 B)
    uint8_t  emit_logit_mask[kMaxBatch];   // offset 36368 (   256 B)
    uint32_t is_verify_seq_bits[8];        // offset 36624 (    32 B: 256-bit mask fitting inside former _pad_ms[112]!)
    uint32_t is_prefill_seq_bits[8];       // offset 36656 (    32 B: 256-bit prefill mask, 0 B growth!)
    uint8_t  _pad_ms[48];                  // offset 36688..36735 (48 B spare, 16B-aligned!)
};
V41_STATIC_ASSERT(sizeof(MultiSeqMeta) == 36736, "MultiSeqMeta must remain 36,736 B (287x128 B)");
V41_STATIC_ASSERT(alignof(MultiSeqMeta) == 128, "MultiSeqMeta align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<MultiSeqMeta>, "MultiSeqMeta standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(MultiSeqMeta, emit_logit_mask) == 36368, "emit_logit_mask offset");
V41_STATIC_ASSERT(V41_OFFSETOF(MultiSeqMeta, is_verify_seq_bits) == 36624, "is_verify_seq_bits offset");
V41_STATIC_ASSERT(V41_OFFSETOF(MultiSeqMeta, is_prefill_seq_bits) == 36656, "is_prefill_seq_bits offset");
V41_STATIC_ASSERT(V41_OFFSETOF(MultiSeqMeta, _pad_ms) == 36688, "_pad_ms offset (16B-aligned spare)");
V41_STATIC_ASSERT((V41_OFFSETOF(MultiSeqMeta, _pad_ms) % 16u) == 0u, "MultiSeqMeta spare pad must stay 16B aligned");

struct V41_ALIGNAS(128) UnifiedStepMeta {
    MultiSeqMeta base;                               // offset     0 (36,736 B; 100% drop-in MultiSeqMeta* compatible!)
    uint32_t m_verify_cap;                           // offset 36736 (kVerifyMetaCapM = 512u)
    uint32_t num_verify_seqs;                        // offset 36740
    uint32_t num_prefill_seqs;                       // offset 36744 (0 in clean-boundary verify CB!)
    uint32_t unified_flags;                          // offset 36748 (bit0=is_verify_step, bit1=has_tree, bit2=update_dspark_ring, bit3=is_hybrid_pd)
    uint32_t row_start[kMaxBatch + 1u];              // offset 36752 (1,028 B: prefix sum of ragged R_b)
    uint32_t _pad_u0;                                // offset 37780 (4 B alignment pad)
    uint8_t  is_verify_seq[kMaxBatch];               // offset 37784 (256 B)
    uint8_t  capture_tap_seq[kMaxBatch];             // offset 38040 (256 B: 1 iff tap hidden state for DSpark)
    uint16_t tap_dst_row[kMaxBatch];                 // offset 38296 (512 B)
    uint64_t tree_anc_mask[kVerifyMetaCapM];         // offset 38808 (4,096 B: per-row uint64_t masks for ALL 512 rows!)
    uint16_t tree_depth[kVerifyMetaCapM];            // offset 42904 (1,024 B)
    uint16_t tree_parent[kVerifyMetaCapM];           // offset 43928 (1,024 B; 0xFFFF = root)
    UnifiedHybridExt hybrid;                         // offset 44952 (40 B: canonical [M_dec | M_pf] overlay)
    uint8_t  _pad_um[64];                            // offset 44992..45055 (64 B spare, 16B-aligned!)
};
V41_STATIC_ASSERT(sizeof(UnifiedStepMeta) == 45056, "UnifiedStepMeta must be 45,056 B (352x128 B)");
V41_STATIC_ASSERT(alignof(UnifiedStepMeta) == 128, "UnifiedStepMeta align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<UnifiedStepMeta>, "UnifiedStepMeta standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, base) == 0, "MultiSeqMeta MUST be embedded at offset 0");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, m_verify_cap) == 36736, "m_verify_cap offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, tree_anc_mask) == 38808, "tree_anc_mask offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, tree_depth) == 42904, "tree_depth offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, tree_parent) == 43928, "tree_parent offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, hybrid) == 44952, "hybrid overlay offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, hybrid) + V41_OFFSETOF(UnifiedHybridExt, prefill_seq_offset) == 44968, "prefill_seq_offset offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, hybrid) + V41_OFFSETOF(UnifiedHybridExt, prefill_row_offset) == 44972, "prefill_row_offset offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, hybrid) + V41_OFFSETOF(UnifiedHybridExt, hybrid_flags) == 44976, "hybrid_flags offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, hybrid) + V41_OFFSETOF(UnifiedHybridExt, decode_seq_offset) == 44984, "decode_seq_offset offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, hybrid) + V41_OFFSETOF(UnifiedHybridExt, decode_row_offset) == 44988, "decode_row_offset offset");
V41_STATIC_ASSERT(V41_OFFSETOF(UnifiedStepMeta, _pad_um) == 44992, "_pad_um offset (16B-aligned spare)");
V41_STATIC_ASSERT((V41_OFFSETOF(UnifiedStepMeta, _pad_um) % 16u) == 0u, "UnifiedStepMeta spare pad must stay 16B aligned");

// ============================================================================
// 10. TRANSACTIONAL VerifyStageBuffer (Set 24 persistent_step) & gpu_freed_pages_ring
// ============================================================================
V41_CONSTEXPR uint32_t kVerifySlotHeaderEngramMapped = (1u << 2); // UP2-P0-HOTFIX: token_ids[] already mapped via engram_token_map (-1 on image_mask)

struct V41_ALIGNAS(128) V41VerifyStageSlotHeader {
    uint64_t anc_mask[kVerifyMaxTreeNodes];          // offset    0 (512 B: uint64_t tmask_sh[64] source!)
    uint16_t parent_idx[kVerifyMaxTreeNodes];        // offset  512 (128 B: 0xFFFF = root/prior)
    uint16_t depth_r[kVerifyMaxTreeNodes];           // offset  640 (128 B: (win_prior-k_idx)+depth_r < 128!)
    int32_t  token_ids[kVerifyMaxTreeNodes];         // offset  768 (256 B: tree-ancestor Engram lookup on {L1,L14}; mapped when kVerifySlotHeaderEngramMapped set)
    int32_t  base_pos;                               // offset 1024
    uint16_t slot_id;                                // offset 1028
    uint16_t R;                                      // offset 1030 (1..64)
    uint32_t is_tree;                                // offset 1032
    uint32_t flags;                                  // offset 1036 (bit0=active, bit1=commit_pending, bit2=engram_mapped)
    uint64_t image_mask_u64;                         // offset 1040..1047 (UP3-P2: 1 bit per node 0..63 for mapped engram_hist!)
    uint32_t _pad[26];                               // offset 1048..1151
};
V41_STATIC_ASSERT(sizeof(V41VerifyStageSlotHeader) == 1152, "V41VerifyStageSlotHeader must be 1,152 B (9x128 B)");
V41_STATIC_ASSERT(alignof(V41VerifyStageSlotHeader) == 128, "V41VerifyStageSlotHeader align 128");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyStageSlotHeader, image_mask_u64) == 1040, "image_mask_u64 offset 1040");

struct V41_ALIGNAS(128) V41VerifyStageBufferDesc {
    uint64_t slot_hdrs_ptr;                          // offset   0: V41VerifyStageSlotHeader[max_slots]
    uint64_t win_ring_stage_ptr;                     // offset   8: [M_cap, 40, 528 B] read-only candidate win rows
    uint64_t comp_kv_stage_ptr;                      // offset  16: [4, M_cap, 288 B] candidate pooled KV rows
    uint64_t idx_stage_ptr;                          // offset  24: [4, M_cap, 68 B] candidate indexer rows
    uint64_t partial_kv_stage_ptr;                   // offset  32: [max_rows_m, 3, 512] fp32 (kVerifyCommitPartialByNode) or legacy [max_slots, 3, 2, 512]
    uint64_t partial_gate_stage_ptr;                 // offset  40: [max_rows_m, 3, 512] fp32 (kVerifyCommitPartialByNode) or legacy [max_slots, 3, 2, 512]
    uint64_t engram_hist_stage_ptr;                  // offset  48: [max_slots, 3] int64_t staged history
    uint64_t accepted_nodes_ptr;                     // offset  56: uint16_t[max_slots, kVerifyMaxTreeNodes]
    uint64_t accepted_counts_ptr;                    // offset  64: uint32_t[max_slots] (0 => c_b==0 no-op guard!)
    uint64_t freed_pages_ring_ptr;                   // offset  72: V41GpuFreedPagesRingHeader*
    uint32_t max_slots;                              // offset  80 (32 default, up to 256)
    uint32_t max_rows_m;                             // offset  84 (kVerifyStageCapM = 512u)
    uint32_t max_tree_nodes;                         // offset  88 (kVerifyMaxTreeNodes = 64u)
    uint32_t total_stage_bytes;                      // offset  92 (17.05 MiB / 17,875,968 B @ B=32 M=512, persistent_step!)
    uint32_t flags;                                  // offset  96 (bit0=in_persistent_step, bit1=cow_flush_required)
    uint32_t _pad[7];                                // offset 100..127
};
V41_STATIC_ASSERT(sizeof(V41VerifyStageBufferDesc) == 128, "V41VerifyStageBufferDesc must be 128 B");
V41_STATIC_ASSERT(alignof(V41VerifyStageBufferDesc) == 128, "V41VerifyStageBufferDesc align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41VerifyStageBufferDesc>, "V41VerifyStageBufferDesc standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyStageBufferDesc, max_slots) == 80, "max_slots offset 80");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyStageBufferDesc, max_rows_m) == 84, "max_rows_m offset 84");
V41_STATIC_ASSERT(V41_OFFSETOF(V41VerifyStageBufferDesc, max_tree_nodes) == 88, "max_tree_nodes offset 88");

struct V41_ALIGNAS(8) V41FreedPageEntry {
    int32_t  phys_page;                              // offset 0
    uint16_t kv_src_idx;                             // offset 4 (0..3)
    uint16_t slot_id;                                // offset 6 (0..255)
};
V41_STATIC_ASSERT(sizeof(V41FreedPageEntry) == 8, "V41FreedPageEntry must be 8 B");

struct V41_ALIGNAS(128) V41GpuFreedPagesRingHeader {
    uint32_t gpu_write_head;                         // offset   0 (GPU SPSC / atomic write cursor, isolated 128B cacheline 0)
    uint32_t _pad_head[31];                          // offset   4..127
    uint32_t cpu_read_tail;                          // offset 128 (CPU drain cursor, isolated 128B cacheline 1)
    uint32_t _pad_tail[31];                          // offset 132..255
    uint64_t entries_ptr;                            // offset 256: V41FreedPageEntry[capacity] (64 KiB/slot, cacheline 2)
    uint32_t capacity;                               // offset 264 (kFreedPagesRingCap = 8192u)
    uint32_t mask;                                   // offset 268 (8191u)
    uint32_t overflow_count;                         // offset 272 (non-zero => fatal drain error)
    uint32_t _pad[27];                               // offset 276..383
};
V41_STATIC_ASSERT(sizeof(V41GpuFreedPagesRingHeader) == 384, "V41GpuFreedPagesRingHeader must be 384 B (3x128 B)");
V41_STATIC_ASSERT(alignof(V41GpuFreedPagesRingHeader) == 128, "V41GpuFreedPagesRingHeader align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41GpuFreedPagesRingHeader>, "V41GpuFreedPagesRingHeader standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41GpuFreedPagesRingHeader, cpu_read_tail) == 128, "cpu_read_tail cacheline isolation");
V41_STATIC_ASSERT(V41_OFFSETOF(V41GpuFreedPagesRingHeader, entries_ptr) == 256, "entries_ptr offset");
V41_STATIC_ASSERT(uint64_t(kFreedPagesRingSlots) * (sizeof(V41GpuFreedPagesRingHeader) + uint64_t(kFreedPagesRingCap) * sizeof(V41FreedPageEntry)) == 197760ULL, "3-slot SPSC freed ring must be 197,760 B (~193.1 KiB)");

// ============================================================================
// 11. NATIVE q4 DSpark MTP WEIGHTS (512 B, Set 12 CO-RESIDENT) & 8,704 B READOUT
// ============================================================================
struct V41_ALIGNAS(128) DsparkWeightPtrs {
    uint64_t mtp_layers_ptr;                         // offset   0: LayerWeightPtrs[3] (C4 split-base, NE=128, TOPK=3)
    uint64_t main_proj_w;                            // offset   8: [5120, 15360] MXFP8 (3-tap projection, 78.720 MB)
    uint64_t main_proj_s2d;                          // offset  16: [160, 480] UE8M0
    uint64_t q4_draft_head_w;                        // offset  24: Q4 affine g32 / MXFP4 full-vocab draft head (B<=3)
    uint64_t q4_draft_head_s;                        // offset  32
    uint64_t q4_draft_head_b;                        // offset  40: optional affine bias ptr (0 for MXFP4)
    uint64_t q8_markov_head_w;                       // offset  48: 33.54 MiB SLC-hot BM=32 NAX Q8 g64 MarkovHead (ALL T!)
    uint64_t q8_markov_head_s;                       // offset  56
    uint64_t q8_markov_head_b;                       // offset  64: Q8 affine bias ptr
    uint64_t conf_head_proj_w;                       // offset  72: BF16 [1, 5376] ConfidenceHead (raw sigmoid!)
    uint64_t dspark_ctx_ring_ptr;                    // offset  80: fixed 96.00 MiB DSparkContextCache(128) GPU ring (max_slots=256)
    uint64_t dspark_ctx_pos_ptr;                     // offset  88: int32_t[256] ring cursor per slot
    uint64_t philox_seed_ptr;                        // offset  96: uint64_t[256] deterministic Philox4x32-10 state
    uint64_t verify_stage_desc_ptr;                  // offset 104: V41VerifyStageBufferDesc*
    uint64_t cycle_readout_ring_ptr;                 // offset 112: V41CycleReadout[3] (3-slot async SSE readout, 26,112 B)
    uint32_t num_mtp_layers;                         // offset 120 (3u)
    uint32_t num_mtp_experts;                        // offset 124 (legacy scalar; per-layer at offset 168!)
    uint32_t mtp_topk;                               // offset 128 (3u)
    uint32_t ctx_ring_len;                           // offset 132 (128u)
    uint32_t max_tokens_tn;                          // offset 136 (512u)
    uint32_t residency_set_id;                       // offset 140 (12u default Set 12; 31u opt-in Slot 31)
    uint32_t draft_head_mode;                        // offset 144 (enum V41DraftHeadMode)
    uint32_t flags;                                  // offset 148 (bit0=drafter_in_set12, bit1=update_ring_on_k0, bit2=q4_affine)
    uint8_t  mtp_c4_base_w13[4];                     // offset 152 ({109, 110, 109, 0})
    uint8_t  mtp_c4_base_w2[4];                      // offset 156 ({109, 110, 112, 0})
    uint64_t conf_logits_ring_ptr;                   // offset 160: NP-8 x NP-1 [3]-slot dspark_conf_logits ring (3 KiB, outside V41CycleReadout!)
    uint16_t dspark_num_experts_per_layer[4];        // offset 168..175: UP-6 per-layer MTP expert counts ({116,100,71,0} when pruned; {128,128,128,0} default)
    uint64_t _reserved_ds[42];                       // offset 176..511 (336 B)
};
V41_STATIC_ASSERT(sizeof(DsparkWeightPtrs) == 512, "DsparkWeightPtrs must be 512 B (4x128 B)");
V41_STATIC_ASSERT(alignof(DsparkWeightPtrs) == 128, "DsparkWeightPtrs align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<DsparkWeightPtrs>, "DsparkWeightPtrs standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(DsparkWeightPtrs, cycle_readout_ring_ptr) == 112, "cycle_readout_ring_ptr offset 112");
V41_STATIC_ASSERT(V41_OFFSETOF(DsparkWeightPtrs, conf_logits_ring_ptr) == 160, "conf_logits_ring_ptr offset 160");
V41_STATIC_ASSERT(V41_OFFSETOF(DsparkWeightPtrs, dspark_num_experts_per_layer) == 168, "dspark_num_experts_per_layer offset 168");

struct V41_ALIGNAS(128) V41CycleReadout {
    uint64_t cycle_id;                                                     // offset    0
    uint32_t batch_size;                                                   // offset    8 (<= 32 fast readout; overflow via staging)
    uint32_t status_flags;                                                 // offset   12 (bit0=overflow, bit1=kernel1b, bit2=empty_mask)
    uint8_t  accepted_count[kP9DsparkMaxReadoutB];                         // offset   16..47 (1..64 tokens accepted incl. bonus)
    uint8_t  proposed_count[kP9DsparkMaxReadoutB];                         // offset   48..79 (K_b proposed)
    uint8_t  row_flags[kP9DsparkMaxReadoutB];                              // offset   80..111 (bit0=eos_hit, bit1=sam_bypass, bit2=k0_ring_upd)
    uint8_t  _pad0[16];                                                    // offset  112..127
    int32_t  emitted_tokens[kP9DsparkMaxReadoutB][kP9DsparkMaxEmitPerRow]; // offset  128..8319 (8,192 B = 32 x 64 x 4 B)
    float    conf_logits[kP9DsparkMaxReadoutB];                            // offset 8320..8447 (128 B, legacy step-0; multi-step in sc.dspark_conf_logits[3]!)
    int32_t  slot_pos_after[kP9DsparkMaxReadoutB];                         // offset 8448..8575 (128 B)
    uint16_t active_slots[kP9DsparkMaxReadoutB];                           // offset 8576..8639 (64 B)
    uint16_t dspark_ring_head[kP9DsparkMaxReadoutB];                       // offset 8640..8703 (64 B)
};
V41_STATIC_ASSERT(sizeof(V41CycleReadout) == 8704, "V41CycleReadout must be exactly 8,704 B (68x128 B)");
V41_STATIC_ASSERT(alignof(V41CycleReadout) == 128, "V41CycleReadout align 128");
V41_STATIC_ASSERT(sizeof(V41CycleReadout) % 128u == 0u, "V41CycleReadout cacheline multiple");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41CycleReadout>, "V41CycleReadout standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41CycleReadout, accepted_count) == 16, "V41CycleReadout::accepted_count offset 16");
V41_STATIC_ASSERT(V41_OFFSETOF(V41CycleReadout, emitted_tokens) == 128, "V41CycleReadout::emitted_tokens offset 128");
V41_STATIC_ASSERT(V41_OFFSETOF(V41CycleReadout, conf_logits) == 8320, "V41CycleReadout::conf_logits offset 8320");
V41_STATIC_ASSERT(V41_OFFSETOF(V41CycleReadout, slot_pos_after) == 8448, "V41CycleReadout::slot_pos_after offset 8448");
V41_STATIC_ASSERT(V41_OFFSETOF(V41CycleReadout, active_slots) == 8576, "V41CycleReadout::active_slots offset 8576");
V41_STATIC_ASSERT(V41_OFFSETOF(V41CycleReadout, dspark_ring_head) == 8640, "V41CycleReadout::dspark_ring_head offset 8640");
V41_STATIC_ASSERT(kNumDescriptorSlots * sizeof(V41CycleReadout) == 26112, "3-slot V41CycleReadout ring must be 26,112 B (25.5 KiB)");
V41_STATIC_ASSERT(uint64_t(kP9DsparkMaxReadoutB) * kDraftMaxNeural * kVocabSize * 4ULL == 82739200ULL, "dspark_base_logits @ kDraftMaxNeural=5u == 78.90625 MiB");
V41_STATIC_ASSERT(uint64_t(kP9DsparkMaxReadoutB) * kDraftMaxNeural * kVocabSize * 2ULL == 41369600ULL, "UP6-P11 FP16 dspark_base_logits @ kDraftMaxNeural=5u == 39.453125 MiB (7.891 MiB/step)");
// Canonical UP-4 v3 IEEE FP16 (half) dspark_base_logits geometry (UP4-P5/P8):
//   1x = 32 * 5 * 129,280 * 2 B = 41,369,600 B (39.453125 MiB)
//   [2]-ring = 82,739,200 B (78.90625 MiB = +0 B vs legacy 1x FP32!)
V41_CONSTEXPR uint64_t kDsparkBaseLogitsFp16Bytes     = uint64_t(kP9DsparkMaxReadoutB) * kDraftMaxNeural * kVocabSize * 2ULL;
V41_CONSTEXPR uint64_t kDsparkBaseLogitsFp16RingBytes = 2ULL * kDsparkBaseLogitsFp16Bytes;
V41_CONSTEXPR uint64_t kDsparkBaseLogitsBytes         = kDsparkBaseLogitsFp16Bytes;
V41_STATIC_ASSERT(kDsparkBaseLogitsBytes == 41369600ULL, "dspark_base_logits IEEE FP16 @ kDraftMaxNeural=5u == 39.453125 MiB");
V41_STATIC_ASSERT(kDsparkBaseLogitsFp16RingBytes == 82739200ULL, "dspark_base_logits IEEE FP16 [2]-ring == 78.90625 MiB");

// ============================================================================
// 12. STATIC OP ARGS, 256 KiB STEP DESCRIPTOR & RESIDENCY SLAB PLAN (2,176 B)
// ============================================================================
struct V41_ALIGNAS(64) StaticOpArgs {
    uint64_t weight_ptr;
    uint64_t scale_ptr;
    uint64_t aux0_static_ptr;
    uint64_t aux1_static_ptr;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t layer_idx;
    uint32_t op_kind;
    uint32_t static_flags;
    float    param0;
    float    param1;
    uint32_t _pad_sa;
};
V41_STATIC_ASSERT(sizeof(StaticOpArgs) == 64, "StaticOpArgs must be 64 B");

struct V41_ALIGNAS(128) StaticOpArgsTable {
    StaticOpArgs ops[kNumLayers][kMaxStaticOpsPerLayer];
};
V41_STATIC_ASSERT(sizeof(StaticOpArgsTable) == 61440, "StaticOpArgsTable must be 61,440 B");

struct V41_ALIGNAS(64) OpArgs {
    uint64_t in_ptr;
    uint64_t out_ptr;
    uint64_t aux0_ptr;
    uint64_t aux1_ptr;
    uint32_t m_or_b;
    uint32_t n_dim;
    uint32_t k_dim;
    uint32_t layer_idx;
    uint32_t op_kind;
    uint32_t op_flags;
    float    param0;
    float    param1;
};
V41_STATIC_ASSERT(sizeof(OpArgs) == 64, "OpArgs must be 64 B");

struct V41_ALIGNAS(128) StepHeader {
    uint64_t step_id;
    uint64_t layers_gpu_ptr;
    uint64_t global_gpu_ptr;
    uint64_t state_pool_gpu_ptr;
    uint64_t static_ops_gpu_ptr;
    uint64_t multiseq_meta_gpu_ptr; // -> UnifiedStepMeta* (MultiSeqMeta at offset 0!)
    uint64_t act_arena_gpu_ptr;
    uint64_t input_ids_gpu_ptr;
    uint64_t logits_out_gpu_ptr;
    uint64_t image_mask_gpu_ptr;
    uint64_t rope_pos_gpu_ptr;
    uint64_t diag_canary_gpu_ptr;
    uint64_t diag_magic;            // 0x4D34315634314142ULL ("M41V41AB")
    uint32_t batch_size_b;
    uint32_t total_tokens_m;
    uint32_t step_flags;            // bit0=is_prefill, bit1=has_image, bit2=canary, bit3=is_verify, bit4=update_dspark_ring, bit5=is_hybrid_pd
    uint32_t num_layers;
    uint32_t num_dynamic_ops;
    uint32_t slot_idx;
    uint32_t lm_head_mode;
    uint32_t engram_mode;
    uint32_t last_token_only;
    int32_t  token_ids_step[kMaxBatch];
    uint16_t active_slots[kMaxBatch];
    uint8_t  emit_logit_step[kMaxBatch];
    uint32_t cb_kind;               // offset 1932: enum V41CbKind (0 B growth!)
    uint8_t  _pad_header[2160];     // offset 1936..4095 (16B-aligned spare!)
};
V41_STATIC_ASSERT(sizeof(StepHeader) == 4096, "StepHeader must be 4,096 B");
V41_STATIC_ASSERT(V41_OFFSETOF(StepHeader, step_flags) == 112, "StepHeader::step_flags offset");
V41_STATIC_ASSERT(V41_OFFSETOF(StepHeader, cb_kind) == 1932, "StepHeader::cb_kind offset");
V41_STATIC_ASSERT(V41_OFFSETOF(StepHeader, _pad_header) == 1936, "StepHeader::_pad_header offset");

struct V41_ALIGNAS(128) StepDescriptor {
    StepHeader header;
    OpArgs     ops[kMaxDynamicOpsPerStep];
};
V41_STATIC_ASSERT(sizeof(StepDescriptor) == 262144, "StepDescriptor must be 262,144 B");
V41_STATIC_ASSERT(V41_OFFSETOF(StepDescriptor, ops) == 4096, "ops must start at 4,096 B");

enum V41SlabRole : uint32_t {
    kSlabRoleMoeC4          = 0u, // Sets 0..11  (36L B2 + 4L C4 default, <= 21.42 GiB/set)
    kSlabRoleDenseHeadEmb   = 1u, // Set  12     (Dense + SZ12 + default DSpark co-residency = 15.76-16.11 GiB)
    kSlabRoleEngramEcf4     = 2u, // Sets 13..19 (7 x <=22.80 GiB ECF4; detaches 14..19 on Hybrid SSD)
    kSlabRoleKvPool         = 3u, // Design B: Set 20 (slabs 0..2), Set 21 (slabs 3..4) + Hybrid Sets 25..30
    kSlabRoleIdxPool        = 4u, // Set  22'    (NP-10 Idx+State32 merged; legacy Set 22, shift=18, <= 2.125 GiB/slab, 3 <= 4 slabs)
    kSlabRoleStatePool      = 5u, // Spare Set 23 in NP-10 24/32 map (legacy Design B Set 23 <= 0.725 GiB BatchedV41StatePool + 2.50 MiB refcounts)
    kSlabRoleRuntimeScratch = 6u, // Set  24     (Graph-colored scratch + VerifyStageBuffer + FreedPagesRing)
    kSlabRoleDrafter        = 7u, // Slot 31     (Optional isolated hot-swap drafter set; 0 when co-resident in Set 12)
};

enum V41StorageModeFlags : uint32_t {
    kStorageSharedUntracked    = 0u,
    kStoragePrivateBlit2GiB    = 1u,
    kStorageMapSharedNoCopy    = 2u, // File-backed MAP_SHARED + newBufferWithBytesNoCopy:
    kStorageMapAnonNoCopy      = 3u, // mmap(MAP_PRIVATE|MAP_ANON) + 28T write + newBufferWithBytesNoCopy: (84-94 GB/s!)
};

struct V41_ALIGNAS(64) ResidencySlabEntry {
    uint64_t total_bytes;
    uint64_t buf_bytes[2];
    uint64_t max_blit_chunk_bytes;
    uint32_t slab_id;
    uint32_t role;
    uint32_t num_buffers;
    uint32_t storage_mode;
    uint32_t layer_lo;
    uint32_t layer_hi;
    uint32_t active_on_queue;
    uint32_t _pad_rse;
};
V41_STATIC_ASSERT(sizeof(ResidencySlabEntry) == 64, "ResidencySlabEntry must be 64 B");

struct V41_ALIGNAS(128) ResidencySlabPlan {
    uint32_t num_sets;                      // offset  0: 24 (1..3 KV slabs) .. 25 (4..5 KV slabs), <= 32
    uint32_t mode_flags;                    // offset  4: bits[1:0]=V41EngramMode, bit2=drafter_in_set12, bit3=hybrid_b2_36l
    uint64_t max_set_bytes_limit;           // offset  8: kMaxSetBytes (23 GiB)
    uint64_t max_blit_chunk_limit;          // offset 16: kMaxBlitChunkBytes (2 GiB)
    uint64_t total_wired_excl_kv_bytes;     // offset 24
    uint64_t free_kv_headroom_bytes;        // offset 32
    uint32_t unmap_before_grow_state;       // offset 40: 0=full_ram, 1=detaching_engram_6, 2=hybrid_ssd
    uint32_t _pad_plan0;                    // offset 44
    uint64_t max_working_set_bytes;         // offset 48 (reused _pad_plan[0]: dynamic sysctl/Metal 486.40 GiB live!)
    uint64_t dynamic_hybrid_trigger_bytes;  // offset 56 (reused _pad_plan[1])
    uint64_t dynamic_hybrid_revert_bytes;   // offset 64 (reused _pad_plan[2])
    uint64_t dynamic_m8192_throttle_bytes;  // offset 72 (reused _pad_plan[3])
    uint64_t _pad_plan[6];                  // offset 80..127
    ResidencySlabEntry entries[kMaxResidencySets]; // offset 128..2175 (32 * 64 = 2,048 B)
};
V41_STATIC_ASSERT(sizeof(ResidencySlabPlan) == 2176, "ResidencySlabPlan must be 2,176 B (17x128 B)");
V41_STATIC_ASSERT(alignof(ResidencySlabPlan) == 128, "ResidencySlabPlan align 128");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<ResidencySlabPlan>, "ResidencySlabPlan standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(ResidencySlabPlan, max_working_set_bytes) == 48, "max_working_set_bytes offset");
V41_STATIC_ASSERT(V41_OFFSETOF(ResidencySlabPlan, entries) == 128, "entries offset");

// ============================================================================
// 13. UP-6 P5 BW1 SHARED-PREFIX VERIFY & MERGE-PAIR PARAMS (DUAL C++20 / MSL 4.1)
// ============================================================================
struct V41_ALIGNAS(16) P5Bw1Params {
    uint32_t M;             // offset  0: total queries (e.g. 192 @ B=32 R=6)
    uint32_t P_beg;         // offset  4: 0 for shared prefix
    uint32_t P_end;         // offset  8: P_shared_rows (exclusive)
    uint32_t ratio;         // offset 12: 2 (L2/8/14) or 1 (L20)
    uint32_t n_strata;      // offset 16: min(128, ceil((P_end-P_beg)/64))
    uint32_t n_p1_splits;   // offset 20: min(n_strata, 128)
    uint32_t S_K;           // offset 24: 160 (2 TGs/core = 1.00 wave on M5 Ultra)
    uint32_t gt_cap;        // offset 28: 16384 per query
    uint32_t eq_cap;        // offset 32: 576 per query
    uint32_t bgt_cap;       // offset 36: 16384 per query (L20)
    uint32_t beq_cap;       // offset 40: 2112 per query (L20)
    uint32_t K_val;         // offset 44: 512
    uint32_t K_blk;         // offset 48: 2048 (L20) or 0
    uint32_t kv_src_idx;    // offset 52: 0..3
    uint32_t shared_slot;   // offset 56: StatePool slot owning [0, P_shared)
    uint32_t flags;         // offset 60: bit0=force_latest(MUST BE 0 on prefix!), bit1=has_vis_arr, bits[15:8]=hist_shift
};
V41_STATIC_ASSERT(sizeof(P5Bw1Params) == 64, "P5Bw1Params must be 64 B");
V41_STATIC_ASSERT(alignof(P5Bw1Params) == 16, "P5Bw1Params align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P5Bw1Params>, "P5Bw1Params standard-layout");

struct V41_ALIGNAS(16) P5MergePairParams {
    uint32_t M;             // offset  0: total queries
    uint32_t K_val;         // offset  4: 512 (keys) or 2048 (blocks)
    uint32_t is_block;      // offset  8: 0=keys, 1=L20 blocks
    uint32_t sort_out;      // offset 12: 1=ascending chronological with leading -1
    uint32_t emit_scores;   // offset 16: 1=write out_scores[M, K_val] uint16
    uint32_t P_shared_elem; // offset 20: P_shared_rows (keys) or P_shared_rows>>3 (blocks)
    uint32_t flags;         // offset 24: bit0=use_latest_blk_arr
    uint32_t _pad0;         // offset 28
};
V41_STATIC_ASSERT(sizeof(P5MergePairParams) == 32, "P5MergePairParams must be 32 B");
V41_STATIC_ASSERT(alignof(P5MergePairParams) == 16, "P5MergePairParams align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P5MergePairParams>, "P5MergePairParams standard-layout");

// UP2-P6 Part A: Hoisted per-sequence descriptor for 1-dispatch batched P6 KV gather
// Allocated & populated ONCE outside the 40-layer loop (40 KiB -> 1 KiB ring footprint!).
struct V41_ALIGNAS(16) P6BatchedSeqEntry {
    uint32_t slot_id;
    uint32_t seq_offset;
    uint32_t seq_len;
    uint32_t start_pos;
    uint32_t prior_rows;
    uint32_t win_rows;
    uint32_t pool_rows;
    uint32_t num_pooled;
    uint32_t win_row_off;
    uint32_t pool_row_off;
    uint32_t use_compact_topk;
    uint32_t tg_begin;         // Exclusive prefix offset into batched gather grid (win_rows + pool_rows)
};
V41_STATIC_ASSERT(sizeof(P6BatchedSeqEntry) == 48, "P6BatchedSeqEntry must be 48 B");
V41_STATIC_ASSERT(alignof(P6BatchedSeqEntry) == 16, "P6BatchedSeqEntry align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P6BatchedSeqEntry>, "P6BatchedSeqEntry standard-layout");

#ifndef __METAL_VERSION__
// UP2-P8 Split-SoA <-> AoS helpers for paged indexer pages (128 rows: 64 B FP4 @ +0, 4 B UE8M0 @ +8192).
// SSD export/import & linear staging buffers remain 68 B AoS (zero SSD cache format bump).
inline void v41_idx_pack_rows_aos_to_soa(
    uint8_t* dst_page_base,
    uint32_t dst_row0,
    const uint8_t* src_aos,
    uint32_t num_rows) noexcept
{
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const uint8_t* src = src_aos + static_cast<size_t>(r) * kIdxRowBytes;
        const size_t dr = static_cast<size_t>(dst_row0 + r);
        std::memcpy(dst_page_base + kIdxSoaFp4Off + dr * kIdxFp4Bytes, src, kIdxFp4Bytes);
        std::memcpy(dst_page_base + kIdxSoaScaleOff + dr * kIdxScaleBytes, src + kIdxFp4Bytes, kIdxScaleBytes);
    }
}

inline void v41_idx_unpack_row_soa_to_aos(
    uint8_t* dst_aos_row,
    const uint8_t* src_page_base,
    uint32_t src_row) noexcept
{
    const size_t sr = static_cast<size_t>(src_row);
    std::memcpy(dst_aos_row, src_page_base + kIdxSoaFp4Off + sr * kIdxFp4Bytes, kIdxFp4Bytes);
    std::memcpy(dst_aos_row + kIdxFp4Bytes, src_page_base + kIdxSoaScaleOff + sr * kIdxScaleBytes, kIdxScaleBytes);
}
#endif

// ============================================================================
// 13. UP2-P9 COMPACT TopKLogprobRow ABI (24 B header + 8 * lp_k B, 0 extra slots!)
// ============================================================================
struct TopKLogprobEntry {
    uint32_t token_id;   // offset 0
    float    logprob;    // offset 4 (renormalized log P(token_id) via df64 raw_lse)
};
V41_STATIC_ASSERT(sizeof(TopKLogprobEntry) == 8, "TopKLogprobEntry must be 8 B");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<TopKLogprobEntry>, "TopKLogprobEntry standard-layout");

struct TopKLogprobRowHeader {
    uint32_t chosen_id;      // offset  0 (guaranteed valid even when lp_k == 0 or chosen outside top-k)
    float    chosen_logprob; // offset  4
    float    raw_lse_hi;     // offset  8 (df64 unscaled raw LSE high word)
    float    raw_lse_lo;     // offset 12 (df64 unscaled raw LSE low word)
    float    z_max;          // offset 16 (raw finite maximum logit)
    uint16_t valid_k;        // offset 20 (<= lp_k <= kTopKLogprobMaxK)
    uint16_t flags;          // offset 22 (kTopKLogprobFlag*)
};
V41_STATIC_ASSERT(sizeof(TopKLogprobRowHeader) == 24, "TopKLogprobRowHeader must be 24 B");
V41_STATIC_ASSERT(V41_OFFSETOF(TopKLogprobRowHeader, chosen_logprob) == 4, "chosen_logprob offset 4");
V41_STATIC_ASSERT(V41_OFFSETOF(TopKLogprobRowHeader, raw_lse_hi) == 8, "raw_lse_hi offset 8");
V41_STATIC_ASSERT(V41_OFFSETOF(TopKLogprobRowHeader, raw_lse_lo) == 12, "raw_lse_lo offset 12");
V41_STATIC_ASSERT(V41_OFFSETOF(TopKLogprobRowHeader, z_max) == 16, "z_max offset 16");
V41_STATIC_ASSERT(V41_OFFSETOF(TopKLogprobRowHeader, valid_k) == 20, "valid_k offset 20");
V41_STATIC_ASSERT(V41_OFFSETOF(TopKLogprobRowHeader, flags) == 22, "flags offset 22");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<TopKLogprobRowHeader>, "TopKLogprobRowHeader standard-layout");

#ifndef __METAL_VERSION__
inline constexpr uint32_t topk_logprob_row_bytes(uint32_t lp_k) noexcept {
    const uint32_t k = (lp_k > kTopKLogprobMaxK) ? kTopKLogprobMaxK : lp_k;
    return kTopKLogprobHeaderBytes + k * kTopKLogprobEntryBytes;
}
V41_STATIC_ASSERT(topk_logprob_row_bytes(20u) == 184u, "TopKLogprobRow(K=20) must be 184 B");
V41_STATIC_ASSERT(32u * 6u * topk_logprob_row_bytes(20u) == 35328u, "B=32 R=6 K=20 must be 35,328 B");
V41_STATIC_ASSERT(256u * topk_logprob_row_bytes(20u) == 47104u, "M=256 K=20 must be 46.0 KiB");
V41_STATIC_ASSERT(256u * topk_logprob_row_bytes(256u) == 530432u, "M=256 K=256 must be 518.0 KiB");
#endif

// ============================================================================
// 14. UP3-P2 DT_16K_64K SHARD & SIDECAR TAIL HEADERS (EXACT 16 KiB FRAMING)
//     NO Set 23 win_ring stride pad (packed 2,703,360 B = 165 x 16 KiB exact!).
// ============================================================================
enum V41CedTag : uint8_t {
    kCedTagPartial = 0u,
    kCedTagFull    = 1u,
};

enum V41DsparkStateFlags : uint32_t {
    kDsparkFlagNone           = 0u,
    kDsparkFlagHasCtxRing     = (1u << 0), // 384 KiB ctx_ring present at dspark_ring_off
    kDsparkFlagHasRawTaps     = (1u << 1), // optional raw taps (not projected)
    kDsparkFlagL1Projected    = (1u << 2), // projected at L_1 pre-decode (22.146 GFLOP spent)
    kDsparkFlagPostDecodeZero = (1u << 3), // captured at L_1+G post-decode (0 extra FLOP)
};

struct V41_ALIGNAS(16) PrefixProvenanceKey {
    uint8_t  model_weights_digest[32]; // offset   0: SHA-256 of immutable model weights manifest
    uint8_t  tenant_hmac_salt[32];     // offset  32: per-tenant secret salt
    uint64_t adapter_hash64;           // offset  64: LoRA/adapter digest (0 if base)
    uint64_t image_mask_hash64;        // offset  72: exact hash of image_mask[0..L_1)
    uint64_t mm_feature_hash64;        // offset  80: >=64-bit multimodal feature hash
    uint64_t prefix_token_hash64;      // offset  88: chained v2 binary int32 SHA-256 low-64 of [0..base_tok)
    uint64_t tail_token_hash64;        // offset  96: chained v2 binary int32 SHA-256 low-64 of [base_tok..L_1)
    uint32_t numerics_epoch;           // offset 104: ABI + kernel numerics epoch
    uint32_t block_size_tokens;        // offset 108: logical block size (256u)
    uint8_t  ced_tag;                  // offset 112: V41CedTag (0=PARTIAL, 1=FULL)
    uint8_t  quant_profile_id;         // offset 113: 0=BF16/MXFP8/B2, 1=+P5b Dual-Shift INT8, 2=+P3 INT8
    uint8_t  has_multimodal;           // offset 114: 0 or 1
    uint8_t  _pad_pk0;                 // offset 115
    uint32_t _reserved_pk[3];          // offset 116..127 (explicit zero)
};
V41_STATIC_ASSERT(sizeof(PrefixProvenanceKey) == 128u, "PrefixProvenanceKey must be 128 B");
V41_STATIC_ASSERT(alignof(PrefixProvenanceKey) == 16u, "PrefixProvenanceKey align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<PrefixProvenanceKey>, "PrefixProvenanceKey standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(PrefixProvenanceKey, tenant_hmac_salt) == 32u, "tenant_hmac_salt offset");
V41_STATIC_ASSERT(V41_OFFSETOF(PrefixProvenanceKey, adapter_hash64) == 64u, "adapter_hash64 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(PrefixProvenanceKey, numerics_epoch) == 104u, "numerics_epoch offset");
V41_STATIC_ASSERT(V41_OFFSETOF(PrefixProvenanceKey, ced_tag) == 112u, "ced_tag offset");

struct V41_ALIGNAS(16) V41SidecarTailHeader {
    uint64_t magic;                            // offset   0: kV41TailMagic
    uint16_t format_version;                   // offset   8: kV41TailFormatVersion (2u)
    uint16_t header_bytes;                     // offset  10: 512u
    uint32_t header_page_bytes;                // offset  12: 16,384u
    uint64_t total_file_bytes;                 // offset  16: exact expected file length (16 KiB multiple)
    uint32_t base_shard_tokens;                // offset  24: multiple of 8,192 / 16,384 / 65,536
    uint32_t total_tokens_L1;                  // offset  28: L_1
    PrefixProvenanceKey provenance;            // offset  32..159
    int32_t  slot_pos;                         // offset 160: L_1 - 1 (-1 if empty)
    uint32_t slot_flags;                       // offset 164: kV41TailSlotFlag* (incl. EngramMapped)
    int64_t  engram_hist[kEngramHistoryDepth]; // offset 168..191: mapped [256][3] slice (24 B)
    uint32_t partial_kv_off;                   // offset 192: 512u (inside 16 KiB header page)
    uint32_t partial_gate_off;                 // offset 196: 6,656u (inside 16 KiB header page)
    uint32_t partial_bytes_each;               // offset 200: 6,144u iff HasOddPartial else 0u
    uint32_t win_valid_len;                    // offset 204: min(L_1, 128u)
    int32_t  dspark_ctx_pos;                   // offset 208: Set 12 ctx_pos_buf[slot] (-1 if unset)
    uint32_t dspark_flags;                     // offset 212: V41DsparkStateFlags
    uint64_t dspark_philox_seed;               // offset 216: Set 12 philox_seeds_buf[slot]
    uint32_t dspark_proj_gflop_milli;          // offset 224: 22146u @ L_1 pre-decode, 0u @ L_1+G post-decode
    uint32_t dspark_ring_bytes;                // offset 228: 393,216u (24 * 16 KiB)
    uint64_t dspark_ring_off;                  // offset 232: 16,384u (16 KiB-exact)
    uint64_t win_ring_off;                     // offset 240: 409,600u (16 KiB-exact)
    uint32_t win_ring_bytes;                   // offset 248: 2,703,360u (165 * 16 KiB EXACT)
    uint16_t n_full_blocks;                    // offset 252: 0..255 (<=63 DT_16K_64K)
    uint16_t n_partial_tok;                    // offset 254: L_1 % 256 (0..255)
    uint8_t  has_partial_pages;                // offset 256: bits 0..3 = {L2, L8, L14, L20}
    uint8_t  partial_rows_r2;                  // offset 257: (n_partial_tok / 2) & 127
    uint8_t  partial_rows_r1_lo;               // offset 258: n_partial_tok & 127
    uint8_t  partial_rows_r1_hi;               // offset 259: n_partial_tok >= 128 ? (n_partial_tok - 128) : 0
    uint32_t _pad_dir0;                        // offset 260..263
    uint64_t seg_off[8];                       // offset 264..327: 16 KiB-exact {kv0,idx0..kv3,idx3}
    uint64_t seg_len_valid[8];                 // offset 328..391
    uint64_t seg_len_padded[8];                // offset 392..455
    uint32_t header_page_crc32c;               // offset 456: CRC32C [0..16383] w/ [456..459]==0
    uint32_t dspark_ring_crc32c;               // offset 460
    uint32_t win_ring_crc32c;                  // offset 464
    uint32_t _pad_crc0;                        // offset 468..471
    uint32_t seg_crc32c[8];                    // offset 472..503 (8T lock-free CRC32C!)
    uint64_t _reserved_tail;                   // offset 504..511
};
V41_STATIC_ASSERT(sizeof(V41SidecarTailHeader) == 512u, "V41SidecarTailHeader must be 512 B");
V41_STATIC_ASSERT(alignof(V41SidecarTailHeader) == 16u, "V41SidecarTailHeader align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41SidecarTailHeader>, "V41SidecarTailHeader standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, provenance) == 32u, "tail provenance offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, slot_pos) == 160u, "tail slot_pos offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, engram_hist) == 168u, "tail engram_hist offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, partial_kv_off) == 192u, "tail partial_kv_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, partial_gate_off) == 196u, "tail partial_gate_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, partial_bytes_each) == 200u, "tail partial_bytes_each offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, win_valid_len) == 204u, "tail win_valid_len offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, dspark_ctx_pos) == 208u, "tail dspark_ctx_pos offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, dspark_ring_off) == 232u, "tail dspark_ring_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, win_ring_off) == 240u, "tail win_ring_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, win_ring_bytes) == 248u, "tail win_ring_bytes offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, n_full_blocks) == 252u, "tail n_full_blocks offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, has_partial_pages) == 256u, "tail has_partial_pages offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, seg_off) == 264u, "tail seg_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, seg_len_valid) == 328u, "tail seg_len_valid offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, seg_len_padded) == 392u, "tail seg_len_padded offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, header_page_crc32c) == 456u, "tail header_page_crc32c offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SidecarTailHeader, seg_crc32c) == 472u, "tail seg_crc32c offset");
V41_STATIC_ASSERT(512u + kV41PartialKvGateRow0Bytes <= kV41Align16K, "Header + 12 KiB odd partial MUST fit inside 16 KiB page");

struct V41_ALIGNAS(16) V41ShardHeader {
    uint64_t magic;                    // offset   0: kV41ShardMagic
    uint16_t format_version;           // offset   8: kV41ShardFormatVersion (2u)
    uint16_t header_bytes;             // offset  10: 512u
    uint32_t header_page_bytes;        // offset  12: 16,384u
    uint64_t total_file_bytes;         // offset  16
    uint32_t shard_blocks;             // offset  24: 64u (16K) or 256u (64K)
    uint32_t base_block_idx;           // offset  28: logical block offset in sequence
    PrefixProvenanceKey provenance;    // offset  32..159
    uint64_t seg_off[8];               // offset 160..223: 16 KiB-exact {kv0,idx0..kv3,idx3}
    uint64_t seg_bytes[8];             // offset 224..287: 16 KiB-exact byte lengths
    uint32_t seg_crc32c[8];            // offset 288..319: per-segment CRC32C (8T lock-free!)
    uint32_t payload_crc32c;           // offset 320: full payload CRC32C [16384..EOF)
    uint32_t header_page_crc32c;       // offset 324: header page CRC32C [0..16383] w/ [324..327]==0
    uint32_t has_win_ring_anchor;      // offset 328: 0 or 1
    uint32_t win_ring_anchor_bytes;    // offset 332: 0 or 2,703,360u
    uint64_t win_ring_anchor_off;      // offset 336: 0 or 16 KiB-exact offset
    uint32_t win_ring_anchor_crc32c;   // offset 344
    uint32_t _pad_sh0;                 // offset 348
    uint64_t _reserved_sh[20];         // offset 352..511 (160 B zeroed)
};
V41_STATIC_ASSERT(sizeof(V41ShardHeader) == 512u, "V41ShardHeader must be 512 B");
V41_STATIC_ASSERT(alignof(V41ShardHeader) == 16u, "V41ShardHeader align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41ShardHeader>, "V41ShardHeader standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, seg_off) == 160u, "shard seg_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, seg_bytes) == 224u, "shard seg_bytes offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, seg_crc32c) == 288u, "shard seg_crc32c offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, payload_crc32c) == 320u, "shard payload_crc32c offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, header_page_crc32c) == 324u, "shard header_page_crc32c offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, has_win_ring_anchor) == 328u, "shard has_win_ring_anchor offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, win_ring_anchor_bytes) == 332u, "shard win_ring_anchor_bytes offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, win_ring_anchor_off) == 336u, "shard win_ring_anchor_off offset");
V41_STATIC_ASSERT(V41_OFFSETOF(V41ShardHeader, win_ring_anchor_crc32c) == 344u, "shard win_ring_anchor_crc32c offset");

// UP4-P7: Format "6" Range-Separated Direct-DMA SSD Staging Ring & Scatter ABI
// ============================================================================
V41_CONSTEXPR uint32_t kUp4SsdScatterMaxSlabs       = 8u;
V41_CONSTEXPR uint32_t kUp4SsdAlignBytes            = 16384u;
V41_CONSTEXPR uint64_t kUp4SsdRingBytes             = (256ULL << 20); // 0.250 GiB Slot 28 staging ring
V41_CONSTEXPR uint32_t kUp4SsdFormat6Version        = 6u;
V41_CONSTEXPR uint32_t kUp4SsdFormat6BlockTokens    = 8192u;
V41_CONSTEXPR uint32_t kUp4SsdFormat6HeaderPages    = 1u;   // 16 KiB
V41_CONSTEXPR uint32_t kUp4SsdFormat6KvPages        = 360u; // 160 * 36,864 B = 5,898,240 B = 360 * 16 KiB
V41_CONSTEXPR uint32_t kUp4SsdFormat6IdxPages       = 85u;  // 160 *  8,704 B = 1,392,640 B =  85 * 16 KiB
V41_CONSTEXPR uint32_t kUp4SsdFormat6WinMetaPagesMin = 166u; // 165 win_ring + 1 meta/partial <= 12 KiB
V41_CONSTEXPR uint32_t kUp4SsdFormat6WinMetaPagesMax = 167u; // 165 win_ring + 2 meta/partial <= 24 KiB

V41_CONSTEXPR uint32_t kUp4SsdScatterFlagIdx = (1u << 0); // 0 => KV (288 B/row), 1 => Idx (68 B/row)

V41_STATIC_ASSERT(uint64_t(kUp4SsdFormat6KvPages) * kUp4SsdAlignBytes == 160ULL * kPageRows * kCompRowBytes, "Format 6 KV section exact 360x16 KiB");
V41_STATIC_ASSERT(uint64_t(kUp4SsdFormat6IdxPages) * kUp4SsdAlignBytes == 160ULL * kPageRows * kIdxRowBytes, "Format 6 Idx section exact 85x16 KiB");
V41_STATIC_ASSERT((kPageRows * kCompRowBytes) % 16u == 0u, "KV page bytes must be 16 B aligned for uint4 scatter");
V41_STATIC_ASSERT((kPageRows * kIdxRowBytes) % 16u == 0u, "Idx page bytes must be 16 B aligned for uint4 scatter");
V41_STATIC_ASSERT(kUp4SsdRingBytes % kUp4SsdAlignBytes == 0ULL, "Slot 28 SSD ring must be 16 KiB aligned");

struct V41_ALIGNAS(16) V41SsdScatterRecord {
    uint32_t ring_byte_offset; // offset  0: byte offset into Slot 28 staging ring (16 B aligned)
    uint32_t dst_phys_page;    // offset  4: destination physical page index in KV or Idx slab pool
    uint16_t kv_src_idx;       // offset  8: KV source layer index (0..kNumKvSrcLayers-1)
    uint16_t row_bytes;        // offset 10: kCompRowBytes (288) or kIdxRowBytes (68)
    uint16_t slab_shift;       // offset 12: optional override (0 => use args kv/idx_slab_shift)
    uint16_t flags;            // offset 14: bit0=kUp4SsdScatterFlagIdx
};
V41_STATIC_ASSERT(sizeof(V41SsdScatterRecord) == 16, "V41SsdScatterRecord must be 16 B");
V41_STATIC_ASSERT(alignof(V41SsdScatterRecord) == 16, "V41SsdScatterRecord align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41SsdScatterRecord>, "V41SsdScatterRecord standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdScatterRecord, ring_byte_offset) == 0, "ring_byte_offset offset 0");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdScatterRecord, dst_phys_page) == 4, "dst_phys_page offset 4");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdScatterRecord, row_bytes) == 10, "row_bytes offset 10");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdScatterRecord, flags) == 14, "flags offset 14");

struct V41_ALIGNAS(16) V41SsdRingScatterArgs {
    uint64_t ring_ptr;                             // offset   0: Slot 28 staging ring base GPU address
    uint64_t records_ptr;                          // offset   8: planar V41SsdScatterRecord[num_records]
    uint64_t kv_slabs[kUp4SsdScatterMaxSlabs];     // offset  16: KV slab GPU addresses (max_slabs=8u)
    uint64_t idx_slabs[kUp4SsdScatterMaxSlabs];    // offset  80: Idx slab GPU addresses (max_slabs=8u)
    uint64_t ring_bytes;                           // offset 144: total readable ring byte length
    uint32_t num_records;                          // offset 152: number of 16 B scatter records
    uint32_t kv_slab_shift;                        // offset 156: kDefaultKvSlabShift (17u)
    uint32_t kv_slab_mask;                         // offset 160: kDefaultKvSlabMask (0x1FFFFu)
    uint32_t idx_slab_shift;                       // offset 164: kDefaultIdxSlabShift (17u)
    uint32_t idx_slab_mask;                        // offset 168: kDefaultIdxSlabMask (0x1FFFFu)
    uint32_t n_kv_pages_cap;                       // offset 172: physical KV page capacity
    uint32_t n_idx_pages_cap;                      // offset 176: physical Idx page capacity
    uint32_t _pad_srs;                             // offset 180..183
    uint64_t _pad_srs_tail;                        // offset 184..191 (16 B multiple)
};
V41_STATIC_ASSERT(sizeof(V41SsdRingScatterArgs) == 192, "V41SsdRingScatterArgs must be 192 B");
V41_STATIC_ASSERT(alignof(V41SsdRingScatterArgs) == 16, "V41SsdRingScatterArgs align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<V41SsdRingScatterArgs>, "V41SsdRingScatterArgs standard-layout");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdRingScatterArgs, kv_slabs) == 16, "kv_slabs offset 16");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdRingScatterArgs, idx_slabs) == 80, "idx_slabs offset 80");
V41_STATIC_ASSERT(V41_OFFSETOF(V41SsdRingScatterArgs, num_records) == 152, "num_records offset 152");
