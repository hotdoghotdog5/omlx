// SPDX-License-Identifier: MIT
// Pillar 3: C4 [113..128] Default / B2 2-Bit {119..122} Post-K-Loop Delta CSR
// Swizzled MXFP4 MoE Packer, Unpacker, Scale Analyzer, & Shared Kernel Dispatch Structs.
// Dual-compiled by C++20 Host and MSL 4.1 (MTLLanguageVersion4_1).

#pragma once

#include "../include/v41_metal41_abi.h"

// ============================================================================
// 1. SHARED C++20 / MSL 4.1 CONSTANTS & LAYOUT HEADERS (SINGLE SOURCE OF TRUTH)
// ============================================================================
V41_CONSTEXPR uint32_t kP3B2CsrMagic            = 0x32423431u; // "14B2"
V41_CONSTEXPR uint32_t kP3RegBmM2O1Magic        = 0x314F324Du; // "M2O1" (B2/B1 RegBM_M2_O1 O(1) TidMask)
V41_CONSTEXPR uint8_t  kP3B2ScaleBase           = 119u;        // Default B2 base {119, 120, 121, 122}; L39 W2=120u
V41_CONSTEXPR uint8_t  kP3B1ScaleBase           = 120u;        // {120, 121} tight 1-bit capacity opt-in
V41_CONSTEXPR uint32_t kP3B2TileU32s            = 2080u;       // 8,320 B / 4 = 32 u32 scales + 2 * 1024 u32 FP4
V41_CONSTEXPR uint32_t kP3B1TileU32s            = 4128u;       // 16,512 B / 4 = 32 u32 1-bit scales + 4 * 1024 u32 FP4
V41_CONSTEXPR uint32_t kP3B1W13NtStrideU32      = 41280u;      // 10 * 4128 u32 (40 kt / 4)
V41_CONSTEXPR uint32_t kP3B1W2NtStrideU32       = 18592u;      // 4 * 4128 + 2080 u32 (18 kt: 4 full + 1 half)
V41_CONSTEXPR uint32_t kP3B2W13SuperKt          = 20u;         // 40 kt / 2 (BK = 256)
V41_CONSTEXPR uint32_t kP3B2W2SuperKt           = 9u;          // 18 kt / 2 (BK = 256)
// UP6-P3 per-nt / per-row base table byte sizes (exact for E=384 target)
V41_CONSTEXPR uint32_t kP3B2W13BaseNtBytes      = (kNumExperts * kC4W13Nt * 2u) / 8u;         // 6,912 B = 6.750 KiB/L (2 b/nt: bit0=W1, bit1=W3)
V41_CONSTEXPR uint32_t kP3B2W2BaseNtBytes       = (kNumExperts * kC4W2_64Nt * 1u) / 8u;       // 3,840 B = 3.750 KiB/L (1 b/nt)
V41_CONSTEXPR uint32_t kP3B2W13BaseRowBytes     = (kNumExperts * 2u * kMoeInter * 2u) / 8u;   // 442,368 B = 432.0 KiB/L (2 b/row)
V41_CONSTEXPR uint32_t kP3B2W2BaseRowBytes      = (kNumExperts * kDim * 2u) / 8u;             // 491,520 B = 480.0 KiB/L (2 b/row)
V41_STATIC_ASSERT(kP3B2W13BaseNtBytes == 6912u, "W13 2 b/nt must be exactly 6.750 KiB/L (6912 B)");
V41_STATIC_ASSERT(kP3B2W2BaseNtBytes == 3840u, "W2 1 b/nt must be exactly 3.750 KiB/L (3840 B)");
V41_STATIC_ASSERT(kP3B2W13BaseRowBytes == 442368u, "W13 2 b/row must be 432 KiB/L");
V41_STATIC_ASSERT(kP3B2W2BaseRowBytes == 491520u, "W2 2 b/row must be 480 KiB/L");
// Unified 10-bucket layout (PR-ABI-2: 0..6 active, 7..9 reserved) matching p3_moe_c4_b2_nax.metal, p3_csort_32tg_v2.metal, and moe_dispatch.mm
V41_CONSTEXPR uint32_t kP3BucketMr4             = 0u;          // c <= 4 (or c in 2..4 when decoupled MR1 active)
V41_CONSTEXPR uint32_t kP3BucketBm16Std         = 1u;          // BM16 NSG=4 BK=32 (std)
V41_CONSTEXPR uint32_t kP3BucketBm32            = 2u;          // BM32 NSG=4 BK=64
V41_CONSTEXPR uint32_t kP3BucketBm48            = 3u;          // BM48 NSG=4 BK=64
V41_CONSTEXPR uint32_t kP3BucketBm64            = 4u;          // BM64 NSG=4 BK=64
V41_CONSTEXPR uint32_t kP3BucketBm16Fast        = 5u;          // BM16 NSG=8 BK=64 (0 B As, 80 bars; <=4 C4 / <=6 B2)
V41_CONSTEXPR uint32_t kP3BucketDirectM16       = 6u;          // Decoupled c==1 MR1 (W13_mr1 / W2_mr1)
V41_CONSTEXPR uint32_t kP3BucketMr1             = 6u;          // Compat alias for decoupled c==1 MR1
V41_CONSTEXPR uint32_t kP3ActiveBuckets         = 7u;          // Active dispatched buckets (0..6)
V41_CONSTEXPR uint32_t kP3NumBuckets            = 10u;         // PR-ABI-2 unified 10-bucket ABI (0..9)
V41_CONSTEXPR uint32_t kP3W2IndBase             = kP3NumBuckets; // 10u: W13 slots 0..9, W2 slots 10..19
V41_CONSTEXPR uint32_t kP3W2PersistIndSlot      = 2u * kP3NumBuckets; // 20u: optional W2_persist indirect triple
V41_CONSTEXPR uint32_t kP3NumIndirectSlots      = 2u * kP3NumBuckets + 1u; // 21u (10 W13 + 10 W2 + 1 persist = 252 B)
V41_CONSTEXPR uint32_t kP3BucketOffByteOff      = 256u;        // 16B-aligned offset of uint32_t bucket_off[16] inside indirect buffer
V41_CONSTEXPR uint32_t kP3BucketOffCount        = 16u;         // 16 * 4 B = 64 B (indices 0..9=bucket_off, 14=persist_n_tiles, 15=persist_kind)
V41_CONSTEXPR uint32_t kP3BucketOffPersistNTilesIdx = 14u;
V41_CONSTEXPR uint32_t kP3BucketOffPersistKindIdx   = 15u;
V41_CONSTEXPR uint32_t kP3PersistKindOff        = 0u;
V41_CONSTEXPR uint32_t kP3PersistKindMr1Only    = 1u;          // zero-union rows==1 only
V41_CONSTEXPR uint32_t kP3PersistKindMixedC4    = 2u;          // descending max_c<=4, M<=8, 3,072 B TGMem
V41_CONSTEXPR uint32_t kP3PersistKindMixedC8    = 3u;          // Hybrid-D descending max_c<=8, M<=16, 6,144 B TGMem
V41_CONSTEXPR uint32_t kP3IndAllocBytes         = 320u;        // 256 B (21*12=252 B triples + 4 B pad) + 64 B bucket_off[16]
V41_CONSTEXPR uint32_t kP3PackedTilesPoolCap    = 1536u;       // Packed tiles_pool[1536] (24 KiB; exact max 1,146 <= 1,536 @ M<=8192)
V41_CONSTEXPR uint32_t kP3MaxTilesPerBucket     = 1536u;       // Compat alias for kP3PackedTilesPoolCap
V41_CONSTEXPR uint32_t kP3IndirectStrideU32     = 3u;          // MTLDispatchThreadgroupsIndirectArguments = uint32[3]
V41_CONSTEXPR uint32_t kP3SoaMxfp8MinM          = 192u;        // UP1-P10 SoA MXFP8 prefill threshold
// UP1-P07 HyTiS 2-level W13 scheduling constants (100% bit-exact, 0 B extra scratch, 0 ABI bump):
// Stores 5 indirect dispatch triples (60 B) inside unused kP3BucketDirectM16 tile slot during count_and_bucket_build:
//   [0..3]: Level-1 bulk W13 NAX buckets b=1..4 -> exact multiples of kP3HytisWaveTgs (160 TGs, 0.00% idle!)
//   [4]:    Level-2 unified W13 residual tail across b=1..4 (<= 160 TGs/wave, 0 wasted TGs!)
V41_CONSTEXPR uint32_t kP3HytisWaveTgs          = 160u;
V41_CONSTEXPR uint32_t kP3HytisIndSlotCount     = 5u;
V41_CONSTEXPR uint32_t kP3HytisResIndSlot       = 4u;
V41_CONSTEXPR uint32_t kP3B1FastTileThreshC4    = 4u;          // RT2-D2 cold-DRAM crossover: C4 n_tiles <= 4
V41_CONSTEXPR uint32_t kP3B1FastTileThreshB2    = 6u;          // RT2-D2 cold-DRAM crossover: B2 n_tiles <= 6
V41_CONSTEXPR uint32_t kP3FlagAddSharedOut      = (1u << 0);   // 1u: fused shared_out add on combine
V41_CONSTEXPR uint32_t kP3FlagB2SparseDir       = (1u << 1);   // 2u: 14S2 2-level sparse dir
V41_CONSTEXPR uint32_t kP3FlagDirectM16         = (1u << 2);   // 4u: direct_m16 path active
// Canonical L3-Right disjoint P3 flags (bits 0..30; ZERO collisions!)
V41_CONSTEXPR uint32_t kP3FlagForceNaxNoMr4        = (1u << 3);   // 8u: NP-5 CED exact invariance (disable MR1/2/4 & W2_persist)
V41_CONSTEXPR uint32_t kP3FlagHqActiveMask         = (1u << 4);   // 16u: UP6-P5 non-atomic W13 simd_ballot mask [M_slots_padded, 72]
V41_CONSTEXPR uint32_t kP3FlagDisableMr1Mr2        = (1u << 5);   // 32u: UP2 Wave 0 iso-n_exp A/B toggle (route c=1,2 to MR4)
V41_CONSTEXPR uint32_t kP3FlagEnablePersistMixedC8 = (1u << 6);   // 64u: UP2 Hybrid-D mixed_c8 (M<=16, 6,144 B TGMem)
V41_CONSTEXPR uint32_t kP3FlagEnablePersist        = (1u << 7);   // 128u: UP2 160-TG W2_persist
// bits 8..10: kP3FlagCsort32Tg, kP3FlagB2Int8Nax, kP3FlagCombineCpuOut (UP3, defined below)
V41_CONSTEXPR uint32_t kP3FlagTb2P11H2Lut          = (1u << 11);  // UP6-TB2 P11-7b constant half2[128] LUT
V41_CONSTEXPR uint32_t kP3FlagTb2P12MidW13         = (1u << 12);  // UP6-TB2 P12-11b mid-W13 (L4..L35 W1/W3 only)
V41_CONSTEXPR uint32_t kP3FlagTb2P12Spare          = (1u << 13);  // UP6-TB2 P12-11b enable 320 spare triplets
V41_CONSTEXPR uint32_t kP3FlagMxfp8YSortedWaiver   = (1u << 14);  // UP6-TB3 opt-in (OFF by default): MXFP8 moe_y_sorted waiver
// bits 15..21 (7b, 0..127): TB-4 band_nt (covers kC4W2_64Nt=80)
// bits 22..28 (7b, 0..127): TB-4 nt64_start
V41_CONSTEXPR uint32_t kP3FlagAtomicRezeroBand     = (1u << 29);  // TB-4 fused cast-and-rezero for non-final N-band
V41_CONSTEXPR uint32_t kP3FlagAtomicW2Combine      = (1u << 30);  // TB-4 opt-in non-det FP32 atomic W2 accumulate
V41_CONSTEXPR uint32_t kP3AtomicW2M1BandMax        = 1024u;       // M <= 1024: B_n = 1 (<= 20.00 MiB <= 64 MiB SLC)
V41_CONSTEXPR uint32_t kP3AtomicW2M2BandMax        = 4096u;       // 1024 < M <= 4096: B_n = 2 (cols=2560, <= 40.00 MiB <= 64 MiB SLC)
V41_CONSTEXPR uint32_t kP3AtomicW2SlcCapBytes      = 64u * 1024u * 1024u; // 64 MiB M5 Ultra SLC cap
V41_CONSTEXPR uint32_t kP3AtomicW2MaxBandBytes     = 40u * 1024u * 1024u; // 40.00 MiB max active FP32 atomic band buffer
V41_CONSTEXPR uint8_t  kP3C4MinExpBase             = 2u;          // Enforces sc_u8 >= 2 for tgbf16 / direct_bf16 safety
V41_CONSTEXPR uint8_t  kP3C4MaxExpBase             = 237u;        // Enforces sc_u8 <= 252 for tgbf16 / direct_bf16 safety
V41_CONSTEXPR uint8_t  kP3C4FastScaleDotMaxBase    = 225u;        // (base + 15 + 14) <= 254 for MR4/B=1 single-mul scale_fp4_dot_safe<true>
V41_CONSTEXPR uint8_t  kP3B2MinExpBase             = 2u;          // Enforces B2 sc_u8 >= 2 for direct_bf16 safety
V41_CONSTEXPR uint8_t  kP3B2MaxExpBase             = 249u;        // Enforces B2 sc_u8 <= 252 for direct_bf16 safety
V41_CONSTEXPR uint8_t  kP3B2FastScaleDotMaxBase    = 238u;        // (base + 14) <= 252 for single-mul def_term
V41_CONSTEXPR uint8_t  kP3B2BaseW2HighLayers       = 120u;        // UP2-P3: opt_b2_base = 120 on L36..L39.W2 (380K vs 921K esc)
V41_CONSTEXPR uint64_t kP3C4InvalidExpBase      = ~uint64_t(0u);

// UP2-P3 zero-PR-ABI-1-churn side-channel ([[buffer(1)]]) constants:
// Single 48 KiB counts_32 buffer (384 experts x 32 TGs, NO ping-pong!)
V41_CONSTEXPR uint32_t kP3Counts32Experts       = 384u;
V41_CONSTEXPR uint32_t kP3Counts32Tgs           = 32u;
V41_CONSTEXPR uint32_t kP3Counts32Elems         = kP3Counts32Experts * kP3Counts32Tgs; // 12,288 uint32
V41_CONSTEXPR uint32_t kP3Counts32Bytes         = kP3Counts32Elems * 4u;               // 49,152 B (48 KiB)
V41_CONSTEXPR uint32_t kP3Counts32Uint4s        = kP3Counts32Bytes / 16u;              // 3,072 uint4 (384 thr * 8 uint4)
V41_CONSTEXPR uint32_t kP3Scan32MinMDefault     = 33u;                                 // M >= 33 fixed 32-TG scan_scatter
V41_CONSTEXPR uint32_t kP3TwoBn64MinNtBDefault  = 4u;                                  // Dynamic nt_b >= 4 gate

// Side-channel bucket slots (each has W13 slot s and W2 slot kP3ExtW2IndBase + s)
V41_CONSTEXPR uint32_t kP3ExtSlotBm8            = 0u;  // c in [5..8] (when kP3ExtFlagEnableBm8)
V41_CONSTEXPR uint32_t kP3ExtSlotBm64Tail64     = 1u;  // c in [65..128] NSG=8 single-read (when kP3ExtFlagEnableBm64Tail64)
V41_CONSTEXPR uint32_t kP3ExtSlotBm32_2bn64     = 2u;  // BM32 2x(BN=64) @ BK=64 when nt_b >= two_bn64_min_nt_b
V41_CONSTEXPR uint32_t kP3ExtSlotBm48_2bn64     = 3u;  // BM48 2x(BN=64) @ BK=64 when nt_b >= two_bn64_min_nt_b
V41_CONSTEXPR uint32_t kP3ExtSlotBm64_2bn64     = 4u;  // BM64 2x(BN=64) @ BK=64 when nt_b >= two_bn64_min_nt_b
V41_CONSTEXPR uint32_t kP3ExtNumTilePools       = 2u;  // Only BM8 and BM64_tail64 need separate TileDesc pools
V41_CONSTEXPR uint32_t kP3ExtNumBuckets         = 5u;
V41_CONSTEXPR uint32_t kP3ExtW2IndBase          = kP3ExtNumBuckets;                    // 5u
V41_CONSTEXPR uint32_t kP3ExtNumIndirectSlots   = 2u * kP3ExtNumBuckets;               // 10u (120 B)

// Runtime feature bits in P3MoeExtArgs::ext_flags
V41_CONSTEXPR uint32_t kP3ExtFlagEnableBm8        = (1u << 0);
V41_CONSTEXPR uint32_t kP3ExtFlagEnableBm64Tail64 = (1u << 1);
V41_CONSTEXPR uint32_t kP3ExtFlagEnable2Bn64      = (1u << 2);
V41_CONSTEXPR uint32_t kP3ExtFlagUseBm32Bk32      = (1u << 3);
V41_CONSTEXPR uint32_t kP3ExtFlagUseD3Bf4         = (1u << 4);
V41_CONSTEXPR uint32_t kP3ExtFlagUseBf16I8Nax     = (1u << 5);
V41_CONSTEXPR uint32_t kP3ExtFlagZeroCounts32     = (1u << 6);
V41_CONSTEXPR uint32_t kP3ExtFlagWriteSubOut      = (1u << 7);
V41_CONSTEXPR uint32_t kP3ExtFlagForceScan32      = (1u << 8); // A/B switch for M=17..32 scan_scatter_32tg
V41_CONSTEXPR uint32_t kP3ExtFlagUseBm8Bk64       = (1u << 9); // Wave-0 A/B: BM=8 BK=64 vs BK=32
V41_CONSTEXPR uint32_t kP3ExtFlagUseBf16I8BfStage = (1u << 10); // Track A W2 no-escape bfloat[64*64] epilogue
V41_CONSTEXPR uint32_t kP3ExtFlagEnableBm64Tail64W2 = (1u << 11); // Optional W2 tail64 toggle (defaults to match W13)

V41_STATIC_ASSERT(kP3Counts32Bytes == 49152u && kP3Counts32Uint4s == 384u * 8u, "counts_32 must be exact 48 KiB = 384*8 uint4");
V41_STATIC_ASSERT(kP3B2MinExpBase == 2u && kP3B2MaxExpBase == 249u, "B2 direct_bf16 safe base range mismatch");
V41_CONSTEXPR uint32_t kP3FlagCsort32Tg         = (1u << 8);   // 256u: UP3-P9 24 KiB 32-TG counting sort (re-indexed off UP-2 bits 4..7!)
V41_CONSTEXPR uint32_t kP3FlagB2Int8Nax         = (1u << 9);   // 512u: UP3-P8 B2-folded g64+BF16 INT8 NAX (re-indexed off UP-2 bits 4..7!)
V41_CONSTEXPR uint32_t kP3FlagCombineCpuOut     = (1u << 10);  // 1024u: UP3-P10a optional async CPU SME2p1 merge (re-indexed off UP-2 bits 4..7!)
V41_CONSTEXPR uint8_t  kP3BaseExtW3Base120      = (1u << 0);   // byte3 bit0 of c4_exp_base: W3 uses b2_base=120u (L39.w3)
V41_CONSTEXPR uint32_t kP3Int8FlagOptInG128Bf16 = (1u << 0);   // UP3-TB4a: --opt-in-p3-int8-g128-bf16
V41_CONSTEXPR uint32_t kP3Int8FlagBk32TgA       = (1u << 1);   // UP3-P8: BK=32 2-sub-step mul+mac tgA (9 KiB)
V41_CONSTEXPR uint32_t kP3Int8FlagMReuse2       = (1u << 2);   // UP3-P8: BM=128 BK=32 NSG=8 M_reuse=2 tgA (14 KiB)
V41_CONSTEXPR uint32_t kP3Int8FlagForceNaxNoMr4 = (1u << 3);   // UP3-P8: CED exact invariance (skip MR4)

// Single-source-of-truth per-tensor B2 base unpackers from packed P3 c4_exp_base:
//   byte0 = base_w1 (119u or 120u; defaults legacy 0/113 -> 119u)
//   byte1 = base_w2 (119u or 120u for L36..L39.w2; defaults -> base_w1)
//   byte3 bit0 = kP3BaseExtW3Base120 (1 => W3 base = 120u for L39.w3)
inline uint32_t v41_p3_unpack_b2_base_w1(uint32_t packed) {
    const uint32_t b = packed & 0xFFu;
    return (b == uint32_t(kP3B2Base120) || b == uint32_t(kP3B2ScaleBase)) ? b : uint32_t(kP3B2ScaleBase);
}
inline uint32_t v41_p3_unpack_b2_base_w2(uint32_t packed) {
    const uint32_t b = (packed >> 8) & 0xFFu;
    return (b == uint32_t(kP3B2Base120) || b == uint32_t(kP3B2ScaleBase)) ? b : v41_p3_unpack_b2_base_w1(packed);
}
inline uint32_t v41_p3_unpack_b2_base_w3(uint32_t packed) {
    const uint32_t ext = (packed >> 24) & 0xFFu;
    return ((ext & uint32_t(kP3BaseExtW3Base120)) != 0u) ? uint32_t(kP3B2Base120) : v41_p3_unpack_b2_base_w1(packed);
}

enum P3Int8ScaleMode : uint32_t {
    kP3Int8ScaleG64Bf16  = 0u, // Primary UP3-P8: 1.03125 B/elem, branchless Stage A, no FP16 subnormal cliff
    kP3Int8ScaleG128Bf16 = 1u, // Opt-in UP3-TB4a: 1.015625 B/elem (--opt-in-p3-int8-g128-bf16)
    kP3Int8ScaleG64Fp16  = 2u, // W0-UP3-H1 probe sweep only
    kP3Int8ScaleG32Ue8m0 = 3u, // W0-UP3-H1 baseline comparison only
};

V41_STATIC_ASSERT(kP3B2TileU32s * 4u == kB2TileBytes, "kP3B2TileU32s mismatch with kB2TileBytes");
V41_STATIC_ASSERT(kP3B2W13SuperKt * 2u == kC4W13Kt, "B2 W13 super-tile count mismatch");
V41_STATIC_ASSERT(kP3B2W2SuperKt * 2u == kC4W2_64Kt, "B2 W2 super-tile count mismatch");
V41_STATIC_ASSERT(kP3NumBuckets == 10u && kP3W2IndBase == 10u && kP3W2PersistIndSlot == 20u && kP3NumIndirectSlots == 21u, "PR-ABI-2 unified 10-bucket MoE ABI mismatch");
V41_STATIC_ASSERT(kP3NumIndirectSlots * kP3IndirectStrideU32 * 4u == 252u, "21 indirect triples must be 252 B");
V41_STATIC_ASSERT(kP3NumIndirectSlots * kP3IndirectStrideU32 * 4u <= kP3BucketOffByteOff, "indirect triples must fit before bucket_off");
V41_STATIC_ASSERT(kP3BucketOffByteOff + kP3BucketOffCount * 4u == kP3IndAllocBytes && kP3IndAllocBytes == 320u, "PR-ABI-2 ind alloc must be 320 B");
V41_STATIC_ASSERT(kP3PackedTilesPoolCap == 1536u && kP3PackedTilesPoolCap * 16u == 24576u, "PR-ABI-2 packed tiles_pool must be 24 KiB");
V41_STATIC_ASSERT(kP3FlagForceNaxNoMr4 == (1u << 3) && kP3FlagHqActiveMask == (1u << 4) && kP3FlagDisableMr1Mr2 == (1u << 5) && kP3FlagEnablePersistMixedC8 == (1u << 6) && kP3FlagEnablePersist == (1u << 7), "L3-right P3 flags 3..7 mismatch");
V41_STATIC_ASSERT(kP3FlagCsort32Tg == (1u << 8) && kP3FlagB2Int8Nax == (1u << 9) && kP3FlagCombineCpuOut == (1u << 10), "UP3 P3 flags 8..10 mismatch");
V41_STATIC_ASSERT(kP3FlagTb2P11H2Lut == (1u << 11) && kP3FlagTb2P12MidW13 == (1u << 12) && kP3FlagTb2P12Spare == (1u << 13) && kP3FlagMxfp8YSortedWaiver == (1u << 14), "UP6 TB2/TB3 flags 11..14 mismatch");
V41_STATIC_ASSERT(kP3FlagAtomicRezeroBand == (1u << 29) && kP3FlagAtomicW2Combine == (1u << 30), "TB-4 atomic flags 29..30 mismatch");
V41_STATIC_ASSERT((kC4W2_64Nt % 2u) == 0u && (kC4W2_64Nt % 4u) == 0u, "TB-4 N-band count must divide kC4W2_64Nt=80 evenly");
V41_STATIC_ASSERT(kP3AtomicW2MaxBandBytes <= kP3AtomicW2SlcCapBytes, "TB-4 atomic band bytes must stay <= 64 MiB SLC");

inline uint32_t p3_select_atomic_w2_num_bands(uint32_t M) {
    if (M <= kP3AtomicW2M1BandMax) return 1u;
    if (M <= kP3AtomicW2M2BandMax) return 2u;
    return 4u;
}

inline uint32_t p3_pack_atomic_band_flags(
    uint32_t base_flags,
    uint32_t nt64_start,
    uint32_t band_nt,
    bool rezero_after_cast) {
    return (base_flags & 0x00007FFFu)
         | kP3FlagAtomicW2Combine
         | ((band_nt & 0x7Fu) << 15u)
         | ((nt64_start & 0x7Fu) << 22u)
         | (rezero_after_cast ? kP3FlagAtomicRezeroBand : 0u);
}

inline uint32_t p3_unpack_atomic_band_nt(uint32_t flags) {
    const uint32_t bn = (flags >> 15u) & 0x7Fu;
    return (bn > 0u) ? bn : kC4W2_64Nt;
}

inline uint32_t p3_unpack_atomic_nt64_start(uint32_t flags) {
    return (flags >> 22u) & 0x7Fu;
}

// UP4-P3 reconciled: Zero-TGMem Two-Class Mode A lives in P3MoeDispatchArgs::up4_twoclass_flags
// (offset 248, 0 B struct bloat, ZERO collision with flags[0..30] or kP3FlagSoaMxfp8Act bit31!)
V41_CONSTEXPR uint32_t kP3FlagSoaMxfp8Act       = (1u << 31);  // UP1-P10 relocated from bit4 -> bit31
V41_CONSTEXPR uint32_t kP3MdecSplitShift        = 0u;          // bits [0..12] in up4_twoclass_flags
V41_CONSTEXPR uint32_t kP3MdecSplitMask         = 0x1FFFu;     // 13 bits covering kMaxPrefillChunk (8192)
V41_CONSTEXPR uint32_t kP3FlagTwoClassPfTouched = (1u << 13);  // bit 13 in up4_twoclass_flags

inline uint32_t v41_p3_pack_twoclass_flags(uint32_t m_dec_split, bool enable_two_class) {
    if (!enable_two_class) return 0u;
    return kP3FlagTwoClassPfTouched | ((m_dec_split & kP3MdecSplitMask) << kP3MdecSplitShift);
}
inline uint32_t v41_p3_unpack_m_dec_split(uint32_t twoclass_flags) {
    return (twoclass_flags >> kP3MdecSplitShift) & kP3MdecSplitMask;
}

V41_STATIC_ASSERT(kP3FlagSoaMxfp8Act == (1u << 31), "UP1-P10 kP3FlagSoaMxfp8Act must be bit31 (disjoint from L3-right bits 0..30)");
V41_STATIC_ASSERT((kP3FlagSoaMxfp8Act & ((1u << 31) - 1u)) == 0u, "kP3FlagSoaMxfp8Act disjoint from bits 0..30");
V41_STATIC_ASSERT((kMoeInter % 256u) == 0u && (kDim % 256u) == 0u,
                  "UP1-P10 zero-ABI-bump SoA sc_ptr requires I=2304 and D=5120 divisible by 256 B");
V41_STATIC_ASSERT(((kP3MdecSplitMask << kP3MdecSplitShift) & kP3FlagTwoClassPfTouched) == 0u,
                  "Two-Class flag bit must not overlap m_dec_split");

static inline size_t v41_p3_soa_sc_ptr_offset(uint32_t m_slots_padded, uint32_t k) {
    return size_t(m_slots_padded) * size_t(k);
}

static inline bool v41_p3_should_use_soa_mxfp8(
    bool env_enabled,
    bool is_prefill,
    bool use_o3b_fast_verify,
    bool in_dspark,
    uint32_t M)
{
    return env_enabled && is_prefill && !use_o3b_fast_verify && !in_dspark && (M >= kP3SoaMxfp8MinM);
}

// Single contiguous GPU blob header pointed to by LayerWeightPtrs::w13_b2_delta_csr / w2_b2_delta_csr.
struct V41_ALIGNAS(64) B2DeltaCsrHeader {
    uint32_t magic;              // kP3B2CsrMagic
    uint32_t num_experts;        // e.g. 384
    uint32_t num_nt;             // 72 for W13, 80 for W2
    uint32_t num_rows;           // num_experts * 2 * 2304 (W13) or num_experts * 5120 (W2)
    uint32_t num_escapes;        // total escape entries across all rows
    uint32_t nt_bitmap_byte_off; // 64B-aligned byte offset to uint32_t[(num_experts * num_nt + 31)/32]
    uint32_t row_off_byte_off;   // 64B-aligned byte offset to uint32_t[num_rows + 1]
    uint32_t row_val_byte_off;   // 64B-aligned byte offset to uint16_t[max(1, num_escapes)] (lo8=kg, hi8=sc_true)
    uint32_t total_bytes;        // total blob size in bytes
    uint32_t _pad[7];
};
V41_STATIC_ASSERT(sizeof(B2DeltaCsrHeader) == 64, "B2DeltaCsrHeader must be 64 B");
V41_HOST_STATIC_ASSERT(alignof(B2DeltaCsrHeader) == 64, "B2DeltaCsrHeader align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<B2DeltaCsrHeader>, "B2DeltaCsrHeader standard-layout");

// Single contiguous GPU blob header for B2_RegBM_M2_O1 (2-bit inline) and B1_RegBM_M2_O1 (1-bit tight)
// pointed to by LayerWeightPtrs::w13_b2_delta_csr / w2_b2_delta_csr (0 B ABI growth!).
struct V41_ALIGNAS(64) MoeRegBmM2O1Header {
    uint32_t magic;                 // offset  0: kP3RegBmM2O1Magic ("M2O1")
    uint32_t num_experts;           // offset  4: 384 (target)
    uint32_t num_nt;                // offset  8: 72 (W13) or 80 (W2)
    uint32_t num_kt;                // offset 12: 40 (W13) or 18 (W2)
    uint32_t num_hit_steps;         // offset 16: total step64s with >=1 escape
    uint32_t num_escapes;           // offset 20: total escape scales (uint8_t)
    uint32_t nt_step_hdr_byte_off;  // offset 24: 64B-aligned -> uint4[E * num_nt] (bm0, bm1, bm2, nt_hit_base)
    uint32_t hit_esc_base_byte_off; // offset 28: 64B-aligned -> uint32_t[max(1, num_hit_steps)]
    uint32_t hit_tid_mask_byte_off; // offset 32: 64B-aligned -> uint4[max(1, num_hit_steps)] (128-bit TidMask)
    uint32_t esc_u8_byte_off;       // offset 36: 64B-aligned -> uint8_t[max(1, num_escapes)]
    uint32_t total_bytes;           // offset 40: total contiguous blob bytes
    uint32_t nt_stride_u32;         // offset 44: B2=num_super_kt*2080; B1=41280 (W13) / 18592 (W2)
    uint8_t  scale_base;            // offset 48: 120u (L39 W2 B2 / B1), 119u (B2)
    uint8_t  scale_bits;            // offset 49: 2u (B2_RegBM_M2_O1) or 1u (B1_RegBM_M2_O1)
    uint8_t  min_sc;                // offset 50: min raw UE8M0 scale seen
    uint8_t  max_sc;                // offset 51: max raw UE8M0 scale seen
    uint32_t _pad[3];               // offset 52..63
};
V41_STATIC_ASSERT(sizeof(MoeRegBmM2O1Header) == 64, "MoeRegBmM2O1Header must be 64 B");
V41_STATIC_ASSERT(alignof(MoeRegBmM2O1Header) == 64, "MoeRegBmM2O1Header align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<MoeRegBmM2O1Header>, "MoeRegBmM2O1Header standard-layout");

enum V41MoeScalePortfolio : uint32_t {
    kMoePortfolio2cDefault    = 0u, // NP-10 DEFAULT: 79/80 B2_14S2(119) + L39.W2 B2_RegBM_M2_O1(120) (-0.393 GiB, 0 reg!)
    kMoePortfolioB1Capacity   = 1u, // Opt-in --moe-scales=b1-capacity: 36L B1_RegBM(120) + 4L B2_RegBM(L39.W2=120)
    kMoePortfolioSel7Capacity = 2u, // Opt-in --moe-scales=sel7-capacity: 7 spiky W13 on B2_14S2 + calm B1 + L39.W2=120
    kMoePortfolio2aFallback   = 3u, // Opt-in --moe-scales=2a: 36L B2_14S2(119) + 4L B2_RegBM(L39.W2=120)
    kMoePortfolioC4Exact40L   = 4u, // Opt-in strict_dec1_exact_40l_c4: 40L C4 [113..128]
};

// Unified GPU dispatch arguments for Regime B (B=2..256) and Regime C (M=257..8192).
// PR-ABI-UP6: 256 B (alignas(64), fits live 256 B ArgRingBump slots with 0 B ring growth!).
struct V41_ALIGNAS(64) P3MoeDispatchArgs {
    uint64_t x_ptr;              // device bfloat* [B, 5120]
    uint64_t x_sorted_ptr;       // device bfloat* [M_slots + 64, 5120]
    uint64_t w13_tiles_ptr;      // const device uint* (C4 [E,72,40,1056] or B2 [E,72,20,2080])
    uint64_t w2_tiles_ptr;       // const device uint* (C4 [E,80,18,1056] or B2 [E,80,9,2080])
    uint64_t w13_b2_csr_ptr;     // const device uchar* (B2SparseDirHeader / B2DeltaCsrHeader blob) or 0 in C4
    uint64_t w2_b2_csr_ptr;      // const device uchar* (B2SparseDirHeader / B2DeltaCsrHeader blob) or 0 in C4
    uint64_t topk_ids_ptr;       // const device uint* [B * 6]
    uint64_t topk_weights_ptr;   // const device float* [B * 6]
    uint64_t expert_counts_ptr;  // device uint* [384]
    uint64_t expert_offsets_ptr; // device uint* [384]
    uint64_t expert_cursor_ptr;  // device uint* [384] (atomic write cursor during scatter)
    uint64_t tok_sorted_ptr;     // device uint* [M_slots]
    uint64_t rw_sorted_ptr;      // device float* [M_slots]
    uint64_t inv_order_ptr;      // device uint* [M_slots]
    uint64_t tiles_bucket_ptr;   // device TileDesc* packed tiles_pool[1536] (24 KiB, -144 KiB vs NP-4)
    uint64_t indirect_args_ptr;  // device uint* (320 B: 21*3 u32 triples [0..251] + bucket_off[16] @ 256)
    uint64_t hq_ptr;             // device bfloat* [M_slots + 64, 2304]
    uint64_t y_sorted_ptr;       // device bfloat* [M_slots + 64, 5120]
    uint64_t out_ptr;            // device bfloat* [B, 5120]
    uint64_t shared_out_ptr;     // const device bfloat* [B, 5120] or 0 (optional fused add on combine)
    uint32_t B;
    uint32_t M_slots;            // B * 6
    uint32_t M_slots_padded;     // M_slots + 64
    uint32_t bucket_tile_stride; // kP3PackedTilesPoolCap (1536u)
    uint32_t c4_exp_base;        // w13 | (w2 << 8) | (topk << 16) | (flags_ext << 24)
    uint32_t num_experts;        // <= kNumExperts (384 target, 128 DSpark MTP)
    uint32_t flags;              // bit0=add_shared_out, bit1=14S2, bit2=direct_m16, bit3=kP3FlagForceNaxNoMr4, bit4=kP3FlagSoaMxfp8Act
    float    swiglu_limit;       // 10.0f
    // UP-6 PR-ABI-UP6 extension (bytes 192..255; fits existing 256 B ArgRingBump slots!)
    uint64_t w13_base_tbl_ptr;   // offset 192: 2 b/row or 2 b/nt (bit0=W1, bit1=W3)
    uint64_t w2_base_tbl_ptr;    // offset 200: 2 b/row or 1 b/nt
    uint64_t hq_scales_ptr;      // offset 208: uint8_t[M_slots_padded, hq_sc_stride] (0=BF16 Hq)
    uint64_t hq_active_mask_ptr; // offset 216: uint32_t[M_slots_padded, 72] (0 atomics, 0=off)
    uint64_t moe_sparse_ptrs;    // offset 224: const device MoeSparsePtrs* (0=off)
    uint32_t scale_mode_w13;     // offset 232: V41MoeScaleMode (independent of w2!)
    uint32_t scale_mode_w2;      // offset 236: V41MoeScaleMode
    uint32_t hq_sc_stride;       // offset 240: 80u (16B-aligned) or 128u (CL-aligned)
    uint32_t pad_bk_w;           // offset 244: 64u, 66u, 68u, or 72u
    uint32_t up4_twoclass_flags; // offset 248: UP4-P3 [m_dec_split:0..12 | TwoClassPfTouched:13]
    uint32_t _pad_up6;           // offset 252..255
};
V41_STATIC_ASSERT(sizeof(P3MoeDispatchArgs) == 256, "P3MoeDispatchArgs must be 256 B");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, c4_exp_base) == 176, "P3MoeDispatchArgs c4_exp_base offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, num_experts) == 180, "P3MoeDispatchArgs num_experts offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, flags) == 184, "P3MoeDispatchArgs flags offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, w13_base_tbl_ptr) == 192, "P3MoeDispatchArgs w13_base_tbl_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, moe_sparse_ptrs) == 224, "P3MoeDispatchArgs moe_sparse_ptrs offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, scale_mode_w13) == 232, "P3MoeDispatchArgs scale_mode_w13 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, scale_mode_w2) == 236, "P3MoeDispatchArgs scale_mode_w2 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, hq_sc_stride) == 240, "P3MoeDispatchArgs hq_sc_stride offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3MoeDispatchArgs, pad_bk_w) == 244, "P3MoeDispatchArgs pad_bk_w offset");
V41_HOST_STATIC_ASSERT(alignof(P3MoeDispatchArgs) == 64, "P3MoeDispatchArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3MoeDispatchArgs>, "P3MoeDispatchArgs standard-layout");

// Side-channel arguments for fused 1-SG/row GateB + direct_m16_build (buffer(1), 0 B growth on P3MoeDispatchArgs!).
struct V41_ALIGNAS(16) P3MoeGateBFusedArgs {
    uint64_t logits_ptr;         // const device float* [B, num_experts]
    uint64_t bias_ptr;           // const device float* [num_experts]
    uint64_t bias_vl_ptr;        // const device float* [num_experts] (non-null; fallback bias_ptr)
    uint64_t image_mask_ptr;     // const device uchar* [B] (non-null; fallback safe dummy)
    uint32_t score_func;         // enum V41GateScoreFunc
    uint32_t norm_topk_prob;     // 1 if normalize top-k probabilities
    uint32_t has_vl_bias;        // 1 if image_mask + bias_vl active
    float    gate_temp;          // divisor on raw logits
    float    route_scale;        // output weight multiplier
    float    norm_eps;           // 1e-20f
    uint32_t _pad[2];
};
V41_STATIC_ASSERT(sizeof(P3MoeGateBFusedArgs) == 64, "P3MoeGateBFusedArgs must be 64 B");
V41_HOST_STATIC_ASSERT(alignof(P3MoeGateBFusedArgs) == 16, "P3MoeGateBFusedArgs align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3MoeGateBFusedArgs>, "P3MoeGateBFusedArgs standard-layout");

// UP2-P3 [[buffer(1)]] side-channel dispatch struct (128 B, preserves PR-ABI-1 P3MoeDispatchArgs == 192 B!).
struct V41_ALIGNAS(64) P3MoeExtArgs {
    uint64_t counts_32_ptr;        // device atomic_uint[384 * 32] (49,152 B single buffer)
    uint64_t ext_tiles_ptr;        // device TileDesc[2 * kP3MaxTilesPerBucket] (BM8, BM64_tail64)
    uint64_t ext_ind_ptr;          // device uint[kP3ExtNumIndirectSlots * 3] (10 triples = 120 B)
    uint64_t h_old_ptr;            // mHC h_old [B, 4, D] bfloat (fused combine + mhc_post_only / norm_only)
    uint64_t post_in_ptr;          // mHC post_in [B, 4] float
    uint64_t comb_in_ptr;          // mHC comb_in [B, 16] float
    uint64_t h_new_ptr;            // mHC h_new [B, 4, D] bfloat
    uint64_t pre_in_ptr;           // mHC pre_in [B, 4] float (D4-P3 combine + mhc_norm_only_batched)
    uint64_t norm_w_ptr;           // mHC attn_norm_w [D] bfloat
    uint64_t x_out_ptr;            // x_cur [B, D] bfloat
    uint64_t xq_out_ptr;           // xq_cur [B, D] bfloat
    uint64_t norm_partial_ptr;     // reserved optional partial buffer (0 in single-TG/row norm_only)
    uint32_t ext_flags;            // kP3ExtFlag*
    uint32_t ext_tile_stride;      // kP3MaxTilesPerBucket (1536)
    uint32_t two_bn64_min_nt_b;    // dynamic 2x(BN=64) gate (default 4u)
    float    norm_eps;             // RMSNorm epsilon
    uint32_t mhc_flags;            // bit0=need_x, bit1=do_quant (for combine+norm_only_batched)
    uint32_t _pad[3];
};
V41_STATIC_ASSERT(sizeof(P3MoeExtArgs) == 128, "P3MoeExtArgs must be 128 B");
V41_HOST_STATIC_ASSERT(alignof(P3MoeExtArgs) == 64, "P3MoeExtArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3MoeExtArgs>, "P3MoeExtArgs standard-layout");

// UP3-P9 24 KiB 32-TG zero-global-atomic counting sort arguments (128 B, alignas(16)).
struct V41_ALIGNAS(16) P3Csort32TgArgs {
    uint64_t topk_ids_ptr;        // offset   0: const device uint32_t* [M_slots]
    uint64_t topk_weights_ptr;    // offset   8: const device float*    [M_slots]
    uint64_t tg_counts_u16_ptr;   // offset  16: device uint16_t*       [384 * 32] dedicated 24,576 B buffer
    uint64_t expert_counts_ptr;   // offset  24: device uint32_t*       [384]
    uint64_t expert_offsets_ptr;  // offset  32: device uint32_t*       [385]
    uint64_t tok_sorted_ptr;      // offset  40: device uint32_t*       [M_slots]
    uint64_t rw_sorted_ptr;       // offset  48: device float*          [M_slots]
    uint64_t inv_order_ptr;       // offset  56: device uint32_t*       [M_slots]
    uint64_t tiles_bucket_ptr;    // offset  64: device TileDesc*       [7 * bucket_tile_stride]
    uint64_t indirect_args_ptr;   // offset  72: device uint32_t*       [14 * 3] (168 B)
    uint64_t overflow_flag_ptr;   // offset  80: device atomic_uint*    [1] (zeroed in Pass 1; 1 => fail-closed!)
    uint32_t M_slots;             // offset  88: B * topk (supports up to 2,097,120u w/ u16 per-TG check!)
    uint32_t num_experts;         // offset  92: <= 384u
    uint32_t topk;                // offset  96: 6u
    uint32_t bucket_tile_stride;  // offset 100: kP3MaxTilesPerBucket
    uint32_t flags;               // offset 104: bit3 = kP3FlagForceNaxNoMr4
    uint32_t _pad[5];             // offset 108..127 (zero implicit tail pad)
};
V41_STATIC_ASSERT(sizeof(P3Csort32TgArgs) == 128, "P3Csort32TgArgs must be 128 B (8x16 B)");
V41_STATIC_ASSERT(alignof(P3Csort32TgArgs) == 16, "P3Csort32TgArgs align 16");
V41_STATIC_ASSERT(V41_OFFSETOF(P3Csort32TgArgs, overflow_flag_ptr) == 80, "P3Csort32TgArgs::overflow_flag_ptr offset 80");
V41_STATIC_ASSERT(V41_OFFSETOF(P3Csort32TgArgs, M_slots) == 88, "P3Csort32TgArgs::M_slots offset 88");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3Csort32TgArgs>, "P3Csort32TgArgs standard-layout");

// Unified GPU dispatch arguments for Regime A (B=1 concurrent C4/B2 routed + K-halved shared).
// PR-ABI-UP6: 256 B (alignas(64), fits live 256 B ArgRingBump slots with 0 B ring growth!).
struct V41_ALIGNAS(64) P3B1DispatchArgs {
    uint64_t x_ptr;              // const device uint4* [640] (5120 bf16)
    uint64_t w13_tiles_ptr;      // const device uint* (C4 or B2)
    uint64_t w2_tiles_ptr;       // const device uint* (C4 or B2)
    uint64_t w13_b2_csr_ptr;     // const device uchar* or 0
    uint64_t w2_b2_csr_ptr;      // const device uchar* or 0
    uint64_t chosen_ptr;         // const device uint* [6]
    uint64_t rw_ptr;             // const device float* [6]
    uint64_t hq_ptr;             // device bfloat* [6, 2304]
    uint64_t out_routed_ptr;     // device float* [5120]
    uint64_t shared_w1_w;        // const device uint4* [2304, 320] (2D MXFP8)
    uint64_t shared_w3_w;        // const device uint4* [2304, 320]
    uint64_t shared_w2_w;        // const device uint4* [5120, 144]
    uint64_t shared_w1_s2d;      // const device uchar* [72, 160]
    uint64_t shared_w3_s2d;      // const device uchar* [72, 160]
    uint64_t shared_w2_s2d;      // const device uchar* [160, 72]
    uint64_t sh_part_g_ptr;      // device float* [2, 2304]
    uint64_t sh_part_u_ptr;      // device float* [2, 2304]
    uint64_t sh_w2_part_ptr;     // device float* [2, 5120]
    uint64_t out_ptr;            // device bfloat* [5120]
    uint32_t c4_exp_base;        // w13 | (w2 << 8) | (topk << 16) | (flags_ext << 24)
    uint32_t has_shared;         // 1 if concurrent K-halved shared active, 0 routed-only
    float    swiglu_limit;       // 10.0f
    uint32_t num_experts;        // 0 => 384 (target), 128 (DSpark MTP)
    uint32_t flags;              // bit0=b2_sparse_dir_14S2
    // UP-6 PR-ABI-UP6 extension (bytes 172..255; fits existing 256 B ArgRingBump slots!)
    uint32_t scale_mode_w13;     // offset 172: V41MoeScaleMode
    uint32_t scale_mode_w2;      // offset 176: V41MoeScaleMode
    uint32_t hq_sc_stride;       // offset 180: 80u or 128u
    uint32_t k_split_b1;         // offset 184: 0=6sg_160tg, 18u/24u=g32-aligned UP6-P4
    uint32_t _pad_b1_0;          // offset 188
    uint64_t w13_base_tbl_ptr;   // offset 192
    uint64_t w2_base_tbl_ptr;    // offset 200
    uint64_t hq_scales_ptr;      // offset 208
    uint64_t hq_active_mask_ptr; // offset 216
    uint64_t moe_sparse_ptrs;    // offset 224
    uint32_t _pad_b1_tail[6];    // offset 232..255
};
V41_STATIC_ASSERT(sizeof(P3B1DispatchArgs) == 256, "P3B1DispatchArgs must be 256 B");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, c4_exp_base) == 152, "P3B1DispatchArgs c4_exp_base offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, num_experts) == 164, "P3B1DispatchArgs num_experts offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, scale_mode_w13) == 172, "P3B1DispatchArgs scale_mode_w13 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, scale_mode_w2) == 176, "P3B1DispatchArgs scale_mode_w2 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, k_split_b1) == 184, "P3B1DispatchArgs k_split_b1 offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, w13_base_tbl_ptr) == 192, "P3B1DispatchArgs w13_base_tbl_ptr offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3B1DispatchArgs, moe_sparse_ptrs) == 224, "P3B1DispatchArgs moe_sparse_ptrs offset");
V41_HOST_STATIC_ASSERT(alignof(P3B1DispatchArgs) == 64, "P3B1DispatchArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3B1DispatchArgs>, "P3B1DispatchArgs standard-layout");

// Zero-branch dual-compiler base_r (2 b/row) / base_nt (2 b/nt W13, 1 b/nt W2) accessors
#ifdef __METAL_VERSION__
static inline uint p3_b2_load_base_row(const device uchar* tbl, uint rg, uint base_floor) {
    return base_floor + ((uint(tbl[rg >> 2u]) >> ((rg & 3u) * 2u)) & 3u);
}
static inline uint p3_b2_load_base_nt_w13(const device uchar* tbl, uint nt_id, uint is_w3, uint base_floor) {
    const uint shift = (nt_id & 3u) * 2u + (is_w3 ? 1u : 0u);
    return base_floor + ((uint(tbl[nt_id >> 2u]) >> shift) & 1u);
}
static inline uint p3_b2_load_base_nt_w2(const device uchar* tbl, uint nt_id, uint base_floor) {
    return base_floor + ((uint(tbl[nt_id >> 3u]) >> (nt_id & 7u)) & 1u);
}
#else
inline uint32_t p3_b2_load_base_row(const uint8_t* tbl, uint32_t rg, uint32_t base_floor) {
    return base_floor + ((uint32_t(tbl[rg >> 2u]) >> ((rg & 3u) * 2u)) & 3u);
}
inline uint32_t p3_b2_load_base_nt_w13(const uint8_t* tbl, uint32_t nt_id, uint32_t is_w3, uint32_t base_floor) {
    const uint32_t shift = (nt_id & 3u) * 2u + (is_w3 ? 1u : 0u);
    return base_floor + ((uint32_t(tbl[nt_id >> 2u]) >> shift) & 1u);
}
inline uint32_t p3_b2_load_base_nt_w2(const uint8_t* tbl, uint32_t nt_id, uint32_t base_floor) {
    return base_floor + ((uint32_t(tbl[nt_id >> 3u]) >> (nt_id & 7u)) & 1u);
}
#endif

// UP3-P8 Stage A quantization dispatch args (64 B, alignas(16)).
struct V41_ALIGNAS(16) P3Int8StageAArgs {
    uint64_t x_bf16_ptr;   // offset  0: const device bfloat* [M, K]
    uint64_t x_i8_ptr;     // offset  8: device int8_t*       [M, K]
    uint64_t x_sc_ptr;     // offset 16: device bfloat*       [M, K / group_size] (or half/uchar for H1)
    uint32_t M;            // offset 24: token / row count
    uint32_t K;            // offset 28: hidden dim (multiple of group_size: 5120 or 2304)
    uint32_t group_size;   // offset 32: 64u (primary) or 128u (opt-in UP3-TB4a)
    uint32_t scale_mode;   // offset 36: enum P3Int8ScaleMode
    uint32_t flags;        // offset 40: reserved (0)
    uint32_t _pad[5];      // offset 44..63
};
V41_STATIC_ASSERT(sizeof(P3Int8StageAArgs) == 64, "P3Int8StageAArgs must be 64 B");
V41_HOST_STATIC_ASSERT(alignof(P3Int8StageAArgs) == 16, "P3Int8StageAArgs align 16");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3Int8StageAArgs>, "P3Int8StageAArgs standard-layout");

// UP3-P8 B2-folded INT8 NAX (g64+BF16 / opt-in g128+BF16) + MR4 dispatch args (192 B, alignas(64)).
struct V41_ALIGNAS(64) P3Int8NaxArgs {
    uint64_t x_i8_ptr;         // offset   0: const device int8_t*  [M_x, 5120] (unsorted for tgA/MR4, sorted for dvA)
    uint64_t x_sc_ptr;         // offset   8: const device bfloat*  [M_x, 5120/gs]
    uint64_t hq_i8_ptr;        // offset  16: device int8_t*        [M_slots + 64, 2304]
    uint64_t hq_sc_ptr;        // offset  24: device bfloat*        [M_slots + 64, 2304/gs]
    uint64_t x_bf16_ptr;       // offset  32: const device bfloat*  [M_x, 5120] (for FP32 14S2 escape correction)
    uint64_t hq_bf16_ptr;      // offset  40: device bfloat*        [M_slots + 64, 2304] (for W2 14S2 escapes)
    uint64_t w13_tiles_ptr;    // offset  48: const device uint32_t* B2 [E,72,20,2080]
    uint64_t w2_tiles_ptr;     // offset  56: const device uint32_t* B2 [E,80,9,2080]
    uint64_t w13_b2_csr_ptr;   // offset  64: const device uchar* 14S2 sparse dir
    uint64_t w2_b2_csr_ptr;    // offset  72: const device uchar* 14S2 sparse dir
    uint64_t tok_sorted_ptr;   // offset  80: const device uint32_t* [M_slots]
    uint64_t rw_sorted_ptr;    // offset  88: const device float*    [M_slots]
    uint64_t tiles_bucket_ptr; // offset  96: const device TileDesc* [7 * kP3MaxTilesPerBucket]
    uint64_t y_sorted_ptr;     // offset 104: device bfloat*         [M_slots + 64, 5120]
    uint32_t M_slots;          // offset 112: B * topk
    uint32_t M_slots_padded;   // offset 116: M_slots + 64
    uint32_t bucket_tile_stride; // offset 120: kP3MaxTilesPerBucket
    uint32_t c4_exp_base;      // offset 124: packed b2_base_w1 | (b2_base_w2<<8) | (topk<<16) | (flags_ext<<24)
    uint32_t num_experts;      // offset 128: 384u
    uint32_t group_size;       // offset 132: 64u (primary) or 128u (opt-in UP3-TB4a)
    uint32_t scale_mode;       // offset 136: enum P3Int8ScaleMode
    uint32_t flags;            // offset 140: kP3Int8Flag*
    float    swiglu_limit;     // offset 144: 10.0f
    uint32_t _pad[11];         // offset 148..191
};
V41_STATIC_ASSERT(sizeof(P3Int8NaxArgs) == 192, "P3Int8NaxArgs must be 192 B");
V41_STATIC_ASSERT(V41_OFFSETOF(P3Int8NaxArgs, c4_exp_base) == 124, "P3Int8NaxArgs::c4_exp_base offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3Int8NaxArgs, group_size) == 132, "P3Int8NaxArgs::group_size offset");
V41_STATIC_ASSERT(V41_OFFSETOF(P3Int8NaxArgs, flags) == 140, "P3Int8NaxArgs::flags offset");
V41_HOST_STATIC_ASSERT(alignof(P3Int8NaxArgs) == 64, "P3Int8NaxArgs align 64");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<P3Int8NaxArgs>, "P3Int8NaxArgs standard-layout");

// UP3-TB4a / UP3-TB4b explicit Track B opt-in toggles (ALL OFF / 0 by default!).
struct V41_ALIGNAS(16) Up3TrackBOptInFlags {
    uint32_t opt_in_p4_otf_e4m3_i8_g64; // --opt-in-p4-otf-e4m3-i8-g64 (UP3-TB4a, 0 B weight RAM)
    uint32_t opt_in_p3_int8_g128_bf16;  // --opt-in-p3-int8-g128-bf16  (UP3-TB4a)
    uint32_t opt_in_p5_int4b_keys;      // --opt-in-p5-int4b-keys      (UP3-TB4a)
    uint32_t opt_in_pa6_atomic_partial; // --opt-in-pa6-atomic-partial (UP3-TB4b, orthogonal to v3 TB-4)
};
V41_STATIC_ASSERT(sizeof(Up3TrackBOptInFlags) == 16, "Up3TrackBOptInFlags must be 16 B");
V41_HOST_STATIC_ASSERT(std::is_standard_layout_v<Up3TrackBOptInFlags>, "Up3TrackBOptInFlags standard-layout");

// ============================================================================
// 2. HOST-ONLY C++20 PACKER / UNPACKER / ANALYZER API
// ============================================================================
#ifndef __METAL_VERSION__

#include <vector>

namespace omlx::v41::moe {

// Exact 2 * E2M1 integer LUT generator matching Metal kB2E2M1x2[4][256].
// For d2 in [0..3], max |2^d2 * (2 * E2M1)| = 8 * 12 = 96 <= 127 (lossless int8_t!).
inline constexpr uint16_t b2_fold_lut_entry(uint32_t d2, uint8_t packed_byte) {
    constexpr int8_t kE2m1x2[16] = {
         0,  1,  2,  3,  4,  6,  8, 12,
         0, -1, -2, -3, -4, -6, -8, -12,
    };
    const int8_t lo = int8_t(kE2m1x2[packed_byte & 0x0Fu] << (d2 & 3u));
    const int8_t hi = int8_t(kE2m1x2[(packed_byte >> 4u) & 0x0Fu] << (d2 & 3u));
    return uint16_t(uint8_t(lo)) | (uint16_t(uint8_t(hi)) << 8u);
}

struct MoeScaleStats {
    uint64_t total_scales       = 0;
    uint64_t c4_outside_count   = 0;
    uint64_t b2_escape_count    = 0;
    uint8_t  min_sc             = 255;
    uint8_t  max_sc             = 0;
    uint8_t  distinct_count     = 0;
    uint8_t  tgbf16_safe_2_252  = 0; // 1 iff min_sc >= 2 && max_sc <= 252
    V41MoeScaleMode recommended_mode = kMoeScaleC4Inline4Bit;
};

// Analyze raw UE8M0 scales across a tensor or combined W1/W3/W2 buffers.
// Recommends C4 [c4_exp_base..c4_exp_base+15] if 0 escapes and !high_kv_mode;
// otherwise recommends B2 {119..122} + Post-K-Loop Delta CSR (ZERO raw 8-bit fallback!).
MoeScaleStats analyze_moe_scales(
    const uint8_t* scales,
    size_t count,
    uint8_t c4_exp_base = kC4ExpBaseDefault,
    bool high_kv_mode = false,
    uint8_t b2_base = kP3B2ScaleBase);

// Byte sizes for packed tile & base_r/base_nt tables.
inline size_t w13_c4_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W13Nt * kC4W13Kt * kC4TileBytes;
}
inline size_t w2_c4_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W2_64Nt * kC4W2_64Kt * kC4TileBytes;
}
inline size_t w13_b2_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W13Nt * kP3B2W13SuperKt * kB2TileBytes;
}
inline size_t w2_b2_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W2_64Nt * kP3B2W2SuperKt * kB2TileBytes;
}
inline size_t w13_b1_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W13Nt * kP3B1W13NtStrideU32 * sizeof(uint32_t);
}
inline size_t w2_b1_packed_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W2_64Nt * kP3B1W2NtStrideU32 * sizeof(uint32_t);
}

struct MoeLayerScaleSelection {
    V41MoeScaleMode w13_mode = kMoeScaleB2Inline2BitSparseDir;
    V41MoeScaleMode w2_mode  = kMoeScaleB2Inline2BitSparseDir;
    uint8_t w13_base = kP3B2ScaleBase;
    uint8_t w2_base  = kP3B2ScaleBase;
};

// NP-10 canonical per-layer portfolio resolver:
//   - kMoePortfolio2cDefault: 79/80 B2_14S2(119) + L39.W2 ONLY B2_RegBM_M2_O1(120)
//   - kMoePortfolioB1Capacity: L0..35 B1_RegBM(120), L36..38 B2_RegBM(119), L39 W13 B2_RegBM(119) / W2 B2_RegBM(120)
//   - kMoePortfolioSel7Capacity: L00,13,14,16,17,18,35 W13 on B2_14S2(119), other L0..35 on B1_RegBM(120),
//                                L36..38 on B2_14S2(119), L39 W13 B2_14S2(119) / W2 B2_RegBM(120)
//   - kMoePortfolio2aFallback: L0..35 B2_14S2(119), L36..38 B2_RegBM(119), L39 W13 B2_RegBM(119) / W2 B2_RegBM(120)
//   - kMoePortfolioC4Exact40L: 40L C4(113)
MoeLayerScaleSelection resolve_moe_portfolio_layer_modes(
    uint32_t layer_idx,
    V41MoeScalePortfolio portfolio,
    bool strict_dec1_exact_40l_c4 = false);

inline size_t w13_b2_base_nt_bytes(uint32_t num_experts) {
    return (size_t(num_experts) * kC4W13Nt * 2u + 7u) / 8u;
}
inline size_t w2_b2_base_nt_bytes(uint32_t num_experts) {
    return (size_t(num_experts) * kC4W2_64Nt + 7u) / 8u;
}
inline size_t w13_b2_base_row_bytes(uint32_t num_experts) {
    return (size_t(num_experts) * 2u * kMoeInter * 2u + 7u) / 8u;
}
inline size_t w2_b2_base_row_bytes(uint32_t num_experts) {
    return (size_t(num_experts) * kDim * 2u + 7u) / 8u;
}

// ----------------------------------------------------------------------------
// C4 4-Bit Escape-Free Inline 128B Packers & Bit-Exact Unpackers
// Raw layouts:
//   w1_fp4, w3_fp4 : [E, 2304, 2560] uint8  (2 FP4 nibbles per byte, low nibble first)
//   s1_u8,  s3_u8  : [E, 2304, 160]  uint8  (UE8M0 scales, group_size=32)
//   w2_fp4         : [E, 5120, 1152] uint8
//   s2_u8          : [E, 5120, 72]   uint8
// Returns 0 on success, or >0 count of out-of-range scales if any sc outside [base..base+15].
// ----------------------------------------------------------------------------
uint64_t pack_w13_c4(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base = kC4ExpBaseDefault,
    uint32_t num_threads = 0);

uint64_t pack_w2_c4(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    uint8_t c4_exp_base = kC4ExpBaseDefault,
    uint32_t num_threads = 0);

void unpack_w13_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t c4_exp_base = kC4ExpBaseDefault);

void unpack_w2_c4(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t c4_exp_base = kC4ExpBaseDefault);

// ----------------------------------------------------------------------------
// B2 2-Bit {scale_base..scale_base+3} Inline 128B (8,320 B/tile) + Post-K-Loop Delta CSR Packers & Unpackers
// Supports per-tensor b2_base=119u/120u (incl. L36..L39.w2, L39.w3), UP6-P3 base tables, and [0..254] scales.
// Returns total escape count written into out_csr_blob.
// ----------------------------------------------------------------------------
uint8_t select_optimal_b2_base(
    const uint8_t* scales,
    size_t count,
    uint8_t min_base = kP3B2ScaleBase,
    uint8_t max_base = kP3B2BaseW2HighLayers);

uint8_t select_optimal_b2_base_pair(
    const uint8_t* scales_a,
    size_t count_a,
    const uint8_t* scales_b,
    size_t count_b,
    uint8_t min_base = kP3B2ScaleBase,
    uint8_t max_base = kP3B2BaseW2HighLayers);

uint64_t pack_w13_b2(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads = 0,
    uint8_t b2_base = kP3B2ScaleBase);

uint64_t pack_w2_b2(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads = 0,
    uint8_t b2_base = kP3B2ScaleBase);

uint64_t pack_w13_b2_with_base_tbl(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint8_t base_mode, // kMoeScaleB2BaseNt or kMoeScaleB2BaseRow2Bit
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    std::vector<uint8_t>& out_base_tbl,
    uint32_t num_threads = 0,
    uint8_t b2_base = kP3B2ScaleBase);

uint64_t pack_w2_b2_with_base_tbl(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint8_t base_mode, // kMoeScaleB2BaseNt or kMoeScaleB2BaseRow2Bit
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    std::vector<uint8_t>& out_base_tbl,
    uint32_t num_threads = 0,
    uint8_t b2_base = kP3B2ScaleBase);

void unpack_w13_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t b2_base = kP3B2ScaleBase);

void unpack_w2_b2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t b2_base = kP3B2ScaleBase);

void unpack_w13_b2_with_base_tbl(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t base_mode,
    const uint8_t* in_base_tbl,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8,
    uint8_t b2_base = kP3B2ScaleBase);

void unpack_w2_b2_with_base_tbl(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_csr_blob,
    uint8_t base_mode,
    const uint8_t* in_base_tbl,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8,
    uint8_t b2_base = kP3B2ScaleBase);

// ----------------------------------------------------------------------------
// UP6-P4: K-Outer W2 ([E, 2304, 2560 B] + [E, 72, 1280 B]) + base_nt_1b + 14K2
// Sentinel kg_off[] Directory + PO-D2-4 W2 Column Norms (NO w3_row_norms_fp8!)
// ----------------------------------------------------------------------------
inline size_t w2_kouter_tiles_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kMoeInter * kP4KOuterW2RowBytes;
}
inline size_t w2_kouter_scales_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kP4KOuterW2Kg * kP4KOuterW2ScaleRowBytes;
}
inline size_t w2_col_norms_fp8_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kMoeInter;
}
inline size_t w2_base_nt_1b_bytes(uint32_t num_experts) {
    return ((size_t(num_experts) * kP4KOuterW2Kg + 31u) / 32u) * sizeof(uint32_t);
}
inline size_t w1_split_bk512_tiles_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kC4W13Nt * kP4W1SplitSuperKt * kP4W1SplitSuperTileBytes;
}
inline size_t w3_split_tiles_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kMoeInter * kP4KOuterW2RowBytes;
}
inline size_t w3_split_scales_bytes(uint32_t num_experts) {
    return size_t(num_experts) * kMoeInter * kP4W3SplitScaleRowBytes;
}

// PO-D2-4: exact ceil_e4m3fn encoding (zero underestimation) & sound post-act_quant upper bound.
uint8_t po_d2_4_ceil_e4m3fn(double x);
double  po_d2_4_e4m3fn_to_f64(uint8_t code);
float   po_d2_4_sound_salience_bound(float abs_h_pre, float sc_aq, uint8_t col_norm_fp8);

// Pack raw W2 ([E, 5120, 1152], s2 [E, 5120, 72]) into K-outer [E, 2304, 2560 B] +
// 2-bit scales [E, 72, 1280 B] + per-(e,kg) base_nt_1b ({119,120}) + sentinel-terminated
// 14K2 directory (0 cnt_10b overflow!) + PO-D2-4 W2 column norms (NO w3_row_norms_fp8!).
// Returns total escape count stored inside out_14k2_blob.
uint64_t pack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* w2_fp4,
    const uint8_t* s2_u8,
    uint8_t* out_tiles,
    uint8_t* out_scales,
    uint8_t* out_col_norms_fp8, // optional [E, 2304]; may be nullptr
    std::vector<uint8_t>& out_14k2_blob,
    std::vector<uint32_t>& out_base_nt_1b,
    uint32_t num_threads = 0);

// Exact bounds-checked inverse of pack_w2_kouter_b2_14k2 (0 bit diffs).
void unpack_w2_kouter_b2_14k2(
    uint32_t num_experts,
    const uint8_t* in_tiles,
    const uint8_t* in_scales,
    const uint8_t* in_14k2_blob,
    uint8_t* out_w2_fp4,
    uint8_t* out_s2_u8);

// Pack split W1 (BK=512, 8,320 B = 65 exact 128 B CLs, 0 B bloat) + 14S2 dir
// and split W3 ([E, 2304, 2560 B] + [E, 2304, 40 B]) + 14S2 dir for optional
// 2-stage dual-pointer exec_w13_split_nax.
uint64_t pack_w1_split_bk512_b2(
    uint32_t num_experts,
    const uint8_t* w1_fp4,
    const uint8_t* s1_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads = 0);

uint64_t pack_w3_split_b2(
    uint32_t num_experts,
    const uint8_t* w3_fp4,
    const uint8_t* s3_u8,
    uint8_t* out_tiles,
    uint8_t* out_scales,
    std::vector<uint8_t>& out_csr_blob,
    uint32_t num_threads = 0);

// ----------------------------------------------------------------------------
// NP-10 B2_RegBM_M2_O1 (2-bit inline + runtime base) & B1_RegBM_M2_O1 (1-bit tight)
// Packers & Bit-Exact Unpackers (0 B ABI growth via MoeRegBmM2O1Header blob!)
// ----------------------------------------------------------------------------
uint64_t pack_w13_regbm_m2(
    uint32_t num_experts,
    const uint8_t* w1_fp4, const uint8_t* s1_u8,
    const uint8_t* w3_fp4, const uint8_t* s3_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_m2_blob,
    uint8_t scale_bits,   // 2 = B2_RegBM_M2_O1, 1 = B1_RegBM_M2_O1
    uint8_t scale_base,   // 119 or 120
    uint32_t num_threads = 0);

uint64_t pack_w2_regbm_m2(
    uint32_t num_experts,
    const uint8_t* w2_fp4, const uint8_t* s2_u8,
    uint32_t* out_tiles,
    std::vector<uint8_t>& out_m2_blob,
    uint8_t scale_bits,   // 2 = B2_RegBM_M2_O1 (120 on L39 W2!), 1 = B1_RegBM_M2_O1
    uint8_t scale_base,   // 120 on L39 W2, 119 on L36..L38 W2
    uint32_t num_threads = 0);

void unpack_w13_regbm_m2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_m2_blob,
    uint8_t* out_w1_fp4, uint8_t* out_s1_u8,
    uint8_t* out_w3_fp4, uint8_t* out_s3_u8);

void unpack_w2_regbm_m2(
    uint32_t num_experts,
    const uint32_t* in_tiles,
    const uint8_t* in_m2_blob,
    uint8_t* out_w2_fp4, uint8_t* out_s2_u8);

} // namespace omlx::v41::moe

#endif // !__METAL_VERSION__
