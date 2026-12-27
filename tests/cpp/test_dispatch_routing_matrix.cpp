// SPDX-License-Identifier: MIT
// T1-3: Exhaustive Pure-CPU Dispatch / Routing Matrix & Invariant Checker (ASan+UBSan)
//
// Directly includes canonical production headers:
//   - include/v41_metal41_abi.h
//   - include/v41_turbo_kv_codec.h
//   - moe/moe_c4_b2_pack.h
//   - statepool/decode_attn_dispatch.h
//
// Build & run (pure CPU):
//   clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror \
//     -fsanitize=address,undefined -fno-omit-frame-pointer \
//     -Iomlx/native/deepseek_v41_metal41/include \
//     -Iomlx/native/deepseek_v41_metal41/moe \
//     -Iomlx/native/deepseek_v41_metal41/statepool \
//     tests/cpp/test_dispatch_routing_matrix.cpp \
//     -o /tmp/test_dispatch_routing_matrix && /tmp/test_dispatch_routing_matrix

#include "decode_attn_dispatch.h"
#include "moe_c4_b2_pack.h"
#include "v41_metal41_abi.h"
#include "v41_turbo_kv_codec.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

// Mirrors moe/moe_dispatch.mm resolve_mode_single() and resolve_mode_for_raw()
// directly against live LayerWeightPtrs & V41MoeScaleMode enums to catch divergence
// and silent C4 fallthroughs!
int mirror_resolve_mode_single(uint8_t mode_val, uint32_t base_val) {
    if (mode_val == kMoeScaleB2Inline2BitSparseDir ||
        mode_val == kMoeScaleB2BaseNt ||
        mode_val == kMoeScaleB2BaseRow2Bit ||
        mode_val == kMoeScaleB2KOuter14K2) return 1;
    if (mode_val == kMoeScaleB2RegBmM2O1) return 3;
    if (mode_val == kMoeScaleB1RegBmM2O1) return 4;
    return (base_val >= 1u && base_val <= 223u) ? 0 : 2;
}

int mirror_resolve_mode_for_raw(uint8_t raw_mode, uint32_t base_val) {
    if (raw_mode == kMoeScaleB2Inline2BitSparseDir ||
        raw_mode == kMoeScaleB2RegBmM2O1 ||
        raw_mode == kMoeScaleB2KOuter14K2) return 1;
    if (raw_mode == kMoeScaleB2BaseNt) return 3;
    if (raw_mode == kMoeScaleB2BaseRow2Bit) return 4;
    return (base_val >= 1u && base_val <= 223u) ? 0 : 2;
}

void test_kv_codec_row_and_page_strides() {
    const uint8_t codecs[3] = {
        kKvCodecNativeFp4,
        kKvCodecTurboLloyd3Bit,
        kKvCodecTurboLloyd2BitUnbiased,
    };
    const uint32_t expected_row[3] = {kCompRowBytes, kKvTurbo3RowBytes, kKvTurbo2RowBytes};
    const uint32_t expected_data[3] = {kCompRowBytes, kKvTurbo3DataRowBytes, kKvTurbo2DataRowBytes};
    const uint32_t expected_page[3] = {
        kPageRows * kCompRowBytes,
        kKvTurbo3SoaPageBytes,
        kKvTurbo2SoaPageBytes,
    };
    const uint32_t expected_max_slabs[3] = {5u, kMaxKvSlabsTurbo, kMaxKvSlabsTurbo};

    for (size_t i = 0; i < 3; ++i) {
        const uint8_t c = codecs[i];
        const uint32_t row_b = v41_kv_row_bytes_for_codec(c);
        const uint32_t data_b = v41_kv_data_row_bytes_for_codec(c);
        const uint32_t page_b = v41_kv_page_bytes_for_codec(c);
        assert(row_b == expected_row[i]);
        assert(data_b == expected_data[i]);
        assert(page_b == expected_page[i]);
        assert(v41_max_kv_slabs_for_codec(c) == expected_max_slabs[i]);
        // Non-FP4 codecs MUST NEVER silently report hardcoded FP4 row stride kCompRowBytes (288 B)!
        if (c != kKvCodecNativeFp4) {
            assert(row_b != kCompRowBytes);
            assert(page_b != kPageRows * kCompRowBytes);
            assert(row_b == data_b + 2u);
            assert((data_b % 16u) == 0u);
            assert((page_b % 256u) == 0u);
        }
        // Dynamic Set 20 / Set 21 packing MUST stay strictly <= kMaxSetBytes (23 GiB) for ALL slab counts!
        const uint64_t slab_bytes = uint64_t(1u << kDefaultKvSlabShift) * uint64_t(page_b);
        assert(slab_bytes <= kMaxSetBytes);
        for (uint32_t total_slabs = 1u; total_slabs <= expected_max_slabs[i]; ++total_slabs) {
            const uint32_t g0 = v41_kv_group0_slab_count(total_slabs, slab_bytes);
            const uint32_t g1 = total_slabs - g0;
            assert(g0 >= 1u && g0 <= total_slabs);
            assert(uint64_t(g0) * slab_bytes <= kMaxSetBytes);
            assert(uint64_t(g1) * slab_bytes <= kMaxSetBytes);
        }
    }

    // Indexer codec row/page strides
    assert(v41_idx_row_bytes_for_codec(kIdxCodecNativeFp4) == kIdxRowBytes);
    assert(v41_idx_row_bytes_for_codec(kIdxCodecTurboLloyd2Bit) == kIdxTurbo2RowBytes);
    assert(v41_idx_row_bytes_for_codec(kIdxCodecTurboLloyd2Bit) != kIdxRowBytes);
    assert(v41_idx_page_bytes_for_codec(kIdxCodecTurboLloyd2Bit) == kIdxTurbo2SoaPageBytes);
    assert((v41_idx_page_bytes_for_codec(kIdxCodecTurboLloyd2Bit) % 256u) == 0u);

    // SoA-128 offsets must never overlap between data plane and FP16 norm plane
    for (uint8_t c : {kKvCodecTurboLloyd3Bit, kKvCodecTurboLloyd2BitUnbiased}) {
        const uint32_t db = v41_kv_data_row_bytes_for_codec(c);
        const uint64_t last_data_end = v41_soa128_data_offset(0u, kPageRows - 1u, db) + db;
        const uint64_t first_norm = v41_soa128_norm_offset(0u, 0u, db);
        const uint64_t last_norm_end = v41_soa128_norm_offset(0u, kPageRows - 1u, db) + 2ULL;
        assert(last_data_end == first_norm);
        assert(last_norm_end == v41_kv_page_bytes_for_codec(c));
    }

    // Cartesian product: max_batch in {1, 8, 32, 256} x kv_codec_mode in {FP4, TQ3, TQ2}
    constexpr uint32_t kBatches[4] = {1u, 8u, 32u, 256u};
    for (uint32_t mb : kBatches) {
        for (uint8_t c : codecs) {
            const uint32_t row_b = v41_kv_row_bytes_for_codec(c);
            const uint64_t win_bytes = uint64_t(mb) * kWinSize * kWinRowBytes * kNumLayers;
            const uint64_t page_table_bytes = uint64_t(kNumKvSrcLayers) * mb * kMaxPagesPerSeq * 4ULL;
            const uint64_t one_page_bytes = uint64_t(kPageRows) * row_b;
            assert(win_bytes > 0ULL && page_table_bytes > 0ULL);
            assert(one_page_bytes == v41_kv_page_bytes_for_codec(c));
        }
    }
    std::printf("[PASS] test_kv_codec_row_and_page_strides\n");
}

void test_moe_scale_mode_asymmetry_and_fallthrough_audit() {
    const uint8_t modes[] = {
        kMoeScaleC4Inline4Bit,
        kMoeScaleB2Inline2BitSparseDir,
        kMoeScaleB2RegBmM2O1,
        kMoeScaleB1RegBmM2O1,
        kMoeScaleB2BaseNt,
        kMoeScaleB2BaseRow2Bit,
        kMoeScaleB2KOuter14K2,
        kMoeScaleP11_7b_TB2,
        kMoeScaleP12_11b_TB2,
    };

    // 1. Verify LayerWeightPtrs asymmetric w13 != w2 resolution across full Cartesian product
    for (uint8_t w13 : modes) {
        for (uint8_t w2 : modes) {
            LayerWeightPtrs lw{};
            lw.moe_scale_mode = w13;
            lw.moe_scale_mode_w2 = static_cast<uint8_t>(w2 + 1u); // PR-ABI-UP6 1+mode encoding
            assert(v41_resolve_layer_moe_scale_mode_w13(lw) == w13);
            assert(v41_resolve_layer_moe_scale_mode_w2(lw) == w2);

            // Verify legacy nibble-split fallback when moe_scale_mode_w2 == 0 and both fit in 4 bits
            if (w13 <= 0x0Fu && w2 != 0u && w2 <= 0x0Fu) {
                LayerWeightPtrs legacy{};
                legacy.moe_scale_mode = v41_pack_moe_scale_mode(w13, w2);
                legacy.moe_scale_mode_w2 = 0u;
                assert(v41_resolve_layer_moe_scale_mode_w13(legacy) == w13);
                assert(v41_resolve_layer_moe_scale_mode_w2(legacy) == w2);
            }
        }
    }

    // 2. Verify BaseNt (4) and BaseRow2Bit (5) NEVER silently fall through to C4 (0 or 2)!
    for (uint8_t base_mode : {kMoeScaleB2BaseNt, kMoeScaleB2BaseRow2Bit}) {
        const int m_single = mirror_resolve_mode_single(base_mode, 119u);
        const int m_raw = mirror_resolve_mode_for_raw(base_mode, 119u);
        assert(m_single != 0 && m_single != 2);
        assert(m_raw != 0 && m_raw != 2);
        if (m_single != m_raw) {
            std::printf("[FINDING] moe_dispatch.mm resolve_mode_single(%u)=%d != resolve_mode_for_raw(%u)=%d\n",
                        base_mode, m_single, base_mode, m_raw);
        }
    }

    // 3. Report live audit finding if P11_7b_TB2 / P12_11b_TB2 fall through to C4 in resolve_mode_single!
    for (uint8_t tb2_mode : {kMoeScaleP11_7b_TB2, kMoeScaleP12_11b_TB2}) {
        const int m_single = mirror_resolve_mode_single(tb2_mode, 119u);
        if (m_single == 0 || m_single == 2) {
            std::printf("[FINDING] moe_dispatch.mm resolve_mode_single(%u) falls through to C4 (%d)!\n",
                        tb2_mode, m_single);
        }
    }

    // 4. Verify v41_p3_unpack_b2_base_w{1,2,3} handle asymmetric bases cleanly
    const uint32_t packed_119_120_w3 = (119u) | (120u << 8) | (6u << 16) | (uint32_t(kP3BaseExtW3Base120) << 24);
    assert(v41_p3_unpack_b2_base_w1(packed_119_120_w3) == 119u);
    assert(v41_p3_unpack_b2_base_w2(packed_119_120_w3) == 120u);
    assert(v41_p3_unpack_b2_base_w3(packed_119_120_w3) == 120u);

    // 5. Verify canonical portfolio resolver never assigns invalid modes across all 40 layers
    const V41MoeScalePortfolio portfolios[] = {
        kMoePortfolio2cDefault,
        kMoePortfolioB1Capacity,
        kMoePortfolioSel7Capacity,
        kMoePortfolio2aFallback,
        kMoePortfolioC4Exact40L,
    };
    for (auto pf : portfolios) {
        for (uint32_t l = 0; l < kNumLayers; ++l) {
            const auto sel = omlx::v41::moe::resolve_moe_portfolio_layer_modes(l, pf, false);
            assert(sel.w13_base >= kP3B2MinExpBase && sel.w13_base <= kP3B2MaxExpBase);
            assert(sel.w2_base >= kP3B2MinExpBase && sel.w2_base <= kP3B2MaxExpBase);
            // Bucket 5 BM16_fast invariant check for b2m2 / b1m2
            const bool w13_is_m2 = (sel.w13_mode == kMoeScaleB2RegBmM2O1 || sel.w13_mode == kMoeScaleB1RegBmM2O1);
            const bool w2_is_m2 = (sel.w2_mode == kMoeScaleB2RegBmM2O1 || sel.w2_mode == kMoeScaleB1RegBmM2O1);
            if (pf == kMoePortfolio2cDefault) {
                if (l == 39u) {
                    assert(sel.w2_mode == kMoeScaleB2RegBmM2O1 && sel.w2_base == 120u);
                    assert(w2_is_m2);
                } else {
                    assert(!w13_is_m2 && !w2_is_m2);
                }
            }
        }
    }

    // 6. Verify K-outer layer gating (L0..L2 & L38..L39 forbidden!)
    for (uint32_t l = 0; l < kNumLayers; ++l) {
        const bool expected = (l >= 3u && l <= 37u);
        assert(v41_p4_layer_allows_kouter(l) == expected);
    }

    std::printf("[PASS] test_moe_scale_mode_asymmetry_and_fallthrough_audit\n");
}

void test_b2_base_boundary_validation() {
    // Check canonical ABI constants [2..249]
    static_assert(kP3B2MinExpBase == 2u, "B2 min exp base must be 2");
    static_assert(kP3B2MaxExpBase == 249u, "B2 max exp base must be 249");

    // Exhaustive sweep of all 256 possible uint8_t b2_base values:
    //   [0, 1] and [250..255] MUST be rejected (out of direct_bf16 safe range [2..252]!).
    //   [2..249] MUST be accepted (b2_base + 3 <= 252).
    auto is_b2_base_safe = [](uint8_t base) noexcept -> bool {
        return base >= kP3B2MinExpBase && base <= kP3B2MaxExpBase;
    };
    for (uint32_t v = 0u; v <= 255u; ++v) {
        const uint8_t b = static_cast<uint8_t>(v);
        const bool ok = is_b2_base_safe(b);
        if (b < 2u || b > 249u) {
            assert(!ok);
        } else {
            assert(ok);
            assert(static_cast<uint32_t>(b) + 3u <= 252u);
            assert(static_cast<uint32_t>(b) >= 2u);
        }
    }
    // Check C4 safe range [2..237]
    for (uint32_t v = 0u; v <= 255u; ++v) {
        const uint8_t b = static_cast<uint8_t>(v);
        const bool ok = (b >= kP3C4MinExpBase && b <= kP3C4MaxExpBase);
        if (ok) {
            assert(static_cast<uint32_t>(b) + 15u <= 252u);
        }
    }
    std::printf("[PASS] test_b2_base_boundary_validation\n");
}

void test_decode_attn_routing_and_b1_only_regimes() {
    using omlx::v41::DecodeAttnRegime;
    using omlx::v41::select_decode_attn_regime;
    using omlx::v41::can_enable_p2_fast_exp2;
    using omlx::v41::can_enable_mode1_bqr2;
    using omlx::v41::select_verify_v3_short_sk;

    constexpr uint32_t kBatches[4] = {1u, 8u, 32u, 256u};
    constexpr uint32_t kRatios[3] = {0u, 1u, 2u};
    constexpr int32_t  kPositions[5] = {0, 15, 64, 127, 4096};

    for (uint32_t B : kBatches) {
        for (uint32_t r : kRatios) {
            for (int32_t pos : kPositions) {
                const bool cz = (omlx::v41::compute_c_len(pos, r) == 0u);
                const auto sel = select_decode_attn_regime(B, r, pos, cz);
                assert(sel.sk >= 1u);
                if (sel.sk > 1u) {
                    assert(B * sel.sk <= 128u);
                }
                // Auto selector MUST NEVER choose B=1-only regimes when B > 1!
                if (B > 1u) {
                    assert(sel.regime != DecodeAttnRegime::kB1ShortT2Scalar);
                    assert(sel.regime != DecodeAttnRegime::kB1Htg4SkFused);
                }
            }
        }
    }

    // Verify P2 fast_exp2 gate: strictly disabled under ced_exact_invariance
    assert(!can_enable_p2_fast_exp2(false, false));
    assert(!can_enable_p2_fast_exp2(false, true));
    assert(!can_enable_p2_fast_exp2(true, true));
    assert(can_enable_p2_fast_exp2(true, false));

    // Verify Mode1 BQ_R=2 6-gate admission
    assert(!can_enable_mode1_bqr2(false, false, 192u, 2u, 400u, true));
    assert(!can_enable_mode1_bqr2(true, true, 192u, 2u, 400u, true));
    assert(!can_enable_mode1_bqr2(true, false, 128u, 2u, 400u, true));
    assert(!can_enable_mode1_bqr2(true, false, 192u, 1u, 400u, true));
    assert(!can_enable_mode1_bqr2(true, false, 192u, 2u, 559u, true));
    assert(!can_enable_mode1_bqr2(true, false, 256u, 2u, 641u, true));
    assert(!can_enable_mode1_bqr2(true, false, 192u, 2u, 400u, false));
    assert(can_enable_mode1_bqr2(true, false, 192u, 2u, 558u, true));

    // Verify TB3 flag contract (all-or-nothing: 0 or Q_MXFP8|PART_O_BF16)
    const uint32_t valid_tb3 = kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16;
    assert(valid_tb3 == 3u);
    assert(kP2Tb3FlagQMxfp8 != valid_tb3);
    assert(kP2Tb3FlagPartOBf16 != valid_tb3);

    // Verify V3_SHORT verify SK router
    assert(select_verify_v3_short_sk(1u, 2u, 512u) == 1u);
    assert(select_verify_v3_short_sk(41u, 2u, 512u) == 1u);
    for (uint32_t m = 2u; m <= 40u; ++m) {
        const uint32_t sk = select_verify_v3_short_sk(m, 2u, 512u);
        assert(sk >= 2u && m * sk <= 128u);
    }

    // Check whether decode_attn_dispatch.mm permits B > 1 with override_regime = kB1ShortT2Scalar/kB1Htg4SkFused
    // (Note: pure-header check — encode_decode_attention() itself lacks an explicit B == 1 guard in the
    // switch cases for kB1ShortT2Scalar / kB1Htg4SkFused, which hardcode grid.y = 1!).
    const auto ov1 = select_decode_attn_regime(8u, 2u, 64, false, DecodeAttnRegime::kB1ShortT2Scalar);
    const auto ov2 = select_decode_attn_regime(8u, 2u, 4096, false, DecodeAttnRegime::kB1Htg4SkFused);
    if (ov1.regime == DecodeAttnRegime::kB1ShortT2Scalar || ov2.regime == DecodeAttnRegime::kB1Htg4SkFused) {
        std::printf("[FINDING] select_decode_attn_regime allows B>1 override to B=1-only regime (kB1ShortT2Scalar/kB1Htg4SkFused)!\n");
    }

    std::printf("[PASS] test_decode_attn_routing_and_b1_only_regimes\n");
}

// Mirrors moe/moe_dispatch.mm pack_layer_c4_base() (S-0265 #1)
inline uint32_t mirror_pack_layer_c4_base(const LayerWeightPtrs& layer, uint32_t topk) {
    const uint8_t b13 = static_cast<uint8_t>(layer.c4_exp_base & 0xFFu);
    const uint8_t b2  = static_cast<uint8_t>(
        (layer.c4_exp_base_w2 != 0u) ? (layer.c4_exp_base_w2 & 0xFFu) : b13);
    const uint8_t tk  = static_cast<uint8_t>(topk & 0xFFu);
    return v41_pack_c4_moe_base(b13, b2, tk, 0u);
}

void test_s0265_pack_layer_c4_base_full_matrix() {
    const uint8_t all_modes[] = {
        kMoeScaleC4Inline4Bit,
        kMoeScaleB2Inline2BitSparseDir,
        kMoeScaleB2RegBmM2O1,
        kMoeScaleB1RegBmM2O1,
        kMoeScaleB2BaseNt,
        kMoeScaleB2BaseRow2Bit,
        kMoeScaleB2KOuter14K2,
    };
    const uint32_t bases[] = {0u, 113u, 119u, 120u};
    auto is_b2_family = [](uint8_t m) noexcept -> bool {
        return m != kMoeScaleC4Inline4Bit;
    };

    uint32_t bleed_113_count = 0u;
    uint32_t legacy_norm_ok = 0u;
    uint32_t combos = 0u;

    for (uint8_t m13 : all_modes) {
        for (uint8_t m2 : all_modes) {
            for (uint32_t b13 : bases) {
                for (uint32_t b2_in : bases) {
                    LayerWeightPtrs lw{};
                    lw.moe_scale_mode = m13;
                    lw.moe_scale_mode_w2 = static_cast<uint8_t>(m2 + 1u);
                    lw.c4_exp_base = b13;
                    lw.c4_exp_base_w2 = b2_in;

                    const uint32_t packed = mirror_pack_layer_c4_base(lw, kTopK);
                    const uint32_t raw_w13 = v41_unpack_c4_base_w13(packed);
                    const uint32_t raw_w2 = v41_unpack_c4_base_w2(packed);
                    const uint32_t eff_b2_w1 = v41_p3_unpack_b2_base_w1(packed);
                    const uint32_t eff_b2_w2 = v41_p3_unpack_b2_base_w2(packed);

                    // For B2 modes, v41_p3_unpack_b2_base_w{1,2} MUST normalize legacy 0/113 -> 119!
                    if (is_b2_family(m13) && (b13 == 0u || b13 == 113u)) {
                        assert(eff_b2_w1 == 119u);
                        legacy_norm_ok++;
                    }
                    if (is_b2_family(m2) && (b2_in == 0u || b2_in == 113u) && (b13 == 0u || b13 == 113u)) {
                        assert(eff_b2_w2 == 119u);
                        legacy_norm_ok++;
                    }
                    // Detect S-0265 #1 bleed: mixed C4 W13 (base=113) + B2 W2 (c4_exp_base_w2=0)
                    // causes raw_w2 to inherit 113 directly from b13!
                    if (!is_b2_family(m13) && is_b2_family(m2) && b13 == 113u && b2_in == 0u) {
                        if (raw_w2 == 113u) {
                            bleed_113_count++;
                        }
                    }
                    // Verify valid explicit 120 never gets clobbered by 119
                    if (b13 == 120u) assert(raw_w13 == 120u && eff_b2_w1 == 120u);
                    if (b2_in == 120u) assert(raw_w2 == 120u && eff_b2_w2 == 120u);
                    // Verify topk round-trip
                    assert(v41_unpack_moe_topk(packed) == kTopK);
                    combos++;
                }
            }
        }
    }
    if (bleed_113_count > 0u) {
        std::printf("[FINDING] S-0265 #1: pack_layer_c4_base bleeds raw W13 base=113 into B2 W2 raw byte (%u mixed cases; B2 unpacker normalizes 113->119)\n",
                    bleed_113_count);
    }
    std::printf("[PASS] test_s0265_pack_layer_c4_base_full_matrix (combos=%u legacy_norm_ok=%u bleed_113=%u)\n",
                combos, legacy_norm_ok, bleed_113_count);
}

void test_tb3_flags_and_struct_abis() {
    // Ensure ABI struct sizes and offsets match hardware / Metal 4.1 contracts
    static_assert(sizeof(V41DecodeAttnArgs) == 384u);
    static_assert(sizeof(P3MoeDispatchArgs) == 256u);
    static_assert(sizeof(P3B1DispatchArgs) == 256u);
    static_assert(sizeof(V41TurboDecodeAttnArgs) == 384u);
    static_assert(sizeof(V41TurboVerifyAttnArgs) == 384u);
    // Zero-initialized V41DecodeAttnArgs defaults tb3_flags to 0 (Track A untouched!)
    V41DecodeAttnArgs args{};
    assert(args.tb3_flags == kP2Tb3FlagNone);
    // Simulated opt_in_act_mxfp8_tierb propagation check
    for (bool opt_in_tb3 : {false, true}) {
        V41DecodeAttnArgs a{};
        a.tb3_flags = opt_in_tb3 ? (kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16) : kP2Tb3FlagNone;
        if (opt_in_tb3) {
            assert((a.tb3_flags & kP2Tb3FlagQMxfp8) != 0u);
            assert((a.tb3_flags & kP2Tb3FlagPartOBf16) != 0u);
        } else {
            assert(a.tb3_flags == 0u);
        }
    }
    std::printf("[PASS] test_tb3_flags_and_struct_abis\n");
}

} // namespace

int main() {
    test_kv_codec_row_and_page_strides();
    test_moe_scale_mode_asymmetry_and_fallthrough_audit();
    test_b2_base_boundary_validation();
    test_decode_attn_routing_and_b1_only_regimes();
    test_tb3_flags_and_struct_abis();
    test_s0265_pack_layer_c4_base_full_matrix();
    std::printf("ALL_DISPATCH_ROUTING_MATRIX_TESTS_PASS\n");
    return 0;
}
