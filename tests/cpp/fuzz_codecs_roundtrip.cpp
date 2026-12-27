// SPDX-License-Identifier: MIT
// T1-3: Codec Round-Trip & Scalar-vs-NEON Parity Fuzzer (ASan+UBSan + libFuzzer!)
//
// Fuzzes REAL production C++20 codec packers & unpackers:
//   - codecs/splitzip12_pack.cpp     (SplitZip-12b lossless BF16 + tile CSR 64x64 + 128x32 bijection)
//   - codecs/ecf4_engram_pack.cpp    (ECF4_BitPack scalar vs NEON u64 bit-exact parity + Format-A escapes)
//   - codecs/engram_designb_pack.cpp (Design B 16 KiB tANS12_2s round-trip + <=4 B over-read bound)
//   - moe/moe_c4_b2_pack.cpp         (C4 / B2 / BaseNt / BaseRow2Bit round-trip + b2_base boundaries)
//   - dspark/dspark_pack.cpp         (Q4 affine g32, MXFP4 g32, int4b g128, Q3 g64, Q8 g64, wo_a MXFP8 exact)
//
// Modes:
//   1. Standalone deterministic smoke (ASan+UBSan):
//      clang++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
//        -Iomlx/native/deepseek_v41_metal41/include \
//        -Iomlx/native/deepseek_v41_metal41/codecs \
//        -Iomlx/native/deepseek_v41_metal41/moe \
//        -Iomlx/native/deepseek_v41_metal41/dspark \
//        omlx/native/deepseek_v41_metal41/codecs/splitzip12_pack.cpp \
//        omlx/native/deepseek_v41_metal41/codecs/ecf4_engram_pack.cpp \
//        omlx/native/deepseek_v41_metal41/codecs/engram_designb_pack.cpp \
//        omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.cpp \
//        omlx/native/deepseek_v41_metal41/dspark/dspark_pack.cpp \
//        tests/cpp/fuzz_codecs_roundtrip.cpp -o /tmp/fuzz_codecs && /tmp/fuzz_codecs --smoke
//   2. libFuzzer mode (-DUSE_LIBFUZZER=1 -fsanitize=fuzzer,address,undefined).

#include "dspark_pack.h"
#include "ecf4_engram_pack.h"
#include "engram_designb_pack.h"
#include "moe_c4_b2_pack.h"
#include "splitzip12_pack.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

struct ByteCursor {
    const uint8_t* data;
    size_t size;
    size_t pos = 0;

    uint8_t next_u8() {
        if (pos >= size) {
            return 0u;
        }
        return data[pos++];
    }
    uint16_t next_u16() {
        const uint16_t lo = next_u8();
        const uint16_t hi = next_u8();
        return static_cast<uint16_t>(lo | (hi << 8));
    }
    uint32_t next_u32() {
        const uint32_t lo = next_u16();
        const uint32_t hi = next_u16();
        return lo | (hi << 16);
    }
};

// Injects adversarial BF16 bit patterns: +0.0, -0.0, subnormals, qNaN, sNaN, +inf, -inf, huge, tiny.
uint16_t make_edge_bf16(uint8_t sel) {
    static constexpr uint16_t kEdges[16] = {
        0x0000u, // +0.0
        0x8000u, // -0.0
        0x0001u, // smallest +subnormal
        0x8001u, // smallest -subnormal
        0x007Fu, // largest +subnormal
        0x0080u, // smallest +normal
        0x7F7Fu, // max finite +bf16
        0xFF7Fu, // max finite -bf16
        0x7F80u, // +inf
        0xFF80u, // -inf
        0x7FC0u, // quiet NaN
        0x7F81u, // signaling NaN
        0xFFC0u, // -qNaN
        0x3F80u, // 1.0
        0xBF80u, // -1.0
        0x3C00u, // 0.0078125
    };
    return kEdges[sel & 15u];
}

// 1. Fuzz SplitZip-12b (both row-CSR and tile-CSR 64x64 + 128x32 bijection)
void fuzz_splitzip12(const uint8_t* data, size_t size) {
    ByteCursor cur{data, size};
    const uint8_t mode = cur.next_u8();
    const bool use_tile = (mode & 1u) != 0u;
    const uint32_t n_rows = use_tile ? (((mode & 2u) != 0u) ? 128u : 64u) : (1u + (cur.next_u8() % 19u));
    const uint32_t k_cols = use_tile ? 64u : (2u * (1u + (cur.next_u8() % 33u)));
    const uint8_t exp_base = cur.next_u8();

    std::vector<uint16_t> w(size_t(n_rows) * k_cols);
    const uint8_t pattern = cur.next_u8() & 3u;
    for (size_t i = 0; i < w.size(); ++i) {
        if (pattern == 0u) {
            w[i] = 0u; // all-zero
        } else if (pattern == 1u) {
            w[i] = make_edge_bf16(cur.next_u8());
        } else if (pattern == 2u) {
            w[i] = (i % 7u == 0u) ? make_edge_bf16(cur.next_u8()) : cur.next_u16();
        } else {
            // Dense in-range normal + outlier escapes
            const uint16_t exp = uint16_t((exp_base + (cur.next_u8() % 15u)) & 0xFFu);
            w[i] = (i % 13u == 0u)
                ? make_edge_bf16(cur.next_u8())
                : uint16_t(((cur.next_u8() & 1u) << 15) | (exp << 7) | (cur.next_u8() & 0x7Fu));
        }
    }

    auto packed = omlx::v41::codecs::pack_splitzip12_bf16(
        w.data(), n_rows, k_cols, exp_base, use_tile, 1u);
    const size_t mismatches = omlx::v41::codecs::verify_splitzip12_exact(w.data(), packed);
    assert(mismatches == 0u);

    if (use_tile && (n_rows % 128u == 0u) && (k_cols % 64u == 0u)) {
        const auto t128 = omlx::v41::codecs::build_splitzip12_tile_esc_128x32(packed);
        assert(t128.tile_esc_val.size() == packed.tile_esc_val.size());
        assert(t128.tile_esc_off.size() == (size_t(n_rows) / 128u) * (size_t(k_cols) / 32u) + 1u);
        assert(t128.tile_esc_off.back() == packed.tile_esc_val.size());
    }
}

// 2. Fuzz ECF4_BitPack: Scalar vs NEON u64 BIT-EXACT parity + round-trip exactness
void fuzz_ecf4_scalar_vs_neon(const uint8_t* data, size_t size) {
    ByteCursor cur{data, size};
    const uint32_t nrows = 1u + (cur.next_u8() % 128u); // covers partial and multi-superblock (64)
    const uint8_t scale_lo = cur.next_u8();
    const uint8_t scale_hi = (cur.next_u8() & 1u) ? uint8_t(scale_lo + 1u) : cur.next_u8();
    const uint8_t mode = (cur.next_u8() & 1u) ? kEngramEcf8OptRam : kEngramEcf4BitPackRam;
    const uint8_t sc_pat = cur.next_u8() & 3u;

    std::vector<uint8_t> w_fp8(size_t(nrows) * 256u);
    std::vector<uint8_t> s8(size_t(nrows) * 8u);
    for (size_t i = 0; i < w_fp8.size(); ++i) {
        const uint8_t b = cur.next_u8();
        w_fp8[i] = (sc_pat == 0u) ? 0u : ((b == 0x7Fu || b == 0xFFu) ? 0x7Eu : b); // valid E4M3FN
    }
    for (size_t i = 0; i < s8.size(); ++i) {
        if (sc_pat == 0u) s8[i] = 127u; // ce == 127 scale edge!
        else if (sc_pat == 1u) s8[i] = (i & 1u) ? scale_lo : scale_hi;
        else if (sc_pat == 2u) s8[i] = (i % 5u == 0u) ? 127u : ((i % 3u == 0u) ? 0u : 254u);
        else {
            const uint8_t raw = cur.next_u8();
            s8[i] = (raw == 255u) ? 254u : raw;
        }
    }

    // Scalar vs NEON chunk-level bit-exact parity!
    const auto htbl = omlx::v41::codecs::build_optimal_engram_huff_table();
    const uint32_t n_sb = (nrows + 63u) / 64u;
    std::vector<uint8_t> sm4_s(size_t(nrows) * 128u, 0xAAu), sm4_n(size_t(nrows) * 128u, 0x55u);
    std::vector<uint8_t> s1_s(nrows, 0xAAu), s1_n(nrows, 0x55u);
    std::vector<uint16_t> u15_s(nrows, 0xAAAAu), u15_n(nrows, 0x5555u);
    std::vector<uint8_t> huff_s(size_t(nrows) * 320u + 64u, 0u), huff_n(size_t(nrows) * 320u + 64u, 0u);
    std::vector<uint32_t> sb_s(n_sb, 0u), sb_n(n_sb, 0u);
    uint32_t hlen_s = 0, er_s = 0, es_s = 0;
    uint32_t hlen_n = 0, er_n = 0, es_n = 0;

    omlx::v41::codecs::pack_chunk_ecf4_scalar(
        htbl, w_fp8.data(), s8.data(), 0u, nrows, scale_lo, scale_hi,
        sm4_s.data(), s1_s.data(), u15_s.data(), huff_s.data(), sb_s.data(),
        hlen_s, er_s, es_s);
    omlx::v41::codecs::pack_chunk_ecf4_neon_u64(
        htbl, w_fp8.data(), s8.data(), 0u, nrows, scale_lo, scale_hi,
        sm4_n.data(), s1_n.data(), u15_n.data(), huff_n.data(), sb_n.data(),
        hlen_n, er_n, es_n);

    assert(hlen_s == hlen_n);
    assert(er_s == er_n);
    assert(es_s == es_n);
    assert(sm4_s == sm4_n);
    assert(s1_s == s1_n);
    assert(u15_s == u15_n);
    assert(sb_s == sb_n);
    assert(std::memcmp(huff_s.data(), huff_n.data(), hlen_s) == 0);

    // Full ECF4/ECF8 pack + exact round-trip verification against oracle
    // (RT2-D3-18 invariant: pack_ecf_engram_rows MUST fail closed on UE8M0 scales outside [116..123]!)
    bool has_oor_scale = false;
    for (uint8_t sc : s8) {
        if (sc < 116u || sc > 123u) {
            has_oor_scale = true;
            break;
        }
    }
    if (has_oor_scale) {
        bool threw = false;
        try {
            (void)omlx::v41::codecs::pack_ecf_engram_rows(
                w_fp8.data(), s8.data(), nrows, mode, scale_lo, scale_hi, 1u);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        assert(threw && "pack_ecf_engram_rows must fail closed outside [116..123]");
    } else {
        auto packed = omlx::v41::codecs::pack_ecf_engram_rows(
            w_fp8.data(), s8.data(), nrows, mode, scale_lo, scale_hi, 1u);
        const size_t mism = omlx::v41::codecs::verify_ecf_engram_exact(
            w_fp8.data(), s8.data(), packed);
        assert(mism == 0u);
    }

    // Always exercise in-range [116..123] full ECF4/ECF8 round-trip exactness
    std::vector<uint8_t> s8_valid(s8.size());
    for (size_t i = 0; i < s8_valid.size(); ++i) {
        s8_valid[i] = static_cast<uint8_t>(116u + (s8[i] & 7u));
    }
    const uint8_t valid_lo = 119u;
    const uint8_t valid_hi = 120u;
    auto packed_ok = omlx::v41::codecs::pack_ecf_engram_rows(
        w_fp8.data(), s8_valid.data(), nrows, mode, valid_lo, valid_hi, 1u);
    const size_t mism_ok = omlx::v41::codecs::verify_ecf_engram_exact(
        w_fp8.data(), s8_valid.data(), packed_ok);
    assert(mism_ok == 0u);
}

// 3. Fuzz Engram Design B (16 KiB tANS12_2s, K in {74, 75, 76}, <= 4 B over-read bound)
void fuzz_engram_designb(const uint8_t* data, size_t size) {
    ByteCursor cur{data, size};
    static constexpr uint32_t kChoices[3] = {74u, 75u, 76u};
    const uint32_t k_rows = kChoices[cur.next_u8() % 3u];
    const uint32_t nrows = 1u + (cur.next_u8() % 80u); // tests single & multi-block + odd tail
    const uint8_t pat = cur.next_u8() & 3u;

    std::vector<uint8_t> w_fp8(size_t(nrows) * 256u);
    std::vector<uint8_t> s8(size_t(nrows) * 8u);
    for (size_t i = 0; i < w_fp8.size(); ++i) {
        if (pat == 0u) w_fp8[i] = 0u;
        else if (pat == 1u) w_fp8[i] = uint8_t((cur.next_u8() & 0x0Fu) | ((cur.next_u8() & 1u) << 7));
        else {
            const uint8_t b = cur.next_u8();
            w_fp8[i] = (b == 0x7Fu || b == 0xFFu) ? 0x7Eu : b;
        }
    }
    for (size_t i = 0; i < s8.size(); ++i) {
        if (pat == 0u) s8[i] = 127u;
        else if (pat == 1u) s8[i] = (i & 1u) ? 119u : 120u;
        else {
            const uint8_t raw = cur.next_u8();
            s8[i] = (raw == 255u) ? 254u : raw;
        }
    }

    std::string err;
    auto packed = omlx::v41::codecs::pack_designb_engram_rows(
        w_fp8.data(), s8.data(), nrows, k_rows, nullptr, &err);
    assert(err.empty());
    uint32_t max_overread = 0u;
    const size_t mism = omlx::v41::codecs::verify_designb_engram_exact(
        w_fp8.data(), s8.data(), packed, &max_overread);
    assert(mism == 0u);
    assert(max_overread <= kDesignBIntraGuard);
}

// 4. Fuzz MoE C4 / B2 / BaseNt / BaseRow2Bit across b2_base boundaries & escape storms
void fuzz_moe_c4_b2(const uint8_t* data, size_t size, uint8_t forced_b2_base, bool use_forced) {
    static constexpr uint8_t kBases[8] = {0u, 1u, 2u, 119u, 120u, 249u, 250u, 255u};
    ByteCursor cur{data, size};
    const uint32_t E = 1u;
    const uint8_t b2_base = use_forced ? forced_b2_base : kBases[cur.next_u8() & 7u];
    const uint8_t mode_sel = cur.next_u8() % 4u;
    const uint8_t sc_pat = cur.next_u8() & 3u;

    constexpr size_t kW13WBytes = size_t(kMoeInter) * (kDim / 2u);
    constexpr size_t kW13ScBytes = size_t(kMoeInter) * (kDim / 32u);
    constexpr size_t kW2WBytes = size_t(kDim) * (kMoeInter / 2u);
    constexpr size_t kW2ScBytes = size_t(kDim) * (kMoeInter / 32u);

    std::vector<uint8_t> w2(kW2WBytes), s2(kW2ScBytes);
    for (size_t i = 0; i < w2.size(); ++i) {
        w2[i] = (sc_pat == 0u) ? 0u : static_cast<uint8_t>((i * 37u + cur.next_u8()) & 0xFFu);
    }
    for (size_t i = 0; i < s2.size(); ++i) {
        if (sc_pat == 0u) {
            s2[i] = 127u; // ce == 127 edge!
        } else if (sc_pat == 1u) {
            s2[i] = static_cast<uint8_t>(119u + (i & 3u)); // in-range B2 {119..122}
        } else if (sc_pat == 2u) {
            s2[i] = (i % 17u == 0u) ? 254u : ((i % 11u == 0u) ? 0u : uint8_t(119u + (i & 3u)));
        } else {
            const uint8_t r = cur.next_u8();
            s2[i] = (r == 255u) ? 254u : r;
        }
    }

    // W2 B2 / BaseNt / BaseRow2Bit round-trip
    // Fail-closed invariant: b2_base outside [2..249] MUST throw std::invalid_argument for B2 modes!
    const bool b2_base_valid = (b2_base >= kP3B2MinExpBase && b2_base <= kP3B2MaxExpBase);
    std::vector<uint32_t> tiles_w2(omlx::v41::moe::w2_b2_packed_bytes(E) / 4u);
    std::vector<uint8_t> csr_w2, base_tbl_w2;
    std::vector<uint8_t> out_w2(kW2WBytes), out_s2(kW2ScBytes);
    if (mode_sel == 0u) {
        if (!b2_base_valid) {
            bool threw = false;
            try {
                (void)omlx::v41::moe::pack_w2_b2(E, w2.data(), s2.data(), tiles_w2.data(), csr_w2, 1u, b2_base);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            assert(threw && "pack_w2_b2 must reject b2_base outside [2..249]");
        } else {
            (void)omlx::v41::moe::pack_w2_b2(E, w2.data(), s2.data(), tiles_w2.data(), csr_w2, 1u, b2_base);
            omlx::v41::moe::unpack_w2_b2(E, tiles_w2.data(), csr_w2.data(), out_w2.data(), out_s2.data(), b2_base);
            assert(out_w2 == w2);
            assert(out_s2 == s2);
        }
    } else if (mode_sel == 1u || mode_sel == 2u) {
        const uint8_t bm = (mode_sel == 1u) ? kMoeScaleB2BaseNt : kMoeScaleB2BaseRow2Bit;
        if (!b2_base_valid) {
            bool threw = false;
            try {
                (void)omlx::v41::moe::pack_w2_b2_with_base_tbl(
                    E, w2.data(), s2.data(), bm, tiles_w2.data(), csr_w2, base_tbl_w2, 1u, b2_base);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            assert(threw && "pack_w2_b2_with_base_tbl must reject b2_base outside [2..249]");
        } else {
            (void)omlx::v41::moe::pack_w2_b2_with_base_tbl(
                E, w2.data(), s2.data(), bm, tiles_w2.data(), csr_w2, base_tbl_w2, 1u, b2_base);
            omlx::v41::moe::unpack_w2_b2_with_base_tbl(
                E, tiles_w2.data(), csr_w2.data(), bm, base_tbl_w2.data(), out_w2.data(), out_s2.data(), b2_base);
            assert(out_w2 == w2);
            assert(out_s2 == s2);
        }
    } else {
        // C4 lossless round-trip when all scales in [113..128]
        std::vector<uint8_t> s2_c4(kW2ScBytes);
        for (size_t i = 0; i < s2_c4.size(); ++i) s2_c4[i] = uint8_t(113u + (i & 15u));
        std::vector<uint32_t> tiles_c4(omlx::v41::moe::w2_c4_packed_bytes(E) / 4u);
        const uint64_t oor = omlx::v41::moe::pack_w2_c4(E, w2.data(), s2_c4.data(), tiles_c4.data(), 113u, 1u);
        assert(oor == 0u);
        omlx::v41::moe::unpack_w2_c4(E, tiles_c4.data(), out_w2.data(), out_s2.data(), 113u);
        assert(out_w2 == w2);
        assert(out_s2 == s2_c4);
    }

    // W13 B2 smoke (only on smoke/first mode to stay super fast)
    if (use_forced && (b2_base == 119u || b2_base == 2u || b2_base == 249u)) {
        std::vector<uint8_t> w1(kW13WBytes, 0x24u), w3(kW13WBytes, 0x61u);
        std::vector<uint8_t> s1(kW13ScBytes, b2_base), s3(kW13ScBytes, static_cast<uint8_t>(std::min(254, int(b2_base) + 2)));
        // Sprinkle extreme outlier escapes
        s1[0] = 0u;
        s1[17] = 127u;
        s1[kW13ScBytes - 1u] = 254u;
        s3[0] = 254u;
        s3[33] = 127u;
        std::vector<uint32_t> tiles_w13(omlx::v41::moe::w13_b2_packed_bytes(E) / 4u);
        std::vector<uint8_t> csr_w13;
        const uint64_t esc = omlx::v41::moe::pack_w13_b2(
            E, w1.data(), s1.data(), w3.data(), s3.data(), tiles_w13.data(), csr_w13, 1u, b2_base);
        assert(esc > 0u);
        std::vector<uint8_t> ow1(kW13WBytes), ow3(kW13WBytes), os1(kW13ScBytes), os3(kW13ScBytes);
        omlx::v41::moe::unpack_w13_b2(
            E, tiles_w13.data(), csr_w13.data(), ow1.data(), os1.data(), ow3.data(), os3.data(), b2_base);
        assert(ow1 == w1 && ow3 == w3);
        assert(os1 == s1 && os3 == s3);
    }
}

// 5. Fuzz DSpark packers (Q4 g32, MXFP4 g32, int4b g128, Q3 g64, Q8 g64, wo_a 2D MXFP8 exact)
void fuzz_dspark_packers(const uint8_t* data, size_t size) {
    ByteCursor cur{data, size};
    const uint32_t N = 32u;
    const uint32_t K = 128u;
    const uint8_t pat = cur.next_u8() & 3u;
    std::vector<uint16_t> w_bf16(size_t(N) * K);
    std::vector<float> w_f32(size_t(N) * K);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        if (pat == 0u) {
            w_bf16[i] = 0u;
        } else if (pat == 1u) {
            w_bf16[i] = (i & 1u) ? 0x8000u : 0x0000u; // -0.0 / +0.0
        } else if (pat == 2u) {
            w_bf16[i] = make_edge_bf16(cur.next_u8());
        } else {
            // Finite BF16 values around [-1, 1]
            const int8_t q = static_cast<int8_t>(cur.next_u8());
            w_bf16[i] = omlx::v41::dspark::f32_to_bf16_rne(static_cast<float>(q) / 128.0f);
        }
        w_f32[i] = omlx::v41::dspark::bf16_bits_to_f32(w_bf16[i]);
    }

    auto q4 = omlx::v41::dspark::pack_q4_affine_g32(w_bf16.data(), N, K, 1u);
    assert(q4.q4_w.size() == size_t(N) * (K / 2u));
    std::vector<float> dq(K, 0.0f);
    omlx::v41::dspark::dequant_q4_affine_g32_row(q4, 0u, dq.data());

    auto mx4 = omlx::v41::dspark::pack_mxfp4_g32(w_bf16.data(), N, K, 1u);
    assert(mx4.fp4_w.size() == size_t(N) * (K / 2u));
    assert(mx4.scales_ue8m0.size() == size_t(N) * (K / 32u));

    auto i4b = omlx::v41::dspark::pack_int4b_g128(w_bf16.data(), N, K, 1u);
    assert(i4b.q4_w.size() == size_t(N) * (K / 2u));

    auto q8 = omlx::v41::dspark::pack_q8_affine_g64_markov(w_bf16.data(), N, K, 1u);
    assert(q8.q8_w.size() == size_t(N) * K);

    uint64_t sat = 0u;
    auto q3 = omlx::v41::dspark::pack_q3_g64_aff_u8_e4m3_optclip(
        w_f32.data(), N, K, 1024.0f, 1u, &sat);
    assert(q3.q3_w.size() == size_t(N) * (K / 64u) * 6u);

    omlx::v41::dspark::DsparkWoaMxfp82DPacked woa;
    const bool exact = omlx::v41::dspark::pack_bf16_woa_to_2d_mxfp8_exact(
        w_bf16.data(), N, K, woa, 1u);
    if (pat == 0u || pat == 1u) {
        assert(exact && woa.verified_exact);
    } else if (!exact) {
        assert(woa.fp8_w.empty() && woa.s2d.empty());
    }
}

void run_fuzz_input(const uint8_t* data, size_t size) {
    if (size < 4u) return;
    const uint8_t target = data[0] % 5u;
    switch (target) {
        case 0u: fuzz_splitzip12(data + 1, size - 1); break;
        case 1u: fuzz_ecf4_scalar_vs_neon(data + 1, size - 1); break;
        case 2u: fuzz_engram_designb(data + 1, size - 1); break;
        case 3u: fuzz_moe_c4_b2(data + 1, size - 1, 119u, false); break;
        case 4u: fuzz_dspark_packers(data + 1, size - 1); break;
    }
}

void fill_deterministic(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < buf.size(); ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        buf[i] = static_cast<uint8_t>((s * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

} // namespace

#ifdef USE_LIBFUZZER
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    run_fuzz_input(data, size);
    return 0;
}
#else
int main(int argc, char** argv) {
    const bool smoke = (argc < 2) || (std::strcmp(argv[1], "--smoke") == 0);
    const uint32_t iters = smoke ? 120u : 500u;

    std::vector<uint8_t> buf(4096u);
    // Directed boundary sweeps for b2_base in {0, 1, 2, 119, 120, 249, 250, 255}
    static constexpr uint8_t kBoundaryBases[8] = {0u, 1u, 2u, 119u, 120u, 249u, 250u, 255u};
    for (uint8_t base : kBoundaryBases) {
        fill_deterministic(buf, 0xBEEF0000ULL + base);
        fuzz_moe_c4_b2(buf.data(), buf.size(), base, true);
    }
    std::printf("[PASS] fuzz_moe_c4_b2 directed b2_base boundaries {0,1,2,119,120,249,250,255}\n");

    // Directed edge runs for every codec
    for (uint32_t t = 0; t < 5u; ++t) {
        for (uint32_t pat = 0; pat < 4u; ++pat) {
            fill_deterministic(buf, 0xCAFE0000ULL + t * 17u + pat);
            buf[0] = static_cast<uint8_t>(t);
            buf[1] = static_cast<uint8_t>(pat);
            buf[4] = static_cast<uint8_t>(pat);
            run_fuzz_input(buf.data(), buf.size());
        }
    }

    // Randomized deterministic sweep
    for (uint32_t i = 0; i < iters; ++i) {
        fill_deterministic(buf, 0x12345678ULL + i);
        run_fuzz_input(buf.data(), buf.size());
    }

    std::printf("FUZZ_CODECS_ROUNDTRIP_SMOKE_PASS iters=%u boundary_bases=8\n", iters);
    return 0;
}
#endif
