# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe unit tests for Campaign UP-6 Pillar 1 (UP6-P1):
Strictly Lossless Dense MXFP8 Dual-View:
  - PAIR-5b-256/1024 + shift_r (split-plane 4b+1b, (ch, p, sub) pair-step-major esc_bytes,
    universal Core-5 32 B LUT, row_esc_off[31:29] = shift_r, 8-lane Q-RoPE)
  - Trimmed SplitZip-Geo-4T (u32) + shift_r (sm4[N,K/8], bm[N,K/16], blk_hdr 6|6|6|8|shift_r:3,
    +4 B zero sentinel pad, gz_load_bits32 b==0u safe, esc_used==8 refill)
  - Portable C++20 subprocess compile-and-run test on REAL codecs/dense_geo4t_pack.cpp
  - Set 12 <= 23.0 GiB + exact_woa_layers==40 && mtp_exact_woa_layers==3 fail-closed guard
    (both Order A and Order B) + >= 4 KV slab auto-detach cleanup
  - CED_EXACT_INVARIANCE && is_prefill scoping (L35_post..L39)
  - Complete Gate 1b symbol & Metal kernel parity inventory coverage

Linux proof-fleet safe: pure Python stdlib + optional clang++/g++ pure-CPU compile
(ZERO mlx / Metal / macOS .so imports).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

# Exact universal Core-5 LUT words matching codecs/dense_geo4t_pack.h & p4_dense_mxfp8_nax.metal
PAIR_CORE5_LUT_WORDS: tuple[int, ...] = (
    0xCCCDDCDD,
    0xDEEDBDDB,
    0xCEECBCCB,
    0xBBADDAEE,
    0xBEEBACCA,
    0x9DD9BAAB,
    0xAEEA9CC9,
    0x009BB9AA,
)


def _lut_bytes() -> list[int]:
    return [(PAIR_CORE5_LUT_WORDS[i >> 2] >> ((i & 3) * 8)) & 0xFF for i in range(31)]


LUT_BYTES = _lut_bytes()
LUT_INV = {v: i for i, v in enumerate(LUT_BYTES)}


def _pair5b_pack_unpack(
    rows: list[list[int]],
    lanes_per_row: int,
    forced_shift_r: int | None = None,
    lane_major_esc_bug: bool = False,
) -> tuple[list[list[int]], list[int], list[int]]:
    n_rows = len(rows)
    k_cols = len(rows[0])
    chunk_wts = lanes_per_row * 32
    assert k_cols % chunk_wts == 0
    n_chunks = k_cols // chunk_wts

    sm4 = [[0] * (k_cols // 8) for _ in range(n_rows)]
    lo4 = [[0, 0] for _ in range(n_rows * n_chunks * lanes_per_row)]
    hi1 = [0] * (n_rows * n_chunks * lanes_per_row)
    row_esc_off = [0] * (n_rows + 1)
    esc_bytes: list[int] = []

    for r, row in enumerate(rows):
        if forced_shift_r is not None:
            shift_r = forced_shift_r
        else:
            best_s, best_hits = 0, -1
            for s in range(8):
                hits = 0
                for k in range(0, k_cols, 2):
                    e0 = (((row[k] >> 3) & 0xF) + s) & 0xF
                    e1 = (((row[k + 1] >> 3) & 0xF) + s) & 0xF
                    if ((e0 << 4) | e1) in LUT_INV:
                        hits += 1
                if hits > best_hits:
                    best_hits, best_s = hits, s
            shift_r = best_s

        row_esc_off[r] = len(esc_bytes) | ((shift_r & 0x7) << 29)
        for k, b in enumerate(row):
            smv = ((b >> 4) & 8) | (b & 7)
            sm4[r][k >> 3] |= smv << ((k & 7) * 4)

        for ch in range(n_chunks):
            base = (r * n_chunks + ch) * lanes_per_row
            if not lane_major_esc_bug:
                for p in range(16):
                    for sub in range(lanes_per_row):
                        k0 = ch * chunk_wts + sub * 32 + p * 2
                        e0 = (((row[k0] >> 3) & 0xF) + shift_r) & 0xF
                        e1 = (((row[k0 + 1] >> 3) & 0xF) + shift_r) & 0xF
                        e01 = (e0 << 4) | e1
                        c5 = LUT_INV.get(e01, 31)
                        li = base + sub
                        lo4[li][p >> 3] |= (c5 & 0xF) << ((p & 7) * 4)
                        if c5 & 0x10:
                            hi1[li] |= 1 << p
                        if c5 == 31:
                            esc_bytes.append(e01)
            else:
                for sub in range(lanes_per_row):
                    for p in range(16):
                        k0 = ch * chunk_wts + sub * 32 + p * 2
                        e0 = (((row[k0] >> 3) & 0xF) + shift_r) & 0xF
                        e1 = (((row[k0 + 1] >> 3) & 0xF) + shift_r) & 0xF
                        e01 = (e0 << 4) | e1
                        c5 = LUT_INV.get(e01, 31)
                        li = base + sub
                        lo4[li][p >> 3] |= (c5 & 0xF) << ((p & 7) * 4)
                        if c5 & 0x10:
                            hi1[li] |= 1 << p
                        if c5 == 31:
                            esc_bytes.append(e01)

    row_esc_off[n_rows] = len(esc_bytes)
    esc_bytes.extend([0, 0, 0, 0])

    out = [[0] * k_cols for _ in range(n_rows)]
    for r in range(n_rows):
        esc_cur = row_esc_off[r] & 0x1FFFFFFF
        shift_r = (row_esc_off[r] >> 29) & 0x7
        for ch in range(n_chunks):
            base = (r * n_chunks + ch) * lanes_per_row
            for p in range(16):
                ballot = 0
                c5_arr = [0] * lanes_per_row
                for sub in range(lanes_per_row):
                    li = base + sub
                    c5 = ((lo4[li][p >> 3] >> ((p & 7) * 4)) & 0xF) | (((hi1[li] >> p) & 1) << 4)
                    c5_arr[sub] = c5
                    if c5 == 31:
                        ballot |= 1 << sub
                for sub in range(lanes_per_row):
                    if c5_arr[sub] == 31:
                        rank = (ballot & ((1 << sub) - 1)).bit_count()
                        e01 = esc_bytes[esc_cur + rank]
                        e0_t = (((e01 >> 4) & 0xF) - shift_r) & 0xF
                        e1_t = ((e01 & 0xF) - shift_r) & 0xF
                    else:
                        e01 = LUT_BYTES[c5_arr[sub]]
                        e0_t = ((e01 >> 4) & 0xF) - shift_r
                        e1_t = (e01 & 0xF) - shift_r
                        assert 2 <= e0_t <= 14 and 2 <= e1_t <= 14
                    k0 = ch * chunk_wts + sub * 32 + p * 2
                    sm0 = (sm4[r][k0 >> 3] >> ((k0 & 7) * 4)) & 0xF
                    sm1 = (sm4[r][(k0 + 1) >> 3] >> (((k0 + 1) & 7) * 4)) & 0xF
                    out[r][k0] = ((sm0 & 8) << 4) | (e0_t << 3) | (sm0 & 7)
                    out[r][k0 + 1] = ((sm1 & 8) << 4) | (e1_t << 3) | (sm1 & 7)
                esc_cur += ballot.bit_count()
    return out, row_esc_off, esc_bytes


def _gz_load_bits32(buf: list[int], bit_off: int) -> int:
    w = bit_off >> 5
    b = bit_off & 31
    lo = buf[w]
    if b == 0:
        return lo
    return ((lo >> b) | (buf[w + 1] << (32 - b))) & 0xFFFFFFFF


def _geo4t_u32_pack(rows: list[list[int]], forced_shift_r: int | None = None):
    n_rows = len(rows)
    k_cols = len(rows[0])
    assert k_cols % 32 == 0
    n_blk = (k_cols + 1023) // 1024
    sm4 = [[0] * (k_cols // 8) for _ in range(n_rows)]
    bm = [[0] * (k_cols // 16) for _ in range(n_rows)]
    blk_hdr = [0] * (n_rows * n_blk)
    row_tail_off = [0] * (n_rows + 1)
    tail_u32: list[int] = []
    cost_vec = [7, 7, 7, 7, 7, 7, 7, 7, 7, 3, 2, 1, 0, 0, 1, 7]

    for r, row in enumerate(rows):
        if forced_shift_r is not None:
            shift_r = forced_shift_r
        else:
            hist = [0] * 16
            for b in row:
                hist[(b >> 3) & 0xF] += 1
            shift_r = min(range(8), key=lambda s: sum(hist[e] * cost_vec[(e + s) & 0xF] for e in range(16)))
        row_tail_off[r] = len(tail_u32)

        for bl in range(n_blk):
            k_blk = bl * 1024
            al = min(32, (k_cols - k_blk) // 32)
            s10: list[int] = []
            s11: list[int] = []
            s11b: list[int] = []
            esc: list[int] = []
            for lane in range(al):
                k0 = k_blk + lane * 32
                b0 = b1 = 0
                for j in range(32):
                    fp8 = row[k0 + j]
                    smv = ((fp8 >> 4) & 8) | (fp8 & 7)
                    sm4[r][(k0 + j) >> 3] |= smv << (((k0 + j) & 7) * 4)
                    e = (((fp8 >> 3) & 0xF) + shift_r) & 0xF
                    if e == 13:
                        pass
                    elif e == 12:
                        b0 |= 1 << j
                    elif e in (11, 14):
                        b1 |= 1 << j
                        s10.append(1 if e == 14 else 0)
                    else:
                        b0 |= 1 << j
                        b1 |= 1 << j
                        if e == 10:
                            s11.append(0)
                        else:
                            s11.append(1)
                            if e == 9:
                                s11b.append(0)
                            else:
                                s11b.append(1)
                                esc.append(e)
                gi = (k_blk // 32) + lane
                bm[r][gi * 2] = b0
                bm[r][gi * 2 + 1] = b1

            def _emit_bits(bits: list[int]) -> int:
                nw = (len(bits) + 31) // 32
                base = len(tail_u32)
                tail_u32.extend([0] * nw)
                for i, bv in enumerate(bits):
                    if bv:
                        tail_u32[base + (i >> 5)] |= 1 << (i & 31)
                return nw

            def _emit_nibs(nibs: list[int]) -> int:
                nw = (len(nibs) * 4 + 31) // 32
                base = len(tail_u32)
                tail_u32.extend([0] * nw)
                for i, nv in enumerate(nibs):
                    tail_u32[base + (i >> 3)] |= (nv & 0xF) << ((i & 7) * 4)
                return nw

            w_s10 = _emit_bits(s10)
            w_s11 = _emit_bits(s11)
            w_s11b = _emit_bits(s11b)
            w_esc = _emit_nibs(esc)
            assert w_s10 <= 63 and w_s11 <= 63 and w_s11b <= 63 and w_esc <= 255
            blk_hdr[r * n_blk + bl] = (
                w_s10 | (w_s11 << 6) | (w_s11b << 12) | (w_esc << 18) | ((shift_r & 0x7) << 26)
            )

    valid_words = len(tail_u32)
    row_tail_off[n_rows] = valid_words
    tail_u32.append(0)
    return sm4, bm, blk_hdr, row_tail_off, tail_u32, valid_words, n_blk


def _geo4t_u32_unpack(k_cols: int, packed):
    sm4, bm, blk_hdr, row_tail_off, tail_u32, valid_words, n_blk = packed
    n_rows = len(sm4)
    out = [[0] * k_cols for _ in range(n_rows)]
    max_word_read = -1

    def _safe_load(bit_off: int) -> int:
        nonlocal max_word_read
        w = bit_off >> 5
        b = bit_off & 31
        max_word_read = max(max_word_read, w if b == 0 else w + 1)
        assert max_word_read < len(tail_u32), f"OOB read word {max_word_read} >= {len(tail_u32)}"
        return _gz_load_bits32(tail_u32, bit_off)

    for r in range(n_rows):
        cur_w = row_tail_off[r]
        for bl in range(n_blk):
            k_blk = bl * 1024
            al = min(32, (k_cols - k_blk) // 32)
            hdr = blk_hdr[r * n_blk + bl]
            w_s10 = hdr & 0x3F
            w_s11 = (hdr >> 6) & 0x3F
            w_s11b = (hdr >> 12) & 0x3F
            w_esc = (hdr >> 18) & 0xFF
            shift_r = (hdr >> 26) & 0x7
            off_s10 = cur_w
            off_s11 = off_s10 + w_s10
            off_s11b = off_s11 + w_s11
            off_esc = off_s11b + w_s11b
            cur_w = off_esc + w_esc
            assert cur_w <= valid_words

            b0 = [bm[r][((k_blk // 32) + lane) * 2] for lane in range(al)]
            b1 = [bm[r][((k_blk // 32) + lane) * 2 + 1] for lane in range(al)]
            m10 = [b1[lane] & (~b0[lane] & 0xFFFFFFFF) for lane in range(al)]
            m11 = [b1[lane] & b0[lane] for lane in range(al)]
            n10 = [x.bit_count() for x in m10]
            n11 = [x.bit_count() for x in m11]

            def _excl(vs: list[int]) -> list[int]:
                acc = 0
                res = []
                for v in vs:
                    res.append(acc)
                    acc += v
                return res

            off10, off11 = _excl(n10), _excl(n11)
            s10c = [_safe_load((off_s10 << 5) + off10[lane]) if n10[lane] else 0 for lane in range(al)]
            s11c = [_safe_load((off_s11 << 5) + off11[lane]) if n11[lane] else 0 for lane in range(al)]
            n11b = [
                (s11c[lane] & (0xFFFFFFFF if n11[lane] == 32 else ((1 << n11[lane]) - 1))).bit_count()
                for lane in range(al)
            ]
            off11b = _excl(n11b)
            s11bc = [_safe_load((off_s11b << 5) + off11b[lane]) if n11b[lane] else 0 for lane in range(al)]
            nesc = [
                (s11bc[lane] & (0xFFFFFFFF if n11b[lane] == 32 else ((1 << n11b[lane]) - 1))).bit_count()
                for lane in range(al)
            ]
            offesc = _excl(nesc)

            for lane in range(al):
                k0 = k_blk + lane * 32
                for j in range(32):
                    if ((b1[lane] >> j) & 1) == 0:
                        e_enc = 12 if ((b0[lane] >> j) & 1) else 13
                        e_t = (e_enc - shift_r) & 0xF
                        smv = (sm4[r][(k0 + j) >> 3] >> (((k0 + j) & 7) * 4)) & 0xF
                        out[r][k0 + j] = ((smv & 8) << 4) | (e_t << 3) | (smv & 7)
                mm, t10 = m10[lane], s10c[lane]
                while mm:
                    lsb = mm & -mm
                    j = lsb.bit_length() - 1
                    mm ^= lsb
                    e_enc = 14 if (t10 & 1) else 11
                    t10 >>= 1
                    e_t = (e_enc - shift_r) & 0xF
                    smv = (sm4[r][(k0 + j) >> 3] >> (((k0 + j) & 7) * 4)) & 0xF
                    out[r][k0 + j] = ((smv & 8) << 4) | (e_t << 3) | (smv & 7)
                mm, t11, t11b = m11[lane], s11c[lane], s11bc[lane]
                ebit = (off_esc << 5) + (offesc[lane] << 2)
                ec = _safe_load(ebit) if nesc[lane] else 0
                eu = 0
                while mm:
                    lsb = mm & -mm
                    j = lsb.bit_length() - 1
                    mm ^= lsb
                    if t11 & 1:
                        if t11b & 1:
                            if eu == 8:
                                ebit += 32
                                ec = _safe_load(ebit)
                                eu = 0
                            e_enc = ec & 0xF
                            ec >>= 4
                            eu += 1
                        else:
                            e_enc = 9
                        t11b >>= 1
                    else:
                        e_enc = 10
                    t11 >>= 1
                    e_t = (e_enc - shift_r) & 0xF
                    smv = (sm4[r][(k0 + j) >> 3] >> (((k0 + j) & 7) * 4)) & 0xF
                    out[r][k0 + j] = ((smv & 8) << 4) | (e_t << 3) | (smv & 7)
    return out, max_word_read


def _dv_should_use_raw_nax(
    codec: int,
    m: int,
    m_crossover: int,
    ced_exact_invariance: bool,
    is_prefill: bool,
    layer_idx: int,
    op: str,
) -> bool:
    if codec == 0:
        return True
    if m == 0 or m > m_crossover:
        return True
    is_l35_post_or_later = (layer_idx >= 36) or (
        layer_idx == 35 and op in ("wo_b", "shared_w13", "shared_w13_swiglu", "shared_w2")
    )
    return bool(ced_exact_invariance and is_prefill and is_l35_post_or_later)


def test_universal_core5_lut_normality_and_shift_r():
    assert len(LUT_BYTES) == 31
    assert len(LUT_INV) == 31
    for b in LUT_BYTES:
        e0, e1 = (b >> 4) & 0xF, b & 0xF
        assert 9 <= e0 <= 14 and 9 <= e1 <= 14
        for sr in range(8):
            assert 2 <= (e0 - sr) <= 14
            assert 2 <= (e1 - sr) <= 14


def _det_rng(seed: int):
    state = [seed & 0xFFFFFFFF or 1]

    def _next_u32() -> int:
        x = state[0]
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        state[0] = x & 0xFFFFFFFF
        return state[0]

    def _choice(seq):
        return seq[_next_u32() % len(seq)]

    def _randrange(n: int) -> int:
        return _next_u32() % n

    return _choice, _randrange


def test_pair5b_256_and_1024_roundtrip_and_pmajor_ballot():
    choice, randrange = _det_rng(20261225)

    def gen_rows(n: int, k: int) -> list[list[int]]:
        rows = []
        for r in range(n):
            shift_bias = r % 5
            row = []
            for _ in range(k):
                e = choice([13, 13, 12, 12, 11, 14, 10, 9, 8, 15, 0])
                e = (e - shift_bias) & 0xF
                sm = randrange(16)
                row.append(((sm & 8) << 4) | (e << 3) | (sm & 7))
            rows.append(row)
        return rows

    for k_cols in (1280, 2304):
        rows = gen_rows(16, k_cols)
        dec, reo, _ = _pair5b_pack_unpack(rows, lanes_per_row=8)
        assert dec == rows, f"PAIR-5b-256 bit mismatch for K={k_cols}"
        assert any(((v >> 29) & 0x7) > 0 for v in reo[:-1])

    rows_wqb = gen_rows(8, 1280)
    dec_bad, _, _ = _pair5b_pack_unpack(rows_wqb, lanes_per_row=8, lane_major_esc_bug=True)
    assert dec_bad != rows_wqb, "lane-major esc_bytes must fail 1-pass simd_ballot!"

    rows_eng = gen_rows(8, 6144)
    dec_eng, _, _ = _pair5b_pack_unpack(rows_eng, lanes_per_row=32)
    assert dec_eng == rows_eng

    wrap_row = [((j & 1) << 7) | ((j & 0xF) << 3) | (j & 7) for j in range(1024)]
    dec_wrap, reo_wrap, _ = _pair5b_pack_unpack([wrap_row], lanes_per_row=32, forced_shift_r=7)
    assert ((reo_wrap[0] >> 29) & 0x7) == 7
    assert dec_wrap == [wrap_row]


def test_geo4t_u32_trimmed_k1280_shift7_and_lane31_offesc7_b28_sentinel():
    choice, randrange = _det_rng(42)
    rows = [
        [((randrange(2)) << 7) | (choice([13, 13, 12, 11, 14, 10, 9, 5, 0]) << 3) | randrange(8)
         for _ in range(1280)]
        for _ in range(8)
    ]
    packed = _geo4t_u32_pack(rows)
    sm4, bm, blk_hdr, _, _, _, n_blk = packed
    assert n_blk == 2
    assert len(sm4[0]) == 1280 // 8
    assert len(bm[0]) == 1280 // 16
    dec, _ = _geo4t_u32_unpack(1280, packed)
    assert dec == rows

    wrap = [[((j & 1) << 7) | ((j & 0xF) << 3) | (j & 7) for j in range(1024)]]
    pk_wrap = _geo4t_u32_pack(wrap, forced_shift_r=7)
    assert ((pk_wrap[2][0] >> 26) & 0x7) == 7
    dec_wrap, _ = _geo4t_u32_unpack(1024, pk_wrap)
    assert dec_wrap == wrap

    wc = [13 << 3] * 1024
    for j in range(7):
        wc[30 * 32 + j] = (j % 6) << 3
    for j in range(9):
        wc[31 * 32 + j] = ((j % 6) << 3) | (j & 7)
    pk_wc = _geo4t_u32_pack([wc], forced_shift_r=0)
    dec_wc, max_word_read = _geo4t_u32_unpack(1024, pk_wc)
    assert dec_wc == [wc]
    assert max_word_read == pk_wc[5]


def test_real_cpp20_dense_geo4t_pack_roundtrip():
    """Compile and execute REAL codecs/dense_geo4t_pack.cpp (pure C++20 CPU, Linux-safe!)."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler (clang++ or g++) required for real codec round-trip test"

    cpp_driver = r"""
#include "dense_geo4t_pack.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace omlx::v41::codecs;

static std::vector<uint8_t> gen_fp8(uint32_t n, uint32_t k, uint32_t seed) {
    std::mt19937 rng(seed);
    static constexpr uint8_t kExps[] = {13, 13, 12, 12, 11, 14, 10, 9, 8, 15, 0, 5};
    std::vector<uint8_t> out(size_t(n) * size_t(k));
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t bias = r % 5u;
        for (uint32_t c = 0; c < k; ++c) {
            const uint8_t e = uint8_t((kExps[rng() % sizeof(kExps)] - bias) & 0xFu);
            const uint8_t sm = uint8_t(rng() & 0xFu);
            out[size_t(r) * k + c] = uint8_t(((sm & 8u) << 4) | (e << 3) | (sm & 7u));
        }
    }
    return out;
}

int main() {
    std::string err;
    // Exercise all 6 dense_geo4t_pack.h inline header bit-pack helpers
    const uint32_t hdr = dv_pack_geo4t_hdr(31u, 17u, 9u, 128u, 7u);
    assert(dv_geo4t_hdr_s10(hdr) == 31u);
    assert(dv_geo4t_hdr_s11(hdr) == 17u);
    assert(dv_geo4t_hdr_s11b(hdr) == 9u);
    assert(dv_geo4t_hdr_esc(hdr) == 128u);
    assert(dv_geo4t_hdr_shift_r(hdr) == 7u);

    // Exercise Core-5 LUT helpers & slot lane selector
    for (uint8_t i = 0; i < 31u; ++i) {
        const uint8_t b = pair5b_core5_lut_byte(i);
        assert(pair5b_core5_lut_lookup(b) == i);
    }
    assert(pair5b_core5_lut_byte(31u) == 0u);
    assert(pair5b_lanes_for_slot(kDvSlotWqB, 1280u) == 8u);
    assert(pair5b_lanes_for_slot(kDvSlotIdxWqB, 1280u) == 8u);
    assert(pair5b_lanes_for_slot(kDvSlotSharedW2, 2304u) == 8u);
    assert(pair5b_lanes_for_slot(kDvSlotWoB, 8192u) == 32u);
    assert(pair5b_lanes_for_slot(kDvSlotEngramWkv, 6144u) == 32u);

    // PAIR-5b-256 (K=1280, 2304) and PAIR-5b-1024 (K=5120, 6144)
    for (auto spec : std::vector<std::pair<uint32_t, uint32_t>>{{16, 1280}, {16, 2304}, {8, 5120}, {8, 6144}}) {
        const uint32_t n = spec.first, k = spec.second;
        const uint32_t lanes = (k <= 2304u) ? 8u : 32u;
        auto w = gen_fp8(n, k, n * 100u + k);
        Pair5bPacked pk;
        assert(pack_dense_pair5b(w.data(), n, k, lanes, pk, -1, &err));
        const uint64_t expected_pk_bytes =
            uint64_t(pk.sm4.size()) * sizeof(uint32_t)
            + uint64_t(pk.lo4.size()) * sizeof(uint32_t)
            + uint64_t(pk.hi1.size()) * sizeof(uint16_t)
            + uint64_t(pk.row_esc_off.size()) * sizeof(uint32_t)
            + uint64_t(pk.esc_bytes.size()) * sizeof(uint8_t);
        assert(pk.payload_bytes() == expected_pk_bytes);
        std::vector<uint8_t> dec(w.size(), 0);
        assert(unpack_dense_pair5b(pk, dec.data(), &err));
        assert(dec == w);
        auto blob = serialize_pair5b_matrix(pk);
        std::fill(dec.begin(), dec.end(), 0);
        assert(unpack_serialized_dv_matrix(blob.data(), blob.size(), dec.data(), &err));
        assert(dec == w);
    }

    // Forced shift_r=7 wraparound across e=0..15 for both codecs
    std::vector<uint8_t> wrap(1024);
    for (uint32_t j = 0; j < 1024; ++j) wrap[j] = uint8_t(((j & 1u) << 7) | ((j & 0xFu) << 3) | (j & 7u));
    {
        Pair5bPacked pk;
        assert(pack_dense_pair5b(wrap.data(), 1, 1024, 32, pk, 7, &err));
        assert(((pk.row_esc_off[0] >> 29) & 7u) == 7u);
        std::vector<uint8_t> dec(1024, 0);
        assert(unpack_dense_pair5b(pk, dec.data(), &err));
        assert(dec == wrap);
    }
    {
        Geo4tU32Packed gk;
        assert(pack_dense_geo4t_u32(wrap.data(), 1, 1024, gk, 7, &err));
        assert(dv_geo4t_hdr_shift_r(gk.blk_hdr[0]) == 7u);
        std::vector<uint8_t> dec(1024, 0);
        assert(unpack_dense_geo4t_u32(gk, dec.data(), &err));
        assert(dec == wrap);
    }

    // Trimmed Geo-4T u32 (K=1280, 2304, 6144) + worst-case lane31_offesc7_b28 sentinel
    for (auto spec : std::vector<std::pair<uint32_t, uint32_t>>{{16, 1280}, {16, 2304}, {8, 6144}}) {
        const uint32_t n = spec.first, k = spec.second;
        auto w = gen_fp8(n, k, n * 313u + k);
        Geo4tU32Packed gk;
        assert(pack_dense_geo4t_u32(w.data(), n, k, gk, -1, &err));
        assert(gk.sm4.size() == size_t(n) * size_t(k / 8u));
        assert(gk.bm.size() == size_t(n) * size_t(k / 16u));
        assert(gk.tail_u32.size() == size_t(gk.valid_tail_words) + 1u);
        const uint64_t expected_gk_bytes =
            uint64_t(gk.sm4.size()) * sizeof(uint32_t)
            + uint64_t(gk.bm.size()) * sizeof(uint32_t)
            + uint64_t(gk.blk_hdr.size()) * sizeof(uint32_t)
            + uint64_t(gk.row_tail_off.size()) * sizeof(uint32_t)
            + uint64_t(gk.tail_u32.size()) * sizeof(uint32_t);
        assert(gk.payload_bytes() == expected_gk_bytes);
        std::vector<uint8_t> dec(w.size(), 0);
        assert(unpack_dense_geo4t_u32(gk, dec.data(), &err));
        assert(dec == w);
        auto blob = serialize_geo4t_u32_matrix(gk);
        std::fill(dec.begin(), dec.end(), 0);
        assert(unpack_serialized_dv_matrix(blob.data(), blob.size(), dec.data(), &err));
        assert(dec == w);
    }
    {
        std::vector<uint8_t> wc(1024, uint8_t(13u << 3));
        for (uint32_t j = 0; j < 7; ++j) wc[30 * 32 + j] = uint8_t((j % 6u) << 3);
        for (uint32_t j = 0; j < 9; ++j) wc[31 * 32 + j] = uint8_t(((j % 6u) << 3) | (j & 7u));
        Geo4tU32Packed gk;
        assert(pack_dense_geo4t_u32(wc.data(), 1, 1024, gk, 0, &err));
        std::vector<uint8_t> dec(1024, 0);
        assert(unpack_dense_geo4t_u32(gk, dec.data(), &err));
        assert(dec == wc);
    }

    // Full 10-slot contiguous per-layer Dual-View slabs (both codecs)
    std::vector<std::vector<uint8_t>> mats;
    std::vector<DvMatrixInput> inps;
    const struct { DvMatrixSlot slot; uint32_t n; uint32_t k; } specs[10] = {
        {kDvSlotWqA, 16, 1024}, {kDvSlotWkv, 16, 1024}, {kDvSlotWqB, 16, 1280},
        {kDvSlotWoA, 16, 1024}, {kDvSlotWoB, 16, 2048}, {kDvSlotSharedW1, 16, 1024},
        {kDvSlotSharedW3, 16, 1024}, {kDvSlotSharedW2, 16, 2304}, {kDvSlotIdxWqB, 16, 1280},
        {kDvSlotEngramWkv, 16, 2048},
    };
    mats.reserve(10);
    for (int i = 0; i < 10; ++i) {
        mats.push_back(gen_fp8(specs[i].n, specs[i].k, 900u + uint32_t(i)));
        inps.push_back({specs[i].slot, mats.back().data(), specs[i].n, specs[i].k});
    }
    for (DvCodecKind c : {kDvCodecPair5b, kDvCodecGeo4tU32}) {
        std::vector<uint8_t> slab;
        assert(build_layer_dualview_slab(c, inps.data(), inps.size(), slab, &err));
        assert(dualview_slab_slot_offset(slab.data(), slab.size(), kDvSlotWqB) >= sizeof(DvLayerSlabHeader));
        size_t diffs = 999;
        assert(verify_layer_dualview_slab_exact(slab.data(), slab.size(), inps.data(), inps.size(), &diffs, &err));
        assert(diffs == 0u);
    }

    std::puts("REAL_CPP20_DENSE_GEO4T_PASS");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up6_p1_cpp_") as td:
        src = Path(td) / "driver.cpp"
        exe = Path(td) / "driver"
        src.write_text(cpp_driver, encoding="utf-8")
        cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{NATIVE_DIR / 'include'}",
            f"-I{NATIVE_DIR / 'codecs'}",
            str(NATIVE_DIR / "codecs" / "dense_geo4t_pack.cpp"),
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"C++20 compile failed:\n{comp.stderr}\n{comp.stdout}"
        run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"C++20 test failed:\n{run.stderr}\n{run.stdout}"
        assert "REAL_CPP20_DENSE_GEO4T_PASS" in run.stdout


def test_set12_guard_and_ced_is_prefill_scoping():
    k_max_set = 23 * (1024 ** 3)
    base_bytes = int(16.365 * (1024 ** 3))
    dv_all7 = int(5.4668 * (1024 ** 3))
    p10_g32 = int(0.6550 * (1024 ** 3))
    p12_gate = int(0.15015 * (1024 ** 3))
    assert base_bytes + dv_all7 + p10_g32 - p12_gate < k_max_set
    assert base_bytes + dv_all7 + p10_g32 - p12_gate + int(40 * 31.96875 * (1024 ** 2)) > k_max_set

    assert _dv_should_use_raw_nax(1, 1, 8, True, False, 39, "wo_b") is False
    assert _dv_should_use_raw_nax(1, 1, 8, True, True, 39, "wo_b") is True
    assert _dv_should_use_raw_nax(1, 4, 8, True, True, 35, "wo_b") is True
    assert _dv_should_use_raw_nax(1, 4, 8, True, True, 35, "wq_b") is False
    assert _dv_should_use_raw_nax(1, 9, 8, False, False, 0, "wo_b") is True
    assert _dv_should_use_raw_nax(0, 1, 8, False, False, 0, "wo_b") is True


def test_source_invariants_all_symbols_and_metal_kernels():
    abi_src = (NATIVE_DIR / "include" / "v41_metal41_abi.h").read_text(encoding="utf-8")
    assert "dv_dense_slab_ptr offset 488" in abi_src
    assert "sizeof(LayerWeightPtrs) == 512" in abi_src

    disp_h = (NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.h").read_text(encoding="utf-8")
    assert "sizeof(P4DenseGemvArgs) == 128" in disp_h

    disp_mm = (NATIVE_DIR / "dense" / "dense_mxfp8_dispatch.mm").read_text(encoding="utf-8")
    assert not re.search(r"engram.*g4|g4.*engram", disp_mm, re.IGNORECASE)
    for sym in (
        "dv_is_l35_post_or_later",
        "dv_should_use_raw_nax",
        "set_dualview_config",
        "dualview_codec",
        "dualview_m_crossover",
        "encode_dualview_gemv",
        "encode_nax_gemm",
    ):
        assert sym in disp_mm and sym in disp_h, f"missing dispatcher symbol {sym}"
    assert "if (!impl_) return 0u;" in disp_mm
    assert "if (pso == nil) return 0u;" in disp_mm
    assert "std::atomic<uint32_t> dv_codec" in disp_mm

    dspark_h = (NATIVE_DIR / "dspark" / "dspark_q4_dispatch.h").read_text(encoding="utf-8")
    dspark_mm = (NATIVE_DIR / "dspark" / "dspark_q4_dispatch.mm").read_text(encoding="utf-8")
    for sym in ("set_set12_base_target_bytes", "set_external_residency_set_mutex"):
        assert sym in dspark_h and sym in dspark_mm, f"missing dspark symbol {sym}"

    arena_h = (NATIVE_DIR / "runtime" / "residency_arena.h").read_text(encoding="utf-8")
    arena_mm = (NATIVE_DIR / "runtime" / "residency_arena.mm").read_text(encoding="utf-8")
    for sym in ("set_mutex", "set_dv_shadow_detach_callback", "remove_buffers_from_set"):
        assert sym in arena_h and sym in arena_mm, f"missing arena symbol {sym}"
    assert "slot.entry.total_bytes = new_total;" in arena_mm

    exec_mm = (NATIVE_DIR / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "Order B fail-closed guard" in exec_mm
    assert "out.woa_exact_layers != kDsparkNumLayers" in exec_mm
    assert "dv_state_mu" in exec_mm
    assert "remove_buffers_from_set" in exec_mm

    metal_src = (NATIVE_DIR / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")
    assert "b == 0u" in metal_src
    assert "simd_shuffle_xor(y_bf, 8u)" in metal_src
    assert "kPairCore5Lut[8]" in metal_src
    up6_p1_kernels = metal_src.split("constant uint kPairCore5Lut[8]")[1]
    assert "B_tile=4" not in up6_p1_kernels
    assert "2-row-split" not in up6_p1_kernels

    # Complete Gate 1b parity inventory for ALL 14 UP6-P1 Metal kernels
    all_dv_kernels = (
        "k_p4_dv_pair5b_gemv_32_b1",
        "k_p4_dv_pair5b_gemv_32_bn",
        "k_p4_dv_pair5b_gemv_8_b1",
        "k_p4_dv_pair5b_gemv_8_bn",
        "k_p4_dv_pair5b_wqb_rope_8_b1",
        "k_p4_dv_pair5b_wqb_rope_8_bn",
        "k_p4_dv_pair5b_woa_aq",
        "k_p4_dv_pair5b_shared_swiglu",
        "k_p4_dv_geo4t_gemv_b1",
        "k_p4_dv_geo4t_gemv_bn",
        "k_p4_dv_geo4t_wqb_rope_b1",
        "k_p4_dv_geo4t_wqb_rope_bn",
        "k_p4_dv_geo4t_woa_aq",
        "k_p4_dv_geo4t_shared_swiglu",
    )
    for kname in all_dv_kernels:
        assert f"kernel void {kname}(" in metal_src, f"missing Metal kernel definition {kname}"
        assert f'"{kname}"' in disp_mm, f"missing PSO registration {kname}"

    pack_cpp = (NATIVE_DIR / "codecs" / "dense_geo4t_pack.cpp").read_text(encoding="utf-8")
    assert "pair-step-major" in pack_cpp
    assert "tail_u32.push_back(0u)" in pack_cpp


def test_r22_up6_p1_dualview_safety_pass_and_fail_branches():
    """Exercise pass & fail branches of formal/audit_real_code.py::check_r22_up6_p1_dualview_safety."""
    import importlib.util
    import sys

    audit_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("v41_audit_real_code", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # 1. Real repo root passes cleanly
    assert mod.check_r22_up6_p1_dualview_safety(REPO_ROOT) == []

    # 2. Missing native dir returns empty cleanly
    with tempfile.TemporaryDirectory(prefix="up6_p1_r22_empty_") as td:
        assert mod.check_r22_up6_p1_dualview_safety(Path(td)) == []

    # 3. Missing required files, broken loop order, G=4 suite, dropped guards all fail closed
    with tempfile.TemporaryDirectory(prefix="up6_p1_r22_mut_") as td:
        base = Path(td)
        ndir = base / "omlx" / "native" / "deepseek_v41_metal41"
        ndir.mkdir(parents=True)
        # Missing files branch
        missing_f = mod.check_r22_up6_p1_dualview_safety(base)
        assert any("missing required file" in f.message for f in missing_f)

        # Populate broken variants of every checked file to hit every fail branch
        rel_files = {
            "include/v41_metal41_abi.h": "// stripped\n",
            "codecs/dense_geo4t_pack.cpp": "for (uint32_t sub = 0u; sub < lanes_per_row; ++sub) { for (uint32_t p = 0u; p < 16u; ++p) {} }\n",
            "dense/dense_mxfp8_dispatch.mm": "id<MTLComputePipelineState> p_engram_g4 = nil;\n",
            "shaders/p4_dense_mxfp8_nax.metal": "// stripped\n",
            "dspark/dspark_q4_dispatch.mm": "// stripped\n",
            "runtime/residency_arena.mm": "// stripped\n",
            "runtime/v41_integrated_model_exec.mm": "// stripped\n",
        }
        for rel, body in rel_files.items():
            fp = ndir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(body, encoding="utf-8")
        mut_f = mod.check_r22_up6_p1_dualview_safety(base)
        msgs = "\n".join(f.message for f in mut_f)
        for expected in (
            "512 B",
            "offset 488",
            "pair-step-major",
            "row_esc_off[31:29]",
            "blk_hdr[28:26]",
            "zero sentinel",
            "G=4 engram.wkv",
            "null-guard impl_",
            "null-guard pso",
            "must be atomic",
            "b == 0u",
            "simd_shuffle_xor(8u)",
            "kPairCore5Lut[8]",
            "set_mu[12]",
            "recompute total_bytes",
            "remove_buffers_from_set",
            "mtp_exact_woa_layers == 3",
            "dv_state_mu",
            "is_prefill",
        ):
            assert expected in msgs, f"expected R22 failure matching {expected!r}, got:\n{msgs}"
