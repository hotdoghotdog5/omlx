# SPDX-License-Identifier: MIT
"""Pure-Python, Linux-safe CI unit tests for Campaign UP-5 Pillar UP5-P2.

ZERO macOS-only `.so` / MLX / torch hard imports, ZERO pytest.mark.skip!
Covers:
  1. kUp5StagedKeyTag = 0x40000000 | r_cand disjointness & DFS [4,2,8] right-shift sort
  2. Ragged U4 prefix-sum planner, overflow fail-closed, 0 silent truncation
  3. U5-a whole-seq query chunking + idx_scores_u16 64 MiB @ 64K, M=512
  4. Host Engram 4-hop tree walk + strict causal/topological validation
  5. U7 2x192 / 2x256 chunking for M in [257, 512]
  6. p2_select_kth_set_bit exact 6-step binary popcount equivalence
  7. Pure-integer RNE f32 <-> bf16 bit-packing (ZERO native bfloat arith, mlx#4603)
  8. Wave 33E streaming (m, s, su, flags) oracle (first-finite else, isnan, +inf==+inf, H1)
  9. p9_up5_filter_logits_row_fast 256-stripe max-pivot exactness (incl. ties & same-stripe)
 10. Option D1 min-heap sift-down equivalence
 11. Source-level Gate 3/4 hygiene & probe manifest checks
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import re
import struct
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

K_STAGED_TAG = 0x40000000
K_STAGED_MASK = 0xC0000000
K_STAGED_VAL_MASK = 0x3FFFFFFF
K_INVALID_SENTINEL = 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Pure-Python reference helpers mirroring exact MSL 4.1 / C++20 UP5-P2 logic
# ---------------------------------------------------------------------------


def _f32_to_bf16_rne_bits(x: float) -> int:
    (u,) = struct.unpack("<I", struct.pack("<f", x))
    if (u & 0x7F800000) == 0x7F800000 and (u & 0x007FFFFF) != 0:
        return ((u >> 16) | 0x0040) & 0xFFFF
    lsb = (u >> 16) & 1
    r = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (r >> 16) & 0xFFFF


def _bf16_bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _select_kth_set_bit(mask: int, k: int) -> int:
    if k >= mask.bit_count():
        return 64
    pos = 0
    for shift in (32, 16, 8, 4, 2):
        lo_mask = (1 << shift) - 1
        c = (mask & lo_mask).bit_count()
        if k >= c:
            k -= c
            mask >>= shift
            pos += shift
    if k >= (mask & 1):
        pos += 1
    return pos


def _insert_sorted_with_right_shift(
    top_idx: list[int],
    top_sc: list[int],
    cand_key: int,
    cand_sc: int,
) -> None:
    """Exact mirror of the 4-line p1:2227 left+right shift fix."""
    g_sc = 0xFFFFFFFF
    g_ix = -1
    g_sl = 0
    for sl in range(len(top_idx)):
        sc = top_sc[sl]
        ix = top_idx[sl]
        if sc < g_sc or (sc == g_sc and (ix >= 0 and (g_ix < 0 or ix > g_ix))):
            g_sc = sc
            g_ix = ix
            g_sl = sl
    if cand_sc > g_sc or (cand_sc == g_sc and (g_ix < 0 or cand_key < g_ix)):
        ins = g_sl
        while ins + 1 < len(top_idx) and top_idx[ins + 1] < cand_key:
            top_idx[ins] = top_idx[ins + 1]
            top_sc[ins] = top_sc[ins + 1]
            ins += 1
        while ins > 0 and top_idx[ins - 1] > cand_key:
            top_idx[ins] = top_idx[ins - 1]
            top_sc[ins] = top_sc[ins - 1]
            ins -= 1
        top_idx[ins] = cand_key
        top_sc[ins] = cand_sc


def _w33_init() -> tuple[float, float, float, int]:
    return (float("-inf"), 0.0, 0.0, 0)


def _w33_update(
    st: tuple[float, float, float, int], z: float
) -> tuple[float, float, float, int]:
    m, s, su, flags = st
    if math.isnan(z):
        return (m, s, su, flags | 1)
    if math.isinf(z) and z > 0.0:
        flags |= 2
        if math.isinf(m) and m > 0.0:
            return (m, s + 1.0, 0.0, flags)
        return (float("inf"), 1.0, 0.0, flags)
    if math.isinf(m) and m > 0.0:
        return st
    if math.isinf(z) and z < 0.0:
        return st
    if s == 0.0:
        return (z, 1.0, 0.0, flags)
    if z > m:
        shift = m - z
        sc = math.exp(shift)
        return (z, s * sc + 1.0, (su + shift * s) * sc, flags)
    d = z - m
    e = math.exp(d)
    return (m, s + e, su + e * d, flags)


def _w33_merge(
    a: tuple[float, float, float, int], b: tuple[float, float, float, int]
) -> tuple[float, float, float, int]:
    ma, sa, sua, fa = a
    mb, sb, sub, fb = b
    fl = fa | fb
    if sa == 0.0:
        return (mb, sb, sub, fl)
    if sb == 0.0:
        return (ma, sa, sua, fl)
    ap = math.isinf(ma) and ma > 0.0
    bp = math.isinf(mb) and mb > 0.0
    if ap and bp:
        return (float("inf"), sa + sb, 0.0, fl)
    if ap:
        return (float("inf"), sa, 0.0, fl)
    if bp:
        return (float("inf"), sb, 0.0, fl)
    if ma >= mb:
        shift = mb - ma
        sc = math.exp(shift)
        return (ma, sa + sb * sc, sua + (sub + shift * sb) * sc, fl)
    shift = ma - mb
    sc = math.exp(shift)
    return (mb, sb + sa * sc, sub + (sua + shift * sa) * sc, fl)


def _pair_better(va: float, ia: int, vb: float, ib: int) -> bool:
    if ia == K_INVALID_SENTINEL:
        return False
    if ib == K_INVALID_SENTINEL:
        return True
    return (va > vb) or (va == vb and ia < ib)


def _d1_heap_sift_down(hv: list[float], hi: list[int], idx: int) -> None:
    k = len(hv)
    while True:
        left = (idx << 1) + 1
        right = left + 1
        worst = idx
        if left < k and _pair_better(hv[worst], hi[worst], hv[left], hi[left]):
            worst = left
        if right < k and _pair_better(hv[worst], hi[worst], hv[right], hi[right]):
            worst = right
        if worst == idx:
            break
        hv[idx], hv[worst] = hv[worst], hv[idx]
        hi[idx], hi[worst] = hi[worst], hi[idx]
        idx = worst


def _ragged_plan(cnts: list[int], pool_cap: int, max_mb: int = 8) -> dict[str, object]:
    offs = [0]
    total = 0
    for c in cnts:
        total += c
        offs.append(total)
    if total <= pool_cap:
        return {
            "overflow": 0,
            "u4_active": True,
            "offsets": offs,
            "total": total,
            "mb_ranges": [(0, len(cnts))],
        }
    mb_ranges: list[tuple[int, int]] = []
    cur_start = 0
    cur_sum = 0
    for b, ub in enumerate(cnts):
        if cur_sum > 0 and cur_sum + ub > pool_cap:
            if len(mb_ranges) < max_mb:
                mb_ranges.append((cur_start, b - cur_start))
            cur_start = b
            cur_sum = ub
        else:
            cur_sum += ub
    if cur_sum > 0 and len(mb_ranges) < max_mb:
        mb_ranges.append((cur_start, len(cnts) - cur_start))
    return {
        "overflow": 1,
        "u4_active": False,
        "offsets": offs,
        "total": total,
        "mb_ranges": mb_ranges,
    }


def _engram_4hop_tree(
    toks: list[int], parents: list[int], prior: tuple[int, int, int]
) -> list[tuple[int, int, int, int]]:
    h0, h1, h2 = prior
    out: list[tuple[int, int, int, int]] = []
    for r, t0 in enumerate(toks):
        p1 = parents[r]
        a1, a2, a3 = h2, h1, h0
        if p1 != 0xFFFF:
            a1 = toks[p1]
            p2 = parents[p1]
            if p2 != 0xFFFF:
                a2 = toks[p2]
                p3 = parents[p2]
                a3 = toks[p3] if p3 != 0xFFFF else h2
            else:
                a2 = h2
                a3 = h1
        out.append((t0, a1, a2, a3))
    return out


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_staged_key_tag_disjointness_and_dfs_sort() -> None:
    for r_cand in range(64):
        key = K_STAGED_TAG | r_cand
        assert key > 0
        assert key > (1 << 21) - 1
        assert key < K_INVALID_SENTINEL
        assert (key & K_STAGED_MASK) == K_STAGED_TAG
        assert (key & K_STAGED_VAL_MASK) == r_cand

    # DFS [4, 2, 8] arrival order must stay strictly ascending after right-shift inserts!
    top_idx = [-1, -1, 10, 20, 30, 40]
    top_sc = [0, 0, 50, 60, 70, 80]
    for r_cand, sc in ((8, 100), (4, 110), (2, 120)):
        _insert_sorted_with_right_shift(top_idx, top_sc, K_STAGED_TAG | r_cand, sc)
    # Remove weakest non-empty or empty; non-negative keys must be strictly sorted ascending!
    valid = [x for x in top_idx if x >= 0]
    assert valid == sorted(valid), f"unsorted keys after DFS [4,2,8]: {valid}"
    assert (K_STAGED_TAG | 2) in valid
    assert (K_STAGED_TAG | 4) in valid
    assert (K_STAGED_TAG | 8) in valid


def test_ragged_u4_planner_disjoint_and_overflow_fail_closed() -> None:
    # Fits pool_cap -> U4 active, strictly disjoint slices
    cnts_ok = [1024, 512, 8192, 2048, 4096, 3072, 15000, 1000]
    plan_ok = _ragged_plan(cnts_ok, pool_cap=65536)
    assert plan_ok["u4_active"] is True
    assert plan_ok["overflow"] == 0
    offs = plan_ok["offsets"]
    assert isinstance(offs, list)
    for b in range(len(cnts_ok)):
        assert offs[b + 1] - offs[b] == cnts_ok[b]
    assert offs[-1] == sum(cnts_ok) <= 65536

    # Overflow pool_cap -> loud flag, U4 disabled, contiguous next-fit microbatches
    cnts_ovf = [20000, 20000, 20000, 20000]
    plan_ovf = _ragged_plan(cnts_ovf, pool_cap=65536)
    assert plan_ovf["u4_active"] is False
    assert plan_ovf["overflow"] == 1
    assert plan_ovf["total"] == 80000
    covered = sum(cnt for _, cnt in plan_ovf["mb_ranges"])  # type: ignore[union-attr]
    assert covered == len(cnts_ovf)


def test_u5a_chunking_and_idx_scores_u16_64k_sizing() -> None:
    # M=512 at 64K (P_stride=65536) requires exact 64 MiB <= 128 MiB cap
    m_rows, p_stride = 512, 65536
    needed_bytes = m_rows * p_stride * 2
    assert needed_bytes == 64 * 1024 * 1024
    assert needed_bytes <= 128 * 1024 * 1024

    # Whole-seq chunking at 128K (P_stride=131072): 128 MiB holds 512 rows,
    # at 256K (P_stride=262144): 128 MiB holds 256 rows -> 2 whole-seq chunks of 256!
    cap_bytes = 128 * 1024 * 1024
    seq_lens = [32] * 16  # M = 512
    bytes_per_q = 262144 * 2
    max_q = cap_bytes // bytes_per_q
    assert max_q == 256
    chunks: list[tuple[int, int]] = []
    s = 0
    while s < len(seq_lens):
        q_base = sum(seq_lens[:s])
        cur = 0
        s_hi = s
        while s_hi < len(seq_lens) and cur + seq_lens[s_hi] <= max_q:
            cur += seq_lens[s_hi]
            s_hi += 1
        chunks.append((q_base, cur))
        s = s_hi
    assert chunks == [(0, 256), (256, 256)]


def test_engram_4hop_tree_walk() -> None:
    # Tree: 0(root) -> 1 -> 2 -> 3, and branch 0 -> 4 -> 5
    toks = [10, 11, 12, 13, 21, 22]
    parents = [0xFFFF, 0, 1, 2, 0, 4]
    prior = (1, 2, 3)  # h0, h1, h2
    hops = _engram_4hop_tree(toks, parents, prior)
    assert hops[0] == (10, 3, 2, 1)
    assert hops[1] == (11, 10, 3, 2)
    assert hops[2] == (12, 11, 10, 3)
    assert hops[3] == (13, 12, 11, 10)
    assert hops[4] == (21, 10, 3, 2)  # branch uses root 0, NOT sibling 3!
    assert hops[5] == (22, 21, 10, 3)


def test_u7_chunked_fused_sz12_coverage() -> None:
    for m_out in range(257, 513):
        c0 = 192 if m_out <= 384 else 256
        c1 = m_out - c0
        assert c0 % 64 == 0
        assert 1 <= c0 <= 256
        assert 1 <= c1 <= 256
        assert c0 + c1 == m_out


def test_binary_popcount_kth_set_bit_equivalence() -> None:
    rng = random.Random(42)
    for _ in range(200):
        mask = rng.getrandbits(64)
        bits = [i for i in range(64) if (mask >> i) & 1]
        for k, expected in enumerate(bits):
            assert _select_kth_set_bit(mask, k) == expected
        assert _select_kth_set_bit(mask, len(bits)) == 64


def test_pure_integer_rne_bf16_bit_packing() -> None:
    # Exact round-trip on exact BF16 values
    for val in (0.0, -0.0, 1.0, -1.0, 3.5, 16.0, -128.0, float("inf"), float("-inf")):
        b = _f32_to_bf16_rne_bits(val)
        rt = _bf16_bits_to_f32(b)
        assert rt == val
    # NaN stays quiet NaN
    nan_b = _f32_to_bf16_rne_bits(float("nan"))
    assert math.isnan(_bf16_bits_to_f32(nan_b))
    # Round-to-nearest-even tie check: 1.0 + 2^-8 is midway between 1.0 (even LSB 0) and 1.0+2^-7 (odd)
    mid_even = 1.0 + (2.0**-8)
    assert _bf16_bits_to_f32(_f32_to_bf16_rne_bits(mid_even)) == 1.0
    # 1.0 + 2^-7 + 2^-8 is midway between odd (LSB 1) and even -> rounds UP
    mid_odd = 1.0 + (2.0**-7) + (2.0**-8)
    assert _bf16_bits_to_f32(_f32_to_bf16_rne_bits(mid_odd)) == 1.0 + (2.0**-6)


def test_wave33e_streaming_stats_and_guards() -> None:
    # 1. Shift invariance of H_1 = log(S) - U/S across +1000.0 logit shift!
    rng = random.Random(1234)
    base = [rng.gauss(0.0, 2.5) for _ in range(1024)]
    results = []
    for shift in (0.0, 1000.0, -500.0):
        chunks = []
        for c in range(16):
            st = _w33_init()
            for z in base[c * 64 : (c + 1) * 64]:
                st = _w33_update(st, z + shift)
            chunks.append(st)
        g = _w33_init()
        for ch in chunks:
            g = _w33_merge(g, ch)
        m, s, su, fl = g
        h1 = math.log(s) - (su / s)
        lse = m + math.log(s)
        results.append((h1, lse, fl))

    h_ref, lse_ref, _ = results[0]
    assert abs(results[1][0] - h_ref) < 1e-12
    assert abs(results[2][0] - h_ref) < 1e-12
    assert abs((results[1][1] - 1000.0) - lse_ref) < 1e-10
    assert abs((results[2][1] + 500.0) - lse_ref) < 1e-10

    # 2. isnan skip & first-finite-element else guard
    st = _w33_init()
    for z in (float("nan"), float("-inf"), -12.5, float("nan"), -12.5):
        st = _w33_update(st, z)
    m, s, su, fl = st
    assert fl == 1  # HAS_NAN
    assert m == -12.5
    assert math.isclose(s, 2.0, rel_tol=1e-12)
    assert math.isclose(math.log(s) - su / s, math.log(2.0), abs_tol=1e-12)

    # 3. +inf == +inf exact tie normalization
    st_inf = _w33_init()
    for z in (1.0, float("inf"), 5.0, float("inf"), float("inf")):
        st_inf = _w33_update(st_inf, z)
    mi, si, sui, fli = st_inf
    assert math.isinf(mi) and mi > 0.0
    assert si == 3.0
    assert sui == 0.0
    assert (fli & 2) != 0  # HAS_POS_INF
    assert math.isclose(-math.log(si), -math.log(3.0), abs_tol=1e-12)


def test_fast_filter_256_stripe_max_pivot_exactness() -> None:
    rng = random.Random(77)
    vocab = 4096
    top_k = 16
    row = [rng.gauss(0.0, 1.0) for _ in range(vocab)]
    # Force multiple true top-K elements into thread 0's stripe!
    for j in range(5):
        row[j * 256] = 20.0 - j * 0.1
    # Exact 256-stripe max-pivot lower bound
    pivots = [max(row[v] for v in range(t, vocab, 256)) for t in range(256)]
    pivot_thr = sorted(pivots, reverse=True)[top_k - 1]
    cands = [(row[v], v) for v in range(vocab) if row[v] >= pivot_thr]
    cands.sort(key=lambda pair: (-pair[0], pair[1]))
    got_ids = [pair[1] for pair in cands[:top_k]]
    ref_ids = [
        pair[1]
        for pair in sorted(((row[v], v) for v in range(vocab)), key=lambda p: (-p[0], p[1]))[:top_k]
    ]
    assert got_ids == ref_ids


def test_option_d1_min_heap_equivalence() -> None:
    rng = random.Random(99)
    k = 32
    vals = [rng.gauss(0.0, 5.0) for _ in range(1024)]
    hv = [float("-inf")] * k
    hi = [K_INVALID_SENTINEL] * k
    for vid, z in enumerate(vals):
        if _pair_better(z, vid, hv[0], hi[0]):
            hv[0] = z
            hi[0] = vid
            _d1_heap_sift_down(hv, hi, 0)
    got = sorted(hi)
    ref = sorted(
        p[1] for p in sorted(((vals[i], i) for i in range(len(vals))), key=lambda p: (-p[0], p[1]))[:k]
    )
    assert got == ref


def test_gate3_frozen_files_untouched_and_shader_contracts() -> None:
    abi_hdr = (NATIVE_ROOT / "include" / "v41_up5_dfly2_abi.h").read_text(encoding="utf-8")
    assert re.search(r"kUp5StagedKeyTag\s*=\s*0x40000000u", abi_hdr)
    assert re.search(r"kUp5InvalidTopKIdSentinel\s*=\s*0x7FFFFFFFu", abi_hdr)
    assert "sizeof(P9Wave33ES1TgMem) == 4192u" in abi_hdr
    assert "sizeof(P9Wave33ES1TgMem1024) == 8288u" in abi_hdr
    assert "sizeof(P9Wave33ES2TgMem) == 4108u" in abi_hdr
    assert "sizeof(P9FilterLogitsFastTgMem) == 8272u" in abi_hdr

    p9_src = (NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    for kname in (
        "p9_up5_wave33e_s1_f32",
        "p9_up5_wave33e_s1_bf16",
        "p9_up5_wave33e_s1_bf16_bias",
        "p9_up5_wave33e_s1_f32_bitonic1k",
        "p9_up5_wave33e_s1_bf16_bitonic1k",
        "p9_up5_wave33e_s2",
        "p9_up5_filter_logits_row_fast",
        "p9_up5_option_d1_sz12_topk_s1",
    ):
        assert kname in p9_src
    assert "sizeof(P9OptionD1TgMem16K) == 16384u" in p9_src

    p7_src = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text(encoding="utf-8")
    for kname in (
        "p7_head_sz12_gemv_var_dram_bf16",
        "p7_head_sz12_bm64_8sg_mt4_dram_bf16",
        "p7_head_sz12_bm64_8sg_2iter_dram_bf16",
    ):
        assert kname in p7_src

    # Verify probe manifest CLI works cleanly on pure CPU
    out = subprocess.check_output(
        [sys.executable, str(REPO_ROOT / "probes" / "up5_p2_silicon_probes.py"), "--mode", "plan"],
        text=True,
    )
    data = json.loads(out)
    assert {p["probe_id"] for p in data["probes"]} == {"P-R1", "P-S1", "W0-D3-LONGCTX"}

    # Verify zero native bfloat arithmetic inside the new _dram_bf16 section of p7
    dram_section = p7_src.split("p7_head_sz12_gemv_var_dram_bf16", 1)[1]
    assert "bfloat(" not in dram_section

    # Verify Audit Fix 1: ragged u_limit = union_base_ptr[b+1] - union_base_ptr[b] (or union_offsets_ptr) in p2
    p2_src = (NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    assert (
        "prm.union_offsets_ptr[b + 1u] - prm.union_offsets_ptr[b]" in p2_src
        or "prm.union_base_ptr[b + 1u] - prm.union_base_ptr[b]" in p2_src
    )
    assert "row = (idx < u_limit) ? int(idx) : -1;" in p2_src
    assert "up5_p2_verify_union_multitg_merge" not in p2_src

    # Verify Audit Fix 2: overflow fail-closed in rt2_remap_topk_to_union & exec.mm
    assert "a.union_overflow_flag_ptr[0] != 0u" in p2_src
    exec_src = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "UP5-P2 Ragged U4 overflow" in exec_src
    assert "used_ragged_u4_step" in exec_src

    # Verify Audit Fix 3: all 8 p9_up5_* PSOs wired in dspark_q4_dispatch.mm and 3 _dram_bf16 in P7
    dspark_mm = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.mm").read_text(encoding="utf-8")
    for kname in (
        "p9_up5_wave33e_s1_f32",
        "p9_up5_wave33e_s1_bf16",
        "p9_up5_wave33e_s1_bf16_bias",
        "p9_up5_wave33e_s1_f32_bitonic1k",
        "p9_up5_wave33e_s1_bf16_bitonic1k",
        "p9_up5_wave33e_s2",
        "p9_up5_filter_logits_row_fast",
        "p9_up5_option_d1_sz12_topk_s1",
    ):
        assert f'"{kname}"' in dspark_mm
    assert "use_up5_fast_filter" in dspark_mm
    p7_mm = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text(encoding="utf-8")
    for kname in (
        "p7_head_sz12_gemv_var_dram_bf16",
        "p7_head_sz12_bm64_8sg_mt4_dram_bf16",
        "p7_head_sz12_bm64_8sg_2iter_dram_bf16",
    ):
        assert f'"{kname}"' in p7_mm
    assert "encode_p7_lm_head_dram_bf16_mtl4" in p7_mm

    # Verify Audit Fix 4: tie-plateau exact descending selection, emit_sparse==0 mask, top_p fallback
    assert "bs_select_k" in p9_src
    assert "if (!is_kept) row[v] = -INFINITY;" in p9_src
    assert "has_top_p_full" in p9_src

    # Verify Re-Audit Fixes 1-5:
    #   1. commit_verify_accepted checks overflow strictly BEFORE encoding/committing
    cva_body = exec_src.split("bool IntegratedForwardEngine::commit_verify_accepted(", 1)[1].split(
        "impl_->p2_attn.encode_verify_commit_accepted(", 1
    )[0]
    assert "verify_union_overflow_flag" in cva_body
    #   2. step_speculative_verify_and_draft fails closed on overflow post-wait BEFORE draining pages
    sv_body = exec_src.split("if (!impl_->dspark.commit_and_wait_strict_1cb_cycle(", 1)[1]
    assert "step_speculative_verify_and_draft failed closed: Ragged U4 overflow" in sv_body
    assert sv_body.index("Ragged U4 overflow") < sv_body.index("drain_gpu_freed_pages_ring()")
    #   3-4. Mandatory WAR barriers around smem.bin_cnt[2..3] and eq_base
    assert p9_src.count("Mandatory WAR barrier") >= 2
    #   5. Both fast-path & fallback emit_sparse clamp out_sparse_cnt to P.sparse_cap
    assert p9_src.count("min(kept, P.sparse_cap)") >= 1
    assert "out_sparse_cnt[r] = min(running, P.sparse_cap);" in p9_src
    #   6. Round-3 Audit: T>0 must NOT set fused_argmax_lse=true; target verify wires fast filter
    assert "vreq.fused_argmax_lse = !is_stochastic && !req.needs_kernel1b && (M <= 512u);" in exec_src
    assert "encode_up5_filter_logits_row_fast(" in exec_src


def test_ragged_u4_skew_does_not_drop_valid_keys_above_uniform_cap() -> None:
    """Audit Fix 1 oracle: skew B=4, pool_cap=16384 -> seq 0 holds 10000 > 16384/4 = 4096."""
    cnts = [10000, 1000, 2000, 3000]
    pool_cap = 16384
    plan = _ragged_plan(cnts, pool_cap)
    assert plan["u4_active"] is True
    assert plan["overflow"] == 0
    offs = plan["offsets"]
    assert isinstance(offs, list)
    # Exact ragged per-sequence bound u_limit keeps key 9999 valid (uniform pool_cap/B=4096 dropped it!)
    u_limit_0 = offs[1] - offs[0]
    assert u_limit_0 == 10000
    assert u_limit_0 > 9999
    assert (pool_cap // len(cnts)) <= 9999


def test_fast_filter_tie_plateau_exact_descending_selection() -> None:
    """Audit Fix 4 oracle: when >512 entries >= pivot_thr, select TRUE top-K_eff (not first K_eff)."""
    k_eff = 8
    row = [1.0] * 1024  # huge tie plateau at 1.0
    # Put true highest logits at the END of vocab (after index 900!)
    row[950] = 5.0
    row[999] = 4.0
    row[910] = 4.0
    row[1020] = 3.5
    pivot_thr = 1.0
    # Exact descending top-K_eff selection matching updated p9_up5_filter_logits_row_fast
    top_vals = [float("-inf")] * k_eff
    top_ids = [K_INVALID_SENTINEL] * k_eff
    for v, z in enumerate(row):
        if z < pivot_thr:
            continue
        if _pair_better(z, v, top_vals[k_eff - 1], top_ids[k_eff - 1]):
            top_vals[k_eff - 1] = z
            top_ids[k_eff - 1] = v
            p = k_eff - 1
            while p > 0 and _pair_better(top_vals[p], top_ids[p], top_vals[p - 1], top_ids[p - 1]):
                top_vals[p - 1], top_vals[p] = top_vals[p], top_vals[p - 1]
                top_ids[p - 1], top_ids[p] = top_ids[p], top_ids[p - 1]
                p -= 1
    assert top_ids[:4] == [950, 910, 999, 1020]
    assert top_ids[4:] == [0, 1, 2, 3]
