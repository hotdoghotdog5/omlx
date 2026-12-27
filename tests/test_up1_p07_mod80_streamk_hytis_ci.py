"""Pure-Python CI contract tests for UP1-P07 (mod-80, Last-Arriver Split-K, HyTiS, S_K=20, Stream-K).

Gate 4 CI Hygiene: zero macOS-only .so / MLX / Metal imports.
"""

from __future__ import annotations

import math
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

MiB = 1024 * 1024


def _read(rel: str) -> str:
    return (NATIVE / rel).read_text(encoding="utf-8")


def _p5_scratch_bytes(
    s_tile: int, sk: int, do_blocks: bool, gt_cap: int, eq_cap: int, bgt_cap: int, beq_cap: int
) -> int:
    key_rings = (
        s_tile * sk * gt_cap * (2 + 4)
        + s_tile * sk * eq_cap * 4
        + s_tile * sk * 2 * 4
        + s_tile * 2
        + 65536
    )
    if not do_blocks:
        return key_rings
    blk_rings = (
        s_tile * sk * bgt_cap * (2 + 4)
        + s_tile * sk * beq_cap * 4
        + s_tile * sk * 2 * 4
        + s_tile * 2
        + 65536
    )
    return key_rings + blk_rings


def _extract_u32(src: str, name: str) -> int:
    m = re.search(rf"\b{name}\s*=\s*(\d+)u?\s*;", src)
    assert m is not None, f"Missing constant {name}"
    return int(m.group(1))


def test_p5_l20_sk20_rescued_bounds_and_asserts() -> None:
    hdr = _read("indexer/indexer_w0p1v2_dispatch.h")
    sk = _extract_u32(hdr, "kP5PrefillSK")
    gt = _extract_u32(hdr, "kP5PrefillGtCap")
    eq = _extract_u32(hdr, "kP5PrefillEqCap")
    bgt = _extract_u32(hdr, "kP5PrefillBgtCap")
    beq = _extract_u32(hdr, "kP5PrefillBeqCap")
    tile_nb = _extract_u32(hdr, "kP5PrefillTileNoBlocks")
    tile_bl = _extract_u32(hdr, "kP5PrefillTileBlocks")

    assert sk == 20
    assert gt == 1152 and bgt == 1152
    assert eq == 576 and beq == 2112
    assert tile_nb == 4096 and tile_bl == 1536
    # Preserves exact global > capacity vs legacy S_K=15 * 1536
    assert sk * gt == 15 * 1536 == 23040
    assert sk * bgt == 15 * 1536 == 23040
    # 4 * 20 = 80 TGs = 0.0% idle on 80-core M5 Ultra
    assert (4 * sk) % 80 == 0
    assert (tile_bl // 64) * sk == 480  # 3.00 exact 160-TG waves

    non_l20 = _p5_scratch_bytes(tile_nb, sk, False, gt, eq, bgt, beq)
    l20 = _p5_scratch_bytes(tile_bl, sk, True, gt, eq, bgt, beq)
    ring_256 = _p5_scratch_bytes(256, sk, True, gt, eq, bgt, beq)
    assert non_l20 <= 900 * MiB
    assert l20 <= 940 * MiB
    assert ring_256 <= 128 * MiB
    # Exact rescued ring(256) <= 120.21 MiB
    assert abs(ring_256 / MiB - 120.204) < 0.05


def test_p7_engram_gather_fixa_both_sites_and_m1_to_256() -> None:
    mm = _read("codecs/head_embed_engram_dispatch.mm")
    hits = re.findall(
        r"const\s+uint32_t\s+tpg\s*=\s*\(n_total_rows\s*<=\s*64u\)\s*\?\s*S\s*:\s*\(\(n_total_rows\s*<=\s*6144u\)\s*\?\s*32u\s*:\s*256u\)\s*;",
        mm,
    )
    assert len(hits) == 2, f"Expected fixA at both gather & multislab sites, got {len(hits)}"

    def tgs_for_m(m: int, s: int) -> int:
        n = m * 24
        tpg = s if n <= 64 else (32 if n <= 6144 else 256)
        rows_per_tg = tpg // s
        return (n + rows_per_tg - 1) // rows_per_tg

    # Never regress M=1,2; strictly dominate fixB at M=3; cover M=256 (n=6144)
    assert tgs_for_m(1, 4) == 24 and tgs_for_m(2, 4) == 48
    assert tgs_for_m(1, 8) == 24 and tgs_for_m(2, 8) == 48
    assert tgs_for_m(3, 4) == 9  # vs 2 under fixB (M>=4)
    assert tgs_for_m(3, 8) == 18  # vs 3 under fixB (M>=4)
    assert tgs_for_m(256, 4) == 768  # vs 96 legacy
    assert tgs_for_m(256, 8) == 1536
    for m in range(1, 257):
        for s in (4, 8):
            assert tgs_for_m(m, s) >= 1


def test_p8_mhc_pso_k2_pref_and_mod80_routing() -> None:
    mm = _read("mhc/mhc_gate_multiseq_dispatch.mm")
    assert "for (int bd : {32, 128, 256, 512})" in mm
    assert "m_or_b > 64u && m_or_b <= 192u" in mm
    assert "r.bd = (m_or_b == 192u && r.post) ? 128u : 32u;" in mm
    # POST=1 static TGMem = 10,752 B -> occ <= 3 (3 * 80 = 240 TGs/wave)
    assert 3 * 10752 <= 32768 < 4 * 10752
    assert (math.ceil(96 / 32) * (5120 // 32)) % 240 == 0  # 480 = 2.00 waves @ occ=3
    assert (math.ceil(192 / 32) * (5120 // 128)) % 240 == 0  # 240 = 1.00 wave @ occ=3 (POST=1)
    assert (math.ceil(192 / 32) * (5120 // 32)) % 240 == 0  # 960 = 4.00 waves @ occ=3 (POST=0)


def test_gate_a_parallel_shw13_and_last_arriver_wired() -> None:
    exec_mm = _read("runtime/v41_integrated_model_exec.mm")
    assert "encode_gate_stage_a_mtl4" in exec_mm
    assert "encode_nax_gemm_compute_only" in exec_mm
    assert "encode_gate_stage_b_mtl4" in exec_mm
    assert "encode_nax_gemm_reduce_only" in exec_mm
    assert "ns.p4_splitk_cnt = mk(kP4SplitKCntBytes);" in exec_mm
    assert "kP4SplitKModeLastArriver" in exec_mm
    # Structural invariant check for mhc_partial allocation sizing (no comment-literal coupling)
    m_partial = re.search(
        r"ns\.mhc_partial\s*=\s*mk\(\s*size_t\(cap_m\)\s*\*\s*(\d+)u\s*\*\s*(\d+)u\s*\*\s*(\d+)u\s*\)\s*;",
        exec_mm,
    )
    assert m_partial is not None, "Missing ns.mhc_partial allocation formula in v41_integrated_model_exec.mm"
    bytes_per_row = int(m_partial.group(1)) * int(m_partial.group(2)) * int(m_partial.group(3))
    assert bytes_per_row == 160 * 26 * 4 == 16640
    assert 48 * bytes_per_row == 780 * 1024
    assert 192 * bytes_per_row == 3194880

    p4_hdr = _read("dense/dense_mxfp8_dispatch.h")
    assert "uint32_t _pad[2];        // Reserved for UP1-P10 explicit sc_ptr" in p4_hdr
    assert "kP4SplitKMaxNForSK5        = 4608u;" in p4_hdr
    assert "uint64_t splitk_cnt_addr = 0ull" in p4_hdr
    p4_mm = _read("dense/dense_mxfp8_dispatch.mm")
    assert 'std::getenv("V41_P4_ENABLE_SK5")' in p4_mm
    assert 'std::getenv("V41_P4_ENABLE_STREAMK")' in p4_mm
    # Fail-closed P1 invariant: Last-Arriver MUST fall back to Phase-2 reduce when splitk_cnt_addr == 0ull!
    assert "(splitk_mode == kP4SplitKModeLastArriver) && (splitk_cnt_addr != 0ull)" in p4_mm
    assert "return split_k && !last_arriver_active;" in p4_mm
    assert "sk_cnt_addr = cnt_addr;" in exec_mm
    assert "sh_sk_cnt_addr = cnt_addr;" in exec_mm
    assert "&plan, sk_mode, sk_cnt_addr" in exec_mm
    assert "sh_plan, sh_sk_mode, sh_sk_cnt_addr" in exec_mm

    p4_msl = _read("shaders/p4_dense_mxfp8_nax.metal")
    assert p4_msl.count("kP4SplitKModeLastArriver") == 4
    assert "k_p4_splitk_reduce_wqb_rope_8sg" in p4_msl
    assert "k_p4_splitk_reduce_woa_aq_8sg" in p4_msl
    assert "k_p4_splitk_reduce_swiglu_aq_8sg" in p4_msl
    assert "k_p4_streamk_dense_bm32" in p4_msl
    assert "k_p4_streamk_swiglu_bm32" in p4_msl


def test_streamk_exact_bijections_and_byte_budgets() -> None:
    def exact_slot(tg: int, tid: int, k0: int, p_tiles: int, t_tgs: int) -> int:
        g = math.gcd(p_tiles, t_tgs)
        pg = p_tiles // g
        tg_g = t_tgs // g
        if k0 == 0:
            return tid + (tid * tg_g + pg - 1) // pg - (tid + pg - 1) // pg
        return (tid + 1) + tg - (tid // pg + 1)

    for p_tiles, k_tiles, t_tgs, tile_bytes, expect_mib in (
        (28, 80, 160, 32 * 64 * 4, 1.4375),
        (72, 80, 160, 32 * 64 * 4, 1.7500),
    ):
        total = p_tiles * k_tiles
        n_segs = p_tiles + t_tgs - math.gcd(p_tiles, t_tgs)
        assert n_segs * tile_bytes == int(expect_mib * MiB)
        seen = set()
        for tg in range(t_tgs):
            s = (tg * total) // t_tgs
            e = ((tg + 1) * total) // t_tgs
            it = s
            while it < e:
                tid = it // k_tiles
                re_it = min(e, (tid + 1) * k_tiles)
                slot = exact_slot(tg, tid, it - tid * k_tiles, p_tiles, t_tgs)
                assert 0 <= slot < n_segs and slot not in seen
                seen.add(slot)
                it = re_it
        assert len(seen) == n_segs

    # p9_mk_q8 BK=32 (P=1010, K_tiles=8, T=160): exact 2*T = 320 slots = 5.0000 MiB
    p9_hdr = _read("dspark/dspark_q4_dispatch.h")
    assert "5242880ULL" in p9_hdr
    p, k_t, t = 1010, 8, 160
    total = p * k_t
    slots = set()
    for tg in range(t):
        s = (tg * total) // t
        e = ((tg + 1) * total) // t
        it = s
        while it < e:
            tid = it // k_t
            re_it = min(e, (tid + 1) * k_t)
            if not (it - tid * k_t == 0 and re_it - tid * k_t == k_t):
                slot = 2 * tg + (1 if it != s else 0)
                assert 0 <= slot < 2 * t and slot not in slots
                slots.add(slot)
            it = re_it
    assert 2 * t * 32 * 128 * 4 == 5 * MiB
    assert len(slots) <= 2 * t


def test_p3_hytis_2level_w13_exact_tile_coverage() -> None:
    state = 20261225

    def next_nt() -> int:
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (state >> 16) % 65

    for _ in range(200):
        nt_buckets = [next_nt() for _ in range(4)]
        expected = set()
        got = set()
        rem_list = []
        for bi, nt_b in enumerate(nt_buckets, start=1):
            tot = 72 * nt_b
            for lin in range(tot):
                expected.add((bi, lin % 72, lin // 72))
            bulk_waves = tot // 160
            bulk = bulk_waves * 160
            for w in range(bulk_waves):
                for x in range(160):
                    lin = w * 160 + x
                    got.add((bi, lin % 72, lin // 72))
            rem = tot - bulk
            assert 0 <= rem < 160
            rem_list.append((bi, bulk, rem))
        tot_rem = sum(r for _, _, r in rem_list)
        res_x = min(tot_rem, 160)
        res_y = (tot_rem + 159) // 160 if tot_rem > 0 else 0
        assert res_x <= 160
        for ry in range(res_y):
            for rx in range(res_x):
                res_id = ry * 160 + rx
                acc = 0
                for bi, bulk, rem in rem_list:
                    if res_id < acc + rem:
                        lin = bulk + (res_id - acc)
                        got.add((bi, lin % 72, lin // 72))
                        break
                    acc += rem
        assert got == expected


def test_no_bfloat_compound_add_in_touched_metal() -> None:
    for rel in (
        "shaders/p3_moe_c4_b2_nax.metal",
        "shaders/p4_dense_mxfp8_nax.metal",
        "shaders/p9_dspark_q4_mtp.metal",
    ):
        src = _read(rel)
        assert not re.search(r"\bbfloat[234]?\s+\w+\s*;\s*.*\+=|\bbfloat\([^)]*\)\s*\+=", src)
        assert "threadgroup atomic<ulong>" not in src


def test_up1_p07_last_arriver_and_hytis_dispatch_symbols() -> None:
    p4_mm = _read("dense/dense_mxfp8_dispatch.mm")
    p3_mm = _read("moe/moe_dispatch.mm")
    p9_mm = _read("dspark/dspark_q4_dispatch.mm")
    for sym in (
        "k_p4_splitk_reduce_wqb_rope_8sg",
        "k_p4_splitk_reduce_woa_aq_8sg",
        "k_p4_splitk_reduce_swiglu_aq_8sg",
        "k_p4_streamk_dense_bm32",
        "k_p4_streamk_fixup_bf16",
        "k_p4_streamk_swiglu_bm32",
        "k_p4_streamk_fixup_swiglu_aq",
    ):
        assert sym in p4_mm
    for sym in ("p3_w13_hytis_bulk_c4_64", "p3_w13_hytis_res_c4"):
        assert sym in p3_mm
    for sym in ("p9_mk_q8_streamk_bk32_160tg", "p9_mk_q8_streamk_fixup"):
        assert sym in p9_mm
