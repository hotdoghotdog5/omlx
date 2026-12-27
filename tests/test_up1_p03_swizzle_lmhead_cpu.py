# SPDX-License-Identifier: MIT
"""UP1-P03 pure-Python CI verification suite (zero .so, zero MLX, zero GPU).

Verifies all UP1-P03 mathematical contracts (RT2-D5 / locked v3) and checks
production source wiring inside the repository:
  1. 320/320 `p4_run_woa_nax` `tgid3.z = grp * P.SK + sk` bijection & bounds.
  2. Serpentine & 8x8 Morton-Z panel swizzle bijections (incl. non-Po2 grids).
  3. 771/771 `p6 V3_SHORT` odd-L safe bijective bit-swap (`L=0..256, gx=1..3`).
  4. 256/256 `pad_lm_head_b` 1x weight-read proof (vs old 3x/5x/7x bug).
  5. `p7` N-outermost raster bijection & `p5_verify_indexer_bq16` q_tile-in-split_id.
  6. Per-die <=24.0 MiB working-set verification for analytical `G_N*`.
  7. Production source-wiring & ABI-preservation checks (zero bfloat +=).
"""

from __future__ import annotations

import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

MiB = 1048576


def _align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def _pad_lm_head_b(b: int) -> int:
    if b <= 16:
        return b
    if b <= 32:
        return 32
    return _align_up(b, 64)


def _swizzle_tgid(x: int, y: int, gx: int, gy: int, g: int, flags: int = 0) -> tuple[int, int]:
    """Exact mirror of p4_swizzle_tgid in shaders/p4_dense_mxfp8_nax.metal."""
    k_no_serpentine = 1 << 0
    k_morton_z = 1 << 1
    if (flags & k_morton_z) != 0:
        bw = gx & ~7
        bh = gy & ~7
        if x < bw and y < bh:
            loc = ((y & 7) << 3) | (x & 7)
            zx = loc & 0x55
            zx = (zx | (zx >> 1)) & 0x33
            zx = (zx | (zx >> 2)) & 0x0F
            zy = (loc >> 1) & 0x55
            zy = (zy | (zy >> 1)) & 0x33
            zy = (zy | (zy >> 2)) & 0x0F
            return (x & ~7) + zx, (y & ~7) + zy
        return x, y
    if g <= 1:
        return x, y
    lin = y * gx + x
    grp_tiles = g * gy
    grp_id = lin // grp_tiles
    rem = lin % grp_tiles
    nx_base = grp_id * g
    grp_w = min(g, gx - nx_base)
    mx = nx_base + (rem % grp_w)
    my = rem // grp_w
    if (flags & k_no_serpentine) == 0 and (grp_id & 1) != 0:
        my = (gy - 1) - my
    return mx, my


def _lm_head_weight_reads(b: int, b_pad: int) -> int:
    """Exact mirror of encode_p7_lm_head{,_mtl4} dispatch selection."""
    if b_pad <= 16:
        return 1
    if 192 < b <= 256 and b_pad >= 256:
        return 1
    if 128 < b <= 192 and b_pad >= 192:
        return 1
    if b_pad >= 128 and (b_pad % 128) == 0:
        return 1
    if b_pad >= 64 and (b_pad % 64) == 0:
        return 1
    return b_pad // 32


def test_p03_woa_tgid_bijection_320_cases() -> None:
    cases = 0
    for grid_x in [1, 7, 15, 16, 17, 24, 80, 128]:
        for grid_y in [1, 2, 4, 5, 64]:
            for sk_tot in [1, 2, 3, 4]:
                for swz_g in [0, 8]:
                    n_grps = (grid_x + 15) // 16
                    gx_loc = min(grid_x, 16)
                    seen: set[tuple[int, int, int]] = set()
                    for tz in range(n_grps * sk_tot):
                        sk = (tz % sk_tot) if sk_tot > 1 else 0
                        grp = (tz // sk_tot) if sk_tot > 1 else tz
                        grp_w = min(16, grid_x - grp * 16)
                        for ty in range(grid_y):
                            for tx in range(gx_loc):
                                if tx >= grp_w:
                                    continue
                                lx, ly = _swizzle_tgid(tx, ty, grp_w, grid_y, swz_g)
                                nx = grp * 16 + lx
                                assert 0 <= nx < grid_x
                                assert 0 <= ly < grid_y
                                assert 0 <= sk < sk_tot
                                key = (sk, ly, nx)
                                assert key not in seen
                                seen.add(key)
                    assert len(seen) == grid_x * grid_y * sk_tot
                    cases += 1
    assert cases == 320


def test_p03_serpentine_and_morton_z_bijection() -> None:
    # Serpentine & no-serpentine across partial groups and odd/even M grids
    for gx in [1, 7, 10, 16, 28, 72, 80]:
        for gy in [1, 2, 3, 5, 8]:
            for g in [0, 1, 4, 8, 10, 12, 14, 16, 28, 40]:
                for flags in [0, 1]:
                    seen = {
                        _swizzle_tgid(tx, ty, gx, gy, g, flags)
                        for ty in range(gy)
                        for tx in range(gx)
                    }
                    assert len(seen) == gx * gy
                    assert all(0 <= mx < gx and 0 <= my < gy for mx, my in seen)

    # Verify serpentine actually flips odd panels when gy > 1 and gx > g
    # gx=20, gy=4, g=10 -> grp_tiles=40: (0,0) has lin=0 (grp 0, rem=0), (0,2) has lin=40 (grp 1, rem=0)
    _, my_even = _swizzle_tgid(0, 0, 20, 4, 10, flags=0)  # grp 0, rem=0 -> my=0
    _, my_odd_serp = _swizzle_tgid(0, 2, 20, 4, 10, flags=0)  # grp 1, rem=0 -> flipped to 3
    _, my_odd_noserp = _swizzle_tgid(0, 2, 20, 4, 10, flags=1)  # grp 1, rem=0 -> stays 0
    assert (my_even, my_odd_serp, my_odd_noserp) == (0, 3, 0)

    # Morton-Z 8x8 super-tile fallback bijection on Po2 & non-Po2 grids
    for gx in [1, 7, 8, 9, 15, 16, 28, 72, 80, 128]:
        for gy in [1, 7, 8, 9, 16, 24]:
            seen = {
                _swizzle_tgid(tx, ty, gx, gy, 0, flags=2)
                for ty in range(gy)
                for tx in range(gx)
            }
            assert len(seen) == gx * gy
            assert all(0 <= mx < gx and 0 <= my < gy for mx, my in seen)


def test_p03_p6_v3_short_odd_l_bijection_771_cases() -> None:
    cases = 0
    for seq_len in range(257):
        for gx in [1, 2, 3]:
            seen: set[tuple[int, int]] = set()
            for ty in range(seq_len):
                for tx in range(gx):
                    hh, qi = tx, ty
                    if gx == 2 and qi < (seq_len & ~1):
                        hh, qi = qi & 1, (qi & ~1) | hh
                    assert 0 <= hh < gx
                    assert 0 <= qi < seq_len
                    assert (hh, qi) not in seen
                    seen.add((hh, qi))
            assert len(seen) == gx * seq_len
            cases += 1
    assert cases == 771


def test_p03_pad_lm_head_b_eliminates_3x_5x_7x_all_256_batches() -> None:
    old_counts: dict[int, int] = {}
    for b in range(1, 257):
        old_bp = b if b <= 16 else _align_up(b, 32)
        r_old = _lm_head_weight_reads(b, old_bp)
        old_counts[r_old] = old_counts.get(r_old, 0) + 1

        new_bp = _pad_lm_head_b(b)
        assert new_bp >= b
        if b > 32:
            assert new_bp % 64 == 0
        assert _lm_head_weight_reads(b, new_bp) == 1

    assert old_counts == {1: 160, 3: 32, 5: 32, 7: 32}


def test_p03_p7_n_outermost_and_p5_q_tile_innermost_bijections() -> None:
    # p7 N-outermost raster bijection & consecutive M-tile weight reuse
    for gx in [1, 4, 17, 64]:
        for gy in [1, 2, 3, 5]:
            order = []
            for ty in range(gy):
                for tx in range(gx):
                    if gy > 1:
                        lin = ty * gx + tx
                        nx, my = lin // gy, lin % gy
                    else:
                        nx, my = tx, ty
                    order.append((nx, my))
            assert len(set(order)) == gx * gy
            assert all(0 <= nx < gx and 0 <= my < gy for nx, my in order)
            if gy > 1:
                # First gy consecutive TGs must all hit weight column tile n=0
                assert [n for n, _ in order[:gy]] == [0] * gy

    # p5_verify_indexer_bq16 q_tile innermost (x), split_id (y)
    for max_q_tiles in [1, 2, 4, 8]:
        for s_k in [1, 2, 4, 15]:
            for batch in [1, 2]:
                order_p5 = [
                    (tz, ty, tx)
                    for tz in range(batch)
                    for ty in range(s_k)
                    for tx in range(max_q_tiles)
                ]
                assert len(set(order_p5)) == batch * s_k * max_q_tiles
                if max_q_tiles > 1:
                    # First max_q_tiles consecutive TGs share split_id=0 and batch=0
                    assert [(b, sk) for b, sk, _ in order_p5[:max_q_tiles]] == [(0, 0)] * max_q_tiles


def test_p03_per_die_slc_working_sets_within_24_mib() -> None:
    # Analytical BF16 weight-panel + 128-row A-tile footprint (64*GN*K*2 + 64*K*2 or M-panel)
    # Check strictly <= 24.0 MiB/die (32 MiB SLC @ 75% budget) for all locked v3 G_N* widths.
    # For M=64 tile + BF16 weights + BF16 output slice (64*64*GN*2):
    cases = [
        ("wo_a",   16, 4096, 64),
        ("wq_a",   14, 5120, 64),
        ("wq_a28", 28, 5120, 64),
        ("wo_b",   10, 8192, 64),
        ("wo_b16", 16, 8192, 64),
        ("sh_w13", 12, 5120, 64),
        ("engram", 10, 6144, 64),
        ("wq_b",   16, 1280, 64),
    ]
    for name, gn, k, m_tile in cases:
        # MXFP8 weight (1B/elem + 1B/1024 scales) + BF16 A tile + BF16 C tile
        w_bytes = gn * 64 * k * 1 + ((gn * 64 + 31) // 32) * ((k + 31) // 32)
        a_bytes = m_tile * k * 2
        c_bytes = m_tile * gn * 64 * 2
        total_mib = (w_bytes + a_bytes + c_bytes) / MiB
        assert total_mib <= 24.0, f"{name} G_N={gn} exceeds 24 MiB/die: {total_mib:.3f} MiB"

    # Also verify wo_b G_N=40 exceeds 24 MiB under BF16 weights (confirming why RT2-D5 caps wo_b at 10/16)
    wo_b_40_bf16_mib = (40 * 64 * 8192 * 2 + 64 * 8192 * 2) / MiB
    assert wo_b_40_bf16_mib > 24.0


def test_p03_production_source_wiring_and_abi_invariants() -> None:
    p4_h = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.h").read_text()
    p4_mm = (NATIVE_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text()
    p4_msl = (NATIVE_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text()
    p5_msl = (NATIVE_ROOT / "shaders" / "p5_indexer_w0p1v2.metal").read_text()
    p5_mm = (NATIVE_ROOT / "indexer" / "indexer_w0p1v2_dispatch.mm").read_text()
    p6_h = (NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.h").read_text()
    p6_mm = (NATIVE_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm").read_text()
    p6_msl = (NATIVE_ROOT / "shaders" / "p6_csa2_w0p2v3.metal").read_text()
    p7_h = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h").read_text()
    p7_mm = (NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm").read_text()
    p7_msl = (NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text()
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()

    # 1. P4 ABI stays 192 B with _pad[0..1] preserved for UP1-P10
    assert "uint32_t _pad[12];" in p4_h
    assert "uint32_t swizzle_flags;" in p4_h
    assert "sizeof(P4DenseGemmArgs) == 192" in p4_h
    for sym in ("kP4SwizzleG10", "kP4SwizzleG12", "kP4SwizzleG14", "kP4SwizzleG16", "kP4SwizzleG28"):
        assert sym in p4_h
    assert "select_die_optimal_swizzle_g" in p4_mm
    assert "n_grps * sk" in p4_mm
    assert "tgid3.z % P.SK" in p4_msl
    assert "tgid3.z / P.SK" in p4_msl
    assert "uint2(16u, (P.M + uint(BM) - 1u) / uint(BM)), 8u" not in p4_msl
    assert "metal::deinterleave" in p4_msl
    assert "(grid.y - 1u) - my" in p4_msl

    # 2. P6 odd-L safe bit-swap behind env/dispatch flag
    assert "kP6FlagDiePairBitSwap" in p6_h
    assert "OMLX_V41_P6_DIE_PAIR_BITSWAP" in p6_mm
    assert "grid.x == 2u" in p6_msl and "uint(L) & ~1u" in p6_msl
    assert "p6_die_pair_bitswap_enabled()" in exec_mm

    # 3. P7 pad_lm_head_b + fail-closed guard + uint2 tgid + N-outermost
    assert "inline constexpr uint32_t pad_lm_head_b" in p7_h
    assert exec_mm.count("omlx::v41::codecs::pad_lm_head_b(") >= 2
    assert "B > 32u && (B_pad % 64u) != 0u" in p7_mm
    assert p7_mm.count("B > 32u && (B_pad % 64u) != 0u") == 2
    assert "uint2 tgid [[threadgroup_position_in_grid]],\n    uint2 grid [[threadgroups_per_grid]]" in p7_msl
    assert "nm_tgid = uint2(lin / grid.y, lin % grid.y);" in p7_msl
    assert "uint tgid_x [[threadgroup_position_in_grid]]" not in p7_msl.split("p7_head_sz12_bm128_8sg_2iter_dram")[1].split("p7_head_sz12_argmax_lse_final")[0]

    # 4. P5 verify_bq16 q_tile inside split_id
    bq16_body = p5_msl.split("kernel void p5_verify_indexer_bq16")[1].split("P5VerifyBq16TgMem tg;")[0]
    assert "const uint q_tile   = tgid.x;" in bq16_body
    assert "const uint split_id = tgid.y;" in bq16_body
    assert "MTLSizeMake(max_q_tiles, S_K, a.B)" in p5_mm

    # 5. Zero bfloat += in touched MSL files
    for name, src in [("p4", p4_msl), ("p5", p5_msl), ("p6", p6_msl), ("p7", p7_msl)]:
        # Strip line comments before scanning
        code = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
        assert not re.search(r"\bbfloat\b[^;]*\+=", code), f"Found forbidden bfloat += in {name}"
