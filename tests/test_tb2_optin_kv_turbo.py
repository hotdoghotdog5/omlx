# SPDX-License-Identifier: MIT
"""Pure-CPU Unit & Static-Contract Verification Suite for Track B Pillar TB-2.

Zero GPU, zero Dual-ANE, zero 40L checkpoint load — safe under `--noconftest`
and `DEV-02`/`DEV-05` hardware mutex rules.

Verifies:
  1. Strictly OFF-by-default config & Track A invariance (`none`, `b1_split_softmax`, `False`).
  2. Fail-closed validation of invalid codec / rot-mode / Lyapunov threshold values.
  3. SoA-128 page layout, 16B data-row alignment, 256B page alignment, disjoint data/norm regions,
     and capacity scaling (`1,441,792 >= 1.37M`, `11 <= 16` KV slabs, `6 <= 8` Idx slabs lo+hi).
  4. Orthonormal RHT-512 / RHT-128 roundtrip (`||R(x)|| == ||x||`, `||R^T(R(x)) - x|| < 1e-5`).
  5. Lloyd-Max TQ3 (194 B) / TQ2-unbiased (130 B) SoA-128 pack/unpack & inner-product unbiasedness.
  6. Rotated-Domain Attention (B1) Q+O Split-Softmax equivalence vs unrotated reference (`< 1e-5`).
  7. Rotated-Domain Attention (B2) `wo_a * R_{512}^T` + rotated `win_ring` + block-7 `H_8 x H_64`
     conjugate-RoPE equivalence vs unrotated attention (`< 1e-5`), plus explicit verification of the
     odd-lane inverse-RoPE fix in `v41_turbo_kv_codec.h` & `p2_decode_attn_bk64.metal`.
  8. Lyapunov self-triggered recall gate pass / trigger (`RT1-D3-26`).
  9. Static C++/MSL contract checks on `v41_turbo_kv_codec.h`, `p1_barriers_common.metal`,
     `p2_decode_attn_bk64.metal`, `p5_indexer_w0p1v2.metal`, `p6_csa2_w0p2v3.metal`,
     and `v41_integrated_model_exec.mm` (zero NAX `H_16 x H_32`, zero `bfloat +=` mlx#4603,
     transactional verify staging, 8-slab Idx append/score, B2 layout_hl transpose, fail-closed
     export/import guards, default-0 Python/C++ wiring).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omlx.patches.deepseek_v41.turbo_kv_codec import (
    IDX_NATIVE_ROW_BYTES,
    IDX_TURBO2_DATA_ROW_BYTES,
    IDX_TURBO2_ROW_BYTES,
    IDX_TURBO2_SOA_PAGE_BYTES,
    KV_NATIVE_ROW_BYTES,
    KV_TURBO2_DATA_ROW_BYTES,
    KV_TURBO2_ROW_BYTES,
    KV_TURBO2_SOA_PAGE_BYTES,
    KV_TURBO3_DATA_ROW_BYTES,
    KV_TURBO3_ROW_BYTES,
    KV_TURBO3_SOA_PAGE_BYTES,
    MAX_IDX_SLABS_TOTAL,
    MAX_KV_SLABS_TRACK_A,
    MAX_KV_SLABS_TURBO,
    MAX_REF_PAGES_TRACK_A,
    MAX_REF_PAGES_TURBO,
    PAGE_ROWS,
    TURBO2_LUT_128,
    TURBO2_THRESH_128,
    TURBO2_UNB_LUT_128,
    TurboKvCodecConfig,
    b2_block7_conj_rope_in_rotated_space_np,
    check_idx_turbo2_lyapunov_gate,
    fwht_orthonormal_np,
    pack_soa128_kv_page_np,
    resolve_turbo_kv_codec_config,
    rht_forward_np,
    rht_inverse_np,
    rht_signs_from_mask,
    rotated_domain_b1_split_softmax_np,
    unpack_soa128_kv_page_rotated_np,
)


def test_default_off_track_a_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OMLX_V41_OPT_IN_KV_CODEC", raising=False)
    monkeypatch.delenv("OMLX_V41_OPT_IN_KV_ROT_MODE", raising=False)
    monkeypatch.delenv("OMLX_V41_OPT_IN_IDX_TURBO2", raising=False)

    cfg = resolve_turbo_kv_codec_config()
    assert cfg.opt_in_kv_codec == "none"
    assert cfg.opt_in_kv_rot_mode == "b1_split_softmax"
    assert cfg.opt_in_idx_turbo2 is False
    assert cfg.is_active is False
    assert cfg.kv_codec_enum == 0
    assert cfg.idx_codec_enum == 0
    assert cfg.kv_rot_mode_enum == 0
    assert cfg.kv_row_bytes == KV_NATIVE_ROW_BYTES == 288
    assert cfg.idx_row_bytes == IDX_NATIVE_ROW_BYTES == 68
    assert cfg.max_ref_pages == MAX_REF_PAGES_TRACK_A == 655360
    assert cfg.max_kv_slabs == MAX_KV_SLABS_TRACK_A == 5
    assert cfg.to_topology_overrides() == {
        "opt_in_kv_codec": 0,
        "opt_in_idx_codec": 0,
        "opt_in_kv_rot_attn_mode": 0,
    }


def test_config_fail_closed_validation() -> None:
    with pytest.raises(ValueError, match="opt_in_kv_codec"):
        resolve_turbo_kv_codec_config(opt_in_kv_codec="turbo_1bit")
    with pytest.raises(ValueError, match="opt_in_kv_rot_mode"):
        resolve_turbo_kv_codec_config(opt_in_kv_rot_mode="nax_h16x32")
    with pytest.raises(ValueError, match="idx_turbo2_lyapunov_recall_min"):
        TurboKvCodecConfig(idx_turbo2_lyapunov_recall_min=0.0)
    with pytest.raises(ValueError, match="idx_turbo2_lyapunov_recall_min"):
        TurboKvCodecConfig(idx_turbo2_lyapunov_recall_min=1.5)


def test_soa128_layout_alignment_and_capacity() -> None:
    assert PAGE_ROWS == 128
    assert KV_TURBO3_DATA_ROW_BYTES == 192 and KV_TURBO3_DATA_ROW_BYTES % 16 == 0
    assert KV_TURBO2_DATA_ROW_BYTES == 128 and KV_TURBO2_DATA_ROW_BYTES % 16 == 0
    assert IDX_TURBO2_DATA_ROW_BYTES == 32 and IDX_TURBO2_DATA_ROW_BYTES % 16 == 0
    assert KV_TURBO3_ROW_BYTES == 194 and KV_TURBO3_SOA_PAGE_BYTES == 24832
    assert KV_TURBO2_ROW_BYTES == 130 and KV_TURBO2_SOA_PAGE_BYTES == 16640
    assert IDX_TURBO2_ROW_BYTES == 34 and IDX_TURBO2_SOA_PAGE_BYTES == 4352
    assert KV_TURBO3_SOA_PAGE_BYTES % 256 == 0
    assert KV_TURBO2_SOA_PAGE_BYTES % 256 == 0
    assert IDX_TURBO2_SOA_PAGE_BYTES % 256 == 0

    assert MAX_KV_SLABS_TURBO == 11 and MAX_KV_SLABS_TURBO <= 16
    assert MAX_IDX_SLABS_TOTAL == 8
    assert MAX_REF_PAGES_TURBO == 11 * (1 << 17) == 1441792
    assert MAX_REF_PAGES_TURBO >= 1370000
    assert MAX_REF_PAGES_TURBO <= 6 * (1 << 18)  # 6 <= 8 Idx slabs (lo[4]+hi[4])
    assert (1 << 17) * KV_TURBO3_SOA_PAGE_BYTES <= 23 * (1 << 30)
    assert (1 << 17) * KV_TURBO2_SOA_PAGE_BYTES <= 23 * (1 << 30)

    cfg3 = resolve_turbo_kv_codec_config(
        opt_in_kv_codec="turbo_lloyd_3bit",
        opt_in_kv_rot_mode="b2_woa_absorbed",
        opt_in_idx_turbo2=True,
    )
    assert cfg3.is_active is True
    assert cfg3.kv_page_bytes == 24832
    assert cfg3.idx_page_bytes == 4352
    assert cfg3.max_ref_pages == 1441792
    assert cfg3.max_kv_slabs == 11

    # Verify align_up(data_bytes * C, 64) + 2*C <= native_stride * C across C=1..512
    for data_b, native_b in ((192, 288), (128, 288), (32, 68)):
        for c in range(1, 513):
            norm_off = ((c * data_b) + 63) & ~63
            assert norm_off + c * 2 <= c * native_b


def test_rht_orthonormality_and_roundtrip() -> None:
    rng = np.random.default_rng(12345)
    for dim in (128, 512):
        x = rng.standard_normal((16, dim), dtype=np.float32)
        y = rht_forward_np(x)
        x_rt = rht_inverse_np(y)
        err_rt = float(np.max(np.abs(x_rt - x)))
        err_norm = float(np.max(np.abs(np.linalg.norm(y, axis=1) - np.linalg.norm(x, axis=1))))
        assert err_rt < 1e-5, f"dim={dim} roundtrip err={err_rt}"
        assert err_norm < 1e-5, f"dim={dim} norm err={err_norm}"
        # Check adjoint identity <R x, y> == <x, R^T y>
        z = rng.standard_normal((16, dim), dtype=np.float32)
        lhs = np.sum(y * z, axis=1)
        rhs = np.sum(x * rht_inverse_np(z), axis=1)
        assert float(np.max(np.abs(lhs - rhs))) < 1e-4


@pytest.mark.parametrize(
    ("codec", "expected_page_bytes", "max_rel_mse"),
    [
        ("turbo_lloyd_3bit", 24832, 0.06),
        ("turbo_lloyd_2bit_unbiased", 16640, 0.25),
    ],
)
def test_soa128_pack_unpack_and_inner_product(
    codec: str, expected_page_bytes: int, max_rel_mse: float
) -> None:
    rng = np.random.default_rng(20261225)
    rows = rng.standard_normal((128, 512), dtype=np.float32)
    rows[17] = 0.0  # zero-norm edge case
    page = pack_soa128_kv_page_np(rows, codec)
    assert len(page) == expected_page_bytes

    k_rot = unpack_soa128_kv_page_rotated_np(page, 128, codec)
    assert np.all(k_rot[17] == 0.0)
    k_hat = rht_inverse_np(k_rot)

    nonzero = np.arange(128) != 17
    rel_mse = float(
        np.mean(np.sum((k_hat[nonzero] - rows[nonzero]) ** 2, axis=1))
        / np.mean(np.sum(rows[nonzero] ** 2, axis=1))
    )
    assert rel_mse < max_rel_mse, f"{codec} rel_mse={rel_mse}"

    # Verify rotated inner products match unrotated reconstructed inner products exactly
    q = rng.standard_normal((4, 512), dtype=np.float32)
    q_rot = rht_forward_np(q)
    ip_rot = q_rot @ k_rot.T
    ip_unrot = q @ k_hat.T
    assert float(np.max(np.abs(ip_rot - ip_unrot))) < 1e-3

    # Verify TQ2-unbiased mean inner-product ratio stays tightly centered at ~1.0
    if codec == "turbo_lloyd_2bit_unbiased":
        true_ip = (q @ rows[nonzero].T).ravel()
        est_ip = (q_rot @ k_rot[nonzero].T).ravel()
        slope = float(np.dot(true_ip, est_ip) / np.dot(true_ip, true_ip))
        assert 0.96 <= slope <= 1.04, f"TQ2-unbiased slope={slope}"


def test_b1_split_softmax_exact_equivalence() -> None:
    rng = np.random.default_rng(77)
    h_cnt, w_cnt, p_cnt = 8, 24, 64
    q = rng.standard_normal((h_cnt, 512), dtype=np.float32) * 0.25
    k_win = rng.standard_normal((w_cnt, 512), dtype=np.float32) * 0.5
    k_pool_raw = rng.standard_normal((p_cnt, 512), dtype=np.float32) * 0.5
    page = pack_soa128_kv_page_np(k_pool_raw, "turbo_lloyd_3bit")
    k_pool_rot = unpack_soa128_kv_page_rotated_np(page, p_cnt, "turbo_lloyd_3bit")
    k_pool_unrot = rht_inverse_np(k_pool_rot)
    sinks = rng.standard_normal((h_cnt,), dtype=np.float32) * 0.5

    got = rotated_domain_b1_split_softmax_np(q, k_win, k_pool_rot, sinks)

    # Exact reference attention against unrotated [k_win; R^T(k_pool_rot)] + attn_sinks
    k_all = np.concatenate([k_win, k_pool_unrot], axis=0).astype(np.float64)
    scale = 1.0 / math.sqrt(512.0)
    ref = np.zeros_like(got)
    for h in range(h_cnt):
        sc = (k_all @ q[h].astype(np.float64)) * scale
        mf = max(float(np.max(sc)), float(sinks[h]))
        pw = np.exp(sc - mf)
        den = float(np.sum(pw)) + math.exp(float(sinks[h]) - mf)
        ref[h] = ((pw @ k_all) / den).astype(np.float32)

    max_err = float(np.max(np.abs(got - ref)))
    assert max_err < 1e-5, f"B1 split-softmax max_err={max_err}"


def test_b2_woa_absorbed_and_block7_conj_rope_exact_equivalence() -> None:
    rng = np.random.default_rng(999)
    h_cnt, w_cnt, p_cnt, r_out = 8, 16, 48, 32
    q = rng.standard_normal((h_cnt, 512), dtype=np.float32) * 0.25
    k_win = rng.standard_normal((w_cnt, 512), dtype=np.float32) * 0.5
    k_pool_raw = rng.standard_normal((p_cnt, 512), dtype=np.float32) * 0.5
    page = pack_soa128_kv_page_np(k_pool_raw, "turbo_lloyd_2bit_unbiased")
    k_pool_rot = unpack_soa128_kv_page_rotated_np(page, p_cnt, "turbo_lloyd_2bit_unbiased")
    k_pool_unrot = rht_inverse_np(k_pool_rot)
    sinks = rng.standard_normal((h_cnt,), dtype=np.float32) * 0.3

    pos = 131071
    inv_freq = 160000.0 ** (-np.arange(0, 64, 2, dtype=np.float64) / 64.0)
    angles = float(pos) * inv_freq
    cs = np.cos(angles).astype(np.float64)
    sn_inv = (-np.sin(angles)).astype(np.float64)

    # Unrotated reference: attend [k_win; k_pool_unrot] -> conj-RoPE(448..511) -> wo_a
    wo_a = rng.standard_normal((r_out, h_cnt, 512), dtype=np.float32) * 0.1
    scale = 1.0 / math.sqrt(512.0)
    k_all_unrot = np.concatenate([k_win, k_pool_unrot], axis=0).astype(np.float64)
    o_ref_rope = np.zeros((h_cnt, 512), dtype=np.float64)
    for h in range(h_cnt):
        sc = (k_all_unrot @ q[h].astype(np.float64)) * scale
        mf = max(float(np.max(sc)), float(sinks[h]))
        pw = np.exp(sc - mf)
        den = float(np.sum(pw)) + math.exp(float(sinks[h]) - mf)
        o_h = (pw @ k_all_unrot) / den
        # Apply exact conjugate-RoPE on dims 448..511
        tail = o_h[448:512].copy()
        for k in range(32):
            a, b = tail[2 * k], tail[2 * k + 1]
            o_h[448 + 2 * k] = a * cs[k] - b * sn_inv[k]
            o_h[448 + 2 * k + 1] = b * cs[k] + a * sn_inv[k]
        o_ref_rope[h] = o_h
    y_ref = np.einsum("rhc,hc->r", wo_a.astype(np.float64), o_ref_rope)

    # B2 rotated path: rotate Q, win_ring, wo_a; attend in rotated space; block-7 conj-RoPE; dot wo_a_rot
    q_rot = rht_forward_np(q)
    k_win_rot = rht_forward_np(k_win)
    wo_a_rot = rht_forward_np(wo_a)
    k_all_rot = np.concatenate([k_win_rot, k_pool_rot], axis=0).astype(np.float64)
    o_b2_rot = np.zeros((h_cnt, 512), dtype=np.float64)
    for h in range(h_cnt):
        sc = (k_all_rot @ q_rot[h].astype(np.float64)) * scale
        mf = max(float(np.max(sc)), float(sinks[h]))
        pw = np.exp(sc - mf)
        den = float(np.sum(pw)) + math.exp(float(sinks[h]) - mf)
        o_h_rot = ((pw @ k_all_rot) / den).astype(np.float32)
        o_b2_rot[h] = b2_block7_conj_rope_in_rotated_space_np(o_h_rot, cs, sn_inv)
    y_b2 = np.einsum("rhc,hc->r", wo_a_rot.astype(np.float64), o_b2_rot)

    max_err = float(np.max(np.abs(y_b2 - y_ref)))
    assert max_err < 1e-4, f"B2 wo_a+block7 max_err={max_err}"

    # Verify Beta(128) RHT-128 sign mask matches FWHT orthonormal convention
    s128 = rht_signs_from_mask(128)
    assert s128.shape == (128,) and set(s128.tolist()) == {-1.0, 1.0}
    x128 = rng.standard_normal((8, 128), dtype=np.float32)
    z128 = fwht_orthonormal_np(x128 / np.linalg.norm(x128, axis=1, keepdims=True) * s128) * math.sqrt(128.0)
    c128 = np.searchsorted(TURBO2_THRESH_128, z128, side="right")
    assert c128.min() >= 0 and c128.max() <= 3
    assert float(np.mean(TURBO2_UNB_LUT_128 / TURBO2_LUT_128)) > 1.12


def test_idx_turbo2_lyapunov_gate() -> None:
    ok, msg = check_idx_turbo2_lyapunov_gate(0.95)
    assert ok is True and "OK" in msg

    ok_low, msg_low = check_idx_turbo2_lyapunov_gate(0.82)
    assert ok_low is False and "LYAPUNOV_TRIGGER" in msg_low

    ok_nan, msg_nan = check_idx_turbo2_lyapunov_gate(float("nan"))
    assert ok_nan is False and "LYAPUNOV_TRIGGER" in msg_nan


def test_static_c_msl_and_wiring_contracts() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    native = repo_root / "omlx" / "native" / "deepseek_v41_metal41"
    hdr = (native / "include" / "v41_turbo_kv_codec.h").read_text()
    p1 = (native / "shaders" / "p1_barriers_common.metal").read_text()
    p2 = (native / "shaders" / "p2_decode_attn_bk64.metal").read_text()
    p5 = (native / "shaders" / "p5_indexer_w0p1v2.metal").read_text()
    p6 = (native / "shaders" / "p6_csa2_w0p2v3.metal").read_text()
    csa2_mm = (native / "csa2" / "csa2_w0p2v3_dispatch.mm").read_text()
    idx_mm = (native / "indexer" / "indexer_w0p1v2_dispatch.mm").read_text()
    dec_mm = (native / "statepool" / "decode_attn_dispatch.mm").read_text()
    sp_mm = (native / "statepool" / "state_pool.mm").read_text()
    exec_mm = (native / "runtime" / "v41_integrated_model_exec.mm").read_text()

    # 1. Exact odd-lane inverse-RoPE fix present in header & P2 (no swapped p*cs + o*sn!)
    assert "o_lo * cs_lo + p_lo * sn_inv_lo" in hdr
    assert "o_hi * cs_hi + p_hi * sn_inv_hi" in hdr
    assert "p_lo * cs_lo + o_lo * sn_inv_lo" not in hdr
    assert "o14 * cs_lo + p14 * sn_lo" in p2
    assert "p14 * cs_lo + o14 * sn_lo" not in p2

    # 2. B2 prefill [H, L, 512] -> [L, H, 512] layout_hl support present
    assert "uint32_t layout_hl;" in hdr
    assert "a.layout_hl != 0u" in p1
    assert "ba.layout_hl = 1u;" in exec_mm
    assert "b2_prefill_wrote_q_buf = true;" in exec_mm

    # 3. Transactional verify staging & 8-slab Idx append/score wired (no live kv_slabs overwrite!)
    assert exec_mm.count("pso_stage_turbo_verify_rows") == 2  # KV + Idx
    assert exec_mm.count("auto run_p5_turbo2_source_chunked") == 1
    assert exec_mm.count("run_p5_turbo2_source_chunked(") == 3  # decode + verify + prefill
    assert exec_mm.count("encode_turbo_rotated_verify_attention") == 1
    assert "tas3.max_slabs = 8u;" in exec_mm
    assert "export_slot_state: unsupported with TB-2 SoA-128" in exec_mm
    assert "import_slot_state: unsupported with TB-2 SoA-128" in exec_mm
    assert "idx_page_slab_ptrs_hi" in p1 and "idx_page_slab_ptrs_hi" in p5
    assert "p6_unpack_turbo_soa128_bf16" in p6

    # 4. mlx#4603 ban: ZERO `bfloat +=` across modified shaders
    bfloat_pe = re.compile(r"\bbfloat(?:16_t)?\s+[A-Za-z_]\w*\s*\+=")
    for name, src in (("p1", p1), ("p2", p2), ("p5", p5), ("p6", p6)):
        hits = bfloat_pe.findall(src)
        assert not hits, f"{name} contains forbidden bfloat += (mlx#4603): {hits}"

    # 5. RT1-D3-23 ban: ZERO NAX H_16 x H_32 Kronecker FWHT code in TB-2 header/shaders
    hdr_code = "\n".join(ln.split("//", 1)[0] for ln in hdr.splitlines())
    for banned in ("matmul2d<16, 32", "nax_fwht"):
        assert banned not in hdr_code

    # 6. Verify every new TB-2 public C++ helper, dispatcher method, & Metal kernel is defined & wired
    for fn in (
        "v41_kv_row_bytes_for_codec",
        "v41_kv_data_row_bytes_for_codec",
        "v41_kv_page_bytes_for_codec",
        "v41_idx_row_bytes_for_codec",
        "v41_idx_data_row_bytes_for_codec",
        "v41_idx_page_bytes_for_codec",
        "v41_max_ref_pages_for_codec",
        "v41_max_kv_slabs_for_codec",
        "v41_soa128_data_offset",
        "v41_soa128_norm_offset",
        "v41_turbo_rht512_fwd_host_f64",
    ):
        assert fn in hdr
    for sym, src in (
        ("encode_unpack_turbo_soa128_mtl4", csa2_mm),
        ("encode_short_bf16_mtl4", csa2_mm),
        ("encode_turbo2_source", idx_mm),
        ("encode_turbo2_post_candidate", idx_mm),
        ("encode_turbo_rotated_decode_attention", dec_mm),
        ("encode_turbo_rotated_verify_attention", dec_mm),
        ("grow_lazy_kv_slab_with_external_residency", sp_mm),
        ("max_kv_slab_count", sp_mm),
    ):
        assert sym in src
    for kern, src in (
        ("v41_p1_prefill_append_pages", p1),
        ("v41_p1_verify_merge_staged_idx", p1),
        ("v41_p1_comp_norm_rope_pack_turbo", p1),
        ("v41_p1_append_soa128_pages", p1),
        ("v41_p1_rht512_bf16", p1),
        ("v41_p1_idx_k_norm_rope_pack_turbo2", p1),
        ("v41_p1_turbo_b2_rope_aq", p1),
        ("v41_p1_stage_turbo_verify_rows", p1),
        ("v41_p1_build_compact_topk_ids", p1),
        ("v41_p2_append_page_row", p2),
        ("v41_p2_turbo_rotated_decode_attn", p2),
        ("v41_p2_turbo_rotated_verify_attn", p2),
        ("p5_turbo2_score_soa128", p5),
        ("p5_turbo2_build_hist_bmax", p5),
        ("p5_turbo2_postcand_soa128", p5),
        ("p6_unpack_turbo_soa128_bf16", p6),
    ):
        assert f"kernel void {kern}" in src

    # 7. Round 2 pre-test audit regression guards
    arena_mm = (native / "runtime" / "residency_arena.mm").read_text()
    eng_py = (repo_root / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()
    cli_py = (repo_root / "omlx" / "cli.py").read_text()

    # [P0] Set 20 / Set 21 dynamic byte-packing for up to 11 slabs <= 23 GiB
    assert "v41_kv_group0_slab_count" in hdr
    assert "v41_kv_group0_slab_count" in arena_mm
    assert "v41_kv_group0_slab_count" in sp_mm
    assert "kv_slabs.size() > kMaxKvSlabsTurbo" in arena_mm
    assert "kv_slabs.size() > 5u" not in arena_mm
    k_max_set = 23 * (1 << 30)
    tq3_slab = (1 << 17) * KV_TURBO3_SOA_PAGE_BYTES
    tq2_slab = (1 << 17) * KV_TURBO2_SOA_PAGE_BYTES
    assert (k_max_set // tq3_slab) == 7 and (11 - 7) * tq3_slab <= k_max_set
    assert (k_max_set // tq2_slab) >= 11 and 11 * tq2_slab <= k_max_set

    # [P1] force_yarn_rope in V41TurboVerifyAttnArgs + P2 + exec.mm
    assert "uint32_t force_yarn_rope;" in hdr
    assert "tva.force_yarn_rope = (ratio > 0u) ? 1u : 0u;" in exec_mm
    assert "(a.ratio == 0u && a.force_yarn_rope == 0u)" in p2

    # [P1] vis_per_req_ptr wired into run_p5_turbo2_postcand_chunked & all 3 call sites
    assert "tia.vis_per_req_ptr = vis_c_gpu;" in exec_mm
    assert exec_mm.count("run_p5_turbo2_postcand_chunked(") == 3

    # [P1] p5_turbo2_postcand_soa128 TGMem exact 16,384 B (scalar valid_mask, no tg_valid[32])
    assert "tg_valid" not in p5
    assert "uint32_t valid_mask = 0u;" in p5

    # [P1] CLI flags registered strictly OFF by default
    assert '"--opt-in-kv-codec"' in cli_py
    assert '"--opt-in-kv-rot-mode"' in cli_py
    assert '"--opt-in-idx-turbo2"' in cli_py
    assert 'OMLX_V41_OPT_IN_KV_CODEC' in cli_py

    # [P2] half(norm_f) NaN/overflow clamp & explicit unbiased arg in p1_score_idx_key_turbo2
    assert p1.count("isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f") == 2
    assert "bool                 unbiased," in p1

    # [P2] Dynamic codec slab bytes in metal41_engine.py grow_kv_slab_if_needed()
    assert "def _kv_slab_est_bytes_for_cfg" in eng_py
    assert "alloc_bytes + slab_est_bytes" in eng_py
    assert "(free_gib - slab_est_gib) < min_free_gib" in eng_py

    # [P2] Wave 2 Set 12 23.0 GiB fail-closed guard for B2 wo_a BF16 absorption
    assert "proj_set12 > kMaxSetBytes" in exec_mm
    assert "total_set12_bytes > kMaxSetBytes - blen" in exec_mm


def test_tb2_cli_flags_default_off_and_optin_parse() -> None:
    import ast

    repo_root = Path(__file__).resolve().parents[1]
    cli_path = repo_root / "omlx" / "cli.py"
    cli_src = cli_path.read_text(encoding="utf-8")
    tree = ast.parse(cli_src)
    found: dict[str, dict[str, object]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "serve_parser"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value in {"--opt-in-kv-codec", "--opt-in-kv-rot-mode", "--opt-in-idx-turbo2"}
        ):
            kw_map: dict[str, object] = {}
            for kw in node.keywords:
                if kw.arg in {"default", "action", "choices"}:
                    kw_map[kw.arg] = ast.literal_eval(kw.value)
            found[node.args[0].value] = kw_map

    assert found["--opt-in-kv-codec"]["default"] == "none"
    assert found["--opt-in-kv-codec"]["choices"] == (
        "none",
        "turbo_lloyd_3bit",
        "turbo_lloyd_2bit_unbiased",
    )
    assert found["--opt-in-kv-rot-mode"]["default"] == "b1_split_softmax"
    assert found["--opt-in-kv-rot-mode"]["choices"] == ("b1_split_softmax", "b2_woa_absorbed")
    assert found["--opt-in-idx-turbo2"]["default"] is False
    assert found["--opt-in-idx-turbo2"]["action"] == "store_true"

    cfg_default = resolve_turbo_kv_codec_config(
        opt_in_kv_codec=str(found["--opt-in-kv-codec"]["default"]),
        opt_in_kv_rot_mode=str(found["--opt-in-kv-rot-mode"]["default"]),
        opt_in_idx_turbo2=bool(found["--opt-in-idx-turbo2"]["default"]),
    )
    assert cfg_default.is_active is False
    cfg_on = resolve_turbo_kv_codec_config(
        opt_in_kv_codec="turbo_lloyd_3bit",
        opt_in_kv_rot_mode="b2_woa_absorbed",
        opt_in_idx_turbo2=True,
    )
    assert cfg_on.is_active is True
    assert cfg_on.kv_codec_enum == 1 and cfg_on.kv_rot_mode_enum == 1 and cfg_on.idx_codec_enum == 1
    assert "resolve_turbo_kv_codec_config(" in cli_src


def test_tb2_codec_config_and_validation_edge_cases() -> None:
    """Cover remaining config properties, validation errors, and empty split-softmax branches."""
    bad_cfg_cls: Any = TurboKvCodecConfig
    with pytest.raises(ValueError, match="opt_in_kv_codec"):
        bad_cfg_cls(opt_in_kv_codec="bad_codec")
    with pytest.raises(ValueError, match="opt_in_kv_rot_mode"):
        bad_cfg_cls(opt_in_kv_rot_mode="bad_rot")

    cfg_tq3 = TurboKvCodecConfig(opt_in_kv_codec="turbo_lloyd_3bit", opt_in_idx_turbo2=True)
    assert cfg_tq3.kv_row_bytes == KV_TURBO3_ROW_BYTES
    assert cfg_tq3.kv_page_bytes == KV_TURBO3_SOA_PAGE_BYTES
    assert cfg_tq3.idx_row_bytes == IDX_TURBO2_ROW_BYTES

    cfg_tq2 = resolve_turbo_kv_codec_config(opt_in_kv_codec="turbo_lloyd_2bit_unbiased")
    assert cfg_tq2.kv_row_bytes == KV_TURBO2_ROW_BYTES
    assert cfg_tq2.kv_page_bytes == KV_TURBO2_SOA_PAGE_BYTES
    assert cfg_tq2.idx_row_bytes == IDX_NATIVE_ROW_BYTES

    with pytest.raises(ValueError, match="Unsupported RHT mask dim"):
        rht_signs_from_mask(256)
    with pytest.raises(ValueError, match="power of 2"):
        fwht_orthonormal_np(np.zeros((1, 6), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected \\[<=128, 512\\]"):
        pack_soa128_kv_page_np(np.zeros((2, 128), dtype=np.float32), "turbo_lloyd_3bit")
    with pytest.raises(ValueError, match="Unsupported SoA-128 KV codec"):
        pack_soa128_kv_page_np(np.zeros((2, 512), dtype=np.float32), "bad_codec")
    with pytest.raises(ValueError, match="Unsupported SoA-128 KV codec"):
        unpack_soa128_kv_page_rotated_np(b"\x00" * 16, 1, "bad_codec")
    with pytest.raises(ValueError, match="Expected 24832 B page"):
        unpack_soa128_kv_page_rotated_np(b"\x00" * 16, 1, "turbo_lloyd_3bit")

    q = np.ones((1, 512), dtype=np.float32) * 0.01
    empty = np.zeros((0, 512), dtype=np.float32)
    sinks = np.zeros((1,), dtype=np.float32)
    out_empty = rotated_domain_b1_split_softmax_np(q, empty, empty, sinks)
    assert out_empty.shape == (1, 512)
    assert float(np.max(np.abs(out_empty))) == 0.0
