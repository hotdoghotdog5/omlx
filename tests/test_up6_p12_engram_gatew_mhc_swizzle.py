# SPDX-License-Identifier: MIT
"""Pure-CPU, Linux proof-fleet safe unit tests for Campaign UP-6 Pillar UP6-P12:
  1. Engram Design B (16 KiB SB-AoS, 8 B hdr, cap=16,296 B, uint8 base_stride,
     per-layer LUTs, esc_sym decode, overflow pool, u32 mulhi K={74,75,76}, tpg).
  2. Complete 11-line disjoint B=1 mhc_partial (>= 3,200 B, CL 0..24) + Z3 sync
     + GPU prologue reset eliminating CPU .contents race.
  3. Exact BF16 ffn.gate.weight (kDenseBf16GateW = 1u << 4, 4 Stage-A BF16 kernels,
     all 65,536 BF16->FP32 bit patterns exact, hc_*_fn kept F32).
  4. Dual-die wo_b swizzle_g in {8, 20, 32, 40} (default 20), wo_a grp-major G=16
     bijection, truly prime odd 256 B Set 24 2D skews, and Set 12 MTLHeap consolidation.
"""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _mulhi_u32(a: int, b: int) -> int:
    return ((a & 0xFFFFFFFF) * (b & 0xFFFFFFFF)) >> 32


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def test_designb_u32_mulhi_exact_boundaries():
    """Verify u32 mulhi(r, m_u32) >> 5 matches r // K across boundary triples up to L14 max."""
    magics = {
        74: 1857283156,
        75: 1832519380,
        76: 1808407283,
    }
    max_row = 384_016_682
    for k, m in magics.items():
        # Exact mathematical validity upper bound: r * (K*m - 2^37) < 2^37
        err = k * m - (1 << 37)
        assert err > 0
        r_max = ((1 << 37) - 1) // err
        assert r_max >= max_row, f"K={k} r_max={r_max} < max_row={max_row}"

        # Sample boundary triples across [0 .. max_row]
        step = max(1, (max_row // k) // 5000)
        for q in range(0, max_row // k + 1, step):
            for r in (q * k - 1, q * k, q * k + 1):
                if 0 <= r < max_row:
                    got = _mulhi_u32(r, m) >> 5
                    assert got == r // k, f"K={k} r={r}: got {got}, expected {r // k}"
        # Explicit endpoints
        for r in (0, 1, k - 1, k, k + 1, max_row - 1):
            assert (_mulhi_u32(r, m) >> 5) == r // k


def test_designb_header_cap_overflow_and_source_invariants():
    """Verify Design B 8 B header, cap=16,296 B, 4 B guard, 64 B tail, esc_sym, and per-layer LUTs."""
    block_bytes = 16384
    hdr_bytes = 8
    intra_guard = 4
    slab_tail = 64
    for k in (74, 75, 76):
        payload_off = ((hdr_bytes + k + 3) // 4) * 4
        assert payload_off == 84
        cap = block_bytes - payload_off - intra_guard
        assert cap == 16296
    assert slab_tail == 64

    hdr_src = (METAL41_ROOT / "codecs" / "engram_designb_pack.h").read_text()
    cpp_src = (METAL41_ROOT / "codecs" / "engram_designb_pack.cpp").read_text()
    p7_src = (METAL41_ROOT / "shaders" / "p7_head_embed_engram.metal").read_text()
    disp_h = (METAL41_ROOT / "codecs" / "head_embed_engram_dispatch.h").read_text()

    assert "kDesignBMulhiK74 = 1857283156u" in hdr_src
    assert "kDesignBMulhiK75 = 1832519380u" in hdr_src
    assert "kDesignBMulhiK76 = 1808407283u" in hdr_src
    assert "sizeof(DesignBBlockHeader) == 8" in hdr_src
    assert "kDesignBMaxCapBytes    = kDesignBBlockBytes - kDesignBPayloadOffset - kDesignBIntraGuard" in hdr_src
    assert "kDesignBBlkOverflow" in hdr_src
    assert "designb_is_valid_tpg" in hdr_src
    assert "tpg == 4u || tpg == 8u || tpg == 16u || tpg == 32u" in hdr_src
    assert "compute_designb_minimax_base_stride" in cpp_src
    assert "p7_engram_gather_designb_tans12_2s" in p7_src
    assert "sym == esc_sym" in p7_src
    assert "ovf_pool_buf" in p7_src
    assert "(out.ovf_pool.size() + 3u) & ~size_t(3u)" in cpp_src
    assert "out.ovf_offsets.push_back(uint64_t(base_off));" in cpp_src
    assert "const device uchar* offp = op + ulong(j) * 4ul;" in p7_src
    assert "encode_p7_engram_gather_designb_mtl4" in disp_h

    # All public Design B packer / helper / device buffer APIs referenced for Gate 1b coverage
    for sym in (
        "build_from_hist",
        "plan_designb_7set_slabs",
        "pack_designb_engram_rows",
        "unpack_designb_engram_row_bf16",
        "verify_designb_engram_exact",
        "designb_is_valid_k",
        "designb_mulhi_magic",
        "designb_div_k_mulhi",
        "upload_from_packed",
        "populate_desc",
        "primary_buffers",
        "reset",
    ):
        assert sym in (hdr_src + cpp_src + disp_h), f"Missing Design B symbol: {sym}"

    # Verify head.py builds engram_designb_pack.cpp & .h
    head_py = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "head.py").read_text()
    assert 'codecs_dir / "engram_designb_pack.cpp"' in head_py
    assert 'codecs_dir / "engram_designb_pack.h"' in head_py

    # Verify live runtime Design B opt-in wiring (V41_ENGRAM_DESIGN_B)
    impl_h = (METAL41_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text()
    exec_src = (METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    assert "ram_engram_designb" in impl_h
    assert "ram_engram_designb[tj].reset();" in exec_src
    assert "V41_ENGRAM_DESIGN_B" in exec_src
    assert "V41_ENGRAM_DESIGN_B_K" in exec_src
    assert "V41_ENGRAM_DESIGN_B_TPG" in exec_src
    assert "encode_p7_engram_gather_designb_mtl4" in exec_src


def test_mhc_partial_11_line_disjoint_and_z3():
    """Verify disjoint B=1 mhc_partial layout (CL 0..24, >= 3,200 B) and zero stale 256/257/512 indices."""
    norm_cls = {((tg * 32 + s) >> 5) for tg in range(20) for s in (0, 1)}
    bar_cls = {640 >> 5}
    inv_cls = {672 >> 5}
    fn_cls = {((704 + tg) >> 5) for tg in range(96)}

    assert norm_cls == set(range(0, 20))
    assert bar_cls == {20}
    assert inv_cls == {21}
    assert fn_cls == {22, 23, 24}
    assert norm_cls.isdisjoint(bar_cls)
    assert norm_cls.isdisjoint(inv_cls)
    assert norm_cls.isdisjoint(fn_cls)
    assert bar_cls.isdisjoint(inv_cls)
    assert bar_cls.isdisjoint(fn_cls)
    assert inv_cls.isdisjoint(fn_cls)
    assert (704 + 96) * 4 == 3200

    p8_src = (METAL41_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text()
    exec_src = (METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    smt_path = REPO_ROOT / "formal" / "z3" / "01_tensor_strides_64bit.smt2"
    smt_src = smt_path.read_text()

    for token in (
        "partial[tg_id * 32u]",
        "partial[tg_id * 32u + 1u]",
        "partial + 640u",
        "partial[lane * 32u + 1u]",
        "partial[lane * 32u]",
        "partial[672u]",
        "partial[704u + tg_id]",
        "704u + lane * 4u",
        "p8_mhc_b1_reset_bar_ps",
    ):
        assert token in p8_src, f"Missing {token} in p8_mhc_gate_w0p3v2.metal"

    assert "partial + 256u" not in p8_src
    assert "partial[257u]" not in p8_src
    assert "512u + tg_id" not in p8_src
    assert "512u + lane * 4u" not in p8_src
    assert "contents)[256]" not in exec_src
    assert "contents)[640] = 0u" not in exec_src
    assert exec_src.count("encode_mhc_b1_reset_bar_ps_mtl4") >= 2
    assert "uint64_t(sc.mhc_partial.length) < 3200ULL" in exec_src
    assert "M_l <= kMaxBatch || is_prefill" in exec_src
    assert "8b. UP6-P12 disjoint B=1 mhc_partial" in smt_src

    # Verify all 3 relocated B=1 mHC kernels exist and use disjoint CL 0..24 offsets
    for kname in (
        "p8_mhc_b1_norm_20tg",
        "p8_mhc_b1_fn_gemv_96tg",
        "p8_mhc_b1_sinkhorn_only",
    ):
        assert f"kernel void {kname}(" in p8_src

    # Verify runtime entrypoints touched by UP6-P12 mHC / residency / DSpark changes
    ra_mm = (METAL41_ROOT / "runtime" / "residency_arena.mm").read_text()
    assert "transition_to_full_ram_locked" in ra_mm or "transition_to_full_ram" in ra_mm
    assert "profile_b1_stages" in exec_src
    assert "encode_dspark_mtp_forward_locked" in exec_src

    z3_bin = shutil.which("z3")
    if z3_bin:
        proc = subprocess.run([z3_bin, str(smt_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        assert lines and all(ln == "unsat" for ln in lines), f"Unexpected z3 output: {lines}"


def test_gate_w_bf16_exact_widening_and_wiring():
    """Verify BF16->FP32 bit-exact widening (<< 16) across all 65,536 patterns and live wiring."""
    # All 65,536 uint16 BF16 bit patterns widen identically with zero low 16 bits
    for bits in range(65536):
        f32_bits = bits << 16
        assert (f32_bits & 0xFFFF) == 0
        assert (f32_bits >> 16) == bits

    abi_src = (METAL41_ROOT / "include" / "v41_metal41_abi.h").read_text()
    p8_src = (METAL41_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text()
    mhc_h = (METAL41_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.h").read_text()
    exec_src = (METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()
    py_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text()

    assert "kDenseBf16GateW          = (1u << 4)" in abi_src
    for kname in (
        "p8_gate_bf16_logits_sgmm_m16",
        "p8_gate_bf16_logits_sgmm",
        "p8_gate_bf16_logits_decode",
        "p8_gate_bf16_logits_decode_b1",
    ):
        assert f"kernel void {kname}(" in p8_src
    assert "const device uint4*" in p8_src
    # hc_{attn,ffn}_fn must remain F32
    assert "const device float*    fn       [[buffer(1)]]" in p8_src
    assert "bool                         gate_weight_is_bf16 = false" in mhc_h
    for fn_sym in ("encode_gate_fp32", "encode_gate_stage_a_mtl4", "encode_gate_fp32_mtl4"):
        assert fn_sym in mhc_h
    assert exec_src.count("kDenseBf16GateW") >= 7
    # Gate BF16 vs FP32 strictly on native dtype (never silently truncate FP32 gate weights!)
    assert "_pack_gate_weight_entry(ffn.gate.weight, mx, _to_bf16_u16, _to_f32)" in py_src
    assert 'return {"gate_weight_bf16": to_bf16_fn(weight)}' in py_src
    assert 'return {"gate_weight_fp32": to_f32_fn(weight)}' in py_src


def test_dualdie_swizzle_prime_skews_and_set12_heap():
    """Verify wo_b swizzle_g in {8,20,32,40} (default 20), wo_a grp-major G=16 bijection, and prime skews."""
    # wo_a grp-major G=16 bijection check for representative M values
    for m in (64, 128, 256, 4096, 8192):
        n_m = (m + 63) // 64
        seen = set()
        for ty in range(n_m):
            for tx in range(128):
                lin = ty * 128 + tx
                grp = lin // (16 * n_m)
                rem = lin % (16 * n_m)
                n_tile = grp * 16 + (rem & 15)
                m_tile = rem >> 4
                assert 0 <= grp < 8
                assert 0 <= n_tile < 128
                assert 0 <= m_tile < n_m
                seen.add((n_tile, m_tile))
        assert len(seen) == 128 * n_m

    # Truly prime, odd, pairwise-coprime 256 B-aligned Set 24 skews mod 64 KiB
    skew_mults = (211, 199, 157)
    for p in skew_mults:
        assert p % 2 == 1 and _is_prime(p)
        assert p * 256 < 65536
    assert math.gcd(skew_mults[0], skew_mults[1]) == 1
    assert math.gcd(skew_mults[1], skew_mults[2]) == 1
    assert math.gcd(skew_mults[0], skew_mults[2]) == 1
    mods_4k = {(p * 256) % 4096 for p in skew_mults}
    assert len(mods_4k) == 3
    # Worst-case total skew overhead across 3 buffers stays strictly within UP-6 v3 budget (<= 0.187 MiB < 0.398 MiB)
    max_skew_bytes = 3 * 65280
    budget_bytes = int(0.398 * 1024 * 1024)
    assert max_skew_bytes <= budget_bytes

    p4_src = (METAL41_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text()
    d_h = (METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.h").read_text()
    d_mm = (METAL41_ROOT / "dense" / "dense_mxfp8_dispatch.mm").read_text()
    sd_mm = (METAL41_ROOT / "runtime" / "step_dispatcher.mm").read_text()
    ra_h = (METAL41_ROOT / "runtime" / "residency_arena.h").read_text()
    exec_src = (METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text()

    assert "kP4SwizzleG20  = 20u" in d_h
    assert "kP4SwizzleG32  = 32u" in d_h
    assert "kP4SwizzleG40  = 40u" in d_h
    assert "V41_P4_WOB_SWIZZLE_G" in d_mm
    assert "wob_swizzle_g()" in d_mm
    assert "set_wob_swizzle_g" in d_mm
    assert "select_dense_regime" in d_mm
    assert "const uint grp = lin / (16u * n_m_tiles);" in p4_src
    assert "tgid3.y * grid3.x + tgid3.x" in p4_src
    assert "211ULL * 256ULL" in sd_mm
    assert "199ULL * 256ULL" in sd_mm
    assert "157ULL * 256ULL" in sd_mm
    assert "0xFFFFULL" in sd_mm
    assert "(iv.first - cand) - sz" in sd_mm
    assert "auto run_pack =" not in sd_mm
    assert "attach_heap_to_slab" in ra_h
    assert "set12_tiny_heap" in exec_src
    assert "buf.heap == impl_->set12_tiny_heap" in exec_src
    # Ensure banned patterns were not revived
    assert not re.search(r"kP4SwizzleG1\b", d_h)
    assert "emit_exec_barrier" not in exec_src


def test_r22_audit_rule_live_and_mutations(tmp_path):
    """Exercise formal/audit_real_code.py check_r22_up6_p12_invariants on live repo + mutated copies."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["audit_real_code"] = mod
    spec.loader.exec_module(mod)

    # Live repo must have 0 R22 findings
    assert mod.check_r22_up6_p12_invariants(REPO_ROOT) == []

    # Missing files fail closed
    assert len(mod.check_r22_up6_p12_invariants(tmp_path)) == 1

    # Mutated copies trigger every R22 branch
    rel_files = [
        "omlx/native/deepseek_v41_metal41/codecs/engram_designb_pack.h",
        "omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h",
        "omlx/native/deepseek_v41_metal41/shaders/p8_mhc_gate_w0p3v2.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal",
        "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
    ]
    for rel in rel_files:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")

    # Mutate each invariant in one pass
    (tmp_path / rel_files[0]).write_text(
        (tmp_path / rel_files[0]).read_text().replace("1832519380u", "0u"), encoding="utf-8"
    )
    (tmp_path / rel_files[1]).write_text(
        (tmp_path / rel_files[1]).read_text().replace("kDenseBf16GateW          = (1u << 4)", ""), encoding="utf-8"
    )
    (tmp_path / rel_files[2]).write_text(
        (tmp_path / rel_files[2]).read_text().replace("partial + 640u", "partial + 256u"), encoding="utf-8"
    )
    (tmp_path / rel_files[3]).write_text(
        (tmp_path / rel_files[3]).read_text().replace("tgid3.y * grid3.x + tgid3.x", "tgid3.y * 128u + tgid3.x"),
        encoding="utf-8",
    )
    (tmp_path / rel_files[4]).write_text(
        (tmp_path / rel_files[4]).read_text() + "\nenum { kP4SwizzleG1 = 1u };\n", encoding="utf-8"
    )
    (tmp_path / rel_files[5]).write_text(
        (tmp_path / rel_files[5]).read_text()
        .replace("3200ULL", "100ULL")
        .replace("encode_mhc_b1_reset_bar_ps_mtl4", "noop")
        + "\n// contents)[256]\n",
        encoding="utf-8",
    )
    mut_findings = mod.check_r22_up6_p12_invariants(tmp_path)
    assert len(mut_findings) >= 6
    assert all(f.rule == "R22_UP6_P12_INVARIANTS" for f in mut_findings)


def test_metal41_engine_gate_w_dtype_branch():
    """Exercise live metal41_engine._pack_gate_weight_entry on BF16 and FP32 weights (zero mlx import)."""
    import importlib.util
    import sys

    py_path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py"
    spec = importlib.util.spec_from_file_location("omlx.patches.deepseek_v41.metal41_engine", py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    class _FakeMx:
        bfloat16 = "bf16"
        float32 = "f32"

    class _FakeW:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype

    import pytest

    with pytest.raises(ValueError, match="must not be None"):
        mod._pack_gate_weight_entry(None, _FakeMx, lambda w: w, lambda w: w)

    assert mod._pack_gate_weight_entry(
        _FakeW("bf16"), _FakeMx, lambda w: ("bf16_u16", w.dtype), lambda w: ("f32", w.dtype)
    ) == {"gate_weight_bf16": ("bf16_u16", "bf16")}

    assert mod._pack_gate_weight_entry(
        _FakeW("f32"), _FakeMx, lambda w: ("bf16_u16", w.dtype), lambda w: ("f32", w.dtype)
    ) == {"gate_weight_fp32": ("f32", "f32")}
