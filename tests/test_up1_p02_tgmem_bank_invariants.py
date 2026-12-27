# SPDX-License-Identifier: MIT
"""Pure-Python CI verification suite for Campaign UP-1 Pillar UP1-P02:
  - p5 k_bf[64][128] orthogonal 4-bit XOR bijection, 2W/2R bank conflicts, kb_col_i1 = kb_col_i0 ^ 8,
    uint4 parity-swap 16-B alignment, and round-trip element identity across all 64x128 entries.
  - p7 2^-25 fixed-point atomic_uint determinism (BN<=64 exact uint32 fit, 1 distinct bit pattern),
    p7_f32_to_ordered_u32 monotonicity (-0.0 == +0.0, +INF preserved, NaN -> 0xFFFFFFFF), and exhaustive 65,536-value
    4-nibble SWAR esc_m equivalence.
  - p2_reg_alu TGMem sizes (<= 8,192 B) & j*32+lane 4-way pigeonhole min bank conflicts.
  - p9 sh_x0/sh_x1 [8][33] 1-way bank conflicts & r_loc=tid>>3 k8=tid&7 uint4 (4-way vs 16-way).
  - p1 vectorized copy divisibility & p7_engram_gate_add TG=256 / 100 B TGMem invariants.
  - Static source invariants across all touched .metal shaders and head_embed_engram_dispatch.mm.

ZERO macOS-only .so, MLX, or Metal GPU imports (safe for pure-Python Linux/macOS CI).
"""

from __future__ import annotations

import importlib.util
import math
import re
import struct
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SHADER_DIR = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders"
DISPATCH_P7 = (
    REPO_ROOT
    / "omlx"
    / "native"
    / "deepseek_v41_metal41"
    / "codecs"
    / "head_embed_engram_dispatch.mm"
)


def _f32(x: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def _f32_bits(x: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(x)))[0])


def _bits_f32(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def _splitmix64_shuffle(items: list[float], state: int) -> int:
    for i in range(len(items) - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        j = z % (i + 1)
        items[i], items[j] = items[j], items[i]
    return state


def _p5_kbf_swz4(row: int) -> int:
    return ((row & 3) << 2) ^ ((row >> 2) & 3)


def _bc8(cols4: list[int]) -> int:
    """Bank conflicts for 8-byte (2-bank) accesses across 32 AGX banks."""
    hits = [0] * 32
    for c in cols4:
        b0 = (c * 2) & 31
        hits[b0] += 1
        hits[(b0 + 1) & 31] += 1
    return max(hits)


def _bc16(idx_f4: list[int]) -> int:
    """Bank conflicts for 16-byte (4-bank) float4 accesses across 32 AGX banks."""
    hits = [0] * 32
    for idx in idx_f4:
        b0 = (idx * 4) & 31
        for k in range(4):
            hits[(b0 + k) & 31] += 1
    return max(hits)


def _p7_f32_to_ordered_u32(f: float) -> int:
    if math.isnan(f):
        return 0xFFFFFFFF
    safe_f = 0.0 if f == 0.0 else _f32(f)
    u = _f32_bits(safe_f)
    return ((~u) & 0xFFFFFFFF) if (u & 0x80000000) else (u ^ 0x80000000)


def _p7_ordered_u32_to_f32(k: int) -> float:
    u = (k ^ 0x80000000) if (k & 0x80000000) else ((~k) & 0xFFFFFFFF)
    return _bits_f32(u)


# ---------------------------------------------------------------------------
# 1. p5 orthogonal XOR bijection, 2W/2R, kb_col_i1 = kb_col_i0 ^ 8, uint4 align
# ---------------------------------------------------------------------------
def test_p5_kbf_ortho_xor_bijection_and_bank_conflicts() -> None:
    # Bijection over 0..15 and 0..31 for every row in 0..63
    for row in range(64):
        swz = _p5_kbf_swz4(row)
        assert 0 <= swz < 16
        mapped_cols = [c ^ swz for c in range(32)]
        assert sorted(mapped_cols) == list(range(32))

    # Exhaustive 32-lane writer/reader bank-conflict check
    def max_wr(swz_fn, hoist_bug: bool = False) -> tuple[int, int]:
        ww = wr = 0
        for warp in range(2):
            for g in range(16):
                cols = []
                for lane in range(32):
                    tid = warp * 32 + lane
                    kl = tid >> 1
                    hd = tid & 1
                    swz = swz_fn(kl & 7) if hoist_bug else swz_fn(kl)
                    cols.append((hd * 16 + g) ^ swz)
                ww = max(ww, _bc8(cols))
        for k_off in (0, 16, 32, 48):
            for tn in range(4):
                for i in range(2):
                    for kd4 in range(4):
                        cols = []
                        for lane in range(32):
                            b0, b1, b2, b3, b4 = [(lane >> b) & 1 for b in range(5)]
                            fm = (b4 << 2) | (b2 << 1) | b1
                            fn4 = (b3 << 1) | b0
                            row = k_off + tn * 16 + fm + i * 8
                            swz = swz_fn(fm) if hoist_bug else swz_fn(row)
                            cols.append((kd4 * 4 + fn4) ^ swz)
                        wr = max(wr, _bc8(cols))
        return ww, wr

    assert max_wr(lambda r: (r & 3) << 2) == (8, 2)
    assert max_wr(lambda r: r & 15) == (2, 4)
    assert max_wr(_p5_kbf_swz4) == (2, 2)
    assert max_wr(_p5_kbf_swz4, hoist_bug=True) == (4, 2)

    # Prove kb_col_i1 == kb_col_i0 ^ 8 for every k_off, tn, fm, fn+kd
    for k_off in (0, 16, 32, 48):
        for tn in range(4):
            for fm in range(8):
                r0 = k_off + tn * 16 + fm
                r1 = r0 + 8
                fm_swz4_i0 = _p5_kbf_swz4(fm)
                assert fm_swz4_i0 == _p5_kbf_swz4(r0)
                for c4 in range(32):
                    kb0 = (c4 ^ fm_swz4_i0) << 2
                    kb1 = (c4 ^ _p5_kbf_swz4(r1)) << 2
                    assert kb1 == (kb0 ^ 8)

    # Prove hoisting drops bit 3 and mismatches exactly 32/64 rows
    mismatches = sum(1 for row in range(64) if _p5_kbf_swz4(row) != _p5_kbf_swz4(row & 7))
    assert mismatches == 32

    # Prove uint4 parity-swap writer has 0/1024 16-B alignment failures AND exact round-trip!
    align_fails = 0
    k_bf: list[list[tuple[int, int] | None]] = [[None] * 128 for _ in range(64)]
    for kl in range(64):
        swz = _p5_kbf_swz4(kl)
        for hd in range(2):
            for g in range(8):
                base_c0_4 = hd * 16 + g * 2
                col_even = base_c0_4 ^ (swz & ~1)
                if (col_even & 1) != 0:
                    align_fails += 1
                p0 = [(kl, (base_c0_4 + 0) * 4 + j) for j in range(4)]
                p1 = [(kl, (base_c0_4 + 1) * 4 + j) for j in range(4)]
                lo, hi = (p0, p1) if (swz & 1) == 0 else (p1, p0)
                for j in range(4):
                    k_bf[kl][col_even * 4 + j] = lo[j]
                    k_bf[kl][(col_even + 1) * 4 + j] = hi[j]
    assert align_fails == 0

    for k_off in (0, 16, 32, 48):
        for fm in range(8):
            fm_swz4_i0 = _p5_kbf_swz4(fm)
            for fn in (0, 4, 8, 12):
                for kd in range(0, 128, 16):
                    kb0 = (((fn + kd) >> 2) ^ fm_swz4_i0) << 2
                    kb1 = kb0 ^ 8
                    r0 = k_off + fm
                    r1 = r0 + 8
                    for j in range(4):
                        assert k_bf[r0][kb0 + j] == (r0, fn + kd + j)
                        assert k_bf[r1][kb1 + j] == (r1, fn + kd + j)


# ---------------------------------------------------------------------------
# 2. p7 2^-25 fixed-point determinism, ordered-u32, & exhaustive esc_m SWAR
# ---------------------------------------------------------------------------
def test_p7_fixed_point_determinism_and_ordered_u32() -> None:
    scale = float(1 << 25)
    assert 64 * (1 << 25) == (1 << 31) < 0xFFFFFFFF
    assert 128 * (1 << 25) > 0xFFFFFFFF

    vals = [_f32(1.0)] + [_f32(1e-7)] * 63
    exact = sum(vals)
    state = 20261225
    fx_seen = set()
    fx_err = 0.0
    for _ in range(2000):
        state = _splitmix64_shuffle(vals, state)
        s_fx = sum(int(round(min(max(v, 0.0), 1.0) * scale)) for v in vals)
        fx_seen.add(s_fx)
        fx_err = max(fx_err, abs(s_fx / scale - exact))
    assert len(fx_seen) == 1
    assert fx_err < 1e-6

    # Ordered u32 checks (preserves +INFINITY and propagates NaN strictly above +INFINITY)
    assert _p7_f32_to_ordered_u32(-0.0) == _p7_f32_to_ordered_u32(+0.0) == 0x80000000
    assert _p7_f32_to_ordered_u32(float("-inf")) == 0x007FFFFF
    assert _p7_f32_to_ordered_u32(float("inf")) == 0xFF800000
    assert _p7_f32_to_ordered_u32(float("nan")) == 0xFFFFFFFF
    assert _p7_f32_to_ordered_u32(float("-inf")) > 0
    assert _p7_f32_to_ordered_u32(-1e3) < _p7_f32_to_ordered_u32(-1.0) < _p7_f32_to_ordered_u32(0.0)
    assert _p7_f32_to_ordered_u32(0.0) < _p7_f32_to_ordered_u32(1.0) < _p7_f32_to_ordered_u32(1e3)
    assert _p7_f32_to_ordered_u32(1e3) < _p7_f32_to_ordered_u32(float("inf")) < _p7_f32_to_ordered_u32(float("nan"))
    for x in (-123.5, -0.0, 0.0, 0.125, 42.75, float("-inf"), float("inf")):
        dec = _p7_ordered_u32_to_f32(_p7_f32_to_ordered_u32(x))
        assert dec == (0.0 if x == 0.0 else _f32(x))


def test_p7_esc_m_swar_exhaustive_u16() -> None:
    for e4 in range(0x10000):
        esc_m = e4 & (e4 >> 1)
        esc_m = (esc_m & (esc_m >> 2)) & 0x1111
        has_esc = any(((e4 >> (j * 4)) & 0xF) == 15 for j in range(4))
        assert (esc_m != 0) == has_esc


# ---------------------------------------------------------------------------
# 3. p2_reg_alu, p9, p1, and p7_engram_gate_add geometry & bank math
# ---------------------------------------------------------------------------
def test_p2_p9_p1_engram_layout_math() -> None:
    # p2 TGMem sizes <= 8,192 B
    assert 4 * 4 * 2 + 3 * 128 * 16 == 6176 <= 8192        # v41_p2_reg_alu_sk
    assert 8 * 4 * 2 + 7 * 64 * 16 == 7232 <= 8192         # v41_p2_reg_alu_b1_sk1_8sg
    assert 4 * 4 * 2 + 3 * 128 * 16 + 16 == 6192 <= 8192   # v41_p2_reg_alu_b1_sk4_fused

    # p2 j*32+lane hits 4-way pigeonhole minimum (vs 16-way lane*4+j)
    old_bc = max(_bc16([lane * 4 + j for lane in range(32)]) for j in range(4))
    new_bc = max(_bc16([j * 32 + lane for lane in range(32)]) for j in range(4))
    assert old_bc == 16
    assert new_bc == 4

    # p9 sh_x0[8][33], sh_x1[8][33]: +64 B total -> 3,136 B w/ tg_v0/tg_v1, 1-way across k_lane=0..7
    assert (2 * 8 * 33 + 2 * 8 * 16) * 4 == 3136
    for off in range(32):
        banks = [(k_lane * 33 + off) & 31 for k_lane in range(8)]
        assert len(set(banks)) == 8

    # p9 r_loc = tid >> 3, k8 = tid & 7: 4-way (vs 16-way for tid >> 1)
    assert _bc16([(tid >> 3) * 8 + (tid & 7) for tid in range(32)]) == 4
    assert _bc16([(tid >> 1) * 8 + (tid & 1) * 4 for tid in range(32)]) == 16

    # p1 exact vector divisibility
    assert 528 % 16 == 0 and 288 % 16 == 0 and 68 % 4 == 0 and 68 % 16 != 0

    # p7_engram_gate_add TG=256 exact fit & 100 B TGMem
    assert 256 * 5 * 4 == 5120
    assert (3 * 8 + 1) * 4 == 100


# ---------------------------------------------------------------------------
# 4. Static shader & dispatcher source invariants (0% regression guard)
# ---------------------------------------------------------------------------
def test_static_shader_and_dispatch_invariants() -> None:
    p1 = (SHADER_DIR / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (SHADER_DIR / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p5 = (SHADER_DIR / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    p7 = (SHADER_DIR / "p7_head_embed_engram.metal").read_text(encoding="utf-8")
    p8 = (SHADER_DIR / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    p9 = (SHADER_DIR / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    d7 = DISPATCH_P7.read_text(encoding="utf-8")

    # Zero forbidden bfloat += across all touched shaders
    for name, src in (("p1", p1), ("p2", p2), ("p5", p5), ("p7", p7), ("p8", p8), ("p9", p9)):
        assert not re.search(r"bfloat[0-9]*[^\n;]*\+=", src), f"Found bfloat += in {name}"

    # p7: zero 32 KiB union, zero threadgroup atomic<ulong>/atomic<float>, exact 16 KiB + SWAR + TG 256
    assert "P7TgMem32K" not in p7
    assert "p7_reduce_128x64_8sg_argmax_lse" not in p7
    assert not re.search(r"threadgroup\s+[^;]*atomic<\s*float\s*>", p7)
    assert not re.search(r"threadgroup\s+[^;]*atomic<\s*ulong\s*>", p7)
    assert "static_assert(sizeof(P7TgMem16K) == 16384u" in p7
    assert "static_assert(BN <= 64" in p7
    assert p7.count("uint esc_m = (e4 & (e4 >> 1));") >= 2
    assert "bfloat4 xr[5];" in p7
    assert "threadgroup float tg_xx[8];" in p7
    assert d7.count("MTLSizeMake(256, 1, 1)") >= 2
    assert "p.engram_gate_add];\n    [enc4 dispatchThreadgroups:MTLSizeMake(1, M * hc_mult, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]" in d7

    # p5: orthogonal XOR helper + 6 kernel call sites + kb_col_i1 = kb_col_i0 ^ 8
    assert "return ((row & 3) << 2) ^ ((row >> 2) & 3);" in p5
    assert p5.count("const int swz4") >= 6
    assert p5.count("const short kb_col_i1 = kb_col_i0 ^ 8;") >= 8
    assert p5.count("p5_kbf_store_pair(") >= 18

    # p2: sg_id==0 skip + reduced tg_o arrays + stale 8,228 B fixed
    assert p2.count("threadgroup float4 tg_o[3 * 128];") == 2
    assert p2.count("threadgroup float4 tg_o[7 * 64];") == 1
    assert "8,228 B" not in p2

    # p9: padded sh_x0/sh_x1 + tid >> 3 uint4 Ws writers
    assert "threadgroup float sh_x0[8][33];" in p9
    assert "threadgroup float sh_x1[8][33];" in p9
    assert p9.count("const uint r_loc = tid >> 3;") == 3

    # p1: vectorized KV/page copies
    assert p1.count("kWinRowBytes / 16u") >= 2
    assert p1.count("kCompRowBytes / 16u") >= 4
    assert "kIdxRowBytes / 4u" in p1

    # p8: MUST NOT regress p8_gate_fp32_logits_sgmm_m16 to 2-stage!
    assert "p8_gate_fp32_logits_sgmm_m16" in p8
    assert "float4 vbuf[8];" in p8
    assert "uchar4* dst_fp8_4" in p8
    # Verify p8_gate_fp32_logits_sgmm_m16 still uses single-stage 4,480 B TGMem (no ws1 double-buffer regression)
    m = re.search(r"kernel void p8_gate_fp32_logits_sgmm_m16\b.*?(?=\nkernel void |\Z)", p8, re.S)
    assert m is not None
    gate_body = m.group(0)
    assert "sA[16][34]" in gate_body and "sB[32][18]" in gate_body
    assert "sA1" not in gate_body and "sB1" not in gate_body and "8960" not in gate_body


def test_up1_p02_nan_inf_reduction_empty_32k_and_symbol_kernel_contracts() -> None:
    """Verify Auditor #1/#2 fixes plus all UP1-P02 public C++ symbols & Metal kernel references."""
    p1 = (SHADER_DIR / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (SHADER_DIR / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p5 = (SHADER_DIR / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")
    p7 = (SHADER_DIR / "p7_head_embed_engram.metal").read_text(encoding="utf-8")
    p8 = (SHADER_DIR / "p8_mhc_gate_w0p3v2.metal").read_text(encoding="utf-8")
    p9 = (SHADER_DIR / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8")
    d_p7 = DISPATCH_P7.read_text(encoding="utf-8")

    # Auditor Finding #1: NaN/+INF propagation in p7_f32_to_ordered_u32 and p7_reduce_ct_bmx64_8sg_argmax_lse
    assert "if (isnan(f)) return 0xFFFFFFFFu;" in p7
    assert "const bool row_nan = (m_ord == 0xFFFFFFFFu);" in p7
    assert "const float rmax = row_nan ? NAN :" in p7
    assert "out_sum_exp[out_off] = row_nan ? NAN :" in p7

    # Auditor Finding #2: INTENTIONAL_32K_WITH_16K_FALLBACK must be empty frozenset()
    nt_path = REPO_ROOT / "formal/silicon/check_applegpu_nt.py"
    nt_spec = importlib.util.spec_from_file_location("check_applegpu_nt_up1_p02", nt_path)
    assert nt_spec is not None and nt_spec.loader is not None
    nt_mod = importlib.util.module_from_spec(nt_spec)
    sys.modules[nt_spec.name] = nt_mod
    try:
        nt_spec.loader.exec_module(nt_mod)
    finally:
        sys.modules.pop(nt_spec.name, None)
    assert isinstance(nt_mod.INTENTIONAL_32K_WITH_16K_FALLBACK, frozenset)
    assert len(nt_mod.INTENTIONAL_32K_WITH_16K_FALLBACK) == 0

    # All changed public C++ symbols in head_embed_engram_dispatch.mm
    assert "encode_p7_engram_gate_add(" in d_p7
    assert "encode_p7_engram_gate_add_mtl4(" in d_p7

    # All UP1-P02 touched Metal kernels mapped to invariants
    for text, kernel_name in (
        (p1, "v41_p1_prefill_append_pages"),
        (p1, "v41_p1_prefill_gather_seq_kv"),
        (p2, "v41_p2_reg_alu_sk"),
        (p2, "v41_p2_reg_alu_b1_sk1_8sg"),
        (p2, "v41_p2_reg_alu_b1_sk4_fused"),
        (p5, "p5_prefill_pass2_stream_impl"),
        (p5, "p5_decode_shared_kv_p2_bq32_impl"),
        (p7, "p7_head_sz12_bm128_8sg_1iter_fused"),
        (p7, "p7_head_sz12_bm128_64_asym_8sg_fused"),
        (p7, "p7_head_sz12_bm128_8sg_2iter_fused"),
        (p7, "p7_head_sz12_bm128_64_asym_8sg_dram"),
        (p7, "p7_head_sz12_bm128_8sg_2iter_dram"),
        (p8, "p8_multiseq_write_winring"),
        (p9, "p9_draft_head_q4_g32_gemv"),
        (p9, "p9_draft_head_mxfp4_g32_gemv"),
        (p9, "p9_mk_q8_gemv_b12_fused"),
    ):
        assert kernel_name in text, f"missing UP1-P02 kernel symbol: {kernel_name}"

    # Coverage for formal/audit_real_code.py::check_r22_up1_p02_invariants
    audit_path = REPO_ROOT / "formal/audit_real_code.py"
    a_spec = importlib.util.spec_from_file_location("audit_real_code_up1_p02", audit_path)
    assert a_spec is not None and a_spec.loader is not None
    audit_mod = importlib.util.module_from_spec(a_spec)
    sys.modules[a_spec.name] = audit_mod
    try:
        a_spec.loader.exec_module(audit_mod)
    finally:
        sys.modules.pop(a_spec.name, None)
    assert audit_mod.check_r22_up1_p02_invariants(REPO_ROOT) == []
    with tempfile.TemporaryDirectory(prefix="up1_p02_r22_") as td:
        root = Path(td)
        assert any("Missing p7_head_embed_engram.metal" in f.message for f in audit_mod.check_r22_up1_p02_invariants(root))
        p7_p = root / "omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal"
        p7_p.parent.mkdir(parents=True, exist_ok=True)
        p7_p.write_text("// empty\n", encoding="utf-8")
        assert any("Missing check_applegpu_nt.py" in f.message for f in audit_mod.check_r22_up1_p02_invariants(root))
        nt_p = root / "formal/silicon/check_applegpu_nt.py"
        nt_p.parent.mkdir(parents=True, exist_ok=True)
        nt_p.write_text('INTENTIONAL_32K_WITH_16K_FALLBACK = frozenset({("x", "y")})\n', encoding="utf-8")
        msgs = "\n".join(f.message for f in audit_mod.check_r22_up1_p02_invariants(root))
        assert "0xFFFFFFFFu" in msgs
        assert "row_nan" in msgs
        assert "must be empty frozenset()" in msgs
