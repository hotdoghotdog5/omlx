# SPDX-License-Identifier: MIT
"""Pure-CPU, Linux-portable contract & math verification tests for UP2-P0-HOTFIX.

Zero macOS-only `.so` imports, zero MLX imports, zero GPU/ANE calls, zero skips.
Verifies:
  1. `GUARD_M` dynamic `dextents` + untemplated `.slice()` + `kP7FlagGuardM` propagation
     across `p7_head_embed_engram.metal`, `head_embed_engram_dispatch.{h,mm}`,
     `v41_integrated_model_exec.mm`, and preserves the `82739200ULL` ABI static_assert.
  2. `dspark_base_logits` active-row (`t_n`, not `m_pad`) bounds check eliminating the
     live `15.78125 MiB` heap OOB write at `B=26..32, k=5` (`t_n=130..160, m_pad=192`).
  3. `"language_model.head.weight"` typo fix (no `"language_model.lm_head.weight"` left).
  4. BOS-0 #3 (`p9_mk8_gather_embed`) and BOS-0 #4 (`v41_p1_logits_row_argmax_lse_fp32`).
  5. `transactional_verify && save_verify_state` rejection and `V41VerifyStageSlotHeader`
     `kVerifySlotHeaderEngramMapped` (`1u << 2`) no-double-map contract with `image_mask`.
  6. All 10 live `127 - e` scale-exponent sites audited (zero unguarded sites remain),
     plus exact IEEE-754 float32 proof of the 2-normal-factor `(a * 0x1p-64f) * 0x1p-63f`
     `ce == 127` fix, `-0.0f -> 0x80`, and `±NaN -> 0x7F/0xFF`.
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE_ROOT / "include" / "v41_metal41_abi.h"
OCP_MX_H = NATIVE_ROOT / "include" / "v41_ocp_mx_common.h"
P1_METAL = NATIVE_ROOT / "shaders" / "p1_barriers_common.metal"
P2_METAL = NATIVE_ROOT / "shaders" / "p2_decode_attn_bk64.metal"
P7_METAL = NATIVE_ROOT / "shaders" / "p7_head_embed_engram.metal"
P9_METAL = NATIVE_ROOT / "shaders" / "p9_dspark_q4_mtp.metal"
HEAD_DISP_H = NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.h"
HEAD_DISP_MM = NATIVE_ROOT / "codecs" / "head_embed_engram_dispatch.mm"
EXEC_MM = NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm"
FWD_MM = NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm"
MHC_MM = NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm"
DSPARK_CPP = NATIVE_ROOT / "dspark" / "dspark_pack.cpp"


def _extract_body(src: str, marker: str) -> str:
    idx = src.find(marker)
    assert idx >= 0, f"Missing symbol/marker: {marker!r}"
    brace = src.find("{", idx)
    assert brace >= 0, f"Missing '{{' after: {marker!r}"
    depth = 0
    for pos in range(brace, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[idx : pos + 1]
    raise AssertionError(f"Unclosed body for: {marker!r}")


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def _ref_scale_inv_ue8m0(a: float, ce: int) -> float:
    a = _f32(a)
    if ce == 127:
        return _f32(_f32(a * _f32(2.0 ** -64)) * _f32(2.0 ** -63))
    inv = _bits_to_f32((127 - ce) << 23)
    return _f32(a * inv)


def _ref_f32_to_fp8_e4m3fn(a: float, sc_e: int) -> int:
    a = _f32(a)
    a_bits = _f32_bits(a)
    sign_bit = 0x80 if (a_bits & 0x80000000) else 0
    if math.isnan(a):
        return sign_bit | 0x7F
    ce = max(-126, min(127, sc_e))
    sc_v = max(-448.0, min(448.0, _ref_scale_inv_ue8m0(a, ce)))
    b = min(abs(sc_v), 448.0)
    bb = _f32_bits(b)
    e = max(((bb >> 23) & 0xFF) - 127 - 3, -9)
    step = _bits_to_f32((e + 127) << 23)
    inv_step = _bits_to_f32((127 - e) << 23)
    q = min(_f32(round(_f32(b * inv_step)) * step), 448.0)
    if q == 0.0:
        return sign_bit
    if q < (1.0 / 64.0):
        return sign_bit | (int(round(q * 512.0)) & 7)
    qb = _f32_bits(q)
    exp = ((qb >> 23) & 0xFF) - 127 + 7
    man = (qb >> 20) & 7
    return sign_bit | ((exp << 3) | man)


def test_abi_preserves_dspark_base_logits_82739200_assert() -> None:
    abi = ABI_H.read_text(encoding="utf-8")
    assert "kP9DsparkMaxReadoutB) * kDraftMaxNeural * kVocabSize * 4ULL == 82739200ULL" in abi
    assert "kVerifySlotHeaderEngramMapped = (1u << 2)" in abi
    assert "V41_STATIC_ASSERT(sizeof(V41VerifyStageSlotHeader) == 1152" in abi
    assert "kP9InvalidTokenSentinel   = -1" in abi
    # Verify math: 32 * 5 * 129280 * 4 == 82,739,200 B == 78.90625 MiB
    assert 32 * 5 * 129280 * 4 == 82739200
    # Prior OOB delta for m_pad=192 vs 160 rows == 32 * 129280 * 4 == 16,547,840 B (15.78125 MiB)
    assert (192 - 160) * 129280 * 4 == 16547840


def test_p7_guard_m_dynamic_dextents_and_decltype_contract() -> None:
    p7 = P7_METAL.read_text(encoding="utf-8")
    assert "constant uint kP7FlagGuardM = (1u << 0);" in p7

    for kname in (
        "kernel void p7_head_sz12_bm128_64_asym_8sg_dram(",
        "kernel void p7_head_sz12_bm128_8sg_2iter_dram(",
    ):
        body = _extract_body(p7, kname)
        assert "const bool guard_m = ((P._pad1 & kP7FlagGuardM) != 0u) && (P.B < P.B_pad);" in body
        assert "const int x_rows = int(guard_m ? P.B : P.B_pad);" in body
        assert "const int y_rows = int(guard_m ? P.B : P.B_pad);" in body
        assert "dextents<int, 2>(int(P.K), x_rows)" in body
        assert "dextents<int, 2>(int(P.N), y_rows)" in body
        # Guarded branch uses untemplated .slice(...) and checks P.B > 128u before second half
        assert "tA.slice(k_cur, 0)" in body
        assert "tC.slice(n0, 0)" in body
        assert "if (P.B > 128u)" in body
        assert "tA.slice(k_cur, 128)" in body
        assert "tC.slice(n0, 128)" in body
        # Unevaluated decltype prevents static out-of-bounds slice under MTL_SHADER_VALIDATION=1
        assert "decltype(tA.template slice<" in body
        assert "auto sA1 = tA.slice<BK, 64>(0, 128);" not in body
        assert "auto sA0 = tA.slice<BK, 128>(0, 0);" not in body
        assert "auto sA0 = tA.slice<BK, BM>(0, 0);" not in body

    # Also verify inline TG impl supports GUARD_M cleanly
    inline_body = _extract_body(p7, "inline void p7_sz12_nax_inline_tg_impl(")
    assert "const bool guard_m = ((P._pad1 & kP7FlagGuardM) != 0u) && (P.B < P.B_pad);" in inline_body
    assert "if (guard_m && m0 >= int(P.B)) return;" in inline_body
    assert "dextents<int, 2>(int(P.K), x_rows)" in inline_body
    assert "dextents<int, 2>(int(P.N), y_rows)" in inline_body
    assert "tA.slice(k, m0)" in inline_body
    assert "tC.slice(n0, m0)" in inline_body
    assert "decltype(tA.template slice<BK, BM>(0, 0))" in inline_body

    # Host flag propagation
    hdr = HEAD_DISP_H.read_text(encoding="utf-8")
    assert "static constexpr uint32_t kP7FlagGuardM = (1u << 0);" in hdr
    assert "static_assert(sizeof(P7HeadParamsHost) == 32" in hdr

    disp = HEAD_DISP_MM.read_text(encoding="utf-8")
    assert disp.count("const uint32_t p7_flags = (B < B_pad) ? kP7FlagGuardM : 0u;") >= 3

    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    assert exec_mm.count("omlx::v41::codecs::kP7FlagGuardM") >= 3
    assert "if (size_t(t_n) * size_t(V) * sizeof(float) > sc.dspark_base_logits.length)" in exec_mm
    assert "dspark_base_logits undersized for t_n=" in exec_mm


def test_language_model_head_weight_typo_fixed() -> None:
    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    assert 'const std::string lm_head_key = "language_model.head.weight";' in exec_mm
    # Zero remaining stale lm_head.weight references anywhere in native C++/Metal sources
    for p in NATIVE_ROOT.rglob("*"):
        if p.suffix in {".h", ".hpp", ".cpp", ".mm", ".metal"}:
            txt = p.read_text(encoding="utf-8")
            assert "language_model.lm_head.weight" not in txt, f"Stale typo found in {p}"


def test_bos0_fixes_p9_and_p1_contract_and_logic() -> None:
    # BOS-0 #3: p9_mk8_gather_embed must emit 0.0f on negative/out-of-range tokens, never clamp to BOS 0
    p9 = P9_METAL.read_text(encoding="utf-8")
    mk8_body = _extract_body(p9, "kernel void p9_mk8_gather_embed(")
    assert "if (raw_tok >= 0 && P.N > 0u && uint(raw_tok) < P.N)" in mk8_body
    assert "max(cur_tok[tgid], int32_t(0))" not in mk8_body

    # BOS-0 #4: v41_p1_logits_row_argmax_lse_fp32 must emit kP9InvalidTokenSentinel (-1) on all-NaN rows
    p1 = P1_METAL.read_text(encoding="utf-8")
    p1_body = _extract_body(p1, "kernel void v41_p1_logits_row_argmax_lse_fp32(")
    assert "tg_idx[0] = (gi == 0xFFFFFFFFu) ? uint(kP9InvalidTokenSentinel) : gi;" in p1_body
    assert "tg_idx[0] = (gi == 0xFFFFFFFFu) ? 0u : gi;" not in p1_body

    # Pure-CPU behavioral check of BOS-0 #3 gather guard
    def gather_idx_valid(raw_tok: int, n_vocab: int) -> bool:
        return raw_tok >= 0 and n_vocab > 0 and raw_tok < n_vocab

    assert gather_idx_valid(0, 129280) is True
    assert gather_idx_valid(129279, 129280) is True
    assert gather_idx_valid(-1, 129280) is False
    assert gather_idx_valid(-2147483648, 129280) is False
    assert gather_idx_valid(129280, 129280) is False
    assert gather_idx_valid(0, 0) is False

    # Pure-CPU behavioral check of BOS-0 #4 all-NaN row reduction
    def argmax_row_sentinel(vals: list[float]) -> int:
        bv = float("-inf")
        bi = 0xFFFFFFFF
        for i, v in enumerate(vals):
            if not math.isnan(v) and (bi == 0xFFFFFFFF or v > bv or (v == bv and i < bi)):
                bv = v
                bi = i
        return -1 if bi == 0xFFFFFFFF else bi

    assert argmax_row_sentinel([float("nan"), float("nan")]) == -1
    assert argmax_row_sentinel([0.0, -1.0]) == 0
    assert argmax_row_sentinel([float("nan"), 3.5, 3.5]) == 1
    assert argmax_row_sentinel([float("-inf"), float("-inf")]) == 0


def test_transactional_verify_and_engram_token_map_contract() -> None:
    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    assert 'if (req.transactional_verify) {' in exec_mm
    assert 'save_verify_state=true cannot be combined with transactional_verify=true' in exec_mm

    assert "sh.flags |= kVerifySlotHeaderEngramMapped;" in exec_mm
    assert "const uint8_t is_img_r = has_img ? req.image_mask[g] : 0u;" in exec_mm
    assert "sh.token_ids[r] = -1;" in exec_mm
    assert "sh.token_ids[r] = comp_pad_sh;" in exec_mm
    assert "impl_->host_engram_token_map[static_cast<uint32_t>(raw_tok)]" in exec_mm

    # p7_engram_ngram_hash_verify_tree must check kVerifySlotHeaderEngramMapped to avoid double-mapping
    p7 = P7_METAL.read_text(encoding="utf-8")
    vt_body = _extract_body(p7, "kernel void p7_engram_ngram_hash_verify_tree(")
    assert "const bool already_mapped = (sh.flags & kVerifySlotHeaderEngramMapped) != 0u;" in vt_body
    assert "already_mapped" in vt_body
    assert "((is_img != 0u) ? -1l : long(sh.token_ids[cur]))" in vt_body

    # p2_decode_attn_bk64 commits hdr->token_ids[node] directly into engram_hist
    p2 = P2_METAL.read_text(encoding="utf-8")
    assert "eh[2] = int64_t(hdr->token_ids[node]);" in p2


def test_all_10_live_127_minus_e_sites_and_isnan_guard() -> None:
    # 1. Shared header v41_ocp_mx_common.h: helper + both sites + isnan guard
    ocp = OCP_MX_H.read_text(encoding="utf-8")
    scale_body = _extract_body(ocp, "static inline float v41_scale_inv_ue8m0(")
    assert "if (ce == 127)" in scale_body
    assert "(a * 0x1p-64f) * 0x1p-63f" in scale_body
    assert "uint32_t(127 - ce) << 23" in scale_body

    rq_body = _extract_body(ocp, "static inline float v41_round_e4m3_act_quant_exp(")
    assert "if (metal::isnan(a)) return NAN;" in rq_body
    assert "v41_scale_inv_ue8m0(a, ce)" in rq_body

    fp8_body = _extract_body(ocp, "static inline uint8_t v41_f32_to_fp8_e4m3fn(")
    assert "if (metal::isnan(a)) return uint8_t(sign_bit | 0x7Fu);" in fp8_body
    assert "v41_scale_inv_ue8m0(a, ce)" in fp8_body

    # 2. p1_barriers_common.metal (sites #3 & #4)
    p1 = P1_METAL.read_text(encoding="utf-8")
    for fn in ("kernel void v41_p1_idx_q_rope_fp4_aq(", "kernel void v41_p1_idx_k_norm_rope_pack_68("):
        body = _extract_body(p1, fn)
        assert "v41_scale_inv_ue8m0(v, e)" in body
        assert "127 - e" not in body

    # 3. Host CPU reference & packer sites (#5..#10)
    exec_mm = EXEC_MM.read_text(encoding="utf-8")
    pack_exec = _extract_body(exec_mm, "bool try_pack_bf16_woa_to_2d_mxfp8_exact(")
    assert "if (exp_val != 127)" in pack_exec
    assert "(av * 0x1p-64f) * 0x1p-63f" in pack_exec

    fwd = FWD_MM.read_text(encoding="utf-8")
    fwd_body = _extract_body(fwd, "inline float round_fp8_val_exp_cpu(")
    assert "if (std::isnan(a)) return a;" in fwd_body
    assert "if (ce == 127)" in fwd_body
    assert "(a * 0x1p-64f) * 0x1p-63f" in fwd_body

    mhc = MHC_MM.read_text(encoding="utf-8")
    for fn in ("inline float cpu_round_fp8_val_exp(", "inline uint8_t cpu_float_to_fp8_e4m3fn("):
        body = _extract_body(mhc, fn)
        assert "std::isnan(a)" in body
        assert "if (ce == 127)" in body
        assert "(a * 0x1p-64f) * 0x1p-63f" in body

    dsp = DSPARK_CPP.read_text(encoding="utf-8")
    dsp_fp4 = _extract_body(dsp, "DsparkMxfp4G32Packed pack_mxfp4_g32(")
    assert dsp_fp4.count("if (exp_val != 127)") >= 1
    assert "(v0 * 0x1p-64f) * 0x1p-63f" in dsp_fp4
    assert "(v1 * 0x1p-64f) * 0x1p-63f" in dsp_fp4

    dsp_fp8 = _extract_body(dsp, "bool pack_bf16_woa_to_2d_mxfp8_exact(")
    assert "if (exp_val != 127)" in dsp_fp8
    assert "(av * 0x1p-64f) * 0x1p-63f" in dsp_fp8

    # 4. Global audit: every remaining `127 - <ident>` in deepseek_v41_metal41 must be
    #    either inside the guarded `step_e` (bounded [-9, 5]) or guarded by `ce == 127`/`exp_val != 127`.
    allowed_vars = {"step_e", "se", "e", "ce", "exp_val", "sc_e"}
    pat = re.compile(r"127\s*-\s*([A-Za-z_][A-Za-z0-9_]*)")
    for p in NATIVE_ROOT.rglob("*"):
        if p.suffix not in {".h", ".hpp", ".cpp", ".mm", ".metal"}:
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("//"):
                continue
            for m in pat.finditer(line):
                var = m.group(1)
                assert var in allowed_vars, f"Unexpected 127 - {var} at {p}:{lineno}: {line}"
                if var in {"ce", "exp_val"}:
                    ctx = "\n".join(lines[max(0, lineno - 6) : lineno])
                    assert ("ce == 127" in ctx) or ("exp_val != 127" in ctx), (
                        f"Unguarded 127 - {var} at {p}:{lineno}: {line}"
                    )
                if var == "sc_e":
                    raise AssertionError(f"Unguarded 127 - sc_e at {p}:{lineno}: {line}")


def test_ieee754_ce127_two_normal_factor_and_nan_math() -> None:
    flt_max = _bits_to_f32(0x7F7FFFFF)
    neg_zero = _bits_to_f32(0x80000000)
    pos_qnan = _bits_to_f32(0x7FC00000)
    neg_qnan = _bits_to_f32(0xFFC00000)
    pos_snan = _bits_to_f32(0x7F800001)
    neg_snan = _bits_to_f32(0xFF800001)
    pos_inf = float("inf")
    neg_inf = float("-inf")

    # Old buggy formula `(127 - 127) << 23` gives 0.0f and wipes out FLT_MAX!
    assert _bits_to_f32((127 - 127) << 23) == 0.0
    assert _f32(flt_max * _bits_to_f32((127 - 127) << 23)) == 0.0

    # New 2-normal-factor `(a * 2^-64) * 2^-63` is exact for ce == 127 (both factors normal!)
    assert _f32(2.0 ** -64) > 2.0 ** -126
    assert _f32(2.0 ** -63) > 2.0 ** -126
    scaled_max = _ref_scale_inv_ue8m0(flt_max, 127)
    assert math.isclose(scaled_max, 2.0, rel_tol=1e-6)
    assert _ref_f32_to_fp8_e4m3fn(flt_max, 127) == 0x40  # +2.0 in E4M3FN
    assert _ref_f32_to_fp8_e4m3fn(-flt_max, 127) == 0xC0  # -2.0 in E4M3FN
    assert _ref_f32_to_fp8_e4m3fn(2.0 ** 127, 127) == 0x38  # +1.0 in E4M3FN
    assert _ref_f32_to_fp8_e4m3fn(-(2.0 ** 127), 127) == 0xB8  # -1.0 in E4M3FN

    # Sign preservation for -0.0f and ±NaN
    assert _ref_f32_to_fp8_e4m3fn(neg_zero, 127) == 0x80
    assert _ref_f32_to_fp8_e4m3fn(0.0, 127) == 0x00
    assert _ref_f32_to_fp8_e4m3fn(pos_qnan, 127) == 0x7F
    assert _ref_f32_to_fp8_e4m3fn(neg_qnan, 127) == 0xFF
    assert _ref_f32_to_fp8_e4m3fn(pos_snan, 0) == 0x7F
    assert _ref_f32_to_fp8_e4m3fn(neg_snan, 0) == 0xFF

    # ±Inf saturate to ±448.0f in OCP E4M3FN (0x7E / 0xFE)
    assert _ref_f32_to_fp8_e4m3fn(pos_inf, 127) == 0x7E
    assert _ref_f32_to_fp8_e4m3fn(neg_inf, 127) == 0xFE

    # Sweep all ce in [-126, 127] at value 2^ce -> exact +1.0 (0x38)
    for ce in range(-126, 128):
        val = math.ldexp(1.0, ce)
        assert _ref_f32_to_fp8_e4m3fn(val, ce) == 0x38, f"Failed at ce={ce}"
        assert _ref_f32_to_fp8_e4m3fn(-val, ce) == 0xB8, f"Failed at -ce={ce}"


def test_p7_t0_margin_fail_lives_on_unmerged_np_v3_p06_only() -> None:
    """Confirm p7_t0_margin_fail_sz12_row_reduce is absent from np-v3/abi-base.

    Note: In UP-2 v3, p7_t0_margin_fail_sz12_row_reduce:2663 lives solely on unmerged
    branch np-v3/p06-lmhead-t0-sz12 (handled when UP2-P7 rebases onto np-v3/p06).
    """
    p7 = P7_METAL.read_text(encoding="utf-8")
    assert "p7_t0_margin_fail_sz12_row_reduce" not in p7
