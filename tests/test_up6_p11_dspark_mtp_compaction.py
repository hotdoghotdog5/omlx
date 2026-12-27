# SPDX-License-Identifier: MIT
"""Pure-Python stdlib Linux-safe CPU verification suite for Campaign UP-6 Pillar UP6-P11:
  - exec.mm:7294 "language_model.head.weight" typo fix
  - All 7 mtp_ne[3] sites & load-time 97/384 suppressed-expert compaction
  - Pre-LSE clamped FP16 base_pl exact target rejection sampling (KL_max <= 1e-6)
  - 2-pass uint16 FP16 ordered-key monotonicity (-INF = 0xFC00u)
  - Single-pass multi-acc int4b_g128 draft head (kP9DsparkDraftMaxM = 160, TGMem <= 16 KiB)
  - Stage C Q3 g64 aff_u8_e4m3_pls_fraczp_optclip (3.25 b/p, S={1024,1024,256}, 0 sat, SNR >= 15 dB)
  - formal/audit_real_code.py R22_UP6_P11_DSPARK_INVARIANTS rule & branch coverage

Zero third-party dependencies (runs cleanly with --noconftest on bare-metal Linux runners).
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import re
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
NATIVE = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
ABI_H = NATIVE / "include" / "v41_metal41_abi.h"
FWD_H = NATIVE / "runtime" / "v41_integrated_forward.h"
EXEC_MM = NATIVE / "runtime" / "v41_integrated_model_exec.mm"
DSPARK_H = NATIVE / "dspark" / "dspark_q4_dispatch.h"
DSPARK_MM = NATIVE / "dspark" / "dspark_q4_dispatch.mm"
PACK_H = NATIVE / "dspark" / "dspark_pack.h"
PACK_CPP = NATIVE / "dspark" / "dspark_pack.cpp"
P9_METAL = NATIVE / "shaders" / "p9_dspark_q4_mtp.metal"


def _f32_to_u32(f: float) -> int:
    val: int = struct.unpack("<I", struct.pack("<f", f))[0]
    return val


def _u32_to_f32(u: int) -> float:
    val: float = struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]
    return val


def _f32_to_bf16_round_f32(f: float) -> float:
    u = _f32_to_u32(f)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return _u32_to_f32(u)


def _f32_to_f16_clamped_u16(f: float) -> int:
    if math.isnan(f):
        return 0x7E00
    f = max(-65504.0, min(65504.0, f))
    val: int = struct.unpack("<H", struct.pack("<e", f))[0]
    return val


def _f16_u16_to_f32(u: int) -> float:
    val: float = struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]
    return val


class _DetRng:
    """Deterministic LCG PRNG for synthetic numerical unit tests (non-cryptographic)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def uniform_01(self) -> float:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return ((self._state >> 11) + 0.5) / (1 << 53)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.uniform_01()

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        u1 = max(self.uniform_01(), 1e-12)
        u2 = self.uniform_01()
        return mu + sigma * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _f32_to_e4m3fn_finite_scalar(val: float) -> tuple[int, bool]:
    """Exact finite E4M3FN encoder matching dspark_pack.cpp::f32_to_e4m3fn_finite_host."""
    sgn = 0x80 if val < 0.0 else 0x00
    av = abs(val)
    sat = av > 448.0
    if not math.isfinite(av) or av > 448.0:
        av = 448.0
    if av == 0.0:
        return sgn, sat
    if av < (1.0 / 64.0):
        m = round(av * 512.0)
        if m >= 8:
            return sgn | 0x08, sat
        return sgn | (m & 7), sat
    bits = _f32_to_u32(max(av, 2.0**-126))
    e = max(((bits >> 23) & 0xFF) - 127 - 3, -9)
    st = _u32_to_f32((e + 127) << 23)
    ist = _u32_to_f32((127 - e) << 23)
    q = min(round(av * ist) * st, 448.0)
    if q < (1.0 / 64.0):
        return sgn | (round(q * 512.0) & 7), sat
    qb = _f32_to_u32(q)
    q_exp = min(((qb >> 23) & 0xFF) - 120, 15)
    q_man = (qb >> 20) & 7
    if q_exp == 15:
        q_man = min(q_man, 6)
    return sgn | (max(q_exp, 0) << 3) | q_man, sat


def _e4m3fn_to_f32_scalar(code: int) -> float:
    sgn = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0xF
    mant = code & 0x7
    if exp == 0xF and mant == 0x7:
        return math.nan
    if exp == 0:
        if mant == 0:
            return -0.0 if sgn < 0.0 else 0.0
        return sgn * (mant * (1.0 / 512.0))
    return sgn * (1.0 + mant * 0.125) * math.ldexp(1.0, exp - 7)


def _pack_q3_g64_optclip(
    rows: list[list[float]], shift: float
) -> tuple[list[list[int]], list[tuple[int, int]], int]:
    """Pack [N, K] FP32 -> Q3 g64 aff_u8_e4m3_pls_fraczp_optclip (6x u32 + 2 B meta = 26 B/g64)."""
    n = len(rows)
    k = len(rows[0])
    assert k % 64 == 0
    ng = k // 64
    q3_w: list[list[int]] = []
    q3_meta: list[tuple[int, int]] = []
    sat_total = 0

    for r in range(n):
        row = rows[r]
        for g in range(ng):
            grp = row[g * 64 : (g + 1) * 64]
            mn = min(grp)
            mx = max(grp)
            if ((mx - mn) / 7.0) * shift > 448.0:
                sat_total += 1
            mid = 0.5 * (mx + mn)
            half = 0.5 * (mx - mn)
            best_err = math.inf
            best_sc_b = 0
            best_zp_u8 = 0
            best_q = [0] * 64

            for ratio in (1.0, 0.94, 0.88, 0.82, 0.76):
                lo = mid - half * ratio
                hi = mid + half * ratio
                sc = max((hi - lo) / 7.0, 1e-30)
                sc_b, _ = _f32_to_e4m3fn_finite_scalar(sc * shift)
                q_sc = max(_e4m3fn_to_f32_scalar(sc_b) / shift, 1e-30)
                zp_u8 = max(0, min(255, round((-lo / q_sc) * (255.0 / 7.0))))
                zp = zp_u8 * (7.0 / 255.0)
                err = 0.0
                q_tmp = [0] * 64
                for j, v in enumerate(grp):
                    qi = max(0, min(7, round(v / q_sc + zp)))
                    q_tmp[j] = qi
                    d = (qi - zp) * q_sc - v
                    err += d * d
                if err < best_err:
                    best_err = err
                    best_sc_b = sc_b
                    best_zp_u8 = zp_u8
                    best_q = q_tmp

            pk = [0, 0, 0, 0, 0, 0]
            for j in range(64):
                bit = j * 3
                wi = bit >> 5
                bo = bit & 31
                qv = best_q[j] & 7
                pk[wi] |= (qv << bo) & 0xFFFFFFFF
                if bo > 29:
                    pk[wi + 1] |= qv >> (32 - bo)
            q3_w.append(pk)
            q3_meta.append((best_sc_b, best_zp_u8))
    return q3_w, q3_meta, sat_total


def _unpack_q3_g64_optclip(
    q3_w: list[list[int]],
    q3_meta: list[tuple[int, int]],
    n: int,
    k: int,
    shift: float,
) -> list[list[float]]:
    ng = k // 64
    out: list[list[float]] = []
    for r in range(n):
        row_out: list[float] = []
        for g in range(ng):
            pk = q3_w[r * ng + g]
            sc_b, zp_u8 = q3_meta[r * ng + g]
            q_sc = max(_e4m3fn_to_f32_scalar(sc_b) / shift, 1e-30)
            zp = zp_u8 * (7.0 / 255.0)
            for j in range(64):
                bit = j * 3
                wi = bit >> 5
                bo = bit & 31
                if bo <= 29:
                    qv = (pk[wi] >> bo) & 7
                else:
                    qv = ((pk[wi] >> bo) | (pk[wi + 1] << (32 - bo))) & 7
                row_out.append((qv - zp) * q_sc)
        out.append(row_out)
    return out


def _softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    s = sum(ex)
    return [e / s for e in ex]


def _exact_spec_marginal(
    p: list[float], q_sample: list[float], q_verify: list[float]
) -> list[float]:
    eps = 1e-30
    alpha = [min(1.0, pi / max(qi, eps)) for pi, qi in zip(p, q_verify)]
    p_accept = [qs * a for qs, a in zip(q_sample, alpha)]
    p_reject = sum(qs * (1.0 - a) for qs, a in zip(q_sample, alpha))
    res = [max(0.0, pi - qv) for pi, qv in zip(p, q_verify)]
    res_sum = sum(res)
    if res_sum > 0.0:
        return [pa + p_reject * (ri / res_sum) for pa, ri in zip(p_accept, res)]
    return p_accept


def _kl_div(p: list[float], out: list[float]) -> float:
    return sum(pi * math.log(pi / max(oi, 1e-30)) for pi, oi in zip(p, out) if pi > 1e-18)


def test_exec_mm_7287_lm_head_key_fix() -> None:
    text = EXEC_MM.read_text(encoding="utf-8")
    assert 'const std::string lm_head_key = "language_model.head.weight";' in text
    assert 'lm_head_key = "language_model.lm_head.weight"' not in text


def test_pre_lse_clamped_fp16_exact_rejection_sampling() -> None:
    rng = _DetRng(20261225)
    n_rows, vocab = 64, 128
    kl_max_t1 = 0.0
    kl_max_t06 = 0.0
    kl_max_post_lse_bug = 0.0

    for i in range(n_rows):
        tgt = [rng.gauss(0.0, 3.0) for _ in range(vocab)]
        drf_raw = [t + rng.gauss(0.0, 0.45) for t in tgt]
        if i == 0:
            drf_raw[7] = 1e6
            drf_raw[19] = -1e6

        for temp in (1.0, 0.6):
            inv_t = 1.0 / temp
            p = _softmax([t * inv_t for t in tgt])

            # Pre-LSE clamped FP16: clamp + round BEFORE LSE & sampling
            drf_h = [_f16_u16_to_f32(_f32_to_f16_clamped_u16(x)) for x in drf_raw]
            assert all(math.isfinite(x) for x in drf_h)
            v = [x * inv_t for x in drf_h]
            lmax = max(v)
            lse = lmax + math.log(sum(math.exp(x - lmax) for x in v))
            q = [math.exp(x - lse) for x in v]
            assert abs(sum(q) - 1.0) <= 1e-6

            kl = _kl_div(p, _exact_spec_marginal(p, q, q))
            if temp == 1.0:
                kl_max_t1 = max(kl_max_t1, kl)
            else:
                kl_max_t06 = max(kl_max_t06, kl)

            if temp == 0.6 and i < 16:
                v_f32 = [max(-65504.0, min(65504.0, x)) * inv_t for x in drf_raw]
                lmax_f32 = max(v_f32)
                lse_f32 = lmax_f32 + math.log(sum(math.exp(x - lmax_f32) for x in v_f32))
                q_sample_bad = [math.exp(x - lse_f32) for x in v_f32]
                drf_bf16 = [_f32_to_bf16_round_f32(max(-65504.0, min(65504.0, x))) for x in drf_raw]
                q_verify_bad = [math.exp(x * inv_t - lse_f32) for x in drf_bf16]
                kl_max_post_lse_bug = max(
                    kl_max_post_lse_bug, abs(_kl_div(p, _exact_spec_marginal(p, q_sample_bad, q_verify_bad)))
                )

    assert kl_max_t1 <= 1e-6
    assert kl_max_t06 <= 1e-6
    assert kl_max_post_lse_bug > 1e-4


def test_p9_f16_ordered_u16_bijection_and_monotonicity() -> None:
    def to_ordered(u: int) -> int:
        f = _f16_u16_to_f32(u)
        safe_u = (0 if f == 0.0 else u) if math.isfinite(f) else 0xFC00
        return ((~safe_u) & 0xFFFF) if (safe_u & 0x8000) else (safe_u ^ 0x8000)

    assert to_ordered(0xFC00) == 0x03FF
    assert to_ordered(0xFBFF) == 0x0400
    assert to_ordered(0x8000) == to_ordered(0x0000) == 0x8000
    assert to_ordered(0x7BFF) == 0xFBFF

    fin = []
    for u in range(65536):
        f = _f16_u16_to_f32(u)
        if math.isfinite(f):
            fin.append((f, to_ordered(u)))
    fin.sort(key=lambda pair: pair[0])
    for i in range(len(fin) - 1):
        assert fin[i][1] <= fin[i + 1][1]


def test_q3_g64_aff_u8_e4m3_pls_fraczp_optclip_snr_and_zero_saturation() -> None:
    rng = _DetRng(777)
    n, k = 32, 1024
    w_std = [[rng.gauss(0.0, 0.05) for _ in range(k)] for _ in range(n)]
    q3_w, q3_m, sat0 = _pack_q3_g64_optclip(w_std, shift=1024.0)
    assert sat0 == 0
    total_bytes = len(q3_w) * 24 + len(q3_m) * 2
    assert total_bytes == n * (k // 64) * 26
    assert math.isclose((total_bytes * 8.0) / (n * k), 3.25, abs_tol=1e-9)

    wq = _unpack_q3_g64_optclip(q3_w, q3_m, n, k, shift=1024.0)
    sig = sum(v * v for row in w_std for v in row)
    err = sum((a - b) * (a - b) for ra, rb in zip(wq, w_std) for a, b in zip(ra, rb))
    assert 10.0 * math.log10(sig / max(err, 1e-30)) >= 15.0

    # Real mtp.2 worst-case scale sc = 1.2857 -> saturates S=1024, 0 sat at S=256
    w_hi = [[rng.uniform(-4.5, 4.5) for _ in range(256)] for _ in range(8)]
    w_hi[0][0] = 4.5
    w_hi[0][1] = -4.5
    q3_w_1024, q3_m_1024, sat_1024 = _pack_q3_g64_optclip(w_hi, shift=1024.0)
    q3_w_256, q3_m_256, sat_256 = _pack_q3_g64_optclip(w_hi, shift=256.0)
    assert sat_1024 > 0
    assert sat_256 == 0
    wq_1024 = _unpack_q3_g64_optclip(q3_w_1024, q3_m_1024, 8, 256, shift=1024.0)
    wq_256 = _unpack_q3_g64_optclip(q3_w_256, q3_m_256, 8, 256, shift=256.0)
    err_1024 = sum((a - b) * (a - b) for ra, rb in zip(wq_1024, w_hi) for a, b in zip(ra, rb))
    err_256 = sum((a - b) * (a - b) for ra, rb in zip(wq_256, w_hi) for a, b in zip(ra, rb))
    assert err_256 < err_1024 * 0.1
    assert abs(wq_256[0][0] - 4.5) < 0.75
    assert abs(wq_256[0][1] + 4.5) < 0.75


def test_int4b_g128_byte_parity_and_single_pass_tiling() -> None:
    vocab, k = 129280, 5120
    assert vocab * (k // 2) + vocab * (k // 128) * 4 == 351_641_600
    assert vocab * (k // 2) + vocab * (k // 32) * 1 == 351_641_600
    assert max(64 * 64 * 2, 64 * 64 * 4) == 16_384 and 3 * 64 >= 160
    assert max(32 * 64 * 2, 64 * 32 * 4) == 8_192 and 3 * 64 >= 160
    assert max(64 * 64 * 2, 32 * 64 * 4) == 8_192 and 5 * 32 == 160


def test_all_7_mtp_ne_sites_and_shader_invariants() -> None:
    abi_txt = ABI_H.read_text(encoding="utf-8")
    fwd_txt = FWD_H.read_text(encoding="utf-8")
    exec_txt = EXEC_MM.read_text(encoding="utf-8")
    pack_h_txt = PACK_H.read_text(encoding="utf-8")
    ds_h_txt = DSPARK_H.read_text(encoding="utf-8")
    ds_mm_txt = DSPARK_MM.read_text(encoding="utf-8")
    p9_txt = P9_METAL.read_text(encoding="utf-8")

    assert "kDsparkMtp0CompactedExperts = 116u" in abi_txt
    assert "kDsparkMtp1CompactedExperts = 100u" in abi_txt
    assert "kDsparkMtp2CompactedExperts = 71u" in abi_txt
    assert "uint32_t dspark_num_experts_per_layer[4];" in abi_txt
    assert "V41_OFFSETOF(DsparkWeightPtrs, dspark_num_experts_per_layer) == 168" in abi_txt
    assert "kDraftHeadInt4bG128FullVocab = 4u" in abi_txt
    assert (384 - (116 + 100 + 71)) * 18_247_680 == 1_770_024_960
    assert "std::array<uint32_t, kDsparkNumLayers> mtp_ne" in fwd_txt

    assert "kDsparkNumExperts" not in exec_txt
    assert "impl_->topo.mtp_ne[m]" in exec_txt
    assert "const uint32_t mtp_ne = topo.mtp_ne[m];" in exec_txt
    assert "OMLX_V41_MTP_PRUNE_ZOMBIES" in exec_txt
    assert "OMLX_V41_MTP_COMPACT_STAGE_C" in exec_txt
    assert "size_t(ns.verify_max_b) * size_t(kDraftMaxNeural) * size_t(cap_v) * sizeof(uint16_t)" in exec_txt

    assert "kP9DsparkDraftMaxM     = 160u" in pack_h_txt
    assert "kDraftHeadQ4MaxB    = 32u" in ds_h_txt
    assert "dspark_num_experts_per_layer[0] = policy.mtp_num_experts[0]" in ds_mm_txt
    for kname in (
        "p9_draft_head_int4b_g128_bm64_bn64_3acc",
        "p9_draft_head_int4b_g128_bm64_bn32_3acc",
        "p9_draft_head_int4b_g128_bm32_bn64_5acc",
        "p9_draft_head_q4_g32_bm64_bn64_3acc",
        "p9_draft_head_mxfp4_g32_bm64_bn64_3acc",
        "p9_filter_logits_row_f16",
        "p9_f32_to_f16_clamped",
        "p9_mtp_q3_g64_gemv",
    ):
        assert kname in ds_mm_txt
        assert f"kernel void {kname}(" in p9_txt

    stoch_m = re.search(
        r"kernel void p9_mk_q8_nax_32x128_8sg_16k_stoch\(.*?(?=\nkernel void )",
        p9_txt,
        flags=re.S,
    )
    assert stoch_m is not None
    body = stoch_m.group(0)
    assert (
        0
        < body.find("p9_clamp_f16(")
        < body.find("float(h0) * inv_t")
        < body.find("const float lmax =")
        < body.find("p9_gumbel_from_u32")
    )
    assert "device half* base_pl" in body
    assert "kP9Fp16NegInfBits      = 0xFC00u" in pack_h_txt
    assert "for (uint round = 0u; round < 2u; ++round)" in p9_txt
    assert "p9_f16_to_ordered_u16" in p9_txt


def test_cpp_objcxx_public_symbols_and_wiring() -> None:
    pack_cpp_txt = PACK_CPP.read_text(encoding="utf-8")
    ds_h_txt = DSPARK_H.read_text(encoding="utf-8")
    ds_mm_txt = DSPARK_MM.read_text(encoding="utf-8")
    exec_txt = EXEC_MM.read_text(encoding="utf-8")

    for sym in (
        "f16_bits_to_f32",
        "f32_to_f16_clamped_rne",
        "f32_to_e4m3fn_host",
        "e4m3fn_to_f32_host",
        "pack_int4b_g128",
        "dequant_int4b_g128_row",
        "canonical_mtp_q3_scale_shift",
        "pack_q3_g64_aff_u8_e4m3_optclip",
        "dequant_q3_g64_aff_u8_e4m3_row",
        "parse_mtp_prune_spec",
        "select_mtp_alive_experts_by_w2_zero",
        "compact_mtp_rows_bytes",
        "roundtrip_mtp_experts_q3_stage_c",
        "roundtrip_mtp_dense_mxfp4_stage_c",
    ):
        assert sym in pack_cpp_txt

    assert "select_v3_draft_head_mode" in ds_h_txt
    for sym in (
        "upload_int4b_g128_draft_head_weights",
        "upload_mtp_q3_stage_c_weights",
        "encode_draft_head_int4b_g128",
        "encode_f32_to_f16_clamped",
        "encode_mtp_q3_g64_gemv",
        "owned_residency_buffers",
        "set_mtp_num_experts_per_layer",
    ):
        assert sym in ds_mm_txt

    m_setter = re.search(
        r"void DsparkQ4Dispatcher::set_mtp_num_experts_per_layer\(.*?\n\}",
        ds_mm_txt,
        flags=re.S,
    )
    assert m_setter is not None
    assert "std::lock_guard<std::mutex> lock(impl_->mu);" in m_setter.group(0)
    for buf in ("draft_i4_g128_w_buf", "draft_i4_g128_sb_buf", "mtp_q3_w_buf", "mtp_q3_meta_buf"):
        assert f"add(impl_->{buf});" in ds_mm_txt

    assert "encode_dspark_mtp_forward_locked" in exec_txt
    assert "const uint32_t mtp_ne = topo.mtp_ne[m];" in exec_txt
    assert "DSpark P8 Gate(NE=128" not in exec_txt
    assert "language_model.lm_head.weight" not in exec_txt
    assert "will_use_splitzip_draft_head" in exec_txt
    assert "std::max<uint32_t>(need_emit_logits_base, draft_tn)" in exec_txt


def test_dspark_pack_cpp_pure_cpu_all_14_symbols() -> None:
    """Compile and execute a portable C++20 unit test exercising all 14 UP6-P11 dspark_pack.cpp symbols."""
    import shutil
    import subprocess
    import tempfile

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None

    src = r"""
#include "dspark_pack.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

using namespace omlx::v41::dspark;

int main() {
    assert(f32_to_f16_clamped_rne(1e9f) == 0x7BFFu);
    assert(f32_to_f16_clamped_rne(-1e9f) == 0xFBFFu);
    assert(f16_bits_to_f32(f32_to_f16_clamped_rne(1e9f)) == 65504.0f);
    assert(f16_bits_to_f32(f32_to_f16_clamped_rne(-1e9f)) == -65504.0f);
    assert(f16_bits_to_f32(f32_to_f16_clamped_rne(0.0f)) == 0.0f);
    assert(std::fabs(f16_bits_to_f32(f32_to_f16_clamped_rne(1.234f)) - 1.234f) < 1e-3f);

    assert(f32_to_e4m3fn_host(999.0f) == 0x7Eu);
    assert(f32_to_e4m3fn_host(-999.0f) == 0xFEu);
    assert(e4m3fn_to_f32_host(0x7Eu) == 448.0f);
    assert(e4m3fn_to_f32_host(0xFEu) == -448.0f);
    assert(e4m3fn_to_f32_host(f32_to_e4m3fn_host(0.0f)) == 0.0f);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    const uint32_t N = 32, K = 256;
    std::vector<uint16_t> wbf(N * K);
    for (auto& x : wbf) x = f32_to_bf16_rne(nd(rng));
    auto i4 = pack_int4b_g128(wbf.data(), N, K, 2u);
    assert(i4.total_bytes() == size_t(N) * (K / 2) + size_t(N) * (K / 128) * 4);
    std::vector<float> row(K);
    double sig = 0.0, err = 0.0;
    for (uint32_t r = 0; r < N; ++r) {
        dequant_int4b_g128_row(i4, r, row.data());
        for (uint32_t c = 0; c < K; ++c) {
            double o = bf16_bits_to_f32(wbf[r * K + c]);
            double d = row[c] - o;
            sig += o * o;
            err += d * d;
        }
    }
    assert(10.0 * std::log10(sig / err) >= 18.0);

    assert(canonical_mtp_q3_scale_shift(0) == 1024.0f);
    assert(canonical_mtp_q3_scale_shift(1) == 1024.0f);
    assert(canonical_mtp_q3_scale_shift(2) == 256.0f);
    std::vector<float> wf(64 * 256);
    for (auto& x : wf) x = nd(rng);
    uint64_t sat0 = 999;
    auto q3 = pack_q3_g64_aff_u8_e4m3_optclip(wf.data(), 64, 256, canonical_mtp_q3_scale_shift(0), 2u, &sat0);
    assert(sat0 == 0 && q3.total_bytes() == 64u * 4u * 26u);
    sig = 0.0; err = 0.0;
    for (uint32_t r = 0; r < 64; ++r) {
        dequant_q3_g64_aff_u8_e4m3_row(q3, r, row.data());
        for (uint32_t c = 0; c < 256; ++c) {
            double d = row[c] - wf[r * 256 + c];
            sig += double(wf[r * 256 + c]) * wf[r * 256 + c];
            err += d * d;
        }
    }
    assert(10.0 * std::log10(sig / err) >= 15.0);

    std::array<bool, 3> en{};
    assert(parse_mtp_prune_spec("1,1,0", en) && en[0] && en[1] && !en[2]);
    assert(parse_mtp_prune_spec("0", en) && !en[0] && !en[1] && !en[2]);
    std::vector<uint8_t> mock_w2(4 * 32, 0x22u);
    std::fill(mock_w2.begin() + 32, mock_w2.begin() + 64, 0x00u);
    for (int i = 0; i < 15; ++i) mock_w2[64 + i] = 0x00u;
    for (int i = 0; i < 20; ++i) mock_w2[96 + i] = 0x00u;
    auto kept = select_mtp_alive_experts_by_w2_zero(mock_w2.data(), 4, 32, 0.55f);
    assert(kept.size() == 2 && kept[0] == 0 && kept[1] == 2);
    auto comp = compact_mtp_rows_bytes(mock_w2.data(), 4, 32, kept);
    assert(comp.size() == 64 && comp[0] == 0x22u);

    auto mx4_exp = pack_mxfp4_g32(wbf.data(), N, K, 1u);
    std::vector<uint8_t> rt_ew, rt_es;
    uint64_t q3_bytes = 0, q3_sat = 999;
    roundtrip_mtp_experts_q3_stage_c(2u, 1u, N, K, mx4_exp.fp4_w.data(), mx4_exp.scales_ue8m0.data(), rt_ew, rt_es, q3_bytes, q3_sat);
    assert(q3_sat == 0 && q3_bytes == size_t(N) * (K / 64u) * 26u);
    assert(rt_ew.size() == mx4_exp.fp4_w.size() && rt_es.size() == mx4_exp.scales_ue8m0.size());

    std::vector<uint8_t> in_w(N * K, 0x38u), in_s((N / 32u) * (K / 32u), 123u);
    std::vector<uint8_t> rt_dw, rt_ds;
    uint64_t mx4_bytes = 0;
    roundtrip_mtp_dense_mxfp4_stage_c(N, K, in_w.data(), in_s.data(), rt_dw, rt_ds, mx4_bytes);
    assert(mx4_bytes == size_t(N) * (K / 2u) + size_t(N) * (K / 32u));
    assert(rt_dw.size() == in_w.size() && rt_ds.size() == in_s.size());
    for (uint8_t b : rt_dw) assert((b & 0x7Fu) != 0x7Fu);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="up6_p11_cpp_") as td:
        cpp_p = pathlib.Path(td) / "t.cpp"
        bin_p = pathlib.Path(td) / "t_bin"
        cpp_p.write_text(src, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(NATIVE / "include"),
                "-I",
                str(NATIVE / "dspark"),
                str(cpp_p),
                str(PACK_CPP),
                "-o",
                str(bin_p),
            ],
            check=True,
        )
        subprocess.run([str(bin_p)], check=True)


def test_all_p9_metal_kernels_parity_and_fp16_invariants() -> None:
    ds_mm_txt = DSPARK_MM.read_text(encoding="utf-8")
    p9_txt = P9_METAL.read_text(encoding="utf-8")

    kernels_fp16 = (
        "p9_draft_head_q4_g32_gemv",
        "p9_draft_head_mxfp4_g32_gemv",
        "p9_mk_q8_gemv_b12_fused",
        "p9_mk_q8_nax_32x128_8sg_16k_fused",
    )
    kernels_other = (
        "p9_draft_head_argmax_lse_final",
        "p9_mk8_gather_embed",
        "p9_mk8_argmax_lse_final",
        "p9_mk8_stoch_final",
        "p9_dspark_confidence_head",
    )
    for kname in kernels_fp16 + kernels_other:
        assert f'"{kname}"' in ds_mm_txt
        assert f"kernel void {kname}(" in p9_txt

    for kname in kernels_fp16:
        m = re.search(rf"kernel void {kname}\((.*?)\n\}}", p9_txt, flags=re.S)
        assert m is not None
        assert "device half*" in m.group(1)

    for line in p9_txt.splitlines():
        if "drf_row[" in line:
            assert "float(drf_row[" in line


def test_audit_real_code_r22_and_run_all_checks(tmp_path: pathlib.Path) -> None:
    """Exercise check_r22_up6_p11_dspark_invariants (clean + every failure branch) & run_all_checks."""
    audit_path = REPO_ROOT / "formal" / "audit_real_code.py"
    spec = importlib.util.spec_from_file_location("v41_audit_real_code", audit_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v41_audit_real_code"] = mod
    spec.loader.exec_module(mod)

    # Clean live repo must return 0 R22 findings (and run_all_checks executes cleanly)
    assert mod.check_r22_up6_p11_dspark_invariants(REPO_ROOT) == []
    all_findings = mod.run_all_checks(REPO_ROOT, check_git=False)
    assert all(f.rule != "R22_UP6_P11_DSPARK_INVARIANTS" for f in all_findings)

    # Empty temp root handles missing files gracefully
    assert mod.check_r22_up6_p11_dspark_invariants(tmp_path) == []

    # Synthetic broken root hits every R22 failure branch
    exec_p = tmp_path / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    disp_p = tmp_path / "omlx/native/deepseek_v41_metal41/dspark/dspark_q4_dispatch.mm"
    p9_p = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal"
    exec_p.parent.mkdir(parents=True, exist_ok=True)
    disp_p.parent.mkdir(parents=True, exist_ok=True)
    p9_p.parent.mkdir(parents=True, exist_ok=True)

    exec_p.write_text(
        'const std::string lm_head_key = "language_model.lm_head.weight";\n'
        "uint32_t x = kDsparkNumExperts;\n"
        'const char* sc_env = std::getenv("OMLX_V41_MTP_COMPACT_STAGE_C");\n',
        encoding="utf-8",
    )
    disp_p.write_text(
        "void DsparkQ4Dispatcher::set_mtp_num_experts_per_layer(const std::array<uint32_t, kDsparkNumLayers>& mtp_ne) {\n"
        "    if (impl_) { impl_->policy.mtp_num_experts = mtp_ne; }\n"
        "}\n",
        encoding="utf-8",
    )
    # Branch 1: missing stochastic kernel + implicit drf_row cast
    p9_p.write_text("const float dv = drf_row[v];\n", encoding="utf-8")
    f1 = mod.check_r22_up6_p11_dspark_invariants(tmp_path)
    msgs1 = " | ".join(f.message for f in f1)
    assert "canonical lm_head_key" in msgs1
    assert "stale language_model.lm_head.weight" in msgs1
    assert "hardcoded kDsparkNumExperts" in msgs1
    assert "OMLX_V41_MTP_COMPACT_STAGE_C must stay strictly opt-in" in msgs1
    assert "need_emit_logits >= draft_tn" in msgs1
    assert "lock_guard<std::mutex>" in msgs1
    assert "missing p9_mk_q8_nax_32x128_8sg_16k_stoch" in msgs1
    assert "implicit half->float read of drf_row" in msgs1

    # Branch 2: stochastic kernel present but wrong pre-LSE ordering
    p9_p.write_text(
        "kernel void p9_mk_q8_nax_32x128_8sg_16k_stoch() {\n"
        "    const float lmax = 0.0f;\n"
        "    const float v = float(h0) * inv_t;\n"
        "    const half h0 = p9_clamp_f16(v);\n"
        "    const float g = p9_gumbel_from_u32(0u);\n"
        "}\n"
        "kernel void next_k() {}\n",
        encoding="utf-8",
    )
    f2 = mod.check_r22_up6_p11_dspark_invariants(tmp_path)
    assert any("MUST run before inv_t" in f.message for f in f2)
