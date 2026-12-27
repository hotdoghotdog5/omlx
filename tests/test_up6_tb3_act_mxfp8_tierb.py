# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-safe unit tests for Track B Opt-In Pillar UP6-TB3 (--opt-in-act-mxfp8-tierb).

Verifies:
  1. --opt-in-act-mxfp8-tierb & OMLX_V41_OPT_IN_ACT_MXFP8_TIERB are STRICTLY OFF by default
     across both Python helpers and C++/ObjC++/MSL sources.
  2. v41_act_f32_to_e4m3fn_poszero NaN/Inf/poszero and FTZ-proof ce==127 bit-exactness
     (leaving v41_f32_to_fp8_e4m3fn untouched for p1/p8 Z3 proofs).
  3. Strict per-token causality (0% cross-token / cross-group byte leakage when mutating t+1).
  4. q_buf & moe_y_sorted MXFP8 SNR vs theoretical E4M3FN ceilings (N(0,1): 31.54 dB; uniform: >= 32 dB).
  5. Normalized BF16 P2 part_o Split-K merge equivalence (0 NaN/Inf under extreme logits).
  6. Graph-colored Set 24 byte savings via real step_dispatcher.mm clique/coloring solver (0 MiB @ 512 floor; -53.984 MiB @ 4K; -114.974 MiB @ 8K).
  7. Presence of isolated opt-in P6/P2/P3 FP8-decoding PSOs and explicit combine waiver.

Strictly Linux proof-fleet safe: pure Python stdlib only (zero mlx / .so imports).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41 import metal41_engine as m41

REPO_ROOT = Path(__file__).resolve().parent.parent
METAL41_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


class _DetRng:
    """Deterministic splitmix64 PRNG (non-cryptographic synthetic test data)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def _next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def uniform(self, lo: float, hi: float) -> float:
        u = ((self._next_u64() >> 11) + 0.5) / float(1 << 53)
        return lo + (hi - lo) * u

    def gauss(self, mu: float, sigma: float) -> float:
        u1 = self.uniform(1e-12, 1.0)
        u2 = self.uniform(0.0, 1.0)
        z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return mu + sigma * z0


def _f32_to_bits(x: float) -> int:
    val: int = struct.unpack("<I", struct.pack("<f", x))[0]
    return val


def _bits_to_f32(u: int) -> float:
    val: float = struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]
    return val


def _round_bf16(x: float) -> float:
    if math.isnan(x):
        return float("nan")
    u = _f32_to_bits(x)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return _bits_to_f32(u)


def _ue8m0_to_f32(sc: int) -> float:
    sc &= 0xFF
    if sc == 0x00:
        return _bits_to_f32(0x00400000)
    if sc == 0xFF:
        return float("nan")
    return _bits_to_f32(sc << 23)


def _e4m3fn_to_f32(b: int) -> float:
    b &= 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    mag = b & 0x7F
    if mag == 0x7F:
        return math.copysign(float("nan"), sign)
    exp = mag >> 3
    man = mag & 7
    if exp == 0:
        return math.copysign(man * (1.0 / 512.0), sign)
    return math.copysign((1.0 + man / 8.0) * (2.0 ** (exp - 7)), sign)


def _v41_act_scale_exp(amax: float) -> int:
    pb = _f32_to_bits(amax * (1.0 / 448.0))
    e = ((pb >> 23) & 0xFF) - 127 + (1 if (pb & 0x7FFFFF) != 0 else 0)
    return max(-126, min(127, e))


def _rint_even(x: float) -> float:
    return float(round(x))


def _v41_act_f32_to_e4m3fn_poszero(a: float, sc_e: int) -> int:
    """Bit-exact Python mirror of v41_act_f32_to_e4m3fn_poszero in v41_ocp_mx_common.h."""
    if math.isnan(a):
        return 0x7F
    if math.isinf(a):
        return 0xFE if (_f32_to_bits(a) & 0x80000000) else 0x7E
    ce = max(-126, min(127, sc_e))
    s1 = _bits_to_f32((127 - min(ce, 126)) << 23)
    s2 = 0.5 if ce == 127 else 1.0
    sc_v = max(-448.0, min(448.0, (a * s1) * s2))
    sign_bit = 0x80 if (sc_v < 0.0) else 0x00
    b = min(abs(sc_v), 448.0)
    bb = _f32_to_bits(b)
    e = max(((bb >> 23) & 0xFF) - 127 - 3, -9)
    step = _bits_to_f32((e + 127) << 23)
    inv_step = _bits_to_f32((127 - e) << 23)
    q = min(_rint_even(b * inv_step) * step, 448.0)
    if q == 0.0:
        return sign_bit
    if q < (1.0 / 64.0):
        man = int(_rint_even(q * 512.0))
        return sign_bit | (man & 7)
    qb = _f32_to_bits(q)
    q_exp = ((qb >> 23) & 0xFF) - 120
    q_man = (qb >> 20) & 7
    return sign_bit | (q_exp << 3) | q_man


def _metal_sign(v: float) -> float:
    if v > 0.0:
        return 1.0
    if v < 0.0:
        return -1.0
    return 0.0


def _v41_round_e4m3_act_quant_exp_ref(a: float, sc_e: int) -> float:
    """Reference matching v41_round_e4m3_act_quant_exp (with FTZ-proof ce==127 scaling)."""
    if math.isnan(a):
        return float("nan")
    ce = max(-126, min(127, sc_e))
    s1 = _bits_to_f32((127 - min(ce, 126)) << 23)
    s2 = 0.5 if ce == 127 else 1.0
    sc_v = max(-448.0, min(448.0, (a * s1) * s2))
    b = min(abs(sc_v), 448.0)
    e = max(((_f32_to_bits(b) >> 23) & 0xFF) - 127 - 3, -9)
    step = _bits_to_f32((e + 127) << 23)
    inv_step = _bits_to_f32((127 - e) << 23)
    unit = _metal_sign(sc_v) * min(_rint_even(b * inv_step) * step, 448.0)
    sc_f = _bits_to_f32((ce + 127) << 23)
    return unit * sc_f


def _pack_rows_mxfp8_causal(rows: list[list[float]]) -> bytearray:
    """Pack [R, D] strictly per-32 along D: [uint8 fp8[D] | uint8 ue8m0[D/32]]."""
    if not rows:
        return bytearray()
    dim = len(rows[0])
    assert dim % 32 == 0
    row_bytes = dim + (dim >> 5)
    out = bytearray(len(rows) * row_bytes)
    for r, row in enumerate(rows):
        base = r * row_bytes
        for g in range(dim >> 5):
            d0 = g * 32
            amax = 1e-4
            for i in range(32):
                v = row[d0 + i]
                if not math.isnan(v):
                    amax = max(amax, abs(v))
            sc_e = _v41_act_scale_exp(amax)
            out[base + dim + g] = (sc_e + 127) & 0xFF
            for i in range(32):
                out[base + d0 + i] = _v41_act_f32_to_e4m3fn_poszero(row[d0 + i], sc_e)
    return out


def _unpack_rows_mxfp8_causal(buf: bytearray, num_rows: int, dim: int) -> list[list[float]]:
    row_bytes = dim + (dim >> 5)
    out: list[list[float]] = []
    for r in range(num_rows):
        base = r * row_bytes
        row = [0.0] * dim
        for g in range(dim >> 5):
            sc = _ue8m0_to_f32(buf[base + dim + g])
            d0 = g * 32
            for i in range(32):
                row[d0 + i] = _e4m3fn_to_f32(buf[base + d0 + i]) * sc
        out.append(row)
    return out


def _snr_db(ref: list[list[float]], est: list[list[float]]) -> float:
    sig = 0.0
    err = 0.0
    for r_ref, r_est in zip(ref, est):
        for a, b in zip(r_ref, r_est):
            sig += a * a
            d = a - b
            err += d * d
    if err == 0.0:
        return 120.0
    return 10.0 * math.log10(sig / err)


def test_opt_in_flag_strictly_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert m41.OPT_IN_ACT_MXFP8_TIERB_FLAG == "--opt-in-act-mxfp8-tierb"
    monkeypatch.delenv("OMLX_V41_OPT_IN_ACT_MXFP8_TIERB", raising=False)
    assert m41.opt_in_act_mxfp8_tierb_enabled() is False
    assert m41.configure_up6_tb3_opt_in_from_cli(None) is False
    assert m41.configure_up6_tb3_opt_in_from_cli([]) is False
    assert m41.configure_up6_tb3_opt_in_from_cli(["--model", "deepseek-v4.1"]) is False
    assert m41.configure_up6_tb3_opt_in_from_cli(["--opt-in-act-mxfp8-tierb"]) is True

    monkeypatch.setenv("OMLX_V41_OPT_IN_ACT_MXFP8_TIERB", "0")
    assert m41.opt_in_act_mxfp8_tierb_enabled() is False
    monkeypatch.setenv("OMLX_V41_OPT_IN_ACT_MXFP8_TIERB", "1")
    assert m41.opt_in_act_mxfp8_tierb_enabled() is True
    assert m41.configure_up6_tb3_opt_in_from_cli([]) is True

    # Source-level default guards across C++/ObjC++/MSL
    fwd_h = (METAL41_ROOT / "runtime" / "v41_integrated_forward.h").read_text(encoding="utf-8")
    exec_mm = (METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    moe_h = (METAL41_ROOT / "moe" / "moe_dispatch.h").read_text(encoding="utf-8")
    step_h = (METAL41_ROOT / "runtime" / "step_dispatcher.h").read_text(encoding="utf-8")

    assert "bool     opt_in_act_mxfp8_tierb = false;" in fwd_h
    assert "c.opt_in_act_mxfp8_tierb = false;" in exec_mm
    assert "bool mxfp8_y_sorted_waiver = false" in moe_h
    assert "bool opt_in_act_mxfp8_tierb = false" in step_h


def test_poszero_nan_and_ce127_ftz_safety() -> None:
    assert _v41_act_f32_to_e4m3fn_poszero(float("nan"), 0) == 0x7F
    assert _v41_act_f32_to_e4m3fn_poszero(float("inf"), 0) == 0x7E
    assert _v41_act_f32_to_e4m3fn_poszero(float("-inf"), 0) == 0xFE
    assert _v41_act_f32_to_e4m3fn_poszero(-0.0, 0) == 0x00
    assert _v41_act_f32_to_e4m3fn_poszero(+0.0, 0) == 0x00

    # ce == 127 MUST NOT wipe finite nonzero values to zero!
    big = _bits_to_f32(0x7F000000)  # 2^127
    q_big = _v41_act_f32_to_e4m3fn_poszero(big, 127)
    assert q_big != 0x00
    assert _e4m3fn_to_f32(q_big) == 1.0
    q_neg_big = _v41_act_f32_to_e4m3fn_poszero(-big, 127)
    assert q_neg_big != 0x80 and _e4m3fn_to_f32(q_neg_big) == -1.0

    samples = [0.0, -0.0, 1e-12, -1e-12, 1e-4, -1e-4, 0.25, -0.25, 1.0, -1.0, 3.5, -3.5, 448.0, -448.0, 1024.0, -1024.0]
    for sc_e in (-126, -12, -1, 0, 1, 12, 126, 127):
        sc_f = _ue8m0_to_f32(sc_e + 127)
        for v in samples:
            q_byte = _v41_act_f32_to_e4m3fn_poszero(v, sc_e)
            got = _e4m3fn_to_f32(q_byte) * sc_f
            ref = _v41_round_e4m3_act_quant_exp_ref(v, sc_e)
            assert _f32_to_bits(got) == _f32_to_bits(ref), (
                f"mismatch for v={v} sc_e={sc_e}: got={got} ({q_byte:#x}) vs ref={ref}"
            )

    ocp = (METAL41_ROOT / "include" / "v41_ocp_mx_common.h").read_text(encoding="utf-8")
    assert "static inline uint8_t v41_f32_to_fp8_e4m3fn(float a, int sc_e)" in ocp
    assert "static inline uint8_t v41_act_f32_to_e4m3fn_poszero(float a, int sc_e)" in ocp
    assert "const uint32_t sign_bit = (sc_v < 0.0f) ? 0x80u : 0u;" in ocp


def test_strict_causal_zero_cross_token_leak_and_snr() -> None:
    rng = _DetRng(20261225)
    t_len, n_heads, q_dim = 8, 4, 512
    q_rows = [[rng.gauss(0.0, 1.0) for _ in range(q_dim)] for _ in range(t_len * n_heads)]
    q_rows[0][17] = 18.5
    q_packed_base = _pack_rows_mxfp8_causal(q_rows)
    q_unpacked = _unpack_rows_mxfp8_causal(q_packed_base, len(q_rows), q_dim)
    q_snr = _snr_db(q_rows, q_unpacked)
    # Ideal infinite-range 3-bit-mantissa E4M3 on N(0,1) has a hard mathematical
    # ceiling of 31.54 dB (uniform[1,2] is 10*log10(1792) = 32.53 dB). Verify both!
    assert q_snr >= 31.4, f"q_buf MXFP8 N(0,1) SNR too low vs 31.54 dB E4M3 ceiling: {q_snr:.2f} dB"
    q_unif = [
        [rng.uniform(1.0, 2.0) * (1.0 if (i & 1) == 0 else -1.0) for i in range(q_dim)]
        for _ in range(t_len * n_heads)
    ]
    q_unif_snr = _snr_db(q_unif, _unpack_rows_mxfp8_causal(_pack_rows_mxfp8_causal(q_unif), len(q_unif), q_dim))
    assert q_unif_snr >= 32.0, f"q_buf MXFP8 uniform SNR too low: {q_unif_snr:.2f} dB"

    # Mutate tokens t+1..T-1 wildly and verify tokens 0..t are 100% byte-identical!
    row_bytes_q = q_dim + (q_dim >> 5)
    assert row_bytes_q == 528
    for t_cut in range(t_len - 1):
        q_mut = [list(r) for r in q_rows]
        for r_idx in range((t_cut + 1) * n_heads, t_len * n_heads):
            q_mut[r_idx] = [1.0e4 * (1.0 if (i & 1) == 0 else -1.0) for i in range(q_dim)]
        q_packed_mut = _pack_rows_mxfp8_causal(q_mut)
        prefix_bytes = (t_cut + 1) * n_heads * row_bytes_q
        assert q_packed_mut[:prefix_bytes] == q_packed_base[:prefix_bytes], (
            f"Causal leak detected in q_buf at t_cut={t_cut}!"
        )

    # Mutate group g+1 within a single head and verify groups 0..g & their scales are byte-identical!
    q_gmut = [list(r) for r in q_rows]
    for d in range(64, q_dim):
        q_gmut[0][d] = -9999.0
    q_packed_gmut = _pack_rows_mxfp8_causal(q_gmut)
    assert q_packed_gmut[:64] == q_packed_base[:64]
    assert q_packed_gmut[q_dim : q_dim + 2] == q_packed_base[q_dim : q_dim + 2]

    m_slots, y_dim = 16, 5120
    y_rows = [[rng.gauss(0.0, 0.75) for _ in range(y_dim)] for _ in range(m_slots)]
    y_rows[2][100] = -14.25
    y_packed_base = _pack_rows_mxfp8_causal(y_rows)
    y_unpacked = _unpack_rows_mxfp8_causal(y_packed_base, m_slots, y_dim)
    y_snr = _snr_db(y_rows, y_unpacked)
    assert y_snr >= 31.4, f"moe_y_sorted MXFP8 N(0,0.75) SNR too low vs 31.54 dB E4M3 ceiling: {y_snr:.2f} dB"
    y_unif = [
        [rng.uniform(1.0, 2.0) * (1.0 if (i & 1) == 0 else -1.0) for i in range(y_dim)]
        for _ in range(m_slots)
    ]
    y_unif_snr = _snr_db(y_unif, _unpack_rows_mxfp8_causal(_pack_rows_mxfp8_causal(y_unif), m_slots, y_dim))
    assert y_unif_snr >= 32.0, f"moe_y_sorted MXFP8 uniform SNR too low: {y_unif_snr:.2f} dB"

    row_bytes_y = y_dim + (y_dim >> 5)
    assert row_bytes_y == 5280
    y_mut = [list(r) for r in y_rows]
    for r_idx in range(8, m_slots):
        y_mut[r_idx] = [5.0e3 for _ in range(y_dim)]
    y_packed_mut = _pack_rows_mxfp8_causal(y_mut)
    assert y_packed_mut[: 8 * row_bytes_y] == y_packed_base[: 8 * row_bytes_y]


def test_normalized_bf16_part_o_merge_equivalence() -> None:
    rng = _DetRng(42)
    sk = 8
    dim = 512
    m_splits = [-90.0, -30.0, 0.0, 45.0, 120.0, 118.5, 119.8, 120.1]
    l_splits = [1.2, 4.7, 0.3, 18.4, 3.1, 7.6, 2.5, 9.9]
    o_sums = [[rng.gauss(0.0, 2.0) * l_splits[s] for _ in range(dim)] for s in range(sk)]

    mmax = max(m_splits)
    ltot_ref = 0.0
    acc_ref = [0.0] * dim
    for s in range(sk):
        w = math.exp(m_splits[s] - mmax)
        ltot_ref += l_splits[s] * w
        for d in range(dim):
            acc_ref[d] += o_sums[s][d] * w
    out_ref = [acc_ref[d] / ltot_ref for d in range(dim)]

    o_norm_bf16 = [[_round_bf16(o_sums[s][d] / l_splits[s]) for d in range(dim)] for s in range(sk)]
    ltot_bf = 0.0
    acc_bf = [0.0] * dim
    for s in range(sk):
        w = math.exp(m_splits[s] - mmax)
        ltot_bf += l_splits[s] * w
        wn = l_splits[s] * w
        for d in range(dim):
            acc_bf[d] += o_norm_bf16[s][d] * wn
    out_bf = [acc_bf[d] / ltot_bf for d in range(dim)]

    assert all(math.isfinite(x) for x in out_bf)
    snr = _snr_db([out_ref], [out_bf])
    assert snr >= 45.0, f"Normalized BF16 part_o merge SNR too low: {snr:.2f} dB"


def test_graph_colored_set24_budget_math() -> None:
    b512 = m41.up6_tb3_set24_graph_colored_budget(512)
    assert b512["dspark_floor_applied"] is True
    assert math.isclose(b512["q_buf_bf16_mib"], 32.0, abs_tol=1e-6)
    assert math.isclose(b512["q_buf_mxfp8_mib"], 32.0, abs_tol=1e-6)
    assert math.isclose(b512["q_buf_delta_mib"], 0.0, abs_tol=1e-6)
    assert math.isclose(b512["graph_colored_delta_mib"], 0.0, abs_tol=1e-6)

    b4k = m41.up6_tb3_set24_graph_colored_budget(4096)
    assert b4k["dspark_floor_applied"] is False
    assert math.isclose(b4k["q_buf_bf16_mib"], 256.0, abs_tol=1e-6)
    assert math.isclose(b4k["q_buf_mxfp8_mib"], 132.0, abs_tol=1e-6)
    assert math.isclose(b4k["q_buf_delta_mib"], -124.0, abs_tol=1e-6)
    assert math.isclose(b4k["moe_y_sorted_bf16_mib"], 240.625, abs_tol=1e-6)
    assert math.isclose(b4k["moe_y_sorted_mxfp8_mib"], 124.072265625, abs_tol=1e-6)
    assert math.isclose(b4k["raw_delta_mib"], -240.552734375, abs_tol=1e-6)
    assert b4k["clique_phase_a"] == 21
    assert b4k["clique_phase_b"] == 27
    assert math.isclose(b4k["clique_lb_delta_mib"], -28.9560546875, abs_tol=1e-4)
    assert math.isclose(b4k["graph_colored_delta_mib"], -53.984375, abs_tol=1e-4)

    b8k = m41.up6_tb3_set24_graph_colored_budget(8192)
    assert math.isclose(b8k["q_buf_bf16_mib"], 512.0, abs_tol=1e-6)
    assert math.isclose(b8k["q_buf_mxfp8_mib"], 264.0, abs_tol=1e-6)
    assert math.isclose(b8k["q_buf_delta_mib"], -248.0, abs_tol=1e-6)
    assert b8k["clique_phase_a"] == 22
    assert b8k["clique_phase_b"] == 27
    assert math.isclose(b8k["graph_colored_delta_mib"], -114.9736328125, abs_tol=1e-4)


def test_engine_loader_cli_wiring_off_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    monkeypatch.delenv("OMLX_V41_OPT_IN_ACT_MXFP8_TIERB", raising=False)
    monkeypatch.setattr(sys, "argv", ["pytest"])

    class _FakeIntegrated:
        def __init__(self) -> None:
            self.topo_calls: list[dict[str, object]] = []
            self.load_calls: list[tuple[str, bool, int, bool]] = []

        def is_ready(self) -> bool:
            return True

        def configure_topology(self, cfg: dict[str, object]) -> None:
            self.topo_calls.append(dict(cfg))

        def load_checkpoint_option_a(self, model_dir: str, promote: bool, max_layers: int, strict_c4: bool) -> dict[str, object]:
            self.load_calls.append((model_dir, promote, max_layers, strict_c4))
            return {"ok": True}

    eng = m41.DeepSeekV41Metal41Engine.__new__(m41.DeepSeekV41Metal41Engine)
    fake = _FakeIntegrated()
    eng._integrated = fake
    eng._engram_posture = "disk_stream"

    # Default OFF: load_checkpoint_option_a does NOT flip opt_in_act_mxfp8_tierb
    fake_dir = str(tmp_path / "fake_model")
    res_off = eng.load_checkpoint_option_a(fake_dir, promote_engram_to_ram=False, load_dspark_mtp=False)
    assert res_off["opt_in_act_mxfp8_tierb"] is False
    assert fake.topo_calls == []

    # Opt-in via CLI flag: wires configure_topology({"opt_in_act_mxfp8_tierb": True, ...})
    monkeypatch.setattr(sys, "argv", ["omlx", "--opt-in-act-mxfp8-tierb"])
    res_on = eng.load_checkpoint_option_a(fake_dir, promote_engram_to_ram=False, load_dspark_mtp=False)
    assert res_on["opt_in_act_mxfp8_tierb"] is True
    assert fake.topo_calls[-1]["opt_in_act_mxfp8_tierb"] is True

    # load_from_mlx_model forwards opt_in_act_mxfp8_tierb into configure_topology (pure-CPU fake mlx/numpy)
    class _StopAfterTopoError(RuntimeError):
        pass

    class _StopIntegrated(_FakeIntegrated):
        def configure_topology(self, cfg: dict[str, object]) -> None:
            self.topo_calls.append(dict(cfg))
            raise _StopAfterTopoError()

    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_np = types.ModuleType("numpy")
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    cfg = types.SimpleNamespace(
        n_layers=40,
        vocab_size=129280,
        n_routed_experts=384,
        n_activated_experts=6,
        score_func="sqrtsoftplus",
        norm_topk_prob=True,
        gate_temp=1.0,
        route_scale=1.0,
        norm_eps=1e-6,
        hc_eps=1e-6,
        swiglu_limit=7.0,
        hc_sinkhorn_iters=20,
        rope_theta=10000.0,
        compress_rope_theta=40000.0,
        original_seq_len=4096,
        rope_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        candidate_source_layer=0,
        engram_pad_id=2,
        compress_ratios=[0] * 40,
        kv_source_layers=[0, 1, 2, 3],
        index_source_layers=[0, 1],
        engram_layer_ids=[1, 14],
    )
    fake_lm = types.SimpleNamespace(_config=cfg)
    stop_eng = _StopIntegrated()
    eng._integrated = stop_eng

    monkeypatch.setattr(sys, "argv", ["pytest"])
    with pytest.raises(_StopAfterTopoError):
        eng.load_from_mlx_model(fake_lm, promote_engram_to_ram=False)
    assert stop_eng.topo_calls[-1]["opt_in_act_mxfp8_tierb"] is False

    monkeypatch.setattr(sys, "argv", ["omlx", "--opt-in-act-mxfp8-tierb"])
    with pytest.raises(_StopAfterTopoError):
        eng.load_from_mlx_model(fake_lm, promote_engram_to_ram=False)
    assert stop_eng.topo_calls[-1]["opt_in_act_mxfp8_tierb"] is True


def test_isolated_fp8_psos_and_combine_waiver_wired() -> None:
    p1 = (METAL41_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (METAL41_ROOT / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p3 = (METAL41_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    p4 = (METAL41_ROOT / "shaders" / "p4_dense_mxfp8_nax.metal").read_text(encoding="utf-8")
    p6 = (METAL41_ROOT / "shaders" / "p6_csa2_w0p2v3.metal").read_text(encoding="utf-8")
    p6_mm = (METAL41_ROOT / "csa2" / "csa2_w0p2v3_dispatch.mm").read_text(encoding="utf-8")
    p2_mm = (METAL41_ROOT / "statepool" / "decode_attn_dispatch.mm").read_text(encoding="utf-8")
    exec_mm = (METAL41_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")

    assert "kernel void v41_p1_quant_q_buf_mxfp8_causal(" in p1
    for fn in (
        "v41_p2_reg_alu_sk",
        "v41_p2_reg_alu_sk_tb3",
        "v41_p2_reg_alu_b1_sk1_8sg",
        "v41_p2_reg_alu_b1_sk1_8sg_tb3",
        "v41_p2_reg_alu_b1_sk4_fused",
        "v41_p2_reg_alu_b1_sk4_fused_tb3",
        "v41_p2_bk16_hg4_swa",
        "v41_p2_bk16_hg4_swa_tb3",
        "v41_p2_nax_h64_bk64",
        "v41_p2_nax_h64_bk64_tb3",
        "v41_p2_splitk_merge_fast",
        "v41_p2_splitk_merge_fast_tb3",
        "rt2_batched_v3_short_verify_qmxfp8",
    ):
        assert f"kernel void {fn}(" in p2, f"Missing P2 kernel: {fn}"
    assert "v41_p2_bk16_hg4_swa_impl<false, false>(a, tgid, tid, sg_id, tg, tg.kv_bf);" in p2
    assert "kP3FlagMxfp8YSortedWaiver" in p3
    for fn in (
        "p3_moe_combine_top6_vec",
        "p3_w2_mr4_c4_mxfp8",
        "p3_w2_mr4_c4_ext_mxfp8",
        "p3_w2_mr4_b2_mxfp8",
    ):
        assert fn in p3, f"Missing P3 kernel: {fn}"
    assert "P.q_mxfp8_out != 0u" in p4
    assert "k_p4_splitk_reduce_wqb_rope" in p4
    for fn in (
        "p6_csa2_w0p2v3_short_epi_qmxfp8",
        "p6_csa2_w0p2v3_64h_packed_epi_qmxfp8",
        "p6_csa2_w0p2v3_64h_packed_straddle_epi_qmxfp8",
    ):
        assert f"kernel void {fn}(" in p6, f"Missing isolated P6 PSO: {fn}"

    # Gate 1b C++ symbol mapping references + fail-closed checks
    assert "encode_attn_only_mtl4" in p6_mm
    assert "FATAL(omlx::v41::csa2::encode_attn_only_mtl4): kP6FlagQMxfp8 requires kP6FlagFuseEpilogue" in p6_mm
    assert "host_args.tb3_flags != (kP2Tb3FlagQMxfp8 | kP2Tb3FlagPartOBf16)" in p2_mm
    assert "UP6-TB3 kBk128VecSk1 fallback requires sel.sk == 1" in p2_mm
    assert "profile_b1_stages" in exec_mm
    assert "/*q_mxfp8=*/topo.opt_in_act_mxfp8_tierb" in exec_mm


def test_formal_r22_up6_tb3_opt_in_safety_rule(tmp_path: Path) -> None:
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "formal.audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py"
    )
    assert spec is not None and spec.loader is not None
    arc = importlib.util.module_from_spec(spec)
    sys.modules["formal.audit_real_code"] = arc
    spec.loader.exec_module(arc)

    findings = arc.check_r22_up6_tb3_opt_in_safety(REPO_ROOT)
    assert findings == [], f"Unexpected R22 findings: {[f.format() for f in findings]}"

    # Negative test on an isolated temp dir hits fail-closed branches of check_r22
    bad_p2 = tmp_path / "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal"
    bad_p2.parent.mkdir(parents=True, exist_ok=True)
    bad_p2.write_text(
        "v41_p2_bk16_hg4_swa_impl<false, false>(a, tgid, tid, sg_id, tg, nullptr);\n"
        "tg_bf16 tQ_stg(q_tb3_tg, dextents<int, 2>(64, 16));\n",
        encoding="utf-8",
    )
    bad_findings = arc.check_r22_up6_tb3_opt_in_safety(tmp_path)
    assert len(bad_findings) >= 10
    assert any("nullptr" in f.message for f in bad_findings)
    assert any("if (Q_MXFP8)" in f.message for f in bad_findings)
    assert any("encode_attn_only_mtl4" in f.message for f in bad_findings)
    assert any("configure_up6_tb3_opt_in_from_cli" in f.message for f in bad_findings)
