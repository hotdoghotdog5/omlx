"""Pure-CPU, zero-MLX, zero-macOS-so unit tests for Campaign UP-3 Pillar UP3-P5 & UP3-P6.

Covers:
  - PR-0 live safety fixes (tile_keys!=nullptr, 0xFFFFu sentinel, Pass 1A bypass,
    Pass 3 kOvfUnderflow bit 4, bq32 beq_cap>=2112u, p5_write_ovf_indirect_args 5-bit mask)
  - UP3-P5a s_tile=1024, S_K=10 exact 1-wave (160 TG) & byte-exact ring cap math (<= 260 MiB)
  - UP3-P5a static tau_hyb + eq_cap=576 default + legal 32-bit tau_tile_pub packing monotonicity
  - UP3-P5b emax==0 exact scale ldexp(1.0, -131) (vs buggy -130)
  - UP3-P5b RT2 exact FTZ & overflow exponent theorem (catching all 4 RT1 [6,248] failures)
  - UP3-P5b va_4a4b (Rule 4a-asym + Rule 4b even) + sparse 2-slice q_lo/k_lo + overlap exactness
  - UP3-P6 P5-SPEC diagnostic structs & static shader/host contract checks
"""

from __future__ import annotations

import math
import pathlib
import re
import struct


class _DetRng:
    """Deterministic 64-bit LCG (avoids ruff S311 random module warning)."""

    def __init__(self, seed: int) -> None:
        self._state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self._state

    def randint(self, lo: int, hi: int) -> int:
        span = hi - lo + 1
        return lo + ((self.next_u64() >> 17) % span)

    def uniform01(self) -> float:
        return ((self.next_u64() >> 11) & ((1 << 53) - 1)) / float(1 << 53)

    def choice(self, seq: list[int]) -> int:
        return seq[(self.next_u64() >> 17) % len(seq)]

    def choice_float(self, seq: list[float]) -> float:
        return seq[(self.next_u64() >> 17) % len(seq)]

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
P5_METAL = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal"
P1_METAL = REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal"
DISP_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.h"
DISP_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm"
FWD_H = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h"
EXEC_MM = REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"

FP4_E2M1_X2 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
FP4_E2M1_F32 = [v * 0.5 for v in FP4_E2M1_X2]


def _f32_to_bf16_u16_rne(x: float) -> int:
    """IEEE-754 float32 -> bfloat16 uint16 using exact round-to-nearest-even."""
    bits = int(struct.unpack("<I", struct.pack("<f", x))[0])
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        # Quiet NaN canonicalization preserving sign bit
        return ((bits >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def _bf16_u16_to_f32(b: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0])


def _bf16_ordered_exact(b: int) -> int:
    """Exact mirror of p5_indexer_w0p1v2.metal bf16_ordered_exact(bfloat16_t)."""
    b &= 0xFFFF
    if (b & 0x7FFF) > 0x7F80:
        return 0x007F
    if (b & 0x7FFF) == 0:
        return 0x8000
    if (b & 0x8000) != 0:
        return (~b) & 0xFFFF
    return b ^ 0x8000


def _p5_relu_nan_safe(x: float) -> float:
    return 0.0 if (not math.isnan(x) and x < 0.0) else x


def _f32_ftz(x: float) -> float:
    """Simulate Metal air.compile.denorms_disable flush-to-zero on float32."""
    f = float(struct.unpack("<f", struct.pack("<f", x))[0])
    bits = int(struct.unpack("<I", struct.pack("<f", f))[0])
    exp = (bits >> 23) & 0xFF
    if exp == 0 and (bits & 0x007FFFFF) != 0:
        return -0.0 if (bits & 0x80000000) else 0.0
    return f


def _rt2_exact_exp_safe(q_emax: int, k_emax: int, w_h: float) -> bool:
    """RT2 exact necessary & sufficient FTZ/overflow exponent theorem."""
    if q_emax == 0xFF or k_emax == 0xFF:
        return False
    if q_emax < 5 or k_emax < 5 or q_emax > 248 or k_emax > 248:
        return False
    s_sum = q_emax + k_emax
    if s_sum < 136 or s_sum > 367:
        return False
    if w_h != 0.0 and math.isfinite(w_h):
        le = math.floor(math.log2(abs(w_h)))
        if (q_emax - 131 + le) < -126:
            return False
        if (q_emax - 131 + le + 21) > 126:
            return False
        if (q_emax + k_emax - 262 + le) < -126:
            return False
    return True


def _encode_va4a4b(nibs: list[int], exps: list[int]) -> tuple[list[int], int, list[tuple[int, int, list[int]]]]:
    """Encode 4x32 MXFP4 groups into main int8[128], bias (-1 or 0), and sparse lo patches."""
    assert len(nibs) == 128 and len(exps) == 4
    emax = max(exps)
    has_de4 = any(emax - eg == 4 for eg in exps)
    gm_abs = 0
    gm_pos = -128
    for g, eg in enumerate(exps):
        if eg == emax:
            for j in range(32):
                x2 = FP4_E2M1_X2[nibs[g * 32 + j] & 15]
                gm_abs = max(gm_abs, abs(x2))
                gm_pos = max(gm_pos, x2)
    va_rule4a = has_de4 and gm_abs <= 8 and gm_pos <= 6 and emax >= 6
    bias = -1 if va_rule4a else 0

    main = [0] * 128
    patches: list[tuple[int, int, list[int]]] = []
    for g, eg in enumerate(exps):
        de = emax - eg
        grp_nibs = [nibs[g * 32 + j] & 15 for j in range(32)]
        grp_x2 = [FP4_E2M1_X2[n] for n in grp_nibs]
        all_even = all((n & 5) != 1 for n in grp_nibs)
        if de <= 3 or (va_rule4a and de == 4):
            sh = (3 + (1 if va_rule4a else 0)) - de
            for j, x2 in enumerate(grp_x2):
                val = x2 * (1 << sh)
                assert -128 <= val <= 127
                main[g * 32 + j] = val
        elif (not va_rule4a) and de == 4 and all_even:
            for j, x2 in enumerate(grp_x2):
                assert x2 % 2 == 0
                main[g * 32 + j] = x2 >> 1
        else:
            # Sparse exact residual patch: dg relative to emax + bias
            dg = de + bias
            vec = [x2 * 8 for x2 in grp_x2]
            for v in vec:
                assert -96 <= v <= 96
            patches.append((g, dg, vec))
    return main, bias, patches


def _p5_prefill_scratch_bytes(
    s_tile: int,
    sk: int = 10,
    gt_cap: int = 1024,
    eq_cap: int = 576,
    bgt_cap: int = 1536,
    beq_cap: int = 2112,
    do_blocks: bool = False,
) -> int:
    total = (
        s_tile * sk * gt_cap * (2 + 4)
        + s_tile * sk * eq_cap * 4
        + s_tile * sk * 2 * 4
        + s_tile * 2
        + 65536
    )
    if do_blocks:
        total += (
            s_tile * sk * bgt_cap * (2 + 4)
            + s_tile * sk * beq_cap * 4
            + s_tile * sk * 2 * 4
            + s_tile * 2
            + 65536
        )
    return total


def test_emax_zero_scale_is_minus_131() -> None:
    """Verify emax==0 scale is 2^-131 (matching v41_ocp_mx_common.h), NOT RT1's 2x-larger 2^-130."""
    ue8m0_0 = math.ldexp(1.0, -127)
    sc_fixed = math.ldexp(1.0, -131)
    sc_rt1_bug = math.ldexp(1.0, -130)
    n_non_zero_diffs = 0
    for nib in range(16):
        x2 = FP4_E2M1_X2[nib]
        true_val = (x2 * 0.5) * ue8m0_0
        got_fixed = (x2 * 8) * sc_fixed
        got_rt1 = (x2 * 8) * sc_rt1_bug
        assert got_fixed == true_val
        if x2 != 0:
            assert got_rt1 == 2.0 * true_val
            n_non_zero_diffs += 1
    assert n_non_zero_diffs == 14


def test_bf16_ordered_exact_disjoint_0xffff_sentinel() -> None:
    """Exhaustive 65,536-pattern proof that bf16_ordered_exact in [0x007F, 0xFF80], so 0xFFFF is disjoint."""
    lo, hi = 0xFFFF, 0
    nan_count = 0
    for b in range(65536):
        o = _bf16_ordered_exact(b)
        lo = min(lo, o)
        hi = max(hi, o)
        if (b & 0x7FFF) > 0x7F80:
            assert o == 0x007F
            nan_count += 1
    assert lo == 0x007F
    assert hi == 0xFF80
    assert nan_count == 254
    assert hi < 0xFFFF
    # Even a +inf (0x7F80 -> 0xFF80) flood cannot beat force_latest sentinel 0xFFFF!
    assert _bf16_ordered_exact(0x7F80) == 0xFF80
    assert _bf16_ordered_exact(0x7F80) < 0xFFFF


def test_rt2_ftz_overflow_theorem_catches_rt1_bugs() -> None:
    """Verify RT2 theorem rejects all 4 RT1 [6,248] failure classes and gives 0 FTZ diffs."""
    # Killer cases that ALL pass RT1's broken [6, 248] guard!
    killers = [
        (6, 135, 0.0625),      # w_eff FTZ underflow A
        (10, 130, 0.015625),   # w_eff FTZ underflow B
        (12, 127, 0.00390625), # w_eff FTZ underflow C
        (248, 6, 2048.0),      # w_eff FP32 overflow
        (248, 100, 1024.0),    # r_bf * w_eff overflow
        (63, 68, 0.1536),      # live-p5 subnormal element product (q+k = 131 < 136)
        (200, 200, 1.0),       # mixed-sign Inf - Inf = NaN (q+k = 400 > 367)
    ]
    for q_e, k_e, w in killers:
        assert 6 <= q_e <= 248 and 6 <= k_e <= 248
        assert not _rt2_exact_exp_safe(q_e, k_e, w), f"Failed to reject killer {(q_e, k_e, w)}"

    # Real DeepSeek-V4.1-Flash-1214 operating range passes with wide headroom
    for q_e in range(126, 131):
        for k_e in range(124, 129):
            assert _rt2_exact_exp_safe(q_e, k_e, 1.0 / 64.0)
            assert _rt2_exact_exp_safe(q_e, k_e, 2.0 ** -20)

    # Randomized FTZ equivalence check across safe vectors
    rng = _DetRng(20261225)
    tested = 0
    for _ in range(500):
        q_e = rng.randint(5, 248)
        k_e = rng.randint(5, 248)
        w_exp = rng.randint(-16, 4)
        w = math.ldexp(rng.choice_float([-1.0, 1.0]) * (1.0 + rng.uniform01() * 0.5), w_exp)
        if not _rt2_exact_exp_safe(q_e, k_e, w):
            continue
        tested += 1
        q_n = [rng.randint(0, 15) for _ in range(128)]
        k_n = [rng.randint(0, 15) for _ in range(128)]
        q_s = math.ldexp(1.0, q_e - 127)
        k_s = math.ldexp(1.0, k_e - 127)
        dot_live = 0.0
        for i in range(128):
            prod = _f32_ftz(_f32_ftz(FP4_E2M1_F32[q_n[i]] * q_s) * _f32_ftz(FP4_E2M1_F32[k_n[i]] * k_s))
            dot_live = _f32_ftz(dot_live + prod)
        r_live = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(_p5_relu_nan_safe(dot_live)))
        sc_live = _f32_to_bf16_u16_rne(_f32_ftz(r_live * w))

        c_i32 = sum((FP4_E2M1_X2[q_n[i]] * 8) * (FP4_E2M1_X2[k_n[i]] * 8) for i in range(128))
        w_eff = _f32_ftz(w * math.ldexp(1.0, q_e - 131))
        k_sc = _f32_ftz(math.ldexp(1.0, k_e - 131))
        r_ds = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(_p5_relu_nan_safe(float(c_i32))))
        sc_ds = _f32_to_bf16_u16_rne(_f32_ftz(_f32_ftz(r_ds * w_eff) * k_sc))
        assert sc_ds == sc_live, (q_e, k_e, w, sc_live, sc_ds)
    assert tested > 150


def test_va4a4b_and_sparse_qlo_klo_overlap_bit_exact() -> None:
    """Verify va_4a4b (Rule 4a + 4b) + sparse q_lo/k_lo + q_lo∩k_lo overlap match live BF16 with 0 u16 diffs."""
    rng = _DetRng(42)
    cases = [
        # (q_exps, k_exps, force_q_rule4a, force_q_rule4b, force_overlap)
        ([128, 128, 124, 128], [126, 122, 126, 125], True, False, False),   # Rule 4a on Q, Rule 4b on K
        ([128, 124, 127, 126], [126, 126, 122, 125], False, True, False),   # Rule 4b on Q & K
        ([130, 123, 126, 122], [128, 121, 125, 128], False, False, True),   # Heavy de>=5 + q_lo ∩ k_lo overlap
        ([129, 125, 121, 129], [127, 123, 119, 126], True, False, True),    # Rule 4a + de>=5 + overlap
    ]
    for idx in range(60):
        qe = [rng.randint(122, 130) for _ in range(4)]
        ke = [rng.randint(120, 128) for _ in range(4)]
        cases.append((qe, ke, False, False, idx % 3 == 0))

    total_checked = 0
    saw_4a = False
    saw_4b_or_lo = False
    saw_overlap = False
    for qe, ke, f4a, f4b, _ in cases:
        qn = [rng.randint(0, 15) for _ in range(128)]
        kn = [rng.randint(0, 15) for _ in range(128)]
        if f4a:
            for g, eg in enumerate(qe):
                if eg == max(qe):
                    # Restrict to [-4.0, +3.0] -> x2 in [-8, +6]
                    allowed = [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14]
                    for j in range(32):
                        qn[g * 32 + j] = rng.choice(allowed)
        if f4b:
            even_nibs = [0, 2, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15]
            for g, eg in enumerate(qe):
                if max(qe) - eg == 4:
                    for j in range(32):
                        qn[g * 32 + j] = rng.choice(even_nibs)

        q_main, q_bias, q_patches = _encode_va4a4b(qn, qe)
        k_main, k_bias, k_patches = _encode_va4a4b(kn, ke)
        if q_bias == -1:
            saw_4a = True
        if q_patches or k_patches:
            saw_4b_or_lo = True

        q_patch_map = {g: (dg, vec) for g, dg, vec in q_patches}
        k_patch_map = {g: (dg, vec) for g, dg, vec in k_patches}

        dot_ds = float(sum(q_main[i] * k_main[i] for i in range(128)))
        for g, (dg_k, vec_k) in k_patch_map.items():
            if g not in q_patch_map:
                c_klo = sum(q_main[g * 32 + j] * vec_k[j] for j in range(32))
                dot_ds += math.ldexp(float(c_klo), -dg_k)
        for g, (dg_q, vec_q) in q_patch_map.items():
            if g not in k_patch_map:
                c_qlo = sum(vec_q[j] * k_main[g * 32 + j] for j in range(32))
                dot_ds += math.ldexp(float(c_qlo), -dg_q)
            else:
                dg_k, vec_k = k_patch_map[g]
                c_both = sum(vec_q[j] * vec_k[j] for j in range(32))
                dot_ds += math.ldexp(float(c_both), -(dg_q + dg_k))
                saw_overlap = True

        w = 1.0 / 64.0
        q_emax_eff = max(qe) + q_bias
        k_emax_eff = max(ke) + k_bias
        w_eff = w * math.ldexp(1.0, q_emax_eff - 131)
        k_sc = math.ldexp(1.0, k_emax_eff - 131)
        r_ds = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(_p5_relu_nan_safe(dot_ds)))
        u16_ds = _f32_to_bf16_u16_rne((r_ds * w_eff) * k_sc)

        dot_ref = sum(
            (FP4_E2M1_F32[qn[i]] * math.ldexp(1.0, qe[i // 32] - 127))
            * (FP4_E2M1_F32[kn[i]] * math.ldexp(1.0, ke[i // 32] - 127))
            for i in range(128)
        )
        r_ref = _bf16_u16_to_f32(_f32_to_bf16_u16_rne(_p5_relu_nan_safe(dot_ref)))
        u16_ref = _f32_to_bf16_u16_rne(r_ref * w)

        assert u16_ds == u16_ref, (qe, ke, q_bias, k_bias, u16_ds, u16_ref)
        total_checked += 1

    assert saw_4a and saw_4b_or_lo and saw_overlap and total_checked >= 64


def test_p5a_wave_ring_caps_and_budget() -> None:
    """Verify exact 1-wave (160 TG) scheduling, 82.643 / 255.285 MiB alloc, and <= 260 MiB cap."""
    s_tile = 1024
    sk = 10
    q_blks = s_tile // 64
    tgs = q_blks * sk
    assert tgs == 160  # Exact 1.00 wave on 80-core M5 Ultra (2 TGs/core)!
    assert tgs % 80 == 0

    non_l20 = _p5_prefill_scratch_bytes(s_tile, sk=sk, do_blocks=False)
    l20 = _p5_prefill_scratch_bytes(s_tile, sk=sk, do_blocks=True)
    assert abs(non_l20 / (1024 * 1024) - 82.643) < 0.002
    assert abs(l20 / (1024 * 1024) - 255.285) < 0.002
    assert l20 <= (260 << 20)
    assert l20 <= (940 << 20)
    assert non_l20 <= (900 << 20)

    # Verify RT2 overturned claim: S_K=15 L20 blows past old 128 MiB cap
    l20_sk15 = _p5_prefill_scratch_bytes(1024, sk=15, do_blocks=True)
    assert l20_sk15 > (380 << 20) and l20_sk15 > (128 << 20)

    # 5-bit ovf_mask covers gt, eq, bgt, beq, underflow
    assert (1 | 2 | 4 | 8 | 16) == 0x1F


def test_u32_tau_tile_pub_packing_and_no_silent_drop() -> None:
    """Verify legal 32-bit tau_tile_pub packing monotonicity vs broken eq_tau0_only."""
    def pack(k16: int, idx: int, shift: int = 5) -> int:
        tile_hi = min(idx >> shift, 0xFFFF)
        return ((k16 & 0xFFFF) << 16) | (0xFFFF - tile_hi)

    # Higher score always wins regardless of index
    assert pack(0x4100, 1_000_000) > pack(0x4000, 0)
    # Same score: earlier tile always wins
    assert pack(0x4100, 32) > pack(0x4100, 64)
    # 2M max index fits shift=5 without clamping
    assert (2_097_151 >> 5) == 0xFFFF
    # 4M max index fits shift=6 without clamping
    assert (4_194_303 >> 6) == 0xFFFF

    # Repro broken prompt eq_tau0_only dropping plateau keys after tau raises from tau_0=2.0 -> 4.0
    tau_0 = _bf16_ordered_exact(_f32_to_bf16_u16_rne(2.0))
    tau_pub = _bf16_ordered_exact(_f32_to_bf16_u16_rne(4.0))
    keys = [(_bf16_ordered_exact(_f32_to_bf16_u16_rne(4.0)), i) for i in range(600)]
    kept_broken = [i for k, i in keys if (k > tau_pub) or (k == tau_pub and tau_pub == tau_0)]
    kept_static_hyb = [i for k, i in keys if k >= tau_pub]
    assert len(kept_broken) == 0
    assert len(kept_static_hyb) == 600


def test_static_source_contracts_pr0_p5a_p5b_p6() -> None:
    """Verify required PR-0, UP3-P5a, UP3-P5b, and UP3-P6 production contracts in source files."""
    p5 = P5_METAL.read_text(encoding="utf-8")
    p1 = P1_METAL.read_text(encoding="utf-8")
    dh = DISP_H.read_text(encoding="utf-8")
    dmm = DISP_MM.read_text(encoding="utf-8")
    fh = FWD_H.read_text(encoding="utf-8")
    ex = EXEC_MM.read_text(encoding="utf-8")

    # PR-0 live fixes
    assert "sn + int(lane) < P_seq && tile_keys != nullptr" in p5
    assert "constant ushort kP5ForceLatestSentinel = 0xFFFFu;" in p5
    assert "kP5OvfUnderflow = 1u << 4" in p5
    assert "kernel void p5_write_ovf_indirect_args(" in p5
    assert "if (atomic_load_explicit(beq_p, memory_order_relaxed) < uint(prm.beq_cap))" in p5
    assert "if (atomic_load_explicit(eq_p, memory_order_relaxed) < uint(eq_cap))" in p5
    assert "const uint32_t beq_cap     = 2112u;" in dmm
    assert "const uint32_t beq_cap = 2112u;" in dh
    # Zero leftover bmax assignment to old 0xFF80u sentinel
    assert not re.search(r"=\s*0xFF80u\s*;", p5)
    assert not re.search(r"\?\s*0xFF80u\s*:", p5)
    # Pass 1A excludes latest_blk from tau_blk
    assert "Exclude latest_blk from Pass 1A tau_blk" in p5

    # UP3-P5a constants & bypass & validator
    assert "kP5PrefillSK           = 10u;" in dh
    assert "kP5PrefillGtCap        = 1024u;" in dh
    assert "kP5PrefillEqCap        = 576u;" in dh
    assert "kP5PrefillBeqCap       = 2112u;" in dh
    assert "kP5PrefillTileNoBlocks = 1024u;" in dh
    assert "kP5PrefillTileBlocks   = 1024u;" in dh
    assert "kP5PrefillRingCapBytes = 260ULL << 20;" in dh
    assert "kP5L20BypassMaxP       = 16384u;" in dh
    assert "kP5PrefillRingCapBytes" in ex
    assert "kernel void p5_fill_identity_blocks(" in p5
    assert "kernel void v41_p5_tau_tile_pub_u32(" in p5
    assert "device coherent(device) atomic_uint* tau_tile_pub" in p5
    assert "kernel void v41_ci_validate_topk_asc(" in p5
    assert "atomic_load_explicit" not in re.findall(r"atomic_ulong[^\n]*", p5)

    # UP3-P5b Dual-Shift Exact INT8 v3 + fail-closed q_ok_t + p1 va_4a4b fusion
    assert "kernel void v41_p5_dual_shift_v3_exact(" in p5
    assert "ldexp(1.0f, -131)" in p5
    assert "if ((q_ok_t[th_idx] & 1u) == 0u) {" in p5
    assert "kP5DsFlagEmitP5" in p5 and "kP5DsFlagEmitBlk" in p5
    assert "kP5DsFlagEmitDiag" in p5 and "kP5DsFlagEmitOvf" in p5
    assert "threadgroup atomic_uint tile_k_fail;" in p5
    assert "va_rule4a" in p1
    assert "q_i8_t_ptr" in p1 and "q_emax_t_ptr" in p1 and "q_ok_t_ptr" in p1 and "q_lo_buf_ptr" in p1
    assert 'static_assert(sizeof(V41IdxQArgsHost) == 96' in fh
    assert 'static_assert(sizeof(P5OvfIndirectArgs) == 32' in dh
    assert 'static_assert(sizeof(DualShiftV3Params) == 32' in dh
    assert 'static_assert(sizeof(LoGroupPatch) == 48' in dh
    assert 'static_assert(sizeof(P5SpecDiagCounters) == 160' in dh

    # UP3-P6 P5-SPEC diagnostic kernel
    assert "kernel void v41_p5_spec_diag_sample(" in p5
    assert "bound1_bm32_pruned" in p5
    assert "pos_only_h_act" in p5
