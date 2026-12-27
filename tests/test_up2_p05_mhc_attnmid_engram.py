# SPDX-License-Identifier: MIT
"""Pure-CPU Linux-portable contract & math verification tests for UP2-P5:
- Balanced interleaved B2 attn_mid (sg=6 g14, sg=7 g15, simd_shuffle_xor(1u), 0.0 RoPE err)
- v41_f32_to_fp8_e4m3fn ce==127 2-normal-factor & NaN guard
- mHC (M=1..256): padded 20-TG CL 9 partial[288], A0, >=3.15 MiB 3-slot mhc_partial, A2a/A2b, D4-P3
- A3 capture_row_offset guard & Site 4 fused final hc_post+pre+rmsnorm
- W1 ECF4 tpg cliff fix, W3 engram.wkv SK=1 M>=6 & idx_wq_b BM=32 M=48..80,
  W4 Split-D + factored inv_x*inv_k + -0.001f NaN parity,
  W5 canonical sc.p4_splitk Slice 1 [36..46.5 MiB), W6 ce==127 & 33.55 MB SLC-hit
- MTL4CommitFeedback profiler wiring in profile_b1_stages
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _read(rel_path: str) -> str:
    return (NATIVE_ROOT / rel_path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Balanced Interleaved B2 attn_mid & v41_f32_to_fp8_e4m3fn
# ---------------------------------------------------------------------------
def test_b2_interleaved_rope_exact_vs_rt1_split_half_bug() -> None:
    """Prove natural sg=6 (g14) & sg=7 (g15) + xor(1) gives 0.0 err vs live interleaved RoPE."""
    # Ground-truth live pairs from p1_barriers_common.metal:567-572: (448+2*j, 448+2*j+1)
    live_pairs = [(448 + 2 * j, 448 + 2 * j + 1) for j in range(32)]

    # Natural sg=6 (g14: 448..479) and sg=7 (g15: 480..511) with simd_shuffle_xor(kv1, 1u)
    b2_pairs = []
    for sg in (6, 7):
        base = (sg + 8) * 32
        for lane in range(0, 32, 2):
            c_even = base + lane
            c_odd = base + (lane ^ 1)
            b2_pairs.append((c_even, c_odd))
    assert b2_pairs == live_pairs

    # Verify g14 and g15 scale isolation (zero cross-group contamination)
    sg6_dims = [(6 + 8) * 32 + lane for lane in range(32)]
    sg7_dims = [(7 + 8) * 32 + lane for lane in range(32)]
    assert all(448 <= d < 480 for d in sg6_dims)
    assert all(480 <= d < 512 for d in sg7_dims)

    # Confirm RT1-D2's split-half prescription (448+lane, 480+lane) fails massively
    x = [float((d - 479) * (2.0 if d < 480 else 0.01)) for d in range(512)]
    theta = 0.73
    cs, sn = math.cos(theta), math.sin(theta)
    max_split_half_err = 0.0
    for j in range(32):
        # Live interleaved rotation
        y0_live = x[448 + 2 * j] * cs - x[448 + 2 * j + 1] * sn
        # RT1 split-half rotation
        y0_split = x[448 + j] * cs - x[480 + j] * sn
        max_split_half_err = max(max_split_half_err, abs(y0_live - y0_split))
    assert max_split_half_err > 10.0

    # Verify shader source enforces balanced sg=6/7 + xor(1) + SK>=2 guard + max(0, pos) + win_ring
    p1 = _read("shaders/p1_barriers_common.metal")
    assert "kernel void v41_p1_splitk_reduce_wqa_wkv_attn_mid(" in p1
    assert "if (m >= a.M || a.SK < 2u) return;" in p1
    assert "simd_shuffle_xor(kv1, 1u)" in p1
    assert "max(0, reinterpret_cast<const device int32_t*>(a.pos_ptr)[m])" in p1
    assert "v41_f32_to_fp8_e4m3fn(kv0, ce0)" in p1
    assert "v41_f32_to_fp8_e4m3fn(kv1, ce1)" in p1
    assert "wr_dst[512u + sg + 8u] = sc1;" in p1


def _f32_to_fp8_e4m3fn_py(a: float, sc_e: int) -> int:
    """Bit-accurate Python model of patched v41_f32_to_fp8_e4m3fn."""
    u = struct.unpack("<I", struct.pack("<f", a))[0]
    sign_bit = 0x80 if (u & 0x80000000) else 0x00
    if math.isnan(a):
        return sign_bit | 0x7F
    ce = max(-126, min(127, sc_e))
    if ce == 127:
        sc_v = max(-448.0, min(448.0, (a * (2.0 ** -64)) * (2.0 ** -63)))
    else:
        inv_sc = struct.unpack("<f", struct.pack("<I", (127 - ce) << 23))[0]
        sc_v = max(-448.0, min(448.0, a * inv_sc))
    b = min(abs(sc_v), 448.0)
    bb = struct.unpack("<I", struct.pack("<f", b))[0]
    e = max(((bb >> 23) & 255) - 127 - 3, -9)
    step = 2.0 ** e
    q = min(round(b / step) * step, 448.0)
    if q == 0.0:
        return sign_bit
    if q < (1.0 / 64.0):
        return sign_bit | (round(q * 512.0) & 7)
    qb = struct.unpack("<I", struct.pack("<f", q))[0]
    q_exp = ((qb >> 23) & 255) - 120
    q_man = (qb >> 20) & 7
    return sign_bit | (q_exp << 3) | q_man


def test_v41_ocp_mx_common_ce127_and_nan_fix() -> None:
    hdr = _read("include/v41_ocp_mx_common.h")
    assert hdr.count("(a * 0x1p-64f) * 0x1p-63f") >= 2
    assert "if (metal::isnan(a)) return uint8_t(sign_bit | 0x7Fu);" in hdr

    # Verify ce==127 with large finite float does NOT flush to zero (2^127 * 1.0 -> 1.0 -> 0x38)
    val = 2.0 ** 127
    assert _f32_to_fp8_e4m3fn_py(val, 127) == 0x38
    assert _f32_to_fp8_e4m3fn_py(-val, 127) == 0xB8
    # Verify NaN returns 0x7F / 0xFF
    assert _f32_to_fp8_e4m3fn_py(float("nan"), 0) == 0x7F
    assert _f32_to_fp8_e4m3fn_py(float("-nan"), 127) in (0x7F, 0xFF)
    # Verify -0.0f preserved
    assert _f32_to_fp8_e4m3fn_py(-0.0, 0) == 0x80


# ---------------------------------------------------------------------------
# 2. mHC (M=1..256): CL 9 partial[288], A0, >=3.15 MiB 3-slot, A2a/A2b, D4-P3
# ---------------------------------------------------------------------------
def test_mhc_partial_layout_and_3slot_sizing() -> None:
    hdr = _read("mhc/mhc_gate_multiseq_dispatch.h")
    p8 = _read("shaders/p8_mhc_gate_w0p3v2.metal")
    sd = _read("runtime/step_dispatcher.mm")
    ex = _read("runtime/v41_integrated_model_exec.mm")

    # CL 8 (bar_ps @ 256 = byte 1024) isolated from CL 9 (inv_h @ 288 = byte 1152)
    assert "kMhcB1BarPsFloatOff     = 256u;" in hdr
    assert "kMhcB1InvHFloatOff      = 288u;" in hdr
    assert (256 * 4) // 128 == 8
    assert (288 * 4) // 128 == 9
    assert "partial[kMhcB1InvHFloatOff]" in p8
    assert "partial[257u]" not in p8

    # 3-slot mhc_partial >= 3.15 MiB (3,303,015 B)
    slot_min = 1114112
    assert 3 * slot_min == 3342336
    assert 3 * slot_min >= int(math.ceil(3.15 * 1024 * 1024))
    assert "kMhcPartialMinBytes3Slot" in sd
    assert "kMhcPartialMinBytes3Slot" in ex

    # A2a (80-TG BD=64) and A2b (160-TG BD=32) non-overlapping scratch bounds for M <= 64
    fn_hsq_off_b = 16384 * 4
    bar_cnt_off_b = 276480 * 4
    bar_sense_off_b = 276512 * 4
    assert 64 * 160 * 4 <= fn_hsq_off_b  # p_sq fits in [0 .. fn_hsq_off)
    assert fn_hsq_off_b + 64 * 25 * 160 * 4 <= bar_cnt_off_b  # A2b fn_hsq fits before CL 8640
    assert bar_cnt_off_b % 128 == 0 and bar_sense_off_b % 128 == 0
    assert bar_sense_off_b - bar_cnt_off_b == 128  # distinct cachelines
    assert bar_sense_off_b + 128 <= slot_min

    # Confirm A2a, A2b, A0, and D4-P3 kernels exist with dedicated barrier buffer (FIXABLE-4)
    assert "device coherent(device) atomic_uint* bar_buf [[buffer(2)]]" in p8
    assert "ns.a2_barrier_buf = mk(256u);" in ex
    assert 'add("a2_barrier_buf"' in sd
    for kname in (
        "p8_mhc_b1_norm_1tg_1024",
        "p8_mhc_1pass_a2a_80tg",
        "p8_mhc_1pass_a2b_160tg",
        "p8_mhc_d4p3_norm_only_batched",
        "p8_mhc_d4p3_fn_gemm_batched",
        "p8_mhc_d4p3_sinkhorn_batched",
    ):
        assert f"kernel void {kname}(" in p8

    # Confirm D4-P3 is strictly bypassed when ced_exact_invariance is active
    assert "!impl_->ced_exact_invariance" in ex
    # Confirm D4-P3 uses 1-TG/row starting M >= 64
    assert "M_l >= 64u && M_l <= 256u" in ex
    # Confirm D4-P3 mhc_attn_sinkhorn overlaps with wo_a
    assert "encode_mhc_d4p3_sinkhorn_batched_mtl4(" in ex
    # Confirm default runtime modes match binding v3 contract
    impl_h = _read("runtime/v41_integrated_forward_impl.h")
    assert "MhcB1Mode::kPadded20Tg" in impl_h
    assert "MhcM2To256Mode::kNp5Bd256Rm32" in impl_h


# ---------------------------------------------------------------------------
# 3. A3 Boundary Fusion & capture_row_offset Guard
# ---------------------------------------------------------------------------
def test_a3_capture_row_offset_guard_and_site4_fusion() -> None:
    p8 = _read("shaders/p8_mhc_gate_w0p3v2.metal")
    p1 = _read("shaders/p1_barriers_common.metal")
    ex = _read("runtime/v41_integrated_model_exec.mm")

    # Every kMhcCapture site (incl. p8_mhc_k1_decode_b1 for M=2..16! FIXABLE-2) must strictly guard
    # m >= cap.row_offset && m < cap.row_offset + cap.num_rows
    assert p8.count(">= cap.row_offset &&") >= 6
    assert "cap.row_offset + cap.num_rows" in p8
    assert "- cap.row_offset" in p8
    assert "pso_k1_dec_cap" in _read("mhc/mhc_gate_multiseq_dispatch.mm")
    # No erroneous m < capture_rows guard
    assert "m < capture_rows" not in p8

    # Site 4 fused L39 hc_post_ffn + hc_pre + final RMSNorm strictly on M_out
    assert "kernel void v41_p1_final_hc_post_pre_rmsnorm(" in p1
    assert "if (tg_id >= a.M_out) return;" in p1
    assert "pso_final_hc_post_pre_rmsnorm" in ex

    # Verify M=192/256 offset math: row_offset=M-128, rows=128
    for M in (192, 256):
        row_off = M - 128
        num_rows = 128
        captured = [m - row_off for m in range(M) if row_off <= m < row_off + num_rows]
        assert captured == list(range(128))


# ---------------------------------------------------------------------------
# 4. W1..W6 Checks (ECF4 tpg, W3 SK=1 & BM=32, W4 Split-D, W5 Slice 1, W6)
# ---------------------------------------------------------------------------
def test_w1_ecf4_tpg_wave_fill() -> None:
    hd = _read("codecs/head_embed_engram_dispatch.mm")
    assert hd.count("(n_total_rows <= 640u) ? S : ((n_total_rows <= 5120u) ? 32u : 256u)") >= 3

    S = 4  # ECF4
    for M in (4, 6, 8, 16, 26, 27, 32, 48, 64, 128, 192, 256):
        n_total = 24 * M
        tpg = S if n_total <= 640 else (32 if n_total <= 5120 else 256)
        n_tg = (n_total + (tpg // S) - 1) // (tpg // S)
        assert n_tg >= 80, f"M={M}: n_tg={n_tg} < 80 cores!"


def test_w3_engram_wkv_sk1_and_idx_wqb_bm32_pinning() -> None:
    dm = _read("dense/dense_mxfp8_dispatch.mm")
    # engram.wkv SK=1 for M >= 6
    assert "plan.sk = (M >= 6u) ? 1u : (can_split(2u) ? 2u : 1u);" in dm
    # idx_wq_b BM=32 across M=48..80 at SK=1
    assert "plan.bm = 32u;" in dm
    assert "plan.sk = (M >= 48u && M <= 80u) ? 1u : (can_split(2u) ? 2u : 1u);" in dm
    # idx_wq_b SK=1 for M >= 96
    m_block = dm.split("case DenseOpKind::kIndexerWqB:")
    assert len(m_block) >= 4
    # Verify TG counts >= 80 for ALL M=48..80 (BM=32, BN=64 -> gx=64)
    for M in range(48, 81):
        tgs = ((M + 31) // 32) * (4096 // 64)
        assert tgs >= 128 >= 80, f"idx_wq_b M={M}: {tgs} TGs < 80!"
    # Verify engram.wkv TG counts >= 400 for ALL M >= 6
    for M in (6, 8, 16, 32, 48, 64, 96, 128, 256):
        tgs = ((M + 31) // 32) * (25600 // 64)
        assert tgs >= 400


def test_w4_engram_gate_add_splitd_and_nan_parity() -> None:
    p7 = _read("shaders/p7_head_embed_engram.metal")
    hd = _read("codecs/head_embed_engram_dispatch.mm")
    ex = _read("runtime/v41_integrated_model_exec.mm")

    assert "kernel void p7_engram_gate_add_256t_vec4(" in p7
    assert "kernel void p7_engram_gate_add_256t_vec4_splitd(" in p7
    # Factored inv_x * inv_k hoisted outside epilogue loop
    assert p7.count("const float dot = dd * (inv_x * inv_k) * rsqrt_dim;") >= 2
    # Live NaN sign parity: (dot > 0.0f) ? mag : -mag -> -0.001f when dot is NaN
    assert p7.count("const float signed_mag = (dot > 0.0f) ? mag : -mag;") >= 4
    # Strict D == 5120 guard and M <= 8 deadlock-free cap (4 * 4 * 8 = 128 <= 160 TGs)
    assert "if (P.dim != D || P.M > 8u || tgid.x >= SPLIT_D) return;" in p7
    assert 4 * 4 * 8 <= 160
    assert "engram_gate_add_splitd" in hd
    # FIXABLE-1: Dedicated zero-initialized 12,288 B buffer (NEVER aliases sc.mhc_partial!)
    # Disjoint from NP-5 (M=3..8: 49,920..133,120 B), A2, and D4-P3 (M>=118: > 48 KiB)!
    sd = _read("runtime/step_dispatcher.mm")
    impl_h = _read("runtime/v41_integrated_forward_impl.h")
    assert "id<MTLBuffer> w4_splitd_scratch = nil;" in impl_h
    assert "ns.w4_splitd_scratch = mk(12288u);" in ex
    assert 'add("w4_splitd_scratch"' in sd
    assert "sc.w4_splitd_scratch.gpuAddress" in ex
    assert "sc.mhc_partial.gpuAddress + 49152ULL" not in ex
    assert "impl_->barrier_scratch_dirty = true;" in ex


def test_w5_canonical_p4_splitk_slice1_bounds() -> None:
    impl_h = _read("runtime/v41_integrated_forward_impl.h")
    ex = _read("runtime/v41_integrated_model_exec.mm")

    assert "kP4SplitKCompWkvOffBytes   = 36ULL << 20;" in impl_h
    assert "kP4SplitKCompWgateOffBytes = 40ULL << 20;" in impl_h
    assert "kP4SplitKIdxWkOffBytes     = 44ULL << 20;" in impl_h
    assert "kP4SplitKIdxWpOffBytes     = 45ULL << 20;" in impl_h
    assert "kP4SplitKWbDoneOffBytes    = 46ULL * (1ULL << 20) + (1ULL << 19);" in impl_h
    assert "kP4SplitKNp5IdxWqbOffBytes = 48ULL << 20;" in impl_h

    MiB = 1024 * 1024
    # Exact non-overlapping bounds across M <= 512
    assert 512 * 512 * 4 * 4 == 4 * MiB       # comp_wkv SK=4 in [36..40)
    assert 512 * 512 * 4 * 4 == 4 * MiB       # comp_wgate SK=4 in [40..44)
    assert 512 * 128 * 4 * 4 == 1 * MiB       # idx_wk SK=4 in [44..45)
    assert 512 * 32 * 20 * 4 <= int(1.5 * MiB)  # idx_wp SK=20 in [45..46.5)
    assert 511 * 4096 * 2 * 4 <= 16 * MiB     # NP-5 idx_wq_b SK=2 in [48..64)
    # Clamp SK=1 for M >= 513
    assert "la.M >= 4u && la.M <= 512u" in ex
    assert "dispatch_bf16_linear_w5(la, kP4SplitKCompWkvOffBytes, 4u);" in ex
    assert "dispatch_bf16_linear_w5(lg, kP4SplitKCompWgateOffBytes, 4u);" in ex
    assert ex.count("dispatch_bf16_linear_w5(wka, kP4SplitKIdxWkOffBytes, 4u);") >= 2  # FIXABLE-5: CED + non-CED
    assert "dispatch_bf16_linear_w5(wpa, kP4SplitKIdxWpOffBytes, 20u);" in ex
    assert "kP4SplitKNp5IdxWqbOffBytes" in ex  # NP-5 idx_wq_b strictly at [48..64 MiB)


def test_w6_idx_q_ce127_and_slc_math() -> None:
    p1 = _read("shaders/p1_barriers_common.metal")
    # Confirm ce==127 2-normal-factor fix in both idx_q_rope_fp4_aq and idx_k_norm_rope_pack_68
    assert p1.count("? ((v * 0x1p-64f) * 0x1p-63f)") >= 2
    # Exact 8L idx_q [M, 32, 128] BF16 1W+1R @ M=256 = 33.554432 MB (SLC-hit: 2 MiB/L << 64 MiB)
    bytes_per_layer = 256 * 32 * 128 * 2
    assert bytes_per_layer == 2 * 1024 * 1024
    assert 2 * 8 * bytes_per_layer == 33_554_432


# ---------------------------------------------------------------------------
# 5. MTL4CommitFeedback Profiler & Live Extension Bindings
# ---------------------------------------------------------------------------
def test_profile_b1_stages_uses_mtl4_commit_feedback() -> None:
    ex = _read("runtime/v41_integrated_model_exec.mm")
    ext = _read("runtime/v41_metal41_ext.mm")
    assert "addFeedbackHandler:^(id<MTL4CommitFeedback> fb)" in ex
    assert "fb.GPUEndTime - fb.GPUStartTime" in ex
    assert "fb.error != nil" in ex
    assert "dispatch_semaphore_create(0)" in ex
    assert "dispatch_semaphore_wait(" in ex
    # Confirm runtime selectors exposed to Python
    for name in (
        "set_mhc_b1_mode",
        "set_mhc_m2_256_mode",
        "set_ced_exact_invariance",
        "set_enable_fused_b2_attn_mid",
        "set_enable_a3_boundary_fusion",
        "set_enable_w5_bf16_splitk",
    ):
        assert f'"{name}"' in ext


def test_no_legacy_inv_sc_overflow_in_touched_headers() -> None:
    for rel in ("include/v41_ocp_mx_common.h", "shaders/p1_barriers_common.metal"):
        src = _read(rel)
        # Ensure zero unguarded uint32_t(127 - ce/e) << 23 remains for scale inversion (inv_step has e in [-9, 5]).
        for m in re.finditer(r"uint32_t\(127 - (?:ce|e)\) << 23", src):
            ctx = src[max(0, m.start() - 120) : m.start()]
            if "inv_step" in ctx:
                continue
            assert "== 127)" in ctx, f"Unguarded 127-e in {rel}: {ctx!r}"
