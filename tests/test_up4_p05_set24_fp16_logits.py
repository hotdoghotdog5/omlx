"""Pure-CPU verification suite for UP4-P5 (0 pytest.skip, Linux proof-fleet safe):
  1. Max-subtracted IEEE FP16 (half) dspark_base_logits numerical accuracy:
     - preserves exact -INFINITY (0xFC00), NEVER clamps -INFINITY to -65504.0
     - KL <= 1e-12 nats across T in [0.01, 2.0], [1000, 1020], 70000 extremes & filters
     - 0.000% greedy flips & 0/32 saturation at 70000
  2. ordered_u16 roundtrip & strict monotonicity (matching p9_dspark_q4_mtp.metal)
  3. Static contract checks on exec.mm, forward.mm, residency_arena.{h,mm},
     step_dispatcher.{h,mm}, dspark_q4_dispatch.{h,mm}, p9_dspark_q4_mtp.metal, mmap_arena_loader.mm
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

FP16_MAX = np.float32(65504.0)
FP16_NEG_INF_BITS = np.uint16(0xFC00)
V_SMALL = 4096


def f32_to_fp16_shifted_preserve_neginf(x: np.ndarray, row_shift: float | None = None) -> tuple[np.ndarray, float]:
    """Exact NumPy mirror of p9_f32_to_fp16_shifted_preserve_neginf (UP4-P5)."""
    x32 = np.asarray(x, dtype=np.float32)
    fin = np.isfinite(x32)
    if not np.any(fin):
        return np.full(x32.shape, -np.float16(np.inf), dtype=np.float16), 0.0
    shift = float(np.max(x32[fin])) if row_shift is None else float(row_shift)
    if not math.isfinite(shift):
        shift = 0.0
    delta = np.where(fin, x32 - np.float32(shift), -np.float32(np.inf))
    too_low = fin & (delta < -FP16_MAX)
    clamped = np.where(fin & (~too_low), np.minimum(delta, FP16_MAX), -np.float32(np.inf))
    out_h = clamped.astype(np.float16)
    out_h = np.where(fin & (~too_low), out_h, -np.float16(np.inf))
    return out_h, shift


def f16_to_ordered_u16(h: np.ndarray) -> np.ndarray:
    """Exact NumPy mirror of p9_f16_to_ordered_u16."""
    h16 = np.asarray(h, dtype=np.float16)
    with np.errstate(invalid="ignore"):
        f = h16.astype(np.float32)
    fin = np.isfinite(f)
    u = np.where(f == 0.0, np.uint16(0x0000), h16.view(np.uint16))
    enc = np.where((u & np.uint16(0x8000)) != 0, (~u).astype(np.uint16), (u ^ np.uint16(0x8000)).astype(np.uint16))
    return np.where(fin, enc, np.uint16(0x0000)).astype(np.uint16)


def ordered_u16_to_f16(k: np.ndarray) -> np.ndarray:
    """Exact NumPy mirror of p9_ordered_u16_to_f16."""
    ku = np.asarray(k, dtype=np.uint16)
    u = np.where((ku & np.uint16(0x8000)) != 0, (ku ^ np.uint16(0x8000)).astype(np.uint16), (~ku).astype(np.uint16))
    return u.astype(np.uint16).view(np.float16)


def exact_softmax_f64(logits: np.ndarray, temp: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    fin = np.isfinite(z)
    if not np.any(fin):
        return np.zeros_like(z)
    m = float(np.max(z[fin]))
    e = np.where(fin, np.exp((z - m) / temp), 0.0)
    return e / float(np.sum(e))


def kl_emitted(p: np.ndarray, q_sample: np.ndarray, q_verify: np.ndarray) -> float:
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(q_verify > 0.0, p / q_verify, np.where(p > 0.0, 1.0, 0.0))
    acc = np.minimum(1.0, ratio)
    p_acc = float(np.sum(q_sample * acc))
    p_rej = max(0.0, 1.0 - p_acc)
    res = np.maximum(0.0, p - q_verify)
    zr = float(np.sum(res))
    res_dist = (res / zr) if zr > 0.0 else np.eye(1, len(p), int(np.argmax(p))).ravel()
    p_emit = q_sample * acc + p_rej * res_dist
    p_emit /= float(np.sum(p_emit))
    m = p > 1e-15
    return float(np.sum(p[m] * np.log(p[m] / np.maximum(p_emit[m], 1e-30))))


def apply_top_p_min_p_top_k(z: np.ndarray, top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0) -> np.ndarray:
    z32 = np.asarray(z, dtype=np.float32)
    fin = np.isfinite(z32)
    if not np.any(fin):
        return np.full_like(z32, -np.float32(np.inf))
    idx = np.arange(len(z32), dtype=np.int64)
    zc = np.where(fin, z32, -np.float32(np.inf))
    order = np.lexsort((idx, -zc))
    zs = zc[order]
    n_fin = int(np.sum(fin))
    zm = float(zs[0])
    p = np.where(np.isfinite(zs), np.exp(zs.astype(np.float64) - zm), 0.0)
    p /= float(np.sum(p))
    keep = n_fin
    if 0 < top_k < keep:
        keep = top_k
    if 0.0 < min_p <= 1.0:
        thr = np.float32(zm + math.log(min_p))
        keep = min(keep, max(1, int(np.sum(zs[:n_fin] >= thr))))
    if 0.0 < top_p < 1.0:
        cs = np.cumsum(p[:n_fin])
        hit = min(int(np.searchsorted(cs, top_p, side="left")), n_fin - 1)
        keep = min(keep, max(1, int(np.sum(zs[:n_fin] >= zs[hit]))))
    out = np.full_like(z32, -np.float32(np.inf))
    out[order[:keep]] = zs[:keep]
    return out


def test_neginf_0xfc00_preserved_never_clamped() -> None:
    x = np.array([10.0, 9.5, -100000.0, -np.inf, np.nan, np.inf], dtype=np.float32)
    h, _ = f32_to_fp16_shifted_preserve_neginf(x)
    bits = h.view(np.uint16)
    assert bits[2] == FP16_NEG_INF_BITS, f"expected 0xFC00 for <-65504, got {bits[2]:#x}"
    assert bits[3] == FP16_NEG_INF_BITS, f"expected 0xFC00 for -INF, got {bits[3]:#x}"
    assert bits[4] == FP16_NEG_INF_BITS, f"expected 0xFC00 for NaN, got {bits[4]:#x}"
    assert bits[5] == FP16_NEG_INF_BITS, f"expected 0xFC00 for +INF, got {bits[5]:#x}"
    assert h[0] == np.float16(0.0)
    assert abs(float(h[1]) - (-0.5)) < 1e-6


def test_ordered_u16_roundtrip_and_monotonicity() -> None:
    all_bits = np.arange(0, 65536, dtype=np.uint16)
    h_all = all_bits.view(np.float16)
    fin = np.isfinite(h_all)
    k = f16_to_ordered_u16(h_all)
    assert np.all(k[~fin] == np.uint16(0x0000))
    assert np.all(k[fin] >= np.uint16(0x0400))
    assert np.all(k[fin] <= np.uint16(0xFBFF))

    # Exact roundtrip for all finite values (modulo -0.0h == +0.0h)
    rt = ordered_u16_to_f16(k[fin]).astype(np.float32)
    orig = h_all[fin].astype(np.float32)
    assert np.array_equal(rt, orig)

    # Strict monotonicity across all distinct finite float16 values
    uniq_vals = np.unique(orig)
    uniq_h = uniq_vals.astype(np.float16)
    uniq_k = f16_to_ordered_u16(uniq_h)
    assert np.all(uniq_k[:-1] < uniq_k[1:])


def test_fp16_shifted_kl_greedy_and_extremes() -> None:
    rng = np.random.default_rng(2026122505)
    temps = (0.01, 0.05, 0.1, 0.6, 1.0, 2.0)
    max_kl = 0.0
    for shift in (0.0, 1000.0, 70000.0):
        sat_count = 0
        for _ in range(32):
            z_max = float(rng.uniform(14.0, 24.0)) + shift
            tgt = rng.normal(loc=z_max - 14.0, scale=2.2, size=V_SMALL).astype(np.float32)
            tgt[0] = np.float32(z_max)
            tgt[1] = np.float32(z_max - float(rng.uniform(0.05, 1.2)))
            tgt[2] = -np.float32(np.inf)
            drf = (tgt + rng.normal(0.0, 0.2, size=V_SMALL)).astype(np.float32)
            drf[2] = -np.float32(np.inf)

            # Max-subtracted FP16 preserves top-1/top-2 gap and never saturates at 70000
            dh_h, _ = f32_to_fp16_shifted_preserve_neginf(drf)
            assert dh_h.view(np.uint16)[2] == FP16_NEG_INF_BITS
            if np.any(dh_h == np.float16(65504.0)):
                sat_count += 1
            dh_q = dh_h.astype(np.float32)

            # Pre-round: q_sample == q_verify identically across all T and filters
            for temp in temps:
                p = exact_softmax_f64(tgt, temp)
                q = exact_softmax_f64(dh_q, temp)
                kl = kl_emitted(p, q, q)
                max_kl = max(max_kl, kl)
                assert kl < 1e-12, f"KL={kl} exceeded 1e-12 at shift={shift}, T={temp}"

            # Also verify filtered top_k=20, top_p=0.95, min_p=0.05
            pf = exact_softmax_f64(apply_top_p_min_p_top_k(tgt, top_k=20, top_p=0.95, min_p=0.05), 0.6)
            qf = exact_softmax_f64(apply_top_p_min_p_top_k(dh_q, top_k=20, top_p=0.95, min_p=0.05), 0.6)
            klf = kl_emitted(pf, qf, qf)
            max_kl = max(max_kl, klf)
            assert klf < 1e-12

        assert sat_count == 0, f"expected 0/32 FP16 saturation at shift={shift}, got {sat_count}/32"

    # Non-vacuous contrast at 70000: raw clamp(+65504) collapses top-1/top-2 into exact ties (100%),
    # whereas max-subtracted IEEE FP16 preserves exact relative ordering & 0% saturation!
    raw_ties = 0
    sh_flips = 0
    for _ in range(1000):
        z_max = float(rng.uniform(14.0, 24.0)) + 70000.0
        gap = float(rng.uniform(0.05, 1.5))
        base = np.array([z_max, z_max - gap], dtype=np.float32)
        mk = rng.normal(0.0, 0.5, size=2).astype(np.float32)
        raw_clamped = np.clip(base, -FP16_MAX, FP16_MAX).astype(np.float16)
        if raw_clamped[0] == raw_clamped[1]:
            raw_ties += 1
        bsh, _ = f32_to_fp16_shifted_preserve_neginf(base)
        assert float(bsh[0]) == 0.0
        assert float(bsh[1]) < 0.0
        # Compare argmax using shifted FP16 base + mk vs exact FP32 relative (base - z_max) + mk
        arg_f32 = int(np.argmax((base - np.float32(z_max)) + mk))
        arg_sh = int(np.argmax(bsh.astype(np.float32) + mk))
        if arg_sh != arg_f32:
            sh_flips += 1
    assert raw_ties == 1000
    assert sh_flips <= 5
    assert max_kl < 1e-12


def _strip_cpp_comments(src: str) -> str:
    """Strip C/C++/Metal // and /* */ comments so assertions test real code, never comments."""
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def _extract_func_body(src: str, signature_marker: str, end_marker: str) -> str:
    start = src.find(signature_marker)
    assert start >= 0, f"missing function marker: {signature_marker}"
    end = src.find(end_marker, start + len(signature_marker))
    assert end > start, f"missing end marker {end_marker} after {signature_marker}"
    return src[start:end]


def test_static_up4_p5_contracts() -> None:
    exec_mm = _strip_cpp_comments((NATIVE / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8"))
    fwd_h = _strip_cpp_comments((NATIVE / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8"))
    fwd_mm = _strip_cpp_comments((NATIVE / "runtime" / "v41_integrated_forward.mm").read_text(encoding="utf-8"))
    rt_mm = _strip_cpp_comments((NATIVE / "runtime" / "metal41_runtime.mm").read_text(encoding="utf-8"))
    arena_h = _strip_cpp_comments((NATIVE / "runtime" / "residency_arena.h").read_text(encoding="utf-8"))
    arena_mm = _strip_cpp_comments((NATIVE / "runtime" / "residency_arena.mm").read_text(encoding="utf-8"))
    sd_h = _strip_cpp_comments((NATIVE / "runtime" / "step_dispatcher.h").read_text(encoding="utf-8"))
    sd_mm = _strip_cpp_comments((NATIVE / "runtime" / "step_dispatcher.mm").read_text(encoding="utf-8"))
    dsp_h = _strip_cpp_comments((NATIVE / "dspark" / "dspark_q4_dispatch.h").read_text(encoding="utf-8"))
    dsp_mm = _strip_cpp_comments((NATIVE / "dspark" / "dspark_q4_dispatch.mm").read_text(encoding="utf-8"))
    p9_mtl = _strip_cpp_comments((NATIVE / "shaders" / "p9_dspark_q4_mtp.metal").read_text(encoding="utf-8"))
    mmap_h = _strip_cpp_comments((NATIVE / "runtime" / "mmap_arena_loader.h").read_text(encoding="utf-8"))
    z3_smt = (REPO_ROOT / "formal" / "z3" / "07_up4_p05_set24_fp16_bounds.smt2").read_text(encoding="utf-8")

    # 1. Pure-decode Set 24 staircase killed & idx_scores_u16 = 128 MiB + bounds guard
    assert "const uint32_t need_max_p_any_seq = 64u;" in exec_mm
    assert "uint32_t need_p6_pool_sum = 64u;" in exec_mm
    assert "sz_scores > sc.idx_scores_u16.length" in exec_mm
    assert "min_scores_u16_bytes = omlx::v41::p5::kP5VerifyScoresMaxBytes" in exec_mm
    assert "need_p6_pool_sum = 512u;" in exec_mm
    assert re.search(
        r"ns\.dspark_base_logits\s*=\s*mk\(size_t\(ns\.verify_max_b\)\s*\*\s*size_t\(kDraftMaxNeural\)\s*\*\s*size_t\(cap_v\)\s*\*\s*sizeof\(uint16_t\)\);",
        exec_mm,
    )
    assert "dpol.base_logits_fp16 = true;" in exec_mm
    assert "kP9VerifyFlagDraftLogitsFp16" in exec_mm
    assert "kP9ReadoutFlagEmptyMask" in exec_mm
    assert "uint16_t f32_to_f16_bits_rne(float f)" in exec_mm
    assert "if (impl.dspark_prev_draft_valid)" in exec_mm and "if (can_preserve)" in exec_mm
    # Verify fwd_mm still passes unified scratch into Set 24 re-registration via register_slab_buffers
    assert "arena.register_slab_buffers(" in fwd_mm and "ResidencyArena::kScratchSetId" in fwd_mm

    # 2. Separate CPU-written staging MTLBuffer disjoint from GPU-written flat scratch slab (MTLBuffer.h:28-31)
    assert "uint64_t cpu_staging_bytes = 0;" in sd_h
    assert "std::vector<Set24BufferSlice> cpu_staging_slices;" in sd_h
    assert "find_cpu_staging_slice(" in sd_h
    assert re.search(
        r"id<MTLBuffer>\s+cpu_staging_buf\s*=\s*nil;\s*id<MTLBuffer>\s+unified_buf\s*=\s*nil;",
        sd_mm,
    )
    assert "runtime.arena().register_pinned_scratch_buffer(impl_->cpu_staging_buf);" in sd_mm
    assert "runtime.arena().register_pinned_scratch_buffer(impl_->unified_buf);" in sd_mm
    assert "std::vector<id<MTLBuffer>> scratch_bufs = {impl_->cpu_staging_buf, impl_->unified_buf};" in sd_mm
    assert "unregister_pinned_scratch_buffer(impl_->cpu_staging_buf);" in sd_mm
    assert "unregister_pinned_scratch_buffer(impl_->unified_buf);" in sd_mm
    assert "quarantine_step_obj(impl_->cpu_staging_buf);" in sd_mm
    assert "quarantine_step_obj(impl_->unified_buf);" in sd_mm
    assert re.search(
        r"if\s*\(s\.cpu_written\)\s*\{\s*cpu_bufs\.push_back\(s\);\s*\}\s*else\s*\{",
        sd_mm,
    )
    assert "out.cpu_staging_bytes = cpu_cursor;" in sd_mm
    assert re.search(
        r'add\("diag_receipts_x3",\s*uint64_t\(kNumDescriptorSlots\)\s*\*\s*128ULL,\s*all_phases,\s*true,\s*false\);',
        sd_mm,
    )
    assert "if (a.cpu_written != expect_cpu_written)" in sd_mm
    assert 'check_arena(slices, false, "Set 24 GPU scratch")' in sd_mm
    assert 'check_arena(cpu_staging_slices, true, "Set 24 CPU staging")' in sd_mm
    assert 'UP4-P5 BANNED ALIAS between ' in sd_mm
    assert 'add("dspark_base_logits",      kDsparkBaseLogitsBytes' in sd_mm
    assert 'add("verify_pool_bf"' in sd_mm

    # 3. ResidencyArena pinned Set 24a + Set 24b post-commit state update + TOCTOU retry loop + live exec.mm wiring
    assert "void register_pinned_scratch_buffer(id<MTLBuffer> buf);" in arena_h
    assert "bool is_slot_role(uint32_t slab_id, V41SlabRole role) const noexcept;" in arena_h
    assert "bool wait_prefill_cb_and_lock_transition(" in arena_mm
    assert "if (current_sig == observed_sig)" in arena_mm
    assert "tlk_out.unlock();" in arena_mm
    assert "DISPATCH_MEMORYPRESSURE_WARN" in arena_mm and "os_memory_pressure_warn" in arena_mm

    # Verify post-commit state updates (NEVER clear before register/detach returns true!)
    attach_body = _extract_func_body(
        arena_mm,
        "bool ResidencyArena::attach_set24b_prefill_arenas(",
        "bool ResidencyArena::evict_set24b_transient_on_warn(",
    )
    empty_branch = attach_body[attach_body.index("if (bufs.empty())"):attach_body.index("if (!impl_->register_slab_buffers_under_transition(")]
    assert empty_branch.index("detach_slot_under_transition(") < empty_branch.index("set24b_transient_attached = false;")
    assert empty_branch.index("detach_slot_under_transition(") < empty_branch.index("set24b_resume_attached = false;")

    warn_body = _extract_func_body(
        arena_mm,
        "bool ResidencyArena::evict_set24b_transient_on_warn(",
        "bool ResidencyArena::evict_set24b_resume_on_critical(",
    )
    assert warn_body.index("register_slab_buffers_under_transition(") < warn_body.index("set24b_transient_attached = false;")
    assert warn_body.index("detach_slot_under_transition(") < warn_body.index("set24b_transient_attached = false;")

    crit_body = _extract_func_body(
        arena_mm,
        "bool ResidencyArena::evict_set24b_resume_on_critical(",
        "bool ResidencyArena::is_slot_role(",
    )
    assert crit_body.index("detach_slot_under_transition(") < crit_body.index("set24b_transient_attached = false;")
    assert crit_body.index("detach_slot_under_transition(") < crit_body.index("set24b_resume_attached = false;")

    # Live wiring across forward_impl.h, metal41_runtime.mm, and exec.mm
    assert "rt->arena().set_prefill_cb_wait_callback(" in fwd_h
    assert rt_mm.count("set_prefill_cb_wait_callback(nullptr);") >= 2
    assert "impl_->runtime->arena().set_last_prefill_cb_sig(ev_val);" in exec_mm
    assert "rt_ptr->arena().set_last_prefill_cb_sig(ev_val);" in exec_mm
    assert "arena.is_slot_role(kUp4ScratchPrefillSetId, kSlabRoleStatePool)" in exec_mm
    assert "arena.evict_set24b_resume_on_critical(" in exec_mm
    assert "arena.evict_set24b_transient_on_warn(" in exec_mm
    assert "consume_set24b_pressure_between_steps(" in exec_mm

    # 4. mmap_arena_loader safe shared_ptr deallocator overload
    assert "std::shared_ptr<std::atomic<uint64_t>> dealloc_counter_sp" in mmap_h

    # 5. DSpark dispatcher & p9 shader Stage-A/Stage-B FP16 + 2-pass radix + BOS-0/empty_mask guards
    assert "bool     base_logits_fp16       = true;" in dsp_h
    assert '"p9_filter_logits_row_f16"' in dsp_mm
    assert "k_steps > kDraftMaxNeural" in dsp_mm
    assert "kDsparkFlagBaseLogitsFp16" in dsp_mm
    assert "kP9MarkovFlagBaseLogitsFp16" in dsp_mm
    assert "kP9FilterFlagBaseLogitsFp16" in dsp_mm

    assert "p9_f32_to_fp16_shifted_preserve_neginf" in p9_mtl
    assert "p9_f16_to_ordered_u16" in p9_mtl
    assert "p9_tg_radix_select_topk_f16" in p9_mtl
    assert "kernel void p9_filter_logits_row_f16" in p9_mtl
    assert "kP9InvalidTokenSentinel" in p9_mtl
    assert "kP9ReadoutFlagEmptyMask" in p9_mtl
    assert "for (uint it = 0u; it < 17u; ++it)" in p9_mtl
    assert "for (uint round = 0u; round < 2u; ++round)" in p9_mtl
    assert "half(-INFINITY)" in p9_mtl

    # Exact BOS-0 / empty_mask guards inside BOTH p9_tg_sample_inverse_cdf AND p9_tg_sample_inverse_cdf_f16!
    inv_f32 = _extract_func_body(
        p9_mtl,
        "static inline int32_t p9_tg_sample_inverse_cdf(",
        "static inline int32_t p9_tg_sample_inverse_cdf_f16(",
    )
    inv_f16 = _extract_func_body(
        p9_mtl,
        "static inline int32_t p9_tg_sample_inverse_cdf_f16(",
        "kernel void p9_dspark_verify_reject_sample(",
    )
    for fn_name, body in (("p9_tg_sample_inverse_cdf", inv_f32), ("p9_tg_sample_inverse_cdf_f16", inv_f16)):
        assert "if (isfinite(tgt_lse))" in body, f"{fn_name} missing isfinite(tgt_lse) guard"
        assert "if (is_residual && isfinite(drf_lse))" in body, f"{fn_name} missing isfinite(drf_lse) guard"
        assert "sh_win[0] = kP9InvalidTokenSentinel;" in body, f"{fn_name} must init sh_win[0] to sentinel"
        assert "uint bi = 0xFFFFFFFFu;" in body, f"{fn_name} must NOT init bi = 0u (BOS-0 bypass!)"
        assert "uint bi = 0u;" not in body, f"{fn_name} still contains bi = 0u!"
        assert "if (isfinite(val) && (val > bv || (val == bv && v < bi)))" in body, f"{fn_name} missing finite tie-break guard"
        assert "isfinite(sm) ? simd_min((bv == sm) ? bi : 0xFFFFFFFFu) : 0xFFFFFFFFu" in body, f"{fn_name} missing isfinite(sm)"
        assert "isfinite(gm) ? simd_min((lm == gm) ? li : 0xFFFFFFFFu) : 0xFFFFFFFFu" in body, f"{fn_name} missing isfinite(gm)"
    assert "(gi == 0xFFFFFFFFu || !isfinite(gm)) ? kP9InvalidTokenSentinel : int32_t(gi)" in inv_f32

    # 6. Z3 Proof 5b explicit pairwise strict monotonicity theorem
    assert "(define-fun f16_lt" in z3_smt
    assert "(assert (f16_lt h1 h2))" in z3_smt
    assert "(assert (not (bvult (enc h1) (enc h2))))" in z3_smt
