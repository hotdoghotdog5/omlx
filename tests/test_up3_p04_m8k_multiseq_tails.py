# SPDX-License-Identifier: MIT
"""Pure-Python CPU unit & contract tests for Campaign UP-3 Pillar UP3-P04:
  - M=8,192 + dynamic compute_m_max (S13=192, S3=248, S8=288, dec_base=0.6515,
    hard_floor=14.50, immediate defensive step-down, 0.50 GiB + 2-chunk up-hysteresis)
  - Hard MODE1 gate (NO G=4 <= 640 MiB escape hatch!) & always-on 64K+ suffixes
  - B17 sp->max_batch propagation across state_pool.{h,mm}, p1, p2, runtime dispatchers
    + max_slots >= 48/64 safety
  - B1..B23 scheduler & engine invariants (static source contract + pure-Python logic)
  - B8 DSpark Option D+C (0.00 MiB extra Set 24, verify_pool_bf alias <= 64 seqs,
    Option C tail-only filter, in-CB 8-pass tiled drain via 15 MiB dspark_main_in)
  - Strict zero-wait idle policy (t_wait == 0.0, NEVER hold-at-L30):
    q==1 -> S0, 2<=q<16 -> S1 (0 B ckpt), q>=16/offline -> S3-EXT, emergency 4K -> S2fix
  - Zero edits to dspark/ ("p9" excluded from UP_CAMPAIGN_ALLOWED_SUBSYSTEMS["up3"])
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_SCHED_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "spec_scheduler.py"


def _load_spec_scheduler():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    spec = importlib.util.spec_from_file_location("up3_p04_spec_scheduler", SPEC_SCHED_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def test_compute_m_max_profiles_and_hysteresis() -> None:
    ss = _load_spec_scheduler()
    p13 = ss.make_m_max_params("S13")
    p3 = ss.make_m_max_params("S3")
    p8 = ss.make_m_max_params("S8")

    assert (p13.dec_base_set24_gib, p13.slope_kib_per_tok) == (0.6515, 192.0)
    assert (p3.dec_base_set24_gib, p3.slope_kib_per_tok) == (0.6798, 248.0)
    assert (p8.dec_base_set24_gib, p8.slope_kib_per_tok) == (0.9400, 288.0)
    assert p13.hard_floor_gib == 14.50
    assert p13.up_hysteresis_gib == 0.50
    assert p13.min_up_stable == 2

    # Knife-edge sawtooth stress test matching RT2-D5-w03 §4.3 (0 oscillations!)
    st = ss.MMaxState()
    noise = [1.4, 1.6, 1.4, 1.6, 1.4, 1.6]
    # 32 active, 5 slabs, SAM=2.0 GiB: S3 avail_clean ~ 17.81 - noise
    outs = [ss.compute_m_max(17.81 - n, 0.6798, p3, st) for n in noise]
    # Must step down immediately on spike, and NEVER flip back up on sawtooth noise!
    assert outs[0] >= outs[1]
    for i in range(1, len(outs)):
        assert outs[i] <= outs[i - 1], f"sawtooth oscillation detected: {outs}"

    # Recovery requires >= 0.50 GiB deadband AND 2 consecutive stable chunks
    st2 = ss.MMaxState(prev_m_max=6144, up_stable_chunks=0)
    m1 = ss.compute_m_max(18.00, 0.6515, p13, st2)
    assert m1 == 6144 and st2.up_stable_chunks == 1
    m2 = ss.compute_m_max(18.00, 0.6515, p13, st2)
    assert m2 > 6144 and st2.up_stable_chunks == 0

    # Immediate defensive step-down under sudden pressure spike
    st3 = ss.MMaxState(prev_m_max=8192, up_stable_chunks=1)
    dropped = ss.compute_m_max(15.20, 0.6515, p13, st3)
    assert dropped < 8192
    assert st3.up_stable_chunks == 0


def test_zero_wait_tail_batch_policy_and_hard_mode1_gate() -> None:
    ss = _load_spec_scheduler()

    # q==1 -> S0, t_wait == 0.0, hold_at_l30 == False
    d0 = ss.select_zero_wait_tail_batch_policy(1, m_max=8192, max_prompt_len=4096)
    assert d0.policy == "S0"
    assert d0.t_wait_ms == 0.0
    assert d0.hold_at_l30 is False
    assert d0.batch_size == 1
    assert d0.ckpt_mib == 0.0

    # 2 <= q < 16 -> S1 (B=2 x 4K = 8,192, 0 B ckpt, zero-copy drop-127, Option D)
    for q in (2, 4, 8, 15):
        d1 = ss.select_zero_wait_tail_batch_policy(q, m_max=8192, max_prompt_len=4096)
        assert d1.policy == "S1"
        assert d1.t_wait_ms == 0.0
        assert d1.hold_at_l30 is False
        assert d1.batch_size == 2
        assert d1.m_cap == 8192
        assert d1.ckpt_mib == 0.0
        assert d1.zero_copy_drop127 is True
        assert d1.skip_idx_blocks is True
        assert d1.dspark_option_d is True

    # q >= 16 or offline -> S3-EXT (skip idx_blocks iff max_prompt_len <= 16,384)
    d3_short = ss.select_zero_wait_tail_batch_policy(16, m_max=8192, max_prompt_len=16384)
    assert d3_short.policy == "S3-EXT"
    assert d3_short.t_wait_ms == 0.0
    assert d3_short.batch_size == 4
    assert d3_short.skip_idx_blocks is True
    assert d3_short.ckpt_mib == ss.UP3_S3_EXT_CKPT_MIB_NO_IDX

    d3_long = ss.select_zero_wait_tail_batch_policy(4, m_max=8192, max_prompt_len=32768, offline_batch=True)
    assert d3_long.policy == "S3-EXT"
    assert d3_long.skip_idx_blocks is False
    assert d3_long.ckpt_mib == ss.UP3_S3_EXT_CKPT_MIB_WITH_IDX

    # Emergency 4K cap -> S2fix
    d2f = ss.select_zero_wait_tail_batch_policy(4, m_max=4096, max_prompt_len=4096)
    assert d2f.policy == "S2fix"
    assert d2f.m_cap == 4096
    assert d2f.ckpt_mib == ss.UP3_S2FIX_CKPT_MIB_NO_IDX
    assert d2f.t_wait_ms == 0.0
    assert d2f.hold_at_l30 is False

    # Always-on 64K+ suffixes post-MODE1 (up to K_pack=32 bounded by max_slots - active - 2)
    ds = ss.select_zero_wait_tail_batch_policy(
        32, m_max=8192, max_prompt_len=65536, suffix_64k_plus=True, mode1_ready=True, max_slots=64
    )
    assert ds.policy == "SUFFIX_PACK"
    assert ds.batch_size == 32
    assert ds.t_wait_ms == 0.0

    # Hard MODE1 gate: pre-MODE1 ctx >= 64K strictly <= 4 (NO G=4 escape hatch!)
    assert ss.compute_v41_k_pack_cap(max_slots=64, active_decodes=0, mode1_ready=False, max_ctx_tokens=65536) == 4
    assert ss.compute_v41_k_pack_cap(max_slots=64, active_decodes=0, mode1_ready=True, max_ctx_tokens=65536) == 32
    # B17 slot safety: max_slots=32 + 1 active decode leaves only 29 slots (never overflows!)
    assert ss.compute_v41_k_pack_cap(max_slots=32, active_decodes=1, mode1_ready=True, max_ctx_tokens=4096) == 29
    assert ss.compute_v41_k_pack_cap(max_slots=48, active_decodes=1, mode1_ready=True, max_ctx_tokens=4096) == 32


def test_homogeneous_bucket_classification() -> None:
    ss = _load_spec_scheduler()
    assert ss.classify_v41_homogeneous_bucket(is_vlm=True, has_cache=False) == "3:vlm"
    assert ss.classify_v41_homogeneous_bucket(is_vlm=True, has_cache=True) == "3:vlm"
    assert ss.classify_v41_homogeneous_bucket(is_vlm=False, has_cache=False, ced_20l=True) == "1:ced_20l"
    assert ss.classify_v41_homogeneous_bucket(is_vlm=False, has_cache=True, is_wedge=True) == "2c:wedge"
    assert ss.classify_v41_homogeneous_bucket(is_vlm=False, has_cache=True) == "2b:suffix_40l"
    assert ss.classify_v41_homogeneous_bucket(is_vlm=False, has_cache=False) == "2a:cold_40l"


def test_b1_to_b23_and_b8_option_d_source_contracts() -> None:
    fwd_h = _read("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h")
    fwd_impl = _read("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward_impl.h")
    exec_mm = _read("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm")
    fwd_mm = _read("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.mm")
    p1_metal = _read("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal")
    p2_metal = _read("omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal")
    p7_metal = _read("omlx/native/deepseek_v41_metal41/shaders/p7_head_embed_engram.metal")
    sp_h = _read("omlx/native/deepseek_v41_metal41/statepool/state_pool.h")
    sp_mm = _read("omlx/native/deepseek_v41_metal41/statepool/state_pool.mm")
    da_h = _read("omlx/native/deepseek_v41_metal41/statepool/decode_attn_dispatch.h")
    mhc_mm = _read("omlx/native/deepseek_v41_metal41/mhc/mhc_gate_multiseq_dispatch.mm")
    sched_py = _read("omlx/scheduler.py")
    abi_h = _read("omlx/native/deepseek_v41_metal41/include/v41_metal41_abi.h")

    # 1. C++20 compute_m_max & Option D+C constants
    assert "compute_m_max(" in fwd_h
    assert "kDsparkOptionDMaxSeqs = 64u" in fwd_h
    assert "kDsparkDrainTileRows   = 512u" in fwd_h
    assert "kP5DefaultSTileCap     = 1024u" in fwd_h
    assert "kP5PostCandMaxS        = 4096u" in fwd_h
    assert "kMode1HardGateCtxToks  = 65536ULL" in fwd_h

    # 2. B8 Option D+C aliasing into sc.verify_pool_bf + in-CB tiled drain (0.00 MiB extra Set 24)
    assert "[512, 15360] bf16 (15.00 MiB" in fwd_impl
    assert "v41_p1_capture_h4_mean_ms_bf16" in p1_metal
    assert "pso_capture_h4_mean_ms" in fwd_mm
    assert "sc.verify_pool_bf.gpuAddress" in exec_mm
    assert "dspark_opt_d_alias" in exec_mm
    assert "req.dspark_drain_to_ctx_ring" in exec_mm
    assert "kDsparkDrainTileRows" in exec_mm

    # 3. B16, B17, B18, B19, B21b, B22, Hard MODE1 gate
    assert "(!multi_seq || mode1_ready)" in mhc_mm
    assert "effective_max_batch" in sp_h
    assert "kUp3MinMaxSlotsForPack32 = 48u" in sp_h
    assert "uint32_t max_batch;" in da_h
    assert "p1_eff_max_batch" in p1_metal
    assert "p2_eff_max_batch" in p2_metal
    assert "eff_max_batch()" in sp_mm
    assert "kMaxIdxSlabs : 16u" in p1_metal
    assert "kMaxIdxSlabs : 16u" in p2_metal
    assert "ap3.slabs[4 + i] = sp_abi.idx_page_slab_ptrs_hi[i];" in exec_mm
    assert "last_token_only with skip_logits=false requires at least one non-zero emit_logit_mask entry" in exec_mm
    assert "uint(seq_sp) < need_hist" in p7_metal
    assert "kP5DefaultSTileCap" in exec_mm
    assert "kP5PostCandMaxS" in exec_mm
    assert "UP3-P4 hard MODE1 gate" in exec_mm

    # 4. Keep kDefaultIdxSlabShift == 18u cleanly for up3/p02 (does NOT break PR-ABI-1 contract test!)
    assert "kDefaultIdxSlabShift      = 18u;" in abi_h

    # 5. B1..B23 scheduler contracts
    assert "Scheduler._v41_multiseq_prefill_ready(self)" in sched_py
    assert "state.tokens_remaining = state.tokens_remaining[:, n:]" in sched_py
    assert "eng._resolve_cache_slots(state.cache, 1)" in sched_py
    assert "build_v41_multiseq_meta(" in sched_py
    assert "eng._advance_cache_offsets(state.cache, [n], slot_ids=[slot])" in sched_py
    assert "floor = 512 if self._is_deepseek_v41_model() else _CONTENDED_CHUNK_FLOOR" in sched_py
    assert "def _v41_k_pack_cap(" in sched_py
    assert "def _select_v41_zero_wait_tail_policy(" in sched_py
    assert "still_prefilling" in sched_py.split("# UP3-P4 (B23):", 1)[1][:180]
    assert "not self._is_deepseek_v41_model()" in sched_py.split("# UP3-P4 (B2):", 1)[1][:450]
    assert "head_bucket = classify_bucket(" in sched_py
    assert "if comp_bucket != head_bucket:" in sched_py
    assert "and state.base_size > 0" in sched_py

    # 6. Native ext + Python engine Option C / drain / MODE1 forwarding parity
    ext_mm = _read("omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm")
    engine_py = _read("omlx/patches/deepseek_v41/metal41_engine.py")
    assert '"dspark_tail_target_lens"_a = nb::none()' in ext_mm
    assert '"dspark_drain_to_ctx_ring"_a = false' in ext_mm
    assert '"mode1_direct_paged_ready"_a = false' in ext_mm
    assert '.def("max_slots"' in ext_mm
    assert '.def("mode1_direct_paged_ready"' in ext_mm
    assert "def mode1_direct_paged_ready(self) -> bool:" in engine_py
    assert "def max_slots(self) -> int:" in engine_py
    assert 'fwd_args["dspark_tail_target_lens"]' in engine_py
    assert 'fwd_args["dspark_drain_to_ctx_ring"]' in engine_py
    assert 'fwd_args["mode1_direct_paged_ready"]' in engine_py


def _opt_c_host_keep(seq_start_pos: int, seq_len: int, target_len: int, tail_rows: int = 128) -> int:
    s_start = max(0, seq_start_pos)
    s_end = s_start + seq_len
    keep = min(seq_len, tail_rows)
    cut = target_len - tail_rows if target_len > tail_rows else 0
    if s_end <= cut:
        return 0
    if s_start < cut:
        return min(keep, s_end - cut)
    return keep


def _opt_c_kernel_rows(
    seq_start_pos: int, seq_len: int, target_len: int, dst_base: int, tail_rows: int = 128
) -> list[tuple[int, int]]:
    """Simulate v41_p1_capture_h4_mean_ms_bf16 row writes -> [(dst_row, abs_pos)]."""
    keep = min(seq_len, tail_rows)
    s_start = max(0, seq_start_pos)
    s_end = s_start + seq_len
    cut = target_len - tail_rows if target_len > tail_rows else 0
    if s_end <= cut:
        keep = 0
    elif s_start < cut:
        keep = min(keep, s_end - cut)
    rows: list[tuple[int, int]] = []
    for r in range(tail_rows):
        if r >= keep:
            continue
        local_t = (seq_len - keep) + r
        abs_pos = seq_start_pos + local_t
        rows.append((dst_base + r, abs_pos))
    return rows


def test_b8_option_c_partial_straddle_contiguous_packing() -> None:
    """FIXABLE #1 regression: partial-straddle chunks MUST pack contiguously with ZERO uninitialized gaps."""
    exec_mm = _read("omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm")
    p1_metal = _read("omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal")

    # Both host call-sites (capture sizing + drain partitioning) and Metal kernel must clamp keep identically
    assert exec_mm.count("keep_s = std::min<uint32_t>(keep_s, static_cast<uint32_t>(s_end - cut));") == 2
    assert "keep = min(keep, uint32_t(s_end - cut));" in p1_metal
    assert p1_metal.index("keep = min(keep, uint32_t(s_end - cut));") < p1_metal.index("if (r >= keep) return;")

    # Verify exact row packing across all 5 Option C regimes:
    # (seq_start, seq_len, target_len, expected_keep, expected_abs_positions)
    cases = [
        (0, 100, 1000, 0, []),                                    # strictly before cut=872
        (772, 100, 1000, 0, []),                                  # ends right at cut=872
        (800, 100, 1000, 28, list(range(872, 900))),              # partial straddle (seq_len < 128)
        (800, 200, 1000, 128, list(range(872, 1000))),            # straddle (seq_len > 128)
        (850, 150, 1000, 128, list(range(872, 1000))),            # straddle with full 128 tail
        (872, 64, 1000, 64, list(range(872, 936))),               # starts exactly on cut=872
        (900, 100, 1000, 100, list(range(900, 1000))),            # strictly after cut=872
        (0, 50, 80, 50, list(range(0, 50))),                      # short prompt (cut=0)
    ]
    dst_base = 0
    for sp, sl, tgt, exp_keep, exp_abs in cases:
        host_keep = _opt_c_host_keep(sp, sl, tgt)
        assert host_keep == exp_keep, (sp, sl, tgt, host_keep, exp_keep)
        written = _opt_c_kernel_rows(sp, sl, tgt, dst_base)
        assert len(written) == host_keep, (sp, sl, tgt, written, host_keep)
        assert [dst for dst, _ in written] == list(range(dst_base, dst_base + exp_keep))
        assert [ap for _, ap in written] == exp_abs
        dst_base += host_keep

