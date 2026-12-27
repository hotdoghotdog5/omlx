# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Phase 4 `UP4-P3` (0 GPU deps, 0 pytest.skip, Linux safe).

Covers:
  - HybridPdArbiter admission gates: M_dec <= 48 / < 192 rejected, M_pf = 512 rejected,
    M_pf in {1024, 1536} across 64K-1M accepted (code/json >= 100 ms), B_pf != 1 rejected,
    Direct-Paged P6 MODE1 prerequisite, handoff_layer L=0 (Mode A) vs L=k->20 (Mode B),
    online EWMA E_add > 180 fallback, E_tot-immunity past M_tot > 1414 (gated on tf_mid),
    275 W proactive power guard, TokenFlow buffer check, default eta=0.0 & p5_overlap=0.0.
  - 12T SME2p1 split-E gate strictly confined to M_tot in [1728, 2240] (NEVER <= 1216).
  - Zero-TGMem Two-Class Mode A bit-packing round-trip & partition math.
  - BW-1 2-Wave Fused-Head partitioning (M_out = 1..512).
  - Conservation-safe DRR credit split (no phantom credit when T_gpu < T_dec_hat).
  - W0-UP4-D2 v3 5-arm MTL4CounterHeapTypeTimestamp 3-metric decomposition math.
  - Static source verification covering ALL 26 live UP4-P3 separation fixes across repo files.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from omlx.patches.deepseek_v41.hybrid_pd_arbiter import (
    HYBRID_MODE_A_EXACT,
    HYBRID_MODE_B_KLD,
    K_P3_EXPERT_COUNT_FORCE_NAX_BIT,
    K_P3_FLAG_TWO_CLASS_PF_TOUCHED,
    HybridPdArbiter,
    HybridPdRequest,
    classify_two_class_experts,
    decompose_w0_up4_d2_v3_metrics,
    fused_head_wave_bounds,
    is_12t_split_e_allowed,
    pack_p3_twoclass_flags,
    split_hybrid_drr_credits,
    unpack_p3_m_dec_split,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)


def _strip_c_comments(src: str) -> str:
    """Strip C/C++/MSL line and block comments so static assertions match real code only."""
    return _C_COMMENT_RE.sub("", src)


def _make_req(**overrides) -> HybridPdRequest:
    base = dict(
        m_dec=192,
        b_dec=32,
        m_pf=1024,
        b_pf=1,
        ctx_tokens=65536,
        handoff_layer=0,
        t_hyb20_ms=431.3,
        draft_q4_ms=18.0,
        commit_ms=2.0,
        min_tau_ewma=4.71,
        tpot_slo_ms=100.0,
        p6_direct_paged_mode1=True,
        mode=HYBRID_MODE_A_EXACT,
        package_power_w=195.0,
    )
    base.update(overrides)
    return HybridPdRequest(**base)


class TestHybridPdArbiterGates:
    def test_rejects_low_m_dec_including_48(self) -> None:
        arb = HybridPdArbiter()
        for m_dec in (0, 1, 16, 48, 96, 144, 191):
            dec = arb.evaluate(_make_req(m_dec=m_dec))
            assert not dec.allowed
            assert dec.reason.startswith("m_dec_below_min:")

    def test_rejects_m_pf_512_and_unlisted(self) -> None:
        arb = HybridPdArbiter()
        for m_pf in (64, 256, 512, 768, 2048, 4096):
            dec = arb.evaluate(_make_req(m_pf=m_pf))
            assert not dec.allowed
            assert dec.reason.startswith("m_pf_disallowed:")

    @pytest.mark.parametrize(
        ("m_pf", "ctx", "t_hyb20", "tpot_slo", "expect_split_e", "min_gain"),
        [
            (1024, 65536, 431.3, 100.0, False, 1.049),
            (1536, 65536, 516.0, 120.0, True, 1.066),
            (1024, 262144, 495.4, 120.0, False, 1.036),
            (1536, 262144, 597.5, 140.0, True, 1.051),
            (1024, 1048576, 724.2, 165.0, False, 1.015),
            (1536, 1048576, 893.2, 200.0, True, 1.025),
        ],
    )
    def test_accepts_m_pf_1024_1536_across_64k_to_1m(
        self,
        m_pf: int,
        ctx: int,
        t_hyb20: float,
        tpot_slo: float,
        expect_split_e: bool,
        min_gain: float,
    ) -> None:
        arb = HybridPdArbiter()
        dec = arb.evaluate(
            _make_req(
                m_pf=m_pf,
                ctx_tokens=ctx,
                t_hyb20_ms=t_hyb20,
                tpot_slo_ms=tpot_slo,
                min_tau_ewma=4.71,
            )
        )
        assert dec.allowed, dec.reason
        assert dec.m_tot == 192 + m_pf
        assert dec.use_12t_split_e is expect_split_e
        assert dec.expected_gain_vs_8k >= min_gain
        # Strict default: eta and p5_overlap remain 0.0 until W0-UP4-D2 v3 verified!
        assert dec.pod_overlap_eta == 0.0
        assert dec.p5_overlap == 0.0
        assert (dec.two_class_p3_flags & K_P3_FLAG_TWO_CLASS_PF_TOUCHED) != 0
        assert unpack_p3_m_dec_split(dec.two_class_p3_flags) == 192

    def test_overlap_gated_strictly_on_w0_up4_d2_v3(self) -> None:
        arb_unv = HybridPdArbiter(w0_up4_d2_v3_verified=False)
        d0 = arb_unv.evaluate(_make_req(measured_pod_overlap_eta=0.55, measured_p5_overlap=0.20))
        assert d0.allowed
        assert d0.pod_overlap_eta == 0.0
        assert d0.p5_overlap == 0.0

        arb_v = HybridPdArbiter(w0_up4_d2_v3_verified=True)
        d1 = arb_v.evaluate(_make_req(measured_pod_overlap_eta=0.28, measured_p5_overlap=0.12))
        assert d1.allowed
        assert math.isclose(d1.pod_overlap_eta, 0.28)
        assert math.isclose(d1.p5_overlap, 0.12)

    def test_online_ewma_e_add_fallback(self) -> None:
        arb = HybridPdArbiter(e_add_alpha=0.5, e_add_threshold=180.0)
        arb.observe_e_add(160.0)
        assert arb.evaluate(_make_req(m_pf=1024)).allowed
        # Drive EWMA above 180.0
        arb.observe_e_add(230.0)  # 0.5*230 + 0.5*160 = 195.0 > 180.0
        dec = arb.evaluate(_make_req(m_pf=1024, tf_mid_verified=False))
        assert not dec.allowed
        assert dec.reason.startswith("e_add_ewma_exceeded:")
        # M_tot = 1728 > 1414 is E_tot-immune ONLY once tf_mid is verified!
        dec_imm_off = arb.evaluate(_make_req(m_pf=1536, tpot_slo_ms=130.0, tf_mid_verified=False))
        assert not dec_imm_off.allowed
        dec_imm_on = arb.evaluate(_make_req(m_pf=1536, tpot_slo_ms=130.0, tf_mid_verified=True))
        assert dec_imm_on.allowed
        assert dec_imm_on.e_tot_immune is True

    def test_handoff_power_bpf_mode1_vlm_and_slo_gates(self) -> None:
        arb = HybridPdArbiter(mode_b_kld_verified=False)
        assert arb.evaluate(_make_req(b_pf=2)).reason.startswith("b_pf_must_equal_1:")
        assert arb.evaluate(_make_req(p6_direct_paged_mode1=False)).reason == "p6_direct_paged_mode1_required"
        assert arb.evaluate(_make_req(image_mask_decode_nonzero=True)).reason == "decode_image_mask_nonzero"
        assert arb.evaluate(_make_req(handoff_layer=7, mode=HYBRID_MODE_A_EXACT)).reason.startswith("mode_a_requires_l0_handoff:")
        assert arb.evaluate(_make_req(mode=HYBRID_MODE_B_KLD)).reason == "mode_b_kld_unverified"
        assert arb.evaluate(_make_req(package_power_w=275.0)).reason.startswith("power_guard_tripped:")
        assert arb.evaluate(_make_req(tpot_slo_ms=80.0)).reason.startswith("tpot_slo_exceeded:")
        assert arb.evaluate(_make_req(min_tokenflow_b_i=4, dt_drip_ms=100.0)).reason.startswith("tokenflow_buffer_insufficient:")
        assert arb.evaluate(_make_req(min_tokenflow_b_i=5, dt_drip_ms=100.0)).allowed

        arb_b = HybridPdArbiter(mode_b_kld_verified=True)
        assert arb_b.evaluate(_make_req(mode=HYBRID_MODE_B_KLD, handoff_layer=7)).allowed

    def test_12t_split_e_gate_strict_bounds(self) -> None:
        assert not is_12t_split_e_allowed(704)
        assert not is_12t_split_e_allowed(1216)
        assert not is_12t_split_e_allowed(1727)
        assert is_12t_split_e_allowed(1728, package_power_w=220.0)
        assert is_12t_split_e_allowed(2240, package_power_w=220.0)
        assert not is_12t_split_e_allowed(2241, package_power_w=220.0)
        assert not is_12t_split_e_allowed(1728, package_power_w=290.0)


class TestTwoClassFusedHeadDrrAndProbeMath:
    def test_two_class_packing_and_partition_math(self) -> None:
        flags = pack_p3_twoclass_flags(192, enable_two_class=True)
        assert (flags & K_P3_FLAG_TWO_CLASS_PF_TOUCHED) != 0
        assert (flags & (1 << 3)) == 0
        assert unpack_p3_m_dec_split(flags) == 192
        assert pack_p3_twoclass_flags(192, enable_two_class=False) == 0

        # Rows 0..3 are decode (m_dec_split=4), rows 4..5 are prefill.
        # Expert 1: 2 decode rows -> MR4 dec-only (exempted!).
        # Expert 2: 1 decode + 1 prefill -> pf-touched small (NAX + ForceNaxBit set!).
        # Expert 3: 2 prefill -> pf-touched small (NAX + ForceNaxBit set!).
        # Expert 4: 5 decode -> NAX large (ForceNaxBit NOT needed).
        topk_rows = [
            [1, 2, 4],
            [1, 4],
            [4],
            [4],
            [2, 3, 4],  # prefill row 4
            [3],        # prefill row 5
        ]
        res = classify_two_class_experts(topk_rows, m_dec_split=4, num_experts=16)
        assert res.active_experts == 4
        assert res.mr4_dec_only_experts == 1
        assert res.nax_pf_touched_small_experts == 2
        assert res.nax_large_experts == 1
        assert math.isclose(res.exempted_small_fraction, 1.0 / 3.0)
        assert res.routes_mr4[1] is True
        assert res.routes_mr4[2] is False
        assert res.routes_mr4[3] is False
        assert res.routes_mr4[4] is False
        assert (res.expert_counts_encoded[1] & K_P3_EXPERT_COUNT_FORCE_NAX_BIT) == 0
        assert (res.expert_counts_encoded[2] & K_P3_EXPERT_COUNT_FORCE_NAX_BIT) != 0
        assert (res.expert_counts_encoded[3] & K_P3_EXPERT_COUNT_FORCE_NAX_BIT) != 0
        assert (res.expert_counts_encoded[4] & K_P3_EXPERT_COUNT_FORCE_NAX_BIT) == 0

        # force_nax_no_mr4 disables ALL MR4 experts
        res_f = classify_two_class_experts(topk_rows, m_dec_split=4, num_experts=16, force_nax_no_mr4=True)
        assert res_f.mr4_dec_only_experts == 0
        assert not any(res_f.routes_mr4)

    def test_2_wave_fused_head_partitioning(self) -> None:
        assert fused_head_wave_bounds(1) == [(0, 1)]
        assert fused_head_wave_bounds(256) == [(0, 256)]
        assert fused_head_wave_bounds(257) == [(0, 256), (256, 1)]
        assert fused_head_wave_bounds(512) == [(0, 256), (256, 256)]
        with pytest.raises(ValueError):
            fused_head_wave_bounds(0)
        with pytest.raises(ValueError):
            fused_head_wave_bounds(513)

    def test_drr_credit_conservation_no_phantom_credit(self) -> None:
        # Normal: T_gpu > T_dec_hat
        d, p = split_hybrid_drr_credits(431.3, 180.0)
        assert math.isclose(d, 180.0)
        assert math.isclose(p, 251.3)
        assert math.isclose(d + p, 431.3)
        # Under-estimate case where naive formula created phantom credit!
        d2, p2 = split_hybrid_drr_credits(150.0, 200.0)
        assert math.isclose(d2, 150.0)
        assert math.isclose(p2, 0.0)
        assert math.isclose(d2 + p2, 150.0)

    def test_w0_up4_d2_v3_three_metric_decomposition(self) -> None:
        # Zero true overlap with 25 us barrier drain -> eta_true == 0.0, gate FAILS!
        m_false_pos = decompose_w0_up4_d2_v3_metrics(
            t_d_us=100.0, t_p_us=200.0, t_ser_us=325.0,
            t_dp_us=302.0, t_pd_us=305.0, b_bar_us=25.0, b_ovh_null_us=2.0,
        )
        assert math.isclose(m_false_pos.eta_barrier_elim, 0.25)
        assert m_false_pos.eta_true_overlap < 0.01
        assert not m_false_pos.gate_passed

        # Real 35% overlap -> gate PASSES when bit_diffs==0 && pageouts_delta==0
        m_pass = decompose_w0_up4_d2_v3_metrics(
            t_d_us=100.0, t_p_us=200.0, t_ser_us=325.0,
            t_dp_us=263.0, t_pd_us=270.0, b_bar_us=25.0, b_ovh_null_us=2.0,
            bit_diffs=0, pageouts_delta=0,
        )
        assert math.isclose(m_pass.eta_true_overlap, 0.35)
        assert m_pass.eta_vs_serial_net > 0.5
        assert m_pass.gate_passed

        # Any bit diff or pageout fails the gate
        m_diff = decompose_w0_up4_d2_v3_metrics(
            t_d_us=100.0, t_p_us=200.0, t_ser_us=325.0,
            t_dp_us=263.0, t_pd_us=270.0, b_bar_us=25.0, b_ovh_null_us=2.0,
            bit_diffs=1, pageouts_delta=0,
        )
        assert not m_diff.gate_passed


class TestInterleaverAndSchedulerHybridWiring:
    """Behavioral tests verifying HybridPdArbiter is live inside spec_scheduler & scheduler."""

    def test_decide_step_invokes_evaluate_hybrid_pd_approved_and_fallback(self) -> None:
        import omlx.patches.deepseek_v41.spec_scheduler as spec_mod

        class _FakeDrr:
            def __init__(self, **kwargs) -> None:
                self._wait = float(kwargs.get("t_max_prefill_wait_ms", 1500.0))
                self.dec_calls: list[float] = []
                self.pf_calls: list[float] = []

            def t_max_prefill_wait_ms(self) -> float:
                return self._wait

            def should_run_prefill(self, _oldest_wait_ms: float) -> bool:
                return True

            def on_decode_step(self, ms: float) -> None:
                self.dec_calls.append(ms)

            def on_prefill_chunk(self, ms: float) -> None:
                self.pf_calls.append(ms)

        class _FakeExt:
            SignedContinuousDRR = _FakeDrr

        orig_loader = spec_mod.load_o3b_spec_host
        spec_mod.load_o3b_spec_host = lambda: _FakeExt
        try:
            interleaver = spec_mod.RegimeSplitPrefillInterleaver()
            calls: list[HybridPdRequest] = []
            orig_eval = interleaver.evaluate_hybrid_pd

            def _spy_eval(req: HybridPdRequest):
                calls.append(req)
                return orig_eval(req)

            interleaver.evaluate_hybrid_pd = _spy_eval  # type: ignore[method-assign]

            pf_job = spec_mod.PrefillJob(
                request_id="pf-1",
                total_prompt_tokens=65536,
                computed_tokens=0,
                arrival_time=0.0,
            )

            # 1) Explicit valid HybridPdRequest -> action="hybrid_pd", evaluate_hybrid_pd invoked!
            hreq_ok = _make_req(m_dec=192, m_pf=1024, ctx_tokens=65536)
            dec_ok = interleaver.decide_step([pf_job], num_running_decode=32, now=1.0, hybrid_request=hreq_ok)
            assert len(calls) == 1
            assert dec_ok.action == "hybrid_pd"
            assert dec_ok.hybrid_decision is not None
            assert dec_ok.hybrid_decision.allowed is True
            assert dec_ok.m_total_budget == 1216
            assert dec_ok.prefill_chunks == (("pf-1", 1024),)

            # 2) Default Regime 2 call (no explicit hybrid_request) STILL invokes evaluate_hybrid_pd()
            #    and fails closed to non-hybrid DRR prefill!
            dec_fb = interleaver.decide_step([pf_job], num_running_decode=32, now=2.0)
            assert len(calls) == 2
            assert dec_fb.action == "prefill"
            assert dec_fb.hybrid_decision is not None
            assert dec_fb.hybrid_decision.allowed is False

            # 3) observe_hybrid_pd_step propagates conservation-safe credits + E_add EWMA
            d_eff, p_eff = interleaver.observe_hybrid_pd_step(150.0, 200.0, e_add=140.0)
            assert math.isclose(d_eff, 150.0)
            assert math.isclose(p_eff, 0.0)
            assert math.isclose(interleaver.hybrid_arbiter.e_add.value, 140.0)
            assert interleaver.drr.dec_calls == [150.0]
            assert interleaver.drr.pf_calls == [0.0]
        finally:
            spec_mod.load_o3b_spec_host = orig_loader

    def test_scheduler_propagates_hybrid_decision(self) -> None:
        from types import SimpleNamespace

        from omlx.scheduler import Scheduler

        observed: list[tuple[float, float, float | None]] = []
        fake_hdec = HybridPdArbiter().evaluate(_make_req())

        class _FakeInterleaver:
            def decide_step(self, active_jobs, num_dec, *, now=None, hybrid_request=None):
                assert num_dec == 32
                assert len(active_jobs) == 1
                assert hybrid_request is not None
                return SimpleNamespace(action="hybrid_pd", hybrid_decision=fake_hdec, prefill_chunks=(("pf-9", 1024),))

            def observe_hybrid_pd_step(self, t_gpu_ms, t_dec_hat_ms, *, e_add=None):
                observed.append((t_gpu_ms, t_dec_hat_ms, e_add))
                return split_hybrid_drr_credits(t_gpu_ms, t_dec_hat_ms)

        fake_self = SimpleNamespace(
            prefilling=[SimpleNamespace(request_id="pf-9", num_prompt_tokens=65536)],
            running=[object()] * 32,
            _prefill_states={"pf-9": SimpleNamespace(tokens_processed=0)},
            _v41_prefill_jobs={},
            _v41_last_hybrid_decision=None,
            _get_v41_prefill_interleaver=lambda: _FakeInterleaver(),
        )
        dec = Scheduler.v41_decide_interleave_step(fake_self, now=1.0, hybrid_request=_make_req())
        assert dec.action == "hybrid_pd"
        assert fake_self._v41_last_hybrid_decision is fake_hdec

        d_eff, p_eff = Scheduler.v41_observe_hybrid_pd_step(fake_self, 431.3, 180.0, e_add=120.0)
        assert math.isclose(d_eff, 180.0)
        assert math.isclose(p_eff, 251.3)
        assert observed == [(431.3, 180.0, 120.0)]


class TestStaticAll26LiveSeparationSites:
    """Verify every required UP4-P3 / RT2-D2 fix in comment-stripped production code."""

    def test_p1_p2_p3_p4_p5_p9_shader_sites(self) -> None:
        p1 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal").read_text()
        )
        assert "const float inv = 1.0f / (w0 + w1);" in p1
        assert "out_p[d] = (w0 * prev_kv + w1 * cur_kv) * inv;" in p1

        p2 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal").read_text()
        )
        assert "float w0  = metal::precise::exp(prev_g - m);" in p2
        assert "float w1  = metal::precise::exp(cur_g - m);" in p2
        engram_m = re.search(
            r"kernel\s+void\s+v41_p2_update_engram_hist_l0\s*\(.*?\n\}", p2, re.DOTALL
        )
        assert engram_m is not None
        assert "if (slot_id >= kMaxBatch) return;" in engram_m.group(0)

        p3 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p3_moe_c4_b2_nax.metal").read_text()
        )
        assert "kP3FlagForceNaxNoMr4" in p3
        assert "kP3FlagTwoClassPfTouched" in p3
        assert "0x00010001u" in p3
        assert "kP3ExpertCountForceNaxBit" in p3
        assert "threadgroup uint bucket_totals[kP3NumBuckets];" in p3
        assert "uint nb[kP3NumBuckets] = {0u, 0u, 0u, 0u, 0u, 0u, 0u};" in p3
        assert "if (topk == 0u) return;" in p3

        p4 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p4_dense_mxfp8_nax.metal").read_text()
        )
        assert p4.count("decltype(tA.template slice<BK, BM>(0, 0))") >= 4

        p5 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal").read_text()
        )
        assert "^ uint(q_beg) * 40503u" not in p5
        assert "if (slab_id >= 8u) return nullptr;" in p5

        p9 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/shaders/p9_dspark_q4_mtp.metal").read_text()
        )
        assert "preround_fp16_safe" in p9
        assert "if (x == -INFINITY) return -INFINITY;" in p9

    def test_host_abi_exec_step_dispatcher_probe_and_audit_sites(self) -> None:
        sd = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm").read_text()
        )
        assert "uint64_t(kStageMaxRowsM) * kNumRatio2SrcLayers * kHeadDim * sizeof(float)" in sd

        h7 = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm").read_text()
        )
        assert "B > 512u" in h7
        assert "params_wave1_gpu_addr" in h7

        ex = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text()
        )
        assert "p6_direct_paged_mode1" in ex
        assert "(!is_prefill && !is_hybrid_pd)" in ex
        assert "(!is_prefill || is_hybrid_pd)" not in ex
        assert "um.base.is_verify_seq_bits[s >> 5] &= ~(1u << (s & 31u));" in ex
        assert "um.is_verify_seq[s] = 0u;" in ex
        assert "for (uint32_t s = verify_B_dec; s < verify_B; ++s)" in ex
        assert "encode_verify_batched_tree_v3_short_epi(" in ex
        assert "encode_unpack_only_mtl4(" in ex
        assert "encode_attn_only_mtl4(" in ex
        assert "post_cur_row_off = delta_20;" in ex
        assert "comb_cur_row_off = delta_20;" in ex
        assert "v41_p3_pack_twoclass_flags(req.m_decode_rows, true)" in ex
        assert "M_out <= 512u" in ex
        assert "kStepFlagIsHybridPd" in ex
        assert "kMultiSeqFlagHasPrefillBits" in ex
        assert "kUnifiedFlagIsHybridPd" in ex
        assert "(req.active_slots.size() >= size_t(B))" in ex

        moe_h = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/moe/moe_c4_b2_pack.h").read_text()
        )
        assert "kP3FlagTwoClassPfTouched" in moe_h
        assert "v41_p3_pack_twoclass_flags" in moe_h
        assert re.search(r"kP3NumBuckets\s*=\s*7u", moe_h) is not None

        audit = (REPO_ROOT / "formal/audit_real_code.py").read_text()
        assert r"if\s*\(\s*slab_id\s*>=\s*8u?\s*\)\s*return\s+nullptr\s*;" in audit

        mr = (REPO_ROOT / "ci/agent_mr_review.py").read_text()
        assert '"up4": frozenset({"p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9"})' in mr

        probe_msl = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.metal").read_text()
        )
        assert "matmul2d_descriptor" in probe_msl
        assert "using SA0_t = decltype(tA.template slice<BK, BM>(0, 0));" in probe_msl
        assert "v41_fp4_e2m1_to_f32" in probe_msl
        assert "v41_ue8m0_to_f32" in probe_msl
        assert "float(bfloat(k_row" not in probe_msl

        probe_mm = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.mm").read_text()
        )
        assert "MTL4CounterHeapTypeTimestamp" in probe_mm
        assert "MTL4TimestampGranularityPrecise" in probe_mm
        assert "kColdSlcFlushBytes = 128ULL << 20" in probe_mm
        assert "MTL4CommitOptions" in probe_mm
        assert "read_pageouts(uint64_t* out_pageouts" in probe_mm
        assert 'mode == "e_uniq"' in probe_mm
        assert 'mode == "split_e"' in probe_mm
        assert 'mode == "tf_mid"' in probe_mm
        assert 'mode == "mr4_vs_bm16"' in probe_mm
        assert '"--validate-shaders"' in probe_mm
        assert "MTL_SHADER_VALIDATION" in probe_mm
        # Arm A must execute cold-SLC flush between A_d and A_p
        arm_a_block = re.search(r"if\s*\(\s*arm\s*==\s*0u\s*\)\s*\{.*?\bcontinue;\s*\}", probe_mm, re.DOTALL)
        assert arm_a_block is not None
        assert arm_a_block.group(0).count("flush_cold_slc(") >= 2

    def test_round2_idx_tail_win_ring_grid_and_probe_hardening(self) -> None:
        ex = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm").read_text()
        )
        # (a) idx_k_68 staging hoists c_stage_cnt and appends prefill tail [c_stage_cnt..C) via ap3
        idx_block = re.search(
            r"bool\s+emitted_idx_write\s*=\s*false;\s*uint32_t\s+c_stage_cnt\s*=\s*0u;.*?"
            r"if\s*\(emitted_idx_write\)\s*\{\s*emit_device_barrier\(enc4\);\s*\}",
            ex,
            re.DOTALL,
        )
        assert idx_block is not None
        blk = idx_block.group(0)
        assert "else if (is_hybrid_pd && C > c_stage_cnt)" in blk
        assert "ap3.row_in_ptr = sc.idx_k_packed_68.gpuAddress + uint64_t(c_stage_cnt) * kIdxRowBytes;" in blk
        assert "ap3.dest_slot_ptr = dslot_gpu + uint64_t(c_stage_cnt) * 2ULL;" in blk
        assert "ap3.dest_cidx_ptr = dcidx_gpu + uint64_t(c_stage_cnt) * 4ULL;" in blk
        assert "ap3.C = pf_c;" in blk
        assert "MTLSizeMake(pf_c, 1, 1)" in blk

        # (b) verify_stage_win_ring dispatches verify_stage_m (zero wasted no-op threadgroups)
        win_block = re.search(
            r"sv\.dst_ptr\s*=\s*sc\.verify_stage_win_ring\.gpuAddress;.*?dispatch_p1_glue\(.*?\);",
            ex,
            re.DOTALL,
        )
        assert win_block is not None
        assert "MTLSizeMake(verify_stage_m, 1, 1)" in win_block.group(0)
        assert "MTLSizeMake(M, 1, 1)" not in win_block.group(0)

        # (c) w0_up4_d2_v3_probe.mm: shared_ptr feedback_error + fail-closed --pd0r-watts in split_e
        probe_mm = _strip_c_comments(
            (REPO_ROOT / "omlx/native/deepseek_v41_metal41/probes/w0_up4_d2_v3/w0_up4_d2_v3_probe.mm").read_text()
        )
        assert "auto feedback_error = std::make_shared<std::atomic<bool>>(false);" in probe_mm
        assert "std::shared_ptr<std::atomic<bool>> err_flag = feedback_error;" in probe_mm
        assert "&feedback_error" not in probe_mm
        assert 'if (mode == "split_e" && !has_pd0r_watts)' in probe_mm
        assert "const bool power_ok = has_pd0r_watts && (pd0r_watts < kPowerHardDroopW);" in probe_mm
        assert "double pd0r_watts = -1.0;" in probe_mm
        assert "bool has_pd0r_watts = false;" in probe_mm
