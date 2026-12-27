# SPDX-License-Identifier: MIT
"""Comprehensive pure-CPU unit tests for UP-5 Track II (tools/up5_training/).

Strictly pure Python + NumPy so Linux CPU CI (`--noconftest`) runs cleanly
with zero torch/mlx/jax/cupy imports and >= 90% line/branch coverage.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from tools.up5_training import (
    CAMPAIGN_STATUS,
    HARD_HOLD_REASON,
    arch_init,
    configs,
    corpus_decontam,
    launch_b200,
    launch_colab,
    launch_preflight,
    losses,
    qat_and_traces,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "tools/up5_training/configs"


# ---------------------------------------------------------------------------
# Package & declarative configs (configs.py + YAML files)
# ---------------------------------------------------------------------------


def test_campaign_status_is_hard_held() -> None:
    assert CAMPAIGN_STATUS == "READY_FOR_SPARROW_TAB36_WINNER"
    assert "Tab 36" in HARD_HOLD_REASON


def test_default_configs_and_bundled_yamls_validate(tmp_path: Path) -> None:
    archs = configs.default_architecture_configs()
    arms = configs.default_post_head_arms()
    assert set(archs) >= {
        "dfly2_apex_3l128e",
        "dfly2_apex_3l128e_moue1_k2p1",
        "dfly2_p4b_4l80e",
        "dfly2_p4b_5l64e_deprecated",
        "dspark_expansion_c4",
    }
    assert archs["dfly2_apex_3l128e"].source_target_layers == (28, 32, 36)
    assert archs["dfly2_apex_3l128e"].n_layers == 3
    assert archs["dfly2_apex_3l128e"].total_routed_experts == 384
    assert archs["dfly2_apex_3l128e"].skips_l20_ced_partial is True
    assert archs["dfly2_p4b_4l80e"].source_target_layers == (24, 28, 32, 36)
    assert archs["dfly2_p4b_4l80e"].skips_l20_ced_partial is True
    assert archs["dfly2_p4b_5l64e_deprecated"].dominated_by == "dfly2_p4b_4l80e"
    assert archs["dfly2_p4b_5l64e_deprecated"].skips_l20_ced_partial is False
    assert archs["dspark_expansion_c4"].pack_format == "C4"
    assert archs["dfly2_apex_3l128e_moue1_k2p1"].n_universal_shared == 1

    for arch in archs.values():
        arch.validate()
    for arm in arms.values():
        arm.validate()

    # Load all bundled single-bundle YAML configs.
    for name in (
        "dfly2_apex_3l128e.yaml",
        "dfly2_apex_3l128e_moue1_k2p1.yaml",
        "dfly2_p4b_4l80e.yaml",
        "dspark_expansion_c4.yaml",
    ):
        bundle = configs.load_config_file(CONFIGS_DIR / name)
        assert bundle.status == "READY_FOR_SPARROW_TAB36_WINNER"
        roundtrip_yaml = configs.deserialize_config(configs.serialize_config(bundle, "yaml"), "yaml")
        roundtrip_json = configs.deserialize_config(configs.serialize_config(bundle, "json"), "json")
        assert roundtrip_yaml == bundle
        assert roundtrip_json == bundle

    # Verify post_head_arms.yaml parses cleanly with all 4 declared arms.
    import yaml

    ph_raw = yaml.safe_load((CONFIGS_DIR / "post_head_arms.yaml").read_text(encoding="utf-8"))
    assert ph_raw["status"] == "READY_FOR_SPARROW_TAB36_WINNER"
    assert {"c3_star", "dblast_lr_k4_r256", "hc_topk64_ac", "dfly21_lc_r94_mxfp8"} <= set(ph_raw["arms"])

    # write_config_file / load_config_file roundtrip for JSON & YAML.
    sample = configs.TrainingCampaignBundle()
    for suffix in (".yaml", ".yml", ".json"):
        out = tmp_path / f"bundle{suffix}"
        configs.write_config_file(out, sample)
        assert configs.load_config_file(out) == sample


def test_config_validation_error_paths(tmp_path: Path) -> None:
    base = configs.default_architecture_configs()["dfly2_apex_3l128e"]
    with pytest.raises(ValueError, match="cannot be empty"):
        configs.ArchitectureConfig(**{**base.__dict__, "source_target_layers": ()}).validate()
    with pytest.raises(ValueError, match="invalid expert/topk"):
        configs.ArchitectureConfig(**{**base.__dict__, "topk_routed": 0}).validate()
    with pytest.raises(ValueError, match="n_universal_shared"):
        configs.ArchitectureConfig(**{**base.__dict__, "n_universal_shared": -1}).validate()
    with pytest.raises(ValueError, match="unsupported pack_format"):
        configs.ArchitectureConfig(**{**base.__dict__, "pack_format": "FP9"}).validate()
    with pytest.raises(ValueError, match="b2_base"):
        configs.ArchitectureConfig(**{**base.__dict__, "b2_base": 252}).validate()
    with pytest.raises(ValueError, match="exceeds 23.00 GiB"):
        configs.ArchitectureConfig(**{**base.__dict__, "set12_plus_sz7_gib": 23.5}).validate()
    with pytest.raises(ValueError, match="swiglu_limit must be 10.0"):
        configs.ArchitectureConfig(**{**base.__dict__, "swiglu_limit": 0.0}).validate()
    with pytest.raises(ValueError, match="block_size_train"):
        configs.ArchitectureConfig(**{**base.__dict__, "block_size_train": 4}).validate()
    with pytest.raises(ValueError, match="cannot both stack"):
        configs.ArchitectureConfig(
            **{**base.__dict__, "use_aff8_fallback": True, "use_e_lowrank": True}
        ).validate()

    # Post-head mutual exclusion & bans.
    with pytest.raises(ValueError, match="forbids combining HC_topk64"):
        configs.PostHeadArmConfig(name="bad1", kind="dfly21_lc", includes_hc_topk64=True, lc_rank=128).validate()
    with pytest.raises(ValueError, match="sample_from_anchor"):
        configs.PostHeadArmConfig(name="bad2", kind="c3_star", sample_from_anchor=True, eval_or_opd_mode=True).validate()
    with pytest.raises(ValueError, match="AuxBranch"):
        configs.PostHeadArmConfig(name="bad3", kind="dblast_aux_branch", target_temp_gt_zero=True).validate()
    with pytest.raises(ValueError, match="top-C=16"):
        configs.PostHeadArmConfig(name="bad4", kind="dblast_shortlist", dblast_shortlist_c=16, target_temp_gt_zero=True).validate()
    with pytest.raises(ValueError, match="alpha_eff_min"):
        configs.PostHeadArmConfig(name="bad5", kind="dblast_shortlist", dblast_shortlist_c=256, alpha_eff_min=1.0).validate()
    with pytest.raises(ValueError, match="dblast_k=4"):
        configs.PostHeadArmConfig(name="bad6", kind="dblast_lr_k4", dblast_k=2, lc_rank=128).validate()
    with pytest.raises(ValueError, match="rank must be in"):
        configs.PostHeadArmConfig(name="bad7", kind="dblast_lr_k4", dblast_k=4, lc_rank=32).validate()
    with pytest.raises(ValueError, match="c3_star requires"):
        configs.PostHeadArmConfig(name="bad8", kind="c3_star", lc_rank=64, embed_rank=128, includes_par_ac=False).validate()
    with pytest.raises(ValueError, match="hc_topk64_ac requires"):
        configs.PostHeadArmConfig(name="bad9", kind="hc_topk64_ac", includes_hc_topk64=True, includes_acorr=False).validate()
    # Valid DBLAST-SL when alpha_eff >= 1.30 and C >= 256.
    configs.PostHeadArmConfig(
        name="ok_sl", kind="dblast_shortlist", dblast_shortlist_c=256, alpha_eff_min=1.30
    ).validate()
    # Invalid bundle status & serialization formats.
    with pytest.raises(ValueError, match="invalid campaign status"):
        configs.TrainingCampaignBundle(status="BOGUS").validate()
    with pytest.raises(ValueError, match="unsupported serialization format"):
        configs.serialize_config(configs.TrainingCampaignBundle(), fmt="toml")
    with pytest.raises(ValueError, match="unsupported serialization format"):
        configs.deserialize_config("{}", fmt="toml")
    with pytest.raises(ValueError, match="must be a mapping"):
        configs.deserialize_config("- 1\n- 2\n", fmt="yaml")
    with pytest.raises(ValueError, match="unsupported config file suffix"):
        configs.load_config_file(tmp_path / "x.ini")
    with pytest.raises(ValueError, match="unsupported config file suffix"):
        configs.write_config_file(tmp_path / "x.ini", configs.TrainingCampaignBundle())


# ---------------------------------------------------------------------------
# UP5-P7: arch_init.py
# ---------------------------------------------------------------------------


def test_arch_init_scaling_centering_and_warm_cal() -> None:
    assert math.isclose(arch_init.compute_s3_route_scale(0.0), 1.5 / math.sqrt(2.0), rel_tol=1e-12)
    assert math.isclose(arch_init.compute_s3_route_scale(1.0), 1.5, rel_tol=1e-12)
    assert 1.06 < arch_init.compute_s3_route_scale(0.5) < 1.5
    with pytest.raises(ValueError):
        arch_init.compute_s3_route_scale(-0.01)

    cmp_rep = arch_init.compare_blind_1061_vs_s3(0.8)
    assert cmp_rep["mean_mag_shrink_if_1061_pct"] < -25.0
    assert cmp_rep["var_ratio_if_blind_1061"] < 1.0
    assert cmp_rep["rms_ratio_if_blind_1061"] < 1.0

    # Empirical route scale (correlated vs zero vectors).
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 1.0, size=(32, 1, 16))
    routed = base + rng.normal(0.0, 0.2, size=(32, 6, 16))
    emp = arch_init.compute_empirical_route_scale(routed, target_k=6, draft_k=3)
    assert 0.5 < emp["rho_exp"] <= 1.0
    assert emp["route_scale"] > 1.25
    emp_zero = arch_init.compute_empirical_route_scale(np.zeros((4, 6, 8)))
    assert emp_zero["rho_exp"] == 0.0
    with pytest.raises(ValueError):
        arch_init.compute_empirical_route_scale(np.zeros((4, 8)))
    with pytest.raises(ValueError):
        arch_init.compute_empirical_route_scale(routed, target_k=0)

    # Zero-centering preserves ranking and improves FP32 ULP headroom.
    raw_bias = np.linspace(-8.0, -7.99, 128, dtype=np.float32)
    ctr = arch_init.zero_center_gate_bias(raw_bias)
    assert np.array_equal(np.argsort(raw_bias), np.argsort(ctr))
    assert abs(float(np.median(ctr))) < 1e-6
    ulp = arch_init.fp32_ulp_improvement_report(raw_bias)
    assert ulp["ulp_improvement_x"] >= 100.0
    with pytest.raises(ValueError):
        arch_init.zero_center_gate_bias(np.zeros((2, 2)))

    # noaux_tc warm-calibration lowers CV on skewed scores.
    g_scores = rng.normal(0.0, 0.3, size=(256, 16))
    g_scores[:, :3] += 1.5
    b_init = np.zeros(16, dtype=np.float32)
    cal = arch_init.simulate_noaux_tc_bias_warm_cal(g_scores, b_init, topk=3, n_steps=80, gamma_update=0.05)
    assert cal["final_cv"] <= cal["initial_cv"]
    assert cal["load_balanced"] is True
    assert cal["final_bias_fp32"].dtype == np.float32
    cal_noctr = arch_init.simulate_noaux_tc_bias_warm_cal(g_scores, b_init, topk=3, n_steps=5, center_init=False)
    assert cal_noctr["final_bias_fp32"].shape == (16,)
    with pytest.raises(ValueError):
        arch_init.simulate_noaux_tc_bias_warm_cal(np.zeros((4,)), b_init)
    with pytest.raises(ValueError):
        arch_init.simulate_noaux_tc_bias_warm_cal(g_scores, b_init, topk=99)
    with pytest.raises(ValueError):
        arch_init.simulate_noaux_tc_bias_warm_cal(g_scores, np.zeros(4))


def test_arch_init_topk_escape_coactivation_and_roofline() -> None:
    scores = np.arange(16, dtype=np.float64)
    # Non-late keeps super expert even if low score; late layer drops forced SE reserve.
    r_early = arch_init.select_hybrid_topk_experts(scores, 4, outlier_expert_ids=(15,), super_expert_ids=(0,), is_late_layer=False)
    assert 15 not in r_early["selected_expert_ids"]
    assert 0 in r_early["selected_expert_ids"]
    r_late = arch_init.select_hybrid_topk_experts(scores, 4, outlier_expert_ids=(15,), super_expert_ids=(0,), is_late_layer=True)
    assert 15 not in r_late["selected_expert_ids"]
    assert 0 not in r_late["selected_expert_ids"]
    assert r_late["kept_super_experts"] == []
    with pytest.raises(ValueError):
        arch_init.select_hybrid_topk_experts(scores, 20)
    with pytest.raises(ValueError):
        arch_init.select_hybrid_topk_experts(np.arange(4, dtype=np.float64), 4, outlier_expert_ids=(0, 1))

    # L36 E370-class escape audit: shifting b2_base 119 -> 120 clears escapes.
    ue = np.full((8, 4, 16), 120, dtype=np.int32)
    rep_ok = arch_init.audit_b2_14s2_escapes(ue, layer_idx=36, b2_base=119)
    assert rep_ok.passes_gate is True
    assert rep_ok.escape_count == 0
    assert rep_ok.recommended_pack_format == "B2_14S2"
    ue_bad = ue.copy()
    ue_bad[3, :, :] = 123  # Single outlier expert accounts for 100% of escapes
    rep_bad = arch_init.audit_b2_14s2_escapes(ue_bad, layer_idx=36, b2_base=119)
    assert rep_bad.passes_gate is False
    assert rep_bad.dominant_expert_id == 3
    assert math.isclose(rep_bad.dominant_expert_share, 1.0)
    assert rep_bad.recommended_b2_base == 120
    assert rep_bad.recommended_pack_format == "B2_14S2"
    with pytest.raises(ValueError):
        arch_init.audit_b2_14s2_escapes(np.zeros((2, 2), dtype=np.int32), layer_idx=0)

    # Expert Coactivation loss + central FD gradient verification.
    rng = np.random.default_rng(11)
    z = rng.normal(0.0, 0.7, size=(4, 6))
    a_raw = rng.uniform(0.0, 1.0, size=(6, 6))
    aff = 0.5 * (a_raw + a_raw.T)
    fd = losses.central_fd_check(lambda x: arch_init.expert_coactivation_loss_and_grad(x, aff, temperature=0.9), z)
    assert fd["passed"], fd
    with pytest.raises(ValueError):
        arch_init.expert_coactivation_loss_and_grad(z, aff, temperature=0.0)
    with pytest.raises(ValueError):
        arch_init.expert_coactivation_loss_and_grad(z, np.zeros((2, 2)))

    # DSV41HiddenCorrection checks.
    arch_init.validate_hidden_correction_config({"swiglu_limit": 10.0, "has_vl_bias": False})
    with pytest.raises(ValueError, match="swiglu_limit=10.0"):
        arch_init.validate_hidden_correction_config({"swiglu_limit": 0.0})
    with pytest.raises(ValueError, match="has_vl_bias"):
        arch_init.validate_hidden_correction_config({"swiglu_limit": 10.0, "has_vl_bias": True, "bias_vl_norm": 0.0})
    with pytest.raises(ValueError, match="dead dfly2.py:346"):
        arch_init.validate_hidden_correction_config({"swiglu_limit": 10.0, "use_dead_bias_vl_attr": True})

    # Roofline proves 4L x 80E beats 5L x 64E on 25/25 (B, W) points!
    grid = arch_init.compute_arch_grid_comparison()
    assert grid["n_points"] == 25
    assert grid["arch_4l80e_beats_5l64e"] == 25
    assert grid["b1_w16_ms"]["3l128e_moue1_k2p1"] < grid["b1_w16_ms"]["3l128e"]

    be = arch_init.audit_dspark_vs_dfly2_breakeven(verify_ms=20.0, dspark_draft_ms=2.0, dfly2_draft_ms=4.0)
    assert math.isclose(be["min_tau_ratio"], 24.0 / 22.0)
    with pytest.raises(ValueError):
        arch_init.audit_dspark_vs_dfly2_breakeven(verify_ms=0.0, dspark_draft_ms=1.0, dfly2_draft_ms=1.0)


# ---------------------------------------------------------------------------
# UP5-P8: losses.py (All 9/9 FD-verified + estimators + hard bans)
# ---------------------------------------------------------------------------


def test_all_9_losses_pass_strict_central_fd_on_markov_seq() -> None:
    rng = np.random.default_rng(2026)
    p, y, z = losses.build_dependent_markov_seq(rng, d_slots=6, vocab=12)
    fixed_w = losses.dpal_survival_weights_fp32(p, z, rho=0.75)

    # Top-K subset for offline TV_upper / FKL_bucket checks.
    k_top = 5
    top_ids = np.argsort(-p, axis=1)[:, :k_top]
    p_top = np.take_along_axis(p, top_ids, axis=1)
    p_tail = 1.0 - np.sum(p_top, axis=1)

    checks = {
        "1_dpal": lambda x: losses.dpal_loss_and_grad(x, p, rho=0.75, fixed_weights_fp32=fixed_w)[:2],
        "2_tvp": lambda x: losses.tvp_loss_and_grad(x, p, beta=0.8),
        "3_sunbv": lambda x: losses.sunbv_loss_and_grad(x, p, y),
        "4_monobv": lambda x: losses.monobv_loss_and_grad(x, p, y),
        "5_real": lambda x: losses.real_loss_and_grad(x, p, y),
        "6_edr": lambda x: losses.edr_loss_and_grad(x, p),
        "7_bv_specopd": lambda x: losses.bv_specopd_loss_and_grad(x, p, y, w_bv=0.5, w_real=0.4, w_vat=0.1),
        "8_mdraft_rkl": lambda x: losses.mdraft_rkl_loss_and_grad(x, p, clip_c=4.0, high_entropy_threshold=1.5, fkl_weight_on_high_entropy=0.5),
        "9_tv_upper": lambda x: losses.tv_upper_loss_and_grad(x, p_top, top_ids, p_tail),
        "10_vat_kl": lambda x: losses.vat_kl_loss_and_grad(x, p),
        "11_fkl_bucket": lambda x: losses.fkl_bucket_loss_and_grad(x, p_top, top_ids, p_tail),
    }
    for name, fn in checks.items():
        res = losses.central_fd_check(fn, z, h=6e-6, rel_tol=1e-5, abs_tol=1e-7)
        assert res["passed"], f"{name} failed FD check: {res}"

    # Unclipped MDraft RKL check too.
    res_unclip = losses.central_fd_check(lambda x: losses.mdraft_rkl_loss_and_grad(x, p), z, h=6e-6)
    assert res_unclip["passed"], res_unclip


def test_losses_numerical_invariants_and_hard_bans() -> None:
    dpal_audit = losses.bf16_dpal_dropped_slots(d_slots=31, rho=0.75)
    assert dpal_audit["slots_dropped_bf16"] > 0
    assert dpal_audit["slots_dropped_fp32"] == 0

    # Non-accumulating vs buggy stateful clamp divergence.
    ell = np.array([-90.0, 10.0, 5.0])
    na = losses.non_accumulating_clamp(ell, lo=-80.0, hi=40.0)
    bug = losses.recursive_clamp_buggy_ref(ell, lo=-80.0, hi=40.0)
    assert na[0] == -80.0 and na[-1] == -75.0
    assert bug[-1] > na[-1]

    # Exact 3-step separation between SunBV and token optima.
    sep = losses.exact_3step_bv_vs_tok_separation()
    assert sep["sun_alg2_identity_diff"] < 1e-12
    assert sep["bv_opt_tau_bv"] > sep["tok_opt_tau_bv"]
    assert sep["tok_opt_tau_tok"] > sep["bv_opt_tau_tok"]

    # Estimators: Union+MIS-32 and static p-IS-32 unbiased TV.
    rng = np.random.default_rng(42)
    logits_p = rng.normal(0.0, 1.5, size=512)
    logits_q = logits_p + rng.normal(0.0, 0.3, size=512)
    p = losses.softmax(logits_p)
    q = losses.softmax(logits_q)
    um = losses.estimate_union_mis32(p, q, y_star=3, rng=rng, k_p=64, k_q=32, m_is=32)
    true_alpha = float(np.sum(np.minimum(p, q)))
    assert abs(um["alpha_tv"] - true_alpha) < 0.05
    with pytest.raises(ValueError):
        losses.estimate_union_mis32(p, q[:10], y_star=0, rng=rng)

    top_ids = np.argsort(-p)[:64]
    in_s = np.zeros(p.size, dtype=bool)
    in_s[top_ids] = True
    tail_ids = np.nonzero(~in_s)[0]
    p_tail = float(np.sum(p[tail_ids]))
    draws = rng.choice(tail_ids, size=1024, replace=True, p=p[tail_ids] / p_tail)
    pis = losses.estimate_static_pis32_tv(p[top_ids], p_tail, q[top_ids], p[draws], q[draws])
    assert abs(pis["alpha_tv"] - true_alpha) < 0.03
    with pytest.raises(ValueError):
        losses.estimate_static_pis32_tv(p[top_ids], -0.1, q[top_ids], p[draws], q[draws])
    with pytest.raises(ValueError):
        losses.estimate_static_pis32_tv(p[top_ids], p_tail, q[top_ids], np.zeros(0), np.zeros(0))

    # Hard prohibitions raise ValueError.
    with pytest.raises(ValueError, match="rho >= 0.75"):
        losses.dpal_survival_weights_fp32(np.array([[0.5, 0.5]]), np.zeros((1, 2)), rho=0.5)
    with pytest.raises(ValueError, match="TVP beta"):
        losses.tvp_loss_and_grad(np.zeros((1, 2)), np.array([[0.5, 0.5]]), beta=1.5)
    with pytest.raises(ValueError, match="bv_kind"):
        losses.bv_specopd_loss_and_grad(np.zeros((1, 2)), np.array([[0.5, 0.5]]), np.array([0]), bv_kind="bogus")
    with pytest.raises(ValueError, match="banned"):
        losses.edr_loss_and_grad(np.zeros((1, 2)), np.array([[0.5, 0.5]]), after_bv=True)
    with pytest.raises(ValueError, match="banned"):
        losses.compute_offline_bucketed_loss("bucketed_rkl", np.zeros((1, 4)), np.array([[0.5, 0.25]]), np.array([[0, 1]]), 0.25)
    with pytest.raises(ValueError, match="unsupported"):
        losses.compute_offline_bucketed_loss("mystery_loss", np.zeros((1, 4)), np.array([[0.5, 0.25]]), np.array([[0, 1]]), 0.25)
    with pytest.raises(ValueError, match="non-negative"):
        losses.tv_upper_loss_and_grad(np.zeros((1, 4)), np.array([[0.5, 0.25]]), np.array([[0, 1]]), -0.1)
    # Valid offline dispatch routes.
    lv, lg = losses.compute_offline_bucketed_loss(
        "fkl_bucket", np.zeros((1, 4)), np.array([[0.5, 0.25]]), np.array([[0, 1]]), 0.25
    )
    assert math.isfinite(lv) and lg.shape == (1, 4)
    tv_v, tv_g = losses.compute_offline_bucketed_loss(
        "tv_upper", np.zeros((1, 4)), np.array([[0.5, 0.25]]), np.array([[0, 1]]), 0.25
    )
    assert math.isfinite(tv_v) and tv_g.shape == (1, 4)
    # Pipeline validator.
    losses.validate_loss_pipeline(["dpal", "sunbv", "bv_specopd"], offline_static=False)
    with pytest.raises(ValueError, match="Banned offline"):
        losses.validate_loss_pipeline(["bucketed_e2e_tv"], offline_static=True)
    with pytest.raises(ValueError, match="Sequential"):
        losses.validate_loss_pipeline(["sunbv", "edr"], offline_static=False)
    losses.dscout_base_logit_check("z_base")
    with pytest.raises(ValueError, match="z_base"):
        losses.dscout_base_logit_check("z_final")

    # OPD monitors (short and long sequences).
    m_long = losses.opd_monitors(np.tile(p[:16], (20, 1)), np.tile(q[:16], (20, 1)), np.array([1, 2, 3, 4, 1, 2, 3, 4]))
    assert 0.0 < m_long["ngram_repeat_rate"] < 1.0
    m_short = losses.opd_monitors(np.tile(p[:16], (4, 1)), np.tile(q[:16], (4, 1)), np.array([1, 2]))
    assert m_short["ngram_repeat_rate"] == 0.0


# ---------------------------------------------------------------------------
# UP5-P9: qat_and_traces.py
# ---------------------------------------------------------------------------


def test_qat_fake_quant_quasar_qah_and_traces() -> None:
    # UE8M0 upper clamp & unified bits=8 floor (1e-4 / 448 -> sc_u8 = 105).
    assert int(qat_and_traces.compute_ue8m0_scale_exp(np.array([0.0]), bits=8)[0]) == 105
    with np.errstate(over="ignore"):
        sc_hi = qat_and_traces.compute_ue8m0_scale_exp(np.array([np.inf], dtype=np.float32), bits=8, clamp_upper=True)
        sc_unclamped = qat_and_traces.compute_ue8m0_scale_exp(np.array([np.inf], dtype=np.float32), bits=8, clamp_upper=False)
    assert int(sc_hi[0]) == 254
    assert int(sc_unclamped[0]) == 255
    with pytest.raises(ValueError):
        qat_and_traces.compute_ue8m0_scale_exp(np.array([1.0]), bits=5)

    # E4M3FN sign(-0)=+0 & preserve_negzero branch.
    z_neg = np.array([-0.0])
    assert not math.copysign(1.0, float(qat_and_traces.fp32_to_e4m3fn_rne(z_neg, preserve_negzero=False)[0])) < 0
    assert math.copysign(1.0, float(qat_and_traces.fp32_to_e4m3fn_rne(z_neg, preserve_negzero=True)[0])) < 0
    e2 = qat_and_traces.fp32_to_e2m1_rne(np.array([0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -6.0]))
    assert np.allclose(e2, [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -6.0])

    # 2D MXFP8 (padded non-multiple-of-32), Aff8 g64, W4A16 W13, W4A8 W2.
    rng = np.random.default_rng(19)
    w_odd = rng.normal(0.0, 0.05, size=(37, 41))
    assert qat_and_traces.fake_quant_2d_mxfp8(w_odd).shape == (37, 41)
    with pytest.raises(ValueError):
        qat_and_traces.fake_quant_2d_mxfp8(np.zeros((4,)))
    w_64 = rng.normal(0.0, 0.05, size=(16, 64))
    assert qat_and_traces.fake_quant_aff8_g64(w_64).shape == (16, 64)
    with pytest.raises(ValueError):
        qat_and_traces.fake_quant_aff8_g64(w_odd)
    x_act = rng.normal(0.0, 0.2, size=(4, 64))
    assert qat_and_traces.fake_quant_act_e4m3fn(x_act, group_size=32).shape == (4, 64)
    with pytest.raises(ValueError):
        qat_and_traces.fake_quant_act_e4m3fn(np.zeros((4, 30)), group_size=32)
    y13 = qat_and_traces.fake_quant_w4a16_w13(x_act, w_64)
    y2 = qat_and_traces.fake_quant_w4a8_w2(x_act, w_64)
    assert y13.shape == (4, 16) and y2.shape == (4, 16)
    with pytest.raises(ValueError):
        qat_and_traces.fake_quant_w4a16_w13(x_act, w_odd)

    # Quant manifest (33 + 3 + 1 = 37) + mutual exclusion guard.
    m1 = qat_and_traces.build_dfly2_quant_manifest("wave1_aff8_g64", use_e_lowrank=False)
    m2 = qat_and_traces.build_dfly2_quant_manifest("wave2_mxfp8", use_e_lowrank=True)
    assert m1["total_dense_matrices"] == 37 and m2["n_dense_2d_mxfp8_or_aff8"] == 33
    with pytest.raises(ValueError):
        qat_and_traces.build_dfly2_quant_manifest("bad_mode")
    with pytest.raises(ValueError, match="cannot both stack"):
        qat_and_traces.build_dfly2_quant_manifest("wave1_aff8_g64", use_e_lowrank=True)

    # Constrained QUASAR Alg. 6 strictly inside {119..122} -> 0.000% escapes.
    wg = rng.normal(0.0, 0.03, size=(128, 32))
    sal = rng.uniform(0.1, 2.0, size=(128, 32))
    q6 = qat_and_traces.quasar_alg6_b2_reconstruct(wg, sal, b2_base=119, strict_b2=True)
    assert q6["escape_pct"] == 0.0
    assert np.all((q6["exponents"] >= 119) & (q6["exponents"] <= 122))
    assert q6["wsqnr_db"] > 0.0
    q6_free = qat_and_traces.quasar_alg6_b2_reconstruct(wg, sal, b2_base=119, strict_b2=False)
    assert q6_free["q_weights"].shape == wg.shape
    with pytest.raises(ValueError):
        qat_and_traces.quasar_alg6_b2_reconstruct(wg[:, :16], sal[:, :16])

    # QUASAR Alg. 2 Aff8 fallback.
    q2 = qat_and_traces.quasar_alg2_aff8_reconstruct(w_64, np.abs(w_64) + 0.01)
    assert q2["wsqnr_db"] > 30.0
    with pytest.raises(ValueError):
        qat_and_traces.quasar_alg2_aff8_reconstruct(w_odd, np.ones_like(w_odd))

    # Stage-4 soft-logit QAH (bans hard CE) + CAGE STE double-counting guard.
    p_d = losses.softmax(rng.normal(0.0, 1.0, size=(3, 8)))
    p_t = losses.softmax(rng.normal(0.0, 1.0, size=(3, 8)))
    z_q = rng.normal(0.0, 1.0, size=(3, 8))
    qah_fd = losses.central_fd_check(lambda x: qat_and_traces.compute_stage4_qah_loss_and_grad(x, p_d, p_t, 0.5), z_q)
    assert qah_fd["passed"], qah_fd
    with pytest.raises(ValueError, match="Hard-label CE QAT is banned"):
        qat_and_traces.compute_stage4_qah_loss_and_grad(z_q, p_d, p_t, loss_type="hard_ce")
    with pytest.raises(ValueError):
        qat_and_traces.compute_stage4_qah_loss_and_grad(z_q, p_d, p_t, blend_alpha=1.2)
    g_raw = np.array([10.0, 10.0])
    g_q = qat_and_traces.cage_ste_grad(g_raw, np.array([1.0, 4.0]), quasar_enabled=True, grad_norm_cap=1.0)
    g_nq = qat_and_traces.cage_ste_grad(g_raw, np.array([1.0, 4.0]), quasar_enabled=False, grad_norm_cap=100.0)
    assert math.isclose(float(np.linalg.norm(g_q)), 1.0, rel_tol=1e-9)
    assert float(np.linalg.norm(g_nq)) < float(np.linalg.norm(g_raw))

    # 32K pack balance (ensures no_think_code is NOT misclassified as <think>!).
    qat_and_traces.validate_32k_pack_balance({"think_math": 58, "no_think_code": 42})
    qat_and_traces.validate_32k_pack_balance({"think_math": 58, "nothink_json": 22, "non-think_chat": 20})
    with pytest.raises(ValueError, match="exceeds 0.600 cap"):
        qat_and_traces.validate_32k_pack_balance({"think_math": 8151, "no_think_code": 1849})
    with pytest.raises(ValueError):
        qat_and_traces.validate_32k_pack_balance({})

    # Trace serialization / deserialization & tamper checks.
    logits = rng.normal(0.0, 2.0, size=256)
    rec = qat_and_traces.make_trace_from_logits(logits, rng, k_top=128, n_pis=32)
    blob = qat_and_traces.serialize_trace_record(rec)
    rec_rt = qat_and_traces.deserialize_and_validate_trace_record(blob)
    assert np.array_equal(rec_rt.top_ids, rec.top_ids)
    assert np.array_equal(rec_rt.pis_ids, rec.pis_ids)
    rec_notail = qat_and_traces.make_trace_from_logits(logits[:16], rng, k_top=32, n_pis=8)
    assert rec_notail.pis_ids.size == 0
    rec_nopis = qat_and_traces.make_trace_from_logits(logits, rng, k_top=128, n_pis=0)
    assert rec_nopis.pis_ids.size == 0
    # Corruption / validation error paths.
    with pytest.raises(ValueError, match="truncated"):
        qat_and_traces.deserialize_and_validate_trace_record(blob[:8])
    with pytest.raises(ValueError, match="magic"):
        qat_and_traces.deserialize_and_validate_trace_record(b"BADMAGIC" + blob[8:])
    with pytest.raises(ValueError, match="length mismatch"):
        qat_and_traces.deserialize_and_validate_trace_record(blob[:-4])
    with pytest.raises(ValueError, match="SHA-256"):
        qat_and_traces.deserialize_and_validate_trace_record(blob[:-1] + bytes([blob[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="disjoint"):
        bad_pis = qat_and_traces.TraceRecord(
            rec.top_ids, rec.top_log_probs, rec.lse_fp32, rec.log_p_tail_fp32, rec.top_ids[:2], rec.top_log_probs[:2]
        )
        qat_and_traces.serialize_trace_record(bad_pis)
    with pytest.raises(ValueError, match="duplicate"):
        dup = rec.top_ids.copy()
        dup[1] = dup[0]
        qat_and_traces.serialize_trace_record(
            qat_and_traces.TraceRecord(dup, rec.top_log_probs, rec.lse_fp32, rec.log_p_tail_fp32, rec.pis_ids, rec.pis_log_probs)
        )
    with pytest.raises(ValueError, match="descending"):
        qat_and_traces.serialize_trace_record(
            qat_and_traces.TraceRecord(
                rec.top_ids, rec.top_log_probs[::-1], rec.lse_fp32, rec.log_p_tail_fp32, rec.pis_ids, rec.pis_log_probs
            )
        )
    with pytest.raises(ValueError, match="normalize"):
        qat_and_traces.serialize_trace_record(
            qat_and_traces.TraceRecord(
                rec.top_ids, rec.top_log_probs - 5.0, rec.lse_fp32, rec.log_p_tail_fp32, rec.pis_ids, rec.pis_log_probs
            )
        )
    with pytest.raises(ValueError, match="VOCAB_SIZE"):
        oob = rec.top_ids.copy()
        oob[0] = configs.VOCAB_SIZE + 10
        qat_and_traces.serialize_trace_record(
            qat_and_traces.TraceRecord(oob, rec.top_log_probs, rec.lse_fp32, rec.log_p_tail_fp32, rec.pis_ids, rec.pis_log_probs)
        )
    with pytest.raises(ValueError, match="finite"):
        qat_and_traces.serialize_trace_record(
            qat_and_traces.TraceRecord(rec.top_ids, rec.top_log_probs, float("nan"), rec.log_p_tail_fp32, rec.pis_ids, rec.pis_log_probs)
        )
    shard = qat_and_traces.estimate_trace_shard_bytes(100_000_000, anchors_stride=16, k_top=128, n_pis=32)
    assert 340.0 < shard["base_k128_gb"] < 346.0
    assert shard["total_with_pis32_gb"] > shard["base_k128_gb"]


# ---------------------------------------------------------------------------
# UP5-P10: corpus_decontam.py + launch_{preflight,colab,b200}.py
# ---------------------------------------------------------------------------


def test_corpus_sampler_and_4_layer_decontamination() -> None:
    tot = corpus_decontam.estimate_dfly_sft_up5_tokens(64_000.0, 20_000.0)
    assert 17.5e9 < tot < 17.65e9
    r_55 = corpus_decontam.compute_no_think_oversample_ratio(0.8151, 0.55)
    r_60 = corpus_decontam.compute_no_think_oversample_ratio(0.8151, 0.60)
    assert 2.93 < r_60 < 2.95 and 3.59 < r_55 < 3.62
    with pytest.raises(ValueError):
        corpus_decontam.compute_no_think_oversample_ratio(1.0, 0.55)

    recs = [
        corpus_decontam.CorpusRecord(f"t{i}", "math_think", "think reasoning", 1000, True, expert_bucket=i % 2)
        for i in range(8)
    ] + [
        corpus_decontam.CorpusRecord(f"n{i}", "code", "direct answer", 250, False, expert_bucket=2)
        for i in range(8)
    ]
    sampled = corpus_decontam.sample_domain_balanced_anchors(recs, total_anchors=400, seed=13)
    assert sampled["in_band"] is True
    assert 0.55 <= sampled["final_think_token_frac"] <= 0.60
    with pytest.raises(ValueError):
        corpus_decontam.sample_domain_balanced_anchors([], 10)
    with pytest.raises(ValueError):
        corpus_decontam.sample_domain_balanced_anchors(recs[:4], 10)
    with pytest.raises(ValueError):
        corpus_decontam.sample_domain_balanced_anchors(recs, 10, target_think_low=0.8, target_think_high=0.5)
    with pytest.raises(ValueError):
        corpus_decontam.sample_domain_balanced_anchors(recs, 10, max_ebss_weight=0.5)

    # Boilerplate allowlist checks.
    assert corpus_decontam.is_boilerplate_ngram(
        corpus_decontam.tokenize_simple('{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}')
    )
    assert corpus_decontam.is_boilerplate_ngram(
        corpus_decontam.tokenize_simple("import pytest from pathlib import Path assert True")
    )
    assert corpus_decontam.is_boilerplate_ngram(
        corpus_decontam.tokenize_simple("def foo ( x ) : return x")
    )
    assert not corpus_decontam.is_boilerplate_ngram(
        corpus_decontam.tokenize_simple("unique algorithmic riddle about crossing rivers with wolves and cabbages at twilight")
    )

    # 4-layer decontaminator catching every layer + keeping clean boilerplate doc.
    # 576 = 12 * stride_tokens (48), so the final chunk starts cleanly on tr_long_tail past token 512.
    long_filler = " ".join(f"filler{i}" for i in range(576))
    ev_exact = corpus_decontam.CorpusRecord("e1", "eval", "Exact evaluation problem alpha beta gamma", 10, False)
    ev_ng = corpus_decontam.CorpusRecord(
        "e2",
        "eval",
        "unique algorithmic riddle about crossing rivers with wolves and cabbages under bright silver stars tonight peacefully",
        20,
        False,
    )
    ev_num = corpus_decontam.CorpusRecord("e3", "eval", "Alice bought 17 apples and 23 pears for 99 dollars", 10, False)
    # 15 tokens each (below ngram_n=16) differing only at final word -> 10/12 = 0.833 5-shingle Jaccard!
    ev_lsh_toks = [f"tok{i}" for i in range(15)]
    ev_lsh = corpus_decontam.CorpusRecord("e4", "eval", " ".join(ev_lsh_toks), 15, False)
    tr_lsh_toks = [*ev_lsh_toks[:-1], "variant"]
    # 60 unique tokens split into 6 blocks of 10, reordered past token 512:
    # breaks all 16-grams (L2) and drops 5-shingle Jaccard < 0.55 (L3),
    # while unigram+bigram chunk embedding cosine stays > 0.95 (L4c!).
    needle_blocks = [[f"ndl{b}_{k}" for k in range(10)] for b in range(6)]
    ev_long_tail = " ".join(tok for blk in needle_blocks for tok in blk)
    tr_long_tail = " ".join(tok for b in (5, 3, 1, 4, 0, 2) for tok in needle_blocks[b])
    ev_long = corpus_decontam.CorpusRecord("e5", "eval", ev_long_tail, 60, False)

    tr_records = [
        corpus_decontam.CorpusRecord("tr_sha", "math", "  exact evaluation problem ALPHA beta gamma  ", 10, False),
        corpus_decontam.CorpusRecord("tr_lcb", "lcb_code", "future contest problem", 10, False, release_date="2026-12-01"),
        corpus_decontam.CorpusRecord(
            "tr_ng",
            "math",
            "prefix unique algorithmic riddle about crossing rivers with wolves and cabbages under bright silver stars tonight peacefully suffix",
            22,
            False,
        ),
        corpus_decontam.CorpusRecord("tr_lsh", "misc", " ".join(tr_lsh_toks), 15, False),
        corpus_decontam.CorpusRecord("tr_num", "math", "Alice bought 42 apples and 81 pears for 15 dollars", 10, False),
        corpus_decontam.CorpusRecord("tr_long", "long", long_filler + " " + tr_long_tail, 660, False),
        corpus_decontam.CorpusRecord(
            "tr_clean",
            "code",
            "distinct clean solution implementing a balanced red black tree insertion routine in python",
            15,
            False,
        ),
    ]
    res = corpus_decontam.decontaminate_corpus(
        tr_records,
        [ev_exact, ev_ng, ev_num, ev_lsh, ev_long],
        lcb_cutoff_date="2025-06-01",
        ngram_n=16,
        embed_cosine_threshold=0.90,
        chunk_tokens=64,
        stride_tokens=48,
    )
    assert "tr_sha" in res["dropped"]["layer1_sha256"]
    assert "tr_lcb" in res["dropped"]["layer4_lcb_date_cutoff"]
    assert "tr_ng" in res["dropped"]["layer2_ngram16"]
    assert "tr_lsh" in res["dropped"]["layer3_minhash_lsh"]
    assert "tr_num" in res["dropped"]["layer4_template_num"]
    assert "tr_long" in res["dropped"]["layer4_chunk_embed"]
    assert [r.record_id for r in res["clean_records"]] == ["tr_clean"]

    assert corpus_decontam.compute_minhash_signature([], n_perm=8) == (0,) * 8
    assert len(corpus_decontam.lsh_bands((1,) * 16, n_bands=4)) == 4
    with pytest.raises(ValueError):
        corpus_decontam.lsh_bands((1,) * 15, n_bands=4)
    assert corpus_decontam.chunked_max_cosine("", []) == 0.0
    assert math.isclose(corpus_decontam.check_cu_hours(600.0, 9.5), 600.0 / 9.5)
    assert corpus_decontam.check_log_ratio_finite(1.0) is True
    with pytest.raises(ValueError):
        corpus_decontam.check_cu_hours(-1.0)


def test_launch_preflight_planners_hard_hold_and_clis(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Ensure zero GPU modules imported.
    launch_preflight.assert_zero_gpu_modules_loaded()
    for mod in launch_preflight.GPU_MODULE_NAMES:
        assert mod not in sys.modules

    # Colab A1-Hybrid planner checks.
    plan_c = launch_preflight.plan_colab_a1_hybrid(batch_size=16, anchors=128, cu_balance=600.0)
    assert plan_c["est_vram_gib"] <= launch_preflight.COLAB_USABLE_VRAM_GIB
    assert plan_c["chunk_ns5"] == 16
    assert 63.0 < plan_c["est_hours"] < 63.3
    assert launch_preflight.plan_colab_a1_hybrid(batch_size=24, anchors=128)["est_vram_gib"] <= 95.59
    assert launch_preflight.plan_colab_a1_hybrid(batch_size=32, anchors=64)["est_vram_gib"] <= 95.59
    with pytest.raises(ValueError, match="A1-Fused is OVERTURNED"):
        launch_preflight.plan_colab_a1_hybrid(mode="a1_fused")
    with pytest.raises(ValueError, match="chunk=16"):
        launch_preflight.plan_colab_a1_hybrid(chunk_ns5=8)
    with pytest.raises(ValueError, match="overflows Colab NVMe"):
        launch_preflight.plan_colab_a1_hybrid(use_r2_streaming=False)
    with pytest.raises(ValueError, match="r2://"):
        launch_preflight.plan_colab_a1_hybrid(r2_uri="s3://wrong")
    with pytest.raises(ValueError, match="freezes updates"):
        launch_preflight.plan_colab_a1_hybrid(has_fp32_master=False, lr=1e-6)
    with pytest.raises(ValueError, match="usable Colab VRAM"):
        launch_preflight.plan_colab_a1_hybrid(batch_size=128, anchors=128)

    # 8x B200 planner checks.
    plan_b = launch_preflight.plan_b200_regen_and_qat(option="option3_hybrid")
    assert plan_b["standalone_kv_gib"] == 837.0
    assert plan_b["home_weight_upload_gb"] == 0.0
    assert plan_b["needs_custom_affine_gs64_kernel"] is False
    plan_aff = launch_preflight.plan_b200_regen_and_qat(quant_format="oq4e_affine_gs64", option="option1_full_regen")
    assert plan_aff["needs_custom_affine_gs64_kernel"] is True
    assert plan_aff["effective_regen_tps"] <= 63_400.0
    with pytest.raises(ValueError, match="OOM"):
        launch_preflight.plan_b200_regen_and_qat(colocate_bf16_dequant=True)
    with pytest.raises(ValueError, match="quant_format"):
        launch_preflight.plan_b200_regen_and_qat(quant_format="int2")
    with pytest.raises(ValueError, match="regen option"):
        launch_preflight.plan_b200_regen_and_qat(option="bogus")
    with pytest.raises(ValueError, match="token counts"):
        launch_preflight.plan_b200_regen_and_qat(regen_tps=0.0)
    with pytest.raises(ValueError, match="cu_balance"):
        launch_preflight.plan_colab_a1_hybrid(cu_balance=-10.0)
    with pytest.raises(ValueError, match="unsupported Colab mode"):
        launch_preflight.plan_colab_a1_hybrid(mode="bogus")

    # Reject forbidden GPU module loaded in sys.modules (simulated).
    sys.modules["torch"] = object()  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="forbidden GPU framework"):
            launch_preflight.assert_zero_gpu_modules_loaded()
    finally:
        sys.modules.pop("torch", None)

    # Hard-hold guard: dry-run passes; live dispatch fails closed on every missing condition.
    dry = launch_preflight.dispatch_with_hold_guard(plan_c, confirm_model_id=None, execute_live=False)
    assert dry["dispatched"] is False and dry["gate"]["mode"] == "dry_run"
    with pytest.raises(RuntimeError, match="Missing required --confirm-sparrow-tab36-winner"):
        launch_preflight.assert_sparrow_tab36_winner_unlocked(None, execute_live=True)
    with pytest.raises(RuntimeError, match="Missing signed"):
        launch_preflight.assert_sparrow_tab36_winner_unlocked("sparrow-v1", execute_live=True)

    manifest_file = tmp_path / "winner.json"
    manifest_data = {
        "status": launch_preflight.UNLOCKED_STATUS,
        "model_id": "sparrow-tab36-win",
        "checkpoint_sha256": "a" * 64,
        "preflight_b200_pilot_passed": True,
        "r2_streaming_enabled": True,
        "quant_format": "mxfp4_mxfp8",
    }
    raw = json.dumps(manifest_data).encode("utf-8")
    manifest_file.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    with pytest.raises(RuntimeError, match="UP5_LAUNCH_UNLOCK_SHA256"):
        launch_preflight.assert_sparrow_tab36_winner_unlocked(
            "sparrow-tab36-win", execute_live=True, manifest_path=manifest_file, env={}
        )
    with pytest.raises(RuntimeError, match="model_id"):
        launch_preflight.assert_sparrow_tab36_winner_unlocked(
            "wrong-id", execute_live=True, manifest_path=manifest_file, env={"UP5_LAUNCH_UNLOCK_SHA256": sha}
        )
    # Test remaining fail-closed manifest field checks.
    for field_name, bad_val, err_pat in (
        ("status", "READY_FOR_SPARROW_TAB36_WINNER", "Manifest status"),
        ("checkpoint_sha256", "not-a-sha", "checkpoint_sha256"),
        ("preflight_b200_pilot_passed", False, "preflight_b200_pilot_passed"),
        ("r2_streaming_enabled", False, "r2_streaming_enabled"),
        ("quant_format", "bad_fmt", "Invalid quant_format"),
    ):
        bad_raw = json.dumps({**manifest_data, field_name: bad_val}).encode("utf-8")
        bad_path = tmp_path / f"bad_{field_name}.json"
        bad_path.write_bytes(bad_raw)
        bad_sha = hashlib.sha256(bad_raw).hexdigest()
        with pytest.raises(RuntimeError, match=err_pat):
            launch_preflight.assert_sparrow_tab36_winner_unlocked(
                "sparrow-tab36-win",
                execute_live=True,
                manifest_path=bad_path,
                env={"UP5_LAUNCH_UNLOCK_SHA256": bad_sha},
            )
    # Valid unlock with injected mock dispatcher (no real GPU launch!).
    res_live = launch_preflight.dispatch_with_hold_guard(
        plan_c,
        confirm_model_id="sparrow-tab36-win",
        execute_live=True,
        manifest_path=manifest_file,
        env={"UP5_LAUNCH_UNLOCK_SHA256": sha},
        dispatcher=lambda _p, g: {"mock_ok": True, "model_id": g["model_id"]},
    )
    assert res_live["dispatched"] is True and res_live["receipt"]["mock_ok"] is True
    # Live unlock with no dispatcher fails closed with NotImplementedError.
    with pytest.raises(NotImplementedError, match="disabled in this offline CI build"):
        launch_preflight.dispatch_with_hold_guard(
            plan_c,
            confirm_model_id="sparrow-tab36-win",
            execute_live=True,
            manifest_path=manifest_file,
            env={"UP5_LAUNCH_UNLOCK_SHA256": sha},
        )

    # All 3 CLI entrypoints default to --dry-run (exit 0) and block --execute-live (exit 2).
    assert launch_colab.main([]) == 0
    assert '"dispatched": false' in capsys.readouterr().out
    assert launch_colab.main(["--execute-live"]) == 2
    assert "HARD_HOLD" in capsys.readouterr().err

    assert launch_b200.main([]) == 0
    assert '"dispatched": false' in capsys.readouterr().out
    assert launch_b200.main(["--execute-live"]) == 2
    assert "HARD_HOLD" in capsys.readouterr().err

    assert launch_preflight.main(["--target", "colab"]) == 0
    assert '"dispatched": false' in capsys.readouterr().out
    assert launch_preflight.main(["--target", "b200"]) == 0
    assert '"dispatched": false' in capsys.readouterr().out
    assert launch_preflight.main(["--execute-live"]) == 2
    assert "HARD_HOLD" in capsys.readouterr().err
