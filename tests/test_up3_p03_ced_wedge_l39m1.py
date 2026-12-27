"""Pure-CPU CI tests for UP3-P3:
Default-on clamped L >= 2 exact_wedge CED + post-attention L39 M_q = 1 +
L20..L38 split + c4_base_w2 / kP3FlagForceNaxNoMr4 wiring + scheduler snapshot guard.

Zero macOS .so or MLX imports; runs cleanly with --noconftest on every CI runner.
"""

from __future__ import annotations

import ast
import importlib.util
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _load_v41_config_module():
    path = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "config.py"
    spec = importlib.util.spec_from_file_location("_up3_p03_v41_config", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_scheduler_ced_helpers():
    """Extract and load pure-Python CED helper functions from omlx/scheduler.py (no MLX import!)."""
    src_path = REPO_ROOT / "omlx" / "scheduler.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path))
    wanted = {"_takes_ced_snapshot_guard", "_has_legacy_ced_full_snapshot_boundary"}
    funcs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {f.name for f in funcs} == wanted
    mod_src = (
        "from __future__ import annotations\n"
        "import inspect\n"
        "from typing import Any\n\n"
        + "\n\n".join(ast.get_source_segment(source, f) or ast.unparse(f) for f in funcs)
        + "\n"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        helper_path = Path(tmpdir) / "_up3_p03_sched_helpers.py"
        helper_path.write_text(mod_src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("_up3_p03_sched_helpers", helper_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod._takes_ced_snapshot_guard, mod._has_legacy_ced_full_snapshot_boundary


def _make_v41_40l_config(cfg_mod):
    ratios = (0, 0) + (2,) * 18 + (1,) * 20
    return cfg_mod.ModelConfig(
        n_layers=40,
        window_size=128,
        compress_ratios=ratios,
        kv_source_layers=(2, 8, 14, 20),
        index_source_layers=(2, 8, 14, 20, 24, 28, 32, 36),
        candidate_source_layer=20,
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(1024, 1024),
    )


def test_default_on_exact_wedge_and_non_ced_safe_fallback():
    cfg_mod = _load_v41_config_module()
    cfg = _make_v41_40l_config(cfg_mod)
    assert cfg.lossless_ced_prefill is True
    assert cfg.ced_tail_mode == "exact_wedge"
    assert cfg.ced_exact_tail_tokens() == 2541

    # Non-CED tiny layout (odd n_layers=3) degrades safely without crashing validate()
    tiny = cfg_mod.ModelConfig(
        n_layers=3,
        window_size=4,
        compress_ratios=(0, 0, 0),
        kv_source_layers=(),
        index_source_layers=(),
        candidate_source_layer=-1,
        engram_layer_ids=(),
        engram_num_embeddings=(),
    )
    tiny.validate()
    assert tiny.lossless_ced_prefill is False
    plan = tiny.resolve_lossless_ced_plan(
        start=0, chunk_len=8, skip_logits=False, last_token_only=True
    )
    assert plan["active"] is False
    assert plan["fallback_reason"] == "disabled"
    plan_req = tiny.resolve_lossless_ced_plan(
        start=0,
        chunk_len=8,
        skip_logits=False,
        last_token_only=True,
        kwargs={"lossless_ced_prefill": True},
    )
    assert plan_req["active"] is False
    assert plan_req["fallback_reason"] == "unsupported_layout"


@pytest.mark.parametrize(
    "length,expected_kv_tl,expected_q_tl,expected_l39_kv",
    [
        (2, 40, 39, 2),
        (3, 60, 58, 3),
        (64, 1280, 1217, 64),
        (127, 2540, 2414, 127),
        (128, 2560, 2433, 128),
        (129, 2579, 2451, 128),
        (1024, 16868, 15845, 128),
        (2048, 25480, 23433, 128),
        (2541, 26690, 24150, 128),
        (2542, 26690, 24150, 128),
        (4096, 26690, 24150, 128),
        (8192, 26690, 24150, 128),
    ],
)
def test_clamped_exact_wedge_geometry_matrix(
    length: int, expected_kv_tl: int, expected_q_tl: int, expected_l39_kv: int
):
    cfg_mod = _load_v41_config_module()
    cfg = _make_v41_40l_config(cfg_mod)
    plan = cfg.resolve_lossless_ced_plan(
        start=0,
        chunk_len=length,
        skip_logits=False,
        last_token_only=True,
    )
    assert plan["active"] is True
    assert plan["mode"] == "exact_wedge"
    assert plan["l39_post_attn_m1"] is True
    assert plan["l20_39_active_token_layers"] == expected_kv_tl
    assert plan["l20_39_post_attn_token_layers"] == expected_q_tl
    assert plan["a_len"][39] == expected_l39_kv
    assert plan["q_len"][39] == 1
    for l_idx in range(20, 40):
        assert 0 <= plan["layer_starts"][l_idx] < length
        assert plan["a_len"][l_idx] >= min(length, 128)


def test_skip_logits_and_chunked_straddle_and_capture_tail():
    cfg_mod = _load_v41_config_module()
    cfg = _make_v41_40l_config(cfg_mod)

    # skip_logits=True drops L39 M_q to 0 (24,149 post-attn token-layers)
    skip_plan = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=True, last_token_only=True
    )
    assert skip_plan["active"] is True
    assert skip_plan["l20_39_active_token_layers"] == 26690
    assert skip_plan["l20_39_post_attn_token_layers"] == 24149
    assert skip_plan["q_len"][39] == 0
    assert skip_plan["a_len"][39] == 128

    # L=130, M=64 straddling chunks: [0,64), [64,128), [128,130)
    expected_ch = [(62, 0, 0), (64, 0, 62), (2, 1, 126)]
    for (s, m), exp in zip([(0, 64), (64, 64), (128, 2)], expected_ch):
        p = cfg.resolve_lossless_ced_plan(
            start=s,
            chunk_len=m,
            skip_logits=(s + m < 130),
            last_token_only=True,
            kwargs={"ced_total_prompt_len": 130},
        )
        assert p["active"] is True
        assert (p["a_len"][39], p["q_len"][39], p["prior_limit"][39]) == exp

    # L=4096, ced_capture_tail=2048 keeps 2048 rows at L39 pre-attn and drops to M_q=1 post-attn
    cap_plan = cfg.resolve_lossless_ced_plan(
        start=0,
        chunk_len=4096,
        skip_logits=False,
        last_token_only=True,
        kwargs={"ced_capture_tail": 2048},
    )
    assert cap_plan["active"] is True
    assert cap_plan["a_len"][39] == 2048
    assert cap_plan["q_len"][39] == 1
    assert cap_plan["l39_post_attn_m1"] is True


def test_unified_caller_safety_guards_and_legacy_ced_compat():
    cfg_mod = _load_v41_config_module()
    cfg = _make_v41_40l_config(cfg_mod)

    cases = [
        ({"chunk_len": 1}, "decode_step"),
        ({"skip_logits": False, "last_token_only": False}, "full_seq_logits"),
        ({"kwargs": {"next_prefill_tokens": 128}, "skip_logits": False}, "intermediate_logits_requested"),
        ({"kwargs": {"echo": True}}, "echo"),
        ({"kwargs": {"prompt_logprobs": 5}}, "prompt_logprobs"),
        ({"kwargs": {"return_hidden": True}}, "return_hidden"),
        ({"kwargs": {"return_final_hidden": True}}, "return_hidden"),
        ({"kwargs": {"capture_layer_ids": [37, 38, 39]}}, "capture_layer_ids"),
        ({"kwargs": {"drafter": object()}}, "drafter"),
        ({"kwargs": {"return_dspark_hidden": True}, "last_token_only": False}, "full_seq_dspark_hidden"),
        ({"kwargs": {"ced_forbid_skip_for_prefix_snapshot": True}}, "prefix_cache_snapshot"),
        ({"kwargs": {"prefix_cache_snapshot_pos": 510}}, "prefix_cache_snapshot"),
        ({"kwargs": {"ced_tail_mode": "exact_flat"}, "chunk_len": 2541}, "short_prompt"),
    ]
    for overrides, expected_reason in cases:
        params = dict(
            start=0,
            chunk_len=512,
            skip_logits=False,
            last_token_only=True,
        )
        params.update(overrides)
        plan = cfg.resolve_lossless_ced_plan(**params)
        assert plan["active"] is False, (overrides, plan)
        assert plan["fallback_reason"] == expected_reason, (overrides, plan)

    # Legacy window CED (e.g. test_deepseek_v41_ced.py tiny_ced(ced_prefill=True)) stays intact
    legacy_cfg = cfg_mod.ModelConfig(
        n_layers=6,
        window_size=4,
        compress_ratios=(0, 2, 2, 1, 1, 1),
        kv_source_layers=(1, 3),
        index_source_layers=(1, 3),
        candidate_source_layer=3,
        engram_layer_ids=(),
        engram_num_embeddings=(),
        ced_prefill=True,
    )
    legacy_plan = legacy_cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=6, skip_logits=True, last_token_only=True
    )
    assert legacy_plan["active"] is False
    assert legacy_plan["fallback_reason"] == "disabled"


def test_scheduler_prefix_snapshot_guard_wiring():
    takes_guard, has_legacy_snap = _load_scheduler_ced_helpers()

    def fn_exact(x, ced_forbid_skip_for_prefix_snapshot=False):
        return x

    def fn_kwargs(x, **kwargs):
        return x

    def fn_plain(x):
        return x

    assert takes_guard(fn_exact) is True
    assert takes_guard(fn_kwargs) is True
    assert takes_guard(fn_plain) is False

    # Disabled boundary -> False
    assert not has_legacy_snap(
        boundary_enabled=False, chunk_start=0, chunk_end=512, total_length=512, block_size=256
    )
    # Short L <= 2541 with block_size=256 -> True (boundary at 256 < 511!)
    assert has_legacy_snap(
        boundary_enabled=True, chunk_start=0, chunk_end=512, total_length=512, block_size=256
    )
    # Short L=1000 with tail_at=800 < 999 -> True!
    assert has_legacy_snap(
        boundary_enabled=True, chunk_start=0, chunk_end=1000, total_length=1000, block_size=8192, tail_at=800
    )
    # Short L=1000 with system_at=128 < 999 -> True!
    assert has_legacy_snap(
        boundary_enabled=True, chunk_start=0, chunk_end=1000, total_length=1000, block_size=8192, system_at=128
    )
    # Mid-prompt chunk with block_size=8192, total=16384 -> True!
    assert has_legacy_snap(
        boundary_enabled=True, chunk_start=0, chunk_end=8192, total_length=16384, block_size=8192
    )
    # Short L=1000 with block_size=8192 and no mid-prompt tail/system -> False (safe for exact_wedge!)
    assert not has_legacy_snap(
        boundary_enabled=True, chunk_start=0, chunk_end=1000, total_length=1000, block_size=8192
    )

    sched_src = (REPO_ROOT / "omlx" / "scheduler.py").read_text(encoding="utf-8")
    assert sched_src.count('_has_legacy_ced_full_snapshot_boundary(') >= 2
    assert 'model_kwargs["ced_forbid_skip_for_prefix_snapshot"] = True' in sched_src
    assert 'chunk_kwargs["ced_forbid_skip_for_prefix_snapshot"] = True' in sched_src


def test_python_and_native_up3_p03_wiring_invariants():
    lang_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "language.py").read_text(encoding="utf-8")
    assert "del capture" not in lang_src
    assert 'ced_kw["capture"] = bool(capture)' in lang_src

    model_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "model.py").read_text(encoding="utf-8")
    for key in (
        "ced_forbid_skip_for_prefix_snapshot",
        "strict_bitwise_ced_invariance",
        "return_final_hidden",
        "echo",
        "prompt_logprobs",
        "drafter",
    ):
        assert f'"{key}"' in model_src, f"model.py missing forwarding key {key}"

    p3_src = (NATIVE_ROOT / "shaders" / "p3_moe_c4_b2_nax.metal").read_text(encoding="utf-8")
    assert "uint b2_base = uint(kP3B2ScaleBase)" in p3_src
    assert "kP3FlagForceNaxNoMr4" in p3_src
    assert "kP3BucketBm16Fast" in p3_src
    assert "p3_w13_nax_b2_16_fast" in p3_src
    assert "p3_w2_nax_b2_16_fast" in p3_src
    # Confirm ZERO hardcoded uint(kP3B2ScaleBase) remain inside W2 kernels
    w2_b1_start = p3_src.index("p3_b1_w2_b2_12sg")
    w2_b1_end = p3_src.index("p3_b1_shared_w13_khalf")
    assert "uint(kP3B2ScaleBase)" not in p3_src[w2_b1_start:w2_b1_end]
    w2_mr4_start = p3_src.index("static inline void exec_w2_mr4_dualhalf")
    w2_mr4_end = p3_src.index("static inline void exec_w13_nax")
    assert "uint(kP3B2ScaleBase)" not in p3_src[w2_mr4_start:w2_mr4_end]
    w2_nax_start = p3_src.index("static inline void exec_w2_nax")
    assert "uint(kP3B2ScaleBase)" not in p3_src[w2_nax_start:]

    disp_mm = (NATIVE_ROOT / "moe" / "moe_dispatch.mm").read_text(encoding="utf-8")
    assert "bool force_nax_no_mr4" in disp_mm
    assert "p3_w13_nax_b2_16_fast" in disp_mm
    assert "p3_w2_nax_b2_16_fast" in disp_mm
    assert "kP3BucketBm16Fast" in disp_mm
    assert "kP3FlagForceNaxNoMr4" in disp_mm
    assert "if (mode == 1)" in disp_mm

    p1_src = (NATIVE_ROOT / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    assert "kernel void v41_p1_attn_mid_q_only" in p1_src
    assert "kernel void v41_p1_attn_mid_kv_only" in p1_src
    assert "uint32_t new_prior_rows;" in p1_src
    assert "uint32_t _pad[5];" in p1_src
    assert "(a.start_pos - a.new_prior_rows) - a.prior_rows + tg_id" in p1_src

    impl_h = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    assert "static_assert(sizeof(V41PrefillGatherSeqKvArgsHost) == 216" in impl_h
    assert "static_assert(sizeof(V41PrefillGatherTopkCompactArgsHost) == 256" in impl_h
    assert "pso_attn_mid_q_only" in impl_h
    assert "pso_attn_mid_kv_only" in impl_h

    fwd_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_forward.mm").read_text(encoding="utf-8")
    assert "impl_->p1_glue_pso_count != 27u" in fwd_mm

    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    assert "ced_l39_post_attn_m1" in exec_mm
    assert "emit_rows.push_back(0u);" in exec_mm
    assert "(!ced_skipped_out || l39_a2_captured)" in exec_mm
    assert "if (!req.skip_logits || req.return_final_hidden || req.return_hidden)" in exec_mm
    assert "alias_win_packed" in exec_mm
    assert "cur_q_global_row_off" in exec_mm
    assert "!req.strict_bitwise_ced_invariance" in exec_mm
    assert "lwp.c4_exp_base = kP3B2ScaleBase;" in exec_mm
    assert "lwp.c4_exp_base_w2 = kP3B2ScaleBase;" in exec_mm

    lean_src = (REPO_ROOT / "formal" / "lean" / "V41Formal" / "LosslessCedExactness.lean").read_text(encoding="utf-8")
    for sym in (
        "activeStartClamped",
        "clampedActiveStart_L_ge_2",
        "wedgePostAttnTokenLayers_L39_1",
        "l39_post_attn_m1_preserves_dspark_and_winring",
        "prefix_snapshot_clamped_iff",
    ):
        assert sym in lean_src
    assert "sorry" not in lean_src

    z3_src = (REPO_ROOT / "formal" / "z3" / "06_o3b_ced_and_sparse_dir.smt2").read_text(encoding="utf-8")
    assert "; 8. UP3-P3 Clamped Lossless CED exact_wedge" in z3_src
    assert "; 8b. Same clamped L >= 2 invariant in 64-bit" in z3_src
    assert "; 9. UP3-P3 P3 kP3FlagForceNaxNoMr4" in z3_src
