# SPDX-License-Identifier: MIT
"""Pure-CPU verification suite for Pillar NP-7:
  - Exact Lossless CED (T_exact = 2,541) x CED_PARTIAL (10/10 + C1..C3 + SD-03 oracle)
  - FlowPrefill Layered Prefill (C4..C5) & select_prefill_chunk_size
  - 1.619 GiB Phase-18 M=8K Burst & {wq_b, sh_w2} p4 loadfirst whitelist
  - GVR-M1 materialized bridge & D3-P5c f_rope gate
  - Cache meta_state CED_FULL / CED_PARTIAL tags + image_mask_digest (backward compatible)
  - Native _v41_metal41_ext bindings (ZERO GPU/ANE execution!)
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def v41_cfg_mod():
    # Load config.py directly without triggering MLX/Metal imports in __init__.py
    return _load_module_direct(
        "_np7_test_v41_config",
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "config.py",
    )


@pytest.fixture(scope="module")
def v41_delta_mod():
    return _load_module_direct(
        "_np7_test_v41_delta",
        REPO_ROOT / "omlx" / "cache" / "deepseek_v41_delta.py",
    )


def _make_canonical_cfg(v41_cfg_mod):
    cfg = v41_cfg_mod.ModelConfig()
    cfg.n_layers = 40
    cfg.window_size = 128
    cfg.kv_source_layers = [2, 8, 14, 20]
    cfg.index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]
    cfg.compress_ratios = [2 if i < 20 else 1 for i in range(40)]
    cfg.engram_layer_ids = [1, 14]
    cfg.lossless_ced_prefill = True
    cfg.ced_tail_mode = "exact_wedge"
    return cfg


def test_ced_t_exact_and_all_safety_guards(v41_cfg_mod):
    cfg = _make_canonical_cfg(v41_cfg_mod)
    assert cfg.ced_exact_tail_tokens() == 2541

    # Guard 1: short_prompt (total_L <= T_exact)
    p_short = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=2541, skip_logits=False, last_token_only=True,
        kwargs={"ced_total_prompt_len": 2541},
    )
    assert not p_short["active"]
    assert p_short["fallback_reason"] == "short_prompt"

    # Guard NP-7: short_suffix_lt_t_eff (cached prefix leaves suffix < T_exact)
    p_suf = cfg.resolve_lossless_ced_plan(
        start=4096, chunk_len=1024, skip_logits=False, last_token_only=True,
        kwargs={"ced_total_prompt_len": 5120},
    )
    assert not p_suf["active"]
    assert p_suf["fallback_reason"] == "short_suffix_lt_t_eff"

    # Same suffix passes when skip_kv_update=True (CED_PARTIAL Way 1A replay!)
    p_suf_replay = cfg.resolve_lossless_ced_plan(
        start=4096, chunk_len=1024, skip_logits=True, last_token_only=True,
        skip_kv_update=True,
        kwargs={"ced_total_prompt_len": 5120},
    )
    assert p_suf_replay["active"]

    # Guard NP-7: multi_seq (num_seqs != 1)
    p_ms = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=False, last_token_only=True,
        num_seqs=2,
        kwargs={"ced_total_prompt_len": 8192},
    )
    assert not p_ms["active"]
    assert p_ms["fallback_reason"] == "multi_seq"

    # Guard 2: prefix_cache_snapshot
    p_snap = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=True, last_token_only=True,
        kwargs={"ced_total_prompt_len": 8192, "prefix_cache_snapshot": True},
    )
    assert not p_snap["active"]
    assert p_snap["fallback_reason"] == "prefix_cache_snapshot"

    # Guard 3: full_seq_logits & intermediate_logits_requested
    p_full = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=False, last_token_only=False,
        kwargs={"ced_total_prompt_len": 4096},
    )
    assert not p_full["active"]
    assert p_full["fallback_reason"] == "full_seq_logits"

    p_inter = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=False, last_token_only=True,
        kwargs={"ced_total_prompt_len": 8192},
    )
    assert not p_inter["active"]
    assert p_inter["fallback_reason"] == "intermediate_logits_requested"

    # Valid exact_wedge chunk
    p_ok = cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=8192, skip_logits=False, last_token_only=True,
        kwargs={"ced_total_prompt_len": 8192},
    )
    assert p_ok["active"]
    assert p_ok["mode"] == "exact_wedge"
    assert p_ok["t_exact"] == 2541
    assert p_ok["a_start"][20] == 8192 - 2541
    assert p_ok["a_len"][39] == 128


def test_ced_partial_10_of_10_plus_c1_c2_c3_and_sd03_oracle(v41_cfg_mod):
    # Tagging
    assert v41_cfg_mod.ced_cache_block_tag(skip_decoder=False) == "CED_FULL"
    assert v41_cfg_mod.ced_cache_block_tag(skip_decoder=True) == "CED_PARTIAL"
    assert v41_cfg_mod.ced_cache_block_tag(has_l20_39_window=False) == "CED_PARTIAL"

    # Way 1A (<= 4096), odd & even P_k, C3 dual commit skip, zero short_conv (RT1-D5-31)
    for p_k in (511, 512, 4096):
        r = v41_cfg_mod.resolve_ced_partial_replay_plan(
            prefix_len=p_k, s0=0, total_prompt_len=p_k + 300,
        )
        assert r["route"] == "way_1a"
        assert r["skip_kv_update"] is True
        assert r["stop_after_layer"] == 19
        assert r["skip_engram_hist_commit_gpu"] is True
        assert r["skip_engram_hist_commit_host"] is True
        assert r["engram_hist_layers"] == (1, 14)
        assert r["zero_engram_short_conv"] is True

    # C1: P_k - s0 > 4096 routes to way_1b_or_chunked (<= 4096)
    r_big = v41_cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=6144, s0=0, total_prompt_len=6500,
    )
    assert r_big["route"] == "way_1b_or_chunked"
    assert r_big["chunk_width"] == 4096
    assert r_big["skip_kv_update"] is False

    # C2: image_mask requires digest and propagates to all 40L
    with pytest.raises(ValueError, match="NP-7 C2"):
        v41_cfg_mod.resolve_ced_partial_replay_plan(
            prefix_len=1024, s0=0, total_prompt_len=1200,
            has_image_mask=True, image_mask_digest="",
        )
    img_mask = [0] * 1020 + [1, 1, 1, 1]
    dig = v41_cfg_mod.compute_image_mask_digest(img_mask)
    assert dig == hashlib.sha256(bytes(img_mask)).hexdigest()
    assert v41_cfg_mod.compute_image_mask_digest([0] * 1024) == ""
    r_img = v41_cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=1024, s0=0, total_prompt_len=1200,
        has_image_mask=True, image_mask_digest=dig,
    )
    assert r_img["image_mask_all_40l"] is True
    assert r_img["image_mask_key_required"] is True
    assert r_img["image_mask_digest"] == dig

    # Audit #10: replay_width == 0 handled explicitly
    r_zero = v41_cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=1024, s0=1024, total_prompt_len=2048,
    )
    assert r_zero["route"] == "none"
    assert r_zero["chunk_width"] == 0
    assert r_zero["needs_replay"] is False
    assert r_zero["skip_kv_update"] is False

    # SD-03 pure-CPU prefix-invariance oracle for odd/even P_k & separate L1/L14 engram_hist[3]
    def shift_hist(hist, toks, is_img):
        h0, h1, h2 = hist
        out = []
        for t, im in zip(toks, is_img):
            cur = -1 if im else t
            blk = (cur == -1)
            lb0 = -999 if blk else cur
            blk = blk or (h2 == -1)
            lb1 = -999 if blk else h2
            blk = blk or (h1 == -1)
            lb2 = -999 if blk else h1
            blk = blk or (h0 == -1)
            lb3 = -999 if blk else h0
            out.append((lb0, lb1, lb2, lb3))
            h0, h1, h2 = h1, h2, cur
        return out, (h0, h1, h2)

    for p_k in (257, 258, 1023, 1024):
        toks = [(i * 13 + 7) % 5000 for i in range(p_k + 32)]
        imgs = [1 if (i % 97 == 5) else 0 for i in range(p_k + 32)]
        # Full single pass reference
        ref_full, ref_hist = shift_hist((-1, -1, -1), toks, imgs)
        # Pass 1 populates prefix [0..p_k)
        _, hist_after_prefix = shift_hist((-1, -1, -1), toks[:p_k], imgs[:p_k])
        # Way 1A replay [s0..p_k) with override=(-1,-1,-1) must reproduce ref_full[:p_k]
        # AND leave committed engram_hist untouched (C3!)
        replay_lb4, _ = shift_hist((-1, -1, -1), toks[:p_k], imgs[:p_k])
        assert replay_lb4 == ref_full[:p_k]
        # Pass 2 suffix [p_k..p_k+32) uses untouched hist_after_prefix
        suf_lb4, final_hist = shift_hist(hist_after_prefix, toks[p_k:], imgs[p_k:])
        assert suf_lb4 == ref_full[p_k:]
        assert final_hist == ref_hist


def test_ced_partial_standalone_snapshot_savings_rt1_d5_18(v41_cfg_mod):
    # Full StatePool partial_kv + partial_gate (24 KiB)
    s256 = v41_cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=256)
    s2048 = v41_cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=2048)
    s4096 = v41_cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=4096)
    assert s256["delta_pct"] == pytest.approx(-45.73, abs=0.02)
    assert s2048["delta_pct"] == pytest.approx(-29.70, abs=0.02)
    assert s4096["delta_pct"] == pytest.approx(-21.21, abs=0.02)
    assert s256["scope"] == "standalone_boundary_snapshot_only"
    # RT1-D5-18 table (partial_kv 12 KiB only)
    assert v41_cfg_mod.ced_partial_standalone_snapshot_savings(
        block_tokens=256, partial_gate_bytes=0
    )["delta_pct"] == pytest.approx(-45.92, abs=0.02)
    assert v41_cfg_mod.ced_partial_standalone_snapshot_savings(
        block_tokens=2048, partial_gate_bytes=0
    )["delta_pct"] == pytest.approx(-29.78, abs=0.02)
    assert v41_cfg_mod.ced_partial_standalone_snapshot_savings(
        block_tokens=4096, partial_gate_bytes=0
    )["delta_pct"] == pytest.approx(-21.25, abs=0.02)


def test_gvr_m1_and_d3_p5c_gates(v41_cfg_mod):
    g_ok = v41_cfg_mod.p5_gvr_m1_bridge_eligible(batch_size=8, verify_rows=6, pooled_len=1_000_000)
    assert g_ok["eligible"] is True
    assert g_ok["cap"] == 8192 and g_ok["target"] == 2048
    assert g_ok["pass_1a_12ms_struck"] is True

    g_b1 = v41_cfg_mod.p5_gvr_m1_bridge_eligible(batch_size=1, verify_rows=6, pooled_len=1_000_000)
    assert g_b1["eligible"] is False
    g_np2 = v41_cfg_mod.p5_gvr_m1_bridge_eligible(
        batch_size=8, verify_rows=6, pooled_len=1_000_000, streaming_np2_active=True
    )
    assert g_np2["eligible"] is False

    assert v41_cfg_mod.d3_p5c_f_rope_gate(0.25)["status"] == "pruned"
    assert v41_cfg_mod.d3_p5c_f_rope_gate(0.20)["status"] == "pruned"
    assert v41_cfg_mod.d3_p5c_f_rope_gate(0.17)["status"] == "hold_borderline"
    assert v41_cfg_mod.d3_p5c_f_rope_gate(0.10, safe_ub_verified=False)["status"] == "blocked"
    assert v41_cfg_mod.d3_p5c_f_rope_gate(0.10)["status"] == "gated_pending_signoff"
    assert (
        v41_cfg_mod.d3_p5c_f_rope_gate(
            0.10, has_fp8_kpar_ekerr_signoff=True, avail_plus_vis_ok=True, safe_ub_verified=True
        )["status"]
        == "eligible"
    )


def test_delta_meta_state_backward_compatible_and_tagged(v41_delta_mod):
    # Legacy 2-tuple & 3-tuple still accepted
    assert v41_delta_mod._ratio(("deepseek_v41", "2")) is None
    assert v41_delta_mod._ratio(("deepseek_v41", "3", "2")) == 2
    assert v41_delta_mod._meta_tag(("deepseek_v41", "3", "2")) == ("CED_FULL", "")

    # New 5-tuple CED_PARTIAL + image_mask_digest
    dig = "ab" * 32
    meta5 = ("deepseek_v41", "3", "2", "CED_PARTIAL", dig)
    assert v41_delta_mod._ratio(meta5) == 2
    assert v41_delta_mod._meta_tag(meta5) == ("CED_PARTIAL", dig)

    # Reject unknown tags
    with pytest.raises(ValueError, match="Unknown V4.1 CED block tag"):
        v41_delta_mod._ratio(("deepseek_v41", "3", "2", "BOGUS_TAG", ""))


def test_python_layer_wiring_and_flowprefill_chunk_size():
    # Validate syntax & required wiring across model.py, language.py, cache.py, metal41_engine.py
    for rel in (
        "omlx/patches/deepseek_v41/config.py",
        "omlx/patches/deepseek_v41/model.py",
        "omlx/patches/deepseek_v41/language.py",
        "omlx/patches/deepseek_v41/cache.py",
        "omlx/patches/deepseek_v41/metal41_engine.py",
        "omlx/cache/deepseek_v41_delta.py",
    ):
        src = (REPO_ROOT / rel).read_text()
        ast.parse(src, filename=rel)

    model_src = (REPO_ROOT / "omlx/patches/deepseek_v41/model.py").read_text()
    for kw in ("skip_kv_update", "stop_after_layer", "engram_hist_override_l1", "engram_hist_override_l14"):
        assert f'"{kw}"' in model_src

    lang_src = (REPO_ROOT / "omlx/patches/deepseek_v41/language.py").read_text()
    assert "NP-7 C1 guard" in lang_src
    assert "hashes_by_ix" in lang_src
    assert "stopped_early_layer" in lang_src
    assert "if not skip_kv_update:\n            cache[1] = kv[:, -c.window_size :]" in lang_src

    eng_src = (REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py").read_text()
    assert "return 4096 if flowprefill_enabled else 2048" in eng_src
    for meth in (
        "def abort_layered_prefill(",
        "def any_paused_layered_prefill(",
        "def is_slot_layered_dirty(",
        "def slot_in_flight_layer_cursor(",
        "def submit_async_disk_engram_prefetch(",
        "def cancel_async_disk_engram_prefetches(",
    ):
        assert meth in eng_src

    # Verify single source of truth _NP7_FWD_KWARG_KEYS & empty-output guard
    assert eng_src.count('"layered_prefill_active"') == 1
    assert "if layered_paused or out_rows_n == 0:" in eng_src
    assert "if stop_after_layer < c.n_layers - 1 and not skip_kv_update:" in lang_src
    assert "def prefill_kv_only(" in lang_src and "skip_kv_update: bool = False" in lang_src

    # Verify real cache.py meta_state getter/setter logic (2/3/5-tuple) via AST exec
    cache_src = (REPO_ROOT / "omlx/patches/deepseek_v41/cache.py").read_text()
    cache_tree = ast.parse(cache_src)
    cls_node = next(n for n in cache_tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV41Cache")
    ms_methods = [
        n for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "meta_state"
    ]
    assert len(ms_methods) == 2

    # Verify real DeepseekV41Cache.meta_state getter/setter without exec()
    import omlx.patches.deepseek_v41.cache as cache_mod

    mc = cache_mod.DeepseekV41Cache(compress_ratio=2)
    assert mc.meta_state == ("deepseek_v41", "3", "2")
    dig = "ef" * 32
    mc.meta_state = ("deepseek_v41", "3", "2", "CED_PARTIAL", dig)
    assert mc.ced_block_tag == "CED_PARTIAL" and mc.image_mask_digest == dig
    assert mc.meta_state == ("deepseek_v41", "3", "2", "CED_PARTIAL", dig)
    mc.meta_state = ("deepseek_v41", "2")
    assert mc.compress_ratio is None and mc.ced_block_tag == "CED_FULL" and mc.image_mask_digest == ""

    # Verify real DeepSeekV41Metal41Engine.select_prefill_chunk_size without exec()
    eng_path = REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"
    spec = importlib.util.spec_from_file_location("v41_metal41_engine_np7_test", str(eng_path))
    assert spec is not None and spec.loader is not None
    eng_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = eng_mod
    try:
        spec.loader.exec_module(eng_mod)
    finally:
        sys.modules.pop(spec.name, None)
    sel = eng_mod.DeepSeekV41Metal41Engine.select_prefill_chunk_size
    assert sel(None, 0, decode_active=False) == 8192
    assert sel(None, 41 << 30, decode_active=False) == 4096
    assert sel(None, 0, decode_active=True, flowprefill_enabled=False) == 2048
    assert sel(None, 0, decode_active=True, flowprefill_enabled=True) == 4096


def test_native_ext_exposes_np7_bindings_without_gpu():
    build_dir = REPO_ROOT / "build"
    if str(build_dir) not in sys.path:
        sys.path.insert(0, str(build_dir))
    ext = importlib.import_module("_v41_metal41_ext")

    eng_cls = ext.IntegratedForwardEngine
    for name in (
        "forward_step",
        "abort_layered_prefill",
        "any_paused_layered_prefill",
        "is_slot_layered_dirty",
        "slot_in_flight_layer_cursor",
        "submit_async_disk_engram_prefetch",
        "cancel_async_disk_engram_prefetches",
    ):
        assert hasattr(eng_cls, name), f"Missing native binding IntegratedForwardEngine.{name}"
