# SPDX-License-Identifier: MIT
"""Pure-Python stdlib unit tests for Track B (TB-3) Strictly Opt-In Engram Codecs & MoE q3_g64.

Linux proof-fleet Gate 4 safe:
  - ZERO numpy, ZERO mlx, ZERO _v41_metal41_ext, ZERO /usr/bin/vm_stat, ZERO skipped tests.
  - Native C++20/Metal 4.1 extension and live GPU parity tests live in tests/test_tb3_native_gpu.py.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
from omlx.patches.deepseek_v41.tb3_codecs import (
    ENGRAM_TOTAL_ROWS,
    TB3_ENGRAM_CODEC_CHOICES,
    TB3_ENGRAM_CODEC_FP6_E2M3_NZ,
    TB3_ENGRAM_CODEC_NONE,
    Tb3OptInConfig,
    apply_tb3_cli_flags_to_env,
    engram_codec_full_model_bytes,
    moe_q3_g64_byte_accounting,
    resolve_tb3_opt_in_config,
    validate_opt_in_engram_codec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_ROOT = REPO_ROOT / "omlx/native/deepseek_v41_metal41"
P7_SHADER_PATH = NATIVE_ROOT / "shaders/p7_head_embed_engram.metal"
P3_SHADER_PATH = NATIVE_ROOT / "shaders/p3_moe_c4_b2_nax.metal"

TB3_METAL_KERNELS = (
    "p7_tb3_engram_gather_fp6_e2m3_nz",
    "p7_tb3_engram_gather_fp6_sc127",
    "p7_tb3_engram_gather_q5_g256",
    "p7_tb3_engram_gather_q4_g64",
    "p7_tb3_engram_gather_m5eng_pq",
    "p7_tb3_engram_gather_fp6_e2m3_nz_slabs",
    "p7_tb3_engram_gather_fp6_sc127_slabs",
    "p7_tb3_engram_gather_q5_g256_slabs",
    "p7_tb3_engram_gather_q4_g64_slabs",
    "p7_tb3_engram_gather_m5eng_pq_slabs",
    "p3_tb3_q3_g64_unpack_tile_bf16",
    "p3_tb3_q3_g64_nax_w13",
    "p3_tb3_q3_g64_nax_w2",
    "p3_tb3_q3_g64_scatter_all_x",
    "p3_tb3_q3_g64_build_m16_tiles",
    "p3_tb3_q3_g64_w13_grouped",
    "p3_tb3_q3_g64_w2_grouped",
)
TB3_CPP_SYMBOLS = (
    "pack_tb3_engram_fp6_e2m3_nz",
    "unpack_tb3_engram_fp6_e2m3_nz_row",
    "pack_tb3_engram_fp6_sc127",
    "unpack_tb3_engram_fp6_sc127_row",
    "pack_tb3_engram_l1_lossless_l14_fp6_nz",
    "unpack_tb3_engram_hybrid_row",
    "pack_tb3_engram_q5_g256",
    "unpack_tb3_engram_q5_g256_row",
    "pack_tb3_engram_q4_g64",
    "unpack_tb3_engram_q4_g64_row",
    "pack_tb3_engram_m5eng_pq",
    "unpack_tb3_engram_m5eng_pq_row",
    "pack_tb3_engram_fp6_chunk",
    "pack_tb3_engram_q5_g256_chunk",
    "pack_tb3_engram_q4_g64_chunk",
    "fit_tb3_engram_m5eng_pq_codebooks",
    "encode_tb3_engram_m5eng_pq_chunk",
    "compute_tb3_engram_slab_bounds",
    "tb3_engram_num_slabs_for_codec",
    "evaluate_tb3_engram_quality",
    "tb3_engram_full_model_bytes",
    "encode_p7_tb3_engram_gather_multislab_mtl4",
    "prepare_streaming_from_disk",
    "upload_streaming_slab_from_disk",
    "finish_streaming_from_disk",
    "upload_from_host",
    "slab_buffers",
    "populate_slab_desc",
    "run_p7_tb3_engram_multislab_gpu_verify",
    "run_p7_tb3_engram_gather_gpu",
    "w13_q3_g64_packed_bytes",
    "w2_q3_g64_packed_bytes",
    "moe_q3_g64_total_40l_bytes",
    "pack_w13_q3_g64_bf16",
    "pack_w2_q3_g64_bf16",
    "pack_w13_q3_g64_mxfp4",
    "pack_w2_q3_g64_mxfp4",
    "unpack_w13_q3_g64_bf16",
    "unpack_w2_q3_g64_bf16",
    "cpu_ref_tb3_q3_g64_build_m16_tiles",
    "cpu_ref_q3_g64_w13_swiglu",
    "cpu_ref_q3_g64_w2",
    "encode_tb3_q3_g64_unpack",
    "encode_tb3_q3_g64_nax_w13",
    "encode_tb3_q3_g64_nax_w2",
    "encode_tb3_q3_g64_batched_with_shared_w2",
    "run_tb3_q3_g64_grouped_gpu_verify",
    "run_tb3_q3_g64_gpu_verify",
    "set_tb3_opt_in_config",
    "tb3_engram_codec_mode",
    "tb3_pq_code_bytes",
    "tb3_moe_q3_g64_enabled",
)


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_tb3_cli_defaults_strictly_off_ast_and_env():
    cli_src = (REPO_ROOT / "omlx/cli.py").read_text(encoding="utf-8")
    tree = ast.parse(cli_src)
    flag_defaults: dict[str, Any] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            flag = node.args[0].value
            if flag in ("--opt-in-engram-codec", "--opt-in-moe-q3-g64"):
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        flag_defaults[flag] = kw.value.value
    assert flag_defaults == {"--opt-in-engram-codec": "none", "--opt-in-moe-q3-g64": False}
    assert "apply_tb3_cli_flags_to_env(" in cli_src

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("OMLX_TB3_OPT_IN_ENGRAM_CODEC", None)
        os.environ.pop("OMLX_TB3_OPT_IN_MOE_Q3_G64", None)
        cfg = apply_tb3_cli_flags_to_env(
            SimpleNamespace(opt_in_engram_codec="none", opt_in_moe_q3_g64=False)
        )
        assert cfg == Tb3OptInConfig()
        assert cfg.is_track_a_untouched is True
        assert cfg.engram_codec_id == TB3_ENGRAM_CODEC_NONE
        assert cfg.engram_residency_sets == 7
        assert "OMLX_TB3_OPT_IN_ENGRAM_CODEC" not in os.environ
        assert "OMLX_TB3_OPT_IN_MOE_Q3_G64" not in os.environ
        assert resolve_tb3_opt_in_config().is_track_a_untouched is True

        for choice in TB3_ENGRAM_CODEC_CHOICES:
            c = apply_tb3_cli_flags_to_env(
                SimpleNamespace(opt_in_engram_codec=choice, opt_in_moe_q3_g64=False)
            )
            assert c.opt_in_engram_codec == choice
            assert c.opt_in_moe_q3_g64 is False

        cfg_both = apply_tb3_cli_flags_to_env(
            SimpleNamespace(opt_in_engram_codec="fp6_e2m3_nz", opt_in_moe_q3_g64=True)
        )
        assert cfg_both.is_track_a_untouched is False
        assert cfg_both.engram_codec_id == TB3_ENGRAM_CODEC_FP6_E2M3_NZ
        assert cfg_both.engram_residency_sets == 6
        assert os.environ["OMLX_TB3_OPT_IN_ENGRAM_CODEC"] == "fp6_e2m3_nz"
        assert os.environ["OMLX_TB3_OPT_IN_MOE_Q3_G64"] == "1"
        assert resolve_tb3_opt_in_config() == cfg_both

        reset_cfg = apply_tb3_cli_flags_to_env(
            SimpleNamespace(opt_in_engram_codec="none", opt_in_moe_q3_g64=False)
        )
        assert reset_cfg.is_track_a_untouched is True
        assert "OMLX_TB3_OPT_IN_ENGRAM_CODEC" not in os.environ
        assert "OMLX_TB3_OPT_IN_MOE_Q3_G64" not in os.environ


def test_tb3_config_validation_rejects_invalid_values():
    assert validate_opt_in_engram_codec(None) == "none"
    assert validate_opt_in_engram_codec("  FP6_E2M3_NZ ") == "fp6_e2m3_nz"
    with pytest.raises(ValueError):
        validate_opt_in_engram_codec("invalid_codec")
    with pytest.raises(ValueError):
        Tb3OptInConfig(opt_in_engram_codec="bogus")
    bad_cfg_kwargs: dict[str, Any] = {"opt_in_moe_q3_g64": 1}
    with pytest.raises(TypeError):
        Tb3OptInConfig(**bad_cfg_kwargs)
    with pytest.raises(ValueError):
        Tb3OptInConfig(pq_code_bytes=12)
    bad_res_kwargs: dict[str, Any] = {"opt_in_moe_q3_g64": "yes"}
    with pytest.raises(TypeError):
        resolve_tb3_opt_in_config(**bad_res_kwargs)
    with pytest.raises(ValueError):
        engram_codec_full_model_bytes("m5eng_pq", pq_code_bytes=32)

    with (
        patch.dict(os.environ, {"OMLX_TB3_OPT_IN_MOE_Q3_G64": "maybe"}, clear=False),
        pytest.raises(ValueError, match="OMLX_TB3_OPT_IN_MOE_Q3_G64"),
    ):
        resolve_tb3_opt_in_config()
    for truthy in ("1", "true", "YES", "on"):
        with patch.dict(os.environ, {"OMLX_TB3_OPT_IN_MOE_Q3_G64": truthy}, clear=False):
            assert resolve_tb3_opt_in_config().opt_in_moe_q3_g64 is True
    for falsy in ("0", "false", "NO", "off", ""):
        with patch.dict(os.environ, {"OMLX_TB3_OPT_IN_MOE_Q3_G64": falsy}, clear=False):
            assert resolve_tb3_opt_in_config().opt_in_moe_q3_g64 is False


def test_tb3_residency_set_counts_and_byte_accounting():
    assert Tb3OptInConfig("none", False).engram_residency_sets == 7
    assert Tb3OptInConfig("l1_lossless_l14_fp6_nz", False).engram_residency_sets == 7
    assert Tb3OptInConfig("fp6_e2m3_if_g2_fail", False).engram_residency_sets == 6
    assert Tb3OptInConfig("fp6_e2m3_if_g2_fail", False).engram_codec_id == TB3_ENGRAM_CODEC_FP6_E2M3_NZ
    assert Tb3OptInConfig("fp6_e2m3_nz", False).engram_residency_sets == 6
    assert Tb3OptInConfig("fp6_sc127", False).engram_residency_sets == 6
    assert Tb3OptInConfig("q5_g256", False).engram_residency_sets == 6
    assert Tb3OptInConfig("q4_g64", False).engram_residency_sets == 5
    assert Tb3OptInConfig("m5eng_pq", False).engram_residency_sets == 1

    acc = moe_q3_g64_byte_accounting()
    assert acc["tile_bytes"] == 3584
    assert acc["w13_layer_bytes"] == 3_963_617_280
    assert acc["w2_layer_bytes"] == 1_981_808_640
    assert acc["total_40l_bytes"] == 237_817_036_800
    assert abs(float(acc["total_40l_gib"]) - 221.484375) < 1e-9
    assert abs(float(acc["delta_vs_raw_mxfp4_gib"]) - (-47.4609375)) < 1e-6
    assert abs(float(acc["delta_vs_live_36b2_4c4_gib"]) - (-35.9917)) < 1e-3
    assert abs(float(acc["delta_vs_2c_default_gib"]) - (-35.5987)) < 1e-3
    assert abs(float(acc["delta_vs_36b1_4b2_gib"]) - (-34.1720)) < 1e-3
    assert abs(float(acc["delta_vs_40l_b1_gib"]) - (-34.0159)) < 1e-3

    assert ENGRAM_TOTAL_ROWS == 768_022_850
    gib = float(1 << 30)
    for name, pq_b, lo_gib, hi_gib in (
        ("none", 16, 158.14, 158.15),
        ("fp6_e2m3_nz", 16, 137.51, 137.52),
        ("l1_lossless_l14_fp6_nz", 16, 145.18, 145.20),
        ("fp6_sc127", 16, 137.33, 137.34),
        ("q5_g256", 16, 117.30, 117.32),
        ("q4_g64", 16, 102.99, 103.01),
        ("m5eng_pq", 8, 5.72, 5.73),
        ("m5eng_pq", 16, 11.44, 11.45),
        ("m5eng_pq", 24, 17.16, 17.18),
    ):
        got_gib = engram_codec_full_model_bytes(name, pq_code_bytes=pq_b) / gib
        assert lo_gib <= got_gib <= hi_gib


def test_tb3_metal_kernels_and_cpp_symbols_present_in_source():
    combined_shaders = P7_SHADER_PATH.read_text(encoding="utf-8") + "\n" + P3_SHADER_PATH.read_text(encoding="utf-8")
    for kname in TB3_METAL_KERNELS:
        assert f"kernel void {kname}(" in combined_shaders

    cpp_corpus = "\n".join(
        p.read_text(encoding="utf-8")
        for p in (
            NATIVE_ROOT / "codecs/tb3_engram_codecs.cpp",
            NATIVE_ROOT / "codecs/head_embed_engram_dispatch.mm",
            NATIVE_ROOT / "moe/tb3_moe_q3_g64.h",
            NATIVE_ROOT / "moe/tb3_moe_q3_g64.cpp",
            NATIVE_ROOT / "moe/moe_dispatch.mm",
            NATIVE_ROOT / "runtime/v41_integrated_model_exec.mm",
            NATIVE_ROOT / "runtime/v41_metal41_ext.mm",
        )
    )
    for sym in TB3_CPP_SYMBOLS:
        assert sym in cpp_corpus

    # Regression check: P7Tb3EngramMultiSlabBuffers::prepare_streaming_from_disk must never double-close/leak fd.
    dispatch_src = (NATIVE_ROOT / "codecs/head_embed_engram_dispatch.mm").read_text(encoding="utf-8")
    tb3_prep_start = dispatch_src.index("bool P7Tb3EngramMultiSlabBuffers::prepare_streaming_from_disk(")
    tb3_prep_end = dispatch_src.index("bool P7Tb3EngramMultiSlabBuffers::upload_streaming_slab_from_disk(", tb3_prep_start)
    tb3_prep = dispatch_src[tb3_prep_start:tb3_prep_end]
    assert "FdGuard fd_guard(fd);" in tb3_prep
    assert tb3_prep.index("stream_fd = fd_guard.release();") > tb3_prep.index("TB-3 m5eng_pq failed allocating cb1 MTLBuffer")
    dispatch_hdr = (NATIVE_ROOT / "codecs/head_embed_engram_dispatch.h").read_text(encoding="utf-8")
    assert "~P7Tb3EngramMultiSlabBuffers() { finish_streaming_from_disk(); }" in dispatch_hdr

    # Gate 3 #1412 regression guards: dst4 + 8u unpack stride, overflow_tiles fail-closed,
    # rw.size() and gpu_out.size() == cpu_out.size() host checks.
    p3_src = P3_SHADER_PATH.read_text(encoding="utf-8")
    unpack_start = p3_src.index("kernel void p3_tb3_q3_g64_unpack_tile_bf16(")
    unpack_end = p3_src.index("kernel void p3_tb3_q3_g64_nax_w13(", unpack_start)
    unpack_fn = p3_src[unpack_start:unpack_end]
    assert "dst4 + 8u" in unpack_fn
    assert "dst4 + 4u" not in unpack_fn
    assert "uint overflow_tiles = 0u;" in p3_src
    assert "ind[6] = overflow_tiles;" in p3_src

    ext_src = (NATIVE_ROOT / "runtime/v41_metal41_ext.mm").read_text(encoding="utf-8")
    assert 'if (!rw.empty() && rw.size() != size_t(M))' in ext_src
    assert ext_src.count("if (gpu_out.size() != cpu_out.size())") >= 2
    assert 'if (pq_code_bytes != 8u && pq_code_bytes != 16u && pq_code_bytes != 24u)' in ext_src


def test_tb3_r22_audit_engine_forwarding_and_verify_script_stdlib_glue(tmp_path: Path):
    audit_mod = _load_module_from_path("audit_real_code_tb3_test", REPO_ROOT / "formal/audit_real_code.py")
    check_r22 = audit_mod.check_r22_tb3_strictly_opt_in
    assert check_r22(REPO_ROOT) == []

    mut_root = tmp_path / "mut_r22"
    (mut_root / "omlx/patches/deepseek_v41").mkdir(parents=True)
    (mut_root / "omlx/native/deepseek_v41_metal41/codecs").mkdir(parents=True)
    (mut_root / "omlx/cli.py").write_text(
        '"--opt-in-engram-codec", default="fp6_e2m3_nz"\n"--opt-in-moe-q3-g64", default=True\n',
        encoding="utf-8",
    )
    (mut_root / "omlx/patches/deepseek_v41/tb3_codecs.py").write_text(
        'opt_in_engram_codec: str = "fp6_e2m3_nz"\nopt_in_moe_q3_g64: bool = True\n',
        encoding="utf-8",
    )
    (mut_root / "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h").write_text(
        "kTb3EngramCodecNone = 1u,\nstatic constexpr float kTb3Fp6NzFloor = 0.0f;\n",
        encoding="utf-8",
    )
    assert len(check_r22(mut_root)) == 5

    # Missing omlx/cli.py and tb3_codecs.py must each emit CRITICAL findings (fail closed).
    missing_root = tmp_path / "missing_r22"
    (missing_root / "omlx/native/deepseek_v41_metal41/codecs").mkdir(parents=True)
    missing_findings = check_r22(missing_root)
    assert len(missing_findings) == 3
    assert all(f.severity == "CRITICAL" for f in missing_findings)
    missing_paths = {f.path for f in missing_findings}
    assert "omlx/cli.py" in missing_paths
    assert "omlx/patches/deepseek_v41/tb3_codecs.py" in missing_paths
    assert "omlx/native/deepseek_v41_metal41/codecs/tb3_engram_codecs.h" in missing_paths

    # Verify R12 and R17 resolve delegated Impl::check_engram_vm_safety_guard cleanly and fail closed.
    assert audit_mod.check_r17_vm_guard_real_slab_est(REPO_ROOT) == []
    assert audit_mod.check_r12_promote_vm_safety_guard(REPO_ROOT) == []
    assert audit_mod._engram_vm_guard_effective_body("plain body", "plain body") == "plain body"
    assert (
        audit_mod._engram_vm_guard_effective_body("no helper here", "check_engram_vm_safety_guard(x);")
        == "check_engram_vm_safety_guard(x);"
    )

    # Engine TB-3 forwarding (pure Python fake integrated handle, zero Metal/GPU).
    calls: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeIntegrated:
        def is_ready(self) -> bool:
            return True

        def set_tb3_opt_in_config(self, codec_id: int, pq_b: int, q3: bool) -> None:
            calls.append(("set_tb3", (codec_id, pq_b, q3)))

        def tb3_opt_in_status(self) -> dict[str, Any]:
            return {"engram_codec_mode": TB3_ENGRAM_CODEC_FP6_E2M3_NZ, "pq_code_bytes": 16, "moe_q3_g64": True}

        def load_checkpoint_option_a(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            calls.append(("load_opt_a", (args, kwargs)))
            return {"ok": True}

    eng = DeepSeekV41Metal41Engine.__new__(DeepSeekV41Metal41Engine)
    eng._integrated = _FakeIntegrated()
    eng._engram_posture = "ram_ecf4"
    eng._tb3_config = resolve_tb3_opt_in_config("none", False)
    with patch("omlx.patches.deepseek_v41.metal41_engine.native_dspark_mtp_enabled", return_value=False):
        eng.load_checkpoint_option_a(tmp_path, max_layers=40, promote_engram_to_ram=False)
    assert all(tag != "set_tb3" for tag, _ in calls)

    calls.clear()
    eng._tb3_config = resolve_tb3_opt_in_config("fp6_e2m3_nz", True)
    with patch("omlx.patches.deepseek_v41.metal41_engine.native_dspark_mtp_enabled", return_value=False):
        out = eng.load_checkpoint_option_a(tmp_path, max_layers=40, promote_engram_to_ram=False)
    assert ("set_tb3", (TB3_ENGRAM_CODEC_FP6_E2M3_NZ, 16, True)) in calls
    assert out["tb3_opt_in"]["moe_q3_g64"] is True
    assert eng.tb3_is_track_a_untouched() is False

    # Pure-stdlib check of __init__ validation & load_from_mlx_model TB-3 forwarding.
    with pytest.raises(ValueError, match="engram_posture"):
        DeepSeekV41Metal41Engine(
            engram_posture="invalid",
            opt_in_engram_codec="fp6_e2m3_nz",
            opt_in_moe_q3_g64=True,
        )

    class _StopAfterTb3Error(RuntimeError):
        pass

    class _StopModel:
        @property
        def args(self) -> Any:
            raise _StopAfterTb3Error()

    fake_mlx = SimpleNamespace(core=SimpleNamespace())
    calls.clear()
    eng._tb3_config = resolve_tb3_opt_in_config("none", False)
    with (
        patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mlx.core, "numpy": SimpleNamespace()}),
        pytest.raises((_StopAfterTb3Error, AttributeError)),
    ):
        eng.load_from_mlx_model(_StopModel(), promote_engram_to_ram=False)
    assert all(tag != "set_tb3" for tag, _ in calls)

    calls.clear()
    eng._tb3_config = resolve_tb3_opt_in_config("fp6_e2m3_nz", True)
    with (
        patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_mlx.core, "numpy": SimpleNamespace()}),
        pytest.raises((_StopAfterTb3Error, AttributeError)),
    ):
        eng.load_from_mlx_model(_StopModel(), promote_engram_to_ram=False)
    assert ("set_tb3", (TB3_ENGRAM_CODEC_FP6_E2M3_NZ, 16, True)) in calls

    # Cover load_from_mlx_model return dict recording tb3_opt_in iff Track B TB-3 is enabled (pure stdlib).
    class _FakeMxArr:
        def astype(self, _dt: Any) -> _FakeMxArr:
            return self

        def view(self, _dt: Any) -> _FakeMxArr:
            return self

    fake_mx_full = SimpleNamespace(
        bfloat16="bf16",
        uint16="u16",
        contiguous=lambda a: a,
        eval=lambda *_a: None,
    )
    fake_np_full = SimpleNamespace(
        uint16="u16",
        asarray=lambda a, dtype=None: a,
        ascontiguousarray=lambda a: a,
    )
    fake_args = SimpleNamespace(
        dim=64,
        n_layers=0,
        n_heads=2,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        q_lora_rank=16,
        qk_head_dim=16,
        vocab_size=32,
        n_routed_experts=0,
        n_activated_experts=0,
        score_func="sqrtsoftplus",
        norm_topk_prob=True,
        gate_temp=1.0,
        route_scale=1.0,
        norm_eps=1e-6,
        hc_eps=1e-6,
        swiglu_limit=7.0,
        hc_sinkhorn_iters=1,
        rope_theta=10000.0,
        compress_rope_theta=10000.0,
        original_seq_len=4096,
        rope_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        hc_mult=1,
        index_n_heads=0,
        index_head_dim=0,
        index_topk=0,
        window_size=8,
        candidate_source_layer=0,
        engram_pad_id=2,
        compress_ratios=[],
        kv_source_layers=[],
        index_source_layers=[],
        engram_layer_ids=[],
    )
    fake_lm = SimpleNamespace(
        _config=fake_args,
        args=fake_args,
        embed=SimpleNamespace(weight=_FakeMxArr()),
        head=SimpleNamespace(weight=_FakeMxArr()),
        norm=SimpleNamespace(weight=_FakeMxArr()),
        layers=[],
    )

    class _FullFakeIntegrated(_FakeIntegrated):
        def configure_topology(self, _cfg: Any) -> None:
            pass

        def load_global_weights(self, *_a: Any, **_kw: Any) -> None:
            pass

        def finalize_loaded_weights(self) -> None:
            pass

    eng._integrated = _FullFakeIntegrated()
    with (
        patch.object(eng, "residency_stats", return_value={}),
        patch.dict(
            sys.modules,
            {"mlx": SimpleNamespace(core=fake_mx_full), "mlx.core": fake_mx_full, "numpy": fake_np_full},
        ),
    ):
        eng._tb3_config = resolve_tb3_opt_in_config("none", False)
        res_off = eng.load_from_mlx_model(fake_lm, promote_engram_to_ram=False)
        assert "tb3_opt_in" not in res_off

        eng._tb3_config = resolve_tb3_opt_in_config("fp6_e2m3_nz", True)
        res_on = eng.load_from_mlx_model(fake_lm, promote_engram_to_ram=False)
        assert res_on["tb3_opt_in"]["moe_q3_g64"] is True

    # Pure-stdlib verification of verify_tb3_gpu helpers with mocked subprocess.run (no /usr/bin/vm_stat!).
    verify_tb3 = _load_module_from_path("verify_tb3_gpu_stdlib", REPO_ROOT / "scripts/verify_tb3_gpu.py")
    fake_vm_before = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 1000000.\n"
        "Pages occupied by compressor: 1000.\n"
        "Pageouts: 0.\n"
        "Swapouts: 0.\n"
    )
    fake_vm_after_ok = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free: 990000.\n"
        "Pages occupied by compressor: 2000.\n"
        "Pageouts: 0.\n"
        "Swapouts: 0.\n"
    )
    with patch.object(verify_tb3.subprocess, "run", return_value=SimpleNamespace(stdout=fake_vm_before)) as m_run:
        snap_before = verify_tb3._vm_stat_snapshot()
    assert m_run.called
    snap_after_ok = verify_tb3._parse_vm_stat_output(fake_vm_after_ok)
    metrics = verify_tb3._check_vm_stat_deltas(snap_before, snap_after_ok)
    assert metrics["page_size_bytes"] == 16384
    assert metrics["pageouts_delta"] == 0
    assert metrics["swapouts_delta"] == 0
    assert metrics["comp_delta_bytes"] == 1000 * 16384

    # Enforce compressor delta > 2 GiB, compressor abs > 16 GiB, pageouts > 0, and swapouts > 0!
    snap_bad_delta = dict(snap_before, **{"Pages occupied by compressor": 1000 + (3 << 30) // 16384})
    with pytest.raises(RuntimeError, match="VM pressure detected"):
        verify_tb3._check_vm_stat_deltas(snap_before, snap_bad_delta)
    snap_bad_abs = dict(snap_before, **{"Pages occupied by compressor": (17 << 30) // 16384})
    with pytest.raises(RuntimeError, match="VM pressure detected"):
        verify_tb3._check_vm_stat_deltas(snap_bad_abs, snap_bad_abs)
    with pytest.raises(RuntimeError, match="VM pressure detected"):
        verify_tb3._check_vm_stat_deltas(snap_before, dict(snap_before, Pageouts=1))
    with pytest.raises(RuntimeError, match="VM pressure detected"):
        verify_tb3._check_vm_stat_deltas(snap_before, dict(snap_before, Swapouts=1))
    with pytest.raises(RuntimeError, match="page size"):
        verify_tb3._parse_vm_stat_output("Pages free: 1.\n")

    # Verify 16 KiB aligned F_NOCACHE safetensors reader + strict bounds/length checks.
    w_raw = bytes(range(256)) * 2
    s_raw = bytes([120] * 16)
    hdr = json.dumps(
        {
            "language_model.layers.1.engram.embed.weight": {"shape": [2, 256], "data_offsets": [0, len(w_raw)]},
            "language_model.layers.1.engram.embed.scales": {
                "shape": [2, 8],
                "data_offsets": [len(w_raw), len(w_raw) + len(s_raw)],
            },
        }
    ).encode("utf-8")
    shard = tmp_path / "model-00002-of-00082.safetensors"
    shard.write_bytes(struct.pack("<Q", len(hdr)) + hdr + w_raw + s_raw)
    got_w, got_s = verify_tb3._read_real_engram_rows(
        shard,
        "language_model.layers.1.engram.embed.weight",
        "language_model.layers.1.engram.embed.scales",
        2,
    )
    assert got_w == w_raw and got_s == s_raw

    # Reject truncated/OOB safetensors shard cleanly.
    bad_shard = tmp_path / "bad.safetensors"
    bad_hdr = json.dumps(
        {
            "w": {"shape": [2, 256], "data_offsets": [0, 512]},
            "s": {"shape": [2, 8], "data_offsets": [512, 528]},
        }
    ).encode("utf-8")
    bad_shard.write_bytes(struct.pack("<Q", len(bad_hdr)) + bad_hdr + b"\x00" * 100)
    with pytest.raises(RuntimeError, match="Out-of-bounds"):
        verify_tb3._read_real_engram_rows(bad_shard, "w", "s", 2)

    # Verify _read_tensor_slice_nocache reads an exact offset slice cleanly and rejects bad shapes.
    raw_slice = bytes(range(256))[:16]
    sl_hdr = json.dumps({"t": {"shape": [2, 2, 4], "data_offsets": [0, 16]}}).encode("utf-8")
    sl_shard = tmp_path / "slice.safetensors"
    sl_shard.write_bytes(struct.pack("<Q", len(sl_hdr)) + sl_hdr + raw_slice)
    assert verify_tb3._read_tensor_slice_nocache(sl_shard, "t", 1, (2, 4), 1) == raw_slice[8:16]
    with pytest.raises(RuntimeError, match="Unexpected shape"):
        verify_tb3._read_tensor_slice_nocache(sl_shard, "t", 0, (4, 4), 1)

    verify_tb3._require(True, "ok")
    with pytest.raises(RuntimeError, match="boom"):
        verify_tb3._require(False, "boom")

    # Cover verify_tb3_gpu optional-import & sys.path fallback branches (pure stdlib, 0 GPU).
    with patch.object(verify_tb3, "_fcntl", None):
        fd_no_fcntl = verify_tb3._open_nocache(shard)
        os.close(fd_no_fcntl)

    sentinel_np = object()
    with (
        patch.dict(verify_tb3.sys.modules, {"numpy": None}),
        patch.object(verify_tb3, "_np", None),
        pytest.raises(RuntimeError, match="numpy is required"),
    ):
        verify_tb3._require_numpy()
    with (
        patch.dict(verify_tb3.sys.modules, {"numpy": None}),
        patch.object(verify_tb3, "_np", sentinel_np),
    ):
        assert verify_tb3._require_numpy() is sentinel_np

    with patch.object(verify_tb3.sys, "path", []):
        load_fn, codecs_mod = verify_tb3._load_omlx_tb3_deps()
        assert callable(load_fn)
        assert codecs_mod.TB3_ENGRAM_CODEC_NONE == TB3_ENGRAM_CODEC_NONE
        assert str(verify_tb3.REPO_ROOT) in verify_tb3.sys.path
