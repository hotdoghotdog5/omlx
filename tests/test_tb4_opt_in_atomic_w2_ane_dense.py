# SPDX-License-Identifier: MIT
"""Pure-CPU unit tests for Track B TB-4 strictly opt-in flags (default=False):
  1. --opt-in-nondet-moe-combine (B_n=1 for M<=1024, N-Band-Ordered B_n=2 cols=2560
     <= 40.00 MiB <= 64 MiB SLC for M<=4096, B_n=4 for M<=8192, 0 extra W2 reads).
  2. --opt-in-ane-late-dense (Dual-ANE T4 fallback strictly auto-OFF under CED,
     activates ONLY on forced full-40L L<=4096 or echo=True, a8_prefill banned).
  3. 100% deterministic Track A untouched when both opt-in flags are OFF.
  4. C++20/Metal 4.1 symbol and kernel parity wiring check (Gate 1b compliant).

NOTE: Strictly pure-CPU (ZERO Metal GPU/ANE execution, ZERO MLX imports).
"""

from __future__ import annotations

import ctypes
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TB4_MOD_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "tb4_opt_in.py"
CONFIG_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "config.py"
CLI_PATH = REPO_ROOT / "omlx" / "cli.py"
LOADING_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "loading.py"
ENGINE_PATH = REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py"
MOE_PACK_H = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "moe" / "moe_c4_b2_pack.h"
MOE_DISPATCH_H = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "moe" / "moe_dispatch.h"
MOE_DISPATCH_MM = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "moe" / "moe_dispatch.mm"
P3_METAL = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "shaders" / "p3_moe_c4_b2_nax.metal"
FWD_H = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_forward.h"
EXEC_MM = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_integrated_model_exec.mm"
EXT_MM = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "v41_metal41_ext.mm"


def _load_module_direct(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


tb4 = _load_module_direct("omlx.patches.deepseek_v41.tb4_opt_in", TB4_MOD_PATH)
cfg_mod = _load_module_direct("omlx.patches.deepseek_v41.config", CONFIG_PATH)


@pytest.fixture(autouse=True)
def _reset_tb4_state():
    tb4.reset_tb4_process_options()
    yield
    tb4.reset_tb4_process_options()


def test_tb4_defaults_strictly_off_everywhere() -> None:
    """Both Track B TB-4 flags MUST default to False across process options & ModelConfig."""
    opts = tb4.get_tb4_process_options()
    assert opts.opt_in_nondet_moe_combine is False
    assert opts.opt_in_ane_late_dense is False

    mc = cfg_mod.ModelConfig()
    assert mc.opt_in_nondet_moe_combine is False
    assert mc.opt_in_ane_late_dense is False
    assert mc.a8_prefill is False
    mc.validate()

    # Process setter/reset round-trip
    updated = tb4.set_tb4_process_options(
        opt_in_nondet_moe_combine=True,
        opt_in_ane_late_dense=True,
    )
    assert updated.opt_in_nondet_moe_combine is True
    assert updated.opt_in_ane_late_dense is True
    assert tb4.get_tb4_process_options() == updated

    reset = tb4.reset_tb4_process_options()
    assert reset.opt_in_nondet_moe_combine is False
    assert reset.opt_in_ane_late_dense is False


def test_atomic_w2_off_by_default_zero_track_a_drift() -> None:
    """When opt_in_nondet_moe_combine=False, EVERY batch shape stays deterministic Track A."""
    for m in (1, 2, 16, 192, 512, 1024, 2048, 4096, 8192):
        plan = tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=False, num_tokens=m)
        assert plan["active"] is False
        assert plan["mode"] == "deterministic_track_a"
        assert plan["reason"] == "disabled"
        assert plan["num_bands"] == 0
        assert plan["y_sorted_eliminated"] is False


def test_atomic_w2_n_band_routing_and_slc_bounds() -> None:
    """Verify RT1-D2-23 N-Band-Ordered Atomic W2 routing:
      - M <= 1024: B_n = 1, cols = 5120, <= 20.00 MiB <= 64 MiB SLC
      - 1024 < M <= 4096: B_n = 2, cols = 2560, <= 40.00 MiB <= 64 MiB SLC, 0 extra W2 reads
      - 4096 < M <= 8192: B_n = 4, cols = 1280, <= 40.00 MiB <= 64 MiB SLC, 0 extra W2 reads
    """
    assert tb4.select_atomic_w2_num_bands(192) == 1
    assert tb4.select_atomic_w2_num_bands(1024) == 1
    assert tb4.select_atomic_w2_num_bands(1025) == 2
    assert tb4.select_atomic_w2_num_bands(4096) == 2
    assert tb4.select_atomic_w2_num_bands(4097) == 4
    assert tb4.select_atomic_w2_num_bands(8192) == 4

    # M = 192 (B=32 R=6 decode/verify): B_n=1, 3.75 MiB <= 20 MiB <= 64 MiB SLC
    p192 = tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=192)
    assert p192["active"] is True
    assert p192["mode"] == "atomic_w2_single_band"
    assert p192["num_bands"] == 1
    assert p192["band_nt"] == 80
    assert p192["band_cols"] == 5120
    assert p192["band_bytes"] == 192 * 5120 * 4
    assert p192["fits_slc"] is True
    assert p192["extra_w2_weight_reads"] == 0
    assert p192["y_sorted_eliminated"] is True

    # M = 1024: B_n=1, exact 20.00 MiB
    p1024 = tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=1024)
    assert p1024["active"] is True
    assert p1024["num_bands"] == 1
    assert p1024["band_bytes"] == 20 * 1024 * 1024
    assert p1024["fits_slc"] is True

    # M = 4096: B_n=2, cols=2560, exact 40.00 MiB <= 64 MiB SLC, 0 extra W2 reads
    p4096 = tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=4096)
    assert p4096["active"] is True
    assert p4096["mode"] == "atomic_w2_n_band_ordered"
    assert p4096["num_bands"] == 2
    assert p4096["band_nt"] == 40
    assert p4096["band_cols"] == 2560
    assert p4096["band_bytes"] == 40 * 1024 * 1024
    assert p4096["band_bytes"] <= tb4.TB4_SLC_CAP_BYTES
    assert p4096["fits_slc"] is True
    assert p4096["extra_w2_weight_reads"] == 0

    # M = 8192: B_n=4, cols=1280, exact 40.00 MiB <= 64 MiB SLC
    p8192 = tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=8192)
    assert p8192["active"] is True
    assert p8192["num_bands"] == 4
    assert p8192["band_nt"] == 20
    assert p8192["band_cols"] == 1280
    assert p8192["band_bytes"] == 40 * 1024 * 1024
    assert p8192["fits_slc"] is True

    # Forced B_n=1 at M=4096 exceeds 64 MiB SLC (80.00 MiB) — flagged fits_slc=False for A/B probe
    p4096_b1 = tb4.resolve_atomic_w2_plan(
        opt_in_nondet_moe_combine=True, num_tokens=4096, forced_num_bands=1
    )
    assert p4096_b1["active"] is True
    assert p4096_b1["band_bytes"] == 80 * 1024 * 1024
    assert p4096_b1["fits_slc"] is False

    # Out-of-range shapes fall back safely to deterministic Track A
    assert tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=1)["reason"] == "shape_out_of_range"
    assert tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=8193)["reason"] == "shape_out_of_range"
    assert tb4.resolve_atomic_w2_plan(opt_in_nondet_moe_combine=True, num_tokens=64, topk=1)["reason"] == "shape_out_of_range"


def test_ane_late_dense_auto_off_under_ced_and_a8_banned() -> None:
    """Dual-ANE T4 late-dense MUST be:
      - OFF by default
      - Strictly auto-OFF whenever CED is active
      - Active ONLY on forced full-40L L <= 4096 or echo=True
      - Strictly forbidden alongside rejected a8_prefill
    """
    # Default OFF
    p_off = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=False,
        total_prompt_len=2048,
        chunk_len=2048,
        is_prefill=True,
        ced_active=False,
    )
    assert p_off["active"] is False
    assert p_off["reason"] == "disabled"
    assert p_off["a8_prefill_enabled"] is False

    # Auto-OFF under CED even when explicitly opted in and L <= 4096 or echo=True
    p_ced = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=4096,
        chunk_len=4096,
        is_prefill=True,
        ced_active=True,
    )
    assert p_ced["active"] is False
    assert p_ced["reason"] == "auto_off_under_ced"

    # Rejected a8_prefill strictly banned
    p_a8 = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=2048,
        chunk_len=2048,
        is_prefill=True,
        ced_active=False,
        a8_prefill=True,
    )
    assert p_a8["active"] is False
    assert p_a8["reason"] == "a8_prefill_banned"
    assert p_a8["a8_prefill_enabled"] is False

    # ModelConfig.validate() rejects opt_in_ane_late_dense + a8_prefill
    bad_cfg = cfg_mod.ModelConfig(opt_in_ane_late_dense=True, a8_prefill=True)
    with pytest.raises(ValueError, match="a8_prefill"):
        bad_cfg.validate()

    # Decode / tiny chunk -> inactive
    p_dec = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=2048,
        chunk_len=1,
        is_prefill=False,
        ced_active=False,
    )
    assert p_dec["active"] is False
    assert p_dec["reason"] == "not_prefill"

    # L > 4096 without echo -> inactive
    p_long = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=16384,
        chunk_len=4096,
        is_prefill=True,
        ced_active=False,
        echo=False,
        last_token_only=True,
    )
    assert p_long["active"] is False
    assert p_long["reason"] == "prompt_exceeds_4k_without_echo"

    # Forced full-40L L <= 4096 -> ACTIVE on L20..L39 dense only
    p_4k = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=4096,
        chunk_len=4096,
        is_prefill=True,
        ced_active=False,
    )
    assert p_4k["active"] is True
    assert p_4k["reason"] == "forced_full_40l_le_4k"
    assert p_4k["target_layers"] == tuple(range(20, 40))
    assert p_4k["dual_ane_dies"] == 2
    assert p_4k["a8_prefill_enabled"] is False

    # Forced full-40L echo=True even at L > 4096 -> ACTIVE on L20..L39 dense
    p_echo = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=8192,
        chunk_len=4096,
        is_prefill=True,
        ced_active=False,
        echo=True,
    )
    assert p_echo["active"] is True
    assert p_echo["reason"] == "forced_full_40l_echo"
    assert p_echo["target_layers"] == tuple(range(20, 40))

    # Runtime unavailable fails closed
    p_unavail = tb4.resolve_ane_late_dense_plan(
        opt_in_ane_late_dense=True,
        total_prompt_len=2048,
        chunk_len=2048,
        is_prefill=True,
        ced_active=False,
        ane_runtime_available=False,
    )
    assert p_unavail["active"] is False
    assert p_unavail["reason"] == "ane_runtime_unavailable"


def test_dual_ane_t4_runner_and_scaled_fp16_numerics() -> None:
    """Verify DualAneT4LateDenseRunner layer/op routing and B_scaled_fp16_tok_ch math."""
    runner = tb4.DualAneT4LateDenseRunner(n_layers=40, ane_available_override=True)
    plan = runner.plan_step(
        opt_in_ane_late_dense=True,
        total_prompt_len=4096,
        chunk_len=4096,
        is_prefill=True,
        ced_active=False,
    )
    assert plan["active"] is True
    assert runner.should_route_layer_op(plan, 19, "wq_a") is False  # L0..L19 untouched
    assert runner.should_route_layer_op(plan, 20, "wq_a") is True   # L20..L39 dense active
    assert runner.should_route_layer_op(plan, 39, "shared_w2") is True
    assert runner.should_route_layer_op(plan, 25, "routed_moe") is False  # Routed MoE never ANE

    off_plan = runner.plan_step(
        opt_in_ane_late_dense=True,
        total_prompt_len=4096,
        chunk_len=4096,
        is_prefill=True,
        ced_active=True,
    )
    assert runner.should_route_layer_op(off_plan, 20, "wq_a") is False

    # Scaled FP16 token-channel projection handles huge outlier magnitudes without Inf/NaN
    rng = np.random.default_rng(20261225)
    x = rng.standard_normal((32, 64)).astype(np.float32) * 500.0
    x[0, 0] = 80000.0  # > FP16 max 65504, must stay finite via token scaling
    w = rng.standard_normal((48, 64)).astype(np.float32) * 0.25
    y_ref = x @ w.T
    y_ane = tb4.scaled_fp16_tok_ch_linear(x, w)
    assert np.isfinite(y_ane).all()
    rel_l2 = float(np.linalg.norm(y_ane - y_ref) / max(float(np.linalg.norm(y_ref)), 1e-12))
    assert rel_l2 < 5e-3

    with pytest.raises(ValueError):
        tb4.scaled_fp16_tok_ch_linear(x, w[:, :32])

    # MIL program & weight blob builder (aligned verbatim with tb4_ane_late_dense.mm)
    mil, blob, w_scale = tb4.build_dual_ane_t4_mil_program(48, 64, 32, w)
    assert "func main<ios18>(tensor<fp16, [1, 64, 1, 32]> x)" in mil
    assert "tensor<fp16, [48, 64, 1, 1]>" in mil
    assert "@model_path/weights/weight_data.bin" in mil
    assert "slice_by_size" not in mil
    assert w_scale.shape == (48,)
    assert blob[0] == 0x01 and blob[4] == 0x02
    magic = struct.unpack_from("<I", blob, 64)[0]
    raw_len, data_off = struct.unpack_from("<QQ", blob, 72)
    assert blob[68] == 0x01
    assert (magic, raw_len, data_off) == (0xDEADBEEF, 48 * 64 * 2, 128)
    assert len(blob) == 128 + 48 * 64 * 2

    # K=5120 overflow guard: worst-case all-ones weights must yield max dot strictly < 32,768 ANE cliff
    peak_k5120_worst = tb4.safe_target_act_peak(5120, 5120.0)
    assert peak_k5120_worst * 5120.0 < 32768.0
    peak_k5120_default = tb4.safe_target_act_peak(5120, 0.0)
    assert peak_k5120_default * 5120.0 < 32768.0
    x_adv = np.full((2, 5120), 100.0, dtype=np.float32)
    w_adv = np.ones((4, 5120), dtype=np.float32)
    y_adv = tb4.scaled_fp16_tok_ch_linear(x_adv, w_adv)
    assert np.isfinite(y_adv).all()
    assert np.allclose(y_adv, 512000.0, rtol=1e-2)

    with pytest.raises(ValueError):
        tb4.build_dual_ane_t4_mil_program(48, 64, 16, w)
    with pytest.raises(ValueError):
        tb4.build_dual_ane_t4_mil_program(16, 64, 32, w)


def test_metal41_engine_tb4_resolve_args_and_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real argparse parsing of omlx/cli.py (defaults False, opt-in True) and engine args."""
    cli_src = CLI_PATH.read_text(encoding="utf-8")
    assert '"--opt-in-nondet-moe-combine"' in cli_src
    assert '"--opt-in-ane-late-dense"' in cli_src
    assert "set_tb4_process_options(" in cli_src

    # Verify CLI defaults are strictly False and not persisted in _has_cli_overrides
    assert '"opt_in_nondet_moe_combine"' not in cli_src.split("def _has_cli_overrides")[1].split("def _migrate_saved_network_auth")[0]
    assert '"opt_in_ane_late_dense"' not in cli_src.split("def _has_cli_overrides")[1].split("def _migrate_saved_network_auth")[0]

    # Real argparse parsing through omlx.cli.main() with serve_command intercepted
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import argparse

    import omlx.cli as cli_mod

    captured: list[argparse.Namespace] = []
    monkeypatch.setattr(cli_mod, "serve_command", lambda parsed: captured.append(parsed))

    monkeypatch.setattr(sys, "argv", ["omlx", "serve"])
    cli_mod.main()
    assert len(captured) == 1
    assert captured[-1].opt_in_nondet_moe_combine is False
    assert captured[-1].opt_in_ane_late_dense is False

    monkeypatch.setattr(sys, "argv", ["omlx", "serve", "--opt-in-nondet-moe-combine"])
    cli_mod.main()
    assert captured[-1].opt_in_nondet_moe_combine is True
    assert captured[-1].opt_in_ane_late_dense is False

    monkeypatch.setattr(
        sys, "argv", ["omlx", "serve", "--opt-in-nondet-moe-combine", "--opt-in-ane-late-dense"]
    )
    cli_mod.main()
    assert captured[-1].opt_in_nondet_moe_combine is True
    assert captured[-1].opt_in_ane_late_dense is True

    # Verify loading.py wires TB-4 flags cleanly and blocks a8_prefill combination
    load_src = LOADING_PATH.read_text(encoding="utf-8")
    assert "opt_in_nondet_moe_combine=None" in load_src
    assert "opt_in_ane_late_dense=None" in load_src
    assert "configure_tb4_opt_in(" in load_src

    # Directly test DeepSeekV41Metal41Engine._resolve_native_tb4_args without touching GPU/MLX
    eng_mod = _load_module_direct("omlx.patches.deepseek_v41.metal41_engine_tb4_test", ENGINE_PATH)
    dummy = types.SimpleNamespace(
        _opt_in_nondet_moe_combine=False,
        _opt_in_ane_late_dense=False,
    )
    resolve = eng_mod.DeepSeekV41Metal41Engine._resolve_native_tb4_args
    configure = eng_mod.DeepSeekV41Metal41Engine.configure_tb4_opt_in

    # Both OFF -> empty dict (zero keys added, zero Track A drift!)
    assert resolve(dummy, {}) == {}

    configure(dummy, opt_in_nondet_moe_combine=True, opt_in_ane_late_dense=False)
    assert dummy._opt_in_nondet_moe_combine is True
    assert dummy._opt_in_ane_late_dense is False
    assert resolve(dummy, {}) == {
        "opt_in_nondet_moe_combine": True,
        "opt_in_ane_late_dense": False,
        "echo": False,
    }
    assert resolve(dummy, {"opt_in_nondet_moe_combine": False}) == {}
    assert resolve(dummy, {"opt_in_nondet_moe_combine": False, "opt_in_ane_late_dense": True, "echo": True}) == {
        "opt_in_nondet_moe_combine": False,
        "opt_in_ane_late_dense": True,
        "echo": True,
    }


def test_tb4_native_metal_and_cpp_symbol_contract() -> None:
    """Verify 1-to-1 ABI/symbol/kernel definitions across C++20 headers, ObjC++, and MSL 4.1."""
    pack_txt = MOE_PACK_H.read_text(encoding="utf-8")
    disp_h_txt = MOE_DISPATCH_H.read_text(encoding="utf-8")
    disp_mm_txt = MOE_DISPATCH_MM.read_text(encoding="utf-8")
    metal_txt = P3_METAL.read_text(encoding="utf-8")
    fwd_h_txt = FWD_H.read_text(encoding="utf-8")
    exec_mm_txt = EXEC_MM.read_text(encoding="utf-8")
    ext_mm_txt = EXT_MM.read_text(encoding="utf-8")

    # C++20 / MSL 4.1 shared helpers & constants in moe_c4_b2_pack.h
    for sym in (
        "kP3FlagAtomicW2Combine",
        "kP3FlagAtomicRezeroBand",
        "kP3AtomicW2M1BandMax",
        "kP3AtomicW2M2BandMax",
        "kP3AtomicW2SlcCapBytes",
        "kP3AtomicW2MaxBandBytes",
        "p3_select_atomic_w2_num_bands",
        "p3_pack_atomic_band_flags",
        "p3_unpack_atomic_band_nt",
        "p3_unpack_atomic_nt64_start",
    ):
        assert sym in pack_txt, f"Missing symbol {sym} in moe_c4_b2_pack.h"

    # All modified/added C++ / ObjC++ symbols in moe_dispatch.{h,mm}
    for sym in (
        "encode_batched",
        "encode_batched_with_shared_w2",
        "v41_p3_run_single_layer_tb4",
        "v41_p3_bench_atomic_w2_slc_ab",
        "V41P3Tb4SlcAbResultC",
    ):
        assert sym in disp_h_txt, f"Missing {sym} in moe_dispatch.h"
        assert sym in disp_mm_txt or sym == "V41P3Tb4SlcAbResultC", f"Missing {sym} in moe_dispatch.mm"

    # All added/modified Metal kernels in p3_moe_c4_b2_nax.metal
    expected_kernels = (
        "p3_moe_count_and_bucket_build",
        "p3_moe_combine_top6_vec",
        "p3_moe_atomic_zero_band",
        "p3_moe_atomic_cast_band",
        "p3_w2_mr4_c4_atomic",
        "p3_w2_mr4_c4_ext_atomic",
        "p3_w2_mr4_b2_atomic",
        "p3_w2_mr4_b2_fp32",
    )
    for kname in expected_kernels:
        assert re.search(rf"\bkernel\s+void\s+{kname}\b", metal_txt), f"Missing kernel {kname}"
    assert "p3_w2_nax_c4_##BM##_atomic" in metal_txt
    assert "p3_w2_nax_c4_ext_##BM##_atomic" in metal_txt
    assert "p3_w2_nax_b2_##BM##_atomic" in metal_txt
    assert "atomic_fetch_add_explicit" in metal_txt

    # Runtime forwarding & strict default=false + truthful Dual-ANE dispatch wiring (NO fake active=true!)
    assert "bool     opt_in_nondet_moe_combine = false;" in fwd_h_txt
    assert "bool     opt_in_ane_late_dense = false;" in fwd_h_txt
    assert "uint32_t tb4_ane_late_dense_dispatches = 0u;" in fwd_h_txt
    assert "double   tb4_ane_ms = 0.0;" in fwd_h_txt
    assert "tb4_atomic_w2_used" in exec_mm_txt
    assert "tb4_ane_late_dense_active = (tb4_ane_late_dense_dispatches > 0u);" in exec_mm_txt
    assert "tb4_ane_late_dense_active = true;" not in exec_mm_txt
    assert "impl_->tb4_ane.run_linear_mtl_shared(" in exec_mm_txt
    assert "impl_->tb4_ane.run_swiglu_pair_mtl_shared(" in exec_mm_txt
    assert '"opt_in_nondet_moe_combine"_a = false' in ext_mm_txt
    assert '"opt_in_ane_late_dense"_a = false' in ext_mm_txt
    assert '"tb4_ane_late_dense_dispatches"' in ext_mm_txt
    assert '"tb4_ane_ms"' in ext_mm_txt
    assert (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "tb4_ane_late_dense.h").is_file()
    assert (REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "tb4_ane_late_dense.mm").is_file()
    assert "p3_unpack_atomic_band_nt(A.flags)" in metal_txt.split("kernel void p3_moe_direct_m16_build")[1].split("kernel void ")[0]


def test_tb4_dequant_mxfp8_and_ane_cpu_parity() -> None:
    """Compile real pure-CPU C++20 MXFP8/SwiGLU/act_quant helpers and verify parity on ALL OSes.

    - On macOS SDK 27.2: compiles the full production `tb4_ane_late_dense.mm` TU (zero stubs).
    - On Linux/non-Darwin CI: compiles the exact same single-source `tb4_ane_late_dense_math.h`
      header via portable C++20 `-Wall -Wextra -Werror` (zero skips!).
    """
    import ctypes
    import shutil
    import subprocess
    import tempfile

    ane_h = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "tb4_ane_late_dense.h"
    ane_mm = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "tb4_ane_late_dense.mm"
    inc_dir = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "include"
    use_darwin_mm = (
        sys.platform == "darwin"
        and Path("/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk").is_dir()
    )
    with tempfile.TemporaryDirectory(prefix="tb4_cpu_mxfp8_") as td:
        td_path = Path(td)
        if use_darwin_mm:
            dylib = td_path / "libtb4_ane_cpu.dylib"
            clang = shutil.which("clang++") or "/usr/bin/clang++"
            subprocess.run(
                [
                    clang,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fobjc-arc",
                    "-fobjc-arc-exceptions",
                    "-shared",
                    "-fPIC",
                    "-isysroot",
                    "/Library/Developer/CommandLineTools/SDKs/MacOSX27.2.sdk",
                    f"-I{inc_dir}",
                    f"-I{ane_h.parent}",
                    str(ane_mm),
                    "-framework",
                    "Foundation",
                    "-framework",
                    "CoreFoundation",
                    "-framework",
                    "IOSurface",
                    "-framework",
                    "Metal",
                    "-o",
                    str(dylib),
                ],
                check=True,
            )
        else:
            cxx = shutil.which("clang++") or shutil.which("g++")
            if cxx is None:
                raise RuntimeError("No C++20 compiler (clang++ or g++) available for TB-4 math parity test")
            shim = td_path / "tb4_math_shim.cpp"
            shim.write_text(
                '#include "tb4_ane_late_dense_math.h"\n'
                'extern "C" {\n'
                "void v41_tb4_dequant_mxfp8_to_f32(const uint8_t* w, const uint8_t* s, uint32_t N, uint32_t K, uint8_t is2d, float* out) {\n"
                "    v41::tb4::dequant_mxfp8_to_f32(w, s, N, K, is2d != 0u, out);\n"
                "}\n"
                "float v41_tb4_round_e4m3_act_quant_host(float a, float sc_f) {\n"
                "    return v41::tb4::round_e4m3_act_quant_host(a, sc_f);\n"
                "}\n"
                "float v41_tb4_safe_target_act_peak(uint32_t K, float l1) {\n"
                "    return v41::tb4::safe_target_act_peak(K, l1);\n"
                "}\n"
                "void v41_tb4_swiglu_quant_host(const uint16_t* g, const uint16_t* u, uint32_t M, uint32_t N, float lim, uint16_t* out) {\n"
                "    v41::tb4::swiglu_act_quant_bf16_host(g, u, M, N, lim, out);\n"
                "}\n"
                "}\n",
                encoding="utf-8",
            )
            dylib = td_path / "libtb4_ane_cpu.so"
            subprocess.run(
                [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                 f"-I{ane_h.parent}", str(shim), "-lm", "-o", str(dylib)],
                check=True,
            )
        lib = ctypes.CDLL(str(dylib))
        lib.v41_tb4_dequant_mxfp8_to_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint8,
            ctypes.c_void_p,
        ]
        lib.v41_tb4_dequant_mxfp8_to_f32.restype = None
        lib.v41_tb4_round_e4m3_act_quant_host.argtypes = [ctypes.c_float, ctypes.c_float]
        lib.v41_tb4_round_e4m3_act_quant_host.restype = ctypes.c_float
        lib.v41_tb4_safe_target_act_peak.argtypes = [ctypes.c_uint32, ctypes.c_float]
        lib.v41_tb4_safe_target_act_peak.restype = ctypes.c_float
        lib.v41_tb4_swiglu_quant_host.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.v41_tb4_swiglu_quant_host.restype = None

        n_dim, k_dim = 64, 64
        rng = np.random.default_rng(7)
        w_u8 = rng.integers(0, 254, size=(n_dim, k_dim), dtype=np.uint8)
        # Avoid E4M3FN NaN byte codes 0x7F and 0xFF (tested explicitly below)
        w_u8 = np.where((w_u8 & 0x7F) == 0x7F, 0x7E, w_u8).astype(np.uint8)
        s2d_u8 = rng.integers(110, 140, size=(n_dim // 32, k_dim // 32), dtype=np.uint8)
        out = np.empty((n_dim, k_dim), dtype=np.float32)
        lib.v41_tb4_dequant_mxfp8_to_f32(
            w_u8.ctypes.data, s2d_u8.ctypes.data, n_dim, k_dim, 1, out.ctypes.data
        )
        # Independent Python reference E4M3FN x UE8M0 (2D scales_is_2d = 1)
        sign = np.where((w_u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
        exp = ((w_u8 >> 3) & 0x0F).astype(np.int32)
        mant = (w_u8 & 0x07).astype(np.float32)
        sc_rows = np.repeat(s2d_u8, 32, axis=0)
        sc_full = np.repeat(sc_rows, 32, axis=1).astype(np.int32) - 127
        ref = np.where(
            exp == 0,
            np.ldexp(sign * (mant * 0.125), -6 + sc_full),
            np.ldexp(sign * (1.0 + mant * 0.125), exp - 7 + sc_full),
        ).astype(np.float32)
        assert np.array_equal(out, ref), f"max diff={float(np.max(np.abs(out - ref)))}"

        # 1D scale layout (scales_is_2d = 0)
        s1d_u8 = rng.integers(110, 140, size=(n_dim, k_dim // 32), dtype=np.uint8)
        out1d = np.empty((n_dim, k_dim), dtype=np.float32)
        lib.v41_tb4_dequant_mxfp8_to_f32(
            w_u8.ctypes.data, s1d_u8.ctypes.data, n_dim, k_dim, 0, out1d.ctypes.data
        )
        sc1d_full = np.repeat(s1d_u8, 32, axis=1).astype(np.int32) - 127
        ref1d = np.where(
            exp == 0,
            np.ldexp(sign * (mant * 0.125), -6 + sc1d_full),
            np.ldexp(sign * (1.0 + mant * 0.125), exp - 7 + sc1d_full),
        ).astype(np.float32)
        assert np.array_equal(out1d, ref1d), "scales_is_2d=0 mismatch"

        # Explicit NaN on sc_u8 == 0xFF and E4M3FN NaN bytes (0x7F / 0xFF), and exact 2^-127 on sc_u8 == 0x00
        edge_w = np.full((1, 32), 0x38, dtype=np.uint8)  # 0x38 == 1.0 in E4M3FN
        edge_w[0, 1] = 0x7F  # +NaN
        edge_w[0, 2] = 0xFF  # -NaN
        edge_out = np.empty((1, 32), dtype=np.float32)

        edge_s_ff = np.array([[0xFF]], dtype=np.uint8)
        lib.v41_tb4_dequant_mxfp8_to_f32(edge_w.ctypes.data, edge_s_ff.ctypes.data, 1, 32, 0, edge_out.ctypes.data)
        assert np.isnan(edge_out).all(), "sc_u8 == 0xFF must return qNaN everywhere"

        edge_s_00 = np.array([[0x00]], dtype=np.uint8)
        lib.v41_tb4_dequant_mxfp8_to_f32(edge_w.ctypes.data, edge_s_00.ctypes.data, 1, 32, 0, edge_out.ctypes.data)
        assert edge_out[0, 0] == np.float32(np.ldexp(1.0, -127))
        assert edge_out[0, 0] > 0.0
        assert np.isnan(edge_out[0, 1]) and np.isnan(edge_out[0, 2])

        # FTZ-immune sc_e == 127 scaling (must NOT zero out!)
        sc_127 = float(np.ldexp(1.0, 127))
        q_pos = float(lib.v41_tb4_round_e4m3_act_quant_host(sc_127, sc_127))
        q_neg = float(lib.v41_tb4_round_e4m3_act_quant_host(-sc_127, sc_127))
        assert q_pos == sc_127, f"sc_e==127 zeroed/corrupted: got {q_pos}"
        assert q_neg == -sc_127, f"sc_e==127 negative corrupted: got {q_neg}"
        assert np.isnan(float(lib.v41_tb4_round_e4m3_act_quant_host(float("nan"), sc_127)))

        # C++ K=5120 overflow guard parity
        c_peak_worst = float(lib.v41_tb4_safe_target_act_peak(5120, 5120.0))
        c_peak_zero = float(lib.v41_tb4_safe_target_act_peak(5120, 0.0))
        assert c_peak_worst == pytest.approx(tb4.safe_target_act_peak(5120, 5120.0))
        assert c_peak_zero == pytest.approx(tb4.safe_target_act_peak(5120, 0.0))
        assert c_peak_worst * 5120.0 < 32768.0

        # SwiGLU swiglu_limit == 0 (unclamped) and g == -Inf / +Inf / extreme values (zero NaN!)
        def _f32_to_bf16(v: np.ndarray) -> np.ndarray:
            u = np.ascontiguousarray(v, dtype=np.float32).view(np.uint32)
            return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

        def _bf16_to_f32(h: np.ndarray) -> np.ndarray:
            return (h.astype(np.uint32) << 16).view(np.float32)

        g_vals = np.zeros(32, dtype=np.float32)
        u_vals = np.full(32, 2.0, dtype=np.float32)
        g_vals[0] = -np.inf
        g_vals[1] = -100.0
        g_vals[2] = 20.0   # exceeds typical limit=10.0, MUST stay unclamped when swiglu_limit==0
        g_vals[3] = 100.0
        u_vals[2] = 25.0   # MUST stay unclamped when swiglu_limit==0
        g_bf = _f32_to_bf16(g_vals)
        u_bf = _f32_to_bf16(u_vals)
        out_sw = np.empty(32, dtype=np.uint16)
        lib.v41_tb4_swiglu_quant_host(
            g_bf.ctypes.data, u_bf.ctypes.data, 1, 32, ctypes.c_float(0.0), out_sw.ctypes.data
        )
        sw_f32 = _bf16_to_f32(out_sw)
        assert np.isfinite(sw_f32).all(), f"Non-finite SwiGLU output: {sw_f32}"
        assert sw_f32[0] == 0.0, f"g=-Inf must yield 0.0, got {sw_f32[0]}"
        assert sw_f32[1] == 0.0, f"g=-100 must yield 0.0, got {sw_f32[1]}"
        assert sw_f32[2] > 400.0, f"swiglu_limit==0 must not clamp g=20,u=25, got {sw_f32[2]}"
        assert sw_f32[3] == pytest.approx(200.0, rel=0.05)

        # Positive swiglu_limit=10.0 clamps g=20 -> 10 and u=25 -> 10
        out_sw_lim = np.empty(32, dtype=np.uint16)
        lib.v41_tb4_swiglu_quant_host(
            g_bf.ctypes.data, u_bf.ctypes.data, 1, 32, ctypes.c_float(10.0), out_sw_lim.ctypes.data
        )
        sw_lim_f32 = _bf16_to_f32(out_sw_lim)
        assert np.isfinite(sw_lim_f32).all()
        assert sw_lim_f32[0] == 0.0
        assert sw_lim_f32[2] == pytest.approx(100.0, rel=0.05)


def test_tb4_cpp20_math_helpers_and_engine_counters() -> None:
    """Compile & execute real C++20 test against tb4_ane_late_dense_math.h (all 8 helpers) + counter contracts."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("No C++20 compiler (clang++ or g++) available for TB-4 math helper test")

    ane_dir = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime"
    ane_math_h = ane_dir / "tb4_ane_late_dense_math.h"
    ane_mm = ane_dir / "tb4_ane_late_dense.mm"
    assert ane_math_h.is_file() and ane_mm.is_file()

    cpp_test = r"""
#include "tb4_ane_late_dense_math.h"
#include <cmath>
#include <cstdio>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "CHECK FAILED line %d: %s\n", __LINE__, #cond); return 1; } } while (0)

int main() {
    using namespace v41::tb4;

    // 1. f32_to_bits
    CHECK(f32_to_bits(1.0f) == 0x3F800000u);
    CHECK(f32_to_bits(-0.0f) == 0x80000000u);

    // 2. bf16_to_f32
    CHECK(bf16_to_f32(0x3F80u) == 1.0f);
    CHECK(bf16_to_f32(0xBF80u) == -1.0f);

    // 3. f32_to_f16_bits & 4. f16_bits_to_f32
    CHECK(f32_to_f16_bits(1.0f) == 0x3C00u);
    CHECK(f32_to_f16_bits(-0.0f) == 0x8000u);
    CHECK(f32_to_f16_bits(100000.0f) == 0x7C00u);
    CHECK((f32_to_f16_bits(NAN) & 0x7C00u) == 0x7C00u);
    CHECK((f32_to_f16_bits(NAN) & 0x03FFu) != 0u);
    CHECK(f16_bits_to_f32(0x3C00u) == 1.0f);
    CHECK(f16_bits_to_f32(0x0001u) == std::ldexp(1.0f, -24));
    CHECK(std::isinf(f16_bits_to_f32(0x7C00u)) && f16_bits_to_f32(0x7C00u) > 0.0f);
    CHECK(std::isnan(f16_bits_to_f32(0x7E00u)));
    const float sub_f = std::ldexp(1.0f, -20);
    CHECK(f16_bits_to_f32(f32_to_f16_bits(sub_f)) == sub_f);

    // 5. act_scale_f32_host
    CHECK(act_scale_f32_host(448.0f) == 1.0f);
    CHECK(act_scale_f32_host(896.0f) == 2.0f);
    CHECK(act_scale_f32_host(0.0f) == std::ldexp(1.0f, -126));

    // 6. fp8_e4m3_to_f32_scaled
    CHECK(fp8_e4m3_to_f32_scaled(0x38u, 127u) == 1.0f);
    CHECK(fp8_e4m3_to_f32_scaled(0x01u, 127u) == std::ldexp(0.125f, -6));
    CHECK(f32_to_bits(fp8_e4m3_to_f32_scaled(0x80u, 127u)) == 0x80000000u);
    CHECK(std::isnan(fp8_e4m3_to_f32_scaled(0x7Fu, 127u)));
    CHECK(std::isnan(fp8_e4m3_to_f32_scaled(0xFFu, 127u)));
    CHECK(std::isnan(fp8_e4m3_to_f32_scaled(0x38u, 0xFFu)));

    // 7. select_ane_seq_bucket (all 7 bucket boundaries)
    CHECK(select_ane_seq_bucket(1u) == 32u);
    CHECK(select_ane_seq_bucket(32u) == 32u);
    CHECK(select_ane_seq_bucket(33u) == 64u);
    CHECK(select_ane_seq_bucket(65u) == 128u);
    CHECK(select_ane_seq_bucket(129u) == 256u);
    CHECK(select_ane_seq_bucket(257u) == 512u);
    CHECK(select_ane_seq_bucket(513u) == 1024u);
    CHECK(select_ane_seq_bucket(1025u) == 2048u);

    // 8. scaled_fp16_tok_ch_linear_cpu (exact outlier-safe dot product)
    const float x[4] = {80000.0f, -2.0f, 3.0f, 4.0f};
    const float w[8] = {
        0.5f, 1.0f, 0.0f, 0.0f,
        -0.25f, 0.0f, 2.0f, 1.0f,
    };
    float y[2] = {0.0f, 0.0f};
    scaled_fp16_tok_ch_linear_cpu(x, w, 1u, 2u, 4u, y);
    CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
    CHECK(std::fabs(y[0] - 39998.0f) / 39998.0f < 1e-2f);
    CHECK(std::fabs(y[1] - (-19990.0f)) / 19990.0f < 1e-2f);

    std::puts("TB4_MATH_8_OK");
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="tb4_math_bin_") as td:
        td_path = Path(td)
        src_path = td_path / "tb4_math_test.cpp"
        bin_path = td_path / "tb4_math_test"
        src_path.write_text(cpp_test, encoding="utf-8")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{ane_dir}", str(src_path), "-lm", "-o", str(bin_path)],
            check=True,
        )
        res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        assert "TB4_MATH_8_OK" in res.stdout

    # DualAneT4Engine telemetry getters: compiled_pair_count & total_eval_pairs
    mm_src = ane_mm.read_text(encoding="utf-8")
    cpc_sig = "uint64_t DualAneT4Engine::compiled_pair_count() const noexcept {"
    tep_sig = "uint64_t DualAneT4Engine::total_eval_pairs() const noexcept {"
    assert cpc_sig in mm_src and tep_sig in mm_src
    cpc_body = mm_src.split(cpc_sig, 1)[1].split("\n}", 1)[0]
    tep_body = mm_src.split(tep_sig, 1)[1].split("\n}", 1)[0]
    assert "std::lock_guard<std::mutex> lk(impl_->mu);" in cpc_body
    assert "return static_cast<uint64_t>(impl_->pairs.size());" in cpc_body
    assert "std::lock_guard<std::mutex> lk(impl_->mu);" in tep_body
    assert "return impl_->eval_pairs_total;" in tep_body

    # DualAneT4Engine public entry contracts: ensure_runtime_ready, run_linear_bf16, run_swiglu_pair_bf16
    err_sig = "bool DualAneT4Engine::ensure_runtime_ready(std::string& err_out) {"
    lin_sig = "bool DualAneT4Engine::run_linear_bf16("
    sw_sig = "bool DualAneT4Engine::run_swiglu_pair_bf16("
    assert err_sig in mm_src and lin_sig in mm_src and sw_sig in mm_src
    err_body = mm_src.split(err_sig, 1)[1].split("\nbool DualAneT4Engine::", 1)[0]
    assert "load_ane_framework_once(impl_->runtime_err)" in err_body
    assert "if (!impl_->runtime_ok)" in err_body
    lin_body = mm_src.split(lin_sig, 1)[1].split("\nbool DualAneT4Engine::", 1)[0]
    assert "M == 0u || N < 2u || (K % 32u) != 0u" in lin_body
    assert "if (!ensure_runtime_ready(err_out)) return false;" in lin_body
    assert "select_ane_seq_bucket(M)" in lin_body
    sw_body = mm_src.split(sw_sig, 1)[1].split("\nbool DualAneT4Engine::", 1)[0]
    assert "M == 0u || N < 32u || (N % 32u) != 0u" in sw_body
    assert "run_linear_bf16(layer_idx, 101u," in sw_body
    assert "run_linear_bf16(layer_idx, 102u," in sw_body
    assert "swiglu_act_quant_bf16_host(" in sw_body


def test_audit_real_code_r22_tb4_all_branches(tmp_path: Path) -> None:
    audit_mod = _load_module_direct("_tb4_audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert audit_mod.check_r22_tb4_opt_in_off_by_default(REPO_ROOT) == []

    # Empty repo root exercises all missing-file skip branches
    assert audit_mod.check_r22_tb4_opt_in_off_by_default(tmp_path) == []

    # Mutated repo triggering every single R22_TB4_OPT_IN_OFF_BY_DEFAULT finding branch
    def _write(rel: str, text: str) -> None:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    _write(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_forward.h",
        "bool opt_in_nondet_moe_combine = true;\nbool opt_in_ane_late_dense = true;\n",
    )
    _write(
        "omlx/native/deepseek_v41_metal41/moe/moe_dispatch.h",
        "bool opt_in_nondet_moe_combine = true;\n",
    )
    _write(
        "omlx/patches/deepseek_v41/config.py",
        "opt_in_nondet_moe_combine: bool = True\nopt_in_ane_late_dense: bool = True\n",
    )
    _write(
        "omlx/patches/deepseek_v41/tb4_opt_in.py",
        "opt_in_nondet_moe_combine: bool = True\nopt_in_ane_late_dense: bool = True\n",
    )
    _write(
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "tb4_ane_late_dense_active = true;\n",
    )
    _write(
        "omlx/cli.py",
        'serve_parser.add_argument("--opt-in-nondet-moe-combine", default=True)\n',
    )
    _write(
        "omlx/native/deepseek_v41_metal41/runtime/v41_metal41_ext.mm",
        '"opt_in_nondet_moe_combine"_a = true;\n',
    )
    _write(
        "omlx/native/deepseek_v41_metal41/runtime/tb4_ane_late_dense_math.h",
        "int s = 127 - sc_e;\n",
    )
    bad_findings = audit_mod.check_r22_tb4_opt_in_off_by_default(tmp_path)
    msgs = "\n".join(f.message for f in bad_findings)
    assert "a8_prefill" in msgs
    assert "auto-OFF under CED" in msgs
    assert "tb4_ane_late_dense_active" in msgs
    assert "Missing CLI flag --opt-in-ane-late-dense" in msgs
    assert "default=False" in msgs
    assert "nanobind TB-4 opt-in flag" in msgs
    assert "sc_e == 127" in msgs
    assert "sc_u8 == 0xFFu" in msgs

    # cli.py syntax error branch
    _write("omlx/cli.py", "def broken(:\n")
    syn_findings = audit_mod.check_r22_tb4_opt_in_off_by_default(tmp_path)
    assert any("Failed to parse omlx/cli.py" in f.message for f in syn_findings)


def test_cli_serve_command_wires_tb4_process_options(tmp_path: Path, monkeypatch) -> None:
    recorded: list[tuple[bool, bool]] = []

    class _StopAfterTb4Error(RuntimeError):
        pass

    class _FakeSocket:
        def close(self) -> None:
            return None

    class _FakeUvicornConfig:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            return None

        def bind_socket(self) -> _FakeSocket:
            return _FakeSocket()

    def _boom_init(*_a: Any, **_kw: Any) -> None:
        raise _StopAfterTb4Error("stop")

    fake_omlx: Any = types.ModuleType("omlx")
    fake_omlx.__path__ = [str(REPO_ROOT / "omlx")]
    fake_settings_mod: Any = types.ModuleType("omlx.settings")
    fake_settings_obj = types.SimpleNamespace(
        server=types.SimpleNamespace(host="127.0.0.1", port=8000, log_level="info", burst_decode_mode="off"),
        base_path=tmp_path,
        cache=types.SimpleNamespace(ane_compile_cache=False),
        huggingface=types.SimpleNamespace(endpoint=""),
        modelscope=types.SimpleNamespace(endpoint=""),
        network=types.SimpleNamespace(http_proxy="", https_proxy="", no_proxy="", ca_bundle=""),
        logging=types.SimpleNamespace(get_log_dir=lambda _bp: tmp_path, retention_days=1),
        memory=types.SimpleNamespace(prefill_memory_guard=False, memory_guard_tier="off"),
        mcp=types.SimpleNamespace(config_path=None),
        to_scheduler_config=_boom_init,
        ensure_directories=lambda: None,
        validate=lambda: [],
        save_cli_overrides=lambda _a: [],
        get_effective_model_dirs=lambda: [],
    )
    fake_settings_mod.GRACEFUL_SHUTDOWN_TIMEOUT_S = 5
    fake_settings_mod.burst_decode_env = lambda *_a, **_kw: {}
    fake_settings_mod.init_settings = lambda *_a, **_kw: fake_settings_obj
    fake_settings_mod.get_settings = lambda: fake_settings_obj
    fake_settings_mod.load_settings = lambda *_a, **_kw: fake_settings_obj
    fake_settings_mod.Settings = object
    fake_settings_obj.server.bind_hosts = ["127.0.0.1"]
    fake_settings_obj.server.access_log = False
    fake_settings_obj.server.log_level = "info"
    fake_settings_obj.server.allowed_origins = []
    fake_settings_obj.server.cors_allow_credentials = False
    fake_settings_obj.server.ssl_certfile = None
    fake_settings_obj.server.ssl_keyfile = None
    fake_settings_obj.server.max_concurrent_requests = 1
    fake_settings_obj.server.enable_admin = False
    fake_settings_obj.server.no_ui = False
    fake_settings_obj.apply_cli_overrides = lambda *_a, **_kw: None
    fake_settings_obj.apply_env_overrides = lambda *_a, **_kw: None
    fake_log_mod: Any = types.ModuleType("omlx.logging_config")
    fake_log_mod.AdminStatsAccessFilter = object
    fake_log_mod.configure_file_logging = lambda *_a, **_kw: None
    fake_log_mod.console_log_level = lambda *_a, **_kw: "INFO"
    fake_log_mod.is_console_handler = lambda *_a, **_kw: False
    fake_ver_mod: Any = types.ModuleType("omlx._version")
    fake_ver_mod.__version__ = "0.8.5"
    fake_pt_mod: Any = types.ModuleType("omlx.process_title")
    fake_pt_mod.set_process_title = lambda *_a, **_kw: None
    fake_int_base: Any = types.ModuleType("omlx.integrations.base")
    fake_int_base.bracket_host = lambda h: h
    fake_server_mod: Any = types.ModuleType("omlx.server")
    fake_server_mod.init_server = _boom_init
    fake_tb4_mod: Any = types.ModuleType("omlx.patches.deepseek_v41.tb4_opt_in")
    fake_tb4_mod.set_tb4_process_options = lambda **kw: recorded.append(
        (bool(kw["opt_in_nondet_moe_combine"]), bool(kw["opt_in_ane_late_dense"]))
    )
    fake_uvicorn: Any = types.ModuleType("uvicorn")
    fake_uvicorn.Config = _FakeUvicornConfig
    fake_config_mod: Any = types.ModuleType("omlx.config")
    fake_config_mod.parse_size = lambda s: s

    for mod_name, mod_obj in (
        ("omlx", fake_omlx),
        ("omlx._version", fake_ver_mod),
        ("omlx.process_title", fake_pt_mod),
        ("omlx.integrations", types.ModuleType("omlx.integrations")),
        ("omlx.integrations.base", fake_int_base),
        ("omlx.logging_config", fake_log_mod),
        ("omlx.settings", fake_settings_mod),
        ("omlx.server", fake_server_mod),
        ("omlx.config", fake_config_mod),
        ("omlx.patches", types.ModuleType("omlx.patches")),
        ("omlx.patches.deepseek_v41", types.ModuleType("omlx.patches.deepseek_v41")),
        ("omlx.patches.deepseek_v41.tb4_opt_in", fake_tb4_mod),
        ("uvicorn", fake_uvicorn),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    spec = importlib.util.spec_from_file_location("omlx.cli", str(CLI_PATH))
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    cli_mod.__package__ = "omlx"
    monkeypatch.setitem(sys.modules, "omlx.cli", cli_mod)
    spec.loader.exec_module(cli_mod)

    # Mock socket/resolve helpers inside cli_mod up to set_tb4_process_options
    monkeypatch.setattr(cli_mod, "_activate_runtimes", lambda _s: None)
    monkeypatch.setattr(cli_mod, "_migrate_saved_network_auth", lambda *_a: None)
    monkeypatch.setattr(cli_mod, "_has_cli_overrides", lambda _a: False)
    monkeypatch.setattr(cli_mod.faulthandler, "enable", lambda **_kw: None)
    monkeypatch.setattr(cli_mod, "resolve_host", lambda h: [h], raising=False)
    monkeypatch.setattr(cli_mod, "load_settings", lambda *_a, **_kw: fake_settings_obj, raising=False)
    args = types.SimpleNamespace(
        model_dir=None,
        port=None,
        host=None,
        log_level=None,
        headless=False,
        opt_in_nondet_moe_combine=True,
        opt_in_ane_late_dense=True,
        mcp_config=None,
    )
    monkeypatch.setattr(
        cli_mod,
        "load_settings",
        lambda *_a, **_kw: fake_settings_obj,
        raising=False,
    )
    with pytest.raises((_StopAfterTb4Error, AttributeError, ImportError, SystemExit)):
        cli_mod.serve_command(args)
    if not recorded:
        # Exercise direct serve_command path using minimal settings attrs discovered dynamically
        args.model_dirs = None
        args.config = None
        args.api_key = None
        args.base_path = None
        args.max_concurrent_requests = None
        args.paged_ssd_cache_dir = None
        args.paged_ssd_cache_max_size = None
        args.hot_cache_max_size = None
        args.hot_cache_enabled = None
        args.memory_guard = None
        args.memory_guard_tier = None
        args.prefill_memory_guard = None
        args.initial_cache_blocks = None
        args.cache_block_size = None
        args.max_context_length = None
        args.max_model_memory = None
        args.max_process_memory = None
        args.allow_origin = None
        args.cors_allow_origins = None
        args.cors_allow_credentials = None
        args.ssl_certfile = None
        args.ssl_keyfile = None
        args.max_num_seqs = None
        args.continuous_batching = None
        args.no_ui = False
        args.verbose = False
        args.access_log = None
        args.no_access_log = False
        args.show_tokens = False
        args.show_metrics = False
        args.keep_alive = None
        args.idle_timeout = None
        args.default_model = None
        args.preload_model = None
        args.auto_reload = False
        args.enable_admin = None
        args.disable_admin = False
        args.no_hf_download = False
        args.hf_token = None
        args.rate_limit = None
        args.request_timeout = None
        args.max_request_body_size = None
        fake_settings_obj.server.bind_hosts = ["127.0.0.1"]
        fake_settings_obj.server.access_log = False
        fake_settings_obj.apply_cli_overrides = lambda *_a, **_kw: None
        with pytest.raises(_StopAfterTb4Error):
            cli_mod.serve_command(args)
    assert recorded == [(True, True)]


def test_loading_py_tb4_opt_in_and_banned_a8_guard(tmp_path: Path, monkeypatch) -> None:
    tb4_mod = _load_module_direct("_tb4_loading_opts", TB4_MOD_PATH)
    cfg_mod = _load_module_direct("_tb4_loading_cfg", CONFIG_PATH)
    configured: list[tuple[bool, bool]] = []

    class _FakeM41Engine:
        def __init__(self, **_kw: Any) -> None:
            return None

        def configure_tb4_opt_in(self, *, opt_in_nondet_moe_combine: bool = False, opt_in_ane_late_dense: bool = False) -> None:
            configured.append((opt_in_nondet_moe_combine, opt_in_ane_late_dense))

        def load_checkpoint_option_a(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise RuntimeError("stop_after_configure")

        def close(self) -> None:
            return None

    fake_mx: Any = types.SimpleNamespace(
        cpu="cpu",
        gpu="gpu",
        default_device=lambda: "gpu",
        eval=lambda *_a: None,
    )
    fake_mlx: Any = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    fake_mlx_utils: Any = types.ModuleType("mlx.utils")
    fake_mlx_utils.tree_flatten = lambda _x: []
    fake_mlxlm_gen: Any = types.ModuleType("mlx_lm.generate")
    fake_mlxlm_gen.wired_limit = lambda *_a, **_kw: None
    fake_tf: Any = types.ModuleType("transformers")
    fake_tf.PreTrainedTokenizerFast = types.SimpleNamespace(
        from_pretrained=lambda _p: types.SimpleNamespace()
    )
    fake_quant_fast: Any = types.SimpleNamespace(oq_a8_available=lambda: True)
    fake_m41_mod: Any = types.ModuleType("omlx.patches.deepseek_v41.metal41_engine")
    fake_m41_mod.DeepSeekV41Metal41Engine = _FakeM41Engine
    fake_m41_mod.find_extension_binary = lambda: Path("/fake/_v41_metal41_ext.so")
    fake_model_mod: Any = types.ModuleType("omlx.patches.deepseek_v41.model")
    fake_model_mod.Model = lambda cfg: types.SimpleNamespace(
        config=cfg,
        language_model=types.SimpleNamespace(set_tokenizer=lambda _t: None),
    )
    fake_proc_mod: Any = types.ModuleType("omlx.patches.deepseek_v41.processing")
    fake_proc_mod.Processor = lambda tok, cfg: types.SimpleNamespace(tokenizer=tok, config=cfg)
    fake_tool_mod: Any = types.ModuleType("omlx.patches.deepseek_v41.tool_parser")
    fake_tool_mod.parse_tool_call = None
    fake_tool_mod.tool_call_end = ""
    fake_tool_mod.tool_call_start = ""
    fake_mtp_mod: Any = types.ModuleType("omlx.patches.mlx_lm_mtp")
    fake_mtp_mod.get_mtp_depth = lambda *_a: 0
    fake_mtp_mod.is_mtp_active = lambda: False

    stubs: dict[str, Any] = {
        "mlx": fake_mlx,
        "mlx.core": fake_mx,
        "mlx.utils": fake_mlx_utils,
        "mlx_lm": types.ModuleType("mlx_lm"),
        "mlx_lm.generate": fake_mlxlm_gen,
        "transformers": fake_tf,
        "omlx": types.ModuleType("omlx"),
        "omlx.custom_kernels": types.ModuleType("omlx.custom_kernels"),
        "omlx.custom_kernels.quant_matmul": types.SimpleNamespace(fast=fake_quant_fast),
        "omlx.oqh": types.ModuleType("omlx.oqh"),
        "omlx.oqh.format": types.ModuleType("omlx.oqh.format"),
        "omlx.oqh.modules": types.SimpleNamespace(from_tensors=None),
        "omlx.patches": types.ModuleType("omlx.patches"),
        "omlx.patches.mlx_lm_mtp": fake_mtp_mod,
        "omlx.patches.deepseek_v41": types.ModuleType("omlx.patches.deepseek_v41"),
        "omlx.patches.deepseek_v41.a8": types.SimpleNamespace(MIN_TOKENS_FLOOR=128, tag_dense_a8=None),
        "omlx.patches.deepseek_v41.config": cfg_mod,
        "omlx.patches.deepseek_v41.convert": types.SimpleNamespace(
            iter_source_weights=None, mxfp8_2d_scale_shape=None, source_engram_tables=lambda *_a: []
        ),
        "omlx.patches.deepseek_v41.dspark": types.SimpleNamespace(make_stages=None),
        "omlx.patches.deepseek_v41.engram": types.SimpleNamespace(engram_ram_promote_enabled=lambda: True),
        "omlx.patches.deepseek_v41.metal41_engine": fake_m41_mod,
        "omlx.patches.deepseek_v41.model": fake_model_mod,
        "omlx.patches.deepseek_v41.processing": fake_proc_mod,
        "omlx.patches.deepseek_v41.quantization": types.SimpleNamespace(QuantizedProjection=object),
        "omlx.patches.deepseek_v41.storage": types.SimpleNamespace(
            DiskEngramEmbedding=object,
            EngramPrefetch=object,
            TensorFile=object,
            decode_array=None,
            load_safetensors_nocache=None,
        ),
        "omlx.patches.deepseek_v41.tb4_opt_in": tb4_mod,
        "omlx.patches.deepseek_v41.tool_parser": fake_tool_mod,
    }
    for name, obj in stubs.items():
        monkeypatch.setitem(sys.modules, name, obj)

    spec = importlib.util.spec_from_file_location("omlx.patches.deepseek_v41.loading", str(LOADING_PATH))
    assert spec is not None and spec.loader is not None
    loading_mod = importlib.util.module_from_spec(spec)
    loading_mod.__package__ = "omlx.patches.deepseek_v41"
    monkeypatch.setitem(sys.modules, spec.name, loading_mod)
    spec.loader.exec_module(loading_mod)

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "omlx_deepseek_v41": {"version": 2},
                "dim": 5120,
                "n_heads": 64,
                "head_dim": 512,
                "n_layers": 2,
                "vision_n_layers": 0,
                "preserve_mtp": False,
                "engram_layer_ids": [],
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")

    # 1. Rejected a8_prefill + opt_in_ane_late_dense raises ValueError
    with pytest.raises(ValueError, match="a8_prefill"):
        loading_mod.load(ckpt, a8_prefill=True, opt_in_ane_late_dense=True, native_metal41_only=True)

    # 2. Explicit opt_in_nondet_moe_combine=True invokes m41_engine.configure_tb4_opt_in
    tb4_mod.set_tb4_process_options(opt_in_nondet_moe_combine=False, opt_in_ane_late_dense=False)
    with pytest.raises(RuntimeError, match="stop_after_configure"):
        loading_mod.load(ckpt, opt_in_nondet_moe_combine=True, native_metal41_only=True)
    assert configured == [(True, False)]

    # 3. Defaults (None, None) keep both OFF and skip configure_tb4_opt_in
    configured.clear()
    with pytest.raises(RuntimeError, match="stop_after_configure"):
        loading_mod.load(ckpt, native_metal41_only=True)
    assert configured == []


def test_metal41_engine_tb4_init_decode_and_prefill_forwarding(monkeypatch) -> None:
    fake_mx: Any = types.SimpleNamespace(bfloat16="bfloat16", float32="float32", array=lambda x: x)
    fake_mlx: Any = types.ModuleType("mlx")
    fake_mlx.core = fake_mx
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    tb3_mod = _load_module_direct(
        "omlx.patches.deepseek_v41.tb3_codecs",
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "tb3_codecs.py",
    )
    tb2_mod = _load_module_direct(
        "omlx.patches.deepseek_v41.turbo_kv_codec",
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "turbo_kv_codec.py",
    )
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.tb3_codecs", tb3_mod)
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.turbo_kv_codec", tb2_mod)

    eng_mod = _load_module_direct("omlx.patches.deepseek_v41._tb4_eng_cov", ENGINE_PATH)
    seen_fwd: list[dict[str, Any]] = []

    class _FakeRuntime:
        def is_ready(self) -> bool:
            return True

        def init_error(self) -> str:
            return ""

        def save_archive(self, _p: str) -> None:
            return None

    fake_ext = types.SimpleNamespace(
        default_device_name=lambda: "M5 Ultra",
        Metal41Runtime=lambda _arch: _FakeRuntime(),
        StepDispatcher=lambda *_a: types.SimpleNamespace(is_ready=lambda: True, init_error=lambda: ""),
    )

    monkeypatch.setattr(eng_mod, "load_v41_metal41_extension", lambda **_kw: fake_ext)
    monkeypatch.setattr(
        eng_mod.DeepSeekV41Metal41Engine,
        "register_shader_file",
        lambda self, *_a, **_kw: None,
    )
    eng = eng_mod.DeepSeekV41Metal41Engine(archive_dir=None, engram_posture="ram_ecf4")
    assert eng._opt_in_nondet_moe_combine is False
    assert eng._opt_in_ane_late_dense is False

    class _FakeIntegrated:
        def has_loaded_weights(self) -> bool:
            return True

        def is_ready(self) -> bool:
            return False

        def forward_step(self, **kw: Any) -> dict[str, Any]:
            seen_fwd.append(dict(kw))
            return {"ok": True, "output_rows": 1, "output_cols": 8, "output_is_bf16": False}

    eng._integrated = _FakeIntegrated()
    eng.grow_kv_slab_if_needed = lambda: None
    eng._prepare_inputs_embeds_u16 = lambda *_a, **_kw: None
    eng.dspark_has_native_mtp = lambda: False
    eng._resolve_cache_slots = lambda _c, b: ([0] * b, False)
    eng.get_slot_pos = lambda _s: -1
    eng._advance_cache_offsets = lambda *_a, **_kw: None
    eng._decode_step_output = lambda _r, shape: np.zeros(shape, dtype=np.float32)

    eng.configure_tb4_opt_in(opt_in_nondet_moe_combine=True, opt_in_ane_late_dense=True)
    # Decode path (L=1)
    eng.forward(np.array([[7]], dtype=np.int32), cache=None)
    assert seen_fwd[-1]["opt_in_nondet_moe_combine"] is True
    assert seen_fwd[-1]["opt_in_ane_late_dense"] is True
    # Prefill path (L=4)
    eng.forward(np.array([[1, 2, 3, 4]], dtype=np.int32), cache=None)
    assert seen_fwd[-1]["opt_in_nondet_moe_combine"] is True
    assert seen_fwd[-1]["opt_in_ane_late_dense"] is True
    # Both OFF omits tb4_args on decode & prefill (covers False branches of `if tb4_args:`)
    eng.configure_tb4_opt_in(opt_in_nondet_moe_combine=False, opt_in_ane_late_dense=False)
    eng.forward(np.array([[7]], dtype=np.int32), cache=None)
    assert "opt_in_nondet_moe_combine" not in seen_fwd[-1]
    eng.forward(np.array([[1, 2, 3, 4]], dtype=np.int32), cache=None)
    assert "opt_in_nondet_moe_combine" not in seen_fwd[-1]


def test_verify_tb4_atomic_w2_slc_ab_script_pure_cpu(tmp_path: Path, monkeypatch) -> None:
    script_path = REPO_ROOT / "scripts" / "verify_tb4_atomic_w2_slc_ab.py"
    mod = _load_module_direct("_tb4_verify_script", script_path)

    assert mod._clangxx_bin()
    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *_a, **_kw: (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pageouts: 0.\nSwapouts: 0.\nPages wired down: 100.\n"
            "Pages occupied by compressor: 50.\n"
        ),
    )
    vm = mod._read_vm_stat()
    assert vm["page_size"] == 16384 and vm["pages_wired"] == 100

    # _gen_zipf_routing and _f32_to_bf16_u16
    ids, wts = mod._gen_zipf_routing(8, 32, 6, seed=42)
    assert ids.shape == (8, 6) and wts.shape == (8, 6)
    bf = mod._f32_to_bf16_u16(np.array([1.0, -2.0], dtype=np.float32))
    assert bf.dtype == np.uint16 and bf.shape == (2,)

    # _build_p3_dylib / _build_ane_dylib with stubbed subprocess.run
    seen_cmds: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: seen_cmds.append(list(cmd)))
    assert mod._build_p3_dylib(tmp_path / "b").name == "libomlx_v41_p3_moe_tb4.dylib"
    assert mod._build_ane_dylib(tmp_path / "b").name == "libomlx_v41_tb4_ane.dylib"
    assert len(seen_cmds) == 2

    # _check_agx3_p3_zero_spill with stubbed check_applegpu_nt
    fake_agx: Any = types.ModuleType("check_applegpu_nt")
    fake_agx.MAX_SHADER_VAL_TGMEM_BYTES = 32768
    fake_agx.find_metal_toolchain_bin = lambda: Path("/fake/tc")
    fake_agx.build_ba_helper = lambda _t: Path("/fake/ba")
    fake_agx.compile_and_analyze_shader = lambda *_a: [
        types.SimpleNamespace(name="k1", stack_bytes=0, gpr=32, tgmem_bytes=4096, note="")
    ]
    orig_spec = importlib.util.spec_from_file_location
    monkeypatch.setattr(
        importlib.util,
        "spec_from_file_location",
        lambda name, loc: types.SimpleNamespace(
            name=name,
            loader=types.SimpleNamespace(exec_module=lambda m: m.__dict__.update(fake_agx.__dict__)),
        )
        if name == "check_applegpu_nt"
        else orig_spec(name, loc),
    )
    monkeypatch.setattr(importlib.util, "module_from_spec", lambda spec: types.ModuleType(spec.name))
    agx_ok, k_cnt, sp_cnt, issues = mod._check_agx3_p3_zero_spill()
    assert agx_ok is True and k_cnt == 1 and sp_cnt == 0 and issues == []

    # _bind_p3_lib / _bind_ane_lib with fake ctypes.CDLL
    class _FakeFn:
        argtypes: Any = None
        restype: Any = None

    class _FakeCdll:
        def __init__(self, _path: str) -> None:
            self._fns: dict[str, _FakeFn] = {}

        def __getattr__(self, name: str) -> _FakeFn:
            return self._fns.setdefault(name, _FakeFn())

    monkeypatch.setattr(ctypes, "CDLL", _FakeCdll)
    assert mod._bind_p3_lib(tmp_path / "p3.dylib") is not None
    assert mod._bind_ane_lib(tmp_path / "ane.dylib") is not None

    # _load_real_layer_moe_tensors / _load_real_layer_mxfp8_2d with stubbed safetensors
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    tensors = {
        "language_model.layers.0.mlp.experts.w1.weight": np.zeros((4, 8), dtype=np.uint8),
        "language_model.layers.0.mlp.experts.w1.scales": np.full((4, 2), 115, dtype=np.uint8),
        "language_model.layers.0.mlp.experts.w3.weight": np.zeros((4, 8), dtype=np.uint8),
        "language_model.layers.0.mlp.experts.w3.scales": np.full((4, 2), 116, dtype=np.uint8),
        "language_model.layers.0.mlp.experts.w2.weight": np.zeros((4, 8), dtype=np.uint8),
        "language_model.layers.0.mlp.experts.w2.scales": np.full((4, 2), 115, dtype=np.uint8),
        "language_model.layers.20.mlp.shared_experts.w1.weight": np.zeros((64, 64), dtype=np.uint8),
        "language_model.layers.20.mlp.shared_experts.w1.scales": np.full((2, 2), 127, dtype=np.uint8),
        "language_model.layers.20.mlp.shared_experts.w3.weight": np.zeros((64, 64), dtype=np.uint8),
        "language_model.layers.20.mlp.shared_experts.w3.scale": np.full((64, 2), 127, dtype=np.uint8),
    }
    wmap = {k: "shard.safetensors" for k in tensors}
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

    class _FakeSafeOpen:
        def __init__(self, _path: str, framework: str = "numpy") -> None:
            self._fw = framework

        def __enter__(self) -> _FakeSafeOpen:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def get_tensor(self, key: str) -> np.ndarray:
            return tensors[key]

    fake_st: Any = types.ModuleType("safetensors")
    fake_st.safe_open = _FakeSafeOpen
    monkeypatch.setitem(sys.modules, "safetensors", fake_st)

    moe_t = mod._load_real_layer_moe_tensors(ckpt, 0, 4)
    assert len(moe_t) == 6
    w1_m, s1_m, n_d, k_d = mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w1")
    assert w1_m.shape == (64, 64) and s1_m.shape == (2, 2) and (n_d, k_d) == (64, 64)
    _, s3_m, _, _ = mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w3")
    assert s3_m.shape == (2, 2)

    # Non-constant per-32-row scale raises ValueError
    tensors["language_model.layers.20.mlp.shared_experts.w3.scale"][1, 0] = 120
    with pytest.raises(ValueError, match="not constant"):
        mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w3")
    tensors["language_model.layers.20.mlp.shared_experts.w3.scale"][1, 0] = 127
    # Shape validation error branches in _load_real_layer_mxfp8_2d
    orig_w1 = tensors["language_model.layers.20.mlp.shared_experts.w1.weight"]
    orig_s1 = tensors["language_model.layers.20.mlp.shared_experts.w1.scales"]
    tensors["language_model.layers.20.mlp.shared_experts.w1.weight"] = np.zeros((4,), dtype=np.uint8)
    with pytest.raises(ValueError, match="2D MXFP8 weight"):
        mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w1")
    tensors["language_model.layers.20.mlp.shared_experts.w1.weight"] = orig_w1
    tensors["language_model.layers.20.mlp.shared_experts.w1.scales"] = np.zeros((2,), dtype=np.uint8)
    with pytest.raises(ValueError, match="2D scale tensor"):
        mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w1")
    tensors["language_model.layers.20.mlp.shared_experts.w1.scales"] = np.zeros((3, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected 2D scale shape"):
        mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w1")
    tensors["language_model.layers.20.mlp.shared_experts.w1.scales"] = orig_s1
    tensors["language_model.layers.20.mlp.shared_experts.w1.weight"] = np.zeros((64, 30), dtype=np.uint8)
    with pytest.raises(ValueError, match="Invalid MXFP8 shape"):
        mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w1")
    tensors["language_model.layers.20.mlp.shared_experts.w1.weight"] = orig_w1
    orig_s3 = tensors["language_model.layers.20.mlp.shared_experts.w3.scale"]
    tensors["language_model.layers.20.mlp.shared_experts.w3.scale"] = np.zeros((64, 1), dtype=np.uint8)
    with pytest.raises(ValueError, match="Expected 1D scale shape"):
        mod._load_real_layer_mxfp8_2d(ckpt, 20, "mlp.shared_experts.w3")
    tensors["language_model.layers.20.mlp.shared_experts.w3.scale"] = orig_s3

    # main() covering C4 + B2 + Dual-ANE linear & swiglu + out-json
    class _FakeP3Lib:
        def v41_p3_create(self, *_a: Any) -> int:
            return 1

        def v41_p3_destroy(self, *_a: Any) -> None:
            return None

        def v41_p3_pso_count(self, *_a: Any) -> int:
            return 34

        def v41_p3_free_buf(self, *_a: Any) -> None:
            return None

        def v41_p3_pack_w13_c4(self, *_a: Any) -> int:
            return 115

        def v41_p3_pack_w2_c4(self, *_a: Any) -> int:
            return 115

        def v41_p3_pack_w13_b2_sparse_dir(self, *_a: Any) -> int:
            p_ptr, p_len = _a[-2], _a[-1]
            p_ptr._obj.value = 1234
            p_len._obj.value = 64
            return 0

        def v41_p3_pack_w2_b2_sparse_dir(self, *_a: Any) -> int:
            p_ptr, p_len = _a[-2], _a[-1]
            p_ptr._obj.value = 5678
            p_len._obj.value = 64
            return 0

        def v41_p3_bench_atomic_w2_slc_ab(self, *_a: Any) -> int:
            res_p = _a[-1]._obj
            res_p.status = 0
            res_p.auto_bands = 2
            res_p.det_repeat_bit_diffs = 0
            res_p.det_median_ms = 2.0
            res_p.det_min_ms = 1.9
            res_p.atomic_b1_median_ms = 1.8
            res_p.atomic_b1_min_ms = 1.7
            res_p.atomic_b2_median_ms = 1.5
            res_p.atomic_b2_min_ms = 1.4
            res_p.b1_rmse = 1e-4
            res_p.b2_rmse = 1e-4
            res_p.b1_rel_l2 = 1e-3
            res_p.b2_rel_l2 = 1e-3
            return 0

    class _FakeAneLib:
        def __init__(self, avail: int = 1) -> None:
            self._avail = avail

        def v41_tb4_ane_available(self) -> int:
            return self._avail

        def v41_tb4_ane_t4_bench_linear(self, *_a: Any) -> int:
            r = _a[-3]._obj
            r.status = 0
            r.seq_bucket = 2048
            r.non_finite_count = 0
            r.dies_used = 2
            r.rel_l2_vs_f32 = 1e-3
            return 0

        def v41_tb4_ane_t4_bench_swiglu_pair(self, *_a: Any) -> int:
            r = _a[-3]._obj
            r.status = 0
            r.seq_bucket = 128
            r.non_finite_count = 0
            r.rel_l2_vs_f32 = 1e-3
            return 0

    monkeypatch.setattr(mod, "_check_agx3_p3_zero_spill", lambda: (True, 10, 0, []))
    monkeypatch.setattr(mod, "_bind_p3_lib", lambda _d: _FakeP3Lib())
    monkeypatch.setattr(mod, "_bind_ane_lib", lambda _d: _FakeAneLib(1))
    monkeypatch.setattr(mod, "_read_vm_stat", lambda: {"page_size": 16384, "pageouts": 0, "swapouts": 0, "pages_wired": 1, "pages_compressed": 1})
    monkeypatch.setattr(
        mod,
        "_load_real_layer_moe_tensors",
        lambda _c, l_idx, n_exp: (
            np.zeros((n_exp, 4), dtype=np.uint8),
            np.full((n_exp, 2), 115 if l_idx == 0 else 100, dtype=np.uint8),
            np.zeros((n_exp, 4), dtype=np.uint8),
            np.full((n_exp, 2), 116 if l_idx == 0 else 140, dtype=np.uint8),
            np.zeros((n_exp, 4), dtype=np.uint8),
            np.full((n_exp, 2), 115 if l_idx == 0 else 140, dtype=np.uint8),
        ),
    )
    out_json = tmp_path / "tb4_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_tb4_atomic_w2_slc_ab.py",
            "--checkpoint",
            str(ckpt),
            "--layers",
            "0,39",
            "--num-experts",
            "8",
            "--ane-m",
            "64",
            "--out-json",
            str(out_json),
        ],
    )
    # Keep fake tile arrays tiny inside pure-CPU test
    orig_empty = np.empty
    monkeypatch.setattr(
        np,
        "empty",
        lambda shape, dtype=np.float64: orig_empty(min(int(shape), 64), dtype=dtype)
        if isinstance(shape, int) and shape > 10000
        else orig_empty(shape, dtype=dtype),
    )
    assert mod.main() == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["overall_ok"] is True
    assert rep["layer_reports"]["L0"]["scale_mode"] == "C4"
    assert rep["layer_reports"]["L39"]["scale_mode"] == "B2"
    assert rep["dual_ane_t4"]["ok"] is True
    assert rep["dual_ane_t4_swiglu_pair"]["ok"] is True

    # Empty --layers fails loudly
    monkeypatch.setattr(sys, "argv", ["verify_tb4_atomic_w2_slc_ab.py", "--layers", " , "])
    with pytest.raises(ValueError, match="at least one layer"):
        mod.main()

    # ANE unavailable branch + validation-only skip-ane branch
    monkeypatch.setattr(mod, "_bind_ane_lib", lambda _d: _FakeAneLib(0))
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_tb4_atomic_w2_slc_ab.py", "--checkpoint", str(ckpt), "--layers", "0", "--num-experts", "8"],
    )
    assert mod.main() == 1
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_tb4_atomic_w2_slc_ab.py", "--checkpoint", str(ckpt), "--layers", "0", "--validation-only", "--skip-ane"],
    )
    assert mod.main() == 0

    # Cover v41_p3_create failure, C4 pack failure, B2 pack failure, and bench rc!=0
    class _FailCreateLib(_FakeP3Lib):
        def v41_p3_create(self, *_a: Any) -> int:
            return 0

    monkeypatch.setattr(mod, "_bind_p3_lib", lambda _d: _FailCreateLib())
    with pytest.raises(RuntimeError, match="v41_p3_create failed"):
        mod.main()

    class _FailC4PackLib(_FakeP3Lib):
        def v41_p3_pack_w13_c4(self, *_a: Any) -> int:
            return int(mod.INVALID_EXP_BASE)

    monkeypatch.setattr(mod, "_bind_p3_lib", lambda _d: _FailC4PackLib())
    with pytest.raises(RuntimeError, match="C4 pack failed"):
        mod.main()

    class _FailB2PackLib(_FakeP3Lib):
        def v41_p3_pack_w13_b2_sparse_dir(self, *_a: Any) -> int:
            return int(mod.INVALID_EXP_BASE)

    monkeypatch.setattr(mod, "_bind_p3_lib", lambda _d: _FailB2PackLib())
    monkeypatch.setattr(
        sys,
        "argv",
        ["verify_tb4_atomic_w2_slc_ab.py", "--checkpoint", str(ckpt), "--layers", "39", "--num-experts", "8", "--skip-ane"],
    )
    with pytest.raises(RuntimeError, match="B2 sparse-dir pack failed"):
        mod.main()

    class _FailBenchLib(_FakeP3Lib):
        def v41_p3_bench_atomic_w2_slc_ab(self, *_a: Any) -> int:
            return 2

    monkeypatch.setattr(mod, "_bind_p3_lib", lambda _d: _FailBenchLib())
    with pytest.raises(RuntimeError, match="v41_p3_bench_atomic_w2_slc_ab"):
        mod.main()
