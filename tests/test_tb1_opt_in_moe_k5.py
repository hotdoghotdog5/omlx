# SPDX-License-Identifier: MIT
"""Pure-CPU unit tests for Track B Pillar TB-1 (`--opt-in-moe-k5-unnorm`).

Strictly Phase A (ZERO Metal GPU / ANE execution):
  1. Verifies default OFF (0.000000% Track A drift) across CLI, ModelSettings,
     VLM loader kwargs, ModelConfig, DeepSeekV41Metal41Engine, and native C++20 ABI.
  2. Verifies `--opt-in-moe-k5-unnorm` & `--opt-in-moe-k5-specdec` via real
     `omlx.cli.main()` argparse parsing, env bridge, and fail-closed secondary
     SpecDec opt-in gating (v3 RT1-D2-22).
  3. Verifies exact unnormalized k=5 math (preserving k=6 normalization denominator
     without renormalizing the top-5 mass) against deterministic float64 reference
     and pure-CPU MLX `fused_gate_fp32` / `Gate` / `MoE` (strictly `mx.cpu`).
  4. Extracts the verbatim `resolve_moe_topk_routing` definition from
     `mhc_gate_multiseq_dispatch.mm`, compiles it with
     `clang++ -std=c++20 -O2 -Wall -Wextra -Werror`, and verifies ABI layout
     (48 B @ offset 28) plus all 32 routing regimes with zero hand-mirroring.
  5. Verifies `formal/silicon/verify_tb1_opt_in_moe_k5.py` end-to-end on pure CPU
     (including single-layer exact parity, Track A identity, gating, cold-SLC A/B,
     and vm_stat safety assertions via an in-memory engine double).
  6. Verifies static wiring across all modified C++/ObjC++/Metal symbols and
     `formal/audit_real_code.py` Rule R22.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

import pytest

from omlx import cli as omlx_cli
from omlx.model_settings import (
    ModelSettings,
    opt_in_moe_k5_specdec_on,
    opt_in_moe_k5_unnorm_on,
)
from omlx.patches.deepseek_v41 import metal41_engine
from omlx.patches.deepseek_v41.config import ModelConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def _load_script_module(mod_name: str, rel_path: str) -> Any:
    """Load a script under formal/ by path without namespace-package mypy clash."""
    spec = importlib.util.spec_from_file_location(mod_name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _numpy_reference_gate_topk(
    logits: Any,
    bias: Any,
    *,
    score_func: str = "sqrtsoftplus",
    topk: int = 6,
    norm_ref_topk: int = 0,
    norm_topk_prob: bool = True,
    gate_temp: float = 1.0,
    route_scale: float = 1.5,
    norm_eps: float = 1e-20,
) -> tuple[Any, Any]:
    """Float64 reference matching p8_gate_fp32_topk (with TB-1 norm_ref_topk)."""
    import numpy as np

    inv_temp = (1.0 / gate_temp) if gate_temp != 0.0 else 1.0
    raw = logits.astype(np.float64) * inv_temp
    if score_func == "softmax":
        m = np.max(raw, axis=-1, keepdims=True)
        e = np.exp(raw - m)
        scores = e / np.sum(e, axis=-1, keepdims=True)
    elif score_func == "sigmoid":
        scores = 1.0 / (1.0 + np.exp(-raw))
    else:
        sp = np.where(
            raw > 20.0,
            raw,
            np.where(raw < -20.0, np.exp(raw), np.log1p(np.exp(raw))),
        )
        scores = np.sqrt(np.maximum(sp, 0.0))

    keys = scores + bias.astype(np.float64)
    ref_k = max(topk, norm_ref_topk)
    n_rows, n_exp = keys.shape
    out_idx = np.zeros((n_rows, topk), dtype=np.int32)
    out_w = np.zeros((n_rows, topk), dtype=np.float64)
    for r in range(n_rows):
        order = sorted(range(n_exp), key=lambda e: (-keys[r, e], e))[:ref_k]
        wsum = sum(scores[r, e] for e in order)
        ns = (
            (route_scale / (wsum + norm_eps))
            if (norm_topk_prob and ref_k > 1)
            else route_scale
        )
        for k in range(topk):
            out_idx[r, k] = order[k]
            out_w[r, k] = scores[r, order[k]] * ns
    return out_idx, out_w


def _extract_resolve_moe_topk_routing_mm() -> str:
    """Extract the verbatim function body from mhc_gate_multiseq_dispatch.mm."""
    mm_src = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(
        encoding="utf-8"
    )
    m = re.search(
        r"(MoeTopkRoutingPlan\s+resolve_moe_topk_routing\s*\([^)]*\)\s*noexcept\s*\{.*?\n\})",
        mm_src,
        re.DOTALL,
    )
    assert m is not None, "resolve_moe_topk_routing missing from dispatch .mm"
    return m.group(1)


def test_default_off_zero_track_a_drift_python_stack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """By default, ALL TB-1 flags are strictly False (0.000000% Track A drift)."""
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)

    ms = ModelSettings()
    assert ms.deepseek_v41_opt_in_moe_k5_unnorm is False
    assert ms.deepseek_v41_opt_in_moe_k5_specdec is False
    assert opt_in_moe_k5_unnorm_on(ms) is False
    assert opt_in_moe_k5_specdec_on(ms) is False

    cfg = ModelConfig(n_activated_experts=6)
    assert cfg.opt_in_moe_k5_unnorm is False
    assert cfg.opt_in_moe_k5_specdec is False
    for is_prefill in (False, True):
        for is_verify in (False, True):
            assert cfg.resolve_moe_topk_routing(
                is_prefill=is_prefill, is_verify=is_verify
            ) == (6, 0, False)


def test_tb1_vlm_load_kwargs_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify omlx.engine.vlm._deepseek_v41_load_kwargs without mlx/mlx_lm/mlx_vlm."""
    fake_mx = _make_stub_mod("mlx.core", attrs={"array": object})
    fake_mlx_pkg = _make_stub_mod("mlx", pkg_path=[], attrs={"core": fake_mx})
    fake_np = _make_stub_mod("numpy")
    vlm_mod = _load_vlm_mod_with_stubs(monkeypatch, fake_mlx_pkg, fake_mx, fake_np)
    load_kwargs_fn = vlm_mod.__dict__["_deepseek_v41_load_kwargs"]

    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)
    kw0 = load_kwargs_fn(ModelSettings())
    assert kw0["opt_in_moe_k5_unnorm"] is False
    assert kw0["opt_in_moe_k5_specdec"] is False

    kw1 = load_kwargs_fn(
        ModelSettings(
            deepseek_v41_opt_in_moe_k5_unnorm=True,
            deepseek_v41_opt_in_moe_k5_specdec=False,
        )
    )
    assert kw1["opt_in_moe_k5_unnorm"] is True
    assert kw1["opt_in_moe_k5_specdec"] is False


def test_tb1_specdec_secondary_gate_and_prefill_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TB-1 activates on R=1 decode only; SpecDec needs secondary opt-in."""
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)

    # 1. Master OFF + secondary ON -> fail-closed OFF everywhere!
    ms_bad = ModelSettings(
        deepseek_v41_opt_in_moe_k5_unnorm=False,
        deepseek_v41_opt_in_moe_k5_specdec=True,
    )
    assert opt_in_moe_k5_unnorm_on(ms_bad) is False
    assert opt_in_moe_k5_specdec_on(ms_bad) is False

    cfg_bad = ModelConfig(
        n_activated_experts=6,
        opt_in_moe_k5_unnorm=False,
        opt_in_moe_k5_specdec=True,
    )
    assert cfg_bad.resolve_moe_topk_routing(is_prefill=False, is_verify=False) == (
        6,
        0,
        False,
    )
    assert cfg_bad.resolve_moe_topk_routing(is_prefill=True, is_verify=True) == (
        6,
        0,
        False,
    )

    # 2. Master ON + secondary OFF -> R=1 decode ONLY (v3 RT1-D2-22 scope)
    ms_r1 = ModelSettings(
        deepseek_v41_opt_in_moe_k5_unnorm=True,
        deepseek_v41_opt_in_moe_k5_specdec=False,
    )
    assert opt_in_moe_k5_unnorm_on(ms_r1) is True
    assert opt_in_moe_k5_specdec_on(ms_r1) is False

    cfg_r1 = ModelConfig(
        n_activated_experts=6,
        opt_in_moe_k5_unnorm=True,
        opt_in_moe_k5_specdec=False,
    )
    assert cfg_r1.resolve_moe_topk_routing(is_prefill=False, is_verify=False) == (
        5,
        6,
        True,
    )
    # is_prefill=False, is_verify=True MUST obey opt_in_moe_k5_specdec.
    assert cfg_r1.resolve_moe_topk_routing(is_prefill=False, is_verify=True) == (
        6,
        0,
        False,
    )
    assert cfg_r1.resolve_moe_topk_routing(is_prefill=True, is_verify=True) == (
        6,
        0,
        False,
    )
    assert cfg_r1.resolve_moe_topk_routing(is_prefill=True, is_verify=False) == (
        6,
        0,
        False,
    )

    # 3. Master ON + secondary ON -> R=1 + SpecDec verify; pure prefill stays k=6!
    ms_sd = ModelSettings(
        deepseek_v41_opt_in_moe_k5_unnorm=True,
        deepseek_v41_opt_in_moe_k5_specdec=True,
    )
    assert opt_in_moe_k5_unnorm_on(ms_sd) is True
    assert opt_in_moe_k5_specdec_on(ms_sd) is True

    cfg_sd = ModelConfig(
        n_activated_experts=6,
        opt_in_moe_k5_unnorm=True,
        opt_in_moe_k5_specdec=True,
    )
    assert cfg_sd.resolve_moe_topk_routing(is_prefill=False, is_verify=False) == (
        5,
        6,
        True,
    )
    assert cfg_sd.resolve_moe_topk_routing(is_prefill=False, is_verify=True) == (
        5,
        6,
        True,
    )
    assert cfg_sd.resolve_moe_topk_routing(is_prefill=True, is_verify=True) == (
        5,
        6,
        True,
    )
    assert cfg_sd.resolve_moe_topk_routing(is_prefill=True, is_verify=False) == (
        6,
        0,
        False,
    )

    # 4. Non-k=6 model (e.g., DSpark MTP topk=3) is NEVER altered by TB-1
    cfg_k3 = ModelConfig(
        n_activated_experts=3,
        opt_in_moe_k5_unnorm=True,
        opt_in_moe_k5_specdec=True,
    )
    assert cfg_k3.resolve_moe_topk_routing(is_prefill=False, is_verify=False) == (
        3,
        0,
        False,
    )


def test_tb1_real_cli_argparse_and_env_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise REAL omlx.cli.main() serve_parser flags and env bridging."""
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)

    captured: list[argparse.Namespace] = []
    monkeypatch.setattr(omlx_cli, "serve_command", captured.append)

    monkeypatch.setattr(sys, "argv", ["omlx", "serve"])
    omlx_cli.main()
    assert captured[-1].opt_in_moe_k5_unnorm is False
    assert captured[-1].opt_in_moe_k5_specdec is False

    monkeypatch.setattr(
        sys,
        "argv",
        ["omlx", "serve", "--opt-in-moe-k5-unnorm", "--opt-in-moe-k5-specdec"],
    )
    omlx_cli.main()
    assert captured[-1].opt_in_moe_k5_unnorm is True
    assert captured[-1].opt_in_moe_k5_specdec is True

    # Orphan --opt-in-moe-k5-specdec must fail fast via parser.error()
    monkeypatch.setattr(sys, "argv", ["omlx", "serve", "--opt-in-moe-k5-specdec"])
    with pytest.raises(SystemExit) as exc_info:
        omlx_cli.main()
    assert exc_info.value.code == 2

    # Env override check on default ModelSettings
    ms = ModelSettings()
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_UNNORM", "1")
    assert opt_in_moe_k5_unnorm_on(ms) is True
    assert opt_in_moe_k5_specdec_on(ms) is False
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_SPECDEC", "1")
    assert opt_in_moe_k5_specdec_on(ms) is True

    # Secondary env var alone must stay fail-closed False
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM")
    assert opt_in_moe_k5_unnorm_on(ms) is False
    assert opt_in_moe_k5_specdec_on(ms) is False


def test_tb1_cli_serve_command_exports_env_flags(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Exercise real serve_command() TB-1 env export lines without binding sockets."""
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)

    class _SentinelStopError(RuntimeError):
        pass

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    fake_uvicorn = types.SimpleNamespace(
        Config=lambda *_a, **_kw: types.SimpleNamespace(
            bind_socket=lambda: types.SimpleNamespace(close=lambda: None)
        ),
        Server=lambda *_a, **_kw: None,
    )
    fake_settings_obj = types.SimpleNamespace(
        base_path=tmp_path,
        cache=types.SimpleNamespace(ane_compile_cache=False),
        server=types.SimpleNamespace(
            log_level="INFO",
            host="127.0.0.1",
            port=0,
            max_concurrent_requests=1,
            enable_cors=False,
            burst_decode_mode="off",
        ),
        logging=types.SimpleNamespace(
            get_log_dir=lambda _bp: log_dir,
            retention_days=1,
        ),
        network=types.SimpleNamespace(
            http_proxy="", https_proxy="", no_proxy="", ca_bundle=""
        ),
        huggingface=types.SimpleNamespace(endpoint=""),
        modelscope=types.SimpleNamespace(endpoint=""),
        memory=types.SimpleNamespace(prefill_memory_guard=False, memory_guard_tier=""),
        mcp=types.SimpleNamespace(config_path=None),
        ensure_directories=lambda: None,
        validate=lambda: [],
        get_effective_model_dirs=lambda: [],
        to_scheduler_config=lambda: (_ for _ in ()).throw(
            _SentinelStopError("reached scheduler")
        ),
    )
    fake_settings_mod = types.SimpleNamespace(
        GRACEFUL_SHUTDOWN_TIMEOUT_S=1,
        burst_decode_env=lambda _s: {},
        init_settings=lambda **_kw: fake_settings_obj,
    )
    fake_logging_mod = types.SimpleNamespace(
        AdminStatsAccessFilter=object,
        configure_file_logging=lambda *_a, **_kw: None,
        console_log_level=lambda *_a, **_kw: 20,
        is_console_handler=lambda *_a, **_kw: False,
    )
    def _stop_init_server(*_a: Any, **_kw: Any) -> None:
        raise _SentinelStopError("reached init_server")

    fake_server_mod = types.SimpleNamespace(
        init_server=_stop_init_server,
        app=object(),
    )
    fake_config_mod = types.SimpleNamespace(parse_size=lambda x: x)
    fake_integrations_base_mod = types.SimpleNamespace(
        bracket_host=lambda h: f"[{h}]" if ":" in h and not h.startswith("[") else h,
    )
    fake_integrations_pkg = types.ModuleType("omlx.integrations")
    fake_integrations_pkg.__dict__["__path__"] = []
    fake_integrations_pkg.__dict__["base"] = fake_integrations_base_mod

    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setitem(sys.modules, "omlx.integrations", fake_integrations_pkg)
    monkeypatch.setitem(
        sys.modules, "omlx.integrations.base", fake_integrations_base_mod
    )
    monkeypatch.setitem(sys.modules, "omlx.settings", fake_settings_mod)
    monkeypatch.setitem(sys.modules, "omlx.logging_config", fake_logging_mod)
    monkeypatch.setitem(sys.modules, "omlx.server", fake_server_mod)
    monkeypatch.setitem(sys.modules, "omlx.config", fake_config_mod)
    monkeypatch.setattr(omlx_cli, "_activate_runtimes", lambda _s: None)
    monkeypatch.setattr(omlx_cli, "_migrate_saved_network_auth", lambda _s, _a: None)
    monkeypatch.setattr(omlx_cli, "_has_cli_overrides", lambda _a: False)
    monkeypatch.setattr(omlx_cli, "_is_local_address", lambda _h: True)
    monkeypatch.setattr(omlx_cli.faulthandler, "enable", lambda **_kw: None)

    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)
    try:
        ns = argparse.Namespace(
            base_path=None,
            headless=False,
            opt_in_moe_k5_unnorm=True,
            opt_in_moe_k5_specdec=True,
            mcp_config=None,
        )
        with pytest.raises(_SentinelStopError):
            omlx_cli.serve_command(ns)

        assert os.environ.get("OMLX_OPT_IN_MOE_K5_UNNORM") == "1"
        assert os.environ.get("OMLX_OPT_IN_MOE_K5_SPECDEC") == "1"
    finally:
        os.environ.pop("OMLX_OPT_IN_MOE_K5_UNNORM", None)
        os.environ.pop("OMLX_OPT_IN_MOE_K5_SPECDEC", None)

    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)
    ns_off = argparse.Namespace(
        base_path=None,
        headless=False,
        opt_in_moe_k5_unnorm=False,
        opt_in_moe_k5_specdec=False,
        mcp_config=None,
    )
    with pytest.raises(_SentinelStopError):
        omlx_cli.serve_command(ns_off)
    assert "OMLX_OPT_IN_MOE_K5_UNNORM" not in os.environ
    assert "OMLX_OPT_IN_MOE_K5_SPECDEC" not in os.environ

    # Direct serve_command call with orphan specdec warns and leaves env unset
    ns_orphan = argparse.Namespace(
        base_path=None,
        headless=False,
        opt_in_moe_k5_unnorm=False,
        opt_in_moe_k5_specdec=True,
        mcp_config=None,
    )
    with (
        caplog.at_level(logging.WARNING, logger="omlx.cli"),
        pytest.raises(_SentinelStopError),
    ):
        omlx_cli.serve_command(ns_orphan)
    assert "OMLX_OPT_IN_MOE_K5_UNNORM" not in os.environ
    assert "OMLX_OPT_IN_MOE_K5_SPECDEC" not in os.environ
    assert "Ignoring --opt-in-moe-k5-specdec" in caplog.text


def test_metal41_engine_configure_opt_in_moe_k5_state_machine() -> None:
    """Verify configure_opt_in_moe_k5 clears stale stoch sig without Metal init."""
    calls: list[tuple[bool, bool]] = []

    class _StubIntegrated:
        def configure_opt_in_moe_k5(self, enabled: bool, allow_specdec: bool) -> None:
            calls.append((enabled, allow_specdec))

    eng = object.__new__(metal41_engine.DeepSeekV41Metal41Engine)
    eng._integrated = _StubIntegrated()
    eng._opt_in_moe_k5_unnorm = False
    eng._opt_in_moe_k5_specdec = False
    eng._v41_stoch_cache_sig = ("stale",)

    assert eng.opt_in_moe_k5_status() == {
        "opt_in_moe_k5_unnorm": False,
        "opt_in_moe_k5_specdec": False,
    }

    # Fail-closed when enabled=False, allow_specdec=True
    eng.configure_opt_in_moe_k5(enabled=False, allow_specdec=True)
    assert eng.opt_in_moe_k5_status() == {
        "opt_in_moe_k5_unnorm": False,
        "opt_in_moe_k5_specdec": False,
    }
    assert eng._v41_stoch_cache_sig is None
    assert calls[-1] == (False, False)

    # Default Track B scope (R=1 only)
    eng._v41_stoch_cache_sig = ("stale2",)
    eng.configure_opt_in_moe_k5(enabled=True, allow_specdec=False)
    assert eng.opt_in_moe_k5_status() == {
        "opt_in_moe_k5_unnorm": True,
        "opt_in_moe_k5_specdec": False,
    }
    assert eng._v41_stoch_cache_sig is None
    assert calls[-1] == (True, False)

    # Full opt-in including SpecDec verify
    eng.configure_opt_in_moe_k5(enabled=True, allow_specdec=True)
    assert eng.opt_in_moe_k5_status() == {
        "opt_in_moe_k5_unnorm": True,
        "opt_in_moe_k5_specdec": True,
    }
    assert calls[-1] == (True, True)


def test_tb1_unnormalized_k5_exact_weight_identity_vs_k6() -> None:
    """TB-1 k=5 unnorm emits exact first 5 experts & un-renormalized k=6 weights."""
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(20261225)
    logits = rng.normal(0.0, 1.2, size=(64, 384)).astype(np.float32)
    bias = rng.normal(0.0, 0.05, size=(384,)).astype(np.float32)

    for sf in ("sqrtsoftplus", "sigmoid", "softmax"):
        idx6, w6 = _numpy_reference_gate_topk(
            logits, bias, score_func=sf, topk=6, norm_ref_topk=0, route_scale=1.5
        )
        idx5_u, w5_u = _numpy_reference_gate_topk(
            logits, bias, score_func=sf, topk=5, norm_ref_topk=6, route_scale=1.5
        )
        idx5_n, w5_n = _numpy_reference_gate_topk(
            logits, bias, score_func=sf, topk=5, norm_ref_topk=0, route_scale=1.5
        )

        assert np.array_equal(idx5_u, idx6[:, :5])
        assert np.array_equal(idx5_n, idx6[:, :5])
        assert np.allclose(w5_u, w6[:, :5], rtol=0.0, atol=1e-15)
        assert np.all(np.sum(w5_u, axis=-1) < 1.5)
        assert np.allclose(np.sum(w6, axis=-1), 1.5, rtol=1e-12, atol=1e-12)
        assert np.allclose(np.sum(w5_n, axis=-1), 1.5, rtol=1e-12, atol=1e-12)
        assert np.all(w5_n > w5_u)


def test_cpp20_p8_gate_params_and_real_dispatch_resolve_moe_topk_routing() -> None:
    """Compile verbatim resolve_moe_topk_routing from .mm with C++20 -Werror."""
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++20 compiler available on PATH")
    assert cxx is not None

    real_fn = _extract_resolve_moe_topk_routing_mm()
    cpp_src = f"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "mhc/mhc_gate_multiseq_dispatch.h"

static_assert(sizeof(P8GateParams) == 48u, "P8GateParams must remain 48 B");
static_assert(offsetof(P8GateParams, norm_ref_topk) == 28u, "norm_ref_topk off 28");

namespace v41::p8 {{
{real_fn}
}} // namespace v41::p8

int main() {{
    for (int pf = 0; pf <= 1; ++pf) {{
        for (int vf = 0; vf <= 1; ++vf) {{
            for (int k5 = 0; k5 <= 1; ++k5) {{
                for (int sd = 0; sd <= 1; ++sd) {{
                    const auto p = v41::p8::resolve_moe_topk_routing(
                        kTopK, pf != 0, vf != 0, k5 != 0, sd != 0);
                    const bool expect_active =
                        (k5 != 0) && (((pf == 0) && (vf == 0)) || ((vf != 0) && (sd != 0)));
                    assert(p.tb1_active == expect_active);
                    assert(p.emit_topk == (expect_active ? 5u : 6u));
                    assert(p.norm_ref_topk == (expect_active ? 6u : 0u));
                    for (uint32_t M : {{1u, 8u, 32u, 192u, 256u, 512u}}) {{
                        assert(M * p.emit_topk <= M * kTopK);
                    }}
                    const auto p3 = v41::p8::resolve_moe_topk_routing(
                        3u, pf != 0, vf != 0, k5 != 0, sd != 0);
                    assert(
                        !p3.tb1_active && p3.emit_topk == 3u && p3.norm_ref_topk == 0u);
                }}
            }}
        }}
    }}
    std::printf("TB1_CPP20_REAL_MM_VERIFY_OK\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory(prefix="v41_tb1_cpp20_") as td:
        src_path = Path(td) / "verify_tb1_abi.cpp"
        bin_path = Path(td) / "verify_tb1_abi"
        src_path.write_text(cpp_src, encoding="utf-8")
        res_build = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(NATIVE_ROOT),
                str(src_path),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_build.returncode == 0, f"C++20 compile failed:\n{res_build.stderr}"
        res_run = subprocess.run(
            [str(bin_path)], capture_output=True, text=True, check=False
        )
        assert res_run.returncode == 0, f"C++20 run failed:\n{res_run.stderr}"
        assert "TB1_CPP20_REAL_MM_VERIFY_OK" in res_run.stdout


def test_verify_tb1_harness_cpu_and_mocked_gpu_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify verify_tb1_opt_in_moe_k5.py CPU mode and full run_gpu_verify flow."""
    np = pytest.importorskip("numpy")
    verify_tb1 = _load_script_module(
        "_tb1_verify_script", "formal/silicon/verify_tb1_opt_in_moe_k5.py"
    )
    cfg_dir = tmp_path / "ckpt"
    cfg_dir.mkdir()
    (cfg_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "n_routed_experts": 384,
                    "num_experts_per_tok": 6,
                    "routed_scaling_factor": 1.5,
                    "norm_topk_prob": True,
                    "vocab_size": 129280,
                }
            }
        ),
        encoding="utf-8",
    )

    def _fake_vm_stat_check_output(cmd: list[str], *_a: Any, **_kw: Any) -> str:
        assert cmd and Path(cmd[0]).name == "vm_stat", f"Unexpected subprocess cmd: {cmd!r}"
        return (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 100000.\n"
            "Pageouts: 0.\n"
            "Swapouts: 0.\n"
            "Pages occupied by compressor: 1024.\n"
        )

    monkeypatch.setattr(
        verify_tb1.subprocess,
        "check_output",
        _fake_vm_stat_check_output,
    )

    cpu_out = tmp_path / "cpu.json"
    rc_cpu = verify_tb1.main(
        ["--cpu-verify-only", "--model-path", str(cfg_dir), "--out-json", str(cpu_out)]
    )
    assert rc_cpu == 0
    assert json.loads(cpu_out.read_text(encoding="utf-8"))["ok"] is True

    with pytest.raises(RuntimeError, match="boom"):
        verify_tb1._require(False, "boom")

    # read_vm_stat() MUST fail closed on missing required counters
    with monkeypatch.context() as mp:
        mp.setattr(
            verify_tb1.subprocess,
            "check_output",
            lambda *_a, **_kw: "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPageouts: 0.\n",
        )
        with pytest.raises(RuntimeError, match="missing required counter"):
            verify_tb1.read_vm_stat()

    freed_slots: list[int] = []
    wt6_zero_tail = False
    raise_in_verify = False

    class _FakeIntegrated:
        def __init__(self, max_layers: int) -> None:
            self._max_layers = max_layers
            self._eng_k5 = False
            self._eng_sd = False
            self._last_idx = np.zeros((1, 6), dtype=np.int32)
            self._last_wt = np.zeros((1, 6), dtype=np.float32)

        def is_ready(self) -> bool:
            return True

        def has_loaded_archive(self) -> bool:
            return True

        def configure_opt_in_moe_k5(self, enabled: bool, allow_sd: bool) -> None:
            self._eng_k5 = bool(enabled)
            self._eng_sd = bool(enabled and allow_sd)

        def opt_in_moe_k5_unnorm_enabled(self) -> bool:
            return self._eng_k5

        def opt_in_moe_k5_specdec_enabled(self) -> bool:
            return self._eng_sd

        def allocate_slot(self) -> int:
            return 0

        def reset_slot(self, _slot: int) -> None:
            return None

        def free_slot(self, slot: int) -> None:
            freed_slots.append(slot)

        def forward_step(
            self,
            *,
            input_ids: list[int],
            is_prefill: bool,
            active_slots: list[int] | None = None,
            seq_lens: list[int] | None = None,
            seq_start_pos: list[int] | None = None,
            seq_slot_ids: list[int] | None = None,
            opt_in_moe_k5_unnorm: bool | None = None,
            opt_in_moe_k5_specdec: bool | None = None,
        ) -> dict[str, Any]:
            _ = (active_slots, seq_lens, seq_start_pos, seq_slot_ids, opt_in_moe_k5_specdec)
            eff_k5 = self._eng_k5 if opt_in_moe_k5_unnorm is None else opt_in_moe_k5_unnorm
            bsz = len(input_ids) if not is_prefill else 1
            active_k5 = eff_k5 and (not is_prefill)
            tk = 5 if active_k5 else 6
            idx6 = np.tile(np.arange(6, dtype=np.int32), (bsz, 1))
            if wt6_zero_tail:
                row = np.array([0.5, 0.3, 0.25, 0.25, 0.2, 0.0], dtype=np.float32)
            else:
                row = np.array([0.5, 0.3, 0.25, 0.2, 0.15, 0.1], dtype=np.float32)
            wt6 = np.tile(row, (bsz, 1))
            if not wt6_zero_tail and bsz > 1:
                wt6[0] = np.array([0.5, 0.3, 0.25, 0.25, 0.2, 0.0], dtype=np.float32)
            self._last_idx = idx6[:, :tk].copy()
            self._last_wt = wt6[:, :tk].copy()
            logits = np.zeros((bsz, 16), dtype=np.float32)
            logits[:, 0] = 2.0 if tk == 6 else 1.8
            return {
                "ok": True,
                "moe_topk_applied": tk,
                "output_array": logits,
                "gpu_ms": 1.0 if tk == 6 else 0.9,
            }

        def step_verify_tree_batch(
            self,
            *,
            input_ids: list[int],
            seq_lens: list[int],
            seq_start_pos: list[int],
            seq_slot_ids: list[int],
            fused_argmax_lse: bool,
            transactional_verify: bool,
            opt_in_moe_k5_unnorm: bool | None,
            opt_in_moe_k5_specdec: bool | None,
        ) -> dict[str, Any]:
            _ = (
                input_ids,
                seq_lens,
                seq_start_pos,
                seq_slot_ids,
                fused_argmax_lse,
                transactional_verify,
            )
            if raise_in_verify:
                raise RuntimeError("injected verify failure")
            eff_k5 = self._eng_k5 if opt_in_moe_k5_unnorm is None else opt_in_moe_k5_unnorm
            eff_sd = self._eng_sd if opt_in_moe_k5_specdec is None else opt_in_moe_k5_specdec
            tk = 5 if (eff_k5 and eff_sd) else 6
            return {"ok": True, "moe_topk_applied": tk}

        def step_speculative_verify_and_draft(
            self,
            *,
            active_slots: list[int],
            draft_tokens: list[int],
            seq_lens: list[int],
            seq_start_pos: list[int],
            k_draft: int,
            opt_in_moe_k5_unnorm: bool | None,
            opt_in_moe_k5_specdec: bool | None,
        ) -> dict[str, Any]:
            _ = (active_slots, draft_tokens, seq_start_pos, k_draft)
            eff_k5 = self._eng_k5 if opt_in_moe_k5_unnorm is None else opt_in_moe_k5_unnorm
            eff_sd = self._eng_sd if opt_in_moe_k5_specdec is None else opt_in_moe_k5_specdec
            is_r1 = all(n == 1 for n in seq_lens)
            tk = 5 if (eff_k5 and (is_r1 or eff_sd)) else 6
            return {"ok": True, "moe_topk_applied": tk}

        def read_scratch_bytes(self, name: str, off: int, nbytes: int) -> bytes:
            arr = self._last_idx if name == "gate_topk_idx" else self._last_wt
            return bytes(arr.tobytes()[off : off + nbytes])

    class _FakeEngine:
        def __init__(self, *, engram_posture: str) -> None:
            _ = engram_posture
            self._integrated: _FakeIntegrated | None = None
            self._has_dspark = False

        def load_checkpoint_option_a(
            self,
            _path: str,
            *,
            promote_engram_to_ram: bool,
            max_layers: int,
            load_dspark_mtp: bool,
        ) -> dict[str, Any]:
            _ = promote_engram_to_ram
            self._has_dspark = bool(load_dspark_mtp)
            self._integrated = _FakeIntegrated(max_layers)
            return {"elapsed_ms": 12.5, "total_resident_bytes": 1 << 30}

        def dspark_has_native_mtp(self) -> bool:
            return self._has_dspark

        def close(self) -> None:
            return None

    gpu_out = tmp_path / "gpu_sim.json"
    args = argparse.Namespace(
        model_path=str(cfg_dir),
        max_layers=4,
        reps=2,
        out_json=gpu_out,
        load_dspark_mtp=True,
    )
    assert (
        verify_tb1.run_gpu_verify(args, engine_cls=_FakeEngine, flush_bytes=4096) == 0
    )
    rec = json.loads(gpu_out.read_text(encoding="utf-8"))
    assert rec["ok"] is True
    assert rec["single_layer_exact_router"]["B1"]["exact_top5_idx_match"] is True
    assert rec["single_layer_exact_router"]["B8"]["wt_max_abs_err"] == 0.0
    assert rec["single_layer_exact_router"]["B8"]["dropped_mass_rows"] == 7
    assert rec["single_layer_exact_router"]["B32"]["exact_top5_idx_match"] is True
    assert rec["specdec_and_prefill_gating"] == {
        "verify_k5_specdec_off_topk": 6,
        "verify_k5_specdec_on_topk": 5,
        "pure_prefill_topk": 6,
    }
    assert rec["per_request_optional_overrides"] == {
        "inherit_engine_on_topk": 5,
        "request_false_override_topk": 6,
        "request_false_bit_diffs_vs_track_a": 0,
        "verify_request_specdec_false_override_topk": 6,
    }
    assert rec["specdec_verify_and_draft_checks"] == {
        "dspark_loaded": True,
        "fast_r1_decode_topk": 5,
        "r2_specdec_off_topk": 6,
        "r2_specdec_on_topk": 5,
    }
    assert rec["vm_stat_deltas"] == {
        "pageouts_delta": 0,
        "swapouts_delta": 0,
        "compressor_delta_gib": 0.0,
        "compressor_abs_gib": round((1024 * 16384) / float(1 << 30), 4),
    }

    # Also cover max_layers=1 without DSpark MTP
    gpu_out_1l = tmp_path / "gpu_sim_1l.json"
    args_1l = argparse.Namespace(
        model_path=str(cfg_dir),
        max_layers=1,
        reps=1,
        out_json=gpu_out_1l,
        load_dspark_mtp=False,
    )
    assert (
        verify_tb1.run_gpu_verify(args_1l, engine_cls=_FakeEngine, flush_bytes=1024)
        == 0
    )
    rec_1l = json.loads(gpu_out_1l.read_text(encoding="utf-8"))
    assert rec_1l["max_layers"] == 1
    assert rec_1l["specdec_verify_and_draft_checks"]["dspark_loaded"] is False

    # Non-vacuous check rejects vacuous all-zero wt6[:, 5]
    wt6_zero_tail = True
    with pytest.raises(RuntimeError, match="non-vacuous check failed"):
        verify_tb1.run_gpu_verify(args_1l, engine_cls=_FakeEngine, flush_bytes=1024)
    wt6_zero_tail = False

    # Slots MUST be freed in try/finally even when an exception fires mid-run
    freed_slots.clear()
    raise_in_verify = True
    with pytest.raises(RuntimeError, match="injected verify failure"):
        verify_tb1.run_gpu_verify(args_1l, engine_cls=_FakeEngine, flush_bytes=1024)
    assert len(freed_slots) == 32

    # AGX3 stack_bytes == 0 gate (fail-closed)
    raise_in_verify = False
    assert (
        verify_tb1.run_gpu_verify(
            args_1l,
            engine_cls=_FakeEngine,
            agx3_verifier=lambda: {
                "shader": "p8_mhc_gate_w0p3v2.metal",
                "name": "p8_gate_fp32_topk",
                "gpr": 17,
                "ureg": 56,
                "stack_bytes": 0,
                "tgmem_bytes": 3248,
                "text_bytes": 3626,
                "note": "",
            },
            flush_bytes=1024,
        )
        == 0
    )
    rec_agx = json.loads(gpu_out_1l.read_text(encoding="utf-8"))
    assert rec_agx["agx3_p8_gate_stats"]["stack_bytes"] == 0
    with pytest.raises(RuntimeError, match="AGX3 stack_bytes != 0"):
        verify_tb1.run_gpu_verify(
            args_1l,
            engine_cls=_FakeEngine,
            agx3_verifier=lambda: {
                "shader": "p8_mhc_gate_w0p3v2.metal",
                "name": "p8_gate_fp32_topk",
                "gpr": 32,
                "ureg": 56,
                "stack_bytes": 64,
                "tgmem_bytes": 3248,
                "text_bytes": 4096,
                "note": "STACK_SPILL=64B",
            },
            flush_bytes=1024,
        )


def test_tb1_static_native_shader_and_symbol_wiring() -> None:
    """Verify Gate 1b symbol-to-test, Metal parity, and audit R22 clean."""
    p8_metal = (NATIVE_ROOT / "shaders" / "p8_mhc_gate_w0p3v2.metal").read_text(
        encoding="utf-8"
    )
    p8_mm = (NATIVE_ROOT / "mhc" / "mhc_gate_multiseq_dispatch.mm").read_text(
        encoding="utf-8"
    )
    exec_mm = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(
        encoding="utf-8"
    )
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(
        encoding="utf-8"
    )
    loading_py = (
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "loading.py"
    ).read_text(encoding="utf-8")

    assert "kernel void p8_gate_fp32_topk(" in p8_metal
    assert "kernel void p8_gate_stage_b(" not in p8_metal
    assert "P.norm_ref_topk > topk" in p8_metal
    assert "for (uint k = 0u; k < ref_topk; ++k)" in p8_metal
    assert "for (uint k = 0u; k < topk; ++k)" in p8_metal
    assert 'build_pso("p8_gate_fp32_topk", nil)' in p8_mm
    stage_b_match = re.search(
        r"bool\s+MhcGateMultiSeqDispatcher::encode_gate_stage_b_mtl4\b.*?return true;",
        p8_mm,
        re.S,
    )
    assert stage_b_match is not None
    assert "setComputePipelineState:impl_->pso_gate_topk" in stage_b_match.group(0)
    gate_mtl4_match = re.search(
        r"bool\s+MhcGateMultiSeqDispatcher::encode_gate_fp32_mtl4\b.*?\n\}",
        p8_mm,
        re.S,
    )
    assert gate_mtl4_match is not None
    assert "return encode_gate_stage_b_mtl4(" in gate_mtl4_match.group(0)
    b1_decode_match = re.search(
        r"if\s*\(\s*is_b1_decode\s*\)\s*\{[\s\S]{0,800}gp\.norm_ref_topk\s*=\s*eff_moe_norm_ref_topk\s*;[\s\S]{0,2500}encode_gate_stage_b_mtl4\s*\(",
        exec_mm,
    )
    assert b1_decode_match is not None

    assert "MoeTopkRoutingPlan resolve_moe_topk_routing(" in p8_mm
    assert "IntegratedForwardEngine::configure_opt_in_moe_k5(" in exec_mm
    assert "IntegratedForwardEngine::opt_in_moe_k5_unnorm_enabled(" in exec_mm
    assert "IntegratedForwardEngine::opt_in_moe_k5_specdec_enabled(" in exec_mm
    assert "IntegratedForwardExecHelpers::run_forward_step_locked(" in exec_mm
    assert "IntegratedForwardEngine::step_speculative_verify_and_draft(" in exec_mm
    assert "IntegratedForwardEngine::profile_b1_stages(" in exec_mm
    assert "std::optional<bool> opt_in_moe_k5_unnorm = std::nullopt;" in (
        NATIVE_ROOT / "runtime" / "v41_integrated_forward.h"
    ).read_text(encoding="utf-8")
    assert "res.moe_topk_applied = eff_moe_topk;" in exec_mm
    assert "eff_moe_topk" in exec_mm
    assert "eff_moe_norm_ref_topk" in exec_mm
    assert "configure_opt_in_moe_k5" in ext_mm
    assert "opt_in_moe_k5_unnorm" in loading_py

    sig = inspect.signature(
        metal41_engine.DeepSeekV41Metal41Engine.configure_opt_in_moe_k5
    )
    assert sig.parameters["enabled"].default is False
    assert sig.parameters["allow_specdec"].default is False

    # Rule R22 real-code audit must return 0 findings on this worktree
    audit_real_code = _load_script_module(
        "_tb1_audit_real_code", "formal/audit_real_code.py"
    )
    assert audit_real_code.check_r22_tb1_opt_in_default_off_and_unnorm(REPO_ROOT) == []

    # Exercise missing-file fail-closed CRITICAL, broken-default, and run_all_checks hook
    with tempfile.TemporaryDirectory(prefix="v41_r22_neg_") as td:
        tmp_root = Path(td)
        bad_cfg = tmp_root / "omlx" / "patches" / "deepseek_v41" / "config.py"
        bad_cfg.parent.mkdir(parents=True)
        bad_cfg.write_text("opt_in_moe_k5_unnorm: bool = True\n", encoding="utf-8")
        neg = audit_real_code.check_r22_tb1_opt_in_default_off_and_unnorm(tmp_root)
        assert any(f.rule == "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM" for f in neg)
        assert any("Missing required TB-1 audited file" in f.message for f in neg)
        assert all(f.severity == "CRITICAL" for f in neg)
        all_empty = audit_real_code.run_all_checks(tmp_root, check_git=False)
        assert any(f.rule == "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM" for f in all_empty)


def test_tb1_stale_native_ext_fails_loudly() -> None:
    """Enabling TB-1 against a pre-TB-1 native extension MUST raise RuntimeError."""

    class _StaleIntegrated:
        def is_ready(self) -> bool:
            return False

        def initialize(self, _n_kv_pages_cap: int, *_codec_args: int) -> dict[str, Any]:
            return {"ok": True}

        def set_engram_mode_hybrid_ssd(self) -> None:
            return None

    eng = metal41_engine.DeepSeekV41Metal41Engine.__new__(
        metal41_engine.DeepSeekV41Metal41Engine
    )
    eng._integrated = _StaleIntegrated()
    eng._engram_posture = "disk_stream"
    eng._opt_in_moe_k5_unnorm = False
    eng._opt_in_moe_k5_specdec = False

    with pytest.raises(RuntimeError, match="configure_opt_in_moe_k5"):
        eng.configure_opt_in_moe_k5(enabled=True, allow_specdec=False)
    assert eng.opt_in_moe_k5_status() == {
        "opt_in_moe_k5_unnorm": False,
        "opt_in_moe_k5_specdec": False,
    }

    # Disabling (enabled=False) on a stale extension remains a safe no-op
    eng.configure_opt_in_moe_k5(enabled=False, allow_specdec=False)
    assert eng.opt_in_moe_k5_status()["opt_in_moe_k5_unnorm"] is False

    # Pre-configured before init_integrated_40l_engine() also fails loudly
    eng._opt_in_moe_k5_unnorm = True
    eng._opt_in_moe_k5_specdec = False
    with pytest.raises(RuntimeError, match="configure_opt_in_moe_k5"):
        eng.init_integrated_40l_engine(n_kv_pages_cap=64)


def test_tb1_hyper_connection_softmax_barrier_and_all_nan_guard() -> None:
    """Verify _GATE_TOPK_SRC softmax WAR barrier, sg_red_sum, and all-NaN gi guard."""
    hc_src = (
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "hyper_connection.py"
    ).read_text(encoding="utf-8")
    assert "threadgroup float sg_red_sum[4];" in hc_src
    assert re.search(
        r"const\s+float\s+rmax\s*=\s*max\(max\(sg_red\[0\],\s*sg_red\[1\]\),\s*max\(sg_red\[2\],\s*sg_red\[3\]\)\);\s*"
        r"threadgroup_barrier\(mem_flags::mem_threadgroup\);",
        hc_src,
    )
    assert "if (lane == 0u) sg_red_sum[sg] = ssum;" in hc_src
    assert (
        "1.0f / (sg_red_sum[0] + sg_red_sum[1] + sg_red_sum[2] + sg_red_sum[3])"
        in hc_src
    )
    assert re.search(
        r"if\s*\(\s*gi\s*==\s*0x7FFFFFFF\s*\|\|\s*gi\s*<\s*0\s*\|\|\s*uint\(\s*gi\s*\)\s*>=\s*N\s*\)\s*\{\s*"
        r"gi\s*=\s*0;\s*\}\s*chosen_idx\[k\]\s*=\s*gi;",
        hc_src,
    )


def test_tb1_verify_p8_gate_agx3_zero_spill_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Directly exercise verify_p8_gate_agx3_zero_spill() across all pass/fail branches."""
    pytest.importorskip("numpy")
    verify_tb1 = _load_script_module(
        "_tb1_verify_agx3_unit", "formal/silicon/verify_tb1_opt_in_moe_k5.py"
    )

    real_spec_from_file = importlib.util.spec_from_file_location
    real_module_from_spec = importlib.util.module_from_spec

    def _run_with_stats(fake_stats: list[Any]) -> dict[str, Any]:
        class _FakeLoader:
            def exec_module(self, mod: Any) -> None:
                mod.find_metal_toolchain_bin = lambda: Path("/fake/metal/bin")
                mod.build_ba_helper = lambda td: Path(td) / "ba_lower"
                mod.compile_and_analyze_shader = lambda *_a, **_kw: fake_stats

        fake_spec = types.SimpleNamespace(loader=_FakeLoader())
        prev_mod = sys.modules.get("_tb1_check_applegpu_nt")
        with monkeypatch.context() as mp:
            mp.setattr(
                importlib.util,
                "spec_from_file_location",
                lambda name, path: fake_spec
                if str(path).endswith("check_applegpu_nt.py")
                else real_spec_from_file(name, path),
            )
            mp.setattr(
                importlib.util,
                "module_from_spec",
                lambda spec: types.SimpleNamespace()
                if spec is fake_spec
                else real_module_from_spec(spec),
            )
            try:
                return dict(verify_tb1.verify_p8_gate_agx3_zero_spill())
            finally:
                if prev_mod is not None:
                    sys.modules["_tb1_check_applegpu_nt"] = prev_mod
                else:
                    sys.modules.pop("_tb1_check_applegpu_nt", None)

    def _stat(**kw: Any) -> Any:
        base = {
            "shader": "p8_mhc_gate_w0p3v2.metal",
            "name": "p8_gate_fp32_topk",
            "gpr": 17,
            "ureg": 56,
            "stack_bytes": 0,
            "tgmem_bytes": 3248,
            "text_bytes": 3700,
            "note": "",
        }
        base.update(kw)
        return types.SimpleNamespace(**base)

    # (a) 0-spill clean pass
    res = _run_with_stats([_stat(), _stat(name="other_kernel")])
    assert res == {
        "shader": "p8_mhc_gate_w0p3v2.metal",
        "name": "p8_gate_fp32_topk",
        "gpr": 17,
        "ureg": 56,
        "stack_bytes": 0,
        "tgmem_bytes": 3248,
        "text_bytes": 3700,
        "note": "",
    }

    # (b) stack_bytes > 0 fail
    with pytest.raises(RuntimeError, match="AGX3 register spill"):
        _run_with_stats([_stat(stack_bytes=64, note="STACK_SPILL=64B")])

    # (c) tgmem_bytes > 16384 fail
    with pytest.raises(RuntimeError, match="exceeds 16384B"):
        _run_with_stats([_stat(tgmem_bytes=16385)])

    # (d) text_bytes <= 128 fail
    with pytest.raises(RuntimeError, match="dead stub"):
        _run_with_stats([_stat(text_bytes=128)])

    # (e) len(gate_stats) != 1 (0 and 2 entries) fail
    with pytest.raises(RuntimeError, match="Expected 1 p8_gate_fp32_topk"):
        _run_with_stats([_stat(name="other_kernel")])
    with pytest.raises(RuntimeError, match="Expected 1 p8_gate_fp32_topk"):
        _run_with_stats([_stat(), _stat()])

    # (f) gpr < 0 fail
    with pytest.raises(RuntimeError, match="failed AGX3 lowering"):
        _run_with_stats([_stat(gpr=-1, note="lower_err")])

    # (g) Missing/unloadable checker spec raises RuntimeError
    with monkeypatch.context() as mp:
        mp.setattr(importlib.util, "spec_from_file_location", lambda *_a, **_kw: None)
        with pytest.raises(RuntimeError, match="Unable to load"):
            verify_tb1.verify_p8_gate_agx3_zero_spill()


def test_tb1_audit_mutate_and_expect_non_vacuous(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Exercise all 4 branches of _mutate_and_expect_rule (non-vacuous baseline + path match)."""
    audit_real_code = _load_script_module(
        "_tb1_audit_mutate_unit", "formal/audit_real_code.py"
    )
    rel = "omlx/patches/deepseek_v41/config.py"
    tgt = tmp_path / rel
    tgt.parent.mkdir(parents=True)
    tgt.write_text("opt_in_moe_k5_unnorm: bool = False\n", encoding="utf-8")
    rule = "R22_TB1_OPT_IN_DEFAULT_OFF_AND_UNNORM"

    # 1. Pre-existing dirty baseline fails closed
    with monkeypatch.context() as mp:
        mp.setattr(
            audit_real_code,
            "run_all_checks",
            lambda *_a, **_kw: [audit_real_code.Finding(rule, "CRITICAL", rel, 1, "dirty")],
        )
        assert (
            audit_real_code._mutate_and_expect_rule(
                tmp_path, "dirty", rel, lambda s: s.replace("False", "True"), rule
            )
            is False
        )

    # 2. No-op mutation fails closed
    with monkeypatch.context() as mp:
        mp.setattr(audit_real_code, "run_all_checks", lambda *_a, **_kw: [])
        assert (
            audit_real_code._mutate_and_expect_rule(
                tmp_path, "noop", rel, lambda s: s, rule
            )
            is False
        )

    # 3. Clean baseline -> mutation caught on matching rel -> True (and restores file)
    calls = {"n": 0}

    def _catch_on_second(*_a: Any, **_kw: Any) -> list[Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return []
        return [audit_real_code.Finding(rule, "CRITICAL", rel, 1, "caught")]

    with monkeypatch.context() as mp:
        mp.setattr(audit_real_code, "run_all_checks", _catch_on_second)
        assert (
            audit_real_code._mutate_and_expect_rule(
                tmp_path, "caught", rel, lambda s: s.replace("False", "True"), rule
            )
            is True
        )
    assert tgt.read_text(encoding="utf-8") == "opt_in_moe_k5_unnorm: bool = False\n"

    # 4. Clean baseline -> finding on wrong path does NOT count as caught -> False
    calls["n"] = 0

    def _wrong_path(*_a: Any, **_kw: Any) -> list[Any]:
        calls["n"] += 1
        if calls["n"] == 1:
            return []
        return [audit_real_code.Finding(rule, "CRITICAL", "other.py", 1, "wrong")]

    with monkeypatch.context() as mp:
        mp.setattr(audit_real_code, "run_all_checks", _wrong_path)
        assert (
            audit_real_code._mutate_and_expect_rule(
                tmp_path, "wrong_path", rel, lambda s: s.replace("False", "True"), rule
            )
            is False
        )


class _Tb1SentinelStopError(RuntimeError):
    pass


def _make_stub_mod(
    name: str,
    *,
    pkg_path: list[str] | None = None,
    attrs: dict[str, Any] | None = None,
) -> types.ModuleType:
    mod = types.ModuleType(name)
    if pkg_path is not None:
        mod.__dict__["__path__"] = pkg_path
    if attrs:
        mod.__dict__.update(attrs)
    return mod


def _import_fresh_with_stubs(
    monkeypatch: pytest.MonkeyPatch,
    mod_name: str,
    stubs: dict[str, types.ModuleType],
) -> Any:
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    saved = sys.modules.pop(mod_name, None)
    try:
        loaded = importlib.import_module(mod_name)
    finally:
        if saved is not None:
            sys.modules[mod_name] = saved
        else:
            sys.modules.pop(mod_name, None)
    return loaded


def _load_vlm_mod_with_stubs(
    monkeypatch: pytest.MonkeyPatch,
    fake_mlx_pkg: types.ModuleType,
    fake_mx: types.ModuleType,
    fake_np: types.ModuleType,
) -> types.ModuleType:
    """Import omlx.engine.vlm with pure-stdlib stubs (no mlx/mlx_lm/mlx_vlm/numpy)."""

    class _StubBaseEngine:
        pass

    vlm_stubs: dict[str, types.ModuleType] = {
        "mlx": fake_mlx_pkg,
        "mlx.core": fake_mx,
        "numpy": fake_np,
        "omlx.api": _make_stub_mod("omlx.api", pkg_path=[]),
        "omlx.api.tool_calling": _make_stub_mod(
            "omlx.api.tool_calling", attrs={"convert_tools_for_template": lambda x: x}
        ),
        "omlx.api.utils": _make_stub_mod(
            "omlx.api.utils",
            attrs={
                "clean_special_tokens": lambda x: x,
                "detect_and_strip_partial": lambda x: x,
                "remove_special_tokens_preserve_whitespace": lambda x: x,
            },
        ),
        "omlx.cache": _make_stub_mod("omlx.cache", pkg_path=[]),
        "omlx.cache.paged_ssd_cache": _make_stub_mod(
            "omlx.cache.paged_ssd_cache",
            attrs={"numerics_revision_for_model": lambda *_a, **_kw: "r0"},
        ),
        "omlx.cache.vision_feature_cache": _make_stub_mod(
            "omlx.cache.vision_feature_cache",
            attrs={"VisionFeatureSSDCache": object},
        ),
        "omlx.exceptions": _make_stub_mod(
            "omlx.exceptions", attrs={"InvalidRequestError": RuntimeError}
        ),
        "omlx.lora_adapters": _make_stub_mod(
            "omlx.lora_adapters", attrs={"apply_adapter": lambda *_a, **_kw: None}
        ),
        "omlx.models": _make_stub_mod("omlx.models", pkg_path=[]),
        "omlx.models.vlm": _make_stub_mod(
            "omlx.models.vlm", attrs={"VLMModelAdapter": object}
        ),
        "omlx.oqh": _make_stub_mod("omlx.oqh", pkg_path=[]),
        "omlx.oqh.format": _make_stub_mod(
            "omlx.oqh.format", attrs={"is_oqh_checkpoint": lambda *_a, **_kw: False}
        ),
        "omlx.patches.qwen35_packed_linear": _make_stub_mod(
            "omlx.patches.qwen35_packed_linear"
        ),
        "omlx.patches.ernie5_5": _make_stub_mod("omlx.patches.ernie5_5", pkg_path=[]),
        "omlx.patches.ernie5_5.loading": _make_stub_mod("omlx.patches.ernie5_5.loading"),
        "omlx.patches.ernie5_5.processing": _make_stub_mod(
            "omlx.patches.ernie5_5.processing", attrs={"TokenizedPrompt": object}
        ),
        "omlx.patches.mlx_vlm_qwen4_exp_compat": _make_stub_mod(
            "omlx.patches.mlx_vlm_qwen4_exp_compat", pkg_path=[]
        ),
        "omlx.patches.mlx_vlm_qwen4_exp_compat.chat": _make_stub_mod(
            "omlx.patches.mlx_vlm_qwen4_exp_compat.chat",
            attrs={"install_segment_chat": lambda *_a, **_kw: None},
        ),
        "omlx.patches.gemma3_prefill_linear": _make_stub_mod(
            "omlx.patches.gemma3_prefill_linear",
            attrs={"apply_gemma3_prefill_linear_patch": lambda *_a, **_kw: None},
        ),
        "omlx.patches.gemma4_audio": _make_stub_mod(
            "omlx.patches.gemma4_audio",
            attrs={"apply_gemma4_audio_patch": lambda *_a, **_kw: None},
        ),
        "omlx.patches.inkling2": _make_stub_mod(
            "omlx.patches.inkling2",
            pkg_path=[],
            attrs={"INKLING2_MODEL_TYPES": ()},
        ),
        "omlx.patches.inkling2.vlm": _make_stub_mod("omlx.patches.inkling2.vlm"),
        "omlx.patches.inkling2.loopcd": _make_stub_mod(
            "omlx.patches.inkling2.loopcd",
            attrs={"apply_loopcd": lambda *_a, **_kw: None},
        ),
        "omlx.patches.mlx_lm_mtp": _make_stub_mod(
            "omlx.patches.mlx_lm_mtp",
            attrs={"drafter_target": lambda *_a, **_kw: None},
        ),
        "omlx.patches.mlx_vlm_minimax_m3_compat": _make_stub_mod(
            "omlx.patches.mlx_vlm_minimax_m3_compat", pkg_path=[]
        ),
        "omlx.patches.mlx_vlm_minimax_m3_compat.a8": _make_stub_mod(
            "omlx.patches.mlx_vlm_minimax_m3_compat.a8"
        ),
        "omlx.patches.mlx_vlm_pixtral_torch_free": _make_stub_mod(
            "omlx.patches.mlx_vlm_pixtral_torch_free",
            attrs={"apply_pixtral_torch_free_patch": lambda *_a, **_kw: None},
        ),
        "omlx.patches.muse_spark": _make_stub_mod(
            "omlx.patches.muse_spark", pkg_path=[]
        ),
        "omlx.patches.muse_spark.model": _make_stub_mod("omlx.patches.muse_spark.model"),
        "omlx.prefill_helper": _make_stub_mod("omlx.prefill_helper", pkg_path=[]),
        "omlx.prefill_helper.adapters": _make_stub_mod(
            "omlx.prefill_helper.adapters",
            attrs={"adapter_for_model": lambda *_a, **_kw: None},
        ),
        "omlx.prefill_helper.manager": _make_stub_mod(
            "omlx.prefill_helper.manager", attrs={"PrefillHelperManager": object}
        ),
        "omlx.reasoning_effort": _make_stub_mod(
            "omlx.reasoning_effort",
            attrs={
                "_fallback_candidate": lambda *_a, **_kw: None,
                "_harmony_effort": lambda *_a, **_kw: None,
                "apply_chat_template_with_reasoning_effort_fallback": lambda *_a, **_kw: None,
            },
        ),
        "omlx.specprefill": _make_stub_mod("omlx.specprefill", pkg_path=[]),
        "omlx.specprefill.draft": _make_stub_mod(
            "omlx.specprefill.draft",
            attrs={"attach_specprefill_draft": lambda *_a, **_kw: None},
        ),
        "omlx.speculative": _make_stub_mod("omlx.speculative", pkg_path=[]),
        "omlx.speculative.dflash": _make_stub_mod(
            "omlx.speculative.dflash",
            attrs={
                "attach_drafter": lambda *_a, **_kw: None,
                "detach_drafter": lambda *_a, **_kw: None,
            },
        ),
        "omlx.speculative.dspine": _make_stub_mod(
            "omlx.speculative.dspine",
            attrs={
                "attach_drafter": lambda *_a, **_kw: None,
                "detach_drafter": lambda *_a, **_kw: None,
            },
        ),
        "omlx.utils.prefix_tokens": _make_stub_mod(
            "omlx.utils.prefix_tokens",
            attrs={
                "MIN_CHARS": 1,
                "encode_prompt": lambda *_a, **_kw: [],
                "prefix_token_cache_for": lambda *_a, **_kw: None,
            },
        ),
        "omlx.utils.image": _make_stub_mod(
            "omlx.utils.image",
            attrs={
                "compute_per_image_hashes": lambda *_a, **_kw: [],
                "extract_images_from_messages": lambda *_a, **_kw: [],
                "extract_media_from_messages": lambda *_a, **_kw: [],
                "image_hash_prefixes": lambda *_a, **_kw: [],
            },
        ),
        "omlx.utils.sampling": _make_stub_mod(
            "omlx.utils.sampling",
            attrs={"seed_request_stream": lambda *_a, **_kw: None},
        ),
        "omlx.utils.video": _make_stub_mod(
            "omlx.utils.video",
            attrs={
                "NATIVE_VIDEO_MODEL_TYPES": (),
                "attach_native_video_processor": lambda *_a, **_kw: None,
                "estimate_native_video_tokens": lambda *_a, **_kw: 0,
                "expand_video_parts": lambda *_a, **_kw: [],
                "native_video_token_count": lambda *_a, **_kw: 0,
                "probe_video": lambda *_a, **_kw: None,
                "write_video_data_uri": lambda *_a, **_kw: "",
            },
        ),
        "omlx.engine.base": _make_stub_mod(
            "omlx.engine.base",
            attrs={
                "BaseEngine": _StubBaseEngine,
                "GenerationOutput": object,
                "_clear_teardown_references": lambda *_a, **_kw: None,
                "_close_engine_core": lambda *_a, **_kw: None,
                "_run_scheduler_preflight_with_cleanup_retry": lambda *_a, **_kw: None,
                "_warn_scheduler_unreachable_once": lambda *_a, **_kw: None,
            },
        ),
        "omlx.engine.lfm3_realtime": _make_stub_mod(
            "omlx.engine.lfm3_realtime", attrs={"LFM3VoiceBackend": object}
        ),
        "omlx.engine.lfm3_speech": _make_stub_mod(
            "omlx.engine.lfm3_speech",
            attrs={"SPEECH_MODEL_TYPES": (), "LFM3Speech": object},
        ),
        "omlx.engine.qwen3_omni_realtime": _make_stub_mod(
            "omlx.engine.qwen3_omni_realtime", attrs={"Qwen3OmniVoiceBackend": object}
        ),
        "omlx.engine.realtime_voice": _make_stub_mod(
            "omlx.engine.realtime_voice",
            attrs={"RealtimeVoiceError": RuntimeError, "RealtimeVoiceSession": object},
        ),
        "omlx.engine": _make_stub_mod(
            "omlx.engine", pkg_path=[str(REPO_ROOT / "omlx" / "engine")]
        ),
    }
    loaded: types.ModuleType = _import_fresh_with_stubs(
        monkeypatch, "omlx.engine.vlm", vlm_stubs
    )
    return loaded


def test_tb1_metal41_engine_init_and_configure_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover metal41_engine.py lines 574-575 (__init__) and 1133 (init_integrated_40l_engine)."""
    cfg_calls: list[tuple[bool, bool]] = []

    class _FakeRuntime:
        def __init__(self, _arc: str) -> None:
            return None

        def is_ready(self) -> bool:
            return True

        def has_loaded_archive(self) -> bool:
            return True

    class _FakeIntegrated:
        def __init__(self, _rt: object, _root: str) -> None:
            self._ready = False

        def is_ready(self) -> bool:
            return self._ready

        def initialize(self, _cap: int, *_codec_args: int) -> dict[str, Any]:
            self._ready = True
            return {"ok": True}

        def configure_opt_in_moe_k5(self, enabled: bool, allow_sd: bool) -> None:
            cfg_calls.append((enabled, allow_sd))

    class _FakeDispatcher:
        def __init__(self, _rt: object, _scratch: int) -> None:
            return None

        def is_ready(self) -> bool:
            return True

        def has_loaded_archive(self) -> bool:
            return True

    fake_ext = types.SimpleNamespace(
        Metal41Runtime=_FakeRuntime,
        IntegratedForwardEngine=_FakeIntegrated,
        StepDispatcher=_FakeDispatcher,
        default_device_name=lambda: "M5 Ultra",
    )
    monkeypatch.setattr(
        metal41_engine, "load_v41_metal41_extension", lambda **_kw: fake_ext
    )
    monkeypatch.setattr(
        metal41_engine.DeepSeekV41Metal41Engine,
        "register_shader_file",
        lambda *_a, **_kw: None,
    )
    eng = metal41_engine.DeepSeekV41Metal41Engine(engram_posture="ram_ecf4")
    try:
        assert eng._opt_in_moe_k5_unnorm is False
        assert eng._opt_in_moe_k5_specdec is False

        eng.configure_opt_in_moe_k5(enabled=True, allow_specdec=True)
        summary = eng.init_integrated_40l_engine(n_kv_pages_cap=1024)
        assert summary["ok"] is True
        assert cfg_calls == [(True, True)]
    finally:
        eng._phase2_executor.shutdown(wait=True)


def test_tb1_decode_fused_hyper_connection_vlm_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover decode_fused.py:3274-3275, hyper_connection.py:1259,1283-1288, vlm.py:1779,1813-1814."""

    def _arr_shape(data: object) -> tuple[int, ...]:
        if isinstance(data, list):
            if not data:
                return (0,)
            return (len(data),) + _arr_shape(data[0])
        return ()

    def _arr_size(shape: tuple[int, ...]) -> int:
        sz = 1
        for d in shape:
            sz *= d
        return sz

    def _map_nested(data: object, fn) -> object:
        if isinstance(data, list):
            return [_map_nested(v, fn) for v in data]
        return fn(data)

    def _list_depth(x: object) -> int:
        if isinstance(x, list) and x:
            return 1 + _list_depth(x[0])
        return 1 if isinstance(x, list) else 0

    def _zip_nested(a: object, b: object, fn) -> object:
        da, db = _list_depth(a), _list_depth(b)
        if isinstance(a, list) and da > db:
            return [_zip_nested(x, b, fn) for x in a]
        if isinstance(b, list) and db > da:
            return [_zip_nested(a, y, fn) for y in b]
        if isinstance(a, list) and isinstance(b, list):
            if len(b) == 1 and len(a) != 1:
                return [_zip_nested(x, b[0], fn) for x in a]
            if len(a) == 1 and len(b) != 1:
                return [_zip_nested(a[0], y, fn) for y in b]
            return [_zip_nested(x, y, fn) for x, y in zip(a, b)]
        return fn(a, b)

    class _FakeMxArr:
        def __init__(self, data: object, dtype: str = "float32") -> None:
            self.data = data
            self.shape = _arr_shape(data)
            self.dtype = dtype
            self.size = _arr_size(self.shape)

        def astype(self, dt: str) -> _FakeMxArr:
            return _FakeMxArr(self.data, dt)

        def __getattr__(self, name: str) -> _FakeMxArr:
            if name == "T":
                assert len(self.shape) == 2 and isinstance(self.data, list)
                rows, cols = self.shape
                return _FakeMxArr(
                    [[self.data[r][c] for r in range(rows)] for c in range(cols)],
                    self.dtype,
                )
            raise AttributeError(name)

        def __matmul__(self, other: _FakeMxArr) -> _FakeMxArr:
            assert len(other.shape) == 2 and isinstance(other.data, list)
            k_dim, n_out = other.shape
            wt = other.data

            def _mv(vec: list[float]) -> list[float]:
                return [
                    sum(float(vec[k]) * float(wt[k][j]) for k in range(k_dim))
                    for j in range(n_out)
                ]

            def _mm(node: object) -> object:
                assert isinstance(node, list)
                if node and isinstance(node[0], list):
                    return [_mm(sub) for sub in node]
                return _mv(node)

            return _FakeMxArr(_mm(self.data), "float32")

        def __truediv__(self, other: object) -> _FakeMxArr:
            rhs = other.data if isinstance(other, _FakeMxArr) else other
            return _FakeMxArr(_zip_nested(self.data, rhs, lambda a, b: a / b), "float32")

        def __add__(self, other: object) -> _FakeMxArr:
            rhs = other.data if isinstance(other, _FakeMxArr) else other
            return _FakeMxArr(_zip_nested(self.data, rhs, lambda a, b: a + b), "float32")

        def __neg__(self) -> _FakeMxArr:
            return _FakeMxArr(_map_nested(self.data, lambda a: -a), self.dtype)

        def __mul__(self, other: object) -> _FakeMxArr:
            rhs = other.data if isinstance(other, _FakeMxArr) else other
            return _FakeMxArr(_zip_nested(self.data, rhs, lambda a, b: a * b), "float32")

        def __getitem__(self, key: object) -> _FakeMxArr:
            if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis:
                sel = key[1]
                if sel is None:
                    return _FakeMxArr(_map_nested(self.data, lambda v: [v]), self.dtype)
                if isinstance(sel, slice):

                    def _sl(node: object) -> object:
                        assert isinstance(node, list)
                        if node and isinstance(node[0], list):
                            return [_sl(sub) for sub in node]
                        return node[sel]

                    return _FakeMxArr(_sl(self.data), self.dtype)
            raise TypeError(f"Unsupported key: {key!r}")

    def _last_axis_op(arr: _FakeMxArr, fn) -> _FakeMxArr:
        def _walk(node: object) -> object:
            assert isinstance(node, list)
            if node and isinstance(node[0], list):
                return [_walk(sub) for sub in node]
            return fn(node)

        return _FakeMxArr(_walk(arr.data), "float32")

    def _softmax(x: _FakeMxArr, _axis: int) -> _FakeMxArr:
        def _sm(row: list[float]) -> list[float]:
            m = max(row)
            exps = [math.exp(v - m) for v in row]
            s = sum(exps)
            return [e / s for e in exps]

        return _last_axis_op(x, _sm)

    def _argsort(x: _FakeMxArr, axis: int = -1) -> _FakeMxArr:
        _ = axis
        return _last_axis_op(
            x, lambda row: sorted(range(len(row)), key=lambda i: (row[i], i))
        )

    def _take_along_axis(x: _FakeMxArr, idx: _FakeMxArr, _axis: int) -> _FakeMxArr:
        def _walk(xv: object, iv: object) -> object:
            assert isinstance(xv, list) and isinstance(iv, list)
            if xv and isinstance(xv[0], list):
                return [_walk(a, b) for a, b in zip(xv, iv)]
            return [xv[int(j)] for j in iv]

        return _FakeMxArr(_walk(x.data, idx.data), "float32")

    def _sum_last(x: _FakeMxArr, _axis: int, keepdims: bool = False) -> _FakeMxArr:
        def _walk(xv: object) -> object:
            assert isinstance(xv, list)
            if xv and isinstance(xv[0], list):
                return [_walk(a) for a in xv]
            s = sum(xv)
            return [s] if keepdims else s

        return _FakeMxArr(_walk(x.data), "float32")

    def _where(mask: _FakeMxArr, a: _FakeMxArr, b: _FakeMxArr) -> _FakeMxArr:
        def _walk(mv: object, av: object, bv: object) -> object:
            assert isinstance(mv, list)
            if mv and isinstance(mv[0], list):
                return [
                    _walk(m, x if isinstance(av, list) and av and isinstance(av[0], list) else av, y if isinstance(bv, list) and bv and isinstance(bv[0], list) else bv)
                    for m, x, y in zip(mv, av if isinstance(av, list) and av and isinstance(av[0], list) else [av] * len(mv), bv if isinstance(bv, list) and bv and isinstance(bv[0], list) else [bv] * len(mv))
                ]
            flag = bool(mv[0]) if mv else False
            return av if flag else bv

        return _FakeMxArr(_walk(mask.data, a.data, b.data), "float32")

    fake_mx = _make_stub_mod(
        "mlx.core",
        attrs={
            "cpu": "cpu",
            "gpu": "gpu",
            "bfloat16": "bfloat16",
            "float32": "float32",
            "array": _FakeMxArr,
            "default_device": lambda: "cpu",
            "softmax": _softmax,
            "sigmoid": lambda x: _FakeMxArr(
                _map_nested(x.data, lambda v: 1.0 / (1.0 + math.exp(-v))), "float32"
            ),
            "sqrt": lambda x: _FakeMxArr(
                _map_nested(x.data, lambda v: math.sqrt(v)), "float32"
            ),
            "logaddexp": lambda x, y: _FakeMxArr(
                _zip_nested(
                    x.data,
                    y.data if isinstance(y, _FakeMxArr) else y,
                    lambda a, b: max(a, b) + math.log1p(math.exp(-abs(a - b))),
                ),
                "float32",
            ),
            "where": _where,
            "argsort": _argsort,
            "take_along_axis": _take_along_axis,
            "sum": _sum_last,
        },
    )
    fake_np = _make_stub_mod("numpy")
    fake_mlx_pkg = _make_stub_mod("mlx", pkg_path=[], attrs={"core": fake_mx})
    fake_v41_pkg = _make_stub_mod(
        "omlx.patches.deepseek_v41",
        pkg_path=[str(REPO_ROOT / "omlx" / "patches" / "deepseek_v41")],
    )

    df_stubs: dict[str, types.ModuleType] = {
        "mlx": fake_mlx_pkg,
        "mlx.core": fake_mx,
        "numpy": fake_np,
        "omlx.patches.deepseek_v41": fake_v41_pkg,
        "omlx.patches.deepseek_v41.decode_layer": _make_stub_mod(
            "omlx.patches.deepseek_v41.decode_layer"
        ),
        "omlx.patches.deepseek_v41.decode_moe": _make_stub_mod(
            "omlx.patches.deepseek_v41.decode_moe"
        ),
        "omlx.patches.deepseek_v41.growth": _make_stub_mod(
            "omlx.patches.deepseek_v41.growth"
        ),
        "omlx.patches.deepseek_v41.convert": _make_stub_mod(
            "omlx.patches.deepseek_v41.convert",
            attrs={
                "expand_2d_mxfp8_scales_for_dequant": lambda *_a, **_kw: None,
                "is_mxfp8_2d_scale_tensor": lambda *_a, **_kw: False,
            },
        ),
        "omlx.patches.deepseek_v41.kernels": _make_stub_mod(
            "omlx.patches.deepseek_v41.kernels",
            attrs={
                "block_max_select_rows": lambda *_a, **_kw: None,
                "index_select": lambda *_a, **_kw: None,
                "index_select_rows": lambda *_a, **_kw: None,
                "packed_index_scores": lambda *_a, **_kw: None,
                "packed_index_scores_rows": lambda *_a, **_kw: None,
                "packed_index_topk": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.quantization": _make_stub_mod(
            "omlx.patches.deepseek_v41.quantization",
            attrs={
                "QuantizedProjection": object,
                "pack_activation": lambda *_a, **_kw: None,
                "quantize_activation": lambda *_a, **_kw: None,
            },
        ),
    }

    # 1. decode_fused.supported returns False immediately when opt_in_moe_k5_unnorm=True
    df_mod = _import_fresh_with_stubs(
        monkeypatch, "omlx.patches.deepseek_v41.decode_fused", df_stubs
    )
    blk_cached = types.SimpleNamespace(_fused_decode_ok=True)
    assert (
        df_mod.supported(blk_cached, types.SimpleNamespace(opt_in_moe_k5_unnorm=True))
        is False
    )
    assert (
        df_mod.supported(blk_cached, types.SimpleNamespace(opt_in_moe_k5_unnorm=False))
        is True
    )

    # 2. hyper_connection.fused_gate_fp32 CPU fallback (norm_ref_topk=6, topk=5)
    hc_mod = _import_fresh_with_stubs(
        monkeypatch,
        "omlx.patches.deepseek_v41.hyper_connection",
        {
            "mlx": fake_mlx_pkg,
            "mlx.core": fake_mx,
            "omlx.patches.deepseek_v41": fake_v41_pkg,
        },
    )
    x_data = [[[1.0] + [0.0] * 31]]
    w_data = [[float(i + 1) * 0.25] + [0.0] * 31 for i in range(8)]
    b_data = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    b_vl_data = [2.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    x_arr = _FakeMxArr(x_data, "float32")
    w_arr = _FakeMxArr(w_data, "float32")
    b_arr = _FakeMxArr(b_data, "float32")
    b_vl_arr = _FakeMxArr(b_vl_data, "float32")
    im_arr = _FakeMxArr([[True]], "float32")

    raw_row = [float(i + 1) * 0.25 for i in range(8)]
    sig_scores = [1.0 / (1.0 + math.exp(-v)) for v in raw_row]
    keys1 = [sig_scores[i] + b_vl_data[i] for i in range(8)]
    order1 = sorted(range(8), key=lambda i: (-keys1[i], i))[:6]
    den1 = sum(sig_scores[i] for i in order1) + 1e-20
    exp_idx1 = order1[:5]
    exp_wt1 = [(sig_scores[i] / den1) * 1.5 for i in exp_idx1]

    idx_out, wt_out = hc_mod.fused_gate_fp32(
        x_arr,
        w_arr,
        b_arr,
        b_vl_arr,
        im_arr,
        gate_temp=1.0,
        score_func="sigmoid",
        topk=5,
        norm_topk_prob=True,
        route_scale=1.5,
        norm_ref_topk=6,
    )
    assert idx_out.data == [[exp_idx1]]
    assert len(wt_out.data[0][0]) == 5
    for got_v, exp_v in zip(wt_out.data[0][0], exp_wt1):
        assert math.isclose(float(got_v), exp_v, rel_tol=1e-12, abs_tol=1e-12)
    assert sum(wt_out.data[0][0]) < 1.5

    sm_max = max(raw_row)
    sm_exps = [math.exp(v - sm_max) for v in raw_row]
    sm_sum = sum(sm_exps)
    sm_scores = [e / sm_sum for e in sm_exps]
    exp_idx2 = sorted(range(8), key=lambda i: (-sm_scores[i], i))[:5]
    exp_wt2 = [sm_scores[i] for i in exp_idx2]

    idx2, wt2 = hc_mod.fused_gate_fp32(
        x_arr,
        w_arr,
        b_arr,
        None,
        None,
        gate_temp=1.0,
        score_func="softmax",
        topk=5,
        norm_topk_prob=False,
        route_scale=1.0,
        norm_ref_topk=None,
    )
    assert idx2.data == [[exp_idx2]]
    assert len(wt2.data[0][0]) == 5
    for got_v, exp_v in zip(wt2.data[0][0], exp_wt2):
        assert math.isclose(float(got_v), exp_v, rel_tol=1e-12, abs_tol=1e-12)

    # 3. omlx.engine.vlm._deepseek_v41_load_kwargs pure-stdlib import & forwarding
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_UNNORM", raising=False)
    monkeypatch.delenv("OMLX_OPT_IN_MOE_K5_SPECDEC", raising=False)
    vlm_mod = _load_vlm_mod_with_stubs(monkeypatch, fake_mlx_pkg, fake_mx, fake_np)
    load_kwargs_fn = vlm_mod.__dict__["_deepseek_v41_load_kwargs"]
    kw_off = load_kwargs_fn(ModelSettings())
    assert kw_off["opt_in_moe_k5_unnorm"] is False
    assert kw_off["opt_in_moe_k5_specdec"] is False
    kw_on = load_kwargs_fn(
        ModelSettings(
            deepseek_v41_opt_in_moe_k5_unnorm=True,
            deepseek_v41_opt_in_moe_k5_specdec=True,
        )
    )
    assert kw_on["opt_in_moe_k5_unnorm"] is True
    assert kw_on["opt_in_moe_k5_specdec"] is True


def test_tb1_language_routing_and_prefill_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover language.py lines 903,905,934,943,944,1284,1876,1891,1892,3000,3001."""
    gate_calls: list[dict[str, Any]] = []
    block_calls: list[dict[str, Any]] = []

    class _FakeNNModule:
        def __contains__(self, key: str) -> bool:
            return key in self.__dict__

    class _FakePipelineMixin:
        pass

    class _FakeDSparkMixin:
        pass

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = "float32"
            sz = 1
            for d in shape:
                sz *= d
            self.size = sz

        def __getitem__(self, _key: object) -> _FakeTensor:
            return _FakeTensor((1, 2))

        def __eq__(self, _other: object) -> Any:
            return _FakeTensor(self.shape)

        def __add__(self, _other: object) -> _FakeTensor:
            return _FakeTensor(self.shape)

        def squeeze(self, _axis: int = -1) -> _FakeTensor:
            return _FakeTensor((1, 1, 5, 32))

        def sum(self, _axis: int = -1) -> _FakeTensor:
            return _FakeTensor((1, 1, 32))

        def astype(self, _dt: object) -> _FakeTensor:
            return self

    def _fake_fused_gate(*_a: Any, **kw: Any) -> tuple[object, object]:
        gate_calls.append(kw)
        return ("idx", "wt")

    fake_mx = _make_stub_mod(
        "mlx.core",
        attrs={
            "compile": lambda fn: fn,
            "float32": "float32",
            "int32": "int32",
            "zeros": lambda shape, _dt=None: _FakeTensor(shape),
            "mean": lambda x, axis=None: x,
            "async_eval": lambda *_a: None,
            "repeat": lambda x, *_a: x,
            "broadcast_to": lambda x, shape: _FakeTensor(shape),
            "arange": lambda n: _FakeTensor((n,)),
            "eval": lambda *_a: None,
            "concatenate": lambda items, axis=0: items[0],
            "cpu": "cpu",
        },
    )
    fake_nn = _make_stub_mod("mlx.nn", attrs={"Module": _FakeNNModule})
    fake_mlx_pkg = _make_stub_mod(
        "mlx", pkg_path=[], attrs={"core": fake_mx, "nn": fake_nn}
    )
    fake_np = _make_stub_mod(
        "numpy",
        attrs={
            "asarray": lambda x, dtype=None: x,
            "int64": "int64",
            "ones": lambda n, _dt=None: [True] * int(n),
            "flatnonzero": lambda arr: [i for i, v in enumerate(arr) if v],
            "nonzero": lambda arr: ([i for i, v in enumerate(arr) if v],),
            "all": lambda arr: all(arr),
        },
    )
    fake_v41_pkg = _make_stub_mod(
        "omlx.patches.deepseek_v41",
        pkg_path=[str(REPO_ROOT / "omlx" / "patches" / "deepseek_v41")],
    )

    lang_stubs: dict[str, types.ModuleType] = {
        "mlx": fake_mlx_pkg,
        "mlx.core": fake_mx,
        "mlx.nn": fake_nn,
        "numpy": fake_np,
        "mlx_lm": _make_stub_mod("mlx_lm", pkg_path=[]),
        "mlx_lm.models": _make_stub_mod("mlx_lm.models", pkg_path=[]),
        "mlx_lm.models.pipeline": _make_stub_mod(
            "mlx_lm.models.pipeline", attrs={"PipelineMixin": _FakePipelineMixin}
        ),
        "mlx_lm.models.switch_layers": _make_stub_mod(
            "mlx_lm.models.switch_layers", attrs={"SwitchLinear": object}
        ),
        "omlx.custom_kernels": _make_stub_mod("omlx.custom_kernels", pkg_path=[]),
        "omlx.custom_kernels.attention": _make_stub_mod(
            "omlx.custom_kernels.attention", attrs={"fast": types.SimpleNamespace()}
        ),
        "omlx.custom_kernels.quant_matmul": _make_stub_mod(
            "omlx.custom_kernels.quant_matmul", attrs={"fast": types.SimpleNamespace()}
        ),
        "omlx.utils.hardware": _make_stub_mod(
            "omlx.utils.hardware", attrs={"get_max_working_set_bytes": lambda: 0}
        ),
        "omlx.patches.deepseek_v4": _make_stub_mod(
            "omlx.patches.deepseek_v4", pkg_path=[]
        ),
        "omlx.patches.deepseek_v4.switch_layers": _make_stub_mod(
            "omlx.patches.deepseek_v4.switch_layers",
            attrs={
                "_block_config": lambda *_a, **_kw: None,
                "_build_mxfp4_blocks": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41": fake_v41_pkg,
        "omlx.patches.deepseek_v41.decode_fused": _make_stub_mod(
            "omlx.patches.deepseek_v41.decode_fused",
            attrs={
                "supported": lambda *_a, **_kw: False,
                "max_verify_rows": lambda: 8,
                "cross_layer_hc_enabled": lambda: False,
                "decode_block": lambda *_a, **_kw: None,
                "decode_block_verify": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.growth": _make_stub_mod(
            "omlx.patches.deepseek_v41.growth"
        ),
        "omlx.patches.deepseek_v41.a8": _make_stub_mod(
            "omlx.patches.deepseek_v41.a8",
            attrs={
                "dense_a8_pair": lambda *_a, **_kw: None,
                "routed_experts_a8": lambda *_a, **_kw: None,
                "shared_expert_a8": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.activation": _make_stub_mod(
            "omlx.patches.deepseek_v41.activation",
            attrs={
                "quantize_paired_swiglu_activation": lambda *_a, **_kw: None,
                "quantize_swiglu_activation": lambda *_a, **_kw: None,
                "rope_activation": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.cache": _make_stub_mod(
            "omlx.patches.deepseek_v41.cache", attrs={"DeepseekV41Cache": object}
        ),
        "omlx.patches.deepseek_v41.engram": _make_stub_mod(
            "omlx.patches.deepseek_v41.engram",
            attrs={
                "Engram": object,
                "GpuNgramHash": object,
                "NgramHash": object,
                "build_compressed_token_map": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.head": _make_stub_mod(
            "omlx.patches.deepseek_v41.head",
            attrs={
                "SplitZip12Embed": object,
                "SplitZip12Head": object,
                "project_logits": lambda *_a, **_kw: _FakeTensor((1, 1, 16)),
            },
        ),
        "omlx.patches.deepseek_v41.hyper_connection": _make_stub_mod(
            "omlx.patches.deepseek_v41.hyper_connection",
            attrs={
                "PROJECTION_WIDTH_MULTIPLE": 16,
                "fused_gate_fp32": _fake_fused_gate,
                "fused_hc_post": lambda *_a, **_kw: None,
                "fused_hc_pre_norm": lambda *_a, **_kw: None,
                "fused_hc_projection": lambda *_a, **_kw: None,
                "gpu_counting_sort_routes": lambda *_a, **_kw: None,
                "mhc_layer_sublayer_flags": lambda *_a, **_kw: None,
                "mhc_w0p3v2_fused_step": lambda *_a, **_kw: None,
                "sinkhorn": lambda *_a, **_kw: None,
                "w0p3v2_supported": lambda *_a, **_kw: False,
            },
        ),
        "omlx.patches.deepseek_v41.kernels": _make_stub_mod(
            "omlx.patches.deepseek_v41.kernels",
            attrs={
                "index_select": lambda *_a, **_kw: None,
                "packed_index_scores": lambda *_a, **_kw: None,
                "packed_index_topk": lambda *_a, **_kw: None,
                "packed_sparse_attention": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.mtp": _make_stub_mod(
            "omlx.patches.deepseek_v41.mtp", attrs={"DSparkMixin": _FakeDSparkMixin}
        ),
        "omlx.patches.deepseek_v41.packed_attention": _make_stub_mod(
            "omlx.patches.deepseek_v41.packed_attention",
            attrs={"nax_packed_sparse_attention": lambda *_a, **_kw: None},
        ),
        "omlx.patches.deepseek_v41.quantization": _make_stub_mod(
            "omlx.patches.deepseek_v41.quantization",
            attrs={
                "QuantizedProjection": object,
                "pack_activation": lambda *_a, **_kw: None,
                "quantize_activation": lambda *_a, **_kw: None,
            },
        ),
        "omlx.patches.deepseek_v41.routing": _make_stub_mod(
            "omlx.patches.deepseek_v41.routing",
            attrs={"combine_sorted_experts": lambda *_a, **_kw: None},
        ),
        "omlx.telemetry_opt210": _make_stub_mod(
            "omlx.telemetry_opt210",
            attrs={
                "is_profile_mode": lambda: False,
                "engram_no_prefetch": lambda: True,
                "begin_forward": lambda *_a, **_kw: None,
                "end_forward": lambda *_a, **_kw: None,
            },
        ),
    }
    lang_mod = _import_fresh_with_stubs(
        monkeypatch, "omlx.patches.deepseek_v41.language", lang_stubs
    )

    routing_calls: list[tuple[bool, bool]] = []

    def _record_routing(*, is_prefill: bool = False, is_verify: bool = False) -> tuple[int, int, bool]:
        routing_calls.append((is_prefill, is_verify))
        return (5, 6, False) if not is_prefill and not is_verify else (6, 6, False)

    cfg = types.SimpleNamespace(
        n_routed_experts=8,
        dim=32,
        vision_enabled=False,
        gate_temp=1.0,
        score_func="sigmoid",
        norm_topk_prob=True,
        route_scale=1.5,
        opt_in_moe_k5_unnorm=True,
        opt_in_moe_k5_specdec=False,
        n_layers=1,
        hc_mult=4,
        norm_eps=1e-6,
        hc_eps=1e-6,
        hc_sinkhorn_iters=1,
        window_size=4,
        vocab_size=16,
        ced_prefill=False,
        a8_prefill=False,
        image_token_id=129264,
        compress_ratios={},
        kv_source_layers=(),
        engram_layer_ids=(),
        dspark_target_layer_ids=(),
        resolve_moe_topk_routing=_record_routing,
    )

    # Gate.__call__ (lines 903, 905)
    gate = object.__new__(lang_mod.Gate)
    gate.weight = _FakeTensor((8, 32))
    gate.bias = _FakeTensor((8,))
    gate._config = cfg
    assert gate(_FakeTensor((1, 1, 32)), None, is_prefill=False, is_verify=False) == (
        "idx",
        "wt",
    )
    assert gate_calls[-1]["topk"] == 5
    assert gate_calls[-1]["norm_ref_topk"] == 6

    # MoE.__call__ (lines 934, 943, 944) — deterministic, zero suppress!
    gate_calls.clear()
    routing_calls.clear()
    moe = object.__new__(lang_mod.MoE)
    moe.gate = gate
    moe._a8_min_tokens = None

    class _StubMoeExperts:
        quantizes_input = False

        def __call__(self, *_a: object, **_kw: object) -> _FakeTensor:
            return _FakeTensor((1, 1, 5, 1, 32))

    class _StubSharedExperts:
        quantizes_input = False

        def __call__(self, *_a: object, **_kw: object) -> _FakeTensor:
            return _FakeTensor((1, 1, 32))

    moe.experts = _StubMoeExperts()
    moe.shared_experts = _StubSharedExperts()
    moe_out = moe(_FakeTensor((1, 1, 32)), None, is_prefill=None, is_verify=False)
    assert moe_out.shape == (1, 1, 32)
    assert len(gate_calls) == 1
    assert gate_calls[0]["topk"] == 5
    assert gate_calls[0]["norm_ref_topk"] == 6
    assert routing_calls == [(False, False)]

    # Block.__call__ (line 1284) — strict _Tb1SentinelStopError + hc_attn_fn/ffn forwarding checks!
    blk = object.__new__(lang_mod.Block)
    blk._config = cfg
    hc_calls: list[tuple[bool, bool]] = []
    ffn_calls: list[tuple[bool, bool]] = []
    blk.hc_attn_fn = _FakeTensor((24, 128))
    blk.hc_attn_scale = _FakeTensor((1,))
    blk.hc_attn_base = _FakeTensor((1,))
    blk.hc_ffn_fn = _FakeTensor((24, 128))
    blk.hc_ffn_scale = _FakeTensor((1,))
    blk.hc_ffn_base = _FakeTensor((1,))
    blk.attn_norm = types.SimpleNamespace(weight=_FakeTensor((32,)), eps=1e-6)
    blk.ffn_norm = types.SimpleNamespace(weight=_FakeTensor((32,)), eps=1e-6)
    blk.sum_ranks = lambda x: x
    blk.attn = lambda *_a, **_kw: _FakeTensor((1, 1, 32))
    def _record_ffn(*_a: object, **kw: object) -> _FakeTensor:
        ffn_calls.append((bool(kw["is_prefill"]), bool(kw["is_verify"])))
        return _FakeTensor((1, 1, 32))

    blk.ffn = _record_ffn

    def _sentinel_hc_mixes(_x: object, fn: object, *_a: object) -> tuple[object, object, object]:
        hc_calls.append((fn is blk.hc_attn_fn, fn is blk.hc_ffn_fn))
        raise _Tb1SentinelStopError("reached hc")

    monkeypatch.setattr(lang_mod, "hc_mixes", _sentinel_hc_mixes)
    with pytest.raises(_Tb1SentinelStopError, match="reached hc"):
        blk(
            _FakeTensor((1, 1, 4, 32)),
            _FakeTensor((1, 1, 4)),
            types.SimpleNamespace(),
            {},
            0,
            None,
            is_prefill=None,
            is_verify=False,
        )
    assert hc_calls == [(True, False)]

    hc_calls.clear()

    def _record_hc_mixes(_x: object, fn: object, *_a: object) -> tuple[object, object, object]:
        hc_calls.append((fn is blk.hc_attn_fn, fn is blk.hc_ffn_fn))
        return (_FakeTensor((1, 1, 4)), _FakeTensor((1, 1, 4)), _FakeTensor((1, 1, 4, 4)))

    monkeypatch.setattr(lang_mod, "hc_mixes", _record_hc_mixes)
    monkeypatch.setattr(lang_mod, "hc_pre_norm", lambda *_a: _FakeTensor((1, 1, 32)))
    monkeypatch.setattr(lang_mod, "hc_post", lambda *_a: _FakeTensor((1, 1, 4, 32)))
    blk(
        _FakeTensor((1, 1, 4, 32)),
        _FakeTensor((1, 1, 4)),
        types.SimpleNamespace(),
        {},
        0,
        None,
        is_prefill=None,
        is_verify=False,
    )
    assert hc_calls == [(True, False), (False, True)]
    assert ffn_calls == [(False, False)]

    # LanguageModel._stages_decode_fused (lines 1891, 1892: True + False branches)
    lm = object.__new__(lang_mod.LanguageModel)
    lm._config = cfg
    assert lm._stages_decode_fused() is False
    lm._config = types.SimpleNamespace(opt_in_moe_k5_unnorm=False)
    lm._fused_stages = True
    assert lm._stages_decode_fused() is True
    lm._config = cfg

    # LanguageModel._replay_decoder (line 1876)
    class _FakeLayer:
        _tensor_group = None
        hc_attn_fn = None
        attn_norm = types.SimpleNamespace(weight=None)

        def __contains__(self, _k: str) -> bool:
            return False

        def __call__(self, h: object, pre: object, *_a: Any, **kw: Any) -> tuple[object, object]:
            block_calls.append(kw)
            raise _Tb1SentinelStopError("reached layer")

    class _FakeRc:
        def __init__(self) -> None:
            self.compress_ratio: int | None = None

        def __getitem__(self, _i: int) -> None:
            return None

        def size(self) -> int:
            return 2

        def has_pending(self) -> bool:
            return False

        def make_mask(self, _n: int) -> None:
            return None

        def pending(self) -> tuple[object, object, list[int], list[int]]:
            return (_FakeTensor((1, 2, 4, 32)), _FakeTensor((1, 2, 4)), [], [])

        def set_pending(self, _v: object) -> None:
            return None

        def extract(self, _r: int) -> _FakeRc:
            return self

    with pytest.raises(_Tb1SentinelStopError):
        lm._replay_decoder([_FakeRc(), _FakeRc()], [(0, _FakeLayer()), (1, _FakeLayer())], 0, False)
    assert block_calls[-1]["is_prefill"] is True
    assert block_calls[-1]["is_verify"] is False

    # LanguageModel.__call__ non-w0p3v2 branch (lines 3000, 3001)
    lm.start_idx = 0
    lm.pipeline_size = 1
    lm.pipeline_rank = 0
    lm._hasher = None
    lm._engram_prefetch = None
    lm.embed = lambda _ids: _FakeTensor((1, 2, 32))
    lm._next_engram = lambda *_a, **_kw: None
    lm._capture_targets = lambda: ()
    lm._resolve_lossless_ced_plan = lambda **_kw: {"active": False}
    lm._batched_decode_ok = lambda *_a, **_kw: False
    lm._stage = lambda: [(0, _FakeLayer())]
    lm.layers = [_FakeLayer()]
    with pytest.raises(_Tb1SentinelStopError):
        lm._forward(
            _FakeTensor((1, 2)),
            cache=[_FakeRc()],
        )
    assert block_calls[-1]["is_prefill"] is True


def test_tb1_loading_env_and_both_attach_branches_stdlib(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cover loading.py lines 515,516,522,523,529,531-533,639,640,1021,1022."""
    cfg_calls: list[tuple[bool, bool]] = []

    class _FakeCfg:
        n_layers = 40
        dim = 5120
        n_heads = 64
        head_dim = 512
        preserve_mtp = False
        vision_enabled = False
        lossless_ced_prefill = False
        ced_prefill = False
        a8_prefill = False
        ced_tail_mode = "window"
        engram_layer_ids = ()
        opt_in_moe_k5_unnorm = False
        opt_in_moe_k5_specdec = False

        @classmethod
        def from_dict(cls, _raw: object) -> _FakeCfg:
            return cls()

    class _FakeEngine:
        engram_posture = "ram_ecf4"

        def __init__(self, *, engram_posture: str) -> None:
            self.engram_posture = engram_posture

        def configure_opt_in_moe_k5(self, *, enabled: bool, allow_specdec: bool) -> None:
            cfg_calls.append((enabled, allow_specdec))

        def load_checkpoint_option_a(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise _Tb1SentinelStopError("reached native load")

        def attach_to_model(self, _model: object) -> None:
            raise _Tb1SentinelStopError("reached gpu attach")

        def close(self) -> None:
            return None

    class _FakeModel:
        def __init__(self, cfg: _FakeCfg) -> None:
            self.config = types.SimpleNamespace(engram_layer_ids=[])
            self.language_model = types.SimpleNamespace(pipeline_layers=[], _config=cfg)

        def parameters(self) -> dict[str, Any]:
            return {}

        def eval(self) -> None:
            return None

        def load_weights(self, *_a: Any, **_kw: Any) -> None:
            return None

        def close(self) -> None:
            return None

    fake_mx = _make_stub_mod(
        "mlx.core",
        attrs={
            "cpu": "cpu",
            "default_device": lambda: "gpu",
            "eval": lambda *_a: None,
        },
    )
    fake_mlx_pkg = _make_stub_mod("mlx", pkg_path=[], attrs={"core": fake_mx})
    fake_v41_pkg = _make_stub_mod(
        "omlx.patches.deepseek_v41",
        pkg_path=[str(REPO_ROOT / "omlx" / "patches" / "deepseek_v41")],
    )
    loading_stubs: dict[str, types.ModuleType] = {
        "mlx": fake_mlx_pkg,
        "mlx.core": fake_mx,
        "mlx.utils": _make_stub_mod("mlx.utils", attrs={"tree_flatten": lambda x: []}),
        "mlx_lm": _make_stub_mod("mlx_lm", pkg_path=[]),
        "mlx_lm.generate": _make_stub_mod(
            "mlx_lm.generate", attrs={"wired_limit": lambda *_a, **_kw: None}
        ),
        "transformers": _make_stub_mod(
            "transformers",
            attrs={
                "PreTrainedTokenizerFast": types.SimpleNamespace(
                    from_pretrained=lambda _p: types.SimpleNamespace()
                )
            },
        ),
        "omlx.custom_kernels": _make_stub_mod("omlx.custom_kernels", pkg_path=[]),
        "omlx.custom_kernels.quant_matmul": _make_stub_mod(
            "omlx.custom_kernels.quant_matmul",
            attrs={"fast": types.SimpleNamespace(oq_a8_available=lambda: False)},
        ),
        "omlx.oqh": _make_stub_mod("omlx.oqh", pkg_path=[]),
        "omlx.oqh.format": _make_stub_mod(
            "omlx.oqh.format", attrs={"oqh_paths": lambda _raw: {}}
        ),
        "omlx.oqh.modules": _make_stub_mod(
            "omlx.oqh.modules", attrs={"from_tensors": lambda *_a, **_kw: None}
        ),
        "omlx.patches.mlx_lm_mtp": _make_stub_mod(
            "omlx.patches.mlx_lm_mtp",
            attrs={"get_mtp_depth": lambda: 0, "is_mtp_active": lambda: False},
        ),
        "omlx.patches.deepseek_v41": fake_v41_pkg,
        "omlx.patches.deepseek_v41.a8": _make_stub_mod(
            "omlx.patches.deepseek_v41.a8",
            attrs={"MIN_TOKENS_FLOOR": 1, "tag_dense_a8": lambda *_a, **_kw: 0},
        ),
        "omlx.patches.deepseek_v41.config": _make_stub_mod(
            "omlx.patches.deepseek_v41.config", attrs={"ModelConfig": _FakeCfg}
        ),
        "omlx.patches.deepseek_v41.convert": _make_stub_mod(
            "omlx.patches.deepseek_v41.convert",
            attrs={
                "iter_source_weights": lambda *_a, **_kw: iter(()),
                "mxfp8_2d_scale_shape": lambda *_a, **_kw: (),
                "source_engram_tables": lambda *_a, **_kw: {},
            },
        ),
        "omlx.patches.deepseek_v41.dspark": _make_stub_mod(
            "omlx.patches.deepseek_v41.dspark",
            attrs={"make_stages": lambda *_a, **_kw: []},
        ),
        "omlx.patches.deepseek_v41.engram": _make_stub_mod(
            "omlx.patches.deepseek_v41.engram",
            attrs={"engram_ram_promote_enabled": lambda: True},
        ),
        "omlx.patches.deepseek_v41.model": _make_stub_mod(
            "omlx.patches.deepseek_v41.model", attrs={"Model": _FakeModel}
        ),
        "omlx.patches.deepseek_v41.processing": _make_stub_mod(
            "omlx.patches.deepseek_v41.processing",
            attrs={"Processor": lambda *_a, **_kw: object()},
        ),
        "omlx.patches.deepseek_v41.quantization": _make_stub_mod(
            "omlx.patches.deepseek_v41.quantization",
            attrs={"QuantizedProjection": object},
        ),
        "omlx.patches.deepseek_v41.storage": _make_stub_mod(
            "omlx.patches.deepseek_v41.storage",
            attrs={
                "DiskEngramEmbedding": object,
                "EngramPrefetch": object,
                "TensorFile": object,
                "decode_array": lambda *_a, **_kw: None,
                "load_safetensors_nocache": lambda *_a, **_kw: {},
            },
        ),
        "omlx.patches.deepseek_v41.tool_parser": _make_stub_mod(
            "omlx.patches.deepseek_v41.tool_parser",
            attrs={
                "parse_tool_call": lambda *_a, **_kw: None,
                "tool_call_end": "</tool>",
                "tool_call_start": "<tool>",
            },
        ),
        "omlx.patches.deepseek_v41.metal41_engine": _make_stub_mod(
            "omlx.patches.deepseek_v41.metal41_engine",
            attrs={
                "DeepSeekV41Metal41Engine": _FakeEngine,
                "find_extension_binary": lambda: REPO_ROOT / "build" / "fake_ext.so",
            },
        ),
        "omlx.patches.deepseek_v41.dfly2": _make_stub_mod(
            "omlx.patches.deepseek_v41.dfly2",
            attrs={"DFly2Model": object, "dfly2_model_path": lambda: None},
        ),
        "omlx.patches.deepseek_v41.decode_fused": _make_stub_mod(
            "omlx.patches.deepseek_v41.decode_fused",
            attrs={"prewarm_m5_ultra_kernels": lambda *_a, **_kw: None},
        ),
        "omlx.patches.deepseek_v41.indexer_bridge": _make_stub_mod(
            "omlx.patches.deepseek_v41.indexer_bridge",
            attrs={"install_w0p1v2_indexer_bridge": lambda: None},
        ),
        "omlx.patches.deepseek_v41.moe_expert_tiled": _make_stub_mod(
            "omlx.patches.deepseek_v41.moe_expert_tiled",
            attrs={"repack_v41_weights_tiled": lambda *_a, **_kw: None},
        ),
    }
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"omlx_deepseek_v41": {"version": 2}}), encoding="utf-8"
    )
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_UNNORM", "1")
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_SPECDEC", "1")
    loading_mod = _import_fresh_with_stubs(
        monkeypatch, "omlx.patches.deepseek_v41.loading", loading_stubs
    )
    # 1. native_metal41_only=True branch (lines 515-533 + 639-640)
    with pytest.raises(_Tb1SentinelStopError, match="reached native load"):
        loading_mod.load(ckpt, native_metal41_only=True, preserve_mtp=False)
    assert cfg_calls == [(True, True)]

    # 2. non-native GPU attach branch (lines 1021-1022)
    cfg_calls.clear()
    with pytest.raises(_Tb1SentinelStopError, match="reached gpu attach"):
        loading_mod.load(
            ckpt,
            native_metal41_only=False,
            preserve_mtp=False,
            engram_ssd_offload=True,
        )
    assert cfg_calls == [(True, True)]

    # 3. default-off env branches + secondary opt-in false branch (100% branch cov on loading.py)
    cfg_calls.clear()
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_UNNORM", "0")
    monkeypatch.setenv("OMLX_OPT_IN_MOE_K5_SPECDEC", "1")
    with pytest.raises(_Tb1SentinelStopError, match="reached native load"):
        loading_mod.load(ckpt, native_metal41_only=True, preserve_mtp=False)
    assert cfg_calls == []
    with pytest.raises(_Tb1SentinelStopError, match="reached gpu attach"):
        loading_mod.load(
            ckpt,
            native_metal41_only=False,
            preserve_mtp=False,
            engram_ssd_offload=True,
        )
    assert cfg_calls == []
    # Also cover explicit opt_in_moe_k5_unnorm=False, opt_in_moe_k5_specdec=False
    with pytest.raises(_Tb1SentinelStopError, match="reached native load"):
        loading_mod.load(
            ckpt,
            native_metal41_only=True,
            preserve_mtp=False,
            opt_in_moe_k5_unnorm=False,
            opt_in_moe_k5_specdec=False,
        )
    assert cfg_calls == []
