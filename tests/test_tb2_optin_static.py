# SPDX-License-Identifier: MIT
"""Pure-stdlib CPU contract & CLI parser audit tests for Track B Pillar TB-2.

ZERO numpy, ZERO MLX, ZERO GPU, ZERO third-party dependencies beyond pytest —
safe on every bare-metal Linux/macOS runner listed in `ci/cpu_unit_tests.json`.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_serve_parser_add_args(cli_path: Path) -> dict[str, dict[str, object]]:
    tree = ast.parse(cli_path.read_text(encoding="utf-8"))
    found: dict[str, dict[str, object]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "add_argument"
            and isinstance(func.value, ast.Name)
            and func.value.id == "serve_parser"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            flag = node.args[0].value
            if flag not in {"--opt-in-kv-codec", "--opt-in-kv-rot-mode", "--opt-in-idx-turbo2"}:
                continue
            kwargs: dict[str, object] = {}
            for kw in node.keywords:
                if kw.arg in {"default", "action", "choices"}:
                    kwargs[kw.arg] = ast.literal_eval(kw.value)
            found[flag] = kwargs
    return found


def test_tb2_real_cli_serve_parser_defaults_off() -> None:
    cli_path = REPO_ROOT / "omlx" / "cli.py"
    args_map = _extract_serve_parser_add_args(cli_path)

    assert "--opt-in-kv-codec" in args_map
    assert args_map["--opt-in-kv-codec"]["default"] == "none"
    assert args_map["--opt-in-kv-codec"]["choices"] == (
        "none",
        "turbo_lloyd_3bit",
        "turbo_lloyd_2bit_unbiased",
    )

    assert "--opt-in-kv-rot-mode" in args_map
    assert args_map["--opt-in-kv-rot-mode"]["default"] == "b1_split_softmax"
    assert args_map["--opt-in-kv-rot-mode"]["choices"] == (
        "b1_split_softmax",
        "b2_woa_absorbed",
    )

    assert "--opt-in-idx-turbo2" in args_map
    assert args_map["--opt-in-idx-turbo2"]["default"] is False
    assert args_map["--opt-in-idx-turbo2"]["action"] == "store_true"

    cli_src = cli_path.read_text(encoding="utf-8")
    assert "resolve_turbo_kv_codec_config(" in cli_src
    assert 'os.environ["OMLX_V41_OPT_IN_KV_CODEC"]' in cli_src
    assert 'os.environ["OMLX_V41_OPT_IN_IDX_TURBO2"] = "1"' in cli_src


def test_tb2_set20_set21_dynamic_byte_packing_math_stdlib() -> None:
    k_max_set = 23 * (1 << 30)
    kv_slab_pages = 1 << 17
    tq3_slab = kv_slab_pages * 24832
    tq2_slab = kv_slab_pages * 16640
    assert (k_max_set // tq3_slab) == 7
    assert 7 * tq3_slab <= k_max_set and 4 * tq3_slab <= k_max_set
    assert (k_max_set // tq2_slab) >= 11
    assert 11 * tq2_slab <= k_max_set
    # Track A paired slab bytes = 4.5 + 1.0625 = 5.5625 GiB; TQ3 paired <= 4.09375; TQ2 paired <= 3.09375
    assert kv_slab_pages * (4352) == int(0.53125 * (1 << 30))


def test_tb2_native_static_guards_stdlib() -> None:
    native = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"
    hdr = (native / "include" / "v41_turbo_kv_codec.h").read_text(encoding="utf-8")
    arena = (native / "runtime" / "residency_arena.mm").read_text(encoding="utf-8")
    sp = (native / "statepool" / "state_pool.mm").read_text(encoding="utf-8")
    exc = (native / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    p1 = (native / "shaders" / "p1_barriers_common.metal").read_text(encoding="utf-8")
    p2 = (native / "shaders" / "p2_decode_attn_bk64.metal").read_text(encoding="utf-8")
    p5 = (native / "shaders" / "p5_indexer_w0p1v2.metal").read_text(encoding="utf-8")

    assert "v41_kv_group0_slab_count" in hdr
    assert "v41_kv_group0_slab_count" in arena
    assert "make_canonical_v3_plan" in arena or "v41_kv_group0_slab_count" in arena
    assert "v41_kv_group0_slab_count" in sp
    assert "kv_slab_group0_buffers" in sp and "kv_slab_group1_buffers" in sp
    assert "kv_slabs.size() > kMaxKvSlabsTurbo" in arena
    assert "kv_slabs.size() > 5u" not in arena
    assert "uint32_t force_yarn_rope;" in hdr
    assert "tva.force_yarn_rope = (ratio > 0u) ? 1u : 0u;" in exc
    assert "(a.ratio == 0u && a.force_yarn_rope == 0u)" in p2
    assert "tia.vis_per_req_ptr = vis_c_gpu;" in exc
    assert exc.count("run_p5_turbo2_postcand_chunked(") == 3
    assert "tg_valid" not in p5
    assert "uint32_t valid_mask = 0u;" in p5
    assert p1.count("isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f") == 2
    assert "bool                 unbiased," in p1
    assert "proj_set12 > kMaxSetBytes" in exc
    assert "add_b(prev.q_norm);" in exc and "add_b(prev.engram_kw);" in exc
    assert "total_set12_bytes > kMaxSetBytes - blen" in exc


class _SentinelStopError(RuntimeError):
    pass


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        if prev is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = prev
        raise
    return mod


def test_tb2_audit_r22_real_and_mutated_stdlib() -> None:
    audit_mod = _load_module_from_path("_tb2_audit_real_code", REPO_ROOT / "formal" / "audit_real_code.py")
    assert audit_mod.check_r22_tb2_optin_safety(REPO_ROOT) == []

    rel_files = (
        "omlx/native/deepseek_v41_metal41/include/v41_turbo_kv_codec.h",
        "omlx/native/deepseek_v41_metal41/runtime/residency_arena.mm",
        "omlx/native/deepseek_v41_metal41/statepool/state_pool.mm",
        "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm",
        "omlx/native/deepseek_v41_metal41/shaders/p1_barriers_common.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p2_decode_attn_bk64.metal",
        "omlx/native/deepseek_v41_metal41/shaders/p5_indexer_w0p1v2.metal",
        "omlx/native/deepseek_v41_metal41/indexer/indexer_w0p1v2_dispatch.mm",
        "omlx/cli.py",
        "tests/test_tb2_gpu_fifo.py",
    )
    with tempfile.TemporaryDirectory() as td:
        tmp_root = Path(td)
        # Missing required file branch
        missing_findings = audit_mod.check_r22_tb2_optin_safety(tmp_root)
        assert len(missing_findings) == 1
        assert missing_findings[0].rule == "R22_TB2_OPTIN_SAFETY"

        for rel in rel_files:
            dst = tmp_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO_ROOT / rel, dst)
        assert audit_mod.check_r22_tb2_optin_safety(tmp_root) == []

        mutations = (
            (rel_files[0], "kMaxKvSlabsTurbo           = 11u;", "kMaxKvSlabsTurbo           = 5u;"),
            (rel_files[1], "v41_kv_group0_slab_count", "hardcoded_slab_count"),
            (rel_files[1], "v41_kv_page_bytes_for_codec(kv_codec_mode)", "kKvSlab45GiB"),
            (rel_files[2], "v41_kv_group0_slab_count", "hardcoded_slab_count"),
            (rel_files[5], "(a.ratio == 0u && a.force_yarn_rope == 0u)", "(a.ratio == 0u)"),
            (rel_files[6], "uint32_t valid_mask = 0u;", "threadgroup bool tg_valid[128];"),
            (rel_files[7], "barrierAfterEncoderStages:MTLStageDispatch", "noBarrierAfterEncoderStages"),
            (rel_files[4], "isfinite(raw_norm_f) ? clamp(raw_norm_f, 0.0f, 65504.0f) : 0.0f", "raw_norm_f"),
            (rel_files[3], "tia.vis_per_req_ptr = vis_c_gpu;", "tia.vis_per_req_ptr = nullptr;"),
            (rel_files[8], '"--opt-in-idx-turbo2"', '"--removed-idx-flag"'),
            (rel_files[9], "assert report_path.exists()", "pass"),
        )
        for rel, old, new in mutations:
            fp = tmp_root / rel
            orig = fp.read_text(encoding="utf-8")
            assert old in orig, f"mutation anchor missing in {rel}: {old}"
            fp.write_text(orig.replace(old, new), encoding="utf-8")
            findings = audit_mod.check_r22_tb2_optin_safety(tmp_root)
            assert any(f.rule == "R22_TB2_OPTIN_SAFETY" for f in findings), f"missed mutation on {rel}"
            fp.write_text(orig, encoding="utf-8")


def test_tb2_cli_serve_parser_and_serve_command_stdlib() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    omlx_cli = importlib.import_module("omlx.cli")

    captured_ns: list[object] = []
    with mock.patch.object(omlx_cli, "serve_command", side_effect=lambda ns: captured_ns.append(ns)):
        with mock.patch.object(sys, "argv", ["omlx", "serve"]):
            omlx_cli.main()
        with mock.patch.object(
            sys,
            "argv",
            [
                "omlx",
                "serve",
                "--opt-in-kv-codec",
                "turbo_lloyd_3bit",
                "--opt-in-kv-rot-mode",
                "b2_woa_absorbed",
                "--opt-in-idx-turbo2",
            ],
        ):
            omlx_cli.main()

    assert len(captured_ns) == 2
    ns0: Any = captured_ns[0]
    ns1: Any = captured_ns[1]
    assert ns0.opt_in_kv_codec == "none"
    assert ns0.opt_in_kv_rot_mode == "b1_split_softmax"
    assert ns0.opt_in_idx_turbo2 is False
    assert ns1.opt_in_kv_codec == "turbo_lloyd_3bit"
    assert ns1.opt_in_kv_rot_mode == "b2_woa_absorbed"
    assert ns1.opt_in_idx_turbo2 is True

    resolver_calls: list[dict[str, object]] = []

    def _fake_resolve_cli(**kw: object) -> types.SimpleNamespace:
        resolver_calls.append(kw)
        return types.SimpleNamespace(**kw)

    fake_turbo_mod = types.SimpleNamespace(
        resolve_turbo_kv_codec_config=_fake_resolve_cli,
    )

    with tempfile.TemporaryDirectory() as td:
        log_dir = Path(td) / "logs"
        log_dir.mkdir()
        fake_uvicorn = types.SimpleNamespace(
            Config=lambda *_a, **_kw: types.SimpleNamespace(
                bind_socket=lambda: types.SimpleNamespace(close=lambda: None)
            ),
            Server=lambda *_a, **_kw: None,
        )
        fake_settings_obj = types.SimpleNamespace(
            base_path=Path(td),
            cache=types.SimpleNamespace(ane_compile_cache=False),
            server=types.SimpleNamespace(
                log_level="INFO",
                host="127.0.0.1",
                port=0,
                max_concurrent_requests=1,
                enable_cors=False,
                burst_decode_mode="off",
            ),
            logging=types.SimpleNamespace(get_log_dir=lambda _bp: log_dir, retention_days=1),
            network=types.SimpleNamespace(http_proxy="", https_proxy="", no_proxy="", ca_bundle=""),
            huggingface=types.SimpleNamespace(endpoint=""),
            modelscope=types.SimpleNamespace(endpoint=""),
            memory=types.SimpleNamespace(prefill_memory_guard=False, memory_guard_tier=""),
            mcp=types.SimpleNamespace(config_path=None),
            ensure_directories=lambda: None,
            validate=lambda: [],
            get_effective_model_dirs=lambda: [],
            to_scheduler_config=lambda: (_ for _ in ()).throw(_SentinelStopError("reached scheduler")),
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

        def _stop_init_server(*_a: object, **_kw: object) -> None:
            raise _SentinelStopError("reached init_server")

        fake_server_mod = types.SimpleNamespace(init_server=_stop_init_server, app=object())
        fake_config_mod = types.SimpleNamespace(parse_size=lambda x: x)
        fake_int_base = types.SimpleNamespace(
            bracket_host=lambda h: f"[{h}]" if ":" in h and not h.startswith("[") else h,
        )
        fake_int_pkg = types.ModuleType("omlx.integrations")
        fake_int_pkg.__dict__["__path__"] = []
        fake_int_pkg.__dict__["base"] = fake_int_base

        stubs = {
            "uvicorn": fake_uvicorn,
            "omlx.integrations": fake_int_pkg,
            "omlx.integrations.base": fake_int_base,
            "omlx.settings": fake_settings_mod,
            "omlx.logging_config": fake_logging_mod,
            "omlx.server": fake_server_mod,
            "omlx.config": fake_config_mod,
            "omlx.patches.deepseek_v41.turbo_kv_codec": fake_turbo_mod,
        }
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(omlx_cli, "_activate_runtimes", lambda _s: None),
            mock.patch.object(omlx_cli, "_migrate_saved_network_auth", lambda _s, _a: None),
            mock.patch.object(omlx_cli, "_has_cli_overrides", lambda _a: False),
            mock.patch.object(omlx_cli, "_is_local_address", lambda _h: True),
            mock.patch.object(omlx_cli.faulthandler, "enable", lambda **_kw: None),
        ):
            for k in ("OMLX_V41_OPT_IN_KV_CODEC", "OMLX_V41_OPT_IN_KV_ROT_MODE", "OMLX_V41_OPT_IN_IDX_TURBO2"):
                os.environ.pop(k, None)

            # Default OFF: no env set, resolver not invoked
            try:
                omlx_cli.serve_command(captured_ns[0])
                raise AssertionError("expected _SentinelStopError")
            except _SentinelStopError:
                pass
            assert "OMLX_V41_OPT_IN_KV_CODEC" not in os.environ
            assert "OMLX_V41_OPT_IN_KV_ROT_MODE" not in os.environ
            assert "OMLX_V41_OPT_IN_IDX_TURBO2" not in os.environ
            assert resolver_calls == []

            # Active ON: all 3 env vars exported & resolver called
            try:
                omlx_cli.serve_command(captured_ns[1])
                raise AssertionError("expected _SentinelStopError")
            except _SentinelStopError:
                pass
            assert os.environ["OMLX_V41_OPT_IN_KV_CODEC"] == "turbo_lloyd_3bit"
            assert os.environ["OMLX_V41_OPT_IN_KV_ROT_MODE"] == "b2_woa_absorbed"
            assert os.environ["OMLX_V41_OPT_IN_IDX_TURBO2"] == "1"
            assert resolver_calls == [
                {
                    "opt_in_kv_codec": "turbo_lloyd_3bit",
                    "opt_in_kv_rot_mode": "b2_woa_absorbed",
                    "opt_in_idx_turbo2": True,
                }
            ]


def test_tb2_metal41_engine_codec_wiring_stdlib() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    def _fake_resolve(
        *,
        opt_in_kv_codec: str | None = None,
        opt_in_kv_rot_mode: str | None = None,
        opt_in_idx_turbo2: bool | None = None,
    ) -> types.SimpleNamespace:
        codec = "none" if opt_in_kv_codec is None else opt_in_kv_codec
        rot = "b1_split_softmax" if opt_in_kv_rot_mode is None else opt_in_kv_rot_mode
        idx = False if opt_in_idx_turbo2 is None else bool(opt_in_idx_turbo2)
        active = codec != "none" or idx
        kv_pb = 24832 if codec == "turbo_lloyd_3bit" else (16640 if codec == "turbo_lloyd_2bit_unbiased" else 128 * 288)
        idx_pb = 4352 if idx else 128 * 68
        return types.SimpleNamespace(
            opt_in_kv_codec=codec,
            opt_in_kv_rot_mode=rot,
            opt_in_idx_turbo2=idx,
            is_active=active,
            kv_codec_enum=1 if codec == "turbo_lloyd_3bit" else (2 if codec == "turbo_lloyd_2bit_unbiased" else 0),
            kv_rot_mode_enum=1 if rot == "b2_woa_absorbed" else 0,
            idx_codec_enum=1 if idx else 0,
            kv_page_bytes=kv_pb,
            idx_page_bytes=idx_pb,
            max_ref_pages=1441792 if codec != "none" else 655360,
        )

    fake_turbo_mod = types.SimpleNamespace(resolve_turbo_kv_codec_config=_fake_resolve)
    fake_engram_mod = types.SimpleNamespace(engram_ram_promote_enabled=lambda: True)
    stubs = {
        "omlx.patches.deepseek_v41.turbo_kv_codec": fake_turbo_mod,
        "omlx.patches.deepseek_v41.engram": fake_engram_mod,
        "mlx": types.ModuleType("mlx"),
        "mlx.core": types.SimpleNamespace(),
        "numpy": types.SimpleNamespace(),
    }

    with mock.patch.dict(sys.modules, stubs):
        saved_eng = sys.modules.pop("omlx.patches.deepseek_v41.metal41_engine", None)
        try:
            eng_mod = importlib.import_module("omlx.patches.deepseek_v41.metal41_engine")
        finally:
            if saved_eng is not None:
                sys.modules["omlx.patches.deepseek_v41.metal41_engine"] = saved_eng
            else:
                sys.modules.pop("omlx.patches.deepseek_v41.metal41_engine", None)
        # _kv_slab_est_bytes_for_cfg: None / inactive / active
        assert eng_mod._kv_slab_est_bytes_for_cfg(None) == eng_mod._KV_SLAB_EST_BYTES
        assert eng_mod._kv_slab_est_bytes_for_cfg(_fake_resolve()) == eng_mod._KV_SLAB_EST_BYTES
        cfg_tq3 = _fake_resolve(
            opt_in_kv_codec="turbo_lloyd_3bit",
            opt_in_kv_rot_mode="b2_woa_absorbed",
            opt_in_idx_turbo2=True,
        )
        assert eng_mod._kv_slab_est_bytes_for_cfg(cfg_tq3) == (24832 + 4352) * eng_mod._DESIGN_B_KV_SLAB_PAGES

        init_calls: list[tuple[int, int, int, int]] = []
        load_calls: list[tuple[str, bool, int, bool]] = []

        class _FakeIntegrated:
            def __init__(self, _rt: object, _root: str) -> None:
                self._ready = False
                self._rs: dict[str, int] = {}

            def is_ready(self) -> bool:
                return self._ready

            def init_summary(self) -> dict[str, object]:
                return {"ok": True}

            def initialize(self, cap: int, kv_c: int, idx_c: int, rot: int) -> dict[str, object]:
                init_calls.append((cap, kv_c, idx_c, rot))
                self._ready = True
                return {"ok": True}

            def load_checkpoint_option_a(
                self, model_dir: str, prom: bool, max_l: int, strict_c4: bool
            ) -> dict[str, object]:
                load_calls.append((model_dir, prom, max_l, strict_c4))
                return {"ok": True}

            def grow_kv_slab_if_needed(self) -> dict[str, object]:
                return {"ok": True, "grew": True, "active_kv_slabs": 2, "n_kv_pages_cap": 262144}

        eng = object.__new__(eng_mod.DeepSeekV41Metal41Engine)
        eng.runtime = object()
        eng._ext = types.SimpleNamespace(IntegratedForwardEngine=_FakeIntegrated)
        eng._integrated = None
        eng._engram_posture = "ram_ecf4"
        eng._kv_slab_cache = None
        eng._spec_scheduler = None
        eng._tb2_codec_cfg = None
        eng.reservation_fcfs_stats = lambda: {"active_kv_slabs": 1, "max_kv_slabs": 11, "free_kv_pages": 0}
        eng.residency_summary = lambda: {
            "active_kv_slabs": 1,
            "max_kv_slabs": 11,
            "n_kv_pages_cap": 1441792,
            "recommended_max_working_set_bytes": 100 * (1 << 30),
            "current_allocated_bytes": 10 * (1 << 30),
        }

        # load_checkpoint_option_a active forwarding + init_integrated_40l_engine enum forwarding
        with tempfile.TemporaryDirectory() as td_model:
            fake_model_dir = str(Path(td_model) / "fake-model")
            res_load = eng.load_checkpoint_option_a(
                fake_model_dir,
                n_kv_pages_cap=1441792,
                promote_engram_to_ram=True,
                strict_dec1_exact_40l_c4=False,
                load_dspark_mtp=False,
                opt_in_kv_codec="turbo_lloyd_3bit",
                opt_in_kv_rot_mode="b2_woa_absorbed",
                opt_in_idx_turbo2=True,
            )
            assert res_load["ok"] is True
            assert init_calls == [(1441792, 1, 1, 1)]
            assert load_calls == [(fake_model_dir, True, 40, False)]

        # Re-calling init_integrated_40l_engine with matching config or omitted args succeeds;
        # conflicting explicit opt_in_* args MUST fail closed with ValueError!
        assert eng.init_integrated_40l_engine()["ok"] is True
        assert (
            eng.init_integrated_40l_engine(
                opt_in_kv_codec="turbo_lloyd_3bit",
                opt_in_kv_rot_mode="b2_woa_absorbed",
                opt_in_idx_turbo2=True,
            )["ok"]
            is True
        )
        for bad_kw in (
            {"opt_in_kv_codec": "turbo_lloyd_2bit_unbiased"},
            {"opt_in_kv_rot_mode": "b1_split_softmax"},
            {"opt_in_idx_turbo2": False},
        ):
            try:
                eng.init_integrated_40l_engine(**bad_kw)
                raise AssertionError(f"Expected ValueError for conflicting kwargs {bad_kw}")
            except ValueError as exc:
                assert "already-initialized" in str(exc)

        # Also cover cur is None (default OFF engine) rejecting conflicting explicit opt-in codec
        eng._tb2_codec_cfg = None
        try:
            eng.init_integrated_40l_engine(opt_in_kv_codec="turbo_lloyd_3bit")
            raise AssertionError("Expected ValueError when _tb2_codec_cfg is None on ready engine")
        except ValueError as exc:
            assert "already-initialized" in str(exc)

        # grow_kv_slab_if_needed: active max-cap reached
        assert eng.grow_kv_slab_if_needed(force=True)["grew"] is False

        # grow_kv_slab_if_needed: working_set headroom defer
        eng.residency_summary = lambda: {
            "active_kv_slabs": 1,
            "max_kv_slabs": 11,
            "n_kv_pages_cap": 131072,
            "recommended_max_working_set_bytes": 4 * (1 << 30),
            "current_allocated_bytes": 2 * (1 << 30),
        }
        r_ws = eng.grow_kv_slab_if_needed(force=True, available_free_ram_gib=64.0)
        assert r_ws["reason"] == "working_set_headroom"

        # grow_kv_slab_if_needed: vm_probe_failed
        eng.residency_summary = lambda: {
            "active_kv_slabs": 1,
            "max_kv_slabs": 11,
            "n_kv_pages_cap": 131072,
            "recommended_max_working_set_bytes": 100 * (1 << 30),
            "current_allocated_bytes": 1 * (1 << 30),
        }
        with mock.patch.object(eng_mod, "query_system_free_ram_gib", return_value=None):
            assert eng.grow_kv_slab_if_needed(force=True)["reason"] == "vm_probe_failed"

        # grow_kv_slab_if_needed: free_ram below floor
        assert eng.grow_kv_slab_if_needed(force=True, available_free_ram_gib=25.0)["blocked_by_vm_watchdog"] is True

        # grow_kv_slab_if_needed: grow succeeds
        assert eng.grow_kv_slab_if_needed(force=True, available_free_ram_gib=80.0)["grew"] is True

        # load_from_mlx_model forwards TB-2 args into init_integrated_40l_engine
        eng._integrated = None
        fwd_kw: list[dict[str, object]] = []

        def _fake_init_engine(**kw: object) -> dict[str, object]:
            fwd_kw.append(kw)
            raise _SentinelStopError("init reached")

        with mock.patch.object(
            eng,
            "init_integrated_40l_engine",
            side_effect=_fake_init_engine,
        ):
            try:
                eng.load_from_mlx_model(
                    object(),
                    n_kv_pages_cap=2048,
                    promote_engram_to_ram=True,
                    opt_in_kv_codec="turbo_lloyd_3bit",
                    opt_in_kv_rot_mode="b2_woa_absorbed",
                    opt_in_idx_turbo2=True,
                )
                raise AssertionError("expected _SentinelStopError")
            except _SentinelStopError:
                pass
        assert fwd_kw == [
            {
                "n_kv_pages_cap": 2048,
                "opt_in_kv_codec": "turbo_lloyd_3bit",
                "opt_in_kv_rot_mode": "b2_woa_absorbed",
                "opt_in_idx_turbo2": True,
            }
        ]


def test_tb2_loading_forwards_turbo_kv_codec_stdlib() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    captured_kwargs: list[dict[str, object]] = []

    class _FakeEngine:
        def __init__(self, *, engram_posture: str) -> None:
            self.engram_posture = engram_posture

        def load_checkpoint_option_a(self, _path: object, **kw: object) -> dict[str, object]:
            captured_kwargs.append(kw)
            raise _SentinelStopError("reached load_checkpoint_option_a")

        def close(self) -> None:
            return None

    class _FakeConfig:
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

        @classmethod
        def from_dict(cls, _raw: object) -> _FakeConfig:
            return cls()

    class _FakeModel:
        def __init__(self, cfg: _FakeConfig) -> None:
            self.config = types.SimpleNamespace(engram_layer_ids=[])
            self.language_model = types.SimpleNamespace()

    fake_mx = types.SimpleNamespace(cpu="cpu", default_device=lambda: "gpu")
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.__dict__["__path__"] = []
    fake_mlx_pkg.__dict__["core"] = fake_mx
    fake_mlx_lm_pkg = types.ModuleType("mlx_lm")
    fake_mlx_lm_pkg.__dict__["__path__"] = []
    fake_ck_pkg = types.ModuleType("omlx.custom_kernels")
    fake_ck_pkg.__dict__["__path__"] = []
    fake_qm_pkg = types.ModuleType("omlx.custom_kernels.quant_matmul")
    fake_qm_pkg.__dict__["__path__"] = []
    fake_qm_pkg.__dict__["fast"] = types.SimpleNamespace(oq_a8_available=lambda: False)
    fake_oqh_pkg = types.ModuleType("omlx.oqh")
    fake_oqh_pkg.__dict__["__path__"] = []
    fake_v41_pkg = types.ModuleType("omlx.patches.deepseek_v41")
    fake_v41_pkg.__dict__["__path__"] = [str(REPO_ROOT / "omlx" / "patches" / "deepseek_v41")]

    fake_turbo_cfg = types.SimpleNamespace(
        opt_in_kv_codec="turbo_lloyd_3bit",
        opt_in_kv_rot_mode="b2_woa_absorbed",
        opt_in_idx_turbo2=True,
    )
    stubs: dict[str, object] = {
        "mlx": fake_mlx_pkg,
        "mlx.core": fake_mx,
        "mlx.utils": types.SimpleNamespace(tree_flatten=lambda x: x),
        "mlx_lm": fake_mlx_lm_pkg,
        "mlx_lm.generate": types.SimpleNamespace(wired_limit=lambda *_a, **_kw: None),
        "transformers": types.SimpleNamespace(
            PreTrainedTokenizerFast=types.SimpleNamespace(
                from_pretrained=lambda _p: types.SimpleNamespace()
            )
        ),
        "omlx.custom_kernels": fake_ck_pkg,
        "omlx.custom_kernels.quant_matmul": fake_qm_pkg,
        "omlx.oqh": fake_oqh_pkg,
        "omlx.oqh.format": types.SimpleNamespace(),
        "omlx.oqh.modules": types.SimpleNamespace(from_tensors=lambda *a, **kw: None),
        "omlx.patches.mlx_lm_mtp": types.SimpleNamespace(
            get_mtp_depth=lambda: 0,
            is_mtp_active=lambda: False,
        ),
        "omlx.patches.deepseek_v41": fake_v41_pkg,
        "omlx.patches.deepseek_v41.a8": types.SimpleNamespace(MIN_TOKENS_FLOOR=1, tag_dense_a8=lambda *a, **kw: None),
        "omlx.patches.deepseek_v41.config": types.SimpleNamespace(ModelConfig=_FakeConfig),
        "omlx.patches.deepseek_v41.convert": types.SimpleNamespace(
            iter_source_weights=lambda *a, **kw: iter(()),
            mxfp8_2d_scale_shape=lambda *a, **kw: (),
            source_engram_tables=lambda *a, **kw: {},
        ),
        "omlx.patches.deepseek_v41.dspark": types.SimpleNamespace(make_stages=lambda *a, **kw: []),
        "omlx.patches.deepseek_v41.engram": types.SimpleNamespace(engram_ram_promote_enabled=lambda: True),
        "omlx.patches.deepseek_v41.model": types.SimpleNamespace(Model=_FakeModel),
        "omlx.patches.deepseek_v41.processing": types.SimpleNamespace(Processor=lambda *a, **kw: object()),
        "omlx.patches.deepseek_v41.quantization": types.SimpleNamespace(QuantizedProjection=object),
        "omlx.patches.deepseek_v41.storage": types.SimpleNamespace(
            DiskEngramEmbedding=object,
            EngramPrefetch=object,
            TensorFile=object,
            decode_array=lambda *a, **kw: None,
            load_safetensors_nocache=lambda *a, **kw: {},
        ),
        "omlx.patches.deepseek_v41.tool_parser": types.SimpleNamespace(
            parse_tool_call=lambda *a, **kw: None,
            tool_call_end="</tool>",
            tool_call_start="<tool>",
        ),
        "omlx.patches.deepseek_v41.metal41_engine": types.SimpleNamespace(
            DeepSeekV41Metal41Engine=_FakeEngine,
            find_extension_binary=lambda: REPO_ROOT / "build" / "fake_ext.so",
        ),
        "omlx.patches.deepseek_v41.turbo_kv_codec": types.SimpleNamespace(
            resolve_turbo_kv_codec_config=lambda: fake_turbo_cfg,
        ),
    }

    with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, stubs):
        ckpt = Path(td)
        (ckpt / "config.json").write_text(json.dumps({"omlx_deepseek_v41": {"version": 2}}), encoding="utf-8")
        (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")
        saved_loading = sys.modules.pop("omlx.patches.deepseek_v41.loading", None)
        try:
            loading_mod = importlib.import_module("omlx.patches.deepseek_v41.loading")
            try:
                loading_mod.load(ckpt, native_metal41_only=True, preserve_mtp=False)
                raise AssertionError("expected _SentinelStopError")
            except _SentinelStopError:
                pass
        finally:
            if saved_loading is not None:
                sys.modules["omlx.patches.deepseek_v41.loading"] = saved_loading
            else:
                sys.modules.pop("omlx.patches.deepseek_v41.loading", None)

    assert captured_kwargs == [
        {
            "promote_engram_to_ram": True,
            "max_layers": 40,
            "load_dspark_mtp": False,
            "opt_in_kv_codec": "turbo_lloyd_3bit",
            "opt_in_kv_rot_mode": "b2_woa_absorbed",
            "opt_in_idx_turbo2": True,
        }
    ]


def test_tb2_statepool_design_b_11_slab_grouping_stdlib() -> None:
    """Ensure state_pool.mm rebuild_design_b_private_sets uses v41_kv_group0_slab_count (no cur.size() >= 3u)."""
    sp_mm = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "statepool" / "state_pool.mm"
    ).read_text(encoding="utf-8")
    start = sp_mm.index("bool StatePoolManager::Impl::rebuild_design_b_private_sets(")
    fn_end = sp_mm.index("// Design B Idx grouping:", start)
    kv_block = sp_mm[start:fn_end]
    assert "v41_kv_group0_slab_count(" in kv_block
    assert "cur.size() >= 3u" not in kv_block
    assert "split_at_grp0" in kv_block

    # Exact math mirror of v41_kv_group0_slab_count for Track A + TB-2 11-slab TQ3/TQ2 (<= 23 GiB/set)
    max_set = 23 * (1 << 30)

    def grp0_count(total_slabs: int, slab_bytes: int) -> int:
        if total_slabs == 0:
            return 0
        if total_slabs <= 5 and slab_bytes >= (4 << 30):
            return min(total_slabs, 3)
        return min(max(1, max_set // slab_bytes), total_slabs)

    # Track A: 5 slabs @ 4.5 GiB -> 3 (Set20 <= 13.5 GiB) + 2 (Set21 <= 9.0 GiB)
    fp4_sb = 131072 * 128 * 288
    assert grp0_count(5, fp4_sb) == 3
    # TB-2 TQ3: 11 slabs @ 3.03125 GiB -> 7 (Set20 <= 21.22 GiB) + 4 (Set21 <= 12.13 GiB), ZERO Set22/23!
    tq3_sb = 131072 * 24832
    g0_tq3 = grp0_count(11, tq3_sb)
    assert g0_tq3 == 7 and g0_tq3 * tq3_sb <= max_set and (11 - g0_tq3) * tq3_sb <= max_set
    # TB-2 TQ2: 11 slabs @ 2.03125 GiB -> 11 (Set20 <= 22.34 GiB) + 0, ZERO Set22/23!
    tq2_sb = 131072 * 16640
    g0_tq2 = grp0_count(11, tq2_sb)
    assert g0_tq2 == 11 and g0_tq2 * tq2_sb <= max_set


def test_tb2_residency_planner_and_codec_math_cpp20() -> None:
    """Verify codec-aware planner parity, RHT-512 involution, B2 block-7 RoPE, & 3-bit packing in C++20."""
    arena_mm = (
        REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "runtime" / "residency_arena.mm"
    ).read_text(encoding="utf-8")
    p_start = arena_mm.index("const uint32_t max_slabs =")
    p_end = arena_mm.index("const bool use_kv_set1 =", p_start)
    planner_snippet = arena_mm[p_start:p_end]
    assert "v41_kv_page_bytes_for_codec(kv_codec_mode)" in planner_snippet
    assert "v41_max_kv_slabs_for_codec(kv_codec_mode)" in planner_snippet
    assert "v41_kv_group0_slab_count(clamped_kv_slabs, est_kv_slab_bytes)" in planner_snippet
    assert "(clamped_kv_slabs > 5u) ? kKvSlabTq3Bytes : kKvSlab45GiB" not in arena_mm

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required to verify TB-2 planner and codec math"

    inc_dir = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41" / "include"
    cpp_src = (
        '#include "v41_turbo_kv_codec.h"\n'
        "#include <algorithm>\n"
        "#include <cassert>\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#include <cstdio>\n"
        "#include <vector>\n"
        "static void plan_kv(uint32_t active_kv_slabs, uint8_t kv_codec_mode, uint64_t kv_slab_bytes,\n"
        "                    uint32_t& out_clamped, uint32_t& out_s0, uint32_t& out_s1, uint64_t& out_sb) {\n"
        + planner_snippet
        + "\n    out_clamped = clamped_kv_slabs;\n"
        "    out_s0 = s0_cnt_plan;\n"
        "    out_s1 = clamped_kv_slabs - s0_cnt_plan;\n"
        "    out_sb = est_kv_slab_bytes;\n"
        "}\n"
        "static void rht512_inv_f64(double x[512]) {\n"
        "    constexpr double kInvSqrt512 = 0.044194173824159216;\n"
        "    for (uint32_t h = 1u; h < 512u; h <<= 1) {\n"
        "        for (uint32_t i = 0u; i < 512u; i += (h << 1)) {\n"
        "            for (uint32_t j = 0u; j < h; ++j) {\n"
        "                double a = x[i + j], b = x[i + j + h];\n"
        "                x[i + j] = a + b; x[i + j + h] = a - b;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint32_t i = 0u; i < 512u; ++i) {\n"
        "        x[i] *= kInvSqrt512;\n"
        "        if ((kTurboRhtNegMask512[i >> 5] >> (i & 31u)) & 1u) x[i] = -x[i];\n"
        "    }\n"
        "}\n"
        "static void fwht64_f64(double x[64]) {\n"
        "    for (uint32_t h = 1u; h < 64u; h <<= 1) {\n"
        "        for (uint32_t i = 0u; i < 64u; i += (h << 1)) {\n"
        "            for (uint32_t j = 0u; j < h; ++j) {\n"
        "                double a = x[i + j], b = x[i + j + h];\n"
        "                x[i + j] = a + b; x[i + j + h] = a - b;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "static uint32_t ref_unpack3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t j) {\n"
        "    uint32_t bp = j * 3u, wi = bp >> 5, bo = bp & 31u;\n"
        "    if (wi == 0u) return ((bo <= 29u) ? (w0 >> bo) : ((w0 >> 30u) | (w1 << 2u))) & 7u;\n"
        "    if (wi == 1u) return ((bo <= 29u) ? (w1 >> bo) : ((w1 >> 31u) | (w2 << 1u))) & 7u;\n"
        "    return (w2 >> bo) & 7u;\n"
        "}\n"
        "int main() {\n"
        "    // 1. Exact codec-aware Set 20 / Set 21 parity across ALL codecs and slab counts 1..11\n"
        "    for (uint32_t n = 1u; n <= 5u; ++n) {\n"
        "        uint32_t cl = 0, s0 = 0, s1 = 0; uint64_t sb = 0;\n"
        "        plan_kv(n, kKvCodecNativeFp4, 0ULL, cl, s0, s1, sb);\n"
        "        assert(cl == n && s0 == std::min(n, 3u) && s1 == n - s0);\n"
        "        assert(s0 * sb <= kMaxSetBytes && s1 * sb <= kMaxSetBytes);\n"
        "    }\n"
        "    for (uint32_t n = 1u; n <= 11u; ++n) {\n"
        "        uint32_t cl = 0, s0 = 0, s1 = 0; uint64_t sb = 0;\n"
        "        plan_kv(n, kKvCodecTurboLloyd3Bit, 0ULL, cl, s0, s1, sb);\n"
        "        assert(cl == n && s0 == std::min(n, 7u) && s1 == n - s0);\n"
        "        assert(sb == uint64_t(1u << kDefaultKvSlabShift) * kKvTurbo3SoaPageBytes);\n"
        "        assert(s0 * sb <= kMaxSetBytes && s1 * sb <= kMaxSetBytes);\n"
        "        plan_kv(n, kKvCodecTurboLloyd2BitUnbiased, 0ULL, cl, s0, s1, sb);\n"
        "        assert(cl == n && s0 == n && s1 == 0u);\n"
        "        assert(sb == uint64_t(1u << kDefaultKvSlabShift) * kKvTurbo2SoaPageBytes);\n"
        "        assert(s0 * sb <= kMaxSetBytes);\n"
        "    }\n"
        "    // Explicit kv_slab_bytes override for TQ2 (11 slabs -> 11+0)\n"
        "    { uint32_t cl = 0, s0 = 0, s1 = 0; uint64_t sb = 0;\n"
        "      uint64_t tq2 = uint64_t(1u << kDefaultKvSlabShift) * kKvTurbo2SoaPageBytes;\n"
        "      plan_kv(11u, kKvCodecNativeFp4, tq2, cl, s0, s1, sb);\n"
        "      assert(cl == 11u && s0 == 11u && s1 == 0u && sb == tq2); }\n"
        "    // 2. RHT-512 involution & norm preservation in FP64\n"
        "    double x[512], y[512], z[512];\n"
        "    double nx = 0.0, ny = 0.0;\n"
        "    for (uint32_t i = 0u; i < 512u; ++i) {\n"
        "        x[i] = std::sin(0.17 * double(i) + 0.3) * 1.3 - std::cos(0.07 * double(i));\n"
        "        y[i] = x[i]; nx += x[i] * x[i];\n"
        "    }\n"
        "    v41_turbo_rht512_fwd_host_f64(y);\n"
        "    for (uint32_t i = 0u; i < 512u; ++i) { ny += y[i] * y[i]; z[i] = y[i]; }\n"
        "    assert(std::fabs(std::sqrt(nx) - std::sqrt(ny)) < 1e-12);\n"
        "    rht512_inv_f64(z);\n"
        "    for (uint32_t i = 0u; i < 512u; ++i) assert(std::fabs(z[i] - x[i]) < 1e-12);\n"
        "    // 3. B2 block-7 conjugate-RoPE identity matches direct R_512(G(pos) * x)\n"
        "    const double w7[8] = {1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0};\n"
        "    for (double theta : {0.0, 0.37, -1.23, 2.71}) {\n"
        "        double direct[512], fast[512];\n"
        "        for (uint32_t i = 0u; i < 512u; ++i) { direct[i] = x[i]; fast[i] = y[i]; }\n"
        "        for (uint32_t p = 0u; p < 32u; ++p) {\n"
        "            double ang = theta * (1.0 + 0.05 * double(p));\n"
        "            double cs = std::cos(ang), sn_inv = -std::sin(ang);\n"
        "            uint32_t idx = 448u + 2u * p;\n"
        "            double a = direct[idx], b = direct[idx + 1u];\n"
        "            direct[idx] = a * cs - b * sn_inv;\n"
        "            direct[idx + 1u] = b * cs + a * sn_inv;\n"
        "        }\n"
        "        v41_turbo_rht512_fwd_host_f64(direct);\n"
        "        double s64[64];\n"
        "        for (uint32_t k = 0u; k < 64u; ++k) {\n"
        "            double acc = 0.0;\n"
        "            for (uint32_t b = 0u; b < 8u; ++b) acc += w7[b] * fast[b * 64u + k];\n"
        "            s64[k] = acc;\n"
        "        }\n"
        "        fwht64_f64(s64);\n"
        "        double o64[64], d64[64];\n"
        "        constexpr double kInvSqrt512 = 0.044194173824159216;\n"
        "        for (uint32_t k = 0u; k < 64u; ++k) {\n"
        "            double sg = ((kTurboRhtNegMask512[(448u + k) >> 5] >> ((448u + k) & 31u)) & 1u) ? -1.0 : 1.0;\n"
        "            o64[k] = s64[k] * kInvSqrt512 * sg;\n"
        "        }\n"
        "        for (uint32_t p = 0u; p < 32u; ++p) {\n"
        "            double ang = theta * (1.0 + 0.05 * double(p));\n"
        "            double cs = std::cos(ang), sn_inv = -std::sin(ang);\n"
        "            double a = o64[2u * p], b = o64[2u * p + 1u];\n"
        "            double ra = a * cs - b * sn_inv, rb = b * cs + a * sn_inv;\n"
        "            double sg0 = ((kTurboRhtNegMask512[(448u + 2u * p) >> 5] >> ((448u + 2u * p) & 31u)) & 1u) ? -1.0 : 1.0;\n"
        "            double sg1 = ((kTurboRhtNegMask512[(448u + 2u * p + 1u) >> 5] >> ((448u + 2u * p + 1u) & 31u)) & 1u) ? -1.0 : 1.0;\n"
        "            d64[2u * p] = (ra - a) * sg0;\n"
        "            d64[2u * p + 1u] = (rb - b) * sg1;\n"
        "        }\n"
        "        fwht64_f64(d64);\n"
        "        for (uint32_t k = 0u; k < 64u; ++k) {\n"
        "            double dk = d64[k] * kInvSqrt512;\n"
        "            for (uint32_t b = 0u; b < 8u; ++b) fast[b * 64u + k] += w7[b] * dk;\n"
        "        }\n"
        "        for (uint32_t i = 0u; i < 512u; ++i) assert(std::fabs(fast[i] - direct[i]) < 1e-12);\n"
        "    }\n"
        "    // 4. Exact 3-bit pack3/unpack3 roundtrip across all 32 lanes (incl. lanes 10 & 21)\n"
        "    for (uint32_t pat = 0u; pat < 8u; ++pat) {\n"
        "        uint32_t w0 = 0u, w1 = 0u, w2 = 0u;\n"
        "        uint32_t codes[32];\n"
        "        for (uint32_t l = 0u; l < 32u; ++l) {\n"
        "            uint32_t c = (l * 5u + pat * 3u) & 7u;\n"
        "            codes[l] = c;\n"
        "            uint32_t bp = l * 3u, wi = bp >> 5, bo = bp & 31u;\n"
        "            if (wi == 0u) w0 |= (c << bo);\n"
        "            else if (wi == 1u) w1 |= (c << bo);\n"
        "            else w2 |= (c << bo);\n"
        "            if (l == 10u) w1 |= (c >> 2u);\n"
        "            if (l == 21u) w2 |= (c >> 1u);\n"
        "        }\n"
        "        for (uint32_t l = 0u; l < 32u; ++l) assert(ref_unpack3(w0, w1, w2, l) == codes[l]);\n"
        "    }\n"
        '    std::printf("TB2_PLANNER_AND_CODEC_OK\\n");\n'
        "    return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "tb2_check.cpp"
        bin_p = Path(td) / ("tb2_check.exe" if os.name == "nt" else "tb2_check")
        src_p.write_text(cpp_src, encoding="utf-8")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{inc_dir}", str(src_p), "-o", str(bin_p)],
            check=True,
        )
        res = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
        assert res.stdout.strip() == "TB2_PLANNER_AND_CODEC_OK"
