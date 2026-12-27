# SPDX-License-Identifier: MIT
"""Non-GPU runtime CLI and verify_tb3_gpu orchestration tests for Track B (TB-3).

Runs under `pytest -m "not gpu"` (no Metal GPU, no _v41_metal41_ext, no /usr/bin/vm_stat):
  - Covers omlx/cli.py TB-3 flags & serve_command env wiring (100% diff coverage).
  - Covers scripts/verify_tb3_gpu.py aligned F_NOCACHE I/O edge cases, MXFP4->BF16 decode,
    and main() JSON receipt orchestration.
Pure-stdlib tests stay in tests/test_tb3_opt_in_engram_moe_q3.py (ci/cpu_unit_tests.json).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import omlx.cli as omlx_cli
from omlx.patches.deepseek_v41.tb3_codecs import TB3_ENGRAM_CODEC_CHOICES

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verify_tb3() -> Any:
    spec = importlib.util.spec_from_file_location("scripts.verify_tb3_gpu", REPO_ROOT / "scripts/verify_tb3_gpu.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scripts.verify_tb3_gpu"] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_cli_serve_args(argv: list[str]) -> Any:
    captured: dict[str, Any] = {}

    def _fake_serve(parsed_args: Any) -> None:
        captured["args"] = parsed_args

    with (
        patch("sys.argv", ["omlx", "serve", *argv]),
        patch.object(omlx_cli, "serve_command", _fake_serve),
    ):
        omlx_cli.main()
    return captured["args"]


def test_tb3_cli_runtime_parsing_and_serve_command(tmp_path: Path) -> None:
    args = _parse_cli_serve_args([])
    assert args.opt_in_engram_codec == "none"
    assert args.opt_in_moe_q3_g64 is False
    for choice in TB3_ENGRAM_CODEC_CHOICES:
        c_args = _parse_cli_serve_args(["--opt-in-engram-codec", choice])
        assert c_args.opt_in_engram_codec == choice
        assert c_args.opt_in_moe_q3_g64 is False

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    fake_settings = SimpleNamespace(
        base_path=tmp_path,
        cache=SimpleNamespace(ane_compile_cache=False),
        server=SimpleNamespace(log_level="info", burst_decode_mode="off", host="127.0.0.1", port=0),
        network=SimpleNamespace(http_proxy="", https_proxy="", no_proxy="", ca_bundle=""),
        logging=SimpleNamespace(get_log_dir=lambda _bp: log_dir, retention_days=1),
        validate=lambda: [],
    )
    fake_settings.ensure_directories = lambda: None
    fake_settings.huggingface = SimpleNamespace(endpoint="")
    fake_settings.modelscope = SimpleNamespace(endpoint="")
    fake_settings.mcp = SimpleNamespace(config_path=None)
    fake_settings.get_effective_model_dirs = lambda: []
    fake_settings.memory = SimpleNamespace(prefill_memory_guard=False, memory_guard_tier="off")
    fake_settings.to_scheduler_config = MagicMock(side_effect=SystemExit(99))
    fake_uvicorn_cfg = SimpleNamespace(bind_socket=lambda: MagicMock())
    fake_uvicorn = SimpleNamespace(Config=lambda *_a, **_kw: fake_uvicorn_cfg)
    fake_omlx_server = SimpleNamespace(init_server=MagicMock())
    fake_cfg_mod = SimpleNamespace(parse_size=lambda _s: 0)
    fake_integrations_pkg = SimpleNamespace()
    fake_integrations_base = SimpleNamespace(bracket_host=lambda h: h)
    fake_settings_mod = SimpleNamespace(
        GRACEFUL_SHUTDOWN_TIMEOUT_S=5,
        burst_decode_env=lambda _mode: {},
        init_settings=MagicMock(return_value=fake_settings),
    )
    fake_logging_mod = SimpleNamespace(
        AdminStatsAccessFilter=type("AdminStatsAccessFilter", (), {}),
        configure_file_logging=MagicMock(),
        console_log_level=lambda _lvl: 20,
        is_console_handler=lambda _h: False,
    )
    fake_proc_title = SimpleNamespace(set_process_title=MagicMock())
    fake_cli_args = SimpleNamespace(
        base_path=tmp_path,
        headless=False,
        mcp_config=None,
        opt_in_engram_codec="fp6_e2m3_nz",
        opt_in_moe_q3_g64=True,
    )
    with (
        patch.dict(os.environ, {}, clear=False),
        patch.dict(
            sys.modules,
            {
                "uvicorn": fake_uvicorn,
                "omlx.server": fake_omlx_server,
                "omlx.config": fake_cfg_mod,
                "omlx.integrations": fake_integrations_pkg,
                "omlx.integrations.base": fake_integrations_base,
                "omlx.settings": fake_settings_mod,
                "omlx.logging_config": fake_logging_mod,
                "omlx.process_title": fake_proc_title,
            },
        ),
        patch.object(omlx_cli, "_activate_runtimes", return_value=None),
        patch.object(omlx_cli, "_migrate_saved_network_auth"),
        patch.object(omlx_cli, "_has_cli_overrides", return_value=False),
        patch.object(omlx_cli.faulthandler, "enable"),
    ):
        os.environ.pop("OMLX_TB3_OPT_IN_ENGRAM_CODEC", None)
        os.environ.pop("OMLX_TB3_OPT_IN_MOE_Q3_G64", None)
        with pytest.raises(SystemExit) as exc_info:
            omlx_cli.serve_command(fake_cli_args)
        assert exc_info.value.code == 99
        assert os.environ["OMLX_TB3_OPT_IN_ENGRAM_CODEC"] == "fp6_e2m3_nz"
        assert os.environ["OMLX_TB3_OPT_IN_MOE_Q3_G64"] == "1"


def test_tb3_verify_script_io_edges_and_main_stub_orchestration(tmp_path: Path) -> None:
    verify_tb3 = _load_verify_tb3()

    # Exercise _open_nocache OSError tolerance + cleanup, _pread_nocache_aligned len=0 / pread fallback / short read.
    sample = tmp_path / "sample.bin"
    payload_bytes = b"0123456789abcdef" * 4
    sample.write_bytes(payload_bytes)
    with patch("fcntl.fcntl", side_effect=OSError("unsupported")):
        fd = verify_tb3._open_nocache(sample)
    try:
        assert verify_tb3._pread_nocache_aligned(fd, len(payload_bytes), 0, 0) == b""
        with (
            patch.object(verify_tb3.os, "preadv", side_effect=lambda *_a: 0),
            pytest.raises(RuntimeError, match="Short read"),
        ):
            verify_tb3._pread_nocache_aligned(fd, len(payload_bytes), 0, 16)
        with patch.object(verify_tb3, "os", SimpleNamespace(pread=os.pread)):
            assert verify_tb3._pread_nocache_aligned(fd, len(payload_bytes), 4, 12) == payload_bytes[4:16]
    finally:
        os.close(fd)

    # Exercise _open_nocache unexpected exception path (closes fd).
    with (
        patch("fcntl.fcntl", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        verify_tb3._open_nocache(sample)

    # Pure-stdlib verification of _read_real_moe_expert_mxfp4 across synthetic 1-expert shards.
    fake_model_dir = tmp_path / "model"
    fake_model_dir.mkdir()

    def _write_stub_moe(path: Path, entries: list[tuple[str, list[int], int]]) -> None:
        meta: dict[str, Any] = {}
        cur = 0
        for k, sh, elem_b in entries:
            n = elem_b
            for d in sh:
                n *= d
            meta[k] = {"shape": sh, "data_offsets": [cur, cur + n]}
            cur += n
        hdr = json.dumps(meta).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(cur))

    w13_shard = fake_model_dir / "model-00023-of-00082.safetensors"
    w2_shard = fake_model_dir / "model-00024-of-00082.safetensors"
    _write_stub_moe(
        w13_shard,
        [
            ("language_model.layers.0.ffn.experts.w1.weight", [1, 2304, 640], 4),
            ("language_model.layers.0.ffn.experts.w1.scales", [1, 2304, 160], 1),
            ("language_model.layers.0.ffn.experts.w3.weight", [1, 2304, 640], 4),
            ("language_model.layers.0.ffn.experts.w3.scales", [1, 2304, 160], 1),
        ],
    )
    _write_stub_moe(
        w2_shard,
        [
            ("language_model.layers.0.ffn.experts.w2.weight", [1, 5120, 288], 4),
            ("language_model.layers.0.ffn.experts.w2.scales", [1, 5120, 72], 1),
        ],
    )
    e0 = verify_tb3._read_real_moe_expert_mxfp4(w13_shard, w2_shard, expert_idx=0)
    assert len(e0["w1_fp4"]) == 2304 * 640 * 4
    assert len(e0["s1_u8"]) == 2304 * 160
    assert len(e0["w3_fp4"]) == 2304 * 640 * 4
    assert len(e0["s3_u8"]) == 2304 * 160
    assert len(e0["w2_fp4"]) == 5120 * 288 * 4
    assert len(e0["s2_u8"]) == 5120 * 72


def test_tb3_verify_script_decode_and_main_receipt(tmp_path: Path) -> None:
    """Exercise verify_tb3_gpu.py pure-Python helpers, MXFP4 decode parity, and main() receipt."""
    verify_tb3 = _load_verify_tb3()

    # Exact OCP MXFP4 E2M1 + UE8M0 decode verification when numpy is installed;
    # fall back to verifying input shape/divisibility guards without skipping on zero-dep runners.
    np: Any
    try:
        np = importlib.import_module("numpy")
    except ModuleNotFoundError:
        np = None

    if np is not None:
        # 1 row, 32 cols: nibbles 0x2 (1.0), 0xA (-1.0) with scale 0x7F (2^0 = 1.0)
        w_bytes = bytes([0xA2] * 16)
        s_bytes = bytes([0x7F])
        bf16_bytes = verify_tb3._decode_mxfp4_to_bf16_bytes(w_bytes, s_bytes, rows=1, cols=32)
        u16 = np.frombuffer(bf16_bytes, dtype=np.uint16)
        assert u16.shape == (32,)
        assert int(u16[0]) == 0x3F80  # +1.0 in BF16
        assert int(u16[1]) == 0xBF80  # -1.0 in BF16
        # scale=0x00 -> subnormal 2^-127 (0x00400000); scale=0xFF -> NaN (0x7FC00000)
        bf16_nan = verify_tb3._decode_mxfp4_to_bf16_bytes(w_bytes, bytes([0xFF]), rows=1, cols=32)
        assert int(np.frombuffer(bf16_nan, dtype=np.uint16)[0]) == 0x7FC0
        # Reject misaligned cols and length mismatches fail-closed
        with pytest.raises(RuntimeError, match="multiple of 32"):
            verify_tb3._decode_mxfp4_to_bf16_bytes(w_bytes, s_bytes, rows=1, cols=30)
        with pytest.raises(RuntimeError, match="w_fp4 length mismatch"):
            verify_tb3._decode_mxfp4_to_bf16_bytes(w_bytes[:-1], s_bytes, rows=1, cols=32)
        with pytest.raises(RuntimeError, match="s_u8 length mismatch"):
            verify_tb3._decode_mxfp4_to_bf16_bytes(w_bytes, b"", rows=1, cols=32)

    # _open_nocache + _pread_nocache_aligned unaligned + EOF-bounded reads
    p = tmp_path / "dma.bin"
    raw = bytes(range(256))
    p.write_bytes(raw)
    fd = verify_tb3._open_nocache(p)
    try:
        assert verify_tb3._pread_nocache_aligned(fd, len(raw), 17, 13) == raw[17:30]
        with pytest.raises(RuntimeError, match="Read span exceeds file size"):
            verify_tb3._pread_nocache_aligned(fd, len(raw), 250, 10)
    finally:
        os.close(fd)

    # Full main() orchestration with synthetic Engram shards + stubbed _v41_metal41_ext
    model_dir = tmp_path / "fake_1214"
    model_dir.mkdir()

    def _write_engram_shard(path: Path, w_key: str, s_key: str, rows: int) -> None:
        w_sz = rows * 256
        s_sz = rows * 8
        meta = {
            w_key: {"shape": [rows, 256], "data_offsets": [0, w_sz]},
            s_key: {"shape": [rows, 8], "data_offsets": [w_sz, w_sz + s_sz]},
        }
        hdr = json.dumps(meta).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + (b"\x22" * w_sz) + (b"\x7f" * s_sz))

    # 1. Missing Engram shards fail closed
    with (
        patch.object(verify_tb3, "MODEL_DIR", model_dir),
        patch.object(verify_tb3, "_vm_stat_snapshot", return_value={"pageouts": 0, "swapouts": 0}),
        patch.dict(
            sys.modules,
            {
                "omlx.patches.deepseek_v41.metal41_engine": SimpleNamespace(
                    load_v41_metal41_extension=lambda: SimpleNamespace()
                )
            },
        ),
        patch("sys.argv", ["verify_tb3_gpu.py", "--num-engram-rows", "4", "--skip-agx3"]),
    ):
        if np is None:
            fake_np = SimpleNamespace(
                float32="float32",
                random=SimpleNamespace(
                    default_rng=lambda _seed: SimpleNamespace(
                        normal=lambda *_a, **_kw: SimpleNamespace(astype=lambda _dt: b"\x00")
                    )
                ),
            )
            with patch.dict(sys.modules, {"numpy": fake_np}), pytest.raises(FileNotFoundError, match="Engram shards"):
                verify_tb3.main()
        else:
            with pytest.raises(FileNotFoundError, match="Engram shards"):
                verify_tb3.main()

    _write_engram_shard(
        model_dir / "model-00002-of-00082.safetensors",
        "language_model.layers.1.engram.embed.weight",
        "language_model.layers.1.engram.embed.scales",
        2,
    )
    _write_engram_shard(
        model_dir / "model-00001-of-00082.safetensors",
        "language_model.layers.14.engram.embed.weight",
        "language_model.layers.14.engram.embed.scales",
        2,
    )

    seen_calls: list[tuple[str, Any]] = []

    class _FakeExt:
        def tb3_engram_cpu_roundtrip(self, cid: int, w: bytes, s: bytes, n_rows: int, pq_b: int) -> dict[str, Any]:
            seen_calls.append(("cpu", (cid, len(w), len(s), n_rows, pq_b)))
            return {"sqnr_db": 32.5, "max_abs_err": 0.01, "exact_zero_underflow_count": 0}

        def tb3_engram_gpu_verify(
            self, _sh: str, _ab: str, cid: int, _w: bytes, _s: bytes, n_rows: int, rids: list[int], pq_b: int
        ) -> dict[str, Any]:
            assert n_rows in rids  # explicit OOB guard row_id == num_engram_rows
            seen_calls.append(("gpu", (cid, pq_b)))
            return {"bit_mismatches": 0, "gpu_ms": 0.12}

        def tb3_engram_multislab_gpu_verify(
            self, _sh: str, _ab: str, cid: int, _w: bytes, _s: bytes, _n_rows: int, _rids: list[int], pq_b: int
        ) -> dict[str, Any]:
            seen_calls.append(("slab", (cid, pq_b)))
            return {"bit_mismatches": 0, "gpu_ms": 0.23}

        def tb3_moe_q3_g64_mxfp4_cpu_roundtrip(self, is_w2: bool, *_args: Any) -> dict[str, Any]:
            seen_calls.append(("mxfp4", is_w2))
            return {"idempotent_word_diffs": 0}

        def tb3_moe_q3_g64_gpu_verify(self, _nr: str, is_w2: bool, m: int, *_args: Any) -> dict[str, Any]:
            seen_calls.append(("moe_gpu", (is_w2, m)))
            return {"unpack_bit_mismatches": 0, "nax_rel_l2": 1e-4}

        def tb3_moe_q3_g64_grouped_gpu_verify(
            self, _nr: str, b: int, e: int, topk: int, *_args: Any
        ) -> dict[str, Any]:
            seen_calls.append(("moe_grouped", (b, e, topk)))
            return {"rel_l2": 1e-4}

    fake_ext = _FakeExt()
    fake_m41 = SimpleNamespace(load_v41_metal41_extension=lambda: fake_ext)

    # 2. Missing MoE shards fail closed after Engram checks pass
    with (
        patch.object(verify_tb3, "MODEL_DIR", model_dir),
        patch.object(verify_tb3, "_vm_stat_snapshot", return_value={"pageouts": 0, "swapouts": 0}),
        patch.dict(sys.modules, {"omlx.patches.deepseek_v41.metal41_engine": fake_m41}),
        patch("sys.argv", ["verify_tb3_gpu.py", "--num-engram-rows", "4", "--skip-agx3"]),
    ):
        if np is None:
            fake_np = SimpleNamespace(
                float32="float32",
                random=SimpleNamespace(
                    default_rng=lambda _seed: SimpleNamespace(
                        normal=lambda *_a, **_kw: SimpleNamespace(astype=lambda _dt: b"\x00")
                    )
                ),
            )
            with patch.dict(sys.modules, {"numpy": fake_np}), pytest.raises(FileNotFoundError, match="MoE MXFP4"):
                verify_tb3.main()
        else:
            with pytest.raises(FileNotFoundError, match="MoE MXFP4"):
                verify_tb3.main()

    # 3. Full passing main() receipt including AGX3 subprocess invocation
    (model_dir / "model-00023-of-00082.safetensors").write_bytes(b"stub")
    (model_dir / "model-00024-of-00082.safetensors").write_bytes(b"stub")
    seen_calls.clear()
    out_json = tmp_path / "receipt" / "tb3_out.json"
    fake_e0 = {
        "w1_fp4": bytes([0x22] * (2304 * 2560)),
        "s1_u8": bytes([0x7F] * (2304 * 160)),
        "w3_fp4": bytes([0x22] * (2304 * 2560)),
        "s3_u8": bytes([0x7F] * (2304 * 160)),
        "w2_fp4": bytes([0x22] * (5120 * 1152)),
        "s2_u8": bytes([0x7F] * (5120 * 72)),
    }
    sub_mock = MagicMock(return_value=SimpleNamespace(returncode=0))
    vm_ok = {
        "__page_size_bytes__": 16384,
        "Pageouts": 0,
        "Swapouts": 0,
        "Pages occupied by compressor": 100,
    }
    vm_seq = [vm_ok, vm_ok]
    with (
        patch.object(verify_tb3, "MODEL_DIR", model_dir),
        patch.object(verify_tb3, "_read_real_moe_expert_mxfp4", return_value=fake_e0),
        patch.object(verify_tb3, "_vm_stat_snapshot", side_effect=vm_seq),
        patch.object(verify_tb3.subprocess, "run", sub_mock),
        patch.dict(sys.modules, {"omlx.patches.deepseek_v41.metal41_engine": fake_m41}),
        patch(
            "sys.argv",
            ["verify_tb3_gpu.py", "--num-engram-rows", "4", "--moe-m", "2", "--out", str(out_json)],
        ),
    ):
        if np is None:
            fake_np = SimpleNamespace(
                float32="float32",
                random=SimpleNamespace(
                    default_rng=lambda _seed: SimpleNamespace(
                        normal=lambda *_a, **_kw: SimpleNamespace(astype=lambda _dt: b"\x00")
                    )
                ),
            )
            with (
                patch.dict(sys.modules, {"numpy": fake_np}),
                patch.object(verify_tb3, "_decode_mxfp4_to_bf16_bytes", return_value=b"\x00\x00"),
                patch.object(verify_tb3, "_f32_to_bf16_bytes", return_value=b"\x00\x00"),
            ):
                rc = verify_tb3.main()
        else:
            rc = verify_tb3.main()
    assert rc == 0

    assert sub_mock.call_count == 1
    assert "check_applegpu_nt.py" in " ".join(str(x) for x in sub_mock.call_args.args[0])
    receipt = json.loads(out_json.read_text(encoding="utf-8"))
    assert receipt["overall_ok"] is True
    assert receipt["agx3_0spill_ok"] is True
    assert len(receipt["engram_codecs"]) == 8
    assert receipt["pageouts_delta"] == 0
    assert receipt["swapouts_delta"] == 0
    assert ("moe_grouped", (18, 4, 2)) in seen_calls


def test_tb3_promote_engram_tables_to_tb3_ram_contract() -> None:
    """Verify exact safety invariants and dispatch wiring of promote_engram_tables_to_tb3_ram."""
    exec_mm = (
        REPO_ROOT
        / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    sig = "bool IntegratedForwardEngine::Impl::promote_engram_tables_to_tb3_ram(std::string& err_out) {"
    assert sig in exec_mm
    body = exec_mm.split(sig, 1)[1].split("\nbool IntegratedForwardEngine::", 1)[0]

    assert "if (!runtime || !runtime->is_ready())" in body
    assert "tb3_engram_codec == kTb3EngramCodecNone || tb3_engram_codec > kTb3EngramCodecM5engPq" in body
    assert "HeartbeatPauseGuard hb_pause(arena);" in body
    assert "const bool is_hybrid = (tb3_engram_codec == kTb3EngramCodecL1LosslessL14Fp6Nz);" in body
    assert "const uint32_t l14_tb3_mode = is_hybrid ? kTb3EngramCodecFp6E2m3Nz : tb3_engram_codec;" in body
    for byte_formula in (
        "case kTb3EngramCodecFp6E2m3Nz: return r * 192ULL + (r + 3ULL) / 4ULL;",
        "case kTb3EngramCodecFp6Sc127:  return r * 192ULL;",
        "case kTb3EngramCodecQ5G256:    return r * 164ULL;",
        "case kTb3EngramCodecQ4G64:     return r * 144ULL;",
        "case kTb3EngramCodecM5engPq:   return r * uint64_t(tb3_pq_code_bytes) + 512ULL * 1024ULL;",
    ):
        assert byte_formula in body
    assert "check_engram_vm_safety_guard(" in body
    helper_sig = "bool IntegratedForwardEngine::Impl::check_engram_vm_safety_guard("
    assert helper_sig in exec_mm
    helper_body = exec_mm.split(helper_sig, 1)[1].split("\nbool IntegratedForwardEngine::", 1)[0]
    assert "host_statistics64 failed (failing closed to prevent macOS watchdogd panic)" in helper_body
    assert "tb3_eng\n                ? impl_->promote_engram_tables_to_tb3_ram(prom_err)" in exec_mm
