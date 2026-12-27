# SPDX-License-Identifier: MIT
"""Pure-Python zero-MLX unit tests for NP-12 (safe on Linux proof-fleet).

Covers:
  - omlx/utils/image.py vision_config_hash, compute_image_hash,
    compute_per_image_hashes, and image_hash_prefixes
  - Static source audits and compiled pure-CPU C++20 behavioral tests for
    ane_hybrid.mm (validated_ane_instance, checked_fp16_shape_bytes,
    ane_planar validation, multi-IO EvalResult timeout/latched-error state),
    bindings.cpp, model.py, and ane_vit.py
  - scripts/verify_np12_w05_fifo.py pure-CPU helpers:
    * _ensure_quant_matmul_ane_ext (--with-custom-kernel, clean child process,
      no importlib.reload on C extension .so)
    * _validate_w05_results_fail_closed (incl. item_9_b3_to_b7_uma_droop)
    * _load_real_compact_vit_weights (BF16/F32/F16 + explicit ValueError)
    * _snapshot_vm_stat, _rel_l2, _cos_sim, default --out outside repo artifacts
    * run_phase_b_live subprocess args (--build-dir, cwd=REPO_ROOT, cpu test file)
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from omlx.utils.image import (
    compute_image_hash,
    compute_per_image_hashes,
    image_hash_prefixes,
    vision_config_hash,
)

_CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = (
    (_CANDIDATE_ROOT / "omlx").resolve().parent
    if (_CANDIDATE_ROOT / "omlx").is_dir()
    else Path.cwd().resolve()
)


def _load_verify_script() -> Any:
    script_path = REPO_ROOT / "scripts" / "verify_np12_w05_fifo.py"
    spec = importlib.util.spec_from_file_location(
        "verify_np12_w05_fifo_cpu_mod", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_cfg(**overrides: Any) -> SimpleNamespace:
    base = {
        "dim": 32,
        "vision_n_layers": 1,
        "vision_dim": 16,
        "vision_n_heads": 2,
        "vision_inter_dim": 32,
        "vision_rope_theta": 10000.0,
        "vision_patch_size": 14,
        "vision_downsample_ratio": 3,
        "vision_max_n_token": 1024,
        "vision_min_pixels": 544 * 544,
        "vision_max_wh_ratio": None,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_image_hash_and_vision_config_hash_pure_cpu() -> None:
    """Image hashes and prefixes fold full vision tower geometry and model dim."""
    img0 = Image.new("RGB", (32, 32), (100, 120, 140))
    img1 = Image.new("RGB", (32, 32), (20, 40, 60))
    cfg_base = _tiny_cfg()
    h_base = vision_config_hash(cfg_base)

    for field_name, alt_val in (
        ("dim", 64),
        ("vision_n_layers", 2),
        ("vision_dim", 32),
        ("vision_n_heads", 4),
        ("vision_inter_dim", 64),
        ("vision_rope_theta", 50000.0),
        ("vision_patch_size", 16),
        ("vision_downsample_ratio", 2),
    ):
        alt_cfg = _tiny_cfg(**{field_name: alt_val})
        assert vision_config_hash(alt_cfg) != h_base

    # Dict config matches object config; explicit None values fall back to defaults cleanly
    assert vision_config_hash(vars(cfg_base)) == h_base
    assert vision_config_hash({"vision_rope_theta": None, "vision_norm_eps": None}) == (
        vision_config_hash({"vision_rope_theta": 10000.0, "vision_norm_eps": 1e-6})
    )

    # Prefixes match compute_image_hash([img0]), compute_image_hash([img0, img1])
    prefixes = image_hash_prefixes([img0, img1], vision_config=cfg_base)
    assert prefixes == [
        compute_image_hash([img0], vision_config=cfg_base),
        compute_image_hash([img0, img1], vision_config=cfg_base),
    ]
    assert prefixes != image_hash_prefixes(
        [img0, img1], vision_config=_tiny_cfg(vision_dim=32)
    )
    assert compute_per_image_hashes([img0], vision_config=cfg_base) != (
        compute_per_image_hashes([img0], vision_config=_tiny_cfg(dim=64))
    )


def test_ane_hybrid_model_and_ane_vit_static_source_audit() -> None:
    """Static pure-Python audit of ane_hybrid.mm, model.py, and ane_vit.py."""
    mm_txt = (
        REPO_ROOT
        / "omlx"
        / "custom_kernels"
        / "quant_matmul"
        / "csrc"
        / "ane"
        / "ane_hybrid.mm"
    ).read_text(encoding="utf-8")
    mm_compact = re.sub(r"\s+", " ", mm_txt)
    assert "load_or_compile_ane_model( model, identifier, ane_instance, @{}, mil" not in mm_compact
    assert "#include <optional>" in mm_txt
    assert "ane_die_dispatch_queue(" in mm_txt
    assert "dispatch_release(attr);" not in mm_txt
    assert "ane_planar_transfer_stream(model->ane_instance())" in mm_txt
    assert "ane_compile_multi_io_program(" in mm_txt
    assert mm_txt.count("aned_compile_mutex()") >= 7
    assert 'Prior ANE multi-IO evaluation failed: " + st->latched_error' in mm_txt
    assert "weight_blob.size() > 0 && weight_blob.size() < 128" not in mm_txt
    assert "int validated_ane_instance(int ane_instance)" in mm_txt
    assert 'ane_instance must be in [0, 4], got ' in mm_txt
    assert mm_txt.count("validated_ane_instance(ane_instance)") >= 3
    assert "dispatch_semaphore_create" not in mm_txt
    assert "result->cv.wait_for(" in mm_txt

    model_txt = (
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "model.py"
    ).read_text(encoding="utf-8")
    assert 'if kwargs.get("image_mask") is None:' in model_txt

    ane_vit_txt = (
        REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "ane_vit.py"
    ).read_text(encoding="utf-8")
    assert "sdpa_tgt = math.sqrt(8192.0 / float(head_dim))" in ane_vit_txt
    assert "q_ab = abs(x=q_sc0)" in ane_vit_txt
    assert "k_ab = abs(x=k_rot)" in ane_vit_txt
    assert "with self._cache_lock:\n            self._closed = True" in ane_vit_txt


def test_verify_np12_w05_fifo_pure_cpu_guards(tmp_path: Path) -> None:
    """Zero-MLX tests for verify_np12_w05_fifo.py helpers, fail-closed gate, and rebuild path."""
    v_mod = _load_verify_script()

    assert v_mod._rel_l2(np.array([1.0]), np.array([0.0])) == pytest.approx(1.0)
    assert v_mod._rel_l2(np.array([1.0]), np.array([2.0])) == pytest.approx(0.5)
    assert v_mod._cos_sim(np.zeros(4), np.zeros(4)) == 1.0
    assert v_mod._cos_sim(np.zeros(4), np.ones(4)) == 0.0
    assert v_mod._cos_sim(np.ones(4), np.ones(4)) == pytest.approx(1.0)

    # Default --out stays outside REPO_ROOT / "artifacts"
    captured_args: dict[str, Any] = {}
    with (
        patch("sys.argv", ["verify_np12_w05_fifo.py"]),
        patch.object(
            v_mod,
            "run_phase_b_live",
            side_effect=lambda a: captured_args.update(out=a.out) or 0,
        ),
    ):
        assert v_mod.main() == 0
    assert (REPO_ROOT / "artifacts") not in Path(captured_args["out"]).parents

    # _snapshot_vm_stat parses page size, pageouts, swapouts, and compressor GiB; fails closed on incomplete output
    sample_vm = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pageouts:                                   42.\n"
        "Swapouts:                                    0.\n"
        "Pages occupied by compressor:            65536.\n"
    )
    with patch.object(v_mod.subprocess, "check_output", return_value=sample_vm):
        snap = v_mod._snapshot_vm_stat()
        assert snap is not None
        assert snap["pageouts"] == 42 and snap["swapouts"] == 0
        assert snap["compressor_gib"] == pytest.approx(1.0)
    sample_vm_4k = (
        "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"
        "Pageouts:                                    0.\n"
        "Swapouts:                                    1.\n"
        "Pages occupied by compressor:           262144.\n"
    )
    with patch.object(v_mod.subprocess, "check_output", return_value=sample_vm_4k):
        snap_4k = v_mod._snapshot_vm_stat()
        assert snap_4k is not None
        assert snap_4k["pageouts"] == 0 and snap_4k["swapouts"] == 1
        assert snap_4k["compressor_gib"] == pytest.approx(1.0)
    # Missing any required counter -> None
    for incomplete in (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPageouts: 0.\nSwapouts: 0.\n",
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPageouts: 0.\nPages occupied by compressor: 0.\n",
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nSwapouts: 0.\nPages occupied by compressor: 0.\n",
    ):
        with patch.object(v_mod.subprocess, "check_output", return_value=incomplete):
            assert v_mod._snapshot_vm_stat() is None
    with patch.object(
        v_mod.subprocess, "check_output", side_effect=FileNotFoundError("no vm_stat")
    ):
        assert v_mod._snapshot_vm_stat() is None

    # _ensure_quant_matmul_ane_ext uses --with-custom-kernel and clean child subprocess
    fake_ane_ok = SimpleNamespace(ane_multi_io_available=lambda: True)
    fake_qm_pkg_ok = SimpleNamespace(ane=fake_ane_ok)
    with (
        patch.object(v_mod, "_check_ane_multi_io_in_child", side_effect=[False, True]),
        patch.object(v_mod.subprocess, "check_call", return_value=0) as mock_build,
        patch.dict(
            "sys.modules",
            {
                "omlx.custom_kernels.quant_matmul": fake_qm_pkg_ok,
                "omlx.custom_kernels.quant_matmul.ane": fake_ane_ok,
            },
        ),
    ):
        v_mod._ensure_quant_matmul_ane_ext()
        mock_build.assert_called_once()
        build_cmd = mock_build.call_args.args[0]
        assert "--with-custom-kernel" in build_cmd
        assert "build_ext" in build_cmd
        assert "--inplace" in build_cmd
        assert mock_build.call_args.kwargs["cwd"] == str(REPO_ROOT)

    # Child subprocess still False after rebuild -> fail closed
    with (
        patch.object(v_mod, "_check_ane_multi_io_in_child", side_effect=[False, False]),
        patch.object(v_mod.subprocess, "check_call", return_value=0),
        pytest.raises(RuntimeError, match="still False"),
    ):
        v_mod._ensure_quant_matmul_ane_ext()

    # Child True but parent False -> fail closed
    fake_ane_bad = SimpleNamespace(ane_multi_io_available=lambda: False)
    fake_qm_pkg_bad = SimpleNamespace(ane=fake_ane_bad)
    with (
        patch.object(v_mod, "_check_ane_multi_io_in_child", return_value=True),
        patch.dict(
            "sys.modules",
            {
                "omlx.custom_kernels.quant_matmul": fake_qm_pkg_bad,
                "omlx.custom_kernels.quant_matmul.ane": fake_ane_bad,
            },
        ),
        pytest.raises(RuntimeError, match="False in parent"),
    ):
        v_mod._ensure_quant_matmul_ane_ext()

    # _check_ane_multi_io_in_child maps return code 0/1 to bool
    with patch.object(
        v_mod.subprocess,
        "run",
        side_effect=[
            subprocess.CompletedProcess([], 0),
            subprocess.CompletedProcess([], 1),
        ],
    ):
        assert v_mod._check_ane_multi_io_in_child() is True
        assert v_mod._check_ane_multi_io_in_child() is False

    # _validate_w05_results_fail_closed checks item_9_b3_to_b7_uma_droop and multimodal KLD keys
    w05_payload: dict[str, Any] = {
        "status": "PASS",
        "items_1_to_5_vit_aligner_sweep": {
            "S_1521_39x39": {
                "pad_gray_127": {
                    "vit_dual_parity": {
                        "collapsed": 0,
                        "nonfinite": 0,
                        "dual_parity_pass": True,
                    },
                    "aligner_dual_parity": {
                        "collapsed": 0,
                        "nonfinite": 0,
                        "dual_parity_pass": True,
                    },
                }
            }
        },
        "items_6_and_8_dual_ane_mil_clpc": {
            "clpc_rootless_available": True,
            "s_max_ane_fused_sdpa": 4096,
            "s_max_ane_dense_16h": 1024,
        },
        "item_7_anemll60_2d_rope": {"all_host_iosurface_pass": True},
        "item_9_b3_to_b7_uma_droop": {"B3": {"uma_droop_pct": 0.1}},
        "item_10a_vision_cache_10_breaks": {"remaining_np12_breaks_to_fix": 0},
        "item_10b_40l_multimodal_gate2_kld": {
            "m2_vs_fp32_ref": {"gate2": {"gate2_option_a_pass": True}}
        },
        "vm_guard": {"vm_guard_ok": True},
    }
    v_mod._validate_w05_results_fail_closed(w05_payload)
    bad_variants = [
        {**w05_payload, "status": "VM_GUARD_FAIL"},
        {**w05_payload, "vm_guard": {"vm_guard_ok": False}},
        {
            **w05_payload,
            "items_6_and_8_dual_ane_mil_clpc": {
                "clpc_rootless_available": False,
                "s_max_ane_fused_sdpa": 4096,
            },
        },
        {
            **w05_payload,
            "items_6_and_8_dual_ane_mil_clpc": {
                "clpc_rootless_available": True,
                "s_max_ane_fused_sdpa": 0,
                "s_max_ane_dense_16h": 0,
            },
        },
        {**w05_payload, "item_7_anemll60_2d_rope": {"all_host_iosurface_pass": False}},
        {**w05_payload, "item_9_b3_to_b7_uma_droop": {}},
        {k: v for k, v in w05_payload.items() if k != "item_9_b3_to_b7_uma_droop"},
        {
            **w05_payload,
            "item_10a_vision_cache_10_breaks": {"remaining_np12_breaks_to_fix": 1},
        },
        {**w05_payload, "items_1_to_5_vit_aligner_sweep": {}},
        {
            **w05_payload,
            "items_1_to_5_vit_aligner_sweep": {
                "S_1521_39x39": {
                    "pad_gray_127": {
                        "vit_dual_parity": {
                            "collapsed": 1,
                            "nonfinite": 0,
                            "dual_parity_pass": False,
                        },
                        "aligner_dual_parity": {
                            "collapsed": 0,
                            "nonfinite": 0,
                            "dual_parity_pass": True,
                        },
                    }
                }
            },
        },
        {
            **w05_payload,
            "item_10b_40l_multimodal_gate2_kld": {
                "m2_vs_fp32_ref": {"gate2": {"gate2_option_a_pass": False}}
            },
        },
    ]
    for bad in bad_variants:
        with pytest.raises(RuntimeError):
            v_mod._validate_w05_results_fail_closed(bad)

    # run_phase_b_live passes cwd=REPO_ROOT, cpu test file, and explicit --build-dir
    w05_mock_out = tmp_path / "w0_5_np12_live_results.json"
    live_args = SimpleNamespace(
        out=tmp_path / "phase_b_summary.json",
        w05_script=tmp_path / "fake_w05.py",
        model_path=tmp_path,
        build_dir=tmp_path / "build",
        mil_probe_bin=tmp_path / "fake_mil",
        ane_reps=1,
    )
    seen_cmds: list[list[str]] = []
    seen_pytest: dict[str, Any] = {}

    def _fake_pytest_call(cmd: list[str], **kw: Any) -> int:
        seen_pytest["cmd"] = list(cmd)
        seen_pytest["cwd"] = kw.get("cwd")
        return 0

    def _fake_check_call(cmd: list[str], **kw: Any) -> int:
        seen_cmds.append(list(cmd))
        w05_mock_out.write_text(json.dumps(w05_payload), encoding="utf-8")
        return 0

    with (
        patch.object(v_mod, "_ensure_quant_matmul_ane_ext"),
        patch.object(
            v_mod,
            "_verify_production_ane_executor_live",
            return_value={"fused_sdpa": {"die1": {"nonfinite": 0}}},
        ) as mock_live,
        patch.object(v_mod.subprocess, "call", side_effect=_fake_pytest_call),
        patch.object(v_mod.subprocess, "check_call", side_effect=_fake_check_call),
    ):
        assert v_mod.run_phase_b_live(live_args) == 0
    assert seen_pytest["cwd"] == str(REPO_ROOT)
    assert any("test_np12_vision_cache_cpu.py" in p for p in seen_pytest["cmd"])
    assert mock_live.call_args.kwargs["check_vm_stat"] is True
    assert "--build-dir" in seen_cmds[0]
    assert str(live_args.build_dir) in seen_cmds[0]
    written = json.loads(live_args.out.read_text(encoding="utf-8"))
    for k in w05_payload:
        assert k in written["w0_5_summary"]

    with (
        patch.object(v_mod, "_ensure_quant_matmul_ane_ext"),
        patch.object(v_mod.subprocess, "call", return_value=2),
        pytest.raises(RuntimeError, match="rc=2"),
    ):
        v_mod.run_phase_b_live(live_args)

    # _load_real_compact_vit_weights supports BF16/F32/F16 and rejects unsupported dtype
    def _write_shard(st_dir: Path, norm_dtype: str, norm_raw: bytes) -> None:
        st_dir.mkdir(parents=True, exist_ok=True)
        st_keys = {
            "vision.patch_embed.proj.weight": ("BF16", [2, 2], np.full((4,), 0x3F80, dtype=np.uint16).tobytes()),
            "vision.patch_embed.proj.bias": ("F32", [2], np.zeros((2,), dtype=np.float32).tobytes()),
            "vision.norm.weight": (norm_dtype, [2], norm_raw),
            "aligner.w1.weight": ("BF16", [2, 2], np.full((4,), 0x3F80, dtype=np.uint16).tobytes()),
            "aligner.w1.bias": ("F32", [2], np.zeros((2,), dtype=np.float32).tobytes()),
            "aligner.w2.weight": ("BF16", [2, 2], np.full((4,), 0x3F80, dtype=np.uint16).tobytes()),
            "aligner.w2.bias": ("F32", [2], np.zeros((2,), dtype=np.float32).tobytes()),
            "vision.blocks.0.norm1.weight": ("F32", [2], np.ones((2,), dtype=np.float32).tobytes()),
            "vision.blocks.0.attn.wqkv.weight": ("BF16", [6, 2], np.full((12,), 0x3F80, dtype=np.uint16).tobytes()),
            "vision.blocks.0.attn.wqkv.bias": ("F32", [6], np.zeros((6,), dtype=np.float32).tobytes()),
            "vision.blocks.0.attn.wo.weight": ("BF16", [2, 2], np.full((4,), 0x3F80, dtype=np.uint16).tobytes()),
            "vision.blocks.0.attn.wo.bias": ("F32", [2], np.zeros((2,), dtype=np.float32).tobytes()),
            "vision.blocks.0.norm2.weight": ("F32", [2], np.ones((2,), dtype=np.float32).tobytes()),
            "vision.blocks.0.ffn.w1.weight": ("BF16", [4, 2], np.full((8,), 0x3F80, dtype=np.uint16).tobytes()),
            "vision.blocks.0.ffn.w2.weight": ("BF16", [2, 2], np.full((4,), 0x3F80, dtype=np.uint16).tobytes()),
        }
        hdr_map: dict[str, Any] = {}
        payload_buf = bytearray()
        wmap: dict[str, str] = {}
        for sk, (dt, sh, raw_b) in st_keys.items():
            off0 = len(payload_buf)
            payload_buf.extend(raw_b)
            hdr_map[sk] = {"dtype": dt, "shape": sh, "data_offsets": [off0, len(payload_buf)]}
            wmap[sk] = "shard.safetensors"
        hdr_bytes = json.dumps(hdr_map).encode("utf-8")
        (st_dir / "shard.safetensors").write_bytes(
            struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + payload_buf
        )
        (st_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": wmap}), encoding="utf-8"
        )

    ok_dir = tmp_path / "fake_st_ok"
    _write_shard(ok_dir, "F16", np.ones((2,), dtype=np.float16).tobytes())
    loaded_w = v_mod._load_real_compact_vit_weights(ok_dir)
    assert loaded_w["pe_w"].shape == (2, 2) and float(loaded_w["pe_w"][0, 0]) == pytest.approx(1.0)
    assert loaded_w["vnorm_w"].shape == (2,) and float(loaded_w["vnorm_w"][0]) == pytest.approx(1.0)

    bad_dir = tmp_path / "fake_st_bad"
    _write_shard(bad_dir, "I32", np.ones((2,), dtype=np.int32).tobytes())
    with pytest.raises(ValueError, match="Unsupported safetensors dtype"):
        v_mod._load_real_compact_vit_weights(bad_dir)


def _extract_brace_block(src: str, signature: str) -> str:
    start = src.index(signature)
    brace_open = src.index("{", start)
    depth = 0
    for idx in range(brace_open, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unclosed block for signature: {signature}")


def test_ane_hybrid_cpp_validation_timeout_and_planar_behavior() -> None:
    """Compile and run verbatim C++20 ANE validation, timeout, latch, and bindings checks (zero GPU/ANE)."""
    ane_dir = REPO_ROOT / "omlx" / "custom_kernels" / "quant_matmul" / "csrc"
    mm_txt = (ane_dir / "ane" / "ane_hybrid.mm").read_text(encoding="utf-8")
    bindings_txt = (ane_dir / "bindings.cpp").read_text(encoding="utf-8")

    # Verify nanobind surface in bindings.cpp exposes ane_instance and AneMultiIOProgram.
    for required_binding in (
        'def_prop_ro(\n          "ane_instance",\n          &omlx::quant_matmul::AneLinearModel::ane_instance)',
        'nb::class_<omlx::quant_matmul::AneMultiIOProgram>(m, "AneMultiIOProgram")',
        '&omlx::quant_matmul::AneMultiIOProgram::ane_instance',
        '&omlx::quant_matmul::AneMultiIOProgram::input_count',
        '&omlx::quant_matmul::AneMultiIOProgram::output_count',
        '&omlx::quant_matmul::AneMultiIOProgram::weight_bytes',
        '&omlx::quant_matmul::AneMultiIOProgram::has_error',
        '&omlx::quant_matmul::AneMultiIOProgram::evaluate',
        'm.def("ane_compile_program", &omlx::quant_matmul::ane_compile_program',
        'm.def("ane_compile_multi_io_program",\n        &omlx::quant_matmul::ane_compile_multi_io_program',
        '"ane_instance"_a = 0',
        'nb::call_guard<nb::gil_scoped_release>()',
    ):
        assert required_binding in bindings_txt, f"missing binding: {required_binding}"

    # Extract verbatim pure-C++20 functions/guards from ane_hybrid.mm.
    fn_validate_inst = _extract_brace_block(
        mm_txt, "int validated_ane_instance(int ane_instance)"
    )
    fn_checked_bytes = _extract_brace_block(
        mm_txt, "size_t checked_fp16_shape_bytes(const std::vector<int> &shape)"
    )
    struct_eval_result = _extract_brace_block(mm_txt, "struct EvalResult")
    planar_guard_start = mm_txt.index(
        "if (!model || x.ndim() != 2 || x.dtype() != float16 || !row_contiguous(x) ||"
    )
    planar_guard_end = mm_txt.index(
        'throw std::runtime_error("ANE program has a prior execution failure");',
        planar_guard_start,
    ) + len('throw std::runtime_error("ANE program has a prior execution failure");')
    planar_guard_stmt = mm_txt[planar_guard_start:planar_guard_end]

    eval_validate_start = mm_txt.index("if (has_error()) {")
    eval_validate_end = mm_txt.index("arr.eval();", eval_validate_start)
    eval_validate_stmt = mm_txt[eval_validate_start:eval_validate_end]

    wait_start = mm_txt.index("bool finished = false;")
    wait_end = mm_txt.index("std::vector<array> out_arrays;", wait_start)
    wait_stmt = mm_txt[wait_start:wait_end]

    assert "kAneWaitTimeout" in wait_stmt
    assert "result->cv.wait_for(" in wait_stmt
    assert 'st->latched_error = "ANE multi-IO evaluation timed out";' in wait_stmt

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler (clang++ or g++) is required"

    driver_cpp = f"""
#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(__clang__) && !defined(__FLT16_MANT_DIG__)
using _Float16 = uint16_t;
#endif
static_assert(sizeof(_Float16) == 2, "fp16 storage must be 2 bytes");

enum DType {{ float16, float32 }};

struct StubArray {{
  DType dt;
  bool contig;
  std::vector<int> sh;
  std::vector<uint8_t> bytes;
  DType dtype() const {{ return dt; }}
  int ndim() const {{ return static_cast<int>(sh.size()); }}
  int shape(int d) const {{ return sh.at(static_cast<size_t>(d)); }}
  void eval() {{}}
  template <typename T> const T *data() const {{
    return reinterpret_cast<const T *>(bytes.data());
  }}
}};

inline bool row_contiguous(const StubArray &a) {{ return a.contig; }}

struct StubPlanarModel {{
  int in_d;
  int seq_l;
  int inst;
  bool err;
  int input_dim() const {{ return in_d; }}
  int sequence_length() const {{ return seq_l; }}
  int ane_instance() const {{ return inst; }}
  bool has_error() const {{ return err; }}
}};

using array = StubArray;
using AneLinearModel = StubPlanarModel;

{fn_validate_inst}

{fn_checked_bytes}

static int check_planar_guard(
    const array &x, const std::shared_ptr<AneLinearModel> &model) {{
  {planar_guard_stmt}
  return validated_ane_instance(model->ane_instance());
}}

struct MultiIOState {{
  std::vector<std::vector<int>> input_shapes;
  std::vector<size_t> input_bytes;
  std::mutex error_mutex;
  std::string latched_error;
}};

struct MultiIOHarness {{
  std::shared_ptr<MultiIOState> state_;
  std::chrono::milliseconds kAneWaitTimeout{{40}};

  bool has_error() {{
    std::lock_guard<std::mutex> lock(state_->error_mutex);
    return !state_->latched_error.empty();
  }}

  std::vector<std::vector<uint8_t>> evaluate_with_worker(
      const std::vector<array> &inputs,
      std::function<void(std::shared_ptr<MultiIOState>, std::vector<std::vector<uint8_t>> &, bool &, std::string &)> work,
      std::thread *out_thread = nullptr) {{
    {eval_validate_stmt}
      const size_t nbytes = state_->input_bytes[i];
      host_inputs[i].resize(nbytes);
      std::memcpy(host_inputs[i].data(), arr.data<uint8_t>(), nbytes);
    }}

    {struct_eval_result};
    auto result = std::make_shared<EvalResult>();
    auto st = state_;
    auto finish_eval = [result]() {{
      {{
        std::lock_guard<std::mutex> lock(result->mu);
        result->done = true;
      }}
      result->cv.notify_one();
    }};

    std::thread worker([st, result, work, finish_eval]() {{
      bool ok = false;
      std::string err;
      std::vector<std::vector<uint8_t>> outs;
      work(st, outs, ok, err);
      result->ok = ok;
      result->error = err;
      result->outputs = std::move(outs);
      if (!ok) {{
        std::lock_guard<std::mutex> lock(st->error_mutex);
        if (st->latched_error.empty()) {{
          st->latched_error = result->error;
        }}
      }}
      finish_eval();
    }});
    if (out_thread) {{
      *out_thread = std::move(worker);
    }} else {{
      worker.detach();
    }}

    {wait_stmt}
    return result->outputs;
  }}
}};

template <typename Ex, typename Fn>
static std::string expect_throw(Fn &&fn, const std::string &needle) {{
  try {{
    fn();
  }} catch (const Ex &e) {{
    std::string msg = e.what();
    assert(msg.find(needle) != std::string::npos);
    return msg;
  }}
  std::cerr << "expected exception containing: " << needle << "\\n";
  std::abort();
}}

int main() {{
  // 1. validated_ane_instance bounds
  for (int i = 0; i <= 4; ++i) {{
    assert(validated_ane_instance(i) == i);
  }}
  for (int bad : {{-1, -100, 5, 6, INT_MIN, INT_MAX}}) {{
    expect_throw<std::invalid_argument>(
        [bad] {{ (void)validated_ane_instance(bad); }},
        "ane_instance must be in [0, 4], got " + std::to_string(bad));
  }}

  // 2. checked_fp16_shape_bytes bounds and overflow guard
  assert(checked_fp16_shape_bytes({{1}}) == 2);
  assert(checked_fp16_shape_bytes({{1, 32, 64}}) == 4096);
  expect_throw<std::invalid_argument>(
      [] {{ (void)checked_fp16_shape_bytes({{}}); }}, "non-empty");
  expect_throw<std::invalid_argument>(
      [] {{ (void)checked_fp16_shape_bytes({{2, 0}}); }}, "positive");
  expect_throw<std::invalid_argument>(
      [] {{ (void)checked_fp16_shape_bytes({{-3, 4}}); }}, "positive");
  expect_throw<std::overflow_error>(
      [] {{ (void)checked_fp16_shape_bytes({{1000000, 1000000, 10000000}}); }},
      "overflow");

  // 3. ane_planar shape, rank, dtype, contiguity, alignment, and latched-error guards
  auto ok_model = std::make_shared<StubPlanarModel>(StubPlanarModel{{8, 64, 1, false}});
  StubArray valid_x{{float16, true, {{8, 64}}, std::vector<uint8_t>(8 * 64 * 2, 0)}};
  assert(check_planar_guard(valid_x, ok_model) == 1);
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(valid_x, nullptr); }}, "ANE planar I/O");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(StubArray{{float16, true, {{512}}, {{}}}}, ok_model); }},
      "ANE planar I/O");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(StubArray{{float32, true, {{8, 64}}, {{}}}}, ok_model); }},
      "ANE planar I/O");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(StubArray{{float16, false, {{8, 64}}, {{}}}}, ok_model); }},
      "ANE planar I/O");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(StubArray{{float16, true, {{16, 64}}, {{}}}}, ok_model); }},
      "ANE planar I/O");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(StubArray{{float16, true, {{8, 32}}, {{}}}}, ok_model); }},
      "ANE planar I/O");
  auto unaligned_model = std::make_shared<StubPlanarModel>(StubPlanarModel{{8, 48, 1, false}});
  expect_throw<std::invalid_argument>(
      [&] {{ (void)check_planar_guard(StubArray{{float16, true, {{8, 48}}, {{}}}}, unaligned_model); }},
      "ANE planar I/O");
  auto err_model = std::make_shared<StubPlanarModel>(StubPlanarModel{{8, 64, 1, true}});
  expect_throw<std::runtime_error>(
      [&] {{ (void)check_planar_guard(valid_x, err_model); }},
      "prior execution failure");

  // 4. Multi-IO input validation + EvalResult completion, error latch, and timeout latch
  auto st_ok = std::make_shared<MultiIOState>();
  st_ok->input_shapes = {{{{1, 2}}}};
  st_ok->input_bytes = {{4}};
  MultiIOHarness h_ok{{st_ok}};
  StubArray mi_ok{{float16, true, {{1, 2}}, {{1, 2, 3, 4}}}};
  expect_throw<std::invalid_argument>(
      [&] {{ (void)h_ok.evaluate_with_worker({{}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "input count mismatch");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)h_ok.evaluate_with_worker({{StubArray{{float32, true, {{1, 2}}, {{}}}}}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "row-contiguous float16");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)h_ok.evaluate_with_worker({{StubArray{{float16, false, {{1, 2}}, {{}}}}}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "row-contiguous float16");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)h_ok.evaluate_with_worker({{StubArray{{float16, true, {{2}}, {{}}}}}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "input rank mismatch");
  expect_throw<std::invalid_argument>(
      [&] {{ (void)h_ok.evaluate_with_worker({{StubArray{{float16, true, {{1, 4}}, {{}}}}}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "input shape mismatch");
  assert(!h_ok.has_error());

  std::thread ok_t;
  auto outs = h_ok.evaluate_with_worker(
      {{mi_ok}},
      [](std::shared_ptr<MultiIOState>, std::vector<std::vector<uint8_t>> &o, bool &ok, std::string &) {{
        o.push_back({{9, 8, 7, 6}});
        ok = true;
      }},
      &ok_t);
  ok_t.join();
  assert(!h_ok.has_error());
  assert(outs.size() == 1 && outs[0] == (std::vector<uint8_t>{{9, 8, 7, 6}}));

  // Worker error latches error and blocks later calls
  auto st_err = std::make_shared<MultiIOState>();
  st_err->input_shapes = {{{{1, 2}}}};
  st_err->input_bytes = {{4}};
  MultiIOHarness h_err{{st_err}};
  std::thread err_t;
  expect_throw<std::runtime_error>(
      [&] {{
        (void)h_err.evaluate_with_worker(
            {{mi_ok}},
            [](std::shared_ptr<MultiIOState>, std::vector<std::vector<uint8_t>> &, bool &ok, std::string &e) {{
              ok = false;
              e = "mock ANE kernel error";
            }},
            &err_t);
      }},
      "mock ANE kernel error");
  err_t.join();
  assert(h_err.has_error());
  expect_throw<std::runtime_error>(
      [&] {{ (void)h_err.evaluate_with_worker({{mi_ok}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "Prior ANE multi-IO evaluation failed: mock ANE kernel error");

  // Worker timeout latches timeout error; late worker finishes safely via shared_ptr
  auto st_to = std::make_shared<MultiIOState>();
  st_to->input_shapes = {{{{1, 2}}}};
  st_to->input_bytes = {{4}};
  MultiIOHarness h_to{{st_to}};
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool release_worker = false;
  std::thread to_t;
  expect_throw<std::runtime_error>(
      [&] {{
        (void)h_to.evaluate_with_worker(
            {{mi_ok}},
            [&](std::shared_ptr<MultiIOState>, std::vector<std::vector<uint8_t>> &, bool &ok, std::string &e) {{
              std::unique_lock<std::mutex> lk(gate_mu);
              gate_cv.wait(lk, [&] {{ return release_worker; }});
              ok = false;
              e = "late error must not overwrite timeout latch";
            }},
            &to_t);
      }},
      "ANE multi-IO evaluation timed out.");
  {{
    std::lock_guard<std::mutex> lk(gate_mu);
    release_worker = true;
  }}
  gate_cv.notify_one();
  to_t.join();
  assert(h_to.has_error());
  expect_throw<std::runtime_error>(
      [&] {{ (void)h_to.evaluate_with_worker({{mi_ok}}, [](auto, auto &, bool &ok, auto &) {{ ok = true; }}); }},
      "Prior ANE multi-IO evaluation failed: ANE multi-IO evaluation timed out");

  std::cout << "PASS ane_hybrid_cpp_behavior\\n";
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "ane_hybrid_cpu_test.cpp"
        bin_path = Path(td) / "ane_hybrid_cpu_test"
        src_path.write_text(driver_cpp, encoding="utf-8")
        build = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
                str(src_path),
                "-o",
                str(bin_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert build.returncode == 0, f"C++ compile failed:\n{build.stderr}"
        run = subprocess.run(
            [str(bin_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert run.returncode == 0, f"C++ test failed:\n{run.stderr}\n{run.stdout}"
        assert "PASS ane_hybrid_cpp_behavior" in run.stdout
