# SPDX-License-Identifier: MIT
"""Pillar NP-1 pure-Python stdlib verification suite (Linux proof-fleet & --noconftest safe).

ZERO mlx, ZERO numpy, ZERO compiled .so extensions, ZERO macOS-only imports, ZERO skips.
All macOS / native .so / numpy / CLPC / IOReport / mlx tests live in `tests/test_np1_native_mac_cpu.py`.
"""

from __future__ import annotations

import gc
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omlx.patches.deepseek_v41 import metal41_engine as m41_mod

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"


def test_np1_static_mlx4603_and_host_hygiene() -> None:
    # 1. Zero `bfloat +=` across NP-1 modified Metal shaders (strip comments first; mlx#4603)
    for rel in (
        "shaders/p1_barriers_common.metal",
        "shaders/p2_decode_attn_bk64.metal",
    ):
        txt = (NATIVE_ROOT / rel).read_text(encoding="utf-8")
        txt_nc = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        txt_nc = re.sub(r"//[^\n]*", "", txt_nc)
        assert re.search(r"\bbfloat\b[^\n;]*\+\=", txt_nc) is None, f"mlx#4603 bfloat += hit in {rel}"

    # 2. loading.py early-return gc.freeze() + m41_engine = None init + metal41_engine.py hygiene
    loading_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "loading.py").read_text(encoding="utf-8")
    early_ret_idx = loading_src.index("return model, processor")
    assert "_gc.freeze()" in loading_src[:early_ret_idx], "loading.py early return missing gc.freeze()"
    assert "m41_engine = None" in loading_src, "loading.py must initialize m41_engine = None before conditional"

    eng_src = (REPO_ROOT / "omlx" / "patches" / "deepseek_v41" / "metal41_engine.py").read_text(encoding="utf-8")
    assert "self.dispatcher = self._ext.StepDispatcher" not in eng_src
    assert "_gc.unfreeze()" in eng_src
    assert "fuse_dspark_append_context" in eng_src
    assert "treespark_verify_batch_fp32_logits" in eng_src

    # 3. Verify all 6 forward_mu bindings in v41_metal41_ext.mm release GIL safely
    ext_src = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    for name in ("allocate_slot", "free_slot", "reset_slot", "get_slot_pos", "set_slot_pos", "read_scratch_bytes"):
        idx = ext_src.index(f'"{name}"')
        window = ext_src[idx : idx + 600]
        assert "nb::gil_scoped_release" in window, f"missing gil_scoped_release on {name}"
    rb_idx = ext_src.index('"read_scratch_bytes"')
    rb_win = ext_src[rb_idx : rb_idx + 700]
    assert rb_win.index("nb::gil_scoped_release") < rb_win.index("return nb::bytes(")
    assert "{" in rb_win[rb_win.index(")") : rb_win.index("nb::gil_scoped_release")]

    # 4. Verify producer cross-CB barrier includes BOTH MTLStageDispatch | MTLStageBlit
    exec_src = (NATIVE_ROOT / "runtime" / "v41_integrated_model_exec.mm").read_text(encoding="utf-8")
    impl_src = (NATIVE_ROOT / "runtime" / "v41_integrated_forward_impl.h").read_text(encoding="utf-8")
    assert "MTLStageDispatch | MTLStageBlit" in impl_src
    assert "beforeQueueStages:kAllComputeAndBlit" in impl_src
    assert "MTL4VisibilityOptionDevice" in impl_src
    assert "emit_cross_cb_producer_barrier" in exec_src
    assert "drain_gpu_freed_pages_ring_slot" in exec_src
    assert "dspark_prev_draft_lse_slot" in exec_src
    assert "dspark_prev_draft_base_slot" in exec_src
    assert "CbCleanupGuard" in exec_src
    assert "ro.slot_pos_after[b]" in exec_src

    # 5. Verify ioreport_telemetry.mm uses std::ostringstream & zero banned metrics
    io_src = (NATIVE_ROOT / "runtime" / "ioreport_telemetry.mm").read_text(encoding="utf-8")
    assert "std::ostringstream" in io_src
    assert "com.apple.driver.AppleT6050dCLPC" in io_src
    assert "Device Utilization" not in io_src
    assert "PSTR" not in io_src and "PDTR" not in io_src


def test_np1_o3b_spec_host_header_declarations() -> None:
    spec_hdr = (NATIVE_ROOT / "spec" / "o3b_spec_host.h").read_text(encoding="utf-8")
    assert "treespark_verify_batch_logits_fp32" in spec_hdr
    assert "worker_loop" in spec_hdr
    dspark_h = (NATIVE_ROOT / "dspark" / "dspark_q4_dispatch.h").read_text(encoding="utf-8")
    assert "uint64_t& out_signal_val" in dspark_h
    ext_mm = (NATIVE_ROOT / "runtime" / "v41_metal41_ext.mm").read_text(encoding="utf-8")
    sub_idx = ext_mm.index('"submit_speculative_2deep_serial"')
    sub_win = ext_mm[sub_idx : sub_idx + 6500]
    assert "supplied_target_logits_obj" in sub_win
    assert '"supplied_target_logits"_a' in sub_win


def test_np1_gc_unfreeze_and_close_error_propagation_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_stub_engine(frozen: bool) -> Any:
        eng: Any = object.__new__(m41_mod.DeepSeekV41Metal41Engine)
        eng._closed = False
        eng._state_lock = threading.RLock()
        eng._handles_lock = threading.RLock()
        eng._capture_meta_by_id = {}
        eng._export_snapshot_cache = {}
        eng._slot_exported_meta = {}
        eng._slot_generations = {}
        eng._owned_handles = []
        eng._phase2_executor = SimpleNamespace(shutdown=lambda **_kw: None)
        eng._integrated = SimpleNamespace(close=lambda: None)
        eng.runtime = SimpleNamespace(close=lambda: None)
        eng._gc_frozen_by_loader = frozen
        return eng

    orig_threshold = gc.get_threshold()
    real_set_threshold = gc.set_threshold
    try:
        # Capture exact interpreter semantics for gc.set_threshold(700, 10, 10):
        # Python 3.14.0-3.14.4 incremental GC returns (700, 10, 0); 3.12/3.13/3.14.5+ return (700, 10, 10).
        real_set_threshold(700, 10, 10)
        expected_restored = gc.get_threshold()
        assert expected_restored[:2] == (700, 10)
        assert expected_restored[2] in (0, 10)

        # 1. close() restores GC state when _gc_frozen_by_loader=True
        eng = _make_stub_engine(frozen=True)
        gc.collect()
        gc.freeze()
        real_set_threshold(50000, 20, 20)
        assert gc.get_threshold() != expected_restored
        recorded_calls: list[tuple[int, ...]] = []

        def _spy_set_threshold(*args: int) -> None:
            recorded_calls.append(args)
            real_set_threshold(*args)

        with monkeypatch.context() as mp:
            mp.setattr(gc, "set_threshold", _spy_set_threshold)
            eng.close()
        assert eng._gc_frozen_by_loader is False
        assert recorded_calls == [(700, 10, 10)]
        assert gc.get_threshold() == expected_restored

        # 2. close() propagates exception from gc.set_threshold without swallowing (DEV-18)
        eng_err = _make_stub_engine(frozen=True)

        def _boom_thresh(*_a: object) -> None:
            raise RuntimeError("boom_gc_threshold")

        with monkeypatch.context() as mp:
            mp.setattr(gc, "set_threshold", _boom_thresh)
            with pytest.raises(RuntimeError, match="boom_gc_threshold"):
                eng_err.close()

        # 2b. Earlier runtime.close() failure stays primary when gc.set_threshold also raises
        eng_both = _make_stub_engine(frozen=True)

        def _boom_runtime() -> None:
            raise RuntimeError("boom_runtime_close")

        eng_both.runtime = SimpleNamespace(close=_boom_runtime)
        with monkeypatch.context() as mp:
            mp.setattr(gc, "set_threshold", _boom_thresh)
            with pytest.raises(RuntimeError, match="boom_runtime_close"):
                eng_both.close()

        # 3. close() with _gc_frozen_by_loader=False skips gc.unfreeze path cleanly
        eng_noop = _make_stub_engine(frozen=False)
        eng_noop.close()
        assert eng_noop._closed is True
    finally:
        if hasattr(gc, "unfreeze"):
            gc.unfreeze()
        real_set_threshold(*orig_threshold)


def _stub_module(
    monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any
) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _make_fake_numpy() -> types.ModuleType:
    class _FakeArray:
        def __init__(self, data: Any, dtype: Any = None) -> None:
            self._data = data
            self.dtype = dtype
            if isinstance(data, list) and data and isinstance(data[0], list):
                self.shape: tuple[int, ...] = (len(data), len(data[0]))
                self.ndim = 2
                self.size = len(data) * len(data[0])
            elif isinstance(data, list):
                self.shape = (len(data),)
                self.ndim = 1
                self.size = len(data)
            elif isinstance(data, _FakeArray):
                self.shape = data.shape
                self.ndim = data.ndim
                self.size = data.size
                self._data = data._data
            else:
                self.shape = (0,)
                self.ndim = 1
                self.size = 0

        def __getitem__(self, idx: Any) -> _FakeArray:
            if idx == (None, slice(None)) and self.ndim == 1:
                return _FakeArray([list(self._data)], dtype=self.dtype)
            return self

        def reshape(self, *_dims: int) -> _FakeArray:
            if self.ndim == 2:
                flat = [x for row in self._data for x in row]
                return _FakeArray(flat, dtype=self.dtype)
            return _FakeArray(list(self._data), dtype=self.dtype)

        def tolist(self) -> Any:
            return self._data

    class _FakeRng:
        def uniform(self, low: float, high: float, size: int) -> _FakeArray:
            step = (high - low) / float(size + 1)
            return _FakeArray([low + step * float(i + 1) for i in range(size)], dtype="float64")

    fake_random = SimpleNamespace(default_rng=lambda: _FakeRng())
    mod = types.ModuleType("numpy")
    mod.__dict__.update(
        {
            "float32": "float32",
            "int32": "int32",
            "uint8": "uint8",
            "uint16": "uint16",
            "asarray": lambda x, dtype=None: _FakeArray(x, dtype=dtype),
            "ascontiguousarray": lambda x, dtype=None: _FakeArray(x, dtype=dtype),
            "empty": lambda shape, dtype=None: _FakeArray([], dtype=dtype),
            "zeros": lambda shape, dtype=None: _FakeArray(
                [[0.0] * shape[1] for _ in range(shape[0])]
                if len(shape) == 2
                else [0.0] * shape[0],
                dtype=dtype,
            ),
            "random": fake_random,
        }
    )
    return mod


def test_np1_engine_init_gc_flag_and_treespark_stochastic_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeRuntime:
        def __init__(self, _archive_str: str) -> None:
            self._ready = True

        def is_ready(self) -> bool:
            return self._ready

        def init_error(self) -> str:
            return ""

        def compile_metal_file(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def create_pipeline(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {"ok": True}

        def has_loaded_archive(self) -> bool:
            return True

        def close(self) -> None:
            return None

    fake_ext = _stub_module(
        monkeypatch,
        "_fake_v41_metal41_ext",
        Metal41Runtime=_FakeRuntime,
        default_device_name=lambda: "Apple M5 Ultra",
    )
    monkeypatch.setattr(m41_mod, "load_v41_metal41_extension", lambda build_dir=None: fake_ext)

    init_eng = m41_mod.DeepSeekV41Metal41Engine(
        archive_dir=None, engram_posture="disk_stream"
    )
    assert init_eng._gc_frozen_by_loader is False
    init_eng.close()

    fake_np = _make_fake_numpy()
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    captured_calls: list[dict[str, Any]] = []

    class _FakeSpecExt:
        def treespark_verify_batch_fp32_logits(self, **kw: Any) -> list[Any]:
            captured_calls.append(dict(kw))
            return [
                SimpleNamespace(accepted_nodes=[0, 1], bonus_token=11),
                SimpleNamespace(accepted_nodes=[0], bonus_token=22),
            ][: len(kw["tree_token_ids"])]

    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.spec_scheduler",
        load_o3b_spec_host=lambda: _FakeSpecExt(),
    )

    eng: Any = object.__new__(m41_mod.DeepSeekV41Metal41Engine)
    eng.get_slot_pos = lambda _s: 0
    logits_f32 = fake_np.zeros((2, 16), dtype="float32")
    verify_payload: dict[str, Any] = {
        "output_array": logits_f32,
        "output_is_bf16": False,
        "argmax_tokens": [7, 9],
    }
    eng.step_verify_tree_batch = lambda **_kw: verify_payload
    eng.commit_verify_accepted = lambda *_a, **_kw: {"ok": True}
    eng._integrated = SimpleNamespace(commit_verify_accepted=lambda *_a, **_kw: {"ok": True})
    eng.dspark_has_native_mtp = lambda: False

    # 1. Missing FP32 logits (bf16 flag) fails closed with RuntimeError
    verify_payload["output_is_bf16"] = True
    with pytest.raises(RuntimeError, match="requires float32 logits"):
        eng.step_treespark_verify_and_commit(
            slot_ids=[0],
            tree_token_ids=[[1, 7]],
            tree_parents=[[-1, 0]],
            temperature=0.8,
            draft_ids=[[[7], []]],
            draft_probs=[[[1.0], []]],
            update_dspark_ring=False,
        )
    verify_payload["output_is_bf16"] = False
    verify_payload["output_array"] = None
    with pytest.raises(RuntimeError, match="requires float32 logits"):
        eng.step_treespark_verify_and_commit(
            slot_ids=[0],
            tree_token_ids=[[1, 7]],
            tree_parents=[[-1, 0]],
            temperature=0.8,
            draft_ids=[[[7], []]],
            draft_probs=[[[1.0], []]],
            update_dspark_ring=False,
        )
    verify_payload["output_array"] = logits_f32

    # 2. Missing explicit draft_ids / draft_probs fails closed with ValueError
    with pytest.raises(ValueError, match="explicit draft_ids and draft_probs"):
        eng.step_treespark_verify_and_commit(
            slot_ids=[0],
            tree_token_ids=[[1, 7]],
            tree_parents=[[-1, 0]],
            temperature=0.8,
        )

    # 3. Default optional arguments path (None exact_flags, dense_fallback_P, is_spine_first, is_graft_det, u_draws)
    res_default = eng.step_treespark_verify_and_commit(
        slot_ids=[0],
        tree_token_ids=[[1, 7]],
        tree_parents=[[-1, 0]],
        temperature=0.8,
        draft_ids=[[[7], []]],
        draft_probs=[[[1.0], []]],
        update_dspark_ring=False,
    )
    assert res_default["accepted_counts"] == [2]
    assert res_default["accepted_nodes"] == [[0, 1]]
    assert res_default["emitted_tokens"] == [[7, 11]]
    call_def = captured_calls[-1]
    assert call_def["sparse_top_s"] == 16
    assert call_def["exact_flags"] == [[1, 1]]
    assert call_def["dense_fallback_P"] == [{}]
    assert call_def["is_spine_first"] == [[1, 1]]
    assert call_def["is_graft_det"] == [[0, 0]]
    assert len(call_def["u_draws"][0]) == 4

    # 4. Explicit optional arguments path (including B=2 and mixed dense_fallback_P)
    res_explicit = eng.step_treespark_verify_and_commit(
        slot_ids=[0, 1],
        tree_token_ids=[[1, 7], [2, 9]],
        tree_parents=[[-1, 0], [-1, 0]],
        temperature=0.6,
        sparse_top_s=8,
        is_spine_first=[[1, 1], [1, 0]],
        is_graft_det=[[0, 1], [1, 0]],
        draft_ids=[[[7], []], [[9], []]],
        draft_probs=[[[0.8], []], [[0.9], []]],
        exact_flags=[[0, 1], [1, 0]],
        dense_fallback_P=[{0: [0.25, 0.75]}, {}],
        u_draws=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        update_dspark_ring=False,
    )
    assert res_explicit["accepted_counts"] == [2, 1]
    assert res_explicit["emitted_tokens"] == [[7, 11], [22]]
    call_exp = captured_calls[-1]
    assert call_exp["sparse_top_s"] == 8
    assert call_exp["exact_flags"] == [[0, 1], [1, 0]]
    assert call_exp["dense_fallback_P"] == [{0: [0.25, 0.75]}, {}]
    assert call_exp["is_spine_first"] == [[1, 1], [1, 0]]
    assert call_exp["is_graft_det"] == [[0, 1], [1, 0]]
    assert call_exp["u_draws"] == [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]


def test_np1_forward_fused_k0_append_context_stdlib(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_np = _make_fake_numpy()
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    fake_mx = _stub_module(monkeypatch, "mlx.core", cpu="cpu")
    _stub_module(monkeypatch, "mlx", core=fake_mx)

    seen_fwd: list[dict[str, Any]] = []
    append_calls: list[int] = []
    fused_flag = {"val": True}
    eng: Any = object.__new__(m41_mod.DeepSeekV41Metal41Engine)
    eng._image_token_id = 129264
    eng.dspark_has_native_mtp = lambda: True
    eng._resolve_cache_slots = lambda _cache, b: (list(range(b)), [])
    eng.get_slot_pos = lambda _s: 0
    eng._decode_step_output = lambda _res, shape: fake_np.zeros(shape, dtype="float32")
    eng.dspark_append_context = lambda *_a, **kw: append_calls.append(len(kw.get("row_lens", [])))

    def _fake_forward_step(**kw: Any) -> dict[str, Any]:
        seen_fwd.append(dict(kw))
        return {
            "ok": True,
            "output_cols": 8,
            "dspark_ring_fused_in_cb": fused_flag["val"],
            "dspark_hidden_u16": fake_np.zeros((1, 16), dtype="uint16"),
        }

    eng._integrated = SimpleNamespace(
        forward_step=_fake_forward_step,
        has_loaded_weights=lambda: True,
        is_ready=lambda: False,
    )
    eng.free_slot = lambda _s: True

    eng.forward([[42]], cache=None, update_dspark_ring=True)
    assert seen_fwd[-1].get("fuse_dspark_append_context") is True
    assert append_calls == []

    fused_flag["val"] = False
    eng.forward([[42]], cache=None, update_dspark_ring=True)
    assert seen_fwd[-1].get("fuse_dspark_append_context") is True
    assert append_calls == [1]

    eng.forward([[42]], cache=None, update_dspark_ring=False)
    assert "fuse_dspark_append_context" not in seen_fwd[-1]
    assert append_calls == [1]

    eng.forward([[42]] * 33, cache=None, update_dspark_ring=True)
    assert "fuse_dspark_append_context" not in seen_fwd[-1]
    assert append_calls == [1, 33]


def test_np1_loading_gc_freeze_all_paths_stdlib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = {
        "model_type": "deepseek_v41",
        "vocab_size": 128,
        "dim": 5120,
        "n_layers": 1,
        "n_heads": 64,
        "head_dim": 512,
        "vision_n_layers": 0,
        "engram_layer_ids": [],
        "omlx_deepseek_v41": {"version": 1, "engram_tables": {}},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )

    class _DummyModule:
        pass

    class _DummyModel:
        def __init__(self, config: Any) -> None:
            self.config = config
            self.language_model = SimpleNamespace(
                layers=[], norm=None, head=None, pipeline_layers=[], _config=config
            )

        def parameters(self) -> dict[str, Any]:
            return {}

        def eval(self) -> _DummyModel:
            return self

        def close(self) -> None:
            return None

    class _DummyConfig:
        def __init__(self) -> None:
            self.dim = 5120
            self.n_layers = 1
            self.n_heads = 64
            self.head_dim = 512
            self.vision_n_layers = 0
            self.vision_enabled = False
            self.engram_layer_ids: list[int] = []
            self.preserve_mtp = False
            self.n_mtp_layers = 0
            self.lossless_ced_prefill = False
            self.ced_tail_mode = "window"
            self.ced_prefill = False
            self.a8_prefill = False
            self.a8_prefill_min_tokens = 128

        @classmethod
        def from_dict(cls, _raw: dict[str, Any]) -> _DummyConfig:
            return cls()

    class _DummyTok:
        @classmethod
        def from_pretrained(cls, _path: Path) -> SimpleNamespace:
            return SimpleNamespace()

    created_engines: list[_DummyEngine] = []

    class _DummyEngine:
        def __init__(self, engram_posture: str = "disk_stream") -> None:
            self.engram_posture = engram_posture
            self._gc_frozen_by_loader = False
            created_engines.append(self)

        def load_checkpoint_option_a(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "layers_loaded": 1,
                "c4_layers": 0,
                "b2_layers": 0,
                "mtp_tensors_skipped": 0,
                "arena_active_sets": 0,
                "total_resident_bytes": 0,
                "elapsed_ms": 0.0,
            }

        def attach_to_model(self, _model: Any) -> None:
            return None

        def close(self) -> None:
            return None

    fake_mx = _stub_module(
        monkeypatch,
        "mlx.core",
        cpu="cpu",
        default_device=lambda: "mock_non_cpu_device",
        eval=lambda *_a, **_kw: None,
    )
    fake_nn = _stub_module(monkeypatch, "mlx.nn", Module=_DummyModule)
    fake_utils = _stub_module(monkeypatch, "mlx.utils", tree_flatten=lambda _p: [])
    _stub_module(monkeypatch, "mlx", core=fake_mx, nn=fake_nn, utils=fake_utils)
    fake_gen = _stub_module(monkeypatch, "mlx_lm.generate", wired_limit=lambda _m: None)
    _stub_module(monkeypatch, "mlx_lm", generate=fake_gen)
    _stub_module(monkeypatch, "transformers", PreTrainedTokenizerFast=_DummyTok)
    fake_fast = SimpleNamespace(oq_a8_available=lambda: False)
    _stub_module(monkeypatch, "omlx.custom_kernels.quant_matmul", fast=fake_fast)
    _stub_module(monkeypatch, "omlx.oqh.format", oqh_paths=lambda _raw: ())
    _stub_module(monkeypatch, "omlx.oqh.modules", from_tensors=lambda *_a, **_kw: None)
    _stub_module(
        monkeypatch,
        "omlx.patches.mlx_lm_mtp",
        get_mtp_depth=lambda: 0,
        is_mtp_active=lambda: False,
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.a8",
        MIN_TOKENS_FLOOR=128,
        tag_dense_a8=lambda *_a, **_kw: 0,
    )
    _stub_module(monkeypatch, "omlx.patches.deepseek_v41.config", ModelConfig=_DummyConfig)
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.convert",
        iter_source_weights=lambda *_a, **_kw: iter(()),
        mxfp8_2d_scale_shape=lambda r, c: (r, c),
        source_engram_tables=lambda *_a, **_kw: {},
    )
    _stub_module(monkeypatch, "omlx.patches.deepseek_v41.dspark", make_stages=lambda _c: None)
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.engram",
        engram_ram_promote_enabled=lambda: False,
    )
    _stub_module(monkeypatch, "omlx.patches.deepseek_v41.model", Model=_DummyModel)
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.processing",
        Processor=lambda tok, cfg: SimpleNamespace(tok=tok, cfg=cfg),
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.quantization",
        QuantizedProjection=object,
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.storage",
        DiskEngramEmbedding=object,
        EngramPrefetch=object,
        TensorFile=object,
        decode_array=lambda *_a, **_kw: None,
        load_safetensors_nocache=lambda *_a, **_kw: {},
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.tool_parser",
        parse_tool_call=lambda *_a, **_kw: None,
        tool_call_end="",
        tool_call_start="",
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.dfly2",
        DFly2Model=object,
        dfly2_model_path=lambda: None,
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.decode_fused",
        prewarm_m5_ultra_kernels=lambda _cfg: None,
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.indexer_bridge",
        install_w0p1v2_indexer_bridge=lambda: None,
    )
    _stub_module(
        monkeypatch,
        "omlx.patches.deepseek_v41.moe_expert_tiled",
        repack_v41_weights_tiled=lambda _lm: None,
    )
    monkeypatch.setattr(m41_mod, "DeepSeekV41Metal41Engine", _DummyEngine)
    monkeypatch.setattr(m41_mod, "find_extension_binary", lambda: tmp_path / "dummy.so")

    orig_loading = sys.modules.pop("omlx.patches.deepseek_v41.loading", None)
    prev_thresh = gc.get_threshold()
    real_set_threshold = gc.set_threshold
    recorded_thresh_calls: list[tuple[int, ...]] = []

    def _spy_set_threshold(*args: int) -> None:
        recorded_thresh_calls.append(args)
        real_set_threshold(*args)

    try:
        v41_loading: Any = importlib.import_module("omlx.patches.deepseek_v41.loading")

        # 1. Early-return native_metal41_only=True path
        with monkeypatch.context() as mp:
            mp.setattr(gc, "set_threshold", _spy_set_threshold)
            model1, _proc1 = v41_loading.load(
                tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=True
            )
        assert model1._v41_gc_frozen_by_loader is True
        assert created_engines[-1]._gc_frozen_by_loader is True
        assert recorded_thresh_calls == [(50000, 20, 20)]
        # Python 3.13/3.14 incremental GC clamps the 3rd arg to 0; 3.12 keeps 20.
        got_thresh = gc.get_threshold()
        assert got_thresh[:2] == (50000, 20)
        assert got_thresh[2] in (0, 20)

        # 2. Non-early-return path with .so present (m41_engine is not None branch)
        model2, _proc2 = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=False
        )
        assert model2._v41_gc_frozen_by_loader is True
        assert created_engines[-1]._gc_frozen_by_loader is True

        # 3. Non-early-return path with NO .so present (m41_engine is None branch)
        monkeypatch.setattr(m41_mod, "find_extension_binary", lambda: None)
        count_before = len(created_engines)
        model3, _proc3 = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=False
        )
        assert model3._v41_gc_frozen_by_loader is True
        assert len(created_engines) == count_before

        # 4. Non-early-return CPU device path (m41_engine stays None)
        fake_mx.__dict__["default_device"] = lambda: fake_mx.__dict__["cpu"]
        model4, _proc4 = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=False
        )
        assert model4._v41_gc_frozen_by_loader is True
        assert len(created_engines) == count_before
    finally:
        if orig_loading is None:
            sys.modules.pop("omlx.patches.deepseek_v41.loading", None)
        else:
            sys.modules["omlx.patches.deepseek_v41.loading"] = orig_loading
        if hasattr(gc, "unfreeze"):
            gc.unfreeze()
        real_set_threshold(*prev_thresh)


def _extract_summarize_gpuph_residency(src: str) -> str:
    anchor = "void summarize_gpuph_residency("
    start = src.index(anchor)
    open_brace = src.index("{", start)
    depth = 0
    for idx in range(open_brace, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError("unterminated summarize_gpuph_residency body")


def test_np1_summarize_gpuph_residency_contract() -> None:
    io_path = NATIVE_ROOT / "runtime" / "ioreport_telemetry.mm"
    io_src = io_path.read_text(encoding="utf-8")
    assert "summarize_gpuph_residency(gpuph_raw, snap)" in io_src
    fn_src = _extract_summarize_gpuph_residency(io_src)

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required to verify summarize_gpuph_residency"

    harness = (
        '#include "ioreport_telemetry.h"\n'
        "#include <cassert>\n"
        "#include <cmath>\n"
        "#include <iostream>\n"
        "namespace v41 {\n"
        + fn_src
        + "\n} // namespace v41\n"
        "static bool approx(double a, double b) { return std::fabs(a - b) < 1e-12; }\n"
        "int main() {\n"
        "    v41::IoReportResidencySnapshot s;\n"
        '    s.gpuph_states["STALE"] = 99.0;\n'
        '    std::map<std::string, int64_t> mixed = {\n'
        '        {"OFF", 100}, {"DOWN", 100},\n'
        '        {"P13", 100}, {"P13a", 50}, {"P13b", 50}, {"P13turbo", 100},\n'
        '        {"P9", 25}, {"P10", 25}, {"P11", 25}, {"P12", 25},\n'
        '        {"P3", 100}, {"P4", 100},\n'
        '        {"P7", 200}, {"BAD", -50},\n'
        "    };\n"
        "    v41::summarize_gpuph_residency(mixed, s);\n"
        '    assert(s.gpuph_states.count("STALE") == 0u);\n'
        '    assert(s.gpuph_states.count("BAD") == 0u);\n'
        "    assert(approx(s.off_pct, 20.0));\n"
        "    assert(approx(s.p13_incl_off_pct, 30.0));\n"
        "    assert(approx(s.p13_active_pct, 37.5));\n"
        "    assert(approx(s.p9_12_incl_off_pct, 10.0));\n"
        "    assert(approx(s.p3_4_incl_off_pct, 20.0));\n"
        '    assert(approx(s.gpuph_states.at("P7"), 20.0));\n'
        "    v41::summarize_gpuph_residency({}, s);\n"
        "    assert(s.gpuph_states.empty());\n"
        "    assert(approx(s.off_pct, 0.0));\n"
        "    assert(approx(s.p13_incl_off_pct, 0.0));\n"
        "    assert(approx(s.p13_active_pct, 0.0));\n"
        "    assert(approx(s.p9_12_incl_off_pct, 0.0));\n"
        "    assert(approx(s.p3_4_incl_off_pct, 0.0));\n"
        '    v41::summarize_gpuph_residency({{"OFF", 40}, {"DOWN", 60}}, s);\n'
        "    assert(approx(s.off_pct, 100.0));\n"
        "    assert(approx(s.p13_active_pct, 0.0));\n"
        '    v41::summarize_gpuph_residency({{"NEG", -7}}, s);\n'
        "    assert(s.gpuph_states.empty() && approx(s.off_pct, 0.0));\n"
        '    std::cout << "GPUPH_SUMMARY_OK\\n";\n'
        "    return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        src_cpp = Path(td) / "gpuph_test.cpp"
        bin_name = "gpuph_test.exe" if os.name == "nt" else "gpuph_test"
        out_bin = Path(td) / bin_name
        src_cpp.write_text(harness, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{NATIVE_ROOT / 'runtime'}",
                str(src_cpp),
                "-o",
                str(out_bin),
            ],
            check=True,
        )
        res = subprocess.run([str(out_bin)], capture_output=True, text=True, check=True)
        assert res.stdout.strip() == "GPUPH_SUMMARY_OK"


def _extract_np1_align_up_128(src: str) -> str:
    anchor = "inline constexpr uint64_t np1_align_up_128("
    start = src.index(anchor)
    open_brace = src.index("{", start)
    depth = 0
    for idx in range(open_brace, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError("unterminated np1_align_up_128 body")


def test_np1_align_up_128_contract() -> None:
    hdr_path = NATIVE_ROOT / "runtime" / "v41_integrated_forward.h"
    hdr_src = hdr_path.read_text(encoding="utf-8")
    assert "np1_align_up_128(" in hdr_src
    fn_src = _extract_np1_align_up_128(hdr_src)

    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx is not None, "C++20 compiler required to verify np1_align_up_128"

    harness = (
        "#include <cassert>\n"
        "#include <cstdint>\n"
        "#include <iostream>\n"
        "#include <limits>\n"
        "namespace v41 {\n"
        + fn_src
        + "\n} // namespace v41\n"
        "static_assert(v41::np1_align_up_128(0ULL) == 0ULL);\n"
        "static_assert(v41::np1_align_up_128(1ULL) == 128ULL);\n"
        "static_assert(v41::np1_align_up_128(127ULL) == 128ULL);\n"
        "static_assert(v41::np1_align_up_128(128ULL) == 128ULL);\n"
        "static_assert(v41::np1_align_up_128(129ULL) == 256ULL);\n"
        "static_assert(v41::np1_align_up_128(255ULL) == 256ULL);\n"
        "static_assert(v41::np1_align_up_128(256ULL) == 256ULL);\n"
        "static_assert(v41::np1_align_up_128(std::numeric_limits<uint64_t>::max() - 127ULL) == std::numeric_limits<uint64_t>::max() - 127ULL);\n"
        "int main() {\n"
        "    struct Case { uint64_t in; uint64_t expected; };\n"
        "    const Case cases[] = {\n"
        "        {0ULL, 0ULL},\n"
        "        {1ULL, 128ULL},\n"
        "        {127ULL, 128ULL},\n"
        "        {128ULL, 128ULL},\n"
        "        {129ULL, 256ULL},\n"
        "        {255ULL, 256ULL},\n"
        "        {256ULL, 256ULL},\n"
        "        {4260ULL, 4352ULL},\n"
        "        {(1ULL << 40), (1ULL << 40)},\n"
        "        {(1ULL << 40) + 1ULL, (1ULL << 40) + 128ULL},\n"
        "        {(1ULL << 62) + 127ULL, (1ULL << 62) + 128ULL},\n"
        "        {std::numeric_limits<uint64_t>::max() - 127ULL, std::numeric_limits<uint64_t>::max() - 127ULL},\n"
        "    };\n"
        "    for (const auto& c : cases) {\n"
        "        const uint64_t got = v41::np1_align_up_128(c.in);\n"
        "        assert(got == c.expected);\n"
        "        assert((got & 127ULL) == 0ULL);\n"
        "        assert(got >= c.in && got - c.in < 128ULL);\n"
        "    }\n"
        '    std::cout << "ALIGN128_OK\\n";\n'
        "    return 0;\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory() as td:
        src_cpp = Path(td) / "align128_test.cpp"
        bin_name = "align128_test.exe" if os.name == "nt" else "align128_test"
        out_bin = Path(td) / bin_name
        src_cpp.write_text(harness, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(src_cpp),
                "-o",
                str(out_bin),
            ],
            check=True,
        )
        res = subprocess.run([str(out_bin)], capture_output=True, text=True, check=True)
        assert res.stdout.strip() == "ALIGN128_OK"
