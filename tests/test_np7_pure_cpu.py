# SPDX-License-Identifier: MIT
"""Zero-dependency pure-CPU unit tests for Pillar NP-7 (registered in ci/cpu_unit_tests.json).

Executes with `--noconftest` on zero-MLX, zero-Metal bare-metal Linux & macOS CI runners.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_direct(name: str, rel: str):
    path = REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cfg_mod():
    return _load_direct("_np7_cpu_cfg", "omlx/patches/deepseek_v41/config.py")


@pytest.fixture(scope="module")
def delta_mod():
    return _load_direct("_np7_cpu_delta", "omlx/cache/deepseek_v41_delta.py")


def _canon_cfg(cfg_mod):
    cfg = cfg_mod.ModelConfig()
    cfg.n_layers = 40
    cfg.window_size = 128
    cfg.kv_source_layers = [2, 8, 14, 20]
    cfg.index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]
    cfg.compress_ratios = [2 if i < 20 else 1 for i in range(40)]
    cfg.engram_layer_ids = [1, 14]
    cfg.lossless_ced_prefill = True
    cfg.ced_tail_mode = "exact_wedge"
    return cfg


def test_ced_t_exact_and_guards_pure_cpu(cfg_mod):
    cfg = _canon_cfg(cfg_mod)
    assert cfg.ced_exact_tail_tokens() == 2541

    assert cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=2541, skip_logits=False, last_token_only=True,
        kwargs={"ced_total_prompt_len": 2541},
    )["fallback_reason"] == "short_prompt"

    assert cfg.resolve_lossless_ced_plan(
        start=4096, chunk_len=1024, skip_logits=False, last_token_only=True,
        kwargs={"ced_total_prompt_len": 5120},
    )["fallback_reason"] == "short_suffix_lt_t_eff"

    assert cfg.resolve_lossless_ced_plan(
        start=4096, chunk_len=1024, skip_logits=True, last_token_only=True,
        skip_kv_update=True,
        kwargs={"ced_total_prompt_len": 5120},
    )["active"] is True

    assert cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=False, last_token_only=True,
        num_seqs=2, kwargs={"ced_total_prompt_len": 8192},
    )["fallback_reason"] == "multi_seq"

    assert cfg.resolve_lossless_ced_plan(
        start=0, chunk_len=4096, skip_logits=True, last_token_only=True,
        kwargs={"ced_total_prompt_len": 8192, "prefix_cache_snapshot": True},
    )["fallback_reason"] == "prefix_cache_snapshot"


def test_ced_partial_replay_and_replay_width_zero(cfg_mod):
    # replay_width == 0 handled explicitly (Audit #10)
    r0 = cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=2048, s0=2048, total_prompt_len=4096,
    )
    assert r0["route"] == "none"
    assert r0["chunk_width"] == 0
    assert r0["skip_kv_update"] is False
    assert r0["needs_replay"] is False
    assert r0["stop_after_layer"] == 39

    # Way 1A <= 4096
    r1 = cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=4096, s0=0, total_prompt_len=4500,
    )
    assert r1["route"] == "way_1a"
    assert r1["skip_kv_update"] is True
    assert r1["stop_after_layer"] == 19
    assert r1["skip_engram_hist_commit_gpu"] is True
    assert r1["skip_engram_hist_commit_host"] is True
    assert r1["zero_engram_short_conv"] is True

    # C1 > 4096
    r2 = cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=6144, s0=0, total_prompt_len=6500,
    )
    assert r2["route"] == "way_1b_or_chunked"
    assert r2["chunk_width"] == 4096
    assert r2["skip_kv_update"] is False

    # C2 image_mask digest
    with pytest.raises(ValueError, match="NP-7 C2"):
        cfg_mod.resolve_ced_partial_replay_plan(
            prefix_len=1024, s0=0, total_prompt_len=1200,
            has_image_mask=True, image_mask_digest="",
        )
    mask = [0] * 1020 + [1, 1, 1, 1]
    dig = cfg_mod.compute_image_mask_digest(mask)
    assert dig == hashlib.sha256(bytes(mask)).hexdigest()
    assert cfg_mod.resolve_ced_partial_replay_plan(
        prefix_len=1024, s0=0, total_prompt_len=1200,
        has_image_mask=True, image_mask_digest=dig,
    )["image_mask_all_40l"] is True


def test_ced_partial_snapshot_savings_and_delta_keys(cfg_mod, delta_mod):
    assert cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=256)["delta_pct"] == pytest.approx(-45.73, abs=0.02)
    assert cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=256, partial_gate_bytes=0)["delta_pct"] == pytest.approx(-45.92, abs=0.02)
    assert cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=2048, partial_gate_bytes=0)["delta_pct"] == pytest.approx(-29.78, abs=0.02)
    assert cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=4096, partial_gate_bytes=0)["delta_pct"] == pytest.approx(-21.25, abs=0.02)

    assert delta_mod._ratio(("deepseek_v41", "2")) is None
    assert delta_mod._ratio(("deepseek_v41", "3", "2")) == 2
    assert delta_mod._meta_tag(("deepseek_v41", "3", "2")) == ("CED_FULL", "")
    dig = "cd" * 32
    m5 = ("deepseek_v41", "3", "2", "CED_PARTIAL", dig)
    assert delta_mod._meta_tag(m5) == ("CED_PARTIAL", dig)
    assert delta_mod.prefix_cache_block_key([1, 2, 3], m5) == ((1, 2, 3), "CED_PARTIAL", dig)
    assert delta_mod.prefix_cache_block_key([1, 2, 3], ("deepseek_v41", "3", "2")) == ((1, 2, 3), "CED_FULL", "")
    assert delta_mod.prefix_cache_block_key([1, 2, 3], ("deepseek_v41", "2")) == ((1, 2, 3), "CED_FULL", "")
    assert delta_mod.prefix_cache_block_key([1, 2, 3], ()) == ((1, 2, 3), "CED_FULL", "")
    for bad_meta in (("deepseek_v41",), ("deepseek_v41", "3", "2", "CED_FULL"), ("deepseek_v41", "3", "2", "CED_FULL", dig, "extra")):
        with pytest.raises(ValueError, match="metadata length"):
            delta_mod.prefix_cache_block_key([1, 2, 3], bad_meta)
    with pytest.raises(ValueError, match="Unknown V4.1 CED block tag"):
        delta_mod._ratio(("deepseek_v41", "3", "2", "INVALID", ""))


def test_gvr_m1_d3_p5c_and_flowprefill_contracts(cfg_mod):
    assert cfg_mod.p5_gvr_m1_bridge_eligible(batch_size=8, verify_rows=6, pooled_len=1_000_000)["eligible"] is True
    assert cfg_mod.p5_gvr_m1_bridge_eligible(batch_size=8, verify_rows=6, pooled_len=1_000_000, streaming_np2_active=True)["eligible"] is False
    assert cfg_mod.d3_p5c_f_rope_gate(0.20)["status"] == "pruned"
    assert cfg_mod.d3_p5c_f_rope_gate(0.10)["status"] == "gated_pending_signoff"
    assert cfg_mod.d3_p5c_f_rope_gate(0.10, has_fp8_kpar_ekerr_signoff=True, avail_plus_vis_ok=True)["status"] == "eligible"

    # Verify single source of truth _NP7_FWD_KWARG_KEYS & FlowPrefill empty-output guard
    eng_path = REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"
    eng_src = eng_path.read_text()
    assert eng_src.count('"layered_prefill_active"') == 1
    assert "if layered_paused or out_rows_n == 0:" in eng_src
    spec = importlib.util.spec_from_file_location("v41_metal41_engine_pure_cpu", str(eng_path))
    assert spec is not None and spec.loader is not None
    eng_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = eng_mod
    try:
        spec.loader.exec_module(eng_mod)
    finally:
        sys.modules.pop(spec.name, None)
    sel = eng_mod.DeepSeekV41Metal41Engine.select_prefill_chunk_size
    assert sel(None, 0, decode_active=True, flowprefill_enabled=True) == 4096
    assert sel(None, 0, decode_active=True, flowprefill_enabled=False) == 2048
    assert sel(None, 0, decode_active=False) == 8192

    # Verify language.py prefill_kv_only skip_kv_update + stop_after_layer guard + per-row tracking
    lang_src = (REPO_ROOT / "omlx/patches/deepseek_v41/language.py").read_text()
    ast.parse(lang_src)
    assert "if stop_after_layer < c.n_layers - 1 and not skip_kv_update:" in lang_src
    assert "any_stopped_early = True" in lang_src
    assert "if rows[i] and not skip_kv_update:" in lang_src
    assert "if not skip_kv_update:\n                cache[1] = None" in lang_src


def _make_fake_array_class():
    class _FakeArr:
        def __init__(self, data: Any, dtype: str = "float32", shape: tuple[int, ...] | None = None):
            if shape is not None:
                self.shape = tuple(shape)
                self._data = data
            elif isinstance(data, list):
                if data and isinstance(data[0], list):
                    self.shape = (len(data), len(data[0]))
                    self._data = [list(r) for r in data]
                else:
                    self.shape = (len(data),)
                    self._data = list(data)
            else:
                self.shape = (1,)
                self._data = [data]
            self.dtype = dtype
            self.ndim = len(self.shape)
            sz = 1
            for d in self.shape:
                sz *= d
            self.size = sz

        def copy(self) -> _FakeArr:
            return _FakeArr(
                [list(r) for r in self._data] if (self.ndim == 2 and isinstance(self._data, list)) else list(self._data)
                if isinstance(self._data, list)
                else self._data,
                dtype=self.dtype,
                shape=self.shape,
            )

        def astype(self, dt: str) -> _FakeArr:
            return _FakeArr(self._data, dtype=dt, shape=self.shape)

        def view(self, dt: str) -> _FakeArr:
            return _FakeArr(self._data, dtype=dt, shape=self.shape)

        def reshape(self, *dims: int) -> _FakeArr:
            if len(dims) == 1 and isinstance(dims[0], tuple):
                dims = dims[0]
            if -1 in dims:
                known = 1
                for d in dims:
                    if d != -1:
                        known *= d
                dims = tuple(self.size // max(1, known) if d == -1 else d for d in dims)
            return _FakeArr(self._data, dtype=self.dtype, shape=dims)

        def item(self) -> Any:
            return self._data[0]

        def tolist(self) -> list[Any]:
            return list(self._data)

        def __len__(self) -> int:
            return self.shape[0] if self.shape else 0

        def __getitem__(self, key: Any) -> _FakeArr:
            if isinstance(key, tuple):
                if len(key) == 2 and key[0] is None and key[1] == slice(None):
                    return _FakeArr([self._data], dtype=self.dtype, shape=(1,) + self.shape)
                return _FakeArr(self._data, dtype=self.dtype, shape=self.shape)
            if isinstance(key, slice):
                sub = self._data[key] if isinstance(self._data, list) else self._data
                return _FakeArr(sub, dtype=self.dtype, shape=(len(sub),) + self.shape[1:] if isinstance(sub, list) else self.shape)
            val = self._data[key] if isinstance(self._data, list) else self._data
            return _FakeArr(val, dtype=self.dtype, shape=(1,))

        def __setitem__(self, _key: Any, _val: Any) -> None:
            return None

        def __sub__(self, other: _FakeArr) -> _FakeArr:
            if isinstance(self._data, list) and isinstance(other._data, list):
                flat_a = self._data if self.ndim == 1 else [v for r in self._data for v in r]
                flat_b = other._data if other.ndim == 1 else [v for r in other._data for v in r]
                diffs = [float(a) - float(b) for a, b in zip(flat_a, flat_b)]
                return _FakeArr(diffs, dtype="float32", shape=(len(diffs),))
            return _FakeArr([0.0], dtype="float32", shape=(1,))

        def __eq__(self, other: Any) -> Any:
            return _FakeArr([1], dtype="bool", shape=self.shape)

        def __lshift__(self, bits: int) -> _FakeArr:
            shifted = [int(x) << bits for x in self._data] if isinstance(self._data, list) else self._data
            return _FakeArr(shifted, dtype=self.dtype, shape=self.shape)

    return _FakeArr


def _make_fake_numpy(fake_arr_cls: Any) -> Any:
    np_mod: Any = types.ModuleType("numpy")
    np_mod.uint8 = "uint8"
    np_mod.uint16 = "uint16"
    np_mod.uint32 = "uint32"
    np_mod.int32 = "int32"
    np_mod.int64 = "int64"
    np_mod.float32 = "float32"

    class _FakeRng:
        def __init__(self, _seed: int):
            self._s = _seed

        def integers(self, low: int, _high: int, size: tuple[int, ...], dtype: str = "int32") -> Any:
            n = int(size[0])
            return fake_arr_cls([low + (i % 7) for i in range(n)], dtype=dtype, shape=(n,))

        def permutation(self, n: int) -> list[int]:
            return list(range(n))

    np_mod.random = types.SimpleNamespace(default_rng=lambda seed=0: _FakeRng(int(seed)))
    np_mod.zeros = lambda shape, dtype="float32": fake_arr_cls(
        [0] * (int(shape[0]) if isinstance(shape, tuple) else int(shape)),
        dtype=dtype,
        shape=tuple(shape) if isinstance(shape, tuple) else (int(shape),),
    )
    np_mod.full = lambda shape, fill_value, dtype="int32": fake_arr_cls(
        [fill_value] * (int(shape[0]) if isinstance(shape, tuple) else int(shape)),
        dtype=dtype,
        shape=tuple(shape) if isinstance(shape, tuple) else (int(shape),),
    )
    np_mod.ones = lambda shape, dtype="bool": fake_arr_cls(
        [True] * (int(shape[0]) if isinstance(shape, tuple) else int(shape)),
        dtype=dtype,
        shape=tuple(shape) if isinstance(shape, tuple) else (int(shape),),
    )
    np_mod.array = lambda data, dtype="float32": (
        data if isinstance(data, fake_arr_cls) else fake_arr_cls(list(data) if not isinstance(data, list) else data, dtype=dtype)
    )
    def _asarray(data: Any, dtype: str = "float32") -> Any:
        if isinstance(data, fake_arr_cls):
            return data.astype(dtype)
        return fake_arr_cls(list(data), dtype=dtype)

    def _ascontiguousarray(data: Any, dtype: str | None = None) -> Any:
        if isinstance(data, fake_arr_cls):
            return data.astype(dtype) if dtype is not None else data
        return fake_arr_cls(list(data), dtype=dtype or "int32")

    np_mod.asarray = _asarray
    np_mod.ascontiguousarray = _ascontiguousarray
    np_mod.empty = lambda shape, dtype="uint8": fake_arr_cls([], dtype=dtype, shape=tuple(shape))
    np_mod.flatnonzero = lambda arr: [i for i, v in enumerate(arr.tolist()) if v]
    np_mod.abs = lambda arr: fake_arr_cls([abs(float(x)) for x in arr.tolist()], dtype="float32", shape=arr.shape)
    np_mod.max = lambda arr: max((float(x) for x in arr.tolist()), default=0.0)
    np_mod.argmax = lambda arr: max(range(len(arr.tolist())), key=lambda i: float(arr.tolist()[i])) if arr.tolist() else 0
    return np_mod


def test_config_np7_helper_edge_branches(cfg_mod):
    assert cfg_mod.ced_cache_block_tag() == "CED_FULL"
    assert cfg_mod.ced_cache_block_tag(skip_decoder=True) == "CED_PARTIAL"
    assert cfg_mod.ced_cache_block_tag(ced_partial=True) == "CED_PARTIAL"
    assert cfg_mod.ced_cache_block_tag(has_l20_39_window=False) == "CED_PARTIAL"

    assert cfg_mod.compute_image_mask_digest(None) == ""
    assert cfg_mod.compute_image_mask_digest([0, 0, 0]) == ""
    assert len(cfg_mod.compute_image_mask_digest([0, 1, 0])) == 64

    with pytest.raises(ValueError, match="Invalid CED_PARTIAL replay bounds"):
        cfg_mod.resolve_ced_partial_replay_plan(prefix_len=10, s0=20, total_prompt_len=30)
    with pytest.raises(ValueError, match="block_tokens must be > 0"):
        cfg_mod.ced_partial_standalone_snapshot_savings(block_tokens=0)

    assert cfg_mod.p5_gvr_m1_bridge_eligible(batch_size=1, verify_rows=6, pooled_len=1_000_000)["reason"] == "below_B8_R6_longctx_threshold"
    assert cfg_mod.d3_p5c_f_rope_gate(0.17)["status"] == "hold_borderline"
    assert cfg_mod.d3_p5c_f_rope_gate(0.10, safe_ub_verified=False)["status"] == "blocked"


def test_audit_real_code_r22_and_splite_symbol(tmp_path: Path):
    audit_mod = _load_direct("_np7_audit_real_code", "formal/audit_real_code.py")
    assert audit_mod.check_r22_np7_flowprefill_and_splite_invariants(REPO_ROOT) == []

    hdr = (REPO_ROOT / "omlx/native/deepseek_v41_metal41/moe/moe_sme2_splite.h").read_text(encoding="utf-8")
    assert "select_and_mask_splite_experts" in hdr

    missing_findings = audit_mod.check_r22_np7_flowprefill_and_splite_invariants(tmp_path)
    assert len(missing_findings) >= 10
    assert all(f.severity == "CRITICAL" for f in missing_findings)

    stub_root = tmp_path / "stub_repo"
    target = stub_root / "omlx/native/deepseek_v41_metal41/moe/moe_sme2_splite.cpp"
    target.parent.mkdir(parents=True)
    target.write_text("// missing all required tokens\n", encoding="utf-8")
    tok_findings = audit_mod.check_r22_np7_flowprefill_and_splite_invariants(stub_root)
    assert any("select_and_mask_splite_experts" in f.message for f in tok_findings)

    # Verify tightened structural checks on p4_loadfirst_whitelisted, close(), and async SSD predicate
    dh_bad = stub_root / "omlx/native/deepseek_v41_metal41/dense/dense_mxfp8_dispatch.h"
    dh_bad.parent.mkdir(parents=True)
    dh_bad.write_text(
        "inline constexpr bool p4_loadfirst_whitelisted(DenseOpKind op, uint32_t M) {\n"
        "  return (M >= 2048u) && (op == DenseOpKind::kWqBRope || op == DenseOpKind::kSharedW2 || op == DenseOpKind::kWoB);\n"
        "}\n",
        encoding="utf-8",
    )
    ex_bad = stub_root / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ex_bad.parent.mkdir(parents=True)
    ex_bad.write_text(
        'const char* msg = "engram_ssd_async_slot requires single-sequence request";\n',
        encoding="utf-8",
    )
    he_bad = stub_root / "omlx/native/deepseek_v41_metal41/codecs/head_embed_engram_dispatch.mm"
    he_bad.parent.mkdir(parents=True)
    he_bad.write_text("void DiskStreamEngramReader::close() { /* missing cancel */ }\n", encoding="utf-8")
    tight_findings = audit_mod.check_r22_np7_flowprefill_and_splite_invariants(stub_root)
    msgs = "\n".join(f.message for f in tight_findings)
    assert "strictly {kWqBRope, kSharedW2}" in msgs
    assert "missing M >= 4096u gate" in msgs
    assert "single-sequence guard predicate" in msgs
    assert "must invoke cancel_all_async_prefetches()" in msgs

    # Verify Gate 2 #1638 M_l > 4096u gating on wq_b post-P5 reorder and active_set24_plan
    exec_src = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/v41_integrated_model_exec.mm"
    ).read_text(encoding="utf-8")
    assert "const bool wqb_after_p5_l = (!b1_overlap_ci && M_l > 4096u);" in exec_src
    assert "if (!wqb_after_p5_l)" in exec_src
    assert "if (wqb_after_p5_l)" in exec_src
    sd_h = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.h"
    ).read_text(encoding="utf-8")
    assert "bool wqb_after_p5 = false," in sd_h
    sd_src = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/runtime/step_dispatcher.mm"
    ).read_text(encoding="utf-8")
    assert "StepDispatcher::active_set24_plan(" in sd_src
    assert "/*wqb_after_p5=*/(cap_m > 4096u)" in sd_src

    # Verify Gate 3 fixes in moe_sme2_splite.cpp (two-phase barrier, nomask alias-safety, null guards)
    splite_src = (
        REPO_ROOT / "omlx/native/deepseek_v41_metal41/moe/moe_sme2_splite.cpp"
    ).read_text(encoding="utf-8")
    assert "std::condition_variable cv_work_;" in splite_src
    assert "std::condition_variable cv_done_;" in splite_src
    assert "select_splite_experts_nomask(" in splite_src
    assert "if (!topk_ids_in || (M_slots > 0u && !gpu_topk_ids_out))" in splite_src
    assert "if (!topk_ids_in || (M_slots > 0u && (!topk_weights_in || !gpu_topk_ids_out)))" in splite_src
    assert "r.combine_mismatches += 1u;" in splite_src


def test_delta_compact_snapshot_and_restore_chain_image_mask(delta_mod, monkeypatch):
    fake_arr_cls = _make_fake_array_class()

    class _FakeMx:
        uint8 = "uint8"
        int64 = "int64"

        @staticmethod
        def take(arr: Any, idx: Any, axis: int = 1) -> Any:
            return fake_arr_cls([], dtype=arr.dtype, shape=(1, idx.shape[0], arr.shape[2]))

        @staticmethod
        def arange(a: int, b: int) -> Any:
            return fake_arr_cls(list(range(a, b)), dtype="int64", shape=(b - a,))

        @staticmethod
        def zeros(shape: tuple[int, ...], dtype: str = "uint8") -> Any:
            return fake_arr_cls([], dtype=dtype, shape=shape)

        @staticmethod
        def array(data: Any, dtype: str = "int64") -> Any:
            return fake_arr_cls(list(data), dtype=dtype, shape=(len(data),))

        @staticmethod
        def concatenate(parts: list[Any], axis: int = 1) -> Any:
            total = sum(p.shape[axis] for p in parts)
            return fake_arr_cls([], dtype=parts[0].dtype, shape=(1, total, parts[0].shape[2]))

    monkeypatch.setattr(delta_mod, "mx", _FakeMx)

    meta_a = ("deepseek_v41", "3", "2", "CED_PARTIAL", "aa" * 32)
    meta_b = ("deepseek_v41", "3", "2", "CED_PARTIAL", "bb" * 32)
    assert delta_mod.compact_snapshot([], 0, 256) == []

    st_full = (
        fake_arr_cls([256], dtype="int32", shape=(1,)),
        fake_arr_cls([], dtype="uint8", shape=(1, 16, 8)),
        fake_arr_cls([], dtype="uint8", shape=(1, 128, 16)),
        fake_arr_cls([], dtype="uint8", shape=(1, 128, 8)),
        fake_arr_cls([], dtype="uint8", shape=(1, 0, 8)),
        fake_arr_cls([], dtype="uint8", shape=(1, 0, 8)),
        fake_arr_cls([], dtype="int64", shape=(1, 0)),
    )
    native_obj = types.SimpleNamespace(meta_state=meta_a, cache=st_full, _v41_native_dirty=False)
    extracted = [
        {
            "class_name": "DeepseekV41Cache",
            "meta_state": (),
            "_native_cache": native_obj,
            "state": st_full,
        }
    ]
    comp = delta_mod.compact_snapshot(extracted, 256, 256)
    assert comp[0]["meta_state"] == meta_a
    assert comp[0]["state"][-1].tolist() == [1, 0, 256, 0, 128, 2]

    # restore_chain rejects image_mask_digest mismatch across prefix-cache blocks
    fake_cache_mod = types.ModuleType("omlx.patches.deepseek_v41.cache")
    fake_cache_mod.DeepseekV41Cache = types.SimpleNamespace(from_state=lambda s, m: (s, m))
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.cache", fake_cache_mod)
    delta_mod.__package__ = "omlx.cache"
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41", types.ModuleType("omlx.patches.deepseek_v41"))

    d_state = (
        fake_arr_cls([512], dtype="int32", shape=(1,)),
        fake_arr_cls([], dtype="uint8", shape=(1, 16, 8)),
        fake_arr_cls([], dtype="uint8", shape=(1, 128, 16)),
        fake_arr_cls([], dtype="uint8", shape=(1, 128, 8)),
        fake_arr_cls([], dtype="uint8", shape=(1, 0, 8)),
        fake_arr_cls([], dtype="uint8", shape=(1, 0, 8)),
        fake_arr_cls([], dtype="int64", shape=(1, 0)),
        fake_arr_cls([1, 256, 512, 128, 256, 2], dtype="int64", shape=(6,)),
    )
    markers = [("__nstate__", "DeepseekV41Cache", st_full), ("__nstate__", "DeepseekV41Delta", d_state)]
    with pytest.raises(ValueError, match="image_mask_digest changed"):
        delta_mod.restore_chain(markers, [meta_a, meta_b], 512)

    restored_state, restored_meta = delta_mod.restore_chain(markers, [meta_a, meta_a], 512)
    assert restored_meta == meta_a
    assert restored_state[2].shape == (1, 256, 16)


def test_deepseek_v41_cache_meta_state_ced_tags(monkeypatch):
    class _FakeArraysCache:
        def __init__(self, size: int):
            self.cache = [None] * size
            self.left_padding = [0]
            self.lengths = [0]
            self._pending = False

        def has_pending(self) -> bool:
            return self._pending

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mlx.core = fake_mx
    fake_mlxlm = types.ModuleType("mlx_lm")
    fake_mlxlm_models = types.ModuleType("mlx_lm.models")
    fake_mlxlm_cache = types.ModuleType("mlx_lm.models.cache")
    fake_mlxlm_cache.ArraysCache = _FakeArraysCache
    fake_handlers = types.ModuleType("omlx.cache.type_handlers")
    fake_handlers.ArraysCacheHandler = object
    fake_handlers.CacheType = types.SimpleNamespace(GENERIC="GENERIC")
    fake_omlx_pkg = types.ModuleType("omlx")
    fake_cache_pkg = types.ModuleType("omlx.cache")
    fake_patches_pkg = types.ModuleType("omlx.patches")
    fake_v41_pkg = types.ModuleType("omlx.patches.deepseek_v41")

    for k, v in (
        ("mlx", fake_mlx),
        ("mlx.core", fake_mx),
        ("mlx_lm", fake_mlxlm),
        ("mlx_lm.models", fake_mlxlm_models),
        ("mlx_lm.models.cache", fake_mlxlm_cache),
        ("omlx", fake_omlx_pkg),
        ("omlx.cache", fake_cache_pkg),
        ("omlx.cache.type_handlers", fake_handlers),
        ("omlx.patches", fake_patches_pkg),
        ("omlx.patches.deepseek_v41", fake_v41_pkg),
    ):
        monkeypatch.setitem(sys.modules, k, v)

    cache_path = REPO_ROOT / "omlx/patches/deepseek_v41/cache.py"
    spec = importlib.util.spec_from_file_location("omlx.patches.deepseek_v41.cache", str(cache_path))
    assert spec is not None and spec.loader is not None
    cache_mod = importlib.util.module_from_spec(spec)
    cache_mod.__package__ = "omlx.patches.deepseek_v41"
    monkeypatch.setitem(sys.modules, spec.name, cache_mod)
    spec.loader.exec_module(cache_mod)

    c = cache_mod.DeepseekV41Cache(compress_ratio=2)
    assert c.ced_block_tag == "CED_FULL"
    assert c.image_mask_digest == ""
    assert c.meta_state == ("deepseek_v41", "3", "2")

    c.ced_block_tag = "CED_PARTIAL"
    c.image_mask_digest = "ab" * 32
    assert c.meta_state == ("deepseek_v41", "3", "2", "CED_PARTIAL", "ab" * 32)

    c.meta_state = ("deepseek_v41", "2")
    assert c.compress_ratio is None
    assert c.ced_block_tag == "CED_FULL"
    assert c.image_mask_digest == ""

    c.meta_state = ("deepseek_v41", "4", "1")
    assert c.compress_ratio == 1
    assert c.ced_block_tag == "CED_FULL"

    c.meta_state = ("deepseek_v41", "3", "2", "CED_PARTIAL", "cd" * 32)
    assert c.compress_ratio == 2
    assert c.ced_block_tag == "CED_PARTIAL"
    assert c.image_mask_digest == "cd" * 32

    for bad_meta in (
        ("deepseek_v41", "3", "-1"),
        ("deepseek_v41", "3", "-1", "CED_FULL", ""),
        ("deepseek_v41", "3", "2", "BAD_TAG", ""),
        ("other", "3", "2"),
    ):
        with pytest.raises(ValueError):
            c.meta_state = bad_meta


def test_metal41_engine_np7_methods_and_layered_forward_paths(monkeypatch):
    fake_arr_cls = _make_fake_array_class()
    fake_np = _make_fake_numpy(fake_arr_cls)

    class _FakeMx:
        bfloat16 = "bfloat16"
        float32 = "float32"

        @staticmethod
        def zeros(shape: tuple[int, ...], dtype: str = "float32") -> Any:
            return fake_arr_cls([], dtype=dtype, shape=shape)

        @staticmethod
        def array(data: Any) -> Any:
            return data

    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = _FakeMx
    monkeypatch.setitem(sys.modules, "numpy", fake_np)
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", _FakeMx)

    eng_path = REPO_ROOT / "omlx/patches/deepseek_v41/metal41_engine.py"
    spec = importlib.util.spec_from_file_location("_np7_eng_full", str(eng_path))
    assert spec is not None and spec.loader is not None
    eng_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, eng_mod)
    spec.loader.exec_module(eng_mod)

    calls: list[tuple[str, Any]] = []

    class _FakeIntegrated:
        def __init__(self, step_res: dict[str, Any]):
            self._step_res = step_res

        def has_loaded_weights(self) -> bool:
            return True

        def is_ready(self) -> bool:
            return False

        def abort_layered_prefill(self, s: int, r: int) -> dict[str, Any]:
            calls.append(("abort", (s, r)))
            return {"ok": True, "freed": 4}

        def any_paused_layered_prefill(self) -> bool:
            return True

        def is_slot_layered_dirty(self, s: int) -> bool:
            return s == 3

        def slot_in_flight_layer_cursor(self, s: int) -> int:
            return 14 if s == 3 else 0

        def submit_async_disk_engram_prefetch(self, a: int, kv: int, ids: Any, img: Any, ovr: Any) -> dict[str, Any]:
            calls.append(("submit", (a, kv, ids.shape, None if img is None else img.shape, ovr)))
            return {"ok": True}

        def cancel_async_disk_engram_prefetches(self) -> None:
            calls.append(("cancel", None))

        def forward_step(self, **kw: Any) -> dict[str, Any]:
            calls.append(("fwd", kw))
            return dict(self._step_res)

    eng = object.__new__(eng_mod.DeepSeekV41Metal41Engine)
    eng._integrated = _FakeIntegrated(
        {"ok": True, "layered_paused": True, "output_rows": 0, "output_cols": 32, "output_is_bf16": True}
    )
    eng._lossless_ced_enabled = False
    eng._lossless_ced_tail_mode = "exact"
    eng._image_token_id = 99
    eng.grow_kv_slab_if_needed = lambda: None
    eng._prepare_inputs_embeds_u16 = lambda *_a, **_kw: None
    eng.dspark_has_native_mtp = lambda: False
    eng._resolve_cache_slots = lambda _c, b: ([0] * b, False)
    eng.get_slot_pos = lambda _s: -1
    eng.set_slot_pos = lambda _s, _p: None
    eng._advance_cache_offsets = lambda *_a, **_kw: calls.append(("advance", None))
    eng._mark_slot_mutated = lambda sl: calls.append(("mutated", sl))
    eng._decode_step_output = lambda _r, shape: fake_arr_cls([], dtype="float32", shape=shape)
    eng._decode_dspark_hidden = lambda *_a, **_kw: fake_arr_cls([], dtype="bfloat16", shape=(1, 1, 16))
    eng._reset_slot = lambda _s: None
    eng._ensure_multi_seq_slots = lambda n: list(range(n))

    assert eng.abort_layered_prefill(3, 128)["ok"] is True
    assert eng.any_paused_layered_prefill() is True
    assert eng.is_slot_layered_dirty(3) is True
    assert eng.slot_in_flight_layer_cursor(3) == 14
    assert eng.submit_async_disk_engram_prefetch(0, 3, [1, 2, 3])["ok"] is True
    assert eng.submit_async_disk_engram_prefetch(1, 3, [1, 2, 3], image_mask=[0, 1, 0], engram_hist_override=[4, 5])["ok"] is True
    eng.cancel_async_disk_engram_prefetches()

    ext_kw = eng._extract_np7_fwd_kwargs({"skip_kv_update": True, "stop_after_layer": 19, "ignored": 1, "layered_group_size": None})
    assert ext_kw == {"skip_kv_update": True, "stop_after_layer": 19}

    ced_on = eng._resolve_native_ced_args(
        seq_start=0,
        seq_len=4096,
        num_seqs=1,
        kwargs={"lossless_ced_prefill": True, "ced_tail_mode": "exact_wedge", "skip_kv_update": True},
    )
    assert ced_on["ced_tail_mode"] == 1 and ced_on["skip_kv_update"] is True
    ced_off = eng._resolve_native_ced_args(seq_start=0, seq_len=4096, num_seqs=1, kwargs={"lossless_ced_prefill": False})
    assert ced_off == {}

    # Forward prefill: layered_paused=True returns (B, 0, cols) and skips cache advance
    logits_p, tap_p = eng.forward(
        [1, 2, 3, 4],
        cache=[object()],
        capture_dspark_taps=True,
        skip_kv_update=True,
        layered_prefill_active=True,
    )
    assert logits_p.shape == (1, 0, 32) and logits_p.dtype == "bfloat16" and tap_p is None
    assert all(k != "advance" for k, _ in calls)

    logits_no_cap = eng.forward([1, 2, 3, 4], cache=None, capture_dspark_taps=False, skip_kv_update=True)
    assert logits_no_cap.shape == (1, 0, 32)

    # Non-paused prefill with output_rows > 0 advances cache
    eng._integrated = _FakeIntegrated(
        {"ok": True, "layered_paused": False, "output_rows": 1, "output_cols": 32, "output_is_bf16": False, "ced_mode_applied": 1}
    )
    logits_ok, tap_ok = eng.forward(
        [1, 2, 3, 4],
        cache=[types.SimpleNamespace(_rows=None)],
        capture_dspark_taps=True,
        lossless_ced_prefill=True,
        ced_tail_mode="exact_wedge",
    )
    assert logits_ok.shape == (1, 1, 32) and tap_ok is None
    assert any(k == "advance" for k, _ in calls)

    # forward_multiseq_prefill paused path + error path
    eng._integrated = _FakeIntegrated(
        {"ok": True, "layered_paused": True, "output_rows": 0, "output_cols": 32, "output_is_bf16": False}
    )
    ms_meta = {"num_seqs": 2, "seq_lens": [2, 2], "seq_start_pos": [0, 0], "slot_ids": [0, 1]}
    ms_logits, ms_tap = eng.forward_multiseq_prefill(
        [1, 2, 3, 4],
        ms_meta,
        cache=[object()],
        capture_dspark_taps=True,
        skip_kv_update=True,
    )
    assert ms_logits.shape == (0, 32) and ms_tap is None
    assert eng.forward_multiseq_prefill([1, 2, 3, 4], ms_meta, cache=None).shape == (0, 32)


def test_language_py_np7_skip_kv_and_stop_after_layer_paths(monkeypatch):
    fake_arr_cls = _make_fake_array_class()
    fake_np = _make_fake_numpy(fake_arr_cls)

    class _FakeModule:
        def __init__(self, *_a: Any, **_kw: Any):
            pass

    class _FakeMx:
        float32 = "float32"
        int32 = "int32"
        int64 = "int64"
        uint8 = "uint8"

        @staticmethod
        def compile(fn: Any) -> Any:
            return fn

        @staticmethod
        def ones(shape: tuple[int, ...], dtype: str = "float32") -> Any:
            return fake_arr_cls([1.0] * shape[0], dtype=dtype, shape=shape)

        @staticmethod
        def zeros(shape: tuple[int, ...], dtype: str = "float32") -> Any:
            return fake_arr_cls([0.0] * shape[0], dtype=dtype, shape=shape)

        @staticmethod
        def array(data: Any, dtype: str = "int32") -> Any:
            return fake_arr_cls(list(data), dtype=dtype, shape=(len(data),))

        @staticmethod
        def arange(a: int, b: int | None = None) -> Any:
            if b is None:
                return fake_arr_cls(list(range(a)), dtype="int32", shape=(a,))
            return fake_arr_cls(list(range(a, b)), dtype="int32", shape=(b - a,))

        @staticmethod
        def concatenate(parts: list[Any], axis: int = 0) -> Any:
            sh = list(parts[0].shape)
            if axis < len(sh):
                sh[axis] = sum(p.shape[axis] for p in parts)
            return fake_arr_cls([], dtype=parts[0].dtype, shape=tuple(sh))

        @staticmethod
        def maximum(a: Any, _b: Any) -> Any:
            return a

        @staticmethod
        def where(_cond: Any, a: Any, _b: Any) -> Any:
            return a

        @staticmethod
        def pad(x: Any, _pads: Any) -> Any:
            return x

        @staticmethod
        def eval(*_a: Any) -> None:
            return None

        @staticmethod
        def async_eval(*_a: Any) -> None:
            return None

        @staticmethod
        def repeat(x: Any, *_a: Any) -> Any:
            return x

        @staticmethod
        def broadcast_to(x: Any, shape: tuple[int, ...]) -> Any:
            return fake_arr_cls([], dtype=x.dtype, shape=shape)

        @staticmethod
        def einsum(*_a: Any) -> Any:
            return fake_arr_cls([], dtype="float32", shape=(1, 2, 1, 8))

        @staticmethod
        def softmax(x: Any, *_a: Any, **_kw: Any) -> Any:
            return x

    fake_mlx = types.ModuleType("mlx")
    fake_nn = types.ModuleType("mlx.nn")
    fake_nn.Module = _FakeModule
    fake_mlx.core = _FakeMx
    fake_mlx.nn = fake_nn

    def _mk_mod(name: str, **attrs: Any) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    _mk_mod("numpy", **{k: v for k, v in fake_np.__dict__.items() if not k.startswith("__")})
    _mk_mod("mlx", core=_FakeMx, nn=fake_nn)
    _mk_mod("mlx.core", **{k: v for k, v in _FakeMx.__dict__.items() if not k.startswith("__")})
    _mk_mod("mlx.nn", Module=_FakeModule)
    _mk_mod("mlx_lm")
    _mk_mod("mlx_lm.models")
    class _FakePipelineMixin:
        pass

    class _FakeDSparkMixin:
        pass

    _mk_mod("mlx_lm.models.pipeline", PipelineMixin=_FakePipelineMixin)
    _mk_mod("mlx_lm.models.switch_layers", SwitchLinear=_FakeModule)
    _mk_mod("omlx")
    _mk_mod("omlx.custom_kernels")
    _mk_mod("omlx.custom_kernels.attention", fast=None)
    _mk_mod("omlx.custom_kernels.quant_matmul", fast=None)
    _mk_mod("omlx.utils")
    _mk_mod("omlx.utils.hardware", get_max_working_set_bytes=lambda: 1 << 40)
    _mk_mod("omlx.telemetry_opt210", is_profile_mode=lambda: False, engram_no_prefetch=lambda: True, begin_forward=lambda *_a: None, finish_forward=lambda: None, record_engram_profile=lambda **_kw: None)
    _mk_mod("omlx.patches")
    _mk_mod("omlx.patches.deepseek_v4")
    _mk_mod("omlx.patches.deepseek_v4.switch_layers", _block_config=None, _build_mxfp4_blocks=None)
    _mk_mod("omlx.patches.deepseek_v41")
    _mk_mod("omlx.patches.deepseek_v41.decode_fused", max_verify_rows=lambda: 8, cross_layer_hc_enabled=lambda: False)
    _mk_mod("omlx.patches.deepseek_v41.growth")
    _mk_mod("omlx.patches.deepseek_v41.a8", dense_a8_pair=None, routed_experts_a8=None, shared_expert_a8=None)
    _mk_mod("omlx.patches.deepseek_v41.activation", quantize_paired_swiglu_activation=None, quantize_swiglu_activation=None, rope_activation=None)
    _mk_mod("omlx.patches.deepseek_v41.cache", DeepseekV41Cache=object)
    _mk_mod("omlx.patches.deepseek_v41.engram", Engram=object, GpuNgramHash=object, NgramHash=object, build_compressed_token_map=None)
    _mk_mod("omlx.patches.deepseek_v41.head", SplitZip12Embed=object, SplitZip12Head=object, project_logits=None)
    _mk_mod(
        "omlx.patches.deepseek_v41.hyper_connection",
        PROJECTION_WIDTH_MULTIPLE=4,
        fused_gate_fp32=None,
        fused_hc_post=None,
        fused_hc_pre_norm=None,
        fused_hc_projection=None,
        gpu_counting_sort_routes=None,
        mhc_layer_sublayer_flags=None,
        mhc_w0p3v2_fused_step=None,
        sinkhorn=None,
        w0p3v2_supported=lambda *_a: False,
    )
    _mk_mod("omlx.patches.deepseek_v41.kernels", index_select=None, packed_index_scores=None, packed_index_topk=None, packed_sparse_attention=None)
    _mk_mod("omlx.patches.deepseek_v41.mtp", DSparkMixin=_FakeDSparkMixin)
    _mk_mod("omlx.patches.deepseek_v41.packed_attention", nax_packed_sparse_attention=None)
    _mk_mod("omlx.patches.deepseek_v41.quantization", QuantizedProjection=object, pack_activation=lambda x, *_a, **_kw: x, quantize_activation=None)
    _mk_mod("omlx.patches.deepseek_v41.routing", combine_sorted_experts=None)

    lang_path = REPO_ROOT / "omlx/patches/deepseek_v41/language.py"
    spec = importlib.util.spec_from_file_location("omlx.patches.deepseek_v41.language", str(lang_path))
    assert spec is not None and spec.loader is not None
    lang_mod = importlib.util.module_from_spec(spec)
    lang_mod.__package__ = "omlx.patches.deepseek_v41"
    monkeypatch.setitem(sys.modules, spec.name, lang_mod)
    spec.loader.exec_module(lang_mod)

    # 1. Compressor.__call__ skip_kv_update short-circuit
    comp = object.__new__(lang_mod.Compressor)
    assert comp(None, [None] * 7, 0, skip_kv_update=True) is None

    # 2. Block.compress_prefix skip_kv_update preserves cache[2]/cache[3]
    monkeypatch.setattr(lang_mod, "hc_pre_norm", lambda h, *_a: h)
    monkeypatch.setattr(lang_mod, "hc_post", lambda _w, h, *_a: h)
    blk = object.__new__(lang_mod.Block)
    blk._config = types.SimpleNamespace(compress_ratios=[2], head_dim=8, hc_eps=1e-5, hc_sinkhorn_iters=1)
    blk._layer_idx = 0
    blk.attn_norm = types.SimpleNamespace(weight=None, eps=1e-5)
    blk.attn = types.SimpleNamespace(indexer=object())
    shared: dict[str, Any] = {}
    slots = [None, "win", "kv_kept", "idx_kept", None, None, None]
    out_h = blk.prefill_kv_only(
        fake_arr_cls([], shape=(1, 4, 8)),
        fake_arr_cls([], shape=(1, 4, 8)),
        slots,
        shared,
        0,
        skip_kv_update=True,
    )
    assert out_h.shape == (1, 4, 8)
    assert shared["kv"] == "kv_kept" and shared["index_k"] == "idx_kept"

    # 3. LanguageModel.__call__ guards, engram overrides, skip_kv_update, and stop_after_layer
    class _FakeRowCache(list):
        def __init__(self, ratio: int = 2):
            super().__init__([0, "win_keep", "kv", "idx", None, None, fake_arr_cls([0, 0, 0], dtype="int64", shape=(3,))])
            self.compress_ratio = ratio
            self.adopted: list[Any] = []
            self.advanced: list[int] = []

        def extract(self, _row: int) -> _FakeRowCache:
            return self

        def size(self) -> int:
            return 0

        def has_pending(self) -> bool:
            return False

        def make_mask(self, _n: int) -> None:
            return None

        def adopt_rows(self, r: list[Any]) -> None:
            self.adopted.extend(r)

        def advance(self, n: int) -> None:
            self.advanced.append(n)

    class _FakeLayer(dict):
        def __init__(self, idx: int):
            super().__init__()
            self._idx = idx
            self.seen_skip: list[bool] = []
            self._tensor_group = None
            self.hc_attn_fn = None
            self.attn_norm = types.SimpleNamespace(weight=None)
            if idx in (1, 14):
                self["engram"] = True
                self.engram = lambda h, *_a: h

        def __call__(self, h: Any, pre: Any, *_a: Any, **kw: Any) -> tuple[Any, Any]:
            self.seen_skip.append(bool(kw.get("skip_kv_update", False)))
            return h, pre

    cfg = types.SimpleNamespace(
        n_layers=4,
        engram_layer_ids=[1, 14],
        image_token_id=99,
        dim=8,
        vocab_size=16,
        head_dim=8,
        index_head_dim=8,
        ced_prefill=False,
        window_size=128,
        compress_ratios=[2, 2, 1, 1],
        kv_source_layers=[0],
        index_source_layers=[0],
        hc_mult=2,
        a8_prefill=False,
        resolve_lossless_ced_plan=lambda **_kw: {"active": False},
    )
    hasher_calls: list[Any] = []

    def _fake_hasher(_ids: Any, prev: Any, _img: Any) -> tuple[Any, list[int]]:
        hasher_calls.append(prev.tolist() if hasattr(prev, "tolist") else prev)
        return fake_arr_cls([], shape=(1, 2, 2)), [7, 8, 9]

    lm = object.__new__(lang_mod.LanguageModel)
    lm._config = cfg
    lm.start_idx = 0
    lm.pipeline_size = 1
    lm.pipeline_rank = 0
    lm._resolve_lossless_ced_plan = lambda **_kw: {"active": False}
    lm._native_metal41_engine = None
    lm.layers = [_FakeLayer(i) for i in range(4)]
    lm._stage = lambda: list(enumerate(lm.layers))
    lm._hasher = _fake_hasher
    lm._capture_targets = lambda: ()
    lm._next_engram = lambda _st, _i: None
    lm._safe_last_token_only = lambda **_kw: True
    lm._stage_output = lambda h, _pre, _skip: h
    lm.embed = lambda _ids: fake_arr_cls([], shape=(1, 2, 8))
    lm._dfly2 = None
    lm._is_v41_metal41_active = lambda: False
    lm._batched_decode_ok = lambda *_a: False
    lm._engram_prefetch = None

    rc_guard = [_FakeRowCache(r if i in cfg.kv_source_layers else 0) for i, r in enumerate(cfg.compress_ratios)]
    ids_small = fake_arr_cls([[1, 2]], dtype="int32", shape=(1, 2))
    with pytest.raises(ValueError, match="out of range"):
        lm._forward(ids_small, rc_guard, stop_after_layer=99, skip_kv_update=True)
    with pytest.raises(ValueError, match="requires skip_kv_update=True"):
        lm._forward(ids_small, rc_guard, stop_after_layer=1, skip_kv_update=False)
    ids_big = fake_arr_cls([list(range(4097))], dtype="int32", shape=(1, 4097))
    with pytest.raises(ValueError, match="NP-7 C1 guard"):
        lm._forward(ids_big, rc_guard, skip_kv_update=True)

    rc_run = [_FakeRowCache(r if i in cfg.kv_source_layers else 0) for i, r in enumerate(cfg.compress_ratios)]
    exp_mask = fake_arr_cls([[0, 1]], dtype="uint8", shape=(1, 2))
    out_logits, out_cap = lm._forward(
        ids_small,
        rc_run,
        skip_kv_update=True,
        stop_after_layer=1,
        image_mask=exp_mask,
        engram_hist_override_l1=[11, 22, 33],
        engram_hist_override_l14=[44, 55, 66],
        return_dspark_hidden=True,
    )
    assert out_logits.shape == (1, 2, 16)
    assert out_cap is None
    assert lm.layers[0].seen_skip == [True]
    assert lm.layers[1].seen_skip == [True]
    assert lm.layers[2].seen_skip == []
    assert [11, 22, 33] in hasher_calls
    assert [44, 55, 66] in hasher_calls
    assert all(not c.adopted and not c.advanced for c in rc_run)

    # 4. skip_kv_update=False with None cache slots, inputs_embeds, prefetch & lossless_ced_active
    class _FakePrefetch:
        def __init__(self):
            self.submitted: list[Any] = []

        def forward(self):
            return contextlib.nullcontext()

        def submit(self, _fn: Any, arg: Any) -> None:
            self.submitted.append(arg)

    pf = _FakePrefetch()
    lm._engram_prefetch = pf
    lm._next_engram = lambda _st, _idx: None
    lm.layers[1].engram = lambda h, *_a: h
    lm.layers[1].engram.embed = object()
    lm.layers[2].prefill_kv_only = lambda h, *_a, **_kw: h
    lm.layers[2].seen_skip.clear()
    lm._resolve_lossless_ced_plan = lambda **_kw: {
        "active": True,
        "wedge": False,
        "a_len": {2: 0, 3: 0},
        "a_start": {2: 0, 3: 0},
        "prior_limit": {2: 0, 3: 0},
    }
    monkeypatch.setattr(lang_mod, "w0p3v2_supported", lambda *_a: False)
    cfg.engram_layer_ids = [1]
    rc_full = [_FakeRowCache(r if i in cfg.kv_source_layers else 0) for i, r in enumerate(cfg.compress_ratios)]
    for rc_item in rc_full:
        for slot in range(1, 7):
            rc_item[slot] = None
    lm._forward(
        ids_small,
        rc_full,
        inputs_embeds=fake_arr_cls([], dtype="float32", shape=(1, 2, 8)),
        skip_kv_update=False,
        engram_hist_override_l1=[1, 2, 3],
    )
    assert all(c.adopted and c.advanced == [2] for c in rc_full)
    assert rc_full[0][6].tolist() == [7, 8, 9]
    assert rc_full[2][1].shape == (1, 0, 8)

    # 5. Hit prefetch submit with following engram layer (lines 2797-2798)
    cfg.engram_layer_ids = [1, 14]
    lm.layers[1].engram.embed = object()
    lm.layers.extend([_FakeLayer(k) for k in range(4, 15)])
    lm.layers[14].engram.embed = object()
    lm._stage = lambda: [(0, lm.layers[0]), (1, lm.layers[1]), (2, lm.layers[2]), (14, lm.layers[14])]
    lm._next_engram = lambda _st, idx: 14 if idx == 1 else None
    lm._resolve_lossless_ced_plan = lambda **_kw: {"active": False}
    cfg.n_layers = 15
    cfg.compress_ratios = [2] * 15
    cfg.kv_source_layers = [0]
    rc_pf = [_FakeRowCache(r if i in cfg.kv_source_layers else 0) for i, r in ((0, 2), (1, 0), (2, 0), (14, 0))]
    lm._forward(ids_small, rc_pf, skip_kv_update=False)
    assert len(pf.submitted) >= 1

    # 6. Hit _prof branch in engram (line 2788)
    orig_opt = sys.modules["omlx.telemetry_opt210"]
    monkeypatch.setattr(orig_opt, "is_profile_mode", lambda: True)
    rc_prof = [_FakeRowCache(r if i in cfg.kv_source_layers else 0) for i, r in ((0, 2), (1, 0), (2, 0), (14, 0))]
    lm._forward(ids_small, rc_prof, skip_kv_update=False)


def test_verify_np7_fifo_pure_cpu_harness(tmp_path: Path, monkeypatch):
    fake_arr_cls = _make_fake_array_class()
    fake_np = _make_fake_numpy(fake_arr_cls)
    monkeypatch.setitem(sys.modules, "numpy", fake_np)

    fifo = _load_direct("_np7_verify_fifo", "formal/silicon/verify_np7_fifo.py")
    fifo.cold_slc_flush_96mib()
    fifo._require(True, "ok")
    with pytest.raises(RuntimeError, match="boom"):
        fifo._require(False, "boom")

    monkeypatch.setattr(
        subprocess,
        "check_output",
        lambda *_a, **_kw: (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 100.\n"
            "Pageouts: 5.\n"
            "Swapouts: 0.\n"
            "Pages occupied by compressor: 100.\n"
            "Bad line no colon\n"
            "Non digit: abc.\n"
        ),
    )
    vm_b = fifo.read_vm_stat()
    assert vm_b["page_size"] == 16384 and vm_b["Pageouts"] == 5
    vm_a_ok = dict(vm_b)
    assert fifo.vm_delta_report(vm_b, vm_a_ok)["ok"] is True
    vm_a_bad = dict(vm_b, Pageouts=6)
    assert fifo.vm_delta_report(vm_b, vm_a_bad)["ok"] is False

    # check_agx3_metallibs via stub check_applegpu_nt
    fake_k_ok = types.SimpleNamespace(shader="s.metal", name="k_ok", gpr=32, ureg=8, stack_bytes=0, tgmem_bytes=4096, text_bytes=512, note="")
    fake_k_bad = types.SimpleNamespace(shader="s.metal", name="k_bad", gpr=64, ureg=8, stack_bytes=16, tgmem_bytes=40000, text_bytes=64, note="lower_err")
    fake_check_mod: Any = types.ModuleType("check_applegpu_nt")
    fake_check_mod.find_metal_toolchain_bin = lambda: Path("/fake/bin")
    fake_check_mod.build_ba_helper = lambda _t: Path("/fake/ba")
    fake_check_mod.compile_and_analyze_shader = lambda *_a, **_kw: [fake_k_ok, fake_k_bad]
    fake_check_mod.TRIVIAL_UTILITY_KERNELS = ()

    orig_spec = importlib.util.spec_from_file_location
    monkeypatch.setattr(
        importlib.util,
        "spec_from_file_location",
        lambda name, loc: types.SimpleNamespace(name=name, loader=types.SimpleNamespace(exec_module=lambda m: m.__dict__.update(fake_check_mod.__dict__)))
        if name == "check_applegpu_nt"
        else orig_spec(name, loc),
    )
    monkeypatch.setattr(importlib.util, "module_from_spec", lambda spec: types.ModuleType(spec.name))
    agx_rows = fifo.check_agx3_metallibs(REPO_ROOT)
    assert len(agx_rows) == 4
    assert any("error" in r and "stack_bytes=16" in r["error"] for r in agx_rows)

    # load_real_engine with fake module
    loaded: list[str] = []

    class _StubEngine:
        def __init__(self, build_dir: Path):
            self.build_dir = build_dir

        def load_checkpoint_option_a(self, model_dir: str) -> None:
            loaded.append(model_dir)

    fake_eng_mod: Any = types.ModuleType("omlx.patches.deepseek_v41.metal41_engine")
    fake_eng_mod.DeepSeekV41Metal41Engine = _StubEngine
    monkeypatch.setitem(sys.modules, "omlx.patches.deepseek_v41.metal41_engine", fake_eng_mod)
    assert isinstance(fifo.load_real_engine(tmp_path / "m", tmp_path), _StubEngine)
    assert loaded == [str(tmp_path / "m")]

    # Fake integrated engine covering sd03, flowprefill, and splite sweep
    class _FakeInt:
        def __init__(self):
            self._next = 0
            self._dirty: set[int] = set()

        def allocate_slot(self) -> int:
            s: int = self._next
            self._next += 1
            return int(s)

        def free_slot(self, _s: int) -> None:
            return None

        def is_slot_layered_dirty(self, s: int) -> bool:
            return s in self._dirty

        def any_paused_layered_prefill(self) -> bool:
            return bool(self._dirty)

        def export_slot_state(self, _s: int) -> dict[str, Any]:
            return {"ok": False}

        def fork_slot_cow(self, _s: int, _d: int, _n: int) -> dict[str, Any]:
            return {"ok": False}

        def preempt_slot_to_host(self, _s: int) -> dict[str, Any]:
            return {"ok": False}

        def abort_layered_prefill(self, s: int, _r: int) -> dict[str, Any]:
            self._dirty.discard(s)
            return {"ok": True}

        def forward_step(self, **kw: Any) -> dict[str, Any]:
            if kw.get("skip_kv_update") and kw.get("seq_lens") == [4097]:
                return {"ok": False, "error": "NP-7 C1 limit exceeded"}
            paused = False
            next_l = 0
            if kw.get("layered_prefill_active"):
                end_ex = kw.get("layered_end_layer_exclusive", 0)
                slot = kw["active_slots"][0]
                if kw.get("layered_decode_waiting"):
                    paused, next_l = True, 2
                    self._dirty.add(slot)
                elif end_ex and end_ex < 40:
                    paused, next_l = True, end_ex
                    self._dirty.add(slot)
                else:
                    self._dirty.discard(slot)
            return {
                "ok": True,
                "error": "",
                "output_array": fake_arr_cls([1.0, 2.0, 3.0], dtype="float32", shape=(3,)),
                "dspark_hidden_u16": fake_arr_cls([10, 20], dtype="uint16", shape=(2,)),
                "layered_paused": paused,
                "layered_next_layer": next_l,
                "layered_checkpoint_bytes": 1024,
                "splite_experts_offloaded": 4 if kw.get("enable_sme2_splite") else 0,
                "gpu_ms": 1.2,
                "wall_ms": 1.5,
                "splite_cpu_ms": 0.4,
                "splite_combine_ms": 0.1,
            }

    fake_eng = types.SimpleNamespace(_integrated=_FakeInt(), close=lambda: None)
    assert fifo.run_sd03_ced_partial(fake_eng)["ok"] is True
    assert fifo.run_flowprefill_c4_c5(fake_eng)["ok"] is True
    assert fifo.run_m8k_and_splite_sweep(fake_eng, seed=7)["ok"] is True

    # main(): --agx3-only failure + full pass
    out_agx = tmp_path / "agx.json"
    monkeypatch.setattr(sys, "argv", ["verify_np7_fifo.py", "--model-dir", str(tmp_path), "--worktree", str(REPO_ROOT), "--out", str(out_agx), "--agx3-only"])
    monkeypatch.setattr(subprocess, "check_output", lambda *_a, **_kw: "deadbeef\n")
    monkeypatch.setattr(fifo, "read_vm_stat", lambda: {"page_size": 16384, "Pageouts": 0, "Swapouts": 0, "Pages occupied by compressor": 1})
    assert fifo.main() == 1
    assert json.loads(out_agx.read_text())["agx3"]["all_stack_bytes_zero"] is False

    out_full = tmp_path / "full.json"
    monkeypatch.setattr(fifo, "check_agx3_metallibs", lambda _wt: [{"shader": "s", "kernel": "k", "stack_bytes": 0, "tgmem_bytes": 0, "text_bytes": 256}])
    monkeypatch.setattr(fifo, "load_real_engine", lambda _m, _w: fake_eng)
    monkeypatch.setattr(fifo, "cold_slc_flush_96mib", lambda: None)
    monkeypatch.setattr(sys, "argv", ["verify_np7_fifo.py", "--model-dir", str(tmp_path), "--worktree", str(REPO_ROOT), "--out", str(out_full)])
    assert fifo.main() == 0
    assert json.loads(out_full.read_text())["ok"] is True
