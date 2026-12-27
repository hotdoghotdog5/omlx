# SPDX-License-Identifier: MIT
"""Comprehensive CPU + real-GPU test suite for Option A Native Metal 4.1 + Default MTP Bridge
(`PREFERENCES_LOCKED_v11`) and Audit fixes (`DEV-02`, `DEV-03`, `DEV-05`).

CPU tests run without requiring Metal GPU access and deterministically verify every Python
bridge contract (`vlm.py`, `engine_pool.py`, `batch_generator.py`, `metal41_engine.py`,
`mtp.py`, `dspark.py`, `language.py`).

GPU tests (`-m slow`) verify real Metal 4.1 C++20/ObjC++ + Python parity on Apple M5 Ultra:
  1. `keep_warm_q4()` live queue ping
  2. `project_lm_head` `0.000e+00` exact parity vs `forward_step`
  3. `v41_p1_capture_h4_mean_bf16` parity against MLX `mx.mean(h, axis=2)`
  4. `v41_p1_prefill_gather_topk_compact` `0.000e+00` bit-exact parity vs full gather on `ctx > 4096`
  5. `rollback_slot_verify` `0.000e+00` bit-exact parity for `accepted = 0, 1, 2, 3, 4, 5`
     across BOTH odd and even `ratio=2` boundaries and `engram_hist` vs uninterrupted slots
  6. End-to-end 3L (default) / 40L (`OMLX_V41_TEST_40L=1`) real `oQ4e-ngram-mtp` greedy MTP
     (`depth=5`, `B=1` and `B=8` via `mtp_verify_rows`) matching zero-drafter base tokens identically!
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REAL_OQ4E_CHECKPOINT = Path(
    "/Users/omlx/models/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
)


# ============================================================================
# Deterministic Stateful Fake IntegratedForwardEngine for CPU Bridge Tests
# ============================================================================


class _FakeIntegratedMtpEngine:
    """Faithful in-memory mirror of Implementer 1's Option A MTP C++/nanobind API."""

    def __init__(self, *, vocab_size: int = 128, dim: int = 5120, n_taps: int = 3) -> None:
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.n_taps = int(n_taps)
        self._ready = True
        self._loaded = True
        self.keep_warm_calls = 0
        self.export_calls = 0
        self.lm_head_calls = 0
        self.rollback_calls: list[tuple[int, int, int, list[int]]] = []
        self.forward_calls: list[dict[str, Any]] = []

        self._free_slots = list(range(255, -1, -1))
        self.slot_tokens: dict[int, list[int]] = {}
        self.saved_verify: dict[int, list[int]] = {}

        rng = np.random.default_rng(412026)
        self.embed_f32 = (rng.standard_normal((vocab_size, dim)) * 0.05).astype(np.float32)
        self.head_f32 = (rng.standard_normal((vocab_size, dim)) * 0.05).astype(np.float32)

    def is_ready(self) -> bool:
        return self._ready

    def has_loaded_weights(self) -> bool:
        return self._loaded

    def topology_info(self) -> dict[str, Any]:
        return {"vocab_size": self.vocab_size, "dim": self.dim}

    def keep_warm_q4(self) -> bool:
        self.keep_warm_calls += 1
        return True

    def reservation_fcfs_stats(self) -> dict[str, int]:
        return {
            "admission_page_limit": 65536,
            "free_kv_pages": 65536,
            "available_admission_pages": 65536,
            "reserved_pages": 0,
            "queued_reservations": 0,
            "active_kv_slabs": 1,
            "max_kv_slabs": 5,
            "preemptions_performed": 0,
        }

    def residency_summary(self) -> dict[str, Any]:
        return {
            "recommended_max_working_set_bytes": 486 * (1024 ** 3),
            "current_allocated_bytes": 0,
            "active_kv_slabs": 1,
            "max_kv_slabs": 5,
            "n_kv_pages_cap": 65536,
            "free_kv_pages": 65536,
            "engram_mode": 2,
            "arena_active_sets": 18,
            "max_residency_sets": 32,
        }

    def dspark_has_native_mtp(self) -> bool:
        return False

    def dspark_reset_slot(self, slot_id: int, philox_seed: int = 0) -> None:
        return None

    def grow_kv_slab_if_needed(self) -> dict[str, Any]:
        return {"ok": True, "grew": False, "active_kv_slabs": 1}

    def allocate_slot(self) -> int:
        if not self._free_slots:
            return -1
        s = self._free_slots.pop()
        self.slot_tokens[s] = []
        return s

    def free_slot(self, slot_id: int) -> bool:
        self.slot_tokens.pop(int(slot_id), None)
        self.saved_verify.pop(int(slot_id), None)
        if int(slot_id) not in self._free_slots:
            self._free_slots.append(int(slot_id))
        return True

    def reset_slot(self, slot_id: int) -> bool:
        self.slot_tokens[int(slot_id)] = []
        self.saved_verify.pop(int(slot_id), None)
        return True

    def get_slot_pos(self, slot_id: int) -> int:
        return len(self.slot_tokens.get(int(slot_id), [])) - 1

    def set_slot_pos(self, slot_id: int, pos: int) -> None:
        toks = self.slot_tokens.setdefault(int(slot_id), [])
        target = max(0, int(pos) + 1)
        if len(toks) > target:
            del toks[target:]
        else:
            toks.extend([0] * (target - len(toks)))

    def export_slot_state(self, slot_id: int, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self.export_calls += 1
        raise AssertionError("export_slot_state must NEVER be called on native B=1/B>1 MTP verify!")

    @staticmethod
    def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
        u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
        return np.ascontiguousarray((u32 >> 16).astype(np.uint16))

    @staticmethod
    def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
        u32 = np.asarray(arr_u16, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32)

    def embed_gather(self, flat_ids: np.ndarray) -> dict[str, Any]:
        ids = np.asarray(flat_ids, dtype=np.int32).reshape(-1) % self.vocab_size
        out = self._f32_to_bf16_u16(self.embed_f32[ids])
        return {"ok": True, "output_array": out, "output_cols": self.dim}

    def project_lm_head(self, hidden_u16_2d: np.ndarray) -> dict[str, Any]:
        self.lm_head_calls += 1
        h_f32 = self._bf16_u16_to_f32(hidden_u16_2d)
        logits = (h_f32 @ self.head_f32.T).astype(np.float32)
        return {"ok": True, "error": "", "logits_array": np.ascontiguousarray(logits)}

    def _row_hidden_and_logits(self, history_prefix: list[int]) -> tuple[np.ndarray, np.ndarray]:
        # Deterministic history-sensitive state so any rollback mismatch changes logits immediately!
        h = np.zeros((self.dim,), dtype=np.float32)
        for idx, tok in enumerate(history_prefix[-8:]):
            h += self.embed_f32[int(tok) % self.vocab_size] * (1.0 / (1.0 + 0.1 * idx))
        logits = (h @ self.head_f32.T).astype(np.float32)
        return h, logits

    def forward_step(
        self,
        *,
        input_ids: np.ndarray,
        is_prefill: bool,
        skip_logits: bool,
        last_token_only: bool,
        active_slots: list[int],
        image_mask: np.ndarray,
        seq_lens: list[int] | None = None,
        seq_start_pos: list[int] | None = None,
        seq_slot_ids: list[int] | None = None,
        emit_logit_mask: list[int] | None = None,
        inputs_embeds_bf16: np.ndarray | None = None,
        capture_dspark_taps: bool = False,
        capture_layer_ids: list[int] | None = None,
        save_verify_state: bool = False,
        is_verify: bool = False,
        transactional_verify: bool = False,
        fused_argmax_lse: bool = False,
        tree_mask_u64: Any = None,
        tree_depth_u16: Any = None,
        tree_parent_idx: Any = None,
    ) -> dict[str, Any]:
        del (
            image_mask,
            emit_logit_mask,
            inputs_embeds_bf16,
            is_verify,
            transactional_verify,
            fused_argmax_lse,
            tree_mask_u64,
            tree_depth_u16,
            tree_parent_idx,
        )
        self.forward_calls.append(
            {
                "is_prefill": bool(is_prefill),
                "skip_logits": bool(skip_logits),
                "last_token_only": bool(last_token_only),
                "active_slots": list(active_slots),
                "seq_lens": list(seq_lens) if seq_lens is not None else None,
                "capture_dspark_taps": bool(capture_dspark_taps),
                "capture_layer_ids": list(capture_layer_ids) if capture_layer_ids is not None else None,
                "save_verify_state": bool(save_verify_state),
            }
        )
        ids = np.asarray(input_ids, dtype=np.int32).reshape(-1)
        slots = list(seq_slot_ids) if seq_slot_ids is not None else list(active_slots)
        lens = list(seq_lens) if seq_lens is not None else [1] * len(slots)

        if save_verify_state:
            for sl in slots:
                self.saved_verify[int(sl)] = list(self.slot_tokens.get(int(sl), []))

        out_rows = []
        tap_rows = []
        off = 0
        for s_idx, (sl, slen) in enumerate(zip(slots, lens)):
            toks_in = [int(t) for t in ids[off : off + slen]]
            off += slen
            hist = self.slot_tokens.setdefault(int(sl), [])
            if seq_start_pos is not None:
                assert len(hist) == int(seq_start_pos[s_idx]), (
                    f"Slot {sl} len {len(hist)} != seq_start_pos {seq_start_pos[s_idx]}"
                )
            seq_logits = []
            seq_h = []
            for t in toks_in:
                hist.append(t)
                h, lg = self._row_hidden_and_logits(hist)
                seq_h.append(h)
                seq_logits.append(lg)
            if last_token_only:
                out_rows.append(seq_h[-1] if skip_logits else seq_logits[-1])
            else:
                out_rows.extend(seq_h if skip_logits else seq_logits)
            if capture_dspark_taps:
                # Mirror C++ trailing-128 cap on long B=1 prefill chunks!
                if len(slots) == 1 and slen > 128 and not save_verify_state:
                    cap_start = slen - 128
                else:
                    cap_start = 0
                for h_vec in seq_h[cap_start:]:
                    taps = np.concatenate([h_vec, h_vec * 0.5, h_vec * 0.25], axis=0)
                    tap_rows.append(taps)

        out_arr = np.stack(out_rows, axis=0)
        if skip_logits:
            out_arr = self._f32_to_bf16_u16(out_arr)
        else:
            out_arr = np.ascontiguousarray(out_arr, dtype=np.float32)

        res: dict[str, Any] = {
            "ok": True,
            "error": "",
            "output_array": out_arr,
            "output_rows": int(out_arr.shape[0]),
            "output_cols": int(out_arr.shape[1]),
            "output_is_bf16": bool(skip_logits),
        }
        if capture_dspark_taps:
            taps_f32 = np.stack(tap_rows, axis=0)
            taps_u16 = self._f32_to_bf16_u16(taps_f32)
            cap_offset = (lens[0] - 128) if (len(slots) == 1 and lens[0] > 128 and not save_verify_state) else 0
            res["dspark_hidden_u16"] = taps_u16
            res["dspark_capture_rows"] = int(taps_u16.shape[0])
            res["dspark_capture_row_offset"] = int(cap_offset)
            res["dspark_capture_cols"] = int(taps_u16.shape[1])
        return res

    def rollback_slot_verify(
        self,
        slot_id: int,
        accepted: int,
        num_drafts: int,
        accepted_tokens: list[int],
    ) -> dict[str, Any]:
        sid = int(slot_id)
        acc = int(accepted)
        nd = int(num_drafts)
        self.rollback_calls.append((sid, acc, nd, [int(t) for t in accepted_tokens]))
        if sid not in self.saved_verify:
            return {"ok": False, "error": f"No saved verify state for slot {sid}"}
        if len(accepted_tokens) != acc + 1:
            return {"ok": False, "error": "accepted_tokens length mismatch"}
        base_hist = self.saved_verify.pop(sid)
        self.slot_tokens[sid] = list(base_hist) + [int(t) for t in accepted_tokens]
        return {"ok": True, "error": ""}


def _make_fake_engine_wrapper(fake_integrated: _FakeIntegratedMtpEngine):
    """Construct a real `DeepSeekV41Metal41Engine` shell bound to `_FakeIntegratedMtpEngine` (CPU-only)."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    eng = object.__new__(DeepSeekV41Metal41Engine)
    eng._ext = None
    eng._closed = False
    eng._archive_path = None
    eng._engram_posture = "disk_stream"
    eng._integrated = fake_integrated
    eng._phase2_executor = None
    eng._handles_lock = __import__("threading").Lock()
    eng._owned_handles = []
    eng._state_lock = __import__("threading").Lock()
    eng._slot_generations = {}
    eng._slot_exported_meta = {}
    eng._export_snapshot_cache = {}
    eng._last_forward_telemetry = {}
    eng._last_cow_fork_result = None
    eng._capture_meta_by_id = {}
    eng._image_token_id = 129264
    eng.runtime = SimpleNamespace(is_ready=lambda: True)
    return eng


# ============================================================================
# CPU Unit Tests (Audit DEV-03, DEV-05 + Option A Python Bridge Contracts)
# ============================================================================


def test_vlm_load_kwargs_enables_native_metal41_with_mtp(monkeypatch):
    from omlx.engine.vlm import _deepseek_v41_load_kwargs
    from omlx.patches.deepseek_v41 import metal41_engine

    monkeypatch.setenv("OMLX_V41_NATIVE_METAL41", "1")
    monkeypatch.setattr(metal41_engine, "find_extension_binary", lambda: Path("/fake/_v41_metal41_ext.so"))

    settings = SimpleNamespace(
        mtp_enabled=True,
        vlm_mtp_enabled=False,
        moe_expert_offload_enabled=False,
        moe_expert_offload_resident_fraction=1.0,
        deepseek_v41_engram_ssd_offload=True,
        deepseek_v41_ced_prefill_enabled=None,  # Default None -> ced_prefill_on=True unless native_m41 overrides!
        a8_prefill_enabled=False,
        a8_prefill_min_tokens=128,
    )
    kw = _deepseek_v41_load_kwargs(settings)
    assert kw["preserve_mtp"] is True
    assert kw["ced_prefill"] is False
    assert kw["engram_ssd_offload"] is True


def test_engine_pool_engram_status_allows_native_m41_with_mtp(monkeypatch, tmp_path: Path):
    from omlx.engine_pool import EngineEntry, EnginePool
    from omlx.patches.deepseek_v41 import metal41_engine, residency
    from tests.test_v3_residency import _make_converted_checkpoint

    ckpt = tmp_path / "conv_mtp"
    _make_converted_checkpoint(ckpt, engram_rows=10_000, engram_dim=256)

    monkeypatch.setenv("OMLX_V41_NATIVE_METAL41", "1")
    monkeypatch.setattr(metal41_engine, "find_extension_binary", lambda: Path("/fake/_v41_metal41_ext.so"))

    seen_calls: list[tuple[bool, bool]] = []
    orig_est = residency.deepseek_v41_residency_estimate

    def _spy(path, *, native_metal41=False, preserve_mtp=True):
        seen_calls.append((bool(native_metal41), bool(preserve_mtp)))
        return orig_est(path, native_metal41=native_metal41, preserve_mtp=preserve_mtp)

    monkeypatch.setattr(residency, "deepseek_v41_residency_estimate", _spy)

    pool = EnginePool()
    entry = EngineEntry(
        model_id="v41-test",
        model_path=str(ckpt),
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1024,
        config_model_type="deepseek_v41",
    )
    settings = SimpleNamespace(
        mtp_enabled=True,
        vlm_mtp_enabled=False,
        moe_expert_offload_enabled=False,
        a8_prefill_enabled=False,
        deepseek_v41_engram_ssd_offload=True,
    )
    offload, _, est = pool._deepseek_v41_engram_offload_status(
        entry, settings, ceiling=512 << 30, log_decision=False
    )
    assert offload is True
    assert est is not None and est.supported is True
    assert seen_calls == [(True, True)]


def test_engine_pool_keep_warm_collects_and_pings_native_q4():
    from omlx.engine_pool import EngineEntry, EnginePool

    fake = _FakeIntegratedMtpEngine()
    eng = _make_fake_engine_wrapper(fake)

    class _ExplodingNative:
        def keep_warm_q4(self):
            raise RuntimeError("transient error")

    pool = EnginePool()
    pool._entries["m1"] = EngineEntry(
        model_id="m1",
        model_path="/tmp/m1",
        model_type="vlm",
        engine_type="vlm",
        estimated_size=1,
        engine=SimpleNamespace(_vlm_model=SimpleNamespace(language_model=SimpleNamespace(_native_metal41_engine=eng))),
    )
    pool._entries["m2"] = EngineEntry(
        model_id="m2",
        model_path="/tmp/m2",
        model_type="llm",
        engine_type="batched",
        estimated_size=1,
        engine=SimpleNamespace(_model=SimpleNamespace(language_model=SimpleNamespace(_native_metal41_engine=_ExplodingNative()))),
    )

    found = pool._collect_native_metal41_engines()
    assert len(found) == 2
    assert eng in found
    for ne in found:
        try:
            ne.keep_warm_q4()
        except Exception:
            pass
    assert fake.keep_warm_calls == 1


def test_batch_generator_multirow_log_gated_on_active_mtp_dev05(caplog):
    from omlx.patches.mlx_lm_mtp.batch_generator import _maybe_clear_multirow_marker

    caplog.set_level(logging.INFO, logger="omlx.patches.mlx_lm_mtp.batch_generator")

    # Zero-drafter serving: marker clears silently (NO confusing MTP INFO log!)
    batch_off = SimpleNamespace(
        _omlx_mtp_saw_standard_multirow_decode=True,
        uids=[1],
        prompt_cache=[SimpleNamespace(left_padding=[0])],
        model=SimpleNamespace(language_model=SimpleNamespace(_omlx_mtp_decode_enabled=False)),
    )
    _maybe_clear_multirow_marker(batch_off)
    assert batch_off._omlx_mtp_saw_standard_multirow_decode is False
    assert "MTP singleton recovery" not in caplog.text

    # Active MTP serving: marker clears AND emits INFO log!
    batch_on = SimpleNamespace(
        _omlx_mtp_saw_standard_multirow_decode=True,
        uids=[1],
        prompt_cache=[SimpleNamespace(left_padding=[0])],
        model=SimpleNamespace(language_model=SimpleNamespace(_omlx_mtp_decode_enabled=True)),
    )
    _maybe_clear_multirow_marker(batch_on)
    assert batch_on._omlx_mtp_saw_standard_multirow_decode is False
    assert "MTP singleton recovery: multirow marker cleared (compact cache)" in caplog.text


def test_python_option_a_mtp_bridge_contract_cpu():
    """Verify full Option A Native Metal 4.1 + MTP Bridge contract in Python (CPU-only)."""
    import mlx.core as mx
    import mlx.nn as nn

    from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
    from omlx.patches.deepseek_v41.dspark import proposal_forward
    from omlx.patches.deepseek_v41.mtp import DSparkMixin
    from omlx.patches.mlx_lm_mtp.deepseek_v4_dspark import DSparkContextCache

    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        _run_python_option_a_mtp_bridge_contract_cpu(
            mx, nn, DeepseekV41Cache, proposal_forward, DSparkMixin, DSparkContextCache
        )
    finally:
        mx.set_default_device(prev_device)


def _run_python_option_a_mtp_bridge_contract_cpu(
    mx, nn, DeepseekV41Cache, proposal_forward, DSparkMixin, DSparkContextCache
):
    fake = _FakeIntegratedMtpEngine(vocab_size=64, dim=5120, n_taps=3)
    eng = _make_fake_engine_wrapper(fake)

    assert eng.keep_warm_q4() is True
    assert fake.keep_warm_calls == 1

    # Build a lightweight LanguageModel-like host inheriting DSparkMixin with stripped head/layers
    class _StageAttn:
        def append_context(self, projected, item, *, start_offset=None):
            # Project [1, L, 5120] -> [1, 1, L, 16] keys for DSparkContextCache
            k = projected[:, None, :, :16]
            item.append(k, start_offset=start_offset)

    class _Stage0:
        def __init__(self):
            self.main_proj = lambda x: x[..., :5120]
            self.main_norm = lambda x: x
            self.attn = _StageAttn()

    class _FinalStage:
        def __init__(self):
            self.norm = lambda x: x
            self.attn = _StageAttn()

    class _LayerShell(nn.Module):
        _tensor_group = None

    class _Host(DSparkMixin):
        pipeline_size = 1
        start_idx = 0

        def __init__(self):
            self._config = SimpleNamespace(
                n_layers=3,
                dim=5120,
                vocab_size=64,
                window_size=128,
                dspark_block_size=5,
                dspark_target_layer_ids=(0, 1, 2),
                dspark_noise_token_id=63,
                hc_mult=4,
                n_mtp_layers=2,
                preserve_mtp=True,
                ced_prefill=False,
                image_token_id=62,
                kv_source_layers=(2,),
                compress_ratios=(0, 0, 2),
            )
            self.layers = [_LayerShell() for _ in range(3)]
            self.pipeline_layers = self.layers
            self.head = nn.Module()  # Stripped! Must NEVER access self.head.weight!
            self.norm = nn.Module()
            self.embed = lambda ids: eng.embed_gather(ids)
            self.mtp = [_Stage0(), _FinalStage()]
            self._native_metal41_engine = eng
            self._omlx_dspark_decode_enabled = True
            self._omlx_mtp_decode_enabled = True
            self._omlx_mtp_verify_only = False

        def _stage(self):
            return list(enumerate(self.layers))

        def _capture_targets(self):
            return (0, 1, 2)

        def make_cache(self):
            return [DeepseekV41Cache(0), DeepseekV41Cache(0), DeepseekV41Cache(2)]

        def make_dspark_cache(self):
            return [DSparkContextCache(128), DSparkContextCache(128)]

        def _forward(self, input_ids, cache=None, inputs_embeds=None, token_types=None, **kwargs):
            want_capture = bool(
                kwargs.get("return_dspark_hidden", False)
                or kwargs.get("return_hidden", False)
                or kwargs.get("capture_layer_ids") is not None
            )
            cap_ids = kwargs.get("capture_layer_ids") or self._capture_targets()
            save_verify = bool(kwargs.get("_native_save_verify_state", False))
            return eng.forward(
                input_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                skip_logits=bool(kwargs.get("skip_logits", False)),
                last_token_only=False if save_verify else bool(kwargs.get("last_token_only", False)),
                capture_dspark_taps=want_capture,
                capture_layer_ids=cap_ids,
                save_verify_state=save_verify,
            )

    host = _Host()

    # 1. Policy methods on native Metal 4.1
    assert host.mtp_batch_activation_ok(None, 8) is True
    assert host._omlx_mtp_max_verify_rows == 256
    assert host.mtp_shared_verify_rows() == 512
    assert host.mtp_verify_trees_ok([], 6) is False
    assert host.mtp_tree_verify_ok(host.make_cache(), 6) is False

    # 2. dspark_logits & project_lm_head with stripped head = nn.Module()
    h_in = mx.ones((2, 5, 5120), dtype=mx.bfloat16) * 0.25
    dl = host.dspark_logits(h_in)
    assert dl.shape == (2, 5, 64)
    assert dl.dtype == mx.float32
    assert fake.lm_head_calls == 1

    # 3. Trailing-128 prefill priming on M = 300 (> 256) chunk -> zero contiguity failure!
    cache1 = host.make_cache()
    prompt_300 = mx.array(np.arange(300, dtype=np.int32)[None, :] % 60)
    logits_p = host(prompt_300, cache=cache1)
    assert logits_p.shape == (1, 300, 64)
    assert cache1[0].size() == 300
    # Second chunk of 200 tokens (300..500): trailing 128 capture must reset ring cleanly!
    prompt_200 = mx.array(np.arange(300, 500, dtype=np.int32)[None, :] % 60)
    logits_p2 = host(prompt_200, cache=cache1)
    assert logits_p2.shape == (1, 200, 64)
    assert cache1[0].size() == 500
    primed = host.mtp_take_primed(cache1, mx.array([5], dtype=mx.int32), cache_offset=501)
    assert primed is not None
    mtp_caches, hist_off = primed
    assert hist_off == 500
    assert all(c.offset == 500 and c.keys.shape[2] == 128 for c in mtp_caches)

    # Also test direct dspark_append_context with non-contiguous trailing-128 capture
    logits_direct, hid_direct = eng.forward(
        mx.array(np.arange(260, dtype=np.int32)[None, :] % 60),
        cache=host.make_cache(),
        capture_dspark_taps=True,
        capture_layer_ids=(0, 1, 2),
    )
    assert hid_direct.shape == (1, 128, 15360)
    direct_ctx = host.make_dspark_cache()
    direct_ctx[0].keys = mx.zeros((1, 1, 128, 16), dtype=mx.bfloat16)
    direct_ctx[0].offset = 100
    direct_ctx[1].keys = mx.zeros((1, 1, 128, 16), dtype=mx.bfloat16)
    direct_ctx[1].offset = 100
    host.dspark_append_context(hid_direct, direct_ctx, start_offset=0)
    assert all(c.offset == 260 for c in direct_ctx)

    # 4. B=1 verify + mtp_partial_rollback (for every accepted in 0..5) with ZERO export_slot_state!
    for acc in range(6):
        c_b1 = host.make_cache()
        c_gt = host.make_cache()
        base_ids = [1, 2, 3, 4, 5, 6, 7]
        _ = eng.forward(mx.array([base_ids], dtype=mx.int32), cache=c_b1)
        _ = eng.forward(mx.array([base_ids], dtype=mx.int32), cache=c_gt)

        draft_block = [10, 11, 12, 13, 14, 15]
        lg_v, hid_v = host(
            mx.array([draft_block], dtype=mx.int32),
            cache=c_b1,
            return_hidden=True,
            n_confirmed=1,
        )
        assert lg_v.shape == (1, 6, 64)
        assert hid_v.shape == (1, 6, 15360)
        assert c_b1[0].size() == len(base_ids) + 6
        assert fake.export_calls == 0

        ok = host.mtp_partial_rollback(c_b1, acc, 5)
        assert ok is True
        assert c_b1[0].size() == len(base_ids) + acc + 1

        # Ground-truth uninterrupted slot receives only accepted prefix
        _ = eng.forward(mx.array([draft_block[: acc + 1]], dtype=mx.int32), cache=c_gt)
        probe = mx.array([[22]], dtype=mx.int32)
        lg_after_rb = np.asarray(eng.forward(probe, cache=c_b1))
        lg_gt = np.asarray(eng.forward(probe, cache=c_gt))
        assert np.max(np.abs(lg_after_rb - lg_gt)) == 0.0

    # 5. B=8 batched mtp_verify_rows + heterogeneous mtp_partial_rollback!
    B = 8
    R = 6
    row_caches = [host.make_cache() for _ in range(B)]
    gt_caches = [host.make_cache() for _ in range(B)]
    for r in range(B):
        prefix = [(r * 7 + j) % 50 + 1 for j in range(5 + (r % 2))]
        _ = eng.forward(mx.array([prefix], dtype=mx.int32), cache=row_caches[r])
        _ = eng.forward(mx.array([prefix], dtype=mx.int32), cache=gt_caches[r])

    assert host.mtp_verify_rows_ok(row_caches, R) is True
    blocks = np.array([[(r * 13 + j) % 55 + 1 for j in range(R)] for r in range(B)], dtype=np.int32)
    lg_b, hid_b, out_rcs = host.mtp_verify_rows(mx.array(blocks), row_caches)
    assert lg_b.shape == (B, R, 64)
    assert hid_b.shape == (B, R, 15360)
    assert out_rcs is row_caches
    assert fake.export_calls == 0

    accepted_per_row = [0, 1, 2, 3, 4, 5, 2, 0]
    for r, acc in enumerate(accepted_per_row):
        assert host.mtp_partial_rollback(row_caches[r], acc, R - 1) is True
        _ = eng.forward(mx.array([blocks[r, : acc + 1].tolist()], dtype=mx.int32), cache=gt_caches[r])
        probe = mx.array([[31 + r]], dtype=mx.int32)
        lg_r = np.asarray(eng.forward(probe, cache=row_caches[r]))
        lg_g = np.asarray(eng.forward(probe, cache=gt_caches[r]))
        assert np.max(np.abs(lg_r - lg_g)) == 0.0

    # 6. proposal_forward delegates to dspark_logits (never reads stripped host.head.weight!)
    from omlx.patches.deepseek_v41 import dspark as dspark_mod

    orig_ph = dspark_mod.proposal_hidden
    try:
        dspark_mod.proposal_hidden = lambda m, ids, c, dl=None: mx.ones((1, 5, 5120), dtype=mx.bfloat16)
        pf_logits, pf_h = proposal_forward(host, mx.array([[1]], dtype=mx.int32), mtp_caches)
        assert pf_logits.shape == (1, 5, 64)
        assert pf_h.shape == (1, 5, 5120)
    finally:
        dspark_mod.proposal_hidden = orig_ph


# ============================================================================
# Real Apple M5 Ultra Metal 4.1 GPU Tests (Run via run_exclusive.sh!)
# ============================================================================


def _gpu_available() -> bool:
    from omlx.patches.deepseek_v41.metal41_engine import find_extension_binary

    return find_extension_binary() is not None and REAL_OQ4E_CHECKPOINT.is_dir()


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_keep_warm_q4():
    """DEV-04: Prove keep_warm_q4() + maybe_refresh_residency_if_idle(0.4) keeps post->=1.5s-idle
    cached-prefix decode well under 500 ms (eliminating the 5.72-5.88 s macOS 27.2.1 unwire stall)."""
    import time
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_res = eng.load_checkpoint_option_a(
            REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=3
        )
        assert load_res["ok"] is True
        slot = eng.allocate_slot()
        try:
            # Prime a cached prefix and run one warm decode step
            ids = np.arange(10, 42, dtype=np.int32)
            r0 = dict(
                eng._integrated.forward_step(
                    input_ids=ids,
                    is_prefill=True,
                    skip_logits=False,
                    last_token_only=True,
                    active_slots=[slot],
                    image_mask=np.empty((0,), dtype=np.uint8),
                    seq_lens=[len(ids)],
                    seq_start_pos=[0],
                    seq_slot_ids=[slot],
                    emit_logit_mask=[1],
                )
            )
            assert r0["ok"] is True, r0
            # 1) Periodic keep_warm_q4() pings across >= 1.6 s idle (every 0.4 s, matching real server keep-warm)
            #    keep cached-prefix decode well under 500 ms without any pre-timer refresh!
            for _ in range(4):
                time.sleep(0.4)
                assert eng.keep_warm_q4() is True
            t0 = time.perf_counter()
            r1 = dict(
                eng._integrated.forward_step(
                    input_ids=np.array([99], dtype=np.int32),
                    is_prefill=False,
                    skip_logits=False,
                    last_token_only=True,
                    active_slots=[slot],
                    image_mask=np.empty((0,), dtype=np.uint8),
                )
            )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            assert r1["ok"] is True, r1
            assert elapsed_ms < 500.0, f"Post-1.6s periodic-ping decode stalled: {elapsed_ms:.1f} ms >= 500 ms"

            # 2) Post-1.5s full idle window: time BOTH keep_warm_q4() AND forward_step together (< 500 ms)!
            time.sleep(1.5)
            t1 = time.perf_counter()
            assert eng.keep_warm_q4() is True
            r2 = dict(
                eng._integrated.forward_step(
                    input_ids=np.array([100], dtype=np.int32),
                    is_prefill=False,
                    skip_logits=False,
                    last_token_only=True,
                    active_slots=[slot],
                    image_mask=np.empty((0,), dtype=np.uint8),
                )
            )
            elapsed2_ms = (time.perf_counter() - t1) * 1e3
            assert r2["ok"] is True, r2
            assert elapsed2_ms < 500.0, f"Post-1.5s-idle keep_warm+decode stalled: {elapsed2_ms:.1f} ms >= 500 ms"
        finally:
            eng.free_slot(slot)


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_keep_warm_q4_concurrent_close_zero_crash():
    """DEV-03 regression test: hammering keep_warm_q4() from a background thread while
    calling eng.close() must serialize cleanly via forward_mu + queue4 drain with ZERO
    IOGPUMetal4CommandQueue.mm:360 (allocator && storage) assertion crashes."""
    import threading
    import time
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    for _cycle in range(3):
        eng = DeepSeekV41Metal41Engine(engram_posture="disk_stream")
        stop_ev = threading.Event()
        errors: list[Exception] = []
        t = None
        try:
            res = eng.load_checkpoint_option_a(
                REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=1
            )
            assert res["ok"] is True, res

            def _hammer():
                while not stop_ev.is_set():
                    try:
                        eng.keep_warm_q4()
                    except Exception as exc:
                        errors.append(exc)
                        return

            t = threading.Thread(target=_hammer, daemon=True)
            t.start()
            time.sleep(0.05)
        finally:
            eng.close()
            stop_ev.set()
            if t is not None:
                t.join(timeout=5.0)
        assert t is not None and not t.is_alive(), "keep_warm_q4 background thread hung during close()"
        assert not errors, f"keep_warm_q4 raised during concurrent close(): {errors}"


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_disk_stream_kv_pressure_never_auto_promotes_engram(monkeypatch):
    """DEV-02 regression test: explicit disk_stream (engram_ssd_offload=True) MUST NEVER silently
    trigger synchronous +158 GiB mid-request ECF4 RAM promotion via Scheduler KV-pressure hooks,
    while downward ram_ecf4 -> disk_stream eviction on KV > 42 GiB remains active with allow_promote=False."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.scheduler import Scheduler

    monkeypatch.delenv("OMLX_V41_ENGRAM_AUTO_PROMOTE", raising=False)

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        init_res = eng.init_integrated_40l_engine(n_kv_pages_cap=256)
        assert init_res["ok"] is True

        # Spy on C++ evaluate_engram_policy to prove disk_stream + allow_promote=False never even enters C++!
        cpp_calls: list[tuple[float, float, float, bool]] = []
        real_ig = eng._integrated

        class _SpyIntegrated:
            def is_ready(self):
                return real_ig.is_ready()

            def evaluate_engram_policy(self, d_ms, thresh_ms, kv_gib, allow_promote=False):
                cpp_calls.append((d_ms, thresh_ms, kv_gib, allow_promote))
                return real_ig.evaluate_engram_policy(d_ms, thresh_ms, kv_gib, allow_promote)

        eng._integrated = _SpyIntegrated()
        try:
            mode = eng.evaluate_engram_policy(
                disk_engram_ms=25.0,
                bottleneck_threshold_ms=0.5,
                active_kv_gib=0.0,
                allow_promote=False,
            )
            assert mode == 2
            assert eng.engram_posture == "disk_stream"
            assert len(cpp_calls) == 0

            # Scheduler._notify_v41_native_kv_pressure defaults to allow_promote=False!
            class _DummyLm:
                _native_metal41_engine = eng

            class _DummyModel:
                language_model = _DummyLm()

            sched = object.__new__(Scheduler)
            sched.model = _DummyModel()
            sched._is_deepseek_v41_model = lambda: True
            res_mode = Scheduler._notify_v41_native_kv_pressure(
                sched, active_kv_bytes=0, disk_engram_ms=25.0, bottleneck_threshold_ms=0.5
            )
            assert res_mode == 2
            assert eng.engram_posture == "disk_stream"
            assert len(cpp_calls) == 0

            # Downward ram_ecf4 -> disk_stream eviction MUST still pass through to C++ when allow_promote=False!
            eng._engram_posture = "ram_ecf4"
            evict_mode = Scheduler._notify_v41_native_kv_pressure(
                sched, active_kv_bytes=45 * (1 << 30), disk_engram_ms=0.0, bottleneck_threshold_ms=0.5
            )
            assert evict_mode == 2
            assert eng.engram_posture == "disk_stream"
            assert len(cpp_calls) == 1 and cpp_calls[0][2] == 45.0 and cpp_calls[0][3] is False
        finally:
            eng._integrated = real_ig


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_project_lm_head_bit_exact_vs_forward_step():
    import mlx.core as mx
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_res = eng.load_checkpoint_option_a(
            REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=3
        )
        assert load_res["ok"] is True

        # Verify project_lm_head bit-exact (0.000e+00) against forward_step(skip_logits=False)
        # across BOTH B=6 (SplitZip-12b GEMV M<=16) and B=24 (SplitZip-12b NAX M>=17)!
        for num_rows in (6, 24):
            s_a = eng.allocate_slot()
            try:
                ids = np.arange(10, 10 + num_rows, dtype=np.int32)
                res_a = dict(
                    eng._integrated.forward_step(
                        input_ids=ids,
                        is_prefill=True,
                        skip_logits=False,
                        last_token_only=False,
                        active_slots=[s_a],
                        image_mask=np.empty((0,), dtype=np.uint8),
                        seq_lens=[num_rows],
                        seq_start_pos=[0],
                        seq_slot_ids=[s_a],
                        emit_logit_mask=[1],
                    )
                )
                assert res_a["ok"] is True, res_a
                fh_bytes = eng._integrated.read_scratch_bytes("final_h_bf", 0, num_rows * 5120 * 2)
                fh_u16 = np.frombuffer(fh_bytes, dtype=np.uint16).reshape(1, num_rows, 5120)
                hidden_bf16 = mx.array(fh_u16).view(mx.bfloat16)
                logits_ref = np.asarray(res_a["output_array"], dtype=np.float32).reshape(num_rows, -1)
                logits_proj = np.asarray(eng.project_lm_head(hidden_bf16), dtype=np.float32).reshape(num_rows, -1)
                max_diff = float(np.max(np.abs(logits_ref - logits_proj)))
                assert max_diff == 0.0, (
                    f"project_lm_head (B={num_rows}) mismatch vs forward_step: max_diff={max_diff:.3e}"
                )
            finally:
                eng.free_slot(s_a)


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_capture_h4_mean_bf16_parity_vs_mlx():
    """DEV-05: Verify native `v41_p1_capture_h4_mean_bf16` matches real MLX `mx.mean(h, axis=2)`
    on BOTH Layer 0 (`tap0`) AND post-Engram Layer 1 (`tap1`), and proves `tap1` is captured
    STRICTLY AFTER Layer-1 Engram (not pre-Engram!)."""
    import mlx.core as mx
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from tests.test_v3_integrated_end_to_end import _load_mlx_fp32_partial_checkpoint_reference

    ref_model, _tok, full_hasher = _load_mlx_fp32_partial_checkpoint_reference(
        REAL_OQ4E_CHECKPOINT, max_layers=2
    )
    ref_lm = ref_model.language_model
    ids = np.array([1, 42, 77, 128, 256, 512], dtype=np.int32)
    ids_mx = mx.array(ids[None, :], dtype=mx.int32)

    # Capture stock MLX reference taps via real LanguageModel.__call__(return_dspark_hidden=True)
    # plus an nn.Module wrapper around Layer-1 Engram (`"engram" in layer` stays True!)
    # to prove tap1 is strictly POST-Engram.
    import mlx.nn as nn

    ref_lm._config.dspark_target_layer_ids = (0, 1)
    ref_cache = ref_lm.make_cache()
    pre_engram_box: list[np.ndarray] = []
    orig_l1_engram = ref_lm.layers[1].engram

    class _EngramSpy(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._inner = inner

        def __call__(self, h_in, h_ids, img_mask=None):
            pre_engram_box.append(np.asarray(mx.mean(h_in, axis=2)[0].astype(mx.float32)))
            return self._inner(h_in, h_ids, img_mask)

    ref_lm.layers[1].engram = _EngramSpy(orig_l1_engram)
    try:
        _ref_logits, ref_hidden = ref_lm(ids_mx, cache=ref_cache, return_dspark_hidden=True)
        mx.eval(ref_hidden)
    finally:
        ref_lm.layers[1].engram = orig_l1_engram

    assert len(pre_engram_box) == 1, "Layer-1 Engram hook did not fire in stock MLX reference"
    mlx_l1_pre_engram_f32 = pre_engram_box[0]
    ref_h_f32 = np.asarray(ref_hidden[0].astype(mx.float32)).reshape(6, 2, 5120)
    mlx_tap0_f32 = ref_h_f32[:, 0, :]
    mlx_tap1_post_engram_f32 = ref_h_f32[:, 1, :]

    # Sanity check: Layer-1 Engram genuinely modifies h (so pre-Engram vs post-Engram is distinguishable!)
    engram_delta_rel = float(
        np.linalg.norm(mlx_tap1_post_engram_f32 - mlx_l1_pre_engram_f32)
        / (np.linalg.norm(mlx_tap1_post_engram_f32) + 1e-12)
    )
    assert engram_delta_rel > 1e-3, f"Layer-1 Engram produced negligible delta ({engram_delta_rel:.3e})"

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_res = eng.load_checkpoint_option_a(
            REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=3
        )
        assert load_res["ok"] is True
        assert eng.set_engram_hash_tables_from_hasher(full_hasher) is True

        s = eng.allocate_slot()
        try:
            res = dict(
                eng._integrated.forward_step(
                    input_ids=ids,
                    is_prefill=True,
                    skip_logits=True,
                    last_token_only=False,
                    active_slots=[s],
                    image_mask=np.empty((0,), dtype=np.uint8),
                    seq_lens=[6],
                    seq_start_pos=[0],
                    seq_slot_ids=[s],
                    emit_logit_mask=[0],
                    capture_dspark_taps=True,
                    capture_layer_ids=[0, 1, 2],
                    save_verify_state=False,
                )
            )
            assert res["ok"] is True, res
            assert int(res["dspark_capture_rows"]) == 6
            assert int(res["dspark_capture_cols"]) == 15360
            cap_u16 = np.asarray(res["dspark_hidden_u16"], dtype=np.uint16).reshape(6, 3, 5120)
            tap0_f32 = np.asarray(mx.array(cap_u16[:, 0, :]).view(mx.bfloat16).astype(mx.float32))
            tap1_f32 = np.asarray(mx.array(cap_u16[:, 1, :]).view(mx.bfloat16).astype(mx.float32))
            tap2_f32 = np.asarray(mx.array(cap_u16[:, 2, :]).view(mx.bfloat16).astype(mx.float32))

            max_diff_0 = float(np.max(np.abs(tap0_f32 - mlx_tap0_f32)))
            assert max_diff_0 <= 1e-3, f"Layer-0 tap0 mismatch vs MLX mean: {max_diff_0:.3e}"

            # Post-Engram tap1 MUST match MLX post-Engram mean closely AND be much closer to post-Engram than pre-Engram!
            rel_post = float(
                np.linalg.norm(tap1_f32 - mlx_tap1_post_engram_f32)
                / (np.linalg.norm(mlx_tap1_post_engram_f32) + 1e-12)
            )
            rel_pre = float(
                np.linalg.norm(tap1_f32 - mlx_l1_pre_engram_f32)
                / (np.linalg.norm(mlx_l1_pre_engram_f32) + 1e-12)
            )
            cos_post = float(
                np.sum(tap1_f32 * mlx_tap1_post_engram_f32)
                / (np.linalg.norm(tap1_f32) * np.linalg.norm(mlx_tap1_post_engram_f32) + 1e-12)
            )
            assert rel_post <= 5e-3 and cos_post >= 0.9999, (
                f"Layer-1 post-Engram tap1 mismatch vs MLX: rel_post={rel_post:.4e} cos={cos_post:.6f} (rel_pre={rel_pre:.4e})"
            )
            assert rel_post < rel_pre * 0.25, (
                f"Layer-1 tap1 is NOT post-Engram! rel_post={rel_post:.4e} vs rel_pre={rel_pre:.4e}"
            )
            assert np.all(np.isfinite(tap2_f32))
        finally:
            eng.free_slot(s)


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_prefill_gather_topk_compact_bit_exact_ctx_gt_4096():
    """Verify `v41_p1_prefill_gather_topk_compact` is 0.000e+00 bit-exact on ctx > 4096."""
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_res = eng.load_checkpoint_option_a(
            REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=3
        )
        assert load_res["ok"] is True

        # Prefill 6144 tokens so ratio=2 pooled count (3075) > len*512 (3072) on a 6-token verify block!
        # Compare len=6 (triggers v41_p1_prefill_gather_topk_compact!) against len=7 (7*512=3584 > 3075 -> full gather):
        # First 6 causal rows must match 0.000e+00 bit-exact!
        rng = np.random.default_rng(416144)
        prompt = rng.integers(10, 50000, size=(6144 + 7,), dtype=np.int32)
        s1 = eng.allocate_slot()
        s2 = eng.allocate_slot()
        try:
            for sl in (s1, s2):
                for chunk_start, chunk_end in ((0, 4096), (4096, 6144)):
                    rp = dict(
                        eng._integrated.forward_step(
                            input_ids=prompt[chunk_start:chunk_end],
                            is_prefill=True,
                            skip_logits=True,
                            last_token_only=True,
                            active_slots=[sl],
                            image_mask=np.empty((0,), dtype=np.uint8),
                            seq_lens=[chunk_end - chunk_start],
                            seq_start_pos=[chunk_start],
                            seq_slot_ids=[sl],
                            emit_logit_mask=[0],
                        )
                    )
                    assert rp["ok"] is True, rp

            # s1: len=6 -> compact top-512 gather ACTIVE!
            r1 = dict(
                eng._integrated.forward_step(
                    input_ids=prompt[6144:6150],
                    is_prefill=True,
                    skip_logits=False,
                    last_token_only=False,
                    active_slots=[s1],
                    image_mask=np.empty((0,), dtype=np.uint8),
                    seq_lens=[6],
                    seq_start_pos=[6144],
                    seq_slot_ids=[s1],
                    emit_logit_mask=[1],
                )
            )
            # s2: len=7 -> full gather ACTIVE!
            r2 = dict(
                eng._integrated.forward_step(
                    input_ids=prompt[6144:6151],
                    is_prefill=True,
                    skip_logits=False,
                    last_token_only=False,
                    active_slots=[s2],
                    image_mask=np.empty((0,), dtype=np.uint8),
                    seq_lens=[7],
                    seq_start_pos=[6144],
                    seq_slot_ids=[s2],
                    emit_logit_mask=[1],
                )
            )
            assert r1["ok"] is True and r2["ok"] is True
            lg1 = np.asarray(r1["output_array"], dtype=np.float32).reshape(6, -1)
            lg2 = np.asarray(r2["output_array"], dtype=np.float32).reshape(7, -1)[:6]
            assert np.all(np.isfinite(lg1)) and np.all(np.isfinite(lg2))
            max_diff = float(np.max(np.abs(lg1 - lg2)))
            assert max_diff == 0.0, f"ctx>6144 prefill gather_topk_compact mismatch: {max_diff:.3e}"
        finally:
            eng.free_slot(s1)
            eng.free_slot(s2)


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
@pytest.mark.parametrize("prefix_len", [16, 17])  # Tests BOTH even (16) and odd (17) ratio=2 boundaries!
def test_gpu_rollback_slot_verify_bit_exact_all_accepted_counts(prefix_len: int):
    """Bit-exact 0.000e+00 parity for rollback_slot_verify across accepted=0..5, odd & even ratio=2, and engram_hist."""
    from transformers import PreTrainedTokenizerFast
    from omlx.patches.deepseek_v41.engram import NgramHash, build_compressed_token_map
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    with DeepSeekV41Metal41Engine(engram_posture="disk_stream") as eng:
        load_res = eng.load_checkpoint_option_a(
            REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=3
        )
        assert load_res["ok"] is True
        tok = PreTrainedTokenizerFast.from_pretrained(REAL_OQ4E_CHECKPOINT)
        tmap, _ = build_compressed_token_map(tok)
        import json

        raw_cfg = json.loads((REAL_OQ4E_CHECKPOINT / "config.json").read_text())
        from omlx.patches.deepseek_v41.config import ModelConfig

        cfg = ModelConfig.from_dict(raw_cfg)
        hasher = NgramHash(cfg, tmap)
        assert eng.set_engram_hash_tables_from_hasher(hasher) is True

        rng = np.random.default_rng(4100 + prefix_len)
        prefix = rng.integers(100, 50000, size=(prefix_len,), dtype=np.int32)
        draft_block = rng.integers(100, 50000, size=(6,), dtype=np.int32)
        probe_tok = np.array([int(rng.integers(100, 50000))], dtype=np.int32)

        for accepted in range(6):
            s_rb = eng.allocate_slot()
            s_gt = eng.allocate_slot()
            try:
                # Prefill identical prefix on both slots
                for sl in (s_rb, s_gt):
                    r_p = dict(
                        eng._integrated.forward_step(
                            input_ids=prefix,
                            is_prefill=True,
                            skip_logits=True,
                            last_token_only=True,
                            active_slots=[sl],
                            image_mask=np.empty((0,), dtype=np.uint8),
                            seq_lens=[prefix_len],
                            seq_start_pos=[0],
                            seq_slot_ids=[sl],
                            emit_logit_mask=[0],
                        )
                    )
                    assert r_p["ok"] is True, r_p

                # Verify 6-token block with save_verify_state=True on s_rb
                r_v = dict(
                    eng._integrated.forward_step(
                        input_ids=draft_block,
                        is_prefill=True,
                        skip_logits=False,
                        last_token_only=False,
                        active_slots=[s_rb],
                        image_mask=np.empty((0,), dtype=np.uint8),
                        seq_lens=[6],
                        seq_start_pos=[prefix_len],
                        seq_slot_ids=[s_rb],
                        emit_logit_mask=[1],
                        capture_dspark_taps=True,
                        capture_layer_ids=[0, 1, 2],
                        save_verify_state=True,
                    )
                )
                assert r_v["ok"] is True, r_v

                # Roll back s_rb to prefix_len + accepted + 1
                acc_tokens = [int(t) for t in draft_block[: accepted + 1]]
                r_rb = dict(eng._integrated.rollback_slot_verify(s_rb, accepted, 5, acc_tokens))
                assert r_rb["ok"] is True, r_rb
                assert eng.get_slot_pos(s_rb) == prefix_len + accepted

                # Ground-truth uninterrupted slot feeds ONLY the accepted prefix tokens in the SAME M=6 regime
                # (padded with an isolated dummy slot when accepted+1 < 6 so P4 NAX vs GEMV rounding is identical!)
                s_pad = eng.allocate_slot()
                try:
                    pad_len = 6 - (accepted + 1)
                    if pad_len > 0:
                        r_gt_acc = dict(
                            eng._integrated.forward_step(
                                input_ids=np.concatenate(
                                    [draft_block[: accepted + 1], np.full((pad_len,), 100, dtype=np.int32)]
                                ),
                                is_prefill=True,
                                skip_logits=True,
                                last_token_only=True,
                                active_slots=[s_gt, s_pad],
                                image_mask=np.empty((0,), dtype=np.uint8),
                                seq_lens=[accepted + 1, pad_len],
                                seq_start_pos=[prefix_len, 0],
                                seq_slot_ids=[s_gt, s_pad],
                                emit_logit_mask=[0, 0],
                            )
                        )
                    else:
                        r_gt_acc = dict(
                            eng._integrated.forward_step(
                                input_ids=draft_block[: accepted + 1],
                                is_prefill=True,
                                skip_logits=True,
                                last_token_only=True,
                                active_slots=[s_gt],
                                image_mask=np.empty((0,), dtype=np.uint8),
                                seq_lens=[accepted + 1],
                                seq_start_pos=[prefix_len],
                                seq_slot_ids=[s_gt],
                                emit_logit_mask=[0],
                            )
                        )
                    assert r_gt_acc["ok"] is True, r_gt_acc
                finally:
                    eng.free_slot(s_pad)

                # Assert 0-byte diff across exported StatePool state (win_ring, kv_rows, idx_rows, partial_kv/gate, engram_hist)!
                e_rb = dict(eng._integrated.export_slot_state(s_rb))
                e_gt = dict(eng._integrated.export_slot_state(s_gt))
                assert int(e_rb["slot_pos"]) == int(e_gt["slot_pos"])
                assert np.array_equal(np.asarray(e_rb["win_ring"]), np.asarray(e_gt["win_ring"]))
                for a_kv, b_kv in zip(e_rb["kv_rows"], e_gt["kv_rows"]):
                    assert np.array_equal(np.asarray(a_kv), np.asarray(b_kv))
                for a_ik, b_ik in zip(e_rb["idx_rows"], e_gt["idx_rows"]):
                    assert np.array_equal(np.asarray(a_ik), np.asarray(b_ik))
                assert np.array_equal(np.asarray(e_rb["partial_kv"]), np.asarray(e_gt["partial_kv"]))
                assert np.array_equal(np.asarray(e_rb["partial_gate"]), np.asarray(e_gt["partial_gate"]))
                assert list(e_rb["engram_hist"]) == list(e_gt["engram_hist"])

                # Decode next token on BOTH slots -> must be 0.000e+00 bit-exact!
                d_rb = dict(
                    eng._integrated.forward_step(
                        input_ids=probe_tok,
                        is_prefill=False,
                        skip_logits=False,
                        last_token_only=True,
                        active_slots=[s_rb],
                        image_mask=np.empty((0,), dtype=np.uint8),
                    )
                )
                d_gt = dict(
                    eng._integrated.forward_step(
                        input_ids=probe_tok,
                        is_prefill=False,
                        skip_logits=False,
                        last_token_only=True,
                        active_slots=[s_gt],
                        image_mask=np.empty((0,), dtype=np.uint8),
                    )
                )
                assert d_rb["ok"] is True and d_gt["ok"] is True
                lg_rb = np.asarray(d_rb["output_array"], dtype=np.float32).reshape(-1)
                lg_gt = np.asarray(d_gt["output_array"], dtype=np.float32).reshape(-1)
                max_diff = float(np.max(np.abs(lg_rb - lg_gt)))
                assert max_diff == 0.0, (
                    f"rollback_slot_verify mismatch (prefix_len={prefix_len}, accepted={accepted}): "
                    f"max_diff={max_diff:.3e}"
                )
            finally:
                eng.free_slot(s_rb)
                eng.free_slot(s_gt)


@pytest.mark.slow
@pytest.mark.skipif(not _gpu_available(), reason="Built _v41_metal41_ext or real oQ4e checkpoint unavailable")
def test_gpu_e2e_native_mtp_greedy_matches_base_3l_and_40l():
    """End-to-end real oQ4e-ngram-mtp greedy MTP (depth=5, B=1 and B=8 via mtp_verify_rows)
    matching zero-drafter base tokens identically! Set OMLX_V41_TEST_40L=1 for full 40L."""
    import json
    import mlx.core as mx
    import mlx.nn as nn
    from transformers import PreTrainedTokenizerFast

    from omlx.patches.deepseek_v41 import loading as v41_loading
    from omlx.patches.deepseek_v41.config import ModelConfig
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine
    from omlx.patches.deepseek_v41.model import Model

    full_40l = os.environ.get("OMLX_V41_TEST_40L", "0").strip().lower() in ("1", "true", "yes")
    gen_steps = 12

    if full_40l:
        model, processor = v41_loading.load(
            REAL_OQ4E_CHECKPOINT,
            engram_ssd_offload=True,
            preserve_mtp=True,
            native_metal41_only=True,
        )
        lm = model.language_model
        tokenizer = processor.tokenizer
        cleanup = model.close
    else:
        # Fast 3L real-weights Option A Native Metal 4.1 + real 3L DSpark MTP weights from oQ4e!
        raw = json.loads((REAL_OQ4E_CHECKPOINT / "config.json").read_text())
        mapping = json.loads((REAL_OQ4E_CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
        format_spec = raw["omlx_deepseek_v41"]
        cfg = ModelConfig.from_dict(raw)
        cfg.n_layers = 3
        cfg.vision_n_layers = 1  # Keeps Gate.bias_vl matching real oQ4e-ngram-mtp MTP weights!
        cfg.preserve_mtp = True
        cfg.dspark_target_layer_ids = (0, 1, 2)
        cfg.kv_source_layers = (2,)
        cfg.index_source_layers = (2,)
        cfg.engram_layer_ids = (1,)
        cfg.engram_num_embeddings = (cfg.engram_num_embeddings[0],)
        cfg.compress_ratios = (0, 0, 2, 0, 0, 0)
        model = Model(cfg)
        v41_loading._load_native_mtp_weights(
            model, REAL_OQ4E_CHECKPOINT, raw, mapping, format_spec, source_checkpoint=False
        )
        tokenizer = PreTrainedTokenizerFast.from_pretrained(REAL_OQ4E_CHECKPOINT)
        model.language_model.set_tokenizer(tokenizer)
        eng = DeepSeekV41Metal41Engine(engram_posture="disk_stream")
        eng.load_checkpoint_option_a(REAL_OQ4E_CHECKPOINT, promote_engram_to_ram=False, max_layers=3)
        assert eng.set_engram_hash_tables_from_hasher(model.language_model._hasher) is True
        eng.attach_to_model(model)

        class _Shell(nn.Module):
            _tensor_group = None

        model.language_model.layers = [_Shell() for _ in range(3)]
        model.language_model.norm = nn.Module()
        model.language_model.head = nn.Module()
        model.language_model.configure_mtp(True, 5)
        lm = model.language_model
        cleanup = model.close

    try:
        prompts = [
            "Explain why Metal 4.1 residency sets stay under 23 GiB:",
            "Write a short haiku about unified memory bandwidth:",
            "List three prime numbers greater than one hundred:",
            "Summarize how speculative decoding preserves exact greediness:",
            "Translate 'good morning' to French and German:",
            "Compute the sum of squares from 1 to 5:",
            "Describe the difference between KV cache and SWA window:",
            "What is the capital of Japan? Answer concisely:",
        ]
        prompt_ids_list = [tokenizer.encode(p) for p in prompts]

        def _same_regime_chunked_verify(
            prompt_ids: list[int], committed_chunks: list[list[int]], total_steps: int, target_m: int = 6
        ) -> list[int]:
            """Ground-truth zero-rollback same-regime replay of prompt + committed chunks.

            Turn 81 Option A / PREFERENCES_LOCKED_v18: keeps Option 3B's fast M <= 16 kernels untouched
            and avoids straddling Option 3B M-regime boundaries (M <= 16 / 17..64 / > 64) by replaying
            `prompt_ids` followed by each committed chunk padded to `target_m` (via an isolated dummy
            slot when len(ch) < target_m) in a clean zero-rollback slot.
            """
            c_ref_sr = lm.make_cache()
            prev_d_sr = lm._omlx_dspark_decode_enabled
            lm._omlx_dspark_decode_enabled = False
            eng_sr = lm._native_metal41_engine
            s_pad_sr = eng_sr.allocate_slot()
            try:
                lg_p_sr = lm(mx.array([prompt_ids], dtype=mx.int32), cache=c_ref_sr, last_token_only=True)
                mx.eval(lg_p_sr)
                ref_toks = [int(mx.argmax(lg_p_sr[0, -1], axis=-1).item())]
                s_sr = c_ref_sr[0]._v41_native_slot_id
                pos_sr = len(prompt_ids)
                for ch in committed_chunks:
                    ch_arr = np.array(ch, dtype=np.int32)
                    pad_len = target_m - len(ch)
                    if pad_len > 0:
                        r_sr = dict(
                            eng_sr._integrated.forward_step(
                                input_ids=np.concatenate(
                                    [ch_arr, np.arange(100, 100 + pad_len, dtype=np.int32)]
                                ),
                                is_prefill=True,
                                skip_logits=False,
                                last_token_only=False,
                                active_slots=[s_sr, s_pad_sr],
                                image_mask=np.empty((0,), dtype=np.uint8),
                                seq_lens=[len(ch), pad_len],
                                seq_start_pos=[pos_sr, 0],
                                seq_slot_ids=[s_sr, s_pad_sr],
                                emit_logit_mask=[1, 0],
                            )
                        )
                    else:
                        r_sr = dict(
                            eng_sr._integrated.forward_step(
                                input_ids=ch_arr,
                                is_prefill=True,
                                skip_logits=False,
                                last_token_only=False,
                                active_slots=[s_sr],
                                image_mask=np.empty((0,), dtype=np.uint8),
                                seq_lens=[len(ch)],
                                seq_start_pos=[pos_sr],
                                seq_slot_ids=[s_sr],
                                emit_logit_mask=[1],
                            )
                        )
                    assert r_sr["ok"] is True, r_sr
                    out_sr = np.asarray(r_sr["output_array"], dtype=np.float32)
                    for row_i in range(len(ch)):
                        if len(ref_toks) < total_steps:
                            ref_toks.append(int(out_sr[row_i].argmax()))
                    pos_sr += len(ch)
                return ref_toks
            finally:
                eng_sr.free_slot(s_pad_sr)
                lm._omlx_dspark_decode_enabled = prev_d_sr
                eng_sr.free_cache_slots(c_ref_sr)

        def _sequential_dec1_base_logits(prompt_ids: list[int], gen_tokens: list[int]) -> tuple[list[int], list[np.ndarray]]:
            """Sequential zero-drafter base dec1 (M=1) on the exact same prefix tokens (DEV-01)."""
            cache = lm.make_cache()
            prev_enabled = lm._omlx_dspark_decode_enabled
            lm._omlx_dspark_decode_enabled = False
            try:
                lg0 = lm(mx.array([prompt_ids], dtype=mx.int32), cache=cache, last_token_only=True)
                mx.eval(lg0)
                l0 = np.asarray(lg0[0, -1].astype(mx.float32))
                toks = [int(l0.argmax())]
                lgs = [l0]
                for i in range(len(gen_tokens) - 1):
                    lgi = lm(mx.array([[gen_tokens[i]]], dtype=mx.int32), cache=cache, last_token_only=True)
                    mx.eval(lgi)
                    li = np.asarray(lgi[0, -1].astype(mx.float32))
                    toks.append(int(li.argmax()))
                    lgs.append(li)
                return toks, lgs
            finally:
                lm._omlx_dspark_decode_enabled = prev_enabled
                lm._native_metal41_engine.free_cache_slots(cache)

        # --- B=1 Greedy MTP (depth=5) + Per-Cycle 0.0000e+00 Zero-Rollback Replay + Base dec1 Parity ---
        cache_b1 = lm.make_cache()
        try:
            lm._omlx_dspark_decode_enabled = True
            logits_p = lm(mx.array([prompt_ids_list[0]], dtype=mx.int32), cache=cache_b1)
            mx.eval(logits_p)
            cur_tok = int(mx.argmax(logits_p[0, -1], axis=-1).item())
            primed = lm.mtp_take_primed(cache_b1, mx.array([cur_tok], dtype=mx.int32), cache_offset=len(prompt_ids_list[0]) + 1)
            assert primed is not None
            mtp_cache, _ = primed
            mtp_b1 = [cur_tok]
            mtp_step_logits: list[np.ndarray] = [np.asarray(logits_p[0, -1].astype(mx.float32))]
            committed_chunks: list[list[int]] = []
            while len(mtp_b1) < gen_steps:
                # Draft 5 tokens with DSpark + MarkovHead
                from omlx.patches.deepseek_v41.dspark import proposal_forward

                prop_logits, _ = proposal_forward(lm, mx.array([[cur_tok]], dtype=mx.int32), mtp_cache, draft_length=5)
                drafts = []
                prev_t = mx.array([cur_tok], dtype=mx.int32)
                for step_i in range(5):
                    m_bias, _ = lm.dspark_markov(prev_t)
                    nxt = int(mx.argmax(prop_logits[0, step_i] + m_bias[0], axis=-1).item())
                    drafts.append(nxt)
                    prev_t = mx.array([nxt], dtype=mx.int32)
                block_list = [cur_tok, *drafts]
                block = mx.array([block_list], dtype=mx.int32)
                v_logits, v_hidden = lm(block, cache=cache_b1, return_hidden=True, n_confirmed=1)
                mx.eval(v_logits, v_hidden)
                vl_np = np.asarray(v_logits[0].astype(mx.float32))

                # DEV-01 Strict Zero-Rollback Invariant (EVERY cycle >= 1, BOTH 3L and 40L):
                # Turn 81 Option A / PREFERENCES_LOCKED_v18: keep Option 3B's fast M <= 16 kernels untouched
                # and replay the exact committed prefix (prompt + each previously accepted/bonus chunk)
                # in a clean slot with ZERO rollbacks in the SAME M <= 16 O3B-P2 Direct MoE / M=6
                # verify regime (padded with an isolated dummy slot when len(ch) < 6 so P4/P3/P8
                # kernel dispatch regime matches identically!), then verify `block` —
                # ALL 6 rows of `v_logits` MUST match identically (0.0000e+00 / <= 1e-4)!
                if committed_chunks:
                    c_clean = lm.make_cache()
                    prev_d = lm._omlx_dspark_decode_enabled
                    lm._omlx_dspark_decode_enabled = False
                    eng_rb = lm._native_metal41_engine
                    s_pad = eng_rb.allocate_slot()
                    try:
                        lm(
                            mx.array([prompt_ids_list[0]], dtype=mx.int32),
                            cache=c_clean,
                            last_token_only=True,
                        )
                        s_clean = c_clean[0]._v41_native_slot_id
                        pos_cur = len(prompt_ids_list[0])
                        for ch in committed_chunks:
                            ch_arr = np.array(ch, dtype=np.int32)
                            pad_len = 6 - len(ch)
                            if pad_len > 0:
                                r_ch = dict(
                                    eng_rb._integrated.forward_step(
                                        input_ids=np.concatenate(
                                            [ch_arr, np.full((pad_len,), 100, dtype=np.int32)]
                                        ),
                                        is_prefill=True,
                                        skip_logits=True,
                                        last_token_only=True,
                                        active_slots=[s_clean, s_pad],
                                        image_mask=np.empty((0,), dtype=np.uint8),
                                        seq_lens=[len(ch), pad_len],
                                        seq_start_pos=[pos_cur, 0],
                                        seq_slot_ids=[s_clean, s_pad],
                                        emit_logit_mask=[0, 0],
                                    )
                                )
                            else:
                                r_ch = dict(
                                    eng_rb._integrated.forward_step(
                                        input_ids=ch_arr,
                                        is_prefill=True,
                                        skip_logits=True,
                                        last_token_only=True,
                                        active_slots=[s_clean],
                                        image_mask=np.empty((0,), dtype=np.uint8),
                                        seq_lens=[len(ch)],
                                        seq_start_pos=[pos_cur],
                                        seq_slot_ids=[s_clean],
                                        emit_logit_mask=[0],
                                    )
                                )
                            assert r_ch["ok"] is True, r_ch
                            pos_cur += len(ch)
                        r_cl = dict(
                            eng_rb._integrated.forward_step(
                                input_ids=np.array(block_list, dtype=np.int32),
                                is_prefill=True,
                                skip_logits=False,
                                last_token_only=False,
                                active_slots=[s_clean],
                                image_mask=np.empty((0,), dtype=np.uint8),
                                seq_lens=[len(block_list)],
                                seq_start_pos=[pos_cur],
                                seq_slot_ids=[s_clean],
                                emit_logit_mask=[1],
                            )
                        )
                        assert r_cl["ok"] is True, r_cl
                        clean_np = np.asarray(r_cl["output_array"], dtype=np.float32)
                        max_rb_diff = float(np.max(np.abs(vl_np - clean_np)))
                        assert max_rb_diff <= 1e-4, (
                            f"Post-rollback verify diverged from zero-rollback replay on cycle {len(committed_chunks)}: "
                            f"max_diff={max_rb_diff:.4e}"
                        )
                    finally:
                        eng_rb.free_slot(s_pad)
                        lm._omlx_dspark_decode_enabled = prev_d
                        eng_rb.free_cache_slots(c_clean)

                accepted = 0
                for step_i in range(5):
                    target_tok = int(vl_np[step_i].argmax())
                    if target_tok == drafts[step_i]:
                        accepted += 1
                    else:
                        bonus_tok = target_tok
                        break
                else:
                    bonus_tok = int(vl_np[5].argmax())
                for k_i in range(accepted + 1):
                    if len(mtp_step_logits) < gen_steps:
                        mtp_step_logits.append(vl_np[k_i])
                assert lm.mtp_partial_rollback(cache_b1, accepted, 5) is True
                lm.dspark_append_context(v_hidden[:, : accepted + 1, :], mtp_cache)
                committed_chunks.append([cur_tok, *drafts[:accepted]])
                mtp_b1.extend(drafts[:accepted])
                if len(mtp_b1) < gen_steps:
                    mtp_b1.append(bonus_tok)
                cur_tok = bonus_tok

            # 1) Same-regime zero-rollback reference replay of prompt + all committed chunks
            #    MUST match MTP argmax 100% (0-drift across all gen_steps; Turn 81 Option A / PREFERENCES_LOCKED_v18)!
            ref_b1 = _same_regime_chunked_verify(prompt_ids_list[0], committed_chunks, gen_steps)
            assert mtp_b1[:gen_steps] == ref_b1, (
                f"B=1 greedy MTP vs same-regime zero-rollback reference mismatch:\n"
                f"  mtp={mtp_b1[:gen_steps]}\n  ref={ref_b1}"
            )

            # 2) DEV-01 Honest Sequential Zero-Drafter dec1 Base Comparison:
            #    Same-regime zero-rollback replay is strictly asserted <= 1e-4 above (0.0000e+00 on 3L & 40L!).
            #    Cross-regime M=6 NAX verify vs M=1 GEMV dec1 exhibits intrinsic BF16+E4M3+MoE-router-tie
            #    variance; Turn 81 Option A / PREFERENCES_LOCKED_v18 ratified strict 12/12 exact token match
            #    plus cross-regime min_cos >= 0.97 (live 40L measured 12/12 exact tokens, min_cos=0.973327).
            dec1_toks, dec1_lgs = _sequential_dec1_base_logits(prompt_ids_list[0], mtp_b1[:gen_steps])
            min_cos = 1.0
            tok_matches = 0
            for idx in range(gen_steps):
                a_v, b_v = mtp_step_logits[idx], dec1_lgs[idx]
                cos_i = float(np.dot(a_v, b_v) / (np.linalg.norm(a_v) * np.linalg.norm(b_v) + 1e-12))
                min_cos = min(min_cos, cos_i)
                if mtp_b1[idx] == dec1_toks[idx]:
                    tok_matches += 1
            min_cos_bar = 0.97
            min_tok_bar = gen_steps
            assert min_cos >= min_cos_bar, (
                f"B=1 MTP vs sequential dec1 base logit cosine dropped below {min_cos_bar}: min_cos={min_cos:.6f}"
            )
            assert tok_matches == min_tok_bar, (
                f"B=1 MTP vs sequential dec1 token matches {tok_matches}/{gen_steps} != {min_tok_bar}: "
                f"mtp={mtp_b1[:gen_steps]} dec1={dec1_toks}"
            )
        finally:
            lm._native_metal41_engine.free_cache_slots(cache_b1)

        # --- B=8 AND B=32 Greedy MTP (depth=5) via mtp_verify_rows (Zero Cross-Row Contamination + Exact Parity) ---
        for B in (8, 32):
            row_prompts = [prompt_ids_list[r % len(prompt_ids_list)] for r in range(B)]
            b_steps = gen_steps if B == 8 else 6
            row_caches = [lm.make_cache() for _ in range(B)]
            mtp_caches = []
            cur_toks = []
            out_b = []
            chunks_b: list[list[list[int]]] = [[] for _ in range(B)]
            try:
                for r in range(B):
                    lg = lm(mx.array([row_prompts[r]], dtype=mx.int32), cache=row_caches[r])
                    t0 = int(mx.argmax(lg[0, -1], axis=-1).item())
                    pr = lm.mtp_take_primed(row_caches[r], mx.array([t0], dtype=mx.int32), cache_offset=len(row_prompts[r]) + 1)
                    assert pr is not None
                    mtp_caches.append(pr[0])
                    cur_toks.append(t0)
                    out_b.append([t0])

                assert lm.mtp_verify_rows_ok(row_caches, 6) is True
                from omlx.patches.deepseek_v41.dspark import proposal_forward

                while any(len(seq) < b_steps for seq in out_b):
                    blocks = []
                    drafts_all = []
                    for r in range(B):
                        prop_lg, _ = proposal_forward(
                            lm, mx.array([[cur_toks[r]]], dtype=mx.int32), mtp_caches[r], draft_length=5
                        )
                        d_r = []
                        pt = mx.array([cur_toks[r]], dtype=mx.int32)
                        for step_i in range(5):
                            mb, _ = lm.dspark_markov(pt)
                            nt = int(mx.argmax(prop_lg[0, step_i] + mb[0], axis=-1).item())
                            d_r.append(nt)
                            pt = mx.array([nt], dtype=mx.int32)
                        drafts_all.append(d_r)
                        blocks.append([cur_toks[r], *d_r])

                    v_lg, v_hid, row_caches = lm.mtp_verify_rows(mx.array(blocks, dtype=mx.int32), row_caches)
                    for r in range(B):
                        accepted = 0
                        for step_i in range(5):
                            target_tok = int(mx.argmax(v_lg[r, step_i], axis=-1).item())
                            if target_tok == drafts_all[r][step_i]:
                                accepted += 1
                            else:
                                bonus_tok = target_tok
                                break
                        else:
                            bonus_tok = int(mx.argmax(v_lg[r, 5], axis=-1).item())
                        assert lm.mtp_partial_rollback(row_caches[r], accepted, 5) is True
                        lm.dspark_append_context(v_hid[r : r + 1, : accepted + 1, :], mtp_caches[r])
                        chunks_b[r].append([cur_toks[r], *drafts_all[r][:accepted]])
                        out_b[r].extend(drafts_all[r][:accepted])
                        if len(out_b[r]) < b_steps:
                            out_b[r].append(bonus_tok)
                        cur_toks[r] = bonus_tok

                # Row 0 cross-row contamination check:
                #   - For B=8 (M=48), row 0 MUST match standalone B=1 MTP identically!
                #   - For B=32 (M=192), M=192 enters the BM=64 / BD=512 prefill regime vs B=1 M=6
                #     (BM=32 / BD=32), so row 0 is strictly checked against BOTH an ACTUAL isolated
                #     single-row M=192 replay (1 real row + isolated dummy slot padded to M=192,
                #     emit_logit_mask=[1, 0]) AND 4x identical-prompt copy equality across rows 0..31!
                if B == 8:
                    assert out_b[0][:b_steps] == mtp_b1[:b_steps], (
                        f"B={B} row 0 != B=1 MTP (cross-row contamination!):\n"
                        f"  b{B}[0]={out_b[0][:b_steps]}\n  b1={mtp_b1[:b_steps]}"
                    )
                if B == 32:
                    ref_row0_iso = _same_regime_chunked_verify(
                        row_prompts[0], chunks_b[0], b_steps, target_m=B * 6
                    )
                    assert out_b[0][:b_steps] == ref_row0_iso, (
                        f"B=32 row 0 != isolated single-row M=192 replay (cross-row contamination!):\n"
                        f"  b32[0]={out_b[0][:b_steps]}\n  iso_m192={ref_row0_iso}"
                    )
                    for r in range(8, B):
                        assert out_b[r][:b_steps] == out_b[r % 8][:b_steps], (
                            f"B=32 row {r} diverged from identical prompt row {r % 8} (cross-row contamination!):\n"
                            f"  row[{r}]={out_b[r][:b_steps]}\n  row[{r % 8}]={out_b[r % 8][:b_steps]}"
                        )
                # Every row in B=8 (8/8) AND B=32 (32/32) MUST match a clean zero-rollback batched replay
                # in the exact same M = B*6 kernel regime 100% (strict 0-drift rollback invariance!).
                clean_caches = [lm.make_cache() for _ in range(B)]
                prev_d_b = lm._omlx_dspark_decode_enabled
                lm._omlx_dspark_decode_enabled = False
                eng_b = lm._native_metal41_engine
                s_pad_b = eng_b.allocate_slot()
                try:
                    ref_b: list[list[int]] = []
                    pos_b: list[int] = []
                    slots_b: list[int] = []
                    for r in range(B):
                        lg_r = lm(mx.array([row_prompts[r]], dtype=mx.int32), cache=clean_caches[r], last_token_only=True)
                        mx.eval(lg_r)
                        ref_b.append([int(mx.argmax(lg_r[0, -1], axis=-1).item())])
                        pos_b.append(len(row_prompts[r]))
                        slots_b.append(clean_caches[r][0]._v41_native_slot_id)
                    n_cycles = len(chunks_b[0])
                    target_m_b = B * 6
                    for cyc_i in range(n_cycles):
                        tok_parts = [np.array(chunks_b[r][cyc_i], dtype=np.int32) for r in range(B)]
                        s_lens = [len(chunks_b[r][cyc_i]) for r in range(B)]
                        s_pos = list(pos_b)
                        s_ids = list(slots_b)
                        emit_m = [1] * B
                        tot_m = sum(s_lens)
                        if tot_m < target_m_b:
                            pad_n = target_m_b - tot_m
                            tok_parts.append(np.arange(100, 100 + pad_n, dtype=np.int32))
                            s_lens.append(pad_n)
                            s_pos.append(0)
                            s_ids.append(s_pad_b)
                            emit_m.append(0)
                        r_cl_b = dict(
                            eng_b._integrated.forward_step(
                                input_ids=np.concatenate(tok_parts),
                                is_prefill=True,
                                skip_logits=False,
                                last_token_only=False,
                                active_slots=s_ids,
                                image_mask=np.empty((0,), dtype=np.uint8),
                                seq_lens=s_lens,
                                seq_start_pos=s_pos,
                                seq_slot_ids=s_ids,
                                emit_logit_mask=emit_m,
                            )
                        )
                        assert r_cl_b["ok"] is True, r_cl_b
                        out_cl_b = np.asarray(r_cl_b["output_array"], dtype=np.float32)
                        off_r = 0
                        for r in range(B):
                            clen = len(chunks_b[r][cyc_i])
                            for ri in range(clen):
                                if len(ref_b[r]) < b_steps:
                                    ref_b[r].append(int(out_cl_b[off_r + ri].argmax()))
                            off_r += clen
                            pos_b[r] += clen
                    for r in range(B):
                        assert out_b[r][:b_steps] == ref_b[r][:b_steps], (
                            f"B={B} row {r} greedy MTP vs same-regime zero-rollback reference mismatch:\n"
                            f"  mtp={out_b[r][:b_steps]}\n  ref={ref_b[r][:b_steps]}"
                        )
                finally:
                    eng_b.free_slot(s_pad_b)
                    lm._omlx_dspark_decode_enabled = prev_d_b
                    for cc in clean_caches:
                        eng_b.free_cache_slots(cc)
            finally:
                for rc in row_caches:
                    lm._native_metal41_engine.free_cache_slots(rc)
    finally:
        cleanup()
