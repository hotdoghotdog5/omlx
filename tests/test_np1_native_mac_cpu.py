# SPDX-License-Identifier: MIT
"""Pillar NP-1 macOS native extension, CLPC/IOReport, numpy & MLX CPU tests.

Marked `pytestmark = pytest.mark.gpu` so Linux `proof-fleet` pure-CPU shards never import
macOS-only frameworks, `.so` binaries, `numpy`, or `mlx`. Zero skips, fail-closed on macOS.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

REPO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_ROOT = REPO_ROOT / "omlx" / "native" / "deepseek_v41_metal41"

_CACHED_V41_EXT = None
_CACHED_SPEC_EXT = None


def _load_v41_ext():
    global _CACHED_V41_EXT
    if _CACHED_V41_EXT is not None:
        return _CACHED_V41_EXT
    if "_v41_metal41_ext" in sys.modules:
        _CACHED_V41_EXT = sys.modules["_v41_metal41_ext"]
        return _CACHED_V41_EXT
    so_candidates = sorted((REPO_ROOT / "build").glob("_v41_metal41_ext*.so"))
    if not so_candidates:
        so_candidates = sorted((NATIVE_ROOT / "runtime").glob("_v41_metal41_ext*.so"))
    assert so_candidates, "_v41_metal41_ext*.so not built; build Gate 1 native extension first"
    spec = importlib.util.spec_from_file_location("_v41_metal41_ext", so_candidates[0])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_v41_metal41_ext"] = mod
    spec.loader.exec_module(mod)
    _CACHED_V41_EXT = mod
    return mod


def _load_spec_ext():
    global _CACHED_SPEC_EXT
    if _CACHED_SPEC_EXT is not None:
        return _CACHED_SPEC_EXT
    if "_o3b_spec_host" in sys.modules:
        _CACHED_SPEC_EXT = sys.modules["_o3b_spec_host"]
        return _CACHED_SPEC_EXT
    so_candidates = sorted((REPO_ROOT / "build" / "o3b_spec_host").glob("_o3b_spec_host*.so"))
    if not so_candidates:
        so_candidates = sorted((NATIVE_ROOT / "spec").glob("_o3b_spec_host*.so"))
    assert so_candidates, "_o3b_spec_host*.so not built; build Gate 1 native extension first"
    spec = importlib.util.spec_from_file_location("_o3b_spec_host", so_candidates[0])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_o3b_spec_host"] = mod
    spec.loader.exec_module(mod)
    _CACHED_SPEC_EXT = mod
    return mod


def test_np1_delta_rollback_bytes_exact_budget() -> None:
    ext = _load_v41_ext()
    expected_bytes = {
        1: 54784,
        6: 180736,
        8: 230784,
        12: 331136,
        16: 431488,
    }
    for r_max, target_bytes in expected_bytes.items():
        per_slot_no_h2 = ext.compute_np1_delta_rollback_bytes_per_slot(r_max, False)
        per_slot_h2 = ext.compute_np1_delta_rollback_bytes_per_slot(r_max, True)
        # Both 76 B (no H2) and 100 B (with H2) scalar headers fit inside the 128 B-aligned meta section.
        assert per_slot_h2 == per_slot_no_h2
        assert per_slot_h2 == target_bytes, f"R={r_max}: got {per_slot_h2} vs {target_bytes}"
        assert per_slot_h2 % 128 == 0
        assert per_slot_h2 <= 431488
        assert per_slot_h2 * 32 <= 14 * 1024 * 1024


def test_np1_tier2_disjoint_prefill_policy() -> None:
    ext = _load_v41_ext()
    assert ext.is_tier2_disjoint_prefill_allowed(1, False, False) is True
    assert ext.is_tier2_disjoint_prefill_allowed(3, False, False) is True
    assert ext.is_tier2_disjoint_prefill_allowed(4, False, False) is False
    assert ext.is_tier2_disjoint_prefill_allowed(5, False, False) is False
    assert ext.is_tier2_disjoint_prefill_allowed(1, True, False) is False
    assert ext.is_tier2_disjoint_prefill_allowed(1, False, True) is False
    seq = [ext.tier2_disjoint_buffer_index(i) for i in range(64)]
    assert set(seq) == {0, 1}
    assert all(seq[i] != seq[i + 1] for i in range(63))


def test_np1_clpc_rootless_energy_and_targeted_ioreport_pure_cpu() -> None:
    ext = _load_v41_ext()
    clpc = json.loads(ext.clpc_sample_energy_json(80))
    assert clpc["valid"] is True, clpc.get("error")
    assert clpc["using_apple_clpc"] is True
    assert clpc["driver_bundle_id"] == "com.apple.driver.AppleT6050dCLPC"
    assert clpc["sample_start_ms"] < 2.0
    assert clpc["sample_end_ms"] < 2.0
    assert clpc["cpu_nj"] > 0 and clpc["pkg_nj"] > 0
    assert clpc["cpu_w"] > 0.0 and clpc["pkg_w"] > 0.0

    res = json.loads(ext.ioreport_sample_residency_json(120))
    assert res["valid"] is True, res.get("error")
    assert "gpuph_states" in res and "dcs_residency_pct" in res
    assert res["dcs_channels_observed"] == 32, f"expected 32 DCS channels, got {res['dcs_channels_observed']}"
    for die in (0, 1):
        for kind in ("", "GFX_"):
            for f in range(1, 9):
                key = f"DIE_{die}_{kind}DCS_F{f}"
                assert key in res["dcs_residency_pct"], f"missing {key}"
    raw_txt = json.dumps(res)
    for banned in ("Device Utilization", "PSTR", "PDTR"):
        assert banned not in raw_txt


def test_np1_sasam_spinpool_dekker_barrier_and_gil_release() -> None:
    spec = _load_spec_ext()
    pool = spec.SASAMSpinPool(max_slots=32, max_threads=16)
    prompt = [10, 20, 30, 40, 50, 60, 70, 80] * 16
    for sid in range(32):
        pool.set_slot_prompt(sid, "t0", prompt)

    rng = np.random.default_rng(1234)
    for ep in range(250):
        b = int(rng.choice([1, 4, 8, 12, 16, 24, 32]))
        sids = list(range(b))
        new_toks = [[10 + (ep % 70)] for _ in range(b)]
        tails = [[10, 20, 30, 40] for _ in range(b)]
        out = pool.step_batch(sids, new_toks, tails, base_r=[6] * b, deadline_us=2000)
        assert len(out) == b
        if b >= 16:
            assert sum(r.proposed_r for r in out) <= 192

    time.sleep(0.015)
    sub4 = pool.parked_worker_count_in_subset(4)
    sub16 = pool.parked_worker_count_in_subset(16)
    assert 0 <= sub4 <= 3
    assert sub4 <= sub16 <= 15

    big_prompt = list((np.arange(150000, dtype=np.int32) % 5000) + 1)
    ticks = 0
    done = threading.Event()

    def _ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            ticks += 1
            time.sleep(0.0005)

    t = threading.Thread(target=_ticker)
    t.start()
    sa = spec.ReversedStaticSA()
    sa.build(big_prompt)
    done.set()
    t.join()
    assert sa.length == len(big_prompt)
    assert ticks >= 1


def test_np1_treespark_verify_batch_fp32_logits_parity() -> None:
    spec = _load_spec_ext()
    rng = np.random.default_rng(20261225)
    batch_b = 2
    vocab_v = 1024
    temp = 0.8
    toks = [[1, 5, 5, 9, 12], [2, 7, 14, 19]]
    pars = [[-1, 0, 0, 0, 1], [-1, 0, 0, 1]]
    sf = [[1, 1, 0, 0, 1], [1, 1, 0, 1]]
    gd = [[0, 0, 0, 1, 0], [0, 0, 0, 0]]
    total_rows = sum(len(x) for x in toks)
    logits = rng.standard_normal((total_rows, vocab_v)).astype(np.float32)
    logits[0, 5] = 8.0
    logits[0, 9] = 7.5
    logits[1, 12] = 8.2
    logits[5, 7] = 8.5
    logits[6, 19] = 7.8

    d_ids = [[[5, 9], [12], [], [], []], [[7, 14], [19], [], []]]
    d_probs = [[[0.7, 0.3], [1.0], [], [], []], [[0.6, 0.4], [1.0], [], []]]
    u_draws = [[0.12, 0.34, 0.56, 0.78, 0.23, 0.45, 0.67], [0.05, 0.25, 0.45, 0.65, 0.85, 0.15]]

    got = spec.treespark_verify_batch_fp32_logits(
        logits=logits,
        temperature=temp,
        sparse_top_s=64,
        tree_token_ids=toks,
        tree_parents=pars,
        is_spine_first=sf,
        is_graft_det=gd,
        draft_ids=d_ids,
        draft_probs=d_probs,
        u_draws=u_draws,
    )
    assert len(got) == batch_b
    assert got[0].duplicate_siblings_blocked == 1
    assert got[0].used_dense_fallback is True

    inv_t = 1.0 / temp
    row_off = 0
    for b in range(batch_b):
        n_b = len(toks[b])
        t_ids_b = []
        t_probs_b = []
        ef_b = [1] * n_b
        fb_b = {}
        for u in range(n_b):
            row = logits[row_off + u].astype(np.float64) * inv_t
            ex = np.exp(row - np.max(row))
            probs = ex / np.sum(ex)
            top_idx = np.argpartition(probs, -64)[-64:]
            extra = set(d_ids[b][u])
            for ch_u in range(1, n_b):
                if pars[b][ch_u] == u:
                    extra.add(toks[b][ch_u])
            sup_ids = sorted(set(int(x) for x in top_idx.tolist()) | extra)
            sup_probs = probs[sup_ids]
            if float(np.sum(sup_probs)) < 1.0 - 1e-7:
                ef_b[u] = 0
                fb_b[u] = probs.tolist()
            t_ids_b.append(sup_ids)
            t_probs_b.append(sup_probs.tolist())
        ref = spec.tree_hsd_verify_step(
            token_ids=toks[b],
            parents=pars[b],
            is_spine_first=sf[b],
            is_graft_det=gd[b],
            target_ids=t_ids_b,
            target_probs=t_probs_b,
            draft_ids=d_ids[b],
            draft_probs=d_probs[b],
            exact_flags=ef_b,
            dense_fallback_P=fb_b,
            u_draws=u_draws[b],
        )
        assert list(got[b].accepted_nodes) == list(ref.accepted_nodes)
        assert got[b].bonus_token == ref.bonus_token
        assert got[b].stop_node == ref.stop_node
        assert got[b].duplicate_siblings_blocked == ref.duplicate_siblings_blocked
        row_off += n_b


def test_np1_ioreport_telemetry_cpp_api_and_spec_exports() -> None:
    so_list = sorted((REPO_ROOT / "build" / "o3b_spec_host").glob("_o3b_spec_host*.so"))
    if not so_list:
        so_list = sorted((NATIVE_ROOT / "spec").glob("_o3b_spec_host*.so"))
    assert so_list, "_o3b_spec_host*.so missing"
    nm_bin = shutil.which("nm") or "/usr/bin/nm"
    nm_out = subprocess.check_output([nm_bin, "-C", str(so_list[0])], text=True, stderr=subprocess.DEVNULL)
    assert "treespark_verify_batch_logits_fp32" in nm_out
    assert "worker_loop" in nm_out

    out_dir = REPO_ROOT / "build" / "np1_ioreport_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    driver_mm = out_dir / "ioreport_driver.mm"
    driver_bin = out_dir / "ioreport_driver"
    driver_mm.write_text(
        """#include "ioreport_telemetry.h"
#include <cassert>
#include <chrono>
#include <iostream>
#include <thread>

int main() {
    std::string err;
    v41::ClpcEnergySampler clpc;
    assert(clpc.init(&err));
    assert(clpc.is_ready());
    assert(clpc.registry_entry_id() != 0ULL);
    assert(clpc.begin_window(&err));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    v41::ClpcEnergyDelta d0 = clpc.end_window();
    assert(d0.valid && d0.using_apple_clpc && d0.cpu_nj > 0);
    std::string j0 = d0.to_json();
    assert(j0.find("AppleT6050dCLPC") != std::string::npos);
    v41::ClpcEnergyDelta d1 = clpc.sample_window(40u);
    assert(d1.valid && d1.pkg_nj > 0);
    clpc.close();

    v41::IoReportResidencySampler res;
    assert(res.init(&err));
    assert(res.is_ready());
    assert(res.start_async(200u, &err));
    assert(res.is_running());
    std::this_thread::sleep_for(std::chrono::milliseconds(1150));
    v41::IoReportResidencySnapshot snap = res.latest_snapshot();
    res.stop_async();
    assert(!res.is_running());
    assert(snap.valid || res.sample_once(120u).valid);
    v41::IoReportResidencySnapshot s1 = res.sample_once(120u);
    assert(s1.valid && s1.dcs_channels_observed == 32u);
    std::string j1 = s1.to_json();
    assert(j1.find("gpuph_states") != std::string::npos);
    assert(j1.find("DIE_1_GFX_DCS_F8") != std::string::npos);
    res.close();
    std::cout << "NP1_IOREPORT_CPP_OK\\n";
    return 0;
}
""",
        encoding="utf-8",
    )
    clang_bin = shutil.which("clang++") or "/usr/bin/clang++"
    subprocess.check_call(
        [
            clang_bin,
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{NATIVE_ROOT / 'runtime'}",
            str(NATIVE_ROOT / "runtime" / "ioreport_telemetry.mm"),
            str(driver_mm),
            "-framework",
            "Foundation",
            "-framework",
            "CoreFoundation",
            "-framework",
            "IOKit",
            "-lIOReport",
            "-o",
            str(driver_bin),
        ]
    )
    run_out = subprocess.check_output([str(driver_bin)], text=True)
    assert "NP1_IOREPORT_CPP_OK" in run_out


def test_np1_treespark_stochastic_and_fused_k0_cpu() -> None:
    from omlx.patches.deepseek_v41.metal41_engine import DeepSeekV41Metal41Engine

    eng2: Any = object.__new__(DeepSeekV41Metal41Engine)
    eng2.get_slot_pos = lambda _s: 0
    logits = np.zeros((2, 32), dtype=np.float32)
    logits[0, 7] = 10.0
    logits[1, 9] = 10.0
    eng2.step_verify_tree_batch = lambda **_kw: {
        "output_array": logits,
        "output_is_bf16": False,
        "argmax_tokens": [7, 9],
    }
    eng2.commit_verify_accepted = lambda *_a, **_kw: {"ok": True}
    eng2._integrated = SimpleNamespace(commit_verify_accepted=lambda *_a, **_kw: {"ok": True})
    eng2.dspark_has_native_mtp = lambda: False

    with pytest.raises(ValueError, match="explicit draft_ids and draft_probs"):
        eng2.step_treespark_verify_and_commit(
            slot_ids=[0],
            tree_token_ids=[[1, 7]],
            tree_parents=[[-1, 0]],
            temperature=0.8,
        )

    res = eng2.step_treespark_verify_and_commit(
        slot_ids=[0],
        tree_token_ids=[[1, 7]],
        tree_parents=[[-1, 0]],
        temperature=0.8,
        draft_ids=[[[7], []]],
        draft_probs=[[[1.0], []]],
        u_draws=[[0.1, 0.2, 0.3]],
        update_dspark_ring=False,
    )
    assert res["accepted_counts"] == [2]
    assert res["emitted_tokens"][0][0] == 7

    seen_fwd: list[dict] = []
    append_calls: list[int] = []
    fused_flag = {"val": True}
    eng3: Any = object.__new__(DeepSeekV41Metal41Engine)
    eng3._image_token_id = 129264
    eng3.dspark_has_native_mtp = lambda: True
    eng3._resolve_cache_slots = lambda _cache, _b: ([0], [])
    eng3.get_slot_pos = lambda _s: 0
    eng3._decode_step_output = lambda _res, _shape: np.zeros((1, 1, 8), dtype=np.float32)
    eng3.dspark_append_context = lambda *_a, **_kw: append_calls.append(1)

    def _fake_forward_step(**kw):
        seen_fwd.append(dict(kw))
        return {
            "ok": True,
            "output_cols": 8,
            "dspark_ring_fused_in_cb": fused_flag["val"],
            "dspark_hidden_u16": np.zeros((1, 16), dtype=np.uint16),
        }

    eng3._integrated = SimpleNamespace(
        forward_step=_fake_forward_step,
        has_loaded_weights=lambda: True,
        is_ready=lambda: False,
    )
    eng3.free_slot = lambda _s: True
    eng3.forward([[42]], cache=None, update_dspark_ring=True)
    assert seen_fwd[-1].get("fuse_dspark_append_context") is True
    assert append_calls == []

    fused_flag["val"] = False
    eng3.forward([[42]], cache=None, update_dspark_ring=True)
    assert seen_fwd[-1].get("fuse_dspark_append_context") is True
    assert append_calls == [1]

    eng3.forward([[42]], cache=None, update_dspark_ring=False)
    assert "fuse_dspark_append_context" not in seen_fwd[-1]


def test_np1_loading_gc_freeze_all_paths_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omlx.patches.deepseek_v41 import decode_fused as df_mod
    from omlx.patches.deepseek_v41 import dfly2 as dfly2_mod
    from omlx.patches.deepseek_v41 import indexer_bridge as idx_mod
    from omlx.patches.deepseek_v41 import loading as v41_loading
    from omlx.patches.deepseek_v41 import metal41_engine as m41_mod
    from omlx.patches.deepseek_v41 import moe_expert_tiled as moe_mod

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
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}), encoding="utf-8")

    class _DummyModel:
        def __init__(self, config):
            self.config = config
            self.language_model = SimpleNamespace(
                layers=[], norm=None, head=None, pipeline_layers=[], _config=config
            )

        def parameters(self):
            return {}

        def eval(self):
            return self

        def close(self):
            return None

    class _DummyTok:
        @classmethod
        def from_pretrained(cls, _path):
            return SimpleNamespace()

    created_engines: list[_DummyEngine] = []

    class _DummyEngine:
        def __init__(self, engram_posture="disk_stream"):
            self.engram_posture = engram_posture
            self._gc_frozen_by_loader = False
            created_engines.append(self)

        def load_checkpoint_option_a(self, *_a, **_kw):
            return {
                "layers_loaded": 1,
                "c4_layers": 0,
                "b2_layers": 0,
                "mtp_tensors_skipped": 0,
                "arena_active_sets": 0,
                "total_resident_bytes": 0,
                "elapsed_ms": 0.0,
            }

        def attach_to_model(self, _model):
            return None

        def close(self):
            return None

    monkeypatch.setattr(v41_loading.mx, "default_device", lambda: "mock_non_cpu_device")
    monkeypatch.setattr(v41_loading, "Model", _DummyModel)
    monkeypatch.setattr(v41_loading, "PreTrainedTokenizerFast", _DummyTok)
    monkeypatch.setattr(v41_loading, "Processor", lambda tok, cfg: SimpleNamespace(tok=tok, cfg=cfg))
    monkeypatch.setattr(v41_loading, "tree_flatten", lambda _p: [])
    monkeypatch.setattr(v41_loading.mx, "eval", lambda *_a, **_kw: None)
    monkeypatch.setattr(dfly2_mod, "dfly2_model_path", lambda: None)
    monkeypatch.setattr(idx_mod, "install_w0p1v2_indexer_bridge", lambda: None)
    monkeypatch.setattr(moe_mod, "repack_v41_weights_tiled", lambda _lm: None)
    monkeypatch.setattr(df_mod, "prewarm_m5_ultra_kernels", lambda _cfg: None)
    monkeypatch.setattr(m41_mod, "DeepSeekV41Metal41Engine", _DummyEngine)
    monkeypatch.setattr(m41_mod, "find_extension_binary", lambda: tmp_path / "dummy.so")

    prev_thresh = gc.get_threshold()
    try:
        # 1. Early-return native_metal41_only=True path
        model, _proc = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=True
        )
        assert model._v41_gc_frozen_by_loader is True
        assert created_engines[-1]._gc_frozen_by_loader is True
        assert gc.get_threshold() == (50000, 20, 20)

        # 2. Non-early-return path with .so present
        model2, _proc2 = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=False
        )
        assert model2._v41_gc_frozen_by_loader is True
        assert created_engines[-1]._gc_frozen_by_loader is True

        # 3. Non-early-return path with NO .so present (must NOT raise UnboundLocalError on m41_engine!)
        monkeypatch.setattr(m41_mod, "find_extension_binary", lambda: None)
        model3, _proc3 = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=False
        )
        assert model3._v41_gc_frozen_by_loader is True

        # 4. Non-early-return CPU device path (must NOT raise UnboundLocalError on m41_engine!)
        monkeypatch.setattr(v41_loading.mx, "default_device", lambda: v41_loading.mx.cpu)
        model4, _proc4 = v41_loading.load(
            tmp_path, engram_ssd_offload=True, preserve_mtp=False, native_metal41_only=False
        )
        assert model4._v41_gc_frozen_by_loader is True
    finally:
        if hasattr(gc, "unfreeze"):
            gc.unfreeze()
        gc.set_threshold(*prev_thresh)
